//! Inkling 2's attention kernels (inkling2/attention.cu): the launch plan's geometry and the four launches.
const std = @import("std");
const cuda = @import("cuda");
const environment = @import("sys").environment;

pub const head_dim = 128;
pub const d_rel = 16;
pub const extent = 1024;
/// Keys a tile of tf_ink2_attn reads at once, and (row, head) pairs a block holds.
pub const tile_keys = 64;
pub const tile_pairs = 64;
/// Key chunks: a chunk is one block's keys; rows fold their chunks in order, so a row's bits never depend on its call.
pub const sliding_chunk = 256;
pub const global_chunk = 16384;
/// A global chunk's keys fold in sub-chunks of this many: small calls run each in its own block (attention.cu kSub).
pub const global_sub = 1024;
pub const subs = global_chunk / global_sub;
/// Most rows a call splits its global chunks for (beyond, the tiles fill the GPU without it).
pub const split_rows = 64;
/// A prompt block's (row, head) pairs (8 warps) and its three K/V tile stages.
pub const prompt_pairs = 128;
pub const prompt_threads = 256;
pub const prompt_shared_fp8 = 2 * tile_keys * head_dim * 2;
pub const prompt_shared = 3 * prompt_shared_fp8;
const pipeline_shared = 4 * tile_keys * (head_dim + @sizeOf(f32)) + tile_keys * head_dim * 2;
const fused_shared = pipeline_shared + (2 * d_rel * 128 + 8 * 16 * 88) * @sizeOf(u16);
pub const sliding_prompt_min_rows = 64;
pub const prefetch_shared_fp8 = 2 * tile_keys * ((head_dim + 8) * 2 + head_dim + @sizeOf(f32));
pub const prefetch_split_shared_fp8 = tile_keys * ((head_dim + 8) * 2 + 2 * head_dim + 2 * @sizeOf(f32));

/// A stream's rows. With paging, off is the global page table address. Otherwise it is an element offset.
pub const Seg = extern struct { row0: i32, n: i32, p0: i32, paged: i32 = 0, off: i64 };
/// A block's (row, head) pairs: segment `seg`, pairs m0..m0+63 of it (attention.cu's int2).
pub const Tile = extern struct { seg: i32, m0: i32 };

/// A layer's cache shape for the kernels: `window` 0 is a global layer; `ring` slots a key head (a multiple of 64).
pub const Layer = struct {
    window: u32,
    ring: u32,
    chunk: u32,
    tau: bool,

    pub fn sliding(window: u32, rows: u32) Layer {
        return .{ .window = window, .ring = ringFor(window, rows), .chunk = sliding_chunk, .tau = false };
    }

    pub fn global(capacity: u32) Layer {
        return .{ .window = 0, .ring = @intCast(std.mem.alignForward(usize, capacity, tile_keys)), .chunk = global_chunk, .tau = true };
    }

    /// Bytes of one stream's K (or V) cache on a rank with `kv` key heads (bf16 rows).
    pub fn cacheBytes(l: Layer, kv: usize) usize {
        return @as(usize, l.ring) * kv * head_dim * 2;
    }
};

/// A layer's caches (addresses): K and V rows.
pub const Cache = struct {
    k: u64,
    v: u64,
    format: @import("loop.zig").CacheFormat = .bf16,
};

/// Sliding ring slots: the window plus a call's rows less one, so a chunk never overwrites keys it still reads.
pub fn ringFor(window: u32, rows: u32) u32 {
    return @intCast(std.mem.alignForward(usize, @as(usize, window) + rows - 1, tile_keys));
}

/// The tiles of a call's segments, `group` query heads a key head; returns how many were written.
pub fn tiles(segs: []const Seg, group: u32, out: []Tile) error{TooManyTiles}!usize {
    var n: usize = 0;
    for (segs, 0..) |s, i| {
        var m: usize = 0;
        while (m < @as(usize, @intCast(s.n)) * group) : (m += tile_pairs) {
            if (n == out.len) return error.TooManyTiles;
            out[n] = .{ .seg = @intCast(i), .m0 = @intCast(m) };
            n += 1;
        }
    }
    return n;
}

pub fn tileCount(rows: usize, group: u32) usize {
    return std.math.divCeil(usize, rows * group, tile_pairs) catch unreachable;
}

/// Chunks a call addresses: up to its last position's.
pub fn chunks(last_pos: usize, chunk: u32) u32 {
    return @intCast(last_pos / chunk + 1);
}

/// Scratch bytes of a call: the bias table (bf16) and the partials (fp32 sums plus each chunk's max and total).
pub fn tableBytes(rows: usize, heads: u32) usize {
    return rows * heads * extent * 2;
}

pub fn partialBytes(rows: usize, heads: u32, n_chunks: u32) usize {
    return rows * heads * n_chunks * (head_dim * 4 + 8);
}

const PromptScore = struct {
    global: cuda.Function,
    sliding: ?cuda.Function,

    fn load(m: cuda.Module, slide: bool, comptime suffix: []const u8, fused: bool) !PromptScore {
        const global = try m.function("tf_ink2_attn_prompt_fp8_" ++ suffix);
        const sliding = if (slide) try m.function("tf_ink2_attn_slide_fp8_" ++ suffix) else null;
        const shared: u32 = if (fused) fused_shared else pipeline_shared;
        try global.allowDynamicShared(shared);
        if (sliding) |f| try f.allowDynamicShared(shared);
        return .{ .global = global, .sliding = sliding };
    }
};

// MiaAI Lab, Apache-2.0, MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold patch 0024, 98c2e59e, this file.
pub const Kernels = struct {
    mod: cuda.Module,
    prep: cuda.Function,
    prep_fp8: cuda.Function,
    decode_batch: enum { off, sampled, all },
    decode_conv_prep: bool,
    decode_prep: [2]cuda.Function,
    decode_attn: [2]cuda.Function,
    decode_attn_prefetch: ?cuda.Function = null,
    rel_table: cuda.Function,
    rel_table_tiles: ?cuda.Function = null,
    attn: cuda.Function,
    attn_fp8: cuda.Function,
    attn_fp8_prefetch: ?cuda.Function = null,
    prefetch_shared: u32 = prefetch_shared_fp8,
    attn_fold: cuda.Function,
    attn_fold_fp8: cuda.Function,
    merge: cuda.Function,
    pmod: cuda.Module,
    attn_prompt: cuda.Function,
    attn_prompt_fp8: cuda.Function,
    attn_prompt_pipeline: ?cuda.Function = null,
    attn_slide_pipeline: ?cuda.Function = null,
    attn_slide: ?[2]cuda.Function = null,
    score: ?PromptScore = null,
    fused_score: ?PromptScore = null,
    trim_prompt_grid: bool = false,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.inkling2_attn);
        errdefer mod.unload();
        var pmod = try cuda.Module.load(d, cuda.kernels.inkling2_pattn);
        errdefer pmod.unload();
        const attn_prompt = try pmod.function("tf_ink2_attn_prompt");
        try attn_prompt.allowDynamicShared(prompt_shared);
        const attn_prompt_fp8 = try pmod.function("tf_ink2_attn_prompt_fp8");
        const slide_on = try environment.read(bool, "TF_INKLING2_PREFILL_SLIDE", true);
        const attn_slide: ?[2]cuda.Function = if (slide_on) .{
            try pmod.function("tf_ink2_attn_slide"),
            try pmod.function("tf_ink2_attn_slide_fp8"),
        } else null;
        if (attn_slide) |slide| try slide[0].allowDynamicShared(prompt_shared);
        const sm = try d.currentCapability();
        const tiled = sm == 121 or (sm == 120 and try environment.read(bool, "TF_INKLING2_REL_TABLE_TILED", true));
        const pipeline = sm >= 120;
        const decode_batch = try @import("sys").environment.read(?bool, "TF_INKLING2_DECODE_BATCH", null);
        var k: Kernels = .{
            .mod = mod,
            .pmod = pmod,
            .attn_prompt = attn_prompt,
            .attn_prompt_fp8 = attn_prompt_fp8,
            .attn_prompt_pipeline = if (pipeline) try pmod.function("tf_ink2_attn_prompt_fp8_pipeline") else null,
            .attn_slide_pipeline = if (pipeline and slide_on) try pmod.function("tf_ink2_attn_slide_fp8_pipeline") else null,
            .attn_slide = attn_slide,
            .prep = try mod.function("tf_ink2_prep"),
            .prep_fp8 = try mod.function("tf_ink2_prep_fp8"),
            // Faster rounds can change Draft's verify widths, which can flip a near tie in greedy decoding.
            .decode_batch = if (decode_batch) |on| (if (on) .all else .off) else if (sm >= 120) .sampled else .off,
            .decode_conv_prep = try @import("sys").environment.read(bool, "TF_INKLING2_DECODE_KV_CONV_PREP", sm >= 120),
            .decode_prep = .{ try mod.function("tf_ink2_decode_prep"), try mod.function("tf_ink2_decode_prep_fp8") },
            .decode_attn = .{ try mod.function("tf_ink2_decode_attn"), try mod.function("tf_ink2_decode_attn_fp8") },
            .rel_table = try mod.function("tf_ink2_rel_table"),
            .rel_table_tiles = if (tiled) try mod.function("tf_ink2_rel_table_tiles") else null,
            .attn = try mod.function("tf_ink2_attn"),
            .attn_fp8 = try mod.function("tf_ink2_attn_fp8"),
            .attn_fold = try mod.function("tf_ink2_attn_fold"),
            .attn_fold_fp8 = try mod.function("tf_ink2_attn_fold_fp8"),
            .merge = try mod.function("tf_ink2_merge"),
        };
        if (k.attn_prompt_pipeline) |f| try f.allowDynamicShared(pipeline_shared);
        if (k.attn_slide_pipeline) |f| try f.allowDynamicShared(pipeline_shared);
        if (pipeline) {
            const ordered = try environment.read(bool, "TF_INKLING2_EXL3_GM_ORDERED", false);
            const qk = try environment.read(bool, "TF_INKLING2_PROMPT_FP8_QK", sm >= 120 and !ordered);
            const widen = try environment.read(bool, "TF_INKLING2_PROMPT_FP8_WIDEN", sm >= 120);
            const fused = try environment.read(bool, "TF_INKLING2_PROMPT_REL_BIAS", sm >= 120);
            k.score = if (qk and widen) try PromptScore.load(pmod, slide_on, "qk_widen", false) else if (qk)
                try PromptScore.load(pmod, slide_on, "qk", false)
            else if (widen)
                try PromptScore.load(pmod, slide_on, "widen", false)
            else
                null;
            if (fused) try k.enableFusedPrompt(qk, widen);
        }
        k.trim_prompt_grid = try environment.read(bool, "TF_INKLING2_PROMPT_GRID_TRIM", sm >= 120);
        if (try environment.read(bool, "TF_INKLING2_ATTN_FP8_PREFETCH", true)) {
            if (sm >= 120) try k.enableFp8PrefetchSplit() else try k.enableFp8Prefetch();
        }
        return k;
    }

    pub fn enableFusedPrompt(k: *Kernels, qk: bool, widen: bool) !void {
        const slide = k.attn_slide != null;
        k.fused_score = if (qk and widen)
            try PromptScore.load(k.pmod, slide, "rel_qk_widen", true)
        else if (qk)
            try PromptScore.load(k.pmod, slide, "rel_qk", true)
        else if (widen)
            try PromptScore.load(k.pmod, slide, "rel_widen", true)
        else
            try PromptScore.load(k.pmod, slide, "rel", true);
    }

    pub fn enableFp8Prefetch(k: *Kernels) !void {
        const f = try k.mod.function("tf_ink2_attn_fp8_prefetch");
        try f.allowDynamicShared(prefetch_shared_fp8);
        k.attn_fp8_prefetch = f;
        const batched = try k.mod.function("tf_ink2_decode_attn_fp8_prefetch");
        try batched.allowDynamicShared(prefetch_shared_fp8);
        k.decode_attn_prefetch = batched;
        k.prefetch_shared = prefetch_shared_fp8;
    }

    pub fn enableFp8PrefetchSplit(k: *Kernels) !void {
        const f = try k.mod.function("tf_ink2_attn_fp8_split");
        try f.allowDynamicShared(prefetch_split_shared_fp8);
        k.attn_fp8_prefetch = f;
        const batched = try k.mod.function("tf_ink2_decode_attn_fp8_split");
        try batched.allowDynamicShared(prefetch_split_shared_fp8);
        k.decode_attn_prefetch = batched;
        k.prefetch_shared = prefetch_split_shared_fp8;
    }

    pub fn unload(k: *Kernels) void {
        k.pmod.unload();
        k.mod.unload();
        k.* = undefined;
    }
};

/// The constants tf_ink2_prep takes from config.json.
pub const Prep = struct { qk_clip: f32, rel_clip: f32, floor: f32, alpha: f32, eps: f32 };

/// The rows' device inputs and outputs (addresses); row arrays are `rows` long, the caches the layer's.
pub const Rows = struct {
    rows: u32,
    heads: u32,
    kv_heads: u32,
    pos: u64,
    seg_of: u64,
    segs: u64,
    tiles: u64,
    n_tiles: u32,
    last_pos: u32, // the call's latest row position (a global layer's chunks run to it)
    streams: u32 = 1, // segments in `segs`: one stream's prompt rows take the prompt kernel
    sliding_prompt: bool = false,
    decode: bool = false,
    active_global_subs: u32 = 0,
    prompt_last_pos: ?u32 = null,
    relative: ?struct { state: u64, projection: u64 } = null,
};

fn int(x: anytype) c_int {
    return @intCast(x);
}

fn go(f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, threads: u32, a: *cuda.Args) !void {
    try goShared(f, s, grid, threads, 0, a);
}

fn goShared(f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, threads: u32, shared: u32, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads }, .shared = shared }, s, a);
}

fn chunkAttention(k: *const Kernels, s: cuda.Stream, r: Rows, kv: Cache, z: u32, a: *cuda.Args) !void {
    const grid: cuda.Dim3 = .{ .x = r.n_tiles, .y = r.kv_heads, .z = z };
    const prefetch = if (r.decode and kv.format == .fp8) k.attn_fp8_prefetch else null;
    if (prefetch) |f| return goShared(f, s, grid, 128, k.prefetch_shared, a);
    try go(if (kv.format == .fp8) k.attn_fp8 else k.attn, s, grid, 128, a);
}

/// q, rel (per head) and k, v (per key head, written to the caches at pos % ring) from the projections' rows.
pub fn prep(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, c: Prep, raw: [4]u64, scales: [2]u64, q: u64, rel: u64, kv: Cache) !void {
    var a: cuda.Args = .{};
    for (raw) |v| a.add(v);
    for (scales) |v| a.add(v);
    for ([_]u64{ r.pos, r.seg_of, r.segs, q, rel, kv.k, kv.v }) |v| a.add(v);
    a.add(int(r.heads));
    a.add(int(r.kv_heads));
    a.add(int(l.ring));
    a.add(int(@intFromBool(l.tau)));
    for ([_]f32{ c.qk_clip, c.rel_clip, c.floor, c.alpha, c.eps }) |v| a.add(v);
    try go(if (kv.format == .fp8) k.prep_fp8 else k.prep, s, .{ .x = r.rows, .y = r.heads + 2 * r.kv_heads }, 32, &a);
}

// Adapted from MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold @ 7defca9, 0020, MiaAI Lab, Apache-2.0.
pub fn prepKvOnly(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, c: Prep, raw: [2]u64, kv: Cache) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ 0, raw[0], raw[1], 0, 0, 0, r.pos, r.seg_of, r.segs, 0, 0, kv.k, kv.v }) |v| a.add(v);
    a.add(int(0));
    a.add(int(r.kv_heads));
    a.add(int(l.ring));
    a.add(int(@intFromBool(l.tau)));
    for ([_]f32{ c.qk_clip, c.rel_clip, c.floor, c.alpha, c.eps }) |v| a.add(v);
    try go(if (kv.format == .fp8) k.prep_fp8 else k.prep, s, .{ .x = r.rows, .y = 2 * r.kv_heads }, 32, &a);
}

pub fn prepQOnly(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, c: Prep, raw: [2]u64, scales: [2]u64, q: u64, rel: u64, kv: Cache) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ raw[0], 0, 0, raw[1], scales[0], scales[1], r.pos, r.seg_of, r.segs, q, rel, 0, 0 }) |v| a.add(v);
    a.add(int(r.heads));
    a.add(int(r.kv_heads));
    a.add(int(l.ring));
    a.add(int(@intFromBool(l.tau)));
    for ([_]f32{ c.qk_clip, c.rel_clip, c.floor, c.alpha, c.eps }) |v| a.add(v);
    try go(if (kv.format == .fp8) k.prep_fp8 else k.prep, s, .{ .x = r.rows, .y = r.heads }, 32, &a);
}

/// Graph nodes own a copy of these addresses and row ranges. Segment positions and page tables are replay inputs.
pub const DecodePart = extern struct {
    k_cache: u64,
    v_cache: u64,
    k_state: u64,
    v_state: u64,
    k_hist: u64,
    v_hist: u64,
    row0: i32,
    rows: i32,
};

pub const DecodeParts = extern struct {
    part: [@import("loop.zig").max_slots]DecodePart,
};

pub const DecodePrep = struct {
    raw: [4]u64,
    scales: [2]u64,
    q: u64,
    rel: u64,
    weights: [2]u64,
    dynamic: [2]u64,
};

pub fn prepDecode(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, c: Prep, d: DecodePrep, parts: DecodeParts, widest: u32, fp8: bool) !void {
    var a: cuda.Args = .{};
    for (d.raw ++ d.scales ++ [_]u64{ r.segs, d.q, d.rel }) |v| a.add(v);
    for ([_]u32{ r.heads, r.kv_heads, l.ring, @intFromBool(l.tau) }) |v| a.add(int(v));
    for ([_]f32{ c.qk_clip, c.rel_clip, c.floor, c.alpha, c.eps }) |v| a.add(v);
    for (d.weights ++ d.dynamic) |v| a.add(v);
    a.add(parts);
    try go(k.decode_prep[@intFromBool(fp8)], s, .{ .x = widest, .y = r.heads + 2 * r.kv_heads, .z = r.streams }, 32, &a);
}

pub const DecodeAttention = struct { q: u64, tab: u64, part_o: u64, part_ml: u64, sink: u64, gate: u64, out: u64 };

/// Each part has its own tiles, but all use disjoint slices indexed by the original packed row number.
pub fn attendDecode(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, stride: u32, d: DecodeAttention, parts: DecodeParts, fp8: bool) !void {
    const per: u32 = if (l.window == 0) subs else 1;
    const slots_rh = stride * per;
    const z = if (l.window == 0) (if (r.active_global_subs > 0) @min(slots_rh, r.active_global_subs) else slots_rh) else tileChunks(r.heads / r.kv_heads, l);
    var a: cuda.Args = .{};
    for ([_]u64{ d.q, d.tab, r.segs, d.part_o, d.part_ml }) |v| a.add(v);
    for ([_]u32{ r.heads, r.kv_heads, l.ring, l.window, l.chunk, slots_rh }) |v| a.add(int(v));
    a.add(@as(f32, 1.0 / @sqrt(@as(f32, head_dim))));
    a.add(int(@intFromBool(per > 1)));
    a.add(int(r.n_tiles));
    a.add(parts);
    const grid: cuda.Dim3 = .{ .x = r.n_tiles * r.streams, .y = r.kv_heads, .z = z };
    const prefetch = if (fp8) k.decode_attn_prefetch else null;
    if (prefetch) |f| {
        try goShared(f, s, grid, 128, k.prefetch_shared, &a);
    } else {
        try go(k.decode_attn[@intFromBool(fp8)], s, grid, 128, &a);
    }
    try merge(k, s, r, l, slots_rh, per, d.part_o, d.part_ml, d.sink, d.gate, d.out);
}

/// The bias table of each (row, head): its rel vector against the layer's rel_logits_proj [16][1024].
pub fn relTable(k: *const Kernels, s: cuda.Stream, r: Rows, rel: u64, proj: u64, tab: u64) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ rel, proj, tab }) |v| a.add(v);
    const head_rows = r.rows * r.heads;
    if (r.rows >= 2) if (k.rel_table_tiles) |f| {
        a.add(int(head_rows));
        return go(f, s, .{ .x = (head_rows + 7) / 8, .y = 4 }, 256, &a);
    };
    try go(k.rel_table, s, .{ .x = head_rows }, 256, &a);
}

/// Attention into chunk partials (`stride` a row and head; a split call's sub-chunks), then the ordered merge.
pub fn attend(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, stride: u32, slots: usize, q: u64, kv: Cache, tab: u64, part_o: u64, part_ml: u64, sink: u64, gate: u64, out: u64) !void {
    const last = if (r.decode) null else r.prompt_last_pos;
    const z = slotsFor(l, (last orelse r.last_pos) + 1);
    if (z > stride) return error.Inkling2Partials;
    const scale: f32 = 1.0 / @sqrt(@as(f32, head_dim));
    const pipeline = kv.format == .fp8 and !r.decode and r.rows >= 64;
    const sliding = l.window != 0 and r.sliding_prompt and k.attn_slide != null;
    const prompt = r.streams == 1 and (sliding or (l.window == 0 and !split(r, stride, slots)));
    const eligible = pipeline and prompt and r.relative != null;
    const fused = eligible and r.rows > 128 and r.heads / r.kv_heads >= 3 and k.fused_score != null;
    const variant = if (fused) k.fused_score else if (eligible) k.score else null;
    const variant_shared: u32 = if (fused) fused_shared else pipeline_shared;
    const bias_input = if (fused) r.relative.?.state else tab;
    if (!fused) if (r.relative) |rel| try relTable(k, s, r, rel.state, rel.projection, tab);
    if (sliding and r.streams == 1) {
        if (k.attn_slide) |slide| {
            const fp8 = kv.format == .fp8;
            var p: cuda.Args = .{};
            for ([_]u64{ q, kv.k, kv.v, bias_input, r.segs, sink, gate, out }) |v| p.add(v);
            for ([_]u32{ r.heads, r.kv_heads, l.ring, l.window, l.chunk }) |v| p.add(int(v));
            p.add(scale);
            const blocks = std.math.divCeil(u32, r.rows * (r.heads / r.kv_heads), prompt_pairs) catch unreachable;
            const grid: cuda.Dim3 = .{ .x = blocks, .y = r.kv_heads };
            if (variant) |v| {
                p.add(r.relative.?.projection);
                return goShared(v.sliding.?, s, grid, prompt_threads, variant_shared, &p);
            }
            if (pipeline) if (k.attn_slide_pipeline) |f| {
                return goShared(f, s, grid, prompt_threads, pipeline_shared, &p);
            };
            return goShared(slide[@intFromBool(fp8)], s, .{ .x = blocks, .y = r.kv_heads }, prompt_threads, if (fp8) prompt_shared_fp8 else prompt_shared, &p);
        }
    }
    var a: cuda.Args = .{};
    for ([_]u64{ q, kv.k, kv.v, tab, r.segs, r.tiles, part_o, part_ml }) |v| a.add(v);
    var slots_rh = stride; // partials a row and head
    var per: u32 = 1; // partials a chunk: its sub-chunks' when split
    if (l.window > 0) {
        for ([_]u32{ r.heads, r.kv_heads, l.ring, l.window, l.chunk, 0, stride }) |v| a.add(int(v));
        a.add(scale);
        a.add(int(0));
        try chunkAttention(k, s, r, kv, tileChunks(r.heads / r.kv_heads, l), &a);
    } else if (split(r, stride, slots)) {
        // every sub-chunk of `stride` chunks (past the rows return at once), so graphs replay by stride
        per = subs;
        slots_rh = stride * subs;
        for ([_]u32{ r.heads, r.kv_heads, l.ring, 0, l.chunk, 0, slots_rh }) |v| a.add(int(v));
        a.add(scale);
        a.add(int(1));
        try chunkAttention(k, s, r, kv, if (r.active_global_subs > 0) @min(slots_rh, r.active_global_subs) else slots_rh, &a);
    } else if (r.streams == 1) { // one stream's rows: 128 pairs a block share each K/V tile, the fold's bits
        var p: cuda.Args = .{};
        for ([_]u64{ q, kv.k, kv.v, bias_input, r.segs, part_o, part_ml }) |v| p.add(v);
        for ([_]u32{ r.heads, r.kv_heads, l.ring, l.chunk, 0, stride }) |v| p.add(int(v));
        p.add(scale);
        const fast = if (pipeline) k.attn_prompt_pipeline else null;
        const blocks = std.math.divCeil(u32, r.rows * (r.heads / r.kv_heads), prompt_pairs) catch unreachable;
        const fp8 = kv.format == .fp8;
        const grid: cuda.Dim3 = .{ .x = blocks, .y = r.kv_heads, .z = if (k.trim_prompt_grid and last != null) z else stride };
        if (variant) |v| {
            p.add(r.relative.?.projection);
            try goShared(v.global, s, grid, prompt_threads, variant_shared, &p);
        } else {
            const f = fast orelse if (fp8) k.attn_prompt_fp8 else k.attn_prompt;
            const shared: u32 = if (fast != null) pipeline_shared else if (fp8) prompt_shared_fp8 else prompt_shared;
            try goShared(f, s, grid, prompt_threads, shared, &p);
        }
    } else { // a block a chunk, its sub-chunks folded in order
        for ([_]u32{ r.heads, r.kv_heads, l.ring, l.chunk, 0, stride }) |v| a.add(int(v));
        a.add(scale);
        try go(if (kv.format == .fp8) k.attn_fold_fp8 else k.attn_fold, s, .{ .x = r.n_tiles, .y = r.kv_heads, .z = stride }, 128, &a);
    }
    try merge(k, s, r, l, slots_rh, per, part_o, part_ml, sink, gate, out);
}

fn merge(k: *const Kernels, s: cuda.Stream, r: Rows, l: Layer, slots_rh: u32, per: u32, part_o: u64, part_ml: u64, sink: u64, gate: u64, out: u64) !void {
    var b: cuda.Args = .{};
    for ([_]u64{ part_o, part_ml, sink, gate, r.pos, out }) |v| b.add(v);
    for ([_]u32{ r.heads, l.window, l.chunk, 0, slots_rh, per }) |v| b.add(int(v));
    try go(k.merge, s, .{ .x = r.rows * r.heads }, head_dim, &b);
}

/// Whether a global call runs a block a sub-chunk: few rows, and partials for every row, head and sub-chunk.
pub fn split(r: Rows, stride: u32, slots: usize) bool {
    return r.rows <= split_rows and @as(usize, r.rows) * r.heads * stride * subs <= slots;
}

/// Chunks a sliding tile's keys span at most: its rows (64 pairs over `group` heads) plus the window before them.
pub fn tileChunks(group: u32, l: Layer) u32 {
    return (63 / group + l.window) / l.chunk + 2;
}

/// Partials a (row, head) needs on a layer for positions below `context`: a sliding row's window, every global chunk.
pub fn slotsFor(l: Layer, context: usize) u32 {
    if (l.window > 0) return (l.window - 1) / l.chunk + 2;
    return chunks(context - 1, l.chunk);
}

/// The key chunk block `z` of a tile reads (attention.cu): a sliding tile counts from its first row's first key.
pub fn tileChunk(l: Layer, first_pos: usize, z: usize) usize {
    return if (l.window > 0) ((first_pos + 1) -| l.window) / l.chunk + z else z;
}

/// The partial slot tf_ink2_attn stores chunk `c` of a row at `pos` in; null outside the row's keys (stores nothing).
pub fn partialSlot(l: Layer, c: usize, pos: usize) ?usize {
    const lo = if (l.window > 0) (pos + 1) -| l.window else 0;
    if (c < lo / l.chunk or c > pos / l.chunk) return null;
    return c - lo / l.chunk;
}

test {
    _ = @import("kernels_test.zig");
}
