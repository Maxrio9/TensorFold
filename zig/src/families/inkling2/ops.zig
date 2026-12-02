//! Inkling 2's glue kernels (inkling2/ops.cu): embedding, residual mix, row dots, router, SwiGLU epilogue, convs.
const std = @import("std");
const cuda = @import("cuda");

pub const max_blocks = 8;
pub const max_queries = 3;

/// ops.cu's MixArgs, field for field.
pub const MixArgs = extern struct {
    blocks: [max_blocks]u64 = @splat(0),
    partial: u64,
    query: u64,
    norm: [max_queries]u64 = @splat(0),
    out: u64,
    n_blocks: i32,
    partial_bf16: i32,
    nq: i32,
    rows: i32,
    c: i32,
    eps: f32,
};

/// ops.cu's ConvArgs, field for field.
pub const ConvArgs = extern struct {
    x: u64,
    state: u64,
    w: u64,
    dyn: u64 = 0,
    base: u64 = 0,
    resid: u64 = 0,
    out: u64 = 0,
    segs: u64 = 0, // int4 per stream: row0, rows, state slot (0: one stream)
    hist: u64 = 0, // fp32 [rows][c]: each row's input as the state keeps it (0: none)
    part_stride: i64 = 0, // elements between the ranks' partials of x (parts > 1)
    state_stride: i64 = 0, // elements between the streams' states
    parts: i32 = 1,
    x_bf16: i32 = 0,
    round_in: i32 = 0,
    heads: i32 = 1,
    c: i32,
    rows: i32,
    mode: i32,
};

/// ops.cu's GateUpArgs, field for field.
pub const GateUpArgs = extern struct {
    z: u64,
    pick: u64,
    svh_g: u64,
    svh_u: u64,
    suh_d: u64,
    xd: u64,
    p: i32,
    n: i32,
    sk: i32,
    experts: i32,
    gate_cap: f32,
    up_cap: f32,
};

pub const Kernels = struct {
    mod: cuda.Module,
    rows_mod: cuda.Module,
    rowdot_mma: bool,
    rowdot_tiles: cuda.Function,
    rowdot_tiles_bf16: ?cuda.Function,
    rowdot_tiles_bf16_16: ?cuda.Function,
    rowdot_cap: ?cuda.Function,
    rowdot_tiles_cap: ?cuda.Function,
    rowdot_tiles_cap16: ?cuda.Function,
    rowdot_vec: ?cuda.Function,
    stable_decode_arithmetic: bool,
    prompt_tail: cuda.Function,
    embed: cuda.Function,
    mix: cuda.Function,
    mix_rows: cuda.Function,
    rowdot: cuda.Function,
    topk: cuda.Function,
    topk_warp: ?cuda.Function,
    warp_router: bool,
    prune_picks: ?cuda.Function,
    moe_topk: u32,
    moe_batch_prune: bool,
    moe_keep_min: u32,
    moe_min_wt: u32,
    gateup: cuda.Function,
    conv: cuda.Function,
    conv_vec4: ?cuda.Function,
    decode_conv: cuda.Function,
    softcap: cuda.Function,
    top1: cuda.Function,
    tobf: cuda.Function,
    put_words: cuda.Function,
    rewind: cuda.Function,
    race1: cuda.Function,
    headx: @import("loop_bf16x.zig").Fns,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        const stable_decode_arithmetic = try @import("sys").environment.read(bool, "TF_INKLING2_DECODE_STABLE_ARITHMETIC", false);
        var mod = try cuda.Module.load(d, cuda.kernels.inkling2_ops);
        errdefer mod.unload();
        var rows_mod = try cuda.Module.load(d, cuda.kernels.inkling2_rows);
        errdefer rows_mod.unload();
        const warp_router = try @import("sys").environment.read(bool, "TF_INKLING2_TOPK_WARP", true);
        const rowdot_mma = try d.currentCapability() >= 120;
        return .{
            .mod = mod,
            .rowdot_mma = rowdot_mma,
            .stable_decode_arithmetic = stable_decode_arithmetic,
            .rows_mod = rows_mod,
            .rowdot_tiles = try rows_mod.function("tf_ink2_rowdot_tiles"),
            .rowdot_tiles_bf16 = if (rowdot_mma)
                try rows_mod.function("tf_ink2_rowdot_tiles_bf16")
            else
                null,
            .rowdot_tiles_bf16_16 = if (rowdot_mma)
                rows_mod.function("tf_ink2_rowdot_tiles_bf16_16") catch null
            else
                null,
            .rowdot_cap = rows_mod.function("tf_ink2_rowdot_cap") catch null,
            .rowdot_tiles_cap = rows_mod.function("tf_ink2_rowdot_tiles_cap") catch null,
            .rowdot_tiles_cap16 = if (rowdot_mma) rows_mod.function("tf_ink2_rowdot_tiles_cap16") catch null else null,
            .rowdot_vec = rows_mod.function("tf_ink2_rowdot_vec") catch null,
            .prompt_tail = try rows_mod.function("tf_ink2_prompt_tail"),
            .embed = try mod.function("tf_ink2_embed"),
            .mix = try mod.function("tf_ink2_mix"),
            .mix_rows = try mod.function("tf_ink2_mix_rows"),
            .rowdot = try mod.function("tf_ink2_rowdot"),
            .topk = try mod.function("tf_ink2_topk"),
            .topk_warp = mod.function("tf_ink2_topk_warp") catch null,
            .warp_router = warp_router,
            .prune_picks = mod.function("tf_ink2_prune_picks") catch null,
            .moe_topk = try @import("sys").environment.read(u32, "TF_INKLING2_MOE_TOPK", 0),
            .moe_batch_prune = try @import("sys").environment.read(bool, "TF_INKLING2_MOE_BATCH_PRUNE", false),
            .moe_keep_min = try @import("sys").environment.read(u32, "TF_INKLING2_MOE_KEEP_MIN", 4),
            .moe_min_wt = try @import("sys").environment.read(u32, "TF_INKLING2_MOE_MIN_WT", 100),
            .gateup = try mod.function("tf_ink2_gateup"),
            .conv = try mod.function("tf_ink2_conv"),
            .conv_vec4 = mod.function("tf_ink2_conv_vec4") catch null,
            .decode_conv = try mod.function("tf_ink2_decode_conv"),
            .softcap = try mod.function("tf_ink2_softcap"),
            .top1 = try mod.function("tf_ink2_top1"),
            .tobf = try mod.function("tf_ink2_tobf"),
            .put_words = try mod.function("tf_ink2_put_words"),
            .rewind = try mod.function("tf_ink2_conv_rewind"),
            .race1 = try mod.function("tf_ink2_race1"),
            .headx = try @import("loop_bf16x.zig").load(mod),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.rows_mod.unload();
        k.mod.unload();
        k.* = undefined;
    }
};

fn int(x: anytype) i32 {
    return @intCast(x);
}

fn go(f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, threads: u32, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads } }, s, a);
}

/// Embedding rows of `ids` (int32 on the device) through embed_norm into bf16 [rows, c].
pub fn embed(k: *const Kernels, s: cuda.Stream, ids: u64, rows: usize, table: u64, norm: u64, out: u64, c: usize, eps: f32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ ids, table, norm, out }) |v| a.add(v);
    a.add(int(c));
    a.add(eps);
    try go(k.embed, s, .{ .x = @intCast(rows) }, 256, &a);
}

/// The residual mix of each row and query, normed: a block a row.
pub fn mix(k: *const Kernels, s: cuda.Stream, m: MixArgs) !void {
    if (m.c > 10 * 512 or @rem(m.c, 128) != 0) return error.Inkling2MixWidth; // ops.cu: kMixCache x 512 columns, 16-byte copies
    const pe: usize = if (m.partial_bf16 != 0) 2 else 4;
    const stage_cols: usize = if (m.c <= 2304) @intCast(m.c) else if (m.rows <= 16) 2048 else 0;
    const dyn_smem: u32 = if (stage_cols > 0 and m.n_blocks >= 0 and m.n_blocks <= max_blocks)
        @intCast((@as(usize, @intCast(m.n_blocks)) * 2 + pe) * stage_cols)
    else
        0;
    var a: cuda.Args = .{};
    a.add(m);
    try cuda.launch.launch(if (m.rows <= 16) k.mix else k.mix_rows, .{ .grid = .{ .x = @intCast(m.rows) }, .block = .{ .x = 512 }, .shared = dyn_smem }, s, &a); // equal bits either way
}

/// out[row, j] = x[row] . w[j] over `c` (bf16 in), `j` outputs a row, bf16 or fp32 out, sigmoid when `sigmoid`.
pub fn rowdot(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, out: u64, rows: usize, j: usize, c: usize, out_bf16: bool, sigmoid: bool) !void {
    return rowdotWithTiles(k, s, x, w, out, rows, j, c, out_bf16, sigmoid, 32);
}

/// The router and dynamic convolution taps can keep the solo row's sums across decode widths.
pub fn rowdotDecode(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, out: u64, rows: usize, j: usize, c: usize, sigmoid: bool, decode: bool) !void {
    const tiled_from: usize = if (decode and k.stable_decode_arithmetic) std.math.maxInt(usize) else 32;
    return rowdotWithTiles(k, s, x, w, out, rows, j, c, false, sigmoid, tiled_from);
}

pub fn unembed(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, out: u64, rows: usize, j: usize, c: usize, decode: bool) !void {
    try rowdotWithTiles(k, s, x, w, out, rows, j, c, false, false, if (decode and k.rowdot_mma) 2 else 32);
}

/// Fused unembed + roundBf16 + softcap; returns true when applied (caller skips roundBf16 and softcap).
pub fn unembedCap(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, out: u64, rows: usize, j: usize, c: usize, decode: bool, cap: f32) !bool {
    if (k.rowdot_mma and !k.stable_decode_arithmetic and cap > 0) {
        if (rows <= 8 and (x | w) % 16 == 0 and c % 256 == 0) {
            if (k.rowdot_cap) |f| {
                var a: cuda.Args = .{};
                for ([_]u64{ x, w, out }) |v| a.add(v);
                for ([_]i32{ int(rows), int(j), int(c) }) |v| a.add(v);
                a.add(cap);
                try go(f, s, .{ .x = 1, .y = @intCast((j + 7) / 8) }, 256, &a);
                return true;
            }
        }
        const tiled_from: usize = if (decode) 2 else 32;
        if (rows >= tiled_from and (x | w) % 16 == 0 and c % 16 == 0) {
            if (rows <= 16 and c % 64 == 0) {
                if (k.rowdot_tiles_cap16) |f| {
                    var a: cuda.Args = .{};
                    for ([_]u64{ x, w, out }) |v| a.add(v);
                    for ([_]i32{ int(rows), int(j), int(c), 0 }) |v| a.add(v);
                    a.add(cap);
                    try go(f, s, .{ .x = 1, .y = @intCast((j + 63) / 64) }, 128, &a);
                    return true;
                }
            }
            if (k.rowdot_tiles_cap) |f| {
                var a: cuda.Args = .{};
                for ([_]u64{ x, w, out }) |v| a.add(v);
                for ([_]i32{ int(rows), int(j), int(c), 0 }) |v| a.add(v);
                a.add(cap);
                try go(f, s, .{ .x = @intCast((rows + 63) / 64), .y = @intCast((j + 63) / 64) }, 128, &a);
                return true;
            }
        }
    }
    try unembed(k, s, x, w, out, rows, j, c, decode);
    return false;
}

fn rowdotWithTiles(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, out: u64, rows: usize, j: usize, c: usize, out_bf16: bool, sigmoid: bool, tiled_from: usize) !void {
    if (k.rowdot_mma and !k.stable_decode_arithmetic and out_bf16 and (x | w) % 16 == 0) {
        if (rows >= 17 and j >= 128 and c % 16 == 0) {
            if (k.rowdot_tiles_bf16) |f| {
                var a: cuda.Args = .{};
                for ([_]u64{ x, w, out }) |v| a.add(v);
                for ([_]i32{ int(rows), int(j), int(c), @intFromBool(sigmoid) }) |v| a.add(v);
                return go(f, s, .{ .x = @intCast((rows + 63) / 64), .y = @intCast((j + 63) / 64) }, 128, &a);
            }
        } else if (rows >= 9 and rows <= 16 and j >= 256 and c % 64 == 0) {
            if (k.rowdot_tiles_bf16_16) |f| {
                var a: cuda.Args = .{};
                for ([_]u64{ x, w, out }) |v| a.add(v);
                for ([_]i32{ int(rows), int(j), int(c), @intFromBool(sigmoid) }) |v| a.add(v);
                return go(f, s, .{ .x = 1, .y = @intCast((j + 63) / 64) }, 128, &a);
            }
        }
    }
    var a: cuda.Args = .{};
    for ([_]u64{ x, w, out }) |v| a.add(v);
    if (rows >= tiled_from and (x | w) % 16 == 0 and c % (if (k.rowdot_mma) @as(usize, 16) else 128) == 0) {
        const tiled: ?cuda.Function = if (!out_bf16)
            k.rowdot_tiles
        else if (rows > 128 and j >= 128)
            k.rowdot_tiles_bf16
        else
            null;
        if (tiled) |f| {
            for ([_]i32{ int(rows), int(j), int(c), @intFromBool(sigmoid) }) |v| a.add(v);
            const mr: usize = if (k.rowdot_mma) 64 else 32;
            const nr: usize = if (k.rowdot_mma) 64 else 16;
            return go(f, s, .{ .x = @intCast((rows + mr - 1) / mr), .y = @intCast((j + nr - 1) / nr) }, if (k.rowdot_mma) 128 else 256, &a);
        }
    }
    if (k.rowdot_mma and rows >= 2 and rows <= 128 and (x | w) % 16 == 0 and c % 256 == 0) {
        if (k.rowdot_vec) |f| {
            var va: cuda.Args = .{};
            for ([_]u64{ x, w, out }) |v| va.add(v);
            for ([_]i32{ int(rows), int(j), int(c), @intFromBool(out_bf16), @intFromBool(sigmoid) }) |v| va.add(v);
            try go(f, s, .{ .x = @intCast((rows + 7) / 8), .y = @intCast((j + 3) / 4) }, 128, &va);
            return;
        }
    }
    for ([_]i32{ int(j), int(c), @intFromBool(out_bf16), @intFromBool(sigmoid) }) |v| a.add(v);
    try go(k.rowdot, s, .{ .x = @intCast(rows), .y = @intCast((j + 7) / 8) }, 256, &a);
}

/// The router's picks and weights from fp32 sigmoid scores [rows, experts] and the selection bias.
pub fn topk(k: *const Kernels, s: cuda.Stream, scores: u64, bias: u64, pick: u64, wts: u64, rows: usize, experts: usize, top: usize, scale: f32) !void {
    try topkWithWarp(k, s, scores, bias, pick, wts, rows, experts, top, scale, false);
}

/// Mini decode may use one warp per router row at up to 256 experts.
pub fn topkWithWarp(k: *const Kernels, s: cuda.Stream, scores: u64, bias: u64, pick: u64, wts: u64, rows: usize, experts: usize, top: usize, scale: f32, warp: bool) !void {
    if (experts > 512 * 8 or top > 32) return error.Inkling2RouterShape;
    var a: cuda.Args = .{};
    for ([_]u64{ scores, bias, pick, wts }) |v| a.add(v);
    a.add(int(experts));
    a.add(int(top));
    a.add(scale);
    if (warp and experts <= 256) {
        const f = k.topk_warp orelse return error.Inkling2WarpRouterKernels;
        a.add(int(rows));
        return go(f, s, .{ .x = @intCast((rows + 3) / 4) }, 128, &a);
    }
    try go(k.topk, s, .{ .x = @intCast(rows) }, 512, &a);
}

/// Optional decode expert pruning (fixed top-K or batch-aware frequency/weight pruning) setting dropped slots to `experts`.
pub fn prunePicks(k: *const Kernels, s: cuda.Stream, pick: u64, wts: u64, rows: usize, experts: usize, slots: usize) !void {
    if (rows == 0 or rows > 8 or slots != 8 or experts > 256) return;
    const f = k.prune_picks orelse return;
    var a: cuda.Args = .{};
    a.add(pick);
    a.add(wts);
    a.add(int(rows));
    a.add(int(experts));
    a.add(int(slots));
    a.add(int(k.moe_topk));
    a.add(int(@intFromBool(k.moe_batch_prune)));
    a.add(int(k.moe_keep_min));
    a.add(int(k.moe_min_wt));
    try go(f, s, .{ .x = 1 }, 64, &a);
}

/// The softcapped SwiGLU epilogue over `p` (row, slot) pairs, `n` wide: the grid of exl3_experts' gate/up epilogue.
pub fn gateup(k: *const Kernels, s: cuda.Stream, g: GateUpArgs) !void {
    var a: cuda.Args = .{};
    a.add(g);
    try go(k.gateup, s, .{ .x = @intCast(g.p), .y = @intCast(@divExact(g.n, 128)) }, 32, &a);
}

/// A short convolution over each of `streams` streams' rows, their states carried (ops.cu's tf_ink2_conv).
pub fn conv(k: *const Kernels, s: cuda.Stream, c: ConvArgs, streams: usize) !void {
    var a: cuda.Args = .{};
    a.add(c);
    if (k.conv_vec4) |vec| {
        if (streams == 1 and c.segs == 0 and c.parts == 1 and c.hist == 0 and c.rows >= 64 and @rem(c.c, 4) == 0 and
            (c.dyn == 0 or (c.heads > 0 and @rem(c.c, c.heads) == 0 and @rem(@divExact(c.c, c.heads), 4) == 0)) and
            (c.x | c.state | c.w | c.dyn | c.base | c.resid | c.out) % 16 == 0)
        {
            const z: u32 = @intCast(std.math.divCeil(i32, c.rows, 64) catch unreachable);
            try go(vec, s, .{ .x = @intCast(std.math.divCeil(i32, c.c, 512) catch unreachable), .y = 1, .z = z }, 128, &a);
            return;
        }
    }
    // a stream's rows in blocks of 32 (blocks past a stream's rows return at once)
    const z: u32 = @intCast(std.math.divCeil(i32, c.rows, 32) catch unreachable);
    try go(k.conv, s, .{ .x = @intCast(std.math.divCeil(i32, c.c, 128) catch unreachable), .y = @intCast(streams), .z = z }, 128, &a);
}

pub const ConvPart = extern struct { state: u64, hist: u64, row0: i32, rows: i32 };
pub const ConvParts = extern struct { part: [@import("loop.zig").max_slots]ConvPart };

/// Decode parts each run one chronological convolution block along the row dimension.
pub fn convDecode(k: *const Kernels, s: cuda.Stream, c: ConvArgs, parts: ConvParts, streams: usize) !void {
    var a: cuda.Args = .{};
    a.add(c);
    a.add(parts);
    try go(k.decode_conv, s, .{ .x = @intCast(std.math.divCeil(i32, c.c, 128) catch unreachable), .y = @intCast(streams) }, 128, &a);
}

/// ops.cu's RewindSite: a conv site's slot-0 state, byte offsets of its rows in a hist and in a slot's backup, its C.
pub const RewindSite = extern struct { state: u64, hist: i64, backup: i64, c: i32, pad: i32 = 0 };

/// A slot's last window keeps `n` rows: every site's state from its backup (`backup`: the slot's) and `hist` rows.
pub fn rewind(k: *const Kernels, s: cuda.Stream, sites: u64, n_sites: usize, widest: usize, backup: u64, hist: u64, slot: usize, row0: usize, n: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ sites, backup, hist }) |v| a.add(v);
    for ([_]i32{ int(slot), int(row0), int(n) }) |v| a.add(v);
    try go(k.rewind, s, .{ .x = @intCast((widest + 127) / 128), .y = @intCast(n_sites) }, 128, &a);
}

/// tanh(x / cap) * cap over `n` fp32 logits in place.
pub fn softcap(k: *const Kernels, s: cuda.Stream, x: u64, n: usize, cap: f32) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(@as(i64, @intCast(n)));
    a.add(cap);
    try go(k.softcap, s, .{ .x = @intCast((n + 255) / 256) }, 256, &a);
}

/// Each of `rows` fp32 rows (`stride` apart): its largest value among the first `n` (lowest id on ties), id + `base`.
pub fn top1(k: *const Kernels, s: cuda.Stream, x: u64, rows: usize, stride: usize, n: usize, base: usize, val: u64, id: u64) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(@as(i64, @intCast(stride)));
    a.add(int(n));
    a.add(int(base));
    a.add(val);
    a.add(id);
    try go(k.top1, s, .{ .x = @intCast(rows) }, 1024, &a);
}

/// One fp32 row's keyed Gumbel race at position `pos` (sample.cu's keys, ids `base` + i): best score and id.
pub fn race1(k: *const Kernels, s: cuda.Stream, x: u64, n: usize, base: usize, seed: u64, inv_t: f32, pos: usize, val: u64, id: u64) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(int(n));
    a.add(int(base));
    a.add(seed);
    a.add(inv_t);
    a.add(@as(u32, @intCast(pos)));
    a.add(val);
    a.add(id);
    try go(k.race1, s, .{ .x = 1 }, 1024, &a);
}

/// `rows` fp32 rows into bf16 rows of `out` at column `col0`: `n` columns rounded, the rest of `width` set to -inf.
pub fn tobf(k: *const Kernels, s: cuda.Stream, x: u64, rows: usize, stride: usize, n: usize, out: u64, out_stride: usize, col0: usize, width: usize) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(@as(i64, @intCast(stride)));
    a.add(int(n));
    a.add(out);
    a.add(@as(i64, @intCast(out_stride)));
    a.add(@as(i64, @intCast(col0)));
    a.add(int(width));
    try go(k.tobf, s, .{ .x = @intCast((width + 255) / 256), .y = @intCast(rows) }, 256, &a);
}

/// ops.cu's Ink2Words: a link step's header and ids, passed by value.
pub const Words = extern struct { w: [96]u32 };

/// The first `n` of `words` to `dst` on the stream (no host buffer to keep alive).
pub fn putWords(k: *const Kernels, s: cuda.Stream, dst: u64, n: usize, words: Words) !void {
    var a: cuda.Args = .{};
    a.add(dst);
    a.add(int(n));
    a.add(words);
    try go(k.put_words, s, .{ .x = 1 }, 128, &a);
}

test "ops: the argument structs keep ops.cu's layouts" {
    try std.testing.expectEqual(@as(usize, 8 * 8 + 8 + 8 + 3 * 8 + 8 + 6 * 4), @sizeOf(MixArgs));
    try std.testing.expectEqual(@as(usize, 9 * 8 + 2 * 8 + 7 * 4 + 4), @sizeOf(ConvArgs));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(RewindSite));
    try std.testing.expectEqual(@as(usize, 6 * 8 + 6 * 4), @sizeOf(GateUpArgs));
}
