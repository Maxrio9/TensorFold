//! A BF16 Mini DFlash2 block on CUDA, using committed target features as its context.
const std = @import("std");
const cuda = @import("cuda");
const w_ = @import("dflash2_weights.zig");
const dspark = @import("dspark_cuda.zig");
const dsp = @import("dspark_ops.zig");
const engine = @import("loop_engine.zig");
const ops = @import("ops.zig");
const fp8 = @import("draft_fp8.zig");

const h = w_.hidden;
const block = w_.block;
const depth = block - 1;
const max_context_rows = 32;
const chunks = (w_.window + block - 2) / dsp.chunk + 2;
const top_words = 43;
const Session = dspark.Session;
pub const max_batch = 8;
const Rule = cuda.sample.Rule;

fn radixCheck() bool {
    return @import("sys").environment.read(bool, "TF_INKLING2_DFLASH2_RADIX_CHECK", false) catch false;
}

pub const Proposal = struct { slot: usize, pending: u32, n: usize, rule: ?u64, bv_rule: ?Rule = null, bv_export: bool = false, bv_keyed: bool = false };

const PtrBatch = extern struct { k: [max_batch]u64, v: [max_batch]u64 };
const Inputs = extern struct {
    walk: [max_batch][block]u32,
    position: [max_batch]i32,
    kv: [w_.layers]PtrBatch,
    rule: [max_batch]u64,
};

comptime {
    std.debug.assert(max_batch <= engine.max_slots and block == 8 and @sizeOf(Rule) == 32);
}

fn ring(context: usize) usize {
    const kept: usize = @min(context, w_.window - 1);
    return kept + block;
}

pub fn kvBytes(context: usize) usize {
    return w_.layers * ring(context) * 2 * w_.kv * 2;
}

pub fn partialBytes() usize {
    return max_batch * chunks * block * (w_.q * 4 + w_.heads * 8);
}

const Scratch = struct {
    taps: u64,
    mixed: u64,
    matrix: u64,
    accum: u64,
    residual: u64,
    normed: u64,
    conv: u64,
    delta: u64,
    q: u64,
    attn: u64,
    act: u64,
    partials: u64,
    maxima: u64,
    logits: u64,
    logits_f32: u64,
    top_parts: u64,
    top: u64,
    check_parts: u64,
    check_top: u64,
    check_counts: u64,
    projected: u64,
    ids: u64,
    scores: u64,
    inputs: u64,
    walk: u64,
    rules: u64,

    fn layout(base: u64, rows_per_pass: usize, bf16_head: bool, total: *usize) Scratch {
        const b = 2;
        const rows = max_batch * block;
        const tails = max_batch * depth;
        const hot = if (!bf16_head) @import("hotvocab.zig").count() else 0;
        const vocab = if (hot != 0) hot else w_.vocab;
        var s: Scratch = undefined;
        const sizes = .{
            .taps = dspark.sharedTapBytes(rows_per_pass),
            .conv = rows * h * b,
            .normed = rows * h * b,
            .logits = tails * vocab * b,
            .top_parts = cuda.sample.Draws.topkPartsBytes(vocab, w_.top_k, tails),
            .top = tails * top_words * 4,
            .check_parts = if (radixCheck()) cuda.sample.Draws.topkPartsBytes(vocab, w_.top_k, tails) else 0,
            .check_top = if (radixCheck()) @as(usize, tails * top_words * 4) else 0,
            .check_counts = if (radixCheck()) @as(usize, 8) else 0,
            .projected = tails * w_.rank * b,
            .ids = max_batch * w_.top_k * @sizeOf(i64),
            .scores = max_batch * w_.top_k * b,
            .inputs = @sizeOf(Inputs),
            .rules = max_batch * @sizeOf(Rule),
        };
        s.place(base, total, sizes);
        s.walk = s.inputs + @offsetOf(Inputs, "walk");
        // BF16 head logits reuse layer work after tail compaction; conversion completes before the next projection.
        const work = total.*;
        s.place(base, total, .{
            .mixed = max_context_rows * h * b,
            .matrix = @max(max_context_rows * h, rows * 2 * w_.inter) * b,
            .accum = @max(max_context_rows * h, rows * 2 * w_.inter) * 4,
            .residual = rows * h * b,
            .delta = rows * 4 * w_.groups * b,
            .q = rows * w_.q * b,
            .attn = rows * w_.q * b,
            .act = rows * w_.inter * b,
            .partials = max_batch * chunks * block * w_.q * 4,
            .maxima = max_batch * chunks * block * w_.heads * 8,
        });
        s.logits_f32 = if (bf16_head) base + work else 0;
        if (bf16_head) total.* = @max(total.*, work + std.mem.alignForward(usize, tails * w_.vocab * 4, 256));
        return s;
    }

    fn place(s: *Scratch, base: u64, total: *usize, sizes: anytype) void {
        inline for (@typeInfo(@TypeOf(sizes)).@"struct".field_names) |field| {
            @field(s, field) = base + total.*;
            total.* += std.mem.alignForward(usize, @field(sizes, field), 256);
        }
    }
};

pub fn scratchBytes(rows_per_pass: usize, bf16_head: bool) usize {
    var size: usize = 0;
    _ = Scratch.layout(0, rows_per_pass, bf16_head, &size);
    return size;
}

// A single proposal reuses the start of the batch staging area.
const SingleInputs = extern struct { walk: [block]u32, position: i32 };
const Single = struct { slot: usize, rule: ?u64 };
const Key = struct { batch: usize, n: usize, sampled: u8, bv_export: bool = false, single: ?Single = null };
const GraphCache = cuda.graph_cache.Cache(Key);

pub const Drafter = struct {
    w: w_.Weights,
    k: dsp.Kernels,
    dense: cuda.dense_rows.DenseRows,
    lane: ?cuda.qmmf.Lane,
    qk: [2]cuda.Function,
    attention: [2]cuda.Function,
    convolve: [2]cuda.Function,
    select: [2]cuda.Function,
    tail: cuda.Function,
    map_top: cuda.Function,
    compare_top: cuda.Function,
    stage_rules: cuda.Function,
    memory: cuda.DeviceBuffer,
    readback: ?cuda.HostBuffer,
    bv_readback: ?cuda.HostBuffer = null,
    scratch: Scratch,
    ring_size: usize,
    sessions: [engine.max_slots]Session = undefined,
    count: usize = 0,
    graph_engine: cuda.graph_cache.CudaEngine,
    graphs: ?GraphCache = null,
    single_graphs: ?GraphCache = null,

    /// Takes ownership of weights on success.
    pub fn init(d: *const cuda.Driver, w: w_.Weights, context: usize, rows_per_pass: usize) !Drafter {
        var k = try dsp.Kernels.load(d);
        errdefer k.unload();
        var dense = try cuda.dense_rows.DenseRows.load(d);
        errdefer dense.unload();
        var lane = try fp8.loadLane(d, w.fp8_layers or w.base != null);
        errdefer if (lane) |*l| l.unload();
        const bf16_head = w.base == null;
        var memory = try cuda.DeviceBuffer.alloc(d, scratchBytes(rows_per_pass, bf16_head));
        errdefer memory.free();
        var readback = try cuda.HostBuffer.alloc(d, @sizeOf(@FieldType(Inputs, "walk")));
        errdefer readback.free();
        var used: usize = 0;
        const select = if (w.predecessor.scales != 0) "tf_ink2_df_select8" else "tf_ink2_df_select";
        const select_batch = if (w.predecessor.scales != 0) "tf_ink2_df_select8_batch" else "tf_ink2_df_select_batch";
        var out: Drafter = .{
            .w = w,
            .k = k,
            .dense = dense,
            .lane = lane,
            .qk = .{ try k.mod.function("tf_ink2_df_qk"), try k.mod.function("tf_ink2_df_qk_batch") },
            .attention = .{ try k.mod.function("tf_ink2_df_attn_fast"), try k.mod.function("tf_ink2_df_attn_batch_fast") },
            .convolve = .{ try k.mod.function("tf_ink2_df_conv"), try k.mod.function("tf_ink2_df_conv_batch") },
            .select = .{ try k.mod.function(select), try k.mod.function(select_batch) },
            .tail = try k.mod.function("tf_ink2_df_tail"),
            .map_top = try k.mod.function("tf_ink2_df_map_top"),
            .compare_top = try k.mod.function("tf_ink2_df_compare_top"),
            .stage_rules = try k.mod.function("tf_ink2_df_rules"),
            .memory = memory,
            .readback = readback,
            .scratch = Scratch.layout(memory.ptr, rows_per_pass, bf16_head, &used),
            .ring_size = ring(context),
            .graph_engine = .{ .d = d },
        };
        if (radixCheck()) {
            const zeros = [_]u32{ 0, 0 };
            try memory.upload(out.scratch.check_counts - memory.ptr, std.mem.asBytes(&zeros));
        }
        try out.reserve(1);
        return out;
    }

    pub fn enableGraphs(d: *Drafter, a: std.mem.Allocator) void {
        d.graphs = .init(a, d.graph_engine.engine(), .{ .max = 2 * max_batch });
        d.graphs.?.name = "inkling2 mini dflash2 proposal";
        d.single_graphs = .init(a, d.graph_engine.engine(), .{ .max = 2 * max_batch });
        d.single_graphs.?.name = "inkling2 mini dflash2 single proposal";
    }

    pub fn reserve(d: *Drafter, count: usize) !void {
        const sizes: [w_.layers]usize = @splat(d.ring_size);
        while (d.count < count) {
            d.sessions[d.count] = try Session.initRings(d.memory.d, &sizes, 0);
            d.count += 1;
        }
    }

    pub fn deinit(d: *Drafter) void {
        if (d.single_graphs) |*g| g.deinit();
        if (d.graphs) |*g| g.deinit();
        if (d.bv_readback) |*readback| readback.free();
        if (d.readback) |*readback| readback.free();
        for (d.sessions[0..d.count]) |*session| session.memory.free();
        if (radixCheck()) {
            var counts: [2]u32 = .{ 0, 0 };
            if (d.memory.download(d.scratch.check_counts - d.memory.ptr, std.mem.asBytes(&counts))) |_| {
                std.log.info("DFlash2 radix check rows={d} mismatches={d}", .{ counts[0], counts[1] });
            } else |err| {
                std.log.err("DFlash2 radix check readback failed: {}", .{err});
            }
        }
        d.memory.free();
        if (d.lane) |*l| l.unload();
        d.dense.unload();
        d.k.unload();
        d.w.deinit();
    }

    fn project(d: *const Drafter, k: *const ops.Kernels, s: cuda.Stream, x: u64, w: fp8.Matrix, out: u64, rows: usize, n: usize, c: usize) !void {
        if (w.scales != 0) return d.lane.?.matmul(s, x, c, rows, w.lane(n, c), out, 0);
        const a = d.scratch.accum;
        try d.dense.rows(s, x, c, w.data, a, n, rows, n, c);
        try ops.tobf(k, s, a, rows, n, n, out, n, 0, n);
    }

    fn qkArgs(d: *const Drafter, session: ?*const Session, i: usize, heads: usize, pos: usize) dsp.QkArgs {
        const l = d.w.layer[i];
        return .{
            .x = d.scratch.matrix,
            .qw = l.q_norm,
            .kw = l.k_norm,
            .q = d.scratch.q,
            .kc = if (session) |r| r.k[i] else 0,
            .vc = if (session) |r| r.v[i] else 0,
            .ld = @intCast(heads * w_.dim + 2 * w_.kv),
            .hq = @intCast(heads),
            .hk = w_.kv_heads,
            .ring = @intCast(d.ring_size),
            .pos0 = @intCast(pos),
            .eps = w_.eps,
            .theta = w_.theta,
        };
    }

    pub fn absorb(d: *Drafter, session: *Session, k: *const ops.Kernels, s: cuda.Stream, from: u64, pos: usize, rows: usize) !void {
        if (pos != session.end) return error.DraftContextGap;
        const a = d.scratch;
        var offset = rows -| (w_.window - 1);
        while (offset < rows) {
            const n: usize = @min(rows - offset, max_context_rows);
            try d.project(k, s, from + offset * dspark.tap_stride, d.w.fuse, a.mixed, n, h, 4 * h);
            try dsp.addNorm(&d.k, s, a.mixed, 0, 0, 0, d.w.fuse_norm, a.matrix, n, h, w_.eps);
            // Keep the normalized fusion outside the projection output, which is reused by every layer.
            try d.memory.d.check(d.memory.d.api.cuMemcpyDtoDAsync_v2(a.mixed, a.matrix, n * h * 2, s.handle), "cuMemcpyDtoDAsync");
            for (d.w.layer, 0..) |l, i| {
                const kv_weights = l.qkv.afterRows(w_.q, h);
                try d.project(k, s, a.mixed, kv_weights, a.matrix, n, 2 * w_.kv, h);
                try dsp.qk(&d.k, s, d.qkArgs(session, i, 0, pos + offset), n);
            }
            offset += n;
        }
        session.end += rows;
        session.held_len = 0;
        session.bv_valid = false;
        session.bv_keyed = false;
    }

    fn launch(f: cuda.Function, s: cuda.Stream, x: usize, y: usize, z: usize, threads: u32, args: anytype) !void {
        var a: cuda.Args = .{};
        inline for (args) |arg| a.add(arg);
        const grid: cuda.Dim3 = .{ .x = @intCast(x), .y = @intCast(y), .z = @intCast(z) };
        try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads } }, s, &a);
    }

    fn attend(d: *const Drafter, s: cuda.Stream, session: ?*const Session, i: usize, batch: usize) !void {
        const a = d.scratch;
        const pos_offset: usize = if (session != null) @offsetOf(SingleInputs, "position") else @offsetOf(Inputs, "position");
        const position = a.inputs + pos_offset;
        const kv = a.inputs + @offsetOf(Inputs, "kv") + i * @sizeOf(PtrBatch);
        const qk = d.qkArgs(session, i, w_.heads, 0);
        const at: dsp.AttnArgs = .{
            .q = a.q,
            .kc = qk.kc,
            .vc = qk.vc,
            .po = a.partials,
            .pml = a.maxima,
            .T = block,
            .hq = w_.heads,
            .hk = w_.kv_heads,
            .ring = @intCast(d.ring_size),
            .lo = 0,
            .hi = 0,
            .c0 = 0,
            .scale = 1.0 / @sqrt(@as(f32, w_.dim)),
        };
        if (session != null) {
            try launch(d.qk[0], s, block, w_.heads + w_.kv_heads, 1, 64, .{ qk, position });
            try launch(d.attention[0], s, chunks, w_.kv_heads, 1, 128, .{ at, position, @as(i32, w_.window) });
        } else {
            try launch(d.qk[1], s, block, w_.heads + w_.kv_heads, batch, 64, .{ qk, position, kv });
            try launch(d.attention[1], s, chunks, w_.kv_heads, batch, 128, .{ at, position, @as(i32, w_.window), kv });
        }
        const heads = batch * block * w_.heads;
        try launch(d.k.merge, s, heads, 1, 1, 128, .{
            a.partials, a.maxima, @as(i32, chunks), @as(i32, @intCast(heads)), a.attn,
        });
    }

    fn convInput(d: *const Drafter, k: *const ops.Kernels, s: cuda.Stream, norm: u64, cv: w_.Conv, batch: usize, serial: bool) !void {
        const a = d.scratch;
        const rows = batch * block;
        try dsp.addNorm(&d.k, s, a.residual, 0, 0, 0, norm, a.normed, rows, h, w_.eps);
        try d.project(k, s, a.normed, cv.projection, a.delta, rows, 4 * w_.groups, h);
        try launch(d.convolve[@intFromBool(!serial)], s, block, batch, 1, 256, .{ a.normed, a.delta, cv.base, a.conv, @as(i32, h), @as(i32, 0) });
    }

    fn convOutput(d: *const Drafter, k: *const ops.Kernels, s: cuda.Stream, x: u64, matrix: fp8.Matrix, width: usize, cv: w_.Conv, batch: usize, serial: bool) !void {
        const a = d.scratch;
        try d.project(k, s, x, matrix, a.conv, batch * block, h, width);
        try launch(d.convolve[@intFromBool(!serial)], s, block, batch, 1, 256, .{ a.conv, a.delta, cv.base, a.residual, @as(i32, h), @as(i32, 1) });
    }

    fn selectStep(d: *const Drafter, s: cuda.Stream, i: usize, vocab: usize, key: Key, serial: bool) !void {
        const a = d.scratch;
        const p = d.w.predecessor;
        const q = d.w.successor;
        var args: cuda.Args = .{};
        for ([_]u64{ a.top, a.projected, p.data, q.data }) |ptr| args.add(ptr);
        if (p.scales != 0) {
            args.add(p.scales);
            args.add(q.scales);
        }
        for ([_]u64{ a.walk, a.ids, a.scores }) |ptr| args.add(ptr);
        args.add(@as(i32, @intCast(i)));
        args.add(@as(i32, @intCast(vocab)));
        args.add(@as(f32, w_.cap));
        if (!serial) args.add(@as(i32, @intCast(key.n)));
        args.add(if (key.bv_export) a.logits else @as(u64, 0));
        try cuda.launch.launch(d.select[@intFromBool(!serial)], .{
            .grid = .{ .x = @intCast(key.batch) },
            .block = .{ .x = 512 },
        }, s, &args);
    }

    pub const DraftProf = struct {
        layers_ms: f64 = 0,
        head_ms: f64 = 0,
        topk_map_ms: f64 = 0,
        project_ms: f64 = 0,
        select_ms: f64 = 0,
        download_ms: f64 = 0,
        total_ms: f64 = 0,
    };

    const Block = struct {
        d: *Drafter,
        m: *const engine.Model,
        k: *const engine.Kernels,
        key: Key,

        fn run(ptr: *anyopaque, s: cuda.Stream) anyerror!void {
            const b: *Block = @ptrCast(@alignCast(ptr));
            return runImpl(b, s, false, null);
        }

        fn runImpl(b: *Block, s: cuda.Stream, comptime prof_on: bool, ev: ?*[7]cuda.Event) anyerror!void {
            const d = b.d;
            const a = d.scratch;
            const k = &b.k.glue;
            const target = b.m.w.c.text;
            const session = if (b.key.single) |r| &d.sessions[r.slot] else null;
            const serial = session != null;
            const batch = b.key.batch;
            const rows = batch * block;
            if (prof_on) try ev.?[0].record(s);
            try ops.embed(k, s, a.walk, rows, b.m.w.embed, b.m.w.embed_norm, a.residual, h, target.eps);
            for (d.w.layer, 0..) |l, i| {
                try d.convInput(k, s, l.input_norm, l.attention_conv, batch, serial);
                try d.project(k, s, a.conv, l.qkv, a.matrix, rows, w_.q + 2 * w_.kv, h);
                try d.attend(s, session, i, batch);
                try d.convOutput(k, s, a.attn, l.out, w_.q, l.attention_conv, batch, serial);

                try d.convInput(k, s, l.post_norm, l.mlp_conv, batch, serial);
                try d.project(k, s, a.conv, l.gate_up, a.matrix, rows, 2 * w_.inter, h);
                try dsp.silu(&d.k, s, a.matrix, a.act, rows, w_.inter);
                try d.convOutput(k, s, a.act, l.down, w_.inter, l.mlp_conv, batch, serial);
            }
            try dsp.addNorm(&d.k, s, a.residual, 0, 0, 0, d.w.norm, a.normed, rows, h, w_.eps);
            const n = b.key.n;
            const tails = batch * n;
            const x = if (serial or batch == 1) a.normed + h * 2 else a.conv;
            if (!serial and batch > 1) try launch(d.tail, s, n, batch, 1, 256, .{ a.normed, x, @as(i32, h) });
            if (prof_on) try ev.?[1].record(s);
            const v = target.unpadded_vocab;
            const hot = if (d.w.base != null) (if (d.w.hot != 0) d.w.hot else if (b.m.lazy_head) |head| head.hot else 0) else 0;
            const map = if (d.w.hot != 0) d.w.hot_map else if (b.m.lazy_head) |head| head.row_map else 0;
            const columns = if (hot != 0) hot else v;
            // The target's padding rows cannot be offered by the draft.
            if (d.w.base) |w| {
                var head = w;
                if (hot != 0) {
                    head.n = @intCast(hot);
                    head.npad = @intCast(hot);
                }
                try d.lane.?.matmul(s, x, h, tails, head, a.logits, 0);
            } else {
                try d.dense.rows(s, x, h, b.m.w.unembed, a.logits_f32, v, tails, v, h);
                try ops.tobf(k, s, a.logits_f32, tails, v, v, a.logits, v, 0, v);
            }
            if (prof_on) try ev.?[2].record(s);
            try b.k.draws.topkRowsMode(s, a.logits, columns, w_.top_k, a.top_parts, a.top, tails, @import("sys").environment.read(bool, "TF_INKLING2_DFLASH2_TOP16_RADIX", true) catch true);
            if (radixCheck()) {
                if (b.k.draws.topk_radix16_fn == null) return error.DFlash2RadixCheckUnavailable;
                const chosen = @import("sys").environment.read(bool, "TF_INKLING2_DFLASH2_TOP16_RADIX", true) catch true;
                try b.k.draws.topkRowsMode(s, a.logits, columns, w_.top_k, a.check_parts, a.check_top, tails, !chosen);
                try launch(d.compare_top, s, tails, 1, 1, 32, .{ a.top, a.check_top, a.check_counts, @as(i32, @intCast(tails)) });
            }
            if (hot != 0) try launch(d.map_top, s, (tails * w_.top_k + 255) / 256, 1, 1, 256, .{
                a.top, map, @as(i32, @intCast(tails)), @as(u32, @intCast(columns)),
            });
            if (prof_on) try ev.?[3].record(s);
            try d.project(k, s, x, d.w.project, a.projected, tails, w_.rank, h);
            if (prof_on) try ev.?[4].record(s);
            if (!serial and b.key.sampled != 0) {
                try launch(d.stage_rules, s, 1, 1, 1, 32, .{
                    a.inputs + @offsetOf(Inputs, "rule"), a.rules, @as(i32, @intCast(batch)),
                });
            }
            for (0..n) |i| {
                try d.selectStep(s, i, v, b.key, serial);
                var sampled = b.key.sampled;
                while (sampled != 0) : (sampled &= sampled - 1) {
                    const lane: usize = @ctz(sampled);
                    const rule = if (b.key.single) |r| r.rule.? else a.rules + lane * @sizeOf(Rule);
                    const position = a.inputs + if (serial) @offsetOf(SingleInputs, "position") else @offsetOf(Inputs, "position") + lane * 4;
                    try b.k.draws.draw(
                        s,
                        a.scores + lane * w_.top_k * 2,
                        w_.top_k,
                        rule,
                        position,
                        i,
                        a.walk + (lane * block + i + 1) * 4,
                        1,
                        a.ids + lane * w_.top_k * @sizeOf(i64),
                        null,
                    );
                }
            }
            if (prof_on) try ev.?[5].record(s);
        }
    };

    pub fn profileProposal(d: *Drafter, m: *const engine.Model, k: *const engine.Kernels, s: cuda.Stream, proposals: []const Proposal) !DraftProf {
        const a = d.scratch;
        const key = if (proposals.len == 1) try d.singleInputs(s, proposals[0]) else blk: {
            var inputs: Inputs = std.mem.zeroes(Inputs);
            const key = try d.batchInputs(s, proposals, &inputs);
            try cuda.copy_source.enqueue(d.memory.d, a.inputs, std.mem.asBytes(&inputs), s);
            break :blk key;
        };
        var b: Block = .{ .d = d, .m = m, .k = k, .key = key };
        var ev: [7]cuda.Event = undefined;
        for (&ev, 0..) |*e, j| {
            errdefer for (ev[0..j]) |*prev| prev.deinit();
            e.* = try cuda.Event.init(d.memory.d, true);
        }
        defer for (&ev) |*e| e.deinit();
        try Block.runImpl(&b, s, true, &ev);
        if (d.readback == null) d.readback = try cuda.HostBuffer.alloc(d.memory.d, @sizeOf(@FieldType(Inputs, "walk")));
        const readback = d.readback.?;
        const result = readback.slice([block]u32)[0..proposals.len];
        try d.memory.downloadAsync(a.walk - d.memory.ptr, std.mem.sliceAsBytes(result), s.handle);
        try ev[6].record(s);
        try s.synchronize();
        return .{
            .layers_ms = try cuda.Event.elapsedMs(ev[0], ev[1]),
            .head_ms = try cuda.Event.elapsedMs(ev[1], ev[2]),
            .topk_map_ms = try cuda.Event.elapsedMs(ev[2], ev[3]),
            .project_ms = try cuda.Event.elapsedMs(ev[3], ev[4]),
            .select_ms = try cuda.Event.elapsedMs(ev[4], ev[5]),
            .download_ms = try cuda.Event.elapsedMs(ev[5], ev[6]),
            .total_ms = try cuda.Event.elapsedMs(ev[0], ev[6]),
        };
    }

    pub fn propose(d: *Drafter, slot: usize, m: *const engine.Model, k: *const engine.Kernels, s: cuda.Stream, pending: u32, n: usize, rule: ?u64) !void {
        try d.proposeGroup(m, k, s, &.{.{ .slot = slot, .pending = pending, .n = n, .rule = rule }}, false);
    }

    pub fn proposeBatch(d: *Drafter, m: *const engine.Model, k: *const engine.Kernels, s: cuda.Stream, proposals: []const Proposal) !void {
        if (proposals.len == 0) return;
        try d.proposeGroup(m, k, s, proposals, true);
    }

    fn proposeGroup(d: *Drafter, m: *const engine.Model, k: *const engine.Kernels, s: cuda.Stream, proposals: []const Proposal, cached: bool) !void {
        const a = d.scratch;
        const key = if (proposals.len == 1) try d.singleInputs(s, proposals[0]) else blk: {
            var inputs: Inputs = std.mem.zeroes(Inputs);
            const key = try d.batchInputs(s, proposals, &inputs);
            try cuda.copy_source.enqueue(d.memory.d, a.inputs, std.mem.asBytes(&inputs), s);
            break :blk key;
        };
        var b: Block = .{ .d = d, .m = m, .k = k, .key = key };
        const graphs = if (key.single != null) &d.single_graphs else &d.graphs;
        if (cached and graphs.* != null) _ = try graphs.*.?.run(key, s, 0, .{ .ctx = &b, .run = Block.run }) else try Block.run(&b, s);

        if (d.readback == null) d.readback = try cuda.HostBuffer.alloc(d.memory.d, @sizeOf(@FieldType(Inputs, "walk")));
        const readback = d.readback.?;
        const result = readback.slice([block]u32)[0..proposals.len];
        const bv_words = proposals.len * key.n * 2 * w_.top_k;
        if (key.bv_export and d.bv_readback == null) {
            d.bv_readback = try cuda.HostBuffer.alloc(d.memory.d, max_batch * depth * 2 * w_.top_k * 4);
        }
        {
            errdefer {
                cuda.copy_source.retainPinned(d.memory.d, readback, s);
                d.readback = null;
                if (key.bv_export) if (d.bv_readback) |bv_rb| {
                    cuda.copy_source.retainPinned(d.memory.d, bv_rb, s);
                    d.bv_readback = null;
                };
            }
            try d.memory.downloadAsync(a.walk - d.memory.ptr, std.mem.sliceAsBytes(result), s.handle);
            if (key.bv_export) {
                try d.memory.downloadAsync(a.logits - d.memory.ptr, d.bv_readback.?.bytes[0 .. bv_words * 4], s.handle);
            }
            try s.synchronize();
        }
        const bv_slice = if (key.bv_export) d.bv_readback.?.slice([2 * w_.top_k]u32) else null;
        const end = key.n + 1;
        for (result) |*row| for (row[1..end]) |t| {
            if (t >= m.w.c.text.unpadded_vocab) return error.DraftNonfinite;
        };
        for (proposals, result, 0..) |r, *row, idx| {
            const session = &d.sessions[r.slot];
            @memcpy(session.held[0..key.n], row[1..end]);
            session.held_len = key.n;
            if (r.bv_export and bv_slice != null) {
                @memcpy(session.bv_rows[0..key.n], bv_slice.?[idx * key.n ..][0..key.n]);
                session.bv_valid = true;
                session.bv_keyed = r.bv_keyed;
                session.bv_end = session.end;
            } else {
                session.bv_valid = false;
                session.bv_keyed = false;
            }
        }
    }

    fn singleInputs(d: *const Drafter, s: cuda.Stream, r: Proposal) !Key {
        if (r.slot >= d.count) return error.BadDraftBatch;
        if (r.n == 0 or r.n > depth) return error.BadDraftDepth;
        const end = d.sessions[r.slot].end;
        if (end == 0 or end > std.math.maxInt(i32) - block) return error.BadDraftDepth;
        var input: SingleInputs = .{ .walk = @splat(w_.mask), .position = @intCast(end) };
        input.walk[0] = r.pending;
        try cuda.copy_source.enqueue(d.memory.d, d.scratch.inputs, std.mem.asBytes(&input), s);
        if (r.bv_rule) |bv_rule| try cuda.copy_source.enqueue(d.memory.d, d.scratch.rules, std.mem.asBytes(&bv_rule), s);
        const rule = if (r.bv_rule != null) d.scratch.rules else if ((r.rule orelse 0) != 0) r.rule else null;
        return .{ .batch = 1, .n = r.n, .sampled = @intFromBool(rule != null), .bv_export = r.bv_export, .single = .{ .slot = r.slot, .rule = rule } };
    }

    fn batchInputs(d: *const Drafter, s: cuda.Stream, proposals: []const Proposal, inputs: *Inputs) !Key {
        if (proposals.len > max_batch) return error.BadDraftBatch;
        const n = proposals[0].n;
        if (n == 0 or n > depth) return error.BadDraftDepth;
        var key: Key = .{ .batch = proposals.len, .n = n, .sampled = 0 };
        var bv_rules: [max_batch]Rule = @splat(std.mem.zeroes(Rule));
        var any_bv = false;
        var used: std.StaticBitSet(engine.max_slots) = .empty;
        for (proposals, 0..) |r, lane| {
            if (r.slot >= d.count or used.isSet(r.slot) or r.n != n) return error.BadDraftBatch;
            used.set(r.slot);
            const session = &d.sessions[r.slot];
            if (session.end == 0 or session.end > std.math.maxInt(i32) - block) return error.BadDraftDepth;
            inputs.position[lane] = @intCast(session.end);
            inputs.walk[lane] = @splat(w_.mask);
            inputs.walk[lane][0] = r.pending;
            for (&inputs.kv, 0..) |*kv, i| {
                kv.k[lane] = session.k[i];
                kv.v[lane] = session.v[i];
            }
            if (r.bv_rule) |bv_rule| {
                bv_rules[lane] = bv_rule;
                any_bv = true;
                inputs.rule[lane] = 0;
                key.sampled |= @as(u8, 1) << @intCast(lane);
            } else {
                const rule = r.rule orelse 0;
                if (rule != 0) {
                    inputs.rule[lane] = rule;
                    key.sampled |= @as(u8, 1) << @intCast(lane);
                }
            }
            if (r.bv_export) key.bv_export = true;
        }
        if (any_bv) try cuda.copy_source.enqueue(d.memory.d, d.scratch.rules, std.mem.sliceAsBytes(bv_rules[0..proposals.len]), s);
        return key;
    }
};
