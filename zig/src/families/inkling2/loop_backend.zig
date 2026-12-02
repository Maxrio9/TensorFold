//! Inkling 2 Mini lane execution and snapshot adapter.
const std = @import("std");
const lazy_head = @import("loop_lazy_head.zig");
const cuda = @import("cuda");
const lanes = @import("lanes");
const engine = @import("loop_engine.zig");
const ops = @import("ops.zig");
const loop_logits = @import("loop_logits.zig");
const bv = @import("loop_bv.zig");
const dspark = @import("dspark_cuda.zig");
const draft_runtime = @import("loop_drafter.zig");
const graph = @import("loop_graphs.zig");
const masked_draw = @import("loop_masked_draw.zig");
const pages = @import("loop_pages.zig");
const prefix = @import("loop_prompt.zig");
const loop = @import("loop.zig");
const core = @import("core");
const kv = core.kv_pool;

const Model = engine.Model;
const Kernels = engine.Kernels;
const window_rows = engine.window_rows;
const round = engine.round;
const token_ring = 1024;

fn trimTail(at: usize, end: usize, mark: usize) usize {
    return @max(at, @min(end -| 8, mark -| (2047 + 8))) - at;
}

test "prompt trim retains warmup and the next mark's drafter window" {
    try std.testing.expectEqual(@as(usize, 2040), trimTail(0, 2048, 8192));
    try std.testing.expectEqual(@as(usize, 2040), trimTail(4096, 6144, 8192));
    try std.testing.expectEqual(@as(usize, 0), trimTail(6144, 8192, 8192));
    try std.testing.expectEqual(@as(usize, 0), trimTail(0, 128, 128));
}

const Lane = struct {
    len: usize = 0,
    fill: ?usize = null,
    base: usize = 0,
    rows: std.ArrayList(u32) = .empty,
    last: u64,
    rule: u64,
    rule_val: cuda.sample.Rule = undefined,
    sampled: bool = false,
    thinking: bool = false,
    thinking_before_verify: bool = false,
    lease: kv.Lease = .{},
    cache: prefix.State = .{},
    bv_rounds: u64 = 0,
};

const BvStats = struct {
    windows: u64 = 0,
    drafts: u64 = 0,
    kept: u64 = 0,
    sim_kept: u64 = 0,
    e_block: f64 = 0,
    e_chain: f64 = 0,
    rows: u64 = 0,
    m_keyed: f64 = 0,
    m_best: f64 = 0,
};

const BvTail = extern struct {
    rules: [engine.round_rows]cuda.sample.Rule,
    law_rows: [engine.round_rows]u32,
    full_rows: [engine.round_rows]u32,
    full_cand: [engine.round_rows][bv.top]u32,
    full_seed: [engine.round_rows]u64,
};
const bv_law_off: usize = std.mem.alignForward(usize, @sizeOf(BvTail), 256);
const bv_bf16_off: usize = std.mem.alignForward(usize, bv_law_off + engine.round_rows * bv.law_words * 4, 256);

/// The bytes a slot's lane buffers ask for: a vocabulary row of last logits and a sampling rule.
pub fn laneAllocs(vocab: u32) [2]usize {
    return .{ @as(usize, vocab) * 4, @sizeOf(cuda.sample.Rule) };
}

/// Shared CUDA token input, BF16 logits and metadata.
pub fn sharedAllocs(vocab: u32) [3]usize {
    return .{ (token_ring + engine.round_rows) * 4, window_rows * vocab * 2, 16 };
}

/// The device bytes each served stream holds: its model slot (engine.slotAllocs) and its lane buffers.
pub fn streamBytes(m: *const Model) u64 {
    const slot = engine.slotAllocs(&m.layout);
    const lane = laneAllocs(m.w.c.text.unpadded_vocab);
    const table = if (m.pages != null) pages.tableBytes(m.context) else 0;
    return slot[0] + slot[1] + slot[2] + slot[3] + lane[0] + lane[1] + table;
}

pub const Backend = struct {
    balance_prefill: bool = false,
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    m: *Model,
    k: *Kernels,
    s: cuda.Stream,
    lanes_: [engine.max_slots]?Lane = @splat(null),
    streams: [engine.max_slots]?*lanes.Stream = @splat(null), // the stream each model slot holds
    tokens: cuda.DeviceBuffer,
    logits16: cuda.DeviceBuffer,
    meta: cuda.DeviceBuffer,
    slot: [engine.max_slots][2]cuda.DeviceBuffer = undefined, // each slot's last prompt logits and sampling rule
    next: u64 = 0,
    held: usize = 0, // slots with buffers

    graphs: ?graph.Graphs = null,
    drafter: ?draft_runtime.Drafter = null,
    vision: ?*@import("mini_vision.zig").Images = null,
    image_rows: [engine.max_slots]?cuda.DeviceBuffer = @splat(null),
    prompts: ?core.kv_prompts.Prompts = null,
    costs: [dspark.depth + 1]lanes.config.Cost = undefined,
    shared_costs: [dspark.depth + 1]lanes.config.Cost = undefined,
    propose_ms: f64 = 0,
    priced_width: usize = 0,
    shared_block_streams: u32 = 0,
    bv_readback: ?cuda.HostBuffer = null,
    bv_stat: BvStats = .{},

    const be = lanes.backend;

    pub fn warm(b: *Backend, io: std.Io) !void {
        if (!b.m.w.c.exl3) return;
        var lease: kv.Lease = .{};
        defer pages.finish(b.m, &lease);
        try pages.reserve(b.m, b.s, 0, &lease, pages.need(window_rows, 0));
        const environment = @import("sys").environment;
        const separate = try environment.read(bool, "TF_INKLING2_VERIFY_GRAPHS", true);
        b.graphs = @as(@TypeOf(b.graphs.?), undefined);
        const g = &b.graphs.?;
        g.init(b.gpa, b.d, separate);
        errdefer {
            b.s.synchronize() catch {};
            g.deinit();
            b.graphs = null;
        }
        try g.warm(b.m, b.k, b.s, 1, false, 0);
        const d = if (b.drafter) |*d| d else return;
        if (d.* == .dflash2)
            b.shared_block_streams = try environment.read(u32, "TF_INKLING2_DFLASH2_SHARED", engine.max_slots);
        d.enableGraphs(b.gpa);
        b.m.taps = d.taps();
        b.m.capture_taps = true;
        defer b.m.capture_taps = false;
        const max = @min(b.costs.len, b.m.context);
        const lazy_k: u8 = @intFromBool(d.* == .dflash2 and b.m.lazy_head != null);
        const samples: usize = if (d.* == .dflash2) 3 else 1;
        const profile_round = try environment.read(bool, "TF_INKLING2_PROFILE_ROUND", false);
        for (1..max + 1) |width| {
            const verify_ms = try g.price(b.m, b.k, b.s, io, width, lazy_k, samples);
            var propose_ms: f64 = 0;
            if (width > 1) {
                const session = d.session(0);
                session.reset();
                try d.absorb(0, &b.k.glue, b.s, b.m.taps.?.buffer, 0, width, b.m.w.c.text.eps);
                try b.s.synchronize();
                const proposal: draft_runtime.Drafter.Proposal = .{ .slot = 0, .pending = 0, .n = width - 1, .rule = null };
                if (d.* == .dflash2) try d.proposeBatch(b.m, b.k, b.s, &.{proposal});
                var times: [3]f64 = undefined;
                for (times[0..samples]) |*ms| {
                    const t = std.Io.Clock.awake.now(io);
                    try d.proposeBatch(b.m, b.k, b.s, &.{proposal});
                    ms.* = graph.elapsed(io, t);
                }
                propose_ms = graph.median(times[0..samples]);
            }
            if (profile_round) {
                std.debug.print("[profile] warm width={d} verify_ms={d:.3} propose_ms={d:.3} total_ms={d:.3} lazy_k={d}\n", .{
                    width, verify_ms, propose_ms, verify_ms + propose_ms, lazy_k,
                });
            }
            b.costs[width - 1] = .{ .width = @intCast(width), .ms = verify_ms + propose_ms };
            b.shared_costs[width - 1] = .{ .width = @intCast(width), .ms = verify_ms };
            if (width == 2 or (d.* == .dflash2 and width == max)) b.propose_ms = propose_ms;
        }
        if (profile_round and max > 1) {
            const zeros: [engine.window_rows]u32 = @splat(0);
            try b.m.reset(b.s);
            const chain: round.Chain = .{ .slot = b.m.slot, .position = 0, .tokens = zeros[0..max], .record = true };
            const shape = try round.prepareDecode(b.m, b.k, b.s, &.{chain}, max, true, lazy_k);
            var warmup_rp = try round.profilePrompt(b.gpa, b.m, b.k, b.s, shape);
            _ = &warmup_rp;
            try b.m.reset(b.s);
            const shape2 = try round.prepareDecode(b.m, b.k, b.s, &.{chain}, max, true, lazy_k);
            const rp = try round.profilePrompt(b.gpa, b.m, b.k, b.s, shape2);
            const session = d.session(0);
            session.reset();
            var ev_a0 = try cuda.Event.init(b.d, true);
            defer ev_a0.deinit();
            var ev_a1 = try cuda.Event.init(b.d, true);
            defer ev_a1.deinit();
            try ev_a0.record(b.s);
            try d.absorb(0, &b.k.glue, b.s, b.m.taps.?.buffer, 0, max, b.m.w.c.text.eps);
            try ev_a1.record(b.s);
            try b.s.synchronize();
            const absorb_ms: f64 = try cuda.Event.elapsedMs(ev_a0, ev_a1);
            if (d.* == .dflash2) {
                const proposal: draft_runtime.Drafter.Proposal = .{ .slot = 0, .pending = 0, .n = max - 1, .rule = null };
                const dp = try d.dflash2.profileProposal(b.m, b.k, b.s, &.{proposal});
                std.debug.print(
                    "[profile] ungraphed width={d} total={d:.3}ms | embed={d:.3} attn_mix={d:.3} qkv={d:.3} kv_attn={d:.3} o_conv={d:.3} mlp_mix={d:.3} router={d:.3} moe={d:.3} mlp_conv={d:.3} bank={d:.3} head={d:.3}\n" ++
                        "[profile] moe_sub width={d} route={d:.3} rot={d:.3} gu_proj={d:.3} act={d:.3} dn_proj={d:.3} combine={d:.3}\n" ++
                        "[profile] draft absorb={d:.3}ms propose={d:.3}ms (layers={d:.3} head={d:.3} topk_map={d:.3} proj={d:.3} select={d:.3} d2h={d:.3})\n",
                    .{
                        max, rp.total_ms, rp.embed_ms, rp.attn_mix_ms, rp.attn_qkv_ms, rp.attn_kv_attend_ms, rp.attn_o_conv_ms,
                        rp.mlp_mix_ms, rp.router_ms, rp.moe_ms, rp.mlp_conv_ms, rp.bank_copy_ms, rp.final_head_ms,
                        max, rp.moe_route_ms, rp.moe_rot_ms, rp.moe_gu_ms, rp.moe_act_ms, rp.moe_dn_ms, rp.moe_comb_ms,
                        absorb_ms, dp.total_ms, dp.layers_ms, dp.head_ms, dp.topk_map_ms, dp.project_ms, dp.select_ms, dp.download_ms,
                    },
                );
            }
        }
        b.priced_width = max;
        d.session(0).reset();
        try b.m.reset(b.s);
        try b.s.synchronize();
    }

    pub fn decode(b: *Backend, tokens: []const u32, position: usize, record: bool) !void {
        try b.decodeOne(tokens, position, record, 0, false);
    }

    fn decodeOne(b: *Backend, tokens: []const u32, position: usize, record: bool, lazy_k: u8, thinking: bool) !void {
        const chain: round.Chain = .{ .slot = b.m.slot, .position = position, .tokens = tokens, .record = record, .thinking_before = thinking };
        try b.decodeRoundMode(&.{chain}, tokens.len, b.m.capture_taps, lazy_k);
    }

    pub fn decodeRound(b: *Backend, chains: []const round.Chain, rows: usize, taps: bool) !void {
        try b.decodeRoundMode(chains, rows, taps, 0);
    }

    fn decodeRoundMode(b: *Backend, chains: []const round.Chain, rows: usize, taps: bool, lazy_k: u8) !void {
        if (b.graphs) |*g| return g.forward(b.m, b.k, b.s, chains, rows, taps, lazy_k);
        try round.execute(b.m, b.k, b.s, try round.prepareDecode(b.m, b.k, b.s, chains, rows, taps, lazy_k));
    }

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, m: *Model, k: *Kernels, s: cuda.Stream) !Backend {
        const sizes = sharedAllocs(m.w.c.text.unpadded_vocab);
        var tokens = try cuda.DeviceBuffer.alloc(d, sizes[0]);
        errdefer tokens.free();
        var logits16 = try cuda.DeviceBuffer.alloc(d, sizes[1]);
        errdefer logits16.free();
        var meta = try cuda.DeviceBuffer.alloc(d, sizes[2]);
        errdefer meta.free();
        var b: Backend = .{ .gpa = gpa, .d = d, .m = m, .k = k, .s = s, .tokens = tokens, .logits16 = logits16, .meta = meta };
        b.balance_prefill = m.w.c.exl3 and try @import("sys").environment.read(bool, "TF_INKLING2_PREFILL_BALANCE", false);
        try b.slotBuffers(m.n_slots);
        return b;
    }

    /// Each model slot's own last-logits and rule buffers, up to `n`.
    pub fn slotBuffers(b: *Backend, n: usize) !void {
        const sizes = laneAllocs(b.m.w.c.text.unpadded_vocab);
        for (0..n) |i| {
            if (i < b.held) continue;
            var last = try cuda.DeviceBuffer.alloc(b.d, sizes[0]);
            errdefer last.free();
            b.slot[i] = .{ last, try cuda.DeviceBuffer.alloc(b.d, sizes[1]) };
            b.held = i + 1;
        }
    }

    /// The server's stream count: one model slot and its buffers per stream.
    pub fn reserve(b: *Backend, streams: u32) !void {
        if (streams > engine.max_slots) return error.Inkling2TooManyStreams;
        try b.m.addSlots(b.s, streams);
        if (b.drafter) |*d| try d.reserve(streams);
        try b.slotBuffers(streams);
        if (b.vision) |v| for (b.image_rows[0..streams]) |*slot| {
            if (slot.* == null) slot.* = try cuda.DeviceBuffer.alloc(b.d, v.slot_bytes);
        };
    }

    pub fn streamBytesWithDraft(b: *const Backend) u64 {
        const draft_bytes = if (b.drafter) |d| std.meta.activeTag(d).sessionBytes(b.m.context) else 0;
        return streamBytes(b.m) + draft_bytes + if (b.vision) |v| v.slot_bytes else 0;
    }

    pub fn deinit(b: *Backend) void {
        for (b.streams) |stream| if (stream) |s| release(b, s);
        for (b.slot[0..b.held]) |*pair| for (pair) |*x| x.free();
        for (&b.image_rows) |*slot| if (slot.*) |*rows| rows.free();
        if (b.graphs) |*g| g.deinit();
        if (b.drafter) |*d| d.deinit();
        if (b.bv_readback) |*rb| rb.free();
        b.meta.free();
        b.logits16.free();
        b.tokens.free();
        b.* = undefined;
    }

    pub fn backend(b: *Backend) be.Backend {
        return .{ .ptr = b, .vtable = if (draft_runtime.verifyCapEnabled()) &capped_vtable else &vtable, .draft_grammar = false };
    }

    pub fn facts(b: *const Backend) lanes.Model {
        const drafting = b.drafter != null;
        const batched = drafting and b.drafter.? == .dflash2;
        const shared: f64 = @floatFromInt(std.math.clamp(b.shared_block_streams, 1, draft_runtime.max_batch));
        // The guard multiplies this seed by its proposed-stream count, then learns the observed batch cost per stream.
        const step = if (batched and shared > 1) b.propose_ms * 1.3 / shared else b.propose_ms;
        return .{
            .fixed_draft_block = batched,
            .draft_streams = batched,
            .exact_width = window_rows,
            .gpu_tokens = false,
            .mtp = drafting,
            .speculate = drafting,
            .speculate_early = false,
            .drafts = if (drafting) @intCast(b.priced_width -| 1) else 0,
            .plain_guard = drafting,
            .protect_shared_streams = drafting,
            .shared_block_streams = b.shared_block_streams,
            .window_costs = b.costs[0..b.priced_width],
            .window_costs_lone = drafting,
            .shared_costs = b.shared_costs[0..b.priced_width],
            .shared_step_ms = if (drafting) step else null,
            .learn_row_costs = drafting,
            .copy_drafts = !drafting,
            .hidden_rows = true,
            .plain_share = true,
            .batch_rows = engine.round_rows,
            .max_streams = engine.max_slots,
            .streams_exact = true,
        };
    }

    pub fn admits(b: *const Backend, prompt: usize, max_new: usize) bool {
        if (b.freeSlot() == null or prompt > b.m.context or max_new > b.m.context - prompt) return false;
        return if (b.m.pages) |*p| p.pool.fits(pages.need(prompt, max_new)) else true;
    }

    fn freeSlot(b: *const Backend) ?usize {
        for (b.streams[0..@min(b.m.n_slots, b.held)], 0..) |x, i| if (x == null) return i;
        return null;
    }

    fn slotOf(b: *const Backend, s: *const lanes.Stream) ?usize {
        for (b.streams, 0..) |x, i| if (x == s) return i;
        return null;
    }

    pub fn lastOf(b: *const Backend, s: *const lanes.Stream) !u64 {
        const i = b.slotOf(s) orelse return error.UnknownStream;
        return b.lanes_[i].?.last;
    }

    fn self(ptr: *anyopaque) *Backend {
        return @ptrCast(@alignCast(ptr));
    }

    fn upload(b: *Backend, dst: u64, bytes: []const u8) !void {
        try cuda.copy_source.enqueue(b.d, dst, bytes, b.s);
    }

    /// `s`'s lane, its model slot selected for the calls that follow.
    fn laneOf(b: *Backend, s: *const lanes.Stream) !*Lane {
        const i = b.slotOf(s) orelse return error.UnknownStream;
        if (i >= b.m.n_slots) return error.UnknownStream;
        b.m.slot = i;
        b.m.capture_taps = s.drafts and b.drafter != null;
        return if (b.lanes_[i]) |*l| l else error.UnknownStream;
    }

    fn resumeSaved(b: *Backend, s: *lanes.Stream) usize {
        const saved = s.reuse.saved orelse return 0;
        const k: *const Model.Saved = @ptrCast(@alignCast(saved));
        if (k.at != s.reuse.at or k.at == 0 or k.at >= s.prompt().len) {
            s.reuse_failed = true;
            return 0;
        }
        b.m.restore(b.s, k) catch {
            s.reuse_failed = true;
            return 0;
        };
        s.cached = k.at;
        return k.at;
    }

    fn opening(b: *Backend, s: *lanes.Stream) !*Lane {
        const prompt = s.prompt();
        if (prompt.len == 0) return error.EmptyPrompt;
        if (s.images.len > 0 and b.vision == null) return error.Inkling2LoopTextOnly;
        if (prompt.len > b.m.context or s.max_new > b.m.context - prompt.len) return error.PastContext;
        release(b, s);
        const i = b.freeSlot() orelse return error.NoFreeSlot;
        b.lanes_[i] = .{ .last = b.slot[i][0].ptr, .rule = b.slot[i][1].ptr };
        b.streams[i] = s;
        errdefer release(b, s);
        const l = try b.laneOf(s);
        l.sampled = false;
        if (cuda.sample.ruleFor(s.sampling)) |r| {
            try b.upload(l.rule, std.mem.asBytes(&r));
            l.rule_val = r;
            l.sampled = true;
        }
        l.len = 0;
        s.cached = 0;
        if (b.m.capture_taps) b.drafter.?.session(i).reset();
        const at = if (b.m.pages != null) try prefix.open(b, s, l) else blk: {
            try b.m.reset(b.s);
            if (b.m.capture_taps and s.reuse.saved != null) s.reuse_failed = true;
            break :blk if (b.m.capture_taps) 0 else b.resumeSaved(s);
        };
        if (s.images.len > 0) try b.vision.?.begin(b.s, s, at, b.image_rows[b.m.slot].?.ptr);
        l.len = at;
        l.fill = at;
        l.thinking = if (b.m.loopcd.skip_rows != 0) loop_logits.thinkingAfter(false, prompt[0..at]) else false;
        s.fill_at.store(@intCast(at), .monotonic);
        return l;
    }

    fn chunk(b: *Backend, s: *lanes.Stream, l: *Lane) !bool {
        const prompt = s.prompt();
        const at = l.fill.?;
        if (s.isCancelled()) return error.Cancelled;
        const mark = prefix.nextMark(l.cache.marks, at, prompt.len);
        const end = loop.chunkEnd(at, @min(mark, prompt.len), s.reuse.marks, b.m.promptRows(), b.balance_prefill);
        const done = end == prompt.len;
        if (s.images.len == 0 and b.m.w.c.exl3 and
            (b.drafter == null or (b.m.capture_taps and b.drafter.? == .dflash2)) and
            (@import("sys").environment.read(bool, "TF_INKLING2_PROMPT_TRIM", true) catch true))
        {
            b.m.trim_tail = trimTail(at, end, mark);
            b.m.trim_pos = at;
        }
        defer b.m.trim_tail = 0;
        const tokens = prompt[at..end];
        const chain: round.Chain = .{ .slot = b.m.slot, .position = at, .tokens = tokens, .thinking_before = l.thinking };
        const shape = try round.prepare(b.m, b.s, &.{chain}, tokens.len - 1, @intFromBool(done), b.m.capture_taps);
        const images = if (s.images.len == 0) null else @import("mini_vision.zig").Rows{
            .buffer = b.image_rows[b.m.slot].?.ptr,
            .images = s.images,
            .position = at,
        };
        try round.executePrompt(b.m, b.k, b.s, shape, images);
        if (b.m.loopcd.skip_rows != 0) l.thinking = loop_logits.thinkingAfter(l.thinking, tokens);
        if (b.m.capture_taps) {
            const d = &b.drafter.?;
            try d.prefill(b.m.slot, &b.k.glue, b.s, at, end - at, mark, b.m.w.c.text.eps);
        }
        if (done) try b.d.check(b.d.api.cuMemcpyDtoDAsync_v2(l.last, b.m.s.logits, b.m.w.c.text.unpadded_vocab * 4, b.s.handle), "cuMemcpyDtoDAsync");
        l.len = end;
        l.fill = if (done) null else end;
        s.fill_at.store(@intCast(end), .monotonic);
        if (s.reuse.hook) |hook| if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(end)) != null)
            hook.at(hook.ptr, s, @intCast(end));
        try prefix.mark(b, s, l, end);
        return done;
    }

    fn handle(b: *Backend) usize {
        const h = b.next;
        b.next += 1;
        return @intCast(h % token_ring);
    }

    fn drawSampledBatch(
        b: *Backend,
        logits_f32: u64,
        rules: []const cuda.sample.Rule,
        metas: []const i32,
        out_at: usize,
        live_logits_rows: usize,
    ) !void {
        const n_total = rules.len;
        if (n_total == 0) return;
        const v = b.m.w.c.text.unpadded_vocab;
        const raw_bytes = 3 * b.m.promptRows() * b.m.w.c.text.hidden * 4;
        const per_row_raw = @sizeOf(cuda.sample.Rule) + 4 + cuda.sample.Draws.row_scratch;
        const max_raw = if (raw_bytes > 512) (raw_bytes - 512) / per_row_raw else 0;
        if (max_raw == 0 or b.k.draws.slices == null) {
            for (0..n_total) |i| {
                try ops.tobf(&b.k.glue, b.s, logits_f32 + i * v * 4, 1, v, v, b.logits16.ptr, v, 0, v);
                const metadata = [4]i32{ metas[i], 0, 0, 0 };
                var rule_buf: [@sizeOf(cuda.sample.Rule)]u8 = undefined;
                @memcpy(&rule_buf, std.mem.asBytes(&rules[i]));
                try b.upload(b.meta.ptr, std.mem.asBytes(&metadata));
                try b.upload(b.m.s.raw, &rule_buf);
                try b.k.draws.draw(b.s, b.logits16.ptr, v, b.m.s.raw, b.meta.ptr, 0, b.tokens.ptr + (out_at + i) * 4, 1, null, null);
            }
            return;
        }
        const one_shot = live_logits_rows > 0 and n_total <= engine.round_rows and
            n_total <= max_raw and live_logits_rows < engine.round_rows and
            n_total <= (engine.round_rows - live_logits_rows) * 2;
        const bf16_buf: u64 = if (one_shot)
            b.m.s.logits + live_logits_rows * v * 4
        else
            b.logits16.ptr;
        const step: usize = if (one_shot) n_total else @min(window_rows, @min(max_raw, engine.round_rows));
        var buf: [engine.round_rows * @sizeOf(cuda.sample.Rule) + 256 + engine.round_rows * 4]u8 = undefined;
        var off: usize = 0;
        while (off < n_total) {
            const n = @min(step, n_total - off);
            try ops.tobf(&b.k.glue, b.s, logits_f32 + off * v * 4, n, v, v, bf16_buf, v, 0, v);
            const rbytes = n * @sizeOf(cuda.sample.Rule);
            @memcpy(buf[0..rbytes], std.mem.sliceAsBytes(rules[off..][0..n]));
            const meta_off = std.mem.alignForward(usize, rbytes, 256);
            @memcpy(buf[meta_off..][0 .. n * 4], std.mem.sliceAsBytes(metas[off..][0..n]));
            try b.upload(b.m.s.raw, buf[0 .. meta_off + n * 4]);
            const ck_ci_off = std.mem.alignForward(usize, meta_off + n * 4, 256);
            try b.k.draws.drawRows(b.s, bf16_buf, v, b.m.s.raw, b.m.s.raw + meta_off, b.tokens.ptr + (out_at + off) * 4, n, b.m.s.raw + ck_ci_off);
            off += n;
        }
    }

    fn drawRows(b: *Backend, l: *const Lane, logits: u64, rows: usize, position0: u64, at: usize) !void {
        const v = b.m.w.c.text.unpadded_vocab;
        if (!l.sampled) return ops.top1(&b.k.glue, b.s, logits, rows, v, v, 0, b.m.s.t + at * 4, b.tokens.ptr + at * 4);
        var rules_buf: [window_rows]cuda.sample.Rule = undefined;
        var metas_buf: [window_rows]i32 = undefined;
        var done: usize = 0;
        while (done < rows) {
            const n = @min(window_rows, rows - done);
            for (0..n) |i| {
                rules_buf[i] = l.rule_val;
                metas_buf[i] = @intCast(position0 + done + i - 1);
            }
            const live: usize = if (logits == b.m.s.logits and done == 0 and rows <= window_rows) rows else 0;
            try b.drawSampledBatch(logits + done * v * 4, rules_buf[0..n], metas_buf[0..n], at + done, live);
            done += n;
        }
    }

    fn read(ptr: *anyopaque, h: u64) anyerror!u32 {
        const b = self(ptr);
        if (h >= b.next or b.next - h > token_ring) return error.NoSuchToken;
        var out: [1]u32 = undefined;
        try b.s.synchronize();
        try b.tokens.download(@intCast((h % token_ring) * 4), std.mem.sliceAsBytes(&out));
        return out[0];
    }

    const vtable: be.Backend.VTable = .{
        .prefill = prefill,
        .prefill_step = prefillStep,
        .first = first,
        .first_masked = firstMasked,
        .queue = queue,
        .read = read,
        .verify = verify,
        .keep = keep,
        .draft = draft,
        .release = release,
        .reports_fill = true,
    };
    const capped_vtable = draft_runtime.withVerifyCap(Backend, vtable);

    fn prefill(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
        const b = self(ptr);
        const l = try b.opening(s);
        errdefer release(ptr, s);
        while (!try b.chunk(s, l)) {}
    }

    fn prefillStep(ptr: *anyopaque, s: *lanes.Stream, _: u32) anyerror!bool {
        const b = self(ptr);
        const going = if (b.slotOf(s)) |i| b.lanes_[i].?.fill != null else false;
        const l = if (going) try b.laneOf(s) else try b.opening(s);
        errdefer release(ptr, s);
        return b.chunk(s, l);
    }

    fn first(ptr: *anyopaque, s: *lanes.Stream, position: u64) anyerror!u64 {
        const b = self(ptr);
        const l = try b.laneOf(s);
        if (position != l.len or l.fill != null) return error.PositionMismatch;
        const h = b.next;
        try b.drawRows(l, l.last, 1, position, b.handle());
        return h;
    }

    fn firstMasked(ptr: *anyopaque, s: *lanes.Stream, position: u64, mask: []const u32) anyerror!u64 {
        const b = self(ptr);
        const l = try b.laneOf(s);
        if (position != l.len or l.fill != null) return error.PositionMismatch;
        const h = b.next;
        const at = b.handle();
        try b.drawMasked(s, l.last, &.{position}, at, mask);
        return h;
    }

    fn drawMasked(b: *Backend, s: *const lanes.Stream, src: u64, positions: []const u64, at: usize, masks: []const u32) !void {
        var picked: [window_rows]u32 = undefined;
        try masked_draw.pick(b.gpa, b.s, b.m.w.c.text.unpadded_vocab, b.m.w.c.text.vocab, src, positions, s.sampling, masks, picked[0..positions.len]);
        try b.upload(b.tokens.ptr + at * 4, std.mem.sliceAsBytes(picked[0..positions.len]));
    }

    fn feed(b: *Backend, value: be.Feed) !u32 {
        return switch (value) {
            .value => |v| v,
            .handle => |h| read(b, h),
        };
    }

    fn queue(ptr: *anyopaque, s: *lanes.Stream, value: be.Feed, position: u64) anyerror!u64 {
        const b = self(ptr);
        const l = try b.laneOf(s);
        const token = try b.feed(value);
        if (position != l.len + 1) return error.PositionMismatch;
        try b.decodeOne(&.{token}, l.len, false, lazy_head.decodeTopK(s, l.sampled), l.thinking);
        if (b.m.loopcd.skip_rows != 0) l.thinking = loop_logits.thinkingAfter(l.thinking, &.{token});
        l.len += 1;
        const h = b.next;
        try b.drawRows(l, b.m.s.logits, 1, position, b.handle());
        return h;
    }

    const BvWindow = struct {
        session: *dspark.Session,
        full: bool,
        keyed: bool,
    };

    fn bvNonce(w: be.Window, l: *const Lane) u64 {
        return (w.positions[0] << 16) ^ l.bv_rounds;
    }

    fn bvRawBytes(b: *const Backend) usize {
        return 3 * b.m.promptRows() * b.m.w.c.text.hidden * 4;
    }

    fn bvMatch(b: *Backend, w: be.Window, l: *const Lane, chain: round.Chain, total_rows: usize) ?BvWindow {
        if (!(bv.on() or bv.stats()) or b.k.draws.law_rows_at_fn == null) return null;
        if (b.drafter == null or b.drafter.? != .dflash2) return null;
        if (!l.sampled or w.masks.len != 0 or w.parents != null) return null;
        const g = chain.tokens.len - 1;
        if (g == 0 or g > bv.max_drafts or w.held != g or w.tokens.len != 0) return null;
        const v: usize = b.m.w.c.text.unpadded_vocab;
        if (total_rows > engine.round_rows or b.bvRawBytes() < bv_bf16_off + total_rows * v * 2) return null;
        const session = b.drafter.?.session(chain.slot);
        if (!session.bv_valid or session.bv_end != l.base or g > session.held_len) return null;
        if (!std.mem.eql(u32, chain.tokens[1..], session.held[0..g])) return null;
        if (bv.eligible(l.rule_val)) return .{ .session = session, .full = false, .keyed = session.bv_keyed };
        if (bv.on() and bv.fullOn() and bv.fullEligible(l.rule_val) and b.k.draws.law_full_at_fn != null and !session.bv_keyed) {
            return .{ .session = session, .full = true, .keyed = false };
        }
        return null;
    }

    fn blockVerify(
        b: *Backend,
        w: be.Window,
        l: *Lane,
        info: BvWindow,
        words: []const u32,
        drafts: []const u32,
        picks: []u32,
    ) bool {
        const n = picks.len;
        const g = drafts.len;
        std.debug.assert(n == g + 1);
        var pp: [window_rows][bv.law_k]f64 = undefined;
        var qp: [window_rows][bv.top]f64 = undefined;
        var fid: [window_rows][bv.top + 1]u32 = undefined;
        var p: [window_rows]bv.Law = undefined;
        var q: [window_rows]bv.Law = undefined;
        for (0..n) |i| {
            const row = words[i * bv.law_words ..][0..bv.law_words];
            if (row[0] & bv.full_flag != 0) {
                p[i] = bv.fullLaw(row, &fid[i], pp[i][0 .. bv.top + 1]) orelse return false;
                continue;
            }
            const kept = row[0];
            if (kept == 0 or kept > bv.law_k) return false;
            bv.softmax(@ptrCast(row[2 + bv.law_k ..][0..kept]), pp[i][0..kept]);
            p[i] = .{ .ids = row[2..][0..kept], .probs = pp[i][0..kept] };
        }
        for (0..g) |i| {
            const row = &info.session.bv_rows[i];
            bv.draftSoftmax(row[bv.top..], l.rule_val.inv_t, &qp[i]);
            q[i] = .{ .ids = row[0..bv.top], .probs = &qp[i] };
        }
        var scratch: [bv.law_k]f64 = undefined;
        var emitted: [window_rows]u32 = undefined;
        const st = &b.bv_stat;
        if (bv.stats()) {
            const e = bv.expected(p[0..n], q[0..g], drafts);
            st.e_block += e.block;
            st.e_chain += e.chain;
            for (0..g) |i| {
                const mt = bv.rowMatch(p[i], q[i]);
                st.m_keyed += mt.keyed;
                st.m_best += mt.best;
            }
            st.rows += g;
            st.windows += 1;
            st.drafts += g;
        }
        if (info.keyed) {
            st.kept += bv.committed(drafts, picks, &emitted) - 1;
            var sim: [window_rows]u32 = undefined;
            @memcpy(sim[0..n], picks);
            var r: bv.Keyed = .{ .seed = l.rule_val.seed ^ 0x5157_4154_5354_4154, .nonce = bvNonce(w, l) };
            l.bv_rounds += 1;
            _ = bv.verify(bv.Keyed, &r, p[0..n], q[0..g], drafts, sim[0..n], &scratch);
            st.sim_kept += bv.committed(drafts, sim[0..n], &emitted) - 1;
        } else {
            var r: bv.Keyed = .{ .seed = l.rule_val.seed, .nonce = bvNonce(w, l) };
            l.bv_rounds += 1;
            _ = bv.verify(bv.Keyed, &r, p[0..n], q[0..g], drafts, picks, &scratch);
            if (bv.stats()) {
                const k = bv.committed(drafts, picks, &emitted) - 1;
                st.kept += k;
                st.sim_kept += k;
            }
        }
        if (bv.stats() and st.windows % 500 == 0) {
            const nw: f64 = @floatFromInt(st.windows);
            const nr: f64 = @floatFromInt(@max(st.rows, 1));
            std.log.info("dflash2 bv stats ({s}): windows={d} drafts/w={d:.3} kept/w={d:.3} bv_sim_kept/w={d:.3} E_bv/w={d:.3} E_chain/w={d:.3} row_match keyed={d:.4} best={d:.4}", .{ if (info.keyed) "keyed" else "bv", st.windows, @as(f64, @floatFromInt(st.drafts)) / nw, @as(f64, @floatFromInt(st.kept)) / nw, @as(f64, @floatFromInt(st.sim_kept)) / nw, st.e_block / nw, st.e_chain / nw, st.m_keyed / nr, st.m_best / nr });
        }
        return true;
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const b = self(ptr);
        if (windows.len == 0 or windows.len > engine.max_slots or out.len != windows.len) return error.BadWindows;
        var chains: [engine.max_slots]round.Chain = undefined;
        var rows: usize = 0;
        var taps = false;
        var lazy_k: u8 = 1;
        for (windows, chains[0..windows.len]) |w, *chain| {
            if (w.parents != null) return error.ChainsOnly;
            const l = try b.laneOf(w.stream);
            const n = w.rows();
            if (n == 0 or n > window_rows) return error.WindowTooWide;
            l.base = l.len;
            l.rows.clearRetainingCapacity();
            try l.rows.append(b.gpa, w.pending);
            if (w.held > 0) {
                if (!b.m.capture_taps) return error.NoDraftHead;
                const session = b.drafter.?.session(b.m.slot);
                if (w.held > session.held_len) return error.NoHeldDrafts;
                try l.rows.appendSlice(b.gpa, session.held[0..w.held]);
            }
            try l.rows.appendSlice(b.gpa, w.tokens);
            for (w.positions, 0..) |position, i| if (position != l.base + i + 1) return error.PositionMismatch;
            chain.* = .{ .slot = b.m.slot, .position = l.base, .tokens = l.rows.items, .record = n > 1, .sampled = l.sampled, .thinking_before = l.thinking };
            rows += n;
            taps = taps or b.m.capture_taps;
            const k = if (w.masks.len == 0) lazy_head.decodeTopK(w.stream, l.sampled) else 0;
            lazy_k = if (k == 0 or lazy_k == 0) 0 else @max(lazy_k, k);
        }
        try b.decodeRoundMode(chains[0..windows.len], rows, taps, lazy_k);
        const v: usize = b.m.w.c.text.unpadded_vocab;
        var rules_buf: [engine.round_rows]cuda.sample.Rule = undefined;
        var metas_buf: [engine.round_rows]i32 = undefined;
        var bv_wins: [engine.max_slots]?BvWindow = @splat(null);
        var any_bv = false;
        var need_gpu_draw = false;
        var run_start: usize = 0;
        var run_len: usize = 0;
        var row0: usize = 0;
        for (windows, chains[0..windows.len], bv_wins[0..windows.len]) |w, chain, *bv_win| {
            const l = &b.lanes_[chain.slot].?;
            const n = chain.tokens.len;
            bv_win.* = b.bvMatch(w, l, chain, rows);
            if (bv_win.* != null) any_bv = true;
            if (w.stream.drafts and b.drafter != null) {
                const d = &b.drafter.?;
                const from = b.m.taps.?.buffer + row0 * dspark.tap_stride;
                const session = d.session(chain.slot);
                try b.m.copy(b.s, session.taps + session.pending * dspark.tap_stride, from, n * dspark.tap_stride);
            }
            const active_bv = bv_win.* != null and !bv_win.*.?.keyed;
            const src = b.m.s.logits + row0 * v * 4;
            if (active_bv) {
                if (run_len > 0) {
                    try b.drawSampledBatch(b.m.s.logits + run_start * v * 4, rules_buf[0..run_len], metas_buf[0..run_len], token_ring + run_start, rows);
                    need_gpu_draw = true;
                    run_len = 0;
                }
            } else if (w.masks.len == 0 and l.sampled) {
                if (run_len == 0) run_start = row0;
                for (0..n) |i| {
                    rules_buf[run_len + i] = l.rule_val;
                    metas_buf[run_len + i] = @intCast(w.positions[i] - 1);
                }
                run_len += n;
            } else {
                if (run_len > 0) {
                    try b.drawSampledBatch(b.m.s.logits + run_start * v * 4, rules_buf[0..run_len], metas_buf[0..run_len], token_ring + run_start, rows);
                    need_gpu_draw = true;
                    run_len = 0;
                }
                if (w.masks.len == 0)
                    try b.drawRows(l, src, n, w.positions[0], token_ring + row0)
                else
                    try b.drawMasked(w.stream, src, w.positions, token_ring + row0, w.masks);
                need_gpu_draw = true;
            }
            row0 += n;
        }
        if (run_len > 0) {
            try b.drawSampledBatch(b.m.s.logits + run_start * v * 4, rules_buf[0..run_len], metas_buf[0..run_len], token_ring + run_start, rows);
            need_gpu_draw = true;
        }
        if (any_bv) {
            var tail: BvTail = undefined;
            var n_law: usize = 0;
            var n_full: usize = 0;
            const bv_bf16 = b.m.s.raw + bv_bf16_off;
            row0 = 0;
            for (windows, chains[0..windows.len], bv_wins[0..windows.len]) |w, chain, bv_win| {
                const l = &b.lanes_[chain.slot].?;
                const n = chain.tokens.len;
                if (bv_win) |info| {
                    try ops.tobf(&b.k.glue, b.s, b.m.s.logits + row0 * v * 4, n, v, v, bv_bf16 + row0 * v * 2, v, 0, v);
                    const nonce = if (info.full) bvNonce(w, l) else 0;
                    for (0..n) |r| {
                        const dst = row0 + r;
                        tail.rules[dst] = l.rule_val;
                        if (info.full) {
                            const k = n_full + r;
                            tail.full_rows[k] = @intCast(dst);
                            tail.full_seed[k] = bv.fallbackSeed(l.rule_val.seed, nonce, r);
                            if (r + 1 < n) {
                                @memcpy(&tail.full_cand[k], info.session.bv_rows[r][0..bv.top]);
                            } else {
                                tail.full_cand[k] = @splat(bv.none);
                            }
                        } else {
                            tail.law_rows[n_law + r] = @intCast(dst);
                        }
                    }
                    if (info.full) n_full += n else n_law += n;
                }
                row0 += n;
            }
            const upload_len: usize = if (n_full != 0) @sizeOf(BvTail) else @offsetOf(BvTail, "full_rows");
            try b.upload(b.m.s.raw, std.mem.asBytes(&tail)[0..upload_len]);
            if (n_law != 0) try b.k.draws.lawRowsAt(b.s, bv_bf16, v, b.m.s.raw + @offsetOf(BvTail, "rules"), b.m.s.raw + @offsetOf(BvTail, "law_rows"), b.m.s.raw + bv_law_off, n_law);
            if (n_full != 0) try b.k.draws.lawFullAt(b.s, bv_bf16, v, b.m.s.raw + @offsetOf(BvTail, "rules"), b.m.s.raw + @offsetOf(BvTail, "full_rows"), b.m.s.raw + @offsetOf(BvTail, "full_cand"), b.m.s.raw + @offsetOf(BvTail, "full_seed"), b.m.s.raw + bv_law_off, n_full);
            if (b.bv_readback == null) b.bv_readback = try cuda.HostBuffer.alloc(b.d, engine.round_rows * bv.law_words * 4);
            const rb = b.bv_readback.?;
            {
                errdefer {
                    cuda.copy_source.retainPinned(b.d, rb, b.s);
                    b.bv_readback = null;
                }
                try b.d.check(b.d.api.cuMemcpyDtoHAsync_v2(rb.bytes.ptr, b.m.s.raw + bv_law_off, rows * bv.law_words * 4, b.s.handle), "cuMemcpyDtoHAsync");
                try b.s.synchronize();
            }
        } else {
            try b.s.synchronize();
        }
        var got: [engine.round_rows]u32 = undefined;
        if (need_gpu_draw) try b.tokens.download(token_ring * 4, std.mem.sliceAsBytes(got[0..rows]));
        const law_words = if (any_bv) b.bv_readback.?.slice(u32)[0 .. rows * bv.law_words] else null;
        row0 = 0;
        for (windows, chains[0..windows.len], out, bv_wins[0..windows.len]) |w, chain, o, bv_win| {
            const l = &b.lanes_[chain.slot].?;
            const n = chain.tokens.len;
            if (bv_win) |info| {
                const ok = b.blockVerify(w, l, info, law_words.?[row0 * bv.law_words ..][0 .. n * bv.law_words], chain.tokens[1..], got[row0..][0..n]);
                if (!ok and !info.keyed) {
                    var fb_rules: [window_rows]cuda.sample.Rule = undefined;
                    var fb_metas: [window_rows]i32 = undefined;
                    for (0..n) |r| {
                        fb_rules[r] = l.rule_val;
                        fb_metas[r] = @intCast(w.positions[r] - 1);
                    }
                    try b.drawSampledBatch(b.m.s.logits + row0 * v * 4, fb_rules[0..n], fb_metas[0..n], token_ring + row0, 0);
                    try b.s.synchronize();
                    try b.tokens.download(@intCast((token_ring + row0) * 4), std.mem.sliceAsBytes(got[row0..][0..n]));
                }
                info.session.bv_valid = false;
            }
            @memcpy(o.sampled[0..n], got[row0..][0..n]);
            @memcpy(o.drafts[0 .. n - 1], chain.tokens[1..]);
            l.len = l.base + n;
            if (b.m.loopcd.skip_rows != 0) {
                l.thinking_before_verify = chain.thinking_before;
                l.thinking = loop_logits.thinkingAfter(chain.thinking_before, chain.tokens);
            }
            row0 += n;
        }
    }

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const b = self(ptr);
        if (windows.len != paths.len) return error.BadWindows;
        for (windows, paths) |w, path| {
            const l = try b.laneOf(w.stream);
            if (path.len == 0 or path.len > l.rows.items.len) return error.EmptyPath;
            for (path, 0..) |row, i| if (row != i) return error.ChainsOnly;
            if (path.len < l.rows.items.len) try b.m.rewind(b.k, b.s, path.len);
            l.len = l.base + path.len;
            if (b.m.loopcd.skip_rows != 0) l.thinking = loop_logits.thinkingAfter(l.thinking_before_verify, l.rows.items[0..path.len]);
        }
    }

    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const b = self(ptr);
        var storage: [engine.max_slots]draft_runtime.Drafter.Proposal = undefined;
        var proposals = std.ArrayList(draft_runtime.Drafter.Proposal).initBuffer(&storage);
        for (requests) |r| if (try b.draftRequest(r)) |proposal| {
            if (b.drafter.? == .dflash2) try proposals.appendBounded(proposal) else try b.drafter.?.propose(b.m.slot, b.m, b.k, b.s, proposal.pending, proposal.n, proposal.rule);
        };
        if (proposals.items.len != 0) try b.drafter.?.proposeBatch(b.m, b.k, b.s, proposals.items);
    }

    fn draftRequest(b: *Backend, r: be.DraftRequest) !?draft_runtime.Drafter.Proposal {
        if (r.lanes != null) return error.ChainsOnly;
        const l = try b.laneOf(r.stream);
        const d = if (b.m.capture_taps) &b.drafter.? else {
            if (r.depth != 0) return error.NoDraftHead;
            return null;
        };
        const session = d.session(b.m.slot);
        const pending = if (r.rows) |rows| blk: {
            if (r.start != l.base or rows.len == 0 or rows.len > l.len - l.base or rows.len > r.follow.len or r.position != r.start + rows.len + 1)
                return error.PositionMismatch;
            for (rows, 0..) |row, i| if (row != i) return error.ChainsOnly;
            if (session.end + session.pending != l.base) return error.DraftContextGap;
            session.pending += rows.len;
            session.held_len = 0;
            session.bv_valid = false;
            session.bv_keyed = false;
            if (r.depth != 0 or session.pending >= window_rows or !r.stream.shared_round) {
                try d.absorb(b.m.slot, &b.k.glue, b.s, session.taps, session.end, session.pending, b.m.w.c.text.eps);
                session.pending = 0;
            }
            break :blk r.follow[rows.len - 1];
        } else blk: {
            if (r.position != l.len + 1) return error.PositionMismatch;
            if (r.depth == 0) return null;
            break :blk try b.feed(r.first orelse return error.NoFirstToken);
        };
        if (r.depth == 0) return null;
        var proposal: draft_runtime.Drafter.Proposal = .{ .slot = b.m.slot, .pending = pending, .n = r.depth, .rule = if (l.sampled) l.rule else null };
        if (l.sampled and d.* == .dflash2 and (bv.on() or bv.stats()) and b.k.draws.law_rows_at_fn != null) {
            if (bv.on() and (bv.eligible(l.rule_val) or (bv.fullOn() and bv.fullEligible(l.rule_val) and b.k.draws.law_full_at_fn != null))) {
                session.bv_holds += 1;
                proposal.bv_rule = .{
                    .seed = bv.draftSeed(l.rule_val.seed, session.bv_holds),
                    .inv_t = l.rule_val.inv_t,
                    .top_p = 1.0,
                    .near = 0.0,
                    .min_log = -std.math.inf(f32),
                    .top_k = bv.top,
                };
                proposal.bv_export = true;
                proposal.bv_keyed = false;
            } else if (bv.stats() and bv.eligible(l.rule_val)) {
                proposal.bv_export = true;
                proposal.bv_keyed = true;
            }
        }
        return proposal;
    }

    pub fn stateLane(b: *Backend, owner: ?*anyopaque) !*Lane {
        const s: *const lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoOwner));
        return b.laneOf(s);
    }

    pub fn saveState(b: *Backend, owner: ?*anyopaque, at: u32) !*Model.Saved {
        const l = try b.stateLane(owner);
        if ((l.fill orelse l.len) != at) return error.NotAtMark;
        const saved = try b.m.save(b.s, at);
        saved.thinking = l.thinking;
        return saved;
    }

    pub fn restoreState(b: *Backend, owner: ?*anyopaque, saved: *const Model.Saved) !void {
        const l = try b.stateLane(owner);
        try b.m.restore(b.s, saved);
        l.len = saved.at;
        l.thinking = saved.thinking;
    }

    fn release(ptr: *anyopaque, s: *lanes.Stream) void {
        const b = self(ptr);
        const i = b.slotOf(s) orelse return;
        if (b.lanes_[i]) |*l| {
            pages.finish(b.m, &l.lease);
            l.rows.deinit(b.gpa);
            b.gpa.free(l.cache.marks);
        }
        b.lanes_[i] = null;
        b.streams[i] = null;
    }
};
