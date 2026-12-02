//! Shared Mini CUDA forward, adapted from TensorFold #4786.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const ops = @import("ops.zig");
const logits = @import("loop_logits.zig");
const attention = @import("kernels.zig");
const modelopt = @import("modelopt.zig");
const exl3_experts = @import("loop_exl3_experts.zig");
const loop_bf16x = @import("loop_bf16x.zig");
const loop_math = @import("loop_math_cuda.zig");
const engine = @import("loop_engine.zig");
const Model = engine.Model;
const Kernels = engine.Kernels;
const prompt_rows = engine.prompt_rows;
const window_rows = engine.window_rows;
const max_tiles = attention.tileCount(prompt_rows, 4);
const window_tiles: usize = 2; // up to 16 rows at the Mini's three query heads per KV head
fn promptTileStride(rows: usize) usize {
    // Retain the v3 allocation on 16 GiB cards.
    return attention.tileCount(@max(rows, 4096), 4);
}

pub fn tileStorage(rows: usize) usize {
    return @max(2 * promptTileStride(rows), engine.max_slots * 2 * window_tiles);
}

pub const Chain = struct {
    slot: usize,
    position: usize,
    tokens: []const u32,
    record: bool = false,
    sampled: bool = false,
    thinking_before: bool = false,
};

const Part = struct {
    slot: u8 = 0,
    row0: u16 = 0,
    rows: u16 = 0,
    tiles: [2]u16 = @splat(0),
    record: bool = false,
};

// Also used as the graph key. All addresses depend only on this shape and model allocations.
pub const Shape = struct {
    parts: [engine.max_slots]Part = @splat(.{}),
    count: usize,
    rows: usize = 0,
    head0: usize,
    heads: usize,
    taps: bool,
    decode: bool = false,
    all_sampled: bool = false,
    lazy_k: u8 = 0,
    skip_ref_head: bool = false,
    global_subs: u16 = 0,
    prompt_last_pos: ?u32 = null,
};

fn tileOffset(count: usize, i: usize, kind: usize, rows: usize) usize {
    return (2 * i + kind) * (if (count == 1) promptTileStride(rows) else window_tiles);
}

fn shapeFor(chains: []const Chain, head0: usize, heads: usize, taps: bool, context: usize, slots: usize, rows_per_pass: usize, groups: [2]u32) !Shape {
    if (chains.len == 0 or chains.len > engine.max_slots or heads > engine.round_rows) return error.BadLoopRows;
    var shape: Shape = .{ .count = chains.len, .head0 = head0, .heads = heads, .taps = taps };
    var seen: std.StaticBitSet(engine.max_slots) = .empty;
    for (chains, shape.parts[0..chains.len]) |chain, *part| {
        const n = chain.tokens.len;
        if (chain.slot >= slots or n == 0 or chain.position > context or n > context - chain.position or n > rows_per_pass - shape.rows)
            return error.BadLoopRows;
        if (seen.isSet(chain.slot)) return error.BadLoopRows;
        seen.set(chain.slot);
        if ((chain.record or chains.len > 1) and n > window_rows) return error.WindowTooWide;
        const tiles = [2]usize{ attention.tileCount(n, groups[0]), attention.tileCount(n, groups[1]) };
        const capacity = if (chains.len == 1) promptTileStride(rows_per_pass) else window_tiles;
        if (tiles[0] > capacity or tiles[1] > capacity) return error.TooManyTiles;
        part.* = .{
            .slot = @intCast(chain.slot),
            .row0 = @intCast(shape.rows),
            .rows = @intCast(n),
            .record = chain.record,
            .tiles = .{ @intCast(tiles[0]), @intCast(tiles[1]) },
        };
        shape.rows += n;
    }
    if ((chains.len > 1 and shape.rows > engine.round_rows) or head0 > shape.rows or heads > shape.rows - head0)
        return error.BadLoopRows;
    return shape;
}

/// Stage inputs for a prompt or decode. Only an uncaptured prompt carries its last position on the host.
pub fn prepare(m: *Model, s: cuda.Stream, chains: []const Chain, head0: usize, heads: usize, taps: bool) !Shape {
    const c = m.w.c.text;
    const groups = [2]u32{ c.local.q / c.local.kv, c.global.q / c.global.kv };
    var shape = try shapeFor(chains, head0, heads, taps, m.context, m.n_slots, m.promptRows(), groups);
    if (chains.len == 1 and !chains[0].record)
        shape.prompt_last_pos = @intCast(chains[0].position + chains[0].tokens.len - 1);
    var ids: [prompt_rows]i32 = undefined;
    var pos: [prompt_rows]i32 = undefined;
    const seg_of: [prompt_rows]i32 = @splat(0);
    var segs: [engine.max_slots]attention.Seg = undefined;
    for (chains, shape.parts[0..chains.len], 0..) |chain, part, i| {
        const row0: usize = part.row0;
        for (chain.tokens, 0..) |token, j| {
            ids[row0 + j] = @intCast(token);
            pos[row0 + j] = @intCast(chain.position + j);
        }
        segs[i] = .{ .row0 = 0, .n = part.rows, .p0 = @intCast(chain.position), .off = 0 };
        for (groups, 0..) |group, kind| {
            var tiles: [max_tiles]attention.Tile = undefined;
            const count = try attention.tiles(segs[i..][0..1], group, &tiles);
            const at = tileOffset(chains.len, i, kind, m.promptRows());
            try m.upload(s, m.s.tiles + at * @sizeOf(attention.Tile), std.mem.sliceAsBytes(tiles[0..count]));
        }
    }
    try m.upload(s, m.s.ids, std.mem.sliceAsBytes(ids[0..shape.rows]));
    try m.upload(s, m.s.pos, std.mem.sliceAsBytes(pos[0..shape.rows]));
    try m.upload(s, m.s.seg_of, std.mem.sliceAsBytes(seg_of[0..shape.rows]));
    try m.upload(s, m.s.segs, std.mem.sliceAsBytes(segs[0..chains.len]));
    if (m.pages != null) {
        for (chains, segs[0..chains.len]) |chain, *seg| {
            seg.paged = 1;
            seg.off = @bitCast(m.pageTable(chain.slot));
        }
        try m.upload(s, m.s.segs + engine.max_slots * @sizeOf(attention.Seg), std.mem.sliceAsBytes(segs[0..chains.len]));
    }
    for (shape.parts[0..shape.count]) |part| m.slots[part.slot].recorded = if (part.record) part.rows else 0;
    if (m.loopcd.skip_rows != 0 and heads > 0) {
        var flags: [prompt_rows]u8 = undefined;
        for (chains, shape.parts[0..chains.len]) |chain, part| {
            var thinking = chain.thinking_before;
            for (chain.tokens, flags[part.row0..][0..part.rows]) |token, *flag| {
                thinking = logits.thinkingAfter(thinking, &.{token});
                flag.* = @intFromBool(thinking);
            }
        }
        var all_thinking = true;
        for (flags[head0..][0..heads]) |f| {
            if (f == 0) {
                all_thinking = false;
                break;
            }
        }
        shape.skip_ref_head = all_thinking;
        if (!all_thinking) try m.upload(s, m.loopcd.skip_rows, flags[head0..][0..heads]);
    }
    if (m.loopcd.weight != 0 and heads > 0) {
        m.loopcd.reference = m.s.logits + @as(u64, heads) * c.unpadded_vocab * 4;
    }
    return shape;
}

/// Stage a decode graph's inputs. Sparse head rows are available only to eligible greedy or bounded top-k draws.
pub fn prepareDecode(m: *Model, k: *const Kernels, s: cuda.Stream, chains: []const Chain, heads: usize, taps: bool, lazy_k: u8) !Shape {
    var shape = try prepare(m, s, chains, 0, heads, taps);
    shape.decode = true;
    shape.prompt_last_pos = null;
    var max_pos: usize = 0;
    for (chains) |chain| max_pos = @max(max_pos, chain.position + chain.tokens.len - 1);
    const need_subs = max_pos / attention.global_sub + 1;
    const max_subs = attention.chunks(m.context - 1, attention.global_chunk) * attention.subs;
    shape.global_subs = @intCast(@min(max_subs, std.math.ceilPowerOfTwo(usize, need_subs) catch max_subs));
    if (chains.len > 1) {
        shape.all_sampled = for (chains) |chain| {
            if (!chain.sampled) break false;
        } else true;
    }
    if (m.lazy_head) |head| {
        // The certified greedy head uses the scalar score order at every width.
        const max_heads: usize = if (lazy_k == 1 and !k.glue.stable_decode_arithmetic) 16 else @import("loop_lazy_head.zig").max_rows;
        if (heads <= max_heads and (lazy_k <= 1 or head.cap <= 0x1p100) and (m.loopcd.weight == 0 or shape.skip_ref_head)) shape.lazy_k = lazy_k;
    }
    return shape;
}

/// The row-wise kernels share one forward. Each slot runs convolution and attention on its own state.
pub fn execute(m: *Model, k: *Kernels, s: cuda.Stream, shape: Shape) !void {
    return executePrompt(m, k, s, shape, null);
}

pub const RoundProf = struct {
    embed_ms: f64 = 0,
    attn_mix_ms: f64 = 0,
    attn_qkv_ms: f64 = 0,
    attn_kv_attend_ms: f64 = 0,
    attn_o_conv_ms: f64 = 0,
    mlp_mix_ms: f64 = 0,
    router_ms: f64 = 0,
    moe_ms: f64 = 0,
    moe_route_ms: f64 = 0,
    moe_rot_ms: f64 = 0,
    moe_gu_ms: f64 = 0,
    moe_act_ms: f64 = 0,
    moe_dn_ms: f64 = 0,
    moe_comb_ms: f64 = 0,
    mlp_conv_ms: f64 = 0,
    bank_copy_ms: f64 = 0,
    final_head_ms: f64 = 0,
    total_ms: f64 = 0,
    visits: usize = 0,
};

const ProfState = struct {
    ev_start: cuda.Event,
    ev_embed: cuda.Event,
    ev_end: cuda.Event,
    visits: [][10]cuda.Event,
    moe: [][7]cuda.Event,
    ran: usize = 0,
};

pub fn executePrompt(m: *Model, k: *Kernels, s: cuda.Stream, shape: Shape, images: ?@import("mini_vision.zig").Rows) !void {
    return executePromptImpl(m, k, s, shape, images, false, null);
}

pub fn profilePrompt(gpa: std.mem.Allocator, m: *Model, k: *Kernels, s: cuda.Stream, shape: Shape) !RoundProf {
    const n = m.layout.n;
    const visits = try gpa.alloc([10]cuda.Event, n);
    defer gpa.free(visits);
    const moe = try gpa.alloc([7]cuda.Event, n);
    defer gpa.free(moe);
    var init_v: usize = 0;
    var init_m: usize = 0;
    var ev_start = try cuda.Event.init(m.d, true);
    defer ev_start.deinit();
    var ev_embed = try cuda.Event.init(m.d, true);
    defer ev_embed.deinit();
    var ev_end = try cuda.Event.init(m.d, true);
    defer ev_end.deinit();
    errdefer {
        for (visits[0..init_v]) |*row| for (row) |*e| e.deinit();
        for (moe[0..init_m]) |*row| for (row) |*e| e.deinit();
    }
    for (visits) |*row| {
        for (row, 0..) |*e, j| {
            errdefer for (row[0..j]) |*prev| prev.deinit();
            e.* = try cuda.Event.init(m.d, true);
        }
        init_v += 1;
    }
    for (moe) |*row| {
        for (row, 0..) |*e, j| {
            errdefer for (row[0..j]) |*prev| prev.deinit();
            e.* = try cuda.Event.init(m.d, true);
        }
        init_m += 1;
    }
    defer {
        for (visits) |*row| for (row) |*e| e.deinit();
        for (moe) |*row| for (row) |*e| e.deinit();
    }
    var st: ProfState = .{ .ev_start = ev_start, .ev_embed = ev_embed, .ev_end = ev_end, .visits = visits, .moe = moe };
    try executePromptImpl(m, k, s, shape, null, true, &st);
    try s.synchronize();
    var out: RoundProf = .{ .visits = st.ran };
    out.total_ms = try cuda.Event.elapsedMs(ev_start, ev_end);
    out.embed_ms = try cuda.Event.elapsedMs(ev_start, ev_embed);
    for (0..st.ran) |i| {
        const ve = &visits[i];
        out.attn_mix_ms += try cuda.Event.elapsedMs(ve[0], ve[1]);
        out.attn_qkv_ms += try cuda.Event.elapsedMs(ve[1], ve[2]);
        out.attn_kv_attend_ms += try cuda.Event.elapsedMs(ve[2], ve[3]);
        out.attn_o_conv_ms += try cuda.Event.elapsedMs(ve[3], ve[4]);
        out.mlp_mix_ms += try cuda.Event.elapsedMs(ve[4], ve[5]);
        out.router_ms += try cuda.Event.elapsedMs(ve[5], ve[6]);
        out.moe_ms += try cuda.Event.elapsedMs(ve[6], ve[7]);
        out.mlp_conv_ms += try cuda.Event.elapsedMs(ve[7], ve[8]);
        out.bank_copy_ms += try cuda.Event.elapsedMs(ve[8], ve[9]);
        if (m.w.c.exl3) {
            const me = &moe[i];
            out.moe_route_ms += try cuda.Event.elapsedMs(me[0], me[1]);
            out.moe_rot_ms += try cuda.Event.elapsedMs(me[1], me[2]);
            out.moe_gu_ms += try cuda.Event.elapsedMs(me[2], me[3]);
            out.moe_act_ms += try cuda.Event.elapsedMs(me[3], me[4]);
            out.moe_dn_ms += try cuda.Event.elapsedMs(me[4], me[5]);
            out.moe_comb_ms += try cuda.Event.elapsedMs(me[5], me[6]);
        }
    }
    if (st.ran > 0) {
        out.final_head_ms = try cuda.Event.elapsedMs(visits[st.ran - 1][9], ev_end);
    }
    return out;
}

fn executePromptImpl(m: *Model, k: *Kernels, s: cuda.Stream, shape: Shape, images: ?@import("mini_vision.zig").Rows, comptime prof_on: bool, prof: ?*ProfState) !void {
    const c = m.w.c.text;
    const h: usize = c.hidden;
    const rows = shape.rows;
    const parts = shape.parts[0..shape.count];
    const batch_allowed = switch (k.attn.decode_batch) {
        .off => false,
        .sampled => shape.all_sampled,
        .all => true,
    };
    // Global decode uses one partial per sub-chunk. The prompt allocation also covers this packed round.
    const batched = shape.decode and m.w.c.exl3 and shape.count > 1 and batch_allowed and
        rows * attention.subs <= m.promptRows();
    const single_decode = shape.decode and m.w.c.exl3 and shape.count == 1 and rows <= window_rows;
    const fused_prep = (batched or single_decode) and k.attn.decode_conv_prep;
    const gate_roles = if (shape.decode and m.w.c.exl3 and rows <= 128 and h == 2304) k.loop.decode_gates else null;
    const loop_tc = !shape.decode and h % 64 == 0 and k.loop.gate_tc != null and k.loop.messages_coef != null and k.loop.ar_inv != null;
    const selected = m.slot;
    defer m.slot = selected;
    const conv_at = m.layout.at(0).conv_offset;
    if (prof_on) try prof.?.ev_start.record(s);
    for (parts) |part| {
        m.slot = part.slot;
        if (part.record) try m.copy(s, m.slots[part.slot].backup.ptr, m.slotBase() + conv_at, m.layout.bytes - conv_at);
    }

    try ops.embed(&k.glue, s, m.s.ids, rows, m.w.embed, m.w.embed_norm, m.s.partial_a, h, c.eps);
    if (images) |p| try p.splice(m.d, s, rows, h, m.s.partial_a);
    if (prof_on) try prof.?.ev_embed.record(s);
    var partial = m.s.partial_a;
    var next = m.s.partial_b;
    var n_blocks: usize = 0;
    var trimmed = false;
    const lp = c.loop.?;
    const taps = if (shape.taps) m.taps else null;

    // Insert the reference coda immediately at the first core exit, before pass two resets the residual.
    const first_exit = lp.core_end;
    const main_visits = m.w.p.n_visits;
    const reference_visits = m.layout.n - main_visits;
    for (0..m.layout.n) |visit_i| {
        if (prof_on) {
            prof.?.ran = visit_i + 1;
            try prof.?.visits[visit_i][0].record(s);
        }
        const reference = visit_i >= first_exit and visit_i < first_exit + reference_visits;
        const slot = if (reference) main_visits + visit_i - first_exit else visit_i - if (visit_i >= first_exit) reference_visits else 0;
        const visit = m.w.p.referenceVisit(@intCast(slot), lp);
        if (if (reference) null else taps) |t| {
            const channel: ?usize = switch (visit.cache_slot) {
                5 => 0,
                23 => 1,
                41 => 2,
                else => null,
            };
            if (channel) |ch| try @import("dspark_ops.zig").tap(t.function, s, partial, t.buffer, rows, h, ch);
        }
        const layer = m.w.p.at(visit.layer);
        const lw = &m.w.layers[visit.layer];
        if (visit.pass >= 2 and visit.layer == lp.core_start) {
            try m.copy(s, partial, m.s.prelude, rows * h * 2);
            n_blocks = 1; // block zero is the embedding; later passes never inherit completed blocks
        }
        const messages = visit.hasMessages();
        if (messages) {
            const core_j = visit.layer - lp.core_start;
            if (loop_tc) {
                try loop_math.messagesCoef(&k.loop, s, m.s.bank0, m.s.bank1, m.w.cross_qm + 2 * core_j * h * 4, m.w.cross_kv + 2 * core_j * h * 4, m.s.messages, rows, h, c.eps);
            } else {
                try loop_math.messages(&k.loop, s, m.s.bank0, m.s.bank1, m.w.cross_qm + 2 * core_j * h * 4, m.w.cross_kv + 2 * core_j * h * 4, m.s.messages, rows, 1, h, c.eps);
            }
        }
        const nq: usize = if (layer.kind == .global) 3 else 1;
        const query = m.w.attn_queries[visit.layer];
        const blocks = m.s.blocks[0..n_blocks];
        const raw_stride = rows * h * 4;
        const norm_stride = rows * h * 2;
        if (messages) {
            if (loop_tc) {
                try loop_math.arInv(&k.loop, s, m.arBlocks(blocks, partial, query, m.s.raw, nq, true, rows), m.s.gate_inputs);
                var tc: loop_math.GateTcArgs = .{
                    .bank0 = m.s.bank0,
                    .bank1 = m.s.bank1,
                    .msg_coef = m.s.messages,
                    .rows = @intCast(rows),
                    .h_dim = @intCast(h),
                    .eps = c.eps,
                };
                for (lw.controllers[0..3], 0..) |ctl, role| {
                    const hq = if (nq == 1) 0 else role;
                    tc.h[role] = m.s.raw + hq * raw_stride;
                    tc.inv_h[role] = m.s.gate_inputs + hq * rows * 4;
                    tc.down_w[role] = ctl.down;
                    tc.forget[role] = ctl.forget;
                    tc.gain[role] = ctl.gain;
                    tc.norm[role] = lw.attn.norms[role];
                    tc.out[role] = m.s.normalized + role * norm_stride;
                    tc.slot[role] = @intCast(role);
                }
                try loop_math.gateTcRoles(&k.loop, s, tc, 3);
            } else if (gate_roles) |f| {
                try loop_math.ar(&k.loop, s, m.arBlocks(blocks, partial, query, m.s.raw, nq, true, rows));
                var args: [3]loop_math.DecodeGateRole = undefined;
                for (&args, lw.controllers[0..3], 0..) |*arg, ctl, role| {
                    arg.* = .{
                        .state = m.s.raw + (if (nq == 1) 0 else role) * raw_stride,
                        .message = m.s.messages + role * raw_stride,
                        .down = ctl.down,
                        .forget = ctl.forget,
                        .gain = ctl.gain,
                        .zeta = m.s.gate_inputs + role * rows * loop_math.rank * 2,
                        .norm = lw.attn.norms[role],
                        .out = m.s.normalized + role * norm_stride,
                    };
                }
                // The head's logits buffer (round_rows x vocab FP32) is idle inside the layers: the split gate's values.
                const use_split = k.loop.gate_split or rows > 16;
                try loop_math.gateNormRoles(&k.loop, f, s, args, @intCast(rows), c.eps, if (use_split) m.s.logits else 0);
            } else {
                if (nq == 3) {
                    try loop_math.ar(&k.loop, s, m.arBlocks(blocks, partial, query, m.s.raw, 3, true, rows));
                } else {
                    // A sliding layer stores one query; each gated role gets its own AR result from that query.
                    try loop_math.arRoles(&k.loop, s, m.arBlocks(blocks, partial, query, m.s.raw, 1, true, rows));
                }
                for (0..3) |role| {
                    const state = m.s.raw + role * raw_stride;
                    try gateNorm(m, k, s, lw.controllers[role], state, m.s.messages + role * raw_stride, lw.attn.norms[role], m.s.normalized + role * norm_stride, rows);
                }
            }
        } else {
            try ops.mix(&k.glue, s, m.mixArgs(blocks, partial, query, lw.attn.norms, m.s.normalized, nq, true, rows));
        }
        const u_q = m.s.normalized;
        const u_k = if (layer.kind == .global or messages) m.s.normalized + norm_stride else u_q;
        const u_v = if (layer.kind == .global or messages) m.s.normalized + 2 * norm_stride else u_q;
        const q_width: usize = @as(usize, layer.heads.q) * layer.heads.dim;
        const kv_width: usize = @as(usize, layer.heads.kv) * layer.heads.dim;
        if (m.trim_tail != 0 and !shape.decode and shape.count == 1 and
            visit.cache_slot + 1 == m.w.p.n_visits and layer.kind == .global and
            !messages and !layer.boundary and lw.attn.exl3 != null)
        {
            try trimLast(m, k, s, shape, visit, layer, lw, partial, next, n_blocks, u_q, u_k, u_v);
            std.mem.swap(u64, &partial, &next);
            trimmed = true;
            break;
        }
        if (prof_on) try prof.?.visits[visit_i][1].record(s);
        if (lw.attn.exl3) |a| {
            try k.projectAttention(s, a, .{ u_q, u_k, u_v }, .{ m.s.q_raw, m.s.k_raw, m.s.v_raw, m.s.gate }, rows, !shape.decode and shape.count == 1, shape.decode);
        } else {
            try loop_math.projectQkv(&k.loop, s, u_q, u_k, u_v, lw.attn.wq, lw.attn.wk, lw.attn.wv, m.s.q_raw, m.s.k_raw, m.s.v_raw, rows, h, q_width, kv_width);
            try ops.rowdot(&k.glue, s, u_q, lw.attn.gate, m.s.gate, rows, q_width, h, true, false);
        }
        if (prof_on) try prof.?.visits[visit_i][2].record(s);
        try ops.rowdot(&k.glue, s, u_q, lw.attn.wr, m.s.rel_raw, rows, layer.heads.q * c.d_rel, h, true, false);
        try ops.rowdot(&k.glue, s, u_q, lw.attn.sink, m.s.sink, rows, layer.heads.q, h, true, false);

        const geometry = m.layerGeometry(visit.layer);
        const dynamic = layer.kind == .global;
        const conv_width = @as(usize, layer.heads.kv) * config.conv_taps;
        if (dynamic) for (0..2) |kind| {
            const dyn_out = if (kind == 0) m.s.k_dynamic else m.s.v_dynamic;
            try ops.rowdotDecode(&k.glue, s, if (kind == 0) u_k else u_v, if (kind == 0) lw.attn.k_dynamic else lw.attn.v_dynamic, dyn_out, rows, conv_width, h, false, shape.decode);
            try loop_math.roundBf16(&k.loop, s, dyn_out, dyn_out, rows * conv_width);
        };
        const stride = attention.slotsFor(geometry, m.context);
        const part_capacity = m.promptRows() * layer.heads.q * stride;
        const prep: attention.Prep = .{ .qk_clip = c.qk_clip, .rel_clip = c.rel_clip, .floor = @floatFromInt(c.log_floor), .alpha = c.log_alpha, .eps = c.eps };
        if (batched or fused_prep) {
            var desc: attention.DecodeParts = std.mem.zeroes(attention.DecodeParts);
            var widest: u32 = 0;
            var tiles: u32 = 0;
            const kind: usize = @intFromBool(dynamic);
            for (parts, desc.part[0..parts.len]) |part, *d| {
                m.slot = part.slot;
                const cache = m.cacheOf(visit.cache_slot);
                if (!fused_prep) try convKv(m, k, s, lw, part, visit.cache_slot, dynamic, kv_width, conv_width, layer.heads.kv);
                d.* = .{
                    .k_cache = cache.k,
                    .v_cache = cache.v,
                    .k_state = if (fused_prep) m.convOf(visit.cache_slot, 0) else 0,
                    .v_state = if (fused_prep) m.convOf(visit.cache_slot, 1) else 0,
                    .k_hist = if (fused_prep and part.record) m.histOf(visit.cache_slot, 0) else 0,
                    .v_hist = if (fused_prep and part.record) m.histOf(visit.cache_slot, 1) else 0,
                    .row0 = part.row0,
                    .rows = part.rows,
                };
                widest = @max(widest, part.rows);
                tiles = @max(tiles, part.tiles[kind]);
            }
            const r: attention.Rows = .{
                .rows = @intCast(rows),
                .heads = layer.heads.q,
                .kv_heads = layer.heads.kv,
                .pos = m.s.pos,
                .seg_of = m.s.seg_of,
                .segs = m.s.segs + (if (dynamic and m.pages != null) @as(usize, engine.max_slots) * @sizeOf(attention.Seg) else 0),
                .tiles = m.s.tiles + tileOffset(shape.count, 0, kind, m.promptRows()) * @sizeOf(attention.Tile),
                .n_tiles = tiles,
                .last_pos = @intCast(m.context - 1),
                .streams = @intCast(parts.len),
                .decode = true,
                .active_global_subs = if (shape.decode and dynamic) shape.global_subs else 0,
            };
            const fp8 = m.layout.format == .fp8;
            try attention.prepDecode(&k.attn, s, r, geometry, prep, .{
                .raw = .{ m.s.q_raw, if (fused_prep) m.s.k_raw else m.s.k_conv, if (fused_prep) m.s.v_raw else m.s.v_conv, m.s.rel_raw },
                .scales = .{ lw.attn.q_scale, lw.attn.rel_scale },
                .q = m.s.q_prepared,
                .rel = m.s.rel_prepared,
                .weights = .{ lw.attn.k_conv, lw.attn.v_conv },
                .dynamic = if (dynamic) .{ m.s.k_dynamic, m.s.v_dynamic } else .{ 0, 0 },
            }, desc, widest, fp8);
            try attention.relTable(&k.attn, s, r, m.s.rel_prepared, lw.attn.rel_proj, m.s.rel_table);
            if (batched) {
                try attention.attendDecode(&k.attn, s, r, geometry, stride, .{
                    .q = m.s.q_prepared,
                    .tab = m.s.rel_table,
                    .part_o = m.s.part_o,
                    .part_ml = m.s.part_ml,
                    .sink = m.s.sink,
                    .gate = m.s.gate,
                    .out = m.s.attn_heads,
                }, desc, fp8);
            } else {
                try attention.attend(&k.attn, s, r, geometry, stride, part_capacity, m.s.q_prepared, m.cacheOf(visit.cache_slot), m.s.rel_table, m.s.part_o, m.s.part_ml, m.s.sink, m.s.gate, m.s.attn_heads);
            }
        } else for (parts, 0..) |part, i| {
            m.slot = part.slot;
            const r0: usize = part.row0;
            const q_off = r0 * q_width * 2;
            const kv_off = r0 * kv_width * 2;
            const rel_off = r0 * layer.heads.q * c.d_rel * 2;
            const head_off = r0 * layer.heads.q * 2;
            try convKv(m, k, s, lw, part, visit.cache_slot, dynamic, kv_width, conv_width, layer.heads.kv);
            const kind: usize = @intFromBool(dynamic);
            const r: attention.Rows = .{
                .rows = part.rows,
                .heads = layer.heads.q,
                .kv_heads = layer.heads.kv,
                .pos = m.s.pos + r0 * 4,
                .seg_of = m.s.seg_of,
                .segs = m.s.segs + (i + if (dynamic and m.pages != null) @as(usize, engine.max_slots) else 0) * @sizeOf(attention.Seg),
                .tiles = m.s.tiles + tileOffset(shape.count, i, kind, m.promptRows()) * @sizeOf(attention.Tile),
                .n_tiles = part.tiles[kind],
                .last_pos = @intCast(m.context - 1),
                .sliding_prompt = lw.attn.exl3 != null and shape.count == 1 and !part.record and
                    part.rows >= attention.sliding_prompt_min_rows,
                .decode = shape.decode and m.w.c.exl3,
                .active_global_subs = if (shape.decode and dynamic) shape.global_subs else 0,
                .prompt_last_pos = shape.prompt_last_pos,
                .relative = if (shape.prompt_last_pos != null and lw.attn.exl3 != null)
                    .{ .state = m.s.rel_prepared, .projection = lw.attn.rel_proj }
                else
                    null,
            };
            const cache = m.cacheOf(visit.cache_slot);
            try attention.prep(&k.attn, s, r, geometry, prep, .{ m.s.q_raw + q_off, m.s.k_conv + kv_off, m.s.v_conv + kv_off, m.s.rel_raw + rel_off }, .{ lw.attn.q_scale, lw.attn.rel_scale }, m.s.q_prepared, m.s.rel_prepared, cache);
            if (r.relative == null)
                try attention.relTable(&k.attn, s, r, m.s.rel_prepared, lw.attn.rel_proj, m.s.rel_table);
            try attention.attend(&k.attn, s, r, geometry, stride, part_capacity, m.s.q_prepared, cache, m.s.rel_table, m.s.part_o, m.s.part_ml, m.s.sink + head_off, m.s.gate + q_off, m.s.attn_heads + q_off);
        }
        if (prof_on) try prof.?.visits[visit_i][3].record(s);
        if (lw.attn.exl3) |a|
            try k.project(s, a.o, m.s.attn_heads, rows, m.s.attn_out, shape.decode)
        else
            try ops.rowdot(&k.glue, s, m.s.attn_heads, lw.attn.wo, m.s.attn_out, rows, h, q_width, true, false);

        if (layer.boundary) {
            try m.copy(s, m.s.blocks[n_blocks], partial, rows * h * 2);
            n_blocks += 1;
        }
        try convResidual(m, k, s, parts, visit.cache_slot, 2, batched, .{
            .x = m.s.attn_out,
            .state = 0,
            .w = lw.attn_conv,
            .base = if (layer.boundary) 0 else partial,
            .resid = m.s.t,
            .x_bf16 = 1,
            .c = @intCast(h),
            .rows = 0,
            .mode = 1,
        });
        if (prof_on) try prof.?.visits[visit_i][4].record(s);

        const mlp_query = m.w.mlp_queries[visit.layer];
        const mlp_blocks = m.s.blocks[0..n_blocks];
        if (messages) {
            if (loop_tc) {
                try loop_math.arInv(&k.loop, s, m.arBlocks(mlp_blocks, m.s.t, mlp_query, m.s.raw, 1, false, rows), m.s.gate_inputs);
                const ctl = lw.controllers[3];
                var tc: loop_math.GateTcArgs = .{
                    .bank0 = m.s.bank0,
                    .bank1 = m.s.bank1,
                    .msg_coef = m.s.messages,
                    .rows = @intCast(rows),
                    .h_dim = @intCast(h),
                    .eps = c.eps,
                };
                tc.h[0] = m.s.raw;
                tc.inv_h[0] = m.s.gate_inputs;
                tc.down_w[0] = ctl.down;
                tc.forget[0] = ctl.forget;
                tc.gain[0] = ctl.gain;
                tc.norm[0] = lw.mlp_norm;
                tc.out[0] = m.s.normalized;
                tc.slot[0] = 3;
                try loop_math.gateTcRoles(&k.loop, s, tc, 1);
            } else {
                try loop_math.ar(&k.loop, s, m.arBlocks(mlp_blocks, m.s.t, mlp_query, m.s.raw, 1, false, rows));
                try gateNorm(m, k, s, lw.controllers[3], m.s.raw, m.s.messages + 3 * raw_stride, lw.mlp_norm, m.s.normalized, rows);
            }
        } else {
            try ops.mix(&k.glue, s, m.mixArgs(mlp_blocks, m.s.t, mlp_query, .{ lw.mlp_norm, lw.mlp_norm, lw.mlp_norm }, m.s.normalized, 1, false, rows));
        }
        if (prof_on) try prof.?.visits[visit_i][5].record(s);
        try ops.rowdotDecode(&k.glue, s, m.s.normalized, lw.router, m.s.route_scores, rows, c.experts, h, true, shape.decode);
        try ops.topkWithWarp(&k.glue, s, m.s.route_scores, lw.router_bias, m.s.route_pick, m.s.route_weights, rows, c.experts, c.topk, c.route_scale, shape.decode and m.w.c.exl3 and k.glue.warp_router);
        if (shape.decode and m.w.c.exl3 and rows <= 8 and c.topk == 8 and (k.glue.moe_topk > 0 or k.glue.moe_batch_prune)) {
            try ops.prunePicks(&k.glue, s, m.s.route_pick, m.s.route_weights, rows, c.experts, c.topk);
        }
        if (prof_on) try prof.?.visits[visit_i][6].record(s);
        switch (lw.experts) {
            .modelopt => |e| try modelopt.run(&k.moe.modelopt, s, e, .{ .gate = c.gate_cap, .up = c.up_cap }, m.s.normalized, h, m.s.route_pick, m.s.route_weights, rows, c.topk, m.s.moe_out, m.s.moe_scratch),
            .exl3 => |e| if (prof_on)
                try exl3_experts.runDecodeProf(&k.moe.exl3, s, e.layer, .{ .gate = c.gate_cap, .up = c.up_cap }, e.bits, m.s.normalized, h, .bf16, m.s.route_pick, m.s.route_weights, rows, m.s.moe_out, m.s.exl3_scratch.?, shape.decode, &prof.?.moe[visit_i])
            else
                try exl3_experts.runDecode(&k.moe.exl3, s, e.layer, .{ .gate = c.gate_cap, .up = c.up_cap }, e.bits, m.s.normalized, h, .bf16, m.s.route_pick, m.s.route_weights, rows, m.s.moe_out, m.s.exl3_scratch.?, shape.decode),
        }
        if (prof_on) try prof.?.visits[visit_i][7].record(s);
        try convResidual(m, k, s, parts, visit.cache_slot, 3, batched, .{
            .x = m.s.moe_out,
            .state = 0,
            .w = lw.mlp_conv,
            .resid = m.s.t,
            .out = next,
            .x_bf16 = @intFromBool(!m.w.c.exl3),
            .round_in = @intFromBool(m.w.c.exl3),
            .c = @intCast(h),
            .rows = 0,
            .mode = 2,
        });
        if (prof_on) try prof.?.visits[visit_i][8].record(s);
        std.mem.swap(u64, &partial, &next);

        if (visit.layer + 1 == lp.core_start) try m.copy(s, m.s.prelude, partial, rows * h * 2);
        if (reference and visit.layer + 1 == c.layers and shape.heads > 0 and !shape.skip_ref_head) {
            try ops.mix(&k.glue, s, m.mixArgs(m.s.blocks[0..n_blocks], partial, m.w.output_query, .{ m.w.norm, m.w.norm, m.w.norm }, m.s.hidden, 1, true, shape.rows));
            try m.copy(s, m.loopcd.pair_hidden + @as(u64, shape.heads) * h * 2, m.s.hidden + shape.head0 * h * 2, shape.heads * h * 2);
        }
        if (visit.pass > 0 and visit.pass < lp.passes and visit.layer + 1 == lp.core_end) {
            try m.copy(s, m.s.bank0, m.s.blocks[n_blocks - 1], rows * h * 2);
            try m.copy(s, m.s.bank1, partial, rows * h * 2);
        }
        if (prof_on) try prof.?.visits[visit_i][9].record(s);
    }

    const heads = shape.heads;
    if (heads == 0 and taps == null) {
        if (prof_on) try prof.?.ev_end.record(s);
        return;
    }
    const tail = if (trimmed) m.trim_tail else 0;
    var mix = m.mixArgs(m.s.blocks[0..n_blocks], partial + tail * h * 2, m.w.output_query, .{ m.w.norm, m.w.norm, m.w.norm }, m.s.hidden + tail * h * 2, 1, true, rows - tail);
    for (mix.blocks[0..n_blocks]) |*b| b.* += tail * h * 2;
    try ops.mix(&k.glue, s, mix);
    if (taps) |t| try @import("dspark_ops.zig").tap(t.function, s, m.s.hidden + tail * h * 2, t.buffer + tail * @import("dspark_cuda.zig").tap_stride, rows - tail, h, 3);
    if (heads == 0) {
        if (prof_on) try prof.?.ev_end.record(s);
        return;
    }
    const hidden = m.s.hidden + shape.head0 * h * 2;
    if (m.loopcd.weight != 0 and !shape.skip_ref_head) {
        try m.copy(s, m.loopcd.pair_hidden, hidden, heads * h * 2);
        const ref_logits = m.s.logits + @as(u64, heads) * c.unpadded_vocab * 4;
        const n_head_rows = 2 * heads;
        const capped = if (m.w.unembed_x) |w_x| blk: {
            try loop_bf16x.headChunked(&k.glue.headx, s, w_x, m.loopcd.pair_hidden, h, n_head_rows, m.s.logits, c.logit_cap, .capped, 0);
            break :blk true;
        } else try ops.unembedCap(&k.glue, s, m.loopcd.pair_hidden, m.w.unembed, m.s.logits, n_head_rows, c.unpadded_vocab, h, shape.decode, c.logit_cap);
        if (!capped) {
            try loop_math.roundBf16(&k.loop, s, m.s.logits, m.s.logits, n_head_rows * c.unpadded_vocab);
            try ops.softcap(&k.glue, s, m.s.logits, n_head_rows * c.unpadded_vocab, c.logit_cap);
        }
        try m.loopcd.applyRef(k, s, m.s.logits, ref_logits, heads, c.unpadded_vocab);
        if (prof_on) try prof.?.ev_end.record(s);
        return;
    }
    if (shape.lazy_k != 0) {
        try m.lazy_head.?.forwardWithX(s, hidden, m.w.unembed, m.w.unembed_x, heads, m.s.logits, shape.lazy_k);
        if (prof_on) try prof.?.ev_end.record(s);
        return;
    }
    const fp8 = if (m.fp8_head) if (m.lazy_head) |*head| head.row_map == 0 and head.weight.n == c.unpadded_vocab and head.weight.k == h else false else false;
    var capped = false;
    if (fp8) {
        // Opt-in and lossy: half the head's bytes. The codes keep the vocabulary order (no hot-vocabulary map).
        const head = &m.lazy_head.?;
        try head.lane.matmulOut(s, hidden, h, heads, head.weight, m.s.logits, .f32, 0);
    } else if (m.w.unembed_x) |w_x| {
        try loop_bf16x.headChunked(&k.glue.headx, s, w_x, hidden, h, heads, m.s.logits, c.logit_cap, .capped, 0);
        capped = true;
    } else capped = try ops.unembedCap(&k.glue, s, hidden, m.w.unembed, m.s.logits, heads, c.unpadded_vocab, h, shape.decode, c.logit_cap);
    if (!capped) {
        try loop_math.roundBf16(&k.loop, s, m.s.logits, m.s.logits, heads * c.unpadded_vocab);
        try ops.softcap(&k.glue, s, m.s.logits, heads * c.unpadded_vocab, c.logit_cap);
    }
    if (prof_on) try prof.?.ev_end.record(s);
}

// Adapted from MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold @ 7defca9, 0020, MiaAI Lab, Apache-2.0.
fn trimLast(m: *Model, k: *Kernels, s: cuda.Stream, shape: Shape, visit: @import("plan.zig").Visit, layer: *const @import("plan.zig").Layer, lw: *const @import("loop_weights.zig").Layer, partial: u64, next: u64, n_blocks: usize, uq: u64, uk: u64, uv: u64) !void {
    const c = m.w.c.text;
    const h: usize = c.hidden;
    const rows = shape.rows;
    const tail = m.trim_tail;
    const tn = rows - tail;
    const part = shape.parts[0];
    const kv_width: usize = @as(usize, layer.heads.kv) * layer.heads.dim;
    const conv_width = @as(usize, layer.heads.kv) * config.conv_taps;
    const a = lw.attn.exl3.?;
    m.slot = part.slot;
    try k.project(s, a.k, uk, rows, m.s.k_raw, false);
    try k.project(s, a.v, uv, rows, m.s.v_raw, false);
    for (0..2) |kind| {
        const dyn = if (kind == 0) m.s.k_dynamic else m.s.v_dynamic;
        try ops.rowdot(&k.glue, s, if (kind == 0) uk else uv, if (kind == 0) lw.attn.k_dynamic else lw.attn.v_dynamic, dyn, rows, conv_width, h, false, false);
        try loop_math.roundBf16(&k.loop, s, dyn, dyn, rows * conv_width);
        try ops.conv(&k.glue, s, .{
            .x = if (kind == 0) m.s.k_raw else m.s.v_raw,
            .state = m.convOf(visit.cache_slot, kind),
            .w = if (kind == 0) lw.attn.k_conv else lw.attn.v_conv,
            .dyn = dyn,
            .out = if (kind == 0) m.s.k_conv else m.s.v_conv,
            .x_bf16 = 1,
            .heads = @intCast(layer.heads.kv),
            .c = @intCast(kv_width),
            .rows = part.rows,
            .mode = 0,
        }, 1);
    }
    const geometry = m.layerGeometry(visit.layer);
    const stride = attention.slotsFor(geometry, m.context);
    const cfg: attention.Prep = .{ .qk_clip = c.qk_clip, .rel_clip = c.rel_clip, .floor = @floatFromInt(c.log_floor), .alpha = c.log_alpha, .eps = c.eps };
    const cache = m.cacheOf(visit.cache_slot);
    const seg = m.s.segs + if (m.pages != null) @as(usize, engine.max_slots * @sizeOf(attention.Seg)) else 0;
    const all: attention.Rows = .{ .rows = part.rows, .heads = layer.heads.q, .kv_heads = layer.heads.kv, .pos = m.s.pos, .seg_of = m.s.seg_of, .segs = seg, .tiles = m.s.tiles, .n_tiles = part.tiles[1], .last_pos = @intCast(m.context - 1) };
    try attention.prepKvOnly(&k.attn, s, all, geometry, cfg, .{ m.s.k_conv, m.s.v_conv }, cache);
    const xq = uq + tail * h * 2;
    try k.project(s, a.q, xq, tn, m.s.q_raw, false);
    try k.project(s, a.gate, xq, tn, m.s.gate, false);
    try ops.rowdot(&k.glue, s, xq, lw.attn.wr, m.s.rel_raw, tn, layer.heads.q * c.d_rel, h, true, false);
    try ops.rowdot(&k.glue, s, xq, lw.attn.sink, m.s.sink, tn, layer.heads.q, h, true, false);
    const empty: [prompt_rows]u32 = @splat(0);
    const tail_shape = try prepare(m, s, &.{.{ .slot = part.slot, .position = m.trim_pos + tail, .tokens = empty[0..tn] }}, 0, 0, false);
    const tr: attention.Rows = .{ .rows = @intCast(tn), .heads = layer.heads.q, .kv_heads = layer.heads.kv, .pos = m.s.pos, .seg_of = m.s.seg_of, .segs = seg, .tiles = m.s.tiles + tileOffset(1, 0, 1, m.promptRows()) * @sizeOf(attention.Tile), .n_tiles = tail_shape.parts[0].tiles[1], .last_pos = @intCast(m.context - 1) };
    try attention.prepQOnly(&k.attn, s, tr, geometry, cfg, .{ m.s.q_raw, m.s.rel_raw }, .{ lw.attn.q_scale, lw.attn.rel_scale }, m.s.q_prepared, m.s.rel_prepared, cache);
    try attention.relTable(&k.attn, s, tr, m.s.rel_prepared, lw.attn.rel_proj, m.s.rel_table);
    try attention.attend(&k.attn, s, tr, geometry, stride, m.promptRows() * layer.heads.q * stride, m.s.q_prepared, cache, m.s.rel_table, m.s.part_o, m.s.part_ml, m.s.sink, m.s.gate, m.s.attn_heads);
    try k.project(s, a.o, m.s.attn_heads, tn, m.s.attn_out, false);
    try ops.conv(&k.glue, s, .{ .x = m.s.attn_out, .state = m.convOf(visit.cache_slot, 2), .w = lw.attn_conv, .base = partial + tail * h * 2, .resid = m.s.t, .x_bf16 = 1, .c = @intCast(h), .rows = @intCast(tn), .mode = 1 }, 1);
    var mix = m.mixArgs(m.s.blocks[0..n_blocks], m.s.t, m.w.mlp_queries[visit.layer], .{ lw.mlp_norm, lw.mlp_norm, lw.mlp_norm }, m.s.normalized, 1, false, tn);
    for (mix.blocks[0..n_blocks]) |*b| b.* += tail * h * 2;
    try ops.mix(&k.glue, s, mix);
    try ops.rowdot(&k.glue, s, m.s.normalized, lw.router, m.s.route_scores, tn, c.experts, h, false, true);
    try ops.topkWithWarp(&k.glue, s, m.s.route_scores, lw.router_bias, m.s.route_pick, m.s.route_weights, tn, c.experts, c.topk, c.route_scale, false);
    const experts = lw.experts.exl3;
    try exl3_experts.run(&k.moe.exl3, s, experts.layer, .{ .gate = c.gate_cap, .up = c.up_cap }, experts.bits, m.s.normalized, h, .bf16, m.s.route_pick, m.s.route_weights, tn, m.s.moe_out, m.s.exl3_scratch.?, false);
    try ops.conv(&k.glue, s, .{ .x = m.s.moe_out, .state = m.convOf(visit.cache_slot, 3), .w = lw.mlp_conv, .resid = m.s.t, .out = next + tail * h * 2, .x_bf16 = 0, .round_in = 1, .c = @intCast(h), .rows = @intCast(tn), .mode = 2 }, 1);
}

fn convKv(m: *Model, k: *Kernels, s: cuda.Stream, lw: *const @import("loop_weights.zig").Layer, part: Part, visit: u32, dynamic: bool, width: usize, taps: usize, heads: u32) !void {
    const r0: usize = part.row0;
    const offset = r0 * width * 2;
    for (0..2) |kind| try ops.conv(&k.glue, s, .{
        .x = (if (kind == 0) m.s.k_raw else m.s.v_raw) + offset,
        .state = m.convOf(visit, kind),
        .w = if (kind == 0) lw.attn.k_conv else lw.attn.v_conv,
        .dyn = if (dynamic) (if (kind == 0) m.s.k_dynamic else m.s.v_dynamic) + r0 * taps * 4 else 0,
        .out = (if (kind == 0) m.s.k_conv else m.s.v_conv) + offset,
        .hist = if (part.record) m.histOf(visit, kind) else 0,
        .x_bf16 = 1,
        .heads = @intCast(heads),
        .c = @intCast(width),
        .rows = part.rows,
        .mode = 0,
    }, 1);
}

fn convResidual(m: *Model, k: *Kernels, s: cuda.Stream, parts: []const Part, visit: u32, site: usize, batched: bool, args: ops.ConvArgs) !void {
    if (batched) {
        var desc: ops.ConvParts = std.mem.zeroes(ops.ConvParts);
        for (parts, desc.part[0..parts.len]) |part, *d| {
            m.slot = part.slot;
            d.* = .{
                .state = m.convOf(visit, site),
                .hist = if (part.record) m.histOf(visit, site) else 0,
                .row0 = part.row0,
                .rows = part.rows,
            };
        }
        return ops.convDecode(&k.glue, s, args, desc, parts.len);
    }
    for (parts) |part| {
        m.slot = part.slot;
        const offset = @as(usize, part.row0) * @as(usize, @intCast(args.c));
        var a = args;
        a.x += offset * (if (a.x_bf16 != 0) @as(usize, 2) else 4);
        a.state = m.convOf(visit, site);
        a.hist = if (part.record) m.histOf(visit, site) else 0;
        a.rows = part.rows;
        if (a.base != 0) a.base += offset * 2;
        a.resid += offset * 4;
        if (a.out != 0) a.out += offset * 2;
        try ops.conv(&k.glue, s, a, 1);
    }
}

fn gateNorm(m: *Model, k: *Kernels, s: cuda.Stream, ctl: @import("loop_weights.zig").Controller, state: u64, message: u64, norm: u64, out: u64, rows: usize) !void {
    const c = m.w.c.text;
    // Decode-width rows: the split up/norm launches with the idle logits buffer as scratch (rows x 2304 FP32).
    const use_split = k.loop.gate_split or rows > 16;
    if (rows <= 128 and c.hidden == 2304) return loop_math.gateNorm(&k.loop, s, state, message, ctl.down, ctl.forget, ctl.gain, m.s.zeta, norm, out, rows, c.eps, if (use_split) m.s.logits else 0);
    try loop_math.gate(&k.loop, s, state, message, ctl.down, ctl.forget, ctl.gain, m.s.zeta, m.s.gate_inputs, state, rows, c.hidden, c.eps);
    try ops.mix(&k.glue, s, m.mixArgs(&.{}, state, 0, .{ norm, norm, norm }, out, 1, false, rows));
}

test "shared windows retain slot, row offset, rewind and tile shape" {
    var inputs = [_]Chain{
        .{ .slot = 3, .position = 3030, .tokens = &.{11} },
        .{ .slot = 1, .position = 22, .tokens = &.{ 41, 42, 43 }, .record = true },
    };
    const shape = try shapeFor(&inputs, 0, 4, true, 4096, 4, prompt_rows, .{ 3, 3 });
    try std.testing.expectEqual(@as(usize, 4), shape.rows);
    try std.testing.expectEqual(Part{ .slot = 3, .rows = 1, .tiles = .{ 1, 1 } }, shape.parts[0]);
    try std.testing.expectEqual(Part{ .slot = 1, .row0 = 1, .rows = 3, .tiles = .{ 1, 1 }, .record = true }, shape.parts[1]);
    inputs[0].position += 63;
    inputs[1].tokens = &.{ 8, 9, 10 };
    try std.testing.expectEqual(shape, try shapeFor(&inputs, 0, 4, true, 4096, 4, prompt_rows, .{ 3, 3 }));
    inputs[1].slot = 3;
    try std.testing.expectError(error.BadLoopRows, shapeFor(&inputs, 0, 4, true, 4096, 4, prompt_rows, .{ 3, 3 }));
}

test "an 8192-row EXL3 pass fits the prepared attention tiles" {
    const ids: [prompt_rows]u32 = @splat(0);
    const chain: Chain = .{ .slot = 0, .position = 4096, .tokens = &ids };
    const shape = try shapeFor(&.{chain}, ids.len - 1, 1, true, 12288, 1, prompt_rows, .{ 3, 3 });
    try std.testing.expectEqual(@as(u16, 384), shape.parts[0].tiles[0]);
    try std.testing.expectEqual(@as(usize, 8192), shape.rows);
}
