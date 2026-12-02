//! Inkling 2 Mini loop math (inkling2/loop_math.cu): raw AR, two-bank messages, rank-64 gates and split QKV inputs.
const std = @import("std");
const cuda = @import("cuda");

pub const rank = 64;
pub const max_blocks = 8;
pub const max_queries = 3;

/// loop_math.cu's ArArgs, field for field. `out[q][row][c]` is FP32 AR output before any controller or RMSNorm.
pub const ArArgs = extern struct {
    blocks: [max_blocks]u64 = @splat(0), // BF16 [rows][c], each a completed block state
    partial: u64, // BF16 when partial_bf16 != 0, otherwise FP32; always the final AR source
    query: u64, // FP32 [nq][c]
    out: u64, // FP32 [nq][rows][c]
    n_blocks: i32,
    partial_bf16: i32,
    nq: i32,
    rows: i32,
    c: i32,
    eps: f32,
};

/// loop_math.cu's GateTcArgs, field for field. Fused BF16 m16n8k16 prompt loop gates reading coef/inv_h.
pub const GateTcArgs = extern struct {
    bank0: u64 = 0,
    bank1: u64 = 0,
    msg_coef: u64 = 0,
    h: [3]u64 = @splat(0),
    inv_h: [3]u64 = @splat(0),
    down_w: [3]u64 = @splat(0),
    forget: [3]u64 = @splat(0),
    gain: [3]u64 = @splat(0),
    norm: [3]u64 = @splat(0),
    out: [3]u64 = @splat(0),
    slot: [3]i32 = @splat(0),
    rows: i32 = 0,
    h_dim: i32 = 0,
    eps: f32 = 0,
};

pub const Kernels = struct {
    mod: cuda.Module,
    ar_fn: cuda.Function,
    ar_inv: ?cuda.Function = null,
    ar_broadcast: ?cuda.Function = null,
    messages_fn: cuda.Function,
    messages_coef: ?cuda.Function = null,
    message_roles: ?cuda.Function = null,
    gate_tc: ?cuda.Function = null,
    gate_down_fn: cuda.Function,
    gate_prepare_fn: cuda.Function,
    gate_prepared_fn: cuda.Function,
    gate_up_fn: cuda.Function,
    gate_up_norm: cuda.Function,
    gate_up_values: cuda.Function,
    gate_norm_values: cuda.Function,
    decode_gates: ?[4]cuda.Function = null,
    gate_norms: ?cuda.Function = null,
    gate_down_tiled: ?cuda.Function = null,
    gate_up_values_tiled: ?cuda.Function = null,
    decode_gate_norms: ?cuda.Function = null,
    decode_gate_down_tiled: ?cuda.Function = null,
    decode_gate_up_values_tiled: ?cuda.Function = null,
    gate_down_tiles: ?cuda.Function = null,
    gate_down_fused: ?cuda.Function = null,
    gate_up_tiles: ?cuda.Function = null,
    project_qkv_fn: cuda.Function,
    round_bf16_fn: cuda.Function,
    logit_params_fn: cuda.Function,
    logit_apply_fn: cuda.Function,
    gate_split: bool = true,

    fn deviceSms(d: *const cuda.Driver) usize {
        var dev: cuda.abi.Device = 0;
        var sms: c_int = 0;
        if (d.api.cuCtxGetDevice(&dev) != cuda.abi.success) return 0;
        if (d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, dev) != cuda.abi.success or sms <= 0) return 0;
        return @intCast(sms);
    }

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.inkling2_loop_math);
        errdefer mod.unload();
        const sm = try d.currentCapability();
        const sms = deviceSms(d);
        const auto_split = !(sm == 120 and sms >= 120);
        const gate_split = try @import("sys").environment.read(bool, "TF_INKLING2_GATE_SPLIT", auto_split);
        const tiled = sm >= 120;
        const loop_tc = sm >= 80 and try @import("sys").environment.read(bool, "TF_INKLING2_LOOP_TC", true);
        const loop_tc_r1 = loop_tc and try @import("sys").environment.read(bool, "TF_INKLING2_LOOP_TC_R1", true);
        const fused = tiled and try @import("sys").environment.read(bool, "TF_INKLING2_GATE_DOWN_FUSED", false);
        return .{
            .mod = mod,
            .ar_fn = try mod.function("tf_ink2_loop_ar"),
            .ar_inv = if (loop_tc) try mod.function("tf_ink2_loop_ar_inv") else null,
            .ar_broadcast = if (tiled) try mod.function("tf_ink2_loop_ar_broadcast") else null,
            .messages_fn = try mod.function("tf_ink2_loop_messages"),
            .messages_coef = if (loop_tc) try mod.function("tf_ink2_loop_messages_coef") else null,
            .message_roles = if (tiled) try mod.function("tf_ink2_loop_messages_roles") else null,
            .gate_tc = if (loop_tc) try mod.function(if (loop_tc_r1) "tf_ink2_loop_gate_tc_r1" else "tf_ink2_loop_gate_tc") else null,
            .gate_down_fn = try mod.function("tf_ink2_loop_gate_down"),
            .gate_prepare_fn = try mod.function("tf_ink2_loop_gate_prepare"),
            .gate_prepared_fn = try mod.function("tf_ink2_loop_gate_down_prepared"),
            .gate_up_fn = try mod.function("tf_ink2_loop_gate_up"),
            .gate_up_norm = try mod.function("tf_ink2_loop_gate_up_norm"),
            .gate_up_values = try mod.function("tf_ink2_loop_gate_up_values"),
            .gate_norm_values = try mod.function("tf_ink2_loop_gate_norm_values"),
            .decode_gates = if (try @import("sys").environment.read(bool, "TF_INKLING2_DECODE_GATES", sm >= 120))
                .{ try mod.function("tf_ink2_decode_gate_down"), try mod.function("tf_ink2_decode_gate_up_norm"), try mod.function("tf_ink2_decode_gate_up_values"), try mod.function("tf_ink2_decode_gate_norm_values") }
            else
                null,
            .gate_down_tiles = if (tiled) try mod.function("tf_ink2_loop_gate_down_tiles") else null,
            .gate_down_fused = if (fused) try mod.function("tf_ink2_loop_gate_down_fused") else null,
            .gate_norms = if (tiled) try mod.function("tf_ink2_loop_gate_norms") else null,
            .gate_down_tiled = if (tiled) try mod.function("tf_ink2_loop_gate_down_tiled") else null,
            .gate_up_values_tiled = if (tiled) try mod.function("tf_ink2_loop_gate_up_values_tiled") else null,
            .decode_gate_norms = if (tiled) try mod.function("tf_ink2_decode_gate_norms") else null,
            .decode_gate_down_tiled = if (tiled) try mod.function("tf_ink2_decode_gate_down_tiled") else null,
            .decode_gate_up_values_tiled = if (tiled) try mod.function("tf_ink2_decode_gate_up_values_tiled") else null,
            .gate_up_tiles = if (tiled) try mod.function("tf_ink2_loop_gate_up_tiles") else null,
            .project_qkv_fn = try mod.function("tf_ink2_loop_project_qkv"),
            .round_bf16_fn = try mod.function("tf_ink2_loop_round_bf16"),
            .logit_params_fn = try mod.function("tf_ink2_loop_logit_params"),
            .logit_apply_fn = try mod.function("tf_ink2_loop_logit_apply"),
            .gate_split = gate_split,
        };
    }

    pub fn unload(k: *Kernels) void {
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

fn arShared(a: ArArgs) u32 {
    if (a.c > 2304 or @rem(a.c, 8) != 0 or a.n_blocks < 0 or a.n_blocks > max_blocks) return 0;
    const pe: usize = if (a.partial_bf16 != 0) 2 else 4;
    return @intCast((@as(usize, @intCast(a.n_blocks)) * 2 + pe) * @as(usize, @intCast(a.c)));
}

fn goShared(f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, threads: u32, shared: u32, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads }, .shared = shared }, s, a);
}

/// Unnormalized block attention residual. No scratch; nq <= 3 and at most 8 completed blocks plus `partial`.
pub fn ar(k: *const Kernels, s: cuda.Stream, a: ArArgs) !void {
    if (a.n_blocks < 0 or a.n_blocks > max_blocks or a.nq <= 0 or a.nq > max_queries or a.rows <= 0 or a.c <= 0)
        return error.Inkling2LoopArShape;
    var args: cuda.Args = .{};
    args.add(a);
    try goShared(k.ar_fn, s, .{ .x = @intCast(a.rows) }, 512, arShared(a), &args);
}

/// AR plus each query's unit-norm inverse `inv_h` (FP32 [nq][rows]) for LOOP_TC gates.
pub fn arInv(k: *const Kernels, s: cuda.Stream, a: ArArgs, inv_h: u64) !void {
    if (a.n_blocks < 0 or a.n_blocks > max_blocks or a.nq <= 0 or a.nq > max_queries or a.rows <= 0 or a.c <= 0)
        return error.Inkling2LoopArShape;
    var args: cuda.Args = .{};
    args.add(a);
    args.add(inv_h);
    try goShared(k.ar_inv.?, s, .{ .x = @intCast(a.rows) }, 512, arShared(a), &args);
}

/// Three sliding-attention roles start with the same raw AR row.
pub fn arRoles(k: *const Kernels, s: cuda.Stream, a: ArArgs) !void {
    if (a.n_blocks < 0 or a.n_blocks > max_blocks or a.nq != 1 or a.rows <= 0 or a.c <= 0)
        return error.Inkling2LoopArShape;
    if (a.rows >= 1) if (k.ar_broadcast) |f| {
        var args: cuda.Args = .{};
        args.add(a);
        return goShared(f, s, .{ .x = @intCast(a.rows) }, 512, arShared(a), &args);
    };
    var role = a;
    const stride = @as(u64, @intCast(a.rows)) * @as(u64, @intCast(a.c)) * @sizeOf(f32);
    for (0..3) |_| {
        try ar(k, s, role);
        role.out += stride;
    }
}

/// Messages: BF16 banks, even/odd qm/kv FP32 queries/output; row-local q/k/v/mlp, no scratch/position/mask/cache.
pub fn messages(
    k: *const Kernels,
    s: cuda.Stream,
    bank0_bf16: u64,
    bank1_bf16: u64,
    queries_qm_f32: u64,
    queries_kv_f32: u64,
    out_f32: u64,
    rows: usize,
    core_layers: usize,
    c: usize,
    eps: f32,
) !void {
    if (rows == 0 or core_layers == 0 or c == 0) return error.Inkling2LoopMessageShape;
    var a: cuda.Args = .{};
    for ([_]u64{ bank0_bf16, bank1_bf16, queries_qm_f32, queries_kv_f32, out_f32 }) |v| a.add(v);
    if (rows >= 48 and core_layers == 1 and c == 2304) if (k.message_roles) |f| {
        a.add(int(rows));
        a.add(eps);
        return go(f, s, .{ .x = @intCast(rows) }, 256, &a);
    };
    for ([_]i32{ int(rows), int(core_layers), int(c) }) |v| a.add(v);
    a.add(eps);
    try go(k.messages_fn, s, .{ .x = @intCast(rows), .y = 4 }, 256, &a);
}

/// LOOP_TC message step: computes float4{c0, c1, inv_m, 0} per (role, row) without writing FP32 message planes.
pub fn messagesCoef(
    k: *const Kernels,
    s: cuda.Stream,
    bank0_bf16: u64,
    bank1_bf16: u64,
    queries_qm_f32: u64,
    queries_kv_f32: u64,
    coef_out: u64,
    rows: usize,
    c: usize,
    eps: f32,
) !void {
    if (rows == 0 or c == 0) return error.Inkling2LoopMessageShape;
    var a: cuda.Args = .{};
    for ([_]u64{ bank0_bf16, bank1_bf16, queries_qm_f32, queries_kv_f32, coef_out }) |v| a.add(v);
    a.add(int(rows));
    a.add(int(c));
    a.add(eps);
    try go(k.messages_coef.?, s, .{ .x = @intCast(rows) }, 256, &a);
}

/// Fused prompt loop gates (down + forget/gain + RMSNorm) via BF16 m16n8k16 tensor cores, rebuilding messages from bank0/bank1.
pub fn gateTcRoles(k: *const Kernels, s: cuda.Stream, a: GateTcArgs, n_roles: usize) !void {
    if (n_roles == 0 or n_roles > 3 or a.rows <= 0 or a.h_dim <= 0 or @mod(a.h_dim, 64) != 0)
        return error.Inkling2LoopGateShape;
    var args: cuda.Args = .{};
    args.add(a);
    const row_tiles: u32 = @intCast((@as(usize, @intCast(a.rows)) + 15) / 16);
    try go(k.gate_tc.?, s, .{ .x = @intCast(n_roles), .y = row_tiles }, 256, &args);
}

/// Controller: BF16 D/F/G, FP32 F/G dots/tanh/four-step output; zeta [rows][64] BF16 scratch; out may alias state.
pub fn gate(
    k: *const Kernels,
    s: cuda.Stream,
    state_f32: u64,
    message_f32: u64,
    down_bf16: u64,
    forget_bf16: u64,
    gain_bf16: u64,
    zeta_bf16: u64,
    prepared_bf16: u64,
    out_f32: u64,
    rows: usize,
    c: usize,
    eps: f32,
) !void {
    // Shared decode rounds contain at most 128 rows.
    if (prepared_bf16 != 0 and rows > 128) {
        try gateDownPrepared(k, s, state_f32, message_f32, prepared_bf16, down_bf16, zeta_bf16, rows, c, eps);
    } else {
        try gateDown(k, s, state_f32, message_f32, down_bf16, zeta_bf16, rows, rank / 2, c, eps);
    }
    try gateUp(k, s, state_f32, message_f32, zeta_bf16, forget_bf16, gain_bf16, out_f32, rows, c);
}

/// Decode controller followed by the single-source Mini RMSNorm.
/// `values`: FP32 scratch of rows x 2304 for the split up/norm (0: the one-CTA-a-row kernel). Equal bits either way.
pub fn gateNorm(k: *const Kernels, s: cuda.Stream, state: u64, message: u64, down: u64, forget: u64, gain: u64, zeta: u64, norm: u64, out: u64, rows: usize, eps: f32, values: u64) !void {
    var a: cuda.Args = .{};
    if (values != 0 and rows >= 2 and k.gate_norms != null) {
        for ([_]u64{ state, message, values }) |v| a.add(v);
        a.add(eps);
        try go(k.gate_norms.?, s, .{ .x = @intCast(rows) }, 256, &a);
        a = .{};
        for ([_]u64{ state, message, down, values, zeta }) |v| a.add(v);
        a.add(int(rows));
        try go(k.gate_down_tiled.?, s, .{ .x = @intCast((rows + 7) / 8), .y = rank / 2 }, 256, &a);
        a = .{};
        for ([_]u64{ state, message, zeta, forget, gain, values }) |v| a.add(v);
        a.add(int(rows));
        try go(k.gate_up_values_tiled.?, s, .{ .x = @intCast((rows + 15) / 16), .y = 2304 / 64 }, 128, &a);
        a = .{};
        for ([_]u64{ values, norm, out }) |v| a.add(v);
        a.add(eps);
        return go(k.gate_norm_values, s, .{ .x = @intCast(rows) }, 512, &a);
    }
    try gateDown(k, s, state, message, down, zeta, rows, rank / 2, 2304, eps);
    if (values != 0) {
        for ([_]u64{ state, message, zeta, forget, gain, values }) |v| a.add(v);
        try go(k.gate_up_values, s, .{ .x = @intCast(rows), .y = 2304 / 128 }, 128, &a);
        a = .{};
        for ([_]u64{ values, norm, out }) |v| a.add(v);
        a.add(eps);
        return go(k.gate_norm_values, s, .{ .x = @intCast(rows) }, 512, &a);
    }
    for ([_]u64{ state, message, zeta, forget, gain, norm, out }) |v| a.add(v);
    a.add(eps);
    try go(k.gate_up_norm, s, .{ .x = @intCast(rows) }, 512, &a);
}

pub const DecodeGateRole = extern struct {
    state: u64,
    message: u64,
    down: u64,
    forget: u64,
    gain: u64,
    zeta: u64,
    norm: u64,
    out: u64,
};

const DecodeGates = extern struct { roles: [3]DecodeGateRole };

/// All three roles share the down and up/norm launches. Each keeps its original reduction tree.
/// `values`: FP32 scratch of 3 x rows x 2304 for the split up/norm launches (0: the one-CTA-a-row kernel).
pub fn gateNormRoles(k: *const Kernels, f: [4]cuda.Function, s: cuda.Stream, roles: [3]DecodeGateRole, rows: u32, eps: f32, values: u64) !void {
    var a: cuda.Args = .{};
    if (values != 0 and rows >= 2 and k.decode_gate_norms != null) {
        a.add(DecodeGates{ .roles = roles });
        a.add(values);
        a.add(@as(i32, @intCast(rows)));
        a.add(eps);
        try go(k.decode_gate_norms.?, s, .{ .x = rows, .y = roles.len }, 256, &a);
        a = .{};
        a.add(DecodeGates{ .roles = roles });
        a.add(values);
        a.add(@as(i32, @intCast(rows)));
        try go(k.decode_gate_down_tiled.?, s, .{ .x = (rows + 15) / 16, .y = rank / 2, .z = roles.len }, 256, &a);
        a = .{};
        a.add(DecodeGates{ .roles = roles });
        a.add(values);
        a.add(@as(i32, @intCast(rows)));
        try go(k.decode_gate_up_values_tiled.?, s, .{ .x = (rows + 15) / 16, .y = 2304 / 64, .z = roles.len }, 128, &a);
        a = .{};
        a.add(DecodeGates{ .roles = roles });
        a.add(values);
        a.add(eps);
        return go(f[3], s, .{ .x = rows, .y = roles.len }, 512, &a);
    }
    a.add(DecodeGates{ .roles = roles });
    a.add(eps);
    try go(f[0], s, .{ .x = rows, .y = rank / 2, .z = roles.len }, 256, &a);
    if (values == 0) return go(f[1], s, .{ .x = rows, .y = roles.len }, 512, &a);
    a = .{};
    a.add(DecodeGates{ .roles = roles });
    a.add(values);
    try go(f[2], s, .{ .x = rows, .y = 2304 / 128, .z = roles.len }, 128, &a);
    a = .{};
    a.add(DecodeGates{ .roles = roles });
    a.add(values);
    a.add(eps);
    try go(f[3], s, .{ .x = rows, .y = roles.len }, 512, &a);
}

/// The down half alone: `pairs` rank pairs from the first (all 32 in `gate`; fewer only for a contract control).
pub fn gateDown(k: *const Kernels, s: cuda.Stream, state_f32: u64, message_f32: u64, down_bf16: u64, zeta_bf16: u64, rows: usize, pairs: usize, c: usize, eps: f32) !void {
    if (rows == 0 or c == 0 or pairs == 0 or pairs > rank / 2) return error.Inkling2LoopGateShape;
    var a: cuda.Args = .{};
    for ([_]u64{ state_f32, message_f32, down_bf16, zeta_bf16 }) |v| a.add(v);
    a.add(int(c));
    a.add(eps);
    try go(k.gate_down_fn, s, .{ .x = @intCast(rows), .y = @intCast(pairs) }, 256, &a);
}

/// Normalize a prompt row once, then share its rounded inputs across the 32 rank pairs.
pub fn gateDownPrepared(
    k: *const Kernels,
    s: cuda.Stream,
    state: u64,
    message: u64,
    prepared: u64,
    down: u64,
    zeta: u64,
    rows: usize,
    c: usize,
    eps: f32,
) !void {
    if (rows == 0 or c == 0) return error.Inkling2LoopGateShape;
    const grid: u32 = @intCast(rows);
    if (rows > 128 and c == 2304 and (state | message | down) % 16 == 0) if (k.gate_down_fused) |f| {
        var args: cuda.Args = .{};
        for ([_]u64{ state, message, down, zeta }) |v| args.add(v);
        args.add(int(rows));
        args.add(eps);
        return go(f, s, .{ .x = (grid + 63) / 64 }, 128, &args);
    };
    var a: cuda.Args = .{};
    for ([_]u64{ state, message, prepared }) |v| a.add(v);
    a.add(int(c));
    a.add(eps);
    try go(k.gate_prepare_fn, s, .{ .x = grid }, 256, &a);

    var b: cuda.Args = .{};
    for ([_]u64{ prepared, down, zeta }) |v| b.add(v);
    if (rows > 128 and c == 2304 and prepared % 16 == 0 and down % 16 == 0) if (k.gate_down_tiles) |f| {
        b.add(int(rows));
        return go(f, s, .{ .x = (grid + 63) / 64 }, 128, &b);
    };
    b.add(int(c));
    try go(k.gate_prepared_fn, s, .{ .x = grid, .y = rank / 2 }, 256, &b);
}

/// The up half: forget/gain from zeta and the four-step output, 64 columns a block.
pub fn gateUp(k: *const Kernels, s: cuda.Stream, state_f32: u64, message_f32: u64, zeta_bf16: u64, forget_bf16: u64, gain_bf16: u64, out_f32: u64, rows: usize, c: usize) !void {
    if (rows == 0 or c == 0) return error.Inkling2LoopGateShape;
    var a: cuda.Args = .{};
    for ([_]u64{ state_f32, message_f32, zeta_bf16, forget_bf16, gain_bf16, out_f32 }) |v| a.add(v);
    if (rows > 128 and c == 2304 and (zeta_bf16 | forget_bf16 | gain_bf16) % 16 == 0) if (k.gate_up_tiles) |f| {
        a.add(int(rows));
        return go(f, s, .{ .x = @intCast((rows + 63) / 64), .y = 2304 / 64 }, 128, &a);
    };
    a.add(int(c));
    try go(k.gate_up_fn, s, .{ .x = @intCast(rows), .y = @intCast((c + 63) / 64) }, 64, &a);
}

/// Mini QKV: normalized BF16 uq/uk/uv, query-side u_q; per-visit K/V conv/cache, then wo/post-conv; no history.
pub fn projectQkv(
    k: *const Kernels,
    s: cuda.Stream,
    u_q: u64,
    u_k: u64,
    u_v: u64,
    wq: u64,
    wk: u64,
    wv: u64,
    raw_q: u64,
    raw_k: u64,
    raw_v: u64,
    rows: usize,
    c: usize,
    q_width: usize,
    kv_width: usize,
) !void {
    if (rows == 0 or c == 0 or q_width == 0 or kv_width == 0) return error.Inkling2LoopQkvShape;
    var a: cuda.Args = .{};
    for ([_]u64{ u_q, u_k, u_v, wq, wk, wv, raw_q, raw_k, raw_v }) |v| a.add(v);
    for ([_]i32{ int(rows), int(c), int(q_width), int(kv_width) }) |v| a.add(v);
    try go(k.project_qkv_fn, s, .{ .x = @intCast((rows + 15) / 16), .y = @intCast((@max(q_width, kv_width) + 15) / 16), .z = 3 }, 256, &a);
}

/// BF16-round FP32 then widen, preserving section 6.3 unlike rowdot(false); in/out may alias, no scratch, n=0 no-op.
pub fn roundBf16(k: *const Kernels, s: cuda.Stream, in_f32: u64, out_f32: u64, n: usize) !void {
    if (n == 0) return;
    var a: cuda.Args = .{};
    for ([_]u64{ in_f32, out_f32 }) |v| a.add(v);
    a.add(@as(i64, @intCast(n)));
    try go(k.round_bf16_fn, s, .{ .x = @intCast((n + 255) / 256) }, 256, &a);
}

test "loop math argument ABI and message role offsets" {
    try std.testing.expectEqual(@as(usize, 112), @sizeOf(ArArgs));
    try std.testing.expectEqual(@as(usize, 216), @sizeOf(GateTcArgs));
    const c = 2304;
    const j = 7;
    const row = 3;
    const core_layers = 12;
    const base = ((row * core_layers + j) * 4) * c;
    for ([_]usize{ 0, 1, 2, 3 }, 0..) |role, i| {
        const at = base + role * c;
        const queries = @as(usize, 2 * j + @as(usize, @intFromBool(i == 2 or i == 3))) * c;
        try std.testing.expect(at >= base and queries < 24 * c);
    }
}
