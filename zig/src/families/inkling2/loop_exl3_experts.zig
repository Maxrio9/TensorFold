//! Inkling 2's routed experts on core exl3_experts: core's item plan, grouped kernels and softcapped epilogue.
const std = @import("std");
const cuda = @import("cuda");

const ex = cuda.exl3_experts;
const grouped = cuda.grouped;
const launch = cuda.launch;

/// The two SwiGLU softcaps (config.json mlp_gate_softcap, mlp_up_softcap).
pub const Caps = struct { gate: f32, up: f32 };

/// The least and most half-bit widths (k2) among a layer's expert tensors, as the loader read them.
pub const Bits = struct { lo: u32, hi: u32 };

/// The baseline prompt path takes 32-member items at this width.
pub const wide_from = 512;
/// Large prompt chunks have enough pairs to share decoded weights across four member warps.
const prefill_from = 1024;
const large_prefill_from = 2048;
const gm_from = 256;

const GmMode = enum { off, f16, mxfp8 };
const Gm = struct {
    rot: cuda.Function,
    gateup: cuda.Function,
    down: cuda.Function,
    gate_shared: u32,
    down_shared: u32,

    const tile = 64;
    const cols = 128;
    const threads = 256;

    fn load(image: cuda.Module, mode: GmMode) !?Gm {
        switch (mode) {
            .off => return null,
            inline else => |selected| {
                const suffix = "_" ++ @tagName(selected);
                const rot = try image.function("tf_ink2_exl3_rot" ++ suffix);
                const gate = try image.function("tf_ink2_exl3_gm_gateup" ++ suffix);
                const down = try image.function("tf_ink2_exl3_gm_down" ++ suffix);
                const gate_shared = sharedBytes(2, selected);
                const down_shared = sharedBytes(1, selected);
                if (selected == .mxfp8) try gate.allowDynamicShared(gate_shared);
                return .{ .rot = rot, .gateup = gate, .down = down, .gate_shared = gate_shared, .down_shared = down_shared };
            },
        }
    }

    // Config::SHARED in exl3_prefill_gm.cuh. The FP32 epilogue reuses the three-stage ring.
    fn sharedBytes(matrices: u32, mode: GmMode) u32 {
        const ks: u32 = if (mode == .mxfp8) 2 else 1;
        const scale_bytes: u32 = if (mode == .mxfp8) tile else 0;
        return matrices * @max(3 * (tile * 32 + ks * (cols / 16) * 12 * 16 + scale_bytes), 32 * (cols + 4) * 4);
    }
};

const RotArgs = extern struct {
    x: u64,
    pick: u64,
    suh_g: u64,
    suh_u: u64,
    xg: u64,
    xu: u64,
    stride: i32,
    dtype: i32,
    slots: i32,
    experts: i32,
    pairs: i32,
};

const ProjectArgs = extern struct {
    x0: u64,
    x1: u64,
    t0: u64,
    t1: u64,
    k2_0: u64,
    k2_1: u64,
    items: u64,
    counts: u64,
    members: u64,
    sv0: u64,
    sv1: u64,
    suh_d: u64,
    xd: u64,
    wts: u64,
    out: u64,
    experts: i32,
    slots: i32,
    pairs: i32,
    gate_cap: f32,
    up_cap: f32,
};

/// Core's experts module and the plan kernels of the shared experts image.
pub const Kernels = struct {
    main: ex.Experts,
    mod: cuda.Module,
    batch: ?cuda.Module,
    router: grouped.Router,
    resident: ?ex.Resident = null,
    gm: ?Gm = null,

    pub fn load(d: *const cuda.Driver) !Kernels {
        var main = try ex.Experts.load(d);
        errdefer main.unload();
        var mod = try cuda.Module.load(d, cuda.kernels.experts);
        errdefer mod.unload();
        var batch: ?cuda.Module = null;
        errdefer if (batch) |*image| image.unload();
        const sm = try d.currentCapability();
        var resident: ?ex.Resident = null;
        var gm: ?Gm = null;
        if ((sm == 120 or sm == 121) and cuda.kernels.inkling2_exl3_batch.len != 0) {
            batch = try cuda.Module.load(d, cuda.kernels.inkling2_exl3_batch);
            const raw = @import("sys").environment.Process.get(.{}, "TF_INKLING2_EXL3_GM") orelse "mxfp8";
            const mode = std.meta.stringToEnum(GmMode, raw) orelse return error.BadExpertGmMode;
            gm = try Gm.load(batch.?, mode);
            // The desktop decode and Spark prefill variants are selected independently.
            if (sm == 120) main.short = try batch.?.function("tf_exl3_grouped_short_2");
            if (sm == 121) {
                main.prefill = try batch.?.function("tf_exl3_grouped_prefill_2");
                const gateup = try batch.?.function("tf_ink2_exl3_resident_gateup");
                const down = try batch.?.function("tf_ink2_exl3_resident_down");
                // K/4 by 64 half values for gate/up, and K by 32 for down.
                const weight_shared = 72 * 1024;
                try gateup.allowDynamicShared(weight_shared);
                try down.allowDynamicShared(weight_shared);
                resident = .{
                    .gateup = .{ .function = gateup, .columns = 64, .shared = weight_shared },
                    .down = .{ .function = down, .columns = 32, .shared = weight_shared },
                    .weighted_combine = try main.mod.function("tf_ink2_exl3_down_combine_rows"),
                };
            }
            if (try @import("sys").environment.read(bool, "TF_INKLING2_PREFILL_EXPERTS", false))
                main.prefill_128 = try batch.?.function("tf_exl3_grouped_prefill_128_2");
        }
        return .{ .main = main, .mod = mod, .batch = batch, .router = try grouped.Router.resolve(mod), .resident = resident, .gm = gm };
    }

    pub fn unload(k: *Kernels) void {
        if (k.batch) |*batch| batch.unload();
        k.mod.unload();
        k.main.unload();
    }
};

fn align256(n: usize) usize {
    return (n + 255) / 256 * 256;
}

/// The plan's buffers past core's scratch: members, items, counts, then the wide plan's rank and hist.
fn planSizes(l: ex.Layer, rows: usize, slots: usize) [5]usize {
    const p = rows * slots;
    const hist = if (p > grouped.small) (p + grouped.small - 1) / grouped.small * (l.experts + 1) else 1;
    const items = @max(grouped.maxItems(p, l.experts + 1, 16), grouped.maxItems(@min(rows, 8) * slots, l.experts + 1, 8));
    return .{ p * 4, items * 12, 8, p * 4, hist * 4 };
}

/// Core's scratch, then the item plan.
pub fn scratchBytes(l: ex.Layer, rows: usize, slots: usize) !usize {
    var n = try ex.scratchBytes(l, rows, slots);
    for (planSizes(l, rows, slots)) |b| n += align256(b);
    return n;
}

/// Where the plan sits in scratch laid out by ex.scratch over scratchBytes().
fn planAt(l: ex.Layer, sc: ex.Scratch) grouped.Plan {
    var at = sc.members + align256(@min(sc.rows * sc.slots, l.experts) * sc.rows * 4);
    var ptr: [5]u64 = undefined;
    for (&ptr, planSizes(l, sc.rows, sc.slots)) |*q, b| {
        q.* = at;
        at += align256(b);
    }
    return .{ .members = ptr[0], .items = ptr[1], .counts = ptr[2], .rank = ptr[3], .hist = ptr[4] };
}

/// exl3_experts.Experts.runWith on core's item plan, with the softcaps as act_mode 3.
pub fn run(e: *const Kernels, s: cuda.Stream, l: ex.Layer, caps: Caps, bits: Bits, x: u64, x_stride: usize, x_dtype: ex.DType, pick: u64, wts: u64, rows: usize, out: u64, sc: ex.Scratch) !void {
    if (rows < 1 or rows > sc.rows or sc.slots < 1 or sc.slots > 32) return error.BadExperts;
    if (l.experts < 1 or l.experts > 512 or l.codebook != .mul1 or l.gu_stride != 0) return error.BadExperts;
    if (bits.lo < 2 or bits.hi > 16 or bits.lo > bits.hi) return error.BadExpertBits; // core decodes 1 to 8 bits
    const mini = l.dims == 2304 and l.width == 1152;
    if (rows >= gm_from and mini and bits.lo >= 4 and bits.hi <= 12 and wts != 0 and out != 0) {
        if (e.gm) |gm| return runGm(gm, e.router, s, l, caps, x, x_stride, x_dtype, pick, wts, rows, out, sc);
    }
    var c = l;
    c.act_mode = 3;
    c.caps = .{ caps.gate, caps.up };
    const large_prefill = rows >= large_prefill_from and e.main.prefill_128 != null and mini;
    const resident = if (!large_prefill and rows >= prefill_from and mini and
        bits.lo == 8 and bits.hi == 8) e.resident else null;
    // A row selects each expert at most once. A rows-sized item contains every pair for that expert.
    const tile: usize = if (resident != null) rows else if (large_prefill) 128 else if (rows >= prefill_from and e.main.prefill != null)
        64
    else if (rows >= wide_from)
        32
    else if (rows > 1 and rows <= 8 and e.main.short != null)
        8
    else
        16;
    const it: ex.Items = .{ .router = &e.router, .plan = planAt(l, sc), .tile = tile, .resident = resident };
    try e.main.runWith(s, c, x, x_stride, x_dtype, pick, wts, rows, out, sc, 0, it);
}

fn runGm(gm: Gm, router: grouped.Router, s: cuda.Stream, l: ex.Layer, caps: Caps, x: u64, stride: usize, dtype: ex.DType, pick: u64, wts: u64, rows: usize, out: u64, sc: ex.Scratch) !void {
    const plan = planAt(l, sc);
    const pairs = rows * sc.slots;
    const items: u32 = @intCast(grouped.maxItems(pairs, l.experts + 1, Gm.tile));
    try router.route(s, pick, pairs, l.experts + 1, Gm.tile, plan);
    var args: launch.Args = .{};
    args.add(RotArgs{
        .x = x,
        .pick = pick,
        .suh_g = l.suh_g,
        .suh_u = l.suh_u,
        .xg = sc.xg,
        .xu = sc.xu,
        .stride = @intCast(stride),
        .dtype = @intCast(@backingInt(dtype)),
        .slots = @intCast(sc.slots),
        .experts = @intCast(l.experts),
        .pairs = @intCast(pairs),
    });
    try launch.launch(gm.rot, .{ .grid = .{ .x = @intCast(pairs), .y = @intCast(l.dims / Gm.cols), .z = 2 }, .block = .{ .x = 32 } }, s, &args);
    var project: ProjectArgs = .{
        .x0 = sc.xg,
        .x1 = sc.xu,
        .t0 = l.gate,
        .t1 = l.up,
        .k2_0 = l.gate_k2,
        .k2_1 = l.up_k2,
        .items = plan.items,
        .counts = plan.counts,
        .members = plan.members,
        .sv0 = l.svh_g,
        .sv1 = l.svh_u,
        .suh_d = l.suh_d,
        .xd = sc.xd,
        .wts = wts,
        .out = out,
        .experts = @intCast(l.experts),
        .slots = @intCast(sc.slots),
        .pairs = @intCast(pairs),
        .gate_cap = caps.gate,
        .up_cap = caps.up,
    };
    args = .{};
    args.add(project);
    try launch.launch(gm.gateup, .{
        .grid = .{ .x = items, .y = @intCast(l.width / Gm.cols) },
        .block = .{ .x = Gm.threads },
        .shared = gm.gate_shared,
    }, s, &args);

    // Inkling's EXL3 convolution reads FP32 and does the BF16 rounding itself.
    const dst: cuda.DeviceBuffer = .{ .d = s.d, .ptr = out, .len = rows * l.dims * 4, .borrowed = true };
    try dst.fill32(0, s.handle);
    project.x0 = sc.xd;
    project.t0 = l.down;
    project.k2_0 = l.down_k2;
    project.sv0 = l.svh_d;
    args = .{};
    args.add(project);
    try launch.launch(gm.down, .{
        .grid = .{ .x = items, .y = @intCast(l.dims / Gm.cols) },
        .block = .{ .x = Gm.threads },
        .shared = gm.down_shared,
    }, s, &args);
}

test "experts: Mini expert shapes have built grouped tiles at 2304 by 1152" {
    try std.testing.expectEqual(@as(u32, 4), try ex.plan(2304, 1152, true));
    try std.testing.expectEqual(@as(u32, 1), try ex.plan(1152, 2304, false));
    try std.testing.expect(1152 % 128 == 0 and 2304 % 128 == 0);
}

test "experts: the item plan sits past core's scratch and holds a 2,048-row call's items" {
    var l = std.mem.zeroes(ex.Layer);
    l.experts = 128;
    l.dims = 2304;
    l.width = 1152;
    l.codebook = .mul1;
    const bytes = try scratchBytes(l, 2048, 8);
    const sc = try ex.scratch(0, l, 2048, 8);
    const pl = planAt(l, sc);
    try std.testing.expectEqual(@as(u64, try ex.scratchBytes(l, 2048, 8)), pl.members);
    try std.testing.expect(pl.items - pl.members >= 16384 * 4);
    try std.testing.expect(pl.counts - pl.items >= (16384 / 16 + 129) * 12);
    try std.testing.expect(pl.hist + 16 * 129 * 4 <= bytes);
}

test "experts: run refuses expert widths outside core's 1 to 8 bits on the host" {
    var l = std.mem.zeroes(ex.Layer);
    l.experts = 128;
    l.dims = 2304;
    l.width = 1152;
    l.codebook = .mul1;
    const sc = try ex.scratch(0, l, 4, 8);
    const caps: Caps = .{ .gate = 0, .up = 0 };
    for ([_]Bits{ .{ .lo = 1, .hi = 8 }, .{ .lo = 2, .hi = 17 }, .{ .lo = 6, .hi = 4 } }) |b| {
        try std.testing.expectError(error.BadExpertBits, run(undefined, undefined, l, caps, b, 0, 0, .f16, 0, 0, 4, 0, sc));
    }
}

test "experts: run refuses a call or layer its kernels do not take, before any launch" {
    var l = std.mem.zeroes(ex.Layer);
    l.experts = 128;
    l.dims = 2304;
    l.width = 1152;
    l.codebook = .mul1;
    const sc = try ex.scratch(0, l, 4, 8);
    const caps: Caps = .{ .gate = 0, .up = 0 };
    const four: Bits = .{ .lo = 8, .hi = 8 };
    try std.testing.expectError(error.BadExperts, run(undefined, undefined, l, caps, four, 0, 0, .f16, 0, 0, 5, 0, sc));
    l.codebook = .mcg;
    try std.testing.expectError(error.BadExperts, run(undefined, undefined, l, caps, four, 0, 0, .f16, 0, 0, 4, 0, sc));
}
