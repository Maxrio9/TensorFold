//! Inkling 2's routed experts on core exl3_experts: core's item plan, grouped kernels and softcapped epilogue.
const std = @import("std");
const cuda = @import("cuda");

const ex = cuda.exl3_experts;
const grouped = cuda.grouped;
const launch = cuda.launch;
pub const fused = @import("loop_exl3_moe.zig");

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
    rows: u32,
    down_rows: u32, // the down kernel's item rows; a second plan when it differs from `rows`
    gate_shared: u32,
    down_shared: u32,
    combine: ?cuda.Function,

    const tile = 64;
    const wide_tile = 88;
    const wide_down_tile = 176;
    const cols = 128;
    const threads = 256;

    fn load(image: cuda.Module, mode: GmMode, wide: bool, ordered: bool, k8: bool) !?Gm {
        switch (mode) {
            .off => return null,
            inline else => |selected| {
                const suffix = "_" ++ @tagName(selected);
                const rot = try image.function("tf_ink2_exl3_rot" ++ suffix);
                const rows: u32 = if (wide) wide_tile else tile;
                // k8: the trellis width is a compile-time 8 half-bits (every expert of the layer, checked in run).
                const gate = try image.function(if (wide and k8) "tf_ink2_exl3_gm_gateup_mxfp8_wide_k8" else if (wide) "tf_ink2_exl3_gm_gateup_mxfp8_wide" else "tf_ink2_exl3_gm_gateup" ++ suffix);
                const down_rows: u32 = if (wide) wide_down_tile else rows;
                const down = try image.function(if (wide and k8) "tf_ink2_exl3_gm_down_mxfp8_wide176_k8" else if (wide) "tf_ink2_exl3_gm_down_mxfp8_wide176" else if (ordered) "tf_ink2_exl3_gm_down" ++ suffix ++ "_ordered" else "tf_ink2_exl3_gm_down" ++ suffix);
                const gate_shared = sharedBytes(2, selected, rows);
                const down_shared = sharedBytes(1, selected, down_rows);
                if (selected == .mxfp8) try gate.allowDynamicShared(gate_shared);
                return .{
                    .rot = rot,
                    .gateup = gate,
                    .down = down,
                    .rows = rows,
                    .down_rows = down_rows,
                    .gate_shared = gate_shared,
                    .down_shared = down_shared,
                    .combine = if (ordered) try image.function("tf_ink2_exl3_gm_combine") else null,
                };
            },
        }
    }

    // Config::SHARED in exl3_prefill_gm.cuh. The FP32 epilogue reuses the three-stage ring.
    fn sharedBytes(matrices: u32, mode: GmMode, rows: u32) u32 {
        const ks: u32 = if (mode == .mxfp8) 2 else 1;
        const data_bytes = matrices * (rows * 32 + ks * (cols / 16) * 12 * 16);
        // MXFP8: two 4-byte words a row and matrix hold the activation scales of eight K steps, after the ring.
        const scale_bytes = if (mode == .mxfp8) 2 * matrices * rows * 4 else 0;
        return @max(3 * data_bytes + scale_bytes, matrices * 32 * (cols + 4) * 4);
    }
};

const MxExperts = struct {
    dequant: cuda.Function,
    gateup: cuda.Function,
    down: cuda.Function,

    const tile = 128;
    const tile_bytes = 512;
    const shared = 3 * (tile * 32 + 8 * tile_bytes) + 2 * tile * 4;
    const gate_shared = 3 * 2 * (tile / 2 * 32 + 8 * tile_bytes) + 4 * (tile / 2) * 4;
    const bytes = 2 * 128 * 2304 * 1152 / 512 * tile_bytes;

    fn load(image: cuda.Module, ordered: bool) !MxExperts {
        const gateup = try image.function("tf_ink2_exl3_mxfp8_gateup");
        return .{
            .dequant = try image.function("tf_ink2_exl3_dequant_mxfp8_experts"),
            .gateup = gateup,
            .down = try image.function(if (ordered) "tf_ink2_exl3_mxfp8_down_ordered" else "tf_ink2_exl3_mxfp8_down"),
        };
    }

    fn unpack(mx: MxExperts, s: cuda.Stream, a: ProjectArgs, ptr: u64, k: usize, n: usize, mats: u32) !void {
        const Args = extern struct { t0: u64, t1: u64, k2_0: u64, k2_1: u64, weights: u64, experts: i32, k: i32, n: i32 };
        const tiles = k / 32 * (n / 16);
        var args: launch.Args = .{};
        args.add(Args{
            .t0 = a.t0,
            .t1 = if (mats == 2) a.t1 else 0,
            .k2_0 = a.k2_0,
            .k2_1 = if (mats == 2) a.k2_1 else 0,
            .weights = ptr,
            .experts = a.experts,
            .k = @intCast(k),
            .n = @intCast(n),
        });
        try launch.launch(mx.dequant, .{
            .grid = .{ .x = @intCast((tiles + 3) / 4), .y = @intCast(a.experts), .z = mats },
            .block = .{ .x = 128 },
        }, s, &args);
    }
};

pub const MxDense = struct {
    dequant: cuda.Function,
    rotate: cuda.Function,
    project: cuda.Function,
    ptr: u64 = 0,

    pub const tile = MxExperts.tile;
    pub const shared = MxExperts.shared;
    pub const bytes = 8 * 1024 * 1024;
    pub const tile_bytes = MxExperts.tile_bytes;

    fn load(image: cuda.Module) !MxDense {
        return .{
            .dequant = try image.function("tf_ink2_exl3_dequant_mxfp8_dense"),
            .rotate = try image.function("tf_ink2_exl3_rot_mxfp8_dense"),
            .project = try image.function("tf_ink2_exl3_mxfp8_dense"),
        };
    }
};

// The expert module owns both the scratch and the dense functions in its image.
const MxScratch = struct {
    next: ?*MxScratch = null,
    d: *const cuda.Driver,
    context: cuda.abi.Context,
    dense: ?MxDense,
    buffer: ?cuda.DeviceBuffer = null,
    stream: ?cuda.Stream = null,
    failed: bool = false,

    fn create(image: cuda.Module, dense: ?MxDense) !*MxScratch {
        const d = image.d;
        var context: cuda.abi.Context = null;
        try d.check(d.api.cuCtxGetCurrent(&context), "cuCtxGetCurrent");
        const scratch = try std.heap.page_allocator.create(MxScratch);
        lockScratch();
        defer scratch_lock.unlock();
        scratch.* = .{ .d = d, .context = context, .dense = dense, .next = scratches };
        scratches = scratch;
        return scratch;
    }

    fn destroy(scratch: *MxScratch) void {
        lockScratch();
        defer scratch_lock.unlock();
        var link = &scratches;
        while (link.* != scratch) link = &link.*.?.next;
        link.* = scratch.next;
        if (scratch.buffer) |*b| b.free();
        std.heap.page_allocator.destroy(scratch);
    }

    // A model queues its projections in order on one stream. Capture and other streams use the zero-scratch path.
    fn acquire(scratch: *MxScratch, s: cuda.Stream, bytes: usize) ?u64 {
        if (scratch.failed or (scratch.stream != null and scratch.stream.?.handle != s.handle)) return null;
        var capture: cuda.abi.CaptureStatus = .none;
        if (s.d.api.cuStreamIsCapturing(s.handle, &capture) != cuda.abi.success or capture != .none) return null;
        if (scratch.buffer) |b| if (b.len >= bytes) return b.ptr;

        // When a dense projection used the small allocation first, release it before growing.
        if (scratch.buffer) |*b| {
            b.free(); // cuMemFree waits for work using this allocation.
            scratch.buffer = null;
        }
        var free: usize = 0;
        var total: usize = 0;
        const gib = 1024 * 1024 * 1024;
        scratch.failed = true;
        if (s.d.api.cuMemGetInfo_v2(&free, &total) != cuda.abi.success or total < 20 * gib or free < 2 * gib) return null;
        scratch.buffer = cuda.DeviceBuffer.allocVia(s.d, bytes, null) catch return null;
        scratch.stream = s;
        scratch.failed = false;
        return scratch.buffer.?.ptr;
    }
};

var scratch_lock: std.atomic.Mutex = .unlocked;
var scratches: ?*MxScratch = null;

fn lockScratch() void {
    while (!scratch_lock.tryLock()) std.Thread.yield() catch {};
}

pub fn denseMxfp8(s: cuda.Stream) ?MxDense {
    lockScratch();
    defer scratch_lock.unlock();
    var context: cuda.abi.Context = null;
    if (s.d.api.cuCtxGetCurrent(&context) != cuda.abi.success) return null;
    var found: ?*MxScratch = null;
    var node = scratches;
    while (node) |scratch| : (node = scratch.next) {
        if (scratch.d != s.d or scratch.context != context) continue;
        if (found != null) return null;
        found = scratch;
    }
    const scratch = found orelse return null;
    var dense = scratch.dense orelse return null;
    dense.ptr = scratch.acquire(s, MxDense.bytes) orelse return null;
    return dense;
}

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
    permute: i32, // exl3_prefill_gm.cuh RotArgs.permute: the wide kernels' activation order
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
    f16acc: ?cuda.Module,
    router: grouped.Router,
    moe_fused: ?fused.Kernels = null,
    resident: ?ex.Resident = null,
    gm: ?Gm = null,
    gm_wide: ?Gm = null,
    gm_wide_k8: ?Gm = null, // gm_wide for layers whose experts are all 8 half-bit trellises (4 bpw)
    mx: ?MxExperts = null,
    mx_scratch: ?*MxScratch = null,

    pub fn load(d: *const cuda.Driver) !Kernels {
        var main = try ex.Experts.load(d);
        errdefer main.unload();
        var mod = try cuda.Module.load(d, cuda.kernels.experts);
        errdefer mod.unload();
        var batch: ?cuda.Module = null;
        errdefer if (batch) |*image| image.unload();
        var f16acc: ?cuda.Module = null;
        errdefer if (f16acc) |*image| image.unload();
        const sm = try d.currentCapability();
        const use_f16acc = try @import("sys").environment.read(bool, "TF_INKLING2_F16ACC", false);
        if (use_f16acc and (sm == 86 or sm == 89 or sm == 120)) {
            f16acc = try cuda.Module.load(d, cuda.kernels.inkling2_exl3_f16acc);
            const use64 = try @import("sys").environment.read(bool, "TF_INKLING2_F16ACC_64", false);
            const stats = try @import("sys").environment.read(bool, "TF_INKLING2_F16ACC_STATS", false);
            main.f16acc = try f16acc.?.function(if (stats and use64) "tf_ink2_exl3_f16acc_stats64" else if (stats) "tf_ink2_exl3_f16acc_stats32" else if (use64)
                "tf_ink2_exl3_f16acc_64"
            else
                "tf_ink2_exl3_f16acc_32");
        }
        var resident: ?ex.Resident = null;
        var gm: ?Gm = null;
        var gm_wide: ?Gm = null;
        var gm_wide_k8: ?Gm = null;
        var mx: ?MxExperts = null;
        var mx_scratch: ?*MxScratch = null;
        errdefer if (mx_scratch) |scratch| scratch.destroy();
        if ((sm == 120 or sm == 121) and cuda.kernels.inkling2_exl3_batch.len != 0) {
            batch = try cuda.Module.load(d, cuda.kernels.inkling2_exl3_batch);
            const raw = @import("sys").environment.Process.get(.{}, "TF_INKLING2_EXL3_GM") orelse "mxfp8";
            const mode = std.meta.stringToEnum(GmMode, raw) orelse return error.BadExpertGmMode;
            // Ordered (deterministic) sums have no wide variant; the wide tiles stay off in that mode.
            const ordered = try @import("sys").environment.read(bool, "TF_INKLING2_EXL3_GM_ORDERED", false);
            gm = try Gm.load(batch.?, mode, false, ordered, false);
            if (!ordered and mode == .mxfp8 and try @import("sys").environment.read(bool, "TF_INKLING2_EXL3_GM_WIDE", sm >= 120)) {
                gm_wide = try Gm.load(batch.?, mode, true, false, false);
                gm_wide_k8 = try Gm.load(batch.?, mode, true, false, true);
            }
            const expert_scratch = if (@import("sys").environment.Process.get(.{}, "TF_INKLING2_EXL3_MXFP8_SCRATCH")) |raw_s|
                std.mem.eql(u8, raw_s, "1") or std.mem.eql(u8, raw_s, "true")
            else
                false;
            if (expert_scratch and mode == .mxfp8) mx = try MxExperts.load(batch.?, ordered);
            const dense = if (try scratchFlag("TF_INKLING2_PFDENSE_MXFP8"))
                try MxDense.load(batch.?)
            else
                null;
            if (mx != null or dense != null) mx_scratch = try MxScratch.create(batch.?, dense);
            // The desktop decode and Spark prefill variants are selected independently.
            main.x3ld = try ex.Experts.VectorLoads.resolve(main.mod, batch.?);
            if (sm == 120 or sm == 121) main.short = try batch.?.function("tf_exl3_grouped_short_2");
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
        var router = try grouped.Router.resolve(mod);
        if (try @import("sys").environment.read(bool, "TF_INKLING2_EXPERT_SENTINEL", false)) {
            router.plan_live = try mod.function("tf_ink2_plan_live_experts");
            main.live_combine = try main.mod.function("tf_ink2_exl3_combine_live_experts");
        }
        var moe_fused = try fused.Kernels.load(d, sm);
        errdefer if (moe_fused) |*f| f.mod.unload();
        return .{
            .main = main,
            .mod = mod,
            .batch = batch,
            .f16acc = f16acc,
            .router = router,
            .moe_fused = moe_fused,
            .resident = resident,
            .gm = gm,
            .gm_wide = gm_wide,
            .gm_wide_k8 = gm_wide_k8,
            .mx = mx,
            .mx_scratch = mx_scratch,
        };
    }

    pub fn unload(k: *Kernels) void {
        if (k.moe_fused) |*f| f.mod.unload();
        if (k.mx_scratch) |scratch| scratch.destroy();
        if (k.batch) |*batch| batch.unload();
        if (k.f16acc) |*image| image.unload();
        k.mod.unload();
        k.main.unload();
    }
};

pub fn runDecode(e: *const Kernels, s: cuda.Stream, l: ex.Layer, caps: Caps, bits: Bits, x: u64, x_stride: usize, x_dtype: ex.DType, pick: u64, wts: u64, rows: usize, out: u64, sc: ex.Scratch, decode: bool) !void {
    return runDecodeImpl(e, s, l, caps, bits, x, x_stride, x_dtype, pick, wts, rows, out, sc, decode, null);
}

pub fn runDecodeProf(e: *const Kernels, s: cuda.Stream, l: ex.Layer, caps: Caps, bits: Bits, x: u64, x_stride: usize, x_dtype: ex.DType, pick: u64, wts: u64, rows: usize, out: u64, sc: ex.Scratch, decode: bool, ev: *[7]cuda.Event) !void {
    return runDecodeImpl(e, s, l, caps, bits, x, x_stride, x_dtype, pick, wts, rows, out, sc, decode, ev);
}

fn runDecodeImpl(e: *const Kernels, s: cuda.Stream, l: ex.Layer, caps: Caps, bits: Bits, x: u64, x_stride: usize, x_dtype: ex.DType, pick: u64, wts: u64, rows: usize, out: u64, sc: ex.Scratch, decode: bool, ev: ?*[7]cuda.Event) !void {
    if (decode and rows <= sc.rows and bits.lo >= 6 and bits.lo <= bits.hi and bits.hi <= 8 and ev == null) {
        if (e.moe_fused) |f| {
            var c = l;
            c.caps = .{ caps.gate, caps.up };
            if (try f.run(s, c, x, x_stride, x_dtype, pick, wts, rows, out, sc)) return;
        }
    }
    try runImpl(e, s, l, caps, bits, x, x_stride, x_dtype, pick, wts, rows, out, sc, decode, ev);
}

fn scratchFlag(name: [:0]const u8) !bool {
    const raw = @import("sys").environment.Process.get(.{}, name) orelse "1";
    if (std.mem.eql(u8, raw, "0")) return false;
    if (std.mem.eql(u8, raw, "1")) return true;
    return error.BadExpertScratchFlag;
}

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
pub fn run(e: *const Kernels, s: cuda.Stream, l: ex.Layer, caps: Caps, bits: Bits, x: u64, x_stride: usize, x_dtype: ex.DType, pick: u64, wts: u64, rows: usize, out: u64, sc: ex.Scratch, decode: bool) !void {
    return runImpl(e, s, l, caps, bits, x, x_stride, x_dtype, pick, wts, rows, out, sc, decode, null);
}

fn runImpl(e: *const Kernels, s: cuda.Stream, l: ex.Layer, caps: Caps, bits: Bits, x: u64, x_stride: usize, x_dtype: ex.DType, pick: u64, wts: u64, rows: usize, out: u64, sc: ex.Scratch, decode: bool, ev: ?*[7]cuda.Event) !void {
    if (rows < 1 or rows > sc.rows or sc.slots < 1 or sc.slots > 32) return error.BadExperts;
    if (l.experts < 1 or l.experts > 512 or l.codebook != .mul1 or l.gu_stride != 0) return error.BadExperts;
    if (bits.lo < 2 or bits.hi > 16 or bits.lo > bits.hi) return error.BadExpertBits; // core decodes 1 to 8 bits
    const mini = l.dims == 2304 and l.width == 1152;
    const use_f16acc = e.main.f16acc != null and rows >= wide_from and mini;
    if (!use_f16acc and rows >= gm_from and mini and bits.lo >= 4 and bits.hi <= 12 and wts != 0 and out != 0) {
        if (e.gm) |gm| {
            const wide = if (bits.lo == 8 and bits.hi == 8) e.gm_wide_k8 orelse e.gm_wide else e.gm_wide;
            const selected = if (rows >= prefill_from) wide orelse gm else gm;
            return runGm(e, selected, s, l, caps, x, x_stride, x_dtype, pick, wts, rows, out, sc);
        }
    }
    var c = l;
    c.act_mode = 3;
    c.caps = .{ caps.gate, caps.up };
    const large_prefill = !use_f16acc and rows >= large_prefill_from and e.main.prefill_128 != null and mini;
    const resident = if (!use_f16acc and !large_prefill and rows >= prefill_from and mini and
        bits.lo == 8 and bits.hi == 8) e.resident else null;
    // A row selects each expert at most once. A rows-sized item contains every pair for that expert.
    const tile: usize = if (resident != null) rows else if (large_prefill) 128 else if (!use_f16acc and rows >= prefill_from and e.main.prefill != null)
        64
    else if (rows >= wide_from)
        32
    else if (rows >= 1 and rows <= 8 and e.main.short != null)
        8
    else
        16;
    const it: ex.Items = .{
        .router = &e.router,
        .plan = planAt(l, sc),
        .tile = tile,
        .resident = resident,
        .f16acc = use_f16acc,
        .vector = !use_f16acc and mini and bits.lo >= 6 and bits.hi <= 8,
        .k8 = mini and bits.lo == 8 and bits.hi == 8,
        .no_assignment = decode and rows * sc.slots <= grouped.small and sc.slots == 8 and e.main.live_combine != null,
        .weighted_combine = e.main.down_combine_rows,
    };
    if (ev) |events|
        try e.main.runWithProf(s, c, x, x_stride, x_dtype, pick, wts, rows, out, sc, 0, it, events)
    else
        try e.main.runWith(s, c, x, x_stride, x_dtype, pick, wts, rows, out, sc, 0, it);
}

fn runGm(e: *const Kernels, gm: Gm, s: cuda.Stream, l: ex.Layer, caps: Caps, x: u64, stride: usize, dtype: ex.DType, pick: u64, wts: u64, rows: usize, out: u64, sc: ex.Scratch) !void {
    const plan = planAt(l, sc);
    const pairs = rows * sc.slots;
    const ptr = if (e.mx != null and l.experts == 128) blk: {
        lockScratch();
        defer scratch_lock.unlock();
        break :blk e.mx_scratch.?.acquire(s, MxExperts.bytes);
    } else null;
    const mx = if (ptr != null) e.mx else null;
    const tile: usize = if (mx != null) MxExperts.tile else gm.rows;
    const items: u32 = @intCast(grouped.maxItems(pairs, l.experts + 1, tile));
    try e.router.route(s, pick, pairs, l.experts + 1, tile, plan);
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
        .permute = @intFromBool(mx == null and gm.rows > Gm.tile),
    });
    // A CTA a (pair, matrix): a warp a 128-column chunk. Its 8-byte row loads need a stride of 4 elements.
    if (stride % 4 != 0) return error.BadExperts;
    try launch.launch(gm.rot, .{ .grid = .{ .x = @intCast(pairs), .y = 1, .z = 2 }, .block = .{ .x = @intCast(32 * (l.dims / Gm.cols)) } }, s, &args);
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
    if (mx) |kernels| {
        try kernels.unpack(s, project, ptr.?, l.dims, l.width, 2);
        args.add(ptr.?);
    }
    try launch.launch(if (mx) |kernels| kernels.gateup else gm.gateup, .{
        // The gm kernels take column blocks in x (an item's blocks run together); the MXFP8 scratch kernels take items in x.
        .grid = if (mx != null) .{ .x = items, .y = @intCast(l.width / Gm.cols), .z = 2 } else .{ .x = @intCast(l.width / Gm.cols), .y = items },
        .block = .{ .x = Gm.threads },
        .shared = if (mx != null) MxExperts.gate_shared else gm.gate_shared,
    }, s, &args);

    // Inkling's EXL3 convolution reads FP32 and does the BF16 rounding itself.
    if (gm.combine != null) {
        project.out = sc.y;
    } else {
        const dst: cuda.DeviceBuffer = .{ .d = s.d, .ptr = out, .len = rows * l.dims * 4, .borrowed = true };
        try dst.fill32(0, s.handle);
    }
    const down_items: u32 = if (mx == null and gm.down_rows != gm.rows) blk: {
        // Gate/up's output is indexed by pair, so down may group the same pairs into its own, longer items.
        try e.router.route(s, pick, pairs, l.experts + 1, gm.down_rows, plan);
        break :blk @intCast(grouped.maxItems(pairs, l.experts + 1, gm.down_rows));
    } else items;
    project.x0 = sc.xd;
    project.t0 = l.down;
    project.k2_0 = l.down_k2;
    project.sv0 = l.svh_d;
    args = .{};
    args.add(project);
    if (mx) |kernels| {
        try kernels.unpack(s, project, ptr.?, l.width, l.dims, 1);
        args.add(ptr.?);
    }
    try launch.launch(if (mx) |kernels| kernels.down else gm.down, .{
        .grid = if (mx != null) .{ .x = items, .y = @intCast(l.dims / Gm.cols) } else .{ .x = @intCast(l.dims / Gm.cols), .y = down_items },
        .block = .{ .x = Gm.threads },
        .shared = if (mx != null) MxExperts.shared else gm.down_shared,
    }, s, &args);
    if (gm.combine) |combine| {
        args = .{};
        args.add(sc.y);
        args.add(pick);
        args.add(out);
        args.add(project.pairs);
        args.add(project.slots);
        args.add(project.experts);
        args.add(@as(i32, @intCast(rows)));
        try launch.launch(combine, .{
            .grid = .{ .x = @intCast((rows + 3) / 4), .y = @intCast(l.dims / Gm.cols) },
            .block = .{ .x = 128 },
        }, s, &args);
    }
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
        try std.testing.expectError(error.BadExpertBits, run(undefined, undefined, l, caps, b, 0, 0, .f16, 0, 0, 4, 0, sc, false));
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
    try std.testing.expectError(error.BadExperts, run(undefined, undefined, l, caps, four, 0, 0, .f16, 0, 0, 5, 0, sc, false));
    l.codebook = .mcg;
    try std.testing.expectError(error.BadExperts, run(undefined, undefined, l, caps, four, 0, 0, .f16, 0, 0, 4, 0, sc, false));
}
