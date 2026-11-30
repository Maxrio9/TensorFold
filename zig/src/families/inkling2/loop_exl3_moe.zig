//! Mini's two-launch EXL3 decode experiment. The model scratch is owned by its execution stream.
const std = @import("std");
const cuda = @import("cuda");
const ex = cuda.exl3_experts;

pub const max_rows = 128;
const hidden = 2304;
const inter = 1152;
const experts = 128;
const slots = 8;
const chunk = 128;
const a_counters = max_rows * slots * (inter / chunk);
const b_counters = max_rows * (hidden / chunk);

pub fn enabled() !bool {
    return @import("sys").environment.read(bool, "TF_INKLING2_EXL3_MOE_FUSED", false);
}

fn matches(l: ex.Layer, sc: ex.Scratch) bool {
    return l.dims == hidden and l.width == inter and l.experts == experts and sc.slots == slots and
        l.codebook == .mul1 and l.gu_stride == 0;
}

/// Mini uses its separate item plan and leaves core's grouping members unused. Initialize before capture.
pub fn prepare(d: *const cuda.Driver, s: cuda.Stream, l: ex.Layer, sc: *ex.Scratch) !void {
    if (!matches(l, sc.*) or @min(sc.rows * slots, experts) * sc.rows < a_counters + b_counters) return;
    try d.check(d.api.cuMemsetD32Async(sc.members, 0, a_counters + b_counters, s.handle), "cuMemsetD32Async");
    sc.arrival = sc.members;
}

pub const Kernels = struct {
    mod: cuda.Module,
    a: cuda.Function,
    b: cuda.Function,
    pdl: bool,

    pub fn load(d: *const cuda.Driver, sm: u32) !?Kernels {
        if (sm < 80 or cuda.kernels.inkling2_exl3_moe.len == 0 or !try enabled()) return null;
        var mod = try cuda.Module.load(d, cuda.kernels.inkling2_exl3_moe);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .a = try mod.function("tf_ink2_exl3_moe_a"),
            .b = try mod.function("tf_ink2_exl3_moe_b"),
            .pdl = sm >= 90,
        };
    }

    pub fn run(k: Kernels, s: cuda.Stream, l: ex.Layer, x: u64, stride: usize, dtype: ex.DType, pick: u64, wts: u64, rows: usize, out: u64, sc: ex.Scratch) !bool {
        if (rows == 0 or rows > max_rows or !matches(l, sc) or sc.arrival == 0 or sc.y == 0 or wts == 0 or out == 0 or
            stride < hidden or stride > std.math.maxInt(i32) or (dtype != .f16 and dtype != .bf16)) return false;

        var args: cuda.launch.Args = .{};
        args.add(Args{
            .x = x,
            .picks = pick,
            .weights = wts,
            .trellis = .{ l.gate, l.up, l.down },
            .k2 = .{ l.gate_k2, l.up_k2, l.down_k2 },
            .suh = .{ l.suh_g, l.suh_u, l.suh_d },
            .svh = .{ l.svh_g, l.svh_u, l.svh_d },
            .xd = sc.xd,
            .partial = sc.z,
            .pairs = sc.y,
            .out = out,
            .arrival_a = sc.arrival,
            .arrival_b = sc.arrival + a_counters * 4,
            .rows = @intCast(rows),
            .stride = @intCast(stride),
            .dtype = @backingInt(dtype),
            .gate_cap = l.caps[0],
            .up_cap = l.caps[1],
        });
        const groups: u32 = @intCast(@min(rows * slots, experts));
        try cuda.launch.launch(k.a, .{ .grid = .{ .x = groups, .y = inter / chunk, .z = 8 }, .block = .{ .x = 128 }, .pdl = k.pdl }, s, &args);
        try cuda.launch.launch(k.b, .{ .grid = .{ .x = groups + @as(u32, @intCast(rows)), .y = hidden / chunk }, .block = .{ .x = 128 }, .pdl = k.pdl }, s, &args);
        return true;
    }
};

const Args = extern struct {
    x: u64,
    picks: u64,
    weights: u64,
    trellis: [3]u64,
    k2: [3]u64,
    suh: [3]u64,
    svh: [3]u64,
    xd: u64,
    partial: u64,
    pairs: u64,
    out: u64,
    arrival_a: u64,
    arrival_b: u64,
    rows: i32,
    stride: i32,
    dtype: i32,
    gate_cap: f32,
    up_cap: f32,
};

comptime {
    std.debug.assert(@sizeOf(Args) == 192);
}
