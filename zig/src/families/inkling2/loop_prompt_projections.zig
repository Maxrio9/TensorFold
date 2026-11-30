//! Paired EXL3 attention projections over the Mini prompt rows.
const cuda = @import("cuda");

const exl3 = cuda.exl3;
const Weight = exl3.Weight;

const Rotation = extern struct {
    x: [2]u64,
    scales: [2]u64,
    rotated: [2]u64,
    k: i32,
};

const Projection = extern struct {
    xh: u64,
    t: u64,
    stride_k: i64,
    stride_nb: i64,
    svh: u64,
    bias: u64,
    y: u64,
    z: u64,
    counters: u64,
    y_dtype: i32,
    n: i32,
    sk: i32,
    m: i32,
    k: i32,
};

pub fn enabled() bool {
    return @import("sys").environment.read(bool, "TF_INKLING2_PREFILL_PROJECTIONS", false) catch false;
}

pub fn compatible(ws: [2]Weight) bool {
    for (ws) |w| {
        if (w.k != 2304 or w.n != ws[0].n or w.n % 128 != 0) return false;
        const p = exl3.planOf(w);
        if (w.halves != 12 or w.codebook != .mul1 or w.sk != 0 or p.wk != 4 or (w.k / 16 / p.sk / p.wk) % 2 == 0)
            return false; // the shipped Mini shapes use four-warp MPG, with an odd K tile count per warp
    }
    return true;
}

pub const Kernels = struct {
    rotate: cuda.Function,
    mpg: [2]cuda.Function,

    pub fn load(mod: cuda.Module) !Kernels {
        return .{
            .rotate = try mod.function("tf_ink2_exl3_prompt_rotate_pair"),
            .mpg = .{ try mod.function("tf_ink2_exl3_prompt_pair_1"), try mod.function("tf_ink2_exl3_prompt_pair_2") },
        };
    }

    pub fn run(k: Kernels, d: *exl3.Dense, s: cuda.Stream, ws: [2]Weight, xs: [2]u64, ys: [2]u64, rows: usize) !void {
        const w0 = ws[0];
        const plan = exl3.planOf(w0);
        const scratch = try d.groupScratch(s, &ws, 128);
        var row: usize = 0;
        while (row < rows) : (row += 128) {
            const n = @min(rows - row, 128);
            if (n < 17) {
                for (ws, xs, ys) |w, x, y|
                    try d.prompt(s, w, x + row * w.k * 2, .bf16, n, y + row * w.n * 2, .bf16);
                break;
            }
            var rotation: Rotation = .{ .x = undefined, .scales = undefined, .rotated = undefined, .k = @intCast(w0.k) };
            var projections: [2]Projection = undefined;
            var z = scratch.z;
            var counters = scratch.counters;
            for (ws, xs, ys, 0..) |w, x, y, i| {
                rotation.x[i] = x + row * w.k * 2;
                rotation.scales[i] = w.suh;
                rotation.rotated[i] = scratch.xh + i * n * w.k * 2;
                projections[i] = .{
                    .xh = rotation.rotated[i],
                    .t = w.trellis,
                    .stride_k = @intCast(w.stride_k),
                    .stride_nb = @intCast(w.stride_nb),
                    .svh = w.svh,
                    .bias = w.bias,
                    .y = y + row * w.n * 2,
                    .z = z,
                    .counters = counters,
                    .y_dtype = @backingInt(exl3.DType.bf16),
                    .n = @intCast(w.n),
                    .sk = @intCast(plan.sk),
                    .m = @intCast(n),
                    .k = @intCast(w.k),
                };
                z += exl3.Linear.zBytes(w, n);
                counters += exl3.Linear.counterBytes(w);
            }
            var r: cuda.Args = .{};
            r.add(rotation);
            try cuda.launch.launch(k.rotate, .{
                .grid = .{ .x = (w0.k / 128 + 3) / 4, .y = @intCast(n), .z = 2 },
                .block = .{ .x = 128 },
            }, s, &r);
            const many = n > 48;
            const tile: u32 = if (many) 32 else 16;
            var p: cuda.Args = .{};
            p.add(projections);
            try cuda.launch.launch(k.mpg[@intFromBool(many)], .{
                .grid = .{ .x = @intCast(w0.n / 128 * ((n + tile - 1) / tile)), .y = plan.sk, .z = 2 },
                .block = .{ .x = 128 },
                .shared = exl3.Linear.sharedBytes(w0, n),
            }, s, &p);
        }
    }
};

const DenseArgs = extern struct {
    xh: u64,
    t: u64,
    stride_k: i64,
    stride_nb: i64,
    svh: u64,
    bias: u64,
    out: u64,
    o_stride: i64,
    m: i32,
    k: i32,
    n: i32,
    group: i32 = 4,
    out_type: i32 = @backingInt(exl3.DType.bf16),
};

const RotateArgs = extern struct { x: u64, suh: u64, xh: u64, x_type: i32, m: i32, k: i32 };

const mx_prefill = @import("loop_exl3_experts.zig");
const MxWeights = extern struct { strips: u64, weights: u64, stride_k: i64, stride_nb: i64, k: i32, n: i32, k2: i32 };
const MxRotate = extern struct { x: u64, suh: u64, xh: u64, m: i32, k: i32 };
const MxProject = extern struct { xh: u64, weights: u64, svh: u64, bias: u64, out: u64, m: i32, k: i32, n: i32 };

fn runMx(mx: mx_prefill.MxDense, s: cuda.Stream, w: Weight, x: u64, out: u64, rows: usize, scratch: cuda.DeviceBuffer) !void {
    const tiles = w.k / 32 * (w.n / 16);
    var args: cuda.Args = .{};
    args.add(MxWeights{
        .strips = w.trellis,
        .weights = mx.ptr,
        .stride_k = @intCast(w.stride_k),
        .stride_nb = @intCast(w.stride_nb),
        .k = @intCast(w.k),
        .n = @intCast(w.n),
        .k2 = @intCast(w.halves),
    });
    try cuda.launch.launch(mx.dequant, .{ .grid = .{ .x = @intCast((tiles + 3) / 4) }, .block = .{ .x = 128 } }, s, &args);

    const tile = mx_prefill.MxDense.tile;
    const capacity = scratch.len / (w.k + w.k / 32);
    const chunk = @min(1024, capacity / tile * tile);
    var row: usize = 0;
    while (row < rows) : (row += chunk) {
        const m = @min(chunk, rows - row);
        args = .{};
        args.add(MxRotate{ .x = x + row * w.k * 2, .suh = w.suh, .xh = scratch.ptr, .m = @intCast(m), .k = @intCast(w.k) });
        try cuda.launch.launch(mx.rotate, .{
            .grid = .{ .x = w.k / 128, .y = @intCast(m) },
            .block = .{ .x = 32 },
        }, s, &args);
        args = .{};
        args.add(MxProject{
            .xh = scratch.ptr,
            .weights = mx.ptr,
            .svh = w.svh,
            .bias = w.bias,
            .out = out + row * w.n * 2,
            .m = @intCast(m),
            .k = @intCast(w.k),
            .n = @intCast(w.n),
        });
        try cuda.launch.launch(mx.project, .{
            .grid = .{ .x = @intCast((m + tile - 1) / tile), .y = w.n / 128 },
            .block = .{ .x = 256 },
            .shared = mx_prefill.MxDense.shared,
        }, s, &args);
    }
}

pub const Dense = struct {
    fns: [3]cuda.Function,

    const widths = [_]u32{ 8, 10, 12 };
    const tile_rows = 64;

    fn sharedBytes(halves: u32) u32 {
        // Cfg<64, 2, 2, 2, 3>, three input/trellis stages plus two decoded stages.
        return 3 * (tile_rows * 32 * 2 + 256 * halves) + 2 * 16 * 512;
    }

    pub fn load(mod: cuda.Module) !Dense {
        var k: Dense = undefined;
        inline for (widths, &k.fns) |halves, *f| {
            f.* = try mod.function("tf_ink2_exl3_pfdense_" ++ @import("std").fmt.comptimePrint("{d}", .{halves}));
            try f.allowDynamicShared(sharedBytes(halves));
        }
        return k;
    }

    pub fn match(d: *const exl3.Dense, w: Weight) bool {
        if (d.implementation != .reference or w.codebook != .mul1 or w.k == 0 or w.n == 0 or
            w.k % 128 != 0 or w.n % 128 != 0 or w.stride_k % 4 != 0 or w.stride_nb % 4 != 0) return false;
        return w.halves == 8 or w.halves == 10 or w.halves == 12;
    }

    pub fn run(k: Dense, d: *const exl3.Dense, s: cuda.Stream, w: Weight, x: u64, out: u64, rows: usize, decode: bool) !bool {
        if (rows < tile_rows or !match(d, w)) return false;
        if (decode and rows < 192 and (rows / tile_rows) * (w.n / 128) < 48) return false;
        // The ordinary split-K partials are idle during this projection. Reuse the larger existing buffer.
        var scratch = d.xh orelse return false;
        if (d.z) |partial| {
            if (partial.len > scratch.len) scratch = partial;
        }
        const weight_bytes = @as(usize, w.k) * w.n / 512 * mx_prefill.MxDense.tile_bytes;
        if (weight_bytes <= mx_prefill.MxDense.bytes and scratch.len / (w.k + w.k / 32) >= mx_prefill.MxDense.tile) {
            if (mx_prefill.denseMxfp8(s)) |mx| {
                try runMx(mx, s, w, x, out, rows, scratch);
                return true;
            }
        }
        const capacity = scratch.len / (w.k * 2);
        const chunk = @min(1024, capacity / tile_rows * tile_rows);
        if (chunk < tile_rows) return false;
        var row: usize = 0;
        while (row < rows) : (row += chunk) {
            const m = @min(chunk, rows - row);
            var r: cuda.Args = .{};
            r.add(RotateArgs{
                .x = x + row * w.k * 2,
                .suh = w.suh,
                .xh = scratch.ptr,
                .x_type = @backingInt(exl3.DType.bf16),
                .m = @intCast(m),
                .k = @intCast(w.k),
            });
            try cuda.launch.launch(d.lin.rot_in, .{
                .grid = .{ .x = (w.k / 128 + 3) / 4, .y = @intCast(m) },
                .block = .{ .x = 128 },
            }, s, &r);
            var a: cuda.Args = .{};
            a.add(DenseArgs{
                .xh = scratch.ptr,
                .t = w.trellis,
                .stride_k = @intCast(w.stride_k),
                .stride_nb = @intCast(w.stride_nb),
                .svh = w.svh,
                .bias = w.bias,
                .out = out + row * w.n * 2,
                .o_stride = w.n,
                .m = @intCast(m),
                .k = @intCast(w.k),
                .n = @intCast(w.n),
            });
            try cuda.launch.launch(k.fns[(w.halves - 8) / 2], .{
                .grid = .{ .x = @intCast(w.n / 128 * ((m + tile_rows - 1) / tile_rows)) },
                .block = .{ .x = 128 },
                .shared = sharedBytes(w.halves),
            }, s, &a);
        }
        return true;
    }
};
