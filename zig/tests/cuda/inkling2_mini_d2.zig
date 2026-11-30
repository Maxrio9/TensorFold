//! Byte-parity checks for Mini's segment launches, fused RMSNorm and certified head.
const std = @import("std");
const cuda = @import("cuda");
const ink = @import("inkling2");
const check = @import("check.zig");
const bf = @import("core").contract.spec.toBf16;

fn input(gpu: check.Gpu, values: anytype) !cuda.DeviceBuffer {
    const bytes = std.mem.sliceAsBytes(values);
    var b = try cuda.DeviceBuffer.alloc(gpu.d, bytes.len);
    errdefer b.free();
    try b.upload(0, bytes);
    return b;
}

fn same(gpu: check.Gpu, what: []const u8, candidate: cuda.DeviceBuffer, reference: cuda.DeviceBuffer) !void {
    const got = try check.download(gpu, candidate);
    defer gpu.gpa.free(got);
    const want = try check.download(gpu, reference);
    defer gpu.gpa.free(want);
    try check.sameBytes(what, got, want);
}

pub fn run(gpu: check.Gpu) !void {
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var prng = std.Random.DefaultPrng.init(0xd2);
    const rng = prng.random();
    try segments(gpu, s, rng);
    var ops = try ink.ops.Kernels.load(gpu.d);
    defer ops.unload();
    var lm = try ink.loop_math_cuda.Kernels.load(gpu.d);
    defer lm.unload();
    try gateNorm(gpu, s, &ops, &lm, rng);
    try sampled(gpu, s, &ops, &lm);
}

fn segments(gpu: check.Gpu, s: cuda.Stream, rng: std.Random) !void {
    const K = 512;
    const widths = [4]usize{ 256, 128, 128, 256 };
    const half_bits = [4]u32{ 8, 10, 12, 12 };
    var dense = try cuda.exl3.Dense.load(gpu.d);
    defer dense.unload();
    dense.lin.midm = false;
    var scale_words: [K]f16 = undefined;
    for (&scale_words) |*x| x.* = @floatCast(0.5 + rng.float(f32));
    var scales = try input(gpu, scale_words[0..]);
    defer scales.free();
    var ws: [4]cuda.exl3.Weight = undefined;
    var trellis: [4]cuda.DeviceBuffer = undefined;
    var loaded: usize = 0;
    defer for (trellis[0..loaded]) |*b| b.free();
    var xs: [3]cuda.DeviceBuffer = undefined;
    var loaded_x: usize = 0;
    defer for (xs[0..loaded_x]) |*b| b.free();
    const activations = try gpu.gpa.alloc(u16, 64 * K);
    defer gpu.gpa.free(activations);
    for (&xs) |*b| {
        for (activations) |*a| a.* = bf(rng.float(f32) - 0.5);
        b.* = try input(gpu, activations);
        loaded_x += 1;
    }
    for (&ws, &trellis, widths, half_bits, 0..) |*w, *t, n, k2, i| {
        const words = try gpu.gpa.alloc(u8, K * n * k2 / 16);
        defer gpu.gpa.free(words);
        rng.bytes(words);
        t.* = try input(gpu, words);
        loaded += 1;
        const st = cuda.exl3.strides(K, n, k2, i % 2 != 0);
        w.* = .{ .trellis = t.ptr, .suh = scales.ptr, .svh = scales.ptr, .k = K, .n = @intCast(n), .halves = k2, .codebook = .mul1, .stride_k = st.k, .stride_nb = st.nb, .sk = 2, .wk = 4 };
    }
    var got = try cuda.DeviceBuffer.alloc(gpu.d, 64 * (256 + 128 + 128 + 256) * 2);
    defer got.free();
    var want = try cuda.DeviceBuffer.alloc(gpu.d, got.len);
    defer want.free();
    const x = [4]u64{ xs[0].ptr, xs[1].ptr, xs[2].ptr, xs[0].ptr };
    var cases: usize = 0;
    for ([_]u32{ 4, 8 }) |wk| {
        for (&ws) |*w| {
            w.wk = wk;
            try dense.reserve(s, w.*);
        }
        try dense.reserveSegments(s, ws);
        for ([_]usize{ 1, 8, 16, 32, 64 }) |rows| {
            var outputs: [4]u64 = undefined;
            var offset: usize = 0;
            for (ws, x, widths, &outputs) |w, src, n, *dst| {
                dst.* = got.ptr + offset;
                try dense.decode(s, w, src, .bf16, rows, want.ptr + offset, .bf16);
                offset += rows * n * 2;
            }
            try check.expect(try dense.decodeSegments(s, ws, x, outputs, rows), "x3seg dispatch", .{});
            try s.synchronize();
            var a = got;
            var b = want;
            a.len = offset;
            b.len = offset;
            try same(gpu, "x3seg BF16 outputs", a, b);
            cases += 1;
        }
    }
    check.pass("x3seg {d}/{d} byte-equal: K2=8/10/12, 4/8 warps, M=1/8/16/32/64", .{ cases, 10 });
}

fn gateNorm(gpu: check.Gpu, s: cuda.Stream, ops: *const ink.ops.Kernels, lm: *const ink.loop_math_cuda.Kernels, rng: std.Random) !void {
    const H = 2304;
    const rows = 128;
    const eps: f32 = 1e-6;
    const hidden = try gpu.gpa.alloc(f32, rows * H);
    defer gpu.gpa.free(hidden);
    for (hidden) |*v| v.* = rng.float(f32) - 0.5;
    var state = try input(gpu, hidden);
    defer state.free();
    for (hidden) |*v| v.* = rng.float(f32) - 0.5;
    var message = try input(gpu, hidden);
    defer message.free();
    const controller = try gpu.gpa.alloc(u16, 3 * H * 64 + H);
    defer gpu.gpa.free(controller);
    for (controller) |*v| v.* = bf(rng.float(f32) * 0.2 - 0.1);
    var weights = try input(gpu, controller);
    defer weights.free();
    var zeta = try cuda.DeviceBuffer.alloc(gpu.d, rows * 64 * 2);
    defer zeta.free();
    var raw = try cuda.DeviceBuffer.alloc(gpu.d, rows * H * 4);
    defer raw.free();
    var want = try cuda.DeviceBuffer.alloc(gpu.d, rows * H * 2);
    defer want.free();
    var got = try cuda.DeviceBuffer.alloc(gpu.d, want.len);
    defer got.free();
    var values = try cuda.DeviceBuffer.alloc(gpu.d, rows * H * 4);
    defer values.free();
    const down = weights.ptr;
    const forget = down + H * 64 * 2;
    const gain = forget + H * 64 * 2;
    const norm = gain + H * 64 * 2;
    for ([_]usize{ 1, 16, 17, 64, rows }) |r| {
        try ink.loop_math_cuda.gate(lm, s, state.ptr, message.ptr, down, forget, gain, zeta.ptr, 0, raw.ptr, r, H, eps);
        try ink.ops.mix(ops, s, .{ .partial = raw.ptr, .query = 0, .norm = @splat(norm), .out = want.ptr, .n_blocks = 0, .partial_bf16 = 0, .nq = 1, .rows = @intCast(r), .c = H, .eps = eps });
        // Both forms: the one-CTA-a-row kernel and the split up/norm launches (values scratch).
        for ([_]u64{ 0, values.ptr }) |scratch| {
            try ink.loop_math_cuda.gateNorm(lm, s, state.ptr, message.ptr, down, forget, gain, zeta.ptr, norm, got.ptr, r, eps, scratch);
            try s.synchronize();
            var a = got;
            var b = want;
            a.len = r * H * 2;
            b.len = a.len;
            try same(gpu, "gate up plus norm BF16 outputs", a, b);
        }
    }
    check.pass("gate up plus norm 10/10 byte-equal at M=1/16/17/64/128, one-CTA and split", .{});
}

fn sampled(gpu: check.Gpu, s: cuda.Stream, ops: *const ink.ops.Kernels, lm: *const ink.loop_math_cuda.Kernels) !void {
    const V = 8193;
    const H = 128;
    const rows = 4;
    const wide = 120;
    const cap: f32 = 30;
    const weight = try gpu.gpa.alloc(u16, V * H);
    defer gpu.gpa.free(weight);
    @memset(weight, 0);
    for (0..80) |i| weight[(V - 1 - 97 * i) * H] = bf(8 - @as(f32, @floatFromInt(i / 2)) * 0.125);
    var x_words: [wide * H]u16 = @splat(0);
    x_words[0] = bf(1);
    x_words[H] = bf(128); // capped ties
    x_words[3 * H] = bf(-1); // overflow at the top-k boundary
    for (1..wide / rows) |i| @memcpy(x_words[i * rows * H ..][0 .. rows * H], x_words[0 .. rows * H]);
    var x = try input(gpu, x_words[0..]);
    defer x.free();
    var w = try input(gpu, weight);
    defer w.free();
    var head = try ink.lazy_head.Head.init(gpu.gpa, gpu.d, s, w.ptr, V, H, cap);
    defer head.deinit();
    var sample = try cuda.Module.load(gpu.d, cuda.kernels.sample);
    defer sample.unload();
    const draws = try cuda.sample.Draws.resolve(sample);
    var logits = try cuda.DeviceBuffer.alloc(gpu.d, wide * V * 4);
    defer logits.free();
    var dense = try cuda.DeviceBuffer.alloc(gpu.d, rows * V * 2);
    defer dense.free();
    var lazy = try cuda.DeviceBuffer.alloc(gpu.d, dense.len);
    defer lazy.free();
    var a = try cuda.DeviceBuffer.alloc(gpu.d, rows * 4);
    defer a.free();
    var b = try cuda.DeviceBuffer.alloc(gpu.d, rows * 4);
    defer b.free();
    var rule = try cuda.DeviceBuffer.alloc(gpu.d, @sizeOf(cuda.sample.Rule));
    defer rule.free();
    const positions = [_]i32{ 73, 0, 0, 0 };
    var meta = try input(gpu, positions[0..]);
    defer meta.free();
    try ink.ops.rowdot(ops, s, x.ptr, w.ptr, logits.ptr, rows, V, H, false, false);
    try ink.loop_math_cuda.roundBf16(lm, s, logits.ptr, logits.ptr, rows * V);
    try ink.ops.softcap(ops, s, logits.ptr, rows * V, cap);
    try ink.ops.tobf(ops, s, logits.ptr, rows, V, V, dense.ptr, V, 0, V);
    for ([_]u8{ 2, 20, 64 }) |k| {
        try head.forward(s, x.ptr, w.ptr, rows, logits.ptr, k);
        try ink.ops.tobf(ops, s, logits.ptr, rows, V, V, lazy.ptr, V, 0, V);
        try s.synchronize();
        const sparse = try check.download(gpu, lazy);
        defer gpu.gpa.free(sparse);
        const minus_inf = [2]u8{ 0x80, 0xff };
        try check.expect(std.mem.eql(u8, sparse[0..2], &minus_inf), "clear top-k leaves a sparse row", .{});
        try check.expect(!std.mem.eql(u8, sparse[4 * V ..][0..2], &minus_inf), "overflowing tie restores the dense row", .{});
        for (0..32) |seed| {
            const r: cuda.sample.Rule = .{ .seed = seed, .inv_t = 1, .top_p = 0.95, .near = 12, .min_log = -std.math.inf(f32), .top_k = k };
            try rule.upload(0, std.mem.asBytes(&r));
            try draws.draw(s, dense.ptr, V, rule.ptr, meta.ptr, 0, a.ptr, rows, null, null);
            try draws.draw(s, lazy.ptr, V, rule.ptr, meta.ptr, 0, b.ptr, rows, null, null);
            try s.synchronize();
            try same(gpu, "certified sampled tokens", a, b);
        }
    }
    check.pass("sampled head 384/384 identical draws at T=1, top_p=0.95, top_k=2/20/64", .{});

    try ink.ops.rowdot(ops, s, x.ptr, w.ptr, logits.ptr, rows, V, H, false, false);
    try ink.loop_math_cuda.roundBf16(lm, s, logits.ptr, logits.ptr, rows * V);
    try ink.ops.softcap(ops, s, logits.ptr, rows * V, cap);
    try ink.ops.top1(ops, s, logits.ptr, rows, V, V, 0, a.ptr, b.ptr);
    var got = try cuda.DeviceBuffer.alloc(gpu.d, wide * 8);
    defer got.free();
    try head.forward(s, x.ptr, w.ptr, wide, logits.ptr, 1);
    try ink.ops.top1(ops, s, logits.ptr, wide, V, V, 0, got.ptr, got.ptr + wide * 4);
    try s.synchronize();
    const values = try check.download(gpu, got);
    defer gpu.gpa.free(values);
    for ([_]cuda.DeviceBuffer{ a, b }, 0..) |buf, i| {
        const want = try check.download(gpu, buf);
        defer gpu.gpa.free(want);
        for (0..wide / rows) |j| {
            const start = i * wide * 4 + j * rows * 4;
            try check.sameBytes("120-row certified greedy head", values[start..][0 .. rows * 4], want);
        }
    }
    check.pass("certified greedy head {d}/{d} winner ids and scores byte-equal to scalar", .{ wide, wide });
}
