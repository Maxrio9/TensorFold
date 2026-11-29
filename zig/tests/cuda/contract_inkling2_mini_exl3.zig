//! Compare Mini's capped, mixed-bit expert launches with the original grouped traversal.
const std = @import("std");
const cuda = @import("cuda");
const ink = @import("inkling2");
const check = @import("check.zig");

const experts = 128;
const hidden = 2304;
const inter = 1152;
const slots = 8;
const widths = [3]i32{ 6, 7, 8 };
const ex = cuda.exl3_experts;

fn fill(gpu: check.Gpu, bytes: []const u8) !cuda.DeviceBuffer {
    var b = try cuda.DeviceBuffer.alloc(gpu.d, bytes.len);
    errdefer b.free();
    try b.upload(0, bytes);
    return b;
}

pub fn run(gpu: check.Gpu) !void {
    try runChecks(gpu, false);
}

pub fn repeat(gpu: check.Gpu) !void {
    try runChecks(gpu, true);
}

fn runChecks(gpu: check.Gpu, repeat_only: bool) !void {
    const a = gpu.gpa;
    var s = try cuda.Stream.init(gpu.d, true);
    defer s.deinit();
    var k = try ink.loop_exl3_experts.Kernels.load(gpu.d);
    defer k.unload();

    var prng = std.Random.DefaultPrng.init(7513);
    const random = prng.random();
    var words: [3][widths.len]cuda.DeviceBuffer = undefined;
    var loaded: usize = 0;
    defer for (0..loaded) |i| words[i / widths.len][i % widths.len].free();
    for (&words) |*projection| {
        for (projection, widths) |*b, half_bits| {
            const bytes = try a.alloc(u8, hidden * inter * @as(usize, @intCast(half_bits)) / 16);
            defer a.free(bytes);
            random.bytes(bytes);
            b.* = try fill(gpu, bytes);
            loaded += 1;
        }
    }

    var ptr_table: [3][experts]u64 = undefined;
    var half_table: [3][experts]i32 = undefined;
    for (&ptr_table, &half_table, &words, 0..) |*p, *h, w, m| {
        for (p, h, 0..) |*ptr, *bits, e| {
            const index = (e + m) % widths.len;
            ptr.* = w[index].ptr;
            bits.* = widths[index];
        }
    }
    var ptrs = try fill(gpu, std.mem.asBytes(&ptr_table));
    defer ptrs.free();
    var halves = try fill(gpu, std.mem.asBytes(&half_table));
    defer halves.free();

    const scales = try a.alloc(f16, experts * hidden);
    defer a.free(scales);
    @memset(scales, 0.25);
    var scale = try fill(gpu, std.mem.sliceAsBytes(scales));
    defer scale.free();
    const caps: ink.loop_exl3_experts.Caps = .{ .gate = 4, .up = 25 };
    const l: ex.Layer = .{
        .gate = ptrs.ptr,
        .up = ptrs.ptr + experts * 8,
        .down = ptrs.ptr + 2 * experts * 8,
        .gate_k2 = halves.ptr,
        .up_k2 = halves.ptr + experts * 4,
        .down_k2 = halves.ptr + 2 * experts * 4,
        .suh_g = scale.ptr,
        .suh_u = scale.ptr,
        .svh_g = scale.ptr,
        .svh_u = scale.ptr,
        .suh_d = scale.ptr,
        .svh_d = scale.ptr,
        .experts = experts,
        .dims = hidden,
        .width = inter,
        .codebook = .mul1,
        .act_mode = 3,
        .caps = .{ caps.gate, caps.up },
    };

    if (repeat_only) {
        for ([_]usize{ 257, 2048 }) |rows| {
            try compare(gpu, s, &k, l, caps, random, rows, .{ .lo = 6, .hi = 8 }, true);
        }
        return;
    }
    if (k.batch) |batch| k.main.prefill_128 = try batch.function("tf_exl3_grouped_prefill_128_2");
    for ([_]usize{ 1, 4, 8, 17, 32, 64, 128, 512, 1025, 2048 }) |rows| {
        try compare(gpu, s, &k, l, caps, random, rows, .{ .lo = 6, .hi = 8 }, false);
    }
    for (&ptr_table, &half_table, &words) |*p, *h, w| {
        @memset(p, w[2].ptr);
        @memset(h, 8);
    }
    try ptrs.upload(0, std.mem.asBytes(&ptr_table));
    try halves.upload(0, std.mem.asBytes(&half_table));
    for ([_]usize{ 1, 4, 8, 17, 32, 64, 128 }) |rows|
        try compare(gpu, s, &k, l, caps, random, rows, .{ .lo = 8, .hi = 8 }, false);
}

fn compare(gpu: check.Gpu, s: cuda.Stream, k: *const ink.loop_exl3_experts.Kernels, l: ex.Layer, caps: ink.loop_exl3_experts.Caps, random: std.Random, rows: usize, bits: ink.loop_exl3_experts.Bits, repeat_only: bool) !void {
    const a = gpu.gpa;
    const inputs = try a.alloc(f16, rows * hidden);
    defer a.free(inputs);
    for (inputs) |*x| x.* = @floatCast((random.float(f32) - 0.5) * 0.125);
    var x = try fill(gpu, std.mem.sliceAsBytes(inputs));
    defer x.free();
    const picks = try a.alloc(i32, rows * slots);
    defer a.free(picks);
    const weights = try a.alloc(f32, picks.len);
    defer a.free(weights);
    @memset(weights, 1.0 / @as(f32, slots));
    const fused = k.moe_fused != null and rows <= ink.loop_exl3_experts.fused.max_rows;
    // The 128-row fused case fills eight 16-member tiles of each active expert.
    for (picks, 0..) |*e, i| e.* = @intCast(if (fused and rows == 128) i % slots else (i / slots + i % slots) % experts);
    if (rows == 2048) picks[0] = 8; // 127- and 129-member experts straddle the 128-row item boundary.
    if (repeat_only) {
        picks[3] = experts;
        @memset(picks[slots..][0..slots], experts);
    }
    var pick = try fill(gpu, std.mem.sliceAsBytes(picks));
    defer pick.free();
    var weight = try fill(gpu, std.mem.sliceAsBytes(weights));
    defer weight.free();
    const capacity = if (fused) ink.loop_exl3_experts.fused.max_rows else rows;
    var buf = try cuda.DeviceBuffer.alloc(gpu.d, try ink.loop_exl3_experts.scratchBytes(l, capacity, slots));
    defer buf.free();
    var sc = try ex.scratch(buf.ptr, l, capacity, slots);
    var want = try cuda.DeviceBuffer.alloc(gpu.d, rows * hidden * 4);
    defer want.free();
    var got = try cuda.DeviceBuffer.alloc(gpu.d, want.len);
    defer got.free();
    if (repeat_only) {
        try ink.loop_exl3_experts.run(k, s, l, caps, bits, x.ptr, hidden, .f16, pick.ptr, weight.ptr, rows, want.ptr, sc, false);
    } else {
        try k.main.run(s, l, x.ptr, hidden, .f16, pick.ptr, weight.ptr, rows, want.ptr, sc);
    }
    try ink.loop_exl3_experts.run(k, s, l, caps, bits, x.ptr, hidden, .f16, pick.ptr, weight.ptr, rows, got.ptr, sc, false);
    try s.synchronize();
    const wr = try a.alloc(f32, rows * hidden);
    defer a.free(wr);
    const gr = try a.alloc(f32, rows * hidden);
    defer a.free(gr);
    try want.download(0, std.mem.sliceAsBytes(wr));
    try got.download(0, std.mem.sliceAsBytes(gr));
    if (repeat_only) {
        for (0..5) |rep| {
            try check.sameBytes("Mini grouped EXL3 repeat", std.mem.sliceAsBytes(gr), std.mem.sliceAsBytes(wr));
            if (rep == 4) break;
            // Poison the output and both omitted slots before executing the same plan again.
            try got.fill32(0x7fc00000, s.handle);
            const dst: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = sc.y, .len = rows * slots * hidden * 4 };
            try dst.fill32(0x7fc00000, s.handle);
            try ink.loop_exl3_experts.run(k, s, l, caps, bits, x.ptr, hidden, .f16, pick.ptr, weight.ptr, rows, got.ptr, sc, false);
            try s.synchronize();
            try got.download(0, std.mem.sliceAsBytes(gr));
        }
        for (wr) |value| try check.expect(std.math.isFinite(value), "Mini grouped EXL3 repeat: nonfinite result", .{});
        if (k.gm) |gm| if (gm.combine != null) try checkCombine(gpu, sc.y, picks, wr);
        check.pass("Mini grouped EXL3 rows={d}: six runs byte-identical", .{rows});
        return;
    }
    if (rows <= 128) {
        try check.sameBytes("x3ld vs tf_exl3_grouped_2", std.mem.sliceAsBytes(gr), std.mem.sliceAsBytes(wr));
        check.pass("x3ld byte-equal rows={d}, K2={d}..{d}", .{ rows, bits.lo, bits.hi });
        if (fused) {
            try ink.loop_exl3_experts.fused.prepare(gpu.d, s, l, &sc);
            var graph = capture: {
                try cuda.graph.beginCapture(s, .thread_local);
                errdefer if (cuda.graph.endCapture(s)) |g| {
                    var doomed = g;
                    doomed.deinit();
                } else |_| {};
                const launched = try k.moe_fused.?.run(s, l, x.ptr, hidden, .f16, pick.ptr, weight.ptr, rows, got.ptr, sc);
                try check.expect(launched, "Mini fused MoE accepts this shape", .{});
                break :capture try cuda.graph.endCapture(s);
            };
            defer graph.deinit();
            try check.expect(try graph.nodeCount() == 2, "Mini fused MoE captures two nodes", .{});
            var exec = try graph.instantiate();
            defer exec.deinit();
            for (0..5) |_| {
                try exec.launchOn(s);
                try s.synchronize();
                try got.download(0, std.mem.sliceAsBytes(gr));
                try check.sameBytes("fused vs x3ld", std.mem.sliceAsBytes(gr), std.mem.sliceAsBytes(wr));
            }
            @memset(picks[0..slots], experts);
            try pick.upload(0, std.mem.sliceAsBytes(picks));
            @memset(wr[0..hidden], 0);
            try exec.launchOn(s);
            try s.synchronize();
            try got.download(0, std.mem.sliceAsBytes(gr));
            try check.sameBytes("fused sentinel row", std.mem.sliceAsBytes(gr), std.mem.sliceAsBytes(wr));
            check.pass("fused MoE byte-equal on five graph replays and an all-sentinel row, rows={d}", .{rows});
        }
        if (rows == 8 and k.main.live_combine != null) {
            @memset(picks[slots..], experts);
            @memset(weights[slots..], std.math.nan(f32));
            try pick.upload(0, std.mem.sliceAsBytes(picks));
            try weight.upload(0, std.mem.sliceAsBytes(weights));
            try ink.loop_exl3_experts.run(k, s, l, caps, bits, x.ptr, hidden, .f16, pick.ptr, weight.ptr, rows, got.ptr, sc, true);
            try s.synchronize();
            try got.download(0, std.mem.sliceAsBytes(gr));
            try check.sameBytes("live row beside phantom rows", std.mem.sliceAsBytes(gr[0..hidden]), std.mem.sliceAsBytes(wr[0..hidden]));
            try check.expect(std.mem.allEqual(f32, gr[hidden..], 0.0), "phantom expert rows must produce zero", .{});
            check.pass("no-assignment expert: live row byte-equal, seven phantom rows zero", .{});
        }
        return;
    }
    var max_err: f32 = 0;
    var max_out: f32 = 0;
    for (wr, gr) |w, g| {
        try check.expect(std.math.isFinite(w) and std.math.isFinite(g), "Mini grouped EXL3: nonfinite output", .{});
        max_err = @max(max_err, @abs(w - g));
        max_out = @max(max_out, @abs(w));
    }
    try check.expect(max_out > 0 and max_err <= max_out * 0.00001, "Mini grouped EXL3 rows={d}: max error {e} for {e} output", .{ rows, max_err, max_out });
    check.pass("Mini grouped EXL3 rows={d}, 128 experts, top-8, halves 6/7/8, max error {e}", .{ rows, max_err });
}

fn checkCombine(gpu: check.Gpu, ptr: u64, picks: []const i32, result: []const f32) !void {
    const tile = 128;
    const partial = try gpu.gpa.alloc(f32, picks.len * hidden);
    defer gpu.gpa.free(partial);
    const buffer: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = ptr, .len = partial.len * 4 };
    try buffer.download(0, std.mem.sliceAsBytes(partial));
    for (result, 0..) |value, i| {
        const row = i / hidden;
        const col = i % hidden;
        var exact: f64 = 0;
        var magnitude: f64 = 0;
        for (0..slots) |slot| {
            const pair = row * slots + slot;
            if (picks[pair] == experts) continue;
            const term: f64 = partial[(col / tile * picks.len + pair) * tile + col % tile];
            exact += term;
            magnitude += @abs(term);
        }
        // Seven FP32 additions give an absolute error below 8 * 2^-24 times the sum of magnitudes.
        try check.expect(@abs(@as(f64, value) - exact) <= magnitude * 0x1p-21, "Mini grouped EXL3 sum differs from FP64 at row={d}, col={d}", .{ row, col });
    }
    check.pass("Mini grouped EXL3 combine within FP64 bound for {d} values", .{result.len});
}
