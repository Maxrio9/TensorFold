//! Isolated graph timings on Mini's actual checkpoint tensors.
const std = @import("std");
const cuda = @import("cuda");
const ink = @import("inkling2");
const check = @import("check.zig");

const n_layers = 4;
const passes = 16;
const repeats = 7;

pub fn micro(gpu: check.Gpu, model: []const u8) !void {
    const loaded = try ink.native.open(gpu.gpa, gpu.io, gpu.ctx, model, null, .{ .context = 512, .drafts = false, .kv8 = true });
    defer loaded.deinit(loaded.ctx);
    const o = loaded.target;
    if (o.kernels.moe.exl3.moe_fused == null) return error.NoFusedMoe;
    var prng = std.Random.DefaultPrng.init(0xe318);
    const random = prng.random();
    const dtype = cuda.exl3.DType.bf16;
    const h = o.weights.c.text.hidden;
    const top = o.weights.c.text.topk;
    const a = gpu.gpa;
    const input = try a.alloc(u16, 128 * @as(usize, h));
    defer a.free(input);
    for (input) |*x| {
        const v: u32 = @bitCast((random.float(f32) - 0.5) * 0.125);
        x.* = @truncate(v >> 16);
    }
    try o.model.upload(o.stream, o.model.s.normalized, std.mem.sliceAsBytes(input));
    const picks = try a.alloc(i32, 128 * @as(usize, top));
    defer a.free(picks);
    const wts = try a.alloc(f32, picks.len);
    defer a.free(wts);
    const caps: ink.loop_exl3_experts.Caps = .{ .gate = o.weights.c.text.gate_cap, .up = o.weights.c.text.up_cap };
    for ([_]usize{ 8, 128 }) |rows| {
        const slots = rows * top;
        const distinct: usize = switch (rows) {
            8 => 32,
            else => 128,
        };
        var active: [128]bool = @splat(false);
        for (picks[0..slots], wts[0..slots], 0..) |*p, *w, i| {
            const e = (i / top * 5 + i % top * 7) % distinct;
            active[e] = true;
            p.* = @intCast(e);
            w.* = @as(f32, @floatFromInt(i % top + 1)) / 36;
        }
        try o.model.upload(o.stream, o.model.s.route_pick, std.mem.sliceAsBytes(picks[0..slots]));
        try o.model.upload(o.stream, o.model.s.route_weights, std.mem.sliceAsBytes(wts[0..slots]));
        try o.stream.synchronize();
        var base: [n_layers]cuda.graph.Exec = undefined;
        var cand: [n_layers]cuda.graph.Exec = undefined;
        var base_count: usize = 0;
        var cand_count: usize = 0;
        defer for (base[0..base_count]) |*g| g.deinit();
        defer for (cand[0..cand_count]) |*g| g.deinit();
        var bytes: usize = 0;
        for (o.weights.layers[0..n_layers], 0..) |layer, i| {
            const e = layer.experts.exl3;
            bytes += try routedBytes(gpu.d, e.layer, &active);
            const k = &o.kernels.moe.exl3;
            const sc = o.model.s.exl3_scratch.?;
            const x = o.model.s.normalized;
            const pick = o.model.s.route_pick;
            const weight = o.model.s.route_weights;
            const out = o.model.s.moe_out;

            try cuda.graph.beginCapture(o.stream, .thread_local);
            try ink.loop_exl3_experts.run(k, o.stream, e.layer, caps, e.bits, x, h, dtype, pick, weight, rows, out, sc, false);
            base[i] = try finish(o.stream);
            base_count += 1;
            try cuda.graph.beginCapture(o.stream, .thread_local);
            try ink.loop_exl3_experts.runDecode(k, o.stream, e.layer, caps, e.bits, x, h, dtype, pick, weight, rows, out, sc, true);
            cand[i] = try finish(o.stream);
            cand_count += 1;
        }
        std.debug.print("T4 routed rows={d} distinct={d} trellis_bytes_per_layer={d}\n", .{
            rows, std.mem.count(bool, &active, &.{true}), bytes / n_layers,
        });
        try measure(gpu.d, o.stream, "routed", rows, &base, &cand);
    }
}

fn routedBytes(d: *const cuda.Driver, l: cuda.exl3_experts.Layer, active: []const bool) !usize {
    var bytes: usize = 0;
    for ([_]u64{ l.gate_k2, l.up_k2, l.down_k2 }) |ptr| {
        const source: cuda.DeviceBuffer = .{ .d = d, .ptr = ptr, .len = active.len * 4 };
        var values: [128]u32 = undefined;
        try source.download(0, std.mem.asBytes(&values));
        for (active, values) |on, k2| {
            if (on) bytes += l.dims * l.width * k2 / 16;
        }
    }
    return bytes;
}

fn finish(s: cuda.Stream) !cuda.graph.Exec {
    var graph = try cuda.graph.endCapture(s);
    defer graph.deinit();
    return graph.instantiate();
}

fn measure(d: *const cuda.Driver, s: cuda.Stream, name: []const u8, rows: usize, base: []const cuda.graph.Exec, cand: []const cuda.graph.Exec) !void {
    var start = try cuda.Event.init(d, true);
    defer start.deinit();
    var end = try cuda.Event.init(d, true);
    defer end.deinit();
    var before: [repeats]f32 = undefined;
    var after: [repeats]f32 = undefined;
    for (base, cand) |b, c| {
        try b.launchOn(s);
        try c.launchOn(s);
    }
    for (0..repeats) |i| {
        before[i] = try time(s, start, end, base);
        after[i] = try time(s, start, end, cand);
    }
    std.mem.sort(f32, &before, {}, comptime std.sort.asc(f32));
    std.mem.sort(f32, &after, {}, comptime std.sort.asc(f32));
    std.debug.print("T4 {s} rows={d} GPU event us/visit baseline={d:.3} candidate={d:.3} runs={any}/{any}\n", .{
        name, rows, before[repeats / 2], after[repeats / 2], before, after,
    });
}

fn time(s: cuda.Stream, start: cuda.Event, end: cuda.Event, graphs: []const cuda.graph.Exec) !f32 {
    try start.record(s);
    for (0..passes) |_| for (graphs) |g| try g.launchOn(s);
    try end.record(s);
    try end.synchronize();
    return (try cuda.Event.elapsedMs(start, end)) * (1000.0 / @as(f32, passes * n_layers));
}
