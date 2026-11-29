//! Inkling 2 Mini Metal suites and the lifetimes of their contract probes.
const std = @import("std");
const mtl = @import("metal");
const g = @import("core").contract.gates;

pub const Suites = struct {
    attention: @import("metal_inkling2_attention.zig").Suite,
    glue: @import("metal_inkling2_glue.zig").Suite,
    experts: @import("metal_inkling2_experts.zig").Suite,
    loop: @import("metal_inkling2_loop.zig").Suite,
    runtime: @import("metal_inkling2_runtime.zig").Suite,
    dspark: @import("metal_inkling2_dspark.zig").Suite,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !Suites {
        var s = Suites{
            .attention = .{ .a = a, .device = device, .queue = queue, .kernels = kernels },
            .glue = .{ .a = a, .device = device, .queue = queue, .kernels = kernels },
            .experts = .{ .a = a, .device = device, .queue = queue, .kernels = kernels },
            .loop = .{ .a = a, .device = device, .queue = queue, .kernels = kernels },
            .runtime = .{ .a = a, .device = device, .queue = queue, .kernels = kernels },
            .dspark = .{ .a = a, .device = device, .queue = queue, .kernels = kernels },
        };
        errdefer s.deinit();
        try s.attention.collect(only);
        try s.glue.collect(only);
        try s.experts.collect(only);
        try s.loop.collect(only);
        try s.runtime.collect(only);
        try s.dspark.collect(only);
        return s;
    }

    pub fn deinit(s: *Suites) void {
        s.attention.deinit();
        s.glue.deinit();
        s.experts.deinit();
        s.loop.deinit();
        s.runtime.deinit();
        s.dspark.deinit();
    }
};

pub fn main(init: std.process.Init) !u8 {
    const a = init.gpa;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(a);
    var suites = try Suites.create(a, device, queue, &kernels, null);
    defer suites.deinit();

    var tally: g.Tally = .{};
    try g.runAll(a, kernels.items, 0x6b63, &tally);
    std.debug.print("SUMMARY Inkling 2 Mini Metal: {d}/{d} kernels passed, {d}/{d} controls caught, {d} problems\n", .{
        tally.passed, tally.kernels, tally.caught, tally.controls, tally.problems(),
    });
    return if (tally.kernels > 0 and tally.problems() == 0) 0 else 1;
}
