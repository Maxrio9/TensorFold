//! Live gate 5 for the Track 1 launches in the Mini serving images.
const std = @import("std");
const cuda = @import("cuda");
const contract = @import("core").contract;
const check = @import("check.zig");

pub fn run(gpu: check.Gpu) !void {
    const sm: u32 = @intCast(try gpu.ctx.capability());
    const target = contract.limits.target(sm) orelse return error.UnsupportedSm;
    const index = for (contract.limits.sms, 0..) |t, i| {
        if (t.sm == sm) break i;
    } else return error.UnsupportedSm;
    var tested: usize = 0;
    for (@import("core").contract.registry.all_cuda) |record| {
        if (!std.mem.startsWith(u8, record.launch.name, "inkling2 track1 ")) continue;
        const bytes = if (std.mem.eql(u8, record.launch.image, "sample")) cuda.kernels.sample else if (std.mem.eql(u8, record.launch.image, "inkling2_ops")) cuda.kernels.inkling2_ops else if (std.mem.eql(u8, record.launch.image, "inkling2_dspark")) cuda.kernels.inkling2_dspark else return error.UnknownContractImage;
        const release = try contract.cubin.releaseFor(gpu.gpa, bytes, sm);
        const expected = contract.registry.usageFor(record, release)[index];
        var mod = try cuda.Module.load(gpu.d, bytes);
        defer mod.unload();
        const name = try gpu.gpa.dupeSentinel(u8, record.launch.symbol, 0);
        defer gpu.gpa.free(name);
        const f = try mod.function(name);
        const regs: u32 = @intCast(try f.attribute(.num_regs));
        const shared: u32 = @intCast(try f.attribute(.shared_size_bytes));
        const max_threads: u32 = @intCast(try f.attribute(.max_threads_per_block));
        try check.expect(expected.regs != 0 and regs == expected.regs and shared == expected.static and record.launch.threads <= max_threads and shared + record.launch.dynamic <= target.smem_optin, "track1 launch resources for {s}: got regs={d} shared={d} threads={d}; expected regs={d} shared={d}", .{ record.launch.name, regs, shared, max_threads, expected.regs, expected.static });
        std.debug.print("PASS {s} sm_{d}: regs={d} shared={d} max_threads={d}\n", .{ record.launch.name, sm, regs, shared, max_threads });
        tested += 1;
    }
    try check.expect(tested == 6, "track1 launch registry count: {d}", .{tested});
    std.debug.print("TRACK1 RESOURCE CONTRACT {d}/6 launches\n", .{tested});
}
