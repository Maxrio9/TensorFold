//! nvcc 13.0 resources from the five-SM audit; other compiler selections remain unchanged.
const std = @import("std");
const r = @import("../registry.zig");
pub const records = [_]r.Override{
    .{ .name = "act_rows tf_gelu_erf_rows", .usage = .{ .{ .regs = 29, .static = 0, .bound = 256 }, .{ .regs = 30, .static = 0, .bound = 256 }, .{ .regs = 30, .static = 0, .bound = 256 }, .{ .regs = 32, .static = 0, .bound = 256 }, .{ .regs = 32, .static = 0, .bound = 256 } } },
    .{ .name = "act_rows tf_gelu_erf_rows, 16 rows or fewer", .usage = .{ .{ .regs = 29, .static = 0, .bound = 256 }, .{ .regs = 30, .static = 0, .bound = 256 }, .{ .regs = 30, .static = 0, .bound = 256 }, .{ .regs = 32, .static = 0, .bound = 256 }, .{ .regs = 32, .static = 0, .bound = 256 } } },
};

pub fn lookup(name: []const u8) ?[5]@import("../limits.zig").Usage {
    for (records) |rec| if (std.mem.eql(u8, name, rec.name)) return rec.usage;
    return null;
}

test "main 13.0 receipts: unique registered launches and all measured usages fit" {
    const t = std.testing;
    for (records, 0..) |rec, i| {
        for (records[0..i]) |previous| try t.expect(!std.mem.eql(u8, rec.name, previous.name));
        var named: ?r.CudaRecord = null;
        for (r.all_cuda) |entry| if (std.mem.eql(u8, entry.launch.name, rec.name)) {
            named = entry;
            break;
        };
        var entry = named orelse return error.UnregisteredReceipt;
        try t.expectEqualDeep(rec.usage, r.usageFor(entry, .{ .major = 13, .minor = 0 }));
        entry.usage = rec.usage;
        try t.expectEqual(@as(usize, 0), try r.checkCuda(t.allocator, &.{entry}, true));
    }
    try t.expect(lookup("not a registered launch") == null);
}
