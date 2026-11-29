//! The CUDA model advertised by the native server.
const api = @import("engine_api");
const Mini = @import("inkling2").native;

pub const registry = .{Mini};
pub const families: []const api.Family = &.{.{ .model_type = Mini.model_type, .formats = Mini.formats }};

test "CUDA advertises only Inkling 2 Mini" {
    const testing = @import("std").testing;
    try testing.expectEqual(@as(usize, 1), families.len);
    try testing.expectEqualStrings("inkling2_loop", families[0].model_type);
    try testing.expectEqualStrings("exl3", families[0].formats[1]);
}
