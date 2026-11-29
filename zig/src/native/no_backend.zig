//! A checkpoint type absent from the native backend registry.
const std = @import("std");

pub fn message(a: std.mem.Allocator, model_type: []const u8) ![]const u8 {
    return std.fmt.allocPrint(a, "unsupported model: {s}; this TensorFold build serves Inkling 2 Mini (inkling2_loop)", .{model_type});
}
