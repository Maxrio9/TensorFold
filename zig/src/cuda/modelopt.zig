//! ModelOpt weight layout used by Inkling’s mixed and FP8 draft projections.
const std = @import("std");
const qmmf = @import("qmmf.zig");

pub fn padded(n: usize) usize {
    return (n + 127) / 128 * 128;
}

pub fn fp8Weight(codes: u64, scale: f32, n: usize, k: usize) qmmf.Weight {
    return .{ .mode = .fp8, .codes = codes, .scales = 0, .scale = scale, .n = @intCast(n), .k = @intCast(k), .npad = @intCast(padded(n)) };
}

/// The lane matmul's view of a packed bf16 projection.
pub fn bf16Weight(w: u64, n: usize, k: usize) qmmf.Weight {
    return .{ .mode = .bf16, .codes = w, .scales = 0, .n = @intCast(n), .k = @intCast(k), .npad = @intCast(padded(n)) };
}

test "lane views carry their mode, padded rows and scale" {
    const f = fp8Weight(1, 0.5, 10304, 2688);
    try std.testing.expect(f.mode == .fp8 and f.npad == 10368 and f.scale == 0.5);
    const b = bf16Weight(1, 256, 2688);
    try std.testing.expect(b.mode == .bf16 and b.npad == 256 and b.scale == 1.0);
}
