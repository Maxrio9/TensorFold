//! Resource records for the experimental fused Mini EXL3 decode MoE image (nvcc 13.4).
const CudaRecord = @import("registry.zig").CudaRecord;
const Usage = @import("limits.zig").Usage;

fn u(regs: u32, static: u32) Usage {
    return .{ .regs = regs, .static = static, .bound = 128 };
}

pub const cuda = [_]CudaRecord{
    .{
        .launch = .{ .name = "Mini EXL3 fused MoE gate/up", .symbol = "tf_ink2_exl3_moe_a", .image = "inkling2_exl3_moe", .threads = 128 },
        .usage = .{ u(157, 37408), u(158, 37408), u(158, 37408), u(177, 37408), u(177, 37408) },
        .later_pending = true,
    },
    .{
        .launch = .{ .name = "Mini EXL3 fused MoE down", .symbol = "tf_ink2_exl3_moe_b", .image = "inkling2_exl3_moe", .threads = 128 },
        .usage = .{ u(151, 37392), u(151, 37392), u(151, 37392), u(175, 37392), u(175, 37392) },
        .later_pending = true,
    },
};
