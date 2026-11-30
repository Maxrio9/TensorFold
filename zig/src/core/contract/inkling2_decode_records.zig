//! Mini decode glue launch records, measured with nvcc 13.4.92.
const registry = @import("registry.zig");

pub const cuda = [_]registry.CudaRecord{
    record("inkling2_attn", "tf_ink2_decode_prep", 32, 0, 0, 0, .{ 78, 78, 78, 72, 72 }),
    record("inkling2_attn", "tf_ink2_decode_prep_fp8", 32, 0, 0, 0, .{ 80, 80, 80, 64, 64 }),
    record("inkling2_attn", "tf_ink2_decode_attn", 128, 128, 34816, 0, .{ 213, 213, 213, 207, 207 }),
    record("inkling2_attn", "tf_ink2_decode_attn_fp8", 128, 128, 34816, 0, .{ 210, 216, 216, 207, 207 }),
    record("inkling2_attn", "tf_ink2_decode_attn_fp8_prefetch", 128, 128, 0, 51712, .{ 220, 219, 219, 196, 196 }),
    record("inkling2_ops", "tf_ink2_decode_conv", 128, 128, 0, 0, @splat(40)),
    record("inkling2_loop_math", "tf_ink2_decode_gate_down", 256, 256, 264, 0, .{ 19, 20, 20, 40, 40 }),
    record("inkling2_loop_math", "tf_ink2_decode_gate_up_norm", 512, 512, 384, 0, .{ 46, 46, 46, 54, 54 }),
    record("experts", "tf_ink2_plan_live_experts", 1024, 1024, 12672, 0, .{ 32, 40, 40, 32, 32 }),
    record("exl3_experts", "tf_ink2_exl3_combine_live_experts", 256, 256, 4096, 0, .{ 32, 40, 40, 40, 40 }),
};

fn record(comptime image: []const u8, comptime symbol: []const u8, threads: u32, bound: u32, static: u32, dynamic: u32, regs: [5]u32) registry.CudaRecord {
    var r: registry.CudaRecord = .{
        .launch = .{ .name = image ++ " " ++ symbol, .symbol = symbol, .image = image, .threads = threads, .dynamic = dynamic, .opt_in = dynamic != 0, .min_sm = 80 },
        .usage = undefined,
    };
    for (&r.usage, regs) |*u, n| u.* = .{ .regs = n, .static = static, .bound = bound };
    return r;
}
