//! Track 1 launch resources measured with nvcc 13.4.92; earlier compiler receipts are pending.
const registry = @import("registry.zig");
const limits = @import("limits.zig");

fn usage(regs: [limits.sms.len]u32, shared: u32, bound: u32) [limits.sms.len]limits.Usage {
    var out: [limits.sms.len]limits.Usage = undefined;
    for (&out, regs) |*u, r| u.* = .{ .regs = r, .static = shared, .bound = bound };
    return out;
}
fn record(comptime symbol: []const u8, image: []const u8, threads: u32, bound: u32, regs: [limits.sms.len]u32, shared: u32) registry.CudaRecord {
    return .{ .launch = .{ .name = "inkling2 track1 " ++ symbol, .symbol = symbol, .image = image, .threads = threads, .min_sm = 80 }, .usage = usage(regs, shared, bound), .later_pending = true };
}
pub const cuda = [_]registry.CudaRecord{
    record("tf_topk_slices_radix16", "sample", 256, 256, .{ 47, 47, 47, 48, 48 }, 17656),
    record("tf_ink2_lazy_pack", "inkling2_ops", 256, 256, .{ 18, 18, 18, 18, 18 }, 0),
    record("tf_ink2_lazy_coeff", "inkling2_ops", 256, 256, .{ 30, 28, 34, 38, 38 }, 0),
    record("tf_ink2_lazy_select", "inkling2_ops", 256, 256, .{ 26, 26, 26, 27, 27 }, 0),
    record("tf_ink2_df_map_top", "inkling2_dspark", 256, 0, .{ 8, 8, 8, 10, 10 }, 0),
    record("tf_ink2_df_compare_top", "inkling2_dspark", 32, 0, .{ 10, 10, 10, 14, 14 }, 4),
};
pub const nvcc_134 = blk: {
    var out: [cuda.len]registry.Override = undefined;
    for (cuda, 0..) |r, i| out[i] = .{ .name = r.launch.name, .usage = r.usage };
    break :blk out;
};
