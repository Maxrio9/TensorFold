//! Inkling 2's CUDA kernels under the contract: attention, glue, experts and tower, each with controls.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const g = @import("core").contract.gates;
const Radix = @import("contract_inkling2_ops_ref.zig").Checked(@import("contract_inkling2_radix.zig").Check);

/// Every registration, on the heap: the gates hold pointers to them.
pub const Set = struct {
    gpa: std.mem.Allocator,
    attn: @import("contract_inkling2_attn.zig").Set = .{},
    ops: @import("contract_inkling2_ops.zig").Set = .{},
    experts: @import("contract_inkling2_experts.zig").Set = .{},
    dspark: @import("contract_inkling2_dspark.zig").Set = .{},
    loop_math: @import("contract_inkling2_loop_math_extra.zig").Set = .{},
    sample_mod: ?cuda.Module = null,
    draws: cuda.sample.Draws = undefined,
    radix: Radix = undefined,
    radix_control: Radix = undefined,

    /// The set, its kernels appended to `list`.
    pub fn init(gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        set.* = .{ .gpa = gpu.gpa };
        try set.attn.init(gpu, s, a, list);
        errdefer set.attn.deinit();
        try set.ops.init(gpu, s, a, list);
        errdefer set.ops.deinit();
        try set.experts.init(gpu, s, a, list);
        errdefer set.experts.deinit();
        try set.loop_math.init(gpu, s, a, list);
        errdefer set.loop_math.deinit();
        try set.dspark.init(gpu, s, a, list);
        errdefer set.dspark.deinit();
        set.sample_mod = try cuda.Module.load(gpu.d, cuda.kernels.sample);
        errdefer set.sample_mod.?.unload();
        set.draws = try cuda.sample.Draws.resolve(set.sample_mod.?);
        if (set.draws.topk_radix16_fn != null) {
            set.radix = .{ .rig = .{ .gpu = gpu, .s = s }, .k = .{ .draws = &set.draws } };
            set.radix_control = .{ .rig = .{ .gpu = gpu, .s = s }, .k = .{ .draws = &set.draws, .fault = true } };
            try list.append(a, set.radix.kernel());
            try list.append(a, set.radix_control.kernel());
        }
        return set;
    }

    pub fn deinit(set: *Set) void {
        if (set.sample_mod) |*mod| {
            if (set.draws.topk_radix16_fn != null) {
                set.radix.deinit();
                set.radix_control.deinit();
            }
            mod.unload();
        }
        set.dspark.deinit();
        set.loop_math.deinit();
        set.experts.deinit();
        set.ops.deinit();
        set.attn.deinit();
        set.gpa.destroy(set);
    }
};
