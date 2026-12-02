//! CUDA image names and qualification flags.
const std = @import("std");

/// Each .cu in zig/kernels/cuda (`src`, else `name`) with the flags its Python extension passes in `extra_cuda_cflags`.
pub const Kernel = struct {
    name: []const u8,
    flags: []const []const u8,
    src: ?[]const u8 = null,
    arch_specific: bool = false,
    min_sm: u32 = 0,
    /// has a TF_NATIVE_FP_DECODE path (common/fp_pairs.cuh), built by -Dnative-fp-decode
    native_fp: bool = false,
};

/// One `-Dsm` entry: the SM number and any suffix given with it ("120", "121a").
pub const Target = struct {
    number: u32,
    suffix: []const u8,

    pub fn parse(raw: []const u8) Target {
        var digits: usize = 0;
        while (digits < raw.len and std.ascii.isDigit(raw[digits])) : (digits += 1) {}
        return .{
            .number = std.fmt.parseInt(u32, raw[0..digits], 10) catch @panic("Invalid CUDA SM target"),
            .suffix = raw[digits..],
        };
    }
};

/// One SASS profile: an SM number, plain or arch-specific (`sm_<n>a`).
pub const Profile = struct { number: u32, arch_specific: bool };

/// The one profile `k`'s image holds for `sm` (`sm_<n>a` for arch-specific kernels from 120), null below `min_sm`.
pub fn profile(k: Kernel, sm: Target) ?Profile {
    if (sm.number < k.min_sm) return null;
    const added = k.arch_specific and sm.number >= 120 and sm.suffix.len == 0;
    return .{ .number = sm.number, .arch_specific = added or std.mem.eql(u8, sm.suffix, "a") };
}

/// `k` as -Dnative-fp-decode builds it: a native_fp unit takes TF_NATIVE_FP_DECODE and sm_<n>a from sm_120 on.
pub fn nativeFp(gpa: std.mem.Allocator, k: Kernel, on: bool) Kernel {
    if (!on or !k.native_fp) return k;
    var out = k;
    out.arch_specific = true;
    out.flags = std.mem.concat(gpa, []const u8, &.{ k.flags, &.{"-DTF_NATIVE_FP_DECODE"} }) catch @panic("OOM");
    return out;
}

/// IEEE division and square root, no contraction or flush: host glue references match bit for bit.
const glue = &[_][]const u8{ "-O3", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true" };

pub const kernels = [_]Kernel{
    .{ .name = "rank_sum", .flags = &.{"-O3"} }, // ours: the rank-order sum of a reduce-scatter (rank_scatter.zig)
    .{ .name = "roce_gather", .src = "roce_gather", .flags = &.{"-O3"} }, // b12x's one-shot RoCE all-gather, any world on a mesh
    .{ .name = "experts", .flags = &.{"-O3"} }, // cuda/experts.py, tensorfold_experts_v7
    .{ .name = "experts_bf16", .flags = &.{"-O3"} }, // ours: grouped bf16 experts on the plan, mma fragment blocks
    .{ .name = "sample", .flags = &.{ "-O3", "--fmad=false", "--ftz=false" } }, // ours: the Metal engine's keyed draws
    .{ .name = "vit", .flags = glue }, // ours: vision towers' LayerNorm, Linear epilogues, activations, unshuffle
    .{ .name = "act_rows", .flags = &.{"-O3"} }, // ours: SwiGLU, output gates, group sums (cuda/act_rows.zig)
    .{ .name = "qmmf", .flags = &.{"-O3"}, .native_fp = true }, // nvfp4/qmmf.cu (FP8G, FP4), tensorfold_nvfp4_v3
    .{ .name = "qmmf_nat8", .src = "qmmf", .flags = &.{ "-O3", "-DTF_QMMF_FP8_NATIVE_ALL" }, .arch_specific = true }, // qmmf.cu with native e4m3x2 widening on FP8/FP8G tiles (MiaAI-Lab patch 0045 adapted)
    .{ .name = "dense_rows", .flags = &.{"-O3"} }, // ours: bf16 rows times weight rows into fp32 (cuda/dense_rows.zig)
    .{ .name = "inkling2_attn", .src = "inkling2/attention", .flags = &.{"-O3"} }, // ours: Inkling 2's relative-bias attention
    .{ .name = "inkling2_pattn", .src = "inkling2/prompt_attention", .flags = &.{"-O3"}, .arch_specific = true }, // ours: Inkling 2's global-layer prompt attention
    .{ .name = "inkling2_ops", .src = "inkling2/ops", .flags = glue }, // ours: Inkling 2's residual mix, convs, router, SwiGLU
    .{ .name = "inkling2_rows", .src = "inkling2/rows", .flags = glue }, // ours: Inkling 2's router row dots on prompt rows
    .{ .name = "inkling2_experts", .src = "inkling2/experts", .flags = &.{ "-O3", "--expt-relaxed-constexpr" } }, // ours: Inkling 2's grouped experts
    .{ .name = "inkling2_exl3_f16acc", .src = "inkling2/exl3_f16acc", .flags = &.{"-O3"}, .min_sm = 80 },
    .{ .name = "inkling2_exl3_batch", .src = "inkling2/exl3_batch", .flags = &.{"-O3"}, .arch_specific = true, .min_sm = 120 },
    .{ .name = "inkling2_exl3_moe", .src = "inkling2/exl3_moe_fused", .flags = &.{ "-O3", "-std=c++20" }, .arch_specific = true, .min_sm = 80 },
    .{ .name = "inkling2_modelopt", .src = "inkling2/modelopt", .flags = &.{ "-O3", "--expt-relaxed-constexpr" } }, // Mini packed experts on BF16 activations
    .{ .name = "inkling2_loop_math", .src = "inkling2/loop_math", .flags = &.{"-O3"} }, // Mini residuals, cross-pass messages, gates and split QKV
    .{ .name = "inkling2_dspark", .src = "inkling2/dspark", .flags = glue },
    .{ .name = "inkling2_vision", .src = "inkling2/vision", .flags = glue }, // ours: Inkling 2's vision tower glue and attention
    .{ .name = "exl3_linear", .flags = &.{ "-O3", "--expt-relaxed-constexpr" } }, // exl3/linear.cu's device code, tensorfold_exl3_linear_v5
    .{ .name = "exl3_experts", .flags = &.{ "-O3", "--expt-relaxed-constexpr" } }, // exl3/experts.cu's device code, tensorfold_exl3_experts
    .{ .name = "exl3_candidate", .flags = &.{ "-O3", "--fmad=false", "--ftz=false" } }, // #806's EXL3 tiles: Dense's candidate
};

pub const torch_flags = [_][]const u8{
    "-D__CUDA_NO_HALF_OPERATORS__",
    "-D__CUDA_NO_HALF_CONVERSIONS__",
    "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-D__CUDA_NO_HALF2_OPERATORS__",
    "--expt-relaxed-constexpr",
    "-std=c++20",
};

test "nativeFp: off or a unit without the path keeps the kernel; on adds the define and sm_<n>a" {
    const p16: Kernel = .{ .name = "p16", .flags = &.{"-O3"}, .native_fp = true };
    const plain: Kernel = .{ .name = "p", .flags = &.{"-O3"} };
    try std.testing.expectEqual(p16, nativeFp(std.testing.allocator, p16, false));
    try std.testing.expectEqual(plain, nativeFp(std.testing.allocator, plain, true));
    const on = nativeFp(std.testing.allocator, p16, true);
    defer std.testing.allocator.free(on.flags);
    try std.testing.expectEqualDeep(@as([]const []const u8, &.{ "-O3", "-DTF_NATIVE_FP_DECODE" }), on.flags);
    try std.testing.expectEqual(Profile{ .number = 121, .arch_specific = true }, profile(on, Target.parse("121")).?);
    try std.testing.expectEqual(Profile{ .number = 86, .arch_specific = false }, profile(on, Target.parse("86")).?);
}

test "profile: arch-specific kernels take sm_<n>a from sm_120 on, others plain, none below min_sm" {
    const ck: Kernel = .{ .name = "ck", .flags = &.{}, .arch_specific = true };
    const plain: Kernel = .{ .name = "p", .flags = &.{}, .min_sm = 80 };
    try std.testing.expectEqual(Profile{ .number = 120, .arch_specific = true }, profile(ck, Target.parse("120")).?);
    try std.testing.expectEqual(Profile{ .number = 121, .arch_specific = true }, profile(ck, Target.parse("121")).?);
    try std.testing.expectEqual(Profile{ .number = 86, .arch_specific = false }, profile(ck, Target.parse("86")).?);
    try std.testing.expectEqual(Profile{ .number = 120, .arch_specific = false }, profile(plain, Target.parse("120")).?);
    try std.testing.expectEqual(@as(?Profile, null), profile(plain, Target.parse("75")));
}

test "qmmf retains its optional native FP decode profile" {
    for (kernels) |k| {
        try std.testing.expectEqual(std.mem.eql(u8, k.name, "qmmf"), k.native_fp);
    }
}
