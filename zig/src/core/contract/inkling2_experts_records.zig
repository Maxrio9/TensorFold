//! Inkling 2's inkling2_experts, inkling2_vision images: every SM's compile records (nvcc 13.0, 13.2, 13.3).
const registry = @import("registry.zig");
const limits = @import("limits.zig");

const gm_f16 = "tf_ink2_exl3_gm_down_f16_ordered";
const gm_mxfp8 = "tf_ink2_exl3_gm_down_mxfp8_ordered";
const gm_packed = "tf_ink2_exl3_mxfp8_down_ordered";
const gm_combine = "tf_ink2_exl3_gm_combine";

fn gmLaunch(symbol: []const u8, threads: u32, dynamic: u32) registry.CudaRecord {
    return .{
        .launch = .{ .name = symbol, .symbol = symbol, .image = "inkling2_exl3_batch", .threads = threads, .dynamic = dynamic, .min_sm = 120 },
        .usage = registry.none,
    };
}

fn gmUsage(regs: u32, shared: u32, threads: u32) [limits.sms.len]limits.Usage {
    var usage = registry.none;
    usage[3] = .{ .regs = regs, .static = shared, .bound = threads };
    usage[4] = usage[3];
    return usage;
}

/// Ordered prompt expert down and slot combine, compiled with nvcc 13.4.92 on sm_120a and sm_121a.
pub const gm_134 = [_]registry.Override{
    .{ .name = gm_f16, .usage = gmUsage(92, 256, 256) },
    .{ .name = gm_mxfp8, .usage = gmUsage(113, 256, 256) },
    .{ .name = gm_packed, .usage = gmUsage(123, 512, 256) },
    .{ .name = gm_combine, .usage = gmUsage(44, 0, 128) },
};

pub const gm_pending = [_]registry.CudaRecord{
    gmLaunch(gm_f16, 256, 16896),
    gmLaunch(gm_mxfp8, 256, 16896),
    gmLaunch(gm_packed, 256, 25344),
    gmLaunch(gm_combine, 128, 0),
};

/// nvcc 13.0's usage (nvcc -cubin per SM at the images' flags); 13.2 pending, 13.3 in measurements/pending_133.zig.
pub const cuda = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "exl3_experts tf_exl3_grouped_wide_2 (Inkling 2)", .symbol = "tf_exl3_grouped_wide_2", .image = "exl3_experts", .threads = 128, .min_sm = 80 }, .usage = .{ .{ .regs = 128, .static = 32896, .bound = 0 }, .{ .regs = 128, .static = 32896, .bound = 0 }, .{ .regs = 128, .static = 32896, .bound = 0 }, .{ .regs = 140, .static = 32896, .bound = 0 }, .{ .regs = 140, .static = 32896, .bound = 0 } }, .later_pending = true },
    .{ .launch = .{ .name = "inkling2_exl3_batch tf_exl3_grouped_short_2", .symbol = "tf_exl3_grouped_short_2", .image = "inkling2_exl3_batch", .threads = 128, .min_sm = 120 }, .usage = .{ .{ .regs = 0, .static = 0 }, .{ .regs = 0, .static = 0 }, .{ .regs = 0, .static = 0 }, .{ .regs = 116, .static = 18432 }, .{ .regs = 116, .static = 18432 } }, .later_pending = true },
    .{ .launch = .{ .name = "inkling2_exl3_batch tf_exl3_grouped_prefill_2", .symbol = "tf_exl3_grouped_prefill_2", .image = "inkling2_exl3_batch", .threads = 128, .min_sm = 120 }, .usage = .{ .{ .regs = 0, .static = 0 }, .{ .regs = 0, .static = 0 }, .{ .regs = 0, .static = 0 }, .{ .regs = 121, .static = 8192 }, .{ .regs = 121, .static = 8192 } }, .later_pending = true },
    // 128-member Mini prefill, nvcc 13.4.92.
    .{
        .launch = .{ .name = "inkling2_exl3_batch tf_exl3_grouped_prefill_128_2", .symbol = "tf_exl3_grouped_prefill_128_2", .image = "inkling2_exl3_batch", .threads = 256, .min_sm = 120 },
        .usage = .{
            .{ .regs = 0, .static = 0 },
            .{ .regs = 0, .static = 0 },
            .{ .regs = 0, .static = 0 },
            .{ .regs = 125, .static = 16384, .bound = 256 },
            .{ .regs = 125, .static = 16384, .bound = 256 },
        },
    },
    // Wider grouped MXFP8 and the fused prompt gate, nvcc 13.4.92.
    .{
        .launch = .{
            .name = "inkling2_exl3_batch tf_ink2_exl3_gm_gateup_mxfp8_wide",
            .symbol = "tf_ink2_exl3_gm_gateup_mxfp8_wide",
            .image = "inkling2_exl3_batch",
            .threads = 256,
            .dynamic = 36736,
            .min_sm = 120,
        },
        .usage = .{
            .{ .regs = 0, .static = 0 },
            .{ .regs = 0, .static = 0 },
            .{ .regs = 0, .static = 0 },
            .{ .regs = 128, .static = 352, .bound = 256 },
            .{ .regs = 128, .static = 352, .bound = 256 },
        },
    },
    .{
        .launch = .{
            .name = "inkling2_exl3_batch tf_ink2_exl3_gm_down_mxfp8_wide",
            .symbol = "tf_ink2_exl3_gm_down_mxfp8_wide",
            .image = "inkling2_exl3_batch",
            .threads = 256,
            .dynamic = 18368,
            .min_sm = 120,
        },
        .usage = .{
            .{ .regs = 0, .static = 0 },
            .{ .regs = 0, .static = 0 },
            .{ .regs = 0, .static = 0 },
            .{ .regs = 127, .static = 352, .bound = 256 },
            .{ .regs = 127, .static = 352, .bound = 256 },
        },
    },
    .{
        .launch = .{
            .name = "inkling2_loop_math tf_ink2_loop_gate_down_fused",
            .symbol = "tf_ink2_loop_gate_down_fused",
            .image = "inkling2_loop_math",
            .threads = 128,
            .dynamic = 0,
            .min_sm = 120,
        },
        .usage = .{
            .{ .regs = 0, .static = 0 },
            .{ .regs = 0, .static = 0 },
            .{ .regs = 0, .static = 0 },
            .{ .regs = 90, .static = 33280, .bound = 128 },
            .{ .regs = 90, .static = 33280, .bound = 128 },
        },
    },
    .{ .launch = .{ .name = "exl3_experts tf_exl3_gateup_capped (Inkling 2)", .symbol = "tf_exl3_gateup_capped", .image = "exl3_experts", .threads = 32, .min_sm = 80 }, .usage = .{ .{ .regs = 38, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 } }, .later_pending = true },
    .{ .launch = .{ .name = "inkling2_experts tf_ink2x_group", .symbol = "tf_ink2x_group", .image = "inkling2_experts", .threads = 1024, .dynamic = 27648, .min_sm = 80 }, .usage = .{ .{ .regs = 28, .static = 144, .bound = 1024 }, .{ .regs = 36, .static = 144, .bound = 1024 }, .{ .regs = 36, .static = 144, .bound = 1024 }, .{ .regs = 35, .static = 144, .bound = 1024 }, .{ .regs = 35, .static = 144, .bound = 1024 } }, .later_pending = true },
    .{ .launch = .{ .name = "inkling2_experts tf_ink2x_rows", .symbol = "tf_ink2x_rows", .image = "inkling2_experts", .threads = 128, .min_sm = 80 }, .usage = .{ .{ .regs = 156, .static = 32832, .bound = 128 }, .{ .regs = 156, .static = 32832, .bound = 128 }, .{ .regs = 156, .static = 32832, .bound = 128 }, .{ .regs = 144, .static = 32832, .bound = 128 }, .{ .regs = 144, .static = 32832, .bound = 128 } }, .later_pending = true },
    .{ .launch = .{ .name = "inkling2_experts tf_ink2x_wide", .symbol = "tf_ink2x_wide", .image = "inkling2_experts", .threads = 128, .min_sm = 80 }, .usage = .{ .{ .regs = 167, .static = 4224, .bound = 128 }, .{ .regs = 165, .static = 4224, .bound = 128 }, .{ .regs = 165, .static = 4224, .bound = 128 }, .{ .regs = 128, .static = 4224, .bound = 128 }, .{ .regs = 128, .static = 4224, .bound = 128 } }, .later_pending = true },
    .{ .launch = .{ .name = "inkling2_vision tf_ink2v_attention", .symbol = "tf_ink2v_attention", .image = "inkling2_vision", .threads = 256, .dynamic = 36864, .min_sm = 80 }, .usage = .{ .{ .regs = 132, .static = 0, .bound = 256 }, .{ .regs = 132, .static = 0, .bound = 256 }, .{ .regs = 132, .static = 0, .bound = 256 }, .{ .regs = 120, .static = 0, .bound = 256 }, .{ .regs = 120, .static = 0, .bound = 256 } }, .later_pending = true },
    .{ .launch = .{ .name = "inkling2_vision tf_ink2v_embed", .symbol = "tf_ink2v_embed", .image = "inkling2_vision", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 32, .static = 0, .bound = 256 }, .{ .regs = 39, .static = 0, .bound = 256 }, .{ .regs = 39, .static = 0, .bound = 256 }, .{ .regs = 30, .static = 0, .bound = 256 }, .{ .regs = 30, .static = 0, .bound = 256 } }, .later_pending = true },
    .{ .launch = .{ .name = "inkling2_vision tf_ink2v_rope", .symbol = "tf_ink2v_rope", .image = "inkling2_vision", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 20, .static = 0, .bound = 256 }, .{ .regs = 20, .static = 0, .bound = 256 }, .{ .regs = 20, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 } }, .later_pending = true },
    .{ .launch = .{ .name = "inkling2_vision tf_ink2v_scale_add", .symbol = "tf_ink2v_scale_add", .image = "inkling2_vision", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 11, .static = 0, .bound = 256 }, .{ .regs = 11, .static = 0, .bound = 256 }, .{ .regs = 11, .static = 0, .bound = 256 }, .{ .regs = 12, .static = 0, .bound = 256 }, .{ .regs = 12, .static = 0, .bound = 256 } }, .later_pending = true },
    .{ .launch = .{ .name = "inkling2_modelopt tf_ink2moe_plan", .symbol = "tf_ink2moe_plan", .image = "inkling2_modelopt", .threads = 32, .min_sm = 80 }, .usage = .{ .{ .regs = 46, .static = 0, .bound = 32 }, .{ .regs = 45, .static = 0, .bound = 32 }, .{ .regs = 45, .static = 0, .bound = 32 }, .{ .regs = 44, .static = 0, .bound = 32 }, .{ .regs = 44, .static = 0, .bound = 32 } }, .later_pending = true },
    .{ .launch = .{ .name = "inkling2_modelopt tf_ink2moe_up", .symbol = "tf_ink2moe_up", .image = "inkling2_modelopt", .threads = 128, .min_sm = 80 }, .usage = .{ .{ .regs = 96, .static = 0, .bound = 128 }, .{ .regs = 96, .static = 0, .bound = 128 }, .{ .regs = 96, .static = 0, .bound = 128 }, .{ .regs = 102, .static = 0, .bound = 128 }, .{ .regs = 102, .static = 0, .bound = 128 } }, .later_pending = true },
    .{ .launch = .{ .name = "inkling2_modelopt tf_ink2moe_prompt_up", .symbol = "tf_ink2moe_prompt_up", .image = "inkling2_modelopt", .threads = 128, .min_sm = 80 }, .usage = .{ .{ .regs = 180, .static = 0, .bound = 128 }, .{ .regs = 180, .static = 0, .bound = 128 }, .{ .regs = 180, .static = 0, .bound = 128 }, .{ .regs = 168, .static = 0, .bound = 128 }, .{ .regs = 168, .static = 0, .bound = 128 } }, .later_pending = true },
    .{ .launch = .{ .name = "inkling2_modelopt tf_ink2moe_act", .symbol = "tf_ink2moe_act", .image = "inkling2_modelopt", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 17, .static = 0, .bound = 256 }, .{ .regs = 18, .static = 0, .bound = 256 }, .{ .regs = 18, .static = 0, .bound = 256 }, .{ .regs = 18, .static = 0, .bound = 256 }, .{ .regs = 18, .static = 0, .bound = 256 } }, .later_pending = true },
    .{ .launch = .{ .name = "inkling2_modelopt tf_ink2moe_combine", .symbol = "tf_ink2moe_combine", .image = "inkling2_modelopt", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 19, .static = 0, .bound = 256 }, .{ .regs = 20, .static = 0, .bound = 256 }, .{ .regs = 20, .static = 0, .bound = 256 }, .{ .regs = 27, .static = 0, .bound = 256 }, .{ .regs = 27, .static = 0, .bound = 256 } }, .later_pending = true },
    .{ .launch = .{ .name = "inkling2_loop_math tf_ink2_loop_ar", .symbol = "tf_ink2_loop_ar", .image = "inkling2_loop_math", .threads = 512, .min_sm = 80 }, .usage = .{ .{ .regs = 32, .static = 656, .bound = 512 }, .{ .regs = 40, .static = 656, .bound = 512 }, .{ .regs = 40, .static = 656, .bound = 512 }, .{ .regs = 40, .static = 656, .bound = 512 }, .{ .regs = 40, .static = 656, .bound = 512 } }, .later_pending = true },
    .{ .launch = .{ .name = "inkling2_loop_math tf_ink2_loop_messages", .symbol = "tf_ink2_loop_messages", .image = "inkling2_loop_math", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 26, .static = 272, .bound = 256 }, .{ .regs = 28, .static = 272, .bound = 256 }, .{ .regs = 28, .static = 272, .bound = 256 }, .{ .regs = 32, .static = 272, .bound = 256 }, .{ .regs = 36, .static = 272, .bound = 256 } }, .later_pending = true },
    .{ .launch = .{ .name = "inkling2_loop_math tf_ink2_loop_gate", .symbol = "tf_ink2_loop_gate", .image = "inkling2_loop_math", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 32, .static = 392, .bound = 256 }, .{ .regs = 40, .static = 392, .bound = 256 }, .{ .regs = 40, .static = 392, .bound = 256 }, .{ .regs = 36, .static = 392, .bound = 256 }, .{ .regs = 36, .static = 392, .bound = 256 } }, .later_pending = true },
    .{ .launch = .{ .name = "inkling2_loop_math tf_ink2_loop_gate_down", .symbol = "tf_ink2_loop_gate_down", .image = "inkling2_loop_math", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 22, .static = 264, .bound = 256 }, .{ .regs = 24, .static = 264, .bound = 256 }, .{ .regs = 24, .static = 264, .bound = 256 }, .{ .regs = 32, .static = 264, .bound = 256 }, .{ .regs = 31, .static = 264, .bound = 256 } }, .later_pending = true },
    .{ .launch = .{ .name = "inkling2_loop_math tf_ink2_loop_gate_prepare", .symbol = "tf_ink2_loop_gate_prepare", .image = "inkling2_loop_math", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 18, .static = 264, .bound = 256 }, .{ .regs = 19, .static = 264, .bound = 256 }, .{ .regs = 19, .static = 264, .bound = 256 }, .{ .regs = 23, .static = 264, .bound = 256 }, .{ .regs = 23, .static = 264, .bound = 256 } } },
    .{ .launch = .{ .name = "inkling2_loop_math tf_ink2_loop_gate_down_prepared", .symbol = "tf_ink2_loop_gate_down_prepared", .image = "inkling2_loop_math", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 22, .static = 256, .bound = 256 }, .{ .regs = 22, .static = 256, .bound = 256 }, .{ .regs = 22, .static = 256, .bound = 256 }, .{ .regs = 28, .static = 256, .bound = 256 }, .{ .regs = 28, .static = 256, .bound = 256 } } },
    .{ .launch = .{ .name = "inkling2_loop_math tf_ink2_loop_gate_up", .symbol = "tf_ink2_loop_gate_up", .image = "inkling2_loop_math", .threads = 64, .min_sm = 80 }, .usage = .{ .{ .regs = 38, .static = 256, .bound = 64 }, .{ .regs = 70, .static = 256, .bound = 64 }, .{ .regs = 46, .static = 256, .bound = 64 }, .{ .regs = 46, .static = 256, .bound = 64 }, .{ .regs = 46, .static = 256, .bound = 64 } }, .later_pending = true },
    .{ .launch = .{ .name = "inkling2_loop_math tf_ink2_loop_project_qkv", .symbol = "tf_ink2_loop_project_qkv", .image = "inkling2_loop_math", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 30, .static = 2048, .bound = 256 }, .{ .regs = 35, .static = 2048, .bound = 256 }, .{ .regs = 35, .static = 2048, .bound = 256 }, .{ .regs = 42, .static = 2048, .bound = 256 }, .{ .regs = 42, .static = 2048, .bound = 256 } }, .later_pending = true },
    .{ .launch = .{ .name = "inkling2_loop_math tf_ink2_loop_round_bf16", .symbol = "tf_ink2_loop_round_bf16", .image = "inkling2_loop_math", .threads = 256, .min_sm = 80 }, .usage = .{ .{ .regs = 10, .static = 0, .bound = 256 }, .{ .regs = 10, .static = 0, .bound = 256 }, .{ .regs = 10, .static = 0, .bound = 256 }, .{ .regs = 10, .static = 0, .bound = 256 }, .{ .regs = 10, .static = 0, .bound = 256 } }, .later_pending = true },
};
/// nvcc 13.2's, where it differs: none measured (no 13.2 compiler), so later_pending keeps every launch pending.
pub const cuda_132 = [_]registry.Override{};
/// nvcc 13.3's: none here, as later_pending reads 13.3 from measurements/pending_133.zig (all seven launches).
pub const cuda_133 = [_]registry.Override{};
