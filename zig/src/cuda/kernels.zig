//! Our .cu kernels as fatbins built at build time with each Python extension's nvcc flags, embedded in the binary.

const options = @import("kernel_options");

fn Blob(comptime import_name: []const u8) type {
    return struct {
        pub const bytes align(16) = @embedFile(import_name).*;
    };
}

/// False in host-only builds (no nvcc, no prebuilt fatbins); every image is then empty.
pub const available = options.with_kernels;
/// The one SM (10 * major + minor) every image is built for (-Dgpu), or null for a build that holds several.
pub const built_sm: ?u32 = options.built_sm;
/// The embedded images' declared SASS capabilities; empty means unknown for a custom prebuilt bundle.
pub const target_sms: []const u32 = options.sms;

pub fn supports(capability: u32) ?bool {
    if (!available) return false;
    if (target_sms.len == 0) return null;
    return covers(target_sms, capability);
}

/// Whether SASS for one of `sms` runs on a `capability` GPU: the same SM or, below sm_90, a lower minor of its major.
pub fn covers(sms: []const u32, capability: u32) bool {
    for (sms) |sm| {
        if (sm == capability) return true;
        if (sm < 90 and sm / 10 == capability / 10 and sm % 10 <= capability % 10) return true;
    }
    return false;
}

pub const experts: []const u8 = if (available) &Blob("fatbin_experts").bytes else &.{};
pub const vit: []const u8 = if (available) &Blob("fatbin_vit").bytes else &.{};
pub const experts_bf16: []const u8 = if (available) &Blob("fatbin_experts_bf16").bytes else &.{};
pub const rank_sum: []const u8 = if (available) &Blob("fatbin_rank_sum").bytes else &.{};
pub const sample: []const u8 = if (available) &Blob("fatbin_sample").bytes else &.{};
pub const qmmf: []const u8 = if (available) &Blob("fatbin_qmmf").bytes else &.{};
pub const qmmf_nat8: []const u8 = if (available) &Blob("fatbin_qmmf_nat8").bytes else &.{};
pub const dense_rows: []const u8 = if (available) &Blob("fatbin_dense_rows").bytes else &.{};
pub const inkling2_attn: []const u8 = if (available) &Blob("fatbin_inkling2_attn").bytes else &.{};
pub const inkling2_pattn: []const u8 = if (available) &Blob("fatbin_inkling2_pattn").bytes else &.{};
pub const inkling2_ops: []const u8 = if (available) &Blob("fatbin_inkling2_ops").bytes else &.{};
pub const inkling2_rows: []const u8 = if (available) &Blob("fatbin_inkling2_rows").bytes else &.{};
pub const inkling2_experts: []const u8 = if (available) &Blob("fatbin_inkling2_experts").bytes else &.{};
pub const inkling2_exl3_f16acc: []const u8 = if (available) &Blob("fatbin_inkling2_exl3_f16acc").bytes else &.{};
pub const inkling2_exl3_batch: []const u8 = if (available) &Blob("fatbin_inkling2_exl3_batch").bytes else &.{};
pub const inkling2_exl3_moe: []const u8 = if (available) &Blob("fatbin_inkling2_exl3_moe").bytes else &.{};
pub const inkling2_modelopt: []const u8 = if (available) &Blob("fatbin_inkling2_modelopt").bytes else &.{};
pub const inkling2_loop_math: []const u8 = if (available) &Blob("fatbin_inkling2_loop_math").bytes else &.{};
pub const inkling2_dspark: []const u8 = if (available) &Blob("fatbin_inkling2_dspark").bytes else &.{};
pub const inkling2_vision: []const u8 = if (available) &Blob("fatbin_inkling2_vision").bytes else &.{};
pub const exl3_linear: []const u8 = if (available) &Blob("fatbin_exl3_linear").bytes else &.{};
pub const exl3_experts: []const u8 = if (available) &Blob("fatbin_exl3_experts").bytes else &.{};
pub const exl3_candidate: []const u8 = if (available) &Blob("fatbin_exl3_candidate").bytes else &.{};
pub const act_rows: []const u8 = if (available) &Blob("fatbin_act_rows").bytes else &.{};
pub const roce_gather: []const u8 = if (available) &Blob("fatbin_roce_gather").bytes else &.{};
