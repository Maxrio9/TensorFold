//! The kernel contract every GPU kernel's test registers with: its spec, the gates and the input families.
pub const inkling2_attn_ref = @import("contract/inkling2_attn_ref.zig");
pub const spec = @import("contract/contract.zig");
pub const gates = @import("contract/gates.zig");
pub const attention_pv = @import("contract/attention_pv.zig");
pub const rows = @import("contract/rows.zig");
pub const reference_threads = @import("contract/reference_threads.zig");
pub const affine = @import("contract/affine.zig");
pub const dense = @import("contract/dense.zig");
pub const bf16_round = @import("bf16_round");
pub const attention_range = @import("attention_range.zig");
pub const limits = @import("contract/limits.zig");
pub const inkling2_glue_metal_records = @import("contract/inkling2_glue_metal_records.zig");
pub const inkling2_dspark_metal_records = @import("contract/inkling2_dspark_metal_records.zig");
pub const inkling2_loop_metal_records = @import("contract/inkling2_loop_metal_records.zig");
pub const inkling2_runtime_metal_records = @import("contract/inkling2_runtime_metal_records.zig");
pub const lane_q8 = @import("contract/lane_q8_records.zig");
pub const registry = @import("contract/registry.zig");
pub const cubin = @import("contract/cubin.zig");
pub const hsaco = @import("contract/hsaco.zig");
pub const hip_records = @import("contract/hip_records.zig");
test {
    _ = @import("contract/vit_records.zig");
    _ = spec;
    _ = gates;
    _ = rows;
    _ = attention_pv;
    _ = affine;
    _ = reference_threads;
    _ = dense;
    _ = limits;
    _ = registry;
    _ = cubin;
    _ = hsaco;
    _ = hip_records;
    _ = inkling2_attn_ref;
    _ = @import("contract/fakes.zig");
}

test {
    _ = @import("contract/seed_test.zig");
}
