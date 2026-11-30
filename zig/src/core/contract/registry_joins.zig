//! Launch and compiler records shared by the Inkling 2 contract runners.
pub const cuda_after = @import("inkling2_cuda_records.zig").cuda ++
    @import("inkling2_dspark_records.zig").cuda ++
    @import("inkling2_dflash2_records.zig").cuda ++
    @import("experts_bf16_records.zig").cuda ++
    @import("exl3_dense_records.zig").cuda ++
    @import("exl3_finish_records.zig").cuda ++
    @import("inkling2_track1_records.zig").cuda;

pub const cuda_pending = @import("exl3_prompt_pending.zig").records ++
    @import("inkling2_experts_records.zig").gm_pending ++
    @import("qmmf_prompt_records.zig").records ++
    @import("exl3_grouped_records.zig").records ++
    @import("penalty_sampling_records.zig").records;

pub const metal =
    @import("inkling2_attention_metal_records.zig").records ++
    @import("inkling2_glue_metal_records.zig").records ++
    @import("inkling2_experts_metal_records.zig").records ++
    @import("inkling2_loop_metal_records.zig").records ++
    @import("inkling2_runtime_metal_records.zig").records ++
    @import("inkling2_dspark_metal_records.zig").records;

test {
    _ = @import("inkling2_cuda_records.zig");
    _ = @import("inkling2_attention_metal_records.zig");
    _ = @import("inkling2_glue_metal_records.zig");
    _ = @import("inkling2_experts_metal_records.zig");
    _ = @import("inkling2_loop_metal_records.zig");
    _ = @import("inkling2_runtime_metal_records.zig");
    _ = @import("inkling2_dspark_metal_records.zig");
}
