//! Inkling 2 Small (model_type inkling2) on CUDA: config, chat, reply split, admission, kernels, EXL3 weights, forward.

pub const image = @import("image.zig");
pub const vision = @import("vision.zig");
pub const kernels = @import("kernels.zig");
pub const ops = @import("ops.zig");
pub const experts = @import("experts.zig");
pub const modelopt = @import("modelopt.zig");
pub const dspark_ops = @import("dspark_ops.zig");
pub const dflash2_weights = @import("dflash2_weights.zig");
pub const loop = @import("loop.zig");
pub const loop_exl3_experts = @import("loop_exl3_experts.zig");
pub const loop_logits = @import("loop_logits.zig");
pub const loop_model = @import("loop_model.zig");
pub const loop_pages = @import("loop_pages.zig");
pub const lazy_head = @import("loop_lazy_head.zig");
pub const loop_bf16x = @import("loop_bf16x.zig");
pub const loop_bv = @import("loop_bv.zig");
pub const loop_math_cuda = @import("loop_math_cuda.zig");
pub const native = @import("cuda_native.zig");
pub const capacity = @import("cuda_capacity.zig");

/// config.json's name in the release.
pub const model_type = "inkling2";

test {
    _ = image;
    _ = vision;
    _ = kernels;
    _ = ops;
    _ = experts;
    _ = modelopt;
    _ = native;
    _ = capacity;
    _ = dspark_ops;
    _ = @import("dspark_cuda.zig");
    _ = loop;
    _ = loop_model;
    _ = lazy_head;
    _ = loop_bf16x;
    _ = loop_bv;
    _ = loop_exl3_experts;
    _ = loop_logits;
    _ = @import("pack_weights.zig");
    _ = @import("exl3.zig");
    _ = loop_math_cuda;
}
