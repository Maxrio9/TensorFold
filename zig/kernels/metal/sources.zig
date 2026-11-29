//! Shared shader inputs for the Inkling 2 Mini Metal model.
pub const inkling2_runtime = @embedFile("inkling2/runtime.metal");
pub const inkling2_dense = @embedFile("core/bf16_matvec.metal") ++ @embedFile("core/bf16_argmax.metal") ++ @embedFile("inkling2/dense.metal");
