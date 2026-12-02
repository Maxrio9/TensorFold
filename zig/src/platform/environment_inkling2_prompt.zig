//! Inkling 2 Mini CUDA prompt attention settings.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_INKLING2_PROMPT_REL_BIAS", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1 on sm_120 and sm_121; compute the relative bias inside Mini FP8 prompt attention)" },
    .{ .name = "TF_INKLING2_REL_TABLE_TILED", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0 on sm_120; tile the Mini relative-bias table producer)" },
    .{ .name = "TF_INKLING2_PROMPT_GRID_TRIM", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1 on sm_120 and sm_121; bound the global Mini prompt grid by live chunks)" },
    .{ .name = "TF_INKLING2_PROMPT_FP8_QK", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1 on sm_120 and sm_121 unless TF_INKLING2_EXL3_GM_ORDERED=1; use lossy FP8 QK in Mini prompt attention)" },
    .{ .name = "TF_INKLING2_PROMPT_FP8_WIDEN", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1 on sm_120 and sm_121; use native paired BF16 widening in Mini FP8 prompt attention)" },
    .{ .name = "TF_INKLING2_LOOP_TC", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1 on sm_80+; fuse Mini prompt loop gates with BF16 tensor cores)" },
    .{ .name = "TF_INKLING2_LOOP_TC_R1", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1 on sm_80+; uncap LOOP_TC gate CTA registers at one CTA per SM)" },
    .{ .name = "TF_INKLING2_HEAD_BF16X", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1 on sm_80+; store Mini EXL3 target head in lossless 12-bit bf16x)" },
    .{ .name = "TF_INKLING2_DFLASH2_BV", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; exact Block Verification for sampled DFlash2 drafts)" },
    .{ .name = "TF_INKLING2_DFLASH2_BV_FULL", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; full-vocabulary Block Verification when top_k is off)" },
    .{ .name = "TF_INKLING2_DFLASH2_BV_STATS", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; log Block Verification vs keyed-race acceptance stats)" },
    .{ .name = "TF_INKLING2_PROFILE_ROUND", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; log per-stage CUDA event breakdown on warmup width=8)" },
    .{ .name = "TF_EXL3_MIN_TILES", .scope = .cuda, .kind = .u32, .only = &.{ 0, 2, 3, 4, 6, 8 }, .forms = "0, 2, 3, 4, 6, or 8 (default 0 auto from SM count; min K tiles per warp in EXL3 decode split-K)" },
    .{ .name = "TF_INKLING2_GATE_SPLIT", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default auto: 0 on sm_120 >= 120 SMs, 1 on Spark/others; split decode gate up/norm)" },
    .{ .name = "TF_INKLING2_MOE_GATE_SK", .scope = .cuda, .kind = .u32, .only = &.{ 0, 1, 2, 4 }, .forms = "0, 1, 2, or 4 (default 0 auto; Mini decode MoE gate/up split-K)" },
    .{ .name = "TF_INKLING2_MOE_TOPK", .scope = .cuda, .kind = .u32, .only = &.{ 0, 4, 5, 6, 7 }, .forms = "0, 4, 5, 6, or 7 (default 0 off; experimental fixed lossy decode top-K expert cap)" },
    .{ .name = "TF_INKLING2_MOE_BATCH_PRUNE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0 off; experimental lossy decode batch-frequency/weight expert pruning)" },
    .{ .name = "TF_INKLING2_MOE_KEEP_MIN", .scope = .cuda, .kind = .u32, .only = &.{ 2, 3, 4, 5, 6 }, .forms = "2, 3, 4, 5, or 6 (default 4; min kept expert slots per row under TF_INKLING2_MOE_BATCH_PRUNE=1)" },
    .{ .name = "TF_INKLING2_MOE_MIN_WT", .scope = .cuda, .kind = .u32, .min = 0, .max = 1000, .forms = "0..1000 (default 100; weight permille vs top-0 threshold under TF_INKLING2_MOE_BATCH_PRUNE=1)" },
};
