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
};
