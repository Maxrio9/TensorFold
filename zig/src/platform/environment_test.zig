//! Startup refusals carry names, values and accepted forms; valid settings preserve defaults and clamps.
const std = @import("std");
const e = @import("environment.zig");
const t = std.testing;
const a = t.allocator;
const all: e.Flags = .{ .cuda = true, .metal = true, .slide = true, .hooks = true, .chat = true, .hub = true };
const Env = struct {
    name: []const u8,
    raw: ?[]const u8,
    pub fn get(v: Env, name: []const u8) ?[]const u8 {
        if (std.mem.eql(u8, name, v.name)) return v.raw;
        if (std.mem.eql(u8, name, "TF_CUDA_CARVEOUT")) return "1";
        return null;
    }
};

test "environment: every strict reader refuses bad text before opening a model, naming value and accepted forms" {
    for (e.rules) |r| {
        try t.expectEqual(@as(?u64, null), try e.parse(r.name, null));
        const bad: []const []const u8 = if (r.kind == .path) &.{ "key\nfile", "key\x1b[2Kfile", "\x7f" } else if (r.kind == .names) &.{ "a,b,c", ",", "1\nwrong" } else if (e.isReal(r.kind)) &.{ "typo", "nan", "-inf", "1\nwrong" } else &.{ "typo", "-1", "18446744073709551616", "1\nwrong" };
        for (bad) |raw| {
            try t.expectError(error.InvalidEnvironment, e.parse(r.name, raw));
            const why = (try e.refusal(a, Env{ .name = r.name, .raw = raw }, all)).?;
            defer a.free(why);
            try t.expect(std.mem.indexOf(u8, why, r.name) != null);
            try t.expect(std.mem.indexOf(u8, why, r.forms) != null);
            if (for (raw) |ch| {
                if (ch < 0x20 or ch == 0x7f) break false;
            } else true) try t.expect(std.mem.indexOf(u8, why, raw) != null);
            for (why) |byte| try t.expect(byte >= 0x20 and byte <= 0x7e);
        }
        const untouched = try e.refusal(a, Env{ .name = r.name, .raw = null }, all);
        try t.expect(untouched == null);
    }
}

const Case = struct { name: []const u8, raw: []const u8, n: u64 };
const valid = [_]Case{
    .{ .name = "TF_TOOL_CALL_GUARD", .raw = "0", .n = 0 },
    .{ .name = "TF_TOOL_CALL_GUARD", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_STRAY_CALLS", .raw = "0", .n = 0 },
    .{ .name = "TF_INKLING2_STRAY_CALLS", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_IMPLICIT_CODE_TOOL", .raw = "0", .n = 0 },
    .{ .name = "TF_INKLING2_IMPLICIT_CODE_TOOL", .raw = "1", .n = 1 },
    .{ .name = "TF_REASONING_FIELD", .raw = "reasoning_content", .n = 0 },
    .{ .name = "TF_REASONING_FIELD", .raw = "reasoning", .n = 1 },
    .{ .name = "TF_REASONING_FIELD", .raw = "both", .n = 2 },
    .{ .name = "TF_CACHE_EVICT", .raw = "main", .n = 0 },
    .{ .name = "TF_CACHE_EVICT", .raw = "decayed_resume", .n = 1 },
    .{ .name = "TENSORFOLD_MAX_PDF_PAGES", .raw = "4294967295", .n = std.math.maxInt(u32) },
    .{ .name = "TENSORFOLD_PRESSURE_CACHE_PERCENT", .raw = "\t100 ", .n = 100 },
    .{ .name = "TENSORFOLD_PRESSURE_CACHE_PERCENT", .raw = "0", .n = 0 },
    .{ .name = "TENSORFOLD_PREFIX_WAIT_MS", .raw = "\t4294967295 ", .n = std.math.maxInt(u32) },
    .{ .name = "TENSORFOLD_PULL_CONNECT_SECONDS", .raw = " 30\t", .n = 30 },
    .{ .name = "TENSORFOLD_PULL_STALL_SECONDS", .raw = "4294967295", .n = std.math.maxInt(u32) },
    .{ .name = "TENSORFOLD_RESTORE_PREFETCH", .raw = " 0\t", .n = 0 },
    .{ .name = "TENSORFOLD_RESTORE_PREFETCH", .raw = "65537", .n = 65537 },
    .{ .name = "TENSORFOLD_RESTORE_PREFETCH_GIB", .raw = "16777217", .n = 16777217 },
    .{ .name = "TENSORFOLD_RESTORE_PREFETCH_MS", .raw = "1099511627777", .n = 1099511627777 },
    .{ .name = "TENSORFOLD_TOOL_ID_KEY_FILE", .raw = "/etc/tensorfold/tool id.key", .n = 0 },
    .{ .name = "TF_STARTUP_RECEIPT", .raw = "0", .n = 0 },
    .{ .name = "TF_STARTUP_RECEIPT", .raw = "1", .n = 1 },
    .{ .name = "TF_SHARED_PRICE_LOG", .raw = "0", .n = 0 },
    .{ .name = "TF_SHARED_PRICE_LOG", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_TOPK_WARP", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_LAZY_HEAD", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_ATTN_FP8_PREFETCH", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_PREFILL_ROWS", .raw = "2048", .n = 2048 },
    .{ .name = "TF_INKLING2_PREFILL_ROWS", .raw = "4096", .n = 4096 },
    .{ .name = "TF_INKLING2_PREFILL_ROWS", .raw = "8192", .n = 8192 },
    .{ .name = "TF_INKLING2_EXL3_GM_WIDE", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_PREFILL_BALANCE", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_GATE_DOWN_FUSED", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_F16ACC", .raw = "0", .n = 0 },
    .{ .name = "TF_INKLING2_F16ACC", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_F16ACC_STATS", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_F16ACC_64", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_PFDENSE", .raw = "0", .n = 0 },
    .{ .name = "TF_INKLING2_PFDENSE", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_EXL3_GM_ORDERED", .raw = "0", .n = 0 },
    .{ .name = "TF_INKLING2_EXL3_GM_ORDERED", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_DECODE_STABLE_ARITHMETIC", .raw = "0", .n = 0 },
    .{ .name = "TF_INKLING2_DECODE_STABLE_ARITHMETIC", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_LAST_LOOP_KV", .raw = "0", .n = 0 },
    .{ .name = "TF_INKLING2_LAST_LOOP_KV", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_HOST_EMBED", .raw = "0", .n = 0 },
    .{ .name = "TF_INKLING2_HOST_EMBED", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_PREFILL_SLIDE", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_PROMPT_REL_BIAS", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_REL_TABLE_TILED", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_PROMPT_GRID_TRIM", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_PROMPT_FP8_QK", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_PROMPT_FP8_WIDEN", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_PREFILL_PROJECTIONS", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_PREFILL_EXPERTS", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_EXL3_MOE_FUSED", .raw = "0", .n = 0 },
    .{ .name = "TF_INKLING2_EXL3_MOE_FUSED", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_DECODE_BATCH", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_DECODE_KV_CONV_PREP", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_DECODE_GATES", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_LOOP_TC", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_LOOP_TC_R1", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_HEAD_BF16X", .raw = "0", .n = 0 },
    .{ .name = "TF_INKLING2_HEAD_BF16X", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_DFLASH2_BV", .raw = "0", .n = 0 },
    .{ .name = "TF_INKLING2_DFLASH2_BV", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_DFLASH2_BV_FULL", .raw = "0", .n = 0 },
    .{ .name = "TF_INKLING2_DFLASH2_BV_FULL", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_DFLASH2_BV_STATS", .raw = "0", .n = 0 },
    .{ .name = "TF_INKLING2_DFLASH2_BV_STATS", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_PROFILE_ROUND", .raw = "0", .n = 0 },
    .{ .name = "TF_INKLING2_PROFILE_ROUND", .raw = "1", .n = 1 },
    .{ .name = "TF_EXL3_MIN_TILES", .raw = "0", .n = 0 },
    .{ .name = "TF_EXL3_MIN_TILES", .raw = "3", .n = 3 },
    .{ .name = "TF_INKLING2_GATE_SPLIT", .raw = "0", .n = 0 },
    .{ .name = "TF_INKLING2_GATE_SPLIT", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_MOE_GATE_SK", .raw = "0", .n = 0 },
    .{ .name = "TF_INKLING2_MOE_GATE_SK", .raw = "2", .n = 2 },
    .{ .name = "TF_INKLING2_MOE_TOPK", .raw = "0", .n = 0 },
    .{ .name = "TF_INKLING2_MOE_TOPK", .raw = "6", .n = 6 },
    .{ .name = "TF_INKLING2_MOE_BATCH_PRUNE", .raw = "0", .n = 0 },
    .{ .name = "TF_INKLING2_MOE_BATCH_PRUNE", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_MOE_KEEP_MIN", .raw = "4", .n = 4 },
    .{ .name = "TF_INKLING2_MOE_MIN_WT", .raw = "0", .n = 0 },
    .{ .name = "TF_INKLING2_MOE_MIN_WT", .raw = "100", .n = 100 },
    .{ .name = "TF_INKLING2_MOE_MIN_WT", .raw = "1000", .n = 1000 },
    .{ .name = "TF_INKLING2_EXPERT_SENTINEL", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_FP8_TARGET_HEAD", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_VERIFY_CAP", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_VERIFY_GRAPHS", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_DRAFT_FP8_LAYERS", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_DRAFT_FP8_HEAD", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_DFLASH2_DIR", .raw = "/srv/model cache/dflash2", .n = 0 },
    .{ .name = "TF_INKLING2_DFLASH2_TRIM_SELECTOR", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_PROMPT_TRIM", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_DFLASH2_HOT", .raw = "65536", .n = 65536 },
    .{ .name = "TF_INKLING2_DFLASH2_RADIX_CHECK", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_DFLASH2_TOP16_RADIX", .raw = "0", .n = 0 },
    .{ .name = "TF_INKLING2_DFLASH2_TOP16_RADIX", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_DFLASH2_SHARED", .raw = "2", .n = 2 },
    .{ .name = "TF_INKLING2_DFLASH2_SHARED", .raw = "4", .n = 4 },
    .{ .name = "TF_INKLING2_DFLASH2_SHARED", .raw = "8", .n = 8 },
    .{ .name = "TF_INKLING2_DFLASH2_SHARED", .raw = "16", .n = 16 },
    .{ .name = "TENSORFOLD_DEVICE_CHECK", .raw = "0", .n = 0 },
    .{ .name = "TENSORFOLD_DEVICE_CHECK", .raw = "1", .n = 1 },
    .{ .name = "TF_CUDA_DEVICE", .raw = " 3 ", .n = 3 },
    .{ .name = "TF_CUDA_DEVICE", .raw = "4294967295", .n = std.math.maxInt(u32) },
    .{ .name = "TF_CUDA_SEGMENTS", .raw = " 1 ", .n = 1 },
    .{ .name = "TF_CUDA_SEGMENTS", .raw = "4", .n = 4 },
    .{ .name = "TF_CUDA_CARVEOUT", .raw = "0", .n = 0 },
    .{ .name = "TF_CUDA_CARVEOUT", .raw = "1", .n = 1 },
    .{ .name = "TF_CUDA_CARVEOUT_MIB", .raw = "1792", .n = 1792 },
    .{ .name = "TENSORFOLD_UNIFIED_HOST_COUNTS", .raw = "0", .n = 0 },
    .{ .name = "TENSORFOLD_UNIFIED_HOST_COUNTS", .raw = "1", .n = 1 },
    .{ .name = "TENSORFOLD_MEMORY_RESERVE_GIB", .raw = "1", .n = 4607182418800017408 },

    .{ .name = "TF_DSPINE_WINDOW", .raw = "16", .n = 16 },
    .{ .name = "TF_DSPINE_WINDOW", .raw = "4096", .n = 4096 },
    .{ .name = "TF_DRAFT_NODES", .raw = "0", .n = 0 },
    .{ .name = "TF_DRAFT_NODES", .raw = "64", .n = 64 },
    .{ .name = "TF_QMMF_HALF_BELOW", .raw = "0", .n = 0 },
    .{ .name = "TF_QMMF_HALF_BN", .raw = "0", .n = 0 },
    .{ .name = "TF_QMMF_HALF_BN", .raw = "1", .n = 1 },
    .{ .name = "TF_QMMF_BN64_NAT_E4M3", .raw = "0", .n = 0 },
    .{ .name = "TF_QMMF_BN64_NAT_E4M3", .raw = "1", .n = 1 },
    .{ .name = "TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS", .raw = "0", .n = 0 },
    .{ .name = "TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS", .raw = "1", .n = 1 },
    .{ .name = "TF_PROMPT_INTERMEDIATE", .raw = "0", .n = 0 },
    .{ .name = "TF_PROMPT_INTERMEDIATE", .raw = "1", .n = 1 },
    .{ .name = "TF_ROCE_GID_INDEX", .raw = "2147483647", .n = 2147483647 },
    .{ .name = "TF_ROCE_HCA", .raw = "rocep1s0f0,rocep1s0f1", .n = 2 },
    .{ .name = "TF_ROCE_HCA", .raw = "=mlx5_0:1", .n = 1 },
    .{ .name = "TF_SLIDE_POCKET_KEY", .raw = "auto", .n = 0 },
    .{ .name = "TF_SLIDE_POCKET_KEY", .raw = "reply", .n = 1 },
    .{ .name = "TF_SLIDE_POCKET_KEY", .raw = "subject", .n = 2 },
    .{ .name = "TF_SLIDE_POCKET_KEY", .raw = "both", .n = 3 },
    .{ .name = "TF_SLIDE_TAKE_OUT_CHECK", .raw = "0", .n = 0 },
    .{ .name = "TF_SLIDE_TAKE_OUT_CHECK", .raw = "1", .n = 1 },
    .{ .name = "TF_SLIDE_TAP_CHECK", .raw = "0", .n = 0 },
    .{ .name = "TF_SLIDE_TAP_CHECK", .raw = "1", .n = 1 },
    .{ .name = "TF_SLIDE_POCKET_DUMP", .raw = "/tmp/pocket rows", .n = 0 },
    .{ .name = "TENSORFOLD_CUDA_KERNELS", .raw = "/tmp/captured set", .n = 0 },
    .{ .name = "TF_NCCL_LIB", .raw = "/fixture/nccl/libnccl.so.2", .n = 0 },
    .{ .name = "TF_SLIDE_FORGET_FAIL", .raw = " 0 ", .n = 0 },
    .{ .name = "TF_METAL4_TIMELINE", .raw = "0", .n = 0 },
    .{ .name = "TF_METAL4_TIMELINE", .raw = "3", .n = 3 },
    .{ .name = "TENSORFOLD_API_KEY", .raw = " example-key-1, example-key-2\n", .n = 0 },
    .{ .name = "HF_TOKEN", .raw = " hf_Example\n", .n = 0 },
    .{ .name = "HUGGING_FACE_HUB_TOKEN", .raw = "hf_Example", .n = 0 },
    .{ .name = "HF_TOKEN_PATH", .raw = "/srv/hf/token", .n = 0 },
    .{ .name = "TENSORFOLD_PARALLEL", .raw = "4", .n = 4 },
    .{ .name = "TENSORFOLD_PARALLEL", .raw = " 8\t", .n = 8 },
    .{ .name = "TENSORFOLD_PARALLEL", .raw = "4096", .n = 4096 },
    .{ .name = "TENSORFOLD_PARALLEL", .raw = "auto", .n = 0 },
    .{ .name = "TENSORFOLD_PARALLEL", .raw = "AUTO", .n = 0 },
};

test "environment: valid forms remain raw numbers before existing consumer clamps and defaults" {
    for (valid) |c| {
        try t.expectEqual(@as(?u64, c.n), try e.parse(c.name, c.raw));
        const why = try e.refusal(a, Env{ .name = c.name, .raw = c.raw }, all);
        defer if (why) |v| a.free(v);
        try t.expect(why == null);
    }
    for (e.rules) |r| {
        for ([_][]const u8{ "", " ", "\t \n" }) |raw| {
            if (r.blank_default) try t.expectEqual(@as(?u64, null), try e.parse(r.name, raw)) else try t.expectError(error.InvalidEnvironment, e.parse(r.name, raw));
        }
        var covered = false;
        for (valid) |c| if (std.mem.eql(u8, r.name, c.name)) {
            covered = true;
        };
        try t.expect(covered);
    }
}

test "environment: range, enum, whitespace and native prompt geometry refusals are explicit" {
    for ([_][2][]const u8{
        .{ "TENSORFOLD_MAX_PDF_PAGES", "0" },   .{ "TENSORFOLD_PRESSURE_CACHE_PERCENT", "101" },
        .{ "TENSORFOLD_PREFIX_WAIT_MS", "+1" }, .{ "TENSORFOLD_RESTORE_PREFETCH", "+1" },
        .{ "TF_CUDA_SEGMENTS", "0" },           .{ "TF_CUDA_SEGMENTS", "5" },
        .{ "TF_CUDA_CARVEOUT", "true" },        .{ "TF_CUDA_CARVEOUT", "01" },
        .{ "TF_CUDA_CARVEOUT_MIB", "0" },       .{ "TF_CUDA_CARVEOUT_MIB", "18446744073709551615" },
        .{ "TF_ROCE_GID_INDEX", "2147483648" }, .{ "TF_SLIDE_POCKET_KEY", "AUTO" },
        .{ "TF_DSPINE_WINDOW", "0" },           .{ "TF_DSPINE_WINDOW", "15" },
        .{ "TF_DSPINE_WINDOW", "8193" },        .{ "TF_QMMF_HALF_BN", "2" },
        .{ "TF_QMMF_HALF_BN", "on" },           .{ "TF_ROCE_HCA", "rocep1s0f0,roceP2p1s0f0,rocep1s0f1" },
    }) |c| try t.expectError(error.InvalidEnvironment, e.parse(c[0], c[1]));
    try t.expectEqual(@as(?u64, null), try e.parse("TF_CUDA_DEVICE", "   "));
}

test "environment: a path setting keeps its text exactly, reads blank as unset and refuses control characters" {
    const name = "TENSORFOLD_TOOL_ID_KEY_FILE";
    try t.expectEqualStrings("relative/k ey", (try e.path(name, "relative/k ey")).?);
    try t.expectEqualStrings(" /lead space", (try e.path(name, " /lead space")).?);
    for ([_]?[]const u8{ null, "", " \t" }) |raw| try t.expectEqual(@as(?[]const u8, null), try e.path(name, raw));
    for ([_][]const u8{ "/k\n", "/k\x00", "\t/k" }) |raw| try t.expectError(error.InvalidEnvironment, e.path(name, raw));
    // a key pasted into the setting by mistake: the refusal names the setting and never shows its text
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const pasted = "0123456789abcdefPASTEDKEY0123456789abcdef\x1b";
    const said = try e.describe(arena.allocator(), name, pasted);
    try t.expect(std.mem.indexOf(u8, said, "PASTEDKEY") == null and std.mem.startsWith(u8, said, name ++ ": expected "));
    const refused = (try e.refusal(arena.allocator(), Env{ .name = name, .raw = pasted }, all)).?;
    try t.expect(std.mem.indexOf(u8, refused, "PASTEDKEY") == null);
}

test "environment: explicit flags and disabled features retain their old precedence" {
    try t.expectEqual(@as(u32, 7), try e.device(7, "bad"));
    try t.expectEqual(@as(u32, 3), try e.device(null, " 3 "));
    try t.expectEqual(@as(u32, 0), try e.device(null, null));
    try t.expectEqual(@as(u32, 0), try e.device(null, ""));
    var f = all;
    f.device = 3;
    try t.expect((try e.refusal(a, Env{ .name = "TF_CUDA_DEVICE", .raw = "bad" }, f)) == null);
    f.segments = 2;
    try t.expect((try e.refusal(a, Env{ .name = "TF_CUDA_SEGMENTS", .raw = "bad" }, f)) == null);
    try t.expect((try e.refusal(a, Env{ .name = "TF_CUDA_DEVICE", .raw = "bad" }, .{})) == null);
    try t.expect((try e.refusal(a, Env{ .name = "TF_SLIDE_FORGET_FAIL", .raw = "bad" }, .{})) == null);
}

const Inactive = struct {
    pub fn get(_: Inactive, name: []const u8) ?[]const u8 {
        if (std.mem.eql(u8, name, "TF_CUDA_CARVEOUT")) return "0";
        if (std.mem.eql(u8, name, "TF_CUDA_CARVEOUT_MIB")) return "bad-size";
        if (std.mem.eql(u8, name, "TF_NO_TREES")) return "";
        if (std.mem.eql(u8, name, "TF_DRAFT_NODES")) return "bad-nodes";
        return null;
    }
};

test "environment: inactive carveout size and disabled trees are still ignored" {
    try t.expect((try e.refusal(a, Inactive{}, all)) == null);
    var enabled = all;
    enabled.carveout = true;
    const why = (try e.refusal(a, Inactive{}, enabled)).?;
    defer a.free(why);
    try t.expect(std.mem.indexOf(u8, why, "TF_CUDA_CARVEOUT_MIB=\"bad-size\"") != null);
}

test "environment: the keep-others switch is exact 0 or 1, checked when the CUDA backend starts" {
    const name = "TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS";
    for ([_][]const u8{ "true", "on", "yes", "01", " 1", "1 ", "2" }) |raw| {
        try t.expectError(error.InvalidEnvironment, e.parse(name, raw));
        const why = (try e.refusal(a, Env{ .name = name, .raw = raw }, .{ .cuda = true })).?;
        a.free(why);
        try t.expect((try e.refusal(a, Env{ .name = name, .raw = raw }, .{ .metal = true })) == null);
    }
    try t.expect(!try e.value(bool, name, null, false));
    try t.expect(try e.value(bool, name, "1", false));
}

test "environment: TENSORFOLD_PARALLEL takes the flag over the setting, blank keeps the default, garbage is refused" {
    try t.expectEqualStrings("4", (try e.parallel("4", "8")).?);
    try t.expectEqualStrings("auto", (try e.parallel("auto", "8")).?);
    try t.expectEqualStrings("8", (try e.parallel(null, " 8 ")).?);
    try t.expectEqualStrings("Auto", (try e.parallel(null, "Auto")).?); // the text passes through; cli.parallel matches it without case
    try t.expect((try e.parallel(null, null)) == null);
    try t.expect((try e.parallel(null, " \t")) == null);
    for ([_][]const u8{ "0", "4097", "typo", "-1", "8\nwrong" }) |raw| {
        try t.expectError(error.InvalidEnvironment, e.parallel(null, raw));
        const why = (try e.refusal(a, Env{ .name = "TENSORFOLD_PARALLEL", .raw = raw }, all)).?;
        defer a.free(why);
        try t.expect(std.mem.indexOf(u8, why, "TENSORFOLD_PARALLEL") != null);
        try t.expect(std.mem.indexOf(u8, why, "or auto") != null);
    }
}
