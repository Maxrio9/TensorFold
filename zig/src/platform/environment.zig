//! Named environment validation before model, driver and transport work; successful values keep their old semantics.
const std = @import("std");
const sys = @import("sys.zig");
pub const Error = error{InvalidEnvironment};
pub const Scope = enum { common, cuda, metal, slide, hooks, chat, hub };
pub const Kind = enum { u32, u64, size, percent, positive, device, segments, mib, bit_width, word, prompt, flag, toggle, real, positive_real, signed_real, range, path, parallel, names };
/// The release from which the server refuses the rank aliases: the one after the release that first ships the flags.
pub const alias_retire = "1.4.0";
pub const Rule = struct {
    name: [:0]const u8,
    scope: Scope,
    kind: Kind,
    forms: []const u8,
    trim: []const u8 = "",
    first_digit: bool = false,
    blank_default: bool = true,
    /// A whole number's own bounds inside its kind's; a real kind applies `max` too when it is set.
    min: u64 = 0,
    max: u64 = std.math.maxInt(u64),
    base: u8 = 10,
    /// When nonempty, the only whole numbers accepted.
    only: []const u64 = &.{},
    /// A `.word` setting matches its texts in any case.
    ignore_case: bool = false,
    /// A `.word` setting's accepted texts; the parsed value is the matching index.
    words: []const []const u8 = &.{},
    /// A legacy name that is ignored, and so never refused, while its canonical name is set.
    alias_of: ?[:0]const u8 = null,
    /// False where the old reader took only 0, false and off as off: "no" is refused, not read as off.
    no_word: bool = true,
    /// A rank variable kept as an alias of this server flag (fabric/mesh/launch.zig resolves it).
    flag: ?[]const u8 = null,
    /// The release from which the server refuses this alias, naming `flag`.
    retire: ?[]const u8 = null,
};
pub fn isReal(kind: Kind) bool {
    return kind == .real or kind == .positive_real or kind == .signed_real;
}
pub const rules = [_]Rule{
    .{ .name = "TF_TOOL_CALL_GUARD", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TF_INKLING2_STRAY_CALLS", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 1; rescue Inkling 2 stray tool-call blocks on requests with no tools)" },
    .{ .name = "TF_INKLING2_IMPLICIT_CODE_TOOL", .scope = .common, .kind = .flag, .forms = "0 or 1 (default 0; render one generic python tool into Inkling 2 no-tools prompts)" },
    .{ .name = "TF_REASONING_FIELD", .scope = .common, .kind = .word, .words = &.{ "reasoning_content", "reasoning", "both" }, .forms = "reasoning_content, reasoning or both (default reasoning_content)" },
    .{ .name = "TF_INKLING2_EXL3_GM_WIDE", .scope = .cuda, .kind = .toggle, .forms = "use wider Mini EXL3 MXFP8 expert tiles (default on sm_120 and sm_121)" },
    .{ .name = "TF_INKLING2_PREFILL_BALANCE", .scope = .cuda, .kind = .toggle, .forms = "balance Mini EXL3 prompt passes between cache marks" },
    .{ .name = "TF_INKLING2_GATE_DOWN_FUSED", .scope = .cuda, .kind = .toggle, .forms = "fuse Mini prompt gate preparation and gate-down" },
    .{ .name = "TF_INKLING2_PREFILL_ROWS", .scope = .cuda, .kind = .size, .only = &.{ 2048, 4096, 8192 }, .forms = "2048, 4096 or 8192 rows per Mini EXL3 CUDA prompt pass (default 4096 on discrete Blackwell when it does not shorten the planned context, else 2048)" },
    .{ .name = "TF_INKLING2_F16ACC", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; experimental FP16 expert accumulators)" },
    .{ .name = "TF_INKLING2_F16ACC_STATS", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (report FP16 accumulator peaks; diagnostic)" },
    .{ .name = "TF_INKLING2_F16ACC_64", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; fold every 64 K elements)" },
    .{ .name = "TF_INKLING2_PFDENSE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1 on Blackwell; tiled Mini EXL3 dense prefill)" },
    .{ .name = "TF_INKLING2_EXL3_GM_ORDERED", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 sums Mini EXL3 grouped prompt expert outputs in slot order)" },
    .{ .name = "TF_INKLING2_DECODE_STABLE_ARITHMETIC", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 avoids prompt projection and router rounding changes in batched Mini decode)" },
    .{ .name = "TF_INKLING2_LAST_LOOP_KV", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; share looped-layer KV across passes)" },
    .{ .name = "TF_INKLING2_HOST_EMBED", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1 on discrete GPUs, 0 on unified memory; map Mini's embedding from pinned host memory)" },
    .{ .name = "TF_INKLING2_PREFILL_SLIDE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (fused Mini EXL3 sliding prompt attention)" },
    .{ .name = "TF_INKLING2_PREFILL_PROJECTIONS", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 enables paired Mini EXL3 prompt projections)" },
    .{ .name = "TF_INKLING2_PREFILL_EXPERTS", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 enables 128-member Mini EXL3 prompt expert blocks)" },
    .{ .name = "TF_INKLING2_EXL3_MOE_FUSED", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 enables the experimental two-launch Mini EXL3 decode MoE)" },
    .{ .name = "TF_CACHE_EVICT", .scope = .common, .kind = .word, .words = &.{ "main", "decayed_resume" }, .forms = "main or decayed_resume (default main)" },
    .{ .name = "TF_STARTUP_RECEIPT", .scope = .common, .kind = .flag, .forms = "0 or 1 (opt-in startup and first completion receipts)" },
    .{ .name = "TF_SHARED_PRICE_LOG", .scope = .common, .kind = .flag, .forms = "0 or 1 (1 logs the shared plain price, a line a round)" },
    .{ .name = "TF_INKLING2_TOPK_WARP", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 uses the Mini warp router)" },
    .{ .name = "TF_INKLING2_LAZY_HEAD", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 prunes certified losers in Mini greedy decode)" },
    .{ .name = "TF_INKLING2_ATTN_FP8_PREFETCH", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 prefetches Mini FP8 KV in decode)" },
    .{ .name = "TF_INKLING2_DECODE_BATCH", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (batch Mini EXL3 decode attention and residual conv over streams, defaults to sampled-only on sm_120 and sm_121)" },
    .{ .name = "TF_INKLING2_DECODE_KV_CONV_PREP", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (fuse Mini EXL3 decode K/V convolution and cache preparation, default 1 on sm_120 and sm_121)" },
    .{ .name = "TF_INKLING2_DECODE_GATES", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (batch Mini single-stream attention controller roles, default 1 on sm_120 and sm_121)" },
    .{ .name = "TF_INKLING2_EXPERT_SENTINEL", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (omit no-assignment expert IDs from Mini decode groups)" },
    .{ .name = "TF_INKLING2_FP8_TARGET_HEAD", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1: Mini target logits from the E4M3 lazy-head codes; lossy, half the head bytes)" },
    .{ .name = "TF_INKLING2_VERIFY_CAP", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (cap Mini sampled verify width using prior acceptance)" },
    .{ .name = "TF_INKLING2_VERIFY_GRAPHS", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 gives Mini shared verify its own graph cache)" },
    .{ .name = "TF_INKLING2_DRAFT_FP8_LAYERS", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (FP8 Mini draft projections; default 1 for DFlash2 on Blackwell)" },
    .{ .name = "TF_INKLING2_DRAFT_FP8_HEAD", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (FP8 Mini draft head weights; default 1 for DFlash2 on Blackwell)" },
    .{ .name = "TF_INKLING2_DFLASH2_DIR", .scope = .cuda, .kind = .path, .forms = "a local Mini DFlash2 checkpoint directory" },
    .{ .name = "TF_INKLING2_DFLASH2_TRIM_SELECTOR", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1 stores only Mini's real tokenizer rows in both DFlash2 selector codebooks)" },
    .{ .name = "TF_INKLING2_PROMPT_TRIM", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; trim expired last-visit prompt work)" },
    .{ .name = "TF_INKLING2_DFLASH2_HOT", .scope = .cuda, .kind = .u32, .only = &.{ 0, 32768, 49152, 65536 }, .forms = "0, 32768, 49152 or 65536 (default 0; DFlash2 hot vocabulary)" },
    .{ .name = "TF_INKLING2_DFLASH2_RADIX_CHECK", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; compare DFlash2 top-16 implementations)" },
    .{ .name = "TF_INKLING2_DFLASH2_TOP16_RADIX", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; radix DFlash2 top-16)" },
    .{ .name = "TF_INKLING2_DFLASH2_SHARED", .scope = .cuda, .kind = .u32, .only = &.{ 0, 2, 4, 8, 16 }, .forms = "0, 2, 4, 8 or 16 (maximum active streams for Mini DFlash2 shared pricing; default 16)" },
    .{ .name = "TENSORFOLD_DEVICE_CHECK", .scope = .common, .kind = .flag, .forms = "0 or 1 (0 skips serve's device-profile check; default 1)" },
    .{ .name = "TENSORFOLD_MAX_PDF_PAGES", .scope = .common, .kind = .positive, .forms = "a whole number from 1 to 4294967295 (capped by --vision-max-images)" },
    .{ .name = "TENSORFOLD_PARALLEL", .scope = .common, .kind = .parallel, .trim = " \t", .min = 1, .max = 4096, .forms = "a whole number from 1 to 4096, or auto (up to 8 lanes; the --parallel flag wins when present)" },
    .{ .name = "TENSORFOLD_PRESSURE_CACHE_PERCENT", .scope = .common, .kind = .percent, .trim = " \t", .forms = "a whole percentage from 0 to 100" },
    .{ .name = "TENSORFOLD_PREFIX_WAIT_MS", .scope = .common, .kind = .u32, .trim = " \t", .first_digit = true, .forms = "whole milliseconds from 0 to 4294967295 (0 disables waiting)" },
    .{ .name = "TENSORFOLD_RESTORE_PREFETCH", .scope = .common, .kind = .u64, .trim = " \t", .first_digit = true, .forms = "a whole unsigned 64-bit read count (0 disables reading ahead; capped at 65536)" },
    .{ .name = "TENSORFOLD_RESTORE_PREFETCH_GIB", .scope = .common, .kind = .u64, .trim = " \t", .first_digit = true, .forms = "a whole unsigned 64-bit GiB count (capped at 16777216)" },
    .{ .name = "TENSORFOLD_RESTORE_PREFETCH_MS", .scope = .common, .kind = .u64, .trim = " \t", .first_digit = true, .forms = "whole unsigned 64-bit milliseconds (capped at 1099511627776)" },
    .{ .name = "TENSORFOLD_PULL_CONNECT_SECONDS", .scope = .common, .kind = .positive, .trim = " \t", .forms = "whole seconds from 1 to 4294967295 (pull's connect timeout; default 30)" },
    .{ .name = "TENSORFOLD_PULL_STALL_SECONDS", .scope = .common, .kind = .positive, .trim = " \t", .forms = "whole seconds from 1 to 4294967295 (pull's no-progress timeout; default 60)" },
    .{ .name = "TENSORFOLD_TOOL_ID_KEY_FILE", .scope = .common, .kind = .path, .forms = "a path without control characters to a file only its owner can read, holding at least 32 key bytes" },
    .{ .name = "TENSORFOLD_CUDA_KERNELS", .scope = .cuda, .kind = .path, .forms = "a captured kernel set's folder without control characters, or native for the engine's own kernels" },
    .{ .name = "TF_NCCL_LIB", .scope = .cuda, .kind = .path, .forms = "an NCCL library path without control characters, or blank for libnccl.so.2" },
    .{ .name = "TF_CUDA_DEVICE", .scope = .cuda, .kind = .device, .trim = " ", .forms = "a whole GPU ordinal from 0 to 4294967295, or empty for the default" },
    .{ .name = "TF_CUDA_SEGMENTS", .scope = .cuda, .kind = .segments, .trim = " ", .forms = "a whole number from 1 to 4, or empty for the default" },
    .{ .name = "TF_CUDA_CARVEOUT", .scope = .cuda, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_CUDA_CARVEOUT_MIB", .scope = .cuda, .kind = .mib, .forms = "a positive whole MiB count fitting a native byte size, or empty for 1792 MiB" },
    .{ .name = "TF_DSPINE_WINDOW", .scope = .cuda, .kind = .size, .min = 16, .max = 8192, .forms = "a whole row count from 16 to 8192, at most the DSpine drafter's own sliding_window" },
    .{ .name = "TF_DRAFT_NODES", .scope = .cuda, .kind = .size, .forms = "a whole nonnegative native-size node count (capped by the drafter's window)" },
    .{ .name = "TF_QMMF_HALF_BELOW", .scope = .cuda, .kind = .size, .forms = "a whole nonnegative native-size block count (0 disables half tiles)" },
    .{ .name = "TF_QMMF_HALF_BN", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 adds FP4, FP8 and FP8G half tiles below two blocks an SM; default 0)" },
    .{ .name = "TF_QMMF_BN64_NAT_E4M3", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 widens FP8/FP8G qmmf tiles via cvt.rn.bf16x2.e4m3x2 on sm_120+; default 1)" },
    .{ .name = "TENSORFOLD_MEMORY_RESERVE_GIB", .scope = .cuda, .kind = .real, .forms = "a finite GiB amount (the memory budget still bounds it)" },
    .{ .name = "TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS", .scope = .cuda, .kind = .flag, .forms = "0 or 1" },
    .{ .name = "TF_PROMPT_INTERMEDIATE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0)" },
    .{ .name = "TENSORFOLD_UNIFIED_HOST_COUNTS", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (an integrated GPU on Linux: 1 counts /proc/meminfo, 0 the CUDA pool)" },
    .{ .name = "TF_ROCE_GID_INDEX", .scope = .cuda, .kind = .u32, .forms = "a whole GID index from 0 to 2147483647" },
    .{ .name = "TF_ROCE_HCA", .scope = .cuda, .kind = .names, .max = 2, .forms = "one or two RDMA device names, comma-separated (the RoCE all-gather stripes over at most two)" },
    .{ .name = "TF_METAL4_TIMELINE", .scope = .metal, .kind = .u32, .forms = "a whole round count from 0 to 4294967295 (0, the default, stamps nothing; n stamps every stage of n rounds of each kind on a Metal 4 queue and logs them)" },
    .{ .name = "TF_SLIDE_POCKET_KEY", .scope = .slide, .kind = .word, .words = &.{ "auto", "reply", "subject", "both" }, .forms = "auto, reply, subject or both" },
    .{ .name = "TF_SLIDE_POCKET_DUMP", .scope = .slide, .kind = .path, .forms = "a directory path without control characters, where each lesson's read rows are written" },
    .{ .name = "TF_SLIDE_TAKE_OUT_CHECK", .scope = .slide, .kind = .flag, .forms = "0 or 1 (1 takes every kept lesson out again to check the facts before it come back)" },
    .{ .name = "TF_SLIDE_TAP_CHECK", .scope = .slide, .kind = .flag, .forms = "0 or 1 (1 checks tapped rows against a fresh run's)" },
    .{ .name = "TF_SLIDE_FORGET_FAIL", .scope = .hooks, .kind = .u32, .trim = " ", .forms = "a whole fact index from 0 to 4294967295 (0 disables the planted failure)" },
    // 2^31 - 32: GLM's slots, the window and its 32 verify rows (glm/cuda_native.zig's capacity), keep i32 positions
    .{ .name = "TENSORFOLD_API_KEY", .scope = .chat, .kind = .path, .trim = " \t\n\r\x0b\x0c", .forms = "API keys split by commas, without control characters (checked here by tensorfold chat --url)" },
    .{ .name = "HF_TOKEN", .scope = .hub, .kind = .path, .trim = " \t\n\r\x0b\x0c", .forms = "a Hugging Face token without control characters (pull only)" },
    .{ .name = "HUGGING_FACE_HUB_TOKEN", .scope = .hub, .kind = .path, .trim = " \t\n\r\x0b\x0c", .forms = "a Hugging Face token without control characters (pull only)" },
    .{ .name = "HF_TOKEN_PATH", .scope = .hub, .kind = .path, .forms = "a path without control characters to the Hugging Face token file (pull only)" },
} ++ @import("environment_inkling2_prompt.zig").rules;

/// An alias the server refuses at `version` (semantic versions; a pre-release is before its release), else null.
pub fn retired(name: []const u8, version: []const u8) ?Rule {
    for (rules) |r| if (std.mem.eql(u8, name, r.name)) {
        const at = std.SemanticVersion.parse(r.retire orelse return null) catch return null;
        const now = std.SemanticVersion.parse(version) catch return null;
        return if (now.order(at) != .lt) r else null;
    };
    return null;
}
pub fn rule(name: []const u8) Rule {
    for (rules) |r| if (std.mem.eql(u8, name, r.name)) return r;
    @panic("unregistered strict environment parser");
}

/// A compile error unless `name` has a row, so a strict read can never reach `rule`'s panic at run time.
pub fn registered(comptime name: []const u8) void {
    @setEvalBranchQuota(20 * rules.len * 64);
    for (rules) |r| if (std.mem.eql(u8, r.name, name)) return;
    @compileError(name ++ " has no row in platform/environment.zig");
}

/// Null means unset, or blank when the row preserves a legacy blank default, never malformed.
pub fn parse(name: []const u8, raw: ?[]const u8) Error!?u64 {
    const r = rule(name);
    if (std.mem.trim(u8, raw orelse return null, " \t\r\n").len == 0) return if (r.blank_default) null else error.InvalidEnvironment;
    const text = std.mem.trim(u8, raw.?, r.trim);
    if (r.first_digit and (text[0] < '0' or text[0] > '9')) return error.InvalidEnvironment;
    if (r.kind == .word) {
        for (r.words, 0..) |v, i| if (if (r.ignore_case) std.ascii.eqlIgnoreCase(text, v) else std.mem.eql(u8, text, v)) return i;
        return error.InvalidEnvironment;
    }
    // "auto" travels as 0: the caller reads it back through `parallel`, never the raw number
    if (r.kind == .parallel) {
        if (std.ascii.eqlIgnoreCase(text, "auto")) return 0;
        const n = std.fmt.parseInt(u64, text, 10) catch return error.InvalidEnvironment;
        if (n < r.min or n > r.max) return error.InvalidEnvironment;
        return n;
    }
    if (r.kind == .toggle) return toggle(r, text) orelse error.InvalidEnvironment;
    if (r.kind == .names) return try nameCount(r, text);
    // a path travels as 0, its text read by `path`; the file itself is its reader's to check
    if (r.kind == .path) return if (for (text) |ch| {
        if (ch < 0x20 or ch == 0x7f) break true;
    } else false) error.InvalidEnvironment else 0;
    // a real travels as its f64 bits and a range as lo above hi; `value` and `range` decode them
    if (isReal(r.kind)) return @bitCast(try real(r, text));
    if (r.kind == .range) {
        var it = std.mem.splitScalar(u8, text, '-');
        const lo = std.fmt.parseInt(u32, it.next().?, 10) catch return error.InvalidEnvironment;
        const hi = std.fmt.parseInt(u32, it.next() orelse "", 10) catch return error.InvalidEnvironment;
        if (it.next() != null or hi < lo) return error.InvalidEnvironment;
        return @as(u64, lo) << 32 | hi;
    }
    if (r.kind == .flag or r.kind == .bit_width) {
        const a: []const u8 = if (r.kind == .flag) "0" else "4";
        const b: []const u8 = if (r.kind == .flag) "1" else "8";
        if (!std.mem.eql(u8, text, a) and !std.mem.eql(u8, text, b)) return error.InvalidEnvironment;
    }
    const n = std.fmt.parseInt(u64, text, r.base) catch return error.InvalidEnvironment;
    const max: u64 = switch (r.kind) {
        .u32, .positive, .device => std.math.maxInt(u32),
        .percent => 100,
        .size, .mib => std.math.maxInt(usize),
        .segments => 4,
        else => std.math.maxInt(u64),
    };
    if (n > max or n < r.min or n > r.max) return error.InvalidEnvironment;
    if (r.only.len > 0 and std.mem.indexOfScalar(u64, r.only, n) == null) return error.InvalidEnvironment;
    if ((r.kind == .positive or r.kind == .segments or r.kind == .mib) and n == 0) return error.InvalidEnvironment;
    if (r.kind == .mib and n > std.math.maxInt(usize) / (1 << 20)) return error.InvalidEnvironment;
    if (r.kind == .prompt and (n < 128 or n > 2048 or n % 16 != 0)) return error.InvalidEnvironment;
    if (std.mem.eql(u8, name, "TF_ROCE_GID_INDEX") and n > std.math.maxInt(c_int)) return error.InvalidEnvironment;
    return n;
}

/// A comma-separated list's nonblank entries, from one to the row's `max`, without control characters: their count.
fn nameCount(r: Rule, text: []const u8) Error!u64 {
    for (text) |ch| if (ch < 0x20 or ch == 0x7f) return error.InvalidEnvironment;
    var n: u64 = 0;
    var it = std.mem.tokenizeScalar(u8, text, ',');
    while (it.next()) |w| n += @intFromBool(std.mem.trim(u8, w, " ").len != 0);
    return if (n == 0 or n > r.max) error.InvalidEnvironment else n;
}

/// A switch: 0 or 1, or the word forms older readers took, in any case; 0 is off.
fn toggle(r: Rule, text: []const u8) ?u64 {
    if (!r.no_word and std.ascii.eqlIgnoreCase(text, "no")) return null;
    for ([_][]const u8{ "0", "false", "off", "no", "1", "true", "on", "yes" }, 0..) |v, i|
        if (std.ascii.eqlIgnoreCase(text, v)) return i / 4;
    return null;
}

/// Finite only; `.real` is at least 0, `.positive_real` above 0, and a set `max` caps either.
fn real(r: Rule, text: []const u8) Error!f64 {
    const x = std.fmt.parseFloat(f64, text) catch return error.InvalidEnvironment;
    const low = switch (r.kind) {
        .real => x >= 0,
        .positive_real => x > 0,
        else => true,
    };
    if (!std.math.isFinite(x) or !low) return error.InvalidEnvironment;
    if (r.max != std.math.maxInt(u64) and x > @as(f64, @floatFromInt(r.max))) return error.InvalidEnvironment;
    return x;
}

/// A `.path` setting's text is never shown: a key pasted into it by mistake would reach the log.
pub fn describe(a: std.mem.Allocator, name: []const u8, raw: []const u8) ![]const u8 {
    if (rule(name).kind == .path) return std.fmt.allocPrint(a, "{s}: expected {s}", .{ name, rule(name).forms });
    return std.fmt.allocPrint(a, "{s}=\"{f}\": expected {s}", .{ name, std.zig.fmtString(raw), rule(name).forms });
}

/// A registered setting's raw text, for readers that parse it against runtime bounds the table cannot name.
pub fn rawText(name: [:0]const u8) ?[]const u8 {
    return sys.getenv(name);
}

fn checked(name: [:0]const u8, raw: ?[]const u8) Error!?u64 {
    return parse(name, raw) catch {
        if (!@import("builtin").is_test) if (rule(name).kind == .path) std.log.err("{s}: expected {s}", .{ name, rule(name).forms }) else std.log.err("{s}=\"{f}\": expected {s}", .{ name, std.zig.fmtString(raw.?), rule(name).forms });
        return error.InvalidEnvironment;
    };
}
pub fn check(name: [:0]const u8, raw: ?[]const u8) Error!void {
    _ = try checked(name, raw);
}

/// One setting in its reader's type: a switch as bool, a real as a float, any other kind as its whole number.
pub fn value(comptime T: type, name: [:0]const u8, raw: ?[]const u8, default: T) Error!T {
    std.debug.assert(isReal(rule(name).kind) == (@typeInfo(Plain(T)) == .float) and rule(name).kind != .range and rule(name).kind != .path);
    return decode(T, (try checked(name, raw)) orelse return default);
}
fn Plain(comptime T: type) type {
    return if (@typeInfo(T) == .optional) @typeInfo(T).optional.child else T;
}
fn decode(comptime T: type, n: u64) T {
    return switch (@typeInfo(T)) {
        .optional => |o| decode(o.child, n),
        .bool => n != 0,
        .float => @floatCast(@as(f64, @bitCast(n))),
        else => @intCast(n),
    };
}

pub fn read(comptime T: type, name: [:0]const u8, default: T) Error!T {
    return value(T, name, sys.getenv(name), default);
}

/// A `.range` setting's lo and hi, or null when unset or blank.
pub fn range(name: [:0]const u8, raw: ?[]const u8) Error!?[2]u32 {
    const n = (try checked(name, raw)) orelse return null;
    return .{ @intCast(n >> 32), @truncate(n) };
}

/// A `.path` setting's text, or null when unset or blank; nothing is logged, so the caller words the refusal.
pub fn path(name: [:0]const u8, raw: ?[]const u8) Error!?[]const u8 {
    std.debug.assert(rule(name).kind == .path);
    _ = (try parse(name, raw)) orelse return null;
    return std.mem.trim(u8, raw.?, rule(name).trim);
}

/// A `.names` setting's text from the process, or null when unset or blank; a malformed list is logged and refused.
pub fn list(name: [:0]const u8) Error!?[:0]const u8 {
    std.debug.assert(rule(name).kind == .names);
    const raw = sys.getenv(name) orelse return null;
    _ = (try checked(name, raw)) orelse return null;
    return raw;
}

/// One scope's rules in table order, without allocating: the first malformed value is logged and refused.
pub fn checkScope(scope: Scope, environment: anytype) Error!void {
    for (rules) |r| if (r.scope == scope and !masked(r, environment)) {
        _ = try checked(r.name, environment.get(r.name));
    };
}
fn masked(r: Rule, environment: anytype) bool {
    return if (r.alias_of) |canonical| environment.get(canonical) != null else false;
}

/// Every CUDA entry point shares flag precedence, accepted text and diagnostics.
pub fn device(flag: ?u32, raw: ?[]const u8) Error!u32 {
    if (flag) |n| return n;
    return @intCast((try checked("TF_CUDA_DEVICE", raw)) orelse 0);
}

/// TENSORFOLD_PARALLEL's text: the flag wins, else the trimmed setting, else null; bad values are refused by name.
pub fn parallel(flag: ?[]const u8, raw: ?[]const u8) Error!?[]const u8 {
    if (flag) |f| return f;
    _ = try checked("TENSORFOLD_PARALLEL", raw);
    const text = std.mem.trim(u8, raw orelse return null, rule("TENSORFOLD_PARALLEL").trim);
    return if (text.len == 0) null else text;
}

pub const Flags = struct {
    cuda: bool = false,
    metal: bool = false,
    slide: bool = false,
    hooks: bool = false,
    chat: bool = false,
    hub: bool = false,
    device: ?u32 = null,
    segments: ?u32 = null,
    carveout: bool = false,
    /// --parallel named: TENSORFOLD_PARALLEL then stays out of the way, as a flag-named device does.
    parallel_named: bool = false,

    fn includes(f: Flags, scope: Scope) bool {
        return switch (scope) {
            .common => true,
            .cuda => f.cuda,
            .metal => f.metal,
            .slide => f.slide,
            .hooks => f.hooks,
            .chat => f.chat,
            .hub => f.hub,
        };
    }
};

/// The environment is injectable so the actual startup validator runs against host fixtures without a GPU.
pub fn refusal(a: std.mem.Allocator, environment: anytype, flags: Flags) !?[]const u8 {
    for (rules) |r| {
        if (!flags.includes(r.scope) or masked(r, environment)) continue;
        if (std.mem.eql(u8, r.name, "TF_CUDA_DEVICE") and flags.device != null) continue;
        if (std.mem.eql(u8, r.name, "TF_CUDA_SEGMENTS") and flags.segments != null) continue;
        if (std.mem.eql(u8, r.name, "TENSORFOLD_PARALLEL") and flags.parallel_named) continue;
        if (std.mem.eql(u8, r.name, "TF_CUDA_CARVEOUT") and flags.carveout) continue;
        if (std.mem.eql(u8, r.name, "TF_CUDA_CARVEOUT_MIB") and !flags.carveout and
            !std.mem.eql(u8, environment.get("TF_CUDA_CARVEOUT") orelse "0", "1")) continue;
        if (std.mem.eql(u8, r.name, "TF_DRAFT_NODES") and environment.get("TF_NO_TREES") != null) continue;
        const raw = environment.get(r.name) orelse continue;
        _ = parse(r.name, raw) catch return try describe(a, r.name, raw);
    }
    return null;
}
pub const Process = struct {
    pub fn get(_: Process, name: [:0]const u8) ?[]const u8 {
        return sys.getenv(name);
    }
};
test {
    _ = @import("environment_test.zig");
}
