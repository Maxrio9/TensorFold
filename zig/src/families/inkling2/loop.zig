//! Inkling 2 Mini's loop host layout: 48 private visit caches, whole-state snapshots and one-rank admission.
const std = @import("std");
const config = @import("config.zig");
const plan_ = @import("plan.zig");

pub fn validateLoad(c: *const config.Config, rank: usize, images: bool) !void {
    if (rank != 1) return error.Inkling2LoopOneRankOnly;
    if (images) return error.Inkling2LoopTextOnly;
    const lp = c.text.loop orelse return error.Inkling2LoopRequired;
    if (lp.gate_rank != 64) return error.UnsupportedLoopGateRank;
}

/// The most streams a server may hold with an explicit --parallel. From 16 streams on, a plain round on GB10 reads
/// most routed experts of every visit, so aggregate decode grows with streams (c16 ~220, c32 ~305, c64 ~410 tok/s).
pub const max_slots = 64;
/// The streams a server takes when --parallel is not given (unchanged from the former cap of 16).
pub const auto_slots = 16;
pub const modelopt_prompt_rows: usize = 2048;
pub const exl3_prompt_rows: usize = 8192;

pub fn promptRows(exl3: bool) usize {
    return promptRowsOverride(exl3) orelse modelopt_prompt_rows;
}

pub fn promptRowsOverride(exl3: bool) ?usize {
    if (!exl3) return null;
    return @import("sys").environment.read(?usize, "TF_INKLING2_PREFILL_ROWS", null) catch null;
}

/// 4096 rows give discrete Blackwell cards about 5% more prefill; on unified memory (DGX Spark) they add about 1% and
/// cost pool pages, so it keeps 2048. The planner also drops back to 2048 wherever 4096 would shorten the context.
pub fn defaultPromptRows(exl3: bool, total: u64, capability: u32, unified: bool) usize {
    const tier24 = (24 << 30) - (512 << 20);
    return if (exl3 and capability >= 120 and !unified and total >= tier24) 4096 else modelopt_prompt_rows;
}

pub fn chunkEnd(at: usize, next_mark: usize, reuse: []const u32, max_rows: usize, balanced: bool) usize {
    var boundary = next_mark;
    for (reuse) |token| {
        if (token > at and token < boundary) boundary = token;
    }
    if (!balanced) return @min(boundary, (at / max_rows + 1) * max_rows);
    const remaining = boundary - at;
    const passes = (remaining + max_rows - 1) / max_rows;
    return at + (remaining + passes - 1) / passes;
}

test "default prompt rows widen only on discrete Blackwell cards of 24 GB class and up" {
    const gib: u64 = 1 << 30;
    try std.testing.expectEqual(@as(usize, 4096), defaultPromptRows(true, 32 * gib, 120, false));
    try std.testing.expectEqual(@as(usize, 2048), defaultPromptRows(true, 16 * gib, 120, false));
    try std.testing.expectEqual(@as(usize, 2048), defaultPromptRows(true, 128 * gib, 121, true));
    try std.testing.expectEqual(@as(usize, 2048), defaultPromptRows(true, 24 * gib, 89, false));
    try std.testing.expectEqual(@as(usize, 2048), defaultPromptRows(false, 32 * gib, 120, false));
}

test "balanced prompt chunks finish exactly at the next required boundary" {
    const boundary = 8212;
    var at: usize = 0;
    for ([_]usize{ 1643, 1643, 1642, 1642, 1642 }) |length| {
        const end = chunkEnd(at, boundary, &.{}, 2048, true);
        try std.testing.expectEqual(length, end - at);
        at = end;
    }
    try std.testing.expectEqual(boundary, at);
    try std.testing.expectEqual(@as(usize, 8192), chunkEnd(6144, 16384, &.{ 6144, 8192, 9000 }, 8192, true));
}

pub fn lastLoopKv(flag: bool) bool {
    return flag or (@import("sys").environment.read(bool, "TF_INKLING2_LAST_LOOP_KV", false) catch false);
}

pub fn hostEmbed(flag: ?bool, unified: bool) bool {
    if (flag) |v| return v;
    return @import("sys").environment.read(bool, "TF_INKLING2_HOST_EMBED", !unified) catch !unified;
}

pub const CacheFormat = enum {
    bf16,
    fp8,

    pub fn rowBytes(format: CacheFormat, dim: u32) u64 {
        return switch (format) {
            .bf16 => @as(u64, dim) * 2,
            .fp8 => @as(u64, dim) + @sizeOf(f32),
        };
    }
};

pub const SnapshotSlot = struct {
    kv_offset: u64,
    kv_bytes: u64,
    conv_offset: u64,
    conv_bytes: u64,
    global_offset: u64 = 0,
    global_row: u64 = 0,
};

/// Each visit has its own convolution state. Last-loop mode shares KV across main-path visits to the same layer.
pub const CacheLayout = struct {
    slots: [config.max_visits]SnapshotSlot,
    n: u32,
    bytes: u64,
    format: CacheFormat,
    rows_per_pass: usize,
    global_bytes_per_token: u64,

    pub fn init(c: *const config.Text, p: *const plan_.Plan, context: u32, format: CacheFormat, rows_per_pass: usize) !CacheLayout {
        return makeWithModeGuided(c, p, context, format, rows_per_pass, false, false, false);
    }

    pub fn initPaged(c: *const config.Text, p: *const plan_.Plan, context: u32, format: CacheFormat, rows_per_pass: usize) !CacheLayout {
        return makeWithModeGuided(c, p, context, format, rows_per_pass, true, false, false);
    }

    pub fn makeWithMode(c: *const config.Text, p: *const plan_.Plan, context: u32, format: CacheFormat, rows_per_pass: usize, paged: bool, last_loop: bool) !CacheLayout {
        return makeWithModeGuided(c, p, context, format, rows_per_pass, paged, last_loop, false);
    }

    pub fn makeWithModeGuided(c: *const config.Text, p: *const plan_.Plan, context: u32, format: CacheFormat, rows_per_pass: usize, paged: bool, last_loop: bool, reference: bool) !CacheLayout {
        if (context == 0 or context > c.max_context or p.n_visits != c.visitCount() or
            rows_per_pass == 0 or rows_per_pass > exl3_prompt_rows) return error.BadLoopCache;
        var out: CacheLayout = undefined;
        out.n = p.n_visits;
        if (reference) {
            const core = c.loop orelse return error.BadLoopCache;
            if (core.passes < 2 or core.core_end >= c.layers) return error.BadLoopCache;
            out.n += c.layers - core.core_end;
            if (out.n > out.slots.len) return error.BadLoopCache;
        }
        out.format = format;
        out.rows_per_pass = rows_per_pass;
        out.bytes = 0;
        out.global_bytes_per_token = 0;
        var global_offset: u64 = 0;
        const KvAlloc = struct { kv_offset: u64, kv_bytes: u64, global_offset: u64, global_row: u64 };
        var seen: [config.max_layers]?KvAlloc = @splat(null);
        const conv_values = 3 * (2 * @as(u64, c.local.kv * c.local.dim) + 2 * @as(u64, c.hidden));
        for (0..out.n) |i| {
            const main_visit = i < p.n_visits;
            const visit = if (main_visit) p.visits[i] else p.referenceVisit(@intCast(i), c.loop.?);
            const layer = p.layers[visit.layer];
            const rows: u32 = @intCast(@min(rows_per_pass, context));
            const global = paged and layer.kind == .global;
            // The recurrence rounds each site then widens its complete state to FP32 before the FMAs.
            const conv = try std.math.mul(u64, conv_values, 4);
            // Reference coda slots stay isolated from pass-3 coda KV even under last_loop_kv.
            if (last_loop and main_visit) {
                if (seen[visit.layer]) |prev| {
                    out.slots[i] = .{
                        .kv_offset = prev.kv_offset,
                        .kv_bytes = prev.kv_bytes,
                        .conv_offset = 0,
                        .conv_bytes = conv,
                        .global_offset = prev.global_offset,
                        .global_row = prev.global_row,
                    };
                    continue;
                }
            }
            const tokens = if (layer.kind == .global)
                (if (global) 0 else std.mem.alignForward(u32, context, 64))
            else
                std.mem.alignForward(u32, c.window + rows - 1, 64);
            const row = 2 * layer.heads.kv * format.rowBytes(layer.heads.dim);
            const kv = try std.math.mul(u64, tokens, row);
            const alloc: KvAlloc = .{
                .kv_offset = out.bytes,
                .kv_bytes = kv,
                .global_offset = global_offset,
                .global_row = if (global) row else 0,
            };
            if (last_loop and main_visit) seen[visit.layer] = alloc;
            out.slots[i] = .{
                .kv_offset = alloc.kv_offset,
                .kv_bytes = alloc.kv_bytes,
                .conv_offset = 0,
                .conv_bytes = conv,
                .global_offset = alloc.global_offset,
                .global_row = alloc.global_row,
            };
            if (global) global_offset += row;
            if (layer.kind == .global) out.global_bytes_per_token += row;
            out.bytes = try std.math.add(u64, out.bytes, kv);
        }
        var conv_offset = out.bytes;
        for (out.slots[0..out.n]) |*slot| {
            slot.conv_offset = conv_offset;
            conv_offset = try std.math.add(u64, conv_offset, slot.conv_bytes);
        }
        out.bytes = conv_offset;
        return out;
    }

    pub fn globalBytesPerToken(p: *const plan_.Plan, format: CacheFormat, last_loop: bool) u64 {
        var seen: [config.max_layers]bool = @splat(false);
        var bytes: u64 = 0;
        for (p.visits[0..p.n_visits]) |visit| {
            if (last_loop and seen[visit.layer]) continue;
            seen[visit.layer] = true;
            const layer = p.layers[visit.layer];
            if (layer.kind == .global) bytes += 2 * layer.heads.kv * format.rowBytes(layer.heads.dim);
        }
        return bytes;
    }

    pub fn at(l: *const CacheLayout, visit: u32) SnapshotSlot {
        return l.slots[visit];
    }
};

/// The serial lane adapter's admission rule. One request occupies one complete 48-visit stream.
pub const Admission = struct {
    context: u32,

    pub fn fits(a: Admission, prompt: u32, max_tokens: u32) bool {
        return prompt <= a.context and max_tokens <= a.context - prompt;
    }
};

/// A prompt-cache save or restore copies every byte of this layout, including all four convolution recurrences.
pub fn snapshotBytes(l: *const CacheLayout) u64 {
    return l.bytes;
}

pub const Snapshot = struct {
    bytes: []u8,

    pub fn save(gpa: std.mem.Allocator, state: []const u8, l: *const CacheLayout) !Snapshot {
        if (state.len != l.bytes) return error.BadLoopSnapshot;
        return .{ .bytes = try gpa.dupe(u8, state) };
    }

    pub fn restore(s: *const Snapshot, state: []u8, l: *const CacheLayout) !void {
        if (s.bytes.len != l.bytes or state.len != l.bytes) return error.BadLoopSnapshot;
        @memcpy(state, s.bytes);
    }

    pub fn deinit(s: *Snapshot, gpa: std.mem.Allocator) void {
        gpa.free(s.bytes);
        s.* = undefined;
    }
};

test "a saved prompt restores every visit byte and owns its copy" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var why: config.Why = .{};
    const c = try config.parse(arena.allocator(), @import("config_test.zig").mini, &why);
    var prec: [24]plan_.Precision = @splat(.nvfp4);
    const p = try plan_.build(&c.text, &prec);
    const layout = try CacheLayout.init(&c.text, &p, 1, .bf16, modelopt_prompt_rows);
    const state = try std.testing.allocator.alloc(u8, @intCast(layout.bytes));
    defer std.testing.allocator.free(state);
    for (state, 0..) |*v, i| v.* = @truncate(i * 29 + 7);
    var saved = try Snapshot.save(std.testing.allocator, state, &layout);
    defer saved.deinit(std.testing.allocator);
    @memset(state, 0xa5);
    try saved.restore(state, &layout);
    try std.testing.expectEqualSlices(u8, saved.bytes, state);
    try std.testing.expectError(error.BadLoopSnapshot, Snapshot.save(std.testing.allocator, state[0 .. state.len - 1], &layout));
}

test "Mini has 48 independent KV and convolution slots and a whole-state snapshot" {
    const config_test = @import("config_test.zig");
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var why: config.Why = .{};
    const c = try config.parse(a, config_test.mini, &why);
    var prec: [24]plan_.Precision = @splat(.nvfp4);
    const p = try plan_.build(&c.text, &prec);
    const layout = try CacheLayout.init(&c.text, &p, 1_048_576, .bf16, modelopt_prompt_rows);
    try std.testing.expectEqual(@as(u32, 48), layout.n);
    try std.testing.expectEqual(@as(u64, 3072 * 2 * 8 * 128 * 2), layout.at(0).kv_bytes);
    try std.testing.expectEqual(@as(u64, 1_048_576 * 2 * 8 * 128 * 2), layout.at(5).kv_bytes);
    try std.testing.expectEqual(@as(u64, 34_866_888_704), layout.bytes);
    try std.testing.expectEqual(layout.bytes, snapshotBytes(&layout));
    try std.testing.expect((Admission{ .context = 8192 }).fits(8000, 192));
    try std.testing.expectEqual(@as(u64, 79_872), layout.at(0).conv_bytes);
}

test "Mini loop load is one-rank text-only with rank-64 gated controllers" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var why: config.Why = .{};
    const c = try config.parse(arena.allocator(), @import("config_test.zig").mini, &why);
    try validateLoad(&c, 1, false);
    try std.testing.expectError(error.Inkling2LoopOneRankOnly, validateLoad(&c, 2, false));
    try std.testing.expectError(error.Inkling2LoopTextOnly, validateLoad(&c, 1, true));
}

test "pass two resets and only completed passes with a successor capture message banks" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var why: config.Why = .{};
    const c = try config.parse(arena.allocator(), @import("config_test.zig").mini, &why);
    var prec: [24]plan_.Precision = @splat(.nvfp4);
    const p = try plan_.build(&c.text, &prec);
    const lp = c.text.loop.?;
    var banks: u32 = 0;
    for (p.visits[0..p.n_visits]) |visit| {
        if (visit.pass == 2 and visit.layer == lp.core_start) try std.testing.expect(visit.hasMessages());
        if (visit.pass > 0 and visit.pass < lp.passes and visit.layer + 1 == lp.core_end) banks += 1;
    }
    try std.testing.expectEqual(lp.passes - 1, banks);
}

test "pass snapshots and rollback layout cover every visit" {
    const config_test = @import("config_test.zig");
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var why: config.Why = .{};
    const c = try config.parse(arena.allocator(), config_test.mini, &why);
    var precisions: [24]plan_.Precision = @splat(.nvfp4);
    const p = try plan_.build(&c.text, &precisions);
    const layout = try CacheLayout.init(&c.text, &p, 4096, .bf16, modelopt_prompt_rows);
    try std.testing.expectEqual(@as(u32, 48), layout.n);
    try std.testing.expect(layout.at(17).kv_offset != layout.at(29).kv_offset);
    try std.testing.expectEqual(@as(u64, layout.at(46).conv_offset + layout.at(46).conv_bytes), layout.at(47).conv_offset);
}

test "FP8 holds one E4M3 code per value and one FP32 scale per head row of every visit" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var why: config.Why = .{};
    const c = try config.parse(arena.allocator(), @import("config_test.zig").mini, &why);
    const p = try plan_.build(&c.text, &(@as([24]plan_.Precision, @splat(.nvfp4))));
    const bf16 = try CacheLayout.init(&c.text, &p, 8705, .bf16, modelopt_prompt_rows);
    const fp8 = try CacheLayout.init(&c.text, &p, 8705, .fp8, modelopt_prompt_rows);
    var end: u64 = 0;
    for (fp8.slots[0..fp8.n], bf16.slots[0..bf16.n]) |small, wide| {
        try std.testing.expectEqual(end, small.kv_offset);
        try std.testing.expectEqual(wide.kv_bytes / 256 * 132, small.kv_bytes);
        try std.testing.expectEqual(wide.conv_bytes, small.conv_bytes);
        end += small.kv_bytes;
    }
    try std.testing.expectEqual(end, fp8.at(0).conv_offset);
    try std.testing.expectEqual(@as(u64, 64 * 16896), (try CacheLayout.init(&c.text, &p, 8769, .fp8, modelopt_prompt_rows)).bytes - fp8.bytes);
}

test "last_loop halves global KV per token while keeping 48 pass-local conv states" {
    const config_test = @import("config_test.zig");
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var why: config.Why = .{};
    const c = try config.parse(arena.allocator(), config_test.mini, &why);
    const p = try plan_.build(&c.text, &(@as([24]plan_.Precision, @splat(.nvfp4))));
    try std.testing.expectEqual(@as(u64, 16_896), CacheLayout.globalBytesPerToken(&p, .fp8, false));
    try std.testing.expectEqual(@as(u64, 8_448), CacheLayout.globalBytesPerToken(&p, .fp8, true));
    try std.testing.expectEqual(@as(u64, 32_768), CacheLayout.globalBytesPerToken(&p, .bf16, false));
    try std.testing.expectEqual(@as(u64, 16_384), CacheLayout.globalBytesPerToken(&p, .bf16, true));
    const per = try CacheLayout.makeWithMode(&c.text, &p, 1_048_576, .fp8, modelopt_prompt_rows, true, false);
    const last = try CacheLayout.makeWithMode(&c.text, &p, 1_048_576, .fp8, modelopt_prompt_rows, true, true);
    // Visits 11 and 23 share layer 11 KV and keep separate convolution states.
    try std.testing.expectEqual(last.at(11).global_offset, last.at(23).global_offset);
    try std.testing.expect(per.at(11).global_offset != per.at(23).global_offset);
    try std.testing.expect(last.at(11).conv_offset != last.at(23).conv_offset);

    const guided = try CacheLayout.makeWithModeGuided(&c.text, &p, 1_048_576, .fp8, modelopt_prompt_rows, true, false, true);
    const guided_last = try CacheLayout.makeWithModeGuided(&c.text, &p, 1_048_576, .fp8, modelopt_prompt_rows, true, true, true);
    try std.testing.expectEqual(@as(u32, 54), guided.n);
    try std.testing.expectEqual(@as(u32, 54), guided_last.n);
    try std.testing.expectEqual(@as(u64, 9 * 2 * 8 * CacheFormat.fp8.rowBytes(128)), guided.global_bytes_per_token);
    try std.testing.expectEqual(@as(u64, 5 * 2 * 8 * CacheFormat.fp8.rowBytes(128)), guided_last.global_bytes_per_token);
    // Reference coda layer 23 (slot 53) stays isolated from pass-3 layer 23 (slot 47) even under last_loop.
    try std.testing.expect(guided_last.at(53).global_offset != guided_last.at(47).global_offset);
    try std.testing.expect(guided_last.at(53).conv_offset != guided_last.at(47).conv_offset);
}
