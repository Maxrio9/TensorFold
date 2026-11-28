//! Measure greedy draft acceptance on a frozen target history at the same maximum depth.
const std = @import("std");
const cuda = @import("cuda");
const ink = @import("inkling2");
const check = @import("check.zig");

const Row = struct {
    id: []const u8,
    prompt_ids: []const u32,
    generated_ids: []const u32,
};

pub fn run(gpu: check.Gpu, model: []const u8, drafter: []const u8, fixture: []const u8) !void {
    const a = gpu.gpa;
    const io = gpu.io;
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, fixture, a, .limited(1 << 22));
    defer a.free(bytes);
    const rows = try std.json.parseFromSlice([]const Row, a, bytes, .{});
    defer rows.deinit();
    const loaded = try ink.native.open(a, io, gpu.ctx, model, null, .{ .context = 8704, .drafts = true, .drafter = drafter });
    defer loaded.deinit(loaded.ctx);
    const o = loaded.target;
    const d = if (o.backend.drafter) |*draft| draft else return error.NoDrafter;
    if (d.* != .dflash2) return error.ExpectedDFlash2;
    const m = &o.model;
    const s = o.stream;
    m.capture_taps = true;
    const session = d.session(0);
    for (rows.value) |row| {
        const tokens = row.generated_ids;
        if (row.prompt_ids.len == 0 or tokens.len < 2 or row.prompt_ids.len + tokens.len > m.context) return error.BadDraftFixture;
        try m.reset(s);
        session.reset();
        var at: usize = 0;
        while (at < row.prompt_ids.len) {
            const end = @min(at + ink.native.prompt_rows, row.prompt_ids.len);
            try m.forward(&o.kernels, s, row.prompt_ids[at..end], at, 0, 0, false);
            try d.prefill(0, &o.kernels.glue, s, at, end - at, row.prompt_ids.len, o.weights.c.text.eps);
            at = end;
        }

        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        var accepted: usize = 0;
        var rounds: usize = 0;
        var i: usize = 0;
        while (i + 1 < tokens.len) {
            const n = @min(7, tokens.len - i - 1);
            try d.propose(0, m, &o.kernels, s, tokens[i], n, null);
            const held = session.held[0..n];
            hasher.update(std.mem.sliceAsBytes(held));
            var keep: usize = 0;
            while (keep < n and held[keep] == tokens[i + 1 + keep]) : (keep += 1) {}
            accepted += keep;
            rounds += 1;
            const end = i + 1 + keep;
            try m.forward(&o.kernels, s, tokens[i..end], at + i, 0, 0, false);
            try d.absorb(0, &o.kernels.glue, s, m.taps.?.buffer, at + i, end - i, o.weights.c.text.eps);
            i = end;
        }
        var digest: [32]u8 = undefined;
        hasher.final(&digest);
        const rate = @as(f64, @floatFromInt(accepted)) / @as(f64, @floatFromInt(rounds));
        std.debug.print("DRAFT ACCEPTANCE {s} accepted={d} rounds={d} per_round={d:.6} proposals={s}\n", .{
            row.id, accepted, rounds, rate, &std.fmt.bytesToHex(digest, .lower),
        });
    }
}

pub fn batchParity(gpu: check.Gpu, model: []const u8, drafter: []const u8) !void {
    const loaded = try ink.native.open(gpu.gpa, gpu.io, gpu.ctx, model, null, .{
        .context = 128,
        .drafts = true,
        .drafter = drafter,
    });
    defer loaded.deinit(loaded.ctx);
    const o = loaded.target;
    const d = if (o.backend.drafter) |*draft| draft else return error.NoDrafter;
    if (d.* != .dflash2) return error.ExpectedDFlash2;
    const m = &o.model;
    const k = &o.kernels;
    const s = o.stream;
    try d.reserve(8);
    var rules = try cuda.DeviceBuffer.alloc(gpu.d, 8 * @sizeOf(cuda.sample.Rule));
    defer rules.free();
    const history = [_]u32{ 19, 234, 1546, 18, 42, 512, 2309, 71, 10, 118, 900, 67, 701, 55, 1064, 4 };
    m.capture_taps = true;
    try m.forward(k, s, &history, 0, 0, 0, false);
    for (0..8) |slot| {
        const len = history.len - 2 * slot;
        try d.absorb(slot, &k.glue, s, m.taps.?.buffer, 0, len, m.w.c.text.eps);
    }

    const graphs = &d.dflash2.graphs.?;
    const Proposal = @TypeOf(d.*).Proposal;
    var compared: usize = 0;
    for ([_]usize{ 4, 8 }) |batch| {
        for ([_]u8{ 0x00, 0xff, 0xaa }) |mask| {
            for (0..2) |replay| {
                var proposals: [8]Proposal = undefined;
                var expected: [8][7]u32 = undefined;
                for (0..batch) |lane| {
                    const slot = (3 * lane + 2 + replay) % batch;
                    const rule: cuda.sample.Rule = .{
                        .seed = 0x3d6a17 + 7 * slot + replay,
                        .inv_t = 1.25,
                        .top_p = 0.92,
                        .near = 12,
                        .min_log = -4,
                        .top_k = if (slot % 2 == 0) 0 else 8,
                    };
                    const offset = slot * @sizeOf(cuda.sample.Rule);
                    try rules.uploadAsync(offset, std.mem.asBytes(&rule), s.handle);
                    const sampled = mask & (@as(u8, 1) << @intCast(lane)) != 0;
                    const pending = history[slot + 8 * replay];
                    const ptr = if (sampled) rules.ptr + offset else null;
                    proposals[lane] = .{ .slot = slot, .pending = pending, .n = 7, .rule = ptr };
                    try d.propose(slot, m, k, s, pending, 7, ptr);
                    expected[lane] = d.session(slot).held[0..7].*;
                    try d.proposeBatch(m, k, s, proposals[lane..][0..1]);
                    try expectPath(1, mask, slot, &expected[lane], d.session(slot).held[0..d.session(slot).held_len]);
                    compared += 1;
                }

                const before = if (replay == 0) graphs.stats.captured else graphs.stats.replayed;
                try d.proposeBatch(m, k, s, proposals[0..batch]);
                const after = if (replay == 0) graphs.stats.captured else graphs.stats.replayed;
                try check.expect(after == before + 1, "batch={d} mask={b} graph capture/replay {d}", .{ batch, mask, replay });
                for (proposals[0..batch], expected[0..batch]) |r, want| {
                    const session = d.session(r.slot);
                    try expectPath(batch, mask, r.slot, &want, session.held[0..session.held_len]);
                    compared += 1;
                }
            }
        }
    }
    std.debug.print("DFlash2 batch parity: {d} seven-token paths matched serial proposals\n", .{compared});
}

fn expectPath(batch: usize, mask: u8, slot: usize, want: []const u32, got: []const u32) !void {
    try check.expect(std.mem.eql(u32, want, got), "batch={d} mask={b} slot={d}: expected {any}, got {any}", .{
        batch, mask, slot, want, got,
    });
}
