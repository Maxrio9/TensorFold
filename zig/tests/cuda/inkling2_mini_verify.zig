//! Teacher-forced Mini verifier fidelity, using the served graph forward and no-draft target as the oracle.
const std = @import("std");
const cuda = @import("cuda");
const ink = @import("inkling2");
const check = @import("check.zig");

const max_width = 8;
const Row = struct {
    id: []const u8,
    prompt_ids: []const u32,
    generated_ids: []const u32,
    compared_token: ?u32 = null,
};

const Score = struct {
    n: usize = 0,
    hits: usize = 0,
    kl: f64 = 0,
    max_kl: f64 = 0,
    gap: f32 = 0,

    fn add(a: *Score, p: []const f32, q: []const f32) !void {
        var pi: usize = 0;
        var qi: usize = 0;
        for (p, q, 0..) |x, y, i| {
            if (!std.math.isFinite(x) or !std.math.isFinite(y)) return error.NonfiniteLogit;
            if (x > p[pi]) pi = i;
            if (y > q[qi]) qi = i;
        }
        var ps: f64 = 0;
        var qs: f64 = 0;
        var delta: f64 = 0;
        for (p, q) |x, y| {
            const lp = @as(f64, x) - p[pi];
            const lq = @as(f64, y) - q[qi];
            const prob = @exp(lp);
            ps += prob;
            qs += @exp(lq);
            delta += prob * (lp - lq);
        }
        const kl = @max(0, delta / ps + @log(qs / ps));
        a.n += 1;
        a.hits += @intFromBool(pi == qi);
        a.kl += kl;
        a.max_kl = @max(a.max_kl, kl);
        a.gap = @max(a.gap, p[pi] - p[qi]);
    }
};

fn fill(o: *ink.native.Owned, prompt: []const u32, last: bool) !void {
    try o.model.reset(o.stream);
    var at: usize = 0;
    while (at < prompt.len) {
        const end = ink.loop.chunkEnd(at, prompt.len, &.{}, o.model.promptRows(), o.backend.balance_prefill);
        if (std.c.getenv("TF_INKLING2_PROMPT_TRIM")) |flag| if (flag[0] == '1') {
            const keep_from = @max(at, @min(end -| 8, prompt.len -| (2047 + 8)));
            o.model.trim_tail = keep_from - at;
            o.model.trim_pos = at;
        };
        try o.model.forward(&o.kernels, o.stream, prompt[at..end], at, end - at - 1, @intFromBool(last and end == prompt.len), false);
        o.model.trim_tail = 0;
        at = end;
    }
}

fn prefillPaging(gpu: check.Gpu, model: []const u8, context: u32) !ink.native.Paging {
    const kv = @import("core").kv_pool;
    var why: ink.capacity.ConfigWhy = .{};
    var ck = try ink.capacity.Checkpoint.read(gpu.gpa, gpu.io, model, true, null, null, try gpu.ctx.capability(), &why);
    const unified = (try gpu.ctx.attribute(.integrated)) != 0;
    _ = ck.placeHostEmbed(ink.loop.hostEmbed(null, unified), unified);
    ck.prompt_rows = ink.loop.promptRows(ck.exl3);
    const bytes = try ck.allocationsMode(context, .fp8, true);
    const layout: kv.Layout = .{
        .fixed_bytes = bytes.stream(),
        .token_bytes = bytes.global_kv_per_token,
        .page_tokens = ink.native.page_tokens,
        .snap_bytes = 0,
    };
    const count = layout.need(context, 0, ink.native.window_rows);
    return .{
        .layout = layout,
        .pool = .{ .lanes = 1, .snaps = 0, .copied = 0, .pages = count },
        .ready_bytes = bytes.weights() + bytes.state() + count * layout.pageBytes(),
        .prompt_rows = ck.prompt_rows,
    };
}

/// Teacher-force the same prefix through solo and a fixed batch of 16. Use the dense head in both.
pub fn concurrentMargin(gpu: check.Gpu, model: []const u8, fixture: []const u8) !void {
    const count = 16;
    const a = gpu.gpa;
    const data = try std.Io.Dir.cwd().readFileAlloc(gpu.io, fixture, a, .limited(1 << 22));
    defer a.free(data);
    const rows = try std.json.parseFromSlice([]const Row, a, data, .{ .ignore_unknown_fields = true });
    defer rows.deinit();
    var context: usize = 0;
    for (rows.value) |row| {
        if (row.prompt_ids.len == 0 or row.generated_ids.len == 0) return error.BadTeacherFixture;
        context = @max(context, row.prompt_ids.len + row.generated_ids.len);
    }
    if (context == 0) return error.BadTeacherFixture;
    const loaded = try ink.native.open(a, gpu.io, gpu.ctx, model, null, .{ .context = context, .drafts = false, .kv8 = true });
    defer loaded.deinit(loaded.ctx);
    try loaded.reserve(loaded.ctx, count);
    const o = loaded.target;
    const vocab = o.weights.c.text.unpadded_vocab;
    const live: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = o.model.s.logits, .len = count * vocab * 4 };
    const batch = try a.alloc(f32, count * vocab);
    defer a.free(batch);
    for (rows.value) |row| {
        for (0..count) |slot| {
            o.model.slot = slot;
            try fill(o, row.prompt_ids, false);
        }
        o.model.slot = 0;
        try marginRow(o, live, row, vocab, batch);
    }
}

fn marginRow(o: *ink.native.Owned, live: cuda.DeviceBuffer, row: Row, vocab: usize, batch: []f32) !void {
    const count = 16;
    const prefix = try o.gpa.alloc(f32, row.generated_ids.len * vocab);
    defer o.gpa.free(prefix);
    for (row.generated_ids, 0..) |_, i| {
        try o.backend.decode(row.generated_ids[i..][0..1], row.prompt_ids.len + i, false);
        try o.stream.synchronize();
        try live.download(0, std.mem.sliceAsBytes(prefix[i * vocab ..][0..vocab]));
    }
    try fill(o, row.prompt_ids, false);
    var first_flip: ?usize = null;
    var max_diff: f32 = 0;
    var distinct: usize = 0;
    var equal_slots: usize = 0;
    for (row.generated_ids, 0..) |_, i| {
        const tokens = row.generated_ids[i..][0..1];
        const pos = row.prompt_ids.len + i;
        var chains: [count]@TypeOf(o.model).Chain = undefined;
        for (&chains, 0..) |*c, slot| c.* = .{ .slot = slot, .position = pos, .tokens = tokens, .record = false };
        try o.backend.decodeRound(&chains, count, false);
        try o.stream.synchronize();
        try live.download(0, std.mem.sliceAsBytes(batch));
        const solo = prefix[i * vocab ..][0..vocab];
        const got = batch[0..vocab];
        for (1..count) |slot| equal_slots += @intFromBool(std.mem.eql(u8, std.mem.sliceAsBytes(got), std.mem.sliceAsBytes(batch[slot * vocab ..][0..vocab])));
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(solo), std.mem.sliceAsBytes(got))) distinct += 1;
        for (solo, got) |s, b| max_diff = @max(max_diff, @abs(s - b));
        const s = std.mem.indexOfMax(f32, solo);
        const b = std.mem.indexOfMax(f32, got);
        if (s != b and first_flip == null) {
            first_flip = i + 2;
            std.debug.print("MARGIN {s} token={d} solo_id={d} batch_id={d} solo=({d:.7},{d:.7}) batch=({d:.7},{d:.7}) solo_gap={d:.7} batch_gap={d:.7}\n", .{
                row.id, i + 2, s, b, solo[s], solo[b], got[s], got[b], solo[s] - solo[b], got[b] - got[s],
            });
        }
    }
    std.debug.print("MARGIN SUMMARY {s} first_flip={any} distinct={d}/{d} identical_batch_slots={d}/{d} max_abs={d:.7}\n", .{
        row.id, first_flip, distinct, row.generated_ids.len, equal_slots, (count - 1) * row.generated_ids.len, max_diff,
    });
}

/// Export the last prompt position's complete target distribution for cross-build comparisons.
pub fn prefillLogits(gpu: check.Gpu, model: []const u8, fixture: []const u8, output: []const u8, paged: bool) !void {
    const a = gpu.gpa;
    const data = try std.Io.Dir.cwd().readFileAlloc(gpu.io, fixture, a, .limited(1 << 22));
    defer a.free(data);
    const rows = try std.json.parseFromSlice([]const Row, a, data, .{ .ignore_unknown_fields = true });
    defer rows.deinit();
    var context: usize = 0;
    for (rows.value) |row| {
        if (row.prompt_ids.len == 0) return error.BadTeacherFixture;
        context = @max(context, row.prompt_ids.len);
    }
    if (context == 0) return error.BadTeacherFixture;
    const draft = if (std.c.getenv("TF_T1_ORACLE_DRAFTER")) |p| std.mem.span(p) else null;
    if (paged) context = @max(context, 65536);
    const paging = if (paged) try prefillPaging(gpu, model, @intCast(context)) else null;
    const loaded = try ink.native.open(a, gpu.io, gpu.ctx, model, null, .{
        .context = context,
        .drafts = paged or draft != null,
        .drafter = draft,
        .kv8 = true,
        .paging = paging,
    });
    defer loaded.deinit(loaded.ctx);
    const o = loaded.target;
    o.model.capture_taps = draft != null;
    const vocab = o.weights.c.text.unpadded_vocab;
    const logits = try a.alloc(f32, vocab);
    defer a.free(logits);
    const live: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = o.model.s.logits, .len = logits.len * @sizeOf(f32) };
    const f = try std.Io.Dir.cwd().createFile(gpu.io, output, .{});
    defer f.close(gpu.io);
    var buffer: [4096]u8 = undefined;
    var writer = f.writer(gpu.io, &buffer);
    try writer.interface.writeInt(u32, vocab, .little);
    for (rows.value) |row| {
        if (paged) {
            try pagedPrefill(gpu, loaded, row, logits);
        } else {
            try fill(o, row.prompt_ids, true);
            try o.stream.synchronize();
            try live.download(0, std.mem.sliceAsBytes(logits));
        }
        try writer.interface.writeAll(std.mem.sliceAsBytes(logits));
        std.debug.print("PREFILL LOGITS {s} rows={d} vocab={d}\n", .{ row.id, row.prompt_ids.len, vocab });
    }
    try writer.interface.flush();
}

fn pagedPrefill(gpu: check.Gpu, loaded: ink.native.Loaded, row: Row, logits: []f32) !void {
    const lanes = @import("lanes");
    var request = try lanes.Stream.init(gpu.gpa, .{
        .id = row.id,
        .prompt = row.prompt_ids,
        .drafts = false,
        .max_new = @intCast(@max(256, row.generated_ids.len)),
    });
    defer request.deinit(gpu.gpa);
    const b = loaded.backend;
    defer b.release(&request);
    while (!try b.vtable.prefill_step.?(b.ptr, &request, 0)) {}
    const o = loaded.target;
    const src = try o.backend.lastOf(&request);
    try o.stream.synchronize();
    try cuda.memory.download(gpu.d, src, std.mem.sliceAsBytes(logits));
    const token = try b.read(try b.first(&request, row.prompt_ids.len));
    std.debug.print("PAGED GREEDY {s} token={d}\n", .{ row.id, token });
    for (row.generated_ids[0..row.generated_ids.len -| 1], 1..) |id, i|
        _ = try b.read(try b.queue(&request, .{ .value = id }, row.prompt_ids.len + i));
}

/// Dump 64 full-vocab distributions and 256 greedy picks per prompt, optionally on a fixed history.
pub fn decodeLogits(gpu: check.Gpu, model: []const u8, fixture: []const u8, output: []const u8) !void {
    const greedy_steps = 256;
    const logit_steps = 64;
    const Input = struct { id: []const u8, prompt_ids: []const u32, generated_ids: []const u32 = &.{} };
    const a = gpu.gpa;
    const dir = std.Io.Dir.cwd();
    const data = try dir.readFileAlloc(gpu.io, fixture, a, .limited(1 << 22));
    defer a.free(data);
    const rows = try std.json.parseFromSlice([]const Input, a, data, .{});
    defer rows.deinit();
    var context: usize = 0;
    for (rows.value) |row| {
        if (row.prompt_ids.len == 0 or (row.generated_ids.len != 0 and row.generated_ids.len != greedy_steps)) return error.BadTeacherFixture;
        context = @max(context, row.prompt_ids.len + greedy_steps);
    }
    if (context == 0) return error.BadTeacherFixture;
    const loaded = try ink.native.open(a, gpu.io, gpu.ctx, model, null, .{ .context = context, .drafts = false, .kv8 = true });
    defer loaded.deinit(loaded.ctx);
    const o = loaded.target;
    const vocab = o.weights.c.text.unpadded_vocab;
    const logits = try a.alloc(f32, vocab);
    defer a.free(logits);
    const live: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = o.model.s.logits, .len = logits.len * @sizeOf(f32) };
    const f = try dir.createFile(gpu.io, output, .{});
    defer f.close(gpu.io);
    var buffer: [4096]u8 = undefined;
    var writer = f.writer(gpu.io, &buffer);
    try writer.interface.writeInt(u32, vocab, .little);
    for (rows.value) |row| {
        var tokens: [greedy_steps]u32 = undefined;
        try fill(o, row.prompt_ids, true);
        for (&tokens, 0..) |*token, step| {
            try o.stream.synchronize();
            try live.download(0, std.mem.sliceAsBytes(logits));
            if (step > 0 and step <= logit_steps) try writer.interface.writeAll(std.mem.sliceAsBytes(logits));
            var best: usize = 0;
            for (logits, 0..) |value, i| {
                if (!std.math.isFinite(value)) return error.NonfiniteLogit;
                if (value > logits[best]) best = i;
            }
            token.* = @intCast(best);
            if (step + 1 == tokens.len) break;
            const next = if (row.generated_ids.len == 0) token.* else row.generated_ids[step];
            try o.backend.decode(&.{next}, row.prompt_ids.len + step, false);
        }
        std.debug.print("T4 TOKENS {s} {any}\n", .{ row.id, tokens });
    }
    try writer.interface.flush();
}

pub fn run(gpu: check.Gpu, model: []const u8, drafter: []const u8, fixture: []const u8) !void {
    const a = gpu.gpa;
    const data = try std.Io.Dir.cwd().readFileAlloc(gpu.io, fixture, a, .limited(1 << 22));
    defer a.free(data);
    const fixtures = try std.json.parseFromSlice([]const Row, a, data, .{ .ignore_unknown_fields = true });
    defer fixtures.deinit();
    const loaded = try ink.native.open(a, gpu.io, gpu.ctx, model, null, .{ .context = 8704, .drafts = true, .drafter = drafter });
    defer loaded.deinit(loaded.ctx);
    const o = loaded.target;
    if (o.backend.graphs) |*g| std.debug.print("VERIFY GRAPHS AT LOAD held={d} captured={d} eager={d}\n", .{
        g.cache.count(), g.cache.stats.captured, g.cache.stats.eager,
    });
    var caches: [8]cuda.graph_cache.Snapshot = undefined;
    const n_caches = cuda.graph_cache.snapshots(&caches);
    for (caches[0..n_caches]) |*cache| {
        std.debug.print("VERIFY CUDA CACHE {s} held={d} captured={d} replayed={d} eager={d}\n", .{
            cache.name(), cache.counts.held, cache.counts.captured, cache.counts.replayed, cache.counts.eager,
        });
    }
    const v = o.weights.c.text.unpadded_vocab;
    const live: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = o.model.s.logits, .len = max_width * v * 4 };
    const window = try a.alloc(f32, max_width * v);
    defer a.free(window);
    var scores: [max_width]Score = @splat(.{});
    for (fixtures.value) |row| {
        if (row.prompt_ids.len == 0 or row.prompt_ids.len + row.generated_ids.len > o.model.context) return error.BadTeacherFixture;
        if (row.compared_token) |token| {
            if (token >= v) return error.BadTeacherFixture;
            try fill(o, row.prompt_ids, true);
            for (row.generated_ids, 0..) |t, i| try o.backend.decode(&.{t}, row.prompt_ids.len + i, false);
            try o.stream.synchronize();
            const logits = window[0..v];
            try live.download(0, std.mem.sliceAsBytes(logits));
            const high = std.mem.max(f32, logits);
            var more: usize = 0;
            for (logits) |value| more += @intFromBool(value > logits[token]);
            std.debug.print("GREEDY GAP {s} rank={d} margin={d:.6}\n", .{ row.id, 1 + more, high - logits[token] });
            continue;
        }
        const tokens = row.generated_ids;
        if (tokens.len < max_width) return error.BadTeacherFixture;
        try fill(o, row.prompt_ids, false);
        const saved = try o.model.save(o.stream, @intCast(row.prompt_ids.len));
        defer o.model.drop(o.stream, saved);
        const plain = try a.alloc(f32, tokens.len * v);
        defer a.free(plain);
        for (tokens, 0..) |t, i| {
            try o.model.forward(&o.kernels, o.stream, &.{t}, row.prompt_ids.len + i, 0, 1, false);
            try o.stream.synchronize();
            try live.download(0, std.mem.sliceAsBytes(plain[i * v ..][0..v]));
        }
        for (&scores, 1..) |*total, width| {
            try o.model.restore(o.stream, saved);
            o.model.capture_taps = true;
            defer o.model.capture_taps = false;
            var per: Score = .{};
            var i: usize = 0;
            while (i + width <= tokens.len) {
                try o.backend.decode(tokens[i..][0..width], row.prompt_ids.len + i, width > 1);
                try o.stream.synchronize();
                try live.download(0, std.mem.sliceAsBytes(window[0 .. width * v]));
                for (0..width) |j| try per.add(plain[(i + j) * v ..][0..v], window[j * v ..][0..v]);
                // A partially accepted chain rolls the convolution histories back before the next verify.
                const kept = if (width > 1 and (i / width) % 3 == 0) width - 1 else width;
                if (kept < width) try o.model.rewind(&o.kernels, o.stream, kept);
                i += kept;
            }
            total.n += per.n;
            total.hits += per.hits;
            total.kl += per.kl;
            total.max_kl = @max(total.max_kl, per.max_kl);
            total.gap = @max(total.gap, per.gap);
            print(row.id, width, per);
        }
    }
    for (scores, 1..) |score, width| if (score.n != 0) print("TOTAL", width, score);
    if (o.backend.graphs) |*g| std.debug.print("VERIFY GRAPHS AFTER held={d} replayed={d} eager={d}\n", .{
        g.cache.count(), g.cache.stats.replayed, g.cache.stats.eager,
    });
}

/// Compare full-vocabulary next-token distributions from both cache formats on the same history.
pub fn cacheFidelity(gpu: check.Gpu, model: []const u8, fixture: []const u8) !void {
    const a = gpu.gpa;
    const data = try std.Io.Dir.cwd().readFileAlloc(gpu.io, fixture, a, .limited(1 << 22));
    defer a.free(data);
    const fixtures = try std.json.parseFromSlice([]const Row, a, data, .{ .ignore_unknown_fields = true });
    defer fixtures.deinit();
    var context: usize = 0;
    var positions: usize = 0;
    for (fixtures.value) |row| {
        if (row.prompt_ids.len == 0 or row.generated_ids.len == 0) return error.BadTeacherFixture;
        context = @max(context, row.prompt_ids.len + row.generated_ids.len);
        positions += row.generated_ids.len;
    }
    if (positions == 0) return error.BadTeacherFixture;

    var reference: []f32 = &.{};
    defer a.free(reference);
    var candidate: []f32 = &.{};
    defer a.free(candidate);
    for ([_]bool{ false, true }) |kv8| {
        const loaded = try ink.native.open(a, gpu.io, gpu.ctx, model, null, .{ .context = context, .drafts = false, .kv8 = kv8 });
        defer loaded.deinit(loaded.ctx);
        const o = loaded.target;
        const v = o.weights.c.text.unpadded_vocab;
        const live: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = o.model.s.logits, .len = v * 4 };
        if (!kv8) reference = try a.alloc(f32, positions * v) else candidate = try a.alloc(f32, v);
        var total: Score = .{};
        var pos: usize = 0;
        for (fixtures.value) |row| {
            try fill(o, row.prompt_ids, true);
            var per: Score = .{};
            for (row.generated_ids, 0..) |token, i| {
                const expected = reference[pos * v ..][0..v];
                try o.stream.synchronize();
                try live.download(0, std.mem.sliceAsBytes(if (kv8) candidate else expected));
                if (kv8) try per.add(expected, candidate);
                pos += 1;
                if (i + 1 < row.generated_ids.len) try o.backend.decode(&.{token}, row.prompt_ids.len + i, false);
            }
            if (kv8) {
                print(row.id, 1, per);
                total.n += per.n;
                total.hits += per.hits;
                total.kl += per.kl;
                total.max_kl = @max(total.max_kl, per.max_kl);
                total.gap = @max(total.gap, per.gap);
            }
        }
        if (kv8) print("FP8 vs BF16 TOTAL", 1, total);
    }
}

fn print(name: []const u8, width: usize, score: Score) void {
    std.debug.print("VERIFY {s} width={d} top1={d}/{d} mean_kl={e:.7} max_kl={e:.7} max_mismatch_gap={d:.5}\n", .{
        name, width, score.hits, score.n, score.kl / @as(f64, @floatFromInt(score.n)), score.max_kl, score.gap,
    });
}

pub const FidelityMode = enum { reference, candidate, fp8_reference, fp8_candidate, fp8_paged };
const FidelityPosition = struct { id: []const u8, step: usize };

/// Use the served prompt path with draft taps, then force the same continuation through the served decode graphs.
pub fn releaseFidelity(gpu: check.Gpu, mode: FidelityMode, model: []const u8, drafter: []const u8, fixture: []const u8, output: []const u8) !void {
    const a = gpu.gpa;
    const data = try std.Io.Dir.cwd().readFileAlloc(gpu.io, fixture, a, .limited(1 << 22));
    defer a.free(data);
    const fixtures = try std.json.parseFromSlice([]const Row, a, data, .{ .ignore_unknown_fields = true });
    defer fixtures.deinit();
    var context: usize = 0;
    for (fixtures.value) |row| {
        if (row.prompt_ids.len == 0 or row.generated_ids.len < 2) return error.BadTeacherFixture;
        context = @max(context, row.prompt_ids.len + row.generated_ids.len);
    }
    if (context == 0) return error.BadTeacherFixture;
    const candidate = mode == .candidate or mode == .fp8_candidate or mode == .fp8_paged;
    const fp8 = mode != .reference;
    var options: ink.native.Options = .{
        .context = context,
        .drafts = true,
        .drafter = drafter,
        .kv8 = fp8,
    };
    if (mode == .fp8_paged) {
        if (comptime @hasDecl(ink, "loop_pages")) {
            var why: ink.capacity.ConfigWhy = .{};
            const ck = try ink.capacity.Checkpoint.read(a, gpu.io, model, true, drafter, null, try gpu.ctx.capability(), &why);
            const c = try ck.allocationsMode(@intCast(context), .fp8, true);
            const layout: @import("core").kv_pool.Layout = .{
                .fixed_bytes = c.stream(),
                .token_bytes = c.global_kv_per_token,
                .page_tokens = ink.loop_pages.page_tokens,
                .snap_bytes = 0,
            };
            const pages = ink.loop_pages.need(context, 0);
            options.paging = .{
                .layout = layout,
                .pool = .{ .lanes = 1, .snaps = 0, .copied = 0, .pages = pages },
                .ready_bytes = c.weights() + c.state() + pages * layout.pageBytes(),
            };
        } else return error.NoPaging;
    }
    const loaded = try ink.native.open(a, gpu.io, gpu.ctx, model, null, options);
    defer loaded.deinit(loaded.ctx);
    const o = loaded.target;
    const d = if (o.backend.drafter) |*active| active else return error.NoDrafter;
    if (d.* != .dflash2) return error.ExpectedDFlash2;
    if ((o.model.lazy_head != null) != fp8) return error.UnexpectedReleaseHead;
    var lease: @import("core").kv_pool.Lease = .{};
    defer if (comptime @hasDecl(ink, "loop_pages")) {
        o.stream.synchronize() catch {};
        ink.loop_pages.finish(&o.model, &lease);
    };
    if (comptime @hasDecl(ink, "loop_pages")) if (o.model.pages) |*p| {
        var prng = std.Random.DefaultPrng.init(50452);
        prng.random().shuffle(u32, p.pool.free[0..p.pool.nfree]);
        try ink.loop_pages.reserve(&o.model, o.stream, 0, &lease, ink.loop_pages.need(context, 0));
    };
    o.model.capture_taps = true;
    const v = o.weights.c.text.unpadded_vocab;
    const live: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = o.model.s.logits, .len = max_width * v * 4 };
    const logits = try a.alloc(f32, max_width * v);
    defer a.free(logits);
    const compare = try a.alloc(f32, max_width * v);
    defer a.free(compare);

    const dir = std.Io.Dir.cwd();
    const file = if (candidate) try dir.openFile(gpu.io, output, .{}) else try dir.createFile(gpu.io, output, .{});
    defer file.close(gpu.io);
    var buffer: [4096]u8 = undefined;
    var reader = file.reader(gpu.io, &buffer);
    var writer = file.writer(gpu.io, &buffer);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(data, &digest, .{});
    if (candidate) {
        if (try reader.interface.takeInt(u32, .little) != v) return error.ReferenceVocab;
        if (!std.mem.eql(u8, try reader.interface.take(digest.len), &digest)) return error.ReferenceFixture;
    } else {
        try writer.interface.writeInt(u32, v, .little);
        try writer.interface.writeAll(&digest);
    }
    for (fixtures.value) |row| {
        const tokens = row.generated_ids;
        const prompt = row.prompt_ids;
        try o.model.reset(o.stream);
        d.session(0).reset();
        var at: usize = 0;
        while (at < prompt.len) {
            const end = @min(at + o.model.promptRows(), prompt.len);
            try o.model.forward(&o.kernels, o.stream, prompt[at..end], at, end - at - 1, @intFromBool(end == prompt.len), false);
            try d.prefill(0, &o.kernels.glue, o.stream, at, end - at, prompt.len, o.weights.c.text.eps);
            at = end;
        }
        var score: Score = .{};
        try fidelityRows(candidate, o.stream, live, logits[0..v], compare[0..v], &reader.interface, &writer.interface, &score, .{
            .id = row.id,
            .step = 0,
        });
        var lazy_hits: usize = 0;
        var i: usize = 0;
        var width_next: usize = 1;
        while (i + 1 < tokens.len) {
            const width = @min(width_next, tokens.len - 1 - i);
            const pos = prompt.len + i;
            if (width > 1) try d.propose(0, &o.model, &o.kernels, o.stream, tokens[i], width - 1, null);
            try o.backend.decode(tokens[i..][0..width], pos, width > 1);
            try d.absorb(0, &o.kernels.glue, o.stream, o.model.taps.?.buffer, pos, width, o.weights.c.text.eps);
            const dense = logits[0 .. width * v];
            const other = compare[0 .. width * v];
            try fidelityRows(candidate, o.stream, live, dense, other, &reader.interface, &writer.interface, &score, .{
                .id = row.id,
                .step = i + 1,
            });
            if (o.model.lazy_head) |*head| {
                // The greedy head only defines candidate scores. Compare its winner against the dense distribution.
                try head.forwardWithX(o.stream, o.model.s.hidden, o.weights.unembed, o.weights.unembed_x, width, live.ptr, 1);
                try o.stream.synchronize();
                try live.download(0, std.mem.sliceAsBytes(other));
                for (0..width) |j| {
                    const from = j * v;
                    const exact = dense[from..][0..v];
                    const pi = std.mem.indexOfMax(f32, exact);
                    const qi = std.mem.indexOfMax(f32, other[from..][0..v]);
                    lazy_hits += @intFromBool(pi == qi);
                    if (pi != qi) printFidelityMismatch("LAZY", .{ .id = row.id, .step = i + j + 1 }, exact, pi, qi);
                }
            }
            i += width;
            if (candidate or mode == .fp8_reference) width_next = 1 + width_next % max_width;
        }
        if (candidate) {
            print(row.id, 0, score);
            std.debug.print("RELEASE LAZY {s} top1={d}/{d}\n", .{ row.id, lazy_hits, tokens.len - 1 });
        } else std.debug.print("RELEASE REFERENCE {s} positions={d}\n", .{ row.id, tokens.len });
    }
    if (!candidate) try writer.interface.flush();
}

fn fidelityRows(candidate: bool, stream: cuda.Stream, live: cuda.DeviceBuffer, logits: []f32, other: []f32, reader: *std.Io.Reader, writer: *std.Io.Writer, score: *Score, first: FidelityPosition) !void {
    try stream.synchronize();
    try live.download(0, std.mem.sliceAsBytes(logits));
    if (!candidate) return writer.writeAll(std.mem.sliceAsBytes(logits));
    try reader.readSliceAll(std.mem.sliceAsBytes(other));
    const v = live.len / (max_width * @sizeOf(f32));
    for (0..logits.len / v) |j| {
        const offset = j * v;
        const p = other[offset..][0..v];
        const q = logits[offset..][0..v];
        try score.add(p, q);
        const pi = std.mem.indexOfMax(f32, p);
        const qi = std.mem.indexOfMax(f32, q);
        if (pi != qi) printFidelityMismatch("KV", .{ .id = first.id, .step = first.step + j }, p, pi, qi);
    }
}

fn printFidelityMismatch(kind: []const u8, where: FidelityPosition, reference: []const f32, winner: usize, other: usize) void {
    std.debug.print("RELEASE {s} MISMATCH {s} position={d} ref_token={d} candidate_token={d} ref_logit_gap={d:.6}\n", .{
        kind, where.id, where.step, winner, other, reference[winner] - reference[other],
    });
}

/// Compare one-token FP8 solo logits with four shared chains, including mixed widths and partial commits.
pub fn concurrent(gpu: check.Gpu, model: []const u8, fixture: []const u8) !void {
    const a = gpu.gpa;
    const data = try std.Io.Dir.cwd().readFileAlloc(gpu.io, fixture, a, .limited(1 << 22));
    defer a.free(data);
    const fixtures = try std.json.parseFromSlice([]const Row, a, data, .{ .ignore_unknown_fields = true });
    defer fixtures.deinit();
    const count = 4;
    const steps = 64;
    if (fixtures.value.len != count) return error.BadTeacherFixture;
    const loaded = try ink.native.open(a, gpu.io, gpu.ctx, model, null, .{ .context = 8704, .drafts = true });
    defer loaded.deinit(loaded.ctx);
    try loaded.reserve(loaded.ctx, count);
    const o = loaded.target;
    const v = o.weights.c.text.unpadded_vocab;
    const live: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = o.model.s.logits, .len = count * max_width * v * 4 };
    const solo = try a.alloc(f32, count * steps * v);
    defer a.free(solo);
    const batch = try a.alloc(f32, count * max_width * v);
    defer a.free(batch);
    const rows = fixtures.value;
    const pinned = [count]usize{ 3, 0, 2, 1 };
    for (rows, 0..) |row, i| {
        if (row.prompt_ids.len == 0 or row.generated_ids.len < steps or row.prompt_ids.len + steps > o.model.context)
            return error.BadTeacherFixture;
        o.model.slot = 0;
        try fill(o, row.prompt_ids, false);
        for (row.generated_ids[0..steps], 0..) |token, j| {
            try o.backend.decode(&.{token}, row.prompt_ids.len + j, false);
            try o.stream.synchronize();
            try live.download(0, std.mem.sliceAsBytes(solo[(i * steps + j) * v ..][0..v]));
        }
    }
    const Chain = @TypeOf(o.model).Chain;
    const width_sets = [_][count]usize{ .{ 1, 1, 1, 1 }, .{ 1, 2, 4, 8 }, .{ 3, 5, 6, 7 }, .{ 8, 1, 1, 1 } };
    for ([_]bool{ false, true }) |mixed| {
        for (rows, pinned) |row, slot| {
            o.model.slot = slot;
            try fill(o, row.prompt_ids, false);
        }
        var progress: [count]usize = @splat(0);
        var scores: [count]Score = @splat(.{});
        var round_no: usize = 0;
        while (std.mem.min(usize, &progress) < steps) : (round_no += 1) {
            var chains: [count]Chain = undefined;
            var map: [count]usize = undefined;
            var active: usize = 0;
            var total: usize = 0;
            const widths = if (mixed) width_sets[round_no % width_sets.len] else width_sets[0];
            for (rows, pinned, widths, progress, 0..) |row, slot, width, at, i| {
                if (at == steps) continue;
                const n = @min(width, steps - at);
                chains[active] = .{ .slot = slot, .position = row.prompt_ids.len + at, .tokens = row.generated_ids[at..][0..n], .record = n > 1 };
                map[active] = i;
                active += 1;
                total += n;
            }
            try o.backend.decodeRound(chains[0..active], total, mixed);
            try o.stream.synchronize();
            try live.download(0, std.mem.sliceAsBytes(batch[0 .. total * v]));
            var offset: usize = 0;
            for (chains[0..active], map[0..active]) |chain, i| {
                for (0..chain.tokens.len) |j| {
                    const ref = (i * steps + progress[i] + j) * v;
                    const got = (offset + j) * v;
                    try scores[i].add(solo[ref..][0..v], batch[got..][0..v]);
                }
                offset += chain.tokens.len;
                const kept = chain.tokens.len - @intFromBool(chain.record and (round_no + i) % 2 == 0);
                if (kept < chain.tokens.len) {
                    o.model.slot = chain.slot;
                    try o.model.rewind(&o.kernels, o.stream, kept);
                }
                progress[i] += kept;
            }
        }
        for (scores, rows) |score, row| {
            const mean = score.kl / @as(f64, @floatFromInt(score.n));
            std.debug.print("SHARED mixed={} {s} top1={d}/{d} mean_kl={d:.8} max_kl={d:.8} max_top1_gap={d:.6}\n", .{
                mixed, row.id, score.hits, score.n, mean, score.max_kl, score.gap,
            });
            if (score.hits * 100 < score.n * 95 or mean > 0.01 or score.max_kl > 0.1 or score.gap > 0.125)
                return error.MiniConcurrentFidelity;
        }
    }
    if (o.backend.graphs) |*g| std.debug.print("SHARED GRAPHS captured={d} replays={d} eager={d}\n", .{
        g.cache.stats.captured, g.cache.stats.replayed, g.cache.stats.eager,
    });
}
