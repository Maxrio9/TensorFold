//! Compare the extra coda with an independently scheduled one-pass model and score fixed continuations.
const std = @import("std");
const cuda = @import("cuda");
const ink = @import("inkling2");
const kv = @import("core").kv_pool;
const check = @import("check.zig");
const pages = ink.loop_pages;
const Owned = ink.native.Owned;
const Model = @FieldType(Owned, "model");
const Row = struct { id: []const u8, category: []const u8, prompt_ids: []const u32, generated_ids: []const u32 };
const width = 4;

fn onePass(o: *const Owned) @FieldType(Owned, "weights") {
    var weights = o.weights;
    const core = weights.c.text.loop.?;
    weights.c.text.loop.?.passes = 1;
    const coda = weights.p.n_visits - (weights.c.text.layers - core.core_end);
    for (core.core_end..weights.c.text.layers, coda..) |to, from| {
        weights.p.visits[to] = weights.p.visits[from];
        weights.p.visits[to].cache_slot = @intCast(to);
    }
    weights.p.n_visits = weights.c.text.layers;
    return weights;
}

fn reserve(o: *Owned, m: *Model, lease: *kv.Lease) !void {
    try pages.reserve(m, o.stream, 0, lease, pages.need(m.context, 0));
}

fn download(o: *Owned, ptr: u64, out: []f32) !void {
    try o.stream.synchronize();
    try cuda.memory.download(o.model.d, ptr, std.mem.sliceAsBytes(out));
}

fn measure(logits: []const f32, token: u32) !struct { logp: f64, margin: f64 } {
    var first: f64 = -std.math.inf(f64);
    var second = first;
    for (logits) |z| {
        if (!std.math.isFinite(z)) return error.NonfiniteLogit;
        second = @max(second, @min(z, first));
        first = @max(first, z);
    }
    var sum: f64 = 0;
    for (logits) |z| sum += @exp(@as(f64, z) - first);
    return .{ .logp = @as(f64, logits[token]) - first - @log(sum), .margin = (1 - @exp(second - first)) / sum };
}

fn checkExclusions(o: *Owned, m: *Model, base: []const f32, out: []f32, vocab: usize) !void {
    const control = 199_998;
    var flags = try cuda.DeviceBuffer.alloc(o.model.d, 256);
    defer flags.free();
    try m.upload(o.stream, flags.ptr, &.{ 0, 1 });
    var skip = m.loopcd;
    skip.skip_rows = flags.ptr;
    try m.upload(o.stream, m.s.logits, std.mem.sliceAsBytes(base[0 .. 2 * vocab]));
    try skip.apply(&o.kernels, o.stream, m.s.logits, 2, @intCast(vocab));
    try download(o, m.s.logits, out[0 .. 2 * vocab]);
    const ordinary_changed = !std.mem.eql(f32, base[0..control], out[0..control]);
    const untouched = std.mem.eql(u8, std.mem.sliceAsBytes(base[control .. 2 * vocab]), std.mem.sliceAsBytes(out[control .. 2 * vocab]));
    const before = try measure(base[0..vocab], control);
    const after = try measure(out[0..vocab], control);
    const delta = @abs(before.logp - after.logp);
    std.debug.print("EXCLUSIONS thinking/control_bitwise={} ordinary_changed={} control_logp_error={d:.9}\n", .{ untouched, ordinary_changed, delta });
    try check.expect(untouched and ordinary_changed and delta < 0.00002, "LoopCD-Logits exclusions", .{});
}

fn ordinaryOffset(p: []const f32, ref: []const f32, w: f64, ordinary: usize) f64 {
    if (ordinary >= p.len or w == 0) return 0;
    var first: f64 = -std.math.inf(f64);
    for (p) |z| first = @max(first, z);
    var mass_ord: f64 = 0;
    var peak: f64 = -std.math.inf(f64);
    for (p[0..ordinary], ref[0..ordinary]) |z3, zref| {
        mass_ord += @exp(@as(f64, z3) - first);
        peak = @max(peak, @as(f64, z3) + w * (@as(f64, z3) - zref));
    }
    var guided_sum: f64 = 0;
    for (p[0..ordinary], ref[0..ordinary]) |z3, zref| {
        guided_sum += @exp((@as(f64, z3) + w * (@as(f64, z3) - zref)) - peak);
    }
    return (first - peak) + (@log(mass_ord) - @log(guided_sum));
}

fn verifyRun(o: *Owned, fixture: []const Row, context: usize) !void {
    const a = o.gpa;
    const count = pages.need(context, 0);
    const rows = ink.loop.promptRows(o.weights.c.exl3);
    var weights_one = onePass(o);
    var single = try Model.initWithPagesGuided(a, o.model.d, o.stream, &weights_one, context, .fp8, count, false, rows, 0, false);
    defer single.deinit();
    var strong = try Model.initWithPagesGuided(a, o.model.d, o.stream, &o.weights, context, .fp8, count, false, rows, 0, false);
    defer strong.deinit();
    var guided = try Model.initWithPagesGuided(a, o.model.d, o.stream, &o.weights, context, .fp8, count, false, rows, 0.5, false);
    defer guided.deinit();
    var l0: kv.Lease = .{};
    var l1: kv.Lease = .{};
    var l2: kv.Lease = .{};
    defer pages.finish(&single, &l0);
    defer pages.finish(&strong, &l1);
    defer pages.finish(&guided, &l2);
    try reserve(o, &single, &l0);
    try reserve(o, &strong, &l1);
    try reserve(o, &guided, &l2);
    const v = o.weights.c.text.unpadded_vocab;
    const ref = try a.alloc(f32, width * v);
    defer a.free(ref);
    const alt = try a.alloc(f32, width * v);
    defer a.free(alt);
    const main = try a.alloc(f32, width * v);
    defer a.free(main);
    const guided05 = try a.alloc(f32, width * v);
    defer a.free(guided05);
    const guided03 = try a.alloc(f32, width * v);
    defer a.free(guided03);

    var reference_hash = std.crypto.hash.sha2.Sha256.init(.{});
    var actual_hash = std.crypto.hash.sha2.Sha256.init(.{});
    var count_rows: usize = 0;
    var different_rows: usize = 0;
    var control_mismatches: usize = 0;
    var max_ref_delta: f32 = 0;
    var max_formula_delta: f64 = 0;
    var max_control_logp_delta: f64 = 0;
    for (fixture) |r| {
        const prefix = r.prompt_ids[0 .. r.prompt_ids.len - 1];
        for ([_]*Model{ &single, &strong, &guided }) |m| {
            try m.reset(o.stream);
            if (prefix.len > 0) try m.forward(&o.kernels, o.stream, prefix, 0, 0, 0, false);
        }
        const input = try a.alloc(u32, r.generated_ids.len);
        defer a.free(input);
        input[0] = r.prompt_ids[r.prompt_ids.len - 1];
        @memcpy(input[1..], r.generated_ids[0 .. input.len - 1]);
        var i: usize = 0;
        while (i < input.len) {
            const n = @min(width, input.len - i);
            const position = prefix.len + i;
            for ([_]*Model{ &single, &strong, &guided }) |m|
                try m.forward(&o.kernels, o.stream, input[i..][0..n], position, 0, n, false);
            try download(o, single.s.logits, ref[0 .. n * v]);
            try download(o, guided.loopcd.reference, alt[0 .. n * v]);
            try download(o, guided.s.logits, guided05[0 .. n * v]);
            try download(o, strong.s.logits, main[0 .. n * v]);
            try guided.copy(o.stream, guided.s.logits, strong.s.logits, n * v * @sizeOf(f32));
            var w03 = guided.loopcd;
            w03.weight = 0.3;
            try w03.apply(&o.kernels, o.stream, guided.s.logits, n, v);
            try download(o, guided.s.logits, guided03[0 .. n * v]);
            for (0..n) |j| {
                const expected = ref[j * v ..][0..v];
                const actual = alt[j * v ..][0..v];
                const p = main[j * v ..][0..v];
                const at05 = guided05[j * v ..][0..v];
                const at03 = guided03[j * v ..][0..v];
                const token = r.generated_ids[i + j];
                const expected_bytes = std.mem.sliceAsBytes(expected);
                const actual_bytes = std.mem.sliceAsBytes(actual);
                reference_hash.update(expected_bytes);
                actual_hash.update(actual_bytes);
                different_rows += @intFromBool(!std.mem.eql(u8, expected_bytes, actual_bytes));
                const un = try measure(p, token);
                const ordinary = @min(v, 199_998);
                const w05 = 0.5 * (1 - un.margin);
                const w03_val = 0.3 * (1 - un.margin);
                const off05 = ordinaryOffset(p, actual, w05, ordinary);
                const off03 = ordinaryOffset(p, actual, w03_val, ordinary);
                for (expected, actual, p, at05, at03, 0..) |z1, zref, z3, z05, z03, k| {
                    max_ref_delta = @max(max_ref_delta, @abs(z1 - zref));
                    if (k < ordinary) {
                        max_formula_delta = @max(max_formula_delta, @abs(@as(f64, z05) - (@as(f64, z3) + w05 * (@as(f64, z3) - zref) + off05)));
                        max_formula_delta = @max(max_formula_delta, @abs(@as(f64, z03) - (@as(f64, z3) + w03_val * (@as(f64, z3) - zref) + off03)));
                    }
                }
                if (ordinary < v) {
                    const p_ctl = std.mem.sliceAsBytes(p[ordinary..v]);
                    control_mismatches += @intFromBool(!std.mem.eql(u8, p_ctl, std.mem.sliceAsBytes(at05[ordinary..v])) or
                        !std.mem.eql(u8, p_ctl, std.mem.sliceAsBytes(at03[ordinary..v])));
                    const ctl_base = try measure(p, ordinary);
                    const ctl_05 = try measure(at05, ordinary);
                    const ctl_03 = try measure(at03, ordinary);
                    max_control_logp_delta = @max(max_control_logp_delta, @max(@abs(ctl_base.logp - ctl_05.logp), @abs(ctl_base.logp - ctl_03.logp)));
                }
                std.debug.print("ROW {s} {s} {d} {d} {d:.8} {d:.8} {d:.8}\n", .{
                    r.category, r.id, i + j, token, un.logp, (try measure(at03, token)).logp, (try measure(at05, token)).logp,
                });
            }
            if (count_rows == 0) try checkExclusions(o, &guided, main, guided03, v);
            count_rows += n;
            i += n;
        }
    }

    std.debug.print("REFERENCE positions={d} bitwise_mismatches={d} max_abs_delta={d:.9}\n", .{
        count_rows, different_rows, max_ref_delta,
    });
    std.debug.print("SHA256 one_pass={x} guided_reference={x}\n", .{ reference_hash.finalResult(), actual_hash.finalResult() });
    std.debug.print("ADAPTIVE maximum_absolute_logit_error={d:.9} control_mismatches={d} max_control_logp_delta={d:.9}\n", .{
        max_formula_delta, control_mismatches, max_control_logp_delta,
    });
    try check.expect(count_rows >= 2000 and different_rows == 0 and control_mismatches == 0 and max_formula_delta < 0.0005 and max_control_logp_delta < 0.00005, "LoopCD-Logits reference", .{});
}

pub fn run(gpu: check.Gpu, model_dir: []const u8, fixture: []const u8) !void {
    const a = gpu.gpa;
    const data = try std.Io.Dir.cwd().readFileAlloc(gpu.io, fixture, a, .limited(1 << 22));
    defer a.free(data);
    const rows = try std.json.parseFromSlice([]const Row, a, data, .{ .ignore_unknown_fields = true });
    defer rows.deinit();
    var context: usize = 0;
    for (rows.value) |r| {
        if (r.prompt_ids.len == 0 or r.generated_ids.len == 0) return error.EmptyTeacherFixture;
        context = @max(context, r.prompt_ids.len + r.generated_ids.len);
    }
    const loaded = try ink.native.open(a, gpu.io, gpu.ctx, model_dir, null, .{ .context = context, .drafts = false });
    defer loaded.deinit(loaded.ctx);
    try verifyRun(loaded.target, rows.value, context);
}
