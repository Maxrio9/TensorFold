//! Run the Mini EXL3 checks with the serving images and without other families' contract fixtures.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const gates = @import("core").contract.gates;

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 2 and args.len != 4 and args.len != 5 and args.len != 7) return error.BadArguments;
    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    const gpu: check.Gpu = .{ .d = &driver, .ctx = &ctx, .gpa = init.gpa, .io = init.io };
    if (args.len == 2 and std.mem.eql(u8, args[1], "inkling2-mini-radix-contract"))
        return radixContract(gpu);
    if (args.len == 2 and std.mem.eql(u8, args[1], "inkling2-mini-track1-limits"))
        return @import("contract_inkling2_track1.zig").run(gpu);
    if (args.len == 2 and std.mem.eql(u8, args[1], "inkling2-mini-d2-parity"))
        return @import("inkling2_mini_d2.zig").run(gpu);
    if (args.len == 2 and std.mem.eql(u8, args[1], "inkling2-mini-exl3-contract"))
        return @import("contract_inkling2_mini_exl3.zig").run(gpu);
    if (args.len == 2 and std.mem.eql(u8, args[1], "inkling2-contract"))
        return familyContract(gpu, null);
    if (args.len == 2 and std.mem.eql(u8, args[1], "inkling2-mini-exl3-repeat"))
        return @import("contract_inkling2_mini_exl3.zig").repeat(gpu);
    if (args.len == 2 and std.mem.eql(u8, args[1], "inkling2-mini-regressions"))
        return familyContract(gpu, &.{
            "inkling2 Mini NVFP4 decode",           "inkling2 Mini MXFP8 decode",
            "inkling2 loop tf_ink2_loop_gate_down", "inkling2 loop rank-64 gate",
        });
    if (args.len == 2 and std.mem.eql(u8, args[1], "inkling2-mini-dspark-contract"))
        return dsparkContract(gpu);
    if (args.len == 2 and std.mem.eql(u8, args[1], "inkling2-mini-kv-contract"))
        return cacheContract(gpu);
    if (args.len == 2 and std.mem.eql(u8, args[1], "inkling2-mini-paged-contract"))
        return pagedContract(gpu);
    if (args.len == 2 and std.mem.eql(u8, args[1], "inkling2-mini-slide-contract"))
        return promptContract(gpu, false);
    if (args.len == 2 and std.mem.eql(u8, args[1], "inkling2-mini-fused-bias-contract"))
        return promptContract(gpu, true);
    if (args.len == 2 and std.mem.eql(u8, args[1], "inkling2-mini-head-contract"))
        return headContract(gpu);
    if (args.len == 2 and std.mem.eql(u8, args[1], "inkling2-mini-rowdot-contract"))
        return rowdotContract(gpu);
    if (args.len == 4 and std.mem.eql(u8, args[1], "inkling2-loopcd-logits-teacher"))
        return @import("inkling2_loopcd_logits_test.zig").run(gpu, args[2], args[3]);
    if (args.len == 4 and std.mem.eql(u8, args[1], "inkling2-mini-exl3-teacher"))
        return @import("inkling2_mini_exl3_teacher.zig").run(gpu, args[2], args[3]);
    if (args.len == 4 and std.mem.eql(u8, args[1], "inkling2-mini-dflash2-export"))
        return @import("inkling2_mini_dflash2_export.zig").run(gpu, args[2], args[3]);
    if (args.len == 4 and std.mem.eql(u8, args[1], "inkling2-mini-dflash2-batch-parity"))
        return @import("inkling2_mini_draft_acceptance.zig").batchParity(gpu, args[2], args[3]);
    if (args.len == 4 and std.mem.eql(u8, args[1], "inkling2-mini-kv-fidelity"))
        return @import("inkling2_mini_verify.zig").cacheFidelity(gpu, args[2], args[3]);
    if (args.len == 4 and std.mem.eql(u8, args[1], "inkling2-mini-concurrent"))
        return @import("inkling2_mini_verify.zig").concurrent(gpu, args[2], args[3]);
    const paged_logits = std.mem.eql(u8, args[1], "inkling2-mini-paged-prefill-logits");
    if (args.len == 5 and (paged_logits or std.mem.eql(u8, args[1], "inkling2-mini-prefill-logits")))
        return @import("inkling2_mini_verify.zig").prefillLogits(gpu, args[2], args[3], args[4], paged_logits);
    if (args.len == 3 and std.mem.eql(u8, args[1], "inkling2-mini-track4-micro"))
        return @import("inkling2_mini_exl3_track4.zig").micro(gpu, args[2]);
    if (args.len == 5 and std.mem.eql(u8, args[1], "inkling2-mini-greedy-decode-logits"))
        return @import("inkling2_mini_verify.zig").decodeLogits(gpu, args[2], args[3], args[4]);
    if (args.len == 4 and std.mem.eql(u8, args[1], "inkling2-mini-concurrent-margin"))
        return @import("inkling2_mini_verify.zig").concurrentMargin(gpu, args[2], args[3]);
    if (args.len == 5 and std.mem.eql(u8, args[1], "inkling2-mini-verify"))
        return @import("inkling2_mini_verify.zig").run(gpu, args[2], args[3], args[4]);
    if (args.len == 5 and std.mem.eql(u8, args[1], "inkling2-mini-draft-acceptance"))
        return @import("inkling2_mini_draft_acceptance.zig").run(gpu, args[2], args[3], args[4]);
    if (args.len == 7 and std.mem.eql(u8, args[1], "inkling2-mini-release-fidelity")) {
        const mode = std.meta.stringToEnum(@import("inkling2_mini_verify.zig").FidelityMode, args[2]) orelse
            return error.BadArguments;
        return @import("inkling2_mini_verify.zig").releaseFidelity(gpu, mode, args[3], args[4], args[5], args[6]);
    }
    return error.BadArguments;
}

fn familyContract(gpu: check.Gpu, names: ?[]const []const u8) !void {
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    var kernels: std.ArrayList(gates.Kernel) = .empty;
    defer kernels.deinit(gpu.gpa);
    const set = try @import("contract_inkling2.zig").Set.init(gpu, stream, gpu.gpa, &kernels);
    defer set.deinit();
    if (names) |selected| @import("contract_after.zig").keep(&kernels, selected);
    var tally: gates.Tally = .{};
    try gates.runAll(gpu.gpa, kernels.items, 0x6b63, &tally);
    std.debug.print("{s} {d}/{d} kernels, {d}/{d} controls\n", .{
        if (names == null) "INKLING2 CONTRACT" else "MINI REGRESSIONS",
        tally.passed,
        tally.kernels,
        tally.caught,
        tally.controls,
    });
    const coverage = if (names == null) tally.kernels > 0 and tally.controls > 0 else tally.kernels == 4 and tally.controls == 3;
    try check.expect(coverage and tally.problems() == 0, "Inkling 2 kernel contract", .{});
}

fn dsparkContract(gpu: check.Gpu) !void {
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    var kernels: std.ArrayList(gates.Kernel) = .empty;
    defer kernels.deinit(gpu.gpa);
    var set: @import("contract_inkling2_dspark.zig").Set = .{};
    try set.init(gpu, stream, gpu.gpa, &kernels);
    defer set.deinit();
    var tally: gates.Tally = .{};
    try gates.runAll(gpu.gpa, kernels.items, 0x6b63, &tally);
    std.debug.print("MINI DSPARK CONTRACT {d}/{d} kernels, {d}/{d} controls, {d} problems\n", .{
        tally.passed, tally.kernels, tally.caught, tally.controls, tally.problems(),
    });
    try check.expect(tally.kernels != 0 and tally.problems() == 0, "Mini DSpark contract", .{});
}

fn radixContract(gpu: check.Gpu) !void {
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    var mod = try cuda.Module.load(gpu.d, cuda.kernels.sample);
    defer mod.unload();
    const draws = try cuda.sample.Draws.resolve(mod);
    if (draws.topk_radix16_fn == null) return error.DFlash2RadixCheckUnavailable;
    const Check = @import("contract_inkling2_ops_ref.zig").Checked(@import("contract_inkling2_radix.zig").Check);
    var good: Check = .{ .rig = .{ .gpu = gpu, .s = stream }, .k = .{ .draws = &draws } };
    defer good.deinit();
    var bad: Check = .{ .rig = .{ .gpu = gpu, .s = stream }, .k = .{ .draws = &draws, .fault = true } };
    defer bad.deinit();
    const kernels = [_]gates.Kernel{ good.kernel(), bad.kernel() };
    var tally: gates.Tally = .{};
    try gates.runAll(gpu.gpa, &kernels, 0x6b63, &tally);
    std.debug.print("MINI RADIX CONTRACT {d}/{d} kernels, {d}/{d} controls, {d} problems\n", .{ tally.passed, tally.kernels, tally.caught, tally.controls, tally.problems() });
    try check.expect(tally.kernels == 1 and tally.controls == 1 and tally.problems() == 0, "Mini radix contract", .{});
}

fn headContract(gpu: check.Gpu) !void {
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    var kernels: std.ArrayList(gates.Kernel) = .empty;
    defer kernels.deinit(gpu.gpa);
    var set: @import("contract_inkling2_ops.zig").Set = .{};
    try set.init(gpu, stream, gpu.gpa, &kernels);
    defer set.deinit();
    @import("contract_after.zig").keep(&kernels, &.{ "inkling2 Mini warp router", "inkling2 Mini certified greedy head", "inkling2 Mini mapped certified greedy head" });
    var tally: gates.Tally = .{};
    try gates.runAll(gpu.gpa, kernels.items, 0x6b63, &tally);
    std.debug.print("MINI HEAD CONTRACT {d}/{d} kernels, {d} problems\n", .{ tally.passed, tally.kernels, tally.problems() });
    try check.expect(tally.kernels == 3 and tally.problems() == 0, "Mini head and router contract", .{});
}

fn rowdotContract(gpu: check.Gpu) !void {
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    var kernels: std.ArrayList(gates.Kernel) = .empty;
    defer kernels.deinit(gpu.gpa);
    var set: @import("contract_inkling2_ops.zig").Set = .{};
    try set.init(gpu, stream, gpu.gpa, &kernels);
    defer set.deinit();
    @import("contract_after.zig").keep(&kernels, &.{"inkling2 ops tf_ink2_rowdot"});
    var tally: gates.Tally = .{};
    try gates.runAll(gpu.gpa, kernels.items, 0x6b63, &tally);
    std.debug.print("MINI ROWDOT CONTRACT {d}/{d} kernels, {d}/{d} controls, {d} problems\n", .{
        tally.passed, tally.kernels, tally.caught, tally.controls, tally.problems(),
    });
    try check.expect(tally.kernels != 0 and tally.problems() == 0, "Mini row-dot contract", .{});
}

fn cacheContract(gpu: check.Gpu) !void {
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    var kernels: std.ArrayList(gates.Kernel) = .empty;
    defer kernels.deinit(gpu.gpa);
    var set: @import("contract_inkling2_attn.zig").Set = .{};
    try set.init(gpu, stream, gpu.gpa, &kernels);
    defer set.deinit();
    try set.preps[0].checkFp8(.{ .rows = 7, .n = 24 * 128, .k = 3076 }, .random);
    try set.preps[1].checkFp8(.{ .rows = 7, .n = 24 * 128, .k = 128004 }, .nonfinite);
    std.debug.print("MINI FP8 PREP 2/2 code, scale and guard fixtures\n", .{});
    @import("contract_after.zig").keep(&kernels, &.{"inkling2 attn FP8"});
    var tally: gates.Tally = .{};
    try gates.runAll(gpu.gpa, kernels.items, 0x6b63, &tally);
    std.debug.print("MINI FP8 KV CONTRACT {d}/{d} kernels, {d} problems\n", .{ tally.passed, tally.kernels, tally.problems() });
    try check.expect(tally.kernels == 6 and tally.problems() == 0, "Mini FP8 KV contract", .{});
}

fn promptContract(gpu: check.Gpu, fused: bool) !void {
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    var kernels: std.ArrayList(gates.Kernel) = .empty;
    defer kernels.deinit(gpu.gpa);
    var set: @import("contract_inkling2_attn.zig").Set = .{};
    try set.init(gpu, stream, gpu.gpa, &kernels);
    defer set.deinit();
    const rows = @import("contract_inkling2_attn_rows.zig");
    const names: []const []const u8 = if (fused) &.{"inkling2 attn fused relative"} else &.{ rows.slide_prompt_name, rows.slide_prompt_fp8_name };
    @import("contract_after.zig").keep(&kernels, names);
    var tally: gates.Tally = .{};
    try gates.runAll(gpu.gpa, kernels.items, 0x6b63, &tally);
    const title = if (fused) "FUSED RELATIVE BIAS" else "SLIDING PROMPT";
    std.debug.print("MINI {s} CONTRACT {d}/{d} kernels, {d} problems\n", .{ title, tally.passed, tally.kernels, tally.problems() });
    try check.expect(tally.kernels == 2 and tally.problems() == 0, "Mini prompt contract", .{});
}

fn pagedContract(gpu: check.Gpu) !void {
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    var kernels: std.ArrayList(gates.Kernel) = .empty;
    defer kernels.deinit(gpu.gpa);
    var set: @import("contract_inkling2_attn.zig").Set = .{};
    try set.init(gpu, stream, gpu.gpa, &kernels);
    defer set.deinit();
    try set.preps[3].checkFp8(.{ .rows = 7, .n = 24 * 128, .k = 261 }, .random);
    try set.preps[3].checkFp8(.{ .rows = 3, .n = 24 * 128, .k = 257 }, .nonfinite);
    std.debug.print("MINI PAGED FP8 PREP 2/2 code, scale and guard fixtures\n", .{});
    @import("contract_after.zig").keep(&kernels, &.{"inkling2 attn paged"});
    var tally: gates.Tally = .{};
    try gates.runAll(gpu.gpa, kernels.items, 0x6b63, &tally);
    std.debug.print("MINI PAGED KV CONTRACT {d}/{d} kernels, {d} problems\n", .{ tally.passed, tally.kernels, tally.problems() });
    try check.expect(tally.kernels == 8 and tally.problems() == 0, "Mini paged KV contract", .{});
}
