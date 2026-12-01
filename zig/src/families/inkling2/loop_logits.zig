//! Adaptive LoopCD on soft-capped head outputs, using the unguided distribution's top-two margin.
const cuda = @import("cuda");
const engine = @import("loop_engine.zig");

const first_control: u32 = 199_998;
const thinking_token: u32 = 200_008;
const params_threads = 1024;
const threads = 256;

pub const Guidance = struct {
    weight: f32 = 0,
    reference: u64 = 0,
    pair_hidden: u64 = 0,
    skip_rows: u64 = 0,
    row_params: u64 = 0,

    pub fn apply(g: Guidance, k: *const engine.Kernels, s: cuda.Stream, dst: u64, rows: usize, vocab: u32) !void {
        return g.applyRef(k, s, dst, g.reference, rows, vocab);
    }

    pub fn applyRef(g: Guidance, k: *const engine.Kernels, s: cuda.Stream, dst: u64, reference: u64, rows: usize, vocab: u32) !void {
        var args: cuda.Args = .{};
        args.add(dst);
        args.add(reference);
        args.add(g.skip_rows);
        args.add(g.row_params);
        args.add(vocab);
        args.add(first_control);
        args.add(g.weight);
        try cuda.launch.launch(k.loop.logit_params_fn, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = params_threads } }, s, &args);

        args = .{};
        args.add(dst);
        args.add(reference);
        args.add(g.row_params);
        args.add(vocab);
        args.add(@min(vocab, first_control));
        try cuda.launch.launch(k.loop.logit_apply_fn, .{
            .grid = .{ .x = (@min(vocab, first_control) + 4 * threads - 1) / (4 * threads), .y = @intCast(rows) },
            .block = .{ .x = threads },
        }, s, &args);
    }
};

pub fn bytes(vocab: u32, hidden: u32, skip_thinking: bool) usize {
    return engine.round_rows * @as(usize, vocab) * 4 + 2 * engine.round_rows * @as(usize, hidden) * 2 +
        engine.round_rows * 2 * @sizeOf(f32) + if (skip_thinking) @as(usize, 256) else 0;
}

pub fn thinkingAfter(before: bool, tokens: []const u32) bool {
    var i = tokens.len;
    while (i > 0) {
        i -= 1;
        if (tokens[i] >= first_control) return tokens[i] == thinking_token;
    }
    return before;
}

test "thinkingAfter tracks control transitions and scratch sizing covers 64 slots" {
    const std = @import("std");
    try std.testing.expect(thinkingAfter(false, &.{ 12, thinking_token, 44 }));
    try std.testing.expect(!thinkingAfter(true, &.{ 12, 199_998, 200_009 }));
    try std.testing.expect(thinkingAfter(true, &.{ 12, 99 }));
    try std.testing.expect(bytes(200_058, 2304, true) > bytes(200_058, 2304, false));
}
