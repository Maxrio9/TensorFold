//! The `info` command: one checkpoint's family, format, context, weights size and memory floor or startup budget.
const std = @import("std");
const Allocator = std.mem.Allocator;
const hub = @import("hub.zig");

pub const GiB: u64 = 1 << 30;

/// The same reserve the native residency and preflight bounds keep.
pub const runtime_margin = @import("sys").memory_policy.margin;

/// A start `info` prices: --context and --parallel as `serve` reads them.
pub const Start = struct { context: ?i64 = null, streams: u32 = 8, fixed: bool = false };

/// `[--context N] [--parallel N|auto]`; null on anything else.
pub fn parseStart(args: []const []const u8) ?Start {
    var s: Start = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 2) {
        if (i + 1 == args.len) return null;
        const v = std.mem.trim(u8, args[i + 1], " ");
        if (std.mem.eql(u8, args[i], "--context")) {
            s.context = std.fmt.parseInt(i64, v, 10) catch return null;
        } else if (!std.mem.eql(u8, args[i], "--parallel")) {
            return null;
        } else if (std.ascii.eqlIgnoreCase(v, "auto")) {
            s.streams = 8;
            s.fixed = false;
        } else {
            const n = std.fmt.parseInt(i64, v, 10) catch return null;
            s.streams = @intCast(@max(1, @min(n, 4096)));
            s.fixed = true;
        }
    }
    return s;
}

/// Prints what a Zig family would serve from `model` (a directory or a cached repo id); returns the process exit code.
pub fn run(a: Allocator, io: std.Io, out: *std.Io.Writer, env: ?*const std.process.Environ.Map, override: ?[]const u8, model: []const u8) !u8 {
    return runStart(a, io, out, env, override, model, .{});
}

/// `run`, with `serve`'s startup charge priced at `start` where the engine has one.
pub fn runStart(a: Allocator, io: std.Io, out: *std.Io.Writer, env: ?*const std.process.Environ.Map, override: ?[]const u8, model: []const u8, _: Start) !u8 {
    const dir: []const u8 = blk: {
        if (hub.isDir(io, model)) break :blk model;
        if (hub.isRepoIdLike(model)) {
            const root = try hub.cacheDir(a, env, override);
            if (try hub.cachedSnapshot(a, io, root, model)) |snapshot| break :blk snapshot;
            try out.print("{s} is not in the Hugging Face cache; run: tensorfold pull {s}\n", .{ model, model });
            return 1;
        }
        try out.print("{s} is neither a directory nor a Hugging Face repo id (owner/name)\n", .{model});
        return 1;
    };
    var problem: []const u8 = "";
    const bytes = @import("checkpoint_config").read(a, io, dir, &problem) catch |e| {
        if (e == error.OutOfMemory) return e;
        try out.print("{s}: {s}\n", .{ model, problem });
        return 1;
    };
    if (bytes) |b| a.free(b);
    const model_type = hub.modelType(a, io, dir);
    const family = hub.family(model_type) orelse {
        try out.print("{s}: unsupported model: {s}; this build serves Inkling 2 Mini\n", .{ model, model_type });
        return 1;
    };
    const weights = try hub.sizeOf(a, io, dir);
    const details = hub.configDetails(a, io, dir);
    defer if (details.modelopt_formats) |formats| {
        for (formats) |format| a.free(format);
        a.free(formats);
    };
    try out.print("family: {s} ({s})\n", .{ family.title, family.model_type });
    if (std.mem.eql(u8, hub.quantizationMethod(a, io, dir) orelse "", "exl3")) {
        try out.writeAll("format: EXL3\n");
    } else if (hub.quantization(a, io, dir)) |q| {
        try out.print("format: {d}-bit, group {d}\n", .{ q.bits, q.group });
    } else if (details.modelopt_formats) |formats| {
        if (formats.len == 1) {
            try out.print("format: modelopt {s}\n", .{formats[0]});
        } else {
            try out.writeAll("format: modelopt mixed precision (");
            for (formats, 0..) |format, i| {
                if (i != 0) try out.writeAll(", ");
                try out.writeAll(format);
            }
            try out.writeAll(")\n");
        }
    } else {
        try out.print("format: full precision\n", .{});
    }
    if (hub.configInt(a, io, dir, "max_position_embeddings")) |context| {
        try out.print("context: {d}\n", .{context});
    }
    try out.print("weights: {d:.2} GiB ({d} bytes)\n", .{ @as(f64, @floatFromInt(weights)) / GiB, weights });
    try out.print("memory floor: {d:.2} GiB (weights plus a {d:.2} GiB runtime margin)\n", .{
        @as(f64, @floatFromInt(weights + runtime_margin)) / GiB,
        @as(f64, @floatFromInt(runtime_margin)) / GiB,
    });
    return 0;
}

test "info prints family, format, context, weights and floor for a cached checkpoint" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    const root = try std.fmt.allocPrint(a, ".tf-info-test-{d}", .{std.Io.Clock.awake.now(io).toNanoseconds()});
    defer std.Io.Dir.cwd().deleteTree(io, root) catch {};
    const w = std.Io.Dir.cwd();
    try w.createDirPath(io, try std.fs.path.join(a, &.{ root, "models--Org--Flash/snapshots/rev1" }));
    try w.createDirPath(io, try std.fs.path.join(a, &.{ root, "models--Org--Flash/refs" }));
    try w.writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ root, "models--Org--Flash/refs/main" }), .data = "rev1" });
    try w.writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ root, "models--Org--Flash/snapshots/rev1/config.json" }), .data = "{\"model_type\": \"inkling2_loop\", \"quantization\": {\"bits\": 6, \"group_size\": 32}, \"max_position_embeddings\": 65536}" });
    var weights: [8192]u8 = undefined;
    @memset(&weights, 'x');
    const header = "{\"language_model.fixture\":{\"dtype\":\"U8\",\"shape\":[8192],\"data_offsets\":[0,8192]}}";
    const model_bytes = try a.alloc(u8, 8 + header.len + weights.len);
    std.mem.writeInt(u64, model_bytes[0..8], header.len, .little);
    @memcpy(model_bytes[8..][0..header.len], header);
    @memcpy(model_bytes[8 + header.len ..], &weights);
    try w.writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ root, "models--Org--Flash/snapshots/rev1/model.safetensors" }), .data = model_bytes });

    var out: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try run(a, io, &out.writer, null, root, "Org/Flash"));
    try std.testing.expect(has(out.written(), "family: Inkling 2 Mini (inkling2_loop)"));
    try std.testing.expect(has(out.written(), "format: 6-bit, group 32"));
    try std.testing.expect(has(out.written(), "context: 65536"));
    try std.testing.expect(has(out.written(), "weights: 0.00 GiB"));
    try std.testing.expect(has(out.written(), "memory floor:"));
}

fn has(text: []const u8, needle: []const u8) bool {
    if (std.mem.indexOf(u8, text, needle) != null) return true;
    std.debug.print("missing \"{s}\" in:\n{s}\n", .{ needle, text });
    return false;
}

fn runConfig(a: Allocator, io: std.Io, config: []const u8) ![]const u8 {
    if (hub.family("inkling2_loop") == null) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = config });
    var out: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try run(a, io, &out.writer, null, null, dir));
    return out.toOwnedSlice();
}

test "info reads one modelopt algorithm without quantized layers" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const output = try runConfig(arena.allocator(), std.testing.io,
        \\{"model_type":"inkling2_loop","quantization_config":{"quant_algo":"NVFP4"}}
    );
    try std.testing.expect(has(output, "format: modelopt NVFP4"));
}

test "info treats an empty modelopt layer algorithm as full precision" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const output = try runConfig(arena.allocator(), std.testing.io,
        \\{"model_type":"inkling2_loop","quantization_config":{"quantized_layers":{"layer":{"quant_algo":""}}}}
    );
    try std.testing.expect(has(output, "format: full precision"));
}

test "info treats an empty modelopt config algorithm as full precision" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const output = try runConfig(arena.allocator(), std.testing.io,
        \\{"model_type":"inkling2_loop","quantization_config":{"quant_algo":""}}
    );
    try std.testing.expect(has(output, "format: full precision"));
}

test "info treats malformed modelopt metadata as full precision" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    for ([_][]const u8{
        \\{"model_type":"inkling2_loop","quantization_config":{"quantized_layers":[]}}
        ,
        \\{"model_type":"inkling2_loop","quantization_config":{"quantized_layers":{"layer":{}}}}
        ,
        \\{"model_type":"inkling2_loop","quantization_config":{"quant_algo":4}}
        ,
    }) |config| {
        const output = try runConfig(a, io, config);
        try std.testing.expect(has(output, "format: full precision"));
    }
}

test "info keeps MLX format precedence over modelopt" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const output = try runConfig(arena.allocator(), std.testing.io,
        \\{"model_type":"inkling2_loop","quantization":{"bits":4,"group_size":64},"quantization_config":{"quant_algo":"NVFP4"}}
    );
    try std.testing.expect(has(output, "format: 4-bit, group 64"));
}

test "issue 934: info reads the same large config and reports an oversized config with its limit" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const bytes = try a.alloc(u8, 8_668_620);
    @memset(bytes, ' ');
    const prefix = "{\"model_type\":\"inkling2_loop\",\"max_position_embeddings\":65536}";
    @memcpy(bytes[0..prefix.len], prefix);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = bytes });
    var out: std.Io.Writer.Allocating = .init(a);
    if (hub.family("inkling2_loop") != null) {
        try std.testing.expectEqual(@as(u8, 0), try run(a, io, &out.writer, null, null, dir));
        try std.testing.expect(has(out.written(), "family: Inkling 2 Mini (inkling2_loop)"));
        try std.testing.expect(has(out.written(), "context: 65536"));
    } else { // a platform that serves no Super VL: the model type still came from the whole large config
        try std.testing.expectEqual(@as(u8, 1), try run(a, io, &out.writer, null, null, dir));
        try std.testing.expect(has(out.written(), "unsupported model: inkling2_loop"));
    }
    const file = try tmp.dir.createFile(io, "config.json", .{});
    try file.setLength(io, 67_108_865);
    file.close(io);
    out.clearRetainingCapacity();
    try std.testing.expectEqual(@as(u8, 1), try run(a, io, &out.writer, null, null, dir));
    try std.testing.expect(has(out.written(), "config.json is 67108865 bytes, over the 67108864-byte limit"));
}

test "info --context and --parallel parse as serve reads them" {
    const t = std.testing;
    try t.expectEqualDeep(Start{}, parseStart(&.{}).?);
    try t.expectEqualDeep(Start{ .context = 65536 }, parseStart(&.{ "--context", "65536" }).?);
    try t.expectEqualDeep(Start{ .context = 8192, .streams = 2, .fixed = true }, parseStart(&.{ "--parallel", "2", "--context", "8192" }).?);
    try t.expectEqualDeep(Start{ .streams = 1, .fixed = true }, parseStart(&.{ "--parallel", "0" }).?);
    try t.expectEqualDeep(Start{}, parseStart(&.{ "--parallel", "AUTO" }).?);
    for ([_][]const []const u8{ &.{"--context"}, &.{ "--context", "lots" }, &.{ "--parallel", "two" }, &.{ "--drafter", "x" } }) |bad| try t.expect(parseStart(bad) == null);
}
