//! `tf-hip-kernel-contract image <group>`: the entry and gate-5 records it runs, and its exit status; no HIP calls.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const families = @import("contract_entry.zig"); // the entry types only: no family code on the host

const Entry = families.Entry;
const Record = core.contract.hip_records.Record;
const Tally = core.contract.gates.Tally;

pub const Error = error{ UnknownGroup, NoEntry, MissingRecord, AmbiguousRecord, EmptySelection, OutOfMemory };

/// An image's entry and the records its gate 5 checks; `records` belongs to the allocator `resolve` was given.
pub const Selection = struct { entry: Entry, records: []Record };

/// `group_name`'s entry with each of its record names matched once (none: the group's records); `bad` names a fault.
pub fn resolve(
    a: std.mem.Allocator,
    entries: []const Entry,
    records: []const Record,
    group_name: []const u8,
    bad: *[]const u8,
) Error!Selection {
    bad.* = group_name;
    const group = std.meta.stringToEnum(hip.kernels.Group, group_name) orelse return error.UnknownGroup;
    const entry = for (entries) |e| {
        if (e.group == group) break e;
    } else return error.NoEntry;
    var out: std.ArrayList(Record) = .empty;
    errdefer out.deinit(a);
    if (entry.records.len == 0) for (records) |r| {
        if (std.mem.eql(u8, r.launch.image, group_name)) try out.append(a, r);
    };
    for (entry.records) |name| {
        bad.* = name;
        var found: ?Record = null;
        for (records) |r| if (std.mem.eql(u8, r.launch.name, name)) {
            if (found != null) return error.AmbiguousRecord;
            found = r;
        };
        try out.append(a, found orelse return error.MissingRecord);
    }
    bad.* = group_name;
    if (out.items.len == 0) return error.EmptySelection;
    return .{ .entry = entry, .records = try out.toOwnedSlice(a) };
}

/// The exit status: 1 when a kernel failed, a control was missed, gate 5 found a problem or no kernel ran, else 0.
pub fn verdict(t: Tally, gate5_problems: usize) u8 {
    return if (t.problems() > 0 or gate5_problems > 0 or t.kernels == 0) 1 else 0;
}

/// Why a selection is refused, in words.
pub fn explain(err: Error) []const u8 {
    return switch (err) {
        error.OutOfMemory => "out of memory",
        error.UnknownGroup => "no kernel group has that name",
        error.NoEntry => "the group has no entry in contract_families.zig",
        error.MissingRecord => "the entry names a record that is not registered",
        error.AmbiguousRecord => "the entry names a record that is registered more than once",
        error.EmptySelection => "the entry selects no gate-5 record",
    };
}

fn noRun(_: std.mem.Allocator, _: std.Io, _: families.Profile) anyerror!Tally {
    return .{};
}

fn rec(name: []const u8, image: []const u8) Record {
    return .{ .launch = .{ .name = name, .symbol = name, .image = image, .threads = 64 }, .usage = @splat(.{ .vgprs = 16 }) };
}

const fixture = [_]Record{ rec("a", "inkling2"), rec("b", "inkling2"), rec("fa", "contract_controls"), rec("twin", "contract_controls"), rec("twin", "contract_controls") };

fn pick(entries: []const Entry, group_name: []const u8, bad: *[]const u8) Error!Selection {
    return resolve(std.testing.allocator, entries, &fixture, group_name, bad);
}

test "contract select: an entry's names resolve across images, and no names take its group's records" {
    var bad: []const u8 = "";
    const across = try pick(&.{.{ .group = .inkling2, .records = &.{ "a", "fa" }, .run = noRun }}, "inkling2", &bad);
    defer std.testing.allocator.free(across.records);
    try std.testing.expectEqual(hip.kernels.Group.inkling2, across.entry.group);
    try std.testing.expectEqual(@as(usize, 2), across.records.len);
    try std.testing.expectEqualStrings("inkling2", across.records[0].launch.image);
    try std.testing.expectEqualStrings("contract_controls", across.records[1].launch.image);
    const own = try pick(&.{.{ .group = .inkling2, .run = noRun }}, "inkling2", &bad);
    defer std.testing.allocator.free(own.records);
    try std.testing.expectEqualStrings("a", own.records[0].launch.name);
    try std.testing.expectEqualStrings("b", own.records[1].launch.name);
    try std.testing.expectEqual(@as(usize, 2), own.records.len);
}

test "contract select: an unknown group, a group without an entry and an empty selection are errors" {
    var bad: []const u8 = "";
    const entries = [_]Entry{.{ .group = .inkling2, .run = noRun }};
    try std.testing.expectError(error.UnknownGroup, pick(&entries, "unknown", &bad));
    try std.testing.expectEqualStrings("unknown", bad);
    try std.testing.expectError(error.NoEntry, pick(&.{}, "inkling2", &bad));
    try std.testing.expectEqualStrings("inkling2", bad);
    try std.testing.expectError(error.EmptySelection, resolve(std.testing.allocator, &entries, &.{}, "inkling2", &bad));
    try std.testing.expectEqualStrings("inkling2", bad);
}

test "contract select: every explicit name must match exactly one record" {
    var bad: []const u8 = "";
    const mixed = [_]Entry{.{ .group = .inkling2, .records = &.{ "a", "misspelt", "fa" }, .run = noRun }};
    try std.testing.expectError(error.MissingRecord, pick(&mixed, "inkling2", &bad));
    try std.testing.expectEqualStrings("misspelt", bad);
    const twin = [_]Entry{.{ .group = .inkling2, .records = &.{ "a", "twin" }, .run = noRun }};
    try std.testing.expectError(error.AmbiguousRecord, pick(&twin, "inkling2", &bad));
    try std.testing.expectEqualStrings("twin", bad);
}

test "contract select: the verdict fails a failed kernel, a missed control, a gate-5 problem and an empty run" {
    const clean: Tally = .{ .kernels = 2, .passed = 2, .controls = 1, .caught = 1, .known = 1 };
    try std.testing.expectEqual(@as(u8, 0), verdict(clean, 0));
    try std.testing.expectEqual(@as(u8, 1), verdict(.{ .kernels = 1, .failed = 1 }, 0));
    try std.testing.expectEqual(@as(u8, 1), verdict(.{ .kernels = 1, .passed = 1, .controls = 1, .missed = 1 }, 0));
    try std.testing.expectEqual(@as(u8, 1), verdict(clean, 3));
    try std.testing.expectEqual(@as(u8, 1), verdict(.{}, 0));
    try std.testing.expectEqual(@as(u8, 1), verdict(.{ .controls = 1, .caught = 1 }, 0));
}
