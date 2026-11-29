//! The selected profile and applicable registered overrides; arbitrary environment variables never enter this line.
const std = @import("std");
const p = @import("engine_api").profile;

/// Bounded switch text cannot inject terminal controls or another startup line.
fn shown(writer: *std.Io.Writer, raw: []const u8) !void {
    const limit = @min(raw.len, 64);
    for (raw[0..limit]) |byte| {
        if (byte < 0x20 or byte > 0x7e) try writer.print("\\x{x:0>2}", .{byte}) else try writer.writeByte(byte);
    }
    if (raw.len > limit) try writer.writeAll("...");
}

/// Registry coverage is explicit: unregistered variables and another family's switches are not advertised as active.
pub fn format(a: std.mem.Allocator, profile: p.Profile, family: []const u8, backend: []const u8, environment: anytype) ![]const u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    try out.writer.print("profile: {s}; registered overrides:", .{@tagName(profile)});
    var found = false;
    for (p.entries) |e| {
        if (!e.applies(family, backend)) continue;
        if (e.members) |members| {
            for (members) |member| {
                if (!member.applies(family)) continue;
                const raw = environment.get(member.name) orelse continue;
                if (!member.differs(raw)) continue;
                try append(&out.writer, member.name, raw, e.class, "env", &found);
            }
        } else {
            const own = environment.get(e.name());
            const raw = e.served(own, if (e.on_with) |w| environment.get(@tagName(w)) else null) orelse continue;
            if (e.differs(raw)) try append(&out.writer, e.name(), if (e.redact) "<set>" else raw, e.class, if (own == null) @tagName(e.on_with.?) else "env", &found);
        }
    }
    if (!found) try out.writer.writeAll(" none");
    return try out.toOwnedSlice();
}

fn append(writer: *std.Io.Writer, name: []const u8, raw: []const u8, class: p.Class, from: []const u8, found: *bool) !void {
    try writer.print("{s} {s}=", .{ if (found.*) ";" else "", name });
    try shown(writer, raw);
    try writer.print(" ({s}, {s})", .{ @tagName(class), from });
    found.* = true;
}

test "profile line reports Mini's CUDA KV page override within its scope" {
    const Env = struct {
        pub fn get(_: @This(), name: []const u8) ?[]const u8 {
            return if (std.mem.eql(u8, name, "TF_KV_SHARE")) "8" else null;
        }
    };
    const a = std.testing.allocator;
    const line = try format(a, .stable, "inkling2_loop", "cuda", Env{});
    defer a.free(line);
    try std.testing.expectEqualStrings("profile: stable; registered overrides: TF_KV_SHARE=8 (identical, env)", line);
    const other = try format(a, .stable, "removed", "cuda", Env{});
    defer a.free(other);
    try std.testing.expectEqualStrings("profile: stable; registered overrides: none", other);
}
