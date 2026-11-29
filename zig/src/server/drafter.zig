//! The drafters made for known targets, and the one serve pairs by itself: found in local files only, never downloaded.
const std = @import("std");
const json = @import("json");
const hub = @import("hub.zig");

/// ``model_type``, else ``text_config.model_type``, when it is a non-empty string.
pub fn modelType(config: json.Value) ?[]const u8 {
    if (config.get("model_type")) |t| if (t.truthy()) return t.str();
    const text = config.get("text_config") orelse return null;
    const t = text.get("model_type") orelse return null;
    return t.str();
}

/// The drafter's directory and its supplied name.
pub const Selection = struct { dir: ?[]const u8 = null, name: ?[]const u8 = null };

/// --drafter as given (none: no drafter), or the default when unset; null with a diagnostic on lookup failure.
pub fn select(a: std.mem.Allocator, io: std.Io, env: ?*const std.process.Environ.Map, explicit: ?[]const u8, problem: *[]const u8) !?Selection {
    if (explicit) |name| {
        if (std.mem.eql(u8, name, "none")) return .{};
        const dir = try hub.resolve(a, io, env, name, problem) orelse return null;
        return .{ .dir = dir, .name = name };
    }
    return .{};
}
