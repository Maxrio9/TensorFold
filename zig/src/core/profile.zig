//! Reviewed switch metadata and environment-first lookup; stable leaves every existing family default intact.
pub const startup_receipt = @import("startup_receipt.zig");
const std = @import("std");

pub const Profile = enum { stable };
pub const Class = enum { identical, arithmetic, experimental, debug };
pub const Switch = enum { TF_CACHE_EVICT, TF_KV_SHARE, TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS };
pub const Syntax = enum { count, one, auto, present, not_zero };
pub const Scope = struct { backend: []const u8, families: []const []const u8 };
pub const Member = struct {
    name: [:0]const u8,
    syntax: Syntax,
    families: ?[]const []const u8 = null,
    pub fn applies(m: Member, family: []const u8) bool {
        for (m.families orelse return true) |f| if (std.mem.eql(u8, f, family)) return true;
        return false;
    }
    pub fn differs(m: Member, raw: []const u8) bool {
        return different(m.syntax, raw);
    }
};

fn different(syntax: Syntax, raw: []const u8) bool {
    return switch (syntax) {
        .one => std.mem.eql(u8, raw, "1"),
        .count => (std.fmt.parseInt(usize, raw, 10) catch return true) != 0,
        .auto => !std.mem.eql(u8, raw, "auto"),
        .present => true,
        .not_zero => !std.mem.eql(u8, raw, "0"),
    };
}
pub const Entry = struct {
    id: Switch,
    /// A grouped row uses real member names for lookup, never its synthetic id.
    members: ?[]const Member = null,
    /// A group spanning more than one backend publishes its exact scopes here.
    scopes: ?[]const Scope = null,
    /// When present, these exact values alone differ from the family default; otherwise use syntax.
    report_values: ?[]const []const u8 = null,
    redact: bool = false,
    families: []const []const u8,
    backend: []const u8 = "cuda",
    class: Class,
    effect: []const u8,
    evidence: []const u8,
    syntax: Syntax = .count,
    stable: ?[:0]const u8 = null,
    /// Unset, the row counts as on ("1") while this switch is on: a family that turns it on by another name.
    on_with: ?Switch = null,

    pub fn name(e: Entry) [:0]const u8 {
        return @tagName(e.id);
    }

    pub fn applies(e: Entry, family: []const u8, backend: []const u8) bool {
        if (e.scopes) |scopes| {
            for (scopes) |scope| {
                if (!std.mem.eql(u8, scope.backend, backend)) continue;
                for (scope.families) |f| if (std.mem.eql(u8, f, family)) return true;
            }
            return false;
        }
        if (!std.mem.eql(u8, e.backend, backend)) return false;
        for (e.families) |f| if (std.mem.eql(u8, f, family)) return true;
        return false;
    }

    pub fn differs(e: Entry, raw: []const u8) bool {
        if (e.report_values) |values| {
            for (values) |v| if (std.mem.eql(u8, raw, v)) return true;
            return false;
        }
        return different(e.syntax, raw);
    }

    /// The row's value as served: its own when present, else "1" when `on_with`'s value (`by`) turns it on.
    pub fn served(e: Entry, own: ?[]const u8, by: ?[]const u8) ?[]const u8 {
        if (own != null or e.on_with == null) return own;
        const v = by orelse return null;
        return if (!blank(v) and different(entry(e.on_with.?).syntax, v)) "1" else null;
    }
};

pub const entries = [_]Entry{
    .{ .id = .TF_CACHE_EVICT, .families = &.{"inkling2_loop"}, .backend = "multiple", .scopes = &.{ .{ .backend = "cuda", .families = &.{"inkling2_loop"} }, .{ .backend = "metal", .families = &.{"inkling2_loop"} } }, .class = .experimental, .syntax = .present, .report_values = &.{"decayed_resume"}, .effect = "Opt into bounded resume credit for RAM snapshot eviction", .evidence = "#3241; synthetic host rows gate; default main unchanged" },
    .{ .id = .TF_KV_SHARE, .families = &.{"inkling2_loop"}, .class = .identical, .effect = "Keep prompt states over the core KV pool", .evidence = "#1657" },
    .{ .id = .TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS, .families = &.{"inkling2_loop"}, .class = .identical, .syntax = .one, .effect = "A new prompt state that fits only by evicting another conversation's is not kept", .evidence = "#2346" },
};

comptime {
    @setEvalBranchQuota(20000);
    for (std.enums.values(Switch)) |id| {
        var found = false;
        for (entries) |e| if (e.id == id) {
            found = true;
        };
        if (!found) @compileError("Every profile switch needs a registry entry");
    }
    for (entries, 0..) |e, i| {
        if (e.stable != null) @compileError("The stable foundation must not supply new switch defaults");
        for (entries[0..i]) |previous| {
            if (previous.id != e.id) continue;
            for (e.families) |family| for ([_][]const u8{ "cuda", "metal", "hip", "xpu" }) |backend| {
                if (e.applies(family, backend) and previous.applies(family, backend))
                    @compileError("Profile switch rows must have disjoint family/backend scopes");
            };
        }
    }
}

/// Rows for one variable share its lookup and stable default; reporting uses each row's family/backend scope.
pub fn entry(id: Switch) Entry {
    for (entries) |e| if (e.id == id) return e;
    unreachable;
}

/// A present environment value wins byte for byte, even empty, zero, or invalid for the family's parser.
pub fn resolve(profile: Profile, id: Switch, environment: ?[:0]const u8) ?[:0]const u8 {
    if (environment) |v| return v;
    return switch (profile) {
        .stable => entry(id).stable,
    };
}

/// The only served profile is stable; no global setting or environment mutation is needed to select it.
pub inline fn get(comptime id: Switch) ?[:0]const u8 {
    return value(.stable, id);
}

/// `get` for a reader that parses the text: empty or whitespace-only text reads as unset (`docs/environment.md`).
pub inline fn given(comptime id: Switch) ?[:0]const u8 {
    const v = get(id) orelse return null;
    return if (blank(v)) resolve(.stable, id, null) else v;
}

/// Empty or whitespace-only text, which a parsing reader takes as unset.
fn blank(v: []const u8) bool {
    return std.mem.trim(u8, v, " \t\r\n").len == 0;
}

/// One switch's value for a profile chosen at runtime: the same environment-first rule as `get`.
pub fn value(profile: Profile, id: Switch) ?[:0]const u8 {
    if (entry(id).members != null) return null;
    const raw = std.c.getenv(entry(id).name());
    return resolve(profile, id, if (raw) |v| std.mem.span(v) else null);
}

/// The registry row a switch's environment name belongs to; null for a name the table does not cover.
pub fn registered(name: []const u8) ?Switch {
    return std.meta.stringToEnum(Switch, name);
}

/// A runtime name lookup: a registered switch resolves through the profile, any other name through libc as before.
pub fn lookup(name: [:0]const u8) ?[:0]const u8 {
    const raw = if (std.c.getenv(name)) |v| std.mem.span(v) else null;
    if (registered(name)) |id| return resolve(.stable, id, raw);
    return raw;
}
