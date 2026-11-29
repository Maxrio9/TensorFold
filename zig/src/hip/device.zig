//! Read the HIP device architecture for the contract runner.

const std = @import("std");
const runtime = @import("runtime.zig");

pub const Device = struct {
    pub fn archName(r: *runtime.Runtime, index: c_int, out: []u8) runtime.Error![]const u8 {
        const Properties = *const fn (*anyopaque, c_int) callconv(.c) c_int;
        const get = r.lib.lookup(Properties, "hipGetDevicePropertiesR0600") orelse return error.MissingSymbol;
        var props: [16384]u8 align(8) = @splat(0);
        try runtime.check(get(&props, index));
        var at: usize = 256;
        while (at + 4 < props.len) : (at += 1) {
            if (!std.mem.startsWith(u8, props[at..], "gfx") or !std.ascii.isHex(props[at + 3])) continue;
            const text = std.mem.sliceTo(props[at..], 0);
            if (text.len > out.len) return error.Invalid;
            @memcpy(out[0..text.len], text);
            return out[0..text.len];
        }
        return error.Invalid;
    }
};
