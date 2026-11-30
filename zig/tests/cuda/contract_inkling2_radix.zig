//! DFlash2 radix top-16: the production generic slice is the byte-exact replacement oracle.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ref = @import("contract_inkling2_ops_ref.zig");
const Rig = @import("contract_rig.zig").Rig;
const c = core.contract.spec;
const g = core.contract.gates;

const shapes = [_]c.Shape{
    .{ .rows = 1, .n = 17, .k = 16 },
    .{ .rows = 3, .n = 4096, .k = 16 },
    .{ .rows = 2, .n = 4097, .k = 16 },
    .{ .rows = 1, .n = 65536, .k = 16 },
};
const words = 43;

pub const Check = struct {
    draws: *const cuda.sample.Draws,
    fault: bool = false,
    shape: c.Shape = undefined,
    input: u64 = 0,
    parts: u64 = 0,
    output: u64 = 0,
    baseline: []u8 = &.{},

    pub fn spec(self: *const Check) c.Spec {
        return .{ .name = if (self.fault) "control: radix drops last candidate" else "inkling2 DFlash2 radix top16", .accum = .none, .depth = ref.noSums, .out = .raw, .nan = .{ .stated = "nonfinite rows use the generic top-k scan" }, .served = &shapes };
    }
    pub fn control(self: *const Check) ?g.Gate {
        return if (self.fault) .shapes else null;
    }
    pub fn free(self: *Check, a: std.mem.Allocator) void {
        a.free(self.baseline);
        self.baseline = &.{};
    }
    pub fn prepare(self: *Check, a: std.mem.Allocator, rig: *Rig, shape: c.Shape, fill: g.Fill, rng: std.Random) !bool {
        self.free(a);
        self.shape = shape;
        const x = try a.alloc(u16, shape.rows * shape.n);
        defer a.free(x);
        for (x, 0..) |*v, i| v.* = c.toBf16(if (i % 31 == 0) 2 else (rng.float(f32) - 0.5) * 8);
        if (fill == .nonfinite) {
            x[0] = 0x7f80;
            x[1] = 0xff80;
            x[2] = 0x7fc0;
        }
        self.input = try ref.input(rig, x);
        self.parts = try rig.scratch(cuda.sample.Draws.topkPartsBytes(shape.n, 16, shape.rows));
        self.output = try rig.output(self.count());
        const baseline = try rig.scratch(self.count());
        try self.draws.topkRowsMode(rig.s, self.input, shape.n, 16, self.parts, baseline, shape.rows, false);
        self.baseline = try a.dupe(u8, try rig.bytes(baseline, self.count()));
        return true;
    }
    pub fn run(self: *Check, rig: *Rig) !void {
        try self.draws.topkRowsMode(rig.s, self.input, self.shape.n, if (self.fault) 15 else 16, self.parts, self.output, self.shape.rows, true);
    }
    pub fn count(self: *const Check) usize {
        return self.shape.rows * words * 4;
    }
    pub fn check(self: *const Check, _: std.mem.Allocator, got: []const u8, msg: []u8) !?[]const u8 {
        for (0..self.shape.rows) |row| for (0..16) |i| for ([_]usize{ 2 + i, 22 + i }) |field| {
            const at = (row * words + field) * 4;
            if (!std.mem.eql(u8, got[at..][0..4], self.baseline[at..][0..4]))
                return try std.fmt.bufPrint(msg, "row {d} candidate {d} field {d} differs from generic", .{ row, i, field });
        };
        return null;
    }
};
