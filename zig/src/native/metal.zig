//! Metal capability and checkpoint dispatch for Inkling 2 Mini.
const std = @import("std");
const api = @import("engine_api");
const shared = @import("metal_shared.zig");

pub const unsupported = @import("no_backend.zig").message;
pub const backends: []const []const u8 = &.{"metal"};
pub const families: []const api.Family = &.{.{ .model_type = "inkling2_loop", .formats = &.{"modelopt-nvfp4"} }};
pub const load_share_percent = @import("metal").ResidencySet.share_percent;
pub const chip = shared.chip;
pub const deviceName = shared.deviceName;

pub fn open(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    const report = @import("sys").optional_libraries.atBoundary();
    defer report.deinit();
    if (!std.mem.eql(u8, o.model_type, families[0].model_type)) {
        problem.* = try unsupported(a, o.model_type);
        return null;
    }
    if (@import("fsr_options.zig").refuse(o, problem)) return null;
    if (o.prompt_int8 or o.rope_yarn != null) {
        problem.* = if (o.prompt_int8) "--prompt-precision int8 is CUDA-only" else "--rope-yarn: the Metal engine has no YaRN rope; serve without --rope-yarn";
        return null;
    }
    if (@import("save_admission.zig").refused(io, o.dir, problem)) return null;
    return @import("inkling2_native").open(a, gpa, io, o, problem);
}
