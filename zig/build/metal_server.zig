//! The shared HTTP server over the Inkling 2 Mini Metal engine.
const std = @import("std");
const server_build = @import("server.zig");

pub fn nativeServer(b: *std.Build, target: std.Build.ResolvedTarget, mods: @import("cuda.zig").Shared, engines: *std.Build.Module, build_options: *std.Build.Step.Options) *std.Build.Step.Compile {
    const template = b.createModule(.{ .root_source_file = b.path("zig/src/core/template/template.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true });
    const exe = b.addExecutable(.{ .name = "tensorfold-native", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/server/main.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{ .{ .name = "core", .module = mods.core }, .{ .name = "engine_api", .module = mods.api }, .{ .name = "tokenizer", .module = mods.tokenizer }, .{ .name = "template", .module = template }, .{ .name = "native_engines", .module = engines }, .{ .name = "living", .module = mods.living }, .{ .name = "checkpoint_cli", .module = @import("cuda.zig").checkpointCli(b, target, .ReleaseSafe, null, engines, mods.core) } },
    }) });
    exe.root_module.addOptions("build_options", build_options);
    _ = server_build.addTo(b, exe.root_module, target, .ReleaseSafe);
    return exe;
}
