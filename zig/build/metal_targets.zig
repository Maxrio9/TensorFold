//! The native Metal server and Inkling 2's embedded-source shaders.
const std = @import("std");
const inkling2 = @import("inkling2_host.zig");

fn server(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, build_options: *std.Build.Step.Options, sdk: ?[]const u8) struct { exe: *std.Build.Step.Compile, native: *std.Build.Module, family: *std.Build.Module } {
    const family = inkling2.module(b, target, optimize, "zig/src/inkling2_native.zig");
    const metal = family.import_table.get("metal").?;
    if (sdk) |path| {
        metal.addSystemFrameworkPath(b.graph.cwdRelativePath(b.pathJoin(&.{ path, "System/Library/Frameworks" })));
        metal.addLibraryPath(b.graph.cwdRelativePath(b.pathJoin(&.{ path, "usr/lib" })));
    }
    const mods = @import("cuda.zig").shared(b, target, optimize);
    family.addImport("engine_api", mods.api);
    family.addImport("lanes", mods.lanes);
    family.addImport("core", mods.core);
    family.addImport("tokenizer", mods.tokenizer);
    const native = b.createModule(.{ .root_source_file = b.path("zig/src/native/metal.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{
        .{ .name = "engine_api", .module = mods.api },
        .{ .name = "metal", .module = metal },
        .{ .name = "inkling2_native", .module = family },
    } });
    return .{ .exe = @import("metal_server.zig").nativeServer(b, target, mods, native, build_options), .native = native, .family = family };
}

pub fn targets(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, build_options: *std.Build.Step.Options, all: *std.Build.Step) void {
    const built = server(b, target, optimize, build_options, null);
    const install = b.addInstallArtifact(built.exe, .{ .dest_dir = .{ .override = .{ .custom = "native/bin" } } });
    b.step("native", "Build the native Metal server").dependOn(&install.step);
    b.getInstallStep().dependOn(&install.step);

    const runner = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/metal_inkling2_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "core", .module = built.family.import_table.get("core").? }, .{ .name = "inkling2_native", .module = built.family } },
    });
    for ([_][]const u8{ "metal", "inkling2_metal", "inkling2_glue_plan", "inkling2_loop_plan", "inkling2_runtime_plan" }) |name|
        runner.addImport(name, built.family.import_table.get(name).?);
    const checks = b.addExecutable(.{ .name = "tf-inkling2-metal-contract", .root_module = runner });
    b.step("tf-inkling2-metal-contract", "Build the Mini Metal contract runner").dependOn(&b.addInstallArtifact(checks, .{}).step);
    b.step("kernel-contract", "Run the Mini Metal kernel contracts").dependOn(&b.addRunArtifact(checks).step);

    const source = b.createModule(.{ .root_source_file = b.path("zig/src/native/inkling2_capabilities_test.zig"), .target = target, .optimize = .Debug, .link_libc = true });
    source.addImport("native_metal", built.native);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = source }));
    all.dependOn(&run.step);
    b.step("test-inkling2-metal-capabilities", "Inkling 2 Mini checkpoint-format capabilities").dependOn(&run.step);
}

pub fn distServer(b: *std.Build, target: std.Build.ResolvedTarget, build_options: *std.Build.Step.Options, sdk: []const u8) *std.Build.Step.Compile {
    const built = server(b, target, .fast, build_options, sdk);
    built.exe.root_module.strip = true;
    return built.exe;
}
