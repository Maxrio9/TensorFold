//! The CUDA half of the root build: kernel fatbins with their Python extensions' nvcc flags, the runtime, the CLI.
const std = @import("std");
const catalog = @import("cuda_kernels.zig");
pub const Kernel = catalog.Kernel;
pub const kernels = catalog.kernels;
pub const runtime = @import("cuda_runtime.zig").runtime;

pub const Shared = struct {
    core: *std.Build.Module,
    lanes: *std.Build.Module,
    tokenizer: *std.Build.Module,
    living: *std.Build.Module,
    api: *std.Build.Module,
};

pub fn shared(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) Shared {
    const tokenizer = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
    core.addImport("tokenizer", tokenizer);
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const living = b.createModule(.{ .root_source_file = b.path("zig/src/living/living.zig"), .target = target, .optimize = optimize, .link_libc = true });
    core.addImport("living", living);
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    return .{ .core = core, .lanes = lanes, .tokenizer = tokenizer, .living = living, .api = api };
}

fn engines(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, mods: Shared) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/src/native/cuda.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{
        .{ .name = "cuda", .module = cuda },
        .{ .name = "core", .module = mods.core },
        .{ .name = "lanes", .module = mods.lanes },
        .{ .name = "engine_api", .module = mods.api },
        .{ .name = "inkling2", .module = @import("inkling2.zig").module(b, target, optimize, cuda, mods.core, mods.lanes) },
    } });
}

/// Linux targets: fatbins (-Dnvcc builds them, -Dfatbins embeds prebuilt ones), `tensorfold` and `tf-cuda-test`.
pub fn targets(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, build_options: *std.Build.Step.Options, opts: @import("options.zig").Cuda) void {
    const nvcc = opts.nvcc;
    const prebuilt = opts.fatbins;
    const sms = opts.sms;
    const strip = opts.strip;
    // the compiler's version text is an input of every fatbin, so a new nvcc rebuilds them all
    const version: ?std.Build.LazyPath = if (prebuilt == null and nvcc != null) blk: {
        const run = b.addSystemCommand(&.{ nvcc.?, "--version" });
        run.has_side_effects = true;
        break :blk run.captureStdOut(.{});
    } else null;
    var images: [kernels.len]?std.Build.LazyPath = @splat(null);
    const fatbin_step = b.step("fatbins", "Build and install the CUDA kernel fatbins alone");
    for (kernels, &images) |k, *image| {
        if (prebuilt) |dir| {
            image.* = b.graph.cwdRelativePath(b.pathJoin(&.{ dir, b.fmt("{s}.fatbin", .{k.name}) }));
        } else if (nvcc) |tool| {
            image.* = fatbin(b, tool, version.?, catalog.nativeFp(b.allocator, k, opts.native_fp_decode), sms);
        }
        if (image.*) |file| fatbin_step.dependOn(&b.addInstallFile(file, b.fmt("fatbin/{s}.fatbin", .{k.name})).step);
    }
    const cuda = @import("cuda_runtime.zig").runtimeWithTargets(b, target, optimize, if (nvcc != null or prebuilt != null) &images else &.{}, null, if (nvcc != null and prebuilt == null) sms else "");
    const mods = shared(b, target, optimize);
    @import("inkling2.zig").targets(b, target, optimize, strip, cuda, mods.core, mods.lanes);
    const server = nativeServer(b, target, optimize, cuda, mods, build_options, true, strip);
    b.step("compile-config-server", "Compile the CUDA server without installing or running").dependOn(&server.step);
}

/// The checkpoint subcommands' module: `models`, `info` and `pull` over the CUDA families.
pub fn checkpointCli(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: ?bool, engines_mod: *std.Build.Module, core: *std.Build.Module) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path("zig/src/cli/cli.zig"), .target = target, .optimize = optimize, .link_libc = true, .strip = strip, .imports = &.{ .{ .name = "native_engines", .module = engines_mod }, .{ .name = "core", .module = core } } });
}

/// `zig build native`: tensorfold-native with the CUDA engines into zig-out/native/bin, as the Metal build makes it.
pub fn nativeServer(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, mods: Shared, build_options: *std.Build.Step.Options, install_native: bool, strip: ?bool) *std.Build.Step.Compile {
    const native = engines(b, target, optimize, cuda, mods);
    // the HTTP side keeps its safety checks; the engine below it runs at `optimize` (the tokenizer is the family's)
    const template = b.createModule(.{ .root_source_file = b.path("zig/src/core/template/template.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true });
    const exe = b.addExecutable(.{ .name = "tensorfold-native", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/server/main.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{ .{ .name = "core", .module = mods.core }, .{ .name = "engine_api", .module = mods.api }, .{ .name = "tokenizer", .module = mods.tokenizer }, .{ .name = "template", .module = template }, .{ .name = "native_engines", .module = native }, .{ .name = "living", .module = mods.living }, .{ .name = "checkpoint_cli", .module = checkpointCli(b, target, .ReleaseSafe, null, native, mods.core) } },
    }) });
    exe.root_module.addOptions("build_options", build_options);
    _ = @import("server.zig").addTo(b, exe.root_module, target, .ReleaseSafe);
    if (!install_native) {
        exe.root_module.strip = true;
        return exe;
    }
    // before the install step, which decides then whether a .pdb comes with the executable
    exe.root_module.strip = strip;
    const install = b.addInstallArtifact(exe, .{ .dest_dir = .{ .override = .{ .custom = "native/bin" } } });
    b.step("native", "Build the native CUDA server").dependOn(&install.step);
    b.getInstallStep().dependOn(&install.step);
    return exe;
}
/// CPU tests for the CUDA runtime, shared core, lanes and CUDA family, on any host.
pub fn hostTests(b: *std.Build, build_options: *std.Build.Step.Options, all: *std.Build.Step, server_steps: bool) void {
    const step = b.step("test-cuda-host", "The CUDA side's host unit tests alone (no GPU work)");
    all.dependOn(step);
    @import("release_version.zig").tests(b, step);
    @import("environment.zig").tests(b, step);
    @import("machine.zig").tests(b, step);
    const flags = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/build/cuda_release_flags.zig"),
        .target = b.graph.host,
    }) }));
    b.step("test-cuda-release-flags-host", "All CUDA image flags omit private source line data").dependOn(&flags.step);
    step.dependOn(&flags.step);
    @import("cuda_release_paths.zig").tests(b, step);
    @import("runtime_libraries.zig").tests(b, step);
    step.dependOn(@import("windows_host.zig").steps(b));
    const host = b.graph.host;
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/build/check_fatbins.zig"), .target = host }) })).step);
    // the SASS profile rule (cuda_kernels.zig) and the -Dgpu check of prebuilt images
    for ([_][]const u8{ "zig/build/cuda_kernels.zig", "zig/build/check_product_fatbins.zig" }) |root|
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path(root), .target = host }) })).step);
    // ReleaseSafe keeps every runtime check and takes seconds, not minutes (#2242).
    const cuda = runtime(b, host, .ReleaseSafe, &.{});
    b.step("test-nccl-version-host", "Shared NCCL minimum without a communicator or GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = cuda, .filters = &.{"NCCL minimum:"} })).step);
    const runtime_run = b.addRunArtifact(b.addTest(.{ .root_module = cuda }));
    b.step("test-runtime-host", "Shared CUDA runtime and graph host regressions").dependOn(&runtime_run.step);
    step.dependOn(&runtime_run.step);
    const mods = shared(b, host, .Debug);
    @import("inkling2.zig").hostTests(b, host, cuda, mods.core, mods.lanes, step);
    @import("rows_host.zig").tests(b, mods.api, step);
    for ([_]*std.Build.Module{ mods.core, mods.api, mods.lanes }) |module|
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = module })).step);

    const native = engines(b, host, .Debug, cuda, mods);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native })).step);
    const memory_cli = checkpointCli(b, host, .Debug, false, native, mods.core);
    memory_cli.root_source_file = b.path("zig/src/cli/tests.zig");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = memory_cli })).step);
    const cli_memory = b.step("test-cli-memory-host", "Inkling 2 Mini checkpoint and context memory tests without devices");
    cli_memory.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{"Mini capacity:"} })).step);
    cli_memory.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = memory_cli, .filters = &.{ "info prints family", "issue 934:", "plan" } })).step);
    @import("cuda_server_host.zig").steps(b, host, cuda, mods, native, build_options, step, server_steps);
}

/// nvcc -fatbin with torch's flags, the kernel's own and one -gencode per SASS target, as the Python build passes them.
pub const fatbin = @import("cuda_fatbin.zig").fatbin;

/// Cross-build a release server, embedding the same fatbins on either host CPU.
pub fn distServer(b: *std.Build, target: std.Build.ResolvedTarget, build_options: *std.Build.Step.Options, prebuilt: ?[]const u8) *std.Build.Step.Compile {
    var images: [kernels.len]?std.Build.LazyPath = @splat(null);
    if (prebuilt) |dir| for (kernels, &images) |k, *image| {
        image.* = b.graph.cwdRelativePath(b.pathJoin(&.{ dir, b.fmt("{s}.fatbin", .{k.name}) }));
    };
    const cuda = @import("cuda_runtime.zig").runtimeWithTargets(b, target, .fast, if (prebuilt != null) &images else &.{}, null, release_sms);
    const mods = shared(b, target, .fast);
    return nativeServer(b, target, .fast, cuda, mods, build_options, false, null);
}

/// SASS targets every release fatbin holds: Ampere (sm_80, sm_86), RTX 50/PRO Blackwell (sm_120), GB10 (sm_121).
pub const release_sms = "80,86,120,121";

/// Validate the complete named input set, including images unused by today's server, and each file's release targets.
pub fn checkDistFatbins(b: *std.Build, dir: []const u8, privacy_tool: *std.Build.Step.Compile) *std.Build.Step {
    const tool = b.addExecutable(.{ .name = "check-fatbins", .root_module = b.createModule(.{ .root_source_file = b.path("zig/build/check_fatbins.zig"), .target = b.graph.host }) });
    const check = b.addRunArtifact(tool);
    check.addArg(release_sms);
    for (kernels) |k| check.addFileArg(b.graph.cwdRelativePath(b.pathJoin(&.{ dir, b.fmt("{s}.fatbin", .{k.name}) })));
    const privacy = @import("cuda_release_paths.zig").directory(b, privacy_tool, b.graph.cwdRelativePath(dir));
    privacy.dependOn(&check.step);
    return privacy;
}
