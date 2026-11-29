const metal_build = @import("zig/build/metal_targets.zig");
const std = @import("std");
const builtin = @import("builtin");
const cuda_build = @import("zig/build/cuda.zig");
const dist_build = @import("zig/build/dist.zig");
const merge_build = @import("zig/build/merge.zig");
const hip_build = @import("zig/build/hip.zig");
const grammar_build = @import("zig/build/grammar.zig");
const server_build = @import("zig/build/server.zig");
const sys_build = @import("zig/build/sys.zig");

comptime {
    const required = std.mem.trim(u8, @embedFile(".zig-version"), "\r\n");
    if (!std.mem.eql(u8, builtin.zig_version_string, required))
        @compileError("TensorFold's Zig engine requires Zig " ++ required);
}

/// The page pool's own tests, and its checks under engine_api's paged store and lane host (kv_pool a module of its...
fn poolChecks(b: *std.Build, target: std.Build.ResolvedTarget, test_step: *std.Build.Step) void {
    const pool = b.createModule(.{ .root_source_file = b.path("zig/src/core/kv_pool.zig"), .target = target, .optimize = .Debug });
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = .Debug, .link_libc = true });
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const checks = b.createModule(.{ .root_source_file = b.path("zig/src/core/kv_pool_checks.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "kv_pool", .module = pool }, .{ .name = "engine_api", .module = api }, .{ .name = "lanes", .module = lanes } } });
    const step = b.step("test-kv-pool", "The KV page pool: layout, leases, injected failures, the paged store and lane-host admission");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = pool })).step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = checks })).step);
    test_step.dependOn(step);
}

pub fn build(b: *std.Build) void {
    @import("zig/build/fixed_cpu.zig").apply(b); // first: everything below compiles for the host it sets
    @import("zig/build/test_allocator.zig").checks(b);
    // -Dgpu: one server for one GPU, nothing else (zig/build/product.zig)
    if (@import("zig/build/product.zig").requested(b)) |gpu| {
        @import("zig/build/product.zig").build(b, gpu);
        return @import("zig/build/profile.zig").walk(b); // the one server's modules import the registry too
    }
    @import("zig/build/tokenizer_host.zig").steps(b);
    @import("zig/build/cluster_host.zig").steps(b);
    @import("zig/build/lane_halt_host.zig").steps(b);
    @import("zig/build/lane_status_host.zig").steps(b);
    @import("zig/build/cache_replay.zig").steps(b);
    const target = b.standardTargetOptions(.{});
    defer @import("zig/build/host_tests.zig").wire(b, target);
    @import("zig/build/copy_source.zig").steps(b);
    @import("zig/build/checkpoint_io_host.zig").steps(b, target);
    const release_version = b.option([]const u8, "version", "Release version, exactly MAJOR.MINOR.PATCH");
    if (release_version) |v| if (!dist_build.validVersion(v)) @panic("-Dversion must be exactly MAJOR.MINOR.PATCH");
    const build_options = b.addOptions();
    // Keep the existing manifest version for developer builds; releases require an explicit override.
    const manifest = @import("build.zig.zon");
    build_options.addOption([]const u8, "version", release_version orelse manifest.version);
    build_options.addOption(bool, "is_release", release_version != null);
    const slide_test_hooks = b.option(bool, "slide-test-hooks", "Living Weights test hooks, such as TF_SLIDE_FORGET_FAIL (never in a release)") orelse false;
    if (slide_test_hooks and release_version != null) @panic("-Dslide-test-hooks is for test builds: a -Dversion release never carries it");
    build_options.addOption(bool, "slide_test_hooks", slide_test_hooks);
    const optimize = b.option(std.builtin.OptimizeMode, "optimize", "debug, safe, fast or small (default fast)") orelse .fast;
    const test_step = b.step("test", "Unit tests (macOS includes available Metal device checks)");
    @import("zig/build/gguf_host.zig").steps(b, test_step);
    server_build.webHostTests(b, test_step);
    server_build.ollamaHostTests(b, test_step);
    server_build.launchHostTests(b, test_step);
    @import("zig/build/kernel_symbols.zig").tests(b, test_step);
    @import("zig/build/checkpoint_security.zig").tests(b, test_step);
    @import("zig/build/quant_geometry_host.zig").steps(b, test_step);
    @import("zig/build/stage.zig").steps(b, test_step);
    @import("zig/build/inkling2_host.zig").tests(b, target, test_step);
    // every tracked path checks out on Windows too
    const names_run = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/tests/portable_names.zig"), .target = target }) }));
    names_run.setCwd(b.path("."));
    names_run.has_side_effects = true; // it lists the tracked trees, and a reused pass can't see a name added since
    test_step.dependOn(&names_run.step);
    const cost_cases = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/cost_rule_cases.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
    }) });
    const cost_run = b.addRunArtifact(cost_cases);
    b.step("test-cost-rule", "CPU scripted window and interleaved head timing").dependOn(&cost_run.step);
    test_step.dependOn(&cost_run.step);
    const identity_cases = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/lanes/cost_identity.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    }) });
    const identity_run = b.addRunArtifact(identity_cases);
    b.step("test-cost-identity", "Streamed window-cost identity matches legacy bytes with bounded memory").dependOn(&identity_run.step);
    test_step.dependOn(&identity_run.step);
    merge_build.targets(b, target, optimize); // tensorfold merge's tests and tf-merge-check, host only on every OS
    // the dashboard page is text, so its test runs on every OS and Linux CI sees it (it ran only in the macOS suite)
    const dashboard = b.createModule(.{ .root_source_file = b.path("zig/src/server/dashboard_test.zig"), .target = target, .optimize = optimize, .link_libc = true });
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = dashboard })).step);
    // the backend options are declared for every target, so one build script may pass the same flags on every OS
    const cuda_options = @import("zig/build/options.zig").cuda(b);
    const tp_options = @import("zig/build/options.zig").tp(b);
    switch (target.result.os.tag) {
        .macos => metal_build.targets(b, target, optimize, build_options, test_step),
        .linux, .windows => cuda_build.targets(b, target, optimize, build_options, cuda_options),
        else => {},
    }
    const xgrammar = grammar_build.option(b);
    dist_build.targets(b, build_options, release_version, xgrammar);
    @import("zig/build/release_paths_step.zig").tests(b, test_step);
    @import("zig/build/sessions.zig").add(b, test_step);
    @import("zig/build/device.zig").steps(b, test_step);
    @import("zig/build/sessions_writes.zig").steps(b);
    @import("zig/build/tp.zig").add(b, target, optimize, test_step, tp_options);
    @import("zig/build/tp_check.zig").add(b, target, test_step);
    cuda_build.hostTests(b, build_options, test_step, target.result.os.tag != .macos);
    if (target.result.os.tag == .linux or target.result.os.tag == .windows) {
        // the engine seam's tests (lane_host.zig and its siblings), which the macOS branch runs from its own api module
        const lanes_mod = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = optimize, .link_libc = true });
        const api_mod = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes_mod }} });
        test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = api_mod })).step);
    }
    poolChecks(b, b.graph.host, test_step);
    @import("zig/build/kernel_contract.zig").hostTests(b, test_step);
    const with_hip = b.option(bool, "hip", "Enable the opt-in HIP backend and its host/device targets") orelse false;
    const hip_options = hip_build.options(b); // declared on every target (#1165), used only with -Dhip=true
    if (with_hip) hip_build.steps(b, target, optimize, test_step, hip_options);
    const lanes_cpu = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    grammar_build.steps(b, target, xgrammar, lanes_cpu);
    grammar_build.hostTests(b, test_step, lanes_cpu);
    @import("zig/build/startup_states_timing.zig").step(b);
    // the CPU-only fake server and engine-less CLI (zig build server-cpu), behind zig/tests/server/build.sh
    @import("zig/build/server.zig").cpuArtefacts(b, b.graph.host, optimize, build_options);
    @import("zig/build/mcdma_pair.zig").add(b, target);
    @import("zig/build/cache_index_timing.zig").step(b);
    // the chat template's nesting, step, stack and memory limits (zig/src/core/template/limits_test.zig), on every host
    const template_limits = b.createModule(.{ .root_source_file = b.path("zig/src/core/template/template.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true });
    b.step("test-template-limits-host", "Chat template nesting, render steps, stack and memory limits without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = template_limits, .filters = &.{"security:"} })).step);
    sys_build.wire(b);
    @import("zig/build/checkpoint_config.zig").tests(b);
    @import("zig/build/checkpoint_config.zig").wire(b);
    @import("zig/build/save_guard.zig").wire(b);
    @import("zig/build/bf16_round.zig").wire(b, test_step);
    @import("zig/build/config_modules.zig").wire(b, test_step);
    @import("zig/build/dev_tools.zig").wire(b, target);
    @import("zig/build/profile.zig").wire(b, test_step);
    @import("zig/build/test_allocator.zig").wire(b);
}

test {
    _ = dist_build;
}
