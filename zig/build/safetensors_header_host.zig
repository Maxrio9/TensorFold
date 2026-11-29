//! Shared header validation through the core and cluster callers without GPU dependencies.
const std = @import("std");

pub fn steps(b: *std.Build, core: *std.Build.Module, all: *std.Build.Step) void {
    const pth_run = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/core/torch_pth.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true }), .filters = &.{"a tensor shape whose element count wraps"} }));
    b.step("test-torch-pth-overflow-host", "Malformed tensor shape and storage arithmetic without a device").dependOn(&pth_run.step);
    all.dependOn(&pth_run.step);
    const checkpoint = b.createModule(.{ .root_source_file = b.path("zig/src/cluster/checkpoint.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "core", .module = core }} });
    const root = b.createModule(.{ .root_source_file = b.path("zig/safetensors_header_host.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "cluster_checkpoint", .module = checkpoint } } });
    const fuzz_run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"safetensors shared:"} }));
    b.step("test-safetensors-header-host", "Malformed header sweeps through both callers without shaders").dependOn(&fuzz_run.step);
    all.dependOn(&fuzz_run.step);
    const checkpoint_run = b.addRunArtifact(b.addTest(.{ .root_module = checkpoint }));
    b.step("test-cluster-checkpoint-host", "Cluster metadata and range controls without shaders").dependOn(&checkpoint_run.step);
    all.dependOn(&checkpoint_run.step);
    const canon = b.createModule(.{ .root_source_file = b.path("zig/src/cluster/canon.zig"), .target = b.graph.host });
    const loader = b.createModule(.{ .root_source_file = b.path("zig/src/cluster/loader_test.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "canon", .module = canon } } });
    b.step("test-cluster-loader-host", "Cluster local-file and fake-peer loading without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = loader })).step);
}
