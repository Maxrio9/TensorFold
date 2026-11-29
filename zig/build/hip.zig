//! Inkling 2 Mini HIP attention contracts and the runtime they launch through.
const std = @import("std");
const builtin = @import("builtin");
const caps = @import("../src/hip/caps.zig");
const LazyPath = std.Build.LazyPath;
/// Some HIP SDKs ship only `hipcc.bat`, which CreateProcess cannot start: run it through `cmd /c call`.
fn hipccRun(b: *std.Build, hipcc: []const u8, args: []const []const u8) *std.Build.Step.Run {
    const bat = builtin.os.tag == .windows and std.mem.endsWith(u8, hipcc, ".bat");
    const run = if (bat)
        b.addSystemCommand(&.{ "cmd", "/c", "call" })
    else
        b.addSystemCommand(&.{hipcc});
    if (bat) run.addArg(hipcc);
    run.addArgs(args);
    return run;
}
/// The HIP compiler: `-Dhipcc`, then PATH, then `HIP_PATH`/`ROCM_PATH`'s bin (`hipcc.exe` first on Windows).
fn resolveHipcc(b: *std.Build, given: ?[]const u8) []const u8 {
    if (given) |path| return b.findProgram(.{ .names = &.{path} }) orelse path;
    const names: []const []const u8 = if (builtin.os.tag == .windows)
        &.{ "hipcc.exe", "hipcc.bat", "hipcc" }
    else
        &.{"hipcc"};
    if (b.findProgram(.{ .names = names })) |found| return found;
    for ([_][]const u8{ "HIP_PATH", "ROCM_PATH" }) |root| {
        const root_path = b.graph.environ_map.get(root) orelse continue;
        for ([_][]const u8{ "hipcc.exe", "hipcc.bat" }) |name| {
            const candidate = b.pathResolve(&.{ root_path, "bin", name });
            if (std.Io.Dir.accessAbsolute(b.graph.io, candidate, .{})) |_| return candidate else |_| {}
        }
    }
    return names[0];
}
/// HIP's options as given, declared whether or not -Dhip=true builds anything with them.
pub const Options = struct { hipcc: ?[]const u8, hip_include: ?[]const u8, hip_arch: ?[]const u8, device_lib: ?[]const u8, relax_branches: bool };
pub fn options(b: *std.Build) Options {
    return .{
        .hipcc = b.option([]const u8, "hipcc", "HIP compiler for model-free tests"),
        .hip_include = b.option([]const u8, "hip-include", "HIP header directory"),
        .hip_arch = b.option([]const u8, "hip-arch", "Exact GPU architecture for the probe code object"),
        .device_lib = b.option([]const u8, "hip-device-lib", "ROCm device bitcode directory (default <rocm>/lib/llvm/amdgcn/bitcode; Arch: <rocm>/amdgcn/bitcode)"),
        .relax_branches = b.option(bool, "hip-relax-branches", "Relax gfx1100 branches earlier (-amdgpu-s-branch-bits=15), for clang 21 (#1521)") orelse false,
    };
}
/// Register the attention contract and its host-only checks.
pub fn steps(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, test_step: *std.Build.Step, o: Options) void {
    const compiler = resolveHipcc(b, o.hipcc);
    const arch = o.hip_arch orelse "gfx1151";
    if (caps.Caps.of(arch) == null or std.mem.indexOfScalar(u8, arch, ':') != null)
        std.debug.panic("-Dhip-arch {s} is not an exact name in zig/src/hip/caps.zig", .{arch});
    const cc: Hipcc = .{ .name = compiler, .resolved = compiler, .device_lib = o.device_lib, .relax_branches = o.relax_branches };
    const work = runtime(b, target, optimize, kernelObjects(b, cc, arch));
    const host = runtime(b, b.graph.host, .Debug, b.createModule(.{ .root_source_file = b.addWriteFiles().add("kernels.zig", stub) }));
    @import("hip_contract.zig").steps(b, .{ .target = target, .optimize = optimize, .hipcc = cc, .arch = arch, .gpu = work, .host = host, .test_step = test_step });
}

fn runtime(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, kernels: *std.Build.Module) *std.Build.Module {
    const hip = b.createModule(.{ .root_source_file = b.path("zig/src/hip/root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    hip.addImport("core", @import("cuda.zig").shared(b, target, optimize).core);
    hip.addImport("hip_kernels", kernels);
    return hip;
}

const Source = struct { path: []const u8, strict: bool = false };
/// The model-free kernels' source groups, in zig/src/hip/kernels.zig's Group order.
const groups = [_]Source{
    .{ .path = "inkling2/attention.hip", .strict = true },
};
const headers = [_][]const u8{"inkling2/tile.hpp"};
/// The flags of the kernels' first build: no contraction, wave32 on RDNA, C++20.
const flags = [_][]const u8{ "-D__HIP_PLATFORM_AMD__=1", "-DUSE_ROCM=1", "-DHIPBLAS_V2", "-fPIC", "-DCUDA_HAS_FP16=1", "-DHIP_ENABLE_WARP_SYNC_BUILTINS=1", "-std=c++20", "-fno-gpu-rdc", "-mno-wavefrontsize64", "-ffp-contract=off" };
const stub = std.fmt.comptimePrint("pub const arch = \"\";\npub const images: [{d}][]align(8) const u8 = @splat(&.{{}});\n", .{groups.len});
/// One code object a group for `arch`, built with the caps table's instruction switches, as the `hip_kernels` module.
fn kernelObjects(b: *std.Build, cc: Hipcc, arch: []const u8) *std.Build.Module {
    const files = objectFiles(b, cc, arch);
    var decls: []const u8 = "";
    var refs: []const u8 = "";
    for (0..groups.len) |i| {
        decls = b.fmt("{s}const g{d} align(8) = @embedFile(\"group{d}.hsaco\").*;\n", .{ decls, i, i });
        refs = b.fmt("{s}&g{d}, ", .{ refs, i });
    }
    return b.createModule(.{ .root_source_file = files.add("kernels.zig", b.fmt("pub const arch = \"{s}\";\n{s}pub const images = [_][]align(8) const u8{{ {s}}};\n", .{ arch, decls, refs })) });
}
/// The HIP compiler as the build found it, the device bitcode it links, and whether gfx1100 relaxes branches earlier.
pub const Hipcc = struct { name: []const u8, resolved: []const u8, device_lib: ?[]const u8, relax_branches: bool = false };

/// The groups' code objects for `arch` in one directory, group0.hsaco onward.
pub fn objectFiles(b: *std.Build, cc: Hipcc, arch: []const u8) *std.Build.Step.WriteFile {
    const files = b.addWriteFiles();
    for (groups, 0..) |g, i| {
        const name = b.fmt("group{d}.hsaco", .{i});
        const source = b.path(b.fmt("zig/kernels/hip/{s}", .{g.path}));
        _ = files.addCopyFile(compileSource(b, cc, arch, source, name, g.strict), name);
    }
    return files;
}

/// One source's code object for `arch`, with the kernels' flags and the caps table's instruction switches.
pub fn compile(b: *std.Build, cc: Hipcc, arch: []const u8, source: std.Build.LazyPath, out: []const u8) LazyPath {
    return compileSource(b, cc, arch, source, out, false);
}

/// `compile`, with `-O2 -fno-fast-math -fdenormal-fp-math=ieee` after the common flags when `strict`.
fn compileSource(b: *std.Build, cc: Hipcc, arch: []const u8, source: LazyPath, out: []const u8, strict: bool) LazyPath {
    const c = caps.Caps.of(arch).?;
    const root = std.fs.path.dirname(std.fs.path.dirname(cc.resolved) orelse ".") orelse ".";
    const run = hipccRun(b, cc.name, &.{"--genco"});
    run.addArgs(&flags);
    if (strict) run.addArgs(&.{ "-O2", "-fno-fast-math", "-fdenormal-fp-math=ieee" });
    run.addArg(b.fmt("-DTF_WAVE={d}", .{c.wave}));
    run.addArg(b.fmt("-DTF_DOT2_F16={d}", .{@intFromBool(c.dot2_f16)}));
    run.addArg(b.fmt("-DTF_DOT2_BF16={d}", .{@intFromBool(c.dot2_bf16)}));
    run.addArg(b.fmt("-DTF_SDOT4={d}", .{@intFromBool(c.sdot4)}));
    run.addArg(b.fmt("-DTF_SDOT8={d}", .{@intFromBool(c.sdot8)}));
    run.addArg(b.fmt("-DTF_MATRIX={d}", .{@intFromBool(c.matrix != .none)}));
    run.addArg(b.fmt("-DTF_DOT2_SIGNED_ZERO={d}", .{@intFromBool(c.dot2_signed_zero)}));
    run.addArg(b.fmt("--rocm-path={s}", .{root}));
    const lib = cc.device_lib orelse b.fmt("{s}/lib/llvm/amdgcn/bitcode", .{root});
    run.addArg(b.fmt("--rocm-device-lib-path={s}", .{lib}));
    run.addArg(b.fmt("--offload-arch={s}", .{arch}));
    // clang 21 leaves a branch of affine_dot2_stream_relu2_pair<Dot, 6, 1, 8> past simm16 on gfx1100 (#1521)
    if (cc.relax_branches and std.mem.eql(u8, arch, "gfx1100")) run.addArgs(&.{ "-mllvm", "-amdgpu-s-branch-bits=15" });
    run.addPrefixedDirectoryArg("-I", b.path("zig/kernels/hip"));
    for (headers) |h| run.addFileInput(b.path(b.fmt("zig/kernels/hip/{s}", .{h})));
    run.addArg("-o");
    const object = run.addOutputFileArg(out);
    run.addFileArg(source);
    return object;
}
