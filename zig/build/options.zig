//! The backend options a build script may pass on every OS, declared for every target so one script fits all.
const std = @import("std");

/// The CUDA options, declared for every target: only a CUDA target reads them.
pub const Cuda = struct {
    nvcc: ?[]const u8,
    fatbins: ?[]const u8,
    sms: []const u8,
    strip: bool,
    native_fp_decode: bool,
};

/// The CUDA options for every target: a script that passes them where no CUDA step runs is not refused.
pub fn cuda(b: *std.Build) Cuda {
    const sm_help = "SASS targets, comma separated (default 121; 86, 89, 120 and 121 build)";
    const native_help = "qmmf FP4 and FP8 tiles decode natively (PTX ISA 9.2: nvcc 13.2+, sm_120a+)";
    const strip_help = "No debug info in the CUDA executables: no build machine paths leave with them";
    return .{
        .nvcc = b.option([]const u8, "nvcc", "nvcc (or a wrapper) that builds the CUDA kernel fatbins"),
        .fatbins = b.option([]const u8, "fatbins", "absolute directory of prebuilt <name>.fatbin files to embed"),
        .sms = b.option([]const u8, "sm", sm_help) orelse "121",
        .strip = b.option(bool, "strip", strip_help) orelse false,
        .native_fp_decode = b.option(bool, "native-fp-decode", native_help) orelse false,
    };
}

/// The tensor-parallel options, declared for every target: only the Linux step reads them.
pub const Tp = struct {
    nvcc: ?[]const u8,
    fatbin: ?[]const u8,
};

var tp_options: ?Tp = null;

/// Read once: tp.zig's runner and every family that embeds the mailbox kernel share them.
pub fn tp(b: *std.Build) Tp {
    if (tp_options) |o| return o;
    tp_options = .{
        .nvcc = b.option([]const u8, "tp-nvcc", "nvcc that builds the TP mailbox kernel"),
        .fatbin = b.option([]const u8, "tp-fatbin", "absolute path of a prebuilt tp_mailbox.fatbin to embed"),
    };
    return tp_options.?;
}
