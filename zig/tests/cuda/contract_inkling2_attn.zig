//! Inkling 2's attention kernels (inkling2/attention.cu, prompt_attention.cu) under the contract, with controls.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const g = @import("core").contract.gates;
const K = @import("inkling2").kernels;
const rows = @import("contract_inkling2_attn_rows.zig");
const prep = @import("contract_inkling2_attn_prep.zig");

/// The attention launches as the forward makes them: prep, the bias table, then the chunks and their merge.
pub const Set = struct {
    k: K.Kernels = undefined,
    loaded: bool = false,
    attns: [7]rows.Attn = undefined,
    fp8_attns: [4]rows.Attn = undefined,
    slide_attns: [2]rows.Attn = undefined,
    fp8_prefetch: [2]rows.Attn = undefined,
    paged_attns: [7]rows.Attn = undefined,
    fused_attns: [2]?rows.Attn = @splat(null),
    batched_attns: [3]rows.Attn = undefined,
    preps: [4]prep.Prep = undefined,
    tables: [2]prep.Table = undefined,

    /// Every registration (the fold first: the split and prompt launches must equal its bits), then the controls.
    pub fn init(set: *Set, gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !void {
        {
            set.k = try K.Kernels.load(gpu.d);
            errdefer set.k.unload();
            try set.k.enableFp8Prefetch();
        }
        const forms = [_]struct { rows.Path, rows.Plant }{ .{ .sliding, .none }, .{ .fold, .none }, .{ .split, .none }, .{ .prompt, .none }, .{ .sliding, .late_bias }, .{ .fold, .no_sink }, .{ .prompt, .q_ulp } };
        for (&set.attns, forms) |*x, f| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .k = &set.k, .path = f[0], .plant = f[1] };
        for (&set.preps, 0..) |*x, i|
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .k = &set.k, .global = i > 0, .tau_off = i == 2, .paged = i == 3 };
        for (&set.tables, 0..) |*x, i| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .k = &set.k, .late = i == 1 };
        for (&set.fp8_attns, forms[0..4]) |*x, f| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .k = &set.k, .path = f[0], .fp8 = true };
        for (&set.slide_attns, [_]bool{ false, true }) |*x, fp8|
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .k = &set.k, .path = .sliding_prompt, .fp8 = fp8 };
        for (&set.fp8_prefetch, [_]rows.Path{ .sliding, .split }) |*x, path| {
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .k = &set.k, .path = path, .fp8 = true, .prefetch = true };
        }
        const global_paths = [_]rows.Path{ .fold, .split, .prompt };
        for (&set.paged_attns, 0..) |*x, i| x.* = .{
            .rig = .{ .gpu = gpu, .s = s },
            .k = &set.k,
            .path = if (i == 6) .split else global_paths[i % global_paths.len],
            .fp8 = i >= global_paths.len,
            .prefetch = i == 6,
            .paged = true,
        };
        for (&set.batched_attns, 0..) |*x, i| x.* = .{
            .rig = .{ .gpu = gpu, .s = s },
            .k = &set.k,
            .path = if (i == 0) .sliding else .split,
            .fp8 = i != 0,
            .prefetch = i == 2,
            .paged = i != 0,
            .batched = true,
        };
        set.loaded = true;
        errdefer set.deinit();
        if (try gpu.d.currentCapability() >= 120 and set.k.attn_slide != null) {
            try set.k.enableFusedPrompt(false, false);
            for (&set.fused_attns, [_]rows.Path{ .sliding_prompt, .prompt }) |*x, path| x.* = .{
                .rig = .{ .gpu = gpu, .s = s },
                .k = &set.k,
                .path = path,
                .fp8 = true,
                .paged = path == .prompt,
                .fused_bias = true,
            };
        }
        for (set.preps[0..2]) |*x| try list.append(a, x.kernel());
        try list.append(a, set.tables[0].kernel());
        for (set.attns[0..4]) |*x| try list.append(a, x.kernel());
        for (&set.fp8_attns) |*x| try list.append(a, x.kernel());
        for (&set.slide_attns) |*x| try list.append(a, x.kernel());
        for (&set.fp8_prefetch) |*x| try list.append(a, x.kernel());
        try list.append(a, set.preps[3].kernel());
        for (&set.paged_attns) |*x| try list.append(a, x.kernel());
        for (&set.fused_attns) |*x| if (x.*) |*a_fused| try list.append(a, a_fused.kernel());
        for (&set.batched_attns) |*x| try list.append(a, x.kernel());
        try list.append(a, set.preps[2].kernel());
        try list.append(a, set.tables[1].kernel());
        for (set.attns[4..]) |*x| try list.append(a, x.kernel());
    }

    pub fn deinit(set: *Set) void {
        if (!set.loaded) return;
        for (&set.attns) |*x| x.deinit();
        for (&set.fp8_attns) |*x| x.deinit();
        for (&set.slide_attns) |*x| x.deinit();
        for (&set.fp8_prefetch) |*x| x.deinit();
        for (&set.paged_attns) |*x| x.deinit();
        for (&set.batched_attns) |*x| x.deinit();
        for (&set.preps) |*x| x.deinit();
        for (&set.tables) |*x| x.deinit();
        for (&set.fused_attns) |*x| if (x.*) |*a_fused| a_fused.deinit();
        set.k.unload();
        set.loaded = false;
    }
};
