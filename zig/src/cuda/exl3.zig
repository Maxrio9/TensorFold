//! The EXL3 decode-row linear (exl3/linear.cu's device code): the plan, a layer's tensors, and the two kernels.
const std = @import("std");
const candidate = @import("exl3_candidate.zig");
const groups = @import("exl3_groups.zig");
const platform = @import("sys");
const driver = @import("driver.zig");
const abi = @import("abi.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");
const memory = @import("memory.zig");
const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

/// x's and y's element types (linear.cu DType).
pub const DType = enum(i32) { f16 = 0, bf16 = 1, f32 = 2 };

/// The three codebooks (exl3_format.zig's, numbered as the kernel's).
pub const Codebook = enum(u3) { inst3 = 0, mcg = 1, mul1 = 2 };

/// One compiled kernel: 2 * bits halves, a codebook, and the warps one block runs.
pub const Variant = struct { halves: u32, codebook: Codebook, warps: u32 };

/// Every instantiation of exl3_linear.cu: every width (whole bits, the mul1 half steps), 2, 4 and 8 warps.
pub const variants = blk: {
    var vs: [90]Variant = undefined;
    var i: usize = 0;
    const counts = [_]u32{ 4, 8, 2 }; // 2 last: the 4- and 8-warp indices stay as they were
    for (counts) |warps| {
        for ([_]u32{ 2, 1, 0 }) |cbi| {
            const cb: Codebook = @fromBackingInt(@intCast(cbi));
            var halves: u32 = 2;
            while (halves <= 16) : (halves += 2) {
                vs[i] = .{ .halves = halves, .codebook = cb, .warps = warps };
                i += 1;
            }
            if (cb != .mul1) continue; // the half steps exist only with mul1
            halves = 3;
            while (halves <= 13) : (halves += 2) { // the mul1 half steps, 1.5 to 6.5 bits (format.py's BITS)
                vs[i] = .{ .halves = halves, .codebook = cb, .warps = warps };
                i += 1;
            }
        }
    }
    break :blk vs;
};

/// The kernel's extern "C" name for an instantiation (linear.cu's TF_EXL3_LINEAR macro).
pub fn symbol(comptime halves: u32, comptime codebook: Codebook, comptime warps: u32) [:0]const u8 {
    return std.fmt.comptimePrint("tf_exl3_linear_{d}_{d}_{d}", .{ halves, @backingInt(codebook), warps });
}

pub const rot_in_symbol = "tf_exl3_rot_in";

const midm_tables = @import("exl3_midm.zig");
pub const Mpg = midm_tables.Mpg;
pub const mpg_variants = midm_tables.mpg_variants;
pub const Wc = midm_tables.Wc;
pub const wc_variants = midm_tables.wc_variants;
pub const wcPick = midm_tables.wcPick;
const wcShared = midm_tables.wcShared;
const mpgIndex = midm_tables.mpgIndex;

pub fn variantIndex(halves: u32, codebook: Codebook, warps: u32) ?usize {
    for (variants, 0..) |v, i| {
        if (v.halves == halves and v.codebook == codebook and v.warps == warps) return i;
    }
    return null;
}

/// From this many 128-column blocks a shape plans one K split, so a view that wide keeps the whole matrix's bits.
pub const wide_blocks = 64;

/// The kernel matmul launches after the rotation: a linear_wc, a mid-M kernel or the linear, by index.
pub const Pick = union(enum) { wc: usize, mpg: usize, linear: usize };

/// matmul's choice for m rows of `w` (null: no kernel for its width); a family's fixed plan keeps the linear.
pub fn pick(w: Weight, m: usize, midm: bool, use_wc: bool, min_rows: usize) ?Pick {
    return pickForDecodeWithMin(w, m, midm, use_wc, min_rows, 0, 0);
}

pub fn pickForDecode(w: Weight, m: usize, midm: bool, use_wc: bool, min_rows: usize, sms: usize) ?Pick {
    return pickForDecodeWithMin(w, m, midm, use_wc, min_rows, sms, 0);
}

pub fn pickForDecodeWithMin(w: Weight, m: usize, midm: bool, use_wc: bool, min_rows: usize, sms: usize, min_tiles_override: usize) ?Pick {
    const p = if (m <= 16) planOfForDecodeWithMin(w, sms, min_tiles_override) else planOf(w);
    const idx = variantIndex(w.halves, w.codebook, p.wk) orelse return null;
    if (!midm or w.sk != 0) return .{ .linear = idx };
    if (use_wc) if (wcPick(w, m, p.sk, p.wk, min_rows)) |wi| return .{ .wc = wi };
    // 17-48 rows: 16-row groups; 49-128: 32-row groups, each group's tiles decoded once (linear.cu's dispatch)
    if (m >= min_rows) if (mpgIndex(w.halves, w.codebook, p.wk, if (m > 48) 2 else 1)) |mi| return .{ .mpg = mi };
    return .{ .linear = idx };
}

/// A projection's launch parameters: split-K splits and warps per block.
pub const LaunchPlan = struct { sk: u32, wk: u32 };

/// What one shape launches, from the shape alone so a row's bits never depend on the row count (linear.py plan).
pub fn plan(k: usize, n: usize, blocks: usize, min_tiles: usize) LaunchPlan {
    const kt = k / 16;
    const nb = n / 128;
    var sk: usize = 1;
    var wk: usize = if (nb >= wide_blocks) 8 else 4;
    if (nb < wide_blocks) {
        while (nb * sk < blocks and sk < 64) sk *= 2;
    }
    while ((wk > 4 or sk > 1) and (kt % (sk * wk) != 0 or kt / (sk * wk) < min_tiles)) {
        if (wk > 4) wk = 4 else if (sk > 1) sk /= 2 else break;
    }
    return .{ .sk = @intCast(sk), .wk = @intCast(wk) };
}

/// Words between k tiles and 128-column blocks of one layout: strips [N/128, K/16, 8, W] or stored [K/16, N/16, W].
pub fn strides(k: usize, n: usize, halves: usize, strips: bool) struct { k: usize, nb: usize } {
    const words = halves * 4;
    return if (strips)
        .{ .k = 8 * words, .nb = (k / 16) * 8 * words }
    else
        .{ .k = (n / 16) * words, .nb = 8 * words };
}

/// One layer's tensors on the device: the trellis words, the Hadamard scales, the optional bias, shape and layout.
pub const Weight = struct {
    trellis: u64, // u32 words, `stride_k` and `stride_nb` apart
    suh: u64, // fp16 [k]
    svh: u64, // fp16 [n]
    bias: u64 = 0, // fp16 [n], 0 when the layer has none
    k: u32,
    n: u32,
    halves: u32, // 2 * bits, odd for the mul1 half steps
    codebook: Codebook,
    stride_k: u64,
    stride_nb: u64,
    sk: u32 = 0, // the K splits and warps a program the family fixed for this shape; 0: plan()'s
    wk: u32 = 0,

    /// Columns [from, from + n) as a view of the stored matrix: whole 128-column blocks, the parent's strides.
    pub fn columns(w: Weight, from: u32, n: u32) !Weight {
        if (from % 128 != 0 or n % 128 != 0 or n == 0 or @as(u64, from) + n > w.n) return error.Exl3Shape;
        var v = w;
        v.n = n;
        v.sk = 0; // a narrower view plans as its own shape
        v.wk = 0;
        v.trellis = w.trellis + @as(u64, from / 128) * w.stride_nb * 4;
        v.svh = w.svh + @as(u64, from) * 2;
        if (w.bias != 0) v.bias = w.bias + @as(u64, from) * 2;
        return v;
    }

    /// `columns` that launches the parent's (sk, wk) as it plans for the whole matrix, so each column keeps its bits.
    pub fn pinnedColumns(w: Weight, from: u32, n: u32) !Weight {
        var v = try w.columns(from, n);
        const p = planOf(w);
        v.sk = p.sk;
        v.wk = p.wk;
        return v;
    }
};

/// A weight's launch: the family's fixed (sk, wk) when given, else plan()'s; either is the shape's alone.
pub fn planOf(w: Weight) LaunchPlan {
    if (w.sk != 0) return .{ .sk = w.sk, .wk = w.wk };
    const p = plan(w.k, w.n, 192, 8);
    return .{ .sk = p.sk, .wk = p.wk };
}

pub fn planParamsForSms(sms: usize, min_tiles_override: usize) struct { blocks: usize, min_tiles: usize } {
    if (sms <= 64) {
        return .{ .blocks = 192, .min_tiles = if (min_tiles_override != 0) min_tiles_override else 8 };
    }
    const blocks: usize = @max(@as(usize, 192), sms * 2);
    const auto_min: usize = if (sms >= 144) 3 else 4;
    return .{ .blocks = blocks, .min_tiles = if (min_tiles_override != 0) min_tiles_override else auto_min };
}

/// Narrow-decode (m <= 16) SM-aware split-K plan bounded so zBytes(m <= 16) never exceeds reserveBytes(128).z.
pub fn planOfForDecode(w: Weight, sms: usize) LaunchPlan {
    return planOfForDecodeWithMin(w, sms, 0);
}

pub fn planOfForDecodeWithMin(w: Weight, sms: usize, min_tiles_override: usize) LaunchPlan {
    const base = planOf(w);
    if (w.sk != 0 or base.sk <= 1 or sms == 0) return base;
    if (sms <= 64 and min_tiles_override == 0) return base;
    const cfg = planParamsForSms(sms, min_tiles_override);
    const p = plan(w.k, w.n, cfg.blocks, cfg.min_tiles);
    if (p.wk != base.wk) return base;
    const max_sk: u32 = base.sk * 8; // guarantees p.sk * 16 <= base.sk * 128 (zero extra z scratch)
    return .{ .sk = @min(p.sk, max_sk), .wk = p.wk };
}

fn multiprocessorCount(d: *const Driver) usize {
    var dev: abi.Device = 0;
    var sms: c_int = 0;
    if (d.api.cuCtxGetDevice(&dev) != abi.success) return 0;
    if (d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, dev) != abi.success or sms <= 0) return 0;
    return @intCast(sms);
}

/// Whether the current context's device takes programmatic dependent launches (compute capability 9.0 or newer).
fn dependentLaunches(d: *const Driver) bool {
    var dev: abi.Device = 0;
    var major: c_int = 0;
    if (d.api.cuCtxGetDevice(&dev) != abi.success) return false;
    return d.api.cuDeviceGetAttribute(&major, .compute_capability_major, dev) == abi.success and major >= 9;
}

/// The module and its kernels.
pub const Linear = struct {
    mod: Module,
    fns: [variants.len]Function,
    rot_in: Function,
    mpg: [mpg_variants.len]Function = undefined,
    group: [2]Function = undefined, // tf_exl3_group_8_2_{4,8}: projection groups of 4-bit mul1 layers
    rot_group: Function = undefined,
    segments: ?groups.Segments = null,
    wc: [wc_variants.len]Function = undefined,
    /// 17-128 rows of 4- and 6-bit mul1 layers on linear_wc (false: the mid-M kernels; the same bits either way).
    use_wc: bool = true,
    /// Programmatic dependent launch for the rotations and the decode-row linears (TF_EXL3_PDL=0: plain launches).
    pdl: bool = true,
    /// 17-128 rows on the mid-M kernels where a width has them (false: the linear at every row count, same bits).
    midm: bool = true,
    /// The least rows the mid-M kernels and linear_wc take (the kernel contract: 1, proving their bits at every count).
    min_rows: usize = 17,
    /// Active device multiprocessor count, for narrow-decode split-K scaling without changing planner allocations.
    sms: usize = 0,
    /// Optional TF_EXL3_MIN_TILES override (0 = auto from SM count), read once at load.
    min_tiles: u32 = 0,
    /// Deterministic decode mode keeps the baseline split-K plan across all row counts.
    stable_decode: bool = false,

    pub fn load(d: *const Driver) !Linear {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var l: Linear = .{ .mod = try Module.load(d, kernels.exl3_linear), .fns = undefined, .rot_in = undefined };
        errdefer l.mod.unload();
        l.rot_in = try l.mod.function(rot_in_symbol);
        inline for (0..variants.len) |i| {
            l.fns[i] = try l.mod.function(symbol(variants[i].halves, variants[i].codebook, variants[i].warps));
        }
        inline for (mpg_variants, 0..) |v, i| {
            l.mpg[i] = try l.mod.function(std.fmt.comptimePrint("tf_exl3_mpg_{d}_{d}_{d}", .{ v.halves, v.warps, v.p }));
        }
        inline for (wc_variants, 0..) |v, i| {
            l.wc[i] = try l.mod.function(std.fmt.comptimePrint("tf_exl3_wc_{d}_{d}_{d}_{d}", .{ v.halves, v.mt, v.ks, @intFromBool(v.fold) }));
            try l.wc[i].allowDynamicShared(wcShared(v));
        }
        l.group = .{ try l.mod.function("tf_exl3_group_8_2_4"), try l.mod.function("tf_exl3_group_8_2_8") };
        l.rot_group = try l.mod.function("tf_exl3_rot_group");
        if ((d.currentCapability() catch 0) >= 120) l.segments = try groups.Segments.resolve(l.mod);
        l.pdl = dependentLaunches(d); // sm_90 and newer; the kernels' waits compile to nothing below
        if (platform.c.getenv("TF_EXL3_PDL")) |v| l.pdl = !std.mem.eql(u8, std.mem.span(v), "0");
        l.sms = multiprocessorCount(d);
        l.min_tiles = try platform.environment.read(u32, "TF_EXL3_MIN_TILES", 0);
        l.stable_decode = try platform.environment.read(bool, "TF_INKLING2_DECODE_STABLE_ARITHMETIC", false);
        return l;
    }

    pub fn unload(l: *Linear) void {
        l.mod.unload();
    }

    pub fn decodeSms(l: *const Linear, m: usize) usize {
        return if (m <= 16 and !l.stable_decode) l.sms else 0;
    }

    pub fn decodeMinTiles(l: *const Linear, m: usize) usize {
        return if (m <= 16 and !l.stable_decode) l.min_tiles else 0;
    }

    /// Shared bytes one call needs: WK * min(m, 8) * 128 floats of warp sums, at most 32 KB.
    pub fn sharedBytes(w: Weight, m: usize) u32 {
        return sharedBytesForDecodeWithMin(w, m, 0, 0);
    }

    pub fn sharedBytesForDecode(w: Weight, m: usize, sms: usize) u32 {
        return sharedBytesForDecodeWithMin(w, m, sms, 0);
    }

    pub fn sharedBytesForDecodeWithMin(w: Weight, m: usize, sms: usize, min_tiles_override: usize) u32 {
        const p = if (m <= 16) planOfForDecodeWithMin(w, sms, min_tiles_override) else planOf(w);
        return @intCast(p.wk * @min(m, 8) * 128 * 4);
    }

    /// Split partials one call needs (fp32 [sk, m, n]) when the plan splits K, else 0.
    pub fn zBytes(w: Weight, m: usize) usize {
        return zBytesForDecodeWithMin(w, m, 0, 0);
    }

    pub fn zBytesForDecode(w: Weight, m: usize, sms: usize) usize {
        return zBytesForDecodeWithMin(w, m, sms, 0);
    }

    pub fn zBytesForDecodeWithMin(w: Weight, m: usize, sms: usize, min_tiles_override: usize) usize {
        const p = if (m <= 16) planOfForDecodeWithMin(w, sms, min_tiles_override) else planOf(w);
        return if (p.sk > 1) @as(usize, p.sk) * m * w.n * 4 else 0;
    }

    /// Counter bytes one call needs: per pass and block, zeroed (fill8(0), never zeros()).
    pub fn counterBytes(w: Weight) usize {
        return 8 * (w.n / 128) * 4;
    }

    /// y [m, n] = x [m, k] through the weight; `xh` is fp16 [m, k] scratch, `z` the split partials, `counters` zeroed.
    pub fn matmul(l: *const Linear, s: Stream, w: Weight, x: u64, x_dtype: DType, m: usize, y: u64, y_dtype: DType, xh: u64, z: u64, counters: u64) !void {
        return l.matmulWithSms(s, w, x, x_dtype, m, y, y_dtype, xh, z, counters, l.decodeSms(m), l.decodeMinTiles(m));
    }

    pub fn matmulWithSms(l: *const Linear, s: Stream, w: Weight, x: u64, x_dtype: DType, m: usize, y: u64, y_dtype: DType, xh: u64, z: u64, counters: u64, eff_sms: usize, eff_min: usize) !void {
        // Shapes the loader admits (linear.py's k % 128 and n % 128, 1..128 rows) are returned errors here too.
        if (m < 1 or m > 128) return error.Exl3Shape;
        if (w.k % 128 != 0 or w.n % 128 != 0) return error.Exl3Shape;
        const p = if (m <= 16) planOfForDecodeWithMin(w, eff_sms, eff_min) else planOf(w);
        if ((w.k / 16) % (p.sk * p.wk) != 0) return error.Exl3Shape;
        const how = pickForDecodeWithMin(w, m, l.midm, l.use_wc, l.min_rows, eff_sms, eff_min) orelse return error.UnsupportedExl3Width;
        if (p.sk > 1 and z == 0) return error.Exl3Scratch;

        var r: launch_.Args = .{};
        r.add(x);
        r.add(w.suh);
        r.add(xh);
        r.add(@as(i32, @backingInt(x_dtype)));
        r.add(@as(i32, @intCast(m)));
        r.add(@as(i32, @intCast(w.k)));
        try launch_.launch(l.rot_in, .{
            .grid = .{ .x = @intCast((w.k / 128 + 3) / 4), .y = @intCast(m), .z = 1 },
            .block = .{ .x = 128, .y = 1, .z = 1 },
            .shared = 0,
            .pdl = l.pdl, // tf_exl3_rot_in waits for the previous kernel's rows itself
        }, s, &r);

        var args: launch_.Args = .{};
        args.add(xh);
        args.add(w.trellis);
        args.add(@as(i64, @intCast(w.stride_k)));
        args.add(@as(i64, @intCast(w.stride_nb)));
        args.add(w.svh);
        args.add(w.bias);
        args.add(y);
        args.add(if (p.sk > 1) z else @as(u64, 0));
        args.add(counters);
        args.add(@as(i32, @backingInt(y_dtype)));
        args.add(@as(i32, @intCast(w.n)));
        args.add(@as(i32, @intCast(p.sk)));
        args.add(@as(i32, @intCast(m)));
        args.add(@as(i32, @intCast(w.k)));
        switch (how) {
            .wc => |wi| {
                const v = wc_variants[wi];
                args.add(@as(i32, @intCast(p.wk))); // WcArgs: LinearArgs, then the plan's warps
                const rg = 16 * v.mt;
                try launch_.launch(l.wc[wi], .{
                    .grid = .{ .x = @intCast(w.n / 128 * ((m + rg - 1) / rg)), .y = if (v.fold) 1 else p.sk, .z = 1 },
                    .block = .{ .x = 256, .y = 1, .z = 1 },
                    .shared = wcShared(v),
                }, s, &args);
            },
            .mpg => |mi| {
                const rg = 16 * mpg_variants[mi].p;
                try launch_.launch(l.mpg[mi], .{
                    .grid = .{ .x = @intCast(w.n / 128 * ((m + rg - 1) / rg)), .y = p.sk, .z = 1 },
                    .block = .{ .x = @intCast(p.wk * 32), .y = 1, .z = 1 },
                    .shared = sharedBytesForDecodeWithMin(w, m, eff_sms, eff_min),
                }, s, &args);
            },
            .linear => |idx| try launch_.launch(l.fns[idx], .{
                .grid = .{ .x = @intCast(w.n / 128 * p.sk), .y = 1, .z = 1 },
                .block = .{ .x = @intCast(p.wk * 32), .y = 1, .z = 1 },
                .shared = sharedBytesForDecodeWithMin(w, m, eff_sms, eff_min),
                .pdl = l.pdl, // prefetches its weights, then waits for the rotation
            }, s, &args),
        }
    }

    /// y_i = x through each of `ws` in one rotation and one launch (a member's own bits); scratch back to back, zeroed.
    pub const matmulGroup = groups.matmulGroup;
};

pub const groupable = groups.groupable;
const GroupScratch = groups.GroupScratch;

/// The loaded kernels plus the scratch one stream's dense calls share; prompt rows run in 128-row blocks (forward.py).
pub const Dense = struct {
    d: *const Driver,
    lin: Linear,
    xh: ?memory.DeviceBuffer = null, // the rotated inputs, 128 rows of the widest layer at most
    z: ?memory.DeviceBuffer = null, // the split partials, 128 rows at most
    candidate_mod: ?Module = null,
    candidate_k: ?candidate.Kernels = null,
    implementation: enum { reference, tiles } = .reference,
    counters: ?memory.DeviceBuffer = null, // per pass and block: zeroed on the calls' stream, reset by the kernel

    pub fn load(d: *const Driver) !Dense {
        return .{ .d = d, .lin = try Linear.load(d) };
    }

    pub fn unload(de: *Dense) void {
        if (de.candidate_k) |*k| k.deinit();
        if (de.candidate_mod) |*m| m.unload();
        de.lin.unload();
        const slots = [_]*?memory.DeviceBuffer{ &de.xh, &de.z, &de.counters };
        for (slots) |slot| {
            if (slot.* != null) slot.*.?.free();
            slot.* = null;
        }
    }

    /// A scratch buffer's address, grown when a layer needs more than it holds.
    fn scratch(de: *Dense, slot: *?memory.DeviceBuffer, bytes: usize) !u64 {
        if (slot.* != null and slot.*.?.len >= bytes) return slot.*.?.ptr;
        const replacement = try memory.DeviceBuffer.alloc(de.d, bytes);
        if (slot.* != null) slot.*.?.free();
        slot.* = replacement;
        return slot.*.?.ptr;
    }

    pub const ScratchBytes = struct { z: usize = 0, counters: usize = 0, xh: usize = 0 };

    pub fn reserveBytes(w: Weight) ScratchBytes {
        return .{ .z = Linear.zBytes(w, 128), .counters = Linear.counterBytes(w), .xh = 128 * w.k * 2 };
    }

    /// Grow every scratch buffer to what 128 rows of `w` need on `s`, so a call in a graph capture allocates nothing.
    pub fn reserve(de: *Dense, s: Stream, w: Weight) !void {
        const bytes = reserveBytes(w);
        if (bytes.z > 0) _ = try de.scratch(&de.z, bytes.z);
        _ = try de.grownCounters(s, bytes.counters);
        _ = try de.scratch(&de.xh, bytes.xh);
    }

    /// The counters, zeroed on `s` when they grow: each block's last arriving program resets its own.
    fn grownCounters(de: *Dense, s: Stream, bytes: usize) !u64 {
        if (de.counters != null and de.counters.?.len >= bytes) return de.counters.?.ptr;
        const ptr = try de.scratch(&de.counters, bytes);
        try de.counters.?.fill8(0, s.handle);
        return ptr;
    }

    /// `reserve` for a group `decodeGroup` launches at once: its members' scratch side by side, at 16 rows.
    pub fn reserveGroup(de: *Dense, s: Stream, ws: []const Weight) !void {
        if (groupable(ws, 16)) _ = try de.groupScratch(s, ws, 16);
    }

    pub fn reserveSegments(de: *Dense, s: Stream, ws: [4]Weight) !void {
        if (de.lin.segments != null and groups.segmentable(ws)) _ = try de.allocateGroup(s, segmentBytes(ws));
    }

    pub fn segmentBytes(ws: [4]Weight) ScratchBytes {
        if (!groups.segmentable(ws)) return .{};
        return groupBytesAt(&ws, groups.segment_rows, groups.segment_rows);
    }

    pub fn decodeSegments(de: *Dense, s: Stream, ws: [4]Weight, xs: [4]u64, ys: [4]u64, rows: usize) !bool {
        const seg = de.lin.segments orelse return false;
        if (de.implementation != .reference or rows == 0 or rows > groups.segment_rows or !groups.segmentable(ws)) return false;
        const sc = try de.allocateGroup(s, groupBytesAt(&ws, rows, rows));
        try seg.run(s, ws, xs, ys, rows, sc, de.lin.pdl, de.lin.decodeSms(rows));
        return true;
    }

    pub fn reservePromptPair(de: *Dense, s: Stream, ws: [2]Weight) !void {
        _ = try de.groupScratch(s, &ws, 128);
    }

    /// A group's scratch at `rows`: its members' split partials, counters and rotated inputs side by side.
    pub fn groupScratch(de: *Dense, s: Stream, ws: []const Weight, rows: usize) !GroupScratch {
        return de.allocateGroup(s, groupBytes(ws, rows));
    }

    fn allocateGroup(de: *Dense, s: Stream, bytes: ScratchBytes) !GroupScratch {
        return .{
            .z = if (bytes.z > 0) try de.scratch(&de.z, bytes.z) else 0,
            .counters = try de.grownCounters(s, bytes.counters),
            .xh = try de.scratch(&de.xh, bytes.xh),
        };
    }

    pub fn groupBytes(ws: []const Weight, rows: usize) ScratchBytes {
        return groupBytesAt(ws, rows, 128);
    }

    fn groupBytesAt(ws: []const Weight, rows: usize, split_rows: usize) ScratchBytes {
        var bytes: ScratchBytes = .{ .xh = ws.len * rows * ws[0].k * 2 };
        for (ws) |w| {
            bytes.z += Linear.zBytes(w, split_rows);
            bytes.counters += Linear.counterBytes(w);
        }
        return bytes;
    }

    /// Decode rows: one call (the kernel takes 1..128), any count above in 128-row blocks.
    pub fn decode(de: *Dense, s: Stream, w: Weight, x: u64, x_dtype: DType, rows: usize, y: u64, y_dtype: DType) !void {
        if (de.implementation == .tiles) return de.tiles(s, w, x, x_dtype, rows, y, y_dtype, false);
        return de.blocks(s, w, x, x_dtype, rows, y, y_dtype);
    }

    /// Prompt rows: 128-row blocks of `matmul`, so a row's bits never depend on where its chunk starts.
    pub fn prompt(de: *Dense, s: Stream, w: Weight, x: u64, x_dtype: DType, rows: usize, y: u64, y_dtype: DType) !void {
        if (de.implementation == .tiles) return de.tiles(s, w, x, x_dtype, rows, y, y_dtype, true);
        return de.blocks(s, w, x, x_dtype, rows, y, y_dtype);
    }
    pub fn candidateWeight(w: Weight) !candidate.Matrix {
        const st = strides(w.k, w.n, w.halves, false);
        if (w.halves % 2 != 0 or w.bias != 0 or w.stride_k != st.k or w.stride_nb != st.nb)
            return error.CandidateFormat;
        const m: candidate.Matrix = .{ .trellis = w.trellis, .suh = w.suh, .svh = w.svh, .k = w.k, .n = w.n, .bits = w.halves / 2, .codebook = @fromBackingInt(@intCast(@backingInt(w.codebook))) };
        try m.check();
        return m;
    }

    fn tiles(de: *Dense, s: Stream, w: Weight, x: u64, xd: DType, rows: usize, y: u64, yd: DType, prompt_path: bool) !void {
        const m = try candidateWeight(w);
        if (xd != .bf16 or yd == .f16) return error.CandidateFormat;
        if (de.candidate_k == null or de.candidate_k.?.k_max < w.k) {
            if (!kernels.available) return error.BuiltWithoutKernels;
            var mod = try Module.load(de.d, kernels.exl3_candidate);
            errdefer mod.unload();
            const replacement = try candidate.Kernels.resolve(de.d, mod, w.k);
            if (de.candidate_k) |*k| k.deinit();
            if (de.candidate_mod) |*old| old.unload();
            de.candidate_mod = mod;
            de.candidate_k = replacement;
        }
        const k = &de.candidate_k.?;
        if (prompt_path) return k.prompt(s, x, w.k, m, y, rows, yd == .f32);
        return k.rows(s, x, w.k, m, y, rows, yd == .f32);
    }

    /// Decode rows of a projection group in one launch where `groupable`, else member by member (the same bits).
    pub fn decodeGroup(de: *Dense, s: Stream, ws: []const Weight, x: u64, x_dtype: DType, rows: usize, ys: []const u64, y_dtype: DType) !void {
        if (!groupable(ws, rows)) {
            for (ws, ys) |w, y| try de.decode(s, w, x, x_dtype, rows, y, y_dtype);
            return;
        }
        const sc = try de.groupScratch(s, ws, rows);
        try de.lin.matmulGroup(s, ws, x, x_dtype, rows, ys, y_dtype, sc.xh, sc.z, sc.counters);
    }

    fn blocks(de: *Dense, s: Stream, w: Weight, x: u64, x_dtype: DType, rows: usize, y: u64, y_dtype: DType) !void {
        const eff_sms = de.lin.decodeSms(rows);
        const eff_min = de.lin.decodeMinTiles(rows);
        const p = planOfForDecodeWithMin(w, eff_sms, eff_min);
        const z_need = if (eff_sms != 0) Linear.zBytesForDecodeWithMin(w, rows, eff_sms, eff_min) else Linear.zBytes(w, 128);
        const z: u64 = if (p.sk > 1) try de.scratch(&de.z, z_need) else 0;
        const counters = try de.grownCounters(s, Linear.counterBytes(w));
        const xe: u64 = if (x_dtype == .f32) 4 else 2;
        const ye: u64 = if (y_dtype == .f32) 4 else 2;
        var r: usize = 0;
        while (r < rows) : (r += 128) {
            const m = @min(rows - r, 128);
            const xh = try de.scratch(&de.xh, m * w.k * 2);
            try de.lin.matmulWithSms(s, w, x + @as(u64, r) * w.k * xe, x_dtype, m, y + @as(u64, r) * w.n * ye, y_dtype, xh, z, counters, eff_sms, eff_min);
        }
    }
};

test "the plan matches linear.py's for known shapes" {
    try std.testing.expectEqual(@as(@TypeOf(plan(0, 0, 192, 8)), .{ .sk = 8, .wk = 4 }), plan(4096, 1024, 192, 8));
    try std.testing.expectEqual(@as(@TypeOf(plan(0, 0, 192, 8)), .{ .sk = 2, .wk = 4 }), plan(1024, 4096, 192, 8));
    try std.testing.expectEqual(@as(@TypeOf(plan(0, 0, 192, 8)), .{ .sk = 4, .wk = 4 }), plan(2048, 512, 192, 8));
    try std.testing.expectEqual(@as(@TypeOf(plan(0, 0, 192, 8)), .{ .sk = 1, .wk = 4 }), plan(512, 1024, 192, 8));
    try std.testing.expectEqual(@as(@TypeOf(plan(0, 0, 192, 8)), .{ .sk = 1, .wk = 4 }), plan(512, 512, 192, 8));
    try std.testing.expectEqual(@as(@TypeOf(plan(0, 0, 192, 8)), .{ .sk = 4, .wk = 4 }), plan(2048, 4096, 192, 8));
}

test "the stored and strips strides of one layout" {
    try std.testing.expectEqual(@as(@TypeOf(strides(0, 0, 0, false)), .{ .k = 4096, .nb = 256 }), strides(4096, 2048, 8, false));
    try std.testing.expectEqual(@as(@TypeOf(strides(0, 0, 0, true)), .{ .k = 256, .nb = 65536 }), strides(4096, 2048, 8, true));
}

test "every variant's symbol is its instantiation's name" {
    try std.testing.expectEqualStrings("tf_exl3_linear_8_2_4", symbol(8, .mul1, 4));
    try std.testing.expectEqualStrings("tf_exl3_linear_7_2_8", symbol(7, .mul1, 8));
    try std.testing.expectEqualStrings("tf_exl3_linear_8_0_4", symbol(8, .inst3, 4));
    try std.testing.expectEqual(@as(?usize, 5), variantIndex(12, .mul1, 4));
    try std.testing.expectEqual(@as(?usize, 2), variantIndex(6, .mul1, 4));
    try std.testing.expectEqual(@as(?usize, null), variantIndex(3, .mcg, 4)); // the half steps are mul1's alone
}

test "matmul refuses shapes the loader would refuse, before any launch" {
    const l: Linear = .{ .mod = undefined, .fns = undefined, .rot_in = undefined };
    const s: Stream = undefined; // never reached: the refusal comes first
    const st = strides(4096, 1024, 8, false);
    const w: Weight = .{ .trellis = 0, .suh = 0, .svh = 0, .bias = 0, .k = 4096, .n = 1024, .halves = 8, .codebook = .mul1, .stride_k = st.k, .stride_nb = st.nb };
    try std.testing.expectError(error.Exl3Shape, l.matmul(s, w, 0, .bf16, 0, 0, .bf16, 0, 0, 0));
    try std.testing.expectError(error.Exl3Shape, l.matmul(s, w, 0, .bf16, 129, 0, .bf16, 0, 0, 0));
    var kbad = w;
    kbad.k = 144; // k % 16 == 0 but not a multiple of 128
    try std.testing.expectError(error.Exl3Shape, l.matmul(s, kbad, 0, .bf16, 8, 0, .bf16, 0, 0, 0));
    var nbad = w;
    nbad.n = 100;
    try std.testing.expectError(error.Exl3Shape, l.matmul(s, nbad, 0, .bf16, 8, 0, .bf16, 0, 0, 0));
    try std.testing.expectError(error.Exl3Scratch, l.matmul(s, w, 0, .bf16, 8, 0, .bf16, 0, 0, 0)); // plan(4096, 1024) splits K
}

test "a failed scratch allocation keeps the old scratch owned" {
    const mock = @import("exl3_mock.zig");
    var d = mock.init();
    var de: Dense = .{ .d = &d, .lin = undefined };
    var slot: ?memory.DeviceBuffer = try memory.DeviceBuffer.alloc(&d, 16);
    defer {
        if (mock.frees == 0) slot.?.free();
        slot = null;
    }
    mock.fail = true;
    try std.testing.expectError(error.NotReady, de.scratch(&slot, 32));
    try std.testing.expectEqual(@as(usize, 0), mock.frees);
    try std.testing.expectEqual(@as(usize, 16), slot.?.len);
}

test "a column view keeps the parent's strides and moves to its first 128-column block" {
    for ([_]bool{ false, true }) |strips| {
        const st = strides(256, 1024, 6, strips);
        const w: Weight = .{ .trellis = 0x1000, .suh = 0x2000, .svh = 0x3000, .bias = 0x4000, .k = 256, .n = 1024, .halves = 6, .codebook = .mul1, .stride_k = st.k, .stride_nb = st.nb };
        const v = try w.columns(384, 512);
        try std.testing.expectEqual(@as(u32, 512), v.n);
        try std.testing.expectEqual(w.trellis + 3 * st.nb * 4, v.trellis);
        try std.testing.expectEqual(w.svh + 384 * 2, v.svh);
        try std.testing.expectEqual(w.bias + 384 * 2, v.bias);
        try std.testing.expectEqual(w.suh, v.suh);
        try std.testing.expectEqual(w.stride_k, v.stride_k);
        try std.testing.expectEqual(w.stride_nb, v.stride_nb);
        try std.testing.expectEqual(w, try w.columns(0, 1024));
        try std.testing.expectError(error.Exl3Shape, w.columns(64, 128));
        try std.testing.expectError(error.Exl3Shape, w.columns(0, 192));
        try std.testing.expectError(error.Exl3Shape, w.columns(896, 256));
    }
}

test "the counters are zeroed on the calls' stream only as they grow" {
    const mock = @import("exl3_mock.zig");
    var d = mock.init();
    var de: Dense = .{ .d = &d, .lin = undefined };
    defer if (de.counters) |*c| c.free();
    const s: Stream = .{ .d = &d, .handle = @ptrFromInt(0x5100) };
    _ = try de.grownCounters(s, 64);
    try std.testing.expectEqual(@as(usize, 1), mock.memsets);
    try std.testing.expectEqual(s.handle, mock.memset_stream);
    _ = try de.grownCounters(s, 64);
    _ = try de.grownCounters(s, 32);
    try std.testing.expectEqual(@as(usize, 1), mock.memsets);
    _ = try de.grownCounters(s, 128);
    try std.testing.expectEqual(@as(usize, 2), mock.memsets);
    try std.testing.expectEqual(@as(usize, 0), mock.legacy_memsets);
}

test "candidate selection refuses layouts it cannot represent" {
    const st = strides(128, 256, 8, false);
    var w: Weight = .{ .trellis = 1, .suh = 2, .svh = 3, .k = 128, .n = 256, .halves = 8, .codebook = .mcg, .stride_k = st.k, .stride_nb = st.nb };
    try std.testing.expectEqual(@as(u32, 4), (try Dense.candidateWeight(w)).bits);
    w.halves = 7;
    try std.testing.expectError(error.CandidateFormat, Dense.candidateWeight(w));
    w.halves = 8;
    w.bias = 4;
    try std.testing.expectError(error.CandidateFormat, Dense.candidateWeight(w));
    w.bias = 0;
    w.stride_k = 0;
    try std.testing.expectError(error.CandidateFormat, Dense.candidateWeight(w));
}

test {
    _ = @import("exl3_dense_test.zig");
}
