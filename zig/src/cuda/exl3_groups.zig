//! CUDA EXL3 projection tables and their shared rotation and split-K launches.
const exl3 = @import("exl3.zig");
const launch_ = @import("launch.zig");
const Module = @import("module.zig").Module;
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;
const Linear = exl3.Linear;
const Weight = exl3.Weight;
const DType = exl3.DType;
const planOf = exl3.planOf;

pub fn matmulGroup(l: *const Linear, s: Stream, ws: []const Weight, x: u64, x_dtype: DType, m: usize, ys: []const u64, y_dtype: DType, xh: u64, z: u64, counters: u64) !void {
    if (!groupable(ws, m) or ys.len != ws.len) return error.Exl3Group;
    const k = ws[0].k;
    var rot: RotGroupC = .{ .x = x, .suh = @splat(0), .xh = @splat(0), .x_dtype = @backingInt(x_dtype), .m = @intCast(m), .k = @intCast(k) };
    var g: GroupArgsC = .{ .l = undefined, .ends = @splat(0) };
    var zat = z;
    var cat = counters;
    var end: i32 = 0;
    for (ws, ys, 0..) |w, y, i| {
        const p = planOf(w);
        if (p.sk > 1 and z == 0) return error.Exl3Scratch;
        rot.suh[i] = w.suh;
        rot.xh[i] = xh + i * m * k * 2;
        g.l[i] = .{ .xh = rot.xh[i], .t = w.trellis, .stride_k = @intCast(w.stride_k), .stride_nb = @intCast(w.stride_nb), .svh = w.svh, .bias = w.bias, .y = y, .z = if (p.sk > 1) zat else 0, .counters = cat, .y_dtype = @backingInt(y_dtype), .n = @intCast(w.n), .sk = @intCast(p.sk), .m = @intCast(m), .k = @intCast(k) };
        zat += Linear.zBytes(w, m);
        cat += Linear.counterBytes(w);
        end += @intCast(w.n / 128 * p.sk);
        g.ends[i] = end;
    }
    for (ws.len..3) |i| g.ends[i] = end;
    var ra: launch_.Args = .{};
    ra.add(rot);
    try launch_.launch(l.rot_group, .{ .grid = .{ .x = @intCast((k / 128 + 3) / 4), .y = @intCast(m), .z = @intCast(ws.len) }, .block = .{ .x = 128, .y = 1, .z = 1 }, .pdl = l.pdl }, s, &ra);
    var ga: launch_.Args = .{};
    ga.add(g);
    const wk = planOf(ws[0]).wk;
    try launch_.launch(l.group[if (wk == 4) 0 else 1], .{ .grid = .{ .x = @intCast(end), .y = 1, .z = 1 }, .block = .{ .x = wk * 32, .y = 1, .z = 1 }, .shared = Linear.sharedBytes(ws[0], m), .pdl = l.pdl }, s, &ga);
}

/// Members one group launch takes: 2 or 3 4-bit mul1 layers of one K and one warp count, at 1 to 16 rows.
pub fn groupable(ws: []const Weight, m: usize) bool {
    if (ws.len < 2 or ws.len > 3 or m < 1 or m > 16) return false;
    const wk = planOf(ws[0]).wk;
    if (wk != 4 and wk != 8) return false;
    for (ws) |w| {
        if (w.halves != 8 or w.codebook != .mul1 or w.k != ws[0].k or planOf(w).wk != wk) return false;
        if (w.k % 128 != 0 or w.n % 128 != 0 or (w.k / 16) % (planOf(w).sk * wk) != 0) return false;
    }
    return true;
}

/// linear.cu's LinearArgs, GroupArgs and RotGroupArgs as the kernels read them.
const LinearArgsC = extern struct { xh: u64, t: u64, stride_k: i64, stride_nb: i64, svh: u64, bias: u64, y: u64, z: u64, counters: u64, y_dtype: i32, n: i32, sk: i32, m: i32, k: i32 };
const GroupArgsC = extern struct { l: [3]LinearArgsC, ends: [3]i32 };
const RotGroupC = extern struct { x: u64, suh: [3]u64, xh: [3]u64, x_dtype: i32, m: i32, k: i32 };

pub fn segWcMinRows(sms: usize, total_nb: usize) usize {
    return if (sms > total_nb) 17 else 4;
}

pub const segment_rows = 64;
pub const Segments = struct {
    rot: Function,
    linear: [2]Function,
    wc: [3]?Function = .{ null, null, null },

    const Rot = extern struct { x: u64, suh: u64, xh: u64, x_dtype: i32, m: i32, k: i32 };
    const RotTable = extern struct { rot: [4]Rot };
    const LinearTable = extern struct { lin: [4]LinearArgsC, halves: [4]i32 };
    const WcTable = extern struct { lin: [4]LinearArgsC, halves: [4]i32, ends: [4]i32, wk: i32 };

    pub fn resolve(mod: Module) !Segments {
        const wc1 = mod.function("tf_exl3_seg_wc_1") catch null;
        if (wc1) |f| try f.allowDynamicShared(8192);
        const wc2 = mod.function("tf_exl3_seg_wc_2") catch null;
        if (wc2) |f| try f.allowDynamicShared(16384);
        const wc4 = mod.function("tf_exl3_seg_wc_4") catch null;
        if (wc4) |f| try f.allowDynamicShared(32768);
        return .{
            .rot = try mod.function("tf_exl3_seg_rot_in"),
            .linear = .{ try mod.function("tf_exl3_seg_linear_4"), try mod.function("tf_exl3_seg_linear_8") },
            .wc = .{ wc1, wc2, wc4 },
        };
    }

    pub fn run(seg: Segments, s: Stream, ws: [4]Weight, xs: [4]u64, ys: [4]u64, rows: usize, sc: GroupScratch, pdl: bool, sms: usize) !void {
        var rot: RotTable = undefined;
        var linears: LinearTable = undefined;
        var ends: [4]i32 = undefined;
        var total_nb: usize = 0;
        var xh = sc.xh;
        var z = sc.z;
        var counters = sc.counters;
        var blocks: usize = 0;
        for (ws, xs, ys, 0..) |w, x, y, i| {
            const p = planOf(w);
            rot.rot[i] = .{ .x = x, .suh = w.suh, .xh = xh, .x_dtype = @backingInt(DType.bf16), .m = @intCast(rows), .k = @intCast(w.k) };
            linears.lin[i] = .{
                .xh = xh,
                .t = w.trellis,
                .stride_k = @intCast(w.stride_k),
                .stride_nb = @intCast(w.stride_nb),
                .svh = w.svh,
                .bias = w.bias,
                .y = y,
                .z = if (p.sk > 1) z else 0,
                .counters = counters,
                .y_dtype = @backingInt(DType.bf16),
                .n = @intCast(w.n),
                .sk = @intCast(p.sk),
                .m = @intCast(rows),
                .k = @intCast(w.k),
            };
            linears.halves[i] = @intCast(w.halves);
            total_nb += w.n / 128;
            ends[i] = @intCast(total_nb);
            xh += rows * w.k * 2;
            z += Linear.zBytes(w, rows);
            counters += Linear.counterBytes(w);
            blocks = @max(blocks, w.n / 128 * p.sk);
        }
        var ra: launch_.Args = .{};
        ra.add(rot);
        try launch_.launch(seg.rot, .{
            .grid = .{ .x = @intCast((ws[0].k / 128 + 3) / 4), .y = @intCast(rows), .z = ws.len },
            .block = .{ .x = 128 },
            .pdl = pdl,
        }, s, &ra);
        const wk = planOf(ws[0]).wk;
        if (rows >= segWcMinRows(sms, total_nb) and wk == 4) {
            const wi: usize = if (rows <= 16) 0 else if (rows <= 32) 1 else 2;
            const sh: u32 = if (rows <= 16) 8192 else if (rows <= 32) 16384 else 32768;
            if (seg.wc[wi]) |f| {
                var wca: launch_.Args = .{};
                wca.add(WcTable{ .lin = linears.lin, .halves = linears.halves, .ends = ends, .wk = @intCast(wk) });
                return launch_.launch(f, .{
                    .grid = .{ .x = @intCast(total_nb) },
                    .block = .{ .x = 256 },
                    .shared = sh,
                    .pdl = pdl,
                }, s, &wca);
            }
        }
        var ga: launch_.Args = .{};
        ga.add(linears);
        try launch_.launch(seg.linear[@intFromBool(wk == 8)], .{
            .grid = .{ .x = @intCast(blocks), .z = ws.len },
            .block = .{ .x = wk * 32 },
            .shared = Linear.sharedBytes(ws[0], rows),
            .pdl = pdl,
        }, s, &ga);
    }
};

pub fn segmentable(ws: [4]Weight) bool {
    const wk = planOf(ws[0]).wk;
    if (wk != 4 and wk != 8) return false;
    for (ws) |w| {
        const p = planOf(w);
        if (w.codebook != .mul1 or (w.halves != 8 and w.halves != 10 and w.halves != 12) or
            w.k != ws[0].k or w.k == 0 or w.n == 0 or w.k % 128 != 0 or w.n % 128 != 0 or
            p.wk != wk or p.sk == 0 or (w.k / 16) % (p.sk * wk) != 0) return false;
    }
    return true;
}

pub const GroupScratch = struct { z: u64, counters: u64, xh: u64 };
