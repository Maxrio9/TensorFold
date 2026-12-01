//! The target head on lossless 12-bit BF16 weights (TF_INKLING2_HEAD_BF16X, default on): pico's `bf16x` format
//! (Andy Shu, MIT; LICENSES/pico-MIT.txt), layout in kernels/cuda/inkling2/bf16x.cuh. Adapted from MiaAI-Lab
//! patch 0042 (Apache-2.0) onto the EXL3 target head, packed in-place over `w.unembed` for zero extra VRAM.
const std = @import("std");
const cuda = @import("cuda");

pub const Bf16x = struct {
    ptr: u64 = 0,
    n: u32, // rows that hold real tokens
    k: u32,
    n8: u32, // row tiles: ceil(n / 8)
    tiles: u64, // n8 * k / 32
    raw: u32, // raw tiles
    bytes: usize,
};

pub const nt: u32 = 2;
pub const tc: u32 = 4;
pub const Fns = [4]cuda.Function;

/// TF_INKLING2_HEAD_BF16X=0 restores the BF16 rowdot/mm head.
pub fn on() bool {
    return @import("sys").environment.read(bool, "TF_INKLING2_HEAD_BF16X", true) catch true;
}

pub fn rawOff(tiles: u64) u64 {
    return (tiles * 388 + 255) & ~@as(u64, 255);
}

/// k of lane l's value j in a tile at input 0 (qmmf's m16n8k16 B fragments: two k16 steps, b0 then b1 each).
fn kOf(l: usize, j: usize) usize {
    return 16 * (j / 4) + 2 * (l % 4) + (j & 1) + 8 * ((j >> 1) & 1);
}

fn expOf(b: u16) u8 {
    return @truncate(b >> 7);
}

/// bf16 [n][k] row-major (k % (32 * tc) == 0) coded as bf16x; caller frees `bytes`.
pub fn pack(gpa: std.mem.Allocator, src: []const u16, n: usize, k: usize) !struct { bytes: []u8, info: Bf16x } {
    if (k % (32 * tc) != 0 or src.len < n * k) return error.Bf16xShape;
    const n8 = (n + 7) / 8;
    const kt = k / 32;
    const tiles = n8 * kt;
    const lo = try gpa.alloc(u8, tiles);
    defer gpa.free(lo);
    const is_raw = try gpa.alloc(bool, tiles);
    defer gpa.free(is_raw);
    var raw: usize = 0;
    for (0..n8) |r8| for (0..kt) |p| {
        var mn: u8 = 255;
        var mx: u8 = 0;
        for (0..8) |r| {
            const row = r8 * 8 + r;
            for (0..32) |c| {
                const e: u8 = if (row < n) expOf(src[row * k + p * 32 + c]) else 0;
                mn = @min(mn, e);
                mx = @max(mx, e);
            }
        }
        const i = r8 * kt + p;
        lo[i] = mn;
        is_raw[i] = mx - mn > 15;
        raw += @intFromBool(is_raw[i]);
    };
    const total = rawOff(tiles) + raw * 512;
    const out = try gpa.alloc(u8, total);
    errdefer gpa.free(out);
    @memset(out, 0);
    const sm = out[0 .. tiles * 256];
    const ex = out[tiles * 256 .. tiles * 384];
    const hd = out[tiles * 384 .. tiles * 388];
    const rw = out[rawOff(tiles)..];
    var r_next: u32 = 0;
    for (0..n8) |r8| for (0..kt) |p| {
        const i = r8 * kt + p;
        const b = lo[i];
        const raw_t = is_raw[i];
        const h: u32 = if (raw_t) 0x80000000 | r_next else (@as(u32, b) << 23) | (@as(u32, b) << 7);
        std.mem.writeInt(u32, hd[i * 4 ..][0..4], h, .little);
        for (0..32) |l| {
            const row = r8 * 8 + l / 4;
            var word: u32 = 0;
            for (0..8) |j| {
                const v: u16 = if (row < n) src[row * k + p * 32 + kOf(l, j)] else 0;
                if (raw_t) {
                    std.mem.writeInt(u16, rw[@as(usize, r_next) * 512 + 16 * l + 2 * j ..][0..2], v, .little);
                } else {
                    sm[i * 256 + 8 * l + j] = @truncate(((v >> 8) & 0x80) | (v & 0x7F));
                    const q: u5 = @intCast(if (j & 1 != 0) 4 + j / 2 else j / 2);
                    word |= @as(u32, expOf(v) - b) << (4 * q);
                }
            }
            if (!raw_t) std.mem.writeInt(u32, ex[i * 128 + 4 * l ..][0..4], word, .little);
        }
        if (raw_t) r_next += 1;
    };
    std.debug.assert(r_next == raw);
    return .{ .bytes = out, .info = .{ .n = @intCast(n), .k = @intCast(k), .n8 = @intCast(n8), .tiles = tiles, .raw = @intCast(raw), .bytes = total } };
}

fn laneValueAt(bytes: []const u8, x: Bf16x, tile_idx: usize, l: usize, j: usize) u16 {
    const h = std.mem.readInt(u32, bytes[x.tiles * 384 + tile_idx * 4 ..][0..4], .little);
    if (h & 0x80000000 != 0) {
        return std.mem.readInt(u16, bytes[rawOff(x.tiles) + (h & 0x7FFFFFFF) * 512 + 16 * l + 2 * j ..][0..2], .little);
    }
    const b: u16 = @truncate(h >> 7);
    const smb: u16 = bytes[tile_idx * 256 + 8 * l + j];
    const word = std.mem.readInt(u32, bytes[x.tiles * 256 + tile_idx * 128 + 4 * l ..][0..4], .little);
    const qn: u5 = @intCast(if (j & 1 != 0) 4 + j / 2 else j / 2);
    const off: u16 = @truncate((word >> (4 * qn)) & 15);
    return ((smb & 0x80) << 8) | (((b & 0xFF) + off) << 7) | (smb & 0x7F);
}

/// Value (row, col) back from the coded bytes (host reference for the device reader).
pub fn at(bytes: []const u8, x: Bf16x, row: usize, col: usize) u16 {
    const kt = x.k / 32;
    const i = (row / 8) * kt + col / 32;
    const c = col % 32;
    const s = c / 16;
    const q = c % 16;
    const t = (q % 8) / 2;
    const j = 4 * s + (q & 1) + 2 * (q / 8);
    const l = (row % 8) * 4 + t;
    return laneValueAt(bytes, x, i, l, j);
}

/// Dynamic shared bytes of a launch: two stages of 16 * mt rows x 32 * tc inputs.
pub fn sharedBytes(mt: u32) u32 {
    return 2 * mt * 16 * tc * 64;
}

pub const Mode = enum(i32) { f32 = 0, capped = 1, f32_and_bf16 = 2 };

pub fn load(mod: cuda.Module) !Fns {
    const names = [4][:0]const u8{
        "tf_ink2_headx_1_2_4",
        "tf_ink2_headx_2_2_4",
        "tf_ink2_headx_3_2_4",
        "tf_ink2_headx_4_2_4",
    };
    var f: Fns = undefined;
    for (names, 1..) |name, mt| {
        const fun = try mod.function(name);
        try fun.allowDynamicShared(sharedBytes(@intCast(mt)));
        f[mt - 1] = fun;
    }
    return f;
}

/// rows [0, m) of x (bf16, ldx apart), m <= 64, through the coded head into fp32 logits [m][n].
pub fn head(fns: *const Fns, s: cuda.Stream, w: Bf16x, x: u64, ldx: usize, m: usize, out: u64, cap: f32, mode: Mode, out16: u64) !void {
    if (m == 0 or m > 64) return error.Bf16xRows;
    const mt: u32 = @intCast((m + 15) / 16);
    var a: cuda.Args = .{};
    a.add(x);
    a.add(@as(i32, @intCast(ldx)));
    a.add(@as(i32, @intCast(m)));
    a.add(w.ptr);
    a.add(@as(i64, @intCast(w.tiles)));
    a.add(@as(i32, @intCast(w.k / 32)));
    a.add(@as(i32, @intCast(w.n8)));
    a.add(@as(i32, @intCast(w.n)));
    a.add(out);
    a.add(cap);
    a.add(@backingInt(mode));
    a.add(out16);
    const per_block: u32 = 8 * nt;
    try cuda.launch.launch(fns[mt - 1], .{
        .grid = .{ .x = (w.n8 + per_block - 1) / per_block },
        .block = .{ .x = 256 },
        .shared = sharedBytes(mt),
    }, s, &a);
}

/// Run the coded head over arbitrary row count in <= 64-row chunks (e.g. LoopCD 2 * heads).
pub fn headChunked(fns: *const Fns, s: cuda.Stream, w: Bf16x, x: u64, ldx: usize, m: usize, out: u64, cap: f32, mode: Mode, out16: u64) !void {
    var done: usize = 0;
    while (done < m) {
        const chunk = @min(m - done, 64);
        const out16_at = if (out16 != 0) out16 + done * w.n * 2 else 0;
        try head(fns, s, w, x + done * ldx * 2, ldx, chunk, out + done * w.n * 4, cap, mode, out16_at);
        done += chunk;
    }
}

test "bf16x codes every value back bit for bit, raw tiles and padding rows included" {
    const gpa = std.testing.allocator;
    const n = 21;
    const k = 128;
    const src = try gpa.alloc(u16, n * k);
    defer gpa.free(src);
    var rng = std.Random.DefaultPrng.init(7);
    const r = rng.random();
    for (src, 0..) |*v, i| {
        const e: u16 = 110 + r.uintLessThan(u16, 14);
        v.* = (r.int(u16) & 0x807F) | (e << 7);
        if (i == 5 * k + 40) v.* = 0x8001 | (20 << 7);
    }
    const p = try pack(gpa, src, n, k);
    defer gpa.free(p.bytes);
    try std.testing.expect(p.info.raw >= 2);
    for (0..n) |row| for (0..k) |col| try std.testing.expectEqual(src[row * k + col], at(p.bytes, p.info, row, col));
    try std.testing.expectEqual(@as(u64, 3 * 4), p.info.tiles);
}

test "bf16x lane16 bijection matches at() for every row, tile, and warp lane" {
    const gpa = std.testing.allocator;
    const n = 21;
    const k = 128;
    const src = try gpa.alloc(u16, n * k);
    defer gpa.free(src);
    var rng = std.Random.DefaultPrng.init(11);
    const r = rng.random();
    for (src, 0..) |*v, i| {
        const e: u16 = 110 + r.uintLessThan(u16, 14);
        v.* = (r.int(u16) & 0x807F) | (e << 7);
        if (i == 5 * k + 40) v.* = 0x8001 | (20 << 7);
    }
    const p = try pack(gpa, src, n, k);
    defer gpa.free(p.bytes);
    const kt = k / 32;
    for (0..n) |v| {
        for (0..kt) |pt| {
            for (0..32) |lane| {
                const t = (lane & 7) >> 1;
                const j = ((lane >> 4) << 2) | ((lane & 8) >> 2) | (lane & 1);
                const l = ((v & 7) << 2) | t;
                const got = laneValueAt(p.bytes, p.info, (v >> 3) * kt + pt, l, j);
                try std.testing.expectEqual(src[v * k + pt * 32 + lane], got);
            }
        }
    }
}
