//! Block verification (Sun et al., "Block Verification Accelerates Speculative Decoding", ICLR 2025, Algorithm 2) for
//! DFlash2's sampled drafts, on the host over sparse laws: each verify row's target law P_i (exported by sample.cu's
//! tf_law_rows_at / tf_law_full_rows_at) and each draft row's selector law Q_i (the 16 candidates' softmax at the
//! request's temperature, exported by dflash2.cuh's tf_ink2_df_select).
//!
//! Adapted from MiaAI-Lab patches 0033 and 0041 (Apache-2.0) onto tf-decode-hill's EXL3 runtime with zero extra GPU
//! allocations.
//!
//! With drafts X_1..X_g, target rows P_0..P_g and draft rows Q_0..Q_{g-1} (row i: the law after i drafts):
//!
//!     p_0 = 1,  p_i = min(p_{i-1} P_{i-1}(X_i) / Q_{i-1}(X_i), 1)          (0 if Q_{i-1}(X_i) = 0)
//!     r_i = sum_x max(p_i P_i(x) - Q_i(x), 0),  h_i = r_i / (r_i + 1 - p_i) (i < g),  h_g = p_g
//!     tau = the largest i with coin_i < h_i (0 if none); emit X_1..X_tau and Y
//!     Y ~ P_g if tau = g, else Y ~ max(p_tau P_tau - Q_tau, 0) normalized
//!
//! The round's tokens follow the target's law exactly. Requirements the callers keep: drafts are drawn from Q with noise
//! independent of every coin and pick here and of the history (draftSeed), and any truncation stays a stopping rule.
const std = @import("std");

/// The drafter's candidates a row (DFlash2's top_k).
pub const top = 16;
/// The most kept target tokens a sparse row's exported law holds (sample.cu's LAW_K).
pub const law_k = 64;
/// u32 words a row of tf_law_rows_at / tf_law_full_rows_at output takes.
pub const law_words = 2 + 2 * law_k;
/// The most drafts a round verifies (DFlash2's block minus the pending row).
pub const max_drafts = 7;

/// TF_INKLING2_DFLASH2_BV=0 restores keyed-race verification for sampled DFlash2 drafts.
pub fn on() bool {
    return @import("sys").environment.read(bool, "TF_INKLING2_DFLASH2_BV", true) catch true;
}

/// TF_INKLING2_DFLASH2_BV_STATS=1 logs BV expected vs actual kept drafts on BV-eligible windows.
pub fn stats() bool {
    return @import("sys").environment.read(bool, "TF_INKLING2_DFLASH2_BV_STATS", false) catch false;
}

/// A rule sparse block verification serves (`r`: cuda.sample.Rule or anything with inv_t and top_k).
pub fn eligible(r: anytype) bool {
    return r.inv_t > 0 and std.math.isFinite(r.inv_t) and r.top_k >= 1 and r.top_k <= law_k;
}

/// TF_INKLING2_DFLASH2_BV_FULL=0 leaves full-vocabulary rules (top_k off, top_p 1) on the keyed race.
pub fn fullOn() bool {
    return @import("sys").environment.read(bool, "TF_INKLING2_DFLASH2_BV_FULL", true) catch true;
}

/// sample.cu's NEVER: tokens this far (in logits / T) below the row max never win the keyed race.
pub const never: f32 = 24.0;

/// A rule sample.cu races over the whole vocabulary (top_k off, no top_p cut, no min_p past the race's own floor).
pub fn fullEligible(r: anytype) bool {
    return r.inv_t > 0 and std.math.isFinite(r.inv_t) and r.top_k == 0 and !(r.top_p > 0 and r.top_p < 1) and r.min_log <= -never;
}

/// Whether a sampled hold draws its drafts for block verification (own draftSeed noise).
pub fn holds(r: anytype) bool {
    return on() and (eligible(r) or (fullOn() and fullEligible(r)));
}

pub const full_flag: u32 = 0x8000_0000;
pub const full_words = 4 + 2 * top;
pub const none: u32 = 0xFFFF_FFFF;

const salt_draft: u64 = 0x6276_6472_6166_7431; // the drafter's race under BV
const salt_coin: u64 = 0x6276_636f_696e_7331; // the verify's coins
const salt_pick: u64 = 0x6276_7069_636b_7331; // the verify's bonus, residual and continuation draws
const salt_fall: u64 = 0x6276_6661_6c6c_7331; // the GPU's outside draws (full-vocabulary rows)

/// The outside draw's seed for row `row` of a round (GPU Gumbel-max noise): never a target draw key.
pub fn fallbackSeed(seed: u64, nonce: u64, row: usize) u64 {
    return mix(mix(mix(seed ^ salt_fall) ^ (nonce *% 0xD6E8FEB86659FD93)) ^ (@as(u64, row) +% 1) *% 0x9E3779B97F4A7C15);
}

/// A sparse law: distinct ids, nonnegative probabilities summing to 1 (tokens absent have probability 0).
pub const Law = struct {
    ids: []const u32,
    probs: []const f64,

    pub fn at(l: Law, id: u32) f64 {
        for (l.ids, l.probs) |i, p| if (i == id) return p;
        return 0;
    }
};

/// The compressed law of one full-vocab row: candidates at exp(v - m), and one outside token at z_out.
pub fn compress(cand: []const u32, vals: []const f64, m: f64, z_out: f64, outside: u32, ids: []u32, probs: []f64) ?Law {
    var n: usize = 0;
    var z: f64 = 0;
    for (cand, vals) |id, v| {
        if (id == none or !std.math.isFinite(v)) continue;
        if (std.mem.indexOfScalar(u32, ids[0..n], id) != null) continue;
        ids[n] = id;
        probs[n] = @exp(v - m);
        z += probs[n];
        n += 1;
    }
    if (outside != none and z_out > 0 and std.math.isFinite(z_out) and std.mem.indexOfScalar(u32, ids[0..n], outside) == null) {
        ids[n] = outside;
        probs[n] = z_out;
        z += z_out;
        n += 1;
    }
    if (!(z > 0) or !std.math.isFinite(z)) return null;
    for (probs[0..n]) |*x| x.* /= z;
    return .{ .ids = ids[0..n], .probs = probs[0..n] };
}

/// A tf_law_full_rows_at row as its compressed law (null: not a full row, or nothing usable).
pub fn fullLaw(words: []const u32, ids: *[top + 1]u32, probs: *[top + 1]f64) ?Law {
    if (words.len < full_words or words[0] != full_flag | top) return null;
    const m: f64 = @as(f32, @bitCast(words[1]));
    if (!std.math.isFinite(m)) return null;
    var vals: [top]f64 = undefined;
    for (&vals, words[2 + top ..][0..top]) |*v, w| v.* = @as(f32, @bitCast(w));
    const z_out: f64 = @as(f32, @bitCast(words[2 + 2 * top]));
    return compress(words[2..][0..top], &vals, m, z_out, words[3 + 2 * top], ids, probs);
}

/// A law from scaled logits (softmax in f64): matches the Gumbel race over them.
pub fn softmax(values: []const f32, out: []f64) void {
    var m: f64 = -std.math.inf(f64);
    for (values) |v| m = @max(m, @as(f64, v));
    var z: f64 = 0;
    for (values, out) |v, *o| {
        o.* = if (std.math.isFinite(@as(f64, v))) @exp(@as(f64, v) - m) else 0;
        z += o.*;
    }
    if (z > 0) {
        for (out) |*o| o.* /= z;
    }
}

/// Selector softmax over BF16-rounded candidate scores exported by dflash2.cuh at inverse temperature `inv_t`.
pub fn draftSoftmax(raw_scores: []const u32, inv_t: f32, out: []f64) void {
    var scaled: [top]f32 = undefined;
    for (raw_scores, scaled[0..raw_scores.len]) |bits, *dst| {
        const s: f32 = @bitCast(bits);
        dst.* = if (std.math.isFinite(s)) s * inv_t else -std.math.inf(f32);
    }
    softmax(scaled[0..raw_scores.len], out);
}

pub fn mix(v: u64) u64 {
    var x = v;
    x ^= x >> 30;
    x *%= 0xBF58476D1CE4E5B9;
    x ^= x >> 27;
    x *%= 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

/// Uniform [0, 1) from the top 53 bits of splitmix64 over (seed, a, b).
pub fn uniform(seed: u64, a: u64, b: u64) f64 {
    const x = mix(mix(mix(seed +% 0x9E3779B97F4A7C15) ^ (a *% 0xD1B54A32D192ED03)) ^ b);
    return @as(f64, @floatFromInt(x >> 11)) * 0x1p-53;
}

/// The drafter's race seed for one hold: never the target's draw keys, and a fresh nonce each hold.
pub fn draftSeed(seed: u64, nonce: u64) u64 {
    return mix(mix(seed ^ salt_draft) ^ (nonce *% 0xD6E8FEB86659FD93));
}

/// The verify's noise for one round of one stream: coins and draws keyed by (seed, nonce).
pub const Keyed = struct {
    seed: u64,
    nonce: u64,

    pub fn coin(k: *Keyed, i: usize, h: f64) bool {
        return uniform(k.seed ^ salt_coin, k.nonce, i) < h;
    }

    /// An index drawn with weights `w` (nonnegative, some positive).
    pub fn pick(k: *Keyed, slot: usize, w: []const f64) usize {
        var total: f64 = 0;
        for (w) |x| total += x;
        const u = uniform(k.seed ^ salt_pick, k.nonce, slot) * total;
        var cum: f64 = 0;
        var last: usize = 0;
        for (w, 0..) |x, j| {
            if (!(x > 0)) continue;
            cum += x;
            last = j;
            if (cum > u) return j;
        }
        return last;
    }
};

fn weights(p: []const Law, q: []const Law, drafts: []const u32, pr: []f64, h: []f64) void {
    const g = drafts.len;
    pr[0] = 1;
    for (1..g + 1) |i| {
        const qx = q[i - 1].at(drafts[i - 1]);
        const px = p[i - 1].at(drafts[i - 1]);
        pr[i] = if (qx > 0) @min(pr[i - 1] * px / qx, 1) else 0;
    }
    h[0] = 0;
    for (1..g + 1) |i| {
        if (i == g) {
            h[i] = pr[g];
            continue;
        }
        const r = residualMass(p[i], q[i], pr[i]);
        const den = r + 1 - pr[i];
        h[i] = if (den > 0) @min(r / den, 1) else 0;
    }
}

/// Expected accepted drafts: block verification's sum_i p_i vs token-by-token rejection.
pub fn expected(p: []const Law, q: []const Law, drafts: []const u32) struct { block: f64, chain: f64 } {
    var pr: [max_drafts + 1]f64 = undefined;
    var h: [max_drafts + 1]f64 = undefined;
    weights(p, q, drafts, &pr, &h);
    var block: f64 = 0;
    var chain: f64 = 0;
    var run: f64 = 1;
    for (1..drafts.len + 1) |i| {
        block += pr[i];
        const qx = q[i - 1].at(drafts[i - 1]);
        run *= if (qx > 0) @min(1, p[i - 1].at(drafts[i - 1]) / qx) else 0;
        chain += run;
    }
    return .{ .block = block, .chain = chain };
}

pub fn rowMatch(p: Law, q: Law) struct { keyed: f64, best: f64 } {
    var keyed: f64 = 0;
    var best: f64 = 0;
    for (p.ids, p.probs) |x, px| {
        const qx = q.at(x);
        best += @min(px, qx);
        if (!(px > 0) or !(qx > 0)) continue;
        var den: f64 = 0;
        for (p.ids, p.probs) |y, py| den += @max(py / px, q.at(y) / qx);
        for (q.ids, q.probs) |y, qy| if (p.at(y) == 0) {
            den += qy / qx;
        };
        keyed += 1 / den;
    }
    return .{ .keyed = keyed, .best = best };
}

fn residualMass(p: Law, q: Law, w: f64) f64 {
    var r: f64 = 0;
    for (p.ids, p.probs) |id, x| r += @max(w * x - q.at(id), 0);
    return r;
}

/// Compute Block Verification's picks for one chain window into `picks`. Returns `tau`.
pub fn verify(comptime R: type, r: *R, p: []const Law, q: []const Law, drafts: []const u32, picks: []u32, scratch: []f64) usize {
    const g = drafts.len;
    std.debug.assert(g <= max_drafts and p.len == g + 1 and q.len >= g and picks.len >= g + 1);
    var pr: [max_drafts + 1]f64 = undefined;
    var h: [max_drafts + 1]f64 = undefined;
    weights(p, q, drafts, &pr, &h);
    var tau: usize = 0;
    var i = g;
    while (i >= 1) : (i -= 1) {
        if (h[i] > 0 and r.coin(i, h[i])) {
            tau = i;
            break;
        }
    }
    for (0..tau) |j| picks[j] = drafts[j];
    const row = p[tau];
    const w = scratch[0..row.ids.len];
    var total: f64 = 0;
    for (w, row.ids, row.probs) |*x, id, pp| {
        x.* = if (tau == g) pp else @max(pr[tau] * pp - q[tau].at(id), 0);
        total += x.*;
    }
    if (!(total > 0)) @memcpy(w, row.probs);
    picks[tau] = row.ids[r.pick(tau, w)];
    var j = tau;
    while (j < g and picks[j] == drafts[j]) {
        j += 1;
        picks[j] = p[j].ids[r.pick(j, p[j].probs)];
    }
    return tau;
}

pub fn committed(drafts: []const u32, picks: []const u32, out: []u32) usize {
    var k: usize = 0;
    while (k < drafts.len and picks[k] == drafts[k]) : (k += 1) out[k] = drafts[k];
    out[k] = picks[k];
    return k + 1;
}

// ---------------------------------------------------------------------------------------------------------------
// Exact enumeration & Monte Carlo tests (MiaAI-Lab patches 0033 and 0041)

const testing = std.testing;
const tv = 4;
const max_ctx = 12;

fn toyLaw(ctx: []const u32, salt: u64, zeros: bool, ids: *[tv]u32, probs: *[tv]f64) usize {
    var hsh: u64 = salt;
    for (ctx) |t| hsh = mix(hsh ^ (t +% 0x51));
    var n: usize = 0;
    var z: f64 = 0;
    for (0..tv) |t| {
        const b = mix(hsh ^ (t *% 0x9E37));
        if (zeros and b % 5 == 0) continue;
        const x = 0.05 + @as(f64, @floatFromInt(b >> 40)) / @as(f64, 1 << 24);
        ids[n] = @intCast(t);
        probs[n] = x * x;
        z += x * x;
        n += 1;
    }
    if (n == 0) {
        ids[0] = @intCast(hsh % tv);
        probs[0] = 1;
        return 1;
    }
    for (probs[0..n]) |*x| x.* /= z;
    return n;
}

const Toy = struct {
    target_salt: u64,
    draft_salt: u64,
    target_zeros: bool,
    draft_zeros: bool,
    point: bool = false,
    near: bool = false,

    fn target(t: Toy, ctx: []const u32, ids: *[tv]u32, probs: *[tv]f64) usize {
        return toyLaw(ctx, t.target_salt, t.target_zeros, ids, probs);
    }

    fn draft(t: Toy, ctx: []const u32, ids: *[tv]u32, probs: *[tv]f64) usize {
        if (t.point and mix(t.draft_salt ^ ctx.len ^ (if (ctx.len > 0) ctx[ctx.len - 1] else 7)) % 3 == 0) {
            ids[0] = @intCast(mix(t.draft_salt ^ ctx.len) % tv);
            probs[0] = 1;
            return 1;
        }
        if (t.near) {
            const n = t.target(ctx, ids, probs);
            var z: f64 = 0;
            for (probs[0..n], 0..) |*x, k| {
                x.* = x.* * (1 + 0.3 * @as(f64, @floatFromInt(k % 2)));
                z += x.*;
            }
            for (probs[0..n]) |*x| x.* /= z;
            return n;
        }
        return toyLaw(ctx, t.draft_salt, t.draft_zeros, ids, probs);
    }

    fn targetProb(t: Toy, ctx: []const u32, tok: u32) f64 {
        var ids: [tv]u32 = undefined;
        var probs: [tv]f64 = undefined;
        const n = t.target(ctx, &ids, &probs);
        return (Law{ .ids = ids[0..n], .probs = probs[0..n] }).at(tok);
    }

    fn draftMax(t: Toy, ctx: []const u32) f64 {
        var ids: [tv]u32 = undefined;
        var probs: [tv]f64 = undefined;
        const n = t.draft(ctx, &ids, &probs);
        return std.mem.max(f64, probs[0..n]);
    }
};

const Cap = union(enum) { full, fixed: usize, max_q: f64, own_q: f64 };

fn capOf(cap: Cap, toy: Toy, ctx: []const u32, drafts: []const u32) usize {
    switch (cap) {
        .full => return drafts.len,
        .fixed => |n| return @min(n, drafts.len),
        .max_q => |t| {
            var buf: [max_ctx]u32 = undefined;
            @memcpy(buf[0..ctx.len], ctx);
            for (drafts, 0..) |d, k| {
                if (toy.draftMax(buf[0 .. ctx.len + k]) < t) return k;
                buf[ctx.len + k] = d;
            }
            return drafts.len;
        },
        .own_q => |t| {
            var buf: [max_ctx]u32 = undefined;
            @memcpy(buf[0..ctx.len], ctx);
            for (drafts, 0..) |d, k| {
                var ids: [tv]u32 = undefined;
                var probs: [tv]f64 = undefined;
                const n = toy.draft(buf[0 .. ctx.len + k], &ids, &probs);
                if ((Law{ .ids = ids[0..n], .probs = probs[0..n] }).at(d) < t) return k;
                buf[ctx.len + k] = d;
            }
            return drafts.len;
        },
    }
}

const Enumerator = struct {
    choice: [32]usize = @splat(0),
    arity: [32]usize = @splat(0),
    n: usize = 0,
    weight: f64 = 1,

    fn start(e: *Enumerator) void {
        e.n = 0;
        e.weight = 1;
    }

    fn decide(e: *Enumerator, ws: []const f64) usize {
        var total: f64 = 0;
        var arity: usize = 0;
        for (ws) |w| if (w > 0) {
            total += w;
            arity += 1;
        };
        std.debug.assert(arity > 0);
        const c = e.choice[e.n];
        e.arity[e.n] = arity;
        e.n += 1;
        var seen: usize = 0;
        for (ws, 0..) |w, j| if (w > 0) {
            if (seen == c) {
                e.weight *= w / total;
                return j;
            }
            seen += 1;
        };
        unreachable;
    }

    pub fn coin(e: *Enumerator, _: usize, h: f64) bool {
        const ws = [2]f64{ @min(h, 1), @max(1 - h, 0) };
        return e.decide(&ws) == 0;
    }

    pub fn pick(e: *Enumerator, _: usize, w: []const f64) usize {
        return e.decide(w);
    }

    fn next(e: *Enumerator) bool {
        var k = e.n;
        while (k > 0) {
            k -= 1;
            if (e.choice[k] + 1 < e.arity[k]) {
                e.choice[k] += 1;
                for (e.choice[k + 1 ..]) |*c| c.* = 0;
                return true;
            }
        }
        return false;
    }
};

const Rows = struct {
    pid: [max_drafts + 1][tv]u32 = undefined,
    pp: [max_drafts + 1][tv]f64 = undefined,
    qid: [max_drafts + 1][tv]u32 = undefined,
    qp: [max_drafts + 1][tv]f64 = undefined,
    p: [max_drafts + 1]Law = undefined,
    q: [max_drafts + 1]Law = undefined,

    fn fill(rows: *Rows, toy: Toy, ctx: []const u32, drafts: []const u32, g: usize) void {
        var buf: [max_ctx]u32 = undefined;
        @memcpy(buf[0..ctx.len], ctx);
        for (0..g + 1) |i| {
            if (i > 0) buf[ctx.len + i - 1] = drafts[i - 1];
            const c = buf[0 .. ctx.len + i];
            const n = toy.target(c, &rows.pid[i], &rows.pp[i]);
            rows.p[i] = .{ .ids = rows.pid[i][0..n], .probs = rows.pp[i][0..n] };
            const m = toy.draft(c, &rows.qid[i], &rows.qp[i]);
            rows.q[i] = .{ .ids = rows.qid[i][0..m], .probs = rows.qp[i][0..m] };
        }
    }
};

fn seqIndex(s: []const u32) usize {
    var k: usize = 0;
    for (s) |t| k = k * tv + t;
    return k;
}

fn roundLaw(toy: Toy, ctx: []const u32, gamma: usize, cap: Cap, out: []f64) void {
    @memset(out, 0);
    const len = gamma + 1;
    var drafts: [max_drafts]u32 = undefined;
    var total_seqs: usize = 1;
    for (0..gamma) |_| total_seqs *= tv;
    for (0..total_seqs) |code| {
        var c = code;
        var i: usize = gamma;
        while (i > 0) {
            i -= 1;
            drafts[i] = @intCast(c % tv);
            c /= tv;
        }
        var wq: f64 = 1;
        var buf: [max_ctx]u32 = undefined;
        @memcpy(buf[0..ctx.len], ctx);
        for (0..gamma) |k| {
            var ids: [tv]u32 = undefined;
            var probs: [tv]f64 = undefined;
            const n = toy.draft(buf[0 .. ctx.len + k], &ids, &probs);
            wq *= (Law{ .ids = ids[0..n], .probs = probs[0..n] }).at(drafts[k]);
            buf[ctx.len + k] = drafts[k];
        }
        if (wq == 0) continue;
        const g = capOf(cap, toy, ctx, drafts[0..gamma]);
        var rows: Rows = .{};
        rows.fill(toy, ctx, drafts[0..g], g);
        var e: Enumerator = .{};
        var scratch: [law_k]f64 = undefined;
        while (true) {
            e.start();
            var picks: [max_drafts + 1]u32 = undefined;
            _ = verify(Enumerator, &e, rows.p[0 .. g + 1], rows.q[0..g], drafts[0..g], &picks, &scratch);
            var emitted: [max_drafts + 1]u32 = undefined;
            const k = committed(drafts[0..g], &picks, &emitted);
            spread(toy, ctx, emitted[0..k], len, wq * e.weight, out);
            if (!e.next()) break;
        }
    }
}

fn spread(toy: Toy, ctx: []const u32, prefix: []const u32, len: usize, w: f64, out: []f64) void {
    var buf: [max_ctx]u32 = undefined;
    @memcpy(buf[0..ctx.len], ctx);
    @memcpy(buf[ctx.len..][0..prefix.len], prefix);
    spreadAt(toy, &buf, ctx.len, ctx.len + prefix.len, ctx.len + len, w, out);
}

fn spreadAt(toy: Toy, buf: *[max_ctx]u32, c0: usize, at: usize, end: usize, w: f64, out: []f64) void {
    if (w == 0) return;
    if (at == end) {
        out[seqIndex(buf[c0..end])] += w;
        return;
    }
    for (0..tv) |t| {
        buf[at] = @intCast(t);
        spreadAt(toy, buf, c0, at + 1, end, w * toy.targetProb(buf[0..at], @intCast(t)), out);
    }
}

fn targetLaw(toy: Toy, ctx: []const u32, len: usize, out: []f64) void {
    @memset(out, 0);
    spread(toy, ctx, &.{}, len, 1, out);
}

fn maxDiff(a: []const f64, b: []const f64) f64 {
    var d: f64 = 0;
    for (a, b) |x, y| d = @max(d, @abs(x - y));
    return d;
}

const toys = [_]Toy{
    .{ .target_salt = 1, .draft_salt = 2, .target_zeros = false, .draft_zeros = false },
    .{ .target_salt = 3, .draft_salt = 4, .target_zeros = true, .draft_zeros = false },
    .{ .target_salt = 5, .draft_salt = 6, .target_zeros = false, .draft_zeros = true },
    .{ .target_salt = 7, .draft_salt = 8, .target_zeros = true, .draft_zeros = true },
    .{ .target_salt = 9, .draft_salt = 10, .target_zeros = true, .draft_zeros = true, .point = true },
    .{ .target_salt = 11, .draft_salt = 12, .target_zeros = true, .draft_zeros = false, .near = true },
};

test "block verification: a round's joint law is the target's (exact enumeration, every draft length)" {
    var got: [1 << (2 * (max_drafts - 2))]f64 = undefined;
    var want: [got.len]f64 = undefined;
    const ctx = [_]u32{ 2, 0 };
    for (toys) |toy| {
        for (0..5) |gamma| {
            const n = std.math.pow(usize, tv, gamma + 1);
            roundLaw(toy, &ctx, gamma, .full, got[0..n]);
            targetLaw(toy, &ctx, gamma + 1, want[0..n]);
            try testing.expect(maxDiff(got[0..n], want[0..n]) < 1e-12);
        }
    }
}

test "block verification: capped and truncated drafts keep the target's law (stopping-rule caps)" {
    var got: [1 << 10]f64 = undefined;
    var want: [got.len]f64 = undefined;
    const ctx = [_]u32{ 1, 3, 3 };
    const caps = [_]Cap{ .{ .fixed = 0 }, .{ .fixed = 1 }, .{ .fixed = 2 }, .{ .fixed = 3 }, .{ .max_q = 0.3 }, .{ .max_q = 0.45 }, .{ .max_q = 0.6 } };
    for (toys) |toy| for (caps) |cap| {
        const gamma = 4;
        const n = std.math.pow(usize, tv, gamma + 1);
        roundLaw(toy, &ctx, gamma, cap, got[0..n]);
        targetLaw(toy, &ctx, gamma + 1, want[0..n]);
        try testing.expect(maxDiff(got[0..n], want[0..n]) < 1e-12);
    };
}

test "block verification: the check has power (a cap on the draft's own probability breaks the law)" {
    var got: [1 << 8]f64 = undefined;
    var want: [got.len]f64 = undefined;
    const ctx = [_]u32{0};
    var worst: f64 = 0;
    for (toys[0..4]) |toy| {
        const gamma = 3;
        const n = std.math.pow(usize, tv, gamma + 1);
        roundLaw(toy, &ctx, gamma, .{ .own_q = 0.3 }, got[0..n]);
        targetLaw(toy, &ctx, gamma + 1, want[0..n]);
        worst = @max(worst, maxDiff(got[0..n], want[0..n]));
    }
    try testing.expect(worst > 1e-3);
}

test "block verification: block acceptance is at least token-by-token rejection's" {
    const ctx = [_]u32{ 3, 1 };
    for (toys) |toy| {
        const gamma = 4;
        var drafts: [max_drafts]u32 = undefined;
        var bv: f64 = 0;
        var chain: f64 = 0;
        for (0..std.math.pow(usize, tv, gamma)) |code| {
            var c = code;
            var i: usize = gamma;
            while (i > 0) {
                i -= 1;
                drafts[i] = @intCast(c % tv);
                c /= tv;
            }
            var rows: Rows = .{};
            rows.fill(toy, &ctx, drafts[0..gamma], gamma);
            var wq: f64 = 1;
            for (0..gamma) |k| wq *= rows.q[k].at(drafts[k]);
            if (wq == 0) continue;
            var pr: [max_drafts + 1]f64 = undefined;
            var h: [max_drafts + 1]f64 = undefined;
            weights(rows.p[0 .. gamma + 1], rows.q[0..gamma], drafts[0..gamma], &pr, &h);
            var run: f64 = 1;
            for (1..gamma + 1) |k| {
                bv += wq * pr[k];
                const qx = rows.q[k - 1].at(drafts[k - 1]);
                run *= @min(1, rows.p[k - 1].at(drafts[k - 1]) / qx);
                chain += wq * run;
            }
        }
        try testing.expect(bv >= chain - 1e-12);
    }
}

test "block verification: sampled with the production noise, the joint law matches (Monte Carlo)" {
    const ctx = [_]u32{ 1, 2 };
    const gamma = 3;
    const len = gamma + 1;
    const n = std.math.pow(usize, tv, len);
    var want: [256]f64 = undefined;
    var count: [256]f64 = @splat(0);
    const runs: usize = 400_000;
    for ([_]Toy{ toys[1], toys[4], toys[5] }) |toy| {
        targetLaw(toy, &ctx, len, want[0..n]);
        @memset(count[0..n], 0);
        var drafts: [max_drafts]u32 = undefined;
        var scratch: [law_k]f64 = undefined;
        for (0..runs) |run| {
            var buf: [max_ctx]u32 = undefined;
            @memcpy(buf[0..ctx.len], &ctx);
            const dseed = draftSeed(77, run);
            for (0..gamma) |k| {
                var ids: [tv]u32 = undefined;
                var probs: [tv]f64 = undefined;
                const m = toy.draft(buf[0 .. ctx.len + k], &ids, &probs);
                var kd: Keyed = .{ .seed = dseed, .nonce = k };
                drafts[k] = ids[kd.pick(0, probs[0..m])];
                buf[ctx.len + k] = drafts[k];
            }
            var rows: Rows = .{};
            rows.fill(toy, &ctx, drafts[0..gamma], gamma);
            var r: Keyed = .{ .seed = 1234, .nonce = run };
            var picks: [max_drafts + 1]u32 = undefined;
            _ = verify(Keyed, &r, rows.p[0 .. gamma + 1], rows.q[0..gamma], drafts[0..gamma], &picks, &scratch);
            var emitted: [max_ctx]u32 = undefined;
            var k = committed(drafts[0..gamma], &picks, &emitted);
            while (k < len) : (k += 1) {
                @memcpy(buf[ctx.len..][0..k], emitted[0..k]);
                var ids: [tv]u32 = undefined;
                var probs: [tv]f64 = undefined;
                const m = toy.target(buf[0 .. ctx.len + k], &ids, &probs);
                var kc: Keyed = .{ .seed = 999, .nonce = run * 16 + k };
                emitted[k] = ids[kc.pick(0, probs[0..m])];
            }
            count[seqIndex(emitted[0..len])] += 1;
        }
        for (count[0..n], want[0..n]) |c, w| {
            const f = c / @as(f64, @floatFromInt(runs));
            const se = @sqrt(@max(w * (1 - w), 1e-12) / @as(f64, @floatFromInt(runs)));
            try testing.expect(@abs(f - w) <= 5 * se + 1e-9);
        }
    }
}

test "keyed noise: uniforms in [0, 1), distinct per nonce" {
    var k: Keyed = .{ .seed = 5, .nonce = 1 };
    const w = [_]f64{ 0, 0.25, 0, 0.75 };
    const j = k.pick(3, &w);
    try testing.expect(j == 1 or j == 3);
    try testing.expect(uniform(1, 2, 3) != uniform(1, 3, 3));
    try testing.expect(draftSeed(1, 0) != draftSeed(1, 1));
    for (0..1000) |i| {
        const u = uniform(9, i, 0);
        try testing.expect(u >= 0 and u < 1);
    }
}

const fv = 6;
const fc = 3;

const FullToy = struct {
    salt_p: u64,
    salt_q: u64,
    zeros: bool = false,
    covered: bool = false,
    bonus_cand: bool = false,
    near: bool = false,
    point: bool = false,

    fn hash(salt: u64, ctx: []const u32) u64 {
        var h: u64 = salt;
        for (ctx) |t| h = mix(h ^ (t +% 0x51));
        return h;
    }

    fn cands(t: FullToy, ctx: []const u32, ids: *[fc]u32, q: *[fc]f64) void {
        const h = hash(t.salt_q, ctx);
        var perm: [fv]u32 = undefined;
        for (&perm, 0..) |*x, k| x.* = @intCast(k);
        var k: usize = fv;
        while (k > 1) {
            k -= 1;
            const j = mix(h ^ k) % (k + 1);
            std.mem.swap(u32, &perm[k], &perm[j]);
        }
        @memcpy(ids, perm[0..fc]);
        if (t.point and h % 3 == 0) {
            q.* = .{ 0, 1, 0 };
            return;
        }
        var z: f64 = 0;
        var tp: [fv]f64 = undefined;
        if (t.near) t.target(ctx, &tp);
        for (q, 0..) |*x, j| {
            const b = mix(h ^ (j *% 0x77));
            x.* = if (t.near) tp[ids[j]] * (1 + 0.3 * @as(f64, @floatFromInt(j % 2))) + 0.01 else blk: {
                const u = 0.05 + @as(f64, @floatFromInt(b >> 40)) / @as(f64, 1 << 24);
                break :blk if (b % 4 == 0) 0 else u * u;
            };
            z += x.*;
        }
        if (!(z > 0)) {
            q.* = .{ 1, 0, 0 };
            return;
        }
        for (q) |*x| x.* /= z;
    }

    fn target(t: FullToy, ctx: []const u32, out: *[fv]f64) void {
        const h = hash(t.salt_p, ctx);
        var ids: [fc]u32 = undefined;
        var inside: [fv]bool = @splat(false);
        if (t.covered and h % 3 == 0) {
            var q: [fc]f64 = undefined;
            var u = t;
            u.near = false;
            u.cands(ctx, &ids, &q);
            for (ids) |i| inside[i] = true;
        }
        var z: f64 = 0;
        for (out, 0..) |*x, v| {
            const b = mix(h ^ (v *% 0x9E37));
            const u = 0.05 + @as(f64, @floatFromInt(b >> 40)) / @as(f64, 1 << 24);
            x.* = if ((t.zeros and b % 4 == 0) or (t.covered and h % 3 == 0 and !inside[v])) 0 else u * u;
            z += x.*;
        }
        if (!(z > 0)) {
            @memset(out, 0);
            out[h % fv] = 1;
            return;
        }
        for (out) |*x| x.* /= z;
    }

    fn prob(t: FullToy, ctx: []const u32, tok: u32) f64 {
        var p: [fv]f64 = undefined;
        t.target(ctx, &p);
        return p[tok];
    }
};

fn fullSeqIndex(s: []const u32) usize {
    var k: usize = 0;
    for (s) |t| k = k * fv + t;
    return k;
}

fn fullSpreadAt(toy: FullToy, buf: *[max_ctx]u32, c0: usize, at: usize, end: usize, w: f64, out: []f64) void {
    if (w == 0) return;
    if (at == end) {
        out[fullSeqIndex(buf[c0..end])] += w;
        return;
    }
    for (0..fv) |t| {
        const p = toy.prob(buf[0..at], @intCast(t));
        buf[at] = @intCast(t);
        fullSpreadAt(toy, buf, c0, at + 1, end, w * p, out);
    }
}

fn fullSpread(toy: FullToy, ctx: []const u32, prefix: []const u32, len: usize, w: f64, out: []f64) void {
    var buf: [max_ctx]u32 = undefined;
    @memcpy(buf[0..ctx.len], ctx);
    @memcpy(buf[ctx.len..][0..prefix.len], prefix);
    fullSpreadAt(toy, &buf, ctx.len, ctx.len + prefix.len, ctx.len + len, w, out);
}

const FullCap = union(enum) { full, fixed: usize, max_q: f64 };

fn fullRoundLaw(toy: FullToy, ctx: []const u32, gamma: usize, cap: FullCap, masked: bool, out: []f64) void {
    @memset(out, 0);
    const len = gamma + 1;
    var total: usize = 1;
    for (0..gamma) |_| total *= fc;
    var drafts: [max_drafts]u32 = undefined;
    for (0..total) |code| {
        var c = code;
        var digit: [max_drafts]usize = undefined;
        var i: usize = gamma;
        while (i > 0) {
            i -= 1;
            digit[i] = c % fc;
            c /= fc;
        }
        var buf: [max_ctx]u32 = undefined;
        @memcpy(buf[0..ctx.len], ctx);
        var cid: [max_drafts + 1][fc]u32 = undefined;
        var cq: [max_drafts + 1][fc]f64 = undefined;
        var wq: f64 = 1;
        var g: usize = gamma;
        for (0..gamma) |k| {
            toy.cands(buf[0 .. ctx.len + k], &cid[k], &cq[k]);
            const stop = switch (cap) {
                .full => false,
                .fixed => |n| k >= n,
                .max_q => |th| std.mem.max(f64, &cq[k]) < th,
            };
            if (stop) {
                g = k;
                break;
            }
            drafts[k] = cid[k][digit[k]];
            wq *= cq[k][digit[k]];
            buf[ctx.len + k] = drafts[k];
        }
        var tail_zero = true;
        for (g..gamma) |k| tail_zero = tail_zero and digit[k] == 0;
        if (!tail_zero or wq == 0) continue;
        var dense: [max_drafts + 1][fv]f64 = undefined;
        var ncand: [max_drafts + 1]usize = undefined;
        for (0..g + 1) |r| {
            toy.target(buf[0 .. ctx.len + r], &dense[r]);
            if (r == g) {
                if (toy.bonus_cand) toy.cands(buf[0 .. ctx.len + r], &cid[r], &cq[r]);
                ncand[r] = if (toy.bonus_cand) fc else 0;
            } else ncand[r] = fc;
        }
        var e: Enumerator = .{};
        var scratch: [law_k]f64 = undefined;
        while (true) {
            e.start();
            var pid: [max_drafts + 1][fc + 1]u32 = undefined;
            var pp: [max_drafts + 1][fc + 1]f64 = undefined;
            var p: [max_drafts + 1]Law = undefined;
            var q: [max_drafts]Law = undefined;
            for (0..g + 1) |r| {
                const cs = cid[r][0..ncand[r]];
                var m: f64 = -std.math.inf(f64);
                var vals: [fc]f64 = undefined;
                for (dense[r]) |x| m = @max(m, @log(x));
                var w: [fv]f64 = undefined;
                var z_out: f64 = 0;
                for (dense[r], 0..) |x, v| {
                    const in = std.mem.indexOfScalar(u32, cs, @intCast(v)) != null;
                    w[v] = if (masked and in) 0 else x;
                    if (!in and x > 0) z_out += @exp(@log(x) - m);
                }
                for (cs, 0..) |id, j| vals[j] = @log(dense[r][id]);
                var outside: u32 = none;
                var wt: f64 = 0;
                for (w) |x| wt += x;
                if (wt > 0) outside = @intCast(e.pick(0, &w));
                p[r] = compress(cs, vals[0..cs.len], m, z_out, outside, &pid[r], &pp[r]).?;
                if (r < g) q[r] = .{ .ids = &cid[r], .probs = &cq[r] };
            }
            var picks: [max_drafts + 1]u32 = undefined;
            _ = verify(Enumerator, &e, p[0 .. g + 1], q[0..g], drafts[0..g], &picks, &scratch);
            var emitted: [max_drafts + 1]u32 = undefined;
            const k = committed(drafts[0..g], &picks, &emitted);
            fullSpread(toy, ctx, emitted[0..k], len, wq * e.weight, out);
            if (!e.next()) break;
        }
    }
}

const full_toys = [_]FullToy{
    .{ .salt_p = 21, .salt_q = 22 },
    .{ .salt_p = 23, .salt_q = 24, .zeros = true },
    .{ .salt_p = 25, .salt_q = 26, .zeros = true, .bonus_cand = true },
    .{ .salt_p = 27, .salt_q = 28, .covered = true, .bonus_cand = true },
    .{ .salt_p = 29, .salt_q = 30, .zeros = true, .near = true },
    .{ .salt_p = 31, .salt_q = 32, .zeros = true, .covered = true, .point = true, .bonus_cand = true },
};

test "full-vocabulary block verification: compressed rows keep the target's joint law (exact enumeration)" {
    var got: [fv * fv * fv * fv * fv]f64 = undefined;
    var want: [got.len]f64 = undefined;
    const ctx = [_]u32{ 4, 1 };
    var worst: f64 = 0;
    for (full_toys) |toy| {
        for (0..5) |gamma| {
            const n = std.math.pow(usize, fv, gamma + 1);
            fullRoundLaw(toy, &ctx, gamma, .full, true, got[0..n]);
            @memset(want[0..n], 0);
            fullSpread(toy, &ctx, &.{}, gamma + 1, 1, want[0..n]);
            var sum: f64 = 0;
            for (got[0..n]) |x| sum += x;
            try testing.expect(@abs(sum - 1) < 1e-12);
            worst = @max(worst, maxDiff(got[0..n], want[0..n]));
        }
    }
    try testing.expect(worst < 1e-12);
}

test "full-vocabulary block verification: capped drafts keep the target's law (stopping-rule caps)" {
    var got: [fv * fv * fv * fv * fv]f64 = undefined;
    var want: [got.len]f64 = undefined;
    const ctx = [_]u32{ 2, 5, 0 };
    const caps = [_]FullCap{ .{ .fixed = 0 }, .{ .fixed = 1 }, .{ .fixed = 3 }, .{ .max_q = 0.4 }, .{ .max_q = 0.55 }, .{ .max_q = 0.7 } };
    for (full_toys) |toy| for (caps) |cap| {
        const gamma = 4;
        const n = std.math.pow(usize, fv, gamma + 1);
        fullRoundLaw(toy, &ctx, gamma, cap, true, got[0..n]);
        @memset(want[0..n], 0);
        fullSpread(toy, &ctx, &.{}, gamma + 1, 1, want[0..n]);
        try testing.expect(maxDiff(got[0..n], want[0..n]) < 1e-12);
    };
}

test "full-vocabulary block verification: the check has power (an unmasked outside draw breaks the law)" {
    var got: [fv * fv * fv * fv]f64 = undefined;
    var want: [got.len]f64 = undefined;
    const ctx = [_]u32{3};
    var worst: f64 = 0;
    for (full_toys[0..3]) |toy| {
        const gamma = 3;
        const n = std.math.pow(usize, fv, gamma + 1);
        fullRoundLaw(toy, &ctx, gamma, .full, false, got[0..n]);
        @memset(want[0..n], 0);
        fullSpread(toy, &ctx, &.{}, gamma + 1, 1, want[0..n]);
        worst = @max(worst, maxDiff(got[0..n], want[0..n]));
    }
    try testing.expect(worst > 1e-3);
}

test "full-vocabulary rows: tf_law_full_rows_at's words decode to the compressed law" {
    var words: [law_words]u32 = @splat(0);
    words[0] = full_flag | top;
    words[1] = @bitCast(@as(f32, 2.0));
    for (0..top) |j| {
        words[2 + j] = @intCast(100 + j);
        words[2 + top + j] = @bitCast(@as(f32, if (j == 3) -std.math.inf(f32) else 2.0 - @as(f32, @floatFromInt(j)) * 0.25));
    }
    words[2 + 5] = 100;
    words[2 + 2 * top] = @bitCast(@as(f32, 1.5));
    words[3 + 2 * top] = 7;
    var ids: [top + 1]u32 = undefined;
    var probs: [top + 1]f64 = undefined;
    const l = fullLaw(&words, &ids, &probs).?;
    try testing.expectEqual(@as(usize, top - 2 + 1), l.ids.len);
    try testing.expectEqual(@as(f64, 0), l.at(103));
    var z: f64 = 1.5;
    for (0..top) |j| if (j != 3 and j != 5) {
        z += @exp(-@as(f64, @floatFromInt(j)) * 0.25);
    };
    try testing.expectApproxEqAbs(1.5 / z, l.at(7), 1e-12);
    try testing.expectApproxEqAbs(1 / z, l.at(100), 1e-12);
    var s: f64 = 0;
    for (l.probs) |x| s += x;
    try testing.expectApproxEqAbs(1, s, 1e-12);
    words[3 + 2 * top] = none;
    try testing.expectEqual(@as(usize, top - 2), fullLaw(&words, &ids, &probs).?.ids.len);
    words[0] = 5;
    try testing.expect(fullLaw(&words, &ids, &probs) == null);
    try testing.expect(fallbackSeed(1, 2, 0) != fallbackSeed(1, 2, 1) and fallbackSeed(1, 2, 0) != fallbackSeed(1, 3, 0));
}

test "draftSoftmax matches f32 score scaling" {
    var raw: [top]u32 = undefined;
    for (&raw, 0..) |*x, i| x.* = @bitCast(@as(f32, 5.0 - @as(f32, @floatFromInt(i)) * 0.5));
    var q: [top]f64 = undefined;
    draftSoftmax(&raw, 1.0 / 0.7, &q);
    var sum: f64 = 0;
    for (q) |v| sum += v;
    try testing.expectApproxEqAbs(1.0, sum, 1e-12);
    try testing.expect(q[0] > q[1]);
}
