// Inkling 2 prompt attention over shared K/V tiles.
#include <cstdint>
#include <cuda_bf16.h>

#include "common/qmm_frag.cuh"
#include "kv_fp8.cuh"
#include "cache_rows.cuh"

namespace ink2p {

constexpr int kDim = 128;
constexpr int kExtent = 1024;
constexpr int kKeys = 64;
constexpr int kSub = 1024;
constexpr int kWarps = 8;
constexpr int kPairs = kWarps * 16;
constexpr int kThreads = kWarps * 32;
constexpr int kStages = 3;
constexpr int kRawPlane = kKeys * (kDim + sizeof(float));
constexpr int kTile = kKeys * kDim;  // halves in a K or V tile: [key][128], 16-byte pieces swizzled by key
constexpr int kStage = 2 * kTile;    // a stage: its K tile, then its V tile
constexpr float kLog2e = 1.4426950408889634f;

using Seg = Ink2Segment;

__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

__device__ __forceinline__ uint16_t tobf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }

__device__ __forceinline__ uint32_t pack(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ void fold(float& mm, float& ll, float m, float l, float& a, float& b) {
    const float mn = fmaxf(mm, m);
    a = exp2f(mm - mn);
    b = exp2f(m - mn);
    ll = __fadd_rn(__fmul_rn(ll, a), __fmul_rn(l, b));
    mm = mn;
}

__device__ __forceinline__ float scaled(float o, float a, float p, float b) {
    return __fadd_rn(__fmul_rn(o, a), __fmul_rn(p, b));
}

// The half offset of a tile's 16-byte piece `c` (dims 8c..8c+7) of key `key`: pieces XOR-swizzled by key & 7.
__device__ __forceinline__ int piece(int key, int c) { return key * kDim + ((c ^ (key & 7)) << 3); }

}  // namespace ink2p

#include "prompt_score.cuh"

namespace ink2p {

// The K/V tile load: keys kt..kt+63 of a key head into the stage's bf16 tiles, zeros outside [k_lo, k_hi] (async).
__device__ __forceinline__ void loadTile(uint16_t* ks, uint16_t* vs, const uint16_t* __restrict__ kc,
                                         const uint16_t* __restrict__ vc, size_t head_base, size_t slot0, int kt,
                                         int k_lo, int k_hi) {
    for (int e = threadIdx.x; e < kKeys * (kDim / 8); e += kThreads) {
        const int key = e >> 4, col = (e & 15) * 8;
        const int kp = kt + key;
        const bool in = kp >= k_lo && kp <= k_hi;
        const size_t at = in ? head_base + (slot0 + key) * kDim + col : head_base;
        tf_common::cp16z(ks + piece(key, e & 15), kc + at, in);
        tf_common::cp16z(vs + piece(key, e & 15), vc + at, in);
    }
    tf_common::cp_commit();
}

// Expand only the current FP8 tile, without a widened global cache.
template <bool BoundLow = false>
__device__ __forceinline__ void loadTile8(uint16_t* ks, uint16_t* vs, const uint8_t* __restrict__ kc,
                                          const uint8_t* __restrict__ vc, size_t head_base, size_t scale_base,
                                          size_t slot0, int kt, int k_hi, int k_lo = 0) {
    for (int e = threadIdx.x; e < kKeys * (kDim / 8); e += kThreads) {
        const int key = e >> 4, col = (e & 15) * 8;
        uint4 k = make_uint4(0, 0, 0, 0), v = make_uint4(0, 0, 0, 0);
        if ((!BoundLow || kt + key >= k_lo) && kt + key <= k_hi) {
            const size_t slot = slot0 + key;
            const size_t at = head_base + slot * kDim + col;
            k = tf_kv_fp8::bf16x8(kc + at, reinterpret_cast<const float*>(kc + scale_base)[slot]);
            v = tf_kv_fp8::bf16x8(vc + at, reinterpret_cast<const float*>(vc + scale_base)[slot]);
        }
        *reinterpret_cast<uint4*>(ks + piece(key, e & 15)) = k;
        *reinterpret_cast<uint4*>(vs + piece(key, e & 15)) = v;
    }
}

// Two raw FP8 stages share one expanded BF16 plane, reused between QK and PV.
struct Fp8Tiles {
    uint16_t* expanded;

    __device__ uint8_t* raw(int it) const {
        return reinterpret_cast<uint8_t*>(expanded + kTile) + (it & 1) * (2 * kRawPlane);
    }

    template <bool Fp8Qk, bool Fused>
    __device__ void load(int it, const uint8_t* kc, const uint8_t* vc, size_t head_base, size_t scale_base,
                         size_t slot0, int kt, int lo, int hi, const uint16_t* proj, int first) const {
        uint8_t* kd = raw(it);
        uint8_t* vd = kd + kRawPlane;
        for (int e = threadIdx.x; e < kTile / 16; e += kThreads) {
            const int key = e / (kDim / 16);
            const bool valid = kt + key >= lo && kt + key <= hi;
            const size_t at = valid ? head_base + (slot0 + key) * kDim + (e * 16) % kDim : head_base;
            const int k_dst = Fp8Qk ? (e ^ (key & 7)) : e;
            tf_common::cp16z(kd + k_dst * 16, kc + at, valid);
            tf_common::cp16z(vd + e * 16, vc + at, valid);
        }
        const int key = threadIdx.x;
        if (key < kKeys) {
            if (kt + key >= lo && kt + key <= hi) {
                const size_t at = scale_base + (slot0 + key) * sizeof(float);
                tf_common::cp4(kd + kTile + key * sizeof(float), kc + at);
                tf_common::cp4(vd + kTile + key * sizeof(float), vc + at);
            } else {
                reinterpret_cast<float*>(kd + kTile)[key] = 0.0f;
                reinterpret_cast<float*>(vd + kTile)[key] = 0.0f;
            }
        }
        if constexpr (Fused) RelTile::stage(RelTile::band(expanded, it), proj, first, kt);
        tf_common::cp_commit();
    }

    template <bool Value, bool Native>
    __device__ void expand(int it) const {
        const uint8_t* src = raw(it) + (Value ? kRawPlane : 0);
#pragma unroll 1
        for (int e = threadIdx.x; e < kTile / 8; e += kThreads) {
            const int key = e / (kDim / 8);
            const float scale = reinterpret_cast<const float*>(src + kTile)[key];
            *reinterpret_cast<uint4*>(expanded + piece(key, e % (kDim / 8))) =
                expand8<Native>(src + e * 8, scale);
        }
    }
};

// A block's prompt pairs (tile of kPairs pairs, key head, chunk).
template <typename Cache, bool Pipeline = false, bool Fused = false, bool Fp8Qk = false, bool Native = false>
__device__ __forceinline__ void promptTile(const uint16_t* __restrict__ q, const Cache* __restrict__ kc,
                                           const Cache* __restrict__ vc, const uint16_t* __restrict__ tab,
                                           const Seg* __restrict__ segs, float* __restrict__ part_o,
                                           float2* __restrict__ part_ml, int heads, int kv_heads, int ring,
                                           int chunk, int c0, int chunks, float scale, uint16_t* smem, const uint16_t* proj = nullptr) {
    const Seg s = segs[0];
    const int group = heads / kv_heads;
    const int total = s.n * group;
    constexpr int pairs = kPairs;
    const int m0 = static_cast<int>(blockIdx.x) * pairs;
    if (m0 >= total) return;
    const int tile_hi = s.p0 + min(m0 + pairs - 1, total - 1) / group;
    const int tile_first = s.p0 + m0 / group;
    const int kvh = blockIdx.y;
    const int c = c0 + static_cast<int>(blockIdx.z);
    const int b_lo = c * chunk, b_hi = b_lo + chunk - 1;
    if (b_lo > tile_hi) return;
    const int k_hi = min(b_hi, tile_hi);
    const int n_tiles = (k_hi - b_lo) / kKeys + 1;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int w0 = m0 + warp * 16;
    const bool busy = w0 < total;
    const bool full = w0 + 15 < total;
    const int w_first = s.p0 + w0 / group, w_last = s.p0 + min(w0 + 15, total - 1) / group;
    int pos[2];
    bool ok[2];
    size_t prow[2];
    uint32_t qa[Fp8Qk ? 4 : 8][4];
    float qscale[2];
    for (int i = 0; i < 2; ++i) {
        const int mr = w0 + g + i * 8;
        ok[i] = mr < total;
        const int lr = ok[i] ? mr / group : 0;
        pos[i] = ok[i] ? s.p0 + lr : -1;
        prow[i] = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + (ok[i] ? mr % group : 0);
    }
    query<Fp8Qk>(q, prow, ok, t, qa, qscale);
    float acc[16][4] = {};
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {};
    float O[Pipeline ? 1 : 16][4] = {};
    float M[2] = {-INFINITY, -INFINITY}, L[2] = {0.0f, 0.0f};
    const size_t head_base = s.offset() + static_cast<size_t>(kvh) * ring * kDim;
    // ldmatrix lanes: K rows 8j + (lane & 7), pieces 2k + lane / 8; V rows 16u + lane % 16, pieces n + lane / 16
    const int v_row = lane & 15, v_pc = lane >> 4;
    constexpr bool fp8 = sizeof(Cache) == 1;
    const Fp8Tiles pipe{smem};
    uint16_t* bias_scores = Fused ? smem + kPipelineHalves + kProjHalves + warp * 16 * kBiasStride : nullptr;
    const size_t scale_base = s.offset() + static_cast<size_t>(kv_heads) * ring * kDim
        + static_cast<size_t>(kvh) * ring * sizeof(float);
    if constexpr (Pipeline) {
        pipe.load<Fp8Qk, Fused>(0, kc, vc, head_base, scale_base, s.physical(b_lo, ring),
                                    b_lo, b_lo, k_hi, proj, tile_first);
    } else if constexpr (!fp8) {
        for (int st = 0; st < kStages - 1; ++st) {
            if (st < n_tiles) loadTile(smem + st * kStage, smem + st * kStage + kTile, kc, vc, head_base,
                                       s.physical(b_lo + st * kKeys, ring), b_lo + st * kKeys, b_lo, k_hi);
            else tf_common::cp_commit();
        }
    }
    for (int it = 0; it < n_tiles; ++it) {
        const int kt = b_lo + it * kKeys;
        const int s_lo = b_lo + (it / (kSub / kKeys)) * kSub, s_hi = s_lo + kSub - 1;
        if (!Pipeline && it % (kSub / kKeys) == 0) {
            for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
            m[0] = m[1] = -INFINITY;
            l[0] = l[1] = 0.0f;
        }
        if constexpr (Pipeline) {
            tf_common::cp_wait<0>();
            __syncthreads();
            if (it + 1 < n_tiles)
                pipe.load<Fp8Qk, Fused>(it + 1, kc, vc, head_base, scale_base, s.physical(kt + kKeys, ring),
                                        kt + kKeys, b_lo, k_hi, proj, tile_first);
            if constexpr (!Fp8Qk) pipe.expand<false, Native>(it);
            if constexpr (!Fp8Qk) __syncthreads();
        } else if constexpr (fp8) {
            __syncthreads();
            loadTile8(smem, smem + kTile, kc, vc, head_base, scale_base, s.physical(kt, ring), kt, k_hi);
            __syncthreads();
        } else {
            tf_common::cp_wait<kStages - 2>();
            __syncthreads();  // tile `it` is in; every warp is past tile it-1, whose stage the next load takes
            if (it + kStages - 1 < n_tiles) {
                uint16_t* nx = smem + ((it + kStages - 1) % kStages) * kStage;
                loadTile(nx, nx + kTile, kc, vc, head_base,
                         s.physical(kt + (kStages - 1) * kKeys, ring), kt + (kStages - 1) * kKeys, b_lo, k_hi);
            } else {
                tf_common::cp_commit();
            }
        }
        const uint16_t* ks = smem + (fp8 ? 0 : (it % kStages) * kStage);
        const uint16_t* vs = Pipeline ? ks : ks + kTile;
        uint32_t pk[8][2];
        if (busy && kt <= w_last) {  // a tile past all of a warp's rows is an exact no-op
            const int d0 = RelTile::start(w_first, kt);
            const RelTile rel{Fused ? RelTile::band(smem, it) : nullptr, bias_scores};
            const uint8_t* raw = Fp8Qk ? pipe.raw(it) : nullptr;
            const float* kscale = Fp8Qk ? reinterpret_cast<const float*>(raw + kTile) : nullptr;
            if constexpr (Fused) {
                if (d0 < kExtent) rel.multiply(tab, prow, ok, tile_first, w_first, kt, g, t);
            }
            float sc[8][4];
            for (int j = 0; j < 8; ++j) {
                sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
                score<Fp8Qk>(sc[j], qa, ks, raw, j, lane);
                if constexpr (Fp8Qk) {
                    for (int e = 0; e < 4; ++e)
                        sc[j][e] *= qscale[e >> 1] * kscale[8 * j + 2 * t + (e & 1)];
                }
            }
            float mx[2] = {-INFINITY, -INFINITY};
            // Every key live, every bias 0. Pipeline tiles check no sub-chunk bounds, and a tile at least kExtent behind the
            // warp's first row lies before every row's position, so the same holds for them (most global tiles at 128K).
            if (full && d0 >= kExtent) {
                for (int j = 0; j < 8; ++j) {
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        const float bias = 0.0f;
                        sc[j][e] = (sc[j][e] * scale + bias) * kLog2e;
                        mx[i] = fmaxf(mx[i], sc[j][e]);
                    }
                }
            } else {
                for (int j = 0; j < 8; ++j) {
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        const int kp = kt + 8 * j + 2 * t + (e & 1);
                        const bool live = ok[i] && kp <= pos[i] && (Pipeline || (kp >= s_lo && kp <= s_hi));
                        const int d = pos[i] - kp;
                        const float bias = relBias<Fused>(tab, rel, prow[i], g + 8 * i, d, d0, live);
                        sc[j][e] = live ? (sc[j][e] * scale + bias) * kLog2e : -INFINITY;
                        mx[i] = fmaxf(mx[i], sc[j][e]);
                    }
                }
            }
            normalize(sc, mx, m, l, pk, acc);
        }
        if constexpr (Pipeline) {
            __syncthreads();
            pipe.expand<true, Native>(it);
            __syncthreads();
        }
        if (busy && kt <= w_last) {
            for (int u = 0; u < 4; ++u) {
                const uint32_t a0 = pk[2 * u][0], a1 = pk[2 * u][1], a2 = pk[2 * u + 1][0], a3 = pk[2 * u + 1][1];
                for (int n = 0; n < 16; n += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4t(b, tf_common::smem(vs + piece(16 * u + v_row, n + v_pc)));
                    qmm_frag::mma(acc[n], a0, a1, a2, a3, b[0], b[1]);
                    qmm_frag::mma(acc[n + 1], a0, a1, a2, a3, b[2], b[3]);
                }
            }
        }
        if (!Pipeline && busy && (it % (kSub / kKeys) == kSub / kKeys - 1 || it == n_tiles - 1)) {
            for (int i = 0; i < 2; ++i) {
                l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
                l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
            }
            for (int i = 0; i < 2; ++i) {
                if (!ok[i] || s_lo > pos[i]) continue;  // the merge folds a row's sub-chunks up to its own
                float a, b;
                fold(M[i], L[i], m[i], l[i], a, b);
                for (int n = 0; n < 16; ++n) {
                    O[n][2 * i] = scaled(O[n][2 * i], a, acc[n][2 * i], b);
                    O[n][2 * i + 1] = scaled(O[n][2 * i + 1], a, acc[n][2 * i + 1], b);
                }
            }
        }
    }
    if constexpr (Pipeline) {
        for (int i = 0; i < 2; ++i) {
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (!ok[i] || b_lo > pos[i]) continue;  // the merge reads chunks up to the row's own
        const size_t at = prow[i] * chunks + (c - c0);
        if (t == 0) part_ml[at] = make_float2(Pipeline ? m[i] : M[i], Pipeline ? l[i] : L[i]);
        float* o = part_o + at * kDim + 2 * t;
        for (int n = 0; n < 16; ++n) *reinterpret_cast<float2*>(o + 8 * n) = make_float2((Pipeline ? acc[n] : O[n])[2 * i], (Pipeline ? acc[n] : O[n])[2 * i + 1]);
    }
}

// Copyright 2026 MiaAI-Lab (Apache-2.0), adapted from patch 0009.

// One sliding prompt CTA shares K/V tiles across 128 row/head pairs and merges its own chunks, sink and gate.
template <typename Cache, bool Pipeline = false, bool Fused = false, bool Fp8Qk = false, bool Native = false>
__device__ __forceinline__ void slideTile(const uint16_t* __restrict__ q, const Cache* __restrict__ kc,
                                          const Cache* __restrict__ vc, const uint16_t* __restrict__ tab,
                                          const Seg* __restrict__ segs, const uint16_t* __restrict__ sink,
                                          const uint16_t* __restrict__ gate, uint16_t* __restrict__ out, int heads,
                                          int kv_heads, int ring, int window, int chunk, float scale, uint16_t* smem, const uint16_t* proj = nullptr) {
    const Seg s = segs[0];
    const int group = heads / kv_heads;
    const int total = s.n * group;
    constexpr int pairs = kPairs;
    const int m0 = static_cast<int>(blockIdx.x) * pairs;
    if (m0 >= total) return;
    const int tile_hi = s.p0 + min(m0 + pairs - 1, total - 1) / group;
    const int tile_first = s.p0 + m0 / group;
    const int tile_lo = max(0, s.p0 + m0 / group - window + 1);
    const int kvh = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int w0 = m0 + warp * 16;
    const bool busy = w0 < total;
    const int w_first = s.p0 + w0 / group;
    const int w_last = s.p0 + min(w0 + 15, total - 1) / group;
    int pos[2], lo[2];
    bool ok[2];
    size_t prow[2];
    uint32_t qa[Fp8Qk ? 4 : 8][4];
    float qscale[2];
    for (int i = 0; i < 2; ++i) {
        const int mr = w0 + g + i * 8;
        ok[i] = mr < total;
        const int lr = ok[i] ? mr / group : 0;
        pos[i] = ok[i] ? s.p0 + lr : -1;
        lo[i] = max(0, pos[i] - window + 1);
        prow[i] = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + (ok[i] ? mr % group : 0);
    }
    query<Fp8Qk>(q, prow, ok, t, qa, qscale);
    float acc[16][4] = {};
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {};
    float O[Pipeline ? 1 : 16][4] = {};  // the merge's running o, ll and mm a row
    float MM[2] = {-INFINITY, -INFINITY}, LL[2] = {0.0f, 0.0f};
    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;
    const int v_row = lane & 15, v_pc = lane >> 4;
    constexpr bool fp8 = sizeof(Cache) == 1;
    const Fp8Tiles pipe{smem};
    uint16_t* bias_scores = Fused ? smem + kPipelineHalves + kProjHalves + warp * 16 * kBiasStride : nullptr;
    const size_t scale_base = s.off + static_cast<size_t>(kv_heads) * ring * kDim
        + static_cast<size_t>(kvh) * ring * sizeof(float);
    const int first = tile_lo & ~(kKeys - 1);
    const int n_tiles = (tile_hi - first) / kKeys + 1;
    if constexpr (Pipeline) {
        pipe.load<Fp8Qk, Fused>(0, kc, vc, head_base, scale_base, first % ring,
                                    first, tile_lo, tile_hi, proj, tile_first);
    } else if constexpr (!fp8) {
        for (int st = 0; st < kStages - 1; ++st) {
            if (st < n_tiles) loadTile(smem + st * kStage, smem + st * kStage + kTile, kc, vc, head_base,
                                       (first + st * kKeys) % ring, first + st * kKeys, tile_lo, tile_hi);
            else tf_common::cp_commit();
        }
    }
    for (int it = 0; it < n_tiles; ++it) {
        const int kt = first + it * kKeys;
        const int c = kt / chunk;
        const int s_lo = c * chunk, s_hi = s_lo + chunk - 1;
        if (!Pipeline && (it == 0 || kt == s_lo)) {
            for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
            m[0] = m[1] = -INFINITY;
            l[0] = l[1] = 0.0f;
        }
        if constexpr (Pipeline) {
            tf_common::cp_wait<0>();
            __syncthreads();
            if (it + 1 < n_tiles)
                pipe.load<Fp8Qk, Fused>(it + 1, kc, vc, head_base, scale_base, (kt + kKeys) % ring,
                                        kt + kKeys, tile_lo, tile_hi, proj, tile_first);
            if constexpr (!Fp8Qk) pipe.expand<false, Native>(it);
            if constexpr (!Fp8Qk) __syncthreads();
        } else if constexpr (fp8) {
            __syncthreads();
            loadTile8<true>(smem, smem + kTile, kc, vc, head_base, scale_base, kt % ring, kt, tile_hi, tile_lo);
            __syncthreads();
        } else {
            tf_common::cp_wait<kStages - 2>();
            __syncthreads();
            if (it + kStages - 1 < n_tiles) {
                uint16_t* next = smem + ((it + kStages - 1) % kStages) * kStage;
                loadTile(next, next + kTile, kc, vc, head_base,
                         (kt + (kStages - 1) * kKeys) % ring, kt + (kStages - 1) * kKeys, tile_lo, tile_hi);
            } else {
                tf_common::cp_commit();
            }
        }
        const uint16_t* ks = smem + (fp8 ? 0 : (it % kStages) * kStage);
        const uint16_t* vs = Pipeline ? ks : ks + kTile;
        uint32_t pk[8][2];
        if (busy && kt <= w_last) {
            const int d0 = RelTile::start(w_first, kt);
            const RelTile rel{Fused ? RelTile::band(smem, it) : nullptr, bias_scores};
            const uint8_t* raw = Fp8Qk ? pipe.raw(it) : nullptr;
            const float* kscale = Fp8Qk ? reinterpret_cast<const float*>(raw + kTile) : nullptr;
            if constexpr (Fused) {
                if (d0 < kExtent) rel.multiply(tab, prow, ok, tile_first, w_first, kt, g, t);
            }
            float sc[8][4];
            for (int j = 0; j < 8; ++j) {
                sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
                score<Fp8Qk>(sc[j], qa, ks, raw, j, lane);
                if constexpr (Fp8Qk) {
                    for (int e = 0; e < 4; ++e)
                        sc[j][e] *= qscale[e >> 1] * kscale[8 * j + 2 * t + (e & 1)];
                }
            }
            float mx[2] = {-INFINITY, -INFINITY};
            for (int j = 0; j < 8; ++j) {
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    const int kp = kt + 8 * j + 2 * t + (e & 1);
                    const bool live = ok[i] && kp >= lo[i] && kp <= pos[i] && (Pipeline || (kp >= s_lo && kp <= s_hi));
                    const int d = pos[i] - kp;
                    const float bias = relBias<Fused>(tab, rel, prow[i], g + 8 * i, d, d0, live);
                    sc[j][e] = live ? (sc[j][e] * scale + bias) * kLog2e : -INFINITY;
                    mx[i] = fmaxf(mx[i], sc[j][e]);
                }
            }
            normalize(sc, mx, m, l, pk, acc);
        }
        if constexpr (Pipeline) {
            __syncthreads();
            pipe.expand<true, Native>(it);
            __syncthreads();
        }
        if (busy && kt <= w_last) {
            for (int u = 0; u < 4; ++u) {
                const uint32_t a0 = pk[2 * u][0], a1 = pk[2 * u][1], a2 = pk[2 * u + 1][0], a3 = pk[2 * u + 1][1];
                for (int n = 0; n < 16; n += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4t(b, tf_common::smem(vs + piece(16 * u + v_row, n + v_pc)));
                    qmm_frag::mma(acc[n], a0, a1, a2, a3, b[0], b[1]);
                    qmm_frag::mma(acc[n + 1], a0, a1, a2, a3, b[2], b[3]);
                }
            }
        }
        if (!Pipeline && (kt + kKeys > s_hi || it + 1 == n_tiles)) {  // Fold each chunk in the original merge order.
            if (busy) {
                for (int i = 0; i < 2; ++i) {
                    l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
                    l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
                }
                for (int i = 0; i < 2; ++i) {
                    // the merge reads chunks lo / chunk .. pos / chunk of a row, and attnTile stored nothing else
                    if (!ok[i] || c < lo[i] / chunk || c > pos[i] / chunk) continue;
                    const float mn = fmaxf(MM[i], m[i]);
                    const float a = exp2f(MM[i] - mn), b = exp2f(m[i] - mn);
                    // tf_ink2_merge's (one chunk a slot) roundings: ll = fma(a, ll, l b), o = fma(a, o, po b)
                    LL[i] = __fmaf_rn(a, LL[i], __fmul_rn(l[i], b));
                    for (int n = 0; n < 16; ++n) {
                        O[n][2 * i] = __fmaf_rn(a, O[n][2 * i], __fmul_rn(acc[n][2 * i], b));
                        O[n][2 * i + 1] = __fmaf_rn(a, O[n][2 * i + 1], __fmul_rn(acc[n][2 * i + 1], b));
                    }
                    MM[i] = mn;
                }
            }
        }
    }
    if (!busy) return;
    if constexpr (Pipeline) {
        for (int i = 0; i < 2; ++i) {
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (!ok[i]) continue;
        const size_t rh = prow[i];
        const float sk = bf(sink[rh]) * kLog2e;
        const float mf = fmaxf(Pipeline ? m[i] : MM[i], sk);
        const float a = exp2f((Pipeline ? m[i] : MM[i]) - mf);
        // tf_ink2_merge's roundings: ll a + exp2(sk - mf) as one fma, then (o a) / den
        const float den = __fmaf_rn(a, Pipeline ? l[i] : LL[i], exp2f(sk - mf));
        for (int n = 0; n < 16; ++n)
            for (int h = 0; h < 2; ++h) {
                const int d = 8 * n + 2 * t + h;
                const float y = __fdiv_rn(__fmul_rn(a, (Pipeline ? acc[n] : O[n])[2 * i + h]), den);
                const float gv = bf(gate[rh * kDim + d]);
                out[rh * kDim + d] = tobf(y * (1.0f / (1.0f + expf(-gv))));
            }
    }
}
}  // namespace ink2p

#define TF_INK2_PROMPT_ARGS(Cache)                                                                                       \
    const uint16_t *__restrict__ q, const Cache *__restrict__ kc, const Cache *__restrict__ vc,             \
        const uint16_t *__restrict__ tab, const ink2p::Seg *__restrict__ segs, float *__restrict__ part_o,      \
        float2 *__restrict__ part_ml, int heads, int kv_heads, int ring, int chunk, int c0, int chunks, float scale

// One stream's prompt rows on a global layer with bf16 caches.
extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1) tf_ink2_attn_prompt(TF_INK2_PROMPT_ARGS(uint16_t)) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::promptTile(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads, ring, chunk, c0, chunks, scale, smem);
}

extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1) tf_ink2_attn_prompt_fp8(TF_INK2_PROMPT_ARGS(uint8_t)) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::promptTile(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads, ring, chunk, c0, chunks, scale, smem);
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 1200
extern "C" __global__ void __maxnreg__(192)
    tf_ink2_attn_prompt_fp8_pipeline(TF_INK2_PROMPT_ARGS(uint8_t)) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::promptTile<uint8_t, true>(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads, ring,
                                     chunk, c0, chunks, scale, smem);
}
#endif


#define TF_INK2_SLIDE_ARGS(Cache) \
    const uint16_t* __restrict__ q, const Cache* __restrict__ kc, const Cache* __restrict__ vc, \
    const uint16_t* __restrict__ tab, const ink2p::Seg* __restrict__ segs, const uint16_t* __restrict__ sink, \
    const uint16_t* __restrict__ gate, uint16_t* __restrict__ out, int heads, int kv_heads, int ring, \
    int window, int chunk, float scale

extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1) tf_ink2_attn_slide(TF_INK2_SLIDE_ARGS(uint16_t)) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::slideTile(q, kc, vc, tab, segs, sink, gate, out, heads, kv_heads, ring, window, chunk, scale, smem);
}

extern "C" __global__ void __launch_bounds__(ink2p::kThreads, 1) tf_ink2_attn_slide_fp8(TF_INK2_SLIDE_ARGS(uint8_t)) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::slideTile(q, kc, vc, tab, segs, sink, gate, out, heads, kv_heads, ring, window, chunk, scale, smem);
}
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 1200
extern "C" __global__ void __maxnreg__(192)
    tf_ink2_attn_slide_fp8_pipeline(TF_INK2_SLIDE_ARGS(uint8_t)) {
    extern __shared__ __align__(16) uint16_t smem[];
    ink2p::slideTile<uint8_t, true>(q, kc, vc, tab, segs, sink, gate, out, heads, kv_heads, ring,
                                    window, chunk, scale, smem);
}
#endif
// Keep the v3 entry points for the all-off mode.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 1200
#define TF_INK2_SCORE_VARIANT(Name, Fused, Qk, Native)                                                            \
    extern "C" __global__ void __maxnreg__(224)                                                                  \
        tf_ink2_attn_prompt_fp8_##Name(TF_INK2_PROMPT_ARGS(uint8_t), const uint16_t* __restrict__ proj) {          \
        extern __shared__ __align__(16) uint16_t smem[];                                                         \
        ink2p::promptTile<uint8_t, true, Fused, Qk, Native>(q, kc, vc, tab, segs, part_o, part_ml, heads, kv_heads, \
                                                         ring, chunk, c0, chunks, scale, smem, proj);           \
    }                                                                                                           \
    extern "C" __global__ void __maxnreg__(224)                                                                  \
        tf_ink2_attn_slide_fp8_##Name(TF_INK2_SLIDE_ARGS(uint8_t), const uint16_t* __restrict__ proj) {            \
        extern __shared__ __align__(16) uint16_t smem[];                                                         \
        ink2p::slideTile<uint8_t, true, Fused, Qk, Native>(q, kc, vc, tab, segs, sink, gate, out, heads, kv_heads,  \
                                                        ring, window, chunk, scale, smem, proj);                \
    }

TF_INK2_SCORE_VARIANT(rel, true, false, false)
TF_INK2_SCORE_VARIANT(qk, false, true, false)
TF_INK2_SCORE_VARIANT(rel_qk, true, true, false)
TF_INK2_SCORE_VARIANT(widen, false, false, true)
TF_INK2_SCORE_VARIANT(rel_widen, true, false, true)
TF_INK2_SCORE_VARIANT(qk_widen, false, true, true)
TF_INK2_SCORE_VARIANT(rel_qk_widen, true, true, true)
#undef TF_INK2_SCORE_VARIANT
#endif
#undef TF_INK2_PROMPT_ARGS
#undef TF_INK2_SLIDE_ARGS
