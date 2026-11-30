// Inkling 2 attention: q/k/v/rel preparation, the relative-bias table, chunked tensor-core attention and the merge.
#include <cstdint>
#include <cuda_bf16.h>

#include "common/cp_async.cuh"
#include "common/qmm_frag.cuh"
#include "kv_fp8.cuh"
#include "cache_rows.cuh"

namespace ink2 {

constexpr int kDim = 128;
constexpr int kRel = 16;
constexpr int kExtent = 1024;
constexpr int kKeys = 64;
constexpr int kPad = kDim + 8;
constexpr float kLog2e = 1.4426950408889634f;

using Seg = Ink2Segment;

__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

__device__ __forceinline__ uint16_t tobf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }

__device__ __forceinline__ uint32_t pack(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ float warpSum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// L2 clip of one head vector held 4 values a lane: scale down to `thr` when longer, as Inkling2L2Clip.
__device__ __forceinline__ void clip(float* x, float thr) {
    const float norm = sqrtf(warpSum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]));
    const float f = fminf(thr / (norm + 1e-6f), 1.0f);
    for (int i = 0; i < 4; ++i) x[i] *= f;
}

__device__ __forceinline__ void prepQRel(
    const uint16_t* q_raw, const uint16_t* rel_raw, const uint16_t* q_scale, const uint16_t* rel_scale,
    uint16_t* q_out, uint16_t* rel_out, int row, int y, int lane, int heads, int pos, int global,
    float qk_clip, float rel_clip, float floor_pos, float alpha) {
    const float tau = global ? 1.0f + alpha * logf(fmaxf(static_cast<float>(pos + 1) / floor_pos, 1.0f)) : 1.0f;
    float x[4];
    const uint16_t* src = q_raw + (static_cast<size_t>(row) * heads + y) * kDim;
    for (int i = 0; i < 4; ++i) x[i] = bf(src[lane * 4 + i]) * bf(q_scale[y * kDim + lane * 4 + i]);
    clip(x, qk_clip);
    uint16_t* dst = q_out + (static_cast<size_t>(row) * heads + y) * kDim;
    for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = global ? tobf(bf(tobf(x[i])) * tau) : tobf(x[i]);
    float r = lane < kRel ? bf(rel_raw[(static_cast<size_t>(row) * heads + y) * kRel + lane]) *
                                bf(rel_scale[y * kRel + lane])
                          : 0.0f;
    const float norm = sqrtf(warpSum(r * r));
    r *= fminf(rel_clip / (norm + 1e-6f), 1.0f);
    if (lane < kRel) {
        const uint16_t v = global ? tobf(bf(tobf(r)) * tau) : tobf(r);
        rel_out[(static_cast<size_t>(row) * heads + y) * kRel + lane] = v;
    }
}

template <typename Cache>
__device__ __forceinline__ void storeKV(Cache* cache, Seg s, int pos, int h, int lane, int kv_heads, int ring,
                                       bool key, float qk_clip, float eps, float (&x)[4]) {
    if (key) {
        clip(x, qk_clip);
    } else {
        const float r = rsqrtf(warpSum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) / kDim + eps);
        for (int i = 0; i < 4; ++i) x[i] *= r;
    }
    Cache* base = cache + s.offset();
    const size_t slot = static_cast<size_t>(h) * ring + s.physical(pos, ring);
    Cache* dst = base + slot * kDim;
    if constexpr (sizeof(Cache) == 1) {
        // Keep the BF16 preparation boundary before compressing a cache row.
        for (int i = 0; i < 4; ++i) x[i] = bf(tobf(x[i]));
        auto* scales = reinterpret_cast<float*>(base + static_cast<size_t>(kv_heads) * ring * kDim);
        tf_kv_fp8::quant_warp(x, lane, dst, scales + slot);
    } else {
        for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = tobf(x[i]);
    }
}

// Per row and head: q = clip(q * q_scale) (* tau), rel = clip(rel * rel_scale) (* tau), k = clip(k), v = rms(v).
template <typename Cache>
__device__ __forceinline__ void prepRow(const uint16_t* __restrict__ q_raw, const uint16_t* __restrict__ k_raw,
                                        const uint16_t* __restrict__ v_raw, const uint16_t* __restrict__ rel_raw,
                                        const uint16_t* __restrict__ q_scale, const uint16_t* __restrict__ rel_scale,
                                        const int* __restrict__ rpos, const int* __restrict__ rseg,
                                        const Seg* __restrict__ segs, uint16_t* __restrict__ q_out,
                                        uint16_t* __restrict__ rel_out, Cache* __restrict__ kc,
                                        Cache* __restrict__ vc, int heads, int kv_heads, int ring, int global,
                                        float qk_clip, float rel_clip, float floor_pos, float alpha, float eps) {

    const int row = blockIdx.x, y = blockIdx.y, lane = threadIdx.x;
    const int pos = rpos[row];
    if (y < heads) {
        prepQRel(q_raw, rel_raw, q_scale, rel_scale, q_out, rel_out,
                 row, y, lane, heads, pos, global, qk_clip, rel_clip, floor_pos, alpha);
        return;
    }
    const bool key = y < heads + kv_heads;
    const int h = key ? y - heads : y - heads - kv_heads;
    const uint16_t* src = (key ? k_raw : v_raw) + (static_cast<size_t>(row) * kv_heads + h) * kDim;
    float x[4];
    for (int i = 0; i < 4; ++i) x[i] = bf(src[lane * 4 + i]);
    storeKV(key ? kc : vc, segs[rseg[row]], pos, h, lane, kv_heads, ring, key, qk_clip, eps, x);
}

}  // namespace ink2

using ink2::Seg;

#define TF_INK2_PREP_ARGS(Cache)                                                                                          \
    const uint16_t *__restrict__ q_raw, const uint16_t *__restrict__ k_raw, const uint16_t *__restrict__ v_raw,    \
        const uint16_t *__restrict__ rel_raw, const uint16_t *__restrict__ q_scale,                                \
        const uint16_t *__restrict__ rel_scale, const int *__restrict__ rpos, const int *__restrict__ rseg,        \
        const Seg *__restrict__ segs, uint16_t *__restrict__ q_out, uint16_t *__restrict__ rel_out,                \
        Cache *__restrict__ kc, Cache *__restrict__ vc, int heads, int kv_heads, int ring, int global,       \
        float qk_clip, float rel_clip, float floor_pos, float alpha, float eps
#define TF_INK2_PREP_PASS                                                                                          \
    q_raw, k_raw, v_raw, rel_raw, q_scale, rel_scale, rpos, rseg, segs, q_out, rel_out, kc, vc, heads, kv_heads,   \
        ring, global, qk_clip, rel_clip, floor_pos, alpha, eps

extern "C" __global__ void tf_ink2_prep(TF_INK2_PREP_ARGS(uint16_t)) {
    ink2::prepRow(TF_INK2_PREP_PASS);
}

extern "C" __global__ void tf_ink2_prep_fp8(TF_INK2_PREP_ARGS(uint8_t)) {
    ink2::prepRow(TF_INK2_PREP_PASS);
}

// tab[row, head, d] = bf16(rel[row, head, :] . proj[:, d]) for d < 1024, fp32 sums in tap order (rel_logits_proj).
extern "C" __global__ void tf_ink2_rel_table(const uint16_t* __restrict__ rel, const uint16_t* __restrict__ proj,
                                             uint16_t* __restrict__ tab) {
    using namespace ink2;
    const size_t rh = blockIdx.x;
    float r[kRel];
    for (int j = 0; j < kRel; ++j) r[j] = bf(rel[rh * kRel + j]);
    for (int d = threadIdx.x; d < kExtent; d += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < kRel; ++j) acc += r[j] * bf(proj[j * kExtent + d]);
        tab[rh * kExtent + d] = tobf(acc);
    }
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 1200
extern "C" __global__ void __launch_bounds__(256) tf_ink2_rel_table_tiles(
    const uint16_t* rel, const uint16_t* proj, uint16_t* tab, int head_rows) {
    constexpr int Rows = 8, Dists = 256;
    __shared__ float taps[Rows][ink2::kRel];
    const int r0 = blockIdx.x * Rows, d = blockIdx.y * Dists + threadIdx.x;
    if (threadIdx.x < Rows * ink2::kRel) {
        const int row = r0 + threadIdx.x / ink2::kRel;
        taps[threadIdx.x / ink2::kRel][threadIdx.x % ink2::kRel] =
            row < head_rows ? ink2::bf(rel[size_t(r0) * ink2::kRel + threadIdx.x]) : 0.0f;
    }
    __syncthreads();
    float sums[Rows] = {};
#pragma unroll
    for (int j = 0; j < ink2::kRel; ++j) {
        const float w = ink2::bf(proj[j * ink2::kExtent + d]);
#pragma unroll
        for (int r = 0; r < Rows; ++r) sums[r] = __fmaf_rn(taps[r][j], w, sums[r]);
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r)
        if (r0 + r < head_rows) tab[size_t(r0 + r) * ink2::kExtent + d] = ink2::tobf(sums[r]);
}
#endif

namespace ink2 {

// A global chunk's keys fold in sub-chunks of kSub, in a block each (split) or in order in the chunk's: same bits.
constexpr int kSub = 1024;

// A part (m, l) into a running (mm, ll); a, b scale old and new sums (explicit roundings: both kernels fold alike).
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

// FP8 prefetch adapted from MiaAI-Lab's Mini patch 0011. Copyright 2026 MiaAI-Lab.
struct alignas(16) Fp8Tile {
    uint8_t k[kKeys * kDim], v[kKeys * kDim];
    float k_scale[kKeys], v_scale[kKeys];
};

__device__ __forceinline__ void prefetchFp8(Fp8Tile& tile, const uint8_t* kc, const uint8_t* vc,
                                          size_t head_base, size_t scales, size_t head_row,
                                          size_t slot0, int kt, int lo, int hi) {
    const size_t src = head_base + slot0 * kDim;
    for (int col = threadIdx.x * 16; col < kKeys * kDim; col += 128 * 16) {
        const int pos = kt + col / kDim;
        const bool live = pos >= lo && pos <= hi;
        tf_common::cp16z(tile.k + col, kc + src + col, live);
        tf_common::cp16z(tile.v + col, vc + src + col, live);
    }
    if (threadIdx.x < 2 * (kKeys / 4)) {
        const bool is_key = threadIdx.x < kKeys / 4;
        const int key = (threadIdx.x % (kKeys / 4)) * 4;
        const float* scale = reinterpret_cast<const float*>((is_key ? kc : vc) + scales);
        scale += head_row + slot0 + key;
        float* dest = (is_key ? tile.k_scale : tile.v_scale) + key;
        const int pos = kt + key;
        if (pos >= lo && pos + 3 <= hi) {
            tf_common::cp16(dest, scale);
        } else {
            for (int i = 0; i < 4; ++i) dest[i] = pos + i >= lo && pos + i <= hi ? scale[i] : 0.0f;
        }
    }
    tf_common::cp_commit();
}

// 64 (row, head) pairs of a key head over a block's keys (FOLD: a global chunk, split: a sub-chunk, else a chunk).
template <bool FOLD, bool PREFETCH = false, typename Cache>
__device__ __forceinline__ void attnTile(const uint16_t* __restrict__ q, const Cache* __restrict__ kc,
                                         const Cache* __restrict__ vc, const uint16_t* __restrict__ tab,
                                         Seg s, int m0,
                                         float* __restrict__ part_o, float2* __restrict__ part_ml, int heads,
                                         int kv_heads, int ring, int window, int chunk, int c0, int chunks,
                                         float scale, int split, uint16_t* ks, uint16_t* vs, Fp8Tile* input = nullptr) {
    static_assert(!PREFETCH || (!FOLD && sizeof(Cache) == 1));
    const int group = heads / kv_heads;
    const int total = s.n * group;
    const int m_last = min(m0 + 63, total - 1);
    const int tile_hi = s.p0 + m_last / group;
    const int tile_lo = window > 0 ? max(0, s.p0 + m0 / group - window + 1) : 0;
    const int subs = chunk / kSub;
    const int kvh = blockIdx.y;
    // sliding layers count chunks from the tile's first key and store them from each row's first chunk
    int c, sub = 0;
    if (split) {
        c = c0 + static_cast<int>(blockIdx.z) / subs;
        sub = static_cast<int>(blockIdx.z) % subs;
    } else {
        c = (window > 0 ? tile_lo / chunk : c0) + static_cast<int>(blockIdx.z);
    }
    const int b_lo = c * chunk + sub * kSub, b_hi = b_lo + (split ? kSub : chunk) - 1;
    if (b_lo > tile_hi || b_hi < tile_lo) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const bool busy = m0 + warp * 16 < total;  // a warp past the tile's pairs only loads keys
    int mr[2], pos[2], lo[2];
    bool ok[2];
    size_t prow[2];
    uint32_t qa[8][4];
    for (int i = 0; i < 2; ++i) {
        mr[i] = m0 + warp * 16 + g + i * 8;
        ok[i] = mr[i] < total;
        const int lr = ok[i] ? mr[i] / group : 0;
        pos[i] = ok[i] ? s.p0 + lr : -1;
        lo[i] = window > 0 ? max(0, pos[i] - window + 1) : 0;
        prow[i] = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + (ok[i] ? mr[i] % group : 0);
    }
    for (int k = 0; k < 8; ++k) {
        for (int i = 0; i < 2; ++i) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(q + prow[i] * kDim + 16 * k + 2 * t);
            qa[k][i] = ok[i] ? src[0] : 0u;
            qa[k][i + 2] = ok[i] ? src[4] : 0u;
        }
    }
    float acc[16][4];
    float m[2], l[2];
    float O[FOLD ? 16 : 1][4];
    float M[2] = {-INFINITY, -INFINITY}, L[2] = {0.0f, 0.0f};
    if (FOLD)
        for (int n = 0; n < 16; ++n) O[n][0] = O[n][1] = O[n][2] = O[n][3] = 0.0f;
    const size_t head_row = static_cast<size_t>(kvh) * ring;
    const size_t head_base = s.offset() + head_row * kDim;
    const size_t scales = s.offset() + static_cast<size_t>(kv_heads) * ring * kDim;
    const int step = FOLD ? kSub : b_hi - b_lo + 1;
    for (int s_lo = b_lo; s_lo <= b_hi && s_lo <= tile_hi; s_lo += step) {
        const int s_hi = s_lo + step - 1;
        for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
        m[0] = m[1] = -INFINITY;
        l[0] = l[1] = 0.0f;
        const int k_lo = max(s_lo, tile_lo), k_hi = min(s_hi, tile_hi);
        const int first = k_lo & ~(kKeys - 1);
        if constexpr (PREFETCH)
            prefetchFp8(*input, kc, vc, head_base, scales, head_row, s.physical(first, ring), first, k_lo, k_hi);
        for (int kt = first; kt <= k_hi; kt += kKeys) {
            if constexpr (PREFETCH) tf_common::cp_wait<0>();
            __syncthreads();
            // Both rings and pages are multiples of kKeys, so an aligned tile stays contiguous.
            const size_t slot0 = PREFETCH ? 0 : s.physical(kt, ring);
            for (int e = threadIdx.x; e < kKeys * (kDim / 8); e += 128) {
                const int key = e >> 4, col = (e & 15) * 8;
                const int kp = kt + key;
                uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
                if constexpr (PREFETCH) {
                    kv = tf_kv_fp8::bf16x8(input->k + key * kDim + col, input->k_scale[key]);
                    vv = tf_kv_fp8::bf16x8(input->v + key * kDim + col, input->v_scale[key]);
                } else if (kp >= k_lo && kp <= k_hi) {
                    const size_t at = head_base + (slot0 + key) * kDim + col;
                    if constexpr (sizeof(Cache) == 1) {
                        const size_t row = head_row + slot0 + key;
                        kv = tf_kv_fp8::bf16x8(kc + at, reinterpret_cast<const float*>(kc + scales)[row]);
                        vv = tf_kv_fp8::bf16x8(vc + at, reinterpret_cast<const float*>(vc + scales)[row]);
                    } else {
                        kv = *reinterpret_cast<const uint4*>(kc + at);
                        vv = *reinterpret_cast<const uint4*>(vc + at);
                    }
                }
                *reinterpret_cast<uint4*>(ks + key * kPad + col) = kv;
                *reinterpret_cast<uint4*>(vs + key * kPad + col) = vv;
            }
            __syncthreads();
            if constexpr (PREFETCH) {
                // The current FP8 tile is fully expanded. Reuse its staging bytes while the BF16 MMAs run.
                if (kt + kKeys <= k_hi)
                    prefetchFp8(*input, kc, vc, head_base, scales, head_row, s.physical(kt + kKeys, ring),
                                kt + kKeys, k_lo, k_hi);
            }
            if (!busy) continue;
            float sc[8][4];
            for (int j = 0; j < 8; ++j) {
                sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
                const uint16_t* krow = ks + (8 * j + g) * kPad + 2 * t;
                for (int k = 0; k < 8; ++k) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(krow + 16 * k);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(krow + 16 * k + 8);
                    qmm_frag::mma(sc[j], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b0, b1);
                }
            }
            float mx[2] = {-INFINITY, -INFINITY};
            for (int j = 0; j < 8; ++j) {
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    const int kp = kt + 8 * j + 2 * t + (e & 1);
                    const bool live = ok[i] && kp >= lo[i] && kp <= pos[i] && kp >= s_lo && kp <= s_hi;
                    const int d = pos[i] - kp;
                    const float bias = live && d < kExtent ? bf(tab[prow[i] * kExtent + d]) : 0.0f;
                    sc[j][e] = live ? (sc[j][e] * scale + bias) * kLog2e : -INFINITY;
                    mx[i] = fmaxf(mx[i], sc[j][e]);
                }
            }
            float alpha[2], mu[2];
            for (int i = 0; i < 2; ++i) {
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
                const float mn = fmaxf(m[i], mx[i]);
                mu[i] = mn == -INFINITY ? 0.0f : mn;
                alpha[i] = exp2f(m[i] - mu[i]);
                m[i] = mn;
                l[i] *= alpha[i];
            }
            uint16_t p[8][4];
            for (int j = 0; j < 8; ++j) {
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    p[j][e] = tobf(exp2f(sc[j][e] - mu[i]));
                    l[i] += bf(p[j][e]);
                }
            }
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= alpha[0];
                acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1];
                acc[n][3] *= alpha[1];
            }
            for (int u = 0; u < 4; ++u) {
                const uint32_t a0 = pack(p[2 * u][0], p[2 * u][1]), a1 = pack(p[2 * u][2], p[2 * u][3]);
                const uint32_t a2 = pack(p[2 * u + 1][0], p[2 * u + 1][1]);
                const uint32_t a3 = pack(p[2 * u + 1][2], p[2 * u + 1][3]);
                const uint16_t* v0 = vs + (16 * u + 2 * t) * kPad + g;
                for (int n = 0; n < 16; ++n) {
                    const uint16_t* vp = v0 + 8 * n;
                    const uint32_t b0 = pack(vp[0], vp[kPad]);
                    const uint32_t b1 = pack(vp[8 * kPad], vp[9 * kPad]);
                    qmm_frag::mma(acc[n], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        for (int i = 0; i < 2; ++i) {
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
            l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        }
        if (FOLD) {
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
    for (int i = 0; i < 2; ++i) {
        // a chunk outside the row's keys stores nothing: its slot is a neighbour (row, head)'s (kernels.partialSlot)
        if (!ok[i] || c < lo[i] / chunk || c > pos[i] / chunk || b_lo > pos[i]) continue;
        const size_t at = split ? prow[i] * chunks + (c - c0) * subs + sub
                                : prow[i] * chunks + (c - (window > 0 ? lo[i] / chunk : c0));
        if (t == 0) part_ml[at] = FOLD ? make_float2(M[i], L[i]) : make_float2(m[i], l[i]);
        float* o = part_o + at * kDim + 2 * t;
        for (int n = 0; n < 16; ++n) {
            const float x = FOLD ? O[FOLD ? n : 0][2 * i] : acc[n][2 * i];
            const float y = FOLD ? O[FOLD ? n : 0][2 * i + 1] : acc[n][2 * i + 1];
            *reinterpret_cast<float2*>(o + 8 * n) = make_float2(x, y);
        }
    }
}

template <bool IsKey>
__device__ __forceinline__ void prefetchFp8Half(Fp8Tile& tile, const uint8_t* cache, size_t head_base,
                                                size_t scales, size_t head_row, size_t slot0, int kt,
                                                int lo, int hi) {
    const size_t src = head_base + slot0 * kDim;
    uint8_t* dst = IsKey ? tile.k : tile.v;
    for (int col = threadIdx.x * 16; col < kKeys * kDim; col += 128 * 16) {
        const int pos = kt + col / kDim;
        const bool live = pos >= lo && pos <= hi;
        tf_common::cp16z(dst + col, cache + src + col, live);
    }
    if (threadIdx.x < kKeys / 4) {
        const int key = threadIdx.x * 4;
        const float* scale = reinterpret_cast<const float*>(cache + scales) + head_row + slot0 + key;
        float* dest = (IsKey ? tile.k_scale : tile.v_scale) + key;
        const int pos = kt + key;
        if (pos >= lo && pos + 3 <= hi) {
            tf_common::cp16(dest, scale);
        } else {
            for (int i = 0; i < 4; ++i) dest[i] = pos + i >= lo && pos + i <= hi ? scale[i] : 0.0f;
        }
    }
    tf_common::cp_commit();
}

// 2x-occupancy split-K/V FP8 attention: aliases ks/vs into one kv_buf and overlaps K/V cp.async with MMAs.
__device__ __forceinline__ void attnTileSplitFp8(
    const uint16_t* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const uint16_t* __restrict__ tab, Seg s, int m0, float* __restrict__ part_o,
    float2* __restrict__ part_ml, int heads, int kv_heads, int ring, int window, int chunk, int c0,
    int chunks, float scale, int split, uint16_t* kv_buf, Fp8Tile* input) {
    const int group = heads / kv_heads;
    const int total = s.n * group;
    const int m_last = min(m0 + 63, total - 1);
    const int tile_hi = s.p0 + m_last / group;
    const int tile_lo = window > 0 ? max(0, s.p0 + m0 / group - window + 1) : 0;
    const int subs = chunk / kSub;
    int c, sub = 0;
    if (split) {
        c = c0 + static_cast<int>(blockIdx.z) / subs;
        sub = static_cast<int>(blockIdx.z) % subs;
    } else {
        c = (window > 0 ? tile_lo / chunk : c0) + static_cast<int>(blockIdx.z);
    }
    const int b_lo = c * chunk + sub * kSub, b_hi = b_lo + (split ? kSub : chunk) - 1;
    if (b_lo > tile_hi || b_hi < tile_lo) return;
    const int kvh = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const bool busy = m0 + warp * 16 < total;
    int mr[2], pos[2], lo[2];
    bool ok[2];
    size_t prow[2];
    uint32_t qa[8][4];
    for (int i = 0; i < 2; ++i) {
        mr[i] = m0 + warp * 16 + g + i * 8;
        ok[i] = mr[i] < total;
        const int lr = ok[i] ? mr[i] / group : 0;
        pos[i] = ok[i] ? s.p0 + lr : -1;
        lo[i] = window > 0 ? max(0, pos[i] - window + 1) : 0;
        prow[i] = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + (ok[i] ? mr[i] % group : 0);
    }
    for (int k = 0; k < 8; ++k) {
        for (int i = 0; i < 2; ++i) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(q + prow[i] * kDim + 16 * k + 2 * t);
            qa[k][i] = ok[i] ? src[0] : 0u;
            qa[k][i + 2] = ok[i] ? src[4] : 0u;
        }
    }
    float acc[16][4];
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};
    const size_t head_row = static_cast<size_t>(kvh) * ring;
    const size_t head_base = s.offset() + head_row * kDim;
    const size_t scales = s.offset() + static_cast<size_t>(kv_heads) * ring * kDim;
    const int s_lo = b_lo, s_hi = b_hi;
    const int k_lo = max(s_lo, tile_lo), k_hi = min(s_hi, tile_hi);
    const int first = k_lo & ~(kKeys - 1);
    if (first <= k_hi) {
        const size_t slot0 = s.physical(first, ring);
        prefetchFp8Half<true>(*input, kc, head_base, scales, head_row, slot0, first, k_lo, k_hi);
        prefetchFp8Half<false>(*input, vc, head_base, scales, head_row, slot0, first, k_lo, k_hi);
    }
    for (int kt = first; kt <= k_hi; kt += kKeys) {
        const bool has_next = kt + kKeys <= k_hi;
        const size_t next_slot = has_next ? s.physical(kt + kKeys, ring) : 0;
        tf_common::cp_wait<1>();
        __syncthreads();
        for (int e = threadIdx.x; e < kKeys * (kDim / 8); e += 128) {
            const int key = e >> 4, col = (e & 15) * 8;
            const uint4 kv = tf_kv_fp8::bf16x8(input->k + key * kDim + col, input->k_scale[key]);
            *reinterpret_cast<uint4*>(kv_buf + key * kPad + col) = kv;
        }
        __syncthreads();
        if (has_next)
            prefetchFp8Half<true>(*input, kc, head_base, scales, head_row, next_slot, kt + kKeys, k_lo, k_hi);
        float alpha[2];
        uint32_t pp[4][4];
        if (busy) {
            float sc[8][4];
            for (int j = 0; j < 8; ++j) {
                sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
                const uint16_t* krow = kv_buf + (8 * j + g) * kPad + 2 * t;
                for (int k = 0; k < 8; ++k) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(krow + 16 * k);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(krow + 16 * k + 8);
                    qmm_frag::mma(sc[j], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b0, b1);
                }
            }
            float mx[2] = {-INFINITY, -INFINITY};
            for (int j = 0; j < 8; ++j) {
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    const int kp = kt + 8 * j + 2 * t + (e & 1);
                    const bool live = ok[i] && kp >= lo[i] && kp <= pos[i] && kp >= s_lo && kp <= s_hi;
                    const int d = pos[i] - kp;
                    const float bias = live && d < kExtent ? bf(tab[prow[i] * kExtent + d]) : 0.0f;
                    sc[j][e] = live ? (sc[j][e] * scale + bias) * kLog2e : -INFINITY;
                    mx[i] = fmaxf(mx[i], sc[j][e]);
                }
            }
            float mu[2];
            for (int i = 0; i < 2; ++i) {
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
                const float mn = fmaxf(m[i], mx[i]);
                mu[i] = mn == -INFINITY ? 0.0f : mn;
                alpha[i] = exp2f(m[i] - mu[i]);
                m[i] = mn;
                l[i] *= alpha[i];
            }
            uint16_t p[8][4];
            for (int j = 0; j < 8; ++j) {
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    p[j][e] = tobf(exp2f(sc[j][e] - mu[i]));
                    l[i] += bf(p[j][e]);
                }
            }
            for (int u = 0; u < 4; ++u) {
                pp[u][0] = pack(p[2 * u][0], p[2 * u][1]);
                pp[u][1] = pack(p[2 * u][2], p[2 * u][3]);
                pp[u][2] = pack(p[2 * u + 1][0], p[2 * u + 1][1]);
                pp[u][3] = pack(p[2 * u + 1][2], p[2 * u + 1][3]);
            }
        }
        if (has_next) tf_common::cp_wait<1>(); else tf_common::cp_wait<0>();
        __syncthreads();
        for (int e = threadIdx.x; e < kKeys * (kDim / 8); e += 128) {
            const int key = e >> 4, col = (e & 15) * 8;
            const uint4 vv = tf_kv_fp8::bf16x8(input->v + key * kDim + col, input->v_scale[key]);
            *reinterpret_cast<uint4*>(kv_buf + key * kPad + col) = vv;
        }
        __syncthreads();
        if (has_next)
            prefetchFp8Half<false>(*input, vc, head_base, scales, head_row, next_slot, kt + kKeys, k_lo, k_hi);
        if (busy) {
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= alpha[0];
                acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1];
                acc[n][3] *= alpha[1];
            }
            for (int u = 0; u < 4; ++u) {
                const uint16_t* v0 = kv_buf + (16 * u + 2 * t) * kPad + g;
                for (int n = 0; n < 16; ++n) {
                    const uint16_t* vp = v0 + 8 * n;
                    const uint32_t b0 = pack(vp[0], vp[kPad]);
                    const uint32_t b1 = pack(vp[8 * kPad], vp[9 * kPad]);
                    qmm_frag::mma(acc[n], pp[u][0], pp[u][1], pp[u][2], pp[u][3], b0, b1);
                }
            }
        }
    }
    if (!busy) return;
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
    }
    for (int i = 0; i < 2; ++i) {
        if (!ok[i] || c < lo[i] / chunk || c > pos[i] / chunk || b_lo > pos[i]) continue;
        const size_t at = split ? prow[i] * chunks + (c - c0) * subs + sub
                                : prow[i] * chunks + (c - (window > 0 ? lo[i] / chunk : c0));
        if (t == 0) part_ml[at] = make_float2(m[i], l[i]);
        float* o = part_o + at * kDim + 2 * t;
        for (int n = 0; n < 16; ++n)
            *reinterpret_cast<float2*>(o + 8 * n) = make_float2(acc[n][2 * i], acc[n][2 * i + 1]);
    }
}

}  // namespace ink2

// Sliding layers (a chunk a block) and split global calls (a sub-chunk a block, `chunks` partials a row and head).
extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_attn(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
                 const uint16_t* __restrict__ tab, const Seg* __restrict__ segs, const int2* __restrict__ tiles,
                 float* __restrict__ part_o, float2* __restrict__ part_ml, int heads, int kv_heads, int ring,
                 int window, int chunk, int c0, int chunks, float scale, int split) {
    using namespace ink2;
    __shared__ __align__(16) uint16_t ks[kKeys * kPad];
    __shared__ __align__(16) uint16_t vs[kKeys * kPad];
    attnTile<false>(q, kc, vc, tab, segs[tiles[blockIdx.x].x], tiles[blockIdx.x].y, part_o, part_ml, heads, kv_heads, ring, window, chunk, c0, chunks,
                    scale, split, ks, vs);
}

// Global layers a chunk a block, its sub-chunks folded in order (prompt calls: no partial a sub-chunk).
extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_attn_fold(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                      const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab, const Seg* __restrict__ segs,
                      const int2* __restrict__ tiles, float* __restrict__ part_o, float2* __restrict__ part_ml,
                      int heads, int kv_heads, int ring, int chunk, int c0, int chunks, float scale) {
    using namespace ink2;
    __shared__ __align__(16) uint16_t ks[kKeys * kPad];
    __shared__ __align__(16) uint16_t vs[kKeys * kPad];
    attnTile<true>(q, kc, vc, tab, segs[tiles[blockIdx.x].x], tiles[blockIdx.x].y, part_o, part_ml, heads, kv_heads, ring, 0, chunk, c0, chunks, scale,
                   0, ks, vs);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_attn_fp8(const uint16_t* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                 const uint16_t* __restrict__ tab, const Seg* __restrict__ segs, const int2* __restrict__ tiles,
                 float* __restrict__ part_o, float2* __restrict__ part_ml, int heads, int kv_heads, int ring,
                 int window, int chunk, int c0, int chunks, float scale, int split) {
    using namespace ink2;
    __shared__ __align__(16) uint16_t ks[kKeys * kPad];
    __shared__ __align__(16) uint16_t vs[kKeys * kPad];
    attnTile<false>(q, kc, vc, tab, segs[tiles[blockIdx.x].x], tiles[blockIdx.x].y, part_o, part_ml, heads, kv_heads, ring, window, chunk, c0, chunks,
                    scale, split, ks, vs);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_attn_fp8_prefetch(const uint16_t* __restrict__ q, const uint8_t* __restrict__ kc,
                            const uint8_t* __restrict__ vc, const uint16_t* __restrict__ tab,
                            const Seg* __restrict__ segs, const int2* __restrict__ tiles, float* __restrict__ part_o,
                            float2* __restrict__ part_ml, int heads, int kv_heads, int ring, int window,
                            int chunk, int c0, int chunks, float scale, int split) {
    using namespace ink2;
    extern __shared__ __align__(16) uint16_t scratch[];
    uint16_t* ks = scratch;
    uint16_t* vs = ks + kKeys * kPad;
    auto* stage = reinterpret_cast<Fp8Tile*>(vs + kKeys * kPad);
    attnTile<false, true>(q, kc, vc, tab, segs[tiles[blockIdx.x].x], tiles[blockIdx.x].y, part_o, part_ml, heads, kv_heads, ring, window, chunk, c0,
                         chunks, scale, split, ks, vs, stage);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_attn_fold_fp8(const uint16_t* __restrict__ q, const uint8_t* __restrict__ kc,
                      const uint8_t* __restrict__ vc, const uint16_t* __restrict__ tab, const Seg* __restrict__ segs,
                      const int2* __restrict__ tiles, float* __restrict__ part_o, float2* __restrict__ part_ml,
                      int heads, int kv_heads, int ring, int chunk, int c0, int chunks, float scale) {
    using namespace ink2;
    __shared__ __align__(16) uint16_t ks[kKeys * kPad];
    __shared__ __align__(16) uint16_t vs[kKeys * kPad];
    attnTile<true>(q, kc, vc, tab, segs[tiles[blockIdx.x].x], tiles[blockIdx.x].y, part_o, part_ml, heads, kv_heads, ring, 0, chunk, c0, chunks, scale,
                   0, ks, vs);
}

// Per (row, head): its chunks folded in order (subs > 1: each from its sub-chunks first), the sink, then the gate.
extern "C" __global__ void tf_ink2_merge(const float* __restrict__ part_o, const float2* __restrict__ part_ml,
                                         const uint16_t* __restrict__ sink, const uint16_t* __restrict__ gate,
                                         const int* __restrict__ rpos, uint16_t* __restrict__ out, int heads,
                                         int window, int chunk, int c0, int chunks, int subs) {
    using namespace ink2;
    const size_t rh = blockIdx.x;
    const int row = static_cast<int>(rh / heads), d = threadIdx.x;
    const int pos = rpos[row];
    const int lo = window > 0 ? max(0, pos - window + 1) : 0;
    float mm = -INFINITY, ll = 0.0f, o = 0.0f;
    for (int c = lo / chunk; c <= pos / chunk; ++c) {
        float2 ml;
        float po;
        if (subs > 1) {
            float M = -INFINITY, L = 0.0f, O = 0.0f;
            const int last = min(subs - 1, (pos - c * chunk) / kSub);
            for (int u = 0; u <= last; ++u) {
                const size_t at = rh * chunks + (c - c0) * subs + u;
                const float2 sm = part_ml[at];
                float a, b;
                fold(M, L, sm.x, sm.y, a, b);
                O = scaled(O, a, part_o[at * kDim + d], b);
            }
            ml = make_float2(M, L);
            po = O;
        } else {
            const size_t at = rh * chunks + (c - (window > 0 ? lo / chunk : c0));
            ml = part_ml[at];
            po = part_o[at * kDim + d];
        }
        const float mn = fmaxf(mm, ml.x);
        const float a = exp2f(mm - mn), b = exp2f(ml.x - mn);
        ll = ll * a + ml.y * b;
        o = o * a + po * b;
        mm = mn;
    }
    const float sk = bf(sink[rh]) * kLog2e;
    const float mf = fmaxf(mm, sk);
    const float a = exp2f(mm - mf);
    const float y = o * a / (ll * a + exp2f(sk - mf));
    const float gv = bf(gate[rh * kDim + d]);
    out[rh * kDim + d] = tobf(y * (1.0f / (1.0f + expf(-gv))));
}

extern "C" __global__ void __launch_bounds__(128, 2)
    tf_ink2_attn_fp8_split(const uint16_t* __restrict__ q, const uint8_t* __restrict__ kc,
                           const uint8_t* __restrict__ vc, const uint16_t* __restrict__ tab,
                           const Seg* __restrict__ segs, const int2* __restrict__ tiles, float* __restrict__ part_o,
                           float2* __restrict__ part_ml, int heads, int kv_heads, int ring, int window,
                           int chunk, int c0, int chunks, float scale, int split) {
    using namespace ink2;
    extern __shared__ __align__(16) uint16_t scratch[];
    uint16_t* kv_buf = scratch;
    auto* stage = reinterpret_cast<Fp8Tile*>(kv_buf + kKeys * kPad);
    attnTileSplitFp8(q, kc, vc, tab, segs[tiles[blockIdx.x].x], tiles[blockIdx.x].y, part_o, part_ml, heads, kv_heads, ring, window, chunk, c0,
                     chunks, scale, split, kv_buf, stage);
}

#include "decode_attention.cuh"
