// The grouped EXL3 experts' projection (tf_exl3_grouped_*), shared with the contract's baseline and planted faults.

// FP16 folding: ExLlamaV3 b66aafc, hgemm_f16acc.cu, turboderp, MIT.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "exl3_decode.cuh"

namespace tf_exl3 {

static __device__ unsigned int f16acc_peak = 0;

// One projection's grouped arguments; the fields must stay in launch.zig add order.
struct GroupedArgs {
    const half* x0; // fp16 [P, K], the rotated gate (or down) inputs
    const half* x1; // fp16 [P, K], the rotated up inputs
    const long long* tp0; // int64 [E], one trellis pointer per expert
    const long long* tp1;
    const int* k2_0; // int32 [E], half-bits a value
    const int* k2_1;
    const int* uids; // int32 [nexp_max], distinct routed experts in id order
    const int* ucount; // int32 [1]
    const int* members; // int32 [nexp_max, maxm], row * 32 + slot, -1 after the last member
    float* z; // fp32 partials, [(mat * sk + split) * P + p] * N + col
    int k, n, p, sk, maxm, slots, nexp_max, mats, ns, standard, skip;
};

// How a warp reads its k tiles: main's loop, or a tile ahead (sm_120 up); SKIP and STALE are the contract's faults.
enum Load : int { PLAIN = 0, AHEAD = 1, SKIP = 2, STALE = 3, VECTOR = 4 };

// One warp's k tiles [kt0, kt0 + nkt) of an expert matrix for MT 16-member tiles: per-lane loads, the shared decode.
template <int CB, int K2, int NT, int LOAD, int MT = 1, int FLUSH = 0, bool STATS = false>
__device__ __forceinline__ void warp_tiles(const uint32_t* T, int ntiles, int kt0, int nkt, int nt0,
                                           const half* (&x0)[MT], const half* (&x1)[MT],
                                           const int (&r0)[MT], const int (&r1)[MT], int lane,
                                           float (&acc)[MT][NT][2][4], float& peak) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>();
    bool ok0[MT], ok1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        ok0[m] = r0[m] >= 0;
        ok1[m] = r1[m] >= 0;
    }
    uint32_t hacc[MT][NT][2][2] = {};
    const size_t kstride = (size_t)ntiles * TW;
    const uint32_t* tb = T + (size_t)kt0 * kstride + (size_t)nt0 * TW;
    uint32_t nx[NT][LW];  // the next tile's words, in flight while this one decodes
    if (LOAD != PLAIN && nkt > 0)
#pragma unroll
        for (int j = 0; j < NT; ++j) ldg_lane_words<K2>(tb + j * TW, lane, nx[j]);
    for (int i = 0; i < nkt; ++i) {
        uint32_t w[NT][LW];
        if constexpr (LOAD == PLAIN) {
            const uint32_t* t0 = T + (size_t)(kt0 + i) * kstride + (size_t)nt0 * TW;
#pragma unroll
            for (int j = 0; j < NT; ++j) ldg_lane_words<K2>(t0 + j * TW, lane, w[j]);
        } else {
#pragma unroll
            for (int j = 0; j < NT; ++j)
#pragma unroll
                for (int l = 0; l < LW; ++l) w[j][l] = nx[j][l];
            const int next = LOAD == SKIP ? (i + 2) % nkt : i + 1;  // SKIP: tile i + 2, in the warp's range
            const int last = LOAD == STALE ? nkt - 1 : nkt;  // STALE: the last tile decodes the one before's words
            if (i + 1 < last)
#pragma unroll
                for (int j = 0; j < NT; ++j) ldg_lane_words<K2>(tb + (size_t)next * kstride + j * TW, lane, nx[j]);
        }
        const int k = (kt0 + i) * 16;
        uint32_t a[MT][4];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            a[m][0] = ok0[m] ? *reinterpret_cast<const uint32_t*>(x0[m] + k) : 0u;
            a[m][1] = ok1[m] ? *reinterpret_cast<const uint32_t*>(x1[m] + k) : 0u;
            a[m][2] = ok0[m] ? *reinterpret_cast<const uint32_t*>(x0[m] + k + 8) : 0u;
            a[m][3] = ok1[m] ? *reinterpret_cast<const uint32_t*>(x1[m] + k + 8) : 0u;
        }
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            uint32_t b0[2], b1[2];
            decode_lane<K2, CB>(w[j], lane, b0, b1);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if constexpr (FLUSH == 0) {
                    mma16816(acc[m][j][0], a[m], b0);
                    mma16816(acc[m][j][1], a[m], b1);
                } else {
                    const uint32_t* b[2] = {b0, b1};
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        auto& d = hacc[m][j][h];
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                                     "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                                     : "+r"(d[0]), "+r"(d[1])
                                     : "r"(a[m][0]), "r"(a[m][1]), "r"(a[m][2]), "r"(a[m][3]),
                                       "r"(b[h][0]), "r"(b[h][1]));
                        if constexpr (STATS) {
                            const float2 v0 = __half22float2(*reinterpret_cast<half2*>(&d[0]));
                            const float2 v1 = __half22float2(*reinterpret_cast<half2*>(&d[1]));
                            const float v[4] = {v0.x, v0.y, v1.x, v1.y};
#pragma unroll
                            for (int c = 0; c < 4; ++c)
                                peak = isnan(v[c]) ? INFINITY : fmaxf(peak, fabsf(v[c]));
                        }
                        if ((i + 1) % FLUSH == 0 || i + 1 == nkt) {
                            const float2 lo = __half22float2(*reinterpret_cast<half2*>(&d[0]));
                            const float2 hi = __half22float2(*reinterpret_cast<half2*>(&d[1]));
                            acc[m][j][h][0] += lo.x; acc[m][j][h][1] += lo.y;
                            acc[m][j][h][2] += hi.x; acc[m][j][h][3] += hi.y;
                            d[0] = d[1] = 0;
                        }
                    }
                }
            }
        }
    }
}

// x3ld's coalesced loads, two K steps in flight through warp-local staging.
template <int K2, int NT>
struct WarpTrellis {
    static constexpr int TW = tile_words<K2>(), LW = lane_words<K2>(), PD = 2;
    static constexpr int Vecs = (NT * TW + 127) / 128;
    uint4 ring[PD][Vecs];
    const uint32_t* tile;
    size_t stride;
    uint32_t* stage;
    int lane;

    __device__ __forceinline__ void issue(int d, int k) {
#pragma unroll
        for (int v = 0; v < Vecs; ++v) {
            const int off = v * 128 + lane * 4;
            if (off < NT * TW)
                ring[d][v] = tf_common::ld_nc(reinterpret_cast<const uint4*>(tile + k * stride + off));
        }
    }

    __device__ __forceinline__ void stage_step(int d, int k, int nkt) {
        __syncwarp();
#pragma unroll
        for (int v = 0; v < Vecs; ++v) {
            const int off = v * 128 + lane * 4;
            if (off < NT * TW) *reinterpret_cast<uint4*>(stage + off) = ring[d][v];
        }
        if (k + PD < nkt) issue(d, k + PD);
        __syncwarp();
    }

    __device__ __forceinline__ void gather(int d, int k, int nkt, uint32_t (&words)[NT][LW]) {
        stage_step(d, k, nkt);
        int word, offset;
        lane_start<K2>(lane, word, offset);
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int l = 0; l < LW; ++l) words[j][l] = stage[j * TW + (word + l) % TW];
    }

    __device__ __forceinline__ void begin(int nkt) {
#pragma unroll
        for (int d = 0; d < PD; ++d) if (d < nkt) issue(d, d);
        qmm_frag::grid_wait();
    }
};

template <int K2, int NT, int MT>
__device__ __forceinline__ void vector_tiles(const uint32_t* T, int ntiles, int kt0, int nkt, int nt0,
        const half* (&x0)[MT], const half* (&x1)[MT], const int (&r0)[MT], const int (&r1)[MT],
        int lane, uint32_t* stage, float (&acc)[MT][NT][2][4], int activation_kt0 = 0) {
    using Trellis = WarpTrellis<K2, NT>;
    constexpr int TW = Trellis::TW, LW = Trellis::LW;
    Trellis weights{ {}, T + (static_cast<size_t>(kt0) * ntiles + nt0) * TW,
                     static_cast<size_t>(ntiles) * TW, stage, lane };
    weights.begin(nkt);
    for (int base = 0; base < nkt; base += Trellis::PD) {
#pragma unroll
        for (int d = 0; d < Trellis::PD; ++d) {
            const int step = base + d;
            if (step >= nkt) break;
            if constexpr (K2 == 8) {
                weights.stage_step(d, step, nkt);
                const int k = (kt0 + step - activation_kt0) * 16;
                uint32_t a[MT][4];
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    a[m][0] = r0[m] >= 0 ? *reinterpret_cast<const uint32_t*>(x0[m] + k) : 0u;
                    a[m][1] = r1[m] >= 0 ? *reinterpret_cast<const uint32_t*>(x1[m] + k) : 0u;
                    a[m][2] = r0[m] >= 0 ? *reinterpret_cast<const uint32_t*>(x0[m] + k + 8) : 0u;
                    a[m][3] = r1[m] >= 0 ? *reinterpret_cast<const uint32_t*>(x1[m] + k + 8) : 0u;
                }
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    // For K2 == 8, lane L needs words [(L + 31) & 31, L]: read stage[lane] once and shuffle prev lane.
                    const uint32_t w1 = stage[j * 32 + lane];
                    const uint32_t w0 = __shfl_sync(0xffffffffu, w1, (lane + 31) & 31);
                    const uint32_t w[2] = {w0, w1};
                    uint32_t b0[2], b1[2];
                    decode_lane<8, CB_MUL1>(w, lane, b0, b1);
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        mma16816(acc[m][j][0], a[m], b0);
                        mma16816(acc[m][j][1], a[m], b1);
                    }
                }
            } else {
                uint32_t words[NT][LW];
                weights.gather(d, step, nkt, words);
                const int k = (kt0 + step - activation_kt0) * 16;
                uint32_t a[MT][4];
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    a[m][0] = r0[m] >= 0 ? *reinterpret_cast<const uint32_t*>(x0[m] + k) : 0u;
                    a[m][1] = r1[m] >= 0 ? *reinterpret_cast<const uint32_t*>(x1[m] + k) : 0u;
                    a[m][2] = r0[m] >= 0 ? *reinterpret_cast<const uint32_t*>(x0[m] + k + 8) : 0u;
                    a[m][3] = r1[m] >= 0 ? *reinterpret_cast<const uint32_t*>(x1[m] + k + 8) : 0u;
                }
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    uint32_t b0[2], b1[2];
                    decode_lane<K2, CB_MUL1>(words[j], lane, b0, b1);
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        mma16816(acc[m][j][0], a[m], b0);
                        mma16816(acc[m][j][1], a[m], b1);
                    }
                }
            }
        }
    }
}

// Program (expert u, n block, split, member tile): 16 MT members times W_q over the split's K range, in warp order.
template <int CB, int NT, int W, int LOAD, int MT = 1, int FLUSH = 0, bool STATS = false, int FixedK2 = 0>
__device__ __forceinline__ void grouped_body(const GroupedArgs a, int u, int nblock, int zz) {
    if (u >= a.ucount[0]) return;
    constexpr int M = 16 * MT;  // members a program
    const int TILES = (a.maxm + M - 1) / M;
    const int mtile = zz % TILES;
    const int split = (zz / TILES) % a.sk;
    const int mat = zz / TILES / a.sk;
    const half* X = mat ? a.x1 : a.x0;
    const int e = a.standard ? a.uids[3 * u] : a.uids[u];
    if (a.standard && e == a.skip) return;
    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? a.tp1[e] : a.tp0[e]);
    const int k2 = mat ? a.k2_1[e] : a.k2_0[e];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int NTILES = a.ns > 0 ? a.ns : (a.n >> 4); // row stride of the trellis, in tiles

    __shared__ int rows_sh[M];
    if (threadIdx.x < M) {
        const int m = mtile * M + threadIdx.x;
        const int count = a.standard ? a.uids[3 * u + 2] : a.maxm;
        const int first = a.standard ? a.uids[3 * u + 1] : u * a.maxm;
        const int code = m < count ? a.members[first + m] : -1;
        rows_sh[threadIdx.x] = a.standard ? code : (code >= 0 ? (code >> 5) * a.slots + (code & 31) : -1);
    }
    __syncthreads();
    if (rows_sh[0] < 0) return; // members come first, so this tile is empty
    int r0[MT], r1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        r0[m] = rows_sh[16 * m + g];
        r1[m] = rows_sh[16 * m + g + 8];
    }
    const half* x0[MT];
    const half* x1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        x0[m] = X + (size_t)(r0[m] < 0 ? 0 : r0[m]) * a.k + 2 * t;
        x1[m] = X + (size_t)(r1[m] < 0 ? 0 : r1[m]) * a.k + 2 * t;
    }
    const int per_warp = (a.k >> 4) / a.sk / W;
    const int kt0 = split * (per_warp * W) + warp * per_warp;
    const int nt0 = nblock * NT;

    float acc[MT][NT][2][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[m][i][h][c] = 0.f;

    float peak = 0.f;
    static_assert(NT % 2 == 0, "even NT");
    constexpr int HALF_NT = NT / 2, HALF_COLS = HALF_NT * 16;
    __shared__ __align__(16) union {
        uint32_t stages[W][NT * tile_words<8>()];
        float red[W][M][HALF_COLS + 4];
    } sh;
    if constexpr (LOAD == VECTOR) {
        uint32_t* stage = sh.stages[warp];
        if constexpr (FixedK2 != 0) {
            if (k2 != FixedK2) __trap();
            vector_tiles<FixedK2, NT, MT>(T, NTILES, kt0, per_warp, nt0, x0, x1, r0, r1, lane, stage, acc);
        } else {
            switch (k2) {
                case 6: vector_tiles<6, NT, MT>(T, NTILES, kt0, per_warp, nt0, x0, x1, r0, r1, lane, stage, acc); break;
                case 7: vector_tiles<7, NT, MT>(T, NTILES, kt0, per_warp, nt0, x0, x1, r0, r1, lane, stage, acc); break;
                case 8: vector_tiles<8, NT, MT>(T, NTILES, kt0, per_warp, nt0, x0, x1, r0, r1, lane, stage, acc); break;
                default: __trap();
            }
        }
    } else {
        switch (k2) {
#define TF_EXL3X_CASE(K2_)                                                                                   \
        case K2_:                                                                                                \
            warp_tiles<CB, K2_, NT, LOAD, MT, FLUSH, STATS>(T, NTILES, kt0, per_warp, nt0, x0, x1, r0, r1, lane, acc, peak);       \
            break;
            TF_EXL3X_CASE(2)
            TF_EXL3X_CASE(3)
            TF_EXL3X_CASE(4)
            TF_EXL3X_CASE(5)
            TF_EXL3X_CASE(6)
            TF_EXL3X_CASE(7)
            TF_EXL3X_CASE(8)
            TF_EXL3X_CASE(9)
            TF_EXL3X_CASE(10)
            TF_EXL3X_CASE(11)
            TF_EXL3X_CASE(12)
            TF_EXL3X_CASE(13)
            TF_EXL3X_CASE(14)
            TF_EXL3X_CASE(15)
            TF_EXL3X_CASE(16)
#undef TF_EXL3X_CASE
            default:
                __trap();
        }
    }

    if constexpr (STATS) {
#pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) peak = fmaxf(peak, __shfl_down_sync(0xffffffffu, peak, delta));
        if (lane == 0) {
            const unsigned int bits = __float_as_uint(peak);
            if (atomicMax(&f16acc_peak, bits) < bits) printf("F16ACC_PEAK %.9g\n", peak);
        }
    }
    const int active_count = a.standard ? a.uids[3 * u + 2] - mtile * M : M;
    const int active_rows = active_count < M ? (active_count > 0 ? active_count : 0) : M;
#pragma unroll
    for (int half_j = 0; half_j < 2; ++half_j) {
        __syncthreads();
        const int j0 = half_j * HALF_NT;
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int ii = 0; ii < HALF_NT; ++ii) {
                const int i = j0 + ii;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = ii * 16 + h * 8 + 2 * t;
                    sh.red[warp][16 * m + g][col] = acc[m][i][h][0];
                    sh.red[warp][16 * m + g][col + 1] = acc[m][i][h][1];
                    sh.red[warp][16 * m + g + 8][col] = acc[m][i][h][2];
                    sh.red[warp][16 * m + g + 8][col + 1] = acc[m][i][h][3];
                }
            }
        __syncthreads();
        for (int idx = threadIdx.x; idx < active_rows * HALF_COLS; idx += W * 32) {
            const int row = idx / HALF_COLS, col = idx % HALF_COLS;
            const int r = rows_sh[row];
            if (r < 0) continue;
            float s = sh.red[0][row][col];
#pragma unroll
            for (int w = 1; w < W; ++w) s += sh.red[w][row][col];
            a.z[(((size_t)mat * a.sk + split) * a.p + r) * a.n + (nt0 + j0) * 16 + col] = s;
        }
    }
}

}  // namespace tf_exl3
