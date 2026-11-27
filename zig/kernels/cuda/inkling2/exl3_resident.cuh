// Mini's four-bit experts: retain one N tile of an entire K split while computing its routed rows.
#pragma once

#include "exl3_grouped.cuh"

namespace ink2_resident {

constexpr int Chunk = 3;
constexpr int Warps = 8;
constexpr int Parts = 4;

// Eight 16-byte segments from consecutive rows hit distinct bank groups in ldmatrix.
__device__ __forceinline__ int segment(int row, int half) {
    return row * 2 + (half ^ ((row >> 2) & 1));
}

using Activations = uint4[Chunk][32];

__device__ __forceinline__ void stage(Activations& dst, const half* x, bool valid, int k, int row, int half) {
#pragma unroll
    for (int i = 0; i < Chunk; ++i)
        tf_common::cp16z(&dst[i][segment(row, half)], x + (k + i) * 16 + half * 8, valid);
    tf_common::cp_commit();
}

template <int K, int N, int Splits, int Columns>
__device__ __forceinline__ void project(const tf_exl3::GroupedArgs a) {
    constexpr int PartTiles = K / (16 * Splits * Parts), Tiles = Parts * PartTiles;
    static_assert(K % (16 * Splits * Parts * Chunk) == 0 && N % (16 * Columns) == 0);
    const int item = blockIdx.y, nt = blockIdx.x * Columns;
    if (item >= a.ucount[0]) return;
    const int* plan = a.uids + 3 * item;
    const int expert = plan[0], count = plan[2];
    if (expert == a.skip || count == 0) return;

    const int mat = blockIdx.z / Splits, split = blockIdx.z % Splits;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int first_k = split * Tiles;
    const auto* packed = reinterpret_cast<const uint32_t*>(mat ? a.tp1[expert] : a.tp0[expert]);
    using WeightTiles = uint32_t[Columns][4][32];
    extern __shared__ __align__(16) uint32_t decoded[];
    auto* weights = reinterpret_cast<WeightTiles*>(decoded);
    // N and split-K grid coordinates give each CTA a disjoint set of packed tiles.
#pragma unroll 1
    for (int kt = warp; kt < Tiles; kt += Warps) {
#pragma unroll
        for (int j = 0; j < Columns; ++j) {
            uint32_t words[tf_exl3::lane_words<8>()], lo[2], hi[2];
            const auto* tile = packed + ((first_k + kt) * (N / 16) + nt + j) * tf_exl3::tile_words<8>();
            tf_exl3::ldg_lane_words<8>(tile, lane, words);
            tf_exl3::decode_lane<8, tf_exl3::CB_MUL1>(words, lane, lo, hi);
            weights[kt][j][0][lane] = lo[0];
            weights[kt][j][1][lane] = lo[1];
            weights[kt][j][2][lane] = hi[0];
            weights[kt][j][3][lane] = hi[1];
        }
    }
    __syncthreads();

    // Each warp double-buffers three K16 activation steps in its own shared memory.
    __shared__ Activations staged[Warps][2];
    const int* members = a.members + plan[1];
    const half* x = mat ? a.x1 : a.x0;
    float* out = a.z + ((size_t)blockIdx.z * a.p) * N + nt * 16;
    const int g = lane / 4, t = lane % 4;
    for (int m = warp * 16; m < count; m += Warps * 16) {
        const int r0 = m + g < count ? members[m + g] : -1;
        const int r1 = m + g + 8 < count ? members[m + g + 8] : -1;
        const int copy_row = lane >> 1;
        const bool copy_live = m + copy_row < count;
        const half* copy_x = x + (copy_live ? size_t(members[m + copy_row]) * K : 0);
        stage(staged[warp][0], copy_x, copy_live, first_k, copy_row, lane & 1);
        float sum[Columns][2][4];
#pragma unroll
        for (int part = 0; part < Parts; ++part) {
            float acc[Columns][2][4] = {};
#pragma unroll 1
            for (int kt = part * PartTiles; kt < (part + 1) * PartTiles; kt += Chunk) {
                const int slot = (kt / Chunk) & 1;
                if (kt + Chunk < Tiles) {
                    stage(staged[warp][slot ^ 1], copy_x, copy_live, first_k + kt + Chunk, copy_row, lane & 1);
                    tf_common::cp_wait<1>();
                } else {
                    tf_common::cp_wait<0>();
                }
                __syncwarp();
#pragma unroll
                for (int step = 0; step < Chunk; ++step) {
                    uint32_t frag[4];
                    qmm_frag::ldmatrix4(frag, &staged[warp][slot][step][segment(lane & 15, lane >> 4)]);
#pragma unroll
                    for (int j = 0; j < Columns; ++j) {
                        const uint32_t lo[2] = {weights[kt + step][j][0][lane], weights[kt + step][j][1][lane]};
                        const uint32_t hi[2] = {weights[kt + step][j][2][lane], weights[kt + step][j][3][lane]};
                        tf_exl3::mma16816(acc[j][0], frag, lo);
                        tf_exl3::mma16816(acc[j][1], frag, hi);
                    }
                }
                __syncwarp();
            }
            // Preserve the baseline's four independent accumulators and then its ordered FP32 sum.
#pragma unroll
            for (int j = 0; j < Columns; ++j)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int i = 0; i < 4; ++i) sum[j][h][i] = part == 0 ? acc[j][h][i] : sum[j][h][i] + acc[j][h][i];
        }
#pragma unroll
        for (int j = 0; j < Columns; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = j * 16 + h * 8 + t * 2;
                if (r0 >= 0)
                    *reinterpret_cast<float2*>(out + size_t(r0) * N + col) = make_float2(sum[j][h][0], sum[j][h][1]);
                if (r1 >= 0)
                    *reinterpret_cast<float2*>(out + size_t(r1) * N + col) = make_float2(sum[j][h][2], sum[j][h][3]);
            }
    }
}

}  // namespace ink2_resident
