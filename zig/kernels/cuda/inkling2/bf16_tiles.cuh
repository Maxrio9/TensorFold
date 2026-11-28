// Shared 64x64 BF16 dot-product tile for the Mini controller and prompt row projections.
#pragma once

#include "common/qmm_frag.cuh"

namespace ink2gemm {

constexpr int kTile = 64, kThreads = 128, kChunks = kTile / 8;
using Plane = uint16_t[kTile][kTile];
using Acc = float[2][4][4];

__device__ __forceinline__ void load(Plane& dst, const uint16_t* src, int first, int count, int width, int k0) {
    for (int i = threadIdx.x; i < kTile * kChunks; i += kThreads) {
        const int row = i / kChunks, piece = i % kChunks;
        const bool valid = first + row < count && k0 + piece * 8 < width;
        tf_common::cp16z(dst[row] + 8 * (piece ^ (row & 7)),
                         valid ? src + size_t(first + row) * width + k0 + piece * 8 : src, valid);
    }
}

__device__ __forceinline__ void multiply(const Plane& a, const Plane& b, Acc& acc, const Plane* b2 = nullptr,
                                         Acc* acc2 = nullptr) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int k = 0; k < kTile; k += 16) {
        uint32_t af[2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int row = (warp / 2) * 32 + mi * 16 + (lane & 15);
            qmm_frag::ldmatrix4(af[mi], a[row] + 8 * ((k / 8 + lane / 16) ^ (row & 7)));
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int row = (warp % 2) * 32 + ni * 8 + (lane & 7);
            const int piece = 8 * ((k / 8 + ((lane >> 3) & 1)) ^ (row & 7));
            uint32_t bf[2];
            qmm_frag::ldmatrix2(bf, b[row] + piece);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) qmm_frag::mma_v(acc[mi][ni], af[mi], bf);
            if (b2) {
                qmm_frag::ldmatrix2(bf, (*b2)[row] + piece);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) qmm_frag::mma_v((*acc2)[mi][ni], af[mi], bf);
            }
        }
    }
}

struct Stage { Plane a, b; };

__device__ __forceinline__ void stage(Stage& dst, const uint16_t* x, const uint16_t* w,
                                      int rows, int cols, int width, int k0) {
    load(dst.a, x, blockIdx.x * kTile, rows, width, k0);
    load(dst.b, w, blockIdx.y * kTile, cols, width, k0);
    tf_common::cp_commit();
}

__device__ __forceinline__ void dot(const uint16_t* x, const uint16_t* w, int rows, int cols, int width, Acc& acc) {
    __shared__ __align__(16) Stage ring[2];
    stage(ring[0], x, w, rows, cols, width, 0);
    for (int k = 0, slot = 0; k < width; k += kTile, slot ^= 1) {
        if (k + kTile < width) stage(ring[slot ^ 1], x, w, rows, cols, width, k + kTile);
        else tf_common::cp_commit();
        tf_common::cp_wait<1>();
        __syncthreads();
        multiply(ring[slot].a, ring[slot].b, acc);
        __syncthreads();
    }
    tf_common::cp_wait<0>();
}

__device__ __forceinline__ int row(int mi, int e) {
    return blockIdx.x * kTile + (threadIdx.x / 64) * 32 + mi * 16 + ((threadIdx.x & 31) >> 2) + (e >> 1) * 8;
}

__device__ __forceinline__ int col(int ni, int e) {
    return blockIdx.y * kTile + ((threadIdx.x >> 5) & 1) * 32 + ni * 8 + 2 * (threadIdx.x & 3) + (e & 1);
}

}  // namespace ink2gemm
