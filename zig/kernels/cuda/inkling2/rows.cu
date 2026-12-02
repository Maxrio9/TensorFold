// Inkling 2's prompt row dots and dense GEMM epilogue.
#include <cstdint>
#include <cuda_bf16.h>

#include "exl3_candidate.cuh"
#include "bf16_tiles.cuh"

namespace ink2r {

constexpr int kRows = 32, kOuts = 16, kCols = 128;

__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

// Lane l sums columns l, l + 32, ... then the xor tree, as tf_ink2_rowdot; C % 128 == 0.
template <bool Bf16, bool Cap = false>
__device__ __forceinline__ void rowDotTiles(const uint16_t* __restrict__ x, const uint16_t* __restrict__ W,
                                            void* __restrict__ out, int rows, int J, int C, int act, float cap = 0.0f) {
    __shared__ float xs[kRows][kCols];
    __shared__ float ws[kOuts][kCols];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r0 = blockIdx.x * kRows, j0 = blockIdx.y * kOuts;
    float acc[4][kOuts];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < kOuts; ++j) acc[i][j] = 0.0f;
    for (int c0 = 0; c0 < C; c0 += kCols) {
        __syncthreads();
        for (int e = threadIdx.x; e < (kRows + kOuts) * kCols / 8; e += 256) {
            const int r = e / (kCols / 8), c = (e % (kCols / 8)) * 8;
            const bool wrow = r >= kRows;
            const int src = wrow ? j0 + r - kRows : r0 + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (src < (wrow ? J : rows))
                v = *reinterpret_cast<const uint4*>((wrow ? W : x) + static_cast<size_t>(src) * C + c0 + c);
            float* d = wrow ? &ws[r - kRows][c] : &xs[r][c];
            const uint32_t u[4] = {v.x, v.y, v.z, v.w};
            for (int k = 0; k < 4; ++k) {
                d[2 * k] = ink2r::bf(static_cast<uint16_t>(u[k] & 0xffffu));
                d[2 * k + 1] = ink2r::bf(static_cast<uint16_t>(u[k] >> 16));
            }
        }
        __syncthreads();
        for (int m = 0; m < kCols / 32; ++m) {
            const int c = m * 32 + lane;
            float xv[4], wv[kOuts];
#pragma unroll
            for (int i = 0; i < 4; ++i) xv[i] = xs[warp * 4 + i][c];
#pragma unroll
            for (int j = 0; j < kOuts; ++j) wv[j] = ws[j][c];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < kOuts; ++j) acc[i][j] += xv[i] * wv[j];
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = r0 + warp * 4 + i;
#pragma unroll
        for (int j = 0; j < kOuts; ++j) {
            float s = acc[i][j];
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane != 0 || row >= rows || j0 + j >= J) continue;
            if constexpr (Cap) {
                const float r = ink2r::bf(__bfloat16_as_ushort(__float2bfloat16_rn(s)));
                s = tanhf(r / cap) * cap;
            } else if (act == 1) {
                s = 1.0f / (1.0f + expf(-s));
            }
            const size_t index = static_cast<size_t>(row) * J + j0 + j;
            if constexpr (Bf16) static_cast<uint16_t*>(out)[index] = __bfloat16_as_ushort(__float2bfloat16_rn(s));
            else static_cast<float*>(out)[index] = s;
        }
    }
}

template <bool Bf16, bool Cap = false>
__device__ __forceinline__ void rowDotMma(const uint16_t* x, const uint16_t* w, void* out,
                                         int rows, int cols, int width, int act, float cap = 0.0f) {
    using namespace ink2gemm;
    Acc acc = {};
    dot(x, w, rows, cols, width, acc);
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = row(mi, e), c = col(ni, e);
                if (r >= rows || c >= cols) continue;
                const float sum = acc[mi][ni][e];
                float value;
                if constexpr (Cap) {
                    const float rbf = ink2r::bf(__bfloat16_as_ushort(__float2bfloat16_rn(sum)));
                    value = tanhf(rbf / cap) * cap;
                } else {
                    value = act == 1 ? 1.0f / (1.0f + expf(-sum)) : sum;
                }
                const size_t index = size_t(r) * cols + c;
                if constexpr (Bf16)
                    static_cast<uint16_t*>(out)[index] = __bfloat16_as_ushort(__float2bfloat16_rn(value));
                else
                    static_cast<float*>(out)[index] = value;
            }
}

template <bool OneRow, bool ApplyCap>
__device__ __forceinline__ void rowDotCapOrig(const uint16_t* __restrict__ x, const uint16_t* __restrict__ W,
                                          void* __restrict__ out, int rows, int J, int C, int out_bf16, int act, float cap) {
    __shared__ float xs[OneRow ? 1 : 8][256];
    __shared__ float ws[8][256];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = OneRow ? 0 : static_cast<int>(blockIdx.x) * 8;
    const int nr = OneRow ? 1 : min(8, rows - r0);
    const int j = static_cast<int>(blockIdx.y) * 8 + warp;
    const bool valid_j = j < J;
    float acc[OneRow ? 1 : 8];
#pragma unroll
    for (int r = 0; r < (OneRow ? 1 : 8); ++r) acc[r] = 0.0f;

    for (int c0 = 0; c0 < C; c0 += 256) {
        __syncthreads();
        if constexpr (OneRow) {
            if (warp == 0) {
                const uint4 xv = *reinterpret_cast<const uint4*>(x + c0 + lane * 8);
                const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
                float* xd = &xs[0][lane * 8];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    xd[2 * k] = bf(static_cast<uint16_t>(xu[k] & 0xffffu));
                    xd[2 * k + 1] = bf(static_cast<uint16_t>(xu[k] >> 16));
                }
            }
        } else {
            if (warp < nr) {
                const uint4 xv = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(r0 + warp) * C + c0 + lane * 8);
                const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
                float* xd = &xs[warp][lane * 8];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    xd[2 * k] = bf(static_cast<uint16_t>(xu[k] & 0xffffu));
                    xd[2 * k + 1] = bf(static_cast<uint16_t>(xu[k] >> 16));
                }
            }
        }
        if (valid_j) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(W + static_cast<size_t>(j) * C + c0 + lane * 8));
            const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
            float* wd = &ws[warp][lane * 8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                wd[2 * k] = bf(static_cast<uint16_t>(wu[k] & 0xffffu));
                wd[2 * k + 1] = bf(static_cast<uint16_t>(wu[k] >> 16));
            }
        }
        __syncthreads();
        if (valid_j) {
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int col = m * 32 + lane;
                const float wval = ws[warp][col];
                if constexpr (OneRow) {
                    acc[0] += xs[0][col] * wval;
                } else {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        if (r < nr) acc[r] += xs[r][col] * wval;
                    }
                }
            }
        }
    }
    if (!valid_j) return;
#pragma unroll
    for (int r = 0; r < (OneRow ? 1 : 8); ++r) {
        if (!OneRow && r >= nr) break;
        float s = acc[r];
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane != 0) continue;
        if constexpr (ApplyCap) {
            const float rbf = bf(__bfloat16_as_ushort(__float2bfloat16_rn(s)));
            s = tanhf(rbf / cap) * cap;
        } else if (act == 1) {
            s = 1.0f / (1.0f + expf(-s));
        }
        const size_t index = static_cast<size_t>(r0 + r) * J + j;
        if constexpr (!ApplyCap) {
            if (out_bf16)
                static_cast<uint16_t*>(out)[index] = __bfloat16_as_ushort(__float2bfloat16_rn(s));
            else
                static_cast<float*>(out)[index] = s;
        } else {
            static_cast<float*>(out)[index] = s;
        }
    }
}

template <bool ApplyCap>
__device__ __forceinline__ void rowDotVecMulti(const uint16_t* __restrict__ x, const uint16_t* __restrict__ W,
                                               void* __restrict__ out, int rows, int J, int C, int out_bf16, int act, float cap) {
    if (C <= 0) return;
    constexpr int kWarps = 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = static_cast<int>(blockIdx.x) * 8;
    const int nr = min(8, rows - r0);
    const int j = static_cast<int>(blockIdx.y) * kWarps + warp;
    const bool valid_j = j < J;
    float acc[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;

#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint16_t xs[2][8][256];
    __shared__ __align__(16) uint16_t ws[2][kWarps][256];
    auto issue = [&](int stage, int c0) {
        if (nr == 8) {
            tf_common::cp16(&xs[stage][warp][lane * 8], x + static_cast<size_t>(r0 + warp) * C + c0 + lane * 8);
            tf_common::cp16(&xs[stage][warp + 4][lane * 8], x + static_cast<size_t>(r0 + warp + 4) * C + c0 + lane * 8);
        } else {
            for (int r = warp; r < nr; r += kWarps)
                tf_common::cp16(&xs[stage][r][lane * 8], x + static_cast<size_t>(r0 + r) * C + c0 + lane * 8);
        }
        if (valid_j)
            tf_common::cp16(&ws[stage][warp][lane * 8], W + static_cast<size_t>(j) * C + c0 + lane * 8);
        tf_common::cp_commit();
    };
    issue(0, 0);
    for (int c0 = 0, s = 0; c0 < C; c0 += 256, s ^= 1) {
        tf_common::cp_wait<0>();
        __syncthreads();
        if (c0 + 256 < C) issue(s ^ 1, c0 + 256);
        if (valid_j) {
            if (nr == 8) {
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int col = m * 32 + lane;
                    const float wval = bf(ws[s][warp][col]);
#pragma unroll
                    for (int r = 0; r < 8; ++r) acc[r] += bf(xs[s][r][col]) * wval;
                }
            } else {
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int col = m * 32 + lane;
                    const float wval = bf(ws[s][warp][col]);
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                        if (r < nr) acc[r] += bf(xs[s][r][col]) * wval;
                }
            }
        }
    }
#else
    __shared__ __align__(16) uint16_t xs[8][256];
    __shared__ __align__(16) uint16_t ws[kWarps][256];
    for (int c0 = 0; c0 < C; c0 += 256) {
        for (int r = warp; r < nr; r += kWarps)
            *reinterpret_cast<uint4*>(&xs[r][lane * 8]) =
                *reinterpret_cast<const uint4*>(x + static_cast<size_t>(r0 + r) * C + c0 + lane * 8);
        if (valid_j)
            *reinterpret_cast<uint4*>(&ws[warp][lane * 8]) =
                __ldg(reinterpret_cast<const uint4*>(W + static_cast<size_t>(j) * C + c0 + lane * 8));
        __syncthreads();
        if (valid_j) {
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int col = m * 32 + lane;
                const float wval = bf(ws[warp][col]);
#pragma unroll
                for (int r = 0; r < 8; ++r)
                    if (r < nr) acc[r] += bf(xs[r][col]) * wval;
            }
        }
        __syncthreads();
    }
#endif
    if (!valid_j) return;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r >= nr) break;
        float s = acc[r];
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane != 0) continue;
        if constexpr (ApplyCap) {
            const float rbf = bf(__bfloat16_as_ushort(__float2bfloat16_rn(s)));
            s = tanhf(rbf / cap) * cap;
        } else if (act == 1) {
            s = 1.0f / (1.0f + expf(-s));
        }
        const size_t index = static_cast<size_t>(r0 + r) * J + j;
        if constexpr (!ApplyCap) {
            if (out_bf16)
                static_cast<uint16_t*>(out)[index] = __bfloat16_as_ushort(__float2bfloat16_rn(s));
            else
                static_cast<float*>(out)[index] = s;
        } else {
            static_cast<float*>(out)[index] = s;
        }
    }
}

#if __CUDA_ARCH__ >= 1200 || !defined(__CUDA_ARCH__)
namespace ink2gemm16 {
using PlaneA16 = uint16_t[16][64];
using PlaneB64 = uint16_t[64][64];
struct Stage16 {
    PlaneA16 a;
    PlaneB64 b;
};

__device__ __forceinline__ void loadA16(PlaneA16& dst, const uint16_t* src, int rows, int width, int k0) {
    const int row = threadIdx.x >> 3, piece = threadIdx.x & 7;
    const bool valid = row < rows && k0 + piece * 8 < width;
    tf_common::cp16z(dst[row] + 8 * (piece ^ (row & 7)),
                     valid ? src + size_t(row) * width + k0 + piece * 8 : src, valid);
}

__device__ __forceinline__ void stage16(Stage16& dst, const uint16_t* x, const uint16_t* w,
                                        int rows, int cols, int width, int k0) {
    loadA16(dst.a, x, rows, width, k0);
    ink2gemm::load(dst.b, w, blockIdx.y * 64, cols, width, k0);
    tf_common::cp_commit();
}

__device__ __forceinline__ void multiply16(const PlaneA16& a, const PlaneB64& b, float (&acc)[2][4]) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int k = 0; k < 64; k += 16) {
        uint32_t af[4];
        const int arow = lane & 15;
        qmm_frag::ldmatrix4(af, a[arow] + 8 * ((k / 8 + (lane >> 4)) ^ (arow & 7)));
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int brow = warp * 16 + ni * 8 + (lane & 7);
            const int piece = 8 * ((k / 8 + ((lane >> 3) & 1)) ^ (brow & 7));
            uint32_t bf[2];
            qmm_frag::ldmatrix2(bf, b[brow] + piece);
            qmm_frag::mma_v(acc[ni], af, bf);
        }
    }
}

template <bool Bf16, bool Cap = false>
__device__ __forceinline__ void rowDotMma16(const uint16_t* x, const uint16_t* w, void* out,
                                            int rows, int cols, int width, int act, float cap = 0.0f) {
    __shared__ __align__(16) Stage16 ring[3];
    float acc[2][4] = {};
    stage16(ring[0], x, w, rows, cols, width, 0);
    if (64 < width) stage16(ring[1], x, w, rows, cols, width, 64);
    else tf_common::cp_commit();
    for (int k = 0, slot = 0; k < width; k += 64, slot = slot == 2 ? 0 : slot + 1) {
        const int next = k + 128;
        const int next_slot = slot == 0 ? 2 : slot - 1;
        if (next < width) stage16(ring[next_slot], x, w, rows, cols, width, next);
        else tf_common::cp_commit();
        tf_common::cp_wait<2>();
        __syncthreads();
        multiply16(ring[slot].a, ring[slot].b, acc);
        __syncthreads();
    }
    tf_common::cp_wait<0>();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int r = (lane >> 2) + (e >> 1) * 8;
            const int c = blockIdx.y * 64 + warp * 16 + ni * 8 + 2 * (lane & 3) + (e & 1);
            if (r >= rows || c >= cols) continue;
            const float sum = acc[ni][e];
            float value;
            if constexpr (Cap) {
                const float rbf = bf(__bfloat16_as_ushort(__float2bfloat16_rn(sum)));
                value = tanhf(rbf / cap) * cap;
            } else {
                value = act == 1 ? 1.0f / (1.0f + expf(-sum)) : sum;
            }
            const size_t index = size_t(r) * cols + c;
            if constexpr (Bf16)
                static_cast<uint16_t*>(out)[index] = __bfloat16_as_ushort(__float2bfloat16_rn(value));
            else
                static_cast<float*>(out)[index] = value;
        }
}
}  // namespace ink2gemm16
#endif

}  // namespace ink2r

extern "C" __global__ void __launch_bounds__(256) tf_ink2_rowdot_cap(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ W, float* __restrict__ out,
    int rows, int j, int c, float cap) {
    if (rows == 1)
        ink2r::rowDotCapOrig<true, true>(x, W, out, 1, j, c, 0, 0, cap);
    else
        ink2r::rowDotCapOrig<false, true>(x, W, out, rows, j, c, 0, 0, cap);
}

extern "C" __global__ void __launch_bounds__(128) tf_ink2_rowdot_vec(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ W, void* __restrict__ out,
    int rows, int j, int c, int out_bf16, int act) {
    ink2r::rowDotVecMulti<false>(x, W, out, rows, j, c, out_bf16, act, 0.0f);
}

extern "C" __global__ void __launch_bounds__(128) tf_ink2_rowdot_tiles_bf16_16(
    const uint16_t* x, const uint16_t* w, uint16_t* out, int rows, int j, int c, int act) {
#if __CUDA_ARCH__ >= 1200
    ink2r::ink2gemm16::rowDotMma16<true, false>(x, w, out, rows, j, c, act, 0.0f);
#else
    (void)x; (void)w; (void)out; (void)rows; (void)j; (void)c; (void)act;
#endif
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2_rowdot_tiles_cap(
    const uint16_t* x, const uint16_t* w, float* out, int rows, int j, int c, int act, float cap) {
#if __CUDA_ARCH__ >= 1200
    ink2r::rowDotMma<false, true>(x, w, out, rows, j, c, act, cap);
#else
    ink2r::rowDotTiles<false, true>(x, w, out, rows, j, c, act, cap);
#endif
}

extern "C" __global__ void __launch_bounds__(128) tf_ink2_rowdot_tiles_cap16(
    const uint16_t* x, const uint16_t* w, float* out, int rows, int j, int c, int act, float cap) {
#if __CUDA_ARCH__ >= 1200
    ink2r::ink2gemm16::rowDotMma16<false, true>(x, w, out, rows, j, c, act, cap);
#else
    (void)x; (void)w; (void)out; (void)rows; (void)j; (void)c; (void)act; (void)cap;
#endif
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2_rowdot_tiles(
    const uint16_t* x, const uint16_t* w, float* out, int rows, int j, int c, int act) {
#if __CUDA_ARCH__ >= 1200
    ink2r::rowDotMma<false>(x, w, out, rows, j, c, act);
#else
    ink2r::rowDotTiles<false>(x, w, out, rows, j, c, act);
#endif
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2_rowdot_tiles_bf16(
    const uint16_t* x, const uint16_t* w, uint16_t* out, int rows, int j, int c, int act) {
#if __CUDA_ARCH__ >= 1200
    ink2r::rowDotMma<true>(x, w, out, rows, j, c, act);
#else
    ink2r::rowDotTiles<true>(x, w, out, rows, j, c, act);
#endif
}

// A warp a (row, 128-column block) of a prompt GEMM's fp32 sums: transform, svh, 2^-3 (tf_exl3_prompt_job's tail).
extern "C" __global__ void __launch_bounds__(32) tf_ink2_prompt_tail(const float* __restrict__ z, const __half* svh,
                                                                     unsigned n, uint8_t* y, unsigned y_f32) {
    const unsigned lane = threadIdx.x, row = blockIdx.y, ob = blockIdx.x;
    float v[4];
    for (int q = 0; q < 4; ++q) v[q] = z[static_cast<uint64_t>(row) * n + ob * 128 + lane + 32 * q];
    tf_exl3_fwht(v, lane);
    for (int q = 0; q < 4; ++q) {
        const unsigned c = ob * 128 + lane + 32 * q;
        tf_exl3_store(y, static_cast<uint64_t>(row) * n + c, __fmul_rn(v[q], __fmul_rn(__half2float(svh[c]), 0.125f)), y_f32);
    }
}
