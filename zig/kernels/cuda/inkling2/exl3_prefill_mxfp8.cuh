// A layer's EXL3 tiles are converted once to the register layout of m16n8k32.
#pragma once

#include "exl3_prefill_gm.cuh"

namespace ink2_mx {

constexpr int BM = 128, BN = 128, THREADS = 256;
constexpr int TILE_BYTES = 32 * sizeof(uint4);
constexpr int DEQUANT_WARPS = 4;

struct ExpertWeights {
    const uint32_t* const* t0;
    const uint32_t* const* t1;
    const int* k2_0;
    const int* k2_1;
    uint8_t* weights;
    int experts, k, n;
};

struct DenseWeights {
    const uint32_t* strips;
    uint8_t* weights;
    int64_t stride_k, stride_nb;
    int k, n, k2;
};

struct DenseRotate {
    const __nv_bfloat16* x;
    const half* suh;
    uint8_t* xh;
    int m, k;
};

struct DenseProject {
    const uint8_t* xh;
    const uint8_t* weights;
    const half* svh;
    const half* bias;
    __nv_bfloat16* out;
    int m, k, n;
};

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
using ink2_gm::D;
using ink2_gm::I;
using ink2_gm::HAD_SCALE;
using ink2_gm::fwht128;

__device__ __forceinline__ void pack_tile(uint8_t* dst, const uint32_t* src, int stride, int width, int lane) {
    uint32_t lo[4], hi[4], a[4];
    const ink2_gm::DecodeMap map(width, lane);
    ink2_gm::decode(src, map, lo);
    ink2_gm::decode(src + stride, map, hi);
    ink2_gm::quantize_mul1(lo, hi, lane & 3, a);
    reinterpret_cast<uint4*>(dst)[lane] = make_uint4(a[0], a[1], a[2], a[3]);
}

__device__ void dequant_experts(const ExpertWeights& a) {
    const int n16 = a.n / 16, k32 = a.k / 32;
    const int expert = blockIdx.y, mat = blockIdx.z;
    const int tile = blockIdx.x * DEQUANT_WARPS + threadIdx.x / 32;
    if (tile >= n16 * k32) return;
    const int width = (mat ? a.k2_1 : a.k2_0)[expert], words = 4 * width;
    const uint32_t* src = (mat ? a.t1 : a.t0)[expert];
    const size_t dst = (size_t(mat * a.experts + expert) * n16 * k32 + tile) * TILE_BYTES;
    const int input_tile = (tile / n16 * 2) * n16 + tile % n16;
    pack_tile(a.weights + dst, src + input_tile * words, n16 * words, width, threadIdx.x % 32);
}

__device__ void dequant_dense(const DenseWeights& a) {
    const int n16 = a.n / 16;
    const int tile = blockIdx.x * DEQUANT_WARPS + threadIdx.x / 32;
    if (tile >= n16 * (a.k / 32)) return;
    const int col = tile % n16;
    const uint32_t* src = a.strips + (col / 8) * a.stride_nb + (2 * (tile / n16)) * a.stride_k +
                          (col % 8) * (4 * a.k2);
    pack_tile(a.weights + size_t(tile) * TILE_BYTES, src, a.stride_k, a.k2, threadIdx.x % 32);
}

__device__ void rotate_dense(const DenseRotate& a) {
    const int row = blockIdx.y, col = blockIdx.x * BN, lane = threadIdx.x;
    const size_t at = size_t(row) * a.k + col;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = 4 * lane + j;
        v[j] = __bfloat162float(a.x[at + c]) * __half2float(a.suh[col + c]);
    }
    fwht128(v, lane);
    ink2_gm::store_mx(a.xh + at, a.xh + size_t(a.m) * a.k + at / 32, v, lane);
}

template <int MATS>
struct Config {
    static constexpr int ROWS = MATS == 2 ? 64 : BM;
    static constexpr int MTL = MATS, WPM = 8 / MATS;
    static constexpr int X = ROWS * 32, W = (BN / 16) * TILE_BYTES, MAT = X + W;
    static constexpr int SCALES = 2 * MATS * ROWS * 4;
    static constexpr int ER = 32, LDE = BN + 4, STAGE = MATS * MAT, STAGES = 3;
};

template <int MATS>
__device__ __forceinline__ void load_stage(uint8_t* stage, uint8_t* scales, const uint8_t* x0, const uint8_t* x1,
                                          const uint8_t* weights, const int* members, int cnt, int rows,
                                          int k, int n, int step, int col, int expert, int experts) {
    using C = Config<MATS>;
    const int tid = threadIdx.x;
    const int mat_x = tid / (C::ROWS * 2), row = tid / 2 % C::ROWS, chunk = tid % 2;
    const int pair = members ? members[row] : (row < cnt ? int(blockIdx.x) * BM + row : -1);
    const uint8_t* x = mat_x ? x1 : x0;
    uint8_t* dest = stage + mat_x * C::MAT;
    const uint8_t* src = pair < 0 ? x : x + size_t(pair) * k + step * 32 + chunk * 16;
    tf_common::cp16z(dest + row * 32 + 16 * (chunk ^ ink2_gm::swizzle(row)), src, pair >= 0);
    if (chunk == 0 && (step & 3) == 0) {
        const uint8_t* s_src = pair < 0 ? x : x + size_t(rows) * k + size_t(pair) * (k / 32) + step;
        tf_common::cp4z(scales + ((((step >> 2) & 1) * MATS + mat_x) * C::ROWS + row) * 4, s_src, pair >= 0);
    }

#pragma unroll
    for (int mat = 0; mat < MATS; ++mat) {
        uint8_t* dst = stage + mat * C::MAT;
        const size_t base = size_t(mat * experts + expert) * (k / 32) + step;
        const uint8_t* w = weights + (base * (n / 16) + col * (BN / 16)) * TILE_BYTES;
        for (int off = tid * 16; off < C::W; off += THREADS * 16)
            tf_common::cp16(dst + C::X + off, w + off);
    }
    tf_common::cp_commit();
}

template <int MATS>
__device__ __forceinline__ void multiply(const uint8_t* stage, const uint8_t* scales, int step, int warp, int lane, int n8,
                                        float (&acc)[MATS][Config<MATS>::ROWS / 8][4]) {
    using C = Config<MATS>;
    const int mx = warp / C::WPM;
    const uint8_t* x = stage + mx * C::MAT;
    const uint8_t* sf = scales + ((((step >> 2) & 1) * MATS + mx) * C::ROWS) * 4 + (step & 3);
    const uint8_t* w = x + C::X + (warp % C::WPM) * C::MTL * TILE_BYTES;
    uint32_t a[MATS][4], sfa[MATS];
#pragma unroll
    for (int m = 0; m < MATS; ++m) {
        const uint8_t* tile = w + m * TILE_BYTES;
        const uint4 v = reinterpret_cast<const uint4*>(tile)[lane];
        a[m][0] = v.x;
        a[m][1] = v.y;
        a[m][2] = v.z;
        a[m][3] = v.w;
        sfa[m] = ink2_gm::kMul1Scale;
    }
    const int g = lane / 4, t = lane % 4;
#pragma unroll
    for (int r = 0; r < C::ROWS / 8; ++r) {
        if (r < n8) {
            const int row = r * 8 + g;
            const auto* p = reinterpret_cast<const uint32_t*>(x + row * 32);
            const int sw = ink2_gm::swizzle(row);
            const uint32_t b[2]{p[4 * sw + t], p[4 * (1 ^ sw) + t]};
            const uint32_t sfb = sf[row * 4];
#pragma unroll
            for (int m = 0; m < MATS; ++m) ink2_gm::mma_mxfp8(acc[m][r], a[m], b, sfa[m], sfb);
        }
    }
}

template <int MATS>
__device__ __forceinline__ void gemm(uint8_t* ring, const uint8_t* x0, const uint8_t* x1, const uint8_t* weights,
                                    const int* members, int cnt, int rows, int k, int n, int col,
                                    int expert, int experts, float (&acc)[MATS][Config<MATS>::ROWS / 8][4]) {
    using C = Config<MATS>;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, steps = k / 32;
    uint8_t* scales = ring + C::STAGES * C::STAGE;
    for (int s = 0; s < C::STAGES - 1; ++s)
        load_stage<MATS>(ring + s * C::STAGE, scales, x0, x1, weights, members, cnt, rows, k, n, s, col, expert, experts);
    tf_common::cp_wait<1>();
    __syncthreads();
    for (int s = 0; s < steps; ++s) {
        const int next = s + C::STAGES - 1;
        if (next < steps)
            load_stage<MATS>(ring + next % C::STAGES * C::STAGE, scales, x0, x1, weights, members, cnt,
                             rows, k, n, next, col, expert, experts);
        else
            tf_common::cp_commit();
        multiply<MATS>(ring + s % C::STAGES * C::STAGE, scales, s, warp, lane, (cnt + 7) / 8, acc);
        tf_common::cp_wait<1>();
        __syncthreads();
    }
}

template <int MATS>
__device__ __forceinline__ void scatter(float* ep, int part, const float (&acc)[MATS][Config<MATS>::ROWS / 8][4]) {
    using C = Config<MATS>;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const int mat = warp / C::WPM, col = warp % C::WPM * C::MTL * 16;
#pragma unroll
    for (int r = 0; r < C::ER / 8; ++r) {
        float* p = ep + (mat * C::ER + 8 * r + 2 * t) * C::LDE + col + g;
#pragma unroll
        for (int m = 0; m < C::MTL; ++m) {
            const float* d = acc[m][part * (C::ER / 8) + r];
            p[16 * m] = d[0];
            p[16 * m + C::LDE] = d[1];
            p[16 * m + 8] = d[2];
            p[16 * m + C::LDE + 8] = d[3];
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void rotated_row(const float* src, int lane, float (&v)[4]) {
    const float4 p = *reinterpret_cast<const float4*>(src + 4 * lane);
    v[0] = p.x;
    v[1] = p.y;
    v[2] = p.z;
    v[3] = p.w;
    fwht128(v, lane);
}

template <int MATS, bool Ordered = false>
__device__ __forceinline__ void grouped(const ink2_gm::ProjectArgs& a, const uint8_t* weights,
                                       uint8_t* ring, int* members) {
    using C = Config<MATS>;
    constexpr int K = MATS == 2 ? D : I, N = MATS == 2 ? I : D;
    const int item = blockIdx.x, col = blockIdx.y;
    if (item >= a.counts[0]) return;
    const int expert = a.items[3 * item];
    if (expert >= a.experts) return;
    const int first = blockIdx.z * C::ROWS;
    const int off = a.items[3 * item + 1] + first, cnt = min(C::ROWS, a.items[3 * item + 2] - first);
    if (cnt <= 0) return;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    if (tid < C::ROWS) members[tid] = tid < cnt ? a.members[off + tid] : -1;
    __syncthreads();
    float acc[MATS][C::ROWS / 8][4] = {};
    gemm<MATS>(ring, a.x0, a.x1, weights, members, cnt, a.pairs, K, N, col, expert, a.experts, acc);

    float* ep = reinterpret_cast<float*>(ring);
#pragma unroll
    for (int p = 0; p < C::ROWS / C::ER; ++p) {
        if (p * C::ER >= cnt) break;
        scatter<MATS>(ep, p, acc);
        for (int r = warp; r < C::ER && p * C::ER + r < cnt; r += 8) {
            const int pair = members[p * C::ER + r], c = col * BN + 4 * lane, e = expert * N + c;
            float v[4];
            rotated_row(ep + r * C::LDE, lane, v);
            if constexpr (MATS == 2) {
                float u[4];
                rotated_row(ep + (C::ER + r) * C::LDE, lane, u);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float g = v[j] * HAD_SCALE * __half2float(a.sv0[e + j]);
                    const float up = u[j] * HAD_SCALE * __half2float(a.sv1[e + j]);
                    const float gs =
                        __fmul_rn(__fmul_rn(a.gate_cap, tanhf(g / a.gate_cap)), 1.f / __fadd_rn(1.f, expf(-g)));
                    const float act = __fmul_rn(__fmul_rn(gs, a.up_cap), tanhf(up / a.up_cap));
                    v[j] = __fmul_rn(act, __half2float(a.suh_d[e + j]));
                }
                fwht128(v, lane);
                ink2_gm::store_mx(a.xd + size_t(pair) * N + col * BN,
                                  a.xd + size_t(a.pairs) * N + size_t(pair) * (N / 32) + col * 4, v, lane);
            } else {
                const float weight = a.wts[pair];
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * __half2float(a.sv0[e + j]) * weight;
                ink2_gm::down_store<Ordered>(a, pair, col, lane, v);
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void dense(const DenseProject& a, uint8_t* ring) {
    using C = Config<1>;
    const int row0 = blockIdx.x * BM, col = blockIdx.y, cnt = min(BM, a.m - row0);
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    float acc[1][BM / 8][4] = {};
    gemm<1>(ring, a.xh, nullptr, a.weights, nullptr, cnt, a.m, a.k, a.n, col, 0, 1, acc);
    float* ep = reinterpret_cast<float*>(ring);
#pragma unroll
    for (int p = 0; p < BM / C::ER; ++p) {
        if (p * C::ER >= cnt) break;
        scatter<1>(ep, p, acc);
        for (int r = warp; r < C::ER && p * C::ER + r < cnt; r += 8) {
            const int c = col * BN + 4 * lane;
            const size_t at = size_t(row0 + p * C::ER + r) * a.n + c;
            float v[4];
            rotated_row(ep + r * C::LDE, lane, v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float value = v[j] * HAD_SCALE, scale = __half2float(a.svh[c + j]);
                const float y = a.bias ? __fmaf_rn(value, scale, __half2float(a.bias[c + j])) : value * scale;
                a.out[at + j] = __float2bfloat16_rn(y);
            }
        }
        __syncthreads();
    }
}
#endif

}  // namespace ink2_mx

extern "C" __global__ void tf_ink2_exl3_dequant_mxfp8_experts(ink2_mx::ExpertWeights a) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    ink2_mx::dequant_experts(a);
#endif
}

extern "C" __global__ void tf_ink2_exl3_dequant_mxfp8_dense(ink2_mx::DenseWeights a) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    ink2_mx::dequant_dense(a);
#endif
}

extern "C" __global__ void tf_ink2_exl3_rot_mxfp8_dense(ink2_mx::DenseRotate a) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    ink2_mx::rotate_dense(a);
#endif
}

extern "C" __global__ void __launch_bounds__(ink2_mx::THREADS, 2)
tf_ink2_exl3_mxfp8_gateup(ink2_gm::ProjectArgs a, const uint8_t* weights) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    extern __shared__ __align__(16) uint8_t ring[];
    __shared__ int members[ink2_mx::Config<2>::ROWS];
    ink2_mx::grouped<2>(a, weights, ring, members);
#endif
}

extern "C" __global__ void __launch_bounds__(ink2_mx::THREADS, 2)
tf_ink2_exl3_mxfp8_down(ink2_gm::ProjectArgs a, const uint8_t* weights) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    extern __shared__ __align__(16) uint8_t ring[];
    __shared__ int members[ink2_mx::BM];
    ink2_mx::grouped<1>(a, weights, ring, members);
#endif
}

extern "C" __global__ void __launch_bounds__(ink2_mx::THREADS, 2)
tf_ink2_exl3_mxfp8_down_ordered(ink2_gm::ProjectArgs a, const uint8_t* weights) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    extern __shared__ __align__(16) uint8_t ring[];
    __shared__ int members[ink2_mx::BM];
    ink2_mx::grouped<1, true>(a, weights, ring, members);
#endif
}

extern "C" __global__ void __launch_bounds__(ink2_mx::THREADS, 2)
tf_ink2_exl3_mxfp8_dense(ink2_mx::DenseProject a) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    extern __shared__ __align__(16) uint8_t ring[];
    ink2_mx::dense(a, ring);
#endif
}
