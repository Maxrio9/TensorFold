// Prompt score fragments for the eight-warp attention tiles.
#pragma once

#include "mma4.cuh"

// Bias band source: knapcio/Inkling-2-Mini-1x-DGX-Spark @ 426bc928, Zbigniew Majewski, MIT.

// Source file: overlay/inkling_attn/csrc/attn_kernel.cuh.

// FP8 scaling source: MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold @ b275a5ae, MiaAI Lab, Apache-2.0.

// Source file: zig/kernels/cuda/ck_lane.cu.

namespace ink2p {

constexpr int kRelTaps = 16;
constexpr int kProjBand = 128;
constexpr int kBiasCols = 80;  // 64 keys, up to five more distances at GQA >= 3, and alignment
constexpr int kBiasStride = 88;  // each row starts 44 banks apart
constexpr int kPipelineHalves = kTile + 2 * kRawPlane;
constexpr int kProjHalves = 2 * kRelTaps * kProjBand;
static_assert(kThreads == kRelTaps * (kProjBand / 8));
static_assert(kBiasCols + (kPairs - 1) / 3 + 1 <= kProjBand);

struct RelTile {
    uint16_t* weights;
    uint16_t* scores;

    __device__ static int start(int first, int kt) {
        return max(0, (first - kt - kKeys + 1) & ~7);
    }

    __device__ static int column(int tap, int d) { return d ^ ((tap & 7) * 8); }

    __device__ static uint16_t* band(uint16_t* smem, int it) {
        return smem + kPipelineHalves + (it & 1) * (kRelTaps * kProjBand);
    }

    __device__ static void stage(uint16_t* weights, const uint16_t* proj, int first, int kt) {
        if (first - kt - kKeys + 1 >= kExtent) return;
        const int base = start(first, kt);
        const int tap = threadIdx.x / (kProjBand / 8);
        const int d = threadIdx.x % (kProjBand / 8) * 8;
        const bool in = base + d < kExtent;
        tf_common::cp16z(weights + tap * kProjBand + column(tap, d),
                         proj + (in ? tap * kExtent + base + d : 0), in);
    }

    __device__ void multiply(const uint16_t* rel, const size_t (&rows)[2], const bool (&ok)[2],
                             int first, int w_first, int kt, int g, int t) const {
        uint32_t a[4];
        for (int i = 0; i < 2; ++i) {
            const auto* src = reinterpret_cast<const uint32_t*>(rel + rows[i] * kRelTaps) + t;
            a[i] = ok[i] ? src[0] : 0;
            a[i + 2] = ok[i] ? src[4] : 0;
        }
        const int base = start(first, kt);
        const int tap = (4 * g + t) & 15;
        const int j0 = start(w_first, kt) - base;
        for (int j = 0; j < kBiasCols; j += 8) {
            uint32_t b0, b1;
            const unsigned addr = tf_common::smem(weights + tap * kProjBand + column(tap, j0 + j));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
                : "=r"(b0), "=r"(b1) : "r"(addr));
            float bias[4] = {};
            qmm_frag::mma(bias, a[0], a[1], a[2], a[3], b0, b1);
            auto* dst = reinterpret_cast<uint32_t*>(scores + g * kBiasStride + j + 2 * t);
            dst[0] = pack(tobf(bias[0]), tobf(bias[1]));
            dst[8 * kBiasStride / 2] = pack(tobf(bias[2]), tobf(bias[3]));
        }
        __syncwarp();
    }
};

__device__ __forceinline__ uint32_t quant4(const uint16_t* x, float inv) {
    const auto lo = __nv_cvt_float2_to_fp8x2(make_float2(bf(x[0]) * inv, bf(x[1]) * inv), __NV_SATFINITE, __NV_E4M3);
    const auto hi = __nv_cvt_float2_to_fp8x2(make_float2(bf(x[2]) * inv, bf(x[3]) * inv), __NV_SATFINITE, __NV_E4M3);
    return pack(lo, hi);
}

template <bool Fp8Qk>
__device__ __forceinline__ void query(const uint16_t* q, const size_t (&rows)[2], const bool (&ok)[2], int t,
                                     uint32_t (&a)[Fp8Qk ? 4 : 8][4], float (&scales)[2]) {
    for (int i = 0; i < 2; ++i) {
        const uint16_t* src = q + rows[i] * kDim;
        if constexpr (Fp8Qk) {
            float amax = 0.0f;
            for (int j = 0; j < kDim; j += 16)
                for (int e = 0; e < 4; ++e) amax = fmaxf(amax, fabsf(bf(src[j + 4 * t + e])));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float inv = amax > 0.0f ? 448.0f / amax : 1.0f;
            scales[i] = amax > 0.0f ? amax / 448.0f : 1.0f;
            for (int k = 0; k < 4; ++k) {
                a[k][i] = ok[i] ? quant4(src + 32 * k + 4 * t, inv) : 0u;
                a[k][i + 2] = ok[i] ? quant4(src + 32 * k + 4 * t + 16, inv) : 0u;
            }
        } else {
            for (int k = 0; k < 8; ++k) {
                const auto* words = reinterpret_cast<const uint32_t*>(src + 16 * k + 2 * t);
                a[k][i] = ok[i] ? words[0] : 0u;
                a[k][i + 2] = ok[i] ? words[4] : 0u;
            }
        }
    }
}

template <bool Fp8Qk>
__device__ __forceinline__ void score(float (&s)[4], const uint32_t (&qa)[Fp8Qk ? 4 : 8][4],
                                     const uint16_t* ks, const uint8_t* raw, int j, int lane) {
    if constexpr (Fp8Qk) {
        const int key = 8 * j + (lane >> 2);
        const auto* krow = reinterpret_cast<const uint32_t*>(raw + key * kDim) + (lane & 3);
        for (int k = 0; k < 4; ++k) {
            const int swizzle = key & 7;
            mma4::mma_fp8(s, qa[k], krow[((2 * k) ^ swizzle) * 4], krow[((2 * k + 1) ^ swizzle) * 4]);
        }
    } else {
        for (int k = 0; k < 8; k += 2) {
            uint32_t b[4];
            qmm_frag::ldmatrix4(b, tf_common::smem(ks + piece(8 * j + (lane & 7), 2 * k + (lane >> 3))));
            qmm_frag::mma(s, qa[k][0], qa[k][1], qa[k][2], qa[k][3], b[0], b[1]);
            qmm_frag::mma(s, qa[k + 1][0], qa[k + 1][1], qa[k + 1][2], qa[k + 1][3], b[2], b[3]);
        }
    }
}

template <bool Fused>
__device__ __forceinline__ float relBias(const uint16_t* tab, const RelTile& rel, size_t row, int qrow,
                                        int d, int d0, bool live) {
    if (!live || d >= kExtent) return 0.0f;
    if constexpr (Fused) return bf(rel.scores[qrow * kBiasStride + d - d0]);
    return bf(tab[row * kExtent + d]);
}

// MiaAI Lab, Apache-2.0, MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold patch 0024, 98c2e59e, this file.
template <bool Native>
__device__ __forceinline__ uint4 expand8(const uint8_t* src, float scale) {
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200 && \
    (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1302)
    if constexpr (Native) {
        const uint64_t codes = *reinterpret_cast<const uint64_t*>(src);
        uint4 result;
        auto* words = reinterpret_cast<uint32_t*>(&result);
        for (int i = 0; i < 4; ++i) {
            const uint16_t pair = static_cast<uint16_t>(codes >> (16 * i));
            uint32_t widened;
            asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(widened) : "h"(pair));
            words[i] = pack(tobf(bf(widened) * scale), tobf(bf(widened >> 16) * scale));
        }
        return result;
    }
#endif
    return tf_kv_fp8::bf16x8(src, scale);
}

__device__ __forceinline__ void normalize(const float (&sc)[8][4], float (&mx)[2], float (&m)[2],
                                         float (&l)[2], uint32_t (&pk)[8][2], float (&acc)[16][4]) {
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
    for (int j = 0; j < 8; ++j) {
        uint16_t p[4];
        for (int e = 0; e < 4; ++e) {
            const int i = e >> 1;
            p[e] = tobf(exp2f(sc[j][e] - mu[i]));
            l[i] += bf(p[e]);
        }
        pk[j][0] = pack(p[0], p[1]);
        pk[j][1] = pack(p[2], p[3]);
    }
    for (int n = 0; n < 16; ++n) {
        acc[n][0] *= alpha[0];
        acc[n][1] *= alpha[0];
        acc[n][2] *= alpha[1];
        acc[n][3] *= alpha[1];
    }
}

}  // namespace ink2p
