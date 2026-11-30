// Inkling 2 Mini prefill: x3gm-style grouped mul1 EXL3, one FP32 chain per output.
#pragma once

#include <cuda_bf16.h>
#include "exl3_decode.cuh"
#include "common/cp_async.cuh"

namespace ink2_gm {

constexpr unsigned WARP = 0xffffffffu;
constexpr int BM = 64, NB = 8, COLS = 16 * NB, THREADS = 256;
constexpr int D = 2304, I = 1152;
using tf_exl3::fwht128;
using tf_exl3::HAD_SCALE;

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
__device__ __forceinline__ void mma_mxfp8(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2],
                                         uint32_t sfa, uint32_t sfb) {
    // Byte 0 of quad lanes 0/1 carries A scales for rows g/g+8. Quad lane 0 carries B's scale for column g.
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%12,%12}, {%11}, {%12,%12};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb),
          "h"(uint16_t{0}));
}

__device__ __forceinline__ int mx_scale(float amax) {
    if (amax == 0.f) return 127;
    // Smallest power of two that brings amax within E4M3's finite range.
    const uint32_t scaled = __float_as_uint(__fdiv_rn(amax, 448.f));
    return min(253, max(1, int((scaled + 0x007fffffu) >> 23)));
}

__device__ __forceinline__ float mx_inverse(int scale) {
    return __uint_as_float(uint32_t(254 - scale) << 23);
}

__device__ __forceinline__ uint16_t mx_pair(float x, float y) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(x), "f"(y));
    return out;
}

__device__ __forceinline__ float2 unpack(uint32_t bits) {
    return __half22float2(__halves2half2(__ushort_as_half(uint16_t(bits)), __ushort_as_half(uint16_t(bits >> 16))));
}

__device__ __forceinline__ float absmax(float2 v) { return fmaxf(fabsf(v.x), fabsf(v.y)); }

__device__ __forceinline__ uint32_t pack_weight(float2 lo, float2 hi, float inverse, int quad_lane) {
    const uint32_t pairs = uint32_t(mx_pair(lo.x * inverse, lo.y * inverse)) |
                           (uint32_t(mx_pair(hi.x * inverse, hi.y * inverse)) << 16);
    // FP16 holds two K-pairs per row, separated by 8. Each FP8 word takes adjacent pairs from two lanes.
    const int source = 2 * (quad_lane & 1);
    const uint32_t even = __shfl_sync(WARP, pairs, source, 4);
    const uint32_t odd = __shfl_sync(WARP, pairs, source + 1, 4);
    return quad_lane < 2 ? __byte_perm(even, odd, 0x5410) : __byte_perm(even, odd, 0x7632);
}

__device__ __forceinline__ int quantize_weight_row(uint32_t lo0, uint32_t hi0, uint32_t lo1, uint32_t hi1,
                                                  int quad_lane, uint32_t& a0, uint32_t& a1) {
    const float2 x = unpack(lo0), y = unpack(hi0), z = unpack(lo1), w = unpack(hi1);
    float amax = fmaxf(fmaxf(absmax(x), absmax(y)), fmaxf(absmax(z), absmax(w)));
    amax = fmaxf(amax, __shfl_xor_sync(WARP, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(WARP, amax, 2));
    const int scale = mx_scale(amax);
    const float inverse = mx_inverse(scale);
    a0 = pack_weight(x, y, inverse, quad_lane);
    a1 = pack_weight(z, w, inverse, quad_lane);
    return scale;
}

__device__ __forceinline__ uint32_t quantize_weight(const uint32_t (&lo)[4], const uint32_t (&hi)[4],
                                                    int quad_lane, uint32_t (&a)[4]) {
    const int scale0 = quantize_weight_row(lo[0], lo[2], hi[0], hi[2], quad_lane, a[0], a[2]);
    const int scale1 = quantize_weight_row(lo[1], lo[3], hi[1], hi[3], quad_lane, a[1], a[3]);
    return quad_lane == 0 ? scale0 : scale1;
}

__device__ __forceinline__ uint32_t max_half2(uint32_t a, uint32_t b) {
    uint32_t result;
    asm("max.f16x2 %0, %1, %2;" : "=r"(result) : "r"(a), "r"(b));
    return result;
}

__device__ __forceinline__ uint16_t pack_half2(uint32_t bits, uint32_t shift) {
    uint16_t result;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(result) : "r"(bits + shift));
    return result;
}

__device__ __forceinline__ uint32_t pack_mul1(uint32_t lo, uint32_t hi, uint32_t shift, int quad_lane) {
    const uint32_t pairs = uint32_t(pack_half2(lo, shift)) | (uint32_t(pack_half2(hi, shift)) << 16);
    const int source = 2 * (quad_lane & 1);
    const uint32_t even = __shfl_sync(WARP, pairs, source, 4);
    const uint32_t odd = __shfl_sync(WARP, pairs, source + 1, 4);
    return quad_lane < 2 ? __byte_perm(even, odd, 0x5410) : __byte_perm(even, odd, 0x7632);
}

// All 1021 mul1 byte sums yield normal FP16 magnitudes in [0.0018157958984375, 3.453125]. Times 2^6 they span
// [0.1162, 221]: normal E4M3 values (2^-6 .. 448) for every block, so one fixed E8M0 scale (2^-6) gives each weight the
// same 3-bit rounding and the same scaled product as the block's own amax scale did, without the amax search.
constexpr int kMul1Scale = 127 - 6;
__device__ __forceinline__ int quantize_mul1_row(uint32_t lo0, uint32_t hi0, uint32_t lo1, uint32_t hi1,
                                                int quad_lane, uint32_t& a0, uint32_t& a1) {
    // Scaling these normals up by 2^6 only raises their exponents. Neither half carries into the other.
    constexpr uint32_t shift = uint32_t(127 - kMul1Scale) * 0x04000400u;
    a0 = pack_mul1(lo0, hi0, shift, quad_lane);
    a1 = pack_mul1(lo1, hi1, shift, quad_lane);
    return kMul1Scale;
}

// The wide kernels' A fragment from a lane's own decoded values (activations in store_mx<true> order): rows g / g + 8
// take their k16 halves' pairs (2t, 2t + 1) and (2t + 8, 2t + 9) as four E4M3 bytes, no shuffles.
__device__ __forceinline__ int pack_mul1_direct(const uint32_t (&lo)[4], const uint32_t (&hi)[4], uint32_t (&a)[4]) {
    constexpr uint32_t shift = uint32_t(127 - kMul1Scale) * 0x04000400u;
    a[0] = uint32_t(pack_half2(lo[0], shift)) | (uint32_t(pack_half2(lo[2], shift)) << 16);
    a[1] = uint32_t(pack_half2(lo[1], shift)) | (uint32_t(pack_half2(lo[3], shift)) << 16);
    a[2] = uint32_t(pack_half2(hi[0], shift)) | (uint32_t(pack_half2(hi[2], shift)) << 16);
    a[3] = uint32_t(pack_half2(hi[1], shift)) | (uint32_t(pack_half2(hi[3], shift)) << 16);
    return kMul1Scale;
}

__device__ __forceinline__ uint32_t quantize_mul1(const uint32_t (&lo)[4], const uint32_t (&hi)[4],
                                                  int quad_lane, uint32_t (&a)[4]) {
    const int scale0 = quantize_mul1_row(lo[0], lo[2], hi[0], hi[2], quad_lane, a[0], a[2]);
    const int scale1 = quantize_mul1_row(lo[1], lo[3], hi[1], hi[3], quad_lane, a[1], a[3]);
    return quad_lane == 0 ? scale0 : scale1;
}

// Permuted: within each 32-element block, element k goes to byte 16 (k / 16) + 4 (k % 8 / 2) + 2 (k % 16 / 8) + k % 2,
// the order in which the wide kernels' trellis decode leaves a quad lane's weights (see pack_mul1_direct): their MMA
// then takes its A fragment without cross-lane shuffles. The same block permutation of both operands keeps every
// product; only the order of the k terms inside the MMA changes.
template <bool Permuted = false>
__device__ __forceinline__ void store_mx(uint8_t* data, uint8_t* scales, const float (&v)[4], int lane) {
    float amax = HAD_SCALE * fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int mask = 1; mask < 8; mask *= 2) amax = fmaxf(amax, __shfl_xor_sync(WARP, amax, mask));
    const int scale = mx_scale(amax);
    const float inverse = HAD_SCALE * mx_inverse(scale);
    const uint16_t lo = mx_pair(v[0] * inverse, v[1] * inverse), hi = mx_pair(v[2] * inverse, v[3] * inverse);
    if constexpr (Permuted) {
        const int l = lane & 7;
        uint8_t* at = data + 32 * (lane >> 3) + 16 * (l >> 2) + 8 * (l & 1) + 2 * ((l >> 1) & 1);
        *reinterpret_cast<uint16_t*>(at) = lo;
        *reinterpret_cast<uint16_t*>(at + 4) = hi;
    } else {
        reinterpret_cast<uint32_t*>(data)[lane] = uint32_t(lo) | (uint32_t(hi) << 16);
    }
    if ((lane & 7) == 0) scales[lane / 8] = uint8_t(scale);
}
#endif

struct RotArgs {
    const uint16_t* x;
    const int* pick;
    const half* suh_g;
    const half* suh_u;
    uint8_t* xg;
    uint8_t* xu;
    int stride, dtype, slots, experts, pairs;
    int permute;  // MXFP8 rows for the wide kernels: store_mx<true>
};

struct ProjectArgs {
    const uint8_t* x0;
    const uint8_t* x1;
    const uint32_t* const* t0;
    const uint32_t* const* t1;
    const int* k2_0;
    const int* k2_1;
    const int* items;
    const int* counts;
    const int* members;
    const half* sv0;
    const half* sv1;
    const half* suh_d;
    uint8_t* xd;
    const float* wts;
    float* out;
    int experts, slots, pairs;
    float gate_cap, up_cap;
};

// The 16-bit windows of four consecutive trellis values end in the same two-word run.
struct Run {
    int hi, lo, shift;
};

struct DecodeMap {
    Run first, second;
    int k2;

    __device__ static Run locate(int end, int words) {
        const int high = (end - 1) >> 5;
        return {high, high == 0 ? words - 1 : high - 1, 32 * (high + 1) - end};
    }

    __device__ DecodeMap(int width, int lane) : k2(width) {
        first = locate((4 * lane + 2) * k2, 4 * k2);
        second = locate((4 * lane + 4) * k2, 4 * k2);
    }
};

template <int Fixed = 0>
__device__ __forceinline__ void decode_run(const uint32_t* tile, Run loc, int width, uint32_t& lo, uint32_t& hi) {
    const int k2 = Fixed ? Fixed : width;
    const int half = (k2 + 1) / 2;
    const uint32_t x = tile[loc.hi], y = tile[loc.lo];
    const uint32_t bits = __funnelshift_r(x, y, loc.shift);
    uint32_t first = bits >> (k2 + half);
    if constexpr (Fixed == 0) {
        // 5.5 and 6 bpw put the first window of a four-value run across bit 32.
        if (k2 >= 11) first = __funnelshift_r(bits, y >> loc.shift, k2 + half);
    }
    lo = tf_exl3::decode2<tf_exl3::CB_MUL1>(first & 0xffffu, (bits >> k2) & 0xffffu);
    hi = tf_exl3::decode2<tf_exl3::CB_MUL1>((bits >> half) & 0xffffu, bits & 0xffffu);
}

// K2 > 0: the trellis width is fixed at compile time (no width switch).
template <int K2>
__device__ __forceinline__ void decodeAt(const uint32_t* tile, const DecodeMap& map, uint32_t (&a)[4]);

__device__ __forceinline__ void decode(const uint32_t* tile, const DecodeMap& map, uint32_t (&a)[4]) {
    // Width is warp-uniform, with independent width selection for gate and up.
    switch (map.k2) {
        case 8:
            decode_run<8>(tile, map.first, 8, a[0], a[2]);
            decode_run<8>(tile, map.second, 8, a[1], a[3]);
            break;
        case 6:
            decode_run<6>(tile, map.first, 6, a[0], a[2]);
            decode_run<6>(tile, map.second, 6, a[1], a[3]);
            break;
        default:
            decode_run(tile, map.first, map.k2, a[0], a[2]);
            decode_run(tile, map.second, map.k2, a[1], a[3]);
            break;
    }
}

template <int MATS, bool MX, int Rows>
struct Config {
    // One FP16 k16 tile per stage keeps the whole 3-stage ring within two-CTA shared memory limits.
    static constexpr int KS = MX ? 2 : 1, K = MATS == 2 ? D : I, N = MATS == 2 ? I : D;
    static constexpr int MTL = MATS, WPM = 8 / MATS, CHUNKS = NB * 12;
    static constexpr int X_BYTES = MATS * Rows * 32, W_BYTES = MATS * KS * CHUNKS * 16;
    static constexpr int STAGE = X_BYTES + W_BYTES;
    // MXFP8 activation scales: one 4-byte word holds a row's scales for four K steps; two words in flight.
    static constexpr int SCALES = MX ? 2 * MATS * Rows * 4 : 0;
    static constexpr int ER = 32, LDE = COLS + 4;
    static constexpr int EPI = MATS * ER * LDE * sizeof(float);
    static constexpr int SHARED = 3 * STAGE + SCALES > EPI ? 3 * STAGE + SCALES : EPI;
};

__device__ __forceinline__ void store_f16(uint8_t* dst, const float (&v)[4]) {
    auto* o = reinterpret_cast<half2*>(dst);
    o[0] = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
    o[1] = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
}

__device__ __forceinline__ int swizzle(int row) { return (row >> 2) & 1; }

template <int MATS, bool MX, int Rows>
__device__ __forceinline__ void load_stage(uint8_t* stage, uint8_t* scales, int step, int col, const int* members,
                                          const uint8_t* x, const uint32_t* w, int k2, int pairs) {
    using C = Config<MATS, MX, Rows>;
    const int tid = threadIdx.x;
    constexpr int Loaders = THREADS / MATS;
    const int mat = tid / Loaders;
#pragma unroll
    for (int i = tid % Loaders; i < Rows * 2; i += Loaders) {
        const int row = i >> 1, chunk = i & 1;
        const int pair = members[row];
        const uint8_t* src = x + (pair < 0 ? 0 : size_t(pair) * C::K * (MX ? 1 : 2) + 32 * step + 16 * chunk);
        tf_common::cp16z(stage + (mat * Rows + row) * 32 + 16 * (chunk ^ swizzle(row)), src, pair >= 0);
        if constexpr (MX) {
            // Asynchronous like the data: a synchronous byte load here stalled every K step on DRAM latency.
            // K / 32 is a multiple of 4, so a row's four-step word is 4-byte aligned. Absent rows read zero scales
            // over zero data, and their outputs are never stored.
            if (chunk == 0 && (step & 3) == 0)
                tf_common::cp4z(scales + ((((step >> 2) & 1) * MATS + mat) * Rows + row) * 4,
                                x + size_t(pairs) * C::K + size_t(pair < 0 ? 0 : pair) * (C::K / 32) + step, pair >= 0);
        }
    }
    const int j = tid % (THREADS / MATS);
    if (j < NB * k2) {
        auto* dst = reinterpret_cast<uint32_t*>(stage + C::X_BYTES);
        const int mat = tid / (THREADS / MATS);
#pragma unroll
        for (int k = 0; k < C::KS; ++k) {
            const size_t tile = (step * C::KS + k) * (C::N / 16) + col * NB;
            tf_common::cp16(dst + ((mat * C::KS + k) * C::CHUNKS + j) * 4, w + 4 * (tile * k2 + j));
        }
    }
}

template <int K2>
__device__ __forceinline__ void decodeAt(const uint32_t* tile, const DecodeMap& map, uint32_t (&a)[4]) {
    if constexpr (K2 == 0) {
        decode(tile, map, a);
    } else {
        decode_run<K2>(tile, map.first, K2, a[0], a[2]);
        decode_run<K2>(tile, map.second, K2, a[1], a[3]);
    }
}

template <int MATS, bool MX, int Rows, int K2 = 0>
__device__ __forceinline__ void mma_stage(const uint8_t* stage, const uint8_t* scales, int step, const DecodeMap& map,
                                         int mat, int slice, int n8, int lane, float (&acc)[MATS][Rows / 8][4]) {
    using C = Config<MATS, MX, Rows>;
    const int k2 = K2 ? K2 : map.k2;
    const uint8_t* x = stage + mat * Rows * 32;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(stage + C::X_BYTES) +
                        mat * C::KS * C::CHUNKS * 4 + slice * C::MTL * k2 * 4;
    if constexpr (MX) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
        const int g = lane >> 2, t = lane & 3;
        const uint8_t* sf = scales + ((((step >> 2) & 1) * MATS + mat) * Rows) * 4 + (step & 3);
        uint32_t a[C::MTL][4], sfa[C::MTL];
#pragma unroll
        for (int m = 0; m < C::MTL; ++m) {
            uint32_t lo[4], hi[4];
            decodeAt<K2>(w + m * k2 * 4, map, lo);
            decodeAt<K2>(w + (C::CHUNKS + m * k2) * 4, map, hi);
            if constexpr (Rows > BM) sfa[m] = pack_mul1_direct(lo, hi, a[m]);
            else sfa[m] = quantize_weight(lo, hi, t, a[m]);
        }
#pragma unroll
        for (int n = 0; n < Rows / 8; ++n) {
            if (n < n8) {
                const int row = n * 8 + g;
                const auto* p = reinterpret_cast<const uint32_t*>(x + row * 32);
                const uint32_t b[2]{p[4 * swizzle(row) + t], p[4 * (1 ^ swizzle(row)) + t]};
                const uint32_t sfb = sf[row * 4];
#pragma unroll
                for (int m = 0; m < C::MTL; ++m) mma_mxfp8(acc[m][n], a[m], b, sfa[m], sfb);
            }
        }
#endif
    } else {
        uint32_t a[C::MTL][4];
#pragma unroll
        for (int m = 0; m < C::MTL; ++m) decodeAt<K2>(w + m * k2 * 4, map, a[m]);
        const int r = lane & 7, chunk = ((lane >> 3) & 1) ^ swizzle(r);
#pragma unroll
        for (int n = 0; n < Rows / 8; ++n) {
            if (n < n8) {
                uint32_t b[2];
                qmm_frag::ldmatrix2(b, reinterpret_cast<const half*>(x + (n * 8 + r) * 32 + chunk * 16));
#pragma unroll
                for (int m = 0; m < C::MTL; ++m) tf_exl3::mma16816(acc[m][n], a[m], b);
            }
        }
    }
}

template <bool Ordered>
__device__ __forceinline__ void down_store(
    const ProjectArgs& a, int pair, int col, int lane, const float (&v)[4]) {
    const float4 value = make_float4(v[0], v[1], v[2], v[3]);
    if constexpr (Ordered) {
        // One writer per slot. Keep each column tile contiguous across the slots.
        *reinterpret_cast<float4*>(a.out + (size_t(col) * a.pairs + pair) * COLS + 4 * lane) = value;
    } else {
        atomicAdd(reinterpret_cast<float4*>(a.out + size_t(pair / a.slots) * D + col * COLS + 4 * lane), value);
    }
}

template <int MATS, bool MX, int Rows, bool Ordered>
__device__ __forceinline__ void epilogue(const ProjectArgs& a, float* ep, const int* members, int cnt, int expert,
                                        int col, int mat, int slice, int lane, const float (&acc)[MATS][Rows / 8][4]) {
    using C = Config<MATS, MX, Rows>;
    const int g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
#pragma unroll
    for (int part = 0; part < (Rows + C::ER - 1) / C::ER; ++part) {
        if (part * C::ER >= cnt) break;
        if (part) __syncthreads();
#pragma unroll
        for (int n = 0; n < C::ER / 8; ++n) {
            if (part * (C::ER / 8) + n >= Rows / 8) break;
            float* p = ep + (mat * C::ER + 8 * n + 2 * t) * C::LDE + slice * C::MTL * 16 + g;
#pragma unroll
            for (int m = 0; m < C::MTL; ++m) {
                const float* d = acc[m][part * (C::ER / 8) + n];
                p[16 * m] = d[0];
                p[16 * m + C::LDE] = d[1];
                p[16 * m + 8] = d[2];
                p[16 * m + C::LDE + 8] = d[3];
            }
        }
        __syncthreads();
        for (int r = warp; r < C::ER && part * C::ER + r < cnt; r += THREADS / 32) {
            const int pair = members[part * C::ER + r];
            const int c = col * COLS + 4 * lane, e = expert * C::N + c;
            float v[4];
            *reinterpret_cast<float4*>(v) = *reinterpret_cast<const float4*>(ep + r * C::LDE + 4 * lane);
            fwht128(v, lane);
            if constexpr (MATS == 2) {
                float u[4];
                *reinterpret_cast<float4*>(u) =
                    *reinterpret_cast<const float4*>(ep + (C::ER + r) * C::LDE + 4 * lane);
                fwht128(u, lane);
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
                if constexpr (MX) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
                    store_mx<(Rows > BM)>(a.xd + size_t(pair) * C::N + col * COLS,
                             a.xd + size_t(a.pairs) * C::N + size_t(pair) * (C::N / 32) + col * 4, v, lane);
#endif
                } else {
                    store_f16(a.xd + (size_t(pair) * C::N + c) * 2, v);
                }
            } else {
                // The plan stores flat pair indices. The original token is pair / slots.
                const float weight = a.wts[pair];
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * __half2float(a.sv0[e + j]) * weight;
                down_store<Ordered>(a, pair, col, lane, v);
            }
        }
    }
}

template <int MATS, bool MX, int Rows, bool Ordered = false, int K2 = 0>
__device__ __forceinline__ void project(const ProjectArgs& a, uint8_t* ring, int* members) {
    using C = Config<MATS, MX, Rows>;
    // Column blocks of one item are adjacent in launch order, so its activation rows are re-read from L2.
    const int item = blockIdx.y, col = blockIdx.x;
    if (item >= a.counts[0]) return;
    const int expert = a.items[3 * item];
    if (expert >= a.experts) return;
    const int off = a.items[3 * item + 1], cnt = a.items[3 * item + 2];
    const int tid = threadIdx.x, lane = tid & 31;
    const int mat = (tid >> 5) / C::WPM, slice = (tid >> 5) % C::WPM;
    const int k2 = K2 ? K2 : (mat ? a.k2_1 : a.k2_0)[expert];  // K2: the launcher checked every expert's width
    const uint32_t* w = (mat ? a.t1 : a.t0)[expert];
    const uint8_t* x = mat ? a.x1 : a.x0;
    if (tid < Rows) members[tid] = tid < cnt ? a.members[off + tid] : -1;
    __syncthreads();
    const DecodeMap map(k2, lane);
    constexpr int steps = C::K / (16 * C::KS);
    float acc[MATS][Rows / 8][4] = {};
    uint8_t* scales = ring + 3 * C::STAGE;
    for (int stage = 0; stage < 2; ++stage) {
        load_stage<MATS, MX, Rows>(ring + stage * C::STAGE, scales, stage, col, members, x, w, k2, a.pairs);
        tf_common::cp_commit();
    }
    tf_common::cp_wait<1>();
    __syncthreads();
    for (int s = 0; s < steps; ++s) {
        // Step s + 2 refills the scale word of steps s + 2 .. s + 5 only when s + 2 starts a group of four; the
        // other word still serves steps s .. s + 1, and the last reader of the refilled one passed a barrier.
        if (s + 2 < steps)
            load_stage<MATS, MX, Rows>(ring + (s + 2) % 3 * C::STAGE, scales, s + 2, col, members, x, w, k2, a.pairs);
        tf_common::cp_commit();
        mma_stage<MATS, MX, Rows, K2>(ring + s % 3 * C::STAGE, scales, s, map, mat, slice, (cnt + 7) / 8, lane, acc);
        tf_common::cp_wait<1>();
        __syncthreads();
    }
    epilogue<MATS, MX, Rows, Ordered>(a, reinterpret_cast<float*>(ring), members, cnt, expert, col, mat, slice, lane, acc);
}

template <bool MX>
__device__ __forceinline__ void rotate(const RotArgs& a) {
    // One CTA a (pair, matrix), a warp a 128-column chunk (D / COLS warps).
    const int pair = blockIdx.x, col = threadIdx.x >> 5, mat = blockIdx.z, lane = threadIdx.x & 31;
    const int expert = a.pick[pair];
    if (expert < 0 || expert >= a.experts) return;
    const int c = col * COLS + 4 * lane;
    const uint16_t* src = a.x + size_t(pair / a.slots) * a.stride + c;
    const half* suh = (mat ? a.suh_u : a.suh_g) + expert * D + c;
    uint8_t* dst = mat ? a.xu : a.xg;
    // 8-byte loads: c is a multiple of 4 and the row stride and D are multiples of 4 elements.
    const uint2 xs = *reinterpret_cast<const uint2*>(src), ss = *reinterpret_cast<const uint2*>(suh);
    const uint16_t xv[4] = {uint16_t(xs.x), uint16_t(xs.x >> 16), uint16_t(xs.y), uint16_t(xs.y >> 16)};
    const uint16_t sv[4] = {uint16_t(ss.x), uint16_t(ss.x >> 16), uint16_t(ss.y), uint16_t(ss.y >> 16)};
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float x = a.dtype == 1 ? __bfloat162float(__ushort_as_bfloat16(xv[j])) : __half2float(__ushort_as_half(xv[j]));
        v[j] = x * __half2float(__ushort_as_half(sv[j]));
    }
    fwht128(v, lane);
    if constexpr (MX) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
        uint8_t* data = dst + size_t(pair) * D + col * COLS;
        uint8_t* scales = dst + size_t(a.pairs) * D + size_t(pair) * (D / 32) + col * 4;
        if (a.permute) store_mx<true>(data, scales, v, lane);
        else store_mx(data, scales, v, lane);
#endif
    } else {
        store_f16(dst + (size_t(pair) * D + c) * 2, v);
    }
}

}  // namespace ink2_gm
