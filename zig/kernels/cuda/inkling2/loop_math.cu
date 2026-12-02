// Inkling 2 Mini: raw block residuals, two-bank messages, rank-64 gates and three-input QKV projection.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_pipeline.h>

namespace ink2l {

constexpr int kRank = 64;
constexpr int kMaxBlocks = 8;
constexpr int kMaxQueries = 3;

__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }
__device__ __forceinline__ uint16_t tobf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ float bfr(float f) { return bf(tobf(f)); }

__device__ __forceinline__ float warpSum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// 512-thread reduction over 16 warps in a fixed order: warp butterfly, then warp 0 over the 16 partials.
template <int N>
__device__ __forceinline__ void blockSums16(float (&v)[N], float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    for (int i = 0; i < N; ++i) v[i] = warpSum(v[i]);
    __syncthreads();
    if (lane == 0)
        for (int i = 0; i < N; ++i) sh[i * 16 + w] = v[i];
    __syncthreads();
    for (int i = 0; i < N; ++i) {
        const float t = lane < 16 ? sh[i * 16 + lane] : 0.0f;
        v[i] = __shfl_sync(0xffffffffu, warpSum(t), 0);
    }
}

// Every call has the same reduction tree: lanes' strided chains, each warp's butterfly, then warp 0 over partials.
template <int N>
__device__ __forceinline__ void blockSums(float (&v)[N], float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int i = 0; i < N; ++i) v[i] = warpSum(v[i]);
    __syncthreads();
    if (lane == 0)
        for (int i = 0; i < N; ++i) sh[i * 32 + w] = v[i];
    __syncthreads();
    for (int i = 0; i < N; ++i) {
        const float t = lane < nw ? sh[i * 32 + lane] : 0.0f;
        v[i] = __shfl_sync(0xffffffffu, warpSum(t), 0);
    }
}

// A14(a): Mini's queried residual and message dot products scale after the dot, by binary32(1 / 48).
__device__ __forceinline__ float queryScale(int c) {
    return c == 2304 ? 1.0f / 48.0f : rsqrtf(static_cast<float>(c));
}

__device__ __forceinline__ void softmax2(float l0, float l1, float* w) {
    const float m = fmaxf(l0, l1);
    const float e0 = expf(l0 - m), e1 = expf(l1 - m);
    const float d = __fadd_rn(e0, e1);
    w[0] = __fdiv_rn(e0, d);
    w[1] = __fdiv_rn(e1, d);
}

struct ArArgs {
    const uint16_t* blocks[kMaxBlocks];  // bf16 [rows, C], one completed state a pointer
    const void* partial;                 // the final source, BF16 or FP32 according to partial_bf16
    const float* query;                  // fp32 [nq, C]
    float* out;                          // fp32 [nq, rows, C], deliberately neither normalized nor rounded
    int n_blocks, partial_bf16, nq, rows, C;
    float eps;
};

// Single-stage all-column SMEM copy for ar (C <= 2304, C % 8 == 0), falling back to coalesced scalar on unaligned slices.
__device__ __forceinline__ void arStage(const ArArgs& a, size_t row, uint16_t* sb, unsigned char* sp) {
    const int C = a.C;
    const int pe = a.partial_bf16 ? 2 : 4;
    bool align16 = (((reinterpret_cast<uintptr_t>(a.partial) + row * C * pe) & 15u) == 0);
    for (int j = 0; j < a.n_blocks; ++j)
        align16 &= (((reinterpret_cast<uintptr_t>(a.blocks[j]) + row * C * 2) & 15u) == 0);
    if (align16) {
        const int chunks = C / 8;
        for (int j = 0; j < a.n_blocks; ++j)
            for (int i = threadIdx.x; i < chunks; i += blockDim.x)
                __pipeline_memcpy_async(sb + static_cast<size_t>(j) * C + i * 8, a.blocks[j] + row * C + i * 8, 16);
        const unsigned char* p = static_cast<const unsigned char*>(a.partial) + row * C * pe;
        for (int i = threadIdx.x; i < C * pe / 16; i += blockDim.x) __pipeline_memcpy_async(sp + i * 16, p + i * 16, 16);
        __pipeline_commit();
        __pipeline_wait_prior(0);
    } else {
        for (int j = 0; j < a.n_blocks; ++j)
            for (int c = threadIdx.x; c < C; c += blockDim.x)
                sb[static_cast<size_t>(j) * C + c] = a.blocks[j][row * C + c];
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            if (a.partial_bf16)
                reinterpret_cast<uint16_t*>(sp)[c] = static_cast<const uint16_t*>(a.partial)[row * C + c];
            else
                reinterpret_cast<float*>(sp)[c] = static_cast<const float*>(a.partial)[row * C + c];
        }
    }
    __syncthreads();
}

// The AR half of Small's residual mix, without its fused RMSNorm. Needed before Mini's controller, not just after it.
template <int Copies = 1, bool WriteInv = false>
__device__ void ar(const ArArgs& a, float* inv_h = nullptr) {  // by reference: indexing a by-value copy put it in local memory
    constexpr int kArCache = 5;
    constexpr int kV = (kMaxBlocks + 1) * kMaxQueries;
    __shared__ float sh[16 * kV];
    __shared__ float wts[kMaxQueries][kMaxBlocks + 1];
    __shared__ float rr[kMaxBlocks + 1];
    extern __shared__ __align__(16) unsigned char smem[];
    const size_t row = blockIdx.x;
    const int n = a.n_blocks + 1;
    if (a.C <= 2304 && (a.C & 7) == 0 && a.n_blocks >= 0 && a.n_blocks <= kMaxBlocks) {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        uint16_t* sb = reinterpret_cast<uint16_t*>(smem);
        unsigned char* sp = smem + static_cast<size_t>(a.n_blocks) * a.C * 2;
        arStage(a, row, sb, sp);
        auto smem_entry = [&](int j, int c) -> float {
            if (j < a.n_blocks) return bf(sb[static_cast<size_t>(j) * a.C + c]);
            return a.partial_bf16 ? bf(reinterpret_cast<const uint16_t*>(sp)[c])
                                  : reinterpret_cast<const float*>(sp)[c];
        };
        for (int j = 0; j < n; ++j) {
            float ss = 0.0f;
#pragma unroll
            for (int k = 0; k < kArCache; ++k) {
                const int c = threadIdx.x + k * 512;
                if (c < a.C) {
                    const float x = smem_entry(j, c);
                    ss = __fmaf_rn(x, x, ss);
                }
            }
            ss = warpSum(ss);
            if (lane == 0) sh[j * 16 + warp] = ss;
        }
        __syncthreads();
        if (warp < n) {
            const float s_tot = warpSum(lane < 16 ? sh[warp * 16 + lane] : 0.0f);
            if (lane == 0) rr[warp] = rsqrtf(__fadd_rn(__fdiv_rn(s_tot, static_cast<float>(a.C)), a.eps));
        }
        __syncthreads();
        for (int j = 0; j < n; ++j) {
            const float rj = rr[j];
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
#pragma unroll
            for (int k = 0; k < kArCache; ++k) {
                const int c = threadIdx.x + k * 512;
                if (c < a.C) {
                    const float normalized = __fmul_rn(smem_entry(j, c), rj);
                    d0 = __fmaf_rn(__ldg(&a.query[c]), normalized, d0);
                    if (a.nq > 1) d1 = __fmaf_rn(__ldg(&a.query[static_cast<size_t>(a.C) + c]), normalized, d1);
                    if (a.nq > 2) d2 = __fmaf_rn(__ldg(&a.query[static_cast<size_t>(2) * a.C + c]), normalized, d2);
                }
            }
            d0 = warpSum(d0);
            if (a.nq > 1) d1 = warpSum(d1);
            if (a.nq > 2) d2 = warpSum(d2);
            if (lane == 0) {
                sh[(j * kMaxQueries + 0) * 16 + warp] = d0;
                if (a.nq > 1) sh[(j * kMaxQueries + 1) * 16 + warp] = d1;
                if (a.nq > 2) sh[(j * kMaxQueries + 2) * 16 + warp] = d2;
            }
        }
        __syncthreads();
        if (warp < n) {
            const float qs = queryScale(a.C);
            for (int q = 0; q < a.nq; ++q) {
                const float dt = warpSum(lane < 16 ? sh[(warp * kMaxQueries + q) * 16 + lane] : 0.0f);
                if (lane == 0) wts[q][warp] = __fmul_rn(dt, qs);
            }
        }
        __syncthreads();
        if (threadIdx.x < a.nq) {
            float* l = wts[threadIdx.x];
            float m = -INFINITY, d = 0.0f;
            for (int j = 0; j < n; ++j) m = fmaxf(m, l[j]);
            for (int j = 0; j < n; ++j) d = __fadd_rn(d, expf(l[j] - m));
            for (int j = 0; j < n; ++j) l[j] = __fdiv_rn(expf(l[j] - m), d);
        }
        __syncthreads();
        float ss_h[kMaxQueries] = {0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < kArCache; ++k) {
            const int c = threadIdx.x + k * 512;
            if (c >= a.C) break;
            float h[kMaxQueries] = {0.0f, 0.0f, 0.0f};
            for (int j = 0; j < n; ++j) {
                const float z = __fmul_rn(smem_entry(j, c), rr[j]);
#pragma unroll
                for (int q = 0; q < kMaxQueries; ++q)
                    if (q < a.nq) h[q] = __fmaf_rn(wts[q][j], z, h[q]);
            }
#pragma unroll
            for (int q = 0; q < kMaxQueries; ++q) {
                if (q >= a.nq) break;
                if constexpr (WriteInv) ss_h[q] = __fmaf_rn(h[q], h[q], ss_h[q]);
                float* out = a.out + (static_cast<size_t>(q) * a.rows + row) * a.C;
#pragma unroll
                for (int copy = 0; copy < Copies; ++copy)
                    out[static_cast<size_t>(copy) * a.rows * a.C + c] = h[q];
            }
        }
        if constexpr (WriteInv) {
            blockSums16<kMaxQueries>(ss_h, sh);
            if (threadIdx.x < a.nq)
                inv_h[static_cast<size_t>(threadIdx.x) * a.rows + row] =
                    rsqrtf(__fadd_rn(__fdiv_rn(ss_h[threadIdx.x], static_cast<float>(a.C)), a.eps));
        }
        return;
    }
    auto entry = [&](int j, int c) -> float {
        if (j < a.n_blocks) return bf(a.blocks[j][row * a.C + c]);
        return a.partial_bf16 ? bf(static_cast<const uint16_t*>(a.partial)[row * a.C + c])
                              : static_cast<const float*>(a.partial)[row * a.C + c];
    };
    if (a.C <= kArCache * 512) {
        for (int j = 0; j < n; ++j) {
            float xv[kArCache];
            float ss[1] = {0.0f};
#pragma unroll
            for (int k = 0; k < kArCache; ++k) {
                const int c = threadIdx.x + k * 512;
                const float x = c < a.C ? entry(j, c) : 0.0f;
                xv[k] = x;
                if (c < a.C) ss[0] = __fmaf_rn(x, x, ss[0]);
            }
            blockSums16<1>(ss, sh);
            const float rj = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(a.C)), a.eps));
            if (threadIdx.x == 0) rr[j] = rj;
            float dots[kMaxQueries] = {0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int k = 0; k < kArCache; ++k) {
                const int c = threadIdx.x + k * 512;
                if (c < a.C) {
                    const float normalized = __fmul_rn(xv[k], rj);
#pragma unroll
                    for (int q = 0; q < kMaxQueries; ++q)
                        if (q < a.nq) dots[q] = __fmaf_rn(a.query[static_cast<size_t>(q) * a.C + c], normalized, dots[q]);
                }
            }
            blockSums16<kMaxQueries>(dots, sh);
            if (threadIdx.x == 0)
#pragma unroll
                for (int q = 0; q < kMaxQueries; ++q)
                    if (q < a.nq) wts[q][j] = __fmul_rn(dots[q], queryScale(a.C));
        }
        __syncthreads();
        if (threadIdx.x < a.nq) {
            float* l = wts[threadIdx.x];
            float m = -INFINITY, d = 0.0f;
            for (int j = 0; j < n; ++j) m = fmaxf(m, l[j]);
            for (int j = 0; j < n; ++j) d = __fadd_rn(d, expf(l[j] - m));
            for (int j = 0; j < n; ++j) l[j] = __fdiv_rn(expf(l[j] - m), d);
        }
        __syncthreads();
        float ss_h[kMaxQueries] = {0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < kArCache; ++k) {
            const int c = threadIdx.x + k * 512;
            if (c >= a.C) break;
            float h[kMaxQueries] = {0.0f, 0.0f, 0.0f};
            for (int j = 0; j < n; ++j) {
                const float z = __fmul_rn(entry(j, c), rr[j]);
#pragma unroll
                for (int q = 0; q < kMaxQueries; ++q)
                    if (q < a.nq) h[q] = __fmaf_rn(wts[q][j], z, h[q]);
            }
#pragma unroll
            for (int q = 0; q < kMaxQueries; ++q) {
                if (q >= a.nq) break;
                if constexpr (WriteInv) ss_h[q] = __fmaf_rn(h[q], h[q], ss_h[q]);
                float* out = a.out + (static_cast<size_t>(q) * a.rows + row) * a.C;
#pragma unroll
                for (int copy = 0; copy < Copies; ++copy)
                    out[static_cast<size_t>(copy) * a.rows * a.C + c] = h[q];
            }
        }
        if constexpr (WriteInv) {
            blockSums16<kMaxQueries>(ss_h, sh);
            if (threadIdx.x < a.nq)
                inv_h[static_cast<size_t>(threadIdx.x) * a.rows + row] =
                    rsqrtf(__fadd_rn(__fdiv_rn(ss_h[threadIdx.x], static_cast<float>(a.C)), a.eps));
        }
        return;
    }
    for (int j = 0; j < n; ++j) {
        float ss[1] = {0.0f};
        for (int c = threadIdx.x; c < a.C; c += blockDim.x) {
            const float x = entry(j, c);
            ss[0] = __fmaf_rn(x, x, ss[0]);
        }
        blockSums16<1>(ss, sh);
        if (threadIdx.x == 0) rr[j] = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(a.C)), a.eps));
    }
    __syncthreads();
    for (int j = 0; j < n; ++j) {
        float dots[kMaxQueries] = {0.0f, 0.0f, 0.0f};
        for (int c = threadIdx.x; c < a.C; c += blockDim.x) {
            const float normalized = __fmul_rn(entry(j, c), rr[j]);
            // Constant indices keep dots[] in registers.
#pragma unroll
            for (int q = 0; q < kMaxQueries; ++q)
                if (q < a.nq) dots[q] = __fmaf_rn(a.query[static_cast<size_t>(q) * a.C + c], normalized, dots[q]);
        }
        blockSums16<kMaxQueries>(dots, sh);
        if (threadIdx.x == 0)
#pragma unroll
            for (int q = 0; q < kMaxQueries; ++q)
                if (q < a.nq) wts[q][j] = __fmul_rn(dots[q], queryScale(a.C));
    }
    __syncthreads();
    if (threadIdx.x < a.nq) {
        float* l = wts[threadIdx.x];
        float m = -INFINITY, d = 0.0f;
        for (int j = 0; j < n; ++j) m = fmaxf(m, l[j]);
        for (int j = 0; j < n; ++j) d = __fadd_rn(d, expf(l[j] - m));
        for (int j = 0; j < n; ++j) l[j] = __fdiv_rn(expf(l[j] - m), d);
    }
    __syncthreads();
    for (int q = 0; q < a.nq; ++q) {
        float* out = a.out + (static_cast<size_t>(q) * a.rows + row) * a.C;
        float ss = 0.0f;
        for (int c = threadIdx.x; c < a.C; c += blockDim.x) {
            float h = 0.0f;
            for (int j = 0; j < n; ++j) {
                const float z = __fmul_rn(entry(j, c), rr[j]);
                h = __fmaf_rn(wts[q][j], z, h);
            }
            if constexpr (WriteInv) ss = __fmaf_rn(h, h, ss);
#pragma unroll
            for (int copy = 0; copy < Copies; ++copy)
                out[static_cast<size_t>(copy) * a.rows * a.C + c] = h;
        }
        if constexpr (WriteInv) {
            float s1[1] = {ss};
            blockSums16<1>(s1, sh);
            if (threadIdx.x == 0)
                inv_h[static_cast<size_t>(q) * a.rows + row] =
                    rsqrtf(__fadd_rn(__fdiv_rn(s1[0], static_cast<float>(a.C)), a.eps));
        }
    }
}

}  // namespace ink2l

extern "C" __global__ void __launch_bounds__(512) tf_ink2_loop_ar(const __grid_constant__ ink2l::ArArgs a) {
    ink2l::ar(a);
}

extern "C" __global__ void __launch_bounds__(512, 2) tf_ink2_loop_ar_inv(const __grid_constant__ ink2l::ArArgs a, float* inv_h) {
    ink2l::ar<1, true>(a, inv_h);
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 1200
extern "C" __global__ void __launch_bounds__(512) tf_ink2_loop_ar_broadcast(const __grid_constant__ ink2l::ArArgs a) {
    ink2l::ar<3>(a);
}
#endif

namespace ink2l {

// One block handles one token and role, sharing each bank's normalization across all 12 core queries.
__device__ void messages(const uint16_t* __restrict__ bank0, const uint16_t* __restrict__ bank1,
                          const float* __restrict__ qm, const float* __restrict__ qkv,
                          float* __restrict__ out, int rows, int core_layers, int c, float eps) {
    __shared__ float sh[2 * 32];
    __shared__ float inv[2], w[2];
    const size_t row = blockIdx.x;
    const int role = blockIdx.y;  // q, k, v, mlp
    const uint16_t* banks[2] = {bank0 + row * c, bank1 + row * c};
    const float* role_queries = role == 0 || role == 3 ? qm : qkv;
    const int odd = role == 3 || role == 2;
    constexpr int kMsgCache = 9;
    if (c <= kMsgCache * 256) {
        float x0[kMsgCache], x1[kMsgCache];
        float ss[2] = {0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < kMsgCache; ++k) {
            const int i = threadIdx.x + k * 256;
            if (i < c) {
                const float b0 = bf(banks[0][i]), b1 = bf(banks[1][i]);
                x0[k] = b0;
                x1[k] = b1;
                ss[0] = __fmaf_rn(b0, b0, ss[0]);
                ss[1] = __fmaf_rn(b1, b1, ss[1]);
            }
        }
        blockSums<2>(ss, sh);
        if (threadIdx.x == 0) {
            inv[0] = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(c)), eps));
            inv[1] = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(c)), eps));
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kMsgCache; ++k) {
            const int i = threadIdx.x + k * 256;
            if (i < c) {
                x0[k] = __fmul_rn(x0[k], inv[0]);
                x1[k] = __fmul_rn(x1[k], inv[1]);
            }
        }
        for (int j = 0; j < core_layers; ++j) {
            const float* query = role_queries + static_cast<size_t>(2 * j + odd) * c;
            float dots[2] = {0.0f, 0.0f};
#pragma unroll
            for (int k = 0; k < kMsgCache; ++k) {
                const int i = threadIdx.x + k * 256;
                if (i < c) {
                    const float q = query[i];
                    dots[0] = __fmaf_rn(q, x0[k], dots[0]);
                    dots[1] = __fmaf_rn(q, x1[k], dots[1]);
                }
            }
            blockSums<2>(dots, sh);
            if (threadIdx.x == 0)
                softmax2(__fmul_rn(dots[0], queryScale(c)), __fmul_rn(dots[1], queryScale(c)), w);
            __syncthreads();
            // Plane-major [core][role][rows][c]: the gates read each role's rows as one contiguous plane.
            float* dst = out + ((static_cast<size_t>(j) * 4 + role) * rows + row) * static_cast<size_t>(c);
#pragma unroll
            for (int k = 0; k < kMsgCache; ++k) {
                const int i = threadIdx.x + k * 256;
                if (i < c) {
                    const float m0 = __fmul_rn(w[0], x0[k]), m1 = __fmul_rn(w[1], x1[k]);
                    dst[i] = __fadd_rn(m0, m1);
                }
            }
        }
        return;
    }
    float ss[2] = {0.0f, 0.0f};
    for (int i = threadIdx.x; i < c; i += blockDim.x) {
        const float x0 = bf(banks[0][i]), x1 = bf(banks[1][i]);
        ss[0] = __fmaf_rn(x0, x0, ss[0]);
        ss[1] = __fmaf_rn(x1, x1, ss[1]);
    }
    blockSums<2>(ss, sh);
    if (threadIdx.x == 0) {
        inv[0] = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(c)), eps));
        inv[1] = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(c)), eps));
    }
    __syncthreads();
    for (int j = 0; j < core_layers; ++j) {
        const float* query = role_queries + static_cast<size_t>(2 * j + odd) * c;
        float dots[2] = {0.0f, 0.0f};
        for (int i = threadIdx.x; i < c; i += blockDim.x) {
            const float q = query[i];
            const float b0 = __fmul_rn(bf(banks[0][i]), inv[0]);
            const float b1 = __fmul_rn(bf(banks[1][i]), inv[1]);
            dots[0] = __fmaf_rn(q, b0, dots[0]);
            dots[1] = __fmaf_rn(q, b1, dots[1]);
        }
        blockSums<2>(dots, sh);
        if (threadIdx.x == 0)
            softmax2(__fmul_rn(dots[0], queryScale(c)), __fmul_rn(dots[1], queryScale(c)), w);
        __syncthreads();
        // Plane-major [core][role][rows][c]: the gates read each role's rows as one contiguous plane.
        float* dst = out + ((static_cast<size_t>(j) * 4 + role) * rows + row) * static_cast<size_t>(c);
        for (int i = threadIdx.x; i < c; i += blockDim.x) {
            const float b0 = __fmul_rn(bf(banks[0][i]), inv[0]);
            const float b1 = __fmul_rn(bf(banks[1][i]), inv[1]);
            const float m0 = __fmul_rn(w[0], b0), m1 = __fmul_rn(w[1], b1);
            dst[i] = __fadd_rn(m0, m1);
        }
    }
}

// One gate a block: the frozen baseline the down/up halves are gated bit-equal against in the contract (not served).
__device__ void gate(const float* __restrict__ h, const float* __restrict__ m,
                                            const uint16_t* __restrict__ down, const uint16_t* __restrict__ forget,
                                            const uint16_t* __restrict__ gain, float* __restrict__ out,
                                            int c, float eps) {
    __shared__ float sh[2 * 32];
    __shared__ float inv_h, inv_m;
    __shared__ uint16_t zeta[kRank];
    const size_t row = blockIdx.x;
    const float* hr = h + row * c;
    const float* mr = m + row * c;
    float ss[2] = {0.0f, 0.0f};
    for (int i = threadIdx.x; i < c; i += blockDim.x) {
        ss[0] = __fmaf_rn(hr[i], hr[i], ss[0]);
        ss[1] = __fmaf_rn(mr[i], mr[i], ss[1]);
    }
    blockSums<2>(ss, sh);
    if (threadIdx.x == 0) {
        inv_h = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(c)), eps));
        inv_m = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(c)), eps));
    }
    __syncthreads();
    // Pair ranks to reuse each normalized input, but keep every dot's 256-thread chains and two-level reduction tree.
    for (int r = 0; r < kRank; r += 2) {
        float acc[2] = {0.0f, 0.0f};
        const uint16_t* d0 = down + static_cast<size_t>(r) * (2 * c);
        const uint16_t* d1 = d0 + 2 * c;
        for (int i = threadIdx.x; i < 2 * c; i += blockDim.x) {
            const bool message = i >= c;
            const float x = message ? mr[i - c] : hr[i];
            const float n = bfr(__fmul_rn(x, message ? inv_m : inv_h));
            acc[0] = __fmaf_rn(bf(d0[i]), n, acc[0]);
            acc[1] = __fmaf_rn(bf(d1[i]), n, acc[1]);
        }
        blockSums<2>(acc, sh);
        if (threadIdx.x == 0) {
            zeta[r] = tobf(acc[0]);
            zeta[r + 1] = tobf(acc[1]);
        }
    }
    __syncthreads();
    float* dst = out + row * c;
    for (int i = threadIdx.x; i < c; i += blockDim.x) {
        const uint16_t* f = forget + static_cast<size_t>(i) * kRank;
        const uint16_t* g = gain + static_cast<size_t>(i) * kRank;
        float sf = 0.0f, sg = 0.0f;
        for (int r = 0; r < kRank; ++r) {
            const float z = bf(zeta[r]);
            sf = __fmaf_rn(bf(f[r]), z, sf);
            sg = __fmaf_rn(bf(g[r]), z, sg);
        }
        const float fg = tanhf(sf), gg = tanhf(sg);
        // The reference's four FP32 rounding steps, kept explicit so contraction cannot erase any of them.
        const float keep = __fsub_rn(1.0f, fg);
        const float old = __fmul_rn(keep, hr[i]);
        const float added = __fmul_rn(gg, mr[i]);
        dst[i] = __fadd_rn(old, added);
    }
}

// Match the down half's 256-thread chains and two-level reduction tree.
__device__ __forceinline__ float2 gateNorms(const float* h, const float* m, int c, float eps, float* sh) {
    __shared__ float2 inv;
    float ss[2] = {0.0f, 0.0f};
    for (int i = threadIdx.x; i < c; i += blockDim.x) {
        ss[0] = __fmaf_rn(h[i], h[i], ss[0]);
        ss[1] = __fmaf_rn(m[i], m[i], ss[1]);
    }
    blockSums<2>(ss, sh);
    if (threadIdx.x == 0) {
        inv.x = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(c)), eps));
        inv.y = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(c)), eps));
    }
    __syncthreads();
    return inv;
}

__device__ void gatePrepare(const float* __restrict__ h, const float* __restrict__ m,
                            uint16_t* __restrict__ prepared, int c, float eps) {
    constexpr int kPrepCache = 9;
    __shared__ float sh[2 * 32];
    const size_t row = blockIdx.x;
    const float* hr = h + row * c;
    const float* mr = m + row * c;
    uint16_t* dst = prepared + row * (2 * c);
    if (c <= kPrepCache * 256) {
        __shared__ float2 inv;
        float hv[kPrepCache], mv[kPrepCache];
        float ss[2] = {0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < kPrepCache; ++k) {
            const int i = threadIdx.x + k * 256;
            if (i < c) {
                const float xh = hr[i], xm = mr[i];
                hv[k] = xh;
                mv[k] = xm;
                ss[0] = __fmaf_rn(xh, xh, ss[0]);
                ss[1] = __fmaf_rn(xm, xm, ss[1]);
            }
        }
        blockSums<2>(ss, sh);
        if (threadIdx.x == 0) {
            inv.x = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(c)), eps));
            inv.y = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(c)), eps));
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kPrepCache; ++k) {
            const int i = threadIdx.x + k * 256;
            if (i < c) {
                dst[i] = tobf(__fmul_rn(hv[k], inv.x));
                dst[c + i] = tobf(__fmul_rn(mv[k], inv.y));
            }
        }
        return;
    }
    const float2 inv = gateNorms(hr, mr, c, eps, sh);
    for (int i = threadIdx.x; i < c; i += blockDim.x) {
        dst[i] = tobf(__fmul_rn(hr[i], inv.x));
        dst[c + i] = tobf(__fmul_rn(mr[i], inv.y));
    }
}

// A gate's down half, a block a row and rank pair: the one-block kernel's 256-thread chains and tree, so zeta is equal.
__device__ void gateDown(const float* __restrict__ h, const float* __restrict__ m, const uint16_t* __restrict__ down,
                         uint16_t* __restrict__ zeta, int c, float eps) {
    __shared__ float sh[2 * 32];
    __shared__ float inv_h, inv_m;
    const size_t row = blockIdx.x;
    const int r = 2 * static_cast<int>(blockIdx.y);
    const float* hr = h + row * c;
    const float* mr = m + row * c;
    float ss[2] = {0.0f, 0.0f};
    for (int i = threadIdx.x; i < c; i += blockDim.x) {
        ss[0] = __fmaf_rn(hr[i], hr[i], ss[0]);
        ss[1] = __fmaf_rn(mr[i], mr[i], ss[1]);
    }
    blockSums<2>(ss, sh);
    if (threadIdx.x == 0) {
        inv_h = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(c)), eps));
        inv_m = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(c)), eps));
    }
    __syncthreads();
    float acc[2] = {0.0f, 0.0f};
    const uint16_t* d0 = down + static_cast<size_t>(r) * (2 * c);
    const uint16_t* d1 = d0 + 2 * c;
    for (int i = threadIdx.x; i < 2 * c; i += blockDim.x) {
        const bool message = i >= c;
        const float x = message ? mr[i - c] : hr[i];
        const float n = bfr(__fmul_rn(x, message ? inv_m : inv_h));
        acc[0] = __fmaf_rn(bf(d0[i]), n, acc[0]);
        acc[1] = __fmaf_rn(bf(d1[i]), n, acc[1]);
    }
    blockSums<2>(acc, sh);
    if (threadIdx.x == 0) {
        zeta[row * kRank + r] = tobf(acc[0]);
        zeta[row * kRank + r + 1] = tobf(acc[1]);
    }
}

// Reuse the prepared BF16 row, retaining the original gateDown dot and reduction order.
__device__ void gateDownPrepared(const uint16_t* __restrict__ prepared, const uint16_t* __restrict__ down,
                                 uint16_t* __restrict__ zeta, int c) {
    __shared__ float sh[2 * 32];
    const size_t row = blockIdx.x;
    const int r = 2 * static_cast<int>(blockIdx.y);
    const uint16_t* src = prepared + row * (2 * c);
    const uint16_t* d0 = down + static_cast<size_t>(r) * (2 * c);
    const uint16_t* d1 = d0 + 2 * c;
    float acc[2] = {0.0f, 0.0f};
    for (int i = threadIdx.x; i < 2 * c; i += blockDim.x) {
        const float n = bf(src[i]);
        acc[0] = __fmaf_rn(bf(d0[i]), n, acc[0]);
        acc[1] = __fmaf_rn(bf(d1[i]), n, acc[1]);
    }
    blockSums<2>(acc, sh);
    if (threadIdx.x == 0) {
        zeta[row * kRank + r] = tobf(acc[0]);
        zeta[row * kRank + r + 1] = tobf(acc[1]);
    }
}

// A gate's up half: forget/gain FP32 through tanh (A7(a)), the same ascending rank chains.
__device__ __forceinline__ float gateUpValue(const float* h, const float* m, const float* z,
                                            const uint16_t* forget, const uint16_t* gain, int i) {
    const uint4* f = reinterpret_cast<const uint4*>(forget + static_cast<size_t>(i) * kRank);
    const uint4* g = reinterpret_cast<const uint4*>(gain + static_cast<size_t>(i) * kRank);
    float sf = 0.0f, sg = 0.0f;
#pragma unroll
    for (int q = 0; q < kRank / 8; ++q) {
        const uint4 fq = __ldg(f + q), gq = __ldg(g + q);
        const uint32_t fw[4] = {fq.x, fq.y, fq.z, fq.w}, gw[4] = {gq.x, gq.y, gq.z, gq.w};
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float zr = z[8 * q + t];
            const uint16_t fb = static_cast<uint16_t>(fw[t >> 1] >> (16 * (t & 1)));
            const uint16_t gb = static_cast<uint16_t>(gw[t >> 1] >> (16 * (t & 1)));
            sf = __fmaf_rn(bf(fb), zr, sf);
            sg = __fmaf_rn(bf(gb), zr, sg);
        }
    }
    const float fg = tanhf(sf), gg = tanhf(sg);
    // The reference's four FP32 rounding steps, kept explicit so contraction cannot erase any of them.
    const float keep = __fsub_rn(1.0f, fg);
    const float old = __fmul_rn(keep, h[i]);
    const float added = __fmul_rn(gg, m[i]);
    return __fadd_rn(old, added);
}

__device__ void gateUp(const float* h, const float* __restrict__ m, const uint16_t* __restrict__ zeta,
                       const uint16_t* __restrict__ forget, const uint16_t* __restrict__ gain, float* out, int c) {
    __shared__ float z[kRank];
    const size_t row = blockIdx.x;
    if (threadIdx.x < kRank) z[threadIdx.x] = bf(zeta[row * kRank + threadIdx.x]);
    __syncthreads();
    const int i = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (i < c) out[row * c + i] = gateUpValue(h + row * c, m + row * c, z, forget, gain, i);
}

}  // namespace ink2l

extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_messages(const uint16_t* __restrict__ bank0, const uint16_t* __restrict__ bank1,
                          const float* __restrict__ qm, const float* __restrict__ qkv, float* __restrict__ out,
                          int rows, int core_layers, int c, float eps) {
    ink2l::messages(bank0, bank1, qm, qkv, out, rows, core_layers, c, eps);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_gate(const float* __restrict__ h, const float* __restrict__ m, const uint16_t* __restrict__ down,
                      const uint16_t* __restrict__ forget, const uint16_t* __restrict__ gain, float* __restrict__ out,
                      int rows, int c, float eps) {
    (void)rows;
    ink2l::gate(h, m, down, forget, gain, out, c, eps);
}

// Gate down: grid (rows, 32 rank pairs). Gate up: grid (rows, c / 64); it may write `out` in place of h.
extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_gate_down(const float* __restrict__ h, const float* __restrict__ m, const uint16_t* __restrict__ down,
                           uint16_t* __restrict__ zeta, int c, float eps) {
    ink2l::gateDown(h, m, down, zeta, c, eps);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_gate_prepare(const float* __restrict__ h, const float* __restrict__ m,
                             uint16_t* __restrict__ prepared, int c, float eps) {
    ink2l::gatePrepare(h, m, prepared, c, eps);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_gate_down_prepared(const uint16_t* __restrict__ prepared, const uint16_t* __restrict__ down,
                                  uint16_t* __restrict__ zeta, int c) {
    ink2l::gateDownPrepared(prepared, down, zeta, c);
}

extern "C" __global__ void __launch_bounds__(64)
    tf_ink2_loop_gate_up(const float* h, const float* __restrict__ m, const uint16_t* __restrict__ zeta,
                         const uint16_t* __restrict__ forget, const uint16_t* __restrict__ gain, float* out, int c) {
    ink2l::gateUp(h, m, zeta, forget, gain, out, c);
}

__device__ __forceinline__ void gateUpNorm(
    const float* h, const float* m, const uint16_t* zeta, const uint16_t* forget, const uint16_t* gain,
    const uint16_t* norm, uint16_t* out, float eps) {
    using namespace ink2l;
    constexpr int C = 2304, Threads = 512;
    const size_t row = blockIdx.x;
    __shared__ float z[kRank], sh[32];
    if (threadIdx.x < kRank) z[threadIdx.x] = bf(zeta[row * kRank + threadIdx.x]);
    __syncthreads();
    float sum[1] = {0.f};
    float values[(C + Threads - 1) / Threads];
#pragma unroll
    for (int j = 0; j < (C + Threads - 1) / Threads; ++j) {
        const int col = threadIdx.x + j * Threads;
        const float v = col < C ? gateUpValue(h + row * C, m + row * C, z, forget, gain, col) : 0.f;
        values[j] = v;
        sum[0] = __fadd_rn(sum[0], __fmul_rn(v, v));
    }
    blockSums<1>(sum, sh);
    const float scale = rsqrtf(__fadd_rn(__fdiv_rn(sum[0], C), eps));
#pragma unroll
    for (int j = 0; j < (C + Threads - 1) / Threads; ++j) {
        const int col = threadIdx.x + j * Threads;
        if (col < C) out[row * C + col] = tobf(bf(norm[col]) * (values[j] * scale));
    }
}
// Decode rows: gateUpNorm in two launches. The values come from column blocks on many SMs (gateUpNorm streamed the
// rank-64 forget/gain rows through one CTA a row); the norm then runs gateUpNorm's own loop and reduction over them.
__device__ __forceinline__ void gateUpValues(const float* h, const float* m, const uint16_t* zeta, const uint16_t* forget,
                                             const uint16_t* gain, float* values) {
    using namespace ink2l;
    constexpr int C = 2304;
    const size_t row = blockIdx.x;
    __shared__ float z[kRank];
    if (threadIdx.x < kRank) z[threadIdx.x] = bf(zeta[row * kRank + threadIdx.x]);
    __syncthreads();
    const int i = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (i < C) values[row * C + i] = gateUpValue(h + row * C, m + row * C, z, forget, gain, i);
}

__device__ __forceinline__ void normValues(const float* values, const uint16_t* norm, uint16_t* out, float eps) {
    using namespace ink2l;
    constexpr int C = 2304, Threads = 512;
    const size_t row = blockIdx.x;
    __shared__ float sh[32];
    float sum[1] = {0.f};
    float kept[(C + Threads - 1) / Threads];
#pragma unroll
    for (int j = 0; j < (C + Threads - 1) / Threads; ++j) {
        const int col = threadIdx.x + j * Threads;
        const float v = col < C ? values[row * C + col] : 0.f;
        kept[j] = v;
        sum[0] = __fadd_rn(sum[0], __fmul_rn(v, v));
    }
    blockSums<1>(sum, sh);
    const float scale = rsqrtf(__fadd_rn(__fdiv_rn(sum[0], C), eps));
#pragma unroll
    for (int j = 0; j < (C + Threads - 1) / Threads; ++j) {
        const int col = threadIdx.x + j * Threads;
        if (col < C) out[row * C + col] = tobf(bf(norm[col]) * (kept[j] * scale));
    }
}

extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_loop_gate_up_values(const float* h, const float* m, const uint16_t* zeta, const uint16_t* forget,
                                const uint16_t* gain, float* values) {
    gateUpValues(h, m, zeta, forget, gain, values);
}

extern "C" __global__ void __launch_bounds__(512)
    tf_ink2_loop_gate_norm_values(const float* values, const uint16_t* norm, uint16_t* out, float eps) {
    normValues(values, norm, out, eps);
}

extern "C" __global__ void __launch_bounds__(512)
    tf_ink2_loop_gate_up_norm(const float* h, const float* m, const uint16_t* zeta,
                              const uint16_t* forget, const uint16_t* gain, const uint16_t* norm,
                              uint16_t* out, float eps) {
    gateUpNorm(h, m, zeta, forget, gain, norm, out, eps);
}

struct DecodeGateRole {
    const float* state;
    const float* message;
    const uint16_t* down;
    const uint16_t* forget;
    const uint16_t* gain;
    uint16_t* zeta;
    const uint16_t* norm;
    uint16_t* out;
};

struct DecodeGates {
    DecodeGateRole roles[3];
};

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_decode_gate_down(const __grid_constant__ DecodeGates g, float eps) {
    const DecodeGateRole& a = g.roles[blockIdx.z];
    ink2l::gateDown(a.state, a.message, a.down, a.zeta, 2304, eps);
}

extern "C" __global__ void __launch_bounds__(512)
tf_ink2_decode_gate_up_norm(const __grid_constant__ DecodeGates g, float eps) {
    const DecodeGateRole& a = g.roles[blockIdx.y];
    gateUpNorm(a.state, a.message, a.zeta, a.forget, a.gain, a.norm, a.out, eps);
}

// values: [3][rows][2304] FP32 scratch, a role a plane.
extern "C" __global__ void __launch_bounds__(128)
tf_ink2_decode_gate_up_values(const __grid_constant__ DecodeGates g, float* values) {
    const DecodeGateRole& a = g.roles[blockIdx.z];
    gateUpValues(a.state, a.message, a.zeta, a.forget, a.gain, values + size_t(blockIdx.z) * gridDim.x * 2304);
}


#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 1200
namespace ink2l {

template <int R>
__device__ __forceinline__ void gateDownTiled(
    const float* __restrict__ h, const float* __restrict__ m, const uint16_t* __restrict__ down,
    const float2* __restrict__ norms, uint16_t* __restrict__ zeta, int rows) {
    constexpr int C = 2304;
    __shared__ float sh[2 * 32];
    __shared__ float2 inv[R];
    const int base = static_cast<int>(blockIdx.x) * R;
    const int rem = rows - base;
    const int count = rem < R ? rem : R;
    const int r_pair = 2 * static_cast<int>(blockIdx.y);
    if (threadIdx.x < count) inv[threadIdx.x] = norms[base + threadIdx.x];
    __syncthreads();
    float acc0[R] = {}, acc1[R] = {};
    const uint16_t* d0 = down + static_cast<size_t>(r_pair) * (2 * C);
    const uint16_t* d1 = d0 + 2 * C;
    for (int i = threadIdx.x; i < 2 * C; i += blockDim.x) {
        const bool message = i >= C;
        const int col = message ? i - C : i;
        const float* src = (message ? m : h) + static_cast<size_t>(base) * C + col;
        const float w0 = bf(__ldg(d0 + i)), w1 = bf(__ldg(d1 + i));
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < count) {
                const float iv = message ? inv[r].y : inv[r].x;
                const float n = bfr(__fmul_rn(src[static_cast<size_t>(r) * C], iv));
                acc0[r] = __fmaf_rn(w0, n, acc0[r]);
                acc1[r] = __fmaf_rn(w1, n, acc1[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < count) {
            float pair[2] = {acc0[r], acc1[r]};
            blockSums<2>(pair, sh);
            if (threadIdx.x == 0) {
                zeta[static_cast<size_t>(base + r) * kRank + r_pair] = tobf(pair[0]);
                zeta[static_cast<size_t>(base + r) * kRank + r_pair + 1] = tobf(pair[1]);
            }
        }
    }
}

__device__ __forceinline__ void gateUpValuesTiled(
    const float* __restrict__ h, const float* __restrict__ m, const uint16_t* __restrict__ zeta,
    const uint16_t* __restrict__ forget, const uint16_t* __restrict__ gain,
    float* __restrict__ values, int rows) {
    constexpr int C = 2304, Tile = 64, Rows = 8, Threads = 128;
    __shared__ float z[2][Rows][kRank];
    const int tid = threadIdx.x, group = tid / Tile, col = static_cast<int>(blockIdx.y) * Tile + tid % Tile;
    const int base = static_cast<int>(blockIdx.x) * (2 * Rows);
    for (int i = tid; i < 2 * Rows * kRank; i += Threads) {
        const int r = base + i / kRank;
        z[i / (Rows * kRank)][(i / kRank) % Rows][i % kRank] =
            r < rows ? bf(zeta[static_cast<size_t>(r) * kRank + i % kRank]) : 0.f;
    }
    __syncthreads();
    const auto* f = reinterpret_cast<const uint4*>(forget + static_cast<size_t>(col) * kRank);
    const auto* g = reinterpret_cast<const uint4*>(gain + static_cast<size_t>(col) * kRank);
    float sf[Rows] = {}, sg[Rows] = {};
#pragma unroll
    for (int q = 0; q < kRank / 8; ++q) {
        const uint4 fq = __ldg(f + q), gq = __ldg(g + q);
        const uint32_t fb[4] = {fq.x, fq.y, fq.z, fq.w}, gb[4] = {gq.x, gq.y, gq.z, gq.w};
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float fv = bf(static_cast<uint16_t>(fb[t >> 1] >> (16 * (t & 1))));
            const float gv = bf(static_cast<uint16_t>(gb[t >> 1] >> (16 * (t & 1))));
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const float v = z[group][r][8 * q + t];
                sf[r] = __fmaf_rn(fv, v, sf[r]);
                sg[r] = __fmaf_rn(gv, v, sg[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const int row = base + group * Rows + r;
        if (row < rows) {
            const size_t i = static_cast<size_t>(row) * C + col;
            const float old = __fmul_rn(__fsub_rn(1.f, tanhf(sf[r])), h[i]);
            const float added = __fmul_rn(tanhf(sg[r]), m[i]);
            values[i] = __fadd_rn(old, added);
        }
    }
}

}  // namespace ink2l

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_loop_gate_norms(const float* __restrict__ h, const float* __restrict__ m, float2* __restrict__ norms, float eps) {
    __shared__ float sh[2 * 32];
    const size_t row = blockIdx.x;
    const float2 inv = ink2l::gateNorms(h + row * 2304, m + row * 2304, 2304, eps, sh);
    if (threadIdx.x == 0) norms[row] = inv;
}

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_decode_gate_norms(const __grid_constant__ DecodeGates g, float2* __restrict__ norms, int rows, float eps) {
    __shared__ float sh[2 * 32];
    const DecodeGateRole& a = g.roles[blockIdx.y];
    const size_t row = blockIdx.x;
    const float2 inv = ink2l::gateNorms(a.state + row * 2304, a.message + row * 2304, 2304, eps, sh);
    if (threadIdx.x == 0) norms[static_cast<size_t>(blockIdx.y) * rows + row] = inv;
}

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_loop_gate_down_tiled(const float* __restrict__ h, const float* __restrict__ m, const uint16_t* __restrict__ down,
                              const float2* __restrict__ norms, uint16_t* __restrict__ zeta, int rows) {
    ink2l::gateDownTiled<8>(h, m, down, norms, zeta, rows);
}

extern "C" __global__ void __launch_bounds__(256)
tf_ink2_decode_gate_down_tiled(const __grid_constant__ DecodeGates g, const float2* __restrict__ norms,
                                int rows) {
    const DecodeGateRole& a = g.roles[blockIdx.z];
    ink2l::gateDownTiled<16>(a.state, a.message, a.down, norms + static_cast<size_t>(blockIdx.z) * rows, a.zeta, rows);
}

extern "C" __global__ void __launch_bounds__(128)
tf_ink2_loop_gate_up_values_tiled(const float* __restrict__ h, const float* __restrict__ m, const uint16_t* __restrict__ zeta,
                                   const uint16_t* __restrict__ forget, const uint16_t* __restrict__ gain,
                                   float* __restrict__ values, int rows) {
    ink2l::gateUpValuesTiled(h, m, zeta, forget, gain, values, rows);
}

extern "C" __global__ void __launch_bounds__(128)
tf_ink2_decode_gate_up_values_tiled(const __grid_constant__ DecodeGates g, float* __restrict__ values, int rows) {
    const DecodeGateRole& a = g.roles[blockIdx.z];
    ink2l::gateUpValuesTiled(a.state, a.message, a.zeta, a.forget, a.gain, values + static_cast<size_t>(blockIdx.z) * rows * 2304, rows);
}
#endif

extern "C" __global__ void __launch_bounds__(512)
tf_ink2_decode_gate_norm_values(const __grid_constant__ DecodeGates g, const float* values, float eps) {
    const DecodeGateRole& a = g.roles[blockIdx.y];
    normValues(values + size_t(blockIdx.y) * gridDim.x * 2304, a.norm, a.out, eps);
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 1200
#include "loop_gate_tiles.cuh"

extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_loop_gate_down_tiles(const uint16_t* prepared, const uint16_t* down, uint16_t* zeta, int rows) {
    ink2l::gateDownTiles(prepared, down, zeta, rows);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_loop_gate_down_fused(const float* h, const float* m, const uint16_t* down, uint16_t* zeta,
                                int rows, float eps) {
    ink2l::gateDownFused(h, m, down, zeta, rows, eps);
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2_loop_messages_roles(
    const uint16_t* bank0, const uint16_t* bank1, const float* qm, const float* qkv, float* out, int rows, float eps) {
    ink2l::messageRoles(bank0, bank1, qm, qkv, out, rows, eps);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_ink2_loop_gate_up_tiles(const float* h, const float* m, const uint16_t* zeta,
                               const uint16_t* forget, const uint16_t* gain, float* out, int rows) {
    ink2l::gateUpTiles(h, m, zeta, forget, gain, out, rows);
}
#endif

// Mini QKV launch uses three independently normalized inputs; other kernels and cache/partial layouts are unchanged.
extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_project_qkv(const uint16_t* __restrict__ uq, const uint16_t* __restrict__ uk,
                             const uint16_t* __restrict__ uv, const uint16_t* __restrict__ wq,
                             const uint16_t* __restrict__ wk, const uint16_t* __restrict__ wv,
                             uint16_t* __restrict__ raw_q, uint16_t* __restrict__ raw_k,
                             uint16_t* __restrict__ raw_v, int rows, int c, int q_width, int kv_width) {
    constexpr int kRows = 16, kOutputs = 16, kSlice = 32;
    __shared__ uint16_t sx[kRows * kSlice], sw[kOutputs * kSlice];
    const int role = blockIdx.z;  // q=0, k=1, v=2
    const int width = role == 0 ? q_width : kv_width;
    const int row0 = static_cast<int>(blockIdx.x) * kRows;
    const int j0 = static_cast<int>(blockIdx.y) * kOutputs;
    if (j0 >= width) return;
    const uint16_t* x = role == 0 ? uq : role == 1 ? uk : uv;
    const uint16_t* w = role == 0 ? wq : role == 1 ? wk : wv;
    const int tr = threadIdx.x / kOutputs, tj = threadIdx.x % kOutputs;
    const int row = row0 + tr, j = j0 + tj;
    float sum = 0.0f;
    // A block reuses each normalized tile for 16 outputs and each weight tile for 16 prompt rows.
    for (int k0 = 0; k0 < c; k0 += kSlice) {
        for (int e = threadIdx.x; e < kRows * kSlice; e += blockDim.x) {
            const int r = e / kSlice, k = k0 + e % kSlice;
            sx[e] = row0 + r < rows && k < c ? x[static_cast<size_t>(row0 + r) * c + k] : 0;
            sw[e] = j0 + r < width && k < c ? w[static_cast<size_t>(j0 + r) * c + k] : 0;
        }
        __syncthreads();
        for (int k = 0; k < kSlice && k0 + k < c; ++k)
            sum = __fmaf_rn(ink2l::bf(sx[tr * kSlice + k]), ink2l::bf(sw[tj * kSlice + k]), sum);
        __syncthreads();
    }
    uint16_t* out = role == 0 ? raw_q : role == 1 ? raw_k : raw_v;
    if (row < rows && j < width) out[static_cast<size_t>(row) * width + j] = ink2l::tobf(sum);
}

// Global dynamic taps: dot in FP32, store as BF16, and widen to FP32 before the convolution.
extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_round_bf16(const float* __restrict__ in, float* __restrict__ out, long long n) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = ink2l::bf(ink2l::tobf(in[i]));
}

namespace ink2l {

__device__ __forceinline__ void addTop(float& first, float& second, float next) {
    second = fmaxf(second, fminf(first, next));
    first = fmaxf(first, next);
}

__device__ __forceinline__ void warpTop(float& first, float& second) {
    for (int step = 16; step > 0; step >>= 1) {
        const float other_first = __shfl_xor_sync(0xffffffffu, first, step);
        const float other_second = __shfl_xor_sync(0xffffffffu, second, step);
        addTop(first, second, other_first);
        second = fmaxf(second, other_second);
    }
}

}  // namespace ink2l

extern "C" __global__ __launch_bounds__(1024) void tf_ink2_loop_logit_params(const float* final, const float* reference,
    const uint8_t* thinking, float2* params, int vocab, int first_control, float max_weight) {
    const int row = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (thinking && thinking[row]) {
        if (threadIdx.x == 0) params[row] = make_float2(0, 0);
        return;
    }
    final += static_cast<size_t>(row) * vocab;
    reference += static_cast<size_t>(row) * vocab;
    const float neg_inf = __int_as_float(0xff800000);
    __shared__ float tops[2][32];
    __shared__ float sums[64];

    const int ordinary = min(vocab, first_control);
    const bool f_aligned = (reinterpret_cast<uintptr_t>(final) & 3) == 0;
    const int head = f_aligned ? min(ordinary, static_cast<int>((4 - ((reinterpret_cast<uintptr_t>(final) >> 2) & 3)) & 3)) : 0;
    const int vec_end = f_aligned ? (head + ((ordinary - head) & ~3)) : 0;
    float l_first = neg_inf, l_second = neg_inf;
    float l_sum_all = 0.0f, l_sum_ord = 0.0f;
    auto step_pass1 = [&](float v, bool is_ord) __attribute__((always_inline)) {
        if (v > l_first) {
            const float scale = (l_first > neg_inf) ? expf(l_first - v) : 0.0f;
            l_sum_all = l_sum_all * scale + 1.0f;
            l_sum_ord = l_sum_ord * scale + (is_ord ? 1.0f : 0.0f);
            l_second = fmaxf(l_second, l_first);
            l_first = v;
        } else {
            l_second = fmaxf(l_second, v);
            const float e = (v > neg_inf) ? expf(v - l_first) : 0.0f;
            l_sum_all += e;
            if (is_ord) l_sum_ord += e;
        }
    };
    if (threadIdx.x < head) step_pass1(final[threadIdx.x], true);
    if (vec_end > head) {
        const int n4 = (vec_end - head) >> 2;
        const float4* f4 = reinterpret_cast<const float4*>(final + head);
        for (int i4 = threadIdx.x; i4 < n4; i4 += blockDim.x) {
            const float4 v = f4[i4];
            const float tmax = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
            if (tmax <= l_second && l_first > neg_inf) {
                float e = (v.x > neg_inf) ? expf(v.x - l_first) : 0.0f;
                e += (v.y > neg_inf) ? expf(v.y - l_first) : 0.0f;
                e += (v.z > neg_inf) ? expf(v.z - l_first) : 0.0f;
                e += (v.w > neg_inf) ? expf(v.w - l_first) : 0.0f;
                l_sum_all += e;
                l_sum_ord += e;
            } else {
                step_pass1(v.x, true);
                step_pass1(v.y, true);
                step_pass1(v.z, true);
                step_pass1(v.w, true);
            }
        }
    }
    for (int i = vec_end + threadIdx.x; i < vocab; i += blockDim.x)
        step_pass1(final[i], i < ordinary);

    float first = l_first, second = l_second;
    ink2l::warpTop(first, second);
    if (lane == 0) {
        tops[0][warp] = first;
        tops[1][warp] = second;
    }
    __syncthreads();
    first = lane < blockDim.x / 32 ? tops[0][lane] : neg_inf;
    second = lane < blockDim.x / 32 ? tops[1][lane] : neg_inf;
    ink2l::warpTop(first, second);

    const float t_scale = (l_first > neg_inf) ? expf(l_first - first) : 0.0f;
    float mass[2] = { l_sum_all * t_scale, l_sum_ord * t_scale };
    ink2l::blockSums(mass, sums);
    const float margin = (1.0f - expf(second - first)) / mass[0];
    const float weight = max_weight * fmaxf(0.0f, 1.0f - margin);
    float offset = 0.0f;
    if (ordinary < vocab && weight != 0.0f) {
        // Match the unguided ordinary-token mass to preserve each control token's probability.
        float l_peak = neg_inf, l_gsum = 0.0f;
        auto step_g = [&](float gv) __attribute__((always_inline)) {
            if (gv > l_peak) {
                const float scale = (l_peak > neg_inf) ? expf(l_peak - gv) : 0.0f;
                l_gsum = l_gsum * scale + 1.0f;
                l_peak = gv;
            } else if (gv > neg_inf) {
                l_gsum += expf(gv - l_peak);
            }
        };
        const bool same16 = f_aligned && (reinterpret_cast<uintptr_t>(reference) & 3) == 0 &&
                            ((reinterpret_cast<uintptr_t>(final) ^ reinterpret_cast<uintptr_t>(reference)) & 15) == 0;
        const int h2 = same16 ? head : 0;
        const int v2_end = same16 ? vec_end : 0;
        if (threadIdx.x < h2) {
            const float fv = final[threadIdx.x];
            step_g(fmaf(weight, fv - reference[threadIdx.x], fv));
        }
        if (v2_end > h2) {
            const int n4 = (v2_end - h2) >> 2;
            const float4* f4 = reinterpret_cast<const float4*>(final + h2);
            const float4* r4 = reinterpret_cast<const float4*>(reference + h2);
            for (int i4 = threadIdx.x; i4 < n4; i4 += blockDim.x) {
                const float4 fv = f4[i4], rv = r4[i4];
                const float g0 = fmaf(weight, fv.x - rv.x, fv.x);
                const float g1 = fmaf(weight, fv.y - rv.y, fv.y);
                const float g2 = fmaf(weight, fv.z - rv.z, fv.z);
                const float g3 = fmaf(weight, fv.w - rv.w, fv.w);
                const float tmax = fmaxf(fmaxf(g0, g1), fmaxf(g2, g3));
                if (tmax <= l_peak && l_peak > neg_inf) {
                    if (g0 > neg_inf) l_gsum += expf(g0 - l_peak);
                    if (g1 > neg_inf) l_gsum += expf(g1 - l_peak);
                    if (g2 > neg_inf) l_gsum += expf(g2 - l_peak);
                    if (g3 > neg_inf) l_gsum += expf(g3 - l_peak);
                } else {
                    step_g(g0);
                    step_g(g1);
                    step_g(g2);
                    step_g(g3);
                }
            }
        }
        for (int i = v2_end + threadIdx.x; i < ordinary; i += blockDim.x) {
            const float fv = final[i];
            step_g(fmaf(weight, fv - reference[i], fv));
        }
        float peak = l_peak, unused = neg_inf;
        ink2l::warpTop(peak, unused);
        __syncthreads();
        if (lane == 0) tops[0][warp] = peak;
        __syncthreads();
        peak = lane < blockDim.x / 32 ? tops[0][lane] : neg_inf;
        ink2l::warpTop(peak, unused);
        const float g_scale = (l_peak > neg_inf) ? expf(l_peak - peak) : 0.0f;
        float guided[1] = { l_gsum * g_scale };
        ink2l::blockSums(guided, sums);
        offset = (first - peak) + (logf(mass[1]) - logf(guided[0]));
    }
    if (threadIdx.x == 0) params[row] = make_float2(weight, offset);
}

extern "C" __global__ __launch_bounds__(256) void tf_ink2_loop_logit_apply(float* final, const float* reference,
    const float2* params, int vocab, int guided_vocab) {
    const int row = blockIdx.y;
    const float2 p = params[row];
    if (p.x == 0 || guided_vocab <= 0) return;
    float* f = final + static_cast<size_t>(row) * vocab;
    const float* r = reference + static_cast<size_t>(row) * vocab;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const bool same16 = ((reinterpret_cast<uintptr_t>(f) | reinterpret_cast<uintptr_t>(r)) & 3) == 0 &&
                        ((reinterpret_cast<uintptr_t>(f) ^ reinterpret_cast<uintptr_t>(r)) & 15) == 0;
    if (same16) {
        const int lead = min(guided_vocab, static_cast<int>((4 - ((reinterpret_cast<uintptr_t>(f) >> 2) & 3)) & 3));
        if (tid < lead) f[tid] = fmaf(p.x, f[tid] - r[tid], f[tid]) + p.y;
        const int tok = lead + tid * 4;
        if (tok + 3 < guided_vocab) {
            float4 fv = *reinterpret_cast<const float4*>(f + tok);
            const float4 rv = *reinterpret_cast<const float4*>(r + tok);
            fv.x = fmaf(p.x, fv.x - rv.x, fv.x) + p.y;
            fv.y = fmaf(p.x, fv.y - rv.y, fv.y) + p.y;
            fv.z = fmaf(p.x, fv.z - rv.z, fv.z) + p.y;
            fv.w = fmaf(p.x, fv.w - rv.w, fv.w) + p.y;
            *reinterpret_cast<float4*>(f + tok) = fv;
        } else {
            for (int k = 0; k < 4 && tok + k < guided_vocab; ++k)
                f[tok + k] = fmaf(p.x, f[tok + k] - r[tok + k], f[tok + k]) + p.y;
        }
    } else {
        for (int tok = tid; tok < guided_vocab; tok += gridDim.x * blockDim.x)
            f[tok] = fmaf(p.x, f[tok] - r[tok], f[tok]) + p.y;
    }
}

// Adapted from MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold, patches 0035, 0037, and 0048 (Apache-2.0).
// TF_INKLING2_LOOP_TC (+ TF_INKLING2_LOOP_TC_R1): prompt messages write only {c0, c1, inv_m, 0} per (role, row)
// instead of four FP32 [rows, H] message planes, and prompt rank-64 gates run down, lin, and norm in one CTA on
// BF16 m16n8k16 tensor cores, reading state and normalized BF16 banks from L2 with zero intermediate DRAM writes.
namespace ink2l {

struct GateTcArgs {
    const uint16_t* bank0;
    const uint16_t* bank1;
    const float4* msg_coef;
    const float* h[3];
    const float* inv_h[3];
    const uint16_t* down_w[3];
    const uint16_t* forget[3];
    const uint16_t* gain[3];
    const uint16_t* norm[3];
    uint16_t* out[3];
    int slot[3];
    int rows;
    int H;
    float eps;
};

constexpr int kTcThreads = 256;
constexpr int kTcWarps = 8;
constexpr int kTR = 16;

struct GateTcSmem {
    float part[kTcWarps][kTR][kRank];
    __align__(16) uint16_t dn[kTR][kRank + 8];
    float c0[kTR];
    float c1[kTR];
    float inv_h[kTR];
    float inv_m[kTR];
    float ssw[kTcWarps][kTR];
    float yinv[kTR];
};

__device__ __forceinline__ void mmaBf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d;
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
#endif
}

__device__ __forceinline__ void ld16(uint32_t (&p)[8], const uint16_t* src) {
    const uint4 u0 = *reinterpret_cast<const uint4*>(src), u1 = *reinterpret_cast<const uint4*>(src + 8);
    p[0] = u0.x;
    p[1] = u0.y;
    p[2] = u0.z;
    p[3] = u0.w;
    p[4] = u1.x;
    p[5] = u1.y;
    p[6] = u1.z;
    p[7] = u1.w;
}

__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
    return static_cast<uint32_t>(tobf(lo)) | (static_cast<uint32_t>(tobf(hi)) << 16);
}

__device__ __forceinline__ void stageX(uint32_t (&p)[8], const GateTcArgs& a, const GateTcSmem& sm, int g, size_t row0, int j, int nr, int c) {
    const int H = a.H;
    if (j >= nr) {
#pragma unroll
        for (int q = 0; q < 8; ++q) p[q] = 0u;
        return;
    }
    const size_t row = row0 + j;
    float xv[16];
    float sc;
    if (c < H) {
        sc = sm.inv_h[j];
        const float4* hp = reinterpret_cast<const float4*>(a.h[g] + row * H + c);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 v = hp[q];
            xv[4 * q] = v.x;
            xv[4 * q + 1] = v.y;
            xv[4 * q + 2] = v.z;
            xv[4 * q + 3] = v.w;
        }
    } else {
        sc = sm.inv_m[j];
        const size_t at = row * H + (c - H);
        uint32_t w0[8], w1[8];
        ld16(w0, a.bank0 + at);
        ld16(w1, a.bank1 + at);
        const float c0 = sm.c0[j], c1 = sm.c1[j];
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float b0l = __uint_as_float(w0[q] << 16);
            const float b0h = __uint_as_float(w0[q] & 0xFFFF0000u);
            const float b1l = __uint_as_float(w1[q] << 16);
            const float b1h = __uint_as_float(w1[q] & 0xFFFF0000u);
            xv[2 * q] = fmaf(c0, b0l, fmaf(c1, b1l, 0.0f));
            xv[2 * q + 1] = fmaf(c0, b0h, fmaf(c1, b1h, 0.0f));
        }
    }
#pragma unroll
    for (int q = 0; q < 8; ++q) p[q] = pack2(xv[2 * q] * sc, xv[2 * q + 1] * sc);
}

__device__ __forceinline__ void gatedPair(float (&y)[2], const GateTcArgs& a, const GateTcSmem& sm, int g, size_t row0, int j, int nr, int col, float f0, float f1, float g0, float g1) {
    if (j >= nr) {
        y[0] = y[1] = 0.0f;
        return;
    }
    const size_t row = row0 + j;
    const int H = a.H;
    const float2 hv = *reinterpret_cast<const float2*>(a.h[g] + row * H + col);
    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(a.bank0 + row * H + col);
    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(a.bank1 + row * H + col);
    const float c0 = sm.c0[j], c1 = sm.c1[j];
    const float m0 = fmaf(c0, __uint_as_float(w0 << 16), fmaf(c1, __uint_as_float(w1 << 16), 0.0f));
    const float m1 = fmaf(c0, __uint_as_float(w0 & 0xFFFF0000u), fmaf(c1, __uint_as_float(w1 & 0xFFFF0000u), 0.0f));
    y[0] = (1.0f - tanhf(f0)) * hv.x + tanhf(g0) * m0;
    y[1] = (1.0f - tanhf(f1)) * hv.y + tanhf(g1) * m1;
}

__device__ __forceinline__ void gateTc(const GateTcArgs& a, GateTcSmem& sm) {
    const int g = blockIdx.x, H = a.H, H2 = 2 * H;
    const size_t row0 = static_cast<size_t>(blockIdx.y) * kTR;
    const int nr = min(kTR, a.rows - static_cast<int>(row0));
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, gq = lane >> 2, t = lane & 3;
    if (threadIdx.x < kTR) {
        const int j = threadIdx.x;
        if (j < nr) {
            const float4 cf = a.msg_coef[static_cast<size_t>(a.slot[g]) * a.rows + row0 + j];
            sm.c0[j] = cf.x;
            sm.c1[j] = cf.y;
            sm.inv_m[j] = cf.z;
            sm.inv_h[j] = a.inv_h[g][row0 + j];
        } else {
            sm.c0[j] = 0.0f;
            sm.c1[j] = 0.0f;
            sm.inv_m[j] = 0.0f;
            sm.inv_h[j] = 0.0f;
        }
    }
    __syncthreads();
    {
        float acc[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[n][q] = 0.0f;
        const uint16_t* wd = a.down_w[g];
        for (int grp = w; grp < H2 / 64; grp += kTcWarps) {
            const int c = grp * 64 + 16 * t;
            uint32_t xl[8], xh[8];
            stageX(xl, a, sm, g, row0, gq, nr, c);
            stageX(xh, a, sm, g, row0, gq + 8, nr, c);
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                uint32_t b[8];
                ld16(b, wd + static_cast<size_t>(8 * n + gq) * H2 + c);
#pragma unroll
                for (int s = 0; s < 4; ++s) mmaBf16(acc[n], xl[2 * s], xh[2 * s], xl[2 * s + 1], xh[2 * s + 1], b[2 * s], b[2 * s + 1]);
            }
        }
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            sm.part[w][gq][8 * n + 2 * t] = acc[n][0];
            sm.part[w][gq][8 * n + 2 * t + 1] = acc[n][1];
            sm.part[w][gq + 8][8 * n + 2 * t] = acc[n][2];
            sm.part[w][gq + 8][8 * n + 2 * t + 1] = acc[n][3];
        }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < kTR * kRank; e += kTcThreads) {
        const int j = e / kRank, r = e % kRank;
        float v = 0.0f;
#pragma unroll
        for (int q = 0; q < kTcWarps; ++q) v += sm.part[q][j][r];
        sm.dn[j][r] = tobf(v);
    }
    __syncthreads();
    uint32_t dl[8], dh[8];
    ld16(dl, &sm.dn[gq][16 * t]);
    ld16(dh, &sm.dn[gq + 8][16 * t]);
    const uint16_t* wf = a.forget[g];
    const uint16_t* wg = a.gain[g];
    for (int pass = 0; pass < 2; ++pass) {
        float ss_lo = 0.0f, ss_hi = 0.0f;
        const float il = pass ? sm.yinv[gq] : 0.0f, ih = pass ? sm.yinv[gq + 8] : 0.0f;
        for (int cc = w; cc < H / 32; cc += kTcWarps) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int n0 = cc * 32 + 8 * n;
                uint32_t bf_[8], bg_[8];
                ld16(bf_, wf + static_cast<size_t>(n0 + gq) * kRank + 16 * t);
                ld16(bg_, wg + static_cast<size_t>(n0 + gq) * kRank + 16 * t);
                float f[4] = {0.0f, 0.0f, 0.0f, 0.0f}, gn[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    mmaBf16(f, dl[2 * s], dh[2 * s], dl[2 * s + 1], dh[2 * s + 1], bf_[2 * s], bf_[2 * s + 1]);
                    mmaBf16(gn, dl[2 * s], dh[2 * s], dl[2 * s + 1], dh[2 * s + 1], bg_[2 * s], bg_[2 * s + 1]);
                }
                const int col = n0 + 2 * t;
                float yl[2], yh[2];
                gatedPair(yl, a, sm, g, row0, gq, nr, col, f[0], f[1], gn[0], gn[1]);
                gatedPair(yh, a, sm, g, row0, gq + 8, nr, col, f[2], f[3], gn[2], gn[3]);
                if (!pass) {
                    ss_lo = fmaf(yl[0], yl[0], ss_lo);
                    ss_lo = fmaf(yl[1], yl[1], ss_lo);
                    ss_hi = fmaf(yh[0], yh[0], ss_hi);
                    ss_hi = fmaf(yh[1], yh[1], ss_hi);
                } else {
                    const uint32_t nw = *reinterpret_cast<const uint32_t*>(a.norm[g] + col);
                    const float n0f = __uint_as_float(nw << 16), n1f = __uint_as_float(nw & 0xFFFF0000u);
                    uint16_t* dst = a.out[g];
                    if (gq < nr) *reinterpret_cast<uint32_t*>(dst + (row0 + gq) * H + col) = pack2(n0f * (yl[0] * il), n1f * (yl[1] * il));
                    if (gq + 8 < nr) *reinterpret_cast<uint32_t*>(dst + (row0 + gq + 8) * H + col) = pack2(n0f * (yh[0] * ih), n1f * (yh[1] * ih));
                }
            }
        }
        if (!pass) {
            ss_lo += __shfl_xor_sync(0xffffffffu, ss_lo, 1);
            ss_lo += __shfl_xor_sync(0xffffffffu, ss_lo, 2);
            ss_hi += __shfl_xor_sync(0xffffffffu, ss_hi, 1);
            ss_hi += __shfl_xor_sync(0xffffffffu, ss_hi, 2);
            if (t == 0) {
                sm.ssw[w][gq] = ss_lo;
                sm.ssw[w][gq + 8] = ss_hi;
            }
            __syncthreads();
            if (threadIdx.x < kTR) {
                float v = 0.0f;
                for (int q = 0; q < kTcWarps; ++q) v += sm.ssw[q][threadIdx.x];
                sm.yinv[threadIdx.x] = rsqrtf(v / static_cast<float>(H) + a.eps);
            }
            __syncthreads();
        }
    }
}

}  // namespace ink2l

extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_loop_messages_coef(const uint16_t* __restrict__ bank0, const uint16_t* __restrict__ bank1,
                               const float* __restrict__ qm, const float* __restrict__ qkv,
                               float4* __restrict__ coef_out, int rows, int c, float eps) {
    using namespace ink2l;
    __shared__ float sh[2 * 32];
    __shared__ float inv[2], w[2];
    const size_t row = blockIdx.x;
    const uint16_t* banks[2] = {bank0 + row * c, bank1 + row * c};
    constexpr int kMsgCache = 9;
    if (c <= kMsgCache * 256) {
        float x0[kMsgCache], x1[kMsgCache];
        float ss[2] = {0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < kMsgCache; ++k) {
            const int i = threadIdx.x + k * 256;
            if (i < c) {
                const float b0 = bf(banks[0][i]), b1 = bf(banks[1][i]);
                x0[k] = b0;
                x1[k] = b1;
                ss[0] = __fmaf_rn(b0, b0, ss[0]);
                ss[1] = __fmaf_rn(b1, b1, ss[1]);
            }
        }
        blockSums<2>(ss, sh);
        if (threadIdx.x == 0) {
            inv[0] = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(c)), eps));
            inv[1] = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(c)), eps));
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kMsgCache; ++k) {
            const int i = threadIdx.x + k * 256;
            if (i < c) {
                x0[k] = __fmul_rn(x0[k], inv[0]);
                x1[k] = __fmul_rn(x1[k], inv[1]);
            }
        }
        for (int role = 0; role < 4; ++role) {
            const float* role_queries = (role == 0 || role == 3) ? qm : qkv;
            const int odd = (role == 2 || role == 3);
            const float* query = role_queries + static_cast<size_t>(odd) * c;
            float dots[2] = {0.0f, 0.0f};
#pragma unroll
            for (int k = 0; k < kMsgCache; ++k) {
                const int i = threadIdx.x + k * 256;
                if (i < c) {
                    const float q = query[i];
                    dots[0] = __fmaf_rn(q, x0[k], dots[0]);
                    dots[1] = __fmaf_rn(q, x1[k], dots[1]);
                }
            }
            blockSums<2>(dots, sh);
            if (threadIdx.x == 0)
                softmax2(__fmul_rn(dots[0], queryScale(c)), __fmul_rn(dots[1], queryScale(c)), w);
            __syncthreads();
            float ss_m[1] = {0.0f};
#pragma unroll
            for (int k = 0; k < kMsgCache; ++k) {
                const int i = threadIdx.x + k * 256;
                if (i < c) {
                    const float m = __fadd_rn(__fmul_rn(w[0], x0[k]), __fmul_rn(w[1], x1[k]));
                    ss_m[0] = __fmaf_rn(m, m, ss_m[0]);
                }
            }
            blockSums<1>(ss_m, sh);
            if (threadIdx.x == 0) {
                const float inv_m = rsqrtf(__fadd_rn(__fdiv_rn(ss_m[0], static_cast<float>(c)), eps));
                coef_out[static_cast<size_t>(role) * rows + row] =
                    make_float4(__fmul_rn(w[0], inv[0]), __fmul_rn(w[1], inv[1]), inv_m, 0.0f);
            }
        }
        return;
    }
    float ss[2] = {0.0f, 0.0f};
    for (int i = threadIdx.x; i < c; i += blockDim.x) {
        const float x0 = bf(banks[0][i]), x1 = bf(banks[1][i]);
        ss[0] = __fmaf_rn(x0, x0, ss[0]);
        ss[1] = __fmaf_rn(x1, x1, ss[1]);
    }
    blockSums<2>(ss, sh);
    if (threadIdx.x == 0) {
        inv[0] = rsqrtf(__fadd_rn(__fdiv_rn(ss[0], static_cast<float>(c)), eps));
        inv[1] = rsqrtf(__fadd_rn(__fdiv_rn(ss[1], static_cast<float>(c)), eps));
    }
    __syncthreads();
    for (int role = 0; role < 4; ++role) {
        const float* role_queries = (role == 0 || role == 3) ? qm : qkv;
        const int odd = (role == 2 || role == 3);
        const float* query = role_queries + static_cast<size_t>(odd) * c;
        float dots[2] = {0.0f, 0.0f};
        for (int i = threadIdx.x; i < c; i += blockDim.x) {
            const float q = query[i];
            dots[0] = __fmaf_rn(q, __fmul_rn(bf(banks[0][i]), inv[0]), dots[0]);
            dots[1] = __fmaf_rn(q, __fmul_rn(bf(banks[1][i]), inv[1]), dots[1]);
        }
        blockSums<2>(dots, sh);
        if (threadIdx.x == 0)
            softmax2(__fmul_rn(dots[0], queryScale(c)), __fmul_rn(dots[1], queryScale(c)), w);
        __syncthreads();
        float ss_m[1] = {0.0f};
        for (int i = threadIdx.x; i < c; i += blockDim.x) {
            const float b0 = __fmul_rn(bf(banks[0][i]), inv[0]);
            const float b1 = __fmul_rn(bf(banks[1][i]), inv[1]);
            const float m = __fadd_rn(__fmul_rn(w[0], b0), __fmul_rn(w[1], b1));
            ss_m[0] = __fmaf_rn(m, m, ss_m[0]);
        }
        blockSums<1>(ss_m, sh);
        if (threadIdx.x == 0) {
            const float inv_m = rsqrtf(__fadd_rn(__fdiv_rn(ss_m[0], static_cast<float>(c)), eps));
            coef_out[static_cast<size_t>(role) * rows + row] =
                make_float4(__fmul_rn(w[0], inv[0]), __fmul_rn(w[1], inv[1]), inv_m, 0.0f);
        }
    }
}

extern "C" __global__ void __launch_bounds__(ink2l::kTcThreads, 2)
    tf_ink2_loop_gate_tc(const __grid_constant__ ink2l::GateTcArgs a) {
    __shared__ ink2l::GateTcSmem sm;
    ink2l::gateTc(a, sm);
}

extern "C" __global__ void __launch_bounds__(ink2l::kTcThreads, 1)
    tf_ink2_loop_gate_tc_r1(const __grid_constant__ ink2l::GateTcArgs a) {
    __shared__ ink2l::GateTcSmem sm;
    ink2l::gateTc(a, sm);
}
