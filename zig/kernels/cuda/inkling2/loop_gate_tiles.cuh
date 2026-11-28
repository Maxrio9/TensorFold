// Prompt controller tiles. Included after the reference controller's numeric helpers.
#pragma once

#include "bf16_tiles.cuh"

namespace ink2l {

constexpr int GateCols = 2304;
constexpr int GateChains = 256;

__device__ void gateDownTiles(const uint16_t* prepared, const uint16_t* down, uint16_t* zeta, int rows) {
    using namespace ink2gemm;
    Acc acc = {};
    dot(prepared, down, rows, kRank, 2 * GateCols, acc);
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = row(mi, e);
                if (r < rows) zeta[size_t(r) * kRank + col(ni, e)] = tobf(acc[mi][ni][e]);
            }
}

__device__ void gateUpTiles(const float* h, const float* m, const uint16_t* zeta,
                            const uint16_t* forget, const uint16_t* gain, float* out, int rows) {
    constexpr int Tile = 64, Rows = 8, Threads = 128;
    __shared__ float z[2][Rows][kRank];
    const int tid = threadIdx.x, group = tid / Tile, col = blockIdx.y * Tile + tid % Tile;
    const auto* f = reinterpret_cast<const uint4*>(forget + size_t(col) * kRank);
    const auto* g = reinterpret_cast<const uint4*>(gain + size_t(col) * kRank);
    for (int base = blockIdx.x * Tile; base < min(rows, int(blockIdx.x + 1) * Tile); base += 2 * Rows) {
        for (int i = tid; i < 2 * Rows * kRank; i += Threads) {
            const int r = base + i / kRank;
            z[i / (Rows * kRank)][(i / kRank) % Rows][i % kRank] =
                r < rows ? bf(zeta[size_t(r) * kRank + i % kRank]) : 0.f;
        }
        __syncthreads();
        float sf[Rows] = {}, sg[Rows] = {};
#pragma unroll
        for (int q = 0; q < kRank / 8; ++q) {
            const uint4 fq = __ldg(f + q), gq = __ldg(g + q);
            const uint32_t fb[4]{fq.x, fq.y, fq.z, fq.w}, gb[4]{gq.x, gq.y, gq.z, gq.w};
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const float fv = bf(uint16_t(fb[t / 2] >> (16 * (t % 2))));
                const float gv = bf(uint16_t(gb[t / 2] >> (16 * (t % 2))));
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
            if (row >= rows) continue;
            const size_t i = size_t(row) * GateCols + col;
            const float old = __fmul_rn(__fsub_rn(1.f, tanhf(sf[r])), h[i]);
            const float added = __fmul_rn(tanhf(sg[r]), m[i]);
            out[i] = __fadd_rn(old, added);
        }
        __syncthreads();
    }
}

// A prompt row shares the same two normalized banks among its four controller messages.
__device__ void messageRoles(const uint16_t* bank0, const uint16_t* bank1, const float* qm,
                              const float* qkv, float* out, int rows, float eps) {
    constexpr int Roles = 4, Steps = GateCols / GateChains;
    __shared__ float sh[2 * Roles * 32], weights[Roles][2];
    __shared__ float2 inv;
    const int tid = threadIdx.x;
    const size_t row = blockIdx.x;
    float x[Steps], y[Steps], ss[2] = {};
#pragma unroll
    for (int k = 0; k < Steps; ++k) {
        const size_t i = row * GateCols + tid + k * GateChains;
        x[k] = bf(bank0[i]);
        y[k] = bf(bank1[i]);
        ss[0] = __fmaf_rn(x[k], x[k], ss[0]);
        ss[1] = __fmaf_rn(y[k], y[k], ss[1]);
    }
    blockSums<2>(ss, sh);
    if (tid == 0)
        inv = make_float2(rsqrtf(__fadd_rn(__fdiv_rn(ss[0], float(GateCols)), eps)),
                          rsqrtf(__fadd_rn(__fdiv_rn(ss[1], float(GateCols)), eps)));
    __syncthreads();
    const float* queries[Roles] = {qm, qkv, qkv + GateCols, qm + GateCols};
    float dot[2 * Roles] = {};
#pragma unroll
    for (int k = 0; k < Steps; ++k) {
        const int c = tid + k * GateChains;
        x[k] = __fmul_rn(x[k], inv.x);
        y[k] = __fmul_rn(y[k], inv.y);
#pragma unroll
        for (int role = 0; role < Roles; ++role) {
            const float q = queries[role][c];
            dot[2 * role] = __fmaf_rn(q, x[k], dot[2 * role]);
            dot[2 * role + 1] = __fmaf_rn(q, y[k], dot[2 * role + 1]);
        }
    }
    blockSums<2 * Roles>(dot, sh);
    if (tid < Roles) {
        const float scale = queryScale(GateCols);
        softmax2(__fmul_rn(dot[2 * tid], scale), __fmul_rn(dot[2 * tid + 1], scale), weights[tid]);
    }
    __syncthreads();
#pragma unroll
    for (int role = 0; role < Roles; ++role)
#pragma unroll
        for (int k = 0; k < Steps; ++k) {
            const float a = __fmul_rn(weights[role][0], x[k]), b = __fmul_rn(weights[role][1], y[k]);
            out[(size_t(role) * rows + row) * GateCols + tid + k * GateChains] = __fadd_rn(a, b);
        }
}

}  // namespace ink2l
