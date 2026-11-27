// Prompt controller tiles. Included after the reference controller's numeric helpers.
#pragma once

namespace ink2l {

constexpr int GateCols = 2304;
constexpr int GateTileRows = 8;
constexpr int GateTileRanks = 8;
constexpr int GateChains = 256;

__device__ void gateDownTiles(const uint16_t* prepared, const uint16_t* down, uint16_t* zeta, int rows) {
    __shared__ __align__(16) uint16_t x[GateTileRows][GateChains], w[GateTileRanks][GateChains];
    __shared__ float partial[GateTileRows * GateTileRanks][GateChains / 32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r0 = blockIdx.x * GateTileRows, o0 = blockIdx.y * GateTileRanks;
    // Each thread owns the same strided K chain it held in a 256-thread reference block.
    float sum[GateTileRows][GateTileRanks] = {};
    for (int k0 = 0; k0 < 2 * GateCols; k0 += GateChains) {
        __syncthreads();
        for (int v = tid; v < (GateTileRows + GateTileRanks) * GateChains / 8; v += GateChains) {
            const int line = v / (GateChains / 8), k = (v % (GateChains / 8)) * 8;
            const bool weight = line >= GateTileRows;
            const int src = weight ? o0 + line - GateTileRows : r0 + line;
            const uint4 data = weight || src < rows
                ? *reinterpret_cast<const uint4*>((weight ? down : prepared) + size_t(src) * (2 * GateCols) + k0 + k)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>((weight ? w[line - GateTileRows] : x[line]) + k) = data;
        }
        __syncthreads();
        float xs[GateTileRows], ws[GateTileRanks];
#pragma unroll
        for (int m = 0; m < GateTileRows; ++m) xs[m] = bf(x[m][tid]);
#pragma unroll
        for (int n = 0; n < GateTileRanks; ++n) ws[n] = bf(w[n][tid]);
#pragma unroll
        for (int m = 0; m < GateTileRows; ++m)
#pragma unroll
            for (int n = 0; n < GateTileRanks; ++n) sum[m][n] = __fmaf_rn(ws[n], xs[m], sum[m][n]);
    }
#pragma unroll
    for (int m = 0; m < GateTileRows; ++m)
#pragma unroll
        for (int n = 0; n < GateTileRanks; ++n) {
            const float s = warpSum(sum[m][n]);
            if (lane == 0) partial[m * GateTileRanks + n][warp] = s;
        }
    __syncthreads();
    for (int v = warp; v < GateTileRows * GateTileRanks; v += GateChains / 32) {
        const float s = warpSum(lane < GateChains / 32 ? partial[v][lane] : 0.0f);
        const int row = r0 + v / GateTileRanks, rank = o0 + v % GateTileRanks;
        if (lane == 0 && row < rows) zeta[size_t(row) * kRank + rank] = tobf(s);
    }
}

constexpr int GateUpRows = 8;
constexpr int GateUpCols = 128;

// A lane reuses its rank-weight vectors across eight rows, in the original rank order.
__device__ void gateUpTiles(const float* h, const float* m, const uint16_t* zeta,
                            const uint16_t* forget, const uint16_t* gain, float* out, int rows) {
    __shared__ float z[GateUpRows][kRank];
    const int r0 = blockIdx.x * GateUpRows, col = blockIdx.y * GateUpCols + threadIdx.x;
    for (int i = threadIdx.x; i < GateUpRows * kRank; i += GateUpCols)
        z[i / kRank][i % kRank] = r0 + i / kRank < rows ? bf(zeta[size_t(r0) * kRank + i]) : 0.0f;
    __syncthreads();
    const auto* f = reinterpret_cast<const uint4*>(forget + size_t(col) * kRank);
    const auto* g = reinterpret_cast<const uint4*>(gain + size_t(col) * kRank);
    float sf[GateUpRows] = {}, sg[GateUpRows] = {};
#pragma unroll
    for (int q = 0; q < kRank / 8; ++q) {
        const uint4 fq = __ldg(f + q), gq = __ldg(g + q);
        const uint32_t fw[4] = {fq.x, fq.y, fq.z, fq.w}, gw[4] = {gq.x, gq.y, gq.z, gq.w};
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float fb = bf(static_cast<uint16_t>(fw[t >> 1] >> (16 * (t & 1))));
            const float gb = bf(static_cast<uint16_t>(gw[t >> 1] >> (16 * (t & 1))));
#pragma unroll
            for (int r = 0; r < GateUpRows; ++r) {
                sf[r] = __fmaf_rn(fb, z[r][8 * q + t], sf[r]);
                sg[r] = __fmaf_rn(gb, z[r][8 * q + t], sg[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < GateUpRows; ++r) {
        if (r0 + r >= rows) continue;
        const size_t i = size_t(r0 + r) * GateCols + col;
        const float old = __fmul_rn(__fsub_rn(1.0f, tanhf(sf[r])), h[i]);
        const float added = __fmul_rn(tanhf(sg[r]), m[i]);
        out[i] = __fadd_rn(old, added);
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
