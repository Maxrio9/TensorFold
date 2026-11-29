// Last-arrival design from ExLlamaV3 b66aafc, exl3_moe_coop_kernel.cuh (Turboderp, MIT).
#include <cuda/atomic>
#include <cuda_bf16.h>

#include "exl3_grouped.cuh"

namespace tf_ink2_moe {
using namespace tf_exl3;
constexpr int D = 2304, I = 1152, E = 128, SLOTS = 8, MAX_ROWS = 128;
constexpr int W = 4, M = 16, COLS = 128, NT = COLS / 16, SK = 4;
constexpr int GU_K = 640; // each 576-wide split intersects five 128-wide rotation tiles

struct Args {
    const void* x;
    const int* picks;
    const float* weights;
    const long long* trellis[3];
    const int* k2[3];
    const half* suh[3];
    const half* svh[3];
    half* xd;
    float* partial;
    float* pairs;
    float* out;
    unsigned* arrival_a;
    unsigned* arrival_b;
    int rows, stride, dtype;
    float gate_cap, up_cap;
};
static_assert(sizeof(Args) == 192);

__device__ __forceinline__ int route(const Args& a, int expert, int (&members)[MAX_ROWS], int (&counts)[W]) {
    const int row = threadIdx.x, lane = row & 31, warp = row >> 5;
    int p = -1;
    if (row < a.rows) {
#pragma unroll
        for (int slot = 0; slot < SLOTS; ++slot)
            if (a.picks[row * SLOTS + slot] == expert) p = row * SLOTS + slot;
    }
    // Top-k selects an expert at most once per row. Compact in the same row order as the item plan.
    const unsigned mask = __ballot_sync(0xffffffffu, p >= 0);
    if (lane == 0) counts[warp] = __popc(mask);
    __syncthreads();
    int prior = 0, total = 0;
#pragma unroll
    for (int w = 0; w < W; ++w) {
        const int n = counts[w];
        if (w < warp) prior += n;
        total += n;
    }
    if (p >= 0) members[prior + __popc(mask & ((1u << lane) - 1))] = p;
    __syncthreads();
    return total;
}

// The last arrival resets the counter. A following block or warp barrier extends its acquire to the readers.
__device__ __forceinline__ bool last(unsigned* counter, unsigned expected) {
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> ticket(*counter);
    if (ticket.fetch_add(1, cuda::memory_order_acq_rel) != expected - 1) return false;
    ticket.store(0, cuda::memory_order_relaxed);
    return true;
}

union Work {
    half x[M][GU_K];
    float red[W][M][COLS];
};

__device__ __forceinline__ void rotate(const Args& a, int mat, int expert, int begin,
                                       const int* members, int count, Work& work) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const half* scale = a.suh[mat] + expert * D + begin + 4 * lane;
    for (int i = warp; i < count * (GU_K / COLS); i += W) {
        const int m = i / (GU_K / COLS), c = i % (GU_K / COLS) * COLS;
        const int at = c + 4 * lane;
        const size_t src = (size_t)(members[m] / SLOTS) * a.stride + begin + at;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x = a.dtype == 1 ? __bfloat162float(static_cast<const __nv_bfloat16*>(a.x)[src + j])
                                         : __half2float(static_cast<const half*>(a.x)[src + j]);
            v[j] = x * __half2float(scale[c + j]);
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) work.x[m][at + j] = __float2half_rn(v[j] * HAD_SCALE);
    }
    __syncthreads();
}

template <bool GateUp>
__device__ __forceinline__ void project(const Args& a, int mat, int split, int expert, int nblock,
                                        const int* members, int count, Work& work, uint32_t* stage) {
    constexpr int K = GateUp ? D : I, N = GateUp ? I : D, SPLITS = GateUp ? SK : 1;
    constexpr int per_warp = K / (16 * SPLITS * W);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int kt0 = split * per_warp * W + warp * per_warp, nt0 = nblock * NT;
    const int begin = split * (K / SPLITS) / COLS * COLS;
    if constexpr (GateUp) rotate(a, mat, expert, begin, members, count, work);

    const int p0 = g < count ? members[g] : -1, p1 = g + 8 < count ? members[g + 8] : -1;
    const half* x0[1] = {(GateUp ? work.x[g] : a.xd + (size_t)max(0, p0) * K) + 2 * t};
    const half* x1[1] = {(GateUp ? work.x[g + 8] : a.xd + (size_t)max(0, p1) * K) + 2 * t};
    int live0[1] = {p0}, live1[1] = {p1};
    float acc[1][NT][2][4] = {};
    const auto* trellis = reinterpret_cast<const uint32_t*>(a.trellis[mat][expert]);
    switch (a.k2[mat][expert]) {
        case 6: vector_tiles<6, NT, 1>(trellis, N / 16, kt0, per_warp, nt0, x0, x1, live0, live1, lane, stage, acc, begin / 16); break;
        case 7: vector_tiles<7, NT, 1>(trellis, N / 16, kt0, per_warp, nt0, x0, x1, live0, live1, lane, stage, acc, begin / 16); break;
        case 8: vector_tiles<8, NT, 1>(trellis, N / 16, kt0, per_warp, nt0, x0, x1, live0, live1, lane, stage, acc, begin / 16); break;
        default: __trap();
    }
    if constexpr (GateUp) __syncthreads(); // all reads of the rotated input precede reuse for reduction
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = i * 16 + h * 8 + 2 * t;
            work.red[warp][g][col] = acc[0][i][h][0];
            work.red[warp][g][col + 1] = acc[0][i][h][1];
            work.red[warp][g + 8][col] = acc[0][i][h][2];
            work.red[warp][g + 8][col + 1] = acc[0][i][h][3];
        }
    __syncthreads();
    const int col = threadIdx.x;
    float* dst = a.partial + (size_t)(GateUp ? mat * SK + split : 0) * a.rows * SLOTS * N + nblock * COLS + col;
    for (int m = 0; m < count; ++m) {
        float sum = work.red[0][m][col];
#pragma unroll
        for (int w = 1; w < W; ++w) sum += work.red[w][m][col];
        dst[(size_t)members[m] * N] = sum;
    }
    __syncthreads(); // publish partials before a release arrival, and finish shared reads
}

__device__ __forceinline__ void activate(const Args& a, int expert, int col, int p, int lane) {
    float gv[4], uv[4], v[4];
    const size_t part = (size_t)a.rows * SLOTS * I;
    const float* ptr = a.partial + (size_t)p * I + col;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float g = 0.f, u = 0.f;
#pragma unroll
        for (int s = 0; s < SK; ++s) {
            g += __ldcg(ptr + s * part + j);
            u += __ldcg(ptr + (SK + s) * part + j);
        }
        gv[j] = g;
        uv[j] = u;
    }
    fwht128(gv, lane);
    fwht128(uv, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = expert * I + col + j;
        const float g = gv[j] * HAD_SCALE * __half2float(a.svh[0][c]);
        const float u = uv[j] * HAD_SCALE * __half2float(a.svh[1][c]);
        const float gs = __fmul_rn(__fmul_rn(a.gate_cap, tanhf(g / a.gate_cap)), 1.f / __fadd_rn(1.f, expf(-g)));
        const float act = __fmul_rn(__fmul_rn(gs, a.up_cap), tanhf(u / a.up_cap));
        v[j] = __fmul_rn(act, __half2float(a.suh[2][c]));
    }
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) a.xd[(size_t)p * I + col + j] = __float2half_rn(v[j] * HAD_SCALE);
}

__device__ __forceinline__ void combine(const Args& a, int row, int col) {
    float acc[4] = {};
    for (int s = 0; s < SLOTS; ++s) {
        const int p = row * SLOTS + s;
        if ((unsigned)a.picks[p] >= E) continue;
        const float w = a.weights[p];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[j] = fmaf(w, __ldcg(a.pairs + (size_t)p * D + col + j), acc[j]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) a.out[(size_t)row * D + col + j] = acc[j];
}

extern "C" __global__ void __launch_bounds__(128, 2) tf_ink2_exl3_moe_a(const Args a) {
    qmm_frag::grid_wait(); // picks and input may be written by a PDL predecessor
    __shared__ int members[MAX_ROWS], counts[W], done;
    __shared__ __align__(16) Work work;
    __shared__ __align__(16) uint32_t stage[W][NT * tile_words<8>()];
    const bool slot_grid = a.rows * SLOTS < E;
    const int expert = slot_grid ? a.picks[blockIdx.x] : blockIdx.x;
    if ((unsigned)expert >= E) return;
    const int total = route(a, expert, members, counts);
    if (total == 0 || (slot_grid && members[0] != blockIdx.x)) return;

    const int mat = blockIdx.z / SK, split = blockIdx.z % SK, chunk = blockIdx.y;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int m = 0; m < total; m += M) {
        const int count = min(total - m, M);
        project<true>(a, mat, split, expert, chunk, members + m, count, work, stage[warp]);
        if (threadIdx.x == 0) done = last(a.arrival_a + members[m] * (I / COLS) + chunk, 2 * SK);
        __syncthreads();
        if (done) for (int i = warp; i < count; i += W)
            activate(a, expert, chunk * COLS + 4 * lane, members[m + i], lane);
        __syncthreads();
    }
    // Kernel completion releases the writes to B. No early PDL signal.
}

extern "C" __global__ void __launch_bounds__(128, 2) tf_ink2_exl3_moe_b(const Args a) {
    qmm_frag::grid_wait(); // also orders reuse of A's partial buffer
    __shared__ int members[MAX_ROWS], counts[W];
    __shared__ __align__(16) Work work;
    __shared__ __align__(16) uint32_t stage[W][NT * tile_words<8>()];
    const int grid = min(a.rows * SLOTS, E), chunk = blockIdx.y;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, col = chunk * COLS + 4 * lane;
    if (blockIdx.x >= grid) {
        // An all-sentinel row has no arrivals. Its own CTA writes zero.
        const int row = blockIdx.x - grid;
        if (warp == 0 && !__any_sync(0xffffffffu, lane < SLOTS && (unsigned)a.picks[row * SLOTS + lane] < E))
            combine(a, row, col);
        return;
    }
    const int expert = grid < E ? a.picks[blockIdx.x] : blockIdx.x;
    if ((unsigned)expert >= E) return;
    const int total = route(a, expert, members, counts);
    if (total == 0 || (grid < E && members[0] != blockIdx.x)) return;
    for (int m = 0; m < total; m += M) {
        const int count = min(total - m, M);
        project<false>(a, 2, 0, expert, chunk, members + m, count, work, stage[warp]);
        for (int i = warp; i < count; i += W) {
            const int p = members[m + i], row = p / SLOTS;
            const size_t dst = (size_t)p * D + col;
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = __fadd_rn(0.f, a.partial[dst + j]);
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                a.pairs[dst + j] = v[j] * HAD_SCALE * __half2float(a.svh[2][expert * D + col + j]);
            const int active = __popc(__ballot_sync(0xffffffffu, lane < SLOTS && (unsigned)a.picks[row * SLOTS + lane] < E));
            __syncwarp();
            const bool winner = lane == 0 && last(a.arrival_b + row * (D / COLS) + chunk, active);
            const bool done = __shfl_sync(0xffffffffu, (int)winner, 0);
            __syncwarp();
            if (done) combine(a, row, col);
        }
        __syncthreads();
    }
}
} // namespace tf_ink2_moe
