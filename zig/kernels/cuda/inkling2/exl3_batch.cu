// Mini's batched EXL3 projections are separate from the single-row CUDA image.
#include "exl3_grouped_prefill.cuh"
#include "exl3_grouped_short.cuh"
#include "exl3_resident.cuh"
#include "exl3_prefill_mxfp8.cuh"

extern "C" __global__ void tf_exl3_grouped_short_2(tf_exl3::GroupedArgs a) {
    tf_exl3::grouped_short(a, blockIdx.x, blockIdx.y, blockIdx.z);
}

extern "C" __global__ void __launch_bounds__(128, 4) tf_exl3_x3ld_8(tf_exl3::GroupedArgs a) {
    tf_exl3::grouped_short<true>(a, blockIdx.x, blockIdx.y, blockIdx.z);
}

extern "C" __global__ void __launch_bounds__(128, 4) tf_exl3_x3ld_8_k8(tf_exl3::GroupedArgs a) {
    tf_exl3::grouped_short<true, 8>(a, blockIdx.x, blockIdx.y, blockIdx.z);
}

template <bool Mini4>
__device__ __forceinline__ void prefill_stripes(const tf_exl3::GroupedArgs a) {
#pragma unroll 1
    for (int stripe = 0; stripe < 2; ++stripe) {
        tf_exl3::grouped_prefill<tf_exl3::PREFILL_WARPS, Mini4>(a, blockIdx.x, blockIdx.y * 2 + stripe, blockIdx.z);
        __syncthreads();
    }
}

extern "C" __global__ void tf_exl3_grouped_prefill_2(tf_exl3::GroupedArgs a) {
#if __CUDA_ARCH__ == 1210
    using namespace tf_exl3;
    if (a.k == MINI_PREFILL_K && a.n == MINI_PREFILL_N && a.sk == MINI_PREFILL_SPLITS &&
        a.ns == 0 && blockIdx.x < a.ucount[0]) {
        const int expert = a.uids[3 * blockIdx.x];
        if (expert == a.skip) return;
        const int* widths = blockIdx.z < MINI_PREFILL_SPLITS ? a.k2_0 : a.k2_1;
        if (widths[expert] == MINI_PREFILL_K2) {
            // Specialize the staged decoder and fixed K partitions, preserving the same FP32 sums.
            prefill_stripes<true>(a);
            return;
        }
    }
#endif
    prefill_stripes<false>(a);
}

// Decode each mixed-width tile once per CTA for up to 128 members, in gate/up and down.
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_grouped_prefill_128_2(tf_exl3::GroupedArgs a) {
#pragma unroll 1
    for (int stripe = 0; stripe < 2; ++stripe) {
        tf_exl3::grouped_prefill<8>(a, blockIdx.x, blockIdx.y * 2 + stripe, blockIdx.z);
        __syncthreads();
    }
}

#if __CUDA_ARCH__ == 1210
extern "C" __global__ void tf_ink2_exl3_resident_gateup(tf_exl3::GroupedArgs a) {
    ink2_resident::project<2304, 1152, 4, 4>(a);
}

extern "C" __global__ void tf_ink2_exl3_resident_down(tf_exl3::GroupedArgs a) {
    ink2_resident::project<1152, 2304, 1, 2>(a);
}
#endif

extern "C" __global__ void tf_ink2_exl3_rot_f16(ink2_gm::RotArgs a) {
    ink2_gm::rotate<false>(a);
}

extern "C" __global__ void tf_ink2_exl3_rot_mxfp8(ink2_gm::RotArgs a) {
    ink2_gm::rotate<true>(a);
}

#define INK2_GM_ENTRY(NAME, MATS, MX, ROWS, ORDERED)                                               \
    extern "C" __global__ void __launch_bounds__(ink2_gm::THREADS, 2) NAME(ink2_gm::ProjectArgs a) { \
        extern __shared__ __align__(16) uint8_t ring[];                                            \
        __shared__ int members[ROWS];                                                             \
        ink2_gm::project<MATS, MX, ROWS, ORDERED>(a, ring, members);                                \
    }

INK2_GM_ENTRY(tf_ink2_exl3_gm_gateup_f16, 2, false, ink2_gm::BM, false)
INK2_GM_ENTRY(tf_ink2_exl3_gm_down_f16, 1, false, ink2_gm::BM, false)
INK2_GM_ENTRY(tf_ink2_exl3_gm_down_f16_ordered, 1, false, ink2_gm::BM, true)
INK2_GM_ENTRY(tf_ink2_exl3_gm_gateup_mxfp8, 2, true, ink2_gm::BM, false)
INK2_GM_ENTRY(tf_ink2_exl3_gm_down_mxfp8, 1, true, ink2_gm::BM, false)
INK2_GM_ENTRY(tf_ink2_exl3_gm_down_mxfp8_ordered, 1, true, ink2_gm::BM, true)
INK2_GM_ENTRY(tf_ink2_exl3_gm_gateup_mxfp8_wide, 2, true, 88, false)
INK2_GM_ENTRY(tf_ink2_exl3_gm_down_mxfp8_wide, 1, true, 88, false)
// Down holds one accumulator tile, so it takes 176-row items (its own plan): fewer re-decoded weight tiles.
INK2_GM_ENTRY(tf_ink2_exl3_gm_down_mxfp8_wide176, 1, true, 176, false)
#undef INK2_GM_ENTRY

// Every expert of a layer at one trellis width (8 half-bits: all 4.0bpw Mini experts): the width is a constant.
#define INK2_GM_ENTRY_K2(NAME, MATS, ROWS, K2)                                                       \
    extern "C" __global__ void __launch_bounds__(ink2_gm::THREADS, 2) NAME(ink2_gm::ProjectArgs a) { \
        extern __shared__ __align__(16) uint8_t ring[];                                            \
        __shared__ int members[ROWS];                                                             \
        ink2_gm::project<MATS, true, ROWS, false, K2>(a, ring, members);                            \
    }

INK2_GM_ENTRY_K2(tf_ink2_exl3_gm_gateup_mxfp8_wide_k8, 2, 88, 8)
INK2_GM_ENTRY_K2(tf_ink2_exl3_gm_down_mxfp8_wide176_k8, 1, 176, 8)
#undef INK2_GM_ENTRY_K2

extern "C" __global__ void __launch_bounds__(128) tf_ink2_exl3_gm_combine(
    const float4* part, const int* pick, float4* out, int pairs, int slots, int experts, int rows) {
    constexpr int vectors = ink2_gm::COLS / 4;
    const int row = blockIdx.x * 4 + threadIdx.x / vectors;
    const int col = blockIdx.y, lane = threadIdx.x % vectors;
    if (row >= rows) return;
    float4 sum = {};
    for (int slot = 0; slot < slots; ++slot) {
        const int pair = row * slots + slot;
        // The plan omits sentinel picks. Their scratch slots may contain old data.
        if (unsigned(pick[pair]) >= unsigned(experts)) continue;
        const float4 value = part[(size_t(col) * pairs + pair) * vectors + lane];
        sum.x += value.x;
        sum.y += value.y;
        sum.z += value.z;
        sum.w += value.w;
    }
    out[size_t(row) * (ink2_gm::D / 4) + col * vectors + lane] = sum;
}
