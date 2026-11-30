#pragma once

// MiaAI Lab (Apache-2.0), Inkling-2-Mini-DGX-Spark-TensorFold c52c72e209d: zig/kernels/cuda/inkling2/attention.cu.
namespace ink2 {

struct DecodePart {
    void* k_cache;
    void* v_cache;
    float* k_state;
    float* v_state;
    float* k_hist;
    float* v_hist;
    int row0, rows;
};

struct DecodeParts {
    DecodePart part[64];  // 3,584 bytes by value: launch.Args.max_bytes
};

template <typename Cache, bool Dynamic>
__device__ __forceinline__ void convKV(
    Cache* cache, Seg seg, const uint16_t* raw, const uint16_t* w, const float* dyn,
    float* state, float* hist, int row0, int rows, int head, int lane, int kv_heads,
    int ring, bool key, float qk_clip, float eps) {
    const int C = kv_heads * kDim, col = head * kDim + lane * 4;
    float h0[4], h1[4], h2[4], w0[4], w1[4], w2[4], w3[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = col + i;
        h0[i] = state[c];
        h1[i] = state[C + c];
        h2[i] = state[2 * C + c];
        w0[i] = bf(w[Dynamic ? c : 4 * c]);
        w1[i] = bf(w[Dynamic ? C + c : 4 * c + 1]);
        w2[i] = bf(w[Dynamic ? 2 * C + c : 4 * c + 2]);
        w3[i] = bf(w[Dynamic ? 3 * C + c : 4 * c + 3]);
    }
    for (int t = 0; t < rows; ++t) {
        const size_t at = size_t(row0 + t) * C + col;
        const size_t ht = size_t(t) * C + col;
        float x[4];
        float4 d;
        if constexpr (Dynamic) d = reinterpret_cast<const float4*>(dyn)[size_t(row0 + t) * kv_heads + head];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float in = bf(raw[at + i]);
            if (hist) hist[ht + i] = in;
            float y;
            if constexpr (Dynamic) {
                y = __fadd_rn(__fmul_rn(w0[i] + d.x, in), __fmul_rn(w1[i] + d.y, h2[i]));
                y = __fadd_rn(y, __fmul_rn(w2[i] + d.z, h1[i]));
                y = __fadd_rn(y, __fmul_rn(w3[i] + d.w, h0[i]));
                y = __fdiv_rn(y + in, 3.0f);
            } else {
                y = __fadd_rn(__fmul_rn(w0[i], h0[i]), __fmul_rn(w1[i], h1[i]));
                y = __fadd_rn(y, __fmul_rn(w2[i], h2[i]));
                y = __fadd_rn(y, __fmul_rn(w3[i], in));
                y = __fdiv_rn(y + in, 2.2360679774997896f);
            }
            x[i] = bf(tobf(y));
            h0[i] = h1[i];
            h1[i] = h2[i];
            h2[i] = in;
        }
        storeKV(cache, seg, seg.p0 + t, head, lane, kv_heads, ring, key, qk_clip, eps, x);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        state[col + i] = h0[i];
        state[C + col + i] = h1[i];
        state[2 * C + col + i] = h2[i];
    }
}

#define INK2_DECODE_PREP_ARGS \
    const uint16_t* q_raw, const uint16_t* k_raw, const uint16_t* v_raw, const uint16_t* rel_raw, \
    const uint16_t* q_scale, const uint16_t* rel_scale, const Seg* segs, uint16_t* q_out, uint16_t* rel_out, \
    int heads, int kv_heads, int ring, int global, float qk_clip, float rel_clip, float floor_pos, \
    float alpha, float eps, const uint16_t* k_w, const uint16_t* v_w, const float* k_dyn, const float* v_dyn
#define INK2_DECODE_PREP_PASS \
    q_raw, k_raw, v_raw, rel_raw, q_scale, rel_scale, segs, q_out, rel_out, heads, kv_heads, ring, global, \
    qk_clip, rel_clip, floor_pos, alpha, eps, k_w, v_w, k_dyn, v_dyn

template <typename Cache>
__device__ __forceinline__ void decodePrep(INK2_DECODE_PREP_ARGS, const DecodeParts& parts) {
    const int i = blockIdx.z, t = blockIdx.x, y = blockIdx.y, lane = threadIdx.x;
    const DecodePart& p = parts.part[i];
    const Seg seg = segs[i];
    if (y < heads) {
        if (t < p.rows)
            prepQRel(q_raw, rel_raw, q_scale, rel_scale, q_out, rel_out, p.row0 + t, y, lane,
                     heads, seg.p0 + t, global, qk_clip, rel_clip, floor_pos, alpha);
        return;
    }
    const bool key = y < heads + kv_heads;
    const int h = y - heads - (key ? 0 : kv_heads);
    auto* cache = static_cast<Cache*>(key ? p.k_cache : p.v_cache);
    const auto* raw = key ? k_raw : v_raw;
    auto* state = key ? p.k_state : p.v_state;
    if (state) {
        if (t != 0) return;
        const auto* w = key ? k_w : v_w;
        auto* hist = key ? p.k_hist : p.v_hist;
        const auto* dyn = key ? k_dyn : v_dyn;
        if (dyn)
            convKV<Cache, true>(cache, seg, raw, w, dyn, state, hist, p.row0, p.rows,
                                h, lane, kv_heads, ring, key, qk_clip, eps);
        else
            convKV<Cache, false>(cache, seg, raw, w, nullptr, state, hist, p.row0, p.rows,
                                 h, lane, kv_heads, ring, key, qk_clip, eps);
    } else if (t < p.rows) {
        const auto* src = raw + (size_t(p.row0 + t) * kv_heads + h) * kDim + lane * 4;
        float x[4];
        for (int j = 0; j < 4; ++j) x[j] = bf(src[j]);
        storeKV(cache, seg, seg.p0 + t, h, lane, kv_heads, ring, key, qk_clip, eps, x);
    }
}

#define INK2_DECODE_ATTN_ARGS \
    const uint16_t* q, const uint16_t* tab, const Seg* segs, float* part_o, float2* part_ml, int heads, \
    int kv_heads, int ring, int window, int chunk, int chunks, float scale, int split, int tiles_per_part
#define INK2_DECODE_ATTN_PASS q, tab, segs, part_o, part_ml, heads, kv_heads, ring, window, chunk, chunks, \
    scale, split, tiles_per_part

template <typename Cache, bool Prefetch = false>
__device__ __forceinline__ void decodeAttention(INK2_DECODE_ATTN_ARGS, const DecodeParts& parts,
                                               uint16_t* ks, uint16_t* vs, Fp8Tile* stage = nullptr) {
    const int part = blockIdx.x / tiles_per_part, m0 = blockIdx.x % tiles_per_part * 64;
    const DecodePart& p = parts.part[part];
    Seg seg = segs[part];
    if (m0 >= seg.n * (heads / kv_heads)) return;
    seg.row0 = p.row0;
    attnTile<false, Prefetch>(q, static_cast<const Cache*>(p.k_cache), static_cast<const Cache*>(p.v_cache),
                              tab, seg, m0, part_o, part_ml, heads, kv_heads, ring, window,
                              chunk, 0, chunks, scale, split, ks, vs, stage);
}

__device__ __forceinline__ void decodeAttentionSplitFp8(INK2_DECODE_ATTN_ARGS, const DecodeParts& parts,
                                                      uint16_t* kv_buf, Fp8Tile* stage) {
    const int part = blockIdx.x / tiles_per_part, m0 = blockIdx.x % tiles_per_part * 64;
    const DecodePart& p = parts.part[part];
    Seg seg = segs[part];
    if (m0 >= seg.n * (heads / kv_heads)) return;
    seg.row0 = p.row0;
    attnTileSplitFp8(q, static_cast<const uint8_t*>(p.k_cache), static_cast<const uint8_t*>(p.v_cache),
                     tab, seg, m0, part_o, part_ml, heads, kv_heads, ring, window,
                     chunk, 0, chunks, scale, split, kv_buf, stage);
}

}  // namespace ink2

extern "C" __global__ void tf_ink2_decode_prep(INK2_DECODE_PREP_ARGS,
                                              const __grid_constant__ ink2::DecodeParts parts) {
    ink2::decodePrep<uint16_t>(INK2_DECODE_PREP_PASS, parts);
}

extern "C" __global__ void tf_ink2_decode_prep_fp8(INK2_DECODE_PREP_ARGS,
                                                  const __grid_constant__ ink2::DecodeParts parts) {
    ink2::decodePrep<uint8_t>(INK2_DECODE_PREP_PASS, parts);
}

#define INK2_DECODE_ATTN_SHARED(Cache) \
    __shared__ __align__(16) uint16_t ks[ink2::kKeys * ink2::kPad]; \
    __shared__ __align__(16) uint16_t vs[ink2::kKeys * ink2::kPad]; \
    ink2::decodeAttention<Cache>(INK2_DECODE_ATTN_PASS, parts, ks, vs);

extern "C" __global__ void __launch_bounds__(128)
tf_ink2_decode_attn(INK2_DECODE_ATTN_ARGS, const __grid_constant__ ink2::DecodeParts parts) {
    INK2_DECODE_ATTN_SHARED(uint16_t);
}

extern "C" __global__ void __launch_bounds__(128)
tf_ink2_decode_attn_fp8(INK2_DECODE_ATTN_ARGS, const __grid_constant__ ink2::DecodeParts parts) {
    INK2_DECODE_ATTN_SHARED(uint8_t);
}

extern "C" __global__ void __launch_bounds__(128)
tf_ink2_decode_attn_fp8_prefetch(INK2_DECODE_ATTN_ARGS, const __grid_constant__ ink2::DecodeParts parts) {
    using namespace ink2;
    extern __shared__ __align__(16) uint16_t scratch[];
    uint16_t* ks = scratch;
    uint16_t* vs = ks + kKeys * kPad;
    auto* stage = reinterpret_cast<Fp8Tile*>(vs + kKeys * kPad);
    decodeAttention<uint8_t, true>(INK2_DECODE_ATTN_PASS, parts, ks, vs, stage);
}

extern "C" __global__ void __launch_bounds__(128, 2)
tf_ink2_decode_attn_fp8_split(INK2_DECODE_ATTN_ARGS, const __grid_constant__ ink2::DecodeParts parts) {
    using namespace ink2;
    extern __shared__ __align__(16) uint16_t scratch[];
    uint16_t* kv_buf = scratch;
    auto* stage = reinterpret_cast<Fp8Tile*>(kv_buf + kKeys * kPad);
    decodeAttentionSplitFp8(INK2_DECODE_ATTN_PASS, parts, kv_buf, stage);
}

#undef INK2_DECODE_ATTN_SHARED
#undef INK2_DECODE_ATTN_PASS
#undef INK2_DECODE_ATTN_ARGS
#undef INK2_DECODE_PREP_PASS
#undef INK2_DECODE_PREP_ARGS
