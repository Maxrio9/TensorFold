// Hot vocabulary idea: knapcio/Inkling-2-Mini-1x-DGX-Spark @ 426bc92, overlay/inkling_dfbytes/patches.py,
// Zbigniew Majewski, MIT.
// Mini DFlash2 additions to the shared draft attention and BF16 operators.
namespace ink2df {
constexpr int kTop = 16;
constexpr int kRank = 256;
constexpr int kLogprobTop = 20;
constexpr int kLogprobWords = 3 + 2 * kLogprobTop;
constexpr int kBlock = 8;
constexpr int kSlots = 8;
struct PtrBatch {
    uint64_t k[kSlots], v[kSlots];
};
struct Rule {
    uint64_t words[4];
};
}

extern "C" __global__ void __launch_bounds__(64) tf_ink2_df_qk(QkArgs a, const int* position) {
    __shared__ float sh[32];
    ink2DraftQk(a, *position, sh);
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2_df_attn(AttnArgs a, const int* position, int window) {
    ink2DraftAttn<true>(a, *position, window);
}

extern "C" __global__ void __launch_bounds__(64) tf_ink2_df_qk_batch(
    QkArgs a, const int* positions, const ink2df::PtrBatch* kv) {
    __shared__ float sh[32];
    const int b = blockIdx.z;
    a.x += b * ink2df::kBlock * a.ld;
    a.q += b * ink2df::kBlock * a.hq * ink2d::kD;
    a.kc = reinterpret_cast<uint16_t*>(kv->k[b]);
    a.vc = reinterpret_cast<uint16_t*>(kv->v[b]);
    ink2DraftQk(a, positions[b], sh);
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2_df_attn_batch(
    AttnArgs a, const int* positions, int window, const ink2df::PtrBatch* kv) {
    const int b = blockIdx.z, head_offset = b * a.T * a.hq;
    a.q += head_offset * ink2d::kD;
    a.kc = reinterpret_cast<const uint16_t*>(kv->k[b]);
    a.vc = reinterpret_cast<const uint16_t*>(kv->v[b]);
    a.po += head_offset * ink2d::kD;
    a.pml += head_offset * 2;
    // The merge reads chunk first, then stream, row and head.
    ink2DraftAttn<true>(a, positions[b], window, gridDim.z * a.T * a.hq);
}

extern "C" __global__ void __launch_bounds__(128) tf_ink2_df_attn_fast(AttnArgs a, const int* position, int window) {
    ink2DraftAttnFast<true>(a, *position, window);
}

extern "C" __global__ void __launch_bounds__(128) tf_ink2_df_attn_batch_fast(
    AttnArgs a, const int* positions, int window, const ink2df::PtrBatch* kv) {
    const int b = blockIdx.z, head_offset = b * a.T * a.hq;
    a.q += head_offset * ink2d::kD;
    a.kc = reinterpret_cast<const uint16_t*>(kv->k[b]);
    a.vc = reinterpret_cast<const uint16_t*>(kv->v[b]);
    a.po += head_offset * ink2d::kD;
    a.pml += head_offset * 2;
    ink2DraftAttnFast<true>(a, positions[b], window, gridDim.z * a.T * a.hq);
}

// Each row's coefficients are shared by groups of 16 channels. The prior row stays inside this block.
__device__ __forceinline__ void ink2DfConv(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ dyn, const uint16_t* __restrict__ base,
    uint16_t* __restrict__ out, int width, int side, int row, int row_in_block) {
    using namespace ink2d;
    const int groups = width / 16;
    const uint16_t* delta = dyn + (4 * row + 2 * side) * groups;
    const uint16_t* kernel = base + 2 * side * width;
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        float sum = (bf(kernel[c]) + bf(delta[c / 16])) * bf(x[row * width + c]);
        if (row_in_block > 0)
            sum += (bf(kernel[width + c]) + bf(delta[groups + c / 16])) * bf(x[(row - 1) * width + c]);
        const int at = row * width + c;
        out[at] = side == 0 ? tobf(sum) : tobf(bf(out[at]) + bfr(sum));
    }
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2_df_conv(
    const uint16_t* x, const uint16_t* dyn, const uint16_t* base, uint16_t* out, int width, int side) {
    ink2DfConv(x, dyn, base, out, width, side, blockIdx.x, blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2_df_conv_batch(
    const uint16_t* x, const uint16_t* dyn, const uint16_t* base, uint16_t* out, int width, int side) {
    ink2DfConv(x, dyn, base, out, width, side, blockIdx.y * ink2df::kBlock + blockIdx.x, blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256) tf_ink2_df_tail(
    const uint16_t* __restrict__ in, uint16_t* __restrict__ out, int width) {
    const int n = gridDim.x;
    const int from = blockIdx.y * ink2df::kBlock + blockIdx.x + 1;
    const int to = blockIdx.y * n + blockIdx.x;
    for (int c = threadIdx.x; c < width; c += blockDim.x)
        out[to * width + c] = in[from * width + c];
}

extern "C" __global__ void __launch_bounds__(32) tf_ink2_df_rules(
    const uint64_t* __restrict__ pointers, ink2df::Rule* __restrict__ rules, int count) {
    const int b = threadIdx.x;
    if (b < count && pointers[b]) rules[b] = *reinterpret_cast<const ink2df::Rule*>(pointers[b]);
}

// Score just the current predecessor's edges. A warp evaluates one of the top-16 candidates.
template <typename Book>
__device__ __forceinline__ void ink2DfSelect(
    const unsigned* __restrict__ top, const uint16_t* __restrict__ projected,
    const Book* __restrict__ predecessor, const Book* __restrict__ successor,
    const float* __restrict__ prev_scales, const float* __restrict__ next_scales,
    unsigned* __restrict__ walk, long long* __restrict__ ids, uint16_t* __restrict__ logits,
    unsigned* __restrict__ bv_out, int step, int vocab, float cap) {
    using namespace ink2d;
    using namespace ink2df;
    __shared__ float scores[kTop];
    const int candidate = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const unsigned* entries = top + step * kLogprobWords;
    const unsigned id = entries[2 + candidate];
    const unsigned parent = walk[step];
    float score = -INFINITY;
    if (id < vocab && parent < vocab) {
        float correction = 0;
        const float ps = sizeof(Book) == 1 ? prev_scales[parent] : 1.0f;
        const float ss = sizeof(Book) == 1 ? next_scales[id] : 1.0f;
        for (int j = lane; j < kRank; j += 32) {
            const Book a = predecessor[static_cast<size_t>(parent) * kRank + j];
            const Book b = successor[static_cast<size_t>(id) * kRank + j];
            const float p = sizeof(Book) == 1 ? bfr(fp8Value(a) * ps) : bf(a);
            const float q = sizeof(Book) == 1 ? bfr(fp8Value(b) * ss) : bf(b);
            const float h = bf(projected[step * kRank + j]);
            correction += bfr(p * h) * q;
        }
        correction = tf_common::warp_sum(correction);
        const float unary = __uint_as_float(entries[2 + kLogprobTop + candidate]);
        const float corrected = bfr(unary + bfr(correction));
        score = bfr(cap * tanhf(corrected / cap));
    }
    if (lane == 0) {
        scores[candidate] = score;
        ids[candidate] = id;
        const uint16_t bf_score = tobf(score);
        logits[candidate] = bf_score;
        if (bv_out) {
            unsigned* row = bv_out + static_cast<size_t>(step) * (2 * kTop);
            row[candidate] = id < static_cast<unsigned>(vocab) ? id : 0xFFFFFFFFu;
            row[kTop + candidate] = __float_as_uint(bf(bf_score));
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int best = 0;
        for (int i = 1; i < kTop; ++i)
            if (scores[i] > scores[best]) best = i;
        walk[step + 1] = isfinite(scores[best]) ? static_cast<unsigned>(ids[best]) : static_cast<unsigned>(vocab);
    }
}

extern "C" __global__ void __launch_bounds__(512) tf_ink2_df_select(
    const unsigned* __restrict__ top, const uint16_t* __restrict__ projected,
    const uint16_t* __restrict__ predecessor, const uint16_t* __restrict__ successor,
    unsigned* __restrict__ walk, long long* __restrict__ ids, uint16_t* __restrict__ logits,
    int step, int vocab, float cap, unsigned* __restrict__ bv_out) {
    ink2DfSelect(top, projected, predecessor, successor, nullptr, nullptr, walk, ids, logits, bv_out, step, vocab, cap);
}

extern "C" __global__ void __launch_bounds__(512) tf_ink2_df_select8(
    const unsigned* __restrict__ top, const uint16_t* __restrict__ projected,
    const uint8_t* __restrict__ predecessor, const uint8_t* __restrict__ successor,
    const float* __restrict__ prev_scales, const float* __restrict__ next_scales,
    unsigned* __restrict__ walk, long long* __restrict__ ids, uint16_t* __restrict__ logits,
    int step, int vocab, float cap, unsigned* __restrict__ bv_out) {
    ink2DfSelect(top, projected, predecessor, successor, prev_scales, next_scales, walk, ids, logits, bv_out, step, vocab, cap);
}

template <typename Book>
__device__ __forceinline__ void ink2DfSelectBatch(
    const unsigned* top, const uint16_t* projected, const Book* predecessor, const Book* successor,
    const float* prev_scales, const float* next_scales, unsigned* walk, long long* ids, uint16_t* logits,
    unsigned* bv_out, int step, int vocab, float cap, int n) {
    using namespace ink2df;
    const int b = blockIdx.x;
    unsigned* bv_row = bv_out ? bv_out + static_cast<size_t>(b) * n * (2 * kTop) : nullptr;
    ink2DfSelect(top + b * n * kLogprobWords, projected + b * n * kRank, predecessor, successor,
                 prev_scales, next_scales, walk + b * kBlock, ids + b * kTop, logits + b * kTop, bv_row, step, vocab, cap);
}

extern "C" __global__ void __launch_bounds__(512) tf_ink2_df_select_batch(
    const unsigned* top, const uint16_t* projected, const uint16_t* predecessor, const uint16_t* successor,
    unsigned* walk, long long* ids, uint16_t* logits, int step, int vocab, float cap, int n,
    unsigned* __restrict__ bv_out) {
    ink2DfSelectBatch(top, projected, predecessor, successor, nullptr, nullptr, walk, ids, logits, bv_out, step, vocab, cap, n);
}

extern "C" __global__ void __launch_bounds__(512) tf_ink2_df_select8_batch(
    const unsigned* top, const uint16_t* projected, const uint8_t* predecessor, const uint8_t* successor,
    const float* prev_scales, const float* next_scales, unsigned* walk, long long* ids, uint16_t* logits,
    int step, int vocab, float cap, int n, unsigned* __restrict__ bv_out) {
    ink2DfSelectBatch(top, projected, predecessor, successor, prev_scales, next_scales, walk, ids, logits, bv_out, step, vocab, cap, n);
}

extern "C" __global__ void tf_ink2_df_map_top(unsigned* top, const unsigned* map, int rows, unsigned columns) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * ink2df::kTop) {
        unsigned* entry = top + static_cast<size_t>(i / ink2df::kTop) * ink2df::kLogprobWords + 2 + i % ink2df::kTop;
        if (*entry < columns) *entry = map[*entry];
    }
}

extern "C" __global__ void tf_ink2_df_compare_top(const unsigned* a, const unsigned* b, unsigned* counts, int rows) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const unsigned* x = a + static_cast<size_t>(r) * ink2df::kLogprobWords;
    const unsigned* y = b + static_cast<size_t>(r) * ink2df::kLogprobWords;
    __shared__ unsigned bad;
    if (threadIdx.x == 0) bad = 0;
    __syncthreads();
    if (threadIdx.x < ink2df::kTop &&
        (x[2 + threadIdx.x] != y[2 + threadIdx.x] ||
         x[2 + ink2df::kLogprobTop + threadIdx.x] != y[2 + ink2df::kLogprobTop + threadIdx.x]))
        atomicOr(&bad, 1u);
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(counts, 1u);
        atomicAdd(counts + 1, bad);
    }
}
