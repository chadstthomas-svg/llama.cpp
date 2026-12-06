#include "top-k-rows.cuh"

// ggml_top_k_rows: per group of n_group rows the distinct kept cells in ascending order. The cells of a batch of groups
// are set in one bitmap of n_kv bits per group, then each group's bitmap is compacted into its list.
// ggml_top_k_rows_mask: per row a 0 where the row keeps the cell of a list entry (binary search in the ascending list).

#define TOP_K_ROWS_BLOCK_SIZE   256
#define TOP_K_ROWS_COMPACT_SIZE 1024
// bitmap memory of one batch of groups
#define TOP_K_ROWS_BITMAP_BYTES (size_t(256) << 20)

struct top_k_rows_src {
    const int32_t * top_k;
    const float   * score;
    const int32_t * range; // instead of score: the live picks of row i are [range[2i], range[2i + 1])
    const int32_t * blocks;
    const int32_t * extra;
    int64_t n_kv, n_top, n_pick, n_blk, n_extra;
    int64_t sk0, sk1, ss0, ss1, sb0, sb1, se0, se1;
};

// cell of pick slot idx (0 <= idx < n_top*n_blk + n_extra) of row i, -1 when it is not kept
static __device__ __forceinline__ int32_t top_k_rows_cell(const top_k_rows_src & s, const int64_t i, const int64_t idx) {
    int32_t c;
    if (idx < s.n_top*s.n_blk) {
        const int64_t j = idx / s.n_blk;
        const int64_t k = idx % s.n_blk;
        const int32_t p = s.top_k[j*s.sk0 + i*s.sk1];
        if (p < 0 || p >= s.n_pick) {
            return -1;
        }
        if (s.score && !(s.score[p*s.ss0 + i*s.ss1] > -INFINITY)) {
            return -1;
        }
        if (s.range && (p < s.range[i*s.ss1] || p >= s.range[s.ss0 + i*s.ss1])) {
            return -1;
        }
        c = s.blocks ? s.blocks[k*s.sb0 + p*s.sb1] : p;
    } else {
        c = s.extra[(idx - s.n_top*s.n_blk)*s.se0 + i*s.se1];
    }
    return c >= 0 && c < s.n_kv ? c : -1;
}

// one block per row of the batch
static __global__ void top_k_rows_scatter(const top_k_rows_src s, uint32_t * bitmap, const int64_t n_words, const int n_group, const int64_t i0) {
    const int64_t i = i0 + blockIdx.x;
    uint32_t * bm = bitmap + (blockIdx.x / n_group)*n_words;
    const int64_t n_slots = s.n_top*s.n_blk + s.n_extra;
    for (int64_t idx = threadIdx.x; idx < n_slots; idx += blockDim.x) {
        const int32_t c = top_k_rows_cell(s, i, idx);
        if (c >= 0) {
            atomicOr(bm + (c >> 5), 1u << (c & 31));
        }
    }
}

// one block per group of the batch: each thread compacts a contiguous range of words, offsets by a block scan
template <int NT>
__launch_bounds__(NT) static __global__ void top_k_rows_compact(
        const uint32_t * bitmap, int32_t * dst, const int64_t n_words, const int64_t n_rows, const int64_t sd1, const int64_t g0) {
    constexpr int nwarps = NT/WARP_SIZE;
    __shared__ int warp_sum[nwarps];
    __shared__ int total;

    const uint32_t * bm  = bitmap + blockIdx.x*n_words;
    int32_t        * out = dst + (g0 + blockIdx.x)*sd1;

    const int64_t per = (n_words + NT - 1)/NT;
    const int64_t w0  = min(int64_t(threadIdx.x)*per, n_words);
    const int64_t w1  = min(w0 + per, n_words);

    int cnt = 0;
    for (int64_t w = w0; w < w1; ++w) {
        cnt += __popc(bm[w]);
    }

    // exclusive scan: within the warp, then over the warp sums
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    int incl = cnt;
#pragma unroll
    for (int o = 1; o < WARP_SIZE; o *= 2) {
        const int v = __shfl_up_sync(0xFFFFFFFF, incl, o);
        if (lane >= o) {
            incl += v;
        }
    }
    if (lane == WARP_SIZE - 1) {
        warp_sum[warp] = incl;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int k = 0; k < nwarps; ++k) {
            const int v = warp_sum[k];
            warp_sum[k] = acc;
            acc += v;
        }
        total = acc;
    }
    __syncthreads();

    int64_t off = warp_sum[warp] + incl - cnt;
    for (int64_t w = w0; w < w1 && off < n_rows; ++w) {
        uint32_t bits = bm[w];
        while (bits && off < n_rows) {
            const int b = __ffs(bits) - 1;
            bits &= bits - 1;
            out[off++] = int32_t(w*32 + b);
        }
    }
    for (int64_t u = int64_t(total) + threadIdx.x; u < n_rows; u += NT) {
        out[u] = -1;
    }
}

// one block per row: -inf everywhere, then 0 at the list positions of the row's cells
static __global__ void top_k_rows_mask_kernel(
        const top_k_rows_src s, const int32_t * rows, half * dst, const int64_t n_rows, const int n_group, const int64_t sr1, const int64_t sd1) {
    const int64_t i = blockIdx.x;
    const uint32_t * list = (const uint32_t *) rows + (i/n_group)*sr1;
    half * out = dst + i*sd1;

    for (int64_t u = threadIdx.x; u < n_rows; u += blockDim.x) {
        out[u] = __float2half(-INFINITY);
    }
    __syncthreads();

    const int64_t n_slots = s.n_top*s.n_blk + s.n_extra;
    for (int64_t idx = threadIdx.x; idx < n_slots; idx += blockDim.x) {
        const int32_t c = top_k_rows_cell(s, i, idx);
        if (c < 0) {
            continue;
        }
        // ascending with the -1 padding (UINT32_MAX) at the end
        int64_t lo = 0;
        int64_t hi = n_rows;
        while (lo < hi) {
            const int64_t mid = (lo + hi)/2;
            if (list[mid] < uint32_t(c)) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo < n_rows && list[lo] == uint32_t(c)) {
            out[lo] = __float2half(0.0f);
        }
    }
}

void ggml_cuda_op_top_k_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];
    const ggml_tensor * rows   = dst->src[4];

    cudaStream_t stream = ctx.stream();

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    top_k_rows_src s;
    s.top_k   = (const int32_t *) top_k->data;
    const bool is_range = score && score->type == GGML_TYPE_I32;
    s.score   = score && !is_range ? (const float   *) score->data : nullptr;
    s.range   = is_range           ? (const int32_t *) score->data : nullptr;
    s.blocks  = blocks ? (const int32_t *) blocks->data : nullptr;
    s.extra   = extra  ? (const int32_t *) extra->data  : nullptr;
    s.n_kv    = ggml_get_op_params_i32(dst, 0);
    s.n_top   = top_k->ne[0];
    s.n_blk   = blocks ? blocks->ne[0] : 1;
    s.n_pick  = blocks ? blocks->ne[1] : score && !is_range ? score->ne[0] : s.n_kv;
    s.n_extra = extra ? extra->ne[0] : 0;
    s.sk0 = top_k->nb[0]/si; s.sk1 = top_k->nb[1]/si;
    // f32 and i32 strides alike
    s.ss0 = score  ? score->nb[0]/sf  : 0; s.ss1 = score  ? score->nb[1]/sf  : 0;
    s.sb0 = blocks ? blocks->nb[0]/si : 0; s.sb1 = blocks ? blocks->nb[1]/si : 0;
    s.se0 = extra  ? extra->nb[0]/si  : 0; s.se1 = extra  ? extra->nb[1]/si  : 0;

    const int     n_group = ggml_get_op_params_i32(dst, 1);
    const int64_t n_rows  = dst->ne[0];

    if (ggml_get_op_params_i32(dst, 2) != 0) {
        GGML_ASSERT(dst->type == GGML_TYPE_F16 && dst->nb[0] == sizeof(half));
        top_k_rows_mask_kernel<<<dst->ne[1], TOP_K_ROWS_BLOCK_SIZE, 0, stream>>>(
            s, (const int32_t *) rows->data, (half *) dst->data, n_rows, n_group, rows->nb[1]/si, dst->nb[1]/sizeof(half));
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    GGML_ASSERT(dst->type == GGML_TYPE_I32 && dst->nb[0] == si);
    const int64_t n_groups = dst->ne[1];
    const int64_t n_words  = (s.n_kv + 31)/32;
    const int64_t g_batch  = std::max<int64_t>(1, std::min<int64_t>(n_groups, TOP_K_ROWS_BITMAP_BYTES/(n_words*sizeof(uint32_t))));

    ggml_cuda_pool_alloc<uint32_t> bitmap(ctx.pool(), g_batch*n_words);
    for (int64_t g0 = 0; g0 < n_groups; g0 += g_batch) {
        const int64_t ng = std::min(g_batch, n_groups - g0);
        CUDA_CHECK(cudaMemsetAsync(bitmap.get(), 0, ng*n_words*sizeof(uint32_t), stream));
        top_k_rows_scatter<<<ng*n_group, TOP_K_ROWS_BLOCK_SIZE, 0, stream>>>(s, bitmap.get(), n_words, n_group, g0*n_group);
        CUDA_CHECK(cudaGetLastError());
        top_k_rows_compact<TOP_K_ROWS_COMPACT_SIZE><<<ng, TOP_K_ROWS_COMPACT_SIZE, 0, stream>>>(
            bitmap.get(), (int32_t *) dst->data, n_words, n_rows, dst->nb[1]/si, g0);
        CUDA_CHECK(cudaGetLastError());
    }
}
