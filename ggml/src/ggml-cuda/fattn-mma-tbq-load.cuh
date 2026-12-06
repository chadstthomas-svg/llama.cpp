#pragma once

// Tile loaders that let the MMA flash attention kernel read TurboQuant (TBQ1_0..TBQ4_0, TBQG1_0/TBQG2_0) K/V caches directly.
// A cache row is D/128 blocks of {fp16 norm, 1- to 4-bit codebook codes} in the rotated domain; the loader writes
// norm*centroid as f16 into the same shared tile layout the f16 loaders produce (swizzle included).
// Q is rotated before the kernel and the output rotated back after it (fattn.cu), so the kernel itself is unchanged.

#include "fattn-common.cuh"
#include "tbq3-cuda.cuh"
#include "tbq4-cuda.cuh"
#include "tbq-lowbit-cuda.cuh"
#include "tbqg-cuda.cuh"

template <ggml_type type>
static constexpr __host__ __device__ int fattn_tbq_block_size() {
    return type == GGML_TYPE_TBQ1_0 ? sizeof(block_tbq1_0) : type == GGML_TYPE_TBQ2_0 ? sizeof(block_tbq2_0) :
           type == GGML_TYPE_TBQ3_0 ? sizeof(block_tbq3_0) : type == GGML_TYPE_TBQ4_0 ? sizeof(block_tbq4_0) :
           type == GGML_TYPE_TBQG1_0 ? sizeof(block_tbqg1_0) : sizeof(block_tbqg2_0);
}

// values per block: 128 for TBQ, 256 (one head vector) for grouped TBQ
template <ggml_type type>
static constexpr __host__ __device__ int fattn_tbq_block_values() {
    return ggml_cuda_type_is_tbqg(type) ? QK_TBQG : 128;
}

// codebook value of code q, scaled by d. The codebooks are symmetric and sorted, so the top bit is the sign and the
// rest picks a magnitude: register selects instead of a __constant__ table, which serializes lanes that read different
// entries. (Values must match tbq3_centroids_3bit, d_tbq4_centroids and tbq2_centroids_2bit.)
template <ggml_type type>
static __device__ __forceinline__ float flash_attn_tbq_value(const uint32_t q, const float d) {
    if constexpr (type == GGML_TYPE_TBQ4_0) {
        const uint32_t m = (q & 8) ? (q & 7) : (~q & 7);
        const float lo = (m & 2) ? ((m & 1) ? 0.083317f : 0.058069f) : ((m & 1) ? 0.034311f : 0.011353f);
        const float hi = (m & 2) ? ((m & 1) ? 0.241556f : 0.182907f) : ((m & 1) ? 0.143047f : 0.111065f);
        const float a  = (m & 4) ? hi : lo;
        return (q & 8) ? a*d : -a*d;
    } else if constexpr (type == GGML_TYPE_TBQ3_0) {
        const uint32_t m = (q & 4) ? (q & 3) : (~q & 3);
        const float a = (m & 2) ? ((m & 1) ? 2.151946f : 1.343909f) : ((m & 1) ? 0.756005f : 0.245094f);
        return (q & 4) ? a*d : -a*d;
    } else if constexpr (type == GGML_TYPE_TBQ2_0) {
        const float a = ((q ^ (q >> 1)) & 1) ? 0.452780f : 1.510418f;
        return (q & 2) ? a*d : -a*d;
    } else {
        return (q & 1) ? 0.797885f*d : -0.797885f*d;
    }
}

// values 8g..8g+7 of a block
template <ggml_type type>
static __device__ __forceinline__ void flash_attn_tbq_decode8(const uint8_t * __restrict__ blk, const int g, half2 * __restrict__ out) {
    const float d = __half2float(*(const half *) blk);
    const uint8_t * qs = blk + sizeof(ggml_half);
    if constexpr (ggml_cuda_type_is_tbqg(type)) {
        // fixed width per chunk; dropped chunks are zero and read nothing
        const int w = tbqg_width<type>(g);
        if (w == 0) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                out[l] = make_half2(0.0f, 0.0f);
            }
            return;
        }
        const uint32_t packed = tbqg_chunk_bits<type>(qs, g);
        const uint32_t mask   = (1u << w) - 1;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            out[l] = make_half2(tbqg_code_value(w, (packed >> (w*(2*l + 0))) & mask, d),
                                tbqg_code_value(w, (packed >> (w*(2*l + 1))) & mask, d));
        }
        return;
    }
    constexpr int bits = type == GGML_TYPE_TBQ4_0 ? 4 : type == GGML_TYPE_TBQ3_0 ? 3 : type == GGML_TYPE_TBQ2_0 ? 2 : 1;
    constexpr uint32_t mask = (1u << bits) - 1;
    // the 8*bits code bits of the group, value j at bits*j (TBQ4: low nibble first, the same order)
    uint32_t packed = 0;
#pragma unroll
    for (int b = 0; b < bits; ++b) {
        packed |= (uint32_t) qs[bits*g + b] << (8*b);
    }
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        out[l] = make_half2(flash_attn_tbq_value<type>((packed >> (bits*(2*l + 0))) & mask, d),
                            flash_attn_tbq_value<type>((packed >> (bits*(2*l + 1))) & mask, d));
    }
}

// I rows of J values; the kernel picks nbatch_K2 == DKQ/2 and nbatch_V2 == DV/2 for D = 128/256, so a call is always whole rows.
template <int warp_size, int nwarps, int I, int J, int stride_tile, bool oob_check, bool use_sparse, bool KV_indirection, bool use_swizzle, ggml_type type>
static __device__ __forceinline__ void flash_attn_load_tile_tbq(
        const uint8_t * const __restrict__ KV, half2 * const __restrict__ tile_KV, const int D2, const int stride_KV,
        const int k_VKQ_0, const int i_sup, const int32_t * const __restrict__ indices) {
    static_assert(J % fattn_tbq_block_values<type>() == 0, "TBQ rows are whole blocks");
    static_assert(!use_sparse || KV_indirection, "use_sparse requires KV_indirection");
    constexpr int bs             = fattn_tbq_block_size<type>();
    constexpr int chunks_per_blk = fattn_tbq_block_values<type>()/8;
    constexpr int chunks_per_row = J/8; // 8 values = 16 bytes of tile per chunk
    constexpr int nthreads       = warp_size*nwarps;
    GGML_UNUSED(D2);

    const int tid = threadIdx.y*warp_size + threadIdx.x;
    char * const tile_bytes = (char *) tile_KV;

#pragma unroll 4
    for (int c = tid; c < I*chunks_per_row; c += nthreads) {
        const int i = c / chunks_per_row;
        const int k = c % chunks_per_row;

        int64_t i_KV = -1;
        if constexpr (use_sparse) {
            i_KV = i < i_sup ? indices[k_VKQ_0 + i] : -1;
        } else if (!oob_check || i < i_sup) {
            if constexpr (KV_indirection) {
                i_KV = indices ? max(indices[k_VKQ_0 + i], 0) : k_VKQ_0 + i;
            } else {
                i_KV = k_VKQ_0 + i;
            }
        }

        __align__(16) half2 v[4];
        if (i_KV >= 0) {
            flash_attn_tbq_decode8<type>(KV + i_KV*stride_KV + (k/chunks_per_blk)*bs, k % chunks_per_blk, v);
        } else {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                v[l] = make_half2(0.0f, 0.0f);
            }
        }

        uint32_t offset = i*stride_tile*sizeof(half2) + k*16;
        if constexpr (use_swizzle) {
            offset = ggml_cuda_mma::swizzle<stride_tile*sizeof(half2), char>(offset, i);
        }
        ggml_cuda_memcpy_1<16>(tile_bytes + offset, v);
    }
}

template <int warp_size, int nwarps, int I, int J, int stride_tile, bool use_cp_async, bool oob_check, bool use_sparse, bool KV_indirection, bool use_swizzle, ggml_type type>
struct flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, use_cp_async, oob_check, use_sparse, KV_indirection, use_swizzle, fattn_kv_tbq_byte<type>, half2> {
    static __device__ __forceinline__ void load(
            const fattn_kv_tbq_byte<type> * const __restrict__ KV, half2 * const __restrict__ tile_KV, const int D2, const int stride_KV,
            const int k_VKQ_0, const int i_sup, const int32_t * const __restrict__ indices) {
        flash_attn_load_tile_tbq<warp_size, nwarps, I, J, stride_tile, oob_check, use_sparse, KV_indirection, use_swizzle, type>(
            (const uint8_t *) KV, tile_KV, D2, stride_KV, k_VKQ_0, i_sup, indices);
    }
};
