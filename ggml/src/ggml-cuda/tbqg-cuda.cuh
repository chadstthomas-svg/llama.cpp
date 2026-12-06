#pragma once
// Grouped TurboQuant (TBQG1_0 / TBQG2_0) CUDA helpers, see block_tbqg1_0 in ggml-common.h. The graph has already moved
// each 256-value head vector into its calibrated basis, so there is no rotation here: d = rms of the vector, then per
// 8-value chunk codes of a fixed width (4, 3, 2, 1 bits, then dropped chunks). Must match tbqg_* in ggml-turboq.c.

#include "common.cuh"

template <ggml_type type> struct tbqg_layout;
template <> struct tbqg_layout<GGML_TYPE_TBQG1_0> {
    static constexpr int n4 = TBQG1_N4, n3 = TBQG1_N3, n2 = TBQG1_N2, n1 = TBQG1_N1;
    using block = block_tbqg1_0;
};
template <> struct tbqg_layout<GGML_TYPE_TBQG2_0> {
    static constexpr int n4 = TBQG2_N4, n3 = TBQG2_N3, n2 = TBQG2_N2, n1 = TBQG2_N1;
    using block = block_tbqg2_0;
};

static constexpr __host__ __device__ bool ggml_cuda_type_is_tbqg(const ggml_type type) {
    return type == GGML_TYPE_TBQG1_0 || type == GGML_TYPE_TBQG2_0;
}

// code width of chunk c (8 values)
template <ggml_type type>
static constexpr __host__ __device__ int tbqg_width(const int c) {
    using L = tbqg_layout<type>;
    return c < L::n4 ? 4 : c < L::n4 + L::n3 ? 3 : c < L::n4 + L::n3 + L::n2 ? 2 : c < L::n4 + L::n3 + L::n2 + L::n1 ? 1 : 0;
}

// byte offset of chunk c's codes in qs
template <ggml_type type>
static constexpr __host__ __device__ int tbqg_offset(const int c) {
    using L = tbqg_layout<type>;
    return c < L::n4                         ? 4*c :
           c < L::n4 + L::n3                 ? 4*L::n4 + 3*(c - L::n4) :
           c < L::n4 + L::n3 + L::n2         ? 4*L::n4 + 3*L::n3 + 2*(c - L::n4 - L::n3) :
           c < L::n4 + L::n3 + L::n2 + L::n1 ? 4*L::n4 + 3*L::n3 + 2*L::n2 + (c - L::n4 - L::n3 - L::n2) :
                                               4*L::n4 + 3*L::n3 + 2*L::n2 + L::n1;
}

// magnitude m of a w-bit code (gained Lloyd-Max), register selects
static __device__ __forceinline__ float tbqg_mag(const int w, const uint32_t m) {
    if (w == 4) {
        const float lo = (m & 2) ? ((m & 1) ? 0.946849f : 0.659901f) : ((m & 1) ? 0.389905f : 0.129009f);
        const float hi = (m & 2) ? ((m & 1) ? 2.745664f : 2.078917f) : ((m & 1) ? 1.625788f : 1.262242f);
        return (m & 4) ? hi : lo;
    }
    if (w == 3) {
        return (m & 2) ? ((m & 1) ? 2.190110f : 1.367743f) : ((m & 1) ? 0.769413f : 0.249441f);
    }
    if (w == 2) {
        return (m & 1) ? 1.607812f : 0.481976f;
    }
    return 1.0f;
}

// magnitude index of |u| for width w
static __device__ __forceinline__ uint32_t tbqg_level(const int w, const float a) {
    if (w == 4) {
        return (a >= 0.258222f) + (a >= 0.522404f) + (a >= 0.799550f) + (a >= 1.099286f) +
               (a >= 1.437139f) + (a >= 1.843532f) + (a >= 2.400803f);
    }
    if (w == 3) {
        return (a >= 0.500550f) + (a >= 1.049957f) + (a >= 1.747927f);
    }
    if (w == 2) {
        return a >= 0.981599f;
    }
    return 0;
}

// value of a w-bit code scaled by d
static __device__ __forceinline__ float tbqg_code_value(const int w, const uint32_t code, const float d) {
    const float a = tbqg_mag(w, code & ((1u << (w - 1)) - 1))*d;
    return (code >> (w - 1)) ? a : -a;
}

// the 8w code bits of chunk c
template <ggml_type type>
static __device__ __forceinline__ uint32_t tbqg_chunk_bits(const uint8_t * __restrict__ qs, const int c) {
    const int w   = tbqg_width<type>(c);
    const int off = tbqg_offset<type>(c);
    uint32_t packed = 0;
    for (int b = 0; b < w; ++b) {
        packed |= (uint32_t) qs[off + b] << (8*b);
    }
    return packed;
}

// one thread per 256-value block (set_rows)
template <ggml_type type>
static __device__ __forceinline__ void quantize_f32_tbqg_block(const float * __restrict__ x, typename tbqg_layout<type>::block * __restrict__ y) {
    float ss = 0.0f;
    for (int j = 0; j < QK_TBQG; ++j) {
        ss += x[j]*x[j];
    }
    const float d  = sqrtf(ss/QK_TBQG);
    const float id = d > 1e-30f ? 1.0f/d : 0.0f;
    y->d = __float2half(d);
    for (int c = 0; c < QK_TBQG/8; ++c) {
        const int w = tbqg_width<type>(c);
        if (w == 0) {
            break;
        }
        uint32_t packed = 0;
        for (int i = 0; i < 8; ++i) {
            const float u = x[8*c + i]*id;
            const uint32_t code = ((uint32_t) (u >= 0.0f) << (w - 1)) | tbqg_level(w, fabsf(u));
            packed |= code << (w*i);
        }
        const int off = tbqg_offset<type>(c);
        for (int b = 0; b < w; ++b) {
            y->qs[off + b] = (uint8_t) (packed >> (8*b));
        }
    }
}

static __device__ __forceinline__ void quantize_f32_tbqg1_0_block(const float * __restrict__ x, block_tbqg1_0 * __restrict__ y) {
    quantize_f32_tbqg_block<GGML_TYPE_TBQG1_0>(x, y);
}

static __device__ __forceinline__ void quantize_f32_tbqg2_0_block(const float * __restrict__ x, block_tbqg2_0 * __restrict__ y) {
    quantize_f32_tbqg_block<GGML_TYPE_TBQG2_0>(x, y);
}

// value j of a block
template <ggml_type type>
static __device__ __forceinline__ float tbqg_value(const typename tbqg_layout<type>::block * __restrict__ b, const int j) {
    const int c = j/8;
    const int w = tbqg_width<type>(c);
    if (w == 0) {
        return 0.0f;
    }
    const uint32_t code = (tbqg_chunk_bits<type>(b->qs, c) >> (w*(j % 8))) & ((1u << w) - 1);
    return tbqg_code_value(w, code, __half2float(b->d));
}

// one CUDA block of 256 threads per 256-value block
template <ggml_type type>
static __global__ void k_tbqg_dequant_full(const typename tbqg_layout<type>::block * __restrict__ src, float * __restrict__ y) {
    y[(int64_t) blockIdx.x*QK_TBQG + threadIdx.x] = tbqg_value<type>(src + blockIdx.x, threadIdx.x);
}

static void tbqg_dequant_full_cuda(const ggml_type type, const void * src, float * dst, const int64_t n_blocks, cudaStream_t stream) {
    if (type == GGML_TYPE_TBQG1_0) {
        k_tbqg_dequant_full<GGML_TYPE_TBQG1_0><<<n_blocks, QK_TBQG, 0, stream>>>((const block_tbqg1_0 *) src, dst);
    } else {
        k_tbqg_dequant_full<GGML_TYPE_TBQG2_0><<<n_blocks, QK_TBQG, 0, stream>>>((const block_tbqg2_0 *) src, dst);
    }
}
