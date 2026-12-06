#pragma once
// TBQ2_0 / TBQ1_0 CUDA kernels: TBQ3_0's rotation (signs, unnormalized FWHT, norm correction) with a 4-level
// Lloyd-Max codebook (2 bits, 34 bytes per 128 values) or sign codes (1 bit, 18 bytes per 128 values).

#include "tbq3-cuda.cuh"

// must match turboq_fwht_centroids_2bit/_1bit in ggml-turboq-tables.h
static __constant__ float tbq2_centroids_2bit[4] = { -1.510418f, -0.452780f, 0.452780f, 1.510418f };
static __constant__ float tbq1_centroids_1bit[2] = { -0.797885f, 0.797885f };

template <int bits>
static __device__ __forceinline__ float tbq_lowbit_centroid(const int i) {
    return bits == 2 ? tbq2_centroids_2bit[i] : tbq1_centroids_1bit[i];
}

// code of value j in a block's qs
template <int bits>
static __device__ __forceinline__ int tbq_lowbit_code(const uint8_t * qs, const int j) {
    return bits == 2 ? (qs[j/4] >> (2*(j%4))) & 3 : (qs[j/8] >> (j%8)) & 1;
}

template <int bits, typename block_t>
static __device__ __forceinline__ void quantize_f32_tbq_lowbit_block(const float * __restrict__ x, block_t * __restrict__ y) {
    float norm_sq = 0.0f;
    for (int j = 0; j < 128; j++) norm_sq += x[j] * x[j];
    float norm = sqrtf(norm_sq);
    if (norm < 1e-10f) norm = 1e-10f;

    float unit[128];
    for (int j = 0; j < 128; j++) unit[j] = x[j] / norm;
    tbq3_rotate_forward(unit, unit, wht_signs1_tbq3, wht_signs2_tbq3);

    for (int j = 0; j < 128*bits/8; j++) y->qs[j] = 0;
    float recon_sq = 0.0f;
    for (int j = 0; j < 128; j++) {
        int i;
        if constexpr (bits == 2) {
            i = unit[j] < 0.0f ? (unit[j] < -0.981599f ? 0 : 1) : (unit[j] < 0.981599f ? 2 : 3);
            y->qs[j/4] |= i << (2*(j%4));
        } else {
            i = unit[j] < 0.0f ? 0 : 1;
            y->qs[j/8] |= i << (j%8);
        }
        const float c = tbq_lowbit_centroid<bits>(i);
        recon_sq += c*c;
    }
    float recon_norm = sqrtf(recon_sq);
    if (recon_norm < 1e-10f) recon_norm = 1e-10f;
    y->d = __float2half(norm / recon_norm);
}

static __device__ __forceinline__ void quantize_f32_tbq2_0_block(const float * __restrict__ x, block_tbq2_0 * __restrict__ y) {
    quantize_f32_tbq_lowbit_block<2>(x, y);
}

static __device__ __forceinline__ void quantize_f32_tbq1_0_block(const float * __restrict__ x, block_tbq1_0 * __restrict__ y) {
    quantize_f32_tbq_lowbit_block<1>(x, y);
}

// one CUDA block of 128 threads per 128-value block: codebook value -> s2 -> FWHT -> s1 -> inv_sqrt_128 -> norm
template <int bits, typename block_t>
static __global__ void k_tbq_lowbit_dequant_full(const block_t * __restrict__ src, float * __restrict__ y) {
    const int tid = threadIdx.x;
    const block_t * b = src + blockIdx.x;
    __shared__ float shared[128];

    float val = tbq_lowbit_centroid<bits>(tbq_lowbit_code<bits>(b->qs, tid)) * wht_signs2_tbq3[tid];
#pragma unroll
    for (int h = 1; h <= 16; h *= 2) {
        const float partner = __shfl_xor_sync(0xFFFFFFFF, val, h, 32);
        val = (tid & h) ? partner - val : val + partner;
    }
#pragma unroll
    for (int h = 32; h <= 64; h *= 2) {
        shared[tid] = val;
        __syncthreads();
        const float partner = shared[tid ^ h];
        __syncthreads();
        val = (tid & h) ? partner - val : val + partner;
    }
    constexpr float inv_sqrt_128 = 0.08838834764831845f;
    y[(int64_t) blockIdx.x*128 + tid] = val * wht_signs1_tbq3[tid] * inv_sqrt_128 * __half2float(b->d);
}

static void tbq2_dequant_full_cuda(const void * src, float * dst, int64_t n_blocks, cudaStream_t stream) {
    k_tbq_lowbit_dequant_full<2><<<n_blocks, 128, 0, stream>>>((const block_tbq2_0 *) src, dst);
}

static void tbq1_dequant_full_cuda(const void * src, float * dst, int64_t n_blocks, cudaStream_t stream) {
    k_tbq_lowbit_dequant_full<1><<<n_blocks, 128, 0, stream>>>((const block_tbq1_0 *) src, dst);
}
