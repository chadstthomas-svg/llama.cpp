#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define AIE_HOST_AVX2 1
#endif

namespace aie_host {

inline uint16_t bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

inline void convert_scalar(const float * source, uint16_t * output, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        const uint16_t bits = bf16(source[i]);
        uint32_t input;
        std::memcpy(&input, source + i, sizeof(input));
        if ((input & 0x7f800000) == 0x7f800000 || (bits & 0x7fff) >= 0x7f7f) throw std::invalid_argument("AIE activations must round to finite BF16 and BFP");
        output[i] = bits;
    }
}

#ifdef AIE_HOST_AVX2
__attribute__((target("avx2"))) inline void convert_avx2(const float * source, uint16_t * output, size_t count) {
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m256i bits = _mm256_castps_si256(_mm256_loadu_ps(source + i));
        const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
        const __m256i rounded = _mm256_add_epi32(bits, _mm256_add_epi32(lsb, _mm256_set1_epi32(0x7fff)));
        const __m256i upper = _mm256_srli_epi32(rounded, 16);
        const __m256i nonfinite = _mm256_cmpgt_epi32(_mm256_and_si256(upper, _mm256_set1_epi32(0x7fff)), _mm256_set1_epi32(0x7f7e));
        const __m256i invalid_source = _mm256_cmpeq_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(0x7f800000)), _mm256_set1_epi32(0x7f800000));
        if (_mm256_movemask_epi8(_mm256_or_si256(nonfinite, invalid_source))) throw std::invalid_argument("AIE activations must round to finite BF16 and BFP");
        const __m128i packed = _mm_packus_epi32(_mm256_castsi256_si128(upper), _mm256_extracti128_si256(upper, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(output + i), packed);
    }
    convert_scalar(source + i, output + i, count - i);
}
#endif

inline void convert(const float * source, uint16_t * output, size_t count) {
    if (!count) return;
#ifdef AIE_HOST_AVX2
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    if (has_avx2) { convert_avx2(source, output, count); return; }
#endif
    convert_scalar(source, output, count);
}

#ifdef AIE_HOST_AVX2
__attribute__((target("avx2"), always_inline)) inline __m256i upper_bits_bo_avx2(__m256i bits) {
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    const __m256i upper = _mm256_srli_epi32(_mm256_add_epi32(bits, _mm256_add_epi32(lsb, _mm256_set1_epi32(0x7fff))), 16);
    const __m256i overflow = _mm256_cmpgt_epi32(_mm256_and_si256(upper, _mm256_set1_epi32(0x7fff)), _mm256_set1_epi32(0x7f7e));
    const __m256i nonfinite = _mm256_cmpeq_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(0x7f800000)), _mm256_set1_epi32(0x7f800000));
    if (_mm256_movemask_epi8(_mm256_or_si256(overflow, nonfinite))) {
        _mm_sfence();
        throw std::invalid_argument("AIE activations must round to finite BF16 and BFP");
    }
    return upper;
}

__attribute__((target("avx2"))) inline void convert_bo_avx2(const float * source, uint16_t * output, size_t count, size_t padded) {
    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        const __m256i low = upper_bits_bo_avx2(_mm256_castps_si256(_mm256_loadu_ps(source + i)));
        const __m256i high = upper_bits_bo_avx2(_mm256_castps_si256(_mm256_loadu_ps(source + i + 8)));
        const __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(low, high), 0xd8);
        _mm256_stream_si256(reinterpret_cast<__m256i *>(output + i), packed);
    }
    try { convert_scalar(source + i, output + i, count - i); }
    catch (...) { _mm_sfence(); throw; }
    i = count;
    while (i < padded && i % 16) output[i++] = 0;
    for (; i + 16 <= padded; i += 16) _mm256_stream_si256(reinterpret_cast<__m256i *>(output + i), _mm256_setzero_si256());
    for (; i < padded; ++i) output[i] = 0;
    _mm_sfence();
}
#endif

inline void convert_bo(const float * source, uint16_t * output, size_t count, size_t padded) {
    if (padded < count) throw std::invalid_argument("AIE activation padding is smaller than the source");
    if (!padded) return;
    // NOTE (U33): an OMP fan-out over chunks here was measured −14 t/s
    // (103.2 vs 117.5) — same pathology as GGML_AIE_FA_SMPAR (−1.4): adding
    // OpenMP regions on the graph thread costs far more than the parallel
    // convert/expand saves. Do NOT re-add without a root-cause fix.
#ifdef AIE_HOST_AVX2
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    if (has_avx2 && reinterpret_cast<uintptr_t>(output) % 32 == 0) {
        convert_bo_avx2(source, output, count, padded);
        return;
    }
#endif
    convert(source, output, count);
    std::memset(output + count, 0, (padded - count) * sizeof(uint16_t));
}

inline void expand_scalar(const uint16_t * source, float * output, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        const uint32_t bits = uint32_t(source[i]) << 16;
        std::memcpy(output + i, &bits, sizeof(bits));
    }
}

#ifdef AIE_HOST_AVX2
__attribute__((target("avx2"))) inline void expand_avx2(const uint16_t * source, float * output, size_t count) {
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i *>(source + i));
        const __m256i bits = _mm256_slli_epi32(_mm256_cvtepu16_epi32(packed), 16);
        _mm256_storeu_ps(output + i, _mm256_castsi256_ps(bits));
    }
    expand_scalar(source + i, output + i, count - i);
}
#endif

inline void expand(const uint16_t * source, float * output, size_t count) {
    if (!count) return;
#ifdef AIE_HOST_AVX2
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    if (has_avx2) { expand_avx2(source, output, count); return; }
#endif
    expand_scalar(source, output, count);
}

#ifdef AIE_HOST_AVX2
__attribute__((target("avx2"))) inline void copy_stream_avx2(const void * source, void * output, size_t bytes, bool from_bo) {
    const auto * in = static_cast<const unsigned char *>(source);
    auto * out = static_cast<unsigned char *>(output);
    size_t i = 0;
    for (; i + 32 <= bytes; i += 32) {
        const __m256i value = from_bo ? _mm256_stream_load_si256(reinterpret_cast<const __m256i *>(in + i)) : _mm256_loadu_si256(reinterpret_cast<const __m256i *>(in + i));
        if (from_bo) _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + i), value);
        else _mm256_stream_si256(reinterpret_cast<__m256i *>(out + i), value);
    }
    std::memcpy(out + i, in + i, bytes - i);
    if (!from_bo) _mm_sfence();
}

__attribute__((target("avx2"))) inline void expand_stream_avx2(const uint16_t * source, float * output, size_t count) {
    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        const __m256i packed = _mm256_stream_load_si256(reinterpret_cast<const __m256i *>(source + i));
        const __m256i lo = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(packed)), 16);
        const __m256i hi = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(packed, 1)), 16);
        _mm256_storeu_ps(output + i, _mm256_castsi256_ps(lo));
        _mm256_storeu_ps(output + i + 8, _mm256_castsi256_ps(hi));
    }
    expand_scalar(source + i, output + i, count - i);
}

// AVX-512 + non-temporal stores: the dst write is 2x the source bytes
// (bf16→f32), so write-allocate traffic dominates — NT stores skip the
// RFO and writeback (U33: output_ms was 1.9-2.2 s/pass on the critical
// path). Requires 64-byte-aligned output; one sfence after the NT loop.
__attribute__((target("avx512f,avx512vl"))) inline void expand_stream_avx512(const uint16_t * source, float * output, size_t count) {
    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        const __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(source + i));
        const __m512i lo = _mm512_slli_epi32(_mm512_cvtepu16_epi32(packed), 16);
        _mm512_stream_ps(output + i, _mm512_castsi512_ps(lo));
    }
    _mm_sfence();
    expand_scalar(source + i, output + i, count - i);
}
#endif

inline void copy_bo(const void * source, void * output, size_t bytes, bool from_bo) {
    if (!bytes) return;
#ifdef AIE_HOST_AVX2
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    const void * aligned = from_bo ? source : output;
    if (has_avx2 && reinterpret_cast<uintptr_t>(aligned) % 32 == 0) { copy_stream_avx2(source, output, bytes, from_bo); return; }
#endif
    std::memcpy(output, source, bytes);
}

inline void expand_bo(const uint16_t * source, float * output, size_t count) {
    if (!count) return;
#ifdef AIE_HOST_AVX2
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    if (has_avx2 && reinterpret_cast<uintptr_t>(source) % 32 == 0) {
        static const bool has_avx512 =
            __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vl");
        // NOTE (U33): an OMP fan-out over chunks here measured −14 t/s — see
        // the convert_bo note; serial AVX-512 NT stores are the fast path.
        if (has_avx512 && reinterpret_cast<uintptr_t>(output) % 64 == 0) {
            expand_stream_avx512(source, output, count);   // NT stores
            return;
        }
        expand_stream_avx2(source, output, count);
        return;
    }
#endif
    expand(source, output, count);
}

} // namespace aie_host
