//===- bfp_avx.h --------------------------------------------------*- C++ -*-===//
//
// AVX2 block encoder for the AIE bfp16ebs8 stream: exactly 8 f32 -> 9 bytes,
// BIT-EXACT with floatToBfp16(8, 8, ...) from bfp_pack.h for every finite
// input. floatToBfp16 stays the reference implementation; this header exists
// so aie_pack_bfp_tile (U27 attention K/V streams, ~3.15 M blocks / FA node)
// stops paying one std::vector heap allocation + two scalar passes per block
// (the "s2-pack" stage in the U26 tasklist ledger).
//
// Layout produced (identical to floatToBfp16, mbits=7, block=8):
//   out[0]    = maxExp  (max of the raw 8-bit exponent fields of the block)
//   out[1+i]  = per-value int8 mantissa, two's complement, truncated to 7
//               bits (arithmetic shift by maxExp - exp), or the 0x00/0xff
//               clamp when maxExp - exp >= 32.
//
// Reference semantics being reproduced (floatToBfp16 body, block=size=8):
//   maxExp = max_i((bits_i >> 23) & 0xff)                 // unsigned
//   per element:
//     exp    = (bits >> 23) & 0xff
//     mant   = (bits & 0x7fffff) | (exp ? 0x800000 : 0)    // implicit bit
//     if (exp >= 255) throw std::invalid_argument(...)    // non-finite
//     v32    = sign ? ~mant + 1 : mant                     // uint32 two's comp
//     v8     = (uint8_t)(v32 >> 17)                       // logical, truncates
//     d      = maxExp - exp                               // unsigned, 0..254
//     out_i  = d >= 32 ? (sign ? 0xff : 0x00)
//                     : (uint8_t)((int8_t)v8 >> d)        // arithmetic shift
//
// Equivalence the AVX2 path relies on (all verified bit-for-bit by
// /tmp/bfp_avx_test.cpp against floatToBfp16, >= 1M random blocks + the real
// V-stream of an FA node):
//   * v8's sign bit is bit 24 of v32, and bits 25..31 of v32 are copies of
//     it (v32 = +/- mant with |mant| < 2^24), so for d in [0,7]:
//         (uint8)((int8)v8 >> d) == (uint8)(v32 arith >> (17 + d))
//     (window bits 17+d..24+d, sign fill == original bits).
//   * for 8 <= d <= 31 both sides reduce to the sign clamp of v32 (== sign
//     clamp of v8; for mant == 0 both are 0, including -0.0, which the
//     reference's d < 32 branch yields as 0x00 while its d >= 32 clamp
//     yields 0xff from the original sign bit — the two branches are kept
//     distinct here exactly as in the reference).
//   * for d >= 32 the reference clamps with the ORIGINAL sign bit, so the
//     AVX2 path blends in signmask = bits >> 31 for those lanes only.
//   * VPSRAV (variable per-lane dword arithmetic shift) is only relied on
//     for counts 17..31: cnt = 17 + min(d, 14), which is exact for d <= 7
//     and saturates to the sign for d >= 8 (where the result is discarded
//     into the sign-clamp value anyway). Counts >= 32 are never issued.
//
// Behavior notes:
//   * Reads exactly the 8 input floats (one 32-byte load) and writes exactly
//     9 output bytes (one byte store + one 8-byte store). No temporaries.
//   * Non-finite input (exp field 255): throws std::invalid_argument with
//     the same message as floatToBfp16. The reference throws after having
//     already written the earlier elements of the block and before writing
//     the maxExp byte; this encoder throws before writing anything. Both
//     exceptions propagate through graph_compute's catch (op -> ABORTED,
//     kernels cleared), so the partial-buffer difference is not observable.
//   * No AVX2 at runtime (or non-x86): bfp_avx_encode_block_scalar, a
//     branch-for-branch scalar copy of the reference with the per-block
//     vector allocation removed — also bit-exact with floatToBfp16.
//
// Runtime dispatch mirrors bf16_host.h: the TU is built without -mavx2
// (GGML_AVX2=OFF), so the AVX2 body carries __attribute__((target("avx2")))
// and is gated on __builtin_cpu_supports("avx2").
//
//===----------------------------------------------------------------------===//
#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define BFP_AVX_HOST 1
#endif

#ifdef BFP_AVX_HOST
// Core: encode 8 f32 bit patterns (already in a vector) -> 9 bytes.
// Bit-exact with floatToBfp16(8, 8, ...); caller must have verified
// __builtin_cpu_supports("avx2"). The bits vector may come from a plain
// 32-byte load (bfp_avx_encode_block_avx2) or from a fused gather in the
// caller (aie_pack_bfp_tile) that skips the float[8] stack roundtrip.
__attribute__((target("avx2"))) inline void bfp_avx_encode_bits_avx2(__m256i bits, uint8_t * out) {
    // Raw exponent fields, 0..255 (signed-safe for the max below).
    const __m256i exp = _mm256_and_si256(_mm256_srli_epi32(bits, 23), _mm256_set1_epi32(0xff));

    // maxExp = horizontal max of the 8 exponent lanes.
    __m128i mx = _mm_max_epi32(_mm256_castsi256_si128(exp), _mm256_extracti128_si256(exp, 1));
    mx = _mm_max_epi32(mx, _mm_srli_si128(mx, 8));
    mx = _mm_max_epi32(mx, _mm_srli_si128(mx, 4));
    const int maxExp = _mm_cvtsi128_si32(mx);

    // Reference: if (exp >= 255) throw "BFP weights must be finite".
    // exp is masked to 8 bits, so maxExp == 255 iff some lane has exp 255 —
    // equivalent to the reference's per-element check, folded into the max.
    if (maxExp == 255)
        throw std::invalid_argument("BFP weights must be finite");

    // mant with the implicit bit for normals (exp != 0), else the raw
    // subnormal/zero mantissa.
    const __m256i mant = _mm256_or_si256(
        _mm256_and_si256(bits, _mm256_set1_epi32(0x007fffff)),
        _mm256_andnot_si256(_mm256_cmpeq_epi32(exp, _mm256_setzero_si256()),
                            _mm256_set1_epi32(0x00800000)));

    // Two's complement when negative: v32 = (mant ^ s) - s, s = 0 / -1.
    const __m256i s = _mm256_srai_epi32(bits, 31);
    const __m256i v32 = _mm256_sub_epi32(_mm256_xor_si256(mant, s), s);

    // d = maxExp - exp (0..254, exact in signed-positive lanes).
    const __m256i d = _mm256_sub_epi32(_mm256_set1_epi32(maxExp), exp);

    // cnt = 17 + min(d, 14): 17+d for d <= 14 (exact for d <= 7, sign for
    // 8..14), 31 for d >= 15 (sign fill) — always within VPSRAV's 0..31.
    const __m256i cnt = _mm256_add_epi32(_mm256_min_epi32(d, _mm256_set1_epi32(14)),
                                         _mm256_set1_epi32(17));
    const __m256i shifted = _mm256_srav_epi32(v32, cnt);

    // d >= 32: reference clamps with the ORIGINAL sign bit (0xff/0x00).
    const __m256i dge32 = _mm256_cmpgt_epi32(d, _mm256_set1_epi32(31));
    const __m256i res = _mm256_blendv_epi8(shifted, s, dge32);

    // Pack the low byte of each lane, in order: all lane values are in
    // [-128, 127], so both saturating packs are lossless. (packus would be
    // WRONG here: it clamps negatives to 0 instead of keeping 0xff.)
    const __m128i i16v = _mm_packs_epi32(_mm256_castsi256_si128(res),
                                         _mm256_extracti128_si256(res, 1));
    const __m128i bytes = _mm_packs_epi16(i16v, i16v);

    // Exactly 9 bytes out: maxExp byte + 8 mantissa bytes.
    out[0] = (uint8_t)maxExp;
    _mm_storel_epi64(reinterpret_cast<__m128i *>(out + 1), bytes);
}

// One 8-float block -> 9 bytes, bit-exact with floatToBfp16(8, 8, ...).
// Reads exactly the 8 input floats (one 32-byte load).
__attribute__((target("avx2"))) inline void bfp_avx_encode_block_avx2(const float * in, uint8_t * out) {
    bfp_avx_encode_bits_avx2(_mm256_castps_si256(_mm256_loadu_ps(in)), out);
}
#endif // BFP_AVX_HOST

// Scalar reference copy (no per-block allocation). Branch-for-branch equal
// to floatToBfp16(8, 8, ...) for finite inputs; same throw for exp == 255.
inline void bfp_avx_encode_block_scalar(const float * in, uint8_t * out) {
    uint32_t bits[8];
    for (int i = 0; i < 8; ++i)
        std::memcpy(bits + i, in + i, sizeof(uint32_t));

    uint32_t maxExp = 0;
    for (int i = 0; i < 8; ++i) {
        const uint32_t e = (bits[i] >> 23) & 0xffu;
        if (maxExp < e) maxExp = e;
    }

    for (int i = 0; i < 8; ++i) {
        const uint32_t sign = bits[i] & 0x80000000u;
        const uint32_t exp  = (bits[i] >> 23) & 0xffu;
        uint32_t mant = bits[i] & 0x007fffffu;
        if (exp) mant |= 0x00800000u;              // implicit bit for normals
        if (exp >= 255)
            throw std::invalid_argument("BFP weights must be finite");
        if (sign) mant = ~mant + 1u;               // two's complement
        uint8_t valueInt8 = (uint8_t)(mant >> 17); // truncate to 7 bits + sign
        const uint32_t d = maxExp - exp;           // unsigned, 0..254
        if (d >= 32) {
            valueInt8 = sign ? 0xff : 0x00;        // reference clamp branch
        } else {
            valueInt8 = (uint8_t)((int8_t)valueInt8 >> d); // arithmetic shift
        }
        out[1 + i] = valueInt8;
    }
    out[0] = (uint8_t)maxExp;
}

// Dispatcher: runtime AVX2 gate, scalar fallback.
inline void bfp_avx_encode_block(const float * in, uint8_t * out) {
#ifdef BFP_AVX_HOST
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    if (has_avx2) { bfp_avx_encode_block_avx2(in, out); return; }
#endif
    bfp_avx_encode_block_scalar(in, out);
}

//===----------------------------------------------------------------------===//
// encode_core codec (NPU/tests/bfp_helper.py) — the encoder the AIE kernel
// ORACLES were validated against. Differences from floatToBfp16 above:
//   * mantissa is round-to-nearest-ties-to-even of x/scale (scale chosen
//     from the ORIGINAL block exponents), not truncation/floor — the floor
//     codec shipped a one-sided ~-0.5 LSB bias the oracles never saw;
//   * one-sided carry: a rounded +128 bumps the block exponent by one and
//     the block is re-rounded at 2x scale (-128 keeps its exponent);
//   * far-below-max values (d >= 8 octaves) round to 0 (both signs), not
//     to 0x00 / 0xff;
//   * inputs are f16-derived f32 (K/V streams), never nonzero subnormals,
//     for which rint(x/scale) == rint(v32 >> (17+d)) exactly; zeros -> 0.
// NaN/Inf still throws, like floatToBfp16. Output layout is byte-identical
// to the floor codec's (maxExp, then the 8 signed mantissa bytes).
//===----------------------------------------------------------------------===//

// Scalar encode_core for one 8-float block -> 9 bytes.
inline void bfp_encode_block_rne_scalar(const float * in, uint8_t * out) {
    uint32_t bits[8];
    uint32_t maxExp = 0;
    for (int i = 0; i < 8; ++i) {
        std::memcpy(bits + i, in + i, sizeof(uint32_t));
        const uint32_t e = (bits[i] >> 23) & 0xffu;
        if (e >= 255u)
            throw std::invalid_argument("BFP weights must be finite");
        if (maxExp < e) maxExp = e;
    }

    int32_t q[8];
    for (int i = 0; i < 8; ++i) {
        const uint32_t sign = bits[i] & 0x80000000u;
        const uint32_t exp  = (bits[i] >> 23) & 0xffu;
        uint32_t mant = bits[i] & 0x007fffffu;
        if (exp) mant |= 0x00800000u;
        if (sign) mant = ~mant + 1u;          // two's complement
        const int32_t v = (int32_t) mant;
        const int d = (int) (maxExp - exp);   // 0..254
        if (d > 7) {                          // |v / 2^(17+d)| < 0.5 LSB -> rint 0
            q[i] = 0;
            continue;
        }
        const int k = 17 + d;                 // 17..24
        const int32_t qf = v >> k;            // arithmetic shift == floor
        const int rbit = (v >> (k - 1)) & 1;
        const int sticky = (v & ((1 << (k - 1)) - 1)) != 0;
        q[i] = qf + ((rbit && (sticky || (qf & 1))) ? 1 : 0);
    }

    int32_t mx = q[0];
    for (int i = 1; i < 8; ++i) if (mx < q[i]) mx = q[i];
    if (mx > 127) {                          // one-sided +128 carry
        maxExp += 1;
        for (int i = 0; i < 8; ++i) {
            const uint32_t sign = bits[i] & 0x80000000u;
            const uint32_t exp  = (bits[i] >> 23) & 0xffu;
            uint32_t mant = bits[i] & 0x007fffffu;
            if (exp) mant |= 0x00800000u;
            if (sign) mant = ~mant + 1u;
            const int32_t v = (int32_t) mant;
            const int d = (int) (maxExp - 1u - exp);  // original exponent's d
            if (d > 7) { q[i] = 0; continue; }
            const int k = 18 + d;
            const int32_t qf = v >> k;
            const int rbit = (v >> (k - 1)) & 1;
            const int sticky = (v & ((1 << (k - 1)) - 1)) != 0;
            q[i] = qf + ((rbit && (sticky || (qf & 1))) ? 1 : 0);
        }
    }

    out[0] = (uint8_t) maxExp;
    for (int i = 0; i < 8; ++i) {
        if (q[i] > 127) q[i] = 127;
        if (q[i] < -128) q[i] = -128;
        out[1 + i] = (uint8_t) (int8_t) q[i];
    }
}

#ifdef BFP_AVX_HOST
// RNE helper (encode_core): floor(v32 >> k) + round-half-to-even correction,
// zeroed on lanes where small == 0 (d >= 8 -> |x/scale| < 0.5 LSB -> 0).
// Named helper, not a lambda: GCC does not propagate target("avx2") into
// lambdas and the AVX2 intrinsics are always_inline + target-restricted.
__attribute__((target("avx2"))) inline __m256i bfp_avx_rne_shift_avx2(
        __m256i v32, __m256i small, __m256i kvec) {
    const __m256i qf = _mm256_srav_epi32(v32, kvec);
    const __m256i rbit = _mm256_and_si256(
        _mm256_srlv_epi32(v32, _mm256_sub_epi32(kvec, _mm256_set1_epi32(1))),
        _mm256_set1_epi32(1));
    const __m256i sticky = _mm256_cmpgt_epi32(
        _mm256_and_si256(v32, _mm256_sub_epi32(
            _mm256_sllv_epi32(_mm256_set1_epi32(1),
                              _mm256_sub_epi32(kvec, _mm256_set1_epi32(1))),
            _mm256_set1_epi32(1))),
        _mm256_setzero_si256());
    const __m256i lsb = _mm256_cmpgt_epi32(
        _mm256_and_si256(qf, _mm256_set1_epi32(1)), _mm256_setzero_si256());
    const __m256i inc = _mm256_and_si256(
        _mm256_cmpeq_epi32(rbit, _mm256_set1_epi32(1)),
        _mm256_or_si256(sticky, lsb));
    return _mm256_and_si256(_mm256_add_epi32(qf, inc), small);
}

// AVX2 encode_core for one block from a pre-gathered 8-lane bit vector.
// Mirror of bfp_encode_block_rne_scalar; lane i == element i == out[1+i].
__attribute__((target("avx2"))) inline void bfp_avx_encode_bits_avx2_rne(__m256i bits, uint8_t * out) {
    const __m256i exp = _mm256_and_si256(_mm256_srli_epi32(bits, 23), _mm256_set1_epi32(0xff));
    __m128i mx = _mm_max_epi32(_mm256_castsi256_si128(exp), _mm256_extracti128_si256(exp, 1));
    mx = _mm_max_epi32(mx, _mm_srli_si128(mx, 8));
    mx = _mm_max_epi32(mx, _mm_srli_si128(mx, 4));
    const int maxExp0 = _mm_cvtsi128_si32(mx);
    if (maxExp0 == 255)
        throw std::invalid_argument("BFP weights must be finite");

    const __m256i mant = _mm256_or_si256(
        _mm256_and_si256(bits, _mm256_set1_epi32(0x007fffff)),
        _mm256_andnot_si256(_mm256_cmpeq_epi32(exp, _mm256_setzero_si256()),
                            _mm256_set1_epi32(0x00800000)));
    const __m256i s = _mm256_srai_epi32(bits, 31);
    const __m256i v32 = _mm256_sub_epi32(_mm256_xor_si256(mant, s), s);
    const __m256i d = _mm256_sub_epi32(_mm256_set1_epi32(maxExp0), exp);
    // d <= 7 lanes compute RNE(v32 >> (17+d)); d >= 8 lanes are exactly 0.
    const __m256i small = _mm256_cmpgt_epi32(_mm256_set1_epi32(8), d);
    const __m256i kbase = _mm256_min_epi32(_mm256_add_epi32(d, _mm256_set1_epi32(17)),
                                           _mm256_set1_epi32(31));
    __m256i q = bfp_avx_rne_shift_avx2(v32, small, kbase);

    __m128i h = _mm_max_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1));
    h = _mm_max_epi32(h, _mm_srli_si128(h, 8));
    h = _mm_max_epi32(h, _mm_srli_si128(h, 4));
    int maxExp = maxExp0;
    if (_mm_cvtsi128_si32(h) > 127) {        // one-sided +128 carry
        maxExp += 1;
        const __m256i k2 = _mm256_min_epi32(_mm256_add_epi32(kbase, _mm256_set1_epi32(1)),
                                            _mm256_set1_epi32(31));
        q = bfp_avx_rne_shift_avx2(v32, small, k2);
    }
    q = _mm256_min_epi32(q, _mm256_set1_epi32(127));
    q = _mm256_max_epi32(q, _mm256_set1_epi32(-128));

    const __m128i i16v = _mm_packs_epi32(_mm256_castsi256_si128(q),
                                         _mm256_extracti128_si256(q, 1));
    const __m128i bytes = _mm_packs_epi16(i16v, i16v);
    out[0] = (uint8_t) maxExp;
    _mm_storel_epi64(reinterpret_cast<__m128i *>(out + 1), bytes);
}
#endif // BFP_AVX_HOST
