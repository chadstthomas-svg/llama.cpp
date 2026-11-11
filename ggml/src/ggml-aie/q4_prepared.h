#pragma once

#include "ggml.h"

#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace aie_q4 {

constexpr size_t tile_bytes = 5120;

inline size_t stream_size(size_t k, size_t n) {
    if (!k || !n || k % 256 || n % 128 || n > std::numeric_limits<size_t>::max() / k) {
        throw std::invalid_argument("prepared Q4 requires positive K%256=0 and N%128=0");
    }
    const size_t tiles = (k / 64) * (n / 128);
    if (tiles > std::numeric_limits<size_t>::max() / tile_bytes) {
        throw std::overflow_error("prepared Q4 stream size overflow");
    }
    return tiles * tile_bytes;
}

inline uint16_t bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

inline uint16_t read_u16(const uint8_t * p) {
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}

inline void write_u16(uint8_t * p, uint16_t value) {
    p[0] = uint8_t(value);
    p[1] = uint8_t(value >> 8);
}

inline void scale_min(const uint8_t * s, int pair, int & scale, int & minimum) {
    if (pair < 4) {
        scale = s[pair] & 63;
        minimum = s[pair + 4] & 63;
    } else {
        scale = (s[pair + 4] & 15) | ((s[pair - 4] >> 6) << 4);
        minimum = (s[pair + 4] >> 4) | ((s[pair] >> 6) << 4);
    }
}

inline std::vector<uint8_t> prepare(const void * data, size_t input_bytes, size_t k, size_t n) {
    const size_t bytes = stream_size(k, n);
    const size_t blocks_per_row = k / 256;
    const size_t expected = (k * n / 256) * 144;
    if (!data || input_bytes != expected) {
        throw std::invalid_argument("Q4_K source size mismatch");
    }
    const auto * raw = static_cast<const uint8_t *>(data);
    std::vector<uint8_t> output(bytes);
    for (size_t c = 0; c < n / 128; ++c) {
        for (size_t t = 0; t < k / 64; ++t) {
            uint8_t * tile = output.data() + (c * (k / 64) + t) * tile_bytes;
            const int first_pair = int((t % 4) * 2);
            for (size_t row = 0; row < 128; ++row) {
                const uint8_t * block = raw + ((c * 128 + row) * blocks_per_row + t / 4) * 144;
                const uint16_t d_bits = read_u16(block), min_bits = read_u16(block + 2);
                if ((d_bits & 0x7c00) == 0x7c00 || (min_bits & 0x7c00) == 0x7c00) {
                    throw std::invalid_argument("Q4_K coefficients must be finite");
                }
                const float d = ggml_fp16_to_fp32(d_bits), dmin = ggml_fp16_to_fp32(min_bits);
                for (int p = 0; p < 2; ++p) {
                    int scale, minimum;
                    scale_min(block + 4, first_pair + p, scale, minimum);
                    write_u16(tile + p * 256 + row * 2, bf16(d * float(scale)));
                    write_u16(tile + (p + 2) * 256 + row * 2, bf16(dmin * float(minimum)));
                }
                for (int i = 0; i < 8; ++i) {
                    const int pair = first_pair + i / 4;
                    const int shift = (pair % 2) * 4;
                    const uint8_t * qs = block + 16 + (pair / 2) * 32 + (i % 4) * 8;
                    uint8_t * panel = tile + 1024 + (row / 8) * 256 + i * 32 + (row % 8) * 4;
                    for (int b = 0; b < 4; ++b) {
                        panel[b] = ((qs[2 * b] >> shift) & 15) | (((qs[2 * b + 1] >> shift) & 15) << 4);
                    }
                }
            }
        }
    }
    return output;
}

} // namespace aie_q4
