#pragma once

// TBQ4 shares its rotation tables with the CPU codec so the cache writer and
// attention decoder use the same signs and codebook.
#include "ggml-turboq-tables.h"

static inline void metal_tbq4_fwht(thread float * values) {
    for (int h = 1; h < 128; h *= 2) {
        for (int i = 0; i < 128; i += 2*h) {
            for (int j = i; j < i+h; ++j) {
                const float a = values[j];
                const float b = values[j+h];
                values[j]   = a + b;
                values[j+h] = a - b;
            }
        }
    }

    constexpr float inv_sqrt_128 = 0.08838834764831845f;
    for (int i = 0; i < 128; ++i) {
        values[i] *= inv_sqrt_128;
    }
}
