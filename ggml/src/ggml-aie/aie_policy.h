#pragma once

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace aie_policy {

inline size_t budget_gib(const char * text) {
    if (!text || !*text) {
        throw std::invalid_argument("GGML_AIE_BUDGET_GB requires a nonnegative GiB value");
    }
    char * end = nullptr;
    errno = 0;
    const long double value = std::strtold(text, &end);
    const long double bytes = value * 1073741824.0L;
    if (errno || end == text || *end || !std::isfinite(value) || value < 0 ||
        bytes > static_cast<long double>(std::numeric_limits<size_t>::max())) {
        throw std::invalid_argument("invalid GGML_AIE_BUDGET_GB value (unit: GiB)");
    }
    return static_cast<size_t>(bytes);
}

inline size_t minimum_elements(const char * text) {
    if (!text || !*text) throw std::invalid_argument("invalid GGML_AIE_MIN_ELEMS value");
    size_t value = 0;
    for (const char * p = text; *p; ++p) {
        if (*p < '0' || *p > '9' || value > (std::numeric_limits<size_t>::max() - size_t(*p - '0')) / 10) {
            throw std::invalid_argument("invalid GGML_AIE_MIN_ELEMS value");
        }
        value = value * 10 + size_t(*p - '0');
    }
    return value;
}

inline bool q4_geometry(int64_t m, int64_t k, int64_t n, bool fp32_c) {
    const int64_t row_group = fp32_c ? 256 : 512;
    if (m <= 0 || k <= 0 || n <= 0 || m % row_group || k % 512 || n % 1024) {
        return false;
    }
    // Divisibility by four is sufficient without multiplying large dimensions.
    return ((m / row_group) % 4) * ((n / 1024) % 4) % 4 == 0;
}

} // namespace aie_policy
