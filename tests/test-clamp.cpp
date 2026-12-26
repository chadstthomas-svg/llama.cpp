#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cstdio>

static void test_supported(ggml_backend_t backend, ggml_type type, bool inplace) {
    ggml_context_ptr ctx(ggml_init({ 1 << 20, nullptr, false }));
    GGML_ASSERT(ctx != nullptr);

    constexpr float min = -0.5f;
    constexpr float max =  0.5f;
    constexpr float input[] = { -2.0f, -0.5f, -0.25f, 0.0f, 0.25f, 0.5f, 2.0f };
    constexpr int cols = sizeof(input) / sizeof(input[0]);
    constexpr int rows = 2;

    ggml_tensor * src = ggml_new_tensor_2d(ctx.get(), type, cols, rows);
    for (int i = 0; i < rows * cols; ++i) {
        ggml_set_f32_1d(src, i, input[i % cols]);
    }

    ggml_tensor * dst = inplace ? ggml_clamp_inplace(ctx.get(), src, min, max)
                                : ggml_clamp(ctx.get(), src, min, max);
    GGML_ASSERT(ggml_backend_supports_op(backend, dst));

    ggml_cgraph * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, dst);
    GGML_ASSERT(ggml_graph_compute_with_ctx(ctx.get(), graph, 2) == GGML_STATUS_SUCCESS);

    for (int i = 0; i < rows * cols; ++i) {
        const float expected = std::clamp(input[i % cols], min, max);
        GGML_ASSERT(ggml_get_f32_1d(dst, i) == expected);
        GGML_ASSERT(ggml_get_f32_1d(src, i) == (inplace ? expected : input[i % cols]));
    }
}

int main() {
    ggml_backend_ptr backend(ggml_backend_cpu_init());
    GGML_ASSERT(backend != nullptr);

    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        test_supported(backend.get(), type, false);
        test_supported(backend.get(), type, true);
    }

    int failures = 0;
    for (ggml_type type : {
            GGML_TYPE_PLANAR3_0, GGML_TYPE_ISO3_0, GGML_TYPE_PLANAR4_0, GGML_TYPE_ISO4_0,
            GGML_TYPE_TBQ3_0, GGML_TYPE_Q4_0, GGML_TYPE_I32, GGML_TYPE_F64 }) {
        ggml_context_ptr ctx(ggml_init({ 1 << 20, nullptr, false }));
        GGML_ASSERT(ctx != nullptr);
        ggml_tensor * src = ggml_new_tensor_1d(ctx.get(), type, ggml_blck_size(type));
        for (ggml_tensor * dst : { ggml_clamp(ctx.get(), src, -0.5f, 0.5f),
                                   ggml_clamp_inplace(ctx.get(), src, -0.5f, 0.5f) }) {
            if (ggml_backend_supports_op(backend.get(), dst)) {
                std::fprintf(stderr, "CPU unexpectedly advertises clamp for %s\n", ggml_type_name(type));
                ++failures;
            }
        }
    }
    return failures != 0;
}
