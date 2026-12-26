#pragma once

#include "ggml-alloc.h"

#ifdef __cplusplus
extern "C" {
#endif

// Like ggml_gallocr_reserve_n, also report whether any backing buffer was reallocated.
bool ggml_gallocr_reserve_n_with_realloc(
    ggml_gallocr_t galloc,
    struct ggml_cgraph * graph,
    const int * node_buffer_ids,
    const int * leaf_buffer_ids,
    bool * reallocated);

#ifdef __cplusplus
}
#endif
