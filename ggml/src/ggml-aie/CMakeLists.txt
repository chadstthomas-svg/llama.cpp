# AMD XDNA2 backend. Runtime kernels are exported from the mlir-aie toolchain.

set(GGML_AIE_XRT_ROOT "" CACHE PATH "XRT install root (provides xrt headers/libs)")

find_package(PkgConfig QUIET)
pkg_check_modules(XRT QUIET xrt)

ggml_add_backend_library(ggml-aie ggml-aie.cpp)
target_include_directories(ggml-aie PRIVATE ${GGML_AIE_XRT_ROOT}/include /usr/include/xrt)
target_link_libraries(ggml-aie PRIVATE xrt_core xrt_coreutil)
target_compile_features(ggml-aie PRIVATE cxx_std_17)

# OpenMP for the FA host-softmax row fan-out (GGML_AIE_FA_SMPAR) — same
# wiring ggml-cpu uses; guarded so a no-OpenMP build still compiles (the
# pragma is then a no-op via #ifdef _OPENMP).
if (GGML_OPENMP_ENABLED)
    target_link_libraries(ggml-aie PRIVATE ${GGML_OPENMP_TARGET_CXX})
endif()

find_path(XXHASH_INCLUDE_DIR xxhash.h)
find_library(XXHASH_LIBRARY NAMES xxhash)
if(XXHASH_INCLUDE_DIR AND XXHASH_LIBRARY)
    target_include_directories(ggml-aie PRIVATE ${XXHASH_INCLUDE_DIR})
    target_link_libraries(ggml-aie PRIVATE ${XXHASH_LIBRARY})
    target_compile_definitions(ggml-aie PRIVATE GGML_AIE_HAVE_XXHASH=1)
endif()
