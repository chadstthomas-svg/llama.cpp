# llama-mimo — llama.cpp fork tool: FastFlowLM NPU engine behind an OpenAI-compatible server
#
# Integrates AMD's MIT-licensed FastFlowLM engine (header-only model classes +
# runner/common sources) in-process, driving the XDNA2 NPU. ggml/llama are
# untouched; this is the NPU serving build for MiMo-V2.6-Distill-Qwen-9B
# (qwen3.5 arch) on Ryzen AI 300 systems.
#
# Compiled out (text server, keeps ffmpeg-less deps small): whisper ASR,
# qwen3.5-omni (audio/image model), embedding models.

set(FLM_SRC ${CMAKE_CURRENT_SOURCE_DIR}/flm/src)
set(FLM_TP ${CMAKE_CURRENT_SOURCE_DIR}/flm/third_party)

file(GLOB FLM_SERVER_SOURCES
    ${FLM_SRC}/runner/*.cpp
    ${FLM_SRC}/common/*.cpp
    ${FLM_SRC}/common/*/*.cpp
    ${FLM_SRC}/pull/*.cpp
    ${FLM_SRC}/src/*.cpp
)
list(FILTER FLM_SERVER_SOURCES EXCLUDE REGEX ".*/server/.*")
list(FILTER FLM_SERVER_SOURCES EXCLUDE REGEX ".*/src/main\\.cpp")
list(FILTER FLM_SERVER_SOURCES EXCLUDE REGEX ".*modeling_qwen3_5_omni.*")
list(FILTER FLM_SERVER_SOURCES EXCLUDE REGEX ".*modeling_qwen3_8mtp.*")
list(FILTER FLM_SERVER_SOURCES EXCLUDE REGEX ".*modeling_gemma_embedding.*")
list(FILTER FLM_SERVER_SOURCES EXCLUDE REGEX ".*auto_embedding_model.*")

# AVX512 preprocessors need FLM's per-file flags (target CPU has AVX-512)
set(AVX512_SRC
    ${FLM_SRC}/common/image_process_utils/imageprocAVX512.cpp
    ${FLM_SRC}/common/audio_process_utils/audioprocAVX512.cpp
    ${FLM_SRC}/common/whisper/modeling_whisper_audio.cpp)
set_source_files_properties(${AVX512_SRC} PROPERTIES
    COMPILE_OPTIONS "-mavx512f;-mavx512dq;-mavx512vl;-mavx512bw;-mfma")

add_executable(llama-mimo flm-server.cpp ${FLM_SERVER_SOURCES})

# llama.cpp's vendored cpp-httplib (compiled static lib)

target_include_directories(llama-mimo PRIVATE
    ${FLM_SRC}
    ${FLM_SRC}/include
    ${FLM_SRC}/runner
    ${FLM_SRC}/common
    ${FLM_SRC}/pull
    ${FLM_TP}/tokenizers-cpp/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../../vendor/cpp-httplib
)

# Definitions FLM's sources expect (mirrors FastFlowLM/src/CMakeLists.txt)
target_compile_definitions(llama-mimo PRIVATE
    DISABLE_ABI_CHECK=1
    CMAKE_INSTALL_PREFIX="/usr"
    CMAKE_XCLBIN_PREFIX="/usr/share/flm"
    __FLM_VERSION__="1.0.6"
    __NPU_VERSION__="1.0.6"
)
target_compile_features(llama-mimo PRIVATE cxx_std_20)

# FLM's vendored tokenizers-cpp (Tokenizer class backend)
add_subdirectory(${FLM_TP}/tokenizers-cpp ${CMAKE_BINARY_DIR}/tokenizers-cpp)

find_package(PkgConfig REQUIRED)
pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET libavcodec libavformat libavutil libswresample libswscale)
find_package(CURL REQUIRED)
# FLM's model engine classes (gemma/qwen3.5 NPU pipelines, Q4NX, SafeTensors)
# ship as prebuilt shared libraries (the MIT/binary-kernel split).
file(GLOB FLM_ENGINE_LIBS
     /usr/lib/libdequant.so /usr/lib/libgemm.so /usr/lib/liblm_head.so
     /usr/lib/libmha.so /usr/lib/libq4_npu_eXpress.so
     /usr/lib/lib*_npu.so /usr/lib/libgemma4e_flash.so /usr/lib/libqwen3vl_flash.so)
target_link_libraries(llama-mimo PRIVATE
    tokenizers_cpp cpp-httplib
    CURL::libcurl fftw3f PkgConfig::FFMPEG
    xrt_core xrt_coreutil pthread
    ${FLM_ENGINE_LIBS})

install(TARGETS llama-mimo RUNTIME)
