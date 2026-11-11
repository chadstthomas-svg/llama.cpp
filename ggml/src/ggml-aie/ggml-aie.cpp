// ggml-aie — AMD XDNA2 (Ryzen AI NPU) backend for llama.cpp
//
// Computes GGML_OP_MUL_MAT for prefill-sized batches (ne1 >= 32) on the
// XDNA2 NPU using ATB (asymmetric tile buffering) GEMM kernels compiled by
// the open mlir-aie/llvm-aie toolchain (measured 20 TFLOPS on this NPU —
// see README-MIMO.md). Kernel corpus comes from mlir-aie's config1 design
// in compile-only mode: <dir>/M<M>_K<K>_N<N>/mm.{xclbin,insts}.
//
// Ownership model: BLAS-style — no dedicated device memory; weights stay in
// CPU host buffers, the backend claims ops via supports_op/offload_op and
// uploads operands per call. Orientation: computes the transposed product
// C_d(N_tok, M_out) = A_d(N_tok, K) @ B_d(K, M_out) where
//   A_d = activations (ggml src1, transposed to (N,K), cast f32->bf16)
//   B_d = weights    (ggml src0, transposed to (K,M), ATB layout, bfp16ebs8)
//   C_d = result     (bf16, transposed back into ggml dst (M, N))
// B_d is cached as BFP (1.125 bytes/value) or prepared Q4 (0.625 bytes/value).
// GGML_AIE_Q4=1 enables the experimental prepared-Q4 route and precision ABI.
//
// Inert unless GGML_AIE=1 and a kernel corpus is found
// ($GGML_AIE_KERNELS or ~/.cache/aie_kernels).
//
// Vendored Apache-2.0 (LLVM-exception) code from Xilinx/mlir-aie v1.4.3:
//   gemm_atb_layout.h  — host-side ATB operand layouts
//   bfp_pack.h         — floatToBfp16 packer

#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-aie.h"
#include "ggml-cpu.h"

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_kernel.h"


#include "gemm_atb_layout.h"
#include "bfp_pack.h"
#include "bfp_avx.h"
#include "q4_prepared.h"
#include "aie_policy.h"
#include "bf16_host.h"
#include "gdn_chunked.h"   // U28 chunked GDN glue (portable, callback-driven)

#include <atomic>
#include <array>
#include <cstring>
#include <functional>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <algorithm>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unistd.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <stdint.h>
#include <drm/drm.h>

#define DRM_AMDXDNA_SET_POWER_MODE_ 0   /* enum amdxdna_drm_set_param [0] */
#define DRM_AMDXDNA_SET_STATE_      8   /* enum amdxdna_drm_ioctl_id [8]  */
#define AMDXDNA_POWER_MODE_HIGH     3
struct amdxdna_drm_set_power_mode_ { __u8 power_mode; __u8 pad[7]; };
struct amdxdna_drm_set_state_ {
    __u32 param; __u32 buffer_size; __u64 buffer;
};
#define DRM_IOCTL_AMDXDNA_SET_STATE_     DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDXDNA_SET_STATE_, struct amdxdna_drm_set_state_)

// Pin the XDNA2 DPM level for this client: without it the NPU power governor
// downclocks between host-side compute phases (CPU attention between matmuls)
// and every NPU op pays a ~135 ms resume/ramp penalty (measured: 135 ms first
// command after ~10 s device idle; 1.6 ms back-to-back). Mirrors FLM's
// --pmode performance (DRM_AMDXDNA_SET_STATE / SET_POWER_MODE = HIGH).
static void aie_pin_power_mode_high() {
    const char * dev_path = "/dev/accel/accel0";
    int fd = open(dev_path, O_RDWR);
    if (fd < 0) return;
    struct amdxdna_drm_set_power_mode_ pm = { AMDXDNA_POWER_MODE_HIGH, {0} };
    struct amdxdna_drm_set_state_ arg = {
        DRM_AMDXDNA_SET_POWER_MODE_, sizeof(pm), (__u64)(uintptr_t)&pm };
    if (ioctl(fd, DRM_IOCTL_AMDXDNA_SET_STATE_, &arg) != 0) {
        // silent: power pinning is best-effort (needs DRM auth/root on some stacks)
    }
    // NOTE: fd intentionally left open for the process lifetime — the DPM pin
    // is client-scoped and resets when the client closes.
    // leak-on-purpose: one fd per process.
}


#if defined(GGML_AIE_HAVE_XXHASH)
#include <xxhash.h>
#endif

// ---------------------------------------------------------------------------
// context

namespace {

enum class weight_format { bfp, q4_bf16, q4_fp32, q4_fp32_pair };

static bool is_fp32_c_format(weight_format format) {
    return format == weight_format::q4_fp32 || format == weight_format::q4_fp32_pair;
}

const char * format_name(weight_format format) {
    switch (format) {
        case weight_format::bfp: return "bfp-v2";
        case weight_format::q4_bf16: return "prepared-q4-bf16-v1";
        case weight_format::q4_fp32: return "prepared-q4-fp32-v1";
        case weight_format::q4_fp32_pair: return "prepared-q4-fp32-pair-v1";
    }
    return "invalid";
}

struct kernel_entry {
    int M = 0, K = 0, N = 0;              // compiled bucket dims
    xrt::kernel kernel;
    xrt::bo bo_instr;
    size_t instr_count = 0;
    xrt::bo bo_a[4], bo_c[4];             // multi-slot A bf16 (N,K) / C (N,M); depth = ctx.pipeline_depth (env GGML_AIE_DEPTH, max 4); B is a resident per-tensor weight BO
    void * map_a[4] = {}, * map_c[4] = {};
    int pending = 0;                      // in-flight runs on this entry — LRU must not evict
    int last_slot = 0;                    // rotating slot index (mod pipeline_depth)
    weight_format format = weight_format::bfp;
    uint64_t last_use = 0;
};

struct aie_context {
    struct artifact_signature {
        std::array<std::filesystem::file_time_type, 3> modified;
        std::array<uintmax_t, 3> sizes;
        bool operator==(const artifact_signature & other) const { return modified == other.modified && sizes == other.sizes; }
    };
    xrt::device device;
    bool ok = false;
    std::string kernels_dir;
    std::string q4_kernels_dir;
    bool q4_enabled = false;

    std::mutex execution_mtx;
    std::mutex mtx;
    std::unordered_map<std::string, kernel_entry> kernels;
    std::unordered_map<std::string, artifact_signature> validated_artifacts;
    uint64_t kernel_epoch = 0;
    std::atomic<uint64_t> owner_epoch{0};
    size_t weight_cache_bytes = 0;                          // resident bfp total
    size_t weight_budget = 0;                               // cap (env at init)
    size_t min_elems = 0;                                   // subset-routing threshold
    bool debug = false;                                     // env GGML_AIE_DEBUG
    bool probe = false;                                     // env GGML_AIE_FA_PROBE (light [aie-probe] wall probes, no debug noise)
    bool profile = false;                                   // env GGML_AIE_PROFILE
    bool route_trace = false;                               // env GGML_AIE_ROUTE_TRACE; successful unique weights only
    std::unordered_set<std::string> routed_weights;
    bool fast_key_index = false;                            // env GGML_AIE_FAST_KEY_INDEX
    bool stream_host_io = false;                         // experimental host copies
    bool direct_a = false;                              // direct BF16 streaming stores into the WC BO (default on)
    bool async = true;                                  // double-buffered async execution (GGML_AIE_ASYNC=0 → legacy)
    bool bf16_deep = false;                             // route K>4096 ops to bf16-C buckets (GGML_AIE_BF16_DEEP=1)
    int  pipeline_depth = 2;                            // A/C slot count per kernel (env GGML_AIE_DEPTH, 1..4)
    bool pair_loop = false;                             // env GGML_AIE_FP32_PAIR_LOOP, hoisted from select_format
    bool c1_admission = false;                          // env GGML_AIE_C1_ADMISSION, hoisted from eligibility
    std::string capture_dir;                                // diagnostic real activation capture
    std::unordered_map<std::string, bool> captured_shapes;
    // resident per-tensor B buffer objects: the packed weights are written to
    // their BO ONCE (the B mapping is write-combining — per-call memcpy of
    // ~19 MB costs ~170 ms; resident BOs make it a one-time cost)
    struct weight_entry {
        xrt::bo bo;
        size_t bytes = 0;
        uint64_t last_use = 0;             // LRU clock stamp
        int in_flight = 0;                 // leases held (async may overlap two runs on one weight) — never evict while > 0
        uint64_t owner = 0;
    };
    std::unordered_map<std::string, weight_entry> weight_bos;
    std::unordered_map<std::string, std::string> corpus_keys;
    std::string corpus_dir;                                // env GGML_AIE_CORPUS
    bool attn_enabled = false;                             // env GGML_AIE_ATTENTION=1
    bool gdn_enabled = false;                               // env GGML_AIE_GDN=1
    std::string attn_kernels_dir;                          // env GGML_AIE_ATTN_KERNELS
    bool corpus_read = false;                              // env GGML_AIE_CORPUS_READ
    // OPT2: NVMe-backed packed corpus + LRU. Packed bfp bytes are written
    // once to <corpus_dir>/<fnv-of-weights>.bfp; BOs become reloadable, so
    // an LRU can evict cold tensors under memory pressure and re-create them
    // from the corpus (fast sequential read) instead of re-repacking.
    uint64_t bo_epoch = 0;                                 // LRU clock

    static std::string key(int M, int K, int N, weight_format format) {
        return std::string(format_name(format)) + "/M" + std::to_string(M) + "_K" + std::to_string(K) + "_N" + std::to_string(N);
    }
};

aie_context & aie_ctx() {
    static aie_context ctx;
    return ctx;
}

struct attn_state;
static bool aie_attn_init();
static bool aie_gdn_init();

bool aie_enabled() {
    static const bool enabled = [] {
        if (std::getenv("GGML_AIE_TRACE_SCHED"))
            fprintf(stderr, "[aie-sched] aie_enabled: entry (disable=%d aie=%d)\n",
                    std::getenv("GGML_AIE_DISABLE") != nullptr, std::getenv("GGML_AIE") != nullptr);
        if (std::getenv("GGML_AIE_DISABLE")) return false;
        if (!std::getenv("GGML_AIE")) {
            return false;   // inert by default
        }
        auto & ctx = aie_ctx();
        try {
            ctx.device = xrt::device(0);
            const char * dir = std::getenv("GGML_AIE_KERNELS");
            ctx.kernels_dir = dir ? dir
                : std::string(std::getenv("HOME") ? std::getenv("HOME") : ".") + "/.cache/aie_kernels";
            const char * qdir = std::getenv("GGML_AIE_Q4_KERNELS");
            ctx.q4_kernels_dir = qdir ? qdir : ctx.kernels_dir + "_q4_v1";
            ctx.attn_enabled = std::getenv("GGML_AIE_ATTENTION") != nullptr
                && std::string(std::getenv("GGML_AIE_ATTENTION")) == "1";
            const char * adir = std::getenv("GGML_AIE_ATTN_KERNELS");
            ctx.attn_kernels_dir = adir ? adir : ctx.q4_kernels_dir + "/attn";
            fprintf(stderr, "[aie-attn] env: attn_enabled=%d dir=%s\n", (int)ctx.attn_enabled, ctx.attn_kernels_dir.c_str());
            ctx.gdn_enabled = std::getenv("GGML_AIE_GDN") != nullptr
                && std::string(std::getenv("GGML_AIE_GDN")) == "1";
            if (ctx.gdn_enabled && !aie_gdn_init()) {
                ctx.gdn_enabled = false;
            }
            if (ctx.attn_enabled && !aie_attn_init()) {
                // missing/broken attention artifacts: stay inert for FA, the
                // MUL_MAT path is unaffected
                ctx.attn_enabled = false;
            }
            ctx.q4_enabled = std::getenv("GGML_AIE_Q4") && std::string(std::getenv("GGML_AIE_Q4")) == "1";
            const char * bgb = std::getenv("GGML_AIE_BUDGET_GB");
            ctx.weight_budget = bgb ? aie_policy::budget_gib(bgb) : size_t(5) << 30;
            const char * me = std::getenv("GGML_AIE_MIN_ELEMS");
            ctx.min_elems = me ? aie_policy::minimum_elements(me) : size_t(32) << 20;  // 32M default
            const char * cd = std::getenv("GGML_AIE_CORPUS");
            ctx.corpus_dir = cd ? cd : "/home/mdot/.cache/aie-packed";
            ctx.corpus_read = std::getenv("GGML_AIE_CORPUS_READ") != nullptr;
            ctx.debug = std::getenv("GGML_AIE_DEBUG") != nullptr;
            ctx.probe = std::getenv("GGML_AIE_FA_PROBE") != nullptr;
            ctx.profile = std::getenv("GGML_AIE_PROFILE") != nullptr;
            ctx.route_trace = std::getenv("GGML_AIE_ROUTE_TRACE") && std::string(std::getenv("GGML_AIE_ROUTE_TRACE")) == "1";
            ctx.fast_key_index = std::getenv("GGML_AIE_FAST_KEY_INDEX") && std::string(std::getenv("GGML_AIE_FAST_KEY_INDEX")) == "1";
            ctx.stream_host_io = std::getenv("GGML_AIE_STREAM_HOST_IO") && std::string(std::getenv("GGML_AIE_STREAM_HOST_IO")) == "1";
            // direct-A defaults ON: AVX2 non-temporal stores into the WC-mapped
            // activation BO (validated by the boundary suite + device serving +
            // quality KL). GGML_AIE_DIRECT_A=0 restores staged convert+memcpy.
            const char * da = std::getenv("GGML_AIE_DIRECT_A");
            ctx.direct_a = !da || std::string(da) != "0";
            // async double-buffered execution; GGML_AIE_ASYNC=0 restores the
            // legacy convert→sync→run→wait→csync-per-op path.
            const char * asy = std::getenv("GGML_AIE_ASYNC");
            ctx.async = !asy || std::string(asy) != "0";
            const char * b16d = std::getenv("GGML_AIE_BF16_DEEP");
            ctx.bf16_deep = b16d && std::string(b16d) == "1";
            ctx.pair_loop = std::getenv("GGML_AIE_FP32_PAIR_LOOP") != nullptr;
            ctx.c1_admission = std::getenv("GGML_AIE_C1_ADMISSION") != nullptr;
            if (const char * dep = std::getenv("GGML_AIE_DEPTH")) {
                const int d = std::atoi(dep);
                if (d >= 1 && d <= 4) ctx.pipeline_depth = d;
            }
            if (const char * capture = std::getenv("GGML_AIE_CAPTURE")) ctx.capture_dir = capture;
            ctx.ok = true;
            aie_pin_power_mode_high();
        } catch (const std::exception & e) {
            GGML_LOG_ERROR("ggml-aie: init failed: %s\n", e.what());
            return false;
        }
        return true;
    }();
    return enabled;
}

std::string kernel_dir(int M, int K, int N, weight_format format) {
    auto & ctx = aie_ctx();
    const std::string shape = "M" + std::to_string(M) + "_K" + std::to_string(K) + "_N" + std::to_string(N);
    return format == weight_format::bfp ? ctx.kernels_dir + "/" + shape :
        ctx.q4_kernels_dir + "/" + format_name(format) + "/" + shape;
}

uint64_t file_hash(const std::string & path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot read kernel artifact");
    uint64_t hash = 0xcbf29ce484222325ULL;
    char buffer[16384];
    while (input) {
        input.read(buffer, sizeof(buffer));
        for (std::streamsize i = 0; i < input.gcount(); ++i) {
            hash = (hash ^ uint8_t(buffer[i])) * 0x100000001b3ULL;
        }
    }
    if (!input.eof()) throw std::runtime_error("kernel artifact read failed");
    return hash;
}

bool q4_manifest_matches(const std::string & dir, int M, int K, int N, weight_format format, bool check_hashes) {
    if (format == weight_format::bfp) return true;
    std::ifstream manifest(dir + "/mm.manifest");
    std::string magic, stored_format, variant;
    int m = 0, k = 0, n = 0, repeats = 0;
    uint64_t binary_hash = 0, instr_hash = 0;
    if (!(manifest >> magic >> stored_format >> m >> k >> n >> repeats >> variant >> std::hex >> binary_hash >> instr_hash)) return false;
    manifest >> std::ws;
    if (!manifest.eof()) return false;
    const char * expected_variant = is_fp32_c_format(format) ? "staged-zip-bias-fp32" : "staged-zip-bias";
    // C3 onboarding (2026-10-06, owner-approved): the accepted unroll2 schedule
    // ships under its own variant token for non-fp32 formats. A container must
    // still carry exactly its own recorded identity — mixed or unknown tokens
    // are refused below.
    const bool variant_ok = variant == expected_variant ||
        (!is_fp32_c_format(format) && variant == std::string_view("staged-zip-bias-unroll2"));
    if (magic != "OPT3_KERNEL_V1" || stored_format != format_name(format) ||
        m != M || k != K || n != N || repeats != 1 || !variant_ok) return false;
    return !check_hashes || (file_hash(dir + "/mm.xclbin") == binary_hash && file_hash(dir + "/mm.insts") == instr_hash);
}

bool kernel_files_exist(int M, int K, int N, weight_format format) {
    const std::string dir = kernel_dir(M, K, N, format);
    std::error_code error;
    for (const char * file : {"mm.xclbin", "mm.insts"}) {
        if (!std::filesystem::is_regular_file(dir + "/" + file, error) || error) return false;
    }
    if (format == weight_format::bfp) return true;
    try {
        aie_context::artifact_signature signature;
        int index = 0;
        for (const char * name : {"mm.xclbin", "mm.insts", "mm.manifest"}) {
            signature.modified[index] = std::filesystem::last_write_time(dir + "/" + name);
            signature.sizes[index++] = std::filesystem::file_size(dir + "/" + name);
        }
        auto & ctx = aie_ctx();
        std::lock_guard<std::mutex> lock(ctx.mtx);
        auto found = ctx.validated_artifacts.find(dir);
        if (found != ctx.validated_artifacts.end() && found->second == signature) return true;
        if (!q4_manifest_matches(dir, M, K, N, format, true)) return false;
        ctx.validated_artifacts[dir] = signature;
        return true;
    }
    catch (const std::exception &) { return false; }
}

// Padded-feature containers (lm_head class): some output-feature counts are
// ≡ 512 (mod 1024) — e.g. 27B vocab 248320 — and NO exact split into valid
// buckets exists (any sum of multiples of 1024 ≡ 0 mod 1024). Instead, a
// padded kernel N' = round-up(1024) covers them: the extra weight columns
// are zero-filled at pack time (get_weight_bo), so the extra outputs are
// exact zeros and are discarded by the strided dst copy in finish_run.
static int padded_features(int features) {
    return (features + 1023) / 1024 * 1024;
}
static bool kernel_files_exist_maybe_padded(int tokens, int K, int features, weight_format format) {
    if (kernel_files_exist(tokens, K, features, format)) return true;
    const int pad = padded_features(features);
    return pad != features && kernel_files_exist(tokens, K, pad, format);
}
// Kernel-side feature count for this tensor: exact if a container exists,
// else the padded count, else -1. Must agree between eligibility, select_format
// and the launch path (they all consult it through the helpers above/below).
static int kernel_features_for(int tokens, int K, int features, weight_format format) {
    if (kernel_files_exist(tokens, K, features, format)) return features;
    const int pad = padded_features(features);
    if (pad != features && kernel_files_exist(tokens, K, pad, format)) return pad;
    return -1;
}

weight_format select_format(const ggml_tensor * w, int tokens) {
    auto & ctx = aie_ctx();
    // BF16_DEEP: bf16-C for K≤6144 reductions (golden 0.025-0.030 PASS);
    // K≥17408 reductions stay fp32-C (bf16 golden 0.0519 > 0.05 bound —
    // measured, U25c). fp32-C remains the default without the env.
    const bool fp32 = w->ne[0] > (ctx.bf16_deep ? 6144 : 4096);
    const bool pair_loop = ctx.pair_loop;
    const auto fmt_as = [pair_loop](bool as_fp32) {
        return as_fp32 ? (pair_loop ? weight_format::q4_fp32_pair : weight_format::q4_fp32)
                       : weight_format::q4_bf16;
    };
    const bool q4_ok = ctx.q4_enabled && w->type == GGML_TYPE_Q4_K;
    if (q4_ok) {
        // exact feature count first, then the padded container (lm_head-class
        // N ≡ 512 mod 1024 — see padded_features above); within each level the
        // preferred format first, then the fp32-C fallback (same one-direction
        // rule as before: bf16 at deep-K reductions must not resurrect).
        const int feat = int(w->ne[1]);
        const int feat_pad = padded_features(feat);
        for (int level = 0; level < 2; ++level) {
            const int f = level == 0 ? feat : feat_pad;
            if (level == 1 && f == feat) break;
            if (aie_policy::q4_geometry(tokens, w->ne[0], f, fp32) &&
                kernel_files_exist(tokens, int(w->ne[0]), f, fmt_as(fp32))) return fmt_as(fp32);
            if (!fp32 && aie_policy::q4_geometry(tokens, w->ne[0], f, true) &&
                kernel_files_exist(tokens, int(w->ne[0]), f, fmt_as(true))) return fmt_as(true);
        }
    }
    return weight_format::bfp;
}

int bucket_n(const ggml_tensor * w, int tokens) {
    for (int bucket : {256, 512, 1024, 2048, 4096}) {
        if (tokens > bucket) continue;
        const auto format = select_format(w, bucket);
        if (kernel_files_exist_maybe_padded(bucket, int(w->ne[0]), int(w->ne[1]), format)) return bucket;
    }
    return -1;
}

kernel_entry * get_kernel(int M, int K, int N, weight_format format) {
    auto & ctx = aie_ctx();
    const std::string k = aie_context::key(M, K, N, format);
    std::lock_guard<std::mutex> lk(ctx.mtx);
    auto it = ctx.kernels.find(k);
    if (it != ctx.kernels.end()) {
        it->second.last_use = ++ctx.kernel_epoch;
        return &it->second;
    }
    if (ctx.kernels.size() >= 8) {
        // never evict an entry with in-flight runs (async pipeline)
        auto oldest = ctx.kernels.end();
        uint64_t oldest_use = UINT64_MAX;
        for (auto it = ctx.kernels.begin(); it != ctx.kernels.end(); ++it) {
            if (it->second.pending > 0) continue;
            if (it->second.last_use < oldest_use) { oldest_use = it->second.last_use; oldest = it; }
        }
        if (oldest != ctx.kernels.end()) {
            GGML_LOG_INFO("ggml-aie: kernel LRU evict %s\n", oldest->first.c_str());
            ctx.kernels.erase(oldest);
        }
    }

    const std::string dir = kernel_dir(M, K, N, format);
    FILE * f = std::fopen((dir + "/mm.xclbin").c_str(), "rb");
    if (!f) return nullptr;
    std::fclose(f);

    try {
        if (!q4_manifest_matches(dir, M, K, N, format, true)) {
            GGML_LOG_ERROR("ggml-aie: incompatible kernel manifest %s\n", dir.c_str());
            return nullptr;
        }
        kernel_entry e;
        e.M = M; e.K = K; e.N = N;
        e.format = format;
        e.last_use = ++ctx.kernel_epoch;
        auto xclbin = xrt::xclbin(dir + "/mm.xclbin");
        ctx.device.register_xclbin(xclbin);
        xrt::hw_context hctx(ctx.device, xclbin.get_uuid());

        auto ks = xclbin.get_kernels();
        if (ks.empty()) return nullptr;
        e.kernel = xrt::kernel(hctx, ks[0].get_name());

        std::vector<uint32_t> instr;
        {
            FILE * fi = std::fopen((dir + "/mm.insts").c_str(), "rb");
            if (!fi) return nullptr;
            std::fseek(fi, 0, SEEK_END);
            long sz = std::ftell(fi);
            std::fseek(fi, 0, SEEK_SET);
            if (sz <= 0 || sz % 4) { std::fclose(fi); return nullptr; }
            instr.resize(sz / 4);
            if (std::fread(instr.data(), 4, instr.size(), fi) != instr.size()) {
                std::fclose(fi);
                return nullptr;
            }
            std::fclose(fi);
        }
        e.instr_count = instr.size();
        e.bo_instr = xrt::bo(ctx.device, instr.size() * 4, XCL_BO_FLAGS_CACHEABLE,
                             e.kernel.group_id(1));
        std::memcpy(e.bo_instr.map<void *>(), instr.data(), instr.size() * 4);
        e.bo_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        // design dims: M = token bucket, K = reduction, N = out features
        // pipeline slots: slot s is only reused after its pending run drains;
        // count = ctx.pipeline_depth (env GGML_AIE_DEPTH, default 2, max 4)
        for (int s = 0; s < ctx.pipeline_depth; ++s) {
            e.bo_a[s] = xrt::bo(ctx.device, size_t(M) * K * 2,        XRT_BO_FLAGS_HOST_ONLY, e.kernel.group_id(3));
            e.bo_c[s] = xrt::bo(ctx.device, size_t(M) * N * (is_fp32_c_format(format) ? 4 : 2), XRT_BO_FLAGS_HOST_ONLY, e.kernel.group_id(5));
            e.map_a[s] = e.bo_a[s].map<void *>();
            e.map_c[s] = e.bo_c[s].map<void *>();
        }

        auto [ins, ok2] = ctx.kernels.emplace(k, std::move(e));
        GGML_LOG_INFO("ggml-aie: kernel %s M%d K%d N%d loaded (%zu instrs)\n", format_name(format), M, K, N, ins->second.instr_count);
        return &ins->second;
    } catch (const std::exception & e) {
        GGML_LOG_ERROR("ggml-aie: kernel M%d K%d N%d load failed: %s\n", M, K, N, e.what());
        return nullptr;
    }
}

// debug fingerprint: FNV-1a over a byte range (GGML_AIE_DEBUG only)
static uint64_t fnv1a(const void * p, size_t n) {
    const uint8_t * q = (const uint8_t *) p;
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < n; i++) h = (h ^ q[i]) * 0x100000001b3ULL;
    return h;
}

// Pack ggml weights src0 (contiguous (M,K)) into ATB B_d bytes:
// W -> f32 -> W^T (K,M) -> L1(64,128) col-major tiles + 1x2 8x8 shuffle ->
// bfp16ebs8. Cached per tensor data pointer (1.125 bytes/value extra RAM).

// Streaming pack: dequantize W tile-by-tile straight into the final ATB
// packed layout — peak transient memory is one 64x128 f32 tile (~32 KB)
// instead of three full f32 copies (~600 MB per large tensor).
std::vector<uint8_t> pack_weights_nolock(const ggml_tensor * w) {
    const int64_t M = w->ne[1];   // out features
    const int64_t K = w->ne[0];   // reduction
    const int L1K = 64, L1N = 128;
    const size_t tile_floats = size_t(L1K) * L1N;
    const size_t tile_bytes = tile_floats * 9 / 8;          // 9216
    GGML_LOG_INFO("ggml-aie: streaming-repack weights %" PRId64 "x%" PRId64 " (+%.2f GB bfp)\n",
                  M, K, double(K) * M * 9 / 8 / 1e9);

    std::vector<uint8_t> packed(size_t(K / L1K) * (M / L1N) * tile_bytes);
    std::vector<float> tile(tile_floats);
    std::vector<float> laid_tile(tile_floats);

    // Decode only complete source blocks that overlap the K64 tile.
    const bool is_f32 = (w->type == GGML_TYPE_F32);
    auto tf = ggml_get_type_traits(w->type)->to_float;
    const int64_t bs = ggml_blck_size(w->type);
    const int64_t ts = ggml_type_size(w->type);
    std::vector<float> wrowf;

    const int64_t tiles_k = K / L1K, tiles_m = M / L1N;
    for (int64_t mc = 0; mc < tiles_m; mc++) {              // L1 col tiles (M)
        for (int64_t kr = 0; kr < tiles_k; kr++) {          // L1 row tiles (K)
            // assemble W^T tile (L1K, L1N): tile[i*L1N + j] = W(mc*L1N+j, kr*L1K+i).
            const int64_t first = (kr * L1K / bs) * bs;
            const int64_t end = ((kr * L1K + L1K + bs - 1) / bs) * bs;
            if (!is_f32) wrowf.resize(end - first);
            for (int64_t j = 0; j < L1N; j++) {
                const char * src = (const char *) w->data + size_t(mc * L1N + j) * (K / bs) * ts;
                if (is_f32) {
                    const float * f = (const float *) src;
                    for (int64_t i = 0; i < L1K; i++)
                        tile[size_t(i) * L1N + j] = f[kr * L1K + i];
                } else {
                    tf(src + (first / bs) * ts, wrowf.data(), end - first);
                    for (int64_t i = 0; i < L1K; i++)
                        tile[size_t(i) * L1N + j] = wrowf[kr * L1K + i - first];
                }
            }
            // shuffle the tile (1x2 8x8 sub-blocks) then bfp-encode in place
            laid_tile = gemm_atb::layout_transpose_1x2_8x8block(tile, L1K, L1N);
            std::vector<uint8_t> enc = floatToBfp16(8, int(tile_floats), laid_tile.data(), 0);
            std::memcpy(packed.data() + size_t(mc * tiles_k + kr) * tile_bytes,
                        enc.data(), tile_bytes);
        }
    }

    // budget accounting happens once in get_weight_bo (covers corpus reads too)
    return packed;
}

// evict least-recently-used resident weight BOs (not in flight) until `needed`
// bytes fit under the budget. caller holds ctx.mtx. Reload on next use comes
// from the corpus file when one exists — eviction never deletes corpus files.
bool evict_weights_for(size_t needed) {
    auto & ctx = aie_ctx();
    if (needed > ctx.weight_budget) return false;
    while (ctx.weight_cache_bytes > ctx.weight_budget - needed) {
        auto best = ctx.weight_bos.end();
        uint64_t best_epoch = UINT64_MAX;
        for (auto it = ctx.weight_bos.begin(); it != ctx.weight_bos.end(); ++it) {
            if (it->second.in_flight == 0 && it->second.last_use < best_epoch) {
                best_epoch = it->second.last_use;
                best = it;
            }
        }
        if (best == ctx.weight_bos.end()) {
            GGML_LOG_WARN("ggml-aie: resident bfp %.2f GB over %.2f GB budget with nothing evictable\n",
                          ctx.weight_cache_bytes / 1e9, ctx.weight_budget / 1e9);
            return false;
        }
        if (ctx.debug)
            fprintf(stderr, "[aie-lru] evict %s (%.1f MB)\n", best->first.c_str(), best->second.bytes / 1e6);
        ctx.weight_cache_bytes -= best->second.bytes;
        ctx.weight_bos.erase(best);
    }
    return true;
}

struct host_buffer_context {
    ggml_backend_buffer_t cpu;
    uint64_t owner;
};

ggml_backend_buffer_type_t aie_buffer_type();

void invalidate_owner(uint64_t owner) {
    auto & ctx = aie_ctx();
    std::lock_guard<std::mutex> lock(ctx.mtx);
    for (auto it = ctx.weight_bos.begin(); it != ctx.weight_bos.end();) {
        if (it->second.owner == owner) {
            ctx.weight_cache_bytes -= it->second.bytes;
            it = ctx.weight_bos.erase(it);
        } else ++it;
    }
    const std::string prefix = "o" + std::to_string(owner) + ":";
    for (auto it = ctx.corpus_keys.begin(); it != ctx.corpus_keys.end();) {
        if (it->first.compare(0, prefix.size(), prefix) == 0) it = ctx.corpus_keys.erase(it);
        else ++it;
    }
}

void host_free(ggml_backend_buffer_t buffer) {
    std::lock_guard<std::mutex> execution(aie_ctx().execution_mtx);
    auto * host = static_cast<host_buffer_context *>(buffer->context);
    invalidate_owner(host->owner);
    ggml_backend_buffer_free(host->cpu);
    delete host;
}

void * host_base(ggml_backend_buffer_t buffer) {
    return ggml_backend_buffer_get_base(static_cast<host_buffer_context *>(buffer->context)->cpu);
}

void host_set(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    std::lock_guard<std::mutex> execution(aie_ctx().execution_mtx);
    invalidate_owner(static_cast<host_buffer_context *>(buffer->context)->owner);
    std::memcpy(static_cast<char *>(tensor->data) + offset, data, size);
}

void host_memset(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    std::lock_guard<std::mutex> execution(aie_ctx().execution_mtx);
    invalidate_owner(static_cast<host_buffer_context *>(buffer->context)->owner);
    std::memset(static_cast<char *>(tensor->data) + offset, value, size);
}

void host_get(ggml_backend_buffer_t, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    std::lock_guard<std::mutex> execution(aie_ctx().execution_mtx);
    std::memcpy(data, static_cast<const char *>(tensor->data) + offset, size);
}

void host_reset(ggml_backend_buffer_t buffer) {
    std::lock_guard<std::mutex> execution(aie_ctx().execution_mtx);
    invalidate_owner(static_cast<host_buffer_context *>(buffer->context)->owner);
}

void host_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    std::lock_guard<std::mutex> execution(aie_ctx().execution_mtx);
    invalidate_owner(static_cast<host_buffer_context *>(buffer->context)->owner);
    std::memset(host_base(buffer), value, buffer->size);
}

ggml_backend_buffer_t wrap_host(ggml_backend_buffer_t cpu) {
    if (!cpu) return nullptr;
    const ggml_backend_buffer_i iface = {
        host_free, host_base, nullptr, host_memset, host_set, host_get,
        nullptr, nullptr, nullptr, host_clear, host_reset,
    };
    auto * host = new host_buffer_context{cpu, ++aie_ctx().owner_epoch};
    return ggml_backend_buffer_init(aie_buffer_type(), iface, host, cpu->size);
}

const char * host_name(ggml_backend_buffer_type_t) { return "AIE_Host"; }
size_t host_alignment(ggml_backend_buffer_type_t) { return ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type()); }
bool host_is_host(ggml_backend_buffer_type_t) { return true; }
ggml_backend_buffer_t host_alloc(ggml_backend_buffer_type_t, size_t size) {
    return wrap_host(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size));
}

ggml_backend_buffer_type_t aie_buffer_type() {
    static ggml_backend_buffer_type type = {
        {host_name, host_alloc, host_alignment, nullptr, nullptr, host_is_host},
        ggml_backend_reg_dev_get(ggml_backend_aie_reg(), 0), nullptr,
    };
    return &type;
}

std::string content_key(const ggml_tensor * w, weight_format format) {
    const auto * q = static_cast<const uint8_t *>(w->data);
    uint64_t a = 0xcbf29ce484222325ULL, b = 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0, size = ggml_nbytes(w); i < size; ++i) {
        a = (a ^ q[i]) * 0x100000001b3ULL;
        b = (b + q[i] + 1) * 0x2545F4914F6CDD1DULL;
    }
    char key[192];
    std::snprintf(key, sizeof(key), "%s_T%d_K%lld_N%lld_%016llx%016llx.bin",
        format_name(format), int(w->type), (long long) w->ne[0], (long long) w->ne[1],
        (unsigned long long) a, (unsigned long long) b);
    return key;
}

#if defined(GGML_AIE_HAVE_XXHASH)
std::string fast_content_identity(const ggml_tensor * w, weight_format format) {
    const XXH128_hash_t hash = XXH3_128bits(w->data, ggml_nbytes(w));
    char key[192];
    std::snprintf(key, sizeof(key), "%s_T%d_K%lld_N%lld_%016llx%016llx",
        format_name(format), int(w->type), (long long) w->ne[0], (long long) w->ne[1],
        (unsigned long long) hash.high64, (unsigned long long) hash.low64);
    return key;
}

bool valid_corpus_key(const std::string & key) {
    if (key.size() < 5 || key.size() > 255 || key.find("..") != std::string::npos ||
        key.compare(key.size() - 4, 4, ".bin") != 0) return false;
    return std::all_of(key.begin(), key.end(), [](unsigned char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.';
    });
}

struct indexed_weight_key {
    std::string identity;
    std::string disk_key;
    uint64_t packed_checksum = 0;
    bool index_hit = false;
    bool packed_checksum_known = false;
    bool index_updated = false;
};

bool write_fast_key_index(const std::string & corpus_dir, const std::string & identity,
        const std::string & disk_key, bool has_packed_checksum, uint64_t packed_checksum) {
    if (corpus_dir.empty() || !valid_corpus_key(disk_key)) return false;
    const std::string index_dir = corpus_dir + "/.fast-key-index";
    const std::string index_path = index_dir + "/" + identity + ".idx";
    std::error_code error;
    std::filesystem::create_directories(index_dir, error);
    if (error) return false;
    char packed_hex[17];
    std::snprintf(packed_hex, sizeof(packed_hex), "%016llx", (unsigned long long) packed_checksum);
    const std::string magic = has_packed_checksum ? "AIE_KEY_INDEX_V2" : "AIE_KEY_INDEX_V1";
    const std::string payload = magic + " " + identity + " " + disk_key +
        (has_packed_checksum ? " " + std::string(packed_hex) : "");
    const std::string temporary = index_path + ".tmp." + std::to_string(getpid());
    {
        std::ofstream output(temporary, std::ios::binary);
        output << payload << ' ' << std::hex << fnv1a(payload.data(), payload.size()) << '\n';
        output.close();
        if (!output) {
            std::filesystem::remove(temporary, error);
            return false;
        }
    }
    std::filesystem::rename(temporary, index_path, error);
    if (error) {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        return false;
    }
    return true;
}

indexed_weight_key indexed_content_key(const ggml_tensor * w, weight_format format,
        const std::string & corpus_dir) {
    indexed_weight_key result;
    result.identity = fast_content_identity(w, format);
    const std::string index_path = corpus_dir + "/.fast-key-index/" + result.identity + ".idx";
    std::ifstream input(index_path);
    std::string line;
    if (std::getline(input, line)) {
        std::istringstream record(line);
        std::string magic, stored_identity, disk_key, packed_hex, stored_checksum, extra;
        if (record >> magic >> stored_identity >> disk_key &&
            (magic == "AIE_KEY_INDEX_V1" || (magic == "AIE_KEY_INDEX_V2" && bool(record >> packed_hex))) &&
            record >> stored_checksum && !(record >> extra) && stored_identity == result.identity && valid_corpus_key(disk_key)) {
            const size_t checksum_pos = line.rfind(' ');
            const std::string payload = checksum_pos == std::string::npos ? "" : line.substr(0, checksum_pos);
            char * end = nullptr;
            const uint64_t checksum = std::strtoull(stored_checksum.c_str(), &end, 16);
            if (end && *end == '\0' && checksum == fnv1a(payload.data(), payload.size())) {
                result.disk_key = disk_key;
                result.index_hit = true;
                if (magic == "AIE_KEY_INDEX_V2" && packed_hex.size() == 16) {
                    end = nullptr;
                    result.packed_checksum = std::strtoull(packed_hex.c_str(), &end, 16);
                    result.packed_checksum_known = end && *end == '\0';
                }
                if (result.packed_checksum_known) return result;
            }
        }
    }

    if (!result.index_hit) result.disk_key = content_key(w, format);
    result.index_updated = write_fast_key_index(corpus_dir, result.identity, result.disk_key, false, 0);
    return result;
}
#endif

struct weight_stage_profile {
    double key_ms = 0;
    double lookup_ms = 0;
    double evict_ms = 0;
    double corpus_read_ms = 0;
    double pack_ms = 0;
    double corpus_write_ms = 0;
    double bo_alloc_map_ms = 0;
    double bo_copy_ms = 0;
    double bo_sync_ms = 0;
    bool cache_hit = false;
    bool corpus_hit = false;
    bool key_index_hit = false;
    bool corpus_checksum_index_hit = false;
    bool key_index_updated = false;
};

aie_context::weight_entry * get_weight_bo(kernel_entry * ke, const ggml_tensor * w, weight_stage_profile * profile = nullptr) {
    auto & ctx = aie_ctx();
    std::lock_guard<std::mutex> lock(ctx.mtx);
    using clock = std::chrono::steady_clock;
    auto mark = [profile]() { return profile ? clock::now() : clock::time_point{}; };
    auto elapsed_ms = [](clock::time_point begin, clock::time_point end) {
        return std::chrono::duration<double, std::milli>(end - begin).count();
    };
    auto phase = mark();
    uint64_t owner = 0;
    if (w->buffer && w->buffer->buft == aie_buffer_type() && w->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        owner = static_cast<host_buffer_context *>(w->buffer->context)->owner;
    }
    const std::string identity = "o" + std::to_string(owner) + ":" +
        std::to_string(reinterpret_cast<uintptr_t>(w->data)) + ":T" + std::to_string(int(w->type)) +
        ":K" + std::to_string(w->ne[0]) + ":N" + std::to_string(w->ne[1]) + ":" + format_name(ke->format);
    std::string disk_key;
    bool key_index_hit = false;
#if defined(GGML_AIE_HAVE_XXHASH)
    std::string fast_identity;
    uint64_t packed_checksum = 0;
    bool packed_checksum_known = false;
    bool key_index_updated = false;
#endif
    if (owner) {
        auto memo = ctx.corpus_keys.find(identity);
        if (memo != ctx.corpus_keys.end()) disk_key = memo->second;
        else {
#if defined(GGML_AIE_HAVE_XXHASH)
            if (ctx.fast_key_index && !ctx.corpus_dir.empty()) {
                const indexed_weight_key indexed = indexed_content_key(w, ke->format, ctx.corpus_dir);
                disk_key = indexed.disk_key;
                fast_identity = indexed.identity;
                key_index_hit = indexed.index_hit;
                packed_checksum = indexed.packed_checksum;
                packed_checksum_known = indexed.packed_checksum_known;
                key_index_updated = indexed.index_updated;
            } else {
                disk_key = content_key(w, ke->format);
            }
#else
            disk_key = content_key(w, ke->format);
#endif
            if (profile) profile->key_index_hit = key_index_hit;
            ctx.corpus_keys.emplace(identity, disk_key);
        }
    } else {
        // Foreign host buffers have no lifetime or mutation callbacks.
        disk_key = content_key(w, ke->format);
    }
    const std::string cache_key = owner ? identity : "foreign:" + disk_key;
    if (profile) {
        const auto end = clock::now();
        profile->key_ms = elapsed_ms(phase, end);
        phase = end;
    }
    auto found = ctx.weight_bos.find(cache_key);
    if (found != ctx.weight_bos.end()) {
        found->second.last_use = ++ctx.bo_epoch;
        ++found->second.in_flight;
        if (profile) {
            profile->cache_hit = true;
            profile->lookup_ms = elapsed_ms(phase, clock::now());
        }
        return &found->second;
    }
    if (profile) {
        const auto end = clock::now();
        profile->lookup_ms = elapsed_ms(phase, end);
        phase = end;
    }
    // Padded-feature kernels (U34): the stream must cover ke->N columns —
    // for exact containers ke->N == ne[1] and this is unchanged.
    const size_t expected = ke->format == weight_format::bfp ?
        size_t(w->ne[0]) * size_t(w->ne[1]) * 9 / 8 : aie_q4::stream_size(w->ne[0], ke->N);
    if (!evict_weights_for(expected)) return nullptr;
    if (profile) {
        const auto end = clock::now();
        profile->evict_ms = elapsed_ms(phase, end);
        phase = end;
    }
    std::vector<uint8_t> packed;
    bool corpus_hit = false;
    bool corpus_checksum_index_hit = false;
    bool corpus_index_updated = false;
    const std::string path = ctx.corpus_dir.empty() ? "" : ctx.corpus_dir + "/" + disk_key;
    phase = mark();
    if (ctx.corpus_read && !path.empty()) {
        std::ifstream input(path, std::ios::binary);
        std::string header_line;
        std::string magic;
        std::string header_hash;
        size_t bytes = 0;
        uint64_t hash = 0;
        std::istringstream header;
        std::string extra;
        if (std::getline(input, header_line)) {
            header.str(header_line);
        }
        if (header >> magic >> bytes >> header_hash && !(header >> extra) &&
            magic == "AIE_STREAM_V1" && bytes == expected) {
            char * end = nullptr;
            hash = std::strtoull(header_hash.c_str(), &end, 16);
            const bool header_hash_valid = end && *end == '\0';
            packed.resize(expected);
            input.read(reinterpret_cast<char *>(packed.data()), static_cast<std::streamsize>(expected));
            const bool payload_read = input.gcount() == static_cast<std::streamsize>(expected) &&
                input.peek() == std::ifstream::traits_type::eof();
            if (payload_read) {
#if defined(GGML_AIE_HAVE_XXHASH)
                uint64_t current_packed_checksum = 0;
                if (ctx.fast_key_index && packed_checksum_known) {
                    current_packed_checksum = XXH3_64bits(packed.data(), packed.size());
                    corpus_hit = current_packed_checksum == packed_checksum;
                    corpus_checksum_index_hit = corpus_hit;
                }
                if (!corpus_hit && header_hash_valid && fnv1a(packed.data(), packed.size()) == hash) {
                    corpus_hit = true;
                    if (ctx.fast_key_index && !fast_identity.empty()) {
                        current_packed_checksum = XXH3_64bits(packed.data(), packed.size());
                        corpus_index_updated = write_fast_key_index(ctx.corpus_dir, fast_identity, disk_key,
                            true, current_packed_checksum);
                    }
                }
#else
                corpus_hit = header_hash_valid && fnv1a(packed.data(), packed.size()) == hash;
#endif
            }
            if (!corpus_hit) packed.clear();
        }
    }
    if (profile) {
        const auto end = clock::now();
        profile->corpus_read_ms = elapsed_ms(phase, end);
        profile->corpus_hit = corpus_hit;
        profile->corpus_checksum_index_hit = corpus_checksum_index_hit;
    }
    if (!corpus_hit) {
        phase = mark();
        if (ke->format == weight_format::bfp) {
            packed = pack_weights_nolock(w);
        } else if (ke->N == int(w->ne[1])) {
            packed = aie_q4::prepare(w->data, ggml_nbytes(w), w->ne[0], w->ne[1]);
        } else {
            // Padded-feature container: append zero COLUMNS to the q4 source
            // (q4_K rows are contiguous per output column — a byte-append of
            // (ke->N - ne[1]) * row_size zeros) so prepare() sees a full
            // (K, ke->N) tensor. The extra kernel outputs are exact zeros and
            // are discarded by the strided dst copy in finish_run.
            const size_t row = ggml_row_size(w->type, w->ne[0]);
            std::vector<uint8_t> src(row * size_t(ke->N), 0);
            std::memcpy(src.data(), w->data, ggml_nbytes(w));
            packed = aie_q4::prepare(src.data(), src.size(), w->ne[0], ke->N);
        }
        if (profile) {
            const auto end = clock::now();
            profile->pack_ms = elapsed_ms(phase, end);
        }
        if (!path.empty()) {
            phase = mark();
            const std::string temporary = path + ".tmp." + std::to_string(getpid()) + "." + std::to_string(++ctx.bo_epoch);
            try {
            std::filesystem::create_directories(ctx.corpus_dir);
            std::ofstream output(temporary, std::ios::binary);
            output << "AIE_STREAM_V1 " << packed.size() << ' ' << std::hex << fnv1a(packed.data(), packed.size()) << '\n';
            output.write(reinterpret_cast<const char *>(packed.data()), packed.size());
            const bool written = bool(output);
            output.close();
            if (written && output) std::filesystem::rename(temporary, path);
            else std::filesystem::remove(temporary);
            } catch (const std::exception & error) {
                GGML_LOG_WARN("ggml-aie: corpus write failed: %s\n", error.what());
                std::error_code ignored;
                std::filesystem::remove(temporary, ignored);
            }
#if defined(GGML_AIE_HAVE_XXHASH)
            if (ctx.fast_key_index && !fast_identity.empty()) {
                corpus_index_updated = write_fast_key_index(ctx.corpus_dir, fast_identity, disk_key,
                    true, XXH3_64bits(packed.data(), packed.size()));
            }
#endif
            if (profile) profile->corpus_write_ms = elapsed_ms(phase, clock::now());
        }
    }
#if defined(GGML_AIE_HAVE_XXHASH)
    if (ctx.fast_key_index && corpus_hit && !corpus_checksum_index_hit && !fast_identity.empty()) {
        corpus_index_updated = write_fast_key_index(ctx.corpus_dir, fast_identity, disk_key,
            true, XXH3_64bits(packed.data(), packed.size()));
    }
    key_index_updated = key_index_updated || corpus_index_updated;
    if (profile) profile->key_index_updated = key_index_updated;
#endif
    if (packed.size() != expected) throw std::runtime_error("packed weight byte count mismatch");
    phase = mark();
    auto bo = xrt::bo(ctx.device, expected, XRT_BO_FLAGS_HOST_ONLY, ke->kernel.group_id(4));
    void * bo_map = bo.map<void *>();
    if (profile) {
        const auto end = clock::now();
        profile->bo_alloc_map_ms = elapsed_ms(phase, end);
    }
    phase = mark();
    std::memcpy(bo_map, packed.data(), expected);
    if (profile) {
        const auto end = clock::now();
        profile->bo_copy_ms = elapsed_ms(phase, end);
    }
    phase = mark();
    bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    if (profile) profile->bo_sync_ms = elapsed_ms(phase, clock::now());
    auto inserted = ctx.weight_bos.emplace(cache_key, aie_context::weight_entry{
        std::move(bo), expected, ++ctx.bo_epoch, 1, owner});
    ctx.weight_cache_bytes += expected;
    if (ctx.debug) std::fprintf(stderr, "[aie-bo] %s %s bytes=%zu resident=%zu budget=%zu owner=%llu\n",
        corpus_hit ? "HIT" : "PACK", format_name(ke->format), expected, ctx.weight_cache_bytes,
        ctx.weight_budget, (unsigned long long) owner);
    return &inserted.first->second;
}

// ===================== U27 attention kernels (decomposed MHA) =====================
static inline float bf16_to_f32(uint16_t h);  // defined below
static bool aie_attn_init();
// docs/U27-ATTENTION-KERNEL.md + U26-TASKLIST "U27" sections: chunked-causal
// MHA prefill as QK^T -> softmax -> PV, token-major scores shared through one
// scratch BO. v0: QK^T and PV on NPU, softmax on host over the mapped scratch
// (correctness bring-up; the NPU softmax bucket plugs into aie_flash_attn at
// the marked slot once the 16-core delivery bug is resolved).

// IEEE fp16 -> f32 (the KV cache / FA tensors are F16; ggml's fp16 tables are
// lookup-based and fine too, but keep this self-contained).
static inline float aie_f16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000) << 16;
    const uint32_t exp_mant = h & 0x7FFF;
    uint32_t bits;
    if (exp_mant >= 0x7C00) {
        bits = sign | 0x7F800000u | (uint32_t(exp_mant & 0x03FF) << 13);
    } else if (exp_mant >= 0x0400) {
        const uint32_t exp = uint32_t(exp_mant >> 10) - 15 + 127;
        bits = sign | (exp << 23) | (uint32_t(exp_mant & 0x03FF) << 13);
    } else if (exp_mant) {
        // subnormal fp16 -> normalized f32
        uint32_t m = exp_mant & 0x03FF;
        int e = -1;
        while (!(m & 0x0400)) { m <<= 1; e++; }
        m &= 0x03FF;
        bits = sign | (uint32_t(127 - 15 - e) << 23) | (m << 13);
    } else {
        bits = sign;
    }
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

struct attn_kernel_entry {
    xrt::kernel kernel;
    xrt::bo bo_instr;
    uint32_t instr_count = 0;
    xrt::bo bo_a, bo_b, bo_c;
    void * map_a = nullptr, * map_b = nullptr, * map_c = nullptr;
};

// Fixed geometry of the v1 attention buckets (Qwen3.8-27B gated attention).
static constexpr int ATTN_H = 24;          // q heads
static constexpr int ATTN_HKV = 4;         // kv heads
static constexpr int ATTN_HD = 256;        // head dim (scale = 1/16 exact)
static constexpr int ATTN_NQ = 2048;       // token bucket (= ub)
static constexpr int ATTN_KV_MAX = 2048;   // v1: single KV slab
static constexpr size_t ATTN_QK_TILE = 9216;                     // bfp B tile
static constexpr size_t ATTN_QK_B_BYTES = ATTN_H * (ATTN_KV_MAX / 128) * (ATTN_HD / 64) * ATTN_QK_TILE;
static constexpr size_t ATTN_SCORES_BYTES = size_t(ATTN_NQ) * ATTN_H * ATTN_KV_MAX * 2;
static constexpr size_t ATTN_Q_BYTES = size_t(ATTN_H) * ATTN_NQ * ATTN_HD * 2;
// PV B stream: the COMPILED kernel (attn_pv_design.py, K-skip + A-window
// redesign) pops 128 within-group kt slots per col-core — [cg(6)][col(8)]
// [ktg(128)] = 56.6 MB. (The v0 full-range [cg][col][768] = 340 MB layout
// does not match the artifact: every group beyond cg=0 would read zeros.)
static constexpr size_t ATTN_PV_B_BYTES = (ATTN_H * ATTN_HD / 1024) * 8 * (4 * ATTN_KV_MAX / 64) * ATTN_QK_TILE;
static constexpr size_t ATTN_OUT_BYTES = size_t(ATTN_NQ) * ATTN_H * ATTN_HD * 2;

// Fused bf16->bfp16ebs8 stream builder: same block-8 layout as the backend's
// weight packer and the same tile order as b_stream_attn.build_fused_bf16_stream
// (blk, i, half, cc, kk) — but the ENCODER is encode_core (RNE + one-sided
// +128 carry, see bfp_avx.h), matching what the kernel oracles validated,
// NOT floatToBfp16's floor/truncation codec (deployed != validated before).
//
// AVX2 path (s2-pack): gather each 8-row x 1-col block straight into a
// register with _mm256_set_ps and hand it to bfp_avx_encode_bits_avx2_rne — no
// float[8] stack roundtrip (store->load forwarding of 8 scalar stores into
// one 32 B load costs ~10 ns/block on this CPU). Non-finite blocks throw the
// same std::invalid_argument from the encoder (bfp_avx.h).
#ifdef BFP_AVX_HOST
__attribute__((target("avx2"))) static void aie_pack_bfp_tile_avx2(
        const float * tile_f32 /* 64*128 row-major k-major */,
        uint8_t * out /* 9216 B */) {
    // Stream order: for blk(8) x i(8) x half(2): 64 values = one cc's 8 kk.
    size_t o = 0;
    for (unsigned blk = 0; blk < 8; ++blk)
        for (unsigned i = 0; i < 8; ++i)
            for (unsigned half = 0; half < 2; ++half)
                for (unsigned cc = 0; cc < 8; ++cc) {
                    // tile row = i*8+kk, col = blk*16 + half*8 + cc
                    const float * row = tile_f32 + size_t(i) * 8 * 128 +
                                        blk * 16 + half * 8 + cc;
                    const __m256i bits = _mm256_castps_si256(_mm256_set_ps(
                        row[7 * 128], row[6 * 128], row[5 * 128], row[4 * 128],
                        row[3 * 128], row[2 * 128], row[1 * 128], row[0 * 128]));
                    bfp_avx_encode_bits_avx2_rne(bits, out + o);
                    o += 9;
                }
    GGML_ASSERT(o == ATTN_QK_TILE);
}
#endif // BFP_AVX_HOST

static void aie_pack_bfp_tile(const float * tile_f32 /* 64*128 row-major k-major */,
                              uint8_t * out /* 9216 B */) {
#ifdef BFP_AVX_HOST
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    if (has_avx2) { aie_pack_bfp_tile_avx2(tile_f32, out); return; }
#endif
    // Scalar fallback: same loop, bfp_encode_block_rne_scalar (encode_core).
    float block[8];
    size_t o = 0;
    for (unsigned blk = 0; blk < 8; ++blk)
        for (unsigned i = 0; i < 8; ++i)
            for (unsigned half = 0; half < 2; ++half)
                for (unsigned cc = 0; cc < 8; ++cc) {
                    for (unsigned kk = 0; kk < 8; ++kk) {
                        // tile row = i*8+kk, col = blk*16 + half*8 + cc
                        block[kk] = tile_f32[(i * 8 + kk) * 128 + blk * 16 + half * 8 + cc];
                    }
                    bfp_encode_block_rne_scalar(block, out + o);
                    o += 9;
                }
    GGML_ASSERT(o == ATTN_QK_TILE);
}

// K tile fill (s2-pack): loop-swapped so the inner run is along d — the
// f16 row for a fixed (t, hkv) is one contiguous 128 B block of 64 values
// (nb0 == sizeof(f16)) -> F16C vcvtph2ps converts 8 at a time; the stores
// scatter at stride 512 B but go L1-hot after the first column. cvtph2ps is
// bit-exact with aie_f16_to_f32 for every finite/QNaN/Inf f16 input (all
// 65536 patterns checked; only SNaN quiets — and SNaN reaches the bfp
// encoder as exp 255 either way, which throws like floatToBfp16 does).
#ifdef BFP_AVX_HOST
__attribute__((target("avx2,f16c"))) static void aie_k_tile_f16c(
        const uint8_t * kd, size_t nb0, size_t nb1, size_t nb2,
        unsigned d0, unsigned t0, unsigned kh, float * tile) {
    for (unsigned c = 0; c < 128; ++c) {
        const uint8_t * src = kd + size_t(d0) * nb0 + size_t(t0 + c) * nb1 +
                              size_t(kh) * nb2;
        for (unsigned r = 0; r < 64; r += 8) {
            const __m128i hv = _mm_loadu_si128((const __m128i *) (src + size_t(r) * nb0));
            float tf[8];
            _mm256_storeu_ps(tf, _mm256_cvtph_ps(hv));
            for (int kk = 0; kk < 8; ++kk)
                tile[(r + kk) * 128 + c] = tf[kk];
        }
    }
}
#endif // BFP_AVX_HOST

// K^T fused bfp stream: [h(24)][cblk(16)][kt(4)] tiles. FA src K layout (via
// strides): the tensor is [HD, NKV, HKV] (permuted), so elem (d, t, hkv) is
// at k->data + d*nb0 + t*nb1 + hkv*nb2. GQA: the stream has one tile-group
// per Q head (24), but K has only HKV=4 heads — q head h reads kv head
// h / (H/HKV), exactly llama's CPU FA mapping (ik2 = iq2 / (neq2/nek2)).
static void aie_pack_k_stream(const ggml_tensor * k, uint8_t * out,
                              std::vector<float> & tile_scratch) {
    const size_t nb0 = k->nb[0], nb1 = k->nb[1], nb2 = k->nb[2];
    const uint8_t * kd = (const uint8_t *) k->data;
    auto kval = [&](unsigned d, unsigned kh, unsigned t) {
        uint16_t f16;
        std::memcpy(&f16, kd + d * nb0 + size_t(t) * nb1 + size_t(kh) * nb2, 2);
        return aie_f16_to_f32(f16);
    };
    const bool fast = nb0 == sizeof(uint16_t);
#ifdef BFP_AVX_HOST
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    const bool use_f16c = fast && has_avx2;
#else
    const bool use_f16c = false;
#endif
    const unsigned nkv = (unsigned) k->ne[1];  // F4: live KV length (<= ATTN_KV_MAX)
    size_t tile = 0;
    for (unsigned h = 0; h < ATTN_H; ++h) {
        const unsigned kh = h / (ATTN_H / ATTN_HKV);   // GQA group -> kv head
        for (unsigned cblk = 0; cblk < ATTN_KV_MAX / 128; ++cblk)
            for (unsigned kt = 0; kt < ATTN_HD / 64; ++kt, ++tile) {
                // tile[64 k-rows][128 kv-cols] row-major, k-major
                const unsigned kv_lo = cblk * 128;
                if (kv_lo >= nkv) {
                    // whole tile past the live KV: zero, never read OOB
                    std::memset(tile_scratch.data(), 0, 64 * 128 * sizeof(float));
                } else if (use_f16c && kv_lo + 128 <= nkv) {
                    aie_k_tile_f16c(kd, nb0, nb1, nb2, kt * 64, kv_lo,
                                    kh, tile_scratch.data());
                } else {
                    for (unsigned r = 0; r < 64; ++r)
                        for (unsigned c = 0; c < 128; ++c)
                            tile_scratch[r * 128 + c] =
                                (kv_lo + c < nkv)
                                    ? kval(kt * 64 + r, kh, kv_lo + c)
                                    : 0.0f;
                }
                aie_pack_bfp_tile(tile_scratch.data(), out + tile * ATTN_QK_TILE);
            }
    }
}

// V tile fill (s2-pack): the inner run is along d already (vval(d=half*128+c,
// t=kl*64+r)) — 128 contiguous f16 per row -> two F16C converts + vector
// stores into the tile. Same cvtph2ps-vs-aie_f16_to_f32 note as the K fill.
#ifdef BFP_AVX_HOST
__attribute__((target("avx2,f16c"))) static void aie_v_tile_f16c(
        const uint8_t * vd, size_t nb0, size_t nb1, size_t nb2,
        unsigned d0, unsigned t0, unsigned kh, float * tile) {
    for (unsigned r = 0; r < 64; ++r) {
        const uint8_t * src = vd + size_t(d0) * nb0 + size_t(t0 + r) * nb1 +
                              size_t(kh) * nb2;
        for (unsigned c = 0; c < 128; c += 16) {
            const __m256i h = _mm256_loadu_si256((const __m256i *) (src + size_t(c) * nb0));
            _mm256_storeu_ps(tile + size_t(r) * 128 + c,
                             _mm256_cvtph_ps(_mm256_castsi256_si128(h)));
            _mm256_storeu_ps(tile + size_t(r) * 128 + c + 8,
                             _mm256_cvtph_ps(_mm256_extracti128_si256(h, 1)));
        }
    }
}
#endif // BFP_AVX_HOST

// V compact K-skip bfp stream: [cg(6)][col(8)][ktg(128)] tiles (56.6 MB),
// zeros off the diagonal — matches the compiled kernel's contract
// (attn_pv_design.py: col-core j of a group pops 128 within-group kt slots;
// its diagonal slab is ktg in [32*(j//2), +32) and holds the V slice of
// output head h = 4*cg + j//2). FA src V layout (via strides): [HD, NKV,
// HKV] (permuted) — elem (d, t, hkv) at v->data + d*nb0 + t*nb1 + hkv*nb2.
// GQA: Bdiag blocks are indexed by Q head (24 outputs) but V has HKV=4
// heads — block h reads V head h / (H/HKV) (llama CPU FA: iv2 = iq2/rv2).
static void aie_pack_v_stream(const ggml_tensor * v, uint8_t * out,
                              std::vector<float> & tile_scratch) {
    const size_t nb0 = v->nb[0], nb1 = v->nb[1], nb2 = v->nb[2];
    const uint8_t * vd = (const uint8_t *) v->data;
    auto vval = [&](unsigned d, unsigned kh, unsigned t) {
        uint16_t f16;
        std::memcpy(&f16, vd + d * nb0 + size_t(t) * nb1 + size_t(kh) * nb2, 2);
        return aie_f16_to_f32(f16);
    };
    const unsigned kt_per_head = ATTN_KV_MAX / 64;           // 32
    const unsigned kt_group = 4 * ATTN_KV_MAX / 64;          // 128 within-group slots
    const unsigned n_cg = (ATTN_H * ATTN_HD) / 1024;         // 6 col groups
    const bool fast = nb0 == sizeof(uint16_t);
#ifdef BFP_AVX_HOST
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    const bool use_f16c = fast && has_avx2;
#else
    const bool use_f16c = false;
#endif
    // NOTE: the off-diagonal zeros never change and the BO persists between
    // calls — the stream is zeroed ONCE in aie_attn_init (quick win; the
    // per-call 56.6 MB std::fill was ~5.7 ms/FA of dead host time).
    const unsigned nkv = (unsigned) v->ne[1];  // F4: live KV length (<= ATTN_KV_MAX)
    for (unsigned cg = 0; cg < n_cg; ++cg) {
        for (unsigned j = 0; j < 8; ++j) {
            const unsigned h = cg * 4 + j / 2;               // output head of this col-core
            const unsigned half = j % 2;
            const unsigned kh = h / (ATTN_H / ATTN_HKV);     // GQA group -> kv head
            const unsigned lo = 32 * (j / 2);                // diagonal slab within the group
            const size_t base = ((size_t(cg) * 8 + j) * kt_group) * ATTN_QK_TILE;
            for (unsigned ktg = lo; ktg < lo + kt_per_head; ++ktg) {
                const unsigned kl = ktg - lo;
                const unsigned kv0 = kl * 64;  // tile rows are KV positions
                if (kv0 >= nkv) {
                    // whole tile past the live KV: zero, never read OOB
                    std::memset(tile_scratch.data(), 0, 64 * 128 * sizeof(float));
                } else if (use_f16c && kv0 + 64 <= nkv) {
                    aie_v_tile_f16c(vd, nb0, nb1, nb2, half * 128, kv0,
                                    kh, tile_scratch.data());
                } else {
                    for (unsigned r = 0; r < 64; ++r)
                        for (unsigned c = 0; c < 128; ++c)
                            tile_scratch[r * 128 + c] =
                                (kv0 + r < nkv)
                                    ? vval(half * 128 + c, kh, kv0 + r)
                                    : 0.0f;
                }
                aie_pack_bfp_tile(tile_scratch.data(), out + base + size_t(ktg) * ATTN_QK_TILE);
            }
        }
    }
}

// Q packed head-major planes: FA src q is [HD, Nq, H] (permuted), elem
// (d, t, h) at q->data + d*nb0 + t*nb1 + h*nb2 -> A[h*2048 + t, d] bf16.
// q arrives f32 from the qkv MUL_MAT/rope (f16 accepted for other builds).
static void aie_pack_q(const ggml_tensor * q, uint16_t * out) {
    const size_t nb0 = q->nb[0], nb1 = q->nb[1], nb2 = q->nb[2];
    const uint8_t * qd = (const uint8_t *) q->data;
    const bool f32 = q->type == GGML_TYPE_F32;
    // AVX2 fast path (s2-pack): f32 rows are contiguous when nb0 == 4 (true
    // for the permuted qkv view), so each 256-f32 row converts in one
    // aie_host::convert_avx2 call. convert_avx2 computes the SAME RNE bits
    // as the per-element aie_host::bf16() below for every input, but — like
    // aie_host::convert_scalar — it THROWS std::invalid_argument on
    // non-finite inputs and on values that round to non-finite bf16, where
    // the old path silently packed the raw rounded bits. Preserve the old
    // no-throw contract: catch and redo that row with scalar bf16()
    // (identical bits for anything that would not have thrown; old silent
    // bits for the rest). f16 q keeps the scalar loop (aie_f16_to_f32 ->
    // bf16); not the hot path in this build.
#ifdef AIE_HOST_AVX2
    static const bool q_has_avx2 = __builtin_cpu_supports("avx2");
    if (f32 && nb0 == sizeof(float) && q_has_avx2) {
        for (unsigned h = 0; h < ATTN_H; ++h)
            for (unsigned t = 0; t < ATTN_NQ; ++t) {
                const float * src = (const float *) (qd + size_t(t) * nb1 + size_t(h) * nb2);
                uint16_t * row = out + (size_t(h) * ATTN_NQ + t) * ATTN_HD;
                try {
                    aie_host::convert_avx2(src, row, ATTN_HD);
                } catch (...) {
                    // convert_avx2 may have written a prefix of the row;
                    // the scalar redo below overwrites all ATTN_HD entries.
                    for (unsigned d = 0; d < ATTN_HD; ++d)
                        row[d] = aie_host::bf16(src[d]);
                }
            }
        return;
    }
#endif // AIE_HOST_AVX2
    for (unsigned h = 0; h < ATTN_H; ++h)
        for (unsigned t = 0; t < ATTN_NQ; ++t) {
            uint16_t * row = out + (size_t(h) * ATTN_NQ + t) * ATTN_HD;
            for (unsigned d = 0; d < ATTN_HD; ++d) {
                const uint8_t * src = qd + d * nb0 + size_t(t) * nb1 + size_t(h) * nb2;
                float val;
                if (f32) {
                    std::memcpy(&val, src, 4);
                } else {
                    uint16_t f16;
                    std::memcpy(&f16, src, 2);
                    val = aie_f16_to_f32(f16);
                }
                row[d] = aie_host::bf16(val);
            }
        }
}

struct attn_state {
    bool tried = false;
    bool ready = false;
    attn_kernel_entry qk, pv, sm;
    bool sm_ready = false;  // v3 NPU softmax bucket (sm-2048); host fallback otherwise
    xrt::bo scores, q_packed, kstream, vstream, out, nv;
    void * map_scores = nullptr, * map_q = nullptr, * map_kstream = nullptr,
         * map_vstream = nullptr, * map_out = nullptr, * map_nv = nullptr;
    std::vector<float> tile_scratch;
};

static attn_state g_attn;  // graph_compute holds execution_mtx

static attn_kernel_entry * aie_get_attn_kernel(const char * subdir) {
    auto & ctx = aie_ctx();
    const std::string dir = ctx.attn_kernels_dir + "/" + subdir;
    try {
        static std::unordered_map<std::string, attn_kernel_entry> cache;
        auto it = cache.find(subdir);
        if (it != cache.end()) return &it->second;
        auto xclbin = xrt::xclbin(dir + "/mm.xclbin");
        ctx.device.register_xclbin(xclbin);
        xrt::hw_context hctx(ctx.device, xclbin.get_uuid());
        auto ks = xclbin.get_kernels();
        if (ks.empty()) return nullptr;
        attn_kernel_entry e;
        e.kernel = xrt::kernel(hctx, ks[0].get_name());
        std::vector<uint32_t> instr;
        FILE * fi = std::fopen((dir + "/mm.insts").c_str(), "rb");
        if (!fi) return nullptr;
        std::fseek(fi, 0, SEEK_END);
        long sz = std::ftell(fi);
        std::fseek(fi, 0, SEEK_SET);
        if (sz <= 0 || sz % 4) { std::fclose(fi); return nullptr; }
        instr.resize(sz / 4);
        if (std::fread(instr.data(), 4, instr.size(), fi) != instr.size()) {
            std::fclose(fi);
            return nullptr;
        }
        std::fclose(fi);
        e.instr_count = instr.size();
        e.bo_instr = xrt::bo(ctx.device, instr.size() * 4, XCL_BO_FLAGS_CACHEABLE,
                             e.kernel.group_id(1));
        std::memcpy(e.bo_instr.map<void *>(), instr.data(), instr.size() * 4);
        e.bo_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        auto ins = cache.emplace(subdir, std::move(e));
        GGML_LOG_INFO("ggml-aie: attn kernel %s loaded (%zu instrs)\n", subdir, ins.first->second.instr_count);
        return &ins.first->second;
    } catch (const std::exception & err) {
        GGML_LOG_ERROR("ggml-aie: attn kernel %s load failed: %s\n", subdir, err.what());
        return nullptr;
    }
}

static bool aie_attn_init() {
    auto & ctx = aie_ctx();
    // (debug noise trimmed: "init enter" / "allocating scratch" removed; the
    //  env line and the kernels line stay as one-time init confirmation)
    if (g_attn.tried) return g_attn.ready;
    g_attn.tried = true;
    try {
        attn_kernel_entry * qk = aie_get_attn_kernel("qk-h24");
        attn_kernel_entry * pv = aie_get_attn_kernel("pv");
        fprintf(stderr, "[aie-attn] kernels: qk=%p pv=%p\n", (void *)qk, (void *)pv);
        if (!qk || !pv) return false;
        g_attn.qk = std::move(*qk);
        g_attn.pv = std::move(*pv);
        // NOTE (F8 cross-kernel BO group-id trust): scores/nv/out BOs below
        // are allocated with ONE kernel's group_ids but consumed by qk, pv
        // AND sm-2048's runs — XRT never checks that the three xclbins map
        // the slots identically; the oracles/certs are the only guard.
        g_attn.scores = xrt::bo(ctx.device, ATTN_SCORES_BYTES, XRT_BO_FLAGS_HOST_ONLY,
                                g_attn.qk.kernel.group_id(5));
        g_attn.map_scores = g_attn.scores.map<void *>();
        g_attn.q_packed = xrt::bo(ctx.device, ATTN_Q_BYTES, XRT_BO_FLAGS_HOST_ONLY,
                                  g_attn.qk.kernel.group_id(3));
        g_attn.map_q = g_attn.q_packed.map<void *>();
        g_attn.kstream = xrt::bo(ctx.device, ATTN_QK_B_BYTES, XRT_BO_FLAGS_HOST_ONLY,
                                 g_attn.qk.kernel.group_id(4));
        g_attn.map_kstream = g_attn.kstream.map<void *>();
        g_attn.vstream = xrt::bo(ctx.device, ATTN_PV_B_BYTES, XRT_BO_FLAGS_HOST_ONLY,
                                 g_attn.pv.kernel.group_id(4));
        g_attn.map_vstream = g_attn.vstream.map<void *>();
        // PV stream off-diagonal zeros are constant: zero once here instead
        // of every aie_pack_v_stream call (see the note there).
        std::memset(g_attn.map_vstream, 0, ATTN_PV_B_BYTES);
        g_attn.out = xrt::bo(ctx.device, ATTN_OUT_BYTES, XRT_BO_FLAGS_HOST_ONLY,
                             g_attn.pv.kernel.group_id(5));
        g_attn.map_out = g_attn.out.map<void *>();
        g_attn.nv = xrt::bo(ctx.device, ATTN_NQ * ATTN_H * 4, XRT_BO_FLAGS_HOST_ONLY,
                            g_attn.pv.kernel.group_id(3));
        g_attn.map_nv = g_attn.nv.map<void *>();
        g_attn.tile_scratch.resize(64 * 128);
        {
            // v3: in-place NPU softmax bucket — EXPERIMENTAL, opt-in via
            // GGML_AIE_FA_SM=1 (the host path is the certified default: the NPU
            // sm saves 99 ms/FA in-stage but measures SLOWER in wall — unexplained
            // ~3.3 s of outside-stage cost, likely ERT/TCT churn from the ~3072
            // micro-rotation sequence; see U26-TASKLIST "v3 swap" section).
            const bool sm_optin = std::getenv("GGML_AIE_FA_SM") != nullptr
                && std::string(std::getenv("GGML_AIE_FA_SM")) == "1";
            attn_kernel_entry * sm = sm_optin ? aie_get_attn_kernel("sm-2048") : nullptr;
            g_attn.sm_ready = sm != nullptr;
            if (sm) g_attn.sm = std::move(*sm);
        }
        g_attn.ready = true;
        GGML_LOG_INFO("ggml-aie: attention kernels ready (scratch %.1f MB, softmax on %s)\n",
                      (ATTN_SCORES_BYTES + ATTN_Q_BYTES + ATTN_QK_B_BYTES +
                       ATTN_PV_B_BYTES + ATTN_OUT_BYTES) / 1048576.0,
                      g_attn.sm_ready ? "NPU (sm-2048)" : "HOST");
        return true;
    } catch (const std::exception & err) {
        fprintf(stderr, "[aie-attn] INIT FAILED: %s\n", err.what());
        GGML_LOG_ERROR("ggml-aie: attention init failed: %s\n", err.what());
        return false;
    }
}

// Eligibility gate. llama.cpp feeds FLASH_ATTN_EXT the srcs AFTER
// build_attn_mha's ggml_permute(0,2,1,3), so the tensors are NOT the
// head-major [HD, H, N] the v0 gate assumed — they are:
//   q:    [HD, Nq, H]   f32 (qkv MUL_MAT/rope output; f16 also accepted)
//   k/v:  [HD, NKV, HKV] f16 (KV cache views; llama casts f32 KV to f16)
//   mask: [NKV, Nq]      f16 (causal additive mask, built pre-permute)
// dst is [HD, H, Nq] (ggml_flash_attn_ext: ne = {v0, q->ne[2], q->ne[1]}).
static bool aie_fa_eligible(const ggml_tensor * op) {
    auto & ctx = aie_ctx();
    if (!ctx.attn_enabled) return false;
    const ggml_tensor * q = op->src[0];
    const ggml_tensor * k = op->src[1];
    const ggml_tensor * v = op->src[2];
    const ggml_tensor * mask = op->src[3];
    if (!q || !k || !v || !mask) return false;
    if ((q->type != GGML_TYPE_F32 && q->type != GGML_TYPE_F16) ||
        k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16) return false;
    if (q->ne[0] != ATTN_HD || q->ne[1] != ATTN_NQ || q->ne[2] != ATTN_H || q->ne[3] != 1) return false;
    if (k->ne[0] != ATTN_HD || k->ne[1] > ATTN_KV_MAX || k->ne[2] != ATTN_HKV || k->ne[3] != 1) return false;
    if (v->ne[0] != ATTN_HD || v->ne[1] != k->ne[1] || v->ne[2] != ATTN_HKV || v->ne[3] != 1) return false;
    if (mask->type != GGML_TYPE_F16 || mask->ne[0] != k->ne[1] || mask->ne[3] != 1) return false;
    const float scale = ggml_get_op_params_f32(op, 0);
    if (std::fabs(scale - 0.0625f) > 1e-6f) return false;  // kernel folds 1/16
    // F3/F5: the chain implements plain scaled causal softmax only — reject
    // bias (ALiBi...), logit softcap, unexpected extra sources and mask
    // shape mismatches instead of silently computing the wrong thing.
    if (ggml_get_op_params_f32(op, 1) != 0.0f) return false;   // max_bias
    if (ggml_get_op_params_f32(op, 2) != 0.0f) return false;   // logit_softcap
    if (op->src[4] != nullptr) return false;
    if (mask->ne[1] != q->ne[1] || mask->ne[2] != 1) return false;
    return true;
}

// ---- host softmax row kernels (s4) ---------------------------------------
// The default NPU-FA path computes softmax on the host (the NPU sm swap
// stays gated off: its fixed ~90 ms/FA outside-stage cost nets negative —
// U27 ledger). This is the handler's dominant stage: 49152 rows x <=2048
// bf16 scores ~= 50 M exps + 100 M RNE-narrowing stores per FA — 161.8 ms
// scalar, ~75% of the 215 ms/FA handler (chain +1.7 s per pp2048 vs CPU
// attention). AVX-512 (16-wide, Zen5) / AVX2 row kernels with a scalar
// fallback; exp = range-reduced degree-7 polynomial (|rel err| ~5e-9 —
// three orders below bf16's 2^-8 output quantum, so the final RNE rounding
// dominates: ppl-gated, NOT bit-exact vs the std::exp loop).
// Rows are independent: GGML_AIE_FA_SMPAR=1 runs them OpenMP-parallel
// (default serial — the A/B decides; team size follows OMP_NUM_THREADS,
// which llama sets from -t).

using fa_row_fn = void (*)(uint16_t * r, unsigned nvu, unsigned kv_max);

// exp(x) = 2^k * P(r), k = round(x*log2e), r = x - k*ln2 (|r| <= ln2/2);
// P = Taylor degree 7. x is clamped to >= -87 (exp underflows to 0 there)
// which also keeps k+127 in [1, 127] for the 2^k bit trick.
__attribute__((target("avx2,fma"), always_inline))
static inline __m256 fa_exp256(__m256 x) {
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2   = _mm256_set1_ps(0.6931471805599453f);
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.0f));
    const __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, log2e),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r = _mm256_fnmadd_ps(kf, ln2, x);            // x - k*ln2
    __m256 p = _mm256_set1_ps(1.0f / 5040.0f);                // r^7 / 7!
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0f / 720.0f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0f));
    const __m256i ki = _mm256_cvttps_epi32(kf);
    const __m256i bi = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(bi));
}

__attribute__((target("avx512f,avx512bw,avx512vl,fma"), always_inline))
static inline __m512 fa_exp512(__m512 x) {
    const __m512 log2e = _mm512_set1_ps(1.4426950408889634f);
    const __m512 ln2   = _mm512_set1_ps(0.6931471805599453f);
    x = _mm512_max_ps(x, _mm512_set1_ps(-87.0f));
    const __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e),
                                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 r = _mm512_fnmadd_ps(kf, ln2, x);
    __m512 p = _mm512_set1_ps(1.0f / 5040.0f);
    p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(1.0f / 720.0f));
    p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(1.0f / 120.0f));
    p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(1.0f / 24.0f));
    p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(1.0f / 6.0f));
    p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(1.0f));
    const __m512i ki = _mm512_cvttps_epi32(kf);
    const __m512i bi = _mm512_slli_epi32(_mm512_add_epi32(ki, _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(bi));
}

// bf16 (uint16, top-half float bits) <-> f32 vector loads/stores. The
// store is exactly aie_host::bf16's RNE narrowing: bits + 0x7fff + lsb.
__attribute__((target("avx2"), always_inline))
static inline __m256 fa_bf16_load8(const uint16_t * p) {
    const __m128i w = _mm_loadu_si128((const __m128i *)p);    // 8 x u16
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w), 16));
}
__attribute__((target("avx2"), always_inline))
static inline void fa_bf16_store8(uint16_t * p, __m256 v) {
    const __m256i bits = _mm256_castps_si256(v);
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    const __m256i rnd = _mm256_add_epi32(bits, _mm256_add_epi32(lsb, _mm256_set1_epi32(0x7fff)));
    // dword->word truncate is AVX-512F only (VPMOVWD); the AVX2 form is
    // srli + per-lane packus (same as bf16_host.h's convert_avx2).
    const __m256i upper = _mm256_srli_epi32(rnd, 16);
    _mm_storeu_si128((__m128i *)p,
                     _mm_packus_epi32(_mm256_castsi256_si128(upper),
                                      _mm256_extracti128_si256(upper, 1)));
}
__attribute__((target("avx512f,avx512bw,avx512vl"), always_inline))
static inline __m512 fa_bf16_load16(const uint16_t * p) {
    const __m256i w = _mm256_loadu_si256((const __m256i *)p); // 16 x u16
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(w), 16));
}
__attribute__((target("avx512f,avx512bw,avx512vl"), always_inline))
static inline void fa_bf16_store16(uint16_t * p, __m512 v) {
    const __m512i bits = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
    const __m512i rnd = _mm512_add_epi32(bits, _mm512_add_epi32(lsb, _mm512_set1_epi32(0x7fff)));
    _mm256_storeu_si256((__m256i *)p, _mm512_cvtepi32_epi16(_mm512_srli_epi32(rnd, 16)));
}

__attribute__((target("avx512f,avx512bw,avx512vl,fma")))
static void fa_softmax_row_avx512(uint16_t * r, unsigned nvu, unsigned kv_max) {
    float exps[ATTN_KV_MAX];
    const __m512 scale_v = _mm512_set1_ps(0.0625f);
    __m512 vmax = _mm512_set1_ps(-3.0e38f);
    unsigned c = 0;
    for (; c + 16 <= nvu; c += 16)
        vmax = _mm512_max_ps(vmax, _mm512_mul_ps(fa_bf16_load16(r + c), scale_v));
    float mx = _mm512_reduce_max_ps(vmax);
    for (; c < nvu; ++c) {                       // tail: scalar max
        const float t = bf16_to_f32(r[c]) * 0.0625f;
        if (t > mx) mx = t;
    }
    const __m512 mxv = _mm512_set1_ps(mx);
    __m512 vsum = _mm512_setzero_ps();
    float tsum = 0.0f;
    c = 0;
    for (; c + 16 <= nvu; c += 16) {
        const __m512 t = _mm512_sub_ps(_mm512_mul_ps(fa_bf16_load16(r + c), scale_v), mxv);
        const __m512 e = fa_exp512(t);
        _mm512_storeu_ps(exps + c, e);
        vsum = _mm512_add_ps(vsum, e);
    }
    float sum = _mm512_reduce_add_ps(vsum);
    for (; c < nvu; ++c) {                       // tail: scalar exp
        const float e = std::exp(bf16_to_f32(r[c]) * 0.0625f - mx);
        exps[c] = e;
        tsum += e;
    }
    sum += tsum;
    const float inv = 1.0f / sum;
    const __m512 vinv = _mm512_set1_ps(inv);
    c = 0;
    for (; c + 16 <= nvu; c += 16)
        fa_bf16_store16(r + c, _mm512_mul_ps(_mm512_loadu_ps(exps + c), vinv));
    for (; c < nvu; ++c) r[c] = aie_host::bf16(exps[c] * inv);
    // zero pad: 16 x u16 = 32 bytes (a __m512i store would be 64 bytes and
    // overrun the row — caught by the offline unit test)
    const __m256i z = _mm256_setzero_si256();
    for (; c + 16 <= kv_max; c += 16) _mm256_storeu_si256((__m256i *)(r + c), z);
    for (; c < kv_max; ++c) r[c] = 0;            // pad tail: zero like the scalar path
}

__attribute__((target("avx2,fma")))
static void fa_softmax_row_avx2(uint16_t * r, unsigned nvu, unsigned kv_max) {
    float exps[ATTN_KV_MAX];
    const __m256 scale_v = _mm256_set1_ps(0.0625f);
    __m256 vmax = _mm256_set1_ps(-3.0e38f);
    unsigned c = 0;
    for (; c + 8 <= nvu; c += 8)
        vmax = _mm256_max_ps(vmax, _mm256_mul_ps(fa_bf16_load8(r + c), scale_v));
    float mx;
    {
        __m128 lo = _mm256_castps256_ps128(vmax);
        __m128 hi = _mm256_extractf128_ps(vmax, 1);
        lo = _mm_max_ps(lo, hi);
        lo = _mm_max_ps(lo, _mm_movehl_ps(lo, lo));
        lo = _mm_max_ps(lo, _mm_shuffle_ps(lo, lo, 0x55));
        mx = _mm_cvtss_f32(lo);
    }
    for (; c < nvu; ++c) {
        const float t = bf16_to_f32(r[c]) * 0.0625f;
        if (t > mx) mx = t;
    }
    const __m256 mxv = _mm256_set1_ps(mx);
    __m256 vsum = _mm256_setzero_ps();
    float tsum = 0.0f;
    c = 0;
    for (; c + 8 <= nvu; c += 8) {
        const __m256 t = _mm256_sub_ps(_mm256_mul_ps(fa_bf16_load8(r + c), scale_v), mxv);
        const __m256 e = fa_exp256(t);
        _mm256_storeu_ps(exps + c, e);
        vsum = _mm256_add_ps(vsum, e);
    }
    {
        __m128 lo = _mm256_castps256_ps128(vsum);
        __m128 hi = _mm256_extractf128_ps(vsum, 1);
        lo = _mm_add_ps(lo, hi);
        lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
        lo = _mm_add_ps(lo, _mm_shuffle_ps(lo, lo, 0x55));
        tsum += _mm_cvtss_f32(lo);
    }
    for (; c < nvu; ++c) {
        const float e = std::exp(bf16_to_f32(r[c]) * 0.0625f - mx);
        exps[c] = e;
        tsum += e;
    }
    const float inv = 1.0f / tsum;
    const __m256 vinv = _mm256_set1_ps(inv);
    c = 0;
    for (; c + 8 <= nvu; c += 8)
        fa_bf16_store8(r + c, _mm256_mul_ps(_mm256_loadu_ps(exps + c), vinv));
    for (; c < nvu; ++c) r[c] = aie_host::bf16(exps[c] * inv);
    // zero pad: 8 x u16 = 16 bytes (a __m256i store would be 32 bytes)
    const __m128i z = _mm_setzero_si128();
    for (; c + 8 <= kv_max; c += 8) _mm_storeu_si128((__m128i *)(r + c), z);
    for (; c < kv_max; ++c) r[c] = 0;
}

// Verbatim pre-vectorization semantics — the fallback (and the reference
// the SIMD rows were checked against: same math, different rounding order).
static void fa_softmax_row_scalar(uint16_t * r, unsigned nvu, unsigned kv_max) {
    float exps[ATTN_KV_MAX];
    float mx = -3.0e38f;
    for (unsigned c = 0; c < nvu; ++c) {
        const float t = bf16_to_f32(r[c]) * 0.0625f;
        if (t > mx) mx = t;
    }
    float sum = 0.0f;
    for (unsigned c = 0; c < nvu; ++c) {
        exps[c] = std::exp(bf16_to_f32(r[c]) * 0.0625f - mx);
        sum += exps[c];
    }
    const float inv = 1.0f / sum;
    for (unsigned c = 0; c < kv_max; ++c) {
        const float p = c < nvu ? exps[c] * inv : 0.0f;
        r[c] = aie_host::bf16(p);
    }
}

// Whole-scores host softmax (replaces the inline scalar loop in s4).
static void aie_fa_softmax_host(uint16_t * s, const float * nv_map) {
    static const fa_row_fn fn = [] {
        if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
            __builtin_cpu_supports("avx512vl")) return &fa_softmax_row_avx512;
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
            return &fa_softmax_row_avx2;
        return &fa_softmax_row_scalar;
    }();
    static const bool par = [] {
        const char * e = std::getenv("GGML_AIE_FA_SMPAR");
        return e && std::string(e) == "1";
    }();
    const int rows = ATTN_NQ * ATTN_H;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(par)
#endif
    for (int row = 0; row < rows; ++row) {
        const unsigned nvu = (unsigned) nv_map[row];
        uint16_t * r = s + size_t(row) * ATTN_KV_MAX;
        if (nvu == 0 || nvu > (unsigned) ATTN_KV_MAX) continue;  // pad row: leave
        fn(r, nvu, (unsigned) ATTN_KV_MAX);
    }
}

// Chain: pack -> QK^T (NPU) -> softmax (v3 NPU in place; v0 host fallback) ->
// PV (NPU) -> dst. Synchronous per FA node.
static ggml_status aie_flash_attn(ggml_tensor * node) {
    auto & ctx = aie_ctx();
    auto & a = g_attn;
    if (!aie_attn_init() || !g_attn.ready) return GGML_STATUS_ABORTED;
    const bool dbg = ctx.debug;
    // stage wall-times (ms since previous marker) — v3-swap ROI accounting
    auto _ts = std::chrono::steady_clock::now();
    auto stage = [&](const char * name) {
        auto now = std::chrono::steady_clock::now();
        fprintf(stderr, "[aie-fa] %s +%.2f ms\n", name,
                std::chrono::duration<double, std::milli>(now - _ts).count());
        _ts = now;
    };
    if (dbg) stage("s0-init");
    // one-shot numeric dump of the FIRST FA (GGML_AIE_FA_DUMP=<dir>): inputs,
    // raw QK scores, post-softmax probs, PV out, dst — for stage-by-stage
    // comparison against a numpy reference of llama's CPU-FA semantics.
    const char * ddump = std::getenv("GGML_AIE_FA_DUMP");
    static bool fa_dumped = false;
    auto dump_file = [ddump](const char * name, const void * p, size_t n) {
        if (!ddump) return;
        const std::string path = std::string(ddump) + "/" + name;
        FILE * f = std::fopen(path.c_str(), "wb");
        if (f) { std::fwrite(p, 1, n, f); std::fclose(f); }
        else fprintf(stderr, "[aie-fa] dump open failed: %s\n", path.c_str());
    };
    const ggml_tensor * q = node->src[0];
    const ggml_tensor * k = node->src[1];
    const ggml_tensor * v = node->src[2];
    const ggml_tensor * mask = node->src[3];
    // FA srcs are permuted: k = [HD, NKV, HKV] — the KV length is ne[1]
    const int64_t NKV = k->ne[1];

    // ---- per-token causal prefix length from the additive mask ----
    {
        std::memset(a.map_nv, 0, ATTN_NQ * ATTN_H * 4);
        float * nv_map = (float *) a.map_nv;
        const uint16_t * md = (const uint16_t *) mask->data;
        const int64_t mrow = mask->nb[1] / 2;  // f16 elems per mask row
        bool bad = false;
        for (int t = 0; t < ATTN_NQ && !bad; ++t) {
            unsigned n = 0;
            bool seen_inf = false;
            bool row_ok = true;
            for (unsigned c = 0; c < (unsigned) NKV; ++c) {
                uint16_t bits;
                std::memcpy(&bits, md + size_t(t) * mrow + c, 2);
                // -inf = 0xFC00 ends a valid causal prefix row.
                if (bits == 0xFC00) { seen_inf = true; continue; }
                const float mv = aie_f16_to_f32(bits);
                // F1/F2: every row must be a TRUE prefix (no finite value
                // after the first -inf) and use only 0 as its finite value
                // (ALiBi slopes / biases are unsupported); nv==0 rows are
                // rejected too — a pad or malformed row must fail loudly,
                // never silently poison later rows (the old `break` did).
                if (seen_inf || mv != 0.0f) { row_ok = false; break; }
                ++n;
            }
            if (!row_ok || n == 0) { bad = true; break; }
            for (unsigned h = 0; h < ATTN_H; ++h) nv_map[size_t(t) * ATTN_H + h] = float(n);
        }
        if (bad) {
            GGML_LOG_ERROR("ggml-aie: FA mask rejected — rows must be causal "
                           "prefixes of {0, -inf} with nv >= 1 (F1/F2); aborting\n");
            return GGML_STATUS_ABORTED;
        }
    }
    if (dbg) stage("s1-nv");

    // ---- pack Q / K^T stream / V stream ----
    if (dbg) fprintf(stderr, "[aie-fa] pack: q=%p qsz=%zu k=%p ksz=%zu v=%p vsz=%zu nq=%lld nk=%lld mask=%p msz=%zu\n",
                     (const void *) q->data, ggml_nbytes(q), (const void *) k->data, ggml_nbytes(k),
                     (const void *) v->data, ggml_nbytes(v), (long long) q->ne[1], (long long) k->ne[1],
                     (const void *) mask->data, ggml_nbytes(mask));
    if (dbg) fprintf(stderr, "[aie-fa] q ne=[%lld,%lld,%lld,%lld] nb=[%zu,%zu,%zu,%zu] type=%s\n",
                     (long long) q->ne[0], (long long) q->ne[1], (long long) q->ne[2], (long long) q->ne[3],
                     q->nb[0], q->nb[1], q->nb[2], q->nb[3], ggml_type_name(q->type));
    if (dbg) fprintf(stderr, "[aie-fa] k ne=[%lld,%lld,%lld,%lld] nb=[%zu,%zu,%zu,%zu] type=%s\n",
                     (long long) k->ne[0], (long long) k->ne[1], (long long) k->ne[2], (long long) k->ne[3],
                     k->nb[0], k->nb[1], k->nb[2], k->nb[3], ggml_type_name(k->type));
    aie_pack_q(q, (uint16_t *) a.map_q);
    if (dbg) fprintf(stderr, "[aie-fa] pack_q done\n");
    aie_pack_k_stream(k, (uint8_t *) a.map_kstream, a.tile_scratch);
    if (dbg) fprintf(stderr, "[aie-fa] pack_k done\n");
    if (ddump && !fa_dumped) {
        dump_file("A_packed_bf16.raw", a.map_q, ATTN_Q_BYTES);
        dump_file("B_qk_bfp.raw", a.map_kstream, ATTN_QK_B_BYTES);
    }
    aie_pack_v_stream(v, (uint8_t *) a.map_vstream, a.tile_scratch);
    if (dbg) fprintf(stderr, "[aie-fa] pack_v done\n");
    a.q_packed.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    a.kstream.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    a.vstream.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    if (dbg) stage("s2-pack");

    // ---- QK^T: scores token-major (Nq, H*KV) ----
    xrt::run rq = a.qk.kernel(3u, a.qk.bo_instr, a.qk.instr_count,
                              a.q_packed, a.kstream, a.scores);
    {
        // F8: fail loudly on a non-completed ERT run instead of propagating
        // garbage (same contract as drain_one's state check).
        const auto st_qk = rq.wait();
        if (st_qk != ERT_CMD_STATE_COMPLETED) {
            GGML_LOG_ERROR("ggml-aie: QK run failed (ERT state=%d) — aborting FA\n", (int) st_qk);
            return GGML_STATUS_ABORTED;
        }
    }
    if (dbg) stage("s3-qk");
    if (ddump && !fa_dumped) {
        a.scores.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        dump_file("qk_raw_bf16.raw", a.map_scores, ATTN_SCORES_BYTES);
    }

    // ---- softmax (v3: NPU in place on the scores scratch; no host syncs) ----
    if (a.sm_ready) {
        // only the NPU sm reads the device copy of nv (the host fallback
        // reads a.map_nv directly), so the TO-device sync lives here.
        a.nv.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        // Runtime tensor order of the mc design is (inp, nv, out) → BO slots
        // (3,4,5) = (scores, nv, scores); nv synced to device just above.
        xrt::run rs = a.sm.kernel(3u, a.sm.bo_instr, a.sm.instr_count,
                                  a.scores, a.nv, a.scores);
        if (dbg) stage("s4a-launch");
        const auto st_sm = rs.wait();
        if (st_sm != ERT_CMD_STATE_COMPLETED) {
            GGML_LOG_ERROR("ggml-aie: softmax run failed (ERT state=%d) — aborting FA\n", (int) st_sm);
            return GGML_STATUS_ABORTED;
        }
        if (dbg) stage("s4b-wait");
    } else {
        // v0 host fallback (bucket absent): scores round-trip through host.
        // Vectorized row kernels — see the note above aie_fa_softmax_host.
        a.scores.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        aie_fa_softmax_host((uint16_t *) a.map_scores, (const float *) a.map_nv);
        a.scores.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    if (dbg) stage("s4-softmax");

    // ---- PV: out[Nq, H*256] = probs x Bdiag(V) ----
    xrt::run rp = a.pv.kernel(3u, a.pv.bo_instr, a.pv.instr_count,
                              a.scores, a.vstream, a.out);
    {
        const auto st_pv = rp.wait();
        if (st_pv != ERT_CMD_STATE_COMPLETED) {
            GGML_LOG_ERROR("ggml-aie: PV run failed (ERT state=%d) — aborting FA\n", (int) st_pv);
            return GGML_STATUS_ABORTED;
        }
    }
    a.out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    if (dbg) stage("s5-pv");

    // ---- out (bf16 (Nq, H*256) row-major) -> dst (f32 [HD, H, Nq] planes) ----
    // dst ne = {v->ne[0], q->ne[2], q->ne[1]} = {256, H, Nq}: elem (d, h, t)
    // at (t*H + h)*HD + d — the SAME linear index as the out-BO (t, h) row,
    // so the whole conversion is one linear bf16→f32 expand (exact → bit-
    // identical to the old scalar loop; expand_bo is the MUL_MAT drain path).
    aie_host::expand_bo(static_cast<const uint16_t *>(a.map_out),
                        static_cast<float *>(node->data),
                        size_t(ATTN_NQ) * ATTN_H * ATTN_HD);
    if (dbg) stage("s6-dst");
    if (ddump && !fa_dumped) {
        fa_dumped = true;
        dump_file("q_f32.raw", q->data, ggml_nbytes(q));
        dump_file("k_f16.raw", k->data, ggml_nbytes(k));
        dump_file("v_f16.raw", v->data, ggml_nbytes(v));
        dump_file("mask_f16.raw", mask->data, ggml_nbytes(mask));
        a.scores.sync(XCL_BO_SYNC_BO_FROM_DEVICE);  // sm path leaves probs device-side
        dump_file("probs_bf16.raw", a.map_scores, ATTN_SCORES_BYTES);  // post-softmax (in place)
        dump_file("nv_f32.raw", a.map_nv, size_t(ATTN_NQ) * ATTN_H * 4);
        dump_file("out_bf16.raw", a.map_out, ATTN_OUT_BYTES);
        dump_file("dst_f32.raw", node->data, ggml_nbytes(node));
        fprintf(stderr, "[aie-fa] dumped FA state to %s\n", ddump);
    }
    return GGML_STATUS_SUCCESS;
}

// ===================== U28 GDN chunked handler =====================
// Claims GGML_OP_GATED_DELTA_NET (GDA, S_v=128, H=48, K=1, T%64==0) and runs
// the WY-chunked formulation: per chunk, gemm d1 (KD=128, H*192 blocks) ->
// host solve prep -> solve (2H instances) -> gemm d3 (KD=64, H*96 blocks) ->
// assemble into the op's packed dst (attn plane + appended final state).
// Artifacts: <GGML_AIE_GDN_KERNELS>/{d1,d3,solve}/mm.{xclbin,insts} compiled
// at the fixed geometry (H=48,C=64,d=128,NCOL=1,NBATCH=2).
struct gdn_art { xrt::kernel k; xrt::bo instr; uint32_t ninstr = 0; };
struct gdn_state {
    bool tried = false, ready = false;
    gdn_art d1, d3, solv;
    xrt::bo b_d1a, b_d1b, b_d1c, b_l, b_u, b_w, b_d3a, b_d3b, b_d3c;
    void *m_d1a = nullptr, *m_d1b = nullptr, *m_d1c = nullptr;
    void *m_l = nullptr, *m_u = nullptr, *m_w = nullptr;
    void *m_d3a = nullptr, *m_d3b = nullptr, *m_d3c = nullptr;
    // glue scratch (persistent — geometry-fixed)
    std::vector<uint16_t> pA, pB;
    std::vector<float> c1, c3, lin, gam_all, qk_all, s_host;
    std::vector<uint16_t> uin, wout;
    std::vector<float> qc, kc, vc, gc, bc;  // per-chunk marshaled rows
};
static gdn_state g_gdn;

constexpr int GDN_H = 48, GDN_D = 128, GDN_C = 64, GDN_N1 = GDN_H * 192,
              GDN_N3 = GDN_H * 96, GDN_NSOL = 2 * GDN_H, GDN_DH = GDN_D / 2;

static bool gdn_load_art(const std::string & dir, gdn_art & a) {
    auto & ctx = aie_ctx();
    fprintf(stderr, "[aie-gdn] load %s\n", dir.c_str());
    try {
        auto xclbin = xrt::xclbin(dir + "/mm.xclbin");
        ctx.device.register_xclbin(xclbin);
        xrt::hw_context hctx(ctx.device, xclbin.get_uuid());
        auto ks = xclbin.get_kernels();
        if (ks.empty()) { fprintf(stderr, "[aie-gdn] %s: no kernels\n", dir.c_str()); return false; }
        a.k = xrt::kernel(hctx, ks[0].get_name());
        std::vector<uint32_t> instr;
        FILE * fi = std::fopen((dir + "/mm.insts").c_str(), "rb");
        if (!fi) { fprintf(stderr, "[aie-gdn] %s: no insts\n", dir.c_str()); return false; }
        std::fseek(fi, 0, SEEK_END);
        long sz = std::ftell(fi);
        std::fseek(fi, 0, SEEK_SET);
        if (sz <= 0 || sz % 4) { std::fclose(fi); fprintf(stderr, "[aie-gdn] %s: bad insts size %ld\n", dir.c_str(), sz); return false; }
        instr.resize(sz / 4);
        if (std::fread(instr.data(), 4, instr.size(), fi) != instr.size()) {
            std::fclose(fi); fprintf(stderr, "[aie-gdn] %s: insts read short\n", dir.c_str()); return false;
        }
        std::fclose(fi);
        a.ninstr = instr.size();
        a.instr = xrt::bo(ctx.device, instr.size() * 4, XCL_BO_FLAGS_CACHEABLE,
                          a.k.group_id(1));
        std::memcpy(a.instr.map<void *>(), instr.data(), instr.size() * 4);
        a.instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        return true;
    } catch (const std::exception & e) {
        GGML_LOG_ERROR("ggml-aie: gdn art load failed (%s): %s\n", dir.c_str(), e.what());
        return false;
    }
}

static bool aie_gdn_init() {
    auto & ctx = aie_ctx();
    if (g_gdn.tried) return g_gdn.ready;
    g_gdn.tried = true;
    try {
        std::string root =
            ctx.attn_kernels_dir.empty() ? ctx.q4_kernels_dir + "/attn/gdn"
                                         : ctx.attn_kernels_dir + "/gdn";
        // GGML_AIE_GDN_KERNELS points at the gdn dir directly (d1/ d3/ solve/)
        if (const char * e = std::getenv("GGML_AIE_GDN_KERNELS")) root = e;
        if (!gdn_load_art(root + "/d1", g_gdn.d1)) return false;
        if (!gdn_load_art(root + "/d3", g_gdn.d3)) return false;
        if (!gdn_load_art(root + "/solve", g_gdn.solv)) return false;
        auto bo = [&](size_t bytes, xrt::kernel & k, int gid) {
            return xrt::bo(ctx.device, bytes, XRT_BO_FLAGS_HOST_ONLY, k.group_id(gid));
        };
        const size_t d1ab = (size_t)GDN_N1 * (GDN_D / 8) * 128 * 2;
        const size_t d1c  = (size_t)GDN_N1 * 256 * 4;
        const size_t linb = (size_t)GDN_NSOL * GDN_C * GDN_C * 4;
        const size_t uw   = (size_t)GDN_NSOL * GDN_C * GDN_DH * 2;
        const size_t d3ab = (size_t)GDN_N3 * (GDN_C / 8) * 128 * 2;
        const size_t d3c  = (size_t)GDN_N3 * 256 * 4;
        g_gdn.b_d1a = bo(d1ab, g_gdn.d1.k, 3); g_gdn.m_d1a = g_gdn.b_d1a.map<void *>();
        g_gdn.b_d1b = bo(d1ab, g_gdn.d1.k, 4); g_gdn.m_d1b = g_gdn.b_d1b.map<void *>();
        g_gdn.b_d1c = bo(d1c,  g_gdn.d1.k, 5); g_gdn.m_d1c = g_gdn.b_d1c.map<void *>();
        g_gdn.b_l   = bo(linb, g_gdn.solv.k, 3); g_gdn.m_l = g_gdn.b_l.map<void *>();
        g_gdn.b_u   = bo(uw,   g_gdn.solv.k, 4); g_gdn.m_u = g_gdn.b_u.map<void *>();
        g_gdn.b_w   = bo(uw,   g_gdn.solv.k, 5); g_gdn.m_w = g_gdn.b_w.map<void *>();
        g_gdn.b_d3a = bo(d3ab, g_gdn.d3.k, 3); g_gdn.m_d3a = g_gdn.b_d3a.map<void *>();
        g_gdn.b_d3b = bo(d3ab, g_gdn.d3.k, 4); g_gdn.m_d3b = g_gdn.b_d3b.map<void *>();
        g_gdn.b_d3c = bo(d3c,  g_gdn.d3.k, 5); g_gdn.m_d3c = g_gdn.b_d3c.map<void *>();
        g_gdn.pA.reserve(d1ab / 2); g_gdn.pB.reserve(d1ab / 2);
        g_gdn.c1.resize(d1c / 4); g_gdn.c3.resize(d3c / 4);
        g_gdn.lin.resize(linb / 4);
        g_gdn.uin.resize(uw / 2); g_gdn.wout.resize(uw / 2);
        g_gdn.gam_all.resize((size_t)GDN_H * GDN_C);
        g_gdn.qk_all.resize((size_t)GDN_H * GDN_C * GDN_C);
        g_gdn.s_host.resize((size_t)GDN_H * GDN_D * GDN_D);
        g_gdn.qc.resize((size_t)GDN_H * GDN_C * GDN_D);
        g_gdn.kc.resize((size_t)GDN_H * GDN_C * GDN_D);
        g_gdn.vc.resize((size_t)GDN_H * GDN_C * GDN_D);
        g_gdn.gc.resize((size_t)GDN_H * GDN_C);
        g_gdn.bc.resize((size_t)GDN_H * GDN_C);
        g_gdn.ready = true;
        GGML_LOG_INFO("ggml-aie: GDN chunked kernels ready (%s)\n", root.c_str());
        return true;
    } catch (const std::exception & e) {
        GGML_LOG_ERROR("ggml-aie: GDN init failed: %s\n", e.what());
        return false;
    }
}

static bool aie_gdn_eligible(const ggml_tensor * op) {
    auto & ctx = aie_ctx();
    if (!ctx.gdn_enabled || !g_gdn.ready) return false;
    if (op->op != GGML_OP_GATED_DELTA_NET) return false;
    if (ggml_get_op_params_i32(op, 0) != 1) return false;      // K == 1 only
    const ggml_tensor * q = op->src[0], * k = op->src[1],
                      * v = op->src[2], * gsrc = op->src[3],
                      * beta = op->src[4], * st = op->src[5];
    if (!q || !k || !v || !gsrc || !beta || !st) return false;
    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 ||
        v->type != GGML_TYPE_F32 || gsrc->type != GGML_TYPE_F32 ||
        beta->type != GGML_TYPE_F32 || st->type != GGML_TYPE_F32)
        return false;
    // GDA scalar gate only; fixed geometry; single sequence; chunk grid
    if (gsrc->ne[0] != 1) return false;
    if (beta->ne[0] != 1) return false;
    if (v->ne[0] != GDN_D || v->ne[1] != GDN_H) return false;
    if (q->ne[0] != GDN_D || k->ne[0] != GDN_D) return false;
    if (v->ne[3] != 1) return false;                           // n_seqs == 1
    if (v->ne[2] < GDN_C || v->ne[2] % GDN_C != 0) return false;  // T%64==0, >=64
    return true;
}

static bool gdn_abort_flag = false;
static ggml_status aie_gdn_run(ggml_tensor * node) {
    gdn_abort_flag = false;
    auto & ctx = aie_ctx();
    auto & g = g_gdn;
    const ggml_tensor * q = node->src[0], * k = node->src[1],
                      * v = node->src[2], * gsrc = node->src[3],
                      * beta = node->src[4], * st = node->src[5];
    const int64_t T = v->ne[2];
    const int H = GDN_H, d = GDN_D, C = GDN_C;
    const bool dbg = ctx.debug;
    auto stage0 = std::chrono::steady_clock::now();
    auto stage = [&](const char * nm) {
        if (!dbg) return;
        auto now = std::chrono::steady_clock::now();
        fprintf(stderr, "[aie-gdn] %s +%.2f ms\n", nm,
                std::chrono::duration<double, std::milli>(now - stage0).count());
        stage0 = now;
    };

    // state in (per-head contiguous d*d blocks; n_seqs == 1)
    std::memcpy(g.s_host.data(), st->data, (size_t)H * d * d * 4);

    // row strides (bytes) — q/k/v are contiguous [d, Hq|H, T]; g/beta [1,H,T]
    const size_t nbq0 = q->nb[0], nbq1 = q->nb[1], nbq2 = q->nb[2];
    const size_t nbk0 = k->nb[0], nbk1 = k->nb[1], nbk2 = k->nb[2];
    const size_t nbv0 = v->nb[0], nbv1 = v->nb[1], nbv2 = v->nb[2];
    const size_t nbg1 = gsrc->nb[1], nbg2 = gsrc->nb[2];
    const size_t nbb1 = beta->nb[1], nbb2 = beta->nb[2];
    const int64_t Hq = q->ne[1];

    // device callbacks: gemm dispatches by KD; solve has one program
    gdn_chunked::GemmFn gemm = [&](const uint16_t * A, const uint16_t * B,
                                   float * Cout, int nblk, int kd) {
        if (kd == GDN_D) {
            std::memcpy(g.m_d1a, A, (size_t)GDN_N1 * (GDN_D / 8) * 128 * 2);
            std::memcpy(g.m_d1b, B, (size_t)GDN_N1 * (GDN_D / 8) * 128 * 2);
            g.b_d1a.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            g.b_d1b.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            xrt::run r = g.d1.k(3u, g.d1.instr, g.d1.ninstr, g.b_d1a, g.b_d1b, g.b_d1c);
            if (r.wait() != ERT_CMD_STATE_COMPLETED) gdn_abort_flag = true;
            g.b_d1c.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            std::memcpy(Cout, g.m_d1c, (size_t)GDN_N1 * 256 * 4);
        } else {
            std::memcpy(g.m_d3a, A, (size_t)GDN_N3 * (GDN_C / 8) * 128 * 2);
            std::memcpy(g.m_d3b, B, (size_t)GDN_N3 * (GDN_C / 8) * 128 * 2);
            g.b_d3a.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            g.b_d3b.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            xrt::run r = g.d3.k(3u, g.d3.instr, g.d3.ninstr, g.b_d3a, g.b_d3b, g.b_d3c);
            if (r.wait() != ERT_CMD_STATE_COMPLETED) gdn_abort_flag = true;
            g.b_d3c.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            std::memcpy(Cout, g.m_d3c, (size_t)GDN_N3 * 256 * 4);
        }
    };
    gdn_chunked::SolveFn solve = [&](const float * L, const uint16_t * U,
                                     uint16_t * W, int nsol) {
        std::memcpy(g.m_l, L, (size_t)nsol * C * C * 4);
        std::memcpy(g.m_u, U, (size_t)nsol * C * (d / 2) * 2);
        g.b_l.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        g.b_u.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        xrt::run r = g.solv.k(3u, g.solv.instr, g.solv.ninstr, g.b_l, g.b_u, g.b_w);
        if (r.wait() != ERT_CMD_STATE_COMPLETED) gdn_abort_flag = true;
        g.b_w.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        std::memcpy(W, g.m_w, (size_t)nsol * C * (d / 2) * 2);
    };

    // per-chunk loop
    float * dst = (float *)node->data;
    const int64_t attn_elems = (int64_t)d * H * T;
    const bool dbg2 = dbg;
    for (int64_t t0 = 0; t0 < T; t0 += C) {
        // marshal rows [H][C][d] + g/beta [H][C]
        const uint8_t * qp = (const uint8_t *)q->data;
        const uint8_t * kp = (const uint8_t *)k->data;
        const uint8_t * vp = (const uint8_t *)v->data;
        for (int h = 0; h < H; ++h) {
            const int64_t hq = h % Hq;
            for (int64_t t = 0; t < C; ++t) {
                const int64_t tt = t0 + t;
                std::memcpy(g.qc.data() + ((size_t)h * C + t) * d,
                            qp + hq * nbq1 + tt * nbq2, d * 4);
                std::memcpy(g.kc.data() + ((size_t)h * C + t) * d,
                            kp + (h % (int64_t)k->ne[1]) * nbk1 + tt * nbk2, d * 4);
                std::memcpy(g.vc.data() + ((size_t)h * C + t) * d,
                            vp + h * nbv1 + tt * nbv2, d * 4);
                g.gc[(size_t)h * C + t] =
                    *(const float *)((const char *)gsrc->data + h * nbg1 + tt * nbg2);
                g.bc[(size_t)h * C + t] =
                    *(const float *)((const char *)beta->data + h * nbb1 + tt * nbb2);
            }
        }
        if (t0 == 0) stage("s0-marshal0");
        if (t0 == 0 && dbg) {
            float gmin = 1e30f, gmax = -1e30f, bmin = 1e30f, bmax = -1e30f;
            for (size_t i = 0; i < g.gc.size(); ++i) {
                gmin = gmin < g.gc[i] ? gmin : g.gc[i];
                gmax = gmax > g.gc[i] ? gmax : g.gc[i];
            }
            for (size_t i = 0; i < g.bc.size(); ++i) {
                bmin = bmin < g.bc[i] ? bmin : g.bc[i];
                bmax = bmax > g.bc[i] ? bmax : g.bc[i];
            }
            float smin = 1e30f, smax = -1e30f;
            for (size_t i = 0; i < g.s_host.size(); ++i) {
                smin = smin < g.s_host[i] ? smin : g.s_host[i];
                smax = smax > g.s_host[i] ? smax : g.s_host[i];
            }
            fprintf(stderr, "[aie-gdn] dbg g[%g,%g] beta[%g,%g] state[%g,%g]\n",
                    gmin, gmax, bmin, bmax, smin, smax);
        }
        // chunk step (batched H) — writes per-chunk attn + next state
        std::vector<float> attn_c((size_t)H * C * d);
        gdn_chunked::chunk_step_batched(
            H, g.s_host.data(), g.qc.data(), g.kc.data(), g.vc.data(),
            g.gc.data(), g.bc.data(), attn_c.data(), g.s_host.data(),
            gemm, solve, g.pA, g.pB, g.c1, g.c3, g.lin, g.uin, g.wout,
            g.gam_all, g.qk_all);
        if (dbg2) stage("s1-chunkstep");
        if (dbg2) {
            size_t bad = 0; float amax = 0;
            for (size_t i = 0; i < attn_c.size(); ++i) {
                if (!std::isfinite(attn_c[i])) ++bad;
                else amax = std::max(amax, std::fabs(attn_c[i]));
            }
            size_t sbad = 0;
            for (size_t i = 0; i < g.s_host.size(); ++i)
                if (!std::isfinite(g.s_host[i])) ++sbad;
            fprintf(stderr, "[aie-gdn] dbg chunk %lld attn_nonfinite=%zu amax=%g state_nonfinite=%zu\n",
                    (long long)t0, bad, amax, sbad);
            // which heads are poisoned?
            {
                int first_attn_h = -1, first_state_h = -1;
                for (int h = 0; h < GDN_H && first_attn_h < 0; ++h)
                    for (int i = 0; i < GDN_C * GDN_D; ++i)
                        if (!std::isfinite(attn_c[(size_t)h * GDN_C * GDN_D + i])) { first_attn_h = h; break; }
                for (int h = 0; h < GDN_H && first_state_h < 0; ++h)
                    for (int i = 0; i < GDN_D * GDN_D; ++i)
                        if (!std::isfinite(g.s_host[(size_t)h * GDN_D * GDN_D + i])) { first_state_h = h; break; }
                int c1_bad = 0, c3_bad = 0;
                for (size_t i = 0; i < g.c1.size(); ++i) if (!std::isfinite(g.c1[i])) ++c1_bad;
                for (size_t i = 0; i < g.c3.size(); ++i) if (!std::isfinite(g.c3[i])) ++c3_bad;
                fprintf(stderr, "[aie-gdn] dbg first_bad attn_head=%d state_head=%d c1_nonfinite=%d c3_nonfinite=%d\n",
                        first_attn_h, first_state_h, c1_bad, c3_bad);
                float gam_min = 1e30f, gam_max = -1e30f;
                for (size_t i = 0; i < g.gam_all.size(); ++i) {
                    gam_min = gam_min < g.gam_all[i] ? gam_min : g.gam_all[i];
                    gam_max = gam_max > g.gam_all[i] ? gam_max : g.gam_all[i];
                }
                int gam_nonpos = 0;
                for (size_t i = 0; i < g.gam_all.size(); ++i)
                    if (!(g.gam_all[i] > 0.0f)) ++gam_nonpos;
                fprintf(stderr, "[aie-gdn] dbg gam_all min=%g max=%g nonpos=%d\n",
                        gam_min, gam_max, gam_nonpos);
            }
        }
        // scatter attn into dst rows: dst[(t*H + h)*d + j]
        for (int h = 0; h < H; ++h)
            for (int64_t t = 0; t < C; ++t) {
                std::memcpy(dst + ((t0 + t) * H + h) * d,
                            attn_c.data() + ((size_t)h * C + t) * d, d * 4);
            }
        if (dbg2) stage("s2-scatter");
    }
    // final state plane: dst + attn_elems, per-head contiguous blocks
    std::memcpy(dst + attn_elems, g.s_host.data(), (size_t)H * d * d * 4);
    if (dbg2) stage("s3-state");
    return gdn_abort_flag ? GGML_STATUS_ABORTED : GGML_STATUS_SUCCESS;
}

// f32 <-> bf16 (round-to-nearest-even on the top 16 bits) — the NPU kernel's
// A/C format; ggml_cpu_fp32_to_fp16 is IEEE fp16, a DIFFERENT format.
static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

} // namespace


struct aie_backend_context {
    ggml_abort_callback abort_callback = nullptr;
    void * abort_data = nullptr;
};

static void ggml_backend_aie_set_abort_callback(ggml_backend_t backend, ggml_abort_callback callback, void * data) {
    std::lock_guard<std::mutex> lock(aie_ctx().execution_mtx);
    auto * context = static_cast<aie_backend_context *>(backend->context);
    context->abort_callback = callback;
    context->abort_data = data;
}

static const char * ggml_backend_aie_get_name(ggml_backend_t backend) {
    return "AIE2P";
    GGML_UNUSED(backend);
}

static void ggml_backend_aie_free(ggml_backend_t backend) {
    auto & ctx = aie_ctx();
    std::lock_guard<std::mutex> execution(ctx.execution_mtx);
    std::lock_guard<std::mutex> lock(ctx.mtx);
    ctx.weight_bos.clear();
    ctx.corpus_keys.clear();
    ctx.weight_cache_bytes = 0;
    ctx.kernels.clear();
    ctx.captured_shapes.clear();
    delete static_cast<aie_backend_context *>(backend->context);
    delete backend;
}

static bool aie_mul_mat_eligible(const struct ggml_tensor * op);

// One launched-but-not-yet-drained MUL_MAT (async double-buffer pipeline).
// The weight lease (weight_entry::in_flight) and the kernel's slot stay
// reserved until this record is drained.
struct pending_run {
    xrt::run run;
    kernel_entry * ke = nullptr;
    int slot = 0;
    ggml_tensor * dst = nullptr;
    const ggml_tensor * src0 = nullptr;
    int64_t K = 0, M = 0, Nr = 0;
    int64_t M_k = 0;   // kernel-side features (== M unless padded container, U34)
    int N = 0;
    weight_format format = weight_format::bfp;
    bool fp32_c = false;
    size_t c_bpe = 0;
    aie_context::weight_entry * wb = nullptr;
    weight_stage_profile wp;
    std::chrono::steady_clock::time_point t_op_start{}, t0{}, t1{}, t2{};
    double a_convert_ms = 0, a_copy_ms = 0, a_direct_ms = 0;
};

// Releases an in_flight weight lease unless ownership moved to a pending_run.
struct weight_guard {
    aie_context::weight_entry * wb;
    ~weight_guard() {
        if (!wb) return;
        std::lock_guard<std::mutex> lock(aie_ctx().mtx);
        --wb->in_flight;
    }
    void transfer() { wb = nullptr; }
};

static enum ggml_status ggml_backend_aie_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    auto * backend_ctx = static_cast<aie_backend_context *>(backend->context);
    static const int trace_sched = std::getenv("GGML_AIE_TRACE_SCHED") != nullptr;
    // in-flight abort test hook (GGML_AIE_TEST_ABORT_DELAY_US): parsed once at
    // first drain — the fault suite sets the env before launch, same contract
    // as the trace_sched hoist. -1 = hook absent.
    static const long abort_delay_us = []() -> long {
        const char * v = std::getenv("GGML_AIE_TEST_ABORT_DELAY_US");
        if (!v) return -1;
        char * end = nullptr;
        const long d = std::strtol(v, &end, 10);
        if (end == v || *end || d < 0 || d > 1000000) {
            throw std::runtime_error("invalid GGML_AIE_TEST_ABORT_DELAY_US");
        }
        return d;
    }();
    if (trace_sched) {
        fprintf(stderr, "[aie-sched] graph_compute entered, nodes=%d\n", cgraph->n_nodes);
        for (int i = 0; i < cgraph->n_nodes; i++) {
            const ggml_tensor * n = cgraph->nodes[i];
            fprintf(stderr, "[aie-graph] node[%d]=%s op=%s\n", i,
                    n->name[0] ? n->name : "-", ggml_op_name(n->op));
        }
    }
    if (!aie_enabled()) return GGML_STATUS_ABORTED;
    auto & ctx = aie_ctx();
    if (!ctx.ok) return GGML_STATUS_ABORTED;
    std::lock_guard<std::mutex> execution(ctx.execution_mtx);
    static thread_local std::vector<uint16_t> stage_a, stage_c;

    // Async double-buffered execution (GGML_AIE_ASYNC=0 → legacy synchronous
    // tail). Forced synchronous while the in-flight abort test hook is armed
    // so the fault suite keeps its original launch→delay→abort sequencing.
    const bool use_async = ctx.async && abort_delay_us < 0;

    try {
    // --- pipeline state: drained by drain_guard on EVERY exit path ---------
    std::vector<pending_run> pending;
    bool drain_failed = false;
    bool cancelled = false;
    std::vector<std::string> failed_keys;

    // Finish a COMPLETED run: device→host sync, C→dst copy, diagnostics.
    // t0..t2 were captured at launch; t3/t4/done are taken here, so run_ms
    // includes any time the run spent queued (drain-relative accounting).
    auto finish_run = [&](pending_run & p) {
        const auto t3 = std::chrono::steady_clock::now();
        p.ke->bo_c[p.slot].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        const auto t4 = std::chrono::steady_clock::now();
        if (ctx.debug) {
            fprintf(stderr, "[aie-fp] C M=%ld N=%d sz=%zu fnv=%016llx\n",
                    (long)p.M, p.N, size_t(p.N) * p.M * p.c_bpe,
                    (unsigned long long) fnv1a(p.ke->map_c[p.slot], size_t(p.N) * p.M * p.c_bpe));
            fprintf(stderr, "[aie-timing] stage(A+B)=%.1f sync=%.1f kernel=%.1f csync=%.1f ms\n",
                    std::chrono::duration<double,std::milli>(p.t1 - p.t0).count(),
                    std::chrono::duration<double,std::milli>(p.t2 - p.t1).count(),
                    std::chrono::duration<double,std::milli>(t3 - p.t2).count(),
                    std::chrono::duration<double,std::milli>(t4 - t3).count());
        }
        if (std::getenv("AIE_DUMP")) {
            FILE * fc = std::fopen((std::string(std::getenv("AIE_DUMP")) + "/raw_c.bin").c_str(), "wb");
            if (fc) { std::fwrite(p.ke->map_c[p.slot], p.c_bpe, size_t(p.N) * p.M, fc); std::fclose(fc); }
        }
        // dst (M,Nr) row-major f32 from C_d (N,M). Padded-feature kernels
        // (lm_head class: kernel M_k = round-up-1024 of M, extra weight
        // columns zero-filled → extra outputs exact zeros) write M_k columns
        // per row — copy row by row and drop the zero tail (U34). Both strides
        // stay 64-byte aligned for these shapes so the AVX-512 NT expand
        // path engages per row.
        if (p.M_k != p.M) {
            if (p.fp32_c) {
                const uint8_t * c = static_cast<const uint8_t *>(p.ke->map_c[p.slot]);
                for (int64_t t = 0; t < p.Nr; ++t)
                    std::memcpy(static_cast<float *>(p.dst->data) + t * p.M,
                                c + size_t(t) * p.M_k * 4, size_t(p.M) * 4);
            } else {
                const uint16_t * c = static_cast<const uint16_t *>(p.ke->map_c[p.slot]);
                for (int64_t t = 0; t < p.Nr; ++t)
                    aie_host::expand_bo(c + size_t(t) * p.M_k,
                                        static_cast<float *>(p.dst->data) + t * p.M,
                                        size_t(p.M));
            }
        } else if (p.fp32_c) {
            if (ctx.stream_host_io) aie_host::copy_bo(p.ke->map_c[p.slot], p.dst->data, size_t(p.Nr) * p.M * sizeof(float), true);
            else std::memcpy(p.dst->data, p.ke->map_c[p.slot], size_t(p.Nr) * p.M * sizeof(float));
        } else {
            if (ctx.stream_host_io) aie_host::expand_bo(static_cast<const uint16_t *>(p.ke->map_c[p.slot]), static_cast<float *>(p.dst->data), size_t(p.Nr) * p.M);
            else {
                // Single-pass expand straight from the C BO. The previous
                // stage round-trip (memcpy BO→stage_c, expand stage→dst) cost
                // a full extra pass over the output (9.6 GB R+W per pp2048
                // with BF16_DEEP; output_ms 1.9-2.2 s on the critical path —
                // U33). expand_bo falls back to the staged semantics when the
                // BO mapping is misaligned.
                aie_host::expand_bo(static_cast<const uint16_t *>(p.ke->map_c[p.slot]),
                                    static_cast<float *>(p.dst->data), size_t(p.Nr) * p.M);
            }
        }
        if (ctx.route_trace && ctx.routed_weights.insert(p.src0->name).second) {
            std::fprintf(stderr, "[aie-route] weight=%s type=%s format=%s K=%ld features=%ld tokens=%ld bucket=%d\n",
                p.src0->name, ggml_type_name(p.src0->type), format_name(p.format), (long)p.K, (long)p.M, (long)p.Nr, p.N);
        }
        if (ctx.profile) {
            const auto done = std::chrono::steady_clock::now();
            auto ms = [](auto end, auto start) { return std::chrono::duration<double, std::milli>(end-start).count(); };
            std::fprintf(stderr, "[aie-profile] weight=%s type=%s format=%s K=%ld features=%ld tokens=%ld bucket=%d setup_ms=%.6f stage_ms=%.6f async_ms=%.6f run_ms=%.6f csync_ms=%.6f output_ms=%.6f total_ms=%.6f resident_bytes=%zu owner=%llu buffer=%s a_convert_ms=%.6f a_copy_ms=%.6f a_direct_ms=%.6f weight_cache_hit=%d weight_corpus_hit=%d weight_key_index_hit=%d weight_corpus_checksum_index_hit=%d weight_key_index_updated=%d weight_key_ms=%.6f weight_lookup_ms=%.6f weight_evict_ms=%.6f weight_corpus_read_ms=%.6f weight_pack_ms=%.6f weight_corpus_write_ms=%.6f weight_bo_alloc_map_ms=%.6f weight_bo_copy_ms=%.6f weight_bo_sync_ms=%.6f\n",
                p.src0->name, ggml_type_name(p.src0->type), format_name(p.format), (long)p.K, (long)p.M, (long)p.Nr, p.N,
                ms(p.t0, p.t_op_start), ms(p.t1, p.t0), ms(p.t2, p.t1), ms(t3, p.t2), ms(t4, t3), ms(done, t4), ms(done, p.t_op_start), ctx.weight_cache_bytes, (unsigned long long)p.wb->owner, p.src0->buffer ? ggml_backend_buffer_name(p.src0->buffer) : "none",
                p.a_convert_ms, p.a_copy_ms, p.a_direct_ms, p.wp.cache_hit, p.wp.corpus_hit,
                p.wp.key_index_hit, p.wp.corpus_checksum_index_hit,
                p.wp.key_index_updated,
                p.wp.key_ms, p.wp.lookup_ms, p.wp.evict_ms, p.wp.corpus_read_ms,
                p.wp.pack_ms, p.wp.corpus_write_ms, p.wp.bo_alloc_map_ms,
                p.wp.bo_copy_ms, p.wp.bo_sync_ms);
        }
    };

    // Wait for one launched run and retire it. Never throws: failures fold
    // into drain_failed so every exit path can still drain safely.
    auto drain_one = [&](pending_run & p) {
        try {
            auto state = ERT_CMD_STATE_TIMEOUT;
            if (abort_delay_us >= 0) {
                if (abort_delay_us) usleep(static_cast<useconds_t>(abort_delay_us));
                state = p.run.abort();
                if (state != ERT_CMD_STATE_ABORT) {
                    throw std::runtime_error("in-flight XRT abort returned state=" + std::to_string(int(state)));
                }
                if (setenv("GGML_AIE_TEST_ABORT_RETURNED", "1", 1) != 0) {
                    throw std::runtime_error("cannot record in-flight XRT abort result");
                }
                GGML_LOG_INFO("ggml-aie: in-flight test abort returned ERT_CMD_STATE_ABORT after %ld us\n", abort_delay_us);
            } else {
                state = p.run.wait();
            }
            if (state != ERT_CMD_STATE_COMPLETED) {
                drain_failed = true;
                failed_keys.push_back(aie_context::key(p.N, int(p.K), int(p.M_k), p.format));
            } else if (backend_ctx->abort_callback && backend_ctx->abort_callback(backend_ctx->abort_data)) {
                GGML_LOG_INFO("ggml-aie: cancel requested after completed device run\n");
                cancelled = true;
            } else {
                finish_run(p);
            }
        } catch (const std::exception & e) {
            drain_failed = true;
            GGML_LOG_ERROR("ggml-aie: drain failed: %s\n", e.what());
        }
        // release the weight lease and the slot bookkeeping on every path
        { std::lock_guard<std::mutex> lock(ctx.mtx); --p.wb->in_flight; }
        --p.ke->pending;
    };

    std::function<void()> drain_all = [&]() {
        // FIFO (launch order), NOT LIFO: draining the LAST launch first makes
        // its run.wait() absorb the ENTIRE remaining device time, after which
        // every earlier op's wait returns instantly and its csync+output copy
        // runs fully serial with the device (measured: drain == device +
        // Σ(csync+output) exactly, ~1.6-2.2 s/pass on the critical path).
        // Launch order returns each wait as soon as that op finishes, so the
        // copies shadow the device's remaining ops instead (U33: FIFO drain).
        // The in-flight abort test (abort_delay_us >= 0) keeps LIFO: it needs
        // the most-recent launch, the op still likely in flight, to abort.
        if (abort_delay_us >= 0) {
            while (!pending.empty()) { drain_one(pending.back()); pending.pop_back(); }
        } else {
            for (size_t i = 0; i < pending.size(); ++i) drain_one(pending[i]);
            pending.clear();
        }
        if (!failed_keys.empty()) {
            std::lock_guard<std::mutex> lock(ctx.mtx);
            for (const auto & key : failed_keys) ctx.kernels.erase(key);
            failed_keys.clear();
        }
    };
    struct drain_guard_t {
        std::function<void()> & f;
        ~drain_guard_t() noexcept { try { f(); } catch (...) {} }
    } drain_guard{drain_all};

    // ggml may alias storage across non-overlapping tensor live ranges, so a
    // pending dst write must drain before a later op reads OR writes that range.
    auto overlaps = [](const void * a, size_t an, const void * b, size_t bn) {
        const char * ap = (const char *) a;
        const char * bp = (const char *) b;
        return ap < bp + bn && bp < ap + an;
    };

    // sm-paradox probe (GGML_AIE_FA_PROBE, or GGML_AIE_DEBUG): split wall,
    // inter-split gap (prev AIE split exit → this entry — spans the CPU
    // splits + sched work between them), FA handler wall, FA-exit→next-node
    // gap, first mulmat dispatch after an FA. Statics persist across splits;
    // every print is probe-gated → zero effect on clean wall runs.
    static std::chrono::steady_clock::time_point s_last_split_exit{};
    static bool s_have_split_exit = false;
    static int s_fa_n = 0;
    static int s_fad_n = 0;
    const bool probe = ctx.debug || ctx.probe;
    if (probe && s_have_split_exit)
        fprintf(stderr, "[aie-probe] +%.3f split-gap +%.2f ms\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(),
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - s_last_split_exit).count());
    const auto _g_t0 = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point _t_after_fa{};
    bool _after_fa = false;
    bool _mm_after_fa = false;
    bool _split_has_fa = false;

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        if (node->op == GGML_OP_GATED_DELTA_NET) {
            if (!aie_gdn_eligible(node)) return GGML_STATUS_ABORTED;
            for (size_t j = 0; j < pending.size(); ) {
                pending_run & q = pending[j];
                const size_t q_write = size_t(q.Nr) * q.M * sizeof(float);
                bool hit = overlaps(q.dst->data, q_write, node->data, ggml_nbytes(node));
                for (int si = 0; si < 6 && !hit; ++si) {
                    const ggml_tensor * src = node->src[si];
                    if (src && src->data)
                        hit = overlaps(q.dst->data, q_write, src->data, ggml_nbytes(src));
                }
                if (hit) { drain_one(pending[j]); pending.erase(pending.begin() + j); }
                else ++j;
            }
            if (drain_failed || cancelled) return GGML_STATUS_ABORTED;
            if (backend_ctx->abort_callback && backend_ctx->abort_callback(backend_ctx->abort_data)) return GGML_STATUS_ABORTED;
            const ggml_status gst = aie_gdn_run(node);
            if (gst != GGML_STATUS_SUCCESS) return gst;
            continue;
        }
        if (node->op == GGML_OP_FLASH_ATTN_EXT) {
            if (!aie_fa_eligible(node)) return GGML_STATUS_ABORTED;
            if (_after_fa && probe) {
                fprintf(stderr, "[aie-probe] +%.3f gap-next +%.2f ms (op=FA)\n",
                        std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(),
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - _t_after_fa).count());
                _after_fa = false;
            }
            // certification grep line — opt-in now (GGML_AIE_FA_TRACE=1 or
            // GGML_AIE_DEBUG=1), it was unconditional stderr noise per FA.
            static const bool fa_trace = std::getenv("GGML_AIE_FA_TRACE") != nullptr;
            if (ctx.debug || fa_trace) fprintf(stderr, "[aie-fa] executing FA\n");
            // q/k/v may be outputs of pending async MUL_MAT runs — the
            // handler packs from host memory, so those must be drained. Drain
            // ONLY the conflicting pendings (dst overlaps an FA input or the
            // FA output); a full drain_all() here would reset the matmul
            // async pipeline around every FA node.
            const auto _fd_t0 = std::chrono::steady_clock::now();
            for (size_t j = 0; j < pending.size(); ) {
                pending_run & q = pending[j];
                const size_t q_write = size_t(q.Nr) * q.M * sizeof(float);
                bool hit = overlaps(q.dst->data, q_write, node->data, ggml_nbytes(node));
                for (int si = 0; si < 4 && !hit; ++si) {
                    const ggml_tensor * src = node->src[si];
                    if (src && src->data)
                        hit = overlaps(q.dst->data, q_write, src->data, ggml_nbytes(src));
                }
                if (hit) { drain_one(pending[j]); pending.erase(pending.begin() + j); }
                else ++j;
            }
            if (probe)
                fprintf(stderr, "[aie-probe] fa-drain +%.2f ms #%d\n",
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - _fd_t0).count(),
                        ++s_fad_n);
            if (drain_failed || cancelled) return GGML_STATUS_ABORTED;
            if (backend_ctx->abort_callback && backend_ctx->abort_callback(backend_ctx->abort_data)) return GGML_STATUS_ABORTED;
            if (ctx.debug) fprintf(stderr, "[aie-fa] pre-handler\n");
            const auto _h_t0 = std::chrono::steady_clock::now();
            const ggml_status st = aie_flash_attn(node);
            if (probe)
                fprintf(stderr, "[aie-probe] +%.3f handler +%.2f ms #%d\n",
                        std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(),
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - _h_t0).count(),
                        ++s_fa_n);
            if (ctx.debug) fprintf(stderr, "[aie-fa] post-handler st=%d\n", (int) st);
            if (st != GGML_STATUS_SUCCESS) return st;
            _t_after_fa = std::chrono::steady_clock::now();
            _after_fa = true;
            _split_has_fa = true;
            continue;
        }
        if (node->op != GGML_OP_MUL_MAT) continue;
        const auto op_start = std::chrono::steady_clock::now();
        if (_after_fa && probe) {
            fprintf(stderr, "[aie-probe] +%.3f gap-next +%.2f ms (op=MUL_MAT)\n",
                    std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(),
                    std::chrono::duration<double, std::milli>(op_start - _t_after_fa).count());
            _after_fa = false;
            _mm_after_fa = true;
        }
        if (backend_ctx->abort_callback && backend_ctx->abort_callback(backend_ctx->abort_data)) return GGML_STATUS_ABORTED;
        if (!aie_mul_mat_eligible(node)) return GGML_STATUS_ABORTED;
        ggml_tensor * src0 = node->src[0];   // W (M,K)
        ggml_tensor * src1 = node->src[1];   // X (K,N_tok) f32
        ggml_tensor * dst  = node;

        // ggml MUL_MAT: ne[0] = reduction dim (K), ne[1] = output features (M)
        const int64_t M = src0->ne[1];
        const int64_t K = src0->ne[0];
        const int64_t Nr = src1->ne[1];
        const int N = bucket_n(src0, int(Nr));
        if (ctx.debug)
            fprintf(stderr, "[aie-dbg] MUL_MAT M=%ld K=%ld Nr=%ld -> bucket N=%d\n",
                    (long)M, (long)K, (long)Nr, N);
        if (N < 0) return GGML_STATUS_ABORTED;

        // transposed-product orientation: design-M = token bucket, design-N = M_out
        const weight_format format = select_format(src0, N);
        const bool fp32_c = is_fp32_c_format(format);
        const size_t c_bpe = fp32_c ? 4 : 2;
        // Padded-feature container (U34): M has no exact bucket (N ≡ 512 mod
        // 1024) but round-up(M) does — the kernel computes M_k columns, the
        // tail (zero weight columns) is dropped by the strided dst copy.
        const int64_t M_k = kernel_features_for(N, int(K), int(M), format);
        if (M_k < 0) return GGML_STATUS_ABORTED;
        kernel_entry * ke = get_kernel(N, int(K), int(M_k), format);
        if (ctx.debug)
            fprintf(stderr, "[aie-dbg] kernel=%p\n", (void *)ke);
        if (!ke) return GGML_STATUS_ABORTED;

        // --- async pipeline: pick a slot, free it, honor dependencies ------
        // ggml may alias storage across non-overlapping tensor live ranges, so
        // a pending dst write must drain before a later op reads (src0/src1)
        // or writes (dst) that byte range. Slot reuse drains first.
        ke->last_slot = (ke->last_slot + 1) % aie_ctx().pipeline_depth;
        const int slot = ke->last_slot;
        const auto _md_t0 = std::chrono::steady_clock::now();
        for (size_t j = 0; j < pending.size(); ) {
            pending_run & q = pending[j];
            const size_t q_write = size_t(q.Nr) * q.M * sizeof(float);
            const bool hit =
                (q.ke == ke && q.slot == slot) ||
                overlaps(q.dst->data, q_write, src1->data, size_t(Nr) * K * sizeof(float)) ||
                overlaps(q.dst->data, q_write, src0->data, ggml_nbytes(src0)) ||
                overlaps(q.dst->data, q_write, dst->data,  size_t(Nr) * M * sizeof(float));
            if (hit) { drain_one(pending[j]); pending.erase(pending.begin() + j); }
            else ++j;
        }
        if (probe) {
            const double _md_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - _md_t0).count();
            if (_md_ms >= 0.05)
                fprintf(stderr, "[aie-probe] mm-drain +%.2f ms\n", _md_ms);
        }
        if (drain_failed || cancelled) return GGML_STATUS_ABORTED;

        // Diagnostic only: retain the first full-K real activation/weight pair
        // for each Q4 shape. Padding is explicit zero, matching the launch.
        if (!ctx.capture_dir.empty() && src0->type == GGML_TYPE_Q4_K) {
            const std::string shape = "M" + std::to_string(N) + "_K" + std::to_string(K) + "_N" + std::to_string(M);
            if (!ctx.captured_shapes.count(shape)) {
                std::error_code error;
                std::filesystem::create_directories(ctx.capture_dir, error);
                std::vector<float> activation(size_t(N) * K, 0.0f);
                std::memcpy(activation.data(), src1->data, size_t(Nr) * K * sizeof(float));
                const auto base = std::filesystem::path(ctx.capture_dir) / shape;
                std::ofstream af(base.string() + ".A.f32", std::ios::binary);
                std::ofstream wf(base.string() + ".W.q4", std::ios::binary);
                af.write(reinterpret_cast<const char *>(activation.data()), activation.size() * sizeof(float));
                wf.write(reinterpret_cast<const char *>(src0->data), ggml_nbytes(src0));
                std::ofstream mf(base.string() + ".meta", std::ios::binary);
                mf << N << ' ' << K << ' ' << M << ' ' << Nr << '\n' << src0->name << '\n';
                if (af && wf && mf && !error) {
                    ctx.captured_shapes[shape] = true;
                    GGML_LOG_INFO("ggml-aie: captured real inputs %s\n", shape.c_str());
                } else {
                    GGML_LOG_ERROR("ggml-aie: diagnostic capture failed for %s\n", shape.c_str());
                }
            }
        }

        auto _t0 = std::chrono::steady_clock::now();
        double a_convert_ms = 0;
        double a_copy_ms = 0;
        double a_direct_ms = 0;
        // A_d = X^T (N,K) bf16, zero-padded rows beyond Nr — stage in local
        // memory (scalar stores into the WC-mapped BO are ~100x slower)
        {
            if (ctx.direct_a) {
                const auto a0 = ctx.profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                aie_host::convert_bo(static_cast<const float *>(src1->data), static_cast<uint16_t *>(ke->map_a[slot]), size_t(Nr) * K, size_t(N) * K);
                if (ctx.profile) a_direct_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a0).count();
            } else {
                stage_a.resize(size_t(N) * K);
                std::memset(stage_a.data(), 0, stage_a.size() * 2);
                const float * x = (const float *) src1->data;
                auto _a0 = ctx.profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                aie_host::convert(x, stage_a.data(), size_t(Nr) * K);
                auto _a1 = ctx.profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (ctx.profile) a_convert_ms = std::chrono::duration<double, std::milli>(_a1 - _a0).count();
                if (ctx.stream_host_io) aie_host::copy_bo(stage_a.data(), ke->map_a[slot], stage_a.size() * 2, false);
                else std::memcpy(ke->map_a[slot], stage_a.data(), stage_a.size() * 2);
                auto _a2 = ctx.profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (ctx.profile) a_copy_ms = std::chrono::duration<double, std::milli>(_a2 - _a1).count();
                if (ctx.debug)
                    fprintf(stderr, "[aie-timing]   convert=%.1f memcpyA=%.1f\n",
                            std::chrono::duration<double,std::milli>(_a1-_a0).count(),
                            std::chrono::duration<double,std::milli>(_a2-_a1).count());
            }
        }

        // B_d: resident per-tensor BO (written once at first use)
        weight_stage_profile weight_profile;
        aie_context::weight_entry * wb = get_weight_bo(ke, src0, ctx.profile ? &weight_profile : nullptr);
        if (!wb) return GGML_STATUS_ABORTED;
        weight_guard lease{wb};
        if (ctx.debug) {
            fprintf(stderr, "[aie-fp] A K=%ld N=%d sz=%zu fnv=%016llx\n",
                    (long)K, N, size_t(N) * K * 2,
                    (unsigned long long) fnv1a(ke->map_a[slot], size_t(N) * K * 2));
            fprintf(stderr, "[aie-fp] B K=%ld M=%ld sz=%zu fnv=%016llx\n",
                    (long)K, (long)M, wb->bytes,
                    (unsigned long long) fnv1a(wb->bo.map<void *>(), wb->bytes));
        }
        auto _t1 = std::chrono::steady_clock::now();

        ke->bo_a[slot].sync(XCL_BO_SYNC_BO_TO_DEVICE);
        auto _t2 = std::chrono::steady_clock::now();

        if (backend_ctx->abort_callback && backend_ctx->abort_callback(backend_ctx->abort_data)) return GGML_STATUS_ABORTED;
        pending_run pr;
        pr.run = ke->kernel(3u, ke->bo_instr, ke->instr_count, ke->bo_a[slot], wb->bo, ke->bo_c[slot]);
        if (_mm_after_fa && probe) {
            fprintf(stderr, "[aie-probe] +%.3f mm-dispatch +%.2f ms (op_start→enqueue)\n",
                    std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(),
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - op_start).count());
            _mm_after_fa = false;
        }
        pr.ke = ke; pr.slot = slot; pr.dst = dst; pr.src0 = src0;
        pr.K = K; pr.M = M; pr.M_k = M_k; pr.Nr = Nr; pr.N = N; pr.format = format;
        pr.fp32_c = fp32_c; pr.c_bpe = c_bpe;
        pr.wb = wb; pr.wp = weight_profile;
        pr.t_op_start = op_start; pr.t0 = _t0; pr.t1 = _t1; pr.t2 = _t2;
        pr.a_convert_ms = a_convert_ms; pr.a_copy_ms = a_copy_ms; pr.a_direct_ms = a_direct_ms;
        pending.push_back(std::move(pr));
        lease.transfer();     // weight lease now owned by the pending record
        ke->pending++;
        if (!use_async) {
            // legacy synchronous tail: wait/copy right after launch (also the
            // GGML_AIE_TEST_ABORT_DELAY_US hook path, forced here)
            drain_one(pending.back());
            pending.pop_back();
            if (drain_failed || cancelled) return GGML_STATUS_ABORTED;
        }
    }
    const auto _pre_drain = std::chrono::steady_clock::now();
    drain_all();  // explicit, so failure state affects the return value
    if (drain_failed || cancelled) return GGML_STATUS_ABORTED;
    if (probe)
        fprintf(stderr, "[aie-probe] +%.3f graph-total +%.2f ms launch +%.2f ms drain +%.2f ms nodes=%d fa=%d\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(),
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - _g_t0).count(),
                std::chrono::duration<double, std::milli>(
                    _pre_drain - _g_t0).count(),
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - _pre_drain).count(),
                cgraph->n_nodes, _split_has_fa ? 1 : 0);
    s_last_split_exit = std::chrono::steady_clock::now();
    s_have_split_exit = true;
    return GGML_STATUS_SUCCESS;
    } catch (const std::exception & error) {
        std::lock_guard<std::mutex> lock(ctx.mtx);
        ctx.kernels.clear();
        GGML_LOG_ERROR("ggml-aie: compute failed: %s\n", error.what());
        return GGML_STATUS_ABORTED;
    }
}

static struct ggml_backend_i ggml_backend_aie_i = {
    /* .get_name            = */ ggml_backend_aie_get_name,
    /* .free                = */ ggml_backend_aie_free,
    /* .set_tensor_async    = */ NULL,
    /* .get_tensor_async    = */ NULL,
    /* .set_tensor_2d_async = */ NULL,
    /* .get_tensor_2d_async = */ NULL,
    /* .cpy_tensor_async    = */ NULL,
    /* .synchronize         = */ NULL,
    /* .graph_plan_create   = */ NULL,
    /* .graph_plan_free     = */ NULL,
    /* .graph_plan_update   = */ NULL,
    /* .graph_plan_compute  = */ NULL,
    /* .graph_compute       = */ ggml_backend_aie_graph_compute,
    /* .event_record        = */ NULL,
    /* .event_wait          = */ NULL,
    /* .graph_optimize      = */ NULL,
};

static ggml_guid_t ggml_backend_aie_guid(void) {
    static ggml_guid guid = {0xa1, 0xe2, 0x4b, 0x10, 0x5e, 0xed, 0x11, 0xe7,
                             0x92, 0xd5, 0x4a, 0x7e, 0x39, 0x29, 0x36, 0x47};
    return &guid;
}

static ggml_backend_t ggml_backend_aie_init(void) {
    aie_enabled();   // eager context init (safe no-op if disabled)
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(ggml_backend_aie_reg(), 0);

    ggml_backend_t backend = new ggml_backend {
        /* .guid    = */ ggml_backend_aie_guid(),
        /* .iface   = */ ggml_backend_aie_i,
        /* .device  = */ dev,
        /* .context = */ new aie_backend_context,
    };

    return backend;
}

// ---------------------------------------------------------------------------
// device interface (BLAS model: CPU host buffers + op claims)

static const char * ggml_backend_aie_device_get_name(ggml_backend_dev_t dev) {
    return "AIE2P";
    GGML_UNUSED(dev);
}

static const char * ggml_backend_aie_device_get_description(ggml_backend_dev_t dev) {
    return "AMD XDNA2 NPU (AIE2P) — ATB GEMM prefill offload";
    GGML_UNUSED(dev);
}

static void ggml_backend_aie_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    *free = 0;
    *total = 0;
    GGML_UNUSED(dev);
}

static enum ggml_backend_dev_type ggml_backend_aie_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
    GGML_UNUSED(dev);
}

static void ggml_backend_aie_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_aie_device_get_name(dev);
    props->description = ggml_backend_aie_device_get_description(dev);
    props->type        = ggml_backend_aie_device_get_type(dev);
    ggml_backend_aie_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                = */ false,
        /* .host_buffer          = */ true,
        /* .buffer_from_host_ptr = */ true,
        /* .events               = */ false,
        /* .mmap_support         = */ true,
    };
}

static ggml_backend_t ggml_backend_aie_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(dev);
    GGML_UNUSED(params);
    return ggml_backend_aie_init();
}

static ggml_backend_buffer_type_t ggml_backend_aie_device_get_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return aie_buffer_type();
}

static ggml_backend_buffer_type_t ggml_backend_aie_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    // Keep CPU staging distinct from owned weight storage for mmap loaders.
    return ggml_backend_cpu_buffer_type();
}

static ggml_backend_buffer_t ggml_backend_aie_device_buffer_from_host_ptr(
        ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_UNUSED(dev); GGML_UNUSED(max_tensor_size);
    return wrap_host(ggml_backend_cpu_buffer_from_ptr(ptr, size));
}

// MUL_MAT eligibility shared by supports_op and offload_op. Stateless (the
// scheduler's reserve phase builds many graphs with no compute between them,
// so per-build reservation state would poison every later build — budget is
// instead enforced at BO-creation time via LRU eviction in get_weight_bo).
static bool aie_mul_mat_eligible(const struct ggml_tensor * op) {
    const auto reject = [op](const char * reason) {
        if (std::getenv("GGML_AIE_FALLBACK_TRACE")) {
            const auto * w = op->src[0];
            const auto * a = op->src[1];
            fprintf(stderr, "[aie-fallback] weight=%s K=%lld Nout=%lld tokens=%lld reason=%s\n",
                w ? w->name : "none", w ? (long long) w->ne[0] : 0LL,
                w ? (long long) w->ne[1] : 0LL, a ? (long long) a->ne[1] : 0LL, reason);
        }
        return false;
    };
    if (ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD) return reject("hadamard");

    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    if (!src0 || !src1 || op->type != GGML_TYPE_F32) return reject("operand-output-type");
    for (int d = 2; d < 4; ++d) {
        if (src0->ne[d] != 1 || src1->ne[d] != 1 || op->ne[d] != 1) return reject("batched-op");
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) return reject("noncontiguous-input");
    if (src1->type != GGML_TYPE_F32) return reject("activation-type");

    const int64_t M = src0->ne[1], K = src0->ne[0], N = src1->ne[1];
    if (M <= 0 || K <= 0 || M > std::numeric_limits<int>::max() ||
        K > std::numeric_limits<int>::max() || N > 4096 || src1->ne[0] != K) return reject("bucket-range");
    if (N < 32) return reject("prefill-sized-only");
    const bool c1_admission = aie_ctx().c1_admission;
    if (c1_admission) {
        const bool shallow = K == 4096 && (M == 4096 || M == 12288 || (M == 8192 && N <= 512));
        const bool deep = K == 12288 && M == 4096 && N > 256;
        if (src0->type != GGML_TYPE_Q4_K) return reject("c1-format-gate");
        if (!shallow && !deep) return reject("c1-excluded-domain");
        if (aie_ctx().pair_loop) return reject("c1-unqualified-variant");
    }
    const int Nb = bucket_n(src0, int(N));
    if (Nb < 0) return reject("no-qualified-container");
    if (K % 64 != 0 || M % 128 != 0) return reject("tile-divisibility");
    if (src0->type != GGML_TYPE_F32 &&
        ggml_get_type_traits(src0->type)->to_float == NULL) return reject("weight-type");
    // Admission tests one tensor; serialized BO creation enforces the total with LRU.
    if (!aie_ctx().ok) return reject("backend-unavailable");
    const auto format = select_format(src0, Nb);
    if (c1_admission && format == weight_format::bfp) return reject("c1-no-prepared-container");
    const int32_t acc_prec = ggml_get_op_params_i32(op, 0);
    if (acc_prec != GGML_PREC_UNDEFINED && acc_prec != GGML_PREC_BF16 &&
        acc_prec != GGML_PREC_F16 && acc_prec != GGML_PREC_F32) return reject("accumulator-precision");
    if ((acc_prec == GGML_PREC_F32 || acc_prec == GGML_PREC_F16) && !is_fp32_c_format(format)) return reject("accumulator-contract");
    // BFP conversion cannot claim an explicit GGML source representation rank.
    if (ggml_get_op_params_i32(op, 3) != GGML_PREC_UNDEFINED) return reject("source-precision");
    {
        auto & ctx = aie_ctx();
        std::lock_guard<std::mutex> lk(ctx.mtx);
        const size_t elements = size_t(K) * size_t(M);
        if (elements > std::numeric_limits<size_t>::max() / 9) return reject("size-overflow");
        const size_t needed = format == weight_format::bfp ? elements * 9 / 8 : elements * 5 / 8;
        if (needed > ctx.weight_budget) return reject("weight-budget");
        // subset routing: only the largest matmuls (MLP-class) — small ones
        // cost budget + repack time for little NPU win (env-tunable)
        if (size_t(K) * M < ctx.min_elems) return reject("min-elems");
    }
    return kernel_files_exist_maybe_padded(Nb, int(K), int(M), format) || reject("no-qualified-container");
}

static bool ggml_backend_aie_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    GGML_UNUSED(dev);
    static int trace = -1;
    if (trace < 0) trace = std::getenv("GGML_AIE_TRACE_SCHED") != nullptr;
    if (trace) {
        if (op->op == GGML_OP_FLASH_ATTN_EXT) {
            // FA detail line: the mul_mat elig field is meaningless here, so
            // report the FA gate inputs (q/k types + geometry + scale) directly
            const ggml_tensor * q = op->src[0];
            const ggml_tensor * k = op->src[1];
            fprintf(stderr, "[aie-sched] supports_op op=%s optype=FLASH_ATTN_EXT qtype=%s ktype=%s nq=%lld nkv=%lld scale=%g elig=%d\n",
                    op->name, q ? ggml_type_name(q->type) : "null", k ? ggml_type_name(k->type) : "null",
                    q ? (long long) q->ne[1] : 0LL, k ? (long long) k->ne[1] : 0LL,
                    ggml_get_op_params_f32(op, 0), (int) aie_fa_eligible(op));
        } else {
            extern int sched_build_seq;
            fprintf(stderr, "[aie-sched] b=%d supports_op op=%s w=%s optype=%s type=%s nr=%lld elig=%d\n",
                    sched_build_seq, op->name,
                    (op->op == GGML_OP_MUL_MAT && op->src[0]) ? op->src[0]->name : "-",
                    ggml_op_desc(op), ggml_type_name(op->type),
                    (op->op == GGML_OP_MUL_MAT && op->src[1]) ? (long long) op->src[1]->ne[1] : -1LL,
                    (int) aie_mul_mat_eligible(op));
        }
    }
    if (!aie_enabled()) return false;
    // shape-op chains: claim like BLAS so MUL_MAT neighborhoods don't split
    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        default:
            break;
    }
    if (op->op == GGML_OP_FLASH_ATTN_EXT) return aie_fa_eligible(op);
    if (op->op == GGML_OP_GATED_DELTA_NET) return aie_gdn_eligible(op);
    if (op->op != GGML_OP_MUL_MAT) return false;
    return aie_mul_mat_eligible(op);
}

static bool ggml_backend_aie_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(dev);
    return ggml_backend_buft_is_host(buft);
}

static bool ggml_backend_aie_device_offload_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    GGML_UNUSED(dev);
    if (op->op == GGML_OP_FLASH_ATTN_EXT) return aie_fa_eligible(op);
    if (op->op == GGML_OP_GATED_DELTA_NET) return aie_gdn_eligible(op);
    if (op->op != GGML_OP_MUL_MAT) return false;
    return aie_mul_mat_eligible(op);
}

static struct ggml_backend_device_i ggml_backend_aie_device_i = {
    /* .get_name             = */ ggml_backend_aie_device_get_name,
    /* .get_description      = */ ggml_backend_aie_device_get_description,
    /* .get_memory           = */ ggml_backend_aie_device_get_memory,
    /* .get_type             = */ ggml_backend_aie_device_get_type,
    /* .get_props            = */ ggml_backend_aie_device_get_props,
    /* .init_backend         = */ ggml_backend_aie_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_aie_device_get_buffer_type,
    /* .get_host_buffer_type = */ ggml_backend_aie_device_get_host_buffer_type,
    /* .buffer_from_host_ptr = */ ggml_backend_aie_device_buffer_from_host_ptr,
    /* .supports_op          = */ ggml_backend_aie_device_supports_op,
    /* .supports_buft        = */ ggml_backend_aie_device_supports_buft,
    /* .offload_op           = */ ggml_backend_aie_device_offload_op,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

// ---------------------------------------------------------------------------
// registry

static const char * ggml_backend_aie_reg_get_name(ggml_backend_reg_t reg) {
    return "AIE2P";
    GGML_UNUSED(reg);
}

static size_t ggml_backend_aie_reg_get_device_count(ggml_backend_reg_t reg) {
    return 1;
    GGML_UNUSED(reg);
}

static ggml_backend_dev_t ggml_backend_aie_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);

    static ggml_backend_device ggml_backend_aie_device = {
        /* .iface   = */ ggml_backend_aie_device_i,
        /* .reg     = */ reg,
        /* .context = */ nullptr,
    };

    return &ggml_backend_aie_device;

    GGML_UNUSED(index);
}

static void * ggml_backend_aie_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_set_abort_callback") == 0) return (void *)ggml_backend_aie_set_abort_callback;
    return NULL;
}

static const struct ggml_backend_reg_i ggml_backend_aie_reg_i = {
    /* .get_name         = */ ggml_backend_aie_reg_get_name,
    /* .get_device_count = */ ggml_backend_aie_reg_get_device_count,
    /* .get_device       = */ ggml_backend_aie_reg_get_device,
    /* .get_proc_address = */ ggml_backend_aie_get_proc_address,
};

ggml_backend_reg_t ggml_backend_aie_reg(void) {
    static struct ggml_backend_reg ggml_backend_aie_reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_aie_reg_i,
        /* .context     = */ NULL,
    };

    return &ggml_backend_aie_reg;
}
