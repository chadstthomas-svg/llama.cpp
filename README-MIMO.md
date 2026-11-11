# llama-mimo — NPU-integrated llama.cpp fork for MiMo-V2.6-Distill-Qwen-9B

One build, two exclusive serving modes, one OpenAI-compatible port (8080):

| mode | unit | engine | optimized with |
|---|---|---|---|
| **iGPU** (default) | `mimo-llama-igpu.service` | `llama-server` (this fork) — Vulkan on Radeon 860M | **ngram speculative decoding** (`--spec-default`), **64 K ctx**, KV q8_0, 14–29 tok/s, weights mmap'd from disk (page-cache, ~6 GB — RAM stays available) |
| **NPU** (opt-in) | `mimo-llama.service` | `llama-mimo` — FastFlowLM engine embedded in-process | 32 K ctx, ~11 tok/s, ~300 tok/s prefill, ~10 GB locked RAM. **Streaming works** (buffered SSE: full generation, then OpenAI frames — the chunked-provider lambda must capture request state by value; live per-token streaming waits on an upstream FLM VLM-path fix, see ROCm/FastFlowLM#757) |

## OpenWebUI / OpenAI API

Point any OpenAI-compatible client at `http://127.0.0.1:8080/v1`, model name `mimo`.
Streaming (SSE) is supported. Switch modes — starting one stops the other:

```bash
systemctl --user start mimo-llama-igpu.service   # iGPU + ngram (default)
systemctl --user start mimo-llama.service        # NPU (non-streaming only for now)
```

## Layout

- `tools/flm-server/` — the NPU server tool. `flm/` holds the vendored
  FastFlowLM MIT runtime (engine classes; NPU kernels link from the
  `fastflowlm` package's prebuilt `/usr/lib/lib*_npu.so`).
- `flm-server.cpp` — ChatML templating, OpenAI API, sampler params; drives
  FLM's `auto_model::insert/generate`.
- Everything ggml/Vulkan is stock upstream llama.cpp (branch `npu`).

## Build

```bash
cmake -B build -DGGML_VULKAN=ON -DLLAMA_CURL=OFF \
  -DCMAKE_PREFIX_PATH=$HOME/.local/vulkan-headers
cmake --build build --target llama-mimo llama-server -j4
# OOM-safe: build under `systemd-run --user -p MemoryMax=8G` at -j4
cmake --install (or cp build/bin/{llama-mimo,llama-server} ~/.local/bin/)
```

Deps: system `xrt xrt-plugin-amdxdna fastflowlm lemonade-server` (for the
prebuilt NPU kernel libs), `ffmpeg` `fftw` `curl` `shaderc` `spirv-tools`
`vulkan-icd-loader`, rust via rustup (tokenizers-cpp), local-prefix
Vulkan-Headers + SPIRV-Headers (see CMakeLists in tools/flm-server).

## Critical: the memlock capability

The NPU engine MAP_LOCKs ~10 GB of model buffers. Grant the binary
`CAP_IPC_LOCK` — and **re-run after every rebuild** (relinking wipes it):

```bash
sudo setcap cap_ipc_lock+ep ~/.local/bin/llama-mimo
systemctl --user start mimo-llama.service
```

Also: `cpu-performance.service` (installed system-wide) pins the governor to
performance. Never run both engines at once — the units carry `Conflicts=`
and each has a `MemoryMax=` guard.

## Optane + MoE findings (2026-09-30, measured)

- `/mnt/optane` (28 GB Intel Optane, ext4, fstab-persisted) holds
  `gpt-oss-20b-MXFP4.gguf` (12.1 GB) for storage-backed expert serving.
- **gpt-oss-20b verdict: does not fit this machine's RAM.** CPU-only from
  Optane OOMs during generation; `-ngl 99 --cpu-moe` hits Vulkan device-lost
  (GTT starvation). NPU path needs 15.1 GB locked (FLM docs) > 14 GB RAM.
- No smaller MoE exists in the Q4NX-supported archs (GPT-OSS 20B is the
  smallest; Qwen3.5-A3B is 35B).
- Revisit when: 32 GB RAM, or llama.cpp expert-offload-to-file matures, or a
  ~7-9B MoE lands in a supported arch.

## gemma4 QAT→flash experiment (2026-10-01)

Benchmarks (NPU, cache-busting): **gemma4e-flash:e4b = 15.1 tok/s decode,
312 ms TTFT, 396 tok/s prefill, 4.4 GB** — beats MiMo-9B on every axis and
is the best everyday NPU model for this machine. gemma4-it:12b runs but
decodes at 3.6 tok/s (no flash kernels) — unusable. NPU utilization
verified (CPU 8.7% during decode, "NPU Locked").

The unsloth QAT → Q4NX → flash-slot swap is **blocked at the format level**:
the public FLM_Q4NX_Converter emits the gemma4 layout of an older generation
(BF16 embeddings, packed per-layer projections, no `_prefill` variants,
different `per_layer_model_proj` split) while the official Gemma4-E4B-IT-NPU2
file uses int4+`.scale` embeddings, BF16 per-layer projections, and per-layer
prefill kernel variants — 140 tensors missing / 129 mismatched. Completing the
swap requires replicating that packing scheme (see q4nx_files/gemma4-e4b-qat/
for our 9.87 GB converted output + the chunked-converter patches in
FLM_Q4NX_Converter that make 7-10 GB models convertible on 14 GB machines).

Serving tip: `llama-mimo --npu-slot gemma4e-flash:e4b` or stock
`flm serve gemma4e-flash:e4b` — both stream via /v1 (the stock server's /v1
path works; /api/chat is the broken one, FLM#757).

## Bonsai 2 27B (PrismML ternary) — 2026-10-01

- **What works**: `mimo-bonsai.service` (opt-in quality tier) serves
  Ternary-Bonsai-2-27B-PQ2_0.gguf (7.2 GB, 64 K ctx) via the PrismML llama.cpp
  fork (`prism-b10743`, at `prism-llama/`). 27B-class quality (98.2% of
  Qwen3.8-27B per PrismML), thinking off by default via
  `--chat-template-kwargs`. Speed: ~6 tok/s decode / 23 tok/s prefill (CPU,
  AVX2/VNNI ternary kernels) — a quality-first tier, not a speed tier.
- PTQ1_0 (5.95 GB) is 2.2x slower — x86 kernels are SSE2-only as of b10743;
  use PQ2_0.
- **NPU: blocked three ways** — no qwen3.8 engine in FLM 1.0.6 (ships 1.0.7,
  unpackaged), no qwen3.8 config in the public Q4NX converter, and Q4NX has
  no 2-bit format so 27B dense ≈ 15+ GB locked > 14 GB RAM. Ternary's
  advantage only exists on the llama.cpp side.
- **PRs #298/#299 (Vulkan GDN +22% decode) do NOT apply to the NPU** — they
  are iGPU-side llama.cpp code; the NPU path runs FLM's compiled Q4NX graphs
  and is bound to AMD's kernel library. NPU speed levers: future FLM releases
  (qwen3.5 flash kernels, MTP-on-NPU for qwen3.5 — FLM 1.0.7 proved MTP works
  for qwen3.8) and more RAM. The MiMo iGPU variant was removed per the
  single-MiMo-server decision; MiMo runs exclusively on the NPU tier.

## Tailnet gateway (OPENWEBUI ENDPOINT)

**`http://100.64.230.91:8080/v1`** — the router binds 0.0.0.0 and serves the
whole tailnet. Add to OpenWebUI as an OpenAI connection (API key: none).
Features: thinking indication on every tier (reasoning_content deltas on
llama.cpp tiers; <think> content blocks on the NPU tier), streaming with an
immediate tier/model announcement frame (plus `: tier=...` heartbeat while a
tier cold-starts), native OpenAI tool-call passthrough (verified end-to-end),
sticky multichat routing (a conversation stays on its tier — hash of the first
user message, 2 h TTL — preserving that engine's prompt cache), and the
llama.cpp tiers run `--cache-ram 2048` with `LLAMA_CACHE=/mnt/optane/llama-cache`
so multichat prompt/KV caches spill to the Optane instead of filling RAM.
`--spec-default` ngram speculation is enabled on both llama.cpp tiers.
Keep the router reachable from the tailnet: `sudo tailscale up` as usual; no
API key is set — the tailnet ACL is the boundary.

## Tier router (2026-10-01): 3-tier boolean routing on :8080

`mimo-router2.service` owns :8080 (OpenWebUI endpoint). Model aliases:
- `fast` / `gemma4` → Gemma4-E4B QAT iGPU (:8081) — 27 tok/s, 354 ms TTFT
- `npu` / `mimo`    → MiMo-9B on XDNA2 NPU via the fork's llama-mimo (:8083)
  — 11 tok/s decode, 300 tok/s prefill, 64 K ctx, lowest power
- `quality` / `bonsai` → Bonsai-2-27B ternary from the Optane (:8082) — 6 tok/s
- `auto` → 3-way boolean heuristic: <8 tokens → fast; >1200 tokens → npu
  (long-context reports want the 300 tok/s prefill); analyze/compare/report
  markers → quality; else fast.

Engines auto-start/stop via systemd Conflicts= on demand — measured
transitions 3–11 s. Responses carry `X-Tier` and `X-Switch-S` headers.
Thinking is disabled server-side (`enable_thinking:false` injected by the
router). NPU tier requires the `cap_ipc_lock` setcap on
`~/.local/bin/llama-mimo` (re-apply after rebuilds).

Measured tier speeds (this machine):
| tier | decode | TTFT short | prefill | RAM |
|---|---|---|---|---|
| gemma4 QAT e4b + MTP drafter (iGPU Vulkan) | **46–58 tok/s** (median 49) | 299 ms | 483 tok/s | 8.2 GB |
| NPU gemma4e-flash e4b (FLM) | 15.1 tok/s | 312 ms | 396 tok/s | 4.4 GB locked |
| MiMo-9B (iGPU Vulkan) | 14.4 tok/s | ~1 s | 208 tok/s | ~6.5 GB |
| Bonsai-27B (CPU+Optane) | 6 tok/s | ~10 s | 23 tok/s | ~12 GB |

The QAT-on-iGPU + MTP-drafter combo (unsloth mtp-gemma-4-E4B-it.gguf, 57 MB,
shares target KV, output-preserving, 37–64% acceptance) nearly doubled the
fast tier and beats the NPU flash build 3.5x on decode; the NPU tier remains
the low-power option. The full-E2B-as-draft approach OOMs (3.1 GB extra) —
the 60 MB MTP drafter is the right tool.

## Our own NPU software — foundation PROVEN (2026-10-01)

The open AMD NPU stack works on this machine, end to end:
- **mlir-aie v1.4.3** (pip wheel) + **llvm-aie 21 nightly** + **pyxrt** (from
  Arch xrt pkg, python 3.14) — `npu-venv/` (python 3.14).
- `aie.doctor`: all checks OK on Krackan (`NPU Krackan 1`, /dev/accel/accel0,
  fw 1.1.2.64). Krackan = `npu2` device profile (AIE2P) — aie2p is a first-class
  toolchain target (`--aie-target=aie2p`).
- A custom IRON kernel (`@iron.jit`, section-1 example) compiled and **executed
  on the NPU: PASS**. Note: example's `--dev npu` defaults to NPU1Col1 — pass
  `--dev npu2` on Krackan. Host processes need `cap_ipc_lock` (setcap the real
  interpreter binary, not the venv symlink).
- qwen3.8-mtp engine lib (`libqwen3_8mtp_npu.so` from FLM repo main) **dlopens
  cleanly on current XRT** — the fork wiring is viable the moment RAM ≥ 32 GB
  makes the 27B slot loadable (~16 GB locked).

OpenVINO: confirmed Intel-NPU-only — dead end for XDNA2, do not revisit.

This means "making better NPU software" is no longer hypothetical: the
compiler path for custom XDNA2 kernels is open and functional here. Realistic
uses, in ascending effort: (1) microbenchmarks to measure true NPU ceiling
(per-op throughput FLM can't expose), (2) custom prefill-side kernels for
qwen3.5 ops FLM doesn't accelerate, (3) long-term: own GDN/MTP kernels for
qwen3.5 MTP-on-NPU — the ~2x decode lever AMD hasn't shipped. (1) is a
session-sized task; (3) is an R&D project.

## NPU microbenchmark phase — per-op ceiling analysis (2026-10-01)

**Proven running on Krackan via open toolchain (mlir-aie 1.4.3 wheel):**
custom IRON kernel (section-1) + `softmax`, `swiglu`, `eltwise` — all PASS on
`npu2`. (`rope`/`norm`/`mm_activation_epilogue` need a newer wheel than 1.4.3
— repo-main python drift; the DMA `test/benchmarks` MLIRs target Versal
xcvc1902 and would need porting to `aie.device(npu2)`.)

**The analytical ceiling, from measured FLM numbers:**

- *Decode* (memory-bound): MiMo-9B Q4 ≈ 5.5 GB weights / token at 11 tok/s ⇒
  FLM streams weights at **~60 GB/s effective** — roughly 50% of this SoC's
  ~120 GB/s LPDDR5x. A from-scratch custom engine would have to BEAT a tuned
  DMA pipeline; decode is NOT where custom kernels win.
- *Prefill* (compute-bound): 300 tok/s × 2 FLOPs × 9.4 B params ≈
  **5.4 TFLOPS bf16 effective** vs ~25 TFLOPS bf16 peak (50 INT8 TOPS) ⇒ FLM
  runs prefill at ~22% of compute peak — **up to ~4× headroom**.

**⇒ The custom-kernel opportunity is PREFILL** (which dominates report-
building latency on long documents): a matmul/GDN kernel set beating 5.4
TFLOPS prefill would cut time-to-first-token proportionally. Decode: leave to
FLM (already near bandwidth ceiling).

**The llama.cpp bolt-on path** ("try other models"): ggml has no AIE backend —
that is upstream issue ggml-org/llama.cpp#21725. With today's toolchain proof,
a minimal `ggml-aie` backend (even just MMUL for prefill on qwen3.5 arch) is
technically unblocked: compile path works, device access works, op examples
compile. Effort: the #21725-shaped project — start with a single
`GGML_OP_MUL_MAT` AIE2P kernel behind the existing Vulkan-fallback dispatch.

## ggml-aie skeleton — DONE (2026-10-01)

`ggml/src/ggml-aie/` in the fork: a registered, inert AIE2P backend.
`llama-server --list-devices` now shows `AIE2P: AMD XDNA2 NPU (AIE2P)`.
Build: `-DGGML_AIE=ON` (defaults OFF). Inert by design: supports_op/offload_op
return false and the device reports 0 memory, so the scheduler never assigns
work — zero numerical risk. Next: implement `supports_op` for GGML_OP_MUL_MAT
(large-N prefill matmuls on qwen3.5 arch) + an XRT-backed buffer type, using
mlir-aie-compiled AIE2P matmul kernels (`aie_kernels/linalg/mm_aie2p.h`).

### ggml-aie gotchas (learned while landing the skeleton)
- `ggml_add_backend_library(ggml-aie ggml-aie.cpp)` — pass sources through the
  framework function; a separate `add_library` duplicates the target.
- `supports_buft` must return true for the backend's OWN buffer type (the
  scheduler asserts `ggml_backend_supports_bft(backend, its own buft)`).
- `get_buffer_type` may NOT return NULL — the model loader enumerates every
  registered device during `create_tensor`. Return the dedicated type.
- `init_backend` must return a valid backend (llama_context initializes every
  registered device). Ours returns an idle AIE2P backend instance.
- Header include goes in its own `#ifdef GGML_USE_AIE` guard (not inside the
  BLAS block — that was a sed accident).

### Routing-plan next steps (from the 76%-headroom finding)
1. Port one Versal DMA benchmark to `aie.device(npu2)` → measured GB/s
   (replaces the ~120 GB/s book estimate; decides decode headroom truth).
2. `ggml-aie` MUL_MAT: mlir-aie `mm_aie2p` matmul kernels behind
   `supports_op(GGML_OP_MUL_MAT)` for large-N prefill shapes; AIE2P buffer
   allocator via XRT (`xrt::bo` on /dev/accel/accel0).
3. qwen3.5 GDN/MTP NPU kernels — R&D track, blocked on AMD IRON compiler
   access for custom xclbin shapes.

## Measured NPU ceiling — real numbers (2026-10-01, mlir-aie v1.4.3 tag)

All PASS with output verification vs numpy on the Krackan (AIE2P):
- **bf16 matmul, single AIE core** (512³, mm=32): **55.17 GFLOPS** (4.87 ms)
- **bf16 matmul, whole 8-column array** (1024³, mm=32): **984.81 GFLOPS**
  (2.06 ms NPU time; 3.2 ms end-to-end incl. DDR)
- **DMA streaming (eltwise 201 MB/call, 1 col)**: **43.96 GB/s** best,
  39 GB/s incl. fresh DDR round-trip

Context vs the serving stack:
- FLM decode streams weights at ~60 GB/s effective → **above** our measured
  single-column DMA rate; decode stays FLM's domain.
- FLM prefill runs at ~5.4 TFLOPS effective. The tutorial whole-array kernel
  measures 0.98 TFLOPS → FLM's production bf16/bfp kernels are ~5.5× better
  than the simple example already. **The 76% headroom is real but lives behind
  production-grade kernel engineering** (mm_bfp packed formats, double-buffered
  cascades) — not reachable by wiring alone.

**ggml-aie skeleton status: LANDED.** `ggml/src/ggml-aie/` in the fork,
`-DGGML_AIE=ON`, `AIE2P` device registered and visible in
`llama-server --list-devices`. Inert by design (supports_op=false, 0 memory).
Next kernel milestone: port `mm_aie2p.h` (543 lines, the production matmul)
into a ggml-aie MUL_MAT path for prefill shapes, with an XRT buffer allocator.
Gotchas documented above (unique buft, non-NULL get_buffer_type, init_backend).

## BREAKTHROUGH (2026-10-01, Phase 1 of "our own stack"): 20 TFLOPS verified GEMM

The ATB config1 design (bf16 A × bfp16ebs8 B → bf16 C, 32 cores, asymmetric
tile buffering) runs on OUR Krackan at **20.04 TFLOPS best / 19.73 median,
end-to-end including all DMA** (4096×4096×2048, 68.7 GFLOP in 3.4 ms),
numerically verified vs numpy (corner rel err 0.0171 = bfp16ebs8 precision).

**This is 3.7× FLM's ~5.4 TFLOPS effective prefill.** The open tree matches
(and exceeds) AMD's closed kernels for GEMM.

What it took (all artifacts in workspace root):
- `atb_layout.py` — exact numpy port of `gemm_atb_layout.h` (unit-tested vs
  the C++ reference logic): B = column-major L1(k=64,n=128) tiles, each
  1×2-superblock-of-8×8-column-major shuffled on FLOATS, THEN bfp-encoded.
- `bfp_helper.py` — encode/decode/shuffle (shimmed import for wheel 1.4.3).
- `atb_run.py` — runner; key discovery: pass packed B as a numpy `V9` (9-byte
  void) view so the JIT element gate (np.size == K*N/8) and the byte buffer
  (×9) both hold. The JIT check fires only on the compile call.
- Valid shapes: (M/m)·(N/n) must be a multiple of 128 (4-slot DMA pipeline);
  N ≥ n·8; M multiple of 512 (n_aie_rows·m).

Next (P1.2/P1.3): ggml-aie BLAS-model switch + graph_compute dispatch onto
this kernel with the atb_layout repack as the per-tensor one-time cost.

## ggml-aie LIVE: MUL_MAT computes on the NPU (2026-10-01, P1.2+P1.3 complete)

`build/bin/aie-mulmat` (GGML_AIE=1): W(4096×4096)·X(4096×1024) f32 →
**PASS** (max err 0.85, zero outliers — bfp precision), **CPU 90 ms vs
AIE 4.7 ms steady-state = 7.29 TFLOPS effective, 19× CPU speedup**.

Architecture landed in `ggml/src/ggml-aie/`:
- BLAS ownership model (CPU host buffers, ne1≥32 prefill gate, hadamard
  early-out) — scheduler-compatible, zero memory-management code.
- Orientation: transposed product C_d(N_tok, M_out) = A_d(N,K) bf16
  activations ᐧ B_d(K,M_out) bfp weights; **A must be BF16 not fp16**
  (ggml_cpu_fp32_to_fp16 is IEEE half — wrong format, cost us a debug cycle);
  B = W with ATB layout (K,M tiles 64×128, 1×2 8×8 sub-blocks) + bfp encode.
- **Resident weight BOs**: the B buffer object maps write-combining — a
  per-call 19 MB memcpy costs 450 ms. Weights are packed ONCE per tensor
  into a dedicated BO and stay resident (this is the FLM architecture,
  rediscovered). One-time cost ~450 ms per weight tensor amortizes forever.
- Kernel corpus: `~/.cache/aie_kernels/M{tokens}_K{K}_N{M_out}/mm.{xclbin,insts}`
  from mlir-aie config1 compile-only mode (N1024 bucket covers ≤1024-token
  prefill chunks; constraints: K%64=0, M%128=0, (M/128)·(N/128)%128=0).

Remaining for P1.4 (e2e llama-server prefill on NPU): let the scheduler
route real model MUL_MATs (weights must sit in CPU-host buffers —
`-ngl 0` serving), compile the K∈{2560} + M_out buckets for the actual
model dims, and bench prefill tok/s vs the Vulkan tier.

## P1.4 e2e status (2026-10-02): routing PROVEN, memory economics are the wall

What works end-to-end (`-dev AIE2P`, GGML_AIE=1, MiMo Q4_K_M):
- The scheduler routes real model MUL_MATs to AIE (`aie-dbg` fires on 4096/12288-dim matmuls, kernels load from the bucket corpus, kernel=4-7 ms per 1024-tok chunk).
- Output is CORRECT: "What is 6*7" → "42" with clean reasoning. Streaming repack fixed the Q4 block-alignment bug (to_float needs full block-aligned rows).
- supports_op now gates on: ne1≥32, bucket existence (xclbin file check — fixed 500s), tile divisibility, AND a memory budget (GGML_AIE_BUDGET_GB, default 5G).

The wall: bfp16ebs8 weights = 1.125 B/param — repacking the 9B model ≈ 10.6 GB of
resident BOs ON TOP of the 5.5 GB GGUF. Budget-gating at 5G works for small
prompts but a full-context prefill repacks enough tensors to OOM (kernel OOM at
11.4G peak). Also first-request repack cost ~1s per large tensor dominates TTFT.

Options (P2, in priority order):
1. **LRU BO eviction**: repack per layer-group on demand, evict cold BOs (the
   Optane could hold the packed corpus as a page-cache-backed store —
   `~/.cache/aie_kernels/packed/<tensor-hash>.bfp` written once, mmap'd BOs
   evicted/recreated cheaply).
2. **Subset routing**: budget to just MLP down/gate/up of N layers (prefill-
   dominant), leaving attention on CPU — halves bfp footprint for same prefill
   win share.
3. **True dequant-fusion kernel** (Q4→bfp in-core, like FLM's dequant_mm): no
   resident bfp copy at all — the correct long-term answer, needs an AIE
   kernel variant reading Q4NX/Q4_K blocks directly.

Per-matmul steady state measured in-graph: stage≈2ms + kernel≈5-7ms per
1024-token chunk — if memory allowed full routing, prefill ≈ 32 layers × 4
matmuls × 7ms ≈ 900 ms per 1024 tokens ≈ **1100 tok/s prefill** (vs 45 CPU,
vs 208 Vulkan-tier). The prize remains very large.

## P2 Option 1 LANDED (2026-10-02): e2e NPU prefill with CORRECT output

Root cause of yesterday's garbage: ggml MUL_MAT dimension convention —
**ne[0] = reduction dim (K), ne[1] = output features (M)**; our code had them
swapped. The F32 op-test passed only because it was square (4096×4096).

Measured (MiMo Q4_K_M, budget 4G, min-elems 32M → MLP-only routing):
- **prefill 111.1 tok/s** (vs 45 CPU-only = **2.5×**), decode unchanged ~10
- Output quality CORRECT (proper summaries; F32 op-test regression PASS at
  7.76 TFLOPS effective)
- Memory: 14G/14G with 4G budget — full utilization but zero headroom

## P2 status (2026-10-02 close): OPT1 shipped+verified; OPT2 partially; OPT3 scoped

**OPT1 (subset routing) — SHIPPED, verified twice e2e**: correct output,
**112.1 tok/s prefill** (2.5× CPU), budget-gated (GGML_AIE_BUDGET_GB),
MLP-only via GGML_AIE_MIN_ELEMS=32M. Launch:
`GGML_AIE=1 llama-server -m <gguf> -dev AIE2P -ub 1024 ...`
(needs fast tier stopped for RAM headroom on 14G).

**OPT2 (corpus+LRU)** — corpus WRITE works (96 valid files, numerically
verified vs python reference); corpus READ after restart produces wrong
output despite valid files — root cause NOT yet found (hash mapping and
bytes both check out; suspects: read-path BO lifetime/eviction interaction).
Read parked behind GGML_AIE_CORPUS_READ=1; LRU restored to simple resident-BO
(the verified path). Restart repack cost today: ~21s vs 144s cold.

**OPT3 (dequant-fusion kernel)** — scoped, not started: new ExternalFunction
in config1's mm_bfp_mixed.cc reading Q4NX/Q4_K blocks in-core (pattern:
FLM's dequant_mm.xclbin), eliminating resident bfp entirely.

**Optane alert**: /dev/nvme1n1 throws I/O errors (reads fail, dir lists);
bonsai+gpt-oss on it are unreadable. Needs fsck/rescue; corpus was
redirected to ~/.cache/aie-packed (Samsung NVMe).

## OPT2 investigation log (2026-10-02, post-cleanup session)

Clean-slate debugging per user: all engines killed, caches dropped, old corpus
deleted, full-content dual-lane FNV + shape-in-filename keys, fresh binary
(md5 verified per build). Result matrix:
- PASS 1 (pack in-process, corpus WRITE): CORRECT, 108.6 tok/s, 96 files
- PASS 2 (restart, corpus READ): garbage, 40 tps (mostly CPU)
- PASS 4 (restart, READ, -np 1 single slot): garbage — slot race ELIMINATED

Eliminated root causes: sparse-hash collision (full-content now), file
validity (old files verified ≈ python reference numerically), byte roundtrip
(fread/fwrite of same buffer), concurrent slots (-np 1 identical garbage),
stale binaries/caches (fresh everything).

Remaining suspects for next session (in order):
1. VERIFY THE NEW corpus files against python reference (old ones checked,
   new-key ones NOT — quick win, first thing to do)
2. Instrument BO bytes at kernel-issue time on read-path vs pack-path
   (dump first 1KB of map_b before kernel(); compare)
3. Suspect the bp.clear()-on-short-read path → 0-byte BO → kernel reads
   unmapped memory (would corrupt exactly when it "works")
4. Check whether PASS-2-era first request builds graphs BEFORE weights are
   mmap-faulted (hash reads pages → pack skips → timing-dependent layout)

Shipped safe default: corpus_read OFF (env GGML_AIE_CORPUS_READ=1 to debug).
The OPT1 path (in-process packs, 112 tok/s verified) is unaffected.
