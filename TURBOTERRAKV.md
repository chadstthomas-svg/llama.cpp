# TurboTerraKV

TurboTerraKV is the KV cache runtime behind [terrabeam](https://github.com/chadstthomas-svg/terrabeam)'s long contexts,
built for Moon-Beam 3 (CTRL-35B-A3B): TurboQuant KV caches down to 1 bit per value, and caches in host memory read in
place by the GPU. This branch of llama.cpp carries it.
Built by Tablinum (chadstthomas-svg). MIT, like llama.cpp; a credit is appreciated.

## What it adds

- KV cache types `tbq4_0`, `tbq3_0`, `tbq2_0`, `tbq1_0` (4.125 to 1.125 bits per value, read directly by the flash-attention
  kernels) and grouped `tbqg2_0` / `tbqg1_0` (calibrated K/V bases, `LLAMA_KV_BASIS`, optional V means `LLAMA_KV_MEANS`);
  `-ctk` and `-ctv` may differ.
- `LLAMA_KV_HOST=1`: the KV cache in mapped host memory, read in place by the GPU, so the context is bounded by RAM.
- `LLAMA_QSA_IDX_HOST=1`: the QSA indexer cache in host memory with a pooled-key mirror in VRAM.
- Quantized-block concat / copy and top-k rows for the indexer.

How well a model takes a low-bit cache depends on the model: Moon-Beam 3 keeps its recall at 2 bits, while a small model
such as Qwen3-0.6B already drifts with llama.cpp's q8_0 cache. Check a model (perplexity / KLD, or its own benchmark) before
relying on it; terrabeam picks these caches on its own only for models whose manifest lists them.

Measured with Moon-Beam 3 IQ1_S on one RTX A2000 12 GB (Staircase benchmark, 1M tokens): `tbq4_0` 85% (91% with
terrabeam's ledger), the same sums as `q4_0`, 47 tokens/s decode; `tbq2_0` 81%.

## Credits

TurboTerraKV builds on these, all MIT:

- [Indras-Mirror/llama.cpp-turboq-mtp](https://github.com/Indras-Mirror/llama.cpp-turboq-mtp): the TurboQuant (tbq3_0,
  tbq4_0) and PlanarQuant / IsoQuant cache types with their CPU and CUDA paths, which this work started from. Its own credits:
  johndpope (TurboQuant lineage) and spiritbuun (dflash CUDA kernels).
- [spiritbuun/buun-llama-cpp](https://github.com/spiritbuun/buun-llama-cpp): `turbo-quant-cuda.cuh`, the FWHT-rotation
  TBQ4 CUDA quantizer.
- [TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant): TurboQuant kernels and sparse-V decode.
- [quimmedes/cafe-llama.cpp](https://github.com/quimmedes/cafe-llama.cpp): TurboQuant cache work in llama.cpp.
- [ParaMind2025/isoquant](https://github.com/ParaMind2025/isoquant): the PlanarQuant / IsoQuant rotations behind the
  planar / iso types.
- TurboQuant: Zandieh et al., arXiv 2504.19874.
- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) and its contributors.

New here: the 2-bit and 1-bit types (tbq2_0, tbq1_0), grouped types with calibrated K/V bases and V means (tbqg2_0, tbqg1_0),
K:V pairs, flash-attention tile loaders that read every TBQ type in place, the KV and QSA indexer caches in mapped host
memory, and quantized-block concat / copy.

## Apple Silicon TBQ4

Use a Metal build with flash attention enabled and both cache types set to `tbq4_0`. Metal
writes the packed 128-value TBQ4 blocks using the same codebook and rotation as the existing
CPU implementation. Dense attention stages the cache in F16 scratch space. With Qwen Sparse
Attention row lists, the gather converts only the selected rows and hands them to the existing
F16 attention kernels. On a 16 GiB M4, Moon-Beam 3 IQ1_S completed an 8,192-token prompt in a
128K allocation with a batch size of 512 and a microbatch of 64 (`-b 512 -ub 64`). Larger
microbatches can exhaust memory during Metal scratch allocation. The smoke test did not fill
the entire allocation.

This path supports symmetric TBQ4. For lower-bit TBQ caches on Metal, use explicit CPU cache
placement with `--no-kv-offload` where supported. It can be considerably slower. CUDA's
specialized host-mapped KV path remains CUDA-specific.

The [Apple integration survey](https://medium.com/@michael.hannecke/turboquant-on-apple-macos-five-integration-paths-for-local-kv-cache-compression-42e83959d414)
and [sharpner/turboquant-mlx](https://github.com/sharpner/turboquant-mlx) motivate keeping the cache
packed until attention reads it. For fused decode, the existing TurboTerraKV CUDA implementation
provides the codec reference. [TheTom's llama.cpp Metal implementation](https://github.com/TheTom/llama-cpp-turboquant/tree/feature/turboquant-kv-cache)
provides an implementation reference for keeping K/V packed during attention and rotating Q
and the output once per head.

## Releases

Tags `ttkv-*` build Linux x64 (CPU), Linux arm64, macOS arm64 (Metal) and Windows x64 on GitHub; the CUDA 12.8 x64 build
(NVIDIA Turing and newer) comes from `scripts/turboterrakv-cuda-release.sh` on a larger machine. All use llama.cpp's asset
names, for terrabeam to download (`llama_repo` in a model's `tablinum.json`). CUDA provides fused TurboQuant attention
and host-mapped caches. Metal provides the symmetric TBQ4 path described above.
