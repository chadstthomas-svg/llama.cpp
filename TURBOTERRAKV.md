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

## Releases

Tags `ttkv-*` build Linux x64 (CPU, CUDA 12.8 for NVIDIA Turing and newer), Linux arm64, macOS arm64 (Metal) and
Windows x64, with llama.cpp's asset names, for terrabeam to download (`llama_repo` in a model's `tablinum.json`). The
low-bit caches and host caches run on CUDA; other backends run the upstream cache types.
