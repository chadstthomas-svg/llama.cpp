#!/bin/bash
# turboterrakv-cuda-release.sh TAG: the TurboTerraKV release's CUDA 12.8 x64 assets, with the flags of llama.cpp's own CUDA
# release build (too slow for a 4-core GitHub runner: ~20 h for six archs). Run as root in nvidia/cuda:12.8.2-devel-ubuntu24.04 with the source archive
# (git archive --format=tar.gz -o $TAG-src.tgz $TAG); then: gh release upload $TAG $OUT/*.tar.gz
set -u
TAG=$1; SRC=${SRC:-$PWD/$TAG-src.tgz}; OUT=${OUT:-$PWD/rel-$TAG}; LOG=${LOG:-$PWD/build_$TAG-cuda.log}; WORK=${WORK:-/tmp/ttkv}
echo "$(date -u +%FT%TZ) build start on $(hostname), $(nproc) cpus, $(nvcc --version | tail -1)" > $LOG
export DEBIAN_FRONTEND=noninteractive
if ! (apt-get update && apt-get install -y --no-install-recommends git ca-certificates cmake ninja-build libssl-dev) >> $LOG 2>&1; then
  echo "apt failed; cmake from GitHub" >> $LOG
  cd /tmp && python3 -c "import urllib.request; urllib.request.urlretrieve('https://github.com/Kitware/CMake/releases/download/v3.31.6/cmake-3.31.6-linux-x86_64.tar.gz', 'cmake.tgz')" 2>>$LOG \
    || wget -q -O cmake.tgz https://github.com/Kitware/CMake/releases/download/v3.31.6/cmake-3.31.6-linux-x86_64.tar.gz 2>>$LOG \
    || { echo BUILD_FAIL cmake-download >> $LOG; exit 1; }
  tar xzf cmake.tgz && export PATH=/tmp/cmake-3.31.6-linux-x86_64/bin:$PATH
fi
rm -rf $WORK && mkdir -p $WORK && cd $WORK && tar xzf $SRC || { echo BUILD_FAIL untar >> $LOG; exit 1; }
cmake -B build -DCMAKE_INSTALL_RPATH='$ORIGIN' -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DGGML_BACKEND_DL=ON \
  -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON -DGGML_CUDA=ON -DGGML_CUDA_NCCL=OFF \
  -DGGML_CUDA_CCCL_VERSION=v3.4.3 -DCMAKE_CUDA_ARCHITECTURES="75-real;80-real;86-real;89-real;90-real;120-real" \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DGGML_RPC=ON >> $LOG 2>&1 \
  || { echo BUILD_FAIL cmake >> $LOG; exit 1; }
cmake --build build --config Release -j "${JOBS:-$(nproc)}" >> $LOG 2>&1 || { echo BUILD_FAIL compile >> $LOG; exit 1; }
cp LICENSE ./build/bin/
mkdir -p $OUT ./cudart
tar -czf $OUT/llama-$TAG-bin-ubuntu-cuda-12.8-x64.tar.gz --transform "s,^\.,llama-$TAG," -C ./build/bin .
cp -L /usr/local/cuda/lib64/libcudart.so.12 /usr/local/cuda/lib64/libcublas.so.12 /usr/local/cuda/lib64/libcublasLt.so.12 ./cudart/
tar -czf $OUT/cudart-llama-$TAG-bin-ubuntu-cuda-12.8-x64.tar.gz --transform "s,^\.,cudart-llama-$TAG-bin-ubuntu-cuda-12.8-x64," -C ./cudart .
(cd $OUT && sha256sum *.tar.gz && ls -la) >> $LOG
echo "$(date -u +%FT%TZ) TTKV_CUDA_BUILD_OK" >> $LOG
