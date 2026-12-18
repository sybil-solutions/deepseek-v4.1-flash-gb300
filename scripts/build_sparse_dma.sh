#!/usr/bin/env bash
# Compile the optional CUDA 13.2 Sparse Batch DMA shared library (`libsparse_batch_dma.so`)
# targeting NVIDIA GB300 (`sm_103a`) inside the upstream vLLM 0.35.0 ARM64 container.
#
# No host CUDA toolkit is required. When present in `patches/libsparse_batch_dma.so`,
# `scripts/serve.sh` automatically enables Breakable-FULL active-only cold-expert DMA
# for high-concurrency decode (C >= 16 / M >= 96) while keeping monolithic FULL graphs
# for low-concurrency decode (M < 96).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
IMAGE="${VLLM_IMAGE:-vllm/vllm-openai@sha256:4f8ede6850009b356bbc25ef0844dbde8fe2583d2b754968ce9776eb4b16e55b}"
CUDA_ARCH="${CUDA_ARCH:-sm_103a}"

echo "Building libsparse_batch_dma.so (-arch=${CUDA_ARCH}) using ${IMAGE}..."
docker run --rm --platform linux/arm64 \
  --mount "type=bind,src=${REPO_DIR}/patches,dst=/work/patches" \
  --entrypoint bash "$IMAGE" -lc "
    set -euo pipefail
    nvcc -O3 -std=c++17 -arch=${CUDA_ARCH} --shared -Xcompiler -fPIC \
      /work/patches/sparse_batch_dma.cu \
      -o /work/patches/libsparse_batch_dma.so
    ls -lh /work/patches/libsparse_batch_dma.so
  "
echo "Done: ${REPO_DIR}/patches/libsparse_batch_dma.so"
