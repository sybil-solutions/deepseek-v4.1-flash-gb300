#!/usr/bin/env bash
# Compile the GB300 SM103a native runtime libraries inside the upstream vLLM 0.35.0 ARM64 container:
#   1. patches/libsparse_batch_dma.so  — CUDA 13.2 Sparse Batch DMA, 32-CTA FusedRemap,
#      Mode-10 Predictive Prefetch, FF_MODE=3 Fused Finalize, Fast QKV/Engram/Argmax (sm_103a, bit-exact)
#   2. patches/_dsv41_worker_prep.so   — CPython 3.14 C extension accelerating high-concurrency
#      Worker request/block-table prep loops (25 ms -> 0.3 ms)
#
# No host CUDA toolkit or matching host Python version is required.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
IMAGE="${VLLM_IMAGE:-vllm/vllm-openai@sha256:4f8ede6850009b356bbc25ef0844dbde8fe2583d2b754968ce9776eb4b16e55b}"
CUDA_GENCODE="${CUDA_GENCODE:-arch=compute_103a,code=sm_103a}"

echo "Building GB300 native libraries (-gencode=${CUDA_GENCODE}) using ${IMAGE}..."
docker run --rm --platform linux/arm64 \
  --mount "type=bind,src=${REPO_DIR}/patches,dst=/work/patches" \
  --entrypoint bash "$IMAGE" -lc "
    set -euo pipefail
    nvcc -O3 -std=c++17 -gencode=${CUDA_GENCODE} --shared -Xcompiler -fPIC \
      /work/patches/sparse_batch_dma.cu \
      -o /work/patches/libsparse_batch_dma.so

    PY_INC=\$(python3 -c 'import sysconfig; print(sysconfig.get_path(\"include\"))')
    gcc -O3 -shared -fPIC -I\"\${PY_INC}\" \
      /work/patches/_dsv41_worker_prep.c \
      -o /work/patches/_dsv41_worker_prep.so

    ls -lh /work/patches/libsparse_batch_dma.so /work/patches/_dsv41_worker_prep.so
  "
echo "Done: patches/libsparse_batch_dma.so and patches/_dsv41_worker_prep.so"
