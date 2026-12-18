#!/usr/bin/env bash
# Launch DeepSeek-V4.1-Flash-1214 (510 GB, 512K context) on 1x NVIDIA DGX Station GB300
# using upstream vllm/vllm-openai:v0.35.0 (linux/arm64) with zero custom image builds.
#
# By default, boots with the Zero-Config Dynamic Hot/Cold Expert Cache
# (`DSV41_HOT_COLD_PLAN=dynamic`, 268 hot HBM3e / 116 cold Grace LPDDR5X per layer)
# so the GPU automatically learns and keeps your live workload's hottest experts in
# HBM3e (6,251 GB/s) without any offline profiling or static placement files.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# Required / configurable host settings
MODEL_DIR="${MODEL_DIR:-$HOME/models/DeepSeek-V4.1-Flash-1214}"
CACHE_DIR="${CACHE_DIR:-$HOME/.cache/vllm-gb300}"
IMAGE="${VLLM_IMAGE:-vllm/vllm-openai@sha256:4f8ede6850009b356bbc25ef0844dbde8fe2583d2b754968ce9776eb4b16e55b}"
CONTAINER_NAME="${CONTAINER_NAME:-deepseek-v41-gb300}"
HOST_BIND="${HOST_BIND:-127.0.0.1}"
HOST_PORT="${HOST_PORT:-18080}"
GPU_DEVICE="${GPU_DEVICE:-nvidia.com/gpu=all}"

# Placement & Dynamic Expert Cache settings (zero-config by default)
HOT_COLD_PLAN="${DSV41_HOT_COLD_PLAN:-dynamic}"
DYNAMIC_HOT_PER_LAYER="${DSV41_DYNAMIC_HOT_PER_LAYER:-268}"
DYNAMIC_POLL_INTERVAL="${DSV41_DYNAMIC_POLL_INTERVAL:-16}"
DYNAMIC_HYSTERESIS="${DSV41_DYNAMIC_HYSTERESIS:-1.25}"
DYNAMIC_MAX_SWAPS="${DSV41_DYNAMIC_MAX_SWAPS_PER_STEP:-16}"

# Two-tier HBM3e + Grace LPDDR5X FP8 MLA KV pool
LPDDR_KV_GB="${DSV41_LPDDR_MLA_KV_GB:-165}"
KV_TIER_MODE="${DSV41_KV_TIER_MODE:-dense_idx_hbm}"

# Optional CUDA 13.2 Sparse Batch DMA (auto-enabled if libsparse_batch_dma.so is built)
SPARSE_SO="${REPO_DIR}/patches/libsparse_batch_dma.so"
if [[ -z "${DSV41_SPARSE_DECODE_DMA:-}" ]]; then
  if [[ -f "$SPARSE_SO" ]]; then
    SPARSE_DECODE_DMA="1"
  else
    SPARSE_DECODE_DMA="0"
  fi
else
  SPARSE_DECODE_DMA="$DSV41_SPARSE_DECODE_DMA"
fi
SPARSE_DMA_MIN_M="${DSV41_SPARSE_DMA_MIN_M:-96}"
DECODE_DMA_MIN_M="${DSV41_DECODE_DMA_MIN_M:-$([[ "$SPARSE_DECODE_DMA" == "1" ]] && echo 0 || echo 900)}"

mkdir -p "$CACHE_DIR"
test -d "$MODEL_DIR" || {
  echo "ERROR: MODEL_DIR does not exist: $MODEL_DIR" >&2
  echo "Download deepseek-ai/DeepSeek-V4.1-Flash-1214 first and set MODEL_DIR=/path/to/weights" >&2
  exit 1
}

# Drop clean checkpoint page cache on NUMA Node 0 before launch to prevent Node-1 HBM spillover
python3 "${SCRIPT_DIR}/evict_model_cache.py" "$MODEL_DIR"

# Build optional extra mounts/env
EXTRA_ARGS=()
if [[ -n "${VLLM_API_KEY:-}" ]]; then
  EXTRA_ARGS+=(-e "VLLM_API_KEY=${VLLM_API_KEY}")
fi
if [[ "$HOT_COLD_PLAN" != "dynamic" && "$HOT_COLD_PLAN" != "auto" ]]; then
  test -f "$HOT_COLD_PLAN" || {
    echo "ERROR: Static placement file not found: $HOT_COLD_PLAN" >&2
    exit 1
  }
  PLAN_ABS="$(realpath "$HOT_COLD_PLAN")"
  EXTRA_ARGS+=(--mount "type=bind,src=${PLAN_ABS},dst=/work/plan.json,readonly")
  CONTAINER_PLAN="/work/plan.json"
else
  CONTAINER_PLAN="$HOT_COLD_PLAN"
fi
if [[ "$SPARSE_DECODE_DMA" == "1" ]]; then
  EXTRA_ARGS+=(
    -e "VLLM_DISABLE_SHARED_EXPERTS_STREAM=1"
    -e "DSV41_SPARSE_DECODE_DMA=1"
    -e "DSV41_SPARSE_DMA_MIN_M=${SPARSE_DMA_MIN_M}"
    -e "DSV41_SPARSE_DMA_MAX_COLD=128"
    -e "DSV41_SPARSE_DMA_MAX_LAYER=40"
    -e "DSV41_SPARSE_DMA_LIB=/work/patches/libsparse_batch_dma.so"
  )
fi

docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

echo "Launching ${CONTAINER_NAME} on ${HOST_BIND}:${HOST_PORT} (plan=${HOT_COLD_PLAN}, hot/L=${DYNAMIC_HOT_PER_LAYER}, kv_lpddr=${LPDDR_KV_GB}GB, sparse_dma=${SPARSE_DECODE_DMA})..."
exec docker run --rm --init --platform linux/arm64 \
  --name "$CONTAINER_NAME" \
  --device "$GPU_DEVICE" \
  -p "${HOST_BIND}:${HOST_PORT}:8000" \
  --shm-size 32g --ulimit memlock=-1 --ulimit stack=67108864 \
  --mount "type=bind,src=${MODEL_DIR},dst=/model,readonly" \
  --mount "type=bind,src=${CACHE_DIR},dst=/root/.cache" \
  --mount "type=bind,src=${REPO_DIR}/patches,dst=/work/patches,readonly" \
  -e HF_HUB_OFFLINE=1 \
  -e VLLM_NO_USAGE_STATS=1 \
  -e VLLM_USE_RUST_FRONTEND=1 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=9000 \
  -e MAX_JOBS=8 \
  -e PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:128,pinned_max_cached_size_mb:512 \
  -e PYTHONPATH=/work/patches \
  -e DSV41_MODEL_DIR=/model \
  -e DSV41_HOT_COLD_PLAN="$CONTAINER_PLAN" \
  -e DSV41_DYNAMIC_HOT_PER_LAYER="$DYNAMIC_HOT_PER_LAYER" \
  -e DSV41_DYNAMIC_POLL_INTERVAL="$DYNAMIC_POLL_INTERVAL" \
  -e DSV41_DYNAMIC_HYSTERESIS="$DYNAMIC_HYSTERESIS" \
  -e DSV41_DYNAMIC_MAX_SWAPS_PER_STEP="$DYNAMIC_MAX_SWAPS" \
  -e DSV41_HOT_COLD_DUAL_STREAM=0 \
  -e DSV41_PREFILL_DMA_PREFETCH=1 \
  -e DSV41_PREFILL_DMA_MIN_M=2048 \
  -e DSV41_PREFILL_DMA_MAX_COLD=128 \
  -e DSV41_PREFILL_DMA_MAX_LAYER=40 \
  -e DSV41_DECODE_DMA_MIN_M="$DECODE_DMA_MIN_M" \
  -e DSV41_DECODE_DMA_MAX_COLD=128 \
  -e DSV41_DECODE_DMA_MAX_LAYER=40 \
  -e DSV41_LPDDR_MLA_KV_GB="$LPDDR_KV_GB" \
  -e DSV41_KV_TIER_MODE="$KV_TIER_MODE" \
  -e DSV41_SWA_LAYERS_PER_GROUP=0 \
  "${EXTRA_ARGS[@]}" \
  --entrypoint vllm "$IMAGE" serve /model \
  --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --port 8000 --tensor-parallel-size 1 --tokenizer-mode deepseek_v41 \
  --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41 --enable-auto-tool-choice \
  --language-model-only --enable-prompt-tokens-details \
  --engram-config '{"cpu_offload":true,"use_thp":true}' \
  --offload-backend uva --cpu-offload-gb 120 \
  --cpu-offload-params routed_experts.w13_weight routed_experts.w2_weight \
  --max-model-len 524288 --gpu-memory-utilization 1.0 --kv-cache-dtype fp8_ds_mla \
  --max-num-seqs 196 --max-num-batched-tokens 32768 --long-prefill-token-threshold 0 \
  --attention-config '{"backend":"FLASHMLA_MEGA_ATTN_DSV41","indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}' \
  --compilation-config '{"max_prefill_cudagraph_capture_tokens":256,"decode_cudagraph_capture_request_sizes":[1,2,4,8,16,24,32,48,64,96,128,160,196],"max_decode_cudagraph_capture_requests":196,"max_decode_cudagraph_capture_tokens":1176}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"num_speculative_tokens_per_batch_size":[[1,196,5]],"draft_sample_method":"probabilistic","enable_adaptive_verification":true,"rejection_sample_method":"block","draft_lm_head_quantization":"fp8"}'
