#!/usr/bin/env bash
# Launch DeepSeek-V4.1-Flash-1214 (510 GB, 512K context) on 1x NVIDIA DGX Station GB300
# using upstream vllm/vllm-openai:v0.35.0 (linux/arm64) with zero custom image builds.
#
# Two zero-config serving profiles (selected via SERVE_MODE):
#   SERVE_MODE=agent (default):
#     - Interactive & 512K multi-agent serving (DSpark k=5 + Two-Tier HBM3e/Grace FP8 KV
#       up to 33.8M–83.2M MLA tokens = 64x–159x @ 512K, C=1..196).
#     - Zero-config Dynamic Hot/Cold Expert Cache (268 hot HBM3e / 116 cold Grace per layer).
#   SERVE_MODE=throughput:
#     - Maximum lossless FP8 high-concurrency batch/decode throughput (k=0, ALL-HBM3e FP8 KV
#       12.76M–14.5M tokens, C up to 5,632–6,144, 0 preemptions, >37,700–38,100 tok/s / >2.26M TPM).
#     - Uses v4c 32-CTA FusedRemap + Eager Layer-Aware Predictive DMA + 40/40 Wrap Pred-Mode1
#       + 128-bit FusedAdd3 + --distributed-executor-backend mp + --async-scheduling-depth 3.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# Serving profile: "agent" (default, 512K + DSpark k=5) or "throughput" (max lossless batch decode, k=0)
SERVE_MODE="${SERVE_MODE:-agent}"
if [[ "$SERVE_MODE" != "agent" && "$SERVE_MODE" != "throughput" ]]; then
  echo "ERROR: SERVE_MODE must be 'agent' or 'throughput' (got: $SERVE_MODE)" >&2
  exit 1
fi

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
if [[ "$SERVE_MODE" == "throughput" ]]; then
  DYNAMIC_HOT_PER_LAYER="${DSV41_DYNAMIC_HOT_PER_LAYER:-256}"
  DYNAMIC_POLL_INTERVAL="${DSV41_DYNAMIC_POLL_INTERVAL:-24}"
  DYNAMIC_HYSTERESIS="${DSV41_DYNAMIC_HYSTERESIS:-1.80}"
  DYNAMIC_MAX_SWAPS="${DSV41_DYNAMIC_MAX_SWAPS_PER_STEP:-8}"
  LPDDR_KV_GB="${DSV41_LPDDR_MLA_KV_GB:-0}"
  KV_MARGIN_FRACTION="${DSV41_KV_MARGIN_FRACTION:-0.15}"
  PRED_PREFETCH_MODE="${DSV41_PRED_PREFETCH_MODE:-1}"
  PRED_PREFETCH_MAX="${DSV41_PRED_PREFETCH_MAX:-112}"
  PREFILL_DMA_MIN_M="${DSV41_PREFILL_DMA_MIN_M:-99999}"
  SPARSE_DMA_MIN_M="${DSV41_SPARSE_DMA_MIN_M:-24}"
  MAX_COLD="${DSV41_MAX_COLD:-144}"
else
  DYNAMIC_HOT_PER_LAYER="${DSV41_DYNAMIC_HOT_PER_LAYER:-268}"
  DYNAMIC_POLL_INTERVAL="${DSV41_DYNAMIC_POLL_INTERVAL:-24}"
  DYNAMIC_HYSTERESIS="${DSV41_DYNAMIC_HYSTERESIS:-1.80}"
  DYNAMIC_MAX_SWAPS="${DSV41_DYNAMIC_MAX_SWAPS_PER_STEP:-8}"
  LPDDR_KV_GB="${DSV41_LPDDR_MLA_KV_GB:-165}"
  KV_MARGIN_FRACTION="${DSV41_KV_MARGIN_FRACTION:-0.35}"
  PRED_PREFETCH_MODE="${DSV41_PRED_PREFETCH_MODE:-0}"
  PRED_PREFETCH_MAX="${DSV41_PRED_PREFETCH_MAX:-96}"
  PREFILL_DMA_MIN_M="${DSV41_PREFILL_DMA_MIN_M:-2048}"
  SPARSE_DMA_MIN_M="${DSV41_SPARSE_DMA_MIN_M:-24}"
  MAX_COLD="${DSV41_MAX_COLD:-128}"
fi
KV_TIER_MODE="${DSV41_KV_TIER_MODE:-dense_idx_hbm}"

# CUDA 13.2 Sparse Batch DMA + 32-CTA FusedRemap + FusedAdd3 (auto-enabled if built)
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
    -e "DSV41_DEFER_SHARED_OVERLAP=1"
    -e "DSV41_FUSED_ADD3=1"
    -e "DSV41_FUSED_REMAP=1"
    -e "DSV41_FI_PHASE3_END=8192"
    -e "DSV41_SPARSE_DECODE_DMA=1"
    -e "DSV41_SPARSE_DMA_MIN_M=${SPARSE_DMA_MIN_M}"
    -e "DSV41_SPARSE_DMA_MAX_COLD=${MAX_COLD}"
    -e "DSV41_SPARSE_DMA_MAX_LAYER=40"
    -e "DSV41_SPARSE_DMA_LIB=/work/patches/libsparse_batch_dma.so"
    -e "DSV41_SPARSE_COLD_GRAPH=1"
    -e "DSV41_PRED_PREFETCH_MODE=${PRED_PREFETCH_MODE}"
    -e "DSV41_PRED_PREFETCH_MAX=${PRED_PREFETCH_MAX}"
    -e "DSV41_PRED_PREFETCH_MIN=4"
    -e "DSV41_COND_DMA_MIN_M=0"
  )
fi

VLLM_MODE_ARGS=()
if [[ "$SERVE_MODE" == "throughput" ]]; then
  MAX_NUM_SEQS="${MAX_NUM_SEQS:-5632}"
  EXTRA_ARGS+=(-e "DSV41_DYNAMIC_DECODE_MAX_M=6656")
  VLLM_MODE_ARGS+=(
    --async-scheduling-depth 3
    --stream-interval 4
    --max-num-seqs "$MAX_NUM_SEQS"
    --max-num-batched-tokens 8192
    --long-prefill-token-threshold 6144
    --compilation-config "{\"prefill_cudagraph_capture_token_sizes\":[],\"cudagraph_decoder_replay\":false,\"decode_cudagraph_capture_request_sizes\":[1,16,${MAX_NUM_SEQS}],\"max_decode_cudagraph_capture_requests\":${MAX_NUM_SEQS},\"max_decode_cudagraph_capture_tokens\":${MAX_NUM_SEQS}}"
  )
else
  VLLM_MODE_ARGS+=(
    --max-num-seqs 196
    --max-num-batched-tokens 16384
    --long-prefill-token-threshold 0
    --compilation-config '{"max_prefill_cudagraph_capture_tokens":256,"decode_cudagraph_capture_request_sizes":[1,2,3,4,6,8,12,16,20,24,32,48,64,96,128,160,196],"max_decode_cudagraph_capture_requests":196,"max_decode_cudagraph_capture_tokens":1176}'
    --speculative-config '{"method":"dspark","num_speculative_tokens":5,"num_speculative_tokens_per_batch_size":[[1,196,5]],"draft_sample_method":"probabilistic","enable_adaptive_verification":true,"rejection_sample_method":"block","draft_lm_head_quantization":"fp8"}'
  )
fi

docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

echo "Launching ${CONTAINER_NAME} [mode=${SERVE_MODE}] on ${HOST_BIND}:${HOST_PORT} (plan=${HOT_COLD_PLAN}, hot/L=${DYNAMIC_HOT_PER_LAYER}, kv_lpddr=${LPDDR_KV_GB}GB, sparse_dma=${SPARSE_DECODE_DMA})..."
exec docker run --rm --init --platform linux/arm64 \
  --name "$CONTAINER_NAME" \
  --device "$GPU_DEVICE" \
  -p "${HOST_BIND}:${HOST_PORT}:8000" \
  --shm-size 32g --ulimit memlock=-1 --ulimit stack=67108864 --ulimit nofile=65536:65536 \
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
  -e DSV41_DYNAMIC_EXPERT_CACHE=1 \
  -e DSV41_DYNAMIC_MODE=presence \
  -e DSV41_DYNAMIC_IGNORE_PREFILL=1 \
  -e DSV41_DYNAMIC_SEED_PRIOR=0.0025 \
  -e DSV41_DYNAMIC_HOT_PER_LAYER="$DYNAMIC_HOT_PER_LAYER" \
  -e DSV41_DYNAMIC_POLL_INTERVAL="$DYNAMIC_POLL_INTERVAL" \
  -e DSV41_DYNAMIC_FAST_START_STEPS=24 \
  -e DSV41_DYNAMIC_FAST_START_POLL=8 \
  -e DSV41_DYNAMIC_EMA_DECAY=0.94 \
  -e DSV41_DYNAMIC_HYSTERESIS="$DYNAMIC_HYSTERESIS" \
  -e DSV41_DYNAMIC_MAX_SWAPS_PER_STEP="$DYNAMIC_MAX_SWAPS" \
  -e DSV41_DYNAMIC_FAST_SWAPS_PER_STEP=24 \
  -e DSV41_DYNAMIC_COOLDOWN_SNAPS=6 \
  -e DSV41_HOT_COLD_DUAL_STREAM=0 \
  -e DSV41_PREFILL_DMA_PREFETCH=1 \
  -e DSV41_PREFILL_DMA_MIN_M="$PREFILL_DMA_MIN_M" \
  -e DSV41_PREFILL_DMA_MAX_COLD="$MAX_COLD" \
  -e DSV41_PREFILL_DMA_MAX_LAYER=40 \
  -e DSV41_DECODE_DMA_MIN_M="$DECODE_DMA_MIN_M" \
  -e DSV41_DECODE_DMA_MAX_COLD="$MAX_COLD" \
  -e DSV41_DECODE_DMA_MAX_LAYER=40 \
  -e DSV41_LPDDR_MLA_KV_GB="$LPDDR_KV_GB" \
  -e DSV41_KV_TIER_MODE="$KV_TIER_MODE" \
  -e DSV41_KV_MARGIN_FRACTION="$KV_MARGIN_FRACTION" \
  -e DSV41_SWA_LAYERS_PER_GROUP=0 \
  "${EXTRA_ARGS[@]}" \
  --entrypoint vllm "$IMAGE" serve /model \
  --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --port 8000 --tensor-parallel-size 1 --distributed-executor-backend mp \
  --tokenizer-mode deepseek_v41 \
  --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41 --enable-auto-tool-choice \
  --language-model-only --enable-prompt-tokens-details \
  --engram-config '{"cpu_offload":true,"use_thp":true}' \
  --offload-backend uva --cpu-offload-gb 120 \
  --cpu-offload-params routed_experts.w13_weight routed_experts.w2_weight \
  --max-model-len 524288 --gpu-memory-utilization 1.0 --kv-cache-dtype fp8_ds_mla \
  --attention-config '{"backend":"FLASHMLA_MEGA_ATTN_DSV41","indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}' \
  "${VLLM_MODE_ARGS[@]}"
