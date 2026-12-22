#!/usr/bin/env bash
# Launch DeepSeek-V4.1-Flash-1214 (510.3 GB, 512K context) on 1x NVIDIA DGX Station GB300
# using upstream vllm/vllm-openai:v0.35.0 (linux/arm64) with zero custom image builds.
#
# Two zero-config 100% lossless FP8 serving profiles (selected via SERVE_MODE):
#   SERVE_MODE=agent (default):
#     - Interactive & 512K multi-agent serving (DSpark k=5, 152 SMs, Two-Tier HBM3e/Grace FP8 KV
#       up to 33.8M-83.2M MLA tokens = 64x-159x @ 512K, C=1..196).
#     - Zero-config Dynamic Hot/Cold Expert Cache (268 hot HBM3e / 116 cold Grace per layer),
#       HBM-shielded Node-0 512MB ARM64 THP cold arena, 40-layer Copy-Engine Prefill DMA,
#       zero-HBM energy_hybrid_v2 dense MXFP8, full-range FUSED_MEGA_MHC_FP8 (256..24576),
#       fast_kv_admission v4, Fast QKV/Engram/MegaGate, and Decode-Block Deprioritization.
#   SERVE_MODE=throughput:
#     - Maximum 100% lossless FP8 high-concurrency batch decode (k=0, ALL-HBM3e FP8 KV ~49-53 GiB,
#       MAX_NUM_SEQS=8192 [default] or 10240, 0 preemptions).
#     - HBM-shielded Node-0 512MB ARM64 THP cold arena (365 GB/s CE-DMA, 0 Node-1 HBM spill) +
#       DeepGEMM Hot MegaMoE + 144-SM TDP-optimal TRT-LLM Cold MoE ([128,6/14] tactics) +
#       v4af Fused Remap+Pack + Mode-10 Predictive DMA + FF_MODE=3 + Striped Fused LM-Head Argmax +
#       Mega-mHC FP8 Fusion + fast_kv_admission v4 + CPython _dsv41_worker_prep C extension.
#     - Automatically selects verified TDP-optimal 144 SMs (RESERVED_SMS=8) and deterministic
#       transient ceilings (DSV41_MAX_TRANSIENT_GIB) eliminating warmup reservation jitter:
#         * MAX_NUM_SEQS <= 8192: 144 SMs, 4.42-4.44 GiB transient, 232 hot/L, [1,16,4096,8192] graphs
#         * MAX_NUM_SEQS >= 9216: 144 SMs, 4.50 GiB transient, 224 hot/L,
#           [1,16,5120,7680,10240] graphs + Bresenham MegaMoE scheduler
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

# Detect compiled native libraries (auto-enabled if built via ./scripts/build_sparse_dma.sh)
SPARSE_SO="${REPO_DIR}/patches/libsparse_batch_dma.so"
WORKER_PREP_SO="${REPO_DIR}/patches/_dsv41_worker_prep.so"
if [[ -z "${DSV41_SPARSE_DECODE_DMA:-}" ]]; then
  SPARSE_DECODE_DMA=$([[ -f "$SPARSE_SO" ]] && echo "1" || echo "0")
else
  SPARSE_DECODE_DMA="$DSV41_SPARSE_DECODE_DMA"
fi
FAST_WORKER_PREP="${DSV41_FAST_WORKER_PREP:-$([[ -f "$WORKER_PREP_SO" ]] && echo "1" || echo "0")}"
DECODE_DMA_MIN_M="${DSV41_DECODE_DMA_MIN_M:-$([[ "$SPARSE_DECODE_DMA" == "1" ]] && echo 0 || echo 900)}"

# Placement & Dynamic Expert Cache settings (zero-config by default)
HOT_COLD_PLAN="${DSV41_HOT_COLD_PLAN:-dynamic}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-$([[ "$SERVE_MODE" == "throughput" ]] && echo 8192 || echo 196)}"

if [[ "$SERVE_MODE" == "throughput" ]]; then
  IS_10K=$(( MAX_NUM_SEQS >= 9216 ? 1 : 0 ))
  if [[ "$IS_10K" == "1" ]]; then
    # C=10,240 profile: 144 SMs (16x9 wave-balanced under 1,300W TDP) + [128,6] Cold-BMM + 4.50 GiB deterministic transient cap
    DYNAMIC_HOT_PER_LAYER="${DSV41_DYNAMIC_HOT_PER_LAYER:-224}"
    KV_MARGIN_FRACTION="${DSV41_KV_MARGIN_FRACTION:-0.50}"
    MIN_TRANSIENT_GIB="${DSV41_MIN_TRANSIENT_GIB:-4.50}"
    MAX_TRANSIENT_GIB="${DSV41_MAX_TRANSIENT_GIB:-4.50}"
    RESERVED_SMS="${FLASHINFER_TRTLLM_MOE_OVERLAP_RESERVED_SMS:-8}"
    COLD_TACTIC_MAP="${DSV41_COLD_M3_TACTIC_MAP:-176:128,6;160:128,6;144:128,6;128:128,14}"
    PRED_FULL_M="${DSV41_PRED_MODE7_FULL_M:-9728}"
    DECODE_GRAPH_SIZES="${DECODE_GRAPH_SIZES:-1,16,5120,7680,${MAX_NUM_SEQS}}"
    MEGAMOE_CUH="${REPO_DIR}/patches/deepgemm/sm100_fp8_fp4_mega_moe_c10k.cuh"
    USE_BRESENHAM_SCHED="1"
    DG_CACHE_SUBDIR="dg_jit_v6_c10k"
  else
    # C=8,192 profile: 144 SMs (beats 152 SMs on 9/9 Cold-BMM shapes & -3.9s 5-pass A/B) + [128,6/14] + 4.44 GiB transient cap
    DYNAMIC_HOT_PER_LAYER="${DSV41_DYNAMIC_HOT_PER_LAYER:-232}"
    KV_MARGIN_FRACTION="${DSV41_KV_MARGIN_FRACTION:-0.45}"
    MIN_TRANSIENT_GIB="${DSV41_MIN_TRANSIENT_GIB:-4.42}"
    MAX_TRANSIENT_GIB="${DSV41_MAX_TRANSIENT_GIB:-4.44}"
    RESERVED_SMS="${FLASHINFER_TRTLLM_MOE_OVERLAP_RESERVED_SMS:-8}"
    COLD_TACTIC_MAP="${DSV41_COLD_M3_TACTIC_MAP:-160:128,14;144:128,6;128:128,14;112:128,14}"
    PRED_FULL_M="${DSV41_PRED_MODE7_FULL_M:-7680}"
    DECODE_GRAPH_SIZES="${DECODE_GRAPH_SIZES:-1,16,4096,${MAX_NUM_SEQS}}"
    MEGAMOE_CUH="${REPO_DIR}/patches/deepgemm/sm100_fp8_fp4_mega_moe_c8k.cuh"
    USE_BRESENHAM_SCHED="0"
    DG_CACHE_SUBDIR="dg_jit_v6_c8k"
  fi
  DYNAMIC_MODE="${DSV41_DYNAMIC_MODE:-union}"
  DYNAMIC_POLL_INTERVAL="${DSV41_DYNAMIC_POLL_INTERVAL:-16}"
  DYNAMIC_HYSTERESIS="${DSV41_DYNAMIC_HYSTERESIS:-1.22}"
  DYNAMIC_MAX_SWAPS="${DSV41_DYNAMIC_MAX_SWAPS_PER_STEP:-12}"
  DYNAMIC_FAST_SWAPS="${DSV41_DYNAMIC_FAST_SWAPS_PER_STEP:-16}"
  DYNAMIC_EMA_DECAY="${DSV41_DYNAMIC_EMA_DECAY:-0.92}"
  DYNAMIC_COOLDOWN="${DSV41_DYNAMIC_COOLDOWN_SNAPS:-4}"
  LPDDR_KV_GB="${DSV41_LPDDR_MLA_KV_GB:-0}"
  PREFILL_DMA_MIN_M="${DSV41_PREFILL_DMA_MIN_M:-99999}"
  SPARSE_DMA_MIN_M="${DSV41_SPARSE_DMA_MIN_M:-24}"
  MAX_COLD="${DSV41_MAX_COLD:-176}"
  CPU_OFFLOAD_GB="${CPU_OFFLOAD_GB:-140}"
else
  # 512K Agent / Interactive profile (DSpark k=5, 152 SMs, Two-Tier HBM3e/Grace FP8 KV)
  DYNAMIC_HOT_PER_LAYER="${DSV41_DYNAMIC_HOT_PER_LAYER:-268}"
  DYNAMIC_MODE="${DSV41_DYNAMIC_MODE:-presence}"
  DYNAMIC_POLL_INTERVAL="${DSV41_DYNAMIC_POLL_INTERVAL:-24}"
  DYNAMIC_HYSTERESIS="${DSV41_DYNAMIC_HYSTERESIS:-1.80}"
  DYNAMIC_MAX_SWAPS="${DSV41_DYNAMIC_MAX_SWAPS_PER_STEP:-8}"
  DYNAMIC_FAST_SWAPS="${DSV41_DYNAMIC_FAST_SWAPS_PER_STEP:-24}"
  DYNAMIC_EMA_DECAY="${DSV41_DYNAMIC_EMA_DECAY:-0.94}"
  DYNAMIC_COOLDOWN="${DSV41_DYNAMIC_COOLDOWN_SNAPS:-6}"
  LPDDR_KV_GB="${DSV41_LPDDR_MLA_KV_GB:-165}"
  KV_MARGIN_FRACTION="${DSV41_KV_MARGIN_FRACTION:-0.35}"
  MIN_TRANSIENT_GIB="${DSV41_MIN_TRANSIENT_GIB:-}"
  MAX_TRANSIENT_GIB="${DSV41_MAX_TRANSIENT_GIB:-}"
  RESERVED_SMS="${FLASHINFER_TRTLLM_MOE_OVERLAP_RESERVED_SMS:-0}"
  PREFILL_DMA_MIN_M="${DSV41_PREFILL_DMA_MIN_M:-2048}"
  SPARSE_DMA_MIN_M="${DSV41_SPARSE_DMA_MIN_M:-24}"
  MAX_COLD="${DSV41_MAX_COLD:-128}"
  CPU_OFFLOAD_GB="${CPU_OFFLOAD_GB:-120}"
  DG_CACHE_SUBDIR="dg_jit_v6_agent"
fi
KV_TIER_MODE="${DSV41_KV_TIER_MODE:-dense_idx_hbm}"
ARENA_THP="${DSV41_ARENA_THP:-1}"

mkdir -p "$CACHE_DIR" "$CACHE_DIR/$DG_CACHE_SUBDIR"
test -d "$MODEL_DIR" || {
  echo "ERROR: MODEL_DIR does not exist: $MODEL_DIR" >&2
  echo "Download deepseek-ai/DeepSeek-V4.1-Flash-1214 first and set MODEL_DIR=/path/to/weights" >&2
  exit 1
}

# Drop clean checkpoint page cache on NUMA Node 0 before launch to prevent Node-1 HBM spillover
python3 "${SCRIPT_DIR}/evict_model_cache.py" "$MODEL_DIR"

EXTRA_ARGS=()
if [[ -n "${VLLM_API_KEY:-}" ]]; then
  EXTRA_ARGS+=(-e "VLLM_API_KEY=${VLLM_API_KEY}")
fi
if [[ -n "${MIN_TRANSIENT_GIB:-}" ]]; then
  EXTRA_ARGS+=(-e "DSV41_MIN_TRANSIENT_GIB=${MIN_TRANSIENT_GIB}")
fi
if [[ -n "${MAX_TRANSIENT_GIB:-}" ]]; then
  EXTRA_ARGS+=(-e "DSV41_MAX_TRANSIENT_GIB=${MAX_TRANSIENT_GIB}")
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

# Common v6 EngineCore / KV / Arena hygiene (zero extra HBM)
DG_INCLUDE="/usr/local/lib/python3.14/dist-packages/vllm/third_party/deep_gemm/include/deep_gemm"
EXTRA_ARGS+=(
  --mount "type=bind,src=${REPO_DIR}/patches/deepgemm/sm100_mega_mhc_epilogue_fi.cuh,dst=${DG_INCLUDE}/epilogue/sm100_mega_mhc.cuh,readonly"
  --mount "type=bind,src=${REPO_DIR}/patches/deepgemm/sm100_mega_mhc_impl_ef.cuh,dst=${DG_INCLUDE}/impls/sm100_mega_mhc.cuh,readonly"
  -e "DG_JIT_CACHE_DIR=/root/.cache/${DG_CACHE_SUBDIR}"
  -e "DSV41_ARENA_THP=${ARENA_THP}"
  -e "FLASHINFER_TRTLLM_MOE_OVERLAP_RESERVED_SMS=${RESERVED_SMS}"
  -e "DSV41_MXFP8_DENSE_MODE=energy_hybrid_v2"
  -e "DSV41_MXFP8_DENSE_MIN_M=1536"
  -e "DSV41_FAST_KV_ADMISSION=1"
  -e "DSV41_FAST_KV_DECODE=1"
  -e "DSV41_DEPRIORITIZE_DECODE_BLOCKS=1"
  -e "DSV41_EC_GC_TUNE=1"
  -e "DSV41_WORKER_GC_TUNE=1"
  -e "DSV41_TRIM_CACHED_NEW_REQ=1"
  -e "DSV41_CACHE_GLOBAL_TOPK=1"
  -e "DSV41_USE_MEGA_GATE=1"
  -e "DSV41_MEGA_GATE_TEXT_ONLY=1"
)

if [[ "$SPARSE_DECODE_DMA" == "1" ]]; then
  EXTRA_ARGS+=(
    -e "VLLM_DISABLE_SHARED_EXPERTS_STREAM=1"
    -e "DSV41_DEFER_SHARED_OVERLAP=1"
    -e "DSV41_FUSED_ADD3=1"
    -e "DSV41_FUSED_REMAP=1"
    -e "DSV41_FUSE_REMAP_PACK=1"
    -e "DSV41_FUSE_SHARED_QUANT=1"
    -e "DSV41_FAST_QKV_NORM_QUANT=1"
    -e "DSV41_FAST_ENGRAM=1"
    -e "DSV41_FAST_ENGRAM_INLINE_MIN_M=0"
    -e "DSV41_FAST_ENGRAM_MAX_GRID=304"
    -e "DSV41_SPARSE_DECODE_DMA=1"
    -e "DSV41_SPARSE_DMA_MIN_M=${SPARSE_DMA_MIN_M}"
    -e "DSV41_SPARSE_DMA_MAX_COLD=${MAX_COLD}"
    -e "DSV41_SPARSE_DMA_MAX_LAYER=40"
    -e "DSV41_SPARSE_DMA_LIB=/work/patches/libsparse_batch_dma.so"
    -e "DSV41_SPARSE_COLD_GRAPH=1"
    -e "DSV41_SHARE_COLD_GRAPH_POOL=1"
    -e "DSV41_COND_DMA_MIN_M=0"
  )
fi

VLLM_MODE_ARGS=()
if [[ "$SERVE_MODE" == "throughput" ]]; then
  EXTRA_ARGS+=(
    --mount "type=bind,src=${MEGAMOE_CUH},dst=${DG_INCLUDE}/impls/sm100_fp8_fp4_mega_moe.cuh,readonly"
    --mount "type=bind,src=${REPO_DIR}/patches/deepgemm/sm100_bf16_gemm_lmh_argmax.cuh,dst=${DG_INCLUDE}/impls/sm100_bf16_gemm.cuh,readonly"
    -e "DSV41_EMBED_UVA=1"
    -e "DSV41_DYNAMIC_DMA_WEIGHTED=1"
    -e "DSV41_DYNAMIC_DECODE_MAX_M=${MAX_NUM_SEQS}"
    -e "DSV41_FUSED_MEGA_MHC_FP8=1"
    -e "DSV41_FUSED_MEGA_MHC_FP8_MIN_M=128"
    -e "DSV41_FUSED_MEGA_MHC_FP8_MAX_M=12288"
    -e "DSV41_FUSED_MEGA_MHC_FP8_CAPTURE_ONLY=0"
    -e "DSV41_FUSED_MEGA_MHC_FP8_ATTN_SKIP_BF16=1"
    -e "DSV41_PREFILL_CHUNK_SIZE=1"
    -e "VLLM_SPARSE_INDEXER_MAX_DECODE_LOGITS_MB=512"
    -e "DSV41_SAMPLER_CHUNK_SIZE=2048"
    -e "DSV41_SAMPLER_LIVE_CHUNK_SIZE=${MAX_NUM_SEQS}"
    -e "DSV41_FAST_GREEDY_ARGMAX=1"
  )
  if [[ "$USE_BRESENHAM_SCHED" == "1" ]]; then
    EXTRA_ARGS+=(
      --mount "type=bind,src=${REPO_DIR}/patches/deepgemm/mega_moe_scheduler_bresenham.cuh,dst=${DG_INCLUDE}/scheduler/mega_moe.cuh,readonly"
    )
  fi
  if [[ "$FAST_WORKER_PREP" == "1" ]]; then
    EXTRA_ARGS+=(
      -e "DSV41_FAST_WORKER_PREP=1"
      -e "DSV41_ASYNC_RPC_DEQUEUE=1"
    )
  fi
  if [[ "$SPARSE_DECODE_DMA" == "1" ]]; then
    EXTRA_ARGS+=(
      -e "DSV41_DEEPGEMM_HOT_MOE=1"
      -e "DSV41_DEEPGEMM_HOT_FUSE_SHARED=1"
      -e "DSV41_DEEPGEMM_HOT_FREE_ORIG_SHARED=1"
      -e "DSV41_DEEPGEMM_HOT_FAST_MATH=1"
      -e "DSV41_DEEPGEMM_HOT_MAX_M=12288"
      -e "DSV41_DEEPGEMM_HOT_ADD_SH_PRE_BREAK=1"
      -e "DSV41_ZERO_COPY_MHC_SYM=1"
      -e "DSV41_ZERO_COPY_SHARED_SF=1"
      -e "DSV41_FAST_ENGRAM_PREL0_CAP=12288"
      -e "DSV41_FUSED_DG_LM_HEAD_ARGMAX=1"
      -e "DSV41_HBM_STRIPED_LM_HEAD_STRIPES=2"
      -e "DSV41_HBM_STRIPED_LM_HEAD_GRAPH=1"
      -e "DSV41_EXPLICIT_UNCACHED_MOE_TACTICS=1"
      -e "DSV41_COLD_M3_TACTIC_MAP=${COLD_TACTIC_MAP}"
      -e "DSV41_COLD_M3_TACTIC_MIN_M=1536"
      -e "DSV41_COLD_M3_TACTIC_MAX_M=12288"
      -e "DSV41_COLD_M3_ALL26=1"
      -e "DSV41_FUSED_FINALIZE_MODE=3"
      -e "DSV41_FUSED_FINALIZE_MAX_M=12288"
      -e "DSV41_FI_PHASE3_END=10240"
      -e "DSV41_PRED_PREFETCH_MODE=10"
      -e "DSV41_PRED_MODE7_LIVE_M=1"
      -e "DSV41_PRED_MODE7_FULL_M=${PRED_FULL_M}"
      -e "DSV41_PRED_PREFETCH_MAX=74"
      -e "DSV41_M10_ENC_THRESH=68"
      -e "DSV41_M10_DEC_THRESH=74"
      -e "DSV41_M10_EMA_THRESH=256"
      -e "DSV41_PRED_PREFETCH_MIN=4"
    )
  fi
  VLLM_MODE_ARGS+=(
    --max-logprobs 0
    --no-swa-bounded-replay
    --async-scheduling-depth 4
    --stream-interval 32
    --max-num-seqs "$MAX_NUM_SEQS"
    --max-num-batched-tokens 12288
    --long-prefill-token-threshold 12288
    --compilation-config "{\"prefill_cudagraph_capture_token_sizes\":[],\"cudagraph_decoder_replay\":false,\"decode_cudagraph_capture_request_sizes\":[${DECODE_GRAPH_SIZES}],\"max_decode_cudagraph_capture_requests\":${MAX_NUM_SEQS},\"max_decode_cudagraph_capture_tokens\":${MAX_NUM_SEQS}}"
  )
else
  EXTRA_ARGS+=(
    -e "DSV41_FUSED_MEGA_MHC_FP8=1"
    -e "DSV41_FUSED_MEGA_MHC_FP8_MIN_M=256"
    -e "DSV41_FUSED_MEGA_MHC_FP8_MAX_M=24576"
    -e "DSV41_FUSED_MEGA_MHC_FP8_CAPTURE_ONLY=0"
    -e "DSV41_FUSED_MEGA_MHC_FP8_ATTN_SKIP_BF16=1"
  )
  if [[ "$SPARSE_DECODE_DMA" == "1" ]]; then
    EXTRA_ARGS+=(
      -e "DSV41_FAST_ENGRAM_PREL0_CAP=24576"
      -e "DSV41_FUSED_FINALIZE_MODE=0"
      -e "DSV41_FUSED_FINALIZE_MAX_M=0"
      -e "DSV41_PRED_PREFETCH_MODE=0"
    )
  fi
  VLLM_MODE_ARGS+=(
    --max-num-seqs "$MAX_NUM_SEQS"
    --max-num-batched-tokens 24576
    --long-prefill-token-threshold 12288
    --compilation-config "{\"max_prefill_cudagraph_capture_tokens\":256,\"decode_cudagraph_capture_request_sizes\":[1,2,3,4,6,8,12,16,20,24,32,48,64,96,128,160,${MAX_NUM_SEQS}],\"max_decode_cudagraph_capture_requests\":${MAX_NUM_SEQS},\"max_decode_cudagraph_capture_tokens\":$((MAX_NUM_SEQS * 6))}"
    --speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":5,\"num_speculative_tokens_per_batch_size\":[[1,${MAX_NUM_SEQS},5]],\"draft_sample_method\":\"probabilistic\",\"enable_adaptive_verification\":true,\"rejection_sample_method\":\"block\",\"draft_lm_head_quantization\":\"fp8\"}"
  )
fi

docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

echo "Launching ${CONTAINER_NAME} [mode=${SERVE_MODE}, C=${MAX_NUM_SEQS}, SMs=$((152 - RESERVED_SMS))] on ${HOST_BIND}:${HOST_PORT} (plan=${HOT_COLD_PLAN}, hot/L=${DYNAMIC_HOT_PER_LAYER}, kv_lpddr=${LPDDR_KV_GB}GB, sparse_dma=${SPARSE_DECODE_DMA}, c_worker_prep=${FAST_WORKER_PREP})..."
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
  -e PYTORCH_ALLOC_CONF=expandable_segments:True,pinned_max_round_threshold_mb:128,pinned_max_cached_size_mb:512 \
  -e PYTHONPATH=/work/patches \
  -e DSV41_MODEL_DIR=/model \
  -e DSV41_HOT_COLD_PLAN="$CONTAINER_PLAN" \
  -e DSV41_DYNAMIC_EXPERT_CACHE=1 \
  -e DSV41_DYNAMIC_MODE="$DYNAMIC_MODE" \
  -e DSV41_DYNAMIC_IGNORE_PREFILL=1 \
  -e DSV41_DYNAMIC_SEED_PRIOR=0.0025 \
  -e DSV41_DYNAMIC_HOT_PER_LAYER="$DYNAMIC_HOT_PER_LAYER" \
  -e DSV41_DYNAMIC_POLL_INTERVAL="$DYNAMIC_POLL_INTERVAL" \
  -e DSV41_DYNAMIC_FAST_START_STEPS=24 \
  -e DSV41_DYNAMIC_FAST_START_POLL=8 \
  -e DSV41_DYNAMIC_EMA_DECAY="$DYNAMIC_EMA_DECAY" \
  -e DSV41_DYNAMIC_HYSTERESIS="$DYNAMIC_HYSTERESIS" \
  -e DSV41_DYNAMIC_MAX_SWAPS_PER_STEP="$DYNAMIC_MAX_SWAPS" \
  -e DSV41_DYNAMIC_FAST_SWAPS_PER_STEP="$DYNAMIC_FAST_SWAPS" \
  -e DSV41_DYNAMIC_COOLDOWN_SNAPS="$DYNAMIC_COOLDOWN" \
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
  --language-model-only --enable-prompt-tokens-details --disable-uvicorn-access-log \
  --engram-config '{"cpu_offload":true,"use_thp":true}' \
  --offload-backend uva --cpu-offload-gb "$CPU_OFFLOAD_GB" \
  --cpu-offload-params routed_experts.w13_weight routed_experts.w2_weight \
  --max-model-len 524288 --gpu-memory-utilization 1.0 --kv-cache-dtype fp8_ds_mla \
  --attention-config '{"backend":"FLASHMLA_MEGA_ATTN_DSV41","indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}' \
  "${VLLM_MODE_ARGS[@]}"
