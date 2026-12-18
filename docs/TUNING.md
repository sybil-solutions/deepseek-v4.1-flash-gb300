# Tuning & Operations Guide

## Environment Variables Reference

### Hot/Cold MoE & Dynamic Expert Cache (`patches/hot_cold_uva_moe.py`, `patches/dynamic_expert_cache.py`)

| Variable | Default | Description |
|---|---:|---|
| `DSV41_HOT_COLD_PLAN` | `dynamic` | `dynamic` / `auto` for zero-config self-adapting cache, or path to a static JSON placement file (`{"vram_experts_by_layer": [...], "lpddr_experts_by_layer": [...]}`) |
| `DSV41_DYNAMIC_EXPERT_CACHE` | `0` (`1` if plan=`dynamic`) | Set `1` to enable live dynamic swapping even when seeding from a static JSON plan |
| `DSV41_DYNAMIC_HOT_PER_LAYER` | `268` | Hot experts kept in HBM3e per layer in `dynamic` mode (`268 × 40 = 10,720` hot / `116` cold per layer). Reduce to `256` (`10,240`) to free `~9.0 GiB` HBM for more KV blocks |
| `DSV41_DYNAMIC_POLL_INTERVAL` | `16` | Steady-state steps between async GPU→CPU counter snapshots |
| `DSV41_DYNAMIC_FAST_START_STEPS` | `48` | Initial steps using fast-start polling (`4` steps) and higher swap budget (`64`/step) for rapid cold-start convergence |
| `DSV41_DYNAMIC_EMA_DECAY` | `0.80` | Exponential decay applied per snapshot (lower = faster domain switching, higher = smoother) |
| `DSV41_DYNAMIC_HYSTERESIS` | `1.25` | Minimum `cold_ema / hot_ema` ratio required to trigger a swap (prevents thrashing) |
| `DSV41_DYNAMIC_MAX_SWAPS_PER_STEP` | `16` | Steady-state swap rate cap per step (`16 × ~105 µs ≈ 1.7 ms` max) |
| `DSV41_LOAD_HBM_LAYERS` | `23` | Number of leading layers kept in HBM during `load_weights` (remaining layers stage in pageable CPU RAM until per-layer swizzling) |

### Copy-Engine DMA Transport

| Variable | Default | Description |
|---|---:|---|
| `DSV41_PREFILL_DMA_PREFETCH` | `1` | Enable ALL-40L double-buffered `370.6 GB/s` Copy-Engine DMA prefetch for eager prefill |
| `DSV41_PREFILL_DMA_MIN_M` | `2048` | Minimum token count `M` to activate double-buffered prefill DMA |
| `DSV41_SPARSE_DECODE_DMA` | auto (`1` if `.so` exists) | Enable Breakable-FULL CUDA 13.2 `cudaMemcpyBatchAsync` active-only cold DMA |
| `DSV41_SPARSE_DMA_MIN_M` | `96` | Minimum token count `M` (`C >= 16` at `k=5`) for Breakable-FULL Sparse Batch DMA; smaller `M` uses zero-sync monolithic FULL CUDA graphs |
| `DSV41_DECODE_DMA_MIN_M` | `0` (`900` if no `.so`) | Pure-Python intra-layer whole-layer DMA fallback threshold when `libsparse_batch_dma.so` is not used |

### Two-Tier FP8 MLA KV Cache (`patches/lpddr_mla_kv.py`)

| Variable | Default | Description |
|---|---:|---|
| `DSV41_LPDDR_MLA_KV_GB` | `165` | Grace LPDDR5X UVA budget in GB (`165` → `887.8K` raw / `263.8K` net blocks = `33.8M` tokens, `18.63 GiB` HBM). Lower to `140` if you want `+2.8 GiB` extra HBM headroom |
| `DSV41_KV_TIER_MODE` | `dense_idx_hbm` | `dense_idx_hbm` (recommended), `all_idx_hbm`, or `mla_only` |
| `DSV41_SWA_LAYERS_PER_GROUP` | `0` | `0` keeps vLLM's stock 4 SWA groups (`11, 11, 11, 10` layers) |

---

## Tuning Profiles

### 1. Default Balanced (Best All-Around — Interactive + High Concurrency)
- `DSV41_HOT_COLD_PLAN=dynamic`, `DSV41_DYNAMIC_HOT_PER_LAYER=268`, `DSV41_LPDDR_MLA_KV_GB=165`, `libsparse_batch_dma.so` compiled (`DSV41_SPARSE_DMA_MIN_M=96`).
- Zero pre-profiling, ~6.6 GiB free HBM safety headroom, 33.8M KV tokens (`64.4× @ 512K`), adapts automatically across coding, prose, reasoning, and agent swarms.

### 2. Maximum KV Capacity (~120–158× 512K Contexts)
- Lower `DSV41_DYNAMIC_HOT_PER_LAYER=256` (frees `~9 GiB` HBM) and set `--max-num-batched-tokens 16384` (halves transient SWA/prefill reservation) with `DSV41_LPDDR_MLA_KV_GB=175`.
- Yields `~600K–650K` net Full-Attention blocks (`~77M–83M` KV tokens).

### 3. Pure-Python / Zero-Binary Mode
- Do not build `libsparse_batch_dma.so` (or set `DSV41_SPARSE_DECODE_DMA=0`).
- `scripts/serve.sh` automatically falls back to `DSV41_DECODE_DMA_MIN_M=900`, running 100% pure Python with monolithic FULL CUDA graphs across all batch sizes and ALL-40L Copy-Engine prefill prefetch.

---

## Rootless Docker & Troubleshooting

- **Rootless Docker:** Export `DOCKER_CONTEXT=rootless` and pass `--device "nvidia.com/gpu=<GPU-UUID>"` via `GPU_DEVICE="nvidia.com/gpu=<UUID>"` if CDI requires an explicit device UUID.
- **Startup OOM during `profile_adaptive_verification`:** Lower `DSV41_LPDDR_MLA_KV_GB` by `15–20` GB (e.g. `145`, saving `~2.3 GiB` HBM) or lower `DSV41_DYNAMIC_HOT_PER_LAYER` from `268` → `260` (saving `~5.6 GiB` HBM).
- **Check NUMA Node-1 spillover after boot:**
  ```bash
  grep -E "MemFree|Shmem:" /sys/devices/system/node/node0/meminfo /sys/devices/system/node/node1/meminfo
  ```
  `Node 1 Shmem` should be `0 kB`. If non-zero, ensure `scripts/evict_model_cache.py` ran against the exact `MODEL_DIR` before container launch.
- **Inspect live Dynamic Cache adaptation:**
  ```bash
  docker logs -f deepseek-v41-gb300 | grep dsv41-dyn-cache
  ```
  Watch `window_hot_hit` climb toward `95–99%+` within the first few seconds of any new workload.
