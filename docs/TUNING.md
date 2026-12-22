# Tuning & Operations Guide (`v6`)

## Serving Profiles (`SERVE_MODE`)

| Setting | `SERVE_MODE=agent` (Default) | `SERVE_MODE=throughput` (`C=8,192`) | `SERVE_MODE=throughput` (`C=10,240`) |
|---|---|---|---|
| **Best For** | Interactive chat, coding, 512K multi-agent swarms (`C=1..196`; `5.06M–5.46M` TPM) | Maximum single-pass real wall (`98.88 s` / `42.4K/s`, `530 s` 5-pass) & peak (`54.3K/s`) | Maximum sustained client decode (`45.8K/s` / `2.746M` TPM, `585 s` 4-pass) |
| **Speculative Decoding** | DSpark `k=5` (`fp8` draft lm_head) | `k=0` (disabled) | `k=0` (disabled) |
| **Active SMs (`RESERVED_SMS`)** | `152` (`0`) | **`144` (`8`)** — `16×9` wave-balanced | **`144` (`8`)** — `1,300 W` TDP-optimal |
| **Cold Arena Backing** | Node-0 `512 MB` THP (`DSV41_ARENA_THP=1`) | Node-0 `512 MB` THP (`DSV41_ARENA_THP=1`) | Node-0 `512 MB` THP (`DSV41_ARENA_THP=1`) |
| **Hot MoE Engine** | TRT-LLM MXFP4 (`268` hot/L) | DeepGEMM MegaMoE (`232` hot/L) | DeepGEMM MegaMoE + Bresenham (`224` hot/L) |
| **KV Cache Tier** | Two-Tier HBM3e + `165 GB` Grace UVA (`33.8M` tok) | ALL-HBM3e FP8 (`~49 GiB`, `~270K` blks) | ALL-HBM3e FP8 (`~53 GiB`, `~292K` blks) |
| **Deterministic Transient Cap** | `KV_MARGIN=0.35` | `KV_MARGIN=0.45`, `MIN/MAX_TRANSIENT=4.42/4.44` | `KV_MARGIN=0.50`, `MIN/MAX_TRANSIENT=4.50/4.50` |
| **Decode CUDA Graphs** | `[1..196]` (`max_tokens=1176`) | `[1,16,4096,8192]` | `[1,16,5120,7680,10240]` |

---

## Key Environment Variables

### Hot/Cold MoE & Zero-Config Dynamic Cache (`patches/hot_cold_uva_moe.py`, `patches/dynamic_expert_cache.py`)

| Variable | Default (`agent` / `throughput`) | Description |
|---|---|---|
| `DSV41_HOT_COLD_PLAN` | `dynamic` | `dynamic`/`auto` for zero-config self-adapting cache, or path to a custom static JSON placement file (`{"vram_experts_by_layer": [...], "lpddr_experts_by_layer": [...]}`) |
| `DSV41_DYNAMIC_HOT_PER_LAYER` | `268` / `232` (`C=8K`) / `224` (`C=10K`) | Hot experts kept in HBM3e per layer in `dynamic` mode (`17.93 MiB`/expert × 40 layers = `0.70 GiB` per expert/L). Keep multiples of `16` in `[208, 240]` for DeepGEMM `BM=192` throughput mode |
| `DSV41_DYNAMIC_MODE` | `presence` / `union` | `presence` counts distinct steps touched; `union` tracks `P(t OR t-1)` matching predictive DMA bytes |
| `DSV41_DYNAMIC_HYSTERESIS` | `1.80` / `1.22` | Minimum `cold_ema / hot_ema` ratio required before triggering a swap |
| `DSV41_DYNAMIC_MAX_SWAPS_PER_STEP` | `8` / `12` | Steady-state swap rate cap per step (`~105–110 µs`/expert) |
| `DSV41_DYNAMIC_MAX_TOTAL_SWAPS` | `0` (unlimited) | Optional hard cap on total swaps after convergence (e.g., `600` for steady multi-agent workloads) |
| `DSV41_ARENA_THP` | `1` | Backs the cold expert arena with HBM-shielded Node-0 `512 MB` ARM64 Transparent HugePages (`+3.7%` CE-DMA BW, `-29%` to `-71%` exposed DMA, `0` Node-1 HBM spillover). Keep `lpddr_mla_kv.py` on `64 KB` pages for random SM UVA gathers |
| `FLASHINFER_TRTLLM_MOE_OVERLAP_RESERVED_SMS` | `0` (`152` SMs `agent`) / `8` (`144` SMs `throughput`) | Reserved SMs; `144` SMs (`8`) beats `152` SMs on 9/9 Cold-BMM shapes at `C=8K/10K` under GB300's `1,300 W` TDP cap |

### Copy-Engine DMA & SM103a Native Kernels (`patches/sparse_batch_dma.cu`)

| Variable | Default | Description |
|---|---|---|
| `DSV41_SPARSE_DECODE_DMA` | auto (`1` if `libsparse_batch_dma.so` exists) | Enables Breakable-FULL active-only cold DMA, 32-CTA `FusedRemap`, `FusedAdd3`, and SM103a fused QKV/Engram/Argmax |
| `DSV41_PRED_PREFETCH_MODE` | `0` (`agent`) / `10` (`throughput`) | `10` enables per-phase (`enc=68` / `dec=74`) predictive layer-to-layer prefetch with live-`M` drain gating |
| `DSV41_FUSED_FINALIZE_MODE` | `0` (`agent`) / `3` (`throughput`) | `3` enables fused cold-expert finalize kernel for high-`M` batches (`M >= 1536`) |
| `DSV41_FUSE_REMAP_PACK` | `1` | Fuses `FusedRemap` and active cold-mask packing in `libsparse_batch_dma.so` (eliminating 40 kernel launches/step) |
| `DSV41_PREFILL_DMA_MAX_LAYER` | `40` | Number of layers using double-buffered Copy-Engine prefill prefetch (keep `40` for full-depth prefill overlap!) |

### KV Cache & Safe Ramp Headroom (`patches/lpddr_mla_kv.py`)

| Variable | Default (`agent` / `C=8K` / `C=10K`) | Description |
|---|---|---|
| `DSV41_LPDDR_MLA_KV_GB` | `165` / `0` / `0` | Grace LPDDR5X UVA KV budget in GB (`0` = ALL-HBM3e FP8 KV) |
| `DSV41_KV_TIER_MODE` | `dense_idx_hbm` | Keeps dense-scan MXFP4 Lightning Indexer K layers in HBM3e while tiering MLA KV + candidate indexers + SWA to Grace |
| `DSV41_KV_MARGIN_FRACTION` | `0.35` / `0.45` / `0.50` | ExtensibleKVCache safety margin fraction |
| `DSV41_MIN_TRANSIENT_GIB` | unset / `4.42` / `4.50` | Minimum transient activation floor before KV commitment |
| `DSV41_MAX_TRANSIENT_GIB` | unset / `4.44` / `4.50` | Deterministic transient reservation cap eliminating PyTorch warmup reservation jitter (`+2K–6K` repeatable KV blocks) |

---

## Hard Operational Laws (Measured on GB300)

1. **Never drop transient headroom below `6.00 GiB` (`C=8,192`) or `6.33 GiB` (`C=10,240`) with `--max-num-batched-tokens 12288`:**
   Post-warmup lazy cold CUDA graphs (`DSV41_SPARSE_COLD_GRAPH=1`) allocate after `ExtensibleKVCache` commits KV blocks. Dropping below `6.00 / 6.33 GiB` starves TRT-LLM's `M=12,288` eager ramp workspace and triggers thousands of PyTorch `expandable_segments` allocation retries during prefill ramps.
2. **Never compile `sparse_batch_dma.cu` with `--use_fast_math`:**
   Use exact `-gencode=arch=compute_103a,code=sm_103a` (as in `scripts/build_sparse_dma.sh`) to preserve 100% bit-exact greedy equivalence.
3. **Never touch `DSV41_PREFILL_DMA_MAX_LAYER` below `40` in `agent` mode:**
   Dropping decoder layers off prefill DMA increases warm `C=196` TTFT by `~6 s`.

---

## Rootless Docker & Troubleshooting

- **Rootless Docker:** Export `DOCKER_CONTEXT=rootless` and set `GPU_DEVICE="nvidia.com/gpu=<GPU-UUID>"` if CDI requires an explicit device UUID.
- **Maximum KV Capacity (`agent` mode, up to `158×` 512K contexts):** Lower `DSV41_DYNAMIC_HOT_PER_LAYER=256` (frees `~9 GiB` HBM), keep `--max-num-batched-tokens 16384`, and set `DSV41_LPDDR_MLA_KV_GB=175`.
- **Check NUMA Node-1 spillover after boot:**
  ```bash
  grep -E "MemFree|Shmem:" /sys/devices/system/node/node0/meminfo /sys/devices/system/node/node1/meminfo
  ```
  `Node 1 Shmem` should be `0 kB`. If non-zero, ensure `scripts/evict_model_cache.py` ran against the exact `MODEL_DIR` before container launch.
- **Inspect live Dynamic Cache adaptation:**
  ```bash
  docker logs -f deepseek-v41-gb300 | grep dsv41-dyn-cache
  ```
- **Pure-Python / Zero-Binary Mode:** If you skip `./scripts/build_sparse_dma.sh`, `scripts/serve.sh` detects the missing `.so` files and runs cleanly in pure-Python mode with monolithic CUDA graphs and Copy-Engine prefill DMA.
