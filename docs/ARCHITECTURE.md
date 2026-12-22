# Architecture Deep Dive — DeepSeek-V4.1-Flash-1214 on NVIDIA DGX Station GB300 (`v6`)

This document explains how each runtime component in [`patches/`](../patches/) exploits the **NVIDIA Grace-Blackwell GB300** (`sm_103a`) coherent memory hierarchy without modifying the upstream `vllm/vllm-openai:v0.35.0` container image or checkpoint weights.

---

## 1. GB300 Hardware, NUMA & `1,300 W` TDP Topology

| Resource | NUMA Node | Usable Capacity | Measured Bandwidth | Role in This Stack |
|---|---|---:|---:|---|
| **Blackwell GB300 HBM3e** (`152` SMs, `1,300 W` TDP) | Node 1 | `249.5–250.7 GiB` | `6,251 GB/s` | Hot MXFP4 experts (`~8,960–10,720`), dense weights, DSpark speculator (`agent` mode), HBM3e KV or dense indexer K layers, 2-slot DMA ping-pong buffer, CUDA graphs |
| **Grace LPDDR5X** | Node 0 | `494.5 GiB` | `384 GB/s` NVLink-C2C (`370.6 GB/s` CE DMA) | Engram THP tables (`188.8 GiB`), cold MXFP4 expert pinned UVA arena (`80–115 GiB`), compressed FP8 MLA KV + candidate indexers + SWA (`agent` mode, `100–165 GB`) |

### The Node-1 Spillover Trap (`POSIX_FADV_DONTNEED` + HBM-Shielded `512 MB` ARM64 THP)
Because GB300 exposes HBM3e to Linux as NUMA Node 1 with default `zone_reclaim_mode=0` and Ubuntu 24.04 ARM64 uses `64 KB` base pages / **`512 MB` hugepages**, two memory pitfalls occur:
1. Loading `475 GiB` of `.safetensors` files fills Node 0 with clean Linux page cache; subsequent `pin_memory()` allocations spill silently onto **Node 1 (HBM3e)**. Both [`scripts/evict_model_cache.py`](../scripts/evict_model_cache.py) and `_evict_model_page_cache()` issue `POSIX_FADV_DONTNEED` on `/model/*` before pinned allocations, keeping Node-1 `Shmem` at **0 bytes**.
2. Standard `pin_memory=True` backs the `67–113 GiB` cold expert arena with ~1.85M scattered `64 KB` pages (`352 GB/s` CE-DMA) while rootless Docker's default seccomp blocks `mbind` (`EPERM`). With `DSV41_ARENA_THP=1`, [`patches/hot_cold_uva_moe.py`](../patches/hot_cold_uva_moe.py) temporarily holds a GPU HBM shield tensor (`free_hbm - 2 GiB`) during `mmap + MADV_HUGEPAGE + pre-fault + MADV_COLLAPSE + cudaHostRegister`, forcing Linux to place `~135–225` contiguous `512 MB` hugepages strictly on Grace Node 0 (`HBM_spill <= 0 GiB`) with zero elevated privileges — lifting Copy-Engine DMA to **`365 GB/s` (`+3.7%`)**, slashing exposed DMA by `-29%` to `-71%` (`0.63 ms` @ `C=10,240`), and reclaiming `+2.5K` to `+18.4K` extra KV blocks!

### The `1,300 W` TDP & `144`-SM Wave-Balance Law
GB300 is power-capped at `1,300 W` with `152` SMs (`8 × 19`):
- In **`SERVE_MODE=agent` (`C=1..196`, ~`1,130 W`)**, using all **`152` SMs** (`FLASHINFER_TRTLLM_MOE_OVERLAP_RESERVED_SMS=0`) minimizes low-batch latency (`~11 ms/step` solo `C=1`).
- In **`SERVE_MODE=throughput` (`C=8,192` and `C=10,240`, pegged at the `1,300 W` rail)**, reserving 8 SMs (**`144 = 16 × 9` active SMs**, `RESERVED_SMS=8`) beats `152` SMs on **9/9 Cold-BMM shapes** (`-9` to `-18 µs/layer`!) via clean cooperative wave balance and higher sustained boost clocks, winning `-3.90 s` on exact 1-flag `C=8,192` A/B and enabling both **`45,760 tok/s` (`2.746M` TPM)** at `C=10,240` and **`98.88 s` (`530.0 s` 5-pass)** at `C=8,192`. `scripts/serve.sh` selects the optimal SM count and `[128,6/14]` Cold-BMM tactics automatically.

---

## 2. Hybrid DeepGEMM Hot MegaMoE + TRT-LLM Cold MoE & Single Pinned Arena

In DeepSeek-V4.1-Flash-1214 (`hidden=5120`, `intermediate=2304`), both `2 * inter = 4608` and `hidden = 5120` are exact multiples of `128`, so every MXFP4 routed expert along `dim 0` is completely independent (`18,800,640 bytes = 17.9297 MiB/expert`).

[`patches/hot_cold_uva_moe.py`](../patches/hot_cold_uva_moe.py):
1. Permutes `dim 0` into `[0 .. K-1 (hot HBM3e) | K .. 383 (cold LPDDR5X)]` and builds a GPU lookup table `inv_perm_padded[385]`.
2. Packs all cold experts across all 40 layers into **one single contiguous 4 KiB-aligned pinned Node-0 arena** (`_PinnedUvaArena`), eliminating ~65 GiB of PyTorch power-of-2 pinned allocator waste.
3. In **`SERVE_MODE=throughput`**, extracts hot experts + fused shared experts directly into **SM103a DeepGEMM MegaMoE** (`patches/deepgemm/sm100_fp8_fp4_mega_moe_*.cuh` + `mega_moe_scheduler_bresenham.cuh` at `C=10,240`), freeing the original TRT-LLM hot + shared tensors.
4. In **`SERVE_MODE=agent`** (`C=1..196`, DSpark `k=5`), runs both hot and cold partitions through `152`-SM FlashInfer TRT-LLM MXFP4 MoE for minimum low-batch latency (`~11 ms/step` solo `C=1`).

---

## 3. Zero-Config Dynamic Hot/Cold Expert Cache (with DeepGEMM ↔ TRT-LLM Bijective Swaps)

[`patches/dynamic_expert_cache.py`](../patches/dynamic_expert_cache.py) eliminates static profiling files across BOTH serving modes:

```text
Every forward step (inside captured CUDA graphs):
  mapped_ids = inv_perm_padded[idx]
  counts_gpu[layer].index_add_(0, idx.reshape(-1), ones)   # ~2 us/layer, zero host sync

Between engine steps (GPUModelRunner.execute_model entry, on main_stream):
  1. Non-blocking async snapshot: counts_gpu (61 KiB) -> counts_cpu_pinned + zero_()
  2. When cudaEvent.query() is ready (ZERO stall): update scale-invariant per-expert EMA
  3. Pick highest-gain (cold_ema > hysteresis * hot_ema) pairs across all 40 layers
  4. Rate-limited in-place swap (~105-110 us/expert over 370.6 GB/s Copy Engine):
       - TRT-LLM mode: direct HBM <-> pinned Grace slice swap
       - DeepGEMM Hot mode: 100% bit-exact bijective index_select converting between
         DeepGEMM UTCCP+interleaved hot layout and TRT-LLM cold arena layout
         (verified bit-for-bit on Layer 0 Expert 0 at server boot!)
       - Updates inv_perm_padded via ring-buffered pinned H2D (~0.2 us)
```

Because every tensor address and shape stays constant for the lifetime of the server, **all captured CUDA graphs keep replaying untouched with bit-exact (`max_diff = 0.0`) equivalence**.

---

## 4. Mode-10 Predictive Batch DMA & SM103a Kernel Pipeline (`patches/sparse_batch_dma.cu`)

| Workload / `M` | Transport Tier | How It Works |
|---|---|---|
| **`M < 24`** (`C=1..3` @ `k=5`) | **Monolithic FULL Graph + Direct UVA** | Zero graph breaks, zero CPU sync (`299 tok/s` solo `C=1`) |
| **`24 <= M < 2048`** (`C=4..196` @ `k=5`) | **Breakable-FULL + Active-Only `cudaMemcpyBatchAsync`** | 32-CTA `FusedRemap` publishes a 256-bit coherent cold bitmask (`1.5 µs`); Grace coalesces active experts into one `370.6 GB/s` Copy-Engine batch overlapped with Hot MoE + deferred shared experts, then `FusedAdd3` combines `hot + cold + shared` in one BF16 pass |
| **High-Concurrency Decode (`M = 4,096..10,240`)** | **Mode-10 Predictive Batch DMA + Fused `Remap+Pack` + `FF_MODE=3` + Striped Fused LM-Head Argmax** | Predicts active cold experts for layer `L+1` (wrapping `L39 → L0`) using separate encoder/decoder pressure thresholds (`enc=68`, `dec=74`) and live-`M` drain gating while `DSV41_FUSE_REMAP_PACK=1` eliminates 40 launches/step, hiding **`>99%` of C2C transport** behind DeepGEMM Hot MegaMoE (**`0.63 ms` exposed DMA across all 40 layers at `C=10,240` with Node-0 `512 MB` THP!**). `FF_MODE=3` fuses cold-expert finalization, while [`chunked_sampler.py`](../patches/chunked_sampler.py) runs a 2-stripe HBM-resident DeepGEMM BF16 LM-Head + Argmax CUDA graph (`sm100_bf16_gemm_lmh_argmax.cuh`). |
| **Long-Context Prefill (`M >= 2048` in `agent`)** | **ALL-40L Double-Buffered Prefill DMA** | Prefetches layer `L+1`'s cold pack across all 40 layers at `370.6 GB/s` overlapped with layer `L` compute (`92.6K tok/s` cold 350K prefill) |

---

## 5. Two-Tier FP8 MLA KV Cache & High-Concurrency EngineCore/Worker CPU Stack

- **Two-Tier KV (`SERVE_MODE=agent`, [`patches/lpddr_mla_kv.py`](../patches/lpddr_mla_kv.py)):** Keeps the 4 dense-scan MXFP4 Lightning Indexer K layers (`L2, L8, L14, L20`) in HBM3e (`6,251 GB/s`) while placing compressed FP8 MLA KV, candidate indexers, SWA (`window=128`), and compressor states into one contiguous Node-0 pinned UVA LPDDR5X pool (`165 GB` → `33.8M` KV tokens / `64.4× @ 512K`).
- **ALL-HBM3e FP8 KV (`SERVE_MODE=throughput`):** Commits `~48–52 GiB` (`261K–291.5K` physical blocks) strictly in HBM3e while enforcing safe transient headroom floors (`>=6.00 GiB` at `C=8,192`, `>=6.33 GiB` at `C=10,240`) so post-warmup lazy cold CUDA graphs never starve `M=12,288` eager ramp workspaces.
- **Zero-Bottleneck Scheduler & Worker Prep:**
  - [`patches/fast_kv_admission.py`](../patches/fast_kv_admission.py): Exact + parent-prefix chained block-hash memoization (`99.9%` hit), 6-group fast fresh-request `allocate_slots` (`100%` hit), and zero-null SWA block-table trimming — slashing 5-pass admission CPU by `-2.94 s` so every ramp step hides completely behind GPU execution.
  - [`patches/fast_kv_decode.py`](../patches/fast_kv_decode.py): Deprioritizes evicted decode blocks ahead of prompt-prefix blocks in vLLM's LRU free queue, achieving **`0` prompt-tail evictions (`99.90%` prefix hit)** across repeated `C=8,192` passes.
  - [`patches/worker_prep_opt.py`](../patches/worker_prep_opt.py) + [`patches/_dsv41_worker_prep.c`](../patches/_dsv41_worker_prep.c): Atomic CPython 3.14 C extension eliminating `25 ms` 10K-request block-boundary Worker spikes down to `0.3 ms`.
