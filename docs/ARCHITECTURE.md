# Architecture Deep Dive — DeepSeek-V4.1-Flash-1214 on NVIDIA DGX Station GB300

This document explains how each runtime component in [`patches/`](../patches/) exploits the **NVIDIA Grace-Blackwell GB300** coherent memory hierarchy without modifying the upstream `vllm/vllm-openai:v0.35.0` container image or checkpoint weights.

---

## 1. GB300 Hardware & NUMA Topology

| Resource | NUMA Node | Usable Capacity | Measured Bandwidth | Role in This Stack |
|---|---|---:|---:|---|
| **Blackwell GB300 HBM3e** | Node 1 | `250.7 GiB` | `6,251 GB/s` | Hot MXFP4 experts (`~10,720`), dense weights, DSpark speculator, 4 dense MXFP4 indexer K layers, 2-slot DMA buffer, CUDA graphs |
| **Grace LPDDR5X** | Node 0 | `494.5 GiB` | `384 GB/s` NVLink-C2C (`370.6 GB/s` CE DMA) | Engram THP tables (`188.8 GiB`), cold MXFP4 expert pinned UVA arena (`80.7 GiB`), compressed FP8 MLA KV + candidate indexers + SWA (`153.7 GiB`) |

### The Node-1 Spillover Trap (`POSIX_FADV_DONTNEED`)
Because GB300 exposes HBM3e to Linux as NUMA Node 1 with default `zone_reclaim_mode=0`, loading `475 GiB` of `.safetensors` files fills Node 0 with clean Linux page cache. Subsequent `pin_memory()` allocations for cold experts or UVA KV then spill silently onto **Node 1 (HBM3e)** instead of evicting clean file cache on Node 0 — consuming tens of GiB of GPU VRAM.

Both [`scripts/evict_model_cache.py`](../scripts/evict_model_cache.py) and the internal `_evict_model_page_cache()` hooks in `hot_cold_uva_moe.py` and `lpddr_mla_kv.py` issue `POSIX_FADV_DONTNEED` on `/model/*` before pinned allocations, keeping Node-1 `Shmem` at **0 bytes**.

---

## 2. Per-Expert Hot-HBM3e / Cold-UVA Splitting & Single Pinned Arena

In DeepSeek-V4.1-Flash-1214 (`hidden=5120`, `intermediate=2304`), both `2 * inter = 4608` and `hidden = 5120` are exact multiples of `128`. Even after FlashInfer / TensorRT-LLM MXFP4 weight swizzling and block-scale interleaving, every expert along `dim 0` remains completely independent (`18,800,640 bytes/expert`).

Because FlashInfer's `TrtLlmMxfp4ExpertsModularBase` expects contiguous local expert ranges `[offset, offset + count)`, [`patches/hot_cold_uva_moe.py`](../patches/hot_cold_uva_moe.py):
1. Stages tail layers (`>= 23`) in plain pageable CPU RAM during `load_weights` (avoiding ~70 GiB of dead pinned slabs) and temporarily moves one layer at a time to HBM3e for fast TRT-LLM swizzling.
2. Permutes `dim 0` into `[0 .. K-1 (hot HBM3e) | K .. 383 (cold LPDDR5X)]` and builds a GPU lookup table `inv_perm_padded[385]` (`[0] = -1`, `[e+1] = physical_slot`).
3. Packs all cold experts across all 40 layers into **one single contiguous 4 KiB-aligned pinned Node-0 arena** (`_PinnedUvaArena`), eliminating ~65 GiB of PyTorch power-of-2 pinned caching allocator fragmentation.
4. Patches `device_loading_context` so split hot-HBM parameters (`_dsv41_hot_hbm=True`) are never copied back into pinned CPU RAM during context teardown.

At runtime, each MoE layer executes a branchless GPU remap `mapped = inv_perm_padded[topk_ids.clamp(-1, 383) + 1]`, runs Hot-HBM `(offset=0, count=K)` directly into `output`, runs Cold `(offset=K, count=384-K)` into a preallocated `cold_out` scratch buffer, and adds `output.add_(cold_out)` (shared experts run once in the caller).

---

## 3. Zero-Config Dynamic Hot/Cold Expert Cache

Static expert profiles overfit to the calibration domain (for example, a code-only placement causes creative prose at `C=1` to miss into cold LPDDR5X experts, doubling step latency).

[`patches/dynamic_expert_cache.py`](../patches/dynamic_expert_cache.py) eliminates static plans completely:

```text
Every forward step (inside captured FULL / PIECEWISE CUDA graphs):
  mapped_ids = inv_perm_padded[idx]
  counts_gpu[layer].index_add_(0, idx.reshape(-1), ones)   # ~2 us/layer, zero CPU sync

Between engine steps (GPUModelRunner.execute_model entry, on main_stream):
  1. Non-blocking async snapshot: counts_gpu (61 KiB) -> counts_cpu_pinned + zero_()
  2. When cudaEvent.query() is ready (ZERO stall): update scale-invariant per-expert EMA
  3. Pick highest-gain (cold_ema > hysteresis * hot_ema) pairs across all 40 layers
  4. Rate-limited in-place swap (e.g. <= 16 experts/step = ~1.6 ms):
       tmp_hbm   <- hot_hbm[i]          (~3 us @ 6,251 GB/s)
       hot_hbm[i] <- cold_pinned[j]     (~50 us @ 370.6 GB/s Copy Engine H2D)
       cold_pinned[j] <- tmp_hbm        (~50 us @ 370.6 GB/s Copy Engine D2H)
       inv_perm_padded <- updated_inv   (~0.2 us, ring-buffered pinned H2D)
```

### Why Captured CUDA Graphs Keep Working Untouched
- Every tensor pointer (`w1_hot`, `w1_cold`, `cold_cpu_pack`, `inv_perm_padded`) and shape remains **100% constant** for the lifetime of the server.
- Because `cold_pinned` is the exact physical memory backing `cold_uva`, swapping via the pinned CPU slice updates both the UVA view and the Copy-Engine DMA pack coherently in one operation.
- Swaps execute strictly on `main_stream` between steps after fencing `dma_stream`, guaranteeing zero races and **bit-exact (`max_diff = 0.0`)** equivalence before, during, and after every swap.
- Fast-start mode (`first 48 steps`, polling every `4` steps with up to `64` swaps/step) converges a cold start or sudden domain shift within **~1–2 seconds**.

---

## 4. Adaptive 3-Tier Cold-Expert Transport

Different batch sizes `M = active_requests × verify_width` have completely different C2C transfer economics:

| Token Count `M` | Concurrency (`k=5`) | Transport Tier | Why It Wins |
|---|---:|---|---|
| **`M < 96`** | `C = 1..8` | **Monolithic `CUDAGraphMode.FULL` + Direct UVA** | Zero graph breaks, zero CPU sync bubbles (`~11 ms/step` solo `C=1`) |
| **`96 <= M < 2048`** | `C = 16..196` | **Breakable-FULL + CUDA 13.2 `cudaMemcpyBatchAsync` Sparse Batch DMA** (when `libsparse_batch_dma.so` is built) | GPU writes a 256-bit active-cold bitmask to coherent Grace RAM (`1.5 µs`) before Hot-HBM MoE; Grace coalesces contiguous active runs into one `cudaMemcpyBatchAsync` at `370.6 GB/s` overlapped with 144-SM Hot-HBM MoE (`1.6×–2.1×` faster than UVA, `3,359 tok/s` peak pure decode; skips Cold MoE completely when `n_active == 0`) |
| **`M >= 2048`** | Eager Prefill | **ALL-40L Double-Buffered Prefill Copy-Engine DMA** (`2 × 2.24 GiB` HBM slots) | Prefetches layer `L+1`'s cold pack at `370.6 GB/s` overlapped 95%+ with layer `L`'s Hot-HBM MoE + attention, then executes Cold MoE from `6,251 GB/s` HBM3e (`92.6K tok/s` cold prefill) |

When `libsparse_batch_dma.so` is not compiled (100% pure Python mode), `M >= 900` automatically uses graph-safe intra-layer whole-layer Copy-Engine DMA (`DSV41_DECODE_DMA_MIN_M=900`).

---

## 5. Two-Tier HBM3e + Grace LPDDR5X FP8 MLA KV Cache (`dense_idx_hbm`)

DeepSeek-V4.1's `FlashMLAMegaAttnBackend` uses four physical KV cache groups:
- **4 Dense-Scan MXFP4 Lightning Indexer K layers (`L2, L8, L14, L20`):** Scanned across the full context on every decode step (`~22,528 B/block`). **Pinned in HBM3e (`6,251 GB/s`)** so dense indexing never saturates NVLink-C2C.
- **4 Compressed FP8 MLA KV source layers + 4 Candidate-Only Indexer K layers (`L24, L28, L32, L36`) + 43 SWA layers (`window=128`) + 3 Compressor states:** Only sparse selected top-k blocks or tiny 128-token windows are read per decode step (`185,856 B/block`). **Allocated in one contiguous pinned Node-0 UVA LPDDR5X buffer (`165 GB` budget)** exposed directly to `FlashMLAMegaAttnBackend` with zero changes to vLLM's block table or prefix-caching hashes.

This layout unlocks `887,784` raw blocks (`263.8K` net Full-Attention blocks = **33.8M KV tokens**, **64.4× 512K contexts**) using only `18.63 GiB` of HBM3e.
