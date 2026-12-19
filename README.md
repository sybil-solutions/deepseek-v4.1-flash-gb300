# DeepSeek-V4.1-Flash-1214 (512K Context) on 1× NVIDIA DGX Station GB300

Run the unmodified **510.3 GB** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) FP8/MXFP4 checkpoint at **full 512K context (`--max-model-len 524288`)** on a single **NVIDIA DGX Station GB300** (`252 GB HBM3e + 496 GB coherent Grace LPDDR5X`) using upstream **`vllm/vllm-openai:v0.35.0`** (`linux/arm64`) — **no custom Docker image build, no weight re-quantization, and no offline expert-profiling files required**.

Supports two zero-config **`100%` lossless FP8** serving profiles via `SERVE_MODE`:
- **`SERVE_MODE=agent` (default):** Interactive & 512K multi-agent serving (`DSpark k=5`, `C=1..196`, Two-Tier HBM3e + Grace LPDDR5X FP8 KV up to **`33.8M–83.2M` MLA tokens = `64.4×–158.7×` @ 512K**).
- **`SERVE_MODE=throughput`:** Maximum lossless FP8 high-concurrency batch/decode throughput (`k=0`, ALL-HBM3e FP8 KV `12.76M–14.5M` tokens, `C` up to `5,632–6,144`, `0` preemptions — up to **`38,662 tok/s` (`2,319,696` TPM) server peak** and **`34,326 tok/s` (`2,059,561` TPM) steady** on **1× desktop GB300**!).

---

## Why This Exists

`DeepSeek-V4.1-Flash-1214` is **510.3 GB** on disk (`40` MoE layers × `384` MXFP4 routed experts + `188.8 GiB` Engram tables + DSpark `k=5` speculator). On a single GB300 (`250.7 GiB` usable HBM3e @ `6,251 GB/s` + `494.5 GiB` coherent Grace LPDDR5X @ `384 GB/s` over NVLink-C2C):

- **Stock vLLM UVA offloading** spills entire MoE layers (`L0..13`) into LPDDR5X, caps KV cache at `~16×` 512K contexts, and wastes ~65 GiB of Node-0 RAM on power-of-2 pinned allocator slabs.
- **This toolkit** adds lightweight runtime hooks auto-loaded via `PYTHONPATH=/work/patches` inside the official upstream `vllm/vllm-openai:v0.35.0` image:
  1. **Zero-Config Dynamic Hot/Cold Expert Cache ([`patches/dynamic_expert_cache.py`](patches/dynamic_expert_cache.py)):** Starts with a uniform split (`268` hot HBM3e / `116` cold Grace LPDDR5X per layer) with **zero pre-fed JSON**, counts live routing on GPU inside captured CUDA graphs (`~2 µs/layer`), and swaps hot↔cold experts **in-place** over the `370.6 GB/s` NVLink-C2C Copy Engine (`~105 µs/expert`) without ever recapturing CUDA graphs or restarting the server. Automatically adapts within seconds whether you run coding, prose, math, reasoning, or tool-calling workloads.
  2. **Single Contiguous Pinned Node-0 Arena + ALL-40L Copy-Engine DMA Prefetch ([`patches/hot_cold_uva_moe.py`](patches/hot_cold_uva_moe.py)):** Packs all cold experts into one 4 KiB-aligned pinned Node-0 buffer (eliminating ~65 GiB of PyTorch allocator overhead) and overlaps cold-expert `cudaMemcpyAsync` H2D transfers (`370.6 GB/s`) with 144-SM Hot-HBM TRT-LLM MoE compute.
  3. **Two-Tier HBM3e + Grace LPDDR5X FP8 MLA KV Cache ([`patches/lpddr_mla_kv.py`](patches/lpddr_mla_kv.py)):** Keeps the 4 compact dense MXFP4 Lightning Indexer K layers in HBM3e (`22.5 KiB/block`) while tiering compressed FP8 MLA KV, candidate indexers, and SWA into Node-0 pinned UVA LPDDR5X (`165 GB` budget → **33.8M KV tokens**, **64.4× 512K contexts**, **zero Node-1 HBM spillover**).
  4. **CUDA 13.2 Sparse Batch DMA + 32-CTA `FusedRemap` + 128-bit `FusedAdd3` ([`patches/sparse_batch_dma.cu`](patches/sparse_batch_dma.cu)):**
     - **40/40 Wrap-Around Ping-Pong Predictive Prefetch (`Pred-Mode1`):** Predicts active cold experts across layers (`L → L+1`, including `L39 → L0` wrap-around) in both captured CUDA graphs and eager mixed admission (`~88%` recall, `0.31 ms` exposed DMA across 40 layers!), coalescing only active experts via `cudaMemcpyBatchAsync`.
     - **32-CTA `FusedRemap`:** Single-launch self-resetting static device scratch (`atomicExch` L2-coherent) fusing routing remap + distinct expert presence + 256-bit coherent cold bitmask publish (`4.2×–5.6×` faster than single-CTA: `0.365 ms` for 40 layers @ `M=5,632`, `100%` bit-exact).
     - **128-bit Vectorized `FusedAdd3` + Deferred Shared-Expert Overlap:** Runs `shared_experts` on the main stream while the Copy Engine transfers cold experts, then fuses `hot + cold + shared` in one HBM-bandwidth-bound BF16 pass (`1.47 ms` @ `M=5,632` = `100%` of `6.25 TB/s` ceiling, `0.0` max diff).

---

## GB300 Memory Map

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ GPU HBM3e (250.7 GiB usable @ 6,251 GB/s)                               │
│  ├── Hot Routed Experts (~10,720–10,752 MXFP4 experts)       ~191 GiB   │
│  ├── Dense Layers + Shared Experts + DSpark (FP8 lm_head)     ~11 GiB   │
│  ├── 2-Slot Copy-Engine DMA Double Buffer                    ~4.5 GiB   │
│  ├── Dense MXFP4 Lightning Indexer K (4 layers, 888K blks)  ~18.6 GiB   │
│  ├── CUDA Graphs (FULL + PIECEWISE + DSpark) + Runtime      ~19.0 GiB   │
│  └── Free Safety Headroom                                    ~6.6 GiB   │
├─────────────────────────────────────────────────────────────────────────┤
│ Grace LPDDR5X (494.5 GiB Node 0 @ 384 GB/s NVLink-C2C, 0 B HBM spill)   │
│  ├── Engram Embedding Tables (THP CPU Offload)             ~188.8 GiB   │
│  ├── Cold Routed Experts (single pinned UVA arena)          ~80.7 GiB   │
│  ├── Compressed FP8 MLA KV + Cand Indexers + SWA (UVA)     ~153.7 GiB   │
│  └── Free Node-0 OS & Page-Cache Headroom                   ~71.3 GiB   │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Quickstart

### 1. Prerequisites
- **Hardware:** 1× NVIDIA DGX Station GB300 (Ubuntu 24.04 ARM64, NVIDIA driver `595+`, Docker or rootless Docker with NVIDIA Container Toolkit).
- **Image:** Official upstream `vllm/vllm-openai:v0.35.0` (`linux/arm64`, pinned digest `vllm/vllm-openai@sha256:4f8ede6850009b356bbc25ef0844dbde8fe2583d2b754968ce9776eb4b16e55b`).
- **Weights:** Local directory containing `deepseek-ai/DeepSeek-V4.1-Flash-1214` (revision `1589ebaad349c28fa53ee02584ff0b48c1728522`, ~510.3 GB).

### 2. (Optional) Build CUDA 13.2 Sparse Batch DMA for High-Concurrency (`C >= 16`)

Skip this step if you want 100% pure Python with zero compiled binaries; run it once for `+47%` peak high-concurrency decode throughput (`C >= 16..196`):

```bash
./scripts/build_sparse_dma.sh
```

This compiles [`patches/sparse_batch_dma.cu`](patches/sparse_batch_dma.cu) → `patches/libsparse_batch_dma.so` (`-arch=sm_103a`) inside the vLLM container (no host CUDA toolkit needed).

### 3. Launch the Server (Zero-Config Dynamic Expert Cache)

**512K Agent / Interactive Mode (`SERVE_MODE=agent`, default — DSpark `k=5`, 2-tier HBM3e/Grace KV):**
```bash
# If using rootless Docker:
export DOCKER_CONTEXT=rootless

MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1214 \
HOST_PORT=18080 \
./scripts/serve.sh
```

**Max-Throughput High-Concurrency Mode (`SERVE_MODE=throughput` — `k=0`, ALL-HBM3e FP8 KV, `C=5,632`):**
```bash
SERVE_MODE=throughput \
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1214 \
HOST_PORT=18080 \
./scripts/serve.sh
```

Wait until `/health` returns HTTP `200` (~6–8 minutes on first cold load including JIT warmup and CUDA graph capture). The server listens on `http://127.0.0.1:18080/v1` (loopback only by default).

### 4. Verify End-to-End

```bash
./scripts/verify.sh
```

Runs 5 checks against the live endpoint: `/health`, `chat`, `reasoning`, `tool calling`, and a cold long-context needle-in-a-haystack prefill check (set `NEEDLE_REPEATS=12000` for ~350K cold prompt tokens).

---

## Measured Performance (1× NVIDIA DGX Station GB300, `100%` Lossless FP8, 512K Context)

All measurements use the unmodified official `DeepSeek-V4.1-Flash-1214` checkpoint (`fp8_ds_mla` KV, `0.00%` error rate, **`0` preemptions**, loopback OpenAI API, stock `1,300 W` TDP):

| Benchmark / Regime | Baseline (Stock vLLM 0.35.0 UVA) | Optimized GB300 Stack (`v4c`) | Gain |
|---|---:|---:|---:|
| **Max-Throughput `C=6,144` Pure Decode (`k=0`, ALL-HBM3e FP8 KV, `0` preempts)** | — | **`38,662 tok/s` (`2,319.7K` TPM) peak · `34,326 tok/s` (`2,059.6K` TPM) steady · `25,797 tok/s` (`1,547.8K` TPM) wall** | **`>2.31M` peak / `>2.05M` steady TPM on 1× GPU** |
| **Max-Throughput `C=5,632` Pure Decode (`k=0`, ALL-HBM3e FP8 KV, `0` preempts)** | — | **`37,732 tok/s` (`2,263.9K` TPM) peak · `33,717 tok/s` (`2,023.0K` TPM) steady · `26,051 tok/s` (`1,563.1K` TPM) wall** | **`2.88M` tokens in `110.7 s`, `0` preempts** |
| **KV Pool Capacity (`fp8_ds_mla`, 512K ctx)** | `8.58M` tok (`16.4×`) | **`33.8M–83.2M` tok (`64.4×–158.7×`)** | **`3.93×–9.68×`** |
| **Zero-Config Dynamic Cache `C=1` Creative Prose** (`local-ai-registry` 6-gate lab, `temp=0.8`) | — | **`172.6 tok/s`** (peaking **`197.3 tok/s` @ `99.69%` hot hit** after 10 s live adaptation) | **`+83.2%` vs static code map** |
| **351.9K Cold Context Needle Prefill** (`local-ai-registry` lab) | — | **`76,490–92,593 tok/s`** (`3.8–4.6 s`, exact needle) | — |
| **Solo `C=1` Code/Structured Decode** (`temp=0`, DSpark `k=5`) | — | **`294–299 tok/s`** (`~11 ms/step`) | — |
| **Sustained `C=196` Pure Decode** (`512 tok × 196`, ALL-HBM3e vs UVA-KV, DSpark `k=5`) | — | **`8,570 tok/s` (`514.2K` TPM) ALL-HBM3e · `6,027` wall / `6,804` steady (`361.6K` / `408.3K` TPM) UVA-KV** | **`34.7–43.7 tok/s`/user @ 196** |
| **High-Concurrency Warm Workload (`C=196`, 400 reqs, DSpark `k=5`)** | `925K` Blended / `21.4K` Decode TPM (`190.3 s` TTFT p50) | **`5.46M` Blended / `107.1K` Decode TPM** (`6.57 s` min TTFT p50) | **`5.91×` Blend / `4.99×` Dec / `29×` TTFT** |
| **True 0%-Cache Cold Prefill (`C=196`, DSpark `k=5`)** | `710K` Uncached TPM | **`2.80M` Uncached TPM** (`46.7K tok/s`) | **`3.95×`** |

> **Registry Recipe:** See [`sybil-solutions/local-ai-registry#734`](https://github.com/sybil-solutions/local-ai-registry/pull/734) for the 6-gate attested `local-ai-registry` entry (`dgx-station-gb300-252gb`).

---

## Repository Layout

| Path | Description |
|---|---|
| [`patches/sitecustomize.py`](patches/sitecustomize.py) | Auto-loaded hook bootstrap (`PYTHONPATH=/work/patches`) |
| [`patches/dynamic_expert_cache.py`](patches/dynamic_expert_cache.py) | Zero-config, CUDA-graph-safe Dynamic Hot/Cold Expert Cache (`~105 µs/swap`, bit-exact) |
| [`patches/hot_cold_uva_moe.py`](patches/hot_cold_uva_moe.py) | Hot-HBM3e / Cold-UVA LPDDR5X MoE splitter, single contiguous pinned arena, Copy-Engine DMA prefetch & hybrid graph manager |
| [`patches/lpddr_mla_kv.py`](patches/lpddr_mla_kv.py) | Two-tier HBM3e + Grace LPDDR5X FP8 MLA KV cache (`dense_idx_hbm`) + automatic page-cache eviction |
| [`patches/sparse_batch_dma.cu`](patches/sparse_batch_dma.cu) | Optional CUDA 13.2 `cudaMemcpyBatchAsync` active-only cold-expert DMA kernel (`sm_103a`) |
| [`scripts/serve.sh`](scripts/serve.sh) | One-command Docker launcher (`DSV41_HOT_COLD_PLAN=dynamic` by default) |
| [`scripts/build_sparse_dma.sh`](scripts/build_sparse_dma.sh) | Containerized `nvcc` builder for `libsparse_batch_dma.so` |
| [`scripts/evict_model_cache.py`](scripts/evict_model_cache.py) | Pre-launch `POSIX_FADV_DONTNEED` Node-0 page-cache evictor |
| [`scripts/verify.sh`](scripts/verify.sh) | 5-check live endpoint verifier (health, chat, reasoning, tools, cold long-context needle) |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Deep technical walkthrough of GB300 NUMA, Dynamic Cache, Copy-Engine DMA & Two-Tier KV |
| [`docs/TUNING.md`](docs/TUNING.md) | Environment variables, memory sizing, troubleshooting & rootless Docker notes |

---

## License

MIT — see [`LICENSE`](LICENSE).
