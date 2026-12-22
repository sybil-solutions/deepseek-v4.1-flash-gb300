# DeepSeek-V4.1-Flash-1214 (512K Context) on 1× NVIDIA DGX Station GB300

Run the unmodified **510.3 GB** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) FP8/MXFP4 checkpoint at **full 512K context (`--max-model-len 524288`)** on a single **NVIDIA DGX Station GB300** (`252 GB HBM3e + 496 GB coherent Grace LPDDR5X`, stock `1,300 W` TDP) using upstream **`vllm/vllm-openai:v0.35.0`** (`linux/arm64`) — **no custom Docker image build, no weight re-quantization, and no offline expert-profiling files required**.

Supports two zero-config **`100%` bit-exact lossless FP8** serving profiles via `SERVE_MODE`:
- **`SERVE_MODE=agent` (default):** Interactive & 512K multi-agent serving (`DSpark k=5`, `152` SMs, `C=1..196`, Two-Tier HBM3e + Grace LPDDR5X FP8 KV up to **`33.8M–83.2M` MLA tokens = `64.4×–158.7×` @ 512K**). Reaches **`91,080 tok/s` (`5.46M` TPM)** warm blended, **`70,499 tok/s` (`4.23M` TPM)** mixed blended, **`92.6K tok/s`** cold 350K prefill, **`299 tok/s`** solo `C=1`, and **`8,569 tok/s` (`514K` TPM)** `C=196` pure decode.
- **`SERVE_MODE=throughput`:** Maximum lossless FP8 high-concurrency batch decode (`k=0`, ALL-HBM3e FP8 KV `~48–52 GiB`, `MAX_NUM_SEQS=8192` or `10240`, `0` preemptions). Reaches **`54,320 tok/s` (`3.26M` TPM) peak**, **`45,266 tok/s` (`2.716M` TPM) sustained client steady** at `C=10,240`, and **`99.74 s` end-to-end wall** (`42,054 tok/s` / `2.523M` TPM for `4.19M` completion tokens) at `C=8,192` on **1× desktop GB300**.

---

## Why This Exists

`DeepSeek-V4.1-Flash-1214` is **510.3 GB** on disk (`40` MoE layers × `384` MXFP4 routed experts + `188.8 GiB` Engram tables + DSpark `k=5` speculator). On a single GB300 (`249.5–250.7 GiB` usable HBM3e @ `6,251 GB/s`, `152` SMs, `1,300 W` TDP + `494.5 GiB` coherent Grace LPDDR5X @ `384 GB/s` NVLink-C2C):

- **Stock vLLM UVA offloading** spills entire MoE layers (`L0..13`) into LPDDR5X, caps KV cache at `~16×` 512K contexts, and wastes ~65 GiB of Node-0 RAM on power-of-2 pinned allocator slabs.
- **This `v5` runtime toolkit** auto-loads clean hooks via `PYTHONPATH=/work/patches` inside the official upstream `vllm/vllm-openai:v0.35.0` image:
  1. **Zero-Config Dynamic Hot/Cold Expert Cache ([`patches/dynamic_expert_cache.py`](patches/dynamic_expert_cache.py)):** Boots with a uniform split (`268` hot/L in `agent`, `232` hot/L @ `C=8K` or `224` hot/L @ `C=10K` in `throughput`) with **zero pre-fed JSON**, counts live routing on GPU inside captured CUDA graphs (`~2 µs/layer`), and swaps hot↔cold experts **in-place** over the `370.6 GB/s` Copy Engine (`~105–110 µs/expert`) — including **100% bit-exact bijective DeepGEMM ↔ TRT-LLM layout swaps** — without ever recapturing CUDA graphs or restarting the server.
  2. **DeepGEMM Hot MegaMoE + TRT-LLM Cold MoE Split ([`patches/hot_cold_uva_moe.py`](patches/hot_cold_uva_moe.py), [`patches/deepgemm/`](patches/deepgemm/)):** Runs HBM3e hot experts + fused shared experts through SM103a DeepGEMM MegaMoE (`sm100_fp8_fp4_mega_moe` + Bresenham scheduler at `C=10,240`) while streaming cold Grace LPDDR5X experts from a single contiguous 4 KiB-aligned pinned arena (`_PinnedUvaArena`) via Copy-Engine DMA into ping-pong HBM buffers for TRT-LLM Cold MoE (`FF_MODE=3`).
  3. **Mode-10 Predictive Batch DMA + SM103a Fused Kernels ([`patches/sparse_batch_dma.cu`](patches/sparse_batch_dma.cu)):**
     - **Mode-10 Per-Phase Predictive Prefetch:** Predicts active cold experts layer-to-layer (`L → L+1`, wrapping `L39 → L0`) with separate encoder/decoder thresholds and live-`M` drain gating, achieving **`0.91 ms` exposed DMA across all 40 layers** at `C=10,240` (`37/40` layers zero-stall!).
     - **32-CTA `FusedRemap`, 128-bit `FusedAdd3`, `FF_MODE=3` Fused Finalize, Fast QKV Norm+Quant, Fast Pre-L0 Engram, and Striped HBM Fused BF16 LM-Head + Argmax** (`patches/chunked_sampler.py`, `patches/dsv41_attn_opt.py`, `patches/mega_mhc_fp8_fusion.py`).
  4. **Two-Tier HBM3e + Grace LPDDR5X FP8 MLA KV Cache ([`patches/lpddr_mla_kv.py`](patches/lpddr_mla_kv.py)):** Keeps the 4 dense-scan MXFP4 Lightning Indexer K layers in HBM3e (`22.5 KiB/block`) while tiering compressed FP8 MLA KV, candidate indexers, and SWA into Node-0 pinned UVA LPDDR5X (`165 GB` budget → **33.8M–83.2M KV tokens**, **64×–159× 512K contexts**, **0 bytes Node-1 HBM spillover**).
  5. **High-Concurrency EngineCore & Worker CPU Elimination ([`patches/fast_kv_admission.py`](patches/fast_kv_admission.py), [`patches/fast_kv_decode.py`](patches/fast_kv_decode.py), [`patches/worker_prep_opt.py`](patches/worker_prep_opt.py), [`patches/_dsv41_worker_prep.c`](patches/_dsv41_worker_prep.c)):** Parent-prefix chained hash memoization (`99.9%` hit), 6-group fast slot allocation (`100%` hit), decode-block LRU deprioritization (preserving prompt-tail prefix blocks across passes), and a CPython 3.14 C extension slashing 10K-request Worker prep spikes from `25 ms` → `0.3 ms`.

---

## Quickstart

### 1. Prerequisites
- **Hardware:** 1× NVIDIA DGX Station GB300 (Ubuntu 24.04 ARM64, NVIDIA driver `595+`, Docker or rootless Docker with NVIDIA Container Toolkit).
- **Image:** Official upstream `vllm/vllm-openai:v0.35.0` (`linux/arm64`, pinned digest `vllm/vllm-openai@sha256:4f8ede6850009b356bbc25ef0844dbde8fe2583d2b754968ce9776eb4b16e55b`).
- **Weights:** Local directory containing `deepseek-ai/DeepSeek-V4.1-Flash-1214` (revision `1589ebaad349c28fa53ee02584ff0b48c1728522`, ~510.3 GB).

### 2. Build SM103a Native Libraries (Recommended — 15 seconds, no host CUDA needed)

```bash
./scripts/build_sparse_dma.sh
```

Compiles inside the upstream vLLM container:
- `patches/libsparse_batch_dma.so` (`nvcc -O3 -std=c++17 -gencode=arch=compute_103a,code=sm_103a`, 100% bit-exact without `--use_fast_math`)
- `patches/_dsv41_worker_prep.so` (`gcc -O3 -shared -fPIC` matching container CPython 3.14 ABI)

### 3. Launch the Server (Zero-Config Dynamic Expert Cache)

**Profile A — 512K Agent & Interactive Serving (`SERVE_MODE=agent`, default — DSpark `k=5`, `152` SMs, 2-tier HBM3e/Grace KV):**
```bash
# If using rootless Docker:
export DOCKER_CONTEXT=rootless

MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1214 \
HOST_PORT=18080 \
./scripts/serve.sh
```

**Profile B — Max-Throughput Batch Decode (`SERVE_MODE=throughput` — `k=0`, ALL-HBM3e FP8 KV, `C=8,192` or `C=10,240`):**
```bash
# C=8,192 (default: 152 SMs, 6.00 GiB safe ramp headroom, sub-100s wall class)
SERVE_MODE=throughput \
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1214 \
HOST_PORT=18080 \
./scripts/serve.sh

# C=10,240 (automatically switches to 1,300W TDP-optimal 144 SMs, 6.33 GiB headroom, Bresenham MegaMoE)
SERVE_MODE=throughput \
MAX_NUM_SEQS=10240 \
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1214 \
HOST_PORT=18080 \
./scripts/serve.sh
```

Wait until `/health` returns HTTP `200` (~6–8 minutes on cold start including safetensors load, DeepGEMM JIT, and CUDA graph capture). Listens on `http://127.0.0.1:18080/v1` (loopback only by default).

### 4. Verify End-to-End

```bash
./scripts/verify.sh
```

Runs 5 checks against the live endpoint: `/health`, `chat`, `reasoning`, `tool calling`, and a cold long-context needle-in-a-haystack prefill check (set `NEEDLE_REPEATS=12000` for ~350K cold prompt tokens).

---

## Measured Performance (1× NVIDIA DGX Station GB300, `100%` Lossless FP8, 512K Context)

All measurements use the unmodified official `DeepSeek-V4.1-Flash-1214` checkpoint (`fp8_ds_mla` KV, `0.00%` error rate, **`0` preemptions**, loopback OpenAI API, stock `1,300 W` TDP).

### Workload 1 — Interactive & 512K Multi-Agent Serving (`SERVE_MODE=agent`, DSpark `k=5`)

| Benchmark / Regime | Stock vLLM 0.35.0 UVA | GB300 `v5` Stack | Gain |
|---|---:|---:|---:|
| **Warm `C=196` Multi-Agent Replay (400 reqs, ~44.5K prompt)** | `15,417 tok/s` (`925K` TPM) · `21.4K` dec · `190.3 s` TTFT | **`91,080 tok/s` (`5.46M` TPM)** · **`107.1K` dec** · **`6.57 s` TTFT** | **`5.91×` Blend · `4.99×` Dec · `29×` TTFT** |
| **Mixed `C=196` Multi-Agent Replay (400 reqs, warm + cold)** | `13,658 tok/s` (`819K` TPM) | **`70,499 tok/s` (`4.23M` TPM)** · **`87.2K` dec** (`187.7 s` wall) | **`5.16×` Blended** |
| **Cold Uncached `C=196` Prefill (0% prefix cache)** | `11,833 tok/s` (`710K` TPM) | **`48,474 tok/s` (`2.91M` TPM)** | **`4.10×` Prefill** |
| **351.9K Single-Request Cold Context Needle Prefill** | — | **`76,490–92,593 tok/s`** (`3.8–4.6 s`, exact needle) | — |
| **Solo `C=1` Code / Structured Decode** (`temp=0`, DSpark `k=5`) | — | **`294–299 tok/s`** (`~11 ms/step`) | — |
| **Zero-Config Dynamic Cache `C=1` Creative Prose** (`temp=0.8`) | — | **`172.6 tok/s`** (peaking **`197.3 tok/s` @ `99.69%` hot hit**) | **`+83.2%` vs static code map** |
| **Sustained `C=196` Pure Decode** (`512 tok × 196`, ALL-HBM3e vs UVA-KV) | — | **`8,569 tok/s` (`514.2K` TPM) ALL-HBM3e** · **`6,804 tok/s` (`408.3K` TPM) UVA-KV** | **`34.7–43.7 tok/s`/user @ 196** |
| **KV Pool Capacity (`fp8_ds_mla`, 512K ctx)** | `8.58M` tok (`16.4×`) | **`33.8M–83.2M` tok (`64.4×–158.7×`)** | **`3.93×–9.68×`** |

### Workload 2 — Pure High-Concurrency Batch Decode (`SERVE_MODE=throughput`, `k=0`, ALL-HBM3e FP8 KV)

Measured on sustained `512`-token generation sweeps across `8,192` and `10,240` simultaneous requests (`4.19M–5.24M` completion tokens per pass, `0` preemptions, `100%` greedy exactness PASS):

| Metric | Concurrency | Measured (`tok/s`) | Measured (`TPM`) | Notes |
|---|---:|---:|---:|---|
| **Peak Engine Step Decode** | `8,192` | **`54,320 tok/s`** | **`3,259,200 TPM`** | `150.81 ms` strict pure step (`40/40` layers) |
| **Sustained Client Steady Decode** | `10,240` | **`45,266 tok/s`** | **`2,715,946 TPM`** | `226.22 ms` median TPOT, `144` SMs (`1,300 W` TDP-optimal), `0.91 ms` exposed DMA |
| **Sustained Client Steady Decode** | `8,192` | **`44,253 tok/s`** | **`2,655,168 TPM`** | `185.12 ms` median TPOT, `152` SMs |
| **End-to-End Real Wall (4.19M tokens)** | `8,192` | **`42,054 tok/s`** | **`2,523,221 TPM`** | **`99.74 s`** full pass including prefill ramp + drain (`542.2 s` 5-pass total) |
| **End-to-End Real Wall (5.24M tokens)** | `10,240` | **`37,116 tok/s`** | **`2,226,948 TPM`** | **`141.26 s`** full pass (`599.76 s` 4-pass total, `291.5K` HBM3e KV blocks) |

> **Registry Recipe:** See [`sybil-solutions/local-ai-registry#734`](https://github.com/sybil-solutions/local-ai-registry/pull/734) for the 6-gate attested `local-ai-registry` entry (`dgx-station-gb300-252gb`).

---

## Repository Layout

| Path | Description |
|---|---|
| [`patches/sitecustomize.py`](patches/sitecustomize.py) | Auto-loaded hook bootstrap (`PYTHONPATH=/work/patches`) |
| [`patches/dynamic_expert_cache.py`](patches/dynamic_expert_cache.py) | Zero-config CUDA-graph-safe Dynamic Hot/Cold Expert Cache (including bit-exact DeepGEMM ↔ TRT-LLM bijective swaps) |
| [`patches/hot_cold_uva_moe.py`](patches/hot_cold_uva_moe.py) | Hot-HBM3e (DeepGEMM or TRT-LLM) / Cold-UVA Grace MoE splitter, single contiguous pinned arena, Copy-Engine DMA & hybrid graph manager |
| [`patches/lpddr_mla_kv.py`](patches/lpddr_mla_kv.py) | Two-tier HBM3e + Grace LPDDR5X FP8 MLA KV cache (`dense_idx_hbm`) + ExtensibleKVCache headroom guard + page-cache eviction |
| [`patches/sparse_batch_dma.cu`](patches/sparse_batch_dma.cu) | CUDA 13.2 SM103a native library: Mode-10 predictive batch DMA, 32-CTA `FusedRemap`, `FusedAdd3`, `FF_MODE=3`, Fast QKV/Engram/Argmax |
| [`patches/deepgemm/`](patches/deepgemm/) | SM103a DeepGEMM `.cuh` kernels (`MegaMoE`, Bresenham scheduler, `Mega-mHC` epilogue/impl, Fused BF16 LM-Head Argmax) |
| [`patches/chunked_sampler.py`](patches/chunked_sampler.py) | Striped HBM Fused DeepGEMM BF16 LM-Head + Argmax CUDA graph |
| [`patches/dsv41_attn_opt.py`](patches/dsv41_attn_opt.py) | Fast QKV Norm+Quant, Cached Global TopK, Fast Pre-L0 Engram, Energy-Hybrid MXFP8 Dense, MegaGate |
| [`patches/mega_mhc_fp8_fusion.py`](patches/mega_mhc_fp8_fusion.py) | Fused Mega-mHC FP8 input quant skipping redundant BF16 attention materialization |
| [`patches/fast_kv_admission.py`](patches/fast_kv_admission.py) | `v4` EngineCore prefix-cache admission: parent-prefix hash memoization, 6-group fast slot allocation, zero-null SWA block-table trim |
| [`patches/fast_kv_decode.py`](patches/fast_kv_decode.py) | Fast decode block allocation & decode-block LRU deprioritization (protects prompt-tail prefix blocks) |
| [`patches/fast_admission.py`](patches/fast_admission.py) | Cached new-request token trimming (`DSV41_TRIM_CACHED_NEW_REQ=1`) |
| [`patches/worker_prep_opt.py`](patches/worker_prep_opt.py) + [`_dsv41_worker_prep.c`](patches/_dsv41_worker_prep.c) | CPython 3.14 C extension accelerating 8K–10K Worker request & block-table prep (`25 ms → 0.3 ms`) |
| [`scripts/serve.sh`](scripts/serve.sh) | One-command zero-config Docker launcher (`SERVE_MODE=agent` or `SERVE_MODE=throughput`) |
| [`scripts/build_sparse_dma.sh`](scripts/build_sparse_dma.sh) | Containerized builder for `libsparse_batch_dma.so` (`sm_103a`) and `_dsv41_worker_prep.so` |
| [`scripts/evict_model_cache.py`](scripts/evict_model_cache.py) | Pre-launch `POSIX_FADV_DONTNEED` Node-0 page-cache evictor |
| [`scripts/verify.sh`](scripts/verify.sh) | 5-check live endpoint verifier (health, chat, reasoning, tools, cold long-context needle) |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Technical walkthrough of GB300 NUMA, DeepGEMM/TRT-LLM split, Dynamic Cache, Mode-10 DMA & Two-Tier KV |
| [`docs/TUNING.md`](docs/TUNING.md) | Environment variables, SM/TDP laws, safe ramp headroom floors, troubleshooting & rootless Docker notes |

---

## License

MIT — see [`LICENSE`](LICENSE).
