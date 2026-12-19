"""Auto-loaded via PYTHONPATH=/work/patches inside upstream vllm/vllm-openai:v0.35.0.

Activates only the hooks explicitly enabled by environment variables:
  - DSV41_HOT_COLD_PLAN=dynamic|<path.json>
      Hot-HBM3e / Cold-UVA Grace LPDDR5X MoE splitter + single contiguous pinned
      Node-0 arena + 370.6 GB/s Copy-Engine DMA prefetch + zero-config Dynamic
      Hot/Cold Expert Cache (when set to `dynamic` or `DSV41_DYNAMIC_EXPERT_CACHE=1`)
      + optional Breakable-FULL CUDA 13.2 Sparse Batch DMA.
  - DSV41_LPDDR_MLA_KV_GB=<float>
      Two-tier HBM3e + Node-0 pinned UVA Grace LPDDR5X FP8 MLA KV cache
      (`dense_idx_hbm`), with automatic page-cache eviction to prevent Node-1 HBM spillover.
"""

import os
import sys


def _bootstrap() -> None:
    if os.environ.get("DSV41_HOT_COLD_PLAN", "").strip():
        try:
            import hot_cold_uva_moe

            hot_cold_uva_moe.install()
        except Exception as exc:
            print(f"[sitecustomize] hot_cold_uva_moe failed: {exc}", file=sys.stderr, flush=True)

    if os.environ.get("DSV41_LPDDR_MLA_KV_GB", "").strip() or os.environ.get("DSV41_KV_MARGIN_FRACTION", "").strip():
        try:
            import lpddr_mla_kv

            lpddr_mla_kv.install()
        except Exception as exc:
            print(f"[sitecustomize] lpddr_mla_kv failed: {exc}", file=sys.stderr, flush=True)


_bootstrap()
