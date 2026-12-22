"""Auto-loaded via PYTHONPATH=/work/patches inside vLLM 0.35.0 container.

Activates ONLY the hooks explicitly enabled by environment variables, leaving
stock baseline runs 100% untouched when unset:
  - DSV41_EXPERT_PROFILE_OUT=<path>  -> G001 GPU-only 40x384 expert profiler
  - DSV41_HOT_COLD_PLAN=<path>       -> G002 per-expert HBM/LPDDR5X UVA splitter
  - DSV41_LPDDR_MLA_KV_GB=<float>    -> G003 two-tier HBM+LPDDR5X UVA MLA KV cache
"""

import os
import sys


def _bootstrap() -> None:
    if os.environ.get("DSV41_EXPERT_PROFILE_OUT", "").strip():
        try:
            import expert_profiler_hook

            expert_profiler_hook.install()
        except Exception as exc:
            print(f"[sitecustomize] expert_profiler_hook failed: {exc}", file=sys.stderr, flush=True)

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

    if os.environ.get("DSV41_SAMPLER_CHUNK_SIZE", "").strip():
        try:
            import chunked_sampler

            chunked_sampler.install()
        except Exception as exc:
            print(f"[sitecustomize] chunked_sampler failed: {exc}", file=sys.stderr, flush=True)

    if os.environ.get("DSV41_FUSED_MEGA_MHC_FP8", "0").strip() == "1":
        try:
            import mega_mhc_fp8_fusion

            mega_mhc_fp8_fusion.install()
        except Exception as exc:
            print(f"[sitecustomize] mega_mhc_fp8_fusion failed: {exc}", file=sys.stderr, flush=True)

    if (
        os.environ.get("DSV41_FAST_QKV_NORM_QUANT", "0").strip() == "1"
        or os.environ.get("DSV41_CACHE_GLOBAL_TOPK", "0").strip() == "1"
        or os.environ.get("DSV41_USE_MEGA_GATE", "0").strip() == "1"
        or os.environ.get("DSV41_FAST_ENGRAM", "0").strip() == "1"
        or bool(os.environ.get("DSV41_MXFP8_DENSE_MODE", "").strip())
        or bool(os.environ.get("DSV41_PREFILL_CHUNK_SIZE", "").strip())
    ):
        try:
            import dsv41_attn_opt

            dsv41_attn_opt.install()
        except Exception as exc:
            print(f"[sitecustomize] dsv41_attn_opt failed: {exc}", file=sys.stderr, flush=True)

    if os.environ.get("DSV41_SCHED_PROF", "0").strip() == "1":
        try:
            import sched_prof

            sched_prof.install()
        except Exception as exc:
            print(f"[sitecustomize] sched_prof failed: {exc}", file=sys.stderr, flush=True)

    if os.environ.get("DSV41_FAST_KV_ADMISSION", "0").strip() == "1":
        try:
            import fast_kv_admission

            fast_kv_admission.install()
        except Exception as exc:
            print(f"[sitecustomize] fast_kv_admission failed: {exc}", file=sys.stderr, flush=True)

    if (
        os.environ.get("DSV41_FAST_KV_DECODE", "0").strip() == "1"
        or os.environ.get("DSV41_DEPRIORITIZE_DECODE_BLOCKS", "0").strip() == "1"
    ):
        try:
            import fast_kv_decode

            fast_kv_decode.install()
        except Exception as exc:
            print(f"[sitecustomize] fast_kv_decode failed: {exc}", file=sys.stderr, flush=True)

    if os.environ.get("DSV41_FAST_WORKER_PREP", "0").strip() == "1":
        try:
            import worker_prep_opt

            worker_prep_opt.install()
        except Exception as exc:
            print(f"[sitecustomize] worker_prep_opt failed: {exc}", file=sys.stderr, flush=True)

    if (
        os.environ.get("DSV41_TRIM_CACHED_NEW_REQ", "0").strip() == "1"
        or os.environ.get("DSV41_ADMISSION_PROF", "0").strip() == "1"
    ):
        try:
            import fast_admission

            fast_admission.install()
        except Exception as exc:
            print(f"[sitecustomize] fast_admission failed: {exc}", file=sys.stderr, flush=True)


_bootstrap()
