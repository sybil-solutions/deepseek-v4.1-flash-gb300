"""Two-tier HBM3e + Node-0 Pinned UVA LPDDR5X KV Cache for DeepSeek-V4.1-Flash-1214
on DGX Station GB300 (vLLM 0.35.0).

Modes (`DSV41_KV_TIER_MODE`, default `dense_idx_hbm`):
  - `dense_idx_hbm` (RECOMMENDED — >= 196x @ 512K + frees ~14-18 GiB HBM for hot experts!):
      * HBM3e (`host_resident=False`): ONLY the 4 Dense-Scan MXFP4 Lightning Indexer K
        layers (`layers.{2,8,14,20}.attn.indexer.k_cache`, cr=[2,2,2,1] -> ONLY 22,528 B/block!).
      * Node-0 Pinned UVA LPDDR5X (`host_resident=True`):
          - 4 compressed MLA KV source layers (168,960 B FP8 or 87,040 B NVFP4)
          - 4 Decoder Candidate-Only MXFP4 Indexer K layers (`24,28,32,36`, 34,816 B,
            scoring only 2,048 candidate blocks of 8 tokens)
          - 43 SWA layers (`window=128`, ~0.57 GB/step)
          - 3 FP32 CompressorStateCache layers (1 block/req)
      * With `fp8_ds_mla` + stock 4 SWA groups (`DSV41_SWA_LAYERS_PER_GROUP=0`):
          hbm_bpb=22,528 B, uva_bpb=203,776 B -> 860K blocks in 18.0 GiB HBM + 175 GB UVA
          (110M actual Full-Attn tokens = 210x @ 512K actual, 140x worst-case reported).
      * With `nvfp4_ds_mla` + 6 SWA groups (`DSV41_SWA_LAYERS_PER_GROUP=7`):
          hbm_bpb=22,528 B, uva_bpb=121,856 B -> 1.43M blocks in 30.1 GiB HBM + 175 GB UVA
          (>= 199.5x @ 512K EVEN IN WORST-CASE REPORTED CONCURRENCY, 350x actual!).
  - `all_idx_hbm`:
      * HBM3e: ALL 8 MXFP4 Indexer K layers (~57,344 B/block).
      * Node-0 UVA: 4 MLA + 43 SWA + 3 Compressor.
  - `mla_only` (G003):
      * HBM3e: all 8 Indexer K + 43 SWA + 3 Compressor.
      * Node-0 UVA: ONLY 4 compressed MLA KV layers (168,960 B/block).

Activation:
  Set `DSV41_LPDDR_MLA_KV_GB=<float>` (e.g. `175`), optional `DSV41_KV_TIER_MODE`,
  and optional `DSV41_SWA_LAYERS_PER_GROUP=<int>` (`0` keeps stock 4 SWA groups).
"""

from __future__ import annotations

import math
import os
import re
import sys

import torch

_KV_PINNED_KEEPALIVE: list[torch.Tensor] = []
_INSTALLED = False

# DeepSeek-V4.1 dense-scan indexer source layer IDs (L24,28,32,36 are candidate-only)
DENSE_INDEXER_LAYERS = {2, 8, 14, 20}


def _round_up(x: int, align: int) -> int:
    if align <= 1:
        return x
    return ((x + align - 1) // align) * align


def _parse_layer_id(layer_name: str) -> int | None:
    m = re.search(r"\.layers\.(\d+)\.", layer_name)
    return int(m.group(1)) if m else None


def _is_compressed_mla_source_spec(spec, group) -> bool:
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    if not issubclass(group.manager_cls, FullAttentionManager):
        return False
    if not isinstance(spec, MLAAttentionSpec):
        return False
    return (
        getattr(spec, "model_version", None) == "deepseek_v4"
        and getattr(spec, "state_content_bytes", None) is not None
    )


def _is_uva_layer(layer_name: str, spec, group, mode: str) -> bool:
    """Decide whether a specific KV cache layer goes to Node-0 Pinned UVA LPDDR5X."""
    from vllm.v1.core.single_type_kv_cache_manager import (
        CircularBufferManager,
        FullAttentionManager,
        SlidingWindowManager,
    )

    if mode == "mla_only":
        return _is_compressed_mla_source_spec(spec, group)

    if mode in ("all_idx_hbm", "dense_idx_hbm"):
        # SWA (window=128) and Compressor (1 block/req) go to Node-0 UVA so HBM
        # block size is purely the compact MXFP4 Indexer K footprint!
        if issubclass(group.manager_cls, (SlidingWindowManager, CircularBufferManager)):
            return True
        if issubclass(group.manager_cls, FullAttentionManager):
            if _is_compressed_mla_source_spec(spec, group):
                return True
            if mode == "dense_idx_hbm" and "indexer" in layer_name:
                lid = _parse_layer_id(layer_name)
                if lid is not None and lid not in DENSE_INDEXER_LAYERS:
                    return True  # Candidate-only decoder indexer (24, 28, 32, 36) -> UVA
            return False  # Dense-scan MXFP4 Indexer K stays in HBM3e!
        return False

    raise ValueError(f"[dsv41-lpddr-mla-kv] Unknown DSV41_KV_TIER_MODE={mode!r}")


def _compute_two_tier_block_bytes(kv_cache_groups, layout, mode: str) -> tuple[int, int, list[str]]:
    """Return (hbm_bytes_per_block, uva_bytes_per_block, summary_lines) for BLHNC."""
    assert layout.is_block_outermost, (
        f"[dsv41-lpddr-mla-kv] Expected block-outermost layout (BLHNC), got {layout.name}"
    )
    max_hbm_group_bytes = 0
    max_uva_group_bytes = 0
    hbm_alignments: list[int] = [1]
    uva_alignments: list[int] = [1]
    summary: list[str] = []

    for gi, group in enumerate(kv_cache_groups):
        hbm_sum = 0
        uva_sum = 0
        hbm_n = 0
        uva_n = 0
        for lname, spec in group.kv_cache_specs.items():
            if _is_uva_layer(lname, spec, group, mode):
                uva_sum += spec.page_size_bytes
                uva_alignments.append(spec.get_block_stride_alignment())
                uva_n += 1
            else:
                hbm_sum += spec.page_size_bytes
                hbm_alignments.append(spec.get_block_stride_alignment())
                hbm_n += 1
        max_hbm_group_bytes = max(max_hbm_group_bytes, hbm_sum)
        max_uva_group_bytes = max(max_uva_group_bytes, uva_sum)
        summary.append(
            f"g{gi}({group.manager_cls.__name__[:4]},bs={group.block_size}):"
            f"HBM={hbm_n}L/{hbm_sum}B,UVA={uva_n}L/{uva_sum}B"
        )

    hbm_bpb = _round_up(max_hbm_group_bytes, math.lcm(*hbm_alignments)) if max_hbm_group_bytes > 0 else 0
    uva_bpb = _round_up(max_uva_group_bytes, math.lcm(*uva_alignments)) if max_uva_group_bytes > 0 else 0
    return hbm_bpb, uva_bpb, summary


def _install_margin_override() -> bool:
    margin_frac_str = os.environ.get("DSV41_KV_MARGIN_FRACTION", "").strip()
    min_transient_str = os.environ.get("DSV41_MIN_TRANSIENT_GIB", "").strip()
    max_transient_str = os.environ.get("DSV41_MAX_TRANSIENT_GIB", "").strip()
    if not margin_frac_str and not min_transient_str and not max_transient_str:
        return False
    custom_margin_frac = float(margin_frac_str) if margin_frac_str else None
    min_transient_gib = float(min_transient_str) if min_transient_str else 0.0
    min_transient_bytes = int(min_transient_gib * (1024 ** 3))
    max_transient_gib = float(max_transient_str) if max_transient_str else 0.0
    max_transient_bytes = int(max_transient_gib * (1024 ** 3))
    from vllm.v1.worker import extensible_kv_cache as ekv

    if getattr(ekv, "_dsv41_margin_patched", False):
        return True
    orig_measure_kv_cache_bytes = ekv.measure_kv_cache_bytes

    def wrapped_measure_kv_cache_bytes(*args, **kwargs):
        if custom_margin_frac is not None:
            kwargs["margin_fraction"] = custom_margin_frac
        if min_transient_bytes > 0 or max_transient_bytes > 0:
            cur_growth = int(kwargs.get("torch_reserve_growth_bytes", 0))
            peak_alloc = int(kwargs.get("peak_allocated_bytes", 0))
            if min_transient_bytes > 0 and cur_growth < min_transient_bytes:
                kwargs["torch_reserve_growth_bytes"] = min_transient_bytes
                print(
                    f"[dsv41-lpddr-mla-kv] Enforced DSV41_MIN_TRANSIENT_GIB={min_transient_gib:.2f} GiB "
                    f"(was {cur_growth / (1024**3):.2f} GiB) -> prevents warm-ramp expandable_segments thrashing!",
                    flush=True,
                )
            elif max_transient_bytes > 0 and cur_growth > max_transient_bytes:
                clamped = max(max_transient_bytes, peak_alloc)
                kwargs["torch_reserve_growth_bytes"] = clamped
                print(
                    f"[dsv41-lpddr-mla-kv] Capped DSV41_MAX_TRANSIENT_GIB={clamped / (1024**3):.2f} GiB "
                    f"(was {cur_growth / (1024**3):.2f} GiB, peak={peak_alloc / (1024**3):.2f} GiB) -> eliminates warmup reservation jitter!",
                    flush=True,
                )
        return orig_measure_kv_cache_bytes(*args, **kwargs)

    if custom_margin_frac is not None:
        ekv.KV_CACHE_MARGIN_FRACTION = custom_margin_frac
    ekv.measure_kv_cache_bytes = wrapped_measure_kv_cache_bytes
    ekv._dsv41_margin_patched = True
    print(
        f"[dsv41-lpddr-mla-kv] Overrode ExtensibleKVCache margin_fraction={custom_margin_frac}, "
        f"min_transient_gib={min_transient_gib:.2f}, max_transient_gib={max_transient_gib:.2f}",
        flush=True,
    )
    return True


def _install_swa_repack() -> bool:
    swa_layers_per_group = int(os.environ.get("DSV41_SWA_LAYERS_PER_GROUP", "0"))
    if swa_layers_per_group <= 0:
        return False
    from vllm.v1.core import kv_cache_planning
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
    from vllm.v1.kv_cache_interface import KVCacheGroup

    if getattr(kv_cache_planning, "_dsv41_swa_repack_patched", False):
        return True
    orig_packed_groups = kv_cache_planning._get_packed_kv_cache_groups

    def wrapped_packed_groups(vllm_config, layer_configs):
        groups = orig_packed_groups(vllm_config, layer_configs)
        if not groups:
            return groups
        has_mla = any(
            _is_compressed_mla_source_spec(spec, g)
            for g in groups
            for spec in g.kv_cache_specs.values()
        )
        if not has_mla:
            return groups
        new_groups: list[KVCacheGroup] = []
        swa_buckets: dict[tuple, list[str]] = {}
        for g in groups:
            if issubclass(g.manager_cls, SlidingWindowManager):
                for n in g.layer_names:
                    lc = layer_configs[n]
                    key = (lc.manager_cls, lc.manager_config, lc.spec, lc.is_draft)
                    swa_buckets.setdefault(key, []).append(n)
            else:
                new_groups.append(g)
        swa_groups: list[KVCacheGroup] = []
        for names in swa_buckets.values():
            for start in range(0, len(names), swa_layers_per_group):
                chunk = names[start : start + swa_layers_per_group]
                swa_groups.append(
                    KVCacheGroup.from_layers({n: layer_configs[n] for n in chunk})
                )
        final_groups = swa_groups + new_groups
        print(
            f"[dsv41-lpddr-mla-kv] SWA repacked: {len(groups)} -> {len(final_groups)} groups "
            f"(swa_groups={len(swa_groups)}, swa_layers_per_group={swa_layers_per_group})",
            flush=True,
        )
        return final_groups

    kv_cache_planning._get_packed_kv_cache_groups = wrapped_packed_groups
    kv_cache_planning._dsv41_swa_repack_patched = True
    return True


def install() -> bool:
    _install_margin_override()
    _install_swa_repack()
    gb_str = os.environ.get("DSV41_LPDDR_MLA_KV_GB", "").strip()
    if not gb_str:
        return False
    lpddr_gb = float(gb_str)
    if lpddr_gb <= 0:
        return False

    global _INSTALLED
    if _INSTALLED:
        return True
    _INSTALLED = True

    lpddr_budget_bytes = int(lpddr_gb * 1e9)
    mode = os.environ.get("DSV41_KV_TIER_MODE", "dense_idx_hbm").strip()
    swa_layers_per_group = int(os.environ.get("DSV41_SWA_LAYERS_PER_GROUP", "0"))

    from vllm.v1.core import kv_cache_planning
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor
    from vllm.v1.worker import utils as wutils
    from vllm.v1.worker.gpu import attn_utils
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    # 1. Patch KVCacheConfig.num_blocks_of so host_resident tensors without HiSparse
    #    use self.num_blocks (1:1 shared block IDs with HBM Indexer K).
    orig_num_blocks_of = KVCacheConfig.num_blocks_of

    def wrapped_num_blocks_of(self, tensor: KVCacheTensor) -> int:
        if tensor.host_resident and self.hisparse_host_num_blocks is None:
            return self.num_blocks
        return orig_num_blocks_of(self, tensor)

    KVCacheConfig.num_blocks_of = wrapped_num_blocks_of

    # 3. Patch get_kv_cache_config_from_groups to split HBM vs UVA layers per layer_name!
    orig_from_groups = kv_cache_planning.get_kv_cache_config_from_groups

    def wrapped_from_groups(vllm_config, kv_cache_groups, num_blocks: int) -> KVCacheConfig:
        if not kv_cache_groups or vllm_config.attention_config.hisparse_config is not None:
            return orig_from_groups(vllm_config, kv_cache_groups, num_blocks)

        has_mla = any(
            _is_compressed_mla_source_spec(spec, g)
            for g in kv_cache_groups
            for spec in g.kv_cache_specs.values()
        )
        if not has_mla:
            return orig_from_groups(vllm_config, kv_cache_groups, num_blocks)

        layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
        kv_cache_planning.validate_kv_cache_layout(layout, kv_cache_groups)
        hbm_bpb, uva_bpb, _ = _compute_two_tier_block_bytes(kv_cache_groups, layout, mode)
        assert hbm_bpb > 0 and uva_bpb > 0, (
            f"[dsv41-lpddr-mla-kv] Unexpected block bytes hbm={hbm_bpb}, uva={uva_bpb}"
        )

        hbm_size = hbm_bpb * num_blocks
        uva_size = uva_bpb * num_blocks

        kv_cache_tensors: list[KVCacheTensor] = []
        for group in kv_cache_groups:
            hbm_offset = 0
            uva_offset = 0
            for spec, layer_names in kv_cache_planning._group_layers_by_spec(group).items():
                hbm_names = [n for n in layer_names if not _is_uva_layer(n, spec, group, mode)]
                uva_names = [n for n in layer_names if _is_uva_layer(n, spec, group, mode)]

                for sub_names, is_uva in ((hbm_names, False), (uva_names, True)):
                    if not sub_names:
                        continue
                    block_stride = uva_bpb if is_uva else hbm_bpb
                    total_size = uva_size if is_uva else hbm_size
                    byte_offset = uva_offset if is_uva else hbm_offset

                    layer_stride, block_stride, _, _, _ = kv_cache_planning.compute_layout_strides(
                        spec,
                        num_blocks,
                        len(sub_names),
                        layout,
                        fixed_strides=(None, block_stride, None, None, None),
                    )
                    kv_cache_tensors.append(
                        KVCacheTensor(
                            size=total_size,
                            layers=sub_names,
                            layer_stride=layer_stride,
                            block_stride=block_stride,
                            offset=byte_offset,
                            host_resident=is_uva,
                        )
                    )
                    advance = len(sub_names) * spec.page_size_bytes
                    if is_uva:
                        uva_offset += advance
                    else:
                        hbm_offset += advance

        return KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=kv_cache_tensors,
            kv_cache_groups=kv_cache_groups,
            prefix_cache_retention_interval=(
                vllm_config.cache_config.prefix_cache_retention_interval
            ),
        )

    kv_cache_planning.get_kv_cache_config_from_groups = wrapped_from_groups

    # 4. Patch get_kv_cache_configs to cap effective available_memory so
    #    num_blocks never exceeds `lpddr_budget_bytes // uva_bpb`!
    orig_get_configs = kv_cache_planning.get_kv_cache_configs

    def wrapped_get_configs(vllm_config, layer_configs, available_memory, global_kv_cache_groups):
        has_mla = any(
            _is_compressed_mla_source_spec(spec, g)
            for g in global_kv_cache_groups
            for spec in g.kv_cache_specs.values()
        )
        if has_mla and vllm_config.attention_config.hisparse_config is None:
            layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
            hbm_bpb, uva_bpb, summary = _compute_two_tier_block_bytes(
                global_kv_cache_groups, layout, mode
            )
            max_uva_blocks = lpddr_budget_bytes // uva_bpb
            max_hbm_for_uva_cap = max_uva_blocks * hbm_bpb
            capped_avail = [min(m, max_hbm_for_uva_cap) for m in available_memory]
            print(
                f"[dsv41-lpddr-mla-kv] Two-tier sizing (mode={mode}): "
                f"hbm_bpb={hbm_bpb} B, uva_bpb={uva_bpb} B, lpddr_budget={lpddr_gb:.1f} GB -> "
                f"cap={max_uva_blocks:,} blocks "
                f"(HBM needed={max_hbm_for_uva_cap / (1 << 30):.2f} GiB, "
                f"HBM avail={available_memory[0] / (1 << 30):.2f} GiB)",
                flush=True,
            )
            print(f"[dsv41-lpddr-mla-kv] Groups: {' | '.join(summary)}", flush=True)
            available_memory = capped_avail
        return orig_get_configs(
            vllm_config, layer_configs, available_memory, global_kv_cache_groups
        )

    kv_cache_planning.get_kv_cache_configs = wrapped_get_configs
    if "vllm.v1.engine.core" in sys.modules:
        sys.modules["vllm.v1.engine.core"].get_kv_cache_configs = wrapped_get_configs

    # 5. Patch allocate_kv_cache (both in v1.worker.utils AND v1.worker.gpu.attn_utils)
    orig_allocate_kv_cache = wutils.allocate_kv_cache

    def wrapped_allocate_kv_cache(
        kv_cache_config: KVCacheConfig,
        device: torch.device,
        layout,
        kernel_block_sizes: list[int] | None = None,
        allocate=None,
    ) -> dict[str, torch.Tensor]:
        if not kv_cache_config.kv_cache_tensors:
            return {}
        host_tensors = [t for t in kv_cache_config.kv_cache_tensors if t.host_resident]
        if not host_tensors:
            return orig_allocate_kv_cache(
                kv_cache_config, device, layout, kernel_block_sizes, allocate
            )

        dev_tensors = [t for t in kv_cache_config.kv_cache_tensors if not t.host_resident]
        dev_sizes = {t.size for t in dev_tensors}
        host_sizes = {t.size for t in host_tensors}
        assert len(dev_sizes) == 1, f"Expected 1 HBM KV backing size, got {dev_sizes}"
        assert len(host_sizes) == 1, f"Expected 1 UVA KV backing size, got {host_sizes}"

        dev_raw_size = dev_sizes.pop()
        host_raw_size = host_sizes.pop()

        if allocate is not None:
            buf_dev = allocate(dev_raw_size)
        else:
            buf_dev = wutils._allocate_kv_cache_buffer(dev_raw_size, device)

        if host_raw_size >= (1 << 26):
            # Evict clean /model safetensors page cache on Node 0 before pinning so
            # Linux never spills UVA KV pages onto NUMA Node 1 (GB300 HBM3e!).
            evicted = 0
            if os.path.isdir("/model"):
                try:
                    for entry in os.scandir("/model"):
                        if not entry.is_file():
                            continue
                        try:
                            fd = os.open(entry.path, os.O_RDONLY)
                            try:
                                evicted += os.fstat(fd).st_size
                                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                            finally:
                                os.close(fd)
                        except OSError:
                            pass
                except OSError:
                    pass
            print(
                f"[dsv41-lpddr-mla-kv] Evicted {evicted / (1 << 30):.1f} GiB /model page cache; "
                f"allocating {host_raw_size / (1 << 30):.2f} GiB "
                f"({host_raw_size / 1e9:.2f} GB) pinned Node-0 UVA buffer for "
                f"{sum(len(t.layers) for t in host_tensors)} UVA KV layers...",
                flush=True,
            )
        cpu_buf = torch.empty(host_raw_size, dtype=torch.int8, device="cpu", pin_memory=True)
        _KV_PINNED_KEEPALIVE.append(cpu_buf)
        buf_host_uva = get_accelerator_view_from_cpu_tensor(cpu_buf)
        buf_host_uva.zero_()
        torch.cuda.synchronize(device)
        if host_raw_size >= (1 << 26):
            # Log actual Node 0 / Node 1 free memory to verify zero HBM3e spillover
            ninfo = []
            for nid in (0, 1):
                p_mi = f"/sys/devices/system/node/node{nid}/meminfo"
                if os.path.exists(p_mi):
                    for ln in open(p_mi):
                        if "MemFree:" in ln:
                            ninfo.append(f"N{nid}_free={int(ln.split()[3]) / 1048576:.1f}GiB")
                            break
            print(
                f"[dsv41-lpddr-mla-kv] Pinned UVA KV buffer ready "
                f"(dev_buf={dev_raw_size / (1 << 30):.2f} GiB, "
                f"uva_buf={host_raw_size / (1 << 30):.2f} GiB, "
                f"num_blocks={kv_cache_config.num_blocks:,}, {' '.join(ninfo)})",
                flush=True,
            )

        kv_caches: dict[str, torch.Tensor] = {}
        for tensor in kv_cache_config.kv_cache_tensors:
            buf = buf_host_uva if tensor.host_resident else buf_dev
            group_id, spec = wutils.layer_spec_for_tensor(kv_cache_config, tensor)
            if not spec.has_layer_views:
                kv_caches.update((name, buf) for name in tensor.layers)
                continue

            views = wutils.create_kv_cache_views(
                buf,
                spec,
                kv_cache_config.num_blocks_of(tensor),
                layout,
                tensor,
                kernel_block_size=wutils.layer_kernel_block_size(group_id, kernel_block_sizes),
            )
            kv_caches.update(zip(tensor.layers, views))
        return kv_caches

    wutils.allocate_kv_cache = wrapped_allocate_kv_cache
    attn_utils.allocate_kv_cache = wrapped_allocate_kv_cache

    print(
        f"[dsv41-lpddr-mla-kv] Installed two-tier HBM+LPDDR5X UVA KV cache "
        f"(mode={mode}, budget={lpddr_gb:.1f} GB, swa_layers_per_group={swa_layers_per_group})",
        flush=True,
    )
    return True
