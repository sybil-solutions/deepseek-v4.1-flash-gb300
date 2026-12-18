"""Per-expert Hot-HBM / Cold-UVA LPDDR5X splitter for DeepSeek-V4.1-Flash-1214
on DGX Station GB300 (vLLM 0.35.0, TrtLlmMxfp4Mxfp8ExpertsModular).

Design (verified against vLLM 0.35.0 trtllm_mxfp4_moe.py & oracle/mxfp4.py):
  - TrtLlmMxfp4Mxfp8ExpertsModular ignores `expert_map` and expects contiguous
    local expert slices `[local_expert_offset, local_expert_offset + local_num_experts)`.
  - In DeepSeek-V4.1-Flash-1214 (hidden=5120, inter=2304), both 2*inter=4608 and
    hidden=5120 are exact multiples of 128, so every expert along dim 0 is fully
    independent even AFTER TRTLLM weight/scale swizzling & block-scale interleaving.
  - Therefore, for each layer L with placement `hot_ids[L]` (length K) and
    `cold_ids[L]` (length 384 - K):
      1. Build `perm = hot_ids + cold_ids` and `inv_perm_padded[385]` (`[0] = -1`).
      2. During `Mxfp4MoEMethod.process_weights_after_loading(layer)` (layer by layer):
           - If the layer was initially UVA-offloaded during `load_weights`, stage it
             briefly onto HBM3e for fast TRTLLM swizzling and release the old UVA copy.
           - Permute dim 0 of w13_weight, w13_weight_scale, w2_weight, w2_weight_scale
             (and any per-expert bias/alpha/beta/clamp if non-None).
           - Keep `[0 : K]` contiguous in GB300 HBM3e (6,251 GB/s).
           - Move `[K : 384]` to node-0 pinned LPDDR5X and expose via zero-copy UVA
             (`get_accelerator_view_from_cpu_tensor`, 384 GB/s), freeing unsplit HBM.
      3. At forward time inside `TrtLlmMxfp4ExpertsModularBase.apply`:
           - Branchless GPU gather: `mapped = inv_perm_padded[topk_ids.clamp(-1, 383) + 1]`
           - Dispatch hot HBM slice `(offset=0, count=K)` directly into `output`
           - Dispatch cold UVA slice `(offset=K, count=384-K)` into `cold_out`
           - `output.add_(cold_out)` (caller adds shared experts ONCE).
           - 100% static-shape, zero host sync, CUDA-graph safe.
"""

from __future__ import annotations

import ctypes
import gc
import json
import os
import re
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

NUM_LAYERS = 40
NUM_EXPERTS = 384


def _load_sparse_dma_lib(lib_path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(lib_path)
    lib.alloc_coherent_pinned_u64.argtypes = [ctypes.c_int]
    lib.alloc_coherent_pinned_u64.restype = ctypes.c_void_p
    lib.get_device_ptr_for_pinned.argtypes = [ctypes.c_void_p]
    lib.get_device_ptr_for_pinned.restype = ctypes.c_void_p
    lib.launch_cold_mask_kernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.launch_cold_mask_kernel.restype = ctypes.c_int
    lib.sparse_dma_wait_and_launch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.sparse_dma_wait_and_launch.restype = ctypes.c_int
    return lib


def _load_cond_dma_lib(lib_path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(lib_path)
    lib.cond_sparse_dma_begin.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.cond_sparse_dma_begin.restype = ctypes.c_void_p
    lib.cond_sparse_dma_join.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.cond_sparse_dma_join.restype = ctypes.c_int
    lib.cond_sparse_dma_begin_cold_if.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.cond_sparse_dma_begin_cold_if.restype = ctypes.c_int
    lib.cond_sparse_dma_end_cold_if.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.cond_sparse_dma_end_cold_if.restype = ctypes.c_int
    lib.cond_sparse_dma_free_box.argtypes = [ctypes.c_void_p]
    lib.cond_sparse_dma_free_box.restype = None
    return lib


@dataclass
class _SparseLayerDma:
    lib: ctypes.CDLL | None
    dma_slot: int
    pinned_host_ptr: int
    pinned_dev_ptr: int
    gpu_seq: torch.Tensor | None
    last_seq: ctypes.c_uint64
    stride_w1: int
    stride_w1s: int
    stride_w2: int
    stride_w2s: int
    slot_views: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    base_src: int
    base_dst: int
    w1_s: int
    w1s_s: int
    w2_s: int
    w2s_s: int


def _parse_layer_idx(name: str, fallback_idx: int) -> int:
    m = re.search(r"layers\.(\d+)\.", name or "")
    if m:
        return int(m.group(1))
    return fallback_idx


def build_layer_permutation(
    hot_ids: list[int], cold_ids: list[int], num_experts: int = NUM_EXPERTS
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return (perm[E], inv_perm[E], num_hot) on CPU int64/int32."""
    if len(hot_ids) + len(cold_ids) != num_experts:
        raise ValueError(f"Expected {num_experts} experts, got {len(hot_ids)}+{len(cold_ids)}")
    order = list(hot_ids) + list(cold_ids)
    if sorted(order) != list(range(num_experts)):
        raise ValueError("hot_ids + cold_ids must be a permutation of 0..num_experts-1")
    perm = torch.tensor(order, dtype=torch.long)
    inv_perm = torch.empty(num_experts, dtype=torch.int32)
    for new_idx, orig_idx in enumerate(order):
        inv_perm[orig_idx] = new_idx
    return perm, inv_perm, len(hot_ids)


def build_inv_perm_padded(inv_perm: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Build [E+1] int32 table where index 0 maps -1 -> -1 and index e+1 maps e -> inv_perm[e]."""
    padded = torch.empty(inv_perm.shape[0] + 1, dtype=torch.int32, device="cpu")
    padded[0] = -1
    padded[1:] = inv_perm
    return padded.to(device=device, non_blocking=False).contiguous()


def remap_topk_ids(topk_ids: torch.Tensor, inv_perm_or_padded: torch.Tensor) -> torch.Tensor:
    """Remap logical expert IDs to [0..K-1 (hot) | K..E-1 (cold)], preserving -1 sentinels.
    100% GPU-only, static-shape, CUDA-graph safe.
    """
    if inv_perm_or_padded.shape[0] == NUM_EXPERTS + 1:
        idx = topk_ids.clamp(-1, NUM_EXPERTS - 1).to(torch.long) + 1
        return inv_perm_or_padded[idx].to(topk_ids.dtype)
    valid = (topk_ids >= 0) & (topk_ids < inv_perm_or_padded.shape[0])
    safe = torch.where(valid, topk_ids.to(torch.long), torch.zeros_like(topk_ids, dtype=torch.long))
    mapped = inv_perm_or_padded[safe].to(topk_ids.dtype)
    return torch.where(valid, mapped, torch.full_like(topk_ids, -1))


class _PinnedUvaArena:
    """Single contiguous pinned Node-0 host arena exposed via one CUDA UVA view.

    Eliminates ~65 GiB of PyTorch power-of-2 pinned caching allocator waste across
    160 per-layer cold expert allocations (89.65 GiB logical -> 89.65 GiB actual,
    instead of 154.5 GiB Shmem!). Every slice is 4096-byte aligned for TMA/C2C.
    """

    def __init__(self, total_bytes: int, make_uva_fn: Callable[[torch.Tensor], torch.Tensor]):
        self.total_bytes = total_bytes
        self.cpu_buf = torch.empty(total_bytes, dtype=torch.uint8, device="cpu", pin_memory=True)
        self.uva_buf = make_uva_fn(self.cpu_buf)
        self.offset = 0

    def alloc_copy_with_span(self, tensor_cpu: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        orig_dtype = tensor_cpu.dtype
        orig_shape = tensor_cpu.shape
        raw = tensor_cpu.contiguous().view(torch.uint8).reshape(-1)
        nbytes = raw.numel()
        aligned = (self.offset + 4095) & ~4095
        end = aligned + nbytes
        if end > self.total_bytes:
            raise RuntimeError(
                f"[dsv41-hot-cold] Pinned arena overflow: need {end}, capacity {self.total_bytes}"
            )
        self.cpu_buf[aligned:end].copy_(raw)
        self.offset = end
        return self.uva_buf[aligned:end].view(orig_dtype).view(orig_shape), aligned, end

    def alloc_copy(self, tensor_cpu: torch.Tensor) -> torch.Tensor:
        t, _, _ = self.alloc_copy_with_span(tensor_cpu)
        return t


def to_pinned_uva(
    tensor_cpu: torch.Tensor,
    make_uva_fn: Callable[[torch.Tensor], torch.Tensor],
    arena: _PinnedUvaArena | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pin any dtype tensor on CPU (via uint8 byte view for fp8 safety) and wrap as CUDA UVA view."""
    if arena is not None:
        return arena.alloc_copy(tensor_cpu), None
    orig_dtype = tensor_cpu.dtype
    orig_shape = tensor_cpu.shape
    raw_u8 = tensor_cpu.contiguous().view(torch.uint8).pin_memory()
    uva_u8 = make_uva_fn(raw_u8)
    uva_view = uva_u8.view(orig_dtype).view(orig_shape)
    return uva_view, raw_u8


def split_tensor_hot_cold(
    tensor: torch.Tensor,
    perm: torch.Tensor,
    num_hot: int,
    make_uva_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    arena: _PinnedUvaArena | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Permute dim 0 of an expert parameter tensor and split into (hot_hbm, cold_uva, cpu_owner)."""
    assert tensor.shape[0] == perm.shape[0]
    p_dev = perm.to(tensor.device)
    hot = tensor.index_select(0, p_dev[:num_hot]).contiguous()
    cold_cpu = tensor.index_select(0, p_dev[num_hot:]).to(device="cpu").contiguous()
    if make_uva_fn is not None and cold_cpu.shape[0] > 0:
        cold, owner = to_pinned_uva(cold_cpu, make_uva_fn, arena=arena)
    else:
        cold, owner = cold_cpu, None
    return hot, cold, owner


def load_placement_plan(path: str | Path) -> list[tuple[list[int], list[int]]]:
    if str(path).strip().lower() in ("dynamic", "auto"):
        from dynamic_expert_cache import DynamicCacheConfig, make_uniform_plan

        cfg = DynamicCacheConfig.from_env()
        return make_uniform_plan(cfg.hot_per_layer, NUM_LAYERS, NUM_EXPERTS)
    data = json.loads(Path(path).read_text())
    hot_by_l = data["vram_experts_by_layer"]
    cold_by_l = data["lpddr_experts_by_layer"]
    assert len(hot_by_l) == len(cold_by_l)
    return list(zip(hot_by_l, cold_by_l))


@dataclass
class HotColdLayerState:
    layer_idx: int
    num_hot: int
    num_cold: int
    inv_perm_padded: torch.Tensor
    w1_hot: torch.Tensor
    w1s_hot: torch.Tensor
    w2_hot: torch.Tensor
    w2s_hot: torch.Tensor
    w1_cold: torch.Tensor
    w1s_cold: torch.Tensor
    w2_cold: torch.Tensor
    w2s_cold: torch.Tensor
    w1_bias_hot: torch.Tensor | None
    w1_bias_cold: torch.Tensor | None
    w2_bias_hot: torch.Tensor | None
    w2_bias_cold: torch.Tensor | None
    gemm1_alpha_hot: torch.Tensor | None
    gemm1_alpha_cold: torch.Tensor | None
    gemm1_beta_hot: torch.Tensor | None
    gemm1_beta_cold: torch.Tensor | None
    gemm1_clamp_hot: torch.Tensor | None
    gemm1_clamp_cold: torch.Tensor | None
    pinned_owners: tuple[torch.Tensor, ...]
    # Contiguous pinned Node-0 byte pack + relative spans for 370 GB/s Copy-Engine DMA prefetch
    cold_cpu_pack: torch.Tensor | None = None
    pack_spans: tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]] | None = None
    sparse_dma: _SparseLayerDma | None = None
    live_counts: torch.Tensor | None = None
    live_counts_prefill: torch.Tensor | None = None


class _PrefillDmaDoubleBuffer:
    """Double-buffered HBM3e staging pool fed by the GB300 Hardware Copy Engine (370.6 GB/s).

    During eager prefill (M >= min_m), 100% of an Encoder layer's cold experts (e.g. 64 experts =
    1.12 GiB) are touched. Prefetching layer L+1 via `cudaMemcpyAsync` on a dedicated DMA stream
    overlaps 95.6% with layer L's 144-SM cooperative Hot-HBM TRT-LLM MoE + Attention/Indexer,
    then runs the Cold MoE from 6,251 GB/s HBM3e instead of serialized direct UVA!
    Costs only 2 * 1.12 GiB = 2.24 GiB HBM3e total (reused across all 20 Encoder layers).
    """

    def __init__(self, max_pack_bytes: int, device: torch.device):
        self.device = device
        self.max_pack_bytes = max_pack_bytes
        self.slots = [
            torch.zeros(max_pack_bytes, dtype=torch.uint8, device=device),
            torch.zeros(max_pack_bytes, dtype=torch.uint8, device=device),
        ]
        self.dma_stream = torch.cuda.Stream(device=device, priority=-1)
        self.cond_aux_stream = torch.cuda.Stream(device=device)
        self.done_events = [torch.cuda.Event(), torch.cuda.Event()]
        self.free_events = [torch.cuda.Event(), torch.cuda.Event()]
        # Force eager cudaEvent_t creation so .cuda_event handles are never NULL
        cur_s = torch.cuda.current_stream(device)
        for ev in (*self.done_events, *self.free_events):
            ev.record(cur_s)
        self.intra_start_ev = torch.cuda.Event()
        self.intra_done_ev = torch.cuda.Event()
        self._graph_event_keepalive: list[torch.cuda.Event] = []
        self.pending_layer: int = -1
        self.pending_slot: int = 0
        self.last_was_prefill: bool = False
        self.next_layer: dict[int, HotColdLayerState] = {}

    def sync_before_fullgraph(self, main_stream: torch.cuda.Stream) -> None:
        """Ensure any prior prefill DMA prefetch is drained and slot free events are fenced."""
        if self.pending_layer != -1:
            main_stream.wait_event(self.done_events[self.pending_slot])
            self.pending_layer = -1
        if self.last_was_prefill:
            self.free_events[0].record(main_stream)
            self.free_events[1].record(main_stream)
            self.last_was_prefill = False

    def launch_intra_layer(
        self, hc: HotColdLayerState, main_stream: torch.cuda.Stream, capturing: bool
    ) -> torch.cuda.Event:
        """Graph-safe intra-layer Copy-Engine H2D DMA overlapped with 144-SM Hot-HBM MoE.

        Uses slot 0 only and joins dma_stream back into main_stream within the same layer,
        so there are ZERO cross-layer stream edges (100% safe under FULL, BREAKABLE, and
        PIECEWISE CUDA graph captures!).
        """
        pack = hc.cold_cpu_pack
        assert pack is not None
        nbytes = pack.numel()
        if capturing:
            start_ev = torch.cuda.Event()
            done_ev = torch.cuda.Event()
            self._graph_event_keepalive.append(start_ev)
            self._graph_event_keepalive.append(done_ev)
        else:
            self.drain_if_pending(main_stream)
            start_ev = self.intra_start_ev
            done_ev = self.intra_done_ev
        start_ev.record(main_stream)
        with torch.cuda.stream(self.dma_stream):
            self.dma_stream.wait_event(start_ev)
            self.slots[0][:nbytes].copy_(pack, non_blocking=True)
            done_ev.record(self.dma_stream)
        return done_ev

    def finish_intra_layer(
        self, done_ev: torch.cuda.Event, hc: HotColdLayerState, main_stream: torch.cuda.Stream
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        main_stream.wait_event(done_ev)
        buf = self.slots[0]
        (w1_s, w1_e), (w1s_s, w1s_e), (w2_s, w2_e), (w2s_s, w2s_e) = hc.pack_spans  # type: ignore[misc]
        return (
            buf[w1_s:w1_e].view(hc.w1_cold.dtype).view(hc.w1_cold.shape),
            buf[w1s_s:w1s_e].view(hc.w1s_cold.dtype).view(hc.w1s_cold.shape),
            buf[w2_s:w2_e].view(hc.w2_cold.dtype).view(hc.w2_cold.shape),
            buf[w2s_s:w2s_e].view(hc.w2s_cold.dtype).view(hc.w2s_cold.shape),
        )

    def _launch_copy(self, slot_idx: int, hc: HotColdLayerState) -> None:
        pack = hc.cold_cpu_pack
        assert pack is not None
        nbytes = pack.numel()
        with torch.cuda.stream(self.dma_stream):
            self.dma_stream.wait_event(self.free_events[slot_idx])
            self.slots[slot_idx][:nbytes].copy_(pack, non_blocking=True)
            self.done_events[slot_idx].record(self.dma_stream)

    def acquire_and_prefetch(
        self, hc: HotColdLayerState, main_stream: torch.cuda.Stream
    ) -> int:
        self.last_was_prefill = True
        if self.pending_layer == hc.layer_idx:
            my_slot = self.pending_slot
            self.pending_layer = -1
        else:
            # Flush any stale prefetch from an aborted step before reusing slot 0
            if self.pending_layer != -1:
                self.dma_stream.wait_event(self.done_events[self.pending_slot])
                self.pending_layer = -1
            # Fence both slots against any prior CUDA-graph decode replay on main_stream!
            self.free_events[0].record(main_stream)
            self.free_events[1].record(main_stream)
            my_slot = 0
            self._launch_copy(my_slot, hc)

        nxt = self.next_layer.get(hc.layer_idx)
        if nxt is not None:
            other_slot = 1 - my_slot
            self._launch_copy(other_slot, nxt)
            self.pending_layer = nxt.layer_idx
            self.pending_slot = other_slot
        return my_slot

    def get_hbm_views(
        self, slot_idx: int, hc: HotColdLayerState, main_stream: torch.cuda.Stream
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        main_stream.wait_event(self.done_events[slot_idx])
        buf = self.slots[slot_idx]
        (w1_s, w1_e), (w1s_s, w1s_e), (w2_s, w2_e), (w2s_s, w2s_e) = hc.pack_spans  # type: ignore[misc]
        return (
            buf[w1_s:w1_e].view(hc.w1_cold.dtype).view(hc.w1_cold.shape),
            buf[w1s_s:w1s_e].view(hc.w1s_cold.dtype).view(hc.w1s_cold.shape),
            buf[w2_s:w2_e].view(hc.w2_cold.dtype).view(hc.w2_cold.shape),
            buf[w2s_s:w2s_e].view(hc.w2s_cold.dtype).view(hc.w2s_cold.shape),
        )

    def release(self, slot_idx: int, main_stream: torch.cuda.Stream) -> None:
        self.free_events[slot_idx].record(main_stream)

    def drain_if_pending(self, main_stream: torch.cuda.Stream) -> None:
        if self.pending_layer != -1:
            main_stream.wait_event(self.done_events[self.pending_slot])
            self.pending_layer = -1


_PINNED_KEEPALIVE: list[torch.Tensor] = []
_INSTALLED = False


def _evict_model_page_cache(model_dir: str = "/model") -> float:
    """Drop clean Linux page cache for checkpoint files via POSIX_FADV_DONTNEED.

    On GB300 (NUMA Node 0 = Grace LPDDR5X, Node 1 = GPU HBM3e), Linux's default
    zone_reclaim_mode=0 spills pinned CPU allocations onto Node 1 (HBM3e!) before
    evicting clean safetensors page cache on Node 0. Calling POSIX_FADV_DONTNEED
    after load_weights turns ~140 GB of clean page cache back into free Node-0 RAM
    so zero bytes spill onto HBM3e.
    """
    evicted = 0
    if not os.path.isdir(model_dir):
        return 0.0
    try:
        for entry in os.scandir(model_dir):
            if not entry.is_file():
                continue
            try:
                fd = os.open(entry.path, os.O_RDONLY)
                try:
                    st = os.fstat(fd)
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    evicted += st.st_size
                finally:
                    os.close(fd)
            except OSError:
                pass
    except OSError:
        pass
    return evicted / (1 << 30)


def _force_replace_param(layer: torch.nn.Module, name: str, new_tensor: torch.Tensor) -> None:
    """Rebind parameter storage directly so the old full 384-expert HBM storage
    is released immediately (vLLM's `replace_parameter` intentionally copies
    smaller tensors into the existing oversized storage via `_in_own_storage`,
    which would retain both the full 384-expert tensor AND `new_tensor`!)."""
    old = getattr(layer, name, None)
    if isinstance(old, torch.nn.Parameter):
        old.data = new_tensor
        old._dsv41_hot_hbm = True
    else:
        p = torch.nn.Parameter(new_tensor, requires_grad=False)
        p._dsv41_hot_hbm = True
        setattr(layer, name, p)


def install() -> bool:
    plan_path = os.environ.get("DSV41_HOT_COLD_PLAN", "").strip()
    if not plan_path:
        return False
    global _INSTALLED
    if _INSTALLED:
        return True
    _INSTALLED = True

    plan = load_placement_plan(plan_path)
    assert len(plan) == NUM_LAYERS, f"Expected {NUM_LAYERS} layers in {plan_path}, got {len(plan)}"

    from contextlib import contextmanager
    from flashinfer import trtllm_fp4_block_scale_routed_moe
    import vllm.envs as _vllm_envs
    import vllm.model_executor.model_loader.utils as _ml_utils
    from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
    from vllm.model_executor.layers.fused_moe.experts.trtllm_mxfp4_moe import (
        TrtLlmMxfp4ExpertsModularBase,
    )
    from vllm.model_executor.layers.fused_moe.utils import fi_moe_largest_bucket
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
    from vllm.model_executor.offloader.uva import UVAOffloader
    from vllm.model_executor.utils import replace_parameter
    from vllm.utils.platform_utils import is_pin_memory_available as _is_pin_mem
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    # Patch device_loading_context so parameters we intentionally split into
    # hot-HBM / cold-UVA (`_dsv41_hot_hbm=True`) are NOT copied back into pinned
    # CPU memory during `finally:`! Without this fix, vLLM re-copies all 17 tail
    # layers' hot w13/w2 weights into ~59 GiB of dead pinned Node-0 Shmem slabs!
    @contextmanager
    def _dsv41_device_loading_context(module: torch.nn.Module, target_device: torch.device | None):
        if target_device is None or target_device.type == "cpu":
            yield module
            return
        cpu_params: set[str] = set()
        uva_offloaded_parameters: list[str] = []
        for name, p in module.named_parameters():
            if p.device.type == "cpu":
                cpu_params.add(name)
                p.data = p.data.to(target_device)
            if getattr(p, "_vllm_is_uva_offloaded", False):
                uva_offloaded_parameters.append(name)
        try:
            yield module
        finally:
            use_pin_memory = (
                _is_pin_mem()
                and not _vllm_envs.VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY
            )
            for name, p in module.named_parameters():
                if getattr(p, "_dsv41_hot_hbm", False):
                    continue
                if name in cpu_params:
                    p.data = torch.empty_like(
                        p.data, device="cpu", pin_memory=use_pin_memory
                    ).copy_(p.data)
                if name in uva_offloaded_parameters and not getattr(
                    p, "_vllm_is_uva_offloaded", False
                ):
                    cpu_data = torch.empty_like(
                        p.data, device="cpu", pin_memory=use_pin_memory
                    ).copy_(p.data)
                    p.data = get_accelerator_view_from_cpu_tensor(cpu_data)
                    p._vllm_is_uva_offloaded = True

    _ml_utils.device_loading_context = _dsv41_device_loading_context

    # Hook UVAOffloader.wrap_modules to keep layers 0..(keep_first-1) in HBM during
    # make_layers + load_weights and stage tail layers >= keep_first in PLAIN PAGEABLE
    # CPU RAM (NOT pinned UVA!) as each module is yielded. Layers 23..39 are never
    # executed before process_weights_after_loading, so pageable CPU RAM avoids
    # ~70 GiB of persistent CUDA pinned Shmem slabs and munmaps 100% cleanly back to
    # Node 0 once each layer is staged to HBM and split!
    def wrapped_wrap_modules(self, modules_generator, prefix=""):
        p = f"{prefix}." if prefix else ""
        keep_first = int(os.environ.get("DSV41_LOAD_HBM_LAYERS", "23"))
        mods = []
        offloaded_layers = 0
        for idx, m in enumerate(modules_generator):
            if idx >= keep_first and self.cpu_offload_bytes < self.cpu_offload_max_bytes:
                layer_moved = False
                for name, param in m.named_parameters():
                    if self.cpu_offload_bytes >= self.cpu_offload_max_bytes:
                        break
                    if (
                        param.device.type == "cpu"
                        or getattr(param, "_vllm_is_uva_offloaded", False)
                        or getattr(param, "_dsv41_load_cpu", False)
                        or param.is_meta
                    ):
                        continue
                    if not self.targets(f"{p}{name}"):
                        continue
                    param.data = torch.empty(param.shape, dtype=param.dtype, device="cpu")
                    param._dsv41_load_cpu = True
                    self.cpu_offload_bytes += param.data.numel() * param.data.element_size()
                    layer_moved = True
                if layer_moved:
                    offloaded_layers += 1
                    torch.cuda.empty_cache()
            mods.append(m)
        if offloaded_layers > 0:
            print(
                f"[dsv41-hot-cold] Streaming tail pageable-CPU load staging (layers >= {keep_first}): "
                f"{offloaded_layers} layers, {self.cpu_offload_bytes / (1 << 30):.2f} GiB",
                flush=True,
            )
        return mods

    UVAOffloader.wrap_modules = wrapped_wrap_modules

    seq_counter = {"n": 0}
    arena_box: dict[str, _PinnedUvaArena | None] = {"arena": None}
    dma_box: dict[str, _PrefillDmaDoubleBuffer | None] = {"buf": None}
    layer_states: dict[int, HotColdLayerState] = {}

    _dyn_requested = (
        plan_path.lower() in ("dynamic", "auto")
        or os.environ.get("DSV41_DYNAMIC_EXPERT_CACHE", "").strip() == "1"
    )
    dyn_cfg = None
    dyn_box: dict[str, object] = {"mgr": None}
    dyn_armed = {"ready": False}
    if _dyn_requested:
        from dynamic_expert_cache import DynamicCacheConfig, DynamicExpertCacheManager

        dyn_cfg = DynamicCacheConfig.from_env()
    if dyn_cfg is not None and dyn_cfg.enabled:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner as _GMR

        _orig_capture_model = _GMR.capture_model
        _orig_execute_model = _GMR.execute_model

        def _dsv41_dyn_capture_model(self, *args, **kwargs):
            dyn_armed["ready"] = False
            try:
                return _orig_capture_model(self, *args, **kwargs)
            finally:
                mgr = dyn_box["mgr"]
                if mgr is not None:
                    mgr.counts_gpu.zero_()
                    mgr.ema.zero_()
                    mgr.pending_swaps.clear()
                    mgr.snap_pending = False
                    mgr.step_count = 0
                    mgr.snap_count = 0
                dyn_armed["ready"] = True
                print(
                    f"[dsv41-dyn-cache] Armed live dynamic expert cache "
                    f"(hot/L={dyn_cfg.hot_per_layer}, poll={dyn_cfg.poll_interval}, "
                    f"fast_poll={dyn_cfg.fast_start_poll}, hyst={dyn_cfg.hysteresis}, "
                    f"max_swaps={dyn_cfg.max_swaps_per_step})",
                    flush=True,
                )

        def _dsv41_dyn_execute_model(self, *args, **kwargs):
            if dyn_armed["ready"]:
                mgr = dyn_box["mgr"]
                if mgr is not None:
                    mgr.on_step_boundary(dma_box["buf"])
            return _orig_execute_model(self, *args, **kwargs)

        _GMR.capture_model = _dsv41_dyn_capture_model
        _GMR.execute_model = _dsv41_dyn_execute_model
        print(
            f"[dsv41-dyn-cache] Installed zero-config Dynamic Hot/Cold Expert Cache "
            f"(plan={plan_path}, hot/L={dyn_cfg.hot_per_layer}, ema_decay={dyn_cfg.ema_decay})",
            flush=True,
        )
    prefill_dma_enabled = os.environ.get("DSV41_PREFILL_DMA_PREFETCH", "0").strip() == "1"
    prefill_dma_min_m = int(os.environ.get("DSV41_PREFILL_DMA_MIN_M", "2048"))
    prefill_dma_max_cold = int(os.environ.get("DSV41_PREFILL_DMA_MAX_COLD", "192"))
    prefill_dma_max_layer = int(os.environ.get("DSV41_PREFILL_DMA_MAX_LAYER", "40"))
    decode_dma_min_m = int(os.environ.get("DSV41_DECODE_DMA_MIN_M", "0"))
    decode_dma_max_cold = int(os.environ.get("DSV41_DECODE_DMA_MAX_COLD", str(prefill_dma_max_cold)))
    decode_dma_max_layer = int(os.environ.get("DSV41_DECODE_DMA_MAX_LAYER", str(prefill_dma_max_layer)))
    sparse_dma_enabled = os.environ.get("DSV41_SPARSE_DECODE_DMA", "0").strip() == "1"
    sparse_dma_min_m = int(os.environ.get("DSV41_SPARSE_DMA_MIN_M", "0"))
    sparse_dma_max_cold = int(os.environ.get("DSV41_SPARSE_DMA_MAX_COLD", str(prefill_dma_max_cold)))
    sparse_dma_max_layer = int(os.environ.get("DSV41_SPARSE_DMA_MAX_LAYER", str(prefill_dma_max_layer)))
    sparse_dma_lib_path = os.environ.get("DSV41_SPARSE_DMA_LIB", "/work/patches/libsparse_batch_dma.so")
    sparse_dma_lib: ctypes.CDLL | None = None
    cond_dma_min_m = int(os.environ.get("DSV41_COND_DMA_MIN_M", "0"))
    cond_dma_max_m = int(os.environ.get("DSV41_COND_DMA_MAX_M", str(sparse_dma_min_m if sparse_dma_min_m > 0 else 96)))
    cond_dma_enabled = cond_dma_min_m > 0 and cond_dma_min_m < cond_dma_max_m
    cond_dma_group = int(os.environ.get("DSV41_COND_DMA_GROUP", "1"))
    cond_dma_cold_if = int(os.environ.get("DSV41_COND_DMA_COLD_IF", "1"))
    cond_dma_max_cold = int(os.environ.get("DSV41_COND_DMA_MAX_COLD", str(prefill_dma_max_cold)))
    cond_dma_max_layer = int(os.environ.get("DSV41_COND_DMA_MAX_LAYER", str(prefill_dma_max_layer)))
    cond_dma_lib_path = os.environ.get("DSV41_COND_DMA_LIB", "/work/patches/libcond_graph_sparse_dma.so")
    cond_dma_lib: ctypes.CDLL | None = None
    in_full_monolithic_cap = {"active": False}
    BreakableCUDAGraphCapture = None
    weak_ref_tensor = None
    if cond_dma_enabled:
        cond_dma_lib = _load_cond_dma_lib(cond_dma_lib_path)
    if sparse_dma_enabled or cond_dma_enabled:
        if sparse_dma_enabled:
            sparse_dma_lib = _load_sparse_dma_lib(sparse_dma_lib_path)
        import functools as _ft
        from vllm.compilation.breakable_cudagraph import (
            BreakableCUDAGraphCapture as _BCGC,
            _weak_ref_capture_arg as _wref_arg,
        )
        from vllm.utils.torch_utils import weak_ref_tensor as _wrt
        from vllm.v1.worker.gpu import cudagraph_utils as _cu

        if sparse_dma_enabled:
            BreakableCUDAGraphCapture = _BCGC
            weak_ref_tensor = _wrt

            # 1. Prevent side streams from spanning across our MoE eager-break boundaries
            #    (otherwise capture_end() raises cudaErrorStreamCaptureUnjoined):
            #    a) SharedExperts aux stream (runs sequentially on main_stream right before MoE)
            os.environ["VLLM_DISABLE_SHARED_EXPERTS_STREAM"] = "1"
            #    b) mHC coefficient overlap stream in FULL graphs
            try:
                import vllm.models.deepseek_v41.nvidia.model as _dsv41_nv_model

                _dsv41_nv_model.supports_mhc_overlap = lambda *a, **kw: False
                _dsv41_nv_model.supports_ampere_mhc_overlap = lambda *a, **kw: False
            except Exception as _exc:
                print(f"[dsv41-hot-cold] Note: could not patch mhc overlap: {_exc}", flush=True)
            #    c) Engram prefetch stream: break during FULL BreakableCUDAGraphCapture too
            #       (no-op during monolithic torch.cuda.graph() capture where cap is None!)
            try:
                from vllm.models.deepseek_v41.common.engram import Engram as _Dsv41Engram

                def _always_break(fn):
                    orig = getattr(fn, "__wrapped__", fn)

                    @_ft.wraps(orig)
                    def _wrapped(*a, **kw):
                        cap = _BCGC.current()
                        if cap is None or not cap._capturing:
                            return orig(*a, **kw)
                        wa = tuple(_wref_arg(x) for x in a)
                        wk = {k: _wref_arg(v) for k, v in kw.items()}
                        return cap.add_eager(lambda: orig(*wa, **wk))

                    return _wrapped

                _Dsv41Engram._start_prefetch = _always_break(_Dsv41Engram._start_prefetch)
                _Dsv41Engram._finish_prefetch = _always_break(_Dsv41Engram._finish_prefetch)
            except Exception as _exc:
                print(f"[dsv41-hot-cold] Note: could not patch Engram prefetch break: {_exc}", flush=True)

        # 2. Patch CudaGraphManager.capture & run_fullgraph ONLY for ModelCudaGraphManager:
        #    - M < sparse_dma_min_m (or sparse_dma disabled): standard monolithic FULL
        #      torch.cuda.graph() -> ZERO breaks, ZERO CPU sync! (Direct UVA for tiny M,
        #      CUDA 13.2 GPU-Driven CondGraph Sparse DMA for cond_dma_min_m <= M < cond_dma_max_m!)
        #    - M >= sparse_dma_min_m (when sparse_dma enabled): Breakable-FULL capture
        #      for CUDA 13.2 cudaMemcpyBatchAsync active-only cold DMA!
        _orig_cg_capture = _cu.CudaGraphManager.capture
        _orig_cg_run_full = _cu.CudaGraphManager.run_fullgraph

        def _dsv41_cg_capture(self, create_forward_fn, progress_bar_desc="Capturing CUDA graphs", stream=None):
            if not isinstance(self, _cu.ModelCudaGraphManager):
                return _orig_cg_capture(self, create_forward_fn, progress_bar_desc, stream)
            with _cu.graph_capture(self.device, stream) as context, ExitStack() as stack:
                self.capture_stream = context.stream
                if self.ubatch_runner is not None:
                    stack.callback(self.ubatch_runner.abort_pending_run)
                for mode in [_cu.CUDAGraphMode.PIECEWISE, _cu.CUDAGraphMode.FULL]:
                    if mode not in self._capture_descs:
                        continue
                    descs = self._capture_descs[mode]
                    if mode == _cu.CUDAGraphMode.FULL and self._max_full_descs_to_capture is not None:
                        descs = descs[: self._max_full_descs_to_capture]
                    if _cu.is_global_first_rank():
                        descs = _cu.tqdm(descs, desc=f"{progress_bar_desc} ({mode.name})")
                    for desc in descs:
                        forward_fn = create_forward_fn(desc)
                        self._warmup_for_capture(forward_fn)
                        if desc.cg_mode == _cu.CUDAGraphMode.PIECEWISE and not self.use_breakable_cg:
                            forward_fn(_cu.CUDAGraphMode.PIECEWISE)
                        else:
                            forward_fn = create_forward_fn(desc)
                            if desc.cg_mode == _cu.CUDAGraphMode.PIECEWISE:
                                forward_fn(_cu.CUDAGraphMode.PIECEWISE)
                                continue
                            assert desc not in self.graphs, f"Graph already captured for {desc}"
                            _cu.get_offloader().sync_prev_onload()
                            if self._capture_mem_samples is not None:
                                torch.accelerator.synchronize()
                                free_before = torch.accelerator.get_memory_info()[0]
                            cap_s = self._capture_stream(desc)
                            use_breakable_this = (
                                sparse_dma_enabled and desc.num_tokens >= sparse_dma_min_m
                            )
                            use_cond_this = (
                                cond_dma_enabled
                                and not use_breakable_this
                                and cond_dma_min_m <= desc.num_tokens < cond_dma_max_m
                                and (desc.num_reqs is None or desc.num_tokens > desc.num_reqs)
                            )
                            if use_breakable_this:
                                with (
                                    torch.cuda.stream(cap_s),
                                    _cu.capture_pool(self.pool, self.vllm_config) as pool,
                                    _BCGC(pool=pool) as cap,
                                ):
                                    forward_fn(_cu.CUDAGraphMode.FULL)
                                    _cu.get_offloader().join_after_forward()
                                captured_obj = cap
                            else:
                                graph = torch.cuda.CUDAGraph()
                                in_full_monolithic_cap["active"] = use_cond_this
                                try:
                                    with (
                                        _cu.capture_pool(self.pool, self.vllm_config) as pool,
                                        torch.cuda.graph(graph, pool, stream=cap_s),
                                    ):
                                        forward_fn(_cu.CUDAGraphMode.FULL)
                                        _cu.get_offloader().join_after_forward()
                                finally:
                                    in_full_monolithic_cap["active"] = False
                                captured_obj = graph
                            if self._capture_mem_samples is not None:
                                torch.accelerator.synchronize()
                                free_after = torch.accelerator.get_memory_info()[0]
                                self._capture_mem_samples.append(free_before - free_after)
                            self.graphs[desc] = captured_obj
                            _cu.compilation_counter.num_cudagraph_captured += 1
            self._graphs_captured = True
            torch.cuda.empty_cache()
            n_brk = sum(1 for v in self.graphs.values() if isinstance(v, _BCGC))
            n_cnd = sum(
                1
                for d, v in self.graphs.items()
                if not isinstance(v, _BCGC)
                and cond_dma_enabled
                and cond_dma_min_m <= d.num_tokens < cond_dma_max_m
                and (d.num_reqs is None or d.num_tokens > d.num_reqs)
            )
            n_uva = len(self.graphs) - n_brk - n_cnd
            print(
                f"[dsv41-hot-cold] FULL graphs captured: total={len(self.graphs)} "
                f"(UVA={n_uva}, CondGraph={n_cnd}, BreakableSparse={n_brk})",
                flush=True,
            )

        def _dsv41_cg_run_full(self, desc):
            if isinstance(self, _cu.ModelCudaGraphManager):
                db = dma_box["buf"]
                if db is not None:
                    db.sync_before_fullgraph(torch.cuda.current_stream(self.device))
            return _orig_cg_run_full(self, desc)

        _cu.CudaGraphManager.capture = _dsv41_cg_capture
        _cu.CudaGraphManager.run_fullgraph = _dsv41_cg_run_full
        print(
            f"[dsv41-hot-cold] Installed Hybrid Adaptive FULL-CG DMA hook "
            f"(sparse={sparse_dma_enabled} minM={sparse_dma_min_m} maxC={sparse_dma_max_cold} maxL={sparse_dma_max_layer}; "
            f"cond={cond_dma_enabled} M=[{cond_dma_min_m},{cond_dma_max_m}) grp={cond_dma_group} cold_if={cond_dma_cold_if} "
            f"maxC={cond_dma_max_cold} maxL={cond_dma_max_layer})",
            flush=True,
        )

    tot_cold_experts = sum(len(c) for _, c in plan)
    orig_process = Mxfp4MoEMethod.process_weights_after_loading

    def wrapped_process_weights_after_loading(self, layer) -> None:
        num_e = getattr(self.moe, "num_experts", 0) if getattr(self, "moe", None) else 0
        if num_e != NUM_EXPERTS:
            return orig_process(self, layer)

        lname = getattr(layer, "layer_name", "") or getattr(layer, "prefix", "")
        lidx = _parse_layer_idx(lname, seq_counter["n"])
        seq_counter["n"] += 1

        # If this layer was staged in pageable CPU RAM (or UVA) during load_weights,
        # stage temporarily onto real HBM3e for fast TRTLLM swizzling, then release old CPU copy.
        device = torch.device(f"cuda:{torch.accelerator.current_device_index()}")
        was_uva = False
        for pname in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
            p = getattr(layer, pname, None)
            if p is None:
                continue
            if p.device.type == "cpu" or getattr(p, "_dsv41_load_cpu", False):
                hbm_copy = p.data.to(device=device, non_blocking=False).contiguous()
                p.data = hbm_copy
                was_uva = True
                try:
                    delattr(p, "_dsv41_load_cpu")
                except Exception:
                    pass
            elif getattr(p, "_vllm_is_uva_offloaded", False):
                hbm_copy = p.data.clone().contiguous()
                p.data = hbm_copy
                was_uva = True
                try:
                    delattr(p, "_vllm_is_uva_offloaded")
                except Exception:
                    pass
        if was_uva:
            gc.collect()

        # Run stock TRTLLM conversion & kernel construction on HBM3e
        orig_process(self, layer)

        mk = getattr(self, "moe_kernel", None)
        fe = getattr(mk, "fused_experts", None) if mk is not None else None
        if fe is None or not isinstance(fe, TrtLlmMxfp4ExpertsModularBase):
            raise RuntimeError(
                f"[dsv41-hot-cold] Layer {lidx}: expected TrtLlmMxfp4ExpertsModularBase, got {type(fe)}"
            )

        hot_ids, cold_ids = plan[lidx]
        K = len(hot_ids)
        C = len(cold_ids)
        assert K + C == NUM_EXPERTS
        if K == NUM_EXPERTS:
            # All experts stay in HBM3e; identity order, no split overhead!
            for pname in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
                p = getattr(layer, pname, None)
                if p is not None:
                    p._dsv41_hot_hbm = True
            return

        perm, inv_perm, num_hot = build_layer_permutation(hot_ids, cold_ids, NUM_EXPERTS)
        inv_perm_padded = build_inv_perm_padded(inv_perm, device)

        def _split_opt_hbm(t: torch.Tensor | None) -> tuple[torch.Tensor | None, torch.Tensor | None]:
            if t is None:
                return None, None
            if t.ndim >= 1 and t.shape[0] == NUM_EXPERTS:
                p_dev = perm.to(t.device)
                hot_t = t.index_select(0, p_dev[:K]).contiguous() if K > 0 else None
                cold_t = t.index_select(0, p_dev[K:]).contiguous() if C > 0 else None
                return hot_t, cold_t
            return t, t

        w1_bias_hot, w1_bias_cold = _split_opt_hbm(getattr(fe, "w1_bias", None))
        w2_bias_hot, w2_bias_cold = _split_opt_hbm(getattr(fe, "w2_bias", None))
        gemm1_alpha_hot, gemm1_alpha_cold = _split_opt_hbm(getattr(fe, "gemm1_alpha", None))
        gemm1_beta_hot, gemm1_beta_cold = _split_opt_hbm(getattr(fe, "gemm1_beta", None))
        gemm1_clamp_hot, gemm1_clamp_cold = _split_opt_hbm(getattr(fe, "gemm1_clamp_limit", None))

        # Lazily allocate ONE single contiguous pinned Node-0 arena for ALL 40 layers'
        # cold experts (exact size + 4 KiB alignment slack -> eliminates ~65 GiB of
        # PyTorch power-of-2 pinned caching allocator waste!).
        arena = arena_box["arena"]
        if arena is None and tot_cold_experts > 0:
            evicted_gib = _evict_model_page_cache("/model")
            gc.collect()
            per_expert_bytes = sum(
                (t.numel() * t.element_size()) // NUM_EXPERTS
                for t in (
                    layer.w13_weight.data,
                    layer.w13_weight_scale.data,
                    layer.w2_weight.data,
                    layer.w2_weight_scale.data,
                )
            )
            arena_bytes = tot_cold_experts * per_expert_bytes + NUM_LAYERS * 4 * 4096 + 65536
            print(
                f"[dsv41-hot-cold] Evicted {evicted_gib:.1f} GiB /model page cache; "
                f"allocating single contiguous pinned arena: "
                f"{arena_bytes / (1 << 30):.2f} GiB ({arena_bytes / 1e9:.2f} GB) "
                f"for {tot_cold_experts} cold experts ({per_expert_bytes:,} B/expert)",
                flush=True,
            )
            arena = _PinnedUvaArena(arena_bytes, get_accelerator_view_from_cpu_tensor)
            arena_box["arena"] = arena
            _PINNED_KEEPALIVE.append(arena.cpu_buf)

        # Split and force-rebind each parameter immediately so the old full 384-expert
        # HBM storage is freed BEFORE splitting the next parameter!
        pack_base = (arena.offset + 4095) & ~4095 if arena is not None else 0

        w1_s_off = (arena.offset + 4095) & ~4095 if arena is not None else 0
        w1_hot, w1_cold, o1 = split_tensor_hot_cold(
            layer.w13_weight.data, perm, K, get_accelerator_view_from_cpu_tensor, arena=arena
        )
        w1_e_off = arena.offset if arena is not None else 0
        _force_replace_param(layer, "w13_weight", w1_hot if K > 0 else w1_cold)

        w1s_s_off = (arena.offset + 4095) & ~4095 if arena is not None else 0
        w1s_hot, w1s_cold, o1s = split_tensor_hot_cold(
            layer.w13_weight_scale.data, perm, K, get_accelerator_view_from_cpu_tensor, arena=arena
        )
        w1s_e_off = arena.offset if arena is not None else 0
        new_w1s = w1s_hot if K > 0 else w1s_cold
        _force_replace_param(layer, "w13_weight_scale", new_w1s)

        w2_s_off = (arena.offset + 4095) & ~4095 if arena is not None else 0
        w2_hot, w2_cold, o2 = split_tensor_hot_cold(
            layer.w2_weight.data, perm, K, get_accelerator_view_from_cpu_tensor, arena=arena
        )
        w2_e_off = arena.offset if arena is not None else 0
        _force_replace_param(layer, "w2_weight", w2_hot if K > 0 else w2_cold)

        w2s_s_off = (arena.offset + 4095) & ~4095 if arena is not None else 0
        w2s_hot, w2s_cold, o2s = split_tensor_hot_cold(
            layer.w2_weight_scale.data, perm, K, get_accelerator_view_from_cpu_tensor, arena=arena
        )
        w2s_e_off = arena.offset if arena is not None else 0
        new_w2s = w2s_hot if K > 0 else w2s_cold
        _force_replace_param(layer, "w2_weight_scale", new_w2s)

        cold_cpu_pack = arena.cpu_buf[pack_base:w2s_e_off] if (arena is not None and C > 0) else None
        pack_spans = (
            (
                (w1_s_off - pack_base, w1_e_off - pack_base),
                (w1s_s_off - pack_base, w1s_e_off - pack_base),
                (w2_s_off - pack_base, w2_e_off - pack_base),
                (w2s_s_off - pack_base, w2s_e_off - pack_base),
            )
            if cold_cpu_pack is not None
            else None
        )

        # Update quant_config._w1.scale / _w2.scale references (w1_scale/w2_scale are
        # read-only @properties backed by FusedMoEQuantDesc) so old 384-expert scale
        # tensors are freed and GC'd immediately!
        from dataclasses import replace as dc_replace

        seen_qc: set[int] = set()
        for holder in (fe, mk, self):
            if holder is None:
                continue
            for attr in ("quant_config", "moe_quant_config"):
                qc = getattr(holder, attr, None)
                if qc is None or id(qc) in seen_qc:
                    continue
                seen_qc.add(id(qc))
                if hasattr(qc, "_w1") and hasattr(qc, "_w2"):
                    qc._w1 = dc_replace(qc._w1, scale=new_w1s)
                    qc._w2 = dc_replace(qc._w2, scale=new_w2s)

        # Also drop full 384-expert clamp/alpha/beta references on fe (kept in HotColdLayerState)
        fe.gemm1_alpha = gemm1_alpha_hot
        fe.gemm1_beta = gemm1_beta_hot
        fe.gemm1_clamp_limit = gemm1_clamp_hot

        owners = tuple(o for o in (o1, o1s, o2, o2s) if o is not None)
        _PINNED_KEEPALIVE.extend(owners)

        self.moe._defer_moe_finalize = False
        state = HotColdLayerState(
            layer_idx=lidx,
            num_hot=K,
            num_cold=C,
            inv_perm_padded=inv_perm_padded,
            w1_hot=w1_hot,
            w1s_hot=w1s_hot,
            w2_hot=w2_hot,
            w2s_hot=w2s_hot,
            w1_cold=w1_cold,
            w1s_cold=w1s_cold,
            w2_cold=w2_cold,
            w2s_cold=w2s_cold,
            w1_bias_hot=w1_bias_hot,
            w1_bias_cold=w1_bias_cold,
            w2_bias_hot=w2_bias_hot,
            w2_bias_cold=w2_bias_cold,
            gemm1_alpha_hot=gemm1_alpha_hot,
            gemm1_alpha_cold=gemm1_alpha_cold,
            gemm1_beta_hot=gemm1_beta_hot,
            gemm1_beta_cold=gemm1_beta_cold,
            gemm1_clamp_hot=gemm1_clamp_hot,
            gemm1_clamp_cold=gemm1_clamp_cold,
            pinned_owners=owners,
            cold_cpu_pack=cold_cpu_pack,
            pack_spans=pack_spans,
        )
        fe._dsv41_hot_cold = state
        layer_states[lidx] = state
        if dyn_cfg is not None and dyn_cfg.enabled:
            mgr = dyn_box["mgr"]
            if mgr is None:
                mgr = DynamicExpertCacheManager(dyn_cfg, device, NUM_LAYERS, NUM_EXPERTS)
                dyn_box["mgr"] = mgr
            mgr.register_layer(state, hot_ids, cold_ids)

        # Preallocate the 2-slot HBM3e DMA double-buffer at final layer (BEFORE
        # ExtensibleKVCache sizes HBM!) so KV planning accounts for exact scratch bytes.
        if (
            (prefill_dma_enabled or decode_dma_min_m > 0 or sparse_dma_enabled or cond_dma_enabled)
            and lidx == NUM_LAYERS - 1
            and dma_box["buf"] is None
        ):
            max_dma_cold = max(
                prefill_dma_max_cold if prefill_dma_enabled else 0,
                decode_dma_max_cold if decode_dma_min_m > 0 else 0,
                sparse_dma_max_cold if sparse_dma_enabled else 0,
                cond_dma_max_cold if cond_dma_enabled else 0,
            )
            max_dma_layer = max(
                prefill_dma_max_layer if prefill_dma_enabled else 0,
                decode_dma_max_layer if decode_dma_min_m > 0 else 0,
                sparse_dma_max_layer if sparse_dma_enabled else 0,
                cond_dma_max_layer if cond_dma_enabled else 0,
            )
            eligible = [
                layer_states[i]
                for i in sorted(layer_states)
                if i < max_dma_layer
                and 0 < layer_states[i].num_cold <= max_dma_cold
                and layer_states[i].cold_cpu_pack is not None
            ]
            if eligible:
                max_pack = max(s.cold_cpu_pack.numel() for s in eligible)  # type: ignore[union-attr]
                dbuf = _PrefillDmaDoubleBuffer(max_pack, device)
                prefill_elig = [
                    s for s in eligible
                    if s.layer_idx < prefill_dma_max_layer and s.num_cold <= prefill_dma_max_cold
                ]
                for a, b in zip(prefill_elig, prefill_elig[1:]):
                    dbuf.next_layer[a.layer_idx] = b
                sparse_count = 0
                if sparse_dma_enabled or cond_dma_enabled:
                    sp_max_l = max(
                        sparse_dma_max_layer if sparse_dma_enabled else 0,
                        cond_dma_max_layer if cond_dma_enabled else 0,
                    )
                    sp_max_c = max(
                        sparse_dma_max_cold if sparse_dma_enabled else 0,
                        cond_dma_max_cold if cond_dma_enabled else 0,
                    )
                    sparse_elig = [
                        s for s in eligible
                        if s.layer_idx < sp_max_l
                        and 0 < s.num_cold <= min(sp_max_c, 256)
                        and s.num_hot > 0
                        and s.pack_spans is not None
                    ]
                    for ord_idx, st in enumerate(sparse_elig):
                        slot = ord_idx & 1
                        buf = dbuf.slots[slot]
                        (w1_s, w1_e), (w1s_s, w1s_e), (w2_s, w2_e), (w2s_s, w2s_e) = st.pack_spans  # type: ignore[misc]
                        views = (
                            buf[w1_s:w1_e].view(st.w1_cold.dtype).view(st.w1_cold.shape),
                            buf[w1s_s:w1s_e].view(st.w1s_cold.dtype).view(st.w1s_cold.shape),
                            buf[w2_s:w2_e].view(st.w2_cold.dtype).view(st.w2_cold.shape),
                            buf[w2s_s:w2s_e].view(st.w2s_cold.dtype).view(st.w2s_cold.shape),
                        )
                        hptr_i = 0
                        dptr_i = 0
                        gpu_seq_t = None
                        if sparse_dma_enabled and sparse_dma_lib is not None:
                            hptr = sparse_dma_lib.alloc_coherent_pinned_u64(5)
                            assert hptr, f"[dsv41-sparse-dma] alloc_coherent_pinned_u64 failed on L{st.layer_idx}"
                            dptr = sparse_dma_lib.get_device_ptr_for_pinned(hptr)
                            assert dptr, f"[dsv41-sparse-dma] get_device_ptr_for_pinned failed on L{st.layer_idx}"
                            hptr_i = int(hptr)
                            dptr_i = int(dptr)
                            gpu_seq_t = torch.zeros(1, dtype=torch.uint64, device=device)
                        st.sparse_dma = _SparseLayerDma(
                            lib=sparse_dma_lib,
                            dma_slot=slot,
                            pinned_host_ptr=hptr_i,
                            pinned_dev_ptr=dptr_i,
                            gpu_seq=gpu_seq_t,
                            last_seq=ctypes.c_uint64(0),
                            stride_w1=(w1_e - w1_s) // st.num_cold,
                            stride_w1s=(w1s_e - w1s_s) // st.num_cold,
                            stride_w2=(w2_e - w2_s) // st.num_cold,
                            stride_w2s=(w2s_e - w2s_s) // st.num_cold,
                            slot_views=views,
                            base_src=int(st.cold_cpu_pack.data_ptr()),  # type: ignore[union-attr]
                            base_dst=int(buf.data_ptr()),
                            w1_s=w1_s,
                            w1s_s=w1s_s,
                            w2_s=w2_s,
                            w2s_s=w2s_s,
                        )
                        sparse_count += 1
                dma_box["buf"] = dbuf
                print(
                    f"[dsv41-hot-cold] Copy-Engine DMA buffer ready: "
                    f"2 x {max_pack / (1 << 30):.3f} GiB = {2 * max_pack / (1 << 30):.3f} GiB HBM "
                    f"(prefill={len(prefill_elig)}L min_M={prefill_dma_min_m} maxC={prefill_dma_max_cold}; "
                    f"sparse_decode={sparse_count}L min_M={sparse_dma_min_m} maxC={sparse_dma_max_cold}; "
                    f"cond_decode={cond_dma_enabled} M=[{cond_dma_min_m},{cond_dma_max_m}); "
                    f"decode_cg_min_M={decode_dma_min_m})",
                    flush=True,
                )

        if was_uva or lidx % 4 == 3 or lidx == NUM_LAYERS - 1:
            gc.collect()
            torch.cuda.empty_cache()

        if lidx in (0, 10, 19, 23, 30, 39):
            cold_gb = (
                (w1_cold.numel() * w1_cold.element_size()
                 + w1s_cold.numel() * w1s_cold.element_size()
                 + w2_cold.numel() * w2_cold.element_size()
                 + w2s_cold.numel() * w2s_cold.element_size()) / 1e9
            )
            alloc_gib = torch.cuda.memory_allocated() / (1 << 30)
            arena_used = arena.offset / (1 << 30) if arena is not None else 0.0
            print(
                f"[dsv41-hot-cold] Layer {lidx:2d}: hot_HBM={K}, cold_UVA={C} "
                f"(cold={cold_gb:.3f} GB, HBM_alloc={alloc_gib:.1f} GiB, arena={arena_used:.1f} GiB)",
                flush=True,
            )

    Mxfp4MoEMethod.process_weights_after_loading = wrapped_process_weights_after_loading

    orig_apply = TrtLlmMxfp4ExpertsModularBase.apply
    dual_stream_enabled = os.environ.get("DSV41_HOT_COLD_DUAL_STREAM", "0").strip() == "1"
    cold_stream_by_dev: dict[int, torch.cuda.Stream] = {}
    cold_scratch_by_key: dict[tuple[int, torch.dtype, int], torch.Tensor] = {}

    def _get_cold_stream(device: torch.device) -> torch.cuda.Stream:
        idx = device.index or 0
        s = cold_stream_by_dev.get(idx)
        if s is None:
            s = torch.cuda.Stream(device=device)
            cold_stream_by_dev[idx] = s
        return s

    def _get_cold_scratch(out_c: torch.Tensor) -> torch.Tensor:
        dev_idx = out_c.device.index or 0
        key = (dev_idx, out_c.dtype, out_c.shape[-1])
        buf = cold_scratch_by_key.get(key)
        need_m = out_c.shape[0]
        if buf is None or buf.shape[0] < need_m:
            # Allocate at least 8192 rows so CUDA graph captures reuse a fixed address
            alloc_m = max(8192, need_m)
            buf = torch.empty((alloc_m, out_c.shape[-1]), dtype=out_c.dtype, device=out_c.device)
            cold_scratch_by_key[key] = buf
        return buf[:need_m]

    def wrapped_apply(
        self,
        output,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation,
        global_num_experts,
        expert_map,
        a1q_scale,
        a2_scale,
        workspace13,
        workspace2,
        expert_tokens_meta,
        apply_router_weight_on_input,
    ):
        hc: HotColdLayerState | None = getattr(self, "_dsv41_hot_cold", None)
        if hc is None:
            return orig_apply(
                self,
                output,
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                activation,
                global_num_experts,
                expert_map,
                a1q_scale,
                a2_scale,
                workspace13,
                workspace2,
                expert_tokens_meta,
                apply_router_weight_on_input,
            )

        topk_ids_i32 = topk_ids.to(dtype=torch.int32)
        M_route = topk_ids_i32.size(0)
        if hc.inv_perm_padded.shape[0] == NUM_EXPERTS + 1:
            idx_plus_one = topk_ids_i32.clamp(-1, NUM_EXPERTS - 1).to(torch.long) + 1
            mapped_ids = hc.inv_perm_padded[idx_plus_one].to(topk_ids_i32.dtype)
            dyn_mgr = dyn_box["mgr"]
            if dyn_mgr is not None and hc.live_counts is not None:
                dyn_mgr.record_routes_gpu(hc, idx_plus_one, is_decode=(M_route <= 1176))
        else:
            mapped_ids = remap_topk_ids(topk_ids_i32, hc.inv_perm_padded)
        topk = mapped_ids.size(-1)

        if a1q_scale is not None:
            x_quant = hidden_states
            x_scale = a1q_scale.view(torch.float8_e4m3fn)
        else:
            assert hidden_states.dtype == torch.bfloat16
            x_quant = hidden_states
            x_scale = None

        act_type = self._flashinfer_activation_type(activation)
        tune_max = fi_moe_largest_bucket(self.moe_config)
        M = x_quant.size(0)
        chunk_size = self._max_supported_tokens(topk, global_num_experts)

        dbuf = dma_box["buf"]
        capturing = torch.cuda.is_current_stream_capturing()
        cap = (
            BreakableCUDAGraphCapture.current()
            if (sparse_dma_enabled and BreakableCUDAGraphCapture is not None)
            else None
        )
        use_prefill_dma = (
            prefill_dma_enabled
            and dbuf is not None
            and not capturing
            and hc.layer_idx < prefill_dma_max_layer
            and hc.cold_cpu_pack is not None
            and 0 < hc.num_cold <= prefill_dma_max_cold
            and M >= prefill_dma_min_m
        )
        use_sparse_dma = (
            sparse_dma_enabled
            and not use_prefill_dma
            and dbuf is not None
            and hc.sparse_dma is not None
            and hc.sparse_dma.lib is not None
            and hc.layer_idx < sparse_dma_max_layer
            and hc.num_cold <= sparse_dma_max_cold
            and hc.num_hot > 0
            and M >= sparse_dma_min_m
            and M <= chunk_size
            and (not capturing or (cap is not None and cap._capturing))
        )
        use_cond_dma = (
            cond_dma_enabled
            and cond_dma_lib is not None
            and not use_prefill_dma
            and not use_sparse_dma
            and capturing
            and cap is None
            and in_full_monolithic_cap["active"]
            and dbuf is not None
            and hc.sparse_dma is not None
            and hc.layer_idx < cond_dma_max_layer
            and hc.num_cold <= cond_dma_max_cold
            and hc.num_hot > 0
            and cond_dma_min_m <= M < cond_dma_max_m
            and M <= chunk_size
        )
        use_intra_dma = (
            not use_prefill_dma
            and not use_sparse_dma
            and not use_cond_dma
            and decode_dma_min_m > 0
            and dbuf is not None
            and hc.layer_idx < decode_dma_max_layer
            and hc.cold_cpu_pack is not None
            and 0 < hc.num_cold <= decode_dma_max_cold
            and M >= decode_dma_min_m
        )
        dma_slot = -1
        intra_done_ev: torch.cuda.Event | None = None
        main_s = torch.cuda.current_stream(output.device)
        if use_prefill_dma:
            # Kick off (or reuse) layer L's DMA AND immediately start prefetching layer L+1
            # on the 370.6 GB/s Copy Engine BEFORE launching layer L's 144-SM Hot-HBM MoE!
            dma_slot = dbuf.acquire_and_prefetch(hc, main_s)
        elif use_sparse_dma:
            if not capturing:
                dbuf.sync_before_fullgraph(main_s)
        elif use_cond_dma:
            pass
        elif use_intra_dma:
            # Graph-safe intra-layer Copy-Engine DMA overlapped with 144-SM Hot-HBM MoE!
            intra_done_ev = dbuf.launch_intra_layer(hc, main_s, capturing)
        elif dbuf is not None and not capturing:
            dbuf.drain_if_pending(main_s)

        if use_cond_dma:
            sp = hc.sparse_dma
            assert sp is not None and dbuf is not None and cond_dma_lib is not None
            xq_c = x_quant
            xs_c = x_scale
            ids_c = mapped_ids
            w_c = topk_weights
            out_c = output
            cold_out = _get_cold_scratch(out_c)
            cw1, cw1s, cw2, cw2s = sp.slot_views
            err_c = ctypes.c_int(0)
            box = cond_dma_lib.cond_sparse_dma_begin(
                main_s.cuda_stream,
                ids_c.data_ptr(),
                ids_c.numel(),
                hc.num_hot,
                hc.num_cold,
                cond_dma_group,
                0,
                cond_dma_cold_if,
                sp.base_src + sp.w1_s,
                sp.base_dst + sp.w1_s,
                sp.stride_w1,
                sp.base_src + sp.w1s_s,
                sp.base_dst + sp.w1s_s,
                sp.stride_w1s,
                sp.base_src + sp.w2_s,
                sp.base_dst + sp.w2_s,
                sp.stride_w2,
                sp.base_src + sp.w2s_s,
                sp.base_dst + sp.w2s_s,
                sp.stride_w2s,
                ctypes.byref(err_c),
            )
            if not box or err_c.value != 0:
                raise RuntimeError(
                    f"[dsv41-cond-dma] L{hc.layer_idx} begin failed err={err_c.value}"
                )
            try:
                # Hot-HBM MoE runs on 144 SMs CONCURRENTLY with GPU-driven CondIF Copy-Engine DMA!
                trtllm_fp4_block_scale_routed_moe(
                    topk_ids=(ids_c, w_c),
                    routing_bias=None,
                    hidden_states=xq_c,
                    hidden_states_scale=xs_c,
                    gemm1_weights=hc.w1_hot,
                    gemm1_weights_scale=hc.w1s_hot,
                    gemm1_bias=hc.w1_bias_hot,
                    gemm1_alpha=hc.gemm1_alpha_hot,
                    gemm1_beta=hc.gemm1_beta_hot,
                    gemm1_clamp_limit=hc.gemm1_clamp_hot,
                    gemm2_weights=hc.w2_hot,
                    gemm2_weights_scale=hc.w2s_hot,
                    gemm2_bias=hc.w2_bias_hot,
                    output1_scale_scalar=None,
                    output1_scale_gate_scalar=None,
                    output2_scale_scalar=None,
                    num_experts=global_num_experts,
                    top_k=topk,
                    n_group=None,
                    topk_group=None,
                    intermediate_size=self.intermediate_size_per_partition,
                    local_expert_offset=0,
                    local_num_experts=hc.num_hot,
                    routed_scaling_factor=None,
                    routing_method_type=RoutingMethodType.Renormalize,
                    do_finalize=True,
                    enable_pdl=True,
                    activation_type=act_type,
                    output=out_c,
                    tune_max_num_tokens=tune_max,
                )
                rc = cond_dma_lib.cond_sparse_dma_join(main_s.cuda_stream, box)
                if rc != 0:
                    raise RuntimeError(f"[dsv41-cond-dma] L{hc.layer_idx} join rc={rc}")
                if cond_dma_cold_if:
                    aux_s = dbuf.cond_aux_stream
                    rc = cond_dma_lib.cond_sparse_dma_begin_cold_if(
                        main_s.cuda_stream, box, aux_s.cuda_stream
                    )
                    if rc != 0:
                        raise RuntimeError(
                            f"[dsv41-cond-dma] L{hc.layer_idx} begin_cold_if rc={rc}"
                        )
                    try:
                        with torch.cuda.stream(aux_s):
                            trtllm_fp4_block_scale_routed_moe(
                                topk_ids=(ids_c, w_c),
                                routing_bias=None,
                                hidden_states=xq_c,
                                hidden_states_scale=xs_c,
                                gemm1_weights=cw1,
                                gemm1_weights_scale=cw1s,
                                gemm1_bias=hc.w1_bias_cold,
                                gemm1_alpha=hc.gemm1_alpha_cold,
                                gemm1_beta=hc.gemm1_beta_cold,
                                gemm1_clamp_limit=hc.gemm1_clamp_cold,
                                gemm2_weights=cw2,
                                gemm2_weights_scale=cw2s,
                                gemm2_bias=hc.w2_bias_cold,
                                output1_scale_scalar=None,
                                output1_scale_gate_scalar=None,
                                output2_scale_scalar=None,
                                num_experts=global_num_experts,
                                top_k=topk,
                                n_group=None,
                                topk_group=None,
                                intermediate_size=self.intermediate_size_per_partition,
                                local_expert_offset=hc.num_hot,
                                local_num_experts=hc.num_cold,
                                routed_scaling_factor=None,
                                routing_method_type=RoutingMethodType.Renormalize,
                                do_finalize=True,
                                enable_pdl=True,
                                activation_type=act_type,
                                output=cold_out,
                                tune_max_num_tokens=tune_max,
                            )
                            out_c.add_(cold_out)
                    finally:
                        rc_end = cond_dma_lib.cond_sparse_dma_end_cold_if(box, aux_s.cuda_stream)
                        if rc_end != 0:
                            raise RuntimeError(
                                f"[dsv41-cond-dma] L{hc.layer_idx} end_cold_if rc={rc_end}"
                            )
                else:
                    trtllm_fp4_block_scale_routed_moe(
                        topk_ids=(ids_c, w_c),
                        routing_bias=None,
                        hidden_states=xq_c,
                        hidden_states_scale=xs_c,
                        gemm1_weights=cw1,
                        gemm1_weights_scale=cw1s,
                        gemm1_bias=hc.w1_bias_cold,
                        gemm1_alpha=hc.gemm1_alpha_cold,
                        gemm1_beta=hc.gemm1_beta_cold,
                        gemm1_clamp_limit=hc.gemm1_clamp_cold,
                        gemm2_weights=cw2,
                        gemm2_weights_scale=cw2s,
                        gemm2_bias=hc.w2_bias_cold,
                        output1_scale_scalar=None,
                        output1_scale_gate_scalar=None,
                        output2_scale_scalar=None,
                        num_experts=global_num_experts,
                        top_k=topk,
                        n_group=None,
                        topk_group=None,
                        intermediate_size=self.intermediate_size_per_partition,
                        local_expert_offset=hc.num_hot,
                        local_num_experts=hc.num_cold,
                        routed_scaling_factor=None,
                        routing_method_type=RoutingMethodType.Renormalize,
                        do_finalize=True,
                        enable_pdl=True,
                        activation_type=act_type,
                        output=cold_out,
                        tune_max_num_tokens=tune_max,
                    )
                    out_c.add_(cold_out)
            finally:
                cond_dma_lib.cond_sparse_dma_free_box(box)
            return None

        if use_sparse_dma:
            sp = hc.sparse_dma
            assert sp is not None and sp.lib is not None and sp.gpu_seq is not None and dbuf is not None
            xq_c = x_quant
            xs_c = x_scale
            ids_c = mapped_ids
            w_c = topk_weights
            out_c = output
            cold_out = _get_cold_scratch(out_c)
            # 1. Launch 1.5 us GPU cold-expert bitmask kernel BEFORE Hot-HBM MoE
            rc = sp.lib.launch_cold_mask_kernel(
                ids_c.data_ptr(),
                ids_c.numel(),
                hc.num_hot,
                hc.num_cold,
                sp.pinned_dev_ptr,
                sp.gpu_seq.data_ptr(),
                main_s.cuda_stream,
            )
            if rc != 0:
                raise RuntimeError(f"[dsv41-sparse-dma] L{hc.layer_idx} mask kernel cudaError={rc}")
            # 2. Hot experts in HBM3e [0 .. K-1] -> runs on 144 SMs overlapped with Grace DMA!
            trtllm_fp4_block_scale_routed_moe(
                topk_ids=(ids_c, w_c),
                routing_bias=None,
                hidden_states=xq_c,
                hidden_states_scale=xs_c,
                gemm1_weights=hc.w1_hot,
                gemm1_weights_scale=hc.w1s_hot,
                gemm1_bias=hc.w1_bias_hot,
                gemm1_alpha=hc.gemm1_alpha_hot,
                gemm1_beta=hc.gemm1_beta_hot,
                gemm1_clamp_limit=hc.gemm1_clamp_hot,
                gemm2_weights=hc.w2_hot,
                gemm2_weights_scale=hc.w2s_hot,
                gemm2_bias=hc.w2_bias_hot,
                output1_scale_scalar=None,
                output1_scale_gate_scalar=None,
                output2_scale_scalar=None,
                num_experts=global_num_experts,
                top_k=topk,
                n_group=None,
                topk_group=None,
                intermediate_size=self.intermediate_size_per_partition,
                local_expert_offset=0,
                local_num_experts=hc.num_hot,
                routed_scaling_factor=None,
                routing_method_type=RoutingMethodType.Renormalize,
                do_finalize=True,
                enable_pdl=True,
                activation_type=act_type,
                output=out_c,
                tune_max_num_tokens=tune_max,
            )
            # 3. Eager break (or direct eager): wait for coherent bitmask on Grace CPU,
            #    cudaMemcpyBatchAsync ONLY active cold experts into HBM slot at 370 GB/s,
            #    skip Cold MoE completely if n_act==0, else run Cold-HBM MoE + out_c.add_!
            in_cap = cap is not None and cap._capturing
            w_xq = weak_ref_tensor(xq_c) if (in_cap and weak_ref_tensor is not None) else xq_c
            w_xs = (
                weak_ref_tensor(xs_c)
                if (in_cap and xs_c is not None and weak_ref_tensor is not None)
                else xs_c
            )
            w_ids = weak_ref_tensor(ids_c) if (in_cap and weak_ref_tensor is not None) else ids_c
            w_w = weak_ref_tensor(w_c) if (in_cap and weak_ref_tensor is not None) else w_c
            w_out = weak_ref_tensor(out_c) if (in_cap and weak_ref_tensor is not None) else out_c
            inter_sz = self.intermediate_size_per_partition
            cw1, cw1s, cw2, cw2s = sp.slot_views
            free_ev = dbuf.free_events[sp.dma_slot]
            done_ev = dbuf.done_events[sp.dma_slot]
            dma_stream_ptr = dbuf.dma_stream.cuda_stream
            free_ev_ptr = free_ev.cuda_event
            done_ev_ptr = done_ev.cuda_event
            bcgc_cls = BreakableCUDAGraphCapture

            def _sparse_cold_step() -> None:
                if bcgc_cls is not None and bcgc_cls.is_active():
                    # Capture-time pass: prior graph segment did not execute, so never spin!
                    return
                ms_now = torch.cuda.current_stream(w_out.device)
                n_act = sp.lib.sparse_dma_wait_and_launch(
                    sp.pinned_host_ptr,
                    ctypes.byref(sp.last_seq),
                    hc.num_cold,
                    sp.base_src + sp.w1_s,
                    sp.base_dst + sp.w1_s,
                    sp.stride_w1,
                    sp.base_src + sp.w1s_s,
                    sp.base_dst + sp.w1s_s,
                    sp.stride_w1s,
                    sp.base_src + sp.w2_s,
                    sp.base_dst + sp.w2_s,
                    sp.stride_w2,
                    sp.base_src + sp.w2s_s,
                    sp.base_dst + sp.w2s_s,
                    sp.stride_w2s,
                    ms_now.cuda_stream,
                    dma_stream_ptr,
                    free_ev_ptr,
                    done_ev_ptr,
                )
                if n_act < 0:
                    raise RuntimeError(f"[dsv41-sparse-dma] L{hc.layer_idx} cudaError={-n_act}")
                if n_act > 0:
                    trtllm_fp4_block_scale_routed_moe(
                        topk_ids=(w_ids, w_w),
                        routing_bias=None,
                        hidden_states=w_xq,
                        hidden_states_scale=w_xs,
                        gemm1_weights=cw1,
                        gemm1_weights_scale=cw1s,
                        gemm1_bias=hc.w1_bias_cold,
                        gemm1_alpha=hc.gemm1_alpha_cold,
                        gemm1_beta=hc.gemm1_beta_cold,
                        gemm1_clamp_limit=hc.gemm1_clamp_cold,
                        gemm2_weights=cw2,
                        gemm2_weights_scale=cw2s,
                        gemm2_bias=hc.w2_bias_cold,
                        output1_scale_scalar=None,
                        output1_scale_gate_scalar=None,
                        output2_scale_scalar=None,
                        num_experts=global_num_experts,
                        top_k=topk,
                        n_group=None,
                        topk_group=None,
                        intermediate_size=inter_sz,
                        local_expert_offset=hc.num_hot,
                        local_num_experts=hc.num_cold,
                        routed_scaling_factor=None,
                        routing_method_type=RoutingMethodType.Renormalize,
                        do_finalize=True,
                        enable_pdl=True,
                        activation_type=act_type,
                        output=cold_out,
                        tune_max_num_tokens=tune_max,
                    )
                    w_out.add_(cold_out)
                    free_ev.record(ms_now)

            if in_cap:
                cap.add_eager(_sparse_cold_step)  # type: ignore[union-attr]
            else:
                _sparse_cold_step()
            return None

        cold_hbm_views: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None

        for start in range(0, M, chunk_size):
            end = min(start + chunk_size, M)
            xq_c = x_quant[start:end]
            xs_c = None if x_scale is None else x_scale[start:end]
            ids_c = mapped_ids[start:end]
            w_c = topk_weights[start:end]
            out_c = output[start:end]

            if hc.num_hot > 0 and hc.num_cold > 0:
                cold_out = _get_cold_scratch(out_c)
                if dual_stream_enabled and not use_prefill_dma:
                    # Launch Cold-UVA on dedicated side stream FIRST so C2C DMA/reads
                    # overlap concurrently with Hot-HBM Tensor Core execution on main stream!
                    main_s = torch.cuda.current_stream(out_c.device)
                    cold_s = _get_cold_stream(out_c.device)
                    cold_s.wait_stream(main_s)
                    with torch.cuda.stream(cold_s):
                        trtllm_fp4_block_scale_routed_moe(
                            topk_ids=(ids_c, w_c),
                            routing_bias=None,
                            hidden_states=xq_c,
                            hidden_states_scale=xs_c,
                            gemm1_weights=hc.w1_cold,
                            gemm1_weights_scale=hc.w1s_cold,
                            gemm1_bias=hc.w1_bias_cold,
                            gemm1_alpha=hc.gemm1_alpha_cold,
                            gemm1_beta=hc.gemm1_beta_cold,
                            gemm1_clamp_limit=hc.gemm1_clamp_cold,
                            gemm2_weights=hc.w2_cold,
                            gemm2_weights_scale=hc.w2s_cold,
                            gemm2_bias=hc.w2_bias_cold,
                            output1_scale_scalar=None,
                            output1_scale_gate_scalar=None,
                            output2_scale_scalar=None,
                            num_experts=global_num_experts,
                            top_k=topk,
                            n_group=None,
                            topk_group=None,
                            intermediate_size=self.intermediate_size_per_partition,
                            local_expert_offset=hc.num_hot,
                            local_num_experts=hc.num_cold,
                            routed_scaling_factor=None,
                            routing_method_type=RoutingMethodType.Renormalize,
                            do_finalize=True,
                            enable_pdl=True,
                            activation_type=act_type,
                            output=cold_out,
                            tune_max_num_tokens=tune_max,
                        )
                    trtllm_fp4_block_scale_routed_moe(
                        topk_ids=(ids_c, w_c),
                        routing_bias=None,
                        hidden_states=xq_c,
                        hidden_states_scale=xs_c,
                        gemm1_weights=hc.w1_hot,
                        gemm1_weights_scale=hc.w1s_hot,
                        gemm1_bias=hc.w1_bias_hot,
                        gemm1_alpha=hc.gemm1_alpha_hot,
                        gemm1_beta=hc.gemm1_beta_hot,
                        gemm1_clamp_limit=hc.gemm1_clamp_hot,
                        gemm2_weights=hc.w2_hot,
                        gemm2_weights_scale=hc.w2s_hot,
                        gemm2_bias=hc.w2_bias_hot,
                        output1_scale_scalar=None,
                        output1_scale_gate_scalar=None,
                        output2_scale_scalar=None,
                        num_experts=global_num_experts,
                        top_k=topk,
                        n_group=None,
                        topk_group=None,
                        intermediate_size=self.intermediate_size_per_partition,
                        local_expert_offset=0,
                        local_num_experts=hc.num_hot,
                        routed_scaling_factor=None,
                        routing_method_type=RoutingMethodType.Renormalize,
                        do_finalize=True,
                        enable_pdl=True,
                        activation_type=act_type,
                        output=out_c,
                        tune_max_num_tokens=tune_max,
                    )
                    main_s.wait_stream(cold_s)
                    out_c.add_(cold_out)
                else:
                    # 1. Hot experts in HBM3e [0 .. K-1] -> directly finalized into out_c
                    trtllm_fp4_block_scale_routed_moe(
                        topk_ids=(ids_c, w_c),
                        routing_bias=None,
                        hidden_states=xq_c,
                        hidden_states_scale=xs_c,
                        gemm1_weights=hc.w1_hot,
                        gemm1_weights_scale=hc.w1s_hot,
                        gemm1_bias=hc.w1_bias_hot,
                        gemm1_alpha=hc.gemm1_alpha_hot,
                        gemm1_beta=hc.gemm1_beta_hot,
                        gemm1_clamp_limit=hc.gemm1_clamp_hot,
                        gemm2_weights=hc.w2_hot,
                        gemm2_weights_scale=hc.w2s_hot,
                        gemm2_bias=hc.w2_bias_hot,
                        output1_scale_scalar=None,
                        output1_scale_gate_scalar=None,
                        output2_scale_scalar=None,
                        num_experts=global_num_experts,
                        top_k=topk,
                        n_group=None,
                        topk_group=None,
                        intermediate_size=self.intermediate_size_per_partition,
                        local_expert_offset=0,
                        local_num_experts=hc.num_hot,
                        routed_scaling_factor=None,
                        routing_method_type=RoutingMethodType.Renormalize,
                        do_finalize=True,
                        enable_pdl=True,
                        activation_type=act_type,
                        output=out_c,
                        tune_max_num_tokens=tune_max,
                    )
                    # 2. Cold experts: read from double-buffered HBM3e DMA slot during eager
                    #    prefill (6,251 GB/s, DMA overlapped 95.6% with Hot-HBM + L-1!) or
                    #    directly from pinned Node-0 UVA LPDDR5X during decode/CUDA-graph!
                    if use_prefill_dma:
                        if cold_hbm_views is None:
                            cold_hbm_views = dbuf.get_hbm_views(dma_slot, hc, main_s)
                        cw1, cw1s, cw2, cw2s = cold_hbm_views
                    elif use_intra_dma and intra_done_ev is not None:
                        if cold_hbm_views is None:
                            cold_hbm_views = dbuf.finish_intra_layer(intra_done_ev, hc, main_s)
                        cw1, cw1s, cw2, cw2s = cold_hbm_views
                    else:
                        cw1, cw1s, cw2, cw2s = hc.w1_cold, hc.w1s_cold, hc.w2_cold, hc.w2s_cold

                    trtllm_fp4_block_scale_routed_moe(
                        topk_ids=(ids_c, w_c),
                        routing_bias=None,
                        hidden_states=xq_c,
                        hidden_states_scale=xs_c,
                        gemm1_weights=cw1,
                        gemm1_weights_scale=cw1s,
                        gemm1_bias=hc.w1_bias_cold,
                        gemm1_alpha=hc.gemm1_alpha_cold,
                        gemm1_beta=hc.gemm1_beta_cold,
                        gemm1_clamp_limit=hc.gemm1_clamp_cold,
                        gemm2_weights=cw2,
                        gemm2_weights_scale=cw2s,
                        gemm2_bias=hc.w2_bias_cold,
                        output1_scale_scalar=None,
                        output1_scale_gate_scalar=None,
                        output2_scale_scalar=None,
                        num_experts=global_num_experts,
                        top_k=topk,
                        n_group=None,
                        topk_group=None,
                        intermediate_size=self.intermediate_size_per_partition,
                        local_expert_offset=hc.num_hot,
                        local_num_experts=hc.num_cold,
                        routed_scaling_factor=None,
                        routing_method_type=RoutingMethodType.Renormalize,
                        do_finalize=True,
                        enable_pdl=True,
                        activation_type=act_type,
                        output=cold_out,
                        tune_max_num_tokens=tune_max,
                    )
                    out_c.add_(cold_out)
            else:
                # All-cold layer (num_hot == 0, num_cold == 384)
                trtllm_fp4_block_scale_routed_moe(
                    topk_ids=(ids_c, w_c),
                    routing_bias=None,
                    hidden_states=xq_c,
                    hidden_states_scale=xs_c,
                    gemm1_weights=hc.w1_cold,
                    gemm1_weights_scale=hc.w1s_cold,
                    gemm1_bias=hc.w1_bias_cold,
                    gemm1_alpha=hc.gemm1_alpha_cold,
                    gemm1_beta=hc.gemm1_beta_cold,
                    gemm1_clamp_limit=hc.gemm1_clamp_cold,
                    gemm2_weights=hc.w2_cold,
                    gemm2_weights_scale=hc.w2s_cold,
                    gemm2_bias=hc.w2_bias_cold,
                    output1_scale_scalar=None,
                    output1_scale_gate_scalar=None,
                    output2_scale_scalar=None,
                    num_experts=global_num_experts,
                    top_k=topk,
                    n_group=None,
                    topk_group=None,
                    intermediate_size=self.intermediate_size_per_partition,
                    local_expert_offset=0,
                    local_num_experts=hc.num_cold,
                    routed_scaling_factor=None,
                    routing_method_type=RoutingMethodType.Renormalize,
                    do_finalize=True,
                    enable_pdl=True,
                    activation_type=act_type,
                    output=out_c,
                    tune_max_num_tokens=tune_max,
                )

        if use_prefill_dma and dbuf is not None:
            dbuf.release(dma_slot, main_s)

        return None

    TrtLlmMxfp4ExpertsModularBase.apply = wrapped_apply
    tot_hot = sum(len(h) for h, _ in plan)
    tot_cold = sum(len(c) for _, c in plan)
    print(
        f"[dsv41-hot-cold] Installed per-expert HBM/UVA splitter from {plan_path} "
        f"(total hot={tot_hot}, cold={tot_cold})",
        flush=True,
    )
    return True


if __name__ == "__main__":
    # Exact mathematical equivalence self-test (all-hot, all-cold, mixed + -1 sentinel)
    torch.manual_seed(42)
    E, H, T, K_TOP = 384, 64, 32, 6
    K_HOT = 257
    weights = torch.randn(E, H)
    x = torch.randn(T, H)
    topk_ids = torch.randint(0, E, (T, K_TOP), dtype=torch.int32)
    topk_ids[0, 5] = -1  # test invalid sentinel preservation
    topk_w = torch.softmax(torch.randn(T, K_TOP), dim=-1)

    ref = torch.zeros(T, H)
    for t in range(T):
        for j in range(K_TOP):
            e = int(topk_ids[t, j])
            if e >= 0:
                ref[t] += topk_w[t, j] * (x[t] * weights[e])

    all_e = torch.randperm(E).tolist()
    hot_ids, cold_ids = all_e[:K_HOT], all_e[K_HOT:]
    perm, inv_perm, n_hot = build_layer_permutation(hot_ids, cold_ids, E)
    inv_padded = build_inv_perm_padded(inv_perm, torch.device("cpu"))
    w_hot, w_cold, _ = split_tensor_hot_cold(weights, perm, n_hot)
    mapped = remap_topk_ids(topk_ids, inv_padded)

    out_hot = torch.zeros(T, H)
    out_cold = torch.zeros(T, H)
    for t in range(T):
        for j in range(K_TOP):
            m = int(mapped[t, j])
            if 0 <= m < n_hot:
                out_hot[t] += topk_w[t, j] * (x[t] * w_hot[m])
            elif n_hot <= m < E:
                out_cold[t] += topk_w[t, j] * (x[t] * w_cold[m - n_hot])

    err = (ref - (out_hot + out_cold)).abs().max().item()
    assert err < 1e-5, f"Mismatch: {err}"
    assert int(mapped[0, 5]) == -1
    print(f"HOT_COLD_PERMUTE_SELF_TEST_OK max_abs_err={err:.2e}")
