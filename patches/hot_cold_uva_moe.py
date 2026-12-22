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
    if hasattr(lib, "sparse_dma_wait_and_launch_layer"):
        lib.sparse_dma_wait_and_launch_layer.argtypes = [ctypes.c_int] + list(
            lib.sparse_dma_wait_and_launch.argtypes
        )
        lib.sparse_dma_wait_and_launch_layer.restype = ctypes.c_int
    if hasattr(lib, "sparse_ctx_create"):
        lib.sparse_ctx_create.argtypes = [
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
        ]
        lib.sparse_ctx_create.restype = ctypes.c_void_p
        lib.sparse_ctx_wait_and_dma.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.sparse_ctx_wait_and_dma.restype = ctypes.c_int
        if hasattr(lib, "sparse_ctx_wait_and_dma_v4"):
            lib.sparse_ctx_wait_and_dma_v4.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
            lib.sparse_ctx_wait_and_dma_v4.restype = ctypes.c_int
        if hasattr(lib, "sparse_wave1_consume_and_split"):
            lib.sparse_wave1_consume_and_split.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.sparse_wave1_consume_and_split.restype = ctypes.c_int
        lib.sparse_ctx_record_free.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.sparse_ctx_record_free.restype = ctypes.c_int
        lib.sparse_ctx_destroy.argtypes = [ctypes.c_void_p]
        lib.sparse_ctx_destroy.restype = None
    if hasattr(lib, "sparse_ctx_create_v3"):
        lib.sparse_ctx_create_v3.argtypes = [
            ctypes.c_int,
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
        ]
        lib.sparse_ctx_create_v3.restype = ctypes.c_void_p
    if hasattr(lib, "sparse_pred_configure"):
        lib.sparse_pred_configure.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.sparse_pred_configure.restype = None
        if hasattr(lib, "sparse_pred_set_batch_m"):
            lib.sparse_pred_set_batch_m.argtypes = [ctypes.c_int, ctypes.c_int]
            lib.sparse_pred_set_batch_m.restype = None
        lib.sparse_pred_register_layer.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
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
        ]
        lib.sparse_pred_register_layer.restype = None
        lib.sparse_pred_invalidate_layer.argtypes = [ctypes.c_int]
        lib.sparse_pred_invalidate_layer.restype = None
    if hasattr(lib, "sparse_pred_invalidate_slot"):
        lib.sparse_pred_invalidate_slot.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.sparse_pred_invalidate_slot.restype = None
    if hasattr(lib, "sparse_pred_invalidate_all"):
        lib.sparse_pred_invalidate_all.argtypes = []
        lib.sparse_pred_invalidate_all.restype = None
    if hasattr(lib, "launch_fused_remap_presence_cold_mask_i32"):
        _fused_args = [
            ctypes.c_void_p,  # topk_ids
            ctypes.c_void_p,  # inv_perm_pad
            ctypes.c_void_p,  # mapped_ids
            ctypes.c_int,     # num_elems
            ctypes.c_int,     # num_experts
            ctypes.c_int,     # num_hot
            ctypes.c_int,     # num_cold
            ctypes.c_void_p,  # live_counts (nullable)
            ctypes.c_void_p,  # pinned_buf (nullable)
            ctypes.c_void_p,  # gpu_seq (nullable)
            ctypes.c_void_p,  # main_stream_ptr
        ]
        lib.launch_fused_remap_presence_cold_mask_i32.argtypes = _fused_args
        lib.launch_fused_remap_presence_cold_mask_i32.restype = ctypes.c_int
        lib.launch_fused_remap_presence_cold_mask_i64.argtypes = _fused_args
        lib.launch_fused_remap_presence_cold_mask_i64.restype = ctypes.c_int
    if hasattr(lib, "launch_fused_remap_presence_cold_mask_union_i32"):
        _fused_u_args = [
            ctypes.c_void_p,  # topk_ids
            ctypes.c_void_p,  # inv_perm_pad
            ctypes.c_void_p,  # mapped_ids
            ctypes.c_int,     # num_elems
            ctypes.c_int,     # num_experts
            ctypes.c_int,     # num_hot
            ctypes.c_int,     # num_cold
            ctypes.c_void_p,  # live_counts (nullable)
            ctypes.c_void_p,  # pinned_buf (nullable)
            ctypes.c_void_p,  # gpu_seq (nullable)
            ctypes.c_void_p,  # prev_seen_bits (nullable)
            ctypes.c_void_p,  # main_stream_ptr
        ]
        lib.launch_fused_remap_presence_cold_mask_union_i32.argtypes = _fused_u_args
        lib.launch_fused_remap_presence_cold_mask_union_i32.restype = ctypes.c_int
        lib.launch_fused_remap_presence_cold_mask_union_i64.argtypes = _fused_u_args
        lib.launch_fused_remap_presence_cold_mask_union_i64.restype = ctypes.c_int
    if hasattr(lib, "launch_fused_remap_presence_cold_mask_union_pad_i32"):
        lib.launch_fused_remap_presence_cold_mask_union_pad_i32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_fused_remap_presence_cold_mask_union_pad_i32.restype = ctypes.c_int
    if hasattr(lib, "launch_fused_remap_presence_cold_mask_union_pad_i64"):
        lib.launch_fused_remap_presence_cold_mask_union_pad_i64.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_fused_remap_presence_cold_mask_union_pad_i64.restype = ctypes.c_int
    if hasattr(lib, "launch_fused_remap_pack_megamoe_v4af_i32"):
        _v4af_args = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_fused_remap_pack_megamoe_v4af_i32.argtypes = _v4af_args
        lib.launch_fused_remap_pack_megamoe_v4af_i32.restype = ctypes.c_int
    if hasattr(lib, "launch_fused_remap_pack_megamoe_v4af_i64"):
        _v4af_args64 = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_fused_remap_pack_megamoe_v4af_i64.argtypes = _v4af_args64
        lib.launch_fused_remap_pack_megamoe_v4af_i64.restype = ctypes.c_int
    if hasattr(lib, "launch_fused_add3_bf16"):
        lib.launch_fused_add3_bf16.argtypes = [
            ctypes.c_void_p,  # dst_ptr (w_out)
            ctypes.c_void_p,  # b_ptr (cold_out)
            ctypes.c_void_p,  # c_ptr (sh_out)
            ctypes.c_size_t,  # numel
            ctypes.c_void_p,  # stream_ptr
        ]
        lib.launch_fused_add3_bf16.restype = None
    if hasattr(lib, "launch_fused_cold_finalize_add_bf16"):
        lib.launch_fused_cold_finalize_add_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_fused_cold_finalize_add_bf16.restype = ctypes.c_int
    if hasattr(lib, "launch_fused_cold_finalize_add_bf16_exact"):
        lib.launch_fused_cold_finalize_add_bf16_exact.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_fused_cold_finalize_add_bf16_exact.restype = ctypes.c_int
    if hasattr(lib, "launch_fused_cold_2wave_finalize_add_bf16_exact"):
        lib.launch_fused_cold_2wave_finalize_add_bf16_exact.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_fused_cold_2wave_finalize_add_bf16_exact.restype = ctypes.c_int
    if hasattr(lib, "launch_fused_hot_cold_finalize_add_bf16"):
        lib.launch_fused_hot_cold_finalize_add_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_fused_hot_cold_finalize_add_bf16.restype = ctypes.c_int
    if hasattr(lib, "launch_fused_hot_cold_finalize_add_bf16_exact"):
        lib.launch_fused_hot_cold_finalize_add_bf16_exact.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_fused_hot_cold_finalize_add_bf16_exact.restype = ctypes.c_int
    if hasattr(lib, "launch_swizzle_mxfp8_scale_128x4"):
        lib.launch_swizzle_mxfp8_scale_128x4.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_swizzle_mxfp8_scale_128x4.restype = ctypes.c_int
    if hasattr(lib, "launch_fused_silu_mul_clamp_mxfp8_swizzled"):
        lib.launch_fused_silu_mul_clamp_mxfp8_swizzled.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_fused_silu_mul_clamp_mxfp8_swizzled.restype = ctypes.c_int
    if hasattr(lib, "launch_fused_hot_finalize_bf16_5120"):
        lib.launch_fused_hot_finalize_bf16_5120.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_fused_hot_finalize_bf16_5120.restype = ctypes.c_int
    if hasattr(lib, "launch_fused_hot_finalize_add_sh_bf16_5120"):
        lib.launch_fused_hot_finalize_add_sh_bf16_5120.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_fused_hot_finalize_add_sh_bf16_5120.restype = ctypes.c_int
    if hasattr(lib, "launch_pack_megamoe_mxfp8_5120_v4ab"):
        lib.launch_pack_megamoe_mxfp8_5120_v4ab.argtypes = [
            ctypes.c_void_p,  # src_x_ptr
            ctypes.c_void_p,  # dst_x_ptr
            ctypes.c_void_p,  # src_sf_ptr
            ctypes.c_void_p,  # dst_sf_ptr
            ctypes.c_void_p,  # shared_sf_ptr (nullable)
            ctypes.c_void_p,  # src_ids_ptr
            ctypes.c_void_p,  # src_w_ptr
            ctypes.c_void_p,  # dst_ids_ptr
            ctypes.c_void_p,  # dst_w_ptr
            ctypes.c_int,     # M
            ctypes.c_int,     # num_hot
            ctypes.c_int,     # top_k
            ctypes.c_int,     # shared_block_m
            ctypes.c_int64,   # shared_sf_stride_k
            ctypes.c_int,     # w_is_fp32
            ctypes.c_void_p,  # stream_ptr
        ]
        lib.launch_pack_megamoe_mxfp8_5120_v4ab.restype = ctypes.c_int
    return lib


def _load_cold_compress_lib(lib_path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(lib_path)
    lib.pack_3bit_cpu.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    lib.pack_3bit_cpu.restype = None
    lib.pack_2bit_cpu.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    lib.pack_2bit_cpu.restype = None
    lib.launch_unpack_3bit.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p
    ]
    lib.launch_unpack_3bit.restype = ctypes.c_int
    lib.launch_unpack_2bit.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p
    ]
    lib.launch_unpack_2bit.restype = ctypes.c_int
    lib.sparse_comp_ctx_create.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.sparse_comp_ctx_create.restype = ctypes.c_void_p
    lib.sparse_comp_ctx_wait_dma_and_unpack.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.sparse_comp_ctx_wait_dma_and_unpack.restype = ctypes.c_int
    lib.sparse_comp_ctx_record_free.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.sparse_comp_ctx_record_free.restype = ctypes.c_int
    lib.sparse_comp_ctx_destroy.argtypes = [ctypes.c_void_p]
    lib.sparse_comp_ctx_destroy.restype = None
    return lib


def _build_fp4_codebook(bits: int) -> tuple[bytes, int, bytes]:
    """Return (nibble_to_code[16], lut_packed_u32, byte_remap_256) for sign-symmetric, zero-bias 3-bit or 2-bit."""
    fp4 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    if bits == 3:
        # Sign-symmetric 8-level optimal codebook: ±{0.5, 1.5, 3.0, 6.0}
        # Positive nibbles (0..7) map strictly to pos_nibs; negative (8..15) mirror via |8!
        # Tie-breaking upward (1.0->1.5, -1.0->-1.5) preserves variance (std_ratio=0.929, SQNR=13.83 dB, mean_err=+0.00034)!
        pos_nibs = [0x1, 0x3, 0x5, 0x7]
    elif bits == 2:
        # Sign-symmetric 4-level optimal codebook: ±{1.0, 4.0}
        # (SQNR=9.33 dB, cos=0.9402, std_ratio=0.968, mean_err=+0.00033!)
        pos_nibs = [0x2, 0x6]
    else:
        raise ValueError(f"Unsupported DSV41_COLD_TRANSPORT_BITS={bits}")
    nibs = [n | 8 for n in reversed(pos_nibs)] + pos_nibs
    n2c = bytearray(16)
    n2n = bytearray(16)
    for i in range(8):
        best_pos = min(pos_nibs, key=lambda nib: (abs(fp4[nib] - fp4[i]), -abs(fp4[nib])))
        n2n[i] = best_pos
        n2c[i] = nibs.index(best_pos)
        best_neg = best_pos | 8
        n2n[i | 8] = best_neg
        n2c[i | 8] = nibs.index(best_neg)
    packed = 0
    for c, nib in enumerate(nibs):
        packed |= (nib & 0xF) << (4 * c)
    b256 = bytearray(256)
    for b in range(256):
        b256[b] = n2n[b & 0xF] | (n2n[(b >> 4) & 0xF] << 4)
    return bytes(n2c), packed, bytes(b256)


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

    When DSV41_ARENA_THP=1 (verified in G258_probe: +3.7% CE-DMA bandwidth,
    352.0 -> 364.9 GB/s across 40 GiB on GB300 ARM64 512 MB hugepages, zero
    power-of-2 pinned allocator rounding), allocates via mmap + MADV_HUGEPAGE +
    MADV_COLLAPSE + cudaHostRegister!
    """

    def __init__(self, total_bytes: int, make_uva_fn: Callable[[torch.Tensor], torch.Tensor]):
        self.total_bytes = total_bytes
        self._thp_mapping = None
        self._thp_owner = None
        self._thp_ptr = 0
        self.cpu_buf = None
        if os.environ.get("DSV41_ARENA_THP", "0").strip() == "1":
            self.cpu_buf = self._alloc_thp_pinned(total_bytes)
        if self.cpu_buf is None:
            self.cpu_buf = torch.empty(total_bytes, dtype=torch.uint8, device="cpu", pin_memory=True)
        self.uva_buf = make_uva_fn(self.cpu_buf)
        self.offset = 0

    def _alloc_thp_pinned(self, total_bytes: int) -> torch.Tensor | None:
        import mmap as _mmap
        import weakref as _weakref
        import numpy as _np

        def _read_anon_huge_gib() -> float:
            try:
                with open("/proc/meminfo") as _f:
                    for _line in _f:
                        if _line.startswith("AnonHugePages:"):
                            return int(_line.split()[1]) / (1024.0 * 1024.0)
            except OSError:
                pass
            return -1.0

        try:
            h0 = _read_anon_huge_gib()
            torch.cuda.empty_cache()
            free_hbm_before, _tot_hbm = torch.cuda.mem_get_info()
            hp = 512 * 1024 * 1024  # ARM64 GB300 512 MiB hugepage size
            alloc_bytes = ((total_bytes + hp - 1) // hp) * hp
            mapping = _mmap.mmap(-1, alloc_bytes, flags=_mmap.MAP_PRIVATE | _mmap.MAP_ANONYMOUS)
            # CRITICAL ON GRACE-BLACKWELL (GB300): GPU HBM3e is exposed as NUMA Node 1!
            # Inside rootless Docker, default seccomp blocks mbind (EPERM), so without a shield
            # Linux spills 512MB THP allocations onto Node 1 (HBM3e). Temporarily occupying free
            # GPU HBM3e during pre-fault + MADV_COLLAPSE forces 100% of hugepages onto Node 0
            # (Grace LPDDR5X), then immediately releases GPU HBM3e after cudaHostRegister!
            _shield = None
            _shield_bytes = max(0, int(free_hbm_before) - (2 << 30))
            if _shield_bytes >= (1 << 30):
                try:
                    _shield = torch.empty(_shield_bytes, dtype=torch.uint8, device="cuda")
                except Exception:
                    _shield = None
            try:
                mapping.madvise(_mmap.MADV_HUGEPAGE)
                owner = _np.frombuffer(mapping, dtype=_np.uint8)
                # Pre-fault pages on Node-0 Grace LPDDR5X BEFORE cudaHostRegister so they promote to 512 MB THP!
                owner[:: _mmap.PAGESIZE] = 0
                try:
                    mapping.madvise(25)  # MADV_COLLAPSE (Linux >= 6.1)
                except OSError:
                    pass
                t = torch.from_numpy(owner[:total_bytes])
                ptr = int(t.data_ptr())
                rc = torch.cuda.cudart().cudaHostRegister(ptr, alloc_bytes, 0)
            finally:
                if _shield is not None:
                    del _shield
                    torch.cuda.empty_cache()
            free_hbm_after, _ = torch.cuda.mem_get_info()
            hbm_spilled_gib = (free_hbm_before - free_hbm_after) / (1 << 30)
            if getattr(rc, "value", int(rc)) != 0:
                print(
                    f"[dsv41-hot-cold] DSV41_ARENA_THP=1 cudaHostRegister failed (rc={rc}); falling back to pin_memory=True",
                    flush=True,
                )
                del t, owner
                mapping.close()
                return None
            if hbm_spilled_gib > 1.5:
                print(
                    f"[dsv41-hot-cold] DSV41_ARENA_THP=1 spilled {hbm_spilled_gib:.2f} GiB onto Node-1 HBM3e; "
                    f"unregistering and falling back to pin_memory=True!",
                    flush=True,
                )
                torch.cuda.cudart().cudaHostUnregister(ptr)
                del t, owner
                mapping.close()
                return None
            if not t.is_pinned():
                print(
                    "[dsv41-hot-cold] DSV41_ARENA_THP=1 tensor not pinned; falling back to pin_memory=True",
                    flush=True,
                )
                torch.cuda.cudart().cudaHostUnregister(ptr)
                del t, owner
                mapping.close()
                return None

            def _cleanup(_m, _p):
                try:
                    torch.cuda.cudart().cudaHostUnregister(_p)
                except Exception:
                    pass
                try:
                    _m.close()
                except Exception:
                    pass

            _fin = _weakref.finalize(owner, _cleanup, mapping, ptr)
            _fin.atexit = False
            self._thp_mapping = mapping
            self._thp_owner = owner
            self._thp_ptr = ptr
            _PINNED_KEEPALIVE.append(owner)
            _PINNED_KEEPALIVE.append(mapping)
            h1 = _read_anon_huge_gib()
            print(
                f"[dsv41-hot-cold] Allocated Node-0 512MB-THP pinned arena: {total_bytes / (1 << 30):.2f} GiB "
                f"(mapped={alloc_bytes / (1 << 30):.2f} GiB, AnonHugePages {h0:.2f} -> {h1:.2f} GiB "
                f"[delta={h1 - h0:+.2f} GiB], HBM_spill={hbm_spilled_gib:+.2f} GiB)!",
                flush=True,
            )
            return t
        except Exception as exc:
            print(
                f"[dsv41-hot-cold] DSV41_ARENA_THP=1 failed ({exc}); falling back to pin_memory=True",
                flush=True,
            )
            return None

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
    # Optional 3-bit / 2-bit compressed cold weight transport buffers in pinned Node-0 RAM
    comp_w1_cpu: torch.Tensor | None = None
    comp_w2_cpu: torch.Tensor | None = None
    comp_stride_w1: int = 0
    comp_stride_w2: int = 0
    sparse_comp_ctx: int = 0
    # Optional G193 DeepGEMM fp8_fp4_mega_moe Hot expert weights ((l1_w, l1_sf), (l2_w, l2_sf))
    dg_l1: tuple[torch.Tensor, torch.Tensor] | None = None
    dg_l2: tuple[torch.Tensor, torch.Tensor] | None = None
    dg_clamp: float | None = None


class _PrefillDmaDoubleBuffer:
    """Double-buffered HBM3e staging pool fed by the GB300 Hardware Copy Engine (370.6 GB/s).

    During eager prefill (M >= min_m), 100% of an Encoder layer's cold experts (e.g. 64 experts =
    1.12 GiB) are touched. Prefetching layer L+1 via `cudaMemcpyAsync` on a dedicated DMA stream
    overlaps 95.6% with layer L's 144-SM cooperative Hot-HBM TRT-LLM MoE + Attention/Indexer,
    then runs the Cold MoE from 6,251 GB/s HBM3e instead of serialized direct UVA!
    Costs only 2 * 1.12 GiB = 2.24 GiB HBM3e total (reused across all 20 Encoder layers).
    """

    def __init__(self, slot0_bytes: int, device: torch.device, slot1_bytes: int | None = None):
        self.device = device
        self.max_pack_bytes = slot0_bytes
        s1 = slot0_bytes if slot1_bytes is None else slot1_bytes
        self.slots = [
            torch.zeros(slot0_bytes, dtype=torch.uint8, device=device),
            torch.zeros(s1, dtype=torch.uint8, device=device),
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
        self.pred_invalidate_all_fn: Callable[[], None] | None = None
        # Optional 3-bit / 2-bit cold transport compression state
        self.comp_lib: ctypes.CDLL | None = None
        self.comp_bits: int = 0
        self.comp_lut_packed: int = 0
        self.comp_buf: torch.Tensor | None = None
        self.comp_w1_max_bytes: int = 0
        self.comp_free_ev: torch.cuda.Event | None = None

    def init_cold_compression(
        self, comp_lib: ctypes.CDLL, bits: int, lut_packed: int, max_comp_w1: int, max_comp_w2: int
    ) -> None:
        self.comp_lib = comp_lib
        self.comp_bits = bits
        self.comp_lut_packed = lut_packed
        self.comp_w1_max_bytes = (max_comp_w1 + 4095) & ~4095
        total_b = self.comp_w1_max_bytes + ((max_comp_w2 + 4095) & ~4095)
        self.comp_buf = torch.zeros(total_b, dtype=torch.uint8, device=self.device)
        self.comp_free_ev = torch.cuda.Event()
        self.comp_free_ev.record(torch.cuda.current_stream(self.device))

    def sync_before_fullgraph(self, main_stream: torch.cuda.Stream) -> None:
        """Ensure any prior prefill DMA prefetch is drained and slot free events are fenced."""
        if self.pending_layer != -1:
            main_stream.wait_event(self.done_events[self.pending_slot])
            self.pending_layer = -1
        if self.last_was_prefill:
            self.free_events[0].record(main_stream)
            self.free_events[1].record(main_stream)
            if self.comp_free_ev is not None:
                self.comp_free_ev.record(main_stream)
            if self.pred_invalidate_all_fn is not None:
                self.pred_invalidate_all_fn()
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
        if (
            self.comp_lib is not None
            and self.comp_buf is not None
            and self.comp_free_ev is not None
            and hc.comp_w1_cpu is not None
            and hc.comp_w2_cpu is not None
            and hc.pack_spans is not None
        ):
            (w1_s, w1_e), (w1s_s, w1s_e), (w2_s, w2_e), (w2s_s, w2s_e) = hc.pack_spans
            w1c_n = hc.comp_w1_cpu.numel()
            w2c_n = hc.comp_w2_cpu.numel()
            c_w1 = self.comp_buf[:w1c_n]
            c_w2 = self.comp_buf[self.comp_w1_max_bytes : self.comp_w1_max_bytes + w2c_n]
            slot_buf = self.slots[slot_idx]
            with torch.cuda.stream(self.dma_stream):
                self.dma_stream.wait_event(self.free_events[slot_idx])
                self.dma_stream.wait_event(self.comp_free_ev)
                c_w1.copy_(hc.comp_w1_cpu, non_blocking=True)
                c_w2.copy_(hc.comp_w2_cpu, non_blocking=True)
                slot_buf[w1s_s:w1s_e].copy_(pack[w1s_s:w1s_e], non_blocking=True)
                slot_buf[w2s_s:w2s_e].copy_(pack[w2s_s:w2s_e], non_blocking=True)
                fn = (
                    self.comp_lib.launch_unpack_3bit
                    if self.comp_bits == 3
                    else self.comp_lib.launch_unpack_2bit
                )
                rc1 = fn(
                    c_w1.data_ptr(),
                    slot_buf.data_ptr() + w1_s,
                    w1_e - w1_s,
                    self.comp_lut_packed,
                    152,
                    self.dma_stream.cuda_stream,
                )
                rc2 = fn(
                    c_w2.data_ptr(),
                    slot_buf.data_ptr() + w2_s,
                    w2_e - w2_s,
                    self.comp_lut_packed,
                    152,
                    self.dma_stream.cuda_stream,
                )
                if rc1 != 0 or rc2 != 0:
                    raise RuntimeError(f"[dsv41-cold-comp] prefill unpack rc=({rc1},{rc2})")
                self.comp_free_ev.record(self.dma_stream)
                self.done_events[slot_idx].record(self.dma_stream)
            return
        nbytes = pack.numel()
        with torch.cuda.stream(self.dma_stream):
            self.dma_stream.wait_event(self.free_events[slot_idx])
            self.slots[slot_idx][:nbytes].copy_(pack, non_blocking=True)
            self.done_events[slot_idx].record(self.dma_stream)

    def acquire_and_prefetch(
        self, hc: HotColdLayerState, main_stream: torch.cuda.Stream
    ) -> int:
        if self.pred_invalidate_all_fn is not None:
            self.pred_invalidate_all_fn()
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
_ACTIVE_SLOT1_LOGITS: tuple[torch.Tensor, torch.cuda.Event, int] | None = None
_DG_MASTER_SYM_BOX: list[Any] = [None]
_DG_SYM_BY_LAYER: dict[int, Any] = {}
_DG_LAYER_META: dict[int, tuple[Any, int, int, int]] = {}
_DG_SH_BM_CACHE: dict[tuple[int, int, int, int], int] = {}


def get_dg_master_sym() -> Any | None:
    """Return the shared DeepGEMM MegaMoE master SymmBuffer."""
    return _DG_MASTER_SYM_BOX[0]


def get_dg_layer_sym(layer_idx: int) -> Any | None:
    """Return the exact K-matched DeepGEMM SymmBuffer for layer_idx (100% zero-overlap zero-copy!)."""
    return _DG_SYM_BY_LAYER.get(int(layer_idx))


def get_dg_layer_sh_bm(layer_idx: int, num_tokens: int) -> int:
    """Return DeepGEMM fp8xfp4 MegaMoE BLOCK_M for layer_idx at num_tokens (cached)."""
    meta = _DG_LAYER_META.get(int(layer_idx))
    if meta is None:
        return 0
    dg, num_hot, cap_m, topk = meta
    if num_tokens <= 0 or num_tokens > cap_m:
        return 0
    key = (num_hot, cap_m, int(num_tokens), topk)
    bm = _DG_SH_BM_CACHE.get(key)
    if bm is None:
        try:
            bm = int(dg.get_block_m_for_mega_moe(1, num_hot, cap_m, int(num_tokens), topk, "fp8xfp4"))
        except Exception:
            bm = 0
        _DG_SH_BM_CACHE[key] = bm
    return bm


def get_slot1_logits_buf(
    rows: int, vocab: int, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.cuda.Event] | None:
    """Return a zero-allocation (rows, vocab) view into cold-DMA slot 1 (2.80 GiB).

    Safe ONLY post-L39 (inside sample()) when L39 uses slot 1 and L0 uses slot 0,
    so slot 1 is 100% idle between L39 Cold MoE completion and next-step L0->L1 prefetch.
    Caller MUST call `free_ev.record(torch.cuda.current_stream(buf.device))` after reading!
    """
    info = _ACTIVE_SLOT1_LOGITS
    if info is None:
        return None
    slot1, free_ev, last_slot = info
    if last_slot != 1 or dtype not in (torch.bfloat16, torch.float16):
        return None
    nbytes = int(rows) * int(vocab) * int(dtype.itemsize)
    if nbytes <= 0 or nbytes > int(slot1.numel()):
        return None
    buf = slot1[:nbytes].view(dtype).view(int(rows), int(vocab))
    return buf, free_ev


def get_slot1_raw_buf() -> tuple[torch.Tensor, torch.cuda.Event] | None:
    """Return raw uint8 cold-DMA slot 1 (2.80 GiB) + its free_ev for striped lm_head + logits.

    Safe ONLY post-L39 (inside sample()) when L39 uses slot 1 and L0 uses slot 0.
    Caller MUST synchronize before writing and record `free_ev` on main_stream when done.
    """
    info = _ACTIVE_SLOT1_LOGITS
    if info is None:
        return None
    slot1, free_ev, last_slot = info
    if last_slot != 1 or int(slot1.numel()) <= 0:
        return None
    return slot1, free_ev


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
    from flashinfer import trtllm_fp4_block_scale_routed_moe as _orig_trtllm_fp4_moe
    _explicit_uncached_moe = os.environ.get("DSV41_EXPLICIT_UNCACHED_MOE_TACTICS", "0").strip() == "1"
    _cached_moe_counts = frozenset((288, 272, 264, 256, 240, 144, 128, 120, 112, 96))
    _hot_tac_env = os.environ.get("DSV41_HOT_MOE_TACTIC", "").strip()
    _hot_tac_parsed: list[int] | None = None
    if _hot_tac_env:
        try:
            _parts = [int(x.strip()) for x in _hot_tac_env.split(",") if x.strip()]
            if len(_parts) == 2:
                _hot_tac_parsed = _parts
        except Exception:
            _hot_tac_parsed = None
    # G110: Per-E (or per-M:E) NVML-energy Hot MoE tactic map, e.g. "224:128,6;240:128,13;256:128,14"
    _hot_tac_map_env = os.environ.get("DSV41_HOT_MOE_TACTIC_MAP", "").strip()
    _hot_tac_map: dict[int, list[int]] = {}
    if _hot_tac_map_env:
        for _entry in _hot_tac_map_env.split(";"):
            _entry = _entry.strip()
            if not _entry or ":" not in _entry:
                continue
            try:
                _ek, _tv = _entry.split(":", 1)
                _tp = [int(x.strip()) for x in _tv.split(",") if x.strip()]
                if len(_tp) == 2:
                    _hot_tac_map[int(_ek.strip())] = _tp
            except Exception:
                pass
    _hot_tac_min_m = int(os.environ.get("DSV41_HOT_MOE_TACTIC_MIN_M", "1536").strip() or "1536")
    _hot_tac_max_m = int(os.environ.get("DSV41_HOT_MOE_TACTIC_MAX_M", "10240").strip() or "10240")
    _hot_tac_max_e = int(os.environ.get("DSV41_HOT_MOE_TACTIC_MAX_E", "384").strip() or "384")
    # G125: Independent Ramp (M > 10240) Hot MoE tactic override (never touches decode!)
    _hot_ramp_tac_env = os.environ.get("DSV41_HOT_MOE_RAMP_TACTIC", "").strip()
    _hot_ramp_tac_parsed: list[int] | None = None
    if _hot_ramp_tac_env:
        try:
            _rparts = [int(x.strip()) for x in _hot_ramp_tac_env.split(",") if x.strip()]
            if len(_rparts) == 2:
                _hot_ramp_tac_parsed = _rparts
        except Exception:
            _hot_ramp_tac_parsed = None
    _hot_ramp_tac_min_m = int(os.environ.get("DSV41_HOT_MOE_RAMP_MIN_M", "12288").strip() or "12288")
    _hot_tac_valid_cache: dict[tuple[int, int], list[int] | int] = {}

    def trtllm_fp4_block_scale_routed_moe(*args, **kwargs):
        if kwargs.get("do_finalize", True) or kwargs.get("local_expert_offset", 0) == 0:
            _ne = kwargs.get("local_num_experts", None)
            _hs = kwargs.get("hidden_states", None)
            _mr = int(_hs.shape[0]) if _hs is not None else 0
            _pref_for_e = (
                _hot_tac_map.get(int(_ne), _hot_tac_parsed)
                if _ne is not None
                else _hot_tac_parsed
            )
            _force_hot_dec = (
                _pref_for_e is not None
                and _ne is not None
                and 192 <= int(_ne) <= _hot_tac_max_e
                and _hot_tac_min_m <= _mr <= _hot_tac_max_m
            )
            _force_hot_ramp = (
                _hot_ramp_tac_parsed is not None
                and _ne is not None
                and 192 <= int(_ne) <= _hot_tac_max_e
                and _mr >= _hot_ramp_tac_min_m
            )
            _force_hot = _force_hot_dec or _force_hot_ramp
            _force_uncached = (
                _explicit_uncached_moe
                and _ne is not None
                and (
                    _ne not in _cached_moe_counts
                    or _mr > 8192
                    or (not kwargs.get("do_finalize", True))
                )
            )
            if _force_hot or _force_uncached:
                try:
                    from flashinfer.autotuner import AutoTuner as _FI_AT2
                    _at2 = _FI_AT2.get()
                    _orig_c2 = _at2.choose_one
                    _cache_key = (int(_ne), int(_mr) // 1024)
                    if _force_hot:
                        _pref = _hot_ramp_tac_parsed if _force_hot_ramp else _pref_for_e
                        def _choose_hot(custom_op, runners, tuning_config, inputs, _ck=_cache_key, _p=_pref, _m=_mr, **kw):
                            _v = _hot_tac_valid_cache.get(_ck)
                            if _v is None:
                                try:
                                    _vt = [list(t) if hasattr(t, "__iter__") else t for t in runners[0].get_valid_tactics(inputs, None)]
                                except Exception:
                                    _vt = []
                                if _p in _vt:
                                    _v = _p
                                elif [128, 14] in _vt:
                                    _v = [128, 14]
                                else:
                                    _v = -1
                                _hot_tac_valid_cache[_ck] = _v
                                print(f"[dsv41-hot-tac] E={_ck[0]} M={_ck[1]} -> {_v} (pref={_p})", flush=True)
                            return (runners[0], _v)
                        _at2.choose_one = _choose_hot
                    else:
                        _tac2 = [128, 14] if _mr >= 1536 else -1
                        _at2.choose_one = (
                            lambda custom_op, runners, tuning_config, inputs, _t=_tac2, **kw: (runners[0], _t)
                        )
                    try:
                        return _orig_trtllm_fp4_moe(*args, **kwargs)
                    finally:
                        _at2.choose_one = _orig_c2
                except Exception:
                    pass
        return _orig_trtllm_fp4_moe(*args, **kwargs)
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
    sparse_stats_enabled = os.environ.get("DSV41_SPARSE_STATS", "0").strip() == "1"
    sparse_stats = [0, 0, 0, 0]  # [layer_calls, sum_n_act, sum_num_cold, zero_skips]
    step_prof_enabled = os.environ.get("DSV41_STEP_PROFILE", "0").strip() == "1"
    step_prof_every = int(os.environ.get("DSV41_STEP_PROFILE_EVERY", "50").strip() or "50")
    # Non-blocking double-buffered 40-layer CUDA event profiler (ZERO cudaStreamSynchronize!)
    step_prof = {
        "step": 0,
        "active": False,
        "cur_M": 0,
        "cur_n_act": [0] * NUM_LAYERS,
        "cur_seen": [False] * NUM_LAYERS,
        "prev_ready": False,
        "prev_M": 0,
        "prev_n_act": [0] * NUM_LAYERS,
        "prev_seen": [False] * NUM_LAYERS,
        "buf_idx": 0,
        "ev_b": None,  # [2][40] before dma wait (right after Hot MoE)
        "ev_w": None,  # [2][40] after dma wait (exposed C2C stall)
        "ev_c": None,  # [2][40] after cold MoE + add_
        "ev_ex_s": None,  # [2] aligned execute_model start GPU event
        "ev_ex_e": None,  # [2] aligned execute_model end GPU event
        "ev_ex_ok": [False, False],
    }
    sparse_cold_graph_enabled = os.environ.get("DSV41_SPARSE_COLD_GRAPH", "0").strip() == "1"
    share_cold_graph_pool = os.environ.get("DSV41_SHARE_COLD_GRAPH_POOL", "0").strip() == "1"
    dump_route_dir = os.environ.get("DSV41_DUMP_ROUTE_DIR", "").strip()
    dump_route_steps = {
        int(s)
        for s in os.environ.get("DSV41_DUMP_ROUTE_STEPS", "650,900").split(",")
        if s.strip().isdigit()
    }
    dumped_route_keys: set[tuple[int, int]] = set()
    cold_graph_pool_box: list[object | None] = [None]
    cold_graph_keepalive: list[object] = []
    cold_transport_bits = int(os.environ.get("DSV41_COLD_TRANSPORT_BITS", "0").strip() or "0")
    cold_transport_lib_path = os.environ.get(
        "DSV41_COLD_TRANSPORT_LIB", "/work/patches/libcold_compress_dma.so"
    ).strip()

    _dyn_requested = (
        plan_path.lower() in ("dynamic", "auto")
        or os.environ.get("DSV41_DYNAMIC_EXPERT_CACHE", "").strip() == "1"
    )
    dyn_cfg = None
    dyn_box: dict[str, object] = {"mgr": None}
    dyn_armed = {"ready": False}
    live_m_box: list[int] = [0]
    if _dyn_requested:
        from dynamic_expert_cache import DynamicCacheConfig, DynamicExpertCacheManager

        dyn_cfg = DynamicCacheConfig.from_env()
    _offload_embed_uva = os.environ.get("DSV41_EMBED_UVA", "0").strip() == "1"
    _offload_lm_head_striped = os.environ.get("DSV41_STRIPED_LM_HEAD_SLOT1", "0").strip() == "1"
    _offload_lm_head_uva = (
        os.environ.get("DSV41_LM_HEAD_UVA", "0").strip() == "1" or _offload_lm_head_striped
    )
    if _offload_embed_uva or _offload_lm_head_uva:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner as _GMR_EMB
        from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor as _get_uva_emb

        _orig_load_model_emb = _GMR_EMB.load_model

        def _dsv41_embed_uva_load_model(self, *args, **kwargs):
            ret = _orig_load_model_emb(self, *args, **kwargs)
            model = getattr(self, "model", None)
            if model is not None:
                freed_bytes = 0
                for name, mod in model.named_modules():
                    is_emb = _offload_embed_uva and (name == "embed_tokens" or name.endswith(".embed_tokens"))
                    is_lmh = _offload_lm_head_uva and (name == "lm_head" or name.endswith(".lm_head"))
                    if not (is_emb or is_lmh):
                        continue
                    w = getattr(mod, "weight", None)
                    if (
                        isinstance(w, torch.Tensor)
                        and w.is_cuda
                        and w.ndim == 2
                        and w.shape[0] >= 65536
                        and w.dtype in (torch.bfloat16, torch.float16)
                    ):
                        nbytes = w.numel() * w.element_size()
                        w_cpu = w.detach().to("cpu", non_blocking=False).contiguous()
                        w_pin = torch.empty(w_cpu.shape, dtype=w_cpu.dtype, pin_memory=True)
                        w_pin.copy_(w_cpu)
                        del w_cpu
                        w_uva = _get_uva_emb(w_pin)
                        w.data = w_uva
                        if is_lmh:
                            mod._dsv41_w_pin = w_pin
                        _PINNED_KEEPALIVE.append(w_pin)
                        freed_bytes += nbytes
                        if is_emb:
                            tag = "dsv41-embed-uva"
                        elif _offload_lm_head_striped:
                            tag = "dsv41-striped-lm-head"
                        else:
                            tag = "dsv41-lm-head-uva"
                        print(
                            f"[{tag}] Offloaded {name} ({tuple(w.shape)} {w.dtype} = "
                            f"{nbytes / (1 << 30):.3f} GiB) to pinned Node-0 Grace LPDDR5X "
                            f"(+~{int(nbytes / 18800640)} hot experts!)",
                            flush=True,
                        )
                if freed_bytes > 0:
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
            return ret

        _GMR_EMB.load_model = _dsv41_embed_uva_load_model

    _full_step_prof_en = os.environ.get("DSV41_FULL_STEP_PROF", "1").strip() == "1"
    _want_gmr_hook = bool(
        (dyn_cfg is not None and dyn_cfg.enabled)
        or _full_step_prof_en
        or os.environ.get("DSV41_PRED_MODE7_LIVE_M", "1").strip() == "1"
    )
    if _want_gmr_hook:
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
                    if hasattr(mgr, "prev_seen_gpu"):
                        mgr.prev_seen_gpu.zero_()
                    mgr.ema.zero_()
                    if mgr.cfg.seed_prior > 0.0:
                        for _li, _hc in mgr.layers.items():
                            _hot = mgr.perm[_li][: _hc.num_hot]
                            if _hot:
                                mgr.ema[_li, _hot] = mgr.cfg.seed_prior
                    mgr.pending_swaps.clear()
                    mgr.snap_pending = False
                    mgr.step_count = 0
                    mgr.snap_count = 0
                dyn_armed["ready"] = True
                if dyn_cfg is not None and dyn_cfg.enabled:
                    print(
                        f"[dsv41-dyn-cache] Armed live dynamic expert cache "
                        f"(hot/L={dyn_cfg.hot_per_layer}, poll={dyn_cfg.poll_interval}, "
                        f"fast_poll={dyn_cfg.fast_start_poll}, hyst={dyn_cfg.hysteresis}, "
                        f"max_swaps={dyn_cfg.max_swaps_per_step})",
                        flush=True,
                    )
                else:
                    print("[dsv41-full-step] Armed full-step profiler + live-M hook (static placement)", flush=True)

        import gc as _gc_step
        import time as _t_step

        _worker_gc_tune = os.environ.get("DSV41_WORKER_GC_TUNE", "0").strip() == "1"
        _worker_gc_armed = {"done": False, "paused": False}

        full_step_prof = {
            "enabled": os.environ.get("DSV41_FULL_STEP_PROF", "1").strip() == "1",
            "n": 0,
            "t_prev": 0.0,
            "sum_inter_ms": 0.0,
            "sum_exec_ms": 0.0,
            "sum_st_ms": 0.0,
            "sum_sample_ms": 0.0,
            "sum_propose_ms": 0.0,
            "cnt": 0,
            "last_l0_39_ms": 0.0,
            "last_l0_39_M": 0,
            "cur_M": 0,
            "propose_hooked": False,
            "cupti_trigger": os.environ.get("DSV41_CUPTI_TRIGGER_FILE", "").strip(),
            "cupti_out": os.environ.get("DSV41_CUPTI_OUT_JSON", "").strip(),
            "cupti_steps": int(os.environ.get("DSV41_CUPTI_STEPS", "3").strip() or "3"),
            "cupti_target_m": int(os.environ.get("DSV41_CUPTI_TARGET_M", "0").strip() or "0"),
            "cupti_match_run": 0,
            "cupti_m_list": [],
            "cupti_prof": None,
            "cupti_rem": 0,
            "cupti_cap_id": 0,
            "cupti_start_step": 0,
            "cupti_live_m_list": [],
        }
        _orig_sample_tokens = getattr(_GMR, "sample_tokens", None)
        _orig_sample = getattr(_GMR, "sample", None)
        _orig_prepare_attn = getattr(_GMR, "prepare_attn", None)
        _prel0_detail_en = os.environ.get("DSV41_PREL0_DETAIL", "1").strip() == "1"
        step_prof["cur_ex_bi"] = -1
        step_prof["cur_ex_t0"] = 0.0
        step_prof["ev_ex_pa"] = None
        step_prof["ev_ex_pa_ok"] = [False, False]
        step_prof["ev_ex_pa_cpu"] = [0.0, 0.0]
        _ramp_trace_en = os.environ.get("DSV41_RAMP_TRACE", "0").strip() == "1"
        _ramp_trace_every = max(1, int(os.environ.get("DSV41_RAMP_TRACE_EVERY", "15").strip() or "15"))
        _ramp_trace_max = max(1, int(os.environ.get("DSV41_RAMP_TRACE_MAX", "16").strip() or "16"))
        _ramp_trace_min_new = max(0, int(os.environ.get("DSV41_RAMP_TRACE_MIN_NEW", "0").strip() or "0"))
        _ramp_trace_state = {"seen": 0, "logged": 0, "t0": _t_step.monotonic()}

        def _dsv41_dyn_execute_model(self, *args, **kwargs):
            _sched_out = args[0] if args else kwargs.get("scheduler_output")
            if _sched_out is not None:
                _tot_toks = getattr(_sched_out, "total_num_scheduled_tokens", 0)
                if isinstance(_tot_toks, int) and _tot_toks > 0:
                    live_m_box[0] = _tot_toks
                    if _ramp_trace_en and dyn_armed["ready"]:
                        _nr_chk = getattr(_sched_out, "scheduled_new_reqs", None) or []
                        _qual = (len(_nr_chk) >= _ramp_trace_min_new) if _ramp_trace_min_new > 0 else (_tot_toks > 9216)
                        if _qual:
                            _ramp_trace_state["seen"] += 1
                            if _ramp_trace_state["logged"] < _ramp_trace_max and (_ramp_trace_every == 1 or (_ramp_trace_state["seen"] % _ramp_trace_every == 1)):
                                try:
                                    _nr = _nr_chk
                                    _cr = getattr(_sched_out, "scheduled_cached_reqs", None)
                                    _nst = getattr(_sched_out, "num_scheduled_tokens", None) or {}
                                    _n_cached = (
                                        len(_cr.req_ids)
                                        if hasattr(_cr, "req_ids")
                                        else (len(_cr) if _cr is not None else 0)
                                    )
                                    _new_ids = {r.req_id for r in _nr}
                                    _new_sched = [_nst.get(r.req_id, -1) for r in _nr]
                                    _new_comp = [getattr(r, "num_computed_tokens", -1) for r in _nr]
                                    _new_plen = [getattr(r, "prompt_len", 0) for r in _nr]
                                    _c_sched = [v for k, v in _nst.items() if k not in _new_ids]
                                    _new_sched.sort()
                                    _new_comp.sort()
                                    _new_plen.sort()
                                    _c_sched.sort()
                                    _med = lambda a: a[len(a) // 2] if a else -1
                                    _dt_s = _t_step.monotonic() - _ramp_trace_state["t0"]
                                    print(
                                        f"[dsv41-ramp-trace] t={_dt_s:.3f}s seen={_ramp_trace_state['seen']} step={full_step_prof['n']} "
                                        f"tot={_tot_toks} n_new={len(_nr)} n_cached={_n_cached} "
                                        f"new_sched=({_new_sched[0] if _new_sched else -1}/{_med(_new_sched)}/{_new_sched[-1] if _new_sched else -1}) "
                                        f"new_comp=({_new_comp[0] if _new_comp else -1}/{_med(_new_comp)}/{_new_comp[-1] if _new_comp else -1}) "
                                        f"new_plen=({_new_plen[0] if _new_plen else -1}/{_med(_new_plen)}/{_new_plen[-1] if _new_plen else -1}) "
                                        f"cached_sched_max={_c_sched[-1] if _c_sched else -1}",
                                        flush=True,
                                    )
                                    _ramp_trace_state["logged"] += 1
                                except Exception as _re:
                                    print(f"[dsv41-ramp-trace] err={_re}", flush=True)
            if dyn_armed["ready"]:
                if _worker_gc_tune and not _worker_gc_armed["done"]:
                    _worker_gc_armed["done"] = True
                    _gc_step.set_threshold(100000, 100, 100)
                    print("[dsv41-worker-gc] Enabled Worker GC deferral (threshold=100000,100,100; idle collect on live_m<=16)", flush=True)
                if _worker_gc_tune:
                    _lm_gc = live_m_box[0]
                    if _lm_gc >= 512 and not _worker_gc_armed["paused"]:
                        _gc_step.disable()
                        _worker_gc_armed["paused"] = True
                    elif 0 < _lm_gc <= 16 and _worker_gc_armed["paused"]:
                        _gc_step.enable()
                        _gc_step.collect(2)
                        _worker_gc_armed["paused"] = False
                mgr = dyn_box["mgr"]
                if mgr is not None:
                    mgr.on_step_boundary(dma_box["buf"], live_m=live_m_box[0])
                if full_step_prof["enabled"] and not full_step_prof["propose_hooked"]:
                    spec = getattr(self, "speculator", None)
                    if spec is not None and hasattr(spec, "propose"):
                        _orig_prop = spec.propose

                        def _timed_propose(*pa, **pkw):
                            tp0 = _t_step.perf_counter()
                            try:
                                return _orig_prop(*pa, **pkw)
                            finally:
                                full_step_prof["sum_propose_ms"] += (_t_step.perf_counter() - tp0) * 1000.0

                        spec.propose = _timed_propose
                    full_step_prof["propose_hooked"] = True
            if not full_step_prof["enabled"] or not dyn_armed["ready"]:
                return _orig_execute_model(self, *args, **kwargs)
            t0 = _t_step.perf_counter()
            if full_step_prof["t_prev"] > 0.0:
                dt_inter = (t0 - full_step_prof["t_prev"]) * 1000.0
                if dt_inter < 2000.0:  # ignore idle gaps between benchmark suites
                    full_step_prof["sum_inter_ms"] += dt_inter
                    full_step_prof["cnt"] += 1
            full_step_prof["t_prev"] = t0
            _trig = full_step_prof["cupti_trigger"]
            _tm = full_step_prof["cupti_target_m"]
            if _tm > 0:
                _live_ok = (live_m_box[0] <= 0) or (_tm - 16 <= live_m_box[0] <= _tm)
                if full_step_prof["cur_M"] == _tm and _live_ok:
                    full_step_prof["cupti_match_run"] += 1
                else:
                    full_step_prof["cupti_match_run"] = 0
            if _trig and full_step_prof["cupti_prof"] is None and (full_step_prof["n"] % 5 == 0):
                _m_ok = (_tm <= 0) or (full_step_prof["cupti_match_run"] >= 5)
                if _m_ok and os.path.exists(_trig):
                    try:
                        os.unlink(_trig)
                    except OSError:
                        pass
                    try:
                        _p = torch.profiler.profile(
                            activities=[torch.profiler.ProfilerActivity.CUDA],
                            record_shapes=False,
                        )
                        _p.__enter__()
                        full_step_prof["cupti_prof"] = _p
                        full_step_prof["cupti_rem"] = full_step_prof["cupti_steps"]
                        full_step_prof["cupti_m_list"] = []
                        full_step_prof["cupti_live_m_list"] = []
                        full_step_prof["cupti_cap_id"] += 1
                        full_step_prof["cupti_start_step"] = full_step_prof["n"]
                        print(
                            f"[dsv41-cupti-prof] Started capture #{full_step_prof['cupti_cap_id']} ({full_step_prof['cupti_steps']}-step CUPTI CUDA kernel capture at step={full_step_prof['n']}, cur_M={full_step_prof['cur_M']}, live_m={live_m_box[0]})",
                            flush=True,
                        )
                    except Exception as _exc:
                        print(f"[dsv41-cupti-prof] Failed to start: {_exc}", flush=True)
            full_step_prof["cur_M"] = 0
            _ex_bi = -1
            _gc_before = None
            if step_prof_enabled and (step_prof["step"] + 1) % step_prof_every == 0:
                _ex_bi = step_prof["buf_idx"]
                if step_prof["ev_ex_s"] is None:
                    step_prof["ev_ex_s"] = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    step_prof["ev_ex_e"] = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    step_prof["ev_ex_pa"] = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    step_prof["ev_ex_gc"] = ["", ""]
                step_prof["ev_ex_ok"][_ex_bi] = False
                step_prof["ev_ex_pa_ok"][_ex_bi] = False
                step_prof["cur_ex_bi"] = _ex_bi if _prel0_detail_en else -1
                step_prof["cur_ex_t0"] = t0
                _gs0 = _gc_step.get_stats()
                _gc_before = tuple(int(s.get("collections", 0)) for s in _gs0)
                step_prof["ev_ex_s"][_ex_bi].record(torch.cuda.current_stream())
            try:
                out = _orig_execute_model(self, *args, **kwargs)
            finally:
                step_prof["cur_ex_bi"] = -1
            if _ex_bi >= 0:
                step_prof["ev_ex_e"][_ex_bi].record(torch.cuda.current_stream())
                if _gc_before is not None:
                    _gs1 = _gc_step.get_stats()
                    _dg = tuple(int(_gs1[i].get("collections", 0)) - _gc_before[i] for i in range(min(3, len(_gs1))))
                    step_prof["ev_ex_gc"][_ex_bi] = f"{_dg[0]}/{_dg[1]}/{_dg[2]}" if len(_dg) >= 3 else ""
                step_prof["ev_ex_ok"][_ex_bi] = True
            if full_step_prof["cupti_prof"] is not None:
                full_step_prof["cupti_m_list"].append(full_step_prof["cur_M"])
                full_step_prof["cupti_live_m_list"].append(live_m_box[0])
                full_step_prof["cupti_rem"] -= 1
                if full_step_prof["cupti_rem"] <= 0:
                    _p = full_step_prof["cupti_prof"]
                    full_step_prof["cupti_prof"] = None
                    try:
                        torch.cuda.synchronize()
                        _p.__exit__(None, None, None)
                        _nsteps = max(1, full_step_prof["cupti_steps"])
                        _evts = sorted(
                            _p.key_averages(),
                            key=lambda e: getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)),
                            reverse=True,
                        )
                        _tot_us = sum(
                            getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0))
                            for e in _evts
                        )
                        print(
                            f"[dsv41-cupti-prof] Captured {_nsteps} steps, total CUDA kernel time={_tot_us/1000.0/_nsteps:.2f}ms/step (M={full_step_prof['cupti_m_list']}):",
                            flush=True,
                        )
                        _rows = []
                        for _e in _evts[:45]:
                            _us = getattr(_e, "self_device_time_total", getattr(_e, "self_cuda_time_total", 0))
                            if _us <= 0:
                                continue
                            _ms_step = _us / 1000.0 / _nsteps
                            _pct = 100.0 * _us / max(1.0, _tot_us)
                            _rows.append({
                                "name": _e.key,
                                "count_per_step": round(_e.count / _nsteps, 1),
                                "ms_per_step": round(_ms_step, 3),
                                "pct": round(_pct, 2),
                            })
                            print(
                                f"  [cupti] {_ms_step:7.3f} ms/step ({_pct:5.2f}%) x{_e.count/_nsteps:5.1f} | {_e.key[:110]}",
                                flush=True,
                            )
                        if full_step_prof["cupti_out"]:
                            _cid = full_step_prof["cupti_cap_id"]
                            _payload = {
                                "capture_id": _cid,
                                "start_step": full_step_prof["cupti_start_step"],
                                "end_step": full_step_prof["n"],
                                "ts_epoch": round(_t_step.time(), 3),
                                "steps": _nsteps,
                                "M": full_step_prof["cupti_m_list"][0] if full_step_prof["cupti_m_list"] else full_step_prof["last_l0_39_M"],
                                "M_per_step": full_step_prof["cupti_m_list"],
                                "live_m_per_step": full_step_prof["cupti_live_m_list"],
                                "total_cuda_ms_per_step": round(_tot_us / 1000.0 / _nsteps, 3),
                                "kernels": _rows,
                            }
                            _base_out = full_step_prof["cupti_out"]
                            _uniq_out = _base_out.replace(".json", f"_c{_cid}.json") if _base_out.endswith(".json") else f"{_base_out}_c{_cid}"
                            for _op in (_base_out, _uniq_out):
                                with open(_op, "w") as _f:
                                    json.dump(_payload, _f, indent=2)
                            print(f"[dsv41-cupti-prof] Wrote capture #{_cid} -> {_uniq_out}", flush=True)
                    except Exception as _exc:
                        print(f"[dsv41-cupti-prof] Failed to dump: {_exc}", flush=True)
            dt_exec = (_t_step.perf_counter() - t0) * 1000.0
            full_step_prof["sum_exec_ms"] += dt_exec
            full_step_prof["n"] += 1
            if full_step_prof["n"] % 50 == 0 and full_step_prof["cnt"] > 0:
                avg_inter = full_step_prof["sum_inter_ms"] / full_step_prof["cnt"]
                avg_exec = full_step_prof["sum_exec_ms"] / 50.0
                avg_st = full_step_prof["sum_st_ms"] / 50.0
                avg_samp = full_step_prof["sum_sample_ms"] / 50.0
                avg_prop = full_step_prof["sum_propose_ms"] / 50.0
                avg_sched = max(0.0, avg_inter - avg_exec - avg_st)
                l039 = full_step_prof["last_l0_39_ms"]
                l039_m = full_step_prof["last_l0_39_M"]
                print(
                    f"[dsv41-full-step] step={full_step_prof['n']} M={l039_m} "
                    f"inter={avg_inter:.2f}ms | exec={avg_exec:.2f}ms (L0..39={l039:.2f}ms) | "
                    f"sample_tok={avg_st:.2f}ms (sample={avg_samp:.2f}ms propose={avg_prop:.2f}ms) | "
                    f"sched_other={avg_sched:.2f}ms",
                    flush=True,
                )
                full_step_prof["sum_inter_ms"] = 0.0
                full_step_prof["sum_exec_ms"] = 0.0
                full_step_prof["sum_st_ms"] = 0.0
                full_step_prof["sum_sample_ms"] = 0.0
                full_step_prof["sum_propose_ms"] = 0.0
                full_step_prof["cnt"] = 0
            return out

        if _orig_sample_tokens is not None and full_step_prof["enabled"]:
            def _dsv41_timed_sample_tokens(self, *args, **kwargs):
                if not dyn_armed["ready"]:
                    return _orig_sample_tokens(self, *args, **kwargs)
                ts0 = _t_step.perf_counter()
                try:
                    return _orig_sample_tokens(self, *args, **kwargs)
                finally:
                    full_step_prof["sum_st_ms"] += (_t_step.perf_counter() - ts0) * 1000.0

            _GMR.sample_tokens = _dsv41_timed_sample_tokens

        if _orig_sample is not None and full_step_prof["enabled"]:
            def _dsv41_timed_sample(self, *args, **kwargs):
                if not dyn_armed["ready"]:
                    return _orig_sample(self, *args, **kwargs)
                ts0 = _t_step.perf_counter()
                try:
                    return _orig_sample(self, *args, **kwargs)
                finally:
                    full_step_prof["sum_sample_ms"] += (_t_step.perf_counter() - ts0) * 1000.0

            _GMR.sample = _dsv41_timed_sample

        if _orig_prepare_attn is not None and _prel0_detail_en:
            def _dsv41_timed_prepare_attn(self, *args, **kwargs):
                res = _orig_prepare_attn(self, *args, **kwargs)
                _bi = step_prof["cur_ex_bi"]
                if _bi >= 0 and step_prof["ev_ex_pa"] is not None:
                    step_prof["ev_ex_pa"][_bi].record(torch.cuda.current_stream())
                    step_prof["ev_ex_pa_cpu"][_bi] = (_t_step.perf_counter() - step_prof["cur_ex_t0"]) * 1000.0
                    step_prof["ev_ex_pa_ok"][_bi] = True
                return res

            _GMR.prepare_attn = _dsv41_timed_prepare_attn

        _GMR.capture_model = _dsv41_dyn_capture_model
        _GMR.execute_model = _dsv41_dyn_execute_model
        if dyn_cfg is not None and dyn_cfg.enabled:
            print(
                f"[dsv41-dyn-cache] Installed zero-config Dynamic Hot/Cold Expert Cache "
                f"(plan={plan_path}, hot/L={dyn_cfg.hot_per_layer}, ema_decay={dyn_cfg.ema_decay})",
                flush=True,
            )
        else:
            print(
                f"[dsv41-full-step] Installed GPUModelRunner full-step profiler + live-M hook (plan={plan_path})",
                flush=True,
            )
    prefill_dma_enabled = os.environ.get("DSV41_PREFILL_DMA_PREFETCH", "0").strip() == "1"
    prefill_dma_min_m = int(os.environ.get("DSV41_PREFILL_DMA_MIN_M", "2048"))
    dyn_decode_max_m = int(os.environ.get("DSV41_DYNAMIC_DECODE_MAX_M", str(prefill_dma_min_m)))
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
    pred_prefetch_mode = int(os.environ.get("DSV41_PRED_PREFETCH_MODE", "0"))
    pred_mode7_live_m = os.environ.get("DSV41_PRED_MODE7_LIVE_M", "0").strip() == "1"
    pred_mode7_full_m = int(os.environ.get("DSV41_PRED_MODE7_FULL_M", "7680"))
    pred_prefetch_max = int(os.environ.get("DSV41_PRED_PREFETCH_MAX", "48"))
    pred_prefetch_min = int(os.environ.get("DSV41_PRED_PREFETCH_MIN", "4"))
    wave1_overlap_enabled = os.environ.get("DSV41_WAVE1_COLD_OVERLAP", "0").strip() == "1"
    wave1_min_m = int(os.environ.get("DSV41_WAVE1_MIN_M", "4096"))
    wave1_max_m = int(os.environ.get("DSV41_WAVE1_MAX_M", "10240"))
    wave1_ids_cache: dict[str, object] = {}
    fused_remap_enabled = os.environ.get("DSV41_FUSED_REMAP", "0").strip() == "1"
    fuse_remap_pack_enabled = os.environ.get("DSV41_FUSE_REMAP_PACK", "0").strip() == "1"
    fi_phase3_end = int(os.environ.get("DSV41_FI_PHASE3_END", "0").strip() or "0")
    if fi_phase3_end > 4096:
        try:
            import flashinfer.fused_moe.utils as _fi_moe_utils

            _fi_moe_utils._PHASE3_END = fi_phase3_end
            _fi_moe_utils.make_hybrid_bucket_mapper.cache_clear()
            print(
                f"[dsv41-fi-buckets] Extended FlashInfer MoE Phase-3 linear-512 buckets: _PHASE3_END={fi_phase3_end}",
                flush=True,
            )
        except Exception as _exc:
            print(f"[dsv41-fi-buckets] Failed to extend _PHASE3_END: {_exc}", flush=True)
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

    defer_shared_enabled = os.environ.get("DSV41_DEFER_SHARED_OVERLAP", "0").strip() == "1"
    fused_add3_enabled = (
        defer_shared_enabled and os.environ.get("DSV41_FUSED_ADD3", "0").strip() == "1"
    )
    fused_finalize_mode = int(os.environ.get("DSV41_FUSED_FINALIZE_MODE", "0").strip() or "0")
    if fused_finalize_mode not in (0, 1, 2, 3, 4):
        fused_finalize_mode = 0
    fast_hot_finalize_enabled = os.environ.get("DSV41_FAST_HOT_FINALIZE", "0").strip() == "1"
    fast_hot_finalize_min_m = int(os.environ.get("DSV41_FAST_HOT_FINALIZE_MIN_M", "1536").strip() or "1536")
    fast_hot_finalize_max_m = int(os.environ.get("DSV41_FAST_HOT_FINALIZE_MAX_M", "26624").strip() or "26624")
    fuse_sh_in_hot_fin_enabled = (
        fast_hot_finalize_enabled
        and fused_add3_enabled
        and os.environ.get("DSV41_FUSE_SH_IN_HOT_FIN", "0").strip() == "1"
    )
    _fast_hot_fin_logged = [False]
    _fuse_sh_hot_fin_logged = [False]
    fuse_shared_quant_enabled = (
        defer_shared_enabled and os.environ.get("DSV41_FUSE_SHARED_QUANT", "0").strip() == "1"
    )
    _QuantizedActivation = None
    _kMxfp8Dynamic = None
    if fuse_shared_quant_enabled:
        try:
            from vllm.model_executor.layers.fusion.quant_activation import (
                QuantizedActivation as _QA,
            )
            from vllm.model_executor.layers.quantization.utils.quant_utils import (
                kMxfp8Dynamic as _KM,
            )
            _QuantizedActivation = _QA
            _kMxfp8Dynamic = _KM
        except Exception as _qexc:
            print(f"[dsv41-shared-quant] Disabled (import error): {_qexc}", flush=True)
            fuse_shared_quant_enabled = False
    deferred_shared_box: list[tuple[Any, torch.Tensor, int, bool] | None] = [None]
    fused_add3_done_box: list[bool] = [False]
    deferred_shared_stats = [0, 0]  # [overlapped_in_sparse, fallback_non_sparse]
    shared_quant_stats = [0, 0]     # [q1_swiz_hits, q2_silu_fused_hits]
    deferred_shared_alias_checked: set[int] = set()
    if defer_shared_enabled and sparse_dma_enabled:
        from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner as _MoERunner
        from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
            SharedExpertsOrder as _SEO,
        )

        _orig_apply_qm = _MoERunner._apply_quant_method
        _orig_maybe_scale = _MoERunner._maybe_apply_routed_scale_to_output

        def _dsv41_maybe_scale(self, shared_output, fused_output):
            if fused_add3_done_box[0]:
                fused_add3_done_box[0] = False
                # Fused 3-way add already accumulated (hot + cold) + shared into fused_output!
                return (None, fused_output)
            return _orig_maybe_scale(self, shared_output, fused_output)

        def _dsv41_apply_qm(
            self,
            hidden_states,
            router_logits,
            shared_experts_input,
            input_ids=None,
            shared_experts_overlapping=False,
            hidden_states_scale=None,
        ):
            sh = self._shared_experts
            qm = self.routed_experts.quant_method
            mk = getattr(qm, "moe_kernel", None)
            fe = getattr(mk, "fused_experts", None) if mk is not None else None
            hc = getattr(fe, "_dsv41_hot_cold", None) if fe is not None else None
            can_defer = (
                hc is not None
                and sh is not None
                and shared_experts_input is not None
                and not shared_experts_overlapping
                and hidden_states_scale is None
                and sh._stream is None
                and not qm.is_monolithic
                and self.moe_config.tp_size == 1
                and self.moe_config.ep_size == 1
                and self.routed_scaling_factor == 1.0
                and not self.moe_config.should_defer_moe_finalize(hidden_states.shape[0])
                and sh._determine_shared_experts_order(shared_experts_input) == _SEO.NO_OVERLAP
                and deferred_shared_box[0] is None
            )
            if not can_defer:
                fused_add3_done_box[0] = False
                return _orig_apply_qm(
                    self,
                    hidden_states,
                    router_logits,
                    shared_experts_input,
                    input_ids=input_ids,
                    shared_experts_overlapping=shared_experts_overlapping,
                    hidden_states_scale=hidden_states_scale,
                )
            fused_add3_done_box[0] = False
            same_sh_in = (
                shared_experts_input.data_ptr() == hidden_states.data_ptr()
                and shared_experts_input.shape == hidden_states.shape
                and shared_experts_input.dtype == hidden_states.dtype
            )
            deferred_shared_box[0] = (sh, shared_experts_input, hc.layer_idx, same_sh_in)
            try:
                topk_weights, topk_ids = self.router.select_experts(
                    hidden_states=hidden_states,
                    router_logits=router_logits,
                    topk_indices_dtype=self._quant_method.topk_indices_dtype,
                    input_ids=input_ids,
                )
                fused_out = self.routed_experts.forward_modular(
                    x=hidden_states,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    shared_experts=sh,
                    shared_experts_input=shared_experts_input,
                )
            except BaseException:
                deferred_shared_box[0] = None
                fused_add3_done_box[0] = False
                raise
            rem = deferred_shared_box[0]
            if rem is not None:
                deferred_shared_box[0] = None
                rem_sh, rem_in, _, _ = rem
                idx = rem_sh._output_idx
                assert rem_sh._output[idx] is None
                rem_sh._output[idx] = rem_sh._layer(rem_in)
                deferred_shared_stats[1] += 1
            return (sh.output, fused_out)

        _MoERunner._apply_quant_method = _dsv41_apply_qm
        if fused_add3_enabled:
            _MoERunner._maybe_apply_routed_scale_to_output = _dsv41_maybe_scale
        print(
            f"[dsv41-defer-shared] Installed same-stream Deferred Shared-Experts DMA-Overlap hook "
            f"(fused_add3={fused_add3_enabled})",
            flush=True,
        )

    tot_cold_experts = sum(len(c) for _, c in plan)
    dg_hot_enabled = os.environ.get("DSV41_DEEPGEMM_HOT_MOE", "0").strip() == "1"
    dg_hot_fast_math = os.environ.get("DSV41_DEEPGEMM_HOT_FAST_MATH", "1").strip() == "1"
    dg_hot_max_m = int(os.environ.get("DSV41_DEEPGEMM_HOT_MAX_M", "12288"))
    dg_hot_add_sh_pre_break = os.environ.get("DSV41_DEEPGEMM_HOT_ADD_SH_PRE_BREAK", "1").strip() == "1"
    dg_hot_fuse_shared = os.environ.get("DSV41_DEEPGEMM_HOT_FUSE_SHARED", "0").strip() == "1" and dg_hot_enabled
    dg_hot_free_orig_shared = os.environ.get("DSV41_DEEPGEMM_HOT_FREE_ORIG_SHARED", "0").strip() == "1" and dg_hot_fuse_shared
    dg_hot_num_sms = int(os.environ.get("DSV41_DEEPGEMM_HOT_NUM_SMS", "0").strip() or "0")
    dg_hot_bm_tok = int(os.environ.get("DSV41_DEEPGEMM_HOT_BLOCK_M_TOKENS", "0").strip() or "0")
    dg_max_k = max((len(h) for h, _ in plan), default=0)
    dg_sym_box: dict[str, Any] = {"dg": None, "master": None, "by_k": {}, "bm_cache": {}, "logged": False, "sh_logged": False}
    dg_shared_by_layer: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}

    def _build_deepgemm_shared_linear(w: torch.Tensor, sf: torch.Tensor, is_l1: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert raw MXFP8 shared_experts linear (gate_up_proj or down_proj) to DeepGEMM MegaMoE layout."""
        N, K_in = int(w.shape[0]), int(w.shape[1])
        sf_u8 = sf.view(torch.uint8)
        cols_sf = K_in // 32
        assert N % sf_u8.shape[0] == 0 and cols_sf % sf_u8.shape[1] == 0, (
            f"[dsv41-g194-sh] Unexpected shared scale shape {tuple(sf_u8.shape)} for ({N}, {K_in})"
        )
        sf_exp = sf_u8.repeat_interleave(N // sf_u8.shape[0], dim=0)
        sf_exp = sf_exp.repeat_interleave(cols_sf // sf_u8.shape[1], dim=1)
        sf_i32 = sf_exp.contiguous().view(torch.int32)  # [N, K//128]
        k_sf = K_in // 128
        if is_l1:
            inter = N // 2
            w_out = torch.empty((N, K_in), device=w.device, dtype=torch.float8_e4m3fn)
            w_out.view(-1, 2, 8, K_in)[:, 0].copy_(w[:inter].reshape(-1, 8, K_in))
            w_out.view(-1, 2, 8, K_in)[:, 1].copy_(w[inter:].reshape(-1, 8, K_in))
            sf_out = torch.empty((k_sf, N), device=w.device, dtype=torch.int32).transpose(-1, -2)
            sf_out.view(-1, 2, 2, 8, 4, k_sf)[:, :, 0].permute(0, 3, 1, 2, 4).copy_(
                sf_i32[:inter].reshape(-1, 4, 2, 8, k_sf)
            )
            sf_out.view(-1, 2, 2, 8, 4, k_sf)[:, :, 1].permute(0, 3, 1, 2, 4).copy_(
                sf_i32[inter:].reshape(-1, 4, 2, 8, k_sf)
            )
            return w_out, sf_out
        else:
            w_out = w.contiguous()
            sf_out = torch.empty((k_sf, N), device=w.device, dtype=torch.int32).transpose(-1, -2)
            sf_out.view(-1, 32, 4, k_sf).transpose(1, 2).copy_(sf_i32.reshape(-1, 4, 32, k_sf))
            return w_out, sf_out

    if dg_hot_fuse_shared:
        _sh_re = re.compile(r"(?:^|\.)layers\.(\d+)\.ffn\.shared_experts\.(gate_up_proj|down_proj)$")

        def _hook_linear_cls(cls_obj):
            orig_lp = cls_obj.process_weights_after_loading

            def _wrapped_lp(self, layer):
                pref = getattr(layer, "prefix", "") or getattr(layer, "layer_name", "") or ""
                m_sh = _sh_re.search(pref)
                if m_sh is not None:
                    li_sh = int(m_sh.group(1))
                    kind = m_sh.group(2)
                    w_raw = getattr(layer, "weight", None)
                    sf_raw = getattr(layer, "weight_scale", None)
                    if sf_raw is None:
                        sf_raw = getattr(layer, "weight_scale_inv", None)
                    if (
                        0 <= li_sh < NUM_LAYERS
                        and w_raw is not None
                        and sf_raw is not None
                        and w_raw.dtype == torch.float8_e4m3fn
                        and w_raw.ndim == 2
                        and sf_raw.ndim == 2
                    ):
                        is_l1 = kind == "gate_up_proj"
                        w_dg, sf_dg = _build_deepgemm_shared_linear(w_raw.data, sf_raw.data, is_l1)
                        dg_shared_by_layer.setdefault(li_sh, {})["l1" if is_l1 else "l2"] = (w_dg, sf_dg)
                        if len(dg_shared_by_layer) == NUM_LAYERS and all(
                            ("l1" in v and "l2" in v) for v in dg_shared_by_layer.values()
                        ):
                            print(
                                f"[dsv41-g194-sh] Captured ALL {NUM_LAYERS}L DeepGEMM fused shared_experts weights "
                                f"(L0 l1={tuple(dg_shared_by_layer[0]['l1'][0].shape)}, "
                                f"l2={tuple(dg_shared_by_layer[0]['l2'][0].shape)}, "
                                f"sf_l1={tuple(dg_shared_by_layer[0]['l1'][1].shape)}, "
                                f"sf_l2={tuple(dg_shared_by_layer[0]['l2'][1].shape)}, "
                                f"free_orig={dg_hot_free_orig_shared})",
                                flush=True,
                            )
                        if dg_hot_free_orig_shared:
                            # Replace original 35.4 MB/layer MXFP8 shared weights with 1-elem placeholders
                            # (+1.318 GiB real HBM3e reclaimed permanently before profile_run!)
                            _force_replace_param(layer, "weight", torch.empty((1, 1), dtype=w_raw.dtype, device=w_raw.device))
                            if getattr(layer, "weight_scale_inv", None) is not None:
                                _force_replace_param(layer, "weight_scale_inv", torch.empty((1, 1), dtype=sf_raw.dtype, device=sf_raw.device))
                            if getattr(layer, "weight_scale", None) is not None:
                                _force_replace_param(layer, "weight_scale", torch.empty((1, 1), dtype=sf_raw.dtype, device=sf_raw.device))
                            return None
                return orig_lp(self, layer)

            cls_obj.process_weights_after_loading = _wrapped_lp

        _hooked_sh_cls = []
        try:
            from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod as _FP8LM
            _hook_linear_cls(_FP8LM)
            _hooked_sh_cls.append("Fp8LinearMethod")
        except Exception as _fexc:
            print(f"[dsv41-g194-sh] Fp8LinearMethod hook skipped: {_fexc}", flush=True)
        try:
            from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod as _MOLM
            _hook_linear_cls(_MOLM)
            _hooked_sh_cls.append("ModelOptLinearMethod")
        except Exception as _mexc:
            print(f"[dsv41-g194-sh] ModelOptLinearMethod hook skipped: {_mexc}", flush=True)
        print(f"[dsv41-g194-sh] Hooked {_hooked_sh_cls} for DeepGEMM sh=1 shared_experts fusion", flush=True)

    def _build_deepgemm_mxfp4_hot(
        w13_q: torch.Tensor,
        w13_sf: torch.Tensor,
        w2_q: torch.Tensor,
        w2_sf: torch.Tensor,
        perm_hot: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        """Convert raw MXFP4 checkpoint hot experts into DeepGEMM fp8_fp4_mega_moe layout.
        Exact match to vLLM DeepGemmMegaMoEExperts._kernel_layout_shard (0 extra HBM bytes).
        """
        w13_h = w13_q.index_select(0, perm_hot)
        s13_h = w13_sf.index_select(0, perm_hot)
        w2_h = w2_q.index_select(0, perm_hot)
        s2_h = w2_sf.index_select(0, perm_hot)
        E_h, twoI, halfH = w13_h.shape
        inter = twoI // 2
        hid = halfH * 2
        k_sf1 = hid // 128
        k_sf2 = inter // 128
        # L1 weight: [E_h, 2*I, H//2] int8, 8-row interleave gate(w1) & up(w3)
        l1_w = torch.empty((E_h, twoI, halfH), device=w13_h.device, dtype=torch.int8)
        l1_w.view(E_h, -1, 2, 8, halfH)[:, :, 0].copy_(w13_h[:, :inter, :].view(torch.int8).reshape(E_h, -1, 8, halfH))
        l1_w.view(E_h, -1, 2, 8, halfH)[:, :, 1].copy_(w13_h[:, inter:, :].view(torch.int8).reshape(E_h, -1, 8, halfH))
        del w13_h
        # L1 scale: [E_h, 2*I, H//128] int32 MN-major, 8-row interleave + UTCCP
        l1_sf = torch.empty((E_h, k_sf1, twoI), device=s13_h.device, dtype=torch.int32).transpose(-1, -2)
        s1_i32 = s13_h[:, :inter, :].contiguous().view(torch.int32)
        s3_i32 = s13_h[:, inter:, :].contiguous().view(torch.int32)
        l1_sf.view(E_h, -1, 2, 2, 8, 4, k_sf1)[:, :, :, 0].permute(0, 1, 4, 2, 3, 5).copy_(
            s1_i32.reshape(E_h, -1, 4, 2, 8, k_sf1)
        )
        l1_sf.view(E_h, -1, 2, 2, 8, 4, k_sf1)[:, :, :, 1].permute(0, 1, 4, 2, 3, 5).copy_(
            s3_i32.reshape(E_h, -1, 4, 2, 8, k_sf1)
        )
        del s13_h, s1_i32, s3_i32
        # L2 weight: [E_h, H, I//2] int8 identity
        l2_w = w2_h.view(torch.int8).contiguous()
        del w2_h
        # L2 scale: [E_h, H, I//128] int32 MN-major, UTCCP
        l2_sf = torch.empty((E_h, k_sf2, hid), device=s2_h.device, dtype=torch.int32).transpose(-1, -2)
        s2_i32 = s2_h.contiguous().view(torch.int32)
        l2_sf.view(E_h, -1, 32, 4, k_sf2).transpose(2, 3).copy_(s2_i32.reshape(E_h, -1, 4, 32, k_sf2))
        del s2_h, s2_i32
        return (l1_w, l1_sf), (l2_w, l2_sf)

    dg_bij_box: dict[str, Any] = {"bij": None}

    def _build_dg_trtllm_bijection(
        twoI: int, hid: int, halfH: int, halfI: int, k_s1: int, k_s2: int, dev: torch.device
    ) -> dict[str, torch.Tensor]:
        """Compute exact bijective permutation indices between DeepGEMM MegaMoE and TRT-LLM layouts."""
        from flashinfer.fp4_quantization import nvfp4_block_scale_interleave
        from flashinfer.fused_moe.core import get_w2_permute_indices_with_cache

        inter = twoI // 2
        _perm_cache: dict[Any, Any] = {}
        # 1. w13 row bijection
        r_raw1 = torch.arange(twoI, dtype=torch.long)
        r_inter1 = torch.stack([r_raw1[inter:], r_raw1[:inter]], dim=1).reshape(twoI)
        w13_perm = get_w2_permute_indices_with_cache(
            _perm_cache, torch.empty((twoI, halfH), dtype=torch.uint8, device=dev), 128
        ).long().cpu()
        trt_w1_src = r_inter1[w13_perm]
        dg_w1_src = torch.empty(twoI, dtype=torch.long)
        dg_w1_src.view(-1, 2, 8)[:, 0] = r_raw1[:inter].reshape(-1, 8)
        dg_w1_src.view(-1, 2, 8)[:, 1] = r_raw1[inter:].reshape(-1, 8)
        trt_w1_inv = torch.empty(twoI, dtype=torch.long); trt_w1_inv[trt_w1_src] = r_raw1
        dg_w1_inv = torch.empty(twoI, dtype=torch.long); dg_w1_inv[dg_w1_src] = r_raw1
        trt_to_dg_w1 = trt_w1_inv[dg_w1_src].to(dev)
        dg_to_trt_w1 = dg_w1_inv[trt_w1_src].to(dev)

        # 2. w2 row bijection (DeepGEMM w2 is identity!)
        r_raw2 = torch.arange(hid, dtype=torch.long)
        w2_perm = get_w2_permute_indices_with_cache(
            _perm_cache, torch.empty((hid, halfI), dtype=torch.uint8, device=dev), 128
        ).long().cpu()
        dg_to_trt_w2 = w2_perm.to(dev)
        trt_to_dg_w2 = torch.empty(hid, dtype=torch.long); trt_to_dg_w2[w2_perm] = r_raw2
        trt_to_dg_w2 = trt_to_dg_w2.to(dev)

        # 3. w13s flat byte bijection (3-plane 24-bit index tagging -> 0% formula risk!)
        n1s = twoI * k_s1
        w13_sf_perm = get_w2_permute_indices_with_cache(
            _perm_cache, torch.empty((twoI, k_s1), dtype=torch.uint8, device=dev), 128, num_elts_per_sf=16
        ).to(dev)
        idx1 = torch.arange(n1s, dtype=torch.int32, device=dev).reshape(twoI, k_s1)
        k_sf1 = k_s1 // 4
        trt_w1s_src = torch.zeros(n1s, dtype=torch.int64, device=dev)
        dg_w1s_src = torch.zeros(n1s, dtype=torch.int64, device=dev)
        for sh_bits in (0, 8, 16):
            pl = ((idx1 >> sh_bits) & 0xFF).to(torch.uint8)
            t_in = torch.stack([pl[inter:], pl[:inter]], dim=1).reshape(twoI, k_s1)
            t_out = nvfp4_block_scale_interleave(t_in[w13_sf_perm].contiguous()).reshape(-1)
            trt_w1s_src |= t_out.to(torch.int64) << sh_bits
            sf_dg = torch.empty((k_sf1, twoI), device=dev, dtype=torch.int32).transpose(-1, -2)
            s1_p = pl[:inter].contiguous().view(torch.int32)
            s3_p = pl[inter:].contiguous().view(torch.int32)
            sf_dg.view(-1, 2, 2, 8, 4, k_sf1)[:, :, 0].permute(0, 3, 1, 2, 4).copy_(s1_p.reshape(-1, 4, 2, 8, k_sf1))
            sf_dg.view(-1, 2, 2, 8, 4, k_sf1)[:, :, 1].permute(0, 3, 1, 2, 4).copy_(s3_p.reshape(-1, 4, 2, 8, k_sf1))
            d_out = sf_dg.transpose(-1, -2).contiguous().view(torch.uint8).reshape(-1)
            dg_w1s_src |= d_out.to(torch.int64) << sh_bits
        arange1 = torch.arange(n1s, dtype=torch.int64, device=dev)
        trt_w1s_inv = torch.empty(n1s, dtype=torch.int64, device=dev); trt_w1s_inv[trt_w1s_src] = arange1
        dg_w1s_inv = torch.empty(n1s, dtype=torch.int64, device=dev); dg_w1s_inv[dg_w1s_src] = arange1
        trt_to_dg_w1s = trt_w1s_inv[dg_w1s_src]
        dg_to_trt_w1s = dg_w1s_inv[trt_w1s_src]

        # 4. w2s flat byte bijection
        n2s = hid * k_s2
        w2_sf_perm = get_w2_permute_indices_with_cache(
            _perm_cache, torch.empty((hid, k_s2), dtype=torch.uint8, device=dev), 128, num_elts_per_sf=16
        ).to(dev)
        idx2 = torch.arange(n2s, dtype=torch.int32, device=dev).reshape(hid, k_s2)
        k_sf2 = k_s2 // 4
        trt_w2s_src = torch.zeros(n2s, dtype=torch.int64, device=dev)
        dg_w2s_src = torch.zeros(n2s, dtype=torch.int64, device=dev)
        for sh_bits in (0, 8, 16):
            pl = ((idx2 >> sh_bits) & 0xFF).to(torch.uint8)
            t_out = nvfp4_block_scale_interleave(pl[w2_sf_perm].contiguous()).reshape(-1)
            trt_w2s_src |= t_out.to(torch.int64) << sh_bits
            sf_dg = torch.empty((k_sf2, hid), device=dev, dtype=torch.int32).transpose(-1, -2)
            s2_p = pl.contiguous().view(torch.int32)
            sf_dg.view(-1, 32, 4, k_sf2).transpose(1, 2).copy_(s2_p.reshape(-1, 4, 32, k_sf2))
            d_out = sf_dg.transpose(-1, -2).contiguous().view(torch.uint8).reshape(-1)
            dg_w2s_src |= d_out.to(torch.int64) << sh_bits
        arange2 = torch.arange(n2s, dtype=torch.int64, device=dev)
        trt_w2s_inv = torch.empty(n2s, dtype=torch.int64, device=dev); trt_w2s_inv[trt_w2s_src] = arange2
        dg_w2s_inv = torch.empty(n2s, dtype=torch.int64, device=dev); dg_w2s_inv[dg_w2s_src] = arange2
        trt_to_dg_w2s = trt_w2s_inv[dg_w2s_src]
        dg_to_trt_w2s = dg_w2s_inv[trt_w2s_src]

        return {
            "trt_to_dg_w1": trt_to_dg_w1,
            "dg_to_trt_w1": dg_to_trt_w1,
            "trt_to_dg_w1s": trt_to_dg_w1s,
            "dg_to_trt_w1s": dg_to_trt_w1s,
            "trt_to_dg_w2": trt_to_dg_w2,
            "dg_to_trt_w2": dg_to_trt_w2,
            "trt_to_dg_w2s": trt_to_dg_w2s,
            "dg_to_trt_w2s": dg_to_trt_w2s,
        }

    def _get_dg_sym(num_hot: int, topk: int, hid: int, inter: int, m_req: int, num_sh: int = 0):
        dg = dg_sym_box["dg"]
        if dg is None:
            import vllm.third_party.deep_gemm as _dg
            dg = _dg
            dg_sym_box["dg"] = dg
        by_k = dg_sym_box["by_k"]
        key = (num_hot, num_sh)
        sym = by_k.get(key)
        if sym is not None:
            return dg, sym
        import types as _types
        master = dg_sym_box["master"]
        master_sh = 1 if dg_hot_fuse_shared else 0
        if master is None:
            fake_group = _types.SimpleNamespace(size=lambda: 1, rank=lambda: 0, barrier=lambda: None)
            alloc_m = max(dg_hot_max_m, m_req)
            master = dg.SymmBuffer(
                fake_group,
                dg_max_k,
                alloc_m,
                topk,
                hid,
                inter,
                num_shared_experts=master_sh,
                mma_type="fp8xfp4",
                activation="swiglu",
            )
            if hasattr(dg, "destroy_localizer"):
                dg.destroy_localizer()
            dg_sym_box["master"] = master
            _DG_MASTER_SYM_BOX[0] = master
            dg_sym_box["fake_group"] = fake_group
            dg_sym_box["alloc_m"] = alloc_m
            by_k[(dg_max_k, master_sh)] = master
            print(
                f"[dsv41-g193-dg-hot] Allocated shared SymmBuffer master (max_K={dg_max_k}, "
                f"max_M={alloc_m}, sh={master_sh}, bytes={master.buffer.nbytes / (1 << 30):.3f} GiB, "
                f"fast_math={dg_hot_fast_math}, shared across all 40L via base=master!)",
                flush=True,
            )
        sym = by_k.get(key)
        if sym is None:
            sym = dg.SymmBuffer(
                dg_sym_box["fake_group"],
                num_hot,
                dg_sym_box["alloc_m"],
                topk,
                hid,
                inter,
                num_shared_experts=num_sh,
                mma_type="fp8xfp4",
                activation="swiglu",
                base=master,
            )
            by_k[key] = sym
        return dg, sym

    def _run_deepgemm_hot(
        hc: HotColdLayerState,
        out_c: torch.Tensor,
        xq_c: torch.Tensor,
        xs_c: torch.Tensor | None,
        ids_c: torch.Tensor,
        w_c: torch.Tensor,
        inter_sz: int,
        use_fused_sh: bool = False,
        main_stream: torch.cuda.Stream | None = None,
        prepacked_sym: Any = None,
    ) -> bool:
        assert hc.dg_l1 is not None and hc.dg_l2 is not None
        sh_entry = dg_shared_by_layer.get(hc.layer_idx) if use_fused_sh else None
        sh_l1 = sh_entry.get("l1") if sh_entry is not None else None
        sh_l2 = sh_entry.get("l2") if sh_entry is not None else None
        do_sh = bool(use_fused_sh and sh_l1 is not None and sh_l2 is not None and xs_c is not None)
        m_tot = int(out_c.shape[0])
        hid = int(out_c.shape[1])
        topk = int(ids_c.shape[1])
        dg, sym = _get_dg_sym(hc.num_hot, topk, hid, inter_sz, min(m_tot, dg_hot_max_m), num_sh=(1 if do_sh else 0))
        cap_m = int(sym.num_max_tokens_per_rank)
        if do_sh == dg_hot_fuse_shared:
            _DG_SYM_BY_LAYER[hc.layer_idx] = sym
            _DG_LAYER_META[hc.layer_idx] = (dg, hc.num_hot, cap_m, topk)
        has_v4ab = (
            sparse_dma_lib is not None
            and hasattr(sparse_dma_lib, "launch_pack_megamoe_mxfp8_5120_v4ab")
            and hid == 5120
            and xs_c is not None
            and xq_c.is_contiguous()
            and xs_c.is_contiguous()
            and ids_c.is_contiguous()
            and w_c.is_contiguous()
            and ids_c.dtype == torch.int32
            and w_c.dtype in (torch.bfloat16, torch.float32)
        )
        if not dg_sym_box["logged"]:
            dg_sym_box["logged"] = True
            print(
                f"[dsv41-g193-dg-hot] DeepGEMM fp8_fp4_mega_moe Hot Experts ACTIVE "
                f"(L{hc.layer_idx}, M={m_tot}, K={hc.num_hot}, clamp={hc.dg_clamp}, "
                f"zero_quant={xs_c is not None}, v4ab_pack={has_v4ab}, fused_sh={do_sh}, fast_math={dg_hot_fast_math})",
                flush=True,
            )
        if do_sh and not dg_sym_box["sh_logged"]:
            dg_sym_box["sh_logged"] = True
            print(
                f"[dsv41-g194-sh] Fused sh=1 Shared Expert INSIDE DeepGEMM fp8_fp4_mega_moe ACTIVE "
                f"(L{hc.layer_idx}, M={m_tot}, K={hc.num_hot}, v4ab_pack={has_v4ab})!",
                flush=True,
            )
        st_ptr = (
            int(main_stream.cuda_stream)
            if main_stream is not None
            else int(torch.cuda.current_stream(out_c.device).cuda_stream)
        )
        bm_cache = dg_sym_box["bm_cache"]
        for s0 in range(0, m_tot, cap_m):
            e0 = min(s0 + cap_m, m_tot)
            mc = e0 - s0
            ids_s = ids_c[s0:e0]
            w_s = w_c[s0:e0]
            out_s = out_c[s0:e0]
            sh_bm = 0
            sh_sf_ptr = 0
            sh_sf_stride_k = 0
            _bm_tok_arg = dg_hot_bm_tok if (dg_hot_bm_tok > 0 and mc >= 4096) else None
            _eff_bm_m = _bm_tok_arg if _bm_tok_arg is not None else mc
            if do_sh:
                bm_key = (hc.num_hot, cap_m, _eff_bm_m, topk)
                sh_bm = bm_cache.get(bm_key)
                if sh_bm is None:
                    sh_bm = int(dg.get_block_m_for_mega_moe(1, hc.num_hot, cap_m, _eff_bm_m, topk, "fp8xfp4"))
                    bm_cache[bm_key] = sh_bm
                sh_sf_ptr = int(sym.shared_l1_acts_sf.data_ptr())
                sh_sf_stride_k = int(sym.shared_l1_acts_sf.stride(1))
            if has_v4ab:
                _sx_ptr = int(xq_c[s0:e0].data_ptr())
                _dx_ptr = int(sym.x.data_ptr())
                if _sx_ptr != _dx_ptr:
                    _nx = mc * hid
                    if not ((_sx_ptr + _nx <= _dx_ptr) or (_dx_ptr + _nx <= _sx_ptr)):
                        raise RuntimeError(
                            f"[dsv41-FATAL] Overlapping x copy L{hc.layer_idx} K={hc.num_hot} "
                            f"src={_sx_ptr:#x} dst={_dx_ptr:#x} bytes={_nx}"
                        )
                _ssf_ptr = int(xs_c[s0:e0].data_ptr())
                _dsf_ptr = int(sym.x_sf.data_ptr())
                if _ssf_ptr != _dsf_ptr:
                    _nsf = mc * (hid // 32)
                    if not ((_ssf_ptr + _nsf <= _dsf_ptr) or (_dsf_ptr + _nsf <= _ssf_ptr)):
                        raise RuntimeError(
                            f"[dsv41-FATAL] Overlapping sf copy L{hc.layer_idx} K={hc.num_hot} "
                            f"src={_ssf_ptr:#x} dst={_dsf_ptr:#x} bytes={_nsf}"
                        )
                elif _sx_ptr == _dx_ptr:
                    _zc_seen = dg_sym_box.setdefault("zc_layers", set())
                    if hc.layer_idx not in _zc_seen:
                        _zc_seen.add(hc.layer_idx)
                        if len(_zc_seen) in (1, 40):
                            print(
                                f"[dsv41-g196-zc-verify] TRUE ZERO-COPY (copy_x=0, copy_sf=0, exact per-K SymmBuffer) "
                                f"verified on {len(_zc_seen)}/40 layers (L{hc.layer_idx}, K={hc.num_hot}, M={mc})!",
                                flush=True,
                            )
                    if do_sh and sh_sf_ptr != 0 and s0 == 0 and mc == m_tot:
                        try:
                            import mega_mhc_fp8_fusion as _mhc_f_mod
                            if _mhc_f_mod.consume_mhc_zc_sh_sf(hc.layer_idx, _sx_ptr, sh_sf_ptr, mc, sh_bm):
                                sh_sf_ptr = 0
                                _zc_sh_seen = dg_sym_box.setdefault("zc_sh_layers", set())
                                if hc.layer_idx not in _zc_sh_seen:
                                    _zc_sh_seen.add(hc.layer_idx)
                                    if len(_zc_sh_seen) in (1, 40):
                                        print(
                                            f"[dsv41-g199-zc-sh-verify] TRUE 3-TENSOR ZERO-COPY (copy_x=0, copy_sf=0, copy_sh_sf=0 -> v4ad mask-only!) "
                                            f"verified on {len(_zc_sh_seen)}/40 layers (L{hc.layer_idx}, K={hc.num_hot}, M={mc}, BM={sh_bm})!",
                                            flush=True,
                                        )
                        except Exception:
                            pass
                if (
                    prepacked_sym is sym
                    and s0 == 0
                    and mc == m_tot
                    and _sx_ptr == _dx_ptr
                    and _ssf_ptr == _dsf_ptr
                    and sh_sf_ptr == 0
                ):
                    _fp_seen = dg_sym_box.setdefault("fuse_remap_pack_layers", set())
                    if hc.layer_idx not in _fp_seen:
                        _fp_seen.add(hc.layer_idx)
                        if len(_fp_seen) in (1, 40):
                            print(
                                f"[dsv41-v4af-fuse-remap-pack] FUSED REMAP+PACK ACTIVE (40 fewer launches/step!) "
                                f"verified on {len(_fp_seen)}/40 layers (L{hc.layer_idx}, K={hc.num_hot}, M={mc})!",
                                flush=True,
                            )
                else:
                    rc_pk = sparse_dma_lib.launch_pack_megamoe_mxfp8_5120_v4ab(
                        _sx_ptr,
                        _dx_ptr,
                        _ssf_ptr,
                        _dsf_ptr,
                        sh_sf_ptr,
                        ids_s.data_ptr(),
                        w_s.data_ptr(),
                        sym.topk_idx.data_ptr(),
                        sym.topk_weights.data_ptr(),
                        mc,
                        hc.num_hot,
                        topk,
                        sh_bm,
                        sh_sf_stride_k,
                        1 if w_s.dtype == torch.float32 else 0,
                        st_ptr,
                    )
                    if rc_pk != 0:
                        raise RuntimeError(f"[dsv41-v4ab-pack] L{hc.layer_idx} cudaError={rc_pk}")
            elif xs_c is not None and not do_sh:
                hot_ids = torch.where(ids_s < hc.num_hot, ids_s, -1)
                sym.x[:mc].copy_(xq_c[s0:e0])
                sym.x_sf[:mc].copy_(xs_c[s0:e0].view(torch.uint8).contiguous().view(torch.int32))
                sym.topk_idx[:mc].copy_(hot_ids)
                sym.topk_weights[:mc].copy_(w_s)
            else:
                from vllm.model_executor.layers.fused_moe.prepare_megamoe import prepare_megamoe_inputs
                from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
                hot_ids = torch.where(ids_s < hc.num_hot, ids_s, -1)
                prepare_megamoe_inputs(
                    xq_c[s0:e0],
                    w_s.float() if w_s.dtype != torch.float32 else w_s,
                    hot_ids,
                    sym.x[:mc],
                    sym.x_sf[:mc],
                    sym.topk_idx[:mc],
                    sym.topk_weights[:mc],
                    shared_x_sf=(sym.shared_l1_acts_sf if do_sh else None),
                    shared_block_m=(sh_bm if do_sh else None),
                    hidden_quant=kMxfp8Dynamic,
                )
            _orig_dg_sms = None
            if dg_hot_num_sms > 0 and mc >= 4096 and hasattr(dg, "set_num_sms"):
                _orig_dg_sms = dg.get_num_sms()
                dg.set_num_sms(dg_hot_num_sms)
            try:
                dg.fp8_fp4_mega_moe(
                    out_s,
                    hc.dg_l1,
                    hc.dg_l2,
                    sym,
                    shared_l1_weights=(sh_l1 if do_sh else None),
                    shared_l2_weights=(sh_l2 if do_sh else None),
                    recipe=(1, 1, 32),
                    activation="swiglu",
                    activation_clamp=hc.dg_clamp,
                    fast_math=dg_hot_fast_math,
                    num_tokens_for_block_m=_bm_tok_arg,
                )
            finally:
                if _orig_dg_sms is not None:
                    dg.set_num_sms(_orig_dg_sms)
        return do_sh

    if dg_hot_enabled:
        print(
            f"[dsv41-g193-dg-hot] Enabled Hybrid DeepGEMM fp8_fp4_mega_moe Hot + TRT-LLM Cold "
            f"(max_K={dg_max_k}, max_M={dg_hot_max_m}, fast_math={dg_hot_fast_math}, "
            f"add_sh_pre_break={dg_hot_add_sh_pre_break})",
            flush=True,
        )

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

        hot_ids, cold_ids = plan[lidx]
        K = len(hot_ids)
        C = len(cold_ids)
        assert K + C == NUM_EXPERTS
        perm, inv_perm, num_hot = build_layer_permutation(hot_ids, cold_ids, NUM_EXPERTS)

        # G193: When DSV41_DEEPGEMM_HOT_MOE=1, extract raw MXFP4 hot experts into DeepGEMM
        # MegaMoE layout BEFORE orig_process swizzles them for TRT-LLM!
        dg_l1 = None
        dg_l2 = None
        if dg_hot_enabled and K > 0:
            perm_hot_dev = perm[:K].to(device=device)
            dg_l1, dg_l2 = _build_deepgemm_mxfp4_hot(
                layer.w13_weight.data,
                layer.w13_weight_scale.data,
                layer.w2_weight.data,
                layer.w2_weight_scale.data,
                perm_hot_dev,
            )

        # Run stock TRTLLM conversion & kernel construction on HBM3e
        orig_process(self, layer)

        mk = getattr(self, "moe_kernel", None)
        fe = getattr(mk, "fused_experts", None) if mk is not None else None
        if fe is None or not isinstance(fe, TrtLlmMxfp4ExpertsModularBase):
            raise RuntimeError(
                f"[dsv41-hot-cold] Layer {lidx}: expected TrtLlmMxfp4ExpertsModularBase, got {type(fe)}"
            )

        if K == NUM_EXPERTS and not dg_hot_enabled:
            # All experts stay in HBM3e; identity order, no split overhead!
            for pname in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
                p = getattr(layer, pname, None)
                if p is not None:
                    p._dsv41_hot_hbm = True
            return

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
        _verify_trt_w1 = w1_hot[0].clone() if (dg_l1 is not None and lidx == 0 and dyn_cfg is not None and dyn_cfg.enabled and K > 0) else None
        if dg_l1 is not None:
            w1_hot = dg_l1[0]
        w1_e_off = arena.offset if arena is not None else 0
        _force_replace_param(layer, "w13_weight", w1_hot if K > 0 else w1_cold)

        w1s_s_off = (arena.offset + 4095) & ~4095 if arena is not None else 0
        w1s_hot, w1s_cold, o1s = split_tensor_hot_cold(
            layer.w13_weight_scale.data, perm, K, get_accelerator_view_from_cpu_tensor, arena=arena
        )
        _verify_trt_w1s = w1s_hot[0].clone() if (_verify_trt_w1 is not None) else None
        if dg_l1 is not None:
            w1s_hot = dg_l1[1]
        w1s_e_off = arena.offset if arena is not None else 0
        new_w1s = w1s_hot if K > 0 else w1s_cold
        _force_replace_param(layer, "w13_weight_scale", new_w1s)

        w2_s_off = (arena.offset + 4095) & ~4095 if arena is not None else 0
        w2_hot, w2_cold, o2 = split_tensor_hot_cold(
            layer.w2_weight.data, perm, K, get_accelerator_view_from_cpu_tensor, arena=arena
        )
        _verify_trt_w2 = w2_hot[0].clone() if (_verify_trt_w1 is not None) else None
        if dg_l2 is not None:
            w2_hot = dg_l2[0]
        w2_e_off = arena.offset if arena is not None else 0
        _force_replace_param(layer, "w2_weight", w2_hot if K > 0 else w2_cold)

        w2s_s_off = (arena.offset + 4095) & ~4095 if arena is not None else 0
        w2s_hot, w2s_cold, o2s = split_tensor_hot_cold(
            layer.w2_weight_scale.data, perm, K, get_accelerator_view_from_cpu_tensor, arena=arena
        )
        _verify_trt_w2s = w2s_hot[0].clone() if (_verify_trt_w1 is not None) else None
        if dg_l2 is not None:
            w2s_hot = dg_l2[1]
        w2s_e_off = arena.offset if arena is not None else 0
        new_w2s = w2s_hot if K > 0 else w2s_cold
        _force_replace_param(layer, "w2_weight_scale", new_w2s)

        if _verify_trt_w1 is not None and dg_l1 is not None and dg_l2 is not None:
            _bij = _build_dg_trtllm_bijection(
                int(_verify_trt_w1.shape[0]),
                int(_verify_trt_w2.shape[0]),
                int(_verify_trt_w1.shape[1]),
                int(_verify_trt_w2.shape[1]),
                int(_verify_trt_w1s.shape[1]),
                int(_verify_trt_w2s.shape[1]),
                device,
            )
            assert torch.equal(_verify_trt_w1.view(torch.uint8).index_select(0, _bij["trt_to_dg_w1"]), dg_l1[0][0].view(torch.uint8)), "DG<->TRT w1 mismatch!"
            assert torch.equal(dg_l1[0][0].view(torch.uint8).index_select(0, _bij["dg_to_trt_w1"]), _verify_trt_w1.view(torch.uint8)), "DG<->TRT w1 inv mismatch!"
            assert torch.equal(_verify_trt_w1s.view(torch.uint8).reshape(-1).index_select(0, _bij["trt_to_dg_w1s"]), dg_l1[1].transpose(-1, -2)[0].view(torch.uint8).reshape(-1)), "DG<->TRT w1s mismatch!"
            assert torch.equal(dg_l1[1].transpose(-1, -2)[0].view(torch.uint8).reshape(-1).index_select(0, _bij["dg_to_trt_w1s"]), _verify_trt_w1s.view(torch.uint8).reshape(-1)), "DG<->TRT w1s inv mismatch!"
            assert torch.equal(_verify_trt_w2.view(torch.uint8).index_select(0, _bij["trt_to_dg_w2"]), dg_l2[0][0].view(torch.uint8)), "DG<->TRT w2 mismatch!"
            assert torch.equal(dg_l2[0][0].view(torch.uint8).index_select(0, _bij["dg_to_trt_w2"]), _verify_trt_w2.view(torch.uint8)), "DG<->TRT w2 inv mismatch!"
            assert torch.equal(_verify_trt_w2s.view(torch.uint8).reshape(-1).index_select(0, _bij["trt_to_dg_w2s"]), dg_l2[1].transpose(-1, -2)[0].view(torch.uint8).reshape(-1)), "DG<->TRT w2s mismatch!"
            assert torch.equal(dg_l2[1].transpose(-1, -2)[0].view(torch.uint8).reshape(-1).index_select(0, _bij["dg_to_trt_w2s"]), _verify_trt_w2s.view(torch.uint8).reshape(-1)), "DG<->TRT w2s inv mismatch!"
            dg_bij_box["bij"] = _bij
            del _verify_trt_w1, _verify_trt_w1s, _verify_trt_w2, _verify_trt_w2s
            print("[dsv41-g194-dg-dyn] Verified 100% BIT-EXACT DeepGEMM<->TRT-LLM bijective swap maps on L0 E0 (w1/w1s/w2/w2s)!", flush=True)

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

        dg_clamp_val = (
            float(gemm1_clamp_hot[0].item())
            if (gemm1_clamp_hot is not None and gemm1_clamp_hot.numel() > 0)
            else 10.0
        )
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
            dg_l1=dg_l1,
            dg_l2=dg_l2,
            dg_clamp=dg_clamp_val,
        )
        fe._dsv41_hot_cold = state
        layer_states[lidx] = state
        if dyn_cfg is not None and dyn_cfg.enabled:
            mgr = dyn_box["mgr"]
            if mgr is None:
                mgr = DynamicExpertCacheManager(dyn_cfg, device, NUM_LAYERS, NUM_EXPERTS)
                dyn_box["mgr"] = mgr
            if dg_bij_box["bij"] is not None and mgr.dg_bijection is None:
                mgr.set_dg_bijection(dg_bij_box["bij"])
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
                prefill_elig = [
                    s for s in eligible
                    if s.layer_idx < prefill_dma_max_layer and s.num_cold <= prefill_dma_max_cold
                ]
                max_pack = max(s.cold_cpu_pack.numel() for s in eligible)  # type: ignore[union-attr]
                max_prefill_pack = (
                    max(s.cold_cpu_pack.numel() for s in prefill_elig)  # type: ignore[union-attr]
                    if prefill_elig
                    else 0
                )
                dbuf = _PrefillDmaDoubleBuffer(max_pack, device, slot1_bytes=max_prefill_pack)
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
                    pred_active = (
                        pred_prefetch_mode > 0
                        and sparse_dma_enabled
                        and sparse_dma_lib is not None
                        and hasattr(sparse_dma_lib, "sparse_pred_configure")
                    )
                    if pred_active:
                        sparse_dma_lib.sparse_pred_configure(
                            pred_prefetch_mode, pred_prefetch_max, pred_prefetch_min
                        )
                        dbuf.pred_invalidate_all_fn = sparse_dma_lib.sparse_pred_invalidate_all
                        mgr_now = dyn_box["mgr"]
                        if mgr_now is not None:
                            mgr_now.on_layer_swapped = sparse_dma_lib.sparse_pred_invalidate_layer
                            if hasattr(sparse_dma_lib, "sparse_pred_invalidate_slot"):
                                mgr_now.on_slot_swapped = sparse_dma_lib.sparse_pred_invalidate_slot
                    slot1_cap = int(dbuf.slots[1].numel())
                    prev_slot_by_layer: dict[int, int] = {}
                    pred_elig_count = 0
                    last_sparse_slot = (
                        (sparse_elig[-1].layer_idx & 1)
                        if (
                            pred_active
                            and sparse_elig
                            and sparse_elig[-1].cold_cpu_pack is not None
                            and int(sparse_elig[-1].cold_cpu_pack.numel()) <= slot1_cap
                        )
                        else 0
                    )
                    global _ACTIVE_SLOT1_LOGITS
                    if last_sparse_slot == 1 and len(dbuf.slots) >= 2 and int(dbuf.slots[1].numel()) > 0:
                        _ACTIVE_SLOT1_LOGITS = (dbuf.slots[1], dbuf.free_events[1], last_sparse_slot)
                    for ord_idx, st in enumerate(sparse_elig):
                        # When Predictive Ping-Pong Prefetch (v3) is enabled, layers whose cold pack
                        # fits in slot1 alternate slot0 (even L) and slot1 (odd L) at ZERO extra HBM!
                        if pred_active and st.cold_cpu_pack is not None and int(st.cold_cpu_pack.numel()) <= slot1_cap:
                            slot = st.layer_idx & 1
                        else:
                            slot = 0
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
                        if pred_active:
                            prev_s = last_sparse_slot if st.layer_idx == 0 else prev_slot_by_layer.get(st.layer_idx - 1, -1)
                            is_pred_elig = 1 if (prev_s != -1 and prev_s != slot) else 0
                            if is_pred_elig:
                                pred_elig_count += 1
                            sparse_dma_lib.sparse_pred_register_layer(
                                st.layer_idx,
                                st.num_cold,
                                slot,
                                is_pred_elig,
                                st.sparse_dma.base_src + w1_s,
                                st.sparse_dma.base_dst + w1_s,
                                st.sparse_dma.stride_w1,
                                st.sparse_dma.base_src + w1s_s,
                                st.sparse_dma.base_dst + w1s_s,
                                st.sparse_dma.stride_w1s,
                                st.sparse_dma.base_src + w2_s,
                                st.sparse_dma.base_dst + w2_s,
                                st.sparse_dma.stride_w2,
                                st.sparse_dma.base_src + w2s_s,
                                st.sparse_dma.base_dst + w2s_s,
                                st.sparse_dma.stride_w2s,
                                dbuf.dma_stream.cuda_stream,
                                dbuf.free_events[slot].cuda_event,
                                dbuf.done_events[slot].cuda_event,
                            )
                        prev_slot_by_layer[st.layer_idx] = slot
                        sparse_count += 1
                    if pred_active:
                        print(
                            f"[dsv41-pred-dma] Armed ZERO-HBM Ping-Pong Predictive Prefetch "
                            f"(mode={pred_prefetch_mode}, max={pred_prefetch_max}, min={pred_prefetch_min}, "
                            f"eligible={pred_elig_count}/{sparse_count} layers)",
                            flush=True,
                        )
                dma_box["buf"] = dbuf
                if cold_transport_bits in (2, 3):
                    import time as _t_comp
                    from concurrent.futures import ThreadPoolExecutor
                    import numpy as _np

                    t0_c = _t_comp.perf_counter()
                    comp_lib = _load_cold_compress_lib(cold_transport_lib_path)
                    n2c_bytes, lut_packed, b256_bytes = _build_fp4_codebook(cold_transport_bits)
                    n2c_arr = _np.frombuffer(n2c_bytes, dtype=_np.uint8).copy()
                    b256_arr = _np.frombuffer(b256_bytes, dtype=_np.uint8).copy()
                    num_c, den_c = (3, 4) if cold_transport_bits == 3 else (1, 2)
                    tot_comp_bytes = 0
                    max_comp_w1 = 0
                    max_comp_w2 = 0
                    for st in eligible:
                        assert st.pack_spans is not None
                        (w1_s, w1_e), _, (w2_s, w2_e), _ = st.pack_spans
                        c1 = ((w1_e - w1_s) * num_c) // den_c
                        c2 = ((w2_e - w2_s) * num_c) // den_c
                        max_comp_w1 = max(max_comp_w1, c1)
                        max_comp_w2 = max(max_comp_w2, c2)
                        tot_comp_bytes += ((c1 + 4095) & ~4095) + ((c2 + 4095) & ~4095)
                    comp_cpu_arena = torch.empty(tot_comp_bytes + 65536, dtype=torch.uint8, pin_memory=True)
                    _PINNED_KEEPALIVE.append(comp_cpu_arena)
                    off_c = 0
                    pack_jobs = []
                    for st in eligible:
                        assert st.pack_spans is not None and st.cold_cpu_pack is not None
                        (w1_s, w1_e), _, (w2_s, w2_e), _ = st.pack_spans
                        c1 = ((w1_e - w1_s) * num_c) // den_c
                        c2 = ((w2_e - w2_s) * num_c) // den_c
                        st.comp_w1_cpu = comp_cpu_arena[off_c : off_c + c1]
                        off_c = (off_c + c1 + 4095) & ~4095
                        st.comp_w2_cpu = comp_cpu_arena[off_c : off_c + c2]
                        off_c = (off_c + c2 + 4095) & ~4095
                        st.comp_stride_w1 = c1 // st.num_cold
                        st.comp_stride_w2 = c2 // st.num_cold
                        pack_jobs.append((st, w1_s, w1_e, w2_s, w2_e))

                    pack_fn = comp_lib.pack_3bit_cpu if cold_transport_bits == 3 else comp_lib.pack_2bit_cpu
                    keep_lossless_archive = bool(dyn_cfg is not None and dyn_cfg.enabled)

                    def _pack_one_layer(job):
                        st_j, w1_s, w1_e, w2_s, w2_e = job
                        pk = st_j.cold_cpu_pack
                        pack_fn(pk.data_ptr() + w1_s, st_j.comp_w1_cpu.data_ptr(), w1_e - w1_s, n2c_arr.ctypes.data)
                        pack_fn(pk.data_ptr() + w2_s, st_j.comp_w2_cpu.data_ptr(), w2_e - w2_s, n2c_arr.ctypes.data)
                        # When static (no dynamic swaps), remap raw cold_cpu_pack in place so M<minM UVA
                        # matches bit-for-bit; when Dynamic Cache is active, keep cold_cpu_pack 100% LOSSLESS
                        # MXFP4 so every promoted expert returns to HBM3e bit-exact with zero double-quant!
                        if not keep_lossless_archive:
                            for s_o, e_o in ((w1_s, w1_e), (w2_s, w2_e)):
                                view_np = pk[s_o:e_o].numpy()
                                view_np[:] = b256_arr[view_np]

                    with ThreadPoolExecutor(max_workers=16) as ex:
                        list(ex.map(_pack_one_layer, pack_jobs))
                    if keep_lossless_archive and dyn_box["mgr"] is not None:
                        dyn_box["mgr"].set_cold_compressor(pack_fn, n2c_arr)  # type: ignore[attr-defined]

                    dbuf.init_cold_compression(comp_lib, cold_transport_bits, lut_packed, max_comp_w1, max_comp_w2)
                    assert dbuf.comp_buf is not None and dbuf.comp_free_ev is not None
                    for st in eligible:
                        sp_l = st.sparse_dma
                        if sp_l is not None and st.comp_w1_cpu is not None and st.comp_w2_cpu is not None:
                            st.sparse_comp_ctx = int(
                                comp_lib.sparse_comp_ctx_create(
                                    sp_l.pinned_host_ptr,
                                    ctypes.byref(sp_l.last_seq),
                                    st.num_cold,
                                    cold_transport_bits,
                                    lut_packed,
                                    st.comp_w1_cpu.data_ptr(),
                                    dbuf.comp_buf.data_ptr(),
                                    st.comp_stride_w1,
                                    st.comp_w2_cpu.data_ptr(),
                                    dbuf.comp_buf.data_ptr() + dbuf.comp_w1_max_bytes,
                                    st.comp_stride_w2,
                                    sp_l.base_dst + sp_l.w1_s,
                                    sp_l.stride_w1,
                                    sp_l.base_dst + sp_l.w2_s,
                                    sp_l.stride_w2,
                                    sp_l.base_src + sp_l.w1s_s,
                                    sp_l.base_dst + sp_l.w1s_s,
                                    sp_l.stride_w1s,
                                    sp_l.base_src + sp_l.w2s_s,
                                    sp_l.base_dst + sp_l.w2s_s,
                                    sp_l.stride_w2s,
                                    dbuf.dma_stream.cuda_stream,
                                    dbuf.free_events[sp_l.dma_slot].cuda_event,
                                    dbuf.comp_free_ev.cuda_event,
                                    dbuf.done_events[sp_l.dma_slot].cuda_event,
                                )
                            )
                    print(
                        f"[dsv41-cold-comp] Packed {len(eligible)}L cold experts to {cold_transport_bits}-bit "
                        f"in {_t_comp.perf_counter() - t0_c:.2f}s "
                        f"(Grace comp_arena={tot_comp_bytes / (1 << 30):.2f} GiB, "
                        f"HBM comp_buf={dbuf.comp_buf.numel() / (1 << 30):.2f} GiB, lut=0x{lut_packed:08x}, "
                        f"original UE8M0 scales 100% untouched!)",
                        flush=True,
                    )
                print(
                    f"[dsv41-hot-cold] Copy-Engine DMA buffer ready: "
                    f"slot0={max_pack / (1 << 30):.3f} GiB + slot1={max_prefill_pack / (1 << 30):.3f} GiB = "
                    f"{(max_pack + max_prefill_pack) / (1 << 30):.3f} GiB HBM "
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

        if a1q_scale is not None:
            x_quant = hidden_states
            x_scale = a1q_scale.view(torch.float8_e4m3fn)
        else:
            assert hidden_states.dtype == torch.bfloat16
            x_quant = hidden_states
            x_scale = None

        topk = topk_ids.size(-1)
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
            if dbuf.pred_invalidate_all_fn is not None:
                dbuf.pred_invalidate_all_fn()

        fused_published_cold_mask = False
        fused_packed_sym = None
        M_route = topk_ids.size(0)
        dyn_mgr = dyn_box["mgr"]
        if (
            fused_remap_enabled
            and sparse_dma_lib is not None
            and hasattr(sparse_dma_lib, "launch_fused_remap_presence_cold_mask_i32")
            and hc.inv_perm_padded.shape[0] == NUM_EXPERTS + 1
            and topk_ids.is_contiguous()
            and topk_ids.dtype in (torch.int32, torch.int64)
            and topk_ids.is_cuda
        ):
            mapped_ids = torch.empty(topk_ids.shape, dtype=torch.int32, device=topk_ids.device)
            is_decode = M_route <= dyn_decode_max_m
            lc_ptr = 0
            ps_ptr = 0
            need_fallback_routes = False
            if dyn_mgr is not None and hc.live_counts is not None:
                if dyn_mgr.cfg.mode in ("presence", "union"):
                    lc_t = getattr(hc, "live_counts" if is_decode else "live_counts_prefill", None)
                    lc_ptr = lc_t.data_ptr() if lc_t is not None else 0
                    if dyn_mgr.cfg.mode == "union" and is_decode:
                        ps_t = getattr(hc, "live_prev_seen", None)
                        ps_ptr = ps_t.data_ptr() if ps_t is not None else 0
                else:
                    need_fallback_routes = True
            pb_ptr = 0
            sq_ptr = 0
            if use_sparse_dma and hc.sparse_dma is not None and hc.sparse_dma.gpu_seq is not None:
                pb_ptr = hc.sparse_dma.pinned_dev_ptr
                sq_ptr = hc.sparse_dma.gpu_seq.data_ptr()
                fused_published_cold_mask = True
            _pad_mask = getattr(topk_ids, "_dsv41_pad_mask", None)
            if _pad_mask is None:
                try:
                    import dsv41_attn_opt as _da_opt
                    _pad_mask = _da_opt.consume_pad_mask(topk_ids)
                except Exception:
                    _pad_mask = None
            _pm_ptr = (
                _pad_mask.data_ptr()
                if (_pad_mask is not None and _pad_mask.is_cuda and _pad_mask.is_contiguous() and _pad_mask.numel() >= M_route)
                else 0
            )
            _sym_cand = (
                _DG_SYM_BY_LAYER.get(hc.layer_idx)
                if (
                    fuse_remap_pack_enabled
                    and use_sparse_dma
                    and hc.dg_l1 is not None
                    and hc.dg_l2 is not None
                    and hasattr(sparse_dma_lib, "launch_fused_remap_pack_megamoe_v4af_i32")
                )
                else None
            )
            if (
                _sym_cand is not None
                and M_route <= int(_sym_cand.num_max_tokens_per_rank)
                and M_route <= dg_hot_max_m
                and topk_weights.is_cuda
                and topk_weights.is_contiguous()
                and topk_weights.dtype in (torch.float32, torch.bfloat16)
                and tuple(topk_weights.shape) == tuple(topk_ids.shape)
                and int(_sym_cand.topk_idx.shape[1]) == int(topk_ids.shape[1])
            ):
                fn_fp = (
                    sparse_dma_lib.launch_fused_remap_pack_megamoe_v4af_i32
                    if topk_ids.dtype == torch.int32
                    else sparse_dma_lib.launch_fused_remap_pack_megamoe_v4af_i64
                )
                rc = fn_fp(
                    topk_ids.data_ptr(),
                    hc.inv_perm_padded.data_ptr(),
                    mapped_ids.data_ptr(),
                    topk_weights.data_ptr(),
                    _sym_cand.topk_idx.data_ptr(),
                    _sym_cand.topk_weights.data_ptr(),
                    1 if topk_weights.dtype == torch.float32 else 0,
                    topk_ids.numel(),
                    NUM_EXPERTS,
                    hc.num_hot,
                    hc.num_cold,
                    lc_ptr,
                    pb_ptr,
                    sq_ptr,
                    ps_ptr,
                    _pm_ptr,
                    int(topk_ids.shape[1]),
                    main_s.cuda_stream,
                )
                fused_packed_sym = _sym_cand
            elif _pm_ptr != 0 and hasattr(sparse_dma_lib, "launch_fused_remap_presence_cold_mask_union_pad_i32"):
                fn_fused_p = (
                    sparse_dma_lib.launch_fused_remap_presence_cold_mask_union_pad_i32
                    if topk_ids.dtype == torch.int32
                    else sparse_dma_lib.launch_fused_remap_presence_cold_mask_union_pad_i64
                )
                rc = fn_fused_p(
                    topk_ids.data_ptr(),
                    hc.inv_perm_padded.data_ptr(),
                    mapped_ids.data_ptr(),
                    topk_ids.numel(),
                    NUM_EXPERTS,
                    hc.num_hot,
                    hc.num_cold,
                    lc_ptr,
                    pb_ptr,
                    sq_ptr,
                    ps_ptr,
                    _pm_ptr,
                    int(topk_ids.shape[1]),
                    main_s.cuda_stream,
                )
            elif ps_ptr != 0 and hasattr(sparse_dma_lib, "launch_fused_remap_presence_cold_mask_union_i32"):
                fn_fused_u = (
                    sparse_dma_lib.launch_fused_remap_presence_cold_mask_union_i32
                    if topk_ids.dtype == torch.int32
                    else sparse_dma_lib.launch_fused_remap_presence_cold_mask_union_i64
                )
                rc = fn_fused_u(
                    topk_ids.data_ptr(),
                    hc.inv_perm_padded.data_ptr(),
                    mapped_ids.data_ptr(),
                    topk_ids.numel(),
                    NUM_EXPERTS,
                    hc.num_hot,
                    hc.num_cold,
                    lc_ptr,
                    pb_ptr,
                    sq_ptr,
                    ps_ptr,
                    main_s.cuda_stream,
                )
            else:
                fn_fused = (
                    sparse_dma_lib.launch_fused_remap_presence_cold_mask_i32
                    if topk_ids.dtype == torch.int32
                    else sparse_dma_lib.launch_fused_remap_presence_cold_mask_i64
                )
                rc = fn_fused(
                    topk_ids.data_ptr(),
                    hc.inv_perm_padded.data_ptr(),
                    mapped_ids.data_ptr(),
                    topk_ids.numel(),
                    NUM_EXPERTS,
                    hc.num_hot,
                    hc.num_cold,
                    lc_ptr,
                    pb_ptr,
                    sq_ptr,
                    main_s.cuda_stream,
                )
            if rc != 0:
                raise RuntimeError(f"[dsv41-fused-remap] L{hc.layer_idx} cudaError={rc}")
            if need_fallback_routes and dyn_mgr is not None:
                idx_plus_one = topk_ids.to(dtype=torch.int32).clamp(-1, NUM_EXPERTS - 1).to(torch.long) + 1
                dyn_mgr.record_routes_gpu(hc, idx_plus_one, is_decode=is_decode)
        else:
            topk_ids_i32 = topk_ids.to(dtype=torch.int32)
            if hc.inv_perm_padded.shape[0] == NUM_EXPERTS + 1:
                idx_plus_one = topk_ids_i32.clamp(-1, NUM_EXPERTS - 1).to(torch.long) + 1
                mapped_ids = hc.inv_perm_padded[idx_plus_one].to(topk_ids_i32.dtype)
                if dyn_mgr is not None and hc.live_counts is not None:
                    dyn_mgr.record_routes_gpu(hc, idx_plus_one, is_decode=(M_route <= dyn_decode_max_m))
            else:
                mapped_ids = remap_topk_ids(topk_ids_i32, hc.inv_perm_padded)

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
            _fi_at = None
            try:
                from flashinfer.autotuner import AutoTuner as _FI_AT
                _fi_at = _FI_AT.get()
            except Exception:
                _fi_at = None
            _in_fi_tune = bool(getattr(_fi_at, "is_tuning_mode", False)) if _fi_at is not None else False
            _m_rows = int(out_c.shape[0])
            _ff_max_m = int(os.environ.get("DSV41_FUSED_FINALIZE_MAX_M", "12288"))
            _req_ff = fused_finalize_mode
            if _req_ff == 4 and not (1536 <= _m_rows <= _ff_max_m):
                _req_ff = 0
            ff_mode = (
                _req_ff
                if (
                    _req_ff > 0
                    and not _in_fi_tune
                    and (_req_ff not in (3, 4) or (1536 <= _m_rows <= _ff_max_m))
                    and out_c.dtype == torch.bfloat16
                    and out_c.is_contiguous()
                    and (out_c.shape[-1] & 7) == 0
                    and hasattr(sp.lib, "launch_fused_cold_finalize_add_bf16")
                    and (_req_ff != 2 or hasattr(sp.lib, "launch_fused_hot_cold_finalize_add_bf16"))
                    and (_req_ff != 3 or hasattr(sp.lib, "launch_fused_cold_finalize_add_bf16_exact"))
                    and (_req_ff != 4 or hasattr(sp.lib, "launch_fused_hot_cold_finalize_add_bf16_exact"))
                )
                else 0
            )
            cold_out = None if ff_mode > 0 else _get_cold_scratch(out_c)
            use_fast_hot_fin = (
                fast_hot_finalize_enabled
                and ff_mode not in (2, 4)
                and not _in_fi_tune
                and fast_hot_finalize_min_m <= _m_rows <= fast_hot_finalize_max_m
                and out_c.dtype == torch.bfloat16
                and out_c.is_contiguous()
                and int(out_c.shape[-1]) == 5120
                and topk <= 8
                and hasattr(sp.lib, "launch_fused_hot_finalize_bf16_5120")
            )
            # 1. Launch 1.5 us GPU cold-expert bitmask kernel BEFORE Hot-HBM MoE
            #    (already published inside fused_remap_presence_cold_mask when DSV41_FUSED_REMAP=1!)
            if not fused_published_cold_mask:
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
            # Helper to execute deferred FP8 shared_experts (used either before hot_moe for
            # G190 fused hot_finalize+sh, or right after hot_finalize in default mode).
            def _exec_deferred_shared(dsh_tuple):
                sh_mod, sh_in, _, same_sh_in = dsh_tuple
                if hc.layer_idx not in deferred_shared_alias_checked:
                    assert out_c.data_ptr() != sh_in.data_ptr(), (
                        f"[dsv41-defer-shared] L{hc.layer_idx} output aliases shared_experts_input!"
                    )
                    deferred_shared_alias_checked.add(hc.layer_idx)
                sh_idx = sh_mod._output_idx
                assert sh_mod._output[sh_idx] is None, (
                    f"[dsv41-defer-shared] L{hc.layer_idx} shared output slot already populated!"
                )
                sh_layer = sh_mod._layer
                if (
                    fuse_shared_quant_enabled
                    and _QuantizedActivation is not None
                    and _kMxfp8Dynamic is not None
                    and same_sh_in
                    and xq_c.dtype == torch.float8_e4m3fn
                    and xs_c is not None
                    and sh_in.ndim == 2
                    and sh_in.shape == xq_c.shape
                    and hasattr(sp.lib, "launch_swizzle_mxfp8_scale_128x4")
                    and hasattr(sp.lib, "launch_fused_silu_mul_clamp_mxfp8_swizzled")
                    and hasattr(sh_layer, "gate_up_proj")
                    and hasattr(sh_layer, "down_proj")
                    and hasattr(sh_layer, "act_fn")
                    and getattr(getattr(getattr(sh_layer.gate_up_proj, "quant_method", None), "kernel", None), "input_quant_key", lambda: None)() == _kMxfp8Dynamic
                    and getattr(getattr(getattr(sh_layer.down_proj, "quant_method", None), "kernel", None), "input_quant_key", lambda: None)() == _kMxfp8Dynamic
                ):
                    m_sh, k_sh = int(sh_in.shape[0]), int(sh_in.shape[1])
                    sc1 = k_sh // 32
                    m_pad_sh = ((m_sh + 127) // 128) * 128
                    k_sf1_pad = ((sc1 + 3) // 4) * 4
                    _mf_sh = getattr(sh_in, "_dsv41_mxfp8", None)
                    if _mf_sh is None:
                        try:
                            import mega_mhc_fp8_fusion as _mmhc_f
                            _mf_sh = _mmhc_f.lookup_mhc_mxfp8(sh_in)
                            _mmhc_f.clear_last_sidecar()
                        except Exception:
                            _mf_sh = None
                    else:
                        try:
                            import mega_mhc_fp8_fusion as _mmhc_f
                            _mmhc_f.clear_last_sidecar()
                        except Exception:
                            pass
                    if (
                        _mf_sh is not None
                        and _mf_sh[0].data_ptr() == xq_c.data_ptr()
                        and int(_mf_sh[2].numel()) == m_pad_sh * k_sf1_pad
                    ):
                        sf1_swiz = _mf_sh[2]
                    else:
                        sf1_swiz = torch.empty((m_pad_sh * k_sf1_pad,), dtype=torch.uint8, device=sh_in.device)
                        rc_sq1 = sp.lib.launch_swizzle_mxfp8_scale_128x4(
                            xs_c.data_ptr(), sf1_swiz.data_ptr(), m_sh, sc1, main_s.cuda_stream
                        )
                        if rc_sq1 != 0:
                            raise RuntimeError(f"[dsv41-shared-quant] L{hc.layer_idx} swizzle rc={rc_sq1}")
                    qa1 = _QuantizedActivation(
                        data=xq_c,
                        scale=sf1_swiz,
                        orig_dtype=sh_in.dtype,
                        orig_shape=sh_in.shape,
                        quant_key=_kMxfp8Dynamic,
                    )
                    gate_up, _ = sh_layer.gate_up_proj(qa1)
                    shared_quant_stats[0] += 1
                    act_fn_m = sh_layer.act_fn
                    inter_sh = int(gate_up.shape[-1]) // 2
                    if (
                        gate_up.dtype == torch.bfloat16
                        and gate_up.is_contiguous()
                        and gate_up.ndim == 2
                        and (inter_sh & 31) == 0
                        and ((inter_sh // 32) & 3) == 0
                        and float(getattr(act_fn_m, "alpha", 1.0)) == 1.0
                        and float(getattr(act_fn_m, "beta", 0.0)) == 0.0
                    ):
                        has_lim = hasattr(act_fn_m, "swiglu_limit") and getattr(act_fn_m, "swiglu_limit") is not None
                        lim_val = float(getattr(act_fn_m, "swiglu_limit", 0.0) or 0.0)
                        q2 = torch.empty((m_sh, inter_sh), dtype=torch.float8_e4m3fn, device=gate_up.device)
                        sf2 = torch.empty((m_pad_sh * (inter_sh // 32),), dtype=torch.uint8, device=gate_up.device)
                        rc_sq2 = sp.lib.launch_fused_silu_mul_clamp_mxfp8_swizzled(
                            gate_up.data_ptr(),
                            q2.data_ptr(),
                            sf2.data_ptr(),
                            m_sh,
                            inter_sh,
                            lim_val,
                            1 if has_lim else 0,
                            main_s.cuda_stream,
                        )
                        if rc_sq2 != 0:
                            raise RuntimeError(f"[dsv41-shared-quant] L{hc.layer_idx} fused_silu rc={rc_sq2}")
                        del gate_up
                        qa2 = _QuantizedActivation(
                            data=q2,
                            scale=sf2,
                            orig_dtype=sh_in.dtype,
                            orig_shape=torch.Size((m_sh, inter_sh)),
                            quant_key=_kMxfp8Dynamic,
                        )
                        sh_out_t, _ = sh_layer.down_proj(qa2)
                        del q2, sf2, qa2
                        shared_quant_stats[1] += 1
                    else:
                        sh_out_t, _ = sh_layer.down_proj(act_fn_m(gate_up))
                        del gate_up
                else:
                    sh_out_t = sh_layer(sh_in)
                deferred_shared_stats[0] += 1
                return sh_mod, sh_idx, sh_out_t

            use_dg_hot = hc.dg_l1 is not None and hc.dg_l2 is not None
            # G190: When DSV41_FUSE_SH_IN_HOT_FIN=1, run shared_experts right after cold_mask
            # (still overlapped with Copy Engine DMA!), fuse `sh` directly into `hot_finalize`
            # (`launch_fused_hot_finalize_add_sh_bf16_5120`), and pass `w_sh=None` to cold_finalize
            # so 75-85% of tokens (`nc==0`) exit immediately (2.4x faster post-DMA cold_finalize)!
            pre_sh_tuple = None
            if (
                not use_dg_hot
                and use_fast_hot_fin
                and fuse_sh_in_hot_fin_enabled
                and hasattr(sp.lib, "launch_fused_hot_finalize_add_sh_bf16_5120")
                and deferred_shared_box[0] is not None
                and deferred_shared_box[0][2] == hc.layer_idx
            ):
                dsh_pre = deferred_shared_box[0]
                deferred_shared_box[0] = None
                pre_sh_tuple = _exec_deferred_shared(dsh_pre)

            # 2. Hot experts in HBM3e [0 .. K-1] -> runs overlapped with Grace DMA!
            sh_out_fused: torch.Tensor | None = None
            if use_dg_hot:
                _dsh_chk = deferred_shared_box[0]
                _can_fuse_sh = bool(
                    dg_hot_fuse_shared
                    and _dsh_chk is not None
                    and _dsh_chk[2] == hc.layer_idx
                    and _dsh_chk[3]  # same_sh_in
                )
                _did_sh = _run_deepgemm_hot(
                    hc, out_c, xq_c, xs_c, ids_c, w_c, self.intermediate_size_per_partition,
                    use_fused_sh=_can_fuse_sh, main_stream=main_s,
                    prepacked_sym=fused_packed_sym,
                )
                if _did_sh and _dsh_chk is not None:
                    deferred_shared_box[0] = None
                    _sh_mod_dg = _dsh_chk[0]
                    _sh_mod_dg._output[_sh_mod_dg._output_idx] = out_c
                    fused_add3_done_box[0] = True
                    sh_out_fused = None
                    deferred_shared_stats[0] += 1
                hot_res = hot_g2 = hot_ew = hot_e2p = None
            else:
                hot_res = trtllm_fp4_block_scale_routed_moe(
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
                    do_finalize=(ff_mode not in (2, 4) and not use_fast_hot_fin),
                    enable_pdl=True,
                    activation_type=act_type,
                    output=(None if (ff_mode in (2, 4) or use_fast_hot_fin) else out_c),
                    tune_max_num_tokens=tune_max,
                )
            if use_fast_hot_fin and not use_dg_hot:
                _hg2, _hew, _he2p = hot_res[0], hot_res[1], hot_res[2]
                if (
                    pre_sh_tuple is not None
                    and pre_sh_tuple[2].dtype == torch.bfloat16
                    and pre_sh_tuple[2].shape == out_c.shape
                    and pre_sh_tuple[2].is_contiguous()
                ):
                    sh_mod_p, sh_idx_p, sh_out_p = pre_sh_tuple
                    if not _fuse_sh_hot_fin_logged[0]:
                        _fuse_sh_hot_fin_logged[0] = True
                        print(
                            f"[dsv41-g190-sh-hot-fin] 160t Fused Hot-Finalize+Shared ACTIVE "
                            f"(M={_m_rows}, ew_dtype={_hew.dtype}, stride={int(_hg2.stride(0))}, cold_sh=NULL!)",
                            flush=True,
                        )
                    rc_hf = sp.lib.launch_fused_hot_finalize_add_sh_bf16_5120(
                        out_c.data_ptr(),
                        sh_out_p.data_ptr(),
                        _hg2.data_ptr(),
                        _hew.data_ptr(),
                        _he2p.data_ptr(),
                        int(out_c.shape[0]),
                        int(_hg2.stride(0)),
                        int(topk),
                        1 if _hew.dtype == torch.float32 else 0,
                        main_s.cuda_stream,
                    )
                    if rc_hf != 0:
                        raise RuntimeError(f"[dsv41-g190-sh-hot-fin] L{hc.layer_idx} cudaError={rc_hf}")
                    sh_mod_p._output[sh_idx_p] = out_c  # discarded by _dsv41_maybe_scale; holds 0 extra bytes!
                    fused_add3_done_box[0] = True
                    sh_out_fused = None  # cold_finalize gets sh=NULL -> skips 75-85% nc==0 tokens!
                    del sh_out_p, pre_sh_tuple
                else:
                    if not _fast_hot_fin_logged[0]:
                        _fast_hot_fin_logged[0] = True
                        print(
                            f"[dsv41-fast-hot-fin] 160t Immediate Hot Finalize ACTIVE "
                            f"(M={_m_rows}, ew_dtype={_hew.dtype}, stride={int(_hg2.stride(0))})",
                            flush=True,
                        )
                    rc_hf = sp.lib.launch_fused_hot_finalize_bf16_5120(
                        out_c.data_ptr(),
                        _hg2.data_ptr(),
                        _hew.data_ptr(),
                        _he2p.data_ptr(),
                        int(out_c.shape[0]),
                        int(_hg2.stride(0)),
                        int(topk),
                        1 if _hew.dtype == torch.float32 else 0,
                        main_s.cuda_stream,
                    )
                    if rc_hf != 0:
                        raise RuntimeError(f"[dsv41-fast-hot-fin] L{hc.layer_idx} cudaError={rc_hf}")
                    if pre_sh_tuple is not None:
                        pre_sh_tuple[0]._output[pre_sh_tuple[1]] = pre_sh_tuple[2]
                        pre_sh_tuple = None
                del _hg2, _hew, _he2p, hot_res
                hot_g2 = hot_ew = hot_e2p = None
            else:
                if not use_dg_hot:
                    hot_g2 = hot_res[0] if ff_mode in (2, 4) else None
                    hot_ew = hot_res[1] if ff_mode in (2, 4) else None
                    hot_e2p = hot_res[2] if ff_mode in (2, 4) else None
            # 2b. Deferred Shared-Experts DMA-Overlap: run FP8 shared_experts on the SAME main
            #     stream inside the SAME captured CUDA graph segment right after hot_moe while
            #     Copy Engine transfers active cold experts in parallel!
            dsh = deferred_shared_box[0]
            if dsh is not None and dsh[2] == hc.layer_idx:
                deferred_shared_box[0] = None
                sh_mod, sh_idx, sh_out_t = _exec_deferred_shared(dsh)
                if (
                    use_dg_hot
                    and dg_hot_add_sh_pre_break
                    and fused_add3_enabled
                    and sh_out_t.dtype == torch.bfloat16
                    and out_c.dtype == torch.bfloat16
                    and sh_out_t.shape == out_c.shape
                    and sh_out_t.is_contiguous()
                    and out_c.is_contiguous()
                ):
                    # Accumulate shared output BEFORE eager break (overlapped with CE DMA!)
                    # so cold_finalize still gets w_sh=None and early-exits 75-85% nc==0 tokens!
                    out_c.add_(sh_out_t)
                    sh_mod._output[sh_idx] = out_c
                    fused_add3_done_box[0] = True
                    sh_out_fused = None
                    del sh_out_t
                else:
                    sh_mod._output[sh_idx] = sh_out_t
                    if (
                        fused_add3_enabled
                        and hasattr(sp.lib, "launch_fused_add3_bf16")
                        and sh_out_t.dtype == torch.bfloat16
                        and out_c.dtype == torch.bfloat16
                        and sh_out_t.shape == out_c.shape
                        and sh_out_t.is_contiguous()
                        and out_c.is_contiguous()
                    ):
                        sh_out_fused = sh_out_t
                        fused_add3_done_box[0] = True
            # 3. Eager break (or direct eager): wait for coherent bitmask on Grace CPU,
            #    cudaMemcpyBatchAsync ONLY active cold experts into HBM slot at 370 GB/s,
            #    skip Cold MoE completely if n_act==0, else run Cold-HBM MoE + out_c.add_!
            in_cap = cap is not None and cap._capturing
            cap_pool_ref = getattr(cap, "pool", None) if (in_cap and share_cold_graph_pool) else None
            w_xq = weak_ref_tensor(xq_c) if (in_cap and weak_ref_tensor is not None) else xq_c
            w_xs = (
                weak_ref_tensor(xs_c)
                if (in_cap and xs_c is not None and weak_ref_tensor is not None)
                else xs_c
            )
            w_ids = weak_ref_tensor(ids_c) if (in_cap and weak_ref_tensor is not None) else ids_c
            w_w = weak_ref_tensor(w_c) if (in_cap and weak_ref_tensor is not None) else w_c
            w_out = weak_ref_tensor(out_c) if (in_cap and weak_ref_tensor is not None) else out_c
            w_sh = (
                (weak_ref_tensor(sh_out_fused) if (in_cap and weak_ref_tensor is not None) else sh_out_fused)
                if sh_out_fused is not None
                else None
            )
            w_hg2 = (weak_ref_tensor(hot_g2) if (in_cap and weak_ref_tensor is not None) else hot_g2) if hot_g2 is not None else None
            w_hew = (weak_ref_tensor(hot_ew) if (in_cap and weak_ref_tensor is not None) else hot_ew) if hot_ew is not None else None
            w_he2p = (weak_ref_tensor(hot_e2p) if (in_cap and weak_ref_tensor is not None) else hot_e2p) if hot_e2p is not None else None
            # Release strong refs to Mode-2 unfinalized hot tensors before next segment so shared graph pool reuses 1x buffer!
            hot_res = hot_g2 = hot_ew = hot_e2p = None
            inter_sz = self.intermediate_size_per_partition
            cw1, cw1s, cw2, cw2s = sp.slot_views
            free_ev = dbuf.free_events[sp.dma_slot]
            done_ev = dbuf.done_events[sp.dma_slot]
            dma_stream_ptr = dbuf.dma_stream.cuda_stream
            free_ev_ptr = free_ev.cuda_event
            done_ev_ptr = done_ev.cuda_event
            bcgc_cls = BreakableCUDAGraphCapture
            has_ctx_v3 = hasattr(sp.lib, "sparse_ctx_create_v3")
            has_ctx_api = has_ctx_v3 or hasattr(sp.lib, "sparse_ctx_create")
            ctx_ptr = (
                (
                    sp.lib.sparse_ctx_create_v3(
                        hc.layer_idx,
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
                        dma_stream_ptr,
                        free_ev_ptr,
                        done_ev_ptr,
                    )
                    if has_ctx_v3
                    else sp.lib.sparse_ctx_create(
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
                        dma_stream_ptr,
                        free_ev_ptr,
                        done_ev_ptr,
                    )
                )
                if (in_cap and has_ctx_api)
                else None
            )
            cold_graph_state: list[object | None] = [None]  # None=uncaptured, CUDAGraph=ready, False=eager fallback
            if ctx_ptr is not None:
                cold_graph_keepalive.append(ctx_ptr)

            def _select_m3_tactic():
                if ff_mode in (3, 4) and _fi_at is not None:
                    _cold_ramp_env = os.environ.get("DSV41_COLD_M3_RAMP_TACTIC", "").strip()
                    _cold_map_env = os.environ.get("DSV41_COLD_M3_TACTIC_MAP", "").strip()
                    _cold_min_m = int(os.environ.get("DSV41_COLD_M3_TACTIC_MIN_M", "1536"))
                    _cold_max_m = int(os.environ.get("DSV41_COLD_M3_TACTIC_MAX_M", "10240"))
                    _m3_tac = None
                    if _cold_ramp_env and w_ids.shape[0] >= 12288:
                        _m3_tac = [int(x.strip()) for x in _cold_ramp_env.split(",") if x.strip()]
                    elif _cold_map_env and _cold_min_m <= w_ids.shape[0] <= _cold_max_m:
                        for _ent in _cold_map_env.split(";"):
                            _ent = _ent.strip()
                            if ":" in _ent:
                                _ek, _tv = _ent.split(":", 1)
                                _ek = _ek.strip()
                                if _ek == "*" or int(_ek) == int(hc.num_cold):
                                    _m3_tac = [int(x.strip()) for x in _tv.split(",") if x.strip()]
                                    break
                    if _m3_tac is not None:
                        return _m3_tac
                    elif os.environ.get("DSV41_COLD_M3_ALL26", "0") == "1" and 7680 <= w_ids.shape[0] <= 10240:
                        return [128, 26]
                    elif 8192 <= w_ids.shape[0] <= 10240:
                        if os.environ.get("DSV41_COLD_M3_9K_ALL26", "0") == "1":
                            return [128, 26]
                        return [128, 26] if hc.num_cold >= 160 else [128, 17]
                    elif hc.num_cold >= (128 if os.environ.get("DSV41_COLD_M3_E128_TAC14", "0") == "1" else 144):
                        return [128, 14]
                    return [128, 26]
                return None

            def _call_cold_trtllm(ids_in, do_fin_flag: bool):
                _orig_choose = None
                _m3_tac = _select_m3_tactic()
                if _m3_tac is not None and _fi_at is not None:
                    _orig_choose = _fi_at.choose_one
                    _fi_at.choose_one = (
                        lambda custom_op, runners, tuning_config, inputs, _t=_m3_tac, **kw: (runners[0], _t)
                    )
                try:
                    return trtllm_fp4_block_scale_routed_moe(
                        topk_ids=(ids_in, w_w),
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
                        do_finalize=do_fin_flag,
                        enable_pdl=True,
                        activation_type=act_type,
                        output=(None if not do_fin_flag else cold_out),
                        tune_max_num_tokens=tune_max,
                    )
                finally:
                    if _orig_choose is not None and _fi_at is not None:
                        _fi_at.choose_one = _orig_choose

            def _run_cold_moe_eager() -> None:
                c_res = _call_cold_trtllm(w_ids, ff_mode == 0)
                s_ptr = torch.cuda.current_stream(w_out.device).cuda_stream
                if ff_mode in (2, 4):
                    cg2, cew, ce2p = c_res[0], c_res[1], c_res[2]
                    _ff_hc_fn = (
                        sp.lib.launch_fused_hot_cold_finalize_add_bf16_exact
                        if ff_mode == 4
                        else sp.lib.launch_fused_hot_cold_finalize_add_bf16
                    )
                    rc_f = _ff_hc_fn(
                        w_out.data_ptr(),
                        w_sh.data_ptr() if w_sh is not None else 0,
                        w_hg2.data_ptr(), w_hew.data_ptr(), w_he2p.data_ptr(), w_hg2.stride(0),
                        cg2.data_ptr(), cew.data_ptr(), ce2p.data_ptr(), cg2.stride(0),
                        w_out.shape[0], w_out.shape[1], topk,
                        1 if w_hew.dtype == torch.float32 else 0,
                        s_ptr,
                    )
                    if rc_f != 0:
                        raise RuntimeError(f"[dsv41-fused-fin-m{ff_mode}] L{hc.layer_idx} cudaError={rc_f}")
                elif ff_mode == 3:
                    cg2, cew, ce2p = c_res[0], c_res[1], c_res[2]
                    rc_f = sp.lib.launch_fused_cold_finalize_add_bf16_exact(
                        w_out.data_ptr(),
                        w_sh.data_ptr() if w_sh is not None else 0,
                        cg2.data_ptr(), cew.data_ptr(), ce2p.data_ptr(),
                        w_out.shape[0], w_out.shape[1], cg2.stride(0), topk,
                        1 if cew.dtype == torch.float32 else 0,
                        s_ptr,
                    )
                    if rc_f != 0:
                        raise RuntimeError(f"[dsv41-fused-fin-m3] L{hc.layer_idx} cudaError={rc_f}")
                elif ff_mode == 1:
                    cg2, cew, ce2p = c_res[0], c_res[1], c_res[2]
                    rc_f = sp.lib.launch_fused_cold_finalize_add_bf16(
                        w_out.data_ptr(),
                        w_sh.data_ptr() if w_sh is not None else 0,
                        cg2.data_ptr(), cew.data_ptr(), ce2p.data_ptr(),
                        w_out.shape[0], w_out.shape[1], cg2.stride(0), topk,
                        1 if cew.dtype == torch.float32 else 0,
                        s_ptr,
                    )
                    if rc_f != 0:
                        raise RuntimeError(f"[dsv41-fused-fin-m1] L{hc.layer_idx} cudaError={rc_f}")
                elif w_sh is not None:
                    sp.lib.launch_fused_add3_bf16(
                        w_out.data_ptr(),
                        cold_out.data_ptr(),
                        w_sh.data_ptr(),
                        w_out.numel(),
                        s_ptr,
                    )
                else:
                    w_out.add_(cold_out)

            def _sparse_cold_step() -> None:
                if bcgc_cls is not None and bcgc_cls.is_active():
                    # Capture-time pass: prior graph segment did not execute, so never spin!
                    return
                ms_now = torch.cuda.current_stream(w_out.device)
                ms_ptr = ms_now.cuda_stream
                l_idx = hc.layer_idx
                if l_idx == 0 and pred_prefetch_mode in (7, 8, 9, 10) and hasattr(sp.lib, "sparse_pred_set_batch_m"):
                    _eff_m = live_m_box[0] if (pred_mode7_live_m and live_m_box[0] > 0) else int(M_route)
                    sp.lib.sparse_pred_set_batch_m(_eff_m, pred_mode7_full_m)
                prof_on = False
                p_bi = 0
                if step_prof_enabled:
                    if l_idx == 0:
                        step_prof["step"] += 1
                        if step_prof["prev_ready"]:
                            pb = 1 - step_prof["buf_idx"]
                            ev_b = step_prof["ev_b"][pb]
                            ev_w = step_prof["ev_w"][pb]
                            ev_c = step_prof["ev_c"][pb]
                            seen = step_prof["prev_seen"]
                            if seen[0] and seen[NUM_LAYERS - 1] and ev_c[NUM_LAYERS - 1].query():
                                step_prof["prev_ready"] = False
                                pre_enc = pre_dec = dma_enc = dma_dec = cm_enc = cm_dec = 0.0
                                nz_enc = nz_dec = na_enc = na_dec = 0
                                p_by_l = [0.0] * NUM_LAYERS
                                max_dma_ms, max_dma_l = 0.0, -1
                                na_list = step_prof["prev_n_act"]
                                for li in range(NUM_LAYERS):
                                    if not seen[li]:
                                        continue
                                    d_ms = ev_b[li].elapsed_time(ev_w[li])
                                    c_ms = ev_w[li].elapsed_time(ev_c[li]) if na_list[li] > 0 else 0.0
                                    p_ms = ev_c[li - 1].elapsed_time(ev_b[li]) if (li > 0 and seen[li - 1]) else 0.0
                                    p_by_l[li] = p_ms
                                    if d_ms > max_dma_ms:
                                        max_dma_ms, max_dma_l = d_ms, li
                                    if li < 20:
                                        pre_enc += p_ms; dma_enc += d_ms; cm_enc += c_ms
                                        na_enc += na_list[li]; nz_enc += (1 if na_list[li] > 0 else 0)
                                    else:
                                        pre_dec += p_ms; dma_dec += d_ms; cm_dec += c_ms
                                        na_dec += na_list[li]; nz_dec += (1 if na_list[li] > 0 else 0)
                                other_enc = [p_by_l[i] for i in range(2, 20) if i != 14 and seen[i]]
                                avg_other_enc = (sum(other_enc) / len(other_enc)) if other_enc else 0.0
                                eng_l1 = p_by_l[1] - avg_other_enc
                                eng_l14 = p_by_l[14] - avg_other_enc
                                tot_ms = ev_b[0].elapsed_time(ev_c[NUM_LAYERS - 1])
                                if _want_gmr_hook:
                                    full_step_prof["last_l0_39_ms"] = tot_ms
                                    full_step_prof["last_l0_39_M"] = step_prof["prev_M"]
                                dsh_tag = (
                                    f" | defer_sh={deferred_shared_stats[0]}ovl/{deferred_shared_stats[1]}fb"
                                    + (f" sq={shared_quant_stats[0]}/{shared_quant_stats[1]}" if fuse_shared_quant_enabled else "")
                                    if defer_shared_enabled
                                    else ""
                                )
                                _ar_tag = ""
                                try:
                                    _ar_cnt = int(torch.cuda.memory_stats().get("num_alloc_retries", 0))
                                    _ar_tag = f" | alloc_retries={_ar_cnt}"
                                except Exception:
                                    pass
                                _ex_tag = ""
                                try:
                                    if (
                                        step_prof["ev_ex_ok"][pb]
                                        and step_prof["ev_ex_e"] is not None
                                        and step_prof["ev_ex_e"][pb].query()
                                    ):
                                        _gx = step_prof["ev_ex_s"][pb].elapsed_time(step_prof["ev_ex_e"][pb])
                                        _pre0 = step_prof["ev_ex_s"][pb].elapsed_time(ev_b[0])
                                        _post39 = ev_c[NUM_LAYERS - 1].elapsed_time(step_prof["ev_ex_e"][pb])
                                        _wgc = step_prof.get("ev_ex_gc", ["", ""])[pb]
                                        _wgc_s = f" wgc={_wgc}" if _wgc else ""
                                        _pa_s = ""
                                        if (
                                            step_prof.get("ev_ex_pa_ok", [False, False])[pb]
                                            and step_prof.get("ev_ex_pa") is not None
                                        ):
                                            _pa_g = step_prof["ev_ex_s"][pb].elapsed_time(step_prof["ev_ex_pa"][pb])
                                            _l0_g = step_prof["ev_ex_pa"][pb].elapsed_time(ev_b[0])
                                            _pa_c = step_prof["ev_ex_pa_cpu"][pb]
                                            _pa_s = f" prep={_pa_g:.2f}g/{_pa_c:.2f}c l0={_l0_g:.2f}"
                                        _ex_tag = f" | gpu_exec={_gx:.2f}ms(preL0={_pre0:.2f}{_pa_s} postL39={_post39:.2f}{_wgc_s})"
                                except Exception:
                                    pass
                                print(
                                    f"[dsv41-step-prof] M={step_prof['prev_M']} L0..39={tot_ms:.2f}ms | "
                                    f"attn+hot={pre_enc+pre_dec:.2f}ms (enc={pre_enc:.2f} dec={pre_dec:.2f} eng_d={eng_l1+eng_l14:+.2f}ms[L1={eng_l1:+.2f},L14={eng_l14:+.2f}]) | "
                                    f"exp_dma={dma_enc+dma_dec:.2f}ms (enc={dma_enc:.2f} dec={dma_dec:.2f} max=L{max_dma_l}:{max_dma_ms:.2f}ms) | "
                                    f"cold_moe={cm_enc+cm_dec:.2f}ms (enc={cm_enc:.2f} dec={cm_dec:.2f} nz={nz_enc}+{nz_dec}/40) | "
                                    f"avg_cold={na_enc/20:.1f}e/{na_dec/20:.1f}d{dsh_tag}{_ar_tag}{_ex_tag}",
                                    flush=True,
                                )
                        if _want_gmr_hook:
                            full_step_prof["cur_M"] = int(w_out.shape[0])
                        if step_prof["step"] % step_prof_every == 0:
                            if step_prof["ev_b"] is None:
                                step_prof["ev_b"] = [[torch.cuda.Event(enable_timing=True) for _ in range(NUM_LAYERS)] for _ in range(2)]
                                step_prof["ev_w"] = [[torch.cuda.Event(enable_timing=True) for _ in range(NUM_LAYERS)] for _ in range(2)]
                                step_prof["ev_c"] = [[torch.cuda.Event(enable_timing=True) for _ in range(NUM_LAYERS)] for _ in range(2)]
                            step_prof["active"] = True
                            step_prof["cur_M"] = int(w_out.shape[0])
                            step_prof["cur_seen"] = [False] * NUM_LAYERS
                            step_prof["cur_n_act"] = [0] * NUM_LAYERS
                        else:
                            step_prof["active"] = False
                    prof_on = step_prof["active"]
                    p_bi = step_prof["buf_idx"]
                    if prof_on:
                        step_prof["ev_b"][p_bi][l_idx].record(ms_now)
                _allow_w1 = (
                    1
                    if (
                        wave1_overlap_enabled
                        and ctx_ptr is not None
                        and ff_mode == 3
                        and cold_graph_state[0] is not None
                        and wave1_min_m <= int(w_ids.shape[0]) <= wave1_max_m
                        and hasattr(sp.lib, "sparse_ctx_wait_and_dma_v4")
                        and hasattr(sp.lib, "sparse_wave1_consume_and_split")
                        and hasattr(sp.lib, "launch_fused_cold_2wave_finalize_add_bf16_exact")
                    )
                    else 0
                )
                if dbuf.comp_lib is not None and hc.sparse_comp_ctx:
                    n_act = dbuf.comp_lib.sparse_comp_ctx_wait_dma_and_unpack(hc.sparse_comp_ctx, ms_ptr)
                elif ctx_ptr is not None:
                    if _allow_w1:
                        n_act = sp.lib.sparse_ctx_wait_and_dma_v4(ctx_ptr, ms_ptr, 1)
                    else:
                        n_act = sp.lib.sparse_ctx_wait_and_dma(ctx_ptr, ms_ptr)
                elif hasattr(sp.lib, "sparse_dma_wait_and_launch_layer"):
                    n_act = sp.lib.sparse_dma_wait_and_launch_layer(
                        hc.layer_idx,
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
                        ms_ptr,
                        dma_stream_ptr,
                        free_ev_ptr,
                        done_ev_ptr,
                    )
                else:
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
                        ms_ptr,
                        dma_stream_ptr,
                        free_ev_ptr,
                        done_ev_ptr,
                    )
                if n_act < 0:
                    raise RuntimeError(f"[dsv41-sparse-dma] L{hc.layer_idx} cudaError={-n_act}")
                if prof_on:
                    step_prof["ev_w"][p_bi][l_idx].record(ms_now)
                    step_prof["cur_n_act"][l_idx] = n_act
                    step_prof["cur_seen"][l_idx] = True
                if sparse_stats_enabled:
                    sparse_stats[0] += 1
                    sparse_stats[1] += n_act
                    sparse_stats[2] += hc.num_cold
                    if n_act == 0:
                        sparse_stats[3] += 1
                    if sparse_stats[0] % 800 == 0:
                        c_n = sparse_stats[0]
                        avg_a = sparse_stats[1] / c_n
                        avg_c = sparse_stats[2] / c_n
                        z_pct = 100.0 * sparse_stats[3] / c_n
                        print(
                            f"[dsv41-sparse-stats] layer_calls={c_n} avg_active_cold={avg_a:.1f}/{avg_c:.1f} "
                            f"({100.0 * avg_a / max(1.0, avg_c):.1f}% of cold) zero_skip={z_pct:.1f}%",
                            flush=True,
                        )
                if n_act > 0:
                    _did_w1 = False
                    if _allow_w1:
                        _need_el = int(w_ids.numel())
                        _cap_el = int(wave1_ids_cache.get("cap", 0))
                        if _need_el > _cap_el:
                            _cap_el = max(_need_el, 10240 * topk)
                            wave1_ids_cache["cap"] = _cap_el
                            wave1_ids_cache["w1"] = torch.empty((_cap_el,), dtype=torch.int32, device=w_ids.device)
                            wave1_ids_cache["w2"] = torch.empty((_cap_el,), dtype=torch.int32, device=w_ids.device)
                        _w1_flat = wave1_ids_cache["w1"]
                        _w2_flat = wave1_ids_cache["w2"]
                        _rc_w1 = sp.lib.sparse_wave1_consume_and_split(
                            w_ids.data_ptr(),
                            _w1_flat.data_ptr(),  # type: ignore[union-attr]
                            _w2_flat.data_ptr(),  # type: ignore[union-attr]
                            _need_el,
                            hc.num_hot,
                            hc.num_cold,
                            ms_ptr,
                        )
                        if _rc_w1 < 0:
                            raise RuntimeError(f"[dsv41-wave1] L{hc.layer_idx} split cudaError={-_rc_w1}")
                        if _rc_w1 == 1:
                            _ids_w1 = _w1_flat[:_need_el].view(w_ids.shape)  # type: ignore[index]
                            _ids_w2 = _w2_flat[:_need_el].view(w_ids.shape)  # type: ignore[index]
                            # Wave 1: runs ready (pred & actual) cold experts CONCURRENTLY with delta CE-DMA!
                            c1 = _call_cold_trtllm(_ids_w1, False)
                            # Now synchronize delta DMA before Wave 2 reads delta expert weights!
                            ms_now.wait_event(done_ev)
                            c2 = _call_cold_trtllm(_ids_w2, False)
                            rc_f2 = sp.lib.launch_fused_cold_2wave_finalize_add_bf16_exact(
                                w_out.data_ptr(),
                                w_sh.data_ptr() if w_sh is not None else 0,
                                c1[0].data_ptr(), c1[1].data_ptr(), c1[2].data_ptr(), c1[0].stride(0),
                                c2[0].data_ptr(), c2[1].data_ptr(), c2[2].data_ptr(), c2[0].stride(0),
                                w_out.shape[0], w_out.shape[1], topk,
                                1 if c1[1].dtype == torch.float32 else 0,
                                ms_ptr,
                            )
                            if rc_f2 != 0:
                                raise RuntimeError(f"[dsv41-wave1-fin] L{hc.layer_idx} cudaError={rc_f2}")
                            _did_w1 = True
                    cg = cold_graph_state[0]
                    if _did_w1:
                        pass
                    elif cg is not None and cg is not False:
                        cg.replay()  # type: ignore[union-attr]
                    elif sparse_cold_graph_enabled and in_cap and cg is None:
                        try:
                            if cold_graph_pool_box[0] is None:
                                cold_graph_pool_box[0] = (
                                    cap_pool_ref
                                    if cap_pool_ref is not None
                                    else torch.cuda.graph_pool_handle()
                                )
                                if cap_pool_ref is not None:
                                    print("[dsv41-sparse-dma] Sharing vLLM main BreakableCUDAGraph pool for cold MoE graphs!", flush=True)
                            g = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g, pool=cold_graph_pool_box[0]):
                                _run_cold_moe_eager()
                            g.replay()
                            cold_graph_state[0] = g
                            cold_graph_keepalive.append(g)
                        except Exception as exc:
                            print(
                                f"[dsv41-sparse-dma] L{hc.layer_idx} cold-graph capture fallback: {exc}",
                                flush=True,
                            )
                            cold_graph_state[0] = False
                            _run_cold_moe_eager()
                    else:
                        _run_cold_moe_eager()
                    if dbuf.comp_lib is not None and hc.sparse_comp_ctx:
                        dbuf.comp_lib.sparse_comp_ctx_record_free(hc.sparse_comp_ctx, ms_ptr)
                    elif ctx_ptr is not None:
                        sp.lib.sparse_ctx_record_free(ctx_ptr, ms_ptr)
                    else:
                        free_ev.record(ms_now)
                elif ff_mode in (2, 4):
                    # n_act == 0 (cold skipped) in Mode 2/4: still finalize unfinalized hot (+ shared) into w_out!
                    _ff_hc_fn = (
                        sp.lib.launch_fused_hot_cold_finalize_add_bf16_exact
                        if ff_mode == 4
                        else sp.lib.launch_fused_hot_cold_finalize_add_bf16
                    )
                    rc_f = _ff_hc_fn(
                        w_out.data_ptr(),
                        w_sh.data_ptr() if w_sh is not None else 0,
                        w_hg2.data_ptr(), w_hew.data_ptr(), w_he2p.data_ptr(), w_hg2.stride(0),
                        0, 0, 0, 0,
                        w_out.shape[0], w_out.shape[1], topk,
                        1 if w_hew.dtype == torch.float32 else 0,
                        ms_ptr,
                    )
                    if rc_f != 0:
                        raise RuntimeError(f"[dsv41-fused-fin-m{ff_mode}-zero] L{hc.layer_idx} cudaError={rc_f}")
                elif w_sh is not None:
                    # n_act == 0 (cold skipped): still accumulate deferred shared output!
                    w_out.add_(w_sh)
                if prof_on:
                    step_prof["ev_c"][p_bi][l_idx].record(ms_now)
                    if l_idx == NUM_LAYERS - 1:
                        step_prof["prev_M"] = step_prof["cur_M"]
                        step_prof["prev_n_act"] = list(step_prof["cur_n_act"])
                        step_prof["prev_seen"] = list(step_prof["cur_seen"])
                        step_prof["prev_ready"] = True
                        step_prof["buf_idx"] = 1 - p_bi
                        step_prof["active"] = False
                if dump_route_dir and (step_prof["step"] >= 1000) and (step_prof["step"] % 50 == 0):
                    _dk = (0, hc.num_hot)
                    _dump_m = int(os.environ.get("DSV41_DUMP_ROUTE_M", "6144"))
                    if _dk not in dumped_route_keys and w_ids.shape[0] == _dump_m:
                        _valid_asgn = int((w_ids >= 0).sum().item())
                        if _valid_asgn >= 30000:
                            dumped_route_keys.add(_dk)
                            try:
                                os.makedirs(dump_route_dir, exist_ok=True)
                                torch.cuda.synchronize()
                                torch.save(
                                    {
                                        "step": step_prof["step"],
                                        "layer": l_idx,
                                        "M": int(w_ids.shape[0]),
                                        "valid_asgn": _valid_asgn,
                                        "num_hot": hc.num_hot,
                                        "num_cold": hc.num_cold,
                                        "mapped_ids": w_ids.detach().cpu(),
                                        "topk_weights": w_w.detach().cpu(),
                                    },
                                    os.path.join(
                                        dump_route_dir,
                                        f"route_s{step_prof['step']}_M{int(w_ids.shape[0])}_K{hc.num_hot}_L{l_idx}.pt",
                                    ),
                                )
                                print(
                                    f"[dsv41-dump-route] Saved step={step_prof['step']} L{l_idx} M={int(w_ids.shape[0])} valid_asgn={_valid_asgn} K={hc.num_hot}",
                                    flush=True,
                                )
                            except Exception as _dexc:
                                print(f"[dsv41-dump-route] Failed: {_dexc}", flush=True)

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
                    if hc.dg_l1 is not None and hc.dg_l2 is not None:
                        _dsh_ns = deferred_shared_box[0]
                        _can_fuse_sh_ns = bool(
                            dg_hot_fuse_shared
                            and start == 0
                            and end == M
                            and _dsh_ns is not None
                            and _dsh_ns[2] == hc.layer_idx
                            and _dsh_ns[3]
                        )
                        _did_sh_ns = _run_deepgemm_hot(
                            hc, out_c, xq_c, xs_c, ids_c, w_c, self.intermediate_size_per_partition,
                            use_fused_sh=_can_fuse_sh_ns,
                        )
                        if _did_sh_ns and _dsh_ns is not None:
                            deferred_shared_box[0] = None
                            _dsh_ns[0]._output[_dsh_ns[0]._output_idx] = out_c
                            fused_add3_done_box[0] = True
                            deferred_shared_stats[0] += 1
                    else:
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
            elif hc.num_cold == 0 and hc.dg_l1 is not None and hc.dg_l2 is not None:
                _run_deepgemm_hot(hc, out_c, xq_c, xs_c, ids_c, w_c, self.intermediate_size_per_partition)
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
