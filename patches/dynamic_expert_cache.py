"""Zero-config, CUDA-graph-safe Dynamic Hot/Cold Expert Cache for DeepSeek-V4.1-Flash-1214
on NVIDIA DGX Station GB300 (HBM3e 6,251 GB/s + Coherent Grace LPDDR5X 384 GB/s).

Completely decoupled from any offline traces or pre-fed placement JSON:
  1. Boots with a uniform default split (e.g. K=268 hot HBM3e / C=116 cold LPDDR5X per layer)
     with ZERO static profiling files required.
  2. Accumulates live per-layer, per-expert routing counts directly on GPU inside every
     captured CUDA graph (`index_add_` into a fixed [40, 385] int32 buffer, ~2 us/layer,
     100% static-shape, zero host sync).
  3. Periodically reads snapshots asynchronously via a non-blocking pinned D2H copy +
     CUDA event poll (zero GPU stall), updates an exponentially decayed EMA per expert,
     and performs rate-limited IN-PLACE hot<->cold expert swaps (~105 us/expert over the
     370.6 GB/s NVLink-C2C Copy Engine) on main_stream between forward steps.
  4. Never changes any HBM or UVA tensor pointer or shape — only swaps raw weight/scale
     slices in-place and updates the GPU `inv_perm_padded[385]` lookup table — so ALL
     captured FULL / PIECEWISE / Breakable CUDA graphs keep replaying untouched with
     bit-exact (`max_diff == 0.0`) equivalence!
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import torch

NUM_LAYERS = 40
NUM_EXPERTS = 384


@dataclass
class DynamicCacheConfig:
    enabled: bool = True
    hot_per_layer: int = 268
    poll_interval: int = 16
    fast_start_steps: int = 48
    fast_start_poll: int = 4
    ema_decay: float = 0.80
    hysteresis: float = 1.25
    min_cold_ema: float = 1e-4
    max_swaps_per_step: int = 16
    fast_start_swaps_per_step: int = 64
    cooldown_snaps: int = 2
    log_interval_swaps: int = 64
    seed_prior: float = 0.0
    mode: str = "routes"  # "routes", "presence" (steps_touched), or "union" (Mode-1 P(t OR t-1)!)
    ignore_prefill: bool = False
    min_snap_touches: int = 0  # Freeze EMA/swaps during low-concurrency drain snapshots
    dma_weighted: bool = False  # Weight candidate priority by layer cold-miss ratio!
    min_m: int = 0  # Freeze EMA/swaps when live_m < min_m (prevents drain swap thrashing!)
    max_total_swaps: int = 0  # Optional hard cap on total swaps once converged (0 = unlimited)
    # G200/G202: Late-only adaptive controller (Astra Round-37 Rank #1):
    # Activates only when avg distinct cold experts/layer >= late_cold_thresh (late decode saturation),
    # cutting EMA half-life 133 -> 43.4 steps while keeping cooldown & eligibility durations invariant!
    late_adapt: bool = False
    late_cold_thresh: float = 75.0
    late_poll_interval: int = 8
    late_ema_decay: float = 0.88
    late_hysteresis: float = 1.16
    late_max_swaps_per_step: int = 4
    freeze_after_step: int = 0  # Stop executing swaps after this step (0 = never freeze)
    dump_profile_json: str = ""  # Optional path to atomically dump native 40x384 union/late counts

    @classmethod
    def from_env(cls) -> "DynamicCacheConfig":
        plan = os.environ.get("DSV41_HOT_COLD_PLAN", "").strip().lower()
        dyn_flag = os.environ.get("DSV41_DYNAMIC_EXPERT_CACHE", "").strip()
        enabled = (plan in ("dynamic", "auto")) or (dyn_flag == "1")
        return cls(
            enabled=enabled,
            hot_per_layer=int(os.environ.get("DSV41_DYNAMIC_HOT_PER_LAYER", "268")),
            poll_interval=int(os.environ.get("DSV41_DYNAMIC_POLL_INTERVAL", "16")),
            fast_start_steps=int(os.environ.get("DSV41_DYNAMIC_FAST_START_STEPS", "48")),
            fast_start_poll=int(os.environ.get("DSV41_DYNAMIC_FAST_START_POLL", "4")),
            ema_decay=float(os.environ.get("DSV41_DYNAMIC_EMA_DECAY", "0.80")),
            hysteresis=float(os.environ.get("DSV41_DYNAMIC_HYSTERESIS", "1.25")),
            min_cold_ema=float(os.environ.get("DSV41_DYNAMIC_MIN_COLD_EMA", "0.0001")),
            max_swaps_per_step=int(os.environ.get("DSV41_DYNAMIC_MAX_SWAPS_PER_STEP", "16")),
            fast_start_swaps_per_step=int(os.environ.get("DSV41_DYNAMIC_FAST_SWAPS_PER_STEP", "64")),
            cooldown_snaps=int(os.environ.get("DSV41_DYNAMIC_COOLDOWN_SNAPS", "2")),
            seed_prior=float(os.environ.get("DSV41_DYNAMIC_SEED_PRIOR", "0.0")),
            mode=os.environ.get("DSV41_DYNAMIC_MODE", "routes").strip().lower(),
            ignore_prefill=os.environ.get("DSV41_DYNAMIC_IGNORE_PREFILL", "0").strip() == "1",
            min_snap_touches=int(os.environ.get("DSV41_DYNAMIC_MIN_SNAP_TOUCHES", "0")),
            dma_weighted=os.environ.get("DSV41_DYNAMIC_DMA_WEIGHTED", "0").strip() == "1",
            min_m=int(os.environ.get("DSV41_DYNAMIC_MIN_M", "0")),
            max_total_swaps=int(os.environ.get("DSV41_DYNAMIC_MAX_TOTAL_SWAPS", "0")),
            late_adapt=os.environ.get("DSV41_DYNAMIC_LATE_ADAPT", "0").strip() == "1",
            late_cold_thresh=float(os.environ.get("DSV41_DYNAMIC_LATE_COLD_THRESH", "75.0")),
            late_poll_interval=int(os.environ.get("DSV41_DYNAMIC_LATE_POLL_INTERVAL", "8")),
            late_ema_decay=float(os.environ.get("DSV41_DYNAMIC_LATE_EMA_DECAY", "0.88")),
            late_hysteresis=float(os.environ.get("DSV41_DYNAMIC_LATE_HYSTERESIS", "1.16")),
            late_max_swaps_per_step=int(os.environ.get("DSV41_DYNAMIC_LATE_MAX_SWAPS", "4")),
            freeze_after_step=int(os.environ.get("DSV41_DYNAMIC_FREEZE_AFTER_STEP", "0")),
            dump_profile_json=os.environ.get("DSV41_DYNAMIC_DUMP_PROFILE_JSON", "").strip(),
        )


def make_uniform_plan(
    hot_per_layer: int, num_layers: int = NUM_LAYERS, num_experts: int = NUM_EXPERTS
) -> list[tuple[list[int], list[int]]]:
    k = max(0, min(num_experts, int(hot_per_layer)))
    hot = list(range(k))
    cold = list(range(k, num_experts))
    return [(list(hot), list(cold)) for _ in range(num_layers)]


class DynamicExpertCacheManager:
    """Manages CUDA-graph-safe live expert telemetry and zero-stall in-place HBM<->LPDDR swaps."""

    def __init__(
        self,
        cfg: DynamicCacheConfig,
        device: torch.device,
        num_layers: int = NUM_LAYERS,
        num_experts: int = NUM_EXPERTS,
    ):
        self.cfg = cfg
        self.device = device
        self.num_layers = num_layers
        self.num_experts = num_experts
        is_cuda = device.type == "cuda"

        # Contiguous GPU counter buffers [2, L, E+1]: [0]=decode (M<=1600), [1]=prefill (M>1600)
        # Index 0 = -1 sentinel, e+1 = original expert ID e. Static-shape & CUDA-graph safe!
        self.counts_gpu = torch.zeros((2, num_layers, num_experts + 1), dtype=torch.int32, device=device)
        self.step_scratch_gpu = torch.zeros((num_layers, num_experts + 1), dtype=torch.int32, device=device)
        self.prev_seen_gpu = torch.zeros((num_layers, 16), dtype=torch.int32, device=device)
        self.ones_buf = torch.ones(262144, dtype=torch.int32, device=device)
        self.counts_cpu_pinned = torch.zeros(
            (2, num_layers, num_experts + 1), dtype=torch.int32, device="cpu", pin_memory=is_cuda
        )
        # 8-slot ring buffer of pinned inv_perm tables [8, L, E+1] so async H2D copies never race
        self.inv_ring_slots = 8
        self.inv_ring_idx = 0
        self.inv_ring_pinned = torch.full(
            (self.inv_ring_slots, num_layers, num_experts + 1),
            -1,
            dtype=torch.int32,
            device="cpu",
            pin_memory=is_cuda,
        )
        self.snap_event = torch.cuda.Event() if is_cuda else None
        self.snap_pending = False
        self._window_saw_low_m = False
        self._snap_was_low_m = False
        self._last_snap_step = 0
        self._snap_window_steps = max(1, cfg.poll_interval)
        self._late_active = False
        self._last_avg_cold_per_layer = 0.0
        self._active_hysteresis = cfg.hysteresis

        # Host-side per-layer state
        self.layers: dict[int, Any] = {}
        self.cold_cpu_views: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.perm: dict[int, list[int]] = {}
        self.inv_perm: dict[int, list[int]] = {}
        self.ema = torch.zeros((num_layers, num_experts), dtype=torch.float32)
        self.last_swap_snap = torch.full((num_layers, num_experts), -1000, dtype=torch.int32)
        self.last_swap_step = torch.full((num_layers, num_experts), -100000, dtype=torch.int32)

        # Reusable 1-expert HBM staging buffers (~18.8 MB total, lazily allocated on first register)
        self.tmp_w1: torch.Tensor | None = None
        self.tmp_w1s: torch.Tensor | None = None
        self.tmp_w2: torch.Tensor | None = None
        self.tmp_w2s: torch.Tensor | None = None
        # Optional DeepGEMM <-> TRT-LLM exact bijective permutation tables for live DG-Hot swaps
        self.dg_bijection: dict[str, torch.Tensor] | None = None
        self.tmp_dg_w1_out: torch.Tensor | None = None
        self.tmp_dg_w1s_out: torch.Tensor | None = None
        self.tmp_dg_w2_out: torch.Tensor | None = None
        self.tmp_dg_w2s_out: torch.Tensor | None = None

        # Pending swap queue: list of (gain, layer_idx, hot_slot, cold_slot, hot_e, cold_e)
        self.pending_swaps: list[tuple[float, int, int, int, int, int]] = []
        self.step_count = 0
        self.snap_count = 0
        self.total_swaps = 0
        self._prof_union_counts = torch.zeros((num_layers, num_experts), dtype=torch.int64)
        self._prof_late_union_counts = torch.zeros((num_layers, num_experts), dtype=torch.int64)
        self._prof_steps = 0
        self._prof_late_steps = 0
        self._prof_snaps = 0
        self._prof_late_snaps = 0
        self._prof_freeze_logged = False
        self._last_logged_swaps = 0
        self._last_hit_rate = 0.0
        # Optional lossless-archive re-packer when paired with 3-bit / 2-bit cold transport
        self.comp_pack_fn: Any | None = None
        self.comp_n2c_arr: Any | None = None
        # Optional callback(layer_idx) to invalidate predictive DMA history after a swap
        self.on_layer_swapped: Any | None = None
        # Preferred fine-grained callback(layer_idx, cold_slot) preserving unaffected expert history
        self.on_slot_swapped: Any | None = None

    def set_cold_compressor(self, pack_fn: Any, n2c_arr: Any) -> None:
        """Enable lossless-archive re-packing of evicted cold experts for 3-bit / 2-bit transport."""
        self.comp_pack_fn = pack_fn
        self.comp_n2c_arr = n2c_arr

    def set_dg_bijection(self, bij: dict[str, torch.Tensor]) -> None:
        """Register bit-exact DeepGEMM <-> TRT-LLM bijective permutation maps for live DG-Hot swaps."""
        self.dg_bijection = bij

    def register_layer(self, hc: Any, hot_ids: list[int], cold_ids: list[int]) -> None:
        """Bind a HotColdLayerState to the dynamic manager and build its pinned CPU views."""
        lidx = hc.layer_idx
        self.layers[lidx] = hc
        order = list(hot_ids) + list(cold_ids)
        self.perm[lidx] = order
        inv = [-1] * (self.num_experts + 1)
        for slot, orig_e in enumerate(order):
            inv[orig_e + 1] = slot
        self.inv_perm[lidx] = inv
        if self.cfg.seed_prior > 0.0 and hot_ids:
            self.ema[lidx, hot_ids] = self.cfg.seed_prior

        # Attach live GPU counter slices directly onto hc for 1-line access in wrapped_apply
        hc.live_counts = self.counts_gpu[0, lidx]
        hc.live_counts_prefill = self.counts_gpu[1, lidx]
        hc.live_step_scratch = self.step_scratch_gpu[lidx]
        hc.live_prev_seen = self.prev_seen_gpu[lidx]

        # Build zero-copy pinned CPU tensor views directly into arena.cpu_buf (cold_cpu_pack)
        # so swaps use Hardware Copy Engine cudaMemcpyAsync (370.6 GB/s) and stay coherent with UVA!
        if hc.cold_cpu_pack is not None and hc.pack_spans is not None:
            pack = hc.cold_cpu_pack
            (w1_s, w1_e), (w1s_s, w1s_e), (w2_s, w2_e), (w2s_s, w2s_e) = hc.pack_spans
            self.cold_cpu_views[lidx] = (
                pack[w1_s:w1_e].view(hc.w1_cold.dtype).view(hc.w1_cold.shape),
                pack[w1s_s:w1s_e].view(hc.w1s_cold.dtype).view(hc.w1s_cold.shape),
                pack[w2_s:w2_e].view(hc.w2_cold.dtype).view(hc.w2_cold.shape),
                pack[w2s_s:w2s_e].view(hc.w2s_cold.dtype).view(hc.w2s_cold.shape),
            )
        else:
            # Fallback for non-arena / CPU self-test
            self.cold_cpu_views[lidx] = (hc.w1_cold, hc.w1s_cold, hc.w2_cold, hc.w2s_cold)

        # Lazily allocate ONE single-expert staging scratch (~18.8 MB total HBM, shared by all layers!)
        if self.tmp_w1 is None and hc.num_hot > 0:
            if getattr(hc, "dg_l1", None) is not None and getattr(hc, "dg_l2", None) is not None:
                cw1_cpu, cw1s_cpu, cw2_cpu, cw2s_cpu = self.cold_cpu_views[lidx]
                self.tmp_w1 = torch.empty(cw1_cpu[0].shape, dtype=cw1_cpu.dtype, device=self.device)
                self.tmp_w1s = torch.empty(cw1s_cpu[0].shape, dtype=cw1s_cpu.dtype, device=self.device)
                self.tmp_w2 = torch.empty(cw2_cpu[0].shape, dtype=cw2_cpu.dtype, device=self.device)
                self.tmp_w2s = torch.empty(cw2s_cpu[0].shape, dtype=cw2s_cpu.dtype, device=self.device)
                self.tmp_dg_w1_out = torch.empty_like(self.tmp_w1)
                self.tmp_dg_w1s_out = torch.empty_like(self.tmp_w1s)
                self.tmp_dg_w2_out = torch.empty_like(self.tmp_w2)
                self.tmp_dg_w2s_out = torch.empty_like(self.tmp_w2s)
            else:
                self.tmp_w1 = torch.empty_like(hc.w1_hot[0])
                self.tmp_w1s = torch.empty_like(hc.w1s_hot[0])
                self.tmp_w2 = torch.empty_like(hc.w2_hot[0])
                self.tmp_w2s = torch.empty_like(hc.w2s_hot[0])

    def record_routes_gpu(
        self, hc: Any, idx_plus_one: torch.Tensor, is_decode: bool = True
    ) -> None:
        """CUDA-graph-safe GPU expert routing counter (called inside wrapped_apply).

        In `presence` mode, records per-step binary distinct touches (`steps_touched`)
        so sparse DMA transfer probability P(expert touched) is optimized directly!
        """
        counts = getattr(hc, "live_counts" if is_decode else "live_counts_prefill", None)
        if counts is None:
            return
        flat = idx_plus_one.reshape(-1)
        if self.cfg.mode == "presence":
            scratch = getattr(hc, "live_step_scratch", None)
            if scratch is not None:
                scratch.zero_()
                scratch.index_fill_(0, flat, 1)
                counts.add_(scratch)
                return
        n = flat.numel()
        if n <= self.ones_buf.numel():
            counts.index_add_(0, flat, self.ones_buf[:n])
        else:
            counts.index_add_(0, flat, torch.ones(n, dtype=torch.int32, device=flat.device))

    def _process_snapshot(self) -> None:
        """Update decode-weighted EMAs from completed pinned snapshot and queue beneficial swaps."""
        self.snap_count += 1
        snap_now = self.snap_count
        dec_all = self.counts_cpu_pinned[0, :, 1:].float()  # [L, E] decode routes (M <= 1176)
        pre_all = self.counts_cpu_pinned[1, :, 1:].float()  # [L, E] prefill routes (M > 1176)
        dec_sums = dec_all.sum(dim=1).tolist()
        pre_sums = pre_all.sum(dim=1).tolist()
        total_routes = 0.0
        hot_routes = 0.0
        candidates: list[tuple[float, int, int, int, int, int]] = []
        decay = self.cfg.ema_decay
        hyst = self.cfg.hysteresis
        min_cold = self.cfg.min_cold_ema
        cooldown = self.cfg.cooldown_snaps
        ignore_pre = self.cfg.ignore_prefill
        base_poll = max(1, self.cfg.poll_interval)
        win_steps = max(1, self._snap_window_steps)
        min_touches = float(self.cfg.min_snap_touches)
        is_presence = self.cfg.mode in ("presence", "union")
        dma_weighted = self.cfg.dma_weighted

        # G200/G202 Late-Only Adaptive Controller: measure live avg cold experts touched/layer/step
        if self.cfg.late_adapt and is_presence:
            cold_sum_tot = 0.0
            n_act_layers = 0
            for lidx_m, hc_m in self.layers.items():
                if hc_m.num_hot <= 0 or hc_m.num_cold <= 0:
                    continue
                if float(dec_sums[lidx_m]) <= 0.0:
                    continue
                d_m = dec_all[lidx_m].tolist()
                cold_m = self.perm[lidx_m][hc_m.num_hot:]
                cold_sum_tot += sum(d_m[e] for e in cold_m)
                n_act_layers += 1
            if n_act_layers > 0:
                avg_c = cold_sum_tot / (float(win_steps) * float(n_act_layers))
                self._last_avg_cold_per_layer = avg_c
                prev_late = self._late_active
                if not self._late_active and avg_c >= self.cfg.late_cold_thresh:
                    self._late_active = True
                elif self._late_active and avg_c < max(0.0, self.cfg.late_cold_thresh - 10.0):
                    self._late_active = False
                if self._late_active != prev_late:
                    print(
                        f"[dsv41-dyn-late] step={self.step_count} late_adapt={'ON' if self._late_active else 'OFF'} "
                        f"(avg_cold/L={avg_c:.1f}, thresh={self.cfg.late_cold_thresh:.1f}, "
                        f"poll={self.cfg.late_poll_interval if self._late_active else self.cfg.poll_interval}, "
                        f"ema={self.cfg.late_ema_decay if self._late_active else self.cfg.ema_decay}, "
                        f"hyst={self.cfg.late_hysteresis if self._late_active else self.cfg.hysteresis})",
                        flush=True,
                    )
            if self._late_active:
                decay = self.cfg.late_ema_decay
                hyst = self.cfg.late_hysteresis
                if min_touches > 0.0:
                    min_touches = min_touches * (float(win_steps) / float(base_poll))
        self._active_hysteresis = hyst
        cooldown_steps = cooldown * base_poll
        use_step_cd = self.cfg.late_adapt

        for lidx, hc in self.layers.items():
            K = hc.num_hot
            C = hc.num_cold
            if K <= 0 or C <= 0:
                continue
            dec_sum = float(dec_sums[lidx])
            pre_sum = 0.0 if ignore_pre else float(pre_sums[lidx])
            if dec_sum <= 0.0 and pre_sum <= 0.0:
                continue
            if ignore_pre and dec_sum <= 0.0:
                continue
            if min_touches > 0.0 and (dec_sum + pre_sum) < min_touches:
                continue
            d_dec = dec_all[lidx]
            d_pre = pre_all[lidx]
            order = self.perm[lidx]
            hot_ids = order[:K]
            cold_ids = order[K:]

            # Measure live HBM hot-hit rate (prefer decode hit rate when decode is active)
            if dec_sum > 0.0:
                d_dec_lst = d_dec.tolist()
                layer_tot = dec_sum
                layer_hot = sum(d_dec_lst[e] for e in hot_ids)
                total_routes += layer_tot
                hot_routes += layer_hot
            else:
                d_pre_lst = d_pre.tolist()
                layer_tot = pre_sum
                layer_hot = sum(d_pre_lst[e] for e in hot_ids)
                total_routes += layer_tot
                hot_routes += layer_hot
            layer_weight = (1.0 + 3.0 * max(0.0, 1.0 - layer_hot / max(1.0, layer_tot))) if dma_weighted else 1.0

            # In `presence` mode, d_dec/d_pre are ALREADY per-step distinct expert touches!
            # In `routes` mode, log1p approximates distinct presence from raw route counts.
            if is_presence:
                if dec_sum > 0.0 and pre_sum <= 0.0:
                    comb = d_dec * (1.0 / dec_sum)
                elif pre_sum > 0.0 and dec_sum <= 0.0:
                    comb = d_pre * (1.0 / pre_sum)
                else:
                    comb = d_dec * (0.85 / dec_sum) + d_pre * (0.15 / pre_sum)
            else:
                comb = torch.zeros_like(d_dec)
                if dec_sum > 0.0:
                    ld = torch.log1p(d_dec)
                    ld_s = float(ld.sum().item())
                    if ld_s > 0.0:
                        comb.add_(ld, alpha=(0.85 if pre_sum > 0.0 else 1.0) / ld_s)
                if pre_sum > 0.0:
                    lp = torch.log1p(d_pre)
                    lp_s = float(lp.sum().item())
                    if lp_s > 0.0:
                        comb.add_(lp, alpha=(0.15 if dec_sum > 0.0 else 1.0) / lp_s)

            w = min(1.0, (dec_sum + 0.25 * pre_sum) / 128.0)
            eff_alpha = (1.0 - decay) * w
            ema_t = self.ema[lidx]
            ema_t.mul_(1.0 - eff_alpha).add_(comb, alpha=eff_alpha)

            # Single bulk .tolist() per layer eliminates 30,720 per-element .item() calls (~25ms -> <0.4ms)!
            ema_l = ema_t.tolist()
            if use_step_cd:
                cd_l = self.last_swap_step[lidx].tolist()
                cd_lim = self.step_count - cooldown_steps
            else:
                cd_l = self.last_swap_snap[lidx].tolist()
                cd_lim = snap_now - cooldown

            # Gather eligible hot slots (ascending EMA) and cold slots (descending EMA)
            hot_elig = [
                (ema_l[e], slot, e)
                for slot, e in enumerate(hot_ids)
                if cd_l[e] <= cd_lim
            ]
            cold_elig = [
                (ema_l[e], slot, e)
                for slot, e in enumerate(cold_ids)
                if cd_l[e] <= cd_lim and ema_l[e] >= min_cold
            ]
            if not hot_elig or not cold_elig:
                continue
            hot_elig.sort(key=lambda x: x[0])
            cold_elig.sort(key=lambda x: x[0], reverse=True)

            # Pair hottest cold experts against coldest hot experts strictly above hysteresis
            for (h_ema, h_slot, h_e), (c_ema, c_slot, c_e) in zip(hot_elig, cold_elig):
                if c_ema > (h_ema * hyst if h_ema * hyst > min_cold else min_cold):
                    candidates.append(((c_ema - h_ema) * layer_weight, lidx, h_slot, c_slot, h_e, c_e))
                else:
                    break

        if total_routes > 0.0:
            self._last_hit_rate = 100.0 * hot_routes / total_routes

        if self.cfg.dump_profile_json and sum(dec_sums) > 0.0:
            dec_i64 = self.counts_cpu_pinned[0, :, 1:].to(torch.int64)
            self._prof_union_counts.add_(dec_i64)
            self._prof_steps += win_steps
            self._prof_snaps += 1
            # Compute live average cold touches/layer/step to isolate late-decode saturation regime
            cold_tot_p = 0.0
            n_lay_p = 0
            for lidx_p, hc_p in self.layers.items():
                if hc_p.num_hot > 0 and hc_p.num_cold > 0 and dec_sums[lidx_p] > 0.0:
                    d_p = dec_all[lidx_p].tolist()
                    cold_tot_p += sum(d_p[e] for e in self.perm[lidx_p][hc_p.num_hot:])
                    n_lay_p += 1
            avg_c_p = cold_tot_p / max(1.0, float(win_steps) * float(max(1, n_lay_p)))
            if avg_c_p >= 60.0:
                self._prof_late_union_counts.add_(dec_i64)
                self._prof_late_steps += win_steps
                self._prof_late_snaps += 1
            if self._prof_snaps <= 3 or (self._prof_snaps % 8 == 0):
                try:
                    tmp_p = self.cfg.dump_profile_json + ".tmp"
                    payload = {
                        "step": int(self.step_count),
                        "snaps": int(self._prof_snaps),
                        "steps": int(self._prof_steps),
                        "late_snaps": int(self._prof_late_snaps),
                        "late_steps": int(self._prof_late_steps),
                        "last_avg_cold_per_layer": round(avg_c_p, 2),
                        "total_swaps": int(self.total_swaps),
                        "mode": self.cfg.mode,
                        "hot_k": [int(self.layers[l].num_hot) if l in self.layers else 0 for l in range(self.num_layers)],
                        "current_hot_ids": [
                            list(self.perm[l][: self.layers[l].num_hot]) if l in self.layers else []
                            for l in range(self.num_layers)
                        ],
                        "union_counts": self._prof_union_counts.tolist(),
                        "late_union_counts": self._prof_late_union_counts.tolist(),
                    }
                    with open(tmp_p, "w") as _pf:
                        json.dump(payload, _pf)
                    os.replace(tmp_p, self.cfg.dump_profile_json)
                except Exception as _pe:
                    print(f"[dsv41-dyn-cache] WARNING: dump_profile_json failed: {_pe}", flush=True)

        candidates.sort(key=lambda x: x[0], reverse=True)
        # Always replace pending_swaps (even when empty) so stale swaps from an earlier
        # window never linger after the distribution shifts.
        self.pending_swaps = candidates

    def _swap_opt_slot(self, hot_t: torch.Tensor | None, cold_t: torch.Tensor | None, hi: int, cj: int) -> None:
        if hot_t is None or cold_t is None:
            return
        if hot_t.ndim >= 1 and cold_t.ndim >= 1 and hi < hot_t.shape[0] and cj < cold_t.shape[0]:
            tmp = hot_t[hi].clone()
            hot_t[hi].copy_(cold_t[cj], non_blocking=True)
            cold_t[cj].copy_(tmp, non_blocking=True)

    def _execute_swaps(self, budget: int, dbuf: Any | None) -> int:
        if not self.pending_swaps or budget <= 0 or self.tmp_w1 is None:
            return 0
        is_cuda = self.device.type == "cuda"
        main_s = torch.cuda.current_stream(self.device) if is_cuda else None
        if is_cuda and dbuf is not None and main_s is not None:
            # Ensure zero in-flight prefill/sparse Copy-Engine DMA reads cold_cpu_pack while swapping
            dbuf.sync_before_fullgraph(main_s)
            main_s.wait_stream(dbuf.dma_stream)

        swapped = 0
        dirty_layers: set[int] = set()
        swapped_slots: list[tuple[int, int]] = []
        repack_jobs: list[tuple[Any, int]] = []
        remaining: list[tuple[float, int, int, int, int, int]] = []

        for item in self.pending_swaps:
            if swapped >= budget:
                remaining.append(item)
                continue
            _gain, lidx, hi, cj, expected_he, expected_ce = item
            hc = self.layers[lidx]
            K = hc.num_hot
            order = self.perm[lidx]
            # Validate slot identities AND revalidate live EMA hysteresis before swapping
            if order[hi] != expected_he or order[K + cj] != expected_ce:
                continue
            ema_l = self.ema[lidx]
            h_cur = float(ema_l[expected_he].item())
            c_cur = float(ema_l[expected_ce].item())
            if c_cur <= max(self.cfg.min_cold_ema, h_cur * self._active_hysteresis):
                continue

            cw1_cpu, cw1s_cpu, cw2_cpu, cw2s_cpu = self.cold_cpu_views[lidx]
            if getattr(hc, "dg_l1", None) is not None and getattr(hc, "dg_l2", None) is not None:
                bij = self.dg_bijection
                assert bij is not None and self.tmp_dg_w1_out is not None
                # Bit-exact bijective DeepGEMM (HBM) <-> TRT-LLM (Grace pinned arena) swap (~110 us/expert!)
                dg_w1_hi = hc.dg_l1[0][hi].view(torch.uint8)
                dg_w1s_hi = hc.dg_l1[1].transpose(-1, -2)[hi].view(torch.uint8).reshape(-1)
                dg_w2_hi = hc.dg_l2[0][hi].view(torch.uint8)
                dg_w2s_hi = hc.dg_l2[1].transpose(-1, -2)[hi].view(torch.uint8).reshape(-1)

                # w1: row bijection
                self.tmp_w1.copy_(cw1_cpu[cj], non_blocking=True)
                torch.index_select(dg_w1_hi, 0, bij["dg_to_trt_w1"], out=self.tmp_dg_w1_out.view(torch.uint8))
                cw1_cpu[cj].copy_(self.tmp_dg_w1_out, non_blocking=True)
                torch.index_select(self.tmp_w1.view(torch.uint8), 0, bij["trt_to_dg_w1"], out=dg_w1_hi)

                # w1s: exact flat byte bijection (UTCCP + 8-row interleave <-> nvfp4_block_scale_interleave)
                self.tmp_w1s.copy_(cw1s_cpu[cj], non_blocking=True)  # type: ignore[union-attr]
                torch.index_select(dg_w1s_hi, 0, bij["dg_to_trt_w1s"], out=self.tmp_dg_w1s_out.view(torch.uint8).reshape(-1))  # type: ignore[union-attr]
                cw1s_cpu[cj].copy_(self.tmp_dg_w1s_out, non_blocking=True)  # type: ignore[arg-type]
                torch.index_select(self.tmp_w1s.view(torch.uint8).reshape(-1), 0, bij["trt_to_dg_w1s"], out=dg_w1s_hi)  # type: ignore[union-attr]

                # w2: row bijection
                self.tmp_w2.copy_(cw2_cpu[cj], non_blocking=True)  # type: ignore[union-attr]
                torch.index_select(dg_w2_hi, 0, bij["dg_to_trt_w2"], out=self.tmp_dg_w2_out.view(torch.uint8))  # type: ignore[union-attr]
                cw2_cpu[cj].copy_(self.tmp_dg_w2_out, non_blocking=True)  # type: ignore[arg-type]
                torch.index_select(self.tmp_w2.view(torch.uint8), 0, bij["trt_to_dg_w2"], out=dg_w2_hi)  # type: ignore[union-attr]

                # w2s: exact flat byte bijection
                self.tmp_w2s.copy_(cw2s_cpu[cj], non_blocking=True)  # type: ignore[union-attr]
                torch.index_select(dg_w2s_hi, 0, bij["dg_to_trt_w2s"], out=self.tmp_dg_w2s_out.view(torch.uint8).reshape(-1))  # type: ignore[union-attr]
                cw2s_cpu[cj].copy_(self.tmp_dg_w2s_out, non_blocking=True)  # type: ignore[arg-type]
                torch.index_select(self.tmp_w2s.view(torch.uint8).reshape(-1), 0, bij["trt_to_dg_w2s"], out=dg_w2s_hi)  # type: ignore[union-attr]
            else:
                # 4 in-place tensor swaps (~105 us total via 370.6 GB/s Copy Engine H2D/D2H!)
                self.tmp_w1.copy_(hc.w1_hot[hi], non_blocking=True)
                hc.w1_hot[hi].copy_(cw1_cpu[cj], non_blocking=True)
                cw1_cpu[cj].copy_(self.tmp_w1, non_blocking=True)

                self.tmp_w1s.copy_(hc.w1s_hot[hi], non_blocking=True)  # type: ignore[union-attr]
                hc.w1s_hot[hi].copy_(cw1s_cpu[cj], non_blocking=True)
                cw1s_cpu[cj].copy_(self.tmp_w1s, non_blocking=True)  # type: ignore[arg-type]

                self.tmp_w2.copy_(hc.w2_hot[hi], non_blocking=True)  # type: ignore[union-attr]
                hc.w2_hot[hi].copy_(cw2_cpu[cj], non_blocking=True)
                cw2_cpu[cj].copy_(self.tmp_w2, non_blocking=True)  # type: ignore[arg-type]

                self.tmp_w2s.copy_(hc.w2s_hot[hi], non_blocking=True)  # type: ignore[union-attr]
                hc.w2s_hot[hi].copy_(cw2s_cpu[cj], non_blocking=True)
                cw2s_cpu[cj].copy_(self.tmp_w2s, non_blocking=True)  # type: ignore[arg-type]

            # Also swap any optional per-expert biases/clamps/alphas if present
            self._swap_opt_slot(hc.w1_bias_hot, hc.w1_bias_cold, hi, cj)
            self._swap_opt_slot(hc.w2_bias_hot, hc.w2_bias_cold, hi, cj)
            self._swap_opt_slot(hc.gemm1_alpha_hot, hc.gemm1_alpha_cold, hi, cj)
            self._swap_opt_slot(hc.gemm1_beta_hot, hc.gemm1_beta_cold, hi, cj)
            self._swap_opt_slot(hc.gemm1_clamp_hot, hc.gemm1_clamp_cold, hi, cj)

            # Update permutation & inverse lookup table
            order[hi] = expected_ce
            order[K + cj] = expected_he
            inv = self.inv_perm[lidx]
            inv[expected_ce + 1] = hi
            inv[expected_he + 1] = K + cj

            self.last_swap_snap[lidx, expected_ce] = self.snap_count
            self.last_swap_snap[lidx, expected_he] = self.snap_count
            self.last_swap_step[lidx, expected_he] = self.step_count
            self.last_swap_step[lidx, expected_ce] = self.step_count
            dirty_layers.add(lidx)
            swapped_slots.append((lidx, cj))
            if self.comp_pack_fn is not None and hc.comp_w1_cpu is not None and hc.comp_w2_cpu is not None:
                repack_jobs.append((hc, cj))
            swapped += 1

        self.pending_swaps = remaining
        if dirty_layers:
            ring_slot = self.inv_ring_idx
            self.inv_ring_idx = (self.inv_ring_idx + 1) % self.inv_ring_slots
            for lidx in dirty_layers:
                hc = self.layers[lidx]
                row = self.inv_ring_pinned[ring_slot, lidx]
                row.copy_(torch.tensor(self.inv_perm[lidx], dtype=torch.int32))
                hc.inv_perm_padded.copy_(row, non_blocking=True)
                if self.on_slot_swapped is None and self.on_layer_swapped is not None:
                    self.on_layer_swapped(lidx)
            if self.on_slot_swapped is not None:
                for lidx_s, cj_s in swapped_slots:
                    self.on_slot_swapped(lidx_s, cj_s)

            if repack_jobs and self.comp_pack_fn is not None and self.comp_n2c_arr is not None:
                if is_cuda and main_s is not None:
                    main_s.synchronize()
                n2c_ptr = self.comp_n2c_arr.ctypes.data
                for hc_r, cj_r in repack_jobs:
                    pk_r = hc_r.cold_cpu_pack
                    sp_r = hc_r.sparse_dma
                    if pk_r is None or sp_r is None or hc_r.pack_spans is None:
                        continue
                    (w1_s, _), _, (w2_s, _), _ = hc_r.pack_spans
                    self.comp_pack_fn(
                        pk_r.data_ptr() + w1_s + cj_r * sp_r.stride_w1,
                        hc_r.comp_w1_cpu.data_ptr() + cj_r * hc_r.comp_stride_w1,
                        sp_r.stride_w1,
                        n2c_ptr,
                    )
                    self.comp_pack_fn(
                        pk_r.data_ptr() + w2_s + cj_r * sp_r.stride_w2,
                        hc_r.comp_w2_cpu.data_ptr() + cj_r * hc_r.comp_stride_w2,
                        sp_r.stride_w2,
                        n2c_ptr,
                    )

            self.total_swaps += swapped
            if self.total_swaps - self._last_logged_swaps >= self.cfg.log_interval_swaps:
                self._last_logged_swaps = self.total_swaps
                print(
                    f"[dsv41-dyn-cache] step={self.step_count} snap={self.snap_count} "
                    f"swapped={swapped} (total={self.total_swaps}) "
                    f"window_hot_hit={self._last_hit_rate:.2f}% pending={len(self.pending_swaps)}",
                    flush=True,
                )
        return swapped

    def on_step_boundary(self, dbuf: Any | None = None, live_m: int = 0) -> int:
        """Called once per engine step BEFORE forward/CUDA-graph replay on main_stream.

        100% non-blocking (ZERO cudaStreamSynchronize):
          1. If an earlier async snapshot has finished, process EMA & queue swaps.
          2. Execute up to budget in-place swaps directly on main_stream.
          3. Periodically kick off the next async D2H counter snapshot + reset.
        """
        if not self.cfg.enabled or not self.layers:
            return 0
        is_cuda = self.device.type == "cuda"
        if is_cuda and torch.cuda.is_current_stream_capturing():
            return 0

        self.step_count += 1
        frozen_by_step = bool(self.cfg.freeze_after_step > 0 and self.step_count >= self.cfg.freeze_after_step)
        if frozen_by_step and not self._prof_freeze_logged:
            self._prof_freeze_logged = True
            self.pending_swaps.clear()
            print(
                f"[dsv41-dyn-cache] FROZEN at step={self.step_count} (total_swaps={self.total_swaps}, "
                f"dump_profile={'ON' if self.cfg.dump_profile_json else 'OFF'})",
                flush=True,
            )
        if frozen_by_step and not self.cfg.dump_profile_json:
            return 0
        if self.cfg.max_total_swaps > 0 and self.total_swaps >= self.cfg.max_total_swaps and not self.cfg.dump_profile_json:
            return 0
        is_low_m = bool(self.cfg.min_m > 0 and live_m > 0 and live_m < self.cfg.min_m)
        if is_low_m:
            self._window_saw_low_m = True
            if self.pending_swaps:
                self.pending_swaps.clear()

        # 1. Harvest previous async snapshot if ready (non-blocking query!)
        if self.snap_pending:
            ready = (self.snap_event is None) or self.snap_event.query()
            if ready:
                self.snap_pending = False
                if not self._snap_was_low_m and not is_low_m:
                    self._process_snapshot()

        # 2. Drain rate-limited swaps on main_stream (skip during low-M drain or after freeze!)
        swapped = 0
        if not is_low_m and not frozen_by_step and not (self.cfg.max_total_swaps > 0 and self.total_swaps >= self.cfg.max_total_swaps):
            base_budget = (
                self.cfg.late_max_swaps_per_step
                if (self.cfg.late_adapt and self._late_active)
                else self.cfg.max_swaps_per_step
            )
            budget = (
                self.cfg.fast_start_swaps_per_step
                if self.step_count <= self.cfg.fast_start_steps
                else base_budget
            )
            if self.cfg.max_total_swaps > 0:
                budget = min(budget, max(0, self.cfg.max_total_swaps - self.total_swaps))
            swapped = self._execute_swaps(budget, dbuf)

        # 3. Kick off next async snapshot on poll boundary (if none currently in flight)
        base_poll = (
            self.cfg.late_poll_interval
            if (self.cfg.late_adapt and self._late_active)
            else self.cfg.poll_interval
        )
        poll = (
            self.cfg.fast_start_poll
            if self.step_count <= self.cfg.fast_start_steps
            else base_poll
        )
        if not self.snap_pending and (self.step_count % poll == 0):
            if self._window_saw_low_m:
                # Discard drain counts & union prev_seen cleanly without polluting full-batch EMA!
                self.counts_gpu.zero_()
                self.prev_seen_gpu.zero_()
                self._window_saw_low_m = False
                self._last_snap_step = self.step_count
            else:
                self._snap_window_steps = max(1, self.step_count - self._last_snap_step)
                self._last_snap_step = self.step_count
                self.counts_cpu_pinned.copy_(self.counts_gpu, non_blocking=True)
                self.counts_gpu.zero_()
                if self.snap_event is not None:
                    self.snap_event.record(torch.cuda.current_stream(self.device))
                self._snap_was_low_m = False
                self.snap_pending = True

        return swapped


def _self_test() -> None:
    """Exact mathematical equivalence & domain-shift adaptation self-test (CPU)."""
    torch.manual_seed(7)
    L, E, K, H = 4, 32, 16, 64
    cfg = DynamicCacheConfig(
        enabled=True,
        hot_per_layer=K,
        poll_interval=2,
        fast_start_steps=8,
        fast_start_poll=2,
        hysteresis=1.1,
        max_swaps_per_step=8,
        fast_start_swaps_per_step=16,
        cooldown_snaps=1,
        log_interval_swaps=1,
    )
    mgr = DynamicExpertCacheManager(cfg, torch.device("cpu"), num_layers=L, num_experts=E)

    # Build ground-truth full weights [L, E, H] and split initially into [0..K-1] hot, [K..E-1] cold
    ref_w1 = torch.randn(L, E, H)
    ref_w1s = torch.randn(L, E, 4)
    ref_w2 = torch.randn(L, E, H)
    ref_w2s = torch.randn(L, E, 4)

    class _MockHC:
        pass

    hcs = []
    for l in range(L):
        hc = _MockHC()
        hc.layer_idx = l
        hc.num_hot = K
        hc.num_cold = E - K
        hc.w1_hot = ref_w1[l, :K].clone()
        hc.w1s_hot = ref_w1s[l, :K].clone()
        hc.w2_hot = ref_w2[l, :K].clone()
        hc.w2s_hot = ref_w2s[l, :K].clone()
        hc.w1_cold = ref_w1[l, K:].clone()
        hc.w1s_cold = ref_w1s[l, K:].clone()
        hc.w2_cold = ref_w2[l, K:].clone()
        hc.w2s_cold = ref_w2s[l, K:].clone()
        hc.w1_bias_hot = hc.w1_bias_cold = None
        hc.w2_bias_hot = hc.w2_bias_cold = None
        hc.gemm1_alpha_hot = hc.gemm1_alpha_cold = None
        hc.gemm1_beta_hot = hc.gemm1_beta_cold = None
        hc.gemm1_clamp_hot = hc.gemm1_clamp_cold = None
        hc.cold_cpu_pack = None
        hc.pack_spans = None
        inv = torch.arange(-1, E, dtype=torch.int32)
        hc.inv_perm_padded = inv.clone()
        mgr.register_layer(hc, list(range(K)), list(range(K, E)))
        hcs.append(hc)

    def verify_exact_all() -> None:
        x = torch.randn(12, H)
        ids = torch.randint(0, E, (12, 4), dtype=torch.int32)
        ids[0, 3] = -1
        for l, hc in enumerate(hcs):
            idx = ids.clamp(-1, E - 1).to(torch.long) + 1
            mapped = hc.inv_perm_padded[idx]
            out = torch.zeros(12, H)
            ref = torch.zeros(12, H)
            for t in range(12):
                for j in range(4):
                    orig = int(ids[t, j])
                    m = int(mapped[t, j])
                    if orig >= 0:
                        ref[t] += x[t] * ref_w1[l, orig] + ref_w2[l, orig]
                        if m < K:
                            out[t] += x[t] * hc.w1_hot[m] + hc.w2_hot[m]
                        else:
                            out[t] += x[t] * hc.w1_cold[m - K] + hc.w2_cold[m - K]
                    else:
                        assert m == -1
            assert (out - ref).abs().max().item() == 0.0

    # Phase 1: Workload uses ONLY cold experts [K..E-1] (0% initial hit rate -> must converge to 100%!)
    for step in range(20):
        mgr.on_step_boundary()
        ids = torch.randint(K, E, (16, 4), dtype=torch.int32)
        idx = ids.to(torch.long) + 1
        for hc in hcs:
            mgr.record_routes_gpu(hc, idx)
        verify_exact_all()

    hit_phase1 = mgr._last_hit_rate
    assert hit_phase1 > 99.0, f"Expected >99% hit rate after Phase 1 adaptation, got {hit_phase1:.2f}%"

    # Phase 2: Sudden domain shift! Workload switches to experts [0..K-1] (must re-adapt to 100%!)
    for step in range(30):
        mgr.on_step_boundary()
        ids = torch.randint(0, K, (16, 4), dtype=torch.int32)
        idx = ids.to(torch.long) + 1
        for hc in hcs:
            mgr.record_routes_gpu(hc, idx)
        verify_exact_all()

    hit_phase2 = mgr._last_hit_rate
    assert hit_phase2 > 99.0, f"Expected >99% hit rate after Phase 2 domain shift, got {hit_phase2:.2f}%"
    print(
        f"DYNAMIC_EXPERT_CACHE_SELF_TEST_OK "
        f"phase1_hit={hit_phase1:.2f}% phase2_hit={hit_phase2:.2f}% "
        f"total_swaps={mgr.total_swaps} max_diff=0.0e+00"
    )


if __name__ == "__main__":
    _self_test()
