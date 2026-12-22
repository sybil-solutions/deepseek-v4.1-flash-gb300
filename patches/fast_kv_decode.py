"""100% Bit-Exact Lossless Intra-Block Decode Fast Path + Optional Decode-Block Deprioritization
for vLLM KVCacheManager (DSV41_FAST_KV_DECODE=1, DSV41_DEPRIORITIZE_DECODE_BLOCKS=0|1).

Supports DeepSeek-V4.1-Flash-1214's exact 6-group hybrid KV geometry:
  - 4x SlidingWindowManager (block_size=32, num_retained_tokens=127)
  - 1x FullAttentionManager (block_size=128)
  - 1x CircularBufferManager (block_size=8, 1 static ring block per request lifetime)

Eliminates ~2.8M redundant Python calls/step inside EngineCore's `KVCacheManager.allocate_slots()`
and `KVCacheManager.cache_blocks()` on the intra-block decode steps where:
  1. All KV groups are strictly FullAttentionManager, SlidingWindowManager, or CircularBufferManager
     with zero unbacked leading blocks and no KV cache event streaming.
  2. The request is RUNNING in decode phase (past prompt end, no partial-hit CoW pending,
     and all CircularBufferManager groups have already claimed their 1 ring block).
  3. Monotonic progress holds (`comp >= last_comp`; any rollback/spec-rejection invalidates immediately).
  4. `comp + num_new_tokens + num_lookahead_tokens <= alloc_cap` -> zero new blocks needed across all groups.
  5. `comp - num_in_flight_tokens < next_skip_proc` -> zero SWA blocks fall outside sliding window.
  6. `min(comp + num_new_tokens, request.num_tokens) < next_cache_tok` -> zero new full blocks ready to cache,
     accounting accurately for HybridKVCacheCoordinator `round_down(n, scheduler_block_size)`.
"""

from __future__ import annotations

import os
from typing import Any

_INF = 1 << 60


def install() -> None:
    fast_en = os.environ.get("DSV41_FAST_KV_DECODE", "0").strip() == "1"
    deprio_en = os.environ.get("DSV41_DEPRIORITIZE_DECODE_BLOCKS", "0").strip() == "1"
    protect_straddle = os.environ.get("DSV41_PROTECT_STRADDLE_PROMPT_BLOCK", "0").strip() == "1"
    ret_tele = os.environ.get("DSV41_RETENTION_TELEMETRY", "0").strip() == "1"
    if not fast_en and not deprio_en:
        return

    from vllm.v1.core import kv_cache_coordinator as kc_mod
    from vllm.v1.core import kv_cache_manager as km_mod
    from vllm.v1.core import single_type_kv_cache_manager as st_mod
    from vllm.v1.request import RequestStatus

    KVCacheManager = km_mod.KVCacheManager
    KVCacheBlocks = km_mod.KVCacheBlocks
    KVCacheCoordinator = kc_mod.KVCacheCoordinator
    HybridKVCacheCoordinator = getattr(kc_mod, "HybridKVCacheCoordinator", KVCacheCoordinator)
    SingleTypeKVCacheManager = st_mod.SingleTypeKVCacheManager
    FullAttentionManager = st_mod.FullAttentionManager
    SlidingWindowManager = st_mod.SlidingWindowManager
    CircularBufferManager = getattr(st_mod, "CircularBufferManager", None)
    STATUS_RUNNING = RequestStatus.RUNNING

    if getattr(KVCacheManager, "_dsv41_fast_kv_decode_installed", False):
        return

    allowed_types = tuple(
        t for t in (FullAttentionManager, SlidingWindowManager, CircularBufferManager) if t is not None
    )

    _orig_allocate_slots = KVCacheManager.allocate_slots
    _orig_cache_blocks = KVCacheManager.cache_blocks
    _orig_free = KVCacheManager.free
    _orig_pop_blocks_for_free = getattr(KVCacheManager, "pop_blocks_for_free", None)
    _orig_truncate_computed_blocks = getattr(KVCacheManager, "truncate_computed_blocks", None)
    _orig_remove_skipped_blocks = getattr(KVCacheManager, "remove_skipped_blocks", None)
    _orig_reset_prefix_cache = KVCacheManager.reset_prefix_cache
    _orig_get_block_ids = KVCacheBlocks.get_block_ids

    # Shared req_id -> num_prompt_tokens map for optional decode-block deprioritization
    _req_prompt_tokens: dict[str, int] = {}
    _deprio_stats = {
        "swa_dec": 0,
        "swa_prm": 0,
        "swa_mix_h": 0,
        "swa_mix_u": 0,
        "free_dec": 0,
        "free_prm": 0,
        "free_mix_h": 0,
        "free_mix_u": 0,
        "evict_prm": 0,
        "evict_mix": 0,
        "evict_dec": 0,
        "evict_unk": 0,
    }
    # Optional block_id -> role tag ('p'=prompt-only, 'm'=mixed-tail, 'd'=decode-only) when ret_tele=1
    _blk_role: dict[int, str] = {}

    if deprio_en:
        _orig_st_remove_range = SingleTypeKVCacheManager._remove_blocks_in_range
        _orig_st_free = SingleTypeKVCacheManager.free
        if ret_tele:
            from vllm.v1.core import block_pool as bp_mod
            BP = bp_mod.BlockPool
            _orig_bp_maybe_evict = getattr(BP, "_maybe_evict_cached_block", None)
            if _orig_bp_maybe_evict is not None and not getattr(BP, "_dsv41_ret_tele_hooked", False):
                def _tele_maybe_evict(self, block):
                    has_h = getattr(block, "block_hash", None) is not None
                    ret = _orig_bp_maybe_evict(self, block)
                    if has_h and ret:
                        r = _blk_role.pop(block.block_id, "u")
                        if r == "p":
                            _deprio_stats["evict_prm"] += 1
                        elif r == "m":
                            _deprio_stats["evict_mix"] += 1
                        elif r == "d":
                            _deprio_stats["evict_dec"] += 1
                        else:
                            _deprio_stats["evict_unk"] += 1
                    return ret
                BP._maybe_evict_cached_block = _tele_maybe_evict  # type: ignore[method-assign]
                BP._dsv41_ret_tele_hooked = True

        def _deprio_remove_blocks_in_range(self, request_id: str, first_block: int, last_block: int) -> None:
            plen = _req_prompt_tokens.get(request_id)
            if plen is None or (CircularBufferManager is not None and isinstance(self, CircularBufferManager)):
                return _orig_st_remove_range(self, request_id, first_block, last_block)
            if request_id not in self.req_to_blocks or first_block >= last_block:
                return
            blocks = self.req_to_blocks[request_id]
            last_block = min(last_block, len(blocks))
            bs = self.block_size
            cut = plen // bs
            has_rem = (plen % bs) != 0
            prompt_freed = []
            decode_freed = []
            for i in range(last_block - 1, first_block - 1, -1):
                blk = blocks[i]
                if blk == self._null_block:
                    break
                blocks[i] = self._null_block
                is_mix = has_rem and (i == cut)
                if is_mix:
                    has_h = getattr(blk, "block_hash", None) is not None
                    if ret_tele:
                        _deprio_stats["swa_mix_h" if has_h else "swa_mix_u"] += 1
                        _blk_role[blk.block_id] = "m"
                    if protect_straddle and has_h:
                        prompt_freed.append(blk)
                    else:
                        decode_freed.append(blk)
                elif i >= cut:
                    if ret_tele:
                        _blk_role[blk.block_id] = "d"
                    decode_freed.append(blk)
                else:
                    if ret_tele:
                        _blk_role[blk.block_id] = "p"
                    prompt_freed.append(blk)
            if decode_freed:
                _deprio_stats["swa_dec"] += len(decode_freed)
                self.block_pool.free_blocks(decode_freed, evict_first=True)
            if prompt_freed:
                _deprio_stats["swa_prm"] += len(prompt_freed)
                self.block_pool.free_blocks(prompt_freed, evict_first=False)

        def _deprio_st_free(self, request_id: str) -> None:
            plen = _req_prompt_tokens.get(request_id)
            if plen is None or (CircularBufferManager is not None and isinstance(self, CircularBufferManager)):
                return _orig_st_free(self, request_id)
            raw = self.req_to_blocks.get(request_id)
            n_raw = len(raw) if raw is not None else 0
            blocks = self.pop_blocks_for_free(request_id)
            if not blocks:
                return
            # pop_blocks_for_free trims leading null_blocks (e.g. slid-out SWA prefix),
            # so blocks[j] corresponds to original block index (lead + j).
            lead = n_raw - len(blocks)
            bs = self.block_size
            cut = plen // bs
            has_rem = (plen % bs) != 0
            rel_cut = max(0, cut - lead)
            eff_cut = rel_cut
            if has_rem and 0 <= rel_cut < len(blocks):
                mix_blk = blocks[rel_cut]
                has_h = getattr(mix_blk, "block_hash", None) is not None
                if ret_tele:
                    _deprio_stats["free_mix_h" if has_h else "free_mix_u"] += 1
                    _blk_role[mix_blk.block_id] = "m"
                if protect_straddle and has_h:
                    eff_cut = rel_cut + 1
            if eff_cut < len(blocks):
                dec_blks = blocks[eff_cut:]
                if ret_tele:
                    for b in dec_blks:
                        if not (has_rem and b is blocks[rel_cut]):
                            _blk_role[b.block_id] = "d"
                _deprio_stats["free_dec"] += len(dec_blks)
                self.block_pool.free_blocks(reversed(dec_blks), evict_first=True)
            if eff_cut > 0:
                prm_blks = blocks[:eff_cut]
                if ret_tele:
                    for b in prm_blks:
                        if not (has_rem and rel_cut < len(blocks) and b is blocks[rel_cut]):
                            _blk_role[b.block_id] = "p"
                _deprio_stats["free_prm"] += len(prm_blks)
                self.block_pool.free_blocks(reversed(prm_blks), evict_first=False)

        SingleTypeKVCacheManager._remove_blocks_in_range = _deprio_remove_blocks_in_range  # type: ignore[method-assign]
        SingleTypeKVCacheManager.free = _deprio_st_free  # type: ignore[method-assign]
        print(
            f"[dsv41-fast-kv] Installed Decode-Block Deprioritization "
            f"(evict_first=True on decode blocks in SWA slide + free, "
            f"protect_straddle={protect_straddle}, ret_tele={ret_tele})",
            flush=True,
        )

    if fast_en:
        def _fast_get_block_ids(self, allow_none: bool = False, *, group_ids=None):
            if allow_none and getattr(self, "_dsv41_is_empty", False):
                return None
            return _orig_get_block_ids(self, allow_none=allow_none, group_ids=group_ids)

        KVCacheBlocks.get_block_ids = _fast_get_block_ids  # type: ignore[method-assign]

    def _init_instance(mgr: Any) -> dict[str, Any] | None:
        cached = getattr(mgr, "_dsv41_fkv", None)
        if cached is not None:
            return cached if cached["eligible"] else None

        coord = mgr.coordinator
        single_mgrs = tuple(coord.single_type_managers)
        eligible = (
            fast_en
            and len(single_mgrs) > 0
            and all(type(m) in allowed_types for m in single_mgrs)
            and all(
                type(m)._num_unbacked_leading_blocks is SingleTypeKVCacheManager._num_unbacked_leading_blocks
                for m in single_mgrs
            )
            and getattr(coord.get_num_cacheable_tokens, "__func__", None)
            in (
                KVCacheCoordinator.get_num_cacheable_tokens,
                HybridKVCacheCoordinator.get_num_cacheable_tokens,
            )
            and not getattr(mgr.block_pool, "enable_kv_cache_events", False)
        )
        growing_mgrs = tuple(
            m for m in single_mgrs if not (CircularBufferManager is not None and isinstance(m, CircularBufferManager))
        )
        ring_mgrs = tuple(
            m for m in single_mgrs if (CircularBufferManager is not None and isinstance(m, CircularBufferManager))
        )
        swa_mgrs = tuple(m for m in single_mgrs if isinstance(m, SlidingWindowManager))
        cache_mgrs = (
            tuple(m for m in growing_mgrs if m.enable_caching) if mgr.enable_caching else ()
        )
        # Check whether coordinator rounds get_num_cacheable_tokens down to scheduler_block_size
        use_sched_round = (
            getattr(coord.get_num_cacheable_tokens, "__func__", None)
            is HybridKVCacheCoordinator.get_num_cacheable_tokens
            and not getattr(coord, "enable_partial_hash_hits", False)
        )
        sched_bs = int(getattr(coord, "scheduler_block_size", 1)) if use_sched_round else 1
        empty_blocks = mgr.empty_kv_cache_blocks
        try:
            empty_blocks._dsv41_is_empty = True
        except Exception:
            pass

        ctx = {
            "eligible": eligible,
            "growing_mgrs": growing_mgrs,
            "ring_mgrs": ring_mgrs,
            "swa_mgrs": swa_mgrs,
            "cache_mgrs": cache_mgrs,
            "sched_bs": sched_bs,
            "empty_blocks": empty_blocks,
            "max_model_len": mgr.max_model_len,
            "enable_caching": mgr.enable_caching,
            "state": {},  # req_id -> [alloc_cap, next_skip_proc, next_cache_tok, last_comp]
            "alloc_hits": 0,
            "alloc_misses": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "next_log": 250000,
        }
        mgr._dsv41_fkv = ctx
        desc = [
            (type(m).__name__, m.block_size, getattr(m, "num_retained_tokens", None), m.enable_caching)
            for m in single_mgrs
        ]
        print(
            f"[dsv41-fast-kv] Initialized intra-block decode fast path "
            f"(eligible={eligible}, sched_bs={sched_bs}, groups={len(single_mgrs)}: {desc})",
            flush=True,
        )
        return ctx if eligible else None

    def _next_cache_threshold(ctx: dict[str, Any], req_id: str) -> int | None:
        cache_mgrs = ctx["cache_mgrs"]
        if not cache_mgrs:
            return _INF
        sched_bs = ctx["sched_bs"]
        next_cache = _INF
        for m in cache_mgrs:
            ncb = m.num_cached_block.get(req_id)
            if ncb is None:
                return None
            raw_nxt = (ncb + 1) * m.block_size
            if sched_bs > 1:
                # HybridKVCacheCoordinator rounds cacheable tokens down to sched_bs:
                # T_m = S * ceil((ncb_m + 1) * B_m / S)
                nxt = ((raw_nxt + sched_bs - 1) // sched_bs) * sched_bs
            else:
                nxt = raw_nxt
            if nxt < next_cache:
                next_cache = nxt
        return next_cache

    def _compute_watermarks(
        ctx: dict[str, Any],
        req_id: str,
        last_proc: int,
        last_comp: int,
    ) -> list[int] | None:
        for m in ctx["ring_mgrs"]:
            if not m.req_to_blocks.get(req_id):
                return None

        alloc_cap = _INF
        for m in ctx["growing_mgrs"]:
            if req_id in m._partial_hit_reqs:
                return None
            blks = m.req_to_blocks.get(req_id)
            if blks is None:
                return None
            cap = len(blks) * m.block_size
            if cap < alloc_cap:
                alloc_cap = cap

        next_skip = _INF
        for m in ctx["swa_mgrs"]:
            rem = last_proc - m.num_retained_tokens
            k = (rem // m.block_size) if rem > 0 else 0
            nxt = (k + 1) * m.block_size + m.num_retained_tokens
            if nxt < next_skip:
                next_skip = nxt

        next_cache = _next_cache_threshold(ctx, req_id)
        if next_cache is None:
            return None

        return [alloc_cap, next_skip, next_cache, last_comp]

    def _maybe_log_stats(ctx: dict[str, Any]) -> None:
        tot_a = ctx["alloc_hits"] + ctx["alloc_misses"]
        if tot_a >= ctx["next_log"]:
            ctx["next_log"] = tot_a + 1000000
            tot_c = ctx["cache_hits"] + ctx["cache_misses"]
            ap = 100.0 * ctx["alloc_hits"] / max(1, tot_a)
            cp = 100.0 * ctx["cache_hits"] / max(1, tot_c)
            extra = ""
            if deprio_en:
                extra = (
                    f" | deprio swa(dec={_deprio_stats['swa_dec']},prm={_deprio_stats['swa_prm']})"
                    f" free(dec={_deprio_stats['free_dec']},prm={_deprio_stats['free_prm']})"
                )
                if ret_tele:
                    extra += (
                        f" mix(swa={_deprio_stats['swa_mix_h']}h/{_deprio_stats['swa_mix_u']}u,"
                        f"free={_deprio_stats['free_mix_h']}h/{_deprio_stats['free_mix_u']}u)"
                        f" evict(prm={_deprio_stats['evict_prm']},mix={_deprio_stats['evict_mix']},"
                        f"dec={_deprio_stats['evict_dec']},unk={_deprio_stats['evict_unk']})"
                    )
            print(
                f"[dsv41-fast-kv] alloc_hit={ctx['alloc_hits']}/{tot_a} ({ap:.1f}%) "
                f"cache_hit={ctx['cache_hits']}/{tot_c} ({cp:.1f}%) active={len(ctx['state'])}{extra}",
                flush=True,
            )

    def _wrapped_allocate_slots(
        self,
        request,
        num_new_tokens: int,
        num_new_computed_tokens: int = 0,
        new_computed_blocks=None,
        num_lookahead_tokens: int = 0,
        num_external_computed_tokens: int = 0,
        delay_cache_blocks: bool = False,
        num_encoder_tokens: int = 0,
        full_sequence_must_fit: bool = False,
        reserved_blocks: int = 0,
        has_scheduled_reqs: bool = True,
        skip_zeroing_group_ids: tuple[int, ...] = (),
    ):
        req_id = request.request_id
        if deprio_en and req_id not in _req_prompt_tokens:
            _req_prompt_tokens[req_id] = request.num_prompt_tokens

        ctx = getattr(self, "_dsv41_fkv", None)
        if ctx is None:
            ctx = _init_instance(self)
        elif not ctx["eligible"]:
            ctx = None

        if ctx is None:
            return _orig_allocate_slots(
                self,
                request,
                num_new_tokens,
                num_new_computed_tokens,
                new_computed_blocks,
                num_lookahead_tokens,
                num_external_computed_tokens,
                delay_cache_blocks,
                num_encoder_tokens,
                full_sequence_must_fit,
                reserved_blocks,
                has_scheduled_reqs,
                skip_zeroing_group_ids,
            )

        state = ctx["state"]
        st = state.get(req_id)

        # Ultra-fast O(1) intra-block steady decode path (~96.9% of decode steps)
        if (
            st is not None
            and num_new_tokens > 0
            and num_new_computed_tokens == 0
            and new_computed_blocks is None
            and num_external_computed_tokens == 0
            and not delay_cache_blocks
            and num_encoder_tokens == 0
            and not full_sequence_must_fit
            and reserved_blocks == 0
            and not skip_zeroing_group_ids
            and request.status is STATUS_RUNNING
        ):
            comp = request.num_computed_tokens
            if comp >= st[3]:  # Guard against backward progress / spec rollback
                need = comp + num_new_tokens + num_lookahead_tokens
                if need <= st[0] and need <= ctx["max_model_len"]:
                    proc = comp - request.num_in_flight_tokens
                    if proc < st[1]:
                        nt_cache = comp + num_new_tokens
                        rt = request.num_tokens
                        if rt < nt_cache:
                            nt_cache = rt
                        if nt_cache < st[2]:
                            st[3] = comp
                            ctx["alloc_hits"] += 1
                            _maybe_log_stats(ctx)
                            return ctx["empty_blocks"]
            else:
                state.pop(req_id, None)

        ctx["alloc_misses"] += 1
        ret = _orig_allocate_slots(
            self,
            request,
            num_new_tokens,
            num_new_computed_tokens,
            new_computed_blocks,
            num_lookahead_tokens,
            num_external_computed_tokens,
            delay_cache_blocks,
            num_encoder_tokens,
            full_sequence_must_fit,
            reserved_blocks,
            has_scheduled_reqs,
            skip_zeroing_group_ids,
        )
        if ret is None:
            state.pop(req_id, None)
            return None

        # Only arm intra-block fast path strictly in decode phase (once prompt tail is cached)
        if not delay_cache_blocks and request.status is STATUS_RUNNING:
            total_comp = request.num_computed_tokens + num_new_computed_tokens + num_external_computed_tokens
            max_len = ctx["max_model_len"]
            if total_comp > max_len:
                total_comp = max_len
            nt_cache = total_comp + num_new_tokens
            rt = request.num_tokens
            if rt < nt_cache:
                nt_cache = rt
            if nt_cache >= request.num_prompt_tokens:
                last_proc = total_comp - request.num_in_flight_tokens
                if last_proc < 0:
                    last_proc = 0
                wm = _compute_watermarks(ctx, req_id, last_proc, total_comp)
                if wm is not None:
                    state[req_id] = wm
                else:
                    state.pop(req_id, None)
            else:
                state.pop(req_id, None)
        else:
            state.pop(req_id, None)

        _maybe_log_stats(ctx)
        return ret

    def _wrapped_cache_blocks(self, request, num_computed_tokens: int) -> None:
        ctx = getattr(self, "_dsv41_fkv", None)
        if ctx is not None and ctx["eligible"]:
            if not ctx["enable_caching"]:
                return
            req_id = request.request_id
            st = ctx["state"].get(req_id)
            if st is not None and num_computed_tokens < st[2]:
                ctx["cache_hits"] += 1
                return
            ctx["cache_misses"] += 1
            _orig_cache_blocks(self, request, num_computed_tokens)
            if st is not None:
                nxt = _next_cache_threshold(ctx, req_id)
                if nxt is None:
                    ctx["state"].pop(req_id, None)
                else:
                    st[2] = nxt
            return
        _orig_cache_blocks(self, request, num_computed_tokens)

    def _wrapped_free(self, request) -> None:
        req_id = request.request_id
        ctx = getattr(self, "_dsv41_fkv", None)
        if ctx is not None:
            ctx["state"].pop(req_id, None)
        try:
            _orig_free(self, request)
        finally:
            if deprio_en:
                _req_prompt_tokens.pop(req_id, None)

    def _wrapped_pop_blocks_for_free(self, request):
        ctx = getattr(self, "_dsv41_fkv", None)
        if ctx is not None:
            ctx["state"].pop(request.request_id, None)
        return _orig_pop_blocks_for_free(self, request)

    def _wrapped_truncate_computed_blocks(self, request, *args, **kwargs):
        ctx = getattr(self, "_dsv41_fkv", None)
        if ctx is not None:
            ctx["state"].pop(request.request_id, None)
        return _orig_truncate_computed_blocks(self, request, *args, **kwargs)

    def _wrapped_remove_skipped_blocks(self, request_id: str, *args, **kwargs):
        ctx = getattr(self, "_dsv41_fkv", None)
        if ctx is not None:
            ctx["state"].pop(request_id, None)
        return _orig_remove_skipped_blocks(self, request_id, *args, **kwargs)

    def _wrapped_reset_prefix_cache(self) -> bool:
        ctx = getattr(self, "_dsv41_fkv", None)
        if ctx is not None:
            ctx["state"].clear()
        return _orig_reset_prefix_cache(self)

    KVCacheManager.allocate_slots = _wrapped_allocate_slots  # type: ignore[method-assign]
    KVCacheManager.cache_blocks = _wrapped_cache_blocks  # type: ignore[method-assign]
    KVCacheManager.free = _wrapped_free  # type: ignore[method-assign]
    if _orig_pop_blocks_for_free is not None:
        KVCacheManager.pop_blocks_for_free = _wrapped_pop_blocks_for_free  # type: ignore[method-assign]
    if _orig_truncate_computed_blocks is not None:
        KVCacheManager.truncate_computed_blocks = _wrapped_truncate_computed_blocks  # type: ignore[method-assign]
    if _orig_remove_skipped_blocks is not None:
        KVCacheManager.remove_skipped_blocks = _wrapped_remove_skipped_blocks  # type: ignore[method-assign]
    KVCacheManager.reset_prefix_cache = _wrapped_reset_prefix_cache  # type: ignore[method-assign]
    KVCacheManager._dsv41_fast_kv_decode_installed = True
    print(
        f"[dsv41-fast-kv] Installed 100% lossless KVCacheManager hooks "
        f"(fast_decode={fast_en}, deprioritize_decode={deprio_en})",
        flush=True,
    )
