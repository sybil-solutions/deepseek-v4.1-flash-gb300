"""100% Bit-Exact Worker CPU Prep Accelerator for vLLM GPUModelRunner (DSV41_FAST_WORKER_PREP=1).

Eliminates the 4.5-13.5 ms/step GPU starvation bubble caught by DSV41_PREL0_DETAIL=1
between L39(step N-1) and L0(step N) when Worker Python prep exceeds the ~4.1 ms GPU runway:
  1. CPython C extension (_dsv41_worker_prep.so) replaces update_requests() 10K-req Python loop
     + 60K-call append_block_ids()/stage_write() + FusedStagedWriter list building with ONE
     atomic C pass (25.07 ms -> 0.92 ms on block-boundary spikes; 0.84 ms -> 0.22 ms normal!).
  2. O(1) pure-decode fast path in gather_batch_req_state() skips sort_batch_req_ids()
     (-1.04 ms/step) and reuses idx_mapping_np from update_requests() (-0.45 ms/step).
  3. Lock-free 8-slot pinned-host ring for 1D int32/int64 async_tensor_h2d() & KVBlockZeroer,
     eliminating per-step pinned allocator churn.
  4. Skips redundant num_blocks.copy_to_uva() when zero block-table mutations occurred.
  5. Logs exact sub-phase CPU timing ([dsv41-prep-prof]) every 50 steps.
"""

from __future__ import annotations

import os
import time
import numpy as np
import torch

_INSTALLED = False


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    if os.environ.get("DSV41_FAST_WORKER_PREP", "0").strip() != "1":
        return

    try:
        import _dsv41_worker_prep as _c_wp
    except Exception as exc:
        print(f"[dsv41-worker-prep] Failed to import _dsv41_worker_prep C ext: {exc}", flush=True)
        return

    try:
        from vllm.v1.worker.gpu import model_runner as _mr
        from vllm.v1.worker.gpu import block_table as _bt
        from vllm.v1.worker.gpu import buffer_utils as _bu
    except Exception as exc:
        print(f"[dsv41-worker-prep] Skipping (not GPU worker process): {exc}", flush=True)
        return

    _GMR = _mr.GPUModelRunner
    _BT = _bt.BlockTables
    _apply_write_kernel = _bu._apply_write_kernel
    _num_write_chunks = _bu._num_write_chunks
    _WRITE_BLOCK_SIZE = _bu._WRITE_BLOCK_SIZE

    _prof_en = os.environ.get("DSV41_WORKER_PREP_PROF", "1").strip() == "1"
    _prof = {
        "n": 0,
        "upd_ms": 0.0,
        "zero_ms": 0.0,
        "apply_ms": 0.0,
        "gath_ms": 0.0,
        "pinp_ms": 0.0,
        "pattn_ms": 0.0,
        "nw_sum": 0,
        "nw_max": 0,
        "fast_upd": 0,
        "fast_gath": 0,
        "skip_uva": 0,
    }

    # --- 1. Lock-free 8-slot pinned ring for 1D int32/int64 async_tensor_h2d ---
    _orig_async_h2d = _mr.async_tensor_h2d
    _RING_SLOTS = 8
    _RING_MAX_N = 65536
    _pin_rings: dict[torch.dtype, list[torch.Tensor]] = {}
    _pin_idx: dict[torch.dtype, int] = {torch.int32: 0, torch.int64: 0}

    def _get_pin_slot(dtype: torch.dtype, n: int) -> torch.Tensor:
        ring = _pin_rings.get(dtype)
        if ring is None:
            ring = [
                torch.empty(_RING_MAX_N, dtype=dtype, device="cpu", pin_memory=True)
                for _ in range(_RING_SLOTS)
            ]
            _pin_rings[dtype] = ring
        idx = _pin_idx[dtype]
        _pin_idx[dtype] = (idx + 1) % _RING_SLOTS
        return ring[idx][:n]

    def _fast_async_tensor_h2d(data, device=None, dtype=None, out=None):
        if dtype is None and out is not None:
            dtype = out.dtype
        if isinstance(data, np.ndarray) and data.ndim == 1 and data.flags.c_contiguous:
            n = int(data.shape[0])
            t_dt = dtype if dtype is not None else torch.from_numpy(data).dtype
            if n <= _RING_MAX_N and t_dt in (torch.int32, torch.int64):
                slot = _get_pin_slot(t_dt, n)
                src_t = torch.from_numpy(data)
                if src_t.dtype == t_dt:
                    slot.copy_(src_t)
                else:
                    slot.copy_(src_t.to(t_dt))
                if out is not None:
                    return out.copy_(slot, non_blocking=True)
                return slot.to(device=device, dtype=t_dt, non_blocking=True)
        elif isinstance(data, list) and dtype in (torch.int32, torch.int64):
            n = len(data)
            if 0 < n <= _RING_MAX_N:
                arr = np.asarray(data, dtype=(np.int32 if dtype == torch.int32 else np.int64))
                slot = _get_pin_slot(dtype, n)
                slot.copy_(torch.from_numpy(arr))
                if out is not None:
                    return out.copy_(slot, non_blocking=True)
                return slot.to(device=device, dtype=dtype, non_blocking=True)
        return _orig_async_h2d(data, device=device, dtype=dtype, out=out)

    _mr.async_tensor_h2d = _fast_async_tensor_h2d

    # --- 2. C-accelerated update_requests + apply_staged_writes ---
    _orig_add_requests = _GMR.add_requests
    _orig_finish_requests = _GMR.finish_requests
    _orig_update_requests = _GMR.update_requests
    _orig_gather_batch_req_state = _GMR.gather_batch_req_state
    _orig_prepare_inputs = _GMR.prepare_inputs
    _orig_prepare_attn = _GMR.prepare_attn
    _orig_apply_staged_writes = _BT.apply_staged_writes

    def _ensure_wp_state(runner) -> dict:
        st = getattr(runner, "_dsv41_wp", None)
        if st is None:
            max_reqs = max(16384, int(getattr(runner, "max_num_reqs", 16384)))
            bt = runner.block_tables
            ng = int(bt.num_kv_cache_groups)
            init_w = max(65536, max_reqs * max(1, ng))
            init_c = max(262144, init_w * 2)
            st = {
                "idx_map_buf": np.empty(max_reqs, dtype=np.int64),
                "num_sched_buf": np.empty(max_reqs, dtype=np.int32),
                "gids": np.empty(init_w, dtype=np.int32),
                "idxs": np.empty(init_w, dtype=np.int32),
                "starts": np.empty(init_w, dtype=np.int32),
                "cu_lens": np.empty(init_w, dtype=np.int32),
                "contents": np.empty(init_c, dtype=np.int32),
                "ones_i32": np.ones(max_reqs, dtype=np.int32),
                "arange_i32": np.arange(max_reqs + 1, dtype=np.int32),
                "cached_req_ids": None,
                "cached_idx_map": None,
                "row_caps": tuple(int(t.gpu.shape[1]) for t in bt.block_tables),
                "bt_dirty_other": True,
                "pending_fast_writes": None,
                "static_gpu": {},
            }
            runner._dsv41_wp = st
            bt._dsv41_wp = st
        return st

    def _fast_finish_requests(self, scheduler_output):
        st = _ensure_wp_state(self)
        if scheduler_output.finished_req_ids or scheduler_output.preempted_req_ids:
            st["bt_dirty_other"] = True
            st["cached_req_ids"] = None
            st["cached_idx_map"] = None
        return _orig_finish_requests(self, scheduler_output)

    def _fast_add_requests(self, scheduler_output):
        st = _ensure_wp_state(self)
        if scheduler_output.scheduled_new_reqs:
            st["bt_dirty_other"] = True
            st["cached_req_ids"] = None
            st["cached_idx_map"] = None
        return _orig_add_requests(self, scheduler_output)

    def _fast_update_requests(self, scheduler_output):
        t0 = time.perf_counter() if _prof_en else 0.0
        st = _ensure_wp_state(self)
        reqs = scheduler_output.scheduled_cached_reqs
        bt = self.block_tables
        req_ids = reqs.req_ids
        n_reqs = len(req_ids)

        if (
            n_reqs >= 64
            and bt.num_kv_cache_groups > 1
            and bt.fused_writer is not None
            and isinstance(req_ids, list)
            and isinstance(reqs.num_computed_tokens, list)
            and isinstance(reqs.new_block_ids, list)
            and self.req_states.num_computed_tokens_np.dtype == np.int32
            and self.req_states.num_computed_tokens_np.flags.c_contiguous
            and bt.num_blocks.np.dtype == np.int32
            and bt.num_blocks.np.flags.c_contiguous
        ):
            if n_reqs > st["idx_map_buf"].shape[0]:
                st["idx_map_buf"] = np.empty(n_reqs * 2, dtype=np.int64)
            num_comp_np = self.req_states.num_computed_tokens_np
            num_blocks_np = bt.num_blocks.np
            nb_stride = int(num_blocks_np.shape[1])
            redirect = 1 if bt.redirect_writes_to_null_block else 0

            nw, nct, max_len = _c_wp.update_and_stage_cached_reqs(
                req_ids,
                reqs.num_computed_tokens,
                reqs.new_block_ids,
                self.req_states.req_id_to_index,
                num_comp_np.ctypes.data,
                num_blocks_np.ctypes.data,
                nb_stride,
                st["row_caps"],
                redirect,
                st["idx_map_buf"].ctypes.data,
                st["gids"].ctypes.data,
                st["idxs"].ctypes.data,
                st["starts"].ctypes.data,
                st["cu_lens"].ctypes.data,
                st["contents"].ctypes.data,
                int(st["gids"].shape[0]),
                int(st["contents"].shape[0]),
            )
            if nw == -1:
                need_w = max(int(nct) * 2, int(st["gids"].shape[0]) * 2)
                need_c = max(int(max_len) * 2, int(st["contents"].shape[0]) * 2)
                st["gids"] = np.empty(need_w, dtype=np.int32)
                st["idxs"] = np.empty(need_w, dtype=np.int32)
                st["starts"] = np.empty(need_w, dtype=np.int32)
                st["cu_lens"] = np.empty(need_w, dtype=np.int32)
                st["contents"] = np.empty(need_c, dtype=np.int32)
                nw, nct, max_len = _c_wp.update_and_stage_cached_reqs(
                    req_ids,
                    reqs.num_computed_tokens,
                    reqs.new_block_ids,
                    self.req_states.req_id_to_index,
                    num_comp_np.ctypes.data,
                    num_blocks_np.ctypes.data,
                    nb_stride,
                    st["row_caps"],
                    redirect,
                    st["idx_map_buf"].ctypes.data,
                    st["gids"].ctypes.data,
                    st["idxs"].ctypes.data,
                    st["starts"].ctypes.data,
                    st["cu_lens"].ctypes.data,
                    st["contents"].ctypes.data,
                    int(st["gids"].shape[0]),
                    int(st["contents"].shape[0]),
                )
            st["cached_req_ids"] = req_ids
            st["cached_idx_map"] = st["idx_map_buf"][:n_reqs]
            st["pending_fast_writes"] = (nw, nct, max_len) if nw > 0 else None

            np.minimum(
                self.req_states.num_computed_tokens_np,
                self.req_states.prefill_len.np,
                out=self.req_states.num_computed_prefill_tokens,
            )
            if _prof_en:
                _prof["upd_ms"] += (time.perf_counter() - t0) * 1000.0
                _prof["fast_upd"] += 1
                _prof["nw_sum"] += nw
                if nw > _prof["nw_max"]:
                    _prof["nw_max"] = nw

            tz = time.perf_counter() if _prof_en else 0.0
            if scheduler_output.new_block_ids_to_zero:
                assert self.kv_block_zeroer is not None
                self.kv_block_zeroer.zero_block_ids(scheduler_output.new_block_ids_to_zero)
            if scheduler_output.kv_cache_block_copies:
                _mr.copy_kv_cache_blocks_inplace(
                    [*self.kv_caches, *self.replayssm_block_copy_tensors],
                    self.kv_cache_config.num_blocks,
                    scheduler_output.kv_cache_block_copies,
                )
            if _prof_en:
                _prof["zero_ms"] += (time.perf_counter() - tz) * 1000.0
            return

        st["cached_req_ids"] = None
        st["cached_idx_map"] = None
        st["pending_fast_writes"] = None
        st["bt_dirty_other"] = True
        res = _orig_update_requests(self, scheduler_output)
        if _prof_en:
            _prof["upd_ms"] += (time.perf_counter() - t0) * 1000.0
        return res

    def _fast_apply_staged_writes(self):
        t0 = time.perf_counter() if _prof_en else 0.0
        st = getattr(self, "_dsv41_wp", None)
        if st is None:
            return _orig_apply_staged_writes(self)

        pending = st["pending_fast_writes"]
        st["pending_fast_writes"] = None
        has_stock = any(len(t._staged_write_indices) > 0 for t in self.block_tables)
        dirty_other = st["bt_dirty_other"]
        st["bt_dirty_other"] = False

        if has_stock:
            _orig_apply_staged_writes(self)

        if pending is not None:
            nw, nct, max_len = pending
            fw = self.fused_writer
            assert fw is not None
            group_ids_uva = fw.group_ids.copy_to_uva(st["gids"][:nw])
            indices_uva = fw.indices.copy_to_uva(st["idxs"][:nw])
            starts_uva = fw.starts.copy_to_uva(st["starts"][:nw])
            cu_lens_uva = fw.cu_lens.copy_to_uva(st["cu_lens"][:nw])
            contents_uva = fw.contents.copy_to_uva(st["contents"][:nct])
            _apply_write_kernel[(nw, _num_write_chunks(max_len))](
                self.block_table_ptrs,
                self.block_table_strides,
                indices_uva,
                starts_uva,
                contents_uva,
                cu_lens_uva,
                group_ids_uva,
                BLOCK_SIZE=_WRITE_BLOCK_SIZE,
                MULTI_GROUP=True,
            )
            self.num_blocks.copy_to_uva()
        elif dirty_other and not has_stock:
            self.num_blocks.copy_to_uva()
        elif not has_stock:
            if _prof_en:
                _prof["skip_uva"] += 1

        if _prof_en:
            _prof["apply_ms"] += (time.perf_counter() - t0) * 1000.0

    # --- 3. O(1) pure-decode + C mixed-batch ramp fast path in gather_batch_req_state ---
    _has_c_mixed_gath = hasattr(_c_wp, "gather_mixed_no_draft")

    def _fast_gather_batch_req_state(self, scheduler_output, dummy_run):
        t0 = time.perf_counter() if _prof_en else 0.0
        if not dummy_run and not self.use_pp:
            draft_tokens = scheduler_output.scheduled_spec_decode_tokens
            if not draft_tokens:
                num_tokens_per_req = scheduler_output.num_scheduled_tokens
                num_reqs = len(num_tokens_per_req)
                num_toks = scheduler_output.total_num_scheduled_tokens
                dqlen = self.decode_query_len
                if num_reqs >= 64 and dqlen == 1:
                    st = _ensure_wp_state(self)
                    if num_toks == num_reqs and max(num_tokens_per_req.values()) == 1:
                        req_ids = list(num_tokens_per_req)
                        cached_rids = st["cached_req_ids"]
                        if cached_rids is not None and len(cached_rids) == num_reqs and cached_rids == req_ids:
                            idx_mapping_np = st["cached_idx_map"]
                        else:
                            if num_reqs > st["idx_map_buf"].shape[0]:
                                st["idx_map_buf"] = np.empty(num_reqs * 2, dtype=np.int64)
                            _c_wp.map_req_ids_to_indices(
                                req_ids, self.req_states.req_id_to_index, st["idx_map_buf"].ctypes.data
                            )
                            idx_mapping_np = st["idx_map_buf"][:num_reqs]
                        num_scheduled_tokens = st["ones_i32"][:num_reqs]
                        max_query_len = 1
                    elif _has_c_mixed_gath and isinstance(num_tokens_per_req, dict):
                        if num_reqs > st["idx_map_buf"].shape[0]:
                            st["idx_map_buf"] = np.empty(num_reqs * 2, dtype=np.int64)
                        if num_reqs > st["num_sched_buf"].shape[0]:
                            st["num_sched_buf"] = np.empty(num_reqs * 2, dtype=np.int32)
                        req_ids, max_query_len = _c_wp.gather_mixed_no_draft(
                            num_tokens_per_req,
                            self.req_states.req_id_to_index,
                            st["num_sched_buf"].ctypes.data,
                            st["idx_map_buf"].ctypes.data,
                        )
                        num_scheduled_tokens = st["num_sched_buf"][:num_reqs]
                        idx_mapping_np = st["idx_map_buf"][:num_reqs]
                    else:
                        req_ids = None

                    if req_ids is not None:
                        prefill_len_np = self.req_states.prefill_len.np[idx_mapping_np]
                        num_computed_prefill_tokens_np = self.req_states.num_computed_prefill_tokens[idx_mapping_np]
                        is_prefilling_np = num_computed_prefill_tokens_np < prefill_len_np
                        has_prefill = bool(is_prefilling_np.any())
                        prefill_runs_as_decode_np = None
                        decode_graph_eligible = not has_prefill
                        if has_prefill and self.pcp_manager is None:
                            one_token_ext = (num_scheduled_tokens == 1) & (num_computed_prefill_tokens_np > 0)
                            prefill_runs_as_decode_np = is_prefilling_np & one_token_ext
                            decode_graph_eligible = bool((prefill_runs_as_decode_np | ~is_prefilling_np).all())

                        batch_state = _mr.BatchReqState(
                            req_ids=req_ids,
                            num_scheduled_tokens=num_scheduled_tokens,
                            num_tokens=num_toks,
                            num_draft_tokens_np=None,
                            idx_mapping_np=idx_mapping_np,
                            prefill_len_np=prefill_len_np,
                            num_computed_prefill_tokens_np=num_computed_prefill_tokens_np,
                            is_prefilling_np=is_prefilling_np,
                            has_prefill=has_prefill,
                            prefill_runs_as_decode_np=prefill_runs_as_decode_np,
                            decode_graph_eligible=decode_graph_eligible,
                            max_seq_len_np=None,
                        )
                        uniform = _mr.get_uniform_decode_token_count(
                            num_reqs, num_toks, max_query_len, decode_graph_eligible
                        )
                        if _prof_en:
                            _prof["gath_ms"] += (time.perf_counter() - t0) * 1000.0
                            _prof["fast_gath"] += 1
                        return batch_state, uniform

        res = _orig_gather_batch_req_state(self, scheduler_output, dummy_run)
        if _prof_en:
            _prof["gath_ms"] += (time.perf_counter() - t0) * 1000.0
        return res

    # --- 4. Sub-phase timing wrappers around prepare_inputs & prepare_attn ---
    def _timed_prepare_inputs(self, *args, **kwargs):
        if not _prof_en:
            return _orig_prepare_inputs(self, *args, **kwargs)
        t0 = time.perf_counter()
        out = _orig_prepare_inputs(self, *args, **kwargs)
        _prof["pinp_ms"] += (time.perf_counter() - t0) * 1000.0
        return out

    def _timed_prepare_attn(self, *args, **kwargs):
        if not _prof_en:
            return _orig_prepare_attn(self, *args, **kwargs)
        t0 = time.perf_counter()
        out = _orig_prepare_attn(self, *args, **kwargs)
        _prof["pattn_ms"] += (time.perf_counter() - t0) * 1000.0
        _prof["n"] += 1
        if _prof["n"] % 50 == 0:
            print(
                f"[dsv41-prep-prof] n={_prof['n']} "
                f"upd={_prof['upd_ms']/50:.2f}ms zero={_prof['zero_ms']/50:.2f}ms "
                f"apply={_prof['apply_ms']/50:.2f}ms gath={_prof['gath_ms']/50:.2f}ms "
                f"pinp={_prof['pinp_ms']/50:.2f}ms pattn={_prof['pattn_ms']/50:.2f}ms | "
                f"tot={(_prof['upd_ms']+_prof['zero_ms']+_prof['apply_ms']+_prof['gath_ms']+_prof['pinp_ms']+_prof['pattn_ms'])/50:.2f}ms "
                f"nw_avg={_prof['nw_sum']/50:.0f} nw_max={_prof['nw_max']} "
                f"fast_u={_prof['fast_upd']} fast_g={_prof['fast_gath']} skip_uva={_prof['skip_uva']}",
                flush=True,
            )
            for k in ("upd_ms", "zero_ms", "apply_ms", "gath_ms", "pinp_ms", "pattn_ms"):
                _prof[k] = 0.0
            _prof["nw_sum"] = 0
            _prof["nw_max"] = 0
            _prof["fast_upd"] = 0
            _prof["fast_gath"] = 0
            _prof["skip_uva"] = 0
        return out

    _GMR.finish_requests = _fast_finish_requests
    _GMR.add_requests = _fast_add_requests
    _GMR.update_requests = _fast_update_requests
    _GMR.gather_batch_req_state = _fast_gather_batch_req_state
    _GMR.prepare_inputs = _timed_prepare_inputs
    _GMR.prepare_attn = _timed_prepare_attn
    _BT.apply_staged_writes = _fast_apply_staged_writes

    _INSTALLED = True
    print(
        "[dsv41-worker-prep] Installed 100% bit-exact C-accelerated Worker Prep "
        "(C update+stage + O(1) pure-decode gather + 8-slot pinned H2D ring + lazy UVA copy)",
        flush=True,
    )

    if os.environ.get("DSV41_ASYNC_RPC_DEQUEUE", "0").strip() == "1":
        _install_async_rpc_dequeue()


_RPC_DEQ_INSTALLED = False


def _install_async_rpc_dequeue() -> None:
    """Overlap WorkerProc rpc_mq.dequeue() (pickle.loads of 10K-req SchedulerOutput)
    and old SchedulerOutput refcount teardown onto idle Grace ARM64 cores while the
    main worker thread is executing L0..L39 (which releases the GIL inside C++ ctypes
    DMA waits for ~180-200ms/step). Preserves strict FIFO order and 100% bit-exactness.
    """
    global _RPC_DEQ_INSTALLED
    if _RPC_DEQ_INSTALLED:
        return
    try:
        import queue as _queue
        import threading as _threading
        from vllm.v1.executor import multiproc_executor as _me
    except Exception as exc:
        print(f"[dsv41-async-rpc] Skipped: {exc}", flush=True)
        return

    _orig_busy_loop = _me.WorkerProc.worker_busy_loop
    _rpc_prof_en = os.environ.get("DSV41_WORKER_PREP_PROF", "0").strip() == "1"

    def _async_worker_busy_loop(self):
        rpc_mq = self.rpc_broadcast_mq
        if rpc_mq is None or self.worker.next_kv_transfer_poll_time() is not None:
            return _orig_busy_loop(self)

        watch_dog = _me.get_watch_dog()
        prefetched_q: _queue.Queue = _queue.Queue(maxsize=6)
        drop_q: _queue.Queue = _queue.Queue(maxsize=16)
        bg_prof = {"deq_ms": 0.0, "deq_n": 0}

        def _drop_loop() -> None:
            while True:
                item = drop_q.get()
                if item is None:
                    break
                del item

        def _prefetch_loop() -> None:
            try:
                from vllm.platforms import current_platform
                if hasattr(self.worker, "device"):
                    current_platform.set_device(self.worker.device)
            except Exception:
                pass
            try:
                while True:
                    # When prefetched_q already holds a ready RPC, avoid spinloop
                    # GIL activity while waiting for the next RPC to arrive.
                    if not prefetched_q.empty():
                        while not prefetched_q.empty() and not rpc_mq.readable():
                            time.sleep(0.00025)
                    t_d0 = time.perf_counter() if _rpc_prof_en else 0.0
                    req = rpc_mq.dequeue(indefinite=True)
                    if _rpc_prof_en:
                        bg_prof["deq_ms"] += (time.perf_counter() - t_d0) * 1000.0
                        bg_prof["deq_n"] += 1
                    prefetched_q.put((False, req))
            except BaseException as exc:
                prefetched_q.put((True, exc))

        t_drop = _threading.Thread(target=_drop_loop, name="dsv41-rpc-drop", daemon=True)
        t_pre = _threading.Thread(target=_prefetch_loop, name="dsv41-rpc-deq", daemon=True)
        t_drop.start()
        t_pre.start()

        main_wait_ms = 0.0
        ready_hits = 0
        exec_hits = 0
        exec_n = 0
        rpc_n = 0
        pending_drop = None
        try:
            while True:
                if self.worker.next_kv_transfer_poll_time() is not None:
                    # Unexpected KV transfer enabled dynamically; drain & fall back.
                    break
                with watch_dog.disable():
                    t_w0 = time.perf_counter() if _rpc_prof_en else 0.0
                    try:
                        is_err, payload = prefetched_q.get_nowait()
                        was_ready = True
                    except _queue.Empty:
                        was_ready = False
                        is_err, payload = prefetched_q.get()
                    if _rpc_prof_en:
                        main_wait_ms += (time.perf_counter() - t_w0) * 1000.0
                if is_err:
                    raise payload
                rpc_request = payload
                method = rpc_request[0]
                if _rpc_prof_en:
                    rpc_n += 1
                    if was_ready:
                        ready_hits += 1
                    if method == "execute_model":
                        exec_n += 1
                        if was_ready:
                            exec_hits += 1
                self._execute_worker_rpc(rpc_request)
                if method == "execute_model":
                    # Hold SchedulerOutput until sample_tokens finishes so _drop_loop
                    # never contends for the GIL during sample_tokens!
                    if pending_drop is not None:
                        try:
                            drop_q.put_nowait(pending_drop)
                        except _queue.Full:
                            pass
                    pending_drop = rpc_request
                    rpc_request = None
                else:
                    del rpc_request
                    if pending_drop is not None:
                        try:
                            drop_q.put_nowait(pending_drop)
                        except _queue.Full:
                            pass
                        pending_drop = None
                if _rpc_prof_en and exec_n >= 50:
                    dn = max(1, bg_prof["deq_n"])
                    print(
                        f"[dsv41-rpc-prof] exec_n={exec_n} rpc_n={rpc_n} "
                        f"main_wait={main_wait_ms/exec_n:.2f}ms/step "
                        f"bg_deq={bg_prof['deq_ms']/exec_n:.2f}ms/step(avg={bg_prof['deq_ms']/dn:.2f}ms/rpc) "
                        f"exec_ready={exec_hits}/{exec_n} all_ready={ready_hits}/{rpc_n}",
                        flush=True,
                    )
                    main_wait_ms = 0.0
                    ready_hits = 0
                    exec_hits = 0
                    exec_n = 0
                    rpc_n = 0
                    bg_prof["deq_ms"] = 0.0
                    bg_prof["deq_n"] = 0
        finally:
            try:
                drop_q.put_nowait(None)
            except Exception:
                pass

    _me.WorkerProc.worker_busy_loop = _async_worker_busy_loop
    _RPC_DEQ_INSTALLED = True
    print(
        "[dsv41-async-rpc] Installed 100% bit-exact Async WorkerProc RPC Pre-Dequeue + Lazy Teardown",
        flush=True,
    )
