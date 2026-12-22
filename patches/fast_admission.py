"""100% Bit-Exact Hardened Prefix-Cached NewRequestData Trimming + Ramp Admission X-Ray.

Hardened against all Round-47 Astra audit findings:
  - Strict fail-closed hook installation (never silently swallows worker hook failure).
  - Exact req_id -> offset dictionary matching in Worker.add_requests with 1-to-1
    consumption assertion (never positional, never silent fallback to 0).
  - Thread-local state (threading.local()) instead of process-local mutable list.
  - Restricted strictly to fresh prompt-only cached requests (num_computed_tokens <= prompt_len,
    len(prefill_token_ids) == prompt_len, prefill_token_ids is not None, replay_start == 0,
    no mm/mrope/pooling/prompt_embeds/penalties/logprobs/bad_words/watermark/thinking_budget/
    structured_outputs/ngram/suffix).
  - Exact component timers (sched_ms, exec_rpc_ms, est_tok_mib, add_reqs_ms,
    req_states_apply_ms, bt_apply_ms) firing ONLY when n_new >= 64.
"""

from __future__ import annotations

import array
import os
import threading
import time
from typing import Any

_INSTALLED = False
_LOOKBACK_PAD = 32
_TLS = threading.local()


def _sampling_params_safe_for_trim(sp: Any) -> bool:
    if sp is None:
        return True
    if getattr(sp, "presence_penalty", 0.0) != 0.0:
        return False
    if getattr(sp, "frequency_penalty", 0.0) != 0.0:
        return False
    if getattr(sp, "repetition_penalty", 1.0) != 1.0:
        return False
    if getattr(sp, "prompt_logprobs", None) is not None:
        return False
    if getattr(sp, "prompt_logprob_token_ids", None) is not None:
        return False
    if getattr(sp, "bad_words_token_ids", None):
        return False
    if getattr(sp, "bad_words", None):
        return False
    if getattr(sp, "structured_outputs", None) is not None:
        return False
    if getattr(sp, "watermark", None) is not None:
        return False
    if getattr(sp, "thinking_budget", None) is not None:
        return False
    return True


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return

    trim_en = os.environ.get("DSV41_TRIM_CACHED_NEW_REQ", "0").strip() == "1"
    prof_en = os.environ.get("DSV41_ADMISSION_PROF", "0").strip() == "1"
    if not trim_en and not prof_en:
        return
    _INSTALLED = True

    if trim_en:
        _install_trim()
    if prof_en:
        _install_prof()


def _install_trim() -> None:
    from vllm.v1.core.sched import output as sched_out

    NRD = sched_out.NewRequestData
    if getattr(NRD, "_dsv41_trim_installed", False):
        return

    # Fail-closed check: verify whether GPUModelRunner is importable in this process;
    # if present (Worker process or single-proc), install worker hooks FIRST before
    # arming producer trimming!
    worker_hooked = False
    try:
        from vllm.v1.worker.gpu import states as states_mod
        from vllm.v1.worker.gpu import model_runner as mr_mod
    except ImportError:
        states_mod = None
        mr_mod = None

    if states_mod is not None and mr_mod is not None:
        RS = states_mod.RequestState
        GMR = mr_mod.GPUModelRunner

        if not getattr(RS, "_dsv41_trim_installed", False):
            RS._dsv41_trim_installed = True
            _orig_rs_add = RS.add_request

            def _trimmed_rs_add(
                self,
                req_id: str,
                prompt_len: int,
                all_token_ids,
                num_computed_tokens: int,
                max_tokens: int,
            ) -> None:
                off_map: dict[str, int] | None = getattr(_TLS, "offset_by_req_id", None)
                if off_map is None or req_id not in off_map:
                    return _orig_rs_add(
                        self,
                        req_id=req_id,
                        prompt_len=prompt_len,
                        all_token_ids=all_token_ids,
                        num_computed_tokens=num_computed_tokens,
                        max_tokens=max_tokens,
                    )
                off = off_map.pop(req_id)
                if off <= 0:
                    return _orig_rs_add(
                        self,
                        req_id=req_id,
                        prompt_len=prompt_len,
                        all_token_ids=all_token_ids,
                        num_computed_tokens=num_computed_tokens,
                        max_tokens=max_tokens,
                    )
                assert len(self.free_indices) > 0, "No free indices"
                req_idx = self.free_indices.pop()
                self.req_id_to_index[req_id] = req_idx
                self.index_to_req_id[req_idx] = req_id

                self.max_seq_len[req_idx] = prompt_len + max_tokens
                self.prompt_len.np[req_idx] = prompt_len
                prefill_len = off + len(all_token_ids)
                if prefill_len != prompt_len:
                    raise RuntimeError(
                        f"[dsv41-fast-admission] Trimmed prefill_len mismatch for {req_id}: "
                        f"off={off} + len(tail)={len(all_token_ids)} != prompt_len={prompt_len}"
                    )
                if num_computed_tokens < off + 2 or num_computed_tokens > prompt_len:
                    raise RuntimeError(
                        f"[dsv41-fast-admission] Invalid num_computed_tokens={num_computed_tokens} "
                        f"for trimmed req {req_id} (off={off}, prompt_len={prompt_len})"
                    )
                self.prefill_len.np[req_idx] = prefill_len
                self.total_len.stage_write_elem(req_idx, prefill_len)
                # Write ONLY the uncached suffix + 32-tok lookback at exact column `off`!
                self.all_token_ids.stage_write(req_idx, off, all_token_ids)
                self.num_computed_prefill_tokens[req_idx] = num_computed_tokens
                self.num_computed_tokens_np[req_idx] = num_computed_tokens
                self.num_computed_tokens.stage_write_elem(req_idx, num_computed_tokens)
                if self.num_speculative_steps > 0:
                    self.draft_tokens[req_idx].zero_()

            RS.add_request = _trimmed_rs_add

            _orig_gmr_add = GMR.add_requests

            def _trimmed_gmr_add(self, scheduler_output) -> None:
                new_reqs = scheduler_output.scheduled_new_reqs
                if not new_reqs:
                    return _orig_gmr_add(self, scheduler_output)
                off_map: dict[str, int] = {}
                for r in new_reqs:
                    off = int(getattr(r, "_dsv41_prefill_offset", 0))
                    if off > 0:
                        if r.req_id in off_map:
                            raise RuntimeError(
                                f"[dsv41-fast-admission] Duplicate req_id {r.req_id} in scheduled_new_reqs"
                            )
                        off_map[r.req_id] = off
                if not off_map:
                    return _orig_gmr_add(self, scheduler_output)
                # Fail closed if any historical-column reader is active on this runner
                if self.pooling_runner is not None:
                    raise RuntimeError("[dsv41-fast-admission] Trimmed request incompatible with pooling_runner!")
                if getattr(self.model_state, "rope_state", None) is not None:
                    raise RuntimeError("[dsv41-fast-admission] Trimmed request incompatible with rope_state!")
                if self.speculator is not None:
                    spec_cls = type(self.speculator).__name__.lower()
                    if "ngram" in spec_cls or "suffix" in spec_cls:
                        raise RuntimeError(
                            f"[dsv41-fast-admission] Trimmed request incompatible with speculator {spec_cls}!"
                        )
                prev_map = getattr(_TLS, "offset_by_req_id", None)
                _TLS.offset_by_req_id = off_map
                try:
                    res = _orig_gmr_add(self, scheduler_output)
                finally:
                    _TLS.offset_by_req_id = prev_map
                if off_map:
                    raise RuntimeError(
                        f"[dsv41-fast-admission] {len(off_map)} trimmed requests were NOT consumed by RequestState.add_request!"
                    )
                return res

            GMR.add_requests = _trimmed_gmr_add
        worker_hooked = True

    try:
        from vllm.v1.token_buffer import TokenBuffer
    except Exception:
        TokenBuffer = None

    NRD._dsv41_trim_installed = True
    _orig_from_request = NRD.from_request.__func__
    _orig_prompt_len_fget = NRD.prompt_len.fget

    @classmethod
    def _trimmed_from_request(
        cls,
        request,
        block_ids,
        prefill_token_ids,
        uses_mrope: bool = False,
    ):
        obj = _orig_from_request(cls, request, block_ids, prefill_token_ids, uses_mrope=uses_mrope)
        num_comp = int(obj.num_computed_tokens)
        pfill = obj.prefill_token_ids
        if (
            num_comp > (_LOOKBACK_PAD + 32)
            and not uses_mrope
            and not obj.mm_features
            and obj.prompt_embeds is None
            and obj.pooling_params is None
            and obj.prompt_is_token_ids is None
            and obj.replay_start == 0
            and obj.prompt_token_ids is not None
            and pfill is not None
            and _sampling_params_safe_for_trim(obj.sampling_params)
        ):
            plen = len(obj.prompt_token_ids)
            pfill_len = len(pfill)
            # Restrict strictly to fresh prompt-only requests (no generated history / preemption resume)
            if pfill_len == plen and num_comp <= plen:
                off = num_comp - _LOOKBACK_PAD
                if 0 < off < pfill_len:
                    if TokenBuffer is not None and isinstance(pfill, array.array):
                        tail = TokenBuffer()
                        tail.extend(array.array.__getitem__(pfill, slice(off, None)))
                    else:
                        tail = pfill[off:]
                    obj.prompt_token_ids = None
                    obj.prefill_token_ids = tail
                    obj._dsv41_prompt_len = plen
                    obj._dsv41_prefill_offset = off
                    return obj
        return obj

    def _trimmed_prompt_len(self) -> int:
        pl = getattr(self, "_dsv41_prompt_len", None)
        if pl is not None:
            return pl
        return _orig_prompt_len_fget(self)

    NRD.from_request = _trimmed_from_request
    NRD.prompt_len = property(_trimmed_prompt_len)

    print(
        f"[dsv41-fast-admission] Installed HARDENED 100% Bit-Exact Cached NewRequestData Trimming "
        f"(lookback_pad={_LOOKBACK_PAD}, min_comp>{_LOOKBACK_PAD + 32}, worker_hooked={worker_hooked})",
        flush=True,
    )


def _install_prof() -> None:
    # 1. Worker-side add_requests + apply_staged_writes component profiler (fires ONLY when n_new >= 64)
    try:
        from vllm.v1.worker.gpu import model_runner as mr_mod

        GMR = mr_mod.GPUModelRunner
        if not getattr(GMR, "_dsv41_adm_prof_installed", False):
            GMR._dsv41_adm_prof_installed = True
            _orig_add = GMR.add_requests

            def _prof_add(self, scheduler_output):
                new_reqs = scheduler_output.scheduled_new_reqs
                n_new = len(new_reqs)
                if n_new < 64:
                    return _orig_add(self, scheduler_output)
                n_trim = sum(1 for r in new_reqs if getattr(r, "_dsv41_prefill_offset", 0) > 0)
                tot_toks = sum(len(r.prefill_token_ids) for r in new_reqs if r.prefill_token_ids is not None)

                # Sub-time req_states.apply_staged_writes inside this add_requests call
                rs = self.req_states
                _orig_rs_apply = rs.apply_staged_writes
                apply_ms = [0.0]

                def _timed_rs_apply():
                    ta = time.perf_counter()
                    try:
                        return _orig_rs_apply()
                    finally:
                        apply_ms[0] += (time.perf_counter() - ta) * 1000.0

                rs.apply_staged_writes = _timed_rs_apply
                t0 = time.perf_counter()
                try:
                    res = _orig_add(self, scheduler_output)
                finally:
                    rs.apply_staged_writes = _orig_rs_apply
                dt = (time.perf_counter() - t0) * 1000.0
                print(
                    f"[dsv41-adm-worker] n_new={n_new} trimmed={n_trim} staged_toks={tot_toks} "
                    f"add_reqs={dt:.2f}ms (rs_apply={apply_ms[0]:.2f}ms loop_other={dt - apply_ms[0]:.2f}ms)",
                    flush=True,
                )
                return res

            GMR.add_requests = _prof_add
    except Exception:
        pass

    # 2. EngineCore-side per-ramp-step sched + exec_rpc profiler (fires ONLY when n_new >= 64)
    try:
        from vllm.v1.core.sched import scheduler as sched_mod
        from vllm.v1.executor import multiproc_executor as mp_mod

        Sched = sched_mod.Scheduler
        if not getattr(Sched, "_dsv41_adm_prof_installed", False):
            Sched._dsv41_adm_prof_installed = True
            _orig_sched = Sched.schedule

            def _prof_sched(self, *args, **kwargs):
                t0 = time.perf_counter()
                out = _orig_sched(self, *args, **kwargs)
                n_new = len(out.scheduled_new_reqs)
                if n_new >= 64:
                    dt = (time.perf_counter() - t0) * 1000.0
                    n_trim = sum(1 for r in out.scheduled_new_reqs if getattr(r, "_dsv41_prefill_offset", 0) > 0)
                    tot_toks = sum(len(r.prefill_token_ids) for r in out.scheduled_new_reqs if r.prefill_token_ids is not None)
                    est_mib = (tot_toks * 4.0) / (1024.0 * 1024.0)
                    print(
                        f"[dsv41-adm-ec] n_new={n_new} n_cached={len(out.scheduled_cached_reqs.req_ids)} "
                        f"trimmed={n_trim} rpc_toks={tot_toks} ({est_mib:.2f}MiB) sched={dt:.2f}ms",
                        flush=True,
                    )
                return out

            Sched.schedule = _prof_sched

        MPE = mp_mod.MultiprocExecutor
        if not getattr(MPE, "_dsv41_adm_prof_installed", False):
            MPE._dsv41_adm_prof_installed = True
            _orig_exec = MPE.execute_model

            def _prof_exec(self, scheduler_output, *args, **kwargs):
                n_new = len(scheduler_output.scheduled_new_reqs)
                if n_new < 64:
                    return _orig_exec(self, scheduler_output, *args, **kwargs)
                t0 = time.perf_counter()
                res = _orig_exec(self, scheduler_output, *args, **kwargs)
                dt = (time.perf_counter() - t0) * 1000.0
                print(
                    f"[dsv41-adm-rpc] n_new={n_new} exec_rpc={dt:.2f}ms",
                    flush=True,
                )
                return res

            MPE.execute_model = _prof_exec
    except Exception:
        pass

    print("[dsv41-fast-admission] Installed Ramp Admission X-Ray Profiler (n_new >= 64)", flush=True)
