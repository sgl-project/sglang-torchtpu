# SPDX-License-Identifier: Apache-2.0
"""The scheduler's DP MLP-sync rows on Python ints instead of torch tensors
(SGLANG_TPU_DSV41_MLP_SYNC_PYINTS, with SGLANG_TPU_DP_SYNC_SHM).

Why: with spec decoding and attention DP, get_next_batch_to_run gathers the
     MLP-sync rows twice per decode step on every rank. Each MLPSyncBatchInfo.all_gather
     builds a local and a fallback tensor, appends the DSV4.1 decoder-rows column
     with torch.cat, repeats the fallback into the global buffer, moves the row
     through numpy into shared memory and back, and reads every field with a
     column slice plus min/max/tolist: a lot of host glue per gather around
     8 rows of 15 small ints.
How: registered only with the env set; off, nothing is registered.
     AROUND MLPSyncBatchInfo.all_gather, on the DP-attention CPU-group gather that
     the shared-memory exchange serves (attention TP 1, CP 1, no WORLD all-reduce):
     1. the local and fallback rows are lists, with the decoder-rows column of
        decoder_replay_sync (the value its _get_local_tensor / _get_fallback_tensor
        AFTER hooks append) as their last value;
     2. dp_attn.exchange_sync_rows is called once, as before, with the list row;
        hooks/dp_sync_shm.py exchanges it through the same ShmRowExchange (same
        group, width and int64 dtype, so the same block and step sequence) and
        returns the rows as lists;
     3. inactive TP ranks take the fallback row, then every gathered field is read
        from the lists. tp0_info_cpu stays an int64 [dp, width] tensor for its
        consumers: prepare_mlp_sync_batch_raw (drain column,
        TboDPAttentionPreparer.compute_output, recv-skipper modes),
        _update_gather_batch's DP spec prefill coordination metadata and
        DPCooperationInfo. global_decoder_rows is set as decoder_replay_sync's
        AFTER hook sets it, when that hook is inside this one.
     Same exchanges, in the same order, with the same rows: a transport change only.
     Guards (each falls back to the original, logged once per reason):
     - per process: env, the gather's group kind, attention TP / CP
       (why=no_shm_transport / world_all_reduce / device_group / attn_tp / attn_cp);
     - the hook chains: inside this hook, all_gather may carry only
       decoder_replay_sync's AFTER hook (this hook skips the original, so any other
       would be skipped too: why=unknown_all_gather_hook); exchange_sync_rows must
       carry hooks/dp_sync_shm.py (why=no_shm_hook) and only wrappers that pass
       list rows through (why=unknown_exchange_hook; the unknown wrappers are
       named once in "site=mlp_sync_pyints unknown_exchange_hooks=...");
     - the group: shared memory must serve it (why=shm_ineligible);
     - the rows: the first gather of each row kind (width, forward mode, extend,
       drain state) and every _CHECK_EVERY-th gather compare the list rows with
       the int64 1-D tensors _get_local_tensor / _get_fallback_tensor build, with
       every hook on them; any difference keeps the original for the process
       (why=row_mismatch).
     A rank that falls back while its peers stay on lists is protocol-safe: the
     original sends the same row (same width, int64) through the same exchange
     object and step sequence, so peers on either path gather identical rows.
     One line per (used, why): "[dsv41] site=mlp_sync_pyints used=True|False why=...".
Upstream PR or issue: not filed (plugin-only; no core seam needed).
Remove when: core MLPSyncBatchInfo gathers Python ints, or the DP sync moves on
     device.
"""

from __future__ import annotations

import logging
import threading
import time

import numpy as np
import torch

from sglang.srt.plugins.hook_registry import HookType

logger = logging.getLogger(__name__)

_DP_ATTN = "sglang.srt.managers.scheduler_components.dp_attn"

# Hooks this one may sit around on MLPSyncBatchInfo.all_gather (it replicates them).
_DECODER_ROWS_HOOK = (
    "sglang_tpu.models.deepseek_v41.decoder_replay_sync.gathered_decoder_rows"
)
_KNOWN_ALL_GATHER_HOOKS = frozenset({_DECODER_ROWS_HOOK})
# The exchange that takes list rows, and wrappers on exchange_sync_rows that pass
# their arguments and result through untouched.
_SHM_HOOK = "sglang_tpu.hooks.dp_sync_shm.exchange_sync_rows"
_LIST_SAFE_EXCHANGE_HOOKS = frozenset(
    {
        _SHM_HOOK,
        "sglang_tpu.hooks.pysample.recorded_exchange_sync_rows",
    }
)
# Re-check the list rows against the tensor builders every this many gathers.
_CHECK_EVERY = 4096

_lock = threading.Lock()
# (device, use_all_reduce, tp_size, cp_size) -> None (engage) or the fallback reason.
_static: dict = {}
# (all_gather inner chain, exchange_sync_rows chain) -> (why, decoder hook inside).
_chains: dict = {}
# Row kinds whose list rows were checked against the tensor rows.
_checked_kinds: set = set()
_calls = [0]
# Process-wide fallback after a failed check (why).
_latched: list = [None]
# id(group) -> group, for groups the shared-memory exchange does / does not serve
# (the group object is kept and compared, so a reused id never aliases).
_eligible_groups: dict = {}
_ineligible_groups: dict = {}
_logged: set = set()
# MLPSyncBatchInfo._get_fallback_tensor's 14 values (rebound once, atomically).
_FALLBACK_BASE = None


def reset() -> None:
    """Drop the per-process decisions (tests)."""
    with _lock:
        _static.clear()
        _chains.clear()
        _checked_kinds.clear()
        _calls[0] = 0
        _latched[0] = None
        _eligible_groups.clear()
        _ineligible_groups.clear()
        _logged.clear()


def _log_once(used: bool, why: str) -> None:
    key = (used, why)
    with _lock:
        if key in _logged:
            return
        _logged.add(key)
    logger.info("[dsv41] site=mlp_sync_pyints used=%s why=%s", used, why)


def _static_reason(device, use_all_reduce, tp_size, cp_size):
    key = (device, bool(use_all_reduce), tp_size, cp_size)
    why = _static.get(key, False)
    if why is not False:
        return why
    from sglang_tpu.envs import envs as tpu_envs

    try:
        device_type = torch.device(device).type
    except (RuntimeError, TypeError):
        device_type = None
    if not tpu_envs.SGLANG_TPU_DP_SYNC_SHM.get():
        why = "no_shm_transport"
    elif use_all_reduce:
        why = "world_all_reduce"  # elastic WORLD gather: fixed slots + all-reduce
    elif device_type != "cpu":
        why = "device_group"
    elif tp_size != 1:
        why = "attn_tp"
    elif cp_size != 1:
        why = "attn_cp"
    else:
        why = None
    _static[key] = why
    return why


def _chain_hooks(fn) -> list:
    """The hooks of a hook_registry wrapper chain, outermost first ("module.name";
    None for a wrapper that is not a registry hook)."""
    names = []
    while True:
        if not hasattr(fn, "__wrapped__"):
            return names
        inner = fn.__wrapped__
        code = getattr(fn, "__code__", None)
        cells = dict(zip(code.co_freevars, fn.__closure__ or ())) if code else {}
        hook = cells["hook"].cell_contents if "hook" in cells else None
        names.append(
            None
            if hook is None
            else f"{getattr(hook, '__module__', '?')}.{getattr(hook, '__qualname__', '?')}"
        )
        fn = inner


def _unknown_exchange_hooks(exchange_hooks) -> list:
    return [h for h in exchange_hooks if h not in _LIST_SAFE_EXCHANGE_HOOKS]


def _log_unknown_exchange_hooks(unknown) -> None:
    key = ("unknown_exchange_hooks", tuple(unknown))
    with _lock:
        if key in _logged:
            return
        _logged.add(key)
    logger.info(
        "[dsv41] site=mlp_sync_pyints unknown_exchange_hooks=%s",
        ",".join(str(h) for h in unknown),
    )


def _chain_reason(original, exchange):
    """(why or None, whether decoder_replay_sync's AFTER hook is inside this one)."""
    key = (original, exchange)
    found = _chains.get(key)
    if found is not None:
        return found
    inner = _chain_hooks(original)
    exchange_hooks = _chain_hooks(exchange)
    if any(h not in _KNOWN_ALL_GATHER_HOOKS for h in inner):
        found = ("unknown_all_gather_hook", False)
    elif _SHM_HOOK not in exchange_hooks:
        found = ("no_shm_hook", False)
    elif unknown := _unknown_exchange_hooks(exchange_hooks):
        found = ("unknown_exchange_hook", False)
        _log_unknown_exchange_hooks(unknown)
    else:
        found = (None, _DECODER_ROWS_HOOK in inner)
    _chains[key] = found
    return found


def _rows(info, decoder_rows, sampled=None):
    """The local and fallback rows of MLPSyncBatchInfo._get_local_tensor /
    _get_fallback_tensor as int lists, with decoder_replay_sync's columns (decoder
    rows, then WRITER_IN_TAIL's sampled vote; each only when pending)."""
    global _FALLBACK_BASE
    local = [
        int(info.num_tokens),
        int(info.num_tokens_for_logprob),
        int(info.can_run_decode_cuda_graph),
        int(info.is_extend_in_batch),
        int(info.local_can_run_tbo),
        int(info.local_forward_mode),
        int(info.can_run_prefill_cuda_graph),
        int(info.prefill_cuda_graph_max_prefix_len),
        int(info.can_run_draft_cuda_graph),
        int(info.is_health_check),
        int(info.attention_pairs),
        int(info.is_shutting_down),
        int(info.drain_state),
        int(info.is_tpu_mm_extend_in_batch),
    ]
    base = _FALLBACK_BASE
    if base is None:
        from sglang.srt.managers.scheduler_components import dp_attn
        from sglang.srt.model_executor.forward_mode import ForwardMode

        base = (0, 0, 1, 0, 1, ForwardMode.IDLE.value, 0, 0, 1, 0, 0, 0)
        base += (dp_attn.DRAIN_STATE_NO_LISTENER, 0)
        _FALLBACK_BASE = base  # one rebind: a racing thread builds the same tuple
    fallback = list(base)
    if decoder_rows is not None:
        local.append(int(decoder_rows))
        fallback.append(0)
    if sampled is not None:
        local.append(int(sampled))
        fallback.append(0)
    return local, fallback


def _int64_row(tensor):
    if tensor.dtype != torch.int64 or tensor.ndim != 1:
        return None
    return tensor.tolist()


def _rows_match_tensors(info, local, fallback) -> bool:
    """The tensor rows (every hook on them) are int64, 1-D and equal ours."""
    want_local = _int64_row(info._get_local_tensor(device="cpu"))
    want_fallback = _int64_row(info._get_fallback_tensor(device="cpu"))
    return want_local == local and want_fallback == fallback


def _check_rows(info, local, fallback) -> bool:
    kind = (len(local), local[5], local[3], local[12])
    _calls[0] += 1
    if kind in _checked_kinds and _calls[0] % _CHECK_EVERY:
        return True
    if not _rows_match_tensors(info, local, fallback):
        return False
    with _lock:
        _checked_kinds.add(kind)
    return True


def all_gather(original, info, device, group, use_all_reduce=False):
    """AROUND MLPSyncBatchInfo.all_gather."""
    from sglang.srt.managers.scheduler_components import dp_attn

    why = _latched[0] or _static_reason(
        device, use_all_reduce, info.tp_size, info.cp_size
    )
    decoder_hook = False
    if why is None:
        why, decoder_hook = _chain_reason(original, dp_attn.exchange_sync_rows)
    if why is None and _ineligible_groups.get(id(group)) is group:
        why = "shm_ineligible"
    if why is not None:
        _log_once(False, why)
        return original(info, device, group, use_all_reduce=use_all_reduce)

    from sglang_tpu.models.deepseek_v41.decoder_replay_sync import (
        _pending_rows,
        _pending_sampled,
        gathered_columns,
    )

    sync_start = time.perf_counter()
    decoder_rows = _pending_rows()
    sampled = _pending_sampled()
    local, fallback = _rows(info, decoder_rows, sampled)
    if not _check_rows(info, local, fallback):
        # Protocol-safe even if only this rank falls back (module docstring).
        _latched[0] = "row_mismatch"
        _log_once(False, "row_mismatch")
        return original(info, device, group, use_all_reduce=use_all_reduce)

    # The one exchange of this gather, through the hooked module attribute.
    rows = dp_attn.exchange_sync_rows(None, local, group=group)
    n = info.num_dp_ranks
    if len(rows) != n:
        raise RuntimeError(
            f"MLP-sync exchange returned {len(rows)} rows for {n} DP ranks"
        )
    if _eligible_groups.get(id(group)) is not group:
        from sglang_tpu.hooks.dp_sync_shm import serves_rows

        if serves_rows(group):
            _eligible_groups[id(group)] = group
            _log_once(True, "shm_rows")
        else:
            # This call ran the stock exchange on tensors; later ones take the
            # original whole (group-uniform: one host or not).
            _ineligible_groups[id(group)] = group
            _log_once(False, "shm_ineligible")

    tp_group = dp_attn.get_parallel().tp_group
    active = tp_group.active_ranks_cpu if device == "cpu" else tp_group.active_ranks
    if active.shape[0] >= n:
        flags = active[:n].tolist()
        if 0 in flags:
            rows = [r if a != 0 else list(fallback) for r, a in zip(rows, flags)]

    cols = list(zip(*rows))
    # The int64 [dp, width] tensor of the stock path (numpy: half torch.tensor's cost).
    info.tp0_info_cpu = torch.from_numpy(np.array(rows, dtype=np.int64))
    info.global_num_tokens = list(cols[0])
    info.global_num_tokens_for_logprob = list(cols[1])
    info.can_run_decode_cuda_graph = bool(min(cols[2]))
    info.is_extend_in_batch = bool(max(cols[3]))
    info.can_run_prefill_cuda_graph = bool(min(cols[6]))
    info.prefill_cuda_graph_max_prefix_len = int(max(cols[7]))
    info.can_run_draft_cuda_graph = bool(min(cols[8]))
    info.any_health_check = bool(max(cols[9]))
    info.global_attention_pairs = list(cols[10])
    info.any_shutting_down = bool(max(cols[11]))
    info.is_tpu_mm_extend_in_batch = bool(max(cols[13]))
    info.sync_wait_seconds = time.perf_counter() - sync_start
    if dp_attn._ENABLE_METRICS_DP_ATTENTION:
        info.dp_cooperation_info = dp_attn.DPCooperationInfo.create(list(cols[5]))
    if decoder_hook:
        # decoder_replay_sync.gathered_decoder_rows, which this hook skipped.
        gathered_columns(info, cols)
    return None


def hook_specs() -> list[tuple]:
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_MLP_SYNC_PYINTS.get():
        return []
    return [(_DP_ATTN + ".MLPSyncBatchInfo.all_gather", all_gather, HookType.AROUND)]
