"""SGLANG_TPU_LEAN_BATCH_COPY: cheaper ScheduleBatch.copy (the result-queue snapshot).

Why: the overlap loop snapshots every launched batch with ScheduleBatch.copy(),
     which runs the 101-field dataclass ``__init__`` in scheduler-thread Python
     on every busy cycle.
How: AROUND ScheduleBatch.copy, registered only with the env set. For the exact
     ScheduleBatch class it builds the instance with ``object.__new__``, puts the
     class's field defaults into ``__dict__`` in field order (what ``__init__``
     assigns: plain defaults, no factories, no ``__post_init__``, no
     ``__setattr__``), then sets the same 51 fields the upstream copy passes, from
     the same expressions. That includes ``reqs[:]`` and a recursive
     ``mixed_verify_batch.copy()``. The result has the same field values, object
     identities and ``__dict__`` order as the upstream copy. Registered before the
     other ScheduleBatch.copy hooks (AFTER callbacks), so it replaces only the bare
     upstream copy. Fallback to the upstream method for subclasses, a class whose
     fields have factories or init=False, a custom (non-dataclass) ``__init__``,
     ``__post_init__`` or ``__setattr__``, a required field not copied, or an
     upstream copy whose source no longer matches the pinned digest (upstream
     changed; re-verify, re-pin).
Upstream PR or issue: not filed. The cheap snapshot would belong in
     ScheduleBatch.copy itself.
Remove when: upstream ScheduleBatch.copy stops going through the full ``__init__``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import logging

logger = logging.getLogger(__name__)

PINNED_SOURCE_BASE = "7773c4a9fb158f8ee08c72671f6a66a4303f9ae3636cf036366cef556782c693"
PINNED_SOURCE_MIXED_VERIFY = (
    "2003c5f4720879bee84a85874ec646c23748e4044178f286dee22d7702945a04"
)
PINNED_SOURCE = PINNED_SOURCE_BASE
# Fields the upstream copy passes straight through (besides reqs and, when
# present, mixed_verify / mixed_verify_batch), in its order.
_PASS_THROUGH = (
    "launched_reqs", "chunked_req", "extend_lens", "prefix_lens", "req_to_token_pool",
    "token_to_kv_pool_allocator", "req_pool_indices", "req_pool_indices_cpu",
    "model_config", "forward_mode", "out_cache_loc", "return_logprob", "has_grammar",
    "return_hidden_states", "return_hidden_states_mode", "decoding_reqs",
    "spec_algorithm", "spec_info", "dp_spec_prefill_coordination_metadata",
    "dp_spec_prefill_coordination_applied", "global_num_tokens",
    "global_num_tokens_for_logprob", "can_run_decode_cuda_graph",
    "can_run_dp_draft_cuda_graph", "can_run_dp_prefill_cuda_graph",
    "dp_prefill_cuda_graph_max_prefix_len", "is_extend_in_batch",
    "is_tpu_mm_extend_in_batch", "is_prefill_only", "seq_lens_cpu", "enable_overlap",
    "mamba_track_indices", "mamba_track_buffer_indices", "mamba_track_mask",
    "mamba_track_seqlens", "mamba_track_seqlens_cpu", "mamba_prefill_track_mask_cpu",
    "mamba_track_mask_cpu", "mamba_track_mask_next_cpu", "mamba_decode_batch_idx_cpu",
    "mamba_lazy_spec_track_positions_cpu", "dp_cooperation_info", "dp_balance_stats",
    "prefill_stats", "forward_iter", "launch_ts", "after_idle_gap", "extend_num_tokens",
)  # fmt: skip

_state: dict = {}


def _plan(cls, original):
    """(defaults dict in field order, pass_through tuple, has_mixed_verify) for cls,
    or None when the lean copy does not apply. Checked once per (class, original)."""
    key = (cls, original)
    if key in _state:
        return _state[key]
    plan = None
    try:
        fields = dataclasses.fields(cls)
        names = {f.name for f in fields}
        has_mixed = "mixed_verify" in names and "mixed_verify_batch" in names
        pass_through = _PASS_THROUGH + (("mixed_verify",) if has_mixed else ())
        copied_names = (
            {"reqs", "mixed_verify_batch", *pass_through}
            if has_mixed
            else {"reqs", *pass_through}
        )
        expected_pin = (
            PINNED_SOURCE_MIXED_VERIFY
            if has_mixed and PINNED_SOURCE == PINNED_SOURCE_BASE
            else PINNED_SOURCE
        )
        init = cls.__dict__.get("__init__")
        required = {f.name for f in fields if f.default is dataclasses.MISSING}
        ok = (
            not hasattr(original, "__wrapped__")
            # The constructor is still the dataclass-generated __init__ that sets
            # every field (no custom __init__, no init=False field).
            and getattr(cls, "__dataclass_params__", None) is not None
            and cls.__dataclass_params__.init
            and init is not None
            and getattr(getattr(init, "__code__", None), "co_filename", "")
            == "<string>"
            and all(f.init for f in fields)
            and required <= copied_names
            and hashlib.sha256(inspect.getsource(original).encode()).hexdigest()
            == expected_pin
            and "__post_init__" not in dir(cls)
            and cls.__setattr__ is object.__setattr__
            and not hasattr(cls, "__slots__")
            and all(f.default_factory is dataclasses.MISSING for f in fields)
            and copied_names <= names
        )
        if ok:
            defaults = {
                f.name: (None if f.default is dataclasses.MISSING else f.default)
                for f in fields
            }
            plan = (defaults, pass_through, has_mixed)
    except Exception:
        plan = None
    if plan is None:
        logger.warning("[tpu] site=lean_batch_copy used=False cls=%s", cls.__name__)
    else:
        logger.info("[tpu] site=lean_batch_copy used=True")
    _state[key] = plan
    return plan


_CLS: list = []


def lean_batch_copy(original, self):
    if not _CLS:
        from sglang.srt.managers.schedule_batch import ScheduleBatch

        _CLS.append(ScheduleBatch)
    cls = type(self)
    if cls is not _CLS[0]:
        return original(self)
    plan = _plan(cls, original)
    if plan is None:
        return original(self)
    defaults, pass_through, has_mixed = plan
    new = object.__new__(cls)
    d = new.__dict__
    d.update(defaults)
    d["reqs"] = self.reqs[:]
    for name in pass_through:
        d[name] = getattr(self, name)
    if has_mixed:
        mvb = self.mixed_verify_batch
        d["mixed_verify_batch"] = None if mvb is None else mvb.copy()
    return new


def hook_specs() -> list[tuple]:
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.envs import envs

    if not envs.SGLANG_TPU_LEAN_BATCH_COPY.get():
        return []
    return [
        (
            "sglang.srt.managers.schedule_batch.ScheduleBatch.copy",
            lean_batch_copy,
            HookType.AROUND,
        )
    ]
