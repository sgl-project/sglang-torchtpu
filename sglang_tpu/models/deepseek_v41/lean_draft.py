# SPDX-License-Identifier: Apache-2.0
"""Standalone lean draft replay (``SGLANG_TPU_DSV41_LEAN_DRAFT=1|check``):

Skips the carried draft's host chain on steps ``DRAFT_FB_MEMO`` and the
row-plan memo would serve, launching the draft's own direct-compiled executable
directly on recorded bound inputs (``artifact(None, leaves=step_inputs)``) with
this step's carry, slot indices, and ``SlotTables`` tensors substituted in.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import logging
from collections.abc import Callable, Sequence
from typing import Any, Optional

import torch
from jax import tree_util

from sglang_tpu.compilation import call_router

logger = logging.getLogger(__name__)

STANDALONE_LEAN_MODES = ("1", "check")
# check mode: lean draft steps per draft program checked against the full chain.
CHECK_LAUNCHES = 8
# Full-chain memo hits needed after Step 0 before a lean draft record serves.
LEAN_CONFIRMATIONS = 1

# Registered draft CompiledFunction.
_DRAFT_PROGRAM: list = [None]
_COUNTS: dict[str, int] = {}
_LOGGED: set = set()

# Decided once at startup by log_standalone_lean_decision.
_STANDALONE_LEAN_ON: list = [False]
_STANDALONE_LEAN_CHECK: list = [False]
# Lean draft records, LRU: (DRAFT_FB_MEMO key, carry step key) -> _LeanEntry.
_LEAN: collections.OrderedDict = collections.OrderedDict()
_LEAN_CAPACITY = 32
# check mode: lean draft steps checked against the full chain, per draft key.
_LEAN_CHECKS: dict = {}


def reset() -> None:
    """Clear all registries, records and counters (for unit tests)."""
    _DRAFT_PROGRAM[0] = None
    _COUNTS.clear()
    _LOGGED.clear()
    _STANDALONE_LEAN_ON[0] = False
    _STANDALONE_LEAN_CHECK[0] = False
    _LEAN.clear()
    _LEAN_CHECKS.clear()


def standalone_lean_mode() -> str:
    """SGLANG_TPU_DSV41_LEAN_DRAFT value ("" off), validated."""
    from sglang_tpu.envs import envs as tpu_envs

    value = (tpu_envs.SGLANG_TPU_DSV41_LEAN_DRAFT.get() or "").strip()
    if value in ("", "0", "off"):
        return ""
    if value not in STANDALONE_LEAN_MODES:
        raise ValueError(
            f"SGLANG_TPU_DSV41_LEAN_DRAFT={value!r}: expected one of "
            f"{STANDALONE_LEAN_MODES} or off"
        )
    return value


def standalone_lean_on() -> bool:
    """Whether standalone LEAN_DRAFT mode is active."""
    return _STANDALONE_LEAN_ON[0]


def log_standalone_lean_decision(used: bool, why: str) -> None:
    value = standalone_lean_mode()
    _STANDALONE_LEAN_ON[0] = bool(used)
    _STANDALONE_LEAN_CHECK[0] = bool(used) and value == "check"
    logger.info(
        "[dsv41] site=lean_draft mode=%s used=%s why=%s", value or "off", used, why
    )


def register_program(compiled: Any) -> None:
    """Register the draft compile policy's direct-compiled forward."""
    _DRAFT_PROGRAM[0] = compiled


def draft_program() -> Any:
    """Registered draft CompiledFunction, or None."""
    return _DRAFT_PROGRAM[0]


def counts() -> dict[str, int]:
    """Copy of lean draft counters (for tests and diagnostics)."""
    return dict(_COUNTS)


def _count(name: str) -> None:
    _COUNTS[name] = _COUNTS.get(name, 0) + 1


def _log_once(key: tuple, message: str, *args: Any) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(message, *args)


def _bound_inputs(artifact: Any, call: tuple) -> list[torch.Tensor]:
    """Explicit tensor inputs ``artifact`` binds from ``call``, in its order."""
    _, _, planned, shared = artifact._launch_plan()
    leaves = (
        artifact._planned_tensor_inputs(call, planned)
        if shared is None
        else artifact._shared_tensor_inputs(call, shared)
    )
    if leaves is None:
        leaves = []
        artifact._append_tensor_inputs(call, leaves)
    return leaves


class _StandaloneCapture:
    """A full-chain draft launch captured under standalone LEAN_DRAFT: records
    the artifact, specialization key, bound inputs and pre-finalize output snapshot."""

    __slots__ = ("key", "artifact", "inputs", "call", "out_type", "raw_snapshot")

    def __init__(self, key, artifact, inputs, call, raw_out):
        self.key = key
        self.artifact = artifact
        self.inputs = tuple(inputs)
        self.call = call
        self.out_type = type(raw_out)
        self.raw_snapshot = _snapshot_output(raw_out)


def _snapshot_output(raw_out: Any) -> Any:
    """Snapshot an executable output container's field values BEFORE the shim's
    finalize can mutate it in place."""
    if dataclasses.is_dataclass(raw_out) and not isinstance(raw_out, type):
        return (
            "dataclass",
            tuple(
                (f.name, getattr(raw_out, f.name)) for f in dataclasses.fields(raw_out)
            ),
        )
    return ("other", tree_util.tree_flatten(raw_out))


class _StandaloneDraftRouter:
    """Scoped call router for standalone LEAN_DRAFT full-chain steps: intercepts
    the registered draft CompiledFunction, launches via bound leaves, snapshots
    its raw output before finalize, and delegates all other calls."""

    __slots__ = ("program", "capture", "launches", "previous")

    def __init__(self, program: Any):
        self.program = program
        self.capture: Optional[_StandaloneCapture] = None
        self.launches = 0
        self.previous = call_router.ROUTER[0]

    def route(self, compiled: Any, kind: str, args: tuple, kwargs: dict) -> Any:
        if compiled is self.program and kind == "call":
            self.launches += 1
            key = compiled.specialization_key(*args, **kwargs)
            artifact = compiled._get_artifact(args, kwargs)
            call = (args, kwargs)
            inputs = _bound_inputs(artifact, call)
            out = artifact(call, leaves=inputs)
            if self.capture is None:
                self.capture = _StandaloneCapture(key, artifact, inputs, call, out)
            return out
        previous = self.previous
        if previous is None:
            return call_router.NOT_ROUTED
        return previous(compiled, kind, args, kwargs)


class _LeanEntry:
    """One lean draft record: draft executable, key, recorded constants with
    ``_version``, step source slots & aliases, memo entry, row plan,
    ``dp_rows_uniform``, and finalize row-trim recipe."""

    __slots__ = (
        "artifact",
        "draft_key",
        "template",
        "inputs",
        "versions",
        "per_step",
        "slots",
        "aliases",
        "distinct_only",
        "fb_key",
        "fb_entry",
        "plan_tables",
        "plan_buffers",
        "layout",
        "dp_rows_uniform",
        "finalize",
        "confirmed",
        "launches",
    )

    def __init__(
        self,
        capture: _StandaloneCapture,
        *,
        slots,
        aliases,
        fb_key,
        fb_entry,
        plan,
        dp_rows_uniform,
        finalize,
    ):
        self.artifact = capture.artifact
        self.draft_key = capture.key
        self.template = capture.call
        self.inputs = tuple(
            None if slot >= 0 else t for t, slot in zip(capture.inputs, slots)
        )
        self.versions = tuple(None if t is None else t._version for t in self.inputs)
        self.per_step = tuple((pos, slot) for pos, slot in enumerate(slots) if slot >= 0)
        self.slots = slots
        self.aliases = aliases
        self.distinct_only = aliases == tuple(range(len(aliases)))
        self.fb_key = fb_key
        self.fb_entry = fb_entry
        self.plan_tables = plan.tables
        self.plan_buffers = plan.buffers
        self.layout = plan.layout_str
        self.dp_rows_uniform = dp_rows_uniform
        self.finalize = finalize
        self.confirmed = 0
        self.launches = 0

    def mismatch(
        self,
        capture: _StandaloneCapture,
        *,
        slots,
        aliases,
        fb_entry,
        plan,
        dp_rows_uniform,
        finalize,
        allow_new_tables: bool = True,
    ) -> Optional[str]:
        """Why a full-chain hit's capture does not repeat this record, or None."""
        if capture.artifact is not self.artifact or capture.key != self.draft_key:
            return "executable"
        if finalize != self.finalize:
            return "finalize"
        if (
            (not allow_new_tables and fb_entry is not self.fb_entry)
            or (not allow_new_tables and plan.tables is not self.plan_tables)
            or not _same_buffers(plan.buffers, self.plan_buffers)
            or plan.layout_str != self.layout
            or dp_rows_uniform != self.dp_rows_uniform
        ):
            return "memo_entry"
        if slots != self.slots or aliases != self.aliases:
            return "step_sources"
        return _const_mismatch(capture.inputs, self.inputs, self.versions)

    def bind(self, sources: Sequence[torch.Tensor]) -> Optional[list]:
        inputs = list(self.inputs)
        shapes = self.artifact.tensor_inputs_traced_shapes
        n_sources = len(sources)
        for pos, slot in self.per_step:
            if slot >= n_sources:
                return None
            tensor = sources[slot]
            if not isinstance(tensor, torch.Tensor) or tensor.shape != shapes[pos]:
                return None
            inputs[pos] = tensor
        return inputs

    def finish(self, out: Any) -> Any:
        """The chain's changes to the program's output container, on ``out``."""
        for name, rows in self.finalize:
            setattr(out, name, getattr(out, name)[:rows])
        return out

    def path(self, pos: int) -> str:
        return tree_util.keystr(self.artifact.tensor_inputs_key_paths[pos])


def _same_buffers(a: tuple, b: tuple) -> bool:
    """Two row-plan buffer tuples holding the exact same tensor objects."""
    return a is b or (len(a) == len(b) and all(x is y for x, y in zip(a, b)))


def _same_view(a: torch.Tensor, b: torch.Tensor) -> bool:
    """``a`` and ``b`` are views of one base with the same geometry."""
    return (
        a._base is not None
        and a._base is b._base
        and a.dtype == b.dtype
        and a.shape == b.shape
        and a.stride() == b.stride()
        and a.storage_offset() == b.storage_offset()
    )


def _const_mismatch(inputs, recorded, versions) -> Optional[str]:
    for pos, (t, kept, version) in enumerate(zip(inputs, recorded, versions)):
        if kept is None:
            continue
        if t is not kept and not _same_view(t, kept):
            return f"input:{pos}"
        if kept._version != version:
            return f"written:{pos}"
    return None


def _source_slots(inputs, sources) -> tuple[tuple, tuple]:
    first: dict[int, int] = {}
    for index, t in enumerate(sources):
        first.setdefault(id(t), index)
    aliases = tuple(first[id(t)] for t in sources)
    return tuple(first.get(id(t), -1) for t in inputs), aliases


def _finalize_from_fields(
    raw_fields: Sequence[tuple[str, Any]], out: Any
) -> Optional[tuple]:
    recipe = []
    for name, kept in raw_fields:
        now = getattr(out, name)
        if _same_leaves(kept, now):
            continue
        if (
            isinstance(kept, torch.Tensor)
            and isinstance(now, torch.Tensor)
            and now._base is (kept if kept._base is None else kept._base)
            and now.shape[1:] == kept.shape[1:]
            and now.shape[0] < kept.shape[0]
            and now.stride() == kept.stride()
            and now.storage_offset() == kept.storage_offset()
        ):
            recipe.append((name, now.shape[0]))
            continue
        return None
    return tuple(recipe)


def _finalize_recipe(capture: _StandaloneCapture, out: Any) -> Optional[tuple]:
    """What the draft forward's chain did to the output container the compiled
    call returned (leading-row trims in place)."""
    if type(out) is not capture.out_type:
        return None
    kind, payload = capture.raw_snapshot
    if kind == "dataclass":
        return _finalize_from_fields(payload, out)
    leaves_a, tree_a = payload
    leaves_b, tree_b = tree_util.tree_flatten(out)
    return (
        ()
        if tree_a == tree_b and all(x is y for x, y in zip(leaves_a, leaves_b))
        else None
    )


def _same_leaves(a: Any, b: Any) -> bool:
    leaves_a, tree_a = tree_util.tree_flatten(a)
    leaves_b, tree_b = tree_util.tree_flatten(b)
    return tree_a == tree_b and all(x is y for x, y in zip(leaves_a, leaves_b))


def _aliases(sources) -> tuple:
    first: dict[int, int] = {}
    return tuple(first.setdefault(id(t), index) for index, t in enumerate(sources))


_SLOT_TABLE_SOURCES_CACHE: list = [None, None]


def _slot_carry_cut_enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.envs import host_ceiling_cut_flag

    return host_ceiling_cut_flag(tpu_envs.SGLANG_TPU_DSV41_HOST_CUT_SLOT_CARRY)


def _slot_table_sources(slot_tables: Any) -> list[torch.Tensor]:
    """Device tensors (and their packed ._base upload buffers under
    LIFT_PACKED_VIEWS) from prepared SlotTables, in deterministic order."""
    if slot_tables is None:
        return []
    use_cache = _slot_carry_cut_enabled()
    if use_cache and _SLOT_TABLE_SOURCES_CACHE[0] is slot_tables:
        return _SLOT_TABLE_SOURCES_CACHE[1]
    out: list[torch.Tensor] = []

    def add(tensor: Any) -> None:
        if isinstance(tensor, torch.Tensor):
            out.append(tensor)
            if tensor._base is not None:
                out.append(tensor._base)

    add(slot_tables.full_pages_device)
    if slot_tables.swa_pages is not None:
        add(slot_tables.swa_pages)
    for ratio in sorted(slot_tables.index_pages):
        add(slot_tables.index_pages[ratio])
    if use_cache:
        _SLOT_TABLE_SOURCES_CACHE[0] = slot_tables
        _SLOT_TABLE_SOURCES_CACHE[1] = out
    return out


class LeanStep:
    """One carried busy step's draft under standalone LEAN_DRAFT: ``out`` holds
    the draft's output when the step went lean; otherwise the caller runs the
    full chain inside ``capture_scope()`` and then calls ``record(out)``."""

    __slots__ = (
        "key",
        "sources",
        "backend",
        "fb_memo",
        "fb_key",
        "counts",
        "out",
        "label",
        "standalone_probe",
        "_standalone_router",
    )

    def __init__(self, *, key, sources, backend, fb_memo, fb_key, label: str):
        from sglang_tpu.models.deepseek_v41 import attention_backend, draft_fb_memo

        self.key = key
        self.sources = sources
        self.backend = backend
        self.fb_memo = fb_memo
        self.fb_key = fb_key
        memo_stats = draft_fb_memo.STATS
        self.counts = (
            memo_stats["hit"],
            memo_stats["miss"],
            memo_stats["kept"],
            *attention_backend.row_plan_memo_counts(),
        )
        self.out = None
        self.label = label
        self.standalone_probe: Optional[tuple] = None
        self._standalone_router: Optional[_StandaloneDraftRouter] = None

    @contextlib.contextmanager
    def capture_scope(self):
        """Capture the draft's compiled launch via a scoped call router."""
        if not _STANDALONE_LEAN_ON[0]:
            yield
            return
        prog = _DRAFT_PROGRAM[0]
        if prog is None:
            yield
            return
        router = _StandaloneDraftRouter(prog)
        self._standalone_router = router
        call_router.set_router(router.route)
        try:
            yield
        finally:
            call_router.set_router(router.previous)

    def _memo_status(self) -> tuple[bool, bool]:
        """(double_hit, step0_kept) after the full draft chain ran."""
        from sglang_tpu.models.deepseek_v41 import attention_backend, draft_fb_memo

        memo_stats = draft_fb_memo.STATS
        hit, miss, kept, plan_hit, plan_miss = self.counts
        double_hit = (
            memo_stats["hit"] == hit + 1
            and memo_stats["miss"] == miss
            and attention_backend.row_plan_memo_counts() == (plan_hit + 1, plan_miss)
        )
        step0_kept = (
            memo_stats["kept"] == kept + 1
            and self.fb_memo.entry(self.fb_key) is not None
        )
        return double_hit, step0_kept

    def record(self, out: Any) -> None:
        """After the full chain returned ``out``: compare any check probe,
        then record or confirm the draft's bound inputs."""
        from sglang_tpu.models.deepseek_v41 import attention_backend

        probe, self.standalone_probe = self.standalone_probe, None
        router = self._standalone_router
        capture = (
            router.capture if router is not None and router.launches == 1 else None
        )
        if capture is None:
            return
        if probe is not None:
            _check_lean(self.label, probe, capture)
        double_hit, step0_kept = self._memo_status()
        if not double_hit and not step0_kept:
            return
        fb_entry = self.fb_memo.entry(self.fb_key)
        plan = (
            None
            if fb_entry is None
            else attention_backend.row_plan(self.backend, fb_entry.row_key)
        )
        if plan is None:
            return
        finalize = _finalize_recipe(capture, out)
        if finalize is None:
            _count("lean_unrecorded:finalize")
            _log_once(
                ("lean_finalize",),
                "[dsv41] site=lean_draft used=False why=finalize (the chain "
                "changed the draft output beyond row trims)",
            )
            return
        slots, aliases = _source_slots(capture.inputs, self.sources)
        dp_rows_uniform = self.backend.dp_rows_uniform
        entry = _LEAN.get(self.key)
        why = (
            "first"
            if entry is None
            else entry.mismatch(
                capture,
                slots=slots,
                aliases=aliases,
                fb_entry=fb_entry,
                plan=plan,
                dp_rows_uniform=dp_rows_uniform,
                finalize=finalize,
                allow_new_tables=True,
            )
        )
        probe_reanchor = probe is not None and not double_hit and step0_kept
        if why is None:
            entry.fb_entry = fb_entry
            entry.plan_tables = plan.tables
            if not probe_reanchor:
                entry.confirmed += 1
                _count("lean_confirm")
            _LEAN.move_to_end(self.key)
            return
        if entry is not None:
            _log_unstable(entry, why)
        _LEAN[self.key] = _LeanEntry(
            capture,
            slots=slots,
            aliases=aliases,
            fb_key=self.fb_key,
            fb_entry=fb_entry,
            plan=plan,
            dp_rows_uniform=dp_rows_uniform,
            finalize=finalize,
        )
        _LEAN.move_to_end(self.key)
        if len(_LEAN) > _LEAN_CAPACITY:
            _LEAN.popitem(last=False)
        _count("lean_record")


def _log_unstable(entry: _LeanEntry, why: str) -> None:
    detail = why
    kind, _, pos = why.partition(":")
    if pos:
        detail = f"{kind}:{entry.path(int(pos))}"
    _log_once(
        ("lean_unstable", detail),
        "[dsv41] site=lean_draft record_replaced why=%s confirmed=%d",
        detail,
        entry.confirmed,
    )
    _count("lean_replaced:" + kind)


class _LeanHit:
    """Zero-overhead return handle for steady-decode HOST3_FAST lean draft hits."""

    __slots__ = ("out",)

    def __init__(self, out: Any) -> None:
        self.out = out


def lean_draft(
    *,
    key: tuple,
    sources: Sequence[torch.Tensor],
    backend: Any,
    fb_memo: Any,
    fb_key: tuple,
    inputs: Any,
    spec_info: Any,
    kv_lens_cpu: Callable[[], torch.Tensor],
    policy: Any,
    label: str = "",
    longest_kv: Optional[int] = None,
) -> LeanStep | _LeanHit:
    """A carried busy step's draft under standalone ``SGLANG_TPU_DSV41_LEAN_DRAFT``.

    Appends prepared ``backend._slot_tables`` device tensors (and their packed
    ``._base`` upload buffers) to ``sources`` so lean draft survives page
    crossings without triggering the ``tables -> fb_entry -> unconfirmed`` miss
    cascade.
    """
    from sglang_tpu.envs import host3_fast_enabled

    full_sources = [*sources, *_slot_table_sources(backend._slot_tables)]
    step_label = label or f"bs{fb_key[0]}"
    if host3_fast_enabled():
        entry = _LEAN.get(key) if _STANDALONE_LEAN_ON[0] else None
        if entry is not None and entry.confirmed >= LEAN_CONFIRMATIONS:
            why, plan = _lean_stale(
                entry,
                sources=full_sources,
                backend=backend,
                fb_memo=fb_memo,
                inputs=inputs,
                spec_info=spec_info,
                kv_lens_cpu=kv_lens_cpu,
                longest_kv=longest_kv,
            )
            if why is None:
                step_inputs = entry.bind(full_sources)
                if step_inputs is not None and not (
                    _STANDALONE_LEAN_CHECK[0]
                    and _LEAN_CHECKS.get(entry.draft_key, 0) < CHECK_LAUNCHES
                ):
                    from sglang_tpu.models.deepseek_v41 import attention_backend

                    fb_memo.served_without_batch(
                        entry.fb_entry,
                        policy=policy,
                        req_pool_indices=full_sources[0],
                    )
                    attention_backend.lean_skip_metadata(
                        backend,
                        row_key=entry.fb_entry.row_key,
                        plan=plan,
                        dp_rows_uniform=entry.dp_rows_uniform,
                    )
                    raw_out = entry.artifact(None, leaves=step_inputs)
                    out = entry.finish(raw_out)
                    _count("lean_standalone")
                    _LEAN.move_to_end(key)
                    entry.launches += 1
                    _count("lean")
                    if entry.launches == 1:
                        logger.info(
                            "[dsv41] site=lean_draft used=True step=%s inputs=%d per_step=%d records=%d",
                            step_label,
                            len(step_inputs),
                            len(entry.per_step),
                            len(_LEAN),
                        )
                    return _LeanHit(out)
    step = LeanStep(
        key=key,
        sources=full_sources,
        backend=backend,
        fb_memo=fb_memo,
        fb_key=fb_key,
        label=step_label,
    )
    if not _STANDALONE_LEAN_ON[0]:
        return step
    entry = _LEAN.get(key)
    if entry is None:
        return step
    if entry.confirmed < LEAN_CONFIRMATIONS:
        _count("lean_miss:unconfirmed")
        return step
    why, plan = _lean_stale(
        entry,
        sources=full_sources,
        backend=backend,
        fb_memo=fb_memo,
        inputs=inputs,
        spec_info=spec_info,
        kv_lens_cpu=kv_lens_cpu,
        longest_kv=longest_kv,
    )
    if why is not None:
        _count("lean_miss:" + why.partition(":")[0])
        return step
    step_inputs = entry.bind(full_sources)
    if step_inputs is None:
        _count("lean_miss:sources")
        return step
    if _STANDALONE_LEAN_CHECK[0] and _LEAN_CHECKS.get(entry.draft_key, 0) < CHECK_LAUNCHES:
        step.standalone_probe = (entry, step_inputs)
        return step
    from sglang_tpu.models.deepseek_v41 import attention_backend

    fb_memo.served_without_batch(
        entry.fb_entry, policy=policy, req_pool_indices=full_sources[0]
    )
    attention_backend.lean_skip_metadata(
        backend,
        row_key=entry.fb_entry.row_key,
        plan=plan,
        dp_rows_uniform=entry.dp_rows_uniform,
    )
    raw_out = entry.artifact(None, leaves=step_inputs)
    step.out = entry.finish(raw_out)
    _count("lean_standalone")
    _LEAN.move_to_end(key)
    entry.launches += 1
    _count("lean")
    if entry.launches == 1:
        logger.info(
            "[dsv41] site=lean_draft used=True step=%s inputs=%d per_step=%d records=%d",
            step_label,
            len(step_inputs),
            len(entry.per_step),
            len(_LEAN),
        )
    return step


def _lean_stale(
    entry,
    *,
    sources,
    backend,
    fb_memo,
    inputs,
    spec_info,
    kv_lens_cpu,
    longest_kv: Optional[int] = None,
):
    """(why the record cannot serve this step, None) or (None, the row plan)."""
    from sglang_tpu.experimental.speculative.idle_step import in_idle_step
    from sglang_tpu.models.deepseek_v41 import attention_backend

    if (
        _slot_carry_cut_enabled()
        and entry.distinct_only
        and len(sources) == len(entry.aliases)
    ):
        if len({id(t) for t in sources}) != len(sources):
            return "step_sources", None
    elif _aliases(sources) != entry.aliases:
        return "step_sources", None
    fb_entry = fb_memo.entry(entry.fb_key)
    if fb_entry is not entry.fb_entry:
        return "fb_entry", None
    if fb_entry.inputs is not inputs or fb_entry.spec_info is not spec_info:
        return "fb_inputs", None
    if in_idle_step():
        return "idle", None
    why, plan = attention_backend.lean_row_plan(
        backend,
        row_key=fb_entry.row_key,
        slots=fb_entry.row_slots,
        seq_lens_cpu=None if longest_kv is not None else kv_lens_cpu(),
        allow_new_tables=True,
        longest_kv=longest_kv,
    )
    if why is not None:
        return "row_plan_" + why, None
    if (
        not _same_buffers(plan.buffers, entry.plan_buffers)
        or plan.layout_str != entry.layout
    ):
        return "row_plan", None
    return None, plan


def _check_lean(label: str, probe: tuple, capture: _StandaloneCapture) -> None:
    """Compare a lean draft probe's inputs against the full chain's bound draft
    inputs; raise on any difference."""
    entry, inputs = probe
    checks = _LEAN_CHECKS[entry.draft_key] = _LEAN_CHECKS.get(entry.draft_key, 0) + 1
    same = (
        capture.artifact is entry.artifact
        and capture.key == entry.draft_key
        and len(inputs) == len(capture.inputs)
        and all(a is b or _same_view(a, b) for a, b in zip(capture.inputs, inputs))
    )
    _count("lean_checks")
    logger.info(
        "[dsv41] site=lean_draft_check step=%s check=%d inputs_equal=%s",
        label,
        checks,
        same,
    )
    if not same:
        diff = [
            entry.path(pos)
            for pos, (a, b) in enumerate(zip(capture.inputs, inputs))
            if not (a is b or _same_view(a, b))
        ]
        raise RuntimeError(
            f"LEAN_DRAFT check: the full chain bound other draft inputs at {diff[:8]}"
        )
