"""SGLANG_TPU_LEAN_FORWARD_ISOLATION: cheaper Scheduler._forward_isolation.

Why: the upstream context manager snapshots every ScheduleBatch field through
     ``dataclasses.fields``. On the overlap path it does this twice: once itself,
     once in ``record_batch_in_overlap``. On exit it ``setattr``s all 101 fields
     back. That is scheduler-thread Python on every forward, which matters when
     the host paces the step (the TP8 layout at 1 live request).
How: AROUND Scheduler._forward_isolation, registered only with the env set
     (the wrapped callable is the fallback, so no unwrapping is needed).
     For spec batches it takes one snapshot through a per-class attrgetter and
     reuses it as the overlap record (with the post-swap sampling_info, as
     upstream records it). On exit it sets back only the fields that no longer
     hold their snapshot object; for a plain dataclass (no ``__setattr__``) the
     skipped assignments are no-ops. Batch state, record slot, slot contents and
     deferred release match upstream. Fallbacks to the upstream code:
  * the hooked _forward_isolation is not exactly the upstream @contextmanager
    adapter over the pinned source, or record_batch_in_overlap is wrapped or its
    source no longer matches the pinned digest (upstream changed; re-verify,
    re-pin), or the source cannot be read;
  * the scheduler's bound record_batch_in_overlap is not the upstream function
    bound to this scheduler (instance or subclass override, or a hook wraps it):
    that method is called;
  * non-spec batches, where upstream snapshots only sampling_info;
  * a field deleted during the forward: every field is set back.
Upstream PR or issue: not filed. The cheap form (one shared snapshot, restore
     only changed fields) would belong in Scheduler._forward_isolation itself.
Remove when: upstream _forward_isolation stops the full snapshot and the
     setattr-all restore.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import logging
from contextlib import contextmanager
from operator import attrgetter, itemgetter

from sglang_tpu.envs import host3_fast_enabled

logger = logging.getLogger(__name__)

# sha256 of inspect.getsource() of the upstream methods this hook reproduces.
PINNED_SOURCE = {
    "_forward_isolation": "1b3afb2200527f7285cc8ec9dd0950a190e174fddd5dccd2c19ec5ac8c98ada9",
    "record_batch_in_overlap": "e10cfd7e08f2e29ef0504c32a7b0bd717d3193589731b6ecfcc1555a8284a716",
}

_GETTERS: dict[type, tuple[tuple[str, ...], attrgetter, itemgetter, int]] = {}
_CHECKED: dict[int, bool] = {}  # id(original _forward_isolation) -> lean allowed
_state = {"upstream_record": None, "record_checked": False, "logged": False}
_MISSING = object()


def source_digest(fn) -> str:
    """sha256 of fn's source text (callers check the wrapper shape first)."""
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()


def _iso_supported(original) -> bool:
    """The hooked callable must be exactly the upstream @contextmanager adapter:
    one __wrapped__ level onto a plain generator function with the pinned source."""
    ok = _CHECKED.get(id(original))
    if ok is None:
        try:
            gen = getattr(original, "__wrapped__", None)
            ok = (
                gen is not None
                and inspect.isgeneratorfunction(gen)
                and not hasattr(gen, "__wrapped__")
                and source_digest(gen) == PINNED_SOURCE["_forward_isolation"]
            )
        except Exception:  # source unavailable: never inline
            ok = False
        if not ok:
            logger.warning(
                "[tpu] site=lean_forward_isolation used=False why=upstream_changed"
            )
        _CHECKED[id(original)] = ok
    return ok


def _upstream_record():
    """The upstream record_batch_in_overlap function, or None when it is wrapped,
    changed or its source is unavailable (then the bound method is always called)."""
    if not _state["record_checked"]:
        _state["record_checked"] = True
        try:
            from sglang.srt.managers.scheduler import Scheduler

            rec = Scheduler.__dict__["record_batch_in_overlap"]
            if not hasattr(rec, "__wrapped__") and (
                source_digest(rec) == PINNED_SOURCE["record_batch_in_overlap"]
            ):
                _state["upstream_record"] = rec
        except Exception:
            _state["upstream_record"] = None
    return _state["upstream_record"]


def _getter(cls):
    entry = _GETTERS.get(cls)
    if entry is None:
        names = tuple(f.name for f in dataclasses.fields(cls))
        entry = (
            names,
            attrgetter(*names),
            itemgetter(*names),
            names.index("sampling_info"),
        )
        _GETTERS[cls] = entry
    return entry


def _record(scheduler, batch, values, si_index, upstream_record):
    """Scheduler.record_batch_in_overlap with the caller's snapshot."""
    bound = scheduler.record_batch_in_overlap
    if (
        upstream_record is None
        or getattr(bound, "__func__", None) is not upstream_record
        or getattr(bound, "__self__", None) is not scheduler
    ):
        bound(batch)
        return
    attr_snapshot = list(values)
    attr_snapshot[si_index] = batch.sampling_info
    scheduler.batch_record_ct = (scheduler.batch_record_ct + 1) % 2
    retired = scheduler.batch_record_buf[scheduler.batch_record_ct]
    scheduler.batch_record_buf[scheduler.batch_record_ct] = [batch, attr_snapshot]
    if (
        retired is not None
        and scheduler.uocr_runtime is not None
        and scheduler.uocr_runtime.overlap_release is not None
    ):
        scheduler.uocr_runtime.overlap_release.defer(retired)


@contextmanager
def _lean(self, batch, overlap, upstream_record):
    names, get, _, si_index = _getter(type(batch))
    values = get(batch)
    sched_sampling_info = values[si_index]
    if sched_sampling_info is not None:
        batch.sampling_info = sched_sampling_info.copy_for_forward()
    if overlap:
        _record(self, batch, values, si_index, upstream_record)
    try:
        yield
    finally:
        try:
            current = get(batch)
        except AttributeError:  # a field was deleted: set every field back
            for name, old in zip(names, values):
                setattr(batch, name, old)
        else:
            for name, old, cur in zip(names, values, current):
                if cur is not old:
                    setattr(batch, name, old)


class _FastLeanIsolation:
    """Zero-generator, dict-snapshot Scheduler._forward_isolation under HOST3_FAST=1.

    Uses ``itemgetter(*names)(batch.__dict__)`` (single C call on the instance
    dict) instead of ``attrgetter`` + generator frame setup, preserving exact
    snapshot order, overlap record contents, and deleted-field restoration.
    """

    __slots__ = (
        "_sched",
        "_batch",
        "_overlap",
        "_upstream_record",
        "_names",
        "_values",
        "_dict",
    )

    def __init__(self, sched, batch, overlap: bool, upstream_record) -> None:
        self._sched = sched
        self._batch = batch
        self._overlap = overlap
        self._upstream_record = upstream_record
        self._names = None
        self._values = None
        self._dict = None

    def __enter__(self) -> None:
        batch = self._batch
        names, get, dget, si_index = _getter(type(batch))
        bdict = getattr(batch, "__dict__", None)
        if bdict is not None:
            try:
                values = dget(bdict)
            except KeyError:
                values = get(batch)
                bdict = None
        else:
            values = get(batch)
        self._names = names
        self._values = values
        self._dict = bdict
        sched_sampling_info = values[si_index]
        if sched_sampling_info is not None:
            batch.sampling_info = sched_sampling_info.copy_for_forward()
        if self._overlap:
            _record(self._sched, batch, values, si_index, self._upstream_record)

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        batch = self._batch
        names = self._names
        values = self._values
        bdict = self._dict
        if bdict is not None:
            dget = bdict.get
            for name, old in zip(names, values):
                cur = dget(name, _MISSING)
                if cur is not old:
                    if cur is _MISSING:
                        # A field was deleted during forward: restore all fields.
                        for n, v in zip(names, values):
                            setattr(batch, n, v)
                        return
                    setattr(batch, name, old)
            return
        try:
            current = _getter(type(batch))[1](batch)
        except AttributeError:
            for name, old in zip(names, values):
                setattr(batch, name, old)
        else:
            for name, old, cur in zip(names, values, current):
                if cur is not old:
                    setattr(batch, name, old)


def lean_forward_isolation(original, self, batch, *, overlap: bool):
    """AROUND Scheduler._forward_isolation; ``original`` is the hooked callable."""
    if batch.spec_algorithm.is_none() or not _iso_supported(original):
        return original(self, batch, overlap=overlap)
    if not _state["logged"]:
        _state["logged"] = True
        logger.info("[tpu] site=lean_forward_isolation used=True")
    if host3_fast_enabled():
        return _FastLeanIsolation(self, batch, overlap, _upstream_record())
    return _lean(self, batch, overlap, _upstream_record())


def hook_specs() -> list[tuple]:
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.envs import envs

    if not envs.SGLANG_TPU_LEAN_FORWARD_ISOLATION.get():
        return []
    return [
        (
            "sglang.srt.managers.scheduler.Scheduler._forward_isolation",
            lean_forward_isolation,
            HookType.AROUND,
        )
    ]
