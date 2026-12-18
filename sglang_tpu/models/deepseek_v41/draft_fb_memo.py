# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_DRAFT_FB_MEMO: the STEP_START_IN_DRAFT draft forward's
ForwardBatch, its loaded copy and its row-plan key, reused across steps of one
bucket and slot set.

With STEP_START_IN_DRAFT the draft batch's device fields are per-bucket
placeholders and its metadata's row fields are deferred to the draft program
(attention_backend._deferred_rows_metadata). Between two draft forwards with the
same bucket, live count, slots and slot tables only PER_STEP_FIELDS and the
step-start carry change.

A miss runs the plain chain and records on the way: the batch forward_draft_rows
built (before ModelRunner writes to it), that batch again at
EagerRunner.load_batch (what replace() copies), the loaded copy after the compile
policy's prepare_forward_batch with the padding prepare recorded on spec_info, and
the row-plan memo key of the metadata build. The entry is kept once the row-plan
memo holds a plan for that key on the same slot tables.

A hit builds both batches from the records: the per-step fields, the carry and the
init fields prepare left as replace() copied them (ModelRunner's writes included)
come from this step's batch, list and dict values are copied, the rest is the
record. It skips prepare (re-recording spec_info's padding and submitting a
deferred slot tensor where prepare would) and the row-plan key build. The row-plan
memo's own checks (slot table versions, ring floors, KV-length bound, warm set)
and the fresh metadata object still run per forward; a stale plan falls back to
the full build on the same batch.

A change of bucket, live count, slots, offset, width, slot tables object (page
crossing, slot re-use, a longer KV bound), placeholders or spec_info is a miss;
host rows, an idle step or attention DP are never recorded.
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import logging
from typing import Any, Optional

import msgspec

from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang_tpu.compilation.compiled_forward_shim import _REAL_B_KEY, _REAL_Q_KEY
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.speculative.idle_step import in_idle_step
from sglang_tpu.fused_eager import _defers_now, pending, submit
from sglang_tpu.models.deepseek_v41.draft_step_start import (
    CARRIED_ATTRS,
    carry_batch_attrs,
)

logger = logging.getLogger(__name__)

# The batch attribute that carries a _Recording or a hit _Entry through one draft
# forward: forward_draft_rows, load_batch, prepare, the metadata build (pops it).
MARK = "_tpu_draft_fb_memo"

# What forward_draft_rows sets from this step's values (the carry aside); the
# rest of its batch is a function of the memo key.
PER_STEP_FIELDS = (
    "seq_lens_cpu",
    "seq_lens_sum",
    "extend_prefix_lens_cpu",
    "req_pool_indices",
    "req_pool_indices_cpu",
    "num_token_non_padded",
)
# Entries per draft worker (LRU); arbitrary, one per bucket and slot set in use.
_CAPACITY = 8

STATS: dict = {
    "hit": 0,
    "miss": 0,
    # Draft forwards never recorded, or recordings not kept.
    "bypass": 0,
    "kept": 0,
    "logged_hit": False,
    "last_miss": "",
}


class _Entry(msgspec.Struct, frozen=True):
    memo: Any
    key: tuple
    inputs: Any
    spec_info: Any
    tables: Any
    # forward_draft_rows' batch, without the per-step fields and the carry.
    batch: dict
    # The prepared loaded copy, without from_batch and the carry.
    loaded: dict
    # Init fields the loaded copy takes from this step's batch.
    from_batch: tuple
    batch_copied: tuple
    loaded_copied: tuple
    padding: dict
    row_key: tuple
    row_slots: tuple


class _PrepFields(msgspec.Struct, frozen=True):
    """The batch fields DraftFbMemo.refresh_prep reads."""

    req_pool_indices: Any
    spec_info: Any


class _Recording(msgspec.Struct):
    memo: Any
    key: tuple
    inputs: Any
    spec_info: Any
    tables: Any
    batch: dict
    at_load: Optional[dict] = None
    loaded: Optional[dict] = None
    from_batch: tuple = ()
    padding: Optional[dict] = None


def new_memo() -> Optional["DraftFbMemo"]:
    """The draft worker's memo, or None with the flag off (process configuration)."""
    if not tpu_envs.SGLANG_TPU_DSV41_DRAFT_FB_MEMO.get():
        return None
    logger.info("[dsv41] site=draft_fb_memo enabled=True")
    return DraftFbMemo()


@functools.cache
def _init_fields() -> tuple:
    """ForwardBatch's init fields: what replace() copies."""
    return tuple(f.name for f in dataclasses.fields(ForwardBatch) if f.init)


def _containers(d: dict) -> tuple:
    return tuple(name for name, v in d.items() if isinstance(v, (list, dict, set)))


def _new_batch(d: dict) -> ForwardBatch:
    batch = object.__new__(ForwardBatch)
    batch.__dict__ = d
    return batch


class FbMemo:
    """Entries of one memo (LRU) and what the shared chain hooks below ask of it:
    its stats, the fields a hit sets from the step's batch, and the prepare work a
    hit redoes."""

    per_step_fields: tuple = ()

    def __init__(self, *, stats: dict) -> None:
        self.stats = stats
        self._entries: collections.OrderedDict = collections.OrderedDict()

    def refresh_prep(self, policy, batch) -> None:
        """What a hit's prepare_forward_batch still does after the padding record."""
        raise NotImplementedError

    def _keep(self, rec: _Recording, *, row_key: tuple, row_slots: tuple) -> None:
        entry = _Entry(
            memo=self,
            key=rec.key,
            inputs=rec.inputs,
            spec_info=rec.spec_info,
            tables=rec.tables,
            batch=rec.batch,
            loaded=rec.loaded,
            from_batch=rec.from_batch,
            batch_copied=_containers(rec.batch),
            loaded_copied=_containers(rec.loaded),
            padding=rec.padding,
            row_key=row_key,
            row_slots=row_slots,
        )
        self._entries[rec.key] = entry
        self._entries.move_to_end(rec.key)
        if len(self._entries) > _CAPACITY:
            self._entries.popitem(last=False)
        self.stats["kept"] += 1

    def _drop(self, entry: _Entry) -> None:
        if self._entries.get(entry.key) is entry:
            del self._entries[entry.key]


class DraftFbMemo(FbMemo):
    """One draft worker's entries, keyed by (bucket, live count, width, offset,
    switches, host slots)."""

    per_step_fields = PER_STEP_FIELDS

    def __init__(self) -> None:
        super().__init__(stats=STATS)

    def reuse(
        self,
        *,
        backend: Any,
        key: tuple,
        inputs: Any,
        spec_info: Any,
        per_step: dict,
        step_start_carry: tuple,
    ) -> Optional[ForwardBatch]:
        """This step's draft batch from the entry for ``key``, or None (a miss: the
        caller builds it and passes it to ``record``)."""
        if in_idle_step():
            return None
        key = (*key, tuple(per_step["req_pool_indices_cpu"].tolist()))
        entry = self._entries.get(key)
        if entry is None:
            why = "first"
        elif entry.inputs is not inputs or entry.spec_info is not spec_info:
            why = "inputs"
        elif backend._slot_tables is not entry.tables:
            why = "tables"
        else:
            d = dict(entry.batch)
            for name in entry.batch_copied:
                d[name] = d[name].copy()
            d.update(per_step)
            batch = _new_batch(d)
            batch.tpu_step_start = step_start_carry
            d[MARK] = entry
            self._entries.move_to_end(key)
            STATS["hit"] += 1
            _log(True, "hit")
            return batch
        if entry is not None:
            del self._entries[key]
        STATS["miss"] += 1
        _log(False, why)
        return None

    def record(
        self,
        batch: ForwardBatch,
        *,
        backend: Any,
        key: tuple,
        inputs: Any,
        spec_info: Any,
    ) -> None:
        """Mark a miss's freshly built draft batch to be recorded along the chain."""
        tables = backend._slot_tables
        if tables is None or in_idle_step() or is_dp_attention_enabled():
            self.stats["bypass"] += 1
            return
        key = (*key, tuple(batch.req_pool_indices_cpu.tolist()))
        template = dict(batch.__dict__)
        for name in (*PER_STEP_FIELDS, *CARRIED_ATTRS):
            template.pop(name, None)
        batch.__dict__[MARK] = _Recording(
            memo=self,
            key=key,
            inputs=inputs,
            spec_info=spec_info,
            tables=tables,
            batch=template,
        )

    def entry(self, key: tuple) -> Optional[_Entry]:
        """The entry for ``key`` (reuse's key with the host slots), or None."""
        return self._entries.get(key)

    def served_without_batch(self, entry: _Entry, *, policy, req_pool_indices) -> None:
        """SGLANG_TPU_DSV41_LEAN_DRAFT: a forward served from
        ``entry`` without building its batches. What a hit does outside them:
        the entry kept as most recent, spec_info's padding record and
        refresh_prep."""
        self._entries.move_to_end(entry.key)
        entry.spec_info.record_padding(**entry.padding)
        self.refresh_prep(
            policy,
            _PrepFields(req_pool_indices=req_pool_indices, spec_info=entry.spec_info),
        )

    def refresh_prep(self, policy, batch) -> None:
        # _pad_batch_fields submits its fields where it defers (_defers_now) and
        # LAUNCH_PREP_CUT its outputs; of those only the slot tensor and spec_info's
        # hidden states can still be deferred.
        deferred = pending(
            (batch.req_pool_indices, getattr(batch.spec_info, "hidden_states", None))
        )
        if deferred and (policy._launch_prep_cut or _defers_now()):
            submit(deferred)


def load_batch(original, runner, batch, *args, **kwargs):
    """EagerRunner.load_batch (under its AROUND hook): a hit's loaded copy from the
    entry; else the original, with a recording carried onto the copy."""
    mark = batch.__dict__.pop(MARK, None)
    if mark is None:
        return original(runner, batch, *args, **kwargs)
    if isinstance(mark, _Entry):
        return _loaded_from(mark, runner, batch)
    mark.at_load = dict(batch.__dict__)
    loaded = original(runner, batch, *args, **kwargs)
    # Templates stand for replace(); the registry copy (not on TPU) is not one.
    if runner._eager_registry is None and loaded is not batch:
        loaded.__dict__[MARK] = mark
    else:
        mark.memo.stats["bypass"] += 1
    return loaded


def _loaded_from(entry: _Entry, runner, batch) -> ForwardBatch:
    src = batch.__dict__
    d = dict(entry.loaded)
    for name in entry.loaded_copied:
        d[name] = d[name].copy()
    for name in entry.from_batch:
        d[name] = src[name]
    loaded = _new_batch(d)
    # The plugin's AFTER hook on load_batch, which this copy did not go through.
    carry_batch_attrs(loaded, runner, batch)
    d[MARK] = entry
    return loaded


def prepared(policy, batch) -> bool:
    """Whether the compile policy's prepare_forward_batch may return at once: a
    hit, whose loaded copy is already prepared. What prepare does outside the
    batch is redone: spec_info's padding record and the memo's refresh_prep (for
    the draft, the submit of a deferred slot tensor: the placeholders and the
    cached count scalar are buffers by then)."""
    entry = batch.__dict__.get(MARK)
    if not isinstance(entry, _Entry):
        return False
    batch.spec_info.record_padding(**entry.padding)
    entry.memo.refresh_prep(policy, batch)
    return True


def after_prepare(batch) -> None:
    """A recording's loaded copy, now prepared: keep it, unless prepare rebound a
    per-step field (then the entry could not set it from the step's batch)."""
    rec = batch.__dict__.get(MARK)
    if not isinstance(rec, _Recording) or rec.at_load is None:
        return
    d = dict(batch.__dict__)
    del d[MARK]
    at_load = rec.at_load
    from_batch = tuple(
        name
        for name in _init_fields()
        if name in d and name in at_load and d[name] is at_load[name]
    )
    if not set(rec.memo.per_step_fields) <= set(from_batch):
        del batch.__dict__[MARK]
        rec.memo.stats["bypass"] += 1
        return
    for name in (*from_batch, *CARRIED_ATTRS):
        d.pop(name, None)
    rec.loaded = d
    rec.from_batch = from_batch
    # DecoderTpuCompilePolicy.prepare_forward_batch's record, from the same values.
    rec.padding = dict(
        logical_batch_size=getattr(batch, _REAL_B_KEY),
        physical_batch_size=int(batch.seq_lens.shape[0]),
        logical_num_tokens=getattr(batch, _REAL_Q_KEY),
        physical_num_tokens=int(batch.input_ids.shape[0]),
    )


def row_plan_key(mark) -> Optional[tuple]:
    """A hit's row-plan memo (key, host slots, why); None for a recording (the
    backend builds the key)."""
    if isinstance(mark, _Entry):
        return mark.row_key, mark.row_slots, ""
    return None


def planned(mark, *, plans: dict, key, slots, slot_tables) -> None:
    """After the metadata build: keep a recording whose metadata has a row plan
    for these slot tables; drop a hit's entry whose plan the row-plan memo lost."""
    if isinstance(mark, _Entry):
        if key not in plans:
            mark.memo._drop(mark)
        return
    plan = plans.get(key) if key is not None else None
    if (
        plan is None
        or plan.tables is not slot_tables
        or mark.tables is not slot_tables
        or mark.loaded is None
    ):
        mark.memo.stats["bypass"] += 1
        return
    mark.memo._keep(mark, row_key=key, row_slots=slots)


def _log(used: bool, why: str) -> None:
    """Cumulative engagement line: the first forward, the first hit, every 1000th."""
    s = STATS
    if not used:
        s["last_miss"] = why
    total = s["hit"] + s["miss"]
    first_hit = used and not s["logged_hit"]
    if total == 1 or first_hit or total % 1000 == 0:
        s["logged_hit"] = s["logged_hit"] or used
        logger.info(
            "[dsv41] site=draft_fb_memo used=%s hit=%d miss=%d bypass=%d kept=%d "
            "last_miss=%s",
            s["hit"] > 0,
            s["hit"],
            s["miss"],
            s["bypass"],
            s["kept"],
            s["last_miss"] or "-",
        )
