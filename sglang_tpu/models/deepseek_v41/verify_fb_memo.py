# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_VERIFY_FB_MEMO: the target verify's ForwardBatch, its loaded
copy and its row-plan key, reused across verifies of one bucket and slot set.

Between two verifies with the same bucket, live count, slots, requests, width,
rows-in-trace mode and slot tables only the fields _per_step sets change: the
draft tokens, positions, cache slots, lengths, Engram rows, spec_info and
sampling_info. Everything else init_new, set_bucket_dp_metadata,
set_live_verify_rows and the compile policy's prepare build is a function of
that key (CPU harness: test_dsv41_verify_chain_harness).

A miss runs the plain build and records on the way, through draft_fb_memo's
chain hooks (EagerRunner.load_batch, the compile policy's prepare, the row-plan
key of the metadata build). A recording whose prepare rebound a per-step field
(serving uploads a host field to the device) is not kept: on serving's c4 path
those fields are device tensors at the bucket already. A hit sets the per-step
fields from this verify's view, skips init_new, load_batch's copy, prepare and the
row-plan key; per verify it still uploads a per-step field left on the host,
runs cut_launch_prep (SGLANG_TPU_DSV41_LAUNCH_PREP_CUT) and re-records spec_info's
padding. The row-plan memo's own checks (slot table versions, ring floors,
KV-length bound) and the fresh metadata object still run per forward; a stale
plan falls back to the full build on the same batch.

Host rows, an idle step, attention DP, linear attention, LoRA, M-RoPE,
multimodal inputs and watermarking are never recorded.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import torch

from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang_tpu.experimental.speculative.idle_step import in_idle_step
from sglang_tpu.fused_eager import _defers_now, pending, submit, submit_pending
from sglang_tpu.models.deepseek_v41.draft_fb_memo import (
    MARK,
    FbMemo,
    _new_batch,
    _Recording,
)
from sglang_tpu.models.deepseek_v41.draft_step_start import CARRIED_ATTRS

logger = logging.getLogger(__name__)

# init_new's fields copied from the ScheduleBatch view that follow this verify.
_FROM_VIEW = (
    "input_ids",
    "req_pool_indices",
    "seq_lens",
    "out_cache_loc",
    "seq_lens_sum",
    "seq_lens_cpu",
    "orig_seq_lens",
    "out_cache_loc_dsv4",
    "engram_history",
    "engram_staged_rows",
    "input_embeds",
    "replace_embeds",
    "replace_positions",
    "sampling_info",
    "spec_info",
)
PER_STEP_FIELDS = (
    *_FROM_VIEW,
    "req_pool_indices_cpu",
    "max_seq_len_host",
    "positions",
    "attention_kv_len_lower_bound",
)
# The per-step tensors _upload_host_padded_inputs uploads while on the host.
_UPLOADED = (
    "input_ids",
    "positions",
    "out_cache_loc",
    "input_embeds",
    "seq_lens",
    "orig_seq_lens",
    "req_pool_indices",
)

STATS: dict = {"hit": 0, "miss": 0, "bypass": 0, "kept": 0, "last_miss": ""}


def new_memo(*, log_interval: int) -> "VerifyFbMemo":
    logger.info(
        "[dsv41] site=verify_fb_memo enabled=True log_interval=%d", log_interval
    )
    return VerifyFbMemo(log_interval=log_interval)


def memo_key(
    view: Any, *, live_bs: int, width: int, rows_in_trace: bool
) -> Optional[tuple]:
    """(bucket, live count, width, rows-in-trace, host slots, request ids); None
    without host slots (not a bucket view)."""
    if view.req_pool_indices_cpu is None:
        return None
    return (
        int(view.seq_lens.shape[0]),
        live_bs,
        width,
        rows_in_trace,
        tuple(view.req_pool_indices_cpu.tolist()),
        tuple(req.rid for req in view.reqs),
    )


def _per_step(view: Any) -> dict:
    """The per-step fields as init_new sets them from ``view`` (a TARGET_VERIFY)."""
    d = {name: getattr(view, name) for name in _FROM_VIEW}
    if d["seq_lens_sum"] is None and d["seq_lens_cpu"] is not None:
        # init_new's backfill, onto the view as it does.
        view.seq_lens_sum = d["seq_lens_sum"] = int(d["seq_lens_cpu"].sum())
    reqs = view.reqs
    d.update(
        req_pool_indices_cpu=getattr(view, "req_pool_indices_cpu", None),
        max_seq_len_host=getattr(view, "max_seq_len_host", None),
        positions=view.spec_info.positions,
        attention_kv_len_lower_bound=(
            reqs[0].kv.kv_committed_len if len(reqs) == 1 else None
        ),
    )
    return d


def _recordable(forward_batch: ForwardBatch) -> bool:
    """No per-step value outside PER_STEP_FIELDS: no M-RoPE positions, watermark
    history or mamba tracking. Text-only mm_inputs (prepare pads the list to the
    bucket) are a function of the key."""
    mm_inputs = forward_batch.mm_inputs
    return (
        (mm_inputs is None or all(x is None for x in mm_inputs))
        and forward_batch.mrope_positions is None
        and forward_batch.watermark_prompt_tail_ids is None
        and forward_batch.watermark_context_hash_history is None
        and forward_batch.mamba_track_indices is None
    )


class VerifyFbMemo(FbMemo):
    """One spec worker's verify entries, keyed by memo_key."""

    per_step_fields = PER_STEP_FIELDS

    def __init__(self, *, log_interval: int) -> None:
        super().__init__(stats=STATS)
        self._log_interval = max(1, log_interval)

    def reuse(self, *, backend: Any, view: Any, key: tuple) -> Optional[ForwardBatch]:
        """This verify's batch from the entry for ``key``, or None (a miss: the
        caller builds it and passes it to ``record``)."""
        entry = self._entries.get(key)
        if entry is None:
            why = "first"
        elif backend._slot_tables is not entry.tables:
            why = "tables"
        else:
            d = dict(entry.batch)
            for name in entry.batch_copied:
                d[name] = d[name].copy()
            d.update(_per_step(view))
            batch = _new_batch(d)
            d[MARK] = entry
            self._entries.move_to_end(key)
            self.stats["hit"] += 1
            self._log()
            return batch
        if entry is not None:
            del self._entries[key]
        self.stats["miss"] += 1
        self.stats["last_miss"] = why
        self._log()
        return None

    def record(self, forward_batch: ForwardBatch, *, backend: Any, key: tuple) -> None:
        """Mark a miss's freshly built verify batch to be recorded along the chain."""
        tables = backend._slot_tables
        if (
            tables is None
            or in_idle_step()
            or is_dp_attention_enabled()
            or not _recordable(forward_batch)
        ):
            self.stats["bypass"] += 1
            return
        template = dict(forward_batch.__dict__)
        for name in (*PER_STEP_FIELDS, *CARRIED_ATTRS):
            template.pop(name, None)
        forward_batch.__dict__[MARK] = _Recording(
            memo=self,
            key=key,
            inputs=None,
            spec_info=None,
            tables=tables,
            batch=template,
        )

    def entry(self, key: tuple) -> Optional[Any]:
        """The entry for ``key``, or None; read only."""
        return self._entries.get(key)

    def served_lean(self, entry: Any, *, policy, prep_tensors: tuple) -> None:
        """SGLANG_TPU_DSV41_LEAN_VERIFY: a verify served from ``entry`` without
        building its batch. What a hit does here besides the batch (the caller
        records spec_info's padding): the entry kept as most recent and
        refresh_prep's submit of the per-step tensors still deferred
        (``prep_tensors``: those of _UPLOADED, then spec_info's hidden states).
        The lean caller binds only device tensors, so nothing is uploaded."""
        self._entries.move_to_end(entry.key)
        if policy._launch_prep_cut:
            submit_pending(prep_tensors)
            return
        deferred = pending(prep_tensors)
        if deferred and _defers_now():
            submit(deferred)

    def refresh_prep(self, policy, batch) -> None:
        # Uploads nothing on serving's device rows; on host fields it repeats the
        # plain prep's uploads and their host mirror records.
        if policy._is_host_padded_batch(batch):
            for name in _UPLOADED:
                value = batch.__dict__[name]
                if isinstance(value, torch.Tensor) and value.device.type == "cpu":
                    policy._upload_field(batch, name, value)
        if policy._launch_prep_cut:
            policy.cut_launch_prep(batch)
            return
        deferred = pending(
            (
                *(batch.__dict__[name] for name in _UPLOADED),
                getattr(batch.spec_info, "hidden_states", None),
            )
        )
        if deferred and _defers_now():
            submit(deferred)

    def _log(self) -> None:
        """Cumulative engagement line: the first verify, then every log_interval."""
        s = self.stats
        total = s["hit"] + s["miss"]
        if total != 1 and total % self._log_interval:
            return
        logger.info(
            "[dsv41] site=verify_fb_memo used=%s hit=%d miss=%d bypass=%d kept=%d "
            "hit_rate=%.3f last_miss=%s",
            s["hit"] > 0,
            s["hit"],
            s["miss"],
            s["bypass"],
            s["kept"],
            s["hit"] / total,
            s["last_miss"] or "-",
        )
