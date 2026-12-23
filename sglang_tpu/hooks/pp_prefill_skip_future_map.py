# SPDX-License-Identifier: Apache-2.0
"""Skip dead future_map relay/stash ops on TPU disaggregated PP prefill.

Why: A disaggregated PP prefill worker never runs decode or mixed-chunk steps
     that gather from ``future_map.output_tokens_buf``. Still calling
     ``Scheduler._relay_forward_payload`` on the last stage and
     ``self.future_map.stash(...)`` inside ``Scheduler._pp_prep_batch_result``
     on every stage launches dead ``index_copy_`` device ops (and runtime PJRT
     compiles per unpadded live micro-batch size on TPU) on every final prefill
     chunk.
How: (1) AROUND ``Scheduler._relay_forward_payload`` returns early on TPU PP
     disaggregated prefill (when ``_pp_wave`` is active, ``beam_tail`` and
     ``uocr_runtime`` are unused, and either ``next_draft_input is None`` or
     the spec algorithm is DFlash family, whose PD prefill seeds only host
     bonus tokens and never reads ``future_map``).
     (2) AROUND ``Scheduler._pp_prep_batch_result`` suppresses the dead
     ``self.future_map.stash`` call during ``_pp_prep_batch_result`` when
     ``_pp_wave`` is active on disaggregated prefill and ``_pp_spec_relay`` is
     off, preserving the rest of ``_pp_prep_batch_result`` unchanged.
Upstream PR or issue: sgl-project/sglang-torchtpu#3069.
Remove when: PR #3069 (or equivalent upstream seam skipping future_map relay
     and stash on PD prefill) lands in core ``scheduler.py`` and
     ``scheduler_pp_mixin.py``.
"""

from __future__ import annotations

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.plugins.hook_registry import HookType


def _is_tpu_pp_disagg_prefill(scheduler) -> bool:
    return (
        getattr(scheduler, "_pp_wave", None) is not None
        and getattr(scheduler, "disaggregation_mode", None)
        == DisaggregationMode.PREFILL
    )


def _noop_stash(*args, **kwargs) -> None:
    return None


def skip_pd_prefill_relay_forward_payload(
    original,
    scheduler,
    batch,
    future_indices,
    batch_result,
):
    """Skip dead ``future_map`` relay on TPU PP disaggregated prefill."""
    if (
        _is_tpu_pp_disagg_prefill(scheduler)
        and getattr(batch, "beam_tail", None) is None
        and getattr(scheduler, "uocr_runtime", None) is None
        and (
            getattr(batch_result, "next_draft_input", None) is None
            or (
                getattr(batch, "spec_algorithm", None) is not None
                and batch.spec_algorithm.is_dflash_family()
            )
        )
    ):
        return None
    return original(scheduler, batch, future_indices, batch_result)


def skip_pd_prefill_prep_batch_result_stash(
    original,
    scheduler,
    batch,
    mb_metadata,
    pp_outputs,
):
    """Suppress dead ``future_map.stash`` in ``_pp_prep_batch_result`` on TPU PD prefill."""
    future_map = getattr(scheduler, "future_map", None)
    if (
        future_map is None
        or not _is_tpu_pp_disagg_prefill(scheduler)
        or getattr(scheduler, "_pp_spec_relay", False)
    ):
        return original(scheduler, batch, mb_metadata, pp_outputs)

    had_instance_stash = "stash" in getattr(future_map, "__dict__", {})
    prev_stash = future_map.__dict__.get("stash") if had_instance_stash else None
    future_map.stash = _noop_stash
    try:
        return original(scheduler, batch, mb_metadata, pp_outputs)
    finally:
        if had_instance_stash:
            future_map.stash = prev_stash
        else:
            future_map.__dict__.pop("stash", None)


def hook_specs() -> list[tuple]:
    return [
        (
            "sglang.srt.managers.scheduler.Scheduler._relay_forward_payload",
            skip_pd_prefill_relay_forward_payload,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler._pp_prep_batch_result",
            skip_pd_prefill_prep_batch_result_stash,
            HookType.AROUND,
        ),
    ]
