# SPDX-License-Identifier: Apache-2.0
"""Scheduler side of decoder SWA bounded replay on TPU (decoder_replay.py).

The backend needs, per extend forward, each request's full fill length (the
``prompt`` row rule) and every DP rank's decoder row count (the shared decoder
row bucket). Core carries neither, so these hooks attach them as plain
attributes:

- ``ScheduleBatch.decoder_fill_lens``: set by ``prepare_for_extend``, cleared by
  ``convert_decode_to_extend`` (its rows keep each extend's end), carried by
  ``copy``; ``ForwardBatch.init_new`` copies it for extend batches, and
  ``EagerRunner.load_batch`` (which rebuilds the ForwardBatch from its
  dataclass fields) carries the ForwardBatch attributes to the batch the model
  runs.
- ``global_decoder_rows``: one extra MLP-sync column (this rank's
  ``scheduled_decoder_rows``) while ``prepare_mlp_sync_batch_raw`` runs with a
  decoder-replay backend; the gathered column lands on the synced batch and its
  ForwardBatch. Without a sync (or a skipped gather) it stays None and the
  compile policy falls back to the token bucket under DP.
- ``deepseek_v4._scatter_tail_rows``: a DecoderTail's full layout starts zeroed,
  so rows the decoder skipped (and the logits processor may still read) are
  defined.
- ``is_tpu_sampled_in_batch`` (SGLANG_TPU_DSV41_WRITER_IN_TAIL only): one more
  MLP-sync column after the decoder rows, 1 when some request of this rank's
  batch (or a MIXED step's attached verify batch) samples; the gathered max
  lands on the synced batch, so every DP rank picks the same verify program
  (block_spec_worker._dp_tail_writer_variant). Flag off: no column, rows as
  before. Unsynced batches read True there (never assume peers greedy).
"""

from __future__ import annotations

import threading
from typing import Optional

from sglang.srt.model_executor.forward_batch_info import ForwardBatch

# ForwardBatch attributes these hooks set (as engram_host declares its own):
# defaults for forwards built without them. ScheduleBatch readers use getattr.
ForwardBatch.decoder_fill_lens = None
ForwardBatch.global_decoder_rows = None
# The shared decoder row bucket the compile policy picks for a forward.
ForwardBatch.decoder_rows_bucket = None

_SYNC = threading.local()


def _pending_rows() -> Optional[int]:
    return getattr(_SYNC, "rows", None)


def _pending_sampled() -> Optional[int]:
    return getattr(_SYNC, "sampled", None)


def _batch_samples(batch) -> bool:
    from sglang_tpu.models.deepseek_v41.vocab_parallel_head import production_top1

    if not production_top1():
        # WRITER_IN_TAIL's column: whether any request samples.
        sampling_info = getattr(batch, "sampling_info", None)
        return bool(sampling_info is not None and not sampling_info.is_all_greedy)
    if batch is None:
        return False
    if getattr(batch, "return_logprob", False) or getattr(batch, "has_grammar", False):
        return True
    sampling_info = getattr(batch, "sampling_info", None)
    if sampling_info is None:
        return False
    from sglang_tpu.sampler import can_use_greedy_top1

    return not can_use_greedy_top1(batch, sampling_info)


def _local_sampled(batch) -> Optional[int]:
    """WRITER_IN_TAIL / production VERIFY_TOP1's column value for this rank
    (None: neither on)."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.vocab_parallel_head import (
        production_top1,
        verify_top1_wanted,
    )

    if not (
        tpu_envs.SGLANG_TPU_DSV41_WRITER_IN_TAIL.get()
        or (production_top1() and verify_top1_wanted())
    ):
        return None
    return int(
        _batch_samples(batch)
        or _batch_samples(getattr(batch, "mixed_verify_batch", None))
    )


def _extra_columns(rows, sampled) -> list:
    """The columns these hooks append, in order: decoder rows, then sampled."""
    return [v for v in (rows, sampled) if v is not None]


def _local_decoder_rows(model_runner, batch) -> Optional[int]:
    backend = getattr(model_runner, "attn_backend", None)
    if not getattr(backend, "decoder_replay", False):
        return None
    if batch is not None and batch.forward_mode.is_prebuilt():
        batch = None
    folds = (
        batch is not None
        and getattr(batch, "encoder_swa_reset", None) is not None
        and getattr(backend, "folds_encoder_swa_replay", False)
    )
    return int(backend.scheduled_decoder_rows(batch, folds=folds))


def sync_decoder_rows(original, local_batch, model_runner, *args, **kwargs):
    """AROUND dp_attn.prepare_mlp_sync_batch_raw: send this rank's decoder rows
    as one more MLP-sync column for the duration of the call."""
    _SYNC.rows = _local_decoder_rows(model_runner, local_batch)
    _SYNC.sampled = _local_sampled(local_batch)
    try:
        return original(local_batch, model_runner, *args, **kwargs)
    finally:
        _SYNC.rows = None
        _SYNC.sampled = None


def _with_columns(tensor, values: list):
    if not values:
        return tensor
    import torch

    return torch.cat([tensor, tensor.new_tensor(values)])


def local_tensor_with_decoder_rows(result, *args, **kwargs):
    """AFTER MLPSyncBatchInfo._get_local_tensor."""
    return _with_columns(result, _extra_columns(_pending_rows(), _pending_sampled()))


def fallback_tensor_with_decoder_rows(result, *args, **kwargs):
    """AFTER MLPSyncBatchInfo._get_fallback_tensor (an idle slot: 0 rows, not
    sampling)."""
    rows, sampled = _pending_rows(), _pending_sampled()
    return _with_columns(
        result,
        _extra_columns(None if rows is None else 0, None if sampled is None else 0),
    )


def gathered_columns(info, cols) -> None:
    """Set the gathered extra columns on ``info`` from the [dp, width] rows'
    columns ``cols`` (the tensor path's or mlp_sync_pyints' list path's)."""
    rows, sampled = _pending_rows(), _pending_sampled()
    n_extra = len(_extra_columns(rows, sampled))
    info.global_decoder_rows = None if rows is None else list(cols[len(cols) - n_extra])
    info.is_tpu_sampled_in_batch = None if sampled is None else bool(max(cols[-1]))


def gathered_decoder_rows(result, info, *args, **kwargs):
    """AFTER MLPSyncBatchInfo.all_gather."""
    if _pending_rows() is None and _pending_sampled() is None:
        info.global_decoder_rows = None
        info.is_tpu_sampled_in_batch = None
        return result
    gathered_columns(info, info.tp0_info_cpu.T.tolist())
    return result


def local_decoder_rows(result, info, *args, **kwargs):
    """AFTER MLPSyncBatchInfo.finalize_local."""
    rows, sampled = _pending_rows(), _pending_sampled()
    info.global_decoder_rows = None if rows is None else [rows]
    info.is_tpu_sampled_in_batch = None if sampled is None else bool(sampled)
    return result


def batch_decoder_rows(result, batch, mlp_sync_info, *args, **kwargs):
    """AFTER dp_attn._update_gather_batch."""
    batch.global_decoder_rows = getattr(mlp_sync_info, "global_decoder_rows", None)
    sampled = getattr(mlp_sync_info, "is_tpu_sampled_in_batch", None)
    if sampled is not None:
        batch.is_tpu_sampled_in_batch = sampled
    elif hasattr(batch, "is_tpu_sampled_in_batch"):
        # No column this sync (flag off, or a skipped gather): a reused batch
        # must not keep an earlier step's vote (readers then default to True).
        del batch.is_tpu_sampled_in_batch
    return result


def record_fill_lens(result, batch, *args, **kwargs):
    """AFTER ScheduleBatch.prepare_for_extend."""
    from sglang.srt.runtime_context import get_exec

    if get_exec().features.enable_decoder_swa_bounded_replay:
        batch.decoder_fill_lens = [len(r.full_untruncated_fill_ids) for r in batch.reqs]
    return result


def drop_fill_lens(result, batch, *args, **kwargs):
    """AFTER ScheduleBatch.convert_decode_to_extend."""
    batch.decoder_fill_lens = None
    return result


def copy_decoder_fields(result, batch, *args, **kwargs):
    """AFTER ScheduleBatch.copy."""
    result.decoder_fill_lens = getattr(batch, "decoder_fill_lens", None)
    result.global_decoder_rows = getattr(batch, "global_decoder_rows", None)
    if hasattr(batch, "is_tpu_sampled_in_batch"):
        result.is_tpu_sampled_in_batch = batch.is_tpu_sampled_in_batch
    return result


def forward_batch_decoder_fields(result, *args, **kwargs):
    """AFTER ForwardBatch.init_new (a classmethod: ``args`` start with the class)."""
    batch = kwargs.get("batch")
    if batch is None:
        batch = args[1] if args and isinstance(args[0], type) else args[0]
    # Extend batches only: a decode batch DP turns into an extend keeps each
    # row (its extend end stands in for the fill length).
    result.decoder_fill_lens = (
        getattr(batch, "decoder_fill_lens", None)
        if batch.forward_mode.is_extend()
        else None
    )
    result.global_decoder_rows = getattr(batch, "global_decoder_rows", None)
    return result


_FORWARD_BATCH_FIELDS = (
    "decoder_fill_lens",
    "global_decoder_rows",
    "decoder_rows_bucket",
)


def carry_decoder_fields(result, runner, forward_batch, *args, **kwargs):
    """AFTER EagerRunner.load_batch: the runner hands the model a new
    ForwardBatch (``dataclasses.replace`` or its static buffers), which keeps
    dataclass fields only; carry these attributes over to it."""
    if result is not None and result is not forward_batch:
        for name in _FORWARD_BATCH_FIELDS:
            value = getattr(forward_batch, name, None)
            if value is not None:
                setattr(result, name, value)
    return result


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.models.deepseek_v41.decoder_replay import (
        clear_full_layout_head,
        keep_backend_late_layer_dp,
        lockstep_late_layer_dp_counts,
        scatter_decoder_rows,
        scatter_dspark_capture,
        skip_empty_decoder,
        start_tail_after_last_source,
    )

    sync = "sglang.srt.managers.scheduler_components.dp_attn."
    info = sync + "MLPSyncBatchInfo."
    schedule = "sglang.srt.managers.schedule_batch.ScheduleBatch."
    return [
        (sync + "prepare_mlp_sync_batch_raw", sync_decoder_rows, HookType.AROUND),
        (info + "_get_local_tensor", local_tensor_with_decoder_rows, HookType.AFTER),
        (
            info + "_get_fallback_tensor",
            fallback_tensor_with_decoder_rows,
            HookType.AFTER,
        ),
        (info + "all_gather", gathered_decoder_rows, HookType.AFTER),
        (info + "finalize_local", local_decoder_rows, HookType.AFTER),
        (sync + "_update_gather_batch", batch_decoder_rows, HookType.AFTER),
        (schedule + "prepare_for_extend", record_fill_lens, HookType.AFTER),
        (schedule + "convert_decode_to_extend", drop_fill_lens, HookType.AFTER),
        (schedule + "copy", copy_decoder_fields, HookType.AFTER),
        (
            "sglang.srt.model_executor.forward_batch_info.ForwardBatch.init_new",
            forward_batch_decoder_fields,
            HookType.AFTER,
        ),
        (
            "sglang.srt.model_executor.runner.eager_runner.EagerRunner.load_batch",
            carry_decoder_fields,
            HookType.AFTER,
        ),
        (
            "sglang.srt.models.deepseek_v4.DeepseekV4Model.__init__",
            start_tail_after_last_source,
            HookType.AFTER,
        ),
        (
            "sglang.srt.models.deepseek_common.decoder_swa_bounded_replay"
            ".late_layer_dp_counts",
            lockstep_late_layer_dp_counts,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.deepseek_common.decoder_swa_bounded_replay"
            ".enter_late_layer_dp",
            keep_backend_late_layer_dp,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.deepseek_v4.DeepseekV4Model"
            "._forward_layers_hc_pre_from_prev",
            skip_empty_decoder,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.deepseek_v4.DeepseekV4Model.forward",
            scatter_dspark_capture,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM.forward",
            clear_full_layout_head,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.deepseek_v4._scatter_tail_rows",
            scatter_decoder_rows,
            HookType.AROUND,
        ),
    ] + _tail_at_source_hook_specs()


def _tail_at_source_hook_specs():
    """SGLANG_TPU_DSV41_TAIL_AT_SOURCE only: the bucket-0 fast path's all-row source
    KV write reads the layer loop's final mHC state (decoder_replay.skip_empty_decoder)."""
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.models.deepseek_v41.decoder_replay import (
        record_final_hc_state,
        tail_at_source_enabled,
    )

    if not tail_at_source_enabled():
        return []
    from sglang_tpu.models.deepseek_v41 import decoder_replay

    # Plugin load (outside any forward): model init checks it under the env.
    decoder_replay._HC_STATE_HOOK_REGISTERED = True
    return [
        (
            "sglang.srt.models.deepseek_v4_mhc.HcState.materialized",
            record_final_hc_state,
            HookType.AROUND,
        )
    ]
