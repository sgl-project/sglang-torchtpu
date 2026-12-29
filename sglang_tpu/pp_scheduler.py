# SPDX-License-Identifier: Apache-2.0
"""Scheduler-side pieces of TPU pipeline parallelism: the transport a
scheduler drives (the hand-off wave and its retained control sends), and the
decode transfer consensus over it."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable, List, Optional

import torch
from torch import nn

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.managers.scheduler_components.backend_extension import (
    PipelineTransferStatus as PPDecodeTransferStatus,
)
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.pp_buffered import (
    PPBufferedHandoff,
    build_pp_buffered_handoff,
    hbm_reserve_bytes,
)
from sglang_tpu.pp_wave import (
    PPWave,
    build_pp_wave,
    num_relayed_aux_slots,
    pp_transfer_hidden_size,
    pp_transfer_rows,
)

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch

logger = logging.getLogger(__name__)


def resolve_buffered_send_depth(
    *,
    pp_async_batch_depth: int,
    max_receives: int,
    warn: bool = False,
) -> int:
    """Resolve the outgoing send queue depth for ``PPBufferedHandoff`` so KV
    HBM reservation and runtime hand-off construction always agree.

    Under ``PPBufferedHandoff``, the last pipeline stage pops its deferred
    output queue (and triggers Raiden ``early_close``) for micro-batch ``m``
    only when it receives ``m + pp_async_batch_depth`` from the preceding
    stage. Upstream stages block in ``_queue_send(m + d - 1)`` behind send
    completion of ``m + d - 1 - send_depth``, and receive posting blocks behind
    ``m + d - max_receives`` (hardware ceiling: 8 receive flags minus 1 spare).
    Keeping ``send_depth >= pp_async_batch_depth`` and
    ``pp_async_batch_depth <= max_receives`` avoids starving last-stage
    output collection and ``early_close``.

    This helper preserves ``SGLANG_TPU_PP_BUFFERED_SEND_DEPTH`` as configured
    so memory-tight non-last PP stages do not silently lose KV capacity; when
    ``warn=True`` it logs actionable warnings for under-sized configurations.

    Args:
        pp_async_batch_depth: Scheduler ``--pp-async-batch-depth`` (>= 1).
        max_receives: Outstanding receive-flag cap
            (``SGLANG_TPU_PP_BUFFERED_MAX_RECEIVES``, 1..7).
        warn: Emit warnings when ``send_depth < pp_async_batch_depth`` or
            ``pp_async_batch_depth > max_receives``.

    Returns:
        The resolved ``SGLANG_TPU_PP_BUFFERED_SEND_DEPTH`` integer.
    """
    send_depth = int(tpu_envs.SGLANG_TPU_PP_BUFFERED_SEND_DEPTH.get())
    batch_depth = max(1, int(pp_async_batch_depth))
    recv_cap = max(1, int(max_receives))
    if warn:
        if batch_depth > recv_cap:
            logger.warning(
                "pp_async_batch_depth=%d exceeds "
                "SGLANG_TPU_PP_BUFFERED_MAX_RECEIVES=%d; receive-flag "
                "backpressure will delay last-stage output collection and "
                "Raiden early_close. Keep pp_async_batch_depth <= %d.",
                batch_depth,
                recv_cap,
                recv_cap,
            )
        if send_depth < batch_depth:
            recommended = min(batch_depth, recv_cap)
            logger.warning(
                "SGLANG_TPU_PP_BUFFERED_SEND_DEPTH=%d is smaller than "
                "pp_async_batch_depth=%d; upstream _queue_send stalls can "
                "delay last-stage output collection and Raiden early_close. "
                "Set SGLANG_TPU_PP_BUFFERED_SEND_DEPTH=%d if non-last PP "
                "stages have HBM headroom.",
                send_depth,
                batch_depth,
                recommended,
            )
    return send_depth


def resolve_buffered_live_receives(
    *,
    max_receives: int,
    has_next: bool,
) -> int | None:
    """Resolve the runtime cap on simultaneously live posted receives.

    Decoupling runtime live receives from ``SGLANG_TPU_PP_BUFFERED_MAX_RECEIVES``
    lets the memory-tight last pipeline stage (carrying ``lm_head``, draft
    weights/KV/programs, and lacking outgoing send-queue backpressure when pure
    chunks skip output comm) bound dynamic landing + ``_from_wire`` HBM without
    shrinking the conservative KV reservation floor.

    ``SGLANG_TPU_PP_BUFFERED_LAST_STAGE_LIVE_RECEIVES`` defaults to ``2``
    (double-buffered overlap). When unset, that default is clamped to
    ``min(default, global_live, max_receives)`` so lowering ``MAX_RECEIVES=1``
    or ``LIVE_RECEIVES=1`` never clashes with the default.

    Args:
        max_receives: Hardware/KV-budget receive cap (``1..7``).
        has_next: Whether this stage sends to a downstream stage
            (``False`` on the last PP stage).

    Returns:
        An integer in ``[1, max_receives]`` when a live-receive cap applies to
        this stage, or ``None`` to preserve legacy un-decoupled behavior
        (``live_receives == max_receives``).
    """
    recv_cap = int(max_receives)
    global_raw = tpu_envs.SGLANG_TPU_PP_BUFFERED_LIVE_RECEIVES.get()
    if global_raw is not None:
        global_live = int(global_raw)
        if not 1 <= global_live <= recv_cap:
            raise ValueError(
                f"SGLANG_TPU_PP_BUFFERED_LIVE_RECEIVES={global_live} must be "
                f"within [1, {recv_cap}] "
                "(bounded by SGLANG_TPU_PP_BUFFERED_MAX_RECEIVES)"
            )
    else:
        global_live = None

    if has_next:
        return global_live

    last_field = tpu_envs.SGLANG_TPU_PP_BUFFERED_LAST_STAGE_LIVE_RECEIVES
    last_raw = last_field.get()
    if last_field.is_set():
        if last_raw is None:
            return global_live
        live = int(last_raw)
        if not 1 <= live <= recv_cap:
            raise ValueError(
                f"SGLANG_TPU_PP_BUFFERED_LAST_STAGE_LIVE_RECEIVES={live} must be "
                f"within [1, {recv_cap}] "
                "(bounded by SGLANG_TPU_PP_BUFFERED_MAX_RECEIVES)"
            )
        return live

    if last_raw is None:
        return global_live
    upper = recv_cap if global_live is None else min(recv_cap, global_live)
    return min(int(last_raw), upper)


def _check_aux_capture_relay(model: nn.Module) -> None:
    """Raise when Eagle3 or DFlash/DSpark capture layers sit before the last
    stage of a model whose forward does not relay them through PPProxyTensors."""
    if getattr(model, "relays_pp_aux_hidden_states", False):
        return
    layer_model = model.model
    missing = [
        layer_id
        for layer_id in layer_model.layers_to_capture
        if not layer_model.start_layer <= layer_id < layer_model.end_layer
    ]
    if missing:
        raise NotImplementedError(
            f"Aux hidden state capture layers {missing} are not on the last "
            f"pipeline stage (layers {layer_model.start_layer}.."
            f"{layer_model.end_layer - 1}), and {type(model).__name__} does not "
            "relay aux hidden states across stages. Pick draft capture layers "
            "inside the last stage, or run without pipeline parallelism."
        )


def _check_buffered_supported() -> None:
    """Raise for configurations whose forwards pad to a shape a stage cannot
    derive from its own batch, which the buffered hand-off's receives must know first."""
    from sglang.srt.layers.cp.base import get_cp_strategy
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled

    unsupported = []
    if is_dp_attention_enabled():
        unsupported.append("DP attention")
    if get_cp_strategy() is not None:
        unsupported.append("prefill context parallelism")
    if unsupported:
        raise NotImplementedError(
            "SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF does not support "
            f"{' or '.join(unsupported)}: their forwards pad to a shape agreed "
            "with other ranks, which a stage cannot size its receive for. Unset "
            "it to use the lockstep wave."
        )


def build_scheduler_pp_wave(
    *, model_runner, pp_group, stage_group, world_group
) -> tuple[PPWave | PPBufferedHandoff, Optional[Any]]:
    """The stage's hand-off, the lockstep wave or, with
    SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF, the buffered hand-off; sized to the largest
    batch a compiled forward can hand on. Also returns the stream PP output copies
    run on, or None to keep the scheduler's."""
    from sglang_tpu.compilation.decoder_compile_policy import (
        DecoderTpuCompilePolicy,
    )
    from sglang_tpu.compilation.recompilation_checker import (
        snapshot_recompilation_baseline,
    )

    policy = model_runner.compile_policy
    assert isinstance(policy, DecoderTpuCompilePolicy), type(policy)
    aux_config = model_runner.spec_aux_config
    if aux_config.eagle_use_aux_hidden_state or aux_config.dflash_use_aux_hidden_state:
        _check_aux_capture_relay(model_runner.model)
    num_aux = num_relayed_aux_slots(aux_config, model_runner.model)
    dtype = getattr(model_runner.model, "pp_transfer_dtype", model_runner.dtype)
    hidden = pp_transfer_hidden_size(model_runner.model_config)
    # An aux capture slot is one layer's hidden state, not every mHC stream.
    aux_hidden = model_runner.model_config.hidden_size
    if tpu_envs.SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF.get():
        _check_buffered_supported()
        max_receives = tpu_envs.SGLANG_TPU_PP_BUFFERED_MAX_RECEIVES.get()
        server_args = getattr(model_runner, "server_args", None)
        batch_depth = getattr(server_args, "pp_async_batch_depth", 1) or 1
        has_prev = pp_group.rank_in_group > 0
        has_next = pp_group.rank_in_group < pp_group.world_size - 1
        send_depth = resolve_buffered_send_depth(
            pp_async_batch_depth=batch_depth,
            max_receives=max_receives,
            warn=getattr(pp_group, "rank", 0) == 0,
        )
        live_receives = resolve_buffered_live_receives(
            max_receives=max_receives,
            has_next=has_next,
        )
        if has_prev and live_receives is not None and live_receives < batch_depth:
            logger.info(
                "buffered hand-off stage %d/%d: capping live posted receives to "
                "%d (max_receives=%d, pp_async_batch_depth=%d) to bound dynamic "
                "landing + _from_wire HBM while keeping the KV reservation floor",
                pp_group.rank_in_group,
                pp_group.world_size,
                live_receives,
                max_receives,
                batch_depth,
            )
        wave = build_pp_buffered_handoff(
            pp_group=pp_group,
            world_group=world_group,
            max_rows=policy.max_padded_tokens(),
            hidden=hidden,
            num_aux=num_aux,
            dtype=dtype,
            aux_dtype=model_runner.dtype,
            aux_hidden=aux_hidden,
            device=torch.device(model_runner.device),
            depth=send_depth,
            max_receives=max_receives,
            live_receives=live_receives,
            rows_of=lambda batch: pp_transfer_rows(
                model_runner.model, pp_forward_rows(model_runner, batch)
            ),
        )
        assert policy.t_bucketer is not None and policy.b_bucketer is not None
        wave.check_hbm(_zero_residual_rows(policy.t_bucketer, policy.b_bucketer))
    else:
        wave = build_pp_wave(
            pp_group=pp_group,
            stage_group=stage_group,
            world_group=world_group,
            rows=policy.max_padded_tokens(),
            hidden=hidden,
            num_aux=num_aux,
            dtype=dtype,
            aux_dtype=model_runner.dtype,
            aux_hidden=aux_hidden,
            device=torch.device(model_runner.device),
        )
    # A forward hands on its token bucket, or its batch bucket when decoding.
    assert policy.t_bucketer is not None and policy.b_bucketer is not None
    wave.warmup_merge(
        {
            pp_transfer_rows(model_runner.model, rows)
            for rows in (*policy.t_bucketer.buckets, *policy.b_bucketer.buckets)
        }
    )
    comm_stream = None
    device = torch.device(model_runner.device)
    if device.type != "cpu":
        # torch_tpu compiles asynchronously; the checker must not count the warmups.
        torch.accelerator.synchronize()
        try:
            info = torch.accelerator.get_memory_info(device)
            free_b = int(info["free"] if isinstance(info, dict) else info[0])
            total_b = int(info["total"] if isinstance(info, dict) else info[1])
            logger.info(
                "PP stage %d/%d hand-off ready: free HBM %.2f GiB / %.2f GiB",
                pp_group.rank_in_group,
                pp_group.world_size,
                free_b / (1 << 30),
                total_b / (1 << 30),
            )
        except Exception:
            pass
        # Blocking CPU copies synchronize their stream. Keep PP output copies
        # off the stream that has already queued the next forward and wave.
        comm_stream = torch.get_device_module(device).Stream(
            device=torch.accelerator.current_device_index()
        )
    snapshot_recompilation_baseline()
    return wave, comm_stream


def _zero_residual_rows(t_bucketer: Any, b_bucketer: Any) -> int:
    """Rows of the zero residuals the buffered hand-off keeps, one per row
    count a forward hands on: its token bucket, or its batch bucket when
    decoding."""
    return sum({*t_bucketer.buckets, *b_bucketer.buckets})


def buffered_handoff_reserve_bytes(
    *,
    model: nn.Module,
    model_config: Any,
    model_dtype: torch.dtype,
    server_args: Any,
    spec_aux_config: Any,
    pp_rank: int | None = None,
    pp_size: int | None = None,
) -> int:
    """The buffered hand-off's worst-case device memory (hbm_reserve_bytes),
    from what the KV budget knows before the compile policy and the hand-off
    exist; the hand-off checks the same bound at start-up (check_hbm)."""
    from sglang_tpu.compilation.decoder_compile_policy import forward_bucketers

    t_bucketer, b_bucketer = forward_bucketers(
        server_args, context_len=model_config.context_len
    )
    has_prev = pp_rank is None or pp_rank > 0
    has_next = pp_rank is None or pp_size is None or pp_rank < pp_size - 1
    max_receives = tpu_envs.SGLANG_TPU_PP_BUFFERED_MAX_RECEIVES.get()
    send_depth = resolve_buffered_send_depth(
        pp_async_batch_depth=getattr(server_args, "pp_async_batch_depth", 1) or 1,
        max_receives=max_receives,
        warn=False,
    )
    live_receives = resolve_buffered_live_receives(
        max_receives=max_receives,
        has_next=has_next,
    )
    return hbm_reserve_bytes(
        max_rows=max(t_bucketer.max_val, b_bucketer.max_val),
        hidden=pp_transfer_hidden_size(model_config),
        num_aux=num_relayed_aux_slots(spec_aux_config, model),
        dtype=getattr(model, "pp_transfer_dtype", model_dtype),
        aux_dtype=model_dtype,
        depth=send_depth,
        max_receives=max_receives,
        live_receives=live_receives,
        zero_residual_rows=_zero_residual_rows(t_bucketer, b_bucketer),
        aux_hidden=model_config.hidden_size,
        has_prev=has_prev,
        has_next=has_next,
    )


def pp_forward_rows(model_runner: Any, batch: ScheduleBatch) -> int:
    """The padded token count of the forward ``batch`` runs, as the compiled
    forward pads it (DecoderTpuCompilePolicy.prepare_forward_batch); every
    stage derives the same count from the same batch."""
    policy = model_runner.compile_policy
    real_b = len(batch.reqs)
    if batch.forward_mode.is_decode() and batch.spec_info is None:
        real_q = real_b
    elif batch.input_ids is not None:
        real_q = int(batch.input_ids.shape[0])
    else:
        real_q = int(batch.extend_num_tokens)
    return policy.forward_rows(batch.forward_mode, real_q, real_b, batch.spec_info)


def decode_transfer_status(
    queue: Any, previous: Optional[PPDecodeTransferStatus]
) -> PPDecodeTransferStatus:
    """This stage's transfer poll folded into the previous stages' status:
    terminals are shared by every stage and a failure seen by any stage is a
    failure."""
    polls = (
        queue._poll_with_staging()
        if queue.enable_staging
        else queue._poll_with_metadata_gate()
    )
    items = list(queue.queue.items())
    terminal_rids = [
        item.req.rid
        for item, poll in zip(items, polls)
        if poll in (KVPoll.Success, KVPoll.Failed)
    ]
    failed_rids = [
        item.req.rid for item, poll in zip(items, polls) if poll == KVPoll.Failed
    ]
    if previous is not None:
        terminal_rids = sorted(set(previous.terminal_rids) & set(terminal_rids))
        failed_rids = sorted(set(previous.failed_rids) | set(failed_rids))
    return PPDecodeTransferStatus(terminal_rids, failed_rids)


def abort_failed_receivers(queue: Any, failed_rids: List[str]) -> None:
    """Fail this stage's copies of transfers that failed on any stage."""
    failed = set(failed_rids)
    for decode_req in queue.queue.items():
        if decode_req.req.rid not in failed:
            continue
        receiver = decode_req.kv_receiver
        if getattr(receiver, "group_failure_requires_drain", False):
            receiver.quiesce_group_failure()
        else:
            receiver.abort()


class TpuPipelineTransport:
    """The stage hand-off a scheduler drives over ICI, plus the host control
    sends it retains and the decode transfer consensus it carries."""

    def __init__(self, wave: Any, depth: int, comm_stream: Optional[Any] = None):
        self.wave = wave
        # The stream PP output copies run on; None keeps the scheduler's.
        self.comm_stream = comm_stream
        # One slot per micro-batch: a slot's control sends stay referenced until
        # the slot is reused, since the ring owns their serialized buffers.
        self.control_work: List[List[Any]] = [[] for _ in range(depth)]
        self.control_slot = 0
        # Host-side counters for PP0 empty-slot pacing under PPBufferedHandoff.
        self.batches_launched = 0
        self.batches_collected = 0
        self.outputs_sent = 0
        self.empty_streak = 0

    @property
    def hands_off_after_launch(self) -> bool:
        # Only the buffered hand-off sends right after its forward is launched.
        return getattr(self.wave, "hands_off_after_launch", False)

    def begin_iteration(self, has_forward: bool) -> None:
        if has_forward:
            self.batches_launched += 1
            self.empty_streak = 0
        else:
            self.empty_streak += 1
        self.wave.begin_iteration(has_forward)

    def receive_batch(self, batch: ScheduleBatch):
        return self.wave.receive_batch(batch)

    @property
    def forwards(self) -> int:
        return self.wave.forwards

    @property
    def sent(self) -> int:
        return self.wave.sent

    def end_iteration(self, tensors, *, wait_for_room: bool = True) -> None:
        # Only the buffered hand-off can postpone its send-capacity wait.
        if wait_for_room:
            self.wave.end_iteration(tensors)
        else:
            self.wave.end_iteration(tensors, wait_for_room=False)

    def wait_send_slot(self) -> None:
        self.wave.wait_send_slot()

    def begin_control_step(
        self, slot: int, commit_work: Callable[[List[Any]], None]
    ) -> None:
        """Retire the control sends of micro-batch ``slot`` before reusing it."""
        commit_work(self.control_work[slot])
        self.control_slot = slot

    def retain_control_work(self, work: List[Any]) -> List[Any]:
        """Keep ``work`` until its slot is reused; nothing is left to wait on now.
        One-step acknowledgments prevent trailing ranks from launching ICI when
        a drained pipeline starts another wave."""
        self.control_work[self.control_slot].extend(work)
        return []

    def decode_transfer_status(
        self, queue: Any, previous: Optional[PPDecodeTransferStatus]
    ) -> PPDecodeTransferStatus:
        return decode_transfer_status(queue, previous)

    def release_transfer_status(
        self, queue: Any, status: PPDecodeTransferStatus
    ) -> dict[str, bool]:
        """Fail this stage's copies of the transfers that failed on any stage, and
        return {rid: failed} for the transfers every stage concluded."""
        abort_failed_receivers(queue, status.failed_rids)
        failed = set(status.failed_rids)
        return {rid: rid in failed for rid in status.terminal_rids}
