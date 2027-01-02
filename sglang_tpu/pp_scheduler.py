# SPDX-License-Identifier: Apache-2.0
"""Scheduler-side pieces of TPU pipeline parallelism: the transport a
scheduler drives (the hand-off wave and its retained control sends), and the
decode transfer consensus over it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, List, NamedTuple, Optional

import torch
from torch import nn

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.managers.scheduler_components.backend_extension import (
    PipelineTransferStatus as PPDecodeTransferStatus,
)
from sglang_tpu import pp_wire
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


class WireTilesStatus(NamedTuple):
    """This rank's view of SGLANG_TPU_PP_WIRE_TILES."""

    enabled: bool
    # Why this rank refuses the table; the hand-off raises on every rank.
    refusal: str | None


def _wire_tiles_status(model: Any, hidden: int) -> WireTilesStatus:
    """Whether the activation travels tile-ordered (SGLANG_TPU_PP_WIRE_TILES names
    an order and the model encodes and decodes it in its forward,
    ``pp_wire_tiles``), or why this rank refuses the table. The buffered
    hand-off raises a refusal on every rank together (build_pp_buffered_handoff)."""
    try:
        if not pp_wire.wire_tiles_configured():
            return WireTilesStatus(False, None)
    except ValueError as exc:
        return WireTilesStatus(False, str(exc))
    if not pp_wire.model_hands_on_wire_tiles(model):
        return WireTilesStatus(
            False,
            f"SGLANG_TPU_PP_WIRE_TILES is set but {type(model).__name__} does not "
            "hand on its activation in the tile-ordered wire (pp_wire_tiles)",
        )
    width_refusal = pp_wire.wire_width_refusal(hidden)
    if width_refusal is not None:
        return WireTilesStatus(False, width_refusal)
    return WireTilesStatus(True, None)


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
    wire_tiles = _wire_tiles_status(model_runner.model, hidden)
    if tpu_envs.SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF.get():
        _check_buffered_supported()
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
            depth=tpu_envs.SGLANG_TPU_PP_BUFFERED_SEND_DEPTH.get(),
            rows_of=lambda batch: pp_transfer_rows(
                model_runner.model, pp_forward_rows(model_runner, batch)
            ),
            wire_tiles=wire_tiles.enabled,
            wire_tiles_error=wire_tiles.refusal,
        )
        assert policy.t_bucketer is not None and policy.b_bucketer is not None
        wave.check_hbm(_zero_residual_rows(policy.t_bucketer, policy.b_bucketer))
    else:
        if wire_tiles.enabled or wire_tiles.refusal:
            raise ValueError(
                "SGLANG_TPU_PP_WIRE_TILES needs SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF"
                + (f" ({wire_tiles.refusal})" if wire_tiles.refusal else "")
            )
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
    pp_rank: int,
    pp_size: int,
    model: nn.Module,
    model_config: Any,
    model_dtype: torch.dtype,
    server_args: Any,
    spec_aux_config: Any,
) -> int:
    """The worst-case device memory of the buffered hand-off of stage
    ``pp_rank`` of ``pp_size`` (hbm_reserve_bytes), from what the KV budget
    knows before the compile policy and the hand-off exist; the hand-off
    checks the same bound at start-up (check_hbm)."""
    from sglang_tpu.compilation.decoder_compile_policy import forward_bucketers

    t_bucketer, b_bucketer = forward_bucketers(
        server_args, context_len=model_config.context_len
    )
    return hbm_reserve_bytes(
        rank=pp_rank,
        size=pp_size,
        max_rows=max(t_bucketer.max_val, b_bucketer.max_val),
        hidden=pp_transfer_hidden_size(model_config),
        num_aux=num_relayed_aux_slots(spec_aux_config, model),
        dtype=getattr(model, "pp_transfer_dtype", model_dtype),
        aux_dtype=model_dtype,
        depth=tpu_envs.SGLANG_TPU_PP_BUFFERED_SEND_DEPTH.get(),
        zero_residual_rows=_zero_residual_rows(t_bucketer, b_bucketer),
        aux_hidden=model_config.hidden_size,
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

    @property
    def hands_off_after_launch(self) -> bool:
        # Only the buffered hand-off sends right after its forward is launched.
        return getattr(self.wave, "hands_off_after_launch", False)

    def begin_iteration(self, has_forward: bool) -> None:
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
