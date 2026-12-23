# SPDX-License-Identifier: Apache-2.0
"""tpu-sync weight-update handlers served through /plugin_weight_update (#1866)."""

from __future__ import annotations

import logging
import os
from typing import Any

import torch.distributed as dist

from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
from sglang.srt.managers.scheduler_components.weight_updater import (
    PluginWeightUpdateContext,
)
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils.network import get_local_ip_auto
from sglang_tpu.rl.weight_sync.tpu_sync_receiver import (
    DEFAULT_TRANSFER_TIMEOUT_S,
    TpuSyncReceiver,
)

logger = logging.getLogger(__name__)

_RECEIVER_KEY = "tpu_sync_receiver"


def _target_runner(context: PluginWeightUpdateContext):
    for role, runner in context.runners:
        if role == "target":
            return runner
    raise ValueError(
        f"tpu-sync expects a 'target' runner in PluginWeightUpdateContext, got {[r for r, _ in context.runners]}"
    )


def init_receiver(
    *, context: PluginWeightUpdateContext, payload: dict[str, Any]
) -> list[tuple[str, Any]]:
    """Register this TP/EP rank's tpu-sync receiver with the trainer controller."""
    if any(role != "target" for role, _ in context.runners):
        raise ValueError("tpu-sync weight sync does not cover speculative draft models")

    parallel = get_parallel()
    pp_size = int(parallel.pp_size)
    if pp_size != 1:
        raise ValueError(
            f"tpu-sync weight sync does not support pipeline parallelism (pp_size={pp_size})"
        )
    ep_size = int(parallel.moe_ep_size)
    ep_rank = int(parallel.moe_ep_rank)
    if ep_size not in (1, context.tp_size):
        raise ValueError(
            f"tpu-sync weight sync requires ep_size in (1, tp_size={context.tp_size}), "
            f"got ep_size={ep_size}"
        )
    if get_exec().moe.ep_join_mode == "scale":
        raise ValueError(
            "tpu-sync weight sync does not support elastic EP scale-up join "
            "(ep_join_mode='scale')"
        )
    if ep_size > 1 and get_global_expert_location_metadata() is not None:
        raise ValueError(
            "tpu-sync weight sync does not support EPLB / expert location "
            f"metadata with ep_size={ep_size}"
        )

    prev: TpuSyncReceiver | None = context.state.get(_RECEIVER_KEY)
    if prev is not None:
        if prev.has_active_wait:
            raise RuntimeError(
                f"tpu-sync receiver on tp_rank={context.tp_rank} still has a blocked "
                "waiter thread from a prior timed-out transfer; retire the engine"
            )
        context.state.pop(_RECEIVER_KEY, None)
        prev.shutdown()

    tp_device_group = parallel.tp_group.device_group if context.tp_size > 1 else None
    tp_cpu_group = parallel.tp_group.cpu_group if context.tp_size > 1 else None
    runner = _target_runner(context)
    context.state[_RECEIVER_KEY] = TpuSyncReceiver(
        model=runner.model,
        controller_address=payload["controller_address"],
        job_name=payload["job_name"],
        weight_shapes=payload["weight_shapes"],
        weight_dtypes=payload["weight_dtypes"],
        parallelism=int(payload.get("parallelism", 8)),
        tp_size=context.tp_size,
        tp_rank=context.tp_rank,
        ep_size=ep_size,
        ep_rank=ep_rank,
        bind_ip=payload.get("bind_ip")
        or os.environ.get("POD_IP")
        or get_local_ip_auto(),
        tp_device_group=tp_device_group,
        tp_cpu_group=tp_cpu_group,
        release_staging_hbm=bool(payload.get("release_staging_hbm", True)),
        transfer_timeout_s=float(
            payload.get("transfer_timeout_s", DEFAULT_TRANSFER_TIMEOUT_S)
        ),
    )
    return []


def prepare_receive(
    *, context: PluginWeightUpdateContext, payload: dict[str, Any]
) -> list[tuple[str, Any]]:
    """Re-bind transient HBM staging tensors before an incoming transfer."""
    receiver: TpuSyncReceiver | None = context.state.get(_RECEIVER_KEY)
    if receiver is None:
        raise RuntimeError(
            "tpu_sync.prepare_receive requires tpu_sync.init_receiver to run first"
        )
    receiver.prepare_receive()
    return []


def install(
    *, context: PluginWeightUpdateContext, payload: dict[str, Any]
) -> list[tuple[str, Any]]:
    """H2D the latest transfer and return HF-named tensors for SGLang's online weight loader.

    Returning the tensor list lets SchedulerWeightUpdaterManager pass them through
    runner.weight_updater.load_weights_from_distributed(), which natively supports
    Qwen3.5 GatedDeltaNet, MoE EP per-expert weights, direct_compile Parameter
    identity preservation, and online channelwise FP8 reload (#2431).
    """
    receiver: TpuSyncReceiver | None = context.state.get(_RECEIVER_KEY)
    local_exc: Exception | None = None
    tp_gathered_count = -1
    sync_uuid: Any = None
    timeout_s: float | None = None
    try:
        if receiver is None:
            raise RuntimeError(
                "tpu_sync.install requires tpu_sync.init_receiver to run first"
            )
        tp_gathered_count = receiver.tp_gathered_count
        sync_uuid = payload.get("sync_uuid")
        raw_timeout = payload.get("timeout_s")
        timeout_s = None if raw_timeout is None else float(raw_timeout)
    except Exception as exc:
        local_exc = exc

    if context.tp_size > 1:
        # Agree on handler readiness on tp_cpu_group before receive_weights() runs
        # its own pre-gather collective on the same group; otherwise a rank failing
        # here (e.g. missing receiver after a failed init_receiver) would skip that
        # collective and misalign _agree_across_tp_ranks() into a permanent hang.
        tp_cpu_group = get_parallel().tp_group.cpu_group
        if tp_cpu_group is None:
            if local_exc is not None:
                raise local_exc
            raise ValueError(
                f"tpu_sync.install with tp_size={context.tp_size} requires tp_cpu_group"
            )
        states: list[tuple[int, str | None]] = [(-1, None)] * context.tp_size
        dist.all_gather_object(
            states,
            (
                tp_gathered_count,
                (
                    None
                    if local_exc is None
                    else f"tp_rank={context.tp_rank}: {local_exc}"
                ),
            ),
            group=tp_cpu_group,
        )
        if local_exc is not None:
            raise local_exc
        peer_errors = [err for _, err in states if err is not None]
        if peer_errors:
            raise RuntimeError(
                "Skipping tpu_sync.install because peer TP rank(s) failed before "
                f"receive: {'; '.join(peer_errors)}"
            )
        if any(count != tp_gathered_count for count, _ in states):
            raise RuntimeError(
                "Skipping tpu_sync.install because TP ranks disagree on "
                f"tp_gathered_count: {[count for count, _ in states]}"
            )
    elif local_exc is not None:
        raise local_exc

    assert receiver is not None
    return receiver.receive_weights(sync_uuid=sync_uuid, timeout_s=timeout_s)


WEIGHT_UPDATE_HANDLERS = {
    "tpu_sync.init_receiver": init_receiver,
    "tpu_sync.prepare_receive": prepare_receive,
    "tpu_sync.install": install,
}
