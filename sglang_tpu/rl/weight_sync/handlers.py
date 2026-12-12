# SPDX-License-Identifier: Apache-2.0
"""tpu-sync weight-update handlers served through /plugin_weight_update (#1866)."""

from __future__ import annotations

import logging
import os
from typing import Any

from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
from sglang.srt.managers.scheduler_components.weight_updater import (
    PluginWeightUpdateContext,
)
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils.network import get_local_ip_auto
from sglang_tpu.rl.weight_sync.tpu_sync_receiver import (
    DEFAULT_TRANSFER_TIMEOUT_S,
    TpuSyncReceiver,
    agree_across_tp,
)

logger = logging.getLogger(__name__)

# A trainer can split one update across independent transfer jobs.
_RECEIVER_KEY = "tpu_sync_receivers"


def _receiver(
    context: PluginWeightUpdateContext, payload: dict[str, Any], handler: str
) -> TpuSyncReceiver:
    receivers = context.state.get(_RECEIVER_KEY, {})
    # Older trainers omit job_name when there is only one transfer job.
    job_name = payload.get("job_name")
    if job_name is None:
        if len(receivers) == 1:
            return next(iter(receivers.values()))
        if receivers:
            raise RuntimeError(
                f"tpu_sync.{handler} requires job_name for multiple jobs"
            )
    elif not isinstance(job_name, str):
        raise RuntimeError(f"tpu_sync.{handler} requires a string job_name")
    receiver = receivers.get(job_name)
    if receiver is None:
        raise RuntimeError(
            f"tpu_sync.{handler} requires tpu_sync.init_receiver to run first for job {job_name!r}"
        )
    return receiver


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

    job_name = payload["job_name"]
    receivers: dict[str, TpuSyncReceiver] = context.state.setdefault(_RECEIVER_KEY, {})
    prev = receivers.get(job_name)
    if prev is not None:
        if prev.has_active_wait:
            raise RuntimeError(
                f"tpu-sync receiver on tp_rank={context.tp_rank} still has a blocked "
                "waiter thread from a prior timed-out transfer; retire the engine"
            )
        del receivers[job_name]
        prev.shutdown()

    tp_device_group = parallel.tp_group.device_group if context.tp_size > 1 else None
    tp_cpu_group = parallel.tp_group.cpu_group if context.tp_size > 1 else None
    runner = _target_runner(context)
    receivers[job_name] = TpuSyncReceiver(
        model=runner.model,
        controller_address=payload["controller_address"],
        job_name=job_name,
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
    _receiver(context, payload, "prepare_receive").prepare_receive()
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
    local_exc: Exception | None = None
    try:
        receiver = _receiver(context, payload, "install")
    except RuntimeError as exc:
        receiver = None
        local_exc = exc
    if context.tp_size > 1:
        # Sync before receive_weights() runs its own tp_cpu_group collective so a
        # missing receiver cannot misalign _agree_across_tp_ranks().
        counts = agree_across_tp(
            get_parallel().tp_group.cpu_group,
            tp_size=context.tp_size,
            tp_rank=context.tp_rank,
            local_error=local_exc,
            action="tpu_sync.install",
            state=-1 if receiver is None else receiver.tp_gathered_count,
        )
        if len(set(counts)) != 1:
            raise RuntimeError(
                "Skipping tpu_sync.install because TP ranks disagree on "
                f"tp_gathered_count: {counts}"
            )
    elif local_exc is not None:
        raise local_exc

    assert receiver is not None
    return receiver.receive_weights(
        sync_uuid=payload.get("sync_uuid"),
        timeout_s=payload.get("timeout_s"),
    )


WEIGHT_UPDATE_HANDLERS = {
    "tpu_sync.init_receiver": init_receiver,
    "tpu_sync.prepare_receive": prepare_receive,
    "tpu_sync.install": install,
}
