# SPDX-License-Identifier: Apache-2.0
"""tpu-sync weight-update handlers served through /plugin_weight_update (#1866)."""

from __future__ import annotations

import hashlib
import logging
import os
from typing import Any

import torch

from sglang.srt.managers.scheduler_components.weight_updater import (
    PluginWeightUpdateContext,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.network import get_local_ip_auto
from sglang_tpu.rl.weight_sync.tpu_sync_receiver import (
    DEFAULT_TRANSFER_TIMEOUT_S,
    TpuSyncReceiver,
)

logger = logging.getLogger(__name__)

# {job_name: TpuSyncReceiver}; the trainer may split one sync into several transfer groups, one job each,
# so an engine stages one group's weights at a time
_RECEIVER_KEY = "tpu_sync_receivers"
_PARITY_SNAPSHOT_KEY = "tpu_sync_parity_before"


def _receiver(
    context: PluginWeightUpdateContext, payload: dict[str, Any], handler: str
) -> TpuSyncReceiver:
    receiver = context.state.get(_RECEIVER_KEY, {}).get(payload["job_name"])
    if receiver is None:
        raise RuntimeError(
            f"tpu_sync.{handler} requires tpu_sync.init_receiver to run first for job {payload['job_name']!r}"
        )
    return receiver


def _target_runner(context: PluginWeightUpdateContext):
    for role, runner in context.runners:
        if role == "target":
            return runner
    raise ValueError(
        f"tpu-sync expects a 'target' runner in PluginWeightUpdateContext, got {[r for r, _ in context.runners]}"
    )


@torch.no_grad()
def _snapshot_param_hashes(
    model: torch.nn.Module,
) -> dict[str, tuple[tuple[int, ...], str, str]]:
    out: dict[str, tuple[tuple[int, ...], str, str]] = {}
    for name, param in model.named_parameters():
        u8 = param.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy()
        out[name] = (
            tuple(param.shape),
            str(param.dtype),
            hashlib.sha256(memoryview(u8)).hexdigest(),
        )
    return out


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
    context.state.pop(_PARITY_SNAPSHOT_KEY, None)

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
    receiver = _receiver(context, payload, "install")
    if payload.get("snapshot_parity"):
        context.state[_PARITY_SNAPSHOT_KEY] = _snapshot_param_hashes(
            _target_runner(context).model
        )
    raw_timeout = payload.get("timeout_s")
    return receiver.receive_weights(
        sync_uuid=payload.get("sync_uuid"),
        timeout_s=None if raw_timeout is None else float(raw_timeout),
    )


def verify_parity(
    *, context: PluginWeightUpdateContext, payload: dict[str, Any]
) -> list[tuple[str, Any]]:
    """Compare post-load model parameters against the pre-load bit-exact snapshot."""
    before = context.state.pop(_PARITY_SNAPSHOT_KEY, None)
    if before is None:
        return []
    after = _snapshot_param_hashes(_target_runner(context).model)
    sync_uuid = payload.get("sync_uuid")
    expect_equal = bool(payload.get("expect_equal", False))

    mismatched_names = [name for name, sig in after.items() if before.get(name) != sig]
    total = len(after)
    mismatched = len(mismatched_names)
    logger.info(
        "[tpu-sync] PARITY CHECK (sync#%s, tp_rank=%d/%d, expect_equal=%s): "
        "total=%d matched=%d changed=%d sample_changed=%s",
        sync_uuid,
        context.tp_rank,
        context.tp_size,
        expect_equal,
        total,
        total - mismatched,
        mismatched,
        mismatched_names[:5],
    )
    if expect_equal and mismatched > 0:
        raise RuntimeError(
            f"[tpu-sync] Step-0 bit-exact parity FAILED on tp_rank={context.tp_rank}: "
            f"{mismatched}/{total} parameters differed after Sync #{sync_uuid}. "
            f"First mismatches: {mismatched_names[:10]}"
        )
    return []


WEIGHT_UPDATE_HANDLERS = {
    "tpu_sync.init_receiver": init_receiver,
    "tpu_sync.prepare_receive": prepare_receive,
    "tpu_sync.install": install,
    "tpu_sync.verify_parity": verify_parity,
}
