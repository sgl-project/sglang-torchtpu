"""tpu-sync weight-update handlers served through /plugin_weight_update (#1866)."""

from __future__ import annotations

import hashlib
import logging
import os
from typing import Any

import numpy as np
import torch

from sglang.srt.managers.scheduler_components.weight_updater import (
    PluginWeightUpdateContext,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.network import get_local_ip_auto
from sglang_tpu.weight_sync.tpu_sync_receiver import TpuSyncReceiver

logger = logging.getLogger(__name__)

_RECEIVER_KEY = "tpu_sync_receiver"
_PARITY_SNAPSHOT_KEY = "tpu_sync_parity_before"
_LAST_AFTER_SNAPSHOT_KEY = "tpu_sync_parity_last_after"
_FP8_SENTINEL_BYTE = 0x7F
_FP8_DTYPES = tuple(
    dt
    for dt in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e5m2", None),
    )
    if dt is not None
)


def _sync_accelerator() -> None:
    if hasattr(torch, "accelerator") and torch.accelerator.is_available():
        torch.accelerator.synchronize()


def _empty_accelerator_cache() -> None:
    if hasattr(torch, "accelerator") and torch.accelerator.is_available():
        torch.accelerator.empty_cache()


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
    *,
    skip_hash_if_all_sentinel: bool = False,
) -> dict[str, tuple[tuple[int, ...], str, str, bool, bool]]:
    """Compute bit-exact SHA-256 digests and FP8 reload sentinel flags per parameter.

    Returns `{name: (shape, dtype_str, sha256, is_all_sentinel, has_any_sentinel)}`.
    Under online FP8 reload (`#2431`), `begin_weight_update()` resets quantized
    linear/MoE parameters to NaN sentinels before `tpu_sync.install` loads fresh
    BF16 weights. Tracking sentinel status lets `verify_parity` enforce bit-exact
    Step-0 equality on non-restored params, verify zero remaining sentinels on
    restored params, and compare Sync #2 against Sync #1's post-load BF16 digests.
    """
    _sync_accelerator()
    out: dict[str, tuple[tuple[int, ...], str, str, bool, bool]] = {}
    for name, param in model.named_parameters():
        cpu_t = param.detach().contiguous().cpu()
        u8 = cpu_t.reshape(-1).view(torch.uint8).numpy()
        if cpu_t.dtype in _FP8_DTYPES:
            if u8.size > 0:
                is_all_sentinel = bool(
                    u8[0] == _FP8_SENTINEL_BYTE and (u8 == _FP8_SENTINEL_BYTE).all()
                )
                has_any_sentinel = (
                    True if is_all_sentinel else bool((u8 == _FP8_SENTINEL_BYTE).any())
                )
            else:
                is_all_sentinel = False
                has_any_sentinel = False
        elif cpu_t.dtype == torch.bfloat16 and cpu_t.numel() > 0:
            # IEEE bfloat16 NaN iff exponent bits [14:7] are all 1s and mantissa [6:0] != 0,
            # i.e. (u16 & 0x7FFF) > 0x7F80. Checking via NumPy uint16 avoids PyTorch CPU
            # scalar bf16 isnan overhead (10x+ faster on large MoE checkpoints).
            u16 = cpu_t.reshape(-1).view(torch.int16).numpy().view(np.uint16)
            first_nan = bool((int(u16[0]) & 0x7FFF) > 0x7F80)
            if first_nan:
                nan_mask = (u16 & 0x7FFF) > 0x7F80
                is_all_sentinel = bool(nan_mask.all())
                has_any_sentinel = True
            else:
                is_all_sentinel = False
                has_any_sentinel = bool(((u16 & 0x7FFF) > 0x7F80).any())
        elif cpu_t.is_floating_point() and cpu_t.numel() > 0:
            arr = cpu_t.numpy()
            first_nan = bool(np.isnan(arr.flat[0]))
            if first_nan:
                nan_mask = np.isnan(arr)
                is_all_sentinel = bool(nan_mask.all())
                has_any_sentinel = True
            else:
                is_all_sentinel = False
                has_any_sentinel = bool(np.isnan(arr).any())
        else:
            is_all_sentinel = False
            has_any_sentinel = False

        if skip_hash_if_all_sentinel and is_all_sentinel:
            digest = ""
        else:
            digest = hashlib.sha256(memoryview(u8)).hexdigest()
        out[name] = (
            tuple(param.shape),
            str(param.dtype),
            digest,
            is_all_sentinel,
            has_any_sentinel,
        )
    return out


def init_receiver(
    *, context: PluginWeightUpdateContext, payload: dict[str, Any]
) -> list[tuple[str, Any]]:
    """Register this TP/EP rank's tpu-sync receiver with the trainer controller."""
    if any(role != "target" for role, _ in context.runners):
        raise ValueError("tpu-sync weight sync does not cover speculative draft models")

    prev = context.state.pop(_RECEIVER_KEY, None)
    if prev is not None:
        prev.shutdown()

    runner = _target_runner(context)
    parallel = get_parallel()
    ep_size = int(getattr(parallel, "moe_ep_size", 1) or 1)
    ep_rank = int(getattr(parallel, "moe_ep_rank", 0) or 0)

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
        release_staging_hbm=bool(payload.get("release_staging_hbm", True)),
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
    if receiver is None:
        raise RuntimeError(
            "tpu_sync.install requires tpu_sync.init_receiver to run first"
        )
    if payload.get("snapshot_parity"):
        runner = _target_runner(context)
        context.state[_PARITY_SNAPSHOT_KEY] = _snapshot_param_hashes(
            runner.model, skip_hash_if_all_sentinel=True
        )
    return receiver.receive_weights(sync_uuid=payload.get("sync_uuid"))


def verify_parity(
    *, context: PluginWeightUpdateContext, payload: dict[str, Any]
) -> list[tuple[str, Any]]:
    """Compare post-load model parameters against the pre-load bit-exact snapshot."""
    before = context.state.pop(_PARITY_SNAPSHOT_KEY, None)
    if before is None:
        return []
    prev_after = context.state.get(_LAST_AFTER_SNAPSHOT_KEY)
    runner = _target_runner(context)
    after = _snapshot_param_hashes(runner.model)
    sync_uuid = payload.get("sync_uuid")
    expect_equal = bool(payload.get("expect_equal", False))
    expect_changed = bool(payload.get("expect_changed", False))

    total = len(after)
    matched = 0
    restored_total = 0
    restored_overwritten = 0
    unwritten_sentinels: list[str] = []
    mismatched_names: list[str] = []
    for name, sig in after.items():
        after_key = sig[:3]
        after_has_sentinel = sig[4]
        b_sig = before.get(name)
        b_is_sentinel = bool(b_sig is not None and b_sig[3])
        if b_is_sentinel:
            restored_total += 1
            if after_has_sentinel:
                unwritten_sentinels.append(name)
            else:
                restored_overwritten += 1
            if prev_after is not None and name in prev_after:
                if prev_after[name][:3] == after_key:
                    matched += 1
                else:
                    mismatched_names.append(name)
        else:
            if b_sig is not None and b_sig[:3] == after_key:
                matched += 1
            else:
                mismatched_names.append(name)
    mismatched = len(mismatched_names)

    if sync_uuid == 1:
        context.state[_LAST_AFTER_SNAPSHOT_KEY] = after
    else:
        context.state.pop(_LAST_AFTER_SNAPSHOT_KEY, None)

    logger.info(
        "[tpu-sync] PARITY CHECK (sync#%s, tp_rank=%d/%d, expect_equal=%s, expect_changed=%s): "
        "total=%d matched=%d changed=%d fp8_restored_overwritten=%d/%d sample_changed=%s",
        sync_uuid,
        context.tp_rank,
        context.tp_size,
        expect_equal,
        expect_changed,
        total,
        matched,
        mismatched,
        restored_overwritten,
        restored_total,
        mismatched_names[:5],
    )
    _empty_accelerator_cache()

    if unwritten_sentinels:
        raise RuntimeError(
            f"[tpu-sync] FP8 reload sentinel check FAILED on tp_rank={context.tp_rank}: "
            f"{len(unwritten_sentinels)}/{restored_total} restored params still contain NaN after Sync #{sync_uuid}. "
            f"First unwritten: {unwritten_sentinels[:10]}"
        )
    if expect_equal and mismatched > 0:
        raise RuntimeError(
            f"[tpu-sync] Step-0 bit-exact parity FAILED on tp_rank={context.tp_rank}: "
            f"{mismatched}/{total} parameters differed after Sync #{sync_uuid}. "
            f"First mismatches: {mismatched_names[:10]}"
        )
    if expect_changed and mismatched == 0:
        logger.warning(
            "[tpu-sync] Sync #%s produced 0 changed parameters on tp_rank=%d (expected optimizer updates)",
            sync_uuid,
            context.tp_rank,
        )
    return []


def release(
    *, context: PluginWeightUpdateContext, payload: dict[str, Any]
) -> list[tuple[str, Any]]:
    """Shut down and release the active tpu-sync receiver."""
    context.state.pop(_PARITY_SNAPSHOT_KEY, None)
    context.state.pop(_LAST_AFTER_SNAPSHOT_KEY, None)
    prev = context.state.pop(_RECEIVER_KEY, None)
    if prev is not None:
        prev.shutdown()
    return []


WEIGHT_UPDATE_HANDLERS = {
    "tpu_sync.init_receiver": init_receiver,
    "tpu_sync.prepare_receive": prepare_receive,
    "tpu_sync.install": install,
    "tpu_sync.verify_parity": verify_parity,
    "tpu_sync.release": release,
}
