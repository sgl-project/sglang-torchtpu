# SPDX-License-Identifier: Apache-2.0
"""Parameter bookkeeping for online RL weight reloads of TPU FP8 linear and MoE layers."""

from __future__ import annotations

import torch
from torch.nn.parameter import Parameter

LINEAR_RELOAD_PARAMS = ("weight", "weight_scale", "weight_scale_inv")
MOE_RELOAD_PARAMS = (
    "w13_weight",
    "w2_weight",
    "w13_weight_scale",
    "w2_weight_scale",
    "w13_weight_scale_inv",
    "w2_weight_scale_inv",
)

_RELOAD_SENTINEL_FP8_BYTE = 0x7F
_RELOAD_SENTINEL_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
_RELOAD_SENTINEL_CHECK_CHUNK_BYTES = 256 * 1024**2
_pending_reload_sentinel_checks: list[tuple[str, torch.Tensor]] = []


def _new_reload_weight_buffer(
    layer: torch.nn.Module,
    name: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Allocate a restored weight filled with NaN, so a reload that never writes it is caught."""
    if dtype in _RELOAD_SENTINEL_FP8_DTYPES:
        buf = torch.full(
            shape, _RELOAD_SENTINEL_FP8_BYTE, dtype=torch.uint8, device=device
        ).view(dtype)
    elif dtype.is_floating_point:
        buf = torch.full(shape, float("nan"), dtype=dtype, device=device)
    else:
        return torch.zeros(shape, dtype=dtype, device=device)
    layer.__dict__.setdefault("_tpu_fp8_reload_sentinel_names", []).append(name)
    return buf


def _chunk_has_reload_sentinel(chunk: torch.Tensor) -> torch.Tensor:
    if chunk.dtype in _RELOAD_SENTINEL_FP8_DTYPES:
        return chunk.view(torch.uint8).eq(_RELOAD_SENTINEL_FP8_BYTE).any()
    return chunk.isnan().any()


def queue_reload_sentinel_checks(layer: torch.nn.Module) -> None:
    """Before post-processing a restored layer, queue an on-device check for unwritten sentinels."""
    names = layer.__dict__.pop("_tpu_fp8_reload_sentinel_names", None)
    if not names:
        return
    label = getattr(layer, "prefix", None) or type(layer).__name__
    for name in names:
        weight = getattr(layer, name).data
        row_bytes = max(1, weight[0].numel() * weight.element_size())
        rows = max(1, _RELOAD_SENTINEL_CHECK_CHUNK_BYTES // row_bytes)
        flags = [
            _chunk_has_reload_sentinel(weight[r : r + rows])
            for r in range(0, weight.shape[0], rows)
        ]
        _pending_reload_sentinel_checks.append(
            (f"{label}.{name}", torch.stack(flags).any())
        )


def discard_reload_sentinel_checks() -> None:
    _pending_reload_sentinel_checks.clear()


def raise_if_reload_left_sentinels() -> None:
    """Fail the reload when a restored weight was post-processed without being loaded."""
    checks = list(_pending_reload_sentinel_checks)
    _pending_reload_sentinel_checks.clear()
    if not checks:
        return
    unwritten = torch.stack([flag for _, flag in checks]).cpu().tolist()
    missing = [name for (name, _), bad in zip(checks, unwritten) if bad]
    if missing:
        raise RuntimeError(
            f"TPU FP8 weight reload restored {len(missing)} weights that the "
            f"reload did not fully write, e.g. {missing[:5]}; post-processing "
            "them would quantize uninitialized memory. Send every weight of "
            "the restored layers in each weight-update session."
        )


def record_reload_shapes(layer: torch.nn.Module, names: tuple[str, ...]) -> None:
    """Record the checkpoint shapes of ``names`` once, before post-processing changes them."""
    if "_tpu_reload_shapes" in layer.__dict__:
        return
    layer._tpu_reload_shapes = {
        name: (tuple(param.shape), param.dtype)
        for name in names
        if isinstance(param := getattr(layer, name, None), Parameter)
    }


def _release_old_buffer(layer: torch.nn.Module, param: Parameter) -> None:
    """Free ``param``'s post-processed buffer before its reload buffer is allocated.

    torch_tpu frees lazily, so rebinding alone keeps the old and new buffers live
    together until the next device read. The values are not needed: every
    restored weight is reloaded in full (``raise_if_reload_left_sentinels``).
    Storage another tensor of this layer still uses is left alone.
    """
    old = param.data
    param.data = torch.empty(0, dtype=old.dtype, device=old.device)
    storage = old.untyped_storage()
    ptr = storage.data_ptr()
    if ptr == 0:
        return
    in_use = (
        t.untyped_storage().data_ptr() == ptr
        for t in (*layer.parameters(), *layer.buffers())
        if t is not param
    )
    if not any(in_use):
        storage.resize_(0)


def restore_reload_params(layer: torch.nn.Module) -> None:
    """Give each recorded Parameter its checkpoint shape back before an online RL reload.

    The Parameter objects are kept, parked ones re-registered, so their weight
    loaders and the objects direct_compile bound stay valid.
    """
    parked = layer.__dict__.get("_tpu_parked_params", {})
    for name, (shape, dtype) in layer.__dict__.get("_tpu_reload_shapes", {}).items():
        param = getattr(layer, name, None)
        if not isinstance(param, Parameter):
            param = parked.pop(name)
            setattr(layer, name, param)
        _release_old_buffer(layer, param)
        if name.endswith("weight"):
            param.data = _new_reload_weight_buffer(
                layer, name, shape, dtype, param.device
            )
        else:
            # Scales are loaded in full or recomputed by post-processing.
            fill = torch.zeros if dtype == torch.uint8 else torch.ones
            param.data = fill(shape, dtype=dtype, device=param.device)
