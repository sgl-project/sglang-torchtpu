# SPDX-License-Identifier: Apache-2.0
"""TorchTPU bridge for the exact V4.1 mHC post (SGLANG_TPU_DSV41_MHC_EXACT_POST).

The boundaries with no next sublayer to fuse (before an Engram layer, the last
layer) run ``deepseek_v4_mhc.post``, whose TPU path is the torch reference
``post_torch_impl``. With the flag, the hook below serves it with
``kernels/mhc/exact_post.py`` at the row counts whose XLA sum order was measured;
every other call (and rows under MIN_ROWS) keeps the torch post.
"""

import torch

_exact_post_op = None
# Below this the torch post's XLA fusions are as fast or faster than the kernel.
MIN_ROWS = 96


def _fake(x, residual, post_mix, comb):
    return torch.empty_like(residual)


def register_exact_post_op():
    global _exact_post_op
    if _exact_post_op is not None:
        return
    from sglang_tpu.models.deepseek_v41.kernels.mhc.exact_post import exact_post_jax
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    _exact_post_op = cpu_export_jax_op(
        "sglang_tpu_pallas::dsv41_mhc_exact_post", exact_post_jax
    )
    _exact_post_op.register_fake(_fake)


def register_after_load(result, model, *args, **kwargs):
    """AFTER post_load_weights: bind the op for a TPU7x model."""
    param = next(model.parameters(), None)
    if param is None or param.device.type != "tpu":
        return
    from sglang_tpu.pallas_export import get_pallas_tpu_device_kind

    if get_pallas_tpu_device_kind() == "TPU7x":
        register_exact_post_op()


def min_rows() -> int:
    """MIN_ROWS, or SGLANG_TPU_DSV41_MHC_EXACT_POST_MIN_ROWS when set (never lower)."""
    from sglang_tpu.envs import envs as tpu_envs

    value = tpu_envs.SGLANG_TPU_DSV41_MHC_EXACT_POST_MIN_ROWS.get()
    return MIN_ROWS if value is None else max(MIN_ROWS, int(value))


def admits(cfg, x, residual, post_mix, comb) -> bool:
    from sglang_tpu.models.deepseek_v41.kernels.mhc.exact_post import (
        is_supported_shape,
    )

    rows = int(x.shape[0])
    return (
        _exact_post_op is not None
        and x.device.type == "tpu"
        and rows >= min_rows()
        and (cfg.mult, cfg.hidden) == (4, 5120)
        and is_supported_shape(rows, cfg.mult, x.shape[-1])
        and x.dtype == residual.dtype == torch.bfloat16
        and post_mix.dtype == comb.dtype == torch.float32
        and tuple(x.shape) == (rows, cfg.hidden)
        and tuple(residual.shape) == (rows, cfg.mult, cfg.hidden)
        and tuple(post_mix.shape) == (rows, cfg.mult)
        and tuple(comb.shape) == (rows, cfg.mult, cfg.mult)
    )


_LOGGED: set = set()


def _log_engagement(rows: int, used: bool) -> None:
    """One engagement line per (rows, used), at trace time; not under Dynamo
    (a logger call there is a graph break), the direct tracer still logs."""
    if torch.compiler.is_dynamo_compiling() or (rows, used) in _LOGGED:
        return
    _LOGGED.add((rows, used))
    import logging

    logging.getLogger(__name__).info(
        "[dsv41] site=mhc_exact_post used=%s rows=%d", used, rows
    )


def tpu_dsv41_mhc_exact_post(original, cfg, x, residual, post_mix, comb):
    """AROUND deepseek_v4_mhc.post: the exact kernel where it admits the call."""
    used = admits(cfg, x, residual, post_mix, comb)
    _log_engagement(int(x.shape[0]), used)
    if not used:
        return original(cfg, x, residual, post_mix, comb)
    out = _exact_post_op(x, residual.flatten(1), post_mix, comb)
    return out.view_as(residual)
