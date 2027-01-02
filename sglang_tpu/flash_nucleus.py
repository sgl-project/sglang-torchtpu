# SPDX-License-Identifier: Apache-2.0
"""Torch custom-op wrapper for FlashNucleus fused LM-head + certified sampling."""

# NOTE: no `from __future__ import annotations` — torch_tpu's
# _infer_static_argnums checks `annotation is jax.Array`.
from collections.abc import Callable
from threading import Lock

import torch

from sglang_tpu.row_pad import pad_rows, row_bucket
from sglang_tpu.sharded_sampling import _prepare_1d_param

_FLASH_NUCLEUS_OP: Callable | None = None
_OP_LOCK = Lock()


def _get_flash_nucleus_op() -> Callable:
    """Lazily export the single-shard FlashNucleus custom op."""
    global _FLASH_NUCLEUS_OP
    if _FLASH_NUCLEUS_OP is not None:
        return _FLASH_NUCLEUS_OP
    with _OP_LOCK:
        if _FLASH_NUCLEUS_OP is not None:
            return _FLASH_NUCLEUS_OP

        import jax

        from sglang_tpu.kernels.flash_nucleus.kernel import (
            flash_nucleus_single_shard_exact,
        )
        from sglang_tpu.pallas_jax_op import cpu_export_jax_op

        def _wrapped(
            x: jax.Array,
            weight: jax.Array,
            temperatures: jax.Array,
            top_k: jax.Array,
            top_p: jax.Array,
            seed0: jax.Array,
            seed1: jax.Array,
            num_padding: int,
            weight_transposed: int,
            use_pallas: int,
            with_gumbel: int,
            scale: float,
            soft_cap: float,
        ) -> tuple[jax.Array, jax.Array]:
            return flash_nucleus_single_shard_exact(
                x,
                weight,
                temperatures,
                top_k,
                top_p,
                seed0,
                seed1,
                num_padding=num_padding,
                weight_transposed=bool(weight_transposed),
                use_pallas=bool(use_pallas),
                scale=scale,
                soft_cap=None if soft_cap == 0.0 else soft_cap,
                with_gumbel=bool(with_gumbel),
            )

        op = cpu_export_jax_op("sglang_tpu_pallas::flash_nucleus_sample", _wrapped)

        def _fake(
            x: torch.Tensor,
            weight: torch.Tensor,
            temperatures: torch.Tensor,
            top_k: torch.Tensor,
            top_p: torch.Tensor,
            seed0: torch.Tensor,
            seed1: torch.Tensor,
            num_padding: int,
            weight_transposed: int,
            use_pallas: int,
            with_gumbel: int,
            scale: float,
            soft_cap: float,
        ):
            del (
                weight,
                temperatures,
                top_k,
                top_p,
                seed0,
                seed1,
                num_padding,
                weight_transposed,
                use_pallas,
                with_gumbel,
                scale,
                soft_cap,
            )
            bs = x.shape[0]
            return (
                x.new_empty((bs,), dtype=torch.int32),
                x.new_empty((bs,), dtype=torch.bool),
            )

        op.register_fake(_fake)
        _FLASH_NUCLEUS_OP = op
        return op


def tpu_flash_nucleus_sample(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    *,
    num_padding: int = 0,
    weight_transposed: bool = False,
    use_pallas: bool = True,
    with_gumbel: bool = False,
    scale: float = 1.0,
    soft_cap: float | None = None,
    seed0: torch.Tensor | None = None,
    seed1: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run FlashNucleus fused LM-head projection + certified sampling on TPU.

    Intended for unsharded LM heads (TP=1 or DP+EP MoE serving) where writing
    full ``[B, V]`` logits to HBM dominates sampling latency. Returns
    ``(token_ids [B] int64, certified [B] bool)``.
    """
    if hidden_states.device.type != "tpu" or lm_head_weight.device.type != "tpu":
        raise ValueError("tpu_flash_nucleus_sample requires TPU tensors")
    if hidden_states.ndim != 2 or lm_head_weight.ndim != 2:
        raise ValueError(
            f"expected 2D hidden_states and lm_head_weight, got {hidden_states.shape} and {lm_head_weight.shape}"
        )
    hidden_dim = hidden_states.shape[1]
    weight_hidden = lm_head_weight.shape[0] if weight_transposed else lm_head_weight.shape[1]
    vocab_size = lm_head_weight.shape[1] if weight_transposed else lm_head_weight.shape[0]
    if weight_hidden != hidden_dim:
        raise ValueError(
            f"hidden_states dim {hidden_dim} != lm_head_weight hidden dim {weight_hidden}"
        )
    if not (0 <= num_padding < vocab_size):
        raise ValueError(
            f"num_padding must be in [0, {vocab_size}), got {num_padding}"
        )
    if scale <= 0.0:
        raise ValueError(f"scale must be > 0, got {scale}")
    if soft_cap is not None and soft_cap <= 0.0:
        raise ValueError(f"soft_cap must be > 0, got {soft_cap}")

    rows = hidden_states.shape[0]
    if rows == 0:
        return (
            hidden_states.new_empty((0,), dtype=torch.int64),
            hidden_states.new_empty((0,), dtype=torch.bool),
        )

    bucket = row_bucket(rows)
    device = hidden_states.device
    if seed0 is None:
        seed0_pad = torch.randint(0, 1 << 31, (bucket,), dtype=torch.int32, device=device)
    else:
        seed0_pad = _prepare_1d_param(seed0, "seed0", rows, bucket, torch.int32)
    if seed1 is None:
        seed1_pad = torch.randint(0, 1 << 31, (bucket,), dtype=torch.int32, device=device)
    else:
        seed1_pad = _prepare_1d_param(seed1, "seed1", rows, bucket, torch.int32)

    tokens, certified = _get_flash_nucleus_op()(
        pad_rows(hidden_states, bucket),
        lm_head_weight,
        _prepare_1d_param(temperatures, "temperatures", rows, bucket, torch.float32, fill=0.0),
        _prepare_1d_param(top_ks, "top_ks", rows, bucket, torch.int32, fill=0),
        _prepare_1d_param(top_ps, "top_ps", rows, bucket, torch.float32, fill=1.0),
        seed0_pad,
        seed1_pad,
        int(num_padding),
        int(weight_transposed),
        int(use_pallas),
        int(with_gumbel),
        float(scale),
        0.0 if soft_cap is None else float(soft_cap),
    )
    if bucket != rows:
        tokens = tokens[:rows]
        certified = certified[:rows]
    return tokens.to(torch.int64), certified
