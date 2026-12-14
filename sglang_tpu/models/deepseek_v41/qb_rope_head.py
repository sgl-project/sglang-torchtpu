# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 qb_rope resident head (SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD).

A decode-size qb_rope call (one token tile, at most 64 rows) streams wq_b one head
pair at a time and starts with window 0's weight DMAs. With this env each target
layer keeps a load-time copy of its first ``QB_RESIDENT_HEAD_PAIRS`` head pairs'
columns ([1280, 4096] FP8, 5.2 MB per layer); the kernel takes it as a VMEM
input, which XLA stages while earlier ops run, and streams only the other pairs.
Same values: the copy holds the same bytes the stream would read.

In chip-pair mode (SGLANG_TPU_DSV41_QB_ROPE_CHIP_SPLIT engaged) the copy is this
rank's half's first pairs and only the pair op reads it (``PAIR_HEAD_ATTR``); the
per-rank fallback op then runs without a head. Otherwise the per-rank op reads
the first pairs of head 0 (``HEAD_ATTR``).
"""

from __future__ import annotations

import torch

from sglang_tpu._logging import get_logger

logger = get_logger(__name__)

# Non-persistent buffers on each target MQALayer, so the direct tracer lifts them
# as graph inputs. One of the two is set per layer.
HEAD_ATTR = "dsv41_qb_head"
PAIR_HEAD_ATTR = "dsv41_qb_pair_head"
_REFUSAL = (
    "Online weight updates are not supported with "
    "SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD: the wq_b head copies would keep the "
    "old weights. Restart without it to update weights."
)


def enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD.get())


def head_slice(weight: torch.Tensor, half) -> tuple[str, int, int]:
    """(attribute, first column, width) of a layer's head copy; ``half`` is the
    chip-pair half (0 / 1) or None outside pair mode."""
    from sglang_tpu.models.deepseek_v41.kernels.qb_rope import head_columns
    from sglang_tpu.models.deepseek_v41.qb_rope_pair import HEAD_DIM, HEADS

    rank = weight.shape[0]
    if half is None:
        return HEAD_ATTR, 0, head_columns(rank, HEADS, HEAD_DIM)
    heads = HEADS // 2
    return PAIR_HEAD_ATTR, half * heads * HEAD_DIM, head_columns(rank, heads, HEAD_DIM)


def _ineligible(layers) -> str | None:
    """Why no layer may take a head copy (the fused qb_rope op's static
    requirements: TPU7x, an unsharded [1280, 32768] FP8 wq_b), else None."""
    from sglang_tpu.pallas_export import get_pallas_tpu_device_kind

    if get_pallas_tpu_device_kind() != "TPU7x":
        return "not TPU7x"
    for layer in layers:
        weight = layer.wq_b.weight
        if weight.shape != (1280, 32768) or weight.dtype != torch.float8_e4m3fn:
            return f"wq_b {tuple(weight.shape)} {weight.dtype} is not FP8 [1280, 32768]"
    return None


def _pair_split_requested() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_CHIP_SPLIT.get())


def prepare_model(model) -> int:
    """Copy every target MQALayer's head columns. Runs after weight processing
    and after the qb_rope pair prepare (it reads the pair ids). Returns the
    layer count."""
    if not enabled() or type(model).__name__ != "DeepseekV4ForCausalLM":
        return 0
    from sglang_tpu.models.deepseek_v41.qb_rope_pair import IDS_ATTR

    layers = [
        m
        for m in model.modules()
        if type(m).__name__ == "MQALayer" and hasattr(m, "wq_b")
    ]
    if not layers:
        return 0
    reason = _ineligible(layers)
    if reason is not None:
        logger.info("SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD off: %s", reason)
        return 0
    attr, total = None, 0
    for layer in layers:
        ids = getattr(layer, IDS_ATTR, None)
        half = None if ids is None else int(ids.cpu()[1])
        weight = layer.wq_b.weight
        attr, start, width = head_slice(weight, half)
        # From a host copy: under DEFER_AND_FUSE a device slice (even cloned) stays
        # a deferred as_strided over wq_b and re-runs before every compiled call.
        head = (
            weight.data.to("cpu", copy=True)[:, start : start + width]
            .clone()
            .to(weight.device)
        )
        layer.register_buffer(attr, head, persistent=False)
        layer.wq_b._derived_weight_cache_error = _REFUSAL
        total += head.numel() * head.element_size()
    if attr != PAIR_HEAD_ATTR and _pair_split_requested():
        # The pair prepare runs first (hook order) and gives every layer its ids
        # when the split engages; without them the pair op never runs.
        logger.info(
            "SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD: no chip-pair ids on the "
            "layers, so the per-rank op reads the head (pair split not engaged)"
        )
    if attr == PAIR_HEAD_ATTR:
        import torch.distributed as dist

        from sglang_tpu.models.deepseek_v41.qb_rope_pair import (
            fused_enabled,
            register_op,
        )

        # The pair op variant with the head builds the mesh: at load, every rank.
        # The variant maybe_project will call (QB_ROPE_PAIR_FUSED too), at load.
        register_op(
            dist.get_world_size(),
            layers[0].wq_b.weight_scale.dim(),
            True,
            fused_enabled(),
        )
        from sglang_tpu.envs import envs as tpu_envs

        if tpu_envs.SGLANG_TPU_DSV41_SHARED_ROPE_ROWS.get():
            register_op(
                dist.get_world_size(),
                layers[0].wq_b.weight_scale.dim(),
                True,
                fused_enabled(),
                from_rows=True,
            )
    logger.info(
        "SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD: wq_b head copies on %d layers "
        "(%s, +%.1f MB per rank)",
        len(layers),
        "chip-pair halves" if attr == PAIR_HEAD_ATTR else "per-rank",
        total / 1e6,
    )
    return len(layers)
