# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 fused Q-B projection + RoPE split over each chip's two ranks
(SGLANG_TPU_DSV41_QB_ROPE_CHIP_SPLIT).

In a forward of at most ``MAX_ROWS`` rows per rank, every rank streams the
whole FP8 wq_b ([1280, 32768], 41.9 MB per layer) for a handful of rows. With
the split, the two ranks on a chip exchange their rows (``chip_pair``), each
runs ``qb_rope`` over both cores' rows for its 32 of the 64 heads (no weight
copy: a head offset into the full weight), and they swap results. Every output
column is the fused kernel's: the same per-row FP8 quantization, full-K dot,
scales and RoPE, so the result is bit for bit ``qb_rope.project_q``.

The op holds a barrier between chip-mates: every rank calls it in the same
order with equal shapes (attention DP pads every rank to the same bucket).
Larger forwards keep the per-rank op. Needs the fused qb_rope path itself
(``ops/qb_rope.supports_qb_rope``), attention DP over the world at attention TP
1, and two ranks per chip.
"""

from __future__ import annotations

import functools
from typing import Callable, Optional

import torch

from sglang_tpu._logging import get_logger

logger = get_logger(__name__)

AXIS = "d"
# Kernel A/B (whole program vs the per-rank op, µs):
# T6 22.47 -> 16.88, T12 22.84 -> 17.15, but T24 18.55 -> 21.52, T48 21.30 ->
# 20.93, T64 19.86 -> 22.32: past one 16-row tile the swap and copies outgrow
# the halved weight stream. So the split runs up to 16 rows per rank.
MAX_ROWS = 16
HEADS = 64
HEAD_DIM = 512
# Non-persistent buffer on each target MQALayer: this rank's [2] int32
# (chip-mate rank, half). One tensor shared by every layer: one compiled input.
IDS_ATTR = "dsv41_qb_pair_ids"
_LOGGED: set = set()


def enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_CHIP_SPLIT.get())


def padded_rows(tokens: int) -> Optional[int]:
    """Rows per core the exchange runs at (a multiple of 16), or None above
    ``MAX_ROWS`` (the per-rank op)."""
    from sglang_tpu.kernels.chip_pair import PAIR_ROW_STEP

    if tokens <= 0 or tokens > MAX_ROWS:
        return None
    return -(-tokens // PAIR_ROW_STEP) * PAIR_ROW_STEP


def project_q_pair_local(x, weight, scale, positions, table, ids, head=None):
    """One rank's Q-B + RoPE inside ``shard_map``: gather both cores' rows,
    project this core's half of the heads, swap. ``qb_rope.project_q``'s result.
    ``head``: this half's resident-head copy (SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD)."""
    from sglang_tpu.dsv4.rope import cos_sin_rows
    from sglang_tpu.kernels import chip_pair
    from sglang_tpu.models.deepseek_v41.kernels import qb_rope

    tokens = x.shape[0]
    rows = padded_rows(tokens)
    assert rows is not None, tokens
    rope = cos_sin_rows(table, positions)
    xp = chip_pair.pad_rows(x, rows)
    rp = chip_pair.pad_rows(rope, rows)
    x2, r2 = chip_pair.pair_gather_rows((xp, rp), ids)
    half = HEADS // 2
    q2 = qb_rope.fused_qb_rope(
        x2,
        weight,
        scale.reshape(-1),
        r2,
        exact_rows=True,
        heads=half,
        head_offset=ids[1] * half,
        **({} if head is None else {"head": head}),
    )
    out = chip_pair.pair_swap_columns(q2, ids)
    return out[:tokens] if rows != tokens else out


def make_projection(mesh, scale_ndim: int, head: bool = False):
    """The SPMD op body over ``mesh``: per-rank x [T, 1280], wq_b [1280, 32768],
    its scale ([32768] or [32768, 1]), positions [T], RoPE table, ids [2] and,
    with ``head``, this half's head copy [1280, C]; all sharded on axis 0 ->
    [W*T, 64, 512]."""
    import jax
    from jax.sharding import PartitionSpec as P

    rows2, rows1 = P(AXIS, None), P(AXIS)
    scale_spec = rows1 if scale_ndim == 1 else rows2
    specs = (rows2, rows2, scale_spec, rows1, rows2, rows1)
    out_spec = P(AXIS, None, None)
    if head:
        specs = (*specs, rows2)

        def project(x, weight, scale, positions, table, ids, head):
            return jax.shard_map(
                project_q_pair_local,
                mesh=mesh,
                in_specs=specs,
                out_specs=out_spec,
                check_vma=False,
            )(x, weight, scale, positions, table, ids, head)

        return project, specs, out_spec

    def project(x, weight, scale, positions, table, ids):
        return jax.shard_map(
            project_q_pair_local,
            mesh=mesh,
            in_specs=specs,
            out_specs=out_spec,
            check_vma=False,
        )(x, weight, scale, positions, table, ids)

    return project, specs, out_spec


@functools.cache
def register_op(world: int, scale_ndim: int, head: bool = False) -> Callable:
    """The SPMD torch op (with ``head``: a seventh input, the resident-head copy);
    builds the mesh, so call it at load on every rank."""
    import jax
    from torch_tpu._internal.pallas import get_pallas_mesh

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    # Rank-aligned: mesh position i is rank i, and a MESH id names a rank.
    mesh = get_pallas_mesh((AXIS,), (world,))
    project, specs, out_spec = make_projection(mesh, scale_ndim, head)
    names = ("x", "weight", "scale", "positions", "table", "ids")
    if head:
        names = (*names, "head")

        def _op(x, weight, scale, positions, table, ids, head):
            return project(x, weight, scale, positions, table, ids, head)

    else:

        def _op(x, weight, scale, positions, table, ids):
            return project(x, weight, scale, positions, table, ids)

    _op.__annotations__ = {
        **{name: jax.Array for name in names},
        "return": jax.Array,
    }
    suffix = "_h" if head else ""
    op = cpu_export_jax_op(
        f"sglang_tpu_pallas::dsv41_qb_rope_pair_w{world}_s{scale_ndim}{suffix}",
        _op,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=(out_spec,),
    )
    op.register_fake(
        lambda x, *_: x.new_empty((x.shape[0], HEADS, HEAD_DIM), dtype=torch.bfloat16)
    )
    return op


def _log(rows: int, used: bool, padded: int) -> None:
    if torch.compiler.is_dynamo_compiling():
        return
    if (rows, used) in _LOGGED:
        return
    _LOGGED.add((rows, used))
    logger.info(
        "[dsv41] site=qb_rope_pair used=%s rows=%d padded=%d", used, rows, padded
    )


def maybe_project(layer, q_lora, weight, scale, positions, table, uniform):
    """The pair op's result for an eligible forward, else None (the caller runs
    the per-rank qb_rope op). The caller has checked ``supports_qb_rope``;
    ``uniform`` is ``output_projection.dp_rows_uniform`` of this forward (rank-global
    info, so both chip-mates take the same branch)."""
    ids = getattr(layer, IDS_ATTR, None)
    if ids is None:
        return None
    from sglang_tpu.models.deepseek_v41.output_projection import pair_allowed

    tokens = int(q_lora.shape[0])
    rows = padded_rows(tokens) if pair_allowed(uniform) else None
    _log(tokens, rows is not None, rows or 0)
    if rows is None:
        return None
    import torch.distributed as dist

    from sglang_tpu.models.deepseek_v41.qb_rope_head import PAIR_HEAD_ATTR

    head = getattr(layer, PAIR_HEAD_ATTR, None)
    if head is None:
        op = register_op(dist.get_world_size(), scale.dim())
        return op(q_lora, weight, scale, positions, table, ids)
    op = register_op(dist.get_world_size(), scale.dim(), True)
    return op(q_lora, weight, scale, positions, table, ids, head)


def prepare_model(model) -> int:
    """Give every target MQALayer the shared ids buffer and build the op.
    Runs after weight processing, on every rank. Returns the layer count."""
    if not enabled() or type(model).__name__ != "DeepseekV4ForCausalLM":
        return 0
    import torch.distributed as dist

    from sglang.srt.runtime_context import get_parallel
    from sglang_tpu.kernels.chip_pair import pair_ids
    from sglang_tpu.models.deepseek_v41.engram_columns import (
        _rank_locations,
        chip_groups,
    )
    from sglang_tpu.models.deepseek_v41.output_projection import pair_split_reason

    layers = [
        m
        for m in model.modules()
        if type(m).__name__ == "MQALayer" and hasattr(m, "wq_b")
    ]
    if not layers:
        return 0
    world = dist.get_world_size()
    reason = pair_split_reason(get_parallel(), world)
    groups = None
    if reason is None:
        try:
            groups = chip_groups(_rank_locations(world))
            row = pair_ids(groups, dist.get_rank())
        except ValueError as error:
            reason = f"no chip pairs: {error}"
    if reason is not None:
        logger.info("SGLANG_TPU_DSV41_QB_ROPE_CHIP_SPLIT off: %s", reason)
        return 0
    device = layers[0].wq_b.weight.device
    ids = torch.tensor(row, dtype=torch.int32).to(device)
    for layer in layers:
        layer.register_buffer(IDS_ATTR, ids, persistent=False)
        scale = layer.wq_b.weight_scale
        register_op(world, scale.dim())
    logger.info(
        "SGLANG_TPU_DSV41_QB_ROPE_CHIP_SPLIT: Q-B + RoPE split over chip pairs %s "
        "for forwards of <= %d rows per rank (%d layers)",
        groups,
        MAX_ROWS,
        len(layers),
    )
    return len(layers)
