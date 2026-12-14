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
# Against the per-rank op the split wins at 6 and 12 rows per rank and loses
# from 24: past one 16-row tile the swap and copies outgrow the halved weight
# stream. So the split runs up to 16 rows per rank.
MAX_ROWS = 16
HEADS = 64
HEAD_DIM = 512
# Non-persistent buffer on each target MQALayer: this rank's [2] int32
# (chip-mate rank, half). One tensor shared by every layer: one compiled input.
IDS_ATTR = "dsv41_qb_pair_ids"
# SGLANG_TPU_DSV41_DRAFT_QB_ROPE: the draft forwards (rows per rank) that may pair.
DRAFT_PAIR_TOKENS = frozenset({5, 10})
# SGLANG_TPU_DSV41_DRAFT_QB_ROPE_WIDE_ROWS: the wider draft forwards that may pair
# (4 / 8 / 16 requests x the 5-token block per rank; fused chip pair only, each
# up to QB_ROPE_PAIR_MAX_ROWS).
DRAFT_WIDE_TOKENS = frozenset({20, 40, 80})
_LOGGED: set = set()


def enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_CHIP_SPLIT.get())


def max_rows() -> int:
    """The largest rows per rank the pair takes: ``MAX_ROWS``, or with the fused
    pair SGLANG_TPU_DSV41_QB_ROPE_PAIR_MAX_ROWS (16..112)."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.kernels.qb_rope import PAIR_OWN_ROWS_MAX

    if not fused_enabled():
        return MAX_ROWS
    rows = int(tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_PAIR_MAX_ROWS.get())
    if not MAX_ROWS <= rows <= PAIR_OWN_ROWS_MAX:
        raise ValueError(
            f"SGLANG_TPU_DSV41_QB_ROPE_PAIR_MAX_ROWS={rows}: "
            f"must be in [{MAX_ROWS}, {PAIR_OWN_ROWS_MAX}]"
        )
    return rows


def draft_pair_tokens() -> frozenset:
    """The draft forwards (rows per rank) that may pair: ``DRAFT_PAIR_TOKENS``, plus
    with SGLANG_TPU_DSV41_DRAFT_QB_ROPE_WIDE_ROWS on the fused chip pair each of
    ``DRAFT_WIDE_TOKENS`` up to QB_ROPE_PAIR_MAX_ROWS."""
    from sglang_tpu.envs import envs as tpu_envs

    if (
        tpu_envs.SGLANG_TPU_DSV41_DRAFT_QB_ROPE_WIDE_ROWS.get()
        and enabled()
        and _draft_enabled()
        and fused_enabled()
    ):
        limit = max_rows()
        return DRAFT_PAIR_TOKENS | {t for t in DRAFT_WIDE_TOKENS if t <= limit}
    return DRAFT_PAIR_TOKENS


def padded_rows(tokens: int) -> Optional[int]:
    """Rows per core the exchange runs at (a multiple of 16), or None above
    ``max_rows()`` (the per-rank op)."""
    from sglang_tpu.kernels.chip_pair import PAIR_ROW_STEP

    if tokens <= 0 or tokens > max_rows():
        return None
    return -(-tokens // PAIR_ROW_STEP) * PAIR_ROW_STEP


def project_q_pair_local_from_rows(
    x, weight, scale, rows, ids, head=None, fused=False, flat=False
):
    """``project_q_pair_local`` on this rank's shared RoPE rows [T, 64]
    (``cos_sin_rows(table, positions)``; SGLANG_TPU_DSV41_SHARED_ROPE_ROWS)."""
    return project_q_pair_local(
        x, weight, scale, None, None, ids, head, fused, flat, rope=rows
    )


def project_q_pair_local(
    x,
    weight,
    scale,
    positions,
    table,
    ids,
    head=None,
    fused=False,
    flat=False,
    rope=None,
):
    """One rank's Q-B + RoPE inside ``shard_map``: gather both cores' rows,
    project this core's half of the heads, swap. ``qb_rope.project_q``'s result.
    ``head``: this half's resident-head copy (SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD).
    ``fused`` (SGLANG_TPU_DSV41_QB_ROPE_PAIR_FUSED): one qb_rope call exchanges the
    rows and writes each head pair's real rows to their owner (no gather or swap
    kernel, no outside slice), bit for bit the same; it reads ``head`` as the
    unfused chip pair does."""
    from sglang_tpu.dsv4.rope import cos_sin_rows
    from sglang_tpu.kernels import chip_pair
    from sglang_tpu.models.deepseek_v41.kernels import qb_rope

    tokens = x.shape[0]
    rows = padded_rows(tokens)
    assert rows is not None, tokens
    if rope is None:
        rope = cos_sin_rows(table, positions)
    if fused:
        own = rows  # a multiple of qb_rope.PAIR_OWN_ROWS
        return qb_rope.fused_qb_rope(
            chip_pair.pad_rows(x, own),
            weight,
            scale.reshape(-1),
            chip_pair.pad_rows(rope, own),
            pair_ids=ids,
            pair_real=tokens,
            **({} if head is None else {"head": head}),
            **({"pair_flat": True} if flat else {}),
        )
    assert rows <= MAX_ROWS, (tokens, rows)  # the unfused pair stays at 16 rows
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


def make_projection(
    mesh,
    scale_ndim: int,
    head: bool = False,
    fused: bool = False,
    flat: bool = False,
    from_rows: bool = False,
):
    """The SPMD op body over ``mesh``: per-rank x [T, 1280], wq_b [1280, 32768],
    its scale ([32768] or [32768, 1]), positions [T], RoPE table, ids [2] and,
    with ``head``, this half's head copy [1280, C]; all sharded on axis 0 ->
    [W*T, 64, 512]. ``from_rows`` (SGLANG_TPU_DSV41_SHARED_ROPE_ROWS): the RoPE
    rows [T, 64] instead of positions and table (one input fewer)."""
    import jax
    from jax.sharding import PartitionSpec as P

    rows2, rows1 = P(AXIS, None), P(AXIS)
    scale_spec = rows1 if scale_ndim == 1 else rows2
    out_spec = P(AXIS, None, None)
    if from_rows:
        specs = (rows2, rows2, scale_spec, rows2, rows1)
        local = functools.partial(
            project_q_pair_local_from_rows, fused=fused, flat=flat
        )
        if head:
            specs = (*specs, rows2)

        def project_rows(*args):
            return jax.shard_map(
                local,
                mesh=mesh,
                in_specs=specs,
                out_specs=out_spec,
                check_vma=False,
            )(*args)

        return project_rows, specs, out_spec
    specs = (rows2, rows2, scale_spec, rows1, rows2, rows1)
    local = functools.partial(project_q_pair_local, fused=fused, flat=flat)
    if head:
        specs = (*specs, rows2)

        def project(x, weight, scale, positions, table, ids, head):
            return jax.shard_map(
                local,
                mesh=mesh,
                in_specs=specs,
                out_specs=out_spec,
                check_vma=False,
            )(x, weight, scale, positions, table, ids, head)

        return project, specs, out_spec

    def project(x, weight, scale, positions, table, ids):
        return jax.shard_map(
            local,
            mesh=mesh,
            in_specs=specs,
            out_specs=out_spec,
            check_vma=False,
        )(x, weight, scale, positions, table, ids)

    return project, specs, out_spec


def fused_enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_PAIR_FUSED.get())


def flat_enabled() -> bool:
    """SGLANG_TPU_DSV41_QB_ROPE_PAIR_FLAT (only with QB_ROPE_PAIR_FUSED)."""
    from sglang_tpu.envs import envs as tpu_envs

    return fused_enabled() and bool(tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_PAIR_FLAT.get())


def register_op(
    world: int,
    scale_ndim: int,
    head: bool = False,
    fused: bool = False,
    from_rows: bool = False,
) -> Callable:
    """The SPMD torch op (with ``head``: a seventh input, the resident-head copy);
    builds the mesh, so call it at load on every rank. The flat kernel
    (SGLANG_TPU_DSV41_QB_ROPE_PAIR_FLAT) is part of the cache key. ``from_rows``
    (SGLANG_TPU_DSV41_SHARED_ROPE_ROWS): the op on RoPE rows instead of positions
    and table."""
    if from_rows:
        return _register_rows_op(
            world, scale_ndim, head, fused, fused and flat_enabled()
        )
    return _register_op(world, scale_ndim, head, fused, fused and flat_enabled())


@functools.cache
def _register_rows_op(
    world: int, scale_ndim: int, head: bool, fused: bool, flat: bool
) -> Callable:
    import jax
    from torch_tpu._internal.pallas import get_pallas_mesh

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    # Rank-aligned, as _register_op's mesh.
    mesh = get_pallas_mesh((AXIS,), (world,))
    from sglang_tpu.models.deepseek_v41.fused_ep_mesh_check import check_pallas_mesh

    check_pallas_mesh(
        mesh, site="qb_rope_pair_rows", whole_chips=True
    )  # SGLANG_TPU_DSV41_FUSED_EP_MESH_CHECK
    project, specs, out_spec = make_projection(
        mesh, scale_ndim, head, fused, flat, from_rows=True
    )
    if head:

        def _op(x, weight, scale, rows, ids, head):
            return project(x, weight, scale, rows, ids, head)

    else:

        def _op(x, weight, scale, rows, ids):
            return project(x, weight, scale, rows, ids)

    names = ("x", "weight", "scale", "rows", "ids") + (("head",) if head else ())
    _op.__annotations__ = {
        **{name: jax.Array for name in names},
        "return": jax.Array,
    }
    suffix = ("_h" if head else "") + ("_f" if fused else "") + ("l" if flat else "")
    op = cpu_export_jax_op(
        f"sglang_tpu_pallas::dsv41_qb_rope_pair_w{world}_s{scale_ndim}{suffix}_rows",
        _op,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=(out_spec,),
    )
    op.register_fake(
        lambda x, *_: x.new_empty((x.shape[0], HEADS, HEAD_DIM), dtype=torch.bfloat16)
    )
    return op


@functools.cache
def _register_op(
    world: int, scale_ndim: int, head: bool, fused: bool, flat: bool
) -> Callable:
    import jax
    from torch_tpu._internal.pallas import get_pallas_mesh

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    # Rank-aligned: mesh position i is rank i, and a MESH id names a rank.
    mesh = get_pallas_mesh((AXIS,), (world,))
    from sglang_tpu.models.deepseek_v41.fused_ep_mesh_check import check_pallas_mesh

    check_pallas_mesh(
        mesh, site="qb_rope_pair", whole_chips=True
    )  # SGLANG_TPU_DSV41_FUSED_EP_MESH_CHECK
    project, specs, out_spec = make_projection(mesh, scale_ndim, head, fused, flat)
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
    suffix = ("_h" if head else "") + ("_f" if fused else "") + ("l" if flat else "")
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
    if flat_enabled():
        # SGLANG_TPU_DSV41_QB_ROPE_PAIR_FLAT: the pair ran as the flat kernel.
        logger.info("[dsv41] site=qb_rope_pair_flat used=%s rows=%d", used, rows)


def maybe_project(
    layer, q_lora, weight, scale, positions, table, uniform, rope_rows=None
):
    """The pair op's result for an eligible forward, else None (the caller runs
    the per-rank qb_rope op). The caller has checked ``supports_qb_rope``;
    ``uniform`` is ``output_projection.dp_rows_uniform`` of this forward (rank-global
    info, so both chip-mates take the same branch). ``rope_rows``
    (SGLANG_TPU_DSV41_SHARED_ROPE_ROWS): the forward's shared ``cos_sin_rows(table,
    positions)``; the pair then runs on them (bitwise the same)."""
    ids = getattr(layer, IDS_ATTR, None)
    if ids is None:
        return None
    from sglang_tpu.models.deepseek_v41.output_projection import pair_allowed

    tokens = int(q_lora.shape[0])
    if type(layer).__name__ == "DSparkAttention" and tokens not in draft_pair_tokens():
        # Draft stages pair only at their 5 / 10-row block forwards (the lockstep
        # bucketed draft decode; 20 / 40 / 80 too with DRAFT_QB_ROPE_WIDE_ROWS); other
        # draft row counts keep the per-rank op.
        return None
    rows = padded_rows(tokens) if pair_allowed(uniform) else None
    _log(tokens, rows is not None, rows or 0)
    if rows is None:
        return None
    import torch.distributed as dist

    from sglang_tpu.models.deepseek_v41.qb_rope_head import PAIR_HEAD_ATTR

    head = getattr(layer, PAIR_HEAD_ATTR, None)
    world, fused = dist.get_world_size(), fused_enabled()
    if rope_rows is not None:
        op = register_op(world, scale.dim(), head is not None, fused, from_rows=True)
        extra = () if head is None else (head,)
        return op(q_lora, weight, scale, rope_rows, ids, *extra)
    if head is None:
        op = register_op(world, scale.dim(), False, fused)
        return op(q_lora, weight, scale, positions, table, ids)
    op = register_op(world, scale.dim(), True, fused)
    return op(q_lora, weight, scale, positions, table, ids, head)


def _draft_only() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_PAIR_DRAFT_ONLY.get())


def _draft_enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_DRAFT_QB_ROPE.get())


def prepare_model(model) -> int:
    """Give every target MQALayer (and, with SGLANG_TPU_DSV41_DRAFT_QB_ROPE, every
    DSpark draft stage) the shared ids buffer and build the op.
    Runs after weight processing, on every rank. Returns the layer count."""
    if not enabled():
        return 0
    draft = _draft_enabled() and type(model).__name__ == "DeepseekV4ForCausalLMDSpark"
    if not draft and type(model).__name__ != "DeepseekV4ForCausalLM":
        return 0
    if not draft and _draft_only():
        # SGLANG_TPU_DSV41_QB_ROPE_PAIR_DRAFT_ONLY: target layers get no ids, so they
        # keep the per-rank op (and its resident head copy); only the draft pairs.
        logger.info(
            "[dsv41] qb_rope pair: draft only, target layers keep the per-rank op"
        )
        return 0
    import torch.distributed as dist

    from sglang.srt.runtime_context import get_parallel
    from sglang_tpu.kernels.chip_pair import pair_ids
    from sglang_tpu.models.deepseek_v41.engram_columns import (
        _rank_locations,
        chip_groups,
    )
    from sglang_tpu.models.deepseek_v41.output_projection import pair_split_reason

    # SGLANG_TPU_DSV41_DRAFT_QB_ROPE: the DSpark draft model's attention stages too.
    kind = "DSparkAttention" if draft else "MQALayer"
    layers = [
        m for m in model.modules() if type(m).__name__ == kind and hasattr(m, "wq_b")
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
    from sglang_tpu.envs import envs as tpu_envs

    shared_rows = bool(tpu_envs.SGLANG_TPU_DSV41_SHARED_ROPE_ROWS.get())
    device = layers[0].wq_b.weight.device
    ids = torch.tensor(row, dtype=torch.int32).to(device)
    for layer in layers:
        layer.register_buffer(IDS_ATTR, ids, persistent=False)
        scale = layer.wq_b.weight_scale
        register_op(world, scale.dim(), False, fused_enabled())
        if shared_rows:
            # SGLANG_TPU_DSV41_SHARED_ROPE_ROWS: the variant on the shared rows.
            register_op(world, scale.dim(), False, fused_enabled(), from_rows=True)
    logger.info(
        "SGLANG_TPU_DSV41_QB_ROPE_CHIP_SPLIT: Q-B + RoPE split over chip pairs %s "
        "for forwards of <= %d rows per rank (%d %s layers)",
        groups,
        max_rows(),
        len(layers),
        "draft" if draft else "target",
    )
    return len(layers)
