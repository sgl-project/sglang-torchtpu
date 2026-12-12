# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 Engram K/V projection column-split over each chip's ranks.

In a decode step every attention-DP rank streams the whole per-channel FP8
Engram ``wkv`` weight ([6144, 25600], 157 MB per Engram layer) for a handful of
rows. With SGLANG_TPU_DSV41_ENGRAM_COLUMN_PARALLEL each rank also keeps one
column slice of that weight, the columns split between the ranks that share a
chip (a tpu7x chip's two TensorCores). In a forward of at most
``MAX_SHARDED_ROWS`` rows per rank, the chip's ranks exchange their rows,
quantized to FP8 with their row scales, each multiplies all of them by its
slice, and an all-to-all returns each row's columns to its rank: a chip
streams the weight once instead of once per core, and both exchanges stay on
the chip. Larger forwards keep the replicated projection, unchanged.

Each output element is ``apply_tpu_fp8_linear``'s: the same per-row
activation scale, the same full-K FP8 dot into F32, then times the row scale
and the column scale, in that order, rounded to BF16. Whether the slice dot
accumulates in the replicated dot's order depends on how XLA tiles it; the
split matched bit for bit up to 32
rows per rank on tpu7x and not at 64.

The op holds collectives, so every rank calls it in the same order with equal
shapes: under attention DP every rank runs the same token bucket, as the HBM
Engram lookup (``engram_hbm``) also requires.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence

import torch

from sglang.srt.layers.linear import ReplicatedLinear
from sglang_tpu._logging import get_logger

logger = get_logger(__name__)

# Single character: torch_tpu's local-shape helper iterates a spec entry.
_AXIS = "d"
# Decode buckets: the split matched the replicated projection's bits up to
# 32 rows per rank on tpu7x chip pairs, and not at 64.
MAX_SHARDED_ROWS = 32
# Bytes after a row's FP8 values in the row exchange: its F32 scale, padded to
# a whole 128-byte tile.
_ROW_TAIL = 128

Groups = tuple[tuple[int, ...], ...]


def chip_groups(locations: Sequence[tuple[object, int]]) -> Groups:
    """Mesh positions on each chip, ordered by core on the chip; chips in order
    of their lowest position. ``locations[i]`` is (chip key, core on chip) of
    mesh position i. A group's i-th member holds column slice i."""
    chips: dict[object, list[tuple[int, int]]] = {}
    for index, (chip, core) in enumerate(locations):
        chips.setdefault(chip, []).append((core, index))
    groups = tuple(
        tuple(index for _, index in sorted(members))
        for _, members in sorted(chips.items(), key=lambda item: min(item[1])[1])
    )
    if len({len(group) for group in groups}) != 1 or len(groups[0]) < 2:
        raise ValueError(
            f"Engram column split needs the same number (>= 2) of ranks on every "
            f"chip, got {groups}"
        )
    return groups


def _quantize_rows(x, dtype):
    """``_quantize_activation_per_row`` of fp8_linear: per-row amax scale."""
    import jax.numpy as jnp

    dtype_max = float(jnp.finfo(dtype).max)
    scale = jnp.maximum(
        jnp.max(jnp.abs(x), axis=1, keepdims=True).astype(jnp.float32) / dtype_max,
        1e-12,
    )
    return (x.astype(jnp.float32) / scale).astype(dtype), scale


def sharded_projection(x, w_cols, s_cols, groups: Groups):
    """[T, K] BF16 rows and this rank's [K, N / G] FP8 column slice with its
    [1, N / G] F32 scales -> [T, N] BF16: ``apply_tpu_fp8_linear`` of the full
    weight, one column slice per rank of each G-rank group."""
    import jax
    import jax.numpy as jnp

    rows, width = x.shape
    size, shard = len(groups[0]), w_cols.shape[1]
    # Always the explicit groups: with None the collective orders members by
    # mesh position, which differs from a chip group whose cores are reversed.
    split = [list(group) for group in groups]

    def exchange(value):
        # Tiled all-to-all of axis 0 within each group (members in group order).
        return jax.lax.all_to_all(
            value, _AXIS, 0, 0, tiled=True, axis_index_groups=split
        )

    x_q, x_scale = _quantize_rows(x, w_cols.dtype)
    tail = jax.lax.bitcast_convert_type(x_scale, jnp.uint8).reshape(rows, -1)
    tail = jnp.pad(tail, ((0, 0), (0, _ROW_TAIL - tail.shape[1])))
    packed = jnp.concatenate([jax.lax.bitcast_convert_type(x_q, jnp.uint8), tail], 1)
    # Every group member's rows: an all-to-all of copies.
    every = exchange(jnp.broadcast_to(packed[None], (size, *packed.shape)))
    every = every.reshape(size * rows, -1)
    every_q = jax.lax.bitcast_convert_type(every[:, :width], w_cols.dtype)
    every_scale = jax.lax.bitcast_convert_type(
        every[:, width : width + 4].reshape(size * rows, 1, 4), jnp.float32
    )
    # apply_tpu_fp8_linear: F32 dot, then * row scale * column scale.
    out = jax.lax.dot_general(
        every_q,
        w_cols,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    out = out * every_scale
    out = out * s_cols
    out = out.astype(x.dtype).reshape(size, rows, shard)
    # [destination member, T, cols] -> [source slice, T, cols]
    out = exchange(out)
    return jnp.transpose(out, (1, 0, 2)).reshape(rows, size * shard)


def make_projection(mesh, groups: Groups):
    """The SPMD projection over ``mesh``: (rows [W*T, K] BF16, column slices
    [W*K, N / G] FP8, their scales [W, N / G] F32), all sharded on axis 0, ->
    [W*T, N] BF16. The rank at position i of its group holds column slice i."""
    import jax
    from jax.sharding import PartitionSpec as P

    rows = P(_AXIS, None)

    def project(x, w_cols, s_cols):
        return jax.shard_map(
            functools.partial(sharded_projection, groups=groups),
            mesh=mesh,
            in_specs=(rows,) * 3,
            out_specs=rows,
            check_vma=False,
        )(x, w_cols, s_cols)

    return project


def _rank_locations(world: int) -> list[tuple[object, int]]:
    """(chip key, core on chip) of every rank, from the TPU runtime (the
    Pallas mesh's devices carry no coordinates)."""
    from sglang_tpu.pp_stage_chips import _stage_core_locations

    return [
        ((loc.slice_index, loc.coords), loc.core_on_chip)
        for loc in _stage_core_locations(range(world))
    ]


@functools.cache
def _projection_op(world: int, groups: Groups, width: int, out_features: int):
    """Torch op of ``make_projection``; builds the mesh, so call it at load on
    every rank. One op per shape, shared by the Engram layers."""
    import jax
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal.pallas import get_pallas_mesh

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    # get_pallas_mesh is rank-aligned: mesh position i is distributed rank i.
    mesh = get_pallas_mesh((_AXIS,), (world,))
    from sglang_tpu.models.deepseek_v41.fused_ep_mesh_check import check_pallas_mesh

    check_pallas_mesh(
        mesh, site="engram_columns", whole_chips=True
    )  # SGLANG_TPU_DSV41_FUSED_EP_MESH_CHECK
    project = make_projection(mesh, groups)

    def _wrapped(x, w_cols, s_cols):
        return project(x, w_cols, s_cols)

    # TorchTPU's signature check needs annotation objects; this module's
    # `from __future__ import annotations` would leave strings.
    _wrapped.__annotations__ = {
        "x": jax.Array,
        "w_cols": jax.Array,
        "s_cols": jax.Array,
        "return": jax.Array,
    }

    size = len(groups[0])
    op = cpu_export_jax_op(
        f"sglang_tpu_pallas::dsv41_engram_column_wkv_w{world}_g{size}"
        f"_k{width}_n{out_features}",
        _wrapped,
        mesh=mesh,
        input_partition_specs=(P(_AXIS, None),) * 3,
        output_partition_specs=(P(_AXIS, None),),
    )
    op.register_fake(lambda x, *_: x.new_empty((x.shape[0], out_features)))
    logger.info(
        "DSV4.1 Engram column-parallel wkv: chip groups %s, %d of %d columns per "
        "rank, up to %d rows per rank",
        groups,
        out_features // size,
        out_features,
        MAX_SHARDED_ROWS,
    )
    return op


class ColumnSplitWkv(ReplicatedLinear):
    """An Engram ``wkv`` that also holds this rank's column slice: forwards of
    at most ``MAX_SHARDED_ROWS`` BF16 rows run the chip-pair op, the rest the
    replicated projection. The loaded parameters are untouched; the slice is
    a copy taken once after weight processing, so online weight updates are
    refused (``_derived_weight_cache_error``)."""

    column_op = None

    def forward(self, x: torch.Tensor):
        rows = x.numel() // x.shape[-1] if x.dim() and x.shape[-1] else 0
        decode = self.column_op is not None and 0 < rows <= MAX_SHARDED_ROWS
        if not decode or x.dtype != torch.bfloat16:
            if decode:
                _log_engagement(rows, False, f"dtype {x.dtype}")
            return super().forward(x)
        _log_engagement(rows, True, "")
        out = self.column_op(
            x.reshape(rows, x.shape[-1]), self.column_weight, self.column_scale
        )
        return out.reshape(*x.shape[:-1], out.shape[-1]), None


def _log_engagement(rows: int, used: bool, reason: str) -> None:
    # Once per traced row count. The direct tracer sets torch.compiler's
    # is_compiling flag while it traces, so only Dynamo (which cannot trace a
    # logger call) is skipped here.
    if torch.compiler.is_dynamo_compiling():
        return
    _log_engaged_once(rows, used, reason)


@functools.cache
def _log_engaged_once(rows: int, used: bool, reason: str) -> None:
    logger.info(
        "[dsv41] site=engram_column_wkv used=%s rows=%d%s",
        used,
        rows,
        f" reason={reason}" if reason else "",
    )


def column_split_reason(wkv, parallel, world: int) -> str | None:
    """Why ``wkv`` keeps only the replicated projection, or None to split it."""
    if parallel.attn_dp_size != world or world < 2 or parallel.attn_tp_size != 1:
        return (
            "it needs attention DP over the whole world at attention TP 1, got "
            f"attn_dp_size {parallel.attn_dp_size} attn_tp_size "
            f"{parallel.attn_tp_size} world {world}"
        )
    if parallel.pp_size != 1:
        return f"pipeline parallel {parallel.pp_size}"
    if type(wkv) is not ReplicatedLinear:
        return f"wkv is a {type(wkv).__name__}"
    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod

    method = wkv.quant_method
    # The replicated path this op reproduces: Fp8LinearMethod.apply into
    # apply_tpu_fp8_linear (no Marlin, no MXFP8, channelwise runtime scales).
    if (
        type(method) is not Fp8LinearMethod
        or getattr(method, "use_marlin", False)
        or getattr(method, "use_mxfp8", False)
    ):
        return f"wkv's quant method {type(method).__name__} is not channelwise FP8"
    weight = getattr(wkv, "weight", None)
    scale = getattr(wkv, "weight_scale", None)
    shape = (wkv.input_size, wkv.output_size)
    if (
        weight is None
        or scale is None
        or weight.dtype != torch.float8_e4m3fn
        or tuple(weight.shape) != shape
        or getattr(wkv, "weight_block_size", None) is not None
        or wkv.bias is not None
        or tuple(scale.shape) not in ((shape[1],), (shape[1], 1))
    ):
        return (
            "it needs the per-channel FP8 [K, N] weight and [N] scales "
            "apply_tpu_fp8_linear reads, no bias"
        )
    return None


def prepare_model(model) -> int:
    """Give every eligible Engram ``wkv`` of ``model`` its column slice; returns
    how many. Runs after the quant methods' weight processing (per-channel FP8
    exists only then), on every rank."""
    import torch.distributed as dist

    from sglang.srt.layers.engram import Engram
    from sglang.srt.runtime_context import get_parallel

    engrams = [m for m in model.modules() if isinstance(m, Engram)]
    if not engrams:
        return 0
    world = dist.get_world_size()
    parallel = get_parallel()
    reasons = {column_split_reason(e.wkv, parallel, world) for e in engrams}
    reasons.discard(None)
    if reasons:
        logger.info("DSV4.1 Engram wkv kept replicated: %s", "; ".join(reasons))
        return 0
    groups = chip_groups(_rank_locations(world))
    rank = dist.get_rank()
    group = next(group for group in groups if rank in group)
    index, size = group.index(rank), len(group)
    # Validate every layer before changing any.
    for engram in engrams:
        out_features = engram.wkv.weight.shape[1]
        if out_features % (size * 128):
            raise ValueError(
                f"Engram wkv's {out_features} columns do not split into {size} "
                "slices of whole 128-lane tiles"
            )
    for engram in engrams:
        wkv = engram.wkv
        width, out_features = wkv.weight.shape
        shard = out_features // size
        cols = slice(index * shard, (index + 1) * shard)
        # Owned tensors built from host copies: under DEFER_AND_FUSE a device
        # slice (even cloned) stays a deferred as_strided over the parameter,
        # re-run as its own eager program before the compiled call that lifts
        # it (output_projection.prepare_layer).
        device = wkv.weight.device
        column_weight = wkv.weight.data.to("cpu", copy=True)[:, cols].clone().to(device)
        column_scale = (
            wkv.weight_scale.data.to("cpu", torch.float32, copy=True)
            .reshape(1, -1)[:, cols]
            .clone()
            .to(device)
        )
        wkv.__class__ = ColumnSplitWkv
        # Buffers, so the direct tracer lifts them as graph inputs.
        wkv.register_buffer("column_weight", column_weight, persistent=False)
        wkv.register_buffer("column_scale", column_scale, persistent=False)
        wkv.column_op = _projection_op(world, groups, width, out_features)
        # An in-place weight update would not reach the slice copy: the weight
        # updater refuses up front (every rank alike).
        wkv._derived_weight_cache_error = (
            "Online weight updates are not supported with "
            "SGLANG_TPU_DSV41_ENGRAM_COLUMN_PARALLEL: the Engram wkv column "
            "slices would keep the old weights. Restart without it to update "
            "weights."
        )
    logger.info(
        "DSV4.1 Engram column-parallel wkv on %d layers: rank %d holds columns "
        "[%d, %d) (+%.1f MB per layer)",
        len(engrams),
        rank,
        index * shard,
        (index + 1) * shard,
        column_weight.numel() / 1e6,
    )
    return len(engrams)
