# SPDX-License-Identifier: Apache-2.0
"""Torch custom ops for one-shot (single-hop) TPU collectives.

XLA's all-gather has a high fixed latency even for one token row;
these Pallas kernels write every shard straight to every peer instead.
"""

import functools
from collections.abc import Callable
from threading import Lock

import torch

_OPS: dict[int, Callable] = {}
_OPS_LOCK = Lock()


@functools.cache
def _get_mesh(world_size: int):
    return torch.tpu.pallas.get_pallas_mesh(("model",), (world_size,))


def _build_all_gather_op(key: tuple[int, int]) -> Callable:
    import jax
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.kernels.oneshot_all_gather import (
        oneshot_all_gather,
    )
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    world_size, group_size = key
    mesh = _get_mesh(world_size)
    out_spec = P() if group_size == world_size else P("model")
    sharded = jax.shard_map(
        functools.partial(
            oneshot_all_gather, world_size=world_size, group_size=group_size
        ),
        mesh=mesh,
        in_specs=(P("model"), P("model")),
        out_specs=out_spec,
        check_vma=False,
    )

    def _wrapped(x: jax.Array, rank_input: jax.Array) -> jax.Array:
        return sharded(x, rank_input)

    op_name = (
        f"sglang_tpu_pallas::oneshot_all_gather_tp{world_size}"
        if group_size == world_size
        else f"sglang_tpu_pallas::oneshot_all_gather_tp{world_size}_g{group_size}"
    )
    return cpu_export_jax_op(
        op_name,
        _wrapped,
        mesh=mesh,
        input_partition_specs=(P("model"), P("model")),
        output_partition_specs=(out_spec,),
    )


def _cached_op(
    cache: dict[int, Callable], world_size: int, build: Callable[[int], Callable]
) -> Callable:
    op = cache.get(world_size)
    if op is not None:
        return op
    with _OPS_LOCK:
        op = cache.get(world_size)
        if op is None:
            op = build(world_size)
            cache[world_size] = op
    return op


def get_oneshot_all_gather_op(
    world_size: int, group_size: int | None = None
) -> Callable:
    gs = world_size if group_size is None else group_size
    return _cached_op(_OPS, (world_size, gs), _build_all_gather_op)


def oneshot_all_gather(
    x: torch.Tensor,
    *,
    rank_input: torch.Tensor,
    world_size: int,
    group_size: int | None = None,
) -> torch.Tensor:
    """All-gather ``x`` [m, n] along dim 0 in subgroup order -> [group_size * m, n]."""
    gs = world_size if group_size is None else group_size
    out = get_oneshot_all_gather_op(world_size, gs)(x, rank_input)
    return out.reshape(gs * x.shape[0], *x.shape[1:])


_A2A_OPS: dict[int, Callable] = {}


def _build_all_to_all_op(world_size: int) -> Callable:
    import jax
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.kernels.oneshot_all_to_all import oneshot_all_to_all as kernel
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    mesh = _get_mesh(world_size)
    # Each device's [world_size, rows, 128] input and output: its "model" slice.
    sharded = jax.shard_map(
        functools.partial(kernel, world_size=world_size),
        mesh=mesh,
        in_specs=(P("model"),),
        out_specs=P("model"),
        check_vma=False,
    )

    def _wrapped(x: jax.Array) -> jax.Array:
        return sharded(x)

    return cpu_export_jax_op(
        f"sglang_tpu_pallas::oneshot_all_to_all_tp{world_size}",
        _wrapped,
        mesh=mesh,
        input_partition_specs=(P("model"),),
        output_partition_specs=(P("model"),),
    )


def get_oneshot_all_to_all_op(world_size: int) -> Callable:
    return _cached_op(_A2A_OPS, world_size, _build_all_to_all_op)


# Rows of a [rows, 128] block: whole tiles for 8- to 32-bit dtypes.
_A2A_ROW_ALIGN = 32


def oneshot_all_to_all(x: torch.Tensor, *, world_size: int) -> torch.Tensor:
    """Row ``j`` of ``x`` [world_size, n] goes to TP rank ``j``; row ``i`` of the
    result came from TP rank ``i``. TP must span the world (TP rank = mesh
    position, see kernels/oneshot_all_to_all.py); rows pad to whole tiles."""
    n = x.shape[1]
    block = _A2A_ROW_ALIGN * 128
    padded = -(-n // block) * block
    if padded != n:
        x = torch.nn.functional.pad(x, (0, padded - n))
    out = get_oneshot_all_to_all_op(world_size)(
        x.contiguous().view(world_size, padded // 128, 128)
    ).view(world_size, padded)
    return out if padded == n else out[:, :n].contiguous()


_XLA_A2A_OPS: dict[tuple[int, int, int], Callable] = {}


def _build_xla_all_to_all_op(key: tuple) -> Callable:
    import jax
    from jax import lax
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal.pallas import get_pallas_mesh

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    world_size, split_axis, concat_axis, pg_key = key
    if pg_key is None:
        mesh = _get_mesh(world_size)
        tag = f"tp{world_size}"
    else:
        mesh = get_pallas_mesh(("model",), (world_size,), process_group=pg_key)
        tag = f"pg{world_size}"
    sharded = jax.shard_map(
        lambda x: lax.all_to_all(x, "model", split_axis, concat_axis, tiled=True),
        mesh=mesh,
        in_specs=(P("model"),),
        out_specs=P("model"),
        check_vma=False,
    )

    def _wrapped(x: jax.Array) -> jax.Array:
        return sharded(x)

    return cpu_export_jax_op(
        f"sglang_tpu_xla::all_to_all_{tag}_s{split_axis}_c{concat_axis}",
        _wrapped,
        mesh=mesh,
        input_partition_specs=(P("model"),),
        output_partition_specs=(P("model"),),
    )


def get_xla_all_to_all_op(
    world_size: int, split_axis: int, concat_axis: int, process_group=None
) -> Callable:
    return _cached_op(
        _XLA_A2A_OPS,
        (world_size, split_axis, concat_axis, process_group),
        _build_xla_all_to_all_op,
    )


def xla_all_to_all(
    x: torch.Tensor,
    *,
    world_size: int,
    split_axis: int,
    concat_axis: int,
    process_group=None,
) -> torch.Tensor:
    """XLA all-to-all over the TP world or a subgroup process_group."""
    if x.shape[split_axis] % world_size:
        raise ValueError(
            f"split axis {split_axis} of {tuple(x.shape)} not divisible by {world_size}"
        )
    return get_xla_all_to_all_op(
        world_size, split_axis, concat_axis, process_group=process_group
    )(x.contiguous())


_XLA_AG_OPS: dict[int, Callable] = {}
_XLA_RS_OPS: dict[int, Callable] = {}


def _build_xla_all_gather_op(key) -> Callable:
    import jax
    from jax import lax
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    world_size, group_size = key if isinstance(key, tuple) else (key, key)
    mesh = _get_mesh(world_size)
    if group_size == world_size:
        groups = None
        out_spec = P()
        op_name = f"sglang_tpu_xla::all_gather_tp{world_size}"
    else:
        groups = tuple(
            tuple(range(g * group_size, (g + 1) * group_size))
            for g in range(world_size // group_size)
        )
        out_spec = P("model")
        op_name = f"sglang_tpu_xla::all_gather_tp{world_size}_g{group_size}"
    sharded = jax.shard_map(
        lambda x: lax.all_gather(
            x, "model", axis=0, axis_index_groups=groups, tiled=True
        ),
        mesh=mesh,
        in_specs=(P("model"),),
        out_specs=out_spec,
        check_vma=False,
    )

    def _wrapped(x: jax.Array) -> jax.Array:
        return sharded(x)

    return cpu_export_jax_op(
        op_name,
        _wrapped,
        mesh=mesh,
        input_partition_specs=(P("model"),),
        output_partition_specs=(out_spec,),
    )


def _build_xla_reduce_scatter_op(key) -> Callable:
    import jax
    from jax import lax
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    world_size, group_size = key if isinstance(key, tuple) else (key, key)
    mesh = _get_mesh(world_size)
    if group_size == world_size:
        groups = None
        op_name = f"sglang_tpu_xla::reduce_scatter_tp{world_size}"
    else:
        groups = tuple(
            tuple(range(g * group_size, (g + 1) * group_size))
            for g in range(world_size // group_size)
        )
        op_name = f"sglang_tpu_xla::reduce_scatter_tp{world_size}_g{group_size}"
    sharded = jax.shard_map(
        lambda x: lax.psum_scatter(
            x, "model", scatter_dimension=0, axis_index_groups=groups, tiled=True
        ),
        mesh=mesh,
        in_specs=(P("model"),),
        out_specs=P("model"),
        check_vma=False,
    )

    def _wrapped(x: jax.Array) -> jax.Array:
        return sharded(x)

    return cpu_export_jax_op(
        op_name,
        _wrapped,
        mesh=mesh,
        input_partition_specs=(P("model"),),
        output_partition_specs=(P("model"),),
    )


def get_xla_all_gather_op(world_size: int, group_size: int | None = None) -> Callable:
    gs = world_size if group_size is None else group_size
    key = world_size if gs == world_size else (world_size, gs)
    return _cached_op(_XLA_AG_OPS, key, _build_xla_all_gather_op)


def get_xla_reduce_scatter_op(world_size: int, group_size: int | None = None) -> Callable:
    gs = world_size if group_size is None else group_size
    key = world_size if gs == world_size else (world_size, gs)
    return _cached_op(_XLA_RS_OPS, key, _build_xla_reduce_scatter_op)
