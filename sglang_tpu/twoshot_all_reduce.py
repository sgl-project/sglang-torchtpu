# SPDX-License-Identifier: Apache-2.0
"""Two-shot Pallas all-reduce for decode-sized TP reductions of row-parallel linears.

``install_twoshot_all_reduce(module, names)`` wraps reducing, bias-free
RowParallelLinear children so that small all-reduces run through
``kernels/twoshot_all_reduce.py``; every other call keeps the linear's own reduction.
"""

import functools
import logging
from collections.abc import Callable
from threading import Lock

import torch

from sglang.srt.distributed.utils import get_group_rank_size
from sglang.srt.layers.linear import RowParallelLinear
from sglang.srt.layers.moe.utils import should_skip_mlp_all_reduce
from sglang.srt.runtime_context import get_forward
from sglang_tpu.kernels.twoshot_all_reduce import (
    DEFAULT_TP8_ICI_PEER_OFFSETS,
    TWOSHOT_ALL_REDUCE_MAX_BYTES,
)

logger = logging.getLogger(__name__)

_OPS: dict[int, Callable] = {}
_OPS_LOCK = Lock()


@functools.cache
def _get_mesh(world_size: int):
    return torch.tpu.pallas.get_pallas_mesh(("model",), (world_size,))


def _resolve_tp8_ici_peer_offsets(mesh) -> tuple[int, int]:
    """Return the two 1-hop ICI XOR peer offsets in ``mesh`` index space.

    On a TPU v7x 2x2x1 host, ``get_pallas_mesh`` orders ranks by torch rank ->
    physical device id ``[0, 1, 4, 5, 6, 7, 2, 3]`` (Gray-code ring), where
    ``me ^ 2`` and ``me ^ 6`` are the 1-hop X/Y neighbors and ``me ^ 4`` is the
    2-hop diagonal. On a linear ``[0..7]`` mesh, ``me ^ 2`` and ``me ^ 4`` are
    the 1-hop neighbors. Resolving from runtime chip coordinates ensures the
    2D butterfly always uses 1-hop links on every mesh ordering.
    """
    devs = getattr(mesh, "devices", None)
    if devs is None:
        return DEFAULT_TP8_ICI_PEER_OFFSETS
    try:
        flat = list(devs.flat)
    except (AttributeError, TypeError):
        return DEFAULT_TP8_ICI_PEER_OFFSETS
    if len(flat) != 8:
        return DEFAULT_TP8_ICI_PEER_OFFSETS

    try:
        dev_ids = [int(d.id) for d in flat]
    except (AttributeError, TypeError, ValueError):
        return DEFAULT_TP8_ICI_PEER_OFFSETS

    from sglang_tpu.pp_stage_chips import global_device_coords_by_id

    coords_by_id = global_device_coords_by_id()

    if not all(did in coords_by_id for did in dev_ids):
        for d, did in zip(flat, dev_ids):
            raw_coords = getattr(d, "coords", None)
            if raw_coords:
                coords_by_id[did] = tuple(int(c) for c in raw_coords)

    if all(did in coords_by_id for did in dev_ids):
        coords = [coords_by_id[did] for did in dev_ids]
        if all(coords[r] == coords[r ^ 1] for r in range(8)):
            one_hop = [
                off
                for off in (2, 4, 6)
                if all(
                    sum(abs(a - b) for a, b in zip(coords[r], coords[r ^ off])) == 1
                    for r in range(8)
                )
            ]
            if len(one_hop) == 2:
                return (one_hop[0], one_hop[1])

    if dev_ids == [0, 1, 2, 3, 4, 5, 6, 7]:
        return (2, 4)
    return DEFAULT_TP8_ICI_PEER_OFFSETS


def _build_op(world_size: int) -> Callable:
    import jax
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.kernels.twoshot_all_reduce import twoshot_all_reduce
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    mesh = _get_mesh(world_size)
    ici_peer_offsets = (
        _resolve_tp8_ici_peer_offsets(mesh) if world_size == 8 else None
    )
    if ici_peer_offsets is not None:
        logger.info(
            "TP8 hierarchical 2D butterfly all-reduce 1-hop ICI XOR offsets: %s",
            ici_peer_offsets,
        )
    sharded = jax.shard_map(
        functools.partial(
            twoshot_all_reduce,
            world_size=world_size,
            ici_peer_offsets=ici_peer_offsets,
        ),
        mesh=mesh,
        in_specs=(P("model"),),
        out_specs=P(),
        check_vma=False,
    )

    def _wrapped(x: jax.Array) -> jax.Array:
        return sharded(x)

    return cpu_export_jax_op(
        f"sglang_tpu_pallas::twoshot_all_reduce_tp{world_size}",
        _wrapped,
        mesh=mesh,
        input_partition_specs=(P("model"),),
        output_partition_specs=(P(),),
    )


def get_twoshot_all_reduce_op(world_size: int) -> Callable:
    """The registered op for one TP size; build it before tracing, never inside it."""
    op = _OPS.get(world_size)
    if op is not None:
        return op
    with _OPS_LOCK:
        op = _OPS.get(world_size)
        if op is None:
            op = _build_op(world_size)
            _OPS[world_size] = op
    return op


class TwoShotAllReduceLinear(torch.nn.Module):
    """A reducing, bias-free RowParallelLinear whose small all-reduces run two-shot."""

    def __init__(self, linear: RowParallelLinear) -> None:
        super().__init__()
        self.linear = linear
        _, self.world_size = get_group_rank_size(linear.tp_group)

    def _fits(self, x: torch.Tensor) -> bool:
        """A non-empty 2-D payload under the size cap, outside forwards that
        reduce-scatter or skip the reduction."""
        output_bytes = x.shape[0] * self.linear.output_size * x.element_size()
        return (
            x.dim() == 2
            and 0 < output_bytes <= TWOSHOT_ALL_REDUCE_MAX_BYTES
            and not get_forward().sp_active
            and not should_skip_mlp_all_reduce()
        )

    def forward(self, x: torch.Tensor, skip_all_reduce: bool = False, **kwargs):
        if skip_all_reduce or not self._fits(x):
            return self.linear(x, skip_all_reduce=skip_all_reduce, **kwargs)
        output, output_bias = self.linear(x, skip_all_reduce=True, **kwargs)
        return get_twoshot_all_reduce_op(self.world_size)(output), output_bias


def install_twoshot_all_reduce(
    module: torch.nn.Module, names: tuple[str, ...], *, world_size: int
) -> int:
    """Wrap every reducing, bias-free TP RowParallelLinear child named in ``names``.

    The kernel's mesh is the whole world, so layers that reduce over a smaller
    group (DP attention, a draft TP context) keep their own all-reduce, as do
    outputs whose columns don't split into 128-lane chunks per rank. Returns the count.
    """
    swaps = [
        (parent, name, child)
        for parent in module.modules()
        for name, child in parent.named_children()
        if name in names
        and isinstance(child, RowParallelLinear)
        and child.reduce_results
        and get_group_rank_size(child.tp_group)[1] == world_size > 1
        and child.output_size % (128 * world_size) == 0
        and child.bias is None
        and not child.use_dp_attention_reduce
        and not child.use_decode_attn_tp
    ]
    for parent, name, child in swaps:
        get_twoshot_all_reduce_op(world_size)
        setattr(parent, name, TwoShotAllReduceLinear(child))
    return len(swaps)
