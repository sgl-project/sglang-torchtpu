# SPDX-License-Identifier: Apache-2.0
"""Two-shot Pallas all-reduce for decode-sized TP reductions of row-parallel linears.

``install_twoshot_all_reduce(module, names)`` wraps reducing, bias-free
RowParallelLinear children so that small all-reduces run through
``kernels/twoshot_all_reduce.py``; every other call keeps the linear's own reduction.
"""

import functools
from collections.abc import Callable
from threading import Lock

import torch

from sglang.srt.distributed.utils import get_group_rank_size
from sglang.srt.layers.linear import RowParallelLinear
from sglang.srt.layers.moe.utils import should_skip_mlp_all_reduce
from sglang.srt.runtime_context import get_forward
from sglang_tpu.kernels.twoshot_all_reduce import TWOSHOT_ALL_REDUCE_MAX_BYTES

_OPS: dict[int, Callable] = {}
_OPS_LOCK = Lock()


@functools.cache
def _get_mesh(world_size: int):
    from torch_tpu._internal.pallas import get_pallas_mesh

    from sglang_tpu.models.deepseek_v41.fused_ep_mesh_check import check_pallas_mesh

    mesh = get_pallas_mesh(("model",), (world_size,))
    # MESH-addressed remote DMAs: positions must be the ranks (SGLANG_TPU_DSV41_FUSED_EP_MESH_CHECK).
    check_pallas_mesh(mesh, site="twoshot_all_reduce", whole_chips=False)
    return mesh


def rank_input_enabled() -> bool:
    """SGLANG_TPU_DSV41_TWOSHOT_RANK_INPUT: the kernel takes each rank's mesh
    position as an input instead of ``lax.axis_index``."""
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_TWOSHOT_RANK_INPUT.get())


def _build_rank_input_op(world_size: int) -> Callable:
    """The two-shot op with the rank as a second input: ``op(x, rank)``, rank a
    per-rank [1] int32 (the local shard of ``arange(world)``)."""
    import jax
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.kernels.twoshot_all_reduce import twoshot_all_reduce
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    mesh = _get_mesh(world_size)
    sharded = jax.shard_map(
        lambda x, rank: twoshot_all_reduce(x, world_size=world_size, rank=rank),
        mesh=mesh,
        in_specs=(P("model"), P("model")),
        out_specs=P(),
        check_vma=False,
    )

    def _wrapped(x: jax.Array, rank: jax.Array) -> jax.Array:
        return sharded(x, rank)

    return cpu_export_jax_op(
        f"sglang_tpu_pallas::twoshot_all_reduce_ri_tp{world_size}",
        _wrapped,
        mesh=mesh,
        input_partition_specs=(P("model"), P("model")),
        output_partition_specs=(P(),),
    )


def _mesh_rank(world_size: int) -> int:
    """This rank's position on the two-shot mesh: its TP-group rank, which is the
    mesh position because the op's mesh is the whole world and TP spans it (the
    op is only built then; checked here: a wrong rank misroutes the MESH-addressed
    DMAs or deadlocks)."""
    import torch.distributed as dist

    from sglang.srt.distributed.parallel_state import get_tp_group

    tp = get_tp_group()
    if tp.world_size != world_size or dist.get_world_size() != world_size:
        raise ValueError(
            f"two-shot rank input needs TP ({tp.world_size}) to span the world "
            f"({dist.get_world_size()}) of the op's {world_size}-rank mesh"
        )
    if tp.rank_in_group != dist.get_rank():
        raise ValueError(
            f"TP rank {tp.rank_in_group} != global rank {dist.get_rank()}: the "
            "two-shot mesh positions are global ranks"
        )
    return tp.rank_in_group


def _rank_input_unusable(world_size: int) -> str | None:
    """Why the rank-input form cannot take its rank from the attention-TP rank
    tensor here, or None. That tensor is the TP rank only when attention TP spans
    the TP group (e.g. TP8 without DP attention); under DP attention (DP8, DP4 x
    TP2) the op keeps the lax.axis_index kernel instead of failing the boot."""
    from sglang.srt.distributed.parallel_state import get_tp_group
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    tp_rank = get_tp_group().rank_in_group
    if parallel.attn_tp_size != world_size or parallel.attn_tp_rank != tp_rank:
        return (
            f"attention TP {parallel.attn_tp_size} (rank {parallel.attn_tp_rank}) does "
            f"not span TP {world_size} (rank {tp_rank})"
        )
    return None


_LOGGED_FALLBACK: set = set()


def _rank_tensor(device: torch.device) -> torch.Tensor:
    """This rank's mesh position as [1] int32 data, derived from the lifted
    attention-TP rank tensor (dp_attention._rank_tensor). A tensor captured at op
    build would be a constant the direct tracer cannot provide ('argument that
    was not provided: 1xint32'); the lifted tensor is a program
    input on every rank, so per-rank and shared compile both see real data."""
    from sglang.srt.layers import dp_attention

    return dp_attention._rank_tensor("attn_tp", device).to(torch.int32).reshape(1)


def _ensure_rank_tensors(device: torch.device | None = None) -> None:
    """Create the rank tensors eagerly at op build (on the TPU by default): a
    first request inside a trace raises (dp_attention._rank_tensor), and the
    decode policy lifts them only when they exist (get_attention_rank_tensors)."""
    from sglang.srt.layers import dp_attention

    device = torch.device("tpu") if device is None else device
    if ("attn_tp", device) not in dp_attention._RANK_TENSORS:
        dp_attention._init_rank_tensors(device)


def _build_op(world_size: int) -> Callable:
    if rank_input_enabled():
        _mesh_rank(world_size)  # every rank checks its position before building
        reason = _rank_input_unusable(world_size)
        if reason is None:
            op = _build_rank_input_op(world_size)
            _ensure_rank_tensors()
            return lambda x: op(x, _rank_tensor(x.device))
        if reason not in _LOGGED_FALLBACK:
            _LOGGED_FALLBACK.add(reason)
            import logging

            logging.getLogger(__name__).info(
                "[tpu] site=twoshot_rank_input used=False why=%s (lax.axis_index kernel)",
                reason,
            )
    import jax
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.kernels.twoshot_all_reduce import twoshot_all_reduce
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    mesh = _get_mesh(world_size)
    sharded = jax.shard_map(
        functools.partial(twoshot_all_reduce, world_size=world_size),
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
