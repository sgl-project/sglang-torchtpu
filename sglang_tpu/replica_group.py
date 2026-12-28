# SPDX-License-Identifier: Apache-2.0
"""Engine-local coordinators backed by a shared TorchTPU session."""

import functools

import torch
import torch.distributed as dist

from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang_tpu import shared_slice
from sglang_tpu.dp_replicas import (
    ReplicaSession,
    clear_replica_session,
    get_replica_session,
)


def _active_session():
    return get_replica_session() or shared_slice.get_slice_session()


@functools.cache
def _slice_subgroup_collective_op(
    kind: str, outer: int, sub: int, strided: bool, engine_world_pg: dist.ProcessGroup
):
    """Build a JAX collective over an engine's full device assignment (`outer * sub`)
    that reduces/gathers/scatters strictly within each `sub`-rank subgroup.

    Why: when an engine of size `E` (e.g. attn-DP2 x TP16 x EP32, E=32) shares a
    wider TorchTPU slice (`W=64`), `dist.all_reduce` on a `sub`-rank subgroup
    (`16`) carries either the subgroup (`16`) or slice-world (`64`) device
    assignment, neither of which matches the engine's `E`-device Pallas/EP
    assignment in `async_traverse_and_compile()`. Expressing the subgroup
    collective on the engine's `E`-device 2D mesh lowers to the identical XLA
    sub-group collective while sharing the engine's `E`-device assignment.
    """
    # Only TPU workers may load the JAX/Pallas adapter, which imports torch_tpu.
    import jax
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    if strided:
        axes, shape = ("sub", "outer"), (sub, outer)
    else:
        axes, shape = ("outer", "sub"), (outer, sub)
    mesh = torch.tpu.pallas.get_pallas_mesh(axes, shape, process_group=engine_world_pg)
    spec = P(*axes)

    if kind == "all_reduce":

        def _body(x: jax.Array) -> jax.Array:
            return jax.lax.psum(x, axis_name="sub")

    elif kind == "all_gather":

        def _body(x: jax.Array) -> jax.Array:
            return jax.lax.all_gather(x, axis_name="sub", axis=2, tiled=True)

    elif kind == "reduce_scatter":

        def _body(x: jax.Array) -> jax.Array:
            return jax.lax.psum_scatter(
                x, axis_name="sub", scatter_dimension=2, tiled=True
            )

    else:
        raise ValueError(f"Unsupported collective kind: {kind}")

    def _wrapped(x: jax.Array) -> jax.Array:
        return jax.shard_map(
            _body,
            mesh=mesh,
            in_specs=spec,
            out_specs=spec,
            check_vma=False,
        )(x)

    tag = "strided" if strided else "contig"
    op_name = f"sglang_tpu_pallas::slice_sub_{kind}_o{outer}_s{sub}_{tag}"
    return cpu_export_jax_op(
        op_name,
        _wrapped,
        mesh=mesh,
        input_partition_specs=(spec,),
        output_partition_specs=(spec,),
    )


class ReplicaGroupCoordinator(GroupCoordinator):
    @staticmethod
    def get_distributed_world_size() -> int:
        session = _active_session()
        if session is None:
            raise RuntimeError("No active TPU replica session")
        return session.engine_size

    def __init__(self, group_ranks, *args, **kwargs):
        session = _active_session()
        if session is None:
            raise RuntimeError("No active TPU replica session")
        if kwargs.get("rank_offset", 0) or kwargs.get("recovered_rank", False):
            raise ValueError("TPU engine replicas do not support elastic group joins")
        self._replica_session = session
        self._owns_session = kwargs.get("group_name") == "world"
        rank_base = getattr(session, "rank_base", None)
        if rank_base is None:
            rank_base = session.dp_rank * session.engine_size
        engine_rank = dist.get_rank() - rank_base
        group_ranks = [ranks for ranks in group_ranks if engine_rank in ranks]
        if not group_ranks:
            raise ValueError(f"No replica group contains engine rank {engine_rank}")
        kwargs["rank_offset"] = rank_base
        super().__init__(group_ranks, *args, **kwargs)
        self._sub_collective_spec = None
        # Pipeline replicas compile each stage on its own TP mesh. An engine-wide
        # collective would give the same graph a second device assignment.
        if isinstance(session, ReplicaSession) and session.pp_size > 1:
            return
        engine_size = session.engine_size
        if (
            dist.is_initialized()
            and engine_size < dist.get_world_size()
            and 1 < self.world_size < engine_size
            and engine_size % self.world_size == 0
        ):
            engine_world = tuple(range(rank_base, rank_base + engine_size))
            engine_world_pg = session.device_groups.get(engine_world)
            if engine_world_pg is not None and len(self.ranks) >= 2:
                step = self.ranks[1] - self.ranks[0]
                outer = engine_size // self.world_size
                if step == 1 and all(
                    self.ranks[i] - self.ranks[i - 1] == 1
                    for i in range(1, len(self.ranks))
                ):
                    self._sub_collective_spec = (
                        outer,
                        self.world_size,
                        False,
                        engine_world_pg,
                    )
                elif step == outer and all(
                    self.ranks[i] - self.ranks[i - 1] == outer
                    for i in range(1, len(self.ranks))
                ):
                    self._sub_collective_spec = (
                        outer,
                        self.world_size,
                        True,
                        engine_world_pg,
                    )

    def _use_engine_world_collective(self, tensor: torch.Tensor) -> bool:
        if (
            self._sub_collective_spec is None
            or tensor.is_cpu
            or tensor.device.type != "tpu"
        ):
            return False
        # The TPU-only forward shim loads the model runner and the distributed stack.
        from sglang_tpu.compilation.compiled_forward_shim import (
            in_model_forward_active,
        )

        # Model forward graphs compile on the engine's full world assignment
        # (e.g. 32 devices for attn-DP2 x EP32), whereas standalone per-group
        # ops outside the forward (e.g. a standalone sampler) compile on the
        # subgroup's own 16-device assignment.
        return in_model_forward_active()

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        if self._use_engine_world_collective(input_):
            outer, sub, strided, engine_world_pg = self._sub_collective_spec
            op = _slice_subgroup_collective_op(
                "all_reduce", outer, sub, strided, engine_world_pg
            )
            return op(input_.contiguous().reshape(1, 1, -1)).reshape(input_.shape)
        return super().all_reduce(input_)

    def all_gather(
        self,
        input_: torch.Tensor,
        dim: int = -1,
        output_tensor_list: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if output_tensor_list is None and self._use_engine_world_collective(input_):
            outer, sub, strided, engine_world_pg = self._sub_collective_spec
            if dim < 0:
                dim += input_.dim()
            x_m = input_.movedim(dim, 0).contiguous()
            op = _slice_subgroup_collective_op(
                "all_gather", outer, sub, strided, engine_world_pg
            )
            gathered = op(x_m.reshape(1, 1, -1))
            out_shape = (sub * x_m.shape[0], *x_m.shape[1:])
            return gathered.reshape(out_shape).movedim(0, dim).contiguous()
        return super().all_gather(
            input_, dim=dim, output_tensor_list=output_tensor_list
        )

    def all_gather_into_tensor(self, output: torch.Tensor, input: torch.Tensor):
        if self._use_engine_world_collective(input):
            # Attention logits use a leading rank dimension; other callers
            # concatenate on dimension zero. Both layouts have the same order.
            output.copy_(self.all_gather(input, dim=0).reshape(output.shape))
            return
        return super().all_gather_into_tensor(output, input)

    def reduce_scatter_tensor(self, output: torch.Tensor, input: torch.Tensor):
        if self._use_engine_world_collective(input):
            outer, sub, strided, engine_world_pg = self._sub_collective_spec
            op = _slice_subgroup_collective_op(
                "reduce_scatter", outer, sub, strided, engine_world_pg
            )
            rs = op(input.contiguous().reshape(1, 1, -1)).reshape(output.shape)
            output.copy_(rs)
            return output
        return super().reduce_scatter_tensor(output, input)

    def _new_group(self, ranks, **kwargs):
        if kwargs["backend"] == "tpu_dist":
            return self._replica_session.device_groups[tuple(ranks)]
        if kwargs["backend"] != "gloo":
            raise ValueError(f"Unsupported TPU replica backend: {kwargs['backend']}")
        # Only members of this engine create its CPU groups, including DP0.
        kwargs["use_local_synchronization"] = True
        return dist.new_group(ranks, **kwargs)

    def destroy(self):
        # Device groups belong to the default distributed world. The base
        # coordinator still releases its independently created CPU group.
        self.device_group = None
        super().destroy()
        if self._owns_session:
            clear_replica_session(self._replica_session)
            shared_slice.clear_slice_session(self._replica_session)
        self._replica_session = None
