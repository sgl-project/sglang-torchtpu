# SPDX-License-Identifier: Apache-2.0
"""Engine-local coordinators backed by a shared TorchTPU session."""

import functools

import torch
import torch.distributed as dist

from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang_tpu import shared_slice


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
        session = shared_slice.get_engine_session()
        if session is None:
            raise RuntimeError("No active TPU engine session")
        return session.engine_size

    def __init__(self, group_ranks, *args, **kwargs):
        session = shared_slice.get_engine_session()
        if session is None:
            raise RuntimeError("No active TPU engine session")
        if kwargs.get("rank_offset", 0) or kwargs.get("recovered_rank", False):
            raise ValueError("TPU engine replicas do not support elastic group joins")
        self._engine_session = session
        self._owns_session = kwargs.get("group_name") == "world"
        rank_base = session.rank_base
        engine_rank = dist.get_rank() - rank_base
        group_ranks = [ranks for ranks in group_ranks if engine_rank in ranks]
        if not group_ranks:
            raise ValueError(f"No replica group contains engine rank {engine_rank}")
        kwargs["rank_offset"] = rank_base
        super().__init__(group_ranks, *args, **kwargs)
        self._forward_ops = {}
        # Pipeline replicas compile each stage on its own TP mesh. An engine-wide
        # collective would give the same graph a second device assignment.
        if session.stage_local_mesh:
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
                if step in (1, outer) and all(
                    b - a == step for a, b in zip(self.ranks, self.ranks[1:])
                ):
                    # Mesh discovery and custom-op registration cannot run in a
                    # fullgraph trace. Only export the JAX program on first use.
                    self._forward_ops = {
                        kind: _slice_subgroup_collective_op(
                            kind, outer, self.world_size, step == outer, engine_world_pg
                        )
                        for kind in ("all_reduce", "all_gather", "reduce_scatter")
                    }

    def _forward_collective(self, kind: str, device_type: str):
        if not self._forward_ops or device_type != "tpu":
            return None
        # The TPU-only forward shim loads the model runner and the distributed stack.
        from sglang_tpu.compilation.compiled_forward_shim import (
            in_model_forward_active,
        )

        # Model forward graphs compile on the engine's full world assignment
        # (e.g. 32 devices for attn-DP2 x EP32), whereas standalone per-group
        # ops outside the forward (e.g. a standalone sampler) compile on the
        # subgroup's own 16-device assignment.
        return self._forward_ops[kind] if in_model_forward_active() else None

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        op = self._forward_collective("all_reduce", input_.device.type)
        if op is not None:
            return op(input_.contiguous().reshape(1, 1, -1)).reshape(input_.shape)
        return super().all_reduce(input_)

    def all_gather(
        self,
        input_: torch.Tensor,
        dim: int = -1,
        output_tensor_list: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        op = self._forward_collective("all_gather", input_.device.type)
        if output_tensor_list is None and op is not None:
            if dim < 0:
                dim += input_.dim()
            x_m = input_.movedim(dim, 0).contiguous()
            gathered = op(x_m.reshape(1, 1, -1))
            out_shape = (self.world_size * x_m.shape[0], *x_m.shape[1:])
            return gathered.reshape(out_shape).movedim(0, dim).contiguous()
        return super().all_gather(
            input_, dim=dim, output_tensor_list=output_tensor_list
        )

    def all_gather_into_tensor(self, output: torch.Tensor, input: torch.Tensor):
        if self._forward_collective("all_gather", input.device.type) is not None:
            # Attention logits use a leading rank dimension; other callers
            # concatenate on dimension zero. Both layouts have the same order.
            output.copy_(self.all_gather(input, dim=0).reshape(output.shape))
            return
        return super().all_gather_into_tensor(output, input)

    def reduce_scatter_tensor(self, output: torch.Tensor, input: torch.Tensor):
        op = self._forward_collective("reduce_scatter", input.device.type)
        if op is not None:
            rs = op(input.contiguous().reshape(1, 1, -1)).reshape(output.shape)
            output.copy_(rs)
            return output
        return super().reduce_scatter_tensor(output, input)

    def _new_group(self, ranks, **kwargs):
        if kwargs["backend"] == "tpu_dist":
            return self._engine_session.device_groups[tuple(ranks)]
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
            shared_slice.clear_engine_session(self._engine_session)
        self._engine_session = None
