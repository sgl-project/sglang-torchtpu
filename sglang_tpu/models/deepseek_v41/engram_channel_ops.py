# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TorchTPU lowerings for posting row IDs and receiving packed FP8 rows."""

from __future__ import annotations

from functools import cache
from typing import Any, cast

import jax
import jax.numpy as jnp
import torch
from jax import lax
from jax.sharding import NamedSharding, PartitionSpec as P
from sglang_tpu.models.deepseek_v41.kernels import engram_channel as channel

_AXIS = "engram_rank"


def _make_host_callable(
    mesh: jax.sharding.Mesh,
    name: str,
    fn: Any,
    num_inputs: int,
    num_outputs: int,
    host_indices: tuple[int, ...],
    donated: tuple[int, ...] = (),
) -> Any:
    from torch_tpu._internal.pallas.pallas import JaxCallable

    shard = P(_AXIS)
    in_specs = (shard,) * num_inputs
    out_specs = (shard,) * num_outputs
    placements = tuple(
        NamedSharding(
            mesh.abstract_mesh,
            spec,
            memory_kind="pinned_host" if i in host_indices else "device",
        )
        for i, spec in enumerate(in_specs)
    )

    class _HostCallable(JaxCallable):
        def _get_jax_placeholders(self, norm_args, norm_kwargs=None):
            values, keywords = super()._get_jax_placeholders(norm_args, norm_kwargs)
            return [
                jax.ShapeDtypeStruct(v.shape, v.dtype, sharding=s)
                for v, s in zip(values, placements, strict=True)
            ], keywords

    mapped = jax.shard_map(
        fn,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=shard if num_outputs == 1 else out_specs,
        check_vma=False,
    )
    return _HostCallable(
        name=name,
        trace_key=name,
        jit_fn=jax.jit(mapped, in_shardings=placements, donate_argnums=donated),
        mesh=mesh,
        input_partition_specs=cast(tuple[tuple[str, ...], ...], in_specs),
        output_partition_specs=cast(tuple[tuple[str, ...], ...], out_specs),
        donate_argnums=list(donated),
    )


@cache
def initialize():
    import numpy as np
    import torch.distributed as dist
    from torch_tpu._internal.pallas.mesh import get_pallas_mesh

    mesh = (
        get_pallas_mesh(axis_names=(_AXIS,))
        if dist.is_initialized()
        else jax.sharding.Mesh(np.asarray(jax.local_devices()[:1]), (_AXIS,))
    )

    def post(rows, ids, request, hidden):
        rows = rows.reshape(-1)
        words = jnp.concatenate((jnp.array([rows.size], dtype=jnp.int32), rows))
        words = jnp.pad(words, (0, channel.align_page_words(words.size) - words.size))
        receipt = channel.issue_request(words, ids, request)
        return lax.optimization_barrier((receipt, hidden))

    issue = _make_host_callable(mesh, "sgl_engram_request", post, 4, 2, (1, 2))

    @torch.library.custom_op("sglang_tpu_engram::post", mutates_args=())
    def post_op(
        rows: torch.Tensor, ids: torch.Tensor, req: torch.Tensor, hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return tuple(issue(rows, ids, req, hidden))

    @post_op.register_fake
    def _(rows, ids, req, hidden):
        return torch.empty_like(req), torch.empty_like(hidden)

    ready = _make_host_callable(mesh, "sgl_engram_poll", channel.poll_ready, 3, 2, (1,))

    @torch.library.custom_op("sglang_tpu_engram::poll", mutates_args=())
    def poll(
        receipt: torch.Tensor, response: torch.Tensor, hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return tuple(ready(receipt, response, hidden))

    @poll.register_fake
    def _(receipt, response, hidden):
        return torch.empty_like(receipt), torch.empty_like(hidden)

    @cache
    def start_call(words):
        def start(status, rows, hidden):
            return channel.start_h2d(
                status, rows, hidden, words=channel.align_page_words(words)
            )

        return _make_host_callable(mesh, f"sgl_engram_start_{words}", start, 3, 4, (1,))

    @torch.library.custom_op("sglang_tpu_engram::start_rows", mutates_args=())
    def start_rows(
        status: torch.Tensor, rows: torch.Tensor, hidden: torch.Tensor, words: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return tuple(start_call(words)(status, rows, hidden))

    @start_rows.register_fake
    def _(status, rows, hidden, words):
        return (
            torch.empty_like(status),
            status.new_empty((1,)),
            torch.empty_like(rows),
            torch.empty_like(hidden),
        )

    @cache
    def finish_call(words):
        def finish(status, rows, sem, dst, hidden):
            packed, hidden = channel.await_h2d(
                status, rows, sem, dst, hidden, words=channel.align_page_words(words)
            )
            return lax.optimization_barrier((packed[:words], hidden))

        return _make_host_callable(
            mesh, f"sgl_engram_finish_{words}", finish, 5, 2, (1,)
        )

    @torch.library.custom_op("sglang_tpu_engram::finish_rows", mutates_args=())
    def finish_rows(
        status: torch.Tensor,
        rows: torch.Tensor,
        sem: torch.Tensor,
        dst: torch.Tensor,
        hidden: torch.Tensor,
        words: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return tuple(finish_call(words)(status, rows, sem, dst, hidden))

    @finish_rows.register_fake
    def _(status, rows, sem, dst, hidden, words):
        return dst.new_empty((words,)), torch.empty_like(hidden)
