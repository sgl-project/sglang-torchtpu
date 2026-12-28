# SPDX-License-Identifier: Apache-2.0
"""Pipeline-stage hand-off over ICI as a lockstep wave.

torch_tpu has no device send/recv, so each hand-off is one collective-permute
that every device of the slice launches in the same order: each device sends
its hidden states plus any residual to its column's device in the next
stage, one closed cycle per column. Stage 0 launches once per iteration while
the wave is active and owes 2 * (stages - 2) zero launches after its last send;
stage r > 0 launches up to stage 0's count plus min(r - 1, launches owed).

Eagle3 and DFlash/DSpark also relay their capture slots, whose layers sit on
different stages, to the draft on the last stage; PPAuxWave moves them as a second buffer of the same
permute, so the wave without them is unchanged.
"""

import functools
import logging
import os
from collections.abc import Iterable
from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.layers.aux_hidden_states import AUX_HIDDEN_STATES_PROXY_KEY
from sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state import (
    SpecAuxHiddenStateConfig,
)

logger = logging.getLogger(__name__)

_OP_NAME = "sglang_tpu::pp_permute"
_OPS: dict[tuple[int, ...], Any] = {}
_PAIR_OP_NAME = "sglang_tpu::pp_permute_pair"
_PAIR_OPS: dict[tuple[int, ...], Any] = {}

# Dedicated Pallas barrier collective_id for PPWave lockstep ICI hand-offs,
# distinct from TP/EP collective kernels (0..9).
_PP_PERMUTE_COLLECTIVE_ID = 11
# The kernel transfers directly HBM -> HBM with zero VMEM staging; 4 MiB scoped
# VMEM leaves the remaining 60 MiB of TPU v7x VMEM untouched.
_PP_PERMUTE_VMEM_LIMIT_BYTES = 4 << 20
_PP_PERMUTE_PREFERRED_CHUNK_ROWS = 256
_PP_PERMUTE_MAX_CHUNKS = 16
_PP_PAIR_PERMUTE_MAX_CHUNKS = 8

# One launch's buffer: the activation sum, plus the capture slots on PPAuxWave.
Payload = torch.Tensor | tuple[torch.Tensor, torch.Tensor]


def _dtype_itemsize(dtype: Any) -> int:
    return int(dtype.itemsize)


def _sublane_tile_rows(itemsize: int) -> int:
    """TPU sublane packing height for a given element byte width."""
    return 8 * max(1, 4 // max(itemsize, 1))


def _pp_chunk_rows(
    max_rows: int,
    dtype: Any,
    *,
    aux_dtype: Any = None,
    max_chunks: int = _PP_PERMUTE_MAX_CHUNKS,
) -> int:
    """Static DMA chunk row height dividing ``max_rows``.

    Prefers 256 rows (8 MiB at H=16384 bf16, exact divisor of 1024/2048/3072/4096)
    when ``max_rows // 256 <= max_chunks``, otherwise picks the finest tile-aligned
    divisor of ``max_rows`` keeping ``max_rows // chunk_rows <= max_chunks`` so
    every chunk has a static Mosaic DMA extent and bounded semaphore count.
    """
    if max_rows <= 0:
        raise ValueError(f"max_rows must be positive, got {max_rows}")
    tile_rows = _sublane_tile_rows(_dtype_itemsize(dtype))
    if aux_dtype is not None:
        tile_rows = max(tile_rows, _sublane_tile_rows(_dtype_itemsize(aux_dtype)))
    pref = _PP_PERMUTE_PREFERRED_CHUNK_ROWS
    if (
        max_rows % pref == 0
        and pref % tile_rows == 0
        and max_rows // pref <= max_chunks
    ):
        return pref
    for chunks in range(min(max_chunks, max_rows), 0, -1):
        if max_rows % chunks == 0:
            cand = max_rows // chunks
            if cand % tile_rows == 0:
                return cand
    return max_rows


def _pp_permute_kernel(
    meta_ref,
    x_ref,
    out_ref,
    send_sems,
    recv_sems,
    exit_sem,
    *,
    chunk_rows: int,
    tile_rows: int,
) -> None:
    """Asymmetric-row HBM->HBM lockstep ICI permute over a 1D ``pp`` mesh.

    ``meta_ref`` (SMEM ``i32[4]``) holds ``[send_chunks, recv_chunks, dst_rank,
    src_rank]``. Each rank sends ``send_chunks * chunk_rows`` rows to
    ``dst_rank`` and awaits ``recv_chunks * chunk_rows`` rows from ``src_rank``.
    Idle/drain launches pass ``send_chunks = recv_chunks = 0`` and execute only
    the 1-hop entry and exit barriers with zero ICI payload traffic.
    """
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    send_chunks = meta_ref[0].astype(jnp.int32)
    recv_chunks = meta_ref[1].astype(jnp.int32)
    dst_rank = meta_ref[2].astype(jnp.int32)
    src_rank = meta_ref[3].astype(jnp.int32)
    mesh_id = pl.DeviceIdType.MESH
    zero = jnp.int32(0)
    align_multiple = chunk_rows if chunk_rows % tile_rows == 0 else 0

    # Entry barrier: notify src_rank that our out_ref HBM buffer is live and
    # wait until dst_rank has entered this invocation before starting DMAs.
    barrier = pltpu.get_barrier_semaphore()
    pl.semaphore_signal(barrier, 1, device_id=(src_rank,), device_id_type=mesh_id)
    pl.semaphore_wait(barrier, 1)

    def _row_slice(c):
        row0 = c * chunk_rows
        if align_multiple > 0:
            row0 = pl.multiple_of(row0, align_multiple)
        return pl.ds(row0, chunk_rows)

    def _start_send(c, _):
        rs = _row_slice(c)
        pltpu.make_async_remote_copy(
            src_ref=x_ref.at[rs, :],
            dst_ref=out_ref.at[rs, :],
            send_sem=send_sems.at[c],
            recv_sem=recv_sems.at[c],
            device_id=(dst_rank,),
            device_id_type=mesh_id,
        ).start()
        return None

    def _wait_recv(c, _):
        rs = _row_slice(c)
        pltpu.make_async_remote_copy(
            src_ref=x_ref.at[rs, :],
            dst_ref=out_ref.at[rs, :],
            send_sem=send_sems.at[c],
            recv_sem=recv_sems.at[c],
            device_id=(src_rank,),
            device_id_type=mesh_id,
        ).wait_recv()
        return None

    def _wait_send(c, _):
        rs = _row_slice(c)
        pltpu.make_async_remote_copy(
            src_ref=x_ref.at[rs, :],
            dst_ref=out_ref.at[rs, :],
            send_sem=send_sems.at[c],
            recv_sem=recv_sems.at[c],
            device_id=(dst_rank,),
            device_id_type=mesh_id,
        ).wait_send()
        return None

    lax.fori_loop(zero, send_chunks, _start_send, None)
    lax.fori_loop(zero, send_chunks, _wait_send, None)
    # 1-hop exit barrier on a scoped regular semaphore: prevents dst_rank from
    # skewing ahead into the next launch's entry barrier across consecutive
    # zero-chunk drain launches and guarantees all sends completed before exit.
    # Signal dst_rank as soon as our own sends complete (before waiting on our
    # receives) so a dst behind a fast on-die D2D hop does not stall behind
    # this rank's slower off-chip ICI receive from src_rank.
    pl.semaphore_signal(exit_sem, 1, device_id=(dst_rank,), device_id_type=mesh_id)
    lax.fori_loop(zero, recv_chunks, _wait_recv, None)
    pl.semaphore_wait(exit_sem, 1)


def _pp_pair_permute_kernel(
    meta_ref,
    x_ref,
    a_ref,
    x_out_ref,
    a_out_ref,
    x_send_sems,
    x_recv_sems,
    a_send_sems,
    a_recv_sems,
    exit_sem,
    *,
    chunk_rows: int,
    tile_rows: int,
) -> None:
    """Two-buffer variant of ``_pp_permute_kernel`` for ``PPAuxWave``."""
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    send_chunks = meta_ref[0].astype(jnp.int32)
    recv_chunks = meta_ref[1].astype(jnp.int32)
    dst_rank = meta_ref[2].astype(jnp.int32)
    src_rank = meta_ref[3].astype(jnp.int32)
    mesh_id = pl.DeviceIdType.MESH
    zero = jnp.int32(0)
    align_multiple = chunk_rows if chunk_rows % tile_rows == 0 else 0

    barrier = pltpu.get_barrier_semaphore()
    pl.semaphore_signal(barrier, 1, device_id=(src_rank,), device_id_type=mesh_id)
    pl.semaphore_wait(barrier, 1)

    def _row_slice(c):
        row0 = c * chunk_rows
        if align_multiple > 0:
            row0 = pl.multiple_of(row0, align_multiple)
        return pl.ds(row0, chunk_rows)

    def _start_send(c, _):
        rs = _row_slice(c)
        pltpu.make_async_remote_copy(
            src_ref=x_ref.at[rs, :],
            dst_ref=x_out_ref.at[rs, :],
            send_sem=x_send_sems.at[c],
            recv_sem=x_recv_sems.at[c],
            device_id=(dst_rank,),
            device_id_type=mesh_id,
        ).start()
        pltpu.make_async_remote_copy(
            src_ref=a_ref.at[rs, :],
            dst_ref=a_out_ref.at[rs, :],
            send_sem=a_send_sems.at[c],
            recv_sem=a_recv_sems.at[c],
            device_id=(dst_rank,),
            device_id_type=mesh_id,
        ).start()
        return None

    def _wait_recv(c, _):
        rs = _row_slice(c)
        pltpu.make_async_remote_copy(
            src_ref=x_ref.at[rs, :],
            dst_ref=x_out_ref.at[rs, :],
            send_sem=x_send_sems.at[c],
            recv_sem=x_recv_sems.at[c],
            device_id=(src_rank,),
            device_id_type=mesh_id,
        ).wait_recv()
        pltpu.make_async_remote_copy(
            src_ref=a_ref.at[rs, :],
            dst_ref=a_out_ref.at[rs, :],
            send_sem=a_send_sems.at[c],
            recv_sem=a_recv_sems.at[c],
            device_id=(src_rank,),
            device_id_type=mesh_id,
        ).wait_recv()
        return None

    def _wait_send(c, _):
        rs = _row_slice(c)
        pltpu.make_async_remote_copy(
            src_ref=x_ref.at[rs, :],
            dst_ref=x_out_ref.at[rs, :],
            send_sem=x_send_sems.at[c],
            recv_sem=x_recv_sems.at[c],
            device_id=(dst_rank,),
            device_id_type=mesh_id,
        ).wait_send()
        pltpu.make_async_remote_copy(
            src_ref=a_ref.at[rs, :],
            dst_ref=a_out_ref.at[rs, :],
            send_sem=a_send_sems.at[c],
            recv_sem=a_recv_sems.at[c],
            device_id=(dst_rank,),
            device_id_type=mesh_id,
        ).wait_send()
        return None

    lax.fori_loop(zero, send_chunks, _start_send, None)
    lax.fori_loop(zero, send_chunks, _wait_send, None)
    # Same early exit signal as _pp_permute_kernel: unblock dst_rank once our
    # sends are done, then wait on our own receives.
    pl.semaphore_signal(exit_sem, 1, device_id=(dst_rank,), device_id_type=mesh_id)
    lax.fori_loop(zero, recv_chunks, _wait_recv, None)
    pl.semaphore_wait(exit_sem, 1)


class _PPPermuteMetaCache:
    """Cached device ``int32[4]`` SMEM metadata per ``(send_chunks, recv_chunks)``."""

    def __init__(
        self,
        *,
        rows: int,
        chunk_rows: int,
        dst_rank: int,
        src_rank: int,
        device: torch.device,
    ) -> None:
        self.rows = int(rows)
        self.chunk_rows = int(chunk_rows)
        self.max_chunks = self.rows // self.chunk_rows
        self.dst_rank = int(dst_rank)
        self.src_rank = int(src_rank)
        self.device = device
        self._cache: dict[tuple[int, int], torch.Tensor] = {}

    def rows_to_chunks(self, rows: int) -> int:
        if rows <= 0:
            return 0
        if rows > self.rows:
            raise ValueError(
                f"pipeline hand-off row count {rows} exceeds buffer {self.rows}"
            )
        return (rows + self.chunk_rows - 1) // self.chunk_rows

    def get(self, send_rows: int, recv_rows: int) -> torch.Tensor:
        key = (self.rows_to_chunks(send_rows), self.rows_to_chunks(recv_rows))
        meta = self._cache.get(key)
        if meta is None:
            meta = torch.tensor(
                [key[0], key[1], self.dst_rank, self.src_rank],
                dtype=torch.int32,
                device=self.device,
            )
            self._cache[key] = meta
        return meta

    def preallocate(self, row_buckets: Iterable[int]) -> None:
        """Materialize metadata tensors for all reachable bucket pairs before warmup ends."""
        chunk_counts = {0, self.max_chunks}
        for rows in row_buckets:
            if 0 < rows <= self.rows:
                chunk_counts.add(self.rows_to_chunks(int(rows)))
        for sc in sorted(chunk_counts):
            for rc in sorted(chunk_counts):
                key = (sc, rc)
                if key not in self._cache:
                    self._cache[key] = torch.tensor(
                        [sc, rc, self.dst_rank, self.src_rank],
                        dtype=torch.int32,
                        device=self.device,
                    )


def pipeline_permutation(
    *, pp_ranks: tuple[int, ...], stage_ranks: tuple[int, ...], column: int
) -> tuple[tuple[int, int], ...]:
    """Source/target rank pairs of the hand-off: each device sends to its
    column's device in the next stage, the last stage back to stage 0, one
    closed cycle per column. ``pp_ranks`` are the ranks of this device's column
    by stage and ``stage_ranks`` those of its stage by column; every stage
    orders its columns alike, so each device derives the same pairs."""
    size = len(pp_ranks)
    return tuple(
        (pp_ranks[s] + shift, pp_ranks[(s + 1) % size] + shift)
        for shift in (r - stage_ranks[column] for r in stage_ranks)
        for s in range(size)
    )


def build_pp_permute_op(perm: tuple[tuple[int, int], ...]) -> Any:
    """Torch op ``x_out = pp_permute(x, meta)``: asymmetric-row Pallas HBM->HBM
    remote-DMA permute over the slice's 1D ``pp`` mesh, compiled once per
    buffer shape. ``meta`` is ``int32[4] = [send_chunks, recv_chunks, dst_rank,
    src_rank]`` in SMEM so each stage transfers only its active rows."""
    key = tuple(x for pair in perm for x in pair)
    op = _OPS.get(key)
    if op is not None:
        return op
    import jax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import PartitionSpec

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    mesh = torch.tpu.pallas.get_pallas_mesh(("pp",), (world_size,))
    spec = PartitionSpec("pp")

    def _per_rank(xb: jax.Array, metab: jax.Array) -> jax.Array:
        max_rows = int(xb.shape[0])
        tile_rows = _sublane_tile_rows(_dtype_itemsize(xb.dtype))
        chunk_rows = _pp_chunk_rows(max_rows, xb.dtype)
        max_chunks = max_rows // chunk_rows
        hbm = pl.BlockSpec(memory_space=pltpu.HBM)
        xb_hbm = pltpu.with_memory_space_constraint(xb, pltpu.HBM)
        return pl.pallas_call(
            functools.partial(
                _pp_permute_kernel,
                chunk_rows=chunk_rows,
                tile_rows=tile_rows,
            ),
            out_shape=jax.ShapeDtypeStruct(xb.shape, xb.dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(1,),
                in_specs=(hbm,),
                out_specs=hbm,
                scratch_shapes=(
                    pltpu.SemaphoreType.DMA((max_chunks,)),
                    pltpu.SemaphoreType.DMA((max_chunks,)),
                    pltpu.SemaphoreType.REGULAR,
                ),
            ),
            compiler_params=pltpu.CompilerParams(
                collective_id=_PP_PERMUTE_COLLECTIVE_ID,
                vmem_limit_bytes=_PP_PERMUTE_VMEM_LIMIT_BYTES,
                disable_bounds_checks=True,
            ),
            name=f"pp_wave_pallas_ppermute_r{max_rows}_c{chunk_rows}",
        )(metab, xb_hbm)

    sharded = jax.shard_map(
        _per_rank,
        mesh=mesh,
        in_specs=(spec, spec),
        out_specs=spec,
        check_vma=False,
    )

    def shift(x: jax.Array, meta: jax.Array) -> jax.Array:
        return sharded(x, meta)

    op = cpu_export_jax_op(
        f"{_OP_NAME}_{len(_OPS)}",
        shift,
        mesh=mesh,
        input_partition_specs=(spec, spec),
        output_partition_specs=(spec,),
    )
    _OPS[key] = op
    return op


def launch_now(
    op: Any, x: torch.Tensor, meta: torch.Tensor | None = None
) -> torch.Tensor:
    """Run one hand-off as its own device program, submitted immediately.

    Pending lazy work is flushed first so the launch order across stages is
    the order the scheduler issues it; neither flush waits.
    """
    from torch_tpu._internal.sync.sync import synchronize

    synchronize(None, wait=False)
    out = op(x) if meta is None else op(x, meta)
    synchronize([out], wait=False)
    return out


def build_pp_pair_permute_op(perm: tuple[tuple[int, int], ...]) -> Any:
    """Torch op ``(x_out, a_out) = pp_permute_pair(x, a, meta)``:
    asymmetric-row Pallas HBM->HBM permute over two blocks in one launch, each
    received as its own HBM buffer."""
    key = tuple(x for pair in perm for x in pair)
    op = _PAIR_OPS.get(key)
    if op is not None:
        return op
    import jax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import PartitionSpec

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    mesh = torch.tpu.pallas.get_pallas_mesh(("pp",), (world_size,))
    spec = PartitionSpec("pp")

    def _per_rank(
        xb: jax.Array, ab: jax.Array, metab: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        max_rows = int(xb.shape[0])
        tile_rows = max(
            _sublane_tile_rows(_dtype_itemsize(xb.dtype)),
            _sublane_tile_rows(_dtype_itemsize(ab.dtype)),
        )
        chunk_rows = _pp_chunk_rows(
            max_rows,
            xb.dtype,
            aux_dtype=ab.dtype,
            max_chunks=_PP_PAIR_PERMUTE_MAX_CHUNKS,
        )
        max_chunks = max_rows // chunk_rows
        hbm = pl.BlockSpec(memory_space=pltpu.HBM)
        xb_hbm = pltpu.with_memory_space_constraint(xb, pltpu.HBM)
        ab_hbm = pltpu.with_memory_space_constraint(ab, pltpu.HBM)
        return pl.pallas_call(
            functools.partial(
                _pp_pair_permute_kernel,
                chunk_rows=chunk_rows,
                tile_rows=tile_rows,
            ),
            out_shape=(
                jax.ShapeDtypeStruct(xb.shape, xb.dtype),
                jax.ShapeDtypeStruct(ab.shape, ab.dtype),
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(1,),
                in_specs=(hbm, hbm),
                out_specs=(hbm, hbm),
                scratch_shapes=(
                    pltpu.SemaphoreType.DMA((max_chunks,)),
                    pltpu.SemaphoreType.DMA((max_chunks,)),
                    pltpu.SemaphoreType.DMA((max_chunks,)),
                    pltpu.SemaphoreType.DMA((max_chunks,)),
                    pltpu.SemaphoreType.REGULAR,
                ),
            ),
            compiler_params=pltpu.CompilerParams(
                collective_id=_PP_PERMUTE_COLLECTIVE_ID,
                vmem_limit_bytes=_PP_PERMUTE_VMEM_LIMIT_BYTES,
                disable_bounds_checks=True,
            ),
            name=f"pp_wave_pallas_pair_ppermute_r{max_rows}_c{chunk_rows}",
        )(metab, xb_hbm, ab_hbm)

    sharded = jax.shard_map(
        _per_rank,
        mesh=mesh,
        in_specs=(spec, spec, spec),
        out_specs=(spec, spec),
        check_vma=False,
    )

    def shift(
        x: jax.Array, a: jax.Array, meta: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return sharded(x, a, meta)

    op = cpu_export_jax_op(
        f"{_PAIR_OP_NAME}_{len(_PAIR_OPS)}",
        shift,
        mesh=mesh,
        input_partition_specs=(spec, spec, spec),
        output_partition_specs=(spec, spec),
    )
    _PAIR_OPS[key] = op
    return op


def launch_pair_now(
    op: Any,
    x: tuple[torch.Tensor, torch.Tensor],
    meta: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """launch_now for build_pp_pair_permute_op."""
    from torch_tpu._internal.sync.sync import synchronize

    synchronize(None, wait=False)
    hidden, aux = op(*x) if meta is None else op(*x, meta)
    synchronize([hidden, aux], wait=False)
    return hidden, aux


class PPWave:
    """Per-stage bookkeeping of the hand-off wave; see the module docstring.

    ``launcher(x)`` performs one launch and returns the received block.
    Per scheduler iteration: ``begin_iteration``, then ``receive`` before the
    forward when the iteration carries a batch, then ``end_iteration``.
    """

    KEYS = ("hidden_states", "residual")

    def __init__(
        self,
        *,
        rank: int,
        size: int,
        rows: int,
        hidden: int,
        dtype: torch.dtype,
        device: torch.device,
        launcher: Callable[[Payload], Payload],
        rows_of: Callable[[Any], int] | None = None,
        sized_launcher: Callable[[Payload, int, int], Payload] | None = None,
        meta_cache: _PPPermuteMetaCache | None = None,
    ) -> None:
        if size < 2:
            raise ValueError("the pipeline wave needs at least two stages")
        self.rank = int(rank)
        self.size = int(size)
        self.last = self.size - 1
        self.rows = int(rows)
        self.hidden = int(hidden)
        self.dtype = dtype
        self._launcher = launcher
        self._sized_launcher = sized_launcher
        self._meta_cache = meta_cache
        self.rows_of = rows_of
        self.zero = torch.zeros((self.rows, self.hidden), dtype=dtype, device=device)
        self.zero_payload: Payload = self.zero
        # Output of this stage's last forward, sent at its next launch.
        self.pending: Payload | None = None
        self._pending_rows = 0
        self._expected_batch_rows: int | None = None
        self.launches = 0
        # Stage 0's launch count through the current iteration, and the zero
        # launches it still owes after its last send; mirrored on every stage.
        self.stage0_launches = 0
        self.owed = 0
        self.forwards = 0
        self.runs = 0
        self._has_batch = False

    # -- launches -------------------------------------------------------------
    def _launch(
        self,
        x: Payload,
        *,
        send_rows: int | None = None,
        recv_rows: int | None = None,
    ) -> Payload:
        if self._sized_launcher is not None:
            sr = self.rows if send_rows is None else int(send_rows)
            rr = self.rows if recv_rows is None else int(recv_rows)
            out = self._sized_launcher(x, sr, rr)
        else:
            out = self._launcher(x)
        self.launches += 1
        return out

    def _target(self) -> int:
        """The launch count this stage must reach in the current iteration."""
        if self.rank == 0:
            return self.stage0_launches
        return self.stage0_launches + min(self.rank - 1, self.owed)

    def _pad(self, t: torch.Tensor, zero: torch.Tensor) -> torch.Tensor:
        del zero
        n = int(t.shape[0])
        if n == self.rows:
            return t
        if n > self.rows:
            raise ValueError(
                f"pipeline hand-off tensor has {n} rows, above the wave's "
                f"{self.rows}-row buffer (the largest compiled token bucket)"
            )
        return F.pad(t, (0, 0, 0, self.rows - n))

    def warmup_tensors(self, rows: int) -> dict[str, torch.Tensor]:
        """Fresh hand-off tensors of one forward bucket, as a forward returns them."""
        return {
            key: torch.zeros(
                (rows, self.hidden), dtype=self.dtype, device=self.zero.device
            )
            for key in self.KEYS
        }

    def warmup_merge(self, row_buckets: Iterable[int]) -> None:
        """Compile both the sum-and-pad and pad-only paths for each bucket."""
        buckets = tuple(row_buckets)
        for rows in buckets:
            if rows <= self.rows:
                tensors = self.warmup_tensors(rows)
                self.merge(tensors)
                self.merge({k: v for k, v in tensors.items() if k != "residual"})
        if self._meta_cache is not None:
            self._meta_cache.preallocate(buckets)

    def merge(self, tensors: dict[str, torch.Tensor | None]) -> Payload:
        """Pad hidden states, adding a residual only when the forward returns one."""
        if set(tensors) not in ({"hidden_states"}, set(self.KEYS)):
            raise ValueError(
                "the pipeline wave requires hidden_states and an optional residual, "
                f"got {sorted(tensors)}"
            )
        merged = tensors["hidden_states"]
        residual = tensors.get("residual")
        if residual is not None:
            merged = merged + residual
        if merged.dtype != self.dtype:
            raise ValueError(
                f"the pipeline wave carries {self.dtype}, got {merged.dtype}"
            )
        return self._pad(merged, self.zero)

    # -- protocol -------------------------------------------------------------
    def begin_iteration(self, has_batch: bool) -> None:
        """Called once per scheduler iteration, before any hand-off of it."""
        self._has_batch = bool(has_batch)
        self._expected_batch_rows = None
        if has_batch:
            self.forwards += 1
            self.stage0_launches += 1
            self.owed = 2 * (self.size - 2)
        elif self.owed > 0:
            self.stage0_launches += 1
            self.owed -= 1
            if self.owed == 0:
                self.runs += 1
                if self.runs <= 3 or self.runs % 500 == 0:
                    logger.info(
                        "pipeline wave stage %d: drain %d complete, %d forwards "
                        "and %d launches so far",
                        self.rank,
                        self.runs,
                        self.forwards,
                        self._target(),
                    )
        if self.rank == 0:
            return
        due = self._target() - self.launches
        if self.pending is not None and due < 1:
            raise RuntimeError(
                f"pipeline wave stage {self.rank}: a forward's output is held "
                "with no launch due to carry it"
            )
        # With a batch, the iteration's last launch is the receive().
        for _ in range(due - (1 if has_batch else 0)):
            payload, send_rows = self._take_pending()
            self._launch(payload, send_rows=send_rows, recv_rows=0)

    def receive(self, rows: int | None = None) -> dict[str, torch.Tensor] | None:
        """Before a forward: launch (sending the output still held) and return
        the incoming activations at the buffer's row count; None on stage 0.
        The sum arrives as the hidden states; the residual is zero."""
        if self.rank == 0:
            return None
        if not self._has_batch:
            raise RuntimeError(
                f"pipeline wave stage {self.rank}: receive() outside an "
                "iteration with a batch"
            )
        recv_rows = self.rows if rows is None else int(rows)
        if recv_rows < 0 or recv_rows > self.rows:
            raise ValueError(
                f"pipeline wave stage {self.rank}: receive rows {recv_rows} "
                f"outside [0, {self.rows}]"
            )
        payload, send_rows = self._take_pending()
        return self.unpack(
            self._launch(payload, send_rows=send_rows, recv_rows=recv_rows)
        )

    def receive_batch(self, batch: Any) -> dict[str, torch.Tensor] | None:
        """receive() for the scheduler, sizing the incoming DMA from
        ``rows_of(batch)`` when configured."""
        if self.rows_of is not None:
            rows = int(self.rows_of(batch))
            self._expected_batch_rows = rows
            return self.receive(rows)
        return self.receive()

    def unpack(self, x: Payload) -> dict[str, torch.Tensor]:
        """The forward's inputs from one received buffer."""
        return {self.KEYS[0]: x, self.KEYS[1]: self.zero}

    def _check_count(self) -> None:
        expected = self._target()
        if self.launches != expected:
            raise RuntimeError(
                f"pipeline wave stage {self.rank}: issued {self.launches} launches, "
                f"expected {expected} at the end of this iteration"
            )

    def end_iteration(self, tensors: dict[str, torch.Tensor | None] | None) -> None:
        """After the forward (``tensors`` = its outgoing activations; None
        without a batch or on the last stage): stage 0 launches its one hop of
        the iteration, a middle stage holds the output for its next launch."""
        if self.rank == self.last:
            self._check_count()
            return
        padded = None
        sent_rows = 0
        if tensors is not None:
            padded = self.merge(tensors)
            raw_rows = int(tensors["hidden_states"].shape[0])
            if self.rows_of is not None:
                if (
                    self._expected_batch_rows is not None
                    and raw_rows != self._expected_batch_rows
                ):
                    raise ValueError(
                        f"pipeline wave stage {self.rank}: forward produced "
                        f"{raw_rows} rows, expected {self._expected_batch_rows} "
                        "from rows_of(batch)"
                    )
                sent_rows = raw_rows
            else:
                sent_rows = self.rows
        if self.rank == 0:
            if self.launches < self._target():
                self._launch(
                    padded if padded is not None else self.zero_payload,
                    send_rows=sent_rows,
                    recv_rows=0,
                )
            self._check_count()
            return
        if padded is not None:
            if self.pending is not None:
                raise RuntimeError(
                    f"pipeline wave stage {self.rank}: two forward outputs "
                    "held without a launch between them"
                )
            self.pending = padded
            self._pending_rows = sent_rows
        self._check_count()

    def _take_pending(self) -> tuple[Payload, int]:
        if self.pending is not None:
            x = self.pending
            rows = self._pending_rows
            self.pending = None
            self._pending_rows = 0
            return x, rows
        return self.zero_payload, 0

    # -- self-test ------------------------------------------------------------
    def probe(self, *, column: int = 0, columns: int = 1) -> bool:
        """One batch iteration and its full drain on every stage, each device
        sending its stage-major index plus one; True when this device received
        the index of the previous stage's device in its own column (stage 0
        receives the last stage's block and ignores it).
        Every stage's launch count is level again afterwards."""
        sent = self.probe_payload(float(self.rank * columns + column + 1))
        got = None
        for it in range(1 + 2 * (self.size - 2)):
            has_batch = it == 0
            self.begin_iteration(has_batch)
            tensors = None
            if has_batch:
                got = self.receive()
                if self.rank != self.last:
                    tensors = sent
            self.end_iteration(tensors)
        if self.rank == 0:
            return True
        want = float((self.rank - 1) * columns + column + 1)
        return all(
            float(x[0, 0].item()) == want and float(x[-1, -1].item()) == want
            for x in self.probe_blocks(got)
        )

    def probe_payload(self, value: float) -> dict[str, torch.Tensor]:
        """The outgoing tensors of a probe forward, every element ``value``."""
        return {
            self.KEYS[0]: torch.full_like(self.zero, value),
            self.KEYS[1]: self.zero,
        }

    def probe_blocks(self, got: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        """The received tensors a probe checks."""
        return [got[self.KEYS[0]]]


class PPAuxWave(PPWave):
    """PPWave that also relays the aux capture slots as [rows, num_aux * aux_hidden].

    A capture slot is one layer's hidden state, ``aux_hidden`` wide (the model's
    hidden size), which the hand-off itself exceeds for a model that hands on
    several mHC streams; ``aux_hidden`` defaults to ``hidden``.

    The slots ride as a second buffer rather than columns or rows of the first:
    torch_tpu hands a view of a shared buffer to an executable as the buffer's
    base, so every received piece must be its own storage.
    """

    def __init__(
        self,
        *,
        rank: int,
        size: int,
        rows: int,
        hidden: int,
        num_aux: int,
        dtype: torch.dtype,
        aux_dtype: torch.dtype | None = None,
        aux_hidden: int | None = None,
        device: torch.device,
        launcher: Callable[[Payload], Payload],
        rows_of: Callable[[Any], int] | None = None,
        sized_launcher: Callable[[Payload, int, int], Payload] | None = None,
        meta_cache: _PPPermuteMetaCache | None = None,
    ) -> None:
        super().__init__(
            rank=rank,
            size=size,
            rows=rows,
            hidden=hidden,
            dtype=dtype,
            device=device,
            launcher=launcher,
            rows_of=rows_of,
            sized_launcher=sized_launcher,
            meta_cache=meta_cache,
        )
        if num_aux < 1:
            raise ValueError("PPAuxWave relays at least one capture slot")
        self.num_aux = int(num_aux)
        self.aux_dtype = aux_dtype if aux_dtype is not None else self.dtype
        self.aux_hidden = int(aux_hidden) if aux_hidden is not None else self.hidden
        self.aux_width = self.aux_hidden * self.num_aux
        self.aux_zero = torch.zeros(
            (self.rows, self.aux_width), dtype=self.aux_dtype, device=self.zero.device
        )
        self.zero_payload = (self.zero, self.aux_zero)

    def warmup_tensors(self, rows: int) -> dict[str, torch.Tensor]:
        aux = torch.zeros(
            (rows, self.aux_width), dtype=self.aux_dtype, device=self.zero.device
        )
        return super().warmup_tensors(rows) | {AUX_HIDDEN_STATES_PROXY_KEY: aux}

    def merge(self, tensors: dict[str, torch.Tensor | None]) -> Payload:
        if AUX_HIDDEN_STATES_PROXY_KEY not in tensors:
            raise ValueError(
                f"the pipeline wave requires {AUX_HIDDEN_STATES_PROXY_KEY}, "
                f"got {sorted(tensors)}"
            )
        aux = tensors[AUX_HIDDEN_STATES_PROXY_KEY]
        if int(aux.shape[-1]) != self.aux_width:
            raise ValueError(
                f"the pipeline wave carries {self.aux_width} aux columns, "
                f"got {int(aux.shape[-1])}"
            )
        if aux.dtype != self.aux_dtype:
            raise ValueError(
                f"the pipeline wave carries {self.aux_dtype} aux activations, "
                f"got {aux.dtype}"
            )
        if "hidden_states" in tensors and int(aux.shape[0]) != int(
            tensors["hidden_states"].shape[0]
        ):
            raise ValueError(
                f"the pipeline wave expects aux rows ({int(aux.shape[0])}) to "
                f"match hidden_states rows ({int(tensors['hidden_states'].shape[0])})"
            )
        hidden = super().merge(
            {k: v for k, v in tensors.items() if k != AUX_HIDDEN_STATES_PROXY_KEY}
        )
        return hidden, self._pad(aux, self.aux_zero)

    def unpack(self, x: Payload) -> dict[str, torch.Tensor]:
        hidden, aux = x
        return super().unpack(hidden) | {AUX_HIDDEN_STATES_PROXY_KEY: aux}

    def probe_payload(self, value: float) -> dict[str, torch.Tensor]:
        aux = torch.full_like(self.aux_zero, value)
        return super().probe_payload(value) | {AUX_HIDDEN_STATES_PROXY_KEY: aux}

    def probe_blocks(self, got: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        return super().probe_blocks(got) + [got[AUX_HIDDEN_STATES_PROXY_KEY]]


def pp_transfer_rows(model: nn.Module, rows: int) -> int:
    """Rows of the activations a pipeline stage hands on for a forward of
    ``rows`` padded tokens: the model's own count when it sets one
    (``pp_transfer_rows``: a stage that splits its token rows between its TP
    ranks hands on each rank's share, from each rank to the same rank of the
    next stage), else ``rows``. Every stage derives it from the same count."""
    transfer_rows = getattr(model, "pp_transfer_rows", None)
    return rows if transfer_rows is None else int(transfer_rows(rows))


def pp_transfer_hidden_size(model_config: Any) -> int:
    """Width of the activations a pipeline stage hands on: every mHC stream
    (``ModelConfig.hc_hidden_size``) for a model that runs mHC, which only its
    last layer contracts, else the hidden size."""
    return int(
        getattr(model_config, "hc_hidden_size", None) or model_config.hidden_size
    )


def num_relayed_aux_slots(config: SpecAuxHiddenStateConfig, model: nn.Module) -> int:
    """Aux capture slots (Eagle3 or DFlash/DSpark) a pipeline stage hand-off carries; 0 when none."""
    if not getattr(model, "relays_pp_aux_hidden_states", False):
        return 0
    if config.eagle_use_aux_hidden_state:
        layer_ids, field = (
            config.eagle_aux_hidden_state_layer_ids,
            "eagle_aux_hidden_state_layer_ids",
        )
    elif config.dflash_use_aux_hidden_state:
        layer_ids, field = config.dflash_target_layer_ids, "dflash_target_layer_ids"
    else:
        return 0
    if layer_ids is None:
        raise NotImplementedError(
            "Pipeline parallelism sizes its stage hand-off from the draft's "
            f"{field}, which this draft does not declare."
        )
    return len(layer_ids)


def build_pp_wave(
    pp_group: GroupCoordinator,
    *,
    stage_group: GroupCoordinator,
    world_group: GroupCoordinator,
    rows: int,
    hidden: int,
    num_aux: int = 0,
    dtype: torch.dtype,
    aux_dtype: torch.dtype | None = None,
    aux_hidden: int | None = None,
    device: torch.device,
    rows_of: Callable[[Any], int] | None = None,
) -> PPWave:
    """Create the stage's wave on the device and verify the hand-off routing.

    The permute is routed by mesh position, which follows distributed rank
    order; each column's cycle closes from the last stage back to the first,
    and every device of the slice launches the same program.
    """
    rank = pp_group.rank_in_group
    size = pp_group.world_size
    columns = stage_group.world_size
    column = stage_group.rank_in_group
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if size * columns != world_size:
        raise ValueError(
            f"the pipeline wave needs the pipeline stages to cover the whole slice "
            f"(pp {size} stages of {columns} devices, world {world_size})"
        )
    pp_ranks = tuple(pp_group.ranks)
    perm = pipeline_permutation(
        pp_ranks=pp_ranks,
        stage_ranks=tuple(stage_group.ranks),
        column=column,
    )
    dst_rank = int(pp_ranks[(rank + 1) % size])
    src_rank = int(pp_ranks[(rank - 1) % size])
    resolved_aux_dtype = aux_dtype if aux_dtype is not None else dtype
    if num_aux:
        pair_op = build_pp_pair_permute_op(perm)
        chunk_rows = _pp_chunk_rows(
            rows,
            dtype,
            aux_dtype=resolved_aux_dtype,
            max_chunks=_PP_PAIR_PERMUTE_MAX_CHUNKS,
        )
        meta_cache = _PPPermuteMetaCache(
            rows=rows,
            chunk_rows=chunk_rows,
            dst_rank=dst_rank,
            src_rank=src_rank,
            device=torch.device(device),
        )
        wave = PPAuxWave(
            rank=rank,
            size=size,
            rows=rows,
            hidden=hidden,
            num_aux=num_aux,
            dtype=dtype,
            aux_dtype=resolved_aux_dtype,
            aux_hidden=aux_hidden,
            device=device,
            launcher=lambda x: launch_pair_now(
                pair_op, x, meta_cache.get(rows, rows)
            ),
            rows_of=rows_of,
            sized_launcher=lambda x, sr, rr: launch_pair_now(
                pair_op, x, meta_cache.get(sr, rr)
            ),
            meta_cache=meta_cache,
        )
    else:
        op = build_pp_permute_op(perm)
        chunk_rows = _pp_chunk_rows(rows, dtype)
        meta_cache = _PPPermuteMetaCache(
            rows=rows,
            chunk_rows=chunk_rows,
            dst_rank=dst_rank,
            src_rank=src_rank,
            device=torch.device(device),
        )
        wave = PPWave(
            rank=rank,
            size=size,
            rows=rows,
            hidden=hidden,
            dtype=dtype,
            device=device,
            launcher=lambda x: launch_now(op, x, meta_cache.get(rows, rows)),
            rows_of=rows_of,
            sized_launcher=lambda x, sr, rr: launch_now(
                op, x, meta_cache.get(sr, rr)
            ),
            meta_cache=meta_cache,
        )
    ok = wave.probe(column=column, columns=columns)
    # Every device must agree on the routing, so the verdict is gathered.
    verdicts: list = [None] * world_group.world_size
    torch.distributed.all_gather_object(verdicts, bool(ok), group=world_group.cpu_group)
    if not all(verdicts):
        raise RuntimeError(
            f"pipeline wave stage {rank} column {column}: the hand-off probe "
            f"failed (rank verdicts {verdicts}, cycles {perm})"
        )
    logger.info(
        "pipeline wave stage %d/%d column %d/%d: hand-off cycles %s, "
        "buffer [%d, %d] %s, pallas asymmetric HBM DMA chunk_rows=%d "
        "(max_chunks=%d, rows_of=%s)",
        rank,
        size,
        column,
        columns,
        perm,
        rows,
        hidden,
        dtype,
        meta_cache.chunk_rows,
        meta_cache.max_chunks,
        rows_of is not None,
    )
    if isinstance(wave, PPAuxWave):
        logger.info(
            "pipeline wave stage %d: %d aux capture slot(s) as a second [%d, %d] %s buffer",
            rank,
            num_aux,
            rows,
            wave.aux_width,
            resolved_aux_dtype,
        )
    return wave
