# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted for SGLang-TorchTPU from vllm-project/vllm-torchtpu (Apache-2.0).
# Source: src/vllm_torchtpu/kernels/deepseek_v4/rope.py
"""TPU Pallas RoPE, QNorm+RoPE, and RoPE+Quantization kernels for DeepSeek-V4."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.dsv4.dsv4_memory_pool import (  # noqa: F401
    _COS_SIN_CACHE,
    ROPE_DIM,
    ROPE_LANES,
    get_or_build_cos_sin_cache,
)

# Native lane count; the roped channels are the tail of the last lane block.
LANE = 128
assert LANE == ROPE_LANES

DEFAULT_VMEM_LIMIT_BYTES = 100 * 1024 * 1024
# SGLANG_TPU_DSV4_ROPE_VMEM_SIZED: the sized limit's floor and per-block margin.
SIZED_VMEM_FLOOR_BYTES = 16 * 1024 * 1024
_MIB = 1024 * 1024


def _vmem_limit(block_shape, *itemsizes: int) -> int:
    """The calls' scoped VMEM limit. Default: DEFAULT_VMEM_LIMIT_BYTES. With
    SGLANG_TPU_DSV4_ROPE_VMEM_SIZED: twice the double-buffered blocks (one per
    ``itemsizes`` entry: inputs and outputs) plus an f32 working copy of a block,
    each block counted at its padded VMEM tile size, rounded up to a MiB, at least
    SIZED_VMEM_FLOOR_BYTES. Read at trace time: set it at startup (jitted
    wrappers keep the limit a shape was first traced with)."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV4_ROPE_VMEM_SIZED.get():
        return DEFAULT_VMEM_LIMIT_BYTES
    # Physical VMEM tiles: the minor dim pads to 128 lanes and the second-minor to
    # 32 rows (the fp8 sublane tile, the largest of f32 8 / bf16 16 / fp8 32).
    dims = [int(dim) for dim in block_shape]
    dims[-1] = -(-dims[-1] // 128) * 128
    if len(dims) > 1:
        dims[-2] = -(-dims[-2] // 32) * 32
    block = 1
    for dim in dims:
        block *= dim
    need = 2 * (sum(2 * block * size for size in itemsizes) + 4 * block)
    need = -(-need // _MIB) * _MIB
    limit = int(min(DEFAULT_VMEM_LIMIT_BYTES, max(SIZED_VMEM_FLOOR_BYTES, need)))
    _log_sized(tuple(int(dim) for dim in block_shape), limit)
    return limit


@functools.cache
def _log_sized(block_shape: tuple, limit: int) -> None:
    """Trace-time engagement of SGLANG_TPU_DSV4_ROPE_VMEM_SIZED, once per block."""
    import logging

    logging.getLogger(__name__).info(
        "[dsv4] site=rope_vmem_sized used=True block=%s limit_mib=%d",
        "x".join(map(str, block_shape)),
        limit // _MIB,
    )


def dtype_max(dtype: jnp.dtype) -> float:
    """Return the maximum finite representable value for `dtype`."""
    return float(jnp.finfo(dtype).max)


def largest_divisor(x: int, cap: int) -> int:
    """Largest divisor of `x` that is <= `cap`."""
    for candidate in range(min(x, cap), 0, -1):
        if x % candidate == 0:
            return candidate
    return 1


SUBLANE = 8


def token_tile(num_tokens: int, cap: int) -> int:
    """Tokens per grid step: a divisor of `num_tokens`, at most `cap`. The tile is the
    sublane axis of the ``(tile_n, rotary_dim)`` cos/sin block (and of the 2-D x block),
    so below the full extent it must be a multiple of SUBLANE; e.g. 120 tokens (24
    requests x 5) would otherwise tile as 60 and fail to compile."""
    if num_tokens <= cap:
        return num_tokens
    if num_tokens % SUBLANE == 0:
        return SUBLANE * largest_divisor(num_tokens // SUBLANE, cap // SUBLANE)
    return largest_divisor(num_tokens, cap)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class CosSinRef(pltpu.BufferedRef):
    """Per-token gather of ``cos_sin_cache`` rows into a ``(tile_n, rotary_dim)``."""

    tile_n: int = dataclasses.field(metadata=dict(static=True))
    # The table is the batch's own rows (row i for token i, a pre-gathered
    # lane-packed table), so one block copy replaces the per-token row copies
    # and no positions operand is read.
    contiguous: bool = dataclasses.field(default=False, metadata=dict(static=True))

    @classmethod
    def create(
        cls,
        *,
        spec: pl.BlockSpec,
        dtype: jnp.dtype,
        buffer_count: int,
        tile_n: int,
        contiguous: bool = False,
    ) -> "CosSinRef":
        standard_ref = pltpu.BufferedRef.create(
            spec=spec,
            dtype_or_type=dtype,
            buffer_type=pltpu.BufferType.INPUT,
            buffer_count=buffer_count,
            grid_rank=1,
            use_lookahead=False,
        )
        return cls(
            tile_n=tile_n,
            contiguous=contiguous,
            **{
                f.name: getattr(standard_ref, f.name)
                for f in dataclasses.fields(pltpu.BufferedRef)
            },
        )

    def copy_in(
        self,
        src_ref: tuple[jax.Ref, jax.Ref],
        grid_indices: tuple[int | jax.Array, ...],
    ) -> None:
        slot = self.current_copy_in_slot
        sem = self.sem_recvs.at[slot]
        pid = grid_indices[0]

        dest_ref = self.window_ref.at[slot]  # (tile_n, rotary_dim)
        width = self.window_ref.shape[-1]
        if self.contiguous:
            (cos_sin_cache_ref,) = src_ref
            src = cos_sin_cache_ref.at[
                pl.ds(pid * self.tile_n, self.tile_n), pl.ds(0, width)
            ]
            pltpu.make_async_copy(src, dest_ref, sem).start()
            return
        cos_sin_cache_ref, positions_ref = src_ref

        @pl.loop(0, self.tile_n, unroll=True)
        def _(i):
            position = positions_ref[pid * self.tile_n + i]
            src = cos_sin_cache_ref.at[position, pl.ds(0, width)]
            pltpu.make_async_copy(src, dest_ref.at[i, :], sem).start()

    def wait_in(
        self,
        src_ref: tuple[jax.Ref, jax.Ref],
        grid_indices: tuple[int | jax.Array, ...],
    ) -> None:
        del src_ref, grid_indices
        slot = self.current_wait_in_slot
        vmem_ref = self.window_ref.at[slot]
        pltpu.make_async_copy(vmem_ref, vmem_ref, self.sem_recvs.at[slot]).wait()


def _cos_sin_src(cos_sin_cache_ref, positions_ref):
    if positions_ref is None:
        return (cos_sin_cache_ref,)
    return (cos_sin_cache_ref, positions_ref)


def _lane_gather(operand: jax.Array, indices: jax.Array) -> jax.Array:
    """``out[b..., i] = operand[b..., indices[i]]`` over the last axis.

    The leading axes come along as batch dimensions. ``indices`` is a constant
    1-D array.
    """
    rank = operand.ndim
    lanes = indices.shape[0]
    coords = jnp.broadcast_to(indices, (*operand.shape[:-1], lanes))[..., None]
    batching = tuple(range(rank - 1))
    dimension_numbers = jax.lax.GatherDimensionNumbers(
        offset_dims=(),
        collapsed_slice_dims=(rank - 1,),
        start_index_map=(rank - 1,),
        operand_batching_dims=batching,
        start_indices_batching_dims=batching,
    )
    return jax.lax.gather(
        operand,
        coords,
        dimension_numbers=dimension_numbers,
        slice_sizes=(1,) * rank,
        unique_indices=False,
        mode=jax.lax.GatherScatterMode.PROMISE_IN_BOUNDS,
    )


def cos_sin_rows(cos_sin_cache: jax.Array, positions: jax.Array) -> jax.Array:
    """``[T, rotary_dim]`` ``[cos, sin]`` rows of a plain ``[max_pos, rotary_dim]``
    table or of a lane-packed one (``get_or_build_rope_lane_table``). A table
    ``LANE`` wide is taken as lane-packed: DeepSeek-V4's rotary_dim is 64."""
    if cos_sin_cache.shape[-1] != LANE:
        return jnp.take(cos_sin_cache, positions, axis=0)
    # Clamped like CSA2's inverse RoPE: an out-of-range take returns NaN rows.
    positions = jnp.clip(positions, 0, cos_sin_positions(cos_sin_cache) - 1)
    rows = jnp.take(cos_sin_cache, positions // 2, axis=0)
    return jnp.where(
        (positions % 2 == 1)[:, None], rows[:, ROPE_DIM:], rows[:, :ROPE_DIM]
    )


def cos_sin_positions(cos_sin_cache: jax.Array) -> int:
    """Positions a plain or lane-packed table holds (a lane table's padding slot
    included)."""
    rows = cos_sin_cache.shape[0]
    return 2 * rows if cos_sin_cache.shape[-1] == LANE else rows


def _kernel_cos_sin(
    positions: jax.Array, cos_sin_cache: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """The ``(positions, table)`` pair the kernels' row DMA reads.

    A lane-packed table is gathered to the batch's rows here, in XLA (a
    whole-table Pallas operand would be relayouted to row-major first); row
    ``i`` is token ``i``, so the kernels copy the rows as one block and get no
    positions (``None``). A plain table passes through with its positions.
    """
    if cos_sin_cache.shape[-1] != LANE:
        return positions, cos_sin_cache
    return None, cos_sin_rows(cos_sin_cache, positions)


def _call_args(positions, x, cos_sin_cache, kernel):
    """(kernel, num_scalar_prefetch, x's operand index, operands): without
    positions the kernel gets ``None`` for its scalar-prefetch ref."""
    if positions is None:

        def no_prefetch(*refs):
            return kernel(None, *refs)

        return no_prefetch, 0, 0, (x, cos_sin_cache)
    return kernel, 1, 1, (positions, x, cos_sin_cache)


def _cos_sin_lanes(
    cos_sin: jax.Array, *, rotary_dim: int, inverse: bool
) -> tuple[jax.Array, jax.Array]:
    """The reference's ``np.split`` + ``np.repeat(..., 2)``, over a whole block.

    ``cos_sin`` is one packed ``[cos | sin]`` row per token. The reference splits
    it in half, repeats each half so both channels of a pair share a frequency,
    rotates ``x[..., -rotary_dim:]`` and concatenates the NoPE part back on.

    A kernel block is ``LANE`` lanes wide and the roped channels are its tail, so
    rather than slicing them out we widen cos/sin to the full block and hand the
    NoPE lanes the identity rotation -- multiplying by ``cos = 1``, ``sin = 0``
    is exactly the reference's pass-through concatenation::

        lane      0 ... 63 | 64  65  66  67 ...   (LANE 128, rotary_dim 64)
        channel   -- NoPE -|  0   1   2   3
        cos       1 ...  1 | c0  c0  c1  c1       <- np.repeat(cos, 2)
        sin       0 ...  0 | s0  s0  s1  s1
    """
    half = rotary_dim // 2
    channel = jnp.arange(LANE) - (LANE - rotary_dim)  # < 0 on the NoPE lanes
    is_rot = channel >= 0
    # ``np.repeat(..., 2)``: channels 2k and 2k+1 both read frequency k. Clamped
    # to keep the gather in bounds on the NoPE lanes, replaced just below.
    freq = jnp.maximum(channel, 0) // 2

    cos = _lane_gather(cos_sin, freq)  # np.split(...)[0], repeated
    sin = _lane_gather(cos_sin, half + freq)  # np.split(...)[1], repeated
    if inverse:
        sin = -sin
    return jnp.where(is_rot, cos, 1.0), jnp.where(is_rot, sin, 0.0)


def _rotate_gptj(x: jax.Array) -> jax.Array:
    """The reference's ``rotated``: ``[-x1, x0, -x3, x2, ...]`` along the lanes.

    ``np.stack([-x[..., 1::2], x[..., 0::2]], -1).reshape(...)`` says, lane by
    lane, "take the partner lane ``i ^ 1``, negated on the even ones" -- a
    constant-index lane shuffle and a sign, no reshape. Lane parity may be read
    for channel parity because ``LANE - rotary_dim`` is even.
    """
    lane = jnp.arange(LANE)
    sign = jnp.where(lane % 2 == 0, -1.0, 1.0).astype(jnp.float32)
    return _lane_gather(x, lane ^ 1) * sign


def _rope_body(
    x_ref: jax.Ref,
    cos_sin_ref: jax.Ref,
    *out_refs: jax.Ref,
    rotary_dim: int,
    inverse: bool,
    out_dtype: jnp.dtype,
    quant_dtype: jnp.dtype | None,
) -> None:
    """Process one ``(tile_n, [num_heads,] LANE)`` chunk.

    Without ``quant_dtype`` the whole rotated chunk (NoPE lanes pass through via
    the identity rotation) is written to the single ``out_ref``. With it, the
    rotated chunk is quantized along the lanes and written to the
    ``(q_ref, scale_ref)`` outputs instead.
    """
    x = x_ref[...].astype(jnp.float32)
    cos, sin = _cos_sin_lanes(cos_sin_ref[...], rotary_dim=rotary_dim, inverse=inverse)
    if x.ndim == 3:  # [tokens, heads, lanes]: cos/sin are per token
        cos = cos[:, None, :]
        sin = sin[:, None, :]

    rotated = _rotate_gptj(x)
    y = x * cos + rotated * sin

    if quant_dtype is None:
        (out_ref,) = out_refs
        out_ref[...] = y.astype(out_dtype)
        return

    q_ref, scale_ref = out_refs
    qmax = dtype_max(quant_dtype)
    # One scale per row, i.e. over the whole ``LANE``-wide channel axis.
    abs_max = jnp.max(jnp.abs(y), axis=-1, keepdims=True)
    scale = abs_max / qmax
    scale_inv = jnp.where(abs_max == 0.0, 0.0, 1.0 / scale)
    q_ref[...] = (y * scale_inv).astype(quant_dtype)
    scale_ref[...] = scale.reshape(scale_ref.shape)


def _kernel(
    # scalar prefetch
    positions_ref: jax.Ref,
    # HBM inputs
    x_hbm_ref: jax.Ref,
    cos_sin_cache_hbm_ref: jax.Ref,
    # HBM outputs: (out,) aliased onto x_hbm_ref, or (q, scales) when quantizing
    *out_hbm_refs: jax.Ref,
    num_tiles: int,
    tile_n: int,
    x_block_shape: tuple[int, ...],
    scale_block_shape: tuple[int, ...],
    lane_block: int,
    rotary_dim: int,
    inverse: bool,
    in_dtype: jnp.dtype,
    out_dtype: jnp.dtype,
    cos_sin_dtype: jnp.dtype,
    quant_dtype: jnp.dtype | None,
) -> None:
    def x_index_map(i):
        if len(x_block_shape) == 3:
            return (i, 0, lane_block)
        return (i, lane_block)

    x_spec = pl.BlockSpec(
        block_shape=x_block_shape, memory_space=pltpu.VMEM, index_map=x_index_map
    )

    cos_sin_spec = pl.BlockSpec(
        block_shape=(tile_n, rotary_dim),
        memory_space=pltpu.VMEM,
        index_map=lambda i: (i, 0),
    )
    cos_sin_alloc = CosSinRef.create(
        spec=cos_sin_spec,
        dtype=cos_sin_dtype,
        buffer_count=2,
        tile_n=tile_n,
        contiguous=positions_ref is None,
    )

    if quant_dtype is None:
        # ``out`` is aliased onto ``x`` in HBM (as in qnorm_rope), but the VMEM
        # windows stay separate: input(2) + output(2). Do not merge them into one
        # ``input_output(..., buffer_count=2)`` window: on JAX < 0.12 the pipeline
        # prefetches tile i+1 into the slot whose writeback of tile i-1 is only
        # awaited at the end of the step, so from the third tile on the prefetch
        # can overwrite rows the output DMA has not read yet.
        (out_hbm_ref,) = out_hbm_refs
        x_ref_args = (x_hbm_ref,)
        out_ref_args = (out_hbm_ref,)
        out_specs = [x_spec]
        x_alloc = pltpu.BufferedRef.input(x_spec, in_dtype, buffer_count=2)
        out_allocs = (pltpu.BufferedRef.output(x_spec, out_dtype, buffer_count=2),)
    else:
        q_hbm_ref, scale_hbm_ref = out_hbm_refs
        x_ref_args = (x_hbm_ref,)
        out_ref_args = (q_hbm_ref, scale_hbm_ref)
        q_spec = pl.BlockSpec(
            block_shape=x_block_shape,
            memory_space=pltpu.VMEM,
            index_map=x_index_map,
        )
        scale_spec = pl.BlockSpec(
            block_shape=scale_block_shape,
            memory_space=pltpu.VMEM,
            # Same block as ``q``, minus the channel axis it reduces away.
            index_map=lambda i: x_index_map(i)[:-1],
        )
        out_specs = [q_spec, scale_spec]
        x_alloc = pltpu.BufferedRef.input(x_spec, in_dtype, buffer_count=2)
        out_allocs = (
            pltpu.BufferedRef.output(q_spec, quant_dtype, buffer_count=2),
            pltpu.BufferedRef.output(scale_spec, jnp.float32, buffer_count=2),
        )

    pipeline = pltpu.emit_pipeline(
        functools.partial(
            _rope_body,
            rotary_dim=rotary_dim,
            inverse=inverse,
            out_dtype=out_dtype,
            quant_dtype=quant_dtype,
        ),
        grid=(num_tiles,),
        in_specs=[x_spec, cos_sin_spec],
        out_specs=out_specs,
    )

    @pl.with_scoped(allocations=(x_alloc, cos_sin_alloc, *out_allocs))
    def _run(allocations):
        pipeline(
            *x_ref_args,
            _cos_sin_src(cos_sin_cache_hbm_ref, positions_ref),
            *out_ref_args,
            allocations=allocations,
        )

    _run()


def _qnorm_rope_body(
    x_ref: jax.Ref,
    cos_sin_ref: jax.Ref,
    out_ref: jax.Ref,
    *,
    rotary_dim: int,
    eps: float,
    inverse: bool,
    out_dtype: jnp.dtype,
) -> None:
    """Process one ``(tile_n, num_heads, head_dim)`` chunk.

    Per-head RMSNorm (no weight) over the whole ``head_dim``, then the same
    rotation ``_rope_body`` applies.
    """
    x = x_ref[...].astype(jnp.float32)
    rms = jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)
    y = x * rms

    # Only the last lane block holds roped channels; the rest of the row passes
    # through with nothing but the norm applied.
    tail = y[..., -LANE:]
    cos, sin = _cos_sin_lanes(cos_sin_ref[...], rotary_dim=rotary_dim, inverse=inverse)
    assert tail.ndim == 3
    cos = cos[:, None, :]
    sin = sin[:, None, :]
    roped = tail * cos + _rotate_gptj(tail) * sin

    out_ref[...] = jnp.concatenate([y[..., :-LANE], roped], axis=-1).astype(out_dtype)


def _qnorm_rope_kernel(
    # scalar prefetch
    positions_ref: jax.Ref,
    # HBM inputs
    x_hbm_ref: jax.Ref,
    cos_sin_cache_hbm_ref: jax.Ref,
    # HBM output, aliased onto x_hbm_ref
    out_hbm_ref: jax.Ref,
    *,
    num_tiles: int,
    tile_n: int,
    x_block_shape: tuple[int, ...],
    rotary_dim: int,
    eps: float,
    inverse: bool,
    in_dtype: jnp.dtype,
    cos_sin_dtype: jnp.dtype,
) -> None:
    x_spec = pl.BlockSpec(
        block_shape=x_block_shape,
        memory_space=pltpu.VMEM,
        index_map=lambda i: (i, 0, 0),
    )
    cos_sin_spec = pl.BlockSpec(
        block_shape=(tile_n, rotary_dim),
        memory_space=pltpu.VMEM,
        index_map=lambda i: (i, 0),
    )
    cos_sin_alloc = CosSinRef.create(
        spec=cos_sin_spec,
        dtype=cos_sin_dtype,
        buffer_count=2,
        tile_n=tile_n,
        contiguous=positions_ref is None,
    )

    pipeline = pltpu.emit_pipeline(
        functools.partial(
            _qnorm_rope_body,
            rotary_dim=rotary_dim,
            eps=eps,
            inverse=inverse,
            out_dtype=in_dtype,
        ),
        grid=(num_tiles,),
        in_specs=[x_spec, cos_sin_spec],
        out_specs=[x_spec],
    )
    allocations = (
        pltpu.BufferedRef.input(x_spec, in_dtype, buffer_count=2),
        cos_sin_alloc,
        pltpu.BufferedRef.output(x_spec, in_dtype, buffer_count=2),
    )

    @pl.with_scoped(allocations=allocations)
    def _run(allocations):
        pipeline(
            x_hbm_ref,
            _cos_sin_src(cos_sin_cache_hbm_ref, positions_ref),
            out_hbm_ref,
            allocations=allocations,
        )

    _run()


def _rope_call(
    x: jax.Array,
    positions: jax.Array,
    cos_sin_cache: jax.Array,
    *,
    inverse: bool,
    quant_dtype: jnp.dtype | None,
    name: str,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Builds the ``pallas_call``; see the public wrappers for the contract.
    ``positions`` None: ``cos_sin_cache`` is the batch's own ``[T, rotary_dim]``
    rows (``rope_rows``), what ``_kernel_cos_sin`` gives for a lane-packed table."""
    if x.ndim not in (2, 3):
        raise ValueError(f"x must be rank 2 or 3, got {x.shape}")
    assert cos_sin_cache.ndim == 2
    if positions is None:
        assert cos_sin_cache.shape[0] == x.shape[0], (cos_sin_cache.shape, x.shape)
        assert cos_sin_cache.shape[1] != LANE, cos_sin_cache.shape
    else:
        assert positions.ndim == 1 and positions.shape[0] == x.shape[0]
        positions, cos_sin_cache = _kernel_cos_sin(positions, cos_sin_cache)

    num_tokens = x.shape[0]
    head_dim = x.shape[-1]
    rows_per_token = x.shape[1] if x.ndim == 3 else 1
    rotary_dim = cos_sin_cache.shape[1]

    assert head_dim % LANE == 0
    assert rotary_dim % 2 == 0 and rotary_dim <= LANE
    if quant_dtype is not None and head_dim != LANE:
        # Only the last lane block is pipelined in, but the scale is a reduction
        # over the whole row, so the two have to coincide (the indexer's head_dim
        # is exactly LANE).
        raise ValueError(f"quantization requires head_dim == {LANE}, got {head_dim}")

    tile_n = token_tile(num_tokens, cap=128)
    assert num_tokens % tile_n == 0

    x_block_shape = (tile_n, rows_per_token, LANE) if x.ndim == 3 else (tile_n, LANE)
    # One scale per row: x.shape minus the channel axis.
    scale_block_shape = x_block_shape[:-1]
    kernel = functools.partial(
        _kernel,
        num_tiles=num_tokens // tile_n,
        tile_n=tile_n,
        x_block_shape=x_block_shape,
        scale_block_shape=scale_block_shape,
        lane_block=head_dim // LANE - 1,  # last lane block has the roped channels
        rotary_dim=rotary_dim,
        inverse=inverse,
        in_dtype=x.dtype,
        out_dtype=x.dtype,
        cos_sin_dtype=cos_sin_cache.dtype,
        quant_dtype=quant_dtype,
    )

    if quant_dtype is None:
        out_shape = jax.ShapeDtypeStruct(x.shape, x.dtype)
        out_specs = pl.BlockSpec(memory_space=pltpu.HBM)
        input_output_aliases = {1: 0}  # x (after the scalar prefetch) -> out
    else:
        out_shape = (
            jax.ShapeDtypeStruct(x.shape, quant_dtype),
            jax.ShapeDtypeStruct(x.shape[:-1], jnp.float32),
        )
        out_specs = (
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        )
        input_output_aliases = {}

    kernel, prefetch, x_index, operands = _call_args(
        positions, x, cos_sin_cache, kernel
    )
    if input_output_aliases:
        input_output_aliases = {x_index: 0}
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=prefetch,
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),  # x
            pl.BlockSpec(memory_space=pltpu.HBM),  # cos_sin_cache
        ),
        out_specs=out_specs,
    )

    return pl.pallas_call(
        kernel,
        out_shape=out_shape,
        grid_spec=grid_spec,
        input_output_aliases=input_output_aliases,
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=_vmem_limit(
                x_block_shape,
                x.dtype.itemsize,
                jnp.dtype(quant_dtype or x.dtype).itemsize,
                *(() if quant_dtype is None else (4,)),
            ),
            disable_bounds_checks=True,
        ),
        name=name,
    )(*operands)


@functools.partial(
    jax.jit,
    static_argnames=("inverse", "name"),
    donate_argnames=("x",),
)
def rope(
    x: jax.Array,  # [num_tokens, head_dim] | [num_tokens, num_heads, head_dim]
    positions: jax.Array,  # [num_tokens] int
    cos_sin_cache: jax.Array,  # [max_position, rotary_dim] or lane-packed f32
    *,
    inverse: bool = False,
    name: str = "rope",
) -> jax.Array:
    """Applies DeepSeek-V4 RoPE to the trailing ``rotary_dim`` channels of ``x``."""
    return _rope_call(
        x,
        positions,
        cos_sin_cache,
        inverse=inverse,
        quant_dtype=None,
        name=name,
    )


@functools.partial(
    jax.jit,
    static_argnames=("inverse", "name"),
    donate_argnames=("x",),
)
def rope_rows(
    x: jax.Array,  # [num_tokens, head_dim] | [num_tokens, num_heads, head_dim]
    rows: jax.Array,  # [num_tokens, rotary_dim] f32: cos_sin_rows(table, positions)
    *,
    inverse: bool = False,
    name: str = "rope",
) -> jax.Array:
    """``rope(x, positions, table, ...)`` for a lane-packed ``table`` given its
    rows ``cos_sin_rows(table, positions)`` (SGLANG_TPU_DSV41_SHARED_ROPE_ROWS):
    the same kernel on the same rows, without the gather."""
    return _rope_call(
        x,
        None,
        rows,
        inverse=inverse,
        quant_dtype=None,
        name=name,
    )


@functools.partial(
    jax.jit,
    static_argnames=("eps", "inverse", "name"),
    donate_argnames=("x",),
)
def qnorm_rope(
    x: jax.Array,  # [num_tokens, num_heads, head_dim] | [num_tokens, head_dim]
    positions: jax.Array,  # [num_tokens] int
    cos_sin_cache: jax.Array,  # [max_position, rotary_dim] or lane-packed f32
    *,
    eps: float = 1e-6,
    inverse: bool = False,
    name: str = "qnorm_rope",
) -> jax.Array:
    """Per-head RMSNorm (no weight) fused with DeepSeek-V4 RoPE."""
    assert x.ndim == 3
    assert positions.ndim == 1 and positions.shape[0] == x.shape[0]
    assert cos_sin_cache.ndim == 2
    positions, cos_sin_cache = _kernel_cos_sin(positions, cos_sin_cache)

    num_tokens = x.shape[0]
    head_dim = x.shape[-1]
    rows_per_token = x.shape[1]
    rotary_dim = cos_sin_cache.shape[1]
    assert head_dim % LANE == 0
    assert rotary_dim % 2 == 0 and rotary_dim <= LANE
    tile_n = token_tile(num_tokens, cap=64)

    x_block_shape = (tile_n, rows_per_token, head_dim)
    kernel = functools.partial(
        _qnorm_rope_kernel,
        num_tiles=num_tokens // tile_n,
        tile_n=tile_n,
        x_block_shape=x_block_shape,
        rotary_dim=rotary_dim,
        eps=eps,
        inverse=inverse,
        in_dtype=x.dtype,
        cos_sin_dtype=cos_sin_cache.dtype,
    )

    kernel, prefetch, x_index, operands = _call_args(
        positions, x, cos_sin_cache, kernel
    )
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=prefetch,
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),  # x
            pl.BlockSpec(memory_space=pltpu.HBM),  # cos_sin_cache
        ),
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
    )

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid_spec=grid_spec,
        input_output_aliases={x_index: 0},  # x -> out
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=_vmem_limit(
                x_block_shape, x.dtype.itemsize, x.dtype.itemsize
            ),
            disable_bounds_checks=True,
        ),
        name=name,
    )(*operands)


@functools.partial(jax.jit, static_argnames=("inverse", "quant_dtype", "name"))
def rope_quant(
    x: jax.Array,  # [num_tokens, head_dim] | [num_tokens, num_heads, head_dim]
    positions: jax.Array,  # [num_tokens] int
    cos_sin_cache: jax.Array,  # [max_position, rotary_dim] or lane-packed f32
    *,
    inverse: bool = False,
    quant_dtype: jnp.dtype = jnp.float8_e4m3fn,
    name: str = "rope_quant",
) -> tuple[jax.Array, jax.Array]:
    """RoPE fused with per-row dynamic quantization of the rotated values.

    Same rotation as ``rope``, but the result is quantized to ``quant_dtype``
    inside the kernel.
    """
    return _rope_call(
        x,
        positions,
        cos_sin_cache,
        inverse=inverse,
        quant_dtype=quant_dtype,
        name=name,
    )
