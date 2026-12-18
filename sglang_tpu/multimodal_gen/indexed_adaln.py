# SPDX-License-Identifier: Apache-2.0
"""Reusable Pallas TPU ops for small-table indexed AdaLN modulation.

Replaces unfused ``table.index_select(0, indices)`` gathers in multi-modality
packed DiTs (MiniMax-H3, LTX-2, etc.) with fused Pallas ops:

- ``indexed_scale_shift``: ``(x * (1 + scale[idx]) + shift[idx]).to(dtype)``
- ``indexed_gate``: ``(x + gate[idx] * other).to(dtype)``
- ``rmsnorm_indexed_scale_shift``: ``RMSNorm(x)`` + ``indexed_scale_shift``
  in one HBM pass.

Each kernel precomputes per-row-tile uniformity in SMEM via
``PrefetchScalarGridSpec``: uniform tiles (>99% of a packed sequence) load one
table row via scalar VMEM indexing in O(1) independent of table size ``K``;
mixed modality-boundary tiles select exact rows with ``jnp.where`` over ``K``.
"""

# NOTE: no `from __future__ import annotations` here: torch_tpu's
# _infer_static_argnums checks `annotation is jax.Array`, which requires
# evaluated annotations on functions passed to cpu_export_jax_op.

import functools
import threading

import torch

# VREG / Mosaic tile geometry.
SUBLANES = 8
LANES = 128
BLOCK_ROWS = 128
MAX_BLOCK_COLS = 1024

# Eligibility bounds (VMEM / SMEM caps; VMEM_LIMIT_BYTES fits 32 MiB+ TPUs).
MAX_TABLE_ENTRIES = 64
MAX_SMEM_TOKENS = 131072
VMEM_LIMIT_BYTES = 32 * 1024 * 1024
# Pallas keeps two buffers of every block in VMEM, the constant-index tables too.
PIPELINE_BUFFERS = 2
# Half of VMEM_LIMIT_BYTES: Mosaic needs the rest for the f32 slab temporaries.
VMEM_BUDGET_BYTES = VMEM_LIMIT_BYTES // 2

_OPS = None
_OPS_LOCK = threading.Lock()


def _round_up(value: int, align: int) -> int:
    return -(-value // align) * align


def _choose_block_rows(rows: int) -> int:
    return min(BLOCK_ROWS, max(SUBLANES, _round_up(rows, SUBLANES)))


def _choose_block_cols(width_pad: int) -> int:
    """Largest multiple of 128 <= MAX_BLOCK_COLS dividing ``width_pad``."""
    max_lanes = min(width_pad, MAX_BLOCK_COLS) // LANES
    for mult in range(max_lanes, 0, -1):
        cols = mult * LANES
        if width_pad % cols == 0:
            return cols
    return LANES


def _fits_vmem(
    rows: int,
    width: int,
    *,
    row_blocks: int,
    num_tables: int,
    num_entries: int,
    table_dtype: torch.dtype,
    extra_bytes: int = 0,
) -> bool:
    """Whether one grid step's pipelined blocks fit ``VMEM_BUDGET_BYTES``.

    Args:
        rows: rows of ``x`` (tokens).
        width: last dim of ``x`` (hidden size, before lane padding).
        row_blocks: bf16 ``[block_rows, width_pad]`` blocks per step, inputs
            and output.
        num_tables: ``[K, 8, width_pad]`` table blocks.
        num_entries: table rows ``K``.
        table_dtype: dtype of the tables (bf16 or fp32).
        extra_bytes: bytes of any other block (the RMSNorm weight).
    """
    width_pad = _round_up(width, LANES)
    block_rows = _choose_block_rows(rows)
    step_bytes = (
        row_blocks * block_rows * width_pad * 2
        + num_tables * num_entries * SUBLANES * width_pad * table_dtype.itemsize
        + extra_bytes
    )
    return PIPELINE_BUFFERS * step_bytes <= VMEM_BUDGET_BYTES


def _prepare_tile_indices(indices, block_rows: int, rows_pad: int):
    """Pad indices to ``rows_pad`` and compute per-tile uniform class ids."""
    import jax.numpy as jnp

    idx = indices.astype(jnp.int32)
    rows = idx.shape[0]
    if rows_pad > rows:
        idx = jnp.pad(idx, (0, rows_pad - rows), mode="edge")
    num_tiles = rows_pad // block_rows
    tiled = idx.reshape(num_tiles, block_rows)
    tile_min = jnp.min(tiled, axis=1)
    tile_max = jnp.max(tiled, axis=1)
    tile_uniform = jnp.where(tile_min == tile_max, tile_min, jnp.int32(-1))
    return tile_uniform, idx


def _broadcast_table(table, width_pad: int):
    """Pad last dim to ``width_pad`` and expand to ``[K, 8, width_pad]``.

    The leading dim ``K`` sits outside Mosaic's ``(8, 128)`` VMEM tiling, so
    scalar indexing ``table_ref.at[u]`` on uniform tiles is O(1) and legal for
    any dynamic ``u``.
    """
    import jax.numpy as jnp

    width = table.shape[-1]
    if width_pad > width:
        table = jnp.pad(table, ((0, 0), (0, width_pad - width)))
    return jnp.broadcast_to(table[:, None, :], (table.shape[0], SUBLANES, width_pad))


def _pad_2d(tensor, rows_pad: int, width_pad: int):
    import jax.numpy as jnp

    rows, width = tensor.shape
    if rows_pad == rows and width_pad == width:
        return tensor
    return jnp.pad(tensor, ((0, rows_pad - rows), (0, width_pad - width)))


def _load_tile_idx_vreg(idx_ref, tile_row: int, block_rows: int):
    """Materialize ``[block_rows, 128]`` int32 row indices on a mixed tile."""
    import jax.numpy as jnp
    from jax import lax

    row_iota = lax.broadcasted_iota(jnp.int32, (block_rows, LANES), 0)
    base = tile_row * block_rows

    def fill_row(r, acc):
        return jnp.where(row_iota == r, idx_ref[base + r], acc)

    return lax.fori_loop(
        0, block_rows, fill_row, jnp.zeros((block_rows, LANES), jnp.int32)
    )


def _select_slab(table_ref, idx_tile, col_offset: int, num_entries: int):
    """Gather a ``[block_rows, 128]`` f32 slab for a mixed tile via ``where``."""
    import jax.numpy as jnp
    from jax.experimental import pallas as pl

    cols = pl.ds(col_offset, LANES)
    val = jnp.broadcast_to(
        table_ref.at[num_entries - 1][:, cols][:1, :].astype(jnp.float32),
        idx_tile.shape,
    )
    for k in range(num_entries - 2, -1, -1):
        row_k = jnp.broadcast_to(
            table_ref.at[k][:, cols][:1, :].astype(jnp.float32),
            idx_tile.shape,
        )
        val = jnp.where(idx_tile == k, row_k, val)
    return val


def _apply_scale_shift_math(x_f32, one_plus_scale_f32, shift_f32, *, bf16_table: bool):
    """Exact PyTorch/CUDA rounding semantics for ``x * (1 + scale) + shift``.

    ``one_plus_scale_f32`` already carries ``(1 + scale)`` rounded to bf16 when
    ``bf16_table=True``, matching eager PyTorch bf16 and Triton CUDA kernels.
    """
    import jax.numpy as jnp

    if bf16_table:
        scaled = (x_f32 * one_plus_scale_f32).astype(jnp.bfloat16).astype(jnp.float32)
        return (scaled + shift_f32).astype(jnp.bfloat16)
    return (x_f32 * one_plus_scale_f32 + shift_f32).astype(jnp.bfloat16)


def _apply_gate_math(x_f32, gate_f32, other_f32, *, bf16_table: bool):
    """Exact PyTorch/CUDA rounding semantics for ``x + gate * other``."""
    import jax.numpy as jnp

    if bf16_table:
        prod = (gate_f32 * other_f32).astype(jnp.bfloat16).astype(jnp.float32)
        return (x_f32 + prod).astype(jnp.bfloat16)
    return (x_f32 + gate_f32 * other_f32).astype(jnp.bfloat16)


def _scale_shift_kernel(
    tile_idx_ref,
    idx_ref,
    x_ref,
    shift_ref,
    one_plus_scale_ref,
    out_ref,
    *,
    num_entries: int,
    bf16_table: bool,
    slab_cols: int,
):
    import jax.numpy as jnp
    from jax.experimental import pallas as pl

    i = pl.program_id(0)
    u = tile_idx_ref[i]
    block_rows, width_pad = x_ref.shape

    @pl.when(u >= 0)
    def _uniform():
        safe_u = jnp.maximum(u, jnp.int32(0))
        for col in range(0, width_pad, slab_cols):
            cs = pl.ds(col, slab_cols)
            x = x_ref[:, cs].astype(jnp.float32)
            shift = jnp.broadcast_to(
                shift_ref.at[safe_u][:, cs][:1, :].astype(jnp.float32), x.shape
            )
            one_plus_scale = jnp.broadcast_to(
                one_plus_scale_ref.at[safe_u][:, cs][:1, :].astype(jnp.float32),
                x.shape,
            )
            out_ref[:, cs] = _apply_scale_shift_math(
                x, one_plus_scale, shift, bf16_table=bf16_table
            )

    @pl.when(u < 0)
    def _mixed():
        idx_tile = _load_tile_idx_vreg(idx_ref, i, block_rows)
        for col in range(0, width_pad, LANES):
            cs = pl.ds(col, LANES)
            x = x_ref[:, cs].astype(jnp.float32)
            shift = _select_slab(shift_ref, idx_tile, col, num_entries)
            one_plus_scale = _select_slab(
                one_plus_scale_ref, idx_tile, col, num_entries
            )
            out_ref[:, cs] = _apply_scale_shift_math(
                x, one_plus_scale, shift, bf16_table=bf16_table
            )


def _gate_kernel(
    tile_idx_ref,
    idx_ref,
    x_ref,
    other_ref,
    gate_ref,
    out_ref,
    *,
    num_entries: int,
    bf16_table: bool,
    slab_cols: int,
):
    import jax.numpy as jnp
    from jax.experimental import pallas as pl

    i = pl.program_id(0)
    u = tile_idx_ref[i]
    block_rows, width_pad = x_ref.shape

    @pl.when(u >= 0)
    def _uniform():
        safe_u = jnp.maximum(u, jnp.int32(0))
        for col in range(0, width_pad, slab_cols):
            cs = pl.ds(col, slab_cols)
            x = x_ref[:, cs].astype(jnp.float32)
            other = other_ref[:, cs].astype(jnp.float32)
            gate = jnp.broadcast_to(
                gate_ref.at[safe_u][:, cs][:1, :].astype(jnp.float32), x.shape
            )
            out_ref[:, cs] = _apply_gate_math(x, gate, other, bf16_table=bf16_table)

    @pl.when(u < 0)
    def _mixed():
        idx_tile = _load_tile_idx_vreg(idx_ref, i, block_rows)
        for col in range(0, width_pad, LANES):
            cs = pl.ds(col, LANES)
            x = x_ref[:, cs].astype(jnp.float32)
            other = other_ref[:, cs].astype(jnp.float32)
            gate = _select_slab(gate_ref, idx_tile, col, num_entries)
            out_ref[:, cs] = _apply_gate_math(x, gate, other, bf16_table=bf16_table)


def _rmsnorm_scale_shift_kernel(
    tile_idx_ref,
    idx_ref,
    x_ref,
    weight_ref,
    shift_ref,
    one_plus_scale_ref,
    out_ref,
    *,
    hidden_size: int,
    eps: float,
    num_entries: int,
    bf16_table: bool,
    slab_cols: int,
):
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl

    i = pl.program_id(0)
    u = tile_idx_ref[i]
    block_rows, width_pad = x_ref.shape

    # Pass 1: accumulate per-row sum of squares in native [block_rows, 128]
    # lanes so only a single cross-lane reduction runs per tile. Padded tail
    # lanes past hidden_size are zero in x_ref, so dividing by hidden_size
    # matches unpadded RMSNorm exactly.
    sum_sq_lanes = jnp.zeros((block_rows, LANES), dtype=jnp.float32)
    for col in range(0, width_pad, LANES):
        cs = pl.ds(col, LANES)
        xv = x_ref[:, cs].astype(jnp.float32)
        sum_sq_lanes = sum_sq_lanes + xv * xv
    sum_sq = jnp.sum(sum_sq_lanes, axis=-1, keepdims=True)
    rstd_lane = jnp.broadcast_to(
        jax.lax.rsqrt(sum_sq * (1.0 / hidden_size) + eps),
        (block_rows, LANES),
    )

    # Pass 2: normalize (rounded to bf16 as nn.RMSNorm does) + indexed scale/shift.
    @pl.when(u >= 0)
    def _uniform():
        safe_u = jnp.maximum(u, jnp.int32(0))
        rstd_slab = jnp.broadcast_to(
            jax.lax.rsqrt(sum_sq * (1.0 / hidden_size) + eps),
            (block_rows, slab_cols),
        )
        for col in range(0, width_pad, slab_cols):
            cs = pl.ds(col, slab_cols)
            xv = x_ref[:, cs].astype(jnp.float32)
            wv = jnp.broadcast_to(
                weight_ref[:, cs][:1, :].astype(jnp.float32), xv.shape
            )
            normed = (xv * rstd_slab * wv).astype(jnp.bfloat16).astype(jnp.float32)
            shift = jnp.broadcast_to(
                shift_ref.at[safe_u][:, cs][:1, :].astype(jnp.float32), xv.shape
            )
            one_plus_scale = jnp.broadcast_to(
                one_plus_scale_ref.at[safe_u][:, cs][:1, :].astype(jnp.float32),
                xv.shape,
            )
            out_ref[:, cs] = _apply_scale_shift_math(
                normed, one_plus_scale, shift, bf16_table=bf16_table
            )

    @pl.when(u < 0)
    def _mixed():
        idx_tile = _load_tile_idx_vreg(idx_ref, i, block_rows)
        for col in range(0, width_pad, LANES):
            cs = pl.ds(col, LANES)
            xv = x_ref[:, cs].astype(jnp.float32)
            wv = jnp.broadcast_to(
                weight_ref[:, cs][:1, :].astype(jnp.float32), xv.shape
            )
            normed = (xv * rstd_lane * wv).astype(jnp.bfloat16).astype(jnp.float32)
            shift = _select_slab(shift_ref, idx_tile, col, num_entries)
            one_plus_scale = _select_slab(
                one_plus_scale_ref, idx_tile, col, num_entries
            )
            out_ref[:, cs] = _apply_scale_shift_math(
                normed, one_plus_scale, shift, bf16_table=bf16_table
            )


def _indexed_scale_shift_jax(x, shift, scale, indices, *, interpret: bool = False):
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    rows, width = x.shape
    num_entries = shift.shape[0]
    bf16_table = shift.dtype == jnp.bfloat16
    block_rows = _choose_block_rows(rows)
    rows_pad = _round_up(rows, block_rows)
    width_pad = _round_up(width, LANES)
    slab_cols = _choose_block_cols(width_pad)

    x_p = _pad_2d(x, rows_pad, width_pad)
    if bf16_table:
        one_plus_scale = (jnp.float32(1.0) + scale.astype(jnp.float32)).astype(
            jnp.bfloat16
        )
    else:
        one_plus_scale = jnp.float32(1.0) + scale.astype(jnp.float32)
    shift_t = _broadcast_table(shift, width_pad)
    scale_t = _broadcast_table(one_plus_scale, width_pad)
    tile_uniform, idx_pad = _prepare_tile_indices(indices, block_rows, rows_pad)

    num_row_tiles = rows_pad // block_rows
    # Full-row contiguous DMAs avoid strided HBM reads while inner slab loops
    # keep VREG pressure low.
    x_spec = pl.BlockSpec((block_rows, width_pad), lambda i, _tu, _idx: (i, 0))
    table_spec = pl.BlockSpec(
        (num_entries, SUBLANES, width_pad), lambda i, _tu, _idx: (0, 0, 0)
    )
    out = pl.pallas_call(
        functools.partial(
            _scale_shift_kernel,
            num_entries=num_entries,
            bf16_table=bf16_table,
            slab_cols=slab_cols,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(num_row_tiles,),
            in_specs=[x_spec, table_spec, table_spec],
            out_specs=x_spec,
        ),
        out_shape=jax.ShapeDtypeStruct(x_p.shape, jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=VMEM_LIMIT_BYTES,
        ),
        interpret=interpret,
        name="sglang_tpu_indexed_adaln_scale_shift",
    )(tile_uniform, idx_pad, x_p, shift_t, scale_t)
    return out[:rows, :width]


def _indexed_gate_jax(x, gate, other, indices, *, interpret: bool = False):
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    rows, width = x.shape
    num_entries = gate.shape[0]
    bf16_table = gate.dtype == jnp.bfloat16
    block_rows = _choose_block_rows(rows)
    rows_pad = _round_up(rows, block_rows)
    width_pad = _round_up(width, LANES)
    slab_cols = _choose_block_cols(width_pad)

    x_p = _pad_2d(x, rows_pad, width_pad)
    other_p = _pad_2d(other, rows_pad, width_pad)
    gate_t = _broadcast_table(gate, width_pad)
    tile_uniform, idx_pad = _prepare_tile_indices(indices, block_rows, rows_pad)

    num_row_tiles = rows_pad // block_rows
    x_spec = pl.BlockSpec((block_rows, width_pad), lambda i, _tu, _idx: (i, 0))
    table_spec = pl.BlockSpec(
        (num_entries, SUBLANES, width_pad), lambda i, _tu, _idx: (0, 0, 0)
    )
    out = pl.pallas_call(
        functools.partial(
            _gate_kernel,
            num_entries=num_entries,
            bf16_table=bf16_table,
            slab_cols=slab_cols,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(num_row_tiles,),
            in_specs=[x_spec, x_spec, table_spec],
            out_specs=x_spec,
        ),
        out_shape=jax.ShapeDtypeStruct(x_p.shape, jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=VMEM_LIMIT_BYTES,
        ),
        interpret=interpret,
        name="sglang_tpu_indexed_adaln_gate",
    )(tile_uniform, idx_pad, x_p, other_p, gate_t)
    return out[:rows, :width]


def _rmsnorm_indexed_scale_shift_jax(
    x, weight, shift, scale, indices, eps: float, *, interpret: bool = False
):
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    rows, width = x.shape
    num_entries = shift.shape[0]
    bf16_table = shift.dtype == jnp.bfloat16
    block_rows = _choose_block_rows(rows)
    rows_pad = _round_up(rows, block_rows)
    width_pad = _round_up(width, LANES)
    slab_cols = _choose_block_cols(width_pad)

    x_p = _pad_2d(x, rows_pad, width_pad)
    w = weight.astype(jnp.float32)
    if width_pad > width:
        w = jnp.pad(w, (0, width_pad - width))
    w_t = jnp.broadcast_to(w[None, :], (SUBLANES, width_pad))

    if bf16_table:
        one_plus_scale = (jnp.float32(1.0) + scale.astype(jnp.float32)).astype(
            jnp.bfloat16
        )
    else:
        one_plus_scale = jnp.float32(1.0) + scale.astype(jnp.float32)
    shift_t = _broadcast_table(shift, width_pad)
    scale_t = _broadcast_table(one_plus_scale, width_pad)
    tile_uniform, idx_pad = _prepare_tile_indices(indices, block_rows, rows_pad)

    num_row_tiles = rows_pad // block_rows
    x_spec = pl.BlockSpec((block_rows, width_pad), lambda i, _tu, _idx: (i, 0))
    w_spec = pl.BlockSpec((SUBLANES, width_pad), lambda i, _tu, _idx: (0, 0))
    table_spec = pl.BlockSpec(
        (num_entries, SUBLANES, width_pad), lambda i, _tu, _idx: (0, 0, 0)
    )
    out = pl.pallas_call(
        functools.partial(
            _rmsnorm_scale_shift_kernel,
            hidden_size=width,
            eps=eps,
            num_entries=num_entries,
            bf16_table=bf16_table,
            slab_cols=slab_cols,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(num_row_tiles,),
            in_specs=[x_spec, w_spec, table_spec, table_spec],
            out_specs=x_spec,
        ),
        out_shape=jax.ShapeDtypeStruct(x_p.shape, jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=VMEM_LIMIT_BYTES,
        ),
        interpret=interpret,
        name="sglang_tpu_rmsnorm_indexed_adaln_scale_shift",
    )(tile_uniform, idx_pad, x_p, w_t, shift_t, scale_t)
    return out[:rows, :width]


def ensure_ops():
    """Register the custom ops; call at install time, outside torch.compile."""
    global _OPS
    if _OPS is not None:
        return _OPS
    with _OPS_LOCK:
        if _OPS is None:
            import jax

            from sglang_tpu.pallas_jax_op import cpu_export_jax_op

            def scale_shift_fn(
                x: jax.Array,
                shift: jax.Array,
                scale: jax.Array,
                indices: jax.Array,
            ) -> jax.Array:
                return _indexed_scale_shift_jax(x, shift, scale, indices)

            def scale_shift_fake(x, shift, scale, indices):
                return x.new_empty(x.shape, dtype=torch.bfloat16)

            def gate_fn(
                x: jax.Array,
                gate: jax.Array,
                other: jax.Array,
                indices: jax.Array,
            ) -> jax.Array:
                return _indexed_gate_jax(x, gate, other, indices)

            def gate_fake(x, gate, other, indices):
                return x.new_empty(x.shape, dtype=torch.bfloat16)

            def rmsnorm_scale_shift_fn(
                x: jax.Array,
                weight: jax.Array,
                shift: jax.Array,
                scale: jax.Array,
                indices: jax.Array,
                eps: float,
            ) -> jax.Array:
                return _rmsnorm_indexed_scale_shift_jax(
                    x, weight, shift, scale, indices, eps
                )

            def rmsnorm_scale_shift_fake(x, weight, shift, scale, indices, eps):
                return x.new_empty(x.shape, dtype=torch.bfloat16)

            scale_shift_op = cpu_export_jax_op(
                "sglang_tpu_pallas::indexed_adaln_scale_shift", scale_shift_fn
            )
            scale_shift_op.register_fake(scale_shift_fake)

            gate_op = cpu_export_jax_op(
                "sglang_tpu_pallas::indexed_adaln_gate", gate_fn
            )
            gate_op.register_fake(gate_fake)

            rmsnorm_op = cpu_export_jax_op(
                "sglang_tpu_pallas::rmsnorm_indexed_adaln_scale_shift",
                rmsnorm_scale_shift_fn,
            )
            rmsnorm_op.register_fake(rmsnorm_scale_shift_fake)

            _OPS = (scale_shift_op, gate_op, rmsnorm_op)
    return _OPS


def _registered_ops():
    # Registering inside a torch.compile trace breaks the compile.
    assert _OPS is not None, (
        "indexed_adaln ops are not registered: call indexed_adaln.ensure_ops() "
        "at install time, outside torch.compile"
    )
    return _OPS


def can_use_indexed_scale_shift(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    *,
    dtype: torch.dtype,
) -> bool:
    return (
        x.device.type == "tpu"
        and x.dim() == 2
        and shift.dim() == 2
        and scale.dim() == 2
        and indices.dim() == 1
        and x.shape[0] == indices.shape[0]
        and x.shape[0] > 0
        and x.shape[0] <= MAX_SMEM_TOKENS
        and x.shape[1] == shift.shape[1] == scale.shape[1]
        and x.shape[1] > 0
        and shift.shape[0] == scale.shape[0]
        and 1 <= shift.shape[0] <= MAX_TABLE_ENTRIES
        and x.dtype == torch.bfloat16
        and dtype == torch.bfloat16
        and shift.dtype == scale.dtype
        and shift.dtype in (torch.bfloat16, torch.float32)
        and indices.dtype in (torch.int32, torch.int64)
        # x and out; shift and 1 + scale
        and _fits_vmem(
            x.shape[0],
            x.shape[1],
            row_blocks=2,
            num_tables=2,
            num_entries=shift.shape[0],
            table_dtype=shift.dtype,
        )
    )


def can_use_indexed_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    indices: torch.Tensor,
    *,
    dtype: torch.dtype,
) -> bool:
    return (
        x.device.type == "tpu"
        and x.dim() == 2
        and other.dim() == 2
        and gate.dim() == 2
        and indices.dim() == 1
        and x.shape == other.shape
        and x.shape[0] == indices.shape[0]
        and x.shape[0] > 0
        and x.shape[0] <= MAX_SMEM_TOKENS
        and x.shape[1] == gate.shape[1]
        and x.shape[1] > 0
        and 1 <= gate.shape[0] <= MAX_TABLE_ENTRIES
        and x.dtype == torch.bfloat16
        and other.dtype == torch.bfloat16
        and dtype == torch.bfloat16
        and gate.dtype in (torch.bfloat16, torch.float32)
        and indices.dtype in (torch.int32, torch.int64)
        # x, other and out; gate
        and _fits_vmem(
            x.shape[0],
            x.shape[1],
            row_blocks=3,
            num_tables=1,
            num_entries=gate.shape[0],
            table_dtype=gate.dtype,
        )
    )


def can_use_rmsnorm_indexed_scale_shift(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    *,
    eps: float | None,
    dtype: torch.dtype,
) -> bool:
    if weight is None or eps is None:
        return False
    if not can_use_indexed_scale_shift(x, shift, scale, indices, dtype=dtype):
        return False
    return (
        weight.dim() == 1
        and weight.shape[0] == x.shape[1]
        and weight.dtype in (torch.bfloat16, torch.float32)
        # scale/shift blocks plus the f32 [8, width_pad] weight
        and _fits_vmem(
            x.shape[0],
            x.shape[1],
            row_blocks=2,
            num_tables=2,
            num_entries=shift.shape[0],
            table_dtype=shift.dtype,
            extra_bytes=SUBLANES * _round_up(x.shape[1], LANES) * 4,
        )
    )


def indexed_scale_shift(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    scale_shift_op, _, _ = _registered_ops()
    return scale_shift_op(
        x.contiguous(),
        shift.contiguous(),
        scale.contiguous(),
        indices.to(torch.int32).contiguous(),
    )


def indexed_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    _, gate_op, _ = _registered_ops()
    return gate_op(
        x.contiguous(),
        gate.contiguous(),
        other.contiguous(),
        indices.to(torch.int32).contiguous(),
    )


def rmsnorm_indexed_scale_shift(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    _, _, rmsnorm_op = _registered_ops()
    return rmsnorm_op(
        x.contiguous(),
        weight.contiguous(),
        shift.contiguous(),
        scale.contiguous(),
        indices.to(torch.int32).contiguous(),
        float(eps),
    )
