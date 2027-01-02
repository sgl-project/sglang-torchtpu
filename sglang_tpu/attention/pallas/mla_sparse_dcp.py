# SPDX-License-Identifier: Apache-2.0
"""Sparse MLA attention with the cache write fused in, over a DCP-sharded cache.

The latent cache is page-striped over the DCP group with
``interleave_size == page_size``: global position ``p`` lives on rank
``(p // page_size) % dcp`` at local position
``(p // (page_size * dcp)) * page_size + p % page_size``. Every rank's page
table is the same (one physical page per ``page_size * dcp`` positions), so a
local position resolves through it exactly as an unsharded position would.
"""

import functools
import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from sglang_tpu.attention.pallas.mla_sparse import kv_cache_utils
from sglang_tpu.attention.pallas.mla_sparse.dcp_topk_compact_tc import (
    dcp_topk_compact_tc,
    dcp_topk_compact_tc_supported,
)
from sglang_tpu.attention.pallas.mla_sparse.kernel import (
    DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE,
    TENSORCORE_CACHE_LAYOUT,
    sparse_attention_owned_rows_dcp,
    sparse_ragged_paged_attention,
)
from sglang_tpu.attention.pallas.mla_sparse.ragged import (
    CHUNK_ROWS,
    sparse_attention_ragged,
)
from sglang_tpu.attention.pallas.mla_sparse_fused import (
    NOPE_DIM,
    ROPE_DIM,
    _split_specs,
)

_MATMUL_COUNT_MAX_WIDTH = 4096
# Tokens per gather + attention launch of the owned-rows (trimmed) pass: each
# launch is one SparseCore gather and one MLA grid with a fixed cost, and its
# gather holds only owned_width rows per token.
_OWNED_ROWS_CHUNK_TOKENS = 256
_SC_SCAN_UNROLL = 8
# On narrow widths (W <= 256) with large batches (T > 64), TensorCore
# compact_left beats SparseCore because 8 shift stages stay cache-resident
# while SparseCore pays ceil(T / 32) short DMA waves. For all wider rows
# (W > 256) or decode batches (T <= 64), single-pass SparseCore compaction is
# 2-10x faster.
_SC_COMPACT_MIN_WIDTH = 256
_SC_COMPACT_SMALL_BATCH = 64


def _inclusive_count(flags: jax.Array) -> jax.Array:
    width = flags.shape[1]

    if width > _MATMUL_COUNT_MAX_WIDTH:  # Use XLA cumsum (slow path)
        return jnp.cumsum(flags, axis=1, dtype=jnp.int32)
    else:  # MXU cumsum (fast path)
        row = jax.lax.broadcasted_iota(jnp.int32, (width, width), 0)
        col = jax.lax.broadcasted_iota(jnp.int32, (width, width), 1)
        upper = (row <= col).astype(jnp.bfloat16)
        return jnp.dot(
            flags.astype(jnp.bfloat16), upper, preferred_element_type=jnp.float32
        ).astype(jnp.int32)


def compact_left(values: jax.Array, keep: jax.Array) -> jax.Array:
    """Stable compaction along axis 1. Iteratively moves each element left.
    bit in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    """
    values = jnp.where(keep, values, -1)
    shift = _inclusive_count(~keep)
    width = keep.shape[1]
    bit = 1
    while bit < width:
        moves = keep & ((shift & bit) != 0)

        def left(x, fill):
            pad = jnp.full(x.shape[:1] + (bit,) + x.shape[2:], fill, x.dtype)
            return jnp.concatenate([x[:, bit:], pad], axis=1)

        arrive = left(moves, False)
        stay = keep & ~moves
        values = jnp.where(
            arrive,
            left(values, -1),
            jnp.where(stay, values, -1),
        )
        shift = jnp.where(arrive, left(shift, 0), shift)
        keep = arrive | stay
        bit *= 2
    return values


def _get_sparse_core_info():
    try:
        return pltpu.get_tpu_info().sparse_core
    except Exception:
        return None


def _sc_pack_body(
    merged_hbm,  # i32[padded_b * width]
    out_hbm,  # i32[padded_b * width]
    rowbuf_vmem,  # i32[width + lanes]
    *,
    b: int,
    width: int,
    num_waves: int,
    lanes: int,
    num_cores: int,
    num_subcores: int,
):
    """SparseCore kernel: left-pack non-negative entries into a -1 prefix."""
    flat = lax.axis_index("core") * num_subcores + lax.axis_index("subcore")
    chunks = width // lanes

    def pipeline_step(merged_vmem, out_vmem):
        row = pl.program_id(0) * (num_cores * num_subcores) + flat

        def fill(i):
            rowbuf_vmem[pl.ds(i * lanes, lanes)] = jnp.full((lanes,), -1, jnp.int32)

        plsc.parallel_loop(0, chunks, unroll=4)(fill)

        def emit(i, woff):
            g = merged_vmem[pl.ds(i * lanes, lanes)]
            owned = g >= 0
            plsc.store_compressed(rowbuf_vmem.at[pl.ds(woff, lanes)], g, mask=owned)
            return woff + plsc.all_reduce_population_count(owned)[0]

        plsc.parallel_loop(
            0,
            jnp.where(row < b, chunks, 0),
            unroll=_SC_SCAN_UNROLL,
            carry=jnp.int32(0),
        )(emit)

        def copy_out(i):
            out_vmem[pl.ds(i * lanes, lanes)] = rowbuf_vmem[pl.ds(i * lanes, lanes)]

        plsc.parallel_loop(0, chunks, unroll=4)(copy_out)

    cores_per_chip = num_cores * num_subcores
    buf_count = 1 if num_waves == 1 else 2
    in_specs = (
        pl.BlockSpec(
            (width,),
            lambda w: (w * cores_per_chip + flat,),
            pipeline_mode=pl.Buffered(buf_count),
        ),
    )
    out_specs = pl.BlockSpec(
        (width,),
        lambda w: (w * cores_per_chip + flat,),
        pipeline_mode=pl.Buffered(buf_count),
    )
    pltpu.emit_pipeline(
        pipeline_step,
        grid=(num_waves,),
        in_specs=in_specs,
        out_specs=out_specs,
    )(merged_hbm, out_hbm)


def compact_left_sc(values: jax.Array, keep: jax.Array) -> jax.Array:
    """Stable left-compaction along axis 1 on SparseCore.

    Streams each row once through SparseCore using ``plsc.store_compressed``
    and ``plsc.all_reduce_population_count``, avoiding the ``[W, W]`` prefix
    matrix and ``ceil(log2(W))`` TensorCore shift passes of ``compact_left``.
    """
    merged = jnp.where(keep, values, -1).astype(jnp.int32)
    b, width = merged.shape
    sc = _get_sparse_core_info()
    if sc is None:
        raise NotImplementedError("SparseCore is not available")

    lanes = sc.num_lanes
    rows_per_wave = sc.num_cores * sc.num_subcores
    padded_width = ((width + lanes - 1) // lanes) * lanes
    num_waves = (b + rows_per_wave - 1) // rows_per_wave
    padded_b = num_waves * rows_per_wave

    if padded_b > b or padded_width > width:
        merged = jnp.pad(
            merged,
            ((0, padded_b - b), (0, padded_width - width)),
            constant_values=-1,
        )

    mesh = plsc.VectorSubcoreMesh(
        num_cores=sc.num_cores,
        num_subcores=sc.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    out = pl.kernel(
        functools.partial(
            _sc_pack_body,
            b=b,
            width=padded_width,
            num_waves=num_waves,
            lanes=lanes,
            num_cores=sc.num_cores,
            num_subcores=sc.num_subcores,
        ),
        out_type=jax.ShapeDtypeStruct((padded_b * padded_width,), jnp.int32),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True, needs_layout_passes=False
        ),
        scratch_types=(pltpu.VMEM((padded_width + lanes,), jnp.int32),),
        mesh=mesh,
        name=f"sc_pack_owned_b{b}_w{padded_width}",
    )(merged.reshape(-1))
    return out.reshape(padded_b, padded_width)[:b, :width]


def localize_topk(
    topk_indices: jax.Array,  # i32[T, K], global positions, -1 padded at the tail
    dcp_rank: jax.Array,  # i32 scalar
    *,
    dcp_size: int,
    interleave_size: int,
) -> tuple[jax.Array, jax.Array]:
    """This rank's share of every row, in local positions.

    Return:
        packed: i32[T, K]
        owns: bool[T]
    """
    if interleave_size & (interleave_size - 1) == 0:
        interleave_shift = interleave_size.bit_length() - 1
        chunk = topk_indices >> interleave_shift
        offset = topk_indices & (interleave_size - 1)
    else:
        chunk = topk_indices // interleave_size
        offset = topk_indices % interleave_size

    if dcp_size & (dcp_size - 1) == 0:
        dcp_shift = dcp_size.bit_length() - 1
        owned = (topk_indices >= 0) & ((chunk & (dcp_size - 1)) == dcp_rank)
        local_chunk = chunk >> dcp_shift
    else:
        owned = (topk_indices >= 0) & (chunk % dcp_size == dcp_rank)
        local_chunk = chunk // dcp_size

    local = local_chunk * interleave_size + offset
    num_rows, width = topk_indices.shape
    if _get_sparse_core_info() is not None and (
        width > _SC_COMPACT_MIN_WIDTH or num_rows <= _SC_COMPACT_SMALL_BATCH
    ):
        packed = compact_left_sc(local, owned)
        return packed, packed[:, 0] >= 0
    packed = compact_left(local, owned)
    return packed, jnp.any(owned, axis=1)


def sparse_mla_attention_dcp(
    ql_nope: jax.Array,  # bf16[max_num_tokens, dcp * local heads, 512]
    q_pe: jax.Array,  # bf16[max_num_tokens, dcp * local heads, 64]
    new_kv_c: jax.Array,  # fp8[max_num_tokens, 512]
    new_k_pe: jax.Array,  # fp8[max_num_tokens, 64]
    cache_nope: jax.Array,  # u8[num_pages, page_size, 4, 128], this rank's stripe
    cache_rope: jax.Array,  # u8[num_pages, page_size // 4, 4, 128], or a placeholder
    kv_lens: jax.Array,  # i32[max_num_seqs]; global, counts this step's tokens
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq], stripe pages
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]; [2] is the number of real requests
    topk_indices: jax.Array,  # i32[max_num_tokens, K], global positions
    dcp_rank: jax.Array,  # i32[1]
    *,
    sm_scale: float,
    k_scale: float,
    dcp_size: int,
    gather_chunk_tokens: int = DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE,
    zero_rope: bool = False,
    kpool: int = 1,
    owned_width: int = 0,
    rows_local: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Store the step's owned tokens, then attend this rank's share of the top-k.

    Each rank contains same new latents but only writes the positions it owns.
    With ``rows_local``, ``topk_indices`` are already this rank's rows in local
    positions, left-packed (``kpool_cut_rows_local``).

    Returns ``(output, lse, cache_nope, cache_rope)``: the partial output
    ``[max_num_tokens, heads, 512]``, its natural-log LSE ``f32[max_num_tokens,
    heads]`` (``-inf`` on rows this rank owns none of), and the two buffers.
    """
    if new_kv_c.shape[-1] != NOPE_DIM or new_k_pe.shape[-1] != ROPE_DIM:
        raise ValueError(
            f"sparse MLA needs a {NOPE_DIM}-wide latent and a {ROPE_DIM}-wide rope, "
            f"got {new_kv_c.shape[-1]} and {new_k_pe.shape[-1]}."
        )
    num_pages, page_size = cache_nope.shape[:2]
    rank = dcp_rank.reshape(())
    nope_spec, rope_spec = _split_specs(num_pages, page_size)
    active_cu_q_lens = jnp.minimum(cu_q_lens, cu_q_lens[distribution[2]])

    cache_nope, cache_rope = kv_cache_utils.update_sparse_mla_kv_cache_dcp(
        cache_nope,
        cache_rope,
        new_kv_c,
        new_k_pe,
        kv_lens,
        page_indices,
        active_cu_q_lens,
        rank,
        nope_spec=nope_spec,
        rope_spec=rope_spec,
        dcp_size=dcp_size,
        interleave_size=page_size,
        write_rope=not zero_rope,
    )

    num_tokens, width = topk_indices.shape
    group = max(kpool, 1)
    # Cap at CHUNK_ROWS (single SparseCore gather + bucketed attention launch,
    # covering decode/MTP-3 up to bs=16). Above one chunk, multi-chunk ragged
    # launch overhead exceeds the trimmed per-query path.
    use_ragged = num_tokens <= CHUNK_ROWS and width % 128 == 0
    chunk = math.gcd(gather_chunk_tokens, num_tokens)
    use_trimmed = (
        not use_ragged
        and 0 < owned_width < width
        and chunk > 0
        and num_tokens % chunk == 0
    )
    out_width = -(-width // owned_width) * owned_width if use_trimmed else width
    if rows_local:
        if out_width != width:
            raise ValueError(
                f"local rows are {width} wide, the owned-rows pass takes {out_width}"
            )
        local, owns = topk_indices, topk_indices[:, 0] >= 0
    elif dcp_topk_compact_tc_supported(
        (num_tokens, width),
        page_size=page_size,
        dcp_size=dcp_size,
        group=group,
    ):
        local, owns = dcp_topk_compact_tc(
            topk_indices,
            dcp_rank,
            page_size=page_size,
            dcp_size=dcp_size,
            group=group,
            out_width=out_width,
        )
    else:
        local, owns = localize_topk(
            topk_indices, rank, dcp_size=dcp_size, interleave_size=page_size
        )
        if out_width > width:
            local = jnp.pad(local, ((0, 0), (0, out_width - width)), constant_values=-1)

    if use_ragged:
        out, lse = sparse_attention_ragged(
            jnp.concatenate([ql_nope, q_pe], axis=-1),
            cache_nope,
            cache_rope,
            local,
            page_indices,
            cu_q_lens,
            distribution,
            sm_scale=sm_scale,
            k_scale=k_scale,
            block=128,
            dcp_size=dcp_size,
            gather_rope=not zero_rope,
        )
    elif use_trimmed:
        out, lse = sparse_attention_owned_rows_dcp(
            ql_nope,
            q_pe,
            cache_nope,
            cache_rope,
            local,
            page_indices,
            cu_q_lens,
            distribution,
            sm_scale=sm_scale,
            k_scale=k_scale,
            width=owned_width,
            chunk=math.gcd(_OWNED_ROWS_CHUNK_TOKENS, num_tokens),
            gather_rope=not zero_rope,
        )
    else:
        local = local.at[:, 0].set(jnp.where(owns, local[:, 0], 0))
        out, lse = sparse_ragged_paged_attention(
            jnp.concatenate([ql_nope, q_pe], axis=-1),
            cache_nope,
            cache_rope,
            local,
            page_indices,
            cu_q_lens,
            distribution,
            sm_scale=sm_scale,
            k_scale=k_scale,
            cache_layout=TENSORCORE_CACHE_LAYOUT,
            gather_and_attention_chunk_size=chunk,
            gather_rope=not zero_rope,
            return_lse=True,
        )
    lse = jnp.where(owns[:, None], lse, -jnp.inf)
    return out[..., :NOPE_DIM], lse, cache_nope, cache_rope
