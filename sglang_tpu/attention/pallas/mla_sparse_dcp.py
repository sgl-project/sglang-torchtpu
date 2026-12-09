# SPDX-License-Identifier: Apache-2.0
"""Sparse MLA attention with the cache write fused in, over a DCP-sharded cache.

The latent cache is page-striped over the DCP group with
``interleave_size == page_size``: global position ``p`` lives on rank
``(p // page_size) % dcp`` at local position
``(p // (page_size * dcp)) * page_size + p % page_size``. Every rank's page
table is the same (one physical page per ``page_size * dcp`` positions), so a
local position resolves through it exactly as an unsharded position would.
"""

import jax
import jax.numpy as jnp

from sglang_tpu.attention.pallas.mla_sparse import kv_cache_utils
from sglang_tpu.attention.pallas.mla_sparse.dcp_topk_compact_sc import (
    dcp_topk_compact_sc,
)
from sglang_tpu.attention.pallas.mla_sparse.dcp_topk_compact_sc import (
    supported as dcp_topk_compact_sc_supported,
)
from sglang_tpu.attention.pallas.mla_sparse.dcp_topk_compact_tc import (
    dcp_topk_compact_tc,
)
from sglang_tpu.attention.pallas.mla_sparse.dcp_topk_compact_tc import (
    supported as dcp_topk_compact_tc_supported,
)
from sglang_tpu.attention.pallas.mla_sparse.kernel import (
    DEFAULT_GATHER_AND_ATTENTION_CHUNK_SIZE,
    TENSORCORE_CACHE_LAYOUT,
    sparse_attention_owned_rows_dcp,
    sparse_ragged_paged_attention,
)
from sglang_tpu.attention.pallas.mla_sparse_fused import (
    NOPE_DIM,
    ROPE_DIM,
    _split_specs,
)
from sglang_tpu.envs import envs as tpu_envs

_MATMUL_COUNT_MAX_WIDTH = 4096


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
    topk_compact_backend: str | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Store the step's owned tokens, then attend this rank's share of the top-k.

    Each rank contains same new latents but only writes the positions it owns.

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
    chunk = min(gather_chunk_tokens, max(64, num_tokens))
    use_trimmed = 0 < owned_width < width and num_tokens % chunk == 0
    out_width = -(-width // owned_width) * owned_width if use_trimmed else width
    if topk_compact_backend is None:
        topk_compact_backend = tpu_envs.SGLANG_TPU_DCP_TOPK_COMPACT_BACKEND.get()
    topk_compact_backend = topk_compact_backend.lower()
    if topk_compact_backend not in ("tc", "sc"):
        raise ValueError(
            "SGLANG_TPU_DCP_TOPK_COMPACT_BACKEND must be 'tc' or 'sc', "
            f"got {topk_compact_backend!r}."
        )
    candidates = (
        (
            (dcp_topk_compact_sc_supported, dcp_topk_compact_sc),
            (dcp_topk_compact_tc_supported, dcp_topk_compact_tc),
        )
        if topk_compact_backend == "sc"
        else ((dcp_topk_compact_tc_supported, dcp_topk_compact_tc),)
    )
    selected_kernel = None
    for is_supported, kernel_fn in candidates:
        if is_supported(
            (num_tokens, width),
            page_size=page_size,
            dcp_size=dcp_size,
            group=group,
        ):
            selected_kernel = kernel_fn
            break
    if selected_kernel is not None:
        local, owns = selected_kernel(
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

    if use_trimmed:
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
            chunk=chunk,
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
