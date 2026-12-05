# SPDX-License-Identifier: Apache-2.0
"""Store a prefill's owned MLA latents in this rank's DCP stripe and read the
batch's stripe pages back (SGLANG_TPU_DCP_GATHERED_PREFILL).

The gathered DCP prefill (``TpuPallasSparseMlaAttnBackend.
_forward_mla_dcp_gathered``) runs the unsharded sparse MLA step over an
unsharded copy of the batch's history. Each rank first stores the step's
latents it owns, exactly as ``sparse_mla_attention_dcp`` does, then reads the
pages of the whole stripe page table back; the backend puts the group's pages
together (``sglang_tpu.dcp_gathered_prefill``).

Adapted from the sparse MLA DCP stack of sglang-torchtpu (s/2243,
``store_sparse_mla_kv_dcp`` and ``build_sparse_mla_kv_store_gather_dcp_op``).
"""

import jax
import jax.numpy as jnp

from sglang_tpu.attention.pallas.mla_sparse import kv_cache_utils
from sglang_tpu.attention.pallas.mla_sparse_fused import (
    NOPE_DIM,
    ROPE_DIM,
    _split_specs,
)
from sglang_tpu.attention.pallas.page_gather import gather_pages


def store_sparse_mla_kv_dcp(
    new_kv_c: jax.Array,  # fp8[max_num_tokens, 512]
    new_k_pe: jax.Array,  # fp8[max_num_tokens, 64]
    cache_nope: jax.Array,  # u8[num_pages, page_size, 4, 128]; this rank's stripe
    cache_rope: jax.Array,  # u8[num_pages, page_size // 4, 4, 128]; this rank's stripe
    kv_lens: jax.Array,  # i32[max_num_seqs]; global, counts this step's tokens
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]; stripe pages
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]; [2] is the number of real requests
    dcp_rank: jax.Array,  # i32[1]
    *,
    dcp_size: int,
) -> tuple[jax.Array, jax.Array]:
    """The store of ``sparse_mla_attention_dcp`` on its own: the step's tokens
    this rank owns (``interleave_size == page_size``), at the (page, slot)
    its readers resolve. Padded rows past ``distribution[2]`` are not stored."""
    if new_kv_c.shape[-1] != NOPE_DIM or new_k_pe.shape[-1] != ROPE_DIM:
        raise ValueError(
            f"sparse MLA needs a {NOPE_DIM}-wide latent and a {ROPE_DIM}-wide rope, "
            f"got {new_kv_c.shape[-1]} and {new_k_pe.shape[-1]}."
        )
    num_pages, page_size = cache_nope.shape[:2]
    nope_spec, rope_spec = _split_specs(num_pages, page_size)
    active_cu_q_lens = jnp.minimum(cu_q_lens, cu_q_lens[distribution[2]])
    return kv_cache_utils.update_sparse_mla_kv_cache_dcp(
        cache_nope,
        cache_rope,
        new_kv_c,
        new_k_pe,
        kv_lens,
        page_indices,
        active_cu_q_lens,
        dcp_rank.reshape(()),
        nope_spec=nope_spec,
        rope_spec=rope_spec,
        dcp_size=dcp_size,
        interleave_size=page_size,
    )


def store_sparse_mla_kv_dcp_and_gather(
    new_kv_c: jax.Array,
    new_k_pe: jax.Array,
    cache_nope: jax.Array,
    cache_rope: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    dcp_rank: jax.Array,
    gather_page_ids: jax.Array,  # i32[G]; stripe pages to read back
    *,
    dcp_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``store_sparse_mla_kv_dcp``, then the updated stripes' pages
    ``gather_page_ids``: ``(nope_pages u8[G, ...], rope_pages u8[G, ...],
    cache_nope, cache_rope)``.

    One op owns the stripes' update and their read: a second op reading the
    donated stripes made XLA copy them whole (as for the index keys,
    ``store_index_keys_dcp_and_gather``)."""
    cache_nope, cache_rope = store_sparse_mla_kv_dcp(
        new_kv_c,
        new_k_pe,
        cache_nope,
        cache_rope,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        dcp_rank,
        dcp_size=dcp_size,
    )
    return (
        gather_pages(cache_nope, gather_page_ids),
        gather_pages(cache_rope, gather_page_ids),
        cache_nope,
        cache_rope,
    )
