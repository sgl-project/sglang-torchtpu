# SPDX-License-Identifier: Apache-2.0
"""Gathered sparse MLA prefill under DCP (SGLANG_TPU_DCP_GATHERED_PREFILL).

Host side of ``attention/pallas/mla_sparse_dcp_gather.py`` for
``TpuPallasSparseMlaAttnBackend``. Instead of #2350's per-layer query
all-gather and partial-output merge, an extend forward

1. stores the latents of this chunk each rank owns into its stripe and reads
   the pages of the whole stripe page table back
   (``sparse_mla_kv_store_gather_dcp``),
2. puts the group's pages together into an unsharded cache
   (``assemble_dense_pages``: the zero-padded all-reduce, or with
   SGLANG_TPU_DCP_PREFILL_ALL_GATHER the DCP-group DMA all-gather), and
3. runs the unsharded sparse MLA op on it with this rank's own query heads,
   over the identity-like page table ``dense_page_indices``.

The gather always reads the whole stripe page table (``bs * pages_per_seq``
widened pages): one static shape per prefill graph, no gather buckets, the
extent a cap-only bucket reads anyway. The index keys of
SGLANG_TPU_DCP_SHARDED_INDEX go through the same assembly.
"""

# NOTE: do *not* add ``from __future__ import annotations`` here (see
# attention_pallas_rpa_base for why torch_tpu's jax_op needs real annotations).

from typing import Callable, Optional

import torch

from sglang_tpu.attention_pallas_rpa_dcp import _all_reduce_gather
from sglang_tpu.pallas_export import argnums, tpu_info_for_cpu_export

__all__ = [
    "assemble_dense_pages",
    "build_sparse_mla_kv_store_gather_dcp_op",
    "dense_page_indices",
]

_OPS: dict = {}


def dense_page_indices(
    *, num_seqs: int, pages_per_seq: int, dcp: int, rank_major: bool, device
) -> torch.Tensor:
    """i32[num_seqs * pages_per_seq * dcp]: the page table of the unsharded
    cache ``assemble_dense_pages`` builds from a batch's whole stripe page
    table (``G = num_seqs * pages_per_seq`` widened pages, in order).

    Row ``row``'s unsharded page ``u = w * dcp + r`` (positions ``p`` with
    ``p // page_size == u``) is rank r's run of its widened page
    ``g = row * pages_per_seq + w``. Page-major assembly (the all-reduce)
    holds it at dense page ``g * dcp + r``, so the table is the identity
    (``dsa_index_dcp.dense_index_page_indices``); rank-major assembly (the
    DMA all-gather, ``[dcp, G]``) holds it at ``r * G + g``.
    """
    j = torch.arange(num_seqs * pages_per_seq * dcp, dtype=torch.int32, device=device)
    if not rank_major:
        return j
    return (j % dcp) * (num_seqs * pages_per_seq) + j // dcp


def assemble_dense_pages(
    pages: torch.Tensor,  # [G, ...] this rank's runs of G widened pages
    group,
    dcp: int,
    dcp_rank: torch.Tensor,  # i32[1]; this rank, as data
    *,
    all_gather_op: Optional[Callable] = None,
) -> torch.Tensor:  # [G * dcp, ...]
    """The group's runs of ``G`` gathered widened pages as one unsharded
    cache, in the layout ``dense_page_indices`` addresses.

    Without ``all_gather_op``: page-major (dense page ``g * dcp + r`` is rank
    r's ``pages[g]``) through the zero-padded all-reduce, whose int32 sums of
    zero-padded words are exact on any byte layout. With it (the DCP-group
    DMA all-gather, kernels/dcp_group_all_gather.py): rank-major, ``[dcp, G]``,
    one hop and only the group's own bytes on the wire. That kernel stages
    every remote copy through its VMEM scratch, never an XLA-allocated HBM
    buffer: torch_tpu compiles one program per rank, and TP rank 0 lays its
    HBM out differently, so a remote write into an XLA buffer would land at
    the wrong address on one side.
    """
    if all_gather_op is not None:
        flat = pages.contiguous().view(torch.uint8).reshape(-1, 128)
        gathered = all_gather_op(flat, dcp_rank)  # [dcp, G * page_bytes // 128, 128]
        return (
            gathered.reshape(dcp * pages.shape[0], *pages.shape[1:])
            .view(pages.dtype)
            .contiguous()
        )
    words = pages.contiguous().view(torch.int32)
    gathered = _all_reduce_gather(words, group, dcp, dcp_rank, dim=1)
    return (
        gathered.reshape(pages.shape[0] * dcp, *words.shape[1:])
        .view(pages.dtype)
        .contiguous()
    )


def build_sparse_mla_kv_store_gather_dcp_op(dcp_size: int):
    """Register ``store_sparse_mla_kv_dcp_and_gather`` as a torch custom op
    mutating ``cache_nope`` and ``cache_rope``, once per DCP size."""
    key = ("kv_store_gather", dcp_size)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.mla_sparse_dcp_gather import (
        store_sparse_mla_kv_dcp_and_gather,
    )

    op_name = f"sglang_tpu_pallas::sparse_mla_kv_store_gather_dcp{dcp_size}"

    def _wrapped(
        new_kv_c: jax.Array,
        new_k_pe: jax.Array,
        cache_nope: jax.Array,
        cache_rope: jax.Array,
        kv_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        dcp_rank: jax.Array,
        gather_page_ids: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return store_sparse_mla_kv_dcp_and_gather(
            new_kv_c,
            new_k_pe,
            cache_nope,
            cache_rope,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            dcp_rank,
            gather_page_ids,
            dcp_size=dcp_size,
        )

    nope_argnum, rope_argnum = argnums(_wrapped, "cache_nope", "cache_rope")
    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{op_name}",
        donate_argnums=(nope_argnum, rope_argnum),
        input_output_aliases={nope_argnum: 2, rope_argnum: 3},
        warn_deprecated=False,
    )

    @torch.library.custom_op(
        op_name, mutates_args=("cache_nope", "cache_rope"), device_types=["tpu"]
    )
    def custom_op(
        new_kv_c: torch.Tensor,
        new_k_pe: torch.Tensor,
        cache_nope: torch.Tensor,
        cache_rope: torch.Tensor,
        kv_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        dcp_rank: torch.Tensor,
        gather_page_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with tpu_info_for_cpu_export():
            nope_pages, rope_pages, _nope, _rope = jax_kernel(
                new_kv_c,
                new_k_pe,
                cache_nope,
                cache_rope,
                kv_lens,
                page_indices,
                cu_q_lens,
                distribution,
                dcp_rank,
                gather_page_ids,
            )
        return nope_pages, rope_pages

    def _fake_impl(
        new_kv_c, new_k_pe, cache_nope, cache_rope, kv_lens, page_indices,
        cu_q_lens, distribution, dcp_rank, gather_page_ids,
    ):  # fmt: skip
        g = gather_page_ids.shape[0]
        return (
            cache_nope.new_empty((g, *cache_nope.shape[1:])),
            cache_rope.new_empty((g, *cache_rope.shape[1:])),
        )

    custom_op.register_fake(_fake_impl)
    _OPS[key] = custom_op
    return custom_op
