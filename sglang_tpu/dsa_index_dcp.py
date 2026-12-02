# SPDX-License-Identifier: Apache-2.0
"""DSA index keys sharded over the DCP group (SGLANG_TPU_DCP_SHARDED_INDEX).

Host side of ``attention/pallas/dsa_index_topk_dcp.py`` for
``TpuPallasSparseMlaAttnBackend``: the torch custom ops, the per-sequence rows
the shard-scoring op takes, and the unsharded index cache a prefill assembles
from the group's shards.

Per DSA layer under DCP, with the index keys sharded:

* decode / target verify: ``dsa_index_topk_dcp`` stores the owned keys and
  scores the shard; the backend gathers the group's candidates (zero-padded
  all-reduce) and ``dsa_topk_merge_dcp`` picks the global top-k (or
  ``dsa_topk_threshold_merge_dcp`` each rank's share of it);
* prefill: ``dsa_index_key_store_gather_dcp`` stores the owned keys and reads
  the batch's stripe pages back; the backend sums the group's pages into an
  unsharded cache (``assemble_dense_index_cache``) and runs the unsharded
  ``dsa_index_topk`` on it (``dense_index_page_indices``).

The rank enters every op as an ``i32[1]`` tensor so all ranks run one
compiled program and issue the same collectives.
"""

# NOTE: do *not* add ``from __future__ import annotations`` here (see
# attention_pallas_rpa_base for why torch_tpu's jax_op needs real annotations).

from typing import NamedTuple

import torch

from sglang_tpu.attention_pallas_rpa_dcp import _all_reduce_gather
from sglang_tpu.pallas_export import argnums, tpu_info_for_cpu_export

__all__ = [
    "DcpIndexRows",
    "assemble_dense_index_cache",
    "build_dsa_index_key_store_gather_dcp_op",
    "build_dsa_index_topk_dcp_op",
    "build_dsa_kpool_score_op",
    "build_dsa_kpool_score_split_op",
    "build_dsa_kpool_store_gather_dcp_op",
    "build_dsa_kpool_topk_dcp_op",
    "build_dsa_topk_merge_dcp_op",
    "build_dsa_topk_threshold_merge_dcp_op",
    "dcp_verify_rows",
    "dense_index_page_indices",
]

_OPS: dict = {}


class DcpIndexRows(NamedTuple):
    """Per-sequence inputs of ``dsa_index_topk_dcp`` for one forward."""

    seq_lens: torch.Tensor  # i32[num_seqs]; global, counts this step's tokens
    page_indices: torch.Tensor  # i32[num_seqs * pages_per_seq]; stripe pages
    cu_q_lens: torch.Tensor  # i32[num_seqs + 1]
    distribution: torch.Tensor  # i32[3]
    segments: str
    raw_page_base: torch.Tensor | None = None  # i32[num_seqs]; kpool raw ring


def dcp_verify_rows(
    *,
    global_lens: torch.Tensor,
    page_indices: torch.Tensor,
    distribution: torch.Tensor,
    width: int,
    raw_page_base: torch.Tensor | None = None,
) -> DcpIndexRows:
    """Target verify's ``width`` rows per request as one-token sequences.

    The shard-scoring kernel takes one query row per sequence under DCP
    (``streamindex_topk`` refuses ``decode_query_size > 1`` with
    ``cp_size > 1``). So verify row i of a request enters as its own sequence
    over the request's stripe page table, of length ``seq_len + i + 1``
    (``global_lens`` already counts the ``width`` rows): its key lands at
    position ``seq_len + i`` and it sees the rows before it, as the unsharded
    verify does. The output rows keep the flat token order (request-major).
    ``distribution[2]`` is the live request count in both the decode
    (``[n, n, n]``) and the mixed (``[0, 0, n]``) encoding; the expanded rows
    are all decode rows.
    """
    num_seqs = global_lens.shape[0]
    device = global_lens.device
    steps = torch.arange(1 - width, 1, dtype=torch.int32, device=device)
    # Padding rows (global length 0) stay at 0 instead of going negative.
    seq_lens = (global_lens.to(torch.int32)[:, None] + steps[None, :]).clamp(min=0)
    pages = page_indices.reshape(num_seqs, 1, -1)
    expanded_raw_base = (
        raw_page_base[:, None].expand(num_seqs, width).reshape(-1).contiguous()
        if raw_page_base is not None
        else None
    )
    return DcpIndexRows(
        seq_lens=seq_lens.reshape(-1).contiguous(),
        page_indices=pages.expand(num_seqs, width, pages.shape[-1])
        .reshape(-1)
        .contiguous(),
        cu_q_lens=torch.arange(num_seqs * width + 1, dtype=torch.int32, device=device),
        distribution=(distribution[2:] * width).expand(3).to(torch.int32).contiguous(),
        segments="decode",
        raw_page_base=expanded_raw_base,
    )


def dense_index_page_indices(
    *, num_seqs: int, pages_per_seq: int, dcp: int, device
) -> torch.Tensor:
    """i32[num_seqs * pages_per_seq * dcp]: the page table of the unsharded
    index cache ``assemble_dense_index_cache`` builds from a batch's whole
    stripe page table (``num_seqs * pages_per_seq`` entries, in order).

    Stripe entry ``g = row * pages_per_seq + w`` (row ``row``'s widened page
    ``w``) brings rank r's run to dense page ``g * dcp + r``, and that run is
    the row's unsharded page ``w * dcp + r`` (positions ``p`` with
    ``p // page_size == w * dcp + r``). So row ``row``'s unsharded page ``u``
    is dense page ``row * pages_per_seq * dcp + u``: the table is the identity.
    """
    return torch.arange(
        num_seqs * pages_per_seq * dcp, dtype=torch.int32, device=device
    )


def assemble_dense_index_cache(
    pages: torch.Tensor,  # u8[G, page_size // 4, 4, record_bytes]; this rank's runs
    group,
    dcp: int,
    dcp_rank: torch.Tensor,  # i32[1]; this rank, as data
) -> torch.Tensor:  # u8[G * dcp, page_size // 4, 4, record_bytes]
    """The group's runs of ``G`` gathered widened pages, put together
    page-major: dense page ``g * dcp + r`` is rank r's ``pages[g]``.

    A zero-padded all-reduce (``_all_reduce_gather``): every rank sends its
    pages in its own slot and zeros elsewhere, so the int32 sum is exact. No
    Pallas remote copy: under torch_tpu each rank compiles its own program,
    and a remote copy into an XLA-allocated buffer lands at the sender's
    address of it.
    """
    words = pages.contiguous().view(torch.int32)
    gathered = _all_reduce_gather(words, group, dcp, dcp_rank, dim=1)
    return (
        gathered.reshape(pages.shape[0] * dcp, *words.shape[1:])
        .view(pages.dtype)
        .contiguous()
    )


def build_dsa_index_topk_dcp_op(dcp_size: int, interleave_size: int):
    """Register ``dsa_indexer_step_dcp`` as a torch custom op, once per layout."""
    key = ("index", dcp_size, interleave_size)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.dsa_index_topk_dcp import dsa_indexer_step_dcp

    op_name = f"sglang_tpu_pallas::dsa_index_topk_dcp{dcp_size}_i{interleave_size}"

    def _wrapped(
        query: jax.Array,
        key: jax.Array,
        head_weights: jax.Array,
        cache_k: jax.Array,
        seq_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        dcp_rank: jax.Array,
        weight_scale: float,
        topk: int,
        segments: str,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return dsa_indexer_step_dcp(
            query,
            key,
            head_weights,
            cache_k,
            seq_lens,
            page_indices,
            cu_q_lens,
            distribution,
            dcp_rank,
            weight_scale=weight_scale,
            topk=topk,
            dcp_size=dcp_size,
            interleave_size=interleave_size,
            segments=segments,
        )

    (cache_argnum,) = argnums(_wrapped, "cache_k")
    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{op_name}",
        static_argnums=argnums(_wrapped, "weight_scale", "topk", "segments"),
        donate_argnums=(cache_argnum,),
        input_output_aliases={cache_argnum: 2},
        warn_deprecated=False,
    )

    @torch.library.custom_op(op_name, mutates_args=("cache_k",), device_types=["tpu"])
    def custom_op(
        query: torch.Tensor,
        key: torch.Tensor,
        head_weights: torch.Tensor,
        cache_k: torch.Tensor,
        seq_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        dcp_rank: torch.Tensor,
        weight_scale: float,
        topk: int,
        segments: str = "all",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with tpu_info_for_cpu_export():
            indices, scores, _updated_cache = jax_kernel(
                query,
                key,
                head_weights,
                cache_k,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
                dcp_rank,
                weight_scale,
                topk,
                segments,
            )
        return indices, scores

    def _fake_impl(
        query: torch.Tensor,
        key: torch.Tensor,
        head_weights: torch.Tensor,
        cache_k: torch.Tensor,
        seq_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        dcp_rank: torch.Tensor,
        weight_scale: float,
        topk: int,
        segments: str = "all",
    ):
        shape = (query.shape[0], topk)
        return (
            torch.empty(shape, dtype=torch.int32, device=query.device),
            torch.empty(shape, dtype=torch.int32, device=query.device),
        )

    custom_op.register_fake(_fake_impl)
    _OPS[key] = custom_op
    return custom_op


def build_dsa_topk_merge_dcp_op():
    """Register ``merge_dcp_topk`` as a torch custom op, once per process."""
    key = ("merge",)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.dsa_index_topk_dcp import merge_dcp_topk

    op_name = "sglang_tpu_pallas::dsa_topk_merge_dcp_global"

    def _wrapped(
        cand_indices: jax.Array,
        cand_scores: jax.Array,
        topk: int,
    ) -> jax.Array:
        return merge_dcp_topk(cand_indices, cand_scores, topk=topk)

    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{op_name}",
        static_argnums=argnums(_wrapped, "topk"),
        warn_deprecated=False,
    )

    @torch.library.custom_op(op_name, mutates_args=(), device_types=["tpu"])
    def custom_op(
        cand_indices: torch.Tensor,
        cand_scores: torch.Tensor,
        topk: int,
    ) -> torch.Tensor:
        with tpu_info_for_cpu_export():
            return jax_kernel(cand_indices, cand_scores, topk)

    def _fake_impl(cand_indices, cand_scores, topk):
        return torch.empty(
            (cand_indices.shape[1], topk),
            dtype=torch.int32,
            device=cand_indices.device,
        )

    custom_op.register_fake(_fake_impl)
    _OPS[key] = custom_op
    return custom_op


def build_dsa_topk_threshold_merge_dcp_op():
    """Register ``merge_dcp_topk_threshold`` as a torch custom op, once per process."""
    key = ("threshold_merge",)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.dsa_index_topk_dcp import (
        merge_dcp_topk_threshold,
    )

    op_name = "sglang_tpu_pallas::dsa_topk_threshold_merge_dcp_global"

    def _wrapped(
        all_scores: jax.Array,
        own_indices: jax.Array,
        own_scores: jax.Array,
        dcp_rank: jax.Array,
        topk: int,
    ) -> jax.Array:
        return merge_dcp_topk_threshold(
            all_scores, own_indices, own_scores, dcp_rank, topk=topk
        )

    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{op_name}",
        static_argnums=argnums(_wrapped, "topk"),
        warn_deprecated=False,
    )

    @torch.library.custom_op(op_name, mutates_args=(), device_types=["tpu"])
    def custom_op(
        all_scores: torch.Tensor,
        own_indices: torch.Tensor,
        own_scores: torch.Tensor,
        dcp_rank: torch.Tensor,
        topk: int,
    ) -> torch.Tensor:
        with tpu_info_for_cpu_export():
            return jax_kernel(all_scores, own_indices, own_scores, dcp_rank, topk)

    def _fake_impl(all_scores, own_indices, own_scores, dcp_rank, topk):
        return torch.empty(
            (own_indices.shape[0], topk), dtype=torch.int32, device=own_indices.device
        )

    custom_op.register_fake(_fake_impl)
    _OPS[key] = custom_op
    return custom_op


def build_dsa_index_key_store_gather_dcp_op(dcp_size: int, interleave_size: int):
    """Register ``store_index_keys_dcp_and_gather`` as a torch custom op
    mutating ``cache_k``, once per layout."""
    key = ("index_store_gather", dcp_size, interleave_size)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.dsa_index_topk_dcp import (
        store_index_keys_dcp_and_gather,
    )

    op_name = (
        f"sglang_tpu_pallas::dsa_index_key_store_gather_dcp{dcp_size}"
        f"_i{interleave_size}"
    )

    def _wrapped(
        key: jax.Array,
        cache_k: jax.Array,
        seq_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        dcp_rank: jax.Array,
        gather_page_ids: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return store_index_keys_dcp_and_gather(
            key,
            cache_k,
            seq_lens,
            page_indices,
            cu_q_lens,
            distribution,
            dcp_rank,
            gather_page_ids,
            dcp_size=dcp_size,
            interleave_size=interleave_size,
        )

    (cache_argnum,) = argnums(_wrapped, "cache_k")
    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{op_name}",
        donate_argnums=(cache_argnum,),
        input_output_aliases={cache_argnum: 1},
        warn_deprecated=False,
    )

    @torch.library.custom_op(op_name, mutates_args=("cache_k",), device_types=["tpu"])
    def custom_op(
        key: torch.Tensor,
        cache_k: torch.Tensor,
        seq_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        dcp_rank: torch.Tensor,
        gather_page_ids: torch.Tensor,
    ) -> torch.Tensor:
        with tpu_info_for_cpu_export():
            pages, _updated_cache = jax_kernel(
                key,
                cache_k,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
                dcp_rank,
                gather_page_ids,
            )
        return pages

    def _fake_impl(
        key, cache_k, seq_lens, page_indices, cu_q_lens, distribution, dcp_rank,
        gather_page_ids,
    ):  # fmt: skip
        return cache_k.new_empty((gather_page_ids.shape[0], *cache_k.shape[1:]))

    custom_op.register_fake(_fake_impl)
    _OPS[key] = custom_op
    return custom_op


def build_dsa_kpool_topk_dcp_op(dcp_size: int, interleave_size: int):
    """Register ``kpool_indexer_step_dcp`` as a torch custom op, once per layout."""
    key = ("kpool_index", dcp_size, interleave_size)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.dsa_index_topk_dcp import kpool_indexer_step_dcp

    op_name = f"sglang_tpu_pallas::dsa_kpool_topk_dcp{dcp_size}_i{interleave_size}"

    def _wrapped(
        query: jax.Array,
        key: jax.Array,
        gate: jax.Array,
        head_weights: jax.Array,
        ape: jax.Array,
        raw_cache: jax.Array,
        pooled_cache: jax.Array,
        seq_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        raw_page_base: jax.Array,
        dcp_rank: jax.Array,
        weight_scale: float,
        topk: int,
        kpool: int,
        segments: str,
        max_query_length: int,
        raw_ring_pages_cnt: int,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return kpool_indexer_step_dcp(
            query,
            key,
            gate,
            head_weights,
            ape,
            raw_cache,
            pooled_cache,
            seq_lens,
            page_indices,
            cu_q_lens,
            distribution,
            dcp_rank,
            weight_scale=weight_scale,
            topk=topk,
            kpool=kpool,
            dcp_size=dcp_size,
            interleave_size=interleave_size,
            segments=segments,
            max_query_length=max_query_length or None,
            raw_page_base=raw_page_base,
            raw_ring_pages_cnt=raw_ring_pages_cnt,
        )

    raw_argnum, pooled_argnum = argnums(_wrapped, "raw_cache", "pooled_cache")
    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{op_name}",
        static_argnums=argnums(
            _wrapped,
            "weight_scale",
            "topk",
            "kpool",
            "segments",
            "max_query_length",
            "raw_ring_pages_cnt",
        ),
        donate_argnums=(raw_argnum, pooled_argnum),
        input_output_aliases={raw_argnum: 2, pooled_argnum: 3},
        warn_deprecated=False,
    )

    @torch.library.custom_op(
        op_name, mutates_args=("raw_cache", "pooled_cache"), device_types=["tpu"]
    )
    def custom_op(
        query: torch.Tensor,
        key: torch.Tensor,
        gate: torch.Tensor,
        head_weights: torch.Tensor,
        ape: torch.Tensor,
        raw_cache: torch.Tensor,
        pooled_cache: torch.Tensor,
        seq_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        raw_page_base: torch.Tensor,
        dcp_rank: torch.Tensor,
        weight_scale: float,
        topk: int,
        kpool: int,
        segments: str = "all",
        max_query_length: int = 0,
        raw_ring_pages_cnt: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with tpu_info_for_cpu_export():
            pool_indices, scores, _raw, _pooled = jax_kernel(
                query,
                key,
                gate,
                head_weights,
                ape,
                raw_cache,
                pooled_cache,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
                raw_page_base,
                dcp_rank,
                weight_scale,
                topk,
                kpool,
                segments,
                max_query_length,
                raw_ring_pages_cnt,
            )
        return pool_indices, scores

    def _fake_impl(
        query: torch.Tensor,
        key: torch.Tensor,
        gate: torch.Tensor,
        head_weights: torch.Tensor,
        ape: torch.Tensor,
        raw_cache: torch.Tensor,
        pooled_cache: torch.Tensor,
        seq_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        raw_page_base: torch.Tensor,
        dcp_rank: torch.Tensor,
        weight_scale: float,
        topk: int,
        kpool: int,
        segments: str = "all",
        max_query_length: int = 0,
        raw_ring_pages_cnt: int = 0,
    ):
        shape = (query.shape[0], topk // kpool)
        return (
            torch.empty(shape, dtype=torch.int32, device=query.device),
            torch.empty(shape, dtype=torch.int32, device=query.device),
        )

    custom_op.register_fake(_fake_impl)
    _OPS[key] = custom_op
    return custom_op


def build_dsa_kpool_store_gather_dcp_op(dcp_size: int, interleave_size: int):
    """Register ``store_pooled_keys_dcp_and_gather`` as a torch custom op
    mutating ``raw_cache`` and ``pooled_cache``, once per layout."""
    key = ("kpool_store_gather", dcp_size, interleave_size)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.dsa_index_topk_dcp import (
        store_pooled_keys_dcp_and_gather,
    )

    op_name = (
        f"sglang_tpu_pallas::dsa_kpool_store_gather_dcp{dcp_size}_i{interleave_size}"
    )

    def _wrapped(
        key: jax.Array,
        gate: jax.Array,
        ape: jax.Array,
        raw_cache: jax.Array,
        pooled_cache: jax.Array,
        seq_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        raw_page_base: jax.Array,
        dcp_rank: jax.Array,
        gather_page_ids: jax.Array,
        kpool: int,
        max_query_length: int,
        raw_ring_pages_cnt: int,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return store_pooled_keys_dcp_and_gather(
            key,
            gate,
            ape,
            raw_cache,
            pooled_cache,
            seq_lens,
            page_indices,
            cu_q_lens,
            distribution,
            dcp_rank,
            gather_page_ids,
            kpool=kpool,
            dcp_size=dcp_size,
            interleave_size=interleave_size,
            max_query_length=max_query_length or None,
            raw_page_base=raw_page_base,
            raw_ring_pages_cnt=raw_ring_pages_cnt,
        )

    raw_argnum, pooled_argnum = argnums(_wrapped, "raw_cache", "pooled_cache")
    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{op_name}",
        static_argnums=argnums(
            _wrapped,
            "kpool",
            "max_query_length",
            "raw_ring_pages_cnt",
        ),
        donate_argnums=(raw_argnum, pooled_argnum),
        input_output_aliases={raw_argnum: 1, pooled_argnum: 2},
        warn_deprecated=False,
    )

    @torch.library.custom_op(
        op_name, mutates_args=("raw_cache", "pooled_cache"), device_types=["tpu"]
    )
    def custom_op(
        key: torch.Tensor,
        gate: torch.Tensor,
        ape: torch.Tensor,
        raw_cache: torch.Tensor,
        pooled_cache: torch.Tensor,
        seq_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        raw_page_base: torch.Tensor,
        dcp_rank: torch.Tensor,
        gather_page_ids: torch.Tensor,
        kpool: int,
        max_query_length: int = 0,
        raw_ring_pages_cnt: int = 0,
    ) -> torch.Tensor:
        with tpu_info_for_cpu_export():
            pages, _raw, _pooled = jax_kernel(
                key,
                gate,
                ape,
                raw_cache,
                pooled_cache,
                seq_lens,
                page_indices,
                cu_q_lens,
                distribution,
                raw_page_base,
                dcp_rank,
                gather_page_ids,
                kpool,
                max_query_length,
                raw_ring_pages_cnt,
            )
        return pages

    def _fake_impl(
        key, gate, ape, raw_cache, pooled_cache, seq_lens, page_indices,
        cu_q_lens, distribution, raw_page_base, dcp_rank, gather_page_ids,
        kpool, max_query_length=0, raw_ring_pages_cnt=0,
    ):  # fmt: skip
        return pooled_cache.new_empty(
            (gather_page_ids.shape[0], *pooled_cache.shape[1:])
        )

    custom_op.register_fake(_fake_impl)
    _OPS[key] = custom_op
    return custom_op


def build_dsa_kpool_score_op():
    """Register ``kpool_score_step`` (unsplit, read-only) as a torch custom op."""
    key = ("kpool_score",)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.dsa_kpool_topk import kpool_score_step

    op_name = "sglang_tpu_pallas::dsa_kpool_score"

    def _wrapped(
        query: jax.Array,
        head_weights: jax.Array,
        pooled_cache: jax.Array,
        kv_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        weight_scale: float,
        topk: int,
        kpool: int,
        out_width: int,
        decode_query_size: int,
    ) -> jax.Array:
        return kpool_score_step(
            query,
            head_weights,
            pooled_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            weight_scale=weight_scale,
            topk=topk,
            kpool=kpool,
            out_width=out_width,
            decode_query_size=decode_query_size,
        )

    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{op_name}",
        static_argnums=argnums(
            _wrapped, "weight_scale", "topk", "kpool", "out_width", "decode_query_size"
        ),
        warn_deprecated=False,
    )

    @torch.library.custom_op(op_name, mutates_args=(), device_types=["tpu"])
    def custom_op(
        query: torch.Tensor,
        head_weights: torch.Tensor,
        pooled_cache: torch.Tensor,
        kv_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        weight_scale: float,
        topk: int,
        kpool: int,
        out_width: int,
        decode_query_size: int = 1,
    ) -> torch.Tensor:
        with tpu_info_for_cpu_export():
            return jax_kernel(
                query,
                head_weights,
                pooled_cache,
                kv_lens,
                page_indices,
                cu_q_lens,
                distribution,
                weight_scale,
                topk,
                kpool,
                out_width,
                decode_query_size,
            )

    def _fake_impl(
        query, head_weights, pooled_cache, kv_lens, page_indices, cu_q_lens,
        distribution, weight_scale, topk, kpool, out_width, decode_query_size=1,
    ):  # fmt: skip
        width = max(out_width, topk + kpool - 1)
        return torch.empty(
            (query.shape[0], width), dtype=torch.int32, device=query.device
        )

    custom_op.register_fake(_fake_impl)
    _OPS[key] = custom_op
    return custom_op


def build_dsa_kpool_score_split_op():
    """Register ``kpool_score_step`` (token-split, read-only) as a torch custom op."""
    key = ("kpool_score_split",)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.dsa_kpool_topk import kpool_score_step

    op_name = "sglang_tpu_pallas::dsa_kpool_score_split"

    def _wrapped(
        query: jax.Array,
        head_weights: jax.Array,
        pooled_cache: jax.Array,
        kv_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        row_start: jax.Array,
        weight_scale: float,
        topk: int,
        kpool: int,
        row_count: int,
    ) -> jax.Array:
        return kpool_score_step(
            query,
            head_weights,
            pooled_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            weight_scale=weight_scale,
            topk=topk,
            kpool=kpool,
            row_start=row_start,
            row_count=row_count,
        )

    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{op_name}",
        static_argnums=argnums(_wrapped, "weight_scale", "topk", "kpool", "row_count"),
        warn_deprecated=False,
    )

    @torch.library.custom_op(op_name, mutates_args=(), device_types=["tpu"])
    def custom_op(
        query: torch.Tensor,
        head_weights: torch.Tensor,
        pooled_cache: torch.Tensor,
        kv_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        row_start: torch.Tensor,
        weight_scale: float,
        topk: int,
        kpool: int,
        row_count: int,
    ) -> torch.Tensor:
        with tpu_info_for_cpu_export():
            return jax_kernel(
                query,
                head_weights,
                pooled_cache,
                kv_lens,
                page_indices,
                cu_q_lens,
                distribution,
                row_start,
                weight_scale,
                topk,
                kpool,
                row_count,
            )

    def _fake_impl(
        query, head_weights, pooled_cache, kv_lens, page_indices, cu_q_lens,
        distribution, row_start, weight_scale, topk, kpool, row_count,
    ):  # fmt: skip
        return torch.empty(
            (row_count, topk // kpool), dtype=torch.int32, device=query.device
        )

    custom_op.register_fake(_fake_impl)
    _OPS[key] = custom_op
    return custom_op
