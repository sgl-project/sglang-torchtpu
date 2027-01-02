# SPDX-License-Identifier: Apache-2.0
"""DSA index keys sharded over the DCP group (SGLANG_TPU_DCP_SHARDED_INDEX).

Host side of ``attention/pallas/dsa_index_topk_dcp.py`` for
``TpuPallasSparseMlaAttnBackend``: the torch custom ops and the per-sequence
rows the shard-scoring ops take.

Per DSA layer under DCP, with the index keys sharded (both plain ``kpool=1``
and pooled ``kpool>1``):

* decode / target verify: ``dsa_index_topk_dcp`` / ``dsa_kpool_topk_dcp``
  stores the owned keys and scores the shard; the backend gathers the group's
  scores and ``dsa_topk_threshold_merge_dcp`` keeps each rank's share of the
  global top-k (falling back to ``dsa_topk_merge_dcp`` if full global rows
  leave the layer);
* prefill: each rank scores its shard directly and exchanges per-row score cuts
  by row slice via one-shot all-to-all (``dsa_kpool_slice_cuts_dcp`` +
  ``dsa_cut_indices_dcp`` / ``dsa_kpool_cut_rows_dcp``).

The rank enters every op as an ``i32[1]`` tensor so all ranks run one
compiled program and issue the same collectives.
"""

# NOTE: do *not* add ``from __future__ import annotations`` here (see
# attention_pallas_rpa_base for why torch_tpu's jax_op needs real annotations).

from typing import NamedTuple

import torch

from sglang_tpu.pallas_export import argnums, tpu_info_for_cpu_export

__all__ = [
    "DcpIndexRows",
    "build_dsa_cut_indices_dcp_op",
    "build_dsa_index_topk_dcp_op",
    "build_dsa_kpool_cut_rows_dcp_op",
    "build_dsa_kpool_cut_rows_local_dcp_op",
    "kpool_cut_rows_local_supported",
    "build_dsa_kpool_slice_cuts_dcp_op",
    "build_dsa_kpool_topk_dcp_op",
    "build_dsa_topk_merge_dcp_op",
    "build_dsa_topk_threshold_merge_dcp_op",
    "dcp_verify_rows",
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
        decode_query_size: int,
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
            decode_query_size=decode_query_size,
        )

    (cache_argnum,) = argnums(_wrapped, "cache_k")
    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{op_name}",
        static_argnums=argnums(
            _wrapped, "weight_scale", "topk", "segments", "decode_query_size"
        ),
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
        decode_query_size: int = 1,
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
                decode_query_size,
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
        decode_query_size: int = 1,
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


def build_dsa_cut_indices_dcp_op():
    """Register ``kpool_cut_pools`` as a torch custom op for plain (kpool=1)
    row-slice score-cut filtering. Rank-independent (SPMD-compile safe)."""
    key = ("cut_indices",)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.dsa_index_topk_dcp import kpool_cut_pools

    op_name = "sglang_tpu_pallas::dsa_cut_indices_dcp"

    def _wrapped(
        picked: jax.Array,
        scores: jax.Array,
        cuts: jax.Array,
    ) -> jax.Array:
        return kpool_cut_pools(picked, scores, cuts.reshape(-1, 2))

    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{op_name}",
        warn_deprecated=False,
    )

    @torch.library.custom_op(op_name, mutates_args=(), device_types=["tpu"])
    def custom_op(
        picked: torch.Tensor,
        scores: torch.Tensor,
        cuts: torch.Tensor,
    ) -> torch.Tensor:
        with tpu_info_for_cpu_export():
            return jax_kernel(picked, scores, cuts)

    def _fake_impl(picked: torch.Tensor, scores: torch.Tensor, cuts: torch.Tensor):
        return picked.new_empty(picked.shape)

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
        decode_query_size: int,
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
            decode_query_size=decode_query_size,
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
            "decode_query_size",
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
        decode_query_size: int = 1,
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
                decode_query_size,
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
        decode_query_size: int = 1,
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


def build_dsa_kpool_slice_cuts_dcp_op(dcp_size: int):
    """Register ``kpool_slice_cuts`` as a torch custom op, once per ``dcp_size``.

    Turns every rank's local scores of this rank's row slice
    (``i32[dcp_size, rows * n_pick]``) into each destination rank's cuts
    (``i32[dcp_size, rows * 2]``). Rank-independent (SPMD-compile safe)."""
    key = ("kpool_slice_cuts", dcp_size)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.dsa_index_topk_dcp import kpool_slice_cuts

    op_name = f"sglang_tpu_pallas::dsa_kpool_cuts_dcp{dcp_size}"

    def _wrapped(slice_scores: jax.Array, n_pick: int) -> jax.Array:
        cuts = kpool_slice_cuts(slice_scores.reshape(dcp_size, -1, n_pick))
        return cuts.reshape(dcp_size, -1)

    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{op_name}",
        static_argnums=argnums(_wrapped, "n_pick"),
        warn_deprecated=False,
    )

    @torch.library.custom_op(op_name, mutates_args=(), device_types=["tpu"])
    def custom_op(slice_scores: torch.Tensor, n_pick: int) -> torch.Tensor:
        with tpu_info_for_cpu_export():
            return jax_kernel(slice_scores, n_pick)

    def _fake_impl(slice_scores: torch.Tensor, n_pick: int):
        rows = slice_scores.shape[1] // n_pick
        return slice_scores.new_empty((dcp_size, rows * 2))

    custom_op.register_fake(_fake_impl)
    _OPS[key] = custom_op
    return custom_op


def build_dsa_kpool_cut_rows_dcp_op():
    """Register ``kpool_cut_rows`` as a torch custom op, once per process.

    Turns this rank's global pool candidates, scores, and received per-row cuts
    into its winning token rows (with open-pool tail). Rank-independent
    (SPMD-compile safe)."""
    key = ("kpool_cut_rows",)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.dsa_index_topk_dcp import kpool_cut_rows

    op_name = "sglang_tpu_pallas::dsa_kpool_cut_rows_dcp"

    def _wrapped(
        picked: jax.Array,
        scores: jax.Array,
        cuts: jax.Array,
        kv_lens: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        topk: int,
        kpool: int,
        out_width: int,
    ) -> jax.Array:
        return kpool_cut_rows(
            picked,
            scores,
            cuts.reshape(-1, 2),
            kv_lens,
            cu_q_lens,
            distribution,
            topk=topk,
            kpool=kpool,
            out_width=out_width,
        )

    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{op_name}",
        static_argnums=argnums(_wrapped, "topk", "kpool", "out_width"),
        warn_deprecated=False,
    )

    @torch.library.custom_op(op_name, mutates_args=(), device_types=["tpu"])
    def custom_op(
        picked: torch.Tensor,
        scores: torch.Tensor,
        cuts: torch.Tensor,
        kv_lens: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        topk: int,
        kpool: int,
        out_width: int,
    ) -> torch.Tensor:
        with tpu_info_for_cpu_export():
            return jax_kernel(
                picked,
                scores,
                cuts,
                kv_lens,
                cu_q_lens,
                distribution,
                topk,
                kpool,
                out_width,
            )

    def _fake_impl(
        picked: torch.Tensor,
        scores: torch.Tensor,
        cuts: torch.Tensor,
        kv_lens: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        topk: int,
        kpool: int,
        out_width: int,
    ):
        width = max(out_width, topk + kpool - 1)
        return picked.new_empty((picked.shape[0], width))

    custom_op.register_fake(_fake_impl)
    _OPS[key] = custom_op
    return custom_op


def kpool_cut_rows_local_supported(
    *, page_size: int, dcp_size: int, kpool: int
) -> bool:
    """Whether ``kpool_cut_rows_local`` serves this layout: it localizes by
    power-of-two shifts and compacts page_size / kpool pools per page."""
    return all(n > 0 and n & (n - 1) == 0 for n in (page_size, dcp_size, kpool)) and (
        page_size % kpool == 0
    )


def build_dsa_kpool_cut_rows_local_dcp_op(*, page_size: int, dcp_size: int):
    """Register ``kpool_cut_rows_local`` as a torch custom op, once per key:
    ``kpool_cut_rows`` already localized and left-packed for this rank, as the
    DCP attention op would make them (its ``rows_local`` input)."""
    key = ("kpool_cut_rows_local", page_size, dcp_size)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.dsa_index_topk_dcp import kpool_cut_rows_local

    op_name = f"sglang_tpu_pallas::dsa_kpool_cut_rows_local_dcp{dcp_size}_p{page_size}"

    def _wrapped(
        picked: jax.Array,
        scores: jax.Array,
        cuts: jax.Array,
        kv_lens: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        dcp_rank: jax.Array,
        topk: int,
        kpool: int,
        out_width: int,
    ) -> jax.Array:
        return kpool_cut_rows_local(
            picked,
            scores,
            cuts.reshape(-1, 2),
            kv_lens,
            cu_q_lens,
            distribution,
            dcp_rank.reshape(1),
            topk=topk,
            kpool=kpool,
            page_size=page_size,
            dcp_size=dcp_size,
            out_width=out_width,
        )

    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{op_name}",
        static_argnums=argnums(_wrapped, "topk", "kpool", "out_width"),
        warn_deprecated=False,
    )

    @torch.library.custom_op(op_name, mutates_args=(), device_types=["tpu"])
    def custom_op(
        picked: torch.Tensor,
        scores: torch.Tensor,
        cuts: torch.Tensor,
        kv_lens: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        dcp_rank: torch.Tensor,
        topk: int,
        kpool: int,
        out_width: int,
    ) -> torch.Tensor:
        with tpu_info_for_cpu_export():
            return jax_kernel(
                picked,
                scores,
                cuts,
                kv_lens,
                cu_q_lens,
                distribution,
                dcp_rank,
                topk,
                kpool,
                out_width,
            )

    def _fake_impl(
        picked: torch.Tensor,
        scores: torch.Tensor,
        cuts: torch.Tensor,
        kv_lens: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        dcp_rank: torch.Tensor,
        topk: int,
        kpool: int,
        out_width: int,
    ):
        return picked.new_empty((picked.shape[0], out_width))

    custom_op.register_fake(_fake_impl)
    _OPS[key] = custom_op
    return custom_op
