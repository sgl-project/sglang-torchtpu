# SPDX-License-Identifier: Apache-2.0
"""Sparse MLA with the latent cache sharded by page across a group of ranks.

The ops behind ``TpuPallasSparseMlaAttnBackend`` when
``SGLANG_TPU_DSA_MLA_KV_SHARDS`` > 1 (layout and math: attention/pallas/
mla_sparse/kv_shard.py). Each rank of a group gathers the group's queries,
keeps the top-k candidates on its own pages, attends them for every head of
the group with the log-sum-exp, and the group merges the partials in FP32,
each rank keeping its own heads. The rank's role is a device input, so every
rank runs one compiled program.
"""

# custom_jax_kernel reads the op wrappers' jax.Array annotations as objects: no
# ``from __future__ import annotations`` here (it turns them into strings).
import torch

from sglang_tpu.pallas_export import argnums, tpu_info_for_cpu_export

_OPS: dict = {}


def build_kv_shard_attention_op(*, zero_rope: bool, gather_chunk_tokens: int):
    """Torch op: store this step's tokens on their owners' pages, then attend
    this rank's candidates of the indexer's rows; returns (output
    bf16[T, Hg, 512], lse f32[T, Hg])."""
    from sglang_tpu.envs import envs

    # Read when the op is built: the block is part of the op's name and its key.
    ragged_block = envs.SGLANG_TPU_DSA_KV_SHARD_RAGGED_BLOCK.get()
    key = ("attention", zero_rope, gather_chunk_tokens, ragged_block)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.mla_sparse_fused import (
        sparse_mla_attention_kv_shard,
    )

    op_name = f"sglang_tpu_pallas::sparse_mla_kv_shard_g{gather_chunk_tokens}"
    if zero_rope:
        op_name += "_zero_rope"
    if ragged_block:
        op_name += f"_ragged{ragged_block}"

    def _wrapped(
        ql_nope: jax.Array,
        q_pe: jax.Array,
        new_kv_c: jax.Array,
        new_k_pe: jax.Array,
        cache_nope: jax.Array,
        cache_rope: jax.Array,
        kv_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        topk_indices: jax.Array,
        rows_page_indices: jax.Array,
        role: jax.Array,
        sm_scale: float,
        k_scale: float,
        shards: int,
        kpool: int,
    ):
        return sparse_mla_attention_kv_shard(
            ql_nope,
            q_pe,
            new_kv_c,
            new_k_pe,
            cache_nope,
            cache_rope,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            topk_indices,
            role,
            sm_scale=sm_scale,
            k_scale=k_scale,
            shards=shards,
            kpool=kpool,
            zero_rope=zero_rope,
            gather_chunk_tokens=gather_chunk_tokens,
            rows_page_indices=rows_page_indices,
            ragged_block=ragged_block,
        )

    nope_argnum, rope_argnum = argnums(_wrapped, "cache_nope", "cache_rope")
    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{op_name}",
        static_argnums=argnums(_wrapped, "sm_scale", "k_scale", "shards", "kpool"),
        donate_argnums=(nope_argnum, rope_argnum),
        input_output_aliases={nope_argnum: 2, rope_argnum: 3},
        warn_deprecated=False,
    )

    @torch.library.custom_op(
        op_name, mutates_args=("cache_nope", "cache_rope"), device_types=["tpu"]
    )
    def custom_op(
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
        new_kv_c: torch.Tensor,
        new_k_pe: torch.Tensor,
        cache_nope: torch.Tensor,
        cache_rope: torch.Tensor,
        kv_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        topk_indices: torch.Tensor,
        rows_page_indices: torch.Tensor,
        role: torch.Tensor,
        sm_scale: float,
        k_scale: float,
        shards: int,
        kpool: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with tpu_info_for_cpu_export():
            out, lse, _nope, _rope = jax_kernel(
                ql_nope,
                q_pe,
                new_kv_c,
                new_k_pe,
                cache_nope,
                cache_rope,
                kv_lens,
                page_indices,
                cu_q_lens,
                distribution,
                topk_indices,
                rows_page_indices,
                role,
                sm_scale,
                k_scale,
                shards,
                kpool,
            )
        return out, lse

    def _fake_impl(ql_nope: torch.Tensor, *args, **kwargs):
        num_tokens, heads, _ = ql_nope.shape
        return (
            torch.empty_like(ql_nope),
            ql_nope.new_empty((num_tokens, heads), dtype=torch.float32),
        )

    custom_op.register_fake(_fake_impl)
    _OPS[key] = custom_op
    return custom_op


def build_kv_shard_loop_dual_bank_op():
    """Torch op: the GLM LoopLM later-cycle step on sharded caches (store this
    layer's tokens on their owners, attend both banks' candidates on this rank);
    returns (output bf16[T, Hg, 512], lse f32[T, Hg])."""
    from sglang_tpu.envs import envs

    ragged_block = envs.SGLANG_TPU_DSA_KV_SHARD_RAGGED_BLOCK.get()
    key = ("loop_dual_bank", ragged_block)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.mla_sparse_fused import (
        sparse_mla_loop_dual_bank_kv_shard,
    )

    op_name = "sglang_tpu_pallas::sparse_mla_loop_dual_bank_kv_shard"
    if ragged_block:
        op_name += f"_ragged{ragged_block}"

    def _wrapped(
        ql_nope: jax.Array,
        q_pe: jax.Array,
        new_kv_c: jax.Array,
        new_k_pe: jax.Array,
        cache_nope: jax.Array,
        cache_rope: jax.Array,
        prefix_nope: jax.Array,
        prefix_rope: jax.Array,
        kv_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        prefix_topk: jax.Array,
        window_topk: jax.Array,
        prefix_page_indices: jax.Array,
        role: jax.Array,
        sm_scale: float,
        k_scale: float,
        shards: int,
    ):
        return sparse_mla_loop_dual_bank_kv_shard(
            ql_nope,
            q_pe,
            new_kv_c,
            new_k_pe,
            cache_nope,
            cache_rope,
            prefix_nope,
            prefix_rope,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            prefix_topk,
            window_topk,
            role,
            sm_scale=sm_scale,
            k_scale=k_scale,
            shards=shards,
            prefix_page_indices=prefix_page_indices,
            ragged_block=ragged_block,
        )

    nope_argnum, rope_argnum = argnums(_wrapped, "cache_nope", "cache_rope")
    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name="jax_" + op_name.replace("::", "_"),
        static_argnums=argnums(_wrapped, "sm_scale", "k_scale", "shards"),
        donate_argnums=(nope_argnum, rope_argnum),
        input_output_aliases={nope_argnum: 2, rope_argnum: 3},
        warn_deprecated=False,
    )

    @torch.library.custom_op(
        op_name, mutates_args=("cache_nope", "cache_rope"), device_types=["tpu"]
    )
    def custom_op(
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
        new_kv_c: torch.Tensor,
        new_k_pe: torch.Tensor,
        cache_nope: torch.Tensor,
        cache_rope: torch.Tensor,
        prefix_nope: torch.Tensor,
        prefix_rope: torch.Tensor,
        kv_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        prefix_topk: torch.Tensor,
        window_topk: torch.Tensor,
        prefix_page_indices: torch.Tensor,
        role: torch.Tensor,
        sm_scale: float,
        k_scale: float,
        shards: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with tpu_info_for_cpu_export():
            out, lse, _nope, _rope = jax_kernel(
                ql_nope,
                q_pe,
                new_kv_c,
                new_k_pe,
                cache_nope,
                cache_rope,
                prefix_nope,
                prefix_rope,
                kv_lens,
                page_indices,
                cu_q_lens,
                distribution,
                prefix_topk,
                window_topk,
                prefix_page_indices,
                role,
                sm_scale,
                k_scale,
                shards,
            )
        return out, lse

    def _fake_impl(ql_nope: torch.Tensor, *args, **kwargs):
        num_tokens, heads, _ = ql_nope.shape
        return (
            torch.empty_like(ql_nope),
            ql_nope.new_empty((num_tokens, heads), dtype=torch.float32),
        )

    custom_op.register_fake(_fake_impl)
    _OPS[key] = custom_op
    return custom_op


def build_kv_shard_ragged_prep_op():
    """Torch op: one bank's ragged gather plan on this rank's pages and its
    one-bank row plan (mla_sparse/ragged.py prepare_ragged_bank, ragged_row_plan);
    ``(rows, page_indices, cu_q_lens, distribution, role, page_size,
    total_num_pages, block, shards, kpool)`` -> (kv_lens i32[T], packed rows
    i32[T * width], total i32[1], table i32[8, T], attended i32[T], live rows i32[1])."""
    key = ("ragged_prep",)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.mla_sparse.ragged import (
        ROW_TABLE_ROWS,
        prepare_ragged_bank,
        ragged_row_plan,
    )

    op_name = "sglang_tpu_pallas::mla_kv_shard_ragged_prep"

    def _wrapped(
        rows: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        role: jax.Array,
        page_size: int,
        total_num_pages: int,
        block: int,
        shards: int,
        kpool: int,
    ):
        prep = prepare_ragged_bank(
            rows, page_indices, cu_q_lens, distribution, page_size=page_size,
            total_num_pages=total_num_pages, block=block, kv_shards=(shards, kpool),
            kv_shard_role=role,
        )  # fmt: skip
        plan = ragged_row_plan([prep.kv_lens], cu_q_lens, distribution, block=block)
        return (
            prep.kv_lens, prep.rows, prep.total.reshape(1), *_plan_arrays(plan),
        )  # fmt: skip

    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name="jax_" + op_name.replace("::", "_"),
        static_argnums=argnums(
            _wrapped, "page_size", "total_num_pages", "block", "shards", "kpool"
        ),
        warn_deprecated=False,
    )

    @torch.library.custom_op(op_name, mutates_args=(), device_types=["tpu"])
    def custom_op(
        rows: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        role: torch.Tensor,
        page_size: int,
        total_num_pages: int,
        block: int,
        shards: int,
        kpool: int,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor,
    ]:  # fmt: skip
        with tpu_info_for_cpu_export():
            return tuple(
                jax_kernel(
                    rows,
                    page_indices,
                    cu_q_lens,
                    distribution,
                    role,
                    page_size,
                    total_num_pages,
                    block,
                    shards,
                    kpool,
                )
            )

    def _fake_impl(rows: torch.Tensor, *args, **kwargs):
        num_rows, width = rows.shape
        i32 = torch.int32
        return (
            rows.new_empty((num_rows,), dtype=i32),
            rows.new_empty((num_rows * width,), dtype=i32),
            rows.new_empty((1,), dtype=i32),
            rows.new_empty((ROW_TABLE_ROWS, num_rows), dtype=i32),
            rows.new_empty((num_rows,), dtype=i32),
            rows.new_empty((1,), dtype=i32),
        )

    custom_op.register_fake(_fake_impl)
    _OPS[key] = custom_op
    return custom_op


def build_ragged_row_plan_op():
    """Torch op: the row plan over two banks (mla_sparse/ragged.py ragged_row_plan);
    ``(kv_lens0, kv_lens1, cu_q_lens, distribution, block)`` -> (table i32[8, T],
    attended i32[T], live rows i32[1])."""
    key = ("ragged_row_plan",)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.mla_sparse.ragged import (
        ROW_TABLE_ROWS,
        ragged_row_plan,
    )

    op_name = "sglang_tpu_pallas::mla_ragged_row_plan2"

    def _wrapped(
        kv_lens0: jax.Array,
        kv_lens1: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        block: int,
    ):
        plan = ragged_row_plan(
            [kv_lens0, kv_lens1], cu_q_lens, distribution, block=block
        )
        return _plan_arrays(plan)

    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name="jax_" + op_name.replace("::", "_"),
        static_argnums=argnums(_wrapped, "block"),
        warn_deprecated=False,
    )

    @torch.library.custom_op(op_name, mutates_args=(), device_types=["tpu"])
    def custom_op(
        kv_lens0: torch.Tensor,
        kv_lens1: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        block: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with tpu_info_for_cpu_export():
            return tuple(jax_kernel(kv_lens0, kv_lens1, cu_q_lens, distribution, block))

    def _fake_impl(kv_lens0: torch.Tensor, *args, **kwargs):
        (num_rows,) = kv_lens0.shape
        return (
            kv_lens0.new_empty((ROW_TABLE_ROWS, num_rows), dtype=torch.int32),
            kv_lens0.new_empty((num_rows,), dtype=torch.int32),
            kv_lens0.new_empty((1,), dtype=torch.int32),
        )

    custom_op.register_fake(_fake_impl)
    _OPS[key] = custom_op
    return custom_op


def build_kv_shard_attention_planned_op(*, zero_rope: bool):
    """Torch op: build_kv_shard_attention_op's ragged path with the rows' plan
    from build_kv_shard_ragged_prep_op, on the group's whole query [T, Hg, D] (D 576,
    or 640 from build_padded_query); returns (output bf16[T, Hg, 512], lse f32[T, Hg])."""
    key = ("attention_planned", zero_rope)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.mla_sparse.ragged import RaggedPrep
    from sglang_tpu.attention.pallas.mla_sparse_fused import (
        sparse_mla_attention_kv_shard_planned,
    )

    op_name = "sglang_tpu_pallas::sparse_mla_kv_shard_planned"
    if zero_rope:
        op_name += "_zero_rope"

    def _wrapped(
        q: jax.Array,
        new_kv_c: jax.Array,
        new_k_pe: jax.Array,
        cache_nope: jax.Array,
        cache_rope: jax.Array,
        kv_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        role: jax.Array,
        bank_rows: jax.Array,
        bank_total: jax.Array,
        row_table: jax.Array,
        row_attended: jax.Array,
        live_rows: jax.Array,
        sm_scale: float,
        k_scale: float,
        shards: int,
        block: int,
    ):
        return sparse_mla_attention_kv_shard_planned(
            q, new_kv_c, new_k_pe, cache_nope, cache_rope, kv_lens,
            page_indices, cu_q_lens, distribution, role,
            RaggedPrep(None, bank_rows, bank_total.reshape(())),
            _plan_of(row_table, row_attended, live_rows),
            sm_scale=sm_scale, k_scale=k_scale, shards=shards, block=block,
            zero_rope=zero_rope,
        )  # fmt: skip

    nope_argnum, rope_argnum = argnums(_wrapped, "cache_nope", "cache_rope")
    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name="jax_" + op_name.replace("::", "_"),
        static_argnums=argnums(_wrapped, "sm_scale", "k_scale", "shards", "block"),
        donate_argnums=(nope_argnum, rope_argnum),
        input_output_aliases={nope_argnum: 2, rope_argnum: 3},
        warn_deprecated=False,
    )

    @torch.library.custom_op(
        op_name, mutates_args=("cache_nope", "cache_rope"), device_types=["tpu"]
    )
    def custom_op(
        q: torch.Tensor,
        new_kv_c: torch.Tensor,
        new_k_pe: torch.Tensor,
        cache_nope: torch.Tensor,
        cache_rope: torch.Tensor,
        kv_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        role: torch.Tensor,
        bank_rows: torch.Tensor,
        bank_total: torch.Tensor,
        row_table: torch.Tensor,
        row_attended: torch.Tensor,
        live_rows: torch.Tensor,
        sm_scale: float,
        k_scale: float,
        shards: int,
        block: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with tpu_info_for_cpu_export():
            out, lse, _nope, _rope = jax_kernel(
                q, new_kv_c, new_k_pe, cache_nope, cache_rope, kv_lens,
                page_indices, cu_q_lens, distribution, role, bank_rows, bank_total,
                row_table, row_attended, live_rows, sm_scale, k_scale, shards, block,
            )  # fmt: skip
        return out, lse

    custom_op.register_fake(_planned_fake)
    _OPS[key] = custom_op
    return custom_op


def build_kv_shard_loop_dual_bank_planned_op():
    """Torch op: build_kv_shard_loop_dual_bank_op's ragged path with both banks'
    plans built already (build_kv_shard_ragged_prep_op, build_ragged_row_plan_op);
    returns (output bf16[T, Hg, 512], lse f32[T, Hg])."""
    key = ("loop_dual_bank_planned",)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.mla_sparse.ragged import RaggedPrep
    from sglang_tpu.attention.pallas.mla_sparse_fused import (
        sparse_mla_loop_dual_bank_kv_shard_planned,
    )

    op_name = "sglang_tpu_pallas::sparse_mla_loop_dual_bank_kv_shard_planned"

    def _wrapped(
        q: jax.Array,
        new_kv_c: jax.Array,
        new_k_pe: jax.Array,
        cache_nope: jax.Array,
        cache_rope: jax.Array,
        prefix_nope: jax.Array,
        prefix_rope: jax.Array,
        kv_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        role: jax.Array,
        prefix_rows: jax.Array,
        prefix_total: jax.Array,
        window_rows: jax.Array,
        window_total: jax.Array,
        row_table: jax.Array,
        row_attended: jax.Array,
        live_rows: jax.Array,
        sm_scale: float,
        k_scale: float,
        shards: int,
        block: int,
    ):
        return sparse_mla_loop_dual_bank_kv_shard_planned(
            q, new_kv_c, new_k_pe, cache_nope, cache_rope, prefix_nope,
            prefix_rope, kv_lens, page_indices, cu_q_lens, distribution, role,
            RaggedPrep(None, prefix_rows, prefix_total.reshape(())),
            RaggedPrep(None, window_rows, window_total.reshape(())),
            _plan_of(row_table, row_attended, live_rows),
            sm_scale=sm_scale, k_scale=k_scale, shards=shards, block=block,
        )  # fmt: skip

    nope_argnum, rope_argnum = argnums(_wrapped, "cache_nope", "cache_rope")
    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name="jax_" + op_name.replace("::", "_"),
        static_argnums=argnums(_wrapped, "sm_scale", "k_scale", "shards", "block"),
        donate_argnums=(nope_argnum, rope_argnum),
        input_output_aliases={nope_argnum: 2, rope_argnum: 3},
        warn_deprecated=False,
    )

    @torch.library.custom_op(
        op_name, mutates_args=("cache_nope", "cache_rope"), device_types=["tpu"]
    )
    def custom_op(
        q: torch.Tensor,
        new_kv_c: torch.Tensor,
        new_k_pe: torch.Tensor,
        cache_nope: torch.Tensor,
        cache_rope: torch.Tensor,
        prefix_nope: torch.Tensor,
        prefix_rope: torch.Tensor,
        kv_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        role: torch.Tensor,
        prefix_rows: torch.Tensor,
        prefix_total: torch.Tensor,
        window_rows: torch.Tensor,
        window_total: torch.Tensor,
        row_table: torch.Tensor,
        row_attended: torch.Tensor,
        live_rows: torch.Tensor,
        sm_scale: float,
        k_scale: float,
        shards: int,
        block: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with tpu_info_for_cpu_export():
            out, lse, _nope, _rope = jax_kernel(
                q, new_kv_c, new_k_pe, cache_nope, cache_rope, prefix_nope,
                prefix_rope, kv_lens, page_indices, cu_q_lens, distribution, role,
                prefix_rows, prefix_total, window_rows, window_total, row_table,
                row_attended, live_rows, sm_scale, k_scale, shards, block,
            )  # fmt: skip
        return out, lse

    custom_op.register_fake(_planned_fake)
    _OPS[key] = custom_op
    return custom_op


def _plan_arrays(plan):
    """A RowPlan as op outputs: i32 throughout, shaped for torch."""
    import jax.numpy as jnp

    return plan.table, plan.attended.astype(jnp.int32), plan.rows.reshape(1)


def _plan_of(table, attended, rows):
    """_plan_arrays' outputs back as a RowPlan."""
    from sglang_tpu.attention.pallas.mla_sparse.ragged import RowPlan

    return RowPlan(table, attended != 0, rows.reshape(()))


def _planned_fake(q: torch.Tensor, *args, **kwargs):
    from sglang_tpu.attention.pallas.mla_sparse_fused import NOPE_DIM

    num_tokens, heads, _ = q.shape
    return (
        q.new_empty((num_tokens, heads, NOPE_DIM)),
        q.new_empty((num_tokens, heads), dtype=torch.float32),
    )


def merge_kv_shards(out: torch.Tensor, lse: torch.Tensor, group) -> torch.Tensor:
    """Merge the group's partials (each rank: ``out`` [T, Hg, D] for all group
    heads, ``lse`` f32[T, Hg], -inf or the kernel's floor where it held no
    candidate) into this rank's heads, [T, Hg / shards, D]. Uses no rank index,
    so the program is the same on every rank."""
    shards = group.world_size
    num_tokens, group_heads, dim = out.shape
    heads = group_heads // shards
    lse_all = group.all_gather(lse.unsqueeze(0), dim=0)  # [shards, T, Hg]
    m = lse_all.amax(dim=0)
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    total = torch.exp(lse_all - m).sum(dim=0).clamp_min(1e-30)
    mine = torch.exp(lse - m) / total  # this rank's share; 0 with no candidate
    held = torch.isfinite(lse).unsqueeze(-1)
    partial = torch.where(held, out.float(), torch.zeros((), device=out.device))
    partial = partial * mine.unsqueeze(-1)
    # [shards, T, heads, D]: chunk r is rank r's heads, summed over the group.
    partial = partial.view(num_tokens, shards, heads, dim).transpose(0, 1).contiguous()
    merged = partial.new_empty((1, num_tokens, heads, dim))
    group.reduce_scatter_tensor(merged, partial)
    return merged[0].to(out.dtype)


def build_kv_shard_a2a_merge_op(world: int, group_size: int | None = None):
    """Torch op (all ranks of the mesh): merge_kv_shards over a shard group of
    size ``group_size`` by one one-shot all-to-all (kv_shard.merge_partials_a2a):
    ``(out bf16[T, Hg, D], lse f32[T, Hg]) -> [T, Hg / group_size, D]``."""
    gs = world if group_size is None else group_size
    key = ("a2a_merge", world, gs)
    if key in _OPS:
        return _OPS[key]

    import functools

    import jax
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.attention.pallas.mla_sparse.kv_shard import merge_partials_a2a
    from sglang_tpu.oneshot_collectives import _get_mesh
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    mesh = _get_mesh(world)
    specs = (P("model"), P("model"))
    sharded = jax.shard_map(
        functools.partial(merge_partials_a2a, world=world, group_size=gs),
        mesh=mesh,
        in_specs=specs,
        out_specs=P("model"),
        check_vma=False,
    )

    def _wrapped(out: jax.Array, lse: jax.Array) -> jax.Array:
        return sharded(out, lse)

    op_name = (
        f"sglang_tpu_pallas::mla_kv_shard_a2a_merge_tp{world}"
        if gs == world
        else f"sglang_tpu_pallas::mla_kv_shard_a2a_merge_tp{world}_g{gs}"
    )
    op = cpu_export_jax_op(
        op_name,
        _wrapped,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=(P("model"),),
    )
    _OPS[key] = op
    return op


def gather_group_queries_oneshot(
    q: torch.Tensor,
    *,
    rank_input: torch.Tensor,
    world: int,
    group_size: int | None = None,
) -> torch.Tensor:
    """Every subgroup rank's heads of ``q`` [T, heads, D], rank-major: [T, gs * heads, D]."""
    from sglang_tpu.dsa_index_shard_ops import oneshot_gather_rows

    gs = world if group_size is None else group_size
    num_tokens, heads, dim = q.shape
    out = oneshot_gather_rows(
        q.reshape(num_tokens, heads * dim),
        rank_input=rank_input,
        world_size=world,
        group_size=gs,
    )  # [gs, T, heads * D]
    return (
        out.view(gs, num_tokens, heads, dim)
        .transpose(0, 1)
        .reshape(num_tokens, gs * heads, dim)
    )


def build_kv_shard_store_op():
    """Torch op: store this step's tokens on their owners' pages (in place);
    returns a f32[1] token ordered after the store."""
    key = ("store",)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.mla_sparse_fused import store_kv_shard_step

    op_name = "sglang_tpu_pallas::sparse_mla_kv_shard_store"

    def _wrapped(
        new_kv_c: jax.Array,
        new_k_pe: jax.Array,
        cache_nope: jax.Array,
        cache_rope: jax.Array,
        kv_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        role: jax.Array,
        shards: int,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return store_kv_shard_step(
            new_kv_c, new_k_pe, cache_nope, cache_rope, kv_lens, page_indices,
            cu_q_lens, distribution, role, shards=shards,
        )  # fmt: skip

    nope_argnum, rope_argnum = argnums(_wrapped, "cache_nope", "cache_rope")
    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name="jax_sglang_tpu_pallas_sparse_mla_kv_shard_store",
        static_argnums=argnums(_wrapped, "shards"),
        donate_argnums=(nope_argnum, rope_argnum),
        input_output_aliases={nope_argnum: 1, rope_argnum: 2},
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
        role: torch.Tensor,
        shards: int,
    ) -> torch.Tensor:
        with tpu_info_for_cpu_export():
            token, _nope, _rope = jax_kernel(
                new_kv_c, new_k_pe, cache_nope, cache_rope, kv_lens, page_indices,
                cu_q_lens, distribution, role, shards,
            )  # fmt: skip
        return token

    def _fake_impl(new_kv_c: torch.Tensor, *args, **kwargs):
        return new_kv_c.new_empty((1,), dtype=torch.float32)

    custom_op.register_fake(_fake_impl)
    _OPS[key] = custom_op
    return custom_op


def build_kv_shard_pages_op(*, shards: int, page_size: int):
    """Torch op: the copy list of the scratch gathers (mla_shard_gather.live_shard_pages):
    this rank's live local pages of the batch and every role's counts.
    ``(page_indices, kv_lens, cu_q_lens, distribution, role, local_pages, window)``
    -> (pages i32[local_pages], counts i32[shards])."""
    key = ("pages", shards, page_size)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.kernels.mla_shard_gather import live_shard_pages

    op_name = f"sglang_tpu_pallas::mla_shard_pages_s{shards}_p{page_size}"

    def _wrapped(
        page_indices: jax.Array,
        kv_lens: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        role: jax.Array,
        local_pages: int,
        window: int,
    ) -> tuple[jax.Array, jax.Array]:
        return live_shard_pages(
            page_indices, kv_lens, cu_q_lens, distribution, role, shards=shards,
            page_size=page_size, local_pages=local_pages, window=window,
        )  # fmt: skip

    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name="jax_" + op_name.replace("::", "_"),
        static_argnums=argnums(_wrapped, "local_pages", "window"),
        warn_deprecated=False,
    )

    @torch.library.custom_op(op_name, mutates_args=(), device_types=["tpu"])
    def custom_op(
        page_indices: torch.Tensor,
        kv_lens: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        role: torch.Tensor,
        local_pages: int,
        window: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with tpu_info_for_cpu_export():
            pages, counts = jax_kernel(
                page_indices, kv_lens, cu_q_lens, distribution, role, local_pages,
                window,
            )  # fmt: skip
        return pages, counts

    def _fake_impl(
        page_indices, kv_lens, cu_q_lens, distribution, role, local_pages, window
    ):
        return (
            page_indices.new_empty((local_pages,), dtype=torch.int32),
            page_indices.new_empty((shards,), dtype=torch.int32),
        )

    custom_op.register_fake(_fake_impl)
    _OPS[key] = custom_op
    return custom_op


def build_kv_shard_scratch_op(*, world: int, shards: int, ordered: bool = False):
    """Torch op (all ranks of the mesh): the batch's live pages of a page-sharded
    cache gathered into an unsharded scratch on every rank (kernels/mla_shard_gather.py).
    ``(cache_nope, cache_rope, pages, counts, role, dep f32[1])`` -> (scratch_nope,
    scratch_rope); ``pages``/``counts`` from build_kv_shard_pages_op pick the pages
    (a window-limited list gathers only what a look-back reaches); ``dep`` orders
    the call after its producer.

    ``ordered=False``: ``dep`` passes through an optimization barrier, which XLA
    expands before CSE, so a call on the same cache and page list as an earlier
    one is merged into it (and so are identical gathers from its scratch).
    ``ordered=True``: ``dep`` is an operand of the kernel (never read), so the
    call runs after ``dep`` and is never merged."""
    key = ("scratch", world, shards, ordered)
    if key in _OPS:
        return _OPS[key]

    import jax
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.kernels.mla_shard_gather import mla_shard_gather
    from sglang_tpu.oneshot_collectives import _get_mesh
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    def per_device(cache_nope, cache_rope, pages, counts, role, dep):
        if ordered:
            return mla_shard_gather(
                cache_nope, cache_rope, pages, counts, role, shards=shards, order=dep
            )
        # Not before its producer: XLA would otherwise hoist the read of a cache
        # this layer does not write to the program start.
        cache_nope, cache_rope, _ = jax.lax.optimization_barrier(
            (cache_nope, cache_rope, dep)
        )
        return mla_shard_gather(
            cache_nope, cache_rope, pages, counts, role, shards=shards
        )

    mesh = _get_mesh(world)
    specs = (P("model"),) * 6
    sharded = jax.shard_map(
        per_device,
        mesh=mesh,
        in_specs=specs,
        out_specs=(P("model"), P("model")),
        check_vma=False,
    )

    def _wrapped(
        cache_nope: jax.Array,
        cache_rope: jax.Array,
        pages: jax.Array,
        counts: jax.Array,
        role: jax.Array,
        dep: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return sharded(cache_nope, cache_rope, pages, counts, role, dep)

    op = cpu_export_jax_op(
        f"sglang_tpu_pallas::mla_shard_scratch_tp{world}_s{shards}"
        + ("_ordered" if ordered else ""),
        _wrapped,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=(P("model"), P("model")),
    )
    _OPS[key] = op
    return op


def build_kv_shard_scratch_attention_op(merge: bool):
    """Torch op: one window of the step attended over a gathered scratch
    (sparse_mla_scratch_attention). ``merge=False`` returns (out, lse);
    ``merge=True`` also takes the other bank's (out, lse) and returns the merged out."""
    key = ("scratch_attention", merge)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.mla_sparse_fused import (
        sparse_mla_scratch_attention,
        sparse_mla_scratch_attention_merge,
    )

    op_name = "sglang_tpu_pallas::sparse_mla_scratch_attention" + (
        "_merge" if merge else "_lse"
    )

    if merge:

        def _wrapped(
            ql_nope: jax.Array,
            q_pe: jax.Array,
            scratch_nope: jax.Array,
            scratch_rope: jax.Array,
            page_indices: jax.Array,
            window_cu_q_lens: jax.Array,
            distribution: jax.Array,
            rows: jax.Array,
            prev_out: jax.Array,
            prev_lse: jax.Array,
            sm_scale: float,
            k_scale: float,
            shards: int,
        ) -> jax.Array:
            return sparse_mla_scratch_attention_merge(
                ql_nope, q_pe, scratch_nope, scratch_rope, page_indices,
                window_cu_q_lens, distribution, rows, prev_out, prev_lse,
                sm_scale=sm_scale, k_scale=k_scale, shards=shards,
            )  # fmt: skip

    else:

        def _wrapped(
            ql_nope: jax.Array,
            q_pe: jax.Array,
            scratch_nope: jax.Array,
            scratch_rope: jax.Array,
            page_indices: jax.Array,
            window_cu_q_lens: jax.Array,
            distribution: jax.Array,
            rows: jax.Array,
            sm_scale: float,
            k_scale: float,
            shards: int,
        ) -> tuple[jax.Array, jax.Array]:
            return sparse_mla_scratch_attention(
                ql_nope, q_pe, scratch_nope, scratch_rope, page_indices,
                window_cu_q_lens, distribution, rows, sm_scale=sm_scale,
                k_scale=k_scale, shards=shards, return_lse=True,
            )  # fmt: skip

    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name="jax_" + op_name.replace("::", "_"),
        static_argnums=argnums(_wrapped, "sm_scale", "k_scale", "shards"),
        warn_deprecated=False,
    )

    def _call(*args):
        with tpu_info_for_cpu_export():
            return jax_kernel(*args)

    if merge:

        @torch.library.custom_op(op_name, mutates_args=(), device_types=["tpu"])
        def custom_op(
            ql_nope: torch.Tensor,
            q_pe: torch.Tensor,
            scratch_nope: torch.Tensor,
            scratch_rope: torch.Tensor,
            page_indices: torch.Tensor,
            window_cu_q_lens: torch.Tensor,
            distribution: torch.Tensor,
            rows: torch.Tensor,
            prev_out: torch.Tensor,
            prev_lse: torch.Tensor,
            sm_scale: float,
            k_scale: float,
            shards: int,
        ) -> torch.Tensor:
            return _call(
                ql_nope, q_pe, scratch_nope, scratch_rope, page_indices,
                window_cu_q_lens, distribution, rows, prev_out, prev_lse, sm_scale,
                k_scale, shards,
            )  # fmt: skip

        def _fake_impl(ql_nope: torch.Tensor, *args, **kwargs):
            return torch.empty_like(ql_nope)

    else:

        @torch.library.custom_op(op_name, mutates_args=(), device_types=["tpu"])
        def custom_op(
            ql_nope: torch.Tensor,
            q_pe: torch.Tensor,
            scratch_nope: torch.Tensor,
            scratch_rope: torch.Tensor,
            page_indices: torch.Tensor,
            window_cu_q_lens: torch.Tensor,
            distribution: torch.Tensor,
            rows: torch.Tensor,
            sm_scale: float,
            k_scale: float,
            shards: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out, lse = _call(
                ql_nope, q_pe, scratch_nope, scratch_rope, page_indices,
                window_cu_q_lens, distribution, rows, sm_scale, k_scale, shards,
            )  # fmt: skip
            return out, lse

        def _fake_impl(ql_nope: torch.Tensor, *args, **kwargs):
            num_tokens, heads, _ = ql_nope.shape
            return (
                torch.empty_like(ql_nope),
                ql_nope.new_empty((num_tokens, heads), dtype=torch.float32),
            )

    custom_op.register_fake(_fake_impl)
    _OPS[key] = custom_op
    return custom_op


def build_padded_query_op():
    """Torch op: the token split's query, ``[q_nope @ w_kc, rope(q_pe), 0]`` per head in
    the sparse kernel's padded head (attention/pallas/mla_sparse/query_prep.py)."""
    from sglang_tpu.envs import envs

    head_major = envs.SGLANG_TPU_DSA_QUERY_PREP_HEAD_MAJOR.get()
    token_major = head_major and envs.SGLANG_TPU_DSA_QUERY_PREP_TOKEN_MAJOR_OUT.get()
    key = ("padded_query", head_major, token_major)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.mla_sparse.query_prep import (
        absorbed_padded_query,
        padded_head_dim,
    )

    suffix = ("_hmt" if token_major else "_hm") if head_major else ""
    op_name = f"sglang_tpu_pallas::mla_absorbed_padded_query{suffix}"

    def _wrapped(
        q: jax.Array, w_kc: jax.Array, cos_sin: jax.Array, rot: jax.Array
    ) -> jax.Array:
        return absorbed_padded_query(
            q, w_kc, cos_sin, rot, head_major=head_major, token_major_out=token_major
        )

    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_sglang_tpu_pallas_mla_absorbed_padded_query{suffix}",
        warn_deprecated=False,
    )

    @torch.library.custom_op(op_name, mutates_args=(), device_types=["tpu"])
    def custom_op(
        q: torch.Tensor, w_kc: torch.Tensor, cos_sin: torch.Tensor, rot: torch.Tensor
    ) -> torch.Tensor:
        with tpu_info_for_cpu_export():
            return jax_kernel(q, w_kc, cos_sin, rot)

    def _fake_impl(q: torch.Tensor, w_kc: torch.Tensor, cos_sin, rot):
        heads, _, latent = w_kc.shape
        width = padded_head_dim(latent, rot.shape[0])
        return q.new_empty((q.shape[0], heads, width))

    custom_op.register_fake(_fake_impl)
    _OPS[key] = custom_op
    return custom_op


def build_padded_key_query_op():
    """Torch op: build_padded_query_op's query and the latent key's rope part roped
    in the same kernel (query_prep.absorbed_padded_key_query): ``(query, k_pe)``."""
    from sglang_tpu.envs import envs

    head_major = envs.SGLANG_TPU_DSA_QUERY_PREP_HEAD_MAJOR.get()
    token_major = head_major and envs.SGLANG_TPU_DSA_QUERY_PREP_TOKEN_MAJOR_OUT.get()
    key = ("padded_key_query", head_major, token_major)
    if key in _OPS:
        return _OPS[key]

    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.mla_sparse.query_prep import (
        absorbed_padded_key_query,
        padded_head_dim,
    )

    suffix = ("_hmt" if token_major else "_hm") if head_major else ""
    op_name = f"sglang_tpu_pallas::mla_absorbed_padded_key_query{suffix}"

    def _wrapped(q, w_kc, cos_sin, rot, k_pe):
        return absorbed_padded_key_query(
            q, w_kc, cos_sin, rot, k_pe, head_major=head_major,
            token_major_out=token_major,
        )  # fmt: skip

    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_sglang_tpu_pallas_mla_absorbed_padded_key_query{suffix}",
        warn_deprecated=False,
    )

    @torch.library.custom_op(op_name, mutates_args=(), device_types=["tpu"])
    def custom_op(
        q: torch.Tensor,
        w_kc: torch.Tensor,
        cos_sin: torch.Tensor,
        rot: torch.Tensor,
        k_pe: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with tpu_info_for_cpu_export():
            return jax_kernel(q, w_kc, cos_sin, rot, k_pe)

    def _fake_impl(q, w_kc, cos_sin, rot, k_pe):
        heads, _, latent = w_kc.shape
        width = padded_head_dim(latent, rot.shape[0])
        return q.new_empty((q.shape[0], heads, width)), torch.empty_like(k_pe)

    custom_op.register_fake(_fake_impl)
    _OPS[key] = custom_op
    return custom_op


def build_key_rope_op():
    """Torch op: build_padded_heads_query_op(with_key=True)'s roped key alone
    (query_prep.roped_key), for SGLANG_TPU_DSA_QUERY_PREP_KEY_FIRST."""
    key = ("key_rope",)
    if key in _OPS:
        return _OPS[key]

    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.mla_sparse.query_prep import roped_key

    jax_kernel = _torch_pallas.custom_jax_kernel(
        roped_key, name="jax_sglang_tpu_pallas_mla_key_rope", warn_deprecated=False
    )

    @torch.library.custom_op(
        "sglang_tpu_pallas::mla_key_rope", mutates_args=(), device_types=["tpu"]
    )
    def custom_op(
        k_pe: torch.Tensor, cos_sin: torch.Tensor, rot: torch.Tensor
    ) -> torch.Tensor:
        with tpu_info_for_cpu_export():
            return jax_kernel(k_pe, cos_sin, rot)

    def _fake_impl(k_pe, cos_sin, rot):
        return k_pe.new_empty(k_pe.shape, dtype=cos_sin.dtype)

    custom_op.register_fake(_fake_impl)
    _OPS[key] = custom_op
    return custom_op


def build_padded_heads_query_op(with_key: bool):
    """Torch op: build_padded_key_query_op's (with ``with_key``) or
    build_padded_query_op's math, the query head-major
    (query_prep.absorbed_padded_query_heads). It leaves as a ``[T, heads, padded]``
    tensor holding ``[heads, T, padded]`` bytes, for the head-major sparse MLA ops
    (SGLANG_TPU_DSA_HEAD_MAJOR_ATTN) only."""
    key = ("padded_heads_query", with_key)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.mla_sparse.query_prep import (
        absorbed_padded_query_heads,
        padded_head_dim,
    )

    suffix = "k" if with_key else ""
    op_name = f"sglang_tpu_pallas::mla_absorbed_padded_query_heads{suffix}"

    def _heads(q, w_kc, cos_sin, rot, k_pe):
        out, key_out = absorbed_padded_query_heads(
            q, w_kc, cos_sin, rot, k_pe, with_key=with_key
        )
        # Heads and tokens are whole bf16 tiles: the reshape is a bitcast.
        return out.reshape(q.shape[0], w_kc.shape[0], out.shape[-1]), key_out

    if with_key:

        def _wrapped(
            q: jax.Array,
            w_kc: jax.Array,
            cos_sin: jax.Array,
            rot: jax.Array,
            k_pe: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return _heads(q, w_kc, cos_sin, rot, k_pe)

    else:

        def _wrapped(
            q: jax.Array, w_kc: jax.Array, cos_sin: jax.Array, rot: jax.Array
        ) -> jax.Array:
            return _heads(q, w_kc, cos_sin, rot, None)[0]

    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_sglang_tpu_pallas_mla_absorbed_padded_query_heads{suffix}",
        warn_deprecated=False,
    )

    def _query_fake(q, w_kc, rot):
        width = padded_head_dim(w_kc.shape[2], rot.shape[0])
        return q.new_empty((q.shape[0], w_kc.shape[0], width))

    if with_key:

        @torch.library.custom_op(op_name, mutates_args=(), device_types=["tpu"])
        def custom_op(
            q: torch.Tensor,
            w_kc: torch.Tensor,
            cos_sin: torch.Tensor,
            rot: torch.Tensor,
            k_pe: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            with tpu_info_for_cpu_export():
                return jax_kernel(q, w_kc, cos_sin, rot, k_pe)

        custom_op.register_fake(
            lambda q, w_kc, cos_sin, rot, k_pe: (
                _query_fake(q, w_kc, rot),
                torch.empty_like(k_pe),
            )
        )
    else:

        @torch.library.custom_op(op_name, mutates_args=(), device_types=["tpu"])
        def custom_op(
            q: torch.Tensor,
            w_kc: torch.Tensor,
            cos_sin: torch.Tensor,
            rot: torch.Tensor,
        ) -> torch.Tensor:
            with tpu_info_for_cpu_export():
                return jax_kernel(q, w_kc, cos_sin, rot)

        custom_op.register_fake(lambda q, w_kc, cos_sin, rot: _query_fake(q, w_kc, rot))
    _OPS[key] = custom_op
    return custom_op


def build_window_query_unpack_op():
    """Torch op: the token split's queries after a split-0 / concat-0 all-to-all,
    ``[world, rows, heads, d]`` to ``[rows, world * heads, d]`` (unpack_window_queries)."""
    key = ("window_query_unpack",)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.mla_sparse.query_prep import unpack_window_queries

    op_name = "sglang_tpu_pallas::mla_unpack_window_queries"

    def _wrapped(x: jax.Array) -> jax.Array:
        return unpack_window_queries(x)

    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name="jax_sglang_tpu_pallas_mla_unpack_window_queries",
        warn_deprecated=False,
    )

    @torch.library.custom_op(op_name, mutates_args=(), device_types=["tpu"])
    def custom_op(x: torch.Tensor) -> torch.Tensor:
        with tpu_info_for_cpu_export():
            return jax_kernel(x)

    def _fake_impl(x: torch.Tensor):
        world, rows, heads, d = x.shape
        return x.new_empty((rows, world * heads, d))

    custom_op.register_fake(_fake_impl)
    _OPS[key] = custom_op
    return custom_op
