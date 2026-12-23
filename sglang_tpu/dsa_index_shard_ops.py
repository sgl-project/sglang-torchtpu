# SPDX-License-Identifier: Apache-2.0
"""Torch ops of the DSA indexer on a page-sharded index-key cache
(attention/pallas/dsa_index_shard.py; SGLANG_TPU_DSA_INDEX_KEY_SHARDS)."""

# custom_jax_kernel reads the op wrappers' jax.Array annotations as objects: no
# ``from __future__ import annotations`` here.
import torch

from sglang_tpu.pallas_export import argnums, tpu_info_for_cpu_export

_OPS: dict = {}
# Pallas barrier id of the index-key page gather (list: k3_megakernel/config.py).
INDEX_SHARD_GATHER_COLLECTIVE_ID = 11


def build_index_shard_tables_op(*, shards: int, page_size: int):
    """Torch op: shard_index_tables -> (local_page_indices, local_seq_lens,
    row_lengths, rows_page_indices)."""
    key = ("tables", shards, page_size)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.dsa_index_shard import shard_index_tables

    op_name = f"sglang_tpu_pallas::dsa_index_shard_tables_s{shards}_p{page_size}"

    def _wrapped(
        page_indices: jax.Array,
        kv_lens: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        role: jax.Array,
        num_tokens: int,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return shard_index_tables(
            page_indices, kv_lens, cu_q_lens, distribution, role,
            shards=shards, page_size=page_size, num_tokens=num_tokens,
        )  # fmt: skip

    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name="jax_" + op_name.replace("::", "_"),
        static_argnums=argnums(_wrapped, "num_tokens"),
        warn_deprecated=False,
    )

    @torch.library.custom_op(op_name, mutates_args=(), device_types=["tpu"])
    def custom_op(
        page_indices: torch.Tensor,
        kv_lens: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        role: torch.Tensor,
        num_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with tpu_info_for_cpu_export():
            return tuple(
                jax_kernel(
                    page_indices, kv_lens, cu_q_lens, distribution, role, num_tokens
                )
            )

    def _fake_impl(page_indices, kv_lens, cu_q_lens, distribution, role, num_tokens):
        i32 = torch.int32
        return (
            torch.empty_like(page_indices, dtype=i32),
            torch.empty_like(kv_lens, dtype=i32),
            page_indices.new_empty((num_tokens,), dtype=i32),
            torch.empty_like(page_indices, dtype=i32),
        )

    custom_op.register_fake(_fake_impl)
    _OPS[key] = custom_op
    return custom_op


def build_index_shard_topk_op():
    """Torch op: store the step's own index keys (in place) and return this
    rank's top candidates of each row with their scores (dsa_indexer_step_shard)."""
    key = ("topk",)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.dsa_index_shard import dsa_indexer_step_shard

    op_name = "sglang_tpu_pallas::dsa_index_shard_topk"

    def _wrapped(
        query: jax.Array,
        key: jax.Array,
        head_weights: jax.Array,
        cache_k: jax.Array,
        kv_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        local_page_indices: jax.Array,
        local_seq_lens: jax.Array,
        row_lengths: jax.Array,
        role: jax.Array,
        weight_scale: float,
        topk: int,
        shards: int,
        decode_query_size: int,
        segments: str,
        key_store: str,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return dsa_indexer_step_shard(
            query, key, head_weights, cache_k, kv_lens, page_indices, cu_q_lens,
            distribution, local_page_indices, local_seq_lens, row_lengths, role,
            weight_scale=weight_scale, topk=topk, shards=shards,
            decode_query_size=decode_query_size, segments=segments,
            key_store=key_store,
        )  # fmt: skip

    (cache_argnum,) = argnums(_wrapped, "cache_k")
    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name="jax_" + op_name.replace("::", "_"),
        static_argnums=argnums(
            _wrapped,
            "weight_scale",
            "topk",
            "shards",
            "decode_query_size",
            "segments",
            "key_store",
        ),  # fmt: skip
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
        kv_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        local_page_indices: torch.Tensor,
        local_seq_lens: torch.Tensor,
        row_lengths: torch.Tensor,
        role: torch.Tensor,
        weight_scale: float,
        topk: int,
        shards: int,
        decode_query_size: int,
        segments: str,
        key_store: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with tpu_info_for_cpu_export():
            idx, scores, _cache = jax_kernel(
                query, key, head_weights, cache_k, kv_lens, page_indices, cu_q_lens,
                distribution, local_page_indices, local_seq_lens, row_lengths, role,
                weight_scale, topk, shards, decode_query_size, segments, key_store,
            )  # fmt: skip
        return idx, scores

    def _fake_impl(query: torch.Tensor, *args, **kwargs):
        topk = args[12]
        shape = (query.shape[0], topk)
        return (
            query.new_empty(shape, dtype=torch.int32),
            query.new_empty(shape, dtype=torch.int32),
        )

    custom_op.register_fake(_fake_impl)
    _OPS[key] = custom_op
    return custom_op


def build_index_shard_merge_op():
    """Torch op: merge_shard_topk (the group's top-k by score threshold)."""
    key = ("merge",)
    if key in _OPS:
        return _OPS[key]

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.dsa_index_shard import merge_shard_topk

    op_name = "sglang_tpu_pallas::dsa_index_shard_merge"

    def _wrapped(
        all_scores: jax.Array, own_idx: jax.Array, role: jax.Array, topk: int
    ) -> jax.Array:
        return merge_shard_topk(all_scores, own_idx, role, topk=topk)

    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name="jax_" + op_name.replace("::", "_"),
        static_argnums=argnums(_wrapped, "topk"),
        warn_deprecated=False,
    )

    @torch.library.custom_op(op_name, mutates_args=(), device_types=["tpu"])
    def custom_op(
        all_scores: torch.Tensor, own_idx: torch.Tensor, role: torch.Tensor, topk: int
    ) -> torch.Tensor:
        with tpu_info_for_cpu_export():
            return jax_kernel(all_scores, own_idx, role, topk)

    def _fake_impl(all_scores, own_idx, role, topk):
        return torch.empty_like(own_idx)

    custom_op.register_fake(_fake_impl)
    _OPS[key] = custom_op
    return custom_op


def build_index_key_store_shard_op():
    """Torch op: store the step's own index keys (in place); returns an f32[1]
    token ordered after the store."""
    key = ("store",)
    if key in _OPS:
        return _OPS[key]

    import jax
    import jax.numpy as jnp
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.dsa_index_shard import store_index_keys_shard

    op_name = "sglang_tpu_pallas::dsa_index_key_store_shard"

    def _wrapped(
        key: jax.Array,
        cache_k: jax.Array,
        kv_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        role: jax.Array,
        shards: int,
    ) -> tuple[jax.Array, jax.Array]:
        cache_k = store_index_keys_shard(
            cache_k, key, kv_lens, page_indices, cu_q_lens, distribution, role,
            shards=shards,
        )  # fmt: skip
        return jnp.zeros((1,), jnp.float32), cache_k

    (cache_argnum,) = argnums(_wrapped, "cache_k")
    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name="jax_" + op_name.replace("::", "_"),
        static_argnums=argnums(_wrapped, "shards"),
        donate_argnums=(cache_argnum,),
        input_output_aliases={cache_argnum: 1},
        warn_deprecated=False,
    )

    @torch.library.custom_op(op_name, mutates_args=("cache_k",), device_types=["tpu"])
    def custom_op(
        key: torch.Tensor,
        cache_k: torch.Tensor,
        kv_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        role: torch.Tensor,
        shards: int,
    ) -> torch.Tensor:
        with tpu_info_for_cpu_export():
            token, _cache = jax_kernel(
                key, cache_k, kv_lens, page_indices, cu_q_lens, distribution, role,
                shards,
            )  # fmt: skip
        return token

    def _fake_impl(key: torch.Tensor, *args, **kwargs):
        return key.new_empty((1,), dtype=torch.float32)

    custom_op.register_fake(_fake_impl)
    _OPS[key] = custom_op
    return custom_op


def build_index_key_scratch_op(*, world: int, shards: int):
    """Torch op (all ranks of the mesh): the batch's live index-key pages
    gathered unsharded on every rank, ``(cache_k, pages, counts, role, dep f32[1])
    -> scratch``, the pages picked by attention_pallas_mla_kv_shard's
    build_kv_shard_pages_op; scratch page of page id g:
    scratch_page_indices(g, local_pages = cache_k.shape[0])."""
    key = ("scratch", world, shards)
    if key in _OPS:
        return _OPS[key]

    import jax
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.kernels.mla_shard_gather import shard_page_gather
    from sglang_tpu.oneshot_collectives import _get_mesh
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    def per_device(cache_k, pages, counts, role, dep):
        # After the store: XLA would otherwise hoist the read to the program start.
        cache_k, _ = jax.lax.optimization_barrier((cache_k, dep))
        (scratch,) = shard_page_gather(
            (cache_k,), pages, counts, role, shards=shards,
            collective_id=INDEX_SHARD_GATHER_COLLECTIVE_ID, name="index_shard_gather",
        )  # fmt: skip
        return scratch

    mesh = _get_mesh(world)
    specs = (P("model"),) * 5
    sharded = jax.shard_map(
        per_device, mesh=mesh, in_specs=specs, out_specs=P("model"), check_vma=False
    )

    def _wrapped(
        cache_k: jax.Array,
        pages: jax.Array,
        counts: jax.Array,
        role: jax.Array,
        dep: jax.Array,
    ) -> jax.Array:
        return sharded(cache_k, pages, counts, role, dep)

    op = cpu_export_jax_op(
        f"sglang_tpu_pallas::dsa_index_shard_scratch_tp{world}_s{shards}",
        _wrapped,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=(P("model"),),
    )
    _OPS[key] = op
    return op


def oneshot_gather_rows(
    x: torch.Tensor,
    *,
    rank_input: torch.Tensor,
    world_size: int,
    group_size: int | None = None,
) -> torch.Tensor:
    """``x`` [T, n] of every subgroup rank -> [group_size, T, n] in rank order, by
    one-shot all-gathers of at most 1 MiB per copy (larger copies corrupt on tpu7x)."""
    from sglang_tpu.oneshot_collectives import oneshot_all_gather

    gs = world_size if group_size is None else group_size
    rows = x.shape[0]
    per_call = max(8, ((1 << 20) // max(1, x.shape[1] * x.element_size())) // 8 * 8)
    if rows <= per_call:
        out = oneshot_all_gather(
            x.contiguous(),
            rank_input=rank_input,
            world_size=world_size,
            group_size=gs,
        )
        return out.view(gs, rows, x.shape[1])
    parts = []
    for start in range(0, rows, per_call):
        part = x[start : start + per_call].contiguous()
        out = oneshot_all_gather(
            part, rank_input=rank_input, world_size=world_size, group_size=gs
        )
        parts.append(out.view(gs, part.shape[0], x.shape[1]))
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
