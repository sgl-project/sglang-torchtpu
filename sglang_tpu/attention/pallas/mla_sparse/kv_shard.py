# SPDX-License-Identifier: Apache-2.0
"""Sparse MLA KV sharded by page across a group of attention ranks.

Page id ``g`` of the MLA latent cache lives only on the rank with role
``g % shards``, at physical page ``g // shards``; the DSA indexer caches stay
whole on every rank. A rank attends the candidates on its own pages for every
head of its group and returns a partial output with its log-sum-exp; the
group merges the partials in FP32. The page ids are the allocator's, so the
scheduler and the radix tree see no change.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def mla_page_indices(
    page_indices: jax.Array, *, shards: int, role: int | jax.Array, oob_page: int
) -> jax.Array:
    """This rank's physical MLA page for each page id; ``oob_page`` where another
    rank owns the page, so writers skip it."""
    return jnp.where(page_indices % shards == role, page_indices // shards, oob_page)


def own_shard_entries(
    page_ids: jax.Array,  # i32[num_tokens, topk]; allocator page ids
    token_offset: jax.Array,  # i32[num_tokens, topk]
    is_padding: jax.Array,  # bool[num_tokens, topk]
    *,
    shards: int,
    group: int,
    role: int | jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """This rank's entries (page id = role mod shards) moved to the front of each
    row in their order, at page id // shards; padding marks the rest. ``group``
    consecutive entries share a page, so a group's first entry decides."""
    if shards & (shards - 1):
        raise ValueError(f"kv_shards: shards must be a power of two, got {shards}")
    num_tokens, topk = page_ids.shape
    width = -(-topk // group) * group
    owned = ~is_padding & ((page_ids & (shards - 1)) == role)
    local = jnp.where(owned, page_ids // shards, -1)
    packed = jnp.stack([local, token_offset], axis=-1)
    packed = jnp.pad(packed, ((0, 0), (0, width - topk), (0, 0)), constant_values=-1)
    owned = jnp.pad(owned, ((0, 0), (0, width - topk)))
    packed = compact_left(
        packed.reshape(num_tokens, width // group, group * 2),
        owned.reshape(num_tokens, width // group, group)[..., 0],
    )
    packed = packed.reshape(num_tokens, width, 2)[:, :topk]
    page_ids, token_offset = packed[..., 0], packed[..., 1]
    return page_ids, token_offset, page_ids < 0


def mla_shard_pages(num_pages: int, shards: int) -> int:
    """Physical MLA pages one rank allocates for ``num_pages`` page ids."""
    return -(-num_pages // shards)


def compact_left(values: jax.Array, keep: jax.Array) -> jax.Array:
    """Stable compaction along axis 1: kept entries first, in order, then -1.

    Each kept entry moves left by the number of dropped entries before it.
    Applying the shift one bit at a time from the lowest never lands two kept
    entries on one slot (the shifts never decrease along the row), so every
    stage is a static slice and a select instead of a sort or scatter.
    """
    shift = _inclusive_count(~keep)  # dropped entries up to here
    groups = keep.shape[1]
    bit = 1
    while bit < groups:
        moves = keep & ((shift & bit) != 0)

        def left(x, fill):
            pad = jnp.full(x.shape[:1] + (bit,) + x.shape[2:], fill, x.dtype)
            return jnp.concatenate([x[:, bit:], pad], axis=1)

        arrive = left(moves, False)  # an entry `bit` slots to the right moves here
        stay = keep & ~moves
        values = jnp.where(
            arrive[..., None],
            left(values, -1),
            jnp.where(stay[..., None], values, -1),
        )
        shift = jnp.where(arrive, left(shift, 0), shift)
        keep = arrive | stay
        bit *= 2
    return values


# Widths up to this take the matmul prefix count (a [G, G] bf16 triangle).
_MATMUL_COUNT_MAX_WIDTH = 2048


def _inclusive_count(flags: jax.Array) -> jax.Array:
    """``jnp.cumsum(flags, axis=1)`` for bool ``[N, G]`` as i32. On TPU XLA lowers the
    cumsum to a reduce-window (18 us at [64, 1024]); a 0/1 bf16 matmul with an upper
    triangle accumulates in f32 and is exact for counts below 2**24."""
    assert flags.ndim == 2, flags.shape
    width = flags.shape[1]
    if width > _MATMUL_COUNT_MAX_WIDTH:
        return jnp.cumsum(flags, axis=1, dtype=jnp.int32)
    row = jax.lax.broadcasted_iota(jnp.int32, (width, width), 0)
    col = jax.lax.broadcasted_iota(jnp.int32, (width, width), 1)
    upper = (row <= col).astype(jnp.bfloat16)
    count = jnp.dot(
        flags.astype(jnp.bfloat16), upper, preferred_element_type=jnp.float32
    )
    return count.astype(jnp.int32)


def merge_partials(out: jax.Array, lse: jax.Array) -> jax.Array:
    """Merge ``shards`` partial attentions: ``out`` f32[shards, ..., d] normalized
    per shard, ``lse`` f32[shards, ...] natural-log sums (-inf for an empty shard)."""
    m = jnp.max(lse, axis=0)
    m = jnp.where(jnp.isfinite(m), m, 0.0)
    w = jnp.exp(lse - m)  # 0 for an empty shard
    out = jnp.where(jnp.isfinite(lse)[..., None], out, 0.0)
    num = jnp.sum(w[..., None] * out, axis=0)
    return num / jnp.maximum(jnp.sum(w, axis=0), 1e-30)[..., None]


def merge_two_partials(
    out_a: jax.Array, lse_a: jax.Array, out_b: jax.Array, lse_b: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """One softmax over two disjoint key sets from their normalized outputs
    ``[..., d]`` and natural-log sums ``[...]``: returns (output f32, lse f32).
    The sparse kernel's empty-row lse is a finite floor, so an empty side
    weighs 0 and nothing turns NaN."""
    lse_max = jnp.maximum(lse_a, lse_b)[..., None]
    w_a = jnp.exp(lse_a[..., None] - lse_max)
    w_b = jnp.exp(lse_b[..., None] - lse_max)
    total = w_a + w_b
    out = (out_a.astype(jnp.float32) * w_a + out_b.astype(jnp.float32) * w_b) / total
    return out, (lse_max + jnp.log(total))[..., 0]


def merge_two_partials_lane_dense(
    out_a: jax.Array, lse_a: jax.Array, out_b: jax.Array, lse_b: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """merge_two_partials with each side's weight computed once per (token, head)
    on the ``[...]`` lse behind a barrier; ``[..., 1]`` arrays pad every value to
    a 128-lane row. Not bit-equal (divides the weights, not the sum)."""
    lse_max = jnp.maximum(lse_a, lse_b)
    w_a = jnp.exp(lse_a - lse_max)
    w_b = jnp.exp(lse_b - lse_max)
    total = w_a + w_b
    w_a, w_b = jax.lax.optimization_barrier((w_a / total, w_b / total))
    out = (
        out_a.astype(jnp.float32) * w_a[..., None]
        + out_b.astype(jnp.float32) * w_b[..., None]
    )
    return out, lse_max + jnp.log(total)


# Bytes of one one-shot copy: 2 MiB copies arrived corrupted on tpu7x
# (kernels/oneshot_all_gather.py's measurement).
_ONESHOT_COPY_BYTES = 1 << 20


def merge_partials_a2a(
    out: jax.Array,  # bf16[T, Hg, d]: this rank's partial for every group head
    lse: jax.Array,  # f32[T, Hg]; the kernel's floor where it held no candidate
    *,
    world: int,
    group_size: int | None = None,
) -> jax.Array:  # [T, Hg // group_size, d]
    """Per-device body (inside shard_map over the mesh axis "model"):
    send peer j in this shard group the bf16 partials and f32 lse of its heads in
    one one-shot all-to-all and merge what arrives in f32 (merge_partials)."""
    from sglang_tpu.kernels.oneshot_all_to_all import oneshot_all_to_all

    gs = world if group_size is None else group_size
    num_tokens, group_heads, dim = out.shape
    if out.dtype.itemsize != 2:
        raise ValueError(f"expected 16-bit partials, got {out.dtype}")
    heads = group_heads // gs
    words = jnp.uint16
    send_out = jax.lax.bitcast_convert_type(out, words)
    send_out = send_out.reshape(num_tokens, gs, heads, dim).transpose(1, 0, 2, 3)
    send_lse = jax.lax.bitcast_convert_type(
        lse.reshape(num_tokens, gs, heads).transpose(1, 0, 2), words
    )  # [gs, T, heads, 2]: f32 bits as two half words
    payload = jnp.concatenate(
        [send_out.reshape(gs, -1), send_lse.reshape(gs, -1)], axis=1
    )
    n = payload.shape[1]
    tile = 32 * 128  # whole (rows, 128) tiles of 8- to 32-bit dtypes
    cols = max(tile, _ONESHOT_COPY_BYTES // payload.dtype.itemsize // tile * tile)
    padded = -(-n // tile) * tile
    payload = jnp.pad(payload, ((0, 0), (0, padded - n)))
    recv = jnp.concatenate(
        [
            oneshot_all_to_all(
                payload[:, start : start + cols].reshape(gs, -1, 128),
                world_size=world,
                group_size=gs,
            ).reshape(gs, -1)
            for start in range(0, padded, cols)
        ],
        axis=1,
    )
    split = num_tokens * heads * dim
    parts = jax.lax.bitcast_convert_type(
        recv[:, :split].reshape(gs, num_tokens, heads, dim), out.dtype
    )
    lses = jax.lax.bitcast_convert_type(
        recv[:, split:n].reshape(gs, num_tokens, heads, 2), jnp.float32
    )
    return merge_partials(parts.astype(jnp.float32), lses).astype(out.dtype)
