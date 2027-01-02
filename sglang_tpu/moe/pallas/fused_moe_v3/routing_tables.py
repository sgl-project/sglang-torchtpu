# Adapted from vllm-project/vllm-torchtpu (Apache-2.0), commit 6055553101.
# Source: src/vllm_torchtpu/kernels/fused_moe/v3/routing_tables.py
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Host/device routing table interfaces and expert-to-rank mapping for Fused EP MoE v3."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from .layout import ROW_BLOCK, align_up

# The tables pack an arrival position and an alignment slot into one int32
# as position * field + slot. The slots a mesh needs (up to
# (ROW_BLOCK - 1) * (shards - 1)) have to fit under the field, and the
# position above it. ALIGNMENT_SLOT_FIELD is the field of meshes up to 10
# shards; alignment_slot_field() widens it for wider meshes.
ALIGNMENT_SLOT_FIELD = 64
# The widest block the tables bin routed pairs over. The rank pass inside a
# block is quadratic in it.
MAX_ROUTING_BLOCK = 256
# Rows of the count table the FFN kernel takes: rows sent and received,
# the same two in padded rows, and the experts visited. Each row is still
# spread over the shards, and the kernel's scalar core sums it.
COUNT_ROWS = 5


class RoutingTables(NamedTuple):
    """The tables the kernel indexes: per pair, per expert, per push."""

    arrival_row: jax.Array  # [T, K] arrival row of token t's k-th pair
    routed_row: jax.Array  # [T * K] routed row each pair computes on
    run_rows: jax.Array  # [E, num_shards] true rows of expert e for shard d
    run_rows_aligned: jax.Array  # [E, num_shards] padded to ROW_BLOCK
    run_start_aligned: jax.Array  # [E, num_shards] its padded start
    region_rows: jax.Array  # [source, g, dest] rows one push carries
    recv_base: jax.Array  # [dest, source, g] arrival row it lands on
    recv_rows: jax.Array  # [dest] arrival rows a shard receives
    expert_rows_aligned: jax.Array  # [E] padded rows per expert
    expert_base: jax.Array  # [E] routed row each expert starts at
    routed_rows: int  # routed rows one shard is allocated


def routed_rows_bound(num_tokens, top_k, num_experts, tile_rows):
    """Routed rows per shard the no-drop worst case needs: every routed row on
    one shard, the row-block padding of every expert, one tile of
    tail-read window. A whole number of tiles. Part of the built kernel's
    cache key, so a program is compiled per token bucket."""
    return align_up(
        num_tokens * top_k + (ROW_BLOCK - 1) * num_experts + tile_rows, tile_rows
    )


def routing_block(tokens_per_shard, top_k):
    """The widest power-of-two block dividing a shard's routed pairs."""
    block = MAX_ROUTING_BLOCK
    while (tokens_per_shard * top_k) % block:
        block //= 2
    return block


def alignment_slot_field(num_shards):
    """The power-of-two field a mesh's alignment slots pack into: at least
    ALIGNMENT_SLOT_FIELD, and wide enough for the (ROW_BLOCK - 1) *
    (num_shards - 1) slots the widest run can need."""
    slots = (ROW_BLOCK - 1) * (num_shards - 1) + 1
    return max(ALIGNMENT_SLOT_FIELD, 1 << (slots - 1).bit_length())


def visit_order(expert_rows, experts_per_shard):
    """The local experts with rows, most rows first (ties by index), as a
    [G] table whose unvisited tail is never read."""
    order = jnp.arange(experts_per_shard, dtype=jnp.int32)
    key = order - expert_rows.astype(jnp.int32) * experts_per_shard
    return jnp.minimum(
        jnp.argsort(key).astype(jnp.int32), jnp.int32(experts_per_shard - 1)
    )


def shard_counts(routing, expert_rows, shard, *, num_experts, num_shards):
    """The five counts the FFN kernel closes, [COUNT_ROWS, num_shards]
    int32, each
    still spread over the shards: rows sent, rows received, the same two
    in padded rows, and the experts visited."""
    experts_per_shard = num_experts // num_shards
    true_rows = lax.dynamic_slice(
        routing.run_rows,
        (shard * experts_per_shard, 0),
        (experts_per_shard, num_shards),
    ).astype(jnp.int32)
    aligned = lax.dynamic_slice(
        routing.run_rows_aligned,
        (shard * experts_per_shard, 0),
        (experts_per_shard, num_shards),
    ).astype(jnp.int32)
    mine = (jnp.arange(num_shards, dtype=jnp.int32) == shard).astype(jnp.int32)
    other = 1 - mine
    first = (jnp.arange(experts_per_shard, dtype=jnp.int32) == 0).astype(jnp.int32)[
        :, None
    ]
    received = routing.run_rows.sum(axis=0).astype(jnp.int32)
    received_aligned = routing.recv_rows.astype(jnp.int32)
    active = (expert_rows > 0).astype(jnp.int32)[:, None]

    def over_experts(term):
        return term.sum(axis=0, keepdims=True)

    return jnp.concatenate(
        [
            over_experts(true_rows * other[None, :]),
            over_experts(
                (received * mine)[None, :] * first - true_rows * mine[None, :]
            ),
            over_experts(aligned * other[None, :]),
            over_experts(
                (received_aligned * mine)[None, :] * first - aligned * mine[None, :]
            ),
            over_experts(active * mine[None, :]),
        ],
        axis=0,
    ).astype(jnp.int32)
