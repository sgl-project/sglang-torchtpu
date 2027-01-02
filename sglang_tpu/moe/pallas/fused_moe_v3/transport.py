# Adapted from vllm-project/vllm-torchtpu (Apache-2.0), commit 6055553101.
# Source: src/vllm_torchtpu/kernels/fused_moe/v3/transport.py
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
"""The token exchange: every shard's e4m3 token rows and routing message
all-gathered by XLA (the sparse cores run the all-gather; no remote DMA of
the kernels' own), plus the routing message's layout and the all-shard
barrier the FFN kernel runs at its start and end."""

import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .layout import LANES, MESH_AXIS, SUBLANES, device_coords

# The routing message travels as dense (SUBLANES, LANES) tiles of int32.
MESSAGE_LANES = LANES
# Rows per scale tile of the routing message: a tile's row scales become one
# message row.
QUANT_TILE_ROWS = LANES


def all_shards_barrier(num_shards, mesh_axes=(MESH_AXIS,)):
    """A barrier over every shard (peers are not only neighbours)."""
    barrier = pltpu.get_barrier_semaphore()
    for i in range(num_shards):
        pl.semaphore_signal(
            barrier,
            inc=1,
            device_id=device_coords(jnp.int32(i), mesh_axes),
            device_id_type=pl.DeviceIdType.MESH,
        )
    pl.semaphore_wait(barrier, num_shards)


def scale_row_offset(pairs_per_shard):
    """The routing message row where a shard's row scales begin: after its
    routing indices (words [0, pairs_per_shard), slot-major, the padding
    pairs past tokens * top_k routed nowhere), on the next whole row."""
    return -(-pairs_per_shard // MESSAGE_LANES)


def scale_planes(hidden, activation_block):
    """Scale words per token row: one, or hidden // activation_block."""
    return hidden // activation_block if activation_block else 1


def message_rows(tokens_per_shard, pairs_per_shard, n_scales=1):
    """Rows of the [rows, MESSAGE_LANES] int32 routing message one shard
    sends: the routing indices of `pairs_per_shard` pairs (tokens * top_k
    real ones, the rest routed nowhere), then one row per (scale plane,
    quantization tile) holding that tile's tokens' scale words,
    plane-major; padded to whole (SUBLANES, LANES) tiles so each shard's
    block of the gathered rows is a tile-aligned slice."""
    rows = scale_row_offset(pairs_per_shard) + n_scales * quant_tiles(tokens_per_shard)
    return -(-rows // SUBLANES) * SUBLANES


def quant_tile_rows(tokens_per_shard):
    """Rows per quantization tile: QUANT_TILE_ROWS, or the shard's whole
    block when that is smaller. The last tile of a shard whose rows are
    not a whole number of tiles is partial."""
    return min(tokens_per_shard, QUANT_TILE_ROWS)


def quant_tiles(tokens_per_shard):
    """Quantization tiles a shard's rows take, the last one partial when
    the rows are not a whole number of QUANT_TILE_ROWS."""
    return -(-tokens_per_shard // quant_tile_rows(tokens_per_shard))


def gather_rows_and_messages(rows, routing_message, *, scale_base, axis, row_scales):
    """Every shard's rows and routing message, all-gathered.

    Args:
      rows: [tokens_per_shard, hidden] e4m3, the shard's token rows.
      routing_message: [message_rows, MESSAGE_LANES] int32 with the routing
        indices in place and the scale rows (from `scale_base` on) zero.
      scale_base: the routing message row the scales are written from.
      axis: the expert-parallel mesh axis.
      row_scales: [tokens_per_shard, 1] f32, one scale per row (value =
        row * scale), written into the message's scale rows as f32 bits.

    Returns:
      (gathered rows [num_shards * tokens, hidden / LANES, LANES] e4m3,
      routing messages [num_shards, message_rows, MESSAGE_LANES] int32).
    """
    tokens, hidden = rows.shape
    n_tiles = quant_tiles(tokens)
    scales = row_scales.astype(jnp.float32).reshape(-1)
    scales = jnp.pad(scales, (0, n_tiles * QUANT_TILE_ROWS - tokens))
    scale_rows = lax.bitcast_convert_type(scales, jnp.int32).reshape(
        n_tiles, QUANT_TILE_ROWS
    )
    message = lax.dynamic_update_slice_in_dim(
        routing_message, scale_rows, scale_base, axis=0
    )
    gathered = lax.all_gather(
        rows.reshape(tokens, hidden // MESSAGE_LANES, MESSAGE_LANES), axis, tiled=True
    )
    return gathered, lax.all_gather(message, axis)
