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
#
# Adapted for SGLang-TorchTPU from vllm-project/vllm-torchtpu (Apache-2.0).
# Source: src/vllm_torchtpu/kernels/deepseek_v4/streamindex_topk/metadata.py
"""Calculates batch_tile_idx, bq_idx, and bkv_idx metadata for 1D pipeline step schedule."""

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def cp_local_to_global(local_idx, cp_rank, cp_size: int, interleave_c: int):
    """Map a rank-local compressed index to its global compressed position."""
    if cp_size == 1:
        return local_idx
    cycle_c = cp_size * interleave_c
    return (
        (local_idx // interleave_c) * cycle_c
        + cp_rank * interleave_c
        + local_idx % interleave_c
    )


def cp_local_length(global_len, cp_rank, cp_size: int, interleave_c: int):
    """Count compressed positions ``< global_len`` owned by `cp_rank`."""
    if cp_size == 1:
        return global_len
    cycle_c = cp_size * interleave_c
    full = global_len // cycle_c
    rem = global_len - full * cycle_c
    return full * interleave_c + jnp.clip(rem - cp_rank * interleave_c, 0, interleave_c)


def cp_owner_rank(global_idx, cp_size: int, interleave_c: int):
    """Which rank owns global compressed position `global_idx`."""
    if cp_size == 1:
        return jnp.zeros_like(global_idx)
    return (global_idx // interleave_c) % cp_size


def cp_global_to_local(global_idx, cp_size: int, interleave_c: int):
    """Inverse of `cp_local_to_global`, evaluated on the owning rank."""
    if cp_size == 1:
        return global_idx
    cycle_c = cp_size * interleave_c
    return (global_idx // cycle_c) * interleave_c + global_idx % interleave_c


def cp_rank_as_data(cp_axis_name: str, cp_size: int):
    """This shard's index along `cp_axis_name`, without `lax.axis_index`."""
    ranks = jnp.arange(cp_size, dtype=jnp.int32)
    exchanged = lax.all_to_all(ranks, cp_axis_name, 0, 0, tiled=True)
    return lax.dynamic_slice_in_dim(exchanged, 0, 1, axis=0)[0]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class MetadataRef:
    """Ref containers for pipeline step schedule indexing arrays."""

    num_steps: Any
    batch_tile_idx: Any
    bq_idx: Any
    bkv_idx: Any
    # Sorted passes only (``sort_seqs``): the sequence in each tile slot and its
    # KV block count; ``batch_tile_idx`` is then the tile's first slot.
    seq_order: Any = None
    seq_num_bkv: Any = None

    @classmethod
    def create(
        cls,
        num_steps: Any,
        batch_tile_idx: Any,
        bq_idx: Any,
        bkv_idx: Any,
        seq_order: Any = None,
        seq_num_bkv: Any = None,
    ):
        return cls(
            num_steps=num_steps,
            batch_tile_idx=batch_tile_idx,
            bq_idx=bq_idx,
            bkv_idx=bkv_idx,
            seq_order=seq_order,
            seq_num_bkv=seq_num_bkv,
        )

    @property
    def start_seq_idx(self) -> Any:
        """Returns starting sequence index per step (alias for batch_tile_idx)."""
        return self.batch_tile_idx


# Schedule array length: a multiple of _STEP_ALIGN with at least _STEP_SLACK
# entries past the largest possible step count.
_STEP_ALIGN = 128
_STEP_SLACK = 16


def next_power_of_2(x):
    assert x > 0
    return 1 << (x - 1).bit_length()


def generate_max_steps(
    num_seqs: int,
    max_pages_per_seq: int,
) -> int:
    """Calculates upper bound on max_steps based on TPU SMEM capacity."""
    fixed_bytes = (num_seqs + (num_seqs + 1) + (num_seqs * max_pages_per_seq) + 11) * 4

    tpu_info = pltpu.get_tpu_info()
    smem_limit_bytes = tpu_info.smem_capacity_bytes - (32 * 1024)
    smem_limit_bytes //= 2
    available_bytes = max(0, smem_limit_bytes - fixed_bytes)

    bytes_per_step = 12
    max_steps_ub = available_bytes // bytes_per_step

    num_lanes = tpu_info.num_lanes
    max_steps_ub = max(1, max_steps_ub // num_lanes) * num_lanes
    return max_steps_ub


def compute_batched_seq_metadata(
    seq_lens: jax.Array,
    cu_q_lens: jax.Array,
    start_seq_idx: jax.Array | int,
    end_seq_idx: jax.Array | int,
    bq_sz: int,
    bkv_sz: int,
    pages_per_seq: int,
    page_size: int,
    max_num_tokens: int,
    compression_ratio: int = 1,
    static_q_len: int | None = None,
    seq_batch_size: int = 1,
    chunk_token_start: int | tuple[int | None, ...] | None = None,
    chunk_tokens: int | None = None,
    cp_rank: jax.Array | int = 0,
    cp_size: int = 1,
    interleave_c: int = 1,
    sort_seqs: bool = False,
) -> MetadataRef:
    """``sort_seqs`` fills the sequence tiles longest first (``seq_order``), so a
    tile's members need about the same number of KV blocks, and records each
    member's own count (``seq_num_bkv``, 0 for a slot outside the pass): a tile
    runs as many steps as its longest member, so tiles of mixed lengths make the
    short members idle through most of them."""
    max_num_seqs = seq_lens.shape[0]
    max_seq_tiles = pl.cdiv(max_num_seqs, seq_batch_size)

    chunk_starts = (
        chunk_token_start
        if isinstance(chunk_token_start, tuple)
        else (chunk_token_start,)
    )
    num_chunks = len(chunk_starts)
    chunked = chunk_tokens is not None and chunk_starts[0] is not None
    # A sorted tile's members are fetched and written one q block each.
    if sort_seqs and (chunked or seq_batch_size == 1 or static_q_len != bq_sz):
        raise ValueError(
            "sort_seqs needs sequence tiles (seq_batch_size > 1) of one q block"
            " (static_q_len == bq_sz) and no row chunks."
        )

    if static_q_len == 1:
        total_max_bq = max_seq_tiles
    elif static_q_len is not None:
        total_max_bq = max_seq_tiles * max(1, pl.cdiv(static_q_len, bq_sz))
    else:
        max_q_len_ub = next_power_of_2(max_num_tokens)
        total_max_bq = max(1, pl.cdiv(max_q_len_ub, bq_sz)) + max_seq_tiles

    max_kv_pages_per_block = max(1, bkv_sz // page_size) if bkv_sz >= page_size else 1
    max_bkv = max(1, pl.cdiv(pages_per_seq, max_kv_pages_per_block))

    if chunked:
        per_chunk_bq = min(
            total_max_bq,
            pl.cdiv(chunk_tokens, seq_batch_size * bq_sz)
            + min(max_seq_tiles, chunk_tokens),
        )
        req_max_steps = num_chunks * per_chunk_bq * max_bkv
    else:
        req_max_steps = total_max_bq * max_bkv
    # Built on the TensorCore per pass and per indexer layer, so keep it short;
    # the slack covers the pipeline's lookahead reads past the last real step.
    max_steps = pl.cdiv(req_max_steps + _STEP_SLACK, _STEP_ALIGN) * _STEP_ALIGN

    is_empty_pass = jnp.greater_equal(start_seq_idx, end_seq_idx)

    def _compute_schedule():
        all_steps = jnp.arange(max_steps, dtype=jnp.int32)
        all_seq_tiles = jnp.arange(max_seq_tiles, dtype=jnp.int32)
        padded_len = max_seq_tiles * seq_batch_size
        pad_size = padded_len - max_num_seqs
        padded_seq_lens = jnp.pad(seq_lens, (0, pad_size))
        starting_seq_tile_idx = all_seq_tiles * seq_batch_size
        is_valid_seq_tile = (starting_seq_tile_idx >= start_seq_idx) & (
            starting_seq_tile_idx < end_seq_idx
        )

        seq_indices = jnp.arange(padded_len, dtype=jnp.int32)
        is_valid_seq = (seq_indices >= start_seq_idx) & (seq_indices < end_seq_idx)
        valid_seq_lens = jnp.where(is_valid_seq, padded_seq_lens, 0)

        local_kv_lens = valid_seq_lens // compression_ratio
        if cp_size > 1:
            local_kv_lens = cp_local_length(
                local_kv_lens, cp_rank, cp_size, interleave_c
            )
        seq_order = seq_num_bkv = None
        if sort_seqs:
            # Sequences outside the pass go last, so its sequences fill the
            # first tiles and the valid tiles stay a prefix.
            seq_order = jnp.argsort(
                -jnp.where(is_valid_seq, local_kv_lens, -1), stable=True
            ).astype(jnp.int32)
            local_kv_lens = local_kv_lens[seq_order]
            num_valid = jnp.sum(is_valid_seq.astype(jnp.int32))
            is_valid_seq_tile = starting_seq_tile_idx < num_valid
            seq_num_bkv = jnp.where(
                seq_indices < num_valid, pl.cdiv(local_kv_lens, bkv_sz), 0
            ).astype(jnp.int32)
        local_kv_lens_all = local_kv_lens.reshape(max_seq_tiles, seq_batch_size)
        max_kv_lens = jnp.max(local_kv_lens_all, axis=-1)
        # A tile with no compressed KV runs no step: its rows see no position,
        # so no score of theirs is read.
        s_num_bkv = jnp.where(
            is_valid_seq_tile,
            pl.cdiv(max_kv_lens, bkv_sz),
            0,
        ).astype(jnp.int32)

        if static_q_len is not None:
            s_num_bq = jnp.full(
                (max_seq_tiles,),
                jnp.maximum(1, pl.cdiv(static_q_len, bq_sz)),
                dtype=jnp.int32,
            )
        else:
            q_lens_all = (cu_q_lens[1:] - cu_q_lens[:-1]).reshape(
                max_seq_tiles, seq_batch_size
            )
            max_q_lens = jnp.max(q_lens_all, axis=-1)
            s_num_bq = jnp.maximum(1, pl.cdiv(max_q_lens, bq_sz)).astype(jnp.int32)

        if chunked:
            bq_span = seq_batch_size * bq_sz
            tile_first_seq = jnp.minimum(starting_seq_tile_idx, max_num_seqs)
            tile_last_seq = jnp.minimum(
                starting_seq_tile_idx + seq_batch_size, max_num_seqs
            )
            tile_tok_start = cu_q_lens[tile_first_seq][None, :]
            tile_tok_end = cu_q_lens[tile_last_seq][None, :]
            chunk_start = jnp.asarray(chunk_starts, dtype=jnp.int32)[:, None]
            lo = jnp.clip(chunk_start, tile_tok_start, tile_tok_end)
            hi = jnp.clip(chunk_start + chunk_tokens, tile_tok_start, tile_tok_end)
            num_bq = pl.cdiv(hi - lo, bq_span).astype(jnp.int32)
        else:
            num_bq = s_num_bq[None, :]

        seg_num_bkv = jnp.tile(s_num_bkv, num_chunks)
        seg_seq_tiles = jnp.tile(all_seq_tiles, num_chunks)
        seg_num_steps = num_bq.reshape(-1) * seg_num_bkv
        seg_start_step_id = jnp.cumulative_sum(seg_num_steps, include_initial=True)

        # Each step takes the value of the segment it falls in. Segments own
        # contiguous, increasing step ranges, so scatter each segment's change at
        # its first step and prefix-sum over the steps: O(segments + steps), not
        # an O(segments * steps) ownership mask. A TPU scatter costs the same at
        # any size, so one scatter carries (num_bkv, seq_tile, parity) packed
        # linearly; parity flips at every non-empty segment, marking its first step.
        seg_parity = jnp.cumulative_sum((seg_num_steps > 0).astype(jnp.int32)) & 1
        tile_mult = 2 * max_seq_tiles
        seg_packed = seg_num_bkv * tile_mult + seg_seq_tiles * 2 + seg_parity
        change = seg_packed - jnp.pad(seg_packed[:-1], (1, 0))
        packed = jnp.zeros((max_steps,), jnp.int32)
        packed = packed.at[seg_start_step_id[:-1]].add(change, mode="drop")
        live_step = all_steps < seg_start_step_id[-1]
        packed = jnp.where(live_step, jnp.cumsum(packed), 0)

        parity = packed & 1
        is_first = (all_steps == 0) | (parity != jnp.pad(parity[:-1], (1, 0)))
        first_step = jax.lax.cummax(jnp.where(is_first, all_steps, 0))
        first_step = jnp.where(live_step, first_step, 0)
        batch_tile_idx = packed // 2 % max_seq_tiles * seq_batch_size
        # Local step index within the segment's sequence tile.
        tile_step_id = all_steps - first_step
        # KV blocks per step for the step's segment; row = tile_step_id // width,
        # col = tile_step_id % width. jnp.maximum(1, ...) guards inactive steps.
        nbkv_per_step_id = packed // tile_mult

        bq_idx = jnp.maximum(0, tile_step_id // jnp.maximum(1, nbkv_per_step_id))
        bkv_idx = jnp.maximum(0, tile_step_id % jnp.maximum(1, nbkv_per_step_id))

        chunk_num_steps = jnp.sum(
            seg_num_steps.reshape(num_chunks, max_seq_tiles), axis=1
        )

        return MetadataRef.create(
            num_steps=chunk_num_steps,
            batch_tile_idx=batch_tile_idx,
            bq_idx=bq_idx,
            bkv_idx=bkv_idx,
            seq_order=seq_order,
            seq_num_bkv=seq_num_bkv,
        )

    # Select, not lax.cond: a cond-free schedule lets XLA share it between
    # layers that run the same pass. An empty pass gets all zeros.
    sched = _compute_schedule()
    return jax.tree.map(lambda x: jnp.where(is_empty_pass, jnp.zeros_like(x), x), sched)


def compute_metadata(
    seq_lens: jax.Array,
    cu_q_lens: jax.Array,
    start_seq_idx: jax.Array | int,
    end_seq_idx: jax.Array | int,
    bq_sz: int,
    bkv_sz: int,
    pages_per_seq: int,
    page_size: int,
    max_num_tokens: int,
    compression_ratio: int = 1,
    static_q_len: int | None = None,
    seq_batch_size: int = 1,
    chunk_token_start: int | tuple[int | None, ...] | None = None,
    chunk_tokens: int | None = None,
    cp_rank: jax.Array | int = 0,
    cp_size: int = 1,
    interleave_c: int = 1,
    sort_seqs: bool = False,
) -> MetadataRef:
    """Unified metadata calculation for batch_tile_idx, bq_idx, and bkv_idx."""
    return compute_batched_seq_metadata(
        seq_lens=seq_lens,
        cu_q_lens=cu_q_lens,
        start_seq_idx=start_seq_idx,
        end_seq_idx=end_seq_idx,
        bq_sz=bq_sz,
        bkv_sz=bkv_sz,
        pages_per_seq=pages_per_seq,
        page_size=page_size,
        max_num_tokens=max_num_tokens,
        compression_ratio=compression_ratio,
        static_q_len=static_q_len,
        seq_batch_size=seq_batch_size,
        chunk_token_start=chunk_token_start,
        chunk_tokens=chunk_tokens,
        cp_rank=cp_rank,
        cp_size=cp_size,
        interleave_c=interleave_c,
        sort_seqs=sort_seqs,
    )
