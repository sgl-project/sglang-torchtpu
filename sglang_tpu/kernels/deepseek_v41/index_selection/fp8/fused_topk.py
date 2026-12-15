"""TensorCore top-k epilogue for the gathered FP8 scorer (A-740).

The scorer's masked score rows ([width / 128, 128] f32, VMEM-resident) are
reduced to their top-k logical token IDs without an HBM round trip:

1. 32-step bisection on an order-preserving int32 key finds the k-th score.
2. Ties at it are taken in a given visit order (the SparseCore top-k's scan
   order, so both pick the same IDs) or column order; -inf is never selected.
3. Winners are compacted by a two-level gather: score row by an exclusive
   prefix of row totals, lane by in-row rank; both are one-hot MXU passes
   over values exact in BF16. The same row pass gathers the row's candidate
   block IDs, split into bytes.
4. Each row's two candidate runs (column order is ascending logical order
   within each) are laid out as [run 1 ascending | pad | run 2 descending], a
   bitonic sequence, and a bitonic merge sorts them.
"""

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .cache import PAGE_RECORDS

_INT_MIN = -(2**31)
_INT_MAX = 2**31 - 1
# Order-preserving key of -inf: its bits 0xFF800000 ^ 0x7FFFFFFF.
_NEG_INF_KEY = -2139095041
_ID_BYTES = 3


def candidate_byte_table(candidate_block_ids: jax.Array, block: int) -> jax.Array:
    """BF16 [rows, 3 * per_row, width / 128] bytes of candidate block ID + 1.

    Entry [byte * per_row + s, r] is byte `byte` of the ID of the block at
    output columns [128 r + block s, 128 r + block (s + 1)); 0 marks padding.
    """
    rows, count = candidate_block_ids.shape
    per_row = PAGE_RECORDS // block
    width = pl.cdiv(count * block, PAGE_RECORDS) * PAGE_RECORDS
    if PAGE_RECORDS % block or width // block >= 1 << (8 * _ID_BYTES):
        raise ValueError("Candidate blocks must divide 128 and fit three bytes")
    ids = jnp.pad(
        candidate_block_ids,
        ((0, 0), (0, width // block - count)),
        constant_values=-1,
    )
    ids = jnp.maximum(ids + 1, 0).reshape(rows, width // PAGE_RECORDS, per_row)
    ids = ids.transpose(0, 2, 1)
    parts = [(ids >> (8 * byte)) & 255 for byte in range(_ID_BYTES)]
    return jnp.concatenate(parts, axis=1).astype(jnp.bfloat16)


def _mask(x):
    return jnp.where(x, 1.0, 0.0)


def _count(mask):
    """(1, 1) f32 number of set elements; exact below 2^24."""
    rows = jnp.sum(_mask(mask), axis=0, keepdims=True)
    return jnp.sum(rows, axis=1, keepdims=True)


def _dot(a, b):
    return lax.dot(a, b, preferred_element_type=jnp.float32)


def order_keys(scores):
    """Signed int32 keys in FP32 order (-0.0 below +0.0)."""
    bits = lax.bitcast_convert_type(scores, jnp.int32)
    return jnp.where(bits < 0, bits ^ jnp.int32(0x7FFFFFFF), bits)


def _bitonic_merge(chunks):
    """Ascending sort of a bitonic sequence held as (1, 128) int32 chunks."""
    count = len(chunks)
    lane = lax.broadcasted_iota(jnp.int32, (1, PAGE_RECORDS), 1)
    distance = count * PAGE_RECORDS // 2
    while distance >= PAGE_RECORDS:
        step, merged = distance // PAGE_RECORDS, list(chunks)
        for c in range(count):
            if not c & step:
                low, high = chunks[c], chunks[c + step]
                merged[c] = jnp.minimum(low, high)
                merged[c + step] = jnp.maximum(low, high)
        chunks, distance = merged, distance // 2
    while distance:
        # Pick the rotation that brings lane ^ distance here, whatever the
        # rotation direction.
        forward = pltpu.roll(lane, distance, 1) == (lane ^ distance)
        upper = (lane & distance) != 0
        merged = []
        for values in chunks:
            partner = jnp.where(
                forward,
                pltpu.roll(values, distance, 1),
                pltpu.roll(values, PAGE_RECORDS - distance, 1),
            )
            low = jnp.minimum(values, partner)
            merged.append(jnp.where(upper, jnp.maximum(values, partner), low))
        chunks, distance = merged, distance // 2
    return chunks


def _visit_positions(rows, visit_order, height):
    """Where each score row (128 columns) falls in ``visit_order``."""
    if visit_order is None:
        return rows
    # Row runs; the run holding the last column may end inside a row.
    runs = [
        (start // PAGE_RECORDS, pl.cdiv(start + size, PAGE_RECORDS))
        for start, size in visit_order
    ]
    spans = sorted(runs)
    if (
        any(start % PAGE_RECORDS for start, _ in visit_order)
        or spans[0][0] != 0
        or spans[-1][1] != height
        or any(a[1] != b[0] for a, b in zip(spans, spans[1:]))
    ):
        raise ValueError("Tie visit order must tile the score rows in 128 columns")
    positions, base = rows, 0
    for first, end in runs:
        if first != base:  # a run already in place needs no move
            inside = (rows >= first) & (rows < end)
            positions = jnp.where(inside, rows + (base - first), positions)
        base += end - first
    return positions


def select_rows(key_buffer, splits, tables, *, k, block, visit_order=None):
    """Top-k logical IDs of the rows whose keys fill ``key_buffer``.

    Args:
        key_buffer: VMEM int32 [rows, R, 128] `order_keys` of masked scores.
        splits: Per row, the output column where its second candidate run starts.
        tables: Per row, BF16 [3 * 128 / block, R] `candidate_byte_table` rows.
        k: IDs per row, a power of two and a multiple of 128.
        block: Tokens per candidate block.
        visit_order: Column runs (start, size) starting on 128-column rows, in
            the order ties at the k-th score are taken; None: column order.

    Returns:
        Per row, k / 128 int32 (1, 128) chunks: valid IDs ascending, then -1.
    """
    rows, height, lanes = key_buffer.shape
    per_row = lanes // block
    shift = block.bit_length() - 1
    row = lax.broadcasted_iota(jnp.int32, (height, lanes), 0)
    lane = lax.broadcasted_iota(jnp.int32, (height, lanes), 1)
    column = row * lanes + lane

    def iotas(shape):
        return (lax.broadcasted_iota(jnp.int32, shape, d) for d in (0, 1))

    # 0/1 BF16 operands: every prefix count below is an exact MXU pass.
    i, j = iotas((lanes, lanes))
    inclusive_lanes = _mask(i <= j).astype(jnp.bfloat16)
    ones = jnp.ones((lanes, lanes), jnp.bfloat16)
    i, j = iotas((height, height))
    # Ties are ranked within a score row by lane, across rows by visit order;
    # positions on one row and one column of indices, then one broadcast compare.
    earlier = _visit_positions(
        lax.broadcasted_iota(jnp.int32, (1, height), 1), visit_order, height
    ) < _visit_positions(
        lax.broadcasted_iota(jnp.int32, (height, 1), 0), visit_order, height
    )
    before_rows = _mask(earlier).astype(jnp.bfloat16)
    through_rows = _mask(j <= i).astype(jnp.bfloat16)

    def bisect(i, thresholds):
        # Thresholds live in unsigned order (key ^ INT_MIN), one bit per step.
        bit = lax.shift_left(jnp.int32(1), 31 - i)
        updated = []
        for r, threshold in enumerate(thresholds):
            candidate = threshold | bit
            enough = _count(key_buffer[r] >= (candidate ^ jnp.int32(_INT_MIN))) >= k
            updated.append(jnp.where(enough, candidate, threshold))
        return tuple(updated)

    start = tuple(jnp.zeros((1, 1), jnp.int32) for _ in range(rows))
    thresholds = lax.fori_loop(0, 32, bisect, start)

    slots = lax.broadcasted_iota(jnp.int32, (1, k), 1)
    sub_rows = lax.broadcasted_iota(jnp.int32, (height, k), 0).astype(jnp.float32)
    sub_lanes = lax.broadcasted_iota(jnp.int32, (lanes, k), 0).astype(jnp.float32)
    sub_blocks = lax.broadcasted_iota(jnp.int32, (per_row, k), 0)
    selected = []
    for r, threshold in enumerate(thresholds):
        key = key_buffer[r]
        kth = threshold ^ jnp.int32(_INT_MIN)
        above, tied = key > kth, key == kth
        # Ties at the k-th score in visit order; never -inf.
        tied_bits = _mask(tied).astype(jnp.bfloat16)
        tie_rank = _dot(tied_bits, inclusive_lanes) + _dot(
            before_rows, _dot(tied_bits, ones).astype(jnp.bfloat16)
        )
        chosen = above | (tied & (tie_rank <= k - _count(above)))
        chosen &= key > _NEG_INF_KEY

        chosen_bits = _mask(chosen).astype(jnp.bfloat16)
        # In-row rank from 1, 0 off the winners.
        rank = jnp.where(chosen, _dot(chosen_bits, inclusive_lanes), 0.0)
        totals = _dot(chosen_bits, ones)  # row totals in every lane, at most 128
        ends = _dot(through_rows, totals.astype(jnp.bfloat16))[:, :1]  # inclusive
        totals = totals[:, :1]
        first = _count(chosen & (column < splits[r])).astype(jnp.int32)
        second = _count(chosen).astype(jnp.int32) - first

        # Slot targets (global ranks from 1): run 1 ascending from slot 0,
        # run 2 descending into the last slots, 0 (empty) between.
        target = jnp.where(
            slots < first,
            slots + 1,
            jnp.where(slots >= k - second, first + k - slots, 0),
        )
        wanted = target.astype(jnp.float32)
        earlier = ends < wanted  # [R, k]
        source_row = jnp.sum(_mask(earlier), axis=0, keepdims=True)
        row_start = jnp.sum(jnp.where(earlier, totals, 0.0), axis=0, keepdims=True)
        pick = _mask(sub_rows == source_row).astype(jnp.bfloat16)  # [R, k]
        lane_ranks = _dot(rank.T.astype(jnp.bfloat16), pick)  # [128, k]
        hit = (lane_ranks == wanted - row_start) & (target > 0)
        source_lane = jnp.sum(jnp.where(hit, sub_lanes, 0.0), axis=0, keepdims=True)
        source_lane = source_lane.astype(jnp.int32)

        id_bytes = _dot(tables[r], pick)  # [3 * per_row, k]
        in_row = sub_blocks == (source_lane >> shift)
        block_id = sum(
            float(256**b)
            * jnp.sum(
                jnp.where(in_row, id_bytes[b * per_row : (b + 1) * per_row], 0.0),
                axis=0,
                keepdims=True,
            )
            for b in range(_ID_BYTES)
        )
        block_id = block_id.astype(jnp.int32) - 1
        logical = block_id * block + (source_lane & (block - 1))
        values = jnp.where((target > 0) & (block_id >= 0), logical, _INT_MAX)
        merged = _bitonic_merge([values[:, c : c + lanes] for c in range(0, k, lanes)])
        selected.append([jnp.where(v == _INT_MAX, -1, v) for v in merged])
    return selected
