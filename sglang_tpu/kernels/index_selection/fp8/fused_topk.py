# SPDX-License-Identifier: Apache-2.0
"""TensorCore top-k epilogue for the gathered FP8 scorer.

The scorer's masked score rows ([width / 128, 128] f32, VMEM-resident) are
reduced to their top-k logical token IDs without an HBM round trip:

1. Bisection (1-bit 32-step or 2-bit packed uint32 radix 16-step) on an
   order-preserving int32 key finds the k-th score.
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

from sglang_tpu.kernels.index_selection.fp8.pages import TOKENS_PER_ROW

_INT_MIN = -(2**31)
_INT_MAX = 2**31 - 1
# Order-preserving key of -inf: its bits 0xFF800000 ^ 0x7FFFFFFF.
_NEG_INF_KEY = -2139095041
_ID_BYTES = 3
_SUBLANES = 8


def candidate_byte_table(candidate_block_ids: jax.Array, block: int) -> jax.Array:
    """BF16 [rows, 3 * per_row, width / 128] bytes of candidate block ID + 1.

    Entry [byte * per_row + s, r] is byte `byte` of the ID of the block at
    output columns [128 r + block s, 128 r + block (s + 1)); 0 marks padding.
    """
    rows, count = candidate_block_ids.shape
    per_row = TOKENS_PER_ROW // block
    width = pl.cdiv(count * block, TOKENS_PER_ROW) * TOKENS_PER_ROW
    if TOKENS_PER_ROW % block or width // block >= 1 << (8 * _ID_BYTES):
        raise ValueError("Candidate blocks must divide 128 and fit three bytes")
    ids = jnp.pad(
        candidate_block_ids,
        ((0, 0), (0, width // block - count)),
        constant_values=-1,
    )
    ids = jnp.maximum(ids + 1, 0).reshape(rows, width // TOKENS_PER_ROW, per_row)
    ids = ids.transpose(0, 2, 1)
    parts = [(ids >> (8 * byte)) & 255 for byte in range(_ID_BYTES)]
    return jnp.concatenate(parts, axis=1).astype(jnp.bfloat16)


def _mask(x):
    return jnp.where(x, 1.0, 0.0)


def _count(mask):
    """(1, 1) f32 number of set elements; exact below 2^24."""
    rows = jnp.sum(_mask(mask), axis=0, keepdims=True)
    return jnp.sum(rows, axis=1, keepdims=True)


def _count_batch(masks):
    """(len(masks), 1) f32 count of set elements per mask via one cross-lane sum."""
    col_sums = jnp.concatenate(
        [jnp.sum(_mask(m), axis=0, keepdims=True) for m in masks], axis=0
    )
    return jnp.sum(col_sums, axis=1, keepdims=True)


def _pack_sublane_rows(prefixes, lanes, height):
    """Pack row totals (last column of each [height, lanes] prefix) into [P, height] bf16
    with P = ceil(rows / 8) * 8, using only lane-aligned axis-0 slices/concat."""
    rows = len(prefixes)
    padded = pl.cdiv(rows, _SUBLANES) * _SUBLANES
    parts = [p.T[lanes - 1 : lanes, :] for p in prefixes]
    if padded > rows:
        parts.append(jnp.zeros((padded - rows, height), jnp.float32))
    return jnp.concatenate(parts, axis=0).astype(jnp.bfloat16)


def _use_fast_topk() -> bool:
    """SGLANG_TPU_DSV41_IDX_FUSED_TOPK_FAST, read at trace time."""
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_IDX_FUSED_TOPK_FAST.get())


def _use_interleave_topk() -> bool:
    """SGLANG_TPU_DSV41_IDX_FUSED_TOPK_INTERLEAVE, read at trace time."""
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_IDX_FUSED_TOPK_INTERLEAVE.get())


def _dot(a, b):
    return lax.dot(a, b, preferred_element_type=jnp.float32)


def order_keys(scores):
    """Signed int32 keys in FP32 order (-0.0 below +0.0)."""
    bits = lax.bitcast_convert_type(scores, jnp.int32)
    return jnp.where(bits < 0, bits ^ jnp.int32(0x7FFFFFFF), bits)


def _bitonic_merge(chunks):
    """Ascending sort of a bitonic sequence held as (B, 128) int32 chunks."""
    count = len(chunks)
    lane = lax.broadcasted_iota(jnp.int32, (1, TOKENS_PER_ROW), 1)
    distance = count * TOKENS_PER_ROW // 2
    while distance >= TOKENS_PER_ROW:
        step, merged = distance // TOKENS_PER_ROW, list(chunks)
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
                pltpu.roll(values, TOKENS_PER_ROW - distance, 1),
            )
            low = jnp.minimum(values, partner)
            merged.append(jnp.where(upper, jnp.maximum(values, partner), low))
        chunks, distance = merged, distance // 2
    return chunks


def _bitonic_merge_batched(row_values, k, lanes):
    """Sort all rows' bitonic sequences simultaneously in (rows, 128) chunks."""
    stacked = jnp.concatenate(row_values, axis=0)  # [rows, k]
    chunks = [stacked[:, c : c + lanes] for c in range(0, k, lanes)]
    merged = _bitonic_merge(chunks)
    merged = [jnp.where(v == _INT_MAX, -1, v) for v in merged]
    rows = len(row_values)
    return [[ch[r : r + 1, :] for ch in merged] for r in range(rows)]


def bisect_thresholds_1bit(keys_list, k):
    """Exact 32-step batched 1-bit threshold search over signed order keys."""
    rows = len(keys_list)

    def bisect_step(bit_idx, thresholds):
        bit = lax.shift_left(jnp.int32(1), 31 - bit_idx)
        cands = [t | bit for t in thresholds]
        counts = _count_batch(
            [keys_list[r] >= (cands[r] ^ jnp.int32(_INT_MIN)) for r in range(rows)]
        )
        return tuple(
            jnp.where(counts[r : r + 1] >= k, cands[r], thresholds[r])
            for r in range(rows)
        )

    start = tuple(jnp.zeros((1, 1), jnp.int32) for _ in range(rows))
    return lax.fori_loop(0, 32, bisect_step, start)


def bisect_thresholds_radix2(keys_list, k):
    """Exact 16-step 2-bit packed uint32 radix threshold search over signed order keys.

    Resolves 2 bits per pass (4 buckets: d in {0, 1, 2, 3}), packing the counts
    for d in {0, 1, 2, 3} into bytes 0..3 of a single uint32 column accumulator
    (each column has 128 rows <= 128 < 255, so bytes never carry; logical right
    shift extracts unsigned 0..128 cleanly). Halves VMEM scans, axis-0
    reductions, and loop-carried cross-lane reductions versus 1-bit bisection
    while producing bit-identical thresholds on all inputs.
    """
    rows = len(keys_list)
    u_list = [
        (keys_list[r] ^ jnp.int32(_INT_MIN)).astype(jnp.uint32) for r in range(rows)
    ]

    def step(it, state):
        prefixes, rems = state
        shift = (jnp.int32(30) - lax.shift_left(it, jnp.int32(1))).astype(jnp.uint32)
        col_sums = []
        for r in range(rows):
            q = lax.shift_right_logical(u_list[r], shift)
            p_sh = lax.shift_left(prefixes[r].astype(jnp.uint32), jnp.uint32(2))
            diff = q ^ p_sh
            inc = jnp.where(
                diff < jnp.uint32(4),
                lax.shift_left(jnp.uint32(1), lax.shift_left(diff, jnp.uint32(3))),
                jnp.uint32(0),
            )
            col_sums.append(
                jnp.sum(inc.astype(jnp.int32), axis=0, keepdims=True).astype(jnp.uint32)
            )
        rows_b = []
        for cs in col_sums:
            rows_b.append(
                (lax.shift_right_logical(cs, jnp.uint32(8)) & jnp.uint32(0xFF)).astype(
                    jnp.float32
                )
            )
            rows_b.append(
                (lax.shift_right_logical(cs, jnp.uint32(16)) & jnp.uint32(0xFF)).astype(
                    jnp.float32
                )
            )
            rows_b.append(
                lax.shift_right_logical(cs, jnp.uint32(24)).astype(jnp.float32)
            )
        counts = jnp.sum(jnp.concatenate(rows_b, axis=0), axis=1, keepdims=True).astype(
            jnp.int32
        )
        new_p, new_r = [], []
        for r in range(rows):
            c1 = counts[3 * r : 3 * r + 1]
            c2 = counts[3 * r + 1 : 3 * r + 2]
            c3 = counts[3 * r + 2 : 3 * r + 3]
            rem = rems[r]
            c32 = c3 + c2
            c321 = c32 + c1
            dig = jnp.where(
                rem <= c3,
                jnp.int32(3),
                jnp.where(
                    rem <= c32,
                    jnp.int32(2),
                    jnp.where(rem <= c321, jnp.int32(1), jnp.int32(0)),
                ),
            )
            rem_next = jnp.where(
                rem <= c3,
                rem,
                jnp.where(
                    rem <= c32,
                    rem - c3,
                    jnp.where(rem <= c321, rem - c32, rem - c321),
                ),
            )
            new_p.append(lax.shift_left(prefixes[r], jnp.int32(2)) | dig)
            new_r.append(rem_next)
        return tuple(new_p), tuple(new_r)

    init = (
        tuple(jnp.zeros((1, 1), jnp.int32) for _ in range(rows)),
        tuple(jnp.full((1, 1), k, jnp.int32) for _ in range(rows)),
    )
    prefixes, _ = lax.fori_loop(0, 16, step, init)
    return prefixes


def select_rows_from_thresholds(
    keys_list,
    thresholds,
    splits,
    tables,
    *,
    k,
    block,
    visit_order=None,
    batched_bitonic: bool = True,
    direct_pick: bool = False,
    fused_dot: bool = False,
    mxu_lane: bool = False,
):
    """Post-bisection tie resolution, compaction, and batched bitonic merge.

    Preserves exact SparseCore scan-order tie-breaking: skips the 5 tie-prefix
    MXU matmuls via lax.cond whenever no row has ties overflowing k (common
    case on continuous f32 serving scores), reuses row totals instead of
    rescanning chosen masks, and batches bitonic merge across all rows.
    """
    rows = len(keys_list)
    height, lanes = keys_list[0].shape
    per_row = lanes // block
    shift = block.bit_length() - 1
    row = lax.broadcasted_iota(jnp.int32, (height, lanes), 0)
    lane = lax.broadcasted_iota(jnp.int32, (height, lanes), 1)
    column = row * lanes + lane

    def iotas(shape):
        return (lax.broadcasted_iota(jnp.int32, shape, d) for d in (0, 1))

    i, j = iotas((lanes, lanes))
    inclusive_lanes = _mask(i <= j).astype(jnp.bfloat16)
    i, j = iotas((height, height))
    earlier = _visit_positions(
        lax.broadcasted_iota(jnp.int32, (1, height), 1), visit_order, height
    ) < _visit_positions(
        lax.broadcasted_iota(jnp.int32, (height, 1), 0), visit_order, height
    )
    before_rows_t = _mask(earlier).astype(jnp.bfloat16).T
    through_rows_t = _mask(j <= i).astype(jnp.bfloat16).T

    slots = lax.broadcasted_iota(jnp.int32, (1, k), 1)
    sub_rows = lax.broadcasted_iota(jnp.int32, (height, k), 0).astype(jnp.float32)
    sub_lanes = lax.broadcasted_iota(jnp.int32, (lanes, k), 0).astype(jnp.float32)
    sub_blocks = lax.broadcasted_iota(jnp.int32, (per_row, k), 0)
    lane_iota_8 = (
        jnp.concatenate(
            [
                lax.broadcasted_iota(jnp.int32, (1, lanes), 1).astype(jnp.bfloat16),
                jnp.zeros((7, lanes), jnp.bfloat16),
            ],
            axis=0,
        )
        if mxu_lane
        else None
    )
    zeros6 = jnp.zeros((6, height), jnp.bfloat16) if fused_dot else None
    id_rows = _ID_BYTES * per_row

    kths = [thresholds[r] ^ jnp.int32(_INT_MIN) for r in range(rows)]
    above_masks = [keys_list[r] > kths[r] for r in range(rows)]
    tieds = [keys_list[r] == kths[r] for r in range(rows)]
    # Batch above_masks + tieds into one 2*rows (<= 8 sublane) cross-lane reduction.
    above_and_tied = _count_batch(above_masks + tieds)
    above_counts = above_and_tied[:rows]
    tied_counts = above_and_tied[rows:]
    need_tie_break = jnp.any((above_counts + tied_counts) > k)

    def _with_tie_break():
        tied_prefixes = [
            _dot(_mask(tieds[r]).astype(jnp.bfloat16), inclusive_lanes)
            for r in range(rows)
        ]
        tied_totals_t = _pack_sublane_rows(tied_prefixes, lanes, height)
        tied_before_t = _dot(tied_totals_t, before_rows_t)
        out = []
        for r in range(rows):
            tied_before_2d = jnp.broadcast_to(
                tied_before_t[r : r + 1, :], (lanes, height)
            ).T
            tie_rank = tied_prefixes[r] + tied_before_2d
            chosen = above_masks[r] | (
                tieds[r] & (tie_rank <= k - above_counts[r : r + 1])
            )
            out.append(_mask(chosen & (keys_list[r] > _NEG_INF_KEY)))
        return tuple(out)

    def _no_tie_break():
        return tuple(
            _mask((above_masks[r] | tieds[r]) & (keys_list[r] > _NEG_INF_KEY))
            for r in range(rows)
        )

    chosen_f32s = lax.cond(need_tie_break, _with_tie_break, _no_tie_break)
    chosen_prefixes = [
        _dot(chosen_f32s[r].astype(jnp.bfloat16), inclusive_lanes) for r in range(rows)
    ]

    chosen_totals_t = _pack_sublane_rows(chosen_prefixes, lanes, height)
    ends_t = _dot(chosen_totals_t, through_rows_t)  # [P, height] f32
    # Sum chosen_totals_t ([P, 128] -> [P, 1]) in 1 VREG instead of rescanning [4, 128, 128],
    # avoiding any non-zero lane slice on [128, 1].
    total_counts = jnp.sum(chosen_totals_t.astype(jnp.float32), axis=1, keepdims=True)
    first_col_sums = jnp.concatenate(
        [
            jnp.sum(
                jnp.where(column < splits[r], chosen_f32s[r], 0.0),
                axis=0,
                keepdims=True,
            )
            for r in range(rows)
        ],
        axis=0,
    )
    first_counts = jnp.sum(first_col_sums, axis=1, keepdims=True)

    row_values = []
    for r in range(rows):
        rank = chosen_f32s[r] * chosen_prefixes[r]
        totals = jnp.broadcast_to(
            chosen_totals_t[r : r + 1, :].astype(jnp.float32), (lanes, height)
        ).T[:, :1]
        ends = jnp.broadcast_to(ends_t[r : r + 1, :], (lanes, height)).T[:, :1]
        first = first_counts[r : r + 1].astype(jnp.int32)
        second = total_counts[r : r + 1].astype(jnp.int32) - first

        target = jnp.where(
            slots < first,
            slots + 1,
            jnp.where(slots >= k - second, first + k - slots, 0),
        )
        wanted = target.astype(jnp.float32)
        if direct_pick:
            tot_1d = chosen_totals_t[r : r + 1, :].astype(jnp.float32)
            end_1d = ends_t[r : r + 1, :]
            start_1d = end_1d - tot_1d
            starts = jnp.broadcast_to(start_1d, (lanes, height)).T[:, :1]
            pick_bool = (starts < wanted) & (wanted <= ends)
            pick = _mask(pick_bool).astype(jnp.bfloat16)  # [R, k]
            if fused_dot:
                start_i32 = start_1d.astype(jnp.int32)
                start_lo = (start_i32 & jnp.int32(0xFF)).astype(jnp.bfloat16)
                start_hi = lax.shift_right_logical(start_i32, jnp.int32(8)).astype(
                    jnp.bfloat16
                )
                lhs = jnp.concatenate(
                    [
                        rank.T.astype(jnp.bfloat16),
                        tables[r],
                        start_lo,
                        start_hi,
                        zeros6,
                    ],
                    axis=0,
                )
                fused = _dot(lhs, pick)
                lane_ranks = fused[:lanes]
                id_bytes = fused[lanes : lanes + id_rows]
                row_start = (
                    fused[lanes + id_rows : lanes + id_rows + 1]
                    + 256.0 * fused[lanes + id_rows + 1 : lanes + id_rows + 2]
                )
            else:
                row_start = jnp.sum(
                    jnp.where(pick_bool, starts, 0.0), axis=0, keepdims=True
                )
                lane_ranks = _dot(rank.T.astype(jnp.bfloat16), pick)  # [128, k]
                id_bytes = _dot(tables[r], pick)  # [3 * per_row, k]
        else:
            earlier_mask = ends < wanted  # [R, k]
            source_row = jnp.sum(_mask(earlier_mask), axis=0, keepdims=True)
            row_start = jnp.sum(
                jnp.where(earlier_mask, totals, 0.0), axis=0, keepdims=True
            )
            pick = _mask(sub_rows == source_row).astype(jnp.bfloat16)  # [R, k]
            lane_ranks = _dot(rank.T.astype(jnp.bfloat16), pick)  # [128, k]
            id_bytes = _dot(tables[r], pick)  # [3 * per_row, k]

        hit = (lane_ranks == wanted - row_start) & (target > 0)
        if mxu_lane:
            source_lane = _dot(lane_iota_8, _mask(hit).astype(jnp.bfloat16))[:1].astype(
                jnp.int32
            )
        else:
            source_lane = jnp.sum(
                jnp.where(hit, sub_lanes, 0.0), axis=0, keepdims=True
            ).astype(jnp.int32)

        in_row = sub_blocks == (source_lane >> shift)
        if direct_pick:
            packed = (
                id_bytes[:per_row]
                + 256.0 * id_bytes[per_row : 2 * per_row]
                + 65536.0 * id_bytes[2 * per_row : 3 * per_row]
            )
            block_id = (
                jnp.sum(jnp.where(in_row, packed, 0.0), axis=0, keepdims=True).astype(
                    jnp.int32
                )
                - 1
            )
        else:
            block_id = (
                sum(
                    float(256**b)
                    * jnp.sum(
                        jnp.where(
                            in_row, id_bytes[b * per_row : (b + 1) * per_row], 0.0
                        ),
                        axis=0,
                        keepdims=True,
                    )
                    for b in range(_ID_BYTES)
                ).astype(jnp.int32)
                - 1
            )
        logical = block_id * block + (source_lane & (block - 1))
        values = jnp.where((target > 0) & (block_id >= 0), logical, _INT_MAX)
        row_values.append(values)

    if batched_bitonic and rows > 1:
        return _bitonic_merge_batched(row_values, k, lanes)
    return [
        [
            jnp.where(v == _INT_MAX, -1, v)
            for v in _bitonic_merge(
                [vals[:, c : c + lanes] for c in range(0, k, lanes)]
            )
        ]
        for vals in row_values
    ]


def select_rows_accelerated(
    key_buffer,
    splits,
    tables,
    *,
    k,
    block,
    visit_order=None,
    radix2: bool = False,
    batched_bitonic: bool = True,
    active_rows: int | None = None,
    direct_pick: bool = False,
    fused_dot: bool = False,
    mxu_lane: bool = False,
):
    """Accelerated bit-exact TC top-k epilogue."""
    rows = key_buffer.shape[0] if active_rows is None else active_rows
    keys_list = [key_buffer[r] for r in range(rows)]
    thresholds = (
        bisect_thresholds_radix2(keys_list, k)
        if radix2
        else bisect_thresholds_1bit(keys_list, k)
    )
    return select_rows_from_thresholds(
        keys_list,
        thresholds,
        splits[:rows],
        tables[:rows],
        k=k,
        block=block,
        visit_order=visit_order,
        batched_bitonic=batched_bitonic,
        direct_pick=direct_pick,
        fused_dot=fused_dot,
        mxu_lane=mxu_lane,
    )


def _visit_positions(rows, visit_order, height):
    """Where each score row (128 columns) falls in ``visit_order``."""
    if visit_order is None:
        return rows
    # Row runs; the run holding the last column may end inside a row.
    runs = [
        (start // TOKENS_PER_ROW, pl.cdiv(start + size, TOKENS_PER_ROW))
        for start, size in visit_order
    ]
    spans = sorted(runs)
    if (
        any(start % TOKENS_PER_ROW for start, _ in visit_order)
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


def _select_rows_fast(key_buffer, splits, tables, *, k, block, visit_order=None):
    """Fast TensorCore top-k epilogue.

    Batches all ``rows`` cross-lane counts per bisection step over a straight
    32-step loop, packs row totals along sublanes into a lane-aligned
    ``[ceil(rows/8)*8, height]`` BF16 matrix for two MXU prefix passes (dropping
    all ``ones`` dots), and combines ``first`` + ``total`` into one 8-sublane
    cross-lane reduction. Bit-exact to ``select_rows`` and SparseCore top-k.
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
    i, j = iotas((height, height))
    # Transpose of before_rows / through_rows so [P, height] @ [height, height]
    # keeps the lane dimension aligned to 128 everywhere.
    earlier = _visit_positions(
        lax.broadcasted_iota(jnp.int32, (1, height), 1), visit_order, height
    ) < _visit_positions(
        lax.broadcasted_iota(jnp.int32, (height, 1), 0), visit_order, height
    )
    before_rows_t = _mask(earlier).astype(jnp.bfloat16).T
    through_rows_t = _mask(j <= i).astype(jnp.bfloat16).T

    keys_list = [key_buffer[r] for r in range(rows)]

    def bisect_step(bit_idx, thresholds):
        bit = lax.shift_left(jnp.int32(1), 31 - bit_idx)
        cands = [t | bit for t in thresholds]
        counts = _count_batch(
            [keys_list[r] >= (cands[r] ^ jnp.int32(_INT_MIN)) for r in range(rows)]
        )
        return tuple(
            jnp.where(counts[r : r + 1] >= k, cands[r], thresholds[r])
            for r in range(rows)
        )

    start = tuple(jnp.zeros((1, 1), jnp.int32) for _ in range(rows))
    thresholds = lax.fori_loop(0, 32, bisect_step, start)

    slots = lax.broadcasted_iota(jnp.int32, (1, k), 1)
    sub_rows = lax.broadcasted_iota(jnp.int32, (height, k), 0).astype(jnp.float32)
    sub_lanes = lax.broadcasted_iota(jnp.int32, (lanes, k), 0).astype(jnp.float32)
    sub_blocks = lax.broadcasted_iota(jnp.int32, (per_row, k), 0)

    kths = [thresholds[r] ^ jnp.int32(_INT_MIN) for r in range(rows)]
    above_masks = [keys_list[r] > kths[r] for r in range(rows)]
    tieds = [keys_list[r] == kths[r] for r in range(rows)]
    above_counts = _count_batch(above_masks)

    tied_prefixes = [
        _dot(_mask(tieds[r]).astype(jnp.bfloat16), inclusive_lanes) for r in range(rows)
    ]
    tied_totals_t = _pack_sublane_rows(tied_prefixes, lanes, height)
    tied_before_t = _dot(tied_totals_t, before_rows_t)  # [P, height] f32

    chosens = []
    chosen_prefixes = []
    for r in range(rows):
        tied_before_2d = jnp.broadcast_to(
            tied_before_t[r : r + 1, :], (lanes, height)
        ).T
        tie_rank = tied_prefixes[r] + tied_before_2d
        chosen = above_masks[r] | (tieds[r] & (tie_rank <= k - above_counts[r : r + 1]))
        chosen &= keys_list[r] > _NEG_INF_KEY
        chosens.append(chosen)
        chosen_prefixes.append(
            _dot(_mask(chosen).astype(jnp.bfloat16), inclusive_lanes)
        )

    chosen_totals_t = _pack_sublane_rows(chosen_prefixes, lanes, height)
    ends_t = _dot(chosen_totals_t, through_rows_t)  # [P, height] f32
    # Pack first + total counts into one 2*rows (= 8 sublane) cross-lane reduction.
    first_and_total = _count_batch(
        [chosens[r] & (column < splits[r]) for r in range(rows)] + chosens
    )

    selected = []
    for r in range(rows):
        rank = jnp.where(chosens[r], chosen_prefixes[r], 0.0)
        totals = jnp.broadcast_to(
            chosen_totals_t[r : r + 1, :].astype(jnp.float32), (lanes, height)
        ).T[:, :1]
        ends = jnp.broadcast_to(ends_t[r : r + 1, :], (lanes, height)).T[:, :1]
        first = first_and_total[r : r + 1].astype(jnp.int32)
        second = first_and_total[rows + r : rows + r + 1].astype(jnp.int32) - first

        # Slot targets (global ranks from 1): run 1 ascending from slot 0,
        # run 2 descending into the last slots, 0 (empty) between.
        target = jnp.where(
            slots < first,
            slots + 1,
            jnp.where(slots >= k - second, first + k - slots, 0),
        )
        wanted = target.astype(jnp.float32)
        earlier_mask = ends < wanted  # [R, k]
        source_row = jnp.sum(_mask(earlier_mask), axis=0, keepdims=True)
        row_start = jnp.sum(jnp.where(earlier_mask, totals, 0.0), axis=0, keepdims=True)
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


def select_rows(
    key_buffer, splits, tables, *, k, block, visit_order=None, fast: bool | None = None
):
    """Top-k logical IDs of the rows whose keys fill ``key_buffer``.

    Args:
        key_buffer: VMEM int32 [rows, R, 128] `order_keys` of masked scores.
        splits: Per row, the output column where its second candidate run starts.
        tables: Per row, BF16 [3 * 128 / block, R] `candidate_byte_table` rows.
        k: IDs per row, a power of two and a multiple of 128.
        block: Tokens per candidate block.
        visit_order: Column runs (start, size) starting on 128-column rows, in
            the order ties at the k-th score are taken; None: column order.
        fast: When True (or None with SGLANG_TPU_DSV41_IDX_FUSED_TOPK_FAST=1),
            runs the batched straight-32-step + sublane-packed MXU path.

    Returns:
        Per row, k / 128 int32 (1, 128) chunks: valid IDs ascending, then -1.
    """
    if _use_fast_topk() if fast is None else fast:
        return _select_rows_fast(
            key_buffer, splits, tables, k=k, block=block, visit_order=visit_order
        )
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
