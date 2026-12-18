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
"""DEV (V3DEV=srclist): the row tables built from sender-sorted pair lists.

Each shard sorts its own (token, slot) pairs by expert before the exchange
and appends three blocks to its routing message: the sorted pairs' tokens,
their row scales (f32 bits), and every expert's first place in the sorted
list. A routed run (local expert g, source shard s) holds shard s's pairs
for g in the sender's pair order, which is the stable sort's order, so the
run's rows are one contiguous slice of shard s's sorted list. The tables
are filled by one copy per run on the TensorCore, with no scatter.
"""

import os

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .layout import LANES


def message_extra_rows(pairs_per_shard, num_experts):
    """Rows appended to a shard's routing message: tokens, scales, offsets."""
    pair_rows = -(-pairs_per_shard // LANES)
    return 2 * pair_rows + -(-(num_experts + 1) // LANES)


def sender_blocks(
    pair_message, row_scales, *, top_k, message_tokens, pairs_per_shard, num_experts
):
    """The three appended blocks, [extra rows, LANES] int32.

    pair_message: the routing message's index rows (slot-major experts, the
      padding pairs at num_experts). row_scales: [tokens, 1] f32, tokens <=
      message_tokens."""
    pair_rows = -(-pairs_per_shard // LANES)
    key = pair_message[:pair_rows].reshape(-1)
    place = jnp.arange(pair_rows * LANES, dtype=jnp.int32)
    token = place % jnp.int32(message_tokens)
    scales = row_scales.reshape(-1).astype(jnp.float32)
    scales = jnp.pad(scales, (0, message_tokens - scales.shape[0]))
    bits = jnp.tile(lax.bitcast_convert_type(scales, jnp.int32), top_k)
    bits = jnp.pad(bits, (0, pair_rows * LANES - bits.shape[0]))
    _, token_sorted, bits_sorted = lax.sort(
        (key, token, bits), num_keys=1, is_stable=True
    )
    off_rows = -(-(num_experts + 1) // LANES)
    experts = jnp.arange(off_rows * LANES, dtype=jnp.int32)
    offsets = jnp.sum((key[None, :] < experts[:, None]).astype(jnp.int32), axis=1)
    return jnp.concatenate(
        [
            token_sorted.reshape(pair_rows, LANES),
            bits_sorted.reshape(pair_rows, LANES),
            offsets.reshape(off_rows, LANES),
        ],
        axis=0,
    )


def _fill_body(
    run_start_ref,
    push_rows_ref,
    expert_base_ref,
    offsets_ref,
    messages_ref,
    token_out,
    scale_out,
    *,
    num_shards,
    token_row,
    scale_row,
    tokens_per_shard,
    row_block,
    runs,
):
    token_out[...] = jnp.zeros(token_out.shape, jnp.int32)
    scale_out[...] = jnp.zeros(scale_out.shape, jnp.int32)
    lane = lax.broadcasted_iota(jnp.int32, (1, LANES), 1)
    shard_shift = num_shards.bit_length() - 1
    flags = os.environ.get("V3DEV", "").split(",")  # DEV ablations

    last_row = token_out.shape[0] - 1

    # Runs land in increasing row order (expert-major, then source shard), so
    # the open output row stays in registers. Every chunk stores the open row
    # and the row after it unconditionally (a later chunk overwrites a partial
    # row), so a run has no branch and the 8 runs of an expert interleave.
    def merge(state, s, a, b, n):
        q, row_token, row_scale = state
        qa = jnp.right_shift(a, 7)
        ra = a & (LANES - 1)
        shift = (LANES - ra) & (LANES - 1)
        head = lane < LANES - ra

        def fetch(row0):
            r0 = messages_ref[s, pl.ds(row0 + qa, 1), :]
            r1 = messages_ref[s, pl.ds(row0 + qa + 1, 1), :]
            return jnp.where(head, pltpu.roll(r0, shift, 1), pltpu.roll(r1, shift, 1))

        qb = jnp.right_shift(b, 7)
        rb = b & (LANES - 1)
        first = jnp.logical_and(lane >= rb, lane - rb < n)
        second = jnp.logical_and(lane < rb, lane + LANES - rb < n)
        w_token = pltpu.roll(fetch(token_row) + s * jnp.int32(tokens_per_shard), rb, 1)
        w_scale = pltpu.roll(fetch(scale_row), rb, 1)
        moved = qb != q
        zero = jnp.zeros_like(row_token)
        row_token = jnp.where(first, w_token, jnp.where(moved, zero, row_token))
        row_scale = jnp.where(first, w_scale, jnp.where(moved, zero, row_scale))
        next_token = jnp.where(second, w_token, zero)
        next_scale = jnp.where(second, w_scale, zero)
        # At the table's last row there is no row after; store it again.
        past = qb + 1 > last_row
        nq = jnp.minimum(qb + 1, last_row)

        def stores():
            token_out[pl.ds(qb, 1), :] = row_token
            scale_out[pl.ds(qb, 1), :] = row_scale
            token_out[pl.ds(nq, 1), :] = jnp.where(past, row_token, next_token)
            scale_out[pl.ds(nq, 1), :] = jnp.where(past, row_scale, next_scale)

        if "slguard" in flags:
            # DEV (V3DEV=slguard): no store from a run that starts past the table (an empty
            # run at its end): its row qb would be past token_out, into other VMEM
            pl.when(qb <= last_row)(stores)
        else:
            stores()
        spill = rb + n > LANES
        return (
            jnp.where(spill, qb + 1, qb),
            jnp.where(spill, next_token, row_token),
            jnp.where(spill, next_scale, row_scale),
        )

    def expert(g, state):
        runs_of = [
            (
                s,
                push_rows_ref[g, s],
                expert_base_ref[0, g] + run_start_ref[g, s] * row_block,
                offsets_ref[s, g],
            )
            for s in range(num_shards)
        ]
        big = runs_of[0][1]
        for _, count, _, _ in runs_of[1:]:
            big = jnp.maximum(big, count)

        def fast(state):
            for s, count, dst, src in runs_of:
                state = merge(state, s, src, dst, count)
            return state

        def slow(state):
            for s, count, dst, src in runs_of:
                state = lax.fori_loop(
                    0,
                    jnp.right_shift(count + LANES - 1, 7),
                    lambda k, st: merge(
                        st,
                        s,
                        src + k * LANES,
                        dst + k * LANES,
                        jnp.minimum(count - k * LANES, LANES),
                    ),
                    state,
                )
            return state

        if "slabl2" in flags:
            return state
        return lax.cond(big > LANES, slow, fast, state)

    if "slabl1" not in flags:
        zero = jnp.zeros((1, LANES), jnp.int32)
        lax.fori_loop(0, runs // num_shards, expert, (jnp.int32(0), zero, zero))


def fill_row_tables(
    messages,
    run_start,
    push_rows,
    expert_base,
    offsets,
    *,
    token_row,
    scale_row,
    tokens_per_shard,
    table_rows,
    scale_rows,
    row_block,
):
    """(token table [table_rows / LANES, LANES], scale table [scale_rows,
    LANES]) int32 from the gathered routing messages [S, rows, LANES], the
    shard tables' run_start [G, S] (blocks), push_rows [G, S], expert_base
    [1, G] and this shard's experts' sorted-list offsets [S, G]."""
    num_shards = messages.shape[0]
    experts_per_shard = run_start.shape[0]
    assert num_shards & (num_shards - 1) == 0 and table_rows % LANES == 0
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    body = lambda *refs: _fill_body(
        *refs,
        num_shards=num_shards,
        token_row=token_row,
        scale_row=scale_row,
        tokens_per_shard=tokens_per_shard,
        row_block=row_block,
        runs=experts_per_shard * num_shards,
    )
    return pl.pallas_call(
        body,
        out_shape=(
            jax.ShapeDtypeStruct((table_rows // LANES, LANES), jnp.int32),
            jax.ShapeDtypeStruct((scale_rows, LANES), jnp.int32),
        ),
        in_specs=[smem, smem, smem, smem, vmem],
        out_specs=(vmem, vmem),
        name="fused_ep_srclist_tables",
    )(
        run_start.astype(jnp.int32),
        push_rows.astype(jnp.int32),
        expert_base.astype(jnp.int32).reshape(1, -1),
        offsets.astype(jnp.int32),
        messages,
    )
