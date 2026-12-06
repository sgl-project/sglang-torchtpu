# Adapted from vllm-project/vllm-torchtpu (Apache-2.0), commit c78529c; modified.
# Source: src/vllm_torchtpu/megakernel/kimi_k3/kernels/decode_megakernel.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 decode megakernel components."""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, Literal

import jax
import jax.numpy as jnp
from jax import typing as jax_typing
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu

from sglang_tpu.k3_programs._support.logger import init_logger
from sglang_tpu.k3_programs.common import collectives32, pool_alias
from sglang_tpu.k3_programs.common.vmem_pool import VmemPool
from sglang_tpu.k3_programs.kimi_k3 import kernels as kimi
from sglang_tpu.k3_programs.kimi_k3.kernels import (
    dsa_dcp,
    dsa_decode,
    expert_steal,
    mla_dcp,
    token_kernels,
)

logger = init_logger(__name__)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class _PaddedBf16Rows(pool_alias.Reinterpret):
    """Expose active rows while preserving the full native row capacity (a
    multiple of 16 rows)."""

    def _validate_shape(self, shape):
        rows, width = self.shape
        backing_rows = math.prod(shape) // width
        assert len(self.shape) == 2 and width % 128 == 0 and 1 <= rows <= backing_rows
        assert backing_rows * width == math.prod(shape) and backing_rows % 16 == 0, (
            shape,
            self.shape,
        )


# Largest supported decode batch; SCATTER_BATCHES lists the token-scatter batches.
MAX_BATCH = 128
SCATTER_BATCHES = (8, 12, 16, 20, 24, 28, 32, 48, 64, 80, 96, 128)


def _bf16_rows_view(ref, rows, width):
    ref = ref.bitcast(jnp.bfloat16)
    return pool_alias.types.TransformedRef(
        ref.ref,
        (*ref.transforms, _PaddedBf16Rows((rows, width))),
    )


def _dot(x, w):
    batch_size = x.shape[0]
    if batch_size == 1:
        # B1 broadcasts into one 16-row tile instead of zero-padding.
        tiled_x = jnp.broadcast_to(x, (16, x.shape[-1]))
    elif batch_size % 16:
        # Whole native 16-row MXU tiles.
        tiled_x = jnp.pad(x, ((0, -batch_size % 16), (0, 0)))
    else:
        tiled_x = x
    return jax.lax.dot_general(
        tiled_x,
        w,
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )[:batch_size]


def _attention_scores(queries, keys):
    """Multiply partial query rows by a transposed key tile in FP32."""
    row_count = queries.shape[0]
    padded_queries = jnp.pad(queries, ((0, -row_count % 16), (0, 0)))
    return jax.lax.dot_general(
        padded_queries,
        keys,
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )[:row_count]


def _gated_activation(gate, value):
    """Kimi K3 shared/routed expert activation, rounded to BF16."""
    return (
        4 * jnp.tanh(gate / 4) * jax.nn.sigmoid(gate) * 25 * jnp.tanh(value / 25)
    ).astype(jnp.bfloat16)


def _project_routing_scores(
    rank,
    hidden_states,
    routing_projection_vmem,
    routing_scores_vmem,
    send_semaphore,
    receive_semaphore,
    *,
    after_scores=None,
    wait_for_projection_half=None,
):
    """Assemble the raw [batch_size, 1024] router score rows in
    ``routing_scores_vmem``: the 896 expert scores, then 128 zeros.

    Lane 0 of a rank pair owns scores 0-511 and lane 1 scores 512-895 (its
    512 router columns end in 128 of padding). A [1, hidden, 512]
    ``routing_projection_vmem`` holds this rank's half: the rank projects it
    and the pair exchange their score halves. A [2, hidden, 512] one also
    holds the pair peer's half (slot 1, in the peer's layout): the rank
    projects both halves, its own first and each as its owner does, and
    nothing is exchanged. ``wait_for_projection_half(slot)`` waits for a
    slot's copy.
    """
    batch_size = hidden_states.shape[0]
    router_lane = rank % 2

    def project_half(slot, lane):
        scores = _dot(hidden_states, routing_projection_vmem[slot]).reshape(
            batch_size, 512
        )
        # Lane 1's last 128 router columns are padding; in the shared arena
        # they hold stale bytes, so zero their scores.
        column = jax.lax.broadcasted_iota(jnp.int32, scores.shape, 1)
        scores = jnp.where((lane == 0) | (column < 384), scores, 0.0)
        score_half = routing_scores_vmem.at[:, pl.ds(lane * 512, 512)]
        score_half[...] = scores
        return score_half

    if routing_projection_vmem.shape[0] == 2:
        # A two-trip loop keeps one copy of the projection's code.
        @pl.loop(0, 2)
        def project_both_halves(slot):
            wait_for_projection_half(slot)
            project_half(slot, router_lane ^ slot)

        if after_scores is not None:
            after_scores()  # the router projection is consumed
        return


# The steal plan's timing model (expert_steal.modelled_moves) per batch size,
# in tenths of one expert's stream time: a slab's push to the sibling, the
# plan-to-stream lead, a slab's staging copy, the returns' latency. B8 from
# the B1 x7 profile (an expert ~2.45 us; two slabs land 14.2 us after the
# plan, the stream starts ~3.1 us after it, a staging copy ~1.2 us, the
# returns reach the giver ~1.5 us after the receiver's stream); B16 scaled
# to its ~3 us experts (four slabs land in 26.7 us; four returns).
STEAL_TIMING = {8: (29, 13, 5, 6), 16: (22, 11, 4, 8)}
# The steal's persistent scratch (expert_steal.scratch_shapes).
STEAL_PERSISTENT_NAMES = (
    "steal packets",
    "steal packet tables",
    "steal packet send",
    "steal packet receive",
    "steal slab send",
    "steal table copies",
    "steal slab receives",
    "steal errors",
)
# A sorting network for seven inputs: 16 comparators in six layers.
SORT_SEVEN = (
    (0, 6),
    (2, 3),
    (4, 5),
    (0, 2),
    (1, 4),
    (3, 6),
    (0, 1),
    (2, 5),
    (3, 4),
    (1, 2),
    (4, 6),
    (2, 3),
    (4, 5),
    (1, 2),
    (3, 4),
    (5, 6),
)
# A presorted candidate's code: this plus its expert id (FP32 lane sums of
# such codes are exact; one holder sums to [base, 2 * base)).
ROUTE_CODE_BASE = 4096


def _argmax_route_selections(scores_vmem, expert_count):
    """The router's top-k winners as the argmax loop of
    ``_route_hidden_states`` picks them: per selection, every row's argmax
    over the corrected scores in ``scores_vmem`` [batch, 1024] (its selected
    scores become -inf). Returns a tuple of [batch] int32 per selection."""
    expert_ids = jnp.arange(expert_count)[None, :]
    winners_list = []
    for unused_selection in range(16):
        winners = jnp.argmax(scores_vmem[:, :expert_count], axis=1).astype(jnp.int32)
        winner_mask = expert_ids == winners[:, None]
        scores_vmem[:, :expert_count] = jnp.where(
            winner_mask, -jnp.inf, scores_vmem[:, :expert_count]
        )
        winners_list.append(winners)
    return tuple(winners_list)


def _irregular_floats(values):
    """NaN and subnormal elements, from the bits alone."""
    bits = jax.lax.bitcast_convert_type(values, jnp.int32)
    exponent = bits & 0x7F800000
    mantissa = bits & 0x007FFFFF
    return ((exponent == 0) | (exponent == 0x7F800000)) & (mantissa != 0)


def _rows_on_sublanes(mask):
    """``mask`` ([batch] bool) laid out as a lane reduction's result (each
    row's value on its own sublane), from one lane reduction of the
    diagonal: the same values. A mask stacked from scalars lies along lanes,
    and each combination with per-row reduction results (the router's
    winners) would otherwise take a lane gather."""
    batch_size = mask.shape[0]
    rows = jax.lax.broadcasted_iota(jnp.int32, (batch_size, batch_size), 0)
    columns = jax.lax.broadcasted_iota(jnp.int32, (batch_size, batch_size), 1)
    values = jnp.where(mask, 1.0, 0.0)[None, :]
    return jnp.max(jnp.where(rows == columns, values, 0.0), axis=1) > 0


def _presorted_route_selections(scores, *, after_selection):
    """The top-16 winners of the corrected router ``scores`` [batch, 896]
    with one cross-lane reduction on each selection's dependency chain.

    Lane l's seven candidates (experts l, 128 + l, ..., 768 + l) are sorted
    once, descending, with their codes (ROUTE_CODE_BASE + expert). A
    selection takes each row's maximum of the lane heads; the lane holding it
    pops its head, and a lane sum of the holder's code gives the winner.
    Returns (winners, ambiguous): a tuple of [batch] int32 per selection, and
    whether some row (null serving rows too, so every row's routes stay the
    argmax loop's) is not decided by its values alone -- a selection's
    maximum held by more than one candidate (more than one lane head holds
    it, or the holder's next candidate does, which then makes the next
    maximum equal: every maximum must exceed the next, the 16th the 17th),
    or a NaN or subnormal score. Otherwise each argmax of today's loop
    (_argmax_route_selections) has one candidate to pick whatever its tie
    rule (the TPU's within-lane pre-reduce and cross-lane reduction do not
    pick the lowest id), so the winners are the same."""
    batch_size, expert_count = scores.shape
    lists = expert_count // 128
    lanes = jax.lax.broadcasted_iota(jnp.int32, (batch_size, 128), 1)
    values = [scores[:, 128 * j : 128 * (j + 1)] for j in range(lists)]
    codes = [
        (lanes + (ROUTE_CODE_BASE + 128 * j)).astype(jnp.float32) for j in range(lists)
    ]
    irregular = _irregular_floats(values[0])
    for j in range(1, lists):
        irregular |= _irregular_floats(values[j])
    for first, second in SORT_SEVEN:
        swap = values[second] > values[first]
        for family in (values, codes):
            family[first], family[second] = (
                jnp.where(swap, family[second], family[first]),
                jnp.where(swap, family[first], family[second]),
            )
    winners_list = []
    single = jnp.ones((batch_size,), jnp.bool_)
    descending = jnp.ones((batch_size,), jnp.bool_)
    previous = None
    for selection in range(16):
        maximum = jnp.max(values[0], axis=1)
        holder = values[0] == maximum[:, None]
        code = jnp.sum(jnp.where(holder, codes[0], 0.0), axis=1)
        single &= (code >= ROUTE_CODE_BASE) & (code < 2 * ROUTE_CODE_BASE)
        if previous is not None:
            descending &= previous > maximum
        previous = maximum
        winners_list.append(code.astype(jnp.int32) - ROUTE_CODE_BASE)
        for family, empty in ((values, -jnp.inf), (codes, 0.0)):
            for k in range(lists - 1):
                family[k] = jnp.where(holder, family[k + 1], family[k])
            family[-1] = jnp.where(holder, empty, family[-1])
        after_selection(selection)
    descending &= previous > jnp.max(values[0], axis=1)
    regular = jnp.max(jnp.where(irregular, 1.0, 0.0), axis=1) == 0
    decided = single & descending & regular
    # A sublane maximum of the lane-broadcast flags, then one lane to a scalar.
    undecided = jnp.max(
        jnp.broadcast_to(jnp.where(decided, 0.0, 1.0)[:, None], (batch_size, 128)),
        axis=0,
        keepdims=True,
    )
    return tuple(winners_list), undecided[0, 0] > 0


def _route_hidden_states(
    hidden_states,
    routing_projection_vmem,
    routing_bias_ref,
    routing_scores_vmem,
    send_semaphore,
    receive_semaphore,
    *,
    selected_expert_count,
    local_expert_count,
    expert_tensor_parallel,
    on_local_selection,
    after_selection,
    after_scores=None,
    live_rows=None,
    wait_for_projection_half=None,
    steal_planner=None,
    presorted=False,
):
    """Project and select local expert routes through one shared B1/B2 path.

    ``routing_scores_vmem`` is [batch_size, 1024]. Paired ranks exchange their
    512-score halves directly in that padded workspace (or each projects both;
    ``_project_routing_scores``), then every top-k iteration advances all
    batch rows together. Selected local routes are returned as
    [batch_size, top_k] values for scalar SMEM materialization by the caller.

    ``steal_planner`` (the expert steal, expert_steal.StealPlanner) takes
    every selection instead of the ownership pass (inside the top-k loop, so
    its work fills the argmax chain); only the probability totals are
    returned then, with no ``on_local_selection`` calls.

    ``presorted`` selects with
    _presorted_route_selections and reruns the argmax loop
    (_argmax_route_selections) only when that is ambiguous; the winners
    then reach the probability sums and the ownership pass after the top-k,
    in selection order, and ``after_selection`` runs inside the presorted
    top-k. With ``steal_planner`` the planner takes the winners and a
    function is returned that sums the probabilities (the argmax loop's sums
    in its order), gives them to the planner and returns the totals.
    """
    rank = jax.lax.axis_index("tp")
    batch_size = hidden_states.shape[0]
    expert_count = routing_bias_ref.shape[-1]

    _project_routing_scores(
        rank,
        hidden_states,
        routing_projection_vmem,
        routing_scores_vmem,
        send_semaphore,
        receive_semaphore,
        after_scores=after_scores,
        wait_for_projection_half=wait_for_projection_half,
    )

    raw_scores = routing_scores_vmem[:, :expert_count]
    uncorrected_probabilities = jax.nn.sigmoid(raw_scores)
    routing_scores_vmem[:, :expert_count] = (
        uncorrected_probabilities + routing_bias_ref[...]
    )
    selected_experts = jnp.zeros((batch_size, selected_expert_count), jnp.int32)
    selected_probabilities = jnp.zeros((batch_size, selected_expert_count), jnp.float32)
    local_route_counts = jnp.zeros((batch_size,), jnp.int32)
    probability_totals = jnp.zeros((batch_size,), jnp.float32)
    expert_ids = jnp.arange(expert_count)[None, :]
    route_slots = jnp.arange(selected_expert_count)[None, :]
    if presorted:
        if live_rows is not None:
            live_rows = _rows_on_sublanes(live_rows)
            if steal_planner is not None:
                steal_planner.live_rows = live_rows
        presorted_winners, ambiguous = _presorted_route_selections(
            routing_scores_vmem[:, :expert_count], after_selection=after_selection
        )
        selected_winners = jax.lax.cond(
            ambiguous,
            lambda: _argmax_route_selections(routing_scores_vmem, expert_count),
            lambda: presorted_winners,
        )
        after_selection = lambda unused_selection: None  # noqa: E731
        if steal_planner is not None:
            # The plan needs only the winners; the probabilities follow the
            # expert copies (finish_probabilities, called by the MoE).
            for selection in range(selected_expert_count):
                steal_planner.add(selection, selected_winners[selection])

            def finish_probabilities():
                totals = probability_totals
                for selection in range(selected_expert_count):
                    winners = selected_winners[selection]
                    winner_mask = expert_ids == winners[:, None]
                    probabilities = jnp.sum(
                        jnp.where(winner_mask, uncorrected_probabilities, 0), axis=1
                    )
                    totals += probabilities
                    steal_planner.add_probabilities(selection, probabilities)
                if live_rows is not None:
                    totals = jnp.where(live_rows, totals, 1.0)
                return totals

            return finish_probabilities
    # Only top-k rank is sequential. Every score reduction and ownership
    # operation carries the leading batch dimension with no per-row control.
    for selection in range(selected_expert_count):
        winners = jnp.argmax(routing_scores_vmem[:, :expert_count], axis=1).astype(
            jnp.int32
        )
        winner_mask = expert_ids == winners[:, None]
        probabilities = jnp.sum(
            jnp.where(winner_mask, uncorrected_probabilities, 0), axis=1
        )
        probability_totals += probabilities
        if not presorted:
            routing_scores_vmem[:, :expert_count] = jnp.where(
                winner_mask, -jnp.inf, routing_scores_vmem[:, :expert_count]
            )

        counts_before_selection = local_route_counts
        owned_locally = (
            winners // local_expert_count
            == expert_steal.owned_expert_group(rank, expert_tensor_parallel, True)
        )
        if live_rows is not None:
            owned_locally &= live_rows
        destination_mask = owned_locally[:, None] & (
            route_slots == counts_before_selection[:, None]
        )
        selected_experts = jnp.where(
            destination_mask,
            (winners % local_expert_count)[:, None],
            selected_experts,
        )
        selected_probabilities = jnp.where(
            destination_mask,
            probabilities[:, None],
            selected_probabilities,
        )
        local_route_counts = counts_before_selection + owned_locally.astype(jnp.int32)
        on_local_selection(
            winners, owned_locally, counts_before_selection, selected_experts
        )
        after_selection(selection)

    if live_rows is not None:
        probability_totals = jnp.where(live_rows, probability_totals, 1.0)
    return (
        selected_experts,
        selected_probabilities,
        local_route_counts,
        probability_totals,
    )


def _start_initial_expert_weight_copies(
    selected_experts,
    local_route_counts,
    copy_expert,
    *,
    slot_count,
    already_started,
    group_pending_routes,
    first_staged_expert=None,
    gate_up_first_pair=False,
):
    """Prefetch the first routed experts in their execution order.

    This uses the same cross-row ordering as the expert stream, so it works for
    both shared and divergent routes without specializing on batch size.
    Experts from ``first_staged_expert`` on (stolen experts, read from the
    steal's staging slots) are left to the stream, which waits for their
    slabs first. ``gate_up_first_pair`` issues the first two slots' gate/up
    copies (and scales) before their down copies, then the other slots'
    copies: a first pair of experts waits for both gate/up slabs before
    either down slab.
    """
    selected_expert_count = selected_experts.shape[1]
    route_slots = jnp.arange(selected_expert_count)[None, :]
    processed = jnp.zeros(selected_experts.shape, jnp.bool_)

    def next_expert(completed):
        pending = (route_slots < local_route_counts[:, None]) & ~completed
        rows_with_routes = jnp.any(pending, axis=1)
        current_slots = jnp.sum(completed.astype(jnp.int32), axis=1)
        current_slot_mask = route_slots == current_slots[:, None]
        current_experts = jnp.sum(
            jnp.where(current_slot_mask, selected_experts, 0), axis=1
        )
        minimum_expert = jnp.min(
            jnp.where(
                rows_with_routes,
                current_experts.astype(jnp.float32),
                jnp.inf,
            )
        )
        has_expert = jnp.any(rows_with_routes)
        expert = jnp.where(has_expert, minimum_expert, 0).astype(jnp.int32)
        consumed = (rows_with_routes & (current_experts == expert))[
            :, None
        ] & current_slot_mask
        return expert, consumed, has_expert

    for slot in range(slot_count):
        expert, consumed, has_expert = next_expert(processed)
        start = has_expert & (slot >= already_started)

        @pl.when(start)
        def start_copy(expert=expert, slot=slot):
            _start_async_copies(copy_expert(expert, slot))

        processed |= consumed


# Rows of the grouped expert schedule (_expert_schedule_table).
(
    SCHEDULE_EXPERT,
    SCHEDULE_ROW_COUNT,
    SCHEDULE_ROW,
    SCHEDULE_ROW_MASK_LOW,
    SCHEDULE_ROW_MASK_HIGH,
    SCHEDULE_EXPERT_COUNT,
    SCHEDULE_OWN_COUNT,
) = range(7)


def _expert_schedule_table(selected_experts, local_route_counts, first_stolen=None):
    """The grouped expert loop's schedule as an [8, 128] int32 table.

    Lane k describes the k-th used local expert in ascending id order (the
    grouped loop's pending-route minimum): its id, its row count, its row if
    it has one (else 0) and the low and high bytes of its row bitmask. Lanes
    past the last used expert are zero; every lane of SCHEDULE_EXPERT_COUNT
    holds the used-expert count and, with ``first_stolen`` (the expert
    steal), every lane of SCHEDULE_OWN_COUNT the used experts below it. Each value is an integer below 256 (exact in
    BF16), and each one-hot product sums one nonzero term, so it is exact.
    """
    batch_size, route_count = selected_experts.shape
    lanes = jax.lax.broadcasted_iota(jnp.int32, (1, 128), 1)
    # Invalid routes match no expert (one lane broadcast a route slot).
    routes = jnp.where(
        jax.lax.broadcasted_iota(jnp.int32, (batch_size, route_count), 1)
        < local_route_counts[:, None],
        selected_experts,
        -1,
    )
    routed = jnp.zeros((batch_size, 128), jnp.bool_)
    for route_slot in range(route_count):
        routed |= routes[:, route_slot : route_slot + 1] == lanes
    rows = jax.lax.broadcasted_iota(jnp.int32, (batch_size, 128), 0)

    def row_sum(values):
        # Below 2**16: exact FP32 sublane sums.
        return jnp.sum(
            jnp.where(routed, values, 0).astype(jnp.float32), axis=0, keepdims=True
        ).astype(jnp.int32)

    row_counts = row_sum(1)
    row_masks = row_sum(1 << rows)
    used = row_counts > 0
    positions = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 0)
    experts = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 1)
    # Each used expert's position: the used experts below its id.
    ranks = _dot(
        used.astype(jnp.bfloat16), (positions < experts).astype(jnp.bfloat16)
    ).astype(jnp.int32)
    one_hot = (used & (ranks == positions)).astype(jnp.bfloat16)
    table_rows = jax.lax.broadcasted_iota(jnp.int32, (16, 128), 0)
    values = jnp.zeros((16, 128), jnp.int32)
    for table_row, value in (
        (SCHEDULE_EXPERT, lanes),
        (SCHEDULE_ROW_COUNT, row_counts),
        (SCHEDULE_ROW, jnp.where(row_counts == 1, row_sum(rows), 0)),
        (SCHEDULE_ROW_MASK_LOW, row_masks & 255),
        (SCHEDULE_ROW_MASK_HIGH, row_masks >> 8),
    ):
        values = jnp.where(table_rows == table_row, value, values)
    table = jax.lax.dot_general(
        values.astype(jnp.bfloat16),
        one_hot,
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    expert_count = jnp.sum(used.astype(jnp.float32), axis=1, keepdims=True)
    table = jnp.where(table_rows == SCHEDULE_EXPERT_COUNT, expert_count, table)
    if first_stolen is not None:
        own_count = jnp.sum(
            jnp.where(used & (lanes < first_stolen), 1.0, 0.0), axis=1, keepdims=True
        )
        table = jnp.where(table_rows == SCHEDULE_OWN_COUNT, own_count, table)
    return table[:8].astype(jnp.int32)


def _expert_schedule(staging_vmem, table_smem, semaphore):
    """The schedule's VMEM staging rows, SMEM table and their copy."""
    return SimpleNamespace(
        staging=staging_vmem,
        table=table_smem,
        copy=tpu.make_async_copy(staging_vmem, table_smem, semaphore),
    )


def _start_expert_schedule(
    schedule, selected_experts, local_route_counts, first_stolen=None
):
    """Build the schedule after routing; the expert stream waits for its copy."""
    schedule.staging[...] = _expert_schedule_table(
        selected_experts, local_route_counts, first_stolen
    )
    schedule.copy.start()


def _quantized_expert_dot(
    source,
    packed,
    scales,
    accumulator,
    contraction_size,
    output_size,
    *,
    block_major=False,
    dot_tile=None,
):
    """Multiply by one resident MXFP4 matrix."""
    dot_tile = 0 if dot_tile is None else dot_tile
    accumulator[...] = jnp.zeros(accumulator.shape, jnp.float32)

    split_small_contraction = contraction_size == 768 and block_major
    block_size = 256 if split_small_contraction else min(MXFP4_BLOCK, contraction_size)

    def tile(start, size):
        values = tpu.bitcast(
            packed[pl.ds(pl.multiple_of(start // 8, 8), size // 8), :],
            jnp.float4_e2m1fn,
        ).astype(jnp.float8_e4m3fn)
        if split_small_contraction:
            # The full 24-row view is aligned even though the second static
            # 512-wide tile begins halfway through a 32-row VMEM tile.
            exponents = scales[...][start // 32 : (start + size) // 32, :].astype(
                jnp.uint32
            )
        else:
            exponents = scales[
                pl.ds(pl.multiple_of(start // 32, 32), size // 32), :
            ].astype(jnp.uint32)
        scale = jax.lax.bitcast_convert_type(exponents << 23, jnp.float32)
        activation_alignment = 128 if split_small_contraction else 512
        activation = source[
            :, pl.ds(pl.multiple_of(start, activation_alignment), size)
        ].astype(jnp.bfloat16)
        if dot_tile and not split_small_contraction and size > dot_tile:
            # Split only the masked MXU products. Keep all scale-block partials
            # in block order and perform the same FP32 reduction as
            # the unsplit tile; reducing each subtile separately changes that
            # association and can perturb routing over many decode steps.
            partials = []
            for offset in range(0, size, dot_tile):
                width = min(dot_tile, size - offset)
                mask = (
                    jnp.arange(width // 32)[:, None] == jnp.arange(width)[None, :] // 32
                )
                left = jnp.where(
                    mask[None],
                    activation[:, None, offset : offset + width],
                    jnp.bfloat16(0),
                )
                partials.append(
                    jax.lax.dot_general(
                        left,
                        values[offset : offset + width],
                        (((2,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                )
            partial = jnp.concatenate(partials, axis=1)
            accumulator[...] += jnp.sum(partial * scale[None], axis=1)
            return
        scale_block_mask = (
            jnp.arange(size // 32)[:, None] == jnp.arange(size)[None, :] // 32
        )
        if split_small_contraction and activation.shape[0] == 1:
            # One row: keep the scale blocks in sublanes instead of padding a
            # [blocks, 1, N] partial. Add them sequentially, the order of the
            # major-axis sum below, so both shapes round identically.
            left = jnp.where(scale_block_mask, activation, jnp.bfloat16(0))
            scaled = (
                jax.lax.dot_general(
                    left,
                    values,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                * scale
            )
            total = scaled[0:1]
            for block in range(1, size // 32):
                total = total + scaled[block : block + 1]
            accumulator[...] += total
        else:
            left = jnp.where(
                scale_block_mask[:, None, :],
                activation[None, :, :],
                jnp.bfloat16(0),
            )
            partial = jax.lax.dot_general(
                left,
                values,
                (((2,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            accumulator[...] += jnp.sum(partial * scale[:, None, :], axis=0)

    if split_small_contraction:
        for start in range(0, contraction_size, block_size):
            tile(start, block_size)
    else:

        @pl.loop(0, contraction_size // block_size)
        def full_tile(index):
            tile(index * block_size, block_size)

        if contraction_size % block_size:
            tile(
                contraction_size // block_size * block_size,
                contraction_size % block_size,
            )


def _paired_expert_gate_up(
    source,
    gate_up_vmem,
    gate_up_scale_vmem,
    accumulator,
    first_slot,
    second_slot,
    contraction_size,
    *,
    second_source=None,
    active_capacity=None,
):
    """Run two resident expert gate/up projections.

    With separate compact MXFP4 sources, only the matching row/weight
    products are consumed. Keep cross-expert entries zero while preserving
    each diagonal's scale reduction and tile accumulation order.
    """
    accumulator[...] = jnp.zeros(accumulator.shape, jnp.float32)

    def tile(start, size):
        packed = jnp.concatenate(
            (
                gate_up_vmem[first_slot, pl.ds(start // 8, size // 8), :],
                gate_up_vmem[second_slot, pl.ds(start // 8, size // 8), :],
            ),
            axis=1,
        )
        values = tpu.bitcast(packed, jnp.float4_e2m1fn).astype(jnp.float8_e4m3fn)
        exponents = jnp.concatenate(
            (
                gate_up_scale_vmem[first_slot, pl.ds(start // 32, size // 32), :],
                gate_up_scale_vmem[second_slot, pl.ds(start // 32, size // 32), :],
            ),
            axis=1,
        ).astype(jnp.uint32)
        scale = jax.lax.bitcast_convert_type(exponents << 23, jnp.float32)
        activation = source[:, pl.ds(start, size)].astype(jnp.bfloat16)
        if second_source is not None:
            activation = jnp.concatenate(
                (
                    activation,
                    second_source[:, pl.ds(start, size)].astype(jnp.bfloat16),
                ),
                axis=0,
            )
        scale_block_mask = (
            jnp.arange(size // 32)[:, None] == jnp.arange(size)[None, :] // 32
        )
        left = jnp.where(
            scale_block_mask[None], activation[:, None, :], jnp.bfloat16(0)
        )
        if second_source is not None:
            rows = source.shape[0]
            active = rows if active_capacity is None else active_capacity
            columns = values.shape[1] // 2
            for half in range(2):
                partial = jax.lax.dot_general(
                    left[half * rows : half * rows + active],
                    values[:, half * columns : (half + 1) * columns],
                    (((2,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                result = jnp.sum(
                    partial * scale[None, :, half * columns : (half + 1) * columns],
                    axis=1,
                )
                accumulator[
                    half * rows : (half + 1) * rows,
                    half * columns : (half + 1) * columns,
                ] += (
                    result
                    if active_capacity is None
                    else jnp.pad(result, ((0, rows - active), (0, 0)))
                )
        else:
            partial = jax.lax.dot_general(
                left,
                values,
                (((2,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            accumulator[...] += jnp.sum(partial * scale[None], axis=1)

    # Narrow scaled partials (MXFP4_PAIR_TILE) shorten register live ranges.
    tile_size = MXFP4_PAIR_TILE
    for start in range(0, contraction_size, tile_size):
        tile(start, min(tile_size, contraction_size - start))


def _paired_order_expert_gate_up(
    source, packed, scales, accumulator, contraction_size, tile_size
):
    """Project one expert in the paired gate/up's FP32 accumulation order.

    Pair membership changes when null routes disappear. Tail and overflow
    projections must retain the paired tile's scale reduction and accumulation
    order so an unrelated row cannot change a live expert's rounded result.
    """
    accumulator[...] = jnp.zeros(accumulator.shape, jnp.float32)
    for start in range(0, contraction_size, tile_size):
        size = min(tile_size, contraction_size - start)
        values = tpu.bitcast(
            packed[pl.ds(start // 8, size // 8), :], jnp.float4_e2m1fn
        ).astype(jnp.float8_e4m3fn)
        exponents = scales[pl.ds(start // 32, size // 32), :].astype(jnp.uint32)
        scale = jax.lax.bitcast_convert_type(exponents << 23, jnp.float32)
        activation = source[:, pl.ds(start, size)].astype(jnp.bfloat16)
        mask = jnp.arange(size // 32)[:, None] == jnp.arange(size)[None, :] // 32
        left = jnp.where(mask[None], activation[:, None, :], jnp.bfloat16(0))
        partial = jax.lax.dot_general(
            left, values, (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        accumulator[...] += jnp.sum(partial * scale[None], axis=1)


def _stage_singleton_row(
    source,
    active_rows,
    destination,
    *,
    expert_input_size,
    block_select,
    row_select,
    active_index=None,
):
    """Copy the one active row of ``source`` into ``destination`` [1, K]
    (``active_index``: that row's index when the caller already has it)."""
    batch_size = active_rows.shape[0]
    if block_select and batch_size % 16 == 0:
        block = source[
            pl.ds(pl.multiple_of(active_index // 16 * 16, 16), 16),
            :expert_input_size,
        ].astype(jnp.float32)
        within = (
            jax.lax.broadcasted_iota(jnp.int32, block.shape, 0) == active_index % 16
        )
        destination[...] = jnp.sum(
            jnp.where(within, block, 0.0), axis=0, keepdims=True
        ).astype(destination.dtype)
        return
    if row_select and batch_size == 8 and source.dtype == jnp.bfloat16:
        # One select over the BF16 row tile instead of a branch per row. Only
        # the active row keeps its bit pattern, so the integer sum over rows
        # is that row's bits: every value stages exactly, with no float ops.
        bits = jax.lax.bitcast_convert_type(
            source[:batch_size, :expert_input_size], jnp.int16
        ).astype(jnp.int32)
        picked = jnp.sum(
            jnp.where(active_rows[:, None], bits, 0), axis=0, keepdims=True
        )
        if destination.dtype == jnp.float32:
            # FP32 staging (B8 compact tiles): the BF16 bits shifted up are
            # that value's FP32 bits.
            destination[...] = jax.lax.bitcast_convert_type(picked << 16, jnp.float32)
            return


def _run_routed_expert_stream(
    source,
    selected_experts,
    selected_probabilities,
    local_route_counts,
    probability_totals,
    expert_gate_up_vmem,
    expert_gate_up_scale_vmem,
    expert_down_vmem,
    expert_down_scale_vmem,
    expert_output,
    gate_up_accumulator,
    down_accumulator,
    processed_routes_vmem,
    first_compact_source_vmem,
    second_compact_source_vmem,
    copy_expert,
    *,
    expert_input_size,
    expert_width,
    expert_output_size,
    group_pending_routes,
    progress=None,
    expert_schedule=None,
    stolen=None,
    after_gate_up=None,
):
    """Execute the next route shared by any ready batch rows.

    Rows retain their own routing order. When several rows have the same next
    expert, its weights are loaded once and its projections carry the batch
    dimension. The loop is bounded by the distinct experts (grouped routes)
    or the route count, never by batch size.

    ``expert_schedule`` (_expert_schedule, grouped B8/B16 routes; its copy
    started by _start_expert_schedule) supplies each pair's experts, row
    counts, single rows and row masks from SMEM; ``processed_routes_vmem``
    is its staging buffer then.

    ``stolen`` (the expert steal, with the schedule): local experts from
    ``stolen.first_expert`` on are the sibling's, in staging slot ``expert -
    first_expert``. Each is copied in by ``stolen.start(staging_slot,
    expert_slot, required)`` in the copy window, like a prefetched own
    expert: at the start of the iteration before the one that runs it if its
    slab has landed by then, else at the start of its own iteration after
    waiting for the slab. Each one's output goes to its own FP32 accumulator
    ``stolen.accumulators[1 + slot]`` (``accumulators[0]`` is
    ``expert_output``), returned (``stolen.send``) at the end of its
    iteration. With ``stolen.timing`` (expert_steal.modelled_moves) they run
    just before the last own pair when that pair starts at position 4 or
    later and the model has their slabs landed in time (SCHEDULE_OWN_COUNT).

    ``defer_second_pair`` (8 rows on
    the schedule, the caller started only the first pair's copies): the
    first iteration starts the next pair's copies (schedule positions 2 and
    3, own experts) once its first expert's gate/up slabs have landed.
    ``after_gate_up(iteration)`` runs at that point of every iteration (in
    the branch that runs, once).
    """
    batch_size, selected_expert_count = selected_experts.shape

    def accumulator(expert):
        """The FP32 output ``expert``'s weighted rows are added to."""
        if stolen is None:
            return expert_output
        first = stolen.first_expert
        return stolen.accumulators.at[jnp.where(expert >= first, expert - first + 1, 0)]

    # Narrow masked products avoid zero MACs and register spills while keeping
    # the unsplit scale reduction tree (0: unsplit dots).
    dot_tile = (
        1024
        if batch_size == 96
        else 512
        if batch_size in (1, 2, 4, 8, 16, 32, 48, 64, 128)
        else 0
    )
    # Aligned block staging avoids a separate source-slice branch for every
    # batch row (B16-B128).
    singleton_block = batch_size in (16, 32, 48, 64, 80, 96, 128)
    stage_blocks = batch_size in (16, 32, 48, 64, 80, 96, 128)

    def expert_dot(
        source, packed, scales, accumulator, contraction_size, output_size, **options
    ):
        if (
            batch_size > 1
            and contraction_size == expert_input_size
            and packed.dtype == jnp.uint32
        ):
            # A live expert may switch between a pair and the unpaired tail
            # as other rows enter or leave. Match the paired gate's scale
            # reduction tree, including its final partial tile.
            return _paired_order_expert_gate_up(
                source, packed, scales, accumulator, contraction_size, MXFP4_PAIR_TILE
            )
        return _quantized_expert_dot(
            source,
            packed,
            scales,
            accumulator,
            contraction_size,
            output_size,
            dot_tile=dot_tile,
            **options,
        )

    # The full-batch paths' gate/up rows (B8 compact pairs add a second tile).
    full_gate_up = (
        gate_up_accumulator.at[:batch_size]
        if gate_up_accumulator.shape[0] > batch_size
        else gate_up_accumulator
    )

    route_slots = jnp.arange(selected_expert_count)[None, :]
    if expert_schedule is None:
        processed_routes_vmem[...] = jnp.zeros(processed_routes_vmem.shape, jnp.int32)
    expert_output[...] = jnp.zeros(expert_output.shape, jnp.float32)

    def next_expert(processed):
        pending = (route_slots < local_route_counts[:, None]) & ~processed
        rows_with_routes = jnp.any(pending, axis=1)
        current_slots = jnp.sum(processed.astype(jnp.int32), axis=1)
        current_slot_mask = route_slots == current_slots[:, None]
        current_experts = jnp.sum(
            jnp.where(current_slot_mask, selected_experts, 0), axis=1
        )
        minimum_expert = jnp.min(
            jnp.where(
                rows_with_routes,
                current_experts.astype(jnp.float32),
                jnp.inf,
            )
        )
        has_expert = jnp.any(rows_with_routes)
        expert = jnp.where(has_expert, minimum_expert, 0).astype(jnp.int32)
        active_rows = rows_with_routes & (current_experts == expert)
        consumed = active_rows[:, None] & current_slot_mask
        return expert, active_rows, current_slot_mask, consumed, has_expert

    def finish_expert(
        active_rows,
        current_slot_mask,
        copies,
        column,
        slot,
        output_weights=None,
        expert=None,
    ):
        gate_up = (
            full_gate_up[
                :,
                (
                    pl.ds(pl.multiple_of(column, 128), 2 * expert_width)
                    if share_full_finish
                    else slice(column, column + 2 * expert_width)
                ),
            ]
            .astype(jnp.bfloat16)
            .astype(jnp.float32)
        )
        middle = _gated_activation(gate_up[:, :expert_width], gate_up[:, expert_width:])
        full_gate_up[:, :expert_width] = middle.astype(jnp.float32)
        copies.down.wait()
        copies.down_scales.wait()
        expert_dot(
            full_gate_up.at[:, :expert_width],
            expert_down_vmem.at[slot],
            expert_down_scale_vmem.at[slot],
            down_accumulator,
            expert_width,
            expert_output_size,
            # Keep the down projection's scale reductions independent of
            # how many rows happen to route to this expert.
            block_major=batch_size >= 8,
        )
        if output_weights is None:
            route_probabilities = (
                jnp.sum(
                    jnp.where(
                        current_slot_mask,
                        selected_probabilities,
                        jnp.float32(0),
                    ),
                    axis=1,
                )
                / probability_totals
            )
            output_weights = jnp.where(active_rows, route_probabilities, jnp.float32(0))
        accumulator(expert)[:, :expert_output_size] += (
            down_accumulator[...].astype(jnp.bfloat16).astype(jnp.float32)
            * output_weights[:, None]
        )

    def finish_singleton_expert(
        active_rows,
        current_slot_mask,
        copies,
        compact_row,
        column,
        slot,
        active_row=None,
        expert=None,
    ):
        """Finish one expert whose route is active for exactly one batch row
        (``active_row``, if known as a scalar)."""
        gate_up = (
            gate_up_accumulator[
                compact_row : compact_row + 1,
                column : column + 2 * expert_width,
            ]
            .astype(jnp.bfloat16)
            .astype(jnp.float32)
        )
        middle = _gated_activation(gate_up[:, :expert_width], gate_up[:, expert_width:])
        gate_up_accumulator[compact_row : compact_row + 1, :expert_width] = (
            middle.astype(jnp.float32)
        )
        copies.down.wait()
        copies.down_scales.wait()
        expert_dot(
            gate_up_accumulator.at[compact_row : compact_row + 1, :expert_width],
            expert_down_vmem.at[slot],
            expert_down_scale_vmem.at[slot],
            down_accumulator.at[:1],
            expert_width,
            expert_output_size,
            # Use the 256-wide block-major accumulation of the compact/full
            # paths so a singleton row rounds the same as in a group.
            block_major=True,
        )
        route_probabilities = (
            jnp.sum(
                jnp.where(
                    current_slot_mask,
                    selected_probabilities,
                    jnp.float32(0),
                ),
                axis=1,
            )
            / probability_totals
        )
        singleton_output = down_accumulator[:1].astype(jnp.bfloat16).astype(jnp.float32)
        row = (
            jnp.sum(jnp.where(active_rows, jnp.arange(batch_size), 0))
            if active_row is None
            else active_row
        )
        probability = jnp.sum(
            jnp.where(active_rows, route_probabilities, jnp.float32(0))
        )
        output_row = accumulator(expert).at[pl.ds(row, 1), :expert_output_size]
        output_row[...] += singleton_output * probability

    compact_capacity = first_compact_source_vmem.shape[0]
    if compact_capacity > 1:
        first_single_source = first_compact_source_vmem.at[:1]
        second_single_source = second_compact_source_vmem.at[:1]
    else:
        first_single_source = first_compact_source_vmem
        second_single_source = second_compact_source_vmem

    def stage_singleton_source(active_rows, destination, active_index=None):
        _stage_singleton_row(
            source,
            active_rows,
            destination,
            expert_input_size=expert_input_size,
            block_select=singleton_block,
            row_select=True,
            active_index=active_index,
        )

    reuse_row_plan = stage_blocks and batch_size in (32, 48, 64, 80, 96, 128)
    # B16 stages compact rows with a one-hot
    # product, and B8's compact tiles always
    # do. It reads every source row, and 0 x inf is NaN, so the rows without
    # local routes (null serving slots among them) are zeroed first; no expert
    # stages them.
    one_hot_rows = compact_capacity > 1 and (
        (stage_blocks and batch_size == 16) or batch_size == 8
    )
    if one_hot_rows:
        source[:, :expert_input_size] = jnp.where(
            (local_route_counts > 0)[:, None], source[:, :expert_input_size], 0
        )

    def compact_row_positions(active_rows):
        # Counts and row indices are < 128, hence exact in FP32. This avoids
        # the split reductions used for unrestricted int32.
        count_dtype = jnp.float32 if reuse_row_plan or one_hot_rows else jnp.int32
        index = jnp.arange(batch_size)
        return jnp.sum(
            jnp.where(
                index[None, :] < index[:, None],
                active_rows[None, :].astype(count_dtype),
                0,
            ),
            axis=1,
        ).astype(jnp.int32)

    def compact_row_selection(active_rows, offset=0, before=None):
        """[C, batch]: whether compact row c holds batch row b."""
        if before is None:
            before = compact_row_positions(active_rows)
        return active_rows[None, :] & (
            before[None, :] == offset + jnp.arange(compact_capacity)[:, None]
        )

    def stage_compact_rows(
        active_rows, destination, offset=0, row_plan=None, row_words=None
    ):
        """Copy active rows offset .. offset + C - 1 (in row order) into
        ``destination`` [C, K] FP32 (the rest zero). ``row_words``: the
        active rows' scalar bit words, if known (row_bitmask_words)."""
        if one_hot_rows:
            # The selection itself is the one-hot (exact: one BF16 term per
            # entry; zero rows past the active ones).
            one_hot = compact_row_selection(active_rows, offset).astype(jnp.bfloat16)
            destination[...] = _dot(one_hot, source[:, :expert_input_size])
            return

    def stage_compact_pair(first_rows, second_rows):
        """B8: both experts' compact tiles from one one-hot [2C, 8] product
        (tile rows C.. hold the second expert's)."""
        tile_row = jax.lax.broadcasted_iota(
            jnp.int32, (2 * compact_capacity, batch_size), 0
        )
        first = tile_row < compact_capacity
        # Masks select as int32 (no mask selects).
        rows = jnp.where(
            first,
            first_rows.astype(jnp.int32)[None, :],
            second_rows.astype(jnp.int32)[None, :],
        )
        before = jnp.where(
            first,
            compact_row_positions(first_rows)[None, :],
            compact_row_positions(second_rows)[None, :],
        )
        one_hot = (rows != 0) & (before == tile_row % compact_capacity)
        staged = _dot(one_hot.astype(jnp.bfloat16), source[:, :expert_input_size])
        first_compact_source_vmem[...] = staged[:compact_capacity]
        second_compact_source_vmem[...] = staged[compact_capacity:]

    def compact_route_data(active_rows, current_slot_mask, offset=0, row_plan=None):
        route_probabilities = (
            jnp.sum(
                jnp.where(current_slot_mask, selected_probabilities, jnp.float32(0)),
                axis=1,
            )
            / probability_totals
        )
        before = compact_row_positions(active_rows)
        selector = (
            (before[:, None] - offset == jnp.arange(compact_capacity)[None, :])
            & active_rows[:, None]
        ).astype(jnp.bfloat16)
        in_pass = (
            active_rows & (before >= offset) & (before < offset + compact_capacity)
        )
        return selector, jnp.where(in_pass, route_probabilities, jnp.float32(0))

    def finish_compact_expert(
        active_rows,
        current_slot_mask,
        copies,
        first_row,
        column,
        slot,
        offset=0,
        wait_down=True,
        route_data=None,
        expert=None,
    ):
        """Finish one expert whose active rows offset .. offset + C - 1 sit
        compacted in accumulator rows [first_row, first_row + C)."""
        rows = (
            pl.ds(pl.multiple_of(first_row, 8), compact_capacity)
            if share_compact_finish
            else slice(first_row, first_row + compact_capacity)
        )
        gate_up = (
            gate_up_accumulator[
                rows,
                (
                    pl.ds(pl.multiple_of(column, 128), 2 * expert_width)
                    if share_compact_finish
                    else slice(column, column + 2 * expert_width)
                ),
            ]
            .astype(jnp.bfloat16)
            .astype(jnp.float32)
        )
        middle = _gated_activation(gate_up[:, :expert_width], gate_up[:, expert_width:])
        gate_up_accumulator[rows, :expert_width] = middle.astype(jnp.float32)
        if wait_down:
            copies.down.wait()
            copies.down_scales.wait()
        expert_dot(
            gate_up_accumulator.at[rows, :expert_width],
            expert_down_vmem.at[slot],
            expert_down_scale_vmem.at[slot],
            down_accumulator.at[:compact_capacity],
            expert_width,
            expert_output_size,
            block_major=True,
        )
        if route_data is None:
            route_data = compact_route_data(active_rows, current_slot_mask, offset)
        selector, output_weights = route_data
        selected = _dot(
            selector,
            down_accumulator[:compact_capacity].astype(jnp.bfloat16),
        )
        accumulator(expert)[:, :expert_output_size] += (
            selected * output_weights[:, None]
        )

    compact_overflow = _use_compact_overflow(
        batch_size, expert_gate_up_vmem.dtype, group_pending_routes=group_pending_routes
    )
    # At B16, two compact gate tiles fill 16 rows but the down tile has 8.
    # Only compact overflow tests the down tile.
    compact_only = gate_up_accumulator.shape[0] < batch_size or (
        compact_overflow and down_accumulator.shape[0] < batch_size
    )
    share_compact_finish = (
        batch_size in (16, 32, 48, 64, 80, 96, 128)
        and compact_capacity == 8
        and (not compact_only or compact_overflow)
        and expert_gate_up_vmem.dtype == jnp.uint32
    )
    share_full_finish = share_compact_finish and not compact_only

    def run_expert_in_passes(
        active_rows,
        current_slot_mask,
        copies,
        row_count,
        slot,
        paired_gate=False,
        row_words=None,
        expert=None,
    ):
        """One expert with more than C rows, C rows per pass."""
        copies.gate_up.wait()
        copies.gate_up_scales.wait()
        copies.down.wait()
        copies.down_scales.wait()

        before = compact_row_positions(active_rows) if reuse_row_plan else None

        @pl.loop(0, (row_count + compact_capacity - 1) // compact_capacity)
        def run_pass(index):
            offset = index * compact_capacity
            stage_compact_rows(
                active_rows, first_compact_source_vmem, offset, None, row_words
            )
            _paired_order_expert_gate_up(
                first_compact_source_vmem,
                expert_gate_up_vmem.at[slot],
                expert_gate_up_scale_vmem.at[slot],
                gate_up_accumulator.at[:compact_capacity, : 2 * expert_width],
                expert_input_size,
                MXFP4_PAIR_TILE,
            )
            # Every pass owns its rows; finish it before reusing the compact
            # accumulator. Weight completions are consumed once, above.
            finish_compact_expert(
                active_rows,
                current_slot_mask,
                copies,
                0,
                0,
                slot,
                offset=offset,
                wait_down=False,
                route_data=compact_route_data(
                    active_rows, current_slot_mask, offset, None
                ),
                expert=expert,
            )

    valid_routes = route_slots < local_route_counts[:, None]
    routes_are_shared = (
        (not group_pending_routes)
        & jnp.all(local_route_counts == local_route_counts[0])
        & jnp.all(~valid_routes | (selected_experts == selected_experts[0:1]))
    )

    @pl.when(routes_are_shared & (not compact_only))
    def run_shared_routes():
        if compact_only:
            return

        def shared_expert_at(index):
            return jnp.sum(
                jnp.where(
                    route_slots[0] == index,
                    selected_experts[0],
                    jnp.int32(0),
                )
            ).astype(jnp.int32)

        def shared_probabilities_at(index):
            return jnp.sum(
                jnp.where(
                    route_slots == index,
                    selected_probabilities,
                    jnp.float32(0),
                ),
                axis=1,
            )

        def wait_for_gate_up(index, slot):
            copies = copy_expert(shared_expert_at(index), slot, down=False)
            copies.gate_up.wait()
            copies.gate_up_scales.wait()

        def wait_for_down(index, slot):
            copies = copy_expert(shared_expert_at(index), slot, gate_up=False)
            copies.down.wait()
            copies.down_scales.wait()

        def finish_shared_expert(index, slot, column):
            gate_up = (
                full_gate_up[:, column : column + 2 * expert_width]
                .astype(jnp.bfloat16)
                .astype(jnp.float32)
            )
            middle = _gated_activation(
                gate_up[:, :expert_width], gate_up[:, expert_width:]
            )
            full_gate_up[:, :expert_width] = middle.astype(jnp.float32)
            wait_for_down(index, slot)
            expert_dot(
                full_gate_up.at[:, :expert_width],
                expert_down_vmem.at[slot],
                expert_down_scale_vmem.at[slot],
                down_accumulator,
                expert_width,
                expert_output_size,
                block_major=batch_size >= 8,
            )
            route_weights = (shared_probabilities_at(index) / probability_totals)[
                :, None
            ]
            expert_output[:, :expert_output_size] += (
                down_accumulator[...].astype(jnp.bfloat16).astype(jnp.float32)
                * route_weights
            )

            @pl.when(index + 4 < local_route_counts[0])
            def refill_expert():
                _start_async_copies(copy_expert(shared_expert_at(index + 4), slot))

        @pl.loop(0, local_route_counts[0] // 2)
        def run_shared_pair(pair):
            first = 2 * pair
            first_slot = first % 4
            second_slot = (first + 1) % 4
            wait_for_gate_up(first, first_slot)
            wait_for_gate_up(first + 1, second_slot)
            _paired_expert_gate_up(
                source,
                expert_gate_up_vmem,
                expert_gate_up_scale_vmem,
                full_gate_up,
                first_slot,
                second_slot,
                expert_input_size,
            )
            finish_shared_expert(first, first_slot, 0)
            finish_shared_expert(first + 1, second_slot, 2 * expert_width)

        @pl.when(local_route_counts[0] % 2 == 1)
        def run_shared_tail():
            index = local_route_counts[0] - 1
            slot = index % 4
            wait_for_gate_up(index, slot)
            expert_dot(
                source,
                expert_gate_up_vmem.at[slot],
                expert_gate_up_scale_vmem.at[slot],
                full_gate_up.at[:, : 2 * expert_width],
                expert_input_size,
                2 * expert_width,
            )
            finish_shared_expert(index, slot, 0)

    if expert_schedule is not None:
        expert_schedule.copy.wait()
        schedule = expert_schedule.table
        pair_count = (schedule[SCHEDULE_EXPERT_COUNT, 0] + 1) // 2
        if stolen is not None:
            # The schedule was built with first_stolen (SCHEDULE_OWN_COUNT).
            own = schedule[SCHEDULE_OWN_COUNT, 0]
            moved = schedule[SCHEDULE_EXPERT_COUNT, 0] - own
            stolen_here = moved > 0
        if stolen is not None and stolen.timing is not None:
            # The stolen experts run just before the last own pair when that
            # pair starts past the initial copies and the timing model has
            # their slabs landed by then: their returns cross while it runs.
            slab, lead, copy, _ = stolen.timing
            first_moved = own - 2
            hoist = (
                (moved > 0)
                & (own >= 6)
                & ((slab + copy) * moved - lead <= 10 * (own - 4))
            )

            def column(position):
                early = hoist & (position >= first_moved)
                stolen_block = early & (position < first_moved + moved)
                own_after = early & ~stolen_block & (position < own + moved)
                return jnp.where(
                    stolen_block,
                    position + 2,
                    jnp.where(own_after, position - moved, position),
                )
    else:
        # Rows advance through their own route order, so one expert can be
        # visited more than once: bound the loop by the route count.
        pair_count = (jnp.sum(local_route_counts) + 1) // 2

    @pl.when(~routes_are_shared)
    def run_divergent_routes():
        # Reuse the choices already made for the next four-slot prefetch.
        # Other batch/routing combinations use the selector loop.
        carry_routes = expert_schedule is None and (
            (batch_size in (2, 4) and not group_pending_routes)
            or (batch_size in (8, 16, 32, 48, 64, 96, 128) and group_pending_routes)
        )

        def pack(choice):
            return tuple(value.astype(jnp.int32) for value in choice)

        def unpack(choice):
            return (choice[0], *(value != 0 for value in choice[1:]))

        if carry_routes:
            initial_processed = jnp.zeros(selected_experts.shape, jnp.bool_)
            initial_first = next_expert(initial_processed)
            initial_second = next_expert(initial_processed | initial_first[3])

        def scheduled_expert(position):
            """The schedule's position-th expert: its id (0 past the last),
            whether it exists, and its row count."""
            entry = column(position)
            row_count = schedule[SCHEDULE_ROW_COUNT, entry]
            return schedule[SCHEDULE_EXPERT, entry], row_count > 0, row_count

        def scheduled_routes(position):
            """A scheduled expert with its active rows and route slots: every
            valid route to it is pending when it is the pending minimum."""
            expert, has_expert, row_count = scheduled_expert(position)
            slot_mask = valid_routes & (
                selected_experts == jnp.where(has_expert, expert, -1)
            )
            return expert, jnp.any(slot_mask, axis=1), slot_mask, has_expert, row_count

        def run_next_expert_pair(iteration, carry=None):

            def scheduled(table_row, index):
                """This pair's first (index 0) or second expert's schedule
                entry; None without a schedule."""
                return schedule[table_row, column(2 * iteration + index)]

            def scheduled_row_words(index):
                return (
                    scheduled(SCHEDULE_ROW_MASK_LOW, index)
                    | scheduled(SCHEDULE_ROW_MASK_HIGH, index) << 8,
                )

            if expert_schedule is not None:
                (
                    first_expert,
                    first_rows,
                    first_slot_mask,
                    has_first,
                    first_row_count,
                ) = scheduled_routes(2 * iteration)
                (
                    second_expert,
                    second_rows,
                    second_slot_mask,
                    has_second,
                    second_row_count,
                ) = scheduled_routes(2 * iteration + 1)
                third_expert, has_third, _ = scheduled_expert(2 * iteration + 2)
                fourth_expert, has_fourth, _ = scheduled_expert(2 * iteration + 3)
            else:
                processed = processed_routes_vmem[:, :selected_expert_count] != 0
                (
                    first_expert,
                    first_rows,
                    first_slot_mask,
                    first_consumed,
                    has_first,
                ) = unpack(carry[0]) if carry_routes else next_expert(processed)
                (
                    second_expert,
                    second_rows,
                    second_slot_mask,
                    second_consumed,
                    has_second,
                ) = (
                    unpack(carry[1])
                    if carry_routes
                    else next_expert(processed | first_consumed)
                )
                processed_after_pair = processed | first_consumed | second_consumed
                (
                    third_expert,
                    third_rows,
                    third_slot_mask,
                    third_consumed,
                    has_third,
                ) = next_expert(processed_after_pair)
                (
                    fourth_expert,
                    fourth_rows,
                    fourth_slot_mask,
                    fourth_consumed,
                    has_fourth,
                ) = next_expert(processed_after_pair | third_consumed)

            current_base_slot = (iteration % 2) * 2
            next_base_slot = ((iteration + 1) % 2) * 2
            first_copies = copy_expert(first_expert, current_base_slot)
            second_copies = copy_expert(second_expert, current_base_slot + 1)
            third_copies = copy_expert(third_expert, next_base_slot)
            fourth_copies = copy_expert(fourth_expert, next_base_slot + 1)

            should_prefetch_third = has_third & (iteration != 0)
            should_prefetch_fourth = has_fourth & (iteration != 0)
            if stolen is not None:
                should_prefetch_third &= third_expert < stolen.first_expert
                should_prefetch_fourth &= fourth_expert < stolen.first_expert

            @pl.when(should_prefetch_third)
            def prefetch_third():
                _start_async_copies(third_copies)

            @pl.when(should_prefetch_fourth)
            def prefetch_fourth():
                _start_async_copies(fourth_copies)

            # Work run once this pair's first expert's gate/up slabs have
            # landed (_WaitThen on its gate/up scales, the last of those
            # waits on every path).
            gate_up_hooks = []
            if after_gate_up is not None:
                gate_up_hooks.append(functools.partial(after_gate_up, iteration))

            def with_gate_up_hooks(copies, when=None):
                """``copies`` whose gate/up-scales wait then runs the hooks
                (``when``: only if it holds)."""
                if not gate_up_hooks:
                    return copies

                def hooks():
                    for hook in gate_up_hooks:
                        hook()

                then = hooks if when is None else (lambda: pl.when(when)(hooks))
                return SimpleNamespace(
                    **{
                        **vars(copies),
                        "gate_up_scales": _WaitThen(copies.gate_up_scales, then),
                    }
                )

            first_copies = with_gate_up_hooks(first_copies)

            if stolen is not None:
                # Stolen experts in the copy window (this pair and the
                # next) not copied in yet: from staging, this pair's after
                # waiting for their slabs, the next pair's only if theirs
                # have landed. Schedule position p uses slot p % 4.
                @pl.loop(
                    jnp.where(iteration == 0, 0, 2 * iteration),
                    jnp.where(stolen_here, 2 * iteration + 4, 0),
                )
                def start_stolen(position):
                    expert, has_expert, _ = scheduled_expert(position)

                    @pl.when(has_expert & (expert >= stolen.first_expert))
                    def _():
                        stolen.start(
                            expert - stolen.first_expert,
                            position % 4,
                            position < 2 * iteration + 2,
                        )

            def execute_full_pair():
                first_copies.gate_up.wait()
                first_copies.gate_up_scales.wait()
                second_copies.gate_up.wait()
                second_copies.gate_up_scales.wait()
                _paired_expert_gate_up(
                    source,
                    expert_gate_up_vmem,
                    expert_gate_up_scale_vmem,
                    full_gate_up,
                    current_base_slot,
                    current_base_slot + 1,
                    expert_input_size,
                )
                if not share_full_finish:
                    finish_expert(
                        first_rows,
                        first_slot_mask,
                        first_copies,
                        0,
                        current_base_slot,
                        expert=first_expert,
                    )
                    finish_expert(
                        second_rows,
                        second_slot_mask,
                        second_copies,
                        2 * expert_width,
                        current_base_slot + 1,
                        expert=second_expert,
                    )

            def execute_full_tail():
                first_copies.gate_up.wait()
                first_copies.gate_up_scales.wait()
                expert_dot(
                    source,
                    expert_gate_up_vmem.at[current_base_slot],
                    expert_gate_up_scale_vmem.at[current_base_slot],
                    full_gate_up.at[:, : 2 * expert_width],
                    expert_input_size,
                    2 * expert_width,
                )
                if not share_full_finish:
                    finish_expert(
                        first_rows,
                        first_slot_mask,
                        first_copies,
                        0,
                        current_base_slot,
                        expert=first_expert,
                    )

            # From B8, staging a singleton route's one active row is cheaper
            # than a full padded MXU tile. At B2/B4 the selection overhead
            # offsets the saved padded work.
            if batch_size >= 8:
                compact_pair = (
                    has_first
                    & has_second
                    & (first_row_count == 1)
                    & (second_row_count == 1)
                )

                @pl.when(compact_pair)
                def execute_compact_pair():
                    first_copies.gate_up.wait()
                    first_copies.gate_up_scales.wait()
                    second_copies.gate_up.wait()
                    second_copies.gate_up_scales.wait()
                    first_row = scheduled(SCHEDULE_ROW, 0)
                    second_row = scheduled(SCHEDULE_ROW, 1)
                    stage_singleton_source(first_rows, first_single_source, first_row)
                    stage_singleton_source(
                        second_rows, second_single_source, second_row
                    )
                    _paired_expert_gate_up(
                        first_single_source,
                        expert_gate_up_vmem,
                        expert_gate_up_scale_vmem,
                        gate_up_accumulator.at[:2],
                        current_base_slot,
                        current_base_slot + 1,
                        expert_input_size,
                        second_source=second_single_source,
                    )
                    finish_singleton_expert(
                        first_rows,
                        first_slot_mask,
                        first_copies,
                        0,
                        0,
                        current_base_slot,
                        first_row,
                        expert=first_expert,
                    )
                    finish_singleton_expert(
                        second_rows,
                        second_slot_mask,
                        second_copies,
                        1,
                        2 * expert_width,
                        current_base_slot + 1,
                        second_row,
                        expert=second_expert,
                    )

                # B8 pairs take compact tiles up to B8_COMPACT_ROWS rows.
                pair_rows = B8_COMPACT_ROWS if batch_size == 8 else compact_capacity
                multi_pair = (
                    has_first
                    & has_second
                    & ~compact_pair
                    & (first_row_count <= pair_rows)
                    & (second_row_count <= pair_rows)
                )

                @pl.when(multi_pair)
                def execute_compact_multi_pair():
                    first_copies.gate_up.wait()
                    first_copies.gate_up_scales.wait()
                    second_copies.gate_up.wait()
                    second_copies.gate_up_scales.wait()
                    if batch_size == 8:
                        stage_compact_pair(first_rows, second_rows)
                    else:
                        stage_compact_rows(
                            first_rows,
                            first_compact_source_vmem,
                            row_plan=None,
                            row_words=scheduled_row_words(0),
                        )
                        stage_compact_rows(
                            second_rows,
                            second_compact_source_vmem,
                            row_plan=None,
                            row_words=scheduled_row_words(1),
                        )

                    def project_pair(capacity=None):
                        _paired_expert_gate_up(
                            first_compact_source_vmem,
                            expert_gate_up_vmem,
                            expert_gate_up_scale_vmem,
                            gate_up_accumulator.at[: 2 * compact_capacity],
                            current_base_slot,
                            current_base_slot + 1,
                            expert_input_size,
                            second_source=second_compact_source_vmem,
                            active_capacity=capacity,
                        )

                    if share_compact_finish:
                        # Keep native eight-row staging and finishers. Narrow only the register
                        # operands of gate/up, preserving its scale and FP32 reduction order.
                        largest = jnp.maximum(first_row_count, second_row_count)
                        previous = 1
                        for capacity in (2, 4, 8):

                            @pl.when((largest > previous) & (largest <= capacity))
                            def execute_capacity(capacity=capacity):
                                project_pair(capacity)

                            previous = capacity
                    else:
                        # B8: narrow the gate/up's register operands
                        # to B8_COMPACT_ROWS rows of each tile.
                        project_pair(B8_COMPACT_ROWS if batch_size == 8 else None)
                        finish_compact_expert(
                            first_rows,
                            first_slot_mask,
                            first_copies,
                            0,
                            0,
                            current_base_slot,
                            expert=first_expert,
                        )
                        finish_compact_expert(
                            second_rows,
                            second_slot_mask,
                            second_copies,
                            compact_capacity,
                            2 * expert_width,
                            current_base_slot + 1,
                            expert=second_expert,
                        )

                # The noncompact pair and
                # tail run their passes from one copy (execute_noncompact_passes).
                shared_passes = compact_only
                if not shared_passes:

                    @pl.when(has_first & has_second & ~compact_pair & ~multi_pair)
                    def execute_noncompact_pair():
                        execute_full_pair()

                compact_tail = has_first & ~has_second & (first_row_count == 1)

                @pl.when(compact_tail)
                def execute_compact_tail():
                    first_copies.gate_up.wait()
                    first_copies.gate_up_scales.wait()
                    first_row = scheduled(SCHEDULE_ROW, 0)
                    stage_singleton_source(first_rows, first_single_source, first_row)
                    expert_dot(
                        first_single_source,
                        expert_gate_up_vmem.at[current_base_slot],
                        expert_gate_up_scale_vmem.at[current_base_slot],
                        gate_up_accumulator.at[:1, : 2 * expert_width],
                        expert_input_size,
                        2 * expert_width,
                    )
                    finish_singleton_expert(
                        first_rows,
                        first_slot_mask,
                        first_copies,
                        0,
                        0,
                        current_base_slot,
                        first_row,
                        expert=first_expert,
                    )

                # B8 narrows only pairs: its multi-row tail keeps the
                # eight-row path (less expert-loop code).
                if compact_capacity > 1 and batch_size > 8:
                    multi_tail = (
                        has_first
                        & ~has_second
                        & (first_row_count != 1)
                        & (first_row_count <= compact_capacity)
                    )

                    @pl.when(multi_tail)
                    def execute_compact_multi_tail():
                        first_copies.gate_up.wait()
                        first_copies.gate_up_scales.wait()
                        stage_compact_rows(
                            first_rows,
                            first_compact_source_vmem,
                            row_plan=None,
                            row_words=scheduled_row_words(0),
                        )
                        expert_dot(
                            first_compact_source_vmem,
                            expert_gate_up_vmem.at[current_base_slot],
                            expert_gate_up_scale_vmem.at[current_base_slot],
                            gate_up_accumulator.at[
                                :compact_capacity, : 2 * expert_width
                            ],
                            expert_input_size,
                            2 * expert_width,
                        )
                else:
                    multi_tail = jnp.bool_(False)

                if shared_passes:
                    # The noncompact pair or tail: each of its experts in
                    # turn, first then second, with the operands of its
                    # unrolled copy (the tail's gate/up is the paired
                    # order's product either way).

                    @pl.when(
                        has_first
                        & ~compact_pair
                        & ~multi_pair
                        & ~compact_tail
                        & ~multi_tail
                    )
                    def execute_noncompact_passes():
                        def pick(first, a, b):
                            # Masks select as int32 (no mask selects).
                            if a.dtype == jnp.bool_:
                                a, b = a.astype(jnp.int32), b.astype(jnp.int32)
                                return jnp.where(first, a, b) != 0
                            return jnp.where(first, a, b)

                        @pl.loop(0, jnp.where(has_second, 2, 1))
                        def noncompact_expert(index):
                            first = index == 0
                            slot = current_base_slot + index
                            expert = pick(first, first_expert, second_expert)
                            run_expert_in_passes(
                                pick(first, first_rows, second_rows),
                                pick(first, first_slot_mask, second_slot_mask),
                                with_gate_up_hooks(
                                    copy_expert(expert, slot), when=first
                                ),
                                pick(first, first_row_count, second_row_count),
                                slot,
                                paired_gate=compact_overflow,
                                row_words=scheduled_row_words(index),
                                expert=expert,
                            )

                else:

                    @pl.when(
                        has_first & ~has_second & (first_row_count != 1) & ~multi_tail
                    )
                    def execute_noncompact_tail():
                        execute_full_tail()

                if share_compact_finish:

                    @pl.when(multi_pair | multi_tail)
                    def execute_compact_finish():
                        first_selector, first_weights = compact_route_data(
                            first_rows, first_slot_mask, row_plan=None
                        )
                        second_selector, second_weights = compact_route_data(
                            second_rows, second_slot_mask, row_plan=None
                        )

                        def finish_selected():
                            @pl.loop(0, jnp.where(has_second, 2, 1))
                            def selected_expert(index):
                                first = index == 0
                                selector = jnp.where(
                                    first, first_selector, second_selector
                                )
                                output_weights = jnp.where(
                                    first, first_weights, second_weights
                                )
                                expert = jnp.where(first, first_expert, second_expert)
                                slot = current_base_slot + index
                                copies = copy_expert(expert, slot)
                                finish_compact_expert(
                                    None,
                                    None,
                                    copies,
                                    index * compact_capacity,
                                    index * 2 * expert_width,
                                    slot,
                                    route_data=(selector, output_weights),
                                    expert=expert,
                                )

                        finish_selected()
            else:

                @pl.when(has_first & has_second)
                def execute_pair():
                    execute_full_pair()

                @pl.when(has_first & ~has_second)
                def execute_tail():
                    execute_full_tail()

            if stolen is not None:
                # This pair's stolen experts are done: return them now.
                @pl.loop(2 * iteration, jnp.where(stolen_here, 2 * iteration + 2, 0))
                def return_stolen(position):
                    expert, has_expert, _ = scheduled_expert(position)

                    @pl.when(has_expert & (expert >= stolen.first_expert))
                    def _():
                        stolen.send(expert - stolen.first_expert)

            if expert_schedule is None:
                processed_routes_vmem[:, :selected_expert_count] = jnp.where(
                    first_consumed | second_consumed,
                    jnp.int32(1),
                    processed_routes_vmem[:, :selected_expert_count],
                )
            if carry_routes:
                return (
                    pack(
                        (
                            third_expert,
                            third_rows,
                            third_slot_mask,
                            third_consumed,
                            has_third,
                        )
                    ),
                    pack(
                        (
                            fourth_expert,
                            fourth_rows,
                            fourth_slot_mask,
                            fourth_consumed,
                            has_fourth,
                        )
                    ),
                )

        if carry_routes:
            jax.lax.fori_loop(
                0,
                pair_count,
                run_next_expert_pair,
                (pack(initial_first), pack(initial_second)),
            )
        else:

            @pl.loop(0, pair_count)
            def run_original_expert_pair(iteration):
                run_next_expert_pair(iteration)


def projection_staging_scratch(batch_size: int) -> tuple[Any, ...]:
    """Above B32: send/receive staging of the attention projection's four
    per-pair payloads ([2, 4 * payload, 128] BF16)."""
    if batch_size <= 32:
        return ()


def routed_send_scratch(batch_size: int) -> tuple[Any, ...]:
    """Above B32: the routed reduce-scatter's send side (eight lanes' tokens)."""
    if batch_size <= 32:
        return ()


def communication_scratch(batch_size: int = 1) -> tuple[Any, ...]:
    """Shared for the entire fused stack, including the reduction sequence."""
    # FP32 transport rows per token: 28 for shared outputs and attention
    # projections, 14 for routed outputs, in separate buffers. Above B8 only
    # layer 0's dense all-reduce carries the whole batch; it runs in 8-row
    # halves, so B16 keeps the B8 capacity.
    wide_reduction_rows = max(64, 28 * (min(batch_size, 8) if batch_size <= 16 else 16))
    # Above B32 the host exchange grows with the attention projection's
    # per-pair payloads (staged in projection_staging_scratch).
    host_reduction_rows = max(
        wide_reduction_rows, 7 * batch_size if batch_size > 32 else 0
    )
    # The shared-expert reduce-scatter receives 4 rows per token in each lane
    # and host stage.
    wide_reduction_rows = max(wide_reduction_rows, 4 * batch_size)
    host_reduction_rows = max(host_reduction_rows, 4 * batch_size)
    # The eight-lane routed reduce-scatter pads the batch to whole tokens per lane.
    padded_tokens = (
        8 * -(-batch_size // 8) if batch_size in (6, *SCATTER_BATCHES) else batch_size
    )
    expert_reduction_rows = max(32, 14 * padded_tokens)
    expert_host_rows = expert_reduction_rows
    # Whole 8-row FP32 tiles: padded strides make the reductions' ref reshapes
    # fail to compile ("reshape on a non-contiguous memref").
    (
        wide_reduction_rows,
        expert_reduction_rows,
        host_reduction_rows,
        expert_host_rows,
    ) = (
        -(-rows // 8) * 8
        for rows in (
            wide_reduction_rows,
            expert_reduction_rows,
            host_reduction_rows,
            expert_host_rows,
        )
    )
    return (
        tpu.VMEM((8, wide_reduction_rows, 128), jnp.float32),
        tpu.VMEM((8, expert_reduction_rows, 128), jnp.float32),
        tpu.VMEM((4, host_reduction_rows, 128), jnp.float32),
        tpu.VMEM((4, expert_host_rows, 128), jnp.float32),
        # Attention's group-gather features of every held shard, in native
        # 16-row backing (active rows via _bf16_rows_view).
        tpu.VMEM((max(16, -(-batch_size // 16) * 16), 1024), jnp.bfloat16),
        # Above B32 (always token-scattered) attention writes only each
        # pair's batch / 4 rows here.
        tpu.VMEM(
            (
                max(
                    16,
                    -(-(batch_size // 4 if batch_size >= 64 else batch_size) // 16)
                    * 16,
                ),
                7168,
            ),
            jnp.bfloat16,
        ),
        tpu.SemaphoreType.DMA((16,)),
        tpu.SemaphoreType.DMA((16,)),
        tpu.SMEM((1,), jnp.int32),
        tpu.VMEM((batch_size, 4096), jnp.bfloat16),
    )


TensorLike = jax_typing.ArrayLike | jax.ShapeDtypeStruct


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class AttentionCommunicationWorkspace:
    """Collective transport storage shared by attention and MoE layers."""

    shared_local_reduction_vmem: (
        Any  # [8, rows, 128] FP32; rows: see communication_scratch
    )
    expert_local_reduction_vmem: Any  # [8, rows, 128] FP32
    shared_host_reduction_vmem: Any  # [4, rows, 128] FP32
    expert_host_reduction_vmem: Any  # [4, rows, 128] FP32
    attention_features_vmem: Any  # [16 * n, 1024] BF16
    attention_output_vmem: Any  # [16 * n, 7168] BF16
    send_semaphores: Any  # [16]
    receive_semaphores: Any  # [16]
    reduction_phase: Any  # [1]
    latent_gather_vmem: Any  # [batch_size, 4096]
    projection_staging_vmem: Any = None  # above B32: [2, 4 * payload, 128] BF16
    routed_send_vmem: Any = None  # above B32: [8 * lane payload, 128] FP32
    # B4: private final-gather packets; rank rows at B8: the MoE input
    # gather's wires ([8, 32, 128] FP32).
    attention_gather_vmem: Any = None


class _WaitThen:
    """An async copy whose wait then runs ``then()`` (work that must follow
    the copy's landing, e.g. starting the next copies)."""

    def __init__(self, copy, then):
        self.copy, self.then = copy, then

    def wait(self):
        self.copy.wait()
        self.then()


def _start_async_copies(copies: SimpleNamespace) -> None:
    for copy in vars(copies).values():
        if copy is not None:
            copy.start()


def _steal_copy_expert(weights, local_expert_count):
    """``copy_expert`` under the expert steal: local experts' copies from this
    core's HBM. A stolen expert (local id ``local_expert_count + slot``) gets
    the last local expert's descriptors, which only its waits use: its copy
    from staging (_ExpertStealStep.start_stolen_copy) lands in the same expert
    slot with the same semaphores and sizes."""

    def copy_expert(expert, slot, *, gate_up=True, down=True):
        return weights.make_expert_copies(
            jnp.minimum(expert, local_expert_count - 1),
            slot,
            gate_up=gate_up,
            down=down,
        )

    return copy_expert


class _ExpertStealStep:
    """One MoE layer of the sibling expert steal on one core (variant B of
    kernels/expert_steal.py, grouped B8/B16 steps on the expert schedule).

    The router feeds every selection to ``planner`` (expert_steal.StealPlanner)
    inside its top-k loop. ``begin`` then plans, sends the plan packet, pushes
    the given slabs and returns the local routes for the expected packet: this
    group's experts except the given ones, and the sibling's experts this core
    expects as local ids ``local_expert_count + slot``. ``receive`` (before
    the expert stream) waits for the sibling's packet; if it differs from the
    expected one, the routes are rebuilt from it (``replace_routes``), so the
    slabs waited for and the experts run are always the ones the sibling sent.
    The stream runs the stolen experts after the own ones, each copied in from
    its staging slot an iteration ahead if the slot's slab has landed by then
    (``stream_hooks``), and added to ``accumulators[1 + slot]``. ``combine`` returns those outputs,
    waits for this core's returned outputs and adds them to ``routed_outputs``
    in ascending expert id order (slot 0 holds the highest), then waits for
    this core's sends.
    """

    def __init__(
        self,
        protocol,
        *,
        group,
        local_expert_count,
        live_rows,
        accumulators,
        weights,
    ):
        self.protocol = protocol
        self.group = group
        self.local_expert_count = local_expert_count
        self.live_rows = live_rows
        self.accumulators = accumulators
        self.weights = weights
        self.slots = protocol.slots
        self.timing = None

    def planner(self, batch_size, top_k):
        self.timing = STEAL_TIMING.get(batch_size)
        return expert_steal.StealPlanner(
            batch_size,
            top_k,
            self.live_rows,
            self.group,
            self.local_expert_count,
            self.slots,
            self.timing,
        )

    def begin_scheduled(
        self,
        planner,
        tag,
        *,
        schedule,
        copy_expert,
        slot_count,
        gate_up_first_pair,
        defer_second_pair=False,
    ):
        """``begin``, the initial expert copies and the expert schedule
        (_start_initial_expert_weight_copies, _start_expert_schedule) with
        batched vector-to-scalar moves.

        The initial copies run the first ``slot_count`` own experts in
        ascending id order (the stolen experts sort after them and the copies
        skip those), so slot k starts when k is below the own count. A giver
        gives its highest ids, fewer than it routes, so its lowest used expert
        always stays (slot 0), and its second lowest unless it routes two and
        the sibling none (slot 1): those copies start right away, from the
        planner's used lanes. The plan then stays in vectors
        (StealPlanner.vector_plan) through the routes and the schedule table;
        the give count, the moving ids, the table's first experts and its own
        count move to scalars together (independent moves, no
        vector-scalar-vector chain). Gate/up copies of the first pair go out
        before the packet and the slab pushes when ``gate_up_first_pair``.
        With ``defer_second_pair`` only the first pair's copies start (the
        stream starts the next pair's, ``_run_routed_expert_stream``).
        Returns the routes, as ``begin``."""
        first_pair = min(2, slot_count)
        # The first pair's families before the packet, and after it.
        families = (
            (dict(down=False), dict(gate_up=False)) if gate_up_first_pair else ({},)
        )
        lanes = jax.lax.broadcasted_iota(jnp.int32, (1, 128), 1).astype(jnp.float32)
        mine_used = jnp.any(planner.mine, axis=0, keepdims=True)
        mine_count = jnp.sum(mine_used.astype(jnp.float32), axis=1, keepdims=True)
        theirs_count = jnp.sum(
            jnp.any(planner.theirs, axis=0, keepdims=True).astype(jnp.float32),
            axis=1,
            keepdims=True,
        )
        lowest = jnp.min(jnp.where(mine_used, lanes, 128.0), axis=1, keepdims=True)
        second = jnp.min(
            jnp.where(mine_used & (lanes > lowest), lanes, 128.0), axis=1, keepdims=True
        )
        kept = (
            mine_count >= 1,
            (mine_count >= 3) | ((mine_count == 2) & (theirs_count >= 1)),
        )
        early_experts = [lowest.astype(jnp.int32)[0, 0], second.astype(jnp.int32)[0, 0]]
        early = [jnp.where(stays, 1, 0)[0, 0] != 0 for stays in kept]
        for slot in range(first_pair):

            @pl.when(early[slot])
            def start_early(slot=slot):
                _start_async_copies(
                    copy_expert(early_experts[slot], slot, **families[0])
                )

        vector_plan = planner.vector_plan()
        routes = planner.routes(vector_plan, vector_plan.ids, vector_plan.take)
        table = _expert_schedule_table(routes[0], routes[2], self.local_expert_count)
        give = vector_plan.give[0, 0]
        ids = [expert[0, 0] for expert in vector_plan.ids]
        experts = [table[SCHEDULE_EXPERT, slot] for slot in range(slot_count)]
        own_count = table[SCHEDULE_OWN_COUNT, 0]
        plan = expert_steal.StealPlan(
            used=vector_plan.used,
            d_mine=vector_plan.d_mine,
            d_theirs=vector_plan.d_theirs,
            give=give,
            take=vector_plan.take,
            ids=ids,
        )

        def start_copies(slot, predicate, families):
            @pl.when(predicate)
            def start_copy():
                _start_async_copies(copy_expert(experts[slot], slot, **families))

        if first_pair > 1:
            # The second expert when a two-expert giver could give it away.
            start_copies(1, ~early[1] & (1 < own_count), families[0])
        self.planner_state, self.plan = planner, plan
        self.protocol.begin(plan, tag)
        self.expected = expert_steal.packet(plan.take, tag, plan.ids, self.slots)
        if gate_up_first_pair:
            for slot in range(first_pair):
                start_copies(slot, slot < own_count, families[1])
        if not defer_second_pair:
            for slot in range(first_pair, slot_count):
                start_copies(slot, slot < own_count, {})
        schedule.staging[...] = table
        schedule.copy.start()
        return routes

    def receive(self, replace_routes):
        received, mismatch = self.protocol.receive_packet(self.expected)

        @pl.when(mismatch)
        def follow_the_sender():
            count, ids = expert_steal.packet_fields(received, self.slots)
            replace_routes(self.planner_state.routes(self.plan, ids, count))

    def start_stolen_copy(self, index, slot, required):
        """Once a layer, copy stolen expert ``index`` (its staging slot) into
        expert slot ``slot`` and zero its accumulator: when ``required`` (it
        runs in this iteration) after waiting for its slab, else only if the
        slab has already landed (the next iteration requires it otherwise)."""
        protocol = self.protocol

        @pl.when((protocol.ready[index] == 0) & (required | protocol.landed(index)))
        def _():
            protocol.wait_slab(index)
            protocol.ready[index] = 1
            stolen = self.accumulators.at[1 + index]
            stolen[...] = jnp.zeros(stolen.shape, stolen.dtype)
            for kind in range(4):
                self.weights.make_staged_expert_copy(
                    protocol.staging, kind, index, slot
                ).start()

    def stream_hooks(self):
        return SimpleNamespace(
            first_expert=self.local_expert_count,
            accumulators=self.accumulators,
            start=self.start_stolen_copy,
            send=lambda index: self.protocol.send_return(
                self.accumulators.at[pl.ds(1, self.slots)], index
            ),
            timing=self.timing,
        )

    def combine(self, routed_outputs, width):
        protocol = self.protocol
        protocol.wait_table()
        tables = protocol.packet_tables
        count = tables[1, expert_steal.HEADER_ROW, expert_steal.GIVE_LANE]
        give = tables[0, expert_steal.HEADER_ROW, expert_steal.GIVE_LANE]
        protocol.send_returns(count, self.accumulators.at[pl.ds(1, self.slots)])
        protocol.wait_returns(give)

        @pl.loop(0, give)
        def add_returned(index):
            returned = protocol.returns.at[give - 1 - index]
            routed_outputs[:, :width] += returned[:, :width]

        protocol.finish()


def _gather_output_shards(
    output_vmem,
    send_semaphores,
    receive_semaphores,
    semaphore_slot,
) -> None:
    rank = jax.lax.axis_index("tp")
    local_shard = output_vmem.at[:, pl.ds((rank % 8) * 1024, 1024)]
    for offset in (7, 6, 5, 3, 4, 2, 1):
        tpu.make_async_remote_copy(
            local_shard,
            local_shard,
            send_semaphores.at[semaphore_slot],
            receive_semaphores.at[semaphore_slot],
            device_id=(rank ^ offset,),
            device_id_type=pl.DeviceIdType.MESH,
        ).start()
    received_shards = output_vmem.at[:, : 7 * 1024]
    tpu.make_async_copy(
        received_shards,
        received_shards,
        send_semaphores.at[semaphore_slot],
    ).wait()
    tpu.make_async_copy(
        received_shards,
        received_shards,
        receive_semaphores.at[semaphore_slot],
    ).wait()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class MixtureOfExpertsWeights:
    """MoE parameters and persistent resources for asynchronous weight copies."""

    routing_projection: TensorLike  # [hidden_size, 896]
    # [1, hidden_size, 512]: this rank's router half; [2, ...]: then its pair
    # peer's half (_project_routing_scores).
    routing_projection_vmem: Any
    routing_copy_semaphores: Any  # [2]
    routing_bias: TensorLike  # [1, 896]
    latent_input_projection: TensorLike  # [hidden_size, 128]
    latent_output_projection: TensorLike  # [expert_output_size, 1024]
    latent_output_projection_vmem: Any  # [expert_output_size, 1024]
    latent_output_copy_semaphore: Any  # scalar DMA semaphore
    latent_normalization: TensorLike  # [1, padded_latent_size]
    shared_gate_up_projection: TensorLike  # [hidden_size, 2 * shared_width]
    shared_down_projection: TensorLike  # [shared_width, hidden_size]
    # Packed MXFP4: [local_experts, expert_input_size / 8, 2 * expert_width].
    expert_gate_up_projection: TensorLike
    expert_gate_up_projection_vmem: Any  # [4, ...]
    expert_gate_up_scales: TensorLike
    expert_gate_up_scales_vmem: Any  # [4, ...]
    # Packed MXFP4: [local_experts, expert_width / 8, expert_output_size].
    expert_down_projection: TensorLike
    expert_down_projection_vmem: Any  # [4, ...]
    expert_down_scales: TensorLike
    expert_down_scales_vmem: Any  # [4, ...]
    expert_copy_semaphores: Any  # [4, 4]

    def wait_for_routing_projection_half(self, slot) -> None:
        """Wait for one slot of a two-slot router copy (0: this rank's half)."""
        lane = jax.lax.axis_index("tp") % 2
        _router_half_copy(
            self.routing_projection,
            self.routing_projection_vmem,
            self.routing_copy_semaphores,
            slot,
            lane ^ slot,
            wait=True,
        )

    def make_latent_output_copy(self):
        return tpu.make_async_copy(
            self.latent_output_projection,
            self.latent_output_projection_vmem,
            self.latent_output_copy_semaphore,
        )

    def make_expert_copies(
        self,
        expert,
        slot,
        *,
        gate_up: bool = True,
        down: bool = True,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            gate_up=(
                tpu.make_async_copy(
                    self.expert_gate_up_projection.at[expert],
                    self.expert_gate_up_projection_vmem.at[slot],
                    self.expert_copy_semaphores.at[slot, 0],
                )
                if gate_up
                else None
            ),
            gate_up_scales=(
                tpu.make_async_copy(
                    self.expert_gate_up_scales.at[expert],
                    self.expert_gate_up_scales_vmem.at[slot],
                    self.expert_copy_semaphores.at[slot, 1],
                )
                if gate_up
                else None
            ),
            down=(
                tpu.make_async_copy(
                    self.expert_down_projection.at[expert],
                    self.expert_down_projection_vmem.at[slot],
                    self.expert_copy_semaphores.at[slot, 2],
                )
                if down
                else None
            ),
            down_scales=(
                tpu.make_async_copy(
                    self.expert_down_scales.at[expert],
                    self.expert_down_scales_vmem.at[slot],
                    self.expert_copy_semaphores.at[slot, 3],
                )
                if down
                else None
            ),
        )

    def make_staged_expert_copy(self, staging, kind, index, slot):
        """``make_expert_copies``'s family ``kind`` (0 gate/up, 1 its scales,
        2 down, 3 its scales) copied from steal staging slot ``index``
        (``staging``: the four [slots, ...] HBM families) into expert slot
        ``slot``."""
        destination = (
            self.expert_gate_up_projection_vmem,
            self.expert_gate_up_scales_vmem,
            self.expert_down_projection_vmem,
            self.expert_down_scales_vmem,
        )[kind]
        return tpu.make_async_copy(
            staging[kind].at[index],
            destination.at[slot],
            self.expert_copy_semaphores.at[slot, kind],
        )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class MixtureOfExpertsWorkspace:
    """Persistent VMEM and semaphores used by one MoE invocation."""

    selected_experts_vmem: Any  # [batch_size, 128]
    selected_probabilities_vmem: Any  # [batch_size, 128]
    local_route_counts_vmem: Any  # [batch_size, 128]
    probability_totals_vmem: Any  # [batch_size, 128]
    routing_scores_vmem: Any  # [batch_size, 1024]
    shared_outputs_vmem: Any  # [batch_size, hidden_size]
    routed_outputs_vmem: Any  # [batch_size, padded_latent_size]
    gate_up_accumulator_vmem: (
        Any  # [rows, 4 * expert_width]; rows: _expert_accumulator_rows
    )
    down_accumulator_vmem: Any  # [rows, expert_output_size]
    processed_routes_vmem: Any  # [batch_size, 128]
    first_compact_source_vmem: Any  # [max(1, _compact_rows), expert_input_size]
    second_compact_source_vmem: Any  # [max(1, _compact_rows), expert_input_size]
    shared_send_semaphores: Any  # [10]
    shared_receive_semaphores: Any  # [10]
    output_vmem: Any  # [batch_size, 8192] or token-scatter transport shape
    output_send_semaphores: Any  # [2] or [7]
    output_receive_semaphores: Any  # [2] or [7]
    latent_send_semaphores: Any  # [2]
    latent_receive_semaphores: Any  # [2]
    # Sharded routing only: this pair's selection rows and everyone's.
    selection_source_vmem: Any = None  # [batch_size / 4, 128] FP32
    selections_vmem: Any = None  # [batch_size, 128] FP32
    # The expert schedule only (_use_expert_schedule).
    expert_schedule_smem: Any = None  # [8, 128] int32
    expert_schedule_semaphore: Any = None


# Its output round's peers (XOR rank offsets): the rank pair on every host.
_TOKEN_PARALLEL_PEERS = (25, 24, 17, 16, 9, 8, 1)
# The routed pair round's seven messages count on one semaphore that none of
# the next layer's first rounds signals (the pre-attention gather uses 0..2):
# a rank whose MoE ends early may start those before this one's pair round is
# drained, as it no longer waits for this rank after the round.
_TOKEN_PARALLEL_ROUTED_SEMAPHORE = 3


@dataclasses.dataclass(frozen=True)
class _TokenParallelUp:
    """The token-parallel MoE tail (8 or 16 rows, rank-pair owners, routed
    and shared reduce-scatters).

    The routed reduce-scatter sends each lane its rank pair's tokens instead of
    one token shard, so after the host round both cores of a chip hold their
    pair's ``tokens`` latent sums on every host: the eight ranks owning those
    tokens' rows. Rank (host h, core c) projects them through latent_up block
    2h + c (``latent_up_tp``: latent_up's 1024-column lane blocks indexed by
    host and core; block 7 is zero padding), adds the same block of the
    shared-expert output (reduce-scattered to these (tokens, block) owners
    instead of lane blocks of every token) and sends the BF16 result straight
    to the tokens' other seven owners in one round. That replaces the routed
    all-gather and the lane-to-owner transpose.

    Bit-identical to the lane-block tail: the transports carry the same BF16
    values; every sum adds the same operands in the same order (eight lanes in
    lane order, BF16, four hosts in host order) with the lane-block tail's
    reduction shapes (the pair's two lane-sized token shards, all four shared
    blocks' rows); the latent RMS norm runs on the same [batch, padded latent]
    tile (the pair's tokens repeated over its rows); and the latent-up product
    is the same [batch, latent] x [latent, 1024] product on the same block.

    ``odd_host_round``: after the
    routed pair round both cores of a chip hold the same eight slots (lane
    l's partial of their pair's tokens in slot l), so their host slots are
    bitwise equal. Only the core-1 rank sends its slot across hosts, to both
    cores of its chip on each other host; the core-0 ranks only receive.
    Every rank adds the same four host slots in the same order.
    """

    batch_size: int
    latent: int  # routed latent features (the expert output width)
    rank: Any
    shared_local: Any  # [8, rows, 128] FP32 (communication workspace)
    shared_host: Any  # [4, rows, 128] FP32
    expert_local: Any  # [8, rows, 128] FP32
    expert_host: Any  # [4, rows, 128] FP32
    shared_send_semaphores: Any  # [10]
    shared_receive_semaphores: Any  # [10]
    send_semaphores: Any  # [16]
    receive_semaphores: Any  # [16]
    output_vmem: Any  # [12, batch / 4 * 8, 128] BF16
    output_send_semaphores: Any  # [7]
    output_receive_semaphores: Any  # [7]
    odd_host_round: bool = False

    block = 1024  # latent_up / shared-expert columns of a lane block
    hidden = 7168  # seven blocks; the eighth is padding

    def __post_init__(self):
        # The routed send storage holds every token (and later the shared host
        # sums); the shared sends leave from the rows past the receive views.
        assert self.expert_local.shape[1] >= max(
            4 * self.routed_rows, 8 * self.block_rows
        )
        assert self.expert_host.shape[1] >= self.routed_rows
        assert self.shared_local.shape[1] >= 2 * self.shared_rows
        assert self.shared_host.shape[1] >= 4 * self.block_rows
        assert self.output_vmem.shape == (12, self.piece_rows, 128)

    @property
    def tokens(self):
        """The rank pair's tokens (its owned rows)."""
        return self.batch_size // 4

    @property
    def routed_rows(self):
        """FP32 transport rows of the pair's routed latents."""
        return self.tokens * self.latent // 256

    @property
    def shard_rows(self):
        """FP32 transport rows of a lane's token shard in the lane-block tail
        (batch / 8 tokens): the pair's routed sums run as its two shards, on
        the lane-block reductions' shapes."""
        return self.routed_rows // 2

    @property
    def shared_rows(self):
        """FP32 transport rows of four blocks of the pair's tokens."""
        return self.tokens * 4 * self.block // 256

    @property
    def block_rows(self):
        """FP32 transport rows of one block of the pair's tokens."""
        return self.tokens * self.block // 256

    @property
    def piece_rows(self):
        """BF16 rows of 128 of one block of the pair's tokens."""
        return self.tokens * self.block // 128

    @property
    def lane(self):
        return self.rank % 8

    @property
    def host(self):
        return self.rank // 8

    @property
    def pair(self):
        return self.lane // 2

    @staticmethod
    def _encode(value, rows):
        """FP32 values -> the MoE transport's FP32 words of their BF16 rows of
        128, ``rows`` words (as moe()'s encode_expert / encode_shared_shard)."""
        bits = tpu.bitcast(
            value.reshape(2 * rows, 128).astype(jnp.bfloat16), jnp.uint32
        )
        return jax.lax.bitcast_convert_type(bits, jnp.float32)

    @staticmethod
    def _decode(value):
        """The MoE transport's FP32 words -> their BF16 values in FP32."""
        return tpu.bitcast(
            jax.lax.bitcast_convert_type(value, jnp.uint32), jnp.bfloat16
        ).astype(jnp.float32)

    def _groups(self):
        """Row offsets of the batch tile's groups of ``tokens`` rows: row r
        holds the pair's token r % tokens."""
        return range(0, self.batch_size, self.tokens)

    # Routed experts: reduce the pair's tokens over the 32 ranks.
    def _routed_storage(self):
        # moe()'s routed send storage: every token's rows in token order, so
        # pair p's tokens are its p-th quarter.
        return self.expert_local.at[self.lane, : 4 * self.routed_rows, :]

    def _routed_send_view(self, target_pair):
        return self._routed_storage().reshape(4, self.routed_rows, 128).at[target_pair]

    def _routed_local_copy(self, offset):
        return tpu.make_async_remote_copy(
            self._routed_send_view((self.lane ^ offset) // 2),
            self.expert_local.at[self.lane, : self.routed_rows, :],
            self.send_semaphores.at[_TOKEN_PARALLEL_ROUTED_SEMAPHORE],
            self.receive_semaphores.at[_TOKEN_PARALLEL_ROUTED_SEMAPHORE],
            device_id=(self.rank ^ offset,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def _routed_host_copy(self, offset, sibling=False):
        view = self.expert_host.at[self.host, : self.routed_rows, :]
        target = self.rank ^ (8 * offset)
        return tpu.make_async_remote_copy(
            view,
            view,
            self.send_semaphores.at[6 + offset],
            self.receive_semaphores.at[6 + offset],
            # ``sibling``: the other core of that host's chip.
            device_id=(target ^ 1 if sibling else target,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def routed_send(self, local_expert_outputs):
        """Encode this rank's routed partials [batch, >= latent] and send each
        lane its pair's tokens."""
        self._routed_storage()[...] = self._encode(
            local_expert_outputs[:, : self.latent], 4 * self.routed_rows
        )
        for offset in range(7, 0, -1):
            self._routed_local_copy(offset).start()

    def routed_local_reduce(self):
        """The pair's eight-lane sum, BF16, into this host's slot."""
        view = self.expert_local.at[pl.ds(0, 7), pl.ds(0, self.routed_rows), :]
        for semaphores in (self.send_semaphores, self.receive_semaphores):
            tpu.make_async_copy(
                view, view, semaphores.at[_TOKEN_PARALLEL_ROUTED_SEMAPHORE]
            ).wait()
        receive = self.expert_local.at[self.lane, : self.routed_rows, :]
        receive[...] = self._routed_send_view(self.pair)[...]
        for shard in range(2):
            rows = pl.ds(shard * self.shard_rows, self.shard_rows)
            local = jnp.sum(self._decode(self.expert_local[:, rows, :]), axis=0)
            self.expert_host.at[self.host, rows, :][...] = self._encode(
                local, self.shard_rows
            )

    # The core-1 host round (odd_host_round): rank S = (host h, lane 2p + 1)
    # sends slot expert_host[h] to R = (h', 2p) and (h', 2p + 1) for every
    # h' != h on semaphore 6 + (h ^ h'), so every rank receives one copy an
    # offset, from its chip's core-1 rank on that host.
    # (a) Slot reuse: R reads slot h in layer L's t4 and only then starts its
    #     output round to the seven other owners of pair p, S among them (R ^ S
    #     is 8x or 8x + 1, both in _TOKEN_PARALLEL_PEERS). S waits for all
    #     seven before its next host round (send_outputs; after start_outputs
    #     the caller's finish_token_parallel_outputs, which
    #     moe_output_round_next_layer runs in the next layer's first code), so
    #     S's layer L + 1 copy lands after R's read and cannot signal R's
    #     semaphore 6 + x before R's layer-L wait.
    # (b) Layer 0's dense all-reduce also counts on semaphores 7..9 (other
    #     byte counts). S's layer-1 t4 follows its layer-1 attention host round
    #     (p2b), which waits for the p2b send of (h', 2p + 1). That send follows
    #     the layer-1 output projection's local round of host h' (all eight of
    #     its ranks, R among them), which needs R's layer-1 send, issued after
    #     R finished layer 0's all-reduce.
    # (c) S rewrites expert_host[h] only in the next layer's t3, and it waits
    #     for its six sends after the latent-up product (in the last layer too,
    #     so nothing is in flight at exit). Core-0 ranks start nothing on 7..9.
    #     A layer's balance: core 1 sends six and waits for six sends; every
    #     rank receives three and waits for three.
    def start_routed_host(self):

        @pl.when(self.rank % 2 == 1)
        def send():
            # The three core-0 copies first (the longer path): each core-0
            # rank's last copy is the third issued, each core-1 rank's the
            # sixth.
            for sibling in (True, False):
                for offset in range(3, 0, -1):
                    self._routed_host_copy(offset, sibling=sibling).start()

    def routed_host_reduce(self, tile):
        """The pair's latents summed over the four hosts, FP32, into every
        group of ``tile`` [batch, >= latent] (row r: token r % tokens)."""
        for offset in range(3, 0, -1):
            # The copy from that host's core-1 rank of this chip; the
            # core-1 ranks wait for their sends in finish_routed_host_sends.
            self._routed_host_copy(offset).wait_recv()
        per_shard = self.tokens // 2
        for shard in range(2):
            view = self.expert_host[
                :, pl.ds(shard * self.shard_rows, self.shard_rows), :
            ]
            sums = jnp.sum(self._decode(view), axis=0).reshape(per_shard, self.latent)
            for group in self._groups():
                first = group + shard * per_shard
                tile[first : first + per_shard, : self.latent] = sums

    def finish_routed_host_sends(self):
        """odd_host_round: the core-1 ranks wait for their six host-round sends
        (two an offset on its send semaphore). Nothing without it."""

        @pl.when(self.rank % 2 == 1)
        def wait():
            for sibling in (True, False):
                for offset in range(3, 0, -1):
                    self._routed_host_copy(offset, sibling=sibling).wait_send()

    # Shared expert: reduce-scatter to (tokens, block) owners.
    def _shared_send_view(self, target_lane):
        # decode_late_shared_down's spare rows past the receive views.
        return self.shared_local.at[
            target_lane, pl.ds(self.shared_rows, self.shared_rows), :
        ]

    def _shared_receive_view(self, source_lane):
        return self.shared_local.at[source_lane, : self.shared_rows, :]

    def _shared_local_copy(self, offset):
        return tpu.make_async_remote_copy(
            self._shared_send_view(self.lane ^ offset),
            self._shared_receive_view(self.lane),
            self.shared_send_semaphores.at[offset - 1],
            self.shared_receive_semaphores.at[offset - 1],
            device_id=(self.rank ^ offset,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def _shared_host_copy(self, offset):
        # The block for host h' leaves and lands in the sender's host slot.
        rows = pl.ds(
            pl.multiple_of((self.host ^ offset) * self.block_rows, 8), self.block_rows
        )
        view = self.shared_host.at[self.host, rows, :]
        return tpu.make_async_remote_copy(
            view,
            view,
            self.shared_send_semaphores.at[6 + offset],
            self.shared_receive_semaphores.at[6 + offset],
            device_id=(self.rank ^ (8 * offset),),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def begin_shared(self, shared_outputs):
        """Send lane m its pair's tokens' blocks 2h + m % 2 (h = 0..3) of this
        rank's shared-expert partial ``shared_outputs`` [batch, hidden] FP32
        (block 7, past the hidden columns, as zeros)."""
        for target_lane in range(8):
            first = target_lane // 2 * self.tokens
            blocks = []
            for host in range(4):
                block = 2 * host + target_lane % 2
                blocks.append(
                    jnp.zeros((self.tokens, self.block), jnp.float32)
                    if (block + 1) * self.block > self.hidden
                    else shared_outputs[
                        first : first + self.tokens,
                        block * self.block : (block + 1) * self.block,
                    ]
                )
            self._shared_send_view(target_lane)[...] = self._encode(
                jnp.concatenate(blocks, axis=1), self.shared_rows
            )
        self._shared_receive_view(self.lane)[...] = self._shared_send_view(self.lane)[
            ...
        ]
        for offset in range(7, 0, -1):
            self._shared_local_copy(offset).start()

    def finish_shared_local(self):
        """Sum the eight lanes (then BF16) and start the host round: host h'
        gets block 2h' + core of the pair's tokens."""
        for offset in range(7, 0, -1):
            self._shared_local_copy(offset).wait()
        local = jnp.sum(
            self._decode(self.shared_local[:, : self.shared_rows, :]), axis=0
        ).reshape(self.tokens, 4 * self.block)
        for host in range(4):
            self.shared_host.at[
                self.host, pl.ds(host * self.block_rows, self.block_rows), :
            ][...] = self._encode(
                local[:, host * self.block : (host + 1) * self.block], self.block_rows
            )
        for offset in range(3, 0, -1):
            self._shared_host_copy(offset).start()

    def finish_shared_host(self, tile):
        """This rank's block of its pair's tokens' shared-expert output summed
        over the four hosts, FP32, into every group of ``tile[:, :1024]``."""
        for offset in range(3, 0, -1):
            self._shared_host_copy(offset).wait()
        # The sum runs over every host block's rows, the lane-block shared sum's
        # shape; only this host's block holds all four hosts' rows. The routed
        # send storage (free since t3) holds the sums for this host's block.
        sums = self.expert_local.at[self.lane, : 8 * self.block_rows, :]
        sums[...] = jnp.sum(
            self._decode(self.shared_host[:, : 4 * self.block_rows, :]), axis=0
        )
        mine = (
            sums.reshape(4, 2 * self.block_rows, 128)
            .at[self.host][...]
            .reshape(self.tokens, self.block)
        )
        for group in self._groups():
            tile[group : group + self.tokens, : self.block] = mine

    def project(
        self,
        tile,
        latent_normalization,
        latent_up_vmem,
        latent_up_copy,
        *,
        epsilon,
        latent_feature_count,
    ):
        """The latent norm on the [batch, padded latent] ``tile`` of the pair's
        tokens and its latent_up block product: [batch, 1024] FP32 (row r:
        token r % tokens)."""
        # Columns past the latent keep the expert stream's zeros; the BF16
        # rounding is the routed gather's transport.
        routed = tile[...].astype(jnp.bfloat16).astype(jnp.float32)
        normalized = (
            routed
            * jax.lax.rsqrt(
                jnp.sum(routed * routed, axis=1, keepdims=True) / latent_feature_count
                + epsilon
            )
            * latent_normalization[...]
        ).astype(jnp.bfloat16)
        latent_up_copy.wait()
        return _dot(normalized[:, : self.latent], latent_up_vmem[...])

    def store_outputs(self, up, tile):
        """send_outputs' stores: this rank's BF16 block of the pair's tokens
        (``up`` plus the shared block) in the four send slots; slot 0 holds
        the pair's two rows (the chip-finished rows send it, _ChipRows)."""
        # The lane-block tail's ``(up + shared).astype(bf16)``: the compiler
        # picks the product's MXU accumulation (result-buffer or popped and
        # added per pass) by how the product is used, so it is used the same
        # way here (as AOT bundles of both tails show at 8 and 16 rows).
        local_output = (up + tile[:, : self.block]).astype(jnp.bfloat16)
        # Every row of the product is stored (the send slots repeat the
        # pair's tokens), as the lane-block transpose stores every row.
        for slot in range(4):
            self.output_vmem[slot] = local_output[
                slot * self.tokens : (slot + 1) * self.tokens
            ].reshape(self.piece_rows, 128)


def _one_trip_region(phase, body):
    """Run ``body()`` in a loop of one trip whose count is read at run time
    (``phase[0] >= 0``; ``phase`` is the SMEM reduction phase, never
    negative), so the compiler keeps the loop. The instruction overlays then
    place the loop as one region: code after a loop inside it stays in that
    loop's overlay instead of starting the next one."""
    pl.loop(0, (phase[0] >= 0).astype(jnp.int32))(lambda _: body())


def chip_rows_scratch():
    """The chip-finished rows' persistent scratch at 8 rows, (name, spec) in
    _ChipRows' field order: the receive slots, the send slot, and
    the send and receive DMA semaphores of its four rounds."""
    return [
        ("chip rows receive slots", tpu.VMEM((2, 8, 16, 128), jnp.bfloat16)),
        ("chip rows send slot", tpu.VMEM((16, 128), jnp.bfloat16)),
        ("chip rows send semaphores", tpu.SemaphoreType.DMA((4,))),
        ("chip rows receive semaphores", tpu.SemaphoreType.DMA((4,))),
    ]


@dataclasses.dataclass(frozen=True)
class _ChipRows:
    """The chip-finished residual rows (8 rows, rank rows, token-parallel
    latent-up). Rank (h, 2k + c) (host h, chip k, core
    c) owns rows 2k and 2k + 1, its rank pair's, and produces block b = 2h + c
    (1024 columns; block 7 is padding) of their MoE output.

    Producer step (``produce``: the end of each MoE tail and of layer 0's
    dense MLP): once its pair peer's q9 rows are in the prefix wire, the rank
    adds block b of the pair's prefix rows (its own row from the prefix, the
    peer's from the wire) to its BF16 block of the pair's output -- q0's
    ``(prefix + mixture).astype(bf16)`` on those columns -- and sends the sum
    to the finishing core of pair k on every chip (core k // 2), into that
    core's receive slot [k % 2, b]: sixteen messages, its own chip's by a
    local store when the rank is that core ("own": core == chip // 2, the
    core that finishes its chip's pair).

    Finishing step (``finish``, then ``gather``; the next layer's head, the
    epilogue for the last layer): core c of every chip waits for the sixteen
    blocks of pairs 2c and 2c + 1 (fifteen remote when own), assembles the
    pairs' next prefix rows (q0's result) and, pair by pair, runs the
    caller's per-pair code (the owners' q1: residual mixture and snapshots,
    or the final mixture) and the attention norm on the [2, hidden] rows,
    stores them in the normalized rows and copies them to the same rows of
    its sibling (rank ^ 1). The own core copies its chip's pair's prefix rows
    to the sibling, which needs them in q9 (its own row; its snapshot at a
    block boundary: ``snapshot_own_row``) and in its next producer step. At
    an aux capture each core also puts its four prefix rows in its own and
    its sibling's aux rows (the mixture rows, unused at these steps), which
    then hold all eight. Each core then waits for its sibling's four
    normalized rows (and the non-own core for its pair's prefix rows). The
    finishing step's sends drain at q9 (``drain``).

    Rounds, each on DMA semaphores of its own: FANOUT (producers to
    finishers), ROWS (normalized rows), PREFIX (the chip pair's prefix rows),
    AUX (an aux capture's prefix rows). The same sums per column, the same
    per-pair code on the same rows and the same snapshot values
    (bit-identical): the rows only travel.

    Ordering (layer L's blocks are finished in layer L + 1's head):
    (a) Receive slots. Finisher F reads its layer-L blocks in layer L + 1's
        head and only then sends its layer L + 1 output-projection local round
        (RANK_ROWS_LOCAL_SEMAPHORE, every rank of F's host). Producer P's
        layer L + 1 fan-out follows its layer L + 1 host round (p2b), which
        waits for P's lane peer on F's host (h_F, lane_P); that rank's host
        send follows its local round, which received F's send (or it is F).
        So P's next write of F's slot follows F's read, and F's FANOUT receive
        semaphore counts one layer's blocks at a time.
    (b) Send slot: P waits for its fan-out's sends before it writes the slot
        again (its next producer step) and after the layer loop.
    (c) ROWS, PREFIX and AUX targets. F writes sibling S's rows in layer L +
        1's head. S last read its normalized rows in its layer-L MoE (the
        input rows), before its routed send (t1), which F's t3 waited for (at
        layer 0: the dense all-reduce's local round). The PREFIX copy is the
        only remote write into a prefix: S, which F's copy targets, last read
        its prefix rows in its producer step (which reads whole tiles, every
        row) and wrote them in q9 before it, and its wait there covers its q9
        copy out of them; then it sends its fan-out, which F receives (F
        finishes S's pair). The AUX rows land in S's mixture rows, which only
        S's aux copy reads (waited at its drain). S consumes each round's
        messages in its layer L + 1 head, before its attention and so before
        its next t1, which F's next copies follow: no semaphore mixes layers.
        F's sources stay unwritten until its drain (q9) waits for the sends.
    (d) The output round's guarantee (a rank's MoE ended only once the eight
        owners of its pair had sent) becomes: no rank starts its attention,
        whose rounds land in other ranks' buffers, before all 32 producers
        have sent (sixteen to its finishing step, sixteen to its sibling's,
        whose rows it waits for).
    (e) The odd cores' host round: core-1 rank (h, 2p + 1) hears
        from (h', 2p) and (h', 2p + 1) for every h' before its next t4: their
        blocks reach it directly when it finishes pair p, else its sibling's
        rows follow them.
    """

    receive: Any  # [2, 8, 16, 128] BF16: block b of finished pair 2c + q at [q, b]
    send: Any  # [16, 128] BF16: the producer step's block
    send_semaphores: Any  # DMA [4]: FANOUT, ROWS, PREFIX, AUX
    receive_semaphores: Any  # DMA [4]
    rank: Any

    FANOUT, ROWS, PREFIX, AUX = range(4)
    block = 1024
    blocks = 7  # the prefix's blocks (7168 columns); block 7 is padding

    @property
    def core(self):
        return self.rank % 2

    @property
    def chip(self):
        """The chip on this rank's host, its rank pair."""
        return (self.rank % 8) // 2

    @property
    def own(self):
        """This rank finishes its chip's pair (pair chip, core chip // 2)."""
        return self.core == self.chip // 2

    @property
    def producer(self):
        """The block this rank produces: 2 * host + core."""
        return 2 * (self.rank // 8) + self.core

    def _fanout_copy(self, offset):
        # This rank's block to its pair's finishing core on the chip of rank
        # rank ^ offset (offset: host and chip bits), slot [chip % 2, block].
        return tpu.make_async_remote_copy(
            self.send,
            self.receive.at[self.chip % 2, self.producer],
            self.send_semaphores.at[self.FANOUT],
            self.receive_semaphores.at[self.FANOUT],
            device_id=(self.rank ^ offset ^ (self.core ^ self.chip // 2),),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def _wait_blocks(self, semaphores):
        # Fifteen 4 KiB messages, and a sixteenth where the own chip's block
        # travels to the sibling (an own rank stores that block locally).
        for view in (self.receive.at[0], self.receive.at[1, pl.ds(0, 7)]):
            tpu.make_async_copy(view, view, semaphores.at[self.FANOUT]).wait()

        @pl.when(jnp.logical_not(self.own))
        def sixteenth():
            view = self.receive.at[1, 7]
            tpu.make_async_copy(view, view, semaphores.at[self.FANOUT]).wait()

    def wait_sends(self):
        """The last producer step's sixteen (own: fifteen) sends."""
        self._wait_blocks(self.send_semaphores)

    def produce(self, block, prefix_vmem, peer_rows, *, wait_prefix, wait_sends):
        """The producer step. ``block(column)`` is this rank's BF16 [2, 1024]
        block of its pair's output, ``column`` the block's first prefix
        column; ``peer_rows(columns)`` the pair peer's q9 rows [2, 1024] at
        those prefix columns once ``wait_prefix()`` returns (whole-tile loads:
        Mosaic loads no tile-strided view at a traced column). ``wait_sends``:
        drain the last step's sends before the send slot is written."""
        chip, core = self.chip, self.core
        # Block 7 is past the prefix (zero padding; finishers never read it):
        # it takes block 6's prefix columns.
        column = pl.multiple_of(
            jnp.minimum(self.producer, self.blocks - 1) * self.block, self.block
        )
        if wait_sends:
            self.wait_sends()
        wait_prefix()
        for pair in range(4):

            @pl.when(chip == pair)
            def add_prefix(pair=pair):
                # q0's sum on this block's columns: the pair's prefix rows,
                # the peer's from its q9 copy.
                columns = pl.ds(column, self.block)
                prefix_rows = prefix_vmem[:, columns][2 * pair : 2 * pair + 2]
                row_indices = jax.lax.broadcasted_iota(jnp.int32, prefix_rows.shape, 0)
                prefix_rows = jnp.where(
                    row_indices == core, prefix_rows, peer_rows(columns)
                )
                self.send[...] = (
                    (prefix_rows + block(column))
                    .astype(jnp.bfloat16)
                    .reshape(self.send.shape)
                )

        @pl.when(self.own)
        def store_own_block():
            self.receive[chip % 2, self.producer] = self.send[...]

        # The farthest host first (host h ^ 2, then h ^ 1 and h ^ 3: the
        # hosts form a ring of four), on each host the farthest chip first.
        for host_offset in (2, 1, 3, 0):
            for chip_offset in (3, 1, 2, 0):
                if host_offset or chip_offset:
                    self._fanout_copy(8 * host_offset + 2 * chip_offset).start()
                else:
                    # This chip's finishing core: the sibling, unless own.
                    pl.when(jnp.logical_not(self.own))(
                        lambda: self._fanout_copy(0).start()
                    )

    def start_rows(self, ref, first, count, slot, destination=None):
        """Rows ``first`` .. ``first + count`` of ``ref`` to the same rows of
        the sibling's ``destination`` (default ``ref``; round ``slot``)."""
        rows = ref.at[pl.ds(first, count)]
        tpu.make_async_remote_copy(
            rows,
            (ref if destination is None else destination).at[pl.ds(first, count)],
            self.send_semaphores.at[slot],
            self.receive_semaphores.at[slot],
            device_id=(self.rank ^ 1,),
            device_id_type=pl.DeviceIdType.MESH,
        ).start()

    def wait_rows(self, ref, count, slot, *, sends=False):
        """``count`` rows of ``ref``'s width received (or sent) in ``slot``."""
        view = ref.at[pl.ds(0, count)]
        semaphores = self.send_semaphores if sends else self.receive_semaphores
        tpu.make_async_copy(view, view, semaphores.at[slot]).wait()

    def finish(
        self,
        prefix_vmem,
        normalized_vmem,
        mixed_vmem,
        *,
        finish_pair,
        normalize,
        aux=None,
        aux_vmem=None,
    ):
        """The finishing step up to its sends. ``finish_pair(pair)`` writes
        the pair's [2, hidden] rows into ``mixed_vmem`` (from the pair's
        prefix rows), ``normalize(mixed_vmem)`` normalizes them in place.
        ``aux``: the layer's aux capture flag (traced, or False: no captures;
        the rows go to ``aux_vmem`` [8, hidden]); None in the epilogue, which
        sends no prefix rows."""
        self._wait_blocks(self.receive_semaphores)
        for core in range(2):

            @pl.when(self.core == core)
            def finish_pairs(core=core):
                pairs = (2 * core, 2 * core + 1)
                for pair in pairs:
                    for index in range(self.blocks):
                        columns = slice(index * self.block, (index + 1) * self.block)
                        prefix_vmem[2 * pair : 2 * pair + 2, columns] = self.receive[
                            pair % 2, index
                        ].reshape(2, self.block)
                if aux is not None:
                    for pair in pairs:
                        # The chip's own pair (this core finishes it).
                        pl.when(self.chip == pair)(
                            functools.partial(
                                self.start_rows, prefix_vmem, 2 * pair, 2, self.PREFIX
                            )
                        )
                if aux is not None and aux is not False:

                    @pl.when(aux)
                    def aux_rows():
                        rows = pl.ds(4 * core, 4)
                        aux_vmem[rows] = prefix_vmem[rows]
                        self.start_rows(prefix_vmem, 4 * core, 4, self.AUX, aux_vmem)

                for pair in pairs:
                    finish_pair(pair)
                    normalize(mixed_vmem)
                    normalized_vmem[2 * pair : 2 * pair + 2] = mixed_vmem[...]
                    self.start_rows(normalized_vmem, 2 * pair, 2, self.ROWS)

    def gather(
        self, prefix_vmem, normalized_vmem, *, aux=None, aux_vmem=None, capture=None
    ):
        """The finishing step's waits: the sibling's four normalized rows;
        with ``aux`` (not None) the non-own core's pair's prefix rows and, at
        an aux capture, the sibling's four aux rows and ``capture()``."""
        self.wait_rows(normalized_vmem, 4, self.ROWS)
        if aux is None:
            return
        pl.when(jnp.logical_not(self.own))(
            lambda: self.wait_rows(prefix_vmem, 2, self.PREFIX)
        )
        if aux is not False:

            @pl.when(aux)
            def aux_rows():
                self.wait_rows(aux_vmem, 4, self.AUX)
                capture()

    def snapshot_own_row(self, blocks_vmem, prefix_vmem, layer_index):
        """At a block boundary, the non-own core's snapshot of its own row
        (q9 reads it; its sibling wrote the pair's). After ``gather``."""

        @pl.when(jnp.logical_not(self.own) & (layer_index % 12 == 0))
        def snapshot():
            row = self.rank % 8
            # The non-own rows: core 1 of chips 0 and 1, core 0 of chips 2, 3.
            value = prefix_vmem[6:7]
            for candidate in (1, 3, 4):
                value = jnp.where(
                    row == candidate, prefix_vmem[candidate : candidate + 1], value
                )
            row_blocks = blocks_vmem.at[row]
            block_mask = (
                jax.lax.broadcasted_iota(jnp.int32, row_blocks.shape, 0)
                == layer_index // 12
            )
            row_blocks[...] = jnp.where(
                block_mask, value.astype(jnp.float32), row_blocks[...]
            )

    def drain(self, rows_ref, *, aux=None, captured=None):
        """The finishing step's sends (and ``captured()``, the aux copy's
        wait, at an aux capture), before their sources are written again:
        q9 (the pair's prefix rows) and the MoE input gather. ``rows_ref``:
        any [>= 4, hidden] BF16 ref (wait sizes)."""
        self.wait_rows(rows_ref, 4, self.ROWS, sends=True)
        if aux is None:
            return
        pl.when(self.own)(lambda: self.wait_rows(rows_ref, 2, self.PREFIX, sends=True))
        if aux is not False:

            @pl.when(aux)
            def aux_rows():
                self.wait_rows(rows_ref, 4, self.AUX, sends=True)
                captured()


def moe(
    hidden_ref: TensorLike,  # [batch_size, hidden_size]
    output_ref: TensorLike,  # [batch_size, hidden_size] or owned token rows
    *,
    weights: MixtureOfExpertsWeights,
    workspace: MixtureOfExpertsWorkspace,
    communication_workspace: AttentionCommunicationWorkspace,
    selected_expert_count: int = 16,
    epsilon: float = 1e-5,
    latent_feature_count: int = 3584,
    group_pending_expert_routes: bool = False,
    token_scatter_output: bool = False,
    routed_reduce_scatter: bool = False,
    after_experts=None,
    after_routing_scores=None,
    prepare_weights_vmem=None,
    live_rows=None,
    steal=None,
    token_parallel_up: bool = False,
    latent_input_prefetch=None,
    chip_fanout=None,
) -> None:
    """Execute one mixture-of-experts layer inside a Pallas program.

    ``token_scatter_output`` leaves each of the ``token_scatter_owners`` local
    row owners (the four rank pairs) with its batch // owners rows.

    ``live_rows`` masks null serving slots before route prefetch/compaction;
    the router scores and shared expert still use the compiled batch shape.

    ``prepare_weights_vmem`` optionally supplies caller-owned VMEM for the
    latent-down, shared gate/up and shared down projections instead of a
    scoped allocation.

    ``steal`` (grouped B8/B16 routes on the
    expert schedule) runs the sibling expert steal (_ExpertStealStep): the
    staging families, the protocol's scratch (expert_steal.scratch_shapes and
    return_scratch_shapes), the tag both cores put in their packets and
    ``accumulators`` [1 + slots, batch_size, latent_size] FP32 whose first
    entry is ``workspace.routed_outputs_vmem``.

    ``token_parallel_up``: the
    token-scattered tail of _TokenParallelUp; ``weights`` then carries the
    rank's ``latent_up_tp`` block, whose copy starts with the last expert pair.

    ``latent_input_prefetch`` (with
    the presorted router): the caller's copy of the latent-down weight into
    ``prepare_weights_vmem[0]``, already started; the MoE waits for it and
    runs the latent product and the latent all-gather's sends before the
    router products.

    The stream, the steal combine and the routed send run in one region
    (_one_trip_region).
    ``chip_fanout`` (with
    ``token_parallel_up``) replaces the output round: it is called with the
    send slot holding this rank's BF16 block of its pair's rows ([tokens *
    1024 / 128, 128]) and ``output_ref`` is not written.
    """
    batch_size, hidden_size = hidden_ref.shape
    expert_count = weights.routing_projection.shape[1]
    expert_output_size = weights.expert_down_projection.shape[-1]
    local_expert_count = weights.expert_gate_up_projection.shape[0]
    expert_tensor_parallel = 32 * local_expert_count // expert_count
    half_experts = (
        weights.expert_gate_up_projection_vmem.shape[-1]
        < weights.expert_gate_up_projection.shape[-1]
    )
    # MXFP4 experts: eight values a uint32 word.
    expert_width = weights.expert_down_projection.shape[1] * 8
    expert_input_size = weights.expert_gate_up_projection.shape[1] * 8
    shared_width = weights.shared_down_projection.shape[0]
    expert_prefetch_slot_count = 4
    # The HBM experts' width; half experts run at half of it.
    route_columns = (2 if half_experts else 1) * selected_expert_count

    router_slots = weights.routing_projection_vmem.shape[0]

    expert_gate_up_vmem = weights.expert_gate_up_projection_vmem
    expert_gate_up_scale_vmem = weights.expert_gate_up_scales_vmem
    expert_down_vmem = weights.expert_down_projection_vmem
    expert_down_scale_vmem = weights.expert_down_scales_vmem
    selected_experts_vmem = workspace.selected_experts_vmem
    selected_probabilities_vmem = workspace.selected_probabilities_vmem
    local_route_counts_vmem = workspace.local_route_counts_vmem
    probability_totals_vmem = workspace.probability_totals_vmem
    shared_outputs_vmem = workspace.shared_outputs_vmem
    routed_outputs_vmem = workspace.routed_outputs_vmem
    shared_sharded = shared_outputs_vmem.shape[1] < hidden_size
    # The pooled shared-down weight stays resident in region B until the
    # MoE tail, so the shards are projected when the reduce-scatter starts.
    shared_down_weights = (
        prepare_weights_vmem[2] if prepare_weights_vmem is not None else None
    )
    assert not shared_sharded or shared_down_weights is not None, (
        "shared shards need pooled weights"
    )
    gate_up_accumulator_vmem = workspace.gate_up_accumulator_vmem
    down_accumulator_vmem = workspace.down_accumulator_vmem
    processed_routes_vmem = workspace.processed_routes_vmem
    expert_schedule = None
    if workspace.expert_schedule_smem is not None:
        # Schedule positions run to the used-expert count + 2 (< 128).
        expert_schedule = _expert_schedule(
            processed_routes_vmem.at[:8],
            workspace.expert_schedule_smem,
            workspace.expert_schedule_semaphore,
        )
    first_compact_source_vmem = workspace.first_compact_source_vmem
    second_compact_source_vmem = workspace.second_compact_source_vmem
    shared_send_semaphores = workspace.shared_send_semaphores
    shared_receive_semaphores = workspace.shared_receive_semaphores
    output_vmem = workspace.output_vmem
    output_send_semaphores = workspace.output_send_semaphores
    output_receive_semaphores = workspace.output_receive_semaphores
    latent_send_semaphores = workspace.latent_send_semaphores
    latent_receive_semaphores = workspace.latent_receive_semaphores
    shared_local_reduction_vmem = communication_workspace.shared_local_reduction_vmem
    expert_local_reduction_vmem = communication_workspace.expert_local_reduction_vmem
    shared_host_reduction_vmem = communication_workspace.shared_host_reduction_vmem
    expert_host_reduction_vmem = communication_workspace.expert_host_reduction_vmem
    routed_send_vmem = communication_workspace.routed_send_vmem
    send_semaphores = communication_workspace.send_semaphores
    receive_semaphores = communication_workspace.receive_semaphores
    reduction_phase = communication_workspace.reduction_phase
    latent_vmem = communication_workspace.latent_gather_vmem
    rank = jax.lax.axis_index("tp")
    token_parallel = None
    if token_parallel_up:
        token_parallel = _TokenParallelUp(
            batch_size,
            expert_output_size,
            rank,
            shared_local_reduction_vmem,
            shared_host_reduction_vmem,
            expert_local_reduction_vmem,
            expert_host_reduction_vmem,
            shared_send_semaphores,
            shared_receive_semaphores,
            send_semaphores,
            receive_semaphores,
            output_vmem,
            output_send_semaphores,
            output_receive_semaphores,
            odd_host_round=True,
        )
    hidden = hidden_ref[...]

    def copy_expert(expert, slot, *, gate_up=True, down=True):
        return weights.make_expert_copies(
            expert,
            slot,
            gate_up=gate_up,
            down=down,
        )

    steal_step = None
    if steal is not None:
        steal_step = _ExpertStealStep(
            expert_steal.ExpertSteal(
                rank ^ 1,
                (
                    weights.expert_gate_up_projection,
                    weights.expert_gate_up_scales,
                    weights.expert_down_projection,
                    weights.expert_down_scales,
                ),
                steal.staging,
                steal.packets,
                steal.packet_tables,
                steal.semaphores,
                steal.errors,
                ready=steal.ready,
                returns=steal.returns,
                return_semaphores=steal.return_semaphores,
            ),
            group=expert_steal.expert_group(rank),
            local_expert_count=local_expert_count,
            live_rows=live_rows,
            accumulators=steal.accumulators,
            weights=weights,
        )
        copy_expert = _steal_copy_expert(weights, local_expert_count)

    latent_output_copy = weights.make_latent_output_copy()
    overlap_latent_gather = selected_expert_count >= 12
    # The presorted top-k at 8 and 16
    # rows with both router halves; the latent all-gather starts after the
    # router products (its 31 sends leave before the top-k).
    presorted_routing = (
        batch_size in (8, 16)
        and router_slots == 2
        and group_pending_expert_routes
        and selected_expert_count == 16
        and expert_count == 896
    )
    router_latent_overlap = presorted_routing and overlap_latent_gather
    overlap_shared_routing = router_latent_overlap and shared_sharded
    # The latent-down weight was
    # copied during the attention, so the latent product and its sends lead.
    latent_first = latent_input_prefetch is not None
    # With both reduce-scatters, the
    # shared down projection and the start of its reduce-scatter run after the
    # routed send. Its pooled weight must outlive the experts (the caller
    # keeps it clear of latent-up's region).
    late_shared_down = (
        routed_reduce_scatter
        and batch_size in (6, *SCATTER_BATCHES)
        and group_pending_expert_routes
        and not shared_sharded
        and not overlap_shared_routing
        and prepare_weights_vmem is not None
        # Four shared transport rows a token: receive views, then send views.
        and 2 * 4 * batch_size <= shared_local_reduction_vmem.shape[1]
    )
    latent_slot = reduction_phase[0] % 2

    def latent_copy(offset):
        view = latent_vmem.at[:, pl.ds(rank * 128, 128)]
        return tpu.make_async_remote_copy(
            view,
            view,
            latent_send_semaphores.at[latent_slot],
            latent_receive_semaphores.at[latent_slot],
            device_id=(rank ^ offset,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def wait_for_latent_gather():
        view = latent_vmem.at[:, : 31 * 128]
        tpu.make_async_copy(view, view, latent_send_semaphores.at[latent_slot]).wait()
        tpu.make_async_copy(
            view, view, latent_receive_semaphores.at[latent_slot]
        ).wait()

    def start_latent_gather(latent_input_projection_vmem, latent_input_copy):
        latent_input_copy.wait()
        latent_vmem[:, pl.ds(rank * 128, 128)] = _dot(
            hidden, latent_input_projection_vmem[...]
        ).astype(jnp.bfloat16)
        for offset in (
            31,
            30,
            29,
            27,
            23,
            15,
            28,
            26,
            25,
            22,
            21,
            19,
            14,
            13,
            11,
            7,
            24,
            20,
            18,
            17,
            12,
            10,
            9,
            6,
            5,
            3,
            16,
            8,
            4,
            2,
            1,
        ):
            latent_copy(offset).start()

    def prepare_batch(
        latent_input_projection_vmem,
        latent_input_copy_semaphore,
        shared_gate_up_projection_vmem,
        shared_down_projection_vmem,
        dense_copy_semaphores,
    ):
        if latent_first:
            latent_input_copy = latent_input_prefetch
        else:
            latent_input_copy = tpu.make_async_copy(
                weights.latent_input_projection,
                latent_input_projection_vmem,
                latent_input_copy_semaphore,
            )
            latent_input_copy.start()
        dense_copies = SimpleNamespace(
            gate_up=tpu.make_async_copy(
                weights.shared_gate_up_projection,
                shared_gate_up_projection_vmem,
                dense_copy_semaphores.at[0],
            ),
            down=tpu.make_async_copy(
                weights.shared_down_projection,
                shared_down_projection_vmem,
                dense_copy_semaphores.at[1],
            ),
        )
        _start_async_copies(dense_copies)
        if latent_first:
            # The latent product reads only the hidden rows and the latent-down
            # weight (resident since the attention): its 31 sends leave before
            # the router products instead of after them.
            start_latent_gather(latent_input_projection_vmem, latent_input_copy)

        shared_route_prefix = jnp.int32(1)
        prefetched_expert_count = jnp.int32(0)

        def prefetch_shared_route_prefix(
            winners,
            owned_locally,
            route_counts,
            unused_selected_experts,
        ):
            # Router selection order is not the sorted expert-id order of
            # grouped execution. Its weight slots can only be populated once
            # all routes are known; otherwise a wait can consume another
            # expert's correctly sized DMA without detecting the mismatch.
            del unused_selected_experts
            nonlocal shared_route_prefix, prefetched_expert_count
            shared_route_prefix *= jnp.all(winners == winners[0]).astype(jnp.int32)
            halves = 2 if half_experts else 1
            should_prefetch = (
                shared_route_prefix
                * owned_locally.astype(jnp.int32)[0]
                * (
                    halves * route_counts[0] + halves - 1 < expert_prefetch_slot_count
                ).astype(jnp.int32)
            )

            @pl.when(should_prefetch != 0)
            def start_expert_copy():
                for half in range(halves):
                    _start_async_copies(
                        copy_expert(
                            halves * (winners[0] % local_expert_count) + half,
                            halves * route_counts[0] + half,
                        )
                    )

            prefetched_expert_count += halves * should_prefetch

        def prepare_shared_compute():
            dense_copies.gate_up.wait()
            shared_gate_up = (
                _dot(hidden, shared_gate_up_projection_vmem[...])
                .astype(jnp.bfloat16)
                .astype(jnp.float32)
            )
            middle = _gated_activation(
                shared_gate_up[:, :shared_width],
                shared_gate_up[:, shared_width:],
            )
            if not overlap_shared_routing:
                dense_copies.down.wait()
            if late_shared_down:
                # The BF16 activation (exact in FP32) waits in the shared
                # outputs for the down projection after the routed send.
                shared_outputs_vmem[:, :shared_width] = middle.astype(jnp.float32)
            else:
                shared_outputs_vmem[...] = _dot(
                    middle, shared_down_projection_vmem[...]
                )

        def overlap_routing_with_latent_gather(selection):
            if selection == 3 and overlap_latent_gather and not router_latent_overlap:
                start_latent_gather(
                    latent_input_projection_vmem,
                    latent_input_copy,
                )

        def route_for_steal():
            planner = steal_step.planner(batch_size, selected_expert_count)
            probability_totals = _route_hidden_states(
                hidden,
                weights.routing_projection_vmem,
                weights.routing_bias,
                workspace.routing_scores_vmem,
                send_semaphores.at[0],
                receive_semaphores.at[0],
                selected_expert_count=selected_expert_count,
                local_expert_count=local_expert_count,
                expert_tensor_parallel=expert_tensor_parallel,
                on_local_selection=prefetch_shared_route_prefix,
                after_selection=overlap_routing_with_latent_gather,
                after_scores=after_routing_scores,
                live_rows=live_rows,
                wait_for_projection_half=(
                    weights.wait_for_routing_projection_half
                    if router_slots == 2
                    else None
                ),
                steal_planner=planner,
                presorted=presorted_routing,
            )
            if presorted_routing:
                # Plan, start the copies and the schedule with one batch of
                # scalar moves; the probabilities follow (probability_totals
                # is finish_probabilities here).
                routes = steal_step.begin_scheduled(
                    planner,
                    steal.tag,
                    schedule=expert_schedule,
                    copy_expert=copy_expert,
                    slot_count=expert_prefetch_slot_count,
                    gate_up_first_pair=late_shared_down,
                    defer_second_pair=False,
                )
                return (*routes, probability_totals)
            # Plan, send the packet and push the given slabs first.

        (
            selected_experts,
            selected_probabilities,
            local_route_counts,
            selected_probability_totals,
        ) = (
            route_for_steal()
            if steal_step is not None
            else _route_hidden_states(
                hidden,
                weights.routing_projection_vmem,
                weights.routing_bias,
                workspace.routing_scores_vmem,
                send_semaphores.at[0],
                receive_semaphores.at[0],
                selected_expert_count=selected_expert_count,
                local_expert_count=local_expert_count,
                expert_tensor_parallel=expert_tensor_parallel,
                on_local_selection=prefetch_shared_route_prefix,
                after_selection=overlap_routing_with_latent_gather,
                after_scores=after_routing_scores,
                live_rows=live_rows,
                wait_for_projection_half=(
                    weights.wait_for_routing_projection_half
                    if router_slots == 2
                    else None
                ),
                presorted=presorted_routing,
            )
        )

        def store_routes(selected_experts, selected_probabilities, local_route_counts):
            selected_experts_vmem[...] = jnp.pad(
                selected_experts,
                ((0, 0), (0, 128 - route_columns)),
            )
            selected_probabilities_vmem[...] = jnp.pad(
                selected_probabilities,
                ((0, 0), (0, 128 - route_columns)),
            )
            local_route_counts_vmem[...] = jnp.broadcast_to(
                local_route_counts[:, None], local_route_counts_vmem.shape
            )

        store_routes(selected_experts, selected_probabilities, local_route_counts)
        scheduled_steal = steal_step is not None and presorted_routing
        if scheduled_steal:
            # begin_scheduled started the copies and the schedule; now the
            # probabilities (the planner's, in the routes' selection slots).
            selected_probability_totals = selected_probability_totals()
            selected_probabilities_vmem[...] = jnp.pad(
                steal_step.planner_state.probabilities,
                ((0, 0), (0, 128 - route_columns)),
            )
        probability_totals_vmem[...] = jnp.broadcast_to(
            selected_probability_totals[:, None],
            probability_totals_vmem.shape,
        )
        if not scheduled_steal:
            _start_initial_expert_weight_copies(
                selected_experts,
                local_route_counts,
                copy_expert,
                slot_count=expert_prefetch_slot_count,
                already_started=prefetched_expert_count,
                group_pending_routes=group_pending_expert_routes,
                first_staged_expert=None if steal_step is None else local_expert_count,
                # Without the shared down projection the experts start sooner:
                # the first pair's gate/up slabs go ahead of its down slabs.
                gate_up_first_pair=late_shared_down,
            )

        prepare_shared_compute()

        if steal_step is not None:
            # The sibling's packet (sent when it planned) arrived during the
            # shared expert. After a mismatch, run what it sent.
            def replace_routes(routes):
                store_routes(*routes)
                expert_schedule.copy.wait()
                _start_expert_schedule(
                    expert_schedule, routes[0], routes[2], local_expert_count
                )

            steal_step.receive(replace_routes)

    latent_down_vmem, shared_gate_up_vmem, shared_down_vmem = prepare_weights_vmem
    pl.run_scoped(
        lambda latent_semaphore, dense_semaphores: prepare_batch(
            latent_down_vmem,
            latent_semaphore,
            shared_gate_up_vmem,
            shared_down_vmem,
            dense_semaphores,
        ),
        tpu.SemaphoreType.DMA,
        tpu.SemaphoreType.DMA((2,)),
    )

    shared_rows = ((hidden_size + 1023) // 1024) * 8
    shared_payload = shared_rows // 2
    expert_rows = expert_output_size // 128
    expert_payload = expert_rows // 2
    # The routed reduce-scatter gives each local lane ceil(batch / 8) tokens
    # (B6 pads to eight).
    tokens_per_lane = -(-batch_size // 8)
    lane_payload = tokens_per_lane * expert_payload
    # Each lane consumes only its 1024-column shared-expert output shard;
    # reduce-scattering it avoids replicating all 7168 columns, with the same
    # BF16 rounding points.
    reduce_scatter_shared_output = (
        batch_size in (6, *SCATTER_BATCHES) and group_pending_expert_routes
    )
    # The routed payload is eight contiguous token shards: each local lane
    # reduces one, then a local all-gather restores the batch for latent-up.
    reduce_scatter_routed_output = routed_reduce_scatter
    shared_shard_width = 1024
    shared_shard_rows = shared_shard_width // 128
    shared_shard_payload = shared_shard_rows // 2

    def encode_shared(value, destination):
        transport_batch_size = value.shape[0]
        packed = tpu.bitcast(
            value.reshape(transport_batch_size * shared_rows, 128).astype(jnp.bfloat16),
            jnp.uint32,
        )
        destination[: transport_batch_size * shared_payload, :] = (
            jax.lax.bitcast_convert_type(packed, jnp.float32)
        )

    def decode_shared(value):
        transport_batch_size = value.shape[1] // shared_payload
        decoded = tpu.bitcast(
            jax.lax.bitcast_convert_type(value, jnp.uint32), jnp.bfloat16
        ).astype(jnp.float32)
        return jnp.sum(decoded, axis=0).reshape(transport_batch_size, shared_rows * 128)

    def encode_shared_shard(value, destination):
        transport_batch_size = value.shape[0]
        packed = tpu.bitcast(
            value.reshape(transport_batch_size * shared_shard_rows, 128).astype(
                jnp.bfloat16
            ),
            jnp.uint32,
        )
        destination[: transport_batch_size * shared_shard_payload, :] = (
            jax.lax.bitcast_convert_type(packed, jnp.float32)
        )

    def decode_shared_shard(value):
        transport_batch_size = value.shape[1] // shared_shard_payload
        decoded = tpu.bitcast(
            jax.lax.bitcast_convert_type(value, jnp.uint32), jnp.bfloat16
        ).astype(jnp.float32)
        return jnp.sum(decoded, axis=0).reshape(
            transport_batch_size, shared_shard_width
        )

    def encode_expert(value, destination):
        transport_batch_size = value.shape[0]
        bits = tpu.bitcast(
            value[:, :expert_output_size]
            .reshape(transport_batch_size * expert_rows, 128)
            .astype(jnp.bfloat16),
            jnp.uint32,
        )
        destination[: transport_batch_size * expert_payload, :] = (
            jax.lax.bitcast_convert_type(bits, jnp.float32)
        )

    def decode_expert(value):
        transport_batch_size = value.shape[1] // expert_payload
        values = tpu.bitcast(
            jax.lax.bitcast_convert_type(value, jnp.uint32), jnp.bfloat16
        ).astype(jnp.float32)
        return jnp.sum(values, axis=0).reshape(transport_batch_size, expert_output_size)

    def decode_gathered_experts(value):
        values = tpu.bitcast(
            jax.lax.bitcast_convert_type(value, jnp.uint32), jnp.bfloat16
        ).astype(jnp.float32)
        return values.reshape(8 * tokens_per_lane, expert_output_size)[:batch_size]

    def shared_copy(payload, offset, across_hosts=False):
        lane, host = rank % 8, rank // 8
        view = (
            shared_host_reduction_vmem.at[host, :payload, :]
            if across_hosts
            else shared_local_reduction_vmem.at[lane, :payload, :]
        )
        semaphore = 6 + offset if across_hosts else offset - 1
        peer = rank ^ (8 * offset if across_hosts else offset)
        return tpu.make_async_remote_copy(
            view,
            view,
            shared_send_semaphores.at[semaphore],
            shared_receive_semaphores.at[semaphore],
            device_id=(peer,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def shared_shard_send_view(target_lane):
        if late_shared_down:
            # After the routed send, cross-host routed packets may already
            # be landing in the expert host buffer: send from the rows past
            # the receive views of the shared receive buffer instead.
            return shared_local_reduction_vmem.at[
                target_lane,
                pl.ds(
                    batch_size * shared_shard_payload,
                    batch_size * shared_shard_payload,
                ),
                :,
            ]
        # Reuse the expert host buffer until the routed local reduction
        # finishes and needs it for its normal role.

    def shared_shard_receive_view(source_lane):
        return shared_local_reduction_vmem.at[
            source_lane, : batch_size * shared_shard_payload, :
        ]

    def shared_shard_copy(offset):
        source_lane = rank % 8
        target_lane = source_lane ^ offset
        return tpu.make_async_remote_copy(
            shared_shard_send_view(target_lane),
            shared_shard_receive_view(source_lane),
            shared_send_semaphores.at[offset - 1],
            shared_receive_semaphores.at[offset - 1],
            device_id=(rank ^ offset,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def expert_copy(payload, offset, across_hosts=False):
        view = (
            expert_host_reduction_vmem.at[rank // 8, :payload, :]
            if across_hosts
            else expert_local_reduction_vmem.at[rank % 8, :payload, :]
        )
        semaphore = 6 + offset if across_hosts else offset - 1
        peer = rank ^ (8 * offset if across_hosts else offset)
        return tpu.make_async_remote_copy(
            view,
            view,
            send_semaphores.at[semaphore],
            receive_semaphores.at[semaphore],
            device_id=(peer,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def routed_send_storage():
        return expert_local_reduction_vmem.at[rank % 8, : 8 * lane_payload, :]

    def expert_shard_send_view(target_lane):
        return routed_send_storage().reshape(8, lane_payload, 128).at[target_lane]

    def expert_shard_receive_view(source_lane):
        return expert_local_reduction_vmem.at[source_lane, :lane_payload, :]

    def expert_shard_copy(offset):
        source_lane = rank % 8
        target_lane = source_lane ^ offset
        return tpu.make_async_remote_copy(
            expert_shard_send_view(target_lane),
            expert_shard_receive_view(source_lane),
            send_semaphores.at[offset - 1],
            receive_semaphores.at[offset - 1],
            device_id=(rank ^ offset,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def begin_shared_reduction(local_shared_outputs):
        if reduce_scatter_shared_output:
            lane = rank % 8
            for target_lane in range(7):
                columns = slice(
                    target_lane * shared_shard_width,
                    (target_lane + 1) * shared_shard_width,
                )
                encode_shared_shard(
                    _dot(local_shared_outputs, shared_down_weights[:, columns])
                    if shared_sharded
                    else local_shared_outputs[:, columns],
                    shared_shard_send_view(target_lane),
                )
            shared_shard_send_view(7)[...] = jnp.zeros(
                (batch_size * shared_shard_payload, 128),
                jnp.float32,
            )
            shared_shard_receive_view(lane)[...] = shared_shard_send_view(lane)[...]
            for offset in range(7, 0, -1):
                shared_shard_copy(offset).start()

        else:
            payload = local_shared_outputs.shape[0] * shared_payload
            assert payload <= shared_local_reduction_vmem.shape[1]
            encode_shared(
                local_shared_outputs,
                shared_local_reduction_vmem.at[rank % 8],
            )
            for offset in range(7, 0, -1):
                shared_copy(payload, offset).start()

    def finish_shared_reduction(payload):
        if reduce_scatter_shared_output:
            for offset in range(7, 0, -1):
                shared_shard_copy(offset).wait()
            encode_shared_shard(
                decode_shared_shard(shared_local_reduction_vmem[:, :payload, :]),
                shared_host_reduction_vmem.at[rank // 8],
            )
        else:
            for offset in range(7, 0, -1):
                shared_copy(payload, offset).wait()
            encode_shared(
                decode_shared(shared_local_reduction_vmem[:, :payload, :]),
                shared_host_reduction_vmem.at[rank // 8],
            )
        for offset in range(3, 0, -1):
            shared_copy(payload, offset, True).start()

    def finish_shared_host_reduction(payload, reduced_shared_outputs):
        for offset in range(3, 0, -1):
            shared_copy(payload, offset, True).wait()
        if reduce_scatter_shared_output:
            lane = rank % 8

            @pl.when(lane < 7)
            def store_shared_shard():
                (
                    reduced_shared_outputs
                    if shared_sharded
                    else reduced_shared_outputs.at[
                        :, pl.ds(lane * shared_shard_width, shared_shard_width)
                    ]
                )[...] = decode_shared_shard(shared_host_reduction_vmem[:, :payload, :])
        else:
            reduced_shared_outputs[...] = decode_shared(
                shared_host_reduction_vmem[:, :payload, :]
            )

    def finish_reductions(
        local_expert_outputs,
        reduced_expert_outputs,
        reduced_shared_outputs,
    ):
        transport_batch_size = local_expert_outputs.shape[0]
        shared_transport_payload = transport_batch_size * (
            shared_shard_payload if reduce_scatter_shared_output else shared_payload
        )
        expert_transport_payload = transport_batch_size * expert_payload
        assert shared_transport_payload <= shared_local_reduction_vmem.shape[1]
        # The late shared sends leave from the rows past the receive views.
        assert (
            not late_shared_down
            or 2 * shared_transport_payload <= shared_local_reduction_vmem.shape[1]
        )
        assert (
            reduce_scatter_routed_output
            or expert_transport_payload <= expert_local_reduction_vmem.shape[1]
        )
        assert routed_send_vmem is None or reduce_scatter_routed_output

        latent_output_copy.start()
        if reduce_scatter_routed_output:
            routed_scatter_storage = routed_send_storage()
            encode_expert(local_expert_outputs, routed_scatter_storage)
            for offset in range(7, 0, -1):
                expert_shard_copy(offset).start()
        else:
            encode_expert(
                local_expert_outputs,
                expert_local_reduction_vmem.at[rank % 8],
            )
            for offset in range(7, 0, -1):
                expert_copy(expert_transport_payload, offset).start()

        if after_experts is not None:
            after_experts()

        if late_shared_down:
            # While the routed shards travel: the shared down projection of
            # the activation kept from before the experts, then the shared
            # reduce-scatter's sends (the same shards as before the experts).
            shared_outputs_vmem[...] = _dot(
                shared_outputs_vmem[:, :shared_width].astype(jnp.bfloat16),
                shared_down_weights[...],
            )
            begin_shared_reduction(shared_outputs_vmem[...])
        if not late_shared_down:
            finish_shared_reduction(shared_transport_payload)

        if reduce_scatter_routed_output:
            lane = rank % 8
            for offset in range(7, 0, -1):
                expert_shard_copy(offset).wait()
            owned_shard = expert_shard_send_view(lane)[...]
            expert_shard_receive_view(lane)[...] = owned_shard
            encode_expert(
                decode_expert(expert_local_reduction_vmem[:, :lane_payload, :]),
                expert_host_reduction_vmem.at[rank // 8],
            )
            for offset in range(3, 0, -1):
                expert_copy(lane_payload, offset, True).start()
            if late_shared_down:
                # The shared local round lands during the cross-host wait;
                # its host round starts before the routed gather.
                finish_shared_reduction(shared_transport_payload)
            for offset in range(3, 0, -1):
                expert_copy(lane_payload, offset, True).wait()

            reduced_token = decode_expert(
                expert_host_reduction_vmem[:, :lane_payload, :]
            )
            encode_expert(
                reduced_token,
                expert_local_reduction_vmem.at[lane],
            )
            for offset in range(7, 0, -1):
                expert_copy(lane_payload, offset).start()
            for offset in range(7, 0, -1):
                expert_copy(lane_payload, offset).wait()
            reduced_expert_outputs[:, :expert_output_size] = decode_gathered_experts(
                expert_local_reduction_vmem[:, :lane_payload, :]
            )
            finish_shared_host_reduction(
                shared_transport_payload, reduced_shared_outputs
            )
            reduction_phase[0] += 2
            return
        for offset in range(7, 0, -1):
            expert_copy(expert_transport_payload, offset).wait()
        encode_expert(
            decode_expert(expert_local_reduction_vmem[:, :expert_transport_payload, :]),
            expert_host_reduction_vmem.at[rank // 8],
        )
        for offset in range(3, 0, -1):
            expert_copy(expert_transport_payload, offset, True).start()
        for offset in range(3, 0, -1):
            expert_copy(expert_transport_payload, offset, True).wait()
        reduced_expert_outputs[...] = jnp.zeros(
            reduced_expert_outputs.shape, jnp.float32
        )
        reduced_expert_outputs[:, :expert_output_size] = decode_expert(
            expert_host_reduction_vmem[:, :expert_transport_payload, :]
        )

        finish_shared_host_reduction(shared_transport_payload, reduced_shared_outputs)
        reduction_phase[0] += 2

    if not late_shared_down:
        begin_shared_reduction(shared_outputs_vmem[...])
    if overlap_latent_gather:
        wait_for_latent_gather()

    def run_expert_stream(progress=None, after_gate_up=None):
        _run_routed_expert_stream(
            latent_vmem,
            selected_experts_vmem[:, :route_columns],
            selected_probabilities_vmem[:, :route_columns],
            local_route_counts_vmem[:, 0],
            probability_totals_vmem[:, 0],
            expert_gate_up_vmem,
            expert_gate_up_scale_vmem,
            expert_down_vmem,
            expert_down_scale_vmem,
            routed_outputs_vmem,
            gate_up_accumulator_vmem,
            down_accumulator_vmem,
            processed_routes_vmem,
            first_compact_source_vmem,
            second_compact_source_vmem,
            copy_expert,
            expert_input_size=expert_input_size,
            expert_width=expert_width,
            expert_output_size=expert_output_size,
            group_pending_routes=group_pending_expert_routes,
            progress=progress,
            expert_schedule=expert_schedule,
            stolen=None if steal_step is None else steal_step.stream_hooks(),
            after_gate_up=after_gate_up,
        )

    # The token-parallel tail's
    # steal combine and routed send end the expert loop's overlay.
    send_in_expert_region = token_parallel is not None

    def send_routed_partials():
        if steal_step is not None:
            # Before the reductions: the given experts' outputs after the own.
            steal_step.combine(routed_outputs_vmem, expert_output_size)
        token_parallel.routed_send(routed_outputs_vmem[...])

    def run_with_latent_up_copy(started):
        # The token-parallel tail leaves the latent-up copy no routed gather
        # to land behind, and its region-B storage holds the routing weights
        # until the stream: start it with the last expert pair (whose slabs
        # were issued a pair or more earlier), clear of the first pairs' slabs
        # and of the next layer's weights issued after the stream.
        started[0] = 0

        def start_with_last_pair(iteration):
            last_pair = (
                2 * iteration + 2 >= expert_schedule.table[SCHEDULE_EXPERT_COUNT, 0]
            )

            @pl.when(last_pair & (started[0] == 0))
            def start():
                latent_output_copy.start()
                started[0] = 1

        # Once the last pair's first gate/up slabs have landed: the copy
        # then follows them instead of sharing the HBM with them.
        run_expert_stream(after_gate_up=start_with_last_pair)

        @pl.when(started[0] == 0)
        def start_without_pairs():
            # No pair ran (no local routes, or every row's routes alike).
            latent_output_copy.start()

    if token_parallel is not None and send_in_expert_region:
        # The combine and the sends then end the expert loop's instruction
        # overlay: its switch to the next overlay runs while they are in
        # flight.
        def expert_region():
            pl.run_scoped(run_with_latent_up_copy, tpu.SMEM((1,), jnp.int32))
            send_routed_partials()

        _one_trip_region(reduction_phase, expert_region)
    else:
        run_expert_stream()

    if steal_step is not None and token_parallel is None:
        # Before the reductions: the given experts' outputs after the own.
        steal_step.combine(routed_outputs_vmem, expert_output_size)
    if token_parallel is not None:
        if after_experts is not None:
            after_experts()
        shared_outputs_vmem[...] = _dot(
            shared_outputs_vmem[:, :shared_width].astype(jnp.bfloat16),
            shared_down_weights[...],
        )
        token_parallel.begin_shared(shared_outputs_vmem)
        token_parallel.routed_local_reduce()
        token_parallel.start_routed_host()
        if late_shared_down:
            # The shared local round lands during the cross-host wait.
            token_parallel.finish_shared_local()
        # The routed outputs (sent in t1) hold the norm's tile from here on.
        token_parallel.routed_host_reduce(routed_outputs_vmem)
        up = token_parallel.project(
            routed_outputs_vmem,
            weights.latent_normalization,
            weights.latent_output_projection_vmem,
            latent_output_copy,
            epsilon=epsilon,
            latent_feature_count=latent_feature_count,
        )
        # The core-1 ranks' host-round
        # sends drain during the product.
        token_parallel.finish_routed_host_sends()
        # Started in t4, the shared host round lands during the product
        # (no routed gather to hide it behind).
        token_parallel.finish_shared_host(routed_outputs_vmem)
        token_parallel.store_outputs(up, routed_outputs_vmem)
        chip_fanout(output_vmem.at[0])
        # The lane-block tail's three reduction phases.
        reduction_phase[0] += 3
        return
    finish_reductions(
        routed_outputs_vmem[...],
        routed_outputs_vmem,
        shared_outputs_vmem,
    )
    routed = routed_outputs_vmem[...].astype(jnp.bfloat16).astype(jnp.float32)
    normalized = (
        routed
        * jax.lax.rsqrt(
            jnp.sum(routed * routed, axis=1, keepdims=True) / latent_feature_count
            + epsilon
        )
        * weights.latent_normalization[...]
    ).astype(jnp.bfloat16)
    latent_output_copy.wait()
    # The contraction is independent across batch rows. Let Mosaic lower
    # it as one native row tile so the resident weight is consumed once.
    up = _dot(
        normalized[:, :expert_output_size],
        weights.latent_output_projection_vmem[...],
    )

    local_output = (
        up
        + (
            shared_outputs_vmem[...]
            if shared_sharded
            else shared_outputs_vmem[:, pl.ds((rank % 8) * 1024, 1024)]
        )
    ).astype(jnp.bfloat16)
    if token_scatter_output:
        # Each lane owns 1024 hidden columns for all tokens. Send each peer
        # only the rows owned by its local row owner (rank pair or rank).
        # All seven transfers are independent messages, so the token /
        # feature transpose completes in one communication phase.
        owners = 4
        tokens_per_pair = batch_size // owners
        payload_rows = tokens_per_pair * 1024 // 128
        lane = rank % 8
        pair = lane // (8 // owners)
        send = output_vmem.at[pl.ds(0, owners)]
        receive = output_vmem.at[pl.ds(owners, 8)]
        for target_pair in range(owners):
            row_start = target_pair * tokens_per_pair
            send[target_pair] = local_output[
                row_start : row_start + tokens_per_pair
            ].reshape(payload_rows, 128)
        receive[lane] = send[pair]
        copies = []
        for offset in range(7, 0, -1):
            target_lane = lane ^ offset
            target_pair = target_lane // (8 // owners)
            copy = tpu.make_async_remote_copy(
                send.at[target_pair],
                receive.at[lane],
                output_send_semaphores.at[offset - 1],
                output_receive_semaphores.at[offset - 1],
                device_id=(rank ^ offset,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            copy.start()
            copies.append(copy)
        for copy in copies:
            copy.wait()

        for source_lane in range(7):
            block = receive[source_lane].reshape(tokens_per_pair, 1024)
            output_ref[:, pl.ds(source_lane * 1024, 1024)] = block
    else:
        output_vmem[:, pl.ds((rank % 8) * 1024, 1024)] = local_output
        _gather_output_shards(
            output_vmem,
            output_send_semaphores,
            output_receive_semaphores,
            reduction_phase[0] % 2,
        )
        output_ref[...] = output_vmem[:batch_size, :hidden_size].astype(
            hidden_ref.dtype
        )
    reduction_phase[0] += 1


STREAM_SEMAPHORES = 8


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class KimiDeltaAttentionWeights:
    """KDA parameters and their persistent projection-copy resources."""

    gate_projection: TensorLike  # [hidden_size, 128]
    gate_projection_vmem: Any  # [hidden_size, 128]
    input_projection: TensorLike  # [hidden_size, 1664]
    input_projection_vmem: Any  # [hidden_size, 1664]
    feature_gate_projection: TensorLike  # [128, 384]
    feature_gate_projection_vmem: Any  # [128, 384]
    # [384, hidden_size], or [768, hidden_size / 2] after paired-rank repartitioning.
    output_projection: TensorLike
    output_projection_vmem: Any  # [384, hidden_size] or [768, hidden_size / 2]
    convolution_filter: TensorLike  # [4, 3, 3, 128]
    exp_log_decay_rate: TensorLike  # [3, 1]
    time_step_bias: TensorLike  # [3, 128]
    output_normalization: TensorLike  # [128] or [8, 128]
    projection_copy_semaphores: Any  # [4]

    def make_projection_copies(self) -> SimpleNamespace:
        """Create the asynchronous projection-weight copies."""
        return SimpleNamespace(
            gate=tpu.make_async_copy(
                self.gate_projection,
                self.gate_projection_vmem,
                self.projection_copy_semaphores.at[0],
            ),
            feature_gate=tpu.make_async_copy(
                self.feature_gate_projection,
                self.feature_gate_projection_vmem,
                self.projection_copy_semaphores.at[1],
            ),
            input=tpu.make_async_copy(
                self.input_projection,
                self.input_projection_vmem,
                self.projection_copy_semaphores.at[2],
            ),
            output=tpu.make_async_copy(
                self.output_projection,
                self.output_projection_vmem,
                self.projection_copy_semaphores.at[3],
            ),
        )


def _kda_row_chunk(batch_size: int) -> int:
    """Rows per KDA recurrence chunk above B8 (smaller batches run whole).
    TP32 B128 and above use four: eight-row chunks exceed the compiler's VMEM
    although _vmem_budget accepts them."""
    return 8 if batch_size < 128 else 4


# A KDA layer's filter, decay rate and
# time-step bias as FP32 rows (rank_loader.copy_free_families).
COPY_FREE_FILTER = (1, 4 * 3 * 3 * 128)
COPY_FREE_HEADS = (1, 3 * 128)


def _lane_rows(ref, rows, start=0):
    """``[rows, 128]``: row ``r`` is lanes ``start + 128 r ..`` (128 lanes)
    of the ``[1, width]`` ref."""
    return jnp.concatenate(
        [ref[:, start + 128 * r : start + 128 * (r + 1)] for r in range(rows)],
        axis=0,
    )


def _kda_filter(ref):
    """The short-conv filter ``[4, 3, 3, 128]`` (tap, q/k/v, head, channel)
    from its ref, held as such or as a copy-free row (``COPY_FREE_FILTER``)."""
    return jnp.stack(
        [
            jnp.stack([_lane_rows(ref, 3, 384 * (3 * tap + part)) for part in range(3)])
            for tap in range(4)
        ]
    )


def _kda_heads(ref):
    """A per-head KDA weight from its ref: the decay rate ``[3, 1]`` and
    time-step bias ``[3, 128]`` as held, or ``[3, 128]`` from a copy-free row
    (``COPY_FREE_HEADS``; the decay rate repeated over its head's lanes,
    which gives the same products)."""
    return _lane_rows(ref, 3)


def kda(
    hidden_ref: TensorLike,  # [batch_size, hidden_size]
    output_ref: TensorLike,  # [batch_size, hidden_size]
    updated_convolution_history_ref: TensorLike,  # [batch_size, 3, 3, 4, 128]
    updated_recurrent_state_ref: TensorLike,  # [batch_size, 3, 128, 128]
    *,
    weights: KimiDeltaAttentionWeights,
    convolution_history_ref: TensorLike,  # [batch_size, 3, 3, 4, 128]
    recurrent_state_ref: TensorLike,  # [batch_size, 3, 128, 128]
    communication_workspace: AttentionCommunicationWorkspace,
    epsilon: float = 1e-5,
    decay_lower_bound: float = -5.0,
    token_scatter_output: bool = False,
    rank_rows: bool = False,
    defer_host_round: bool = False,
    sequence_rows: int = 1,
    wait_for_state=None,
    on_state_updated=None,
) -> None:
    """Execute one Kimi Delta Attention layer inside a Pallas program.

    ``rank_rows`` (token scatter at 8 and 16 rows): the output projection
    leaves each rank its own half of its pair's rows (_project_attention_2d).
    ``defer_host_round`` (with ``rank_rows``): the projection returns with its
    cross-host round in flight; the caller runs finish_rank_rows_host_round.
    """
    batch_size, hidden_size = hidden_ref.shape
    head_count, channels_per_head = 3, 128

    def input_product(product):
        """The input projection's FP32 product in BF16."""
        return product.astype(jnp.bfloat16)

    def run(
        reduction_vmem,
        attended_vmem=None,
        projected_vmem=None,
        gate_vmem=None,
        output_gate_vmem=None,
    ):
        weight_copies = weights.make_projection_copies()

        attention_width = head_count * channels_per_head
        weight_copies.gate.wait()
        gate_features = _dot(hidden_ref[...], weights.gate_projection_vmem[...]).astype(
            jnp.bfloat16
        )

        weight_copies.feature_gate.wait()
        feature_gate_vmem = weights.feature_gate_projection_vmem
        raw_recurrent_gate = _dot(gate_features, feature_gate_vmem[...])
        raw_recurrent_gate = (
            raw_recurrent_gate.astype(jnp.bfloat16)
            .reshape(batch_size, head_count, channels_per_head)
            .astype(jnp.float32)
        )

        weight_copies.input.wait()
        projected = input_product(
            _dot(hidden_ref[...], weights.input_projection_vmem[...])
        )
        queries_keys_values = projected[:, : 3 * attention_width].reshape(
            batch_size, 3, head_count, channels_per_head
        )
        projected_tail = projected[:, 3 * attention_width :]
        output_gate = projected_tail[:, :attention_width].reshape(
            batch_size, head_count, channels_per_head
        )
        update_rate = (
            projected_tail[:, attention_width : attention_width + head_count]
            .reshape(batch_size, head_count, 1)
            .astype(jnp.float32)
        )
        if wait_for_state is not None:
            wait_for_state()
        decay = decay_lower_bound * jax.nn.sigmoid(
            jnp.exp(_kda_heads(weights.exp_log_decay_rate))[None]
            * (raw_recurrent_gate + _kda_heads(weights.time_step_bias)[None])
        )
        if sequence_rows == 1:

            def recurrence(rows, history_ref=None, state_ref=None):
                # ``history_ref``/``state_ref``: a streamed chunk's buffers
                # (updated in place), else the whole-batch state refs.
                convolution_history = (
                    convolution_history_ref[rows, :, :, :head_count]
                    if history_ref is None
                    else history_ref[:, :, :, :head_count]
                )
                recurrent_state = (
                    recurrent_state_ref[rows] if state_ref is None else state_ref[...]
                ).astype(jnp.float32)
                convolution_window = jnp.concatenate(
                    (convolution_history, queries_keys_values[rows][:, None]), axis=1
                )
                filtered_queries_keys_values = jax.nn.silu(
                    jnp.sum(
                        convolution_window.astype(jnp.float32)
                        * _kda_filter(weights.convolution_filter).astype(jnp.float32)[
                            None
                        ],
                        axis=1,
                    )
                ).astype(jnp.bfloat16)
                query, key, value = (
                    filtered_queries_keys_values[:, 0].astype(jnp.float32),
                    filtered_queries_keys_values[:, 1].astype(jnp.float32),
                    filtered_queries_keys_values[:, 2].astype(jnp.float32),
                )
                query *= (
                    jax.lax.rsqrt(jnp.sum(query * query, axis=-1, keepdims=True) + 1e-6)
                    * channels_per_head**-0.5
                )
                key *= jax.lax.rsqrt(jnp.sum(key * key, axis=-1, keepdims=True) + 1e-6)
                next_recurrent_state = recurrent_state * jnp.exp(decay[rows])[..., None]
                predicted_value = jnp.sum(key[..., None] * next_recurrent_state, axis=2)
                state_update = jax.nn.sigmoid(update_rate[rows]) * (
                    value - predicted_value
                )
                next_recurrent_state += key[..., None] * state_update[..., None, :]
                attended_rows = jnp.sum(query[..., None] * next_recurrent_state, axis=2)
                updated_convolution_history_ref[rows, :, :, :head_count] = (
                    convolution_window[:, 1:]
                )
                updated_recurrent_state_ref[rows] = next_recurrent_state.astype(
                    updated_recurrent_state_ref.dtype
                )
                return attended_rows

            attended = recurrence(slice(None))
        else:
            convolution_filter = _kda_filter(weights.convolution_filter).astype(
                jnp.float32
            )

            def run_sequence(first, history, state, store):
                """The rows of the sequence at ``first`` from its input conv
                ``history`` and recurrent ``state``; ``store(offset, history,
                state)`` writes row ``first + offset``'s post-states."""
                window = jnp.concatenate(
                    (history, queries_keys_values[first : first + sequence_rows]),
                    axis=0,
                )
                state = state.astype(jnp.float32)
                rows = []
                for offset in range(sequence_rows):
                    row = first + offset
                    filtered = jax.nn.silu(
                        jnp.sum(
                            window[offset : offset + 4].astype(jnp.float32)
                            * convolution_filter,
                            axis=0,
                        )
                    ).astype(jnp.bfloat16)
                    query = filtered[0].astype(jnp.float32)
                    key = filtered[1].astype(jnp.float32)
                    value = filtered[2].astype(jnp.float32)
                    query *= (
                        jax.lax.rsqrt(
                            jnp.sum(query * query, axis=-1, keepdims=True) + 1e-6
                        )
                        * channels_per_head**-0.5
                    )
                    key *= jax.lax.rsqrt(
                        jnp.sum(key * key, axis=-1, keepdims=True) + 1e-6
                    )
                    state = state * jnp.exp(decay[row])[..., None]
                    predicted_value = jnp.sum(key[..., None] * state, axis=1)
                    state_update = jax.nn.sigmoid(update_rate[row]) * (
                        value - predicted_value
                    )
                    state = state + key[..., None] * state_update[:, None, :]
                    rows.append(jnp.sum(query[..., None] * state, axis=1)[None])
                    # Match separate decode steps: the current output uses
                    # FP32 updated state, but the next token sees stored state.
                    saved_state = state.astype(recurrent_state_ref.dtype)
                    store(offset, window[offset + 1 : offset + 4], saved_state)
                    state = saved_state.astype(jnp.float32)
                return rows

            attended_rows = []
            for first in range(0, batch_size, sequence_rows):

                def store(offset, history, state, first=first):
                    updated_convolution_history_ref[
                        first + offset, :, :, :head_count
                    ] = history
                    updated_recurrent_state_ref[first + offset] = state

                attended_rows += run_sequence(
                    first,
                    convolution_history_ref[first, :, :, :head_count],
                    recurrent_state_ref[first],
                    store,
                )
            attended = jnp.concatenate(attended_rows, axis=0)
        attended = attended.astype(jnp.bfloat16).astype(jnp.float32)
        attended *= jax.lax.rsqrt(
            jnp.mean(attended * attended, axis=-1, keepdims=True) + epsilon
        )
        normalization = (
            weights.output_normalization[...]
            if len(weights.output_normalization.shape) == 1
            else weights.output_normalization[0]
        )
        attended = (attended * normalization).astype(jnp.bfloat16) * jax.nn.sigmoid(
            output_gate.astype(jnp.float32)
        ).astype(jnp.bfloat16)
        if on_state_updated is not None:
            on_state_updated()

        weight_copies.output.wait()
        _project_attention_2d(
            attended.reshape(batch_size, attention_width),
            weights.output_projection_vmem,
            output_ref,
            reduction_vmem,
            communication_workspace.shared_local_reduction_vmem,
            communication_workspace.shared_host_reduction_vmem,
            communication_workspace.attention_features_vmem,
            communication_workspace.attention_output_vmem,
            communication_workspace.send_semaphores,
            communication_workspace.receive_semaphores,
            communication_workspace.reduction_phase,
            _dot,
            token_scatter_output=token_scatter_output,
            rank_rows=rank_rows,
            staging=communication_workspace.projection_staging_vmem,
            gather_wire=communication_workspace.attention_gather_vmem,
            defer_host_round=defer_host_round,
        )

    pl.run_scoped(
        run,
        tpu.VMEM((batch_size, 3584 if batch_size > 32 else 8192), jnp.float32),
        *(
            (tpu.VMEM((batch_size, head_count, channels_per_head), jnp.float32),)
            if batch_size > 8 and sequence_rows == 1
            else ()
        ),
    )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class MultiHeadLatentAttentionWeights:
    """MLA parameters and their persistent projection-copy resources."""

    query_down_projection: TensorLike  # [hidden_size, 1536]
    query_down_projection_vmem: Any  # [hidden_size, 1536]
    key_value_down_projection: TensorLike  # [hidden_size, 640]
    key_value_down_projection_vmem: Any  # [hidden_size, 640]
    query_up_projection: TensorLike  # [1536, 768]
    query_up_projection_vmem: Any  # [1536, 768]
    key_value_up_projection: TensorLike  # [512, 768]
    key_value_up_projection_vmem: Any  # [512, 768]
    output_gate_projection: TensorLike  # [hidden_size, 384]
    output_gate_projection_vmem: Any  # [hidden_size, 384]
    # [384, hidden_size], or [768, hidden_size / 2] after paired-rank repartitioning.
    output_projection: TensorLike
    output_projection_vmem: Any  # [384, hidden_size] or [768, hidden_size / 2]
    query_normalization: TensorLike  # [1, 1536]
    key_value_normalization: TensorLike  # [1, 512]
    projection_copy_semaphores: Any  # [6]

    def make_projection_copies(self) -> SimpleNamespace:
        """Create the asynchronous projection-weight copies."""
        return SimpleNamespace(
            query_down=tpu.make_async_copy(
                self.query_down_projection,
                self.query_down_projection_vmem,
                self.projection_copy_semaphores.at[0],
            ),
            key_value_down=tpu.make_async_copy(
                self.key_value_down_projection,
                self.key_value_down_projection_vmem,
                self.projection_copy_semaphores.at[1],
            ),
            query_up=tpu.make_async_copy(
                self.query_up_projection,
                self.query_up_projection_vmem,
                self.projection_copy_semaphores.at[2],
            ),
            key_value_up=tpu.make_async_copy(
                self.key_value_up_projection,
                self.key_value_up_projection_vmem,
                self.projection_copy_semaphores.at[3],
            ),
            output_gate=tpu.make_async_copy(
                self.output_gate_projection,
                self.output_gate_projection_vmem,
                self.projection_copy_semaphores.at[4],
            ),
            output=tpu.make_async_copy(
                self.output_projection,
                self.output_projection_vmem,
                self.projection_copy_semaphores.at[5],
            ),
        )


PAGE_TOKENS = 256  # tokens per paged MLA cache page (two 128-token read tiles)
MLA_LAYERS = 24


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, slots=True)
class MultiHeadLatentAttentionWorkspace:
    """Persistent VMEM and semaphores used by one MLA invocation."""

    # Unused placeholders ([8, 128] and one DMA semaphore): the DCP attention
    # keeps its pages in mla_dcp's workspace.
    key_cache_vmem: Any
    value_cache_vmem: Any
    cache_copy_semaphores: Any
    query_vmem: Any  # [batch_size, 3, 256]
    output_gate_values_vmem: Any  # [batch_size, 384]
    new_key_vmem: Any  # [batch_size, 3, 256]
    new_value_vmem: Any  # [batch_size, 3, 128]
    maximum_vmem: Any  # [batch_size, 3, 1]
    denominator_vmem: Any  # [batch_size, 3, 1]
    accumulator_vmem: Any  # [batch_size, 3, 128]


def mla(
    position_ref: TensorLike,  # [batch_size]
    hidden_ref: TensorLike,  # [batch_size, hidden_size]
    output_ref: TensorLike,  # [batch_size, hidden_size]
    new_key_ref: TensorLike,  # [batch_size, padded_head_count, 256]
    new_value_ref: TensorLike,  # [batch_size, padded_head_count, 128]
    *,
    weights: MultiHeadLatentAttentionWeights,
    workspace: MultiHeadLatentAttentionWorkspace,
    communication_workspace: AttentionCommunicationWorkspace,
    dcp,
    epsilon: float = 1e-5,
    synchronize_devices: bool = True,
    weights_are_prefetched: bool = False,
    token_scatter_output: bool = False,
    rank_rows: bool = False,
    defer_host_round: bool = False,
    sequence_rows: int = 1,
    dsa: dsa_decode.DecodeIndexer | None = None,
    hand_out: Callable[[], None] | None = None,
    after_query_up: Callable[[], None] | None = None,
    wait_for_input: Callable[[], None] | None = None,
) -> None:
    """Execute one multi-head latent-attention layer inside a Pallas program.

    ``dcp`` (``(mla_dcp.DcpCache, mla_dcp.DcpWorkspace)``) is the cache: decode
    context parallel attention (see ``mla_dcp``) over this rank's token shard
    of the latent pages in vLLM's unified pools, attended in latent space for
    the whole DCP group's heads. The new token's latent row ``[512 normalized
    | 64 rope | 64 zero]`` is handed out through ``new_key_ref`` rows 0..2
    (lanes 0:256, 256:512, then 512:640 and 128 zero lanes) for the commit;
    ``new_value_ref`` is zero.

    ``rank_rows``, ``defer_host_round``: as for :func:`kda`.

    Consecutive groups of ``sequence_rows`` rows belong to one sequence and
    share one cache entry. Within a group, rows represent consecutive tokens
    and attend causally to earlier rows from the same invocation.

    ``dsa`` (Kimi-K3.1): the layer's indexer (``dsa_decode.DecodeIndexer``);
    each row then attends only its selected tokens, and the attention's page
    reads start once the selection is known.

    ``hand_out``: called once the new
    rows are in ``new_key_ref`` / ``new_value_ref`` (e.g. to start their
    hand-out copies); nothing writes them afterwards.

    ``after_query_up``: called once
    q-up has run; nothing reads the q-up weight afterwards.

    ``wait_for_input``:
    called once the q/kv-up, output gate and indexer weight copies have
    started and before the first read of ``hidden_ref`` (e.g. to wait for
    the copies that fill it); nothing before it reads ``hidden_ref``.
    """
    batch_size, hidden_size = hidden_ref.shape

    weight_copies = weights.make_projection_copies()

    def start_copy(name):
        getattr(weight_copies, name).start()

    def projection(name, x):
        """``x`` times a projection in FP32."""
        guard = communication_workspace.reduction_phase[0] >= 0
        getattr(weight_copies, name).wait()
        return _dot(x, getattr(weights, f"{name}_projection_vmem")[...])

    def make_attention(selection=None, prime=True):
        attention = mla_dcp.DcpAttention(
            *dcp,
            position_ref,
            batch_size,
            sequence_rows=sequence_rows,
            cache_verify_rows=sequence_rows > 1 and dcp[0].dtype == jnp.float8_e4m3fn,
            selection=selection,
        )
        if prime:
            attention.prime()
        return attention

    def absorbed_queries():
        """W_UK absorbed into this rank's queries (score scale folded in),
        [B, 3, 640] FP32."""
        weight_copies.key_value_up.wait()
        # m_kb [512, 768]: head h's key columns h*256 : +128, value columns +128 : +256.
        up = weights.key_value_up_projection_vmem
        query = workspace.query_vmem[...]  # [B, 3, 256]: nope 128 | rope 64 | 64
        scale = 192**-0.5
        absorbed = []
        for head in range(3):
            latent_query = jax.lax.dot_general(
                query[:, head, :128],
                up[:, head * 256 : head * 256 + 128],
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            absorbed.append(
                jnp.concatenate(
                    (
                        latent_query,
                        query[:, head, 128:192].astype(jnp.float32),
                        jnp.zeros((batch_size, 64), jnp.float32),
                    ),
                    axis=1,
                )
                * scale
            )
        return jnp.stack(absorbed, axis=1)

    # PROTOTYPE: with DSA the attention's query all-gather leaves right after
    # the indexer's own query gather has landed, so it flies under the scoring.
    queries_sent = (
        dsa is not None
        and not mla_dcp.chunked(batch_size)  # chunked calls send per chunk
    )
    # The attention's gather wait, query
    # unpack and state reset run in the selection's second exchange round.
    queries_staged = queries_sent

    def project_and_select():
        """q6: the projections, the new latent row's hand-out and (DSA) the
        selection; returns the new latent row and the attention."""
        start_copy("query_up")
        start_copy("key_value_up")
        start_copy("output_gate")
        if dsa is not None:
            dsa.start()

        dcp_attention = make_attention() if dsa is None else None
        if dsa is not None:
            # When the selection will mark every attention step (its dense regime),
            # the first steps' pages do not depend on it: start them now, as the
            # selection-free attention does, and only the key copies after it.
            early_prime = dsa.dense_attention(dcp[0], position_ref, batch_size)

            @pl.when(early_prime)
            def prime_pages():
                make_attention()

        def query_down():
            """q-down and its norm: the normalized q-latent (BF16)."""
            weight_copies.query_down.wait()
            query_latent = (
                _dot(hidden_ref[...], weights.query_down_projection_vmem[...])
                .astype(jnp.bfloat16)
                .astype(jnp.float32)
            )

            # The pooled output projection overwrites the q-down projection,
            # so it may only load once that is consumed. The pool views are
            # reinterpret casts, so the compiler need not see that this copy
            # aliases the q-down loads above; a region (on a runtime condition
            # that is never false) keeps it from being hoisted over them.
            @pl.when(communication_workspace.reduction_phase[0] >= 0)
            def start_output_projection_copy():
                start_copy("output")

            return (
                query_latent
                * jax.lax.rsqrt(
                    jnp.mean(query_latent * query_latent, axis=1, keepdims=True)
                    + epsilon
                )
                * weights.query_normalization[...]
            ).astype(jnp.bfloat16)

        # 8-row verify calls: the indexer reads only the normalized q-latent
        # and the hidden rows, so its query gather leaves first and the rest of
        # q6 (with the attention's query packet) runs under its flight; the
        # packet's remote copies leave once it has landed.
        overlap = dsa is not None and batch_size == sequence_rows == 8
        if overlap:
            # q-down alone in a block (a loop of one trip, the count read at
            # run time): the compiler's MXU assignment splits a product's f32
            # accumulation by what else shares its region, and alone each
            # q-down column tile stays one chain of K-steps in order. kv-down,
            # beside q-up and the head gates, sums its second column tile as
            # two chains.
            query_latent = pl.loop(
                0,
                (communication_workspace.reduction_phase[0] >= 0).astype(jnp.int32),
                init_carry=jnp.zeros((batch_size, 1536), jnp.bfloat16),
            )(lambda _, carry: query_down())
        else:
            query_latent = query_down()

        def latent_row():
            """kv-down and its norm, q-up (the attention's queries) and the
            new token's latent row, handed out for the owner's commit."""
            weight_copies.key_value_down.wait()
            compressed = _dot(
                hidden_ref[...], weights.key_value_down_projection_vmem[...]
            ).astype(jnp.bfloat16)
            key_value_latent = compressed[:, :512].astype(jnp.float32)
            key_value_latent = (
                key_value_latent
                * jax.lax.rsqrt(
                    jnp.mean(
                        key_value_latent * key_value_latent,
                        axis=1,
                        keepdims=True,
                    )
                    + epsilon
                )
                * weights.key_value_normalization[...]
            ).astype(jnp.bfloat16)
            workspace.query_vmem[...] = (
                projection("query_up", query_latent)
                .astype(jnp.bfloat16)
                .reshape(batch_size, 3, 256)
            )
            if after_query_up is not None:
                after_query_up()
            new_latent = jnp.concatenate(
                (
                    key_value_latent,
                    compressed[:, 512:576],
                    jnp.zeros((batch_size, 64), jnp.bfloat16),
                ),
                axis=1,
            )
            new_key_ref[:, 0] = new_latent[:, :256]
            new_key_ref[:, 1] = new_latent[:, 256:512]
            new_key_ref[:, 2] = jnp.concatenate(
                (new_latent[:, 512:], jnp.zeros((batch_size, 128), jnp.bfloat16)),
                axis=1,
            )
            new_value_ref[:, :3] = jnp.zeros((batch_size, 3, 128), jnp.bfloat16)
            if hand_out is not None:
                hand_out()
            return new_latent

        in_gather = {}
        if not overlap:
            new_latent = latent_row()
        if dsa is not None:

            def during_gather():
                in_gather["latent"] = latent_row()
                if queries_sent:
                    sender = in_gather["sender"] = make_attention(prime=False)
                    sender.pack_queries(
                        absorbed_queries(),
                        in_gather["latent"].astype(jnp.float32),
                        dcp[0].layer % 2,
                    )

            def send_queries_early():
                if overlap:
                    in_gather["sender"].start_query_sends(dcp[0].layer % 2)
                    return
                make_attention(prime=False).send_queries(
                    absorbed_queries(), new_latent.astype(jnp.float32), dcp[0].layer % 2
                )

            def stage_queries():
                make_attention(prime=False).stage_queries(dcp[0].layer % 2)

            # The query gather's second
            # stage, at that scoring step (DcpAttention.query_relay).
            relay = None
            if queries_sent and mla_dcp.query_relay_applies(batch_size):
                relay = (
                    10,
                    lambda: make_attention(prime=False).relay_queries(dcp[0].layer % 2),
                )

            def prime_keys_early(selection):
                # The staged prologue no longer covers the first key copies'
                # latency: they start once the keys scratch is complete.
                pl.when(early_prime)(make_attention(selection, prime=False).prime_keys)

            dcp_attention = make_attention(
                dsa.selection(
                    dcp[0],
                    position_ref,
                    hidden_ref[...],
                    query_latent,
                    dcp[0].layer % 2,
                    after_gather=send_queries_early if queries_sent else None,
                    in_exchange=stage_queries if queries_staged else None,
                    keys_ready=prime_keys_early if queries_staged else None,
                    during_gather=during_gather if overlap else None,
                    during_score=relay,
                ),
                prime=False,
            )
            if overlap:
                new_latent = in_gather["latent"]
            if not queries_staged:
                pl.when(early_prime)(dcp_attention.prime_keys)
            pl.when(jnp.logical_not(early_prime))(dcp_attention.prime)
        return new_latent, dcp_attention

    # One trip; the count is read at run time (the phase is never
    # negative) so the loop stays and the overlays start a new overlay
    # after it. The selection holds only refs: the attention is rebuilt
    # from it after the loop.
    selections = []

    def one_trip(_, carry):
        latent, attention = project_and_select()
        selections.append(attention.selection)
        return latent

    new_latent = pl.loop(
        0,
        (communication_workspace.reduction_phase[0] >= 0).astype(jnp.int32),
        init_carry=jnp.zeros((batch_size, 640), jnp.bfloat16),
    )(one_trip)
    dcp_attention = make_attention(selections[0], prime=False)
    workspace.maximum_vmem[...] = jnp.full((batch_size, 3, 1), -jnp.inf, jnp.float32)
    workspace.denominator_vmem[...] = jnp.zeros((batch_size, 3, 1), jnp.float32)
    workspace.accumulator_vmem[...] = jnp.zeros((batch_size, 3, 128), jnp.float32)

    def attend_dcp():
        """DCP attention: W_UK absorbed into this rank's queries (score scale
        folded in), latent-space attention over the group's token shards
        (``mla_dcp.DcpAttention``, the output gate projected while the query
        gather is in flight), then W_UV per head. The heads' outputs land in
        the accumulator with a unit denominator."""

        def output_gate():
            workspace.output_gate_values_vmem[...] = projection(
                "output_gate", hidden_ref[...]
            ).astype(jnp.bfloat16)

        if queries_sent:
            # The gather left during the indexer; the output gate fills the combine.
            merged = dcp_attention.attend(
                None,
                new_latent.astype(jnp.float32),
                dcp[0].layer % 2,
                queries_sent=True,
                queries_staged=queries_staged,
                while_combining=output_gate,
            )
        else:
            merged = dcp_attention.attend(
                absorbed_queries(),
                new_latent.astype(jnp.float32),
                dcp[0].layer % 2,
                between=output_gate,
            )
        up = weights.key_value_up_projection_vmem
        outputs = []
        for head in range(3):
            value_up = up[:, head * 256 + 128 : head * 256 + 256]
            latent = merged[:, head]
            high = latent.astype(jnp.bfloat16)
            low = (latent - high.astype(jnp.float32)).astype(jnp.bfloat16)
            outputs.append(
                sum(
                    jax.lax.dot_general(
                        part,
                        value_up,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    for part in (high, low)
                )
            )
        workspace.accumulator_vmem[...] = jnp.stack(outputs, axis=1)
        workspace.denominator_vmem[...] = jnp.ones((batch_size, 3, 1), jnp.float32)

    # sequence_rows > 1: DcpAttention folds each sequence's rows in causally.
    attend_dcp()

    attention = (
        workspace.accumulator_vmem[...] / workspace.denominator_vmem[...]
    ).reshape(batch_size, 384).astype(jnp.bfloat16) * jax.nn.sigmoid(
        workspace.output_gate_values_vmem[...].astype(jnp.float32)
    ).astype(jnp.bfloat16)
    weight_copies.output.wait()

    def project_output(reduction_vmem):
        _project_attention_2d(
            attention,
            weights.output_projection_vmem,
            output_ref,
            reduction_vmem,
            communication_workspace.shared_local_reduction_vmem,
            communication_workspace.shared_host_reduction_vmem,
            communication_workspace.attention_features_vmem,
            communication_workspace.attention_output_vmem,
            communication_workspace.send_semaphores,
            communication_workspace.receive_semaphores,
            communication_workspace.reduction_phase,
            _dot,
            token_scatter_output=token_scatter_output,
            rank_rows=rank_rows,
            staging=communication_workspace.projection_staging_vmem,
            gather_wire=communication_workspace.attention_gather_vmem,
            defer_host_round=defer_host_round,
        )

    pl.run_scoped(
        project_output,
        tpu.VMEM((batch_size, 3584 if batch_size > 32 else 8192), jnp.float32),
    )


# At B4, scatter the projection rows and gather the completed output once.
# Keep all 16 BF16 rank-pair partials until the final FP32 sum: intermediate
# host sums can change long-context logits. The final gather has private
# persistent storage so adjacent phases cannot overwrite unread packets.
B4_ATTENTION_GATHER = True
# Communication-workspace DMA semaphores of the rank-row layout, each signalled
# by one round only: the output projection's local round, the eight-rank MoE
# input gather and the prefix rows' copy to the pair peer (q9 to q0). The
# other rounds of these steps use 0..11 (12..15 serve only the unscattered
# paths).
RANK_ROWS_LOCAL_SEMAPHORE = 12
RANK_ROWS_GATHER_SEMAPHORE = 13
RANK_ROWS_PREFIX_SEMAPHORE = 14


def _attention_host_sum(host_receive):
    """The four hosts' sums of the token-scattered output projection, added
    in host order: ``[payload_rows, 128]`` BF16."""
    host_sums = host_receive[...]
    host_sums = tpu.bitcast(
        jax.lax.bitcast_convert_type(host_sums, jnp.uint32),
        jnp.bfloat16,
    ).astype(jnp.float32)
    return jnp.sum(host_sums, axis=0).astype(jnp.bfloat16)


def _store_rank_rows(owned_output, reduced_half):
    """This rank's rows from its reduced payload: column half 0, then half 1."""
    owned_rows, h = owned_output.shape
    half = h // 2
    lane_payload = reduced_half.shape[0] // 2
    owned_output[:, :half] = reduced_half[:lane_payload].reshape(owned_rows, half)
    owned_output[:, half:] = reduced_half[lane_payload:].reshape(owned_rows, half)


def finish_rank_rows_host_round(
    host_reduction,
    output_backing,
    sends,
    recvs,
    phase,
    *,
    batch_size,
    h=7168,
):
    """The end of a rank-row output projection started with
    ``_project_attention_2d(..., defer_host_round=True)``: wait for its
    cross-host round, add the four hosts' sums in host order, store this
    rank's rows at the start of ``output_backing`` and advance ``phase``,
    exactly as the projection does without deferral.

    The round uses only persistent storage (the host slots of
    ``host_reduction`` and semaphores 3-5), and the KDA and MLA projections
    start it into the same slots on the same semaphores, so the decoder
    calls this once after the layer's attention branches join. Nothing
    between the two may touch those slots, semaphores or rows."""
    rank = jax.lax.axis_index("tp")
    host = rank // 8
    half = h // 2
    tokens_per_pair = batch_size // 4
    payload_rows = tokens_per_pair * half // 128
    owned_rows = tokens_per_pair // 2
    host_receive = host_reduction.at[:, pl.ds(0, payload_rows // 2), :]
    host_view = host_receive.at[host]
    for offset in range(3, 0, -1):
        tpu.make_async_remote_copy(
            host_view,
            host_view,
            sends.at[3 + offset - 1],
            recvs.at[3 + offset - 1],
            device_id=(rank ^ (8 * offset),),
            device_id_type=pl.DeviceIdType.MESH,
        ).wait()
    _store_rank_rows(
        _bf16_rows_view(output_backing, owned_rows, h),
        _attention_host_sum(host_receive),
    )
    phase[0] += 1


def _project_attention_2d(
    attended,
    weight,
    out,
    comm,
    local,
    host_reduction,
    feature_backing,
    output_backing,
    sends,
    recvs,
    phase,
    dot,
    *,
    token_scatter_output=False,
    rank_rows=False,
    staging=None,
    gather_wire=None,
    defer_host_round=False,
):
    """``rank_rows`` (token scatter at 8 or 16 rows): rank ``2p + q`` of a host
    ends with rows ``q r .. q r + r - 1`` of pair ``p``'s ``2 r`` rows at full
    width in ``output_backing`` (``r`` = batch / 8) instead of all of the
    pair's rows. Its local round sends each local rank that rank's rows of
    this rank's column half (seven copies on one semaphore), so each rank adds
    both halves' four pair partials for its own rows; the host round is
    unchanged and the pair half-swap is dropped. Every element sums the same
    BF16 partials in the same pair and host order.

    ``defer_host_round`` (with ``rank_rows``): return once the cross-host
    round is started; the caller finishes it with
    ``finish_rank_rows_host_round`` (the rows land in ``output_backing`` and
    ``phase`` advances only then)."""
    rank = jax.lax.axis_index("tp")
    slot = phase[0] % 2
    batch_size = attended.shape[0]
    ordered_full_output = batch_size == 4 and not token_scatter_output
    width = attended.shape[-1]
    g = weight.shape[0] // width
    assert g == 2
    assert (
        1 <= batch_size <= MAX_BATCH
        and out.shape[0] == batch_size
        and comm.shape[0] == batch_size
    )
    h = out.shape[-1]
    half = h // g
    nr = 32 // g

    def compute(features, output):
        view = features.at[:, pl.ds((rank % g) * width, width)]
        view[...] = attended
        for offset in range(g - 1, 0, -1):
            tpu.make_async_remote_copy(
                view,
                view,
                sends.at[10 + slot],
                recvs.at[10 + slot],
                device_id=(rank ^ offset,),
                device_id_type=pl.DeviceIdType.MESH,
            ).start()
        comm[...] = jnp.zeros(comm.shape, jnp.float32)
        own_weight = weight[pl.ds((rank % 2) * width, width), :]
        comm[:, :half] = dot(attended, own_weight)
        count = features.at[:, : (g - 1) * width]
        tpu.make_async_copy(count, count, sends.at[10 + slot]).wait()
        tpu.make_async_copy(count, count, recvs.at[10 + slot]).wait()
        peer_lane = (rank % 2) ^ 1
        peer_weight = weight[pl.ds(peer_lane * width, width), :]
        comm[:, :half] += dot(features[:, pl.ds(peer_lane * width, width)], peer_weight)
        if token_scatter_output or ordered_full_output:
            assert batch_size in (4, *SCATTER_BATCHES)
            tokens_per_pair = batch_size // 4
            payload_rows = tokens_per_pair * half // 128
            host = rank // 8
            pair = (rank % 8) // 2
            parity = rank % 2

            # Reuse attention/MoE communication storage after the input gather.
            # Keep each asynchronous role in a distinct physical lane. This
            # prevents the compiler from reusing aliased transformed refs
            # before every remote send has retired.
            assert staging is not None or 2 * local.shape[1] >= 4 * payload_rows, (
                "wide reduction rows too small for the payloads"
            )
            local_send = (
                (
                    local.at[0].bitcast(jnp.bfloat16)
                    if staging is None
                    else staging.at[0]
                )
                .at[pl.ds(0, 4 * payload_rows), :]
                .reshape(4, payload_rows, 128)
            )
            local_receive = (
                (
                    local.at[1].bitcast(jnp.bfloat16)
                    if staging is None
                    else staging.at[1]
                )
                .at[pl.ds(0, 4 * payload_rows), :]
                .reshape(4, payload_rows, 128)
            )
            # ``output`` is backed by a native 16-row allocation; only the
            # rows owned by this local pair (or rank) are live during the
            # reduction.
            owned_rows = tokens_per_pair // 2 if rank_rows else tokens_per_pair
            owned_output = _bf16_rows_view(output_backing, owned_rows, h)
            for target_pair in range(4):
                if tokens_per_pair == 1:
                    partial = comm[target_pair, :half][None, :]
                else:
                    partial = comm[
                        pl.ds(target_pair * tokens_per_pair, tokens_per_pair),
                        :half,
                    ]
                local_send[target_pair] = partial.astype(jnp.bfloat16).reshape(
                    payload_rows, 128
                )
            if rank_rows:
                # Target pair p's slot holds its rows in order; rank 2p + q
                # owns the q-th half of them. Each rank receives, from every
                # local rank, its own rows of the sender's column half: source
                # pair, then the sender's half (lane_payload rows each), so
                # the four-pair sum gives the rows' halves in column order.
                lane_payload = payload_rows // 2
                for lane in range(2):

                    @pl.when(parity == lane)
                    def send_rank_rows(lane=lane):
                        own = pl.ds(lane * lane_payload, lane_payload)
                        local_receive[pair, own, :] = local_send[pair, own, :]
                        copies = []
                        for offset in range(7, 0, -1):
                            target_half = pl.ds(
                                (lane ^ (offset & 1)) * lane_payload, lane_payload
                            )
                            copy = tpu.make_async_remote_copy(
                                local_send.at[pair ^ (offset >> 1), target_half],
                                local_receive.at[pair, own],
                                sends.at[RANK_ROWS_LOCAL_SEMAPHORE],
                                recvs.at[RANK_ROWS_LOCAL_SEMAPHORE],
                                device_id=(rank ^ offset,),
                                device_id_type=pl.DeviceIdType.MESH,
                            )
                            copy.start()
                            copies.append(copy)
                        for copy in copies:
                            copy.wait()

            else:
                local_receive[pair] = local_send[pair]
                local_copies = []
                for offset in range(3, 0, -1):
                    target_pair = pair ^ offset
                    copy = tpu.make_async_remote_copy(
                        local_send.at[target_pair],
                        local_receive.at[pair],
                        sends.at[offset - 1],
                        recvs.at[offset - 1],
                        device_id=(rank ^ (2 * offset),),
                        device_id_type=pl.DeviceIdType.MESH,
                    )
                    copy.start()
                    local_copies.append(copy)
                for copy in local_copies:
                    copy.wait()

            if ordered_full_output:
                # Host h owns rank-pair lanes 4*h .. 4*h+3. Transport those
                # unreduced partials without changing their reduction order.
                host_wire_rows = 4 * payload_rows
                assert host_wire_rows <= 2 * host_reduction.shape[1]
                host_receive = host_reduction.bitcast(jnp.bfloat16).at[
                    :, pl.ds(0, host_wire_rows), :
                ]
                host_receive[host] = local_receive[...].reshape(host_wire_rows, 128)
            else:
                local_sum = jnp.sum(local_receive[...].astype(jnp.float32), axis=0)
                # The caller supplies the four-lane FP32 host workspace
                # used by MoE after attention. BF16 host sums travel two rows
                # to an FP32 row (value bitcasts load whole tiles; the BF16
                # view of the workspace loads one sublane at a time).
                host_receive = host_reduction.at[:, pl.ds(0, payload_rows // 2), :]
                host_receive[host] = jax.lax.bitcast_convert_type(
                    tpu.bitcast(local_sum.astype(jnp.bfloat16), jnp.uint32),
                    jnp.float32,
                )
            host_copies = []
            host_view = host_receive.at[host]
            for offset in range(3, 0, -1):
                copy = tpu.make_async_remote_copy(
                    host_view,
                    host_view,
                    sends.at[3 + offset - 1],
                    recvs.at[3 + offset - 1],
                    device_id=(rank ^ (8 * offset),),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                copy.start()
                host_copies.append(copy)
            if defer_host_round:
                # finish_rank_rows_host_round waits for these copies.
                return
            for copy in host_copies:
                copy.wait()

            rank_partials = (
                host_receive[...].reshape(16, payload_rows, 128).astype(jnp.float32)
            )
            reduced_half = jnp.sum(rank_partials, axis=0).astype(jnp.bfloat16)
            pair_send = local.at[2].bitcast(jnp.bfloat16).at[pl.ds(0, payload_rows), :]
            pair_receive = (
                local.at[3].bitcast(jnp.bfloat16).at[pl.ds(0, payload_rows), :]
            )
            pair_send[...] = reduced_half
            pair_copy = tpu.make_async_remote_copy(
                pair_send,
                pair_receive,
                sends.at[6],
                recvs.at[6],
                device_id=(rank ^ 1,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            pair_copy.start()
            pair_copy.wait()
            sent_half = pair_send[...].reshape(tokens_per_pair, half)
            received_half = pair_receive[...].reshape(tokens_per_pair, half)
            owned_output[:, :half] = jnp.where(parity == 0, sent_half, received_half)
            owned_output[:, half:] = jnp.where(parity == 0, received_half, sent_half)
            if ordered_full_output:
                # Full-batch rows for residual mixing and MoE; the packets are
                # private since peers may be a phase apart.
                assert gather_wire is not None
                _gather_local_pair_rows(
                    owned_output, out, sends, recvs, gather_wire, owners=4
                )
        else:
            rows = ((half + 255) // 256) * 2
            payload = rows // 2
            batched_payload = batch_size * payload
            receive = local.reshape(nr, local.shape[1] * 8 // nr, 128)
            assert batched_payload <= receive.shape[1]
            bits = tpu.bitcast(
                comm[:, : rows * 128]
                .reshape(batch_size * rows, 128)
                .astype(jnp.bfloat16),
                jnp.uint32,
            )
            receive[rank // g, :batched_payload, :] = jax.lax.bitcast_convert_type(
                bits, jnp.float32
            )
            view = receive.at[rank // g, :batched_payload, :]
            for offset in range(nr - 1, 0, -1):
                tpu.make_async_remote_copy(
                    view,
                    view,
                    sends.at[14 + slot],
                    recvs.at[14 + slot],
                    device_id=(rank ^ (g * offset),),
                    device_id_type=pl.DeviceIdType.MESH,
                ).start()
            count = receive.at[: nr - 1, :batched_payload, :]
            tpu.make_async_copy(count, count, sends.at[14 + slot]).wait()
            tpu.make_async_copy(count, count, recvs.at[14 + slot]).wait()
            values = tpu.bitcast(
                jax.lax.bitcast_convert_type(
                    receive[:, :batched_payload, :], jnp.uint32
                ),
                jnp.bfloat16,
            ).astype(jnp.float32)
            comm[:, : rows * 128] = jnp.sum(values, axis=0).reshape(
                batch_size, rows * 128
            )
            view = output.at[:, pl.ds((rank % g) * half, half)]
            view[...] = comm[:, :half].astype(jnp.bfloat16)
            for offset in range(g - 1, 0, -1):
                tpu.make_async_remote_copy(
                    view,
                    view,
                    sends.at[12 + slot],
                    recvs.at[12 + slot],
                    device_id=(rank ^ offset,),
                    device_id_type=pl.DeviceIdType.MESH,
                ).start()
            count = output.at[:, : (g - 1) * half]
            tpu.make_async_copy(count, count, sends.at[12 + slot]).wait()
            tpu.make_async_copy(count, count, recvs.at[12 + slot]).wait()
            out[...] = output[...]
        phase[0] += 1

    # Persistent addresses cannot alias preceding MoE temporaries on a slow peer.
    # Reserve 16x1024 BF16 for features and 16x7168 for outputs, including
    # native row padding. Total physical storage is exactly 256 KiB.
    assert g * width <= 1024 and h == 7168
    feature_store = _bf16_rows_view(feature_backing, batch_size, 1024)
    output_store = _bf16_rows_view(output_backing, batch_size, 7168)
    compute(feature_store.at[:, : g * width], output_store)


def _router_half_copy(weight, buffer, sems, slot, lane, wait):
    """Start (or wait for) the copy of pair lane ``lane``'s router half into
    ``buffer[slot]`` on ``sems[slot]``: lane 0's 512 columns, or lane 1's 384
    (the slot's last 128 columns keep stale bytes)."""

    @pl.when(lane == 0)
    def full():
        copy = tpu.make_async_copy(
            weight.at[:, pl.ds(0, 512)], buffer.at[slot], sems.at[slot]
        )
        copy.wait() if wait else copy.start()

    @pl.when(lane == 1)
    def tail():
        copy = tpu.make_async_copy(
            weight.at[:, pl.ds(512, 384)], buffer.at[slot, :, :384], sems.at[slot]
        )
        copy.wait() if wait else copy.start()


def _router_copy(
    weight,
    buffer,
    sems,
    wait,
):
    lane = jax.lax.axis_index("tp") % 2
    if buffer.shape[0] == 2:
        # Both halves, this rank's first (decode_router_both_halves); the
        # projection masks the padding columns.
        _router_half_copy(weight, buffer, sems, 0, lane, wait)
        _router_half_copy(weight, buffer, sems, 1, 1 - lane, wait)
        return


def _all_reduce_rows(partial, local, hosts, sends, recvs):
    """TP32 sum of an FP32 ``[batch, hidden]`` partial on every rank.

    The shared-expert transport of the mixture-of-experts operation: the
    partial is rounded to BF16 and packed in pairs into 32-bit words, each
    lane sends its packet to the seven other local lanes, the local sum is
    packed again and exchanged among the four hosts. ``local`` and ``hosts``
    are the wide reduction buffers of the communication workspace
    (``[8, rows, 128]`` and ``[4, rows, 128]`` FP32); semaphores 0..6 and
    7..9 are used and left idle.
    """
    rank = jax.lax.axis_index("tp")
    lane, host = rank % 8, rank // 8
    batch_size, hidden = partial.shape
    rows = batch_size * hidden // 128
    payload = rows // 2
    assert rows % 2 == 0 and payload <= local.shape[1] and payload <= hosts.shape[1]

    def encode(value, destination):
        packed = tpu.bitcast(value.reshape(rows, 128).astype(jnp.bfloat16), jnp.uint32)
        destination[:payload, :] = jax.lax.bitcast_convert_type(packed, jnp.float32)

    def decode(buffer):
        decoded = tpu.bitcast(
            jax.lax.bitcast_convert_type(buffer, jnp.uint32), jnp.bfloat16
        ).astype(jnp.float32)
        return jnp.sum(decoded, axis=0).reshape(batch_size, hidden)

    def exchange(buffer, index, offsets, stride, semaphore_base):
        view = buffer.at[index, :payload, :]
        copies = []
        for offset in offsets:
            copy = tpu.make_async_remote_copy(
                view,
                view,
                sends.at[semaphore_base + offset],
                recvs.at[semaphore_base + offset],
                device_id=(rank ^ (stride * offset),),
                device_id_type=pl.DeviceIdType.MESH,
            )
            copy.start()
            copies.append(copy)
        for copy in copies:
            copy.wait()

    encode(partial, local.at[lane])
    exchange(local, lane, range(7, 0, -1), 1, -1)
    encode(decode(local[:, :payload, :]), hosts.at[host])
    exchange(hosts, host, range(3, 0, -1), 8, 6)
    return decode(hosts[:, :payload, :])


def _pair_reduce_rows(partial, local, hosts, sends, recvs):
    """_all_reduce_rows with only this rank pair's two rows delivered (8 rows,
    four rank-pair owners):
    the same encodes, decodes and leading-axis sums on the same buffers, but
    each lane sends a local peer only the peer's pair's quarter of its
    packed partial (and each host only the pair's quarter of its sum), a
    quarter of the bytes. The pair's elements are the same sums of the same
    BF16 terms in the same order (bit-identical); the other rows' sums are
    of stale bytes and unused. Returns the pair's two rows, FP32 [2,
    hidden]. Semaphores 0..6 and 7..9 as _all_reduce_rows (left idle)."""
    rank = jax.lax.axis_index("tp")
    lane, host = rank % 8, rank // 8
    batch_size, hidden = partial.shape
    rows = batch_size * hidden // 128
    payload = rows // 2
    quarter = payload // 4  # one pair's two rows, in packed words
    assert payload <= local.shape[1] and payload <= hosts.shape[1]

    def encode(value, destination):
        packed = tpu.bitcast(value.reshape(rows, 128).astype(jnp.bfloat16), jnp.uint32)
        destination[:payload, :] = jax.lax.bitcast_convert_type(packed, jnp.float32)

    def decode(buffer):
        decoded = tpu.bitcast(
            jax.lax.bitcast_convert_type(buffer, jnp.uint32), jnp.bfloat16
        ).astype(jnp.float32)
        return jnp.sum(decoded, axis=0).reshape(batch_size, hidden)

    def pair_view(ref, pair):
        return ref.at[pl.ds(pl.multiple_of(pair * quarter, 8), quarter)]

    def exchange(buffer, index, offsets, stride, semaphore_base, pair_of):
        copies = []
        for offset in offsets:
            view = pair_view(buffer.at[index], pair_of(offset))
            copy = tpu.make_async_remote_copy(
                view,
                view,
                sends.at[semaphore_base + offset],
                recvs.at[semaphore_base + offset],
                device_id=(rank ^ (stride * offset),),
                device_id_type=pl.DeviceIdType.MESH,
            )
            copy.start()
            copies.append(copy)
        for copy in copies:
            copy.wait()

    pair = lane // 2
    encode(partial, local.at[lane])
    # Each peer its own pair's quarter (rows 2q, 2q + 1 of the packed partial).
    exchange(local, lane, range(7, 0, -1), 1, -1, lambda offset: (lane ^ offset) // 2)
    encode(decode(local[:, :payload, :]), hosts.at[host])
    # The other hosts' lane is this pair's too: the pair's quarter of the sum.
    exchange(hosts, host, range(3, 0, -1), 8, 6, lambda offset: pair)
    reduced = decode(hosts[:, :payload, :])
    return jnp.where(
        jax.lax.broadcasted_iota(jnp.int32, (2, 1), 0) == 0,
        _pair_rows(reduced, pair, 0),
        _pair_rows(reduced, pair, 1),
    )


def _pair_rows(reduced, pair, row):
    """Row ``2 pair + row`` of ``reduced`` [8, hidden] at a traced pair, [1,
    hidden] (a select over the four pairs: no dynamic sublane slice)."""
    value = reduced[row : row + 1]
    for candidate in range(1, 4):
        value = jnp.where(
            pair == candidate,
            reduced[2 * candidate + row : 2 * candidate + row + 1],
            value,
        )
    return value


def _gather_local_pair_rows(
    source,
    destination,
    sends,
    recvs,
    scratch=None,
    owners=4,
    *,
    semaphore=None,
    transpose_wires=False,
    cross_cores=False,
):
    """All-gather the token shards of the ``owners`` local row owners.

    Owner o (4: the local rank pairs; 8: the local ranks) holds rows
    o * r .. o * r + r - 1 in ``source`` [r, hidden]; every rank ends with all
    of them in ``destination``. Each rank sends to its counterpart in every
    other owner (rank ^ k * 8 / owners) on semaphore k - 1, or on the one
    ``semaphore`` given. ``transpose_wires`` assembles
    one-row wires through FP32 (one owner's 128 columns a vreg row, then an
    owner/column swap) instead of BF16 reshapes: fewer sublane permutes, the
    same bits. ``cross_cores`` (four owners, rank pairs whose two ranks hold
    the same rows): each rank sends to the other core of its counterpart's
    chip (rank ^ 2k ^ 1), so every rank receives each other pair's rows from
    the core of the other parity; slots and semaphores are unchanged.
    """
    rank = jax.lax.axis_index("tp")
    stride = 8 // owners
    owner = (rank % 8) // stride
    rows_per_owner = source.shape[0]
    assert owners == 4 or not cross_cores, "cross_cores needs rank-pair owners"

    def peer(offset):
        # Owner ``owner ^ offset``'s rank on this core, or with ``cross_cores``
        # on the other core of that chip (the pair's ranks are 2p and 2p + 1).
        return rank ^ ((stride * offset) ^ int(cross_cores))

    def semaphore_index(offset):
        return offset - 1 if semaphore is None else semaphore

    # One row, or a row count whose slice is not tile-aligned for a DMA
    # (3, 5, 6, 7 rows at B12..B28): send a flattened wire through the
    # transport scratch and assemble the destination from values.
    if rows_per_owner == 1 or rows_per_owner & (rows_per_owner - 1):
        assert scratch is not None
        payload_rows = rows_per_owner * source.shape[1] // 128
        source_wire = (
            scratch.at[owner].bitcast(jnp.bfloat16).at[pl.ds(0, payload_rows), :]
        )
        source_wire[...] = source[...].reshape(payload_rows, 128)
        copies = []
        for offset in range(owners - 1, 0, -1):
            copy = tpu.make_async_remote_copy(
                source_wire,
                source_wire,
                sends.at[semaphore_index(offset)],
                recvs.at[semaphore_index(offset)],
                device_id=(peer(offset),),
                device_id_type=pl.DeviceIdType.MESH,
            )
            copy.start()
            copies.append(copy)
        for copy in copies:
            copy.wait()
        wires = tuple(
            scratch.at[source_owner].bitcast(jnp.bfloat16)[:payload_rows]
            for source_owner in range(owners)
        )
        if rows_per_owner == 1 and transpose_wires:
            # [owners, payload_rows, 128] -> [payload_rows, owners, 128]: each
            # 128-column block of the destination is one vreg of every row.
            columns = jnp.swapaxes(
                jnp.stack(tuple(wire.astype(jnp.float32) for wire in wires)), 0, 1
            )
            destination[...] = jnp.concatenate(
                tuple(columns[block] for block in range(payload_rows)), axis=1
            ).astype(destination.dtype)
        else:
            destination[...] = jnp.stack(
                tuple(wire.reshape(source.shape[1]) for wire in wires)
            )
        return

    def owner_copy(offset, row_slice):
        # This rank's rows to owner ``owner ^ offset``'s rank, landing in the
        # slot ``row_slice`` of this rank's owner.
        return tpu.make_async_remote_copy(
            source,
            destination.at[row_slice],
            sends.at[semaphore_index(offset)],
            recvs.at[semaphore_index(offset)],
            device_id=(peer(offset),),
            device_id_type=pl.DeviceIdType.MESH,
        )

    for owner_index in range(owners):

        @pl.when(owner == owner_index)
        def gather_owner(owner_index=owner_index):
            row_slice = pl.ds(owner_index * rows_per_owner, rows_per_owner)
            destination[row_slice] = source[...]
            copies = []
            for offset in range(owners - 1, 0, -1):
                copy = owner_copy(offset, row_slice)
                copy.start()
                copies.append(copy)
            for copy in copies:
                copy.wait()


# Repeating-stack composition.

MOE = (
    "router",
    "router_bias",
    "latent_down",
    "latent_up",
    "latent_norm",
    "shared_gu",
    "shared_down",
    "expert_gu",
    "expert_gus",
    "expert_down",
    "expert_ds",
)
KDA = (
    "k_gate",
    "k_projection",
    "k_fb",
    "k_o",
    "k_conv",
    "k_a_log",
    "k_dt",
    "k_norm",
)
MLA = ("m_qa", "m_ka", "m_qb", "m_kb", "m_gate", "m_o", "m_qnorm", "m_knorm")
NORMS = ("attn_res", "mlp_res", "attn_norm", "ffn_norm")
EPILOGUE = ("output_res", "final_norm")
DENSE = (
    "dense_gu",
    "dense_down",
)  # layer 0's MLP, used when the stack includes layer 0
NAMES = MOE + KDA + MLA + NORMS


def _residual_mixture_row(
    block_values,
    prefix_value,
    folded,
    active_block_count,
    *,
    epsilon,
    relaxed_reduction_order=False,
):
    """Compute one row of the learned residual mixture."""

    def normalized_scores(values):
        scores = jnp.sum(values * folded[...], axis=1, keepdims=True)
        return scores * jax.lax.rsqrt(
            jnp.mean(values * values, axis=1, keepdims=True) + epsilon
        )

    block_values = block_values.astype(jnp.float32)
    prefix_value = prefix_value.astype(jnp.float32)

    # Keeping the hidden-sized prefix separate avoids materializing and
    # reducing a nine-row tensor. This changes FP32 association and is
    # therefore intentionally restricted to the relaxed mode.
    scores = jnp.concatenate(
        (
            normalized_scores(block_values),
            normalized_scores(prefix_value),
        ),
        axis=0,
    )

    residual_indices = jax.lax.broadcasted_iota(jnp.int32, (9, 1), 0)
    active = (residual_indices < active_block_count) | (residual_indices == 8)
    probabilities = jax.nn.softmax(jnp.where(active, scores, -jnp.inf), axis=0)
    mixed = (
        jnp.sum(block_values * probabilities[:8], axis=0, keepdims=True)
        + prefix_value * probabilities[8:9]
    )
    return mixed.astype(jnp.bfloat16)


def _residual_mixture_by_row(
    blocks,
    prefix,
    destination,
    folded,
    active_block_count,
    *,
    batch_size,
    epsilon,
    relaxed_reduction_order=False,
):
    """Compute a residual mixture for a batch-leading input."""
    for batch_index in range(batch_size):
        destination[batch_index : batch_index + 1] = _residual_mixture_row(
            blocks[batch_index],
            prefix[batch_index : batch_index + 1],
            folded,
            active_block_count,
            epsilon=epsilon,
            relaxed_reduction_order=relaxed_reduction_order,
        )


# From B32 a routed expert used by 2..COMPACT_ROWS rows runs gate/up and down on
# a compact tile of those rows, not the whole batch (the FP8 path's
# per-scale-block accumulation scales with it). C=4 does not compile.
COMPACT_ROWS = 8
MXFP4_BLOCK = 2048
MXFP4_PAIR_TILE = 512
B8_COMPACT_ROWS = 4


def _compact_rows(batch_size, *, group_pending_routes=True):
    if batch_size == 16:
        return 8
    if batch_size == 8 and group_pending_routes:
        return 8
    return COMPACT_ROWS if batch_size >= 32 else 0


# Diagnostic: skip named parts of each layer; results are invalid (timing/hang
# bisection only). Every rank skips the same parts, so collectives stay paired.
DEBUG_SKIP = set(())


def _shared_shards(batch_size):
    # B128 keeps only each lane's shared-expert output shard (VMEM).
    return batch_size == 128


def _use_compact_overflow(batch_size, gate_up_dtype, *, group_pending_routes):
    return (
        (batch_size in (32, 48, 64, 80, 96, 128) or (batch_size == 16))
        and COMPACT_ROWS == 8
        and gate_up_dtype == jnp.uint32
        and group_pending_routes
    )


def _use_expert_schedule(batch_size, *, group_pending_routes):
    return group_pending_routes and batch_size in (8, 16)


def _expert_accumulator_rows(
    batch_size, gate_up_dtype=None, *, group_pending_routes=False
):
    """(gate/up, down) accumulator rows: the batch, or only the compact tiles."""
    capacity = _compact_rows(batch_size, group_pending_routes=group_pending_routes)
    if batch_size == 8 and capacity:
        # B8 compact pairs: two 8-row gate/up tiles; full pairs use rows 0..7.
        return 2 * capacity, batch_size
    if capacity and (
        _use_compact_overflow(
            batch_size, gate_up_dtype, group_pending_routes=group_pending_routes
        )
    ):
        return 2 * capacity, capacity
    return batch_size, batch_size


MOE_PREPARE_WEIGHTS = ("latent_down", "shared_gu", "shared_down")
MLA_EXTRA_WEIGHTS = ("m_qb", "m_kb", "m_gate")


def _pool_layout(
    local_weights,
    *,
    alias_expert_scales: bool,
    pooled: bool,
    dense_bytes: int = 0,
):
    """Byte offsets of every view in the projection/expert pool.

    Region A (from 0) holds, one phase at a time: the next layer's attention
    projections (KDA k_gate..k_o, or MLA q/kv-down), prefetched after the
    experts finish; the MLA output projection over the consumed q-down
    projection; the four routed-expert slots during the MoE. Region B (after
    A) holds the MLA q/kv-up and gate projections during attention, the
    latent-down and shared-expert weights during routing, and latent-up in the
    MoE tail (which overlaps the next layer's attention prefetch into A).
    """

    def storage(name, experts=False):
        value = local_weights[name]
        shape = (4, *value.shape[1:]) if experts else value.shape
        return pool_alias.storage_size(shape, value.dtype)

    expert_names = (
        ("expert_gu", "expert_gus", "expert_down", "expert_ds")
        if alias_expert_scales
        else ("expert_gu", "expert_down")
    )
    expert_bytes = sum(storage(name, experts=True) for name in expert_names)
    attention_bytes = max(
        sum(
            math.prod(local_weights[name].shape) * local_weights[name].dtype.itemsize
            for name in names
        )
        for names in (KDA[:4], MLA[:2])
    )
    layout = {"pool_bytes": max(expert_bytes, attention_bytes)}
    region_b = -(-layout["pool_bytes"] // 4096) * 4096
    # One layer's attention input projections, as laid out by pool_views.
    layout["attention_bytes"] = max(
        sum(storage(name) for name in names) for names in (KDA[:4], MLA[:2])
    )
    # Region A is the arena the manager places the router, attention
    # projections, expert slots and dense slabs in.
    region_b = (
        -(-max(expert_bytes, layout["attention_bytes"], dense_bytes) // 4096) * 4096
    )
    layout["arena_bytes"] = region_b
    end = region_b
    # Three disjoint lifetimes share region B: MLA attention, MoE routing and
    # shared expert, MoE tail.
    for names in (MLA_EXTRA_WEIGHTS, MOE_PREPARE_WEIGHTS, ("latent_up",)):
        offset = region_b
        for name in names:
            layout[name] = offset
            offset += storage(name)
        end = max(end, offset)
    layout["m_o"] = 0
    layout["pool_bytes"] = end
    return layout


def _vmem_bytes(spec) -> int:
    """Tiled VMEM bytes of a scratch spec (0 for semaphores and SMEM)."""
    if str(getattr(spec, "memory_space", "")) != "vmem":
        return 0
    shape, itemsize = tuple(spec.shape), jnp.dtype(spec.dtype).itemsize
    if len(shape) < 2:
        return -(-math.prod(shape) * itemsize // 512) * 512
    packing = max(1, 4 // itemsize)
    rows, tile_rows = shape[-2], 8 * packing
    if rows < tile_rows:
        # Short second-minor dimensions use smaller native tiles (1 row for
        # 32-bit types, 2 or 4 for BF16), as in the compiler's reports.
        padded = max(packing, 1 << (rows - 1).bit_length())
    else:
        padded = -(-rows // tile_rows) * tile_rows
    return math.prod(shape[:-2]) * padded * (-(-shape[-1] // 128) * 128) * itemsize


VMEM_LIMIT_BYTES = 64 * 1024**2
# Register-allocator spill slots are one program-wide VMEM area the compiler
# sizes; the budget only warns against this reserve.
VMEM_SPILL_RESERVE_BYTES = int(5.0 * 1024**2)


def _vmem_budget(persistent, regions):
    """Check a static VMEM plan and render it as a table.

    ``persistent`` is [(name, spec)], live for the whole kernel. ``regions`` is
    {region: ([(name, spec)] held for the region, [[(name, spec)], ...] nested
    alternatives)}; regions never overlap each other, and a region's nested
    alternatives never overlap each other. Returns (report, peak bytes).
    """
    limit, spill_reserve = VMEM_LIMIT_BYTES, VMEM_SPILL_RESERVE_BYTES
    mib = lambda value: f"{value / 2**20:8.2f}"  # noqa: E731
    lines = ["persistent VMEM (MiB):"]
    persistent_bytes = 0
    for name, spec in persistent:
        size = _vmem_bytes(spec)
        persistent_bytes += size
        if size >= 64 * 1024:
            lines.append(
                f"  {mib(size)}  {name} {tuple(spec.shape)} {jnp.dtype(spec.dtype).name}"
            )
    lines.append(f"  {mib(persistent_bytes)}  total (entries under 64 KiB included)")
    peaks = {}
    for region, (held, nested) in regions.items():
        held_bytes = sum(_vmem_bytes(spec) for _, spec in held)
        nested_bytes = [
            sum(_vmem_bytes(spec) for _, spec in alternative) for alternative in nested
        ]
        peaks[region] = held_bytes + max(nested_bytes, default=0)
        lines.append(f"scoped region {region}: peak {mib(peaks[region]).strip()} MiB")
        for name, spec in held:
            if _vmem_bytes(spec) >= 64 * 1024:
                lines.append(f"  {mib(_vmem_bytes(spec))}  {name}")
        for alternative, size in zip(nested, nested_bytes):
            if size:
                lines.append(
                    f"  {mib(size)}  nested: {', '.join(name for name, _ in alternative)}"
                )
    worst = max(peaks, key=peaks.get) if peaks else None
    peak = persistent_bytes + (peaks[worst] if worst else 0)
    lines.append(
        f"peak {mib(peak).strip()} MiB (persistent + {worst}) + spill reserve "
        f"{mib(spill_reserve).strip()} of {mib(limit).strip()} MiB"
    )
    return "\n".join(lines), peak


def _mla_scoped_scratch(
    local_weights,
    *,
    batch_size: int,
    sequence_rows: int,
    dcp_dtype=jnp.bfloat16,
    dcp_page_tokens=256,
    dsa=False,
):
    """Transient MLA resources allocated once around each layer invocation
    (placeholders for the workspace's cache fields, ``mla_dcp.scoped_scratch``
    last; ``dcp_heads`` per rank)."""
    cache = (
        tpu.VMEM((8, 128), jnp.bfloat16),
        tpu.VMEM((8, 128), jnp.bfloat16),
        tpu.SemaphoreType.DMA((1,)),
    )
    return (
        *cache,
        tpu.VMEM((batch_size, 3, 256), jnp.bfloat16),
        tpu.VMEM((batch_size, 384), jnp.bfloat16),
        tpu.VMEM((batch_size, 3, 256), jnp.bfloat16),
        tpu.VMEM((batch_size, 3, 128), jnp.bfloat16),
        tpu.VMEM((batch_size, 3, 1), jnp.float32),
        tpu.VMEM((batch_size, 3, 1), jnp.float32),
        tpu.VMEM((batch_size, 3, 128), jnp.float32),
        # The DCP page buffers by batch (mla_dcp.page_plan; DcpAttention
        # reads the span, the buffers and the native layout from the shape).
        *mla_dcp.scoped_scratch(
            batch_size,
            cache_dtype=dcp_dtype,
            page_tokens=dcp_page_tokens,
            sequence_rows=sequence_rows,
            native=mla_dcp.native_pages(batch_size, sequence_rows, dcp_dtype, dsa=dsa),
            **mla_dcp.page_plan(batch_size, sequence_rows, dcp_dtype, dsa=dsa),
        ),
    )


def _moe_scoped_scratch(
    local_weights,
    *,
    batch_size: int,
    alias_expert_scales: bool,
    token_scatter_output: bool,
    group_pending_routes: bool = False,
    steal_slots: int = 0,
):
    """Transient MoE resources not held in the shared projection/expert pool.

    ``steal_slots`` (the expert steal): the routed outputs gain the stolen
    experts' accumulators ([1 + slots, batch, latent]) and the steal's return
    scratch (expert_steal.return_scratch_shapes) follows the rest."""
    gate_up = local_weights["expert_gu"]
    down = local_weights["expert_down"]
    latent_size = local_weights["latent_norm"].shape[-1]
    expert_input_size = (
        gate_up.shape[1] * 8 if gate_up.dtype == jnp.uint32 else gate_up.shape[1]
    )
    expert_width = down.shape[1] * 8 if down.dtype == jnp.uint32 else down.shape[1]
    expert_output_size = down.shape[-1]
    accumulator_rows = _expert_accumulator_rows(
        batch_size, gate_up.dtype, group_pending_routes=group_pending_routes
    )
    compact_rows = _compact_rows(batch_size, group_pending_routes=group_pending_routes)
    scale_scratch = (
        ()
        if alias_expert_scales
        else (
            tpu.VMEM(
                (4, *local_weights["expert_gus"].shape[1:]),
                local_weights["expert_gus"].dtype,
            ),
            tpu.VMEM(
                (4, *local_weights["expert_ds"].shape[1:]),
                local_weights["expert_ds"].dtype,
            ),
        )
    )
    owners = 4
    output_shape = (
        (owners + 8, batch_size // owners * 1024 // 128, 128)
        if token_scatter_output
        else (batch_size, 8192)
    )
    return (
        tpu.SemaphoreType.DMA,
        tpu.SemaphoreType.DMA((4, 4)),
        *scale_scratch,
        tpu.VMEM((batch_size, 128), jnp.int32),
        tpu.VMEM((batch_size, 128), jnp.float32),
        tpu.VMEM((batch_size, 128), jnp.int32),
        tpu.VMEM((batch_size, 128), jnp.float32),
        tpu.VMEM((batch_size, 1024), jnp.float32),
        tpu.VMEM(
            (batch_size, 1024 if _shared_shards(batch_size) else 7168), jnp.float32
        ),
        tpu.VMEM(
            (1 + steal_slots, batch_size, latent_size)
            if steal_slots
            else (batch_size, latent_size),
            jnp.float32,
        ),
        tpu.VMEM((accumulator_rows[0], 4 * expert_width), jnp.float32),
        tpu.VMEM((accumulator_rows[1], expert_output_size), jnp.float32),
        tpu.VMEM((batch_size, 128), jnp.int32),
        *(
            (tpu.VMEM((compact_rows, expert_input_size), jnp.float32),) * 2
            if compact_rows
            else (tpu.VMEM((1, expert_input_size), jnp.bfloat16),) * 2
        ),
        tpu.SemaphoreType.DMA((10,)),
        tpu.SemaphoreType.DMA((10,)),
        tpu.VMEM(output_shape, jnp.bfloat16),
        tpu.SemaphoreType.DMA((7,) if token_scatter_output else (2,)),
        tpu.SemaphoreType.DMA((7,) if token_scatter_output else (2,)),
        tpu.SemaphoreType.DMA((2,)),
        tpu.SemaphoreType.DMA((2,)),
        *(
            (tpu.SMEM((8, 128), jnp.int32), tpu.SemaphoreType.DMA)
            if _use_expert_schedule(
                batch_size, group_pending_routes=group_pending_routes
            )
            else ()
        ),
        *(
            expert_steal.return_scratch_shapes(steal_slots, batch_size, latent_size)
            if steal_slots
            else ()
        ),
    )


def stack(
    prefix,
    embedding,
    weights,
    states,
    positions,
    *,
    batch_size,
    layers=93,
    eps=1e-5,
    residual_reduction_order: Literal["reference", "row", "relaxed"] = "reference",
    mla_cache_batch_tile_size: int | None = None,
    alias_expert_scales: bool = False,
    attention_token_scatter: bool = False,
    moe_token_scatter_output: bool = False,
    moe_routed_reduce_scatter: bool = False,
    sequence_parallel_pre_attention: bool = False,
    gate_first_kda_projection: bool = True,
    sequence_rows: int = 1,
    aux_hidden_layers: tuple[int, ...] = (),
    state_row=None,
    block_tables=None,
    dcp_pool_map: tuple[int, ...] | None = None,
    dcp_owner_table: tuple[int, ...] | None = None,
    state_slots=None,
    live_rows=None,
    index_pools=None,
    dsa_topk: int = 2048,
    dsa_centres=None,
):
    """Fuse the decoder layers while keeping a native batch tile in VMEM.

    The MLA cache is vLLM's unified pools, read in place with decode context
    parallelism (``mla_dcp``): ``states`` is ``(conv, recurrent, *pools)``,
    MLA layer ``m`` in ``pools[dcp_pool_map[m]]``, ``block_tables`` (int32
    ``[batch_size, pages]``) the rows' tables. The pools stay read-only: in
    place of an updated cache the kernel returns each row's new latent for
    every MLA layer, ``[batch, 24, H, 256]`` / ``[batch, 24, H, 128]`` (``H >=
    3`` padded heads; ``paged.commit_latent_rows`` commits them). Nothing is
    aliased: XLA copies every operand a communicating kernel updates in
    place, so the KDA states come back as fresh outputs too.

    With the token-scatter / sequence-parallel layout, ``sequence_parallel_size``
    local row owners (4: rank pairs; 8: single ranks), replicated across the
    hosts, each own batch_size / size rows for the per-token work.

    Layers 1..L-1 by default; with ``include_layer_zero`` the loop starts at
    layer 0 (``prefix`` is then the embedding; its KDA runs on the common
    attention path and a dense MLP streamed through the weight pool replaces
    the mixture of experts), which needs ``weights["dense_gu"]`` and
    ``weights["dense_down"]``. ``state_row`` (a traced int32 scalar, one
    sequence per tile only) selects the row of the KDA input states to read
    for the sequence's first row instead of a pre-selected state copy.

    ``state_slots`` (int32 ``[batch_size]``): ``states[:2]`` are the
    whole KDA slot arrays ``[slots, 69, ...]`` and row ``b`` reads its input
    state from slot ``state_slots[b]`` (with ``state_row``, slot
    ``state_slots[state_row]``), instead of the caller gathering the rows
    first. The updated states are still returned per row. Needs
    ``state_row`` or ``batch_size`` > 4.

    ``dsa_centres`` (Kimi-K3.1, the seeded selection window): int32
    ``[24 * batch_size]``, MLA layer ``m``'s row ``b`` window centre at ``m *
    batch_size + b``; the rows' next centres (same layout) follow the
    selection keys in the outputs.
    """
    # Kimi-K3.1: the DSA indexer on every MLA layer (``index_pools``: the
    # layers' index-key pools; ``weights`` holds the indexer families).
    dsa = index_pools is not None
    dsa_names = dsa_decode.FAMILIES if dsa else ()
    router_dtype = jnp.dtype(weights["router"].dtype)
    layer_names = NAMES + dsa_names
    # Copy-free KDA rows and FP32 norm stacks: the final norm lands in the
    # attention norm's VMEM row, so the two share a dtype.
    seeded = dsa and dsa_centres is not None
    select_state_row = state_row is not None
    pool_map = tuple(dcp_pool_map)
    paged_pages = int(block_tables.shape[1])
    first_layer = 0
    dense_names = DENSE
    if sequence_rows > 1:
        # Rows of one sequence share one MLA cache entry, so the cache is never
        # tiled by rows; the other batch options act on rows and stay valid.
        mla_cache_batch_tile_size = batch_size
    aux_hidden_layers = tuple(aux_hidden_layers)
    b4_attention_gather = batch_size == 4 and not attention_token_scatter
    mla_cache_batch_tile_size = mla_cache_batch_tile_size or batch_size
    sp_owners = 4
    owned_rows = batch_size // sp_owners if attention_token_scatter else 0
    # With four row owners at 8 and 16 rows,
    # each rank of a pair reduces, mixes and normalizes its own owned_rows / 2
    # of the pair's rows (the output projection drops the pair half-swap), the
    # MoE input gathers from the eight local ranks, and each rank sends its
    # updated prefix rows to its pair peer for the MoE output's addition. The
    # MoE, the pre-attention rows and the epilogue keep the pair layout (the
    # sharded router reads the pair's mixed rows, so it keeps the pair path).
    attention_rank_rows = (
        attention_token_scatter
        and moe_token_scatter_output
        and sequence_parallel_pre_attention
        and batch_size in (8, 16)
    )
    # The KDA and MLA branches
    # start the output projection's host round; it finishes after their join.
    host_round_after_join = attention_rank_rows
    # One row a rank (8 rows): the gather's rows travel as flat wires.
    rank_row_wires = attention_rank_rows and owned_rows == 2
    # Crossed pair gathers (rank-row steps): both ranks of a pair
    # hold the same pre-attention rows (the same mixture of the same prefix
    # and snapshot rows: the MoE output reaches both from every lane, and each
    # rank's updated prefix rows reach its peer as bits). Gathers of those
    # rows -- each layer's attention input, the aux capture after a layer and
    # the final norm's rows -- take each other pair's rows from the core of
    # the other parity. Their semaphores (0..2) are next used by the MoE's
    # rounds, after the all-local MoE input gather of rank rows, and last by
    # the previous MoE's, before its all-local output transport. The aux
    # capture is crossed too: it and the next layer's input gather run back
    # to back on those semaphores, so each keeps one sender per semaphore.
    crossed_pair_gathers = attention_rank_rows
    # The new-row hand-out's padded head count (cache_handoff_head_count)
    # follows these tile sizes.
    commit_rows = mla_cache_batch_tile_size
    cache_handoff_head_count = max(
        3, 8 // math.gcd(mla_cache_batch_tile_size, commit_rows, 8)
    )
    hidden_size = prefix.shape[-1]
    blocks_block_major = batch_size > 8
    # Above B16 each row owner keeps only its own rows' snapshots.
    blocks_owned = batch_size > 16
    # Above B16 with token-scattered attention and MoE outputs, the
    # whole-batch attention and mixture outputs are never written.
    compact_outputs = (
        batch_size > 16 and attention_token_scatter and moe_token_scatter_output
    )
    block_rows_held = owned_rows if blocks_owned else batch_size
    # One copy of each per-owner row region with a traced owner index (program
    # size O(1) in the owner count). BF16 row slices at a traced offset must be
    # provably 16-aligned, so owners need a multiple of 16 rows (B64 at sp=4,
    # B128 at sp=8); smaller owners use unrolled copies.
    owner_generic = blocks_owned and owned_rows % 16 == 0
    # Router halves a rank holds in the arena (2: its own and its pair peer's).
    # Only where the pair peer's t10 gather cannot still be reading the
    # shared-reduction buffer this rank writes next (the score exchange's wait
    # ordered it): without token scatter, or token scatter with a
    # power-of-two count of at least two rows per owner (the direct t10 path;
    # with rank rows, the eight-rank gather lands in place at 16 rows and its
    # 8-row wires are private storage).
    both_halves_ordered = not attention_token_scatter or (
        owned_rows >= 2 and owned_rows & (owned_rows - 1) == 0
    )
    router_slots = 2 if both_halves_ordered else 1
    persist_kda_state = batch_size <= 4
    # Above B16 the KDA state streams through row-chunk buffers.
    stream_kda_state = batch_size > 16
    kda_row_chunk = _kda_row_chunk(batch_size)
    slot_reads = state_slots is not None
    overlap_kda_state_reads = batch_size in (6, *SCATTER_BATCHES)
    overlap_kda_state_writes = batch_size in (6, *SCATTER_BATCHES)

    def shape(value):
        return jax.ShapeDtypeStruct(value.shape, value.dtype)

    local_weights = {
        name: jax.ShapeDtypeStruct(value.shape[1:], value.dtype)
        for name, value in weights.items()
    }

    pool_weights = local_weights
    mla_scoped_scratch = _mla_scoped_scratch(
        local_weights,
        batch_size=batch_size,
        sequence_rows=sequence_rows,
        dcp_dtype=states[2].dtype,
        dcp_page_tokens=states[2].shape[-3] * states[2].shape[-2],
        dsa=dsa,
    )
    dsa_scoped = {}
    dsa_key_rows = 0
    if dsa:
        page_tokens = states[2].shape[-3] * states[2].shape[-2]
        plan = mla_dcp.page_plan(batch_size, sequence_rows, states[2].dtype, dsa=True)
        key_buf = mla_dcp.selection_scratch(
            batch_size,
            page_tokens=page_tokens,
            sequence_rows=sequence_rows,
            cache_dtype=states[2].dtype,
            **plan,
        )[0]
        span = key_buf.shape[2] * 128 // page_tokens
        dsa_key_rows = dsa_dcp.key_rows_for(paged_pages, page_tokens, span)
        dsa_scoped = dsa_decode.scoped_scratch(
            batch_size,
            hidden=prefix.shape[-1],
            index_block_shape=tuple(index_pools[0].shape[1:]),
            key_rows=dsa_key_rows,
            page_tokens=page_tokens,
            sequence_rows=sequence_rows,
            page_plan=plan,
        )
        mla_scoped_scratch = (*mla_scoped_scratch, *dsa_scoped.values())
    group_pending_expert_routes = (
        batch_size in (6, *SCATTER_BATCHES) and residual_reduction_order == "relaxed"
    )
    expert_schedule = _use_expert_schedule(
        batch_size, group_pending_routes=group_pending_expert_routes
    )
    # The sibling expert steal at the scheduled
    # B8/B16 steps with the replicated router (_ExpertStealStep); other steps
    # run the steal layout alone.
    steal_slots = expert_steal.steal_slots(batch_size) if expert_schedule else 0
    # The token-parallel MoE tail on the programs it covers (they read
    # latent_up_tp); the rest keep the lane-block tail. 8-row steps only: at
    # 16 rows the tail's extra register spills overflow VMEM (~250 KB).
    token_parallel_up = bool(
        batch_size == 8
        and moe_token_scatter_output
        and moe_routed_reduce_scatter
        and group_pending_expert_routes
        and expert_schedule
        and not _shared_shards(batch_size)
    )
    if token_parallel_up:
        layer_names = (*layer_names, "latent_up_tp")
    # The latent-down prefetch where the MoE runs the presorted router (moe
    # checks): each layer's latent-down copy starts during its
    # attention into the pooled region-B view it shares with the MLA q-up and
    # latent-up weights, once nothing reads that storage any more (KDA layers
    # never use region B; the previous layer's latent-up product has run).
    latent_down_prefetch = bool(
        batch_size in (8, 16)
        and router_slots == 2
        and weights["router"].shape[-1] == 896
        and group_pending_expert_routes
        and not persist_kda_state
        and not stream_kda_state
    )
    steal_families = ("expert_gu", "expert_gus", "expert_down", "expert_ds")
    moe_scoped_scratch = _moe_scoped_scratch(
        local_weights,
        batch_size=batch_size,
        alias_expert_scales=alias_expert_scales,
        token_scatter_output=moe_token_scatter_output,
        group_pending_routes=group_pending_expert_routes,
        steal_slots=steal_slots,
    )
    # Persistent scratch after the stack's own: (name, spec).
    tail_scratch = []
    # Chip-finished rows on the 8-row token-parallel rank-row steps
    # (_ChipRows): the loop's head finishes the previous layer's rows (layer
    # 0's too) and captures them.
    chip_finished_rows = bool(token_parallel_up and rank_row_wires)
    if chip_finished_rows:
        tail_scratch += chip_rows_scratch()

    def body(position_ref, state_row_ref, *refs):
        if tail_scratch:
            tail_refs = refs[len(refs) - len(tail_scratch) :]
            refs = refs[: len(refs) - len(tail_scratch)]
        table_ref, *refs = refs
        slots_ref = None
        if slot_reads:
            slots_ref, *refs = refs
        active_rows = None
        if live_rows is not None:
            live_ref, *refs = refs
            # Stack scalar integers before comparison: Mosaic cannot concatenate
            # scalar predicates into a vector through bitcast_vreg.
            active_rows = jnp.stack([live_ref[b] for b in range(batch_size)]) != 0
        centres_ref = None
        if seeded:
            centres_ref, *refs = refs
        prefix_ref, embedding_ref, *refs = refs
        layer_weights = dict(zip(layer_names, refs[: len(layer_names)], strict=True))
        output_residual_ref, final_normalization_ref = refs[
            len(layer_names) : len(layer_names) + len(EPILOGUE)
        ]
        dense_start = len(layer_names) + len(EPILOGUE)
        dense_refs = dict(
            zip(
                dense_names,
                refs[dense_start : dense_start + len(dense_names)],
                strict=True,
            )
        )
        state_start = dense_start + len(dense_names)
        state_count = len(states)
        convolution_ref, recurrent_ref = refs[state_start : state_start + 2]
        raw_pool_refs = refs[state_start + 2 : state_start + state_count]
        pool_ref = tuple(raw_pool_refs[index] for index in pool_map)
        index_pool_refs = ()
        if dsa:
            index_pool_refs = tuple(
                refs[state_start + state_count : state_start + state_count + MLA_LAYERS]
            )
            state_count += MLA_LAYERS  # the index pools follow the states
        output_count = 9 if dsa else 7
        output_refs = refs[state_start + state_count : state_start + state_count + 7]
        records_output_ref = keys_output_ref = centres_output_ref = None
        if dsa:
            records_output_ref, keys_output_ref = refs[
                state_start + state_count + 7 : state_start + state_count + 9
            ]
        if seeded:
            centres_output_ref = refs[state_start + state_count + output_count]
            output_count += 1
        steal_staging = ()
        if steal_slots:
            # The steal's staging families (HBM outputs the sibling writes).
            steal_staging = refs[
                state_start + state_count + output_count : state_start
                + state_count
                + output_count
                + len(steal_families)
            ]
            output_count += len(steal_families)
        (
            output_ref,
            blocks_output_ref,
            convolution_output_ref,
            recurrent_output_ref,
            key_output_ref,
            value_output_ref,
            aux_output_ref,
        ) = output_refs
        (
            prefix_vmem,
            blocks_vmem,
            normalized_vmem,
            attention_vmem,
            mixture_vmem,
            attention_residual_vmem,
            mlp_residual_vmem,
            attention_norm_vmem,
            ffn_norm_vmem,
            router_vmem,
            router_semaphores,
            projection_expert_pool_vmem,
            pool_semaphores,
            norm_semaphores,
            convolution_filter_vmem,
            exp_log_decay_rate_vmem,
            time_step_bias_vmem,
            output_normalization_vmem,
            convolution_history_vmem,
            recurrent_state_vmem,
            auxiliary_semaphores,
            query_norms_vmem,
            key_value_norms_vmem,
            routing_biases_vmem,
            latent_norms_vmem,
            metadata_semaphores,
            owned_rows_vmem,
            aux_semaphore,
            dense_semaphores,
            stream_semaphores,
            *common,
        ) = refs[state_start + state_count + output_count :]
        dcp_persistent = common[: len(mla_dcp.PERSISTENT_NAMES)]
        common = common[len(mla_dcp.PERSISTENT_NAMES) :]
        dsa_persistent = ()
        if dsa:
            dsa_persistent = tuple(common[: len(dsa_decode.PERSISTENT_NAMES)])
            common = common[len(dsa_decode.PERSISTENT_NAMES) :]
        steal_persistent = ()
        if steal_slots:
            steal_persistent = tuple(common[: len(STEAL_PERSISTENT_NAMES)])
            common = common[len(STEAL_PERSISTENT_NAMES) :]
        gather_wire = None
        if b4_attention_gather or rank_row_wires:
            *common, gather_wire = common
        communication_workspace = AttentionCommunicationWorkspace(
            *common, attention_gather_vmem=gather_wire
        )
        chip_rows = (
            _ChipRows(*tail_refs, jax.lax.axis_index("tp"))
            if chip_finished_rows
            else None
        )

        # In sequence-row mode the chained recurrence reads only the first
        # row's input state; with a state row the accepted row of the
        # previous step is read directly into that slot.
        selected_state_row = state_row_ref[0] if select_state_row else None

        def kda_state_source(ref, state_index):
            if select_state_row:
                row = (
                    slots_ref[selected_state_row] if slot_reads else selected_state_row
                )
                return ref.at[pl.ds(row, 1), state_index]
            return ref.at[:, state_index]

        def kda_state_reads(ref, vmem, semaphore, state_index):
            """The copies of a layer's input KDA states into ``vmem``: one,
            or one per row from its slot (``state_slots``)."""
            if not slot_reads or select_state_row:
                return (
                    tpu.make_async_copy(
                        kda_state_source(ref, state_index),
                        kda_state_destination(vmem),
                        semaphore,
                    ),
                )
            return tuple(
                tpu.make_async_copy(
                    ref.at[pl.ds(slots_ref[b], 1), state_index],
                    vmem.at[pl.ds(b, 1)],
                    semaphore,
                )
                for b in range(batch_size)
            )

        def kda_state_destination(vmem):
            return vmem.at[pl.ds(0, 1)] if select_state_row else vmem

        def pool_view(name, base=0):
            """The pooled view of one layer weight at its _pool_layout offset
            (from ``base``: the MLA output projection is placed relative to its
            layer's attention weights)."""
            value = pool_weights[name]
            size = math.prod(value.shape) * value.dtype.itemsize
            return pool_alias.view(
                projection_expert_pool_vmem.at[
                    pl.ds((base + pool_layout[name]) // 128, size // 128), :
                ],
                value.shape,
                value.dtype,
            )

        def pool_views(names, *, experts=False, base=0):
            views = []
            offset = base
            for name in names:
                value = pool_weights[name]
                logical_shape = value.shape[1:] if experts else value.shape
                view_shape = (4, *logical_shape) if experts else logical_shape
                size = math.prod(view_shape) * value.dtype.itemsize
                storage_size = pool_alias.storage_size(view_shape, value.dtype)
                views.append(
                    pool_alias.view(
                        projection_expert_pool_vmem.at[
                            pl.ds(offset // 128, size // 128), :
                        ],
                        view_shape,
                        value.dtype,
                    )
                )
                offset += storage_size
            return views

        def attention_views(base=0):
            """The KDA and MLA input projections of one layer from ``base``."""
            return pool_views(KDA[:4], base=base), pool_views(MLA[:2], base=base)

        def expert_views(base=0):
            if alias_expert_scales:
                views = pool_views(
                    ("expert_gu", "expert_down", "expert_gus", "expert_ds"),
                    experts=True,
                    base=base,
                )
                return views[0], views[2], views[1], views[3]
            return pool_views(("expert_gu", "expert_down"), experts=True, base=base)

        # With the arena manager, where each layer's weights land (and when
        # their copies start) follows from the order of requests and releases.
        pool = VmemPool(
            projection_expert_pool_vmem,
            pool_layout["arena_bytes"],
            report=False,
        )

        def arena_router(offset):
            return pool.view(offset, (router_slots, hidden_size, 512), router_dtype)

        def request_router(index, predicate=None):
            """Queue layer ``index``'s router copy into the arena."""
            pool.request(
                "router",
                pool_alias.storage_size((router_slots, hidden_size, 512), router_dtype),
                lambda offset, index: _router_copy(
                    layer_weights["router"].at[index - 1],
                    arena_router(offset),
                    router_semaphores,
                    False,
                ),
                index=index,
                predicate=predicate,
            )

        def request_attention(index, predicate=None):
            """Queue layer ``index``'s attention input projections."""
            pool.request(
                "attention",
                pool_layout["attention_bytes"],
                lambda offset, index: prefetch_attention(index, base=offset),
                index=index,
                predicate=predicate,
            )

        def latent_down_copy(index):
            """Layer ``index``'s latent-down copy into its pooled view (the
            latent-down prefetch)."""
            return tpu.make_async_copy(
                layer_weights["latent_down"].at[index - 1],
                pool_view("latent_down"),
                metadata_semaphores.at[index % 2, 4],
            )

        def start_latent_down_copy(index):
            # The pool views are reinterpret casts, so the compiler need not see
            # that this copy overwrites storage read before it (MLA's q-up
            # weight); a region (on a runtime condition that is never false)
            # keeps it from being hoisted over those reads.
            @pl.when(communication_workspace.reduction_phase[0] >= 0)
            def start():
                latent_down_copy(index).start()

        auxiliary_vmem = (
            convolution_filter_vmem,
            exp_log_decay_rate_vmem,
            time_step_bias_vmem,
            output_normalization_vmem,
            convolution_history_vmem,
            recurrent_state_vmem,
        )
        metadata_vmem = (
            query_norms_vmem,
            key_value_norms_vmem,
            routing_biases_vmem,
            latent_norms_vmem,
        )

        collectives32.barrier()
        communication_workspace.reduction_phase[0] = 0

        # The prefix and embedding inputs and the hidden output stay in HBM:
        # one DMA each at entry/exit instead of whole-batch VMEM windows live
        # for the entire kernel.
        def load_prefix(staged, semaphore):
            copy = tpu.make_async_copy(prefix_ref, staged, semaphore)
            copy.start()
            copy.wait()

        pl.run_scoped(
            functools.partial(load_prefix, prefix_vmem), tpu.SemaphoreType.DMA
        )
        blocks_vmem[...] = jnp.zeros(blocks_vmem.shape, blocks_vmem.dtype)

        def initialize_blocks(embedding_ref):
            if blocks_block_major:
                for row in range(batch_size):
                    blocks_vmem[row // 2, pl.ds((row % 2) * 8, 1)] = embedding_ref[
                        pl.ds(row, 1)
                    ].astype(jnp.bfloat16)
            else:
                blocks_vmem[:, 0] = embedding_ref[...].astype(jnp.float32)

        def staged_blocks(embedding_vmem, semaphore):
            copy = tpu.make_async_copy(embedding_ref, embedding_vmem, semaphore)
            copy.start()
            copy.wait()
            initialize_blocks(embedding_vmem)

        # With layer zero included, its pre-mixture has no active snapshots.
        # That layer seeds snapshot zero from prefix before any later read.
        # Keep all snapshot slots zero-initialized so masked arithmetic stays
        # finite; only omit the redundant embedding DMA and row insertion.
        pl.run_scoped(
            staged_blocks,
            tpu.VMEM(embedding_ref.shape, embedding_ref.dtype),
            tpu.SemaphoreType.DMA,
        )

        def owner_indices(pair):
            return (pair,) if owner_generic else range(sp_owners)

        def owner_when(pair, owner):
            return pl.when(pair == owner)

        def owner_start(start):
            return pl.multiple_of(start, 16) if owner_generic else start

        def owner_block_row(global_row, local_row):
            # Above B16 each owner holds only its own rows' snapshots.
            return local_row if owner_generic else global_row

        def owner_prefix_row(global_row, row_slice, local_row):
            return prefix_vmem[pl.ds(global_row, 1)]

        def block_rows(row, count=8):
            """The residual snapshots of one batch row, ``[count, hidden]``."""
            if blocks_block_major:
                row = row % block_rows_held  # owned rows are held locally
                return blocks_vmem[row // 2, pl.ds((row % 2) * 8, count)]
            return blocks_vmem[row] if count == 8 else blocks_vmem[row, :count]

        # This rank's owned_rows / 2 rows of
        # its pair's. The projection leaves them at the start of the attention
        # output; their mixed and normalized MoE input rows replace them there
        # at 8 rows (one row) and take owned_rows_vmem's first rows at 16 (one
        # row stored at a time, as the pair layout does). At 8 rows the pair
        # peer's row pair (its own row updated) lands in the attention output's
        # last native row pair, which 8-row steps leave unused.
        rank_attention_vmem = rank_mixed_vmem = rank_prefix_wire = None
        if attention_rank_rows:
            attention_output = communication_workspace.attention_output_vmem
            rank_attention_vmem = _bf16_rows_view(
                attention_output, owned_rows // 2, hidden_size
            )
            if rank_row_wires:
                rank_mixed_vmem = rank_attention_vmem
                rank_prefix_wire = attention_output.at[pl.ds(14, 2)]
            else:
                rank_mixed_vmem = owned_rows_vmem

        def rank_prefix_copy(source):
            """This rank's updated prefix rows to its pair peer (semaphore
            RANK_ROWS_PREFIX_SEMAPHORE, waited before the MoE output's
            addition): two rows in place; one row as the pair's native row
            pair into the peer's prefix wire."""
            return tpu.make_async_remote_copy(
                source,
                rank_prefix_wire if rank_row_wires else source,
                communication_workspace.send_semaphores.at[RANK_ROWS_PREFIX_SEMAPHORE],
                communication_workspace.receive_semaphores.at[
                    RANK_ROWS_PREFIX_SEMAPHORE
                ],
                device_id=(jax.lax.axis_index("tp") ^ 1,),
                device_id_type=pl.DeviceIdType.MESH,
            )

        def wait_rank_prefix_copy():
            view = (
                rank_prefix_wire
                if rank_row_wires
                else prefix_vmem.at[pl.ds(0, owned_rows // 2)]
            )
            for semaphores in (
                communication_workspace.send_semaphores,
                communication_workspace.receive_semaphores,
            ):
                tpu.make_async_copy(
                    view, view, semaphores.at[RANK_ROWS_PREFIX_SEMAPHORE]
                ).wait()

        def rank_block_rows(owner_pair, parity, local_row):
            """The snapshots of this rank's ``local_row``-th row (the pair's row
            ``parity * owned_rows / 2 + local_row``; block-major above 8 rows,
            where a rank's two rows share one block row)."""
            rows = owned_rows // 2
            if blocks_block_major:
                return blocks_vmem[
                    (owner_pair * owned_rows + local_row) // 2 + parity * (rows // 2),
                    pl.ds((local_row % 2) * 8, 8),
                ]
            return blocks_vmem[owner_pair * owned_rows + parity * rows + local_row]

        def residual(destination, folded, active_block_count):
            _residual_mixture_by_row(
                blocks_vmem[...],
                prefix_vmem[...],
                destination,
                folded,
                active_block_count,
                batch_size=batch_size,
                epsilon=eps,
                relaxed_reduction_order=(residual_reduction_order == "relaxed"),
            )

        def store_mixed_rows(compute_row, destination):
            """Write the destination's owned rows. Above two rows per pair
            (B16) each row runs in its own region: unrolled rows would keep
            every row's 8 x hidden FP32 blocks live and spill."""
            rows = destination.shape[0]
            if rows <= 2:
                destination[...] = jnp.concatenate(
                    [compute_row(local_row) for local_row in range(rows)],
                    axis=0,
                )
                return
            for local_row in range(rows):
                # A runtime condition (never false) so the row is its own region.
                @pl.when(communication_workspace.reduction_phase[0] >= 0)
                def store_row(local_row=local_row):
                    destination[pl.ds(local_row, 1)] = compute_row(local_row)

        def normalize(destination, scale):
            value = destination[...].astype(jnp.float32)
            destination[...] = (
                value
                * jax.lax.rsqrt(jnp.mean(value * value, axis=1, keepdims=True) + eps)
                * scale[...]
            ).astype(jnp.bfloat16)

        def prefetch_norms(index):
            destinations = (
                attention_residual_vmem,
                mlp_residual_vmem,
                attention_norm_vmem,
                ffn_norm_vmem,
            )
            for slot, (name, destination) in enumerate(
                zip(NORMS, destinations, strict=True)
            ):
                tpu.make_async_copy(
                    layer_weights[name].at[index],
                    destination,
                    norm_semaphores.at[slot],
                ).start()

        def storage(name):
            value = pool_weights[name]
            return pool_alias.storage_size(value.shape, value.dtype)

        def prefetch_attention(index, base=0):
            kda_projection_vmem, mla_projection_vmem = attention_views(base)

            def prefetch_kda():
                state_index = index - index // 4
                # Semaphore slots follow execution dependency order; the VMEM
                # tuple follows schema order, so permute both together.
                projection_indices = (0, 2, 1, 3)
                for slot, projection_index in enumerate(projection_indices):
                    tpu.make_async_copy(
                        layer_weights[KDA[projection_index]].at[state_index],
                        kda_projection_vmem[projection_index],
                        pool_semaphores.at[slot],
                    ).start()

            def prefetch_mla():
                state_index = index // 4
                for slot, (name, destination) in enumerate(
                    zip(MLA[:2], mla_projection_vmem, strict=True)
                ):
                    tpu.make_async_copy(
                        layer_weights[name].at[state_index],
                        destination,
                        pool_semaphores.at[slot],
                    ).start()

            jax.lax.cond(
                (index % 4 == 3) | (index == 92),
                prefetch_mla,
                prefetch_kda,
            )

        def prefetch_auxiliary(index):
            @pl.when((index % 4 != 3) & (index != 92))
            def prefetch_kda_auxiliary():
                state_index = index - index // 4
                sources = tuple(layer_weights[name].at[state_index] for name in KDA[4:])
                destinations = list(auxiliary_vmem[: len(sources)])
                if persist_kda_state:
                    sources += (
                        kda_state_source(convolution_ref, state_index),
                        kda_state_source(recurrent_ref, state_index),
                    )
                    destinations += [
                        kda_state_destination(auxiliary_vmem[4]),
                        kda_state_destination(auxiliary_vmem[5]),
                    ]
                for slot, (source, destination) in enumerate(
                    zip(sources, destinations, strict=True)
                ):
                    tpu.make_async_copy(
                        source,
                        destination,
                        auxiliary_semaphores.at[slot],
                    ).start()

        def prefetch_metadata(index, *, mixture_metadata=True):
            buffer_slot = index % 2

            @pl.when((index % 4 == 3) | (index == 92))
            def prefetch_mla_norms():
                for slot, name in enumerate(("m_qnorm", "m_knorm")):
                    tpu.make_async_copy(
                        layer_weights[name].at[index // 4],
                        metadata_vmem[slot].at[buffer_slot],
                        metadata_semaphores.at[buffer_slot, slot],
                    ).start()

            if not mixture_metadata:
                return  # layer 0 has no mixture of experts (dense MLP instead)
            for slot, name in enumerate(("router_bias", "latent_norm"), 2):
                tpu.make_async_copy(
                    layer_weights[name].at[index - 1],
                    metadata_vmem[slot].at[buffer_slot],
                    metadata_semaphores.at[buffer_slot, slot],
                ).start()

        # The lane-1 projection uses 384 of its 512 MXU columns. This persistent
        # tail is never written elsewhere, so initialize it once rather than on
        # every layer prefetch.
        prefetch_norms(jnp.int32(first_layer))
        request_attention(jnp.int32(first_layer))
        prefetch_auxiliary(jnp.int32(first_layer))
        prefetch_metadata(jnp.int32(first_layer), mixture_metadata=False)

        # Layer 0 (dense MLP) is peeled out of the loop as straight-line code
        # so the loop body stays the routed-expert body without a conditional
        # around the mixture (a control-flow region there costs the scheduler
        # the overlap of the mixture's start and tail with attention work).
        def layer(layer_index, *, dense_layer=False):
            # This layer's attention projections: placed by the arena manager
            # when its copy was issued, else at the start of the pool.
            attention_base = pool.offset("attention")
            kda_projection_vmem, mla_projection_vmem = attention_views(attention_base)

            def capture_aux_hidden(source=None, gather_owned_rows=False, index=None):
                # ``index``: the layer just finished (the previous one when
                # the next layer's first code finishes it).
                index = layer_index if index is None else index
                source = prefix_vmem if source is None else source
                for aux_slot, aux_layer in enumerate(aux_hidden_layers):
                    # Layer id L names the residual stream entering layer L,
                    # which is the prefix after layer L - 1 completes (or, with
                    # aux_capture="attention", after its attention).
                    # The rows go to HBM so the capture costs no VMEM.
                    @pl.when(index == aux_layer - 1)
                    def capture(aux_slot=aux_slot):
                        if gather_owned_rows:
                            # Sequence-parallel layers keep only this pair's
                            # prefix rows; complete them for the capture.
                            _gather_local_pair_rows(
                                owned_rows_vmem,
                                prefix_vmem,
                                communication_workspace.send_semaphores,
                                communication_workspace.receive_semaphores,
                                communication_workspace.shared_local_reduction_vmem,
                                owners=sp_owners,
                                cross_cores=crossed_pair_gathers,
                            )
                        aux_copy = tpu.make_async_copy(
                            source, aux_output_ref.at[aux_slot], aux_semaphore.at[0]
                        )
                        aux_copy.start()
                        aux_copy.wait()

            def capture_chip_rows():
                # The rows entering this
                # layer (all eight in the mixture rows) to their aux slot;
                # the copy is waited at the drain (captured_chip_rows).
                for aux_slot, aux_layer in enumerate(aux_hidden_layers):

                    @pl.when(layer_index == aux_layer)
                    def capture(aux_slot=aux_slot):
                        tpu.make_async_copy(
                            mixture_vmem,
                            aux_output_ref.at[aux_slot],
                            aux_semaphore.at[0],
                        ).start()

            def captured_chip_rows():
                tpu.make_async_copy(
                    mixture_vmem, aux_output_ref.at[0], aux_semaphore.at[0]
                ).wait()

            norm_copies = [
                tpu.make_async_copy(
                    layer_weights[name].at[layer_index],
                    destination,
                    norm_semaphores.at[index],
                )
                for index, (name, destination) in enumerate(
                    (
                        ("attn_res", attention_residual_vmem),
                        ("mlp_res", mlp_residual_vmem),
                        ("attn_norm", attention_norm_vmem),
                        ("ffn_norm", ffn_norm_vmem),
                    )
                )
            ]
            norm_copies[0].wait()
            norm_copies[2].wait()
            # The loop's head finishes the
            # previous layer's rows and captures them (aux layer L: the rows
            # entering layer L, here).
            chip_head = chip_rows is not None and not dense_layer
            chip_aux = False
            if chip_head and aux_hidden_layers:
                chip_aux = functools.reduce(
                    jnp.logical_or,
                    [layer_index == aux_layer for aux_layer in aux_hidden_layers],
                )
            if sequence_parallel_pre_attention:
                rank = jax.lax.axis_index("tp")
                pair = (rank % 8) // (8 // sp_owners)

                def prepare_owned_attention_rows(owner_pair):
                    row_offset = owner_pair * owned_rows
                    row_slice = pl.ds(owner_start(row_offset), owned_rows)

                    def mix_row(local_row):
                        global_row = row_offset + local_row
                        return _residual_mixture_row(
                            block_rows(owner_block_row(global_row, local_row)),
                            owner_prefix_row(global_row, row_slice, local_row),
                            attention_residual_vmem,
                            (layer_index - 1) // 12 + 1,
                            epsilon=eps,
                            relaxed_reduction_order=(
                                residual_reduction_order == "relaxed"
                            ),
                        )

                    store_mixed_rows(mix_row, owned_rows_vmem)

                    @pl.when((layer_index % 12 == 0) if blocks_block_major else False)
                    def start_owned_residual_block_major():
                        for local_row in range(owned_rows):
                            global_row = row_offset + local_row
                            row = (
                                owner_block_row(global_row, local_row) % block_rows_held
                            )
                            half = blocks_vmem.at[row // 2, pl.ds((row % 2) * 8, 8)]
                            block_mask = (
                                jax.lax.broadcasted_iota(jnp.int32, half.shape, 0)
                                == layer_index // 12
                            )
                            half[...] = jnp.where(
                                block_mask,
                                owner_prefix_row(global_row, row_slice, local_row),
                                half[...],
                            )

                    @pl.when(False if blocks_block_major else (layer_index % 12 == 0))
                    def start_owned_residual_block():
                        block_mask = (
                            jax.lax.broadcasted_iota(
                                jnp.int32,
                                blocks_vmem[row_slice].shape,
                                1,
                            )
                            == layer_index // 12
                        )
                        blocks_vmem[row_slice] = jnp.where(
                            block_mask,
                            prefix_vmem[row_slice][:, None, :].astype(jnp.float32),
                            blocks_vmem[row_slice],
                        )

                if chip_head:
                    # q0's sum came with the blocks: q1 and q2's norm of the
                    # two pairs this core finishes.
                    chip_rows.finish(
                        prefix_vmem,
                        normalized_vmem,
                        owned_rows_vmem,
                        finish_pair=prepare_owned_attention_rows,
                        normalize=lambda rows: normalize(rows, attention_norm_vmem),
                        aux=chip_aux,
                        aux_vmem=mixture_vmem,
                    )
                else:
                    for owner_pair in owner_indices(pair):
                        owner_when(pair, owner_pair)(
                            functools.partial(prepare_owned_attention_rows, owner_pair)
                        )
            else:
                residual(
                    normalized_vmem,
                    attention_residual_vmem,
                    (layer_index - 1) // 12 + 1,
                )

                @pl.when(layer_index % 12 == 0)
                def start_residual_block():
                    block_mask = (
                        jax.lax.broadcasted_iota(jnp.int32, blocks_vmem.shape, 1)
                        == layer_index // 12
                    )
                    blocks_vmem[...] = jnp.where(
                        block_mask,
                        prefix_vmem[...][:, None, :].astype(jnp.float32),
                        blocks_vmem[...],
                    )

            if chip_head:
                # The sibling's rows (at an aux capture all prefix rows too).
                chip_rows.gather(
                    prefix_vmem,
                    normalized_vmem,
                    aux=chip_aux,
                    aux_vmem=mixture_vmem,
                    capture=capture_chip_rows,
                )
                chip_rows.snapshot_own_row(blocks_vmem, prefix_vmem, layer_index)
            elif sequence_parallel_pre_attention:
                normalize(owned_rows_vmem, attention_norm_vmem)
                _gather_local_pair_rows(
                    owned_rows_vmem,
                    normalized_vmem,
                    communication_workspace.send_semaphores,
                    communication_workspace.receive_semaphores,
                    communication_workspace.shared_local_reduction_vmem,
                    owners=sp_owners,
                    cross_cores=crossed_pair_gathers,
                )
            else:
                normalize(normalized_vmem, attention_norm_vmem)

            def run_delta_attention():
                state_index = layer_index - layer_index // 4
                auxiliary_sources = tuple(
                    layer_weights[name].at[state_index] for name in KDA[4:]
                )
                pending = tuple(
                    tpu.make_async_copy(
                        source,
                        destination,
                        auxiliary_semaphores.at[index],
                    )
                    for index, (source, destination) in enumerate(
                        zip(auxiliary_sources, auxiliary_vmem[:4], strict=True)
                    )
                )
                for copy in pending:
                    copy.wait()

                def execute(history_vmem, state_vmem, state_semaphores, state_reads=()):
                    state_writes = (
                        tpu.make_async_copy(
                            history_vmem,
                            convolution_output_ref.at[:, state_index],
                            state_semaphores.at[0],
                        ),
                        tpu.make_async_copy(
                            state_vmem,
                            recurrent_output_ref.at[:, state_index],
                            state_semaphores.at[1],
                        ),
                    )

                    def wait_for_state():
                        for copy in state_reads:
                            copy.wait()

                    def start_state_writes():
                        for copy in state_writes:
                            copy.start()

                    kda(
                        normalized_vmem,
                        attention_vmem,
                        history_vmem,
                        state_vmem,
                        weights=KimiDeltaAttentionWeights(
                            layer_weights["k_gate"].at[state_index],
                            kda_projection_vmem[0],
                            layer_weights["k_projection"].at[state_index],
                            kda_projection_vmem[1],
                            layer_weights["k_fb"].at[state_index],
                            kda_projection_vmem[2],
                            layer_weights["k_o"].at[state_index],
                            kda_projection_vmem[3],
                            *auxiliary_vmem[:4],
                            pool_semaphores,
                        ),
                        convolution_history_ref=history_vmem,
                        recurrent_state_ref=state_vmem,
                        communication_workspace=communication_workspace,
                        epsilon=eps,
                        token_scatter_output=attention_token_scatter,
                        rank_rows=attention_rank_rows,
                        defer_host_round=host_round_after_join,
                        sequence_rows=sequence_rows,
                        wait_for_state=(
                            wait_for_state if overlap_kda_state_reads else None
                        ),
                        on_state_updated=(
                            start_state_writes if overlap_kda_state_writes else None
                        ),
                    )
                    if not overlap_kda_state_writes:
                        start_state_writes()
                    if not persist_kda_state:
                        for copy in state_writes:
                            copy.wait()

                if persist_kda_state:
                    state_sources = (
                        kda_state_source(convolution_ref, state_index),
                        kda_state_source(recurrent_ref, state_index),
                    )
                    state_pending = tuple(
                        tpu.make_async_copy(
                            source,
                            destination,
                            auxiliary_semaphores.at[index + 4],
                        )
                        for index, (source, destination) in enumerate(
                            zip(
                                state_sources,
                                (
                                    kda_state_destination(convolution_history_vmem),
                                    kda_state_destination(recurrent_state_vmem),
                                ),
                                strict=True,
                            )
                        )
                    )
                    for copy in state_pending:
                        copy.wait()
                    execute(
                        convolution_history_vmem,
                        recurrent_state_vmem,
                        auxiliary_semaphores,
                    )
                else:

                    def execute_scoped(history_vmem, state_vmem, state_semaphores):
                        state_copies = (
                            *kda_state_reads(
                                convolution_ref,
                                history_vmem,
                                state_semaphores.at[0],
                                state_index,
                            ),
                            *kda_state_reads(
                                recurrent_ref,
                                state_vmem,
                                state_semaphores.at[1],
                                state_index,
                            ),
                        )
                        for copy in state_copies:
                            copy.start()
                        if latent_down_prefetch and not dense_layer:
                            # Behind the state reads; KDA leaves region B alone.
                            start_latent_down_copy(layer_index)
                        execute(
                            history_vmem, state_vmem, state_semaphores, state_copies
                        )

                    pl.run_scoped(
                        execute_scoped,
                        tpu.VMEM((batch_size, *states[0].shape[2:]), states[0].dtype),
                        tpu.VMEM((batch_size, *states[1].shape[2:]), states[1].dtype),
                        tpu.SemaphoreType.DMA((2,)),
                    )

            def run_latent_attention():
                state_index = layer_index // 4
                buffer_slot = layer_index % 2
                query_norm_vmem = query_norms_vmem.at[buffer_slot]
                key_value_norm_vmem = key_value_norms_vmem.at[buffer_slot]
                layer_metadata_semaphores = metadata_semaphores.at[buffer_slot]

                def compute(new_key_vmem, new_value_vmem, *workspace):
                    handout_semaphores, workspace = workspace[0], workspace[1:]
                    indexer = None
                    if dsa:
                        workspace, dsa_refs = (
                            workspace[: -len(dsa_scoped)],
                            workspace[-len(dsa_scoped) :],
                        )
                        indexer = dsa_decode.DecodeIndexer(
                            weights={
                                name: layer_weights[name].at[state_index]
                                for name in dsa_names
                            },
                            pools=index_pool_refs,
                            layer=state_index,
                            keys=keys_output_ref,
                            records_out=records_output_ref,
                            persistent=dsa_persistent,
                            scoped=dict(zip(dsa_scoped, dsa_refs, strict=True)),
                            topk=dsa_topk,
                            eps=eps,
                            sequence_rows=sequence_rows,
                            centres=(
                                (centres_ref, centres_output_ref) if seeded else None
                            ),
                        )
                    count = len(mla_dcp.SCOPED_NAMES)
                    workspace, dcp_scoped = workspace[:-count], workspace[-count:]
                    metadata_copies = (
                        tpu.make_async_copy(
                            layer_weights["m_qnorm"].at[state_index],
                            query_norm_vmem,
                            layer_metadata_semaphores.at[0],
                        ),
                        tpu.make_async_copy(
                            layer_weights["m_knorm"].at[state_index],
                            key_value_norm_vmem,
                            layer_metadata_semaphores.at[1],
                        ),
                    )
                    for copy in metadata_copies:
                        copy.wait()
                    projection_vmem = tuple(
                        pool_view(name, base=attention_base if name == "m_o" else 0)
                        for name in MLA[2:6]
                    )
                    mla_options = dict(
                        weights=MultiHeadLatentAttentionWeights(
                            layer_weights["m_qa"].at[state_index],
                            mla_projection_vmem[0],
                            layer_weights["m_ka"].at[state_index],
                            mla_projection_vmem[1],
                            layer_weights["m_qb"].at[state_index],
                            projection_vmem[0],
                            layer_weights["m_kb"].at[state_index],
                            projection_vmem[1],
                            layer_weights["m_gate"].at[state_index],
                            projection_vmem[2],
                            layer_weights["m_o"].at[state_index],
                            projection_vmem[3],
                            query_norm_vmem,
                            key_value_norm_vmem,
                            pool_semaphores,
                        ),
                        workspace=MultiHeadLatentAttentionWorkspace(*workspace),
                        communication_workspace=communication_workspace,
                        epsilon=eps,
                        synchronize_devices=False,
                        weights_are_prefetched=True,
                        token_scatter_output=attention_token_scatter,
                        rank_rows=attention_rank_rows,
                        defer_host_round=host_round_after_join,
                        sequence_rows=sequence_rows,
                    )

                    # The pool stays read-only: hand this layer's new rows out.
                    def hand_out_copies(semaphores):
                        return (
                            tpu.make_async_copy(
                                new_key_vmem,
                                key_output_ref.at[:, state_index],
                                semaphores.at[0],
                            ),
                            tpu.make_async_copy(
                                new_value_vmem,
                                value_output_ref.at[:, state_index],
                                semaphores.at[1],
                            ),
                        )

                    def start_hand_out():
                        for copy in hand_out_copies(handout_semaphores):
                            copy.start()

                    mla(
                        position_ref,
                        normalized_vmem,
                        attention_vmem,
                        new_key_vmem,
                        new_value_vmem,
                        dcp=(
                            mla_dcp.DcpCache(
                                pool_ref,
                                table_ref,
                                paged_pages,
                                state_index,
                                owner=(
                                    None
                                    if dcp_owner_table is None
                                    else mla_dcp.owner_index(dcp_owner_table)
                                ),
                            ),
                            mla_dcp.DcpWorkspace(*dcp_persistent, *dcp_scoped),
                        ),
                        dsa=indexer,
                        hand_out=start_hand_out,
                        # The latent-down storage is q-up's weight's.
                        after_query_up=(
                            functools.partial(start_latent_down_copy, layer_index)
                            if latent_down_prefetch and not dense_layer
                            else None
                        ),
                        wait_for_input=None,
                        **mla_options,
                    )

                    for copy in hand_out_copies(handout_semaphores):
                        copy.wait()

                pl.run_scoped(
                    compute,
                    # Pad the transient handoff so each runtime tile advances
                    # by a multiple of eight vector rows.
                    tpu.VMEM(
                        (batch_size, cache_handoff_head_count, 256),
                        jnp.bfloat16,
                    ),
                    tpu.VMEM(
                        (batch_size, cache_handoff_head_count, 128),
                        jnp.bfloat16,
                    ),
                    tpu.SemaphoreType.DMA((2,)),
                    *mla_scoped_scratch,
                )

            pool.acquire("attention")  # the attention code waits for its copies
            # The delta (KDA) branch first: the instruction overlays then
            # place the post-join code so KDA layers (68 of 92) miss less.
            jax.lax.cond(
                (layer_index % 4 != 3) & (layer_index != 92),
                run_delta_attention,
                run_latent_attention,
            )
            if host_round_after_join:
                # The first post-join code: the overlay this join may load on
                # demand loads while the round is in flight.
                finish_rank_rows_host_round(
                    communication_workspace.shared_host_reduction_vmem,
                    communication_workspace.attention_output_vmem,
                    communication_workspace.send_semaphores,
                    communication_workspace.receive_semaphores,
                    communication_workspace.reduction_phase,
                    batch_size=batch_size,
                    h=hidden_size,
                )
            pool.release("attention")
            norm_copies[1].wait()
            norm_copies[3].wait()
            if attention_rank_rows:
                if chip_head:
                    # The finishing step's sends and aux copy, before q9 and
                    # the MoE input gather write their sources.
                    chip_rows.drain(
                        normalized_vmem, aux=chip_aux, captured=captured_chip_rows
                    )
                rank = jax.lax.axis_index("tp")
                pair, parity = (rank % 8) // 2, rank % 2
                rows = owned_rows // 2

                for owner_pair in owner_indices(pair):

                    @owner_when(pair, owner_pair)
                    def prepare_rank_rows(owner_pair=owner_pair):
                        # This rank's rows of the pair's: the projection's
                        # rows, the prefix rows (both pair rows are held).
                        pair_slice = pl.ds(owner_pair * owned_rows, owned_rows)
                        prefix_pair = prefix_vmem[pair_slice]
                        prefix_rows = jnp.where(
                            parity == 0, prefix_pair[:rows], prefix_pair[rows:]
                        )
                        attention_rows = rank_attention_vmem[...]
                        updated_prefix = jnp.where(
                            layer_index % 12 == 0,
                            attention_rows,
                            prefix_rows + attention_rows,
                        ).astype(jnp.bfloat16)
                        if rank_row_wires:
                            # One row: rewrite the pair's native row pair and
                            # send it whole; the peer keeps the other row.
                            row_indices = jax.lax.broadcasted_iota(
                                jnp.int32, prefix_pair.shape, 0
                            )
                            prefix_vmem[pair_slice] = jnp.where(
                                row_indices == parity,
                                jnp.broadcast_to(updated_prefix, prefix_pair.shape),
                                prefix_pair,
                            )
                            rank_prefix_copy(prefix_vmem.at[pair_slice]).start()
                        else:
                            for lane in range(2):

                                @pl.when(parity == lane)
                                def store_rank_prefix(lane=lane):
                                    own = pl.ds(
                                        owner_pair * owned_rows + lane * rows, rows
                                    )
                                    prefix_vmem[own] = updated_prefix
                                    rank_prefix_copy(prefix_vmem.at[own]).start()

                        def mix_row(local_row):
                            if rank_row_wires:
                                prefix_row = updated_prefix
                            else:
                                # Stored above; re-read inside the row region.
                                first = owner_pair * owned_rows + local_row
                                prefix_row = jnp.where(
                                    parity == 0,
                                    prefix_vmem[pl.ds(first, 1)],
                                    prefix_vmem[pl.ds(first + rows, 1)],
                                )
                            return _residual_mixture_row(
                                rank_block_rows(owner_pair, parity, local_row),
                                prefix_row,
                                mlp_residual_vmem,
                                layer_index // 12 + 1,
                                epsilon=eps,
                                relaxed_reduction_order=(
                                    residual_reduction_order == "relaxed"
                                ),
                            )

                        if rank_row_wires:
                            store_mixed_rows(mix_row, rank_mixed_vmem)
                        else:
                            # Two rows: each in its own region, as the pair
                            # layout does above two rows (one row's
                            # snapshots live at a time).
                            for local_row in range(rows):

                                @pl.when(
                                    communication_workspace.reduction_phase[0] >= 0
                                )
                                def store_rank_row(local_row=local_row):
                                    rank_mixed_vmem[pl.ds(local_row, 1)] = mix_row(
                                        local_row
                                    )

                # At 16 rows the norm covers owned_rows_vmem's spare rows too
                # (per-row; they are never sent).
                normalize(rank_mixed_vmem, ffn_norm_vmem)
                _gather_local_pair_rows(
                    rank_mixed_vmem if rank_row_wires else owned_rows_vmem.at[:rows],
                    normalized_vmem,
                    communication_workspace.send_semaphores,
                    communication_workspace.receive_semaphores,
                    communication_workspace.attention_gather_vmem,
                    owners=8,
                    semaphore=RANK_ROWS_GATHER_SEMAPHORE,
                    transpose_wires=True,
                )
            else:
                prefix_vmem[...] = jnp.where(
                    layer_index % 12 == 0,
                    attention_vmem[...],
                    prefix_vmem[...] + attention_vmem[...],
                )
                residual(
                    normalized_vmem,
                    mlp_residual_vmem,
                    layer_index // 12 + 1,
                )
                normalize(normalized_vmem, ffn_norm_vmem)

            def after_experts():
                if persist_kda_state:

                    @pl.when((layer_index % 4 != 3) & (layer_index != 92))
                    def drain_state_writes():
                        state_index = layer_index - layer_index // 4
                        state_writes = (
                            tpu.make_async_copy(
                                convolution_history_vmem,
                                convolution_output_ref.at[:, state_index],
                                auxiliary_semaphores.at[0],
                            ),
                            tpu.make_async_copy(
                                recurrent_state_vmem,
                                recurrent_output_ref.at[:, state_index],
                                auxiliary_semaphores.at[1],
                            ),
                        )
                        for copy in state_writes:
                            copy.wait()

                # The expert slots are free: queue the next layer's weights
                # (issued now if the arena has room, else by the release
                # that makes it).
                if not dense_layer:
                    pool.release("experts")
                has_next = layer_index + 1 < layers
                pl.when(has_next)(lambda: prefetch_norms(layer_index + 1))
                request_attention(layer_index + 1, predicate=has_next)

                @pl.when(has_next)
                def prefetch_next_layer_metadata():
                    prefetch_auxiliary(layer_index + 1)
                    prefetch_metadata(layer_index + 1)

                request_router(layer_index + 1, predicate=has_next)
                return

            def run_mixture(*resources):
                buffer_slot = layer_index % 2
                bias_vmem = routing_biases_vmem.at[buffer_slot]
                latent_norm_vmem = latent_norms_vmem.at[buffer_slot]
                metadata_copies = (
                    tpu.make_async_copy(
                        layer_weights["router_bias"].at[layer_index - 1],
                        bias_vmem,
                        metadata_semaphores.at[buffer_slot, 2],
                    ),
                    tpu.make_async_copy(
                        layer_weights["latent_norm"].at[layer_index - 1],
                        latent_norm_vmem,
                        metadata_semaphores.at[buffer_slot, 3],
                    ),
                )
                for copy in metadata_copies:
                    copy.wait()

                latent_output_vmem = pool_view("latent_up")
                resources = (latent_output_vmem, *resources)
                latent_output_vmem, latent_output_semaphore, expert_semaphores = (
                    resources[:3]
                )
                layer_router_vmem = arena_router(pool.acquire("router"))  # moe waits
                # The expert slots may overlap the router: its scores are
                # computed before the first expert copy starts.
                layer_expert_vmem = expert_views(
                    pool.allocate("experts", expert_pool_bytes, replaces=("router",))
                )

                def after_routing_scores():
                    pool.release("router")
                    pool.acquire("experts")

                if alias_expert_scales:
                    gate_up_vmem, gate_up_scales_vmem, down_vmem, down_scales_vmem = (
                        layer_expert_vmem
                    )
                    workspace_resources = resources[3:]
                else:
                    gate_up_vmem, down_vmem = layer_expert_vmem
                    gate_up_scales_vmem, down_scales_vmem = resources[3:5]
                    workspace_resources = resources[5:]
                steal_scoped = ()
                if steal_slots:
                    workspace_resources, steal_scoped = (
                        workspace_resources[:-4],
                        workspace_resources[-4:],
                    )
                schedule_resources = {}
                if expert_schedule:
                    *workspace_resources, schedule_smem, schedule_semaphore = (
                        workspace_resources
                    )
                    schedule_resources = dict(
                        expert_schedule_smem=schedule_smem,
                        expert_schedule_semaphore=schedule_semaphore,
                    )
                mixture_output_vmem = (
                    owned_rows_vmem if moe_token_scatter_output else mixture_vmem
                )
                moe_workspace = MixtureOfExpertsWorkspace(
                    *workspace_resources, **schedule_resources
                )
                steal = None
                if steal_slots:
                    (
                        steal_packets,
                        steal_tables,
                        *steal_semaphores,
                        steal_errors,
                    ) = steal_persistent
                    steal_ready, steal_returns, *steal_return_semaphores = steal_scoped
                    accumulators = moe_workspace.routed_outputs_vmem
                    moe_workspace = dataclasses.replace(
                        moe_workspace, routed_outputs_vmem=accumulators.at[0]
                    )
                    steal = SimpleNamespace(
                        staging=tuple(ref for ref in steal_staging),
                        packets=steal_packets,
                        packet_tables=steal_tables,
                        semaphores=tuple(steal_semaphores),
                        errors=steal_errors,
                        ready=steal_ready,
                        returns=steal_returns,
                        return_semaphores=tuple(steal_return_semaphores),
                        accumulators=accumulators,
                        tag=layer_index,
                    )
                moe_weights = MixtureOfExpertsWeights(
                    layer_weights["router"].at[layer_index - 1],
                    layer_router_vmem,
                    router_semaphores,
                    bias_vmem,
                    layer_weights["latent_down"].at[layer_index - 1],
                    layer_weights[
                        "latent_up_tp" if token_parallel_up else "latent_up"
                    ].at[layer_index - 1],
                    latent_output_vmem,
                    latent_output_semaphore,
                    latent_norm_vmem,
                    layer_weights["shared_gu"].at[layer_index - 1],
                    layer_weights["shared_down"].at[layer_index - 1],
                    layer_weights["expert_gu"].at[layer_index - 1],
                    gate_up_vmem,
                    layer_weights["expert_gus"].at[layer_index - 1],
                    gate_up_scales_vmem,
                    layer_weights["expert_down"].at[layer_index - 1],
                    down_vmem,
                    layer_weights["expert_ds"].at[layer_index - 1],
                    down_scales_vmem,
                    expert_semaphores,
                )
                # The served programs trace this layer index after the weights
                # (once the shared expert's stream argument); it stays so they
                # lower byte for byte the same.
                _ = layer_index - 1
                moe(
                    normalized_vmem,
                    mixture_output_vmem,
                    weights=moe_weights,
                    workspace=moe_workspace,
                    communication_workspace=communication_workspace,
                    epsilon=eps,
                    group_pending_expert_routes=group_pending_expert_routes,
                    after_experts=after_experts,
                    after_routing_scores=after_routing_scores,
                    token_scatter_output=moe_token_scatter_output,
                    routed_reduce_scatter=moe_routed_reduce_scatter,
                    prepare_weights_vmem=(
                        tuple(pool_view(name) for name in MOE_PREPARE_WEIGHTS)
                    ),
                    live_rows=active_rows,
                    steal=steal,
                    token_parallel_up=token_parallel_up,
                    latent_input_prefetch=(
                        latent_down_copy(layer_index) if latent_down_prefetch else None
                    ),
                    chip_fanout=(
                        None
                        if chip_rows is None
                        else lambda slot: produce_chip_rows(
                            lambda column: slot[...].reshape(2, chip_rows.block)
                        )
                    ),
                )

            def produce_chip_rows(block):
                # The chip-finished rows' producer step (layer 0's sends
                # nothing before it), q0's peer-row wait included.
                chip_rows.produce(
                    block,
                    prefix_vmem,
                    # rank_prefix_wire's rows of the whole attention output.
                    lambda columns: attention_output[:, columns][14:16],
                    wait_prefix=wait_rank_prefix_copy,
                    wait_sends=not dense_layer,
                )

            def run_dense_mlp():
                """Layer 0's dense MLP with the weights streamed through the
                pool as contiguous row blocks (``dense_slabs`` in flight): the
                gate/up projection accumulates over 1024-row K blocks of
                ``dense_gu`` (a column block would be 7168 short DMA
                segments), the down projection over 384-row blocks of
                ``dense_down``; TP32 sum with the shared-expert transport;
                output in the mixture's layout."""
                gu_ref, down_ref = dense_refs["dense_gu"], dense_refs["dense_down"]
                k_block, down_block = 1024, 384
                gu_width = gu_ref.shape[1]
                gu_blocks = hidden_size // k_block
                down_blocks = down_ref.shape[0] // down_block
                assert gu_ref.shape == (gu_blocks * k_block, gu_width)
                assert down_ref.shape == (down_blocks * down_block, hidden_size)
                assert gu_width == 2 * down_blocks * down_block
                slab_rows = (
                    max(
                        pool_alias.storage_size((k_block, gu_width), gu_ref.dtype),
                        pool_alias.storage_size(
                            (down_block, hidden_size), down_ref.dtype
                        ),
                    )
                    // 128
                )
                slabs = dense_slabs
                assert slabs * slab_rows <= projection_expert_pool_vmem.shape[0]
                total = gu_blocks + down_blocks
                slab_base = 0
                slab_base = pool.allocate("dense", slabs * slab_rows * 128) // 128
                pool.acquire("dense")

                def slab(index, shape, dtype):
                    return pool_alias.view(
                        projection_expert_pool_vmem.at[
                            pl.ds(
                                slab_base + index * slab_rows,
                                pool_alias.storage_size(shape, dtype) // 128,
                            ),
                            :,
                        ],
                        shape,
                        dtype,
                    )

                def block_copy(k):
                    s = k % slabs
                    if k < gu_blocks:
                        return tpu.make_async_copy(
                            gu_ref.at[pl.ds(k * k_block, k_block), :],
                            slab(s, (k_block, gu_width), gu_ref.dtype),
                            dense_semaphores.at[s],
                        )
                    r = k - gu_blocks
                    return tpu.make_async_copy(
                        down_ref.at[pl.ds(r * down_block, down_block), :],
                        slab(s, (down_block, hidden_size), down_ref.dtype),
                        dense_semaphores.at[s],
                    )

                for k in range(min(slabs, total)):
                    block_copy(k).start()

                def stream_blocks(projection_vmem=None, accumulator_vmem=None):
                    # Above B8 the unrolled partial sums spill; accumulate
                    # them in VMEM instead.
                    hidden_in = normalized_vmem[...]
                    projection, activation, accumulator = None, None, None
                    for k in range(total):
                        s = k % slabs
                        block_copy(k).wait()
                        if k < gu_blocks:
                            part = _dot(
                                hidden_in[:, k * k_block : (k + 1) * k_block],
                                slab(s, (k_block, gu_width), gu_ref.dtype)[...],
                            )
                            if projection_vmem is not None:
                                if k == 0:
                                    projection_vmem[...] = part
                                else:
                                    projection_vmem[...] += part
                            else:
                                projection = (
                                    part if projection is None else projection + part
                                )
                            if k == gu_blocks - 1:
                                if projection_vmem is not None:
                                    projection = projection_vmem[...]
                                # The mathematical reference rounds the projections to BF16.
                                half = gu_width // 2
                                activation = _gated_activation(
                                    projection[:, :half].astype(jnp.bfloat16),
                                    projection[:, half:].astype(jnp.bfloat16),
                                )
                                if projection_vmem is not None:
                                    projection_vmem[:, :half] = activation.astype(
                                        jnp.float32
                                    )
                        else:
                            r = k - gu_blocks
                            if projection_vmem is not None:
                                activation_block = projection_vmem[
                                    :, r * down_block : (r + 1) * down_block
                                ].astype(activation.dtype)
                            else:
                                activation_block = activation[
                                    :, r * down_block : (r + 1) * down_block
                                ]
                            part = _dot(
                                activation_block,
                                slab(s, (down_block, hidden_size), down_ref.dtype)[...],
                            )
                            if accumulator_vmem is not None:
                                if r == 0:
                                    accumulator_vmem[...] = part
                                else:
                                    accumulator_vmem[...] += part
                            else:
                                accumulator = (
                                    part if accumulator is None else accumulator + part
                                )
                        if k + slabs < total:
                            block_copy(k + slabs).start()
                    return accumulator

                if batch_size <= 8:
                    accumulator = stream_blocks()
                else:
                    accumulator = pl.run_scoped(
                        lambda projection_vmem, accumulator_vmem: (
                            stream_blocks(projection_vmem, accumulator_vmem),
                            accumulator_vmem[...],
                        )[1],
                        tpu.VMEM((batch_size, gu_width), jnp.float32),
                        tpu.VMEM((batch_size, hidden_size), jnp.float32),
                    )
                # The pool is free again: stage layer 1 while the sum travels.
                pool.release("dense")
                after_experts()

                def reduce_half(first):
                    if first:
                        # Both halves reuse the transport buffers; a peer may
                        # still be decoding the first half.
                        collectives32.barrier()
                    return _all_reduce_rows(
                        accumulator[first : first + 8],
                        communication_workspace.shared_local_reduction_vmem,
                        communication_workspace.shared_host_reduction_vmem,
                        communication_workspace.send_semaphores,
                        communication_workspace.receive_semaphores,
                    )

                if batch_size == 8 and moe_token_scatter_output and owned_rows == 2:
                    # Only the pair's
                    # rows are summed and kept (the same bits).
                    owned_rows_vmem[...] = _pair_reduce_rows(
                        accumulator,
                        communication_workspace.shared_local_reduction_vmem,
                        communication_workspace.shared_host_reduction_vmem,
                        communication_workspace.send_semaphores,
                        communication_workspace.receive_semaphores,
                    ).astype(jnp.bfloat16)
                else:
                    reduced = (
                        jnp.concatenate(
                            [reduce_half(first) for first in range(0, batch_size, 8)],
                            axis=0,
                        )
                        if batch_size > 8
                        else _all_reduce_rows(
                            accumulator,
                            communication_workspace.shared_local_reduction_vmem,
                            communication_workspace.shared_host_reduction_vmem,
                            communication_workspace.send_semaphores,
                            communication_workspace.receive_semaphores,
                        )
                    )
                    if moe_token_scatter_output:
                        rank = jax.lax.axis_index("tp")
                        pair = (rank % 8) // (8 // sp_owners)
                        for owner_pair in range(sp_owners):

                            @pl.when(pair == owner_pair)
                            def store_owned_dense_rows():
                                owned_rows_vmem[...] = reduced[
                                    owner_pair * owned_rows : (owner_pair + 1)
                                    * owned_rows
                                ].astype(jnp.bfloat16)
                    else:
                        mixture_vmem[...] = reduced.astype(jnp.bfloat16)

            if dense_layer:
                if "dense" not in DEBUG_SKIP:
                    run_dense_mlp()
            else:
                if "moe" not in DEBUG_SKIP:
                    pl.run_scoped(run_mixture, *moe_scoped_scratch)
            if chip_rows is not None:
                if dense_layer:
                    # Layer 0's producer step (the MoE's ran in its tail).
                    produce_chip_rows(
                        lambda column: owned_rows_vmem[
                            :, pl.ds(column, chip_rows.block)
                        ]
                    )
                # The next layer's head (the epilogue) finishes and captures
                # these rows.
                return
            finish_layer(capture_aux_hidden)

        def finish_layer(capture_aux_hidden):
            """A layer's last code (q0, then the aux capture), at its end."""
            if attention_token_scatter:
                rank = jax.lax.axis_index("tp")
                pair = (rank % 8) // (8 // sp_owners)
                owned_prefix_vmem = owned_rows_vmem
                scattered_mixture = (
                    owned_rows_vmem[...] if moe_token_scatter_output else None
                )
                if attention_rank_rows:
                    # The pair peer's updated prefix rows (sent in q9).
                    wait_rank_prefix_copy()
                for owner_pair in owner_indices(pair):

                    @owner_when(pair, owner_pair)
                    def finish_owned_rows():
                        row_offset = owner_pair * owned_rows
                        row_slice = pl.ds(owner_start(row_offset), owned_rows)
                        prefix_rows = prefix_vmem[row_slice]
                        finished_prefix = (
                            prefix_rows
                            + (
                                scattered_mixture
                                if moe_token_scatter_output
                                else mixture_vmem[row_slice]
                            )
                        ).astype(jnp.bfloat16)
                        owned_prefix_vmem[:, : hidden_size // 2] = finished_prefix[
                            :, : hidden_size // 2
                        ]
                        owned_prefix_vmem[:, hidden_size // 2 :] = finished_prefix[
                            :, hidden_size // 2 :
                        ]

                for owner_pair in owner_indices(pair):

                    @owner_when(pair, owner_pair)
                    def store_owned_prefix_rows():
                        row_offset = owner_pair * owned_rows
                        row_slice = pl.ds(owner_start(row_offset), owned_rows)
                        prefix_vmem[row_slice] = owned_prefix_vmem[...]
            else:
                prefix_vmem[...] += mixture_vmem[...]
            if capture_aux_hidden is not None:
                capture_aux_hidden(gather_owned_rows=sequence_parallel_pre_attention)

        layer(jnp.int32(0), dense_layer=True)
        pool.loop(1, layers)(layer)

        if sequence_parallel_pre_attention:
            final_weight_copies = (
                tpu.make_async_copy(
                    output_residual_ref,
                    attention_residual_vmem,
                    norm_semaphores.at[0],
                ),
                tpu.make_async_copy(
                    final_normalization_ref,
                    attention_norm_vmem,
                    norm_semaphores.at[2],
                ),
            )
            for copy in final_weight_copies:
                copy.start()
            for copy in final_weight_copies:
                copy.wait()

            rank = jax.lax.axis_index("tp")
            pair = (rank % 8) // (8 // sp_owners)
            final_block_count = (layers - 1) // 12 + 1

            def finish_owned_decoder_rows(owner_pair):
                row_offset = owner_pair * owned_rows
                row_slice = pl.ds(owner_start(row_offset), owned_rows)

                def mix_row(local_row):
                    global_row = row_offset + local_row
                    values = jnp.concatenate(
                        (
                            block_rows(
                                owner_block_row(global_row, local_row),
                                final_block_count,
                            ),
                            owner_prefix_row(global_row, row_slice, local_row),
                        ),
                        axis=0,
                    ).astype(jnp.float32)
                    scores = jnp.sum(values * attention_residual_vmem[0], axis=1)
                    scores *= jax.lax.rsqrt(jnp.mean(values * values, axis=1) + eps)
                    return jnp.sum(
                        jax.nn.softmax(scores)[:, None] * values,
                        axis=0,
                        keepdims=True,
                    ).astype(jnp.bfloat16)

                store_mixed_rows(mix_row, owned_rows_vmem)

            if chip_rows is not None:
                # The last layer's rows: the finishing step with the final
                # mixture and norm; then the last sends.
                chip_rows.finish(
                    prefix_vmem,
                    normalized_vmem,
                    owned_rows_vmem,
                    finish_pair=finish_owned_decoder_rows,
                    normalize=lambda rows: normalize(rows, attention_norm_vmem),
                )
                chip_rows.gather(prefix_vmem, normalized_vmem)
                chip_rows.wait_sends()
                chip_rows.drain(normalized_vmem)
            else:
                for owner_pair in owner_indices(pair):
                    owner_when(pair, owner_pair)(
                        functools.partial(finish_owned_decoder_rows, owner_pair)
                    )
                normalize(owned_rows_vmem, attention_norm_vmem)
                _gather_local_pair_rows(
                    owned_rows_vmem,
                    normalized_vmem,
                    communication_workspace.send_semaphores,
                    communication_workspace.receive_semaphores,
                    communication_workspace.shared_local_reduction_vmem,
                    owners=sp_owners,
                    cross_cores=crossed_pair_gathers,
                )

            def store_output(semaphore):
                copy = tpu.make_async_copy(normalized_vmem, output_ref, semaphore)
                copy.start()
                copy.wait()

            pl.run_scoped(store_output, tpu.SemaphoreType.DMA)
            blocks_output_ref[...] = jnp.zeros(blocks_output_ref.shape, jnp.uint8)
        else:

            def store_output(semaphore):
                copy = tpu.make_async_copy(prefix_vmem, output_ref, semaphore)
                copy.start()
                copy.wait()

            pl.run_scoped(store_output, tpu.SemaphoreType.DMA)
            blocks_output_ref[...] = blocks_vmem[...].astype(jnp.bfloat16)

    args = (
        prefix,
        embedding,
        *(weights[name] for name in layer_names + EPILOGUE + dense_names),
        *states,
        *(index_pools if dsa else ()),
    )
    state_row_scalar = (
        jnp.asarray(state_row, jnp.int32).reshape(1)
        if select_state_row
        else jnp.zeros((1,), jnp.int32)
    )
    # (With state_slots the inputs are the whole slot arrays; the updated
    # states are per row.)
    state_output_shapes = (
        jax.ShapeDtypeStruct((batch_size, *states[0].shape[1:]), states[0].dtype),
        jax.ShapeDtypeStruct((batch_size, *states[1].shape[1:]), states[1].dtype),
        jax.ShapeDtypeStruct(
            (batch_size, MLA_LAYERS, cache_handoff_head_count, 256), jnp.bfloat16
        ),
        jax.ShapeDtypeStruct(
            (batch_size, MLA_LAYERS, cache_handoff_head_count, 128), jnp.bfloat16
        ),
    )
    output_shapes = (
        shape(prefix),
        (
            jax.ShapeDtypeStruct((8, 128), jnp.uint8)
            if sequence_parallel_pre_attention
            else jax.ShapeDtypeStruct((batch_size, 8, hidden_size), jnp.bfloat16)
        ),
        *state_output_shapes,
        jax.ShapeDtypeStruct(
            (max(1, len(aux_hidden_layers)), batch_size, hidden_size), jnp.bfloat16
        ),
        *(
            (
                # Each row's new index-key record per MLA layer (the commit's),
                # and the selection's keys scratch (unused by the caller).
                jax.ShapeDtypeStruct(
                    (batch_size, MLA_LAYERS, *dsa_decode.RECORD_SHAPE), jnp.int32
                ),
                jax.ShapeDtypeStruct(
                    (batch_size, dsa_key_rows, dsa_dcp.LANES), jnp.int32
                ),
            )
            if dsa
            else ()
        ),
        # The rows' next window centres.
        *(
            (jax.ShapeDtypeStruct((MLA_LAYERS * batch_size,), jnp.int32),)
            if seeded
            else ()
        ),
        # The steal's staging slots (scratch; unused by the caller).
        *(
            jax.ShapeDtypeStruct(
                (steal_slots, *local_weights[name].shape[1:]),
                local_weights[name].dtype,
            )
            for name in (steal_families if steal_slots else ())
        ),
    )
    pooled_expert_names = (
        ("expert_gu", "expert_gus", "expert_down", "expert_ds")
        if alias_expert_scales
        else ("expert_gu", "expert_down")
    )
    expert_pool_bytes = sum(
        pool_alias.storage_size(
            (4, *local_weights[name].shape[1:]), local_weights[name].dtype
        )
        for name in pooled_expert_names
    )
    # Above B64 three slabs keep the arena at the expert slots' size (VMEM).
    dense_slabs = 4 if batch_size <= 64 else 3
    dense_slab_bytes = max(
        pool_alias.storage_size(
            (1024, weights["dense_gu"].shape[1]), weights["dense_gu"].dtype
        ),
        pool_alias.storage_size((384, hidden_size), weights["dense_down"].dtype),
    )
    pool_layout = _pool_layout(
        pool_weights,
        alias_expert_scales=alias_expert_scales,
        pooled=True,
        dense_bytes=dense_slabs * dense_slab_bytes,
    )
    # The late shared down projection reads its pooled weight after
    # latent-up starts loading into region B.
    pool_bytes = pool_layout["pool_bytes"]
    assert pool_bytes >= expert_pool_bytes and pool_bytes % 128 == 0
    scratch = (
        tpu.VMEM(
            prefix.shape,
            jnp.bfloat16,
        ),
        # Residual snapshots are exact BF16 values. Up to B8: FP32
        # [batch, 8, hidden], no unpack per mix (a two-row allocation for the
        # owned rows miscompiles across loop iterations). Above B8 or with DP
        # row ownership: BF16, two rows per native (16, 128) tile.
        tpu.VMEM(
            (-(-block_rows_held // 2), 16, hidden_size)
            if blocks_block_major
            else (batch_size, 8, hidden_size),
            jnp.bfloat16 if blocks_block_major else jnp.float32,
        ),
        tpu.VMEM(prefix.shape, jnp.bfloat16),
        *(
            (tpu.VMEM((16, 128), jnp.bfloat16), tpu.VMEM((16, 128), jnp.bfloat16))
            if compact_outputs
            else (
                tpu.VMEM(prefix.shape, jnp.bfloat16),
                tpu.VMEM(prefix.shape, jnp.bfloat16),
            )
        ),
        *(tpu.VMEM((1, hidden_size), weights[name].dtype) for name in NORMS),
        # With the router in the arena this persistent slot is a stub.
        tpu.VMEM((8, 128), jnp.bfloat16),
        tpu.SemaphoreType.DMA((2,)),
        tpu.VMEM((pool_bytes // 128, 128), jnp.uint8),
        tpu.SemaphoreType.DMA((6,)),
        tpu.SemaphoreType.DMA((4,)),
        *(
            tpu.VMEM(local_weights[name].shape, local_weights[name].dtype)
            for name in KDA[4:]
        ),
        *(
            (
                tpu.VMEM((batch_size, *states[0].shape[2:]), states[0].dtype),
                tpu.VMEM((batch_size, *states[1].shape[2:]), states[1].dtype),
            )
            if persist_kda_state
            else (
                tpu.VMEM((1,), jnp.uint8),
                tpu.VMEM((1,), jnp.uint8),
            )
        ),
        # KDA auxiliary copies: the small weights (0-3) and the persisted
        # states (4, 5).
        tpu.SemaphoreType.DMA((6,)),
        *(
            tpu.VMEM((2, *local_weights[name].shape), local_weights[name].dtype)
            for name in ("m_qnorm", "m_knorm", "router_bias", "latent_norm")
        ),
        # MLA norms (0, 1), router bias (2), latent norm (3), then the
        # prefetched latent-down copy.
        tpu.SemaphoreType.DMA((2, 4 + int(latent_down_prefetch))),
        tpu.VMEM(
            (owned_rows, hidden_size) if attention_token_scatter else (1,),
            jnp.bfloat16,
        ),
        tpu.SemaphoreType.DMA((1,)),
        tpu.SemaphoreType.DMA((4,)),
        tpu.SemaphoreType.DMA((STREAM_SEMAPHORES,)),
        # DCP: buffers group peers' remote copies land in.
        *mla_dcp.persistent_scratch(
            batch_size,
            cache_dtype=states[2].dtype,
            sequence_rows=sequence_rows,
        ),
        *(dsa_decode.persistent_scratch(batch_size) if dsa else ()),
        # The steal's packets and semaphores the sibling signals (it may run
        # ahead into the next layer's MoE).
        *(expert_steal.scratch_shapes(steal_slots) if steal_slots else ()),
        *communication_scratch(batch_size)[:-1],
        tpu.VMEM((batch_size, 4096), jnp.bfloat16),
        *projection_staging_scratch(batch_size),
        *routed_send_scratch(batch_size),
        # Four 7168-element BF16 wires, padded to 64 BF16 transport rows.
        # Private storage (see B4_ATTENTION_GATHER). Rank rows at 8 rows: the
        # eight-rank MoE input gather's one-row wires, also private.
        *(
            (tpu.VMEM((4, 32, 128), jnp.float32),)
            if b4_attention_gather
            else (tpu.VMEM((8, 32, 128), jnp.float32),)
            if rank_row_wires
            else ()
        ),
        # Diagnostic: vmem_pad_kb reserves unused VMEM to probe headroom.
    )
    scratch_names = (
        "prefix",
        "blocks",
        "normalized",
        "attention",
        "mixture",
        *NORMS,
        "router",
        "router_semaphores",
        "projection_expert_pool",
        "pool_semaphores",
        "norm_semaphores",
        *KDA[4:],
        "kda_history",
        "kda_state",
        "auxiliary_semaphores",
        "m_qnorm",
        "m_knorm",
        "router_bias",
        "latent_norm",
        "metadata_semaphores",
        "owned_rows",
        "aux_semaphore",
        "dense_semaphores",
        "stream_semaphores",
        *mla_dcp.PERSISTENT_NAMES,
        *(dsa_decode.PERSISTENT_NAMES if dsa else ()),
        *(STEAL_PERSISTENT_NAMES if steal_slots else ()),
        "shared_local_reduction",
        "expert_local_reduction",
        "shared_host_reduction",
        "expert_host_reduction",
        "attention_features",
        "attention_output",
        "send_semaphores",
        "receive_semaphores",
        "reduction_phase",
        "latent_gather",
        *(("projection_staging", "routed_send") if batch_size > 32 else ()),
        *(("attention_gather",) if b4_attention_gather or rank_row_wires else ()),
        "headroom_pad",
    )
    persistent = [
        ("output window 1", tpu.VMEM(output_shapes[1].shape, output_shapes[1].dtype)),
        *zip(scratch_names, scratch),
        *tail_scratch,
    ]
    projection_reduction = (
        "output-projection reduction",
        tpu.VMEM((batch_size, 3584 if batch_size > 32 else 8192), jnp.float32),
    )
    regions = {
        "MLA": (
            [
                (
                    "new-key handoff",
                    tpu.VMEM((batch_size, cache_handoff_head_count, 256), jnp.bfloat16),
                ),
                (
                    "new-value handoff",
                    tpu.VMEM((batch_size, cache_handoff_head_count, 128), jnp.bfloat16),
                ),
                *zip(
                    (
                        "key cache tiles",
                        "value cache tiles",
                        "cache semaphores",
                        "query",
                        "output gate values",
                        "new key",
                        "new value",
                        "softmax maximum",
                        "softmax denominator",
                        "accumulator",
                        *mla_dcp.SCOPED_NAMES,
                        *(f"dsa {name}" for name in dsa_scoped),
                    ),
                    mla_scoped_scratch,
                    strict=True,
                ),
            ],
            [
                [projection_reduction],
                [("new-row hand-out semaphores", tpu.SemaphoreType.DMA((2,)))],
            ],
        ),
        "KDA": (
            []
            if persist_kda_state
            else [
                (
                    "kda history chunks",
                    tpu.VMEM((3, kda_row_chunk, *states[0].shape[2:]), states[0].dtype),
                ),
                (
                    "kda state chunks",
                    tpu.VMEM((3, kda_row_chunk, *states[1].shape[2:]), states[1].dtype),
                ),
            ]
            if stream_kda_state
            else [
                (
                    "kda history",
                    tpu.VMEM((batch_size, *states[0].shape[2:]), states[0].dtype),
                ),
                (
                    "kda state",
                    tpu.VMEM((batch_size, *states[1].shape[2:]), states[1].dtype),
                ),
            ],
            [
                [
                    projection_reduction,
                    *(
                        (
                            (
                                "chunked attended",
                                tpu.VMEM((batch_size, 3, 128), jnp.float32),
                            ),
                        )
                        if batch_size > 8
                        else ()
                    ),
                ]
            ],
        ),
        "MoE": (
            list(
                zip(
                    (
                        "latent-up semaphore",
                        "expert semaphores",
                        *(
                            ()
                            if alias_expert_scales
                            else ("gate/up scale slots", "down scale slots")
                        ),
                        "selected experts",
                        "selected probabilities",
                        "local route counts",
                        "probability totals",
                        "routing scores",
                        "shared outputs",
                        "routed outputs",
                        "gate/up accumulator",
                        "down accumulator",
                        "processed routes",
                        "compact source 1",
                        "compact source 2",
                        "shared send semaphores",
                        "shared receive semaphores",
                        "output transport",
                        "output send semaphores",
                        "output receive semaphores",
                        "latent send semaphores",
                        "latent receive semaphores",
                        *(
                            ("expert schedule", "expert schedule semaphore")
                            if expert_schedule
                            else ()
                        ),
                        *(
                            (
                                "steal ready",
                                "steal returns",
                                "steal return send",
                                "steal return receive",
                            )
                            if steal_slots
                            else ()
                        ),
                    ),
                    moe_scoped_scratch,
                    strict=True,
                )
            ),
            [],
        ),
    }
    if batch_size > 8:
        regions["dense layer 0"] = (
            [
                (
                    "gate/up accumulator",
                    tpu.VMEM((batch_size, weights["dense_gu"].shape[1]), jnp.float32),
                ),
                ("down accumulator", tpu.VMEM((batch_size, hidden_size), jnp.float32)),
            ],
            [],
        )
    vmem_report, vmem_peak = _vmem_budget(persistent, regions)
    if vmem_peak + VMEM_SPILL_RESERVE_BYTES > VMEM_LIMIT_BYTES:
        import warnings

        warnings.warn(
            f"The decoder's VMEM plan leaves less than the spill reserve:\n{vmem_report}",
            stacklevel=2,
        )
    outputs = pl.pallas_call(
        body,
        name="kimi_decoder_stack",
        out_shape=output_shapes,
        input_output_aliases={},
        grid_spec=tpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3
            + int(slot_reads)
            + int(live_rows is not None)
            + int(seeded),
            in_specs=[pl.BlockSpec(memory_space=tpu.HBM) for _ in range(len(args))],
            out_specs=[
                pl.BlockSpec(memory_space=tpu.HBM),
                pl.BlockSpec(memory_space=tpu.VMEM),
                *(pl.BlockSpec(memory_space=tpu.HBM) for _ in range(7 if dsa else 5)),
                *((pl.BlockSpec(memory_space=tpu.SMEM),) if seeded else ()),
                *(
                    pl.BlockSpec(memory_space=tpu.HBM)
                    for _ in range(len(steal_families) if steal_slots else 0)
                ),
            ],
            scratch_shapes=(*scratch, *(spec for _, spec in tail_scratch)),
        ),
        compiler_params=tpu.CompilerParams(
            collective_id=21,
            vmem_limit_bytes=64 * 1024**2,
            disable_bounds_checks=True,
            shape_invariant_numerics=True,
        ),
    )(
        positions,
        state_row_scalar,
        jnp.asarray(block_tables, jnp.int32).reshape(-1),
        *(
            (jnp.asarray(state_slots, jnp.int32).reshape(batch_size),)
            if slot_reads
            else ()
        ),
        *(
            (jnp.asarray(live_rows, jnp.int32).reshape(batch_size),)
            if live_rows is not None
            else ()
        ),
        *(
            (jnp.asarray(dsa_centres, jnp.int32).reshape(MLA_LAYERS * batch_size),)
            if seeded
            else ()
        ),
        *args,
    )
    if steal_slots:
        outputs = outputs[: len(outputs) - len(steal_families)]
    return outputs


def decode_local(
    weights,
    states,
    tokens: TensorLike,  # [batch_size]
    positions: TensorLike,  # [batch_size]
    *,
    batch_size: int,
    layers: int = 93,
    eps: float = 1e-5,
    residual_reduction_order: Literal["reference", "row", "relaxed"] = "reference",
    mla_cache_batch_tile_size: int | None = None,
    alias_expert_scales: bool = False,
    attention_token_scatter: bool = False,
    moe_routed_reduce_scatter: bool = False,
    moe_token_scatter_output: bool = False,
    sequence_parallel_pre_attention: bool = False,
    gate_first_kda_projection: bool | None = None,
    batched_decoder_boundaries: bool | None = None,
    sequence_rows: int = 1,
    aux_hidden_layers: tuple[int, ...] = (),
    state_row=None,
    block_tables=None,
    dcp_pool_map: tuple[int, ...] | None = None,
    dcp_owner_table: tuple[int, ...] | None = None,
    state_slots=None,
    live_rows=None,
    index_pools=None,
    dsa_topk: int = 2048,
    dsa_centres=None,
):
    """Decode one native batch tile with local TP32 weights and caches.

    ``states`` is ``(conv, recurrent, *pools)`` over vLLM's unified-pool
    tensors ``[blocks, 128, 2, 640]`` (read in place, never written here),
    MLA layer ``m`` in ``pools[dcp_pool_map[m]]``, ``block_tables`` (``[batch_size,
    pages]`` int32) the rows' tables, ``dcp_owner_table`` (mesh position ->
    page owner index, e.g. vLLM TP rank) which pages each rank holds. The
    returned states are ``(conv, recurrent, new_keys, new_values)``: each
    row's new latent for every MLA layer (``[batch, 24, H, 256]`` / ``[batch,
    24, H, 128]``), for ``paged.commit_latent_rows`` to commit.

    Layer zero (its KDA and dense MLP) runs inside the fused stack after the
    XLA embedding gather. ``state_row`` (int32 scalar, requires
    ``sequence_rows == batch_size``) names the row of the KDA input states
    to start the sequence from, replacing a pre-selected state copy.

    ``sequence_rows`` groups consecutive rows into one sequence of consecutive
    tokens (speculative verification): KDA and MLA states lead with rows and
    sequences respectively, every row's KDA post-state is returned, and MLA
    pools receive all rows. ``aux_hidden_layers`` additionally returns the
    residual stream entering those layers as ``[len, batch, hidden]``.
    """
    gate_first_kda_projection = True
    if batched_decoder_boundaries is None:
        # The embedding gather, the dense MLP and (sequence-parallel) lm_head
        # run on the whole tile instead of row by row; the collectives then
        # carry batch-sized payloads, so the results differ from the per-row
        # path at the ULP level.
        batched_decoder_boundaries = batch_size in SCATTER_BATCHES
    aux_hidden_layers = tuple(aux_hidden_layers)

    rank = jax.lax.axis_index("tp")

    # Each rank reads its rows from its whole table: the owners' bits
    # (see local_embedding).
    embedding = token_kernels.local_embedding(tokens, weights["embedding_full"])
    # Layer zero runs inside the fused stack and starts from the embedding.
    prefix = embedding
    convolution_states, recurrent_states = states[:2]
    cache_states = tuple(states[2:])
    (
        prefix,
        blocks,
        convolution_states,
        recurrent_states,
        new_keys,
        new_values,
        aux_hidden,
        *dsa_outputs,
    ) = stack(
        prefix,
        embedding,
        weights,
        (
            convolution_states,
            recurrent_states,
            *cache_states,
        ),
        positions,
        batch_size=batch_size,
        layers=layers,
        eps=eps,
        residual_reduction_order=residual_reduction_order,
        mla_cache_batch_tile_size=mla_cache_batch_tile_size,
        alias_expert_scales=alias_expert_scales,
        attention_token_scatter=attention_token_scatter,
        moe_token_scatter_output=moe_token_scatter_output,
        moe_routed_reduce_scatter=moe_routed_reduce_scatter,
        sequence_parallel_pre_attention=sequence_parallel_pre_attention,
        gate_first_kda_projection=gate_first_kda_projection,
        sequence_rows=sequence_rows,
        aux_hidden_layers=aux_hidden_layers,
        state_row=state_row,
        block_tables=block_tables,
        dcp_pool_map=dcp_pool_map,
        dcp_owner_table=dcp_owner_table,
        state_slots=state_slots,
        live_rows=live_rows,
        index_pools=index_pools,
        dsa_topk=dsa_topk,
        dsa_centres=dsa_centres,
    )

    if sequence_parallel_pre_attention and batched_decoder_boundaries:
        logits = jnp.dot(prefix, weights["lm_head"], preferred_element_type=jnp.float32)
    else:
        active_block_count = (layers - 1) // 12 + 1

        def finish_decoder(_, inputs):
            prefix_row, block_rows = inputs
            hidden_row = kimi.attention_residual(
                prefix_row,
                block_rows[:active_block_count],
                weights["output_res"][0],
                eps,
            )[None]
            hidden_row = kimi.rms(hidden_row, weights["final_norm"], eps)
            logits_row = jnp.dot(
                hidden_row,
                weights["lm_head"],
                preferred_element_type=jnp.float32,
            )
            return (), logits_row[0]

        _, logits = jax.lax.scan(finish_decoder, (), (prefix, blocks))
    new_states = (
        convolution_states,
        recurrent_states,
        new_keys,
        new_values,
        # Kimi-K3.1: each row's new index-key records [batch, 24, 2, 128]
        # (with dsa_centres, then the rows' next window centres [24 * batch]).
        *dsa_outputs[:1],
        *dsa_outputs[2:3],
    )
    if aux_hidden_layers:
        return logits[None], aux_hidden, new_states
    return logits[None], new_states
