# Adapted from vllm-project/vllm-torchtpu (Apache-2.0), commit 6055553101.
# Source: src/vllm_torchtpu/kernels/fused_moe/v3/layer.py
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
"""The fused expert-parallel MoE layer, per shard.

shard_moe_fn builds and caches the programs for one layer shape and returns
the per-shard body (_shard_step) for a caller already inside a shard_map
over the expert-parallel axis (Muse's SP prefill, prefill/spep).

The body takes the caller's routing and e4m3 token rows. XLA all-gathers
the rows and the routing messages (with the sender-sorted pair lists), the
shard-tables kernel builds the routing tables, the pair lists fill the row
tables, the FFN kernel computes the expert outputs and pushes them to their
destination shards, and a sparse-core gather returns every pair's row.
"""

import math

import jax.numpy as jnp
from jax import lax

from . import device, ffn, layout
from . import routing_tables as tables
from . import routing_tables_kernel as tables_kernel
from . import row_gather_kernel as gather
from . import srclist_kernel, transport, vmem
from .config import (
    GATHER_BLOCK_ROWS_DEFAULT,
    MESSAGE_TOKENS_PER_TILE,
    TABLES_BLOCKS_PER_STEP_MAX,
    Config,
)
from .ffn_kernel import ffn_kernel
from .formats import WEIGHT_BLOCK_DEFAULT, WeightFormat, weight_form
from .layout import (
    LANES,
    MIB,
    ROW_BLOCK,
    SUBLANES,
    align_up,
    scale_table_rows,
)
from .rowquant import FP8


def _routing_from_caller(
    indices, *, num_experts, message_tokens, message_rows, pair_rows
):
    """A caller's routing as the routing message's index half
    ([message_rows, LANES] int32, slot-major). An index outside the expert
    range, and every padding token, routes nowhere: index num_experts (the
    tables allocate it no routed row, and its pair row reads arrival row 0,
    so the caller gives it weight zero)."""
    tokens, top_k = indices.shape
    indices = indices.astype(jnp.int32)
    routes = jnp.logical_and(indices >= 0, indices < num_experts)
    indices = jnp.where(routes, indices, jnp.int32(num_experts))
    if message_tokens > tokens:
        pad = ((0, message_tokens - tokens), (0, 0))
        indices = jnp.pad(indices, pad, constant_values=num_experts)
    index_rows = top_k * message_tokens // LANES
    message = indices.T.reshape(index_rows, LANES)
    parts = [message]
    if pair_rows > index_rows:
        parts.append(jnp.full((pair_rows - index_rows, LANES), num_experts, jnp.int32))
    if message_rows > pair_rows:
        parts.append(jnp.zeros((message_rows - pair_rows, LANES), jnp.int32))
    return jnp.concatenate(parts, axis=0)


def stream_blocks_for(inter, activation_block, weight_block=None):
    """The column-block widths a streamed expert may take, widest first:
    divisors of inter that are whole numbers of activation blocks, below
    the whole width. With block-scaled weights a block also covers a whole
    number of SUBLANES weight blocks: a streamed block's scale rows are
    copied as one slice of the [experts, blocks, columns] scale table, and
    a slice along its sublane-tiled block axis has to be whole tiles."""
    unit = activation_block
    if weight_block:
        unit = math.lcm(unit, weight_block * SUBLANES)
    return [b for b in range(inter - unit, 0, -unit) if inter % b == 0]


def expert_buffers_that_fit(
    experts_per_shard,
    tile_rows,
    hidden,
    inter,
    *,
    config,
    weight_format,
    weight_block,
    activation_block,
    result_rows,
    token_block=0,
):
    """(weight_slots, weight_prefetch, stream_block, stream_rows): the
    streamed expert buffers the kernel is built with. The expert streams in
    column blocks (config.stream_block, or the widest that fits), then the
    most slots up to config.weight_slots, then the most rows per group down
    from config.stream_rows, whose VMEM estimate fits the chip's budget; the
    prefetch depth is clipped under the slot count. Nothing fitting returns
    (..., 0, 0) and the caller refuses."""
    limit = device.vmem_limit(config.vmem_fraction)
    result_dtype = jnp.bfloat16 if result_rows == "bf16" else FP8
    form = weight_form(weight_format)

    def needed(slots, block, rows):
        return vmem.estimate_bytes(
            experts_per_shard,
            tile_rows,
            hidden,
            inter,
            weight_slots=slots,
            result_slots=config.result_slots,
            weight_format=weight_format,
            weight_block=weight_block,
            has_w1_bias=False,
            has_w2_bias=False,
            no_gate=False,
            activation_block=activation_block,
            result_dtype=result_dtype,
            stream_block=block,
            stream_rows=rows,
            token_block=token_block,
            intermediate="fp8",
            token_dtype=FP8,
        )

    def group_rows():
        rows = config.stream_rows
        while rows >= tile_rows:
            yield rows
            rows //= 2

    blocks = (
        [config.stream_block]
        if config.stream_block
        else stream_blocks_for(
            inter, activation_block, weight_block if form.block_scaled else None
        )
    )
    for block in blocks:
        for slots in range(config.weight_slots, 1, -1):
            for rows in group_rows():
                if needed(slots, block, rows) <= limit:
                    return (slots, min(config.weight_prefetch, slots - 1), block, rows)
    return config.weight_slots, config.weight_prefetch, 0, 0


def pallas_token_multiple(num_shards):
    """The row count per shard the FFN kernel takes: whole ROW_BLOCK-row
    blocks. A shard with fewer tokens is padded up to it with zero rows that
    route nowhere. The routing message pads the tokens further to
    message_token_multiple, and the routed pairs are padded on their own
    (pallas_pair_multiple), so neither the tables kernels' step nor the
    gather's block bounds the rows."""
    del num_shards
    return ROW_BLOCK


def message_token_multiple(tokens_per_tile=MESSAGE_TOKENS_PER_TILE):
    """The tokens per shard the routing message carries: each top-k slot's
    pair words as whole 128-lane rows, in whole tiles of `tokens_per_tile`
    tokens; the padding tokens route nowhere."""
    return math.lcm(LANES, tokens_per_tile)


# The tables steps the automatic choice considers: powers of two down
# from TABLES_BLOCKS_PER_STEP_MAX.
TABLES_STEP_CANDIDATES = tuple(
    2**i for i in range(TABLES_BLOCKS_PER_STEP_MAX.bit_length() - 1, -1, -1)
)


def pallas_pair_multiple(
    blocks_per_step=tables_kernel.BLOCKS_PER_STEP,
    gather_block_rows=GATHER_BLOCK_ROWS_DEFAULT,
):
    """The routed pairs per shard the tables kernels and the gather take: a
    whole number of tables steps and of the gather's subcore blocks. The
    pair list is padded up to it with pairs that route nowhere."""
    return math.lcm(
        tables_kernel.step_pairs_multiple(blocks_per_step),
        gather.gather_rows_multiple(gather_block_rows),
    )


def pallas_geometry(
    tokens_per_shard,
    top_k,
    num_shards,
    blocks_per_step,
    *,
    tokens_per_tile=MESSAGE_TOKENS_PER_TILE,
    gather_block_rows=GATHER_BLOCK_ROWS_DEFAULT,
):
    """(rows per shard, message tokens per shard, pair words per shard) the
    layer's programs run at for a call: the rows padded to their
    multiple, the message tokens to message_token_multiple, then the pairs
    to theirs."""
    rows = align_up(tokens_per_shard, pallas_token_multiple(num_shards))
    message_tokens = align_up(rows, message_token_multiple(tokens_per_tile))
    pairs = align_up(
        message_tokens * top_k, pallas_pair_multiple(blocks_per_step, gather_block_rows)
    )
    return rows, message_tokens, pairs


def tables_blocks_per_step_for(tokens_per_shard, top_k, num_shards, config):
    """The tables kernels' blocks per step for one call: the configured
    count, or, at 0, the largest count up to TABLES_BLOCKS_PER_STEP_MAX
    whose pair padding is no larger than the smallest count's."""
    if config.tables_blocks_per_step:
        return config.tables_blocks_per_step
    counts = list(TABLES_STEP_CANDIDATES)
    padded = {
        c: pallas_geometry(
            tokens_per_shard,
            top_k,
            num_shards,
            c,
            gather_block_rows=config.gather_block_rows,
        )[2]
        for c in counts
    }
    least = min(padded.values())
    return max(c for c in counts if padded[c] == least)


def _shard_step(
    x,
    row_scales,
    routing_indices,
    w1,
    w2,
    w1_scales,
    w2_scales,
    *,
    run_kernel,
    axis,
    top_k,
    num_experts,
    num_shards,
    tokens_per_shard,
    hidden,
    routing_block,
    routed_rows_per_shard,
    experts_per_shard,
    arrival_rows,
    blocks_per_step,
    token_block,
    config,
    shard_index,
):
    """One shard: every (token, slot) pair's unweighted expert row,
    slot-major [top_k * tokens, lane blocks / 2, LANES] int32 words (a bf16
    sublane pair a word), for a caller that sums the slots itself (Muse's
    post-expert norm).

    x arrives e4m3 with one scale per row (row_scales [tokens, 1] f32) and
    is all-gathered as it is, with the routing messages. The sender-sorted
    pair lists (srclist_kernel) travel in the messages; the shard-tables
    kernel builds the routing tables and the pair lists fill the row tables.
    The FFN kernel computes the expert outputs and pushes them to their
    destination shards, where a sparse-core gather returns the pair rows.
    `config` supplies the programs' geometry; `token_block` is the token
    rows' rounding block (their scale planes)."""
    real_tokens = tokens_per_shard
    n_scales = transport.scale_planes(hidden, token_block)
    if n_scales != 1:
        raise ValueError("the pair lists carry one scale per token row")
    tokens_per_shard, message_tokens, pairs_per_shard = pallas_geometry(
        real_tokens,
        top_k,
        num_shards,
        blocks_per_step,
        gather_block_rows=config.gather_block_rows,
    )
    # The rows are padded to whole blocks with zero rows that route nowhere;
    # the output rows past the real tokens are sliced off.
    if tokens_per_shard > real_tokens:
        pad = ((0, tokens_per_shard - real_tokens), (0, 0))
        x = jnp.pad(x, pad)
        row_scales = jnp.pad(row_scales.reshape(-1, 1), pad)
    message_rows = transport.message_rows(tokens_per_shard, pairs_per_shard, n_scales)
    routing_message = _routing_from_caller(
        routing_indices,
        num_experts=num_experts,
        message_tokens=message_tokens,
        message_rows=message_rows,
        pair_rows=pairs_per_shard // LANES,
    )
    # sender-sorted pair lists: the receiver fills its row tables from them
    routing_message = jnp.concatenate(
        [
            routing_message,
            srclist_kernel.sender_blocks(
                routing_message,
                row_scales,
                top_k=top_k,
                message_tokens=message_tokens,
                pairs_per_shard=pairs_per_shard,
                num_experts=num_experts,
            ),
        ],
        axis=0,
    )
    extra_pad = -routing_message.shape[0] % 8
    if extra_pad:
        routing_message = jnp.pad(routing_message, ((0, extra_pad), (0, 0)))
    gathered_rows, routing_messages = transport.gather_rows_and_messages(
        x,
        routing_message,
        scale_base=transport.scale_row_offset(pairs_per_shard),
        axis=axis,
        row_scales=row_scales,
    )
    scale_rows = scale_table_rows(routed_rows_per_shard)
    (
        _,
        arrival_rows_own,
        _,
        ffn_tables,
        expert_rows,
        expert_base,
        counts,
        visit_order,
    ) = tables_kernel.shard_tables_kernel(
        routing_messages,
        num_experts=num_experts,
        num_shards=num_shards,
        pairs_per_shard=pairs_per_shard,
        routed_rows_per_shard=routed_rows_per_shard,
        block=routing_block,
        row_block=ROW_BLOCK,
        slot_field=tables.alignment_slot_field(num_shards),
        axis=axis,
        blocks_per_step=blocks_per_step,
        zero_words_per_step=config.tables_zero_words,
        shard_index=shard_index,
    )
    pair_rows = -(-pairs_per_shard // LANES)
    token_row = message_rows
    off_row = token_row + 2 * pair_rows
    shard = shard_index.reshape(-1)[0]
    offsets = lax.dynamic_slice_in_dim(
        routing_messages[
            :, off_row : off_row + -(-(num_experts + 1) // LANES), :
        ].reshape(num_shards, -1),
        shard * experts_per_shard,
        experts_per_shard,
        axis=1,
    )
    token_of_row, token_scales = srclist_kernel.fill_row_tables(
        routing_messages,
        ffn_tables[0],
        ffn_tables[5],
        expert_base,
        offsets,
        token_row=token_row,
        scale_row=token_row + pair_rows,
        tokens_per_shard=tokens_per_shard,
        table_rows=align_up(routed_rows_per_shard, LANES),
        scale_rows=scale_rows,
        row_block=ROW_BLOCK,
    )
    token_scales = token_scales.reshape(n_scales, scale_rows, LANES)
    arrivals, _ = run_kernel(
        ffn_tables,
        token_of_row.reshape(-1),
        expert_rows,
        expert_base,
        visit_order,
        counts,
        gathered_rows,
        token_scales,
        w1,
        w2,
        w1_scales,
        w2_scales,
        None,
        None,
        arrival_rows=arrival_rows,
        shard_index=shard_index,
    )
    # The gather's index: the arrival row of every (token, slot) pair,
    # slot-major, in whole gather blocks. The padding pairs past the real
    # ones would all read one row; thousands of reads of one row serialize
    # in the sparse cores, so each reads a row of its own instead.
    n_own = top_k * real_tokens
    n_g = align_up(n_own, gather.gather_rows_multiple(config.gather_block_rows))
    own = (
        arrival_rows_own.reshape(-1)[: top_k * message_tokens]
        .reshape(top_k, message_tokens)[:, :real_tokens]
        .reshape(-1)
    )
    own = jnp.concatenate(
        [own, jnp.arange(n_g - n_own, dtype=jnp.int32) % arrival_rows]
    )
    rows, _ = gather.gather_rows_and_scales(
        arrivals,
        None,
        own.astype(jnp.int32),
        words_out=True,
        block_rows=config.gather_block_rows,
        ring=gather.ring_for(
            arrivals.shape[1],
            jnp.dtype(arrivals.dtype).itemsize,
            ring=config.gather_ring,
            block_rows=config.gather_block_rows,
        ),
    )
    # int32 words [pairs, lane blocks / 2, LANES] as gathered: a
    # [pairs, hidden] view would relayout every row in HBM
    return rows[:n_own]


def _shard_setup(
    *,
    config,
    tokens,
    tokens_per_shard,
    hidden,
    inter,
    num_experts,
    experts_per_shard,
    num_shards,
    top_k,
    tile_rows,
    weight_format,
    weight_block,
    axis,
):
    """The per-shard step's static settings (`_shard_step`'s keyword
    arguments past the arrays), for one layer shape."""
    routed_rows_per_shard = tables.routed_rows_bound(
        tokens, top_k, num_experts, tile_rows
    )
    blocks_per_step = tables_blocks_per_step_for(
        tokens_per_shard, top_k, num_shards, config
    )
    _, _, pairs = pallas_geometry(
        tokens_per_shard,
        top_k,
        num_shards,
        blocks_per_step,
        gather_block_rows=config.gather_block_rows,
    )
    routing_block = tables_kernel.shard_tables_block(pairs, blocks_per_step)
    activation_block = config.activation_block
    if not activation_block or hidden % activation_block or inter % activation_block:
        raise ValueError(
            f"activation block {activation_block} does not divide both "
            f"hidden={hidden} and inter={inter}: the streamed expert rounds "
            "its intermediate per activation block"
        )
    weight_slots, weight_prefetch, stream_block, stream_rows = expert_buffers_that_fit(
        experts_per_shard,
        tile_rows,
        hidden,
        inter,
        config=config,
        weight_format=weight_format,
        weight_block=weight_block,
        activation_block=activation_block,
        result_rows="bf16",
        token_block=0,
    )
    if not stream_block:
        raise ValueError(
            f"no streamed build of {experts_per_shard} experts of {hidden}x{inter} "
            f"fits the {device.vmem_limit(config.vmem_fraction) / MIB:.1f} MiB VMEM budget"
        )
    run_kernel = ffn_kernel(
        experts_per_shard=experts_per_shard,
        tile_rows=tile_rows,
        hidden=hidden,
        inter=inter,
        num_shards=num_shards,
        mesh_axes=(axis,),
        weight_format=weight_format,
        weight_block=weight_block,
        routed_rows=routed_rows_per_shard,
        activation="silu",
        swiglu_limit=ffn.SWIGLU_LIMIT_DEFAULT,
        has_w1_bias=False,
        has_w2_bias=False,
        no_gate=False,
        weight_slots=weight_slots,
        weight_prefetch=weight_prefetch,
        result_slots=config.result_slots,
        row_fetch_ahead=config.row_fetch_ahead,
        bounds_checks=config.bounds_checks,
        activation_block=activation_block,
        result_rows="bf16",
        elementwise_dtype=config.elementwise_dtype,
        stream_block=stream_block,
        stream_rows=stream_rows,
        vmem_fraction=config.vmem_fraction,
        activation_columns_per_pass=config.activation_columns_per_pass,
        weight_dma_priority=config.weight_dma_priority,
        token_block=0,
        intermediate="fp8",
    )
    # The arrival buffer: every routed pair of this shard's tokens plus the
    # row-block padding of every expert's run, in whole blocks.
    arrival_rows = align_up(
        tokens_per_shard * top_k + (ROW_BLOCK - 1) * num_experts, ROW_BLOCK
    )
    return dict(
        run_kernel=run_kernel,
        axis=axis,
        top_k=top_k,
        num_experts=num_experts,
        num_shards=num_shards,
        tokens_per_shard=tokens_per_shard,
        hidden=hidden,
        routing_block=routing_block,
        routed_rows_per_shard=routed_rows_per_shard,
        experts_per_shard=experts_per_shard,
        arrival_rows=arrival_rows,
        blocks_per_step=blocks_per_step,
        token_block=0,
        config=config,
    )


def shard_moe_fn(
    *,
    tokens_per_shard,
    num_shards,
    hidden,
    inter,
    experts_per_shard,
    top_k,
    tile_rows,
    axis,
    ep_chunk,
    weight_block=None,
    config=None,
    expert_offset=0,
):
    """The per-shard MoE for a caller already inside a shard_map over one
    expert-parallel axis named `axis`, with its own routing and fp4 experts
    in decode EP's layout (no biases, SiLU).

    The experts are read in place: w1 [E, hidden / 8, 2 * inter] and w2
    [E, inter / 8, hidden] uint32 words of e2m1 codes along the contraction
    (or the same bytes as float4_e2m1fn), w1's columns per chunk of
    `ep_chunk` [gate | up], bf16 block scales [E, K / weight_block, N].
    `expert_offset`: the layer's first expert in the weight operands (a
    stacked group's weights [n * E, ...], layer i of the group at i * E).

    Returns f(x [tokens_per_shard, hidden] e4m3, ids [tokens_per_shard,
    top_k] int32, w1, w2, w1_scales, w2_scales, shard [1] int32, row_scales
    [tokens_per_shard, 1] f32) -> slot-major [top_k * tokens_per_shard,
    hidden / 256, 128] int32 words of the unweighted bf16 pair rows
    (_shard_step): the caller weights and sums the slots. A pair whose id is
    outside [0, E) routes nowhere and its row holds another pair's values:
    the caller must give it weight zero."""
    if ep_chunk <= 0:
        raise ValueError(f"ep_chunk {ep_chunk}: decode EP's w1 column chunk")
    # the shard index arrives as data (the caller's own shard_map: no
    # partition-id), so every program takes it as an operand
    layout.SHARD_INDEX_OPERAND = True
    # the serving export's SPMD partitioner refuses unsharded side-effecting
    # custom calls; every program's outputs are consumed (layout.SIDE_EFFECTS)
    layout.SIDE_EFFECTS = False
    layout.EP_W1_CHUNK = int(ep_chunk)
    layout.EXPERT_OFFSET = int(expert_offset)
    layout.BLOCK_SCALE_DTYPE = "bfloat16"
    weight_block = WEIGHT_BLOCK_DEFAULT if weight_block is None else int(weight_block)
    if config is None:
        config = Config.for_shape(
            hidden=hidden, inter=inter, experts_per_shard=experts_per_shard, top_k=top_k
        )
    shared = _shard_setup(
        config=config,
        tokens=tokens_per_shard * num_shards,
        tokens_per_shard=tokens_per_shard,
        hidden=hidden,
        inter=inter,
        num_experts=num_shards * experts_per_shard,
        experts_per_shard=experts_per_shard,
        num_shards=num_shards,
        top_k=top_k,
        tile_rows=tile_rows,
        weight_format=WeightFormat.FP4,
        weight_block=weight_block,
        axis=axis,
    )

    def f(x, ids, w1, w2, w1_scales, w2_scales, shard, row_scales):
        return _shard_step(
            x,
            row_scales,
            ids.astype(jnp.int32),
            w1,
            w2,
            w1_scales,
            w2_scales,
            shard_index=shard.reshape(-1).astype(jnp.int32),
            **shared,
        )

    return f
