# Adapted from vllm-project/vllm-torchtpu (Apache-2.0), commit 6055553101.
# Source: src/vllm_torchtpu/kernels/fused_moe/v3/config.py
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
"""The fused EP MoE's build-time settings (Config) and their defaults."""

import dataclasses

from .device import VMEM_FRACTION
from .layout import LANES, ROW_BLOCK, SUBLANES

# The element type the fp8 scaling products are formed in (the row
# quantizer, the intermediate, the result epilogue); the rest of the vector
# math runs on the matmuls' float32 accumulators.
ELEMENTWISE_DTYPES = ("float32", "bfloat16")
# Result buffer slots and the row-fetch lookahead.
RESULT_SLOTS_DEFAULT = 3
ROW_FETCH_AHEAD_DEFAULT = 2
# Weight buffer slots, and the experts ahead of compute a refill is issued.
WEIGHT_SLOTS_DEFAULT = 3
WEIGHT_PREFETCH_DEFAULT = 2
# Routing blocks of 128 pairs the tables kernel handles per grid step: up to
# 8 blocks, 1024 pairs, a tuning choice (fewer, larger steps against the
# step's VMEM). A step reads whole tiles of the routing message (1024
# pairs), so smaller counts do not lower the token padding; the layer takes
# the largest count that pads no further than the smallest does.
TABLES_BLOCKS_PER_STEP_MAX = 8
TABLES_BLOCKS_PER_STEP_AUTOMATIC = 0
STREAM_BLOCK_AUTOMATIC = 0
STREAM_ROWS_DEFAULT = 1024
# The share of the chip's VMEM one kernel may plan for (device.py's).
VMEM_FRACTION_DEFAULT = VMEM_FRACTION
# Rows per index-driven DMA of the sparse-core pair gather, and its DMAs in
# flight per subcore.
GATHER_BLOCK_ROWS_DEFAULT = 16
GATHER_RING_DEFAULT = 6
# The routing message pads a shard's tokens to a whole number of these.
MESSAGE_TOKENS_PER_TILE = 128
# Columns of the intermediate the FFN kernel activates and requantizes per
# pass, so the live bf16 intermediate stays small.
ACTIVATION_COLUMNS_PER_PASS_DEFAULT = 512
# The fewest words of a row table the shard-tables kernel zeroes per grid
# step.
TABLES_ZERO_WORDS_DEFAULT = 8192
# The DMA queue the expert weight refills issue on: 1 is the queue off the
# in-order one the token row fetches use, 0 the same queue.
WEIGHT_DMA_PRIORITY_DEFAULT = 1
WEIGHT_DMA_PRIORITIES = (0, 1)
# Settings tuned per shape, keyed by (hidden, inter, experts per shard,
# top_k): the fields tuned off the defaults for that shape and nothing else.
# The layer consults it when the caller passes no Config; a caller's own
# Config is taken as it is.
TUNED_BY_SHAPE = {}


@dataclasses.dataclass(frozen=True)
class Config:
    """The layer's build-time settings.

    The token rows arrive e4m3 with one scale per row, each expert streams
    in column blocks with an fp8 intermediate, and the result rows travel
    as bf16.

    Attributes:
      result_slots: buffers a tile's result rows are staged in. A tile
        computes into one while earlier tiles' commits drain out of the
        others.
      row_fetch_ahead: tiles ahead of compute a tile's rows are fetched,
        into the slot its results will be staged in. Smaller than
        result_slots so that slot is free.
      weight_slots: the most buffers an expert's weight blocks are streamed
        into. The layer takes the largest count up to it whose VMEM
        estimate fits the chip's budget.
      weight_prefetch: weight units ahead of compute a refill is issued.
        Smaller than weight_slots so the refill's slot is not a live one.
      tables_blocks_per_step: routing blocks the tables kernel handles per
        grid step, each 128 pairs; 0 (the default) lets the layer take, per
        call, the largest count up to TABLES_BLOCKS_PER_STEP_MAX that pads
        no further than the gather's own unit does.
      stream_block: columns of the intermediate per streamed weight block;
        0 takes the widest block that fits the VMEM budget. The
        activation block has to divide it.
      stream_rows: token rows per group of a streamed expert (the rows
        whose float32 running sum is resident), a multiple of the tile
        height; the layer halves it until the build fits.
      vmem_fraction: the share of the chip's VMEM the layer plans for (the
        weight-slot fit, the streaming choice, the kernel's limit).
      activation_block: values per fp8 scale of the intermediate (the
        activated rows between the two matmuls), a multiple of the weight
        block that divides hidden and inter. The down matmul's partials are
        scaled per weight block and summed per activation block before
        that block's row scale.
      elementwise_dtype: the element type the fp8 scaling products are
        formed in (the intermediate, the result epilogue). "bfloat16", the
        default, is a packed bf16 multiply that leaves a second rounding to
        the compiler and is the faster form; "float32" rounds each product
        once.
      bounds_checks: a diagnostic build with Mosaic's bounds checks on
        every dynamic index. Slower, changes no value.
      gather_block_rows: rows per index-driven DMA of the sparse-core pair
        gather, a whole number of 8-row blocks.
      gather_ring: the gather's DMAs in flight per subcore; the layer
        halves it while the ring's staging (block rows by row bytes by
        ring) exceeds the default's at 4096 lanes.
      activation_columns_per_pass: columns of the intermediate the FFN
        kernel activates and requantizes per pass, a multiple of 128.
      tables_zero_words: the fewest words of a row table the shard-tables
        kernel zeroes per grid step, a whole number of 1024-word tiles.
      weight_dma_priority: the DMA queue the expert weight refills issue
        on, 1 (off the token rows' in-order queue) or 0.
    """

    result_slots: int = RESULT_SLOTS_DEFAULT
    row_fetch_ahead: int = ROW_FETCH_AHEAD_DEFAULT
    weight_slots: int = WEIGHT_SLOTS_DEFAULT
    weight_prefetch: int = WEIGHT_PREFETCH_DEFAULT
    tables_blocks_per_step: int = TABLES_BLOCKS_PER_STEP_AUTOMATIC
    stream_block: int = STREAM_BLOCK_AUTOMATIC
    stream_rows: int = STREAM_ROWS_DEFAULT
    vmem_fraction: float = VMEM_FRACTION_DEFAULT
    activation_block: int = 2048
    elementwise_dtype: str = "bfloat16"
    bounds_checks: bool = False
    gather_block_rows: int = GATHER_BLOCK_ROWS_DEFAULT
    gather_ring: int = GATHER_RING_DEFAULT
    activation_columns_per_pass: int = ACTIVATION_COLUMNS_PER_PASS_DEFAULT
    tables_zero_words: int = TABLES_ZERO_WORDS_DEFAULT
    weight_dma_priority: int = WEIGHT_DMA_PRIORITY_DEFAULT

    @classmethod
    def for_shape(cls, *, hidden, inter, experts_per_shard, top_k):
        """The record for a layer shape: the defaults, with the fields
        TUNED_BY_SHAPE holds for (hidden, inter, experts_per_shard, top_k)
        on top."""
        tuned = TUNED_BY_SHAPE.get((hidden, inter, experts_per_shard, top_k), {})
        return cls(**tuned)

    def __post_init__(self):
        if self.result_slots < 2:
            raise ValueError(
                f"result_slots {self.result_slots}: one slot "
                "computes while another drains, so at least 2"
            )
        if not 1 <= self.row_fetch_ahead < self.result_slots:
            raise ValueError(
                f"row_fetch_ahead {self.row_fetch_ahead} has to be between 1 "
                f"and result_slots - 1 = {self.result_slots - 1}: a "
                "tile's rows land in the slot its results are staged in"
            )
        if self.weight_slots < 2:
            raise ValueError(
                f"weight_slots {self.weight_slots}: one slot is "
                "read while another fills, so at least 2"
            )
        if not 1 <= self.weight_prefetch < self.weight_slots:
            raise ValueError(
                f"weight_prefetch {self.weight_prefetch} has to be between 1 "
                f"and weight_slots - 1 = {self.weight_slots - 1}: the refill "
                "must not land in a slot an earlier unit still reads"
            )
        if self.tables_blocks_per_step < 0:
            raise ValueError(
                f"tables_blocks_per_step {self.tables_blocks_per_step}: a count "
                "of routing blocks, or 0 for the layer's choice"
            )
        if self.stream_block < 0 or self.stream_block % LANES:
            raise ValueError(
                f"stream_block {self.stream_block}: 0 (the "
                f"layer's choice) or a multiple of {LANES}"
            )
        if not 0.0 < self.vmem_fraction <= 1.0:
            raise ValueError(
                f"vmem_fraction {self.vmem_fraction}: a share of "
                "the chip's VMEM, above 0 and at most 1"
            )
        if self.stream_rows < ROW_BLOCK or self.stream_rows % ROW_BLOCK:
            raise ValueError(
                f"stream_rows {self.stream_rows}: a whole number "
                f"of {ROW_BLOCK}-row blocks"
            )
        if self.elementwise_dtype not in ELEMENTWISE_DTYPES:
            raise ValueError(
                f"elementwise_dtype {self.elementwise_dtype!r} "
                f"is not one of {ELEMENTWISE_DTYPES}"
            )
        if self.activation_block <= 0 or self.activation_block % LANES:
            raise ValueError(
                f"activation_block {self.activation_block}: a multiple of {LANES}"
            )
        if self.gather_block_rows <= 0 or self.gather_block_rows % SUBLANES:
            raise ValueError(
                f"gather_block_rows {self.gather_block_rows}: a "
                f"whole number of {SUBLANES}-row blocks"
            )
        if self.gather_ring < 1:
            raise ValueError(
                f"gather_ring {self.gather_ring}: at least one gather DMA in flight"
            )
        if (
            self.activation_columns_per_pass <= 0
            or self.activation_columns_per_pass % LANES
        ):
            raise ValueError(
                f"activation_columns_per_pass "
                f"{self.activation_columns_per_pass}: a multiple "
                f"of {LANES}"
            )
        if self.tables_zero_words <= 0 or self.tables_zero_words % (SUBLANES * LANES):
            raise ValueError(
                f"tables_zero_words {self.tables_zero_words}: a "
                f"whole number of {SUBLANES * LANES}-word tiles"
            )
        if self.weight_dma_priority not in WEIGHT_DMA_PRIORITIES:
            raise ValueError(
                f"weight_dma_priority {self.weight_dma_priority} "
                f"is not one of {WEIGHT_DMA_PRIORITIES}"
            )
