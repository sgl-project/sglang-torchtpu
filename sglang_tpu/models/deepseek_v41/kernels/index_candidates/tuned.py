# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TPU v7 tuning for V4.1 candidate selection."""

from sglang_tpu.kernels.index_selection.fp8.tuned import PagedMQAConfig

PACKED_FP8_PREPARED_MQA_CONFIG = PagedMQAConfig(2, 32768, 12, 6)
# Query pairs per gathered-scorer iteration; they share one MXU issue window.
PACKED_FP8_PREPARED_PAIRS = 2

# v7 H32/D128: fully static prefixes avoid dynamic per-fragment addresses.
# A 4K step bounds inactive computation while retaining a long scheduling window.
PACKED_FP8_PREPARED_PREFIX_TOKENS = 4096


# Rolling SparseCore gather: three buffers overlap reads and writes for 8-token blocks.
# 64 pages per tile divides tokens * 2 * 2048 candidate blocks over 32 subcores, so the
# gather output needs no trailing slice; 96 left a sliced 8.25 GiB copy at 2048 tokens.
PAGED_MQA_GATHER_CONFIG = {(8, 1): (64, 3), (8, 2): (64, 3)}

# (candidate block, physical page, banks): pages per tile and pipeline buffers.
PAGED_MQA_FRAGMENT_GATHER_CONFIG = {(8, 128, 2): (64, 4)}


# (generation, queries, token-score width, block size): (rows, output blocks).
# (generation, rows, score width, block size) -> (row tile, block tile) of the
# Pallas candidate block-max kernel (publication._candidate_block_scores).
# Prefill publishing tiles (rows = the indexer's prefill chunk at that width):
# bit-exact with the jnp reduce, and they keep XLA from transposing the full
# f32 score tile for the SparseCore block ranking (only the 8x smaller maxima
# are laid out for it). Measured on v7x (TPU microbenchmark, 2026-11-23).
PUBLISH_BLOCK_MAX_CONFIG = {
    (7, 96, 98816, 8): (96, 1024),
    (7, 128, 1 << 20, 8): (32, 4096),
    (7, 256, 1 << 19, 8): (32, 4096),
    (7, 512, 1 << 18, 8): (32, 2048),
}


# Verify publishing tiles (pipelined chunk rows at the 1M width), served only with
# the live-length clamp (SGLANG_TPU_DSV41_PUBLISH_CLAMP): unclamped they read the
# full width and measured neutral against the jnp reduce.
# Rows 6/12/24 (c4-style verify, ~85K live of 1M; v7x microbenchmark 2026-11-25, bit-exact):
# 29.5 / 29.6 / 37.5 us vs 782 / 1414 / 523 us for the jnp reduce. Keep block
# tiles <= 4096 from 48 rows up (8192 overflows scoped VMEM).
PUBLISH_BLOCK_MAX_CLAMPED_CONFIG = {
    (7, 6, 1 << 20, 8): (6, 4096),
    (7, 12, 1 << 20, 8): (12, 8192),
    (7, 24, 1 << 20, 8): (24, 8192),
    (7, 48, 1 << 20, 8): (48, 2048),
    (7, 96, 1 << 20, 8): (96, 1024),
}
