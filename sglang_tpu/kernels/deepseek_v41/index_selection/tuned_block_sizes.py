# Adapted from vllm-project/vllm-torchtpu (Apache-2.0).
# Source: src/vllm_torchtpu/kernels/deepseek_v41/index_selection/tuned_block_sizes.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Streaming top-k and candidate publication tables for the FP8 indexer.

Only the tables the packed FP8 path reads are carried; the source's BF16
scorer tables are not ported.
"""

from dataclasses import dataclass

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


@dataclass(frozen=True)
class StreamingTopKConfig:
    loop_unroll: int = 1
    bootstrap_multiplier: int = 4
    bitonic_ids: bool = False


# (generation, score width, topk): measured scan, bootstrap and output sorting.
# 512K / 1M (v7x microbenchmark, 2026-11-24): 1.36-1.40x over the default at
# 48/96/128 x 1M and 256 x 512K; 65536: 1.18-1.32x at 48..256 rows (v7x
# 2026-11-24). Ids set-equal (the unordered consumers re-sort).
STREAMING_TOPK_CONFIG = {
    (7, width, 512): StreamingTopKConfig(4, 8, True)
    for width in (16384, 32768, 49408, 65536, 98816, 1 << 19, 1 << 20)
}
