# Vendored from sglang-jax
#   python/sgl_jax/srt/kernels/gmm/megablox_gmm_kernel/tuned_block_sizes.py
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
"""Lookup table of pre-tuned (tm, tk, tn) tile sizes for the megablox GMM.

The table was tuned for v1, but the (tm, tk, tn) triple is the same
``TileSizes`` schema gmm_v2 accepts via its ``tile_info`` kwarg, so it can
be reused for v2 by wrapping the lookup result in
``gmm_v2.TileSizes(tm, tk, tn)``.  When a shape is missing,
``get_default_gmm_block_sizes`` returns a heuristic that respects the
128-multiple alignment / m % tm == 0 constraints the kernel imposes.
"""

import logging

logger = logging.getLogger(__name__)

# Key:
#   - m: int, total number of tokens/rows
#   - k: int, input feature dimension
#   - n: int, output feature dimension per group
#   - num_total_groups: int, total experts in the model
#   - num_current_groups: int, experts assigned to this TPU shard
#   - lhs_dtype: str, data type name of the LHS matrix
#   - rhs_dtype: str, data type name of the RHS (weights) matrix
#   - quant_block_size: int, granularity of quantization scales
# Value:
#   - tm: int, m-dimension tile size
#   - tk: int, k-dimension tile size
#   - tn: int, n-dimension tile size
TUNED_BLOCK_SIZES = {
    (128, 2560, 5120, 160, 20, "bfloat16", "float8_e4m3fn", 2560): (
        128,
        256 * 10,
        256 * 20,
    ),
    (128, 2560, 6144, 160, 20, "bfloat16", "float8_e4m3fn", 2560): (
        128,
        256 * 10,
        256 * 12,
    ),
    (128, 6144, 5120, 160, 20, "bfloat16", "float8_e4m3fn", 6144): (
        128,
        256 * 8,
        256 * 24,
    ),
    (128, 6144, 6144, 160, 20, "bfloat16", "float8_e4m3fn", 6144): (
        128,
        256 * 8,
        256 * 24,
    ),
    (256, 2560, 5120, 160, 20, "bfloat16", "float8_e4m3fn", 2560): (
        128,
        256 * 10,
        256 * 20,
    ),
    (256, 2560, 6144, 160, 20, "bfloat16", "float8_e4m3fn", 2560): (
        128,
        256 * 5,
        256 * 24,
    ),
    (256, 6144, 5120, 160, 20, "bfloat16", "float8_e4m3fn", 6144): (
        128,
        256 * 8,
        256 * 20,
    ),
    (256, 6144, 6144, 160, 20, "bfloat16", "float8_e4m3fn", 6144): (
        128,
        256 * 8,
        256 * 24,
    ),
    (512, 2560, 5120, 160, 20, "bfloat16", "float8_e4m3fn", 2560): (
        128,
        256 * 10,
        256 * 12,
    ),
    (512, 2560, 6144, 160, 20, "bfloat16", "float8_e4m3fn", 2560): (
        128,
        256 * 10,
        256 * 12,
    ),
    (512, 6144, 5120, 160, 20, "bfloat16", "float8_e4m3fn", 6144): (
        128,
        256 * 24,
        256 * 5,
    ),
    (512, 6144, 6144, 160, 20, "bfloat16", "float8_e4m3fn", 6144): (
        128,
        256 * 24,
        256 * 6,
    ),
    (1024, 2560, 5120, 160, 20, "bfloat16", "float8_e4m3fn", 2560): (
        128,
        256 * 10,
        256 * 20,
    ),
    (1024, 2560, 6144, 160, 20, "bfloat16", "float8_e4m3fn", 2560): (
        128,
        256 * 10,
        256 * 8,
    ),
    (1024, 6144, 5120, 160, 20, "bfloat16", "float8_e4m3fn", 6144): (
        128,
        256 * 8,
        256 * 20,
    ),
    (1024, 6144, 6144, 160, 20, "bfloat16", "float8_e4m3fn", 6144): (
        128,
        256 * 8,
        256 * 24,
    ),
    (2048, 2560, 5120, 160, 20, "bfloat16", "float8_e4m3fn", 2560): (
        128,
        256 * 10,
        256 * 20,
    ),
    (2048, 2560, 6144, 160, 20, "bfloat16", "float8_e4m3fn", 2560): (
        128,
        256 * 10,
        256 * 12,
    ),
    (2048, 6144, 5120, 160, 20, "bfloat16", "float8_e4m3fn", 6144): (
        128,
        256 * 8,
        256 * 20,
    ),
    (2048, 6144, 6144, 160, 20, "bfloat16", "float8_e4m3fn", 6144): (
        128,
        256 * 24,
        256 * 8,
    ),
    (4096, 2560, 5120, 160, 20, "bfloat16", "float8_e4m3fn", 2560): (
        128,
        256 * 10,
        256 * 20,
    ),
    (4096, 2560, 6144, 160, 20, "bfloat16", "float8_e4m3fn", 2560): (
        128,
        256 * 10,
        256 * 12,
    ),
    (4096, 6144, 5120, 160, 20, "bfloat16", "float8_e4m3fn", 6144): (
        128,
        256 * 24,
        256 * 5,
    ),
    (4096, 6144, 6144, 160, 20, "bfloat16", "float8_e4m3fn", 6144): (
        128,
        256 * 24,
        256 * 8,
    ),
    (8192, 2560, 5120, 160, 20, "bfloat16", "float8_e4m3fn", 2560): (
        128,
        256 * 10,
        256 * 20,
    ),
    (8192, 2560, 6144, 160, 20, "bfloat16", "float8_e4m3fn", 2560): (
        256 * 1,
        256 * 10,
        256 * 12,
    ),
    (8192, 6144, 5120, 160, 20, "bfloat16", "float8_e4m3fn", 6144): (
        128,
        256 * 24,
        256 * 5,
    ),
    (8192, 6144, 6144, 160, 20, "bfloat16", "float8_e4m3fn", 6144): (
        128,
        256 * 24,
        256 * 8,
    ),
    (16384, 2560, 5120, 160, 20, "bfloat16", "float8_e4m3fn", 2560): (
        128,
        256 * 10,
        256 * 20,
    ),
    (16384, 2560, 6144, 160, 20, "bfloat16", "float8_e4m3fn", 2560): (
        256 * 1,
        256 * 10,
        256 * 12,
    ),
    (16384, 6144, 5120, 160, 20, "bfloat16", "float8_e4m3fn", 6144): (
        256 * 1,
        256 * 24,
        256 * 5,
    ),
    (16384, 6144, 6144, 160, 20, "bfloat16", "float8_e4m3fn", 6144): (
        256 * 1,
        256 * 24,
        256 * 6,
    ),
    (32768, 2560, 5120, 160, 20, "bfloat16", "float8_e4m3fn", 2560): (
        128,
        256 * 10,
        256 * 20,
    ),
    (32768, 2560, 6144, 160, 20, "bfloat16", "float8_e4m3fn", 2560): (
        256 * 1,
        256 * 10,
        256 * 12,
    ),
    (32768, 6144, 5120, 160, 20, "bfloat16", "float8_e4m3fn", 6144): (
        256 * 1,
        256 * 24,
        256 * 5,
    ),
    (32768, 6144, 6144, 160, 20, "bfloat16", "float8_e4m3fn", 6144): (
        128,
        256 * 24,
        256 * 8,
    ),
    (65536, 2560, 5120, 160, 20, "bfloat16", "float8_e4m3fn", 2560): (
        128,
        256 * 10,
        256 * 20,
    ),
    (65536, 2560, 6144, 160, 20, "bfloat16", "float8_e4m3fn", 2560): (
        256 * 1,
        256 * 10,
        256 * 12,
    ),
    (65536, 6144, 5120, 160, 20, "bfloat16", "float8_e4m3fn", 6144): (
        256 * 1,
        256 * 24,
        256 * 5,
    ),
    (65536, 6144, 6144, 160, 20, "bfloat16", "float8_e4m3fn", 6144): (
        256 * 1,
        256 * 24,
        256 * 6,
    ),
    (2, 8192, 2048, 8, 8, "bfloat16", "bfloat16", 8192): (
        2,
        256 * 8,
        256 * 8,
    ),
    (4, 8192, 2048, 8, 8, "bfloat16", "bfloat16", 8192): (
        4,
        256 * 8,
        256 * 8,
    ),
    (8, 8192, 2048, 8, 8, "bfloat16", "bfloat16", 8192): (
        8,
        256 * 16,
        256 * 4,
    ),
    (16, 8192, 2048, 8, 8, "bfloat16", "bfloat16", 8192): (
        16,
        256 * 8,
        256 * 8,
    ),
    (32, 8192, 2048, 8, 8, "bfloat16", "bfloat16", 8192): (
        32,
        256 * 8,
        256 * 8,
    ),
    (64, 8192, 2048, 8, 8, "bfloat16", "bfloat16", 8192): (
        64,
        256 * 8,
        256 * 8,
    ),
    (128, 8192, 2048, 8, 8, "bfloat16", "bfloat16", 8192): (
        128,
        256 * 8,
        256 * 8,
    ),
    (16384, 8192, 2048, 8, 8, "bfloat16", "bfloat16", 8192): (
        256 * 1,
        256 * 8,
        256 * 8,
    ),
    (32768, 8192, 2048, 8, 8, "bfloat16", "bfloat16", 8192): (
        256 * 1,
        256 * 8,
        256 * 8,
    ),
    (2, 2048, 8192, 8, 8, "bfloat16", "bfloat16", 2048): (
        2,
        256 * 8,
        256 * 8,
    ),
    (4, 2048, 8192, 8, 8, "bfloat16", "bfloat16", 2048): (
        4,
        256 * 4,
        256 * 16,
    ),
    (8, 2048, 8192, 8, 8, "bfloat16", "bfloat16", 2048): (
        8,
        256 * 8,
        256 * 8,
    ),
    (16, 2048, 8192, 8, 8, "bfloat16", "bfloat16", 2048): (
        16,
        256 * 4,
        256 * 16,
    ),
    (32, 2048, 8192, 8, 8, "bfloat16", "bfloat16", 2048): (
        32,
        256 * 8,
        256 * 8,
    ),
    (64, 2048, 8192, 8, 8, "bfloat16", "bfloat16", 2048): (
        64,
        256 * 8,
        256 * 8,
    ),
    (128, 2048, 8192, 8, 8, "bfloat16", "bfloat16", 2048): (
        128,
        256 * 8,
        256 * 8,
    ),
    (16384, 2048, 8192, 8, 8, "bfloat16", "bfloat16", 2048): (
        256 * 1,
        256 * 8,
        256 * 8,
    ),
    (32768, 2048, 8192, 8, 8, "bfloat16", "bfloat16", 2048): (
        256 * 1,
        256 * 8,
        256 * 8,
    ),
    (2, 8192, 2048, 8, 8, "bfloat16", "float8_e4m3fn", 8192): (
        2,
        256 * 16,
        256 * 8,
    ),
    (4, 8192, 2048, 8, 8, "bfloat16", "float8_e4m3fn", 8192): (
        4,
        256 * 16,
        256 * 8,
    ),
    (8, 8192, 2048, 8, 8, "bfloat16", "float8_e4m3fn", 8192): (
        8,
        256 * 16,
        256 * 8,
    ),
    (16, 8192, 2048, 8, 8, "bfloat16", "float8_e4m3fn", 8192): (
        16,
        256 * 16,
        256 * 8,
    ),
    (32, 8192, 2048, 8, 8, "bfloat16", "float8_e4m3fn", 8192): (
        32,
        256 * 16,
        256 * 8,
    ),
    (64, 8192, 2048, 8, 8, "bfloat16", "float8_e4m3fn", 8192): (
        64,
        256 * 16,
        256 * 8,
    ),
    (128, 8192, 2048, 8, 8, "bfloat16", "float8_e4m3fn", 8192): (
        128,
        256 * 16,
        256 * 8,
    ),
    (16384, 8192, 2048, 8, 8, "bfloat16", "float8_e4m3fn", 8192): (
        256 * 1,
        256 * 16,
        256 * 8,
    ),
    (32768, 8192, 2048, 8, 8, "bfloat16", "float8_e4m3fn", 8192): (
        256 * 1,
        256 * 16,
        256 * 8,
    ),
    (2, 2048, 8192, 8, 8, "bfloat16", "float8_e4m3fn", 2048): (
        2,
        256 * 8,
        256 * 16,
    ),
    (4, 2048, 8192, 8, 8, "bfloat16", "float8_e4m3fn", 2048): (
        4,
        256 * 8,
        256 * 16,
    ),
    (8, 2048, 8192, 8, 8, "bfloat16", "float8_e4m3fn", 2048): (
        8,
        256 * 8,
        256 * 16,
    ),
    (16, 2048, 8192, 8, 8, "bfloat16", "float8_e4m3fn", 2048): (
        16,
        256 * 8,
        256 * 16,
    ),
    (32, 2048, 8192, 8, 8, "bfloat16", "float8_e4m3fn", 2048): (
        32,
        256 * 8,
        256 * 16,
    ),
    (64, 2048, 8192, 8, 8, "bfloat16", "float8_e4m3fn", 2048): (
        64,
        256 * 8,
        256 * 16,
    ),
    (128, 2048, 8192, 8, 8, "bfloat16", "float8_e4m3fn", 2048): (
        128,
        256 * 8,
        256 * 16,
    ),
    (16384, 2048, 8192, 8, 8, "bfloat16", "float8_e4m3fn", 2048): (
        256 * 1,
        256 * 8,
        256 * 16,
    ),
    (32768, 2048, 8192, 8, 8, "bfloat16", "float8_e4m3fn", 2048): (
        256 * 1,
        256 * 8,
        256 * 16,
    ),
    (2, 8192, 2048, 8, 8, "float8_e4m3fn", "float8_e4m3fn", 8192): (
        2,
        256 * 16,
        256 * 8,
    ),
    (4, 8192, 2048, 8, 8, "float8_e4m3fn", "float8_e4m3fn", 8192): (
        4,
        256 * 16,
        256 * 8,
    ),
    (8, 8192, 2048, 8, 8, "float8_e4m3fn", "float8_e4m3fn", 8192): (
        8,
        256 * 16,
        256 * 8,
    ),
    (16, 8192, 2048, 8, 8, "float8_e4m3fn", "float8_e4m3fn", 8192): (
        16,
        256 * 16,
        256 * 8,
    ),
    (32, 8192, 2048, 8, 8, "float8_e4m3fn", "float8_e4m3fn", 8192): (
        32,
        256 * 16,
        256 * 8,
    ),
    (64, 8192, 2048, 8, 8, "float8_e4m3fn", "float8_e4m3fn", 8192): (
        64,
        256 * 16,
        256 * 8,
    ),
    (128, 8192, 2048, 8, 8, "float8_e4m3fn", "float8_e4m3fn", 8192): (
        128,
        256 * 16,
        256 * 8,
    ),
    (16384, 8192, 2048, 8, 8, "float8_e4m3fn", "float8_e4m3fn", 8192): (
        256 * 1,
        256 * 16,
        256 * 8,
    ),
    (32768, 8192, 2048, 8, 8, "float8_e4m3fn", "float8_e4m3fn", 8192): (
        256 * 1,
        256 * 16,
        256 * 8,
    ),
    (2, 2048, 8192, 8, 8, "float8_e4m3fn", "float8_e4m3fn", 2048): (
        2,
        256 * 8,
        256 * 16,
    ),
    (4, 2048, 8192, 8, 8, "float8_e4m3fn", "float8_e4m3fn", 2048): (
        4,
        256 * 8,
        256 * 16,
    ),
    (8, 2048, 8192, 8, 8, "float8_e4m3fn", "float8_e4m3fn", 2048): (
        8,
        256 * 8,
        256 * 16,
    ),
    (16, 2048, 8192, 8, 8, "float8_e4m3fn", "float8_e4m3fn", 2048): (
        16,
        256 * 8,
        256 * 16,
    ),
    (32, 2048, 8192, 8, 8, "float8_e4m3fn", "float8_e4m3fn", 2048): (
        32,
        256 * 8,
        256 * 16,
    ),
    (64, 2048, 8192, 8, 8, "float8_e4m3fn", "float8_e4m3fn", 2048): (
        64,
        256 * 8,
        256 * 16,
    ),
    (128, 2048, 8192, 8, 8, "float8_e4m3fn", "float8_e4m3fn", 2048): (
        128,
        256 * 8,
        256 * 16,
    ),
    (16384, 2048, 8192, 8, 8, "float8_e4m3fn", "float8_e4m3fn", 2048): (
        256 * 1,
        256 * 8,
        256 * 16,
    ),
    (32768, 2048, 8192, 8, 8, "float8_e4m3fn", "float8_e4m3fn", 2048): (
        256 * 1,
        256 * 8,
        256 * 16,
    ),
}

# Same key, measured on gmm_v2 itself (VMEM fit included). Values are
# ``(tm, tk, tn)`` or ``(tm, tk, tn, row_level)`` (single-K ragged tail
# specialization). The only entries a bf16/FP8 gmm_v2 call pins; the v1
# entries above stay off that path.
GMM_V2_TUNED_BLOCK_SIZES = {
    (65536, 4096, 512, 288, 288, "bfloat16", "float8_e4m3fn", 4096): (256, 4096, 512),
    (65536, 256, 4096, 288, 288, "bfloat16", "float8_e4m3fn", 256): (256, 256, 4096),
    # 8192 / 16384 / 24576 rows: calculate_tiling's tile_m 128 measured as fast or faster.
    # 32768 rows (4096-token chunk x top_k=8, avg 113.8 tokens/expert): tile_m=128
    # avoids >2.25x per-expert tile padding compared to tile_m=256.
    (32768, 4096, 512, 288, 288, "bfloat16", "float8_e4m3fn", 4096): (128, 4096, 512),
    (32768, 256, 4096, 288, 288, "bfloat16", "float8_e4m3fn", 256): (128, 256, 4096),
    # GLM-5.3-Flash PP8 TP=1 prefill buckets (1024/2048/3072/4096 tokens x top_k=8
    # = 8192..32768 rows across 288 local experts, avg 28.4..113.8 rows/expert).
    # Keep num_k=1 (tile_k == size_k so w1 prequant_dispatch stays active) and
    # num_n=1 (avoiding 2x lhs reads and 2x w2 dynamic quantization), keep
    # tile_m=128 (identical VMEM footprint and num_gm to calculate_tiling), and
    # enable row_level=32 (bodies for 32/64/96/128 rows — all exact 32-row fp8
    # and 16-row bf16 sublane multiples) to cut ragged expert-tail MXU/VPU
    # padding by ~25-61% bit-identically.
    (8192, 4096, 4096, 288, 288, "bfloat16", "float8_e4m3fn", 4096): (
        128,
        4096,
        2048,
        32,
    ),
    (16384, 4096, 4096, 288, 288, "bfloat16", "float8_e4m3fn", 4096): (
        128,
        4096,
        2048,
        32,
    ),
    (24576, 4096, 4096, 288, 288, "bfloat16", "float8_e4m3fn", 4096): (
        128,
        4096,
        2048,
        32,
    ),
    (32768, 4096, 4096, 288, 288, "bfloat16", "float8_e4m3fn", 4096): (
        128,
        4096,
        2048,
        32,
    ),
    (8192, 2048, 4096, 288, 288, "bfloat16", "float8_e4m3fn", 2048): (
        128,
        2048,
        4096,
        32,
    ),
    (16384, 2048, 4096, 288, 288, "bfloat16", "float8_e4m3fn", 2048): (
        128,
        2048,
        4096,
        32,
    ),
    (24576, 2048, 4096, 288, 288, "bfloat16", "float8_e4m3fn", 2048): (
        128,
        2048,
        4096,
        32,
    ),
    (32768, 2048, 4096, 288, 288, "bfloat16", "float8_e4m3fn", 2048): (
        128,
        2048,
        4096,
        32,
    ),
}


# TODO (jacobplatin): make this more generic
def round_up_to_multiple_of_128_within_limit(x: int, limit: int) -> int:
    """
    Rounds the given integer `x` up to the nearest multiple of 128, without
    exceeding the specified `limit`.

    If `x` is less than or equal to 128, returns 128.
    If `x` is less than `limit`, returns the smallest multiple of 128 greater
    than or equal to `x`.
    If `x` is greater than or equal to `limit`, searches for the largest
    multiple of 128 less than or equal to `limit` (down to 512) that divides `x`
    evenly, and returns it.
    If no such candidate is found, returns `limit`.

    Args:
        x (int): The integer to round up.
        limit (int): The upper bound (must be a multiple of 128).

    Returns:
        int: The rounded value according to the rules above.

    Raises:
        AssertionError: If `limit` is less than 128 or not a multiple of 128.
    """
    assert limit >= 128 and limit % 128 == 0
    if x <= 128:
        return 128
    if x < limit:
        return (x + 127) // 128 * 128
    for candidate in range(limit, 511, -128):
        if x % candidate == 0:
            return candidate
    return limit


def get_default_gmm_block_sizes(m: int, k: int, n: int, g: int) -> tuple[int, int, int]:
    """
    Heuristic-based defaults for GMM tiling.

    Args:
        m (int): The total number of tokens.
        n (int): The output feature dimension.
        k (int): The input feature dimension.

    Returns:
        tuple[int, int, int]: A tuple (tm, tk, tn)
    """

    # TODO(Chengji): increase the upper limit tiling size of m when we can set
    # the vmem size to be used for gmm kernel.
    # NOTE: In average each expert has m // g tokens, but as it might be
    # unbalanced, here we doubled the token size when choosing tiling size of m.
    # 2m//g can be either greater or less than 512. If there are 32 tokens and
    # topk=2, m=topk * num_tokens=64, in this case, 2*m//g will be less than
    # 512.
    tm = round_up_to_multiple_of_128_within_limit(2 * m // g, 512)
    tm = min(tm, m)
    # _calculate_num_tiles requires m % tm == 0; the min() above only handles
    # tm > m. Step down to the largest 128-multiple that divides m (#1099).
    while tm > 128 and m % tm != 0:
        tm -= 128
    # k/n correspond to n_input_features/n_output_features in the matmul so they
    # are normally greater than 2048, unless the num shards is large.
    tk = round_up_to_multiple_of_128_within_limit(k, 2048)
    tn = round_up_to_multiple_of_128_within_limit(n, 2048)
    return tm, tk, tn


def get_tuned_block_sizes(
    m: int,
    k: int,
    n: int,
    num_total_groups: int,
    num_current_groups: int,
    lhs_dtype: str,
    rhs_dtype: str,
    quant_block_size: int,
    gmm_v2_only: bool = False,
):
    """
    Retrieves optimized (TM, TK, TN) tiling parameters for the GMM kernel.
    With ``gmm_v2_only``, looks up ``GMM_V2_TUNED_BLOCK_SIZES`` alone and
    returns None on a miss.
    """
    # GMM inputs must align to tile sizes; however, tile sizes themselves
    # are often powers of 2 or mxu multiples.
    key = (
        m,
        k,
        n,
        num_total_groups,
        num_current_groups,
        str(lhs_dtype),
        str(rhs_dtype),
        quant_block_size,
    )

    if gmm_v2_only:
        return GMM_V2_TUNED_BLOCK_SIZES.get(key)
    if key not in TUNED_BLOCK_SIZES:
        default_val = get_default_gmm_block_sizes(m, k, n, num_current_groups)
        logger.debug(
            "[GMM kernel] using default block sizes for key: %s: %s", key, default_val
        )
        return default_val
    tuned_val = TUNED_BLOCK_SIZES[key]
    logger.debug("[GMM kernel] using tuned block sizes for key: %s: %s", key, tuned_val)
    return tuned_val
