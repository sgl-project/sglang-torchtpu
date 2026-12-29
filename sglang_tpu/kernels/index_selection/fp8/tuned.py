# Adapted from vllm-project/vllm-torchtpu (Apache-2.0).
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TPU v7 tiles and pipeline depths for the packed FP8 indexer."""

import math
from dataclasses import astuple, dataclass

from sglang_tpu.pallas_export import get_tpu_info_or_none


@dataclass(frozen=True)
class PagedMQAConfig:
    """Paged MQA tiles and pipeline depths."""

    query_tile: int = 8
    key_tile: int = 16384
    issue_depth: int = 4
    key_buffers: int = 4

    def __post_init__(self):
        if any(type(value) is not int or value < 1 for value in astuple(self)):
            raise ValueError(
                "Paged MQA tiles and issue_depth must be positive integers"
            )
        if self.key_buffers < 2:
            raise ValueError("Paged MQA needs at least two K buffers to overlap DMA")


# TPU v7, H32/D128, transposed packed FP8 pages.
PACKED_FP8_MQA_CONFIG = PagedMQAConfig(6, 65536, 10, 4)
# Prefill query tile: 8 queries x 32 heads fill all 256 MXU rows (vs 192 at 6).
PACKED_FP8_PREFILL_QUERY_TILE = 8
# Bound short-output padding to one tile; 4K is the smallest measured choice.
PACKED_FP8_DENSE_MIN_KEY_TILE = 4096

_DEFAULT_MXU_COLUMNS = 256
_DEFAULT_SUBLANES = 8


def paged_mqa_key_tile(width: int, page_size: int, cap: int) -> int:
    """Balance tiles at the device MXU-column granularity."""
    info = get_tpu_info_or_none()
    mxu_cols = info.mxu_column_size if info is not None else _DEFAULT_MXU_COLUMNS
    alignment = math.lcm(page_size, mxu_cols)
    cap = max(alignment, cap // alignment * alignment)
    tiles = max(1, (width + cap - 1) // cap)
    tile = (width + tiles * alignment - 1) // (tiles * alignment) * alignment
    return max(min(cap, PACKED_FP8_DENSE_MIN_KEY_TILE), tile)


def paged_mqa_query_tile(query_size: int, heads: int) -> int:
    """Bound queries by the MXU footprint and head-reduction sublanes."""
    info = get_tpu_info_or_none()
    if info is None:
        return min(query_size, _DEFAULT_SUBLANES, max(1, _DEFAULT_MXU_COLUMNS // heads))
    return min(query_size, info.num_sublanes, max(1, info.mxu_column_size // heads))
