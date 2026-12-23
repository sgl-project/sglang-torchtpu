# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_CHUNK_GRID: the grid chunked-prefill cuts land on.

Core floors every chunk end to the KV page, so a pass with work waiting leaves up
to a page of its chunk budget unspent (the sub-page cut floor). A request's next
chunk can resume mid-page in its own page: the allocator continues from the
request's last slot, positions, compressor rows, SWA windows and decoder replay
are per token, and radix insert keeps the unaligned tail private. The grid stays
even because a request starting on a fresh slot (encoder SWA replay reset) needs
an even cached prefix: its ratio-2 pair ring was cleared. A continuation keeps its
slot, but re-admission after a retraction re-matches the tree, which is page-aligned.

Every site that cuts a chunk takes the grid from here, so they agree: core's
new-request cut and the attention work cap use chunk_grid; core's hold-back
limit, the SPF admission reserve and the SRPT holder limit use reserve_grid,
which is the sub-page grid only under SGLANG_TPU_RAW_CHUNK_BILLING.
"""

from __future__ import annotations

from sglang_tpu.envs import envs


def chunk_grid(page_size: int) -> int:
    """The chunk cut grid for this page size: the page unless the env sets a divisor."""
    grid = envs.SGLANG_TPU_CHUNK_GRID.get()
    if not grid or grid == page_size:
        return page_size
    if grid < 2 or grid % 2 or page_size % grid:
        raise ValueError(
            f"SGLANG_TPU_CHUNK_GRID={grid} must be an even divisor of page_size={page_size}"
        )
    return grid


def reserve_grid(page_size: int) -> int:
    """The grid for a limit that keeps budget for other requests (hold-back, SPF
    reserve, SRPT holder limit). Page billing charges a continuation its
    page-ceiled extend, so a sub-page limit would spend the room it kept."""
    if envs.SGLANG_TPU_RAW_CHUNK_BILLING.get():
        return chunk_grid(page_size)
    return page_size
