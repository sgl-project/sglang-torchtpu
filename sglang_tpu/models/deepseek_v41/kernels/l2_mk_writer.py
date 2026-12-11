# SPDX-License-Identifier: Apache-2.0
"""Local writer of a Layout-2 verify segment's new SWA rows (l2_mk_program).

The segment kernel reads every layer's SWA pages and returns this step's rows;
this writer then puts them into the pages, in the same program, aliasing the
donated pools. It does no remote DMA: XLA copies an operand a remote-DMA kernel
aliases (F-0134), but updates a plain local scatter in place.

Same pool update as the unfused path's ``ops/csa2.publish_swa``
(``paged_swa.write_swa_pages``): row ``r`` of ``rows`` goes to token slot
``records[r]`` of the ``[pages, 64, 512]`` BF16 pages; slots on the null page
(< 64), past the pages and negative ones (padding rows, -1) are dropped; valid
slots are unique. Every layer of a segment writes the same ``records``.
"""

import jax
import jax.numpy as jnp


def write_swa_rows(pages: jax.Array, records: jax.Array, rows: jax.Array) -> jax.Array:
    """``pages`` [P, S, 512] bf16 with ``rows`` [T, 512] at ``records`` [T] i32."""
    num_pages, page_size = pages.shape[0], pages.shape[1]
    valid = (records >= page_size) & (records < num_pages * page_size)
    # Index the page-shaped pool as is: reshaping the whole pool can break
    # its aliasing (paged_swa.write_swa_pages keeps the same owner).
    # Dropped rows get distinct out-of-range pages, so every index is unique.
    dropped = num_pages + jnp.arange(records.shape[0], dtype=records.dtype)
    page = jnp.where(valid, records // page_size, dropped)
    slot = jnp.where(valid, records % page_size, 0)
    return pages.at[page, slot].set(
        rows.astype(pages.dtype), mode="drop", unique_indices=True
    )


def _write_sparsecore(pools, records, rows):
    """The unfused path's SparseCore writer, one publish plan for the segment
    (every layer writes the same records into same-shaped pages)."""
    from sglang_tpu.models.deepseek_v41.kernels import paged_swa

    plan = paged_swa.swa_publish_plan(pools[0], records)
    return [
        paged_swa.write_swa_pages(pool, records, rows[i], plan=plan)
        for i, pool in enumerate(pools)
    ]


def write_segment_rows(pools, records: jax.Array, rows: jax.Array, *, impl: str):
    """New ``pools`` (one [P, 64, 512] page buffer per layer) with ``rows``
    [L, T, 512] written at ``records`` [T]."""
    if len(pools) != rows.shape[0]:
        raise ValueError(f"{len(pools)} pools for {rows.shape[0]} layers of rows")
    # Every read of the old pages (the segment kernel's) finishes before the
    # write; otherwise XLA keeps the old pool alive and copies it.
    pools, rows = jax.lax.optimization_barrier((list(pools), rows))
    if impl == "sparsecore":
        return _write_sparsecore(pools, records, rows)
    if impl != "xla":
        raise ValueError(f"unknown SWA row writer {impl!r}")
    return [write_swa_rows(pool, records, rows[i]) for i, pool in enumerate(pools)]
