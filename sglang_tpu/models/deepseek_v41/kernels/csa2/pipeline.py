# SPDX-License-Identifier: Apache-2.0
"""Overlap independent SparseCore gathers and TensorCore CSA2 query chunks."""

import functools

import jax
import jax.numpy as jnp

from .cache import gather_csa2_kv_sc
from .csa2 import csa2

# With the FP8 CSA2 kernel on v7x, H64 K5 verify is faster in one gather
# at these row counts, including when the next layer reuses the gathered KV.
# 144 rows still benefit from overlapping 96-row chunks with attention.
_SINGLE_GATHER_H64_ROWS = (192, 288, 384)
_SMALL_CHUNK = 96
_SMALL_CHUNK_MAX_TOKENS = 384


def csa2_gather_chunk_size(num_tokens: int, num_heads: int | None = None) -> int:
    # On v7x TP1 with 64 heads, 128-row chunks overlap SC gather with TC
    # attention while retaining full gathered KV for subsequent layers.
    if num_tokens > 512:
        return 128
    if num_heads == 64 and num_tokens in _SINGLE_GATHER_H64_ROWS:
        return num_tokens
    if _SMALL_CHUNK < num_tokens <= _SMALL_CHUNK_MAX_TOKENS:
        return _SMALL_CHUNK
    return num_tokens


@functools.partial(
    jax.jit,
    static_argnames=(
        "chunk_size",
        "bq",
        "scale",
        "compress_ratio",
        "deep_gather",
        "packed_operands",
    ),
)
def csa2_pipeline(
    q: jax.Array,
    words: jax.Array | tuple[jax.Array, jax.Array],
    scales: jax.Array | tuple[jax.Array, jax.Array],
    records: jax.Array,
    swa: jax.Array | tuple[jax.Array, jax.Array],
    starts: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    rope: jax.Array,
    metadata: jax.Array,
    bounds: jax.Array | None,
    counts: jax.Array,
    *,
    chunk_size: int,
    bq: int,
    scale: float,
    compress_ratio: int,
    deep_gather: bool = False,
    packed_operands: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return attention and contiguous gathered KV for subsequent layer reuse.

    Gather i+1 and attention i have independent inputs. A dependency through
    attention i-1 bounds the prefetch distance without placing either operation
    behind the other. Gather into independent arrays; a shared destination
    would serialize its writer with the preceding chunk's attention reader.
    Each attention chunk writes its output rows and copies its staged KV rows
    in place into two whole-T owners, so later layers reuse contiguous KV with
    one persistent attention launch, without a per-chunk output update or a
    KV-word concatenation after the pipeline. Only the small FP32 scale
    chunks are still joined.
    Only query boundaries become chunk-relative; SWA metadata and noncausal
    bounds retain their absolute positions, including future draft tokens.

    ``deep_gather`` selects the three-slot SparseCore gather
    (``gather_csa2_kv_sc(deep=True, live_rows=True)``).
    """
    if chunk_size < 1 or not q.shape[0]:
        raise ValueError("CSA2 pipeline requires nonempty queries and positive chunks")
    from sglang_tpu.envs import envs as tpu_envs

    exact_rows = tpu_envs.SGLANG_TPU_DSV41_CSA2_GATHER_EXACT_ROWS.get()
    dual_sc = tpu_envs.SGLANG_TPU_DSV41_CSA2_GATHER_DUAL_SC.get()
    # The deep gather skips the gathers of all-padding query rows (same bits).
    live_rows = bool(deep_gather)
    if records.shape != (q.shape[0], 512) or counts.shape != q.shape[:1]:
        raise ValueError("CSA2 pipeline requires [T,512] records and [T] counts")
    kwargs = dict(
        swa_metadata=metadata,
        swa_bounds=bounds,
        scale=scale,
        compress_ratio=compress_ratio,
        bq=bq,
        packed_operands=packed_operands,
    )
    if q.shape[0] <= chunk_size:
        gathered_words, gathered_scales = gather_csa2_kv_sc(
            words,
            scales,
            records,
            deep=deep_gather,
            exact_rows=exact_rows,
            live_rows=live_rows,
            dual_sc=dual_sc,
        )
        output = csa2(
            q,
            gathered_words,
            gathered_scales,
            swa,
            starts,
            positions,
            sink,
            rope,
            main_lengths=counts,
            **kwargs,
        )
        return output, gathered_words, gathered_scales

    scale_chunks = []
    # Every row of both owners is written by exactly one chunk. The first
    # chunk allocates them as its own outputs: XLA merges identical
    # `lax.empty` buffers across layers, then copies one layer's owners so
    # the two in-place writers stay disjoint.
    owners = None
    previous = None
    current = gather_csa2_kv_sc(
        words,
        scales,
        records[:chunk_size],
        deep=deep_gather,
        exact_rows=exact_rows,
        live_rows=live_rows,
        dual_sc=dual_sc,
    )
    for offset in range(0, q.shape[0], chunk_size):
        end = min(offset + chunk_size, q.shape[0])
        next_ids = records[end : end + chunk_size]
        if previous is not None:
            # Consume every barrier result. Gating only the small index array
            # avoids carrying the multi-GiB source pools through the barrier.
            owners, current, next_ids = jax.lax.optimization_barrier(
                (previous, current, next_ids)
            )
        elif end < q.shape[0]:
            # Otherwise the scheduler can gather chunk 1 before chunk 0 and
            # wait for both before starting the first attention invocation.
            current, next_ids = jax.lax.optimization_barrier((current, next_ids))
        following = (
            gather_csa2_kv_sc(
                words,
                scales,
                next_ids,
                deep=deep_gather,
                exact_rows=exact_rows,
                live_rows=live_rows,
                dual_sc=dual_sc,
            )
            if end < q.shape[0]
            else None
        )
        chunk_words, chunk_scales = current
        scale_chunks.append(chunk_scales)
        destinations = (
            dict(new_owners=True)
            if owners is None
            else dict(out=owners[0], kv_out=owners[1])
        )
        previous = csa2(
            q,
            chunk_words,
            chunk_scales,
            swa,
            jnp.clip(starts - offset, 0, end - offset),
            positions[offset:end],
            sink,
            rope[offset:end],
            main_lengths=counts[offset:end],
            query_offset=offset,
            **destinations,
            **kwargs,
        )
        if following is not None:
            current = following
    assert previous is not None
    output, gathered_words = previous
    return output, gathered_words, jnp.concatenate(scale_chunks)
