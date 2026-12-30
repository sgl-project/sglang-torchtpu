# SPDX-License-Identifier: Apache-2.0
"""Debug only: how often the block-union prefill path falls back to the per-query
kernel.

SGLANG_TPU_DEBUG_DSA_UNION_FALLBACK makes the sparse MLA backend hand every indexer
result that the union path could take to one custom op. The op evaluates
block_union.union_plan's fallback predicate on it (the union kernel's per-block
counts, the packed-piece budget, block alignment) and adds the outcome to a small
device buffer. The backend logs the running totals before a forward that follows an
idle gap, and at most every READ_EVERY_S seconds otherwise: a read waits for the
running forward. Every attention layer that reads an indexer result makes the same
decision. Not for serving: one extra union kernel per indexer layer.
"""

# No `from __future__ import annotations`: the op wrapper's jax.Array annotations
# are read as objects.
import logging
import time

import torch

from sglang_tpu.pallas_export import argnums, tpu_info_for_cpu_export

logger = logging.getLogger(__name__)

# Cumulative per rank: results checked, union path, fallback, and the fallbacks'
# causes (a union past UNION_CAP, pieces past the budget, a block across two
# requests); then the largest union and the largest pieces / budget (permille).
STATS = 8
# Arbitrary: a prefill forward takes ~1 s; a longer pause between forwards is idle.
IDLE_GAP_S = 3.0
READ_EVERY_S = 20.0
_OP = None
_LOGGED = {"checked": 0, "read": 0.0, "call": 0.0}


def eligible(num_tokens: int, positions: int, topk: int) -> bool:
    """Whether the union path considers a batch of this shape at all (as
    mla_sparse_fused._block_union_plan)."""
    from sglang_tpu.attention.pallas.mla_sparse import block_union
    from sglang_tpu.envs import envs

    min_tokens = envs.SGLANG_TPU_DSA_PREFILL_BLOCK_UNION_MIN_TOKENS.get()
    return (
        bool(min_tokens)
        and num_tokens >= min_tokens
        and block_union.union_supported(num_tokens, positions, topk)
    )


def fallback_stats_jax(rows, cu_q_lens, distribution, positions: int):
    """union_plan's ``ok`` for ``rows`` i32[T, K] -> (i32[6] counts, i32[2] maxima)."""
    import jax.numpy as jnp

    from sglang_tpu.attention.pallas.mla_sparse import block_union as union

    num_tokens = rows.shape[0]
    _, _, cnt = union.block_union(rows, positions=positions)
    steps = jnp.maximum((cnt + union.PIECE - 1) // union.PIECE, 1)
    budget = num_tokens // union.BLOCK * union.mean_pieces()
    ends = cu_q_lens[1:]
    followed = jnp.arange(ends.shape[0]) < distribution[2] - 1
    aligned = jnp.all(jnp.where(followed, ends % union.BLOCK == 0, True))
    over_cap = jnp.max(cnt) > union.UNION_CAP
    over_pieces = jnp.sum(steps) > budget
    ok = aligned & ~over_cap & ~over_pieces
    counts = jnp.stack([True, ok, ~ok, over_cap, over_pieces, ~aligned])
    maxima = jnp.stack([jnp.max(cnt), jnp.sum(steps) * 1000 // budget])
    return counts.astype(jnp.int32), maxima.astype(jnp.int32)


def build_fallback_op():
    global _OP
    if _OP is not None:
        return _OP
    import jax
    import jax.numpy as jnp
    from torch_tpu._internal import pallas as _torch_pallas

    op_name = "sglang_tpu_pallas::dsa_union_fallback_debug"

    def _wrapped(
        rows: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        buffer: jax.Array,
        positions: int,
    ) -> jax.Array:
        counts, maxima = fallback_stats_jax(rows, cu_q_lens, distribution, positions)
        return jnp.concatenate([buffer[:6] + counts, jnp.maximum(buffer[6:], maxima)])

    (buffer_argnum,) = argnums(_wrapped, "buffer")
    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{op_name}",
        static_argnums=argnums(_wrapped, "positions"),
        donate_argnums=(buffer_argnum,),
        input_output_aliases={buffer_argnum: 0},
        warn_deprecated=False,
    )

    @torch.library.custom_op(op_name, mutates_args=("buffer",), device_types=["tpu"])
    def custom_op(
        rows: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        buffer: torch.Tensor,
        positions: int,
    ) -> None:
        with tpu_info_for_cpu_export():
            jax_kernel(rows, cu_q_lens, distribution, buffer, positions)

    _OP = custom_op
    return _OP


def log_totals(buffer: torch.Tensor) -> None:
    """Eager, before a forward: log the running totals when they changed, after an
    idle gap or READ_EVERY_S since the last read."""
    now = time.monotonic()
    idle = now - _LOGGED["call"] > IDLE_GAP_S
    _LOGGED["call"] = now
    if not idle and now - _LOGGED["read"] < READ_EVERY_S:
        return
    _LOGGED["read"] = now
    try:
        stats = buffer.cpu().tolist()
    except RuntimeError:
        # Precompile warmups leave the buffer behind a program that never ran.
        return
    if not stats[0] or _LOGGED["checked"] == stats[0]:
        return
    _LOGGED["checked"] = stats[0]
    logger.info(
        "[dsa-union-fallback] checked %d union %d fallback %d (cap %d, pieces %d, "
        "unaligned %d) max union %d max pieces %d permille of budget",
        *stats,
    )
