# SPDX-License-Identifier: Apache-2.0
# Quaternary-search top-k/top-p/min-p filtering. The bit-descent search is
# adapted from https://github.com/vllm-project/tpu-inference
# tpu_inference/layers/common/binary_search.py (itself from T5X).
# Copyright 2024 The T5X Authors. Apache-2.0.
"""Sort-free distribution filtering for TPU sampling.

The torch fallback (`top_k_top_p_min_p_sampling_from_probs_torch`) needs a
full-vocabulary sort plus boolean-mask scatters, which run eagerly on TPU at
~415 ms per decode step. This module finds the same cutoffs by a 15-round
quaternary (4-way) search over float32 bit patterns — resolving 2 bits per
round by probing three thresholds in one HBM pass over the vocabulary —
exported as ONE compiled XLA program via `cpu_export_jax_op`.

All three filters are lower bounds on one per-row cutoff. Top-k and top-p
predicates each hold on a prefix of the threshold axis, so the largest
threshold satisfying either is `max(top_k_cutoff, top_p_cutoff)` — exactly
what ANDing the two masks needs — and one search with the OR'd predicate
finds it. min-p contributes `max_prob * min_p` through a plain `maximum`.

Probabilities are non-negative and below 2.0, so their int32 bit patterns
are already ordered like their values, bit 31 (sign) is never set, and
neither is bit 30 (the exponent bit marking |x| >= 2): descending bits 29..0
reaches every representable cutoff without sign-flip or finiteness handling.

Semantics match the torch reference up to ties: the cutoff keeps every value
tied with the boundary, where a sort breaks ties arbitrarily. min-p uses the
global max probability as its reference, same as the torch path. A row whose
filters are all unreachable (`top_p == 1.0` with row mass rounding under 1.0,
`top_k >= vocab`) finds no passing threshold and keeps a cutoff of 0.0, which
keeps the whole row — no special-casing needed.
"""

# NOTE: no `from __future__ import annotations` here — torch_tpu's
# _infer_static_argnums identifies tensor args by `annotation is jax.Array`,
# which requires evaluated (non-string) annotations on `_wrapped`.
from collections.abc import Callable
from typing import Optional

import torch

from sglang_tpu.row_pad import pad_rows, row_bucket

_TPU_FILTER_PROBS_OP: Optional[Callable] = None


def quaternary_search_jax(
    count_passing: Callable,
    batch_size: int,
    *,
    num_bits: int = 30,
    signed: bool = False,
    key_dtype=None,
):
    """Find the largest key per row satisfying a monotone predicate, 2 bits/round.

    ``count_passing(q1, q2, q3)`` receives three ascending probes (each shape
    ``[batch_size]`` in ``key_dtype``) and returns per row how many pass, as
    ``int32`` in ``{0, 1, 2, 3}``. Because the predicate is non-increasing,
    the count directly selects the quarter for the next two bits.
    """
    import jax.numpy as jnp
    from jax import lax

    if key_dtype is None:
        key_dtype = jnp.int32
    if not jnp.issubdtype(key_dtype, jnp.signedinteger):
        raise ValueError(f"key_dtype must be a signed integer dtype, got {key_dtype}")
    dtype_bits = min(jnp.iinfo(key_dtype).bits, 32)
    max_bits = dtype_bits if signed else dtype_bits - 1
    if num_bits <= 0 or num_bits % 2 != 0 or num_bits > max_bits:
        raise ValueError(
            f"num_bits must be an even integer in [2, {max_bits}], got {num_bits}"
        )

    # Round 0 resolves the top two bits. A signed search starts two quarters
    # below zero (-2^shift, 0, +2^shift) so every probe stays inside key_dtype.
    first_quarter = -2 if signed else 0
    init_shift = num_bits - 2
    init_probes = tuple(
        jnp.full((batch_size,), (first_quarter + i) << init_shift, dtype=key_dtype)
        for i in (1, 2, 3)
    )
    prefix = (
        count_passing(*init_probes) + jnp.int32(first_quarter)
    ) << jnp.int32(init_shift)

    num_remaining = num_bits // 2 - 1

    def _step(round_idx, bits):
        shift = jnp.int32(num_bits - 4) - jnp.int32(2) * jnp.int32(round_idx)
        q1 = (bits | jnp.left_shift(jnp.int32(1), shift)).astype(key_dtype)
        q2 = (bits | jnp.left_shift(jnp.int32(2), shift)).astype(key_dtype)
        q3 = (bits | jnp.left_shift(jnp.int32(3), shift)).astype(key_dtype)
        return bits | jnp.left_shift(count_passing(q1, q2, q3), shift)

    if num_remaining > 0:
        prefix = lax.fori_loop(jnp.int32(0), jnp.int32(num_remaining), _step, prefix)
    return prefix.astype(key_dtype)


def _get_tpu_filter_probs_op() -> Callable:
    """Create the fused top-k/top-p/min-p probability-mask op once per process.
    Registration stays lazy so non-TPU sampling does not import JAX."""

    global _TPU_FILTER_PROBS_OP
    if _TPU_FILTER_PROBS_OP is not None:
        return _TPU_FILTER_PROBS_OP

    import jax
    import jax.numpy as jnp
    from jax import lax

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    # Cutoffs live in [0, 2), where only bits 29..0 of the pattern vary (15 rounds).
    search_bits = 30

    def _wrapped(
        probs: jax.Array,  # [bs, vocab] float32, rows sum to ~1
        top_ks: jax.Array,  # [bs] int32 (TOP_K_ALL when disabled)
        top_ps: jax.Array,  # [bs] float32 (>= 1 means disabled)
        min_ps: jax.Array,  # [bs] float32 (0 means disabled)
        need_top_k: int,
        need_top_p: int,
        need_min_p: int,
    ) -> jax.Array:
        probs = probs.astype(jnp.float32)
        batch_size, vocab_size = probs.shape

        if need_top_k:
            # SamplingParams.verify rejects top_k < 1 and normalizes
            # "disabled" to TOP_K_ALL, so clipping covers the disabled case
            # and any zero-padded ghost row in one op.
            k = jnp.clip(top_ks, 1, vocab_size)

        def _probe_passes(bits):
            threshold = lax.bitcast_convert_type(bits, jnp.float32)
            kept = probs >= threshold[:, None]
            enough = None
            if need_top_k:
                enough = jnp.sum(kept, axis=-1, dtype=jnp.int32) >= k
            if need_top_p:
                # Require non-empty support so top_p == 0.0 retains the max
                # token(s) rather than passing an empty set at threshold ~2.0.
                enough_mass = (
                    jnp.sum(jnp.where(kept, probs, 0.0), axis=-1) >= top_ps
                ) & jnp.any(kept, axis=-1)
                enough = enough_mass if enough is None else enough | enough_mass
            return enough

        def _count_passing(q1, q2, q3):
            return (
                _probe_passes(q1).astype(jnp.int32)
                + _probe_passes(q2).astype(jnp.int32)
                + _probe_passes(q3).astype(jnp.int32)
            )

        cutoff = jnp.zeros(batch_size, dtype=jnp.float32)
        if need_top_k or need_top_p:
            cutoff_bits = quaternary_search_jax(
                _count_passing, batch_size, num_bits=search_bits
            )
            cutoff = lax.bitcast_convert_type(cutoff_bits, jnp.float32)
        if need_min_p:
            cutoff = jnp.maximum(cutoff, jnp.max(probs, axis=-1) * min_ps)
        return jnp.where(probs >= cutoff[:, None], probs, 0.0)

    op = cpu_export_jax_op("sglang_tpu_pallas::filter_probs", _wrapped)

    def _fake(
        probs: torch.Tensor,
        top_ks: torch.Tensor,
        top_ps: torch.Tensor,
        min_ps: torch.Tensor,
        need_top_k: int,
        need_top_p: int,
        need_min_p: int,
    ):
        del top_ks, top_ps, min_ps, need_top_k, need_top_p, need_min_p
        return probs.new_empty(probs.shape, dtype=torch.float32)

    op.register_fake(_fake)
    _TPU_FILTER_PROBS_OP = op
    return op


def tpu_filter_probs(
    probs: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    need_top_k: bool,
    need_top_p: bool,
    need_min_p: bool,
) -> torch.Tensor:
    """Zero out probabilities excluded by top-k/top-p/min-p, without sorting.
    The result is unnormalized; `torch.multinomial` renormalizes internally."""

    if probs.device.type != "tpu":
        raise ValueError(f"tpu_filter_probs requires a TPU tensor, got {probs.device}")
    if probs.ndim != 2:
        raise ValueError(f"tpu_filter_probs expects a 2D tensor, got {probs.shape}")
    # The exported op compiles once per argument shape: bucket rows to a power
    # of two. Ghost rows: zero probs, k=0 (clipped to 1), top_p=1, min_p=0.
    rows = probs.shape[0]
    bucket = row_bucket(rows)
    filtered = _get_tpu_filter_probs_op()(
        pad_rows(probs.float(), bucket),
        pad_rows(top_ks.to(torch.int32), bucket),
        pad_rows(top_ps.float(), bucket, fill=1.0),
        pad_rows(min_ps.float(), bucket),
        int(need_top_k),
        int(need_top_p),
        int(need_min_p),
    )
    return filtered if bucket == rows else filtered[:rows]
