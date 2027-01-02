# SPDX-License-Identifier: Apache-2.0
"""FlashNucleus: lane-parallel certified sampling monoid and exact fallback.

Targets unsharded LM heads (TP=1 or DP+EP MoE serving) where writing full
``[B, V]`` logits to HBM dominates sampling latency. Accumulates a single-pass
associative monoid across TPU's 128 native vector lanes (``j % 128 == lane``)
and falls back selectively in 8-row micro-batches via exact quaternary search
for uncertified (flat / high-temperature) rows.
"""

from __future__ import annotations

import logging

import jax
import jax.numpy as jnp
from jax import lax

from sglang_tpu.kernels.sharded_quaternary_sampling import (
    INT32_MAX,
    SAMPLING_EPS,
    gumbel_from_uniform,
    monotonic_int_keys,
    threefry2x32_uniform,
)
from sglang_tpu.pallas_export import get_tpu_info_or_none
from sglang_tpu.sampling_mask import quaternary_search_jax

logger = logging.getLogger(__name__)
_WARNED_FALLBACK_KEYS: set[tuple] = set()

LOG2E = 1.4426950408889634
NEG_INF = -1e30
LANE_WIDTH = 128
SUBLANE_WIDTH = 8
# 4 candidates per 128-lane bucket (512 local candidates) reduces lane
# collisions on frequency-ordered SentencePiece vocabularies.
DEFAULT_K_LANE = 4
CERT_PROB_MARGIN = 1e-5
_UCAND_SEED_SALT = 0x517CC1B7

ShardMonoid = tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]


def _apply_logit_postprocess(
    z: jax.Array,
    *,
    scale: float,
    soft_cap: float | None,
) -> jax.Array:
    """Apply ``logit_scale`` then ``final_logit_softcapping`` in float32,
    matching SGLang's LogitsProcessor order."""
    z_out = z.astype(jnp.float32)
    if scale != 1.0:
        z_out = z_out * jnp.float32(scale)
    if soft_cap is not None:
        z_out = jnp.float32(soft_cap) * jnp.tanh(z_out * jnp.float32(1.0 / soft_cap))
    return z_out


def _project_logits(
    x: jax.Array,
    weight: jax.Array,
    *,
    weight_transposed: bool,
    scale: float,
    soft_cap: float | None,
) -> jax.Array:
    dims = (((1,), (0,)), ((), ())) if weight_transposed else (((1,), (1,)), ((), ()))
    z = lax.dot_general(x, weight, dims, preferred_element_type=jnp.float32)
    return _apply_logit_postprocess(z, scale=scale, soft_cap=soft_cap)


def flash_nucleus_shard_xla(
    logits: jax.Array,
    inv_temp: jax.Array,
    num_padding: int,
    *,
    k_lane: int = DEFAULT_K_LANE,
    with_gumbel: bool = False,
    seed0: jax.Array | None = None,
    seed1: jax.Array | None = None,
) -> ShardMonoid:
    """Pure-JAX lane-parallel certified monoid over pre-projected logits."""
    if k_lane < 1:
        raise ValueError(f"k_lane must be >= 1, got {k_lane}")
    batch_size, vocab_size = logits.shape
    valid_v = vocab_size - num_padding
    cols = jnp.arange(vocab_size, dtype=jnp.int32)[None, :]
    is_valid_col = cols < valid_v
    raw = logits.astype(jnp.float32) * inv_temp[:, None]
    is_valid = is_valid_col & jnp.isfinite(raw)
    z_f32 = jnp.where(is_valid, raw, -jnp.inf)
    z_monoid = jnp.where(is_valid, raw, jnp.float32(NEG_INF))

    m_s = jnp.max(z_f32, axis=-1)
    safe_m = jnp.where(jnp.isfinite(m_s), m_s, jnp.float32(0.0))
    l_s = jnp.sum(
        jnp.where(is_valid, jnp.exp2((z_f32 - safe_m[:, None]) * LOG2E), jnp.float32(0.0)),
        axis=-1,
    )
    has_valid = jnp.any(is_valid, axis=-1)
    gid_s = jnp.where(
        has_valid, jnp.argmax(z_f32, axis=-1).astype(jnp.int32), jnp.int32(0)
    )

    tail = vocab_size % LANE_WIDTH
    z_pad = (
        jnp.pad(
            z_monoid, ((0, 0), (0, LANE_WIDTH - tail)), constant_values=jnp.float32(NEG_INF)
        )
        if tail
        else z_monoid
    )
    n_stripes = z_pad.shape[1] // LANE_WIDTH
    z3 = z_pad.reshape(batch_size, n_stripes, LANE_WIDTH)
    lane_iota = jnp.arange(LANE_WIDTH, dtype=jnp.int32)[None, :]
    s_iota = jnp.arange(n_stripes, dtype=jnp.int32)[None, :, None]
    cur = z3
    cv_list, ci_list = [], []
    for _ in range(k_lane):
        idx = jnp.argmax(cur, axis=1).astype(jnp.int32)
        val = jnp.take_along_axis(cur, idx[:, None, :], axis=1)[:, 0, :]
        cid = jnp.where(
            val > jnp.float32(NEG_INF * 0.5),
            idx * LANE_WIDTH + lane_iota,
            jnp.int32(-1),
        )
        cv_list.append(val)
        ci_list.append(cid)
        cur = jnp.where(s_iota == idx[:, None, :], jnp.float32(NEG_INF), cur)
    th_s = jnp.max(cur, axis=(1, 2))
    cv_s = jnp.concatenate(cv_list, axis=-1)
    ci_s = jnp.concatenate(ci_list, axis=-1)

    if with_gumbel:
        assert seed0 is not None and seed1 is not None
        row_iota = jnp.arange(batch_size, dtype=jnp.uint32)[:, None]
        u = threefry2x32_uniform(
            seed0.astype(jnp.uint32)[:, None],
            seed1.astype(jnp.uint32)[:, None],
            cols.astype(jnp.uint32),
            row_iota,
        )
        noisy = jnp.where(
            is_valid, z_f32 - safe_m[:, None] + gumbel_from_uniform(u), -jnp.inf
        )
        gv_s = jnp.max(noisy, axis=-1)
        gi_s = jnp.where(
            has_valid, jnp.argmax(noisy, axis=-1).astype(jnp.int32), jnp.int32(0)
        )
    else:
        gv_s = jnp.full((batch_size,), NEG_INF, dtype=jnp.float32)
        gi_s = jnp.zeros((batch_size,), dtype=jnp.int32)
    return m_s, l_s, th_s, gid_s, cv_s, ci_s, gv_s, gi_s


def flash_nucleus_sample_from_monoid(
    m_star: jax.Array,
    l_star: jax.Array,
    theta_cert: jax.Array,
    greedy_id: jax.Array,
    cand_vals: jax.Array,
    cand_ids: jax.Array,
    gumbel_id: jax.Array,
    temperatures: jax.Array,
    top_k: jax.Array,
    top_p: jax.Array,
    seed0: jax.Array,
    seed1: jax.Array,
    *,
    has_gumbel: bool = False,
    total_vocab: int,
) -> tuple[jax.Array, jax.Array]:
    """Sample exact tokens and per-row certification mask from monoid.

    Uses unrenormalized full-vocabulary probabilities for ``top_k`` and
    ``top_p`` intersection, matching SGLang's ``tpu_filter_probs`` semantics.
    """
    batch_size, k_width = cand_vals.shape
    neg_vals, s_ids = lax.sort_key_val(
        -cand_vals, cand_ids, dimension=-1, is_stable=True
    )
    s_vals = -neg_vals
    finite_max = jnp.isfinite(m_star) & (m_star > jnp.float32(NEG_INF * 0.5))
    safe_m = jnp.where(finite_max, m_star, jnp.float32(0.0))
    safe_l = jnp.maximum(l_star, jnp.float32(1e-30))
    valid = (s_vals > theta_cert[:, None]) & (s_ids >= 0) & finite_max[:, None]
    s_probs_global = jnp.where(
        valid,
        jnp.exp2((s_vals - safe_m[:, None]) * LOG2E) / safe_l[:, None],
        jnp.float32(0.0),
    )
    m_cert = jnp.sum(s_probs_global, axis=-1)
    n_cert = jnp.sum(valid.astype(jnp.int32), axis=-1)

    is_greedy = temperatures < SAMPLING_EPS
    has_topk = (top_k > 0) & (top_k < total_vocab)
    has_topp = top_p < 1.0
    is_pure_temp = (~is_greedy) & (~has_topk) & (~has_topp)

    # All valid tokens lie in C_> when theta_cert <= NEG_INF / 2 and at least one
    # candidate is valid. Otherwise certify whenever either active filter's cutoff
    # is guaranteed to lie strictly above theta_cert (unrenormalized intersection).
    all_in_cand = (theta_cert <= jnp.float32(NEG_INF * 0.5)) & (n_cert > 0)
    cert_topk = has_topk & (all_in_cand | (n_cert >= top_k))
    cert_topp = has_topp & (
        all_in_cand | (m_cert >= (top_p + jnp.float32(CERT_PROB_MARGIN)))
    )
    cert_pure = is_pure_temp & jnp.bool_(has_gumbel)
    certified = finite_max & (is_greedy | cert_pure | cert_topk | cert_topp)

    rows = jnp.arange(batch_size)
    k_idx = jnp.clip(top_k - 1, 0, k_width - 1)
    k_cut = s_vals[rows, k_idx]
    keep_k = jnp.where(
        has_topk[:, None], valid & (s_vals >= k_cut[:, None]), valid
    )

    cs = jnp.cumsum(s_probs_global, axis=-1)
    ge_mask = (cs >= top_p[:, None]) & valid
    any_ge = jnp.any(ge_mask, axis=-1)
    first_ge = jnp.argmax(ge_mask, axis=-1)
    p_cut = jnp.where(any_ge, s_probs_global[rows, first_ge], jnp.float32(0.0))
    keep_p = jnp.where(
        has_topp[:, None], keep_k & (s_probs_global >= p_cut[:, None]), keep_k
    )
    final_logits = jnp.where(keep_p, s_vals - safe_m[:, None], -jnp.inf)

    u_cand = threefry2x32_uniform(
        seed0.astype(jnp.uint32)[:, None] ^ jnp.uint32(_UCAND_SEED_SALT),
        seed1.astype(jnp.uint32)[:, None],
        jnp.arange(k_width, dtype=jnp.uint32)[None, :],
        jnp.arange(batch_size, dtype=jnp.uint32)[:, None],
    )
    win_col = jnp.argmax(final_logits + gumbel_from_uniform(u_cand), axis=-1)
    sampled_tok = s_ids[rows, win_col]
    if has_gumbel:
        sampled_tok = jnp.where(is_pure_temp, gumbel_id, sampled_tok)
    safe_greedy = jnp.where(
        (greedy_id < 0) | (greedy_id == jnp.int32(INT32_MAX)), jnp.int32(0), greedy_id
    )
    valid_draw = (~is_greedy) & finite_max & (sampled_tok >= 0) & jnp.any(keep_p, axis=-1)
    if has_gumbel:
        valid_draw = valid_draw | (is_pure_temp & finite_max & (gumbel_id >= 0))
    return jnp.where(valid_draw, sampled_tok, safe_greedy).astype(jnp.int32), certified


def _exact_fallback_chunk(
    x_c: jax.Array,
    weight: jax.Array,
    temps_c: jax.Array,
    topk_c: jax.Array,
    topp_c: jax.Array,
    seed0_c: jax.Array,
    seed1_c: jax.Array,
    row_ids_c: jax.Array,
    num_padding: int,
    *,
    weight_transposed: bool,
    scale: float,
    soft_cap: float | None,
) -> jax.Array:
    """Exact full-vocab quaternary-search fallback on one <=8-row micro-batch."""
    z = _project_logits(
        x_c, weight, weight_transposed=weight_transposed, scale=scale, soft_cap=soft_cap
    )
    chunk_rows, vocab_size = z.shape
    valid_v = vocab_size - num_padding
    cols = jnp.arange(vocab_size, dtype=jnp.int32)
    is_valid_col = cols < valid_v
    z_clean = jnp.where(is_valid_col[None, :] & jnp.isfinite(z), z, -jnp.inf)

    has_valid = jnp.any(jnp.isfinite(z_clean), axis=-1)
    greedy_tok = jnp.where(
        has_valid, jnp.argmax(z_clean, axis=-1).astype(jnp.int32), jnp.int32(0)
    )
    is_greedy = (temps_c < SAMPLING_EPS) | (~has_valid)
    inv_t = jnp.where(is_greedy, jnp.float32(1.0), jnp.float32(1.0) / temps_c)
    scaled = z_clean * inv_t[:, None]
    row_max = jnp.max(scaled, axis=-1)
    safe_rmax = jnp.where(jnp.isfinite(row_max), row_max, jnp.float32(0.0))
    shifted = scaled - safe_rmax[:, None]

    # Intersect top_k and top_p on unrenormalized full-vocab probabilities.
    valid = jnp.isfinite(scaled)
    has_topk = (topk_c > 0) & (topk_c < valid_v)
    has_topp = topp_c < 1.0
    keys = jnp.where(
        valid, monotonic_int_keys(scaled), jnp.int32(jnp.iinfo(jnp.int32).min)
    )
    probs = jnp.where(valid, jax.nn.softmax(shifted, axis=-1), jnp.float32(0.0))
    zeros = jnp.zeros_like(probs)
    k_target = jnp.where(has_topk, topk_c, jnp.int32(valid_v))
    p_target = jnp.maximum(topp_c, jnp.finfo(jnp.float32).tiny)

    def _probe_passes(q: jax.Array) -> jax.Array:
        kept = valid & (keys >= q[:, None])
        pass_k = has_topk & (jnp.sum(kept.astype(jnp.int32), axis=-1) >= k_target)
        pass_p = has_topp & (
            jnp.sum(jnp.where(kept, probs, zeros), axis=-1) >= p_target
        )
        return pass_k | pass_p

    def _count_passing(q1: jax.Array, q2: jax.Array, q3: jax.Array) -> jax.Array:
        return (
            _probe_passes(q1).astype(jnp.int32)
            + _probe_passes(q2).astype(jnp.int32)
            + _probe_passes(q3).astype(jnp.int32)
        )

    cutoff = quaternary_search_jax(
        _count_passing, chunk_rows, num_bits=32, signed=True, key_dtype=jnp.int32
    )
    keep = jnp.where(
        (has_topk | has_topp)[:, None], valid & (keys >= cutoff[:, None]), valid
    )
    masked = jnp.where(keep, shifted, -jnp.inf)

    u = threefry2x32_uniform(
        seed0_c.astype(jnp.uint32)[:, None] ^ jnp.uint32(0x9E3779B9),
        seed1_c.astype(jnp.uint32)[:, None],
        cols[None, :].astype(jnp.uint32),
        row_ids_c[:, None].astype(jnp.uint32),
    )
    sampled = jnp.argmax(masked + gumbel_from_uniform(u), axis=-1).astype(jnp.int32)
    return jnp.where(is_greedy | (~jnp.any(keep, axis=-1)), greedy_tok, sampled)


def _exact_microbatched_fallback(
    x: jax.Array,
    weight: jax.Array,
    temperatures: jax.Array,
    top_k: jax.Array,
    top_p: jax.Array,
    seed0: jax.Array,
    seed1: jax.Array,
    num_padding: int,
    fast_tok: jax.Array,
    cert: jax.Array,
    *,
    weight_transposed: bool,
    scale: float,
    soft_cap: float | None,
) -> jax.Array:
    """Micro-batched selective exact fallback (<= 8 rows per chunk)."""
    batch_size, hidden_size = x.shape
    m_fb = min(batch_size, SUBLANE_WIDTH)
    b_fb = ((batch_size + m_fb - 1) // m_fb) * m_fb
    pad = b_fb - batch_size
    row_ids = jnp.arange(b_fb, dtype=jnp.int32)

    if pad > 0:
        x_p = jnp.pad(x, ((0, pad), (0, 0)))
        t_p = jnp.pad(temperatures, ((0, pad),), constant_values=0.0)
        k_p = jnp.pad(top_k, ((0, pad),), constant_values=0)
        p_p = jnp.pad(top_p, ((0, pad),), constant_values=1.0)
        s0_p = jnp.pad(seed0, ((0, pad),), constant_values=0)
        s1_p = jnp.pad(seed1, ((0, pad),), constant_values=0)
        ft_p = jnp.pad(fast_tok, ((0, pad),), constant_values=0)
        c_p = jnp.pad(cert, ((0, pad),), constant_values=True)
    else:
        x_p, t_p, k_p, p_p = x, temperatures, top_k, top_p
        s0_p, s1_p, ft_p, c_p = seed0, seed1, fast_tok, cert

    n_chunks = b_fb // m_fb
    xs = (
        x_p.reshape(n_chunks, m_fb, hidden_size),
        t_p.reshape(n_chunks, m_fb),
        k_p.reshape(n_chunks, m_fb),
        p_p.reshape(n_chunks, m_fb),
        s0_p.reshape(n_chunks, m_fb),
        s1_p.reshape(n_chunks, m_fb),
        row_ids.reshape(n_chunks, m_fb),
        ft_p.reshape(n_chunks, m_fb),
        c_p.reshape(n_chunks, m_fb),
    )

    def _scan_body(_carry, chunk):
        x_c, t_c, k_c, p_c, s0_c, s1_c, rid_c, ft_c, c_c = chunk
        tok_c = lax.cond(
            jnp.all(c_c),
            lambda _: ft_c,
            lambda _: jnp.where(
                c_c,
                ft_c,
                _exact_fallback_chunk(
                    x_c,
                    weight,
                    t_c,
                    k_c,
                    p_c,
                    s0_c,
                    s1_c,
                    rid_c,
                    num_padding,
                    weight_transposed=weight_transposed,
                    scale=scale,
                    soft_cap=soft_cap,
                ),
            ),
            None,
        )
        return None, tok_c

    _, out_chunks = lax.scan(_scan_body, None, xs)
    return out_chunks.reshape(b_fb)[:batch_size]


def _compute_local_monoid(
    x: jax.Array,
    weight: jax.Array,
    inv_temp: jax.Array,
    num_padding: int,
    *,
    weight_transposed: bool,
    use_pallas: bool,
    k_lane: int,
    scale: float,
    soft_cap: float | None,
    with_gumbel: bool,
    seed0: jax.Array,
    seed1: jax.Array,
) -> ShardMonoid:
    """Dispatch LM-head projection + monoid to Pallas or fused XLA."""
    from sglang_tpu.kernels.flash_nucleus.pallas_kernel import (
        flash_nucleus_shard_pallas,
        is_pallas_supported,
    )

    vocab_size = weight.shape[1] if weight_transposed else weight.shape[0]
    has_tpu_target = get_tpu_info_or_none() is not None
    pallas_supported = is_pallas_supported(
        x.shape[1], vocab_size, weight.dtype, x_dtype=x.dtype
    )
    if use_pallas and has_tpu_target and not pallas_supported:
        warn_key = (x.shape[1], vocab_size, str(x.dtype), str(weight.dtype))
        if warn_key not in _WARNED_FALLBACK_KEYS:
            _WARNED_FALLBACK_KEYS.add(warn_key)
            logger.warning(
                "FlashNucleus Pallas kernel does not support hidden=%d vocab=%d "
                "x_dtype=%s weight_dtype=%s; falling back to XLA monoid.",
                x.shape[1],
                vocab_size,
                x.dtype,
                weight.dtype,
            )
    if use_pallas and has_tpu_target and pallas_supported:
        return flash_nucleus_shard_pallas(
            x,
            weight,
            inv_temp,
            num_padding,
            weight_transposed=weight_transposed,
            k_lane=k_lane,
            scale=scale,
            soft_cap=soft_cap,
            with_gumbel=with_gumbel,
            seed0=seed0 if with_gumbel else None,
            seed1=seed1 if with_gumbel else None,
        )
    z_local = _project_logits(
        x, weight, weight_transposed=weight_transposed, scale=scale, soft_cap=soft_cap
    )
    return flash_nucleus_shard_xla(
        z_local,
        inv_temp,
        num_padding,
        k_lane=k_lane,
        with_gumbel=with_gumbel,
        seed0=seed0 if with_gumbel else None,
        seed1=seed1 if with_gumbel else None,
    )


def flash_nucleus_single_shard_exact(
    x: jax.Array,
    weight: jax.Array,
    temperatures: jax.Array,
    top_k: jax.Array,
    top_p: jax.Array,
    seed0: jax.Array,
    seed1: jax.Array,
    *,
    num_padding: int = 0,
    weight_transposed: bool = False,
    use_pallas: bool = True,
    k_lane: int = DEFAULT_K_LANE,
    scale: float = 1.0,
    soft_cap: float | None = None,
    with_gumbel: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Single-shard (TP=1 / DP+EP) FlashNucleus with micro-batched exact fallback."""
    vocab_size = weight.shape[1] if weight_transposed else weight.shape[0]
    if not (0 <= num_padding < vocab_size):
        raise ValueError(
            f"num_padding must be in [0, {vocab_size}), got {num_padding}"
        )
    if scale <= 0.0:
        raise ValueError(f"scale must be > 0, got {scale}")
    if soft_cap is not None and soft_cap <= 0.0:
        raise ValueError(f"soft_cap must be > 0, got {soft_cap}")

    is_greedy = temperatures < SAMPLING_EPS
    inv_temp = jnp.where(is_greedy, jnp.float32(1.0), jnp.float32(1.0) / temperatures)
    total_vocab = vocab_size - num_padding

    m_star, l_star, th_glob, greedy_id, cv_all, ci_all, _, gumbel_win = (
        _compute_local_monoid(
            x,
            weight,
            inv_temp,
            num_padding,
            weight_transposed=weight_transposed,
            use_pallas=use_pallas,
            k_lane=k_lane,
            scale=scale,
            soft_cap=soft_cap,
            with_gumbel=with_gumbel,
            seed0=seed0,
            seed1=seed1,
        )
    )
    fast_tok, cert = flash_nucleus_sample_from_monoid(
        m_star,
        l_star,
        th_glob,
        greedy_id,
        cv_all,
        ci_all,
        gumbel_win,
        temperatures,
        top_k,
        top_p,
        seed0,
        seed1,
        has_gumbel=with_gumbel,
        total_vocab=total_vocab,
    )
    tokens = lax.cond(
        jnp.all(cert),
        lambda _: fast_tok,
        lambda _: _exact_microbatched_fallback(
            x,
            weight,
            temperatures,
            top_k,
            top_p,
            seed0,
            seed1,
            num_padding,
            fast_tok,
            cert,
            weight_transposed=weight_transposed,
            scale=scale,
            soft_cap=soft_cap,
        ),
        None,
    )
    return tokens, cert
