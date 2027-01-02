# SPDX-License-Identifier: Apache-2.0
"""TP-sharded quaternary-search sampling over vocabulary-parallel logits.

Finds the exact top-k / top-p / min-p cutoff directly on each rank's
``[B, V_shard]`` logits without gathering full-vocabulary logits across TP.
Dividing by a positive temperature preserves token ordering, so ``bfloat16``
logits search over 16-bit keys in 8 rounds (16 rounds for ``float32``),
exchanging only 3 floats per row per filter in each round's ``psum``.
"""

from __future__ import annotations

# Match SGLang's _SAMPLING_EPS in python/sglang/srt/sampling/sampling_params.py.
SAMPLING_EPS = 1e-6
INT32_MAX = (1 << 31) - 1
SUPPORTED_SHARDED_WORLD_SIZES = frozenset((1, 2, 4, 8, 16))

_TF_ROTS = (13, 15, 26, 6, 17, 29, 16, 24)
_TF_KS_PARITY = 0x1BD11BDA
_TF_DEFAULT_ROUNDS = 20


def _rotl32(x, r: int):
    import jax.numpy as jnp

    return (x << jnp.uint32(r)) | (x >> jnp.uint32(32 - r))


def threefry2x32_uniform(
    key0,
    key1,
    c0,
    c1,
    rounds: int = _TF_DEFAULT_ROUNDS,
):
    """Stateless counter-based Threefry-2x32-20 uniform in ``[1e-7, 1 - 1e-7]``."""
    import jax.numpy as jnp
    from jax import lax

    k0 = key0.astype(jnp.uint32)
    k1 = key1.astype(jnp.uint32)
    ks = (k0, k1, k0 ^ k1 ^ jnp.uint32(_TF_KS_PARITY))
    x0 = c0.astype(jnp.uint32) + k0
    x1 = c1.astype(jnp.uint32) + k1
    for r in range(rounds):
        x0 = x0 + x1
        x1 = _rotl32(x1, _TF_ROTS[r & 7]) ^ x0
        if (r & 3) == 3:
            inj = (r + 1) >> 2
            x0 = x0 + ks[inj % 3]
            x1 = x1 + ks[(inj + 1) % 3] + jnp.uint32(inj)
    u_bits = (x0 >> jnp.uint32(9)) | jnp.uint32(0x3F800000)
    u = lax.bitcast_convert_type(u_bits, jnp.float32) - jnp.float32(1.0)
    return jnp.clip(u, jnp.float32(1e-7), jnp.float32(1.0 - 1e-7))


def gumbel_from_uniform(u):
    import jax.numpy as jnp

    u_safe = jnp.clip(u, jnp.float32(1e-7), jnp.float32(1.0 - 1e-7))
    return -jnp.log(-jnp.log(u_safe))


def monotonic_int_keys(x):
    """Map floats to signed integer keys with identical ordering.

    ``-0.0`` and ``+0.0`` share one key. ``bfloat16`` maps to ``int16`` (8
    quaternary rounds); every other dtype converts to ``float32`` -> ``int32``
    (16 rounds).
    """
    import jax.numpy as jnp
    from jax import lax

    if x.dtype == jnp.bfloat16:
        canonical = jnp.where(x == jnp.bfloat16(0.0), jnp.bfloat16(0.0), x)
        bits = lax.bitcast_convert_type(canonical, jnp.int16)
        mag_mask = jnp.int16(jnp.iinfo(jnp.int16).max)
    else:
        x32 = x.astype(jnp.float32)
        canonical = jnp.where(x32 == jnp.float32(0.0), jnp.float32(0.0), x32)
        bits = lax.bitcast_convert_type(canonical, jnp.int32)
        mag_mask = jnp.int32(jnp.iinfo(jnp.int32).max)
    return jnp.where(bits < 0, jnp.bitwise_xor(bits, mag_mask), bits)


def _canonical_shard_valid_and_ids(
    shard_width: int,
    rank,
    org_vocab_size: int,
    global_vocab_size: int,
    org_vocab_padded_count: int,
):
    """Validity mask and global token IDs for one canonical TP vocab shard."""
    import jax.numpy as jnp

    cols = jnp.arange(shard_width, dtype=jnp.int32)
    rank_i32 = rank.astype(jnp.int32)

    org_start = jnp.minimum(rank_i32 * org_vocab_padded_count, org_vocab_size)
    org_end = jnp.minimum((rank_i32 + 1) * org_vocab_padded_count, org_vocab_size)
    org_count = org_end - org_start

    added_width = shard_width - org_vocab_padded_count
    added_start = jnp.minimum(
        org_vocab_size + rank_i32 * added_width, global_vocab_size
    )
    added_end = jnp.minimum(
        org_vocab_size + (rank_i32 + 1) * added_width, global_vocab_size
    )
    added_count = added_end - added_start

    in_org = cols < org_vocab_padded_count
    added_col = cols - org_vocab_padded_count
    is_valid = jnp.where(in_org, cols < org_count, added_col < added_count)
    global_ids = jnp.where(in_org, org_start + cols, added_start + added_col)
    return is_valid, global_ids


def sharded_quaternary_sample(
    local_logits,
    temperatures,
    top_ks,
    top_ps,
    min_ps,
    seed0,
    seed1,
    *,
    org_vocab_size: int,
    global_vocab_size: int,
    org_vocab_padded_count: int,
    world_size: int,
    need_top_k: bool,
    need_top_p: bool,
    need_min_p: bool,
    tp_axis_name: str | None = "model",
):
    """Exact top-k / top-p / min-p sampling on TP-sharded logits.

    Intended to run inside ``jax.shard_map`` over ``tp_axis_name`` when
    ``world_size > 1`` (or directly on a single shard with ``world_size=1``).
    Returns replicated ``[B]`` int32 global token IDs.
    """
    import jax.numpy as jnp
    from jax import lax

    from sglang_tpu.sampling_mask import quaternary_search_jax

    batch_size, shard_width = local_logits.shape
    distributed = world_size > 1 and tp_axis_name is not None
    rank = lax.axis_index(tp_axis_name) if distributed else jnp.int32(0)

    is_valid, global_ids = _canonical_shard_valid_and_ids(
        shard_width,
        rank,
        org_vocab_size,
        global_vocab_size,
        org_vocab_padded_count,
    )
    valid_2d = is_valid[None, :]
    logits_f32 = jnp.where(valid_2d, local_logits.astype(jnp.float32), -jnp.inf)

    # Exact global argmax (lowest global token ID wins ties).
    # Guard against NaN / all-padded shards so greedy_id never returns INT32_MAX.
    local_max = jnp.max(logits_f32, axis=-1)
    first_valid_id = jnp.min(jnp.where(is_valid, global_ids, jnp.int32(INT32_MAX)))
    local_argmax_col = jnp.argmax(logits_f32, axis=-1)
    local_argmax_id = jnp.where(
        is_valid[local_argmax_col], global_ids[local_argmax_col], first_valid_id
    )
    if distributed:
        global_max = lax.pmax(local_max, axis_name=tp_axis_name)
        greedy_id = lax.pmin(
            jnp.where(local_max == global_max, local_argmax_id, jnp.int32(INT32_MAX)),
            axis_name=tp_axis_name,
        )
    else:
        global_max = local_max
        greedy_id = local_argmax_id
    greedy_id = jnp.where(greedy_id == jnp.int32(INT32_MAX), jnp.int32(0), greedy_id)

    is_greedy = temperatures < SAMPLING_EPS
    safe_t = jnp.where(is_greedy, jnp.float32(1.0), temperatures)
    scaled = logits_f32 / safe_t[:, None]
    scaled_max = global_max / safe_t
    safe_smax = jnp.where(jnp.isfinite(scaled_max), scaled_max, jnp.float32(0.0))
    shifted = scaled - safe_smax[:, None]

    weights = None
    total_weight = None
    if need_top_p or need_min_p:
        weights = jnp.where(valid_2d, jnp.exp(shifted), jnp.float32(0.0))
    if need_top_p:
        local_weight = jnp.sum(weights, axis=-1)
        total_weight = (
            lax.psum(local_weight, axis_name=tp_axis_name)
            if distributed
            else local_weight
        )

    keep = valid_2d
    if need_top_k or need_top_p:
        # Monotonic keys of unscaled logits: bf16 -> int16 (8 rounds), fp32 -> int32 (16 rounds).
        raw_keys = monotonic_int_keys(local_logits)
        key_dtype = raw_keys.dtype
        key_bits = jnp.iinfo(key_dtype).bits
        key_min = jnp.asarray(jnp.iinfo(key_dtype).min, dtype=key_dtype)
        keys = jnp.where(valid_2d, raw_keys, key_min)

        k_target = (
            jnp.clip(top_ks, 1, global_vocab_size).astype(jnp.float32)[:, None]
            if need_top_k
            else None
        )
        # Floor p_target with tiny so top_p == 0.0 retains all tied maxima
        # instead of accepting an empty set at key_max.
        p_target = (
            jnp.maximum(top_ps * total_weight, jnp.finfo(jnp.float32).tiny)[:, None]
            if need_top_p
            else None
        )
        zero = jnp.float32(0.0)

        def _count_passing(q1, q2, q3):
            probes = (q1, q2, q3)
            stats = []
            if need_top_k:
                stats.extend(
                    jnp.sum(
                        (valid_2d & (keys >= q[:, None])).astype(jnp.float32), axis=-1
                    )
                    for q in probes
                )
            if need_top_p:
                stats.extend(
                    jnp.sum(
                        jnp.where(valid_2d & (keys >= q[:, None]), weights, zero),
                        axis=-1,
                    )
                    for q in probes
                )
            packed = jnp.stack(stats, axis=-1)
            if distributed:
                packed = lax.psum(packed, axis_name=tp_axis_name)

            if need_top_k and need_top_p:
                passing = (packed[:, :3] >= k_target) | (packed[:, 3:] >= p_target)
            elif need_top_k:
                passing = packed >= k_target
            else:
                passing = packed >= p_target
            return jnp.sum(passing.astype(jnp.int32), axis=-1)

        cutoff = quaternary_search_jax(
            _count_passing,
            batch_size,
            num_bits=key_bits,
            signed=True,
            key_dtype=key_dtype,
        )
        keep = keep & (keys >= cutoff[:, None])

    if need_min_p:
        # Unnormalized weights have global max == 1.0, so p >= max_p * min_p <=> w >= min_p.
        keep = keep & (weights >= min_ps[:, None])

    keep = keep & jnp.isfinite(scaled_max)[:, None]
    # Use shifted logits so O(1) Gumbel noise never loses precision to large logit offsets.
    masked = jnp.where(keep, shifted, -jnp.inf)

    # Exact categorical draw per shard via stateless Threefry Gumbel-max.
    row_iota = jnp.arange(batch_size, dtype=jnp.uint32)
    s0_u32 = seed0.astype(jnp.uint32)
    s1_u32 = seed1.astype(jnp.uint32)
    u_local = threefry2x32_uniform(
        s0_u32[:, None],
        s1_u32[:, None],
        global_ids[None, :].astype(jnp.uint32),
        row_iota[:, None],
    )
    local_win_col = jnp.argmax(masked + gumbel_from_uniform(u_local), axis=-1)
    local_win_id = global_ids[local_win_col]

    shard_max = jnp.max(masked, axis=-1)
    has_local = jnp.isfinite(shard_max)
    if distributed:
        safe_lmax = jnp.where(has_local, shard_max, jnp.float32(0.0))
        shard_sum = jnp.sum(
            jnp.where(keep, jnp.exp(masked - safe_lmax[:, None]), jnp.float32(0.0)),
            axis=-1,
        )
        shard_lse = jnp.where(
            has_local & (shard_sum > 0.0),
            safe_lmax + jnp.log(jnp.maximum(shard_sum, jnp.float32(1e-30))),
            -jnp.inf,
        )
        rank_u32 = jnp.full((batch_size,), rank, dtype=jnp.uint32)
        u_cross = threefry2x32_uniform(
            s0_u32 ^ jnp.uint32(0x9E3779B9), s1_u32, rank_u32, row_iota
        )
        shard_score = shard_lse + gumbel_from_uniform(u_cross)
        best_score = lax.pmax(shard_score, axis_name=tp_axis_name)
        sampled_id = lax.pmin(
            jnp.where(shard_score == best_score, local_win_id, jnp.int32(INT32_MAX)),
            axis_name=tp_axis_name,
        )
        has_any = lax.pmax(has_local.astype(jnp.int32), axis_name=tp_axis_name) > 0
    else:
        sampled_id = local_win_id
        has_any = has_local

    return jnp.where(is_greedy | (~has_any), greedy_id, sampled_id).astype(jnp.int32)
