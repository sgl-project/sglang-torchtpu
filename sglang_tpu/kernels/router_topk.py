# SPDX-License-Identifier: Apache-2.0
"""Fused Pallas router top-k.

Sigmoid scores, the biased choice, k rounds of argmax-and-mask, the weight
gather and the renormalization in one kernel, gridded over tiles of tokens.
Ties pick the lowest expert id. A single token (decode at batch 1) takes the
same top-k by rank instead (_topk_kernel_1tok): the k rounds are a serial
chain of reductions, ~0.2 us each on tpu7x, while the ranks are independent
compares. ``prescored`` takes the caller's scores instead of the sigmoid, and
``choice`` (SGLANG_TPU_DSV41_ROUTER_TOPK_CHOICE) ranks the caller's [T, E]
choice instead of scores + bias. The op registration and the
``biased_topk_impl`` dispatch live in sglang_tpu/moe/router_topk_tpu.py.
"""

import functools

# One token with at most this many experts (a multiple of 128) takes the rank
# formulation (_topk_kernel_1tok); its compares grow as experts^2.
_RANK_MAX_EXPERTS = 1024
# Tokens per grid step, measured on tpu7x over 128-1024 for 256, 288 and 896
# experts.
_BLOCK_TOKENS = 512
# Tile elements (tokens x experts) that fit the 32 MiB VMEM limit; 512x896
# compiles. Larger expert counts shrink the tile, down to 128 tokens.
_BLOCK_ELEMS = 512 * 1024


def _topk_kernel(
    logits_ref,
    bias_ref,
    w_ref,
    ids_ref,
    *,
    k: int,
    renormalize: bool,
    eps: float,
    scale: float,
    prescored: bool = False,
    with_choice: bool = False,
):
    """One tile of tokens: logits [bt, E] in, weights and ids [k, bt] out.

    Experts go down the sublanes and tokens across the lanes, so each round's
    max and lowest-tied-id are elementwise reductions over the expert vregs
    plus one sublane reduce, rather than a cross-lane reduce per token row.
    The expert iota is f32 (exact below 2^24): its min is cheaper than int32's.

    ``with_choice`` (SGLANG_TPU_DSV41_ROUTER_TOPK_CHOICE): ``bias_ref`` is the
    caller's [bt, E] f32 choice tile to rank on, and ``logits_ref`` its
    prescored scores; the weights are the scores at the picked ids (what a
    gather of them returns), the ids those of ranking the choice.
    """
    import jax
    import jax.numpy as jnp

    logits = logits_ref[...]
    scores = _scores(logits, prescored).T
    experts, tokens = scores.shape
    if with_choice:
        choice = bias_ref[...].astype(jnp.float32).T
    else:
        # bias [E] (lanes) to a column [E, 1] (sublanes).
        bias = jnp.transpose(
            jnp.broadcast_to(bias_ref[...].reshape(1, experts), (8, experts))
        )[:, 0:1]
        choice = scores + bias
    # NaN never equals the max, so it would yield the out-of-range id `experts`.
    # It ranks last instead, still above the -inf that marks a picked expert.
    choice = jnp.where(choice == choice, choice, jnp.finfo(jnp.float32).min)
    expert = jax.lax.broadcasted_iota(jnp.int32, (experts, tokens), 0).astype(
        jnp.float32
    )
    total = jnp.zeros((1, tokens), jnp.float32)
    for r in range(k):
        m = jnp.max(choice, axis=0, keepdims=True)
        idx = jnp.min(
            jnp.where(choice == m, expert, jnp.float32(experts)),
            axis=0,
            keepdims=True,
        )
        hit = expert == idx
        w = _pick(scores, hit, with_choice, axis=0)
        w_ref[r : r + 1, :] = w
        ids_ref[r : r + 1, :] = idx.astype(jnp.int32)
        total = total + w
        choice = jnp.where(hit, -jnp.inf, choice)
    if renormalize:
        if prescored:
            # The prescored route (DeepSeek-V4.1's sqrtsoftplus router) keeps
            # the divide-then-scale rounding it was validated with.
            w = w_ref[...]
            w_ref[...] = w / (jnp.sum(w, axis=0, keepdims=True) + eps) * scale
        else:
            w_ref[...] = w_ref[...] * (scale / (total + eps))


def _pick(scores, hit, bit_exact: bool, axis: int = -1):
    """The score at the one hit lane of each row (keepdims). ``bit_exact``
    (with_choice): select and reduce the int32 bit patterns, so the value is the
    score's very bits (a gather's: -0.0, NaN payloads and subnormals kept); else
    the f32 sum with zeros, as before."""
    import jax
    import jax.numpy as jnp

    if not bit_exact:
        return jnp.sum(jnp.where(hit, scores, 0.0), axis=axis, keepdims=True)
    bits = jax.lax.bitcast_convert_type(scores, jnp.int32)
    picked = jnp.sum(jnp.where(hit, bits, 0), axis=axis, keepdims=True)
    return jax.lax.bitcast_convert_type(picked, jnp.float32)


def _choice(scores, bias_ref, with_choice: bool):
    """The f32 values ranked: the caller's [T, E] choice, or scores + the [E] bias."""
    import jax.numpy as jnp

    if with_choice:
        return bias_ref[...].astype(jnp.float32)
    return scores + bias_ref[...].reshape(1, -1).astype(jnp.float32)


def _scores(logits, prescored: bool):
    """f32 scores. ``prescored``: the input already holds the caller's scores
    (e.g. torch's sqrtsoftplus, computed by the exact torch ops the generic top-k
    runs), taken as is; else sigmoid in f32, rounded to the logits dtype like
    torch's bf16 sigmoid."""
    import jax.numpy as jnp

    if prescored:
        return logits.astype(jnp.float32)
    return (
        (1.0 / (1.0 + jnp.exp(-logits.astype(jnp.float32))))
        .astype(logits.dtype)
        .astype(jnp.float32)
    )


def _topk_kernel_1tok(
    logits_ref,
    bias_ref,
    w_ref,
    ids_ref,
    *,
    k,
    renormalize,
    eps,
    scale,
    prescored=False,
    with_choice=False,
):
    """One token: the top-k by rank instead of k rounds of argmax-and-mask.

    rank[e] = #{j : choice[j] > choice[e] or (choice[j] == choice[e] and j < e)},
    i.e. e's position in (choice desc, expert asc) order, which is exactly the
    order the round loop picks experts in (ties -> lowest expert id). The k
    rounds are a serial chain of two cross-lane reductions each; the rank is
    one batch of independent compares, then slot r takes the expert of rank r.
    Bit-identical to the round loop."""
    import jax
    import jax.numpy as jnp

    experts = logits_ref.shape[1]
    tiles = experts // 128
    logits = logits_ref[...]
    scores = _scores(logits, prescored)
    choice = _choice(scores, bias_ref, with_choice)
    # NaN compares false both ways, so ranks would collide and ids leave [0, E).
    choice = jnp.where(choice == choice, choice, jnp.finfo(jnp.float32).min)
    # choice[j] down the sublanes, broadcast across the lanes: [E, 128].
    col = jnp.transpose(jnp.broadcast_to(choice, (8, experts)))[:, 0:1]
    col = jnp.broadcast_to(col, (experts, 128))
    j_iota = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 0)
    e_iota = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 1)
    ranks = []
    for t in range(tiles):
        ce = jnp.broadcast_to(choice[:, t * 128 : (t + 1) * 128], (128, 128))
        cnt = jnp.zeros((8, 128), jnp.int32)
        for b in range(tiles):
            cj = col[b * 128 : (b + 1) * 128, :]
            if b < t:
                before = cj >= ce
            elif b > t:
                before = cj > ce
            else:
                before = (cj > ce) | ((cj == ce) & (j_iota < e_iota))
            cnt = cnt + jnp.sum(before.astype(jnp.int32).reshape(16, 8, 128), axis=0)
        ranks.append(jnp.sum(cnt, axis=0, keepdims=True))
    rank = jnp.concatenate(ranks, axis=1)  # [1, E]
    kp = max(8, -(-k // 8) * 8)
    slot = jax.lax.broadcasted_iota(jnp.int32, (kp, experts), 0)
    hit = jnp.broadcast_to(rank, (kp, experts)) == slot
    expert = jax.lax.broadcasted_iota(jnp.int32, (kp, experts), 1)
    ids_c = jnp.sum(jnp.where(hit, expert, 0), axis=1, keepdims=True)  # [kp, 1]
    w_c = _pick(jnp.broadcast_to(scores, (kp, experts)), hit, with_choice, axis=1)
    ids = jnp.transpose(jnp.broadcast_to(ids_c, (kp, 128)))[0:1, 0:k]
    weights = jnp.transpose(jnp.broadcast_to(w_c, (kp, 128)))[0:1, 0:k]
    if renormalize:
        weights = weights / (jnp.sum(weights, axis=-1, keepdims=True) + eps)
        weights = weights * scale
    w_ref[...] = weights
    ids_ref[...] = ids


def _vmem_limit(
    tokens: int,
    block: int,
    experts: int,
    k: int,
    itemsize: int,
    with_choice: bool = False,
) -> int:
    """Scoped VMEM from the tile working set: input/output refs (double-buffered
    across a multi-step grid), bias (or the [block, E] f32 choice tile), the
    transposed [E, block] f32 arrays (scores, choice, expert) plus
    temporary/spill headroom and a 2 MiB margin."""
    from sglang_tpu.kernels.vmem_limit import padded_bytes

    mib = 1 << 20
    bufs = 2 if tokens > block else 1
    need = (
        bufs * padded_bytes((block, experts), itemsize)
        + (
            bufs * padded_bytes((block, experts), 4)
            if with_choice
            else padded_bytes((experts,), 4)
        )
        + 2 * bufs * padded_bytes((k, block), 4)
        + 5 * padded_bytes((experts, block), 4)
        + 2 * mib
    )
    return min(32 * mib, -(-need // mib) * mib)


def router_topk_jax(
    logits,
    bias,
    k: int,
    renormalize: bool,
    eps: float,
    scale: float,
    interpret: bool = False,
    prescored: bool = False,
    choice=None,
):
    """logits: [T, E] (``prescored``: the scores themselves); bias: [E] f32.
    Returns (f32 weights [T, k], i32 ids [T, k]). ``choice`` ([T, E] f32,
    with prescored scores and no renormalization): rank on it instead of
    scores + bias; the weights are the scores at the picked ids."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    tokens, experts = logits.shape
    with_choice = choice is not None
    if with_choice and (
        not prescored or renormalize or choice.shape != (tokens, experts)
    ):
        raise ValueError("choice needs prescored scores, no renorm, [T, E]")
    params = dict(
        k=k,
        renormalize=renormalize,
        eps=eps,
        scale=scale,
        prescored=prescored,
        with_choice=with_choice,
    )
    suffix = "_choice" if with_choice else ("_prescored" if prescored else "")
    name = f"router_topk_{k}_of_{experts}{suffix}"
    if with_choice:
        # The choice rides in the bias operand's place, tiled like the logits.
        bias = choice.astype(jnp.float32)
    else:
        # The bias stays 1-D: reshaping it to [1, E] outside the kernel is a
        # relayout op per call (f32 [E] and [1, E] tile differently).
        bias = bias.reshape(experts).astype(jnp.float32)
    bias_spec = pl.BlockSpec((experts,), lambda i: (0,))
    if tokens == 1 and experts % 128 == 0 and k <= experts <= _RANK_MAX_EXPERTS:
        out_spec = pl.BlockSpec((1, k), lambda i: (0, 0))
        return pl.pallas_call(
            functools.partial(_topk_kernel_1tok, **params),
            out_shape=(
                jax.ShapeDtypeStruct((1, k), jnp.float32),
                jax.ShapeDtypeStruct((1, k), jnp.int32),
            ),
            grid=(1,),
            in_specs=[
                pl.BlockSpec((1, experts), lambda i: (0, 0)),
                pl.BlockSpec((1, experts), lambda i: (0, 0))
                if with_choice
                else bias_spec,
            ],
            out_specs=(out_spec, out_spec),
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=4 * 1024 * 1024,
                allow_input_fusion=[True, with_choice],
            ),
            interpret=interpret,
            name=name,
        )(logits, bias)
    # A partial tile's token dim is the output's lane dim: a multiple of 128.
    block = min(
        tokens, max(128, min(_BLOCK_TOKENS, _BLOCK_ELEMS // experts) // 128 * 128)
    )
    vmem_limit = _vmem_limit(
        tokens, block, experts, k, jnp.dtype(logits.dtype).itemsize, with_choice
    )
    tile_spec = pl.BlockSpec((block, experts), lambda i: (i, 0))
    out_spec = pl.BlockSpec((k, block), lambda i: (0, i))
    weights, ids = pl.pallas_call(
        functools.partial(_topk_kernel, **params),
        out_shape=(
            jax.ShapeDtypeStruct((k, tokens), jnp.float32),
            jax.ShapeDtypeStruct((k, tokens), jnp.int32),
        ),
        grid=(pl.cdiv(tokens, block),),
        in_specs=[tile_spec, tile_spec if with_choice else bias_spec],
        out_specs=(out_spec, out_spec),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit,
            allow_input_fusion=[True, with_choice],
        ),
        interpret=interpret,
        name=name,
    )(logits, bias)
    return weights.T, ids.T
