# SPDX-License-Identifier: Apache-2.0
"""Fused Pallas router top-k.

Sigmoid scores, the biased choice, k rounds of argmax-and-mask, the weight
gather and the renormalization in one kernel, gridded over tiles of tokens.
Ties pick the lowest expert id. A single token (decode at batch 1) takes the
same top-k by rank instead (_topk_kernel_1tok): the k rounds are a serial
chain of reductions, ~0.2 us each on tpu7x, while the ranks are independent
compares. The op registration and the ``biased_topk_impl`` dispatch live in
sglang_tpu/moe/router_topk_tpu.py.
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
# Scoped VMEM budget for fused_router_gate_topk_jax at GLM-5.3-Flash shapes
# (H=4096, E_pad=384, T<=128 -> ~5.2 MiB live / <=7 MiB padded working set).
# Keeping scoped VMEM at 8 MiB leaves 56 MiB for XLA MSA to asynchronously
# prefetch the unpinned 3 MiB router weight behind preceding ops.
_FUSED_VMEM_LIMIT = 8 * 1024 * 1024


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
):
    """One tile of tokens: logits [bt, E] in, weights and ids [k, bt] out.

    Experts go down the sublanes and tokens across the lanes, so each round's
    max and lowest-tied-id are elementwise reductions over the expert vregs
    plus one sublane reduce, rather than a cross-lane reduce per token row.
    The expert iota is f32 (exact below 2^24): its min is cheaper than int32's.
    """
    import jax
    import jax.numpy as jnp

    logits = logits_ref[...]
    # sigmoid in f32, rounded to the logits dtype like torch's bf16 sigmoid.
    scores = (
        (1.0 / (1.0 + jnp.exp(-logits.astype(jnp.float32))))
        .astype(logits.dtype)
        .astype(jnp.float32)
    ).T
    experts, tokens = scores.shape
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
        w = jnp.sum(jnp.where(hit, scores, 0.0), axis=0, keepdims=True)
        w_ref[r : r + 1, :] = w
        ids_ref[r : r + 1, :] = idx.astype(jnp.int32)
        total = total + w
        choice = jnp.where(hit, -jnp.inf, choice)
    if renormalize:
        w_ref[...] = w_ref[...] * (scale / (total + eps))


def _topk_kernel_1tok(
    logits_ref, bias_ref, w_ref, ids_ref, *, k, renormalize, eps, scale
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
    scores = (
        (1.0 / (1.0 + jnp.exp(-logits.astype(jnp.float32))))
        .astype(logits.dtype)
        .astype(jnp.float32)
    )
    choice = scores + bias_ref[...].reshape(1, -1).astype(jnp.float32)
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
    w_c = jnp.sum(
        jnp.where(hit, jnp.broadcast_to(scores, (kp, experts)), 0.0),
        axis=1,
        keepdims=True,
    )
    ids = jnp.transpose(jnp.broadcast_to(ids_c, (kp, 128)))[0:1, 0:k]
    weights = jnp.transpose(jnp.broadcast_to(w_c, (kp, 128)))[0:1, 0:k]
    if renormalize:
        weights = weights / (jnp.sum(weights, axis=-1, keepdims=True) + eps)
        weights = weights * scale
    w_ref[...] = weights
    ids_ref[...] = ids


def _vmem_limit(tokens: int, block: int, experts: int, k: int, itemsize: int) -> int:
    """Scoped VMEM from the tile working set: input/output refs (double-buffered
    across a multi-step grid), bias, the transposed [E, block] f32 arrays
    (scores, choice, expert) plus temporary/spill headroom and a 2 MiB margin."""
    from sglang_tpu.kernels.vmem_limit import padded_bytes

    mib = 1 << 20
    bufs = 2 if tokens > block else 1
    need = (
        bufs * padded_bytes((block, experts), itemsize)
        + padded_bytes((experts,), 4)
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
):
    """logits: [T, E]; bias: [E] f32. Returns (f32 weights [T, k], i32 ids [T, k])."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    tokens, experts = logits.shape
    params = dict(k=k, renormalize=renormalize, eps=eps, scale=scale)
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
            in_specs=[pl.BlockSpec((1, experts), lambda i: (0, 0)), bias_spec],
            out_specs=(out_spec, out_spec),
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=4 * 1024 * 1024,
                allow_input_fusion=[True, False],
            ),
            interpret=interpret,
            name=f"router_topk_{k}_of_{experts}",
        )(logits, bias)
    # A partial tile's token dim is the output's lane dim: a multiple of 128.
    block = min(
        tokens, max(128, min(_BLOCK_TOKENS, _BLOCK_ELEMS // experts) // 128 * 128)
    )
    vmem_limit = _vmem_limit(
        tokens, block, experts, k, jnp.dtype(logits.dtype).itemsize
    )
    out_spec = pl.BlockSpec((k, block), lambda i: (0, i))
    weights, ids = pl.pallas_call(
        functools.partial(_topk_kernel, **params),
        out_shape=(
            jax.ShapeDtypeStruct((k, tokens), jnp.float32),
            jax.ShapeDtypeStruct((k, tokens), jnp.int32),
        ),
        grid=(pl.cdiv(tokens, block),),
        in_specs=[pl.BlockSpec((block, experts), lambda i: (i, 0)), bias_spec],
        out_specs=(out_spec, out_spec),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit,
            allow_input_fusion=[True, False],
        ),
        interpret=interpret,
        name=f"router_topk_{k}_of_{experts}",
    )(logits, bias)
    return weights.T, ids.T


def _fused_topk_kernel(
    x_ref,
    w_ref,
    bias_ref,
    w_out_ref,
    ids_out_ref,
    *,
    num_experts: int,
    k: int,
    renormalize: bool,
    eps: float,
    scale: float,
):
    """Fused router gate GEMM + top-k for a small decode/verify batch.

    x_ref: [T, H] bf16, w_ref: [H, E_pad] bf16 (zero-padded cols >= num_experts),
    bias_ref: [E_pad] f32. Writes weights [k, T] f32 and ids [k, T] i32.
    """
    import jax
    import jax.numpy as jnp

    logits = jax.lax.dot_general(
        x_ref[...],
        w_ref[...],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(x_ref.dtype)
    # sigmoid in f32, rounded to the logits dtype like torch's bf16 sigmoid.
    scores = (
        (1.0 / (1.0 + jnp.exp(-logits.astype(jnp.float32))))
        .astype(logits.dtype)
        .astype(jnp.float32)
    ).T
    e_pad, tokens = scores.shape
    # bias [E_pad] (lanes) to a column [E_pad, 1] (sublanes).
    bias = jnp.transpose(
        jnp.broadcast_to(bias_ref[...].reshape(1, e_pad), (8, e_pad))
    )[:, 0:1]
    choice = scores + bias
    # NaN never equals the max, so it would yield the out-of-range id `e_pad`.
    # It ranks last among valid experts, still above -inf (padded / picked).
    choice = jnp.where(choice == choice, choice, jnp.finfo(jnp.float32).min)
    expert = jax.lax.broadcasted_iota(jnp.int32, (e_pad, tokens), 0).astype(
        jnp.float32
    )
    if num_experts < e_pad:
        choice = jnp.where(expert < jnp.float32(num_experts), choice, -jnp.inf)
    total = jnp.zeros((1, tokens), jnp.float32)
    for r in range(k):
        m = jnp.max(choice, axis=0, keepdims=True)
        idx = jnp.min(
            jnp.where(choice == m, expert, jnp.float32(e_pad)),
            axis=0,
            keepdims=True,
        )
        hit = expert == idx
        w = jnp.sum(jnp.where(hit, scores, 0.0), axis=0, keepdims=True)
        w_out_ref[r : r + 1, :] = w
        ids_out_ref[r : r + 1, :] = idx.astype(jnp.int32)
        total = total + w
        choice = jnp.where(hit, -jnp.inf, choice)
    if renormalize:
        w_out_ref[...] = w_out_ref[...] * (scale / (total + eps))


def _fused_topk_kernel_1tok(
    x_ref,
    w_ref,
    bias_ref,
    w_out_ref,
    ids_out_ref,
    *,
    num_experts: int,
    k: int,
    renormalize: bool,
    eps: float,
    scale: float,
):
    """One token: fused router gate GEMM + rank-based top-k.

    Padding 288 -> 384 satisfies e_pad % 128 == 0, unlocking the parallel
    rank formulation for T == 1 draft steps as well.
    """
    import jax
    import jax.numpy as jnp

    e_pad = w_ref.shape[1]
    tiles = e_pad // 128
    logits = jax.lax.dot_general(
        x_ref[...],
        w_ref[...],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(x_ref.dtype)
    scores = (
        (1.0 / (1.0 + jnp.exp(-logits.astype(jnp.float32))))
        .astype(logits.dtype)
        .astype(jnp.float32)
    )
    choice = scores + bias_ref[...].reshape(1, -1).astype(jnp.float32)
    # NaN compares false both ways, so ranks would collide and ids leave [0, E).
    choice = jnp.where(choice == choice, choice, jnp.finfo(jnp.float32).min)
    if num_experts < e_pad:
        e_idx = jax.lax.broadcasted_iota(jnp.int32, (1, e_pad), 1)
        choice = jnp.where(e_idx < num_experts, choice, -jnp.inf)
    # choice[j] down the sublanes, broadcast across the lanes: [E_pad, 128].
    col = jnp.transpose(jnp.broadcast_to(choice, (8, e_pad)))[:, 0:1]
    col = jnp.broadcast_to(col, (e_pad, 128))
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
    rank = jnp.concatenate(ranks, axis=1)  # [1, E_pad]
    kp = max(8, -(-k // 8) * 8)
    slot = jax.lax.broadcasted_iota(jnp.int32, (kp, e_pad), 0)
    hit = jnp.broadcast_to(rank, (kp, e_pad)) == slot
    expert = jax.lax.broadcasted_iota(jnp.int32, (kp, e_pad), 1)
    ids_c = jnp.sum(jnp.where(hit, expert, 0), axis=1, keepdims=True)  # [kp, 1]
    w_c = jnp.sum(
        jnp.where(hit, jnp.broadcast_to(scores, (kp, e_pad)), 0.0),
        axis=1,
        keepdims=True,
    )
    ids = jnp.transpose(jnp.broadcast_to(ids_c, (kp, 128)))[0:1, 0:k]
    weights = jnp.transpose(jnp.broadcast_to(w_c, (kp, 128)))[0:1, 0:k]
    if renormalize:
        weights = weights / (jnp.sum(weights, axis=-1, keepdims=True) + eps)
        weights = weights * scale
    w_out_ref[...] = weights
    ids_out_ref[...] = ids


def _fused_vmem_limit(tokens: int, hidden: int, e_pad: int, k: int) -> int:
    """Scoped VMEM for fused_router_gate_topk_jax: 8 MiB at GLM-5.3-Flash
    decode/verify shapes (H=4096, E_pad=384, T<=128), scaling cleanly if wider."""
    from sglang_tpu.kernels.vmem_limit import padded_bytes

    mib = 1 << 20
    need = (
        padded_bytes((tokens, hidden), 2)
        + padded_bytes((hidden, e_pad), 2)
        + padded_bytes((e_pad,), 4)
        + 2 * padded_bytes((k, tokens), 4)
        + 5 * padded_bytes((e_pad, tokens), 4)
        + 2 * mib
    )
    return min(32 * mib, max(_FUSED_VMEM_LIMIT, -(-need // mib) * mib))


def fused_router_gate_topk_jax(
    x,
    w_k,
    bias,
    num_experts: int,
    k: int,
    renormalize: bool,
    eps: float,
    scale: float,
    interpret: bool = False,
):
    """Fused router gate GEMM + sigmoid biased top-k for small decode batches.

    x: [T, H] bf16; w_k: [H, E_pad] bf16 (zero-padded cols >= num_experts,
    E_pad % 128 == 0, intentionally unpinned so XLA MSA prefetches it into
    VMEM); bias: [E_pad] or [num_experts] f32.
    Returns (f32 weights [T, k], i32 ids [T, k]).
    """
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    tokens, hidden = x.shape
    w_hidden, e_pad = w_k.shape
    if w_hidden != hidden:
        raise ValueError(f"hidden mismatch: x={x.shape}, w_k={w_k.shape}")
    if e_pad < num_experts or e_pad % 128 != 0:
        raise ValueError(
            f"w_k cols ({e_pad}) must be a multiple of 128 and >= num_experts ({num_experts})"
        )
    x = x.astype(jnp.bfloat16)
    # Keep bias 1-D (reshaping to [1, E_pad] outside the kernel inserts a
    # relayout op per call). Pre-padded [E_pad] buffers avoid any XLA pad op.
    bias = bias.reshape(-1).astype(jnp.float32)
    if bias.shape[0] < e_pad:
        bias = jnp.pad(bias, (0, e_pad - bias.shape[0]), constant_values=0.0)
    elif bias.shape[0] > e_pad:
        bias = bias[:e_pad]

    params = dict(
        num_experts=num_experts,
        k=k,
        renormalize=renormalize,
        eps=eps,
        scale=scale,
    )
    x_spec = pl.BlockSpec((tokens, hidden), lambda i: (0, 0))
    # Unpinned BlockSpec (no pltpu.HBM constraint): XLA MSA asynchronously
    # prefetches the <=4 MiB router weight into VMEM behind preceding ops.
    w_spec = pl.BlockSpec((hidden, e_pad), lambda i: (0, 0))
    bias_spec = pl.BlockSpec((e_pad,), lambda i: (0,))
    vmem_limit = _fused_vmem_limit(tokens, hidden, e_pad, k)

    if (
        tokens == 1
        and e_pad % 128 == 0
        and k <= num_experts <= e_pad <= _RANK_MAX_EXPERTS
    ):
        out_spec = pl.BlockSpec((1, k), lambda i: (0, 0))
        return pl.pallas_call(
            functools.partial(_fused_topk_kernel_1tok, **params),
            out_shape=(
                jax.ShapeDtypeStruct((1, k), jnp.float32),
                jax.ShapeDtypeStruct((1, k), jnp.int32),
            ),
            grid=(1,),
            in_specs=[x_spec, w_spec, bias_spec],
            out_specs=(out_spec, out_spec),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel",),
                vmem_limit_bytes=vmem_limit,
                disable_bounds_checks=True,
                allow_input_fusion=[True, False, False],
            ),
            interpret=interpret,
            name=f"fused_router_gate_topk_{k}_of_{num_experts}",
        )(x, w_k, bias)

    out_spec = pl.BlockSpec((k, tokens), lambda i: (0, 0))
    weights, ids = pl.pallas_call(
        functools.partial(_fused_topk_kernel, **params),
        out_shape=(
            jax.ShapeDtypeStruct((k, tokens), jnp.float32),
            jax.ShapeDtypeStruct((k, tokens), jnp.int32),
        ),
        grid=(1,),
        in_specs=[x_spec, w_spec, bias_spec],
        out_specs=(out_spec, out_spec),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit,
            disable_bounds_checks=True,
            allow_input_fusion=[True, False, False],
        ),
        interpret=interpret,
        name=f"fused_router_gate_topk_{k}_of_{num_experts}",
    )(x, w_k, bias)
    return weights.T, ids.T
