# SPDX-License-Identifier: Apache-2.0
"""Small-batch fused MoE that streams the selected experts' weights.

At batch size 1 with all experts local (tensor-parallel experts, EP = 1), the
routed rows are k copies of one token. A grid over the k slots with the expert
ids scalar-prefetched makes each step's weight blocks w1[ids[s]] / w2[ids[s]],
so the pipeline fetches the next expert's weights while the current one
computes, and the weighted sum accumulates on-chip. This replaces route-meta,
the row broadcast, both grouped GEMMs, the activation and the combine.

Per expert it reproduces gmm_v2's quantized path (per-row FP8 quantization of
the lhs in 512-wide K blocks, block partials rescaled by lhs and per-channel rhs
scales, bf16 accumulation) and fused_moe's activation (silu(min(gate, l)) * clip(up, l),
rounded once). Each expert output is rounded to the activation dtype before
the f32 weighted sum, as the fused-MoE combine does.

For 2..SGLANG_TPU_STREAMING_MOE_MAX_TOKENS tokens (a speculative verify window
or a small decode batch) a grid over the distinct selected experts streams each
expert's weights once for all rows and accumulates each token's routing weight
on chip.
"""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.moe.pallas.gmm_v2 import _FP32_MOE_SCALES, _scale_quantized_partial

_LHS_QUANT_BLOCK = 512
# One expert's FP8 w1 + w2 blocks, double-buffered; larger experts keep gmm_v2.
_EXPERT_BLOCK_BUDGET = 24 * 1024 * 1024
# VMEM for the ring kernel's expert slots (v7x has 64 MiB per core).
_RING_BUDGET = 36 * 1024 * 1024
# Plain int read once: Dynamo traces it as a constant.
_MAX_TOKENS = tpu_envs.SGLANG_TPU_STREAMING_MOE_MAX_TOKENS.get()


def supports(tokens: int, hidden: int, two_n: int) -> bool:
    expert_bytes = hidden * two_n + (two_n // 2) * hidden
    return (
        tokens == 1
        and hidden % 128 == 0
        and two_n % 256 == 0
        and 2 * expert_bytes <= _EXPERT_BLOCK_BUDGET
    )


def _quant_rows(xb, *, fp8_dtype):
    """Per-row FP8 quantization of one K block, scale in the activation dtype."""
    fp8_max = float(jnp.finfo(fp8_dtype).max)
    scale = jnp.max(jnp.abs(xb), axis=1, keepdims=True) / fp8_max
    scale_inv = jnp.where(scale == 0, 0, 1 / scale)
    return (xb * scale_inv).astype(fp8_dtype), scale


def _scaled_block_dot(q, scale, w, w_scale, *, dt):
    partial = jax.lax.dot_general(
        q, w, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(dt)
    return _scale_quantized_partial(
        partial,
        scale,
        w_scale,
        scales_dtype=jnp.float32 if _FP32_MOE_SCALES else dt,
    )


def _block_quant_dot(x, w, w_scale, *, fp8_dtype):
    """gmm_v2's quantized matmul for one row: x [1, K] in the activation dtype,
    w [K, N]. The lhs scale, its reciprocal and the accumulator are in the
    activation dtype, as gmm_v2 runs a quantized lhs (bf16 accumulation); each
    block partial is rescaled with gmm_v2's own helper and scale dtype."""
    dt = x.dtype
    k = x.shape[1]
    block = min(_LHS_QUANT_BLOCK, k)
    acc = None
    for start in range(0, k, block):
        q, scale = _quant_rows(x[:, start : start + block], fp8_dtype=fp8_dtype)
        partial = _scaled_block_dot(
            q, scale, w[start : start + block, :], w_scale, dt=dt
        )
        acc = partial if acc is None else acc + partial
    return acc


def _kernel(
    ids_ref,
    wts_ref,
    x_ref,
    w1_ref,
    s1_ref,
    w2_ref,
    s2_ref,
    o_ref,
    acc_ref,
    *,
    n,
    limit,
    fp8_dtype,
):
    s = pl.program_id(0)

    @pl.when(s == 0)
    def _():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    dt = o_ref.dtype
    dot = functools.partial(_block_quant_dot, fp8_dtype=fp8_dtype)
    gate_up = dot(x_ref[...], w1_ref[0], s1_ref[0])
    gate, up = gate_up[:, :n], gate_up[:, n:]
    if limit is not None:
        gate = jnp.minimum(gate, limit)
        up = jnp.clip(up, -limit, limit)
    h = (jax.nn.silu(gate.astype(jnp.float32)) * up.astype(jnp.float32)).astype(dt)
    y = dot(h, w2_ref[0], s2_ref[0])
    acc_ref[...] += y.astype(jnp.float32) * wts_ref[s]

    @pl.when(s == pl.num_programs(0) - 1)
    def _():
        o_ref[...] = acc_ref[...].astype(dt)


def supports_few_tokens(tokens: int, hidden: int, two_n: int) -> bool:
    # Every grid step computes all rows, so wider batches waste MXU work.
    return 1 < tokens <= _MAX_TOKENS and supports(1, hidden, two_n)


def _few_token_kernel(
    uniq_ref,
    count_ref,
    wv_ref,
    x_ref,
    w1_ref,
    s1_ref,
    w2_ref,
    s2_ref,
    o_ref,
    acc_ref,
    *,
    n,
    limit,
    fp8_dtype,
):
    s = pl.program_id(0)

    @pl.when(s == 0)
    def _():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    # Steps past the distinct-expert count repeat the last expert's blocks, so
    # the pipeline fetches nothing new; skip their compute.
    @pl.when(s < count_ref[0])
    def _():
        dt = o_ref.dtype
        dot = functools.partial(_block_quant_dot, fp8_dtype=fp8_dtype)
        gate_up = dot(x_ref[...], w1_ref[0], s1_ref[0])
        gate, up = gate_up[:, :n], gate_up[:, n:]
        if limit is not None:
            gate = jnp.minimum(gate, limit)
            up = jnp.clip(up, -limit, limit)
        h = (jax.nn.silu(gate.astype(jnp.float32)) * up.astype(jnp.float32)).astype(dt)
        y = dot(h, w2_ref[0], s2_ref[0])
        # [tokens, 1] routing weight of this expert per token, 0 if not selected.
        acc_ref[...] += y.astype(jnp.float32) * wv_ref[0]

    @pl.when(s == pl.num_programs(0) - 1)
    def _():
        o_ref[...] = acc_ref[...].astype(o_ref.dtype)


def _distinct_experts(topk_ids, topk_weights, num_experts):
    """Distinct selected experts padded with the last one, their count, and the
    [slots, tokens, 1] f32 weight of each slot's expert per token. Ids outside
    [0, num_experts) (padding rows) select nothing."""
    tokens, k = topk_ids.shape
    slots = tokens * k
    ids = topk_ids.astype(jnp.int32)
    valid = (ids >= 0) & (ids < num_experts)
    srt = jnp.sort(jnp.where(valid, ids, num_experts).reshape(slots))
    first = jnp.concatenate([jnp.ones((1,), bool), srt[1:] != srt[:-1]])
    first = first & (srt < num_experts)
    count = jnp.sum(first.astype(jnp.int32))
    pos = jnp.where(first, jnp.cumsum(first.astype(jnp.int32)) - 1, slots)
    uniq = jnp.zeros((slots,), jnp.int32).at[pos].set(srt, mode="drop")
    last = uniq[jnp.maximum(count - 1, 0)]
    live = jnp.arange(slots) < count
    uniq = jnp.where(live, uniq, last)
    hit = (uniq[:, None, None] == ids[None]) & valid[None] & live[:, None, None]
    weights = jnp.sum(
        jnp.where(hit, topk_weights.astype(jnp.float32)[None], 0.0), axis=-1
    )
    return uniq, count.reshape(1), weights.reshape(slots, tokens, 1)


def moe_stream_few_tokens(
    x: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    w1: jax.Array,
    w1_scale: jax.Array,
    w2: jax.Array,
    w2_scale: jax.Array,
    clamp_limit: float | None,
) -> jax.Array:
    """x [T, H]; ids / weights [T, k]; weights as moe_stream_bs1.

    Streams each distinct selected expert's weights once for all T rows. Sums
    experts in id order rather than each token's top-k order, so the f32
    combine is not bit-identical to the routed path. Returns [T, H]."""
    tokens, hidden = x.shape
    num_experts, _, two_n = w1.shape
    n = two_n // 2
    slots = tokens * topk_ids.shape[1]
    uniq, count, weights = _distinct_experts(topk_ids, topk_weights, num_experts)
    s1 = w1_scale.reshape(num_experts, 1, two_n).astype(jnp.float32)
    s2 = w2_scale.reshape(num_experts, 1, hidden).astype(jnp.float32)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(slots,),
        in_specs=[
            pl.BlockSpec((1, tokens, 1), lambda s, u, c: (s, 0, 0)),
            pl.BlockSpec((tokens, hidden), lambda s, u, c: (0, 0)),
            pl.BlockSpec((1, hidden, two_n), lambda s, u, c: (u[s], 0, 0)),
            pl.BlockSpec((1, 1, two_n), lambda s, u, c: (u[s], 0, 0)),
            pl.BlockSpec((1, n, hidden), lambda s, u, c: (u[s], 0, 0)),
            pl.BlockSpec((1, 1, hidden), lambda s, u, c: (u[s], 0, 0)),
        ],
        out_specs=pl.BlockSpec((tokens, hidden), lambda s, u, c: (0, 0)),
        scratch_shapes=[pltpu.VMEM((tokens, hidden), jnp.float32)],
    )
    return pl.pallas_call(
        functools.partial(
            _few_token_kernel, n=n, limit=clamp_limit, fp8_dtype=w1.dtype
        ),
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((tokens, hidden), x.dtype),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        name=f"moe_stream_few_{tokens}x{num_experts}x{hidden}x{two_n}",
    )(uniq, count, weights, x, w1, s1, w2, s2)


def moe_stream_bs1(
    x: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    w1: jax.Array,
    w1_scale: jax.Array,
    w2: jax.Array,
    w2_scale: jax.Array,
    clamp_limit: float | None,
) -> jax.Array:
    """x [1, H]; ids / weights [1, k]; w1 [E, H, 2n], w2 [E, n, H] FP8 with
    per-channel scales [E, 1, 1, 2n] / [E, 1, 1, H]. Returns [1, H]. Ids
    outside [0, E) (TopK's padded tokens) contribute nothing."""
    _, hidden = x.shape
    k = topk_ids.shape[1]
    num_experts, _, two_n = w1.shape
    n = two_n // 2
    ids = topk_ids.reshape(k).astype(jnp.int32)
    valid = (ids >= 0) & (ids < num_experts)
    ids = jnp.where(valid, ids, 0)
    wts = jnp.where(valid, topk_weights.reshape(k).astype(jnp.float32), 0.0)
    s1 = w1_scale.reshape(num_experts, 1, two_n).astype(jnp.float32)
    s2 = w2_scale.reshape(num_experts, 1, hidden).astype(jnp.float32)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(k,),
        in_specs=[
            pl.BlockSpec((1, hidden), lambda s, ids, wts: (0, 0)),
            pl.BlockSpec((1, hidden, two_n), lambda s, ids, wts: (ids[s], 0, 0)),
            pl.BlockSpec((1, 1, two_n), lambda s, ids, wts: (ids[s], 0, 0)),
            pl.BlockSpec((1, n, hidden), lambda s, ids, wts: (ids[s], 0, 0)),
            pl.BlockSpec((1, 1, hidden), lambda s, ids, wts: (ids[s], 0, 0)),
        ],
        out_specs=pl.BlockSpec((1, hidden), lambda s, ids, wts: (0, 0)),
        scratch_shapes=[pltpu.VMEM((1, hidden), jnp.float32)],
    )
    return pl.pallas_call(
        functools.partial(_kernel, n=n, limit=clamp_limit, fp8_dtype=w1.dtype),
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((1, hidden), x.dtype),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        name=f"moe_stream_bs1_{num_experts}x{hidden}x{two_n}",
    )(ids, wts, x, w1, s1, w2, s2)


class RingConfig(NamedTuple):
    """Static schedule of the ring kernel, swept at 256 x 6144 x 256 FP8 on tpu7x:
    from two experts ahead the DMA ring saturates HBM, so slots 4-8 and 1-4 DMAs per
    slab are within +-2% of these at T = 1-64."""

    # Distinct experts resident or in flight: slots - 1 experts' DMAs run ahead.
    slots: int = 6
    # Row-chunk DMAs per w1 / w2 slab, to keep more descriptors in flight.
    w1_dmas: int = 2
    w2_dmas: int = 1
    # Above this many tokens each expert runs w2 on its own gathered rows only
    # (all rows: +4% at 32 tokens, +29% at 64; gathered rows: +4.5% at 16).
    gather_above: int = 8
    # Rows per gathered chunk.
    gather_rows: int = 8


class _Ring(NamedTuple):
    """The expert ring: HBM weights, VMEM slots and their DMA semaphores."""

    w1_hbm: object
    s1_hbm: object
    w2_hbm: object
    s2_hbm: object
    w1_buf: object
    s1_buf: object
    w2_buf: object
    s2_buf: object
    sems: tuple
    w1_dmas: int
    w2_dmas: int

    def copies(self, e, slot):
        """(gate_up copies, down copies) of expert e into slot."""
        rows1 = self.w1_hbm.shape[1] // self.w1_dmas
        rows2 = self.w2_hbm.shape[1] // self.w2_dmas
        sem_w1, sem_s1, sem_w2, sem_s2 = self.sems
        first = [
            pltpu.make_async_copy(
                self.w1_hbm.at[e, pl.ds(c * rows1, rows1)],
                self.w1_buf.at[slot, pl.ds(c * rows1, rows1)],
                sem_w1.at[slot],
            )
            for c in range(self.w1_dmas)
        ] + [
            pltpu.make_async_copy(
                self.s1_hbm.at[e], self.s1_buf.at[slot], sem_s1.at[slot]
            )
        ]
        second = [
            pltpu.make_async_copy(
                self.w2_hbm.at[e, pl.ds(c * rows2, rows2)],
                self.w2_buf.at[slot, pl.ds(c * rows2, rows2)],
                sem_w2.at[slot],
            )
            for c in range(self.w2_dmas)
        ] + [
            pltpu.make_async_copy(
                self.s2_hbm.at[e], self.s2_buf.at[slot], sem_s2.at[slot]
            )
        ]
        return first, second

    def start(self, e, slot):
        first, second = self.copies(e, slot)
        for cp in first + second:
            cp.start()


def _stack_rows(rows):
    """[1, N] rows into one [8, N] array (missing rows zero), by sublane select."""
    sub = jax.lax.broadcasted_iota(jnp.int32, (8, rows[0].shape[1]), 0)
    out = jnp.zeros(sub.shape, rows[0].dtype)
    for r, row in enumerate(rows):
        out = jnp.where(sub == r, row, out)
    return out


def _split_rows(v):
    """Non-negative ints below 1024 as two bf16-exact rows: v = 32 hi + lo."""
    return [v >> 5, v & 31]


def _join_rows(m, r):
    return m[r : r + 1] * 32 + m[r + 1 : r + 2]


def _hit(ids, j, lane, num_experts):
    """[T, lanes] one-hot of top-k column j over expert lanes (invalid: none)."""
    return (ids[:, j : j + 1] == lane) & (lane < num_experts)


def _expert_counts(ids, lane, num_experts):
    """Per-token one-hot counts [T, lanes], per-expert pair counts [1, lanes],
    and each expert's first pair row [1, lanes] (exclusive prefix sum)."""
    row_hits = sum(
        _hit(ids, j, lane, num_experts).astype(jnp.int32) for j in range(ids.shape[1])
    )
    hist = jnp.sum(row_hits, axis=0, keepdims=True)
    present = (hist > 0).astype(jnp.int32)
    sub = jax.lax.broadcasted_iota(jnp.int32, (lane.shape[1], 1), 0)
    inclusive = jnp.dot(
        _stack_rows([present] + _split_rows(hist)).astype(jnp.bfloat16),
        (sub <= lane).astype(jnp.bfloat16),
        preferred_element_type=jnp.float32,
    ).astype(jnp.int32)
    return row_hits, hist, present, inclusive


def _expert_tables(ids_ref, tab_v, tab_s, sem, *, num_experts):
    """Distinct experts of ids_ref [T, k] in ascending order into SMEM, on the
    vector unit: tab_s row 0 the distinct ids, row 1 / 2 each one's first pair
    row and pair count, [3, 0] the count. A one-hot histogram over expert
    lanes, then the prefix sums and the compaction as bf16 matmuls with 0/1
    matrices (exact: integer operands below 256, one f32 sum per output).
    Returns the count."""
    ep = tab_v.shape[1]
    lane = jax.lax.broadcasted_iota(jnp.int32, (1, ep), 1)
    sub = jax.lax.broadcasted_iota(jnp.int32, (ep, 1), 0)
    _, hist, present, inclusive = _expert_counts(ids_ref[...], lane, num_experts)
    rank = inclusive[0:1] - present
    first = _join_rows(inclusive, 1) - hist
    # [r, e]: expert e is the r-th distinct one.
    pick = ((sub == rank) & (present > 0)).astype(jnp.bfloat16)
    picked = jax.lax.dot_general(
        _stack_rows(_split_rows(lane) + _split_rows(first) + _split_rows(hist)).astype(
            jnp.bfloat16
        ),
        pick,
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.int32)
    count = jnp.broadcast_to(inclusive[0:1, ep - 1 : ep], (1, ep))
    tab_v[...] = _stack_rows(
        [_join_rows(picked, 0), _join_rows(picked, 2), _join_rows(picked, 4), count]
    )
    cp = pltpu.make_async_copy(tab_v, tab_s, sem)
    cp.start()
    cp.wait()
    return tab_s[3, 0]


def _pair_rows(ids_ref, pos_v, pos_s, sem, *, num_experts, lanes):
    """pos_s [T, k]: the pair row of every top-k slot (T k for an invalid one),
    tokens in order within an expert, as in _expert_tables' off / cnt."""
    ids = ids_ref[...]
    tokens, k = ids.shape
    lane = jax.lax.broadcasted_iota(jnp.int32, (1, lanes), 1)
    row_hits, hist, _, inclusive = _expert_counts(ids, lane, num_experts)
    first = _join_rows(inclusive, 1) - hist
    tok_sub = jax.lax.broadcasted_iota(jnp.int32, (tokens, tokens), 0)
    tok_lane = jax.lax.broadcasted_iota(jnp.int32, (tokens, tokens), 1)
    # [t, e]: first row of expert e plus its pairs from tokens before t.
    dest = first + jnp.dot(
        (tok_lane < tok_sub).astype(jnp.bfloat16),
        row_hits.astype(jnp.bfloat16),
        preferred_element_type=jnp.float32,
    ).astype(jnp.int32)
    slot_lane = jax.lax.broadcasted_iota(jnp.int32, (tokens, k), 1)
    pos = jnp.full((tokens, k), tokens * k, jnp.int32)
    for j in range(k):
        h = _hit(ids, j, lane, num_experts)
        row = jnp.sum(jnp.where(h, dest, 0), axis=1, keepdims=True)
        ok = jnp.max(h.astype(jnp.int32), axis=1, keepdims=True) > 0
        pos = jnp.where(slot_lane == j, jnp.where(ok, row, tokens * k), pos)
        # A repeated id within one token takes the next row.
        dest = dest + h.astype(jnp.int32)
    pos_v[...] = pos
    cp = pltpu.make_async_copy(pos_v, pos_s, sem)
    cp.start()
    cp.wait()


class _Tables(NamedTuple):
    """SMEM routing tables: tab rows as in _expert_tables; tok / wt [T k + 1]
    hold the routed pairs grouped by expert (the last row takes invalid slots)."""

    tab: object
    tok: object
    wt: object

    def uniq(self, i):
        return self.tab[0, i]

    def off(self, i):
        return self.tab[1, i]

    def cnt(self, i):
        return self.tab[2, i]


def _one_token_tables(ids_s, wts_s, t, *, num_experts):
    """moe_stream_bs1's schedule: the k slots in top-k order, an invalid one on
    expert 0 with weight 0."""
    k = ids_s.shape[1]
    for i in range(k):
        e = ids_s[0, i]
        ok = (e >= 0) & (e < num_experts)
        t.tab[0, i] = jnp.where(ok, e, 0)
        t.wt[i] = jnp.where(ok, wts_s[0, i], 0.0)
    return jnp.int32(k)


def _place_pairs(pos_s, wts_s, t):
    """Each valid slot's (token, weight) into its pair row (invalid slots: the spare)."""
    tokens, k = pos_s.shape

    def place_token(tok, carry):
        for j in range(k):
            p = pos_s[tok, j]
            t.tok[p] = tok
            t.wt[p] = wts_s[tok, j]
        return carry

    jax.lax.fori_loop(0, tokens, place_token, 0)


def _ring_kernel(
    ids_s,
    wts_s,
    x_ref,
    ids_ref,
    wts_ref,
    w1_hbm,
    s1_hbm,
    w2_hbm,
    s2_hbm,
    o_ref,
    w1_buf,
    s1_buf,
    w2_buf,
    s2_buf,
    sem_w1,
    sem_s1,
    sem_w2,
    sem_s2,
    tab_v,
    tab_s,
    pos_v,
    pos_s,
    tab_sem,
    tok_s,
    wt_s,
    xq_ref,
    xs_ref,
    acc_ref,
    h_ref,
    hg_ref,
    y_ref,
    *,
    n,
    k,
    limit,
    fp8_dtype,
    cfg,
    gather,
):
    dt = o_ref.dtype
    tokens, hidden = x_ref.shape
    block = min(_LHS_QUANT_BLOCK, hidden)
    ring = _Ring(
        w1_hbm,
        s1_hbm,
        w2_hbm,
        s2_hbm,
        w1_buf,
        s1_buf,
        w2_buf,
        s2_buf,
        (sem_w1, sem_s1, sem_w2, sem_s2),
        cfg.w1_dmas,
        cfg.w2_dmas,
    )
    num_experts = w1_hbm.shape[0]
    t = _Tables(tab_s, tok_s, wt_s)
    if tokens == 1:
        count = _one_token_tables(ids_s, wts_s, t, num_experts=num_experts)
    else:
        count = _expert_tables(ids_ref, tab_v, tab_s, tab_sem, num_experts=num_experts)
    for i in range(cfg.slots - 1):
        pl.when(i < count)(functools.partial(lambda i: ring.start(t.uniq(i), i), i))
    if gather:
        # While the first experts' weights are in flight.
        _pair_rows(
            ids_ref,
            pos_v,
            pos_s,
            tab_sem,
            num_experts=num_experts,
            lanes=tab_v.shape[1],
        )
        _place_pairs(pos_s, wts_s, t)

    # x is quantized once per call, with the per-expert code's exact ops.
    for b in range(hidden // block):
        q, scale = _quant_rows(x_ref[:, pl.ds(b * block, block)], fp8_dtype=fp8_dtype)
        xq_ref[:, pl.ds(b * block, block)] = q
        xs_ref[b] = scale.astype(jnp.float32)
    acc_ref[...] = jnp.zeros_like(acc_ref)
    if gather:
        hg_ref[...] = jnp.zeros_like(hg_ref)

    def gate_up(slot):
        acc = None
        s1 = s1_buf[slot]
        for b in range(hidden // block):
            q, scale = xq_ref[:, pl.ds(b * block, block)], xs_ref[b].astype(dt)
            partial = _scaled_block_dot(
                q, scale, w1_buf[slot, pl.ds(b * block, block), :], s1, dt=dt
            )
            acc = partial if acc is None else acc + partial
        gate, up = acc[:, :n], acc[:, n:]
        if limit is not None:
            gate = jnp.minimum(gate, limit)
            up = jnp.clip(up, -limit, limit)
        return (jax.nn.silu(gate.astype(jnp.float32)) * up.astype(jnp.float32)).astype(
            dt
        )

    def down(h, slot):
        return _block_quant_dot(h, w2_buf[slot], s2_buf[slot], fp8_dtype=fp8_dtype)

    def combine_all(i, h, slot):
        y = down(h, slot).astype(jnp.float32)
        if tokens == 1:
            acc_ref[...] += y * t.wt[i]
            return
        # [tokens, 1] routing weight of this expert per token, 0 if not selected;
        # ids outside the expert range never match.
        wv = jnp.sum(
            jnp.where(ids_ref[...] == t.uniq(i), wts_ref[...], 0.0),
            axis=1,
            keepdims=True,
        )
        acc_ref[...] += y * wv

    def gathered_chunks(i, rows_fn):
        """rows_fn(base, live) per chunk of the expert's routed pairs, then each
        routed row of y_ref is added to its token's accumulator."""
        off, cnt = t.off(i), t.cnt(i)
        rows = cfg.gather_rows

        def chunk(c, carry):
            base = off + c * rows
            live = jnp.minimum(rows, cnt - c * rows)
            rows_fn(base, live)

            def scatter_row(j, carry):
                acc_ref[pl.ds(t.tok[base + j], 1), :] += (
                    y_ref[pl.ds(j, 1), :] * t.wt[base + j]
                )
                return carry

            jax.lax.fori_loop(0, live, scatter_row, 0)
            return carry

        jax.lax.fori_loop(0, (cnt + rows - 1) // rows, chunk, 0)

    def combine_rows(i, h, slot):
        h_ref[...] = h.astype(jnp.float32)

        def rows_fn(base, live):
            def gather_row(j, carry):
                hg_ref[pl.ds(j, 1), :] = h_ref[pl.ds(t.tok[base + j], 1), :]
                return carry

            jax.lax.fori_loop(0, live, gather_row, 0)
            y_ref[...] = down(hg_ref[...].astype(dt), slot).astype(jnp.float32)

        gathered_chunks(i, rows_fn)

    def expert(i, carry):
        slot = i % cfg.slots
        ahead = i + cfg.slots - 1
        pl.when(ahead < count)(lambda: ring.start(t.uniq(ahead), ahead % cfg.slots))
        first, second = ring.copies(0, slot)
        for cp in first:
            cp.wait()
        h = gate_up(slot)
        for cp in second:
            cp.wait()
        (combine_rows if gather else combine_all)(i, h, slot)
        return carry

    jax.lax.fori_loop(0, count, expert, 0)
    o_ref[...] = acc_ref[...].astype(dt)


def moe_stream_ring(
    x: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    w1: jax.Array,
    w1_scale: jax.Array,
    w2: jax.Array,
    w2_scale: jax.Array,
    clamp_limit: float | None,
    cfg: RingConfig = RingConfig(),
) -> jax.Array:
    """x [T, H]; ids / weights [T, k]; weights as moe_stream_bs1. Returns [T, H].

    One pass over the distinct selected experts, found in-kernel from the
    top-k ids: each expert's weights are fetched once through a ring of
    ``cfg.slots`` VMEM slots, x is quantized once per call, and above
    ``cfg.gather_above`` tokens the down projection runs on the expert's routed
    rows only. Per token, experts are summed in the order moe_stream_bs1 (one
    token) / moe_stream_few_tokens use, with the same per-expert math, so the
    output is bit-identical to theirs."""
    tokens, hidden = x.shape
    num_experts, _, two_n = w1.shape
    n = two_n // 2
    k = topk_ids.shape[1]
    slots = tokens * k
    ids = topk_ids.astype(jnp.int32)
    wts = topk_weights.astype(jnp.float32)
    # In HBM: XLA would otherwise prefetch the whole scale tensors into VMEM per call.
    w1, s1, w2, s2 = (
        pltpu.with_memory_space_constraint(a, pltpu.HBM)
        for a in (
            w1,
            w1_scale.reshape(num_experts, 1, two_n).astype(jnp.float32),
            w2,
            w2_scale.reshape(num_experts, 1, hidden).astype(jnp.float32),
        )
    )
    # One token never gathers: its tables hold no pair rows.
    gather = tokens > max(1, cfg.gather_above)
    rows = cfg.gather_rows if gather else 8
    expert_bytes = hidden * two_n + n * hidden + 4 * (two_n + hidden)
    # VMEM per slot; the scale rows pad to 8 sublanes.
    slot_bytes = hidden * two_n + n * hidden + 4 * 8 * (two_n + hidden)
    cfg = cfg._replace(slots=max(2, min(cfg.slots, _RING_BUDGET // slot_bytes)))
    work_bytes = tokens * hidden * (1 + 4) + 3 * rows * hidden * 4
    f32, i32 = jnp.float32, jnp.int32
    # Expert lanes of the routing tables (bf16-exact ids need fewer than 1024).
    lanes = max(128, -(-num_experts // 128) * 128)
    assert lanes < 1024, num_experts
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(1,),
        in_specs=[
            pl.BlockSpec((tokens, hidden), lambda *_: (0, 0)),
            pl.BlockSpec((tokens, k), lambda *_: (0, 0)),
            pl.BlockSpec((tokens, k), lambda *_: (0, 0)),
        ]
        + [pl.BlockSpec(memory_space=pltpu.HBM)] * 4,
        out_specs=pl.BlockSpec((tokens, hidden), lambda *_: (0, 0)),
        scratch_shapes=[
            pltpu.VMEM((cfg.slots, hidden, two_n), w1.dtype),
            pltpu.VMEM((cfg.slots, 1, two_n), f32),
            pltpu.VMEM((cfg.slots, n, hidden), w2.dtype),
            pltpu.VMEM((cfg.slots, 1, hidden), f32),
        ]
        + [pltpu.SemaphoreType.DMA((cfg.slots,))] * 4
        + [
            pltpu.VMEM((8, lanes), i32),
            pltpu.SMEM((8, lanes), i32),
            pltpu.VMEM((tokens, k), i32),
            pltpu.SMEM((tokens, k), i32),
            pltpu.SemaphoreType.DMA,
            pltpu.SMEM((slots + 1,), i32),
            pltpu.SMEM((slots + 1,), f32),
        ]
        + [
            pltpu.VMEM((tokens, hidden), w1.dtype),
            pltpu.VMEM((hidden // min(_LHS_QUANT_BLOCK, hidden), tokens, 1), f32),
            pltpu.VMEM((tokens, hidden), f32),
            pltpu.VMEM((tokens, n), f32),
            pltpu.VMEM((rows, n), f32),
            pltpu.VMEM((rows, hidden), f32),
        ],
    )
    return pl.pallas_call(
        functools.partial(
            _ring_kernel,
            n=n,
            k=k,
            limit=clamp_limit,
            fp8_dtype=w1.dtype,
            cfg=cfg,
            gather=gather,
        ),
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((tokens, hidden), x.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            # Every index is in range by construction (ids clamped to [0, E));
            # the checks cost ~40 scalar bundles per DMA issue.
            disable_bounds_checks=True,
            vmem_limit_bytes=min(
                cfg.slots * slot_bytes + work_bytes + 16 * 1024 * 1024,
                60 * 1024 * 1024,
            ),
        ),
        cost_estimate=pl.CostEstimate(
            flops=2 * slots * 3 * hidden * n,
            transcendentals=slots * n,
            bytes_accessed=min(slots, num_experts) * expert_bytes,
        ),
        name=f"moe_stream_ring_{tokens}x{num_experts}x{hidden}x{two_n}",
    )(ids, wts, x, ids, wts, w1, s1, w2, s2)


def maybe_moe_stream(
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    w1_scale,
    w2_scale,
    w1_bias,
    w2_bias,
    *,
    activation_name,
    no_combine,
    use_group_offset,
    w_quant_bits,
):
    """The streaming kernel's output for a fused-MoE call it covers, else None.

    Covers 1..SGLANG_TPU_STREAMING_MOE_MAX_TOKENS bf16 tokens with every expert
    local (EP = 1), unbiased FP8 experts with per-channel scales, plain or
    clamped SiLU, and experts small enough for VMEM.
    """
    if activation_name == "silu":
        clamp_limit = None
    elif activation_name.startswith("silu_and_mul_clamp:"):
        clamp_limit = float(activation_name.split(":", 1)[1])
    else:
        return None
    tokens, hidden = hidden_states.shape
    num_experts, w1_k, two_n = w1.shape
    if (
        no_combine
        or use_group_offset
        or w_quant_bits
        or w1_bias is not None
        or w2_bias is not None
        or w1_scale is None
        or w2_scale is None
        or hidden_states.dtype != jnp.bfloat16
        or w1.dtype != jnp.float8_e4m3fn
        or w2.dtype != jnp.float8_e4m3fn
        or w1_k != hidden
        or w2.shape != (num_experts, two_n // 2, hidden)
        or w1_scale.shape != (num_experts, 1, 1, two_n)
        or w2_scale.shape != (num_experts, 1, 1, hidden)
    ):
        return None
    if tpu_envs.SGLANG_TPU_ENABLE_STREAMING_MOE_RING.get():
        if not (
            supports(tokens, hidden, two_n)
            or supports_few_tokens(tokens, hidden, two_n)
        ):
            return None
        kernel = moe_stream_ring
    elif supports(tokens, hidden, two_n):
        kernel = moe_stream_bs1
    elif supports_few_tokens(tokens, hidden, two_n):
        kernel = moe_stream_few_tokens
    else:
        return None
    return kernel(
        hidden_states,
        topk_ids,
        topk_weights,
        w1,
        w1_scale,
        w2,
        w2_scale,
        clamp_limit,
    )
