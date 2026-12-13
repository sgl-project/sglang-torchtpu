# SPDX-License-Identifier: Apache-2.0
"""DSpark greedy Markov drafts over the vocab split across the attention-DP
ranks (SGLANG_TPU_DSV41_DSPARK_MARKOV_SHARD).

``dspark.greedy_markov_drafts`` reads the whole Markov tables at every draft
step: the w1 row lookup is a one-hot matmul over the full vocab and the bias is
``latent @ w2.T`` (2 x ~66 MB per step), after the
vocab-parallel head has already all-to-all'd full-vocab logits back to every
rank. Here, as the vocab-parallel head does for the logits, rank i holds vocab
rows [i*V/W, (i+1)*V/W) of the head, w1 and w2, and every rank works on every
rank's rows:

1. gather every rank's draft rows and anchor ids;
2. score them against the local head slice, once for all gamma steps;
3. per step: the owner of each previous token contributes its w1 row (local
   one-hot, psum -> the exact latent; for a finite BF16 w1 every rank instead
   reads the row from the full w1 it already holds, and the (value, index)
   gathers below are one packed all-to-all), every rank adds its slice of the bias
   and takes its local argmax, and the (value, index) pairs are gathered; the
   global pick is the largest value, ties to the lowest rank, i.e. the lowest
   vocab index, as torch.argmax's first maximum;
4. return each rank's own rows.

Each logit and bias is the same dot product as the unsharded path, rounded the
same way, so the drafts are equal on CPU; on TPU the smaller matmuls may reorder
the FP32 reductions (the vocab-parallel head's caveat), so a near-tie can flip.
The collectives pair across ranks: the DP lockstep draft forward calls it on
every rank with the same row count, as for the vocab-parallel head.

Note the Markov tables are sliced at load; the rank offset enters as a sharded
input rather than an axis index.
"""

import functools
import logging
from collections.abc import Callable

import torch

logger = logging.getLogger(__name__)

_AXIS = "model"
_W1 = "_tpu_markov_w1_slice"
_W2 = "_tpu_markov_w2_slice"
_RANK = "_tpu_markov_rank"
_FEWER = "_tpu_markov_fewer"
_DROP = "_tpu_markov_drop_w1_slice"
_LOGGED: set = set()
# MARKOV_LIVE_ROWS compacts only at per-rank buckets of at least this many requests.
_LIVE_ROWS_MIN_BS = 16
# MARKOV_FP8_PRE_GATHER quantizes before the row gather only at buckets of at least this.
_PRE_GATHER_MIN_BS = 16


def _rows_fp8(x):
    """Per-row FP8 e4m3 with an FP32 scale, as vocab_parallel_head._quantize_rows_fp8
    (the target FP8 head's row quantizer; a unit test pins the two equal). Kept here
    so this module stays loadable without the sglang imports of that one."""
    import jax.numpy as jnp

    values = x.astype(jnp.float32)
    scale = jnp.maximum(jnp.max(jnp.abs(values), axis=-1) / 448.0, 1e-12)
    return (values / scale[:, None]).astype(jnp.float8_e4m3fn), scale


def _pack_anchor_row(prev, width: int):
    """MARKOV_TAIL_LEAN_ANCHORS: [bs] int32 anchor ids -> one [1, width] uint16 row,
    each id as its two u16 halves (a bitcast: every bit pattern survives; no float
    conversion can touch them), zero padded."""
    import jax
    import jax.numpy as jnp

    bs = prev.shape[0]
    assert prev.dtype == jnp.int32, prev.dtype
    assert 2 * bs <= width, (bs, width)
    halves = jax.lax.bitcast_convert_type(prev, jnp.uint16).reshape(1, 2 * bs)
    return jnp.pad(halves, ((0, 0), (0, width - 2 * bs)))


def _unpack_anchor_row(row, bs: int):
    """The inverse of _pack_anchor_row: [..., width] uint16 -> [..., bs] int32."""
    import jax
    import jax.numpy as jnp

    halves = row[..., : 2 * bs].reshape(*row.shape[:-1], bs, 2)
    return jax.lax.bitcast_convert_type(halves, jnp.int32)


def _pick_global(values, indices):
    """MARKOV_TAIL_LEAN_PICK: the id ``indices[argmax(values, axis=0)]`` as one reduce.

    The comparator is jax.lax.argmax's own (_ArgMinMaxReducer(gt), the deployed
    reducer): the first operand's value is picked when it is larger or NaN, its
    position when its value is picked or the values are equal and its position is
    lower. Positions are the axis-0 iota argmax compares (the gather's mesh-axis
    order, not the rank buffer), and the vocab id rides with the position, so the
    pair stays the argmax's and its take. The identity (-inf, INT32_MAX) never wins a
    tie, so it cannot surface an id; argmax's (-inf, 0) identity can only tie to
    position 0, which the true argmax returns then anyway (every value -inf)."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    assert indices.dtype == jnp.int32, indices.dtype
    pos = jax.lax.broadcasted_iota(jnp.int32, values.shape, 0)
    big = np.array(np.iinfo(np.int32).max, np.int32)

    def reducer(op, acc):
        op_val, op_pos, op_id = op
        acc_val, acc_pos, acc_id = acc
        pick_val = jax.lax.bitwise_or(
            jax.lax.gt(op_val, acc_val), jax.lax.ne(op_val, op_val)
        )
        pick_pos = jax.lax.bitwise_or(
            pick_val,
            jax.lax.bitwise_and(
                jax.lax.eq(op_val, acc_val), jax.lax.lt(op_pos, acc_pos)
            ),
        )
        return (
            jax.lax.select(pick_val, op_val, acc_val),
            jax.lax.select(pick_pos, op_pos, acc_pos),
            jax.lax.select(pick_pos, op_id, acc_id),
        )

    _, _, ids = jax.lax.reduce(
        (values, pos, indices),
        (np.array(-np.inf, values.dtype), big, big),
        reducer,
        (0,),
    )
    return ids


def _not_compiling() -> bool:
    """False only while Dynamo (torch.compile) traces: a logger call there is a
    graph break. The direct tracer (tpu_compile_tracer=direct) also reports
    torch.compiler.is_compiling(), but runs Python, so it must still log."""
    import torch

    compiler = getattr(torch, "compiler", None)  # absent in torch-free JAX hosts
    dynamo = getattr(compiler, "is_dynamo_compiling", None)
    return dynamo is None or not dynamo()


def _log_once(key, msg: str, *args) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(msg, *args)


def _log_tail(part: str, used: bool, why: str, bs: int) -> None:
    if _not_compiling():
        _log_once(
            ("tail_lean", part, used, why, bs),
            "[dsv41] site=markov_tail_lean part=%s used=%s why=%s rows=%d",
            part,
            used,
            why,
            bs,
        )


def make_markov(
    mesh,
    world: int,
    vocab: int,
    gamma: int,
    fewer: bool = False,
    drop: bool = False,
    fp8: bool = False,
    step_major: bool = False,
    live_rows: bool = False,
    fp8_pre_gather: bool = False,
    row_all_gather: bool = False,
    tail_lean_anchors: bool = False,
    tail_lean_pick: bool = False,
    replicated_rows: bool = False,
):
    """The SPMD drafts over ``mesh``: (normed rows [W*bs*gamma, D] bf16, anchor
    ids [W*bs] int32, rank [W] int32, head [V, D], w1 [V, R], w2 [V, R]), all
    sharded on axis 0, -> drafts [W*bs, gamma] int32 sharded on axis 0.

    ``fewer`` (fewer collectives; prepare_markov_shard's choice): a 7th input, the
    full w1 [V, R] replicated on every rank. Each step's latent row is a local
    gather from it instead of the one-owner psum, and the step's (max, argmax)
    exchange packs both into one all-to-all. For a finite w1 the drafts are bitwise
    identical: the psum adds zeros to the owner's row, so the latent equals the row
    up to the sign of zero entries (-0.0 + 0.0 = +0.0), which no product or sum
    downstream can tell apart. A non-finite w1 would not be (0 * inf is NaN in the
    one-hot dot); prepare_markov_shard keeps the psum path then.

    ``drop`` (with ``fewer``; always at serving): the
    w1 slice, which the fewer drafts never read, is not an input (x, prev, rank,
    head, w2, w1_full). Kept as an operand, lowering discards its uses while the
    deferred traversal still references it, so every DSpark draft block compile
    took direct_compile's retain-on-missing-input fallback. Same body, one
    argument fewer: the drafts are identical.

    ``live_rows`` (SGLANG_TPU_DSV41_MARKOV_LIVE_ROWS): the caller marks dead rows
    with anchor id -1. At a per-rank bucket of at least _LIVE_ROWS_MIN_BS, when the
    gathered live rows fit in half of the W*bs rows, only those are scored (live
    rows first, then distinct dead rows up to the static half) and the drafts are
    scattered back; otherwise every row is scored. The live count is computed from
    the gathered ids, so it is the same on every rank and lax.cond takes one branch
    everywhere (its collectives pair). Each live row runs the same dot products and
    argmax as the full path. Live drafts are bitwise equal on CPU (every form) and
    on TPU at large per-rank decode buckets (fewer + step-major, BF16 and FP8 heads, both
    branches); as for the sharded head itself, a TPU near-tie is not guaranteed.
    Dead rows' drafts are unused.

    ``fp8_pre_gather`` (SGLANG_TPU_DSV41_MARKOV_FP8_PRE_GATHER, with ``fp8``): each
    rank quantizes its own rows (per row FP8 + FP32 scale, the same function the
    scoring applies after the gather) and exchanges those, so the row gather moves
    half the bytes; drafts are bitwise unchanged (per-row quantization commutes with
    moving rows). ``row_all_gather`` (SGLANG_TPU_DSV41_MARKOV_ROW_ALL_GATHER): the
    row gather is one tiled all_gather instead of W broadcast copies through an
    all_to_all (same rows, same order).

    ``tail_lean_anchors`` (SGLANG_TPU_DSV41_MARKOV_TAIL_LEAN_ANCHORS): on the plain
    BF16 row gather, each rank's anchor ids ride as one extra row (_pack_anchor_row;
    the rows travel as their u16 bit patterns) instead of their own all-to-all.
    Under fp8_pre_gather (at its buckets) or row_all_gather the anchors keep their
    own gather. ``tail_lean_pick`` (SGLANG_TPU_DSV41_MARKOV_TAIL_LEAN_PICK): each
    step's global pick is one reduce (_pick_global) instead of argmax +
    take_along_axis. Both move or select the same bits: the drafts are identical.

    ``replicated_rows`` (SGLANG_TPU_DSV41_MARKOV_REPLICATED_ROWS; the caller passes it
    only under the TP8 layout, where every rank holds the same rows and anchor ids):
    no row or anchor gather; each rank scores its own bs rows against its slice and
    returns their drafts. Every per-step exchange and pick is the gathered path's, and
    each (row, vocab) score is the same dot product, so where the ranks' rows are
    equal the drafts are too; where they differ, every rank still picks from the same
    exchanged pairs, so the ranks' drafts agree. The row-variant switches (pre-gather
    FP8, all-gather, lean anchors, live rows) have no gather to change and are inert.
    """
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    assert vocab % world == 0, f"vocab {vocab} is not divisible by {world} ranks"
    assert not (replicated_rows and live_rows), "live rows compact a gather"
    shard = vocab // world

    def gather(v):
        """Every rank's ``v`` stacked on a new axis 0: the vocab-parallel head's
        all-to-all of W copies (XLA's all-gather was unsafe there)."""
        copies = jnp.broadcast_to(v[None], (world, *v.shape))
        flat = copies.reshape(world * v.shape[0], *v.shape[1:])
        every = jax.lax.all_to_all(flat, _AXIS, 0, 0, tiled=True)
        return every.reshape(world, *v.shape)

    def gather_rows(v):
        """Every rank's rows ``v`` [rows, ...], rank-major: [W * rows, ...]."""
        if row_all_gather:
            return jax.lax.all_gather(v, _AXIS, axis=0, tiled=True)
        return gather(v).reshape(world * v.shape[0], *v.shape[1:])

    def take(every, sel):
        if isinstance(every, tuple):
            return tuple(e[sel] for e in every)
        return every[sel]

    def score(every, prev, rank, w, w1, w2, w1_full):
        """[n, gamma] drafts of the gathered rows ``every`` [n, gamma, D] (or,
        under fp8_pre_gather, their FP8 rows [n, gamma, D] and FP32 scales
        [n, gamma]) and their anchor ids ``prev`` [n]."""
        quantized = None
        if isinstance(every, tuple):
            q8, qs = every
            n, _, width = q8.shape
            if step_major:
                q8, qs = q8.transpose(1, 0, 2), qs.transpose(1, 0)
            quantized = (q8.reshape(n * gamma, width), qs.reshape(n * gamma))
            every = None
        else:
            n, _, width = every.shape
            every = every.reshape(n * gamma, width)
        if step_major and every is not None:
            # SGLANG_TPU_DSV41_MARKOV_STEP_MAJOR: score the rows in (step, row) order,
            # so each draft step reads one contiguous [W*bs, shard] block of base.
            # In (row, step) order every step slices a strided middle axis, and at
            # the 16-request bucket XLA relayouts each slice (a SparseCore
            # data-format call plus copies). Same per-row dot products.
            every = (
                every.reshape(n, gamma, width)
                .transpose(1, 0, 2)
                .reshape(n * gamma, width)
            )
        if fp8:
            # SGLANG_TPU_DSV41_MARKOV_FP8_HEAD: the FP8 slice the target head
            # scores (make_head_fp8): rows quantized per row, FP8 x FP8 into
            # FP32, both scales, rounded once to BF16 (its values exactly).
            w8, w_scale = w
            if quantized is not None:
                x8, x_scale = quantized
            else:
                x8, x_scale = _rows_fp8(every)
            part = jax.lax.dot_general(
                x8, w8, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            )
            base = (
                (part * x_scale[:, None] * w_scale[None, :])
                .astype(jnp.bfloat16)
                .astype(jnp.float32)
            )
        else:
            # As the vocab-parallel head: FP32 dot rounded once to BF16, then FP32.
            base = (
                jax.lax.dot_general(
                    every,
                    w,
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                .astype(jnp.bfloat16)
                .astype(jnp.float32)
            )
        if step_major:
            base = base.reshape(gamma, n, shard)
        else:
            base = base.reshape(n, gamma, shard)
        offset = rank[0] * shard
        lanes = jnp.arange(shard, dtype=jnp.int32)
        drafts = []
        for step in range(gamma):
            if w1_full is not None:
                assert w1_full.shape[0] >= vocab
                if w1 is not None:
                    assert w1_full.shape[1] == w1.shape[1]
                    assert w1_full.dtype == w1.dtype, (w1_full.dtype, w1.dtype)
                else:
                    # drop: no slice to check against; w2 has the latent width
                    # (its dtype may be FP32), and fewer requires a BF16 w1.
                    assert w1_full.shape[1] == w2.shape[1], (w1_full.shape, w2.shape)
                    assert w1_full.dtype == jnp.bfloat16, w1_full.dtype
                # The owner's row, read locally; ids outside the vocabulary get zeros,
                # as no owner matches them in the psum below.
                valid = (prev >= 0) & (prev < vocab)
                rowv = jnp.take(w1_full, jnp.clip(prev, 0, vocab - 1), axis=0)
                latent = jnp.where(valid[:, None], rowv, jnp.zeros_like(rowv))
            else:
                one_hot = ((prev - offset)[:, None] == lanes[None, :]).astype(w1.dtype)
                # One owner contributes its row, the others zeros: the sum is exact.
                part = jax.lax.dot_general(
                    one_hot,
                    w1,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                latent = jax.lax.psum(part, _AXIS).astype(w1.dtype)
            bias = (
                jax.lax.dot_general(
                    latent.astype(w2.dtype),
                    w2,
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                .astype(w2.dtype)
                .astype(jnp.float32)
            )
            score = (base[step] if step_major else base[:, step]) + bias
            value = jnp.max(score, axis=-1)
            index = jnp.argmax(score, axis=-1).astype(jnp.int32) + offset
            if w1_full is not None:
                # One exchange: the f32 maxima as int32 bits beside the argmax ids.
                packed = jnp.stack(
                    [jax.lax.bitcast_convert_type(value, jnp.int32), index]
                )
                every = gather(packed)  # [W, 2, n]
                values = jax.lax.bitcast_convert_type(every[:, 0], jnp.float32)
                indices = every[:, 1]
            else:
                values, indices = gather(value), gather(index)
            if tail_lean_pick:
                prev = _pick_global(values, indices)
            else:
                best = jnp.argmax(values, axis=0)  # first maximum: the lowest rank
                prev = jnp.take_along_axis(indices, best[None], axis=0)[0]
            drafts.append(prev)
        return jnp.stack(drafts, axis=1)

    def local(x, prev, rank, w, w1, w2, w1_full=None):
        rows, width = x.shape
        bs = prev.shape[0]
        if replicated_rows:
            if tail_lean_anchors:
                _log_tail("anchors", False, "replicated_rows", bs)
            if tail_lean_pick:
                _log_tail("pick", True, "on", bs)
            every = x.reshape(bs, gamma, width)
            return score(every, prev, rank, w, w1, w2, w1_full)
        nb = world * bs
        # Below a 16-request bucket the gather is small and the extra scale
        # exchange doesn't pay.
        pre = fp8 and fp8_pre_gather and bs >= _PRE_GATHER_MIN_BS
        lean = False
        if tail_lean_anchors:
            if pre:
                why = "fp8_pre_gather"
            elif row_all_gather:
                why = "row_all_gather"
            elif jnp.dtype(x.dtype).itemsize != 2:
                why = f"rows_{jnp.dtype(x.dtype).name}"
            elif 2 * bs > width:
                why = "width"
            else:
                lean, why = True, "plain_gather"
            _log_tail("anchors", lean, why, bs)
        if tail_lean_pick:
            _log_tail("pick", True, "on", bs)
        if pre:
            # Each rank's rows quantized where they live; the FP8 bytes travel as
            # uint8 (a bit pattern, exact) beside the FP32 per-row scales.
            q8, qs = _rows_fp8(x)
            q8 = gather_rows(jax.lax.bitcast_convert_type(q8, jnp.uint8))
            q8 = jax.lax.bitcast_convert_type(q8, jnp.float8_e4m3fn)
            every = (q8.reshape(nb, gamma, width), gather_rows(qs).reshape(nb, gamma))
        elif row_all_gather:
            every = gather_rows(x).reshape(nb, gamma, width)
        elif lean:
            # The rows as u16 bit patterns plus one row of this rank's anchor ids,
            # in the one all-to-all; sliced apart and bitcast back after it.
            bits = jnp.concatenate(
                [
                    jax.lax.bitcast_convert_type(x, jnp.uint16),
                    _pack_anchor_row(prev, width),
                ]
            )
            got = gather(bits)  # [W, rows + 1, width]
            every = jax.lax.bitcast_convert_type(got[:, :rows], x.dtype).reshape(
                nb, gamma, width
            )
            ids = _unpack_anchor_row(got[:, rows], bs).reshape(nb)
        else:
            # Flag off: exactly the original expression (keeps the exported IR, and
            # so the native cache key, unchanged).
            every = gather(x).reshape(nb, gamma, width)
        prev = ids if lean else gather(prev).reshape(nb)
        cap = nb // 2 if live_rows and bs >= _LIVE_ROWS_MIN_BS else 0
        if not cap:
            mine = score(every, prev, rank, w, w1, w2, w1_full)
        else:
            n_live = jnp.sum((prev >= 0).astype(jnp.int32))

            def compact(operands):
                every, prev = operands
                # Live rows first, then the dead rows, each in row order; built
                # here so the full branch pays only for the count.
                live = prev >= 0
                pos = jnp.where(
                    live,
                    jnp.cumsum(live.astype(jnp.int32)) - 1,
                    n_live + jnp.cumsum((~live).astype(jnp.int32)) - 1,
                )
                order = (
                    jnp.zeros((nb,), jnp.int32)
                    .at[pos]
                    .set(jnp.arange(nb, dtype=jnp.int32))
                )
                sel = order[:cap]
                part = score(take(every, sel), prev[sel], rank, w, w1, w2, w1_full)
                return jnp.zeros((nb, gamma), part.dtype).at[sel].set(part)

            def full(operands):
                every, prev = operands
                return score(every, prev, rank, w, w1, w2, w1_full)

            mine = jax.lax.cond(n_live <= cap, compact, full, (every, prev))
        return jax.lax.dynamic_slice(mine, (rank[0] * bs, 0), (bs, gamma))

    specs = (
        P(_AXIS, None),
        P(_AXIS),
        P(_AXIS),
        (P(_AXIS, None), P(_AXIS)) if fp8 else P(_AXIS, None),
        P(_AXIS, None),
        P(_AXIS, None),
    )

    if fewer and drop:

        def local_dropped(x, prev, rank, w, w2, w1_full):
            return local(x, prev, rank, w, None, w2, w1_full)

        def drafts(x, prev, rank, w, w2, w1_full):
            return jax.shard_map(
                local_dropped,
                mesh=mesh,
                in_specs=specs[:4] + specs[5:] + (P(),),
                out_specs=P(_AXIS, None),
                check_vma=False,
            )(x, prev, rank, w, w2, w1_full)

        return drafts

    if fewer:

        def drafts(x, prev, rank, w, w1, w2, w1_full):
            return jax.shard_map(
                local,
                mesh=mesh,
                in_specs=specs + (P(),),
                out_specs=P(_AXIS, None),
                check_vma=False,
            )(x, prev, rank, w, w1, w2, w1_full)

        return drafts

    def drafts(x, prev, rank, w, w1, w2):
        return jax.shard_map(
            local,
            mesh=mesh,
            in_specs=specs,
            out_specs=P(_AXIS, None),
            check_vma=False,
        )(x, prev, rank, w, w1, w2)

    return drafts


def _build_op_fp8(
    mesh,
    fn,
    world,
    vocab,
    width,
    rank_dim,
    gamma,
    fewer,
    drop,
    step_major=False,
    live_rows=False,
    fp8_pre_gather=False,
    row_all_gather=False,
    tail_lean_anchors=False,
    tail_lean_pick=False,
    replicated_rows=False,
):
    """``_build_op`` for the FP8 head: ``w`` is the FP8 [V, D] slice and ``w_scale``
    its FP32 [V] per-row scales (the target head's buffers)."""
    import jax
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    row, vec = P(_AXIS, None), P(_AXIS)
    name = (
        (
            f"sglang_tpu_pallas::dsv41_dspark_markov_w{world}_v{vocab}_d{width}"
            f"_r{rank_dim}_g{gamma}_f8"
        )
        + ("_sm" if step_major else "")
        + ("_lr" if live_rows else "")
        + ("_pq" if fp8_pre_gather else "")
        + ("_ag" if row_all_gather else "")
        + ("_la" if tail_lean_anchors else "")
        + ("_lp" if tail_lean_pick else "")
        + ("_rr" if replicated_rows else "")
    )
    out = (P(_AXIS, None),)
    if fewer and drop:

        def _wrapped_dropped(
            x: jax.Array,
            prev: jax.Array,
            rank: jax.Array,
            w: jax.Array,
            w_scale: jax.Array,
            w2: jax.Array,
            w1_full: jax.Array,
        ) -> jax.Array:
            return fn(x, prev, rank, (w, w_scale), w2, w1_full)

        specs = (row, vec, vec, row, vec, row, P())
        return cpu_export_jax_op(
            name + "_fc6",
            _wrapped_dropped,
            mesh=mesh,
            input_partition_specs=specs,
            output_partition_specs=out,
        )
    if fewer:

        def _wrapped_fewer(
            x: jax.Array,
            prev: jax.Array,
            rank: jax.Array,
            w: jax.Array,
            w_scale: jax.Array,
            w1: jax.Array,
            w2: jax.Array,
            w1_full: jax.Array,
        ) -> jax.Array:
            return fn(x, prev, rank, (w, w_scale), w1, w2, w1_full)

        specs = (row, vec, vec, row, vec, row, row, P())
        return cpu_export_jax_op(
            name + "_fc",
            _wrapped_fewer,
            mesh=mesh,
            input_partition_specs=specs,
            output_partition_specs=out,
        )

    def _wrapped(
        x: jax.Array,
        prev: jax.Array,
        rank: jax.Array,
        w: jax.Array,
        w_scale: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
    ) -> jax.Array:
        return fn(x, prev, rank, (w, w_scale), w1, w2)

    specs = (row, vec, vec, row, vec, row, row)
    return cpu_export_jax_op(
        name,
        _wrapped,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=out,
    )


def _step_major() -> bool:
    """SGLANG_TPU_DSV41_MARKOV_STEP_MAJOR; logged once."""
    from sglang_tpu.envs import envs as tpu_envs

    used = bool(tpu_envs.SGLANG_TPU_DSV41_MARKOV_STEP_MAJOR.get())
    _log_once(("step_major", used), "[dsv41] site=markov_step_major used=%s", used)
    return used


def _live_rows() -> bool:
    """SGLANG_TPU_DSV41_MARKOV_LIVE_ROWS; logged once."""
    from sglang_tpu.envs import envs as tpu_envs

    used = bool(tpu_envs.SGLANG_TPU_DSV41_MARKOV_LIVE_ROWS.get())
    _log_once(("live_rows", used), "[dsv41] site=markov_live_rows_flag used=%s", used)
    return used


def _live_kwargs() -> dict:
    """The _build_op keyword for MARKOV_LIVE_ROWS: present only when on, so the
    flag-off cache key (and op) stay exactly as without the flag."""
    return {"live_rows": True} if _live_rows() else {}


def _row_kwargs(fp8: bool) -> dict:
    """The _build_op keywords for MARKOV_FP8_PRE_GATHER (FP8 head only) and
    MARKOV_ROW_ALL_GATHER: present only when on (flag-off keys unchanged); logged
    once per value."""
    from sglang_tpu.envs import envs as tpu_envs

    out = {}
    pre = bool(tpu_envs.SGLANG_TPU_DSV41_MARKOV_FP8_PRE_GATHER.get())
    if pre and fp8:
        out["fp8_pre_gather"] = True
    if tpu_envs.SGLANG_TPU_DSV41_MARKOV_ROW_ALL_GATHER.get():
        out["row_all_gather"] = True
    all_gather = out.get("row_all_gather", False)
    _log_once(
        ("row_gather", pre, bool(fp8), all_gather),
        "[dsv41] site=markov_row_gather fp8_pre_gather=%s (fp8_head=%s) all_gather=%s",
        bool(pre and fp8),
        bool(fp8),
        all_gather,
    )
    return out


def _tail_lean_kwargs() -> dict:
    """The _build_op keywords for MARKOV_TAIL_LEAN (_ANCHORS / _PICK sub-switches):
    present only when on (flag-off keys unchanged); logged once per value. Per-bucket
    engagement is logged where the op traces (site=markov_tail_lean ... rows=)."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_MARKOV_TAIL_LEAN.get():
        return {}
    out = {}
    for part, kw, env in (
        (
            "anchors",
            "tail_lean_anchors",
            tpu_envs.SGLANG_TPU_DSV41_MARKOV_TAIL_LEAN_ANCHORS,
        ),
        ("pick", "tail_lean_pick", tpu_envs.SGLANG_TPU_DSV41_MARKOV_TAIL_LEAN_PICK),
    ):
        if env.get():
            out[kw] = True
        elif _not_compiling():
            _log_once(
                ("tail_lean_off", part),
                "[dsv41] site=markov_tail_lean part=%s used=False why=sub_switch_off",
                part,
            )
    return out


def _replicated_kwargs(bs: "int | None" = None) -> dict:
    """The _build_op keyword for MARKOV_REPLICATED_ROWS: present only when the flag is
    on under the TP8 layout (flag-off key unchanged); logged once per value (and per
    draft bucket ``bs`` at the draft call)."""
    from sglang_tpu.envs import envs as tpu_envs

    flag = bool(tpu_envs.SGLANG_TPU_DSV41_MARKOV_REPLICATED_ROWS.get())
    if not flag:
        return {}
    from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled

    used = dsv41_tp8_layout_enabled()
    if _not_compiling():
        _log_once(
            ("replicated_rows", used, bs),
            "[dsv41] site=markov_replicated_rows rows=%s used=%s why=%s",
            "load" if bs is None else bs,
            used,
            "tp8_layout" if used else "not_tp8_layout",
        )
    return {"replicated_rows": True} if used else {}


def _fp8_head(model) -> bool:
    """SGLANG_TPU_DSV41_MARKOV_FP8_HEAD with the target's FP8 vocab slice present
    (VOCAB_PARALLEL_FP8); logged once."""
    from sglang_tpu.envs import envs as tpu_envs

    flag = tpu_envs.SGLANG_TPU_DSV41_MARKOV_FP8_HEAD.get()
    has = getattr(getattr(model, "lm_head", None), "weight_fp8", None) is not None
    used = bool(flag and has)
    why = "flag_off" if not flag else ("fp8_slice" if has else "no_vocab_parallel_fp8")
    _log_once(
        ("fp8", used, why), "[dsv41] site=markov_fp8_head used=%s why=%s", used, why
    )
    return used


def _fewer_collectives(w1: torch.Tensor) -> bool:
    """Whether the fewer-collectives drafts apply: w1 is a finite BF16 table
    (the condition for them to equal the psum path); decided once at load."""
    # A BF16 one-hot product is exact on the MXU; an FP32 table would be rounded
    # by the default-precision dot but not by the gather.
    if w1.dtype != torch.bfloat16:
        logger.warning("DSpark Markov fewer collectives off: w1 is %s", w1.dtype)
        return False
    if bool(torch.isfinite(w1).all()):
        return True
    logger.warning("DSpark Markov fewer collectives off: w1 has non-finite entries")
    return False


@functools.cache
def _build_op(
    world: int,
    vocab: int,
    width: int,
    rank_dim: int,
    gamma: int,
    fewer: bool,
    drop: bool,
    fp8: bool = False,
    step_major: bool = False,
    live_rows: bool = False,
    fp8_pre_gather: bool = False,
    row_all_gather: bool = False,
    tail_lean_anchors: bool = False,
    tail_lean_pick: bool = False,
    replicated_rows: bool = False,
) -> Callable:
    """The torch op of ``make_markov``; builds the mesh, so call it at load.
    Each form has its own op name: ``_fc`` (7 operands), ``_fc6`` (``drop``);
    ``fp8`` (MARKOV_FP8_HEAD) adds ``_f8`` and a head-scale operand after ``w``;
    ``step_major`` (MARKOV_STEP_MAJOR) adds ``_sm``. Callers pass it only when True
    (never an explicit False), so the flag-off cache key stays the 8-tuple.
    ``live_rows`` (MARKOV_LIVE_ROWS) adds ``_lr``, ``fp8_pre_gather``
    (MARKOV_FP8_PRE_GATHER, FP8 head only) ``_pq`` and ``row_all_gather``
    (MARKOV_ROW_ALL_GATHER) ``_ag``, ``tail_lean_anchors`` / ``tail_lean_pick``
    (MARKOV_TAIL_LEAN) ``_la`` / ``_lp``, ``replicated_rows`` (MARKOV_REPLICATED_ROWS)
    ``_rr``; each is passed only when True, as a keyword."""
    import jax
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal.pallas import get_pallas_mesh

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    mesh = get_pallas_mesh((_AXIS,), (world,))
    from sglang_tpu.models.deepseek_v41.fused_ep_mesh_check import check_pallas_mesh

    check_pallas_mesh(
        mesh, site="markov", whole_chips=False
    )  # SGLANG_TPU_DSV41_FUSED_EP_MESH_CHECK
    fp8_pre_gather = bool(fp8_pre_gather and fp8)
    fn = make_markov(
        mesh,
        world,
        vocab,
        gamma,
        fewer,
        drop and fewer,
        fp8,
        step_major,
        live_rows,
        fp8_pre_gather,
        row_all_gather,
        tail_lean_anchors,
        tail_lean_pick,
        replicated_rows=replicated_rows,
    )
    if fp8:
        return _build_op_fp8(
            mesh,
            fn,
            world,
            vocab,
            width,
            rank_dim,
            gamma,
            fewer,
            drop,
            step_major,
            live_rows,
            fp8_pre_gather,
            row_all_gather,
            tail_lean_anchors,
            tail_lean_pick,
            replicated_rows,
        )
    specs = (
        P(_AXIS, None),
        P(_AXIS),
        P(_AXIS),
        P(_AXIS, None),
        P(_AXIS, None),
        P(_AXIS, None),
    )
    name = f"sglang_tpu_pallas::dsv41_dspark_markov_w{world}_v{vocab}_d{width}_r{rank_dim}_g{gamma}"
    if step_major:
        name += "_sm"
    if live_rows:
        name += "_lr"
    if row_all_gather:
        name += "_ag"
    if tail_lean_anchors:
        name += "_la"
    if tail_lean_pick:
        name += "_lp"
    if replicated_rows:
        name += "_rr"
    if fewer and drop:

        def _wrapped_dropped(
            x: jax.Array,
            prev: jax.Array,
            rank: jax.Array,
            w: jax.Array,
            w2: jax.Array,
            w1_full: jax.Array,
        ) -> jax.Array:
            return fn(x, prev, rank, w, w2, w1_full)

        return cpu_export_jax_op(
            name + "_fc6",
            _wrapped_dropped,
            mesh=mesh,
            input_partition_specs=specs[:4] + specs[5:] + (P(),),
            output_partition_specs=(P(_AXIS, None),),
        )
    if fewer:

        def _wrapped_fewer(
            x: jax.Array,
            prev: jax.Array,
            rank: jax.Array,
            w: jax.Array,
            w1: jax.Array,
            w2: jax.Array,
            w1_full: jax.Array,
        ) -> jax.Array:
            return fn(x, prev, rank, w, w1, w2, w1_full)

        return cpu_export_jax_op(
            name + "_fc",
            _wrapped_fewer,
            mesh=mesh,
            input_partition_specs=specs + (P(),),
            output_partition_specs=(P(_AXIS, None),),
        )

    def _wrapped(
        x: jax.Array,
        prev: jax.Array,
        rank: jax.Array,
        w: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
    ) -> jax.Array:
        return fn(x, prev, rank, w, w1, w2)

    return cpu_export_jax_op(
        name,
        _wrapped,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=(P(_AXIS, None),),
    )


def prepare_markov_shard(model) -> bool:
    """Slice this rank's vocab rows of the draft's Markov tables into buffers and
    build the op, at load (outside any trace). Returns whether it is ready."""
    import torch.distributed as dist

    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_DSPARK_MARKOV_SHARD.get():
        return False
    head = model.markov_head
    vocab = int(head.vocab_size)
    world, rank = dist.get_world_size(), dist.get_rank()
    w1 = head.markov_w1.weight
    if vocab % world or w1.device.type != "tpu":
        logger.info(
            "DSpark Markov shard off: vocab %d over %d ranks on %s",
            vocab,
            world,
            w1.device,
        )
        return False
    shard = vocab // world
    rows = slice(rank * shard, (rank + 1) * shard)
    head.register_buffer(_W1, w1.data[rows].contiguous().clone(), persistent=False)
    head.register_buffer(
        _W2, head.markov_w2.weight.data[rows].contiguous().clone(), persistent=False
    )
    head.register_buffer(
        _RANK,
        torch.tensor([rank], dtype=torch.int32, device=w1.device),
        persistent=False,
    )
    fewer = _fewer_collectives(w1.data)
    setattr(head, _FEWER, fewer)
    # The fewer op never reads the w1 slice, so it is not an operand: kept, the
    # discarded operand sends every draft block compile to direct_compile's
    # retain-on-missing-input fallback.
    drop = fewer
    setattr(head, _DROP, drop)
    lm_width = int(model.config.hidden_size)
    # At load the draft does not hold the target's (vocab-parallel) head yet, so
    # pre-build from the flags; serve time checks the slice itself (_fp8_head).
    fp8 = bool(
        tpu_envs.SGLANG_TPU_DSV41_MARKOV_FP8_HEAD.get()
        and tpu_envs.SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8.get()
    )
    step_major = _step_major()
    _build_op(
        world,
        vocab,
        lm_width,
        int(w1.shape[1]),
        int(model.gamma),
        fewer,
        drop,
        fp8,
        # Only when on: the default key (and op) stay exactly as without the flag.
        *((True,) if step_major else ()),
        **_live_kwargs(),
        **_row_kwargs(fp8),
        **_tail_lean_kwargs(),
        **_replicated_kwargs(),
    )
    logger.info(
        "DSpark Markov shard: rank %d holds vocab rows [%d, %d) of w1/w2",
        rank,
        rows.start,
        rows.stop,
    )
    # Per-rank load-time engagement: the trace-time lines (site=dspark_markov_shard,
    # markov_fp8_head) come only from the rank that traces the draft programs under
    # shared compile, so every rank also states the op it built here.
    logger.info(
        "[dsv41] site=markov_shard_load rank=%d fewer=%s drop_w1_slice=%s fp8_head_prebuilt=%s "
        "step_major=%s live_rows=%s tail_lean=%s replicated_rows=%s",
        rank,
        fewer,
        drop,
        fp8,
        step_major,
        _live_rows(),
        sorted(_tail_lean_kwargs()),
        bool(_replicated_kwargs()),
    )
    return True


def applies(model, bs: int) -> bool:
    """Whether the sharded drafts serve this draft call; logged once per bs."""
    from sglang_tpu.models.deepseek_v41.vocab_parallel_head import VocabParallelLMHead

    sharded = getattr(model.markov_head, _W1, None) is not None
    used = isinstance(model.lm_head, VocabParallelLMHead) and sharded
    if sharded and not used:
        from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled

        if dsv41_tp8_layout_enabled():
            raise RuntimeError(
                "DeepSeek-V4.1 attention TP (the TP8 layout): the sharded DSpark "
                "Markov drafts need "
                f"the vocab-parallel LM head, got {type(model.lm_head).__name__}"
            )
    key = (int(bs), used)
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info("[dsv41] site=dspark_markov_shard rows=%d used=%s", key[0], used)
        if getattr(model.markov_head, _FEWER, False):
            logger.info(
                "[dsv41] site=dspark_markov_fewer_collectives rows=%d used=%s",
                key[0],
                used,
            )
    return used


def sharded_drafts(
    model,
    normed: torch.Tensor,
    prev: torch.Tensor,
    *,
    out_dtype: "torch.dtype | None" = None,
    live: "torch.Tensor | None" = None,
) -> torch.Tensor:
    """[bs, gamma] drafts (out_dtype, default int64) from this rank's normed [bs * gamma, D]
    rows and [bs] int32 anchor ids; call only where ``applies``.

    ``live`` ([bs] bool, the block draft's live rows): under MARKOV_LIVE_ROWS the
    dead rows' anchor ids become -1, which the op reads as dead (their drafts are
    unused). Without it every row counts as live, so the op scores all rows."""
    import torch.distributed as dist

    head = model.markov_head
    lm_head = model.lm_head
    fewer = bool(getattr(head, _FEWER, False))
    drop = fewer and bool(getattr(head, _DROP, False))
    # drop: the fewer op never reads the slice, so it is not even touched here.
    w1 = head.markov_w1.weight if drop else getattr(head, _W1)
    fp8 = _fp8_head(model)
    if not fp8 and getattr(lm_head, "head_op", True) is None:
        raise RuntimeError(
            "The DSpark Markov head needs the BF16 vocab slice, which "
            "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8_DROP_BF16 dropped; keep "
            "SGLANG_TPU_DSV41_MARKOV_FP8_HEAD on with it"
        )
    op = _build_op(
        dist.get_world_size(),
        int(head.vocab_size),
        int(lm_head.weight.shape[1]),
        int(w1.shape[1]),
        int(model.gamma),
        fewer,
        drop,
        fp8,
        *((True,) if _step_major() else ()),
        **_live_kwargs(),
        **_row_kwargs(fp8),
        **_tail_lean_kwargs(),
        **_replicated_kwargs(int(prev.shape[0])),
    )
    x, prev, rank = (
        normed.to(torch.bfloat16),
        prev.to(torch.int32),
        getattr(head, _RANK),
    )
    if _live_rows():
        rows = int(prev.shape[0])
        cap = dist.get_world_size() * rows // 2 if rows >= _LIVE_ROWS_MIN_BS else 0
        _log_once(
            ("live_rows_site", rows, live is not None),
            "[dsv41] site=markov_live_rows rows=%d cap=%d live_mask=%s used=%s",
            rows,
            cap,
            live is not None,
            bool(cap and live is not None),
        )
        # Mask only where the op compacts: smaller buckets keep the plain ids.
        if cap and live is not None:
            prev = torch.where(live, prev, torch.full_like(prev, -1))
    # MARKOV_FP8_HEAD: the target's FP8 slice and its per-row scales replace the
    # BF16 slice (one extra operand after it).
    heads = (lm_head.weight_fp8, lm_head.weight_fp8_scale) if fp8 else (lm_head.weight,)
    # The full w1 is the live table itself: weight updates in place reach it.
    if drop:
        out = op(x, prev, rank, *heads, getattr(head, _W2), w1)
    elif fewer:
        out = op(x, prev, rank, *heads, w1, getattr(head, _W2), head.markov_w1.weight)
    else:
        out = op(x, prev, rank, *heads, w1, getattr(head, _W2))
    return out.to(torch.int64 if out_dtype is None else out_dtype)


def refresh_markov_shard(head) -> None:
    """Copy this rank's rows of the live w1/w2 into the existing slice buffers in
    place, so compiled programs that captured the buffers see the new values."""
    w1 = getattr(head, _W1)
    shard = int(w1.shape[0])
    start = int(getattr(head, _RANK).cpu()[0]) * shard
    w1.copy_(head.markov_w1.weight.data[start : start + shard])
    if getattr(head, _FEWER, False) and not bool(
        torch.isfinite(head.markov_w1.weight.data).all()
    ):
        logger.error(
            "DSpark Markov fewer collectives: the updated w1 has non-finite entries;"
            " drafts may differ from the psum path until restart"
        )
    getattr(head, _W2).copy_(head.markov_w2.weight.data[start : start + shard])


def tpu_dsv41_dspark_refresh_markov_after_direct_update(result, model, named_tensors):
    """AFTER _model_load_weights_direct: the raw update API bypasses
    post_load_weights, so refresh the slices of any Markov table it wrote."""
    heads = {}
    for name, _ in named_tensors:
        module_path, _, param = name.rpartition(".")
        head_path, _, table = module_path.rpartition(".")
        if param != "weight" or table not in ("markov_w1", "markov_w2"):
            continue
        head = model.get_submodule(head_path) if head_path else model
        if getattr(head, _W1, None) is not None:
            heads[id(head)] = head
    for head in heads.values():
        refresh_markov_shard(head)
    return result


def tpu_dsv41_dspark_prepare_markov_after_load(result, model, *args, **kwargs):
    """AFTER DeepseekV4ForCausalLMDSpark.post_load_weights."""
    from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled
    from sglang_tpu.models.deepseek_v41.vocab_parallel_head import VocabParallelLMHead

    ready = prepare_markov_shard(model)
    # The draft's head is attached after its own load (lm_head None here); then
    # applies() checks it at the first draft call.
    if (
        ready
        and model.lm_head is not None
        and dsv41_tp8_layout_enabled()
        and not isinstance(model.lm_head, VocabParallelLMHead)
    ):
        # Under attention TP (the TP8 layout) the sharded Markov op scores
        # against the head's global-rank vocab slice; a head that was not split
        # has none.
        raise RuntimeError(
            "DeepSeek-V4.1 attention TP (the TP8 layout): the sharded DSpark "
            "Markov drafts need "
            f"the vocab-parallel LM head, got {type(model.lm_head).__name__}"
        )
    return result
