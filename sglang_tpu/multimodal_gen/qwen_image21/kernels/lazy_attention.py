# SPDX-License-Identifier: Apache-2.0
"""Qwen-Image 2.1's target attention as two Pallas kernel steps with a lazily
moved softmax offset (off: ``SGLANG_TPU_OPT_QWEN_IMAGE21_LAZY_SOFTMAX=0``).

Target queries attend [prefix keys | target keys]: a prefix step, then a target
step resumed from its carry. Same math as two ``tpu_ring_attention_step`` calls
of tpu_splash_attn.py, whose kernel keeps a running max of the scores; here an
offset moves by whole powers of two, so a whole KV block needs no max pass. The
probabilities round differently, so outputs are not bit-identical to it.

``live_kernel`` of tpu_splash_attn.py (MiniMax-H3) takes its offset from the
same idea but cannot run these steps: it has no carry in or out, and gives
every region (whole, ragged, edge) its own full-size fast, exact and redo copy,
which Mosaic unrolls. Resuming it from a carry compiled to 8.6 MiB of code
against the running-max pair's 3.8 and ran 9x slower than that pair (2048x2048,
one tpu7x core). These kernels keep one full-size tile and roll the rest.

Block sizes are tuned for the model's 2K sizes on tpu7x (16384 to 16800 target
rows, 4 heads a core).
"""

# NOTE: no `from __future__ import annotations` here: torch_tpu identifies a
# registered function's tensor arguments by their evaluated `jax.Array`
# annotations.

import math

import torch

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang_tpu.multimodal_gen.tpu_splash_attn import (
    _MASK_VALUE,
    LOG2_E,
    NT_DIM_NUMBERS,
    NUM_SUBLANES,
    _round_up,
)

logger = init_logger(__name__)

_PREFIX_OP = None
_STEP_OP = None

# Query blocks of at most this many rows, split evenly (16384 rows: 4 x 4096;
# 16752 / 16800 / 16512: 4 x 4224). Measured on tpu7x: 5 smaller blocks were
# 4-6% slower, 3 x 5632 10%.
MAX_BLOCK_Q = 4352
# KV blocks of at most this many keys; a whole block runs as one fast tile.
BLOCK_KV = 2048
# Keys per sub-chunk of the rolled loops that run everything else (exact steps,
# the partly real edge block, redos); a step over a single KV block uses the
# short values.
SUB_CHUNK = 512
SHORT_BLOCK_Q = 4096
SHORT_SUB_CHUNK = 256
# A ragged last KV block of at most this many keys (rounded up to 128) runs as
# its own small static fast tile instead of the rolled sub-chunk loop.
EDGE_MAX_KEYS = 512
# The offset sits this far (log2 units) above the state's log2-sum-exp, so the
# state is ~2^-20 and probabilities down to 2^-126 stay normal floats.
HEADROOM = 20.0
# A column whose probability sum over one block or sub-chunk passes this (or is
# inf) is redone exactly.
SUM_LIMIT = 2.0**80
# A carry-less step over at most this many keys (the prompt prefix) runs one
# pass per query block (_prefix_call), in query blocks of about
# PREFIX_SCORES / keys rows.
PREFIX_MAX_KEYS = 1024
PREFIX_SCORES = 4 * 2**20
# The prefix step's offset: its first 128 keys' max plus this (log2 units).
PREFIX_HEADROOM = 64.0
# A prefix column whose probability sum passes this is redone exactly.
PREFIX_SUM_LIMIT = 2.0**100


def _blocks(q_seq: int, kv_seq: int) -> tuple[int, int, int]:
    """``(block_q, block_kv, sub)`` of a lazy ring step."""
    block_kv = min(BLOCK_KV, _round_up(kv_seq, 128))
    sub = math.gcd(block_kv, SUB_CHUNK)
    max_block_q = MAX_BLOCK_Q
    if kv_seq <= block_kv:
        max_block_q = SHORT_BLOCK_Q
        sub = math.gcd(block_kv, SHORT_SUB_CHUNK)
    num_q_blocks = -(-q_seq // max_block_q)
    block_q = _round_up(-(-q_seq // num_q_blocks), 128)
    return block_q, block_kv, sub


def _step_call(
    q_seq: int,
    kv_seq: int,
    head_dim: int,
    scale: float,
    *,
    num_rows: int,
    heads: int,
    kv_heads: int,
    resume: bool,
    qs_in: bool = False,
):
    """``pallas_call`` of one step over ``[rows, S, D]`` arrays.

    Inputs: int32 ``[row offset, real keys]`` (scalar prefetch), q
    ``[rows, S, D]`` (``qs_in``: q * scale * log2(e) as bf16 hi | lo
    ``[rows, S, 2D]``), k/v ``[kv rows, S_kv, D]`` and, resuming, the carry:
    the previous output unnormalized and transposed ``[rows, D, S]`` float32
    and ``[rows, 8, S]`` with rows 0 / 1 the base-2 log-sum-exp and the offset
    the output is relative to (output = o * 2^(offset - lse)). A resumed step
    returns the float32 output ``[rows, S, D]`` and its log-sum-exp
    ``[rows, 8, S]``; a carry-less step returns its carry (same layouts as
    above).

    m holds an offset, not the running max. At the start of each KV block the
    offset moves by a whole number to the state's log2-sum-exp plus HEADROOM
    (an exact per-column rescale; the accumulator takes it inside the block's
    accumulate pass), then a fast block adds exp2(scores - offset) straight
    from the QK result. The carry enters as one pseudo-key (score lse_prev,
    value out_prev) at offset lse_prev + HEADROOM, so a resumed step runs fast
    from its first key; a step without carry starts with one exact sub-chunk
    (offset = its max + HEADROOM). A fast block or sub-chunk whose per-column
    sum exceeds SUM_LIMIT adds nothing to that column and is redone exactly
    for the flagged columns; the query block then stays exact.

    tpu7x notes (one TensorCore, measured): a whole KV block is one static
    [block_kv, block_q] tile, the only full-size code in the kernel; a ragged
    last block of at most EDGE_MAX_KEYS keys gets a second, small static tile
    (its dead keys zeroed by the P truncation mask); everything else is a
    rolled loop of sub-chunks, with one copy of the exact step in a resumed
    kernel (each copy adds 1.5-2 s to the first request's compile). Resumed
    steps feed q * scale to the MXU as bf16 hi + lo halves against [k, k]:
    K = 256 fills the MXU depth a 128-deep contraction leaves idle (QK alone
    935 -> 969 us), so scores come out scaled. P is truncated to bf16 by bit
    mask and its sum taken over exactly that P: a dominant key's rounding then
    cancels between numerator and denominator (an f32 sum of the unrounded P
    had 1.2-1.6x the running-max kernel's error; the running max makes its
    largest P exactly 1). A pl.when on a vector reduction waits for the vector
    pipeline (~0.16 us), so a whole block checks its redo flags once.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    block_q, block_kv, sub = _blocks(q_seq, kv_seq)
    grid_width = pl.cdiv(kv_seq, block_kv)
    subs_per_block = block_kv // sub
    # Rows of the array in the last KV block; a short ragged block runs as
    # its own static tile (a second full-size copy would cost code size).
    edge_keys = kv_seq - (grid_width - 1) * block_kv
    edge_tile = 0
    if (
        grid_width > 1
        and edge_keys < block_kv
        and _round_up(edge_keys, 128) <= EDGE_MAX_KEYS
    ):
        edge_tile = _round_up(edge_keys, 128)
    q_heads_per_kv_head = heads // kv_heads
    qk_scale = scale * LOG2_E
    headroom = HEADROOM
    # Scores scaled on the MXU (q * scale as bf16 hi + lo against [k, k]) in
    # the resumed step; a carry-less step is mostly exact steps, where the
    # split did not pay.
    qsplit = resume
    float32 = jnp.float32
    sv_dims = (((0,), (0,)), ((), ()))
    vmem_capacity_bytes = pltpu.get_tpu_info().vmem_capacity_bytes
    logger.info(
        "Qwen-Image 2.1 lazy step: q_seq=%d kv_seq=%d blocks=%s%s",
        q_seq,
        kv_seq,
        (block_q, block_kv, sub),
        " (resume)" if resume else "",
    )

    def kernel(kv_info_ref, q_ref, k_ref, v_ref, *refs):
        if resume:
            o_prev_ref, lse_prev_ref, *refs = refs
        o_ref, lse_ref, m_ref, l_ref, acc_ref, redo_ref, mode_ref, *refs = refs
        if qsplit and not qs_in:
            (qs_ref,) = refs
        # Read the grid indices here, not inside a pl.when region (Pallas's
        # CPU interpret mode cannot lower program_id there).
        i, j = pl.program_id(1), pl.program_id(2)

        @pl.when(j == 0)
        def init():
            mode_ref[0] = 0
            if qsplit and not qs_in:
                qc = q_ref[...].astype(float32) * qk_scale
                q_hi = qc.astype(jnp.bfloat16)
                q_lo = (qc - q_hi.astype(float32)).astype(jnp.bfloat16)
                qs_ref[...] = jnp.concatenate([q_hi, q_lo], axis=1)
            if resume:
                # The earlier keys as one pseudo-key with score lse_prev and
                # value o_prev, held at 2^-headroom of the offset. The carry
                # holds o_prev unnormalized relative to an offset m_prev, rows
                # [lse_prev, m_prev]: the normalized output is
                # o_prev * 2^(m_prev - lse_prev) (0 where lse_prev is masked).
                lse = lse_prev_ref[0:1, :]
                has = lse > 0.5 * _MASK_VALUE
                scale_prev = jnp.exp2(
                    jnp.where(has, lse_prev_ref[1:2, :] - lse - headroom, 0.0)
                )
                acc_ref[...] = o_prev_ref[...] * jnp.where(has, scale_prev, 0.0)
                shape = (NUM_SUBLANES, block_q)
                l_ref[...] = jnp.broadcast_to(
                    jnp.where(has, 2.0**-headroom, 0.0), shape
                )
                m_ref[...] = jnp.broadcast_to(
                    jnp.where(has, lse + headroom, _MASK_VALUE), shape
                )
            else:
                acc_ref[...] = jnp.zeros_like(acc_ref)
                l_ref[...] = jnp.zeros_like(l_ref)
                m_ref[...] = jnp.full_like(m_ref, _MASK_VALUE)

        def chunk_inputs(c, real, size=sub, mask_scores=True):
            # Chunk c of `size` keys of the block (c traced, or a static int);
            # `real` counts its live keys (traced) or is None when all are
            # live. Returns scaled scores [size, block_q], the values and the
            # per-key mask that truncates P to bf16 (zero for dead keys).
            lo = c * size if isinstance(c, int) else pl.multiple_of(c * size, size)
            k_chunk = k_ref[pl.ds(lo, size), :]
            v_chunk = v_ref[pl.ds(lo, size), :]
            if qsplit:
                qk = lax.dot_general(
                    jnp.concatenate([k_chunk, k_chunk], axis=1),
                    (q_ref if qs_in else qs_ref)[...],
                    NT_DIM_NUMBERS,
                    preferred_element_type=float32,
                )
            else:
                qk = (
                    lax.dot_general(
                        k_chunk,
                        q_ref[...],
                        NT_DIM_NUMBERS,
                        preferred_element_type=float32,
                    )
                    * qk_scale
                )
            keep = jnp.uint32(0xFFFF0000)
            if real is not None:
                # Keys from `real` on are padding or past the array: drop their
                # scores (or P, by the mask) and zero their values (they may
                # hold NaN).
                rows = lax.broadcasted_iota(jnp.int32, (size, 1), 0)
                if mask_scores:
                    qk = jnp.where(rows < real, qk, _MASK_VALUE)
                else:
                    keep = jnp.where(rows < real, keep, jnp.uint32(0))
                v_chunk = jnp.where(rows < real, v_chunk, jnp.zeros_like(v_chunk))
            return qk, v_chunk, keep

        def pv(s_curr, v_chunk, keep=jnp.uint32(0xFFFF0000)):
            # (probability sum [1, block_q], P^T V [D, block_q]) of P truncated
            # to bf16 (bit mask); the sum is over exactly that P.
            bits = lax.bitcast_convert_type(s_curr, jnp.uint32)
            s_curr = lax.bitcast_convert_type(bits & keep, float32)
            o_curr = lax.dot_general(
                v_chunk,
                s_curr.astype(jnp.bfloat16),
                sv_dims,
                preferred_element_type=float32,
            )
            return s_curr.sum(axis=0, keepdims=True), o_curr

        def exact_step(c, real, redo=None):
            # The reference step with offset max(state log2-sum-exp, chunk
            # max) + headroom; with `redo` ([1, block_q] bool) only those
            # columns change.
            qk, v_chunk, _ = chunk_inputs(c, real)
            m_prev, l_prev = m_ref[...], l_ref[...]
            pos = l_prev > 0
            log_l = jnp.log2(jnp.where(pos, l_prev, 1.0))
            m_curr = qk.max(axis=0)[None, :]
            new_max = jnp.logical_not(pos) | (m_curr >= m_prev + log_l)
            m_next = jnp.where(
                new_max,
                m_curr + headroom,
                m_prev + jnp.round(log_l) + headroom,
            )
            if redo is not None:
                m_next = jnp.where(redo, m_next, m_prev)
            s_curr = jnp.exp2(qk - m_next[0:1])
            if redo is not None:
                s_curr = jnp.where(redo, s_curr, 0.0)
            l_curr, o_curr = pv(s_curr, v_chunk)
            alpha = jnp.exp2(m_prev - m_next)
            acc_ref[...] = alpha[0:1, ...] * acc_ref[...] + o_curr
            m_ref[...], l_ref[...] = m_next, l_curr + alpha * l_prev

        def fast_step(c, real, size=sub, alpha=None):
            # exp2(scores - offset) with no max pass. `alpha`: the block's
            # rebase factor, applied in this accumulate pass.
            qk, v_chunk, keep = chunk_inputs(c, real, size, mask_scores=False)
            l_curr, o_curr = pv(jnp.exp2(qk - m_ref[0:1, :]), v_chunk, keep)
            # NaN compares false: a NaN column is never redone.
            over = l_curr > SUM_LIMIT
            if q_seq % block_q:
                # Stale VMEM columns past q_seq never switch the block to exact.
                cols = i * block_q + lax.broadcasted_iota(jnp.int32, over.shape, 1)
                over = over & (cols < q_seq)
            acc_prev = acc_ref[...]
            if alpha is not None:
                acc_prev = alpha * acc_prev
            l_ref[...] = l_ref[...] + jnp.where(over, 0.0, l_curr)
            acc_ref[...] = acc_prev + jnp.where(over, 0.0, o_curr)
            # One flag row per call: a static tile's sub-chunks share it.
            redo_ref[c] = jnp.broadcast_to(
                jnp.where(over, 1.0, 0.0), (NUM_SUBLANES, block_q)
            )

        def step(c, real):
            exact = mode_ref[0] > 0
            if not resume:
                # Without a carry the query block's first sub-chunk sets the
                # offset.
                exact = exact | ((j == 0) & (c == 0))

            @pl.when(exact)
            def _():
                # A resumed block that stays exact flags every column and
                # leaves the sub-chunk to redo(), which keeps one exact copy.
                if not resume:
                    exact_step(c, real)
                redo_ref[c] = jnp.full(
                    (NUM_SUBLANES, block_q), 1.0 if resume else 0.0, float32
                )

            pl.when(jnp.logical_not(exact))(lambda: fast_step(c, real))

        def rebase(apply_acc):
            # Offset to the state's log2-sum-exp plus the headroom, by a whole
            # number (an exact rescale), before a block's keys: the block may
            # then grow each column by ~limit + headroom. Returns the factor;
            # the accumulator takes it here or in its next accumulate pass.
            l_now = l_ref[0:1, :]
            pos = l_now > 0
            shift = jnp.where(
                pos, jnp.round(jnp.log2(jnp.where(pos, l_now, 1.0))) + headroom, 0.0
            )
            alpha = jnp.exp2(-shift)
            m_ref[...] = m_ref[...] + shift
            l_ref[...] = alpha * l_ref[...]
            if apply_acc:
                acc_ref[...] = alpha * acc_ref[...]
            return alpha

        # A count past the array would read stale VMEM rows unmasked.
        real_keys = jnp.minimum(kv_info_ref[1], kv_seq)
        # Real keys of this block (0 for blocks past the last one).
        n = jnp.clip(real_keys - j * block_kv, 0, block_kv)
        num_subs = (n + sub - 1) // sub
        whole_fast = (n == block_kv) & (mode_ref[0] == 0)
        if not resume:
            whole_fast = whole_fast & (j > 0)
        fast = whole_fast
        if edge_tile:
            # The ragged last block (the array's last edge_keys rows, any of
            # them live): one static fast tile of edge_tile keys.
            edge_fast = (j == grid_width - 1) & (n > 0) & (mode_ref[0] == 0)
            if not resume:
                edge_fast = edge_fast & (j > 0)
            fast = whole_fast | edge_fast

            @pl.when(edge_fast)
            def edge_block():
                fast_step(0, n, edge_tile, alpha=rebase(apply_acc=False))

        @pl.when(whole_fast)
        def whole_block():
            fast_step(0, None, block_kv, alpha=rebase(apply_acc=False))

        @pl.when(jnp.logical_not(fast))
        def sub_chunks():
            @pl.when(n > 0)
            def _():
                rebase(apply_acc=True)

            def body(c, carry):
                step(c, jnp.minimum(n - c * sub, sub))
                return carry

            lax.fori_loop(0, num_subs, body, 0)

        # A fast tile flags all its sub-chunks alike in row 0: one check (a
        # pl.when on a vector reduction waits for the vector pipeline).
        @pl.when(jnp.logical_not(fast) | (jnp.max(redo_ref[0]) > 0.0))
        def redo():
            def body(c, carry):
                flags = redo_ref[jnp.where(fast, 0, c)]

                @pl.when(jnp.max(flags) > 0.0)
                def _():
                    exact_step(c, jnp.minimum(n - c * sub, sub), redo=flags[0:1] > 0.0)
                    mode_ref[0] = 1

                return carry

            lax.fori_loop(0, num_subs, body, 0)

        @pl.when(j == grid_width - 1)
        def end():
            l = l_ref[...]
            l_safe = jnp.where(l > 0, l, 1.0)
            lse = jnp.where(l > 0, m_ref[...] + jnp.log2(l_safe), _MASK_VALUE)
            if resume:
                l_inv = jnp.tile(1.0 / l_safe, (head_dim // NUM_SUBLANES, 1))
                o_ref[...] = (acc_ref[...] * l_inv).T.astype(o_ref.dtype)
                lse_ref[...] = lse
            else:
                # The carry: the accumulator unnormalized and rows [lse, m].
                o_ref[...] = acc_ref[...]
                row = lax.broadcasted_iota(jnp.int32, lse.shape, 0)
                lse_ref[...] = jnp.where(row == 1, m_ref[...], lse)

    def q_index(h, i, j, *_):
        return (h, i, 0)

    def kv_index(h, i, j, kv_info):
        row = (h // heads) * kv_heads + (h % heads) // q_heads_per_kv_head
        # Blocks past the last real key skip compute; repeating the last real
        # block's index there lets the pipeline skip their K/V copies.
        real = jnp.minimum(kv_info[1], kv_seq)
        last = jnp.maximum((real + block_kv - 1) // block_kv - 1, 0)
        return (row + kv_info[0], jnp.minimum(j, last), 0)

    def lse_index(h, i, j, *_):
        return (h, 0, i)

    in_specs = [
        pl.BlockSpec((None, block_q, 2 * head_dim if qs_in else head_dim), q_index),
        pl.BlockSpec((None, block_kv, head_dim), kv_index),
        pl.BlockSpec((None, block_kv, head_dim), kv_index),
    ]
    # The carry between the steps holds the output transposed ([rows, D, S]):
    # the accumulator's own layout, so neither step transposes it.
    carry_spec = pl.BlockSpec((None, head_dim, block_q), lse_index)
    if resume:
        in_specs += [carry_spec, pl.BlockSpec((None, NUM_SUBLANES, block_q), lse_index)]
        out_specs = [pl.BlockSpec((None, block_q, head_dim), q_index)]
        out_shape = [jax.ShapeDtypeStruct((num_rows, q_seq, head_dim), jnp.float32)]
    else:
        out_specs = [carry_spec]
        out_shape = [jax.ShapeDtypeStruct((num_rows, head_dim, q_seq), jnp.float32)]
    out_specs.append(pl.BlockSpec((None, NUM_SUBLANES, block_q), lse_index))
    out_shape.append(jax.ShapeDtypeStruct((num_rows, NUM_SUBLANES, q_seq), jnp.float32))
    scratch_shapes = [
        pltpu.VMEM((NUM_SUBLANES, block_q), jnp.float32),  # offset m
        pltpu.VMEM((NUM_SUBLANES, block_q), jnp.float32),  # sum l
        pltpu.VMEM((head_dim, block_q), jnp.float32),  # accumulator (transposed)
        # Redo flags of the grid step's sub-chunks.
        pltpu.VMEM((subs_per_block, NUM_SUBLANES, block_q), jnp.float32),
        # 1 once a sub-chunk of the query block was redone: exact from then on.
        pltpu.SMEM((1,), jnp.int32),
    ]
    if qsplit and not qs_in:
        scratch_shapes.append(pltpu.VMEM((block_q, 2 * head_dim), jnp.bfloat16))
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_rows, pl.cdiv(q_seq, block_q), grid_width),
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            flags={"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True},
            vmem_limit_bytes=vmem_capacity_bytes,
        ),
        out_shape=out_shape,
        name="qwen_image21_lazy_step",
    )


def _prefix_call(
    q_seq: int,
    kv_seq: int,
    head_dim: int,
    scale: float,
    *,
    num_rows: int,
    heads: int,
    kv_heads: int,
):
    """``pallas_call`` of a carry-less ring step whose keys fit one block (the
    prompt prefix). Same inputs as :func:`_step_call` without the carry;
    returns the carry of :func:`_step_call` (output unnormalized and
    transposed, rows [lse, offset]) plus q * scale * log2(e) as bf16 hi | lo
    ``[rows, S, 2D]``, the resume step's query operand.

    One pass over the block with a fixed offset per query: the max of its
    first 128 keys plus PREFIX_HEADROOM (64; keys up to ~190 above
    it stay finite in float32, keys 60 below the true max still count fully).
    P is truncated to bf16 and masked to the live keys by one AND. A column
    whose sum passes 2^100 (or is NaN) sends the query block to an exact
    rolled running-max loop over 128-key chunks. tpu7x (static schedule,
    8192 x 512 step): one pass 9.8k bundles vs the running-max kernel's
    10k + 1.9k transposes; a separate first-chunk product for the offset or
    chunks skipped when dead (pl.when regions) were slower."""
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    block_kv = _round_up(kv_seq, 128)
    max_block_q = min(max(PREFIX_SCORES // block_kv, 1024), 8192)
    num_q_blocks = -(-q_seq // max_block_q)
    block_q = _round_up(-(-q_seq // num_q_blocks), 128)
    q_heads_per_kv_head = heads // kv_heads
    qk_scale = scale * LOG2_E
    float32 = jnp.float32
    sv_dims = (((0,), (0,)), ((), ()))
    first = min(block_kv, 128)
    headroom = PREFIX_HEADROOM
    limit = PREFIX_SUM_LIMIT
    redo_sub = min(block_kv, 128)
    vmem_capacity_bytes = pltpu.get_tpu_info().vmem_capacity_bytes
    logger.info(
        "Qwen-Image 2.1 lazy prefix step: q_seq=%d kv_seq=%d blocks=%s",
        q_seq,
        kv_seq,
        (block_q, block_kv),
    )

    def kernel(
        kv_info_ref, q_ref, k_ref, v_ref, o_ref, lse_ref, qs_ref, m_ref, l_ref, acc_ref
    ):
        real = jnp.minimum(kv_info_ref[1], kv_seq)
        # Read here, not in a pl.when region (see _step_call).
        i = pl.program_id(1)
        # q * scale as bf16 hi + lo against [k, k] (K = 256, scaled scores),
        # written to the carry: the resume step multiplies with it too.
        qc = q_ref[...].astype(float32) * qk_scale
        q_hi = qc.astype(jnp.bfloat16)
        q_lo = (qc - q_hi.astype(float32)).astype(jnp.bfloat16)
        qs_ref[...] = jnp.concatenate([q_hi, q_lo], axis=1)

        def scores(lo, size):
            # Raw scaled scores [size, block_q] (padding keys unmasked), the
            # values with padding rows zeroed, and the per-key bit mask that
            # truncates P to bf16 and zeroes padding keys in one AND.
            k = k_ref[pl.ds(lo, size), :]
            qk = lax.dot_general(
                jnp.concatenate([k, k], axis=1),
                qs_ref[...],
                NT_DIM_NUMBERS,
                preferred_element_type=float32,
            )
            rows = lo + lax.broadcasted_iota(jnp.int32, (size, 1), 0)
            live = rows < real
            v = jnp.where(live, v_ref[pl.ds(lo, size), :], jnp.zeros((), v_ref.dtype))
            keep = jnp.where(live, jnp.uint32(0xFFFF0000), jnp.uint32(0))
            return qk, v, live, keep

        def pv(s_curr, v, keep):
            # P truncated to bf16 (bit mask, padding keys -> 0); the sum is
            # over exactly that P.
            bits = lax.bitcast_convert_type(s_curr, jnp.uint32)
            p = lax.bitcast_convert_type(bits & keep, float32)
            o = lax.dot_general(
                v, p.astype(jnp.bfloat16), sv_dims, preferred_element_type=float32
            )
            return p.sum(axis=0, keepdims=True), o

        def finish(m, l, o):
            # The carry: o unnormalized (relative to offset m), then rows
            # [lse, m] (see _step_call's init).
            has = l > 0
            o_ref[...] = o
            lse = jnp.where(has, m + jnp.log2(jnp.where(has, l, 1.0)), _MASK_VALUE)
            row = lax.broadcasted_iota(jnp.int32, (NUM_SUBLANES, block_q), 0)
            lse_ref[...] = jnp.where(row == 1, m, lse)

        # One pass with a fixed offset: the first chunk's max plus a headroom
        # that keeps every key up to ~headroom + 2^7 above it finite.
        qk, v, live, keep = scores(0, block_kv)
        m = (
            jnp.where(live[:first], qk[:first], _MASK_VALUE).max(axis=0, keepdims=True)
            + headroom
        )
        l, o = pv(jnp.exp2(qk - m), v, keep)
        ok = l < limit
        if q_seq % block_q:
            # Stale VMEM columns past q_seq never send the block to the redo.
            cols = i * block_q + lax.broadcasted_iota(jnp.int32, ok.shape, 1)
            ok = ok | (cols >= q_seq)
        finish(m, l, o)

        # A column past the limit (or NaN): redo the block exactly, a rolled
        # running-max loop over chunks of keys.
        @pl.when(jnp.min(jnp.where(ok, 1.0, 0.0)) < 1.0)
        def _():
            m_ref[...] = jnp.full_like(m_ref, _MASK_VALUE)
            l_ref[...] = jnp.zeros_like(l_ref)
            acc_ref[...] = jnp.zeros_like(acc_ref)

            def body(c, carry):
                lo = pl.multiple_of(c * redo_sub, redo_sub)
                qk, v, live, keep = scores(lo, redo_sub)
                qk = jnp.where(live, qk, _MASK_VALUE)
                m_prev = m_ref[...]
                m_next = jnp.maximum(m_prev, qk.max(axis=0, keepdims=True))
                l_c, o_c = pv(jnp.exp2(qk - m_next), v, keep)
                alpha = jnp.exp2(m_prev - m_next)
                m_ref[...] = m_next
                l_ref[...] = alpha * l_ref[...] + l_c
                acc_ref[...] = alpha * acc_ref[...] + o_c
                return carry

            lax.fori_loop(0, pl.cdiv(real, redo_sub), body, 0)
            finish(m_ref[...], l_ref[...], acc_ref[...])

    def q_index(h, i, *_):
        return (h, i, 0)

    def kv_index(h, i, kv_info):
        row = (h // heads) * kv_heads + (h % heads) // q_heads_per_kv_head
        return (row + kv_info[0], 0, 0)

    def t_index(h, i, *_):
        return (h, 0, i)

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_rows, pl.cdiv(q_seq, block_q)),
            in_specs=[
                pl.BlockSpec((None, block_q, head_dim), q_index),
                pl.BlockSpec((None, block_kv, head_dim), kv_index),
                pl.BlockSpec((None, block_kv, head_dim), kv_index),
            ],
            out_specs=[
                pl.BlockSpec((None, head_dim, block_q), t_index),
                pl.BlockSpec((None, NUM_SUBLANES, block_q), t_index),
                pl.BlockSpec((None, block_q, 2 * head_dim), q_index),
            ],
            scratch_shapes=[
                pltpu.VMEM((1, block_q), jnp.float32),
                pltpu.VMEM((1, block_q), jnp.float32),
                pltpu.VMEM((head_dim, block_q), jnp.float32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            flags={"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True},
            vmem_limit_bytes=vmem_capacity_bytes,
        ),
        out_shape=[
            jax.ShapeDtypeStruct((num_rows, head_dim, q_seq), jnp.float32),
            jax.ShapeDtypeStruct((num_rows, NUM_SUBLANES, q_seq), jnp.float32),
            jax.ShapeDtypeStruct((num_rows, q_seq, 2 * head_dim), jnp.bfloat16),
        ],
        name="qwen_image21_lazy_prefix_step",
    )


def ring_step(q, k, v, kv_info, out_prev, lse_prev, scale):
    """One step, in JAX: q ``[B, H, S, D]``, k/v ``[N, H_kv, S_kv, D]``, kv_info
    int32 ``[row offset, real keys]`` into the ``N * H_kv`` KV rows.

    A carry-less step returns ``(out, carry)``: ``out`` float32 ``[B, H, D, S]``
    (unnormalized, transposed), ``carry`` a tuple of ``[B, H, NUM_SUBLANES, S]``
    (rows [lse, offset]) and, from the prefix kernel, q * scale * log2(e) as
    bf16 hi | lo ``[B, H, S, 2D]``. The resumed step takes them as ``(out_prev,
    lse_prev)`` and returns the float32 output ``[B, H, S, D]`` and its base-2
    log-sum-exp. Every lse sums the bf16-truncated probabilities, so it is up to
    0.011 low: exact within a pair, not for merging with another kernel's step.
    """
    batch, heads, q_seq, head_dim = q.shape
    dims = dict(num_rows=batch * heads, heads=heads, kv_heads=k.shape[1])

    def flat(t):
        return t.reshape(-1, *t.shape[2:])

    if out_prev is not None:
        lse_prev, *qs = lse_prev
        call = _step_call(
            q_seq, k.shape[2], head_dim, scale, resume=True, qs_in=bool(qs), **dims
        )
        q_in = flat(qs[0]) if qs else flat(q)
        out, lse = call(kv_info, q_in, flat(k), flat(v), flat(out_prev), flat(lse_prev))
        return out.reshape(q.shape), lse.reshape(batch, heads, NUM_SUBLANES, q_seq)
    if k.shape[2] <= PREFIX_MAX_KEYS:
        call = _prefix_call(q_seq, k.shape[2], head_dim, scale, **dims)
    else:
        call = _step_call(q_seq, k.shape[2], head_dim, scale, resume=False, **dims)
    out, lse, *qs = call(kv_info, flat(q), flat(k), flat(v))
    carry = (lse.reshape(batch, heads, NUM_SUBLANES, q_seq),)
    if qs:
        carry += (qs[0].reshape(batch, heads, q_seq, 2 * head_dim),)
    return out.reshape(batch, heads, head_dim, q_seq), carry


def register_ops() -> None:
    """Create the torch ops of the two steps; must run before torch.compile
    traces a block that calls :func:`target_attention`."""
    global _PREFIX_OP, _STEP_OP
    if _STEP_OP is not None:
        return
    import jax

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    def prefix_step(
        q: jax.Array, k: jax.Array, v: jax.Array, kv_info: jax.Array, scale: float
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        out, (lse, qs) = ring_step(q, k, v, kv_info, None, None, scale)
        return out, lse, qs

    def step(
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        kv_info: jax.Array,
        out_prev: jax.Array | None,
        lse_prev: jax.Array | None,
        qs_prev: jax.Array | None,
        scale: float,
    ) -> tuple[jax.Array, jax.Array]:
        if out_prev is None:
            out, (lse,) = ring_step(q, k, v, kv_info, None, None, scale)
            return out, lse
        carry = (lse_prev,) if qs_prev is None else (lse_prev, qs_prev)
        return ring_step(q, k, v, kv_info, out_prev, carry, scale)

    def carry_fake(q):
        batch, heads, q_seq, head_dim = q.shape
        return (
            q.new_empty((batch, heads, head_dim, q_seq), dtype=torch.float32),
            q.new_empty((batch, heads, NUM_SUBLANES, q_seq), dtype=torch.float32),
        )

    def prefix_step_fake(q, k, v, kv_info, scale):
        qs_shape = (*q.shape[:3], 2 * q.shape[3])
        return (*carry_fake(q), q.new_empty(qs_shape, dtype=torch.bfloat16))

    def step_fake(q, k, v, kv_info, out_prev, lse_prev, qs_prev, scale):
        out, lse = carry_fake(q)
        if out_prev is not None:
            out = q.new_empty(q.shape, dtype=torch.float32)
        return out, lse

    prefix_op = cpu_export_jax_op(
        "sglang_tpu_pallas::qwen_image21_lazy_prefix_step", prefix_step
    )
    prefix_op.register_fake(prefix_step_fake)
    step_op = cpu_export_jax_op("sglang_tpu_pallas::qwen_image21_lazy_step", step)
    step_op.register_fake(step_fake)
    _PREFIX_OP, _STEP_OP = prefix_op, step_op


def target_attention(
    query: torch.Tensor,
    prefix_key: torch.Tensor,
    prefix_value: torch.Tensor,
    prefix_keys: torch.Tensor,
    target_key: torch.Tensor,
    target_value: torch.Tensor,
    target_keys: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """``query`` ``[B, H, S, D]`` over [real prefix keys | real target keys].

    The K/V are ``[N, H, S_kv, D]``; ``prefix_keys`` and ``target_keys`` are int32
    ``[row offset, real keys]`` device tensors into their ``N * H`` rows. Takes the
    inputs ``tpu_ring_attention_step`` runs on its kernel.
    """
    register_ops()
    query = query.contiguous()
    prefix = (prefix_key.contiguous(), prefix_value.contiguous(), prefix_keys)
    if prefix_key.shape[2] <= PREFIX_MAX_KEYS:
        carry = _PREFIX_OP(query, *prefix, scale)
    else:
        # An edit's condition-image prefix.
        carry = (*_STEP_OP(query, *prefix, None, None, None, scale), None)
    target = (target_key.contiguous(), target_value.contiguous(), target_keys)
    out, _ = _STEP_OP(query, *target, *carry, scale)
    return out.to(query.dtype)
