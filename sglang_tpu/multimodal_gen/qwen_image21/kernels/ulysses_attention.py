# SPDX-License-Identifier: Apache-2.0
"""Qwen-Image 2.1's target attention fused with its Ulysses exchange: one Pallas
kernel call per rank (off: ``SGLANG_TPU_OPT_QWEN_IMAGE21_ULYSSES_ATTENTION=0``).

Without it a DiT block exchanges q, k and v, attends, and exchanges the output,
and the core waits on most of those all-to-alls. Here the kernel itself sends
every head's rows to the rank that attends it, by remote DMA, and attends the
first local heads while the next one arrives; each finished query block goes
back to its rows' ranks while the next block computes.

The attention is qwen_image21/kernels/lazy_attention.py's prefix step and resumed target
step, with that module's arithmetic, constants and K/V blocks, the keys in the same
order and the carry kept in VMEM. Only the query blocks can differ (whole ranks'
rows here): a column redone exactly takes its block along, so rows on the other
side of a block edge may round differently from the two steps.

Takes Ulysses over 8 ranks (one tpu7x host) that are the whole world,
``MIN_ROWS`` to ``MAX_BLOCK_Q`` target rows a rank and prompts of at most
``PREFIX_MAX_KEYS`` padded keys. :func:`unsupported_ranks` and
:func:`unsupported_reason` name everything else, which keeps the exchange and the
two steps.
"""

# NOTE: no `from __future__ import annotations` here: torch_tpu identifies a
# registered function's tensor arguments by their evaluated `jax.Array`
# annotations.

import functools

import numpy as np
import torch

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang_tpu.multimodal_gen.qwen_image21.kernels.lazy_attention import (
    EDGE_MAX_KEYS,
    HEADROOM,
    MAX_BLOCK_Q,
    PREFIX_HEADROOM,
    PREFIX_MAX_KEYS,
    PREFIX_SUM_LIMIT,
    SUM_LIMIT,
    _blocks,
)
from sglang_tpu.multimodal_gen.tpu_splash_attn import (
    _MASK_VALUE,
    LOG2_E,
    NT_DIM_NUMBERS,
    NUM_SUBLANES,
    _round_up,
)

logger = init_logger(__name__)

_OP = None
# Every rank's vote on taking the kernel, held once by register_op; None before.
_AGREED: bool | None = None
AXIS = "sp"
DEVICES = 8
# Pallas barrier ids are one namespace per process; see the list in
# megakernels/k3_megakernel/config.py.
COLLECTIVE_ID = 21
# The model's head width and softmax scale, fixed in the op: under a mesh
# cpu_export_jax_op pairs arguments with partition specs, tensors only.
HEAD_DIM = 128
SCALE = HEAD_DIM**-0.5
# Rows a rank at the smallest size measured (1024x1024).
MIN_ROWS = 512
# Rows of a bfloat16 HBM / VMEM tile.
TILE_ROWS = 16


def query_blocks(rows: int, devices: int) -> tuple[int, int, int]:
    """``(ranks per query block, row stride of a rank, block_q)``.

    A block is whole ranks' rows, so its output leaves as one copy per rank; as
    many ranks as MAX_BLOCK_Q holds, at least one (:func:`unsupported_reason`).
    Each rank's rows start on a tile; the rows between and after them stay zero
    and are never sent.
    """
    stride = _round_up(rows, TILE_ROWS)
    group = max(
        g
        for g in range(1, devices + 1)
        if devices % g == 0 and g * stride <= MAX_BLOCK_Q
    )
    return group, stride, _round_up(group * stride, 128)


def fused_call(
    rows: int,
    prefix: int,
    devices: int,
    heads: int,
    head_dim: int,
    scale: float,
    axis: str,
):
    """``pallas_call`` of one rank's target attention, inside ``shard_map`` over
    ``axis`` (``devices`` ranks).

    Inputs: int32 ``[real prefix keys, real target keys]`` (SMEM); this rank's
    rows q, k, v ``[heads, rows, D]`` of every head; the prompt K/V stack
    ``[devices, local heads, prefix, D]``. Outputs: o ``[heads, D, rows]``
    bfloat16, this rank's rows of every head, and two HBM buffers returned only
    to own them: the q and the k|v of this rank's heads, every rank's rows.

    Order of work. An entry barrier, then local head 0's copies go out. Per
    (local head, query block), one rolled loop: the prefix step, the resumed
    target step over double-buffered K/V blocks, the normalized output block to
    the ranks that own its rows. A head starts once all its keys have landed,
    and head h + 1 goes out then (with every head in flight from the start, head
    0 arrives later: +220 us a call at 2048x2048).
    """
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    local_heads = heads // devices
    seq = devices * rows
    group, stride, block_q = query_blocks(rows, devices)
    _, block_kv, sub = _blocks(seq, seq)
    num_q_blocks = devices // group
    num_kv_blocks = pl.cdiv(seq, block_kv)
    # Rows of the array in the last K/V block; a short ragged block runs as its
    # own static tile.
    edge_keys = seq - (num_kv_blocks - 1) * block_kv
    edge_tile = 0
    if (
        num_kv_blocks > 1
        and edge_keys < block_kv
        and _round_up(edge_keys, 128) <= EDGE_MAX_KEYS
    ):
        edge_tile = _round_up(edge_keys, 128)
    # Ragged rows land in one tile-aligned slab per rank (no two ranks write one
    # HBM tile) and are packed on their way into VMEM.
    slabs = rows % TILE_ROWS != 0
    max_pieces = (block_kv + rows - 2) // rows + 1 if slabs else 1
    first_keys = min(prefix, 128)
    qk_scale = scale * LOG2_E
    float32, bf16 = jnp.float32, jnp.bfloat16
    sv_dims = (((0,), (0,)), ((), ()))
    full_mask = np.uint32(0xFFFF0000)
    num_items = local_heads * num_q_blocks
    vmem_capacity_bytes = pltpu.get_tpu_info().vmem_capacity_bytes
    copy = pltpu.make_async_copy
    logger.info(
        "Qwen-Image 2.1 Ulysses attention: %d x %d rows, %d prompt keys -> blocks=%s",
        devices,
        rows,
        prefix,
        (block_q, block_kv, sub),
    )

    def kernel(
        info_ref,
        q_hbm,
        k_hbm,
        v_hbm,
        kp_hbm,
        vp_hbm,
        o_hbm,
        land_q,
        land_kv,
        q_tiles,
        qs_ref,
        k_tiles,
        v_tiles,
        kp_ref,
        vp_ref,
        carry_ref,
        m_ref,
        l_ref,
        acc_ref,
        redo_ref,
        mode_ref,
        stage,
        in_send,
        in_recv,
        in_local,
        kv_sem,
        load_sem,
        out_send,
        out_local,
        out_recv,
    ):
        me = lax.axis_index(axis)
        prefix_real = jnp.minimum(info_ref[0], prefix)
        # A count past the array would read stale VMEM rows unmasked.
        real_keys = jnp.clip(info_ref[1], 1, seq)
        real_blocks = pl.cdiv(real_keys, block_kv)

        def device(rank):
            return {axis: rank}

        def await_bytes(view, recv_sem):
            """Waits for one incoming copy of ``view``'s shape."""
            pltpu.make_async_remote_copy(
                view, view, in_send.at[0], recv_sem, device_id=device(me)
            ).wait_recv()

        # No rank writes this one's buffers before it is in the kernel.
        barrier = pltpu.get_barrier_semaphore()
        for n in range(1, devices):
            pl.semaphore_signal(barrier, 1, device_id=device((me + n) % devices))
        pl.semaphore_wait(barrier, devices - 1)

        if group * rows < block_q:
            # Rows of a query block no copy writes: zero queries, so no stale
            # NaN or overflow sends a block to its exact redo.
            q_tiles[...] = jnp.zeros(q_tiles.shape, bf16)

        # ---- the exchange in: tensors 0, 1, 2 are q, k, v ------------------

        def landing(t, h, rank):
            """Where ``rank``'s rows of local head ``h`` land."""
            if t == 0:
                return land_q.at[h, rank]
            if slabs:
                return land_kv.at[t - 1, h, rank]
            start = pl.multiple_of(rank * rows, TILE_ROWS)
            return land_kv.at[t - 1, h, pl.ds(start, rows)]

        def in_copy(t, h, peer, local):
            src = (q_hbm, k_hbm, v_hbm)[t].at[peer * local_heads + h]
            dst = landing(t, h, me)
            if local:
                return copy(src, dst, in_local.at[t, h])
            return pltpu.make_async_remote_copy(
                src, dst, in_send.at[0], in_recv.at[t, h, me], device_id=device(peer)
            )

        def up(n):
            return (me + n) % devices

        # (tensor, peer, peer is me) of one head's copies: the keys first.
        sends = [(t, up(n), n == 0) for t in (1, 2, 0) for n in range(devices)]

        def send_head(h):
            for t, peer, local in sends:
                in_copy(t, h, peer, local).start()

        def ranks_wait(tensors, h, ranks):
            """Waits for the given ranks' rows of head ``h`` (once per copy)."""
            for t in tensors:
                for rank in ranks:
                    pl.when(rank == me)(in_copy(t, h, me, True).wait)

                    @pl.when(rank != me)
                    def _():
                        await_bytes(landing(t, h, rank), in_recv.at[t, h, rank])

        def prefix_do(h, action):
            for src, dst, n in ((kp_hbm, kp_ref, 1), (vp_hbm, vp_ref, 2)):
                getattr(copy(src.at[me, h], dst, load_sem.at[n]), action)()

        def q_do(h, i, slot, *actions):
            """Query block ``i`` of head ``h`` into ``q_tiles[slot]``."""
            for action in actions:
                for d in range(group):
                    src = land_q.at[h, i * group + d]
                    dst = q_tiles.at[slot, pl.ds(d * stride, rows)]
                    getattr(copy(src, dst, load_sem.at[0]), action)()

        def kv_copies(h, src_rows, slot, rs, sem, *actions):
            for x, tiles in enumerate((k_tiles, v_tiles)):
                src = land_kv.at[(x, h, *src_rows)]
                one = copy(src, tiles.at[slot, rs], kv_sem.at[x, slot, sem])
                for action in actions:
                    getattr(one, action)()

        def kv_do(h, j, slot, action):
            """Starts or ends the load of K/V block ``j`` into ``slot``."""
            if not slabs:

                def load(n):
                    rs = pl.ds(pl.multiple_of(j * block_kv, 128), n)
                    kv_copies(h, (rs,), slot, pl.ds(0, n), 0, action)

                if num_kv_blocks == 1 or edge_keys == block_kv:
                    load(edge_keys)
                    return
                pl.when(j < num_kv_blocks - 1)(lambda: load(block_kv))
                pl.when(j == num_kv_blocks - 1)(lambda: load(edge_keys))
                return
            # One copy per rank in the block. A rank's rows up to the next tile
            # share that VMEM tile with the rank before, so they go last, after
            # every other copy is done.
            for jj in range(num_kv_blocks):

                @pl.when(j == jj)
                def _():
                    lo, hi = jj * block_kv, min((jj + 1) * block_kv, seq)
                    shared = []
                    for p, rank in enumerate(range(lo // rows, (hi - 1) // rows + 1)):
                        start = rank * rows
                        a, b = max(lo, start), min(hi, start + rows)
                        mid = min(lo + _round_up(a - lo, TILE_ROWS), b)
                        if mid > a:
                            shared.append((rank, start, a, mid))
                        if b > mid:
                            src_rows = (rank, pl.ds(mid - start, b - mid))
                            rs = pl.ds(mid - lo, b - mid)
                            kv_copies(h, src_rows, slot, rs, p, action)
                    if action == "wait":
                        for rank, start, a, mid in shared:
                            src_rows = (rank, pl.ds(a - start, mid - a))
                            rs = pl.ds(a - lo, mid - a)
                            kv_copies(h, src_rows, slot, rs, 0, "start", "wait")

        # ---- the exchange out ----------------------------------------------

        def out_do(item, slot, start):
            head = me * local_heads + item // num_q_blocks
            for d in range(group):
                owner = (item % num_q_blocks) * group + d
                src, dst = stage.at[slot, d], o_hbm.at[head]
                local = copy(src, dst, out_local.at[slot])
                remote = pltpu.make_async_remote_copy(
                    src,
                    dst,
                    out_send.at[slot],
                    out_recv.at[0],
                    device_id=device(owner),
                )
                pl.when(owner == me)(local.start if start else local.wait)
                pl.when(owner != me)(remote.start if start else remote.wait_send)

        # ---- the attention (qwen_image21/kernels/lazy_attention.py's two steps) -----

        def pv(p, v, keep=full_mask):
            # (probability sum [1, block_q], P^T V [D, block_q]) of P truncated
            # to bf16 (bit mask; 0 drops a key); the sum is over exactly that P.
            bits = lax.bitcast_convert_type(p, jnp.uint32)
            p = lax.bitcast_convert_type(bits & keep, float32)
            o = lax.dot_general(
                v, p.astype(bf16), sv_dims, preferred_element_type=float32
            )
            return p.sum(axis=0, keepdims=True), o

        def scaled_scores(k):
            # q * scale * log2(e) as bf16 hi | lo against [k, k].
            return lax.dot_general(
                jnp.concatenate([k, k], axis=1),
                qs_ref[...],
                NT_DIM_NUMBERS,
                preferred_element_type=float32,
            )

        def prefix_step(slot):
            """``_prefix_call``'s step: ``acc_ref`` gets the unnormalized output,
            ``carry_ref`` rows [lse, offset], ``qs_ref`` the split queries."""
            qc = q_tiles[slot].astype(float32) * qk_scale
            q_hi = qc.astype(bf16)
            q_lo = (qc - q_hi.astype(float32)).astype(bf16)
            qs_ref[...] = jnp.concatenate([q_hi, q_lo], axis=1)

            def chunk(lo, size):
                live = lo + lax.broadcasted_iota(jnp.int32, (size, 1), 0) < prefix_real
                rs = pl.ds(lo, size)
                v = jnp.where(live, vp_ref[rs, :], jnp.zeros((), bf16))
                keep = jnp.where(live, full_mask, jnp.uint32(0))
                return scaled_scores(kp_ref[rs, :]), v, live, keep

            def finish(m, l, o):
                has = l > 0
                acc_ref[...] = o
                lse = jnp.where(has, m + jnp.log2(jnp.where(has, l, 1.0)), _MASK_VALUE)
                row = lax.broadcasted_iota(jnp.int32, (NUM_SUBLANES, block_q), 0)
                carry_ref[...] = jnp.where(row == 1, m, lse)

            qk, v, live, keep = chunk(0, prefix)
            head = jnp.where(live[:first_keys], qk[:first_keys], _MASK_VALUE)
            m = head.max(axis=0, keepdims=True) + PREFIX_HEADROOM
            l, o = pv(jnp.exp2(qk - m), v, keep)
            ok = l < PREFIX_SUM_LIMIT
            finish(m, l, o)

            # A column past the limit (or NaN): the block again, a rolled
            # running-max loop over chunks of keys.
            @pl.when(jnp.min(jnp.where(ok, 1.0, 0.0)) < 1.0)
            def _():
                row0 = pl.ds(0, 1)
                m_ref[row0, :] = jnp.full((1, block_q), _MASK_VALUE, float32)
                l_ref[row0, :] = jnp.zeros((1, block_q), float32)
                acc_ref[...] = jnp.zeros_like(acc_ref)

                def body(c, carry):
                    lo = pl.multiple_of(c * first_keys, first_keys)
                    qk, v, live, keep = chunk(lo, first_keys)
                    qk = jnp.where(live, qk, _MASK_VALUE)
                    m_prev = m_ref[row0, :]
                    m_next = jnp.maximum(m_prev, qk.max(axis=0, keepdims=True))
                    l_c, o_c = pv(jnp.exp2(qk - m_next), v, keep)
                    alpha = jnp.exp2(m_prev - m_next)
                    m_ref[row0, :] = m_next
                    l_ref[row0, :] = alpha * l_ref[row0, :] + l_c
                    acc_ref[...] = alpha * acc_ref[...] + o_c
                    return carry

                lax.fori_loop(0, pl.cdiv(prefix_real, first_keys), body, 0)
                finish(m_ref[row0, :], l_ref[row0, :], acc_ref[...])

        def resume():
            """``_step_call``'s init: the prefix as one pseudo-key at 2^-HEADROOM
            of the offset."""
            mode_ref[0] = 0
            lse = carry_ref[0:1, :]
            has = lse > 0.5 * _MASK_VALUE
            alpha = jnp.exp2(jnp.where(has, carry_ref[1:2, :] - lse - HEADROOM, 0.0))
            acc_ref[...] = acc_ref[...] * jnp.where(has, alpha, 0.0)
            shape = (NUM_SUBLANES, block_q)
            l_ref[...] = jnp.broadcast_to(jnp.where(has, 2.0**-HEADROOM, 0.0), shape)
            m_ref[...] = jnp.broadcast_to(
                jnp.where(has, lse + HEADROOM, _MASK_VALUE), shape
            )

        def target_block(j, k_ref, v_ref):
            """``_step_call``'s resumed step over K/V block ``j``."""

            def chunk(c, real, size, mask_scores):
                lo = c * size if isinstance(c, int) else pl.multiple_of(c * size, size)
                qk = scaled_scores(k_ref[pl.ds(lo, size), :])
                v, keep = v_ref[pl.ds(lo, size), :], full_mask
                if real is not None:
                    # Dead keys may hold NaN: drop their scores (or P) and V.
                    live = lax.broadcasted_iota(jnp.int32, (size, 1), 0) < real
                    if mask_scores:
                        qk = jnp.where(live, qk, _MASK_VALUE)
                    else:
                        keep = jnp.where(live, keep, jnp.uint32(0))
                    v = jnp.where(live, v, jnp.zeros_like(v))
                return qk, v, keep

            def exact_step(c, real, redo):
                # Offset max(state log2-sum-exp, chunk max) + HEADROOM, for the
                # columns of `redo` ([1, block_q] bool) only.
                qk, v, _ = chunk(c, real, sub, True)
                m_prev, l_prev = m_ref[...], l_ref[...]
                pos = l_prev > 0
                log_l = jnp.log2(jnp.where(pos, l_prev, 1.0))
                m_curr = qk.max(axis=0)[None, :]
                new_max = jnp.logical_not(pos) | (m_curr >= m_prev + log_l)
                m_next = jnp.where(
                    new_max, m_curr + HEADROOM, m_prev + jnp.round(log_l) + HEADROOM
                )
                m_next = jnp.where(redo, m_next, m_prev)
                p = jnp.where(redo, jnp.exp2(qk - m_next[0:1]), 0.0)
                l_curr, o_curr = pv(p, v)
                alpha = jnp.exp2(m_prev - m_next)
                acc_ref[...] = alpha[0:1, ...] * acc_ref[...] + o_curr
                m_ref[...], l_ref[...] = m_next, l_curr + alpha * l_prev

            def fast_step(c, real, size=sub, alpha=None):
                # exp2(scores - offset) with no max pass; `alpha`, the block's
                # rebase factor, goes in with this accumulate pass.
                qk, v, keep = chunk(c, real, size, False)
                l_curr, o_curr = pv(jnp.exp2(qk - m_ref[0:1, :]), v, keep)
                over = l_curr > SUM_LIMIT  # NaN compares false: never redone
                acc_prev = acc_ref[...]
                if alpha is not None:
                    acc_prev = alpha * acc_prev
                l_ref[...] = l_ref[...] + jnp.where(over, 0.0, l_curr)
                acc_ref[...] = acc_prev + jnp.where(over, 0.0, o_curr)
                flags = jnp.where(over, 1.0, 0.0)
                redo_ref[c] = jnp.broadcast_to(flags, (NUM_SUBLANES, block_q))

            def rebase(apply_acc):
                # The offset moves by a whole number to the state's
                # log2-sum-exp plus HEADROOM: an exact rescale.
                l_now = l_ref[0:1, :]
                pos = l_now > 0
                log_l = jnp.round(jnp.log2(jnp.where(pos, l_now, 1.0)))
                shift = jnp.where(pos, log_l + HEADROOM, 0.0)
                alpha = jnp.exp2(-shift)
                m_ref[...] = m_ref[...] + shift
                l_ref[...] = alpha * l_ref[...]
                if apply_acc:
                    acc_ref[...] = alpha * acc_ref[...]
                return alpha

            n = jnp.clip(real_keys - j * block_kv, 0, block_kv)
            num_subs = (n + sub - 1) // sub
            whole_fast = (n == block_kv) & (mode_ref[0] == 0)
            fast = whole_fast
            if edge_tile:
                edge_fast = (j == num_kv_blocks - 1) & (n > 0) & (mode_ref[0] == 0)
                edge_fast = edge_fast & jnp.logical_not(whole_fast)
                fast = whole_fast | edge_fast

                @pl.when(edge_fast)
                def _():
                    fast_step(0, n, edge_tile, alpha=rebase(apply_acc=False))

            @pl.when(whole_fast)
            def _():
                fast_step(0, None, block_kv, alpha=rebase(apply_acc=False))

            @pl.when(jnp.logical_not(fast))
            def _():
                rebase(apply_acc=True)

                def body(c, carry):
                    exact = mode_ref[0] > 0

                    @pl.when(exact)
                    def _():
                        # Every column flagged: redo() below runs the sub-chunk,
                        # so the kernel keeps one copy of the exact step.
                        redo_ref[c] = jnp.ones((NUM_SUBLANES, block_q), float32)

                    @pl.when(jnp.logical_not(exact))
                    def _():
                        fast_step(c, jnp.minimum(n - c * sub, sub))

                    return carry

                lax.fori_loop(0, num_subs, body, 0)

            # A fast tile flags all its sub-chunks alike in row 0: one check.
            @pl.when(jnp.logical_not(fast) | (jnp.max(redo_ref[0]) > 0.0))
            def _():
                def body(c, carry):
                    flags = redo_ref[jnp.where(fast, 0, c)]

                    @pl.when(jnp.max(flags) > 0.0)
                    def _():
                        real = jnp.minimum(n - c * sub, sub)
                        exact_step(c, real, flags[0:1] > 0.0)
                        mode_ref[0] = 1

                    return carry

                lax.fori_loop(0, num_subs, body, 0)

        # ---- one (local head, query block) ----------------------------------

        def run_item(item, carry):
            h, i, slot = item // num_q_blocks, item % num_q_blocks, item % 2

            def q_begin(i, slot, *actions):
                ranks_wait((0,), h, [i * group + d for d in range(group)])
                q_do(h, i, slot, *actions)

            @pl.when(i == 0)
            def _():
                prefix_do(h, "start")
                ranks_wait((1, 2), h, range(devices))
                pl.when(h + 1 < local_heads)(lambda: send_head(h + 1))
                prefix_do(h, "wait")
                q_begin(i, slot, "start", "wait")

            # The block before started this one's queries.
            pl.when(i > 0)(lambda: q_do(h, i, slot, "wait"))
            kv_do(h, 0, 0, "start")
            prefix_step(slot)
            resume()

            def kv_step(j, carry):
                kv_slot = j % 2
                kv_do(h, j, kv_slot, "wait")
                pl.when(j + 1 < real_blocks)(
                    lambda: kv_do(h, j + 1, 1 - kv_slot, "start")
                )
                target_block(j, k_tiles.at[kv_slot], v_tiles.at[kv_slot])
                return carry

            lax.fori_loop(0, real_blocks, kv_step, 0)
            pl.when(i + 1 < num_q_blocks)(lambda: q_begin(i + 1, 1 - slot, "start"))

            # This stage slot's copies of two items ago, then this block's.
            pl.when(item >= 2)(lambda: out_do(item - 2, slot, start=False))
            l = l_ref[...]
            l_inv = 1.0 / jnp.where(l > 0, l, 1.0)
            o = acc_ref[...] * jnp.tile(l_inv, (head_dim // NUM_SUBLANES, 1))
            for d in range(group):
                part = o[:, d * stride : d * stride + rows]
                stage[slot, d] = part.astype(bf16)
            out_do(item, slot, start=True)
            return carry

        send_head(0)
        lax.fori_loop(0, num_items, run_item, 0)
        for back in range(min(2, num_items), 0, -1):
            out_do(jnp.int32(num_items - back), (num_items - back) % 2, start=False)
        # The operands stay readable until their last copy has left.
        for h in range(local_heads):
            for t, peer, local in sends:
                if not local:
                    in_copy(t, h, peer, False).wait_send()
        for n in range(1, devices):
            for h in range(local_heads):
                await_bytes(o_hbm.at[up(n) * local_heads + h], out_recv.at[0])

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    kv_rows = (devices, rows) if slabs else (seq,)
    dma, vmem = pltpu.SemaphoreType.DMA, pltpu.VMEM
    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((heads, head_dim, rows), bf16),
            jax.ShapeDtypeStruct((local_heads, devices, rows, head_dim), bf16),
            jax.ShapeDtypeStruct((2, local_heads, *kv_rows, head_dim), bf16),
        ),
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM)] + [any_spec] * 5,
        out_specs=(any_spec,) * 3,
        scratch_shapes=[
            vmem((2, block_q, head_dim), bf16),  # query blocks: this, the next
            vmem((block_q, 2 * head_dim), bf16),  # q * scale as bf16 hi | lo
            vmem((2, block_kv, head_dim), bf16),  # k blocks
            vmem((2, block_kv, head_dim), bf16),  # v blocks
            vmem((prefix, head_dim), bf16),  # the head's prompt k
            vmem((prefix, head_dim), bf16),  # and v
            vmem((NUM_SUBLANES, block_q), float32),  # prefix carry [lse, offset]
            vmem((NUM_SUBLANES, block_q), float32),  # offset m
            vmem((NUM_SUBLANES, block_q), float32),  # sum l
            vmem((head_dim, block_q), float32),  # accumulator (transposed)
            vmem((block_kv // sub, NUM_SUBLANES, block_q), float32),  # redo flags
            pltpu.SMEM((1,), jnp.int32),  # 1 once a sub-chunk was redone
            vmem((2, group, head_dim, rows), bf16),  # output blocks in flight
            dma((1,)),  # q, k, v sends
            dma((3, local_heads, devices)),  # q, k, v received, per source
            dma((3, local_heads)),  # this rank's own q, k, v copies
            dma((2, 2, max_pieces)),  # k / v block loads
            dma((3,)),  # query block, prompt k, prompt v loads
            dma((2,)),  # output sends, per stage slot
            dma((2,)),  # this rank's own output copies, per stage slot
            dma((1,)),  # output received
        ],
        compiler_params=pltpu.CompilerParams(
            # Not has_side_effects: torch_tpu's SPMD partitioner rejects such a
            # call without a sharding.
            collective_id=COLLECTIVE_ID,
            flags={"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True},
            vmem_limit_bytes=vmem_capacity_bytes,
        ),
        name="qwen_image21_ulysses_attention",
    )


def fused_attention(q, k, v, kp, vp, info, *, axis=AXIS, devices=DEVICES, scale):
    """One rank's target attention, in JAX, inside ``shard_map`` over ``axis``.

    q, k, v: bfloat16 ``[rows, heads, D]``, this rank's rows of every head. kp,
    vp: ``[devices, heads / devices, P, D]``, the replicated prompt K/V. info:
    int32 ``[real prefix keys, real target keys]``. Returns bfloat16 ``[rows,
    heads, D]``.
    """
    rows, heads, head_dim = q.shape
    call = fused_call(rows, kp.shape[2], devices, heads, head_dim, scale, axis)
    out, *_ = call(info, *(t.transpose(1, 0, 2) for t in (q, k, v)), kp, vp)
    return out.transpose(2, 0, 1)


def unsupported_ranks() -> str | None:
    """Why the fused kernel cannot run over this process group's ranks, else None
    (the same on every rank)."""
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_ring_parallel_world_size,
        get_tp_world_size,
        get_ulysses_parallel_world_size,
        get_world_size,
    )

    ulysses = get_ulysses_parallel_world_size()
    if ulysses != DEVICES or ulysses != get_world_size():
        return f"Ulysses {ulysses} of {get_world_size()} ranks"
    if get_ring_parallel_world_size() != 1 or get_tp_world_size() != 1:
        return "ring or tensor parallel"
    return None


def unsupported_reason(
    *,
    rows: int,
    prompt_keys: int,
    heads: int,
    head_dim: int,
    dtype: torch.dtype,
    scale: float,
) -> str | None:
    """Why the fused kernel cannot run a target of ``rows`` rows a rank and
    ``heads`` heads with ``prompt_keys`` padded prompt keys, else None. Only
    arguments every rank has alike: the ranks must decide alike."""
    if not abs(scale - SCALE) <= 1e-6 * SCALE:  # NaN too
        return f"softmax scale {scale}"
    if rows < MIN_ROWS:
        return f"{rows} rows a rank, fewer than {MIN_ROWS}"
    # A rank's rows are never split over query blocks, and a block past
    # MAX_BLOCK_Q outgrows VMEM (at 8,064 rows with 512 prompt keys, 7,168 with
    # 1024).
    if _round_up(rows, TILE_ROWS) > MAX_BLOCK_Q:
        return f"{rows} rows a rank, more than {MAX_BLOCK_Q}"
    # Mosaic cannot compile a copy of an odd number of bfloat16 rows.
    if rows % 2:
        return f"{rows} rows a rank, an odd number"
    if heads % DEVICES or head_dim != HEAD_DIM or dtype != torch.bfloat16:
        return f"{heads} heads of {head_dim} in {dtype}"
    if prompt_keys % 128 or not 0 < prompt_keys <= PREFIX_MAX_KEYS:
        return (
            f"{prompt_keys} prompt keys, not a multiple of 128 up to {PREFIX_MAX_KEYS}"
        )
    return None


def _gather(value) -> list:
    """``value`` from every world rank, over the CPU group."""
    import torch.distributed as dist

    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_world_group,
    )

    group = get_world_group()
    values = [None] * group.world_size
    dist.all_gather_object(values, value, group=group.cpu_group)
    return values


def register_op(off: str | None) -> None:
    """Create the torch op and agree with the other ranks on taking the kernel,
    once a process (:func:`registered`).

    A rank outside the kernel leaves the others waiting at its barrier, so
    every rank calls this, also with a reason ``off`` of its own, and one
    reason keeps all of them on the all-to-alls. Call it after distributed init
    and before torch.compile traces a block that calls
    :func:`target_attention` (a compiled region cannot create ops).
    """
    global _AGREED
    if _AGREED is not None:
        return
    unsupported = unsupported_ranks()
    if unsupported is not None:
        _AGREED = False
        logger.info("Qwen-Image 2.1 Ulysses attention kernel is off: %s", unsupported)
        return
    if off is None:
        try:
            _create_op()
        except Exception as error:  # noqa: BLE001 - reported to every rank
            logger.exception("Qwen-Image 2.1 Ulysses attention op failed")
            off = f"{type(error).__name__}: {error}"
    reasons = _gather(off)
    _AGREED = not any(reasons)
    if not _AGREED:
        rank, reason = next((r, why) for r, why in enumerate(reasons) if why)
        # Off everywhere for one reason is a setting; otherwise a rank failed.
        log = logger.info if len(set(reasons)) == 1 else logger.warning
        log(
            "Qwen-Image 2.1 Ulysses attention kernel is off on every rank: %s "
            "(%d of %d ranks, the first is rank %d)",
            reason,
            sum(why is not None for why in reasons),
            len(reasons),
            rank,
            main_process_only=False,
            local_main_process_only=False,
        )


def registered() -> bool:
    """Whether every rank has the op and takes it (:func:`register_op`)."""
    return bool(_AGREED)


def _create_op() -> None:
    global _OP
    import jax
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal.pallas import get_pallas_mesh

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    mesh = get_pallas_mesh((AXIS,), (DEVICES,))
    in_specs = (P(AXIS),) * 3 + (P(),) * 3

    def attention(
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        kp: jax.Array,
        vp: jax.Array,
        info: jax.Array,
    ) -> jax.Array:
        return jax.shard_map(
            functools.partial(fused_attention, scale=SCALE),
            mesh=mesh,
            in_specs=in_specs,
            out_specs=P(AXIS),
            check_vma=False,
        )(q, k, v, kp, vp, info)

    _OP = cpu_export_jax_op(
        "sglang_tpu_pallas::qwen_image21_ulysses_attention",
        attention,
        mesh=mesh,
        input_partition_specs=in_specs,
        output_partition_specs=(P(AXIS),),
    )


def target_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    prefix_key: torch.Tensor,
    prefix_value: torch.Tensor,
    prefix_keys: torch.Tensor,
    target_keys: torch.Tensor,
) -> torch.Tensor:
    """This rank's ``query`` rows ``[1, rows, H, D]`` over [real prefix keys |
    every rank's real target keys], exchange included, same shape.

    ``key`` / ``value`` are this rank's rows; ``prefix_key`` / ``prefix_value``
    the replicated prompt K/V ``[1, H, P, D]``; ``prefix_keys`` / ``target_keys``
    the layout's int32 ``[_, real keys]``.
    """
    heads = query.shape[2]
    prompt = (
        t.reshape(DEVICES, heads // DEVICES, *t.shape[2:]).contiguous()
        for t in (prefix_key, prefix_value)
    )
    info = torch.stack((prefix_keys[1], target_keys[1]))
    rows = (t.squeeze(0).contiguous() for t in (query, key, value))
    return _OP(*rows, *prompt, info).unsqueeze(0)
