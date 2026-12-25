# SPDX-License-Identifier: Apache-2.0
"""The PP stage's routed experts: the (row, slot) pairs sorted by expert into one grouped gemm
over all 256 local experts per projection.

fp4 layers (block-256 bf16 scales): w13 over the expert-sorted packed rows in two segments (the
first segment's gemm runs under the gather of the rest), then w2 scatters each output row
straight to its slot-major row, and one Pallas pass applies the post-expert norm, the routing
weights and the e4m3 quantization for the unpool. fp8 layers (0 and 61, per-channel scales):
stock gmm_v2 calls and a gather to slot-major order.
"""

from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.megakernels.muse_megakernel.prefill.pp import gmm as PG
from sglang_tpu.megakernels.muse_megakernel.prefill.pp.kernels import (
    BF16,
    N_EXPERTS,
    TOP_K,
    _cp_pack,
    _wsum_pallas,
    _xe_pack_pallas,
)
from sglang_tpu.moe.pallas import gmm_v2 as G
from sglang_tpu.moe.pallas.gmm_v2 import TileSizes, gmm_v2

# fp4 expert tiles for T > 2048 (currently padded buckets 4096 and 8192):
# - w13 uses tm=384 with non-uniform row tiers (80, 176, 272, 384) to eliminate
#   the 2nd tile split on experts with 321..384-row sublane-aligned spans (at
#   T=8192, mean 256 tok/expert) while keeping each tier 16-sublane aligned and
#   within 48K IMEM.
# - w2 stays on tm=320 with row_level=80 (33.2K IMEM; tm=384 gave <0.05 ms/8L).
FP4_W13_TILES = (384, 4096, 2048, 0, (80, 176, 272, 384))
FP4_W2_TILES = (320, 4096, 4096, 80)
# Small-chunk fp4 tiles specialized for padded chunk rows T <= 2048 (M = 8*T across
# 256 experts -> mean 32..64 tok/expert): tm=192, row_level=48 gives [48, 96, 144, 192]
# (matching 1k/2k expert counts without the rows=160 register-spill cliff).
# T > 2048 uses FP4_W13_TILES / FP4_W2_TILES.
FP4_SMALL_W13_TILES = (192, 4096, 2048, 48)
FP4_SMALL_W2_TILES = (192, 4096, 4096, 48)
# fp8 expert tiles (prefill/spep EXPERT_TILES fp8; w13 tile_n halved like its fused silu)
FP8_W13_TILES, FP8_W2_TILES = (256, 4096, 2048, 64), (256, 4096, 4096, 64)
# xe pack blocks (rblk, sub, grp, unroll)
XE_PACK = (512, 16, 32, 8)
# w13 rows of the first segment: its gemm runs under the SparseCore gather of the rest.
# XLA only offloads the second gather (xp[src[4096:]]) to SparseCore at T >= 8192
# (61,440 rows); at T <= 4096 it runs synchronously on TensorCore, so a single launch
# avoids the second kernel invocation and boundary-expert weight re-read.
# The first segment is half the chunk (4096 rows at T = 8192): with more prompts in a chunk
# the gather of the rest is longer, and a 4096-row segment no longer covers it.
W13_SPLIT_ROWS = 4096
W13_SPLIT_MIN_TOKENS = 8192
# _w2_rp row buffers: a tile's row DMAs get nbuf - 1 steps (must be >= 2 so ps != slot)
W2_NBUF = 3
# Maximum padded chunk tokens T for live-row dynamic DMAs in _w2_rp.
# At T <= 2048 (mean 32..64 live rows per 192-row tile), issuing only live rows avoids
# 2-4x dead-row scratch HBM writes. At T >= 4096 (mean 128..256 live rows per 320-row
# tile), static unrolled DMAs interleaved across the 16 matmul chunks avoid DMA-issue
# loop serialization and basic-block splits inside mm(rows).
W2_LIVE_DMA_MAX_TOKENS = 2048
# _w2_rp reads its destination rows (slot_row, int32 [8 T + tm]) from the 1 MiB scalar
# memory: at T = 32768 the table does not fit and at T = 24576 (788 KB) the kernel runs
# about 6x slower. From this T on w2 runs as two calls over the halves of the sorted rows,
# each with its half of the table, the second writing into the first one's output.
W2_SPLIT_MIN_TOKENS = 24576
# post-expert wsum on the w2 column pairs (rsub, rblk, unroll): 32-row sub-tiles
# quantized directly to fp8 inside the loop (unroll=1 avoids IMEM bloat and
# eliminates the rblk-row f32 VMEM staging buffer).
WSUM_CP = (32, 128, 1)
# fp8 layers' wsum rows per block
WSUM_RBLK = 256


def _fp4_tiles(
    n_tokens: int,
) -> tuple[
    tuple[int | tuple[int, ...], ...],
    tuple[int | tuple[int, ...], ...],
]:
    """Select ``(w13_tiles, w2_tiles)`` for a static padded chunk of ``n_tokens`` tokens.

    Args:
        n_tokens: Static padded chunk token count ``T`` (multiple of 1024).

    Returns:
        ``(w13_tiles, w2_tiles)`` positional argument tuples for ``TileSizes`` /
        ``PPTiles`` (``(tm, tk, tn, row_level[, row_sizes])``). Every resolved
        row tier and ``tm`` is a multiple of 16 (sublane packing width) so
        ``_cp_pack`` half-row slices stay 8-sublane aligned.
    """
    if n_tokens <= 2048:
        return FP4_SMALL_W13_TILES, FP4_SMALL_W2_TILES
    return FP4_W13_TILES, FP4_W2_TILES


def _sort(ids):
    n = ids.shape[0]
    flat = ids.reshape(n * TOP_K)
    order = jnp.argsort(flat, stable=True)
    counts = jnp.zeros((N_EXPERTS,), jnp.int32).at[flat].add(1)
    return order, counts


def moe_fp4(ids, tw, xe, pre, post, w13, s13, w2, s2):
    """-> (e4m3 u [n, He], f32 [n, 1] scales) for the unpool. ids / tw [n, K]; xe [n, He]
    before the pre-expert norm; w13 / w2 u32 words of e2m1 codes along K, scales
    bf16 [E, K / 256, N]."""
    n = ids.shape[0]
    he = xe.shape[1]
    w13_tiles, w2_tiles = _fp4_tiles(n)
    split_w13 = n >= W13_SPLIT_MIN_TOKENS
    live_w2_dma = n <= W2_LIVE_DMA_MAX_TOKENS
    with jax.named_scope("pp_moe_sort"):
        order, counts = _sort(ids)
        xp = _xe_pack_pallas(xe, pre, *XE_PACK)
        src = order // TOP_K
        if split_w13:
            m0 = max(W13_SPLIT_ROWS, n // 2)
            lhs = (xp[src[:m0]], xp[src[m0:]])
        else:
            lhs = xp[src]
        # expert-sorted row m -> slot-major row (k, t) of y3; static-DMA _w2_rp reads
        # tm contiguous indices before masking, so pad by tm when live_w2_dma is False.
        slot_row = (order % TOP_K) * n + order // TOP_K
        if not live_w2_dma:
            slot_row = jnp.pad(slot_row, (0, w2_tiles[0]))
    with jax.named_scope("pp_gmm_w13"):
        m = n * TOP_K
        if split_w13:
            cum = jnp.cumsum(counts)
            ca = jnp.clip(cum, 0, m0) - jnp.clip(cum - counts, 0, m0)
            h = None
            for x, c, off in ((lhs[0], ca, 0), (lhs[1], counts - ca, m0)):
                h = PG.gmm_pp(
                    x,
                    w13,
                    c,
                    s13,
                    zero_initialize=False,
                    preferred_element_type=BF16,
                    rhs_quant_dtype=jnp.float4_e2m1fn,
                    maybe_quantize_lhs=True,
                    lhs_scale_per_row=True,
                    fuse_act="silu",
                    lhs_packed_rows=True,
                    tile_info=PG.PPTiles(*w13_tiles, out_off=off, out_m=m),
                    out_prev=h,
                )
        else:
            h = PG.gmm_pp(
                lhs,
                w13,
                counts,
                s13,
                zero_initialize=False,
                preferred_element_type=BF16,
                rhs_quant_dtype=jnp.float4_e2m1fn,
                maybe_quantize_lhs=True,
                lhs_scale_per_row=True,
                fuse_act="silu",
                lhs_packed_rows=True,
                tile_info=PG.PPTiles(*w13_tiles),
                out_prev=None,
            )
    with jax.named_scope("pp_gmm_w2"):
        if live_w2_dma:
            y = _w2_rp(
                h,
                counts,
                w2,
                s2,
                TileSizes(*w2_tiles),
                slot_row,
                TOP_K * n,
                live_dma=True,
            )
            wsum_slots = TOP_K
        elif n >= W2_SPLIT_MIN_TOKENS:
            # Rows are independent in w2 (one row DMA each), so two calls over disjoint
            # ranges of the sorted rows give the single call's rows. Each takes the whole
            # h (a static row offset, no slice copy), the counts inside its range and that
            # range of slot_row (the tm entries after it are only read masked); the second
            # writes into the first one's output. Same trailing sink slot as below.
            assert w2_tiles[0] <= n, (w2_tiles[0], n)
            half = m // 2
            cum = jnp.cumsum(counts)
            ca = jnp.clip(cum, 0, half) - jnp.clip(cum - counts, 0, half)
            y = None
            for c, r0 in ((ca, 0), (counts - ca, half)):
                y = _w2_rp(
                    h,
                    c,
                    w2,
                    s2,
                    TileSizes(*w2_tiles),
                    slot_row[r0 : r0 + half + w2_tiles[0]],
                    (TOP_K + 1) * n,
                    live_dma=False,
                    seg=(r0, half),
                    y_prev=y,
                )
            wsum_slots = TOP_K + 1
        else:
            # Allocate one extra trailing slot ((TOP_K + 1) * n) as the masked-row
            # DMA sink so y.reshape(TOP_K + 1, n, he // 2) is a zero-copy view
            # (_wsum_pallas with cp=TOP_K reads only slots 0..TOP_K - 1), avoiding
            # a materialized HBM slice copy.
            assert w2_tiles[0] <= n, (w2_tiles[0], n)
            y = _w2_rp(
                h,
                counts,
                w2,
                s2,
                TileSizes(*w2_tiles),
                slot_row,
                (TOP_K + 1) * n,
                live_dma=False,
            )
            wsum_slots = TOP_K + 1
    with jax.named_scope("pp_wsum"):
        rsub, rblk, unroll = WSUM_CP
        return _wsum_pallas(
            y.reshape(wsum_slots, n, he // 2),
            tw,
            post,
            rsub=rsub,
            rblk=rblk,
            tw_rows=True,
            unroll=unroll,
            cp=TOP_K,
            direct_fp8=True,
        )


def moe_fp8(ids, tw, xe, pre, post, w13, s13, w2, s2):
    """moe_fp4 for e4m3 experts (u32 words of 4 codes along K, scales bf16 [E, 2, 1, N])."""
    n = ids.shape[0]
    he = xe.shape[1]
    with jax.named_scope("pp_moe_sort"):
        order, counts = _sort(ids)
        lhs = _xe_pack_pallas(xe, pre, *XE_PACK)[order // TOP_K]

    def gmm(x, w, s, act, tiles, packed):
        return gmm_v2(
            lhs=x,
            rhs=w,
            group_sizes=counts,
            rhs_scale=s,
            zero_initialize=False,
            preferred_element_type=BF16,
            rhs_quant_dtype=jnp.float8_e4m3fn,
            maybe_quantize_lhs=True,
            lhs_scale_per_row=True,
            fuse_act=act,
            tile_info=TileSizes(*tiles),
            lhs_packed_rows=packed,
        )

    with jax.named_scope("pp_gmm_w13"):
        h = gmm(lhs, w13, s13, "silu", FP8_W13_TILES, True)
    with jax.named_scope("pp_gmm_w2"):
        y = gmm(h, w2, s2, None, FP8_W2_TILES, False)
    with jax.named_scope("pp_wsum"):
        inv = jnp.argsort(order)
        y3 = y[inv.reshape(n, TOP_K).T.reshape(-1)].reshape(TOP_K, n, he)
        return _wsum_pallas(y3, tw, post, rblk=WSUM_RBLK)


def _w2_rp(
    h,
    counts,
    w2,
    s2,
    tiles,
    slot_row,
    n_out,
    *,
    live_dma: bool = True,
    seg: tuple[int, int] | None = None,
    y_prev=None,
):
    """The w2 gemm (gmm_v2's quantized row-scale body per 256-column chunk: same ops in the
    same order, bit-exact) with each bf16 output row repacked to u32 column pairs (word
    128 g + l = bf16 bits of y[256 g + l] | y[256 g + 128 + l] << 16) and DMAed to row
    slot_row[m] of u32 [n_out, N / 2].

    Args:
        h: Input activations ``bf16[M, K]``.
        counts: Per-expert row counts ``s32[E]``.
        w2: FP4 weights ``u32[E, K // 8, N]``.
        s2: Block-256 weight scales ``bf16[E, K // 256, N]``.
        tiles: Static ``TileSizes(tile_m, tile_k, tile_n, row_level)``.
        slot_row: Destination row indices, shape ``(M,)`` if ``live_dma`` else ``(M + tm,)``.
        n_out: Output HBM rows (``M`` if ``live_dma`` else any size ``>= M + tm``,
            e.g. ``(TOP_K + 1) * n`` so masked dead rows land in the trailing slot
            and ``y.reshape(TOP_K + 1, n, N // 2)`` is a zero-copy view).
        live_dma: When True (used for ``T <= W2_LIVE_DMA_MAX_TOKENS``), issue async 1-row
            DMAs only for live tile rows ``[p_lo, p_hi)`` before ``mm(rows)`` and wait with
            power-of-two byte-counted waits, eliminating dead-row scratch traffic. When
            False (``T >= 4096``), issue ``tm`` static unrolled row DMAs interleaved across
            the ``nch`` matmul chunks inside ``mm(rows)`` so DMA starts share VLIW bundles
            with ``vmatmul`` and dead rows land in the ``tm``-row scratch tail.
        seg: ``(r0, mr)`` to run only the sorted rows ``[r0, r0 + mr)`` of ``h`` (static DMAs
            only; ``r0`` a multiple of the 16-row lhs sublanes): ``counts`` are then each
            expert's rows inside the range and ``slot_row`` the range's ``mr + tm`` entries.
            An expert that straddles a range end gets tiles in both calls.
        y_prev: With ``seg``, the output of the call over the other rows: this call writes
            its rows into that buffer (aliased), so the calls fill one output with no merge.
    """
    go = jnp.array([0], jnp.int32)
    vmem = G.default_vmem_limit_bytes()
    cfgs = G.make_gmm_configs(
        h,
        w2,
        s2,
        None,
        counts,
        go,
        tile_info=tiles,
        vmem_limit_bytes=vmem,
        out_dtype=BF16,
        acc_dtype=None,
        maybe_quantize_lhs=True,
        zero_initialize=False,
        rhs_quant_dtype=jnp.float4_e2m1fn,
        lhs_scale_per_row=True,
    )
    dims, t = cfgs.dims, cfgs.tiles
    lc, rc = cfgs.lhs_cfgs, cfgs.rhs_cfgs
    sub, tm, tk, tn = dims.size_lhs_sublane, t.tile_m, t.tile_k, t.tile_n
    M, N = dims.size_m, dims.size_n
    assert sub == 16 and tk == dims.size_k and tn == N and lc.row_scale and rc.has_scale
    assert not rc.has_bias and not lc.lhs_is_quantized and cfgs.fuse_act is None
    assert (
        not rc.dequantize_in_vmem
        and not rc.requantize_in_vmem
        and rc.scale_block_n == 1
    )
    mxu = pltpu.get_tpu_info().mxu_column_size
    assert mxu == 256, mxu
    qbs = rc.quant_block_size
    acc_dt = cfgs.acc_dtype
    sc_dt = jnp.float32 if G._FP32_MOE_SCALES else acc_dt
    q_dt = lc.quant_dtype
    nch = tn // mxu
    nbuf = W2_NBUF
    assert nbuf >= 2, nbuf
    W = N // 2
    r0, mr = seg or (0, M)
    expected_slot_shape = (M,) if live_dma else (mr + tm,)
    assert slot_row.shape == expected_slot_shape, slot_row.shape
    if live_dma:
        assert n_out == M, (n_out, M)
    else:
        assert n_out >= M + tm, (n_out, M, tm)
    # A row segment starts on a 16-row sublane group of h (the lhs index map's unit), so
    # its row groups, and every expert's tiles but a straddling one's, are the single call's.
    assert seg is None or (not live_dma and r0 % sub == 0 and 0 < mr <= M - r0), seg
    assert y_prev is None or seg is not None
    nd = tm
    per = -(-nd // nch)  # static row DMAs issued per column chunk when not live_dma
    sizes = G.resolve_row_sizes(t, sub)
    # Power-of-two row wait widths covering any live tile count 1..tm via
    # byte-counted DMA semaphore waits (each started 1-row DMA transfers W*4 bytes).
    wait_bits = []
    bit = 1
    while bit <= tm:
        wait_bits.append(bit)
        bit <<= 1

    def wait_live_rows(obuf, y_hbm, sem, slot_idx, n_rows):
        """Wait for exactly ``n_rows`` scattered 1-row DMAs on ``sem[slot_idx]``."""
        for b in wait_bits:

            @pl.when((n_rows & b) != 0)
            def _(b=b):
                pltpu.make_async_copy(
                    obuf.at[slot_idx, pl.ds(0, b)],
                    y_hbm.at[pl.ds(0, b)],
                    sem.at[slot_idx],
                ).wait()

    def issue_live_rows(obuf, y_hbm, sem, slot_ref, buf_slot, p_off, p_lo, p_hi):
        """Issue async 1-row DMAs only for live tile rows ``[p_lo, p_hi)``."""

        def _issue(j, c):
            dst = slot_ref[p_off + j]
            vr = (j & 1) * (tm // 2) + (j >> 1)
            pltpu.make_async_copy(
                obuf.at[buf_slot, pl.ds(vr, 1)],
                y_hbm.at[pl.ds(dst, 1)],
                sem.at[buf_slot],
            ).start()
            return c

        lax.fori_loop(p_lo, p_hi, _issue, 0)

    def body(lhs_t, rhs_t, *refs):
        partial, md, slot_ref, y_hbm, obuf, sem, stg = refs
        del partial, stg
        gm = pl.program_id(1)
        me_l = md.gm_id_to_m_offset[gm + 1] - md.gm_row_start[gm] * sub
        # gm >= 0, so a truncating remainder equals %
        slot = lax.rem(gm, nbuf)
        ps = lax.rem(gm + nbuf - 1, nbuf)

        if live_dma:
            # Wait for tile gm - nbuf (whose DMAs started nbuf - 1 steps ago on
            # obuf[slot]) before mm(rows) overwrites obuf[slot].
            @pl.when(gm >= nbuf)
            def _():
                g_old = gm - nbuf
                n_old = md.gm_id_to_m_offset[g_old + 1] - md.gm_id_to_m_offset[g_old]
                wait_live_rows(obuf, y_hbm, sem, slot, n_old)

            # Kick off tile gm - 1's live-row DMAs from obuf[ps] before tile gm's
            # matmuls so all HBM writes overlap all 16 matmul chunks without dead-row
            # scratch traffic.
            @pl.when(gm > 0)
            def _():
                gp = gm - 1
                p_start = md.gm_id_to_m_offset[gp]
                p_end = md.gm_id_to_m_offset[gp + 1]
                p_off = md.gm_row_start[gp] * sub
                issue_live_rows(
                    obuf,
                    y_hbm,
                    sem,
                    slot_ref,
                    ps,
                    p_off,
                    p_start - p_off,
                    p_end - p_off,
                )
        else:
            gp = jnp.maximum(gm - 1, 0)
            p_start = md.gm_id_to_m_offset[gp]
            p_end = md.gm_id_to_m_offset[gp + 1]
            p_off = md.gm_row_start[gp] * sub
            p_lo = jnp.where(gm == 0, tm, p_start - p_off)
            p_hi = jnp.where(gm == 0, 0, p_end - p_off)

            @pl.when(gm >= nbuf - 1)
            def _():  # tile gm - nbuf's rows (issued nbuf - 1 steps ago) left obuf[slot]
                pltpu.make_async_copy(
                    obuf.at[slot, pl.ds(0, nd)], y_hbm.at[pl.ds(0, nd)], sem.at[slot]
                ).wait()

            def issue_static(j):  # row j of the previous tile
                ok = jnp.logical_and(p_lo <= j, j < p_hi)
                dst = jnp.where(ok, slot_ref[p_off + j], n_out - tm + j)
                vr = (j % 2) * (tm // 2) + j // 2
                pltpu.make_async_copy(
                    obuf.at[ps, pl.ds(vr, 1)], y_hbm.at[pl.ds(dst, 1)], sem.at[ps]
                ).start()

        def mm(rows):
            n_sub = rows // sub
            x = lhs_t[:n_sub].reshape(-1, tk)
            dmax = float(jnp.finfo(q_dt).max)
            row_s = jnp.max(jnp.abs(x), axis=1, keepdims=True) / dmax
            row_s_inv = jnp.where(row_s == 0, 0, 1 / row_s)
            lhs_q = (x * row_s_inv).astype(q_dt)
            for c in range(nch):
                c0 = c * mxu
                if not live_dma:
                    # before this chunk's obuf stores: the DMAs overlap its matmul
                    for j in range(c * per, min(nd, (c + 1) * per)):
                        issue_static(j)
                rhs = pltpu.bitcast(rhs_t.weight[:, c0 : c0 + mxu], rc.quant_dtype)
                acc_n = jnp.zeros((rows, mxu), acc_dt)
                for k0 in range(0, tk, qbs):
                    blk = jnp.matmul(
                        lhs_q[:, k0 : k0 + qbs],
                        rhs[k0 : k0 + qbs, :],
                        preferred_element_type=jnp.float32,
                    ).astype(acc_dt)
                    rs = G._block_scale(rhs_t.scale, k0 // qbs)[..., c0 : c0 + mxu]
                    tb = (blk.astype(sc_dt) * rs.astype(sc_dt)).astype(acc_dt)
                    acc_n = acc_n + tb
                acc_n = (acc_n.astype(sc_dt) * row_s.astype(sc_dt)).astype(acc_dt)
                w0 = c * 128
                even, odd = _cp_pack(acc_n.astype(BF16))
                obuf[slot, pl.ds(0, rows // 2), w0 : w0 + 128] = even
                obuf[slot, pl.ds(tm // 2, rows // 2), w0 : w0 + 128] = odd

        for i, r in enumerate(sizes):
            lo = sizes[i - 1] if i else 0
            cond = (
                me_l > lo if r == sizes[-1] else jnp.logical_and(me_l > lo, me_l <= r)
            )
            pl.when(cond)(functools.partial(mm, r))

    def kernel(gs_ref, go_ref, *refs):
        if y_prev is not None:  # refs[3] is y_prev: the buffer y_hbm writes
            refs = refs[:3] + refs[4:]
        slot_ref, lhs_ref, rhs_ref, y_hbm, partial, md, obuf, sem, stg = refs
        rhs_ref = dataclasses.replace(
            rhs_ref, weight=rhs_ref.weight.bitcast(jnp.uint32)
        )
        num_gm = PG.fill_metadata(gs_ref, go_ref, md, cfgs=cfgs)
        in_specs, _ = PG.generate_block_specs(md, cfgs, r0)
        lhs_in = lhs_ref.reshape(-1, sub, lhs_ref.shape[-1])
        pipe = pltpu.emit_pipeline(body, grid=(1, num_gm, 1), in_specs=in_specs)
        pipe(
            lhs_in,
            rhs_ref,
            scratches=[partial, md, slot_ref, y_hbm, obuf, sem, stg],
        )
        # Flush the last tile's rows, then wait for the last min(num_gm, nbuf) tiles.
        g = num_gm - 1
        s = g % nbuf
        p_start = md.gm_id_to_m_offset[g]
        p_end = md.gm_id_to_m_offset[g + 1]
        p_off = md.gm_row_start[g] * sub
        if live_dma:
            issue_live_rows(
                obuf,
                y_hbm,
                sem,
                slot_ref,
                s,
                p_off,
                p_start - p_off,
                p_end - p_off,
            )
            for d in range(nbuf):

                @pl.when(g >= d)
                def _(d=d):
                    gd = g - d
                    q = gd % nbuf
                    n_gd = md.gm_id_to_m_offset[gd + 1] - md.gm_id_to_m_offset[gd]
                    wait_live_rows(obuf, y_hbm, sem, q, n_gd)
        else:

            def last_static(j, c):
                ok = jnp.logical_and(p_start - p_off <= j, j < p_end - p_off)
                dst = jnp.where(ok, slot_ref[p_off + j], n_out - tm + j)
                vr = (j % 2) * (tm // 2) + j // 2
                pltpu.make_async_copy(
                    obuf.at[s, pl.ds(vr, 1)], y_hbm.at[pl.ds(dst, 1)], sem.at[s]
                ).start()
                return c

            lax.fori_loop(0, nd, last_static, 0)
            for d in range(nbuf):  # flush, then the DMAs issued at steps g, g - 1, ..
                q = (g + nbuf - d) % nbuf

                @pl.when(g >= d - 1)
                def _(q=q):
                    pltpu.make_async_copy(
                        obuf.at[q, pl.ds(0, nd)], y_hbm.at[pl.ds(0, nd)], sem.at[q]
                    ).wait()

    max_num_gm = dims.size_group + pl.cdiv(mr, tm) - 1
    md_shape = PG.MetadataRef(
        gm_id_to_group_id=pltpu.SMEM((max_num_gm,), jnp.int32),
        gm_id_to_m_offset=pltpu.SMEM((max_num_gm + 1,), jnp.int32),
        gm_row_start=pltpu.SMEM((max_num_gm,), jnp.int32),
        gm_lhs_rows=pltpu.SMEM((max_num_gm,), jnp.int32),
        gm_out_rows=pltpu.SMEM((max_num_gm,), jnp.int32),
    )
    scratch = [
        pltpu.VMEM((sub, tn), BF16),
        md_shape,
        pltpu.VMEM((nbuf, tm, W), jnp.uint32),
        pltpu.SemaphoreType.DMA((nbuf,)),
        pltpu.VMEM((tm, mxu), BF16),
    ]
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    in_specs = [hbm, G.WeightsRef(weight=hbm, scale=hbm, bias=None)]
    ops = (counts, go, slot_row, h, G.WeightsRef(weight=w2, scale=s2, bias=None))
    out_spec, aliases = pl.BlockSpec(memory_space=pl.ANY), {}
    if y_prev is not None:  # as gmm_pp's out_prev: HBM, aliased onto the output
        assert y_prev.shape == (n_out, W) and y_prev.dtype == jnp.uint32
        aliases = {len(jax.tree.leaves(ops)): 0}
        ops += (y_prev,)
        in_specs.append(hbm)
        out_spec = hbm
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n_out, W), jnp.uint32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            in_specs=in_specs,
            out_specs=out_spec,
            scratch_shapes=scratch,
        ),
        input_output_aliases=aliases,
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem, disable_bounds_checks=True
        ),
        name="gmm_v2-w2rp-sc-gm2" + ("" if seg is None else f"-off{r0}"),
    )(*ops)
