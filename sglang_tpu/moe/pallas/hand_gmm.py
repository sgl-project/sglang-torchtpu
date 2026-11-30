"""Hand-written expert-TP MoE GMMs for Muse Spark (one rank): a readable study kernel, not shipped.

Per rank: w13 [E=256, K=4096, N=1024] fp4 (gate = cols 0..511, up = 512..1023), w2 [E, 512, 4096]
fp4, both with bf16 block-256 scales along K. Rows come pre-sorted by expert; each expert's group
starts at a 16-aligned offset and is zero-padded to a multiple of 16 rows. No reduce-scatter.

Loop order (one pallas grid step per expert e, weights and rows of e+1 prefetched meanwhile):

  for e in experts:                        # grid
    for row tile t of e (tile rows, dynamic count; last tile bucketed):
      for c in 256-column chunks of N:     # static
        W_c = dequant(w[e][:, c])          # fp4 -> bf16, times its block scale
        out[t, c] = rows[t] @ W_c          # one dot over K: MXU holds W_c, the rows stream

mode:
  reg   W_c is dequantized in registers inside every row tile (what the fused-RS kernel does
        per tile). tile 256 = the fused-RS tiling; tile 512 = one tile per expert, so each
        weight block is dequantized and pushed into the MXU once for all of the expert's rows.
  vmem  the whole expert is dequantized once into a bf16 VMEM buffer, then every row tile reads
        it: dequant once per expert at any tile size, but each row tile pushes it again.
  mxu   vmem without the dequant (buffer never refilled): MXU push + matmul floor.
  mxu8  fp8 floor (speed only): e4m3 weight buffer never filled, row tile cast to e4m3 in the
        kernel, one dot over K per 256 columns.
  mxu8s mxu8 with a block-256 scale after each 256-K dot (f32 multiply-add), as W4A8_ROWS does.

W4A8 modes (fp4 codes in HBM, decoded in registers to e4m3; e4m3 rows, per-row f32 scale; a bf16
x is quantized per row inside the kernel):
  w8a   block-256 scale in f32 after each K block, K outer over all n columns (wide N tile).
  w8b   s = s_sub * col (load time, s_sub <= 64): code * s_sub cast to e4m3 in registers, one
        dot over K per 256 columns, col and row scale on the f32 result.
  w8c   w8a with N outer: 256 columns per dot chain, so the f32 accumulator is [m, 256].
"""

from __future__ import annotations

import functools

import jax
import jax.experimental.pallas as pl
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu

FP4 = jnp.float4_e2m1fn
BF = jnp.bfloat16
QB = 256  # block-scale size along K
NC = 256  # output columns per dot (MXU width)
ROWS = 16  # groups are 16-aligned; DMA pieces are power-of-two multiples of 16 rows
MAXR = 512  # max padded rows of one expert
PIECES = (256, 128, 64, 32, 16)  # row DMA pieces (a 512-row group is two 256 pieces)
FP8 = jnp.float8_e4m3fn
MODES = ("reg", "vmem", "mxu", "mxu8", "mxu8s", "w8a", "w8b", "w8c")
W8 = ("w8a", "w8b", "w8c")
E4M3_MAX = 448.0


def row_buckets(tile: int) -> list[int]:
    return [b for b in (16, 32, 64, 128, 160, 192, 256, 320, 384, 512) if b <= tile]


def _row_copies(hbm, vmem, sem, row0, rows, *, to_vmem, align=ROWS):
    """hbm rows [row0, row0 + rows) <-> vmem rows [0, rows) (rows: multiple of align, <= 512) as
    predicated power-of-two pieces."""
    out = []
    for p in (q for q in PIECES if q >= align):
        for rep in range(2 if p == 256 else 1):
            if p == 256:  # bit 256 and the 512 case
                pred = (rows >= 256) if rep == 0 else (rows >= 512)
                r0 = jnp.int32(256 * rep)
            else:
                pred = (rows & p) != 0
                r0 = rows & ~(2 * p - 1)
            h = hbm.at[pl.ds(pl.multiple_of(row0 + r0, align), p)]
            v = vmem.at[pl.ds(pl.multiple_of(r0, align), p)]
            cp = (
                pltpu.make_async_copy(h, v, sem)
                if to_vmem
                else pltpu.make_async_copy(v, h, sem)
            )
            out.append((pred, cp))
    return out


def _start(copies):
    for pred, cp in copies:
        cp.start() if pred is True else pl.when(pred)(cp.start)


def _wait(copies):
    for pred, cp in copies:
        cp.wait() if pred is True else pl.when(pred)(cp.wait)


def _deq_block(w_ref, s_ref, kb, c0):
    """bf16 [QB, NC] = fp4 block (rows kb*QB.., cols c0..) times its scale row."""
    w = pltpu.bitcast(w_ref[pl.ds(kb * QB // 8, QB // 8), pl.ds(c0, NC)], FP4)
    return w.astype(BF) * s_ref[pl.ds(kb, 1), pl.ds(c0, NC)]


def _kernel(
    offs_ref,
    sizes_ref,
    x_hbm,
    xs_hbm,
    w_hbm,
    s_hbm,
    c_hbm,
    o_hbm,
    xbuf,
    xsbuf,
    wbuf,
    sbuf,
    cbuf,
    obuf,
    wdq,
    x_sem,
    w_sem,
    s_sem,
    o_sem,
    *,
    k,
    n,
    act,
    mode,
    tile,
    ablate,
    pre_q,
):
    e = pl.program_id(0)
    num_e = pl.num_programs(0)
    slot = e % 2
    w_u32 = w_hbm.bitcast(jnp.uint32)  # [E, k // 8, n]: 8 fp4 along K per word

    def fetch(ee, sl):
        cps = [
            (True, pltpu.make_async_copy(w_u32.at[ee], wbuf.at[sl], w_sem.at[sl])),
            (True, pltpu.make_async_copy(s_hbm.at[ee], sbuf.at[sl], s_sem.at[sl])),
        ]
        if mode == "w8b":
            cps.append(
                (True, pltpu.make_async_copy(c_hbm.at[ee], cbuf.at[sl], s_sem.at[sl]))
            )
        cps += _row_copies(
            x_hbm,
            xbuf.at[sl],
            x_sem.at[sl],
            offs_ref[ee],
            sizes_ref[ee],
            to_vmem=True,
            align=32 if pre_q else ROWS,  # e4m3 rows are tiled by 32
        )
        if pre_q:
            cps += _row_copies(
                xs_hbm,
                xsbuf.at[sl],
                x_sem.at[sl],
                offs_ref[ee],
                sizes_ref[ee],
                to_vmem=True,
            )
        return cps

    def out_copies(ee, sl):
        return _row_copies(
            o_hbm, obuf.at[sl], o_sem.at[sl], offs_ref[ee], sizes_ref[ee], to_vmem=False
        )

    if (
        "in" in ablate
    ):  # timing ablation: expert 0's weights and rows in both slots, no more input DMA

        @pl.when(e == 0)
        def _():
            for sl in (0, 1):
                _start(fetch(0, sl))
                _wait(fetch(0, sl))
    else:

        @pl.when(e == 0)
        def _():
            _start(fetch(0, 0))

        _wait(fetch(e, slot))

        @pl.when(e + 1 < num_e)
        def _():
            _start(fetch(e + 1, 1 - slot))

    if "out" not in ablate:

        @pl.when(e >= 2)
        def _():
            _wait(out_copies(e - 2, slot))  # obuf[slot] is free again

    w_ref, s_ref = wbuf.at[slot], sbuf.at[slot]

    if mode == "vmem":  # dequantize the whole expert once
        for c0 in range(0, n, NC):
            for kb in range(k // QB):
                wdq[pl.ds(kb * QB, QB), pl.ds(c0, NC)] = _deq_block(
                    w_ref, s_ref, kb, c0
                )

    def rhs(c0):
        if mode == "reg":
            return jnp.concatenate(
                [_deq_block(w_ref, s_ref, kb, c0) for kb in range(k // QB)]
            )
        return wdq[:, pl.ds(c0, NC)]

    def dec8(kb, c0, nc):  # e4m3 [QB, nc]: fp4 codes (exact in e4m3)
        w = pltpu.bitcast(w_ref[pl.ds(kb * QB // 8, QB // 8), pl.ds(c0, nc)], FP4)
        return w.astype(FP8)

    def blk_scale(kb, c0, nc):
        return s_ref[pl.ds(kb, 1), pl.ds(c0, nc)].astype(jnp.float32)

    def w8_dot(lhs, c0, nc):
        if mode == "w8b":
            w = jnp.concatenate(
                [
                    (
                        pltpu.bitcast(
                            w_ref[pl.ds(kb * QB // 8, QB // 8), pl.ds(c0, nc)], FP4
                        ).astype(BF)
                        * s_ref[pl.ds(kb, 1), pl.ds(c0, nc)]
                    ).astype(FP8)
                    for kb in range(k // QB)
                ]
            )
            acc = jnp.dot(lhs, w, preferred_element_type=jnp.float32)
            return acc * cbuf[slot, pl.ds(0, 1), pl.ds(c0, nc)]
        acc = None
        for kb in range(k // QB):
            part = jnp.dot(
                lhs[:, kb * QB : (kb + 1) * QB],
                dec8(kb, c0, nc),
                preferred_element_type=jnp.float32,
            ) * blk_scale(kb, c0, nc)
            acc = part if acc is None else acc + part
        return acc

    def col_dot(lhs, c0):
        if mode != "mxu8s":
            return jnp.dot(lhs, rhs(c0), preferred_element_type=jnp.float32)
        acc = None
        for kb in range(k // QB):
            part = jnp.dot(
                lhs[:, kb * QB : (kb + 1) * QB],
                wdq[pl.ds(kb * QB, QB), pl.ds(c0, NC)],
                preferred_element_type=jnp.float32,
            )
            part = part * s_ref[pl.ds(kb, 1), pl.ds(c0, NC)].astype(jnp.float32)
            acc = part if acc is None else acc + part
        return acc

    def tile_body(r0, m):
        lhs = xbuf[slot, pl.ds(r0, m), :]
        if mode in ("mxu8", "mxu8s"):
            lhs = lhs.astype(FP8)
        if mode in W8:
            if pre_q:
                rs = xsbuf[slot, pl.ds(r0, m), pl.ds(0, 1)]
            else:  # per-row e4m3 of a bf16 LHS
                xf = lhs.astype(jnp.float32)
                amax = jnp.max(jnp.abs(xf), axis=1, keepdims=True)
                rs = jnp.maximum(amax, 1e-30) * (1.0 / E4M3_MAX)
                lhs = (xf * (1.0 / rs)).astype(FP8)
            if mode == "w8a":
                wide = w8_dot(lhs, 0, n) * rs
                outs = [wide[:, c0 : c0 + NC] for c0 in range(0, n, NC)]
            else:
                outs = [w8_dot(lhs, c0, NC) * rs for c0 in range(0, n, NC)]
        else:
            outs = [col_dot(lhs, c0) for c0 in range(0, n, NC)]
        if act:  # SiLU(gate) * up
            h = len(outs) // 2
            outs = [g * jax.nn.sigmoid(g) * u for g, u in zip(outs[:h], outs[h:])]
        for j, o in enumerate(outs):
            obuf[slot, pl.ds(r0, m), pl.ds(j * NC, NC)] = o.astype(BF)

    rows = sizes_ref[e]
    buckets = [b for b in row_buckets(tile) if b >= (32 if pre_q else ROWS)]

    def one_tile(t, carry):
        r0 = pl.multiple_of(t * tile, ROWS)
        m_real = jnp.minimum(tile, rows - r0)
        lo = 0
        for b in buckets:
            pl.when((m_real > lo) & (m_real <= b))(functools.partial(tile_body, r0, b))
            lo = b
        return carry

    jax.lax.fori_loop(0, pl.cdiv(rows, tile), one_tile, 0)

    if "out" in ablate:  # timing ablation: no output DMA
        return
    _start(out_copies(e, slot))

    @pl.when(e == num_e - 1)
    def _():
        @pl.when(e >= 1)
        def _():
            _wait(out_copies(e - 1, 1 - slot))

        _wait(out_copies(e, slot))


def hand_gmm(
    x,
    offs,
    sizes,
    w,
    s,
    *,
    act: bool,
    mode: str,
    tile: int,
    name: str,
    ablate: frozenset[str] = frozenset(),
    x_scale: jax.Array | None = None,
    col: jax.Array | None = None,
) -> jax.Array:
    """x [M, k] bf16 sorted rows; offs/sizes [E] int32 (16-aligned, padded); w [E, k, n] fp4;
    s [E, k // QB, n] bf16. Returns [M, n // 2 if act else n] bf16 (rows outside groups unset).
    ablate (timing only, wrong output): "in" drops the per-expert weight / row DMAs, "out" the
    output DMAs. W8 modes: x is e4m3 with x_scale [M, 128] f32 (column 0 = row scale), or bf16
    (quantized in the kernel); w8b takes s = s_sub and col [E, 8, n] f32 (row 0 = column scale)."""
    assert mode in MODES and tile in (128, 256, 320, 512) and ablate <= {"in", "out"}, (
        mode,
        tile,
    )
    m_all, k = x.shape
    num_e, k_w, n = w.shape
    assert (
        k_w == k and w.dtype == FP4 and k % QB == 0 and n % (2 * NC if act else NC) == 0
    )
    # more row groups than experts (big experts split): compute-only timing, weights not fetched
    assert offs.shape[0] == num_e or "in" in ablate, (offs.shape, num_e)
    pre_q = x.dtype == FP8
    assert (mode in W8) or not pre_q, mode
    assert pre_q == (x_scale is not None), (x.dtype, x_scale is None)
    assert (mode == "w8b") == (col is not None), (mode, col is None)
    if x_scale is None:
        x_scale = jnp.zeros((8, 128), jnp.float32)
    if col is None:
        col = jnp.zeros((num_e, 8, 128), jnp.float32)
    nout = n // 2 if act else n
    vmem_dq = (k, n) if mode != "reg" else (8, 128)
    dq_dtype = FP8 if mode in ("mxu8", "mxu8s") else BF
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    return pl.pallas_call(
        functools.partial(
            _kernel, k=k, n=n, act=act, mode=mode, tile=tile, ablate=ablate, pre_q=pre_q
        ),
        out_shape=jax.ShapeDtypeStruct((m_all, nout), BF),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(offs.shape[0],),
            in_specs=[any_spec] * 5,
            out_specs=any_spec,
            scratch_shapes=[
                pltpu.VMEM((2, MAXR, k), x.dtype),  # xbuf
                pltpu.VMEM(
                    (2, MAXR, 128) if pre_q else (2, 8, 128), jnp.float32
                ),  # xsbuf
                pltpu.VMEM((2, k // 8, n), jnp.uint32),  # wbuf (packed fp4)
                pltpu.VMEM((2, k // QB, n), BF),  # sbuf
                pltpu.VMEM(
                    (2, 8, n) if mode == "w8b" else (2, 8, 128), jnp.float32
                ),  # cbuf
                pltpu.VMEM((2, MAXR, nout), BF),  # obuf
                pltpu.VMEM(vmem_dq, dq_dtype),  # wdq (vmem/mxu modes)
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=100 * 1024 * 1024
        ),
        name=name,
    )(offs, sizes, x, x_scale, w, s, col)
