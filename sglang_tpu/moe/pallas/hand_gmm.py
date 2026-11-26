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
MODES = ("reg", "vmem", "mxu", "mxu8", "mxu8s")


def row_buckets(tile: int) -> list[int]:
    return [b for b in (16, 32, 64, 128, 160, 192, 256, 320, 384, 512) if b <= tile]


def _row_copies(hbm, vmem, sem, row0, rows, *, to_vmem):
    """hbm rows [row0, row0 + rows) <-> vmem rows [0, rows) (rows: multiple of 16, <= 512) as
    predicated power-of-two pieces."""
    out = []
    for p in PIECES:
        for rep in range(2 if p == 256 else 1):
            if p == 256:  # bit 256 and the 512 case
                pred = (rows >= 256) if rep == 0 else (rows >= 512)
                r0 = jnp.int32(256 * rep)
            else:
                pred = (rows & p) != 0
                r0 = rows & ~(2 * p - 1)
            h = hbm.at[pl.ds(pl.multiple_of(row0 + r0, ROWS), p)]
            v = vmem.at[pl.ds(pl.multiple_of(r0, ROWS), p)]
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
    w_hbm,
    s_hbm,
    o_hbm,
    xbuf,
    wbuf,
    sbuf,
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
        return cps + _row_copies(
            x_hbm, xbuf.at[sl], x_sem.at[sl], offs_ref[ee], sizes_ref[ee], to_vmem=True
        )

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
        outs = [col_dot(lhs, c0) for c0 in range(0, n, NC)]
        if act:  # SiLU(gate) * up
            h = len(outs) // 2
            outs = [g * jax.nn.sigmoid(g) * u for g, u in zip(outs[:h], outs[h:])]
        for j, o in enumerate(outs):
            obuf[slot, pl.ds(r0, m), pl.ds(j * NC, NC)] = o.astype(BF)

    rows = sizes_ref[e]
    buckets = row_buckets(tile)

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
):
    """x [M, k] bf16 sorted rows; offs/sizes [E] int32 (16-aligned, padded); w [E, k, n] fp4;
    s [E, k // QB, n] bf16. Returns [M, n // 2 if act else n] bf16 (rows outside groups unset).
    ablate (timing only, wrong output): "in" drops the per-expert weight / row DMAs, "out" the
    output DMAs."""
    assert mode in MODES and tile in (128, 256, 512) and ablate <= {"in", "out"}, (
        mode,
        tile,
    )
    m_all, k = x.shape
    num_e, k_w, n = w.shape
    assert (
        k_w == k and w.dtype == FP4 and k % QB == 0 and n % (2 * NC if act else NC) == 0
    )
    nout = n // 2 if act else n
    vmem_dq = (k, n) if mode != "reg" else (8, 128)
    dq_dtype = FP8 if mode in ("mxu8", "mxu8s") else BF
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    return pl.pallas_call(
        functools.partial(
            _kernel, k=k, n=n, act=act, mode=mode, tile=tile, ablate=ablate
        ),
        out_shape=jax.ShapeDtypeStruct((m_all, nout), BF),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(num_e,),
            in_specs=[any_spec, any_spec, any_spec],
            out_specs=any_spec,
            scratch_shapes=[
                pltpu.VMEM((2, MAXR, k), BF),  # xbuf
                pltpu.VMEM((2, k // 8, n), jnp.uint32),  # wbuf (packed fp4)
                pltpu.VMEM((2, k // QB, n), BF),  # sbuf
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
    )(offs, sizes, x, w, s)
