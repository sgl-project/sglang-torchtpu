# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-H3 video VAE's ViT block as fused Pallas linears.

A block (f32 residual stream, linears under fp16 autocast) is five custom
calls, the flash kernel of vae_attention.py between them. qkv: RMSNorm
prologue (rows times the norm weight split into bf16 hi + lo in VMEM, their f32
1/RMS on the sums), the three bf16 products, bias, per-head q/k RMSNorm and
NeoX RoPE in f32, written as the flash kernel's bf16 parts. out, w2: h +
(x W^T + b) * scale in f32. w1 (gate): RMSNorm prologue, gate and up from the
weight's halves, one fp16 rounding of SiLU(gate) * up. The stock block rounds
to fp16 13 times; here only the FFN activation (w2's fp16 input) is, and a
bf16 hi + lo operand keeps 16 significant bits (fp16: 11). Activations are
[batch, rows, width], rows a multiple of 8 (XLA's default layout is Mosaic's).
Weights come as fp16 bits (int16, split in the kernels) or as their exact bf16
hi and lo held outside ([2, n, k], from :func:`split_weight`): the same values
on the same grids, so the same bits.

The grids were tuned on tpu7x (each choice checked bit for bit against the
others): the gate kernel takes one row piece a step, the flash kernel two query
blocks a unit, and qkv calls of one unit skip the DMA bounds checks.
"""

# NOTE: no `from __future__ import annotations` here: torch_tpu's
# _infer_static_argnums identifies tensor arguments by `annotation is
# jax.Array`, which needs evaluated annotations on registered functions.

import functools
import threading

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.multimodal_gen.minimax_h3.kernels import vae_attention as attention
from sglang_tpu.multimodal_gen.minimax_h3.kernels.vae_linear import (
    GRANULE,
    VMEM_LIMIT_BYTES,
    decode_fp16,
    encode_fp16,
    k_chunks,
    row_block,
    split_bf16,
    step_pieces,
    three_products,
    weight_parts,
)

Array = jax.Array
HEAD = 64
LANES = 128
# Heads a qkv grid step takes: 256 output columns each of q, k and v.
STEP_HEADS = 4
# VMEM of a call's operands, parts and epilogue tiles.
VMEM_BUDGET_BYTES = 50 << 20
# The gate kernel's epilogue in one row piece (tuned on tpu7x).
GATE_PIECES = 1
# Query blocks a unit in the flash calls (tuned on tpu7x).
FLASH_BLOCKS = 2
# split_weight's 2 MiB input window cap (at most 512 rows, in 8-row sublane tiles).
SPLIT_ROW_TILE = 8
SPLIT_MAX_ROWS = 512
SPLIT_INPUT_BUDGET_BYTES = 2 << 20

_OPS = None
_OPS_LOCK = threading.Lock()


def _rsqrt(a):
    """1/sqrt(a) to float32 accuracy whatever the EUP's: one Newton step."""
    r = lax.rsqrt(a)
    return r * (1.5 - 0.5 * a * r * r)


def _split_rows(x_ref, xh_ref, xl_ref, nw_ref=None, r_ref=None, eps=0.0):
    """The row block's bf16 parts into scratch at its first column block:
    fp16 bits decoded, or f32 as it is; with ``nw_ref`` (RMSNorm) the rows
    times the norm weight, and each row's 1/RMS into ``r_ref`` (GRANULE lanes,
    an epilogue chunk's width: it scales the sums, (x r w) W^T = r (x w) W^T)."""
    k = x_ref.shape[-1]
    if r_ref is not None:
        r_ref[...] = jnp.zeros(r_ref.shape, jnp.float32)

    def chunk(c, carry):
        cols = pl.ds(pl.multiple_of(c * GRANULE, GRANULE), GRANULE)
        f = x_ref[:, cols]
        if f.dtype == jnp.int16:
            f = decode_fp16(f.astype(jnp.int32))
        if r_ref is not None:
            r_ref[...] += f * f
            f = f * nw_ref[:, cols]
        xh_ref[:, cols], xl_ref[:, cols] = split_bf16(f)
        return carry

    lax.fori_loop(0, k // GRANULE, chunk, 0)
    if r_ref is not None:
        mean = jnp.sum(r_ref[...], axis=1, keepdims=True) * (1.0 / k)
        r_ref[...] = jnp.broadcast_to(_rsqrt(mean + eps), r_ref.shape)


def _first_column(*args):
    pl.when(pl.program_id(2) == 0)(functools.partial(_split_rows, *args))


def _residual_kernel(x_ref, w_ref, b_ref, s_ref, h_ref, o_ref, xh_ref, xl_ref):
    """o = h + (x W^T + b) * scale (x f32 or fp16 bits, h and o f32; W fp16
    bits, or its bf16 parts [2, tn, k] made once outside)."""
    k, (tm, tn) = x_ref.shape[-1], o_ref.shape
    chunks = k_chunks(k)
    _first_column(x_ref, xh_ref, xl_ref)
    bias = decode_fp16(b_ref[...].astype(jnp.int32))
    for n0 in range(0, tn, GRANULE):
        cols = slice(n0, n0 + GRANULE)
        parts = [weight_parts(w_ref, cols, chunk) for chunk in chunks]
        for rows in step_pieces(tm, k, n0 + GRANULE == tn):
            acc = three_products(xh_ref, xl_ref, rows, chunks, parts) + bias[:, cols]
            o_ref[rows, cols] = h_ref[rows, cols] + acc * s_ref[:, cols]


def _silu_product(g, u):
    """fp16 bits of SiLU(g) * u (f32 g, u)."""
    return encode_fp16(g * u / (1.0 + jnp.exp(-g))).astype(jnp.int16)


def _gate_kernel(
    x_ref, nw_ref, wg_ref, wu_ref, bg_ref, bu_ref, o_ref, xh_ref, xl_ref, r_ref, *, eps
):
    """o = fp16 bits of SiLU(g) * u, g and u = RMSNorm(x) W^T + b from the
    weight's gate and up rows."""
    k, (tm, tn) = x_ref.shape[-1], o_ref.shape
    chunks = k_chunks(k)
    _first_column(x_ref, xh_ref, xl_ref, nw_ref, r_ref, eps)
    gate_bias, up_bias = (
        decode_fp16(b[...].astype(jnp.int32)) for b in (bg_ref, bu_ref)
    )
    for n0 in range(0, tn, GRANULE):
        cols = slice(n0, n0 + GRANULE)
        gate = [weight_parts(wg_ref, cols, chunk) for chunk in chunks]
        up = [weight_parts(wu_ref, cols, chunk) for chunk in chunks]
        for rows in step_pieces(tm, k, n0 + GRANULE == tn, GATE_PIECES):
            r = r_ref[rows, :]
            g = three_products(xh_ref, xl_ref, rows, chunks, gate) * r
            g = g + gate_bias[:, cols]
            u = three_products(xh_ref, xl_ref, rows, chunks, up) * r
            u = u + up_bias[:, cols]
            o_ref[rows, cols] = _silu_product(g, u)


def _head_sums(t):
    """[rows, 128] (two 64-wide heads) -> each lane its head's sum."""
    for shift in (1, 2, 4, 8, 16, 32):
        t = t + pltpu.roll(t, shift, 1)
    # Lane l now holds the sum of lanes l-63..l: heads end at 63 and 127.
    lane = lax.broadcasted_iota(jnp.int32, t.shape, 1)
    return jnp.where(lane < HEAD, t[:, HEAD - 1 : HEAD], t[:, LANES - 1 :])


def _norm_rope(y, cos, sin, eps, half):
    """Per 64-wide head of y [rows, heads * 64]: RMSNorm, then x * cos +
    partner * sin (partner: lane l + half below half, l - half up to 2 *
    half)."""
    out = []
    for lo in range(0, y.shape[1], LANES):
        t = y[:, lo : lo + LANES]
        t = t * _rsqrt(_head_sums(t * t) * (1.0 / HEAD) + eps)
        lane = lax.broadcasted_iota(jnp.int32, t.shape, 1) & (HEAD - 1)
        ahead, behind = pltpu.roll(t, LANES - half, 1), pltpu.roll(t, half, 1)
        out.append(t * cos + jnp.where(lane < half, ahead, behind) * sin)
    return jnp.concatenate(out, axis=1)


def _qkv_kernel(x_ref, nw_ref, *refs, eps, qk_eps, half):
    """q, k and v of a step's STEP_HEADS heads for a row block of one unit:
    x [tm, k] f32, nw [1, k] f32, w* [heads, 64, k] and b [8, heads * 64]
    (rows q, k, v) fp16 bits, tables [2, tm, 128] f32 (cos, sin); six outputs
    [tm, heads * 64] bf16."""
    weights, b_ref, t_ref, outs = refs[:3], refs[3], refs[4], refs[5:11]
    xh_ref, xl_ref, r_ref = refs[11:]
    k, tm = x_ref.shape[-1], x_ref.shape[0]
    chunks = k_chunks(k)
    _first_column(x_ref, xh_ref, xl_ref, nw_ref, r_ref, eps)
    for part, w_ref in enumerate(weights):
        parts = [
            weight_parts(w_ref, slice(None), slice(None), chunk) for chunk in chunks
        ]
        bias = decode_fp16(b_ref[part : part + 1, :].astype(jnp.int32))
        for rows in step_pieces(tm, k):
            y = three_products(xh_ref, xl_ref, rows, chunks, parts)
            y = y * r_ref[rows, :] + bias
            if part < 2:  # q and k
                y = _norm_rope(y, t_ref[0, rows, :], t_ref[1, rows, :], qk_eps, half)
            outs[2 * part][rows, :], outs[2 * part + 1][rows, :] = split_bf16(y)


def _call(kernel, grid, specs, outs, tm, k, norm, interpret, bounds_checks=True):
    """``pallas_call`` of a fused kernel; outs: (name, out specs, shapes)."""
    scratch = [pltpu.VMEM((tm, k), jnp.bfloat16)] * 2
    if norm:
        scratch.append(pltpu.VMEM((tm, GRANULE), jnp.float32))
    name, out_specs, out_shape = outs
    checks = {} if bounds_checks else {"disable_bounds_checks": True}
    return pl.pallas_call(
        kernel,
        grid=grid,
        in_specs=specs,
        out_specs=out_specs,
        out_shape=out_shape,
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(
            # A row block's column blocks reuse its parts: in order.
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=VMEM_LIMIT_BYTES,
            **checks,
        ),
        interpret=interpret,
        name=f"h3_vae_fused_{name}",
    )


def _row_block(rows, per_row, fixed):
    return row_block(rows, per_row, fixed, VMEM_BUDGET_BYTES)


def fused_residual(x, weight, bias, scale, h, *, interpret=False):
    """h + (x weight^T + bias) * scale: x [batch, rows, k] f32 or fp16 bits
    (int16), weight [n, k] fp16 bits or [2, n, k] its bf16 hi and lo, bias
    [1, n] int16, scale [n] f32, h [batch, rows, n] f32 -> f32."""
    (batch, rows, k), n, split = x.shape, weight.shape[-2], weight.ndim == 3
    # One grid for both weight forms, since on TPU the sums depend on the
    # column tile: 512 wide at k <= 2,048 (the out projection), else 256 (w2's
    # held split leaves no room for 512), and the held split's row block.
    tn = 512 if n % 512 == 0 and k <= 2048 else GRANULE
    tm = _row_block(rows, k * (2 * x.dtype.itemsize + 4) + tn * 16, tn * k * 8)
    tile = pl.BlockSpec((None, tm, tn), lambda b, i, j: (b, i, j))
    vector = pl.BlockSpec((1, tn), lambda b, i, j: (0, j))
    specs = [pl.BlockSpec((None, tm, k), lambda b, i, j: (b, i, 0))]
    if split:
        w = pl.BlockSpec((2, tn, k), lambda b, i, j: (0, j, 0))
    else:
        w = pl.BlockSpec((tn, k), lambda b, i, j: (j, 0))
    specs += [w, vector, vector, tile]
    out = ("residual", tile, jax.ShapeDtypeStruct((batch, rows, n), jnp.float32))
    grid = (batch, pl.cdiv(rows, tm), n // tn)
    call = _call(_residual_kernel, grid, specs, out, tm, k, False, interpret)
    return call(x, weight, bias, scale.reshape(1, n), h)


def fused_gate(x, norm, weight, bias, eps, *, interpret=False):
    """fp16 bits of SiLU(gate) * up for [gate | up] = RMSNorm(x) weight^T +
    bias: x [batch, rows, k] f32, norm [k] f32, weight [n, k] fp16 bits or
    [2, n, k] its bf16 hi and lo (n / 2 a multiple of 512), bias [1, n] int16
    -> [batch, rows, n / 2] int16."""
    (batch, rows, k), half_n, split = x.shape, weight.shape[-2] // 2, weight.ndim == 3
    tn = 512
    if half_n % tn:
        raise ValueError(f"gate and up widths must be multiples of {tn}, got {half_n}")
    # The held split's VMEM for either weight form: one grid, the same bits.
    tm = _row_block(rows, k * 12 + GRANULE * 4 + tn * 4, 2 * tn * k * 8)
    up = half_n // tn
    specs = [pl.BlockSpec((None, tm, k), lambda b, i, j: (b, i, 0))]
    specs += [pl.BlockSpec((1, k), lambda b, i, j: (0, 0))]
    if split:
        specs += [
            pl.BlockSpec((2, tn, k), lambda b, i, j, o=o: (0, j + o, 0))
            for o in (0, up)
        ]
    else:
        specs += [
            pl.BlockSpec((tn, k), lambda b, i, j, o=o: (j + o, 0)) for o in (0, up)
        ]
    specs += [pl.BlockSpec((1, tn), lambda b, i, j, o=o: (0, j + o)) for o in (0, up)]
    tile = pl.BlockSpec((None, tm, tn), lambda b, i, j: (b, i, j))
    out = ("gate", tile, jax.ShapeDtypeStruct((batch, rows, half_n), jnp.int16))
    grid = (batch, pl.cdiv(rows, tm), up)
    kernel = functools.partial(_gate_kernel, eps=eps)
    call = _call(kernel, grid, specs, out, tm, k, True, interpret)
    return call(x, norm.reshape(1, k), weight, weight, bias, bias)


def fused_qkv(
    x,
    norm,
    weight,
    bias,
    tables,
    eps,
    qk_eps,
    half,
    *,
    bounds_checks=True,
    interpret=False,
):
    """The block's RMSNorm, to_qkv, q/k RMSNorm and RoPE: x [batch, rows, k]
    f32, norm [k] f32, weight [3 * heads * 64, k] fp16 bits (or [2, ...] its
    bf16 hi and lo), bias [8, heads * 64] (rows q, k, v, 0...) fp16 bits,
    tables [2, rows, 128] f32 for two heads' lanes (cos, 1 past the rotary
    lanes; sin signed as rotate_half: -sin below ``half``, sin up to 2 * half,
    0 past) -> the flash kernel's parts (qh, ql, kh, kl, vh, vl), [batch,
    rows, heads * 64] bf16 each."""
    (batch, rows, k), heads = x.shape, weight.shape[-2] // (3 * HEAD)
    split = weight.ndim == 3
    width = STEP_HEADS * HEAD
    if heads % STEP_HEADS:
        raise ValueError(f"heads must be a multiple of {STEP_HEADS}, got {heads}")
    per_row = k * 12 + GRANULE * 4 + width * 24 + 2048
    # The held split's VMEM for either weight form: one grid, the same bits.
    tm = _row_block(rows, per_row, 3 * width * k * 8)
    w = weight.reshape(*weight.shape[:-2], heads, 3, HEAD, k)
    specs = [pl.BlockSpec((None, tm, k), lambda b_, i, j: (b_, i, 0))]
    specs += [pl.BlockSpec((1, k), lambda b_, i, j: (0, 0))]
    lead = (2,) if split else ()
    specs += [
        pl.BlockSpec(
            (*lead, STEP_HEADS, None, HEAD, k),
            lambda b_, i, j, p=p: (*(0,) * len(lead), j, p, 0, 0),
        )
        for p in range(3)
    ]
    specs += [pl.BlockSpec((8, width), lambda b_, i, j: (0, j))]
    specs += [pl.BlockSpec((2, tm, LANES), lambda b_, i, j: (0, i, 0))]
    tile = pl.BlockSpec((None, tm, width), lambda b_, i, j: (b_, i, j))
    part = jax.ShapeDtypeStruct((batch, rows, heads * HEAD), jnp.bfloat16)
    kernel = functools.partial(_qkv_kernel, eps=eps, qk_eps=qk_eps, half=half)
    grid = (batch, pl.cdiv(rows, tm), heads // STEP_HEADS)
    outs = ("qkv", [tile] * 6, [part] * 6)
    call = _call(kernel, grid, specs, outs, tm, k, True, interpret, bounds_checks)
    return tuple(call(x, norm.reshape(1, k), w, w, w, bias, tables))


def _split_kernel(w_ref, o_ref):
    o_ref[0], o_ref[1] = split_bf16(decode_fp16(w_ref[...].astype(jnp.int32)))


def split_weight(bits, *, interpret=False):
    """fp16 bits [n, k] (int16) -> [2, n, k] bf16, their exact hi and lo (the
    kernels' own split) in one pass (XLA would write hi and lo, then copy).

    Args:
        bits: 2D int16 array of shape ``[n, k]`` holding raw fp16 bits.
        interpret: Run ``pallas_call`` in CPU interpret mode.
    """
    n, k = bits.shape
    if n < 1 or k < 1:
        raise ValueError(f"weight shape must be positive, got {(n, k)}")
    if n < SPLIT_ROW_TILE:
        tn = n
        steps = 1
    else:
        cap = max(
            SPLIT_ROW_TILE,
            min(SPLIT_MAX_ROWS, SPLIT_INPUT_BUDGET_BYTES // (2 * k))
            // SPLIT_ROW_TILE
            * SPLIT_ROW_TILE,
        )
        # TPU tiles [n, k] (n >= 8) in 8-row sublane blocks; picking the largest
        # divisor of that tile count keeps every step inside VMEM-placed inputs.
        tiles = pl.cdiv(n, SPLIT_ROW_TILE)
        tn_tiles = next(
            t for t in range(min(tiles, cap // SPLIT_ROW_TILE), 0, -1) if tiles % t == 0
        )
        tn = tn_tiles * SPLIT_ROW_TILE
        steps = tiles // tn_tiles
    return pl.pallas_call(
        _split_kernel,
        grid=(steps,),
        in_specs=[pl.BlockSpec((tn, k), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((2, tn, k), lambda i: (0, i, 0)),
        out_shape=jax.ShapeDtypeStruct((2, n, k), jnp.bfloat16),
        interpret=interpret,
        name="h3_vae_split_weight",
    )(bits)


def flash_parts(qh, ql, kh, kl, vh, vl, seq, *, interpret=False):
    """The flash kernel on its bf16 parts [batch, rows, heads * 64] (keys
    from ``seq`` on masked) -> its f32 output, not rounded to fp16."""
    batch, rows, width = qh.shape
    call = attention.flash_call(
        batch, seq, width // HEAD, rows=rows, blocks=FLASH_BLOCKS, interpret=interpret
    )
    return call(qh, ql, kh, kl, vh, vl)


def split_jax(bits: Array) -> Array:
    return split_weight(bits)


def qkv_jax(
    x: Array, nw: Array, w: Array, b: Array, t: Array, e: float, q: float, half: int
) -> tuple[Array, Array, Array, Array, Array, Array]:
    # Calls of one unit skip the DMA bounds checks (tuned on tpu7x).
    return fused_qkv(x, nw, w, b, t, e, q, half, bounds_checks=x.shape[0] != 1)


def residual_jax(x: Array, w: Array, b: Array, scale: Array, h: Array) -> Array:
    return fused_residual(x, w, b, scale, h)


def gate_jax(x: Array, nw: Array, w: Array, b: Array, eps: float) -> Array:
    return fused_gate(x, nw, w, b, eps)


def flash_parts_jax(
    qh: Array, ql: Array, kh: Array, kl: Array, vh: Array, vl: Array, seq: int
) -> Array:
    return flash_parts(qh, ql, kh, kl, vh, vl, seq)


def ops():
    """(qkv, residual, gate, flash_parts, split) as torch ops on TPU,
    registered once."""
    global _OPS
    if _OPS is None:
        with _OPS_LOCK:
            if _OPS is None:
                from sglang_tpu.pallas_jax_op import cpu_export_jax_op

                functions = (
                    qkv_jax,
                    residual_jax,
                    gate_jax,
                    flash_parts_jax,
                    split_jax,
                )
                names = ("qkv", "residual", "gate", "flash_parts", "split")
                _OPS = tuple(
                    cpu_export_jax_op(f"sglang_tpu::h3_vae_fused_{name}", fn)
                    for name, fn in zip(names, functions)
                )
    return _OPS
