# SPDX-License-Identifier: Apache-2.0
"""The attention front end of the PP-stage prefill as Pallas kernels (tp 1, no collectives).

prefill/sptp/xag_qkvg.py with the all-gather removed and the weight streamed: at tp 1 a
layer's wqkvg is [H, 2 qd + 2 kvd] = 8192 x 18432 e4m3 (151 MB), which does not stay in VMEM
as one rank's 18.9 MB slice does. Two kernels per layer:

    pp_norm_quant   stream rows -> pre-attention rms, e4m3 rows and their row scales
    pp_qkvg_dot     e4m3 rows @ one column block of wqkvg at a time, with the epilogue of the
                    block's kind in VMEM:
                      q     per-head rms, rope, batched RPA's query layout
                            ([Hkv, T, G, 128] rows: head g of token t at row t * G + g, lanes
                            64.. zero), so wrapper.prepare_inputs' q relayout is not run
                      kv    per-head rms and rope of k, v as it is -> [T, 2 kvd] e4m3 (the pool's dtype,
                            rounded through bf16 as the XLA path does)
                      gate  -> [T, qd] bf16

The grid is (column block, row tile): the weight block is fetched once per column block and
the 2 MB row tiles of the e4m3 rows are re-read under it (9 or 18 passes of 33.5 MB).
Numerics are prefill/spep's (program._fp8_rows, common.qkv.qkv_from_proj) with the head
norms as sptp's two bf16 MXU passes (_heads_rms_split, relative error ~2^-17).
"""

import os

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.megakernels.muse_megakernel.common.config import PFConfig
from sglang_tpu.megakernels.muse_megakernel.common.consts import SMALL
from sglang_tpu.megakernels.muse_megakernel.prefill.sptp.xag_qkvg import (
    _heads_rms_split,
    _rope_tiled,
)

_FP8_MAX = 448.0
_F32, _BF16, _FP8 = jnp.float32, jnp.bfloat16, jnp.float8_e4m3fn
# rows per tile, fp8 contraction depth per MXU pass, output columns per weight block
# (MUSE_PP_QKVG_SEG / _KC / _NB override them for a microbenchmark A/B)
SEG = int(os.environ.get("MUSE_PP_QKVG_SEG", "256"))
KC = int(os.environ.get("MUSE_PP_QKVG_KC", "512"))
# 2048 columns: 0.07 ms per layer under 1024 (fewer grid steps); row tiles of 512 do not fit
# (65.5 of 63.9 MiB VMEM).
NB = int(os.environ.get("MUSE_PP_QKVG_NB", "2048"))
# lanes of the row-scale operand (one scale per row, broadcast: a [rows, 1] f32 HBM block is
# not a whole vreg)
SC_LANES = 128


def norm_quant_call(c: PFConfig, seg: int = SEG):
    """(stream [T, H] f32, pre_attn_w [1, H] f32) -> (e4m3 rows [T, H], scales [T, 128] f32):
    program._fp8_rows(_rms(stream) * w) one row tile at a time."""
    T, H = c.rows, c.hidden
    if T % seg:
        raise ValueError(f"{T} rows do not tile by {seg}")

    def kernel(x_ref, w_ref, a8_ref, sc_ref):
        x = x_ref[...]
        w = w_ref[...]
        r = jax.lax.rsqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + c.rms_eps)
        m = jnp.max(jnp.abs(x * w), axis=-1, keepdims=True)
        sc = jnp.maximum(m * r, 1e-30) / _FP8_MAX
        a8_ref[...] = (x * (r / sc) * w).astype(_FP8)
        sc_ref[...] = jnp.broadcast_to(sc, (seg, SC_LANES))

    def call(stream, w):
        return pl.pallas_call(
            kernel,
            grid=(T // seg,),
            in_specs=[
                pl.BlockSpec((seg, H), lambda i: (i, 0)),
                pl.BlockSpec((1, H), lambda i: (0, 0)),
            ],
            out_specs=(
                pl.BlockSpec((seg, H), lambda i: (i, 0)),
                pl.BlockSpec((seg, SC_LANES), lambda i: (i, 0)),
            ),
            out_shape=(
                jax.ShapeDtypeStruct((T, H), _FP8),
                jax.ShapeDtypeStruct((T, SC_LANES), _F32),
            ),
            compiler_params=pltpu.CompilerParams(vmem_limit_bytes=60 * 2**20),
            name=f"muse_pp_norm_quant_t{T}_s{seg}",
        )(stream, w)

    return call


def _kdot(x8, w8, kc: int):
    acc = None
    for k0 in range(0, x8.shape[1], kc):
        part = jnp.dot(
            x8[:, k0 : k0 + kc], w8[k0 : k0 + kc, :], preferred_element_type=_F32
        )
        acc = part if acc is None else acc + part
    return acc


def qkvg_dot_call(
    c: PFConfig, kind: str, rope: bool, seg: int = SEG, kc: int = KC, nb: int = NB
):
    """kind "q" | "kv" | "gate": (layer l, e4m3 rows [T, H], scales [T, 128], stacked wqkvg
    [L, H, nq] e4m3, the layer's wqkvg_s [1, nq] f32[, rope rows [T, 2 hd] f32]) -> the
    kind's output (module docstring). rope False: a NoPE layer (q and kv only)."""
    T, H, hd = c.rows, c.hidden, c.head_dim
    qd, kvd = c.q_dim, c.kv_dim
    gq = c.q_heads // c.kv_heads
    nt = T // seg
    col0, width = {"q": (0, qd), "kv": (qd, 2 * kvd), "gate": (qd + 2 * kvd, qd)}[kind]
    if kind == "kv":
        # k and v of one row tile leave together
        nb = width
    if T % seg or H % kc or col0 % nb or width % nb or hd != 64 or nb % (gq * hd):
        raise ValueError(
            f"{T} rows / hidden {H} / columns {col0}+{width} do not tile by "
            f"{seg} / {kc} / {nb}"
        )
    n_blocks = width // nb
    use_rope = rope and kind != "gate"
    # KV heads of a q column block
    kvh_b = nb // (gq * hd)

    def kernel(*refs):
        a8_ref, sc_ref, w_ref, ws_ref = refs[:4]
        rest = list(refs[4:])
        rope_ref = rest.pop(0) if use_rope else None
        out_ref = rest.pop(0)
        y = (
            _kdot(a8_ref[...], w_ref[...], kc)
            * sc_ref[:, 0:1]
            * ws_ref[...]
        )
        cos = sin = None
        if use_rope:
            cos, sin = rope_ref[:, :hd], rope_ref[:, hd : 2 * hd]
        if kind == "gate":
            out_ref[...] = y.astype(_BF16)
        elif kind == "kv":
            k = _heads_rms_split(y[:, :kvd], c.kv_heads, hd, c.rms_eps)
            if use_rope:
                k = _rope_tiled(k, c.kv_heads, hd, cos, sin)
            # the bf16 rounding of the k / v rows, then the pool's e4m3 (as v0's two casts)
            kv = jnp.concatenate([k, y[:, kvd:]], axis=1).astype(_BF16).astype(_F32)
            out_ref[...] = kv.astype(_FP8)
        else:
            qs_v = rest.pop(0)
            q = _heads_rms_split(y, nb // hd, hd, c.rms_eps, gain=c.scale_query_by)
            if use_rope:
                q = _rope_tiled(q, nb // hd, hd, cos, sin)
            # the bf16 rounding of the q rows, then head g of every row to rows g, g + G, ...
            qf = q.astype(_BF16).astype(_F32)
            lane = jax.lax.broadcasted_iota(jnp.int32, (seg, 128), 1)
            for k in range(kvh_b):
                for i in range(gq // 2):
                    v = qf[:, (k * gq // 2 + i) * 128 : (k * gq // 2 + i + 1) * 128]
                    lo = jnp.where(lane < 64, v, 0.0)
                    hi = jnp.where(lane < 64, pltpu.roll(v, 64, 1), 0.0)
                    qs_v[k, pl.ds(2 * i, seg, stride=gq), :] = lo
                    qs_v[k, pl.ds(2 * i + 1, seg, stride=gq), :] = hi
                out_ref[k] = qs_v[k].astype(_BF16)

    in_specs = [
        pl.BlockSpec((seg, H), lambda j, i: (i, 0)),
        pl.BlockSpec((seg, SC_LANES), lambda j, i: (i, 0)),
        None,  # the weight block: needs the layer, set per call
        pl.BlockSpec((1, nb), lambda j, i: (0, col0 // nb + j)),
    ]
    if use_rope:
        in_specs.append(pl.BlockSpec((seg, 2 * hd), lambda j, i: (i, 0)))
    scratch = []
    if kind == "q":
        out_spec = pl.BlockSpec((kvh_b, seg * gq, 128), lambda j, i: (j, i, 0))
        out_shape = jax.ShapeDtypeStruct((c.kv_heads, T * gq, 128), _BF16)
        scratch = [pltpu.VMEM((kvh_b, seg * gq, 128), _F32)]
    else:
        out_spec = pl.BlockSpec((seg, nb), lambda j, i: (i, j))
        out_shape = jax.ShapeDtypeStruct((T, width), _FP8 if kind == "kv" else _BF16)
    name = f"muse_pp_qkvg_{kind}_t{T}_s{seg}_k{kc}_n{nb}_r{int(use_rope)}"

    def call(l: int, a8, sc, wqkvg, ws, rope_rows=None):
        specs = list(in_specs)
        specs[2] = pl.BlockSpec(
            (None, H, nb), lambda j, i: (l, 0, col0 // nb + j)
        )
        args = [a8, sc, wqkvg, ws] + ([rope_rows] if use_rope else [])
        return pl.pallas_call(
            kernel,
            grid=(n_blocks, nt),
            in_specs=specs,
            out_specs=out_spec,
            out_shape=out_shape,
            scratch_shapes=scratch,
            compiler_params=pltpu.CompilerParams(vmem_limit_bytes=60 * 2**20),
            name=f"{name}_l{l}",
        )(*args)

    return call


def pp_qkvg(c: PFConfig, l: int, stream, sm, wqkvg, rope_rows):
    """Layer l's (q in batched RPA's layout [Hkv, T, G / 2, 2, 128] bf16, kv [T, 2 kvd] e4m3,
    gate [T, qd] bf16) from the f32 stream; sm the layer's smalls, rope_rows None: NoPE."""
    H, nq = c.hidden, c.qkvg_dim
    gq = c.q_heads // c.kv_heads
    rope = rope_rows is not None
    a8, sc = norm_quant_call(c)(stream, sm[SMALL["pre_attn_w"]][None, :H])
    ws = sm[SMALL["wqkvg_s"]][None, :nq]
    q = qkvg_dot_call(c, "q", rope)(l, a8, sc, wqkvg, ws, rope_rows)
    kv = qkvg_dot_call(c, "kv", rope)(l, a8, sc, wqkvg, ws, rope_rows)
    gate = qkvg_dot_call(c, "gate", rope)(l, a8, sc, wqkvg, ws)
    return q.reshape(c.kv_heads, c.rows, gq // 2, 2, 128), kv, gate
