# SPDX-License-Identifier: Apache-2.0
"""Pallas o-gate card: batched RPA's token-major output + gate -> sigmoid(gate) * head_rms(o) as
e4m3 [qd, T] (the o proj a2a's layout) and f32 row scales, in one pass."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.megakernels.muse_megakernel.common.config import PFConfig

# rows per head-sum dot: the 0/1 matrix is pushed once per RB rows
RB = 512


def o_gate_call(c: PFConfig, tm: int = 512, *, head_norm: bool = True):
    """(o [Hkv, T, G / 2, 2, 128] bf16 RPA output, its token-major rows in slot 0, gate [T, qd]
    bf16) -> (e4m3 [qd, T], f32 [T, 1] row scale).

    Slot 0 holds [T, Hkv * G * hd] rows: column block j is the low (j even) / high (j odd) bf16
    of u32 row (t, j // 2), a head pair as is. The [qd, T] output transposes e4m3 tiles.

    When ``head_norm=False``, RPA has already applied weightless per-head RMS norm inside
    ``store_tile`` (``out_head_norm_eps=c.rms_eps``), eliminating the 2-pass bf16 dot and
    associated VREG spills here.
    """
    T, qd, hd = c.rows, c.q_dim, c.head_dim
    hkv, gq = c.kv_heads, c.q_heads // c.kv_heads
    npair = gq // 2
    # rows that do not tile by tm (any multiple of 128 rows): the largest 128-multiple divisor
    while T % tm and tm > 128:
        tm //= 2
    if T % tm or hd != 64 or gq % 2:
        raise ValueError(f"o gate: {T} rows / tile {tm}, head_dim {hd}, group {gq}")

    def kernel_v14(o_ref, g_ref, x_ref, s_ref, a_ref):
        ou = o_ref.bitcast(jnp.uint32)  # [1, tm * G / 2, 128]
        if head_norm:
            blk = (
                jax.lax.broadcasted_iota(jnp.int32, (128, 128), 0) // hd
                == jax.lax.broadcasted_iota(jnp.int32, (128, 128), 1) // hd
            ).astype(jnp.bfloat16)
        for r0 in range(0, tm, RB):
            m = jnp.zeros((RB, 128), jnp.float32)
            for j in range(hkv * npair):
                w = ou[0, pl.ds(r0 * npair + j // 2, RB, stride=npair), :]
                if j % 2:
                    x2 = pltpu.bitcast(w & jnp.uint32(0xFFFF0000), jnp.float32)
                else:
                    x2 = pltpu.bitcast(w << 16, jnp.float32)
                col = j * 128
                gf = g_ref[pl.ds(r0, RB), col : col + 128].astype(jnp.float32)
                if head_norm:
                    # head sums of squares as two bf16 dots (hi + lo), not a 6-pass f32 dot
                    q = x2 * x2
                    qh = q.astype(jnp.bfloat16)
                    ql = (q - qh.astype(jnp.float32)).astype(jnp.bfloat16)
                    ss = jnp.dot(qh, blk, preferred_element_type=jnp.float32) + jnp.dot(
                        ql, blk, preferred_element_type=jnp.float32
                    )
                    a = jax.nn.sigmoid(gf) * x2 * jax.lax.rsqrt(ss / hd + c.rms_eps)
                else:
                    a = jax.nn.sigmoid(gf) * x2
                a_ref[pl.ds(r0, RB), col : col + 128] = a
                m = jnp.maximum(m, jnp.abs(a))
            sc = jnp.maximum(jnp.max(m, axis=1, keepdims=True), 1e-30) / 448.0
            s_ref[pl.ds(r0, RB), :] = sc
        for r0 in range(0, tm, 128):
            inv = 1.0 / s_ref[pl.ds(r0, 128), :]
            x8 = jnp.clip(a_ref[pl.ds(r0, 128), :] * inv, -448.0, 448.0).astype(
                jnp.float8_e4m3fn
            )
            x_ref[:, pl.ds(r0, 128)] = x8.T

    tag = "" if head_norm else "_nonorm"

    def call(o, gate):
        o3 = o.reshape(hkv, T * gq, 128)
        return pl.pallas_call(
            kernel_v14,
            grid=(T // tm,),
            in_specs=[
                # slot 0 only (slot 1 is unwritten)
                pl.BlockSpec((1, tm * gq, 128), lambda i: (0, i, 0)),
                pl.BlockSpec((tm, qd), lambda i: (i, 0)),
            ],
            out_specs=(
                pl.BlockSpec((qd, tm), lambda i: (0, i)),
                pl.BlockSpec((tm, 1), lambda i: (i, 0)),
            ),
            out_shape=(
                jax.ShapeDtypeStruct((qd, T), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((T, 1), jnp.float32),
            ),
            scratch_shapes=[pltpu.VMEM((tm, qd), jnp.float32)],
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
            name=f"muse_sptp_o_gate_pk_t{T}_m{tm}_v14{tag}",
        )(o3, gate.reshape(T, qd))

    return call
