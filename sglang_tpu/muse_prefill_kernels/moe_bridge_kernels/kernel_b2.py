# SPDX-License-Identifier: Apache-2.0
"""Kernel B2: Fused wpool (FP8xBF16) + Full-Row pre_expert_norm + 2D INT8 Quantization & 2-Half AG Dequant."""

from __future__ import annotations

import math

import jax

import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.envs import envs

from .kernel_b1 import (
    LANE,
    prepare_b1_static_inputs,
    vpu_tree_max_128,
    vpu_tree_sum_128,
)


def prepare_b2_static_inputs(
    wpool_scale: jax.Array,
    pre_expert_norm_w: jax.Array,
) -> jax.Array:
    """Pack wpool_scale and pre_expert_gain into an (8, 4096) VMEM-aligned fp32 tensor."""
    if wpool_scale.ndim == 2 and wpool_scale.shape[0] == 8:
        return wpool_scale
    he_dim = wpool_scale.shape[-1]
    ws_1d = wpool_scale.reshape(1, he_dim).astype(jnp.float32)
    gn_1d = pre_expert_norm_w.reshape(1, he_dim).astype(jnp.float32) + jnp.float32(1.0)
    z_1d = jnp.zeros((1, he_dim), dtype=jnp.float32)
    return jnp.concatenate([ws_1d, gn_1d, z_1d, z_1d, z_1d, z_1d, z_1d, z_1d], axis=0)


def pallas_wpool_prenorm_int8_quant_nstream(
    router_in_bf16: jax.Array,
    wpool_fp8: jax.Array,
    wpool_scale: jax.Array,
    pre_expert_norm_w: jax.Array,
    *,
    m_pass: int = 1024,
    bn: int | None = None,
    rms_eps: float = 1e-5,
    pack_bf16_sc: bool = False,
    half_idx: int | None = None,
) -> tuple[jax.Array, jax.Array | None]:
    """Layout B2-NStream: LHS-resident [m_pass, 8192], N-streamed wpool_fp8 [8192, bn].

    Defaults to bn=512 (4 MiB weight slab) when B1_B2_FAST=1 and bn=1024 when B1_B2_FAST=0
    (preserving 0-ULP accumulation order), hiding remaining slabs behind MXU compute.
    Sub-tiles register accumulators to [128, 256] (32 VREGs, 0 spills).
    When `half_idx` is 0 or 1, reads the corresponding half of `router_in_bf16` directly via
    BlockSpec index offset without an HBM slice/copy (`%fusion.3`).
    When `pack_bf16_sc=True`, packs exact 16-bit bf16 row scales into columns `[4096:4224]`
    of `x_moe_i8`, eliminating separate sync scale `psum` collectives.

    Returns:
        x_moe_i8: int8[out_rows, 4096] (or int8[out_rows, 4224] when pack_bf16_sc=True)
        x_moe_sc_1d: bf16[out_rows] (or None when pack_bf16_sc=True)
    """
    t_rows, h_dim = router_in_bf16.shape
    w_k, he_dim = wpool_fp8.shape
    assert h_dim == w_k == 8192 and he_dim == 4096
    out_rows = (t_rows // 2) if half_idx is not None else t_rows
    eff_m_pass = min(m_pass, 512) if out_rows >= 2048 else m_pass
    m_tile = min(eff_m_pass, out_rows)
    if out_rows >= 2048 and out_rows % m_tile != 0:
        for cand in (512, 256, 128):
            if cand <= eff_m_pass and out_rows % cand == 0:
                m_tile = cand
                break
    assert out_rows % m_tile == 0, (
        f"out_rows={out_rows} must be divisible by m_tile={m_tile}"
    )
    assert m_tile % LANE == 0, f"m_tile={m_tile} must be a multiple of 128"
    b2_fast_env = getattr(envs, "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST", None)
    use_b2_fast = bool(b2_fast_env is not None and b2_fast_env.get())
    bn = (512 if use_b2_fast else 1024) if bn is None else bn
    assert he_dim % bn == 0 and bn % 256 == 0

    num_m = out_rows // m_tile
    m_offset = (half_idx * num_m) if half_idx is not None else 0
    num_n = he_dim // bn
    if wpool_scale.ndim == 3 and wpool_scale.shape == (num_n, 8, bn):
        vecs_3d = wpool_scale
    else:
        vecs_8x4096 = prepare_b2_static_inputs(wpool_scale, pre_expert_norm_w)
        vecs_3d = vecs_8x4096.reshape(8, num_n, bn).swapaxes(0, 1)
    sub_m = LANE
    sub_n = 256 if use_b2_fast else bn
    f256_sfx = "_f256" if use_b2_fast else ""
    ep_col_step = (
        1024
        if (
            use_b2_fast
            and (out_rows >= 2048 or out_rows <= 512)
            and he_dim % 1024 == 0
        )
        else (2048 if he_dim % 2048 == 0 else he_dim)
    )
    ep_sfx = "_e1k" if (ep_col_step == 1024 and he_dim % 2048 == 0) else ""
    inv_he = 1.0 / float(he_dim)
    out_cols = (he_dim + LANE) if pack_bf16_sc else he_dim

    def _b2_nstream_kernel(*refs):
        if pack_bf16_sc:
            x_in_ref, w_fp8_ref, vecs_ref, out_i8_ref, u_scratch_ref, sq_scratch_ref = (
                refs
            )
            out_sc_ref = None
        else:
            (
                x_in_ref,
                w_fp8_ref,
                vecs_ref,
                out_i8_ref,
                out_sc_ref,
                u_scratch_ref,
                sq_scratch_ref,
            ) = refs
        n_idx = pl.program_id(1)

        @pl.when(n_idx == 0)
        def _init_sq():
            sq_scratch_ref[:, :] = jnp.zeros((m_tile, LANE), dtype=jnp.float32)

        for rb in range(m_tile // sub_m):
            r0, r1 = rb * sub_m, (rb + 1) * sub_m
            sq_acc = sq_scratch_ref[r0:r1, :]
            for ns in range(bn // sub_n):
                cn0, cn1 = ns * sub_n, (ns + 1) * sub_n
                acc = jnp.dot(
                    x_in_ref[r0:r1, :],
                    w_fp8_ref[:, cn0:cn1],
                    preferred_element_type=jnp.float32,
                )
                w_sc = vecs_ref[n_idx, 0:1, cn0:cn1]
                # Exact Muse Spark rounding: (dot * wpool_scale).to(bf16).to(f32)
                u_bf16 = (acc * w_sc).astype(jnp.bfloat16)
                u_scratch_ref[n_idx, r0:r1, cn0:cn1] = u_bf16
                u_f32 = u_bf16.astype(jnp.float32)
                sq_acc = sq_acc + vpu_tree_sum_128(u_f32 * u_f32)
            sq_scratch_ref[r0:r1, :] = sq_acc

        @pl.when(n_idx == num_n - 1)
        def _epilogue_norm_and_quant():
            for rb in range(m_tile // sub_m):
                r0, r1 = rb * sub_m, (rb + 1) * sub_m
                sq_row = jnp.sum(sq_scratch_ref[r0:r1, :], axis=1, keepdims=True)
                inv_rms = jax.lax.rsqrt(
                    sq_row * jnp.float32(inv_he) + jnp.float32(rms_eps)
                )

                # Pass A: compute row_amax of BF16-rounded pre_expert_norm output
                amax_128 = jnp.zeros((sub_m, LANE), dtype=jnp.float32)
                for s in range(num_n):
                    for ns in range(bn // sub_n):
                        cn0, cn1 = ns * sub_n, (ns + 1) * sub_n
                        u_f32 = u_scratch_ref[s, r0:r1, cn0:cn1].astype(jnp.float32)
                        gain_s = vecs_ref[s, 1:2, cn0:cn1]
                        x_norm_bf16 = (u_f32 * inv_rms * gain_s).astype(jnp.bfloat16)
                        u_scratch_ref[s, r0:r1, cn0:cn1] = x_norm_bf16
                        amax_128 = jnp.maximum(
                            amax_128,
                            vpu_tree_max_128(jnp.abs(x_norm_bf16.astype(jnp.float32))),
                        )

                row_amax = jnp.max(amax_128, axis=1, keepdims=True)
                row_sc = (row_amax * jnp.float32(1.0 / 127.0)).astype(jnp.bfloat16)
                row_sc = jnp.where(row_amax == 0, jnp.zeros_like(row_sc), row_sc)
                inv_sc = jnp.where(
                    row_amax == 0,
                    jnp.zeros_like(row_amax),
                    jnp.float32(127.0) / jnp.maximum(row_amax, jnp.float32(1e-12)),
                ).astype(jnp.bfloat16)

                if pack_bf16_sc:
                    sc_u16 = jax.lax.bitcast_convert_type(row_sc, jnp.uint16).astype(
                        jnp.int32
                    )
                    lo_i8 = (sc_u16 & jnp.int32(0xFF)).astype(jnp.int8)
                    hi_i8 = ((sc_u16 >> 8) & jnp.int32(0xFF)).astype(jnp.int8)
                    lane = jax.lax.broadcasted_iota(jnp.int32, (sub_m, LANE), 1)
                    out_i8_ref[r0:r1, he_dim : he_dim + LANE] = jnp.where(
                        lane < 64,
                        jnp.broadcast_to(lo_i8, (sub_m, LANE)),
                        jnp.broadcast_to(hi_i8, (sub_m, LANE)),
                    )
                else:
                    out_sc_ref[r0:r1, :] = jnp.broadcast_to(row_sc, (sub_m, LANE))
                for s in range(num_n):
                    s_col0 = s * bn
                    for ns in range(bn // sub_n):
                        cn0, cn1 = ns * sub_n, (ns + 1) * sub_n
                        out_i8_ref[r0:r1, s_col0 + cn0 : s_col0 + cn1] = jnp.rint(
                            u_scratch_ref[s, r0:r1, cn0:cn1] * inv_sc
                        ).astype(jnp.int8)

    if envs.SGLANG_TPU_MUSE_KERNEL_B2_SINGLE_WRITE.get():
        def _b2_1d_kernel(*refs):
            if pack_bf16_sc:
                (
                    x_in_ref,
                    w_hbm_ref,
                    vecs_ref,
                    out_i8_ref,
                    u_scratch_ref,
                    sq_scratch_ref,
                    w_buf_ref,
                    w_sem_ref,
                ) = refs
                out_sc_ref = None
            else:
                (
                    x_in_ref,
                    w_hbm_ref,
                    vecs_ref,
                    out_i8_ref,
                    out_sc_ref,
                    u_scratch_ref,
                    sq_scratch_ref,
                    w_buf_ref,
                    w_sem_ref,
                ) = refs

            for _pf in range(min(2, num_n)):
                pltpu.make_async_copy(
                    src_ref=w_hbm_ref.at[:, pl.ds(_pf * bn, bn)],
                    dst_ref=w_buf_ref.at[_pf],
                    sem=w_sem_ref.at[_pf],
                ).start()

            sq_scratch_ref[:, :] = jnp.zeros((m_tile, LANE), dtype=jnp.float32)

            for n_idx in range(num_n):
                slot = n_idx % 2
                pltpu.make_async_copy(
                    src_ref=w_hbm_ref.at[:, pl.ds(n_idx * bn, bn)],
                    dst_ref=w_buf_ref.at[slot],
                    sem=w_sem_ref.at[slot],
                ).wait()
                for rb in range(m_tile // sub_m):
                    r0, r1 = rb * sub_m, (rb + 1) * sub_m
                    sq_acc = sq_scratch_ref[r0:r1, :]
                    for ns in range(bn // sub_n):
                        cn0, cn1 = ns * sub_n, (ns + 1) * sub_n
                        acc = jnp.dot(
                            x_in_ref[r0:r1, :],
                            w_buf_ref[slot, :, cn0:cn1],
                            preferred_element_type=jnp.float32,
                        )
                        w_sc = vecs_ref[n_idx, 0:1, cn0:cn1]
                        u_bf16 = (acc * w_sc).astype(jnp.bfloat16)
                        u_scratch_ref[r0:r1, n_idx * bn + cn0 : n_idx * bn + cn1] = u_bf16
                        u_f32 = u_bf16.astype(jnp.float32)
                        sq_acc = sq_acc + vpu_tree_sum_128(u_f32 * u_f32)
                    sq_scratch_ref[r0:r1, :] = sq_acc
                if n_idx + 2 < num_n:
                    n_nxt = n_idx + 2
                    pltpu.make_async_copy(
                        src_ref=w_hbm_ref.at[:, pl.ds(n_nxt * bn, bn)],
                        dst_ref=w_buf_ref.at[slot],
                        sem=w_sem_ref.at[slot],
                    ).start()

            gain_all = (
                vecs_ref[0, 1:2, :]
                if num_n == 1
                else jnp.concatenate([vecs_ref[s, 1:2, :] for s in range(num_n)], axis=1)
            )
            for rb in range(m_tile // sub_m):
                r0, r1 = rb * sub_m, (rb + 1) * sub_m
                sq_row = jnp.sum(sq_scratch_ref[r0:r1, :], axis=1, keepdims=True)
                inv_rms = jax.lax.rsqrt(
                    sq_row * jnp.float32(inv_he) + jnp.float32(rms_eps)
                )
                amax_128 = jnp.zeros((sub_m, LANE), dtype=jnp.float32)
                for c0 in range(0, he_dim, ep_col_step):
                    c1 = c0 + ep_col_step
                    u_f32 = u_scratch_ref[r0:r1, c0:c1].astype(jnp.float32)
                    x_norm_bf16 = (u_f32 * inv_rms * gain_all[:, c0:c1]).astype(
                        jnp.bfloat16
                    )
                    u_scratch_ref[r0:r1, c0:c1] = x_norm_bf16
                    amax_128 = jnp.maximum(
                        amax_128,
                        vpu_tree_max_128(jnp.abs(x_norm_bf16.astype(jnp.float32))),
                    )
                row_amax = jnp.max(amax_128, axis=1, keepdims=True)
                row_sc = (row_amax * jnp.float32(1.0 / 127.0)).astype(jnp.bfloat16)
                row_sc = jnp.where(row_amax == 0, jnp.zeros_like(row_sc), row_sc)
                inv_sc = jnp.where(
                    row_amax == 0,
                    jnp.zeros_like(row_amax),
                    jnp.float32(127.0) / jnp.maximum(row_amax, jnp.float32(1e-12)),
                ).astype(jnp.bfloat16)
                if pack_bf16_sc:
                    sc_u16 = jax.lax.bitcast_convert_type(row_sc, jnp.uint16).astype(
                        jnp.int32
                    )
                    lo_i8 = (sc_u16 & jnp.int32(0xFF)).astype(jnp.int8)
                    hi_i8 = ((sc_u16 >> 8) & jnp.int32(0xFF)).astype(jnp.int8)
                    lane = jax.lax.broadcasted_iota(jnp.int32, (sub_m, LANE), 1)
                    out_i8_ref[r0:r1, he_dim : he_dim + LANE] = jnp.where(
                        lane < 64,
                        jnp.broadcast_to(lo_i8, (sub_m, LANE)),
                        jnp.broadcast_to(hi_i8, (sub_m, LANE)),
                    )
                else:
                    out_sc_ref[r0:r1, :] = jnp.broadcast_to(row_sc, (sub_m, LANE))
                for c0 in range(0, he_dim, ep_col_step):
                    c1 = c0 + ep_col_step
                    out_i8_ref[r0:r1, c0:c1] = jnp.rint(
                        u_scratch_ref[r0:r1, c0:c1] * inv_sc
                    ).astype(jnp.int8)

        common_in_specs = [
            pl.BlockSpec((m_tile, h_dim), lambda m, m_off=m_offset: (m + m_off, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec((num_n, 8, bn), lambda m: (0, 0, 0)),
        ]
        common_scratch = [
            pltpu.VMEM((m_tile, he_dim), jnp.bfloat16),
            pltpu.VMEM((m_tile, LANE), jnp.float32),
            pltpu.VMEM((2, h_dim, bn), jnp.float8_e4m3fn),
            pltpu.SemaphoreType.DMA((2,)),
        ]
        if pack_bf16_sc:
            x_moe_i8 = pl.pallas_call(
                _b2_1d_kernel,
                out_shape=jax.ShapeDtypeStruct((out_rows, out_cols), jnp.int8),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=0,
                    grid=(num_m,),
                    in_specs=common_in_specs,
                    out_specs=pl.BlockSpec((m_tile, out_cols), lambda m: (m, 0)),
                    scratch_shapes=common_scratch,
                ),
                compiler_params=pltpu.CompilerParams(
                    dimension_semantics=("parallel",),
                    disable_bounds_checks=True,
                    vmem_limit_bytes=60 * 1024 * 1024,
                ),
                name=f"pallas_b2_wpool_nstream_1w_psc_m{m_tile}_bn{bn}{f256_sfx}{ep_sfx}",
            )(router_in_bf16, wpool_fp8, vecs_3d)
            return x_moe_i8, None

        x_moe_i8, x_moe_sc_pad = pl.pallas_call(
            _b2_1d_kernel,
            out_shape=(
                jax.ShapeDtypeStruct((out_rows, he_dim), jnp.int8),
                jax.ShapeDtypeStruct((out_rows, LANE), jnp.bfloat16),
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(num_m,),
                in_specs=common_in_specs,
                out_specs=[
                    pl.BlockSpec((m_tile, he_dim), lambda m: (m, 0)),
                    pl.BlockSpec((m_tile, LANE), lambda m: (m, 0)),
                ],
                scratch_shapes=common_scratch,
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel",),
                disable_bounds_checks=True,
                vmem_limit_bytes=60 * 1024 * 1024,
            ),
            name=f"pallas_b2_wpool_nstream_1w_m{m_tile}_bn{bn}{f256_sfx}{ep_sfx}",
        )(router_in_bf16, wpool_fp8, vecs_3d)
        return x_moe_i8, x_moe_sc_pad[:, 0]

    if pack_bf16_sc:
        x_moe_i8 = pl.pallas_call(
            _b2_nstream_kernel,
            out_shape=jax.ShapeDtypeStruct((out_rows, out_cols), jnp.int8),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(num_m, num_n),
                in_specs=[
                    pl.BlockSpec(
                        (m_tile, h_dim), lambda m, n, m_off=m_offset: (m + m_off, 0)
                    ),
                    pl.BlockSpec((h_dim, bn), lambda m, n: (0, n)),
                    pl.BlockSpec((num_n, 8, bn), lambda m, n: (0, 0, 0)),
                ],
                out_specs=pl.BlockSpec((m_tile, out_cols), lambda m, n: (m, 0)),
                scratch_shapes=[
                    pltpu.VMEM((num_n, m_tile, bn), jnp.bfloat16),
                    pltpu.VMEM((m_tile, LANE), jnp.float32),
                ],
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "arbitrary"),
                disable_bounds_checks=True,
                vmem_limit_bytes=60 * 1024 * 1024,
            ),
            name=f"pallas_b2_wpool_nstream_psc_m{m_tile}_bn{bn}{f256_sfx}",
        )(router_in_bf16, wpool_fp8, vecs_3d)
        return x_moe_i8, None

    x_moe_i8, x_moe_sc_pad = pl.pallas_call(
        _b2_nstream_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((out_rows, he_dim), jnp.int8),
            jax.ShapeDtypeStruct((out_rows, LANE), jnp.bfloat16),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(num_m, num_n),
            in_specs=[
                pl.BlockSpec(
                    (m_tile, h_dim), lambda m, n, m_off=m_offset: (m + m_off, 0)
                ),
                pl.BlockSpec((h_dim, bn), lambda m, n: (0, n)),
                pl.BlockSpec((num_n, 8, bn), lambda m, n: (0, 0, 0)),
            ],
            out_specs=[
                pl.BlockSpec((m_tile, he_dim), lambda m, n: (m, 0)),
                pl.BlockSpec((m_tile, LANE), lambda m, n: (m, 0)),
            ],
            scratch_shapes=[
                pltpu.VMEM((num_n, m_tile, bn), jnp.bfloat16),
                pltpu.VMEM((m_tile, LANE), jnp.float32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            disable_bounds_checks=True,
            vmem_limit_bytes=60 * 1024 * 1024,
        ),
        name=f"pallas_b2_wpool_nstream_m{m_tile}_bn{bn}{f256_sfx}",
    )(router_in_bf16, wpool_fp8, vecs_3d)

    return x_moe_i8, x_moe_sc_pad[:, 0]


def pallas_wpool_prenorm_int8_quant_rowtile(
    router_in_bf16: jax.Array,
    wpool_fp8: jax.Array,
    wpool_scale: jax.Array,
    pre_expert_norm_w: jax.Array,
    *,
    bm: int = 512,
    rms_eps: float = 1e-5,
) -> tuple[jax.Array, jax.Array]:
    """Layout B2-RowTile: Weight-resident wpool_fp8 [8192, 4096] (32 MiB), row-tiled bm."""
    t_rows, h_dim = router_in_bf16.shape
    w_k, he_dim = wpool_fp8.shape
    assert h_dim == w_k == 8192 and he_dim == 4096
    bm_eff = min(bm, t_rows)
    assert t_rows % bm_eff == 0 and bm_eff % LANE == 0

    vecs_8x4096 = prepare_b2_static_inputs(wpool_scale, pre_expert_norm_w)
    num_steps = t_rows // bm_eff
    sub_m = LANE
    inv_he = 1.0 / float(he_dim)

    def _b2_rowtile_kernel(
        x_in_ref,
        w_fp8_ref,
        vecs_ref,
        out_i8_ref,
        out_sc_ref,
        u_scratch_ref,
    ):
        for rb in range(bm_eff // sub_m):
            r0, r1 = rb * sub_m, (rb + 1) * sub_m
            sq_128 = jnp.zeros((sub_m, LANE), dtype=jnp.float32)
            for s in range(he_dim // 1024):
                c0, c1 = s * 1024, (s + 1) * 1024
                acc = jnp.dot(
                    x_in_ref[r0:r1, :],
                    w_fp8_ref[:, c0:c1],
                    preferred_element_type=jnp.float32,
                )
                u_bf16 = (acc * vecs_ref[0:1, c0:c1]).astype(jnp.bfloat16)
                u_scratch_ref[r0:r1, c0:c1] = u_bf16
                u_f32 = u_bf16.astype(jnp.float32)
                sq_128 = sq_128 + vpu_tree_sum_128(u_f32 * u_f32)

            inv_rms = jax.lax.rsqrt(
                jnp.sum(sq_128, axis=1, keepdims=True) * jnp.float32(inv_he)
                + jnp.float32(rms_eps)
            )
            amax_128 = jnp.zeros((sub_m, LANE), dtype=jnp.float32)
            for s in range(he_dim // 1024):
                c0, c1 = s * 1024, (s + 1) * 1024
                u_f32 = u_scratch_ref[r0:r1, c0:c1].astype(jnp.float32)
                x_norm_bf16 = (u_f32 * inv_rms * vecs_ref[1:2, c0:c1]).astype(
                    jnp.bfloat16
                )
                u_scratch_ref[r0:r1, c0:c1] = x_norm_bf16
                amax_128 = jnp.maximum(
                    amax_128,
                    vpu_tree_max_128(jnp.abs(x_norm_bf16.astype(jnp.float32))),
                )

            row_amax = jnp.max(amax_128, axis=1, keepdims=True)
            row_sc = (row_amax * jnp.float32(1.0 / 127.0)).astype(jnp.bfloat16)
            row_sc = jnp.where(row_amax == 0, jnp.zeros_like(row_sc), row_sc)
            inv_sc = jnp.where(
                row_amax == 0,
                jnp.zeros_like(row_amax),
                jnp.float32(127.0) / jnp.maximum(row_amax, jnp.float32(1e-12)),
            ).astype(jnp.bfloat16)
            out_sc_ref[r0:r1, :] = jnp.broadcast_to(row_sc, (sub_m, LANE))
            for s in range(he_dim // 1024):
                c0, c1 = s * 1024, (s + 1) * 1024
                out_i8_ref[r0:r1, c0:c1] = jnp.rint(
                    u_scratch_ref[r0:r1, c0:c1] * inv_sc
                ).astype(jnp.int8)

    x_moe_i8, x_moe_sc_pad = pl.pallas_call(
        _b2_rowtile_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((t_rows, he_dim), jnp.int8),
            jax.ShapeDtypeStruct((t_rows, LANE), jnp.bfloat16),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(num_steps,),
            in_specs=[
                pl.BlockSpec((bm_eff, h_dim), lambda i: (i, 0)),
                pl.BlockSpec((h_dim, he_dim), lambda i: (0, 0)),
                pl.BlockSpec((8, he_dim), lambda i: (0, 0)),
            ],
            out_specs=[
                pl.BlockSpec((bm_eff, he_dim), lambda i: (i, 0)),
                pl.BlockSpec((bm_eff, LANE), lambda i: (i, 0)),
            ],
            scratch_shapes=[
                pltpu.VMEM((bm_eff, he_dim), jnp.bfloat16),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            vmem_limit_bytes=60 * 1024 * 1024,
        ),
        name=f"pallas_b2_wpool_rowtile_bm{bm_eff}",
    )(router_in_bf16, wpool_fp8, vecs_8x4096)

    return x_moe_i8, x_moe_sc_pad[:, 0]


def pallas_wpool_prenorm_int8_quant_fp8_nstream(
    router_in_fp8: jax.Array,
    router_in_sc_pad: jax.Array,
    wpool_fp8: jax.Array,
    wpool_scale: jax.Array,
    pre_expert_norm_w: jax.Array,
    *,
    m_pass: int = 1024,
    bn: int = 1024,
    rms_eps: float = 1e-5,
    pack_sc_in_i8: bool = False,
    half_idx: int | None = None,
) -> tuple[jax.Array, jax.Array | None]:
    """Wave 2/4 Native FP8xFP8 (vmatmul.e4m3) Layout B2-NStream.

    When `pack_sc_in_i8=True`, packs the per-row `bf16` scale losslessly as Hi+Lo E4M3 bytes
    (bitcast to `int8`) into columns `[4096:4224]` of `x_moe_i8` (`int8[t_rows, 4224]`),
    eliminating separate scale `psum`/`all_gather` collectives.
    When `half_idx` is 0 or 1, reads the corresponding half of `router_in_fp8` and
    `router_in_sc_pad` directly via BlockSpec index offset without an HBM slice/copy.
    """
    t_rows, h_dim = router_in_fp8.shape
    w_k, he_dim = wpool_fp8.shape
    assert h_dim == w_k == 8192 and he_dim == 4096
    out_rows = (t_rows // 2) if half_idx is not None else t_rows
    m_tile = min(m_pass, out_rows)
    assert out_rows % m_tile == 0 and m_tile % LANE == 0
    assert he_dim % bn == 0 and bn % 256 == 0

    num_m = out_rows // m_tile
    m_offset = (half_idx * num_m) if half_idx is not None else 0
    num_n = he_dim // bn
    if wpool_scale.ndim == 3 and wpool_scale.shape == (num_n, 8, bn):
        vecs_3d = wpool_scale
    else:
        vecs_8x4096 = prepare_b2_static_inputs(wpool_scale, pre_expert_norm_w)
        vecs_3d = vecs_8x4096.reshape(8, num_n, bn).swapaxes(0, 1)
    b2_fast_env = getattr(envs, "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST", None)
    use_b2_fast = bool(b2_fast_env is not None and b2_fast_env.get())
    sub_m = LANE
    sub_n = 256 if use_b2_fast else bn
    f256_sfx = "_f256" if use_b2_fast else ""
    psc_sfx = "_psc" if pack_sc_in_i8 else ""
    inv_he = 1.0 / float(he_dim)
    out_cols = (he_dim + LANE) if pack_sc_in_i8 else he_dim

    def _b2_fp8_nstream_kernel(*refs):
        if pack_sc_in_i8:
            (
                x_fp8_ref,
                x_sc_ref,
                w_fp8_ref,
                vecs_ref,
                out_i8_ref,
                u_scratch_ref,
                sq_scratch_ref,
            ) = refs
            out_sc_ref = None
        else:
            (
                x_fp8_ref,
                x_sc_ref,
                w_fp8_ref,
                vecs_ref,
                out_i8_ref,
                out_sc_ref,
                u_scratch_ref,
                sq_scratch_ref,
            ) = refs
        n_idx = pl.program_id(1)

        @pl.when(n_idx == 0)
        def _init_sq():
            sq_scratch_ref[:, :] = jnp.zeros((m_tile, LANE), dtype=jnp.float32)

        for rb in range(m_tile // sub_m):
            r0, r1 = rb * sub_m, (rb + 1) * sub_m
            row_sc_x = x_sc_ref[r0:r1, 0:1]
            sq_acc = sq_scratch_ref[r0:r1, :]
            for ns in range(bn // sub_n):
                cn0, cn1 = ns * sub_n, (ns + 1) * sub_n
                acc = jnp.dot(
                    x_fp8_ref[r0:r1, :],
                    w_fp8_ref[:, cn0:cn1],
                    preferred_element_type=jnp.float32,
                )
                w_sc = vecs_ref[n_idx, 0:1, cn0:cn1]
                u_bf16 = (acc * (row_sc_x * w_sc)).astype(jnp.bfloat16)
                u_scratch_ref[n_idx, r0:r1, cn0:cn1] = u_bf16
                u_f32 = u_bf16.astype(jnp.float32)
                sq_acc = sq_acc + vpu_tree_sum_128(u_f32 * u_f32)
            sq_scratch_ref[r0:r1, :] = sq_acc

        @pl.when(n_idx == num_n - 1)
        def _epilogue_norm_and_quant():
            for rb in range(m_tile // sub_m):
                r0, r1 = rb * sub_m, (rb + 1) * sub_m
                sq_row = jnp.sum(sq_scratch_ref[r0:r1, :], axis=1, keepdims=True)
                inv_rms = jax.lax.rsqrt(
                    sq_row * jnp.float32(inv_he) + jnp.float32(rms_eps)
                )

                amax_128 = jnp.zeros((sub_m, LANE), dtype=jnp.float32)
                for s in range(num_n):
                    for ns in range(bn // sub_n):
                        cn0, cn1 = ns * sub_n, (ns + 1) * sub_n
                        u_f32 = u_scratch_ref[s, r0:r1, cn0:cn1].astype(jnp.float32)
                        gain_s = vecs_ref[s, 1:2, cn0:cn1]
                        x_norm_bf16 = (u_f32 * inv_rms * gain_s).astype(jnp.bfloat16)
                        u_scratch_ref[s, r0:r1, cn0:cn1] = x_norm_bf16
                        amax_128 = jnp.maximum(
                            amax_128,
                            vpu_tree_max_128(jnp.abs(x_norm_bf16.astype(jnp.float32))),
                        )

                row_amax = jnp.max(amax_128, axis=1, keepdims=True)
                row_sc = (row_amax * jnp.float32(1.0 / 127.0)).astype(jnp.bfloat16)
                row_sc = jnp.where(row_amax == 0, jnp.zeros_like(row_sc), row_sc)
                inv_sc = jnp.where(
                    row_amax == 0,
                    jnp.zeros_like(row_amax),
                    jnp.float32(127.0) / jnp.maximum(row_amax, jnp.float32(1e-12)),
                ).astype(jnp.bfloat16)

                if pack_sc_in_i8:
                    sc_u16 = jax.lax.bitcast_convert_type(row_sc, jnp.uint16).astype(
                        jnp.int32
                    )
                    lo_i8 = (sc_u16 & jnp.int32(0xFF)).astype(jnp.int8)
                    hi_i8 = jax.lax.shift_right_logical(sc_u16, 8).astype(jnp.int8)
                    lane = jax.lax.broadcasted_iota(jnp.int32, (sub_m, LANE), 1)
                    out_i8_ref[r0:r1, he_dim : he_dim + LANE] = jnp.where(
                        lane < 64,
                        jnp.broadcast_to(lo_i8, (sub_m, LANE)),
                        jnp.broadcast_to(hi_i8, (sub_m, LANE)),
                    )
                else:
                    out_sc_ref[r0:r1, :] = jnp.broadcast_to(row_sc, (sub_m, LANE))

                for s in range(num_n):
                    s_col0 = s * bn
                    for ns in range(bn // sub_n):
                        cn0, cn1 = ns * sub_n, (ns + 1) * sub_n
                        out_i8_ref[r0:r1, s_col0 + cn0 : s_col0 + cn1] = jnp.rint(
                            u_scratch_ref[s, r0:r1, cn0:cn1] * inv_sc
                        ).astype(jnp.int8)

    if envs.SGLANG_TPU_MUSE_KERNEL_B2_SINGLE_WRITE.get():
        def _b2_fp8_1d_kernel(*refs):
            if pack_sc_in_i8:
                (
                    x_fp8_ref,
                    x_sc_ref,
                    w_hbm_ref,
                    vecs_ref,
                    out_i8_ref,
                    u_scratch_ref,
                    sq_scratch_ref,
                    w_buf_ref,
                    w_sem_ref,
                ) = refs
                out_sc_ref = None
            else:
                (
                    x_fp8_ref,
                    x_sc_ref,
                    w_hbm_ref,
                    vecs_ref,
                    out_i8_ref,
                    out_sc_ref,
                    u_scratch_ref,
                    sq_scratch_ref,
                    w_buf_ref,
                    w_sem_ref,
                ) = refs

            for _pf in range(min(2, num_n)):
                pltpu.make_async_copy(
                    src_ref=w_hbm_ref.at[:, pl.ds(_pf * bn, bn)],
                    dst_ref=w_buf_ref.at[_pf],
                    sem=w_sem_ref.at[_pf],
                ).start()

            sq_scratch_ref[:, :] = jnp.zeros((m_tile, LANE), dtype=jnp.float32)

            for n_idx in range(num_n):
                slot = n_idx % 2
                pltpu.make_async_copy(
                    src_ref=w_hbm_ref.at[:, pl.ds(n_idx * bn, bn)],
                    dst_ref=w_buf_ref.at[slot],
                    sem=w_sem_ref.at[slot],
                ).wait()
                for rb in range(m_tile // sub_m):
                    r0, r1 = rb * sub_m, (rb + 1) * sub_m
                    row_sc_x = x_sc_ref[r0:r1, 0:1]
                    sq_acc = sq_scratch_ref[r0:r1, :]
                    for ns in range(bn // sub_n):
                        cn0, cn1 = ns * sub_n, (ns + 1) * sub_n
                        acc = jnp.dot(
                            x_fp8_ref[r0:r1, :],
                            w_buf_ref[slot, :, cn0:cn1],
                            preferred_element_type=jnp.float32,
                        )
                        w_sc = vecs_ref[n_idx, 0:1, cn0:cn1]
                        u_bf16 = (acc * (row_sc_x * w_sc)).astype(jnp.bfloat16)
                        u_scratch_ref[n_idx, r0:r1, cn0:cn1] = u_bf16
                        u_f32 = u_bf16.astype(jnp.float32)
                        sq_acc = sq_acc + vpu_tree_sum_128(u_f32 * u_f32)
                    sq_scratch_ref[r0:r1, :] = sq_acc
                if n_idx + 2 < num_n:
                    n_nxt = n_idx + 2
                    pltpu.make_async_copy(
                        src_ref=w_hbm_ref.at[:, pl.ds(n_nxt * bn, bn)],
                        dst_ref=w_buf_ref.at[slot],
                        sem=w_sem_ref.at[slot],
                    ).start()

            for rb in range(m_tile // sub_m):
                r0, r1 = rb * sub_m, (rb + 1) * sub_m
                sq_row = jnp.sum(sq_scratch_ref[r0:r1, :], axis=1, keepdims=True)
                inv_rms = jax.lax.rsqrt(
                    sq_row * jnp.float32(inv_he) + jnp.float32(rms_eps)
                )
                amax_128 = jnp.zeros((sub_m, LANE), dtype=jnp.float32)
                for s in range(num_n):
                    for ns in range(bn // sub_n):
                        cn0, cn1 = ns * sub_n, (ns + 1) * sub_n
                        u_f32 = u_scratch_ref[s, r0:r1, cn0:cn1].astype(jnp.float32)
                        gain_s = vecs_ref[s, 1:2, cn0:cn1]
                        x_norm_bf16 = (u_f32 * inv_rms * gain_s).astype(jnp.bfloat16)
                        u_scratch_ref[s, r0:r1, cn0:cn1] = x_norm_bf16
                        amax_128 = jnp.maximum(
                            amax_128,
                            vpu_tree_max_128(jnp.abs(x_norm_bf16.astype(jnp.float32))),
                        )
                row_amax = jnp.max(amax_128, axis=1, keepdims=True)
                row_sc = (row_amax * jnp.float32(1.0 / 127.0)).astype(jnp.bfloat16)
                row_sc = jnp.where(row_amax == 0, jnp.zeros_like(row_sc), row_sc)
                inv_sc = jnp.where(
                    row_amax == 0,
                    jnp.zeros_like(row_amax),
                    jnp.float32(127.0) / jnp.maximum(row_amax, jnp.float32(1e-12)),
                ).astype(jnp.bfloat16)
                if pack_sc_in_i8:
                    sc_u16 = jax.lax.bitcast_convert_type(row_sc, jnp.uint16).astype(
                        jnp.int32
                    )
                    lo_i8 = (sc_u16 & jnp.int32(0xFF)).astype(jnp.int8)
                    hi_i8 = jax.lax.shift_right_logical(sc_u16, 8).astype(jnp.int8)
                    lane = jax.lax.broadcasted_iota(jnp.int32, (sub_m, LANE), 1)
                    out_i8_ref[r0:r1, he_dim : he_dim + LANE] = jnp.where(
                        lane < 64,
                        jnp.broadcast_to(lo_i8, (sub_m, LANE)),
                        jnp.broadcast_to(hi_i8, (sub_m, LANE)),
                    )
                else:
                    out_sc_ref[r0:r1, :] = jnp.broadcast_to(row_sc, (sub_m, LANE))
                for s in range(num_n):
                    s_col0 = s * bn
                    for ns in range(bn // sub_n):
                        cn0, cn1 = ns * sub_n, (ns + 1) * sub_n
                        out_i8_ref[r0:r1, s_col0 + cn0 : s_col0 + cn1] = jnp.rint(
                            u_scratch_ref[s, r0:r1, cn0:cn1] * inv_sc
                        ).astype(jnp.int8)

        fp8_1d_in_specs = [
            pl.BlockSpec(
                (m_tile, h_dim), lambda m, m_off=m_offset: (m + m_off, 0)
            ),
            pl.BlockSpec(
                (m_tile, LANE), lambda m, m_off=m_offset: (m + m_off, 0)
            ),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec((num_n, 8, bn), lambda m: (0, 0, 0)),
        ]
        fp8_1d_scratch = [
            pltpu.VMEM((num_n, m_tile, bn), jnp.bfloat16),
            pltpu.VMEM((m_tile, LANE), jnp.float32),
            pltpu.VMEM((2, h_dim, bn), jnp.float8_e4m3fn),
            pltpu.SemaphoreType.DMA((2,)),
        ]
        if pack_sc_in_i8:
            x_moe_i8 = pl.pallas_call(
                _b2_fp8_1d_kernel,
                out_shape=jax.ShapeDtypeStruct((out_rows, out_cols), jnp.int8),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=0,
                    grid=(num_m,),
                    in_specs=fp8_1d_in_specs,
                    out_specs=pl.BlockSpec((m_tile, out_cols), lambda m: (m, 0)),
                    scratch_shapes=fp8_1d_scratch,
                ),
                compiler_params=pltpu.CompilerParams(
                    dimension_semantics=("parallel",),
                    disable_bounds_checks=True,
                    vmem_limit_bytes=60 * 1024 * 1024,
                ),
                name=f"pallas_b2_fp8_wpool_nstream_1w{psc_sfx}_m{m_tile}_bn{bn}{f256_sfx}",
            )(router_in_fp8, router_in_sc_pad, wpool_fp8, vecs_3d)
            return x_moe_i8, None

        x_moe_i8, x_moe_sc_pad = pl.pallas_call(
            _b2_fp8_1d_kernel,
            out_shape=(
                jax.ShapeDtypeStruct((out_rows, out_cols), jnp.int8),
                jax.ShapeDtypeStruct((out_rows, LANE), jnp.bfloat16),
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(num_m,),
                in_specs=fp8_1d_in_specs,
                out_specs=[
                    pl.BlockSpec((m_tile, out_cols), lambda m: (m, 0)),
                    pl.BlockSpec((m_tile, LANE), lambda m: (m, 0)),
                ],
                scratch_shapes=fp8_1d_scratch,
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel",),
                disable_bounds_checks=True,
                vmem_limit_bytes=60 * 1024 * 1024,
            ),
            name=f"pallas_b2_fp8_wpool_nstream_1w_m{m_tile}_bn{bn}{f256_sfx}",
        )(router_in_fp8, router_in_sc_pad, wpool_fp8, vecs_3d)
        return x_moe_i8, x_moe_sc_pad[:, 0]

    fp8_2d_in_specs = [
        pl.BlockSpec(
            (m_tile, h_dim), lambda m, n, m_off=m_offset: (m + m_off, 0)
        ),
        pl.BlockSpec(
            (m_tile, LANE), lambda m, n, m_off=m_offset: (m + m_off, 0)
        ),
        pl.BlockSpec((h_dim, bn), lambda m, n: (0, n)),
        pl.BlockSpec((num_n, 8, bn), lambda m, n: (0, 0, 0)),
    ]
    fp8_2d_scratch = [
        pltpu.VMEM((num_n, m_tile, bn), jnp.bfloat16),
        pltpu.VMEM((m_tile, LANE), jnp.float32),
    ]
    if pack_sc_in_i8:
        x_moe_i8 = pl.pallas_call(
            _b2_fp8_nstream_kernel,
            out_shape=jax.ShapeDtypeStruct((out_rows, out_cols), jnp.int8),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(num_m, num_n),
                in_specs=fp8_2d_in_specs,
                out_specs=pl.BlockSpec((m_tile, out_cols), lambda m, n: (m, 0)),
                scratch_shapes=fp8_2d_scratch,
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "arbitrary"),
                disable_bounds_checks=True,
                vmem_limit_bytes=60 * 1024 * 1024,
            ),
            name=f"pallas_b2_fp8_wpool_nstream{psc_sfx}_m{m_tile}_bn{bn}{f256_sfx}",
        )(router_in_fp8, router_in_sc_pad, wpool_fp8, vecs_3d)
        return x_moe_i8, None

    x_moe_i8, x_moe_sc_pad = pl.pallas_call(
        _b2_fp8_nstream_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((out_rows, out_cols), jnp.int8),
            jax.ShapeDtypeStruct((out_rows, LANE), jnp.bfloat16),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(num_m, num_n),
            in_specs=fp8_2d_in_specs,
            out_specs=[
                pl.BlockSpec((m_tile, out_cols), lambda m, n: (m, 0)),
                pl.BlockSpec((m_tile, LANE), lambda m, n: (m, 0)),
            ],
            scratch_shapes=fp8_2d_scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            disable_bounds_checks=True,
            vmem_limit_bytes=60 * 1024 * 1024,
        ),
        name=f"pallas_b2_fp8_wpool_nstream_m{m_tile}_bn{bn}{f256_sfx}",
    )(router_in_fp8, router_in_sc_pad, wpool_fp8, vecs_3d)

    return x_moe_i8, x_moe_sc_pad[:, 0]


def _select_dequant_row_tile(
    rows: int,
    max_tile: int = 512,
    cands: tuple[int, ...] = (512, 256, 128),
    *,
    bytes_per_row: int = 0,
    max_vmem_bytes: int = 52 * 1024 * 1024,
) -> int:
    """Pick the largest 128-aligned row tile <= max_tile dividing rows within VMEM budget."""
    for cand in cands:
        if (
            cand <= max_tile
            and cand <= rows
            and rows % cand == 0
            and (
                bytes_per_row <= 0
                or cand <= 512
                or cand * bytes_per_row <= max_vmem_bytes
            )
        ):
            return cand
    if (
        bytes_per_row > 0
        and rows > 512
        and rows * bytes_per_row > max_vmem_bytes
        and rows % 64 == 0
    ):
        return 64
    return rows


def dequant_half0_new_buffer(
    ag_i8_3d: jax.Array,
    ag_sc_2d: jax.Array,
) -> jax.Array:
    """Half 0 of `fused_moe._dequant_into_half` into a new `bf16[ep, 2, half_tok, hidden]`.

    Same math as `dequant_into_half_fast_0`, but it allocates the output instead of aliasing
    an `empty` input, which XLA materializes and copies. Half 1 rows stay unwritten.
    Row-tiled by `row_tile <= 512` so VMEM stays <= 16 MiB at T=16k..64k.
    """
    ep_sz, half_tok, hidden_sz = ag_i8_3d.shape
    row_tile = _select_dequant_row_tile(half_tok, 512)
    num_rt = half_tok // row_tile

    def _k0(i8_ref, sc_ref, dst_out_ref):
        r = pl.program_id(0)
        mask_r = jax.lax.broadcasted_iota(jnp.int32, (ep_sz, 128), 0) == r
        for t_blk in range(row_tile // 128):
            r0, r1 = t_blk * 128, (t_blk + 1) * 128
            sc_1x128 = jnp.sum(
                jnp.where(mask_r, sc_ref[:, r0:r1].astype(jnp.float32), 0.0),
                axis=0,
                keepdims=True,
            ).astype(jnp.bfloat16)
            sc_128x1 = jnp.swapaxes(jnp.broadcast_to(sc_1x128, (128, 128)), 0, 1)[:, :1]
            for c_blk in range(hidden_sz // 1024):
                c0, c1 = c_blk * 1024, (c_blk + 1) * 1024
                dst_out_ref[0, 0, r0:r1, c0:c1] = (
                    i8_ref[0, r0:r1, c0:c1].astype(jnp.bfloat16) * sc_128x1
                )

    return pl.pallas_call(
        _k0,
        out_shape=jax.ShapeDtypeStruct((ep_sz, 2, half_tok, hidden_sz), jnp.bfloat16),
        grid=(ep_sz, num_rt),
        in_specs=[
            pl.BlockSpec((1, row_tile, hidden_sz), lambda r, rt: (r, rt, 0)),
            pl.BlockSpec((ep_sz, row_tile), lambda r, rt: (0, rt)),
        ],
        out_specs=pl.BlockSpec((1, 1, row_tile, hidden_sz), lambda r, rt: (r, 0, rt, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            disable_bounds_checks=True,
            vmem_limit_bytes=32 * 1024 * 1024,
        ),
        name="dequant_half0_new_buffer",
    )(ag_i8_3d, ag_sc_2d)


def dequant_half_gmm_layout(
    ag_i8_3d: jax.Array,
    ag_sc_2d: jax.Array | None = None,
    buf_5d: jax.Array | None = None,
    *,
    zero_spill_256: bool = False,
) -> jax.Array:
    """`dequant_half0_new_buffer` math into GMM's input layout `bf16[ep, 2, half_tok, hidden // 128, 128]`.

    With `buf_5d=None` it allocates the buffer and writes half 0; otherwise it writes half 1 into `buf_5d`
    in place. Merging the major dims then gives `[tok, hidden // 128, 128]` with no XLA relayout copy.
    When `ag_sc_2d=None`, unpacks exact 16-bit bf16 scales from columns `[hidden:hidden+128]` of `ag_i8_3d`.
    Row-tiled up to `row_tile <= 2048` (`t_step=256` for `row_tile >= 1024`) when
    `ag_sc_2d=None`, and `row_tile <= 512` (`t_step=128`) otherwise.
    """
    ep_sz, half_tok, raw_cols = ag_i8_3d.shape
    packed_sc = ag_sc_2d is None
    hidden_sz = (raw_cols - LANE) if packed_sc else raw_cols
    half_idx = 0 if buf_5d is None else 1
    col_step = 256 if (zero_spill_256 or hidden_sz % 1024 != 0) else 1024
    blocks_per_step = col_step // 128
    row_tile = (
        _select_dequant_single_row_tile(half_tok, raw_cols, hidden_sz)
        if packed_sc
        else _select_dequant_row_tile(half_tok, 512)
    )
    num_rt = half_tok // row_tile
    t_step = (
        256
        if (packed_sc and row_tile >= 1024 and row_tile % 256 == 0)
        else (128 if row_tile >= 128 and row_tile % 128 == 0 else row_tile)
    )
    vmem_limit = (
        56 * 1024 * 1024
        if (packed_sc and row_tile >= 768)
        else 32 * 1024 * 1024
    )

    def _k(*refs):
        if packed_sc:
            i8_ref, dst_out_ref = refs[-2:]
            sc_ref = None
        else:
            i8_ref, sc_ref, dst_out_ref = refs[-3:]
            r = pl.program_id(0)
            mask_r = jax.lax.broadcasted_iota(jnp.int32, (ep_sz, t_step), 0) == r
        for t_blk in range(row_tile // t_step):
            r0, r1 = t_blk * t_step, (t_blk + 1) * t_step
            if packed_sc:
                ps = i8_ref[0, r0:r1, hidden_sz : hidden_sz + LANE]
                lo_u16 = ps[:, 0:1].astype(jnp.int32) & jnp.int32(0xFF)
                hi_u16 = (ps[:, 64:65].astype(jnp.int32) & jnp.int32(0xFF)) << 8
                sc_tx1 = jax.lax.bitcast_convert_type(
                    (lo_u16 | hi_u16).astype(jnp.uint16), jnp.bfloat16
                )
            else:
                sc_1xt = jnp.sum(
                    jnp.where(mask_r, sc_ref[:, r0:r1].astype(jnp.float32), 0.0),
                    axis=0,
                    keepdims=True,
                ).astype(jnp.bfloat16)
                sc_tx1 = jnp.swapaxes(jnp.broadcast_to(sc_1xt, (128, t_step)), 0, 1)[
                    :, :1
                ]
            for c_blk in range(hidden_sz // col_step):
                c0, c1 = c_blk * col_step, (c_blk + 1) * col_step
                val = i8_ref[0, r0:r1, c0:c1].astype(jnp.bfloat16) * sc_tx1
                dst_out_ref[0, 0, r0:r1, c0 // 128 : c1 // 128, :] = val.reshape(
                    t_step, blocks_per_step, 128
                )

    in_specs = [pl.BlockSpec((1, row_tile, raw_cols), lambda r, rt: (r, rt, 0))]
    args: tuple[jax.Array, ...] = (ag_i8_3d,)
    if not packed_sc:
        assert ag_sc_2d is not None
        in_specs.append(pl.BlockSpec((ep_sz, row_tile), lambda r, rt: (0, rt)))
        args = args + (ag_sc_2d,)
    if buf_5d is not None:  # aliased, never read: half 0 is already there
        in_specs = [pl.BlockSpec(memory_space=pltpu.HBM)] + in_specs
        args = (buf_5d,) + args
    suffix = ("_psc" if packed_sc else "") + ("_zs256" if zero_spill_256 else "")
    return pl.pallas_call(
        _k,
        out_shape=jax.ShapeDtypeStruct(
            (ep_sz, 2, half_tok, hidden_sz // 128, 128), jnp.bfloat16
        ),
        grid=(ep_sz, num_rt),
        in_specs=in_specs,
        out_specs=pl.BlockSpec(
            (1, 1, row_tile, hidden_sz // 128, 128),
            lambda r, rt: (r, half_idx, rt, 0, 0),
        ),
        input_output_aliases={} if buf_5d is None else {0: 0},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            disable_bounds_checks=True,
            vmem_limit_bytes=vmem_limit,
        ),
        name=f"dequant_half{half_idx}_gmm_layout{suffix}",
    )(*args)


def dequant_chunk_gmm_layout(
    ag_i8_3d: jax.Array,
    buf_4d: jax.Array | None = None,
    *,
    row_offset: int = 0,
    total_tok: int | None = None,
    zero_spill_256: bool = False,
) -> jax.Array:
    """Dequantize one packed-scale chunk `(ep, ck, he + 128)` into `bf16[ep, total_tok, he // 128, 128]`."""
    ep_sz, ck_tok, raw_cols = ag_i8_3d.shape
    hidden_sz = raw_cols - LANE
    eff_total = ck_tok if total_tok is None else int(total_tok)
    if row_offset < 0 or row_offset + ck_tok > eff_total:
        raise ValueError(
            f"row_offset={row_offset}, ck_tok={ck_tok} out of bounds for total_tok={eff_total}"
        )
    col_step = (
        256
        if zero_spill_256
        else (1024 if hidden_sz % 1024 == 0 else hidden_sz)
    )
    blocks_per_step = col_step // 128
    align_rows = math.gcd(ck_tok, row_offset) if row_offset else ck_tok
    bytes_per_row = 2 * (raw_cols + 2 * hidden_sz)
    row_tile = _select_dequant_row_tile(
        align_rows,
        2048,
        cands=(2048, 1536, 1024, 768, 512, 384, 256, 128),
        bytes_per_row=bytes_per_row,
    )
    num_rt = ck_tok // row_tile
    rt_offset = row_offset // row_tile
    t_step = (
        256
        if (row_tile >= 768 and row_tile % 256 == 0)
        else (128 if (row_tile >= 128 and row_tile % 128 == 0) else row_tile)
    )

    def _k(*refs):
        i8_ref, dst_out_ref = refs[-2:]
        for t_blk in range(row_tile // t_step):
            r0, r1 = t_blk * t_step, (t_blk + 1) * t_step
            ps = i8_ref[0, r0:r1, hidden_sz : hidden_sz + LANE]
            lo_u16 = ps[:, 0:1].astype(jnp.int32) & jnp.int32(0xFF)
            hi_u16 = (ps[:, 64:65].astype(jnp.int32) & jnp.int32(0xFF)) << 8
            sc_128x1 = jax.lax.bitcast_convert_type(
                (lo_u16 | hi_u16).astype(jnp.uint16), jnp.bfloat16
            )
            for c_blk in range(hidden_sz // col_step):
                c0, c1 = c_blk * col_step, (c_blk + 1) * col_step
                val = i8_ref[0, r0:r1, c0:c1].astype(jnp.bfloat16) * sc_128x1
                dst_out_ref[0, r0:r1, c0 // 128 : c1 // 128, :] = val.reshape(
                    t_step, blocks_per_step, 128
                )

    in_specs = [pl.BlockSpec((1, row_tile, raw_cols), lambda r, rt: (r, rt, 0))]
    args: tuple[jax.Array, ...] = (ag_i8_3d,)
    if buf_4d is not None:
        in_specs = [pl.BlockSpec(memory_space=pltpu.HBM)] + in_specs
        args = (buf_4d,) + args
    suffix = "_zs256" if zero_spill_256 else ""
    return pl.pallas_call(
        _k,
        out_shape=jax.ShapeDtypeStruct(
            (ep_sz, eff_total, hidden_sz // 128, 128), jnp.bfloat16
        ),
        grid=(ep_sz, num_rt),
        in_specs=in_specs,
        out_specs=pl.BlockSpec(
            (1, row_tile, hidden_sz // 128, 128),
            lambda r, rt: (r, rt_offset + rt, 0, 0),
        ),
        input_output_aliases={} if buf_4d is None else {0: 0},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            disable_bounds_checks=True,
            vmem_limit_bytes=(56 * 1024 * 1024 if row_tile >= 768 else 32 * 1024 * 1024),
        ),
        name=f"dequant_chunk_gmm_layout_psc{suffix}",
    )(*args)


def dequant_both_halves_gmm_layout(
    ag_i8_0: jax.Array,
    ag_sc_0: jax.Array | None,
    ag_i8_1: jax.Array,
    ag_sc_1: jax.Array | None,
) -> jax.Array:
    """Single-pass Pallas dequant of both halves directly into `bf16[ep, 2, half_tok, hidden // 128, 128]`.

    Row-tiled over `(ep_sz, 2, half_tok // row_tile)` (`row_tile <= 1536` for packed-scale
    `hidden <= 4096` with `vmem_limit_bytes` scaled to 56/60 MiB for `row_tile >= 768/1536`).
    """
    ep_sz, half_tok, raw_cols = ag_i8_0.shape
    packed_sc = ag_sc_0 is None
    hidden_sz = (raw_cols - LANE) if packed_sc else raw_cols
    if packed_sc and hidden_sz <= 4096:
        max_rt = 1536
        cands: tuple[int, ...] = (1536, 1024, 768, 512, 256, 128)
    else:
        max_rt = 512 if hidden_sz <= 4096 else 256
        cands = (512, 256, 128)
    row_tile = _select_dequant_row_tile(half_tok, max_rt, cands=cands)
    num_rt = half_tok // row_tile
    t_step = (
        256
        if (row_tile >= 256 and row_tile % 256 == 0)
        else (128 if (row_tile >= 128 and row_tile % 128 == 0) else row_tile)
    )
    col_step = (
        1024
        if hidden_sz % 1024 == 0
        else (256 if hidden_sz % 256 == 0 else hidden_sz)
    )
    blocks_per_step = col_step // 128

    def _k_both(*refs):
        h = pl.program_id(1)
        if packed_sc:
            i8_0_ref, i8_1_ref, dst_out_ref = refs
            sc_0_ref = sc_1_ref = None
            mask_r = None
        else:
            i8_0_ref, sc_0_ref, i8_1_ref, sc_1_ref, dst_out_ref = refs
            r = pl.program_id(0)
            mask_r = jax.lax.broadcasted_iota(jnp.int32, (ep_sz, t_step), 0) == r

        def _deq_half(i8_ref, sc_ref):
            for t_blk in range(row_tile // t_step):
                r0, r1 = t_blk * t_step, (t_blk + 1) * t_step
                if packed_sc:
                    ps = i8_ref[0, r0:r1, hidden_sz : hidden_sz + LANE]
                    lo_u16 = ps[:, 0:1].astype(jnp.int32) & jnp.int32(0xFF)
                    hi_u16 = (ps[:, 64:65].astype(jnp.int32) & jnp.int32(0xFF)) << 8
                    sc_t = jax.lax.bitcast_convert_type(
                        (lo_u16 | hi_u16).astype(jnp.uint16), jnp.bfloat16
                    )
                else:
                    sc_1x_t = jnp.sum(
                        jnp.where(mask_r, sc_ref[:, r0:r1].astype(jnp.float32), 0.0),
                        axis=0,
                        keepdims=True,
                    ).astype(jnp.bfloat16)
                    sc_t = jnp.swapaxes(
                        jnp.broadcast_to(sc_1x_t, (128, t_step)), 0, 1
                    )[:, :1]
                for c_blk in range(hidden_sz // col_step):
                    c0, c1 = c_blk * col_step, (c_blk + 1) * col_step
                    val = i8_ref[0, r0:r1, c0:c1].astype(jnp.bfloat16) * sc_t
                    dst_out_ref[0, 0, r0:r1, c0 // 128 : c1 // 128, :] = (
                        val.reshape(t_step, blocks_per_step, 128)
                    )

        @pl.when(h == 0)
        def _h0():
            _deq_half(i8_0_ref, sc_0_ref)

        @pl.when(h == 1)
        def _h1():
            _deq_half(i8_1_ref, sc_1_ref)

    if packed_sc:
        in_specs = [
            pl.BlockSpec((1, row_tile, raw_cols), lambda r, h, rt: (r, rt, 0)),
            pl.BlockSpec((1, row_tile, raw_cols), lambda r, h, rt: (r, rt, 0)),
        ]
        args: tuple[jax.Array, ...] = (ag_i8_0, ag_i8_1)
    else:
        assert ag_sc_0 is not None and ag_sc_1 is not None
        in_specs = [
            pl.BlockSpec((1, row_tile, raw_cols), lambda r, h, rt: (r, rt, 0)),
            pl.BlockSpec((ep_sz, row_tile), lambda r, h, rt: (0, rt)),
            pl.BlockSpec((1, row_tile, raw_cols), lambda r, h, rt: (r, rt, 0)),
            pl.BlockSpec((ep_sz, row_tile), lambda r, h, rt: (0, rt)),
        ]
        args = (ag_i8_0, ag_sc_0, ag_i8_1, ag_sc_1)

    vmem_mb = (
        60
        if (packed_sc and row_tile >= 1536)
        else (56 if (packed_sc and row_tile >= 768) else 32)
    )
    return pl.pallas_call(
        _k_both,
        out_shape=jax.ShapeDtypeStruct(
            (ep_sz, 2, half_tok, hidden_sz // 128, 128), jnp.bfloat16
        ),
        grid=(ep_sz, 2, num_rt),
        in_specs=in_specs,
        out_specs=pl.BlockSpec(
            (1, 1, row_tile, hidden_sz // 128, 128), lambda r, h, rt: (r, h, rt, 0, 0)
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
            disable_bounds_checks=True,
            vmem_limit_bytes=vmem_mb * 1024 * 1024,
        ),
        name="dequant_both_halves_gmm_layout" + ("_psc" if packed_sc else ""),
    )(*args)


def _select_dequant_single_row_tile(
    rows: int,
    raw_cols: int,
    hidden_sz: int,
    max_vmem_bytes: int = 52 * 1024 * 1024,
) -> int:
    """Pick the largest 128-aligned row tile <= 2048 dividing rows within VMEM budget."""
    bytes_per_row = 2 * (raw_cols + 2 * hidden_sz)
    for cand in (2048, 1536, 1024, 768, 512, 256, 128):
        if (
            cand <= rows
            and rows % cand == 0
            and cand * bytes_per_row <= max_vmem_bytes
        ):
            return cand
    return rows


def dequant_single_gmm_layout(
    ag_i8_3d: jax.Array,
) -> jax.Array:
    """Single-pass packed-bf16-scale dequant of `int8[ep, t_local, 4224]` -> `bf16[ep, t_local, 32, 128]`.

    Flattens `(ep_sz, t_local)` into contiguous rows and selects the largest
    128-aligned `row_tile <= 2048` fitting within VMEM (`t_step=256` for
    `row_tile >= 1024`, `c_step=1024` when divisible, else `256`).
    """
    ep_sz, t_loc, raw_cols = ag_i8_3d.shape
    hidden_sz = raw_cols - LANE
    total_rows = ep_sz * t_loc
    row_tile = _select_dequant_single_row_tile(total_rows, raw_cols, hidden_sz)
    num_rt = total_rows // row_tile
    c_step = 1024 if hidden_sz % 1024 == 0 else 256
    t_step = (
        256
        if row_tile >= 1024 and row_tile % 256 == 0
        else (128 if row_tile >= 128 and row_tile % 128 == 0 else row_tile)
    )
    vmem_limit = 56 * 1024 * 1024 if row_tile >= 1024 else 32 * 1024 * 1024
    ag_2d = ag_i8_3d.reshape(total_rows, raw_cols)

    def _k_single(i8_ref, dst_out_ref):
        for t_blk in range(row_tile // t_step):
            r0, r1 = t_blk * t_step, (t_blk + 1) * t_step
            ps = i8_ref[r0:r1, hidden_sz : hidden_sz + LANE]
            lo_u16 = ps[:, 0:1].astype(jnp.int32) & jnp.int32(0xFF)
            hi_u16 = (ps[:, 64:65].astype(jnp.int32) & jnp.int32(0xFF)) << 8
            sc_t = jax.lax.bitcast_convert_type(
                (lo_u16 | hi_u16).astype(jnp.uint16), jnp.bfloat16
            )
            for c_blk in range(hidden_sz // c_step):
                c0, c1 = c_blk * c_step, (c_blk + 1) * c_step
                val = i8_ref[r0:r1, c0:c1].astype(jnp.bfloat16) * sc_t
                dst_out_ref[r0:r1, c0 // 128 : c1 // 128, :] = val.reshape(
                    t_step, c_step // 128, 128
                )

    return pl.pallas_call(
        _k_single,
        out_shape=jax.ShapeDtypeStruct(
            (total_rows, hidden_sz // 128, 128), jnp.bfloat16
        ),
        grid=(num_rt,),
        in_specs=[pl.BlockSpec((row_tile, raw_cols), lambda rt: (rt, 0))],
        out_specs=pl.BlockSpec(
            (row_tile, hidden_sz // 128, 128), lambda rt: (rt, 0, 0)
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            disable_bounds_checks=True,
            vmem_limit_bytes=vmem_limit,
        ),
        name="dequant_single_gmm_layout_psc",
    )(ag_2d).reshape(ep_sz, t_loc, hidden_sz // 128, 128)


def dequant_into_half_packed_1way(
    buf_4d: jax.Array,
    ag_i8_packed_3d: jax.Array,
    *,
    half_idx: int,
) -> jax.Array:
    """1-way write-only Pallas dequant consuming packed `ag_i8_packed_3d: int8[ep_sz, half_tok, 4224]`.

    Unpacks Hi+Lo E4M3 scale bytes from columns `[4096:4224]` directly in VREGs without any
    separate `ag_sc_2d` input or `mask_r` reduction.
    """
    ep_sz, _, half_tok, hidden_sz = buf_4d.shape
    packed_cols = ag_i8_packed_3d.shape[-1]
    assert packed_cols == hidden_sz + LANE

    def _k_packed(dst_in_ref, i8_ref, dst_out_ref, vmem_out_ref, dma_sem):
        del dst_in_ref
        r = pl.program_id(0)
        slot = r % 2

        @pl.when(r >= 2)
        def _wait_prev():
            r_prev = r - 2
            pltpu.make_async_copy(
                vmem_out_ref.at[slot],
                dst_out_ref.at[
                    pl.ds(r_prev, 1),
                    pl.ds(half_idx, 1),
                    pl.ds(0, half_tok),
                    pl.ds(0, hidden_sz),
                ],
                dma_sem.at[slot],
            ).wait()

        for t_blk in range(half_tok // 128):
            r0, r1 = t_blk * 128, (t_blk + 1) * 128
            ps = i8_ref[0, r0:r1, hidden_sz : hidden_sz + LANE]
            lo_u16 = ps[:, 0:1].astype(jnp.int32) & jnp.int32(0xFF)
            hi_u16 = (ps[:, 64:65].astype(jnp.int32) & jnp.int32(0xFF)) << 8
            sc_128x1 = jax.lax.bitcast_convert_type(
                (lo_u16 | hi_u16).astype(jnp.uint16), jnp.bfloat16
            )
            for c_blk in range(hidden_sz // 1024):
                c0, c1 = c_blk * 1024, (c_blk + 1) * 1024
                vmem_out_ref[slot, 0, 0, r0:r1, c0:c1] = (
                    i8_ref[0, r0:r1, c0:c1].astype(jnp.bfloat16) * sc_128x1
                )

        pltpu.make_async_copy(
            vmem_out_ref.at[slot],
            dst_out_ref.at[
                pl.ds(r, 1),
                pl.ds(half_idx, 1),
                pl.ds(0, half_tok),
                pl.ds(0, hidden_sz),
            ],
            dma_sem.at[slot],
        ).start()

        @pl.when(r == ep_sz - 1)
        def _wait_last():
            for s in range(2):
                r_s = (ep_sz - 2) + s
                slot_s = r_s % 2
                pltpu.make_async_copy(
                    vmem_out_ref.at[slot_s],
                    dst_out_ref.at[
                        pl.ds(r_s, 1),
                        pl.ds(half_idx, 1),
                        pl.ds(0, half_tok),
                        pl.ds(0, hidden_sz),
                    ],
                    dma_sem.at[slot_s],
                ).wait()

    return pl.pallas_call(
        _k_packed,
        out_shape=jax.ShapeDtypeStruct(buf_4d.shape, jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(ep_sz,),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec((1, half_tok, packed_cols), lambda r: (r, 0, 0)),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((2, 1, 1, half_tok, hidden_sz), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        input_output_aliases={0: 0},
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            vmem_limit_bytes=62 * 1024 * 1024,
        ),
        name=f"dequant_into_half_packed_1way_{half_idx}",
    )(buf_4d, ag_i8_packed_3d)


def pallas_wpool_prenorm_int8_quant_fp8_rowtile(
    router_in_fp8: jax.Array,
    router_in_sc_pad: jax.Array,
    wpool_fp8: jax.Array,
    wpool_scale: jax.Array,
    pre_expert_norm_w: jax.Array,
    *,
    bm: int = 512,
    rms_eps: float = 1e-5,
) -> tuple[jax.Array, jax.Array]:
    """Wave 2 Native FP8xFP8 (vmatmul.e4m3) Layout B2-RowTile (1D grid, weight-resident 32 MiB)."""
    t_rows, h_dim = router_in_fp8.shape
    w_k, he_dim = wpool_fp8.shape
    assert h_dim == w_k == 8192 and he_dim == 4096
    bm_eff = min(bm, t_rows)
    assert t_rows % bm_eff == 0 and bm_eff % LANE == 0

    vecs_8x4096 = prepare_b2_static_inputs(wpool_scale, pre_expert_norm_w)
    num_steps = t_rows // bm_eff
    sub_m = LANE
    inv_he = 1.0 / float(he_dim)

    def _b2_fp8_rowtile_kernel(
        x_fp8_ref,
        x_sc_ref,
        w_fp8_ref,
        vecs_ref,
        out_i8_ref,
        out_sc_ref,
        u_scratch_ref,
    ):
        for rb in range(bm_eff // sub_m):
            r0, r1 = rb * sub_m, (rb + 1) * sub_m
            row_sc_x = x_sc_ref[r0:r1, 0:1]
            sq_128 = jnp.zeros((sub_m, LANE), dtype=jnp.float32)
            for s in range(he_dim // 1024):
                c0, c1 = s * 1024, (s + 1) * 1024
                acc = jnp.dot(
                    x_fp8_ref[r0:r1, :],
                    w_fp8_ref[:, c0:c1],
                    preferred_element_type=jnp.float32,
                )
                u_bf16 = (acc * (row_sc_x * vecs_ref[0:1, c0:c1])).astype(jnp.bfloat16)
                u_scratch_ref[r0:r1, c0:c1] = u_bf16
                u_f32 = u_bf16.astype(jnp.float32)
                sq_128 = sq_128 + vpu_tree_sum_128(u_f32 * u_f32)

            inv_rms = jax.lax.rsqrt(
                jnp.sum(sq_128, axis=1, keepdims=True) * jnp.float32(inv_he)
                + jnp.float32(rms_eps)
            )
            amax_128 = jnp.zeros((sub_m, LANE), dtype=jnp.float32)
            for s in range(he_dim // 1024):
                c0, c1 = s * 1024, (s + 1) * 1024
                u_f32 = u_scratch_ref[r0:r1, c0:c1].astype(jnp.float32)
                x_norm_bf16 = (u_f32 * inv_rms * vecs_ref[1:2, c0:c1]).astype(
                    jnp.bfloat16
                )
                u_scratch_ref[r0:r1, c0:c1] = x_norm_bf16
                amax_128 = jnp.maximum(
                    amax_128,
                    vpu_tree_max_128(jnp.abs(x_norm_bf16.astype(jnp.float32))),
                )

            row_amax = jnp.max(amax_128, axis=1, keepdims=True)
            row_sc = (row_amax * jnp.float32(1.0 / 127.0)).astype(jnp.bfloat16)
            row_sc = jnp.where(row_amax == 0, jnp.zeros_like(row_sc), row_sc)
            inv_sc = jnp.where(
                row_amax == 0,
                jnp.zeros_like(row_amax),
                jnp.float32(127.0) / jnp.maximum(row_amax, jnp.float32(1e-12)),
            ).astype(jnp.bfloat16)
            out_sc_ref[r0:r1, :] = jnp.broadcast_to(row_sc, (sub_m, LANE))
            for s in range(he_dim // 1024):
                c0, c1 = s * 1024, (s + 1) * 1024
                out_i8_ref[r0:r1, c0:c1] = jnp.rint(
                    u_scratch_ref[r0:r1, c0:c1] * inv_sc
                ).astype(jnp.int8)

    x_moe_i8, x_moe_sc_pad = pl.pallas_call(
        _b2_fp8_rowtile_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((t_rows, he_dim), jnp.int8),
            jax.ShapeDtypeStruct((t_rows, LANE), jnp.bfloat16),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(num_steps,),
            in_specs=[
                pl.BlockSpec((bm_eff, h_dim), lambda i: (i, 0)),
                pl.BlockSpec((bm_eff, LANE), lambda i: (i, 0)),
                pl.BlockSpec((h_dim, he_dim), lambda i: (0, 0)),
                pl.BlockSpec((8, he_dim), lambda i: (0, 0)),
            ],
            out_specs=[
                pl.BlockSpec((bm_eff, he_dim), lambda i: (i, 0)),
                pl.BlockSpec((bm_eff, LANE), lambda i: (i, 0)),
            ],
            scratch_shapes=[
                pltpu.VMEM((bm_eff, he_dim), jnp.bfloat16),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            vmem_limit_bytes=60 * 1024 * 1024,
        ),
        name=f"pallas_b2_fp8_wpool_rowtile_bm{bm_eff}",
    )(router_in_fp8, router_in_sc_pad, wpool_fp8, vecs_8x4096)

    return x_moe_i8, x_moe_sc_pad[:, 0]


def resolve_b2_ag_wave_schedule(num_steps: int, ep_size: int) -> tuple[int, ...]:
    """Return tapered bm=128 step counts per in-kernel XOR1_AG wave (<=8 waves), or ().

    Tapering the final waves down to 1-2 steps (128-256 tokens) shrinks the exposed
    epilogue ICI tail by ~55-67% while hiding all leading waves behind B1+B2 compute.
    """
    if ep_size == 16:
        fixed_16: dict[int, tuple[int, ...]] = {
            4: (1, 1, 1, 1),
            6: (1, 1, 1, 1, 1, 1),
            8: (1, 1, 1, 1, 1, 1, 1, 1),
            10: (2, 2, 1, 1, 1, 1, 1, 1),
            12: (2, 2, 2, 2, 1, 1, 1, 1),
            16: (2, 2, 2, 2, 2, 2, 2, 2),
            20: (3, 3, 3, 3, 3, 2, 2, 1),
            24: (3, 3, 3, 3, 3, 3, 3, 3),
            28: (4, 4, 4, 4, 4, 3, 3, 2),
            32: (5, 4, 4, 4, 4, 4, 4, 3),
        }
        if num_steps in fixed_16:
            return fixed_16[num_steps]
        if num_steps < 6:
            return ()
        rem = num_steps - 3
        n_lead = min(4, max(1, (rem + 3) // 4))
        q, r = divmod(rem, n_lead)
        lead = tuple(q + (1 if i < r else 0) for i in range(n_lead))
        return (*lead, 2, 1)
    if ep_size == 8:
        fixed_8: dict[int, tuple[int, ...]] = {
            4: (1, 1, 1, 1),
            6: (1, 1, 1, 1, 1, 1),
            8: (1, 1, 1, 1, 1, 1, 1, 1),
            12: (2, 2, 2, 2, 1, 1, 1, 1),
            16: (3, 3, 2, 2, 2, 2, 1, 1),
            24: (6, 5, 4, 4, 2, 1, 1, 1),
            32: (7, 6, 6, 5, 4, 2, 1, 1),
        }
        if num_steps in fixed_8:
            return fixed_8[num_steps]
        if num_steps < 4:
            return ()
        rem = num_steps - 1
        n_lead = min(7, max(1, (rem + 3) // 4))
        q, r = divmod(rem, n_lead)
        lead = tuple(q + (1 if i < r else 0) for i in range(n_lead))
        return (*lead, 1)
    return ()


def resolve_b2_ag_wave_steps(num_steps: int, ep_size: int) -> int:
    """Compatibility helper returning wave count (>0) when in-kernel AG is supported."""
    return len(resolve_b2_ag_wave_schedule(num_steps, ep_size))


def _emit_inplace_xor1_wave_phases(
    out_hbm,
    inter_send_sems,
    inter_recv_sems,
    d2d_send_sems,
    d2d_recv_sems,
    *,
    axis_name: str,
    ep_size: int,
    wave_id: int,
    wave_row_start: int,
    wave_rows: int,
    n_inter_per_wave: int,
    n_d2d_per_wave: int,
    defer_waits: bool = False,
    interleave: int = 0,
):
    """Build zero-arg in-place XOR=1 torus AG phases for static wave `wave_id`.

    Assumes rank `me` has already written its local tokens directly into
    `out_hbm[me, wave_row_start : wave_row_start + wave_rows, :]` and a single
    kernel-entry barrier has synchronized all ranks' `out_hbm` allocations.
    Uses disjoint per-wave semaphore bank `wave_id` so consecutive waves cannot race
    without extra inter-wave barriers.
    """
    from jax import lax

    def _w_ds(off_i: int, len_i: int):
        return pl.ds(wave_row_start + off_i, len_i)

    def _inter(sem_i: int, owner_rank, h_sl, dst_peer):
        idx = wave_id * n_inter_per_wave + sem_i
        return pltpu.make_async_remote_copy(
            src_ref=out_hbm.at[pl.ds(owner_rank, 1), h_sl, :],
            dst_ref=out_hbm.at[pl.ds(owner_rank, 1), h_sl, :],
            send_sem=inter_send_sems.at[idx],
            recv_sem=inter_recv_sems.at[idx],
            device_id={axis_name: dst_peer},
            device_id_type=pl.DeviceIdType.MESH,
        )

    def _d2d(sem_i: int, mate, owner_rank, h_sl):
        idx = wave_id * n_d2d_per_wave + sem_i
        return pltpu.make_async_remote_copy(
            src_ref=out_hbm.at[pl.ds(owner_rank, 1), h_sl, :],
            dst_ref=out_hbm.at[pl.ds(owner_rank, 1), h_sl, :],
            send_sem=d2d_send_sems.at[idx],
            recv_sem=d2d_recv_sems.at[idx],
            device_id={axis_name: mate},
            device_id_type=pl.DeviceIdType.MESH,
        )

    if ep_size == 8:
        h = wave_rows // 2
        h0, h1 = _w_ds(0, h), _w_ds(h, h)
        w_full = _w_ds(0, wave_rows)

        def _xy_peers():
            me = lax.axis_index(axis_name).astype(jnp.int32)
            return (
                me,
                lax.bitwise_xor(me, jnp.int32(1)),
                lax.bitwise_xor(me, jnp.int32(2)),
                lax.bitwise_xor(me, jnp.int32(4)),
                lax.bitwise_xor(me, jnp.int32(6)),
            )

        def _xy_s1(me, px, py):
            return (_inter(0, me, h0, px), _inter(1, me, h1, py))

        def _xy_s2(me, px, py):
            return (
                _inter(2, me, h0, py),
                _inter(3, px, h0, py),
                _inter(4, me, h1, px),
                _inter(5, py, h1, px),
            )

        def _xy_s1_d2d(mate, px, py):
            return (_d2d(1, mate, px, h0), _d2d(2, mate, py, h1))

        def _xy_s3_d2d(mate, px, py, pxy):
            return (
                _d2d(3, mate, py, h0),
                _d2d(4, mate, pxy, h0),
                _d2d(5, mate, px, h1),
                _d2d(6, mate, pxy, h1),
            )

        def _xy_p1():
            me, mate, px, py, _ = _xy_peers()
            _d2d(0, mate, me, w_full).start()
            for c in _xy_s1(me, px, py):
                c.start()
            if interleave >= 2:
                _inter(2, me, h0, py).start()
                _inter(4, me, h1, px).start()

        def _xy_p2():
            me, mate, px, py, _ = _xy_peers()
            s1 = _xy_s1(me, px, py)
            s1d = _xy_s1_d2d(mate, px, py)
            if interleave >= 1:
                if interleave == 1:
                    _inter(2, me, h0, py).start()
                    _inter(4, me, h1, px).start()
                s1[0].wait_recv()
                _inter(3, px, h0, py).start()
                s1d[0].start()
                s1[1].wait_recv()
                _inter(5, py, h1, px).start()
                s1d[1].start()
            else:
                for c in s1:
                    c.wait_recv()
                for c in (*_xy_s2(me, px, py), *s1d):
                    c.start()

        def _xy_p3_kick():
            me, mate, px, py, pxy = _xy_peers()
            s2 = _xy_s2(me, px, py)
            s3 = _xy_s3_d2d(mate, px, py, pxy)
            for idx in (0, 2, 1, 3):
                s2[idx].wait_recv()
                s3[idx].start()

        def _xy_p3_wait():
            me, mate, px, py, pxy = _xy_peers()
            s2 = _xy_s2(me, px, py)
            s3 = _xy_s3_d2d(mate, px, py, pxy)
            own = _d2d(0, mate, me, w_full)
            own.wait_send()
            own.wait_recv()
            for c in (*_xy_s1(me, px, py), *s2):
                c.wait_send()
            for cd in (*_xy_s1_d2d(mate, px, py), *s3):
                cd.wait_send()
                cd.wait_recv()

        def _xy_p3_drain():
            _xy_p3_kick()
            _xy_p3_wait()

        if defer_waits:
            return ((_xy_p1, _xy_p2, _xy_p3_kick), _xy_p3_wait)
        return (_xy_p1, _xy_p2, _xy_p3_drain)

    # ep_size == 16: Tri-port 1-hop XYZ-torus + XOR=1 intra-chip D2D bridge.
    n_blk = wave_rows // 32
    r0 = ((n_blk + 2) // 3) * 32
    r1 = ((n_blk + 1) // 3) * 32
    r2 = (n_blk // 3) * 32
    assert r0 + r1 + r2 == wave_rows and r2 >= 32
    parts = (_w_ds(0, r0), _w_ds(r0, r1), _w_ds(r0 + r1, r2))
    w_full = _w_ds(0, wave_rows)

    def _xyz_peers():
        me = lax.axis_index(axis_name).astype(jnp.int32)
        return (
            me,
            lax.bitwise_xor(me, jnp.int32(1)),
            lax.bitwise_xor(me, jnp.int32(2)),
            lax.bitwise_xor(me, jnp.int32(4)),
            lax.bitwise_xor(me, jnp.int32(8)),
            lax.bitwise_xor(me, jnp.int32(6)),
            lax.bitwise_xor(me, jnp.int32(10)),
            lax.bitwise_xor(me, jnp.int32(12)),
            lax.bitwise_xor(me, jnp.int32(14)),
        )

    def _xyz_s1(me, px, py, pz):
        return (
            _inter(0, me, parts[0], px),
            _inter(1, me, parts[1], py),
            _inter(2, me, parts[2], pz),
        )

    def _xyz_s2(me, px, py, pz):
        return (
            _inter(3, me, parts[0], py),
            _inter(4, px, parts[0], py),
            _inter(5, me, parts[1], pz),
            _inter(6, py, parts[1], pz),
            _inter(7, me, parts[2], px),
            _inter(8, pz, parts[2], px),
        )

    def _xyz_s1_d2d(mate, px, py, pz):
        return (
            _d2d(1, mate, px, parts[0]),
            _d2d(2, mate, py, parts[1]),
            _d2d(3, mate, pz, parts[2]),
        )

    def _xyz_s3_specs(me, px, py, pz, pxy, pxz, pyz, pxyz):
        return (
            (9, me, parts[0], pz, pz),
            (10, py, parts[0], pz, pyz),
            (11, px, parts[0], pz, pxz),
            (12, pxy, parts[0], pz, pxyz),
            (13, me, parts[1], px, px),
            (14, pz, parts[1], px, pxz),
            (15, py, parts[1], px, pxy),
            (16, pyz, parts[1], px, pxyz),
            (17, me, parts[2], py, py),
            (18, px, parts[2], py, pxy),
            (19, pz, parts[2], py, pyz),
            (20, pxz, parts[2], py, pxyz),
        )

    def _xyz_s3(me, px, py, pz, pxy, pxz, pyz, pxyz):
        return tuple(
            _inter(si, ow, sl, dst)
            for si, ow, sl, dst, _ in _xyz_s3_specs(
                me, px, py, pz, pxy, pxz, pyz, pxyz
            )
        )

    def _xyz_s2_d2d(mate, px, py, pz, pxy, pxz, pyz):
        return tuple(
            _d2d(4 + idx, mate, peer, parts[idx])
            for idx, peers in enumerate(((py, pxy), (pz, pyz), (px, pxz)))
            for peer in peers
        )

    def _xyz_s4_d2d(mate, px, py, pz, pxy, pxz, pyz, pxyz):
        return tuple(
            _d2d(7 + idx, mate, peer, parts[idx])
            for idx, peers in enumerate(
                (
                    (pz, pxz, pyz, pxyz),
                    (px, pxy, pxz, pxyz),
                    (py, pyz, pxy, pxyz),
                )
            )
            for peer in peers
        )

    def _xyz_p1():
        me, mate, px, py, pz, *_ = _xyz_peers()
        _d2d(0, mate, me, w_full).start()
        for c in _xyz_s1(me, px, py, pz):
            c.start()
        if interleave >= 2:
            _inter(3, me, parts[0], py).start()
            _inter(5, me, parts[1], pz).start()
            _inter(7, me, parts[2], px).start()
        if interleave >= 4:
            _inter(9, me, parts[0], pz).start()
            _inter(13, me, parts[1], px).start()
            _inter(17, me, parts[2], py).start()

    def _xyz_p2():
        me, mate, px, py, pz, pxy, pxz, pyz, pxyz = _xyz_peers()
        s1 = _xyz_s1(me, px, py, pz)
        s1d = _xyz_s1_d2d(mate, px, py, pz)
        if interleave >= 1:
            if interleave == 1:
                _inter(3, me, parts[0], py).start()
                _inter(5, me, parts[1], pz).start()
                _inter(7, me, parts[2], px).start()
            s2_odd_specs = (
                (4, px, parts[0], py),
                (6, py, parts[1], pz),
                (8, pz, parts[2], px),
            )
            s3_specs = _xyz_s3_specs(me, px, py, pz, pxy, pxz, pyz, pxyz)
            for _i in range(3):
                s1[_i].wait_recv()
                si, ow, sl, dst = s2_odd_specs[_i]
                _inter(si, ow, sl, dst).start()
                s1d[_i].start()
                if interleave >= 3:
                    if interleave == 3:
                        si0, ow0, sl0, dst0, _ = s3_specs[4 * _i]
                        _inter(si0, ow0, sl0, dst0).start()
                    si2, ow2, sl2, dst2, _ = s3_specs[4 * _i + 2]
                    _inter(si2, ow2, sl2, dst2).start()
        else:
            for c in s1:
                c.wait_recv()
            for c in (*_xyz_s2(me, px, py, pz), *s1d):
                c.start()

    def _xyz_p3():
        me, mate, px, py, pz, pxy, pxz, pyz, pxyz = _xyz_peers()
        s2 = _xyz_s2(me, px, py, pz)
        s3_specs = _xyz_s3_specs(me, px, py, pz, pxy, pxz, pyz, pxyz)
        s2d = _xyz_s2_d2d(mate, px, py, pz, pxy, pxz, pyz)
        if interleave >= 1:
            if interleave < 3:
                for _ev in (0, 2, 4, 6, 8, 10):
                    si, ow, sl, dst, _ = s3_specs[_ev]
                    _inter(si, ow, sl, dst).start()
            for _i in range(6):
                s2[_i].wait_recv()
                si, ow, sl, dst, _ = s3_specs[2 * _i + 1]
                _inter(si, ow, sl, dst).start()
                s2d[_i].start()
        else:
            for c in s2:
                c.wait_recv()
            for c in (*_xyz_s3(me, px, py, pz, pxy, pxz, pyz, pxyz), *s2d):
                c.start()

    def _xyz_p4_kick():
        me, mate, px, py, pz, pxy, pxz, pyz, pxyz = _xyz_peers()
        specs = _xyz_s3_specs(me, px, py, pz, pxy, pxz, pyz, pxyz)
        s3_ops = _xyz_s3(me, px, py, pz, pxy, pxz, pyz, pxyz)
        for w_i in range(4):
            for slab_i in range(3):
                idx = slab_i * 4 + w_i
                s3_ops[idx].wait_recv()
                _d2d(7 + slab_i, mate, specs[idx][4], parts[slab_i]).start()

    def _xyz_p4_wait():
        me, mate, px, py, pz, pxy, pxz, pyz, pxyz = _xyz_peers()
        s3_ops = _xyz_s3(me, px, py, pz, pxy, pxz, pyz, pxyz)
        own = _d2d(0, mate, me, w_full)
        own.wait_send()
        own.wait_recv()
        for c in (
            *_xyz_s1(me, px, py, pz),
            *_xyz_s2(me, px, py, pz),
            *s3_ops,
        ):
            c.wait_send()
        for cd in (
            *_xyz_s1_d2d(mate, px, py, pz),
            *_xyz_s2_d2d(mate, px, py, pz, pxy, pxz, pyz),
            *_xyz_s4_d2d(mate, px, py, pz, pxy, pxz, pyz, pxyz),
        ):
            cd.wait_send()
            cd.wait_recv()

    def _xyz_p4_drain():
        _xyz_p4_kick()
        _xyz_p4_wait()

    if defer_waits:
        return ((_xyz_p1, _xyz_p2, _xyz_p3, _xyz_p4_kick), _xyz_p4_wait)
    return (_xyz_p1, _xyz_p2, _xyz_p3, _xyz_p4_drain)


def pallas_fused_b1_b2_wpool_quant(
    attn_out_shard: jax.Array,
    stream_shard: jax.Array,
    alpha_attn: jax.Array,
    beta_attn: jax.Array,
    pre_ffn_norm_w: jax.Array,
    wrouter: jax.Array,
    e_score_bias: jax.Array,
    wpool_fp8: jax.Array,
    wpool_scale: jax.Array,
    pre_expert_norm_w: jax.Array,
    *,
    router_mode: str = "bf16_hilo",
    fp8_wpool: bool = False,
    half_idx: int | None = None,
    row_range: tuple[int, int] | None = None,
    full_stream_mid: bool = False,
    stream_mid_prev: jax.Array | None = None,
    post_norm_eps: float = 1e-8,
    rms_eps: float = 1e-5,
    router_multiplier: float = 0.17677669529663687,
    route_scale: float = 1.0,
    route_eps: float = 1e-15,
    topk: int = 8,
    emit_fp8_gmm: bool = False,
    static_fp8_scale: float | None = None,
    ag_axis_name: str | None = None,
    ag_collective_id: int = 14,
    b2_vecs_prescaled: bool = False,
    static_wpool_fp8_scale: float | None = None,
    b2_wpool_vecs_prescaled: bool = False,
    emit_nvfp4_static_scale: float = 0.0,
    stream_bf16: bool = False,
    wpool_layer_idx: jax.Array | None = None,
) -> tuple[jax.Array, ...]:
    """Single-launch fused Kernel B1 + VMEM-cached 32 MiB wpool_fp8 B2 + packed-bf16-scale quant.

    Eliminates the 32 MiB/L `router_in_bf16` HBM write+read roundtrip between B1 and B2,
    caches `wpool_fp8` [8192, 4096] (32 MiB) in VMEM across all `bm=128` tiles, and packs
    exact 16-bit bf16 row scales into columns [4096:4224] of `x_moe_i8` (0 sync `ag_sc` psums).
    """
    t_local, h_dim = attn_out_shard.shape
    w_k, he_dim = wpool_fp8.shape[-2], wpool_fp8.shape[-1]
    use_wp_stack = wpool_fp8.ndim == 3
    if wpool_fp8.ndim not in (2, 3) or (use_wp_stack != (wpool_layer_idx is not None)):
        raise ValueError(
            f"wpool_fp8 shape {wpool_fp8.shape} incompatible with wpool_layer_idx={wpool_layer_idx}"
        )
    num_experts = wrouter.shape[1]
    if row_range is not None:
        row_start, row_end = int(row_range[0]), int(row_range[1])
        if row_start < 0 or row_end <= row_start or row_end > t_local:
            raise ValueError(f"Invalid row_range={row_range} for t_local={t_local}")
        out_rows = row_end - row_start
        if row_start % LANE != 0 or out_rows % LANE != 0:
            raise ValueError(f"row_range={row_range} must align to bm={LANE}")
        row_start_eff = row_start
        tag_half = f"_r{row_start}_{row_end}"
    else:
        out_rows = (t_local // 2) if half_idx is not None else t_local
        row_start_eff = (half_idx * out_rows) if half_idx is not None else 0
        tag_half = f"_h{half_idx}" if half_idx is not None else "_full"
    assert h_dim == w_k == 8192 and he_dim == 4096
    assert out_rows % LANE == 0 and num_experts % 8 == 0
    stream_bf16_out = bool(stream_bf16)
    stream_in_dtype = jnp.dtype(stream_shard.dtype)
    if stream_in_dtype not in (jnp.float32, jnp.bfloat16):
        raise ValueError(
            f"stream_shard must be float32 or bfloat16, got {stream_in_dtype}"
        )
    if stream_bf16_out and stream_in_dtype != jnp.bfloat16:
        raise ValueError("stream_bf16=True requires stream_shard.dtype == bfloat16")
    if not stream_bf16_out and stream_in_dtype != jnp.float32:
        raise ValueError("stream_bf16=False requires stream_shard.dtype == float32")
    stream_out_dtype = jnp.bfloat16 if stream_bf16_out else jnp.float32
    if stream_mid_prev is not None and jnp.dtype(stream_mid_prev.dtype) != stream_out_dtype:
        raise ValueError(
            f"stream_mid_prev dtype {stream_mid_prev.dtype} must match {stream_out_dtype}"
        )

    b12_fast_env = getattr(envs, "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST", None)
    use_b12_fast = bool(b12_fast_env is not None and b12_fast_env.get())
    hilo_pre = router_mode == "bf16_hilo_pre"
    bf16_pre = router_mode == "bf16_pre"
    prep_mode = "bf16_hilo_pre" if (hilo_pre or bf16_pre) else router_mode
    k_rmode = "bf16" if bf16_pre else ("bf16_hilo" if hilo_pre else router_mode)
    skip_zero_wlo = (hilo_pre or bf16_pre) and (use_b12_fast or wrouter.shape[0] == h_dim)
    b1_vecs, bias_t_256x128, w_hi, w_lo = prepare_b1_static_inputs(
        alpha_attn,
        beta_attn,
        pre_ffn_norm_w,
        e_score_bias,
        wrouter,
        router_mode=prep_mode,
    )
    if skip_zero_wlo:
        w_lo = jnp.zeros((8, num_experts), dtype=jnp.bfloat16)
    if static_wpool_fp8_scale is None:
        wp_env = getattr(envs, "SGLANG_TPU_MUSE_KERNEL_B2_STATIC_FP8_WPOOL", None)
        static_wpool_fp8_val = float(wp_env.get() or 0.0) if wp_env is not None else 0.0
    else:
        static_wpool_fp8_val = float(static_wpool_fp8_scale)
    if static_wpool_fp8_val < 0.0 or static_wpool_fp8_val > 32.0:
        raise ValueError(
            f"static_wpool_fp8_scale must be in [0, 32], got {static_wpool_fp8_val}"
        )
    use_static_wpool_fp8 = bool(fp8_wpool and static_wpool_fp8_val > 0.0)
    use_dyn_wpool_fp8 = bool(fp8_wpool and not use_static_wpool_fp8)
    if static_fp8_scale is None:
        if emit_fp8_gmm:
            from sglang_tpu.moe.pallas.fused_rs_muse.prefill_gmm_opts import (
                resolve_static_fp8_lhs_scale,
            )

            static_fp8_val = resolve_static_fp8_lhs_scale(
                envs.SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8.get(),
                envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS.get(),
            )
        else:
            static_fp8_val = 0.0
    else:
        static_fp8_val = float(static_fp8_scale)
        if static_fp8_val < 0.0 or static_fp8_val > 32.0:
            raise ValueError(
                f"static_fp8_scale must be in [0, 32], got {static_fp8_val}"
            )
    use_static_fp8 = bool(emit_fp8_gmm and static_fp8_val > 0.0)
    emit_nvfp4_s = float(emit_nvfp4_static_scale)
    if emit_nvfp4_s < 0.0 or emit_nvfp4_s > 6.0:
        raise ValueError(
            f"emit_nvfp4_static_scale must be in [0, 6.0], got {emit_nvfp4_s}"
        )
    use_nvfp4_e2m1 = bool(emit_nvfp4_s > 0.0)
    if use_nvfp4_e2m1 and not use_static_fp8:
        raise ValueError(
            "emit_nvfp4_static_scale requires emit_fp8_gmm=True and static_fp8_scale > 0.0"
        )
    k_grp = he_dim // LANE
    out_grp = (k_grp // 2) if use_nvfp4_e2m1 else k_grp
    ag_ep_size = int(jax.lax.axis_size(ag_axis_name)) if ag_axis_name is not None else 1
    ag_waves = (
        resolve_b2_ag_wave_schedule(out_rows // LANE, ag_ep_size)
        if (
            ag_axis_name is not None
            and emit_fp8_gmm
            and row_range is None
            and half_idx is None
        )
        else ()
    )
    use_in_kernel_ag = len(ag_waves) > 0
    ag_n_waves = len(ag_waves)
    ag_n_inter = (21 if ag_ep_size == 16 else 6) if use_in_kernel_ag else 0
    ag_n_d2d = (10 if ag_ep_size == 16 else 7) if use_in_kernel_ag else 0
    ag_wave_starts: list[int] = []
    ag_wave_ends: list[int] = []
    _acc_ws = 0
    for _wk in ag_waves:
        ag_wave_starts.append(_acc_ws)
        ag_wave_ends.append(_acc_ws + _wk - 1)
        _acc_ws += _wk

    b2_dbl_env = getattr(envs, "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM", None)
    b2_dbl_enabled = bool(b2_dbl_env is not None and b2_dbl_env.get())
    # Double-buffered bm=128 (~54 MiB VMEM) hides stream DMAs and beats bm=256 (OOMs VMEM if dbl).
    prefer_bm128_dbl = bool(use_in_kernel_ag or (b2_dbl_enabled and (out_rows // LANE) >= 2))
    use_bm256 = bool(
        not prefer_bm128_dbl
        and not use_nvfp4_e2m1
        and use_b12_fast
        and use_static_fp8
        and fp8_wpool
        and row_start_eff % 256 == 0
        and out_rows % 256 == 0
    )
    bm = 256 if use_bm256 else LANE
    m_offset = row_start_eff // bm
    use_hbm_out = use_bm256
    use_2d_out = use_hbm_out

    b2_vecs = (
        wpool_scale.swapaxes(0, 1).reshape(8, he_dim)
        if wpool_scale.ndim == 3
        else prepare_b2_static_inputs(wpool_scale, pre_expert_norm_w)
    )
    if use_static_fp8 and not b2_vecs_prescaled:
        b2_vecs = b2_vecs.at[1].set(
            (b2_vecs[1].astype(jnp.float32) * jnp.float32(static_fp8_val)).astype(
                b2_vecs.dtype
            )
        )
    if use_static_wpool_fp8 and not b2_wpool_vecs_prescaled:
        b2_vecs = b2_vecs.at[0].set(
            (
                b2_vecs[0].astype(jnp.float32) * jnp.float32(static_wpool_fp8_val)
            ).astype(b2_vecs.dtype)
        )

    num_steps = out_rows // bm
    use_dbl_stream = False if use_bm256 else (b2_dbl_enabled and num_steps >= 2)
    if use_bm256 or use_2d_out:
        strip_w = 256
        sub_n = 2048 if use_bm256 else 1024
    else:
        strip_w = 256 if use_b12_fast else 2048
        if (
            use_in_kernel_ag
            and ag_ep_size == 8
            and stream_bf16_out
            and num_steps == 16
            and use_b12_fast
            and he_dim % 2048 == 0
        ):
            sub_n = 2048
        elif (
            use_in_kernel_ag
            and ag_ep_size == 16
            and num_steps <= 12
            and use_b12_fast
            and he_dim % 512 == 0
        ):
            sub_n = 512
        elif (
            not use_in_kernel_ag
            and not use_nvfp4_e2m1
            and use_b12_fast
            and out_rows <= 1152
            and he_dim % 2048 == 0
        ):
            sub_n = 2048
        elif not use_in_kernel_ag and not use_nvfp4_e2m1 and use_b12_fast and he_dim % 1024 == 0:
            sub_n = 1024
        elif use_in_kernel_ag and use_b12_fast and he_dim % 1024 == 0:
            sub_n = 1024
        else:
            sub_n = 256
    num_strips = h_dim // strip_w
    row_blk = 128 if bm == 128 else 64
    use_ep16_c24k_ag = bool(
        use_in_kernel_ag
        and ag_ep_size == 16
        and (num_steps <= 8 or (num_steps == 12 and not stream_bf16_out))
        and not use_bm256
        and not use_2d_out
        and use_b12_fast
        and h_dim % 512 == 0
    )
    use_ep8_ag_p12 = bool(
        use_in_kernel_ag
        and (
            (ag_ep_size == 8 and num_steps >= 6)
            or use_ep16_c24k_ag
            or (ag_ep_size == 16 and stream_bf16_out)
        )
        and not use_bm256
        and not use_2d_out
        and use_b12_fast
        and h_dim % 512 == 0
    )
    use_ep8_p12_32_1k = bool(
        use_ep8_ag_p12
        and ag_ep_size == 8
        and stream_bf16_out
        and num_steps == 16
        and bm % 32 == 0
        and h_dim % 1024 == 0
    )
    use_chunked_p12_base = bool(
        not use_in_kernel_ag
        and not use_bm256
        and not use_2d_out
        and use_b12_fast
        and bm >= 128
    )
    use_chunked_p12_512 = bool(
        use_chunked_p12_base
        and not emit_fp8_gmm
        and h_dim % 512 == 0
        and (out_rows <= 512 or out_rows >= 1024)
    )
    use_chunked_p12_1k = bool(
        use_chunked_p12_base
        and not use_chunked_p12_512
        and h_dim % 1024 == 0
    )
    p12_rb = (
        32
        if use_ep8_p12_32_1k
        else (
            128
            if (use_chunked_p12_512 and out_rows >= 1024)
            else (
                64
                if (use_ep8_ag_p12 or use_chunked_p12_1k or use_chunked_p12_512)
                else row_blk
            )
        )
    )
    p12_sw = (
        512
        if (use_chunked_p12_512 or (use_ep8_ag_p12 and h_dim % 1024 != 0))
        else (
            1024
            if (
                use_ep8_p12_32_1k
                or use_chunked_p12_1k
                or (use_ep8_ag_p12 and h_dim % 1024 == 0)
            )
            else strip_w
        )
    )
    p12_ns = h_dim // p12_sw
    use_ag_drain_last = bool(
        use_in_kernel_ag
        and ((ag_ep_size == 8 and num_steps >= 6) or use_ep16_c24k_ag)
    )
    use_ag_defer_waits = bool(use_in_kernel_ag)
    use_ag_interleave = (
        (4 if use_ep16_c24k_ag else 2) if use_in_kernel_ag else 0
    )
    use_ag_tail_crit = bool(use_in_kernel_ag)
    use_wp_async = bool(
        use_in_kernel_ag
        and ag_ep_size in (8, 16)
        and num_steps <= 8
        and fp8_wpool
        and not use_bm256
        and not use_2d_out
        and he_dim % 1024 == 0
        and 1024 % sub_n == 0
    )
    wp_async_n = 4 if use_wp_async else 0
    wp_slab_w = (he_dim // wp_async_n) if use_wp_async else 0
    use_smid_write_early = use_wp_async
    ag_early_ovl = (
        (
            (1 if use_wp_async else 2)
            if ag_ep_size == 8
            else (2 if use_ep16_c24k_ag else 0)
        )
        if use_in_kernel_ag
        else 0
    )
    use_chunked_ep4k = bool(
        use_b12_fast
        and not emit_fp8_gmm
        and not use_in_kernel_ag
        and not use_bm256
        and not use_2d_out
        and bm == 128
        and he_dim == 4096
    )
    ep_sub_n = (
        he_dim
        if use_chunked_ep4k
        else (
            1024
            if (use_b12_fast and he_dim % 1024 == 0)
            else (256 if use_b12_fast else 1024)
        )
    )
    f256_sfx = "_f256" if use_b12_fast else ""
    dbl_sfx = "_dbl" if use_dbl_stream else ""
    inv_h = 1.0 / float(h_dim)
    inv_he = 1.0 / float(he_dim)
    out_cols = he_dim + LANE
    r_dtype = jnp.float8_e4m3fn if fp8_wpool else jnp.bfloat16
    inv_wpool_s = (1.0 / static_wpool_fp8_val) if use_static_wpool_fp8 else 1.0
    eff_router_mult = router_multiplier * (
        static_wpool_fp8_val if use_static_wpool_fp8 else 1.0
    )
    use_axis1_top8 = (num_experts >= LANE) and (num_experts % LANE == 0)
    bias_arg = (
        jnp.broadcast_to(bias_t_256x128[:, 0:1].T, (8, num_experts))
        if use_axis1_top8
        else bias_t_256x128
    )
    bias_block_shape = (8, num_experts) if use_axis1_top8 else (num_experts, LANE)

    def _fused_b1_b2_kernel(
        attn_ref,
        stream_hbm_ref,
        b1_vecs_ref,
        bias_t_ref,
        w_hi_ref,
        w_lo_ref,
        wpool_ref,
        b2_vecs_ref,
        *tail_refs,
        wp_idx_ref=None,
    ):
        x_moe_fp8_out_ref = x_moe_sc_out_ref = x_moe_i8_out_ref = None
        x_ag_buf_ref = x_ag_dma_sems = None
        ag_inter_s_sems = ag_inter_r_sems = ag_d2d_s_sems = ag_d2d_r_sems = None
        _t_idx = 0
        if emit_fp8_gmm:
            x_moe_fp8_out_ref = tail_refs[_t_idx]
            _t_idx += 1
            if not use_static_fp8:
                x_moe_sc_out_ref = tail_refs[_t_idx]
                _t_idx += 1
        else:
            x_moe_i8_out_ref = tail_refs[_t_idx]
            _t_idx += 1
        stream_mid_hbm_ref, ids_out_ref, ws_out_ref = tail_refs[_t_idx : _t_idx + 3]
        _t_idx += 3
        stream_buf_ref, r_scratch_ref, u_scratch_ref, dma_sems = tail_refs[
            _t_idx : _t_idx + 4
        ]
        _t_idx += 4
        if use_in_kernel_ag:
            (
                x_ag_buf_ref,
                x_ag_dma_sems,
                ag_inter_s_sems,
                ag_inter_r_sems,
                ag_d2d_s_sems,
                ag_d2d_r_sems,
            ) = tail_refs[_t_idx : _t_idx + 6]
            _t_idx += 6
        wpool_cache_ref = wpool_sem_ref = None
        if use_wp_async:
            wpool_cache_ref, wpool_sem_ref = tail_refs[_t_idx : _t_idx + 2]
            _t_idx += 2
        step = pl.program_id(0)
        in_row0 = (step + m_offset) * bm
        smid_out_row0 = in_row0 if (full_stream_mid or stream_mid_prev is not None) else step * bm

        if use_dbl_stream:
            slot = step % 2
            next_slot = 1 - slot
            s_ref = stream_buf_ref.at[slot]

            @pl.when(step == 0)
            def _pf_stream0():
                pltpu.make_async_copy(
                    src_ref=stream_hbm_ref.at[pl.ds(m_offset * bm, bm), :],
                    dst_ref=stream_buf_ref.at[0],
                    sem=dma_sems.at[0],
                ).start()

            @pl.when(step + 1 < num_steps)
            def _pf_next_stream():
                @pl.when(step >= 1)
                def _wait_wr_next_slot():
                    pltpu.make_async_copy(
                        src_ref=stream_buf_ref.at[next_slot],
                        dst_ref=stream_mid_hbm_ref.at[pl.ds(smid_out_row0 - bm, bm), :],
                        sem=dma_sems.at[2 + next_slot],
                    ).wait()

                pltpu.make_async_copy(
                    src_ref=stream_hbm_ref.at[pl.ds(in_row0 + bm, bm), :],
                    dst_ref=stream_buf_ref.at[next_slot],
                    sem=dma_sems.at[next_slot],
                ).start()
        else:
            slot = 0
            s_ref = stream_buf_ref

            @pl.when(step > 0)
            def _wait_prev_smid():
                pltpu.make_async_copy(
                    src_ref=stream_buf_ref,
                    dst_ref=stream_mid_hbm_ref.at[pl.ds(smid_out_row0 - bm, bm), :],
                    sem=dma_sems.at[1],
                ).wait()

            pltpu.make_async_copy(
                src_ref=stream_hbm_ref.at[pl.ds(in_row0, bm), :],
                dst_ref=stream_buf_ref,
                sem=dma_sems.at[0],
            ).start()

        # Signal cross-chip entry barrier after starting step-0 stream DMA; wait only
        # right before wave-0 p1 so entry skew hides behind Pass 1-4 + quantize.
        if use_in_kernel_ag:
            @pl.when(step == 0)
            def _ag_entry_barrier_sig():
                me_b = jax.lax.axis_index(ag_axis_name).astype(jnp.int32)
                b_sem = pltpu.get_barrier_semaphore()
                for off_b in range(1, ag_ep_size):
                    pl.semaphore_signal(
                        b_sem,
                        1,
                        device_id={ag_axis_name: jax.lax.rem(me_b + off_b, ag_ep_size)},
                        device_id_type=pl.DeviceIdType.MESH,
                    )
        if use_wp_async:
            @pl.when(step == 0)
            def _pf_wpool0():
                for _ws in range(wp_async_n):
                    _wp_src = (
                        wpool_ref.at[wp_idx_ref[0], :, pl.ds(_ws * wp_slab_w, wp_slab_w)]
                        if wp_idx_ref is not None
                        else wpool_ref.at[:, pl.ds(_ws * wp_slab_w, wp_slab_w)]
                    )
                    pltpu.make_async_copy(
                        src_ref=_wp_src,
                        dst_ref=wpool_cache_ref.at[_ws],
                        sem=wpool_sem_ref.at[_ws],
                    ).start()

        # Pass 1 (overlaps with stream_in HBM->VMEM DMA): sub-tiled post-attn norm variance
        inv_rms_a_parts = []
        for _r0 in range(0, bm, p12_rb):
            _sq_a = jnp.zeros((p12_rb, LANE), dtype=jnp.float32)
            for s in range(p12_ns):
                c0, c1 = s * p12_sw, (s + 1) * p12_sw
                a_s = attn_ref[_r0 : _r0 + p12_rb, c0:c1].astype(jnp.float32)
                if p12_sw > strip_w:
                    for k2 in range(0, p12_sw, strip_w):
                        a_k = a_s[:, k2 : k2 + strip_w]
                        _sq_a = _sq_a + vpu_tree_sum_128(a_k * a_k)
                else:
                    _sq_a = _sq_a + vpu_tree_sum_128(a_s * a_s)
            inv_rms_a_parts.append(
                jax.lax.rsqrt(
                    jnp.sum(_sq_a, axis=1, keepdims=True) * jnp.float32(inv_h)
                    + jnp.float32(post_norm_eps)
                )
            )

        pltpu.make_async_copy(
            src_ref=stream_hbm_ref.at[pl.ds(in_row0, bm), :],
            dst_ref=s_ref,
            sem=dma_sems.at[slot if use_dbl_stream else 0],
        ).wait()

        # Pass 2: zero-spill gated residual + Pre-FFN RMSNorm variance (+ gain*smid amax)
        inv_rms_m_parts = []
        g_amax_parts = []
        for _ri, _r0 in enumerate(range(0, bm, p12_rb)):
            _inv_a = inv_rms_a_parts[_ri]
            _sq_m = jnp.zeros((p12_rb, LANE), dtype=jnp.float32)
            _g_am = jnp.zeros((p12_rb, LANE), dtype=jnp.float32)
            for s in range(p12_ns):
                c0, c1 = s * p12_sw, (s + 1) * p12_sw
                a_s = attn_ref[_r0 : _r0 + p12_rb, c0:c1].astype(jnp.float32)
                branch_s = (a_s * _inv_a).astype(jnp.bfloat16).astype(jnp.float32)
                alpha_s = b1_vecs_ref[0:1, c0:c1]
                beta_s = b1_vecs_ref[1:2, c0:c1]
                cur_stream_s = (
                    stream_buf_ref[slot, _r0 : _r0 + p12_rb, c0:c1]
                    if use_dbl_stream
                    else stream_buf_ref[_r0 : _r0 + p12_rb, c0:c1]
                )
                if stream_bf16_out:
                    cur_stream_s = cur_stream_s.astype(jnp.float32)
                smid_s = alpha_s * cur_stream_s + beta_s * branch_s
                if stream_bf16_out:
                    smid_bf16 = smid_s.astype(jnp.bfloat16)
                    if use_dbl_stream:
                        stream_buf_ref[slot, _r0 : _r0 + p12_rb, c0:c1] = smid_bf16
                    else:
                        stream_buf_ref[_r0 : _r0 + p12_rb, c0:c1] = smid_bf16
                    smid_s = smid_bf16.astype(jnp.float32)
                else:
                    if use_dbl_stream:
                        stream_buf_ref[slot, _r0 : _r0 + p12_rb, c0:c1] = smid_s
                    else:
                        stream_buf_ref[_r0 : _r0 + p12_rb, c0:c1] = smid_s
                if p12_sw > strip_w:
                    for k2 in range(0, p12_sw, strip_w):
                        sm_k = smid_s[:, k2 : k2 + strip_w]
                        _sq_m = _sq_m + vpu_tree_sum_128(sm_k * sm_k)
                else:
                    _sq_m = _sq_m + vpu_tree_sum_128(smid_s * smid_s)
                if use_dyn_wpool_fp8:
                    gain_s = b1_vecs_ref[2:3, c0:c1]
                    _g_am = jnp.maximum(
                        _g_am, vpu_tree_max_128(jnp.abs(smid_s * gain_s))
                    )
            inv_rms_m_parts.append(
                jax.lax.rsqrt(
                    jnp.sum(_sq_m, axis=1, keepdims=True) * jnp.float32(inv_h)
                    + jnp.float32(rms_eps)
                )
            )
            if use_dyn_wpool_fp8:
                g_amax_parts.append(jnp.max(_g_am, axis=1, keepdims=True))

        inv_rms_m = jnp.concatenate(inv_rms_m_parts, axis=0)
        if use_dyn_wpool_fp8:
            r_amax = jnp.concatenate(g_amax_parts, axis=0) * inv_rms_m
            r_sc_x = jnp.where(
                r_amax == 0,
                jnp.zeros_like(r_amax),
                r_amax * jnp.float32(1.0 / 448.0),
            )
            r_inv_sc = jnp.where(
                r_amax == 0,
                jnp.zeros_like(r_amax),
                jnp.float32(448.0) / jnp.maximum(r_amax, jnp.float32(1e-12)),
            )
        else:
            r_sc_x = None
            r_inv_sc = None

        if use_smid_write_early:
            pltpu.make_async_copy(
                src_ref=s_ref,
                dst_ref=stream_mid_hbm_ref.at[pl.ds(smid_out_row0, bm), :],
                sem=dma_sems.at[(2 + slot) if use_dbl_stream else 1],
            ).start()

        wave_phases = None
        wave_wait_fns = None
        if use_in_kernel_ag:
            _step_rows_ag = bm * out_grp
            if use_ag_defer_waits:
                _wp_pairs = [
                    _emit_inplace_xor1_wave_phases(
                        x_moe_fp8_out_ref,
                        ag_inter_s_sems,
                        ag_inter_r_sems,
                        ag_d2d_s_sems,
                        ag_d2d_r_sems,
                        axis_name=ag_axis_name,
                        ep_size=ag_ep_size,
                        wave_id=_wi,
                        wave_row_start=_ws_k * _step_rows_ag,
                        wave_rows=_wk_len * _step_rows_ag,
                        n_inter_per_wave=ag_n_inter,
                        n_d2d_per_wave=ag_n_d2d,
                        defer_waits=True,
                        interleave=use_ag_interleave,
                    )
                    for _wi, (_ws_k, _wk_len) in enumerate(zip(ag_wave_starts, ag_waves))
                ]
                wave_phases = [p[0] for p in _wp_pairs]
                wave_wait_fns = [p[1] for p in _wp_pairs]
            else:
                wave_phases = [
                    _emit_inplace_xor1_wave_phases(
                        x_moe_fp8_out_ref,
                        ag_inter_s_sems,
                        ag_inter_r_sems,
                        ag_d2d_s_sems,
                        ag_d2d_r_sems,
                        axis_name=ag_axis_name,
                        ep_size=ag_ep_size,
                        wave_id=_wi,
                        wave_row_start=_ws_k * _step_rows_ag,
                        wave_rows=_wk_len * _step_rows_ag,
                        n_inter_per_wave=ag_n_inter,
                        n_d2d_per_wave=ag_n_d2d,
                        interleave=use_ag_interleave,
                    )
                    for _wi, (_ws_k, _wk_len) in enumerate(zip(ag_wave_starts, ag_waves))
                ]
            if ag_early_ovl == 2:
                _n_st_early = len(wave_phases[0])
                for _wi, _we_k in enumerate(ag_wave_ends):
                    for _ph in range(1, _n_st_early - 1):
                        _tgt_step = _we_k + _ph
                        if _tgt_step < num_steps:
                            @pl.when(step == _tgt_step)
                            def _run_early2_ph(_fn=wave_phases[_wi][_ph]):
                                _fn()

        # Pass 3: 64-row (or 128-row sw512 under bf16) zero-spill router_in + router logits
        if use_hbm_out:

            @pl.when(step > 0)
            def _wait_prev_xmoe():
                pltpu.make_async_copy(
                    src_ref=r_scratch_ref.at[:, 0:he_dim],
                    dst_ref=x_moe_fp8_out_ref.at[
                        pl.ds(jnp.maximum(step - 1, 0) * bm, bm), :
                    ],
                    sem=dma_sems.at[2],
                ).wait()

        use_p3_bf16_fast = bool(
            k_rmode == "bf16" and bm >= 128 and use_b12_fast and h_dim % 512 == 0
        )
        p3_rb = 128 if use_p3_bf16_fast else row_blk
        p3_sw = 512 if use_p3_bf16_fast else strip_w
        p3_ns = h_dim // p3_sw
        logits_parts = []
        for _r0 in range(0, bm, p3_rb):
            _inv_m = inv_rms_m[_r0 : _r0 + p3_rb, :]
            if use_static_wpool_fp8:
                _inv_m = _inv_m * jnp.float32(inv_wpool_s)
            _inv_sc = r_inv_sc[_r0 : _r0 + p3_rb, :] if use_dyn_wpool_fp8 else None
            _lg = jnp.zeros((p3_rb, num_experts), dtype=jnp.float32)
            for s in range(p3_ns):
                c0, c1 = s * p3_sw, (s + 1) * p3_sw
                smid_s = (
                    stream_buf_ref[slot, _r0 : _r0 + p3_rb, c0:c1]
                    if use_dbl_stream
                    else stream_buf_ref[_r0 : _r0 + p3_rb, c0:c1]
                )
                if stream_bf16_out:
                    smid_s = smid_s.astype(jnp.float32)
                gain_s = b1_vecs_ref[2:3, c0:c1]
                r_f32 = smid_s * _inv_m * gain_s
                r_bf16 = r_f32.astype(jnp.bfloat16)
                if use_static_wpool_fp8:
                    r_scratch_ref[_r0 : _r0 + p3_rb, c0:c1] = jnp.clip(
                        r_f32, -448.0, 448.0
                    ).astype(jnp.float8_e4m3fn)
                elif fp8_wpool:
                    r_scratch_ref[_r0 : _r0 + p3_rb, c0:c1] = jnp.clip(
                        r_f32 * _inv_sc, -448.0, 448.0
                    ).astype(jnp.float8_e4m3fn)
                else:
                    r_scratch_ref[_r0 : _r0 + p3_rb, c0:c1] = r_bf16

                if k_rmode == "fp32":
                    _lg = _lg + jnp.dot(
                        r_f32,
                        w_hi_ref[c0:c1, :],
                        precision=jax.lax.Precision.HIGHEST,
                        preferred_element_type=jnp.float32,
                    )
                elif k_rmode == "bf16_hilo":
                    r_lo = (r_f32 - r_bf16.astype(jnp.float32)).astype(jnp.bfloat16)
                    w_hi_sub = w_hi_ref[c0:c1, :]
                    if skip_zero_wlo:
                        hl = jnp.dot(
                            jnp.concatenate([r_bf16, r_lo], axis=0),
                            w_hi_sub,
                            preferred_element_type=jnp.float32,
                        )
                        _lg = _lg + hl[:p3_rb, :] + hl[p3_rb:, :]
                    else:
                        w_lo_sub = w_lo_ref[c0:c1, :]
                        _lg = (
                            _lg
                            + jnp.dot(
                                r_bf16, w_hi_sub, preferred_element_type=jnp.float32
                            )
                            + jnp.dot(
                                r_bf16, w_lo_sub, preferred_element_type=jnp.float32
                            )
                            + jnp.dot(
                                r_lo, w_hi_sub, preferred_element_type=jnp.float32
                            )
                        )
                else:
                    _lg = _lg + jnp.dot(
                        r_bf16,
                        w_hi_ref[c0:c1, :],
                        preferred_element_type=jnp.float32,
                    )
            logits_parts.append(_lg)
        logits = (
            logits_parts[0]
            if len(logits_parts) == 1
            else jnp.concatenate(logits_parts, axis=0)
        )

        # Async write stream_mid [128, 8192] to HBM overlapped under router top-8 + wpool MXU!
        if not use_smid_write_early:
            pltpu.make_async_copy(
                src_ref=s_ref,
                dst_ref=stream_mid_hbm_ref.at[pl.ds(smid_out_row0, bm), :],
                sem=dma_sems.at[(2 + slot) if use_dbl_stream else 1],
            ).start()

        # In-VMEM router sigmoid + top-8
        sc = jax.nn.sigmoid(logits * jnp.float32(eff_router_mult))
        if use_axis1_top8:
            cur = sc + bias_t_ref[0:1, :]
            iota_e = jax.lax.broadcasted_iota(jnp.int32, (bm, num_experts), 1)
            ids_list = []
            for _ in range(topk):
                idx = jnp.argmax(cur, axis=1, keepdims=True).astype(jnp.int32)
                cur = jnp.where(iota_e == idx, jnp.float32(-jnp.inf), cur)
                ids_list.append(idx)
            ids_bm_pad = jnp.pad(
                jnp.concatenate(ids_list, axis=1), ((0, 0), (0, LANE - topk))
            )
            idx_lo = ids_bm_pad & jnp.int32(LANE - 1)
            w_g = jnp.take_along_axis(sc[:, :LANE], idx_lo, axis=1)
            for eb in range(1, num_experts // LANE):
                w_eb = jnp.take_along_axis(
                    sc[:, eb * LANE : (eb + 1) * LANE], idx_lo, axis=1
                )
                w_g = jnp.where(ids_bm_pad >= (eb * LANE), w_eb, w_g)
            lane_k = jax.lax.broadcasted_iota(jnp.int32, (bm, LANE), 1)
            ws_pad = jnp.where(lane_k < topk, w_g, jnp.float32(0.0))
            ws_norm = (
                ws_pad
                / (jnp.sum(ws_pad, axis=1, keepdims=True) + jnp.float32(route_eps))
            ) * jnp.float32(route_scale)
            ids_out_ref[:, :] = ids_bm_pad
            ws_out_ref[:, :] = ws_norm.astype(jnp.bfloat16)
        else:
            sc_t = jnp.swapaxes(sc, 0, 1)
            bias_b = (
                bias_t_ref[:, :]
                if bm == LANE
                else jnp.concatenate([bias_t_ref[:, :]] * (bm // LANE), axis=1)
            )
            cur = sc_t + bias_b
            iota = jax.lax.broadcasted_iota(jnp.int32, (num_experts, bm), 0)
            ids_list = []
            ws_list = []
            for _ in range(topk):
                idx = jnp.argmax(cur, axis=0, keepdims=True).astype(jnp.int32)
                cur = jnp.where(iota == idx, jnp.float32(-jnp.inf), cur)
                ids_list.append(idx)
            for idx in ids_list:
                w_j = jnp.sum(
                    jnp.where(iota == idx, sc_t, jnp.float32(0.0)),
                    axis=0,
                    keepdims=True,
                )
                ws_list.append(w_j)

            ids_k_bm = jnp.concatenate(ids_list, axis=0)
            ws_k_bm = jnp.concatenate(ws_list, axis=0)
            ws_k_bm = (
                ws_k_bm
                / (jnp.sum(ws_k_bm, axis=0, keepdims=True) + jnp.float32(route_eps))
            ) * jnp.float32(route_scale)
            ids_out_ref[:, :] = jnp.swapaxes(
                jnp.pad(ids_k_bm, ((0, LANE - topk), (0, 0))), 0, 1
            )
            ws_out_ref[:, :] = jnp.swapaxes(
                jnp.pad(ws_k_bm.astype(jnp.bfloat16), ((0, LANE - topk), (0, 0))), 0, 1
            )

        if use_in_kernel_ag and ag_early_ovl == 1:
            _n_st_early = len(wave_phases[0])
            for _wi, _we_k in enumerate(ag_wave_ends):
                for _ph in range(1, _n_st_early - 1):
                    _tgt_step = _we_k + _ph
                    if _tgt_step < num_steps:
                        @pl.when(step == _tgt_step)
                        def _run_early1_ph(_fn=wave_phases[_wi][_ph]):
                            _fn()

        # Pass 4: wpool MXU sub-tiled [bm, sub_n] + pre_expert_norm + output quant
        sq_pe_128 = jnp.zeros((bm, LANE), dtype=jnp.float32)
        if use_wp_async:
            for _ws in range(wp_async_n):
                @pl.when(step == 0)
                def _wait_wp_slab(_ws=_ws):
                    _wp_src = (
                        wpool_ref.at[wp_idx_ref[0], :, pl.ds(_ws * wp_slab_w, wp_slab_w)]
                        if wp_idx_ref is not None
                        else wpool_ref.at[:, pl.ds(_ws * wp_slab_w, wp_slab_w)]
                    )
                    pltpu.make_async_copy(
                        src_ref=_wp_src,
                        dst_ref=wpool_cache_ref.at[_ws],
                        sem=wpool_sem_ref.at[_ws],
                    ).wait()
                _s_col0 = _ws * wp_slab_w
                for ns in range(wp_slab_w // sub_n):
                    cn0, cn1 = ns * sub_n, (ns + 1) * sub_n
                    nc0, nc1 = _s_col0 + cn0, _s_col0 + cn1
                    acc = jnp.dot(
                        r_scratch_ref[:, :],
                        wpool_cache_ref[_ws, :, cn0:cn1],
                        preferred_element_type=jnp.float32,
                    )
                    w_sc = b2_vecs_ref[0:1, nc0:nc1]
                    if use_dyn_wpool_fp8:
                        u_bf16 = (acc * (r_sc_x * w_sc)).astype(jnp.bfloat16)
                    else:
                        u_bf16 = (acc * w_sc).astype(jnp.bfloat16)
                    u_scratch_ref[:, nc0:nc1] = u_bf16
                    if sub_n > 256:
                        for k2 in range(0, sub_n, 256):
                            u_f32_k = u_bf16[:, k2 : k2 + 256].astype(jnp.float32)
                            sq_pe_128 = sq_pe_128 + vpu_tree_sum_128(u_f32_k * u_f32_k)
                    else:
                        u_f32 = u_bf16.astype(jnp.float32)
                        sq_pe_128 = sq_pe_128 + vpu_tree_sum_128(u_f32 * u_f32)
        else:
            for ns in range(he_dim // sub_n):
                nc0, nc1 = ns * sub_n, (ns + 1) * sub_n
                acc = jnp.dot(
                    r_scratch_ref[:, :],
                    wpool_ref[:, nc0:nc1],
                    preferred_element_type=jnp.float32,
                )
                w_sc = b2_vecs_ref[0:1, nc0:nc1]
                if use_dyn_wpool_fp8:
                    u_bf16 = (acc * (r_sc_x * w_sc)).astype(jnp.bfloat16)
                else:
                    u_bf16 = (acc * w_sc).astype(jnp.bfloat16)
                u_scratch_ref[:, nc0:nc1] = u_bf16
                if sub_n > 256:
                    for k2 in range(0, sub_n, 256):
                        u_f32_k = u_bf16[:, k2 : k2 + 256].astype(jnp.float32)
                        sq_pe_128 = sq_pe_128 + vpu_tree_sum_128(u_f32_k * u_f32_k)
                else:
                    u_f32 = u_bf16.astype(jnp.float32)
                    sq_pe_128 = sq_pe_128 + vpu_tree_sum_128(u_f32 * u_f32)

        inv_rms_pe = jax.lax.rsqrt(
            jnp.sum(sq_pe_128, axis=1, keepdims=True) * jnp.float32(inv_he)
            + jnp.float32(rms_eps)
        )
        inv_fp8 = None
        if not use_static_fp8 and not use_hbm_out and not use_2d_out:
            amax_128 = jnp.zeros((bm, LANE), dtype=jnp.float32)
            for ns in range(he_dim // ep_sub_n):
                nc0, nc1 = ns * ep_sub_n, (ns + 1) * ep_sub_n
                u_f32 = u_scratch_ref[:, nc0:nc1].astype(jnp.float32)
                x_norm_bf16 = (u_f32 * inv_rms_pe * b2_vecs_ref[1:2, nc0:nc1]).astype(
                    jnp.bfloat16
                )
                u_scratch_ref[:, nc0:nc1] = x_norm_bf16
                amax_128 = jnp.maximum(
                    amax_128,
                    vpu_tree_max_128(jnp.abs(x_norm_bf16.astype(jnp.float32))),
                )

            row_amax = jnp.max(amax_128, axis=1, keepdims=True)
            if emit_fp8_gmm:
                row_sc_f32 = jnp.where(
                    row_amax == 0,
                    jnp.zeros_like(row_amax),
                    row_amax * jnp.float32(1.0 / 448.0),
                )
                inv_fp8 = jnp.where(
                    row_amax == 0,
                    jnp.zeros_like(row_amax),
                    jnp.float32(448.0) / jnp.maximum(row_amax, jnp.float32(1e-30)),
                ).astype(jnp.bfloat16)
                x_moe_sc_out_ref[:, :] = jnp.broadcast_to(row_sc_f32, (bm, LANE))

        if use_in_kernel_ag:
            x_slot = step % 2
            other_x_slot = 1 - x_slot
            me_ag = jax.lax.axis_index(ag_axis_name).astype(jnp.int32)
            step_rows = bm * out_grp

            # Wait prior-2 step on x_slot only when it belongs to the same wave
            # (steps from previous waves were already waited at their wave end).
            need_wait_prev2 = jnp.bool_(False)
            for _ws_k, _wk_len in zip(ag_wave_starts, ag_waves):
                if _wk_len >= 3:
                    need_wait_prev2 = need_wait_prev2 | (
                        (step >= _ws_k + 2) & (step < _ws_k + _wk_len)
                    )

            @pl.when(need_wait_prev2)
            def _wait_prev2_xag():
                pltpu.make_async_copy(
                    src_ref=x_ag_buf_ref.at[x_slot],
                    dst_ref=x_moe_fp8_out_ref.at[
                        pl.ds(me_ag, 1),
                        pl.ds(
                            pl.multiple_of(jnp.maximum(step - 2, 0) * step_rows, 32),
                            step_rows,
                        ),
                        :,
                    ],
                    sem=x_ag_dma_sems.at[x_slot],
                ).wait()

            # Quantize into 3D-compatible [bm * out_grp, 128] fp8 staging:
            # 128x4096 (EP=8 >=4 steps, EP=16 >=12 steps), 64x4096 (or 32x2048) for static/dynamic fp8, 8x512 for nvfp4/fallback.
            if (
                not use_nvfp4_e2m1
                and ((ag_ep_size == 8 and num_steps >= 4) or (ag_ep_size == 16 and num_steps >= 12))
                and bm % 128 == 0
                and he_dim % 4096 == 0
            ):
                _qm, _qw = 128, 4096
            elif (
                not use_nvfp4_e2m1
                and ag_ep_size == 16
                and num_steps >= 12
                and bm % 128 == 0
                and he_dim % 2048 == 0
            ):
                _qm, _qw = 128, 2048
            elif not use_nvfp4_e2m1 and bm % 64 == 0 and he_dim % 4096 == 0:
                _qm, _qw = 64, 4096
            elif (
                not use_nvfp4_e2m1
                and bm % 32 == 0
                and he_dim % 2048 == 0
            ):
                _qm, _qw = 32, 2048
            else:
                _qm, _qw = 8, 512
            _qg = _qw // LANE
            for m0 in range(0, bm, _qm):
                if use_nvfp4_e2m1:
                    inv_m_s = inv_rms_pe[m0 : m0 + 8, :] * jnp.float32(emit_nvfp4_s)
                    q_parts = [
                        jnp.clip(
                            u_scratch_ref[
                                m0 : m0 + 8, kh * 512 : (kh + 1) * 512
                            ].astype(jnp.float32)
                            * inv_m_s,
                            -6.0,
                            6.0,
                        )
                        .astype(jnp.float4_e2m1fn)
                        .reshape(8, 4, LANE)
                        for kh in range(he_dim // 512)
                    ]
                    x_ag_buf_ref.bitcast(jnp.float4_e2m1fn)[
                        x_slot, 0, pl.ds(m0 * k_grp, 8 * k_grp), :
                    ] = jnp.concatenate(q_parts, axis=1).reshape(8 * k_grp, LANE)
                else:
                    if use_static_fp8:
                        inv_m = inv_rms_pe[m0 : m0 + _qm, :]
                        q_parts = [
                            jnp.clip(
                                u_scratch_ref[
                                    m0 : m0 + _qm, kh * _qw : (kh + 1) * _qw
                                ].astype(jnp.float32)
                                * inv_m
                                * b2_vecs_ref[1:2, kh * _qw : (kh + 1) * _qw],
                                -448.0,
                                448.0,
                            )
                            .astype(jnp.float8_e4m3fn)
                            .reshape(_qm, _qg, LANE)
                            for kh in range(he_dim // _qw)
                        ]
                    else:
                        inv_m = inv_fp8[m0 : m0 + _qm, :]
                        q_parts = [
                            jnp.clip(
                                u_scratch_ref[
                                    m0 : m0 + _qm, kh * _qw : (kh + 1) * _qw
                                ]
                                * inv_m,
                                -448.0,
                                448.0,
                            )
                            .astype(jnp.float8_e4m3fn)
                            .reshape(_qm, _qg, LANE)
                            for kh in range(he_dim // _qw)
                        ]
                    q_blk = (
                        q_parts[0]
                        if len(q_parts) == 1
                        else jnp.concatenate(q_parts, axis=1)
                    )
                    x_ag_buf_ref[
                        x_slot, 0, pl.ds(m0 * out_grp, _qm * out_grp), :
                    ] = q_blk.reshape(_qm * out_grp, LANE)

            pltpu.make_async_copy(
                src_ref=x_ag_buf_ref.at[x_slot],
                dst_ref=x_moe_fp8_out_ref.at[
                    pl.ds(me_ag, 1),
                    pl.ds(pl.multiple_of(step * step_rows, 32), step_rows),
                    :,
                ],
                sem=x_ag_dma_sems.at[x_slot],
            ).start()

            n_stages = len(wave_phases[0])

            # Advance overlapped stages (p2, [p3, p4_kick]) for earlier waves on static steps.
            _ph_start = (n_stages - 1) if ag_early_ovl in (1, 2) else 1
            _ph_end = (n_stages - 1) if use_ag_drain_last else n_stages
            for _wi, _we_k in enumerate(ag_wave_ends):
                for _ph in range(_ph_start, _ph_end):
                    _tgt_step = _we_k + _ph
                    if _tgt_step < num_steps:
                        @pl.when(step == _tgt_step)
                        def _run_ovl_ph(_fn=wave_phases[_wi][_ph]):
                            _fn()

            # Launch p1 at each wave's final step after its local HBM DMAs land.
            for _wi, (_we_k, _wk_len) in enumerate(zip(ag_wave_ends, ag_waves)):
                @pl.when(step == _we_k)
                def _run_wave_p1(
                    _we=_we_k,
                    _wl=_wk_len,
                    _p1=wave_phases[_wi][0],
                    _is_w0=(_wi == 0),
                ):
                    if _is_w0:
                        pl.semaphore_wait(
                            pltpu.get_barrier_semaphore(), ag_ep_size - 1
                        )
                    if _wl >= 2:
                        pltpu.make_async_copy(
                            src_ref=x_ag_buf_ref.at[other_x_slot],
                            dst_ref=x_moe_fp8_out_ref.at[
                                pl.ds(me_ag, 1),
                                pl.ds((_we - 1) * step_rows, step_rows),
                                :,
                            ],
                            sem=x_ag_dma_sems.at[other_x_slot],
                        ).wait()
                    pltpu.make_async_copy(
                        src_ref=x_ag_buf_ref.at[x_slot],
                        dst_ref=x_moe_fp8_out_ref.at[
                            pl.ds(me_ag, 1),
                            pl.ds(_we * step_rows, step_rows),
                            :,
                        ],
                        sem=x_ag_dma_sems.at[x_slot],
                    ).wait()
                    _p1()

            if use_ag_drain_last:
                _dr_ph = n_stages - 1
                for _wi, _we_k in enumerate(ag_wave_ends):
                    _tgt_step = _we_k + _dr_ph
                    if _tgt_step < num_steps:
                        @pl.when(step == _tgt_step)
                        def _run_ovl_drain(_fn=wave_phases[_wi][_dr_ph]):
                            _fn()

            # Epilogue: advance remaining tail stages in wavefront order (_we_k + _ph)
            # so already-arrived earlier waves launch their next hop immediately while
            # the final tapered 128-tok wave finishes S1 concurrently.
            @pl.when(step == num_steps - 1)
            def _ag_tail_drain():
                if use_ag_tail_crit:
                    pending = sorted(
                        (
                            (1 if _ph == n_stages - 1 else 0, _we_k + _ph, -_wi, _ph)
                            for _wi, _we_k in enumerate(ag_wave_ends)
                            for _ph in range(1, n_stages)
                            if _we_k + _ph >= num_steps
                        )
                    )
                    for _, _, _neg_wi, _ph in pending:
                        wave_phases[-_neg_wi][_ph]()
                elif use_ag_drain_last:
                    pending = sorted(
                        (
                            (_we_k + _ph, 1 if _ph == n_stages - 1 else 0, _wi, _ph)
                            for _wi, _we_k in enumerate(ag_wave_ends)
                            for _ph in range(1, n_stages)
                            if _we_k + _ph >= num_steps
                        )
                    )
                    for _, _, _wi, _ph in pending:
                        wave_phases[_wi][_ph]()
                else:
                    pending = sorted(
                        (
                            (_we_k + _ph, _wi, _ph)
                            for _wi, _we_k in enumerate(ag_wave_ends)
                            for _ph in range(1, n_stages)
                            if _we_k + _ph >= num_steps
                        )
                    )
                    for _, _wi, _ph in pending:
                        wave_phases[_wi][_ph]()
                if use_ag_defer_waits:
                    for _wfn in wave_wait_fns:
                        _wfn()

        elif use_hbm_out:
            for kh in range(0, he_dim, 2048):
                r_scratch_ref[:, kh : kh + 2048] = jnp.clip(
                    u_scratch_ref[:, kh : kh + 2048].astype(jnp.float32)
                    * inv_rms_pe
                    * b2_vecs_ref[1:2, kh : kh + 2048],
                    -448.0,
                    448.0,
                ).astype(jnp.float8_e4m3fn)
            pltpu.make_async_copy(
                src_ref=r_scratch_ref.at[:, 0:he_dim],
                dst_ref=x_moe_fp8_out_ref.at[pl.ds(step * bm, bm), :],
                sem=dma_sems.at[2],
            ).start()

            @pl.when(step == num_steps - 1)
            def _wait_last_xmoe():
                pltpu.make_async_copy(
                    src_ref=r_scratch_ref.at[:, 0:he_dim],
                    dst_ref=x_moe_fp8_out_ref.at[pl.ds(step * bm, bm), :],
                    sem=dma_sems.at[2],
                ).wait()

        elif use_2d_out:
            for kh in range(0, he_dim, 1024):
                x_moe_fp8_out_ref[:, kh : kh + 1024] = jnp.clip(
                    u_scratch_ref[:, kh : kh + 1024].astype(jnp.float32)
                    * inv_rms_pe
                    * b2_vecs_ref[1:2, kh : kh + 1024],
                    -448.0,
                    448.0,
                ).astype(jnp.float8_e4m3fn)
        elif use_static_fp8:
            # Direct 3D [bm, 32, 128] FP8 (or [bm, 16, 128] int8-packed e2m1) output:
            # eliminates 4/L physical reshapes on chunked B2 while preserving async SC_AG.
            _nqm, _nqw = (
                (64, 4096)
                if (not use_nvfp4_e2m1 and bm % 64 == 0 and he_dim % 4096 == 0)
                else (32, 2048)
            )
            _nqg = _nqw // LANE
            for m0 in range(0, bm, _nqm):
                inv_m = inv_rms_pe[m0 : m0 + _nqm, :]
                if use_nvfp4_e2m1:
                    inv_m_s = inv_m * jnp.float32(emit_nvfp4_s)
                    q_parts = [
                        jnp.clip(
                            u_scratch_ref[
                                m0 : m0 + 32, kh * 2048 : (kh + 1) * 2048
                            ].astype(jnp.float32)
                            * inv_m_s,
                            -6.0,
                            6.0,
                        )
                        .astype(jnp.float4_e2m1fn)
                        .reshape(32, 16, LANE)
                        for kh in range(he_dim // 2048)
                    ]
                    x_moe_fp8_out_ref.bitcast(jnp.float4_e2m1fn)[
                        pl.ds(m0, 32), :, :
                    ] = (
                        q_parts[0]
                        if len(q_parts) == 1
                        else jnp.concatenate(q_parts, axis=1)
                    )
                else:
                    q_parts = [
                        jnp.clip(
                            u_scratch_ref[
                                m0 : m0 + _nqm, kh * _nqw : (kh + 1) * _nqw
                            ].astype(jnp.float32)
                            * inv_m
                            * b2_vecs_ref[1:2, kh * _nqw : (kh + 1) * _nqw],
                            -448.0,
                            448.0,
                        )
                        .astype(jnp.float8_e4m3fn)
                        .reshape(_nqm, _nqg, LANE)
                        for kh in range(he_dim // _nqw)
                    ]
                    x_moe_fp8_out_ref[pl.ds(m0, _nqm), :, :] = (
                        q_parts[0]
                        if len(q_parts) == 1
                        else jnp.concatenate(q_parts, axis=1)
                    )
        else:
            if emit_fp8_gmm:
                if use_b12_fast and bm % 64 == 0 and he_dim % 4096 == 0:
                    _dqm, _dqw = 64, 4096
                elif bm % 32 == 0 and he_dim % 2048 == 0:
                    _dqm, _dqw = 32, 2048
                else:
                    _dqm, _dqw = 0, 0
                if _dqm > 0:
                    _dqg = _dqw // LANE
                    for m0 in range(0, bm, _dqm):
                        inv_m = inv_fp8[m0 : m0 + _dqm, :]
                        q_parts = [
                            jnp.clip(
                                u_scratch_ref[
                                    m0 : m0 + _dqm, kh * _dqw : (kh + 1) * _dqw
                                ]
                                * inv_m,
                                -448.0,
                                448.0,
                            )
                            .astype(jnp.float8_e4m3fn)
                            .reshape(_dqm, _dqg, LANE)
                            for kh in range(he_dim // _dqw)
                        ]
                        x_moe_fp8_out_ref[pl.ds(m0, _dqm), :, :] = (
                            q_parts[0]
                            if len(q_parts) == 1
                            else jnp.concatenate(q_parts, axis=1)
                        )
                else:
                    for k_c in range(he_dim // LANE):
                        x_moe_fp8_out_ref[:, k_c, :] = jnp.clip(
                            u_scratch_ref[:, k_c * LANE : (k_c + 1) * LANE] * inv_fp8,
                            -448.0,
                            448.0,
                        ).astype(jnp.float8_e4m3fn)
            else:
                row_sc = (row_amax * jnp.float32(1.0 / 127.0)).astype(jnp.bfloat16)
                row_sc = jnp.where(row_amax == 0, jnp.zeros_like(row_sc), row_sc)
                inv_sc = jnp.where(
                    row_amax == 0,
                    jnp.zeros_like(row_amax),
                    jnp.float32(127.0) / jnp.maximum(row_amax, jnp.float32(1e-12)),
                ).astype(jnp.bfloat16)

                sc_u16 = jax.lax.bitcast_convert_type(row_sc, jnp.uint16).astype(
                    jnp.int32
                )
                lo_i8 = (sc_u16 & jnp.int32(0xFF)).astype(jnp.int8)
                hi_i8 = ((sc_u16 >> 8) & jnp.int32(0xFF)).astype(jnp.int8)
                lane = jax.lax.broadcasted_iota(jnp.int32, (bm, LANE), 1)
                x_moe_i8_out_ref[:, he_dim : he_dim + LANE] = jnp.where(
                    lane < 64,
                    jnp.broadcast_to(lo_i8, (bm, LANE)),
                    jnp.broadcast_to(hi_i8, (bm, LANE)),
                )
                for ns in range(he_dim // ep_sub_n):
                    nc0, nc1 = ns * ep_sub_n, (ns + 1) * ep_sub_n
                    x_moe_i8_out_ref[:, nc0:nc1] = jnp.rint(
                        u_scratch_ref[:, nc0:nc1] * inv_sc
                    ).astype(jnp.int8)

        @pl.when(step == num_steps - 1)
        def _wait_last_smid():
            if use_dbl_stream:
                pltpu.make_async_copy(
                    src_ref=stream_buf_ref.at[slot],
                    dst_ref=stream_mid_hbm_ref.at[pl.ds(smid_out_row0, bm), :],
                    sem=dma_sems.at[2 + slot],
                ).wait()
                pltpu.make_async_copy(
                    src_ref=stream_buf_ref.at[next_slot],
                    dst_ref=stream_mid_hbm_ref.at[pl.ds(smid_out_row0 - bm, bm), :],
                    sem=dma_sems.at[2 + next_slot],
                ).wait()
            else:
                pltpu.make_async_copy(
                    src_ref=stream_buf_ref,
                    dst_ref=stream_mid_hbm_ref.at[pl.ds(smid_out_row0, bm), :],
                    sem=dma_sems.at[1],
                ).wait()

    w_lo_block_shape = (
        (h_dim, num_experts)
        if (k_rmode == "bf16_hilo" and not skip_zero_wlo)
        else (8, num_experts)
    )
    w_lo_idx = 1 if (hilo_pre and not skip_zero_wlo) else 0
    tag_fp8 = "fp8" if fp8_wpool else "bf16"
    _sc_tag = (
        f"_s{int(static_fp8_val) if static_fp8_val.is_integer() else str(static_fp8_val).replace('.', 'p')}"
        if use_static_fp8
        else ""
    )
    tag_out = f"_outfp8{_sc_tag}" if emit_fp8_gmm else ""
    smid_rows = (
        t_local if (full_stream_mid or stream_mid_prev is not None) else out_rows
    )
    sp_args = (
        (jnp.asarray(wpool_layer_idx, dtype=jnp.int32).reshape(1),)
        if use_wp_stack
        else ()
    )
    num_sp = len(sp_args)
    kernel_fn = _fused_b1_b2_kernel
    extra_in = ()
    extra_specs = []
    aliases = {}
    if stream_mid_prev is not None:
        # Operand 8 (+ num_sp) is stream_mid's aliased HBM buffer; skip its input ref.
        if use_wp_stack:
            kernel_fn = lambda wp_ir, *r: _fused_b1_b2_kernel(  # noqa: E731
                *r[:8], *r[9:], wp_idx_ref=wp_ir
            )
        else:
            kernel_fn = lambda *r: _fused_b1_b2_kernel(*r[:8], *r[9:])  # noqa: E731
        extra_in = (stream_mid_prev,)
        extra_specs = [pl.BlockSpec(memory_space=pltpu.HBM)]
        aliases = {8 + num_sp: (2 if (emit_fp8_gmm and not use_static_fp8) else 1)}
    elif use_wp_stack:
        kernel_fn = lambda wp_ir, *r: _fused_b1_b2_kernel(  # noqa: E731
            *r, wp_idx_ref=wp_ir
        )

    if emit_fp8_gmm:
        if use_static_fp8:
            out_shape_b12: tuple[Any, ...] = (
                jax.ShapeDtypeStruct(
                    (ag_ep_size, out_rows * out_grp, LANE)
                    if use_in_kernel_ag
                    else (
                        (out_rows, he_dim)
                        if use_2d_out
                        else (out_rows, out_grp, LANE)
                    ),
                    jnp.int8 if use_nvfp4_e2m1 else jnp.float8_e4m3fn,
                ),
                jax.ShapeDtypeStruct((smid_rows, h_dim), stream_out_dtype),
                jax.ShapeDtypeStruct((out_rows, LANE), jnp.int32),
                jax.ShapeDtypeStruct((out_rows, LANE), jnp.bfloat16),
            )
            out_specs_b12 = [
                (
                    pl.BlockSpec(memory_space=pltpu.HBM)
                    if (use_hbm_out or use_in_kernel_ag)
                    else (
                        pl.BlockSpec((bm, he_dim), lambda i, *_: (i, 0))
                        if use_2d_out
                        else pl.BlockSpec((bm, out_grp, LANE), lambda i, *_: (i, 0, 0))
                    )
                ),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec((bm, LANE), lambda i, *_: (i, 0)),
                pl.BlockSpec((bm, LANE), lambda i, *_: (i, 0)),
            ]
        else:
            out_shape_b12 = (
                jax.ShapeDtypeStruct(
                    (ag_ep_size, out_rows * k_grp, LANE)
                    if use_in_kernel_ag
                    else (out_rows, he_dim // LANE, LANE),
                    jnp.float8_e4m3fn,
                ),
                jax.ShapeDtypeStruct((out_rows, LANE), jnp.float32),
                jax.ShapeDtypeStruct((smid_rows, h_dim), stream_out_dtype),
                jax.ShapeDtypeStruct((out_rows, LANE), jnp.int32),
                jax.ShapeDtypeStruct((out_rows, LANE), jnp.bfloat16),
            )
            out_specs_b12 = [
                (
                    pl.BlockSpec(memory_space=pltpu.HBM)
                    if use_in_kernel_ag
                    else pl.BlockSpec(
                        (bm, he_dim // LANE, LANE), lambda i, *_: (i, 0, 0)
                    )
                ),
                pl.BlockSpec((bm, LANE), lambda i, *_: (i, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec((bm, LANE), lambda i, *_: (i, 0)),
                pl.BlockSpec((bm, LANE), lambda i, *_: (i, 0)),
            ]
    else:
        out_shape_b12 = (
            jax.ShapeDtypeStruct((out_rows, out_cols), jnp.int8),
            jax.ShapeDtypeStruct((smid_rows, h_dim), stream_out_dtype),
            jax.ShapeDtypeStruct((out_rows, LANE), jnp.int32),
            jax.ShapeDtypeStruct((out_rows, LANE), jnp.bfloat16),
        )
        out_specs_b12 = [
            pl.BlockSpec((bm, out_cols), lambda i, *_: (i, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec((bm, LANE), lambda i, *_: (i, 0)),
            pl.BlockSpec((bm, LANE), lambda i, *_: (i, 0)),
        ]

    extra_scratch = (
        [
            pltpu.VMEM(
                (2, 1, bm * out_grp, LANE),
                jnp.int8 if use_nvfp4_e2m1 else jnp.float8_e4m3fn,
            ),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((ag_n_waves * ag_n_inter,)),
            pltpu.SemaphoreType.DMA((ag_n_waves * ag_n_inter,)),
            pltpu.SemaphoreType.DMA((ag_n_waves * ag_n_d2d,)),
            pltpu.SemaphoreType.DMA((ag_n_waves * ag_n_d2d,)),
        ]
        if use_in_kernel_ag
        else []
    )
    ag_sfx = f"_ag{ag_ep_size}_nw{ag_n_waves}" if use_in_kernel_ag else ""
    wps_sfx = (
        f"_wps{int(static_wpool_fp8_val) if static_wpool_fp8_val.is_integer() else str(static_wpool_fp8_val).replace('.', 'p')}"
        if use_static_wpool_fp8
        else ""
    )
    nv4_sfx = f"_nv4i8s{int(round(emit_nvfp4_s * 100))}" if use_nvfp4_e2m1 else ""
    sbf16_sfx = "_sbf16" if stream_bf16_out else ""
    p12_sfx = f"_p12r{p12_rb}w{p12_sw}" if use_chunked_p12_512 else ""
    ep4k_sfx = "_ep4k" if use_chunked_ep4k else ""
    cparams_kw = dict(
        dimension_semantics=("arbitrary",),
        disable_bounds_checks=True,
        vmem_limit_bytes=62 * 1024 * 1024,
    )
    if use_in_kernel_ag:
        cparams_kw["collective_id"] = int(ag_collective_id)

    res_b12 = pl.pallas_call(
        kernel_fn,
        out_shape=out_shape_b12,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=num_sp,
            grid=(num_steps,),
            in_specs=[
                pl.BlockSpec((bm, h_dim), lambda i, *_, m_off=m_offset: (i + m_off, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec((8, h_dim), lambda i, *_: (0, 0)),
                pl.BlockSpec(bias_block_shape, lambda i, *_: (0, 0)),
                pl.BlockSpec((h_dim, num_experts), lambda i, *_: (0, 0)),
                pl.BlockSpec(
                    w_lo_block_shape, lambda i, *_, _idx=w_lo_idx: (_idx, 0)
                ),
                (
                    pl.BlockSpec(memory_space=pltpu.HBM)
                    if use_wp_async
                    else (
                        pl.BlockSpec(
                            (None, h_dim, he_dim), lambda i, wp_ir: (wp_ir[0], 0, 0)
                        )
                        if use_wp_stack
                        else pl.BlockSpec((h_dim, he_dim), lambda i, *_: (0, 0))
                    )
                ),
                pl.BlockSpec((8, he_dim), lambda i, *_: (0, 0)),
                *extra_specs,
            ],
            out_specs=out_specs_b12,
            scratch_shapes=[
                pltpu.VMEM(
                    (2, bm, h_dim) if use_dbl_stream else (bm, h_dim),
                    stream_out_dtype,
                ),
                pltpu.VMEM((bm, h_dim), r_dtype),
                pltpu.VMEM((bm, he_dim), jnp.bfloat16),
                pltpu.SemaphoreType.DMA(
                    (4 if use_dbl_stream else (3 if use_hbm_out else 2),)
                ),
                *extra_scratch,
                *(
                    [
                        pltpu.VMEM((wp_async_n, h_dim, wp_slab_w), wpool_fp8.dtype),
                        pltpu.SemaphoreType.DMA((wp_async_n,)),
                    ]
                    if use_wp_async
                    else []
                ),
            ],
        ),
        compiler_params=pltpu.CompilerParams(**cparams_kw),
        input_output_aliases=aliases,
        name=f"pallas_fused_b1_b2_{router_mode}_{tag_fp8}{tag_half}_bm{bm}{f256_sfx}{dbl_sfx}{p12_sfx}{ep4k_sfx}{tag_out}{ag_sfx}{wps_sfx}{nv4_sfx}{sbf16_sfx}",
    )(
        *sp_args,
        attn_out_shard,
        stream_shard,
        b1_vecs,
        bias_arg,
        w_hi,
        w_lo,
        wpool_fp8,
        b2_vecs,
        *extra_in,
    )

    ids_dtype = jnp.uint8 if num_experts <= 256 else jnp.uint16
    if emit_fp8_gmm:
        if use_static_fp8:
            x_moe_fp8, stream_mid, ids_pad_out, ws_pad_out = res_b12
            if use_in_kernel_ag:
                x_moe_fp8 = x_moe_fp8.reshape(ag_ep_size * out_rows, out_grp, LANE)
            elif use_2d_out:
                x_moe_fp8 = x_moe_fp8.reshape(out_rows, he_dim // LANE, LANE)
            sc_out = None
        else:
            x_moe_fp8, x_moe_sc_pad, stream_mid, ids_pad_out, ws_pad_out = res_b12
            if use_in_kernel_ag:
                x_moe_fp8 = x_moe_fp8.reshape(ag_ep_size * out_rows, k_grp, LANE)
            sc_out = x_moe_sc_pad[:, 0]
        local_topk_ids_u8 = ids_pad_out[:, :topk].astype(ids_dtype)
        local_topk_weights = ws_pad_out[:, :topk]
        return (
            x_moe_fp8,
            sc_out,
            stream_mid,
            local_topk_ids_u8,
            local_topk_weights,
        )
    x_moe_i8, stream_mid, ids_pad_out, ws_pad_out = res_b12
    local_topk_ids_u8 = ids_pad_out[:, :topk].astype(ids_dtype)
    local_topk_weights = ws_pad_out[:, :topk]
    return x_moe_i8, stream_mid, local_topk_ids_u8, local_topk_weights
