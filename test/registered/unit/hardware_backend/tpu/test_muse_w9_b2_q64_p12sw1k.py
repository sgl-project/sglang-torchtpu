# SPDX-License-Identifier: Apache-2.0
"""Wave-9 k-pre-other tests for kernel_b2 chunked/dynamic-FP8 q64x4k + p12_sw=1024 + sn1024."""

from __future__ import annotations

import gc
import os
import unittest
from unittest.mock import patch

import jax
from jax.experimental import pallas as pl
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np


def _exact_b1_b2_strip256_ref(
    attn_s: jax.Array,
    stream_s: jax.Array,
    alpha_a: jax.Array,
    beta_a: jax.Array,
    pffn_w: jax.Array,
    w_r: jax.Array,
    bias: jax.Array,
    wp_fp8: jax.Array,
    wp_sc: jax.Array,
    pe_w: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact pure-JAX reference matching B1_B2_FAST=1 strip_w=256 / sub_n=256 / k_c=128 order."""
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.kernel_b1 import (
        prepare_b1_static_inputs,
        vpu_tree_max_128,
        vpu_tree_sum_128,
    )
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.kernel_b2 import (
        prepare_b2_static_inputs,
    )

    t_loc, h_dim = attn_s.shape
    he_dim = wp_fp8.shape[1]
    n_exp = w_r.shape[1]
    b1_vecs, bias_t, w_hi, _ = prepare_b1_static_inputs(
        alpha_a, beta_a, pffn_w, bias, w_r, router_mode="bf16_hilo_pre"
    )
    b2_vecs = prepare_b2_static_inputs(wp_sc, pe_w)

    # Pass 1: strip_w=256
    a_f32 = attn_s.astype(jnp.float32)
    sq_a = jnp.zeros((t_loc, 128), dtype=jnp.float32)
    for c0 in range(0, h_dim, 256):
        a_k = a_f32[:, c0 : c0 + 256]
        sq_a = sq_a + vpu_tree_sum_128(a_k * a_k)
    inv_a = jax.lax.rsqrt(
        jnp.sum(sq_a, axis=1, keepdims=True) * jnp.float32(1.0 / h_dim) + jnp.float32(1e-8)
    )

    # Pass 2: strip_w=256
    smid = jnp.zeros((t_loc, h_dim), dtype=jnp.float32)
    sq_m = jnp.zeros((t_loc, 128), dtype=jnp.float32)
    g_am = jnp.zeros((t_loc, 128), dtype=jnp.float32)
    for c0 in range(0, h_dim, 256):
        branch_s = (a_f32[:, c0 : c0 + 256] * inv_a).astype(jnp.bfloat16).astype(jnp.float32)
        sm_s = b1_vecs[0:1, c0 : c0 + 256] * stream_s[:, c0 : c0 + 256] + b1_vecs[1:2, c0 : c0 + 256] * branch_s
        smid = smid.at[:, c0 : c0 + 256].set(sm_s)
        sq_m = sq_m + vpu_tree_sum_128(sm_s * sm_s)
        g_am = jnp.maximum(g_am, vpu_tree_max_128(jnp.abs(sm_s * b1_vecs[2:3, c0 : c0 + 256])))
    inv_m = jax.lax.rsqrt(
        jnp.sum(sq_m, axis=1, keepdims=True) * jnp.float32(1.0 / h_dim) + jnp.float32(1e-5)
    )
    r_amax = jnp.max(g_am, axis=1, keepdims=True) * inv_m
    r_sc_x = jnp.where(r_amax == 0, 0.0, r_amax * jnp.float32(1.0 / 448.0))
    r_inv_sc = jnp.where(r_amax == 0, 0.0, jnp.float32(448.0) / jnp.maximum(r_amax, jnp.float32(1e-12)))

    # Pass 3: strip_w=256 router logits
    r_fp8 = jnp.zeros((t_loc, h_dim), dtype=jnp.float8_e4m3fn)
    logits = jnp.zeros((t_loc, n_exp), dtype=jnp.float32)
    for c0 in range(0, h_dim, 256):
        r_f32 = smid[:, c0 : c0 + 256] * inv_m * b1_vecs[2:3, c0 : c0 + 256]
        r_bf16 = r_f32.astype(jnp.bfloat16)
        r_fp8 = r_fp8.at[:, c0 : c0 + 256].set(
            jnp.clip(r_f32 * r_inv_sc, -448.0, 448.0).astype(jnp.float8_e4m3fn)
        )
        r_lo = (r_f32 - r_bf16.astype(jnp.float32)).astype(jnp.bfloat16)
        hl = jnp.dot(jnp.concatenate([r_bf16, r_lo], axis=0), w_hi[c0 : c0 + 256, :], preferred_element_type=jnp.float32)
        logits = logits + hl[:t_loc, :] + hl[t_loc:, :]

    sc = jax.nn.sigmoid(logits * jnp.float32(0.17677669529663687))
    cur = sc + bias_t[:, 0:1].T
    iota_e = jax.lax.broadcasted_iota(jnp.int32, (t_loc, n_exp), 1)
    ids_list = []
    for _ in range(8):
        idx = jnp.argmax(cur, axis=1, keepdims=True).astype(jnp.int32)
        cur = jnp.where(iota_e == idx, jnp.float32(-jnp.inf), cur)
        ids_list.append(idx)
    ids_u8 = jnp.concatenate(ids_list, axis=1).astype(jnp.uint8)
    idx_lo = ids_u8.astype(jnp.int32) & 127
    w_g = jnp.take_along_axis(sc[:, :128], idx_lo, axis=1)
    w_eb = jnp.take_along_axis(sc[:, 128:256], idx_lo, axis=1)
    w_g = jnp.where(ids_u8.astype(jnp.int32) >= 128, w_eb, w_g)
    ws_norm = (w_g / (jnp.sum(w_g, axis=1, keepdims=True) + jnp.float32(1e-15))).astype(jnp.bfloat16)

    # Pass 4: sub_n=1024 matching pallas_fused_b1_b2_wpool_quant
    u_bf16_buf = jnp.zeros((t_loc, he_dim), dtype=jnp.bfloat16)
    sq_pe = jnp.zeros((t_loc, 128), dtype=jnp.float32)
    for nc0 in range(0, he_dim, 1024):
        acc = jnp.dot(r_fp8, wp_fp8[:, nc0 : nc0 + 1024], preferred_element_type=jnp.float32)
        u_sub = (acc * (r_sc_x * b2_vecs[0:1, nc0 : nc0 + 1024])).astype(jnp.bfloat16)
        u_bf16_buf = u_bf16_buf.at[:, nc0 : nc0 + 1024].set(u_sub)
        for k2 in range(0, 1024, 256):
            u_f32_k = u_sub[:, k2 : k2 + 256].astype(jnp.float32)
            sq_pe = sq_pe + vpu_tree_sum_128(u_f32_k * u_f32_k)
    inv_pe = jax.lax.rsqrt(
        jnp.sum(sq_pe, axis=1, keepdims=True) * jnp.float32(1.0 / he_dim) + jnp.float32(1e-5)
    )
    amax_pe = jnp.zeros((t_loc, 128), dtype=jnp.float32)
    x_norm = jnp.zeros((t_loc, he_dim), dtype=jnp.bfloat16)
    for nc0 in range(0, he_dim, 512):
        xn = (u_bf16_buf[:, nc0 : nc0 + 512].astype(jnp.float32) * inv_pe * b2_vecs[1:2, nc0 : nc0 + 512]).astype(jnp.bfloat16)
        x_norm = x_norm.at[:, nc0 : nc0 + 512].set(xn)
        amax_pe = jnp.maximum(amax_pe, vpu_tree_max_128(jnp.abs(xn.astype(jnp.float32))))
    row_amax = jnp.max(amax_pe, axis=1, keepdims=True)
    row_sc = jnp.where(row_amax == 0, 0.0, row_amax * jnp.float32(1.0 / 448.0))
    inv_fp8 = jnp.where(row_amax == 0, 0.0, jnp.float32(448.0) / jnp.maximum(row_amax, jnp.float32(1e-30))).astype(jnp.bfloat16)
    x_fp8 = jnp.clip(x_norm * inv_fp8, -448.0, 448.0).astype(jnp.float8_e4m3fn).reshape(t_loc, he_dim // 128, 128)
    return x_fp8, row_sc[:, 0], smid, ids_u8, ws_norm


class TestMuseW9B2Q64P12Sw1k(unittest.TestCase):
    def test_b2_chunked_dynamic_fp8_0ulp_parity_interpret(self) -> None:
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.kernel_b2 import (
            pallas_fused_b1_b2_wpool_quant,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        real_pc = pl.pallas_call

        def _interp(*args, **kwargs):
            kwargs["interpret"] = pltpu.InterpretParams(
                detect_races=True, uninitialized_memory="nan"
            )
            return real_pc(*args, **kwargs)

        rng = np.random.default_rng(20261217)
        t_loc, h_dim, he_dim, n_exp = 256, 8192, 4096, 256
        attn_s = jnp.asarray(rng.normal(0, 0.3, (t_loc, h_dim)), dtype=jnp.bfloat16)
        stream_s = jnp.asarray(rng.normal(0, 0.5, (t_loc, h_dim)), dtype=jnp.float32)
        alpha_a = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), dtype=jnp.float32)
        beta_a = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), dtype=jnp.float32)
        pffn_w = jnp.asarray(rng.normal(0, 0.1, (h_dim,)), dtype=jnp.bfloat16)
        w_r = jnp.asarray(rng.normal(0, 0.1, (h_dim, n_exp)), dtype=jnp.bfloat16)
        bias = jnp.asarray(rng.normal(0, 0.01, (n_exp,)), dtype=jnp.float32)
        wp_fp8 = jnp.asarray(rng.normal(0, 0.3, (h_dim, he_dim)), dtype=jnp.float8_e4m3fn)
        wp_sc = jnp.asarray(rng.uniform(0.01, 0.1, (he_dim,)), dtype=jnp.float32)
        pe_w = jnp.asarray(rng.normal(0, 0.1, (he_dim,)), dtype=jnp.bfloat16)

        def _run_case(b12_fast: str, dbl: str, rr=(0, 256), smid_prev=None):
            with patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": b12_fast,
                    "SGLANG_TPU_MUSE_KERNEL_B1_B2_PREPACK": "1",
                    "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": dbl,
                    "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
                },
            ):
                return pallas_fused_b1_b2_wpool_quant(
                    attn_s,
                    stream_s,
                    alpha_a,
                    beta_a,
                    pffn_w,
                    w_r,
                    bias,
                    wp_fp8,
                    wp_sc,
                    pe_w,
                    router_mode="bf16_hilo_pre",
                    fp8_wpool=True,
                    row_range=rr,
                    full_stream_mid=(smid_prev is None),
                    stream_mid_prev=smid_prev,
                    topk=8,
                    stream_bf16=False,
                    emit_fp8_gmm=True,
                    static_fp8_scale=0.0,
                )

        try:
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                jax.default_device(jax.devices("cpu")[0]),
            ):
                ref_cpu = jax.jit(_exact_b1_b2_strip256_ref)(
                    attn_s, stream_s, alpha_a, beta_a, pffn_w, w_r, bias, wp_fp8, wp_sc, pe_w
                )
                with patch.object(pl, "pallas_call", _interp):
                    ref_dbl0 = _run_case("1", "0", (0, 256))
                    got_dbl1 = _run_case("1", "1", (0, 256))
                    # Bit-exact 0-ULP parity between dbl=0 and dbl=1 (q64x4k + p12_sw=1024 + sn1024).
                    for idx, (r_a, g_a) in enumerate(zip(ref_dbl0, got_dbl1)):
                        dt = np.uint8 if r_a.dtype == jnp.float8_e4m3fn else (
                            np.uint16 if r_a.dtype == jnp.bfloat16 else (
                                np.uint8 if r_a.dtype == jnp.uint8 else np.uint32
                            )
                        )
                        neq = int(np.count_nonzero(np.asarray(r_a).view(dt) != np.asarray(g_a).view(dt)))
                        self.assertEqual(neq, 0, f"dbl0_vs_dbl1 out[{idx}] neq={neq}")
                    # Verify non-quantized B1/router/stream_mid outputs match pure-JAX ref bit-for-bit.
                    for idx in (2, 3, 4):
                        dt = np.uint8 if ref_cpu[idx].dtype == jnp.uint8 else (
                            np.uint16 if ref_cpu[idx].dtype == jnp.bfloat16 else np.uint32
                        )
                        neq = int(np.count_nonzero(np.asarray(ref_cpu[idx]).view(dt) != np.asarray(got_dbl1[idx]).view(dt)))
                        self.assertEqual(neq, 0, f"ref_vs_dbl1 out[{idx}] neq={neq}")
                    # Also verify chunked 2-step continuation (0,128) + (128,256) matches single (0,256).
                    c0 = _run_case("1", "0", (0, 128))
                    c1 = _run_case("1", "0", (128, 256), smid_prev=c0[2])
                    c_cat = (
                        jnp.concatenate([c0[0], c1[0]], axis=0),
                        jnp.concatenate([c0[1], c1[1]], axis=0),
                        c1[2],
                        jnp.concatenate([c0[3], c1[3]], axis=0),
                        jnp.concatenate([c0[4], c1[4]], axis=0),
                    )
                    for idx, (r_a, g_a) in enumerate(zip(got_dbl1, c_cat)):
                        dt = np.uint8 if r_a.dtype == jnp.float8_e4m3fn else (
                            np.uint16 if r_a.dtype == jnp.bfloat16 else (
                                np.uint8 if r_a.dtype == jnp.uint8 else np.uint32
                            )
                        )
                        neq = int(np.count_nonzero(np.asarray(r_a).view(dt) != np.asarray(g_a).view(dt)))
                        self.assertEqual(neq, 0, f"chunk_cat out[{idx}] neq={neq}")
        finally:
            jax.clear_caches()
            gc.collect()

    def test_b2_chunked_dynamic_fp8_tpu7x_aot_lowering(self) -> None:
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.kernel_b2 import (
            pallas_fused_b1_b2_wpool_quant,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        shd0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
        h_dim, he_dim, n_exp = 8192, 4096, 256
        try:
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                patch.dict(
                    os.environ,
                    {
                        "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
                        "SGLANG_TPU_MUSE_KERNEL_B1_B2_PREPACK": "1",
                        "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
                        "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
                    },
                ),
            ):
                for t_loc, rr, sbf16, sfp8 in (
                    (3072, (0, 1152), False, 0.0),
                    (3072, (2304, 3072), False, 0.0),
                    (2048, (0, 768), False, 0.0),
                    (128, None, False, 0.0),
                    (3072, (0, 1152), True, 0.0),
                    (3072, (0, 1152), False, 4.0),
                ):
                    def _fn(a, s, aa, ba, pfw, wr, bi, wp, wps, pew, _rr=rr, _sbf=sbf16, _sf=sfp8):
                        return pallas_fused_b1_b2_wpool_quant(
                            a, s, aa, ba, pfw, wr, bi, wp, wps, pew,
                            router_mode="bf16_hilo_pre",
                            fp8_wpool=True,
                            row_range=_rr,
                            full_stream_mid=(_rr is None or _rr[0] == 0),
                            topk=8,
                            stream_bf16=_sbf,
                            emit_fp8_gmm=True,
                            static_fp8_scale=_sf,
                        )
                    st_dt = jnp.bfloat16 if sbf16 else jnp.float32
                    low = (
                        jax.jit(_fn)
                        .trace(
                            jax.ShapeDtypeStruct((t_loc, h_dim), jnp.bfloat16, sharding=shd0),
                            jax.ShapeDtypeStruct((t_loc, h_dim), st_dt, sharding=shd0),
                            jax.ShapeDtypeStruct((h_dim,), jnp.float32, sharding=shd0),
                            jax.ShapeDtypeStruct((h_dim,), jnp.float32, sharding=shd0),
                            jax.ShapeDtypeStruct((h_dim,), jnp.bfloat16, sharding=shd0),
                            jax.ShapeDtypeStruct((h_dim, n_exp), jnp.bfloat16, sharding=shd0),
                            jax.ShapeDtypeStruct((n_exp,), jnp.float32, sharding=shd0),
                            jax.ShapeDtypeStruct((h_dim, he_dim), jnp.float8_e4m3fn, sharding=shd0),
                            jax.ShapeDtypeStruct((he_dim,), jnp.float32, sharding=shd0),
                            jax.ShapeDtypeStruct((he_dim,), jnp.bfloat16, sharding=shd0),
                        )
                        .lower(lowering_platforms=("tpu",))
                    )
                    hlo = low.as_text("stablehlo")
                    self.assertIn("pallas_fused_b1_b2_bf16_hilo_pre_fp8", hlo)
                    imem = int(
                        getattr(
                            low.compile().memory_analysis(),
                            "generated_code_size_in_bytes",
                            -1,
                        )
                    )
                    self.assertGreater(imem, 0)
                    del low
                    jax.clear_caches()
                    gc.collect()
        finally:
            jax.clear_caches()
            gc.collect()


if __name__ == "__main__":
    unittest.main()
