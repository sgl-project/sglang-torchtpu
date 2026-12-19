# SPDX-License-Identifier: Apache-2.0
"""Wave-9 k-pre-other tests for Policy-#27838 chunked kernel_b2 p12 + ep_sub_n=4096."""

from __future__ import annotations

import ast
import builtins
import gc
import os
from pathlib import Path
import symtable
import unittest
from unittest.mock import patch

import jax
from jax.experimental import pallas as pl
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[5]
_KERNEL_B2_PATH = (
    _REPO_ROOT
    / "sglang_tpu"
    / "muse_prefill_kernels"
    / "moe_bridge_kernels"
    / "kernel_b2.py"
)


def _exact_b1_b2_int8_ref(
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
    *,
    sub_n: int,
    row_range: tuple[int, int] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Pure-JAX reference matching B1_B2_FAST=1 strip_w=256 / emit_fp8_gmm=False."""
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
    r0, r1 = (0, t_loc) if row_range is None else row_range
    a_slice = attn_s[r0:r1]
    s_slice = stream_s[r0:r1]
    out_rows = r1 - r0
    b1_vecs, bias_t, w_hi, _ = prepare_b1_static_inputs(
        alpha_a, beta_a, pffn_w, bias, w_r, router_mode="bf16_hilo_pre"
    )
    b2_vecs = prepare_b2_static_inputs(wp_sc, pe_w)

    a_f32 = a_slice.astype(jnp.float32)
    sq_a = jnp.zeros((out_rows, 128), dtype=jnp.float32)
    for c0 in range(0, h_dim, 256):
        a_k = a_f32[:, c0 : c0 + 256]
        sq_a = sq_a + vpu_tree_sum_128(a_k * a_k)
    inv_a = jax.lax.rsqrt(
        jnp.sum(sq_a, axis=1, keepdims=True) * jnp.float32(1.0 / h_dim) + jnp.float32(1e-8)
    )

    smid = jnp.zeros((out_rows, h_dim), dtype=jnp.float32)
    sq_m = jnp.zeros((out_rows, 128), dtype=jnp.float32)
    g_am = jnp.zeros((out_rows, 128), dtype=jnp.float32)
    for c0 in range(0, h_dim, 256):
        branch_s = (a_f32[:, c0 : c0 + 256] * inv_a).astype(jnp.bfloat16).astype(jnp.float32)
        sm_s = b1_vecs[0:1, c0 : c0 + 256] * s_slice[:, c0 : c0 + 256] + b1_vecs[1:2, c0 : c0 + 256] * branch_s
        smid = smid.at[:, c0 : c0 + 256].set(sm_s)
        sq_m = sq_m + vpu_tree_sum_128(sm_s * sm_s)
        g_am = jnp.maximum(g_am, vpu_tree_max_128(jnp.abs(sm_s * b1_vecs[2:3, c0 : c0 + 256])))
    inv_m = jax.lax.rsqrt(
        jnp.sum(sq_m, axis=1, keepdims=True) * jnp.float32(1.0 / h_dim) + jnp.float32(1e-5)
    )
    r_amax = jnp.max(g_am, axis=1, keepdims=True) * inv_m
    r_sc_x = jnp.where(r_amax == 0, 0.0, r_amax * jnp.float32(1.0 / 448.0))
    r_inv_sc = jnp.where(r_amax == 0, 0.0, jnp.float32(448.0) / jnp.maximum(r_amax, jnp.float32(1e-12)))

    r_fp8 = jnp.zeros((out_rows, h_dim), dtype=jnp.float8_e4m3fn)
    logits = jnp.zeros((out_rows, n_exp), dtype=jnp.float32)
    for c0 in range(0, h_dim, 256):
        r_f32 = smid[:, c0 : c0 + 256] * inv_m * b1_vecs[2:3, c0 : c0 + 256]
        r_bf16 = r_f32.astype(jnp.bfloat16)
        r_fp8 = r_fp8.at[:, c0 : c0 + 256].set(
            jnp.clip(r_f32 * r_inv_sc, -448.0, 448.0).astype(jnp.float8_e4m3fn)
        )
        r_lo = (r_f32 - r_bf16.astype(jnp.float32)).astype(jnp.bfloat16)
        hl = jnp.dot(
            jnp.concatenate([r_bf16, r_lo], axis=0),
            w_hi[c0 : c0 + 256, :],
            preferred_element_type=jnp.float32,
        )
        logits = logits + hl[:out_rows, :] + hl[out_rows:, :]

    sc = jax.nn.sigmoid(logits * jnp.float32(0.17677669529663687))
    cur = sc + bias_t[:, 0:1].T
    iota_e = jax.lax.broadcasted_iota(jnp.int32, (out_rows, n_exp), 1)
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

    u_bf16_buf = jnp.zeros((out_rows, he_dim), dtype=jnp.bfloat16)
    sq_pe = jnp.zeros((out_rows, 128), dtype=jnp.float32)
    for nc0 in range(0, he_dim, sub_n):
        acc = jnp.dot(r_fp8, wp_fp8[:, nc0 : nc0 + sub_n], preferred_element_type=jnp.float32)
        u_sub = (acc * (r_sc_x * b2_vecs[0:1, nc0 : nc0 + sub_n])).astype(jnp.bfloat16)
        u_bf16_buf = u_bf16_buf.at[:, nc0 : nc0 + sub_n].set(u_sub)
        for k2 in range(0, sub_n, 256):
            u_f32_k = u_sub[:, k2 : k2 + 256].astype(jnp.float32)
            sq_pe = sq_pe + vpu_tree_sum_128(u_f32_k * u_f32_k)
    inv_pe = jax.lax.rsqrt(
        jnp.sum(sq_pe, axis=1, keepdims=True) * jnp.float32(1.0 / he_dim) + jnp.float32(1e-5)
    )
    x_norm = (
        u_bf16_buf.astype(jnp.float32) * inv_pe * b2_vecs[1:2, :]
    ).astype(jnp.bfloat16)
    amax_pe = vpu_tree_max_128(jnp.abs(x_norm.astype(jnp.float32)))
    row_amax = jnp.max(amax_pe, axis=1, keepdims=True)
    row_sc = (row_amax * jnp.float32(1.0 / 127.0)).astype(jnp.bfloat16)
    row_sc = jnp.where(row_amax == 0, jnp.zeros_like(row_sc), row_sc)
    inv_sc = jnp.where(
        row_amax == 0,
        jnp.zeros_like(row_amax),
        jnp.float32(127.0) / jnp.maximum(row_amax, jnp.float32(1e-12)),
    ).astype(jnp.bfloat16)
    sc_u16 = jax.lax.bitcast_convert_type(row_sc, jnp.uint16).astype(jnp.int32)
    lo_i8 = (sc_u16 & jnp.int32(0xFF)).astype(jnp.int8)
    hi_i8 = ((sc_u16 >> 8) & jnp.int32(0xFF)).astype(jnp.int8)
    lane = jax.lax.broadcasted_iota(jnp.int32, (out_rows, 128), 1)
    sc_pad = jnp.where(lane < 64, jnp.broadcast_to(lo_i8, (out_rows, 128)), jnp.broadcast_to(hi_i8, (out_rows, 128)))
    x_i8 = jnp.rint(x_norm * inv_sc).astype(jnp.int8)
    out_i8 = jnp.concatenate([x_i8, sc_pad], axis=1)
    return out_i8, smid, ids_u8, ws_norm


class TestMuseW9B12P12Ep4k(unittest.TestCase):
    def test_kernel_b2_ast_compile_and_symtable(self) -> None:
        src = _KERNEL_B2_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(_KERNEL_B2_PATH))
        compile(tree, str(_KERNEL_B2_PATH), "exec")
        bset = set(dir(builtins)) | {
            "__name__", "__file__", "__doc__", "__package__", "__spec__", "__annotations__", "__class__",
        }

        def _bound(tbl: symtable.SymbolTable) -> set[str]:
            return {
                s.get_name()
                for s in tbl.get_symbols()
                if s.is_assigned() or s.is_imported() or s.is_parameter() or s.is_declared_global() or s.is_namespace()
            }

        unbound: list[str] = []
        root = symtable.symtable(src, str(_KERNEL_B2_PATH), "exec")

        def _walk(tbl: symtable.SymbolTable, path: str, rb: set[str], eb: set[str]) -> None:
            lb = _bound(tbl)
            avail = rb | eb | lb | bset
            for sym in tbl.get_symbols():
                n = sym.get_name()
                if sym.is_global() and n not in rb and n not in bset:
                    unbound.append(f"{path}:{n}")
                elif sym.is_free() and n not in eb and n not in avail:
                    unbound.append(f"{path}:{n}")
            ne = eb | (lb if tbl.get_type() == "function" else ({"__class__"} if tbl.get_type() == "class" else set()))
            for ch in tbl.get_children():
                _walk(ch, f"{path}:{ch.get_name()}", rb, ne)

        _walk(root, "kernel_b2", _bound(root), set())
        self.assertEqual(unbound, [])

    def test_chunked_p12_ep4k_0ulp_parity_eager_race_checked(self) -> None:
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.kernel_b2 import (
            pallas_fused_b1_b2_wpool_quant,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        real_pc = pl.pallas_call
        seen_names: list[str] = []

        def _eager_interp(*args, **kwargs):
            seen_names.append(str(kwargs.get("name", "")))
            kwargs["interpret"] = pltpu.InterpretParams(
                dma_execution_mode="eager",
                detect_races=True,
                uninitialized_memory="nan",
            )
            return real_pc(*args, **kwargs)

        rng = np.random.default_rng(20261221)
        h_dim, he_dim, n_exp = 8192, 4096, 256
        aa = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), dtype=jnp.float32)
        ba = jnp.asarray(rng.uniform(-0.5, 0.5, (h_dim,)), dtype=jnp.float32)
        pf = jnp.asarray(rng.normal(0.0, 0.1, (h_dim,)), dtype=jnp.bfloat16)
        wr = jnp.asarray(rng.normal(0.0, 0.1, (h_dim, n_exp)), dtype=jnp.bfloat16)
        eb = jnp.asarray(rng.normal(0.0, 0.02, (n_exp,)), dtype=jnp.float32)
        wp = jnp.asarray(rng.normal(0.0, 0.3, (h_dim, he_dim)), dtype=jnp.float8_e4m3fn)
        wps = jnp.asarray(rng.uniform(0.01, 0.1, (he_dim,)), dtype=jnp.float32)
        pew = jnp.asarray(rng.normal(0.0, 0.1, (he_dim,)), dtype=jnp.bfloat16)

        cases = (
            (512, (0, 512), 2048, "_p12r64w512_ep4k", True),
            (768, (0, 768), 2048, "_ep4k", False),
            (1024, (0, 1024), 2048, "_p12r128w512_ep4k", True),
            (1536, (0, 1536), 1024, "_p12r128w512_ep4k", True),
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
                for t_loc, rr, exp_sn, exp_sfx, has_p12_512 in cases:
                    with self.subTest(t_loc=t_loc, rr=rr):
                        att_np = rng.normal(0.0, 0.3, (t_loc, h_dim)).astype(np.float32)
                        stm_np = rng.normal(0.0, 0.5, (t_loc, h_dim)).astype(np.float32)
                        att_np[0, :] = 0.0
                        stm_np[0, :] = 0.0
                        att_np[1, :512] = 1e3
                        stm_np[2, :] = 1e-6
                        att = jnp.asarray(att_np, dtype=jnp.bfloat16)
                        stm = jnp.asarray(stm_np, dtype=jnp.float32)

                        ref_out = jax.jit(
                            lambda a, s: _exact_b1_b2_int8_ref(
                                a, s, aa, ba, pf, wr, eb, wp, wps, pew,
                                sub_n=exp_sn, row_range=rr,
                            )
                        )(att, stm)

                        with (
                            patch.dict(
                                os.environ,
                                {
                                    "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
                                    "SGLANG_TPU_MUSE_KERNEL_B1_B2_PREPACK": "1",
                                    "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
                                    "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
                                },
                                clear=False,
                            ),
                            patch.object(pl, "pallas_call", _eager_interp),
                        ):
                            seen_names.clear()
                            got_out = pallas_fused_b1_b2_wpool_quant(
                                att, stm, aa, ba, pf, wr, eb, wp, wps, pew,
                                router_mode="bf16_hilo_pre",
                                fp8_wpool=True,
                                row_range=rr,
                                full_stream_mid=True,
                                topk=8,
                                stream_bf16=False,
                                emit_fp8_gmm=False,
                            )
                            self.assertEqual(len(seen_names), 1)
                            self.assertIn(exp_sfx, seen_names[0])
                            if not has_p12_512:
                                self.assertNotIn("_p12r", seen_names[0])

                        for oi, (r_a, g_a) in enumerate(zip(ref_out, got_out)):
                            dt = (
                                np.int8
                                if r_a.dtype == jnp.int8
                                else (
                                    np.uint8
                                    if r_a.dtype == jnp.uint8
                                    else (np.uint16 if r_a.dtype == jnp.bfloat16 else np.uint32)
                                )
                            )
                            neq = int(np.count_nonzero(np.asarray(r_a).view(dt) != np.asarray(g_a).view(dt)))
                            self.assertEqual(neq, 0, f"t={t_loc} rr={rr} out[{oi}] neq={neq}")
        finally:
            jax.clear_caches()
            gc.collect()

    def test_tpu7x_aot_scoping_and_isolation(self) -> None:
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.kernel_b2 import (
            pallas_fused_b1_b2_wpool_quant,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        shd0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
        sd = jax.ShapeDtypeStruct
        h_dim, he_dim, n_exp = 8192, 4096, 256

        aot_cases = (
            (512, (0, 512), "1", False, "_p12r64w512_ep4k", True),
            (768, (0, 768), "1", False, "_ep4k", False),
            (1024, (0, 1024), "1", False, "_p12r128w512_ep4k", True),
            (1536, (0, 1536), "1", False, "_p12r128w512_ep4k", True),
            (1024, (0, 1024), "0", False, None, False),
            (1024, (0, 1024), "1", True, None, False),
        )
        try:
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
            ):
                for t_loc, rr, fast_f, emit_fp8, exp_sfx, has_p12 in aot_cases:
                    with self.subTest(t_loc=t_loc, fast=fast_f, emit_fp8=emit_fp8):
                        with patch.dict(
                            os.environ,
                            {
                                "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": fast_f,
                                "SGLANG_TPU_MUSE_KERNEL_B1_B2_PREPACK": "1",
                                "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
                                "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
                            },
                            clear=False,
                        ):
                            jax.clear_caches()
                            low = (
                                jax.jit(
                                    lambda a, s, aa, ba, pf, wr, bi, wp, wps, pe, _rr=rr, _ef=emit_fp8: (
                                        pallas_fused_b1_b2_wpool_quant(
                                            a, s, aa, ba, pf, wr, bi, wp, wps, pe,
                                            router_mode="bf16_hilo_pre",
                                            fp8_wpool=True,
                                            row_range=_rr,
                                            full_stream_mid=True,
                                            topk=8,
                                            stream_bf16=False,
                                            emit_fp8_gmm=_ef,
                                            static_fp8_scale=0.0,
                                        )
                                    )
                                )
                                .trace(
                                    sd((t_loc, h_dim), jnp.bfloat16, sharding=shd0),
                                    sd((t_loc, h_dim), jnp.float32, sharding=shd0),
                                    sd((h_dim,), jnp.float32, sharding=shd0),
                                    sd((h_dim,), jnp.float32, sharding=shd0),
                                    sd((h_dim,), jnp.bfloat16, sharding=shd0),
                                    sd((h_dim, n_exp), jnp.bfloat16, sharding=shd0),
                                    sd((n_exp,), jnp.float32, sharding=shd0),
                                    sd((h_dim, he_dim), jnp.float8_e4m3fn, sharding=shd0),
                                    sd((he_dim,), jnp.float32, sharding=shd0),
                                    sd((he_dim,), jnp.bfloat16, sharding=shd0),
                                )
                                .lower(lowering_platforms=("tpu",))
                            )
                            hlo = low.as_text("stablehlo")
                            if exp_sfx is not None:
                                self.assertIn(exp_sfx, hlo)
                                if not has_p12:
                                    self.assertNotIn("_p12r", hlo)
                            else:
                                self.assertNotIn("_p12r", hlo)
                                self.assertNotIn("_ep4k", hlo)
                            ma = low.compile().memory_analysis()
                            imem = int(getattr(ma, "generated_code_size_in_bytes", -1))
                            self.assertGreater(imem, 0)
                            del low
                            jax.clear_caches()
                            gc.collect()
        finally:
            jax.clear_caches()
            gc.collect()


if __name__ == "__main__":
    unittest.main()
