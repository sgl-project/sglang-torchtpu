# SPDX-License-Identifier: Apache-2.0
"""Wave-9 k-pre-other tests for Kernel B1 Pass-3 strip_w=512 (0-ULP)."""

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
_KERNEL_B1_PATH = (
    _REPO_ROOT
    / "sglang_tpu"
    / "muse_prefill_kernels"
    / "moe_bridge_kernels"
    / "kernel_b1.py"
)


def _exact_b1_p3sw512_ref(
    attn_s: jax.Array,
    stream_s: jax.Array,
    alpha_a: jax.Array,
    beta_a: jax.Array,
    pffn_w: jax.Array,
    w_r: jax.Array,
    bias: jax.Array,
    *,
    router_mode: str = "bf16_hilo_pre",
    use_fast: bool = True,
    post_norm_eps: float = 1e-8,
    rms_eps: float = 1e-5,
    router_multiplier: float = 0.17677669529663687,
    route_scale: float = 1.0,
    route_eps: float = 1e-15,
    topk: int = 8,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact pure-JAX reference matching Kernel B1 Pass 1/2 strip_w and Pass 3 p3_sw=512."""
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.kernel_b1 import (
        prepare_b1_static_inputs,
        vpu_tree_sum_128,
    )

    t_loc, h_dim = attn_s.shape
    num_experts = w_r.shape[1]
    hilo_pre = router_mode == "bf16_hilo_pre"
    bf16_pre = router_mode == "bf16_pre"
    prep_mode = "bf16_hilo_pre" if (hilo_pre or bf16_pre) else router_mode
    rmode = "bf16" if bf16_pre else ("bf16_hilo" if hilo_pre else router_mode)
    skip_zero_wlo = (hilo_pre or bf16_pre) and (use_fast or w_r.shape[0] == h_dim)
    w_lo_off = h_dim if (hilo_pre and not skip_zero_wlo) else 0

    vecs, bias_t, w_hi, w_lo = prepare_b1_static_inputs(
        alpha_a, beta_a, pffn_w, bias, w_r, router_mode=prep_mode
    )
    strip_w = 256 if use_fast else 2048
    p3_sw = 512 if (use_fast and h_dim % 512 == 0) else strip_w
    inv_h = jnp.float32(1.0 / float(h_dim))

    sq_a = jnp.zeros((t_loc, 128), dtype=jnp.float32)
    for c0 in range(0, h_dim, strip_w):
        a_s = attn_s[:, c0 : c0 + strip_w].astype(jnp.float32)
        sq_a = sq_a + vpu_tree_sum_128(a_s * a_s)
    inv_a = jax.lax.rsqrt(
        jnp.sum(sq_a, axis=1, keepdims=True) * inv_h + jnp.float32(post_norm_eps)
    )

    smid = jnp.zeros((t_loc, h_dim), dtype=jnp.float32)
    sq_m = jnp.zeros((t_loc, 128), dtype=jnp.float32)
    for c0 in range(0, h_dim, strip_w):
        a_s = attn_s[:, c0 : c0 + strip_w].astype(jnp.float32)
        branch_s = (a_s * inv_a).astype(jnp.bfloat16).astype(jnp.float32)
        sm_s = (
            vecs[0:1, c0 : c0 + strip_w] * stream_s[:, c0 : c0 + strip_w]
            + vecs[1:2, c0 : c0 + strip_w] * branch_s
        )
        smid = smid.at[:, c0 : c0 + strip_w].set(sm_s)
        sq_m = sq_m + vpu_tree_sum_128(sm_s * sm_s)
    inv_m = jax.lax.rsqrt(
        jnp.sum(sq_m, axis=1, keepdims=True) * inv_h + jnp.float32(rms_eps)
    )

    router_in = jnp.zeros((t_loc, h_dim), dtype=jnp.bfloat16)
    logits = jnp.zeros((t_loc, num_experts), dtype=jnp.float32)
    for c0 in range(0, h_dim, p3_sw):
        r_f32 = smid[:, c0 : c0 + p3_sw] * inv_m * vecs[2:3, c0 : c0 + p3_sw]
        r_bf16 = r_f32.astype(jnp.bfloat16)
        router_in = router_in.at[:, c0 : c0 + p3_sw].set(r_bf16)
        if rmode == "bf16_hilo":
            r_lo = (r_f32 - r_bf16.astype(jnp.float32)).astype(jnp.bfloat16)
            w_hi_sub = w_hi[c0 : c0 + p3_sw, :]
            if skip_zero_wlo:
                logits = (
                    logits
                    + jnp.dot(r_bf16, w_hi_sub, preferred_element_type=jnp.float32)
                    + jnp.dot(r_lo, w_hi_sub, preferred_element_type=jnp.float32)
                )
            else:
                w_lo_sub = w_lo[w_lo_off + c0 : w_lo_off + c0 + p3_sw, :]
                logits = (
                    logits
                    + jnp.dot(r_bf16, w_hi_sub, preferred_element_type=jnp.float32)
                    + jnp.dot(r_bf16, w_lo_sub, preferred_element_type=jnp.float32)
                    + jnp.dot(r_lo, w_hi_sub, preferred_element_type=jnp.float32)
                )
        else:
            logits = logits + jnp.dot(
                r_bf16, w_hi[c0 : c0 + p3_sw, :], preferred_element_type=jnp.float32
            )

    sc = jax.nn.sigmoid(logits * jnp.float32(router_multiplier))
    cur = sc + bias_t[:, 0:1].T
    iota = jax.lax.broadcasted_iota(jnp.int32, (t_loc, num_experts), 1)
    ids_list = []
    ws_list = []
    for _ in range(topk):
        top = jnp.max(cur, axis=1, keepdims=True)
        idx = jnp.min(
            jnp.where(cur == top, iota, jnp.int32(num_experts)),
            axis=1,
            keepdims=True,
        )
        m = iota == idx
        w_j = jnp.max(
            jnp.where(m, sc, jnp.float32(-jnp.inf)),
            axis=1,
            keepdims=True,
        )
        cur = jnp.where(m, jnp.float32(-jnp.inf), cur)
        ids_list.append(idx)
        ws_list.append(w_j)
    ids_u8 = jnp.concatenate(ids_list, axis=1).astype(jnp.uint8)
    ws_f32 = jnp.concatenate(ws_list, axis=1)
    ws_bf16 = (
        (ws_f32 / (jnp.sum(ws_f32, axis=1, keepdims=True) + jnp.float32(route_eps)))
        * jnp.float32(route_scale)
    ).astype(jnp.bfloat16)
    return router_in, smid, ids_u8, ws_bf16


class TestMuseW9B1P3Sw512(unittest.TestCase):
    def test_kernel_b1_ast_compile_recursive_symtable_and_zero_pytest(self) -> None:
        """Verify kernel_b1.py compiles cleanly with 0 unbound globals and 0 pytest."""
        src = _KERNEL_B1_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(_KERNEL_B1_PATH))
        compile(tree, str(_KERNEL_B1_PATH), "exec")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                self.assertTrue(all(a.name.split(".")[0] != "pytest" for a in node.names))
            elif isinstance(node, ast.ImportFrom):
                self.assertNotEqual((node.module or "").split(".")[0], "pytest")

        builtins_set = set(dir(builtins)) | {
            "__name__",
            "__file__",
            "__doc__",
            "__package__",
            "__spec__",
            "__annotations__",
            "__class__",
        }

        def _bound(tbl: symtable.SymbolTable) -> set[str]:
            return {
                s.get_name()
                for s in tbl.get_symbols()
                if s.is_assigned()
                or s.is_imported()
                or s.is_parameter()
                or s.is_declared_global()
                or s.is_namespace()
            }

        unbound: list[str] = []
        root = symtable.symtable(src, str(_KERNEL_B1_PATH), "exec")

        def _walk(
            tbl: symtable.SymbolTable, path: str, root_b: set[str], encl_b: set[str]
        ) -> None:
            loc_b = _bound(tbl)
            avail = root_b | encl_b | loc_b | builtins_set
            for sym in tbl.get_symbols():
                name = sym.get_name()
                if (
                    sym.is_global()
                    and name not in root_b
                    and name not in builtins_set
                ):
                    unbound.append(f"{path}:{name}")
                elif sym.is_free() and name not in encl_b and name not in avail:
                    unbound.append(f"{path}:{name}")
            next_encl = encl_b | (
                loc_b
                if tbl.get_type() == "function"
                else ({"__class__"} if tbl.get_type() == "class" else set())
            )
            for child in tbl.get_children():
                _walk(child, f"{path}:{child.get_name()}", root_b, next_encl)

        _walk(root, "kernel_b1", _bound(root), set())
        self.assertEqual(unbound, [])

    def test_b1_p3_sw512_0ulp_parity_race_checked(self) -> None:
        """Verify p3_sw=512 under B1_B2_FAST=1 matches pure-JAX 0-ULP with race/NaN checks."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_b1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        rng = np.random.default_rng(20261220)
        h_dim, n_exp = 8192, 256
        aa = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        ba = jnp.asarray(rng.uniform(-0.5, 0.5, (h_dim,)), jnp.float32)
        pf = jnp.asarray(rng.normal(0.0, 0.1, (h_dim,)), jnp.float32)
        eb = jnp.asarray(rng.normal(0.0, 0.05, (n_exp,)), jnp.float32)

        real_pc = pl.pallas_call
        seen_names: list[str] = []

        def _interp_spy(*args, **kwargs):
            seen_names.append(str(kwargs.get("name", "")))
            kwargs["interpret"] = pltpu.InterpretParams(
                dma_execution_mode="eager",
                detect_races=True,
                uninitialized_memory="nan",
            )
            return real_pc(*args, **kwargs)

        try:
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                jax.default_device(jax.devices("cpu")[0]),
            ):
                for t_loc, rmode, edge in (
                    (128, "bf16_hilo_pre", False),
                    (256, "bf16_hilo", True),
                    (256, "bf16_pre", False),
                    (256, "bf16", False),
                ):
                    att_np = rng.normal(0.0, 0.5, (t_loc, h_dim)).astype(np.float32)
                    stm_np = rng.normal(0.0, 0.5, (t_loc, h_dim)).astype(np.float32)
                    if edge:
                        att_np[0, :] = 0.0
                        stm_np[0, :] = 0.0
                        att_np[1, :512] = 1e3
                        stm_np[2, :] = 1e-6
                    att = jnp.asarray(att_np, jnp.bfloat16)
                    stm = jnp.asarray(stm_np, jnp.float32)
                    if rmode in ("bf16_hilo_pre", "bf16_pre"):
                        wr_base = jnp.asarray(
                            rng.normal(0.0, 0.05, (h_dim, n_exp)), jnp.bfloat16
                        )
                        wr = (
                            jnp.concatenate([wr_base, jnp.zeros_like(wr_base)], axis=0)
                            if rmode == "bf16_hilo_pre"
                            else wr_base
                        )
                    else:
                        wr = jnp.asarray(
                            rng.normal(0.0, 0.05, (h_dim, n_exp)), jnp.float32
                        )

                    for use_fast in (False, True):
                        ref_out = jax.jit(
                            lambda a, s, al, bt, p, w, e, _rm=rmode, _uf=use_fast: (
                                _exact_b1_p3sw512_ref(
                                    a, s, al, bt, p, w, e,
                                    router_mode=_rm, use_fast=_uf,
                                )
                            )
                        )(att, stm, aa, ba, pf, wr, eb)

                        with (
                            patch.dict(
                                os.environ,
                                {
                                    "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": (
                                        "1" if use_fast else "0"
                                    )
                                },
                                clear=False,
                            ),
                            patch.object(pl, "pallas_call", _interp_spy),
                        ):
                            seen_names.clear()
                            got_out = kernel_b1.pallas_postattn_res_prenorm_router_topk(
                                att, stm, aa, ba, pf, wr, eb, router_mode=rmode
                            )
                            self.assertEqual(len(seen_names), 1)
                            if use_fast:
                                self.assertIn("_f256_p3sw512", seen_names[0])
                            else:
                                self.assertNotIn("_f256", seen_names[0])
                                self.assertNotIn("_p3sw512", seen_names[0])

                        for oi, (r_a, g_a) in enumerate(zip(ref_out, got_out)):
                            dt = (
                                np.uint8
                                if r_a.dtype == jnp.uint8
                                else (
                                    np.uint16
                                    if r_a.dtype == jnp.bfloat16
                                    else np.uint32
                                )
                            )
                            neq = int(
                                np.count_nonzero(
                                    np.asarray(r_a).view(dt) != np.asarray(g_a).view(dt)
                                )
                            )
                            self.assertEqual(
                                neq,
                                0,
                                f"t={t_loc} rmode={rmode} fast={use_fast} out[{oi}] neq={neq}",
                            )
        finally:
            jax.clear_caches()
            gc.collect()

    def test_b1_p3_sw512_scoping_and_tpu7x_aot_lowering(self) -> None:
        """Verify p3_sw=512 scoping and TPU7x 2x2x1 AOT lowering."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_b1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        jax.devices("cpu")
        topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        shd0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
        sd = jax.ShapeDtypeStruct
        h_dim, n_exp = 8192, 256

        try:
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
            ):
                for fast_flag, t_loc in (
                    ("0", 512),
                    ("0", 1024),
                    ("1", 128),
                    ("1", 512),
                    ("1", 1024),
                    ("1", 2048),
                    ("1", 3072),
                ):
                    with patch.dict(
                        os.environ,
                        {"SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": fast_flag},
                        clear=False,
                    ):
                        jax.clear_caches()
                        low = (
                            jax.jit(
                                lambda a, s, aa, ba, pf, wr, eb: (
                                    kernel_b1.pallas_postattn_res_prenorm_router_topk(
                                        a, s, aa, ba, pf, wr, eb,
                                        router_mode="bf16_hilo_pre",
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
                            )
                            .lower(lowering_platforms=("tpu",))
                        )
                        hlo = low.as_text("stablehlo")
                        if fast_flag == "1":
                            self.assertIn("_f256_p3sw512", hlo)
                        else:
                            self.assertNotIn("_f256", hlo)
                            self.assertNotIn("_p3sw512", hlo)
                        imem = int(
                            getattr(
                                low.compile().memory_analysis(),
                                "generated_code_size_in_bytes",
                                -1,
                            )
                        )
                        self.assertGreater(imem, 0)
        finally:
            jax.clear_caches()
            gc.collect()


if __name__ == "__main__":
    unittest.main()
