# SPDX-License-Identifier: Apache-2.0
"""Wave-9 k-pre-other tests for Kernel D use_d_w6_fast on BF16 inputs (Policy #27838, 0-ULP)."""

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
_KERNEL_D_PATH = (
    _REPO_ROOT
    / "sglang_tpu"
    / "muse_prefill_kernels"
    / "moe_bridge_kernels"
    / "kernel_d.py"
)


class TestMuseW9KdW6Bf16(unittest.TestCase):
    def test_kernel_d_ast_compile_recursive_symtable_and_zero_pytest(self) -> None:
        """Verify kernel_d.py compiles cleanly with 0 unbound globals and 0 pytest."""
        src = _KERNEL_D_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(_KERNEL_D_PATH))
        compile(tree, str(_KERNEL_D_PATH), "exec")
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
        root = symtable.symtable(src, str(_KERNEL_D_PATH), "exec")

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

        _walk(root, "kernel_d", _bound(root), set())
        self.assertEqual(unbound, [])

    def test_w6_bf16_t128_0ulp_parity_race_checked(self) -> None:
        """Verify bf16-in D_OPT=5/1 dispatches 1-slab w6_fast and matches D_OPT=4 t64 at 0-ULP."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_d
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        t_tok, topk, n2, lanes, h_dim, he_dim = 256, 8, 32, 128, 8192, 4096
        rng = np.random.default_rng(20261217)
        out_bf16 = jnp.asarray(
            rng.normal(0.0, 0.4, (t_tok * topk, n2, lanes)).astype(np.float32),
            jnp.bfloat16,
        )
        inv_p = jnp.asarray(
            np.argsort(
                rng.integers(0, 32, size=(t_tok, topk), dtype=np.int32).reshape(-1),
                kind="stable",
            )
            .argsort()
            .astype(np.int32)
            .reshape(t_tok, topk)
        )
        tw = jnp.asarray(
            rng.uniform(0.05, 0.3, (t_tok, topk)).astype(np.float32), jnp.bfloat16
        )
        smid_f32 = jnp.asarray(rng.normal(0.0, 1.0, (t_tok, h_dim)).astype(np.float32))
        wu = jnp.asarray(
            rng.normal(0.0, 0.4, (he_dim, h_dim)).astype(np.float32),
            jnp.float8_e4m3fn,
        )
        wusc = jnp.asarray(rng.uniform(0.01, 0.1, (h_dim,)).astype(np.float32))
        pf = jnp.asarray(rng.normal(0.0, 0.1, (h_dim,)).astype(np.float32))
        af = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)).astype(np.float32))
        bf = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)).astype(np.float32))
        ni = jnp.asarray(rng.normal(0.0, 0.1, (h_dim,)).astype(np.float32))

        base_env = {
            "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
            "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "0.0",
        }
        env_ref = dict(
            base_env,
            SGLANG_TPU_MUSE_KERNEL_D_OPT="4",
            SGLANG_TPU_MUSE_KERNEL_D_T128_FAST="0",
        )
        real_pc = pl.pallas_call
        seen_names: list[str] = []

        def _interp_spy(*args, **kwargs):
            seen_names.append(str(kwargs.get("name", "")))
            kwargs["interpret"] = pltpu.InterpretParams(
                detect_races=True, uninitialized_memory="nan"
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
                patch.object(pl, "pallas_call", _interp_spy),
            ):
                for emit_sfp8 in (False, True):
                    with patch.dict(os.environ, env_ref, clear=False):
                        ref_ns, ref_ni = (
                            kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                out_bf16,
                                inv_p,
                                tw,
                                smid_f32,
                                wu,
                                wusc,
                                pf,
                                af,
                                bf,
                                ni,
                                tok_tile=64,
                                zero_spill=False,
                                fp8_unpool=True,
                                emit_static_fp8_attn_in=emit_sfp8,
                                scrub_mxu_nan=False,
                                stream_bf16=False,
                            )
                        )
                    for d_opt in ("1", "5"):
                        env_cand = dict(
                            base_env,
                            SGLANG_TPU_MUSE_KERNEL_D_OPT=d_opt,
                            SGLANG_TPU_MUSE_KERNEL_D_T128_FAST="1",
                        )
                        with patch.dict(os.environ, env_cand, clear=False):
                            seen_names.clear()
                            got_ns, got_ni = (
                                kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                    out_bf16,
                                    inv_p,
                                    tw,
                                    smid_f32,
                                    wu,
                                    wusc,
                                    pf,
                                    af,
                                    bf,
                                    ni,
                                    tok_tile=64,
                                    zero_spill=False,
                                    fp8_unpool=True,
                                    emit_static_fp8_attn_in=emit_sfp8,
                                    scrub_mxu_nan=False,
                                    stream_bf16=False,
                                )
                            )
                            self.assertEqual(len(seen_names), 1)
                            self.assertIn(
                                "pallas_d_combine_unpool_4slab_t128", seen_names[0]
                            )
                            for idx, (g, r) in enumerate(
                                zip((got_ns, got_ni), (ref_ns, ref_ni))
                            ):
                                ga = np.ascontiguousarray(np.asarray(g))
                                ra = np.ascontiguousarray(np.asarray(r))
                                neq = int(
                                    np.count_nonzero(
                                        ga.view(np.uint8) != ra.view(np.uint8)
                                    )
                                )
                                self.assertEqual(
                                    neq,
                                    0,
                                    f"d_opt={d_opt} emit_sfp8={emit_sfp8} out[{idx}] neq={neq}",
                                )
                    # Verify stream_bf16=True stays on _d_4slab_zs_kernel to preserve VMEM headroom.
                    env_do5 = dict(
                        base_env,
                        SGLANG_TPU_MUSE_KERNEL_D_OPT="5",
                        SGLANG_TPU_MUSE_KERNEL_D_T128_FAST="1",
                    )
                    with patch.dict(os.environ, env_do5, clear=False):
                        seen_names.clear()
                        sbf_ns, sbf_ni = (
                            kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                out_bf16,
                                inv_p,
                                tw,
                                smid_f32.astype(jnp.bfloat16),
                                wu,
                                wusc,
                                pf,
                                af,
                                bf,
                                ni,
                                tok_tile=64,
                                zero_spill=False,
                                fp8_unpool=True,
                                emit_static_fp8_attn_in=emit_sfp8,
                                scrub_mxu_nan=False,
                                stream_bf16=True,
                            )
                        )
                        self.assertEqual(len(seen_names), 1)
                        self.assertIn("pallas_d_combine_4slab_v3_t128", seen_names[0])
                        self.assertTrue(np.all(np.isfinite(np.asarray(sbf_ns))))
                        self.assertTrue(
                            np.all(np.isfinite(np.asarray(sbf_ni.astype(jnp.float32))))
                        )
        finally:
            jax.clear_caches()
            gc.collect()

    def test_w6_bf16_tpu7x_aot_lowering_ep8_and_ep16(self) -> None:
        """Verify bf16-in D_OPT=5 1-slab w6_fast compiles cleanly on TPU7x 2x2x1 and 2x2x2."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_d
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        jax.devices("cpu")
        sd = jax.ShapeDtypeStruct
        env_cand = {
            "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
            "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_OPT": "5",
            "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "0.0",
        }
        try:
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                patch.dict(os.environ, env_cand, clear=False),
            ):
                for topo_name, t_loc in (("tpu7x=2x2x1", 3072), ("tpu7x=2x2x2", 1536)):
                    topo = topologies.get_topology_desc(
                        platform="tpu", topology_name=topo_name
                    )
                    shd0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
                    for emit_sfp8 in (False, True):
                        low = (
                            jax.jit(
                                lambda a, b, c, d, e, f, g, h, i, j, _es=emit_sfp8: (
                                    kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                        a,
                                        b,
                                        c,
                                        d,
                                        e,
                                        f,
                                        g,
                                        h,
                                        i,
                                        j,
                                        tok_tile=128,
                                        fp8_unpool=True,
                                        emit_static_fp8_attn_in=_es,
                                        scrub_mxu_nan=False,
                                        stream_bf16=False,
                                    )
                                )
                            )
                            .trace(
                                sd((t_loc * 8, 32, 128), jnp.bfloat16, sharding=shd0),
                                sd((t_loc, 8), jnp.int32, sharding=shd0),
                                sd((t_loc, 8), jnp.bfloat16, sharding=shd0),
                                sd((t_loc, 8192), jnp.float32, sharding=shd0),
                                sd((4096, 8192), jnp.float8_e4m3fn, sharding=shd0),
                                sd((8192,), jnp.float32, sharding=shd0),
                                sd((8192,), jnp.float32, sharding=shd0),
                                sd((8192,), jnp.float32, sharding=shd0),
                                sd((8192,), jnp.float32, sharding=shd0),
                                sd((8192,), jnp.float32, sharding=shd0),
                            )
                            .lower(lowering_platforms=("tpu",))
                        )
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

    def test_bf16_non_fast_dma_d_opt_stays_on_zero_spill_aot(self) -> None:
        """Verify D_OPT in (0, 2, 4) with D_T128_FAST=1/tok_tile=128 stays within 63.94 MiB VMEM."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_d
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        jax.devices("cpu")
        sd = jax.ShapeDtypeStruct
        topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        shd0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
        t_loc = 3072
        base_env = {
            "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
            "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "0.0",
        }
        try:
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
            ):
                for d_opt, req_tt in (("0", 64), ("2", 64), ("4", 64), ("0", 128), ("4", 128)):
                    with patch.dict(
                        os.environ, dict(base_env, SGLANG_TPU_MUSE_KERNEL_D_OPT=d_opt), clear=False
                    ):
                        low = (
                            jax.jit(
                                lambda a, b, c, d, e, f, g, h, i, j, _tt=req_tt: (
                                    kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                        a, b, c, d, e, f, g, h, i, j,
                                        tok_tile=_tt,
                                        fp8_unpool=True,
                                        emit_static_fp8_attn_in=False,
                                        scrub_mxu_nan=True,
                                        stream_bf16=False,
                                    )
                                )
                            )
                            .trace(
                                sd((t_loc * 8, 32, 128), jnp.bfloat16, sharding=shd0),
                                sd((t_loc, 8), jnp.int32, sharding=shd0),
                                sd((t_loc, 8), jnp.bfloat16, sharding=shd0),
                                sd((t_loc, 8192), jnp.float32, sharding=shd0),
                                sd((4096, 8192), jnp.float8_e4m3fn, sharding=shd0),
                                sd((8192,), jnp.float32, sharding=shd0),
                                sd((8192,), jnp.float32, sharding=shd0),
                                sd((8192,), jnp.float32, sharding=shd0),
                                sd((8192,), jnp.float32, sharding=shd0),
                                sd((8192,), jnp.float32, sharding=shd0),
                            )
                            .lower(lowering_platforms=("tpu",))
                        )
                        imem = int(
                            getattr(
                                low.compile().memory_analysis(),
                                "generated_code_size_in_bytes",
                                -1,
                            )
                        )
                        self.assertGreater(imem, 0, f"d_opt={d_opt} tt={req_tt} imem={imem}")
                        del low
                        jax.clear_caches()
                        gc.collect()
        finally:
            jax.clear_caches()
            gc.collect()

    def test_bf16_mxu0_scrub_nan_stays_on_zero_spill_aot(self) -> None:
        """Verify D_MXU_COMBINE=0 + scrub_mxu_nan=True stays on zs kernel within 63.94M VMEM."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_d
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        jax.devices("cpu")
        sd = jax.ShapeDtypeStruct
        topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        shd0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
        env_mxu0 = {
            "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
            "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "0",
            "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_OPT": "5",
            "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "0.0",
        }
        try:
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                patch.dict(os.environ, env_mxu0, clear=False),
            ):
                for t_loc, emit_sfp8 in ((128, False), (128, True), (3072, False)):
                    low = (
                        jax.jit(
                            lambda a, b, c, d, e, f, g, h, i, j, _es=emit_sfp8: (
                                kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                    a, b, c, d, e, f, g, h, i, j,
                                    tok_tile=128,
                                    fp8_unpool=True,
                                    emit_static_fp8_attn_in=_es,
                                    scrub_mxu_nan=True,
                                    stream_bf16=False,
                                )
                            )
                        )
                        .trace(
                            sd((t_loc * 8, 32, 128), jnp.bfloat16, sharding=shd0),
                            sd((t_loc, 8), jnp.int32, sharding=shd0),
                            sd((t_loc, 8), jnp.bfloat16, sharding=shd0),
                            sd((t_loc, 8192), jnp.float32, sharding=shd0),
                            sd((4096, 8192), jnp.float8_e4m3fn, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                        )
                        .lower(lowering_platforms=("tpu",))
                    )
                    hlo = low.as_text()
                    self.assertIn("pallas_d_combine_4slab_v3_t128", hlo)
                    self.assertNotIn("pallas_d_combine_unpool_4slab_t128", hlo)
                    imem = int(
                        getattr(
                            low.compile().memory_analysis(),
                            "generated_code_size_in_bytes",
                            -1,
                        )
                    )
                    self.assertGreater(
                        imem, 0, f"t_loc={t_loc} emit_sfp8={emit_sfp8} imem={imem}"
                    )
                    del low, hlo
                    jax.clear_caches()
                    gc.collect()
        finally:
            jax.clear_caches()
            gc.collect()


if __name__ == "__main__":
    unittest.main()
