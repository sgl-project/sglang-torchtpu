# SPDX-License-Identifier: Apache-2.0
"""Wave-9 k-pre-other tests for Kernel B2 nstream default bn=512 (4 MiB weight slab, 0-ULP)."""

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


class TestMuseW9B2Bn512(unittest.TestCase):
    def test_kernel_b2_ast_compile_recursive_symtable_and_zero_pytest(self) -> None:
        """Verify kernel_b2.py compiles cleanly with 0 unbound globals and 0 pytest."""
        src = _KERNEL_B2_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(_KERNEL_B2_PATH))
        compile(tree, str(_KERNEL_B2_PATH), "exec")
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
        root = symtable.symtable(src, str(_KERNEL_B2_PATH), "exec")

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

        _walk(root, "kernel_b2", _bound(root), set())
        self.assertEqual(unbound, [])

    def test_nstream_default_bn512_0ulp_parity_race_checked(self) -> None:
        """Verify default bn=512 matches explicit bn=1024 at strict 0-ULP with race checks."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_b2
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        rng = np.random.default_rng(20261218)
        h_dim, he_dim = 8192, 4096
        wp = jnp.asarray(
            rng.normal(0.0, 0.35, (h_dim, he_dim)).astype(np.float32),
            jnp.float8_e4m3fn,
        )
        wps = jnp.asarray(rng.uniform(0.01, 0.08, (he_dim,)).astype(np.float32))
        pe = jnp.asarray(rng.normal(0.0, 0.1, (he_dim,)).astype(np.float32))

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
                for t_rows, half_idx, m_pass in (
                    (256, None, 256),
                    (512, 1, 256),
                ):
                    rin = jnp.asarray(
                        rng.normal(0.0, 0.8, (t_rows, h_dim)).astype(np.float32),
                        jnp.bfloat16,
                    )
                    for fast_flag, exp_bn_tag in (("0", "_bn1024"), ("1", "_bn512_")):
                        for sw in ("0", "1"):
                            for pack_sc in (False, True):
                                env = {
                                    "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": fast_flag,
                                    "SGLANG_TPU_MUSE_KERNEL_B2_SINGLE_WRITE": sw,
                                }
                                with patch.dict(os.environ, env, clear=False):
                                    q_ref, s_ref = kernel_b2.pallas_wpool_prenorm_int8_quant_nstream(
                                        rin,
                                        wp,
                                        wps,
                                        pe,
                                        m_pass=m_pass,
                                        bn=1024,
                                        pack_bf16_sc=pack_sc,
                                        half_idx=half_idx,
                                    )
                                    seen_names.clear()
                                    q_def, s_def = kernel_b2.pallas_wpool_prenorm_int8_quant_nstream(
                                        rin,
                                        wp,
                                        wps,
                                        pe,
                                        m_pass=m_pass,
                                        pack_bf16_sc=pack_sc,
                                        half_idx=half_idx,
                                    )
                                    self.assertEqual(len(seen_names), 1)
                                    self.assertIn(exp_bn_tag, seen_names[0])
                                neq_q = int(np.count_nonzero(np.asarray(q_ref) != np.asarray(q_def)))
                                self.assertEqual(
                                    neq_q,
                                    0,
                                    f"t={t_rows} fast={fast_flag} sw={sw} pack={pack_sc} neq_q={neq_q}",
                                )
                                if pack_sc:
                                    self.assertIsNone(s_ref)
                                    self.assertIsNone(s_def)
                                else:
                                    neq_s = int(
                                        np.count_nonzero(
                                            np.asarray(s_ref).view(np.uint16)
                                            != np.asarray(s_def).view(np.uint16)
                                        )
                                    )
                                    self.assertEqual(
                                        neq_s,
                                        0,
                                        f"t={t_rows} fast={fast_flag} sw={sw} pack={pack_sc} neq_s={neq_s}",
                                    )
        finally:
            jax.clear_caches()
            gc.collect()

    def test_nstream_default_bn512_tpu7x_aot_lowering(self) -> None:
        """Verify default bn=512 lowers and compiles cleanly on TPU7x 2x2x1."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_b2
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        jax.devices("cpu")
        topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        shd0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
        sd = jax.ShapeDtypeStruct
        h_dim, he_dim = 8192, 4096

        try:
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
            ):
                for fast_flag, exp_bn_tag in (("0", "_bn1024"), ("1", "_bn512_")):
                    env_cur = {
                        "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": fast_flag,
                        "SGLANG_TPU_MUSE_KERNEL_B2_SINGLE_WRITE": "1",
                    }
                    with patch.dict(os.environ, env_cur, clear=False):
                        for out_rows in (512, 1024):
                            for pack_sc in (False, True):
                                jax.clear_caches()
                                low = (
                                    jax.jit(
                                        lambda x, w, s, p, _ps=pack_sc: (
                                            kernel_b2.pallas_wpool_prenorm_int8_quant_nstream(
                                                x, w, s, p, m_pass=1024, pack_bf16_sc=_ps
                                            )[0]
                                        )
                                    )
                                    .trace(
                                        sd((out_rows, h_dim), jnp.bfloat16, sharding=shd0),
                                        sd((h_dim, he_dim), jnp.float8_e4m3fn, sharding=shd0),
                                        sd((he_dim,), jnp.float32, sharding=shd0),
                                        sd((he_dim,), jnp.float32, sharding=shd0),
                                    )
                                    .lower(lowering_platforms=("tpu",))
                                )
                                hlo = low.as_text("stablehlo")
                                self.assertIn(
                                    exp_bn_tag,
                                    hlo,
                                    f"fast={fast_flag} out_rows={out_rows} pack={pack_sc}",
                                )
                                imem = int(
                                    getattr(
                                        low.compile().memory_analysis(),
                                        "generated_code_size_in_bytes",
                                        -1,
                                    )
                                )
                                self.assertGreater(
                                    imem,
                                    0,
                                    f"fast={fast_flag} out_rows={out_rows} pack={pack_sc}",
                                )
        finally:
            jax.clear_caches()
            gc.collect()


if __name__ == "__main__":
    unittest.main()
