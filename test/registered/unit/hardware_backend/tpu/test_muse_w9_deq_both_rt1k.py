# SPDX-License-Identifier: Apache-2.0
"""Wave-9 k-pre-other tests for packed-scale dequant_both_halves_gmm_layout rt<=1536 v56/v60 (0-ULP)."""

from __future__ import annotations

import ast
import builtins
import gc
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


def _pack_bf16_scales(
    vals: np.ndarray, scales_bf16: jnp.ndarray
) -> jnp.ndarray:
    ep_sz, tok, he_dim = vals.shape
    arr = np.empty((ep_sz, tok, he_dim + 128), dtype=np.int8)
    arr[:, :, :he_dim] = vals
    sc_u16 = np.asarray(jax.lax.bitcast_convert_type(scales_bf16, jnp.uint16))
    arr[:, :, he_dim : he_dim + 64] = (sc_u16 & 0xFF).astype(np.int8)
    arr[:, :, he_dim + 64 : he_dim + 128] = ((sc_u16 >> 8) & 0xFF).astype(np.int8)
    return jnp.asarray(arr, jnp.int8)


class TestMuseW9DeqBothRt1k(unittest.TestCase):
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

    def test_dequant_both_halves_rt1k_rt1536_0ulp_race_checked(self) -> None:
        """Verify row_tile=768/1024/1536 & vmem 56/60 MiB pass race+NaN Interpret at 0-ULP."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_b2
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        rng = np.random.default_rng(2026121803)
        real_pc = pl.pallas_call
        seen: list[tuple[tuple[int, int, int], int]] = []

        def _interp_spy(*args, **kwargs):
            cp = kwargs["compiler_params"]
            seen.append(
                (tuple(int(x) for x in kwargs["grid"]), int(cp.vmem_limit_bytes))
            )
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
                ep_sz = 2
                for he_dim, half_tok, exp_num_rt, exp_vmem_mb in (
                    (4096, 768, 1, 56),
                    (4096, 1024, 1, 56),
                    (4096, 1536, 1, 60),
                    (4096, 2048, 2, 56),
                    (8192, 1024, 4, 32),
                ):
                    v0 = rng.integers(-128, 128, size=(ep_sz, half_tok, he_dim), dtype=np.int8)
                    v1 = rng.integers(-128, 128, size=(ep_sz, half_tok, he_dim), dtype=np.int8)
                    sc0_f32 = rng.uniform(0.01, 0.25, size=(ep_sz, half_tok, 1)).astype(np.float32)
                    sc1_f32 = rng.uniform(0.01, 0.25, size=(ep_sz, half_tok, 1)).astype(np.float32)
                    sc0_f32[:, 0, 0] = 0.0
                    sc1_f32[:, 0, 0] = -0.25
                    if half_tok >= 4:
                        sc0_f32[:, 1, 0] = 1e-6
                        sc1_f32[:, 2, 0] = 100.0
                    sc0 = jnp.asarray(sc0_f32, jnp.bfloat16)
                    sc1 = jnp.asarray(sc1_f32, jnp.bfloat16)
                    a0 = _pack_bf16_scales(v0, sc0)
                    a1 = _pack_bf16_scales(v1, sc1)

                    got = kernel_b2.dequant_both_halves_gmm_layout(a0, None, a1, None)
                    self.assertEqual(
                        seen[-1], ((ep_sz, 2, exp_num_rt), exp_vmem_mb * 1024 * 1024)
                    )
                    ref_0 = (jnp.asarray(v0, jnp.bfloat16) * sc0).reshape(
                        ep_sz, 1, half_tok, he_dim // 128, 128
                    )
                    ref_1 = (jnp.asarray(v1, jnp.bfloat16) * sc1).reshape(
                        ep_sz, 1, half_tok, he_dim // 128, 128
                    )
                    ref = jnp.concatenate([ref_0, ref_1], axis=1)
                    neq = int(
                        np.count_nonzero(
                            np.asarray(got).view(np.uint16) != np.asarray(ref).view(np.uint16)
                        )
                    )
                    self.assertEqual(neq, 0, f"he={he_dim} half={half_tok} neq={neq}")
        finally:
            jax.clear_caches()
            gc.collect()

    def test_dequant_both_halves_rt1k_rt1536_tpu7x_aot_lowering(self) -> None:
        """Verify packed-scale rt<=1536 lowers cleanly on TPU7x 2x2x1 & 2x2x2."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_b2
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        jax.devices("cpu")
        sd = jax.ShapeDtypeStruct

        try:
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
            ):
                for topo_name, ep_sz in (("tpu7x=2x2x1", 8), ("tpu7x=2x2x2", 16)):
                    topo = topologies.get_topology_desc(
                        platform="tpu", topology_name=topo_name
                    )
                    shd0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
                    for he_dim, half_tok in (
                        (4096, 512),
                        (4096, 768),
                        (4096, 1024),
                        (4096, 1536),
                        (4096, 2048),
                        (8192, 1024),
                    ):
                        jax.clear_caches()
                        low = (
                            jax.jit(
                                lambda a, b: kernel_b2.dequant_both_halves_gmm_layout(
                                    a, None, b, None
                                )
                            )
                            .trace(
                                sd((ep_sz, half_tok, he_dim + 128), jnp.int8, sharding=shd0),
                                sd((ep_sz, half_tok, he_dim + 128), jnp.int8, sharding=shd0),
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
                        self.assertGreater(imem, 0, f"{topo_name} he={he_dim} half={half_tok}")
        finally:
            jax.clear_caches()
            gc.collect()


if __name__ == "__main__":
    unittest.main()
