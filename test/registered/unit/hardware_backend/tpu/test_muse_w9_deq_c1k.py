# SPDX-License-Identifier: Apache-2.0
"""Wave-9 k-pre-other tests for dequant_chunk_gmm_layout & dequant_both_halves_gmm_layout col_step=1024 (0-ULP)."""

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


def _pack_finite_bf16_scales(
    rng: np.random.Generator, ep_sz: int, tok: int, he_dim: int
) -> np.ndarray:
    arr = rng.integers(-120, 120, size=(ep_sz, tok, he_dim + 128), dtype=np.int8)
    sc_bf16 = jnp.asarray(
        rng.uniform(0.01, 0.25, size=(ep_sz, tok, 1)).astype(np.float32),
        jnp.bfloat16,
    )
    sc_u16 = np.asarray(jax.lax.bitcast_convert_type(sc_bf16, jnp.uint16))
    arr[:, :, he_dim : he_dim + 64] = (sc_u16 & 0xFF).astype(np.int8)
    arr[:, :, he_dim + 64 : he_dim + 128] = ((sc_u16 >> 8) & 0xFF).astype(np.int8)
    return arr


class TestMuseW9DeqC1k(unittest.TestCase):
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

    def test_dequant_chunk_and_both_halves_c1k_0ulp_race_checked(self) -> None:
        """Verify col_step=1024 + t_step=256 matches exact bf16 ref at 0-ULP with race checks."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_b2
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        rng = np.random.default_rng(20261218)
        real_pc = pl.pallas_call

        def _interp_spy(*args, **kwargs):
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
                ep_sz, he_dim = 2, 4096
                for ck_tok in (512, 768, 1024, 1536):
                    ag_i8 = jnp.asarray(_pack_finite_bf16_scales(rng, ep_sz, ck_tok, he_dim), jnp.int8)
                    got = kernel_b2.dequant_chunk_gmm_layout(ag_i8, row_offset=0, total_tok=ck_tok)
                    ps = ag_i8[:, :, he_dim : he_dim + 128]
                    lo = ps[:, :, 0:1].astype(jnp.int32) & jnp.int32(0xFF)
                    hi = (ps[:, :, 64:65].astype(jnp.int32) & jnp.int32(0xFF)) << 8
                    sc = jax.lax.bitcast_convert_type((lo | hi).astype(jnp.uint16), jnp.bfloat16)
                    ref = (ag_i8[:, :, :he_dim].astype(jnp.bfloat16) * sc).reshape(
                        ep_sz, ck_tok, he_dim // 128, 128
                    )
                    neq = int(
                        np.count_nonzero(
                            np.asarray(got).view(np.uint16) != np.asarray(ref).view(np.uint16)
                        )
                    )
                    self.assertEqual(neq, 0, f"deq_chunk ck={ck_tok} neq={neq}")

                for half_tok in (128, 256, 512):
                    # packed_sc=True
                    a0 = jnp.asarray(_pack_finite_bf16_scales(rng, ep_sz, half_tok, he_dim), jnp.int8)
                    a1 = jnp.asarray(_pack_finite_bf16_scales(rng, ep_sz, half_tok, he_dim), jnp.int8)
                    got_p = kernel_b2.dequant_both_halves_gmm_layout(a0, None, a1, None)
                    ref_parts = []
                    for arr in (a0, a1):
                        ps = arr[:, :, he_dim : he_dim + 128]
                        lo = ps[:, :, 0:1].astype(jnp.int32) & jnp.int32(0xFF)
                        hi = (ps[:, :, 64:65].astype(jnp.int32) & jnp.int32(0xFF)) << 8
                        sc = jax.lax.bitcast_convert_type((lo | hi).astype(jnp.uint16), jnp.bfloat16)
                        ref_parts.append(
                            (arr[:, :, :he_dim].astype(jnp.bfloat16) * sc).reshape(
                                ep_sz, 1, half_tok, he_dim // 128, 128
                            )
                        )
                    ref_p = jnp.concatenate(ref_parts, axis=1)
                    neq_p = int(
                        np.count_nonzero(
                            np.asarray(got_p).view(np.uint16) != np.asarray(ref_p).view(np.uint16)
                        )
                    )
                    self.assertEqual(neq_p, 0, f"deq_both_psc half={half_tok} neq={neq_p}")

                    # packed_sc=False
                    x0 = jnp.asarray(rng.integers(-120, 120, size=(ep_sz, half_tok, he_dim), dtype=np.int8), jnp.int8)
                    x1 = jnp.asarray(rng.integers(-120, 120, size=(ep_sz, half_tok, he_dim), dtype=np.int8), jnp.int8)
                    s0 = jnp.asarray(rng.uniform(0.01, 0.25, size=(ep_sz, half_tok)).astype(np.float32), jnp.bfloat16)
                    s1 = jnp.asarray(rng.uniform(0.01, 0.25, size=(ep_sz, half_tok)).astype(np.float32), jnp.bfloat16)
                    got_u = kernel_b2.dequant_both_halves_gmm_layout(x0, s0, x1, s1)
                    ref_u = jnp.concatenate(
                        [
                            (x0.astype(jnp.bfloat16) * s0[:, :, None]).reshape(
                                ep_sz, 1, half_tok, he_dim // 128, 128
                            ),
                            (x1.astype(jnp.bfloat16) * s1[:, :, None]).reshape(
                                ep_sz, 1, half_tok, he_dim // 128, 128
                            ),
                        ],
                        axis=1,
                    )
                    neq_u = int(
                        np.count_nonzero(
                            np.asarray(got_u).view(np.uint16) != np.asarray(ref_u).view(np.uint16)
                        )
                    )
                    self.assertEqual(neq_u, 0, f"deq_both_unpacked half={half_tok} neq={neq_u}")
        finally:
            jax.clear_caches()
            gc.collect()

    def test_dequant_chunk_and_both_halves_tpu7x_aot_lowering(self) -> None:
        """Verify dequant_chunk & dequant_both_halves col_step=1024 compile cleanly on TPU7x 2x2x1."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_b2
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        jax.devices("cpu")
        topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        shd0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
        sd = jax.ShapeDtypeStruct
        ep_sz, he_dim = 8, 4096

        try:
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
            ):
                for ck_tok in (768, 1024):
                    jax.clear_caches()
                    low = (
                        jax.jit(lambda x: kernel_b2.dequant_chunk_gmm_layout(x))
                        .trace(sd((ep_sz, ck_tok, he_dim + 128), jnp.int8, sharding=shd0))
                        .lower(lowering_platforms=("tpu",))
                    )
                    imem = int(
                        getattr(
                            low.compile().memory_analysis(),
                            "generated_code_size_in_bytes",
                            -1,
                        )
                    )
                    self.assertGreater(imem, 0, f"deq_chunk ck={ck_tok}")

                for half_tok in (128, 256, 512):
                    jax.clear_caches()
                    low_p = (
                        jax.jit(lambda a, b: kernel_b2.dequant_both_halves_gmm_layout(a, None, b, None))
                        .trace(
                            sd((ep_sz, half_tok, he_dim + 128), jnp.int8, sharding=shd0),
                            sd((ep_sz, half_tok, he_dim + 128), jnp.int8, sharding=shd0),
                        )
                        .lower(lowering_platforms=("tpu",))
                    )
                    imem_p = int(
                        getattr(
                            low_p.compile().memory_analysis(),
                            "generated_code_size_in_bytes",
                            -1,
                        )
                    )
                    self.assertGreater(imem_p, 0, f"deq_both_psc half={half_tok}")

                    jax.clear_caches()
                    low_u = (
                        jax.jit(lambda a, sa, b, sb: kernel_b2.dequant_both_halves_gmm_layout(a, sa, b, sb))
                        .trace(
                            sd((ep_sz, half_tok, he_dim), jnp.int8, sharding=shd0),
                            sd((ep_sz, half_tok), jnp.bfloat16, sharding=shd0),
                            sd((ep_sz, half_tok, he_dim), jnp.int8, sharding=shd0),
                            sd((ep_sz, half_tok), jnp.bfloat16, sharding=shd0),
                        )
                        .lower(lowering_platforms=("tpu",))
                    )
                    imem_u = int(
                        getattr(
                            low_u.compile().memory_analysis(),
                            "generated_code_size_in_bytes",
                            -1,
                        )
                    )
                    self.assertGreater(imem_u, 0, f"deq_both_unpacked half={half_tok}")
        finally:
            jax.clear_caches()
            gc.collect()


if __name__ == "__main__":
    unittest.main()
