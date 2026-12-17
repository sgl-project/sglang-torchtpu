# SPDX-License-Identifier: Apache-2.0
"""Wave-9 k-pre-other tests for dequant_chunk_gmm_layout row_tile<=2048 & t_step=256 (0-ULP)."""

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
    rng: np.random.Generator, ep_sz: int, ck_tok: int, he_dim: int
) -> np.ndarray:
    arr = rng.integers(-120, 120, size=(ep_sz, ck_tok, he_dim + 128), dtype=np.int8)
    sc_bf16 = jnp.asarray(
        rng.uniform(0.01, 0.25, size=(ep_sz, ck_tok, 1)).astype(np.float32),
        jnp.bfloat16,
    )
    sc_u16 = np.asarray(jax.lax.bitcast_convert_type(sc_bf16, jnp.uint16))
    arr[:, :, he_dim : he_dim + 64] = (sc_u16 & 0xFF).astype(np.int8)
    arr[:, :, he_dim + 64 : he_dim + 128] = ((sc_u16 >> 8) & 0xFF).astype(np.int8)
    return arr


class TestMuseW9DeqChunkTile(unittest.TestCase):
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

    def test_dequant_chunk_gmm_layout_rowtile_and_0ulp_race_checked(self) -> None:
        """Verify dequant_chunk_gmm_layout matches exact packed-scale bf16 ref at 0-ULP."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_b2
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        rng = np.random.default_rng(20261217)
        real_pc = pl.pallas_call
        seen_grid: list[tuple[int, ...]] = []

        def _interp_spy(*args, **kwargs):
            seen_grid.append(tuple(kwargs.get("grid", ())))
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
                # 1. Single-chunk 512..2048 -> grid (ep, 1) (row_tile == ck_tok)
                for ck_tok in (512, 768, 1024, 2048):
                    arr_np = _pack_finite_bf16_scales(rng, ep_sz, ck_tok, he_dim)
                    ag_i8 = jnp.asarray(arr_np, jnp.int8)
                    seen_grid.clear()
                    got = kernel_b2.dequant_chunk_gmm_layout(ag_i8, row_offset=0, total_tok=ck_tok)
                    self.assertEqual(seen_grid, [(ep_sz, 1)])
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
                    self.assertEqual(neq, 0, f"ck_tok={ck_tok} neq={neq}")

                # 2. Multi-chunk 768+768 (4c768 style) and 512+1024 (mixed offset alignment)
                tot = 1536
                c0 = _pack_finite_bf16_scales(rng, ep_sz, 768, he_dim)
                c1 = _pack_finite_bf16_scales(rng, ep_sz, 768, he_dim)
                seen_grid.clear()
                buf = kernel_b2.dequant_chunk_gmm_layout(jnp.asarray(c0), row_offset=0, total_tok=tot)
                buf = kernel_b2.dequant_chunk_gmm_layout(
                    jnp.asarray(c1), buf, row_offset=768, total_tok=tot
                )
                self.assertEqual(seen_grid, [(ep_sz, 1), (ep_sz, 1)])
                for off, arr in ((0, c0), (768, c1)):
                    ag = jnp.asarray(arr)
                    ps = ag[:, :, he_dim : he_dim + 128]
                    lo = ps[:, :, 0:1].astype(jnp.int32) & jnp.int32(0xFF)
                    hi = (ps[:, :, 64:65].astype(jnp.int32) & jnp.int32(0xFF)) << 8
                    sc = jax.lax.bitcast_convert_type((lo | hi).astype(jnp.uint16), jnp.bfloat16)
                    ref = (ag[:, :, :he_dim].astype(jnp.bfloat16) * sc).reshape(
                        ep_sz, 768, he_dim // 128, 128
                    )
                    got_sl = np.asarray(buf)[:, off : off + 768].view(np.uint16)
                    self.assertEqual(
                        int(np.count_nonzero(got_sl != np.asarray(ref).view(np.uint16))), 0
                    )

                # Mixed 512 + 1024: gcd(1024, 512) = 512 -> grid (ep, 2)
                c_a = _pack_finite_bf16_scales(rng, ep_sz, 512, he_dim)
                c_b = _pack_finite_bf16_scales(rng, ep_sz, 1024, he_dim)
                seen_grid.clear()
                buf2 = kernel_b2.dequant_chunk_gmm_layout(jnp.asarray(c_a), row_offset=0, total_tok=1536)
                buf2 = kernel_b2.dequant_chunk_gmm_layout(
                    jnp.asarray(c_b), buf2, row_offset=512, total_tok=1536
                )
                self.assertEqual(seen_grid, [(ep_sz, 1), (ep_sz, 2)])
                self.assertTrue(np.all(np.isfinite(np.asarray(buf2).astype(np.float32))))
        finally:
            jax.clear_caches()
            gc.collect()

    def test_dequant_chunk_vmem_downgrade_and_non_128_aligned(self) -> None:
        """Verify he_dim=8192 VMEM downgrade (1536->768, 2048->1024) and non-128-aligned 64 fallback."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_b2
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        rng = np.random.default_rng(20261218)
        real_pc = pl.pallas_call
        seen: list[tuple[tuple[int, ...], int]] = []

        def _interp_spy(*args, **kwargs):
            out_spec = kwargs.get("out_specs")
            rt = int(out_spec.block_shape[1])
            seen.append((tuple(kwargs.get("grid", ())), rt))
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
                cases = (
                    # (ep_sz, ck_tok, he_dim, expected_row_tile)
                    (1, 1536, 8192, 768),
                    (1, 2048, 8192, 1024),
                    (1, 2240, 4096, 64),
                    (1, 1216, 8192, 64),
                )
                for ep_sz, ck_tok, he_dim, exp_rt in cases:
                    arr_np = _pack_finite_bf16_scales(rng, ep_sz, ck_tok, he_dim)
                    ag_i8 = jnp.asarray(arr_np, jnp.int8)
                    seen.clear()
                    got = kernel_b2.dequant_chunk_gmm_layout(
                        ag_i8, row_offset=0, total_tok=ck_tok
                    )
                    self.assertEqual(
                        seen, [((ep_sz, ck_tok // exp_rt), exp_rt)], f"ck={ck_tok} he={he_dim}"
                    )
                    ps = ag_i8[:, :, he_dim : he_dim + 128]
                    lo = ps[:, :, 0:1].astype(jnp.int32) & jnp.int32(0xFF)
                    hi = (ps[:, :, 64:65].astype(jnp.int32) & jnp.int32(0xFF)) << 8
                    sc = jax.lax.bitcast_convert_type(
                        (lo | hi).astype(jnp.uint16), jnp.bfloat16
                    )
                    ref = (ag_i8[:, :, :he_dim].astype(jnp.bfloat16) * sc).reshape(
                        ep_sz, ck_tok, he_dim // 128, 128
                    )
                    neq = int(
                        np.count_nonzero(
                            np.asarray(got).view(np.uint16) != np.asarray(ref).view(np.uint16)
                        )
                    )
                    self.assertEqual(neq, 0, f"ck={ck_tok} he={he_dim} neq={neq}")
        finally:
            jax.clear_caches()
            gc.collect()

    def test_dequant_chunk_gmm_layout_tpu7x_aot_lowering(self) -> None:
        """Verify ck<=2048, he=8192 VMEM downgrade, and non-128-aligned AOT compile within VMEM."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_b2
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        jax.devices("cpu")
        topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        shd0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
        sd = jax.ShapeDtypeStruct
        try:
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
            ):
                aot_cases = (
                    (768, 3072, 4224),
                    (1024, 3072, 4224),
                    (1536, 3072, 4224),
                    (2048, 4096, 4224),
                    (2240, 4480, 4224),
                    (1536, 3072, 8320),
                    (2048, 4096, 8320),
                    (1216, 2432, 8320),
                )
                for ck_tok, tot_tok, raw_cols in aot_cases:
                    low = (
                        jax.jit(
                            lambda x, _tot=tot_tok: kernel_b2.dequant_chunk_gmm_layout(
                                x, row_offset=0, total_tok=_tot
                            )
                        )
                        .trace(sd((8, ck_tok, raw_cols), jnp.int8, sharding=shd0))
                        .lower(lowering_platforms=("tpu",))
                    )
                    imem = int(
                        getattr(
                            low.compile().memory_analysis(),
                            "generated_code_size_in_bytes",
                            -1,
                        )
                    )
                    self.assertGreater(imem, 0, f"ck={ck_tok} raw={raw_cols}")
                    del low
                    jax.clear_caches()
                    gc.collect()
        finally:
            jax.clear_caches()
            gc.collect()


if __name__ == "__main__":
    unittest.main()
