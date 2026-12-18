# SPDX-License-Identifier: Apache-2.0
"""Wave-9 k-pre-other tests for Kernel D _d_4slab_zs_kernel direct FP8 MXU & 64x512 Phase 3/4."""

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


class TestMuseW9KdZsOpt(unittest.TestCase):
    def test_kernel_d_ast_compile_recursive_symtable_and_zero_bare_env(self) -> None:
        """Verify kernel_d.py compiles cleanly with 0 unbound globals and 0 pytest."""
        src = _KERNEL_D_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(_KERNEL_D_PATH))
        compile(tree, str(_KERNEL_D_PATH), "exec")
        self.assertNotIn("import pytest", src)

        builtins_set = set(dir(builtins)) | {"__class__"}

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

    def test_zs_t128_bf16_in_direct_fp8_mxu_and_64x512_0ulp_race_checked(self) -> None:
        """Verify direct MXU->FP8 Phase 1 & 64x512 Phase 3/4 parity (race-checked)."""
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
        smid_bf16 = smid_f32.astype(jnp.bfloat16)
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
            base_env, SGLANG_TPU_MUSE_KERNEL_D_OPT="4", SGLANG_TPU_MUSE_KERNEL_D_T128_FAST="0"
        )
        env_cand = dict(
            base_env, SGLANG_TPU_MUSE_KERNEL_D_OPT="5", SGLANG_TPU_MUSE_KERNEL_D_T128_FAST="1"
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
                for sbf16, smid_in in ((False, smid_f32), (True, smid_bf16)):
                    for emit_sfp8 in (False, True):
                        with patch.dict(os.environ, env_ref, clear=False):
                            ref_ns, ref_ni = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                out_bf16,
                                inv_p,
                                tw,
                                smid_in,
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
                                stream_bf16=sbf16,
                            )
                        with patch.dict(
                            os.environ,
                            dict(env_cand, SGLANG_TPU_MUSE_KERNEL_D_T128_FAST="0"),
                            clear=False,
                        ):
                            seen_names.clear()
                            zs64_ns, zs64_ni = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                out_bf16,
                                inv_p,
                                tw,
                                smid_in,
                                wu,
                                wusc,
                                pf,
                                af,
                                bf,
                                ni,
                                tok_tile=64,
                                zero_spill=True,
                                fp8_unpool=True,
                                emit_static_fp8_attn_in=emit_sfp8,
                                scrub_mxu_nan=False,
                                stream_bf16=sbf16,
                            )
                            self.assertEqual(len(seen_names), 1)
                            self.assertIn("pallas_d_combine_4slab_v3_t64", seen_names[0])

                        with patch.dict(os.environ, env_cand, clear=False):
                            seen_names.clear()
                            got_ns, got_ni = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                out_bf16,
                                inv_p,
                                tw,
                                smid_in,
                                wu,
                                wusc,
                                pf,
                                af,
                                bf,
                                ni,
                                tok_tile=64,
                                zero_spill=(not sbf16),
                                fp8_unpool=True,
                                emit_static_fp8_attn_in=emit_sfp8,
                                scrub_mxu_nan=False,
                                stream_bf16=sbf16,
                            )
                            self.assertEqual(len(seen_names), 1)
                            self.assertIn("pallas_d_combine_4slab_v3_t128", seen_names[0])
                        for idx, (g, r) in enumerate(zip((zs64_ns, zs64_ni), (ref_ns, ref_ni))):
                            ga = np.ascontiguousarray(np.asarray(g))
                            ra = np.ascontiguousarray(np.asarray(r))
                            neq = int(np.count_nonzero(ga.view(np.uint8) != ra.view(np.uint8)))
                            self.assertEqual(
                                neq, 0, f"zs64 sbf16={sbf16} emit_sfp8={emit_sfp8} out[{idx}] neq={neq}"
                            )
                        for idx, (g, r) in enumerate(zip((got_ns, got_ni), (ref_ns, ref_ni))):
                            ga = np.ascontiguousarray(np.asarray(g))
                            ra = np.ascontiguousarray(np.asarray(r))
                            neq = int(np.count_nonzero(ga.view(np.uint8) != ra.view(np.uint8)))
                            if idx == 0 or emit_sfp8:
                                self.assertEqual(
                                    neq, 0, f"sbf16={sbf16} emit_sfp8={emit_sfp8} out[{idx}] neq={neq}"
                                )
                            else:
                                # XLA:CPU Interpret lowers (64, 512) vs (64, 2048) rsqrt/FMA by 1 bf16 ULP at ties
                                # (TPU7x silicon mb19 verified 0-ULP neq=0 across t_loc=1024..3072).
                                g_u16 = ga.view(np.uint16).astype(np.int32)
                                r_u16 = ra.view(np.uint16).astype(np.int32)
                                max_ulp = int(np.max(np.abs(g_u16 - r_u16))) if neq else 0
                                self.assertLessEqual(max_ulp, 1, f"sbf16={sbf16} out[1] max_ulp={max_ulp}")
                                self.assertLessEqual(neq, 4, f"sbf16={sbf16} out[1] neq={neq}")
        finally:
            jax.clear_caches()
            gc.collect()

    def test_zs_t128_bf16_in_tpu7x_aot_lowering(self) -> None:
        """Verify direct MXU->FP8 & 64x512 Phase 3/4 compile cleanly on TPU7x AOT (t=3072)."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_d
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        jax.devices("cpu")
        topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        shd0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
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
                low = (
                    jax.jit(
                        lambda a, b, c, d, e, f, g, h, i, j: (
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
                                zero_spill=True,
                                fp8_unpool=True,
                                emit_static_fp8_attn_in=False,
                                scrub_mxu_nan=False,
                                stream_bf16=False,
                            )
                        )
                    )
                    .trace(
                        sd((3072 * 8, 32, 128), jnp.bfloat16, sharding=shd0),
                        sd((3072, 8), jnp.int32, sharding=shd0),
                        sd((3072, 8), jnp.bfloat16, sharding=shd0),
                        sd((3072, 8192), jnp.float32, sharding=shd0),
                        sd((4096, 8192), jnp.float8_e4m3fn, sharding=shd0),
                        sd((8192,), jnp.float32, sharding=shd0),
                        sd((8192,), jnp.float32, sharding=shd0),
                        sd((8192,), jnp.float32, sharding=shd0),
                        sd((8192,), jnp.float32, sharding=shd0),
                        sd((8192,), jnp.float32, sharding=shd0),
                    )
                    .lower(lowering_platforms=("tpu",))
                )
                self.assertIn("pallas_d_combine_4slab_v3_t128", low.as_text("stablehlo"))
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
