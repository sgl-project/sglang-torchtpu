# SPDX-License-Identifier: Apache-2.0
"""Wave-9 k-pre-other tests for kernel_d._tc_combine_bf16_4chunk in_buf_dtype fix."""

from __future__ import annotations

import ast
import builtins
import gc
import inspect
import symtable
import unittest
from unittest.mock import patch

import jax
from jax.experimental import pallas as pl
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np


class TestMuseW9KdTcCombine(unittest.TestCase):
    def test_kernel_d_zero_unbound_globals(self) -> None:
        """Verify kernel_d.py parses, compiles, and has 0 unbound globals across all symtables."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_d

        src = inspect.getsource(kernel_d)
        fp = inspect.getfile(kernel_d)
        compile(ast.parse(src, filename=fp), fp, "exec")
        st = symtable.symtable(src, fp, "exec")
        mod_defs = {s.get_name() for s in st.get_symbols() if not s.is_free()}
        built = set(dir(builtins)) | {
            "__name__", "__file__", "__doc__", "__package__", "__spec__", "__annotations__", "__class__"
        }
        unbound: list[tuple[str, int, str]] = []

        def _walk(tbl: symtable.SymbolTable, outer: set[str]) -> None:
            loc = {s.get_name() for s in tbl.get_symbols() if not s.is_free() and not s.is_global()}
            defs = outer | loc
            for sym in tbl.get_symbols():
                if (
                    (sym.is_free() or sym.is_global())
                    and sym.get_name() not in defs
                    and sym.get_name() not in built
                    and sym.is_referenced()
                ):
                    unbound.append((tbl.get_name(), tbl.get_lineno(), sym.get_name()))
            for ch in tbl.get_children():
                _walk(ch, defs)

        for ch in st.get_children():
            _walk(ch, mod_defs)
        self.assertEqual(unbound, [])

    def test_tc_combine_bf16_4chunk_interpret_0ulp_and_aot(self) -> None:
        """Verify _tc_combine_bf16_4chunk race-free 0-ULP Interpret parity and TPU7x AOT."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.kernel_d import (
            _tc_combine_bf16_4chunk,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        real_pc = pl.pallas_call

        def _interp(*args, **kwargs):
            kwargs["interpret"] = pltpu.InterpretParams(
                detect_races=True, uninitialized_memory="nan"
            )
            return real_pc(*args, **kwargs)

        rng = np.random.default_rng(20261217)
        try:
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                jax.default_device(jax.devices("cpu")[0]),
                patch.object(pl, "pallas_call", _interp),
            ):
                for chunk_size in (128, 256):
                    with self.subTest(chunk_size=chunk_size):
                        topk, n2, lanes = 8, 32, 128
                        out_fp8 = jnp.asarray(
                            rng.normal(0.0, 0.5, (chunk_size * topk, n2, lanes)).astype(np.float32),
                            jnp.float8_e4m3fn,
                        )
                        out_bf16 = out_fp8.astype(jnp.bfloat16)
                        perm = np.arange(chunk_size * topk, dtype=np.int32)
                        rng.shuffle(perm)
                        inv_p = jnp.asarray(perm.reshape(chunk_size, topk), dtype=jnp.int32)
                        tw = jnp.asarray(
                            rng.uniform(0.05, 0.3, (chunk_size, topk)).astype(np.float32),
                            jnp.bfloat16,
                        )
                        ref = _tc_combine_bf16_4chunk(out_bf16, inv_p, tw)
                        got = _tc_combine_bf16_4chunk(out_fp8, inv_p, tw)
                        r_u16 = np.asarray(jax.lax.bitcast_convert_type(ref, jnp.uint16))
                        g_u16 = np.asarray(jax.lax.bitcast_convert_type(got, jnp.uint16))
                        self.assertEqual(int(np.count_nonzero(r_u16 != g_u16)), 0)
                        del out_fp8, out_bf16, inv_p, tw, ref, got
                        jax.clear_caches()
                        gc.collect()

            topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            shd0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
            sd = jax.ShapeDtypeStruct
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
            ):
                for in_dt in (jnp.bfloat16, jnp.float8_e4m3fn):
                    low = (
                        jax.jit(_tc_combine_bf16_4chunk)
                        .trace(
                            sd((256 * 8, 32, 128), in_dt, sharding=shd0),
                            sd((256, 8), jnp.int32, sharding=shd0),
                            sd((256, 8), jnp.bfloat16, sharding=shd0),
                        )
                        .lower(lowering_platforms=("tpu",))
                    )
                    imem = int(getattr(low.compile().memory_analysis(), "generated_code_size_in_bytes", -1))
                    self.assertGreater(imem, 0)
                    del low
                    jax.clear_caches()
                    gc.collect()
        finally:
            jax.clear_caches()
            gc.collect()


if __name__ == "__main__":
    unittest.main()
