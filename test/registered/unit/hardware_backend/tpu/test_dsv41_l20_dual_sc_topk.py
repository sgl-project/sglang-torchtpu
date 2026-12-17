# SPDX-License-Identifier: Apache-2.0
"""Unit tests for DeepSeek-V4.1 L20 fused 2-core SparseCore top-k
(SGLANG_TPU_DSV41_L20_DUAL_SC_TOPK)."""

from __future__ import annotations

import contextlib
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


@contextlib.contextmanager
def _tpu7x_metadata():
    from jax._src import tpu_info as core_tpu_info
    from jax._src.pallas.mosaic import tpu_info
    from jax.experimental.pallas import tpu as pltpu

    patched = ("get_tpu_info", "get_device_kind", "is_tpu_device")
    modules = (tpu_info, core_tpu_info)
    orig_pub = pltpu.get_tpu_info
    orig_backend = jax.default_backend
    origs = [{n: getattr(m, n) for n in patched} for m in modules]
    info = tpu_info.get_tpu_info_for_chip(
        tpu_info.chip_version_from_device_kind("TPU7x"), 1
    )
    pltpu.get_tpu_info = lambda: info
    jax.default_backend = lambda: "tpu"
    for m in modules:
        m.get_tpu_info = lambda: info
        m.get_device_kind = lambda: "TPU7x"
        m.is_tpu_device = lambda: True
    try:
        yield
    finally:
        pltpu.get_tpu_info = orig_pub
        jax.default_backend = orig_backend
        for m, o in zip(modules, origs, strict=True):
            for n, v in o.items():
                setattr(m, n, v)
        jax.clear_caches()


class TestDualScL20Topk(CustomTestCase):
    def test_flag_default_off_and_compile_cache_keyed(self):
        from sglang_tpu import compile_cache
        from sglang_tpu.envs import envs as tpu_envs

        flag = tpu_envs.SGLANG_TPU_DSV41_L20_DUAL_SC_TOPK
        self.assertFalse(flag.default)
        self.assertFalse(flag.get())
        _, fields = compile_cache._scan_kernel_sources(
            compile_cache.kernel_source_roots()
        )
        self.assertIn(flag.name, fields)
        self.assertNotIn(flag.name, compile_cache._ENV_FIELDS_NOT_KEYED)

    def test_is_supported_gates_rows_le_16(self):
        from sglang_tpu.kernels.deepseek_v41.index_selection import dual_sc_topk

        with _tpu7x_metadata():
            self.assertTrue(
                dual_sc_topk.is_supported(
                    6, 1048576, 512, block_size=16, maxima_block=8, publish=2048
                )
            )
            self.assertTrue(
                dual_sc_topk.is_supported(
                    12, 1048576, 512, block_size=16, maxima_block=8, publish=2048
                )
            )
            self.assertTrue(
                dual_sc_topk.is_supported(
                    16, 1048576, 512, block_size=16, maxima_block=8, publish=2048
                )
            )
            # bs=4 (24 rows) exceeds 16 subcores/SC -> falls back cleanly
            self.assertFalse(
                dual_sc_topk.is_supported(
                    24, 1048576, 512, block_size=16, maxima_block=8, publish=2048
                )
            )

    def test_tpu7x_mosaic_export_r6_and_r12(self):
        from sglang_tpu.kernels.deepseek_v41.index_selection import dual_sc_topk

        with _tpu7x_metadata():
            for rows in (6, 12):
                with self.subTest(rows=rows):
                    fn = jax.jit(
                        lambda s, m, l: dual_sc_topk.dual_sc_l20_select(
                            s,
                            m,
                            l,
                            k=512,
                            publish=2048,
                            block_size=16,
                            maxima_block=8,
                            long_publish_fn=lambda rm, cl: jnp.full(
                                (rows, 2048), -1, jnp.int32
                            ),
                        )
                    )
                    exp = jax.export.export(fn, platforms=["tpu"])(
                        jax.ShapeDtypeStruct((rows, 1048576), jnp.float32),
                        jax.ShapeDtypeStruct((rows, 131072), jnp.float32),
                        jax.ShapeDtypeStruct((rows,), jnp.int32),
                    )
                    mlir = exp.mlir_module()
                    self.assertIn("tpu_custom_call", mlir)
                    # Only 1 fused 2-core SC kernel (no separate k2048 + block_topk)
                    self.assertEqual(mlir.count("tpu_custom_call"), 1)

    def test_long_context_outer_cond_routing(self):
        from unittest import mock

        from sglang_tpu.kernels.deepseek_v41.index_selection import dual_sc_topk

        rows, width, maxima_w, k, pub, pslice = 6, 65536, 8192, 64, 128, 4096
        scores = jnp.zeros((rows, width), jnp.float32)
        maxima = jnp.zeros((rows, maxima_w), jnp.float32)

        def fake_kernel(s, m, l, **kw):
            return jnp.full((rows, k), 7, jnp.int32), jnp.full((rows, pub), 11, jnp.int32)

        long_called = []

        def fake_long(rm, cl):
            jax.debug.callback(lambda: long_called.append(True))
            return jnp.full((rows, pub), 99, jnp.int32)

        with mock.patch.object(dual_sc_topk, "dual_sc_folded_block_topk", fake_kernel):
            fn = jax.jit(
                lambda l: dual_sc_topk.dual_sc_l20_select(
                    scores,
                    maxima,
                    l,
                    k=k,
                    publish=pub,
                    block_size=16,
                    maxima_block=8,
                    publish_slice=pslice,
                    long_publish_fn=fake_long,
                )
            )
            # <= publish_slice * 8 = 32768 -> fast SC1 path (11), long_publish not called
            sel_s, pub_s = fn(jnp.full((rows,), 32768, jnp.int32))
            jax.effects_barrier()
            self.assertEqual(long_called, [])
            np.testing.assert_array_equal(np.asarray(sel_s), np.full((rows, k), 7, np.int32))
            np.testing.assert_array_equal(np.asarray(pub_s), np.full((rows, pub), 11, np.int32))

            # > publish_slice * 8 -> long fallback (99)
            sel_l, pub_l = fn(jnp.full((rows,), 32769, jnp.int32))
            jax.effects_barrier()
            self.assertEqual(long_called, [True])
            np.testing.assert_array_equal(np.asarray(sel_l), np.full((rows, k), 7, np.int32))
            np.testing.assert_array_equal(np.asarray(pub_l), np.full((rows, pub), 99, np.int32))

    def test_flag_off_invariance_and_r24_mlir_identical(self):
        from unittest import mock

        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.kernels.deepseek_v41.index_selection import selection

        with _tpu7x_metadata():
            # Exact L20 1M-context publishing shape: page_size=128, score_width=1048576,
            # candidates=2048 (8-key blocks), topk=512.
            page_size = 128
            score_width = 1048576
            n_pages = 32
            page_stride = 33
            layout_args = (n_pages, page_stride, 0, page_size)
            n_reqs = 4
            cols = score_width // page_size  # 8192

            def fake_scorer(
                *args, query_count, max_model_len, block_maxima=None, **kw
            ):
                scores = jnp.zeros((query_count, max_model_len), jnp.float32)
                if block_maxima is not None:
                    maxima = jnp.zeros(
                        (query_count, max_model_len // block_maxima), jnp.float32
                    )
                    return scores, maxima
                return scores

            fake_scorer.__wrapped__ = fake_scorer

            def _export_mlir(rows: int, flag_on: bool) -> str:
                with (
                    mock.patch.object(selection, "fp8_paged_mqa_logits", fake_scorer),
                    tpu_envs.SGLANG_TPU_DSV41_L20_DUAL_SC_TOPK.override(flag_on),
                    tpu_envs.SGLANG_TPU_DSV41_IDX_MAXIMA.override(True),
                    tpu_envs.SGLANG_TPU_DSV41_PUBLISH_TOPK_SLICE.override(True),
                    tpu_envs.SGLANG_TPU_DSV41_INDEXER_BRANCH_FREE.override(True),
                ):
                    fn = jax.jit(
                        lambda q, bank, pt, w, l, c, r, bm, qsl: selection._select_fp8_indexer_jax(
                            q,
                            (bank,),
                            pt,
                            w,
                            l,
                            c,
                            r,
                            bm,
                            layout_args,
                            topk=512,
                            block_size=8,
                            candidate_write=True,
                            sparse_logits=False,
                            unordered=True,
                            score_width=score_width,
                            query_start_loc=qsl,
                        )
                    )
                    exp = jax.export.export(fn, platforms=["tpu"])(
                        jax.ShapeDtypeStruct((rows, 32, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((n_pages * page_stride, 128), jnp.int32),
                        jax.ShapeDtypeStruct((n_reqs, cols), jnp.int32),
                        jax.ShapeDtypeStruct((rows, 32), jnp.float32),
                        jax.ShapeDtypeStruct((rows,), jnp.int32),
                        jax.ShapeDtypeStruct((rows, 2048), jnp.int32),
                        jax.ShapeDtypeStruct((rows,), jnp.int32),
                        jax.ShapeDtypeStruct((), jnp.int32),
                        jax.ShapeDtypeStruct((n_reqs + 1,), jnp.int32),
                    )
                    return exp.mlir_module()

            # At rows=24 (bs=4), dual_sc_topk is unsupported -> MLIR is byte-identical on vs off.
            mlir_24_off, mlir_24_on = (_export_mlir(24, f) for f in (False, True))
            self.assertEqual(mlir_24_off, mlir_24_on)

            # At rows=6 and 12, flag=0 emits separate block_topk + k2048; flag=1 fuses into 1 dual-SC call!
            for rows in (6, 12):
                with self.subTest(rows=rows):
                    mlir_off = _export_mlir(rows, False)
                    mlir_on = _export_mlir(rows, True)
                    self.assertNotEqual(mlir_off, mlir_on)
                    # Fused short-path replaces 2 SC calls (block_topk + short k2048) with 1 dual-SC call!
                    self.assertEqual(
                        mlir_on.count("tpu_custom_call"),
                        mlir_off.count("tpu_custom_call") - 1,
                    )


if __name__ == "__main__":
    unittest.main()
