# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_IDX_SKIP_PAST_PAGES_MAX_ROWS: with IDX_SKIP_PAST_PAGES on, the
dense indexer scorer skips past-length K pages only for calls of at most that many
rows; unset keeps the skip at every row count. Checked through the serving entry
(select_fp8_indexer_jax, traced on CPU with TPU7x export metadata and a recording
fake scorer) and on the gate itself. Bitwise-ness of the skip is the kernel test's
(test_dsv41_fp8_paged_mqa_logits.test_skip_past_pages_is_bitwise)."""

import unittest
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


class TestIdxSkipPastPagesMaxRows(CustomTestCase):
    def test_gate(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.kernels.deepseek_v41.index_selection import selection

        on = tpu_envs.SGLANG_TPU_DSV41_IDX_SKIP_PAST_PAGES
        cap = tpu_envs.SGLANG_TPU_DSV41_IDX_SKIP_PAST_PAGES_MAX_ROWS
        with on.override(False), cap.override(384):
            self.assertFalse(selection._skip_past_pages(48))
        with on.override(True), cap.override(None):
            self.assertTrue(selection._skip_past_pages(48))
            self.assertTrue(selection._skip_past_pages(2048))
        with on.override(True), cap.override(384):
            self.assertTrue(selection._skip_past_pages(48))
            self.assertTrue(selection._skip_past_pages(384))
            self.assertFalse(selection._skip_past_pages(385))
            self.assertFalse(selection._skip_past_pages(2048))

    def _scorer_flags(self, tokens, width, on, cap):
        """skip_past_pages values the scorer receives for one traced select."""
        import jax
        import jax.numpy as jnp

        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.kernels.deepseek_v41.index_selection import selection
        from sglang_tpu.kernels.deepseek_v41.index_selection.fp8.cache import (
            PackedFP8Layout,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        page = 128
        layout = PackedFP8Layout(512, page_size=page)
        layout_args = (layout.pages, layout.page_stride, layout.page_offset, page)
        S = jax.ShapeDtypeStruct
        args = (
            S((tokens, 32, 128), jnp.float8_e4m3fn),
            S((layout.pages * layout.page_stride, 128), jnp.int32),
            S((1, width // page), jnp.int32),
            S((tokens, 32), jnp.float32),
            S((tokens,), jnp.int32),
            S((tokens,), jnp.int32),
        )
        seen = []

        def scorer(queries, pool, w, lengths, pages, **kwargs):
            seen.append(kwargs["skip_past_pages"])
            rows = kwargs.get("query_count") or queries.shape[0]
            out = jnp.zeros((rows, kwargs["max_model_len"]), jnp.float32)
            if kwargs.get("block_maxima"):
                blocks = kwargs["max_model_len"] // kwargs["block_maxima"]
                return out, jnp.zeros((rows, blocks), jnp.float32)
            return out

        scorer.__wrapped__ = scorer

        def run(q, pool, table, w, n, requests):
            return selection.select_fp8_indexer_jax(
                q,
                (pool,),
                table,
                w,
                n,
                jnp.full((tokens, 0), -1, jnp.int32),
                requests,
                n.max().reshape(1),
                layout_args,
                512,
                8,
                False,
                False,
                True,
                width,
            )[0]

        jax.clear_caches()
        with (
            tpu_envs.SGLANG_TPU_DSV41_IDX_SKIP_PAST_PAGES.override(on),
            tpu_envs.SGLANG_TPU_DSV41_IDX_SKIP_PAST_PAGES_MAX_ROWS.override(cap),
            mock.patch.object(selection, "fp8_paged_mqa_logits", scorer),
            mock.patch(
                "sglang_tpu.pallas_export.get_pallas_tpu_device_kind",
                return_value="TPU7x",
            ),
            tpu_info_for_cpu_export(),
        ):
            jax.make_jaxpr(run)(*args)
        return set(seen)

    def test_serving_trace_hands_the_scorer_the_capped_flag(self):
        try:
            from jax._src import tpu_info  # noqa: F401  (JAX >= 0.11)
        except ImportError:
            self.skipTest("tpu_info_for_cpu_export needs JAX >= 0.11")
        width = 1 << 20
        # Unset cap: the plain flag at every row count.
        self.assertEqual(self._scorer_flags(96, width, True, None), {True})
        self.assertEqual(self._scorer_flags(1024, width, True, None), {True})
        # Cap 384: decode-sized calls skip, extend-sized calls do not.
        self.assertEqual(self._scorer_flags(96, width, True, 384), {True})
        self.assertEqual(self._scorer_flags(1024, width, True, 384), {False})
        # Flag off: the cap changes nothing.
        self.assertEqual(self._scorer_flags(96, width, False, 384), {False})


if __name__ == "__main__":
    unittest.main()
