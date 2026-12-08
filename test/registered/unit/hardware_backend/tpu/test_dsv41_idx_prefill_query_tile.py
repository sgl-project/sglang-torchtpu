# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_IDX_PREFILL_QUERY_TILE8: the dense FP8 indexer scores
chunked (prefill-sized) steps with 8-query tiles; unchunked steps (decode) keep
the decode tile of 6. The selection path runs only on TPU, so its wiring is
checked in source here."""

import inspect
import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestIdxPrefillQueryTile(CustomTestCase):
    def test_tile_follows_the_flag(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.kernels.deepseek_v41.index_selection import selection
        from sglang_tpu.kernels.deepseek_v41.index_selection.fp8.tuned import (
            PACKED_FP8_MQA_CONFIG,
        )

        flag = tpu_envs.SGLANG_TPU_DSV41_IDX_PREFILL_QUERY_TILE8
        with flag.override(False):
            self.assertEqual(selection._prefill_query_tile(), 6)
        with flag.override(True):
            self.assertEqual(selection._prefill_query_tile(), 8)
        self.assertEqual(PACKED_FP8_MQA_CONFIG.query_tile, 6)

    def test_only_chunked_steps_take_the_prefill_tile(self):
        from sglang_tpu.kernels.deepseek_v41.index_selection import selection

        src = inspect.getsource(selection._select_fp8_indexer_jax)
        self.assertIn(
            "if prefill_chunk_rows is not None or (rows < tokens and evened is None):\n"
            "        query_tile = _prefill_query_tile()",
            src,
        )
        self.assertIn("query_size=query_tile", src)
        self.assertIn("_log_prefill_query_tile(", src)
        wrapper = inspect.getsource(selection.select_fp8_indexer_jax)
        self.assertIn("_prefill_query_tile(),", wrapper)

    def test_serving_trace_hands_the_scorer_the_flagged_tile(self):
        """Through the serving bridge (CPU tracing with TPU7x target metadata,
        where the TPU-only chunked dispatch is skipped): a 1024-row step at the
        served 1M width is scored in row chunks, so the scorer gets tile 8 with
        the flag and 6 without (the fake scorer records it)."""
        try:
            from jax._src import tpu_info  # noqa: F401  (JAX >= 0.11)
        except ImportError:
            self.skipTest("tpu_info_for_cpu_export needs JAX >= 0.11")
        from unittest import mock

        import jax
        import jax.numpy as jnp

        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.kernels.deepseek_v41.index_selection import selection
        from sglang_tpu.kernels.deepseek_v41.index_selection.fp8.cache import (
            PackedFP8Layout,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        tokens, width, page = 1024, 1 << 20, 128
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
            seen.append(kwargs["query_size"])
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

        for flag, want in ((False, 6), (True, 8)):
            seen.clear()
            # The flag is read at trace time: drop the previous setting's
            # cached inner traces.
            jax.clear_caches()
            with (
                tpu_envs.SGLANG_TPU_DSV41_IDX_PREFILL_QUERY_TILE8.override(flag),
                mock.patch.object(selection, "fp8_paged_mqa_logits", scorer),
                # The export target as TorchTPU reports it on a v7x host.
                mock.patch(
                    "sglang_tpu.pallas_export.get_pallas_tpu_device_kind",
                    return_value="TPU7x",
                ),
                tpu_info_for_cpu_export(),
            ):
                jax.make_jaxpr(run)(*args)
            self.assertTrue(seen)
            self.assertEqual(set(seen), {want})


if __name__ == "__main__":
    unittest.main()
