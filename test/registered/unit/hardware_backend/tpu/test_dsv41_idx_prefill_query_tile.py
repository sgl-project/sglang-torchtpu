# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_IDX_PREFILL_QUERY_TILE8: the dense FP8 indexer scores
chunked (prefill-sized) steps with 8-query tiles; unchunked steps (decode) keep
the decode tile of 6."""

import importlib.util
import inspect
import os
import unittest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(
    est_time=30,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

_HAS_JAX = importlib.util.find_spec("jax") is not None


@unittest.skipUnless(_HAS_JAX, "requires JAX")
class TestIdxPrefillQueryTile(CustomTestCase):
    def test_tile_follows_the_flag(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.kernels.index_selection import selection
        from sglang_tpu.kernels.index_selection.fp8.tuned import (
            PACKED_FP8_MQA_CONFIG,
        )

        flag = tpu_envs.SGLANG_TPU_DSV41_IDX_PREFILL_QUERY_TILE8
        with flag.override(False):
            self.assertEqual(selection._prefill_query_tile(), 6)
        with flag.override(True):
            self.assertEqual(selection._prefill_query_tile(), 8)
        self.assertEqual(PACKED_FP8_MQA_CONFIG.query_tile, 6)

    def test_only_chunked_steps_take_the_prefill_tile(self):
        from sglang_tpu.kernels.index_selection import selection

        src = inspect.getsource(selection._select_topk_indices)
        self.assertIn(
            "if prefill_chunk_rows is not None or (rows < tokens and evened is None):\n"
            "        query_tile = _prefill_query_tile()",
            src,
        )
        self.assertIn("query_size=query_tile", src)
        self.assertIn("_log_prefill_query_tile(", src)
        wrapper = inspect.getsource(selection.select_topk_indices)
        self.assertIn("_prefill_query_tile(),", wrapper)

    def test_serving_trace_hands_the_scorer_the_flagged_tile(self):
        """Through the serving bridge (CPU tracing with TPU7x target metadata):
        a 1024-row step at the served 1M width is scored in row chunks, so the
        scorer gets tile 8 with the flag and 6 without."""
        try:
            from jax._src import tpu_info  # noqa: F401  (JAX >= 0.11)
        except ImportError:
            self.skipTest("tpu_info_for_cpu_export needs JAX >= 0.11")
        from unittest import mock

        import jax
        import jax.numpy as jnp

        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.kernels.index_selection import selection
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        tokens, width, page, stride = 1024, 1 << 20, 128, 36
        pages = 512
        S = jax.ShapeDtypeStruct
        args = (
            S((tokens, 32, 128), jnp.float8_e4m3fn),
            S((pages * stride, page), jnp.int32),
            S((1, width // page), jnp.int32),
            S((tokens, 32), jnp.float32),
            S((tokens,), jnp.int32),
            S((tokens,), jnp.int32),
        )
        seen = []

        def scorer(queries, pool, w, lengths, pages_tbl, **kwargs):
            del pool, w, lengths, pages_tbl
            seen.append(kwargs["query_size"])
            rows = kwargs.get("query_count") or queries.shape[0]
            out = jnp.zeros((rows, kwargs["max_model_len"]), jnp.float32)
            if kwargs.get("block_maxima"):
                blocks = kwargs["max_model_len"] // kwargs["block_maxima"]
                return out, jnp.zeros((rows, blocks), jnp.float32)
            return out

        scorer.__wrapped__ = scorer

        def run(q, pool, table, w, n, requests):
            return selection.select_topk_indices(
                q,
                pool,
                table,
                w,
                n,
                requests,
                n.max().reshape(1),
                512,
                True,
                width,
                page_stride=stride,
            )

        for flag, want in ((False, 6), (True, 8)):
            seen.clear()
            jax.clear_caches()
            with (
                tpu_envs.SGLANG_TPU_DSV41_IDX_PREFILL_QUERY_TILE8.override(flag),
                mock.patch.object(selection, "fp8_paged_mqa_logits", scorer),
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
