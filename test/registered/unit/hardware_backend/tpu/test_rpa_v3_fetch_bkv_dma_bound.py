# SPDX-License-Identifier: Apache-2.0
"""Trace RPA v3 on CPU to check that KV fetches are not unrolled per page."""

import importlib.util
import unittest
from functools import partial
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci, register_tpu_ci
from sglang_tpu import pallas_export

HAS_JAX = importlib.util.find_spec("jax") is not None
if HAS_JAX:
    import jax
    import jax.numpy as jnp

    from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_tpu_ci(est_time=5, suite="stage-a-test-tpu-unit", chips=1)


@unittest.skipUnless(HAS_JAX, "requires JAX")
class TestRpaV3FetchBkv(unittest.TestCase):
    def test_dma_sites_do_not_scale_with_pages_per_block(self):
        page_size, pages = 16, 16
        q = jax.ShapeDtypeStruct((1, 4, 128), jnp.bfloat16)
        kv = jax.ShapeDtypeStruct((1, 1, 128), jnp.bfloat16)
        cache = jax.ShapeDtypeStruct(
            rpa.get_kv_cache_shape(pages, page_size, 1, 128, jnp.bfloat16), jnp.bfloat16
        )

        def dma_sites(block_size):
            # Only vary the decode block capacity, not the number of live tokens.
            decode = partial(
                rpa.ragged_paged_attention,
                d_block_sizes=(1, block_size, 1, 128),
                m_block_sizes=(8, 128, 8, 128),
            )
            trace = jax.make_jaxpr(decode)(
                q,
                kv,
                kv,
                cache,
                jnp.array([10], dtype=jnp.int32),
                jnp.arange(pages, dtype=jnp.int32),
                jnp.array([0, 1], dtype=jnp.int32),
                jnp.array([0, pages * page_size], dtype=jnp.int32),
                jnp.ones(3, dtype=jnp.int32),
                None,
            )
            return str(trace).count("dma_start")

        with (
            patch.object(rpa, "get_tpu_version", return_value=7),
            patch.object(
                pallas_export, "get_pallas_tpu_device_kind", return_value="TPU7x"
            ),
            pallas_export.tpu_info_for_cpu_export(),
        ):
            small = dma_sites(128)
            self.assertGreater(small, 0)
            self.assertEqual(small, dma_sites(256))


if __name__ == "__main__":
    unittest.main()
