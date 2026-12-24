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
    from jax.extend import core

    from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_tpu_ci(est_time=5, suite="stage-a-test-tpu-unit", chips=1)


def _equations(jaxpr):
    for eqn in jaxpr.eqns:
        yield eqn
        for sub in core.jaxprs_in_params(eqn.params):
            yield from _equations(sub)


def _dma_sites(jaxpr):
    return sum(eqn.primitive.name == "dma_start" for eqn in _equations(jaxpr))


def _trace_decode(*, batch, num_q_heads, page_size, kv_len, **kwargs):
    pages_per_seq = 16
    pages = batch * pages_per_seq
    q = jax.ShapeDtypeStruct((batch, num_q_heads, 128), jnp.bfloat16)
    kv = jax.ShapeDtypeStruct((batch, 1, 128), jnp.bfloat16)
    cache = jax.ShapeDtypeStruct(
        rpa.get_kv_cache_shape(pages, page_size, 1, 128, jnp.bfloat16), jnp.bfloat16
    )
    offsets = jnp.arange(batch + 1, dtype=jnp.int32)
    with (
        patch.object(rpa, "get_tpu_version", return_value=7),
        patch.object(pallas_export, "get_pallas_tpu_device_kind", return_value="TPU7x"),
        pallas_export.tpu_info_for_cpu_export(),
    ):
        return jax.make_jaxpr(partial(rpa.ragged_paged_attention, **kwargs))(
            q,
            kv,
            kv,
            cache,
            jnp.full((batch,), kv_len, dtype=jnp.int32),
            jnp.arange(pages, dtype=jnp.int32),
            offsets,
            offsets * pages_per_seq * page_size,
            jnp.full((3,), batch, dtype=jnp.int32),
            None,
        ).jaxpr


@unittest.skipUnless(HAS_JAX, "requires JAX")
class TestRpaV3FetchBkv(unittest.TestCase):
    def test_dma_sites_do_not_scale_with_pages_per_block(self):
        # Only vary the decode block capacity, not the number of live tokens.
        def dma_sites(block_size):
            trace = _trace_decode(
                batch=1,
                num_q_heads=4,
                page_size=16,
                kv_len=10,
                d_block_sizes=(1, block_size, 1, 128),
                m_block_sizes=(8, 128, 8, 128),
            )
            return _dma_sites(trace)

        small = dma_sites(128)
        self.assertGreater(small, 0)
        self.assertEqual(small, dma_sites(256))

    def test_default_decode_dma_site_bound(self):
        trace = _trace_decode(
            batch=64,
            num_q_heads=8,
            page_size=512,
            kv_len=64,
            sm_scale=0.125,
            vmem_limit_bytes=64 * 1024 * 1024,
        )
        # The trace also contains a mixed kernel. Count only decode: the
        # budget must rule out even one unrolled fetch of all 16 pages.
        decode = [
            eqn.params["jaxpr"]
            for eqn in _equations(trace)
            if eqn.primitive.name == "pallas_call"
            and eqn.params["name"].startswith("RPAd-")
        ]
        self.assertEqual(len(decode), 1)
        sites = _dma_sites(decode[0])
        self.assertGreater(sites, 0)
        self.assertLessEqual(sites, 12)


if __name__ == "__main__":
    unittest.main()
