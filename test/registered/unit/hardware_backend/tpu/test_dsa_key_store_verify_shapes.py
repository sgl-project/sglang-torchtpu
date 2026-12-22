# SPDX-License-Identifier: Apache-2.0
"""The DSA index-key writers at Kimi-K3.1 DFlash verify shapes, on CPU.

A verify stores 8 keys per request, so from 3 requests on (more than 16 tokens)
the indexer takes the XLA whole-row scatter instead of the Pallas writer. For
padded batches of B in {1, 2, 4, 8, 16} requests, bs <= B of them real, the XLA
path (``store_index_keys(key_store="xla")``) and ``store_keys_pallas`` (TPU
interpret mode, no DMA race allowed) must each leave the cache equal, byte for
byte, to a numpy placement of each real token's record at its (page, row,
byte), with 8 * bs records changed. Requests start page-aligned, mid-row, or
cross a page boundary; padded requests are not stored.
"""

import functools
import importlib.util
import os
import unittest
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

from sglang.test.test_utils import CustomTestCase

_HAS_DEPS = all(importlib.util.find_spec(m) for m in ("jax", "torch_tpu"))
if _HAS_DEPS:
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.attention.pallas.dsa_index_topk import (
        index_key_cache_shape,
        key_records,
        store_index_keys,
    )
    from sglang_tpu.attention.pallas.dsa_key_store import store_keys_pallas
    from sglang_tpu.attention.pallas.util import quantize_fp8_ue8m0

_PAGE, _HEAD_DIM, _Q = 128, 128, 8  # K3.1 page size, index_head_dim; verify width
_PAGES_PER_SEQ, _NUM_PAGES = 5, 96
# Each request's first slot in its page, cycled: crosses a page and starts
# mid-row, mid-row (3 rows), page-aligned, crosses at slot 127 (3 rows), ...
_STARTS = (122, 5, 0, 127, 66, 124, 3, 64)
# (padded batch B, real requests bs)
_CASES = ((1, 1), (2, 1), (2, 2), (4, 3), (4, 4), (8, 5), (8, 8), (16, 13), (16, 16))


def _batch(rng, num_seqs, bs):
    first_page = rng.integers(0, _PAGES_PER_SEQ - 1, num_seqs)
    kv = first_page * _PAGE + np.resize(_STARTS, num_seqs) + _Q  # counts the 8
    pages = rng.choice(_NUM_PAGES, num_seqs * _PAGES_PER_SEQ, replace=False)
    cu = np.arange(num_seqs + 1) * _Q
    t = num_seqs * _Q
    key = rng.standard_normal((t, _HEAD_DIM)) * rng.uniform(0.01, 30, (t, 1))
    key[rng.integers(0, t)] = 0  # an all-zero key gets scale 1
    shape = index_key_cache_shape(_NUM_PAGES, _PAGE, _HEAD_DIM)
    cache = rng.integers(0, 256, shape, dtype=np.uint8)
    ints = [a.astype(np.int32) for a in (kv, pages, cu, np.full(3, bs))]
    return cache, jnp.asarray(key, jnp.bfloat16), *ints


def _reference(cache, key, kv, pages, cu, dist):
    """Each real token's record at its (page, row, byte), placed one by one."""
    k_fp8, _, scale_byte = quantize_fp8_ue8m0(key)
    records = np.asarray(key_records(cache, k_fp8, scale_byte))
    want = cache.copy()
    for s in range(dist[2]):
        for t in range(cu[s], cu[s + 1]):
            pos = kv[s] - (cu[s + 1] - t)
            page = pages[s * _PAGES_PER_SEQ + pos // _PAGE]
            slot = pos % _PAGE
            want[page, slot // 4, slot % 4] = records[t]
    return want


@unittest.skipUnless(_HAS_DEPS, "requires JAX and torch_tpu")
class TestDsaKeyStoreVerifyShapes(CustomTestCase):
    def _check(self, store, check_races=False):
        rng = np.random.default_rng(0)
        for num_seqs, bs in _CASES:
            with self.subTest(B=num_seqs, bs=bs):
                args = _batch(rng, num_seqs, bs)
                got = np.asarray(store(*args))
                np.testing.assert_array_equal(got, _reference(*args))
                self.assertEqual((got != args[0]).any(-1).sum(), _Q * bs)
                if check_races:
                    self.assertFalse(ipc.races.races_found)

    def test_xla_path(self):
        self._check(jax.jit(functools.partial(store_index_keys, key_store="xla")))

    def test_pallas_kernel_interpreted(self):
        # A clock slot per DMA: the default 2 slots miss races between two DMAs.
        params = pltpu.InterpretParams(detect_races=True, vector_clock_size=512)
        interpret = functools.partial(pl.pallas_call, interpret=params)
        with mock.patch.object(pl, "pallas_call", interpret):
            self._check(jax.jit(store_keys_pallas), check_races=True)


if __name__ == "__main__":
    unittest.main()
