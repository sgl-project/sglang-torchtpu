"""Check partial writes and the inline fallback for cancelled existence checks."""

import unittest
from concurrent.futures import Future

import gcs_test_utils as gcs_utils
import torch
from gcs_test_utils import _T0, _HitBase
from typing_extensions import override

from sglang.srt.mem_cache.hicache_storage import (
    PoolName,
    PoolTransfer,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _RefusingStore(gcs_utils.ObjectStore):
    """Refuses to write the objects whose name contains `refused`."""

    refused = ""

    @override
    def batch_write_from_ptrs(self, keys, ptrs, sizes):
        ok = [self.refused not in k for k in keys]
        accepted = super().batch_write_from_ptrs(
            [k for k, a in zip(keys, ok) if a],
            [p for p, a in zip(ptrs, ok) if a],
            [s for s, a in zip(sizes, ok) if a],
        )
        flags = iter(accepted)
        return [next(flags) if a else False for a in ok]


class TestRefusedWrite(_HitBase, CustomTestCase):
    def test_a_refused_page_is_reported_per_page_and_the_others_land(self):
        self.client = _RefusingStore()
        self.client.refused = "p1"
        store = self.store()[0]
        keys = ["p0", "p1", "p2"]
        transfer = PoolTransfer(
            name=PoolName.KV, keys=keys, host_indices=torch.arange(12)
        )
        self.assertEqual(
            store.batch_set_v2([transfer]), {PoolName.KV: [True, False, True]}
        )
        self.assertEqual(store.batch_exists(keys), 1)


class TestCancelledExistenceCheck(_HitBase, CustomTestCase):
    def test_a_cancelled_exists_check_falls_back_to_the_inline_check(self):
        store = self.store()[0]
        keys = ["p0", "p1"]
        self.write(store, keys, _T0)
        self.write(store, keys[-1:], _T0, PoolName.SWA)
        transfers = [self.tail(keys[-1])]
        lost = Future()
        lost.cancel()
        with self.assertLogs("sglang_tpu.hicache.gcs.existence", level="WARNING"):
            result = store.batch_exists_v2(keys, transfers, exists_future=lost)
        self.assertEqual(result.kv_hit_pages, 2)
        stats = store.stats()
        self.assertEqual(stats["full"]["exists_hits"], 2)
        self.assertEqual(stats["full"]["exists_misses"], 0)
        self.assertEqual(stats["swa"]["exists_hits"], 1)
        self.assertEqual(stats["swa"]["exists_misses"], 1)
        self.assertEqual(stats["exists_hits"], 3)
        self.assertEqual(stats["exists_misses"], 1)
        self.assertEqual(stats["exists_failures"], 0)


if __name__ == "__main__":
    unittest.main()
