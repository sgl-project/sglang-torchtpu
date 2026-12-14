"""SGLANG_TPU_DSV41_SWA_SC_PACK_BUCKETS: a verify publish at a fused sort + pack
bucket (96 / 192 / 288, 144 with SWA_PACK_144) takes the planned SparseCore pack
instead, wherever the SC pack takes that count; flag off, and wherever it
doesn't, the bucket keeps csa2 publish_swa (the sort-pack). Checked through
attention_backend's _publish_swa with the csa2 ops recorded, and the predicate
sc_pack_takes_bucket. The pool contents of both paths are bitwise equal on TPU."""

import contextlib
import types
import unittest

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@contextlib.contextmanager
def _flags(*, buckets, sc_pack=True, extend=True, plan=True, pack144=True):
    from sglang_tpu.envs import envs as e

    with (
        e.SGLANG_TPU_DSV41_SWA_SC_PACK_BUCKETS.override(buckets),
        e.SGLANG_TPU_DSV41_SWA_SC_PACK.override(sc_pack),
        e.SGLANG_TPU_DSV41_SWA_SC_PACK_EXTEND.override(extend),
        e.SGLANG_TPU_DSV41_SWA_PUBLISH_PLAN.override(plan),
        e.SGLANG_TPU_DSV41_SWA_PACK_144.override(pack144),
    ):
        yield


def _publish(rows, layers=3):
    """_publish_swa over ``layers`` layers of one forward; the recorded csa2 calls."""
    from sglang_tpu.models.deepseek_v41.attention_backend import DSV41TPUAttnBackend

    calls = []
    ops = types.SimpleNamespace(
        publish_swa=lambda swa, rec, kv: calls.append("native") or swa,
        swa_plan=lambda swa, rec: calls.append("plan") or ("plan",),
        publish_swa_planned=lambda swa, plan, kv: calls.append("planned") or swa,
    )
    backend = types.SimpleNamespace(csa2_ops=ops)
    metadata = types.SimpleNamespace(swa_publish_plan=None, swa_publish_plan_shape=None)
    swa = torch.zeros(8, 64, 512)
    records = torch.arange(rows, dtype=torch.int32) + 64
    for _ in range(layers):
        DSV41TPUAttnBackend._publish_swa(backend, metadata, swa, records, swa[:rows, 0])
    return calls


class PublishRoutingTest(unittest.TestCase):
    def test_flag_off_buckets_keep_the_sort_pack(self):
        with _flags(buckets=False):
            for rows in (96, 144, 192, 288):
                self.assertEqual(_publish(rows), ["native"] * 3, rows)
            # Non-bucket counts plan once and publish planned, as before.
            self.assertEqual(_publish(72), ["plan", "planned", "planned", "planned"])

    def test_flag_on_buckets_take_the_planned_sc_pack(self):
        with _flags(buckets=True):
            for rows in (96, 144, 192, 288):
                self.assertEqual(
                    _publish(rows), ["plan", "planned", "planned", "planned"], rows
                )

    def test_only_where_the_sc_pack_takes_the_count(self):
        # SC pack off: the planned path would TC-pack; the buckets keep the sort-pack.
        with _flags(buckets=True, sc_pack=False):
            self.assertEqual(_publish(96), ["native"] * 3)
        # Without SC_PACK_EXTEND the SC pack stops at SC_PACK_MAX_ROWS (128).
        with _flags(buckets=True, extend=False):
            self.assertEqual(_publish(96)[0], "plan")
            self.assertEqual(_publish(144), ["native"] * 3)
        # Without SWA_PUBLISH_PLAN nothing plans.
        with _flags(buckets=True, plan=False):
            self.assertEqual(_publish(96), ["native"] * 3)


class PredicateTest(unittest.TestCase):
    def test_sc_pack_takes_bucket(self):
        from sglang_tpu.models.deepseek_v41.kernels.decode_preparation import (
            sc_pack_takes_bucket,
        )

        with _flags(buckets=False):
            self.assertFalse(sc_pack_takes_bucket(96))
        with _flags(buckets=True):
            self.assertTrue(sc_pack_takes_bucket(96))
            self.assertTrue(sc_pack_takes_bucket(288))
        with _flags(buckets=True, extend=False):
            self.assertTrue(sc_pack_takes_bucket(96))
            self.assertFalse(sc_pack_takes_bucket(144))
        with _flags(buckets=True, sc_pack=False):
            self.assertFalse(sc_pack_takes_bucket(96))


if __name__ == "__main__":
    unittest.main()
