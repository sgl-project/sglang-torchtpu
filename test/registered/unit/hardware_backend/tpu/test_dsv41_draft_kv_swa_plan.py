"""SGLANG_TPU_DSV41_DRAFT_KV_SWA_PLAN: the DSpark draft-KV write plans its SWA
publish once for all draft stages and publishes every stage through the planned
path (the same csa2 ops the forwards use under SWA_PUBLISH_PLAN, whose pool
contents equal the native publish); flag off, and at the fused swa_pack buckets,
every stage keeps the native publish. Checked through the public entry
(dspark.write_target_hidden_kv) with the csa2 ops recorded; the published pages
with the plan on equal those with it off, with the SparseCore writers emulated
(DraftKvSwaPlanOutputTest; the kernels themselves on TPU in
test/registered/tpu/unit/test_dsv41_draft_kv_swa_plan_tpu.py)."""

import unittest
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


class _Stage:
    def __init__(self, layer_id):
        attn = mock.Mock(layer_id=layer_id)
        attn.wkv = lambda x, i=layer_id: (x[:, :8] + i, None)
        attn.kv_norm = lambda kv: kv
        attn.freqs_cis = None
        self.self_attn = attn


class _Pool:
    def __init__(self, shape, last_shape=None):
        self.pages = {i: torch.zeros(shape) for i in (10, 11, 12)}
        if last_shape is not None:
            self.pages[12] = torch.zeros(last_shape)

    def get_swa_pages(self, layer_id):
        return self.pages[layer_id]


class DraftKvSwaPlanTest(unittest.TestCase):
    def _run(
        self,
        flag,
        tokens,
        shape=(4, 2, 8),
        last_shape=None,
        sc_pack=True,
        buckets=False,
    ):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import dspark
        from sglang_tpu.models.deepseek_v41.ops import csa2

        calls = []
        plan = (torch.tensor([7]),)
        dspark._DRAFT_KV_PLAN_LOGGED.clear()

        def publish(pages, records, kv):
            self.assertEqual(records.dtype, torch.int32)
            calls.append(("native", records.tolist(), float(kv[0, 0])))
            return torch.full_like(pages, float(kv[0, 0]))

        def swa_plan(pages, records):
            self.assertEqual(records.dtype, torch.int32)
            calls.append(("plan", tuple(pages.shape), records.tolist()))
            return plan

        def planned(pages, got_plan, kv):
            calls.append(("planned", got_plan is plan, float(kv[0, 0])))
            return torch.full_like(pages, float(kv[0, 0]))

        model = mock.Mock()
        model.stages = [_Stage(10), _Stage(11), _Stage(12)]
        model.project_target_hidden = lambda h: h
        pool = _Pool(shape, last_shape)
        # Valid records past the null page 0 (page_size 2 here).
        records = torch.arange(tokens, dtype=torch.int64) + 2
        with (
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_KV_SWA_PLAN.override(flag),
            tpu_envs.SGLANG_TPU_DSV41_SWA_SC_PACK.override(sc_pack),
            tpu_envs.SGLANG_TPU_DSV41_SWA_SC_PACK_BUCKETS.override(buckets),
            mock.patch.object(csa2, "publish_swa", side_effect=publish),
            mock.patch.object(csa2, "swa_plan", side_effect=swa_plan),
            mock.patch.object(csa2, "publish_swa_planned", side_effect=planned),
            mock.patch.object(dspark, "apply_rope", side_effect=lambda kv, p, f: kv),
        ):
            dspark.write_target_hidden_kv(
                model,
                main_hidden=torch.zeros(tokens, 16),
                swa_loc=records,
                positions=torch.zeros(tokens, dtype=torch.int64),
                pool=pool,
            )
        # Every stage's result reaches its own pages (copy_ of the op output).
        for i, layer in enumerate((10, 11, 12)):
            self.assertTrue(bool((pool.pages[layer] == float(layer)).all()), (i, calls))
        return calls

    def test_flag_off_keeps_the_native_publish(self):
        calls = self._run(False, 6)
        self.assertEqual([c[0] for c in calls], ["native"] * 3)
        self.assertEqual(calls[0][1], list(range(2, 8)))

    def test_flag_on_plans_once_and_publishes_every_stage_planned(self):
        calls = self._run(True, 6)
        self.assertEqual(
            [c[0] for c in calls], ["plan", "planned", "planned", "planned"]
        )
        self.assertEqual(calls[0], ("plan", (4, 2, 8), list(range(2, 8))))
        self.assertTrue(all(c[1] for c in calls[1:]))
        self.assertEqual([c[2] for c in calls[1:]], [10.0, 11.0, 12.0])

    def test_fused_swa_pack_buckets_keep_the_native_publish(self):
        from sglang_tpu.models.deepseek_v41.kernels.decode_preparation import (
            SWA_PACK_TOKENS,
        )

        for tokens in sorted(SWA_PACK_TOKENS):
            calls = self._run(True, tokens, shape=(400, 2, 8))
            self.assertEqual([c[0] for c in calls], ["native"] * 3, tokens)

    def test_swa_sc_pack_buckets_plan_the_decode_sized_buckets(self):
        from sglang_tpu.models.deepseek_v41.kernels.decode_preparation import (
            SWA_PACK_TOKENS,
        )
        from sglang_tpu.models.deepseek_v41.kernels.paged_swa import SC_PACK_MAX_ROWS

        for tokens in sorted(SWA_PACK_TOKENS):
            calls = self._run(True, tokens, shape=(400, 2, 8), buckets=True)
            # The draft keeps its own row limit: 192 / 288 stay native.
            want = "plan" if tokens <= SC_PACK_MAX_ROWS else "native"
            self.assertEqual(calls[0][0], want, tokens)
        # Without the SparseCore pack the buckets keep the native publish.
        calls = self._run(True, 96, shape=(400, 2, 8), sc_pack=False, buckets=True)
        self.assertEqual([c[0] for c in calls], ["native"] * 3)

    def test_needs_sc_pack_and_decode_sized_publishes(self):
        from sglang_tpu.models.deepseek_v41.kernels.paged_swa import SC_PACK_MAX_ROWS

        # Without the SparseCore pack the planned path buys nothing: stay native.
        calls = self._run(True, 6, sc_pack=False)
        self.assertEqual([c[0] for c in calls], ["native"] * 3)
        # Extend-sized publishes keep the native path; the bound itself plans.
        big = SC_PACK_MAX_ROWS + 1
        calls = self._run(True, big, shape=(400, 2, 8))
        self.assertEqual([c[0] for c in calls], ["native"] * 3)
        calls = self._run(True, SC_PACK_MAX_ROWS, shape=(400, 2, 8))
        self.assertEqual(calls[0][0], "plan")

    def test_a_stage_with_other_pages_shape_gets_its_own_plan(self):
        calls = self._run(True, 6, last_shape=(5, 2, 8))
        self.assertEqual(
            [c[0] for c in calls], ["plan", "planned", "planned", "plan", "planned"]
        )
        self.assertEqual(calls[3][1], (5, 2, 8))


if __name__ == "__main__":
    unittest.main()
