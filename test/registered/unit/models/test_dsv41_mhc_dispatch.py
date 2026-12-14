"""The mHC boundary dispatch: G-B-lite for small rows, shifted mHC above, else original."""

import os
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.models.deepseek_v41 import hooks, qa_chain_op
from sglang_tpu.models.deepseek_v41.ops import mhc as tpu_mhc

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _y(rows):
    return SimpleNamespace(device=SimpleNamespace(type="tpu"), shape=(rows, 5120))


class MhcDispatchTest(CustomTestCase):
    def run_dispatch(self, rows, gblite, shifted, max_rows=None):
        env = (
            {}
            if max_rows is None
            else {"SGLANG_TPU_DSV41_MHC_GBLITE_MAX_ROWS": str(max_rows)}
        )
        original = mock.Mock(return_value="original")
        with (
            mock.patch.dict(os.environ, env),
            mock.patch.object(
                qa_chain_op, "try_boundary_qa", return_value=gblite
            ) as qa,
            mock.patch.object(
                tpu_mhc, "fused_target_boundary", return_value=shifted
            ) as fused,
        ):
            out = hooks.tpu_dsv41_shifted_mhc(
                original, "hc", _y(rows), "r", "c", "next"
            )
        return out, qa.call_count, fused.call_count

    def test_small_rows_take_gblite_first(self):
        self.assertEqual(self.run_dispatch(48, "gb", "sh"), ("gb", 1, 0))

    def test_gblite_decline_falls_to_shifted(self):
        self.assertEqual(self.run_dispatch(96, None, "sh"), ("sh", 1, 1))

    def test_rows_above_threshold_skip_gblite(self):
        self.assertEqual(self.run_dispatch(192, "gb", "sh"), ("sh", 0, 1))
        self.assertEqual(self.run_dispatch(128, "gb", "sh", max_rows=96), ("sh", 0, 1))

    def test_wide_rows_take_gblite_past_the_threshold(self):
        with mock.patch.dict(
            os.environ, {"SGLANG_TPU_DSV41_MHC_QA_WIDE_ROWS": "144,192"}
        ):
            self.assertEqual(self.run_dispatch(192, "gb", "sh"), ("gb", 1, 0))
            self.assertEqual(self.run_dispatch(140, "gb", "sh"), ("gb", 1, 0))
            self.assertEqual(self.run_dispatch(160, "gb", "sh"), ("sh", 0, 1))

    def test_both_decline_runs_original(self):
        self.assertEqual(self.run_dispatch(48, None, None), ("original", 1, 1))

    def test_shifted_env_off_declines_rows(self):
        with mock.patch.dict(os.environ, {"SGLANG_TPU_DSV41_SHIFTED_MHC": "0"}):
            self.assertFalse(tpu_mhc._use_shifted_mhc_for_rows(192))
        self.assertTrue(tpu_mhc._use_shifted_mhc_for_rows(192))

    def test_min_rows_env_opens_small_seams(self):
        # A c4 verify seam (6 rows per rank) declines at the default floor.
        self.assertFalse(tpu_mhc._use_shifted_mhc_for_rows(6))
        env = {"SGLANG_TPU_DSV41_SHIFTED_MHC_MIN_ROWS": "1"}
        with mock.patch.dict(os.environ, env):
            self.assertTrue(tpu_mhc._use_shifted_mhc_for_rows(6))
            self.assertFalse(tpu_mhc._use_shifted_mhc_for_rows(0))

    def test_no_next_runs_original(self):
        original = mock.Mock(return_value="original")
        self.assertEqual(
            hooks.tpu_dsv41_shifted_mhc(original, "hc", _y(48), "r", "c", None),
            "original",
        )


class FlatCollapseTest(CustomTestCase):
    def test_flat_collapse_matches_view_reduce(self):
        import torch

        from sglang_tpu.envs import envs

        g = torch.Generator().manual_seed(0)
        x = torch.randn(6, 4 * 8, generator=g).bfloat16()
        pre = torch.rand(6, 4, generator=g)
        view = hooks.tpu_dsv41_hc_combine(None, x, pre, 4, torch.bfloat16)
        with envs.SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE.override(True):
            flat = hooks.tpu_dsv41_hc_combine(None, x, pre, 4, torch.bfloat16)
            # Other stream counts keep the view.
            x3 = x[:, :24]
            self.assertTrue(
                torch.equal(
                    hooks.tpu_dsv41_hc_combine(None, x3, pre[:, :3], 3, torch.float32),
                    (pre[:, :3, None] * x3.reshape(6, 3, 8).float()).sum(1),
                )
            )
        # Close, not bitwise: torch_tpu rounds the view's products to BF16 and the
        # flat form multiplies in f32; CPU also reduces in another order.
        torch.testing.assert_close(flat, view, rtol=2**-7, atol=1e-6)

    def test_flat_collapse_bf16_rounds_each_product(self):
        """MHC_FLAT_COLLAPSE_BF16: each slice product rounded to BF16, then the
        (s0 + s2) + (s1 + s3) f32 sum, exactly (CPU computes as written; the TPU
        test checks it against the view bit for bit)."""
        import torch

        from sglang_tpu.envs import envs

        g = torch.Generator().manual_seed(1)
        x = torch.randn(6, 4 * 8, generator=g).bfloat16()
        pre = torch.rand(6, 4, generator=g) * 2
        with (
            envs.SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE.override(True),
            envs.SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE_BF16.override(True),
        ):
            got = hooks.tpu_dsv41_hc_combine(None, x, pre, 4, torch.bfloat16)
        p = [
            (pre[:, k : k + 1] * x[:, 8 * k : 8 * (k + 1)].float()).bfloat16().float()
            for k in range(4)
        ]
        want = ((p[0] + p[2]) + (p[1] + p[3])).bfloat16()
        self.assertTrue(torch.equal(got.view(torch.int16), want.view(torch.int16)))
        # Positive control: the f32-product flat form differs somewhere.
        with (
            envs.SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE.override(True),
            envs.SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE_BF16.override(False),
        ):
            plain = hooks.tpu_dsv41_hc_combine(None, x, pre, 4, torch.bfloat16)
        self.assertFalse(torch.equal(plain.view(torch.int16), want.view(torch.int16)))

    def test_flat_collapse_bf16_compiles_fullgraph(self):
        """Dynamo fullgraph traces the BF16 flat form (no logger graph break)."""
        import torch

        from sglang_tpu.envs import envs

        torch._dynamo.reset()
        rows = 10  # a row count no other test logs, so the trace takes the log path
        hooks._FLAT_BF16_LOGGED.discard(rows)
        x = torch.randn(rows, 4 * 8).bfloat16()
        pre = torch.rand(rows, 4)
        with (
            envs.SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE.override(True),
            envs.SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE_BF16.override(True),
        ):
            fn = torch.compile(
                lambda a, b: hooks.tpu_dsv41_hc_combine(None, a, b, 4, torch.bfloat16),
                backend="eager",
                fullgraph=True,
            )
            compiled = fn(x, pre)  # traced cold, before any eager call
            self.assertNotIn(rows, hooks._FLAT_BF16_LOGGED)  # no log under Dynamo
            eager = hooks.tpu_dsv41_hc_combine(None, x, pre, 4, torch.bfloat16)
            self.assertIn(rows, hooks._FLAT_BF16_LOGGED)  # eager still logs
            self.assertTrue(torch.equal(compiled, eager))


if __name__ == "__main__":
    unittest.main()
