# SPDX-License-Identifier: Apache-2.0
"""Guard that TPU CI executes in Mode B (SGLANG_PLATFORM=tpu_oot plugin mode)."""

import os
import unittest
from importlib.metadata import entry_points

from sglang.srt.platforms import current_platform
from sglang.srt.plugins import load_plugins
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import hooks as tpu_hooks
from sglang_tpu.platform import TpuOOTPlatform

register_tpu_ci(est_time=10, suite="stage-a-test-tpu-unit", chips=1)


def _norm_dist(name: str) -> str:
    return name.replace("_", "-").lower()


class TestTpuModeBGuard(CustomTestCase):
    def test_tpu_plugin_entry_points_are_registered(self):
        platform_eps = {
            ep.name: _norm_dist(ep.dist.name)
            for ep in entry_points(group="sglang.srt.platforms")
            if ep.dist is not None
        }
        plugin_eps = {
            ep.name: _norm_dist(ep.dist.name)
            for ep in entry_points(group="sglang.srt.plugins")
            if ep.dist is not None
        }
        self.assertEqual(platform_eps.get("tpu_oot"), "sglang-tpu")
        self.assertEqual(plugin_eps.get("tpu_oot_hooks"), "sglang-tpu")

    def test_ci_runs_in_out_of_tree_plugin_mode(self):
        """PR-gate TPU CI must resolve TpuOOTPlatform and load plugin hooks."""
        selected = os.environ.get("SGLANG_PLATFORM")
        in_ci = os.environ.get("SGLANG_IS_IN_CI", "").lower() == "true"
        if in_ci:
            self.assertEqual(
                selected,
                "tpu_oot",
                f"TPU CI must run with SGLANG_PLATFORM=tpu_oot, got {selected!r}",
            )
        if in_ci or selected in (None, "", "tpu_oot"):
            load_plugins()
            self.assertTrue(current_platform.is_out_of_tree())
            self.assertTrue(current_platform.is_tpu())
            self.assertIsInstance(current_platform, TpuOOTPlatform)
            self.assertTrue(tpu_hooks._registered)


if __name__ == "__main__":
    unittest.main()
