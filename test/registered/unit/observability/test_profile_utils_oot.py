# SPDX-License-Identifier: Apache-2.0
"""Unit tests for V2 profiler creation on out-of-tree platforms."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.observability import profile_utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


_BASE_KWARGS = dict(
    output_dir="/tmp/prof",
    output_prefix="pref",
    output_suffix="suf",
    profile_id="pid",
    cpu_group=None,
    first_rank_in_node=True,
)


class TestProfilerBaseCreateOOT(CustomTestCase):
    def test_oot_platform_creates_single_torch_profiler_for_combined_activities(self):
        fake_oot = SimpleNamespace(
            is_out_of_tree=lambda: True,
            get_torch_profiler_activity_str=lambda: "CUSTOM_DEV",
        )
        cases = (
            (["CPU"], 1),
            (["GPU"], 1),
            (["CUSTOM_DEV"], 1),
            (["CPU", "CUSTOM_DEV"], 1),
            (["GPU", "CUSTOM_DEV"], 1),
            (["CPU", "GPU", "CUSTOM_DEV"], 1),
            (["MEM"], 0),
        )
        with patch.object(profile_utils, "current_platform", fake_oot):
            for activities, expected_torch_count in cases:
                with self.subTest(activities=activities):
                    profiler = profile_utils._ProfilerBase.create(
                        activities=activities,
                        with_stack=False,
                        record_shapes=False,
                        **_BASE_KWARGS,
                    )
                    torch_inners = [
                        inner
                        for inner in profiler.inners
                        if isinstance(inner, profile_utils._ProfilerTorch)
                    ]
                    self.assertEqual(len(torch_inners), expected_torch_count)

    def test_in_tree_platform_ignores_oot_activity(self):
        fake_intree = SimpleNamespace(is_out_of_tree=lambda: False)
        with patch.object(profile_utils, "current_platform", fake_intree):
            profiler = profile_utils._ProfilerBase.create(
                activities=["CUSTOM_DEV"],
                with_stack=False,
                record_shapes=False,
                **_BASE_KWARGS,
            )
            self.assertEqual(profiler.inners, [])


if __name__ == "__main__":
    unittest.main()
