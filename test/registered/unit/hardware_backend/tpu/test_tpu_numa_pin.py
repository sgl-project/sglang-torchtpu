# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for sglang_tpu.numa_pin."""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu import numa_pin

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestTpuNumaPin(unittest.TestCase):
    def test_parse_cpulist(self) -> None:
        self.assertEqual(numa_pin._parse_cpulist("0-3, 6, 2-4"), [0, 1, 2, 3, 4, 6])
        with self.assertRaises(ValueError):
            numa_pin._parse_cpulist("5-2")

    def test_resolve_node_explicit_map_and_validation(self) -> None:
        with patch.dict(
            os.environ,
            {
                "SGLANG_TPU_NUMA_MAP": "0,0,0,0,1,1,1,1",
                "TPU_VISIBLE_CHIPS": "5",
            },
            clear=False,
        ):
            self.assertEqual(numa_pin._resolve_node(None), (1, 5, 8))

        with patch.dict(
            os.environ,
            {"SGLANG_TPU_NUMA_MAP": "0,-1"},
            clear=False,
        ):
            with self.assertRaises(ValueError):
                numa_pin._resolve_node(0)

    def test_resolve_node_from_sysfs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "online"), "w", encoding="utf-8") as f:
                f.write("0-1\n")
            with patch.dict(
                os.environ,
                {"SGLANG_TPU_NUMA_MAP": "", "LOCAL_WORLD_SIZE": "8"},
                clear=False,
            ):
                os.environ.pop("TPU_VISIBLE_CHIPS", None)
                os.environ.pop("LOCAL_RANK", None)
                self.assertEqual(numa_pin._resolve_node(2, tmp), (0, 2, 8))
                self.assertEqual(numa_pin._resolve_node(6, tmp), (1, 6, 8))

    def test_disabled_by_default_and_fail_open_on_error(self) -> None:
        with patch.dict(os.environ, {"SGLANG_TPU_NUMA_PIN": "0"}, clear=False):
            self.assertEqual(
                numa_pin.apply_engine_numa_policy(0), (False, False, "disabled")
            )
        with (
            patch.dict(os.environ, {"SGLANG_TPU_NUMA_PIN": "1"}, clear=False),
            patch.object(
                numa_pin, "_resolve_node", side_effect=RuntimeError("no numa")
            ),
        ):
            aff_ok, mp_ok, detail = numa_pin.apply_engine_numa_policy(0)
            self.assertFalse(aff_ok)
            self.assertFalse(mp_ok)
            self.assertIn("error:no numa", detail)


if __name__ == "__main__":
    unittest.main()
