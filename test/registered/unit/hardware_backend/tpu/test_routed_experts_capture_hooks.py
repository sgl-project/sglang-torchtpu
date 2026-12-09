"""CPU contract for the routed-experts readback hook: a rank that traces the capture
writes but keeps no host cache returns no rows, unless it is a PP stage."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import types
import unittest

from parameterized import parameterized

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.hooks.routed_experts_capture import skip_readback_without_host_cache


class TestRoutedExpertsCaptureHooks(CustomTestCase):
    @parameterized.expand(
        [
            ("io_rank", True, False, "rows"),
            ("pp_stage", False, True, "rows"),
            ("other_rank", False, False, None),
        ]
    )
    def test_readback_only_where_rows_have_a_destination(
        self, _, has_host_cache, is_pipelined, expected
    ):
        capturer = types.SimpleNamespace(
            has_host_cache=has_host_cache, is_pipelined=is_pipelined
        )
        self.assertEqual(
            skip_readback_without_host_cache(
                lambda capturer, **kwargs: "rows", capturer, forward_batch=None
            ),
            expected,
        )


if __name__ == "__main__":
    unittest.main()
