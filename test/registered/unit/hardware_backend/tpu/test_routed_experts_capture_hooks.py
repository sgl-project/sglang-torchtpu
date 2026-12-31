"""CPU contract for the routed-experts readback hook: a rank that traces the capture
writes but keeps no host cache returns no rows, unless it is a PP stage."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import types
import unittest
from unittest.mock import patch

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

    @parameterized.expand(
        [
            ("prefill", [128] * 8, [256] * 8, 3, 768, 128),
            ("last_chunk", [44] * 8, [256] * 8, 7, 1792, 44),
            ("decode", [2] * 8, [8] * 8, 5, 40, 2),
            ("uneven", [2, 4], [2, 4], 1, 2, 4),
        ]
    )
    def test_readback_uses_gather_stride_and_live_length(
        self, _, counts, padded, slot, start, length
    ):
        from sglang.srt.layers import dp_attention

        capturer = types.SimpleNamespace(has_host_cache=True, is_pipelined=False)
        batch = types.SimpleNamespace(global_num_tokens_cpu=counts.copy())

        def readback(
            capturer, *, forward_batch, can_run_graph, cuda_graph_batch, no_copy_to_cpu
        ):
            self.assertTrue(no_copy_to_cpu)
            return dp_attention.get_dp_local_slice_cpu(
                forward_batch, can_run_graph, cuda_graph_batch
            )

        with (
            patch.object(dp_attention, "get_dp_global_num_tokens", return_value=padded),
            patch.object(dp_attention, "dp_slot_in", return_value=slot),
        ):
            self.assertEqual(
                skip_readback_without_host_cache(
                    readback, capturer, batch, False, None, no_copy_to_cpu=True
                ),
                (start, length),
            )
        self.assertEqual(batch.global_num_tokens_cpu, counts)


if __name__ == "__main__":
    unittest.main()
