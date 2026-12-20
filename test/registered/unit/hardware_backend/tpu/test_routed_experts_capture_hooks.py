"""CPU contract for the routed-experts readback hook: a rank that traces the capture
writes but keeps no host cache returns no rows, unless it is a PP stage."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import types
import unittest
from unittest.mock import patch

import torch
from parameterized import parameterized

from sglang.srt.layers import dp_attention
from sglang.srt.state_capturer import routed_experts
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
            ("first_rank", 0, [3, 3], 8, False, None, 0),
            ("second_rank", 1, [3, 3], 8, False, None, 8),
            ("no_padding", 1, [8, 8], 8, False, None, 8),
            ("prior_stride", 1, [3, 3], 8, True, 6, 6),
            ("empty_rank", 1, [3, 0], 8, False, None, 8),
        ]
    )
    def test_capture_uses_decoder_stride_and_request_length(
        self, _, rank, counts, bucket, can_run_graph, graph_batch, start
    ):
        batch = types.SimpleNamespace(
            dp_padding_mode=dp_attention.DpPaddingMode.MAX_LEN,
            global_num_tokens_cpu=counts,
            out_cache_loc=torch.arange(counts[rank]),
            out_cache_loc_virtual=None,
        )
        cls = routed_experts.RoutedExpertsCapturer
        capturer = object.__new__(cls)
        capturer.host_cache = types.SimpleNamespace()
        capturer.device_cache = types.SimpleNamespace(
            buffer=torch.arange(16).view(16, 1, 1)
        )
        capturer.stage_start_layer, capturer.stage_end_layer = 0, 1
        capturer.topk_size = 1
        with (
            patch.object(dp_attention, "get_local_dp_buffer_len", return_value=bucket),
            patch.object(dp_attention, "dp_slot_in", return_value=rank),
            patch.object(routed_experts, "is_dp_attention_enabled", return_value=True),
            patch.object(
                routed_experts, "_is_scattered_a2a_backend", return_value=False
            ),
        ):
            result = skip_readback_without_host_cache(
                cls.on_forward_end,
                capturer,
                batch,
                can_run_graph,
                graph_batch,
                no_copy_to_cpu=True,
            )
        torch.testing.assert_close(
            result.topk.flatten(), torch.arange(start, start + counts[rank])
        )
        self.assertEqual(result.out_cache_loc.shape[0], counts[rank])


if __name__ == "__main__":
    unittest.main()
