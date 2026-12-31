"""Verify where the TPU hook reads captured expert IDs and which ranks receive them."""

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
from sglang_tpu.hooks.routed_experts_capture import read_routed_experts_on_forward_end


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
            read_routed_experts_on_forward_end(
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
            ("host_cache", 1, [3, 2], 8, False, None, 8),
            ("pipeline", 1, [3, 2], 8, False, None, 8),
            ("ragged", 1, [3, 2], 8, False, None, 3),
            ("single_rank", 0, [3], 8, False, None, 0),
        ]
    )
    def test_capture_uses_decoder_stride_and_request_length(
        self, case, rank, counts, bucket, can_run_graph, graph_batch, start
    ):
        padding = dp_attention.DpPaddingMode
        batch = types.SimpleNamespace(
            dp_padding_mode=padding.SUM_LEN if case == "ragged" else padding.MAX_LEN,
            global_num_tokens_cpu=counts,
            out_cache_loc=torch.arange(counts[rank]),
            out_cache_loc_virtual=None,
        )
        cls = routed_experts.RoutedExpertsCapturer
        capturer = object.__new__(cls)
        capturer.is_pipelined = case == "pipeline"
        cache = torch.full((8, 1, 1), -1)
        capturer.host_cache = (
            None if capturer.is_pipelined else types.SimpleNamespace(buffer=cache)
        )
        capturer.device_cache = types.SimpleNamespace(
            buffer=torch.arange(16).view(16, 1, 1)
        )
        capturer.stage_start_layer, capturer.stage_end_layer = 0, 1
        capturer.topk_size = 1
        with (
            patch.object(
                dp_attention, "get_local_dp_buffer_len", return_value=bucket
            ) as stride,
            patch.object(dp_attention, "dp_slot_in", return_value=rank),
            patch.object(routed_experts, "is_dp_attention_enabled", return_value=True),
            patch.object(
                routed_experts, "_is_scattered_a2a_backend", return_value=False
            ),
        ):
            result = read_routed_experts_on_forward_end(
                cls.on_forward_end,
                capturer,
                batch,
                can_run_graph,
                graph_batch,
                no_copy_to_cpu=case not in ("host_cache", "pipeline"),
            )
        if case in ("ragged", "single_rank", "prior_stride"):
            stride.assert_not_called()
        expected = torch.arange(start, start + counts[rank])
        if case == "host_cache":
            self.assertIsNone(result)
            torch.testing.assert_close(cache[: counts[rank]].flatten(), expected)
            self.assertTrue((cache[counts[rank] :] == -1).all())
            return
        torch.testing.assert_close(result.topk.flatten(), expected)
        self.assertEqual(result.out_cache_loc.shape[0], counts[rank])

    def test_virtual_cache_loc_truncates_padded_dp_slice(self):
        batch = types.SimpleNamespace(
            dp_padding_mode=dp_attention.DpPaddingMode.MAX_LEN,
            global_num_tokens_cpu=[3, 3],
            out_cache_loc=torch.arange(3),
            out_cache_loc_virtual=torch.arange(2),
        )
        cls = routed_experts.RoutedExpertsCapturer
        capturer = object.__new__(cls)
        capturer.is_pipelined = False
        capturer.host_cache = types.SimpleNamespace(buffer=torch.full((8, 1, 1), -1))
        capturer.device_cache = types.SimpleNamespace(
            buffer=torch.arange(16).view(16, 1, 1)
        )
        capturer.stage_start_layer, capturer.stage_end_layer = 0, 1
        capturer.topk_size = 1
        with (
            patch.object(dp_attention, "get_local_dp_buffer_len", return_value=8),
            patch.object(dp_attention, "dp_slot_in", return_value=1),
            patch.object(routed_experts, "is_dp_attention_enabled", return_value=True),
            patch.object(
                routed_experts, "_is_scattered_a2a_backend", return_value=False
            ),
        ):
            result = read_routed_experts_on_forward_end(
                cls.on_forward_end,
                capturer,
                batch,
                can_run_graph=False,
                cuda_graph_batch=None,
                no_copy_to_cpu=True,
            )
        torch.testing.assert_close(result.topk.flatten(), torch.tensor([8, 9]))
        self.assertEqual(result.out_cache_loc.shape[0], 2)

    @parameterized.expand([("zero", 0), ("too_small", 2)])
    def test_invalid_dp_stride_raises(self, _, bucket):
        batch = types.SimpleNamespace(
            dp_padding_mode=dp_attention.DpPaddingMode.MAX_LEN,
            global_num_tokens_cpu=[3, 3],
            out_cache_loc=torch.arange(3),
            out_cache_loc_virtual=None,
        )
        capturer = types.SimpleNamespace(has_host_cache=True, is_pipelined=False)
        with (
            patch.object(dp_attention, "get_local_dp_buffer_len", return_value=bucket),
            self.assertRaisesRegex(
                RuntimeError,
                f"Attention-DP capture stride {bucket} is smaller than max per-rank token count 3.",
            ),
        ):
            read_routed_experts_on_forward_end(
                lambda *args, **kwargs: None,
                capturer,
                batch,
                can_run_graph=False,
                cuda_graph_batch=None,
                no_copy_to_cpu=True,
            )


if __name__ == "__main__":
    unittest.main()
