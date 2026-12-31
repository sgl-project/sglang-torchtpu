import unittest
from unittest.mock import patch

import torch

from sglang.srt import platforms
from sglang.srt.layers.moe import topk as topk_module
from sglang.srt.layers.moe.topk import TopKConfig
from sglang.srt.platforms.npu import NPUSRTPlatform
from sglang.srt.platforms.xpu import XpuSRTPlatform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.platform import TpuOOTPlatform
from sglang_tpu.tpu_platform import TpuSRTPlatform

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _post_process(
    topk_ids,
    topk_weights,
    num_token_non_padded,
    *,
    platform=None,
    is_npu=False,
):
    topk_config = TopKConfig(top_k=2, allow_routed_experts_capture=False)
    router_logits = torch.zeros((topk_ids.shape[0], 8), dtype=torch.float32)
    with (
        patch.object(
            platforms,
            "_current_platform",
            TpuOOTPlatform() if platform is None else platform,
        ),
        patch.object(topk_module, "_is_cuda", False),
        patch.object(topk_module, "_is_hip", False),
        patch.object(topk_module, "_is_npu", is_npu),
    ):
        return topk_module._post_process_topk_ids(
            topk_ids,
            topk_weights,
            topk_config,
            router_logits,
            layer_id=0,
            num_token_non_padded=num_token_non_padded,
        )


class TestTopkTpuPaddedRows(CustomTestCase):
    def test_pad_rows_route_to_minus_one_with_zero_weight(self):
        for platform_cls in (TpuSRTPlatform, TpuOOTPlatform):
            for non_padded in (torch.tensor(2, dtype=torch.int32), 2):
                with self.subTest(
                    platform=platform_cls.__name__,
                    non_padded_type=type(non_padded).__name__,
                ):
                    topk_ids = torch.tensor(
                        [[1, 2], [3, 4], [5, 6], [7, 0]], dtype=torch.int32
                    )
                    topk_weights = torch.full((4, 2), 0.5, dtype=torch.float32)
                    ids_in, weights_in = topk_ids.clone(), topk_weights.clone()

                    out_ids, out_weights, _ = _post_process(
                        topk_ids,
                        topk_weights,
                        non_padded,
                        platform=platform_cls(),
                    )

                    self.assertTrue(torch.equal(out_ids[:2], topk_ids[:2]))
                    self.assertTrue(torch.equal(out_weights[:2], topk_weights[:2]))
                    self.assertTrue(
                        torch.equal(
                            out_ids[2:], torch.full((2, 2), -1, dtype=torch.int32)
                        )
                    )
                    self.assertTrue(torch.equal(out_weights[2:], torch.zeros(2, 2)))
                    # Out of place: inputs untouched (they may alias graph buffers).
                    self.assertTrue(torch.equal(topk_ids, ids_in))
                    self.assertTrue(torch.equal(topk_weights, weights_in))

    def test_no_padding_is_identity(self):
        topk_ids = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
        topk_weights = torch.rand(2, 2)
        out_ids, out_weights, _ = _post_process(
            topk_ids, topk_weights, torch.tensor(2, dtype=torch.int32)
        )
        self.assertTrue(torch.equal(out_ids, topk_ids))
        self.assertTrue(torch.equal(out_weights, topk_weights))

    def test_none_count_skips_the_branch(self):
        topk_ids = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
        topk_weights = torch.rand(2, 2)
        out_ids, out_weights, _ = _post_process(topk_ids, topk_weights, None)
        self.assertIs(out_ids, topk_ids)
        self.assertIs(out_weights, topk_weights)

    def test_triton_platforms_keep_existing_mask_and_npu_preserves_ids(self):
        # XPU (supports_triton=True) keeps in-place _mask_topk_ids_padded_region.
        topk_ids = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int32)
        topk_weights = torch.full((3, 2), 0.5, dtype=torch.float32)
        out_ids, out_weights, _ = _post_process(
            topk_ids,
            topk_weights,
            torch.tensor(2, dtype=torch.int32),
            platform=XpuSRTPlatform(),
        )
        self.assertIs(out_ids, topk_ids)
        self.assertEqual(out_ids[2].tolist(), [-1, -1])
        self.assertEqual(out_weights[2].tolist(), [0.5, 0.5])

        # NPU (supports_triton=True, _is_npu=True) must NOT mask topk_ids to -1,
        # and zeroes topk_weights instead.
        npu_ids = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int32)
        npu_weights = torch.full((3, 2), 0.5, dtype=torch.float32)
        out_ids, out_weights, _ = _post_process(
            npu_ids,
            npu_weights,
            torch.tensor(2, dtype=torch.int32),
            platform=NPUSRTPlatform(),
            is_npu=True,
        )
        self.assertEqual(out_ids[2].tolist(), [5, 6])
        self.assertEqual(out_weights[2].tolist(), [0.0, 0.0])

    def test_torch_native_biased_routing_dispatches_by_eager_helpers(self):
        hidden = torch.zeros((2, 4), dtype=torch.float32)
        logits = torch.tensor(
            [[0.1, 0.5, -0.2, 0.3], [0.4, -0.1, 0.2, 0.0]], dtype=torch.float32
        )
        bias = torch.tensor([0.0, 0.1, 0.2, -0.1], dtype=torch.float32)
        cfg = TopKConfig(
            top_k=2,
            correction_bias=bias,
            torch_native=True,
            scoring_func="sigmoid",
            allow_routed_experts_capture=False,
        )
        eager_impl = getattr(
            topk_module.biased_topk_impl, "__wrapped__", topk_module.biased_topk_impl
        )
        # TPU Mode A & Mode B (eager_helpers=True) route through biased_topk_impl,
        # even when fused_topk_native is wrapped by an AROUND hook (such as
        # true_on_policy_router).
        around_wrapped = lambda *args, **kwargs: topk_module.fused_topk_torch_native(
            *args, **kwargs
        )
        for platform_cls in (TpuSRTPlatform, TpuOOTPlatform):
            for native_fn in (topk_module.fused_topk_torch_native, around_wrapped):
                with (
                    self.subTest(
                        platform=platform_cls.__name__,
                        wrapped=native_fn is around_wrapped,
                    ),
                    patch.object(platforms, "_current_platform", platform_cls()),
                    patch.object(topk_module, "fused_topk_native", native_fn),
                    patch.object(
                        topk_module, "biased_topk_impl", wraps=eager_impl
                    ) as biased,
                ):
                    out = topk_module.select_experts(hidden, logits, cfg, layer_id=0)
                biased.assert_called_once()
                self.assertEqual(out.topk_ids.dtype, torch.int32)
                self.assertEqual(out.topk_weights.dtype, torch.float32)

        # CPU AMX (fused_topk_native is fused_topk_cpu) stays on fused_topk_cpu
        # even if eager_helpers were enabled.
        with (
            patch.object(platforms, "_current_platform", TpuOOTPlatform()),
            patch.object(topk_module, "fused_topk_native", topk_module.fused_topk_cpu),
            patch.object(
                topk_module,
                "fused_topk_cpu",
                return_value=(
                    torch.ones((2, 2), dtype=torch.float32),
                    torch.zeros((2, 2), dtype=torch.int32),
                ),
            ),
            patch.object(
                topk_module,
                "biased_topk_impl",
                side_effect=AssertionError("should stay on fused_topk_cpu"),
            ),
        ):
            # Rebind fused_topk_native to the patched fused_topk_cpu so identity matches.
            with patch.object(
                topk_module, "fused_topk_native", topk_module.fused_topk_cpu
            ):
                out = topk_module.select_experts(hidden, logits, cfg, layer_id=0)
        self.assertEqual(out.topk_ids.tolist(), [[0, 0], [0, 0]])

        # Non-TPU platforms (eager_helpers=False) stay on fused_topk_native so
        # torch_native callers do not trigger torch.compile on biased_topk_impl.
        with (
            patch.object(platforms, "_current_platform", XpuSRTPlatform()),
            patch.object(
                topk_module,
                "fused_topk_native",
                topk_module.fused_topk_torch_native,
            ),
            patch.object(
                topk_module,
                "biased_topk_impl",
                side_effect=AssertionError("should stay on fused_topk_native"),
            ),
        ):
            out = topk_module.select_experts(hidden, logits, cfg, layer_id=0)
        self.assertEqual(tuple(out.topk_ids.shape), (2, 2))


if __name__ == "__main__":
    unittest.main()
