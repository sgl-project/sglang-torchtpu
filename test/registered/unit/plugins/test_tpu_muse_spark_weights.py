# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of the multimodal checkpoint and shared-slice update boundary."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu import shared_slice
from sglang_tpu.models import muse_spark
from sglang_tpu.models.muse_spark_omni import MuseSparkForConditionalGeneration

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestMuseSparkWeights(unittest.TestCase):
    def setUp(self):
        model = MuseSparkForConditionalGeneration.__new__(
            MuseSparkForConditionalGeneration
        )
        nn.Module.__init__(model)
        model.vision_enabled = True
        model.text_config = SimpleNamespace(
            num_hidden_layers=0, tie_word_embeddings=False
        )
        model.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        model.model = nn.Module()
        model.model.start_layer = model.model.end_layer = 0
        model.model.vision_tower = nn.Linear(2, 2, bias=False)
        model.lm_head = nn.Linear(2, 2, bias=False)
        self.model = model
        self.text = ("lm_head.weight", torch.ones(2, 2))
        self.vision = ("model.vision_tower.weight", torch.eye(2))

    @patch.dict("os.environ", SGLANG_TPU_SHARED_SLICE="1,2,localhost:1234")
    @patch.object(muse_spark, "get_parallel")
    def test_bf16_shared_experts_require_compatible_decoder(self, parallel):
        pp = parallel.return_value.pp_group
        pp.world_size = 1
        flag = muse_spark.tpu_envs.SGLANG_TPU_MUSE_MEGAKERNEL
        with patch.object(flag, "get", return_value=True):
            with self.assertRaisesRegex(
                ValueError, "SGLANG_TPU_SHARED_SLICE.*SGLANG_TPU_MUSE_MEGAKERNEL=0"
            ):
                muse_spark._experts_quant_config(None, "experts")
            pp.world_size = 2
            self.assertIsNone(muse_spark._experts_quant_config(None, "experts"))
        pp.world_size = 1
        with patch.object(flag, "get", return_value=False):
            self.assertIsNone(muse_spark._experts_quant_config(None, "experts"))

    @patch.dict("os.environ", SGLANG_TPU_SHARED_SLICE="1,2,localhost:1234")
    def test_a_shared_slice_bucket_can_update_just_text(self):
        self.model.load_weights([self.text, self.vision])
        replacement = torch.zeros(2, 2)
        self.model.load_weights(
            shared_slice.SharedSliceBucket([("lm_head.weight", replacement)])
        )
        torch.testing.assert_close(self.model.lm_head.weight, replacement)
        torch.testing.assert_close(self.model.model.vision_tower.weight, self.vision[1])

    @patch.object(muse_spark, "tensor_model_parallel_all_reduce")
    @patch.object(muse_spark, "get_global_experts_capturer")
    def test_capture_preserves_routes_when_a_logit_is_masked(self, capturer, reduce):
        ids = torch.tensor([[1, 2]])
        x = torch.ones(1, 4)
        routes = SimpleNamespace(
            topk_ids=ids,
            topk_weights=torch.tensor([[0.6, 0.4]]),
            router_logits=torch.tensor([[-torch.inf, 2.0, 1.0]]),
        )
        reduce.side_effect = lambda stats: stats
        layer = Mock(layer_idx=3, oneshot_gather=False)
        layer._route.return_value = routes
        layer.pre_expert_proj.return_value = (x, None)
        layer.pre_expert_norm.return_value = x
        layer.experts.handles_moe_reduction = True
        layer.experts.return_value = x
        layer.post_expert_proj.side_effect = lambda value: (value, None)

        output = muse_spark.MuseSparkMoE.forward(layer, x, x)

        torch.testing.assert_close(output, x)
        capturer.return_value.capture.assert_called_once()
        captured = capturer.return_value.capture.call_args.kwargs
        self.assertEqual(captured["layer_id"], 3)
        torch.testing.assert_close(captured["topk_indices"], ids)
        layer.pre_expert_norm.assert_called_once_with(x)
        reduce.assert_not_called()

    @patch.object(muse_spark, "get_global_experts_capturer")
    def test_megakernel_cannot_silently_skip_route_capture(self, capturer):
        self.model.vision_enabled = False
        kernel = self.model._megakernel = Mock()
        kernel.handles.return_value = True
        with self.assertRaisesRegex(RuntimeError, "routed experts"):
            self.model(torch.zeros(1, dtype=torch.long), torch.zeros(1), Mock())
        capturer.assert_called_once()
        kernel.forward.assert_not_called()

    @patch.dict("os.environ", SGLANG_TPU_SHARED_SLICE="1,2,localhost:1234")
    def test_full_checkpoint_reloads_still_require_vision(self):
        self.model.load_weights([self.text, self.vision])
        with self.assertRaisesRegex(ValueError, "Missing Muse Spark vision"):
            self.model.load_weights([self.text])
        self.model.load_weights(iter([self.text, self.vision]))

    def test_receiver_marks_the_actual_bucket(self):
        backend = Mock()
        store = Mock()
        store.get.return_value = b'["lm_head.weight"]'
        receiver = shared_slice.SharedSliceReceiver(backend, store, 0, 1)
        bucket = receiver.receive(["unused"], [torch.bfloat16], [[2, 2]], "cpu")
        self.assertIsInstance(bucket, shared_slice.SharedSliceBucket)
        self.assertEqual(bucket[0][0], "lm_head.weight")


if __name__ == "__main__":
    unittest.main()
