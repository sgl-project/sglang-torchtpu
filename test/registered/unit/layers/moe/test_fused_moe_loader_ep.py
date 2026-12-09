"""`FusedMoE.weight_loader_fused` under expert parallelism keeps only this rank's experts."""

import types
import unittest

import torch

from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

GLOBAL_EXPERTS, EP_SIZE, EP_RANK = 8, 4, 2
LOCAL_EXPERTS = GLOBAL_EXPERTS // EP_SIZE
HIDDEN, INTERMEDIATE = 4, 6


def _layer() -> FusedMoE:
    layer = object.__new__(FusedMoE)
    torch.nn.Module.__init__(layer)
    layer.quant_method = types.SimpleNamespace()
    layer.quant_config = None
    layer.scheme = None
    layer.moe_runner_config = types.SimpleNamespace(is_gated=True)
    layer.moe_tp_rank, layer.moe_tp_size = 0, 1
    layer.use_padded_loading = False
    layer.use_presharded_weights = False
    layer._num_global_routed = GLOBAL_EXPERTS
    layer._num_local_routed = LOCAL_EXPERTS
    layer._expert_storage_rank = EP_RANK
    return layer


class TestFusedMoeLoaderEp(CustomTestCase):
    def test_fused_checkpoint_tensors_load_this_ranks_experts(self):
        """A checkpoint tensor holding every expert (gpt-oss) must not be copied whole into
        an EP rank's smaller expert parameter."""
        layer = _layer()
        own = slice(EP_RANK * LOCAL_EXPERTS, (EP_RANK + 1) * LOCAL_EXPERTS)
        cases = {
            "w13_weight": ("w13", (2 * INTERMEDIATE, HIDDEN)),
            "w2_weight": ("w2", (HIDDEN, INTERMEDIATE)),
            "w13_weight_bias": ("w13", (2 * INTERMEDIATE,)),
            "w2_weight_bias": ("w2", (HIDDEN,)),
        }
        for weight_name, (shard_id, shape) in cases.items():
            with self.subTest(weight_name):
                checkpoint = torch.randn(GLOBAL_EXPERTS, *shape)
                param = torch.nn.Parameter(
                    torch.zeros(LOCAL_EXPERTS, *shape), requires_grad=False
                )
                layer.weight_loader_fused(
                    param, checkpoint, weight_name=weight_name, shard_id=shard_id
                )
                torch.testing.assert_close(param.data, checkpoint[own], rtol=0, atol=0)

    def test_a_loader_without_expert_parallel_state_loads_matching_tensors(self):
        """Inkling's dense MLP reuses the fused loader on a bare `FusedMoE.__new__` that has
        no expert-parallel attributes; tensors already the parameter's size must still load."""
        layer = _layer()
        del layer._num_global_routed, layer._num_local_routed, layer._expert_storage_rank
        checkpoint = torch.randn(LOCAL_EXPERTS, 2 * INTERMEDIATE, HIDDEN)
        param = torch.nn.Parameter(torch.zeros_like(checkpoint), requires_grad=False)
        layer.weight_loader_fused(
            param, checkpoint, weight_name="w13_weight", shard_id="w13"
        )
        torch.testing.assert_close(param.data, checkpoint, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
