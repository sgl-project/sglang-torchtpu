"""`FusedMoE.weight_loader_fused` under expert parallelism keeps only this rank's experts."""

import types
import unittest
from unittest.mock import patch

import torch
from parameterized import parameterized

from sglang.srt.layers.moe.fused_moe_triton import layer as fused_moe_layer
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
    layer.uses_expert_location = False
    layer.layer_id = 0
    layer._num_global_routed = GLOBAL_EXPERTS
    layer._num_local_routed = LOCAL_EXPERTS
    layer._expert_storage_rank = EP_RANK
    return layer


class TestFusedMoeLoaderEp(CustomTestCase):
    @parameterized.expand(
        [
            ("w13_weight", "w13", (2 * INTERMEDIATE, HIDDEN)),
            ("w2_weight", "w2", (HIDDEN, INTERMEDIATE)),
            ("w13_weight_bias", "w13", (2 * INTERMEDIATE,)),
            ("w2_weight_bias", "w2", (HIDDEN,)),
        ]
    )
    def test_fused_checkpoint_tensors_load_this_ranks_experts(
        self, weight_name, shard_id, shape
    ):
        """A checkpoint tensor holding every expert (gpt-oss) must not be copied whole into
        an EP rank's smaller expert parameter."""
        layer = _layer()
        own = slice(EP_RANK * LOCAL_EXPERTS, (EP_RANK + 1) * LOCAL_EXPERTS)
        checkpoint = torch.randn(GLOBAL_EXPERTS, *shape)
        param = torch.nn.Parameter(
            torch.zeros(LOCAL_EXPERTS, *shape), requires_grad=False
        )
        layer.weight_loader_fused(
            param, checkpoint, weight_name=weight_name, shard_id=shard_id
        )
        torch.testing.assert_close(param.data, checkpoint[own], rtol=0, atol=0)

    @parameterized.expand(
        [
            # redundant experts: 8 slots over 6 logical experts
            ("redundant", 6, EP_RANK, [[0, 1, 2, 3, 5, 0, 4, 5]], [5, 0]),
            # as many slots per rank as logical experts: the shapes match, the placement still applies
            ("slots_equal_experts", LOCAL_EXPERTS, 1, [[0, 1, 1, 0]], [1, 0]),
        ]
    )
    def test_eplb_placement_loads_each_slots_logical_expert(
        self, _name, logical_experts, storage_rank, physical_to_logical, expected
    ):
        """Under EPLB placement or redundant experts, a physical slot holds the logical expert
        the placement assigns it, not the expert with the slot's own index."""
        layer = _layer()
        layer.uses_expert_location = True
        layer._expert_storage_rank = storage_rank
        metadata = types.SimpleNamespace(
            num_logical_experts=logical_experts,
            physical_to_logical_map_cpu=torch.tensor(physical_to_logical),
        )
        checkpoint = torch.randn(logical_experts, 2 * INTERMEDIATE, HIDDEN)
        param = torch.nn.Parameter(
            torch.zeros(LOCAL_EXPERTS, 2 * INTERMEDIATE, HIDDEN), requires_grad=False
        )
        with patch.object(
            fused_moe_layer,
            "get_global_expert_location_metadata",
            return_value=metadata,
        ):
            layer.weight_loader_fused(
                param, checkpoint, weight_name="w13_weight", shard_id="w13"
            )
        torch.testing.assert_close(param.data, checkpoint[expected], rtol=0, atol=0)

    def test_a_tensor_with_another_expert_count_is_rejected(self):
        """Slicing a tensor from a checkpoint with more experts would load the wrong ones."""
        layer = _layer()
        checkpoint = torch.randn(2 * GLOBAL_EXPERTS, 2 * INTERMEDIATE, HIDDEN)
        param = torch.nn.Parameter(
            torch.zeros(LOCAL_EXPERTS, 2 * INTERMEDIATE, HIDDEN), requires_grad=False
        )
        with self.assertRaisesRegex(ValueError, "holds 16 experts"):
            layer.weight_loader_fused(
                param, checkpoint, weight_name="w13_weight", shard_id="w13"
            )

    def test_a_loader_without_expert_parallel_state_loads_matching_tensors(self):
        """Inkling's dense MLP reuses the fused loader on a bare `FusedMoE.__new__` that has
        no expert-parallel attributes; tensors already the parameter's size must still load."""
        layer = _layer()
        del (
            layer._num_global_routed,
            layer._num_local_routed,
            layer._expert_storage_rank,
            layer.layer_id,
        )
        checkpoint = torch.randn(LOCAL_EXPERTS, 2 * INTERMEDIATE, HIDDEN)
        param = torch.nn.Parameter(torch.zeros_like(checkpoint), requires_grad=False)
        layer.weight_loader_fused(
            param, checkpoint, weight_name="w13_weight", shard_id="w13"
        )
        torch.testing.assert_close(param.data, checkpoint, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
