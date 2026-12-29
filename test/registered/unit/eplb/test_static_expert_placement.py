"""Static EP placement (--init-expert-location without --enable-eplb) on the
no-a2a path: metadata build and checks, per-layer frozen dispatch tables, the
DeepseekV2MoE choice between them and EPLB, and the TPU logical->physical remap
in _post_process_topk_ids."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn.utils.stateless import _reparametrize_module

from sglang.srt.eplb.expert_location import (
    ExpertLocationMetadata,
    ModelConfigForExpertLocation,
    _compute_logical_to_all_physical_map,
    get_global_expert_location_metadata,
    set_global_expert_location_metadata,
)
from sglang.srt.eplb.expert_location_dispatch import (
    ExpertLocationDispatchInfo,
    FrozenExpertLocationDispatch,
)
from sglang.srt.layers.moe import topk as topk_module
from sglang.srt.layers.moe.topk import TopKConfig, _post_process_topk_ids
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
from sglang.srt.runtime_context import get_context
from sglang.test.test_utils import CustomTestCase

NUM_LOGICAL = 8
EP_SIZE = 2
TOP_K = 2
# Two layers, 8 logical experts + 2 replicas = 10 physical, 5 per rank. Layer 1
# replicates expert 3 (slots 2 and 6) and expert 6 (slots 4 and 9).
PHYSICAL_TO_LOGICAL = torch.tensor(
    [
        [7, 6, 5, 4, 3, 2, 1, 0, 0, 7],
        [0, 1, 3, 2, 6, 7, 3, 4, 5, 6],
    ]
)
NUM_PHYSICAL = PHYSICAL_TO_LOGICAL.shape[1]


def _published(ep_dispatch_algorithm, **server_args):
    server_args.setdefault("moe_a2a_backend", "none")
    return get_context().override_server_args(
        ep_size=EP_SIZE,
        ep_dispatch_algorithm=ep_dispatch_algorithm,
        **server_args,
    )


@contextlib.contextmanager
def _placement(ep_dispatch_algorithm="dynamic", **server_args):
    """Publish the placement as the process-global metadata, then restore."""
    previous = get_global_expert_location_metadata()
    with _published(ep_dispatch_algorithm, **server_args):
        metadata = ExpertLocationMetadata._init_raw(
            ep_size=EP_SIZE,
            physical_to_logical_map=PHYSICAL_TO_LOGICAL,
            logical_to_all_physical_map=_compute_logical_to_all_physical_map(
                physical_to_logical_map=PHYSICAL_TO_LOGICAL,
                num_logical_experts=NUM_LOGICAL,
                ep_size=EP_SIZE,
                moe_ep_rank=0,
            ),
        )
        set_global_expert_location_metadata(metadata, allow_overwrite=True)
        try:
            yield metadata
        finally:
            set_global_expert_location_metadata(previous, allow_overwrite=True)


@contextlib.contextmanager
def _on_tpu():
    with (
        patch.object(topk_module, "_is_tpu", True),
        patch.object(topk_module, "_is_cuda", False),
        patch.object(topk_module, "_is_hip", False),
        patch.object(topk_module, "_use_aiter", False),
    ):
        yield


def _tpu_post_process(topk_ids, num_token_non_padded, info):
    with _on_tpu():
        ids, weights, _ = _post_process_topk_ids(
            topk_ids=topk_ids.clone(),
            topk_weights=torch.ones(topk_ids.shape, dtype=torch.float32),
            topk_config=TopKConfig(top_k=TOP_K, allow_routed_experts_capture=False),
            router_logits=torch.zeros(topk_ids.shape[0], NUM_LOGICAL),
            layer_id=1,
            num_token_non_padded=num_token_non_padded,
            expert_location_dispatch_info=info,
        )
    return ids, weights


class TestStaticExpertPlacementMetadata(CustomTestCase):
    def test_candidate_map_reads_one_host_copy(self):
        """The candidate map must not read the placement element by element: on
        TPU each .item() is a device sync, ~22 s for 106 x 256 slots at boot."""

        def no_item(self):
            raise AssertionError("per-element device read")

        with _published("dynamic"), patch.object(torch.Tensor, "item", no_item):
            candidates = _compute_logical_to_all_physical_map(
                physical_to_logical_map=PHYSICAL_TO_LOGICAL,
                num_logical_experts=NUM_LOGICAL,
                ep_size=EP_SIZE,
                moe_ep_rank=0,
            )
        # Without an a2a backend every replica stays a candidate on every rank.
        self.assertEqual(candidates[1, 3].tolist(), [2, 6])
        self.assertEqual(candidates[1, 6].tolist(), [4, 9])
        self.assertEqual(candidates[1, 0].tolist(), [0, -1])

    def test_map_must_match_the_layers_and_physical_experts(self):
        """Routing follows the map: a map written for R redundant experts but
        served without them sends tokens to slots no MoE layer allocated."""
        model = ModelConfigForExpertLocation(num_layers=2, num_logical_experts=8)
        with patch.object(
            ModelConfigForExpertLocation, "from_model_config", return_value=model
        ):
            for redundant, rows in (
                (2, PHYSICAL_TO_LOGICAL[:1]),
                (0, PHYSICAL_TO_LOGICAL),
            ):
                with (
                    self.subTest(redundant=redundant, shape=tuple(rows.shape)),
                    _published("dynamic", ep_num_redundant_experts=redundant),
                    self.assertRaisesRegex(ValueError, "physical_to_logical_map"),
                ):
                    ExpertLocationMetadata.init_by_mapping(
                        None, physical_to_logical_map=rows, moe_ep_rank=0
                    )
            with _published("dynamic", ep_num_redundant_experts=2):
                metadata = ExpertLocationMetadata.init_by_mapping(
                    None, physical_to_logical_map=PHYSICAL_TO_LOGICAL, moe_ep_rank=0
                )
        self.assertEqual(metadata.num_physical_experts, NUM_PHYSICAL)

    def test_candidate_table_is_padded_only_for_eplb_and_lp(self):
        """EPLB rewrites the table in place and lp reads it whole, so they need
        every physical expert as its width; padded for a fixed placement it is
        ~56 MB of int64 on the device at GLM-5's 106 x 256 x 256."""
        model = ModelConfigForExpertLocation(num_layers=2, num_logical_experts=8)
        for algorithm, enable_eplb, width in (
            ("dynamic", False, 2),
            ("dynamic", True, NUM_PHYSICAL),
            ("lp", False, NUM_PHYSICAL),
        ):
            with (
                self.subTest(algorithm=algorithm, enable_eplb=enable_eplb),
                patch.object(
                    ModelConfigForExpertLocation,
                    "from_model_config",
                    return_value=model,
                ),
                _published(
                    algorithm, ep_num_redundant_experts=2, enable_eplb=enable_eplb
                ),
            ):
                metadata = ExpertLocationMetadata.init_by_mapping(
                    None, physical_to_logical_map=PHYSICAL_TO_LOGICAL, moe_ep_rank=0
                )
            self.assertEqual(metadata.logical_to_all_physical_map.shape[-1], width)
            self.assertEqual(metadata.logical_to_all_physical(1, 3), [2, 6])
            # The loader's every-slot view must not depend on the table width.
            self.assertEqual(
                metadata.logical_to_all_physical(1, 1, require_global_experts=True),
                [1, 9],
            )


class TestFrozenExpertLocationDispatch(CustomTestCase):
    def test_tables_are_trimmed_int32_buffers_of_the_global_table(self):
        """Buffers are what whole-graph tracers lift and the memory saver
        restores; a slice of the global table would be neither."""
        with _placement():
            frozen = FrozenExpertLocationDispatch.for_layer(layer_id=1)
            live = ExpertLocationDispatchInfo.init_new(layer_id=1)

        self.assertEqual(
            {name for name, _ in frozen.named_buffers()},
            {"logical_to_all_physical_map", "logical_to_all_physical_map_num_valid"},
        )
        info = frozen.info()
        self.assertTrue(info.rank_invariant)
        self.assertEqual(info.num_physical_experts, NUM_PHYSICAL)
        # Two replicas at most in layer 1.
        self.assertEqual(info.partial_logical_to_all_physical_map.shape, (8, 2))
        self.assertEqual(info.partial_logical_to_all_physical_map.dtype, torch.int32)
        torch.testing.assert_close(
            info.partial_logical_to_all_physical_map.long(),
            live.partial_logical_to_all_physical_map[:, :2],
        )
        torch.testing.assert_close(
            info.partial_logical_to_all_physical_map_num_valid.long(),
            live.partial_logical_to_all_physical_map_num_valid,
        )

    def test_info_reads_the_buffers_a_tracer_swapped_in(self):
        """A tracer replaces buffer entries with graph inputs while it runs the
        forward; dispatch info cached across calls would hand it the originals."""
        with _placement():
            frozen = FrozenExpertLocationDispatch.for_layer(layer_id=1)
        placeholders = {name: buf.clone() for name, buf in frozen.named_buffers()}
        with _reparametrize_module(frozen, placeholders):
            info = frozen.info()
        self.assertIs(
            info.partial_logical_to_all_physical_map,
            placeholders["logical_to_all_physical_map"],
        )
        self.assertIs(
            info.partial_logical_to_all_physical_map_num_valid,
            placeholders["logical_to_all_physical_map_num_valid"],
        )

    def test_nothing_to_freeze_without_a_static_placement(self):
        """No dispatch algorithm: routing unchanged. EPLB and lp read the global
        tables at dispatch time. fake draws per-rank random logits, which ranks
        summing one MoE output cannot agree on, and a2a paths remap on their own:
        both keep what they did. No metadata: the loader placed experts by
        identity, so routing must stay identity too, as past the map's layers."""
        for algorithm, server_args in (
            (None, {}),
            ("dynamic", {"enable_eplb": True}),
            ("lp", {}),
            ("fake", {}),
            ("dynamic", {"moe_a2a_backend": "deepep"}),
        ):
            with (
                self.subTest(algorithm=algorithm, **server_args),
                _placement(ep_dispatch_algorithm=algorithm, **server_args),
            ):
                self.assertIsNone(FrozenExpertLocationDispatch.for_layer(layer_id=1))
        with _placement():
            self.assertIsNone(FrozenExpertLocationDispatch.for_layer(layer_id=2))
        with _published("dynamic"):
            self.assertIsNone(FrozenExpertLocationDispatch.for_layer(layer_id=1))

    def test_deepseek_moe_prefers_the_frozen_tables_then_eplb(self):
        with _placement():
            frozen = FrozenExpertLocationDispatch.for_layer(layer_id=1)
        moe = SimpleNamespace(
            frozen_expert_location_dispatch=frozen, is_nextn=False, layer_id=1
        )
        with _published("dynamic"):
            info = DeepseekV2MoE._expert_location_dispatch_info(moe)
        self.assertIs(
            info.partial_logical_to_all_physical_map,
            frozen.logical_to_all_physical_map,
        )

        moe.frozen_expert_location_dispatch = None
        with _placement(enable_eplb=True):
            info = DeepseekV2MoE._expert_location_dispatch_info(moe)
            self.assertEqual(info.partial_logical_to_all_physical_map.shape[-1], 10)
            moe.is_nextn = True
            self.assertIsNone(DeepseekV2MoE._expert_location_dispatch_info(moe))
        moe.is_nextn = False
        with _published("dynamic"):
            self.assertIsNone(DeepseekV2MoE._expert_location_dispatch_info(moe))


class TestTpuTopkRemap(CustomTestCase):
    def setUp(self):
        with _placement():
            self.info = FrozenExpertLocationDispatch.for_layer(layer_id=1).info()

    def test_valid_rows_route_to_a_slot_holding_their_expert(self):
        topk_ids = torch.tensor(
            [[3, 6], [3, 0], [6, 3], [7, 5], [3, 6], [1, 2]], dtype=torch.int32
        )
        ids, _ = _tpu_post_process(topk_ids, torch.tensor(6), self.info)

        self.assertEqual(ids.dtype, torch.int32)
        torch.testing.assert_close(PHYSICAL_TO_LOGICAL[1][ids.long()], topk_ids.long())
        # Rank-invariant replica pick: token row mod replica count, so a hot
        # expert's rows alternate between its replicas on every rank alike.
        self.assertEqual(ids.tolist(), [[2, 4], [6, 0], [4, 2], [5, 8], [2, 4], [1, 3]])

    def test_pad_rows_stay_dropped_after_the_remap(self):
        """A pad row's -1 indexes the last table row; masking after the remap
        keeps pad rows on -1 instead of a real expert."""
        topk_ids = torch.tensor([[3, 6], [-1, -1], [5, 1]], dtype=torch.int32)
        ids, weights = _tpu_post_process(topk_ids, torch.tensor(1), self.info)

        self.assertEqual(ids[1:].tolist(), [[-1, -1], [-1, -1]])
        self.assertEqual(weights[1:].tolist(), [[0.0, 0.0], [0.0, 0.0]])
        self.assertEqual(ids[0].tolist(), [2, 4])

    def test_without_placement_ids_pass_through(self):
        topk_ids = torch.tensor([[3, 6], [7, 0], [2, 2]], dtype=torch.int32)
        ids, weights = _tpu_post_process(topk_ids, torch.tensor(2), None)

        self.assertEqual(ids[:2].tolist(), topk_ids[:2].tolist())
        self.assertEqual(ids[2].tolist(), [-1, -1])
        self.assertEqual(weights[2].tolist(), [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
