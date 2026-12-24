"""The TPU gather-free logical -> physical expert remap (sglang_tpu/moe/expert_remap.py)
and its hook on core's rank-invariant dynamic pick: the same ids as core's gather."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import contextlib
import unittest
from unittest import mock

import torch

from sglang.srt.eplb import expert_location_dispatch as eld
from sglang.srt.eplb.expert_location import (
    ExpertLocationMetadata,
    ModelConfigForExpertLocation,
    get_global_expert_location_metadata,
    set_global_expert_location_metadata,
)
from sglang.srt.eplb.expert_location_dispatch import (
    ExpertLocationDispatchInfo,
    FrozenExpertLocationDispatch,
    topk_ids_logical_to_physical,
)
from sglang.srt.plugins.hook_registry import HookType
from sglang.srt.runtime_context import get_context
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.hooks import HOOKS
from sglang_tpu.hooks.expert_remap import logical_to_physical_dynamic
from sglang_tpu.moe.expert_remap import logical_to_physical_gather_free

E, TOP_K, EP_SIZE, TOKENS, LAYERS = 16, 4, 4, 96, 2
SEAM = "sglang.srt.eplb.expert_location_dispatch._topk_ids_logical_to_physical_dynamic"


def _random_rows(seed: int, *, redundant: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.stack(
        [
            torch.cat(
                [torch.randperm(E, generator=g), torch.randint(0, E, (redundant,))]
            )
            for _ in range(LAYERS)
        ]
    )


@contextlib.contextmanager
def _placement(rows: torch.Tensor):
    """Publish ``rows`` the way --init-expert-location does (init_by_mapping)."""
    previous = get_global_expert_location_metadata()
    model = ModelConfigForExpertLocation(num_layers=LAYERS, num_logical_experts=E)
    with (
        get_context().override_server_args(
            ep_size=EP_SIZE,
            moe_a2a_backend="none",
            ep_dispatch_algorithm="dynamic",
            ep_num_redundant_experts=rows.shape[1] - E,
        ),
        mock.patch.object(
            ModelConfigForExpertLocation, "from_model_config", return_value=model
        ),
    ):
        metadata = ExpertLocationMetadata.init_by_mapping(
            None, physical_to_logical_map=rows, moe_ep_rank=0
        )
        set_global_expert_location_metadata(metadata, allow_overwrite=True)
        try:
            yield
        finally:
            set_global_expert_location_metadata(previous, allow_overwrite=True)


def _frozen_info(rows: torch.Tensor, layer_id: int = 1) -> ExpertLocationDispatchInfo:
    with _placement(rows):
        return FrozenExpertLocationDispatch.for_layer(layer_id).info()


class TestGatherFreeRemap(CustomTestCase):
    def test_matches_core_gather_remap(self):
        g = torch.Generator().manual_seed(40)
        for redundant in (0, EP_SIZE, 3 * EP_SIZE):
            info = _frozen_info(_random_rows(40 + redundant, redundant=redundant))
            for shape in ((TOKENS, TOP_K), (TOKENS,)):
                with self.subTest(redundant=redundant, shape=shape):
                    ids = torch.randint(0, E, shape, generator=g, dtype=torch.int32)
                    got = logical_to_physical_gather_free(ids, info)
                    self.assertEqual(got.dtype, ids.dtype)
                    self.assertEqual(
                        got.tolist(), topk_ids_logical_to_physical(ids, info).tolist()
                    )

    def test_negative_ids_stay_negative(self):
        info = _frozen_info(_random_rows(41, redundant=EP_SIZE), layer_id=0)
        ids = torch.tensor([[3, -1], [-1, -1], [5, 0]], dtype=torch.int32)
        got = logical_to_physical_gather_free(ids, info)
        self.assertEqual(got[ids < 0].tolist(), [-1, -1, -1])
        valid = ids >= 0
        self.assertEqual(
            got[valid].tolist(), topk_ids_logical_to_physical(ids, info)[valid].tolist()
        )


class TestRemapHook(CustomTestCase):
    def test_registered_on_core_dynamic_pick(self):
        """The plugin answers core's function by name: renaming either side would
        leave TPU on XLA's general gathers."""
        targets = {target: (fn, kind) for target, fn, kind in HOOKS}
        self.assertEqual(targets[SEAM], (logical_to_physical_dynamic, HookType.AROUND))
        self.assertTrue(callable(eld._topk_ids_logical_to_physical_dynamic))

    def test_rank_invariant_picks_go_gather_free(self):
        info = _frozen_info(_random_rows(42, redundant=EP_SIZE))
        ids = torch.randint(0, E, (TOKENS, TOP_K), dtype=torch.int32)
        original = mock.Mock(side_effect=eld._topk_ids_logical_to_physical_dynamic)
        got = logical_to_physical_dynamic(original, ids, info)
        original.assert_not_called()
        self.assertEqual(got.tolist(), topk_ids_logical_to_physical(ids, info).tolist())

    def test_per_rank_random_pick_keeps_core(self):
        info = _frozen_info(_random_rows(43, redundant=EP_SIZE))
        info.rank_invariant = False
        ids = torch.randint(0, E, (TOKENS, TOP_K), dtype=torch.int32)
        original = mock.Mock(return_value="core")
        self.assertEqual(logical_to_physical_dynamic(original, ids, info), "core")
        original.assert_called_once_with(ids, info)


if __name__ == "__main__":
    unittest.main()
