# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for TP8 2D torus ICI topology resolution, collective guards,
DCP8 oneshot gather eligibility, and MTP argmax rank buffer helpers."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.attention_pallas_rpa_dcp import (
    _can_oneshot_gather_heads,
    _is_world_order_dcp8_group,
)
from sglang_tpu.kernels.twoshot_all_reduce import (
    DEFAULT_TP8_ICI_PEER_OFFSETS,
    _can_use_hier_d2d_4chip,
    _can_use_hier_d2d_2d_butterfly,
    _prefer_hier_d2d_4chip_oneshot,
)
from sglang_tpu.top_k import ONESHOT_ARGMAX_RANK_BUFFER, oneshot_argmax_rank
from sglang_tpu.twoshot_all_reduce import _resolve_tp8_ici_peer_offsets

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeFlat:
    def __init__(self, devices):
        self.flat = devices


class TestTp8CollectivesAndMtpArgmax(CustomTestCase):
    def test_resolve_tp8_ici_peer_offsets_gray_code_and_linear(self):
        # TPU v7x 2x2x1 Gray-code ring: chips at (0,0), (0,1), (1,1), (1,0).
        gray_coords = [
            (0, 0, 0),
            (0, 0, 0),
            (0, 1, 0),
            (0, 1, 0),
            (1, 1, 0),
            (1, 1, 0),
            (1, 0, 0),
            (1, 0, 0),
        ]
        gray_mesh = SimpleNamespace(
            devices=_FakeFlat(
                [SimpleNamespace(id=i, coords=c) for i, c in enumerate(gray_coords)]
            )
        )
        with patch(
            "sglang_tpu.pp_stage_chips.global_device_coords_by_id", return_value={}
        ):
            self.assertEqual(_resolve_tp8_ici_peer_offsets(gray_mesh), (2, 6))

        # Linear 2x2x1 ordering: chips at (0,0), (0,1), (1,0), (1,1).
        lin_coords = [
            (0, 0, 0),
            (0, 0, 0),
            (0, 1, 0),
            (0, 1, 0),
            (1, 0, 0),
            (1, 0, 0),
            (1, 1, 0),
            (1, 1, 0),
        ]
        lin_mesh = SimpleNamespace(
            devices=_FakeFlat(
                [SimpleNamespace(id=i, coords=c) for i, c in enumerate(lin_coords)]
            )
        )
        with patch(
            "sglang_tpu.pp_stage_chips.global_device_coords_by_id", return_value={}
        ):
            self.assertEqual(_resolve_tp8_ici_peer_offsets(lin_mesh), (2, 4))

        # Missing or non-8-rank mesh falls back safely to default.
        self.assertEqual(
            _resolve_tp8_ici_peer_offsets(SimpleNamespace(devices=None)),
            DEFAULT_TP8_ICI_PEER_OFFSETS,
        )
        small_mesh = SimpleNamespace(
            devices=_FakeFlat([SimpleNamespace(id=i, coords=(0, 0, 0)) for i in range(4)])
        )
        self.assertEqual(
            _resolve_tp8_ici_peer_offsets(small_mesh), DEFAULT_TP8_ICI_PEER_OFFSETS
        )

    def test_hier_all_reduce_shape_and_world_guards(self):
        # 16 rows x 4096 bf16 = 128 KiB: butterfly eligible, above 96 KiB oneshot pref.
        self.assertTrue(_can_use_hier_d2d_2d_butterfly(16, 4096, 2, 8))
        self.assertFalse(_prefer_hier_d2d_4chip_oneshot(16, 4096, 2, 8))
        # 8 rows x 4096 bf16 = 64 KiB: prefers 4-chip oneshot.
        self.assertTrue(_prefer_hier_d2d_4chip_oneshot(8, 4096, 2, 8))
        self.assertTrue(_can_use_hier_d2d_4chip(8, 4096, 2, 8))
        # Non-8 world size or unaligned columns decline.
        self.assertFalse(_can_use_hier_d2d_2d_butterfly(16, 4096, 2, 4))
        self.assertFalse(_can_use_hier_d2d_2d_butterfly(16, 384, 2, 8))
        self.assertFalse(_can_use_hier_d2d_4chip(8, 128, 2, 8))

    def test_dcp8_oneshot_group_and_cpu_fallback_guards(self):
        grp_ok = SimpleNamespace(ranks=list(range(8)))
        grp_reordered = SimpleNamespace(ranks=[1, 0, 2, 3, 4, 5, 6, 7])
        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_world_size", return_value=8),
        ):
            self.assertTrue(_is_world_order_dcp8_group(grp_ok, 8))
            self.assertFalse(_is_world_order_dcp8_group(grp_reordered, 8))
            self.assertFalse(_is_world_order_dcp8_group(grp_ok, 4))

        # CPU tensor always declines oneshot TPU gather.
        cpu_x = torch.zeros((4, 8, 128), dtype=torch.bfloat16)
        self.assertFalse(
            _can_oneshot_gather_heads(
                cpu_x, grp_ok, 8, torch.tensor([0], dtype=torch.int32)
            )
        )

    def test_oneshot_argmax_rank_lookup(self):
        mod = torch.nn.Linear(4, 4)
        self.assertIsNone(oneshot_argmax_rank(mod))
        rank_buf = torch.tensor([3], dtype=torch.int32)
        mod.register_buffer(ONESHOT_ARGMAX_RANK_BUFFER, rank_buf, persistent=False)
        self.assertIs(oneshot_argmax_rank(mod), rank_buf)


if __name__ == "__main__":
    unittest.main()
