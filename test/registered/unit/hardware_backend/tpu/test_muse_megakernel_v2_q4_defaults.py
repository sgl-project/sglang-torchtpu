"""q4 decode TP defaults of the v2 megakernel config (host-only; needs jax)."""

import unittest
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.muse_megakernel_v2 import ops
from sglang_tpu.muse_megakernel_v2.common.config import MKConfig
from sglang_tpu.muse_megakernel_v2.common.moe_mode import MoeMode

register_tpu_ci(est_time=5, suite="stage-a-test-tpu-unit", chips=1)

_LAYERS = 62
_TP = 8
# Muse Spark at tp8: per-device heads and expert-TP intermediate slice.
_GEOMETRY = SimpleNamespace(
    hidden=8192,
    head_dim=64,
    q_heads=16,
    kv_heads=2,
    n_layers=_LAYERS,
    n_experts=256,
    top_k=8,
    expert_hidden=4096,
    inter_local=512,
    rms_eps=1e-5,
    post_eps=1e-8,
    scale_query_by=5.473,
    attn_scale=0.125,
    router_mult=0.1768,
    route_scale=1.0,
    router_eps=1e-15,
    window=2048,
    global_layers=tuple(range(1, _LAYERS, 4)),
)
_KINDS = ("fp8",) + ("fp4",) * (_LAYERS - 2) + ("fp8",)


def _config(q: int, n_req: int, moe_mode: MoeMode = "tp") -> MKConfig:
    """The served c22 decode geometry: SAL fp8 KV, 256-token pages, 15-layer expert groups."""
    mk = SimpleNamespace(
        geo=_GEOMETRY,
        tp_size=_TP,
        kinds=_KINDS,
        max_position=1048576,
        chunk_pages=ops._CHUNK_PAGES,
        kv_packed=True,
        expert_groups=ops.expert_groups_of(_KINDS, 15),
        moe_mode=moe_mode,
    )
    cfg = ops.MuseMegakernel.config(
        mk,
        rows=ops.step_rows(q * n_req, _TP, moe_mode),
        q=q,
        n_req=n_req,
        n_page_entries=n_req * 4098,
        page_size=256,
        capture=(),
        kv_sal=True,
        kv_sal_fp8=True,
    )
    return cfg.validate()


class TestMuseMegakernelV2Q4Defaults(CustomTestCase):
    def setUp(self):
        qblock = tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(256)
        qblock.__enter__()
        self.addCleanup(qblock.__exit__, None, None, None)

    def test_q4_tuned_batches_pair_experts(self):
        for n_req in (4, 8, 16):
            cfg = _config(q=4, n_req=n_req)
            with self.subTest(n_req=n_req, rows=cfg.rows):
                self.assertTrue(cfg.ex_pair)
                self.assertTrue(cfg.y_send_group_end)
                self.assertEqual(cfg.expert_depth, ops._Q4_EXPERT_DEPTH)
                # the KV ring keeps the plan's depth
                self.assertIn(cfg.kv_ring_depth, (1, 3))
                self.assertLess(cfg.kv_ring_depth, cfg.expert_depth)
                # odd-start pairs on the row-tiled program only (b16)
                self.assertEqual(cfg.ex_pair_odd, bool(cfg.row_tile))
                self.assertFalse(cfg.ex_nocomp)
                self.assertTrue(cfg.attn_fp8_qk)
                self.assertTrue(cfg.attn_tail)
                self.assertEqual(cfg.tiled_pair_y, 0)

    def test_q4_b8_aliased_plan_vmem_limit(self):
        cfg = _config(q=4, n_req=8)
        self.assertFalse(cfg.row_tile)
        self.assertEqual(cfg.vmem_limit_bytes, ops._Q4_OPT_ALIASED_VMEM_LIMIT)

    def test_other_shapes_keep_the_base_plan(self):
        shapes = [(1, 4), (1, 16), (8, 4), (8, 16), (4, 6), (4, 32)]
        for q, n_req in shapes:
            cfg = _config(q=q, n_req=n_req)
            with self.subTest(q=q, n_req=n_req, rows=cfg.rows):
                self._assert_base(cfg)
        self._assert_base(_config(q=4, n_req=8, moe_mode="ep"))
        with tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(0):
            self._assert_base(_config(q=4, n_req=8))

    def _assert_base(self, cfg: MKConfig):
        self.assertFalse(cfg.ex_pair)
        self.assertFalse(cfg.ex_pair_odd)
        self.assertFalse(cfg.y_send_group_end)
        self.assertEqual(cfg.kv_ring_depth, 0)
        self.assertIn(cfg.expert_depth, (1, 3))
        self.assertFalse(cfg.attn_fp8_qk)
        self.assertFalse(cfg.attn_tail)


if __name__ == "__main__":
    unittest.main()
