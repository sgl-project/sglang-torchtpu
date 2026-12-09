"""q4 decode TP defaults and invariants of the megakernel config (host-only; needs jax)."""

import unittest
from types import SimpleNamespace

import msgspec

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.megakernels.muse_megakernel import ops
from sglang_tpu.megakernels.muse_megakernel.common.config import MKConfig
from sglang_tpu.megakernels.muse_megakernel.common.moe_mode import MoeMode
from sglang_tpu.megakernels.muse_megakernel.decode.spep.config import (
    ep_mk_config,
    gather_plan,
)
from sglang_tpu.megakernels.muse_megakernel.decode.spep.layer import _ring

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


def _config(
    q: int,
    n_req: int,
    moe_mode: MoeMode = "tp",
    *,
    expert_group: int = 15,
    kv_sal: bool = True,
    tp: int = _TP,
    validate: bool = True,
) -> MKConfig:
    """The served c22 decode geometry: SAL fp8 KV, 256-token pages, 15-layer expert groups."""
    geo = (
        _GEOMETRY
        if tp == _TP
        else SimpleNamespace(
            **{
                **vars(_GEOMETRY),
                "q_heads": _GEOMETRY.q_heads * _TP // tp,
            }
        )
    )
    mk = SimpleNamespace(
        geo=geo,
        tp_size=tp,
        kinds=_KINDS,
        max_position=1048576,
        chunk_pages=ops._CHUNK_PAGES,
        kv_packed=True,
        expert_groups=ops.expert_groups_of(_KINDS, expert_group),
        moe_mode=moe_mode,
    )
    cfg = ops.MuseMegakernel.config(
        mk,
        rows=ops.step_rows(q * n_req, tp, moe_mode),
        q=q,
        n_req=n_req,
        n_page_entries=n_req * 4098,
        page_size=256 if kv_sal else 128,
        capture=(),
        kv_sal=kv_sal,
        kv_sal_fp8=kv_sal,
    )
    return cfg.validate() if validate else cfg


class _FakeRef:
    """Minimal Pallas-ref stand-in checking odd-slot slicing and reshape in _ring."""

    def __init__(self, shape: tuple[int, ...]):
        self.shape = shape

    @property
    def at(self):
        return self

    def __getitem__(self, sl):
        return _FakeRef((sl.size, *self.shape[1:]))

    def reshape(self, *shape):
        n_in = 1
        for d in self.shape:
            n_in *= d
        n_out = 1
        for d in shape:
            n_out *= d
        if n_in != n_out:
            raise ValueError(f"cannot reshape {self.shape} to {shape}")
        return _FakeRef(shape)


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

    def test_q4_preconditions_fall_back_cleanly(self):
        # EXPERT_GROUP=0 (62 expert units > _ARMS5_MAX_UNITS): falls back to the full base
        # plan (no hybrid depth-5 ring / unpaired y / fp8 QK without paired arms).
        for n_req in (4, 8, 16):
            with self.subTest(case="expert_group_0", n_req=n_req):
                cfg = _config(q=4, n_req=n_req, expert_group=0)
                self._assert_base(cfg)
                if cfg.row_tile:
                    self.assertEqual(cfg.tiled_pair_y, 1)
        # Fused KV pool: falls back to the full base plan (attn_tail needs SAL pipelined_opt).
        for n_req in (4, 8, 16):
            with self.subTest(case="fused_kv", n_req=n_req):
                cfg = _config(q=4, n_req=n_req, kv_sal=False)
                self._assert_base(cfg)
        # tp=4 -> q_heads=32, M = q_heads * q = 128 > 64: falls back to the full base plan.
        cfg_tp4 = _config(q=4, n_req=4, tp=4)
        self._assert_base(cfg_tp4)

    def test_validate_enforces_ex_pair_and_attn_tail_preconditions(self):
        cfg_b8 = _config(q=4, n_req=8)
        cfg_b16 = _config(q=4, n_req=16)
        cfg_fused = _config(q=4, n_req=8, kv_sal=False)
        cfg_tp4 = _config(q=4, n_req=4, tp=4)
        with self.assertRaises(AssertionError):
            msgspec.structs.replace(
                cfg_b8, ex_pair=True, ex_issue_pairs=False
            ).validate()
        with self.assertRaises(AssertionError):
            msgspec.structs.replace(cfg_b16, ex_pair=True, tiled_vmem_y=0).validate()
        with self.assertRaises(AssertionError):
            msgspec.structs.replace(cfg_b16, ex_pair=True, expert_groups=()).validate()
        with self.assertRaises(AssertionError):
            msgspec.structs.replace(cfg_fused, attn_tail=True).validate()
        with self.assertRaises(AssertionError):
            msgspec.structs.replace(cfg_tp4, attn_tail=True).validate()

    def test_expert_depth_and_kv_ring_depth_invariants(self):
        cfg_b8 = _config(q=4, n_req=8)
        with self.assertRaises(AssertionError):
            msgspec.structs.replace(cfg_b8, expert_depth=0).validate()
        with self.assertRaises(AssertionError):
            msgspec.structs.replace(cfg_b8, expert_depth=1, kv_ring_depth=3).validate()
        # DEV_EXPERT_DEPTH=1 clamps kv_ring_depth <= expert_depth and drops ex_pair.
        with tpu_envs.SGLANG_TPU_MUSE_MK_DEV_EXPERT_DEPTH.override(1):
            cfg = _config(q=4, n_req=8)
            self.assertEqual(cfg.expert_depth, 1)
            self.assertLessEqual(cfg.kv_ring_depth, cfg.expert_depth)
            self.assertFalse(cfg.ex_pair)
        # Even expert_depth (odd fp4 slot count) validates on EP and _ring slices cleanly.
        for depth in (2, 4):
            with tpu_envs.SGLANG_TPU_MUSE_MK_DEV_EXPERT_DEPTH.override(depth):
                raw = _config(q=4, n_req=8, moe_mode="ep", validate=False)
                ep_cfg = ep_mk_config(raw).validate()
                self.assertEqual(ep_cfg.expert_depth, depth)
                plan = gather_plan(ep_cfg)
                self.assertEqual(plan.nslot, depth + 1)
                step = SimpleNamespace(
                    S={
                        "w13": _FakeRef(
                            (plan.nslot, ep_cfg.expert_hidden // 8, 2 * plan.chunk)
                        ),
                        "w13s": _FakeRef((plan.nslot, 2, 2 * plan.chunk)),
                        "w2": _FakeRef(
                            (plan.nslot, plan.chunk // 8, ep_cfg.expert_hidden)
                        ),
                    },
                    c=ep_cfg,
                    kind="fp8",
                )
                w13, _, w2 = _ring(step, plan)
                self.assertEqual(w13.shape[0], plan.slots("fp8"))
                self.assertEqual(w2.shape[0], plan.slots("fp8"))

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
