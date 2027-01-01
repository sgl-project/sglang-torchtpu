"""Tests for the Muse megakernel's per-step config selection (host-only; needs jax)."""

import sys
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import numpy as np
import pytest

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.megakernels.muse_megakernel import ops
from sglang_tpu.megakernels.muse_megakernel.common.config import MKConfig
from sglang_tpu.megakernels.muse_megakernel.common.moe_mode import MoeMode
from sglang_tpu.megakernels.muse_megakernel.common.packing import (
    tiled_u_fold4,
    tiled_u_fold6,
    tiled_u_stream_halves,
    tiled_y_chip_perm,
    tiled_y_stripe_rows,
    y_block_of_rank,
    y_rank_of_block,
)
from sglang_tpu.megakernels.muse_megakernel.common.plan import (
    PAIR_WO_OWN_NI,
    PAIR_WO_SEQ,
    _fold_g,
    _pair_fold_g1,
    dense_tiles,
    fold_fits,
    fold_groups,
)
from sglang_tpu.megakernels.muse_megakernel.common.scratch import (
    _attn_p_buffers,
    _can_w2_attn_scratch,
    _scratch_plan_tiled,
    scratch_vmem_bytes,
)
from sglang_tpu.megakernels.muse_megakernel.common.stream import (
    _fold_square_sum,
    _pair_fold_block,
)
from sglang_tpu.megakernels.muse_megakernel.common.tables import (
    TABLE_ALIGN,
    swa_window_entries,
)
from sglang_tpu.megakernels.muse_megakernel.decode.spep.config import (
    ep_mk_config,
    gather_plan,
)
from sglang_tpu.megakernels.muse_megakernel.decode.spep.layer import _ring
from sglang_tpu.megakernels.muse_megakernel.decode.tp.attn import (
    _global_q_tmp_ref,
    _request_global_shallow_body,
    _swa_ring_stride,
    _use_global_shallow,
    _use_swa_2req,
    _use_swa_4req,
    swa_prefetch_slots,
)

register_tpu_ci(est_time=5, suite="stage-a-test-tpu-unit", chips=1)

_LAYERS = 62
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
# Layers 0 and 61 hold FP8 experts quantized at load; the rest are NVFP4.
_KINDS = ("fp8",) + ("fp4",) * (_LAYERS - 2) + ("fp8",)
_FP8_SAL = {"kv_sal": True, "kv_sal_fp8": True}


def _megakernel(**flags):
    return SimpleNamespace(
        geo=_GEOMETRY,
        tp_size=8,
        kinds=_KINDS,
        max_position=262144,
        chunk_pages=4,
        kv_packed=flags.get("kv_packed", True),
        expert_groups=flags.get("expert_groups", ()),
        moe_mode=flags.get("moe_mode", "tp"),
    )


def _raw_config(mk, q, n_req, **pool):
    return ops.MuseMegakernel.config(
        mk,
        rows=ops.step_rows(q * n_req, mk.tp_size, mk.moe_mode),
        q=q,
        n_req=n_req,
        n_page_entries=n_req * 2048,
        page_size=256 if pool else 128,
        capture=(1, 16, 30, 44, 59),
        **pool,
    )


def _config(mk, q, n_req, **pool):
    return _raw_config(
        mk, q, n_req, **pool
    ).validate()  # the kernel builder's own checks


class TestMuseMegakernelConfig(CustomTestCase):
    def test_served_shapes_fit_the_scratch_budget(self):
        # (rows per request, requests): decode and DFlash verify blocks up to the
        # 24-row untiled cap; 32-row steps ((4, 8), (8, 4)) promote to row-tiled.
        for q, n_req in ((1, 1), (1, 8), (8, 1), (8, 2), (4, 6), (8, 3)):
            for flags, pool in (
                ({}, {}),
                ({"kv_packed": False}, {}),
                ({}, {"kv_sal": True}),
                ({}, _FP8_SAL),
            ):
                with self.subTest(q=q, n_req=n_req, **flags, **pool):
                    cfg = _config(_megakernel(**flags), q, n_req, **pool)
                    budget = (
                        ops._OPT_BASE_VMEM_BUDGET
                        if (cfg.alias_oy or cfg.alias_p or cfg.xfull_packed)
                        else ops._SCRATCH_VMEM_BUDGET
                    )
                    self.assertLessEqual(scratch_vmem_bytes(cfg), budget)
                    self.assertEqual(cfg.stream_depth, cfg.ring_slots - 1)
                    self.assertEqual(cfg.row_tile, 0)
                    # pipelined attention: two iterations of chunks in use, refills in flight
                    if cfg.attn_pipe:
                        self.assertGreater(cfg.kv_ring, 2 * cfg.attn_streams)

    def test_sal_pool_shape_detection(self):
        geo = _GEOMETRY
        self.assertTrue(ops.is_sal_pool_shape((4297, 4, 16, 4, 256), geo))  # fp8
        self.assertTrue(ops.is_sal_pool_shape((4297, 4, 32, 2, 256), geo))  # bf16
        self.assertFalse(ops.is_sal_pool_shape((4297, 128, 1, 2, 128), geo))  # fused

    def test_step_rows(self):
        # The TP size up to 32 rows, then the 16-row tile of the row-tiled program.
        for tokens, rows in ((1, 8), (8, 8), (20, 24), (32, 32), (33, 48), (40, 48)):
            self.assertEqual(ops.step_rows(tokens, 8, "tp"), rows)
        for tokens, rows in ((72, 80), (80, 80), (96, 96), (128, 128)):
            self.assertEqual(ops.step_rows(tokens, 8, "tp"), rows)
        # the EP layout runs every step row-tiled
        for tokens, rows in ((1, 16), (8, 16), (20, 32), (64, 64)):
            self.assertEqual(ops.step_rows(tokens, 8, "ep"), rows)

    def test_folded_verify_steps_keep_a_deep_enough_ring(self):
        # With the dedicated fp8 KV ring (kv_ring_fp8), 24-row SAL fp8 verify steps
        # turn on pad/ysend aliasing + packed xfull to keep a 6-slot folded ring inside
        # the 50 MiB aliased budget; 32-row steps promote to row-tiled with VMEM pads/y
        # and compact G=1 pair-AG fold (44 tiles/layer), fitting an 11-slot ring inside 52 MiB.
        for q, n_req in ((4, 6), (8, 3), (6, 4), (8, 4), (4, 8)):
            with self.subTest(q=q, n_req=n_req):
                cfg = _config(_megakernel(), q, n_req, **_FP8_SAL)
                self.assertTrue(cfg.kv_ring_fp8)
                self.assertTrue(cfg.fold_f and cfg.fold_o)
                self.assertTrue(fold_fits(cfg))
                if cfg.rows <= ops.BASE_STEP_MAX_ROWS:
                    self.assertEqual(cfg.ring_slots, 6)
                    self.assertEqual(cfg.row_tile, 0)
                    self.assertTrue(cfg.alias_oy and cfg.alias_p and cfg.xfull_packed)
                    self.assertLessEqual(
                        scratch_vmem_bytes(cfg), ops._OPT_BASE_VMEM_BUDGET
                    )
                else:
                    self.assertEqual(cfg.ring_slots, 11)
                    self.assertEqual(cfg.row_tile, 16)
                    self.assertTrue(cfg.tiled_vmem_pads and cfg.tiled_vmem_y >= 2)
                    self.assertLessEqual(
                        scratch_vmem_bytes(cfg), ops._TILED_VY2_VMEM_BUDGET
                    )

    def test_wave5_expert_split_swa_and_bd_all(self):
        groups = ops.expert_groups_of(_KINDS, 15)
        cfg_24 = _config(_megakernel(expert_groups=groups), 8, 3, **_FP8_SAL)
        self.assertEqual(cfg_24.expert_split, 0)
        self.assertEqual(cfg_24.compact_arms, (1, 2, 4))
        self.assertEqual(cfg_24.swa_chunk_pages, 2)
        self.assertTrue(cfg_24.attn_col_mask)
        self.assertTrue(cfg_24.ex_bd_all)
        cfg_32 = _config(_megakernel(expert_groups=groups), 4, 8, **_FP8_SAL)
        self.assertEqual(cfg_32.row_tile, 16)
        self.assertEqual(cfg_32.expert_split, 4)
        self.assertEqual(cfg_32.compact_rows, 8)
        self.assertEqual(cfg_32.compact_arms, (1, 2, 4, 8))
        self.assertTrue(cfg_32.ex_w2_stage)
        self.assertFalse(cfg_32.ex_bd_all)

    def test_row_tiled_steps(self):
        # Steps past 32 rows run the row-tiled program: rows a multiple of the row tile,
        # folds enabled where they fit, scratch within the row-tiled VMEM budget.
        for groups in ((), ops.expert_groups_of(_KINDS, 15)):
            for q, n_req in ((8, 5), (8, 6), (4, 10), (8, 9), (8, 12), (8, 16)):
                with self.subTest(q=q, n_req=n_req, groups=bool(groups)):
                    cfg = _config(
                        _megakernel(expert_groups=groups), q, n_req, **_FP8_SAL
                    )
                    self.assertEqual(cfg.row_tile, 16)
                    self.assertEqual(cfg.rows % 16, 0)
                    self.assertEqual(
                        cfg.kv_ring_fp8, cfg.rows <= ops._KV_RING_FP8_MAX_ROWS
                    )
                    self.assertTrue(cfg.fold_f and cfg.fold_o)
                    if cfg.rows >= 128:
                        # 48 MiB budget at 128 rows: INT8 collectives + scratch aliasing fit a 5-slot ring and folds.
                        self.assertEqual((cfg.expert_depth, cfg.ring_slots), (3, 5))
                    if cfg.fold_f or cfg.fold_o:
                        self.assertTrue(fold_fits(cfg))
                    self.assertEqual(cfg.sal_fp8_dot, 2)
                    budget = (
                        ops._TILED_VY2_VMEM_BUDGET
                        if cfg.tiled_vmem_y >= 2
                        else (
                            (
                                ops._TILED_VPADS_SMALL_VMEM_BUDGET
                                if cfg.rows <= 128
                                else ops._TILED_VPADS_VMEM_BUDGET
                            )
                            if cfg.tiled_vmem_pads
                            else ops._SCRATCH_VMEM_BUDGET
                        )
                    )
                    self.assertLessEqual(scratch_vmem_bytes(cfg), budget)

    def test_ep_steps_validate(self):
        # the EP kernel validates ep_mk_config's config (no VMEM Y, no single-row collectives)
        for q, n_req in ((1, 1), (8, 2), (8, 8), (8, 16)):
            for pool in ({}, _FP8_SAL):
                with self.subTest(q=q, n_req=n_req, **pool):
                    cfg = _raw_config(_megakernel(moe_mode="ep"), q, n_req, **pool)
                    self.assertEqual(cfg.row_tile, 16)
                    self.assertFalse(cfg.kv_ring_fp8)
                    ep_mk_config(cfg).validate()

    def test_expert_groups_of(self):
        groups = ops.expert_groups_of(_KINDS, 15)
        self.assertEqual(groups, ((1, 16), (16, 31), (31, 46), (46, 61)))
        self.assertEqual(ops.expert_groups_of(_KINDS, 0), ())


@contextmanager
def _mock_tpu7x():
    """Host-side pool construction asks jax for the TPU generation; answer TPU7x."""
    from jax._src.pallas.mosaic import tpu_info
    from jax.experimental.pallas import tpu as pltpu

    import sglang_tpu.pallas_export as pallas_export

    try:
        from jax._src import tpu_info as core_tpu_info

        modules = (tpu_info, core_tpu_info)
    except ImportError:
        modules = (tpu_info,)
    info = tpu_info.get_tpu_info_for_chip(
        tpu_info.chip_version_from_device_kind("TPU7x"), 1
    )
    with ExitStack() as stack:
        stack.enter_context(patch.object(pltpu, "get_tpu_info", lambda: info))
        for mod in modules:
            stack.enter_context(patch.object(mod, "get_tpu_info", lambda: info))
            stack.enter_context(patch.object(mod, "get_device_kind", lambda: "TPU7x"))
            stack.enter_context(patch.object(mod, "is_tpu_device", lambda: True))
        stack.enter_context(
            patch.object(pallas_export, "get_pallas_tpu_device_kind", lambda: "TPU7x")
        )
        if len(modules) == 1:
            stack.enter_context(
                patch.object(pallas_export, "tpu_info_for_cpu_export", nullcontext)
            )
        yield


class TestMuseMegakernelUnifiedKV(CustomTestCase):
    """TpuUnifiedSWAKVPool: the programs read the pool's shared buffers through kv_buf_map and
    the SWA groups' page tables back to back through swa_group_map."""

    def test_maps_match_the_unified_pool_layer_assignment(self):

        gl = _GEOMETRY.global_layers
        swa_ids = [i for i in range(_LAYERS) if i not in set(gl)]
        buf_map, grp_map = ops.unified_kv_maps(_LAYERS, gl)
        self.assertEqual((max(buf_map) + 1, max(grp_map) + 1), (16, 3))
        with _mock_tpu7x():
            self._check_pools(gl, swa_ids, buf_map, grp_map)

    def _check_pools(self, gl, swa_ids, buf_map, grp_map):
        import torch

        from sglang_tpu.kv_pool import TpuSeqAlongLaneKVPool
        from sglang_tpu.unified_kv_pool import AttnLayerSpec, TpuUnifiedSWAKVPool

        pool = TpuUnifiedSWAKVPool(
            size=512,
            page_size=256,
            dtype=torch.float8_e4m3fn,
            full=AttnLayerSpec(2, 64, gl),
            swa=AttnLayerSpec(2, 64, swa_ids),
            device="cpu",
            token_to_kv_pool_class=TpuSeqAlongLaneKVPool,
        )
        self.assertEqual(buf_map, tuple(pool._buffer_idx(i) for i in range(_LAYERS)))
        self.assertEqual(grp_map, tuple(pool.swa_page_group(i) for i in range(_LAYERS)))
        self.assertEqual(ops._layout_pools(pool, _GEOMETRY), (pool.kv_pool,))
        # a pool whose layer assignment differs from the kernel geometry is refused
        moved = TpuUnifiedSWAKVPool(
            size=512,
            page_size=256,
            dtype=torch.float8_e4m3fn,
            full=AttnLayerSpec(2, 64, gl[:-1]),
            swa=AttnLayerSpec(2, 64, [*swa_ids, gl[-1]]),
            device="cpu",
            token_to_kv_pool_class=TpuSeqAlongLaneKVPool,
        )
        with self.assertRaises(ValueError):
            ops._layout_pools(moved, _GEOMETRY)

    def test_config_carries_the_maps_and_sizes_the_window_tables(self):
        cfg = _config(_megakernel(), 8, 2, unified_kv=True, **_FP8_SAL)
        self.assertEqual((cfg.n_kv_buffers, cfg.n_swa_groups), (16, 3))
        self.assertEqual(cfg.layer_kv_buf(0), 0)
        last_swa = max(i for i in range(_LAYERS) if i not in _GEOMETRY.global_layers)
        self.assertEqual(cfg.layer_swa_group(last_swa), 2)
        plain = _config(_megakernel(), 8, 2, **_FP8_SAL)
        self.assertEqual((plain.n_kv_buffers, plain.n_swa_groups), (_LAYERS, 1))
        # three SWA tables plus the full table outgrow SMEM sooner than one SWA table
        self.assertFalse(ops._swa_window_table(True, 40000, n_swa_groups=1))
        self.assertTrue(ops._swa_window_table(True, 40000, n_swa_groups=3))

    def test_swa_tables_concatenate_the_groups(self):
        import torch

        base = torch.tensor([3, 4], dtype=torch.int32)
        groups = torch.tensor([[7, 8], [9, 10]], dtype=torch.int32)
        md = SimpleNamespace(
            page_indices=None, swa_page_indices=base, swa_group_page_indices=groups
        )
        self.assertEqual(ops._swa_tables(md).tolist(), [3, 4, 7, 8, 9, 10])
        md.swa_group_page_indices = None
        self.assertIs(ops._swa_tables(md), base)

    def test_ep_decode_refuses_the_unified_pool(self):
        with self.assertRaises(NotImplementedError):
            ops.MuseMegakernel.check_kv_pools(
                SimpleNamespace(moe_mode="ep", geo=_GEOMETRY, kv_packed=False),
                object.__new__(ops.TpuUnifiedSWAKVPool),
            )


def _q4_config(
    q: int,
    n_req: int,
    moe_mode: MoeMode = "tp",
    *,
    expert_group: int = 15,
    kv_sal: bool = True,
    tp: int = 8,
    validate: bool = True,
) -> MKConfig:
    """The served c22 decode geometry: SAL fp8 KV, 256-token pages, 15-layer expert groups."""
    geo = (
        _GEOMETRY
        if tp == 8
        else SimpleNamespace(
            **{
                **vars(_GEOMETRY),
                "q_heads": _GEOMETRY.q_heads * 8 // tp,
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
            cfg = _q4_config(q=4, n_req=n_req)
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
                self.assertFalse(cfg.attn_fp8_qk)
                self.assertTrue(cfg.attn_tail)
                self.assertEqual(cfg.tiled_pair_y, 0)

    def test_q4_b8_row_tiled_promotion(self):
        cfg = _q4_config(q=4, n_req=8)
        self.assertEqual(cfg.row_tile, 16)
        self.assertTrue(cfg.tiled_vmem_pads)
        self.assertEqual(cfg.tiled_vmem_y, 2)
        self.assertTrue(cfg.ex_pair and cfg.ex_pair_odd)
        self.assertTrue(cfg.topk_xpose)
        self.assertLessEqual(scratch_vmem_bytes(cfg), ops._Q4_TILED_VY2_VMEM_BUDGET)

    def test_q4_preconditions_fall_back_cleanly(self):
        # EXPERT_GROUP=0 (62 expert units > _ARMS5_MAX_UNITS): falls back to unpaired
        # experts and depth<=3 ring; with default SAL_FP8_DOT=2, attn_tail remains valid
        # on FP8 SAL shapes while falling back to False when SAL_FP8_DOT=0.
        for n_req in (4, 8, 16, 32):
            with self.subTest(case="expert_group_0", n_req=n_req):
                cfg = _q4_config(q=4, n_req=n_req, expert_group=0)
                self._assert_unpaired_base(cfg, expect_attn_tail=True)
                self.assertTrue(cfg.y_send_group_end)
                if cfg.row_tile:
                    self.assertEqual(cfg.tiled_pair_y, 0 if cfg.rows <= 64 else 2)
        with tpu_envs.SGLANG_TPU_MK_SAL_FP8_DOT.override(0):
            cfg_no_dot = _q4_config(q=4, n_req=8, expert_group=0)
            self._assert_unpaired_base(cfg_no_dot, expect_attn_tail=False)
            cfg_tp4_no_dot = _q4_config(q=4, n_req=4, tp=4)
            self.assertFalse(cfg_tp4_no_dot.attn_tail)
        # Fused KV pool disables SAL-only attn_fp8_qk / attn_tail while keeping
        # QBLOCK TP stacked expert pairing; tp=4 q=8 exceeds joint-head q*g <= 64.
        for n_req in (4, 8, 16):
            with self.subTest(case="fused_kv", n_req=n_req):
                cfg = _q4_config(q=4, n_req=n_req, kv_sal=False)
                self.assertTrue(cfg.ex_pair)
                self.assertEqual(cfg.sal_fp8_dot, 0)
                self.assertFalse(cfg.attn_fp8_qk)
                self.assertFalse(cfg.attn_tail)
        cfg_tp4 = _q4_config(q=4, n_req=4, tp=4)
        self.assertTrue(cfg_tp4.ex_pair)
        self.assertFalse(cfg_tp4.attn_fp8_qk)
        self.assertTrue(cfg_tp4.attn_tail)
        cfg_tp4_q8 = _q4_config(q=8, n_req=4, tp=4)
        self.assertTrue(cfg_tp4_q8.ex_pair)
        self.assertFalse(cfg_tp4_q8.attn_fp8_qk)
        self.assertFalse(cfg_tp4_q8.attn_tail)

    def test_validate_enforces_ex_pair_and_attn_tail_preconditions(self):
        cfg_b4 = _q4_config(q=4, n_req=4)
        cfg_b16 = _q4_config(q=4, n_req=16)
        cfg_fused = _q4_config(q=4, n_req=8, kv_sal=False)
        cfg_tp4 = _q4_config(q=4, n_req=4, tp=4)
        cfg_tp4_q8 = _q4_config(q=8, n_req=4, tp=4)
        with self.assertRaises(AssertionError):
            msgspec.structs.replace(
                cfg_b4, ex_pair=True, ex_issue_pairs=False
            ).validate()
        with self.assertRaises(AssertionError):
            msgspec.structs.replace(cfg_b16, ex_pair=True, tiled_vmem_y=0).validate()
        with self.assertRaises(AssertionError):
            msgspec.structs.replace(cfg_b16, ex_pair=True, expert_groups=()).validate()
        with self.assertRaises(AssertionError):
            msgspec.structs.replace(cfg_fused, attn_tail=True).validate()
        with self.assertRaises(AssertionError):
            msgspec.structs.replace(cfg_tp4, sal_fp8_dot=0, attn_tail=True).validate()
        with self.assertRaises(AssertionError):
            msgspec.structs.replace(cfg_tp4_q8, attn_tail=True).validate()

    def test_expert_depth_and_kv_ring_depth_invariants(self):
        cfg_b8 = _q4_config(q=4, n_req=8)
        with self.assertRaises(AssertionError):
            msgspec.structs.replace(cfg_b8, expert_depth=0).validate()
        with self.assertRaises(AssertionError):
            msgspec.structs.replace(cfg_b8, expert_depth=1, kv_ring_depth=3).validate()
        # DEV_EXPERT_DEPTH=1 clamps kv_ring_depth <= expert_depth and drops ex_pair.
        with tpu_envs.SGLANG_TPU_MUSE_MK_DEV_EXPERT_DEPTH.override(1):
            cfg = _q4_config(q=4, n_req=8)
            self.assertEqual(cfg.expert_depth, 1)
            self.assertLessEqual(cfg.kv_ring_depth, cfg.expert_depth)
            self.assertFalse(cfg.ex_pair)
        # Even expert_depth (odd fp4 slot count) validates on EP and _ring slices cleanly.
        for depth in (2, 4):
            with tpu_envs.SGLANG_TPU_MUSE_MK_DEV_EXPERT_DEPTH.override(depth):
                raw = _q4_config(q=4, n_req=8, moe_mode="ep", validate=False)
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

    def test_other_shapes_generalize_qblock_tp_and_fall_back_without_qblock(self):
        shapes = [(1, 4), (1, 16), (8, 4), (8, 16), (4, 6), (4, 32), (8, 32)]
        for q, n_req in shapes:
            cfg = _q4_config(q=q, n_req=n_req)
            with self.subTest(q=q, n_req=n_req, rows=cfg.rows):
                self.assertTrue(cfg.ex_pair)
                self.assertEqual(cfg.ex_pair_odd, bool(cfg.row_tile))
                self.assertEqual(cfg.ex_pair16, bool(cfg.row_tile and cfg.rows >= 128))
                self.assertTrue(cfg.y_send_group_end)
                self.assertEqual(cfg.expert_depth, ops._Q4_EXPERT_DEPTH)
                self.assertEqual(cfg.kv_ring_depth, 3)
                self.assertEqual(cfg.alias_u_padu, bool(cfg.row_tile))
                self.assertEqual(
                    cfg.pair_ag_relay, 2 if (cfg.row_tile and cfg.rows >= 48) else 0
                )
                if (q, n_req) == (8, 32):
                    self.assertEqual(cfg.ring_slots, 4)
        ep_cfg = _q4_config(q=4, n_req=8, moe_mode="ep")
        self._assert_unpaired_base(ep_cfg, expect_attn_tail=True)
        self.assertFalse(ep_cfg.y_send_group_end)
        with tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(0):
            no_qb = _q4_config(q=4, n_req=8)
            self._assert_unpaired_base(no_qb, expect_attn_tail=True)
            self.assertTrue(no_qb.y_send_group_end)

    def _assert_unpaired_base(self, cfg: MKConfig, *, expect_attn_tail: bool = False):
        self.assertFalse(cfg.ex_pair)
        self.assertFalse(cfg.ex_pair_odd)
        self.assertFalse(cfg.ex_pair16)
        self.assertEqual(cfg.kv_ring_depth, 0)
        self.assertIn(cfg.expert_depth, (1, 3))
        self.assertFalse(cfg.attn_fp8_qk)
        self.assertEqual(cfg.attn_tail, expect_attn_tail)

    def test_zero_side_effect_env_defaults_and_guards(self):
        # Strictly lossless defaults are ON; side-effect switches stay OFF by default.
        self.assertEqual(tpu_envs.SGLANG_TPU_MK_SAL_FP8_DOT.default, 2)
        self.assertTrue(tpu_envs.SGLANG_TPU_MK_FOLD_ATTN_SCALE.default)
        self.assertTrue(tpu_envs.SGLANG_TPU_MUSE_MK_ATTN_COL_MASK.default)
        self.assertFalse(tpu_envs.SGLANG_TPU_MUSE_MEGAKERNEL.default)
        self.assertEqual(tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.default, 0)
        self.assertEqual(tpu_envs.SGLANG_TPU_MUSE_MK_EXPERT_GROUP.default, 0)
        self.assertEqual(tpu_envs.SGLANG_TPU_MUSE_MK_MAX_ROWS.default, 32)
        self.assertEqual(tpu_envs.SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS.default, 0)
        self.assertIsNone(tpu_envs.SGLANG_TPU_MUSE_MK_DEV_ATTN_FP8_QK.default)
        # SAL_FP8_DOT=2 is a no-op on BF16 SAL and non-SAL pools.
        cfg_bf16_sal = _config(_megakernel(), 4, 4, kv_sal=True, kv_sal_fp8=False)
        self.assertEqual(cfg_bf16_sal.sal_fp8_dot, 0)
        cfg_fused = _config(_megakernel(), 4, 4, kv_sal=False, kv_sal_fp8=False)
        self.assertEqual(cfg_fused.sal_fp8_dot, 0)
        self.assertFalse(cfg_fused.attn_col_mask)
        # FOLD_ATTN_SCALE=True is guarded by power-of-two attn_scale.
        geo_non_pow2 = SimpleNamespace(**{**vars(_GEOMETRY), "attn_scale": 0.1})
        mk_non_pow2 = _megakernel()
        mk_non_pow2.geo = geo_non_pow2
        cfg_non_pow2 = _config(mk_non_pow2, 4, 4, **_FP8_SAL)
        self.assertFalse(cfg_non_pow2.fold_attn_scale)

    def test_sal_fp8_dot2_enables_attn_tail_and_single_p_buffer_across_q(self):
        with (
            tpu_envs.SGLANG_TPU_MK_SAL_FP8_DOT.override(2),
            tpu_envs.SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS.override(512),
        ):
            for q, n_req in (
                (1, 8),
                (3, 16),
                (3, 32),
                (4, 16),
                (4, 32),
                (8, 8),
                (8, 16),
                (8, 32),
            ):
                with self.subTest(q=q, n_req=n_req):
                    cfg = _q4_config(q=q, n_req=n_req)
                    self.assertFalse(cfg.attn_fp8_qk)
                    self.assertTrue(cfg.attn_tail)
                    self.assertEqual(_attn_p_buffers(cfg), 1)
                    self.assertEqual(_can_w2_attn_scratch(cfg), q == 8)


def _swa_config(q: int, n_req: int, page_size: int, kv_sal: bool) -> MKConfig:
    mk = SimpleNamespace(
        geo=_GEOMETRY,
        tp_size=8,
        kinds=_KINDS,
        max_position=262144,
        chunk_pages=4,
        kv_packed=True,
        expert_groups=(),
        moe_mode="tp",
    )
    cfg = ops.MuseMegakernel.config(
        mk,
        rows=ops.step_rows(q * n_req, 8, "tp"),
        q=q,
        n_req=n_req,
        n_page_entries=n_req * 2048,
        page_size=page_size,
        capture=(),
        kv_sal=kv_sal,
        kv_sal_fp8=kv_sal,
    )
    return cfg.validate()


def _swa_slots(cfg: MKConfig) -> int:
    """The prefetch's slots per request on the SWA geometry the kernel builds (per_geom)."""
    cp = cfg.swa_chunk_pages or cfg.chunk_pages
    kr = 2 * cfg.swa_kv_group if cfg.swa_chunk_pages else cfg.kv_ring
    return swa_prefetch_slots(cfg.window, cfg.rows_per_req, cp * cfg.page_size, kr)


class TestMuseMegakernelV2SwaPrefetch(CustomTestCase):
    def test_ring_holding_one_window_keeps_the_base_schedule(self):
        # fused pool, 64-token pages: a window is 10 of the 16 ring slots, two do not fit
        cfg = _swa_config(q=4, n_req=4, page_size=64, kv_sal=False)
        self.assertEqual(cfg.kv_ring, 16)
        self.assertEqual(_swa_slots(cfg), 0)

    def test_served_geometries_prefetch(self):
        # fused 128-token pages and SAL 512-token SWA chunks: 512-token chunks either way
        for page_size, kv_sal in ((128, False), (256, True)):
            for q, n_req, slots in ((1, 4, 5), (4, 4, 6), (4, 16, 6), (8, 4, 6)):
                with self.subTest(page_size=page_size, kv_sal=kv_sal, q=q, n_req=n_req):
                    cfg = _swa_config(q, n_req, page_size, kv_sal)
                    self.assertEqual(_swa_slots(cfg), slots)

    def test_swa_2req_and_4req_enable_at_batch4(self):
        # SWA batched 2-req/4-req kernels should activate at n_req == 4 for q in (4, 8)
        # under served SAL fp8 dot=2 512-token SWA chunks, and stay off for n_req < 4.
        with (
            tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(256),
            tpu_envs.SGLANG_TPU_MK_SAL_FP8_DOT.override(2),
            tpu_envs.SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS.override(512),
        ):
            for q, n_req, want_2req, want_4req in (
                (4, 1, False, False),
                (4, 4, True, True),
                (4, 8, True, True),
                (8, 1, False, False),
                (8, 4, True, False),
                (8, 8, True, False),
            ):
                with self.subTest(q=q, n_req=n_req):
                    cfg = _q4_config(q=q, n_req=n_req)
                    geo = SimpleNamespace(
                        is_global=False,
                        cp=cfg.swa_chunk_pages,
                        kr=2 * cfg.swa_kv_group,
                    )
                    ctx = SimpleNamespace(
                        c=cfg,
                        hd=cfg.head_dim,
                        hkv=cfg.kv_heads,
                        q=cfg.rows_per_req,
                        g=cfg.g,
                        ps=cfg.page_size,
                        S={"w2": SimpleNamespace(shape=(2, 64, 2048))},
                    )
                    self.assertEqual(_use_swa_2req(ctx, geo), want_2req)
                    self.assertEqual(_use_swa_4req(ctx, geo), want_4req)


class TestMuseMegakernelPairPipelines(CustomTestCase):
    def test_pair_wo_seq_starts_all_partners_before_own(self):
        # Starts all 3 remote partner D2D sends first (ni=0..2, diagonal s=0 first),
        # then O0/O1/O2 (ni=3..5, 3 tiles after each D2D and 4/3/2 tiles before
        # o_allreduce), then own-chip P3/O3 (ni=6..7); every (s, is_partner) appears once.
        self.assertEqual(len(PAIR_WO_SEQ), 8)
        self.assertEqual(
            set(PAIR_WO_SEQ), {(s, p) for s in range(4) for p in (True, False)}
        )
        self.assertEqual(PAIR_WO_SEQ[:3], ((0, True), (1, True), (2, True)))
        self.assertEqual(PAIR_WO_SEQ[3:6], ((0, False), (1, False), (2, False)))
        self.assertEqual(PAIR_WO_SEQ[6:], ((3, True), (3, False)))
        self.assertEqual(PAIR_WO_OWN_NI, (3, 4, 5, 7))

    def test_fold_norm_matches_across_ranks(self):
        """Different arrival orders must not change the residual normalization."""
        # A single large shard makes sequential float32 addition lose small terms.
        squares = np.array([2**24, 4, 1, 1, 1, 1, 1, 1], dtype=np.float32)
        expected = np.float32(2**24 + 10)
        xor = np.bitwise_xor.outer(np.arange(8), np.arange(8))
        relay = np.array(
            [[int(_pair_fold_block(rank, j)) for rank in range(8)] for j in range(8)]
        )
        np.testing.assert_array_equal(_fold_square_sum(squares[xor]), expected)
        np.testing.assert_array_equal(
            _fold_square_sum(squares[relay], paired=True), expected
        )

    def test_pair_fold_g1_schedule_and_divisibility(self):
        # _pair_fold_block visits own, on-chip partner, all 3 same-core remote chips,
        # then all 3 partner-relayed remote chips (bijection over 0..7 for every rank).
        for own in range(8):
            seq = [int(_pair_fold_block(own, j)) for j in range(8)]
            with self.subTest(own=own):
                self.assertEqual(set(seq), set(range(8)))
                self.assertEqual(seq[0], own)
                self.assertEqual(seq[1], own ^ 1)
                self.assertTrue(all(b % 2 == own % 2 for b in seq[2:5]))
                self.assertTrue(all(b % 2 != own % 2 for b in seq[5:8]))
                self.assertEqual([b ^ 1 for b in seq[2:5]], seq[5:8])

        # Compact G=1 pair-AG fold applies to QBLOCK tiled rows <= 128 (T=44,
        # ring=11), and falls back to G=2 for rows > 128 (T=30) and untiled rows <= 24.
        with (
            tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(256),
            tpu_envs.SGLANG_TPU_MK_SAL_FP8_DOT.override(2),
            tpu_envs.SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS.override(512),
        ):
            for q, n_req, want_g1, want_T in (
                (4, 4, False, 30),
                (4, 8, True, 44),
                (8, 4, True, 44),
                (8, 6, True, 44),
                (8, 8, True, 44),
                (4, 20, True, 44),
                (4, 22, True, 44),
                (4, 32, True, 44),
                (8, 16, True, 44),
                (8, 32, False, 30),
            ):
                with self.subTest(q=q, n_req=n_req):
                    cfg = _q4_config(q=q, n_req=n_req)
                    self.assertEqual(_pair_fold_g1(cfg), want_g1)
                    self.assertEqual(len(dense_tiles(cfg)), want_T)
                    want_g = 1 if want_g1 else 2
                    for grp in fold_groups(cfg):
                        self.assertEqual(_fold_g(cfg, grp), want_g)
                    if cfg.rows <= 128:
                        self.assertEqual(want_T % cfg.ring_slots, 0)


class TestMuseMegakernelWave1Bs8To16(CustomTestCase):
    """Guard Commits 1-4 (bs=8..16 / R=32, 48, 64 fast paths, VMEM, packing & lowering)."""

    def test_config_and_vmem_sweep_across_rows_q_collectives_and_unified_kv(self):
        vmem_hard_limit = 63 * 2**20
        groups = ops.expert_groups_of(_KINDS, 15)
        for sal_dot in (0, 2):
            for qblock in (0, 256):
                with (
                    tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(qblock),
                    tpu_envs.SGLANG_TPU_MK_SAL_FP8_DOT.override(sal_dot),
                    tpu_envs.SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS.override(512),
                ):
                    mk = _megakernel(expert_groups=groups)
                    for unified_kv in (False, True):
                        for q in (1, 4, 8):
                            for R in (8, 16, 32, 48, 64, 128):
                                if R < q or R % q != 0:
                                    continue
                                n_req = R // q
                                with self.subTest(
                                    R=R,
                                    q=q,
                                    qblock=qblock,
                                    sal_dot=sal_dot,
                                    unified_kv=unified_kv,
                                ):
                                    cfg = ops.MuseMegakernel.config(
                                        mk,
                                        rows=ops.step_rows(R, 8, "tp"),
                                        q=q,
                                        n_req=n_req,
                                        n_page_entries=n_req * 4098,
                                        page_size=256,
                                        capture=(1, 16, 30, 44, 59),
                                        kv_sal=True,
                                        kv_sal_fp8=True,
                                        unified_kv=unified_kv,
                                    ).validate()
                                    self.assertEqual(cfg.rows, R)
                                    self.assertLessEqual(
                                        scratch_vmem_bytes(cfg), vmem_hard_limit
                                    )
                                    # Also verify explicit INT8-collectives arm stays <= 63 MiB.
                                    if cfg.bf16_collectives:
                                        cfg_int8 = msgspec.structs.replace(
                                            cfg, bf16_collectives=False
                                        ).validate()
                                        self.assertLessEqual(
                                            scratch_vmem_bytes(cfg_int8),
                                            vmem_hard_limit,
                                        )

    def test_bs8_to_16_fast_path_gates_at_r32_r48_r64(self):
        from sglang_tpu.megakernels.muse_megakernel.common.consts import LANE
        from sglang_tpu.megakernels.muse_megakernel.common.packing import coll_fp8_mode
        from sglang_tpu.megakernels.muse_megakernel.decode.tp.attn import (
            _use_global_shallow,
        )

        with (
            tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(256),
            tpu_envs.SGLANG_TPU_MK_SAL_FP8_DOT.override(2),
            tpu_envs.SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS.override(512),
        ):
            for n_req, want_R in (
                (8, 32),
                (9, 48),
                (10, 48),
                (11, 48),
                (12, 48),
                (13, 64),
                (14, 64),
                (15, 64),
                (16, 64),
            ):
                with self.subTest(n_req=n_req, want_R=want_R):
                    cfg = _q4_config(q=4, n_req=n_req)
                    self.assertEqual(cfg.rows, want_R)
                    self.assertTrue(cfg.bf16_collectives)
                    self.assertEqual(coll_fp8_mode(cfg), 0)
                    # Commit 2: _q4_tuned at R in {32, 48, 64}.
                    self.assertTrue(cfg.ex_pair and cfg.ex_pair_odd and cfg.attn_tail)
                    self.assertEqual(cfg.expert_depth, ops._Q4_EXPERT_DEPTH)
                    # Commit 2: _use_global_shallow at R >= 32.
                    k_stub = SimpleNamespace(
                        c=cfg,
                        R=cfg.rows,
                        q=cfg.rows_per_req,
                        hd=cfg.head_dim,
                        hkv=cfg.kv_heads,
                        g=cfg.g,
                        ps=cfg.page_size,
                        S={"w2": SimpleNamespace(shape=(3, 64, 4096))},
                    )
                    geo_global = SimpleNamespace(
                        is_global=True,
                        cp=cfg.chunk_pages,
                        kr=cfg.kv_ring,
                    )
                    self.assertTrue(_use_global_shallow(k_stub, geo_global))
                    # Commit 1: _use_swa_4req covers all n_req in 8..16 (rem in 0..3).
                    geo_swa = SimpleNamespace(
                        is_global=False,
                        cp=cfg.swa_chunk_pages,
                        kr=2 * cfg.swa_kv_group,
                    )
                    self.assertTrue(_use_swa_4req(k_stub, geo_swa))
                    # Commit 2: can_fuse_u_unpool (Rc in {4, 6, 8}) & use_xy_y_order (R >= 32).
                    Rc = cfg.rows_per_dev
                    self.assertIn(Rc, (4, 6, 8))
                    self.assertTrue(
                        cfg.row_tile
                        and cfg.tiled_vmem_pads
                        and cfg.tiled_vmem_y >= 2
                        and cfg.tp == 8
                        and cfg.expert_hidden == 4096
                        and (Rc in (4, 6) or (Rc >= 8 and Rc % 8 == 0))
                    )
                    self.assertTrue(cfg.rows >= 32)
                    # Commit 3: packed_qkv_tiled & fuse_fold_qkv at R in {32, 48, 64}.
                    pack_k = LANE // cfg.rows
                    self.assertEqual(pack_k, 4 if want_R == 32 else 2)
                    self.assertEqual(cfg.q_heads % (2 * pack_k), 0)
                    # Commit 4: use_mxu_combine enabled even with bf16_collectives=True.
                    self.assertTrue(
                        cfg.tiled_vmem_y >= 2
                        and cfg.combine_loop
                        and cfg.rows >= 32
                        and (Rc in (4, 6) or (Rc >= 8 and Rc % 8 == 0))
                    )

    def test_pack_bf16_pair_and_bf16x2_bit_exact_rne(self):
        import jax
        import jax.numpy as jnp

        from sglang_tpu.megakernels.muse_megakernel.common.packing import (
            _pack_bf16_pair,
            _pack_bf16x2,
        )

        def _ref_bf16_bits(x):
            b = jax.lax.bitcast_convert_type(x, jnp.uint32)
            return (b + jnp.uint32(0x7FFF) + ((b >> 16) & jnp.uint32(1))) >> 16

        rng = np.random.default_rng(42)
        special = np.array(
            [0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, 1e-40, -1e-40, 1e-38, 65504.0],
            dtype=np.float32,
        )
        ties = jax.lax.bitcast_convert_type(
            jnp.array(
                [
                    0x3F808000,
                    0x3F818000,
                    0xBF808000,
                    0xBF818000,
                    0x00008000,
                    0x00018000,
                ],
                dtype=jnp.uint32,
            ),
            jnp.float32,
        )
        vec = jnp.concatenate(
            [
                jnp.array(special),
                ties,
                jnp.array(
                    rng.standard_normal(512 - len(special) - len(ties)).astype(
                        np.float32
                    )
                ),
            ]
        ).reshape(2, 256)
        ref = _ref_bf16_bits(vec[:, :128]) | (_ref_bf16_bits(vec[:, 128:]) << 16)
        np.testing.assert_array_equal(np.asarray(_pack_bf16x2(vec)), np.asarray(ref))
        np.testing.assert_array_equal(
            np.asarray(_pack_bf16_pair(vec[:, :128], vec[:, 128:])), np.asarray(ref)
        )

    def test_fold_h_stream_single_pass_bf16_rt16_bit_exact(self):
        import jax.numpy as jnp
        from jax.experimental import pallas as pl

        from sglang_tpu.megakernels.muse_megakernel.common.packing import (
            _fold_h_stream_single_pass,
            _pack_bf16x2,
        )

        class _FakeDS:
            def __init__(self, start, size):
                self.start = start
                self.size = size

            def to_slice(self):
                return slice(self.start, self.start + self.size)

        class _SliceRef:
            def __init__(self, arr):
                self.arr = arr

            def _conv(self, sl):
                if isinstance(sl, tuple):
                    return tuple(
                        x.to_slice() if isinstance(x, _FakeDS) else x for x in sl
                    )
                return sl.to_slice() if isinstance(sl, _FakeDS) else sl

            def __getitem__(self, sl):
                return self.arr[self._conv(sl)]

            def __setitem__(self, sl, val):
                self.arr = self.arr.at[self._conv(sl)].set(val)

        rng = np.random.default_rng(7)
        c_bf16 = SimpleNamespace(
            tp=8,
            hidden=8192,
            hidden_local=1024,
            row_tile=16,
            tiled_vmem_pads=True,
            bf16_collectives=True,
            f_quant=False,
            o_quant=False,
            compact_hl_e8m0=False,
            rms_eps=1e-5,
        )
        with patch.object(pl, "ds", _FakeDS):
            for post_w_row in (None, 2):
                for s_scale_shape in ((16, 1), (16, 128)):
                    with self.subTest(
                        post_w_row=post_w_row, s_scale_shape=s_scale_shape
                    ):
                        h_init = jnp.array(
                            rng.standard_normal((16, 8192)).astype(np.float32)
                        )
                        smr_arr = jnp.array(
                            rng.standard_normal((4, 8192)).astype(np.float32)
                        )
                        s_scale = jnp.array(
                            rng.standard_normal(s_scale_shape).astype(np.float32)
                        )
                        pad_arr = _pack_bf16x2(
                            jnp.array(
                                rng.standard_normal((8, 16, 1024)).astype(np.float32)
                            )
                        )
                        h16 = _SliceRef(h_init)
                        r16 = _fold_h_stream_single_pass(
                            _SliceRef(pad_arr),
                            h16,
                            _FakeDS(0, 16),
                            s_scale,
                            _SliceRef(smr_arr),
                            0,
                            1,
                            post_w_row,
                            c_bf16,
                        )
                        h8 = _SliceRef(h_init)
                        r8_0 = _fold_h_stream_single_pass(
                            _SliceRef(pad_arr),
                            h8,
                            _FakeDS(0, 8),
                            s_scale[:8],
                            _SliceRef(smr_arr),
                            0,
                            1,
                            post_w_row,
                            c_bf16,
                        )
                        r8_1 = _fold_h_stream_single_pass(
                            _SliceRef(pad_arr),
                            h8,
                            _FakeDS(8, 8),
                            s_scale[8:],
                            _SliceRef(smr_arr),
                            0,
                            1,
                            post_w_row,
                            c_bf16,
                        )
                        np.testing.assert_array_equal(
                            np.asarray(h16.arr), np.asarray(h8.arr)
                        )
                        np.testing.assert_array_equal(
                            np.asarray(r16),
                            np.asarray(jnp.concatenate([r8_0, r8_1], axis=0)),
                        )

    def test_mxu_combine_group8_pack_u_parity_and_stale_nan_safety(self):
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu

        from sglang_tpu.megakernels.muse_megakernel.common.packing import (
            _mxu_combine_group8_pack_u,
            _unpack_bf16x2,
            u_words,
        )

        class _FakeDS:
            def __init__(self, start, size):
                self.start = int(start)
                self.size = int(size)

            def to_slice(self):
                return slice(self.start, self.start + self.size)

        class _SliceRef:
            def __init__(self, arr):
                self.arr = arr

            def _conv(self, sl):
                if isinstance(sl, tuple):
                    return tuple(
                        x.to_slice() if isinstance(x, _FakeDS) else x for x in sl
                    )
                return sl.to_slice() if isinstance(sl, _FakeDS) else sl

            def __getitem__(self, sl):
                return self.arr[self._conv(sl)]

            def __setitem__(self, sl, val):
                self.arr = self.arr.at[self._conv(sl)].set(val)

        def _cpu_roll(x, shift, axis, *, stride=None, stride_axis=None):
            if stride is None:
                return jnp.roll(x, shift, axis=axis)
            assert axis == 1 and stride_axis == 0
            return jnp.concatenate(
                [
                    jnp.roll(x[r : r + 1], int(shift) + r * int(stride), axis=1)
                    for r in range(x.shape[0])
                ],
                axis=0,
            )

        rng = np.random.default_rng(123)
        He, K = 4096, 8
        with (
            patch.object(pl, "ds", _FakeDS),
            patch.object(pl, "multiple_of", lambda x, m: x),
            patch.object(pltpu, "roll", _cpu_roll),
        ):
            for n_rows in (4, 6, 8):
                R = 8 * n_rows
                wsel = np.zeros((R, 128), dtype=np.float32)
                w_raw = rng.uniform(0.05, 0.5, size=(R, K)).astype(np.float32)
                wsel[:, :K] = w_raw / w_raw.sum(axis=1, keepdims=True)
                # Populate trailing rows with NaN to simulate stale FP4 bits in aliased S["w2"][0].
                stage = np.full((64, He), np.nan, dtype=np.float32)
                yn_live = rng.standard_normal((n_rows, K, He)).astype(np.float32)
                stage[: n_rows * K] = yn_live.reshape(n_rows * K, He)

                for bf16_coll in (True, False):
                    c = SimpleNamespace(
                        rows=R,
                        rows_per_dev=n_rows,
                        expert_hidden=He,
                        top_k=K,
                        row_tile=16,
                        tiled_vmem_pads=True,
                        bf16_collectives=bf16_coll,
                        f_quant=False,
                        o_quant=False,
                    )
                    uw = u_words(c)
                    for me in range(8):
                        with self.subTest(n_rows=n_rows, bf16_coll=bf16_coll, me=me):
                            u_out = _SliceRef(jnp.zeros((n_rows, uw), dtype=jnp.uint32))
                            _mxu_combine_group8_pack_u(
                                _SliceRef(jnp.array(stage)),
                                _SliceRef(jnp.array(wsel)),
                                jnp.int32(me * n_rows),
                                u_out,
                                0,
                                c,
                                n_rows=n_rows,
                            )
                            ref = np.einsum(
                                "rk,rkh->rh",
                                wsel[me * n_rows : (me + 1) * n_rows, :K],
                                yn_live,
                            )
                            if bf16_coll:
                                got = np.asarray(_unpack_bf16x2(u_out.arr))
                                self.assertTrue(np.all(np.isfinite(got)))
                                rel_l2 = np.linalg.norm(got - ref) / np.linalg.norm(ref)
                                self.assertLess(rel_l2, 3e-3)
                                self.assertLess(np.max(np.abs(got - ref)), 2e-2)
                            else:
                                # INT8 scaled layout: [n_rows, He//4] bytes + [n_rows, 128] f32 scales.
                                n_q = He // 4
                                sc = np.asarray(
                                    jax.lax.bitcast_convert_type(
                                        u_out.arr[:, n_q:], jnp.float32
                                    )
                                )
                                wd = np.asarray(
                                    jax.lax.bitcast_convert_type(
                                        u_out.arr[:, :n_q], jnp.int32
                                    )
                                )
                                parts = []
                                for lsh in (24, 16, 8, 0):
                                    qb = (
                                        (wd << lsh) >> 24 if lsh else (wd >> 24)
                                    ).astype(np.float32)
                                    parts.append(qb * np.tile(sc, (1, n_q // 128)))
                                got = np.concatenate(parts, axis=1)
                                self.assertTrue(np.all(np.isfinite(got)))
                                rel_l2 = np.linalg.norm(got - ref) / np.linalg.norm(ref)
                                self.assertLess(rel_l2, 2e-2)

    def test_mosaic_tpu_lowering_r48_packed_qkv_and_mxu_combine(self):
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu

        from sglang_tpu.megakernels.muse_megakernel.common.consts import LANE
        from sglang_tpu.megakernels.muse_megakernel.common.packing import (
            _mxu_combine_group8_pack_u,
            u_words,
        )

        with _mock_tpu7x():
            # 1. R=48 packed QKV kv_row transpose + roll(LANE - 48)[:, :48]
            def _qkv48_kern(kv_ref, vv_ref, out_ref):
                pad = jnp.zeros((LANE - 2 * 48, LANE), jnp.float32)
                kvt = jnp.transpose(
                    jnp.concatenate([kv_ref[...], vv_ref[...], pad], axis=0)
                )
                kq0 = kvt[:64].astype(jnp.float8_e4m3fn)
                kq1 = kvt[64:].astype(jnp.float8_e4m3fn)
                vq0 = pltpu.roll(pltpu.bitcast(kq0, jnp.uint32), LANE - 48, axis=1)[
                    :, :48
                ]
                vq1 = pltpu.roll(pltpu.bitcast(kq1, jnp.uint32), LANE - 48, axis=1)[
                    :, :48
                ]
                out_ref[...] = jnp.concatenate(
                    [
                        pltpu.bitcast(kq0, jnp.uint32)[:, :48],
                        vq0,
                        pltpu.bitcast(kq1, jnp.uint32)[:, :48],
                        vq1,
                    ],
                    axis=0,
                )

            f_qkv = jax.jit(
                pl.pallas_call(
                    _qkv48_kern,
                    out_shape=jax.ShapeDtypeStruct((64, 48), jnp.uint32),
                    in_specs=[
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                    ],
                    out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                )
            )
            exp_qkv = jax.export.export(f_qkv, platforms=("tpu",))(
                jax.ShapeDtypeStruct((48, LANE), jnp.float32),
                jax.ShapeDtypeStruct((48, LANE), jnp.float32),
            )
            self.assertIn("tpu_custom_call", exp_qkv.mlir_module())

            # 2. _mxu_combine_group8_pack_u across n_rows in (4, 6, 8) x BF16/INT8
            for n_rows in (4, 6, 8):
                R = 8 * n_rows
                for bf16_coll in (True, False):
                    with self.subTest(n_rows=n_rows, bf16_coll=bf16_coll):
                        c = SimpleNamespace(
                            rows=R,
                            rows_per_dev=n_rows,
                            expert_hidden=4096,
                            top_k=8,
                            row_tile=16,
                            tiled_vmem_pads=True,
                            bf16_collectives=bf16_coll,
                            f_quant=False,
                            o_quant=False,
                        )
                        uw = u_words(c)

                        def _comb_kern(stage_ref, wsel_ref, me_ref, out_ref):
                            me = me_ref[0]
                            _mxu_combine_group8_pack_u(
                                stage_ref,
                                wsel_ref,
                                me * n_rows,
                                out_ref,
                                0,
                                c,
                                n_rows=n_rows,
                            )

                        f_comb = jax.jit(
                            pl.pallas_call(
                                _comb_kern,
                                out_shape=jax.ShapeDtypeStruct(
                                    (n_rows, uw), jnp.uint32
                                ),
                                in_specs=[
                                    pl.BlockSpec(memory_space=pltpu.VMEM),
                                    pl.BlockSpec(memory_space=pltpu.VMEM),
                                    pl.BlockSpec(memory_space=pltpu.SMEM),
                                ],
                                out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                            )
                        )
                        exp_comb = jax.export.export(f_comb, platforms=("tpu",))(
                            jax.ShapeDtypeStruct((64, 4096), jnp.float32),
                            jax.ShapeDtypeStruct((R, LANE), jnp.float32),
                            jax.ShapeDtypeStruct((1,), jnp.int32),
                        )
                        self.assertIn("tpu_custom_call", exp_comb.mlir_module())


class _FakeQRef:
    """Minimal VMEM Ref stand-in verifying _global_q_tmp_ref bitcast/reshape/slice."""

    def __init__(self, shape: tuple[int, ...], dtype=None):
        self.shape = shape
        self.dtype = dtype

    @property
    def at(self):
        return self

    def bitcast(self, dtype):
        # u32 -> bf16 doubles the second-to-last dimension (or last for 1D).
        if len(self.shape) == 3:
            return _FakeQRef((self.shape[0], self.shape[1], self.shape[2]), dtype=dtype)
        return _FakeQRef((2 * self.shape[0], self.shape[1]), dtype=dtype)

    def reshape(self, *shape):
        return _FakeQRef(shape, dtype=self.dtype)

    def __getitem__(self, sl):
        if isinstance(sl, int):
            return _FakeQRef(self.shape[1:], dtype=self.dtype)
        if isinstance(sl, tuple):
            return _FakeQRef(tuple(x.size for x in sl), dtype=self.dtype)
        return _FakeQRef((sl.size, *self.shape[1:]), dtype=self.dtype)


class TestMuseMegakernelWaves2To4Bs8To16:
    """Parameterized guards for Waves 2-4 across even and odd bs=8..16 (q=4) and neighbors."""

    @pytest.mark.parametrize(
        "n_req,want_R,want_Rc,want_chip_perm,want_y_stripe,want_fold4,want_fold6,want_stream_h,want_pair_relay",
        [
            # Below row-tiled threshold (bs < 8 at q=4): untiled path.
            (4, 16, 2, False, 0, False, False, False, 0),
            (6, 24, 3, False, 0, False, False, False, 0),
            # bs=7 pads to R=32 (Rc=4, 28 live rows == (tp-1)*Rc -> dead rank 7, no chip_perm).
            (7, 32, 4, False, 0, True, False, True, 0),
            # First-class bs=8..16 (including odd 9, 11, 13, 15).
            (8, 32, 4, False, 0, True, False, True, 0),
            (9, 48, 6, True, 2, False, True, True, 2),
            (10, 48, 6, True, 2, False, True, True, 2),
            (11, 48, 6, False, 0, False, True, True, 2),
            (12, 48, 6, False, 0, False, True, True, 2),
            (13, 64, 8, True, 2, False, False, True, 2),
            # bs=14 has 56 live rows == (tp-1)*Rc: identity block 6 on TPU6 is already
            # 100% live, so only dead TPU7 needs y_stripe=2 without chip_perm.
            (14, 64, 8, False, 2, False, False, True, 2),
            (15, 64, 8, False, 0, False, False, True, 2),
            (16, 64, 8, False, 0, False, False, True, 2),
            # Above bs=16: Rc in (10, 12) enables u_stream_h (still no fold4 / fold6);
            # Rc == 16 uses 2-stripe stream_u_in_combine instead of u_stream_h.
            (17, 80, 10, True, 0, False, False, True, 2),
            (20, 80, 10, False, 0, False, False, True, 2),
            (22, 96, 12, False, 0, False, False, True, 2),
            (32, 128, 16, False, 0, False, False, False, 2),
        ],
    )
    def test_packing_y_owner_and_stripe_gates(
        self,
        n_req,
        want_R,
        want_Rc,
        want_chip_perm,
        want_y_stripe,
        want_fold4,
        want_fold6,
        want_stream_h,
        want_pair_relay,
    ):
        with (
            tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(256),
            tpu_envs.SGLANG_TPU_MK_SAL_FP8_DOT.override(2),
            tpu_envs.SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS.override(512),
        ):
            cfg = _q4_config(q=4, n_req=n_req)
            assert cfg.rows == want_R
            assert cfg.rows_per_dev == want_Rc
            assert tiled_y_chip_perm(cfg) is want_chip_perm
            assert tiled_y_stripe_rows(cfg) == want_y_stripe
            assert tiled_u_fold4(cfg) is want_fold4
            assert tiled_u_fold6(cfg) is want_fold6
            assert tiled_u_stream_halves(cfg) is want_stream_h
            assert cfg.pair_ag_relay == want_pair_relay
            assert scratch_vmem_bytes(cfg) <= 63 * 2**20
            if cfg.row_tile:
                plan = dict(_scratch_plan_tiled(cfg))
                if want_y_stripe > 0:
                    assert "y_rsems" in plan
                    assert plan["y_rsems"].shape == (want_Rc // want_y_stripe,)
                else:
                    assert "y_rsems" not in plan

    @pytest.mark.parametrize("q", [1, 4, 8])
    @pytest.mark.parametrize("n_req", [*range(1, 23), 32])
    def test_u_stream_halves_even_subrow_invariant(self, q, n_req):
        """Every config entering _combine_half_rows has even half sizes (n_r % 2 == 0)."""
        with (
            tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(256),
            tpu_envs.SGLANG_TPU_MK_SAL_FP8_DOT.override(2),
            tpu_envs.SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS.override(512),
        ):
            cfg = _q4_config(q=q, n_req=n_req)
            if not tiled_u_stream_halves(cfg):
                return
            Rc = cfg.rows_per_dev
            assert Rc in (4, 6, 8, 10, 12)
            if Rc in (4, 8):
                halves = (Rc // 2, Rc // 2)
            elif Rc == 6:
                halves = (4, 2)
            else:
                halves = (8, Rc - 8)
            assert all(h % 2 == 0 and h >= 2 for h in halves)
            y_str = tiled_y_stripe_rows(cfg)
            if y_str > 0:
                assert y_str == 2
                assert all(h % y_str == 0 for h in halves)

    @pytest.mark.parametrize("rank", range(8))
    @pytest.mark.parametrize("chip_perm", [False, True])
    def test_y_chip_perm_bijection(self, rank, chip_perm):
        blk = y_block_of_rank(rank, chip_perm)
        assert 0 <= blk < 8
        assert y_rank_of_block(blk, chip_perm) == rank
        if chip_perm:
            # Even cores hold full live blocks 0..3; odd cores hold 4..7.
            if rank % 2 == 0:
                assert blk in (0, 1, 2, 3)
            else:
                assert blk in (4, 5, 6, 7)

    @pytest.mark.parametrize(
        "n_req,want_chip_perm", [(9, True), (10, True), (13, True), (14, False)]
    )
    def test_dead_rank_ends_on_live_on_chip_partner(self, n_req, want_chip_perm):
        """Dead odd cores have a 100%-live on-chip D2D partner (rank ^ 1) under y_block_of_rank."""
        with (
            tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(256),
            tpu_envs.SGLANG_TPU_MK_SAL_FP8_DOT.override(2),
            tpu_envs.SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS.override(512),
        ):
            cfg = _q4_config(q=4, n_req=n_req)
            chip_perm = tiled_y_chip_perm(cfg)
            assert chip_perm is want_chip_perm
            n_live = 4 * n_req
            Rc = cfg.rows_per_dev
            dead_ranks = [
                m for m in range(8) if y_block_of_rank(m, chip_perm) * Rc >= n_live
            ]
            assert dead_ranks
            for m in dead_ranks:
                assert m % 2 == 1
                partner_blk = y_block_of_rank(m ^ 1, chip_perm)
                assert (partner_blk + 1) * Rc <= n_live

    @pytest.mark.parametrize("n_req", list(range(8, 17)))
    def test_swa_ring_stride_w5_pre_g12_and_disjoint_slots(self, n_req):
        with (
            tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(256),
            tpu_envs.SGLANG_TPU_MK_SAL_FP8_DOT.override(2),
            tpu_envs.SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS.override(512),
        ):
            cfg = _q4_config(q=4, n_req=n_req)
            geo = SimpleNamespace(
                is_global=False, cp=cfg.swa_chunk_pages, kr=2 * cfg.swa_kv_group
            )
            k_stub = SimpleNamespace(
                c=cfg,
                R=cfg.rows,
                q=cfg.rows_per_req,
                hd=cfg.head_dim,
                hkv=cfg.kv_heads,
                g=cfg.g,
                ps=cfg.page_size,
                S={"w2": SimpleNamespace(shape=(3, 64, 4096))},
            )
            W = _swa_ring_stride(k_stub, geo)
            assert W == 5
            pre_g = geo.kr // W
            assert pre_g == 12
            assert pre_g * W == 60 <= geo.kr == 64
            # Every contiguous window of min(n_req, pre_g) requests uses disjoint ring slots.
            win = min(n_req, pre_g)
            for j0 in range(0, n_req - win + 1):
                slots = [
                    (j * W + s) & (geo.kr - 1)
                    for j in range(j0, j0 + win)
                    for s in range(W)
                ]
                assert len(slots) == len(set(slots))

    @pytest.mark.parametrize("rem", [0, 1, 2, 255, 510, 511])
    def test_swa_5_chunks_cover_2048_window_at_every_alignment(self, rem):
        """Cached SWA keys [max(p_lo - 2048 + 1, 0), p_lo) fit in <= 5 512-token chunks."""
        cpt_g = 512
        p_lo = 8192 + rem
        lo = max(p_lo - 2048 + 1, 0)
        hi = p_lo - 1
        n_chunks = (hi // cpt_g) - (lo // cpt_g) + 1
        assert n_chunks <= 5

    @pytest.mark.parametrize(
        "q,n_req,use_ysend,want_ring_slots",
        [
            (4, 1, True, None),
            (4, 8, True, 11),
            (4, 12, True, 11),
            (4, 16, True, 11),
            (4, 16, False, 11),
            (8, 32, True, 4),
        ],
    )
    def test_global_q_tmp_ref_and_q8_ring_slots(
        self, q, n_req, use_ysend, want_ring_slots
    ):
        from jax.experimental import pallas as pl

        with (
            tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(256),
            tpu_envs.SGLANG_TPU_MK_SAL_FP8_DOT.override(2),
            tpu_envs.SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS.override(512),
        ):
            cfg = _q4_config(q=q, n_req=n_req)
            if want_ring_slots is not None:
                assert cfg.ring_slots == want_ring_slots
            assert scratch_vmem_bytes(cfg) <= 63 * 2**20
            S = (
                {"ysend": _FakeQRef((8, 16, 128))}
                if use_ysend
                else {"o_buf": _FakeQRef((2, 64, 128))}
            )
            c_use = cfg if use_ysend else msgspec.structs.replace(cfg, tiled_vmem_y=0)
            k_stub = SimpleNamespace(c=c_use, S=S, hkv=2, q=q, g=8)
            with patch.object(pl, "ds", lambda a, b: SimpleNamespace(start=a, size=b)):
                ref = _global_q_tmp_ref(k_stub)
            if n_req == 1:
                assert ref is None
            else:
                assert ref is not None
                assert ref.shape == (2 * q * 8, 128)

    @pytest.mark.parametrize("D", [8, 13])
    def test_global_shallow_war_guard_rejects_short_ring(self, D):
        """Static guard D >= unroll + 2 (14) raises before tracing when ring depth is too small."""
        with (
            tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(256),
            tpu_envs.SGLANG_TPU_MK_SAL_FP8_DOT.override(2),
        ):
            cfg = _q4_config(q=4, n_req=8)
            geo = SimpleNamespace(is_global=True, cp=4, kr=D)
            k_stub = SimpleNamespace(
                KV=None,
                S={},
                c=cfg,
                g=8,
                hd=64,
                hkv=2,
                pf_ref=None,
                pos_ref=None,
                ps=256,
                q=4,
                rows_at=None,
                start_page=None,
                wait_chunk=None,
            )
            with pytest.raises(AssertionError, match="WAR overlap"):
                _request_global_shallow_body(k_stub, geo, 1, 0, 8, 0)

    @pytest.mark.parametrize("pages_per_seq", [256, 258, 4096, 4098])
    def test_global_inline_chunk_clamp_equivalence(self, pages_per_seq):
        """Single per-chunk clamp is bit-exact on all live chunks and in-bounds on dead tails."""
        cp = 4
        cp_shift = 2
        chunk_clamp_ok = bool(pages_per_seq >= cp and pages_per_seq % cp == 0)
        assert chunk_clamp_ok is (pages_per_seq % cp == 0)
        max_pg = pages_per_seq - 1
        max_ch_pg = pages_per_seq // cp - 1
        if chunk_clamp_ok:
            # Every live chunk [0, max_ch_pg] matches per-page clamp bit-for-bit.
            for v_rel in (0, 1, max_ch_pg - 1, max_ch_pg):
                ent0 = min(v_rel, max_ch_pg) << cp_shift
                for pi in range(cp):
                    assert ent0 + pi == min((v_rel << cp_shift) + pi, max_pg)
            # Dead speculative prefetch chunks (> max_ch_pg) clamp to the last valid
            # full chunk [pages_per_seq - cp, pages_per_seq - 1] (always in-bounds).
            for v_rel in (max_ch_pg + 1, max_ch_pg + 4):
                ent0 = min(v_rel, max_ch_pg) << cp_shift
                for pi in range(cp):
                    assert 0 <= ent0 + pi <= max_pg
        else:
            # When pages_per_seq is not a multiple of cp, the last partial chunk needs
            # per-page clamping, so chunk_clamp_ok stays False.
            v_edge = pages_per_seq // cp
            per_page = [min((v_edge << cp_shift) + pi, max_pg) for pi in range(cp)]
            assert per_page[-1] == max_pg and len(set(per_page)) < cp

    @pytest.mark.parametrize(
        "n_req,want_rows,even_partner",
        [
            (8, 32, 8),
            (9, 48, 10),
            (10, 48, 10),
            (11, 48, 12),
            (12, 48, 12),
            (13, 64, 14),
            (14, 64, 14),
            (15, 64, 16),
            (16, 64, 16),
        ],
    )
    def test_wave5_odd_and_even_bs_geometry_gates_and_vmem(
        self, n_req, want_rows, even_partner
    ):
        """Odd bs (9, 11, 13, 15) share static tile geometry with even partners while keeping exact n_req."""
        with (
            tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(256),
            tpu_envs.SGLANG_TPU_MK_SAL_FP8_DOT.override(2),
            tpu_envs.SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS.override(512),
        ):
            cfg = _q4_config(q=4, n_req=n_req)
            partner = _q4_config(q=4, n_req=even_partner)
            assert cfg.rows == want_rows
            assert cfg.n_req == n_req
            assert scratch_vmem_bytes(cfg) <= 63 * 2**20
            # Odd bs matches its even row-bucket partner on static ring/tile parameters
            # while retaining exact n_req so runtime attention never touches dead rows.
            assert (cfg.rows, cfg.row_tile, cfg.ring_slots, cfg.kv_ring) == (
                partner.rows,
                partner.row_tile,
                partner.ring_slots,
                partner.kv_ring,
            )
            geo_g = SimpleNamespace(is_global=True, cp=cfg.chunk_pages, kr=cfg.kv_ring)
            geo_s = SimpleNamespace(
                is_global=False, cp=cfg.swa_chunk_pages, kr=2 * cfg.swa_kv_group
            )
            k_stub = SimpleNamespace(
                c=cfg,
                R=cfg.rows,
                q=cfg.rows_per_req,
                hd=cfg.head_dim,
                hkv=cfg.kv_heads,
                g=cfg.g,
                ps=cfg.page_size,
                S={"w2": SimpleNamespace(shape=(3, 64, 4096))},
            )
            assert _use_global_shallow(k_stub, geo_g)
            assert _use_swa_4req(k_stub, geo_s)

    @pytest.mark.parametrize(
        "pages_per_seq,n_req,swa_window_table,want_fast_idx",
        [
            (1, 8, False, False),
            (1, 9, True, False),
            (2, 8, False, True),
            (3, 9, False, False),
            (4, 13, False, True),
            (12, 15, True, True),
            (4098, 16, True, True),
        ],
    )
    def test_swa_fast_idx_requires_at_least_two_even_pages(
        self, pages_per_seq, n_req, swa_window_table, want_fast_idx
    ):
        """_swa_issue_requests fast_idx must reject pages_per_seq < 2 and odd pages_per_seq."""
        with (
            tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(256),
            tpu_envs.SGLANG_TPU_MK_SAL_FP8_DOT.override(2),
            tpu_envs.SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS.override(512),
        ):
            base = _q4_config(q=4, n_req=n_req)
            c = msgspec.structs.replace(
                base,
                pages_per_seq=pages_per_seq,
                n_pages_entries=n_req * pages_per_seq,
                swa_window_table=swa_window_table,
            )
            cpt_g = c.swa_chunk_pages * c.page_size
            wn = swa_window_entries(c) if c.swa_window_table else 0
            fast_idx = bool(
                c.pages_per_seq >= 2
                and c.pages_per_seq % 2 == 0
                and c.n_pages_entries == c.n_req * c.pages_per_seq
                and (
                    (not c.swa_window_table)
                    or wn >= TABLE_ALIGN + 2 * ((c.window + cpt_g - 2) // cpt_g + 1)
                )
            )
            assert fast_idx is want_fast_idx

    @pytest.mark.parametrize("single", [False, True])
    @pytest.mark.parametrize("multi_req", [False, True])
    @pytest.mark.parametrize(
        "pages_per_seq,need_ent_clamp",
        [
            (1, False),
            (2, False),
            (3, True),
            (4, False),
            (127, False),
            (128, False),
            (4096, False),
            (4098, False),
        ],
    )
    def test_global_shallow_refill_schedule_exact_coverage_and_bounds(
        self, single, multi_req, pages_per_seq, need_ent_clamp
    ):
        """Wave 5 global-shallow refill schedule covers every chunk once with zero OOB reads."""
        cp = 4
        cp_shift = 2
        D = 32
        d_mask = D - 1
        unroll = 12
        assert unroll % 4 == 0
        n_req = 9 if multi_req else 1
        n_pages_entries = (
            max(1, n_req * pages_per_seq - 1)
            if need_ent_clamp
            else n_req * pages_per_seq
        )
        max_pg = pages_per_seq - 1
        max_ent = n_pages_entries - 1
        chunk_clamp_ok = bool(pages_per_seq >= cp and pages_per_seq % cp == 0)
        max_ch_pg = pages_per_seq // cp - 1
        max_fast = pages_per_seq // cp
        tail4_direct_ok = bool(pages_per_seq >= cp * D and not need_ent_clamp)
        fast_group = 4 if single else 2

        assert chunk_clamp_ok is (pages_per_seq >= cp and pages_per_seq % cp == 0)
        assert tail4_direct_ok is (pages_per_seq >= cp * D and not need_ent_clamp)

        n_ch_vals = (0, 1, 2, 3, 4, 5, 14, 15, 29, 31, 32, 33, 35, 48, 61, 83, 256)
        nxt_vals = (0, 1, 2, 3, 15, 32, 35, 83, 256) if multi_req else (0,)

        def _check_inline_ent(j_ent_base, nxt_ent_base, n_ch, n_pv0, t_i):
            v_r = n_pv0 + D + t_i
            if multi_req:
                in_self = v_r < n_ch
                v_rel = v_r if in_self else (v_r - n_ch)
                base_e = j_ent_base if in_self else nxt_ent_base
            else:
                v_rel = v_r
                base_e = j_ent_base
            if chunk_clamp_ok:
                ent0 = base_e + (min(v_rel, max_ch_pg) << cp_shift)
                ents = [
                    min(ent0 + pi, max_ent) if need_ent_clamp else (ent0 + pi)
                    for pi in range(cp)
                ]
            else:
                pg_base = v_rel << cp_shift
                ents = [
                    min(base_e + min(pg_base + pi, max_pg), max_ent)
                    if need_ent_clamp
                    else (base_e + min(pg_base + pi, max_pg))
                    for pi in range(cp)
                ]
            for e in ents:
                assert 0 <= e <= max_ent

        def _check_next_range(nxt_ent_base, v_nxt0, slot0, count, fast_ok, issued):
            g_shift = fast_group.bit_length() - 1
            n_blk = (count >> g_shift) if (fast_ok and fast_group > 1) else 0
            for g_idx in range(n_blk):
                sl_g = slot0 + (g_idx << g_shift)
                ent_g = (
                    nxt_ent_base
                    + (v_nxt0 << cp_shift)
                    + (g_idx << (cp_shift + g_shift))
                )
                for ck in range(fast_group):
                    sl = (sl_g + ck) & d_mask
                    for pi in range(cp):
                        e = ent_g + ck * cp + pi
                        assert nxt_ent_base <= e < nxt_ent_base + pages_per_seq
                        assert 0 <= e <= max_ent
                    issued.append(("nxt", v_nxt0 + (g_idx << g_shift) + ck, sl))
            u_rem0 = n_blk << g_shift
            for u in range(u_rem0, count):
                sl = (slot0 + u) & d_mask
                if chunk_clamp_ok:
                    ent0 = nxt_ent_base + (min(v_nxt0 + u, max_ch_pg) << cp_shift)
                    for pi in range(cp):
                        e = min(ent0 + pi, max_ent) if need_ent_clamp else (ent0 + pi)
                        assert 0 <= e <= max_ent
                else:
                    pg_base = (v_nxt0 + u) << cp_shift
                    for pi in range(cp):
                        e = (
                            min(nxt_ent_base + min(pg_base + pi, max_pg), max_ent)
                            if need_ent_clamp
                            else (nxt_ent_base + min(pg_base + pi, max_pg))
                        )
                        assert 0 <= e <= max_ent
                issued.append(("nxt", v_nxt0 + u, sl))

        # Test both an interior request (j = 0, has_nxt = True) and the last live
        # odd-bs request (j = n_req - 1, has_nxt = False -> dead padding rows never refill).
        req_cases = ((0, True), (n_req - 1, False)) if multi_req else ((0, False),)
        for j, has_nxt in req_cases:
            j_ent_base = j * pages_per_seq
            j_nxt = min(j + 1, n_req - 1) if multi_req else 0
            nxt_ent_base = j_nxt * pages_per_seq
            slot_base = (j * 7) & d_mask
            for n_ch in n_ch_vals:
                for n_ch_nxt_raw in nxt_vals if has_nxt else (0,):
                    slot_base_nxt = (slot_base + n_ch) & d_mask
                    n_pro_nxt = min(n_ch_nxt_raw, D) if (multi_req and has_nxt) else 0
                    n_early = min(n_pro_nxt, max(D - n_ch, 0)) if multi_req else 0
                    n_ref_total = (
                        max(0, min(n_ch - D + n_pro_nxt, n_ch))
                        if multi_req
                        else max(n_ch - D, 0)
                    )
                    fast_ok = (
                        (n_ch <= max_fast)
                        and (n_pro_nxt <= max_fast)
                        and (not need_ent_clamp)
                    )

                    issued = []
                    fast_hits = 0
                    partial_hits = 0

                    # 1. Early next-request prologue when n_ch < D.
                    if multi_req and n_early > 0:
                        _check_next_range(
                            nxt_ent_base, 0, slot_base_nxt, n_early, fast_ok, issued
                        )

                    # 2. Main chunk loop + tail4.
                    if n_ch >= 3:
                        k_main = (n_ch - 3) // unroll
                        n_main_end = k_main * unroll
                        k_tail4 = (n_ch - 3 - n_main_end) >> 2

                        if single:
                            k_ref_full = min(n_ref_total, n_main_end) // unroll
                            for it in range(k_ref_full):
                                n_pv0 = it * unroll
                                for t in range(unroll):
                                    _check_inline_ent(
                                        j_ent_base, nxt_ent_base, n_ch, n_pv0, t
                                    )
                                    v_r = n_pv0 + D + t
                                    sl = (slot_base + n_pv0 + t) & d_mask
                                    if multi_req and v_r >= n_ch:
                                        issued.append(("nxt", v_r - n_ch, sl))
                                    else:
                                        issued.append(("self", v_r, sl))
                            for it in range(k_ref_full, k_main):
                                n_pv0 = it * unroll
                                n_rem = max(0, min(n_ref_total - n_pv0, unroll))
                                for u in range(n_rem):
                                    _check_inline_ent(
                                        j_ent_base, nxt_ent_base, n_ch, n_pv0, u
                                    )
                                    v_r = n_pv0 + D + u
                                    sl = (slot_base + n_pv0 + u) & d_mask
                                    if multi_req and v_r >= n_ch:
                                        issued.append(("nxt", v_r - n_ch, sl))
                                    else:
                                        issued.append(("self", v_r, sl))
                            if multi_req:
                                k_tail4_ref = min(
                                    k_tail4, max(n_ref_total - n_main_end, 0) >> 2
                                )
                                for it in range(k_tail4_ref):
                                    n_pv0 = n_main_end + (it << 2)
                                    assert n_pv0 + D - n_ch >= 0
                                    if tail4_direct_ok:
                                        ent0 = nxt_ent_base + (
                                            (n_pv0 + D - n_ch) << cp_shift
                                        )
                                        for ck in range(4):
                                            for pi in range(cp):
                                                e = ent0 + ck * cp + pi
                                                assert (
                                                    nxt_ent_base
                                                    <= e
                                                    < nxt_ent_base + pages_per_seq
                                                )
                                                assert 0 <= e <= max_ent
                                    else:
                                        for ck in range(4):
                                            _check_inline_ent(
                                                j_ent_base,
                                                nxt_ent_base,
                                                n_ch,
                                                n_pv0,
                                                ck,
                                            )
                                    for ck in range(4):
                                        sl = (slot_base + n_pv0 + ck) & d_mask
                                        issued.append(
                                            ("nxt", n_pv0 + D - n_ch + ck, sl)
                                        )
                                n_ref_done = n_main_end + (k_tail4_ref << 2)
                            else:
                                n_ref_done = n_main_end
                        else:
                            for it in range(k_main):
                                n_pv0 = it * unroll
                                n_rem = max(0, min(n_ref_total - n_pv0, unroll))
                                if n_rem <= 0:
                                    continue
                                all_self = (n_pv0 + unroll + D) <= n_ch
                                all_nxt = (n_pv0 + D) >= n_ch
                                contig_fast = (
                                    (n_rem == unroll)
                                    and fast_ok
                                    and (all_self or all_nxt)
                                )
                                if contig_fast:
                                    fast_hits += 1
                                    base_e = j_ent_base if all_self else nxt_ent_base
                                    v0 = (n_pv0 + D) if all_self else (n_pv0 + D - n_ch)
                                    ent0_fast = base_e + (v0 << cp_shift)
                                    for ck in range(unroll):
                                        for pi in range(cp):
                                            e = ent0_fast + ck * cp + pi
                                            assert base_e <= e < base_e + pages_per_seq
                                            assert 0 <= e <= max_ent
                                        sl = (slot_base + n_pv0 + ck) & d_mask
                                        tag = "self" if all_self else "nxt"
                                        issued.append((tag, v0 + ck, sl))
                                else:
                                    partial_hits += 1
                                    for u in range(n_rem):
                                        _check_inline_ent(
                                            j_ent_base, nxt_ent_base, n_ch, n_pv0, u
                                        )
                                        v_r = n_pv0 + D + u
                                        sl = (slot_base + n_pv0 + u) & d_mask
                                        if multi_req and v_r >= n_ch:
                                            issued.append(("nxt", v_r - n_ch, sl))
                                        else:
                                            issued.append(("self", v_r, sl))
                            n_ref_done = n_main_end
                    else:
                        n_ref_done = 0

                    # 3. Shared hoisted tail-next prologue refill.
                    if multi_req:
                        c_nxt_lo = max(n_ref_done, n_ch - D)
                        n_tail_nxt = max(n_ref_total - c_nxt_lo, 0)
                        if n_tail_nxt > 0:
                            _check_next_range(
                                nxt_ent_base,
                                c_nxt_lo + D - n_ch,
                                (slot_base + c_nxt_lo) & d_mask,
                                n_tail_nxt,
                                fast_ok,
                                issued,
                            )

                    expected = [
                        ("self", v, (slot_base + v) & d_mask) for v in range(D, n_ch)
                    ] + [
                        ("nxt", v, (slot_base_nxt + v) & d_mask)
                        for v in range(n_pro_nxt)
                    ]
                    assert len(issued) == len(expected)
                    assert set(issued) == set(expected)
                    if multi_req and not has_nxt:
                        # Last live request: zero next-request refills on padding rows.
                        assert all(tag == "self" for tag, _, _ in issued)
                    if (
                        (not single)
                        and multi_req
                        and has_nxt
                        and pages_per_seq == 4098
                        and not need_ent_clamp
                    ):
                        if n_ch == 83 and n_ch_nxt_raw == 83:
                            assert (fast_hits, partial_hits) == (5, 1)
                        elif n_ch == 256 and n_ch_nxt_raw == 256:
                            assert (fast_hits, partial_hits) == (20, 1)

    @pytest.mark.parametrize("p_lo", [1, 255, 500, 1024, 1025, 1987, 2048])
    def test_run_cached_le2_chunk0_mask_identity(self, p_lo):
        """Shared masked chunk-0 prologue is bit-exact identity when n_ch == 2 (p_lo >= 1025)."""
        cpt_g = 1024
        n_ch = (p_lo - 1) // cpt_g + 1
        assert n_ch in (1, 2)
        col = np.arange(cpt_g, dtype=np.int32)
        live = col < p_lo
        if n_ch == 2:
            assert bool(np.all(live))
        else:
            assert int(np.sum(live)) == p_lo

    @pytest.mark.parametrize("scale", [0.1, 1.0, 8.0])
    def test_shift_exp_head_f32_lp_eliminates_bf16_denom_error(self, scale):
        """Accumulating softmax denominator lp from F32 exp2 reduces denom error vs BF16 p_b."""
        import jax.numpy as jnp

        rng = np.random.default_rng(42)
        s_h = jnp.asarray(rng.normal(scale=scale, size=(32, 256)), dtype=jnp.float32)
        neg_h = -jnp.ceil(jnp.max(s_h, axis=1, keepdims=True))
        e_f32 = jnp.concatenate([s_h[:, :128] + neg_h, s_h[:, 128:] + neg_h], axis=1)
        p_f = jnp.exp2(e_f32)
        lp_f32 = p_f[:, :128] + p_f[:, 128:]
        p_bf16 = p_f.astype(jnp.bfloat16).astype(jnp.float32)
        lp_bf16 = p_bf16[:, :128] + p_bf16[:, 128:]
        ref = jnp.sum(p_f, axis=1)
        err_f32 = float(jnp.max(jnp.abs(jnp.sum(lp_f32, axis=1) - ref)))
        err_bf16 = float(jnp.max(jnp.abs(jnp.sum(lp_bf16, axis=1) - ref)))
        assert err_f32 <= err_bf16
        assert err_f32 < 1e-4


@pytest.mark.parametrize("n_req", (*range(8, 17), 20, 22, 32))
def test_v12_11_qblock_vmem_and_feature_coexistence(n_req: int):
    """All bs=8..16 and 20/22/32 fit <=59 MiB with CQ7 + compact G=1 ring + kv_ring_fp8."""
    from sglang_tpu.megakernels.muse_megakernel.common.packing import (
        coll_fp8_mode,
        hl_compact_e8m0,
        hl_compact_pad_rows,
        hl_compact_tail_height,
        hl_compact_tail_row,
        tiled_u_fold4,
        tiled_u_fold6,
        tiled_u_stream_halves,
    )
    from sglang_tpu.megakernels.muse_megakernel.common.plan import (
        tail_p8_enabled,
        tail_p16_enabled,
    )
    from sglang_tpu.megakernels.muse_megakernel.common.scratch import (
        _alias_pads_into_w13,
    )

    with (
        tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(256),
        tpu_envs.SGLANG_TPU_MK_SAL_FP8_DOT.override(2),
        tpu_envs.SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS.override(512),
    ):
        cfg = _q4_config(q=4, n_req=n_req)
    assert scratch_vmem_bytes(cfg) <= (50 if n_req <= 16 else 59) * 2**20
    assert cfg.kv_ring_fp8
    assert coll_fp8_mode(cfg) == 0
    assert hl_compact_e8m0(cfg)
    assert _alias_pads_into_w13(cfg)
    assert cfg.ring_slots == 11
    assert cfg.stream_depth == 10
    assert cfg.early_qkvg_flush == 1
    assert cfg.dead_row_trim == 1
    assert cfg.u_live_gate is True
    assert tiled_u_fold4(cfg) == (cfg.rows == 32)
    assert tiled_u_fold6(cfg) == (cfg.rows == 48)
    assert tiled_u_stream_halves(cfg) == (cfg.rows in (32, 48, 64, 80, 96))
    assert tail_p8_enabled(cfg)
    assert tail_p16_enabled(cfg) == (cfg.rows in (64, 80, 96, 128))
    plan = dict(_scratch_plan_tiled(cfg))
    assert plan["u_rsems"].shape == (2, 8)
    if cfg.rows == 128:
        cfg_pipe_ag = msgspec.structs.replace(cfg, pipe_ag=True)
        assert dict(_scratch_plan_tiled(cfg_pipe_ag))["u_rsems"].shape == (8,)
    if cfg.rows == 80:
        assert plan["pad_u"].shape == (8, 8, 2560)
    elif cfg.rows == 96:
        assert plan["pad_u"].shape == (8, 8, 3072)
    want_tail = min(cfg.rows, -(-(4 * n_req) // 8) * 8)
    assert hl_compact_tail_row(cfg) == want_tail
    assert hl_compact_pad_rows(cfg) == max(
        cfg.rows, want_tail + hl_compact_tail_height(cfg)
    )
    assert cfg.fold_row_chunk == 0


@pytest.mark.parametrize("paired", (False, True))
@pytest.mark.parametrize("rows", (32, 48, 64))
def test_stream_fold_square_step_bit_exact(paired: bool, rows: int):
    """Streaming square-sum accumulator is bit-identical to _fold_square_sum."""
    import jax.numpy as jnp

    from sglang_tpu.megakernels.muse_megakernel.common.consts import LANE
    from sglang_tpu.megakernels.muse_megakernel.common.stream import (
        _stream_fold_square_step,
    )

    class _ArrayRef:
        def __init__(self, arr):
            self.arr = arr

        def __getitem__(self, sl):
            return self.arr[sl]

        def __setitem__(self, sl, val):
            self.arr = self.arr.at[sl].set(val)

    rng = np.random.default_rng(100 + rows + int(paired))
    shards = rng.uniform(0.5, 5.0, size=(8, rows, LANE)).astype(np.float32)
    # Inject a huge shard so any reduction-order change alters float32 rounding.
    shards[0, :, :8] = np.float32(2**24)
    shards[1:, :, :8] = np.float32(1.0)
    shards[1, :, :8] = np.float32(4.0)
    parts = [jnp.array(shards[i]) for i in range(8)]
    ref = _fold_square_sum(parts, paired=paired)

    ss_buf = _ArrayRef(jnp.zeros((rows, LANE), jnp.float32))
    s_tmp = _ArrayRef(jnp.zeros((rows, LANE), jnp.float32))
    chunk = 16
    for r0 in range(0, rows, chunk):
        sl = slice(r0, r0 + chunk)
        state = {"i": 0, "saved": []}
        for i in range(8):
            _stream_fold_square_step(
                state, parts[i][sl], ss_buf, s_tmp, sl, paired=paired
            )
    np.testing.assert_array_equal(np.asarray(ss_buf.arr), np.asarray(ref))


@pytest.mark.parametrize("n_req", (*range(8, 17), 20, 22, 24, 32))
def test_compact_e8m0_pack_unpack_and_dead_row_nan_safety(n_req: int):
    """CQ7 e8m0+INT8 pack/unpack preserves live accuracy and forces dead rows to +0.0."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl

    from sglang_tpu.megakernels.muse_megakernel.common.packing import (
        _fold_h_stream_single_pass,
        _for_hl_write_blocks,
        _pack_hl_ref_strips,
        _unpack_hl_ref,
        hl_compact_pad_rows,
        hl_compact_tail_row,
    )

    class _FakeDS:
        def __init__(self, start, size):
            self.start = int(start)
            self.size = int(size)

        def to_slice(self):
            return slice(self.start, self.start + self.size)

    class _SliceRef:
        def __init__(self, arr):
            self.arr = arr

        def _conv(self, sl):
            if isinstance(sl, tuple):
                return tuple(x.to_slice() if isinstance(x, _FakeDS) else x for x in sl)
            return sl.to_slice() if isinstance(sl, _FakeDS) else sl

        def __getitem__(self, sl):
            return self.arr[self._conv(sl)]

        def __setitem__(self, sl, val):
            self.arr = self.arr.at[self._conv(sl)].set(val)

        @property
        def at(self):
            parent = self

            class _At:
                def __getitem__(self, d):
                    return _SliceRef(parent.arr[d])

            return _At()

    def _eager_fori(lo, hi, body_fn, init_val):
        val = init_val
        for idx in range(int(lo), int(hi)):
            val = body_fn(idx, val)
        return val

    with (
        tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(256),
        tpu_envs.SGLANG_TPU_MK_SAL_FP8_DOT.override(2),
        tpu_envs.SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS.override(512),
    ):
        cfg = _q4_config(q=4, n_req=n_req)
    R = cfg.rows
    n_live = 4 * n_req
    pad_rows = hl_compact_pad_rows(cfg)
    tail_row = hl_compact_tail_row(cfg)
    rng = np.random.default_rng(700 + n_req)
    x_np = rng.standard_normal((R, cfg.hidden_local)).astype(np.float32)
    if n_live < R:
        x_np[n_live:] = np.nan
    x_in = jnp.array(x_np)

    # Pre-fill with 0xFFFFFFFF to simulate stale bits in aliased w13 slots.
    dst = _SliceRef(jnp.full((pad_rows, cfg.hidden_local // 4), 0xFFFFFFFF, jnp.uint32))
    with (
        patch.object(pl, "ds", _FakeDS),
        patch.object(pl, "multiple_of", lambda x, m: x),
        patch.object(jax.lax, "fori_loop", _eager_fori),
    ):
        _for_hl_write_blocks(
            tail_row,
            lambda r0, m_b: _pack_hl_ref_strips(
                dst,
                lambda rs_s: x_in[rs_s.start : rs_s.start + rs_s.size],
                r0,
                m_b,
                cfg,
                n_live=n_live,
                hw_pack=False,
            ),
        )
        full = np.asarray(_unpack_hl_ref(dst, None, cfg))
        tiled = np.concatenate(
            [
                np.asarray(_unpack_hl_ref(dst, _FakeDS(r0, 16), cfg))
                for r0 in range(0, R, 16)
            ],
            axis=0,
        )
        np.testing.assert_array_equal(full, tiled)
        if cfg.fold_row_chunk > 0:
            rc = cfg.fold_row_chunk
            chunked = np.concatenate(
                [
                    np.asarray(_unpack_hl_ref(dst, _FakeDS(r0, rc), cfg))
                    for r0 in range(0, R, rc)
                ],
                axis=0,
            )
            np.testing.assert_array_equal(full, chunked)
        assert np.all(np.isfinite(full))
        rel_l2 = np.linalg.norm(full[:n_live] - x_np[:n_live]) / np.linalg.norm(
            x_np[:n_live]
        )
        assert rel_l2 < 2.5e-2
        if n_live < R:
            np.testing.assert_array_equal(full[n_live:], np.zeros_like(full[n_live:]))

        # Verify _fold_h_stream_single_pass matches explicit unpack + residual update.
        pad8 = _SliceRef(jnp.stack([dst.arr] * 8, axis=0))
        h_init = jnp.array(rng.standard_normal((16, cfg.hidden)).astype(np.float32))
        smr = jnp.array(rng.standard_normal((4, cfg.hidden)).astype(np.float32))
        s_scale = jnp.array(rng.uniform(0.1, 2.0, size=(16, 1)).astype(np.float32))
        h_sp = _SliceRef(h_init)
        r_sp = _fold_h_stream_single_pass(
            pad8, h_sp, _FakeDS(0, 16), s_scale, _SliceRef(smr), 0, 1, 2, cfg
        )
        h_ref = np.array(h_init)
        for d in range(8):
            sl = slice(d * cfg.hidden_local, (d + 1) * cfg.hidden_local)
            y_d = full[:16] * np.asarray(s_scale) * np.asarray(smr[2:3, sl])
            y_bf = np.asarray(jnp.array(y_d, jnp.bfloat16).astype(jnp.float32))
            h_ref[:, sl] = (
                np.asarray(smr[0:1, sl]) * h_ref[:, sl]
                + np.asarray(smr[1:2, sl]) * y_bf
            )
        np.testing.assert_allclose(np.asarray(h_sp.arr), h_ref, rtol=1e-6, atol=1e-6)
        assert np.all(np.isfinite(np.asarray(r_sp)))


@pytest.mark.parametrize("n_req", (8, 9, 12, 13, 16, 20, 22, 32))
def test_compact_e8m0_pallas_tpu_lowering(n_req: int):
    """CQ7 hw_pack=True (pltpu.pack_elementwise) and unpack lower cleanly to TPU7x MLIR."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.megakernels.muse_megakernel.common.packing import (
        _for_hl_write_blocks,
        _pack_hl_ref_strips,
        _unpack_hl_ref,
        hl_compact_pad_rows,
        hl_compact_tail_row,
    )

    with (
        tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(256),
        tpu_envs.SGLANG_TPU_MK_SAL_FP8_DOT.override(2),
        tpu_envs.SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS.override(512),
    ):
        cfg = _q4_config(q=4, n_req=n_req)
    R = cfg.rows
    pad_rows = hl_compact_pad_rows(cfg)
    tail_row = hl_compact_tail_row(cfg)

    with _mock_tpu7x():

        def _cq7_kern(x_ref, nlive_ref, pad_ref, out_ref):
            nl = nlive_ref[0]
            _for_hl_write_blocks(
                tail_row,
                lambda r0, m_b: _pack_hl_ref_strips(
                    pad_ref,
                    lambda rs_s: x_ref[rs_s],
                    r0,
                    m_b,
                    cfg,
                    n_live=nl,
                    hw_pack=True,
                ),
            )
            out_ref[...] = _unpack_hl_ref(pad_ref, None, cfg)

        f_cq7 = jax.jit(
            pl.pallas_call(
                _cq7_kern,
                out_shape=[
                    jax.ShapeDtypeStruct((pad_rows, cfg.hidden_local // 4), jnp.uint32),
                    jax.ShapeDtypeStruct((R, cfg.hidden_local), jnp.float32),
                ],
                in_specs=[
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.SMEM),
                ],
                out_specs=[
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                ],
            )
        )
        exp = jax.export.export(f_cq7, platforms=("tpu",))(
            jax.ShapeDtypeStruct((R, cfg.hidden_local), jnp.float32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
        )
        assert "tpu_custom_call" in exp.mlir_module()


@pytest.mark.parametrize("n_req", range(8, 17))
def test_u_live_gate_chip_perm_owner_bijection(n_req: int):
    """Chip-interleaved Y ownership is a bijection and gives every chip a live even core."""
    import jax.numpy as jnp

    from sglang_tpu.megakernels.muse_megakernel.common.packing import (
        tiled_y_chip_perm,
        y_block_of_rank,
        y_rank_of_block,
    )

    with (
        tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(256),
        tpu_envs.SGLANG_TPU_MK_SAL_FP8_DOT.override(2),
        tpu_envs.SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS.override(512),
    ):
        cfg = _q4_config(q=4, n_req=n_req)
    perm = tiled_y_chip_perm(cfg)
    for r in range(8):
        b = y_block_of_rank(r, perm)
        assert y_rank_of_block(b, perm) == r
        b_j = int(y_block_of_rank(jnp.int32(r), perm))
        assert b_j == b
        assert int(y_rank_of_block(jnp.int32(b_j), perm)) == r
    n_live = 4 * n_req
    live_ranks = [
        r for r in range(8) if y_block_of_rank(r, perm) * cfg.rows_per_dev < n_live
    ]
    assert len(live_ranks) == -(-n_live // cfg.rows_per_dev)
    if perm:
        for ch in range(4):
            assert (2 * ch) in live_ranks


@pytest.mark.parametrize("n_req", (*range(8, 17), 20, 22, 32, 64))
def test_compact_g1_ring_layout_and_vmem(n_req: int):
    """Compact half-height G=1 ring packs T=44 into 11 slots for R <= 128 and falls back for R=256."""
    from sglang_tpu.megakernels.muse_megakernel.common.plan import (
        _compact_g1_ring,
        ring_slot_shape,
    )

    with (
        tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(256),
        tpu_envs.SGLANG_TPU_MK_SAL_FP8_DOT.override(2),
        tpu_envs.SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS.override(512),
    ):
        cfg = _q4_config(q=4, n_req=n_req)
    tiles = dense_tiles(cfg)
    if cfg.rows <= 128:
        assert _compact_g1_ring(cfg)
        assert ring_slot_shape(cfg) == (256, 1152)
        assert len(tiles) == 44
        assert cfg.ring_slots == 11
        assert cfg.stream_depth == 10
        assert fold_fits(cfg)
        assert scratch_vmem_bytes(cfg) <= (50 if cfg.rows <= 64 else 59) * 2**20
        wunpool = [t for t in tiles if t[0] == "wunpool"]
        wrouter = [t for t in tiles if t[0] == "wrouter"]
        assert len(wunpool) == 4
        assert all((t[3], t[4]) == (1024, 1024) for t in wunpool)
        assert len(wrouter) == 8
        assert all((t[3], t[4]) == (1024, 256) for t in wrouter)
    else:
        assert not _compact_g1_ring(cfg)
        assert ring_slot_shape(cfg) == (512, 1152)
        assert len(tiles) == 30


@pytest.mark.parametrize("use_pair_tn", [False, True])
@pytest.mark.parametrize("multi_req", [False, True])
@pytest.mark.parametrize(
    "pages_per_seq,max_position,need_ent_clamp,want_direct",
    [
        (4098, 1048576, False, True),
        (4096, 1048576, False, True),
        (4098, 1048576, True, False),
        (4098, 1049088, False, False),
        (128, 32768, False, True),
        (128, 32769, False, False),
        (127, 32768, False, False),
        (4, 4096, False, False),
    ],
)
def test_global_shallow_g15_u6_nfull_tn_and_direct_refill(
    use_pair_tn: bool,
    multi_req: bool,
    pages_per_seq: int,
    max_position: int,
    need_ent_clamp: bool,
    want_direct: bool,
):
    """Production G15 u6 + n_full + d2 + positive-trip TN helpers match an independent oracle."""
    import jax
    import jax.numpy as jnp

    from sglang_tpu.megakernels.muse_megakernel.decode.tp.attn import (
        _GLOBAL_U6_BMAP6,
        _GLOBAL_U6_UNROLL,
        _global_refill_bounds_flags,
        _global_refill_page_entries,
        _global_refill_totals,
        _global_tail_next_plan,
        _global_tn_page_step,
        _global_u6_chunk_plan,
        _pos_while_count,
        _pos_while_step,
    )

    cp = 4
    cp_shift = 2
    cpt_g = 1024
    cpt_shift = 10
    D = 32
    d_mask = D - 1
    pg_ring_mask = D * cp - 1
    u_main = _GLOBAL_U6_UNROLL
    bmap6 = _GLOBAL_U6_BMAP6
    assert u_main == 6
    assert len(bmap6) == u_main + 2

    n_req = 13 if multi_req else 1
    n_pages_entries = (
        max(1, n_req * pages_per_seq - 1) if need_ent_clamp else n_req * pages_per_seq
    )
    max_pg = pages_per_seq - 1
    max_ch_pg = pages_per_seq // cp - 1
    max_ent = n_pages_entries - 1

    got_need_clamp, chunk_clamp_ok, direct_refill_ok = _global_refill_bounds_flags(
        pages_per_seq,
        n_pages_entries,
        n_req,
        max_position,
        cp,
        cpt_g,
        D,
    )
    assert got_need_clamp is need_ent_clamp
    assert direct_refill_ok is (want_direct and multi_req)

    # Check production _GLOBAL_U6_BMAP6 WAR safety: banks (0,1) are read at t=0,1
    # before written at t=4,5, and exit chunks (6,7) return cleanly to (0,1).
    bank_owner = {0: 0, 1: 1}
    for t in range(4):
        assert bmap6[2 + t] not in bank_owner
        bank_owner[bmap6[2 + t]] = 2 + t
        assert bank_owner.pop(bmap6[t]) == t
    for t in (4, 5):
        assert bmap6[2 + t] not in bank_owner
        bank_owner[bmap6[2 + t]] = 2 + t
    for t in (4, 5):
        assert bank_owner.pop(bmap6[t]) == t
    assert bank_owner == {0: 6, 1: 7}

    # Execute the exact production helper pipeline under JAX so any change to loop
    # guards, positive-trip while_loops, entry clamping, or TN indexing fails here.
    # Collect events into pure JAX buffers (zero per-page host callback sync) and
    # also verify _pos_while_count directly on positive trip counts.
    max_u6_out = 264  # >= 256 chunks for 262k context + 32-chunk prologue
    max_tn_out = D * cp  # 128 pages max in one D-chunk prologue

    @jax.jit
    def _run_prod_schedule(p_lo, n_ch, n_pro_nxt, slot_base, j_ent_base, nxt_ent_base):
        slot_base_nxt = jnp.bitwise_and(slot_base + n_ch, d_mask)
        n_early, n_ref_total = _global_refill_totals(
            n_ch,
            n_pro_nxt,
            D,
            multi_req=multi_req,
            single_kv_ref=False,
        )
        nxt_ent_off = (
            nxt_ent_base - jax.lax.shift_left(n_ch, cp_shift)
            if multi_req
            else jnp.int32(0)
        )
        n_full, k_main, n_main_end = _global_u6_chunk_plan(
            n_ch, p_lo, cpt_shift, u_main
        )
        z_u6 = jnp.zeros((max_u6_out, 7), jnp.int32)
        z_tn = jnp.zeros((max_tn_out, 3), jnp.int32)

        def _run_ge2():
            def _run_u6():
                def _u6_body(n_pv0, carry):
                    steps, min_e, max_e, buf, cnt = carry
                    rem = n_ref_total - n_pv0
                    v_base_pg = (
                        jax.lax.shift_left(n_pv0 + D, cp_shift)
                        if direct_refill_ok
                        else None
                    )
                    for ck in range(u_main):
                        v_r = n_pv0 + D + ck
                        sl_r = jnp.bitwise_and(slot_base + n_pv0 + ck, d_mask)
                        ents = _global_refill_page_entries(
                            v_r,
                            n_ch,
                            j_ent_base,
                            nxt_ent_base,
                            nxt_ent_off,
                            cp,
                            cp_shift,
                            max_pg,
                            max_ch_pg,
                            max_ent,
                            multi_req=multi_req,
                            direct_refill_ok=direct_refill_ok,
                            chunk_clamp_ok=chunk_clamp_ok,
                            need_ent_clamp=need_ent_clamp,
                            v_base_pg=v_base_pg,
                            t_i=ck,
                        )
                        ents_arr = jnp.stack(ents)
                        min_e = jnp.minimum(min_e, jnp.min(ents_arr))
                        max_e = jnp.maximum(max_e, jnp.max(ents_arr))
                        row = jnp.array(
                            [
                                v_r,
                                sl_r,
                                (v_r < n_ch).astype(jnp.int32),
                                ents[0],
                                ents[1],
                                ents[2],
                                ents[3],
                            ],
                            dtype=jnp.int32,
                        )
                        emit = rem > ck
                        buf = jnp.where(emit, buf.at[cnt].set(row), buf)
                        cnt = jnp.where(emit, cnt + 1, cnt)
                    return (steps + 1, min_e, max_e, buf, cnt)

                return _pos_while_step(
                    n_main_end,
                    u_main,
                    _u6_body,
                    (
                        jnp.int32(0),
                        jnp.int32(max_ent),
                        jnp.int32(0),
                        z_u6,
                        jnp.int32(0),
                    ),
                )

            u6_trips, min_e, max_e, u6_buf, u6_cnt = jax.lax.cond(
                k_main > 0,
                _run_u6,
                lambda: (jnp.int32(0), jnp.int32(0), jnp.int32(0), z_u6, jnp.int32(0)),
            )
            return (
                u6_trips,
                min_e,
                max_e,
                u6_buf,
                u6_cnt,
                jnp.minimum(n_ref_total, n_main_end),
            )

        u6_trips, min_e, max_e, u6_buf, u6_cnt, n_ref_done = jax.lax.cond(
            n_ch >= 2,
            _run_ge2,
            lambda: (
                jnp.int32(0),
                jnp.int32(0),
                jnp.int32(0),
                z_u6,
                jnp.int32(0),
                jnp.int32(0),
            ),
        )

        if multi_req:
            n_tail_nxt, v_nxt0_tail, slot0_tail = _global_tail_next_plan(
                n_ch,
                n_ref_done,
                n_ref_total,
                n_pro_nxt,
                slot_base,
                slot_base_nxt,
                D,
                single_kv_ref=False,
            )

            def _run_tn():
                slot0_pg = jax.lax.shift_left(slot0_tail, cp_shift)
                v_nxt0_pg = jax.lax.shift_left(v_nxt0_tail, cp_shift)
                ent0_pg = nxt_ent_base + v_nxt0_pg
                if use_pair_tn:
                    n_pairs = jax.lax.shift_left(n_tail_nxt, cp_shift - 1)

                    def _do_pair(pair_idx, carry):
                        buf, cnt = carry
                        p0 = jax.lax.shift_left(pair_idx, 1)
                        (pg0, pg1), sl, (e0, e1) = _global_tn_page_step(
                            slot0_pg,
                            ent0_pg,
                            v_nxt0_pg,
                            nxt_ent_base,
                            p0,
                            pg_ring_mask,
                            cp_shift,
                            max_pg,
                            max_ent,
                            direct_refill_ok=direct_refill_ok,
                            need_ent_clamp=need_ent_clamp,
                            pair=True,
                        )
                        buf = buf.at[cnt].set(jnp.array([pg0, sl, e0], jnp.int32))
                        buf = buf.at[cnt + 1].set(jnp.array([pg1, sl, e1], jnp.int32))
                        return (buf, cnt + 2)

                    return _pos_while_step(n_pairs, 1, _do_pair, (z_tn, jnp.int32(0)))
                n_pages = jax.lax.shift_left(n_tail_nxt, cp_shift)

                def _do_page(p_idx, carry):
                    buf, cnt = carry
                    (pg_slot,), sl, (ent,) = _global_tn_page_step(
                        slot0_pg,
                        ent0_pg,
                        v_nxt0_pg,
                        nxt_ent_base,
                        p_idx,
                        pg_ring_mask,
                        cp_shift,
                        max_pg,
                        max_ent,
                        direct_refill_ok=direct_refill_ok,
                        need_ent_clamp=need_ent_clamp,
                        pair=False,
                    )
                    buf = buf.at[cnt].set(jnp.array([pg_slot, sl, ent], jnp.int32))
                    return (buf, cnt + 1)

                return _pos_while_step(n_pages, 1, _do_page, (z_tn, jnp.int32(0)))

            tn_buf, tn_cnt = jax.lax.cond(
                n_tail_nxt > 0, _run_tn, lambda: (z_tn, jnp.int32(0))
            )
        else:
            n_tail_nxt = jnp.int32(0)
            v_nxt0_tail = jnp.int32(0)
            slot0_tail = jnp.int32(0)
            tn_buf, tn_cnt = z_tn, jnp.int32(0)

        return (
            n_early,
            n_full,
            k_main,
            n_main_end,
            u6_trips,
            min_e,
            max_e,
            n_tail_nxt,
            v_nxt0_tail,
            slot0_tail,
            u6_cnt,
            tn_cnt,
            u6_buf,
            tn_buf,
        )

    # Also exercise production _pos_while_count directly on boundary positive trip counts.
    pos_seen: list[int] = []

    @jax.jit
    def _check_pos_count(n_iters):
        _pos_while_count(
            n_iters,
            lambda i: jax.debug.callback(
                lambda x: pos_seen.append(int(x)), i, ordered=True
            ),
        )

    for n_it in (1, 2, 4, 8):
        pos_seen.clear()
        _check_pos_count(jnp.int32(n_it))
        # Host callbacks run asynchronously on TPU; flush them before reading.
        jax.effects_barrier()
        assert pos_seen == list(range(n_it))

    def _oracle_entries(base_e: int, v_rel: int) -> tuple[int, ...]:
        """Independent reference page-entry oracle (per-page clamped)."""
        return tuple(
            min(base_e + min(v_rel * cp + pi, max_pg), max_ent) for pi in range(cp)
        )

    # Exact p_lo boundary values capped to what this table can represent.
    max_p_lo = min(max_position, (pages_per_seq // cp) * cpt_g)
    raw_p_los = (
        0,
        512,
        1024,
        1025,
        2048,
        2049,
        8192,
        32767,
        32768,
        32769,
        35000,
        84992,
        85000,
        150000,
        262144,
    )
    p_lo_vals = tuple(p for p in raw_p_los if p <= max_p_lo)
    nxt_ch_vals = (
        tuple(c for c in (0, 1, 15, 32, 84) if c <= (pages_per_seq // cp))
        if multi_req
        else (0,)
    )
    # Test interior (j=0, has_nxt=True), partially-live last request (j=n_req-2,
    # distinct j_nxt=n_req-1, zero next count), and bucket-end request (j=n_req-1).
    req_cases = (
        ((0, True), (n_req - 2, False), (n_req - 1, False))
        if multi_req
        else ((0, False),)
    )

    for j, has_nxt in req_cases:
        j_ent_base = j * pages_per_seq
        j_nxt = min(j + 1, n_req - 1) if multi_req else 0
        nxt_ent_base = j_nxt * pages_per_seq
        for slot_base in (0, 31):
            for p_lo in p_lo_vals:
                n_ch = (p_lo + cpt_g - 1) // cpt_g if p_lo > 0 else 0
                slot_base_nxt = (slot_base + n_ch) % D
                for n_ch_nxt_raw in nxt_ch_vals if has_nxt else (0,):
                    n_pro_nxt = min(n_ch_nxt_raw, D) if (multi_req and has_nxt) else 0
                    (
                        n_early,
                        n_full,
                        k_main,
                        n_main_end,
                        u6_trips,
                        min_e,
                        max_e,
                        n_tail_nxt,
                        v_nxt0_tail,
                        slot0_tail,
                        u6_cnt,
                        tn_cnt,
                        u6_buf,
                        tn_buf,
                    ) = _run_prod_schedule(
                        jnp.int32(p_lo),
                        jnp.int32(n_ch),
                        jnp.int32(n_pro_nxt),
                        jnp.int32(slot_base),
                        jnp.int32(j_ent_base),
                        jnp.int32(nxt_ent_base),
                    )
                    (
                        n_early,
                        n_full,
                        k_main,
                        n_main_end,
                        u6_trips,
                        min_e,
                        max_e,
                        n_tail_nxt,
                        v_nxt0_tail,
                        slot0_tail,
                        u6_cnt,
                        tn_cnt,
                    ) = (
                        int(n_early),
                        int(n_full),
                        int(k_main),
                        int(n_main_end),
                        int(u6_trips),
                        int(min_e),
                        int(max_e),
                        int(n_tail_nxt),
                        int(v_nxt0_tail),
                        int(slot0_tail),
                        int(u6_cnt),
                        int(tn_cnt),
                    )
                    u6_events = np.asarray(u6_buf[:u6_cnt]).tolist()
                    tn_page_events = np.asarray(tn_buf[:tn_cnt]).tolist()

                    assert n_early == 0
                    assert n_full * cpt_g <= p_lo
                    if p_lo > 0 and p_lo % cpt_g == 0:
                        assert n_full == n_ch
                    if n_ch >= 2:
                        assert u6_trips == k_main
                        if k_main > 0:
                            assert (n_main_end + 2) * cpt_g <= p_lo
                        n_d2 = (n_ch - 2) - n_main_end
                        assert 0 <= n_d2 <= 6
                        if p_lo == 32767:
                            assert (k_main, n_d2) == (4, 6)
                        elif p_lo == 32768:
                            assert (k_main, n_d2) == (5, 0)
                        elif p_lo == 32769:
                            assert (k_main, n_d2) == (5, 1)
                    else:
                        assert u6_trips == 0

                    # Every unconditional SMEM page-table read inside u6 must be in-bounds.
                    assert 0 <= min_e and max_e <= max_ent

                    # Collect actual production refill events (u6 inline + TN page loop).
                    issued = []
                    for v_r, sl_r, is_self, *ents in u6_events:
                        tag = "self" if is_self else "nxt"
                        v_rel = v_r if is_self else (v_r - n_ch)
                        issued.append((tag, v_rel, sl_r, tuple(ents)))

                    assert len(tn_page_events) == n_tail_nxt * cp
                    for u in range(n_tail_nxt):
                        sl_u = (slot0_tail + u) % D
                        ents_u = []
                        for pi in range(cp):
                            pg_slot, sl, ent = tn_page_events[u * cp + pi]
                            assert 0 <= ent <= max_ent
                            assert (pg_slot, sl) == (sl_u * cp + pi, sl_u)
                            ents_u.append(ent)
                        issued.append(("nxt", v_nxt0_tail + u, sl_u, tuple(ents_u)))

                    # Independent reference oracle: self chunks [D, n_ch) then next
                    # request prologue [0, n_pro_nxt), with exact ring slot & entries.
                    want_self = [
                        ("self", v, (slot_base + v) % D, _oracle_entries(j_ent_base, v))
                        for v in range(D, n_ch)
                    ]
                    want_nxt = [
                        (
                            "nxt",
                            v,
                            (slot_base_nxt + v) % D,
                            _oracle_entries(nxt_ent_base, v),
                        )
                        for v in range(n_pro_nxt)
                    ]
                    assert issued == want_self + want_nxt
                    if multi_req and not has_nxt:
                        assert n_tail_nxt == 0
                        assert all(ev[0] == "self" for ev in issued)


@pytest.mark.parametrize("n_req", range(8, 17))
@pytest.mark.parametrize(
    "allow_quad,allow_pair",
    [(True, True), (False, True), (False, False)],
)
def test_swa_ring_stride_and_odd_bs_partitioning(
    n_req: int, allow_quad: bool, allow_pair: bool
):
    """Production SWA stride W=5 and _run_swa_4req_schedule handle partial/odd batches and slot wrap."""
    import jax
    import jax.numpy as jnp

    from sglang_tpu.megakernels.muse_megakernel.decode.tp.attn import (
        _run_swa_4req_schedule,
        _swa_ring_stride,
        _use_swa_4req,
    )

    with (
        tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(256),
        tpu_envs.SGLANG_TPU_MK_SAL_FP8_DOT.override(2),
        tpu_envs.SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS.override(512),
    ):
        cfg = _q4_config(q=4, n_req=n_req)
        geo_s = SimpleNamespace(
            is_global=False,
            cp=cfg.swa_chunk_pages,
            kr=2 * cfg.swa_kv_group,
        )
        k_stub = SimpleNamespace(
            c=cfg,
            R=cfg.rows,
            q=cfg.rows_per_req,
            hd=cfg.head_dim,
            hkv=cfg.kv_heads,
            g=cfg.g,
            ps=cfg.page_size,
            S={"w2": SimpleNamespace(shape=(3, 64, 4096))},
        )
        assert _use_swa_4req(k_stub, geo_s)
        W = _swa_ring_stride(k_stub, geo_s)
        assert W == 5
        kr = geo_s.kr
        pre_g = kr // W
        assert pre_g == 12
        assert pre_g * W <= kr

    # Exercise production _run_swa_4req_schedule across full, partial, empty, and odd
    # live counts plus quad/pair fallback modes, verifying exact coverage, zero OOB
    # prefetch (zero next count past n_req_live), and non-overlapping 64-slot ring wrap.
    live_counts = sorted(
        {
            v
            for v in (0, 1, 2, 3, 4, 5, 7, 9, 11, 12, 13, 14, 15, n_req - 1, n_req)
            if 0 <= v <= n_req
        }
    )
    issues: list[tuple[int, int]] = []
    ops: list[tuple[str, int]] = []

    def _rec_issue(a, b):
        issues.append((int(a), int(b)))

    def _rec_quad(j):
        ops.append(("quad", int(j)))

    def _rec_pair(j):
        ops.append(("pair", int(j)))

    def _rec_single(idx):
        ops.append(("single", int(idx)))

    @jax.jit
    def _run_sched(n_live_arg):
        def _issue(lo, hi):
            jax.debug.callback(_rec_issue, lo, hi, ordered=True)

        def _quad(j_even):
            if allow_quad:
                jax.debug.callback(_rec_quad, j_even, ordered=True)
            return jnp.bool_(allow_quad)

        def _pair(j_even):
            if allow_pair:
                jax.debug.callback(_rec_pair, j_even, ordered=True)
            return jnp.bool_(allow_pair)

        def _single(j):
            jax.debug.callback(_rec_single, j, ordered=True)

        _run_swa_4req_schedule(
            n_req,
            n_live_arg,
            pre_g,
            issue_fn=_issue,
            quad_fn=_quad,
            pair_fn=_pair,
            single_fn=_single,
        )

    for n_req_live in live_counts:
        issues.clear()
        ops.clear()
        _run_sched(jnp.int32(n_req_live))
        # Host callbacks run asynchronously on TPU; flush them before reading.
        jax.effects_barrier()

        # Initial prologue covers [0, min(n_req_live, pre_g)); mid-loop issues extend it.
        init_hi = min(n_req_live, pre_g)
        prefetched = list(range(init_hi))
        for lo, hi in issues:
            assert 0 <= lo < hi <= n_req_live
            assert lo == len(prefetched)
            prefetched.extend(range(lo, hi))
        assert prefetched == list(range(n_req_live))
        if n_req <= pre_g or n_req_live <= pre_g:
            # Zero mid-loop prefetch (and zero next count when partially live <= pre_g).
            assert issues == []
        else:
            # For n_req_live > 12 (e.g. 13..16), mid-loop prefetch wraps past slot 64.
            assert len(issues) == 1
            assert issues[0] == (pre_g, n_req_live)

        # Verify every live request is processed once in order with valid odd-tail
        # partitioning, and verify active ring slots never collide across wrap-around.
        computed = []
        cur_pre = init_hi
        issue_idx = 0
        for kind, j0 in ops:
            if issue_idx < len(issues) and cur_pre - j0 <= pre_g - 4:
                lo, hi = issues[issue_idx]
                assert lo == cur_pre
                cur_pre = hi
                issue_idx += 1
                # Every live prefetched request in [j0, cur_pre) must own W disjoint
                # ring slots modulo kr=64 even after j*W wraps past 64.
                active_slots = [
                    (jj * W + loc) % kr for jj in range(j0, cur_pre) for loc in range(W)
                ]
                assert len(active_slots) == len(set(active_slots))
            if kind == "quad":
                assert j0 % 2 == 0 and j0 + 3 <= n_req_live
                step = min(4, n_req_live - j0)
                computed.extend(range(j0, j0 + step))
            elif kind == "pair":
                assert j0 % 2 == 0 and j0 + 2 <= n_req_live
                computed.extend(range(j0, j0 + 2))
            else:
                assert kind == "single"
                computed.append(j0)
            assert computed[-1] < cur_pre
        assert computed == list(range(n_req_live))
        if allow_quad and n_req_live % 4 == 3:
            # Odd remainder 3 uses masked 4-req quad on the final 3 live requests.
            assert ops[-1] == ("quad", n_req_live - 3)
        elif allow_quad and n_req_live % 4 == 1:
            # Odd remainder 1 uses single-request tail on the final live request.
            assert ops[-1] == ("single", n_req_live - 1)
        elif allow_quad and allow_pair and n_req_live % 4 == 2:
            assert ops[-1] == ("pair", n_req_live - 2)


@pytest.mark.parametrize(
    ("compiled_n_req", "runtime_n_live"),
    [
        (8, 28),
        (9, 28),
        (9, 32),
        (12, 40),
        (13, 36),
        (13, 44),
        (15, 52),
        (16, 40),
        (16, 52),
        (20, 60),
        (22, 60),
        (22, 84),
        (32, 60),
        (32, 100),
    ],
)
def test_compact_hl_e8m0_runtime_partial_batch_masks_dead_rows(
    compiled_n_req: int, runtime_n_live: int
):
    """Runtime n_live < coll_row_limit zeroes dead e8m0 scales even with NaN/poison bits."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl

    from sglang_tpu.megakernels.muse_megakernel.common.packing import (
        _for_hl_write_blocks,
        _pack_hl_ref_strips,
        _unpack_hl_ref,
        hl_compact_pad_rows,
        hl_compact_tail_row,
        tiled_y_chip_perm,
        y_block_of_rank,
    )

    class _FakeDS:
        def __init__(self, start, size):
            self.start = int(start)
            self.size = int(size)

        def to_slice(self):
            return slice(self.start, self.start + self.size)

    class _SliceRef:
        def __init__(self, arr):
            self.arr = arr

        def _conv(self, sl):
            if isinstance(sl, tuple):
                return tuple(x.to_slice() if isinstance(x, _FakeDS) else x for x in sl)
            return sl.to_slice() if isinstance(sl, _FakeDS) else sl

        def __getitem__(self, sl):
            return self.arr[self._conv(sl)]

        def __setitem__(self, sl, val):
            self.arr = self.arr.at[self._conv(sl)].set(val)

    def _eager_fori(lo, hi, body_fn, init_val):
        val = init_val
        for idx in range(int(lo), int(hi)):
            val = body_fn(idx, val)
        return val

    with (
        tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(256),
        tpu_envs.SGLANG_TPU_MK_SAL_FP8_DOT.override(2),
        tpu_envs.SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS.override(512),
    ):
        cfg = _q4_config(q=4, n_req=compiled_n_req)
    R = cfg.rows
    pad_rows = hl_compact_pad_rows(cfg)
    tail_row = hl_compact_tail_row(cfg)
    assert runtime_n_live < R
    assert runtime_n_live <= tail_row

    rng = np.random.default_rng(1000 * compiled_n_req + runtime_n_live)
    x_np = rng.standard_normal((R, cfg.hidden_local)).astype(np.float32)
    x_np[runtime_n_live:] = np.nan
    x_in = jnp.array(x_np)
    # Poison full buffer with 0xFFFFFFFF to simulate stale VMEM in aliased w13 slots.
    dst = _SliceRef(jnp.full((pad_rows, cfg.hidden_local // 4), 0xFFFFFFFF, jnp.uint32))
    nl = jnp.int32(runtime_n_live)
    with (
        patch.object(pl, "ds", _FakeDS),
        patch.object(pl, "multiple_of", lambda x, m: x),
        patch.object(jax.lax, "fori_loop", _eager_fori),
    ):
        _for_hl_write_blocks(
            tail_row,
            lambda r0, m_b: _pack_hl_ref_strips(
                dst,
                lambda rs_s: x_in[rs_s.start : rs_s.start + rs_s.size],
                r0,
                m_b,
                cfg,
                n_live=nl,
                hw_pack=False,
            ),
        )
        unpacked = np.asarray(_unpack_hl_ref(dst, None, cfg))
    assert np.all(np.isfinite(unpacked))
    np.testing.assert_array_equal(
        unpacked[runtime_n_live:], np.zeros_like(unpacked[runtime_n_live:])
    )
    rel_err = np.linalg.norm(
        unpacked[:runtime_n_live] - x_np[:runtime_n_live]
    ) / np.linalg.norm(x_np[:runtime_n_live])
    assert rel_err < 2.5e-2

    # Chip-interleaved live-rank gating stays exact under runtime n_live < R.
    perm = tiled_y_chip_perm(cfg)
    live_ranks = [
        r
        for r in range(8)
        if y_block_of_rank(r, perm) * cfg.rows_per_dev < runtime_n_live
    ]
    assert len(live_ranks) == -(-runtime_n_live // cfg.rows_per_dev)


@pytest.mark.parametrize(
    "nrows,K,N,chunk_words,split_out,use_scales",
    [
        (16, 1024, 1024, 64, False, False),
        (16, 512, 1024, 128, True, False),
        (16, 1024, 2048, 64, True, True),
        (32, 512, 1024, 128, True, True),
    ],
)
def test_fp8_dot_roll_n_loop_bit_exact(nrows, K, N, chunk_words, split_out, use_scales):
    """Rolling only the outer N-tile loop of _fp8_dot is bit-identical to unrolled."""
    from unittest.mock import patch

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.megakernels.muse_megakernel.common.dots import _fp8_dot

    class _FakeDS:
        def __init__(self, start, size):
            self.start = start
            self.size = size

    class _Ref:
        def __init__(self, arr):
            self.arr = arr
            self.dtype = arr.dtype
            self.shape = arr.shape

        def _read_dim(self, idx, axis, arr):
            if isinstance(idx, _FakeDS):
                return jax.lax.dynamic_slice_in_dim(arr, idx.start, idx.size, axis=axis)
            return None

        def __getitem__(self, key):
            if not isinstance(key, tuple):
                key = (key,)
            out = self.arr
            # Apply static slices/ints first only after dynamic slices keep axes aligned.
            dyn_axes = [(ax, k) for ax, k in enumerate(key) if isinstance(k, _FakeDS)]
            for ax, k in dyn_axes:
                out = jax.lax.dynamic_slice_in_dim(out, k.start, k.size, axis=ax)
            static_key = tuple(
                slice(None) if isinstance(k, _FakeDS) else k for k in key
            )
            return out[static_key]

        def __setitem__(self, key, val):
            if not isinstance(key, tuple):
                key = (key,)
            assert len(key) == 2 and key[0] == slice(None)
            c_idx = key[1]
            if isinstance(c_idx, _FakeDS):
                self.arr = jax.lax.dynamic_update_slice(self.arr, val, (0, c_idx.start))
            else:
                self.arr = self.arr.at[key].set(val)

    def _fake_bitcast(x, dtype):
        assert dtype == jnp.float8_e4m3fn
        kw, n = x.shape
        raw = jnp.stack(
            [
                ((x >> jnp.uint32(8 * b)) & jnp.uint32(0xFF)).astype(jnp.uint8)
                for b in range(4)
            ],
            axis=1,
        ).reshape(kw * 4, n)
        return jax.lax.bitcast_convert_type(raw, jnp.float8_e4m3fn)

    rng = np.random.default_rng(700 + nrows + K + N + int(split_out) + int(use_scales))
    x_bf16 = jnp.array(rng.standard_normal((nrows, K)).astype(np.float32)).astype(
        jnp.bfloat16
    )
    w_f8 = jnp.array(rng.standard_normal((K, N)).astype(np.float32)).astype(
        jnp.float8_e4m3fn
    )
    w_u8 = jax.lax.bitcast_convert_type(w_f8, jnp.uint8).reshape(K // 4, 4, N)
    w_u32 = (
        w_u8[:, 0, :].astype(jnp.uint32)
        | (w_u8[:, 1, :].astype(jnp.uint32) << jnp.uint32(8))
        | (w_u8[:, 2, :].astype(jnp.uint32) << jnp.uint32(16))
        | (w_u8[:, 3, :].astype(jnp.uint32) << jnp.uint32(24))
    )
    w_ref = _Ref(w_u32)

    # Emulate unstrided S13 bf16[1, 2, 8, N] where row 0 holds scales and rows 1..7 hold garbage.
    s_grid = rng.standard_normal((1, 2, 8, N)).astype(np.float32)
    s_grid[0, 0, 1:, :] = 999.0  # poison rows 1..7 to catch any wrong-row unpack
    s_ref = _Ref(jnp.array(s_grid).astype(jnp.bfloat16))
    scale_full = s_ref.arr[0, 0, 0:1, :].astype(jnp.float32)

    def scale_slice_fn(n0, tn):
        return s_ref[0, 0, :, pl.ds(n0, tn)].astype(jnp.float32)[0:1, :]

    def lhs_chunk_fn(c_w, cw_w, out_fp8):
        k0 = c_w * 8
        kw_e = cw_w * 8
        chunk = x_bf16[:, k0 : k0 + kw_e]
        return chunk.astype(jnp.float8_e4m3fn) if out_fp8 else chunk

    prequant_sc = (
        jnp.array(rng.uniform(0.5, 2.0, (nrows, 1)).astype(np.float32))
        if use_scales
        else None
    )
    post_scale = (
        jnp.array(rng.uniform(0.5, 2.0, (nrows, 1)).astype(np.float32))
        if use_scales
        else None
    )

    def _eager_fori(lo, hi, body_fn, init_val):
        val = init_val
        for idx in range(int(lo), int(hi)):
            val = body_fn(jnp.int32(idx), val)
        return val

    def _run(roll_n_loop):
        if split_out:
            out_ref = (
                _Ref(jnp.zeros((nrows, N // 2), jnp.bfloat16)),
                _Ref(jnp.zeros((nrows, N // 2), jnp.bfloat16)),
            )
        else:
            out_ref = _Ref(jnp.zeros((nrows, N), jnp.float32))
        with (
            patch.object(pl, "ds", _FakeDS),
            patch.object(pl, "multiple_of", lambda v, m: v),
            patch.object(pltpu, "bitcast", _fake_bitcast),
            patch.object(jax.lax, "fori_loop", _eager_fori),
        ):
            _fp8_dot(
                None,
                w_ref,
                scale_slice_fn if roll_n_loop else scale_full,
                K,
                N,
                chunk_words,
                fp8_lhs=False,
                lhs_chunk_fn=lhs_chunk_fn,
                prequant_sc=prequant_sc,
                out_stage_ref=out_ref,
                post_scale=post_scale,
                nrows=nrows,
                roll_n_loop=roll_n_loop,
            )
        if split_out:
            return np.concatenate(
                [np.asarray(out_ref[0].arr), np.asarray(out_ref[1].arr)], axis=1
            )
        return np.asarray(out_ref.arr)

    ref_out = _run(False)
    rolled_out = _run(True)
    np.testing.assert_array_equal(rolled_out, ref_out)


@pytest.mark.parametrize(
    "layout,g_pair,nrows",
    [
        ("bf16_3d", 0, 4),
        ("bf16_3d", 3, 8),
        ("bf16_3d", 7, 16),
        ("bf16_2d", 0, 4),
        ("bf16_2d", 5, 8),
        ("u32_packed", 2, 4),
        ("u32_packed", 6, 16),
    ],
)
def test_load_qblock_scale_pair_disjoint_2row_bit_exact(layout, g_pair, nrows):
    """Disjoint 2-row _load_qblock_scale_pair matches _qblock_scale_row bit-for-bit."""
    from unittest.mock import patch

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl

    from sglang_tpu.megakernels.muse_megakernel.common.dots import (
        _load_qblock_scale_pair,
        _qblock_scale_row,
    )

    class _FakeDS:
        def __init__(self, start, size):
            self.start = start
            self.size = size

    class _Ref:
        def __init__(self, arr):
            self.arr = arr
            self.dtype = arr.dtype
            self.shape = arr.shape
            self.ndim = arr.ndim

        def __getitem__(self, key):
            if not isinstance(key, tuple):
                key = (key,)
            out = self.arr
            for ax, k in enumerate(key):
                if isinstance(k, _FakeDS):
                    out = jax.lax.dynamic_slice_in_dim(out, k.start, k.size, axis=ax)
            static_key = tuple(
                slice(None) if isinstance(k, _FakeDS) else k for k in key
            )
            return out[static_key]

    rng = np.random.default_rng(900 + g_pair + nrows)
    n_cols = 1024
    raw_bf16 = jnp.array(rng.standard_normal((16, n_cols)).astype(np.float32)).astype(
        jnp.bfloat16
    )
    if layout == "bf16_3d":
        slab = _Ref(raw_bf16.reshape(2, 8, n_cols))
    elif layout == "bf16_2d":
        slab = _Ref(raw_bf16)
    else:
        u16 = jax.lax.bitcast_convert_type(raw_bf16, jnp.uint16).astype(jnp.uint32)
        packed = u16[0::2] | (u16[1::2] << jnp.uint32(16))
        slab = _Ref(packed)

    n0, tn = 256, 512
    with patch.object(pl, "ds", _FakeDS):
        s0, s1 = _load_qblock_scale_pair(slab, g_pair, n0, tn, nrows)
        r0, blk = _qblock_scale_row(slab, 2 * g_pair, n0, tn, None)
        r1, _ = _qblock_scale_row(slab, 2 * g_pair + 1, n0, tn, blk)

    if layout == "u32_packed" and nrows <= 8:
        np.testing.assert_array_equal(
            np.asarray(s0), np.broadcast_to(np.asarray(r0), (nrows, tn))
        )
        np.testing.assert_array_equal(
            np.asarray(s1), np.broadcast_to(np.asarray(r1), (nrows, tn))
        )
    else:
        np.testing.assert_array_equal(np.asarray(s0), np.asarray(r0))
        np.testing.assert_array_equal(np.asarray(s1), np.asarray(r1))


@pytest.mark.parametrize("y_quant", [0, 1])
def test_w2_8row_and_stage_f32_pack_bit_exact(y_quant):
    """8-row stacked W2 + pack and f32-staged W2 + pack match _fp4_qblock_w2_tiles bit-for-bit."""
    from unittest.mock import patch

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.megakernels.muse_megakernel.common.dots import (
        _fp4_qblock_w2_stage_f32,
        _fp4_qblock_w2_tiles,
        _fp4_qblock_w2_tiles_8row,
    )
    from sglang_tpu.megakernels.muse_megakernel.common.packing import (
        _pack_y_staged_f32,
        _pack_y_tiles,
        _pack_y_tiles_8row,
    )

    class _FakeDS:
        def __init__(self, start, size):
            self.start = start
            self.size = size

    class _Ref:
        def __init__(self, arr):
            self.arr = arr
            self.dtype = arr.dtype
            self.shape = arr.shape
            self.ndim = arr.ndim

        def __getitem__(self, key):
            if not isinstance(key, tuple):
                key = (key,)
            out = self.arr
            for ax, k in enumerate(key):
                if isinstance(k, _FakeDS):
                    out = jax.lax.dynamic_slice_in_dim(out, k.start, k.size, axis=ax)
            static_key = tuple(
                slice(None) if isinstance(k, _FakeDS) else k for k in key
            )
            return out[static_key]

        def __setitem__(self, key, val):
            if not isinstance(key, tuple):
                key = (key,)
            starts = []
            for k in key:
                if isinstance(k, _FakeDS):
                    starts.append(k.start)
                elif isinstance(k, slice) and k == slice(None):
                    starts.append(0)
                else:
                    raise NotImplementedError(key)
            self.arr = jax.lax.dynamic_update_slice(self.arr, val, tuple(starts))

    def _fake_fp4_bitcast(x, dtype):
        assert dtype == jnp.float4_e2m1fn
        kw, n = x.shape
        nibbles = jnp.stack(
            [
                ((x >> jnp.uint32(4 * b)) & jnp.uint32(0xF)).astype(jnp.uint8)
                for b in range(8)
            ],
            axis=1,
        ).reshape(kw * 8, n)
        # Map 4-bit E2M1 codes to exact float values via lookup table.
        lut = jnp.array(
            [
                0.0,
                0.5,
                1.0,
                1.5,
                2.0,
                3.0,
                4.0,
                6.0,
                -0.0,
                -0.5,
                -1.0,
                -1.5,
                -2.0,
                -3.0,
                -4.0,
                -6.0,
            ],
            dtype=jnp.float32,
        )
        return lut[nibbles].astype(jnp.float8_e4m3fn)

    def _fake_pack_elementwise(xs, *, packed_dtype):
        assert packed_dtype == jnp.int8 and len(xs) == 4
        b0, b1, b2, b3 = (
            x.astype(jnp.int8).view(jnp.uint8).astype(jnp.uint32) for x in xs
        )
        return (
            b0 | (b1 << jnp.uint32(8)) | (b2 << jnp.uint32(16)) | (b3 << jnp.uint32(24))
        )

    He, Il, block = 4096, 512, 256
    rng = np.random.default_rng(1000 + y_quant)
    h0 = rng.standard_normal((4, block)).astype(np.float32)
    h1 = rng.standard_normal((4, block)).astype(np.float32)
    # Zero row 2 to exercise the amax == 0 guard.
    h0[2] = 0.0
    h1[2] = 0.0
    hs = [jnp.array(h0).astype(jnp.bfloat16), jnp.array(h1).astype(jnp.bfloat16)]
    w2_u32 = jnp.array(rng.integers(0, 2**32, size=(Il // 8, He), dtype=np.uint32))
    s2_bf16 = jnp.array(
        rng.uniform(0.1, 2.0, size=(1, 8, He)).astype(np.float32)
    ).astype(jnp.bfloat16)
    cfg = SimpleNamespace(y_quant=y_quant, expert_hidden=He)

    with (
        patch.object(pl, "ds", _FakeDS),
        patch.object(pltpu, "bitcast", _fake_fp4_bitcast),
        patch.object(pltpu, "pack_elementwise", _fake_pack_elementwise),
    ):
        tiles_ref, amax_ref = _fp4_qblock_w2_tiles(
            hs, _Ref(w2_u32), _Ref(s2_bf16), He, Il, block, compute_amax=bool(y_quant)
        )
        yp_ref = _pack_y_tiles(tiles_ref, amax_ref, cfg)

        y01, y23, amax_8r = _fp4_qblock_w2_tiles_8row(
            hs, _Ref(w2_u32), _Ref(s2_bf16), He, Il, block, compute_amax=bool(y_quant)
        )
        yp_8r = _pack_y_tiles_8row(y01, y23, He, amax_8r, cfg)

        b01 = _Ref(jnp.zeros((8, He // 4), jnp.float32))
        b23 = _Ref(jnp.zeros((8, He // 4), jnp.float32))
        amax_st = _fp4_qblock_w2_stage_f32(
            hs,
            _Ref(w2_u32),
            _Ref(s2_bf16),
            b01,
            b23,
            He,
            Il,
            block,
            compute_amax=bool(y_quant),
        )
        yp_st = _pack_y_staged_f32(b01, b23, He, amax_st, cfg)

    if y_quant:
        np.testing.assert_array_equal(np.asarray(amax_8r), np.asarray(amax_ref))
        np.testing.assert_array_equal(np.asarray(amax_st), np.asarray(amax_ref))
    np.testing.assert_array_equal(np.asarray(yp_8r), np.asarray(yp_ref))
    np.testing.assert_array_equal(np.asarray(yp_st), np.asarray(yp_ref))


@pytest.mark.parametrize("nrows", [4, 8, 16])
@pytest.mark.parametrize("fuse_gu", [False, True])
@pytest.mark.parametrize("split_gather", [False, True])
def test_fp4_qblock_w13_packed_fuse_gu_split_gather_bit_exact(
    nrows: int, fuse_gu: bool, split_gather: bool
):
    """Fused gate+up and split-block gather match the baseline packed W13 bit-for-bit."""
    from unittest.mock import patch

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.megakernels.muse_megakernel.common.dots import (
        _fp4_qblock_w13_packed,
    )

    class _FakeDS:
        def __init__(self, start, size):
            self.start = start
            self.size = size

    class _Ref:
        def __init__(self, arr):
            self.arr = arr
            self.dtype = arr.dtype
            self.shape = arr.shape
            self.ndim = arr.ndim

        def __getitem__(self, key):
            if not isinstance(key, tuple):
                key = (key,)
            out = self.arr
            for ax, k in enumerate(key):
                if isinstance(k, _FakeDS):
                    out = jax.lax.dynamic_slice_in_dim(out, k.start, k.size, axis=ax)
            static_key = tuple(
                slice(None) if isinstance(k, _FakeDS) else k for k in key
            )
            return out[static_key]

    def _fake_fp4_bitcast(x, dtype):
        assert dtype == jnp.float4_e2m1fn
        kw, n = x.shape
        nibbles = jnp.stack(
            [
                ((x >> jnp.uint32(4 * b)) & jnp.uint32(0xF)).astype(jnp.uint8)
                for b in range(8)
            ],
            axis=1,
        ).reshape(kw * 8, n)
        lut = jnp.array(
            [
                0.0,
                0.5,
                1.0,
                1.5,
                2.0,
                3.0,
                4.0,
                6.0,
                -0.0,
                -0.5,
                -1.0,
                -1.5,
                -2.0,
                -3.0,
                -4.0,
                -6.0,
            ],
            dtype=jnp.float32,
        )
        return lut[nibbles].astype(jnp.float8_e4m3fn)

    He, Il, block = 4096, 512, 256
    rng = np.random.default_rng(2000 + nrows)
    x_lo_bf16 = jnp.array(
        rng.standard_normal((nrows, He // 2)).astype(np.float32)
    ).astype(jnp.bfloat16)
    x_hi_bf16 = jnp.array(
        rng.standard_normal((nrows, He // 2)).astype(np.float32)
    ).astype(jnp.bfloat16)
    x_u32 = jax.lax.bitcast_convert_type(x_lo_bf16, jnp.uint16).astype(jnp.uint32) | (
        jax.lax.bitcast_convert_type(x_hi_bf16, jnp.uint16).astype(jnp.uint32)
        << jnp.uint32(16)
    )
    w13_u32 = jnp.array(rng.integers(0, 2**32, size=(He // 8, 2 * Il), dtype=np.uint32))
    raw_bf16 = jnp.array(
        rng.uniform(0.1, 2.0, size=(He // block, 2 * Il)).astype(np.float32)
    ).astype(jnp.bfloat16)
    u16 = jax.lax.bitcast_convert_type(raw_bf16, jnp.uint16).astype(jnp.uint32)
    s13_packed = u16[0::2] | (u16[1::2] << jnp.uint32(16))

    def _gather_u32(u0, width):
        return x_u32[:, u0 : u0 + width]

    with (
        patch.object(pl, "ds", _FakeDS),
        patch.object(pltpu, "bitcast", _fake_fp4_bitcast),
    ):
        ref_hs = _fp4_qblock_w13_packed(
            _gather_u32,
            _Ref(w13_u32),
            _Ref(s13_packed),
            He,
            Il,
            block,
            nrows,
            fuse_gu=False,
            split_gather=False,
        )
        got_hs = _fp4_qblock_w13_packed(
            _gather_u32,
            _Ref(w13_u32),
            _Ref(s13_packed),
            He,
            Il,
            block,
            nrows,
            fuse_gu=fuse_gu,
            split_gather=split_gather,
        )

    assert len(got_hs) == len(ref_hs)
    for got, ref in zip(got_hs, ref_hs):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))


@pytest.mark.parametrize("y_quant", [0, 1])
def test_fp4_qblock_ffn_staged_y_stage_refs_and_strip8_pack_bit_exact(y_quant: int):
    """Two-half f32 staging + 2x8-row pack matches single-ref staged FFN bit-for-bit."""
    from unittest.mock import patch

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.megakernels.muse_megakernel.common.dots import (
        _fp4_qblock_ffn_staged,
    )
    from sglang_tpu.megakernels.muse_megakernel.common.packing import _pack_y_staged

    class _FakeDS:
        def __init__(self, start, size):
            self.start = start
            self.size = size

    class _Ref:
        def __init__(self, arr):
            self.arr = arr
            self.dtype = arr.dtype
            self.shape = arr.shape
            self.ndim = arr.ndim

        def __getitem__(self, key):
            if not isinstance(key, tuple):
                key = (key,)
            out = self.arr
            for ax, k in enumerate(key):
                if isinstance(k, _FakeDS):
                    out = jax.lax.dynamic_slice_in_dim(out, k.start, k.size, axis=ax)
            static_key = tuple(
                slice(None) if isinstance(k, _FakeDS) else k for k in key
            )
            return out[static_key]

        def __setitem__(self, key, val):
            if not isinstance(key, tuple):
                key = (key,)
            starts = []
            for k in key:
                if isinstance(k, _FakeDS):
                    starts.append(k.start)
                elif isinstance(k, slice) and k == slice(None):
                    starts.append(0)
                else:
                    raise NotImplementedError(key)
            self.arr = jax.lax.dynamic_update_slice(self.arr, val, tuple(starts))

    def _fake_fp4_bitcast(x, dtype):
        assert dtype == jnp.float4_e2m1fn
        kw, n = x.shape
        nibbles = jnp.stack(
            [
                ((x >> jnp.uint32(4 * b)) & jnp.uint32(0xF)).astype(jnp.uint8)
                for b in range(8)
            ],
            axis=1,
        ).reshape(kw * 8, n)
        lut = jnp.array(
            [
                0.0,
                0.5,
                1.0,
                1.5,
                2.0,
                3.0,
                4.0,
                6.0,
                -0.0,
                -0.5,
                -1.0,
                -1.5,
                -2.0,
                -3.0,
                -4.0,
                -6.0,
            ],
            dtype=jnp.float32,
        )
        return lut[nibbles].astype(jnp.float8_e4m3fn)

    def _fake_pack_elementwise(xs, *, packed_dtype):
        assert packed_dtype == jnp.int8 and len(xs) == 4
        b0, b1, b2, b3 = (
            x.astype(jnp.int8).view(jnp.uint8).astype(jnp.uint32) for x in xs
        )
        return (
            b0 | (b1 << jnp.uint32(8)) | (b2 << jnp.uint32(16)) | (b3 << jnp.uint32(24))
        )

    nrows, He, Il, block = 16, 4096, 512, 256
    rng = np.random.default_rng(3000 + y_quant)
    x_bf16 = jnp.array(rng.standard_normal((nrows, He)).astype(np.float32)).astype(
        jnp.bfloat16
    )
    w13_u32 = jnp.array(rng.integers(0, 2**32, size=(He // 8, 2 * Il), dtype=np.uint32))
    w2_u32 = jnp.array(rng.integers(0, 2**32, size=(Il // 8, He), dtype=np.uint32))
    s13_bf16 = jnp.array(
        rng.uniform(0.1, 2.0, size=(2, 8, 2 * Il)).astype(np.float32)
    ).astype(jnp.bfloat16)
    s2_bf16 = jnp.array(
        rng.uniform(0.1, 2.0, size=(1, 8, He)).astype(np.float32)
    ).astype(jnp.bfloat16)
    cfg = SimpleNamespace(y_quant=y_quant, expert_hidden=He)

    with (
        patch.object(pl, "ds", _FakeDS),
        patch.object(pltpu, "bitcast", _fake_fp4_bitcast),
        patch.object(pltpu, "pack_elementwise", _fake_pack_elementwise),
    ):
        lhs_lo_ref = _Ref(x_bf16[:, : He // 2])
        lhs_hi_ref = _Ref(x_bf16[:, He // 2 :])
        h_ref0 = _Ref(jnp.zeros((nrows, Il), jnp.bfloat16))
        amax_ref = _fp4_qblock_ffn_staged(
            (lhs_lo_ref, lhs_hi_ref, h_ref0),
            _Ref(w13_u32),
            _Ref(s13_bf16),
            _Ref(w2_u32),
            _Ref(s2_bf16),
            nrows,
            He,
            Il,
            block,
            compute_amax=bool(y_quant),
        )
        yp_ref = _pack_y_staged(
            (lhs_lo_ref, lhs_hi_ref), 0, nrows, He, cfg, amax=amax_ref
        )

        lhs_lo_in = _Ref(x_bf16[:, : He // 2])
        lhs_hi_in = _Ref(x_bf16[:, He // 2 :])
        lhs_in = (
            lhs_lo_in,
            lhs_hi_in,
            _Ref(jnp.zeros((nrows, Il), jnp.bfloat16)),
        )
        y_lo_f32 = _Ref(jnp.zeros((nrows, He // 2), jnp.float32))
        y_hi_f32 = _Ref(jnp.zeros((nrows, He // 2), jnp.float32))
        amax_halves = _fp4_qblock_ffn_staged(
            lhs_in,
            _Ref(w13_u32),
            _Ref(s13_bf16),
            _Ref(w2_u32),
            _Ref(s2_bf16),
            nrows,
            He,
            Il,
            block,
            compute_amax=bool(y_quant),
            y_stage_refs=(y_lo_f32, y_hi_f32),
        )
        yp_halves = jnp.concatenate(
            [
                _pack_y_staged(
                    (lhs_lo_in, lhs_hi_in),
                    s_off,
                    8,
                    He,
                    cfg,
                    amax=(
                        amax_halves[s_off : s_off + 8]
                        if amax_halves is not None
                        else None
                    ),
                )
                for s_off in (0, 8)
            ],
            axis=0,
        )

    if y_quant:
        np.testing.assert_array_equal(np.asarray(amax_halves), np.asarray(amax_ref))
    np.testing.assert_array_equal(np.asarray(yp_halves), np.asarray(yp_ref))


@pytest.mark.parametrize("vec_route", [False, True])
@pytest.mark.parametrize("name", ["uniq", "ex_cnt", "ex_off", "perm", "blk_end"])
def test_make_fast_rget_matches_2d_route_s(vec_route: bool, name: str):
    """1D-indexed SMEM route_s reader matches 2D divmod k.rget across all tables."""
    import jax.numpy as jnp

    from sglang_tpu.megakernels.muse_megakernel.decode.tp.tiled_moe import (
        _make_fast_rget,
    )

    NBR = 2
    LANE = 128
    n_rows = 3 * NBR + 4
    route_s = jnp.arange(n_rows * LANE, dtype=jnp.int32).reshape(n_rows, LANE)
    table_row0 = {"uniq": 0, "ex_cnt": NBR, "ex_off": 2 * NBR, "perm": 3 * NBR}

    def _ref_rget(tab: str, i: int):
        if tab in table_row0:
            return route_s[table_row0[tab] + (i // LANE), i % LANE]
        return jnp.int32(9000 + i)

    k_stub = SimpleNamespace(
        c=SimpleNamespace(vec_route=vec_route),
        S={"route_s": route_s},
        NBR=NBR,
        rget=_ref_rget,
    )
    fast_rget = _make_fast_rget(k_stub)
    indices = [0, 1, 127, 128, 255] if name != "blk_end" else [0, 3, 7]
    for idx in indices:
        assert int(fast_rget(name, idx)) == int(_ref_rget(name, idx))


@pytest.mark.parametrize("y_quant", [0, 1])
@pytest.mark.parametrize("zero_row", [False, True])
def test_fp4_qblock_w2_stage_f32_8row_and_pack_pair_bit_exact(
    y_quant: int, zero_row: bool
):
    """8-row f32 W2 staging + paired pack matches in-VREG 8-row W2 tiles bit-for-bit."""
    from unittest.mock import patch

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.megakernels.muse_megakernel.common.dots import (
        _fp4_qblock_w2_stage_f32_8row,
        _fp4_qblock_w2_tiles,
    )
    from sglang_tpu.megakernels.muse_megakernel.common.packing import (
        _pack_y_staged_f32_pair,
        _pack_y_tiles,
    )

    class _FakeDS:
        def __init__(self, start, size):
            self.start = int(start)
            self.size = int(size)

    class _Ref:
        def __init__(self, arr):
            self.arr = arr
            self.dtype = arr.dtype
            self.shape = arr.shape
            self.ndim = arr.ndim

        def __getitem__(self, key):
            if not isinstance(key, tuple):
                key = (key,)
            out = self.arr
            for ax, k in enumerate(key):
                if isinstance(k, _FakeDS):
                    out = jax.lax.dynamic_slice_in_dim(out, k.start, k.size, axis=ax)
            static_key = tuple(
                slice(None) if isinstance(k, _FakeDS) else k for k in key
            )
            return out[static_key]

        def __setitem__(self, key, val):
            if not isinstance(key, tuple):
                key = (key,)
            starts = []
            for k in key:
                if isinstance(k, _FakeDS):
                    starts.append(k.start)
                elif isinstance(k, slice) and k == slice(None):
                    starts.append(0)
                else:
                    raise NotImplementedError(key)
            self.arr = jax.lax.dynamic_update_slice(self.arr, val, tuple(starts))

    def _fake_fp4_bitcast(x, dtype):
        assert dtype == jnp.float4_e2m1fn
        kw, n = x.shape
        nibbles = jnp.stack(
            [
                ((x >> jnp.uint32(4 * b)) & jnp.uint32(0xF)).astype(jnp.uint8)
                for b in range(8)
            ],
            axis=1,
        ).reshape(kw * 8, n)
        lut = jnp.array(
            [
                0.0,
                0.5,
                1.0,
                1.5,
                2.0,
                3.0,
                4.0,
                6.0,
                -0.0,
                -0.5,
                -1.0,
                -1.5,
                -2.0,
                -3.0,
                -4.0,
                -6.0,
            ],
            dtype=jnp.float32,
        )
        return lut[nibbles].astype(jnp.float8_e4m3fn)

    def _fake_pack_elementwise(xs, *, packed_dtype):
        assert packed_dtype == jnp.int8 and len(xs) == 4
        b0, b1, b2, b3 = (
            x.astype(jnp.int8).view(jnp.uint8).astype(jnp.uint32) for x in xs
        )
        return (
            b0 | (b1 << jnp.uint32(8)) | (b2 << jnp.uint32(16)) | (b3 << jnp.uint32(24))
        )

    He, Il, block = 4096, 512, 256
    rng = np.random.default_rng(4100 + 2 * y_quant + int(zero_row))
    h_np = rng.standard_normal((8, Il)).astype(np.float32)
    if zero_row:
        h_np[0, :] = 0.0
        h_np[5, :] = 0.0
    h_bf16 = jnp.array(h_np).astype(jnp.bfloat16)
    h_tiles = [h_bf16[:, c0 : c0 + block] for c0 in range(0, Il, block)]
    w2_u32 = jnp.array(rng.integers(0, 2**32, size=(Il // 8, He), dtype=np.uint32))
    s2_bf16 = jnp.array(
        rng.uniform(0.1, 2.0, size=(1, 8, He)).astype(np.float32)
    ).astype(jnp.bfloat16)
    cfg = SimpleNamespace(y_quant=y_quant, expert_hidden=He)

    with (
        patch.object(pl, "ds", _FakeDS),
        patch.object(pltpu, "bitcast", _fake_fp4_bitcast),
        patch.object(pltpu, "pack_elementwise", _fake_pack_elementwise),
    ):
        tiles_ref, amax_ref = _fp4_qblock_w2_tiles(
            h_tiles,
            _Ref(w2_u32),
            _Ref(s2_bf16),
            He,
            Il,
            block,
            compute_amax=bool(y_quant),
        )
        yp_ref = _pack_y_tiles(tiles_ref, amax_ref, cfg)

        stage_refs = [_Ref(jnp.zeros((8, He // 4), jnp.float32)) for _ in range(4)]
        amax_got = _fp4_qblock_w2_stage_f32_8row(
            h_tiles,
            _Ref(w2_u32),
            _Ref(s2_bf16),
            stage_refs,
            He,
            Il,
            block,
            compute_amax=bool(y_quant),
        )
        yp_got = _pack_y_staged_f32_pair(stage_refs, He, amax_got, cfg)

    if y_quant:
        np.testing.assert_array_equal(np.asarray(amax_got), np.asarray(amax_ref))
    np.testing.assert_array_equal(np.asarray(yp_got), np.asarray(yp_ref))


@pytest.mark.parametrize("y_quant", [0, 1])
@pytest.mark.parametrize("nrows", [4, 8, 16])
def test_fp4_qblock_ffn_return_tiles_matches_dense_pack_bit_exact(
    y_quant: int, nrows: int
):
    """_fp4_qblock_ffn(return_tiles=True, compute_amax=...) + _pack_y_tiles matches dense _pack_y."""
    from unittest.mock import patch

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.megakernels.muse_megakernel.common.dots import _fp4_qblock_ffn
    from sglang_tpu.megakernels.muse_megakernel.common.packing import (
        _pack_y,
        _pack_y_tiles,
    )

    class _FakeDS:
        def __init__(self, start, size):
            self.start = int(start)
            self.size = int(size)

    class _Ref:
        def __init__(self, arr):
            self.arr = arr
            self.dtype = arr.dtype
            self.shape = arr.shape
            self.ndim = arr.ndim

        def __getitem__(self, key):
            if not isinstance(key, tuple):
                key = (key,)
            out = self.arr
            for ax, k in enumerate(key):
                if isinstance(k, _FakeDS):
                    out = jax.lax.dynamic_slice_in_dim(out, k.start, k.size, axis=ax)
            static_key = tuple(
                slice(None) if isinstance(k, _FakeDS) else k for k in key
            )
            return out[static_key]

    def _fake_fp4_bitcast(x, dtype):
        assert dtype == jnp.float4_e2m1fn
        kw, n = x.shape
        nibbles = jnp.stack(
            [
                ((x >> jnp.uint32(4 * b)) & jnp.uint32(0xF)).astype(jnp.uint8)
                for b in range(8)
            ],
            axis=1,
        ).reshape(kw * 8, n)
        lut = jnp.array(
            [
                0.0,
                0.5,
                1.0,
                1.5,
                2.0,
                3.0,
                4.0,
                6.0,
                -0.0,
                -0.5,
                -1.0,
                -1.5,
                -2.0,
                -3.0,
                -4.0,
                -6.0,
            ],
            dtype=jnp.float32,
        )
        return lut[nibbles].astype(jnp.float8_e4m3fn)

    def _fake_pack_elementwise(xs, *, packed_dtype):
        assert packed_dtype == jnp.int8 and len(xs) == 4
        b0, b1, b2, b3 = (
            x.astype(jnp.int8).view(jnp.uint8).astype(jnp.uint32) for x in xs
        )
        return (
            b0 | (b1 << jnp.uint32(8)) | (b2 << jnp.uint32(16)) | (b3 << jnp.uint32(24))
        )

    He, Il, block = 4096, 512, 256
    rng = np.random.default_rng(4200 + 10 * nrows + y_quant)
    x_np = rng.standard_normal((nrows, He)).astype(np.float32)
    x_np[0, :] = 0.0  # verify zero-row amax/clamp safety
    x_bf16 = jnp.array(x_np).astype(jnp.bfloat16)
    w13_u32 = jnp.array(rng.integers(0, 2**32, size=(He // 8, 2 * Il), dtype=np.uint32))
    w2_u32 = jnp.array(rng.integers(0, 2**32, size=(Il // 8, He), dtype=np.uint32))
    s13_bf16 = jnp.array(
        rng.uniform(0.1, 2.0, size=(2, 8, 2 * Il)).astype(np.float32)
    ).astype(jnp.bfloat16)
    s2_bf16 = jnp.array(
        rng.uniform(0.1, 2.0, size=(1, 8, He)).astype(np.float32)
    ).astype(jnp.bfloat16)
    cfg = SimpleNamespace(y_quant=y_quant, expert_hidden=He)

    with (
        patch.object(pl, "ds", _FakeDS),
        patch.object(pltpu, "bitcast", _fake_fp4_bitcast),
        patch.object(pltpu, "pack_elementwise", _fake_pack_elementwise),
    ):
        y_dense = _fp4_qblock_ffn(
            x_bf16,
            _Ref(w13_u32),
            _Ref(s13_bf16),
            _Ref(w2_u32),
            _Ref(s2_bf16),
            He,
            Il,
            block,
        )
        yp_ref = _pack_y(y_dense, cfg)

        y_tiles, y_amax = _fp4_qblock_ffn(
            x_bf16,
            _Ref(w13_u32),
            _Ref(s13_bf16),
            _Ref(w2_u32),
            _Ref(s2_bf16),
            He,
            Il,
            block,
            return_tiles=True,
            compute_amax=bool(y_quant),
        )
        yp_got = _pack_y_tiles(y_tiles, y_amax, cfg)

    np.testing.assert_array_equal(np.asarray(yp_got), np.asarray(yp_ref))


@pytest.mark.parametrize(
    ("rc", "n_rows", "fold_2x", "bf16_coll", "row_off"),
    [
        (4, 2, True, True, 0),
        (4, 2, True, True, 2),
        (4, 4, False, True, 0),
        (4, 4, True, True, 0),
        (4, 4, False, False, 0),
        (6, 4, True, True, 0),
        (6, 2, True, True, 4),
        (6, 6, False, True, 0),
        (6, 6, False, False, 0),
        (8, 4, True, True, 0),
        (8, 4, True, True, 4),
        (8, 8, False, True, 0),
        (8, 8, False, False, 0),
    ],
)
def test_build_combine_w_mat_strided_roll_bit_exact_and_nan_safe(
    rc: int, n_rows: int, fold_2x: bool, bf16_coll: bool, row_off: int
):
    """Strided-roll _build_combine_w_mat matches reference diagonal bit-for-bit with NaN tails."""
    from unittest.mock import patch

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.megakernels.muse_megakernel.common.packing import (
        _build_combine_w_mat,
        _mxu_combine_group8_pack_u,
        tiled_u_fold4,
    )

    class _FakeDS:
        def __init__(self, start, size):
            self.start = int(start)
            self.size = int(size)

        def to_slice(self):
            return slice(self.start, self.start + self.size)

    class _SliceRef:
        def __init__(self, arr):
            self.arr = arr

        def _conv(self, sl):
            if isinstance(sl, tuple):
                return tuple(x.to_slice() if isinstance(x, _FakeDS) else x for x in sl)
            return sl.to_slice() if isinstance(sl, _FakeDS) else sl

        def __getitem__(self, sl):
            return self.arr[self._conv(sl)]

        def __setitem__(self, sl, val):
            self.arr = self.arr.at[self._conv(sl)].set(val)

    def _cpu_roll(x, shift, axis, *, stride=None, stride_axis=None):
        if stride is None:
            return jnp.roll(x, int(shift), axis=axis)
        assert axis == 1 and stride_axis == 0
        return jnp.concatenate(
            [
                jnp.roll(x[r : r + 1], int(shift) + r * int(stride), axis=1)
                for r in range(x.shape[0])
            ],
            axis=0,
        )

    He, K = 4096, 8
    R = 8 * rc
    rng = np.random.default_rng(4300 + rc * 31 + n_rows * 7 + int(fold_2x) + row_off)
    wsel = rng.standard_normal((R, 128)).astype(np.float32)
    wsel[:, K:] = np.nan
    wsel[0, K] = np.inf
    wsel[1, K + 1] = -np.inf
    wsel[2, 0] = -0.0
    c = SimpleNamespace(
        rows=R,
        rows_per_dev=rc,
        expert_hidden=He,
        top_k=K,
        row_tile=16,
        tiled_vmem_pads=True,
        bf16_collectives=bf16_coll,
        f_quant=False,
        o_quant=False,
    )
    use_int8 = not bf16_coll
    dense_f2 = (not use_int8) and n_rows == 2 and fold_2x
    dense_f4 = (not use_int8) and n_rows == 4 and (fold_2x or tiled_u_fold4(c))

    with (
        patch.object(pl, "ds", _FakeDS),
        patch.object(pl, "multiple_of", lambda x, m: x),
        patch.object(pltpu, "roll", _cpu_roll),
    ):
        for me in range(8):
            r_base = me * rc + row_off
            got = _build_combine_w_mat(
                _SliceRef(jnp.array(wsel)),
                r_base,
                c,
                n_rows=n_rows,
                fold_2x=fold_2x,
            )
            w_sub = wsel[r_base : r_base + n_rows, :K]
            if dense_f2:
                w8 = np.tile(w_sub, (4, 1))
                n_k = 64
            elif dense_f4:
                w8 = np.tile(w_sub, (2, 1))
                n_k = 64
            else:
                w8 = np.zeros((8, K), np.float32)
                w8[:n_rows] = w_sub
                n_k = n_rows * K
            w_ref = np.zeros((8, n_k), np.float32)
            for r in range(min(8, n_k // K)):
                w_ref[r, r * K : (r + 1) * K] = w8[r]
            w_hi = jnp.array(w_ref).astype(jnp.bfloat16)
            w_lo = (jnp.array(w_ref) - w_hi.astype(jnp.float32)).astype(jnp.bfloat16)
            ref = jnp.concatenate([w_hi, w_lo], axis=0)
            np.testing.assert_array_equal(
                np.asarray(jax.lax.bitcast_convert_type(got, jnp.uint16)),
                np.asarray(jax.lax.bitcast_convert_type(ref, jnp.uint16)),
            )

        # Also verify w_mat precompute parameter gives bit-identical combine output.
        if dense_f2 or dense_f4:
            stage = np.full((64, He), np.nan, dtype=np.float32)
            stage[: n_rows * K] = rng.standard_normal((n_rows * K, He)).astype(
                np.float32
            )
            out_shape = (8, 512) if dense_f2 else (8, 1024)
            u_inline = _SliceRef(jnp.zeros(out_shape, dtype=jnp.uint32))
            u_pre = _SliceRef(jnp.zeros(out_shape, dtype=jnp.uint32))
            w_pre = _build_combine_w_mat(
                _SliceRef(jnp.array(wsel)),
                row_off,
                c,
                n_rows=n_rows,
                fold_2x=fold_2x,
            )
            _mxu_combine_group8_pack_u(
                _SliceRef(jnp.array(stage)),
                _SliceRef(jnp.array(wsel)),
                jnp.int32(row_off),
                u_inline,
                0,
                c,
                n_rows=n_rows,
                fold_2x=fold_2x,
            )
            _mxu_combine_group8_pack_u(
                _SliceRef(jnp.array(stage)),
                _SliceRef(jnp.array(wsel)),
                jnp.int32(row_off),
                u_pre,
                0,
                c,
                n_rows=n_rows,
                fold_2x=fold_2x,
                w_mat=w_pre,
            )
            np.testing.assert_array_equal(
                np.asarray(u_pre.arr), np.asarray(u_inline.arr)
            )


def test_mosaic_tpu_lowering_strided_w_mat_and_fori_loop_carry():
    """Verify Mosaic TPU export lowering for strided pltpu.roll w_mat and bf16 loop carry."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.megakernels.muse_megakernel.common.consts import LANE
    from sglang_tpu.megakernels.muse_megakernel.common.packing import (
        _build_combine_w_mat,
    )

    c = SimpleNamespace(
        rows=64,
        rows_per_dev=8,
        expert_hidden=4096,
        top_k=8,
        row_tile=16,
        tiled_vmem_pads=True,
        bf16_collectives=True,
        f_quant=False,
        o_quant=False,
    )
    with _mock_tpu7x():

        def _kern(wsel_ref, r0_ref, out_ref):
            r0 = r0_ref[0]

            def _body(p, _carry):
                return _build_combine_w_mat(wsel_ref, r0, c, n_rows=4, fold_2x=True)

            out_ref[...] = jax.lax.fori_loop(
                0, 2, _body, jnp.zeros((16, 64), jnp.bfloat16)
            )

        f = jax.jit(
            pl.pallas_call(
                _kern,
                out_shape=jax.ShapeDtypeStruct((16, 64), jnp.bfloat16),
                in_specs=[
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.SMEM),
                ],
                out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
            )
        )
        exp = jax.export.export(f, platforms=("tpu",))(
            jax.ShapeDtypeStruct((64, LANE), jnp.float32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
        )
        assert "tpu_custom_call" in exp.mlir_module()


@pytest.mark.parametrize("rc", (10, 12))
@pytest.mark.parametrize("rank", range(8))
def test_build_combine_w_mat_rc10_rc12_bit_exact(rc: int, rank: int):
    """_build_combine_w_mat aligns non-8-aligned Rc=10/12 Half-0 and Half-1 rows bit-exactly."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.megakernels.muse_megakernel.common.consts import LANE
    from sglang_tpu.megakernels.muse_megakernel.common.packing import (
        _build_combine_w_mat,
    )

    R = 8 * rc
    K = 8

    class _FakeDS:
        def __init__(self, start, size):
            self.start = start
            self.size = size

    class _Ref:
        def __init__(self, arr):
            self.arr = arr

        def __getitem__(self, key):
            r_k, c_k = key
            assert isinstance(r_k, _FakeDS)
            return jax.lax.dynamic_slice_in_dim(self.arr, r_k.start, r_k.size, axis=0)

    def _fake_roll(x, shift, axis, stride=0, stride_axis=None):
        if stride == 0:
            return jnp.roll(x, shift, axis=axis)
        assert axis == 1 and stride_axis == 0
        rows = [
            jnp.roll(x[i : i + 1, :], shift + i * stride, axis=1)
            for i in range(x.shape[0])
        ]
        return jnp.concatenate(rows, axis=0)

    rng = np.random.default_rng(100 * rc + rank)
    wsel_np = rng.standard_normal((R, LANE)).astype(np.float32)
    # Poison trailing columns >= K with NaNs to verify masking before strided roll.
    wsel_np[:, K:] = np.nan
    wsel_ref = _Ref(jnp.array(wsel_np))
    c = SimpleNamespace(
        rows=R,
        rows_per_dev=rc,
        expert_hidden=4096,
        top_k=K,
        row_tile=16,
        tiled_vmem_pads=True,
        bf16_collectives=True,
        f_quant=False,
        o_quant=False,
    )

    def _ref_wmat(w_src_8):
        w_diag = np.zeros((8, 64), dtype=np.float32)
        for ri in range(8):
            w_diag[ri, ri * K : (ri + 1) * K] = w_src_8[ri, :K]
        w_hi = jnp.array(w_diag).astype(jnp.bfloat16)
        w_lo = (jnp.array(w_diag) - w_hi.astype(jnp.float32)).astype(jnp.bfloat16)
        return np.asarray(jnp.concatenate([w_hi, w_lo], axis=0))

    with (
        patch.object(pl, "ds", _FakeDS),
        patch.object(pl, "multiple_of", lambda x, m: x),
        patch.object(pltpu, "roll", _fake_roll),
    ):
        r0 = jnp.int32(rank * rc)
        # Half 0: 8 unfolded rows [r0, r0 + 8)
        got0 = np.asarray(
            _build_combine_w_mat(wsel_ref, r0, c, n_rows=8, fold_2x=False)
        )
        want0 = _ref_wmat(wsel_np[rank * rc : rank * rc + 8, :])
        np.testing.assert_array_equal(got0, want0)
        assert np.all(np.isfinite(got0))

        # Half 1: rc - 8 rows folded to fill 8 sublanes (2x4 for Rc=10, 4x2 for Rc=12)
        h1_r = rc - 8
        got1 = np.asarray(
            _build_combine_w_mat(wsel_ref, r0 + 8, c, n_rows=h1_r, fold_2x=True)
        )
        h1_rows = wsel_np[rank * rc + 8 : rank * rc + rc, :]
        want1 = _ref_wmat(np.tile(h1_rows, (8 // h1_r, 1)))
        np.testing.assert_array_equal(got1, want1)
        assert np.all(np.isfinite(got1))


@pytest.mark.parametrize("rc", (10, 12))
@pytest.mark.parametrize("col0", (0, 1024))
def test_unfold_u10_u12_stream_col_bit_exact(rc: int, col0: int):
    """Pure 8-sublane unfolders for Rc=10 and Rc=12 invert 2-half pad_u folding bit-exactly."""
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.megakernels.muse_megakernel.common.packing import (
        _fold_u2_to_8x512,
        _fold_u4_to_8x1024,
        _unfold_u10_stream_col,
        _unfold_u12_stream_col,
    )

    R = 8 * rc
    rng = np.random.default_rng(700 + rc * 10 + col0)
    raw_u32 = rng.integers(0, 2**32, size=(R, 2048), dtype=np.uint32)
    h0_list, h1_list = [], []
    for rk in range(8):
        blk = jnp.array(raw_u32[rk * rc : (rk + 1) * rc, :])
        h0_list.append(blk[:8, col0 : col0 + 1024])
        tail_pad = (
            jnp.zeros((8, 2048), dtype=jnp.uint32).at[: rc - 8, :].set(blk[8:, :])
        )
        p0, p1 = tail_pad[:, :1024], tail_pad[:, 1024:]
        h1_list.append(
            _fold_u2_to_8x512(p0, p1) if rc == 10 else _fold_u4_to_8x1024(p0, p1)
        )

    with patch.object(
        pltpu, "roll", lambda x, shift, axis: jnp.roll(x, shift, axis=axis)
    ):
        got = (
            _unfold_u10_stream_col(h0_list, h1_list, col0)
            if rc == 10
            else _unfold_u12_stream_col(h0_list, h1_list, col0)
        )
    np.testing.assert_array_equal(np.asarray(got), raw_u32[:, col0 : col0 + 1024])


@pytest.mark.parametrize(
    "q,n_req,want_shallow",
    [
        (4, 16, True),
        (4, 17, True),
        (4, 20, True),
        (4, 22, True),
        (4, 32, True),
        (4, 33, False),
        (8, 16, True),
        (8, 32, False),
    ],
)
def test_use_global_shallow_r80_to_r128_gates(q: int, n_req: int, want_shallow: bool):
    """_use_global_shallow enables Depth-2 BF16-Q/BF16-P global attention up to bs=32 (R<=128)."""
    from sglang_tpu.megakernels.muse_megakernel.decode.tp.attn import (
        _use_global_shallow,
    )

    with (
        tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(256),
        tpu_envs.SGLANG_TPU_MK_SAL_FP8_DOT.override(2),
        tpu_envs.SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS.override(512),
    ):
        cfg = _q4_config(q=q, n_req=n_req)
        k_stub = SimpleNamespace(
            c=cfg,
            R=cfg.rows,
            q=cfg.rows_per_req,
            hd=cfg.head_dim,
            hkv=cfg.kv_heads,
            g=cfg.g,
            ps=cfg.page_size,
            S={"w2": SimpleNamespace(shape=(6, 64, 4096))},
        )
        geo_global = SimpleNamespace(
            is_global=True,
            cp=cfg.chunk_pages,
            kr=cfg.kv_ring,
        )
        assert _use_global_shallow(k_stub, geo_global) is want_shallow


@pytest.mark.parametrize(("q", "n_req"), [(4, 32), (8, 16)])
def test_r128_compact_e8m0_requires_kv_ring_fp8_for_wide_w13_pads(q: int, n_req: int):
    """R=128 with pad_rows=144 (>128) disables compact e8m0 w13 aliasing when
    kv_ring_fp8 is False (either swa_chunk_pages==0 or allow_kv_ring_fp8=False),
    and satisfies kernel.py's w13[2:6] assertion invariants when enabled."""
    from sglang_tpu.megakernels.muse_megakernel.common.packing import (
        hl_compact_e8m0,
        hl_compact_pad_rows,
    )
    from sglang_tpu.megakernels.muse_megakernel.common.scratch import (
        _alias_pads_into_w13,
    )

    with (
        tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.override(256),
        tpu_envs.SGLANG_TPU_MK_SAL_FP8_DOT.override(2),
        tpu_envs.SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS.override(512),
    ):
        cfg_fp8 = _q4_config(q=q, n_req=n_req)

    # 1. kv_ring_fp8=False via swa_chunk_pages=0 -> compact e8m0 & w13 aliasing OFF.
    cfg_no_swa = msgspec.structs.replace(
        cfg_fp8, swa_chunk_pages=0, attn_col_mask=False, attn_tail=False
    )
    cfg_no_swa.validate()
    assert cfg_no_swa.rows == 128
    assert cfg_no_swa.swa_chunk_pages == 0
    assert cfg_no_swa.kv_ring_fp8 is False
    assert hl_compact_pad_rows(cfg_no_swa) == 144
    assert hl_compact_e8m0(cfg_no_swa) is False
    assert _alias_pads_into_w13(cfg_no_swa) is False
    assert dict(_scratch_plan_tiled(cfg_no_swa))["w13"].shape[0] >= 6

    # 2. kv_ring_fp8=False via allow_kv_ring_fp8=False -> also OFF.
    cfg_no_ring = msgspec.structs.replace(cfg_fp8, allow_kv_ring_fp8=False)
    cfg_no_ring.validate()
    assert cfg_no_ring.kv_ring_fp8 is False
    assert hl_compact_pad_rows(cfg_no_ring) == 144
    assert hl_compact_e8m0(cfg_no_ring) is False
    assert _alias_pads_into_w13(cfg_no_ring) is False

    # 3. kv_ring_fp8=True -> enabled and satisfies all kernel.py:306 invariants.
    assert cfg_fp8.kv_ring_fp8 is True
    assert cfg_fp8.swa_chunk_pages > 0
    assert hl_compact_pad_rows(cfg_fp8) == 144
    assert hl_compact_e8m0(cfg_fp8) is True
    assert _alias_pads_into_w13(cfg_fp8) is True
    assert dict(_scratch_plan_tiled(cfg_fp8))["w13"].shape[0] >= 6

    # 4. R=128 with coll_row_limit<=112 (pad_rows==128) does NOT need w13[2:6]
    # even when kv_ring_fp8=False (stays in w13[4:6] disjoint from kv_slots<=4).
    cfg_trimmed = msgspec.structs.replace(cfg_no_ring, n_req=112 // q)
    assert cfg_trimmed.coll_row_limit == 112
    assert hl_compact_pad_rows(cfg_trimmed) == 128
    assert hl_compact_e8m0(cfg_trimmed) is True
    assert _alias_pads_into_w13(cfg_trimmed) is True


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
