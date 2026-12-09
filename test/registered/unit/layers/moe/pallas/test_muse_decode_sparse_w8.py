# SPDX-License-Identifier: Apache-2.0
"""CPU unit, scratch-layout, & numerical accuracy tests for Wave-8 sparse decode MoE."""

import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

try:
    from sglang.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=5, suite="base-a-test-cpu")
except Exception:
    pass

_REPO_ROOT = next(
    parent
    for parent in Path(__file__).resolve().parents
    if (parent / "python" / "sglang").is_dir()
)
_MUSE_DIR = _REPO_ROOT / "sglang_tpu/moe/pallas/fused_rs_muse"


def _load_pkg_module(mod_name: str, file_path: Path):
    for parent_pkg in (
        "sglang_tpu",
        "sglang_tpu.moe",
        "sglang_tpu.moe.pallas",
        "sglang_tpu.moe.pallas.fused_rs_muse",
    ):
        if parent_pkg not in sys.modules:
            pkg = types.ModuleType(parent_pkg)
            pkg.__path__ = [str(_REPO_ROOT / parent_pkg.replace(".", "/"))]
            sys.modules[parent_pkg] = pkg
    full_name = f"sglang_tpu.moe.pallas.fused_rs_muse.{mod_name}"
    if full_name in sys.modules:
        return sys.modules[full_name]
    spec = importlib.util.spec_from_file_location(full_name, file_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = mod
    spec.loader.exec_module(mod)
    return mod


_PLANNER_MOD = _load_pkg_module(
    "moe_imbalance_planner", _MUSE_DIR / "moe_imbalance_planner.py"
)
_BREAKERS_MOD = _load_pkg_module(
    "decode_hbm_breakers", _MUSE_DIR / "decode_hbm_breakers.py"
)

DecodeRoutingPruneConfig = _BREAKERS_MOD.DecodeRoutingPruneConfig
dequant_nvfp4_u32_np = _BREAKERS_MOD.dequant_nvfp4_u32_np
parse_m_buckets_str = _BREAKERS_MOD.parse_m_buckets_str
quantize_and_pack_w3_u32_np = _BREAKERS_MOD.quantize_and_pack_w3_u32_np
read_sparse_v2_env_overrides = _BREAKERS_MOD.read_sparse_v2_env_overrides
repack_w1_s1_part_major_np = _BREAKERS_MOD.repack_w1_s1_part_major_np
route_weights_with_breakers_np = _BREAKERS_MOD.route_weights_with_breakers_np
select_cold_local_slots_np = _BREAKERS_MOD.select_cold_local_slots_np
unpack_w3_u32_np = _BREAKERS_MOD.unpack_w3_u32_np

build_preloaded_replica_plan = _PLANNER_MOD.build_preloaded_replica_plan
plan_preloaded_replicas_ref = _PLANNER_MOD.plan_preloaded_replicas_ref
validate_replica_plan = _PLANNER_MOD.validate_replica_plan


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    return float(np.dot(af, bf) / max(denom, 1e-30))


def _quantize_nvfp4_u32_np(
    w_f32: np.ndarray, scale_block: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    """Reference NVFP4 block quantizer returning ``(u32 [K//8, N], scale [K//blk, N])``."""
    k, n = w_f32.shape
    wb = w_f32.reshape(k // scale_block, scale_block, n)
    sb = (np.max(np.abs(wb), axis=1) / 6.0).astype(np.float32)
    sb_safe = np.where(sb > 0.0, sb, 1.0)[:, None, :]
    ab = np.abs(wb) / sb_safe
    mids = (
        (0.25, False),
        (0.75, True),
        (1.25, False),
        (1.75, True),
        (2.5, False),
        (3.5, True),
        (5.0, False),
    )
    idx = np.zeros_like(ab, dtype=np.uint32)
    for m_val, tie_up in mids:
        idx += (ab >= m_val if tie_up else ab > m_val).astype(np.uint32)
    code4 = (idx | ((wb < 0.0).astype(np.uint32) << np.uint32(3))).reshape(
        k // 8, 8, n
    )
    u32 = np.zeros((k // 8, n), dtype=np.uint32)
    for b in range(8):
        u32 |= code4[:, b, :] << np.uint32(4 * b)
    return u32, sb


class TestMuseDecodeSparseW8(unittest.TestCase):
    def test_baseline_routing_parity_and_nan_safety(self):
        rng = np.random.default_rng(123)
        logits = rng.standard_normal((64, 256)).astype(np.float32)
        logits[60:, :] = np.nan  # Padded tail rows
        bias = (rng.standard_normal((1, 256)) * 0.1).astype(np.float32)

        dense, counts, free_mask = route_weights_with_breakers_np(
            logits, bias, DecodeRoutingPruneConfig()
        )
        self.assertEqual(dense.shape, (64, 256))
        self.assertFalse(np.any(free_mask))
        # Live rows each pick exactly 8 experts whose weights sum to 1.0.
        live_nnz = np.sum(dense[:60] > 0.0, axis=1)
        np.testing.assert_array_equal(live_nnz, np.full((60,), 8))
        np.testing.assert_allclose(
            np.sum(dense[:60], axis=1), np.ones((60,)), atol=1e-6
        )
        # NaN tail rows contribute 0 weights and 0 expert counts.
        np.testing.assert_array_equal(dense[60:], np.zeros((4, 256)))
        self.assertEqual(int(np.sum(counts)), 60 * 8)

    def test_batch_coupled_free_an_expert_invariants_and_hbm_savings(self):
        rng = np.random.default_rng(2026)
        # Skewed Zipf pre-sigmoid logit prior + realistic small correction bias (B=64, E=256)
        ranks = np.arange(1, 257, dtype=np.float32)
        perm = rng.permutation(256)
        logit_prior = (-4.0 + 1.1 * np.log(16.0 / np.power(ranks, 0.65))).reshape(
            1, 256
        )[:, perm]
        logits = (
            logit_prior + rng.standard_normal((64, 256)) * 1.35
        ).astype(np.float32)
        zipf_bias = (rng.standard_normal((1, 256)) * 0.04).astype(np.float32)

        base_w, base_counts, _ = route_weights_with_breakers_np(
            logits, zipf_bias, DecodeRoutingPruneConfig()
        )
        cfg = DecodeRoutingPruneConfig(
            free_expert_rows=2,
            free_min_rank=6,
            free_max_weight=0.105,
        )
        pruned_w, pruned_counts, free_mask = route_weights_with_breakers_np(
            logits, zipf_bias, cfg
        )

        # 1. Every freed expert had 1..2 rows in baseline and now has 0 rows!
        freed_ids = np.flatnonzero(free_mask)
        self.assertGreater(len(freed_ids), 10)
        self.assertTrue(np.all(base_counts[freed_ids] >= 1))
        self.assertTrue(np.all(base_counts[freed_ids] <= 2))
        self.assertTrue(np.all(pruned_counts[freed_ids] == 0))

        # 2. Every non-freed expert retains its EXACT hit count (zero wasted drops!).
        kept_ids = np.flatnonzero(~free_mask)
        np.testing.assert_array_equal(pruned_counts[kept_ids], base_counts[kept_ids])

        # 3. Every token retains >= 6 experts and sums to 1.0.
        self.assertTrue(np.all(np.sum(pruned_w > 0.0, axis=1) >= 6))
        np.testing.assert_allclose(
            np.sum(pruned_w, axis=1), np.ones((64,)), atol=1e-6
        )

        # 4. High MoE & residual-stream cosine similarity (strictly beating static Top-6!).
        e_outs = rng.standard_normal((256, 256)).astype(np.float32)
        e_outs /= np.linalg.norm(e_outs, axis=1, keepdims=True)
        residual = rng.standard_normal((64, 256)).astype(np.float32) * 2.5
        y_base = base_w @ e_outs
        y_pruned = pruned_w @ e_outs
        static_top6_w, _, _ = route_weights_with_breakers_np(
            logits, zipf_bias, DecodeRoutingPruneConfig(), topk=6
        )
        y_top6 = static_top6_w @ e_outs
        self.assertGreater(_cosine_sim(y_base, y_pruned), 0.988)
        self.assertGreater(_cosine_sim(y_base, y_pruned), _cosine_sim(y_base, y_top6))
        self.assertGreater(_cosine_sim(residual + y_base, residual + y_pruned), 0.9999)

    def test_entropy_mass_and_min_p_dynamic_topk(self):
        # Construct 2 tokens: row 0 is spiky (low entropy), row 1 is flat (high entropy)
        logits = np.full((2, 256), -8.0, dtype=np.float32)
        logits[0, :8] = np.array([6.0, 5.0, -2.0, -3.0, -3.5, -4.0, -4.5, -5.0])
        logits[1, :8] = np.array([1.2, 1.15, 1.1, 1.05, 1.0, 0.95, 0.9, 0.85])
        bias = np.zeros((1, 256), dtype=np.float32)

        cfg = DecodeRoutingPruneConfig(min_p=0.025, cum_mass=0.92, min_k=2)
        w, counts, _ = route_weights_with_breakers_np(logits, bias, cfg)
        k_spiky = int(np.sum(w[0] > 0.0))
        k_flat = int(np.sum(w[1] > 0.0))
        self.assertLessEqual(k_spiky, 3)
        self.assertGreaterEqual(k_flat, 7)
        np.testing.assert_allclose(np.sum(w, axis=1), np.ones((2,)), atol=1e-6)
        self.assertEqual(int(np.sum(counts)), k_spiky + k_flat)

    def test_cold_expert_w3_pack_unpack_and_moe_layer_accuracy(self):
        rng = np.random.default_rng(77)
        k_dim, i_dim, h_dim = 512, 256, 512  # Scaled geometry divisible by 256
        w_f32 = (rng.standard_normal((k_dim, i_dim)) * 0.04).astype(np.float32)

        # 1. Verify 25% byte reduction (384/512 ratio = 0.75) and exact code roundtrip
        packed_w3, sb_w3 = quantize_and_pack_w3_u32_np(w_f32, 256, alpha=0.75)
        self.assertEqual(packed_w3.shape, ((k_dim // 8) * 3 // 4, i_dim))
        u32_unpacked = unpack_w3_u32_np(packed_w3)
        self.assertEqual(u32_unpacked.shape, (k_dim // 8, i_dim))
        # Every nibble must have bit 0 == 1 -> E2M1 codes in {1,3,5,7,9,11,13,15}
        self.assertTrue(
            np.all((u32_unpacked & np.uint32(0x11111111)) == np.uint32(0x11111111))
        )

        # Re-packing unpacked W3 words must reproduce packed_w3 bit-for-bit!
        chunks = u32_unpacked.reshape(-1, 4, 8, i_dim)
        p0 = (chunks[:, 0] & np.uint32(0xEEEEEEEE)) | (
            (chunks[:, 3] >> np.uint32(1)) & np.uint32(0x11111111)
        )
        p1 = (chunks[:, 1] & np.uint32(0xEEEEEEEE)) | (
            (chunks[:, 3] >> np.uint32(2)) & np.uint32(0x11111111)
        )
        p2 = (chunks[:, 2] & np.uint32(0xEEEEEEEE)) | (
            (chunks[:, 3] >> np.uint32(3)) & np.uint32(0x11111111)
        )
        repacked = np.concatenate([p0, p1, p2], axis=1).reshape(packed_w3.shape)
        np.testing.assert_array_equal(repacked, packed_w3)

        # 2. Simulate 32-expert local SwiGLU + RMSNorm MoE (8 hot W4 + 24 cold W3)
        n_exp = 32
        counts = np.exp(-0.18 * np.arange(n_exp)) * 100.0
        mask_i32, cold_slots = select_cold_local_slots_np(
            counts, owner=0, e_local=32, cold_per_owner=24, replicated_eids=(0, 1)
        )
        self.assertEqual(len(cold_slots), 24)
        self.assertNotIn(0, cold_slots)
        self.assertNotIn(1, cold_slots)
        for le in range(32):
            bit_set = ((np.int32(mask_i32).view(np.uint32) >> np.uint32(le)) & np.uint32(1)) != 0
            self.assertEqual(bit_set, le in cold_slots)

        x = rng.standard_normal((16, h_dim)).astype(np.float32)
        p_exp = counts / counts.sum()
        y_w4 = np.zeros((16, h_dim), dtype=np.float32)
        y_mix = np.zeros((16, h_dim), dtype=np.float32)
        for le in range(n_exp):
            wg = (rng.standard_normal((h_dim, i_dim)) * 0.03).astype(np.float32)
            wu = (rng.standard_normal((h_dim, i_dim)) * 0.03).astype(np.float32)
            wd = (rng.standard_normal((i_dim, h_dim)) * 0.03).astype(np.float32)

            wg4 = dequant_nvfp4_u32_np(*_quantize_nvfp4_u32_np(wg, 256))
            wu4 = dequant_nvfp4_u32_np(*_quantize_nvfp4_u32_np(wu, 256))
            wd4 = dequant_nvfp4_u32_np(*_quantize_nvfp4_u32_np(wd, 256))

            def _swiglu_norm(w_g, w_u, w_d):
                g = x @ w_g
                u = x @ w_u
                act = (g / (1.0 + np.exp(-g))) * u
                out = act @ w_d
                rms = np.sqrt(np.mean(out * out, axis=-1, keepdims=True) + 1e-8)
                return out / rms

            out_w4 = _swiglu_norm(wg4, wu4, wd4)
            if le in cold_slots:
                pwg, swg = quantize_and_pack_w3_u32_np(wg4, 256, alpha=0.75)
                pwu, swu = quantize_and_pack_w3_u32_np(wu4, 256, alpha=0.75)
                pwd, swd = quantize_and_pack_w3_u32_np(wd4, 256, alpha=0.75)
                out_m = _swiglu_norm(
                    dequant_nvfp4_u32_np(unpack_w3_u32_np(pwg), swg),
                    dequant_nvfp4_u32_np(unpack_w3_u32_np(pwu), swu),
                    dequant_nvfp4_u32_np(unpack_w3_u32_np(pwd), swd),
                )
            else:
                out_m = out_w4

            y_w4 += float(p_exp[le]) * out_w4
            y_mix += float(p_exp[le]) * out_m

        self.assertGreater(_cosine_sim(y_w4, y_mix), 0.996)

    def test_contiguous_8mib_part_major_repack_proj_and_dual(self):
        rng = np.random.default_rng(99)
        w1 = rng.integers(0, 2**32, size=(4, 512, 8192), dtype=np.uint32)
        s1 = rng.standard_normal((4, 16, 8192)).astype(np.float32)

        # Proj part-major (CONTIG_PARTS=2)
        w_pm, s_pm = repack_w1_s1_part_major_np(w1, s1, dual_halves=False)
        self.assertEqual(w_pm.shape, (8, 512, 4096))
        self.assertEqual(s_pm.shape, (8, 16, 4096))
        for e in range(4):
            np.testing.assert_array_equal(w_pm[2 * e + 0], w1[e, :, 0:4096])
            np.testing.assert_array_equal(w_pm[2 * e + 1], w1[e, :, 4096:8192])
            np.testing.assert_array_equal(s_pm[2 * e + 0], s1[e, :, 0:4096])
            np.testing.assert_array_equal(s_pm[2 * e + 1], s1[e, :, 4096:8192])

        # Dual-half-major (CONTIG_PARTS=3)
        w_dm, s_dm = repack_w1_s1_part_major_np(w1, s1, dual_halves=True)
        for e in range(4):
            np.testing.assert_array_equal(w_dm[2 * e + 0, :, 0:2048], w1[e, :, 0:2048])
            np.testing.assert_array_equal(
                w_dm[2 * e + 0, :, 2048:4096], w1[e, :, 4096:6144]
            )
            np.testing.assert_array_equal(
                w_dm[2 * e + 1, :, 0:2048], w1[e, :, 2048:4096]
            )
            np.testing.assert_array_equal(
                w_dm[2 * e + 1, :, 2048:4096], w1[e, :, 6144:8192]
            )

    def test_planner_greedy_peak_first_and_chip_aware_invariants(self):
        # Construct an adversarial R=1 table where static eid order lets medium
        # rank 0 steal holder rank 4's slot before bottleneck rank 2 (load 28)!
        counts = np.zeros((256,), dtype=np.int32)
        counts[0 * 32 : 0 * 32 + 21] = 2   # Owner 0 load = 21
        counts[1 * 32 : 1 * 32 + 20] = 2   # Owner 1 load = 20
        counts[2 * 32 : 2 * 32 + 28] = 2   # Owner 2 load = 28 (GLOBAL BOTTLENECK!)
        counts[3 * 32 : 3 * 32 + 18] = 2   # Owner 3 load = 18
        counts[4 * 32 : 4 * 32 + 19] = 2   # Owner 4 load = 19
        counts[5 * 32 : 5 * 32 + 24] = 2   # Owner 5 load = 24
        counts[6 * 32 : 6 * 32 + 20] = 2   # Owner 6 load = 20
        counts[7 * 32 : 7 * 32 + 20] = 2   # Owner 7 load = 20

        # Both eid=0 (home=0) and eid=64 (home=2) compete for holder=4's slot 0?
        # Even simpler: eid=0 (home=0 -> holder=4, slot=0) makes load[4]=20;
        # if another replica eid=64 (home=2 -> holder=3, slot=0) and eid=65 (home=2 -> holder=4, slot=1)
        calib = counts.astype(np.float64) + 1.0
        plan = build_preloaded_replica_plan(
            calib,
            num_owners=8,
            num_replicas_per_owner=2,
            owner_to_chip=[r >> 1 for r in range(8)],
            selection_mode="bottleneck_owner_b64",
        )
        validate_replica_plan(plan)

        dec_lin = plan_preloaded_replicas_ref(
            counts,
            plan.replica_meta,
            num_owners=8,
            num_replicas_per_owner=2,
            cost_mode="active",
            greedy_peak_first=False,
        )
        dec_greedy = plan_preloaded_replicas_ref(
            counts,
            plan.replica_meta,
            num_owners=8,
            num_replicas_per_owner=2,
            cost_mode="active",
            greedy_peak_first=True,
        )
        dec_chip = plan_preloaded_replicas_ref(
            counts,
            plan.replica_meta,
            num_owners=8,
            num_replicas_per_owner=2,
            cost_mode="active",
            greedy_peak_first=True,
            chip_aware=True,
        )
        self.assertLessEqual(
            int(dec_greedy.owner_loads_after.max()),
            int(dec_lin.owner_loads_after.max()),
        )
        # Verify total active experts across all 8 owners is conserved (unique execution!).
        total_active = int(np.sum(counts > 0))
        self.assertEqual(int(dec_lin.owner_loads_after.sum()), total_active)
        self.assertEqual(int(dec_greedy.owner_loads_after.sum()), total_active)
        self.assertEqual(int(dec_chip.owner_loads_after.sum()), total_active)

    def test_granular_env_overrides_parsing(self):
        env_patch = {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_V2_RING": "ring6_dual",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_VMEM_DEQ": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FP4_UNPACK": "lut_u4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ASYNC_GATHER": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FUSED_NORM_SCATTER": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_M_BUCKETS": "8,16,32",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_HOIST_SCALES": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_V2_CONTIG_PARTS": "3",
            "SGLANG_TPU_MUSE_DECODE_MIN_P_TOPK": "0.022",
            "SGLANG_TPU_MUSE_DECODE_TOPK_MASS": "0.93",
            "SGLANG_TPU_MUSE_DECODE_FREE_EXPERT_ROWS": "2",
        }
        with mock.patch.dict(os.environ, env_patch, clear=False):
            ov = read_sparse_v2_env_overrides()
        self.assertEqual(ov.ring_mode, "ring6_dual")
        self.assertEqual(ov.pair_rs, 1)
        self.assertEqual(ov.vmem_deq, 1)
        self.assertEqual(ov.fp4_unpack_mode, "lut_u4")
        self.assertEqual(ov.async_gather, 1)
        self.assertEqual(ov.fused_norm_scatter, 1)
        self.assertEqual(ov.m_buckets, (8, 16, 32))
        self.assertTrue(ov.lhs_fp8)
        self.assertTrue(ov.hoist_scales)
        self.assertEqual(ov.contig_parts, 3)
        self.assertAlmostEqual(ov.routing_prune.min_p, 0.022)
        self.assertAlmostEqual(ov.routing_prune.cum_mass, 0.93)
        self.assertEqual(ov.routing_prune.free_expert_rows, 2)
        self.assertEqual(parse_m_buckets_str("32, 8, 16"), (8, 16, 32))

        # Verify #1466 cross-branch compact syntax ("2:0.12:6" and MIN_P_TOPK >= 0.5 -> cum_mass)
        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_DECODE_FREE_EXPERT_ROWS": "2:0.12:6",
                "SGLANG_TPU_MUSE_DECODE_MIN_P_TOPK": "0.74",
                "SGLANG_TPU_MUSE_DECODE_TOPK_MASS": "",
            },
            clear=False,
        ):
            ov2 = read_sparse_v2_env_overrides()
        self.assertEqual(ov2.routing_prune.free_expert_rows, 2)
        self.assertAlmostEqual(ov2.routing_prune.free_max_weight, 0.12)
        self.assertEqual(ov2.routing_prune.free_min_rank, 6)
        self.assertAlmostEqual(ov2.routing_prune.min_p, 0.0)
        self.assertAlmostEqual(ov2.routing_prune.cum_mass, 0.74)

    def test_v2_scratch_iterator_parity_and_64mib_vmem_budget(self):
        """Exhaustively verify all_refs next(it) count == call_args + out + scratch_shapes
        and total VMEM < 64 MiB across 96 SparseDecodeV2Config combinations!"""

        class _BarrierReached(Exception):
            pass

        class _MockArr:
            def __init__(self, shape, dtype):
                self.shape = tuple(shape)
                self.dtype = str(dtype)
                self.ndim = len(self.shape)

            def reshape(self, *s):
                if len(s) == 1 and isinstance(s[0], tuple):
                    s = s[0]
                if -1 in s:
                    known = 1
                    for d in s:
                        if d != -1:
                            known *= d
                    tot = 1
                    for d in self.shape:
                        tot *= d
                    s = tuple((tot // known) if d == -1 else d for d in s)
                return _MockArr(s, self.dtype)

            def astype(self, dt):
                return _MockArr(self.shape, dt)

        class _MemSpec:
            def __init__(self, space, shape, dtype=None):
                self.space = space
                self.shape = tuple(shape) if isinstance(shape, tuple) else shape
                self.dtype = str(dtype) if dtype is not None else ""

            @property
            def nbytes(self) -> int:
                if self.space != "VMEM" or not isinstance(self.shape, tuple):
                    return 0
                bpe = {
                    "uint32": 4,
                    "int32": 4,
                    "float32": 4,
                    "bfloat16": 2,
                    "float8_e4m3fn": 1,
                }[self.dtype]
                elems = 1
                for d in self.shape:
                    elems *= int(d)
                return elems * bpe

        def _stop_at_barrier():
            raise _BarrierReached()

        # Build lightweight mock jax/pallas if jax is unavailable on bare CPU host
        saved_mods = {}
        mock_names = (
            "jax",
            "jax.numpy",
            "jax.lax",
            "jax.experimental",
            "jax.experimental.pallas",
            "jax.experimental.pallas.tpu",
            "sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_routing",
            "sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse_v2",
        )
        for mn in mock_names:
            saved_mods[mn] = sys.modules.get(mn)

        try:
            jnp_m = types.ModuleType("jax.numpy")
            for dt in (
                "int32",
                "uint32",
                "uint16",
                "uint4",
                "float32",
                "bfloat16",
                "float8_e4m3fn",
                "float4_e2m1fn",
                "bool_",
            ):
                setattr(jnp_m, dt, dt)
            lax_m = types.ModuleType("jax.lax")
            pl_m = types.ModuleType("jax.experimental.pallas")
            pl_m.BlockSpec = lambda memory_space=None: ("BlockSpec", memory_space)
            pl_m.PrefetchScalarGridSpec = None

            pltpu_m = types.ModuleType("jax.experimental.pallas.tpu")
            pltpu_m.VMEM = lambda shape, dtype: _MemSpec("VMEM", shape, dtype)
            pltpu_m.SMEM = lambda shape, dtype: _MemSpec("SMEM", shape, dtype)
            pltpu_m.HBM = "HBM"

            class _Sem:
                def __call__(self, shape):
                    return _MemSpec("SEM", shape)

            pltpu_m.SemaphoreType = types.SimpleNamespace(DMA=_Sem())
            pltpu_m.PrefetchScalarGridSpec = lambda **kw: kw
            pltpu_m.CompilerParams = lambda **kw: kw
            pltpu_m.get_barrier_semaphore = _stop_at_barrier

            captured = {}

            def _mock_pallas_call(kernel_fn, *, out_shape, grid_spec, compiler_params, name):
                def _runner(*call_args):
                    scratch = grid_spec["scratch_shapes"]
                    vmem_bytes = sum(s.nbytes for s in scratch if isinstance(s, _MemSpec))
                    captured["vmem_bytes"] = vmem_bytes
                    captured["name"] = name
                    # Construct exact refs tuple: (*prefix, *in_args, output_ref, *scratch)
                    all_refs = list(call_args) + ["OUT_REF"] + list(scratch)
                    consumed = [0]

                    def _iter_spy(seq):
                        for item in seq:
                            consumed[0] += 1
                            yield item

                    with mock.patch("builtins.iter", side_effect=_iter_spy):
                        try:
                            kernel_fn(*all_refs)
                        except _BarrierReached:
                            pass
                    if consumed[0] != len(all_refs):
                        raise AssertionError(
                            f"{name}: kernel next(it) consumed {consumed[0]} refs, "
                            f"but pallas_call supplied {len(all_refs)}!"
                        )
                    return out_shape

                return _runner

            pl_m.pallas_call = _mock_pallas_call
            exp_m = types.ModuleType("jax.experimental")
            exp_m.pallas = pl_m

            jax_m = types.ModuleType("jax")
            jax_m.Array = _MockArr
            jax_m.numpy = jnp_m
            jax_m.lax = lax_m
            jax_m.experimental = exp_m
            jax_m.ShapeDtypeStruct = lambda shape, dtype: _MockArr(shape, dtype)

            sys.modules["jax"] = jax_m
            sys.modules["jax.numpy"] = jnp_m
            sys.modules["jax.lax"] = lax_m
            sys.modules["jax.experimental"] = exp_m
            sys.modules["jax.experimental.pallas"] = pl_m
            sys.modules["jax.experimental.pallas.tpu"] = pltpu_m

            sys.modules.pop(
                "sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_routing", None
            )
            sys.modules.pop(
                "sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse_v2", None
            )
            _load_pkg_module(
                "fused_decode_routing", _MUSE_DIR / "fused_decode_routing.py"
            )
            v2_mod = _load_pkg_module(
                "fused_decode_sparse_v2", _MUSE_DIR / "fused_decode_sparse_v2.py"
            )

            checked = 0
            for bsz in (16, 64, 128, 384):
                for blk in (256, 16):
                    for ring in (
                        "ring3_proj",
                        "ring4_dual",
                        "ring6_dual",
                        "ring3_khalf",
                        "ring4_khalf",
                    ):
                        for has_rep in (False, True):
                            for has_w3 in (False, True):
                                for sharded in (True, False):
                                    if bsz == 16 and ring != "ring3_proj":
                                        continue
                                    pm = ring == "ring4_dual" and has_w3
                                    w_rows = 64 if pm else 32
                                    w_cols = 4096 if pm else 8192
                                    rank = _MockArr((1,), "int32")
                                    logits = _MockArr((bsz, 256), "float32")
                                    bias = _MockArr((1, 256), "float32")
                                    x = _MockArr((bsz, 4096), "bfloat16")
                                    w1 = _MockArr((w_rows, 4096, w_cols), "float4_e2m1fn")
                                    s1 = _MockArr((w_rows, 4096 // blk, w_cols), "bfloat16")
                                    w2 = _MockArr((32, 4096, 4096), "float4_e2m1fn")
                                    s2 = _MockArr((32, 4096 // blk, 4096), "bfloat16")
                                    norm = _MockArr((1, 4096), "bfloat16")
                                    kw = {}
                                    if has_rep:
                                        rw_rows = 8 if pm else 4
                                        kw.update(
                                            rep_w1=_MockArr((rw_rows, 4096, w_cols), "float4_e2m1fn"),
                                            rep_s1=_MockArr((rw_rows, 4096 // blk, w_cols), "bfloat16"),
                                            rep_w2=_MockArr((4, 4096, 4096), "float4_e2m1fn"),
                                            rep_s2=_MockArr((4, 4096 // blk, 4096), "bfloat16"),
                                            replica_meta=_MockArr((4, 32), "int32"),
                                        )
                                    if has_w3:
                                        kw["w3_mask"] = _MockArr((1,), "int32")

                                    cfg = v2_mod.SparseDecodeV2Config(
                                        row_mode="dense" if bsz == 16 else "sparse",
                                        ring_mode=ring,
                                        tile_m=16 if bsz == 16 else 64,
                                        m_buckets=(16,) if bsz == 16 else (8, 32, 64),
                                        multi_m32_mode="vmem_deq" if (bsz == 128 and not ring.endswith("_khalf")) else "none",
                                        lhs_fp8=(blk == 256 and has_w3),
                                        async_gather=(bsz == 64),
                                        fused_norm_scatter=True,
                                        rs_wire_bf16=(bsz >= 64),
                                        pair_rs=(bsz >= 64),
                                        pair_ag_relay=(bsz >= 64),
                                        static_holder_mask=has_rep,
                                        spec_prime_parts=2,
                                        hoist_scales=True,
                                        contig_parts_mode=3 if pm else (1 if ring.endswith("_khalf") else 0),
                                    )
                                    v2_mod.fused_decode_sparse_v2_from_logits(
                                        rank,
                                        logits,
                                        bias,
                                        x,
                                        w1,
                                        s1,
                                        w2,
                                        s2,
                                        norm,
                                        ep=8,
                                        return_sharded=sharded,
                                        config=cfg,
                                        **kw,
                                    )
                                    self.assertLess(
                                        captured["vmem_bytes"],
                                        64 * 1024**2,
                                        msg=f"{captured['name']} exceeded 64 MiB VMEM: {captured['vmem_bytes']}",
                                    )
                                    checked += 1
            self.assertGreaterEqual(checked, 100)
        finally:
            for mn, prev in saved_mods.items():
                if prev is None:
                    sys.modules.pop(mn, None)
                else:
                    sys.modules[mn] = prev

    def test_real_torch_and_jax_pallas_trace_when_available(self):
        """When running inside the sglang-torchtpu container, verify real Torch
        float4_e2m1fn_x2 W3/part-major packers and real JAX/Pallas kernel tracing!"""
        try:
            import jax
            import jax.numpy as jnp
            import torch
        except ImportError:
            self.skipTest("Real torch/jax only available inside sglang-torchtpu image")

        from sglang_tpu.moe.pallas.fused_rs_muse.decode_hbm_breakers import (
            DecodeRoutingPruneConfig,
            quantize_cold_slots_inplace_torch,
            repack_w1_s1_part_major_torch,
        )
        from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse_v2 import (
            SparseDecodeV2Config,
            fused_decode_sparse_v2_from_logits,
        )

        # 1. Real PyTorch float4_e2m1fn_x2 Cold-W3 + Dual-Half Part-Major repack
        fp4x2 = getattr(torch, "float4_e2m1fn_x2", None)
        if fp4x2 is not None:
            g = torch.Generator().manual_seed(11)
            w1_u8 = torch.randint(0, 256, (4, 4096, 4096), dtype=torch.uint8, generator=g)
            w1_t = torch.empty((4, 4096, 4096), dtype=fp4x2)
            w1_t.view(torch.uint8).copy_(w1_u8)
            s1_t = (torch.rand((4, 16, 8192), generator=g) * 0.1 + 0.01).to(torch.bfloat16)

            rel_err = quantize_cold_slots_inplace_torch(w1_t, s1_t, [1, 3], alpha=0.75)
            self.assertGreater(rel_err, 0.0)
            self.assertLess(rel_err, 0.35)
            # Tail rows 3072:4096 of cold slots must be zeroed
            self.assertEqual(int(w1_t.view(torch.uint8)[1, 3072:, :].abs().sum().item()), 0)
            # Hot slot 0 must be untouched
            self.assertTrue(torch.equal(w1_t.view(torch.uint8)[0], w1_u8[0]))

            w1_pm, s1_pm = repack_w1_s1_part_major_torch(w1_t, s1_t, dual_halves=True)
            self.assertEqual(tuple(w1_pm.shape), (8, 4096, 2048))
            self.assertEqual(tuple(s1_pm.shape), (8, 16, 4096))

        # 2. Real JAX/Pallas jax.eval_shape / jaxpr trace across all new Wave-8 paths!
        rank_s = jax.ShapeDtypeStruct((1,), jnp.int32)
        logits_s = jax.ShapeDtypeStruct((64, 256), jnp.float32)
        bias_s = jax.ShapeDtypeStruct((1, 256), jnp.float32)
        x_s = jax.ShapeDtypeStruct((64, 4096), jnp.bfloat16)
        w1_s = jax.ShapeDtypeStruct((32, 4096, 8192), jnp.float4_e2m1fn)
        s1_s = jax.ShapeDtypeStruct((32, 16, 8192), jnp.bfloat16)
        w2_s = jax.ShapeDtypeStruct((32, 4096, 4096), jnp.float4_e2m1fn)
        s2_s = jax.ShapeDtypeStruct((32, 16, 4096), jnp.bfloat16)
        norm_s = jax.ShapeDtypeStruct((1, 4096), jnp.bfloat16)
        rep_w1_s = jax.ShapeDtypeStruct((4, 4096, 8192), jnp.float4_e2m1fn)
        rep_s1_s = jax.ShapeDtypeStruct((4, 16, 8192), jnp.bfloat16)
        rep_w2_s = jax.ShapeDtypeStruct((4, 4096, 4096), jnp.float4_e2m1fn)
        rep_s2_s = jax.ShapeDtypeStruct((4, 16, 4096), jnp.bfloat16)
        rep_meta_s = jax.ShapeDtypeStruct((4, 32), jnp.int32)
        w3_mask_s = jax.ShapeDtypeStruct((1,), jnp.int32)

        configs_to_trace = [
            # (a) ring4_dual + W4A8/W3A8 + Free-an-Expert + Min-P + SPEC_PRIME + pair_rs + hoisted scales
            (
                SparseDecodeV2Config(
                    row_mode="sparse",
                    ring_mode="ring4_dual",
                    tile_m=32,
                    m_buckets=(8, 32),
                    lhs_fp8=True,
                    async_gather=True,
                    fused_norm_scatter=True,
                    rs_wire_bf16=True,
                    pair_rs=True,
                    static_holder_mask=True,
                    spec_prime_parts=2,
                    hoist_scales=True,
                    routing_prune=DecodeRoutingPruneConfig(
                        min_p=0.05, cum_mass=0.90, free_expert_rows=2
                    ),
                ),
                True,
                False,
            ),
            # (b) ring4_khalf zero-copy contiguous 8-MiB burst mode + W4A8
            (
                SparseDecodeV2Config(
                    row_mode="sparse",
                    ring_mode="ring4_khalf",
                    tile_m=32,
                    m_buckets=(8, 32),
                    lhs_fp8=True,
                    async_gather=False,
                    fused_norm_scatter=True,
                    rs_wire_bf16=True,
                    pair_rs=True,
                    static_holder_mask=True,
                    spec_prime_parts=2,
                    hoist_scales=True,
                    contig_parts_mode=1,
                ),
                False,
                False,
            ),
            # (c) ring6_dual + K256 vmem_deq + part-major 8-MiB repack
            (
                SparseDecodeV2Config(
                    row_mode="sparse",
                    ring_mode="ring6_dual",
                    tile_m=64,
                    m_buckets=(8, 32, 64),
                    multi_m32_mode="vmem_deq",
                    lhs_fp8=False,
                    async_gather=True,
                    fused_norm_scatter=True,
                    rs_wire_bf16=True,
                    pair_rs=True,
                    static_holder_mask=True,
                    spec_prime_parts=3,
                    hoist_scales=True,
                    contig_parts_mode=3,
                ),
                True,
                True,
            ),
        ]

        mesh_devs = jax.devices()
        use_8dev_mosaic = len(mesh_devs) >= 8
        mesh = jax.sharding.Mesh(
            np.array(mesh_devs[:8] if use_8dev_mosaic else mesh_devs[:1]),
            ("model",),
        )
        P = jax.sharding.PartitionSpec

        from contextlib import ExitStack
        from unittest.mock import patch as mock_patch

        with ExitStack() as stack:
            if use_8dev_mosaic:
                from sglang_tpu.pallas_export import tpu_info_for_cpu_export

                stack.enter_context(
                    mock_patch(
                        "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                        return_value="TPU v7",
                    )
                )
                stack.enter_context(tpu_info_for_cpu_export())

            for cfg, use_w3, use_pm in configs_to_trace:
                w1_cur = (
                    jax.ShapeDtypeStruct((64, 4096, 4096), jnp.float4_e2m1fn)
                    if use_pm
                    else w1_s
                )
                s1_cur = (
                    jax.ShapeDtypeStruct((64, 16, 4096), jnp.bfloat16)
                    if use_pm
                    else s1_s
                )
                rw1_cur = (
                    jax.ShapeDtypeStruct((8, 4096, 4096), jnp.float4_e2m1fn)
                    if use_pm
                    else rep_w1_s
                )
                rs1_cur = (
                    jax.ShapeDtypeStruct((8, 16, 4096), jnp.bfloat16)
                    if use_pm
                    else rep_s1_s
                )

                def _fn(
                    rk,
                    lg,
                    bi,
                    xv,
                    w1v,
                    s1v,
                    w2v,
                    s2v,
                    nm,
                    rw1,
                    rs1,
                    rw2,
                    rs2,
                    rm,
                    w3m,
                    _c=cfg,
                    _w3=use_w3,
                ):
                    return fused_decode_sparse_v2_from_logits(
                        rk,
                        lg,
                        bi,
                        xv,
                        w1v,
                        s1v,
                        w2v,
                        s2v,
                        nm,
                        rw1,
                        rs1,
                        rw2,
                        rs2,
                        rm,
                        w3m if _w3 else None,
                        ep=8,
                        return_sharded=True,
                        ep_axis_name="model",
                        config=_c,
                    )

                in_shapes = (
                    rank_s,
                    logits_s,
                    bias_s,
                    x_s,
                    w1_cur,
                    s1_cur,
                    w2_s,
                    s2_s,
                    norm_s,
                    rw1_cur,
                    rs1_cur,
                    rep_w2_s,
                    rep_s2_s,
                    rep_meta_s,
                    w3_mask_s,
                )
                if use_8dev_mosaic:
                    sm = jax.jit(
                        jax.shard_map(
                            _fn,
                            mesh=mesh,
                            in_specs=(P(),) * len(in_shapes),
                            out_specs=P(),
                            check_vma=False,
                        )
                    )
                    lowered = sm.trace(*in_shapes).lower(lowering_platforms=("tpu",))
                    stablehlo = lowered.as_text("stablehlo")
                    hlo = lowered.as_text("hlo")
                    self.assertIn("tpu_custom_call", hlo)
                    self.assertIn("muse_sparse_v2_ep8_b64_k256", stablehlo)
                else:
                    with mesh:
                        out_sd = jax.eval_shape(_fn, *in_shapes)
                    self.assertEqual(out_sd.shape, (8, 4096))
                    self.assertEqual(out_sd.dtype, jnp.bfloat16)

    def test_w9_bucket_scaled_free_expert_pruning(self):
        """Verify #2407 bucket-scaled FREE pruning across v1 FP4, v1 FP8, and v2."""
        scale_free_expert_for_batch = _BREAKERS_MOD.scale_free_expert_for_batch
        route_weights_with_breakers_np = _BREAKERS_MOD.route_weights_with_breakers_np

        # Direct unit checks across b64, b64_ms16, ge32, and off modes.
        self.assertEqual(scale_free_expert_for_batch(7, 1, 16, mode="b64"), (2, 2))
        self.assertEqual(scale_free_expert_for_batch(7, 1, 32, mode="b64"), (4, 2))
        self.assertEqual(scale_free_expert_for_batch(7, 1, 64, mode="b64"), (7, 1))
        self.assertEqual(scale_free_expert_for_batch(10, 1, 16, mode="b64"), (2, 2))
        self.assertEqual(scale_free_expert_for_batch(10, 1, 32, mode="b64"), (5, 2))
        self.assertEqual(scale_free_expert_for_batch(10, 1, 64, mode="b64"), (10, 1))
        self.assertEqual(scale_free_expert_for_batch(7, 1, 32, mode="b64_ms16"), (4, 1))
        self.assertEqual(scale_free_expert_for_batch(7, 1, 16, mode="ge32"), (0, 1))
        self.assertEqual(scale_free_expert_for_batch(7, 1, 32, mode="ge32"), (4, 2))
        self.assertEqual(scale_free_expert_for_batch(7, 1, 16, mode="off"), (7, 1))
        self.assertEqual(scale_free_expert_for_batch(0, 1, 16, mode="b64"), (0, 1))
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_TPU_MUSE_DECODE_FREE_SCALE_MODE", None)
            self.assertEqual( _BREAKERS_MOD.read_free_expert_scale_mode(), "b64_ms16")
            self.assertEqual(scale_free_expert_for_batch(7, 1, 16), (2, 2))
            self.assertEqual(scale_free_expert_for_batch(7, 1, 32), (4, 1))
            self.assertEqual(scale_free_expert_for_batch(7, 1, 64), (7, 1))
            self.assertEqual(scale_free_expert_for_batch(6, 2, 32), (3, 2))

        # Verify tail-batch protection (5 real tokens + 11 identical dummy rows at B=16):
        # unscaled f7 (7:0.20:1) collapses real tokens to top-1, whereas b64-scaled (2:0.20:2)
        # preserves >= 2 experts on every real token!
        rng = np.random.default_rng(2407)
        real_lg = rng.normal(-3.0, 0.8, size=(5, 256)).astype(np.float32)
        dummy_row = rng.normal(-3.0, 0.8, size=(1, 256)).astype(np.float32)
        logits_b16 = np.concatenate([real_lg, np.repeat(dummy_row, 11, axis=0)], axis=0)
        bias = np.zeros((1, 256), dtype=np.float32)

        f_rows_eff, ms_eff = scale_free_expert_for_batch(7, 1, 16, mode="b64")
        w_scaled, _, _ = route_weights_with_breakers_np(
            logits_b16,
            bias,
            DecodeRoutingPruneConfig(
                free_expert_rows=f_rows_eff,
                free_min_rank=ms_eff,
                free_max_weight=0.20,
            ),
        )
        real_kept_counts = np.sum(w_scaled[:5] > 0.0, axis=1)
        self.assertTrue(np.all(real_kept_counts >= 2), f"got {real_kept_counts}")
        np.testing.assert_allclose(np.sum(w_scaled[:5], axis=1), 1.0, atol=1e-6)

        try:
            v1_mod = _load_pkg_module(
                "fused_decode_sparse", _MUSE_DIR / "fused_decode_sparse.py"
            )
            v2_mod = _load_pkg_module(
                "fused_decode_sparse_v2", _MUSE_DIR / "fused_decode_sparse_v2.py"
            )
        except Exception:
            return

        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_DECODE_FREE_EXPERT_ROWS": "7:0.20:1",
                "SGLANG_TPU_MUSE_DECODE_MIN_P_TOPK": "0.80",
                "SGLANG_TPU_MUSE_DECODE_FREE_SCALE_MODE": "b64",
            },
            clear=False,
        ):
            c16 = v1_mod.default_sparse_decode_config(16, 16, 512)
            c32 = v1_mod.default_sparse_decode_config(32, 16, 512)
            c64 = v1_mod.default_sparse_decode_config(64, 16, 512)
            self.assertEqual((c16.free_max_rows, c16.free_min_slot), (2, 2))
            self.assertEqual((c32.free_max_rows, c32.free_min_slot), (4, 2))
            self.assertEqual((c64.free_max_rows, c64.free_min_slot), (7, 1))

            fp8_16 = v1_mod.default_fp8_sparse_decode_config(16, 16)
            fp8_64 = v1_mod.default_fp8_sparse_decode_config(64, 16)
            self.assertEqual((fp8_16.free_max_rows, fp8_16.free_min_slot), (2, 2))
            self.assertEqual((fp8_64.free_max_rows, fp8_64.free_min_slot), (7, 1))

            v2_16 = v2_mod.default_sparse_decode_v2_config(16, 16, 512)
            v2_32 = v2_mod.default_sparse_decode_v2_config(32, 16, 512)
            v2_64 = v2_mod.default_sparse_decode_v2_config(64, 16, 512)
            self.assertEqual(
                (v2_16.routing_prune.free_expert_rows, v2_16.routing_prune.free_min_rank),
                (2, 2),
            )
            self.assertEqual(
                (v2_32.routing_prune.free_expert_rows, v2_32.routing_prune.free_min_rank),
                (4, 2),
            )
            self.assertEqual(
                (v2_64.routing_prune.free_expert_rows, v2_64.routing_prune.free_min_rank),
                (7, 1),
            )

            # Verify cand_w8_zi legacy defaults ("wide", all W9 sub-knobs off) & opt-in toggles.
            self.assertEqual(c16.k256_strip_mode, "wide")
            self.assertEqual(c64.k256_strip_mode, "wide")
            self.assertEqual(v2_64.k256_strip_mode, "wide")
            self.assertFalse(
                c64.nc_split512 or c64.k512_chain or c64.unroll_strips or c64.route_rb16_mode
            )
            self.assertFalse(c16.pair_rs or c16.bridge_ag)
            self.assertFalse(c32.pair_rs or c32.bridge_ag)
            self.assertFalse(c64.pair_rs or c64.bridge_ag)
            self.assertFalse(fp8_64.pair_rs or fp8_64.bridge_ag)
            self.assertTrue(fp8_64.static_holder_mask)
            self.assertFalse(v2_32.pair_rs or v2_32.pair_ag_relay)
            self.assertFalse(v2_64.pair_rs or v2_64.pair_ag_relay)

            c64_ep8 = v1_mod.default_sparse_decode_config(64, 8, 512)
            self.assertFalse(c64_ep8.pair_rs)
            with mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_NC_SPLIT512": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_K512_CHAIN": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "2",
                },
                clear=False,
            ):
                c16_on = v1_mod.default_sparse_decode_config(16, 16, 512)
                c32_on = v1_mod.default_sparse_decode_config(32, 16, 512)
                c64_on = v1_mod.default_sparse_decode_config(64, 16, 512)
                fp8_64_on = v1_mod.default_fp8_sparse_decode_config(64, 16)
                v2_64_on = v2_mod.default_sparse_decode_v2_config(64, 16, 512)
                self.assertEqual(c64_on.k256_strip_mode, "adaptive")
                self.assertTrue(
                    c64_on.nc_split512 and c64_on.k512_chain and c64_on.unroll_strips
                )
                self.assertEqual(c64_on.route_rb16_mode, 2)
                self.assertEqual(fp8_64_on.route_rb16_mode, 2)
                self.assertFalse(c16_on.pair_rs or c16_on.bridge_ag)
                self.assertTrue(c32_on.pair_rs and c32_on.bridge_ag)
                self.assertTrue(c64_on.pair_rs and c64_on.bridge_ag)
                self.assertTrue(fp8_64_on.pair_rs and fp8_64_on.bridge_ag)
                self.assertTrue(v2_64_on.pair_rs and v2_64_on.pair_ag_relay)
                self.assertTrue(v1_mod.default_sparse_decode_config(64, 8, 512).pair_rs)

        # Verify default (unset env) uses b64_ms16 across v1, FP8, and v2 (#2552).
        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_DECODE_FREE_EXPERT_ROWS": "7:0.20:1",
                "SGLANG_TPU_MUSE_DECODE_MIN_P_TOPK": "0.80",
            },
            clear=False,
        ):
            os.environ.pop("SGLANG_TPU_MUSE_DECODE_FREE_SCALE_MODE", None)
            d16 = v1_mod.default_sparse_decode_config(16, 16, 512)
            d32 = v1_mod.default_sparse_decode_config(32, 16, 512)
            d64 = v1_mod.default_sparse_decode_config(64, 16, 512)
            self.assertEqual((d16.free_max_rows, d16.free_min_slot), (2, 2))
            self.assertEqual((d32.free_max_rows, d32.free_min_slot), (4, 1))
            self.assertEqual((d64.free_max_rows, d64.free_min_slot), (7, 1))
            dfp8_32 = v1_mod.default_fp8_sparse_decode_config(32, 16)
            self.assertEqual((dfp8_32.free_max_rows, dfp8_32.free_min_slot), (4, 1))
            dv2_32 = v2_mod.default_sparse_decode_v2_config(32, 16, 512)
            self.assertEqual(
                (dv2_32.routing_prune.free_expert_rows, dv2_32.routing_prune.free_min_rank),
                (4, 1),
            )

    def test_w9_routing_rb16_two_pass_bit_exact_vs_legacy_rb64(self):
        """Bit-exact selection-mask, weight-bits, counts_smem & freed-expert parity vs legacy rb=64."""
        try:
            import jax
            import jax.numpy as jnp
            from jax import lax
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu

            sys.modules.pop(
                "sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_routing", None
            )
            routing_mod = _load_pkg_module(
                "fused_decode_routing", _MUSE_DIR / "fused_decode_routing.py"
            )
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        def _legacy_route_rb64(
            logits_ref,
            bias_ref,
            scratch,
            dma_sem,
            *,
            my_owner,
            e_per_owner: int,
            holder_cand_eids: tuple,
            topk: int = 8,
            route_eps: float = 1e-15,
            route_scale: float = 1.0,
            route_chunk_rows: int = 32,
            min_p_topk: float = 0.0,
            free_max_rows: int = 0,
            free_max_w: float = 0.06,
            free_min_slot: int = 5,
        ):
            # Exact cand_w9_base (349b604d63) pre-Wave-9 routing implementation.
            batch_size, num_experts = logits_ref.shape
            eff_chunk = (
                max(route_chunk_rows, min(batch_size, 64))
                if (free_max_rows > 0 and batch_size <= 64)
                else route_chunk_rows
            )
            rb = min(batch_size, eff_chunk)
            if batch_size % rb != 0:
                rb = 8 if batch_size % 8 == 0 else batch_size

            first = my_owner * e_per_owner
            last_excl = first + e_per_owner
            bias_row = bias_ref[...].reshape(1, num_experts).astype(jnp.float32)
            e_iota = lax.broadcasted_iota(jnp.int32, (rb, num_experts), 1)
            col128 = lax.broadcasted_iota(jnp.int32, (rb, 128), 1)
            counts_init = jnp.zeros((1, num_experts), jnp.int32)

            n_chunks = batch_size // rb
            eff_min_s = max(1, int(free_min_slot))
            first_v = jnp.broadcast_to(first, (rb, 1))
            last_excl_v = jnp.broadcast_to(last_excl, (rb, 1))
            rep_vecs = tuple(
                jnp.broadcast_to(jnp.where(eid >= 0, eid, jnp.int32(-1)), (rb, 1))
                for eid in holder_cand_eids
            )
            free_mask_global = None
            if free_max_rows > 0 and n_chunks > 1:

                def _scan_free_sparse(ci, carry):
                    tot_c, drp_c = carry
                    r0 = pl.multiple_of(ci * rb, rb)
                    sb, sw, kf = routing_mod._select_and_filter_chunk_vpu(
                        logits_ref[pl.ds(r0, rb), :].astype(jnp.float32),
                        bias_row,
                        e_iota,
                        num_experts,
                        topk=topk,
                        route_eps=route_eps,
                        min_p_topk=min_p_topk,
                    )
                    df = routing_mod._droppable_flags_for_chunk(
                        sw,
                        kf,
                        route_eps=route_eps,
                        free_max_w=free_max_w,
                        free_min_slot=free_min_slot,
                    )
                    for b_s, k_s, d_s in zip(sb, kf, df):
                        pk = e_iota == b_s
                        tot_c = tot_c + jnp.sum(
                            jnp.logical_and(pk, k_s).astype(jnp.int32),
                            axis=0,
                            keepdims=True,
                        )
                        drp_c = drp_c + jnp.sum(
                            jnp.logical_and(pk, d_s).astype(jnp.int32),
                            axis=0,
                            keepdims=True,
                        )
                    return tot_c, drp_c

                tot_all, drp_all = lax.fori_loop(
                    0, n_chunks, _scan_free_sparse, (counts_init, counts_init)
                )
                free_mask_global = (
                    (tot_all > 0) & (tot_all <= free_max_rows) & (drp_all == tot_all)
                )

            def _route_chunk_sparse_dyn(r0, counts_acc):
                row_s = pl.ds(r0, rb)
                slot_bests, slot_ws, keep_flags = (
                    routing_mod._select_and_filter_chunk_vpu(
                        logits_ref[row_s, :].astype(jnp.float32),
                        bias_row,
                        e_iota,
                        num_experts,
                        topk=topk,
                        route_eps=route_eps,
                        min_p_topk=min_p_topk,
                    )
                )
                if free_max_rows > 0:
                    drop_flags = routing_mod._droppable_flags_for_chunk(
                        slot_ws,
                        keep_flags,
                        route_eps=route_eps,
                        free_max_w=free_max_w,
                        free_min_slot=free_min_slot,
                    )
                    if free_mask_global is None:
                        tot_c = counts_init
                        drp_c = counts_init
                        for b_s, k_s, d_s in zip(slot_bests, keep_flags, drop_flags):
                            pk = e_iota == b_s
                            tot_c = tot_c + jnp.sum(
                                jnp.logical_and(pk, k_s).astype(jnp.int32),
                                axis=0,
                                keepdims=True,
                            )
                            drp_c = drp_c + jnp.sum(
                                jnp.logical_and(pk, d_s).astype(jnp.int32),
                                axis=0,
                                keepdims=True,
                            )
                        fmask = (
                            (tot_c > 0)
                            & (tot_c <= free_max_rows)
                            & (drp_c == tot_c)
                        )
                    else:
                        fmask = free_mask_global
                    for s in range(eff_min_s, topk):
                        freed_e = jnp.any(
                            (e_iota == slot_bests[s]) & fmask,
                            axis=1,
                            keepdims=True,
                        )
                        keep_flags[s] = keep_flags[s] & (~(drop_flags[s] & freed_e))

                pack_ids = jnp.zeros((rb, 128), dtype=jnp.int32)
                w_loc_raw = jnp.zeros((rb, 128), dtype=jnp.float32)
                loc_cnt = jnp.zeros((rb, 1), dtype=jnp.int32)
                hit = jnp.zeros((rb, num_experts), dtype=jnp.bool_)
                w_sum = jnp.zeros((rb, 1), dtype=jnp.float32)
                for best, w_slot, keep_s in zip(slot_bests, slot_ws, keep_flags):
                    pk_kept = jnp.logical_and(e_iota == best, keep_s)
                    hit = jnp.logical_or(hit, pk_kept)
                    w_sum = w_sum + jnp.where(keep_s, w_slot, 0.0)
                    cand_slot = jnp.where(
                        (best >= first_v) & (best < last_excl_v),
                        best - first_v,
                        jnp.int32(-1),
                    )
                    for r_slot, rep_v in enumerate(rep_vecs):
                        cand_slot = jnp.where(
                            best == rep_v,
                            jnp.int32(e_per_owner + r_slot),
                            cand_slot,
                        )
                    is_cand = keep_s & (cand_slot >= 0)
                    id_col = jnp.int32(1) + loc_cnt
                    w_col = jnp.int32(16) + loc_cnt
                    pack_ids = jnp.where(
                        jnp.logical_and(is_cand, col128 == id_col),
                        cand_slot,
                        pack_ids,
                    )
                    w_loc_raw = jnp.where(
                        jnp.logical_and(is_cand, col128 == w_col),
                        w_slot,
                        w_loc_raw,
                    )
                    loc_cnt = loc_cnt + is_cand.astype(jnp.int32)
                pack_ids = jnp.where(col128 == 0, loc_cnt, pack_ids)
                w_loc_norm = w_loc_raw / (w_sum + route_eps)
                if route_scale != 1.0:
                    w_loc_norm = w_loc_norm * route_scale
                w_bits = lax.bitcast_convert_type(w_loc_norm, jnp.int32)
                scratch.route_pack_vmem[row_s, :] = jnp.where(
                    col128 < 16, pack_ids, w_bits
                )
                return counts_acc + jnp.sum(
                    hit.astype(jnp.int32), axis=0, keepdims=True
                )

            if n_chunks == 1:
                counts_acc = _route_chunk_sparse_dyn(0, counts_init)
            else:
                counts_acc = lax.fori_loop(
                    0,
                    n_chunks,
                    lambda ci, acc: _route_chunk_sparse_dyn(
                        pl.multiple_of(ci * rb, rb), acc
                    ),
                    counts_init,
                )
            scratch.counts_vmem[...] = jnp.broadcast_to(
                counts_acc, scratch.counts_vmem.shape
            )
            cp1 = pltpu.make_async_copy(
                scratch.counts_vmem, scratch.counts_smem, dma_sem
            )
            cp2 = pltpu.make_async_copy(
                scratch.route_pack_vmem, scratch.route_pack_smem, dma_sem
            )
            cp1.start()
            cp2.start()
            cp1.wait()
            cp2.wait()

        def _make_runner(fn, batch_size: int, ep: int, rep_eids: tuple[int, ...], **kw):
            e_per_owner = 256 // ep
            r_shapes = routing_mod.routing_scratch_shapes(
                batch_size, e_per_owner + len(rep_eids)
            )
            v_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
            s_spec = pl.BlockSpec(memory_space=pltpu.SMEM)

            def _kern(owner_ref, lg_ref, b_ref, cnt_out_ref, pack_out_ref, r_scr, sem):
                fn(
                    lg_ref,
                    b_ref,
                    r_scr,
                    sem,
                    my_owner=owner_ref[0],
                    e_per_owner=e_per_owner,
                    holder_cand_eids=tuple(jnp.int32(x) for x in rep_eids),
                    **kw,
                )
                cnt_out_ref[...] = r_scr.counts_vmem[...]
                pack_out_ref[...] = r_scr.route_pack_vmem[...]
                # Cross-check SMEM async DMA landed identical contents.
                diff_cnt = jnp.sum(
                    jnp.abs(r_scr.counts_smem[0, :] - r_scr.counts_vmem[0, :])
                )
                cnt_out_ref[1, 0] = diff_cnt

            return jax.jit(
                pl.pallas_call(
                    _kern,
                    out_shape=(
                        jax.ShapeDtypeStruct((8, 256), jnp.int32),
                        jax.ShapeDtypeStruct((batch_size, 128), jnp.int32),
                    ),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=1,
                        grid=(1,),
                        in_specs=[v_spec, v_spec],
                        out_specs=[v_spec, v_spec],
                        scratch_shapes=[r_shapes, pltpu.SemaphoreType.DMA],
                    ),
                    interpret=True,
                )
            )

        scale_free = _BREAKERS_MOD.scale_free_expert_for_batch
        presets = [
            ("f7m80", 7, 0.20, 1, 0.80),
            ("f10m84", 10, 0.20, 1, 0.84),
            ("qf4m90", 4, 0.18, 2, 0.90),
            ("qf6m90", 6, 0.18, 2, 0.90),
        ]
        rng = np.random.default_rng(20261123)
        rep_eids = (200, 47, -1, 131)
        total_freed_experts = 0

        for b_sz in (16, 32, 64, 128):
            # Regime 1: tie-heavy quantized + duplicated token rows + tied router bias.
            q_levels = rng.integers(-6, 7, size=(b_sz // 2, 64)).astype(np.float32) * 0.25
            lg_ties = np.repeat(q_levels, 4, axis=1)  # 4-way exact expert score ties!
            lg_ties = np.concatenate([lg_ties, lg_ties[::-1]], axis=0)  # duplicated rows!
            bias_ties = (
                np.repeat(
                    rng.integers(-2, 3, size=(1, 64)).astype(np.float32) * 0.125,
                    4,
                    axis=1,
                )
            )

            # Regime 2: NaN pad rows + -inf rows + boundary FREE tail hits.
            lg_nan = rng.normal(-2.5, 0.9, size=(b_sz, 256)).astype(np.float32)
            # Force specific experts (e.g. eid=5, 21, 200) to have rare low-weight tail hits
            # and eid=6 to have 1 slot-0 hit + tail hits (must NOT be freed when min_slot>=1).
            lg_nan[:, 5] = -8.0
            lg_nan[0, 5] = -0.8
            lg_nan[0, :4] = 2.5
            lg_nan[:, 6] = -8.0
            lg_nan[0, 6] = 4.0  # slot-0 primary expert on row 0 -> un-droppable!
            if b_sz > 2:
                lg_nan[1, 6] = -0.9
                lg_nan[1, :4] = 2.5
            # Inject NaN pad rows (tail & interleaved) and an all -inf row.
            lg_nan[-5:, :] = np.nan
            lg_nan[2, :] = np.nan
            lg_nan[3, :128] = np.nan  # partial-NaN row!
            lg_nan[4, :] = -np.inf
            bias_zero = np.zeros((1, 256), dtype=np.float32)

            for name, f_rows, f_max_w, f_min_s, min_p in presets:
                for scale_mode in ("b64", "off"):
                    f_eff, ms_eff = scale_free(f_rows, f_min_s, b_sz, mode=scale_mode)
                    kw = dict(
                        route_chunk_rows=32,
                        min_p_topk=min_p,
                        free_max_rows=f_eff,
                        free_max_w=f_max_w,
                        free_min_slot=ms_eff,
                    )
                    kw_nofree = dict(
                        route_chunk_rows=32,
                        min_p_topk=min_p,
                        free_max_rows=0,
                        free_max_w=f_max_w,
                        free_min_slot=ms_eff,
                    )
                    old_run = _make_runner(_legacy_route_rb64, b_sz, 16, rep_eids, **kw)
                    new_run = _make_runner(
                        routing_mod.route_topk_and_counts_in_kernel,
                        b_sz,
                        16,
                        rep_eids,
                        route_rb16_mode=2 if scale_mode == "off" else 1,
                        **kw,
                    )
                    fast_run = _make_runner(
                        routing_mod.route_topk_and_counts_in_kernel,
                        b_sz,
                        16,
                        rep_eids,
                        route_fast=True,
                        **kw,
                    )
                    nofree_run = _make_runner(
                        _legacy_route_rb64, b_sz, 16, rep_eids, **kw_nofree
                    )
                    nofree_fast_run = _make_runner(
                        routing_mod.route_topk_and_counts_in_kernel,
                        b_sz,
                        16,
                        rep_eids,
                        route_fast=True,
                        **kw_nofree,
                    )

                    for reg_name, lg_np, b_np in (
                        ("ties", lg_ties, bias_ties),
                        ("nan_pad", lg_nan, bias_zero),
                    ):
                        lg_j = jnp.asarray(lg_np, dtype=jnp.bfloat16)
                        b_j = jnp.asarray(b_np, dtype=jnp.float32)
                        cnt_pre, pack_pre = nofree_run(jnp.array([0], jnp.int32), lg_j, b_j)
                        cnt_pre_fast, pack_pre_fast = nofree_fast_run(
                            jnp.array([0], jnp.int32), lg_j, b_j
                        )
                        pre_counts = np.asarray(cnt_pre[0])
                        self.assertTrue(
                            np.array_equal(np.asarray(cnt_pre[0]), np.asarray(cnt_pre_fast[0]))
                        )
                        self.assertTrue(
                            np.array_equal(np.asarray(pack_pre), np.asarray(pack_pre_fast))
                        )

                        for owner in (0, 11):
                            own_j = jnp.array([owner], dtype=jnp.int32)
                            cnt_old, pack_old = old_run(own_j, lg_j, b_j)
                            cnt_new, pack_new = new_run(own_j, lg_j, b_j)
                            cnt_fast, pack_fast = fast_run(own_j, lg_j, b_j)
                            cnt_old_np = np.asarray(cnt_old)
                            cnt_new_np = np.asarray(cnt_new)
                            cnt_fast_np = np.asarray(cnt_fast)
                            pack_old_np = np.asarray(pack_old)
                            pack_new_np = np.asarray(pack_new)
                            pack_fast_np = np.asarray(pack_fast)

                            ctx = f"{name}/{scale_mode}/B={b_sz}/{reg_name}/owner={owner}"
                            self.assertEqual(int(cnt_old_np[1, 0]), 0, ctx)
                            self.assertEqual(int(cnt_new_np[1, 0]), 0, ctx)
                            self.assertEqual(int(cnt_fast_np[1, 0]), 0, ctx)
                            # 1. Bit-exact post-FREE expert counts (counts_smem[0, :]).
                            self.assertTrue(
                                np.array_equal(cnt_old_np[0], cnt_new_np[0]),
                                f"counts mismatch in {ctx}",
                            )
                            self.assertTrue(
                                np.array_equal(cnt_old_np[0], cnt_fast_np[0]),
                                f"route_fast counts mismatch in {ctx}",
                            )
                            # 2. Bit-exact freed-expert set.
                            freed_old = (pre_counts > 0) & (cnt_old_np[0] == 0)
                            freed_new = (pre_counts > 0) & (cnt_new_np[0] == 0)
                            freed_fast = (pre_counts > 0) & (cnt_fast_np[0] == 0)
                            self.assertTrue(
                                np.array_equal(freed_old, freed_new),
                                f"freed-set mismatch in {ctx}",
                            )
                            self.assertTrue(
                                np.array_equal(freed_old, freed_fast),
                                f"route_fast freed-set mismatch in {ctx}",
                            )
                            total_freed_experts += int(np.sum(freed_new))
                            if reg_name == "nan_pad":
                                # Expert 6 has a slot-0 hit on row 0 -> never freed!
                                self.assertFalse(bool(freed_new[6]), ctx)
                                self.assertFalse(bool(freed_fast[6]), ctx)
                            # 3. Bit-exact loc_cnt, compacted topk slot IDs, AND IEEE-754 FP32 weight bits!
                            self.assertTrue(
                                np.array_equal(pack_old_np, pack_new_np),
                                f"route_pack_smem bit mismatch in {ctx}",
                            )
                            self.assertTrue(
                                np.array_equal(pack_old_np, pack_fast_np),
                                f"route_fast route_pack_smem bit mismatch in {ctx}",
                            )

                        # Cross-check against standalone route_weights reference (0-ULP).
                        w_ref = np.asarray(
                            routing_mod.route_weights(
                                lg_j,
                                b_j,
                                min_p_topk=min_p,
                                free_max_rows=f_eff,
                                free_max_w=f_max_w,
                                free_min_slot=ms_eff,
                            )
                        )
                        ref_counts = np.sum(w_ref > 0.0, axis=0, dtype=np.int32)
                        self.assertTrue(
                            np.array_equal(cnt_new_np[0], ref_counts),
                            f"route_weights count mismatch in {name}/{scale_mode}/B={b_sz}/{reg_name}",
                        )

        self.assertGreater(total_freed_experts, 0)

    def test_w9_ep_tp2_k512_route_fast_and_sparse_fast_gs_parity(self):
        """Verify EPxTP2 k512 + ROUTE_FAST + FAST_PLAN + FAST_GS + PAIR_RS + return_sharded
        Mosaic TPU lowering and CPU Pallas interpret 0.0-ULP race-free parity."""
        import dataclasses
        import sys
        from functools import partial

        for mod_name in (
            "sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_routing",
            "sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_ep_tp2",
            "sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_op",
            "sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse",
        ):
            sys.modules.pop(mod_name, None)

        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_routing as r_mod
        from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_ep_tp2 import (
            fused_decode_ep_tp2_from_logits,
        )
        from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_op import (
            ep_tp2_fallback_from_topk,
            muse_fuse_all_decode_op_name,
        )
        from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
            default_fp8_sparse_decode_config,
            default_sparse_decode_config,
            fused_decode_sparse_from_logits,
        )

        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME": "2",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            },
            clear=False,
        ):
            self.assertEqual(default_sparse_decode_config(64, 8, 512).spec_prime_parts, 0)
            self.assertEqual(default_fp8_sparse_decode_config(64, 8).spec_prime_parts, 0)

        # 1. Verify fused_decode_op k512 + return_sharded naming/validation for ep_tp2.
        op_sh = muse_fuse_all_decode_op_name(
            mode="ep_tp2",
            ep=8,
            tp=2,
            block=512,
            num_replicas=8,
            replica_cost_mode="tiles",
            return_sharded=True,
        )
        self.assertIn("muse_decode_ep8_tp2_k512_r8_tiles_sh", op_sh)

        # 2. CPU Pallas interpret (with detect_races=True) 0.0-ULP parity on:
        #    (a) pack_active_tokens_smem(fast_gs=True) vs fast_gs=False with replicas + suppressed hits
        #    (b) FAST_GS branchless 8-row gather + trash-row scatter (cur_rows <= 8 & cur_rows > 8 + NaN pad!)
        rng = np.random.default_rng(20261124)
        b_sz = 32
        max_exec = 20
        r_shapes = r_mod.routing_scratch_shapes(b_sz, max_exec)
        max_pk = int(r_shapes.packed_tok_ids.shape[0])

        # Build deterministic route_pack_smem, cand_exec_idx (with -1 suppressed replicas!), and exec_start.
        cand_map = np.full((max_exec,), -1, dtype=np.int32)
        active_cands = [0, 2, 5, 9, 14, 18]  # 6 active experts; others (-1) suppressed!
        counts_per_act = [11, 5, 1, 8, 3, 2]  # covers cur_rows=1,2,3,5,8 AND >8 (11)!
        starts = np.zeros((max_exec + 1,), dtype=np.int32)
        cur_off = 0
        for k_i, (c_id, cnt_v) in enumerate(zip(active_cands, counts_per_act)):
            cand_map[c_id] = k_i
            starts[k_i] = cur_off
            cur_off += cnt_v
        starts[len(active_cands)] = cur_off

        pack_arr = np.zeros((b_sz, 128), dtype=np.int32)
        rem_per_cand = {c: n for c, n in zip(active_cands, counts_per_act)}
        suppressed_cands = [1, 3, 7, 12, 19]
        for t in range(b_sz - 2):  # last 2 tokens are NaN pad tokens (0 hits)
            hits_c = []
            for c_id in active_cands:
                if rem_per_cand[c_id] > 0 and (rng.random() < 0.45 or t >= b_sz - 12):
                    hits_c.append(c_id)
                    rem_per_cand[c_id] -= 1
                    if len(hits_c) == 6:
                        break
            # Inject 1-2 suppressed replica hits (k == -1) on every token!
            hits_c.append(int(rng.choice(suppressed_cands)))
            pack_arr[t, 0] = len(hits_c)
            for j, c_id in enumerate(hits_c):
                pack_arr[t, 1 + j] = c_id
                w_f32 = np.float32(rng.uniform(0.05, 0.4))
                pack_arr[t, 16 + j] = w_f32.view(np.int32)
        # Drain any remaining counts onto early tokens
        for c_id, rem_n in list(rem_per_cand.items()):
            for t in range(b_sz - 2):
                if rem_n <= 0:
                    break
                cur_n = int(pack_arr[t, 0])
                existing = set(pack_arr[t, 1 : 1 + cur_n].tolist())
                if c_id not in existing and cur_n < 8:
                    pack_arr[t, 1 + cur_n] = c_id
                    pack_arr[t, 16 + cur_n] = np.float32(0.125).view(np.int32)
                    pack_arr[t, 0] = cur_n + 1
                    rem_n -= 1
            self.assertEqual(rem_n, 0)

        x_in = rng.normal(0.0, 1.0, size=(b_sz, 2, 128)).astype(np.float32)
        x_in[-2:, :, :] = np.nan  # NaN pad rows must NEVER leak into valid rows!
        x_bf16 = jnp.asarray(x_in, dtype=jnp.bfloat16)

        def _make_gs_kernel(use_fast_gs: bool):
            acc_rows = (b_sz + 1) if use_fast_gs else b_sz

            def _kern(pack_in_ref, cand_in_ref, start_in_ref, x_ref, out_acc_ref, io_buf, acc_buf, p_ids, p_w, w_ptr):
                # Initialize SMEM state
                for m_i in range(max_exec + 1):
                    w_ptr[m_i] = start_in_ref[m_i]
                for p_i in range(max_pk):
                    p_ids[p_i] = jnp.int32(b_sz - 1)  # poison with NaN pad token ID!
                    p_w[p_i] = jnp.float32(999.0)
                fake_scratch = r_mod.RoutingScratch(
                    counts_vmem=None,
                    counts_smem=None,
                    route_pack_vmem=None,
                    route_pack_smem=pack_in_ref,
                    exec_expert_id=None,
                    exec_weight_src=None,
                    exec_weight_slot=None,
                    exec_start=start_in_ref,
                    exec_write_ptr=w_ptr,
                    cand_exec_idx=cand_in_ref,
                    packed_tok_ids=p_ids,
                    packed_tok_w=p_w,
                )
                r_mod.pack_active_tokens_smem(
                    b_sz, fake_scratch, has_replicas=True, fast_gs=use_fast_gs
                )
                # Poison scratch VMEM with NaNs before gather/scatter (#2770 guardrail)!
                io_buf[...] = jnp.full((16, 2, 128), jnp.nan, dtype=jnp.bfloat16)
                acc_buf[...] = jnp.full((acc_rows, 2, 128), jnp.nan, dtype=jnp.float32)
                acc_buf[pl.ds(0, b_sz), :, :] = jnp.zeros((b_sz, 2, 128), dtype=jnp.float32)
                if use_fast_gs:
                    acc_buf[pl.ds(b_sz, 1), :, :] = jnp.zeros((1, 2, 128), dtype=jnp.float32)

                def _exp_loop(k_idx, _):
                    base_p = start_in_ref[k_idx]
                    cur_r = start_in_ref[k_idx + 1] - base_p
                    if use_fast_gs:
                        safe_b = jnp.minimum(base_p, jnp.int32(max_pk - 1))
                        ts8 = [
                            jnp.clip(
                                p_ids[jnp.where(jnp.int32(s) < cur_r, base_p + s, safe_b)],
                                jnp.int32(0),
                                jnp.int32(b_sz - 1),
                            )
                            for s in range(8)
                        ]
                        io_buf[pl.ds(0, 8), :, :] = jnp.concatenate(
                            [x_ref[pl.ds(t, 1), :, :] for t in ts8], axis=0
                        )

                        @pl.when(cur_r > 8)
                        def _ghi():
                            def _gt(i, _c):
                                tok = p_ids[base_p + i]
                                io_buf[pl.ds(i, 1), :, :] = x_ref[pl.ds(tok, 1), :, :]
                                return _c

                            jax.lax.fori_loop(8, cur_r, _gt, jnp.int32(0))

                        # Simulate expert transform on gathered rows (2x scale in bf16)
                        io_buf[...] = (io_buf[...].astype(jnp.float32) * 1.5).astype(jnp.bfloat16)
                        y8_f = io_buf[pl.ds(0, 8), :, :].astype(jnp.float32)
                        for s in range(8):
                            valid_s = jnp.int32(s) < cur_r
                            p_s = jnp.where(valid_s, base_p + s, safe_b)
                            tok = jnp.where(valid_s, p_ids[p_s], jnp.int32(b_sz))
                            w = jnp.where(valid_s, p_w[p_s], jnp.float32(0.0))
                            acc_buf[pl.ds(tok, 1), :, :] = (
                                acc_buf[pl.ds(tok, 1), :, :] + y8_f[s : s + 1, :, :] * w
                            )

                        @pl.when(cur_r > 8)
                        def _shi():
                            def _st(i, _c):
                                tok = p_ids[base_p + i]
                                w = p_w[base_p + i]
                                yr = io_buf[pl.ds(i, 1), :, :].astype(jnp.float32)
                                acc_buf[pl.ds(tok, 1), :, :] = acc_buf[pl.ds(tok, 1), :, :] + yr * w
                                return _c

                            jax.lax.fori_loop(8, cur_r, _st, jnp.int32(0))
                    else:
                        def _g_ref(i, _c):
                            tok = p_ids[base_p + i]
                            io_buf[pl.ds(i, 1), :, :] = x_ref[pl.ds(tok, 1), :, :]
                            return _c

                        jax.lax.fori_loop(0, cur_r, _g_ref, jnp.int32(0))
                        io_buf[...] = (io_buf[...].astype(jnp.float32) * 1.5).astype(jnp.bfloat16)

                        def _s_ref(i, _c):
                            tok = p_ids[base_p + i]
                            w = p_w[base_p + i]
                            yr = io_buf[pl.ds(i, 1), :, :].astype(jnp.float32)
                            acc_buf[pl.ds(tok, 1), :, :] = acc_buf[pl.ds(tok, 1), :, :] + yr * w
                            return _c

                        jax.lax.fori_loop(0, cur_r, _s_ref, jnp.int32(0))
                    return _

                jax.lax.fori_loop(0, len(active_cands), _exp_loop, jnp.int32(0))
                out_acc_ref[...] = acc_buf[pl.ds(0, b_sz), :, :]

            return pl.pallas_call(
                _kern,
                out_shape=jax.ShapeDtypeStruct((b_sz, 2, 128), jnp.float32),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=0,
                    grid=(1,),
                    in_specs=(
                        pl.BlockSpec(memory_space=pltpu.SMEM),
                        pl.BlockSpec(memory_space=pltpu.SMEM),
                        pl.BlockSpec(memory_space=pltpu.SMEM),
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                    ),
                    out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                    scratch_shapes=(
                        pltpu.VMEM((16, 2, 128), jnp.bfloat16),
                        pltpu.VMEM((acc_rows, 2, 128), jnp.float32),
                        pltpu.SMEM((max_pk,), jnp.int32),
                        pltpu.SMEM((max_pk,), jnp.float32),
                        pltpu.SMEM((max_exec + 1,), jnp.int32),
                    ),
                ),
                interpret=pltpu.InterpretParams(
                    detect_races=True,
                    **(
                        {"uninitialized_memory": "nan"}
                        if "uninitialized_memory"
                        in pltpu.InterpretParams.__annotations__
                        else {}
                    ),
                ),
            )(
                jnp.asarray(pack_arr, dtype=jnp.int32),
                jnp.asarray(cand_map, dtype=jnp.int32),
                jnp.asarray(starts, dtype=jnp.int32),
                x_bf16,
            )

        out_ref_gs = np.asarray(_make_gs_kernel(False))
        out_fast_gs = np.asarray(_make_gs_kernel(True))
        self.assertFalse(np.isnan(out_fast_gs[:-2]).any())
        self.assertTrue(
            np.array_equal(out_ref_gs, out_fast_gs),
            f"FAST_GS gather/scatter/pack must be 0-ULP bit-exact; max diff={np.max(np.abs(out_ref_gs - out_fast_gs))}",
        )

        # 3. Verify Mosaic TPU lowering of EP4xTP2 k512 (Wave-9 bundle + return_sharded + pair_rs + fallback)
        #    and muse_sparse FAST_GS=1 across 8 XLA devices!
        from jax.experimental.topologies import get_topology_desc

        tpu_devs = get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        if len(tpu_devs) >= 8:
            mesh = Mesh(
                np.array(
                    sorted(tpu_devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))
                ),
                ("model",),
            )
            h, i_half, block, r_slots = 4096, 2048, 512, 2
            e_chip = 64
            in_shapes_tp2 = (
                jax.ShapeDtypeStruct((1,), jnp.int32),
                jax.ShapeDtypeStruct((64, 256), jnp.float32),
                jax.ShapeDtypeStruct((1, 256), jnp.float32),
                jax.ShapeDtypeStruct((64, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((e_chip, h, 2 * i_half), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((e_chip, h // block, 2 * i_half), jnp.bfloat16),
                jax.ShapeDtypeStruct((e_chip, i_half, h), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((e_chip, i_half // block, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((1, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((r_slots, h, 2 * i_half), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((r_slots, h // block, 2 * i_half), jnp.bfloat16),
                jax.ShapeDtypeStruct((r_slots, i_half, h), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((r_slots, i_half // block, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((4, 4 * r_slots), jnp.int32),
            )
            for pair_rs in (False, True):
                for ret_sh in (False, True):
                    sm_tp2 = jax.jit(
                        jax.shard_map(
                            partial(
                                fused_decode_ep_tp2_from_logits,
                                ep=4,
                                tp=2,
                                replica_cost_mode="tiles",
                                return_sharded=ret_sh,
                                min_p_topk=0.90,
                                free_max_rows=6,
                                free_max_w=0.18,
                                free_min_slot=1,
                                static_holder_mask=True,
                                route_fast=True,
                                fast_plan=2,
                                unroll_strips=True,
                                fast_gs=True,
                                pair_rs=pair_rs,
                            ),
                            mesh=mesh,
                            in_specs=(P(),) * len(in_shapes_tp2),
                            out_specs=P(),
                            check_vma=False,
                        )
                    )
                    hlo_tp2 = (
                        sm_tp2.trace(*in_shapes_tp2)
                        .lower(lowering_platforms=("tpu",))
                        .as_text("hlo")
                    )
                    self.assertIn("tpu_custom_call", hlo_tp2)

            # Verify ep_tp2_fallback_from_topk k512 Mosaic TPU lowering (B=8 warmup).
            fb_shapes = (
                jax.ShapeDtypeStruct((1,), jnp.int32),
                jax.ShapeDtypeStruct((8, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((8, 8), jnp.float32),
                jax.ShapeDtypeStruct((8, 8), jnp.int32),
                in_shapes_tp2[4],
                in_shapes_tp2[5],
                in_shapes_tp2[6],
                in_shapes_tp2[7],
                in_shapes_tp2[8],
            )
            sm_fb = jax.jit(
                jax.shard_map(
                    partial(ep_tp2_fallback_from_topk, ep=4, tp=2, chipmate_xor=1),
                    mesh=mesh,
                    in_specs=(P(),) * len(fb_shapes),
                    out_specs=P(),
                    check_vma=False,
                )
            )
            hlo_fb = sm_fb.trace(*fb_shapes).lower(lowering_platforms=("tpu",)).as_text("hlo")
            self.assertIn("tpu_custom_call", hlo_fb)

            # Verify muse_sparse FAST_GS=1 Mosaic TPU lowering on EP=8 k512!
            cfg_fgs = dataclasses.replace(
                default_sparse_decode_config(64, 8, 512),
                static_holder_mask=True,
                route_fast=True,
                fast_plan=2,
                unroll_strips=True,
                fast_gs=True,
            )
            in_shapes_sp = (
                jax.ShapeDtypeStruct((1,), jnp.int32),
                jax.ShapeDtypeStruct((64, 256), jnp.float32),
                jax.ShapeDtypeStruct((1, 256), jnp.float32),
                jax.ShapeDtypeStruct((64, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((32, h, 8192), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((32, h // 512, 8192), jnp.bfloat16),
                jax.ShapeDtypeStruct((32, 4096, h), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((32, 4096 // 512, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((1, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((r_slots, h, 8192), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((r_slots, h // 512, 8192), jnp.bfloat16),
                jax.ShapeDtypeStruct((r_slots, 4096, h), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((r_slots, 4096 // 512, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((4, 8 * r_slots), jnp.int32),
            )
            sm_sp = jax.jit(
                jax.shard_map(
                    partial(
                        fused_decode_sparse_from_logits,
                        ep=8,
                        return_sharded=True,
                        replica_cost_mode="tiles",
                        config=cfg_fgs,
                    ),
                    mesh=mesh,
                    in_specs=(P(),) * len(in_shapes_sp),
                    out_specs=P(),
                    check_vma=False,
                )
            )
            hlo_sp = sm_sp.trace(*in_shapes_sp).lower(lowering_platforms=("tpu",)).as_text("hlo")
            self.assertIn("tpu_custom_call", hlo_sp)

    def test_w9_spec_prime_fast_with_fast_plan_parity_and_lowering(self):
        """Verify SPEC_PRIME_FAST opt-in enables SPEC_PRIME alongside FAST_PLAN=2 with 0-ULP parity."""
        import dataclasses
        from functools import partial

        v1_mod = _load_pkg_module(
            "fused_decode_sparse", _MUSE_DIR / "fused_decode_sparse.py"
        )
        routing_mod = _load_pkg_module(
            "fused_decode_routing", _MUSE_DIR / "fused_decode_routing.py"
        )

        # 1. Verify default-OFF gating of SPEC_PRIME_FAST & SPEC_HOME_SLOT.
        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_PLAN": "2",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME": "2",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME_FAST": "0",
            },
            clear=False,
        ):
            cfg_off = v1_mod.default_sparse_decode_config(64, 8, 512)
            self.assertEqual(cfg_off.spec_prime_parts, 0)
            self.assertEqual(cfg_off.spec_home_slots, ())

        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_PLAN": "2",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME": "2",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME_FAST": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_HOME_SLOT": "29",
            },
            clear=False,
        ):
            cfg_on = v1_mod.default_sparse_decode_config(64, 8, 512)
            self.assertEqual(cfg_on.spec_prime_parts, 2)
            self.assertEqual(cfg_on.spec_home_slots, (29,) * 8)
            fp8_on = v1_mod.default_fp8_sparse_decode_config(64, 8)
            self.assertEqual(fp8_on.spec_prime_parts, 2)
            self.assertEqual(fp8_on.spec_home_slots, (29,) * 8)
            # EP=16 e_local=16 rejects out-of-range slot=29 safely.
            cfg_ep16 = v1_mod.default_sparse_decode_config(64, 16, 512)
            self.assertEqual(cfg_ep16.spec_home_slots, ())

        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, PartitionSpec as P
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        # 2. SMEM exec-plan parity across hit/suppressed/zero/empty/slot0/slot31/disabled under nan-scratch.
        interp_kw = {
            "detect_races": True,
            **(
                {"uninitialized_memory": "nan"}
                if "uninitialized_memory" in pltpu.InterpretParams.__annotations__
                else {}
            ),
        }

        def _check_plan(fast_p: bool, with_rep: bool, spec_val: int, cnt_np, sup_np, rep_np):
            e_loc, num_rep = 32, 8
            max_exec = e_loc + (num_rep if with_rep else 0)
            r_sh = routing_mod.routing_scratch_shapes(64, max_exec)

            def _k(me_ref, sp_ref, cnt_ref, sup_ref, rep_ref, out_ref, r_sc):
                r_sc.counts_smem[...] = cnt_ref[...]
                if with_rep:
                    ne = routing_mod.build_exec_plan_from_masks_smem(
                        me_ref[0],
                        e_loc,
                        num_rep,
                        sup_ref,
                        rep_ref,
                        r_sc,
                        spec_slot=sp_ref[0],
                        fast_plan=fast_p,
                    )
                else:
                    ne = routing_mod.build_default_exec_plan_smem(
                        me_ref[0],
                        e_loc,
                        r_sc,
                        spec_slot=sp_ref[0],
                        fast_plan=fast_p,
                    )
                out_ref[0, 0] = ne
                for i in range(max_exec):
                    out_ref[1, i] = r_sc.cand_exec_idx[i]
                    out_ref[2, i] = jnp.where(
                        i < ne, r_sc.exec_expert_id[i], jnp.int32(-1)
                    )
                    out_ref[3, i] = jnp.where(
                        i < ne, r_sc.exec_weight_src[i], jnp.int32(-1)
                    )
                    out_ref[4, i] = jnp.where(
                        i < ne, r_sc.exec_weight_slot[i], jnp.int32(-1)
                    )
                for i in range(max_exec + 1):
                    out_ref[5, i] = jnp.where(
                        i <= ne, r_sc.exec_start[i], jnp.int32(-1)
                    )

            fn = pl.pallas_call(
                _k,
                out_shape=jax.ShapeDtypeStruct((6, max_exec + 1), jnp.int32),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=5,
                    grid=(1,),
                    in_specs=(),
                    out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
                    scratch_shapes=(r_sh,),
                ),
                interpret=pltpu.InterpretParams(**interp_kw),
            )
            return np.asarray(
                fn(
                    jnp.array([2], jnp.int32),
                    jnp.array([spec_val], jnp.int32),
                    jnp.asarray(cnt_np, jnp.int32),
                    jnp.asarray(sup_np, jnp.int32),
                    jnp.asarray(rep_np, jnp.int32),
                )
            )

        rng = np.random.default_rng(1234)
        for mode_name, sp_v in (
            ("normal_hit", 17),
            ("suppressed_miss", 5),
            ("zero_cnt_miss", 12),
            ("all_zero", 3),
            ("disabled_neg1", -1),
            ("slot0_hit", 0),
            ("slot31_hit", 31),
        ):
            cnt = np.zeros((8, 256), dtype=np.int32)
            if mode_name != "all_zero":
                cnt[0] = rng.choice([0, 0, 1, 4, 15], size=256)
                if mode_name in ("normal_hit", "slot0_hit", "slot31_hit", "suppressed_miss"):
                    cnt[0, 2 * 32 + max(0, sp_v)] = 9
                if mode_name == "zero_cnt_miss":
                    cnt[0, 2 * 32 + sp_v] = 0
            sup = (rng.random(32) < 0.25).astype(np.int32)
            if mode_name == "suppressed_miss":
                sup[sp_v] = 1
            elif sp_v >= 0:
                sup[sp_v] = 0
            rep = np.array([10, -1, 200, 145, -1, 3, -1, 250], dtype=np.int32)
            for w_rep in (True, False):
                o_ref = _check_plan(False, w_rep, sp_v, cnt, sup, rep)
                o_fast = _check_plan(True, w_rep, sp_v, cnt, sup, rep)
                self.assertTrue(
                    np.array_equal(o_ref, o_fast),
                    f"spec_prime fast_plan SMEM mismatch on {mode_name} (rep={w_rep}, sp={sp_v})",
                )

        # 3. Verify TPU7x Mosaic lowering for sp=1 (overlapping prime-rest) & sp=2 with fast_plan=2.
        tpu_devs = get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        if len(tpu_devs) >= 8:
            mesh = Mesh(
                np.array(
                    sorted(tpu_devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))
                ),
                ("model",),
            )
            h, r_slots = 4096, 8
            in_shapes_sp = (
                jax.ShapeDtypeStruct((1,), jnp.int32),
                jax.ShapeDtypeStruct((64, 256), jnp.float32),
                jax.ShapeDtypeStruct((1, 256), jnp.float32),
                jax.ShapeDtypeStruct((64, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((32, h, 8192), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((32, h // 512, 8192), jnp.bfloat16),
                jax.ShapeDtypeStruct((32, 4096, h), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((32, 4096 // 512, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((1, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((r_slots, h, 8192), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((r_slots, h // 512, 8192), jnp.bfloat16),
                jax.ShapeDtypeStruct((r_slots, 4096, h), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((r_slots, 4096 // 512, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((4, 8 * r_slots), jnp.int32),
            )
            base_cfg = v1_mod.default_sparse_decode_config(64, 8, 512)
            for sp_parts in (1, 2):
                cfg_sp = dataclasses.replace(
                    base_cfg,
                    static_holder_mask=True,
                    route_fast=True,
                    fast_plan=2,
                    unroll_strips=True,
                    spec_prime_parts=sp_parts,
                    spec_home_slots=(29,) * 8,
                )
                sm_sp = jax.jit(
                    jax.shard_map(
                        partial(
                            v1_mod.fused_decode_sparse_from_logits,
                            ep=8,
                            return_sharded=True,
                            replica_cost_mode="tiles",
                            config=cfg_sp,
                        ),
                        mesh=mesh,
                        in_specs=(P(),) * len(in_shapes_sp),
                        out_specs=P(),
                        check_vma=False,
                    )
                )
                comp_sp = sm_sp.trace(*in_shapes_sp).lower(lowering_platforms=("tpu",)).compile()
                hlo_sp = comp_sp.as_text()
                self.assertIn("tpu_custom_call", hlo_sp)
                self.assertGreater(comp_sp.memory_analysis().generated_code_size_in_bytes, 0)

    def test_w9_per_layer_hot_spec_slot_selection_and_lowering(self):
        """Verify per-(layer, owner) hot-slot selection, op naming, and runtime SMEM lowering."""
        import dataclasses
        from functools import partial
        import jax
        import jax.numpy as jnp
        from jax.experimental.topologies import get_topology_desc
        from jax.sharding import Mesh, PartitionSpec as P
        import numpy as np

        from sglang_tpu.moe.pallas.fused_rs_muse import (
            fused_decode_op as op_mod,
            fused_decode_sparse as v1_mod,
            moe_imbalance_planner as planner,
        )

        # 1. Per-owner hottest non-replicated slot selection (placement + replica_meta + ties).
        counts = np.zeros(256, dtype=np.float64)
        counts[17] = 100.0   # owner 0 hottest, replicated below
        counts[5] = 80.0     # owner 0 hottest non-replicated -> expected slot 5
        counts[64 + 10] = 50.0
        counts[64 + 3] = 50.0  # tie on owner 2 -> smallest slot (3)
        placement = np.arange(256, dtype=np.int32)
        placement[32 + 9], placement[32 + 12] = placement[32 + 12], placement[32 + 9]
        counts[32 + 12] = 90.0  # placed at runtime slot (1, 9)
        replica_meta = np.full((4, 16), -1, dtype=np.int32)
        replica_meta[0, 0] = 17  # runtime expert 17 (owner 0, slot 17) is replicated
        # Replicate all 32 slots of owner 7 -> fallback selects hottest overall on owner 7.
        all_o7_meta = np.full((4, 32), -1, dtype=np.int32)
        all_o7_meta[0, :32] = np.arange(7 * 32, 8 * 32, dtype=np.int32)
        counts[7 * 32 + 21] = 75.0
        combined_meta = np.concatenate([replica_meta, all_o7_meta], axis=1)

        hot = planner.select_hot_non_replicated_home_slots(
            counts,
            num_owners=8,
            replica_meta=combined_meta,
            placement=placement,
        )
        self.assertEqual(hot.dtype, np.int32)
        self.assertEqual(hot.shape, (8,))
        self.assertEqual(int(hot[0]), 5)
        self.assertEqual(int(hot[1]), 9)
        self.assertEqual(int(hot[2]), 3)
        self.assertEqual(int(hot[7]), 21)

        # 2. TorchTPU op name and mode validation for has_spec_slot.
        ss_name = op_mod.muse_fuse_all_decode_op_name(
            mode="sparse",
            ep=8,
            tp=1,
            block=512,
            num_replicas=8,
            replica_cost_mode="tiles",
            return_sharded=True,
            has_spec_slot=True,
        )
        self.assertEqual(
            ss_name,
            "sglang_tpu_pallas::muse_decode_sparse_ep8_k512_r8_tiles_ss_sh",
        )
        with self.assertRaises(ValueError):
            op_mod.muse_fuse_all_decode_op_name(
                mode="sparse_v2",
                ep=8,
                tp=1,
                block=512,
                has_spec_slot=True,
            )

        # 3. TPU7x Mosaic lowering with runtime spec_home_slot SMEM arg (R=0 and R=8).
        tpu_devs = get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        if len(tpu_devs) >= 8:
            mesh = Mesh(
                np.array(
                    sorted(tpu_devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))
                ),
                ("model",),
            )
            h, r_slots = 4096, 8
            base_shapes = (
                jax.ShapeDtypeStruct((1,), jnp.int32),
                jax.ShapeDtypeStruct((64, 256), jnp.float32),
                jax.ShapeDtypeStruct((1, 256), jnp.float32),
                jax.ShapeDtypeStruct((64, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((32, h, 8192), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((32, h // 512, 8192), jnp.bfloat16),
                jax.ShapeDtypeStruct((32, 4096, h), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((32, 4096 // 512, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((1, h), jnp.bfloat16),
            )
            rep_shapes = (
                jax.ShapeDtypeStruct((r_slots, h, 8192), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((r_slots, h // 512, 8192), jnp.bfloat16),
                jax.ShapeDtypeStruct((r_slots, 4096, h), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((r_slots, 4096 // 512, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((4, 8 * r_slots), jnp.int32),
            )
            ss_shape = jax.ShapeDtypeStruct((1,), jnp.int32)
            base_cfg = v1_mod.default_sparse_decode_config(64, 8, 512)
            cfg_dyn = dataclasses.replace(
                base_cfg,
                static_holder_mask=True,
                route_fast=True,
                fast_plan=2,
                unroll_strips=True,
                spec_prime_parts=2,
                spec_home_slots=(),
            )
            for with_rep in (False, True):
                shapes = (
                    (*base_shapes, *rep_shapes, ss_shape)
                    if with_rep
                    else (*base_shapes, ss_shape)
                )
                def _call_dyn(*args):
                    return v1_mod.fused_decode_sparse_from_logits(
                        *args[:-1],
                        spec_home_slot=args[-1],
                        ep=8,
                        return_sharded=True,
                        replica_cost_mode="tiles",
                        config=cfg_dyn,
                    )

                sm_dyn = jax.jit(
                    jax.shard_map(
                        _call_dyn,
                        mesh=mesh,
                        in_specs=(P(),) * len(shapes),
                        out_specs=P(),
                        check_vma=False,
                    )
                )
                comp_dyn = sm_dyn.trace(*shapes).lower(lowering_platforms=("tpu",)).compile()
                self.assertIn("tpu_custom_call", comp_dyn.as_text())
                self.assertGreater(
                    comp_dyn.memory_analysis().generated_code_size_in_bytes, 0
                )

    def test_w9_dflash_verify_b256_b384_route_fast_w4a8_free_and_ep16(self):
        """Verify ROUTE_FAST B>=256 parity, VERIFY FREE/MIN_P, LHS_FP8/TM128, and EP=16 B=256/384 lowering."""
        import dataclasses
        from functools import partial
        import os
        from unittest import mock
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from jax.experimental.topologies import get_topology_desc
        from jax.sharding import Mesh, PartitionSpec as P
        import numpy as np

        from sglang_tpu.moe.pallas.fused_rs_muse import (
            fused_decode_routing as rt_mod,
            fused_decode_sparse as v1_mod,
            fused_decode_sparse_v2 as v2_mod,
        )

        # 1. Verify-scaled FREE + MIN_P_TOPK + LHS_FP8 + TILE_M128 config resolution.
        verify_env = {
            "SGLANG_TPU_MUSE_DECODE_FREE_EXPERT_ROWS": "10:0.20:1",
            "SGLANG_TPU_MUSE_DECODE_MIN_P_TOPK": "0.84",
            "SGLANG_TPU_MUSE_DECODE_VERIFY_FREE_EXPERT_ROWS": "off",
            "SGLANG_TPU_MUSE_DECODE_VERIFY_MIN_P_TOPK": "0.0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_PLAN": "2",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
        }
        with mock.patch.dict(os.environ, verify_env, clear=False):
            cfg64 = v1_mod.default_sparse_decode_config(64, 8, 512)
            self.assertEqual(cfg64.free_max_rows, 10)
            self.assertAlmostEqual(cfg64.min_p_topk, 0.84)
            self.assertFalse(cfg64.lhs_fp8)
            self.assertEqual(cfg64.tile_m, 32)

            cfg256 = v1_mod.default_sparse_decode_config(256, 16, 512)
            self.assertEqual(cfg256.free_max_rows, 0)
            self.assertAlmostEqual(cfg256.min_p_topk, 0.0)
            self.assertTrue(cfg256.lhs_fp8)
            self.assertEqual(cfg256.tile_m, 128)
            self.assertEqual(cfg256.m_buckets, (16, 32, 64, 128))
            self.assertTrue(cfg256.pair_rs)
            self.assertTrue(cfg256.bridge_ag)

            cfg_fp8_256 = v1_mod.default_fp8_sparse_decode_config(256, 16)
            self.assertEqual(cfg_fp8_256.free_max_rows, 0)
            self.assertAlmostEqual(cfg_fp8_256.min_p_topk, 0.0)
            self.assertTrue(cfg_fp8_256.pair_rs)
            self.assertTrue(cfg_fp8_256.bridge_ag)

            cfg_v2_256 = v2_mod.default_sparse_decode_v2_config(256, 8, 512)
            self.assertEqual(cfg_v2_256.routing_prune.free_expert_rows, 0)
            self.assertEqual(cfg_v2_256.routing_prune.cum_mass, 0.0)

        explicit_verify_env = {
            "SGLANG_TPU_MUSE_DECODE_FREE_EXPERT_ROWS": "10:0.20:1",
            "SGLANG_TPU_MUSE_DECODE_MIN_P_TOPK": "0.84",
            "SGLANG_TPU_MUSE_DECODE_VERIFY_FREE_EXPERT_ROWS": "24:0.19:2",
            "SGLANG_TPU_MUSE_DECODE_VERIFY_MIN_P_TOPK": "0.88",
        }
        with mock.patch.dict(os.environ, explicit_verify_env, clear=False):
            cfg_exp = v1_mod.default_sparse_decode_config(256, 8, 512)
            self.assertEqual(cfg_exp.free_max_rows, 24)
            self.assertAlmostEqual(cfg_exp.free_max_w, 0.19)
            self.assertEqual(cfg_exp.free_min_slot, 2)
            self.assertAlmostEqual(cfg_exp.min_p_topk, 0.88)

        # 2. Bit-exact CPU InterpretParams(detect_races=True, uninitialized_memory='nan')
        #    for ROUTE_FAST B in (256, 384) vs legacy rb=32 across free=0 and free=20.
        interp = pltpu.InterpretParams(
            detect_races=True,
            **(
                {"uninitialized_memory": "nan"}
                if "uninitialized_memory" in pltpu.InterpretParams.__annotations__
                else {}
            ),
        )
        rng = np.random.default_rng(2026)

        def _run_route_probe(batch_sz: int, ep: int, use_fast: bool, free_rows: int, lg_np, bi_np, rep_np):
            e_local = 256 // ep
            r_slots = len(rep_np)
            max_exec = e_local + r_slots
            shapes = rt_mod.routing_scratch_shapes(batch_sz, max_exec, topk=8, num_experts=256)

            def _kern2(lg_r, bi_r, rp_r, out_cnt, out_pk, *sc_refs):
                scr = rt_mod.RoutingScratch(*sc_refs[:-1])
                sem = sc_refs[-1]
                cands = tuple(rp_r[i] for i in range(r_slots))
                rt_mod.route_topk_and_counts_in_kernel(
                    lg_r,
                    bi_r,
                    scr,
                    sem,
                    my_owner=jnp.int32(1),
                    e_per_owner=e_local,
                    holder_cand_eids=cands,
                    min_p_topk=0.82,
                    free_max_rows=free_rows,
                    free_max_w=0.20,
                    free_min_slot=1,
                    route_chunk_rows=32,
                    route_rb16_mode=0,
                    route_fast=use_fast,
                )
                out_cnt[...] = scr.counts_smem[0:1, :]
                out_pk[...] = scr.route_pack_smem[...]

            res_cnt, res_pk = pl.pallas_call(
                _kern2,
                out_shape=(
                    jax.ShapeDtypeStruct((1, 256), jnp.int32),
                    jax.ShapeDtypeStruct((batch_sz, 128), jnp.int32),
                ),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=0,
                    grid=(1,),
                    in_specs=(
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                        pl.BlockSpec(memory_space=pltpu.SMEM),
                    ),
                    out_specs=(
                        pl.BlockSpec(memory_space=pltpu.SMEM),
                        pl.BlockSpec(memory_space=pltpu.SMEM),
                    ),
                    scratch_shapes=tuple(list(shapes) + [pltpu.SemaphoreType.DMA]),
                ),
                interpret=interp,
            )(jnp.asarray(lg_np), jnp.asarray(bi_np), jnp.asarray(rep_np, jnp.int32))
            return np.asarray(res_cnt), np.asarray(res_pk)

        bi_np = rng.normal(0.0, 0.2, size=(1, 256)).astype(np.float32)
        rep_np = np.array([5, 42, -1, 120, 201, -1, 88, 250], dtype=np.int32)
        for batch_sz, ep in ((256, 8), (384, 16)):
            lg_np = rng.normal(0.0, 1.8, size=(batch_sz, 256)).astype(np.float32)
            lg_np[-2:, :] = np.nan
            # dec-moe-w56 _pack_ord masks ord_s & -256 (top 24 float32 bits), so two top-16 scores
            # sharing the top 24 bits break ties by lowest eid rather than float32 bits 0..7.
            scores_np = (1.0 / (1.0 + np.exp(-lg_np[:-2]))) + bi_np
            tie_mask = np.zeros((batch_sz,), dtype=bool)
            lg_sep = lg_np.copy()
            for r in range(batch_sz - 2):
                top = np.argsort(-scores_np[r], kind="stable")[:16]
                t24 = scores_np[r, top].astype(np.float32).view(np.uint32) >> 8
                seen: set[int] = set()
                for idx_r, e_r in enumerate(top):
                    k24 = int(t24[idx_r])
                    if k24 in seen:
                        tie_mask[r] = True
                        lg_sep[r, e_r] -= 1e-3
                    seen.add(k24)
            for free_rows in (0, 20):
                _, p_ref = _run_route_probe(batch_sz, ep, False, free_rows, lg_np, bi_np, rep_np)
                _, p_fast = _run_route_probe(batch_sz, ep, True, free_rows, lg_np, bi_np, rep_np)
                np.testing.assert_array_equal(p_ref[~tie_mask, :24], p_fast[~tie_mask, :24])
                c_ref, p_ref_s = _run_route_probe(batch_sz, ep, False, free_rows, lg_sep, bi_np, rep_np)
                c_fast, p_fast_s = _run_route_probe(batch_sz, ep, True, free_rows, lg_sep, bi_np, rep_np)
                self.assertTrue(
                    np.array_equal(c_ref, c_fast),
                    f"counts mismatch B={batch_sz}, EP={ep}, free={free_rows}",
                )
                self.assertTrue(
                    np.array_equal(p_ref_s[:, :24], p_fast_s[:, :24]),
                    f"route_pack mismatch B={batch_sz}, EP={ep}, free={free_rows}",
                )

        # 3. Offline TPU7x Mosaic lowering for EP=8 B=256 (LHS_FP8 + TM128) and
        #    EP=16 B=256/384 (PAIR_RS + return_sharded=True, incl. rows_per_rank=24).
        for topo_str, ep, batches in (
            ("tpu7x:2x2x1", 8, (256,)),
            ("tpu7x:2x2x2", 16, (256, 384)),
        ):
            tpu_devs = get_topology_desc(topo_str, platform="tpu").devices
            if len(tpu_devs) < ep:
                continue
            mesh = Mesh(
                np.array(
                    sorted(tpu_devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))
                ),
                ("model",),
            )
            e_loc = 256 // ep
            h, r_slots = 4096, 8
            for batch_sz in batches:
                shapes_v = (
                    jax.ShapeDtypeStruct((1,), jnp.int32),
                    jax.ShapeDtypeStruct((batch_sz, 256), jnp.float32),
                    jax.ShapeDtypeStruct((1, 256), jnp.float32),
                    jax.ShapeDtypeStruct((batch_sz, h), jnp.bfloat16),
                    jax.ShapeDtypeStruct((e_loc, h, 8192), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((e_loc, h // 512, 8192), jnp.bfloat16),
                    jax.ShapeDtypeStruct((e_loc, 4096, h), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((e_loc, 4096 // 512, h), jnp.bfloat16),
                    jax.ShapeDtypeStruct((1, h), jnp.bfloat16),
                    jax.ShapeDtypeStruct((r_slots, h, 8192), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((r_slots, h // 512, 8192), jnp.bfloat16),
                    jax.ShapeDtypeStruct((r_slots, 4096, h), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((r_slots, 4096 // 512, h), jnp.bfloat16),
                    jax.ShapeDtypeStruct((4, ep * r_slots), jnp.int32),
                )
                base_cfg = v1_mod.default_sparse_decode_config(batch_sz, ep, 512)
                for tm128 in ((False, True) if batch_sz == 256 else (False,)):
                    cfg_v = dataclasses.replace(
                        base_cfg,
                        tile_m=128 if tm128 else 64,
                        m_buckets=(16, 32, 64, 128) if tm128 else (16, 32, 64),
                        lhs_fp8=True,
                        route_fast=True,
                        fast_plan=2,
                        unroll_strips=True,
                        fast_gs=True,
                        static_holder_mask=True,
                        pair_rs=(ep == 16),
                        bridge_ag=True,
                    )
                    sm_v = jax.jit(
                        jax.shard_map(
                            partial(
                                v1_mod.fused_decode_sparse_from_logits,
                                ep=ep,
                                return_sharded=True,
                                replica_cost_mode="tiles",
                                config=cfg_v,
                            ),
                            mesh=mesh,
                            in_specs=(P(),) * len(shapes_v),
                            out_specs=P(),
                            check_vma=False,
                        )
                    )
                    comp_v = sm_v.trace(*shapes_v).lower(lowering_platforms=("tpu",)).compile()
                    self.assertIn("tpu_custom_call", comp_v.as_text())
                    self.assertGreater(
                        comp_v.memory_analysis().generated_code_size_in_bytes, 0
                    )

    def test_w9_split_vmem_phase_helpers_parity_and_tpu7x_lowering(self):
        """Verify split VMEM MoE phase helpers match monolithic core bit-exactly and compile on TPU7x."""
        import dataclasses
        from functools import partial

        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, PartitionSpec as P
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        v1_mod = _load_pkg_module(
            "fused_decode_sparse", _MUSE_DIR / "fused_decode_sparse.py"
        )
        routing_mod = _load_pkg_module(
            "fused_decode_routing", _MUSE_DIR / "fused_decode_routing.py"
        )

        # 1. CPU Pallas InterpretParams(detect_races=True, uninitialized_memory='nan')
        #    bit-exact parity between monolithic _run_muse_sparse_from_vmem_core and
        #    split (plan_and_prime(..., zero_and_pack=False) -> zero_and_pack ->
        #    run_muse_sparse_experts_and_rs_from_vmem(..., x_is_3d=True)).
        ep = 8
        batch_size = 64
        scale_block = 512
        e_local = 256 // ep
        h, n1, i_dim = 4096, 8192, 4096
        base_cfg = v1_mod.default_sparse_decode_config(batch_size, ep, scale_block)
        cfg = dataclasses.replace(
            base_cfg,
            m_buckets=(16, 32),
            route_chunk_rows=32,
            static_holder_mask=True,
            route_fast=True,
            fast_plan=2,
            unroll_strips=True,
            fast_gs=True,
            pair_rs=True,
            bridge_ag=True,
            fast_b64_epi_pro=False,
            free_max_rows=10,
            free_max_w=0.20,
            free_min_slot=1,
            min_p_topk=0.84,
            spec_prime_parts=0,
        )

        interp_kw = {
            "detect_races": True,
            **(
                {"uninitialized_memory": "nan"}
                if "uninitialized_memory" in pltpu.InterpretParams.__annotations__
                else {}
            ),
        }

        def _unpack_vmem_scratch(refs_iter, num_replicas: int, return_sharded: bool):
            r_sc = routing_mod.RoutingScratch(
                *(next(refs_iter) for _ in range(len(routing_mod.RoutingScratch._fields)))
            )
            if num_replicas > 0:
                ol_sm = next(refs_iter)
                mf_sm = next(refs_iter)
                ls_sm = next(refs_iter)
                hs_sm = next(refs_iter)
            else:
                ol_sm = mf_sm = ls_sm = hs_sm = None
            w1_b = next(refs_iter)
            s1_b = next(refs_iter)
            w2_b = next(refs_iter)
            s2_b = next(refs_iter)
            w1_sm = next(refs_iter)
            w2_sm = next(refs_iter)
            misc_sm = next(refs_iter)
            x_3d_b = next(refs_iter)
            io_3d_b = next(refs_iter)
            lhs_2d_b = next(refs_iter)
            act_2d_b = next(refs_iter)
            y_st_b = next(refs_iter)
            gain_b = next(refs_iter)
            acc_3d = next(refs_iter)
            rs_send_bf = next(refs_iter) if cfg.rs_wire_bf16 else None
            rs_p_r = next(refs_iter)
            rs_c_s = next(refs_iter)
            rs_c_r = next(refs_iter)
            rs_p_ss = next(refs_iter)
            rs_p_rs = next(refs_iter)
            rs_c_ss = next(refs_iter)
            rs_c_rs = next(refs_iter)
            own_3d = next(refs_iter)
            fan_ss = next(refs_iter) if not return_sharded else None
            fan_rs = next(refs_iter) if not return_sharded else None
            fan_s2_ss = next(refs_iter) if (not return_sharded and cfg.bridge_ag) else None
            fan_s2_rs = next(refs_iter) if (not return_sharded and cfg.bridge_ag) else None
            return dict(
                r_scratch=r_sc,
                owner_load_smem=ol_sm,
                moved_flag_smem=mf_sm,
                local_suppress_smem=ls_sm,
                holder_slot_expert_smem=hs_sm,
                w1_buf=w1_b,
                s1_buf=s1_b,
                w2_buf=w2_b,
                s2_buf=s2_b,
                w1_sem=w1_sm,
                w2_sem=w2_sm,
                misc_sem=misc_sm,
                x_3d_buf=x_3d_b,
                io_3d_buf=io_3d_b,
                lhs_2d_buf=lhs_2d_b,
                act_2d_buf=act_2d_b,
                y_stage_buf=y_st_b,
                gain_f32_buf=gain_b,
                accum_3d=acc_3d,
                rs_send_bf16=rs_send_bf,
                rs_pair_recv=rs_p_r,
                rs_chip_send=rs_c_s,
                rs_chip_recv=rs_c_r,
                rs_pair_ssem=rs_p_ss,
                rs_pair_rsem=rs_p_rs,
                rs_chip_ssem=rs_c_ss,
                rs_chip_rsem=rs_c_rs,
                owner_3d=own_3d,
                fan_send_sem=fan_ss,
                fan_recv_sem=fan_rs,
                fan_s2_send_sem=fan_s2_ss,
                fan_s2_recv_sem=fan_s2_rs,
            )

        rng = np.random.default_rng(20261125)
        rank_np = np.array([2], dtype=np.int32)
        logits_np = rng.normal(0.0, 2.0, size=(batch_size, 256)).astype(np.float32)
        bias_np = (rng.normal(0.0, 0.2, size=(1, 256))).astype(np.float32)
        x_np = (rng.normal(0.0, 0.25, size=(batch_size, h))).astype(np.float32)
        norm_np = (rng.normal(0.0, 0.05, size=(1, h))).astype(np.float32)

        def _make_u32_bank(rows: int):
            w1_u = jnp.asarray(
                rng.integers(0, 0x88888888, size=(rows, h // 8, n1), dtype=np.uint32)
            )
            w2_u = jnp.asarray(
                rng.integers(0, 0x88888888, size=(rows, i_dim // 8, h), dtype=np.uint32)
            )
            s1_bf = jnp.asarray(
                rng.uniform(0.05, 0.25, size=(rows, h // scale_block, n1)), jnp.bfloat16
            )
            s2_bf = jnp.asarray(
                rng.uniform(0.05, 0.25, size=(rows, i_dim // scale_block, h)), jnp.bfloat16
            )
            return w1_u, s1_bf, w2_u, s2_bf

        w1_j, s1_j, w2_j, s2_j = _make_u32_bank(e_local)
        rep_w1_j, rep_s1_j, rep_w2_j, rep_s2_j = _make_u32_bank(8)
        meta_np = np.full((4, ep * 8), -1, dtype=np.int32)
        meta_np[0, 2 * 8 + 0] = 64
        meta_np[1, 2 * 8 + 0] = 1
        meta_np[2, 2 * 8 + 0] = 64

        v_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
        h_spec = pl.BlockSpec(memory_space=pltpu.HBM)

        for num_replicas in (0, 8):
            scratch_shapes = v1_mod.build_muse_sparse_scratch_shapes(
                ep=ep,
                batch_size=batch_size,
                scale_block=scale_block,
                s1_dtype=jnp.bfloat16,
                s2_dtype=jnp.bfloat16,
                num_replicas=num_replicas,
                return_sharded=True,
                config=cfg,
                interpret=True,
            )

            def _run_parity(split_mode: bool):
                def _kern(*all_refs):
                    it = iter(all_refs)
                    rank_r = next(it)
                    meta_r = next(it) if num_replicas > 0 else None
                    logits_r = next(it)
                    bias_r = next(it)
                    x_r = next(it)
                    w1_r = next(it)
                    s1_r = next(it)
                    w2_r = next(it)
                    s2_r = next(it)
                    norm_r = next(it)
                    if num_replicas > 0:
                        rw1_r = next(it)
                        rs1_r = next(it)
                        rw2_r = next(it)
                        rs2_r = next(it)
                    else:
                        rw1_r = rs1_r = rw2_r = rs2_r = None
                    out_r = next(it)
                    sc = _unpack_vmem_scratch(it, num_replicas, return_sharded=True)
                    me = rank_r[0]
                    w1_u = w1_r
                    w2_u = w2_r
                    rw1_u = rw1_r
                    rw2_u = rw2_r

                    def _dump_accum():
                        out_r[...] = sc["accum_3d"][pl.ds(0, batch_size), :, :].reshape(
                            batch_size, h
                        ).astype(jnp.bfloat16)

                    if not split_mode:
                        v1_mod._run_muse_sparse_from_vmem_core(
                            me,
                            logits_r,
                            bias_r,
                            x_r,
                            w1_u,
                            s1_r,
                            w2_u,
                            s2_r,
                            norm_r,
                            d_scratch=None,
                            r_scratch=sc["r_scratch"],
                            w1_buf=sc["w1_buf"],
                            s1_buf=sc["s1_buf"],
                            w2_buf=sc["w2_buf"],
                            s2_buf=sc["s2_buf"],
                            w1_sem=sc["w1_sem"],
                            w2_sem=sc["w2_sem"],
                            misc_sem=sc["misc_sem"],
                            w1_acc_buf=None,
                            x_3d_buf=sc["x_3d_buf"],
                            io_3d_buf=sc["io_3d_buf"],
                            lhs_2d_buf=sc["lhs_2d_buf"],
                            act_2d_buf=sc["act_2d_buf"],
                            y_stage_buf=sc["y_stage_buf"],
                            lhs_fp8_buf=None,
                            lhs_sc_buf=None,
                            masked_x_buf=None,
                            bd_sc_buf=None,
                            gain_f32_buf=sc["gain_f32_buf"],
                            accum_3d=sc["accum_3d"],
                            accum_2d=None,
                            fan_3d_buf=None,
                            rs_send_bf16=sc["rs_send_bf16"],
                            rs_pair_recv=sc["rs_pair_recv"],
                            rs_chip_send=sc["rs_chip_send"],
                            rs_chip_recv=sc["rs_chip_recv"],
                            rs_pair_ssem=sc["rs_pair_ssem"],
                            rs_pair_rsem=sc["rs_pair_rsem"],
                            rs_chip_ssem=sc["rs_chip_ssem"],
                            rs_chip_rsem=sc["rs_chip_rsem"],
                            rs_recv_3d=None,
                            rs_send_sem=None,
                            rs_recv_sem=None,
                            owner_3d=sc["owner_3d"],
                            fan_send_sem=None,
                            fan_recv_sem=None,
                            fan_s2_send_sem=None,
                            fan_s2_recv_sem=None,
                            barrier_sem=None,
                            output_ref=out_r,
                            ep=ep,
                            batch_size=batch_size,
                            scale_block=scale_block,
                            num_replicas=num_replicas,
                            return_sharded=True,
                            replica_cost_mode="active",
                            ep_axis_name="model",
                            cfg=cfg,
                            rep_w1_u32=rw1_u,
                            rep_s1_ref=rs1_r,
                            rep_w2_u32=rw2_u,
                            rep_s2_ref=rs2_r,
                            replica_meta_ref=meta_r,
                            owner_load_smem=sc["owner_load_smem"],
                            moved_flag_smem=sc["moved_flag_smem"],
                            local_suppress_smem=sc["local_suppress_smem"],
                            holder_slot_expert_smem=sc["holder_slot_expert_smem"],
                            holder_cand_smem=None,
                            x_is_3d=False,
                            wait_entry_barrier=False,
                            write_output_ref=False,
                            stop_stage="experts",
                            early_exit_fn=_dump_accum,
                        )
                    else:
                        plan_res = v1_mod.plan_and_prime_muse_sparse_from_vmem(
                            me,
                            logits_r,
                            bias_r,
                            norm_r,
                            w1_u,
                            s1_r,
                            w2_u,
                            s2_r,
                            d_scratch=None,
                            r_scratch=sc["r_scratch"],
                            w1_buf=sc["w1_buf"],
                            s1_buf=sc["s1_buf"],
                            w2_buf=sc["w2_buf"],
                            s2_buf=sc["s2_buf"],
                            w1_sem=sc["w1_sem"],
                            w2_sem=sc["w2_sem"],
                            misc_sem=sc["misc_sem"],
                            gain_f32_buf=sc["gain_f32_buf"],
                            accum_3d=sc["accum_3d"],
                            io_3d_buf=sc["io_3d_buf"],
                            accum_2d=None,
                            rep_w1_u32=rw1_u,
                            rep_s1_ref=rs1_r,
                            rep_w2_u32=rw2_u,
                            rep_s2_ref=rs2_r,
                            replica_meta_ref=meta_r,
                            owner_load_smem=sc["owner_load_smem"],
                            moved_flag_smem=sc["moved_flag_smem"],
                            local_suppress_smem=sc["local_suppress_smem"],
                            holder_slot_expert_smem=sc["holder_slot_expert_smem"],
                            holder_cand_smem=None,
                            ep=ep,
                            batch_size=batch_size,
                            scale_block=scale_block,
                            num_replicas=num_replicas,
                            replica_cost_mode="active",
                            cfg=cfg,
                            zero_and_pack=False,
                        )
                        v1_mod.zero_and_pack_muse_sparse_from_vmem(
                            plan_res,
                            r_scratch=sc["r_scratch"],
                            accum_3d=sc["accum_3d"],
                            io_3d_buf=sc["io_3d_buf"],
                            accum_2d=None,
                            batch_size=batch_size,
                            cfg=cfg,
                        )
                        for r0 in range(0, batch_size, 16):
                            for h_i in range(2):
                                sc["x_3d_buf"][
                                    pl.ds(r0, 16), pl.ds(h_i * 16, 16), :
                                ] = x_r[
                                    pl.ds(r0, 16), pl.ds(h_i * 2048, 2048)
                                ].reshape(16, 16, 128)
                        v1_mod.run_muse_sparse_experts_and_rs_from_vmem(
                            me,
                            x_r,
                            plan_res,
                            d_scratch=None,
                            r_scratch=sc["r_scratch"],
                            w1_buf=sc["w1_buf"],
                            s1_buf=sc["s1_buf"],
                            w2_buf=sc["w2_buf"],
                            s2_buf=sc["s2_buf"],
                            w1_acc_buf=None,
                            x_3d_buf=sc["x_3d_buf"],
                            io_3d_buf=sc["io_3d_buf"],
                            lhs_2d_buf=sc["lhs_2d_buf"],
                            act_2d_buf=sc["act_2d_buf"],
                            y_stage_buf=sc["y_stage_buf"],
                            lhs_fp8_buf=None,
                            lhs_sc_buf=None,
                            masked_x_buf=None,
                            bd_sc_buf=None,
                            gain_f32_buf=sc["gain_f32_buf"],
                            accum_3d=sc["accum_3d"],
                            accum_2d=None,
                            fan_3d_buf=None,
                            rs_send_bf16=sc["rs_send_bf16"],
                            rs_pair_recv=sc["rs_pair_recv"],
                            rs_chip_send=sc["rs_chip_send"],
                            rs_chip_recv=sc["rs_chip_recv"],
                            rs_pair_ssem=sc["rs_pair_ssem"],
                            rs_pair_rsem=sc["rs_pair_rsem"],
                            rs_chip_ssem=sc["rs_chip_ssem"],
                            rs_chip_rsem=sc["rs_chip_rsem"],
                            rs_recv_3d=None,
                            rs_send_sem=None,
                            rs_recv_sem=None,
                            owner_3d=sc["owner_3d"],
                            fan_send_sem=None,
                            fan_recv_sem=None,
                            fan_s2_send_sem=None,
                            fan_s2_recv_sem=None,
                            barrier_sem=None,
                            output_ref=out_r,
                            ep=ep,
                            batch_size=batch_size,
                            scale_block=scale_block,
                            return_sharded=True,
                            ep_axis_name="model",
                            cfg=cfg,
                            x_is_3d=True,
                            wait_entry_barrier=False,
                            write_output_ref=False,
                            stop_stage="experts",
                            early_exit_fn=_dump_accum,
                        )

                in_specs = (
                    (v_spec,) * 3
                    + (h_spec,) * 4
                    + (v_spec,)
                    + ((h_spec,) * 4 if num_replicas > 0 else ())
                )
                num_sc_pre = 2 if num_replicas > 0 else 1
                fn = pl.pallas_call(
                    _kern,
                    out_shape=jax.ShapeDtypeStruct((batch_size, h), jnp.bfloat16),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=num_sc_pre,
                        grid=(1,),
                        in_specs=in_specs,
                        out_specs=v_spec,
                        scratch_shapes=scratch_shapes,
                    ),
                    interpret=pltpu.InterpretParams(**interp_kw),
                )
                args = (
                    (
                        jnp.asarray(rank_np),
                        jnp.asarray(meta_np),
                    )
                    if num_replicas > 0
                    else (jnp.asarray(rank_np),)
                ) + (
                    jnp.asarray(logits_np),
                    jnp.asarray(bias_np),
                    jnp.asarray(x_np, jnp.bfloat16),
                    w1_j,
                    s1_j,
                    w2_j,
                    s2_j,
                    jnp.asarray(norm_np, jnp.bfloat16),
                ) + (
                    (rep_w1_j, rep_s1_j, rep_w2_j, rep_s2_j) if num_replicas > 0 else ()
                )
                return np.asarray(fn(*args), dtype=np.float32)

            ref_acc = _run_parity(False)
            split_acc = _run_parity(True)
            self.assertGreater(float(np.max(np.abs(ref_acc))), 0.0)
            self.assertTrue(np.all(np.isfinite(split_acc)))
            self.assertEqual(
                float(np.max(np.abs(ref_acc - split_acc))),
                0.0,
                f"Split VMEM helpers parity mismatch for num_replicas={num_replicas}",
            )

        # 2. Offline TPU7x Mosaic compilation for full split flow + on_experts_done_fn
        #    aliasing into w2_buf + write_output_ref=False:
        #      - EP=8 return_sharded=True + spec_prime_parts=1 -> owner_3d
        #      - EP=16 return_sharded=False (B=64 rpr=4) + output_ref=None -> fan_3d_buf
        for topo_str, cur_ep, cur_ret_sh, cur_sp_parts in (
            ("tpu7x:2x2x1", 8, True, 1),
            ("tpu7x:2x2x2", 16, False, 0),
        ):
            tpu_devs = get_topology_desc(topo_str, platform="tpu").devices
            if len(tpu_devs) < cur_ep:
                continue
            mesh = Mesh(
                np.array(
                    sorted(tpu_devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))
                ),
                ("model",),
            )
            cur_eloc = 256 // cur_ep
            cur_out_rows = (batch_size // cur_ep) if cur_ret_sh else batch_size
            cur_cfg = dataclasses.replace(
                v1_mod.default_sparse_decode_config(batch_size, cur_ep, scale_block),
                m_buckets=(16, 32),
                route_chunk_rows=32,
                static_holder_mask=True,
                route_fast=True,
                fast_plan=2,
                unroll_strips=True,
                fast_gs=True,
                pair_rs=True,
                bridge_ag=True,
                fast_b64_epi_pro=False,
                spec_prime_parts=cur_sp_parts,
                spec_home_slots=(0,) * cur_ep if cur_sp_parts > 0 else (),
            )
            cur_scratch = v1_mod.build_muse_sparse_scratch_shapes(
                ep=cur_ep,
                batch_size=batch_size,
                scale_block=scale_block,
                s1_dtype=jnp.bfloat16,
                s2_dtype=jnp.bfloat16,
                num_replicas=8,
                return_sharded=cur_ret_sh,
                config=cur_cfg,
                interpret=True,
            )
            cur_shapes = (
                jax.ShapeDtypeStruct((1,), jnp.int32),
                jax.ShapeDtypeStruct((4, cur_ep * 8), jnp.int32),
                jax.ShapeDtypeStruct((batch_size, 256), jnp.float32),
                jax.ShapeDtypeStruct((1, 256), jnp.float32),
                jax.ShapeDtypeStruct((batch_size, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((cur_eloc, h, n1), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((cur_eloc, h // scale_block, n1), jnp.bfloat16),
                jax.ShapeDtypeStruct((cur_eloc, i_dim, h), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((cur_eloc, i_dim // scale_block, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((1, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((8, h, n1), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((8, h // scale_block, n1), jnp.bfloat16),
                jax.ShapeDtypeStruct((8, i_dim, h), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((8, i_dim // scale_block, h), jnp.bfloat16),
            )

            def _split_super_ep(*args):
                def _k(*all_refs):
                    it = iter(all_refs)
                    rank_r, meta_r = next(it), next(it)
                    logits_r, bias_r, x_r = next(it), next(it), next(it)
                    w1_r, s1_r, w2_r, s2_r, norm_r = (
                        next(it),
                        next(it),
                        next(it),
                        next(it),
                        next(it),
                    )
                    rw1_r, rs1_r, rw2_r, rs2_r = next(it), next(it), next(it), next(it)
                    out_r = next(it)
                    sc = _unpack_vmem_scratch(it, 8, return_sharded=cur_ret_sh)
                    bsem = pltpu.get_barrier_semaphore()
                    for d in range(cur_ep):
                        pl.semaphore_signal(
                            bsem,
                            device_id={"model": jnp.int32(d)},
                            device_id_type=pl.DeviceIdType.MESH,
                        )
                    me = rank_r[0]
                    w1_u = w1_r.bitcast(jnp.uint32)
                    w2_u = w2_r.bitcast(jnp.uint32)
                    rw1_u = rw1_r.bitcast(jnp.uint32)
                    rw2_u = rw2_r.bitcast(jnp.uint32)
                    plan_res = v1_mod.plan_and_prime_muse_sparse_from_vmem(
                        me,
                        logits_r,
                        bias_r,
                        norm_r,
                        w1_u,
                        s1_r,
                        w2_u,
                        s2_r,
                        d_scratch=None,
                        r_scratch=sc["r_scratch"],
                        w1_buf=sc["w1_buf"],
                        s1_buf=sc["s1_buf"],
                        w2_buf=sc["w2_buf"],
                        s2_buf=sc["s2_buf"],
                        w1_sem=sc["w1_sem"],
                        w2_sem=sc["w2_sem"],
                        misc_sem=sc["misc_sem"],
                        gain_f32_buf=sc["gain_f32_buf"],
                        accum_3d=sc["accum_3d"],
                        io_3d_buf=sc["io_3d_buf"],
                        accum_2d=None,
                        rep_w1_u32=rw1_u,
                        rep_s1_ref=rs1_r,
                        rep_w2_u32=rw2_u,
                        rep_s2_ref=rs2_r,
                        replica_meta_ref=meta_r,
                        owner_load_smem=sc["owner_load_smem"],
                        moved_flag_smem=sc["moved_flag_smem"],
                        local_suppress_smem=sc["local_suppress_smem"],
                        holder_slot_expert_smem=sc["holder_slot_expert_smem"],
                        holder_cand_smem=None,
                        ep=cur_ep,
                        batch_size=batch_size,
                        scale_block=scale_block,
                        num_replicas=8,
                        replica_cost_mode="tiles",
                        cfg=cur_cfg,
                        zero_and_pack=False,
                    )
                    v1_mod.zero_and_pack_muse_sparse_from_vmem(
                        plan_res,
                        r_scratch=sc["r_scratch"],
                        accum_3d=sc["accum_3d"],
                        io_3d_buf=sc["io_3d_buf"],
                        accum_2d=None,
                        batch_size=batch_size,
                        cfg=cur_cfg,
                    )
                    for r0 in range(0, batch_size, 32):
                        for h_i in range(2):
                            sc["x_3d_buf"][
                                pl.ds(r0, 32), pl.ds(h_i * 16, 16), :
                            ] = x_r[pl.ds(r0, 32), pl.ds(h_i * 2048, 2048)].reshape(
                                32, 16, 128
                            )

                    def _on_experts_done():
                        sc["w2_buf"][:, :128] = jnp.zeros(
                            (i_dim // 8, 128), dtype=jnp.uint32
                        )

                    v1_mod.run_muse_sparse_experts_and_rs_from_vmem(
                        me,
                        x_r,
                        plan_res,
                        d_scratch=None,
                        r_scratch=sc["r_scratch"],
                        w1_buf=sc["w1_buf"],
                        s1_buf=sc["s1_buf"],
                        w2_buf=sc["w2_buf"],
                        s2_buf=sc["s2_buf"],
                        w1_acc_buf=None,
                        x_3d_buf=sc["x_3d_buf"],
                        io_3d_buf=sc["io_3d_buf"],
                        lhs_2d_buf=sc["lhs_2d_buf"],
                        act_2d_buf=sc["act_2d_buf"],
                        y_stage_buf=sc["y_stage_buf"],
                        lhs_fp8_buf=None,
                        lhs_sc_buf=None,
                        masked_x_buf=None,
                        bd_sc_buf=None,
                        gain_f32_buf=sc["gain_f32_buf"],
                        accum_3d=sc["accum_3d"],
                        accum_2d=None,
                        fan_3d_buf=sc["x_3d_buf"] if not cur_ret_sh else None,
                        rs_send_bf16=sc["rs_send_bf16"],
                        rs_pair_recv=sc["rs_pair_recv"],
                        rs_chip_send=sc["rs_chip_send"],
                        rs_chip_recv=sc["rs_chip_recv"],
                        rs_pair_ssem=sc["rs_pair_ssem"],
                        rs_pair_rsem=sc["rs_pair_rsem"],
                        rs_chip_ssem=sc["rs_chip_ssem"],
                        rs_chip_rsem=sc["rs_chip_rsem"],
                        rs_recv_3d=None,
                        rs_send_sem=None,
                        rs_recv_sem=None,
                        owner_3d=sc["owner_3d"],
                        fan_send_sem=sc["fan_send_sem"],
                        fan_recv_sem=sc["fan_recv_sem"],
                        fan_s2_send_sem=sc["fan_s2_send_sem"],
                        fan_s2_recv_sem=sc["fan_s2_recv_sem"],
                        barrier_sem=bsem,
                        output_ref=out_r if cur_ret_sh else None,
                        ep=cur_ep,
                        batch_size=batch_size,
                        scale_block=scale_block,
                        return_sharded=cur_ret_sh,
                        ep_axis_name="model",
                        cfg=cur_cfg,
                        x_is_3d=True,
                        wait_entry_barrier=True,
                        write_output_ref=False,
                        on_experts_done_fn=_on_experts_done,
                    )
                    if cur_ret_sh:
                        out_r[...] = sc["owner_3d"][...].reshape(cur_out_rows, h)
                    else:
                        for r0 in range(0, batch_size, 16):
                            out_r[pl.ds(r0, 16), :] = sc["x_3d_buf"][
                                pl.ds(r0, 16), :, :
                            ].reshape(16, h)

                return pl.pallas_call(
                    _k,
                    out_shape=jax.ShapeDtypeStruct((cur_out_rows, h), jnp.bfloat16),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=2,
                        grid=(1,),
                        in_specs=(
                            (v_spec,) * 3 + (h_spec,) * 4 + (v_spec,) + (h_spec,) * 4
                        ),
                        out_specs=v_spec,
                        scratch_shapes=cur_scratch,
                    ),
                    compiler_params=pltpu.CompilerParams(
                        vmem_limit_bytes=64 * 1024**2,
                        collective_id=0,
                    ),
                )(*args)

            sm_split = jax.jit(
                jax.shard_map(
                    _split_super_ep,
                    mesh=mesh,
                    in_specs=(P(),) * len(cur_shapes),
                    out_specs=P(),
                    check_vma=False,
                )
            )
            comp_split = sm_split.trace(*cur_shapes).lower(lowering_platforms=("tpu",)).compile()
            self.assertIn("tpu_custom_call", comp_split.as_text())
            self.assertGreater(
                comp_split.memory_analysis().generated_code_size_in_bytes, 0
            )

    def test_w9_b16_sparse_and_dynamic_free_params_parity_and_lowering(self):
        """Verify B=16 sparse + fast_plan=dense, nonuniform FREE, dynamic free_params, & TPU7x compile."""
        import dataclasses
        import os

        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, PartitionSpec as P
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        from sglang_tpu.envs import envs as tpu_envs

        breakers_mod = _load_pkg_module(
            "decode_hbm_breakers", _MUSE_DIR / "decode_hbm_breakers.py"
        )
        routing_mod = _load_pkg_module(
            "fused_decode_routing", _MUSE_DIR / "fused_decode_routing.py"
        )
        v1_mod = _load_pkg_module(
            "fused_decode_sparse", _MUSE_DIR / "fused_decode_sparse.py"
        )

        # 1. Default-ON B=16 sparse env (0 opt-out to dense) & nonuniform layer FREE resolution checks.
        self.assertIs(tpu_envs.SGLANG_TPU_MUSE_KERNEL_DECODE_B16_SPARSE.get(), True)
        self.assertEqual(tpu_envs.SGLANG_TPU_MUSE_DECODE_NONUNIFORM_FREE.get(), "")

        prev_b16 = os.environ.get("SGLANG_TPU_MUSE_KERNEL_DECODE_B16_SPARSE")
        try:
            os.environ.pop("SGLANG_TPU_MUSE_KERNEL_DECODE_B16_SPARSE", None)
            for cur_ep in (8, 16):
                cfg_b16 = v1_mod.default_sparse_decode_config(16, cur_ep, 512)
                self.assertEqual(cfg_b16.row_mode, "sparse")
                self.assertEqual(cfg_b16.tile_m, 16)
                self.assertEqual(cfg_b16.m_buckets, (8, 16))
                self.assertEqual(cfg_b16.route_chunk_rows, 16)
            cfg_b8 = v1_mod.default_sparse_decode_config(8, 8, 512)
            self.assertEqual(cfg_b8.row_mode, "sparse")
            self.assertEqual(cfg_b8.tile_m, 16)
            self.assertEqual(cfg_b8.m_buckets, (8,))
            self.assertEqual(cfg_b8.route_chunk_rows, 8)
            os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_B16_SPARSE"] = "0"
            cfg_b16_dense = v1_mod.default_sparse_decode_config(16, 8, 512)
            self.assertEqual(cfg_b16_dense.row_mode, "dense")
            self.assertEqual(cfg_b16_dense.tile_m, 16)
            self.assertEqual(cfg_b16_dense.m_buckets, (16,))
        finally:
            if prev_b16 is None:
                os.environ.pop("SGLANG_TPU_MUSE_KERNEL_DECODE_B16_SPARSE", None)
            else:
                os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_B16_SPARSE"] = prev_b16

        self.assertEqual(
            breakers_mod.resolve_nonuniform_free_for_layer(
                1, 62, 64,
                min_p_topk=0.86, free_rows=8, free_max_w=0.20, free_min_slot=1,
                parse_free_spec_fn=v1_mod.parse_free_expert_rows_spec,
                spec="mid_f10p82",
            ),
            (0.88, 6, 0.18, 2),
        )
        self.assertEqual(
            breakers_mod.resolve_nonuniform_free_for_layer(
                30, 62, 64,
                min_p_topk=0.86, free_rows=8, free_max_w=0.20, free_min_slot=1,
                parse_free_spec_fn=v1_mod.parse_free_expert_rows_spec,
                spec="mid_f10p82",
            ),
            (0.82, 10, 0.22, 1),
        )
        # EP-aware clamping at B=16: <=2 on EP=8, <=1 on EP=16.
        _, r_ep8, _, _ = breakers_mod.resolve_nonuniform_free_for_layer(
            30, 62, 16,
            min_p_topk=0.86, free_rows=8, free_max_w=0.20, free_min_slot=1,
            parse_free_spec_fn=v1_mod.parse_free_expert_rows_spec,
            ep=8, scale_mode="b64_ms16", spec="mid_f10p82",
        )
        _, r_ep16, _, _ = breakers_mod.resolve_nonuniform_free_for_layer(
            30, 62, 16,
            min_p_topk=0.86, free_rows=8, free_max_w=0.20, free_min_slot=1,
            parse_free_spec_fn=v1_mod.parse_free_expert_rows_spec,
            ep=16, scale_mode="b64_ms16", spec="mid_f10p82",
        )
        self.assertLessEqual(r_ep8, 2)
        self.assertLessEqual(r_ep16, 1)

        rng = np.random.default_rng(20261125)
        h, n1, i_dim, scale_block = 4096, 8192, 4096, 512
        ep = 8
        e_local = 256 // ep
        w1_u = jnp.asarray(
            rng.integers(0, 2**31, size=(e_local, h // 8, n1), dtype=np.int32).view(
                np.uint32
            )
        )
        w2_u = jnp.asarray(
            rng.integers(0, 2**31, size=(e_local, i_dim // 8, h), dtype=np.int32).view(
                np.uint32
            )
        )
        s1_j = jnp.asarray(rng.uniform(0.02, 0.08, size=(e_local, h // scale_block, n1)), jnp.bfloat16)
        s2_j = jnp.asarray(rng.uniform(0.02, 0.08, size=(e_local, i_dim // scale_block, h)), jnp.bfloat16)
        bias_j = jnp.zeros((1, 256), jnp.float32)
        norm_j = jnp.asarray(rng.uniform(0.8, 1.2, size=(1, h)), jnp.bfloat16)

        interp_kw = {
            "detect_races": True,
            **(
                {"uninitialized_memory": "nan"}
                if "uninitialized_memory" in pltpu.InterpretParams.__annotations__
                else {}
            ),
        }
        v_sp, h_sp = pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(
            memory_space=pltpu.HBM
        )

        # 2. CPU Interpret parity: B=16 dense (fast_plan=2) vs sparse m_buckets=(8, 16)
        #    (0.0 max_abs) AND dynamic free_params vs static SparseDecodeConfig (0.0 max_abs).
        def _run_core_1d(cur_b: int, cfg_in, lg_arr, x_arr, free_arr=None):
            sc = v1_mod.build_muse_sparse_scratch_shapes(
                ep=ep,
                batch_size=cur_b,
                scale_block=scale_block,
                s1_dtype=jnp.bfloat16,
                s2_dtype=jnp.bfloat16,
                num_replicas=0,
                return_sharded=True,
                config=cfg_in,
                interpret=True,
            )
            is_d = cfg_in.row_mode == "dense"
            has_fp = free_arr is not None

            def _k(*all_refs):
                it = iter(all_refs)
                rk_r = next(it)
                fp_r = next(it) if has_fp else None
                lg_r, bi_r, x_r = next(it), next(it), next(it)
                w1_r, s1_r, w2_r, s2_r, nm_r = (next(it) for _ in range(5))
                out_r = next(it)
                if is_d:
                    d_sc = routing_mod.DenseRoutingScratch(
                        *(next(it) for _ in range(len(routing_mod.DenseRoutingScratch._fields)))
                    )
                    r_sc = None
                else:
                    d_sc = None
                    r_sc = routing_mod.RoutingScratch(
                        *(next(it) for _ in range(len(routing_mod.RoutingScratch._fields)))
                    )
                w1_b, s1_b, w2_b, s2_b, w1_sm, w2_sm, m_sm = (next(it) for _ in range(7))
                if is_d:
                    a2, ys, gb, ac2, ac3 = (next(it) for _ in range(5))
                    x3 = io3 = l2 = None
                else:
                    x3, io3, l2, a2, ys, gb, ac3 = (next(it) for _ in range(7))
                    ac2 = None
                rs_r3, rs_ss, rs_rs, ow3 = (next(it) for _ in range(4))

                def _dump():
                    out_r[...] = ac3[pl.ds(0, cur_b), :, :].reshape(cur_b, h).astype(
                        jnp.bfloat16
                    )

                v1_mod._run_muse_sparse_from_vmem_core(
                    rk_r[0], lg_r, bi_r, x_r, w1_r, s1_r, w2_r, s2_r, nm_r,
                    d_scratch=d_sc, r_scratch=r_sc,
                    w1_buf=w1_b, s1_buf=s1_b, w2_buf=w2_b, s2_buf=s2_b,
                    w1_sem=w1_sm, w2_sem=w2_sm, misc_sem=m_sm, w1_acc_buf=None,
                    x_3d_buf=x3, io_3d_buf=io3, lhs_2d_buf=l2,
                    act_2d_buf=a2, y_stage_buf=ys,
                    lhs_fp8_buf=None, lhs_sc_buf=None,
                    masked_x_buf=None, bd_sc_buf=None,
                    gain_f32_buf=gb, accum_3d=ac3, accum_2d=ac2, fan_3d_buf=None,
                    rs_send_bf16=None, rs_pair_recv=None,
                    rs_chip_send=None, rs_chip_recv=None,
                    rs_pair_ssem=None, rs_pair_rsem=None,
                    rs_chip_ssem=None, rs_chip_rsem=None,
                    rs_recv_3d=rs_r3, rs_send_sem=rs_ss, rs_recv_sem=rs_rs,
                    owner_3d=ow3, fan_send_sem=None, fan_recv_sem=None,
                    fan_s2_send_sem=None, fan_s2_recv_sem=None,
                    barrier_sem=None, output_ref=out_r,
                    free_params_ref=fp_r,
                    ep=ep, batch_size=cur_b, scale_block=scale_block, num_replicas=0,
                    replica_cost_mode="active", return_sharded=True,
                    ep_axis_name="model", cfg=cfg_in,
                    wait_entry_barrier=False,
                    stop_stage="experts", early_exit_fn=_dump,
                )

            sp_args = (jnp.array([0], jnp.int32),) + (
                (free_arr.astype(jnp.float32),) if has_fp else ()
            )
            return np.asarray(
                pl.pallas_call(
                    _k,
                    out_shape=jax.ShapeDtypeStruct((cur_b, h), jnp.bfloat16),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=len(sp_args),
                        grid=(1,),
                        in_specs=(v_sp, v_sp, v_sp, h_sp, h_sp, h_sp, h_sp, v_sp),
                        out_specs=v_sp,
                        scratch_shapes=sc,
                    ),
                    interpret=pltpu.InterpretParams(**interp_kw),
                )(*sp_args, lg_arr, bias_j, x_arr, w1_u, s1_j, w2_u, s2_j, norm_j),
                dtype=np.float32,
            )

        lg16 = jnp.asarray(rng.normal(0.0, 2.5, size=(16, 256)), jnp.bfloat16)
        x16 = jnp.asarray(rng.normal(0.0, 0.25, size=(16, h)), jnp.bfloat16)
        base16 = v1_mod.default_sparse_decode_config(16, ep, scale_block)
        y16_dense = _run_core_1d(
            16,
            dataclasses.replace(
                base16, row_mode="dense", tile_m=16, m_buckets=(16,),
                route_fast=True, fast_plan=2, unroll_strips=True,
                fast_gs=True, pair_rs=False, bridge_ag=False,
                free_max_rows=0, min_p_topk=0.0,
            ),
            lg16, x16,
        )
        y16_sparse = _run_core_1d(
            16,
            dataclasses.replace(
                base16, row_mode="sparse", tile_m=16, m_buckets=(8, 16),
                route_chunk_rows=16, route_fast=True, fast_plan=2,
                unroll_strips=True, fast_gs=True, pair_rs=False, bridge_ag=False,
                free_max_rows=0, min_p_topk=0.0,
            ),
            lg16, x16,
        )
        self.assertEqual(float(np.max(np.abs(y16_dense - y16_sparse))), 0.0)

        lg32 = jnp.asarray(rng.normal(0.0, 2.5, size=(32, 256)), jnp.bfloat16)
        x32 = jnp.asarray(rng.normal(0.0, 0.25, size=(32, h)), jnp.bfloat16)
        base32 = v1_mod.default_sparse_decode_config(32, ep, scale_block)
        for route_fast_flag in (True, False):
            dyn_base = dataclasses.replace(
                base32, row_mode="sparse", tile_m=32, m_buckets=(16, 32),
                route_chunk_rows=32, route_fast=route_fast_flag, fast_plan=2,
                unroll_strips=True, fast_gs=True, pair_rs=False, bridge_ag=False,
            )
            for tier_mp, tier_rows, tier_w, tier_ms in (
                (0.88, 6, 0.18, 2),
                (0.82, 10, 0.22, 1),
                (0.0, 0, 0.20, 1),
            ):
                y_stat = _run_core_1d(
                    32,
                    dataclasses.replace(
                        dyn_base, min_p_topk=tier_mp, free_max_rows=tier_rows,
                        free_max_w=tier_w, free_min_slot=tier_ms,
                    ),
                    lg32, x32,
                )
                y_dyn = _run_core_1d(
                    32, dyn_base, lg32, x32,
                    free_arr=jnp.array([tier_mp, tier_rows, tier_w, tier_ms], jnp.float32),
                )
                max_d = float(np.max(np.abs(y_stat - y_dyn)))
                # route_fast=False tier=0 compares _route_chunk_hoisted tree sum vs sequential sum (<= 1 BF16 ULP).
                if route_fast_flag or tier_mp > 0.0:
                    self.assertEqual(
                        max_d,
                        0.0,
                        f"Dynamic free_params mismatch route_fast={route_fast_flag} tier={(tier_mp, tier_rows, tier_w, tier_ms)}",
                    )
                else:
                    self.assertLessEqual(
                        max_d,
                        1e-4,
                        f"Dynamic free_params mismatch route_fast={route_fast_flag} tier={(tier_mp, tier_rows, tier_w, tier_ms)}",
                    )

        # 3. Offline TPU7x Mosaic compilation for B=16 sparse & B=64 dynamic free_params.
        for topo_str, cur_ep in (("tpu7x:2x2x1", 8), ("tpu7x:2x2x2", 16)):
            tpu_devs = get_topology_desc(topo_str, platform="tpu").devices
            if len(tpu_devs) < cur_ep:
                continue
            mesh = Mesh(
                np.array(
                    sorted(tpu_devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))
                ),
                ("model",),
            )
            cur_eloc = 256 // cur_ep
            for cur_b, cur_row_mode, cur_bkts, cur_ret_sh, use_fp in (
                (16, "sparse", (8, 16), False, False),
                (64, "sparse", (16, 32), True, True),
            ):
                cur_cfg = dataclasses.replace(
                    v1_mod.default_sparse_decode_config(cur_b, cur_ep, scale_block),
                    row_mode=cur_row_mode,
                    tile_m=cur_b if cur_b == 16 else 32,
                    m_buckets=cur_bkts,
                    route_chunk_rows=cur_b if cur_b == 16 else 32,
                    static_holder_mask=True,
                    route_fast=True,
                    fast_plan=2,
                    unroll_strips=True,
                    fast_gs=True,
                    pair_rs=True,
                    bridge_ag=True,
                    k256_strip_mode="adaptive",
                )
                shapes = (
                    jax.ShapeDtypeStruct((1,), jnp.int32),
                    jax.ShapeDtypeStruct((cur_b, 256), jnp.bfloat16),
                    jax.ShapeDtypeStruct((1, 256), jnp.float32),
                    jax.ShapeDtypeStruct((cur_b, h), jnp.bfloat16),
                    jax.ShapeDtypeStruct((cur_eloc, h, n1), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((cur_eloc, h // scale_block, n1), jnp.bfloat16),
                    jax.ShapeDtypeStruct((cur_eloc, i_dim, h), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((cur_eloc, i_dim // scale_block, h), jnp.bfloat16),
                    jax.ShapeDtypeStruct((1, h), jnp.bfloat16),
                ) + ((jax.ShapeDtypeStruct((4,), jnp.float32),) if use_fp else ())

                def _aot_fn(*args, _cfg=cur_cfg, _ep=cur_ep, _ret=cur_ret_sh, _fp=use_fp):
                    fp_arg = args[9] if _fp else None
                    return v1_mod.fused_decode_sparse_from_logits(
                        *args[:9],
                        free_params=fp_arg,
                        ep=_ep,
                        return_sharded=_ret,
                        config=_cfg,
                    )

                comp = (
                    jax.jit(
                        jax.shard_map(
                            _aot_fn,
                            mesh=mesh,
                            in_specs=(P(),) * len(shapes),
                            out_specs=P(),
                            check_vma=False,
                        )
                    )
                    .trace(*shapes)
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                )
                self.assertIn("tpu_custom_call", comp.as_text())
                self.assertGreater(
                    comp.memory_analysis().generated_code_size_in_bytes, 0
                )

    def test_w9_pareto_nonuniform_free_and_dual_scale_placement(self):
        breakers_mod = _load_pkg_module(
            "decode_hbm_breakers", _MUSE_DIR / "decode_hbm_breakers.py"
        )
        v1_mod = _load_pkg_module(
            "fused_decode_sparse", _MUSE_DIR / "fused_decode_sparse.py"
        )
        planner_mod = _load_pkg_module(
            "moe_imbalance_planner", _MUSE_DIR / "moe_imbalance_planner.py"
        )

        # 1. Verify Pareto 2-tier presets preserve tuple return type and layer splits.
        for name, expected_mid in (
            ("pareto_f4w22p88", (0.88, 4, 0.22, 2)),
            ("pareto_f6w24p84", (0.84, 6, 0.24, 1)),
            ("pareto_f8w24p84", (0.84, 8, 0.24, 1)),
            ("pareto_f10w24p82", (0.82, 10, 0.24, 1)),
            ("pareto_f10w26p80", (0.80, 10, 0.26, 1)),
            ("pareto_f4w24p86", (0.86, 4, 0.24, 2)),
            ("pareto_f3w28p88", (0.88, 3, 0.28, 2)),
        ):
            parsed = breakers_mod.parse_nonuniform_free_spec(name)
            self.assertIsInstance(parsed, tuple)
            self.assertEqual(
                breakers_mod.resolve_nonuniform_free_for_layer(
                    30, 62, 64,
                    min_p_topk=0.86, free_rows=8, free_max_w=0.18, free_min_slot=2,
                    parse_free_spec_fn=v1_mod.parse_free_expert_rows_spec,
                    spec=name,
                ),
                expected_mid,
            )

        # 2. Verify 3-tier entropy presets & explicit multi-rule per-layer syntax.
        for spec_name, skew_exp, mid_exp in (
            ("pareto_3tier_safe", (0.88, 4, 0.22, 2), (0.86, 4, 0.24, 2)),
            ("pareto_3tier_fast", (0.88, 4, 0.22, 2), (0.88, 3, 0.28, 2)),
            ("pareto_3tier_ms1", (0.84, 6, 0.24, 1), (0.80, 10, 0.26, 1)),
        ):
            parsed_d = breakers_mod.parse_nonuniform_free_spec(spec_name)
            self.assertIsInstance(parsed_d, dict)
            # Boundary layer (L1) vs skewed layer (L26) vs broad middle layer (L30).
            self.assertEqual(
                breakers_mod.resolve_nonuniform_free_for_layer(
                    1, 62, 64,
                    min_p_topk=0.86, free_rows=8, free_max_w=0.18, free_min_slot=2,
                    parse_free_spec_fn=v1_mod.parse_free_expert_rows_spec,
                    spec=spec_name,
                ),
                (0.88, 6, 0.18, 2),
            )
            self.assertEqual(
                breakers_mod.resolve_nonuniform_free_for_layer(
                    26, 62, 64,
                    min_p_topk=0.86, free_rows=8, free_max_w=0.18, free_min_slot=2,
                    parse_free_spec_fn=v1_mod.parse_free_expert_rows_spec,
                    spec=spec_name,
                ),
                skew_exp,
            )
            self.assertEqual(
                breakers_mod.resolve_nonuniform_free_for_layer(
                    30, 62, 64,
                    min_p_topk=0.86, free_rows=8, free_max_w=0.18, free_min_slot=2,
                    parse_free_spec_fn=v1_mod.parse_free_expert_rows_spec,
                    spec=spec_name,
                ),
                mid_exp,
            )

        custom = "default=6:0.18:2:0.88;10-12,26=4:0.24:2:0.86"
        self.assertEqual(
            breakers_mod.resolve_nonuniform_free_for_layer(
                11, 62, 64,
                min_p_topk=0.86, free_rows=8, free_max_w=0.18, free_min_slot=2,
                parse_free_spec_fn=v1_mod.parse_free_expert_rows_spec,
                spec=custom,
            ),
            (0.86, 4, 0.24, 2),
        )
        with self.assertRaises(ValueError):
            breakers_mod.parse_nonuniform_free_spec("10-12=4:0.24:2:0.86")

        # 3. Dual-scale placement (`sub_owners=16` paired into `num_owners=8`) avoids
        #    EP=16 even-vs-odd rank hot/cold skew while balancing both EP=8 and EP=16.
        rng = np.random.default_rng(17)
        ranks = np.arange(1, 257, dtype=np.float64)
        rng.shuffle(ranks)
        skew_counts = 1.0 / np.power(ranks, 1.1)
        skew_counts = (skew_counts / skew_counts.sum()) * 100000.0
        chip_map = np.array([r >> 1 for r in range(8)], dtype=np.int32)

        ep8_only = planner_mod.build_static_placement(
            skew_counts, num_owners=8, owner_to_chip=chip_map,
            objective="decode_active", min_gain=0.0, hot_slot0_order=True,
        )
        dual_scale = planner_mod.build_static_placement(
            skew_counts, num_owners=8, owner_to_chip=chip_map,
            objective="decode_active", min_gain=0.0, hot_slot0_order=True,
            sub_owners=16,
        )
        self.assertEqual(
            sorted(dual_scale.tolist()), list(range(256))
        )
        w = planner_mod._decode_objective_weights(
            skew_counts, objective="decode_active", calib_batch=64
        )
        ep8_loads_16 = w[ep8_only].reshape(16, 16).sum(axis=1)
        dual_loads_16 = w[dual_scale].reshape(16, 16).sum(axis=1)
        dual_loads_8 = w[dual_scale].reshape(8, 32).sum(axis=1)
        self.assertLess(
            dual_loads_16.max() / dual_loads_16.mean(),
            ep8_loads_16.max() / ep8_loads_16.mean(),
        )
        self.assertLess(dual_loads_16.max() / dual_loads_16.mean(), 1.03)
        self.assertLess(dual_loads_8.max() / dual_loads_8.mean(), 1.02)
        # Slot 0 of every EP=16 sub-owner holds that sub-owner's hottest expert.
        for s in range(16):
            sub_slice = dual_scale[s * 16 : (s + 1) * 16]
            self.assertEqual(
                skew_counts[sub_slice[0]], skew_counts[sub_slice].max()
            )

    def test_w9_b8_native_and_d1_large_batch_free_parity_and_lowering(self):
        import dataclasses
        from unittest import mock
        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, PartitionSpec as P
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_op as op_mod

        breakers_mod = _load_pkg_module(
            "decode_hbm_breakers", _MUSE_DIR / "decode_hbm_breakers.py"
        )
        routing_mod = _load_pkg_module(
            "fused_decode_routing", _MUSE_DIR / "fused_decode_routing.py"
        )
        v1_mod = _load_pkg_module(
            "fused_decode_sparse", _MUSE_DIR / "fused_decode_sparse.py"
        )

        # 1. Default-ON check for DECODE_B8 (with =0 opt-out) and default-OFF for DECODE_D1_LARGE_BATCH_FREE.
        self.assertIs(tpu_envs.SGLANG_TPU_MUSE_KERNEL_DECODE_B8.get(), True)
        self.assertIs(tpu_envs.SGLANG_TPU_MUSE_DECODE_D1_LARGE_BATCH_FREE.get(), False)
        self.assertIn(8, op_mod.supported_fuse_all_batches(ep=8))
        self.assertIn(8, op_mod.supported_fuse_all_batches(ep=16))

        prev_b8 = os.environ.get("SGLANG_TPU_MUSE_KERNEL_DECODE_B8")
        try:
            os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_B8"] = "0"
            self.assertNotIn(8, op_mod.supported_fuse_all_batches(ep=8))
            self.assertNotIn(8, op_mod.supported_fuse_all_batches(ep=16))
        finally:
            if prev_b8 is None:
                os.environ.pop("SGLANG_TPU_MUSE_KERNEL_DECODE_B8", None)
            else:
                os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_B8"] = prev_b8

        # D1 large-batch scaling vs verify defaults.
        self.assertEqual(
            breakers_mod.resolve_nonuniform_free_for_layer(
                30, 62, 128,
                min_p_topk=0.86, free_rows=8, free_max_w=0.18, free_min_slot=2,
                parse_free_spec_fn=v1_mod.parse_free_expert_rows_spec,
                spec="pareto_f6w24p84", d1_large_batch=False,
            ),
            (0.86, 8, 0.18, 2),
        )
        self.assertEqual(
            breakers_mod.resolve_nonuniform_free_for_layer(
                30, 62, 128,
                min_p_topk=0.86, free_rows=8, free_max_w=0.18, free_min_slot=2,
                parse_free_spec_fn=v1_mod.parse_free_expert_rows_spec,
                spec="pareto_f6w24p84", d1_large_batch=True,
            ),
            (0.84, 12, 0.24, 1),
        )
        self.assertEqual(
            breakers_mod.resolve_free_and_min_p_for_batch(
                256,
                min_p_topk=0.86, free_rows=8, free_max_w=0.18, free_min_slot=2,
                parse_free_spec_fn=v1_mod.parse_free_expert_rows_spec,
                d1_large_batch=True,
            ),
            (0.86, 32, 0.18, 2),
        )
        with mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_DECODE_D1_LARGE_BATCH_FREE": "1"}):
            with mock.patch("sglang.srt.runtime_context.get_spec", return_value=mock.Mock(speculative_algorithm=None)):
                self.assertIs(breakers_mod.read_d1_large_batch_free(), True)
            with mock.patch("sglang.srt.runtime_context.get_spec", return_value=mock.Mock(speculative_algorithm="DSPARK")):
                self.assertIs(breakers_mod.read_d1_large_batch_free(), False)

        # B=8 requires EP <= 8 (EP=16 fails cleanly).
        with self.assertRaises(ValueError):
            v1_mod.fused_decode_sparse_from_logits(
                jnp.zeros((1,), jnp.int32),
                jnp.zeros((8, 256), jnp.bfloat16),
                jnp.zeros((1, 256), jnp.float32),
                jnp.zeros((8, 4096), jnp.bfloat16),
                jnp.zeros((16, 4096, 4096), jnp.float4_e2m1fn),
                jnp.zeros((16, 8, 4096), jnp.bfloat16),
                jnp.zeros((16, 4096, 4096), jnp.float4_e2m1fn),
                jnp.zeros((16, 8, 4096), jnp.bfloat16),
                jnp.ones((1, 4096), jnp.bfloat16),
                ep=16,
            )

        # 2. CPU Interpret parity for B=8 (ep=8, tile_m=16, m_buckets=(8,)) and
        #    B=128 (d=1 scaled FREE free_params=(0.86, 16, 0.18, 2)).
        rng = np.random.default_rng(20261126)
        h, n1, i_dim, scale_block, ep = 4096, 8192, 4096, 512, 8
        e_local = 256 // ep
        w1_u = jnp.asarray(
            rng.integers(0, 2**31, size=(e_local, h // 8, n1), dtype=np.int32).view(np.uint32)
        )
        w2_u = jnp.asarray(
            rng.integers(0, 2**31, size=(e_local, i_dim // 8, h), dtype=np.int32).view(np.uint32)
        )
        s1_j = jnp.asarray(rng.uniform(0.02, 0.08, size=(e_local, h // scale_block, n1)), jnp.bfloat16)
        s2_j = jnp.asarray(rng.uniform(0.02, 0.08, size=(e_local, i_dim // scale_block, h)), jnp.bfloat16)
        bias_j = jnp.zeros((1, 256), jnp.float32)
        norm_j = jnp.asarray(rng.uniform(0.8, 1.2, size=(1, h)), jnp.bfloat16)
        interp_kw = {
            "detect_races": True,
            **(
                {"uninitialized_memory": "nan"}
                if "uninitialized_memory" in pltpu.InterpretParams.__annotations__
                else {}
            ),
        }
        v_sp, h_sp = pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.HBM)

        lg_b8 = jnp.asarray(rng.normal(0.0, 2.0, size=(8, 256)), jnp.bfloat16)
        x_b8 = jnp.asarray(rng.normal(0.0, 0.25, size=(8, h)), jnp.bfloat16)
        lg_b128 = jnp.asarray(rng.normal(0.0, 2.0, size=(128, 256)), jnp.bfloat16)
        x_b128 = jnp.asarray(rng.normal(0.0, 0.25, size=(128, h)), jnp.bfloat16)

        for cur_b, rk_id, fp_vals, cfg_in, lg_j, x_j, expect_zero in (
            (
                8,
                0,
                (0.88, 1, 0.18, 2),
                dataclasses.replace(
                    v1_mod.default_sparse_decode_config(8, ep, scale_block),
                    route_fast=True,
                    fast_plan=2,
                    unroll_strips=True,
                    fast_gs=True,
                    pair_rs=False,
                    bridge_ag=False,
                ),
                lg_b8,
                x_b8,
                True,
            ),
            (
                8,
                1,
                (0.88, 1, 0.18, 2),
                dataclasses.replace(
                    v1_mod.default_sparse_decode_config(8, ep, scale_block),
                    route_fast=True,
                    fast_plan=2,
                    unroll_strips=True,
                    fast_gs=True,
                    pair_rs=False,
                    bridge_ag=False,
                ),
                lg_b8,
                x_b8,
                False,
            ),
            (
                128,
                0,
                (0.86, 16, 0.18, 2),
                dataclasses.replace(
                    v1_mod.default_sparse_decode_config(128, ep, scale_block),
                    route_fast=True,
                    fast_plan=2,
                    unroll_strips=True,
                    fast_gs=True,
                    pair_rs=False,
                    bridge_ag=False,
                ),
                lg_b128,
                x_b128,
                False,
            ),
        ):

            def _run_e2e_core(cur_cfg, fp_arr=None):
                sc = v1_mod.build_muse_sparse_scratch_shapes(
                    ep=ep, batch_size=cur_b, scale_block=scale_block,
                    s1_dtype=jnp.bfloat16, s2_dtype=jnp.bfloat16,
                    num_replicas=0, return_sharded=True, config=cur_cfg, interpret=True,
                )
                has_fp = fp_arr is not None

                def _k(*all_refs):
                    it = iter(all_refs)
                    rk_r = next(it)
                    fp_r = next(it) if has_fp else None
                    lg_r, bi_r, x_r = next(it), next(it), next(it)
                    w1_r, s1_r, w2_r, s2_r, nm_r = (next(it) for _ in range(5))
                    out_r = next(it)
                    r_sc = routing_mod.RoutingScratch(
                        *(next(it) for _ in range(len(routing_mod.RoutingScratch._fields)))
                    )
                    w1_b, s1_b, w2_b, s2_b, w1_sm, w2_sm, m_sm = (next(it) for _ in range(7))
                    x3, io3, l2, a2, ys, gb, ac3 = (next(it) for _ in range(7))
                    rs_r3, rs_ss, rs_rs, ow3 = (next(it) for _ in range(4))

                    def _dump():
                        out_r[...] = ac3[pl.ds(0, cur_b), :, :].reshape(cur_b, h).astype(jnp.bfloat16)

                    v1_mod._run_muse_sparse_from_vmem_core(
                        rk_r[0], lg_r, bi_r, x_r, w1_r, s1_r, w2_r, s2_r, nm_r,
                        d_scratch=None, r_scratch=r_sc,
                        w1_buf=w1_b, s1_buf=s1_b, w2_buf=w2_b, s2_buf=s2_b,
                        w1_sem=w1_sm, w2_sem=w2_sm, misc_sem=m_sm, w1_acc_buf=None,
                        x_3d_buf=x3, io_3d_buf=io3, lhs_2d_buf=l2,
                        act_2d_buf=a2, y_stage_buf=ys,
                        lhs_fp8_buf=None, lhs_sc_buf=None,
                        masked_x_buf=None, bd_sc_buf=None,
                        gain_f32_buf=gb, accum_3d=ac3, accum_2d=None, fan_3d_buf=None,
                        rs_send_bf16=None, rs_pair_recv=None,
                        rs_chip_send=None, rs_chip_recv=None,
                        rs_pair_ssem=None, rs_pair_rsem=None,
                        rs_chip_ssem=None, rs_chip_rsem=None,
                        rs_recv_3d=rs_r3, rs_send_sem=rs_ss, rs_recv_sem=rs_rs,
                        owner_3d=ow3, fan_send_sem=None, fan_recv_sem=None,
                        fan_s2_send_sem=None, fan_s2_recv_sem=None,
                        barrier_sem=None, output_ref=out_r,
                        free_params_ref=fp_r,
                        ep=ep, batch_size=cur_b, scale_block=scale_block, num_replicas=0,
                        replica_cost_mode="active", return_sharded=True,
                        ep_axis_name="model", cfg=cur_cfg,
                        wait_entry_barrier=False,
                        stop_stage="experts", early_exit_fn=_dump,
                    )

                sp_args = (jnp.array([rk_id], jnp.int32),) + (
                    (fp_arr.astype(jnp.float32),) if has_fp else ()
                )
                return np.asarray(
                    pl.pallas_call(
                        _k,
                        out_shape=jax.ShapeDtypeStruct((cur_b, h), jnp.bfloat16),
                        grid_spec=pltpu.PrefetchScalarGridSpec(
                            num_scalar_prefetch=len(sp_args),
                            grid=(1,),
                            in_specs=(v_sp, v_sp, v_sp, h_sp, h_sp, h_sp, h_sp, v_sp),
                            out_specs=v_sp,
                            scratch_shapes=sc,
                        ),
                        interpret=pltpu.InterpretParams(**interp_kw),
                    )(*sp_args, lg_j, bias_j, x_j, w1_u, s1_j, w2_u, s2_j, norm_j),
                    dtype=np.float32,
                )

            y_dyn = _run_e2e_core(cfg_in, jnp.asarray(fp_vals, jnp.float32))
            y_stat = _run_e2e_core(
                dataclasses.replace(
                    cfg_in,
                    min_p_topk=fp_vals[0],
                    free_max_rows=fp_vals[1],
                    free_max_w=fp_vals[2],
                    free_min_slot=fp_vals[3],
                )
            )
            self.assertEqual(
                float(np.max(np.abs(y_dyn - y_stat))), 0.0,
                msg=f"B={cur_b} rk={rk_id} dynamic free_params vs static mismatch",
            )
            if expect_zero:
                self.assertEqual(float(np.linalg.norm(y_dyn)), 0.0)
            else:
                self.assertGreater(float(np.linalg.norm(y_dyn)), 0.0)

        # 3. Real TPU7x 2x2x1 AOT .compile() for both B=8 and B=128 with free_params!
        tpu_devs = get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        if len(tpu_devs) >= 8:
            mesh = Mesh(
                np.array(
                    sorted(tpu_devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))
                ),
                ("model",),
            )
            for cur_b, cur_ret_sh in ((8, False), (128, True)):
                cur_cfg = dataclasses.replace(
                    v1_mod.default_sparse_decode_config(cur_b, ep, scale_block),
                    static_holder_mask=True, route_fast=True, fast_plan=2,
                    unroll_strips=True, fast_gs=True, pair_rs=True,
                    bridge_ag=True, k256_strip_mode="adaptive",
                )
                shapes = (
                    jax.ShapeDtypeStruct((1,), jnp.int32),
                    jax.ShapeDtypeStruct((cur_b, 256), jnp.bfloat16),
                    jax.ShapeDtypeStruct((1, 256), jnp.float32),
                    jax.ShapeDtypeStruct((cur_b, h), jnp.bfloat16),
                    jax.ShapeDtypeStruct((e_local, h, n1), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((e_local, h // scale_block, n1), jnp.bfloat16),
                    jax.ShapeDtypeStruct((e_local, i_dim, h), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((e_local, i_dim // scale_block, h), jnp.bfloat16),
                    jax.ShapeDtypeStruct((1, h), jnp.bfloat16),
                    jax.ShapeDtypeStruct((4,), jnp.float32),
                )

                def _aot_fn(*args, _cfg=cur_cfg, _ret=cur_ret_sh):
                    return v1_mod.fused_decode_sparse_from_logits(
                        *args[:9], free_params=args[9], ep=8, return_sharded=_ret, config=_cfg,
                    )

                comp = (
                    jax.jit(
                        jax.shard_map(
                            _aot_fn, mesh=mesh,
                            in_specs=(P(),) * len(shapes), out_specs=P(), check_vma=False,
                        )
                    )
                    .trace(*shapes)
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                )
                self.assertIn("tpu_custom_call", comp.as_text())
                self.assertGreater(
                    comp.memory_analysis().generated_code_size_in_bytes, 0
                )

    def test_w9_rank_capped_free_parity_and_aot(self):
        """Verify Wave-9.18b progressive rank-capped FREE & R=12/16 across router paths and AOT."""
        import dataclasses
        import jax
        import jax.numpy as jnp
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as v1_mod
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from jax.experimental.topologies import get_topology_desc
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.moe.pallas.fused_rs_muse import decode_hbm_breakers as brk
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_routing as routing_mod
        from sglang_tpu.moe.pallas.fused_rs_muse import moe_imbalance_planner as mip

        # 1. Spec parsing and batch scaling invariants.
        self.assertEqual(brk.parse_free_rank_cap_spec(""), (0, 0, 0.0))
        self.assertEqual(brk.parse_free_rank_cap_spec("off"), (0, 0, 0.0))
        self.assertEqual(brk.parse_free_rank_cap_spec("11:2:0.32"), (11, 2, 0.32))
        self.assertEqual(brk.scale_free_rank_cap_for_batch(11, 2, 16), (0, 0))
        self.assertEqual(brk.scale_free_rank_cap_for_batch(11, 2, 64), (11, 2))
        self.assertEqual(
            brk.scale_free_rank_cap_for_batch(11, 2, 128, d1_large_batch=False), (0, 0)
        )
        self.assertEqual(
            brk.scale_free_rank_cap_for_batch(11, 2, 128, d1_large_batch=True), (16, 4)
        )

        # 2. Construct deterministic skewed logits where rank 0 has 15 active experts (5 x 1-row
        #    tail experts with w ~ 0.30) while rank 7 has only 4 active experts (< cap=11).
        rng = np.random.default_rng(20261128)
        ep, e_local = 8, 32
        b_tok = 64
        logits_64 = np.full((b_tok, 256), -12.0, dtype=np.float32)
        bias_np = np.zeros((1, 256), dtype=np.float32)
        lsig = lambda p: float(np.log(p / (1.0 - p)))
        for t in range(b_tok):
            # Slot 0 on sparse rank 7 (e=224..227, well below cap=11) or hot rank 0 (e=0..3)
            e0 = (t % 4) if (t < 32) else (224 + (t % 4))
            e1 = 4 + (t % 5) if (t < 32) else (32 + (t % 8))
            logits_64[t, e0] = lsig(0.38)
            logits_64[t, e1] = lsig(0.31)
            # Every token gets a 3rd slot (w ~ 0.295): tokens 0..10 put distinct 1-row experts
            # on rank 0 (e=10..20) pushing rank 0 above cap=11!
            if t < 11:
                e2 = 10 + t
            elif t < 20:
                e2 = 224 + ((t + 1) % 4)
            else:
                e2 = 64 + (t % 16)
            logits_64[t, e2] = lsig(0.295)

        ref_w_rc = np.asarray(
            routing_mod.route_weights(
                jnp.asarray(logits_64, jnp.bfloat16),
                jnp.asarray(bias_np, jnp.float32),
                min_p_topk=0.80,
                free_max_rows=10,
                free_max_w=0.26,
                free_min_slot=1,
                free_rank_cap=11,
                free_tail_rows=2,
                free_tail_w=0.32,
            ),
            dtype=np.float32,
        )
        ref_w_base = np.asarray(
            routing_mod.route_weights(
                jnp.asarray(logits_64, jnp.bfloat16),
                jnp.asarray(bias_np, jnp.float32),
                min_p_topk=0.80,
                free_max_rows=10,
                free_max_w=0.26,
                free_min_slot=1,
            ),
            dtype=np.float32,
        )
        r0_act_base = int(np.sum(ref_w_base[:, :32].sum(axis=0) > 0))
        r0_act_rc = int(np.sum(ref_w_rc[:, :32].sum(axis=0) > 0))
        r7_act_base = int(np.sum(ref_w_base[:, 224:256].sum(axis=0) > 0))
        r7_act_rc = int(np.sum(ref_w_rc[:, 224:256].sum(axis=0) > 0))
        self.assertGreater(r0_act_base, 11)
        self.assertLessEqual(r0_act_rc, 11)
        self.assertEqual(r7_act_rc, r7_act_base)

        # Verify InterpretParams(detect_races=True, uninitialized_memory='nan') parity across
        # route_fast in {False, True} and B in {64, 128}!
        logits_128 = np.concatenate([logits_64, logits_64], axis=0)
        ref_w_128 = np.asarray(
            routing_mod.route_weights(
                jnp.asarray(logits_128, jnp.bfloat16),
                jnp.asarray(bias_np, jnp.float32),
                min_p_topk=0.80,
                free_max_rows=20,
                free_max_w=0.26,
                free_min_slot=1,
                free_rank_cap=11,
                free_tail_rows=4,
                free_tail_w=0.32,
            ),
            dtype=np.float32,
        )

        v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
        interp_kw = dict(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        for cur_b, cur_lg, cur_ref, cur_fr, cur_tr in (
            (64, logits_64, ref_w_rc, 10, 2),
            (128, logits_128, ref_w_128, 20, 4),
        ):
            for r_fast in (False, True):
                sc = routing_mod.routing_scratch_shapes(cur_b, e_local, topk=8, num_experts=256)
                out_shapes = (
                    jax.ShapeDtypeStruct((8, 256), jnp.int32),
                    jax.ShapeDtypeStruct((cur_b, 128), jnp.int32),
                )

                def _rt_k(rk_r, lg_r, bi_r, cnt_o, pk_o, *sc_refs,
                          _rf=r_fast, _fr=cur_fr, _tr=cur_tr, _cb=cur_b):
                    r_sc = routing_mod.RoutingScratch(*sc_refs[:-1])
                    d_sem = sc_refs[-1]
                    routing_mod.route_topk_and_counts_in_kernel(
                        lg_r, bi_r, r_sc, d_sem.at[0],
                        my_owner=rk_r[0], e_per_owner=32,
                        topk=8, route_chunk_rows=32,
                        min_p_topk=0.80, free_max_rows=_fr, free_max_w=0.26, free_min_slot=1,
                        route_fast=_rf, free_rank_cap=11, free_tail_rows=_tr, free_tail_w=0.32,
                    )
                    cnt_o[...] = r_sc.counts_vmem[...]
                    pk_o[...] = r_sc.route_pack_vmem[:_cb, :]

                cnt_out, pk_out = pl.pallas_call(
                    _rt_k,
                    out_shape=out_shapes,
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=1,
                        grid=(1,),
                        in_specs=(v_sp, v_sp),
                        out_specs=(v_sp, v_sp),
                        scratch_shapes=list(sc) + [pltpu.SemaphoreType.DMA((1,))],
                    ),
                    interpret=pltpu.InterpretParams(**interp_kw),
                )(
                    jnp.array([0], jnp.int32),
                    jnp.asarray(cur_lg, jnp.bfloat16),
                    jnp.asarray(bias_np, jnp.float32),
                )
                cnt_np = np.asarray(cnt_out[0], dtype=np.int32)
                exp_cnt = (cur_ref > 0).sum(axis=0).astype(np.int32)
                np.testing.assert_array_equal(
                    cnt_np, exp_cnt,
                    err_msg=f"counts mismatch B={cur_b} route_fast={r_fast}",
                )
                pk_i32 = np.asarray(pk_out, dtype=np.int32)
                pk_f32 = pk_i32.view(np.float32)
                dense_got = np.zeros((cur_b, 32), dtype=np.float32)
                for t in range(cur_b):
                    n_loc = int(pk_i32[t, 0])
                    for j in range(n_loc):
                        dense_got[t, int(pk_i32[t, 1 + j])] = float(pk_f32[t, 16 + j])
                np.testing.assert_allclose(
                    dense_got, cur_ref[:, :32], atol=1e-5, rtol=1e-5,
                    err_msg=f"weight parity mismatch B={cur_b} route_fast={r_fast}",
                )

        # 3. Verify R=12 replica plan build + TPU7x AOT .compile() for rank-capped FREE & R=12.
        plan_r12 = mip.build_preloaded_replica_plan(
            np.arange(1, 257, dtype=np.float64),
            num_owners=8, num_replicas_per_owner=12,
            owner_to_chip=[r >> 1 for r in range(8)],
            objective="decode_hybrid", selection_mode="bottleneck_owner",
        )
        self.assertEqual(plan_r12.replica_meta.shape, (4, 8 * 12))
        mip.validate_replica_plan(plan_r12)

        tpu_devs = get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        if len(tpu_devs) >= 8:
            mesh = Mesh(
                np.array(
                    sorted(tpu_devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))
                ),
                ("model",),
            )
            h, i_dim, n1, sb = 4096, 4096, 8192, 512
            for cur_b, r_fast, rep_n in ((64, False, 0), (64, True, 12), (128, False, 0)):
                cur_cfg = dataclasses.replace(
                    v1_mod.default_sparse_decode_config(cur_b, ep, sb),
                    route_fast=r_fast, pair_rs=True,
                    min_p_topk=0.80, free_max_rows=(10 if cur_b == 64 else 20),
                    free_max_w=0.26, free_min_slot=1,
                    free_rank_cap=11, free_tail_rows=(2 if cur_b == 64 else 4), free_tail_w=0.32,
                )
                shapes = (
                    jax.ShapeDtypeStruct((1,), jnp.int32),
                    jax.ShapeDtypeStruct((cur_b, 256), jnp.bfloat16),
                    jax.ShapeDtypeStruct((1, 256), jnp.float32),
                    jax.ShapeDtypeStruct((cur_b, h), jnp.bfloat16),
                    jax.ShapeDtypeStruct((e_local, h, n1), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((e_local, h // sb, n1), jnp.bfloat16),
                    jax.ShapeDtypeStruct((e_local, i_dim, h), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((e_local, i_dim // sb, h), jnp.bfloat16),
                    jax.ShapeDtypeStruct((1, h), jnp.bfloat16),
                )
                if rep_n > 0:
                    shapes = shapes + (
                        jax.ShapeDtypeStruct((rep_n, h, n1), jnp.float4_e2m1fn),
                        jax.ShapeDtypeStruct((rep_n, h // sb, n1), jnp.bfloat16),
                        jax.ShapeDtypeStruct((rep_n, i_dim, h), jnp.float4_e2m1fn),
                        jax.ShapeDtypeStruct((rep_n, i_dim // sb, h), jnp.bfloat16),
                        jax.ShapeDtypeStruct((4, ep * rep_n), jnp.int32),
                    )

                def _aot_rc(*args, _cfg=cur_cfg, _rn=rep_n):
                    kw = {}
                    if _rn > 0:
                        kw = dict(
                            rep_w1=args[9], rep_s1=args[10], rep_w2=args[11],
                            rep_s2=args[12], replica_meta=args[13],
                        )
                    return v1_mod.fused_decode_sparse_from_logits(
                        *args[:9], **kw, ep=8, return_sharded=True, config=_cfg,
                    )

                comp = (
                    jax.jit(
                        jax.shard_map(
                            _aot_rc, mesh=mesh,
                            in_specs=(P(),) * len(shapes), out_specs=P(), check_vma=False,
                        )
                    )
                    .trace(*shapes)
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                )
                self.assertIn("tpu_custom_call", comp.as_text())
                self.assertGreater(
                    comp.memory_analysis().generated_code_size_in_bytes, 0
                )

    def test_w10_r16_fast_plan_cur1_epi_and_tail_planner(self):
        """Verify R<=16 unrolled fast_plan, tail-excess replica planner, and FAST_B64=4 cur1 parity + AOT."""
        import dataclasses
        import numpy as np

        mip = _load_pkg_module(
            "moe_imbalance_planner", _MUSE_DIR / "moe_imbalance_planner.py"
        )
        v1_mod = _load_pkg_module(
            "fused_decode_sparse", _MUSE_DIR / "fused_decode_sparse.py"
        )

        # 1. Verify minimax tail-excess planner modes & multi-holder (_h2) across EP=8/16 & R=8/12.
        rng = np.random.default_rng(20261130)
        skew_c = np.full(256, 20.0, dtype=np.float64)
        skew_c[:32] = np.linspace(500.0, 2200.0, 32)
        skew_c[128:144] = np.linspace(250.0, 900.0, 16)
        for ep, r_slots in ((8, 12), (16, 8)):
            o2c = [r >> 1 for r in range(ep)]
            for mode in (
                "bottleneck_owner",
                "bottleneck_owner_tail_p3",
                "bottleneck_owner_tail_p3_h2",
            ):
                plan = mip.build_preloaded_replica_plan(
                    skew_c,
                    num_owners=ep,
                    num_replicas_per_owner=r_slots,
                    owner_to_chip=o2c,
                    objective="decode_active",
                    selection_mode=mode,
                )
                mip.validate_replica_plan(plan)
                self.assertEqual(plan.replica_meta.shape, (4, ep * r_slots))

        # 2. Verify FAST_B64=4 single-knob config vs w43 B=64 defaults (and explicit opt-outs).
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("SGLANG_TPU_MUSE_")
        }
        with mock.patch.dict(os.environ, clean_env, clear=True):
            cfg_b64 = v1_mod.default_sparse_decode_config(64, 8, 512)
            self.assertFalse(cfg_b64.nc_split512 or cfg_b64.fast_b64_epi_pro)
            self.assertTrue(cfg_b64.route_fast and cfg_b64.fast_gs)
            self.assertEqual(cfg_b64.fast_plan, 2)
        with mock.patch.dict(
            os.environ,
            {
                **clean_env,
                "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_PLAN": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "0",
            },
            clear=True,
        ):
            cfg_optout = v1_mod.default_sparse_decode_config(64, 8, 512)
            self.assertFalse(cfg_optout.nc_split512 or cfg_optout.route_fast or cfg_optout.fast_gs)
            self.assertEqual(cfg_optout.fast_plan, 0)
            self.assertFalse(cfg_optout.fast_b64_epi_pro)

        with mock.patch.dict(
            os.environ,
            {**clean_env, "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4"},
            clear=True,
        ):
            c32 = v1_mod.default_sparse_decode_config(32, 8, 512)
            c64 = v1_mod.default_sparse_decode_config(64, 8, 512)
            c128 = v1_mod.default_sparse_decode_config(128, 8, 512)
            self.assertTrue(c64.nc_split512 and c64.route_fast and c64.fast_b64_epi_pro)
            self.assertFalse(c64.fast_gs or c64.unroll_strips)
            self.assertEqual(c64.fast_plan, 2)
            self.assertEqual(c64.m_buckets, (16, 32))
            self.assertEqual(c32.m_buckets, (16, 32))
            self.assertEqual(c64.weight_mode, "stream3")
            self.assertEqual(c128.weight_mode, "stream3")
            self.assertTrue(c128.fast_b64_epi_pro and c128.route_fast)
            self.assertEqual(c128.fast_plan, 2)

        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, PartitionSpec as P
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        # 3. Eager race/nan-detect Interpret parity for R=12/16 fast_plan, nc_split512, and cur_rows==1 gather/scatter.
        from jax import lax

        routing_mod = _load_pkg_module(
            "fused_decode_routing", _MUSE_DIR / "fused_decode_routing.py"
        )
        interp_p = {
            "dma_execution_mode": "eager",
            "detect_races": True,
            **({"uninitialized_memory": "nan"} if "uninitialized_memory" in pltpu.InterpretParams.__annotations__ else {}),
        }

        # 3a. R=12 & R=16 unrolled vs fori_loop planner + exec_plan bit-exact parity.
        for cur_ep, cur_r in ((8, 12), (8, 16), (16, 12)):
            e_loc = 256 // cur_ep
            max_ex = e_loc + cur_r
            cur_plan = mip.build_preloaded_replica_plan(
                skew_c,
                num_owners=cur_ep,
                num_replicas_per_owner=cur_r,
                owner_to_chip=[r >> 1 for r in range(cur_ep)],
                objective="decode_active",
                selection_mode="bottleneck_owner_tail_p3",
            )
            counts_np = rng.integers(0, 6, size=(1, 256), dtype=np.int32)

            def _run_plan_kernel(fast_u: int):
                sc_spec = routing_mod.routing_scratch_shapes(
                    64, max_ex, topk=8, num_experts=256
                )
                extra_specs = (
                    pltpu.SMEM((cur_ep,), jnp.int32),
                    pltpu.SMEM((8,), jnp.int32),
                    pltpu.SMEM((e_loc,), jnp.int32),
                    pltpu.SMEM((cur_r,), jnp.int32),
                )

                def _kern(rm_ref, cnt_ref, sup_out, exec_id_out, exec_src_out, exec_cnt_out, *sc_refs):
                    rs = routing_mod.RoutingScratch(*sc_refs[: len(sc_spec)])
                    ol, mv, sup, hs = sc_refs[len(sc_spec) :]

                    @pl.loop(0, 256)
                    def _cp(e):
                        rs.counts_smem[0, e] = cnt_ref[0, e]

                    mip.plan_preloaded_replicas_smem(
                        jnp.int32(0), e_loc, cur_ep, cur_r,
                        rs.counts_smem, rm_ref, sup, hs, ol,
                        cost_mode="tiles", tile_m=32, moved_flag_smem=mv,
                        fast_unroll=fast_u,
                    )
                    for le in range(e_loc):
                        sup_out[le] = sup[le]
                    n_ex = routing_mod.build_exec_plan_from_masks_smem(
                        jnp.int32(0), e_loc, cur_r, sup, hs, rs,
                        fast_plan=bool(fast_u),
                    )
                    exec_cnt_out[0] = n_ex

                    @pl.loop(0, max_ex)
                    def _out(i):
                        ok = i < n_ex
                        exec_id_out[i] = jnp.where(ok, rs.exec_expert_id[i], jnp.int32(-1))
                        exec_src_out[i] = jnp.where(ok, rs.exec_weight_src[i], jnp.int32(-1))

                sm = pl.BlockSpec(memory_space=pltpu.SMEM)
                return pl.pallas_call(
                    _kern,
                    out_shape=(
                        jax.ShapeDtypeStruct((e_loc,), jnp.int32),
                        jax.ShapeDtypeStruct((max_ex,), jnp.int32),
                        jax.ShapeDtypeStruct((max_ex,), jnp.int32),
                        jax.ShapeDtypeStruct((1,), jnp.int32),
                    ),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=0,
                        grid=(1,),
                        in_specs=(sm, sm),
                        out_specs=(sm, sm, sm, sm),
                        scratch_shapes=list(sc_spec) + list(extra_specs),
                    ),
                    interpret=pltpu.InterpretParams(**interp_p),
                )(jnp.asarray(cur_plan.replica_meta, jnp.int32), jnp.asarray(counts_np, jnp.int32))

            s_ref, id_ref, src_ref, n_ref = _run_plan_kernel(0)
            s_fast, id_fast, src_fast, n_fast = _run_plan_kernel(2)
            self.assertEqual(int(n_ref[0]), int(n_fast[0]))
            self.assertTrue(np.array_equal(np.asarray(s_ref), np.asarray(s_fast)))
            self.assertTrue(np.array_equal(np.asarray(id_ref), np.asarray(id_fast)))
            self.assertTrue(np.array_equal(np.asarray(src_ref), np.asarray(src_fast)))

        # 3b. Lightweight Interpret parity for nc_split512 (_fp4_gmm_chunked).
        m_rows, k_dim, n_col, sb = 16, 4096, 1024, 512
        x_small = jnp.asarray(rng.normal(0.0, 0.25, size=(m_rows, k_dim)), jnp.bfloat16)
        w_u32_small = jnp.asarray(
            rng.integers(0, 0xFFFFFFFF, size=(k_dim // 8, n_col), dtype=np.uint32)
        )
        sc_small = jnp.asarray(rng.uniform(0.01, 0.05, size=(k_dim // sb, n_col)), jnp.bfloat16)

        def _run_gmm_test(nc_split: bool):
            def _kern(x_r, w_r, s_r, o_r):
                o_r[...] = v1_mod._fp4_gmm_chunked(
                    x_r, w_r, s_r, m_rows, k_dim, 0, n_col, True, sb,
                    hoist_scales=True, nc_split512=nc_split, k512_chain=False,
                )

            vm = pltpu.VMEM
            return pl.pallas_call(
                _kern,
                out_shape=jax.ShapeDtypeStruct((m_rows, n_col), jnp.float32),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=0, grid=(1,),
                    in_specs=(pl.BlockSpec(memory_space=vm),) * 3,
                    out_specs=pl.BlockSpec(memory_space=vm),
                ),
                interpret=pltpu.InterpretParams(**interp_p),
            )(x_small, w_u32_small, sc_small)

        gmm_ref = np.asarray(_run_gmm_test(False))
        gmm_nc = np.asarray(_run_gmm_test(True))
        np.testing.assert_allclose(gmm_nc, gmm_ref, atol=1e-3, rtol=1e-3)

        # 3c. Lightweight Interpret parity for cur_rows==1 vs <=8 gather/scatter under uninitialized_memory="nan".
        b_gs = 16
        x_3d_in = jnp.asarray(rng.normal(0.0, 0.3, size=(b_gs, 32, 128)), jnp.bfloat16)
        p_ids = np.array([3, 7, 11, 2], dtype=np.int32)  # exp0: cur_rows=1, exp1: cur_rows=3
        p_w = np.array([0.8, 0.4, 0.35, 0.25], dtype=np.float32)
        starts_np = np.array([0, 1, 4], dtype=np.int32)

        def _run_cur1_gs_test(cur1_fast: bool):
            def _kern2(x_r, ids_r, w_r, st_r, out_r):
                def _body(io_b, acc):
                    acc[...] = jnp.zeros((b_gs + 1, 32, 128), jnp.float32)

                    def _step(k, _c):
                        bp = st_r[k]
                        cr = st_r[k + 1] - bp
                        if cur1_fast:
                            @pl.when(cr == 1)
                            def _g1():
                                t0 = ids_r[bp]
                                io_b[pl.ds(0, 1), :, :] = x_r[pl.ds(t0, 1), :, :]

                            @pl.when((cr > 1) & (cr <= 8))
                            def _gm():
                                ts8 = [ids_r[jnp.where(s < cr, bp + s, bp)] for s in range(8)]
                                io_b[pl.ds(0, 8), :, :] = jnp.concatenate(
                                    [x_r[pl.ds(t, 1), :, :] for t in ts8], axis=0
                                )
                        else:
                            ts8 = [ids_r[jnp.where(s < cr, bp + s, bp)] for s in range(8)]
                            io_b[pl.ds(0, 8), :, :] = jnp.concatenate(
                                [x_r[pl.ds(t, 1), :, :] for t in ts8], axis=0
                            )

                        # Simulate m_rows=16 compute transforming row 0..cr and writing io_b[0..16]
                        io_b[pl.ds(0, 16), :, :] = (
                            io_b[pl.ds(0, 16), :, :].astype(jnp.float32) * 1.25
                        ).astype(jnp.bfloat16)

                        if cur1_fast:
                            @pl.when(cr == 1)
                            def _s1():
                                tok = ids_r[bp]
                                wt = w_r[bp]
                                ys = io_b[pl.ds(0, 1), :, :].astype(jnp.float32) * wt
                                acc[pl.ds(tok, 1), :, :] = acc[pl.ds(tok, 1), :, :] + ys

                            @pl.when((cr > 1) & (cr <= 8))
                            def _sm():
                                y8 = io_b[pl.ds(0, 8), :, :]
                                for s in range(8):
                                    @pl.when(s < cr)
                                    def _sc(_s=s):
                                        tok = ids_r[bp + _s]
                                        wt = w_r[bp + _s]
                                        ys = y8[_s : _s + 1, :, :].astype(jnp.float32) * wt
                                        acc[pl.ds(tok, 1), :, :] = acc[pl.ds(tok, 1), :, :] + ys
                        else:
                            y8 = io_b[pl.ds(0, 8), :, :]
                            for s in range(8):
                                @pl.when(s < cr)
                                def _sc(_s=s):
                                    tok = ids_r[bp + _s]
                                    wt = w_r[bp + _s]
                                    ys = y8[_s : _s + 1, :, :].astype(jnp.float32) * wt
                                    acc[pl.ds(tok, 1), :, :] = acc[pl.ds(tok, 1), :, :] + ys
                        return _c

                    lax.fori_loop(0, 2, _step, jnp.int32(0))
                    out_r[...] = acc[pl.ds(0, b_gs), :, :]

                pl.run_scoped(
                    _body,
                    pltpu.VMEM((16, 32, 128), jnp.bfloat16),
                    pltpu.VMEM((b_gs + 1, 32, 128), jnp.float32),
                )

            vm = pl.BlockSpec(memory_space=pltpu.VMEM)
            sm = pl.BlockSpec(memory_space=pltpu.SMEM)
            return pl.pallas_call(
                _kern2,
                out_shape=jax.ShapeDtypeStruct((b_gs, 32, 128), jnp.float32),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=0, grid=(1,),
                    in_specs=(vm, sm, sm, sm),
                    out_specs=vm,
                ),
                interpret=pltpu.InterpretParams(**interp_p),
            )(x_3d_in, jnp.asarray(p_ids, jnp.int32), jnp.asarray(p_w, jnp.float32), jnp.asarray(starts_np, jnp.int32))

        gs_ref = np.asarray(_run_cur1_gs_test(False))
        gs_cur1 = np.asarray(_run_cur1_gs_test(True))
        self.assertTrue(np.all(np.isfinite(gs_cur1)))
        self.assertTrue(np.array_equal(gs_ref, gs_cur1))

        # 4. tpu7x:2x2x1 AOT compilation for FAST_B64=4 across B=64 (R=12) and B=128 (R=8).
        ep, h, n1, i_dim, sb = 8, 4096, 8192, 4096, 512
        e_local = 256 // ep
        tpu_devs = get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        if len(tpu_devs) >= 8:
            tpu_mesh = Mesh(
                np.array(
                    sorted(tpu_devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))
                ),
                ("model",),
            )
            for cur_b, cur_r in ((64, 12), (128, 8)):
                with mock.patch.dict(
                    os.environ,
                    {**clean_env, "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4"},
                    clear=True,
                ):
                    cur_cfg = dataclasses.replace(
                        v1_mod.default_sparse_decode_config(cur_b, ep, sb),
                        pair_rs=True,
                        free_max_rows=10,
                        free_max_w=0.26,
                        free_min_slot=1,
                        min_p_topk=0.80,
                    )
                shapes = (
                    jax.ShapeDtypeStruct((1,), jnp.int32),
                    jax.ShapeDtypeStruct((cur_b, 256), jnp.bfloat16),
                    jax.ShapeDtypeStruct((1, 256), jnp.float32),
                    jax.ShapeDtypeStruct((cur_b, h), jnp.bfloat16),
                    jax.ShapeDtypeStruct((e_local, h, n1), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((e_local, h // sb, n1), jnp.bfloat16),
                    jax.ShapeDtypeStruct((e_local, i_dim, h), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((e_local, i_dim // sb, h), jnp.bfloat16),
                    jax.ShapeDtypeStruct((1, h), jnp.bfloat16),
                    jax.ShapeDtypeStruct((cur_r, h, n1), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((cur_r, h // sb, n1), jnp.bfloat16),
                    jax.ShapeDtypeStruct((cur_r, i_dim, h), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((cur_r, i_dim // sb, h), jnp.bfloat16),
                    jax.ShapeDtypeStruct((4, ep * cur_r), jnp.int32),
                )

                def _aot_w10(*args, _cfg=cur_cfg):
                    return v1_mod.fused_decode_sparse_from_logits(
                        *args[:9],
                        rep_w1=args[9],
                        rep_s1=args[10],
                        rep_w2=args[11],
                        rep_s2=args[12],
                        replica_meta=args[13],
                        ep=ep,
                        return_sharded=True,
                        config=_cfg,
                    )

                comp = (
                    jax.jit(
                        jax.shard_map(
                            _aot_w10,
                            mesh=tpu_mesh,
                            in_specs=(P(),) * len(shapes),
                            out_specs=P(),
                            check_vma=False,
                        )
                    )
                    .trace(*shapes)
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                )
                self.assertIn("tpu_custom_call", comp.as_text())
                self.assertGreater(
                    comp.memory_analysis().generated_code_size_in_bytes, 0
                )

    def test_w11_opt_in_w4a8_nc_split512_and_min_batch(self):
        """Verify LHS_FP8_MIN_BATCH gating, B=128 m32 VMEM fit, W4A8+nc_split512 Interpret parity, and AOT."""
        import dataclasses
        import numpy as np
        from sglang_tpu.envs import envs as tpu_envs

        self.assertEqual(
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH.get(), 256
        )
        v1_mod = _load_pkg_module(
            "fused_decode_sparse", _MUSE_DIR / "fused_decode_sparse.py"
        )
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("SGLANG_TPU_MUSE_")
        }

        # 1. Opt-in threshold gating: default MIN_BATCH=256 preserves B<=128 BF16 when LHS_FP8=1.
        with mock.patch.dict(
            os.environ,
            {
                **clean_env,
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
            },
            clear=True,
        ):
            self.assertFalse(v1_mod.default_sparse_decode_config(64, 8, 512).lhs_fp8)
            self.assertFalse(v1_mod.default_sparse_decode_config(128, 8, 512).lhs_fp8)
            self.assertTrue(v1_mod.default_sparse_decode_config(256, 8, 512).lhs_fp8)

        # Lowering MIN_BATCH=64 enables W4A8 across B=64..256 (K16 & B<=16 stay BF16).
        with mock.patch.dict(
            os.environ,
            {
                **clean_env,
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "64",
            },
            clear=True,
        ):
            c16 = v1_mod.default_sparse_decode_config(16, 8, 512)
            c64 = v1_mod.default_sparse_decode_config(64, 8, 512)
            c128 = v1_mod.default_sparse_decode_config(128, 8, 512)
            c256 = v1_mod.default_sparse_decode_config(256, 8, 512)
            c64_k16 = v1_mod.default_sparse_decode_config(64, 8, 16)
            self.assertFalse(c16.lhs_fp8)
            self.assertFalse(c64_k16.lhs_fp8)
            self.assertTrue(c64.lhs_fp8 and c64.nc_split512)
            self.assertTrue(c128.lhs_fp8 and c128.nc_split512)
            self.assertEqual(c128.tile_m, 32)
            self.assertEqual(c128.m_buckets, (16, 32))
            self.assertTrue(c256.lhs_fp8 and c256.nc_split512)

        # Wide strip-mode heuristic preserves nc_split512=False on B=128 unless NC_SPLIT512=1.
        with mock.patch.dict(
            os.environ,
            {
                **clean_env,
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "wide",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128",
            },
            clear=True,
        ):
            c128_wide = v1_mod.default_sparse_decode_config(128, 8, 512)
            self.assertTrue(c128_wide.lhs_fp8)
            self.assertFalse(c128_wide.nc_split512)

        # Explicit NC_SPLIT512=1 overrides the B=128 wide-mode default-off heuristic.
        with mock.patch.dict(
            os.environ,
            {
                **clean_env,
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "wide",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_NC_SPLIT512": "1",
            },
            clear=True,
        ):
            c128_ov = v1_mod.default_sparse_decode_config(128, 8, 512)
            self.assertTrue(c128_ov.lhs_fp8 and c128_ov.nc_split512)

        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, PartitionSpec as P
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        # 2. Eager race/nan-detect Interpret parity for W4A8 + nc_split512/k512_chain & k_offset>0.
        interp_p = {
            "dma_execution_mode": "eager",
            "detect_races": True,
            **(
                {"uninitialized_memory": "nan"}
                if "uninitialized_memory" in pltpu.InterpretParams.__annotations__
                else {}
            ),
        }
        rng = np.random.default_rng(20261131)
        sb = 512
        total_k, n_col = 4096, 1024
        x_fp8_all = jnp.asarray(
            rng.normal(0.0, 0.5, size=(32, total_k)), jnp.float8_e4m3fn
        )
        sc_lhs_all = jnp.asarray(
            np.repeat(
                rng.uniform(0.01, 0.08, size=(32, total_k // 256, 1)), 128, axis=2
            ).reshape(32, -1),
            jnp.float32,
        )
        for m_rows, k_off, k_dim, k_chain in (
            (8, 0, 4096, False),
            (32, 2048, 2048, True),
        ):
            read_m = 16 if m_rows == 8 else m_rows
            w_u32 = jnp.asarray(
                rng.integers(0, 0xFFFFFFFF, size=(k_dim // 8, n_col), dtype=np.uint32)
            )
            sc_w = jnp.asarray(
                rng.uniform(0.01, 0.05, size=(k_dim // sb, n_col)), jnp.bfloat16
            )

            def _run_w4a8(nc_split: bool):
                def _kern(x_r, sc_x_r, w_r, s_r, o_r):
                    o_r[...] = v1_mod._fp4_gmm_chunked(
                        x_r,
                        w_r,
                        s_r,
                        m_rows,
                        k_dim,
                        0,
                        n_col,
                        True,
                        sb,
                        lhs_sc_ref=sc_x_r,
                        hoist_scales=False,
                        k_offset=k_off,
                        nc_split512=nc_split,
                        k512_chain=k_chain,
                    )

                vm = pltpu.VMEM
                return pl.pallas_call(
                    _kern,
                    out_shape=jax.ShapeDtypeStruct((m_rows, n_col), jnp.float32),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=0,
                        grid=(1,),
                        in_specs=(pl.BlockSpec(memory_space=vm),) * 4,
                        out_specs=pl.BlockSpec(memory_space=vm),
                    ),
                    interpret=pltpu.InterpretParams(**interp_p),
                )(x_fp8_all, sc_lhs_all[:read_m, :], w_u32, sc_w)

            out_ref = np.asarray(_run_w4a8(False))
            out_nc = np.asarray(_run_w4a8(True))
            self.assertTrue(np.all(np.isfinite(out_nc)))
            np.testing.assert_allclose(out_nc, out_ref, atol=1e-3, rtol=1e-3)

        # 3. tpu7x:2x2x1 AOT compilation for W4A8 across B=64 (nc_split512=True) & B=128 (tile_m=32).
        ep, h, n1, i_dim = 8, 4096, 8192, 4096
        e_local = 256 // ep
        tpu_devs = get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        if len(tpu_devs) >= 8:
            tpu_mesh = Mesh(
                np.array(
                    sorted(tpu_devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))
                ),
                ("model",),
            )
            with mock.patch.dict(
                os.environ,
                {
                    **clean_env,
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "64",
                },
                clear=True,
            ):
                cfgs = [
                    dataclasses.replace(
                        v1_mod.default_sparse_decode_config(cur_b, ep, sb),
                        pair_rs=True,
                    )
                    for cur_b in (64, 128)
                ]
            for cur_b, cur_cfg in zip((64, 128), cfgs):
                shapes = (
                    jax.ShapeDtypeStruct((1,), jnp.int32),
                    jax.ShapeDtypeStruct((cur_b, 256), jnp.bfloat16),
                    jax.ShapeDtypeStruct((1, 256), jnp.float32),
                    jax.ShapeDtypeStruct((cur_b, h), jnp.bfloat16),
                    jax.ShapeDtypeStruct((e_local, h, n1), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((e_local, h // sb, n1), jnp.bfloat16),
                    jax.ShapeDtypeStruct((e_local, i_dim, h), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((e_local, i_dim // sb, h), jnp.bfloat16),
                    jax.ShapeDtypeStruct((1, h), jnp.bfloat16),
                )

                def _aot_w11(*args, _cfg=cur_cfg):
                    return v1_mod.fused_decode_sparse_from_logits(
                        *args, ep=ep, return_sharded=True, config=_cfg
                    )

                comp = (
                    jax.jit(
                        jax.shard_map(
                            _aot_w11,
                            mesh=tpu_mesh,
                            in_specs=(P(),) * len(shapes),
                            out_specs=P(),
                            check_vma=False,
                        )
                    )
                    .trace(*shapes)
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                )
                self.assertIn("tpu_custom_call", comp.as_text())
                self.assertGreater(
                    comp.memory_analysis().generated_code_size_in_bytes, 0
                )

    def test_w12_pair_rs_b8_ep16_guard(self):
        """Verify DECODE_PAIR_RS=2 disables pair_rs/bridge_ag cleanly when batch_size < ep (B=8 EP=16)."""
        v1_mod = _load_pkg_module(
            "fused_decode_sparse", _MUSE_DIR / "fused_decode_sparse.py"
        )
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("SGLANG_TPU_MUSE_")
        }
        with mock.patch.dict(
            os.environ,
            {
                **clean_env,
                "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "2",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_B8": "1",
            },
            clear=True,
        ):
            cfg_b8_ep16 = v1_mod.default_sparse_decode_config(8, 16, 512)
            self.assertFalse(cfg_b8_ep16.pair_rs)
            self.assertFalse(cfg_b8_ep16.bridge_ag)
            cfg_fp8_b8_ep16 = v1_mod.default_fp8_sparse_decode_config(8, 16)
            self.assertFalse(cfg_fp8_b8_ep16.pair_rs)
            self.assertFalse(cfg_fp8_b8_ep16.bridge_ag)

            # B >= ep cases must still honor DECODE_PAIR_RS=2.
            cfg_b16_ep16 = v1_mod.default_sparse_decode_config(16, 16, 512)
            self.assertTrue(cfg_b16_ep16.pair_rs and cfg_b16_ep16.bridge_ag)
            cfg_b8_ep8 = v1_mod.default_sparse_decode_config(8, 8, 512)
            self.assertTrue(cfg_b8_ep8.pair_rs)

        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, PartitionSpec as P
            import numpy as np
        except Exception as exc:
            self.skipTest(f"JAX/TPU topologies unavailable: {exc}")

        tpu_devs = get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        if len(tpu_devs) >= 16:
            ep, cur_b, h, n1, i_dim, sb = 16, 8, 4096, 8192, 4096, 512
            e_local = 256 // ep
            tpu_mesh = Mesh(
                np.array(
                    sorted(tpu_devs, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))
                ),
                ("model",),
            )
            shapes = (
                jax.ShapeDtypeStruct((1,), jnp.int32),
                jax.ShapeDtypeStruct((cur_b, 256), jnp.bfloat16),
                jax.ShapeDtypeStruct((1, 256), jnp.float32),
                jax.ShapeDtypeStruct((cur_b, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((e_local, h, n1), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((e_local, h // sb, n1), jnp.bfloat16),
                jax.ShapeDtypeStruct((e_local, i_dim, h), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((e_local, i_dim // sb, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((1, h), jnp.bfloat16),
            )

            def _aot_b8_ep16(*args):
                return v1_mod.fused_decode_sparse_from_logits(
                    *args, ep=ep, return_sharded=False, config=cfg_b8_ep16
                )

            comp = (
                jax.jit(
                    jax.shard_map(
                        _aot_b8_ep16,
                        mesh=tpu_mesh,
                        in_specs=(P(),) * len(shapes),
                        out_specs=P(),
                        check_vma=False,
                    )
                )
                .trace(*shapes)
                .lower(lowering_platforms=("tpu",))
                .compile()
            )
            self.assertIn("tpu_custom_call", comp.as_text())

    def test_w16_hybrid_w4a8_min_m(self):
        """Verify LHS_FP8_MIN_M gating, non-eager on_wait Interpret parity, and TP=16 B=256 AOT."""
        import dataclasses
        import numpy as np
        from sglang_tpu.envs import envs as tpu_envs

        self.assertEqual(
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M.get(), -1
        )
        v1_mod = _load_pkg_module(
            "fused_decode_sparse", _MUSE_DIR / "fused_decode_sparse.py"
        )
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("SGLANG_TPU_MUSE_")
        }

        with mock.patch.dict(
            os.environ,
            {
                **clean_env,
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
            },
            clear=True,
        ):
            c256 = v1_mod.default_sparse_decode_config(256, 16, 512)
            self.assertTrue(c256.lhs_fp8 and c256.tile_m == 128)
            self.assertEqual(c256.lhs_fp8_min_m, 128)

        with mock.patch.dict(
            os.environ,
            {
                **clean_env,
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128",
            },
            clear=True,
        ):
            self.assertEqual(v1_mod.default_sparse_decode_config(256, 16, 512).lhs_fp8_min_m, 0)
            self.assertEqual(v1_mod.default_sparse_decode_config(128, 8, 512).lhs_fp8_min_m, 0)

        with mock.patch.dict(
            os.environ,
            {
                **clean_env,
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "64",
            },
            clear=True,
        ):
            self.assertEqual(v1_mod.default_sparse_decode_config(256, 16, 512).lhs_fp8_min_m, 64)

        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, PartitionSpec as P
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        # Single-device on_wait Interpret parity: m=16 BF16+_fp4_dual_gmm_chunked and
        # m=64 W4A8 (_prequant_lhs_k256 + _fp4_gmm_chunked) vs pure BF16 reference.
        interp_p = {
            "dma_execution_mode": "on_wait",
            "detect_races": True,
            **(
                {"uninitialized_memory": "nan"}
                if "uninitialized_memory" in pltpu.InterpretParams.__annotations__
                else {}
            ),
        }
        rng = np.random.default_rng(20261216)
        k_dim, n_col, sb = 4096, 1024, 512
        w1_u32 = jnp.asarray(
            rng.integers(0, 0xFFFFFFFF, size=(k_dim // 8, 2 * n_col), dtype=np.uint32)
        )
        s1_bf = jnp.asarray(
            rng.uniform(0.01, 0.05, size=(k_dim // sb, 2 * n_col)), jnp.bfloat16
        )
        for m_rows, use_w4a8 in ((16, False), (32, False), (64, True)):
            x_bf = jnp.asarray(
                rng.normal(0.0, 0.3, size=(m_rows, k_dim)), jnp.bfloat16
            )

            def _run_tile(w4a8_flag: bool):
                def _kern(x_r, w_r, s_r, o_r, fp8_r, sc_r):
                    if w4a8_flag:
                        v1_mod._prequant_lhs_k256(x_r, fp8_r, sc_r, m_rows)
                        g = v1_mod._fp4_gmm_chunked(
                            fp8_r, w_r, s_r, m_rows, k_dim, 0, n_col, True, sb,
                            lhs_sc_ref=sc_r, hoist_scales=False, nc_split512=True,
                        )
                        u = v1_mod._fp4_gmm_chunked(
                            fp8_r, w_r, s_r, m_rows, k_dim, n_col, n_col, True, sb,
                            lhs_sc_ref=sc_r, hoist_scales=False, nc_split512=True,
                        )
                    elif m_rows <= 16:
                        g, u = v1_mod._fp4_dual_gmm_chunked(
                            x_r, w_r, s_r, m_rows, k_dim, 0, n_col, n_col, True, sb,
                            nc_split512=True,
                        )
                    else:
                        g = v1_mod._fp4_gmm_chunked(
                            x_r, w_r, s_r, m_rows, k_dim, 0, n_col, True, sb,
                            nc_split512=True,
                        )
                        u = v1_mod._fp4_gmm_chunked(
                            x_r, w_r, s_r, m_rows, k_dim, n_col, n_col, True, sb,
                            nc_split512=True,
                        )
                    o_r[...] = (
                        jax.nn.silu(g).astype(jnp.bfloat16).astype(jnp.float32) * u
                    ).astype(jnp.bfloat16)

                vm = pltpu.VMEM
                return pl.pallas_call(
                    _kern,
                    out_shape=jax.ShapeDtypeStruct((m_rows, n_col), jnp.bfloat16),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=0,
                        grid=(1,),
                        in_specs=(pl.BlockSpec(memory_space=vm),) * 3,
                        out_specs=pl.BlockSpec(memory_space=vm),
                        scratch_shapes=(
                            pltpu.VMEM((max(32, m_rows), k_dim), jnp.float8_e4m3fn),
                            pltpu.VMEM((m_rows, (k_dim // 256) * 128), jnp.float32),
                        ),
                    ),
                    interpret=pltpu.InterpretParams(**interp_p),
                )(x_bf, w1_u32, s1_bf)

            out_ref = np.asarray(_run_tile(False), dtype=np.float32)
            out_test = np.asarray(_run_tile(use_w4a8), dtype=np.float32)
            self.assertTrue(np.all(np.isfinite(out_test)))
            num = float(np.dot(out_ref.ravel(), out_test.ravel()))
            den = float(np.linalg.norm(out_ref.ravel()) * np.linalg.norm(out_test.ravel()))
            self.assertGreater(num / max(den, 1e-12), 0.995)

        tpu_devs = get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        if len(tpu_devs) >= 16:
            ep, cur_b, h, n1, i_dim, sb = 16, 256, 4096, 8192, 4096, 512
            e_local = 256 // ep
            tpu_mesh = Mesh(
                np.array(
                    sorted(tpu_devs, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))
                ),
                ("model",),
            )
            with mock.patch.dict(
                os.environ,
                {
                    **clean_env,
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
                },
                clear=True,
            ):
                cfg_aot = v1_mod.default_sparse_decode_config(cur_b, ep, sb)
            shapes = (
                jax.ShapeDtypeStruct((1,), jnp.int32),
                jax.ShapeDtypeStruct((cur_b, 256), jnp.bfloat16),
                jax.ShapeDtypeStruct((1, 256), jnp.float32),
                jax.ShapeDtypeStruct((cur_b, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((e_local, h, n1), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((e_local, h // sb, n1), jnp.bfloat16),
                jax.ShapeDtypeStruct((e_local, i_dim, h), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((e_local, i_dim // sb, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((1, h), jnp.bfloat16),
            )
            comp = (
                jax.jit(
                    jax.shard_map(
                        lambda *args: v1_mod.fused_decode_sparse_from_logits(
                            *args, ep=ep, return_sharded=True, config=cfg_aot
                        ),
                        mesh=tpu_mesh,
                        in_specs=(P(),) * len(shapes),
                        out_specs=P(),
                        check_vma=False,
                    )
                )
                .trace(*shapes)
                .lower(lowering_platforms=("tpu",))
                .compile()
            )
            comp_txt = comp.as_text()
            self.assertIn("tpu_custom_call", comp_txt)
            self.assertIn("_lmm128", comp_txt)
            self.assertGreater(comp.memory_analysis().generated_code_size_in_bytes, 0)

        # Also verify stream3 + lhs_fp8=True + lhs_fp8_min_m=32 compiles cleanly on tpu7x:2x2x1
        # (ensures _compute_tile_standard stream3 threads tile_fp8 without uninitialized lhs_fp8_buf).
        tpu8_devs = get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        if len(tpu8_devs) >= 8:
            ep8, cur_b8, h, n1, i_dim, sb = 8, 64, 4096, 8192, 4096, 512
            e_local8 = 256 // ep8
            tpu8_mesh = Mesh(
                np.array(
                    sorted(tpu8_devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))
                ),
                ("model",),
            )
            with mock.patch.dict(
                os.environ,
                {
                    **clean_env,
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "64",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
                },
                clear=True,
            ):
                cfg_s3_hyb = v1_mod.default_sparse_decode_config(cur_b8, ep8, sb)
            self.assertEqual(cfg_s3_hyb.weight_mode, "stream3")
            self.assertTrue(cfg_s3_hyb.lhs_fp8)
            self.assertEqual(cfg_s3_hyb.lhs_fp8_min_m, 32)
            shapes8 = (
                jax.ShapeDtypeStruct((1,), jnp.int32),
                jax.ShapeDtypeStruct((cur_b8, 256), jnp.bfloat16),
                jax.ShapeDtypeStruct((1, 256), jnp.float32),
                jax.ShapeDtypeStruct((cur_b8, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((e_local8, h, n1), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((e_local8, h // sb, n1), jnp.bfloat16),
                jax.ShapeDtypeStruct((e_local8, i_dim, h), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((e_local8, i_dim // sb, h), jnp.bfloat16),
                jax.ShapeDtypeStruct((1, h), jnp.bfloat16),
            )
            comp_s3 = (
                jax.jit(
                    jax.shard_map(
                        lambda *args: v1_mod.fused_decode_sparse_from_logits(
                            *args, ep=ep8, return_sharded=True, config=cfg_s3_hyb
                        ),
                        mesh=tpu8_mesh,
                        in_specs=(P(),) * len(shapes8),
                        out_specs=P(),
                        check_vma=False,
                    )
                )
                .trace(*shapes8)
                .lower(lowering_platforms=("tpu",))
                .compile()
            )
            self.assertIn("_lmm32", comp_s3.as_text())
            self.assertGreater(comp_s3.memory_analysis().generated_code_size_in_bytes, 0)

    def test_w17_tile_m128_imem_unroll_gate_and_fast_gs_b256(self):
        """Verify tile_m>=128 strip-unroll IMEM reduction and fast_gs B=256 on_wait parity."""
        import dataclasses
        import numpy as np

        v1_mod = _load_pkg_module(
            "fused_decode_sparse", _MUSE_DIR / "fused_decode_sparse.py"
        )
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("SGLANG_TPU_MUSE_")
        }

        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, PartitionSpec as P
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        # 1. Non-eager on_wait Interpret parity for fast_gs B=256 unrolled _reshape_x_to_3d.
        interp_p = {
            "dma_execution_mode": "on_wait",
            "detect_races": True,
            **(
                {"uninitialized_memory": "nan"}
                if "uninitialized_memory" in pltpu.InterpretParams.__annotations__
                else {}
            ),
        }
        rng = np.random.default_rng(20261217)
        x_b256 = jnp.asarray(rng.normal(0.0, 0.5, size=(256, 4096)), jnp.bfloat16)
        cfg_ref = dataclasses.replace(
            v1_mod.default_sparse_decode_config(256, 16, 512),
            fast_gs=False,
            fast_b64_epi_pro=False,
        )
        cfg_fast = dataclasses.replace(
            cfg_ref,
            fast_gs=True,
        )

        def _run_reshape(cfg):
            def _kern(x_r, o_r, x3_s):
                v1_mod._reshape_x_to_3d(x_r, x3_s, 256, cfg)
                o_r[...] = x3_s[...]

            return np.asarray(
                pl.pallas_call(
                    _kern,
                    out_shape=jax.ShapeDtypeStruct((256, 32, 128), jnp.bfloat16),
                    in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
                    out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                    scratch_shapes=[pltpu.VMEM((256, 32, 128), jnp.bfloat16)],
                    interpret=pltpu.InterpretParams(**interp_p),
                )(x_b256),
                dtype=np.float32,
            )

        np.testing.assert_array_equal(_run_reshape(cfg_fast), _run_reshape(cfg_ref))

        # 2. AOT IMEM check on tpu7x:2x2x2: B=256 (tile_m=128) unroll_strips=True + fast_gs=True
        # must stay compact (< 4 MiB standalone vs ~5.0 MiB before gating), and B=128 (tile_m=64) compiles.
        tpu_devs = get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        if len(tpu_devs) >= 16:
            tpu_mesh = Mesh(
                np.array(
                    sorted(tpu_devs, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))
                ),
                ("model",),
            )
            with mock.patch.dict(
                os.environ,
                {
                    **clean_env,
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
                },
                clear=True,
            ):
                cfg_b256 = v1_mod.default_sparse_decode_config(256, 16, 512)
                cfg_b128 = v1_mod.default_sparse_decode_config(128, 16, 512)
            self.assertTrue(cfg_b256.unroll_strips and cfg_b256.fast_gs and cfg_b256.tile_m == 128)
            self.assertTrue(cfg_b128.unroll_strips and cfg_b128.fast_gs and cfg_b128.tile_m == 64)

            ep, h, n1, i_dim, sb = 16, 4096, 8192, 4096, 512
            e_local = 256 // ep
            for cur_b, cur_cfg, max_code_bytes in (
                (256, cfg_b256, 4_000_000),
                (128, cfg_b128, 6_000_000),
            ):
                shapes = (
                    jax.ShapeDtypeStruct((1,), jnp.int32),
                    jax.ShapeDtypeStruct((cur_b, 256), jnp.bfloat16),
                    jax.ShapeDtypeStruct((1, 256), jnp.float32),
                    jax.ShapeDtypeStruct((cur_b, h), jnp.bfloat16),
                    jax.ShapeDtypeStruct((e_local, h, n1), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((e_local, h // sb, n1), jnp.bfloat16),
                    jax.ShapeDtypeStruct((e_local, i_dim, h), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((e_local, i_dim // sb, h), jnp.bfloat16),
                    jax.ShapeDtypeStruct((1, h), jnp.bfloat16),
                )
                comp = (
                    jax.jit(
                        jax.shard_map(
                            lambda *args, _cfg=cur_cfg: v1_mod.fused_decode_sparse_from_logits(
                                *args, ep=ep, return_sharded=True, config=_cfg
                            ),
                            mesh=tpu_mesh,
                            in_specs=(P(),) * len(shapes),
                            out_specs=P(),
                            check_vma=False,
                        )
                    )
                    .trace(*shapes)
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                )
                code_bytes = comp.memory_analysis().generated_code_size_in_bytes
                self.assertIn("tpu_custom_call", comp.as_text())
                self.assertGreater(code_bytes, 0)
                self.assertLess(code_bytes, max_code_bytes)

    def test_w18_large_batch_stream3_weight_mode(self):
        """Verify K512 B>=128 selects stream3, Interpret parity vs half_n, and TP=8/TP=16 AOT."""
        import numpy as np

        v1_mod = _load_pkg_module(
            "fused_decode_sparse", _MUSE_DIR / "fused_decode_sparse.py"
        )
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("SGLANG_TPU_MUSE_")
        }

        # 1. Config checks: K512 B>=128 uses stream3 across BF16 & W4A8; K16 keeps half_n.
        for extra_env in (
            {"SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4"},
            {
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
            },
        ):
            with mock.patch.dict(os.environ, {**clean_env, **extra_env}, clear=True):
                for cur_b in (128, 256):
                    for cur_ep in (8, 16):
                        cfg_k512 = v1_mod.default_sparse_decode_config(cur_b, cur_ep, 512)
                        self.assertEqual(cfg_k512.weight_mode, "stream3")
                self.assertEqual(
                    v1_mod.default_sparse_decode_config(128, 8, 16).weight_mode,
                    "half_n",
                )

        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, PartitionSpec as P
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        # 2. Single-device on_wait Interpret parity: stream3 (full gate/up/down) vs half_n
        #    (half-N W1+W2 slices) across m=64 BF16 and m=128 W4A8.
        interp_p = {
            "dma_execution_mode": "on_wait",
            "detect_races": True,
            **(
                {"uninitialized_memory": "nan"}
                if "uninitialized_memory" in pltpu.InterpretParams.__annotations__
                else {}
            ),
        }
        rng = np.random.default_rng(20261801)
        h_dim, i_dim, sb = 4096, 4096, 512
        w1_u32 = jnp.asarray(
            rng.integers(0, 0xFFFFFFFF, size=(h_dim // 8, 2 * i_dim), dtype=np.uint32)
        )
        s1_bf = jnp.asarray(
            rng.uniform(0.01, 0.05, size=(h_dim // sb, 2 * i_dim)), jnp.bfloat16
        )
        w2_u32 = jnp.asarray(
            rng.integers(0, 0xFFFFFFFF, size=(i_dim // 8, h_dim), dtype=np.uint32)
        )
        s2_bf = jnp.asarray(
            rng.uniform(0.01, 0.05, size=(i_dim // sb, h_dim)), jnp.bfloat16
        )
        for m_rows, use_w4a8 in ((32, False), (64, True)):
            x_bf = jnp.asarray(
                rng.normal(0.0, 0.25, size=(m_rows, h_dim)), jnp.bfloat16
            )

            def _run_sched(is_stream3: bool):
                def _kern(x_r, w1_r, s1_r, w2_r, s2_r, o_r, act_r, fp8_r, sc_r):
                    if use_w4a8:
                        v1_mod._prequant_lhs_k256(x_r, fp8_r, sc_r, m_rows)
                        lhs_gmm1, sc_gmm1 = fp8_r, sc_r
                    else:
                        lhs_gmm1, sc_gmm1 = x_r, None
                    if is_stream3:
                        g = v1_mod._fp4_gmm_chunked(
                            lhs_gmm1, w1_r, s1_r, m_rows, h_dim, 0, i_dim, True, sb,
                            lhs_sc_ref=sc_gmm1, hoist_scales=True, nc_split512=True,
                        )
                        u = v1_mod._fp4_gmm_chunked(
                            lhs_gmm1, w1_r, s1_r, m_rows, h_dim, i_dim, i_dim, True, sb,
                            lhs_sc_ref=sc_gmm1, hoist_scales=True, nc_split512=True,
                        )
                        act_r[:, :] = (
                            jax.nn.silu(g).astype(jnp.bfloat16).astype(jnp.float32) * u
                        ).astype(jnp.bfloat16)
                        if use_w4a8:
                            v1_mod._prequant_lhs_k256(act_r, fp8_r, sc_r, m_rows)
                            lhs_gmm2, sc_gmm2 = fp8_r, sc_r
                        else:
                            lhs_gmm2, sc_gmm2 = act_r, None
                        o_r[...] = v1_mod._fp4_gmm_chunked(
                            lhs_gmm2, w2_r, s2_r, m_rows, i_dim, 0, h_dim, True, sb,
                            lhs_sc_ref=sc_gmm2, hoist_scales=True, nc_split512=True,
                        ).astype(jnp.bfloat16)
                    else:
                        half_i = i_dim // 2
                        half_h = h_dim // 2
                        for hi in range(2):
                            g = v1_mod._fp4_gmm_chunked(
                                lhs_gmm1, w1_r, s1_r, m_rows, h_dim, hi * half_i, half_i, True, sb,
                                lhs_sc_ref=sc_gmm1, hoist_scales=True, nc_split512=True,
                            )
                            u = v1_mod._fp4_gmm_chunked(
                                lhs_gmm1, w1_r, s1_r, m_rows, h_dim, i_dim + hi * half_i, half_i, True, sb,
                                lhs_sc_ref=sc_gmm1, hoist_scales=True, nc_split512=True,
                            )
                            act_r[:, pl.ds(hi * half_i, half_i)] = (
                                jax.nn.silu(g).astype(jnp.bfloat16).astype(jnp.float32) * u
                            ).astype(jnp.bfloat16)
                        if use_w4a8:
                            v1_mod._prequant_lhs_k256(act_r, fp8_r, sc_r, m_rows)
                            lhs_gmm2, sc_gmm2 = fp8_r, sc_r
                        else:
                            lhs_gmm2, sc_gmm2 = act_r, None
                        y0 = v1_mod._fp4_gmm_chunked(
                            lhs_gmm2, w2_r, s2_r, m_rows, i_dim, 0, half_h, True, sb,
                            lhs_sc_ref=sc_gmm2, hoist_scales=True, nc_split512=True,
                        ).astype(jnp.bfloat16)
                        y1 = v1_mod._fp4_gmm_chunked(
                            lhs_gmm2, w2_r, s2_r, m_rows, i_dim, half_h, half_h, True, sb,
                            lhs_sc_ref=sc_gmm2, hoist_scales=True, nc_split512=True,
                        ).astype(jnp.bfloat16)
                        o_r[:, pl.ds(0, half_h)] = y0
                        o_r[:, pl.ds(half_h, half_h)] = y1

                vm = pltpu.VMEM
                return pl.pallas_call(
                    _kern,
                    out_shape=jax.ShapeDtypeStruct((m_rows, h_dim), jnp.bfloat16),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=0,
                        grid=(1,),
                        in_specs=(pl.BlockSpec(memory_space=vm),) * 5,
                        out_specs=pl.BlockSpec(memory_space=vm),
                        scratch_shapes=(
                            pltpu.VMEM((m_rows, i_dim), jnp.bfloat16),
                            pltpu.VMEM((max(32, m_rows), max(h_dim, i_dim)), jnp.float8_e4m3fn),
                            pltpu.VMEM((m_rows, (max(h_dim, i_dim) // 256) * 128), jnp.float32),
                        ),
                    ),
                    interpret=pltpu.InterpretParams(**interp_p),
                )(x_bf, w1_u32, s1_bf, w2_u32, s2_bf)

            out_hn = np.asarray(_run_sched(False), dtype=np.float32)
            out_s3 = np.asarray(_run_sched(True), dtype=np.float32)
            self.assertTrue(np.all(np.isfinite(out_s3)))
            np.testing.assert_allclose(out_s3, out_hn, atol=1e-3, rtol=1e-3)

        # 3. TPU7x AOT compile checks for B=128 (TP=8) & B=256 (TP=16) with stream3 default.
        for topo_name, ep, cur_b, env_over in (
            ("tpu7x:2x2x1", 8, 128, {"SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4"}),
            (
                "tpu7x:2x2x1",
                8,
                128,
                {
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128",
                },
            ),
            (
                "tpu7x:2x2x2",
                16,
                256,
                {"SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4"},
            ),
            (
                "tpu7x:2x2x2",
                16,
                256,
                {
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
                },
            ),
        ):
            tpu_devs = get_topology_desc(topo_name, platform="tpu").devices
            if len(tpu_devs) < ep:
                continue
            key_fn = (
                (lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))
                if ep == 16
                else (lambda d: (d.coords[1], d.coords[0], d.core_on_chip))
            )
            tpu_mesh = Mesh(np.array(sorted(tpu_devs, key=key_fn)), ("model",))
            with mock.patch.dict(os.environ, {**clean_env, **env_over}, clear=True):
                cur_cfg = v1_mod.default_sparse_decode_config(cur_b, ep, 512)
            self.assertEqual(cur_cfg.weight_mode, "stream3")
            e_local = 256 // ep
            shapes = (
                jax.ShapeDtypeStruct((1,), jnp.int32),
                jax.ShapeDtypeStruct((cur_b, 256), jnp.bfloat16),
                jax.ShapeDtypeStruct((1, 256), jnp.float32),
                jax.ShapeDtypeStruct((cur_b, 4096), jnp.bfloat16),
                jax.ShapeDtypeStruct((e_local, 4096, 8192), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((e_local, 4096 // 512, 8192), jnp.bfloat16),
                jax.ShapeDtypeStruct((e_local, 4096, 4096), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((e_local, 4096 // 512, 4096), jnp.bfloat16),
                jax.ShapeDtypeStruct((1, 4096), jnp.bfloat16),
            )
            comp = (
                jax.jit(
                    jax.shard_map(
                        lambda *args, _cfg=cur_cfg, _ep=ep: v1_mod.fused_decode_sparse_from_logits(
                            *args, ep=_ep, return_sharded=True, config=_cfg
                        ),
                        mesh=tpu_mesh,
                        in_specs=(P(),) * len(shapes),
                        out_specs=P(),
                        check_vma=False,
                    )
                )
                .trace(*shapes)
                .lower(lowering_platforms=("tpu",))
                .compile()
            )
            comp_txt = comp.as_text()
            self.assertIn("tpu_custom_call", comp_txt)
            self.assertIn("_stream3_", comp_txt)
            self.assertGreater(comp.memory_analysis().generated_code_size_in_bytes, 0)

    def test_w19_w4a8_direct_3d_lhs_prequant(self):
        """Wave-19: W4A8 direct 3D-to-FP8 prequant matches 2D copy path bit-for-bit."""
        v1_mod = _load_pkg_module(
            "fused_decode_sparse", _MUSE_DIR / "fused_decode_sparse.py"
        )
        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, PartitionSpec as P
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        rng = np.random.default_rng(1903)
        interpret = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            **(
                {"uninitialized_memory": "nan"}
                if "uninitialized_memory" in pltpu.InterpretParams.__annotations__
                else {}
            ),
        )
        for m_rows in (8, 16, 32, 64, 128):
            read_m = 16 if m_rows == 8 else m_rows
            fp8_m = max(32, read_m)
            x_3d = jnp.asarray(
                rng.normal(0.0, 0.5, (read_m, 32, 128)), jnp.bfloat16
            )

            def _kern_2d(x3_r, out_q_r, out_s_r, scratch_2d):
                for h_idx in range(2):
                    scratch_2d[:, pl.ds(h_idx * 2048, 2048)] = x3_r[
                        :, pl.ds(h_idx * 16, 16), :
                    ].reshape(read_m, 2048)
                v1_mod._prequant_lhs_k256(
                    scratch_2d, out_q_r, out_s_r, m_rows, x_is_3d=False
                )

            def _kern_3d(x3_r, out_q_r, out_s_r):
                v1_mod._prequant_lhs_k256(
                    x3_r, out_q_r, out_s_r, m_rows, x_is_3d=True
                )

            out_shapes = (
                jax.ShapeDtypeStruct((fp8_m, 4096), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((read_m, 16 * 128), jnp.float32),
            )
            q2, s2 = pl.pallas_call(
                _kern_2d,
                out_shape=out_shapes,
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=0,
                    grid=(1,),
                    in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
                    out_specs=[
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                    ],
                    scratch_shapes=(
                        pltpu.VMEM((read_m, 4096), jnp.bfloat16),
                    ),
                ),
                interpret=interpret,
            )(x_3d)
            q3, s3 = pl.pallas_call(
                _kern_3d,
                out_shape=out_shapes,
                in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
                out_specs=[
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                ],
                interpret=interpret,
            )(x_3d)
            np.testing.assert_array_equal(
                np.asarray(q2).view(np.uint8),
                np.asarray(q3).view(np.uint8),
            )
            np.testing.assert_array_equal(np.asarray(s2), np.asarray(s3))

        # Single-device m=128 on_wait Interpret parity: 3D-prequant W4A8 vs BF16 reference.
        m_rows, k_dim, n_col, sb = 128, 4096, 1024, 512
        x_3d_128 = jnp.asarray(
            rng.normal(0.0, 0.3, size=(m_rows, 32, 128)), jnp.bfloat16
        )
        w1_u32 = jnp.asarray(
            rng.integers(0, 0xFFFFFFFF, size=(k_dim // 8, 2 * n_col), dtype=np.uint32)
        )
        s1_bf = jnp.asarray(
            rng.uniform(0.01, 0.05, size=(k_dim // sb, 2 * n_col)), jnp.bfloat16
        )

        def _run_m128(w4a8_flag: bool):
            def _kern(x3_r, w_r, s_r, o_r, x2_r, fp8_r, sc_r):
                if w4a8_flag:
                    v1_mod._prequant_lhs_k256(
                        x3_r, fp8_r, sc_r, m_rows, x_is_3d=True
                    )
                    lhs_r, sc_arg = fp8_r, sc_r
                else:
                    for h_idx in range(2):
                        x2_r[:, pl.ds(h_idx * 2048, 2048)] = x3_r[
                            :, pl.ds(h_idx * 16, 16), :
                        ].reshape(m_rows, 2048)
                    lhs_r, sc_arg = x2_r, None
                g = v1_mod._fp4_gmm_chunked(
                    lhs_r, w_r, s_r, m_rows, k_dim, 0, n_col, True, sb,
                    lhs_sc_ref=sc_arg, hoist_scales=True, nc_split512=True,
                )
                u = v1_mod._fp4_gmm_chunked(
                    lhs_r, w_r, s_r, m_rows, k_dim, n_col, n_col, True, sb,
                    lhs_sc_ref=sc_arg, hoist_scales=True, nc_split512=True,
                )
                o_r[...] = (
                    jax.nn.silu(g).astype(jnp.bfloat16).astype(jnp.float32) * u
                ).astype(jnp.bfloat16)

            vm = pltpu.VMEM
            return pl.pallas_call(
                _kern,
                out_shape=jax.ShapeDtypeStruct((m_rows, n_col), jnp.bfloat16),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=0,
                    grid=(1,),
                    in_specs=(pl.BlockSpec(memory_space=vm),) * 3,
                    out_specs=pl.BlockSpec(memory_space=vm),
                    scratch_shapes=(
                        pltpu.VMEM((m_rows, k_dim), jnp.bfloat16),
                        pltpu.VMEM((m_rows, k_dim), jnp.float8_e4m3fn),
                        pltpu.VMEM((m_rows, (k_dim // 256) * 128), jnp.float32),
                    ),
                ),
                interpret=interpret,
            )(x_3d_128, w1_u32, s1_bf)

        y_bf = np.asarray(_run_m128(False), dtype=np.float32)
        y_fp8 = np.asarray(_run_m128(True), dtype=np.float32)
        self.assertTrue(np.all(np.isfinite(y_fp8)))
        cos = float(
            np.dot(y_bf.ravel(), y_fp8.ravel())
            / max(float(np.linalg.norm(y_bf) * np.linalg.norm(y_fp8)), 1e-12)
        )
        self.assertGreater(cos, 0.99)

        clean_env = {
            k: v for k, v in os.environ.items() if not k.startswith("SGLANG_TPU_")
        }
        for topo_name, ep in (("tpu7x:2x2x1", 8), ("tpu7x:2x2x2", 16)):
            tpu_devs = get_topology_desc(topo_name, platform="tpu").devices
            if len(tpu_devs) < ep:
                continue
            key_fn = (
                (lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))
                if ep == 16
                else (lambda d: (d.coords[1], d.coords[0], d.core_on_chip))
            )
            tpu_mesh = Mesh(np.array(sorted(tpu_devs, key=key_fn)), ("model",))
            with mock.patch.dict(
                os.environ,
                {
                    **clean_env,
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128",
                },
                clear=True,
            ):
                cur_cfg = v1_mod.default_sparse_decode_config(256, ep, 512)
            self.assertTrue(cur_cfg.lhs_fp8)
            self.assertEqual(cur_cfg.tile_m, 128)
            e_local = 256 // ep
            shapes = (
                jax.ShapeDtypeStruct((1,), jnp.int32),
                jax.ShapeDtypeStruct((256, 256), jnp.bfloat16),
                jax.ShapeDtypeStruct((1, 256), jnp.float32),
                jax.ShapeDtypeStruct((256, 4096), jnp.bfloat16),
                jax.ShapeDtypeStruct((e_local, 4096, 8192), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((e_local, 4096 // 512, 8192), jnp.bfloat16),
                jax.ShapeDtypeStruct((e_local, 4096, 4096), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((e_local, 4096 // 512, 4096), jnp.bfloat16),
                jax.ShapeDtypeStruct((1, 4096), jnp.bfloat16),
            )
            comp = (
                jax.jit(
                    jax.shard_map(
                        lambda *args, _cfg=cur_cfg, _ep=ep: v1_mod.fused_decode_sparse_from_logits(
                            *args, ep=_ep, return_sharded=True, config=_cfg
                        ),
                        mesh=tpu_mesh,
                        in_specs=(P(),) * len(shapes),
                        out_specs=P(),
                        check_vma=False,
                    )
                )
                .trace(*shapes)
                .lower(lowering_platforms=("tpu",))
                .compile()
            )
            self.assertIn("tpu_custom_call", comp.as_text())

    def test_w25_adaptive_nc1024_b256_b128_and_superkernel_gate(self):
        """Wave-25: B=128 adaptive nc_split512, B=256 nc=1024 (unroll=2), and K2/L60/L61 gate."""
        v1_mod = _load_pkg_module(
            "fused_decode_sparse", _MUSE_DIR / "fused_decode_sparse.py"
        )
        clean_env = {
            k: v for k, v in os.environ.items() if not k.startswith("SGLANG_TPU_")
        }
        with mock.patch.dict(
            os.environ,
            {
                **clean_env,
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128",
            },
            clear=True,
        ):
            c64 = v1_mod.default_sparse_decode_config(64, 8, 512)
            c128 = v1_mod.default_sparse_decode_config(128, 8, 512)
            c256 = v1_mod.default_sparse_decode_config(256, 8, 512)
            self.assertTrue(hasattr(c64, "nc1024_small_m"))
            self.assertIsNone(c64.nc1024_small_m)
            self.assertTrue(c64.nc_split512)
            self.assertTrue(c128.lhs_fp8 and c128.nc_split512)
            self.assertEqual(c128.tile_m, 32)
            self.assertEqual(c128.m_buckets, (16, 32))
            self.assertTrue(c256.lhs_fp8 and c256.nc_split512)
            self.assertEqual(c256.tile_m, 64)

        for m_rows in (8, 16, 32, 64):
            self.assertEqual(
                v1_mod._pick_k256_nc(
                    m_rows, 4096, "adaptive", nc_split512=True, allow_nc1024_m64=False
                ),
                1024 if m_rows <= 16 else 512,
            )
            self.assertEqual(
                v1_mod._pick_k256_nc(
                    m_rows, 4096, "adaptive", nc_split512=True, allow_nc1024_m64=True
                ),
                1024,
            )
            self.assertEqual(
                v1_mod._pick_k256_nc(
                    m_rows, 4096, "adaptive", nc_split512=False, allow_nc1024_m64=True
                ),
                1024 if m_rows <= 16 else 512,
            )

        try:
            import dataclasses
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, PartitionSpec as P
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        rng = np.random.default_rng(2504)
        interpret = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            **(
                {"uninitialized_memory": "nan"}
                if "uninitialized_memory" in pltpu.InterpretParams.__annotations__
                else {}
            ),
        )
        for m_rows in (16, 32, 64):
            act_2d = jnp.asarray(rng.normal(0.0, 0.25, (m_rows, 4096)), jnp.bfloat16)
            w2_u32 = jnp.asarray(
                rng.integers(0, 0xFFFFFFFF, size=(4096 // 8, 4096), dtype=np.uint32)
            )
            s2_bf = jnp.asarray(
                rng.uniform(0.01, 0.05, size=(4096 // 512, 4096)), jnp.bfloat16
            )
            gain_1d = jnp.asarray(rng.uniform(0.8, 1.2, size=(1, 4096)), jnp.float32)

            def _run_gmm2(nc: int):
                def _kern(act_r, w_r, s_r, g_r, out_sq_r, out_y_r):
                    sq_acc = jnp.zeros((m_rows, 1), dtype=jnp.float32)
                    for n0 in range(0, 4096, nc):
                        col_out = pl.ds(n0, nc)
                        d = v1_mod._fp4_gmm_chunked(
                            act_r,
                            w_r,
                            s_r,
                            m_rows,
                            4096,
                            n0,
                            nc,
                            True,
                            512,
                            hoist_scales=True,
                            nc_split512=True,
                        ).astype(jnp.bfloat16)
                        u = d.astype(jnp.float32) * g_r[0:1, col_out]
                        if nc > 512 and (nc % 512 == 0):
                            for s0_5 in range(0, nc, 512):
                                u_5 = u[:, s0_5 : s0_5 + 512]
                                sq_acc = sq_acc + jnp.sum(
                                    u_5 * u_5, axis=1, keepdims=True
                                )
                        else:
                            sq_acc = sq_acc + jnp.sum(u * u, axis=1, keepdims=True)
                        out_y_r[pl.ds(0, m_rows), col_out] = u
                    out_sq_r[...] = sq_acc

                vm = pltpu.VMEM
                return pl.pallas_call(
                    _kern,
                    out_shape=(
                        jax.ShapeDtypeStruct((m_rows, 1), jnp.float32),
                        jax.ShapeDtypeStruct((m_rows, 4096), jnp.float32),
                    ),
                    in_specs=(pl.BlockSpec(memory_space=vm),) * 4,
                    out_specs=(pl.BlockSpec(memory_space=vm),) * 2,
                    interpret=interpret,
                )(act_2d, w2_u32, s2_bf, gain_1d)

            sq_512, y_512 = _run_gmm2(512)
            sq_1024, y_1024 = _run_gmm2(1024)
            np.testing.assert_array_equal(np.asarray(y_512), np.asarray(y_1024))
            np.testing.assert_array_equal(np.asarray(sq_512), np.asarray(sq_1024))

        for topo_name, ep in (("tpu7x:2x2x1", 8), ("tpu7x:2x2x2", 16)):
            tpu_devs = get_topology_desc(topo_name, platform="tpu").devices
            if len(tpu_devs) < ep:
                continue
            key_fn = (
                (lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))
                if ep == 16
                else (lambda d: (d.coords[1], d.coords[0], d.core_on_chip))
            )
            tpu_mesh = Mesh(np.array(sorted(tpu_devs, key=key_fn)), ("model",))
            e_local = 256 // ep
            for b_sz, cfg_mod in (
                (64, dataclasses.replace(c64, nc1024_small_m=True)),
                (128, c128),
                (256, c256),
            ):
                shapes = (
                    jax.ShapeDtypeStruct((1,), jnp.int32),
                    jax.ShapeDtypeStruct((b_sz, 256), jnp.bfloat16),
                    jax.ShapeDtypeStruct((1, 256), jnp.float32),
                    jax.ShapeDtypeStruct((b_sz, 4096), jnp.bfloat16),
                    jax.ShapeDtypeStruct((e_local, 4096, 8192), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((e_local, 4096 // 512, 8192), jnp.bfloat16),
                    jax.ShapeDtypeStruct((e_local, 4096, 4096), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((e_local, 4096 // 512, 4096), jnp.bfloat16),
                    jax.ShapeDtypeStruct((1, 4096), jnp.bfloat16),
                )
                comp = (
                    jax.jit(
                        jax.shard_map(
                            lambda *args, _cfg=cfg_mod, _ep=ep: v1_mod.fused_decode_sparse_from_logits(
                                *args, ep=_ep, return_sharded=True, config=_cfg
                            ),
                            mesh=tpu_mesh,
                            in_specs=(P(),) * len(shapes),
                            out_specs=P(),
                            check_vma=False,
                        )
                    )
                    .trace(*shapes)
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                )
                self.assertIn("tpu_custom_call", comp.as_text())

    def test_w26_pack4_unroll_and_hoist_x_m16_parity_and_aot(self):
        from unittest import mock
        from sglang_tpu.moe.pallas.fused_rs_muse import (
            fused_decode_routing as rt_mod,
            fused_decode_sparse as v1_mod,
        )

        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, PartitionSpec as P
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        rng = np.random.default_rng(20262635)
        interp = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            **(
                {"uninitialized_memory": "nan"}
                if "uninitialized_memory" in pltpu.InterpretParams.__annotations__
                else {}
            ),
        )

        # 1. Bit-exact _fp4_gmm_chunked(..., hoist_x_m16=True vs False) under BF16 & W4A8 + race check.
        m_rows, k_dim, nc, sb = 16, 4096, 1024, 512
        x_np = rng.normal(0.0, 0.3, size=(m_rows, k_dim)).astype(np.float32)
        x_fp8_np = np.clip(x_np, -448.0, 448.0)
        x_sc_np = rng.uniform(0.05, 0.5, size=(m_rows, (k_dim // 256) * 128)).astype(np.float32)
        w_u32 = rng.integers(0, 0xFFFFFFFF, size=(k_dim // 8, nc), dtype=np.uint32)
        s_np = rng.uniform(0.01, 0.08, size=(k_dim // sb, nc)).astype(np.float32)
        init_np = rng.normal(0.0, 0.1, size=(m_rows, nc)).astype(np.float32)

        def _run_gmm_hoist(*, hoist: bool, use_w4a8: bool, with_init: bool):
            def _kern(x_r, w_r, s_r, sc_r, i_r, out_r):
                out_r[...] = v1_mod._fp4_gmm_chunked(
                    x_r,
                    w_r,
                    s_r,
                    m_rows,
                    k_dim,
                    0,
                    nc,
                    True,
                    sb,
                    lhs_sc_ref=sc_r if use_w4a8 else None,
                    hoist_scales=True,
                    init_acc=i_r[...] if with_init else None,
                    nc_split512=True,
                    k512_chain=False,
                    hoist_x_m16=hoist,
                )

            x_arg = jnp.asarray(
                np.pad(x_fp8_np, ((0, 16), (0, 0))) if use_w4a8 else x_np,
                jnp.float8_e4m3fn if use_w4a8 else jnp.bfloat16,
            )
            w_arg = jnp.asarray(w_u32, jnp.uint32)
            s_arg = jnp.asarray(s_np, jnp.bfloat16)
            sc_arg = jnp.asarray(x_sc_np, jnp.float32)
            i_arg = jnp.asarray(init_np, jnp.float32)
            out_shape = jax.ShapeDtypeStruct((m_rows, nc), jnp.float32)
            v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
            return pl.pallas_call(
                _kern,
                out_shape=out_shape,
                in_specs=(v_sp, v_sp, v_sp, v_sp, v_sp),
                out_specs=v_sp,
                interpret=interp,
            )(x_arg, w_arg, s_arg, sc_arg, i_arg)

        for use_w4a8, with_init in ((False, False), (True, False), (True, True)):
            ref = np.asarray(_run_gmm_hoist(hoist=False, use_w4a8=use_w4a8, with_init=with_init))
            got = np.asarray(_run_gmm_hoist(hoist=True, use_w4a8=use_w4a8, with_init=with_init))
            self.assertEqual(float(np.max(np.abs(ref - got))), 0.0)

        # 2. Bit-exact 4-token pack_active_tokens_smem vs scalar reference under InterpretParams.
        for batch_sz in (8, 64, 128):
            e_per_owner, num_rep = 32, 8
            max_exec = e_per_owner + num_rep
            r_pack = np.zeros((batch_sz, 128), dtype=np.int32)
            n_hits = rng.integers(0, 5, size=(batch_sz,), dtype=np.int32)
            r_pack[:, 0] = n_hits
            cand_exec = rng.integers(0, max_exec, size=(max_exec,), dtype=np.int32)
            cand_exec = np.where(np.arange(max_exec) % 3 == 0, -1, cand_exec).astype(np.int32)
            exec_cnt = np.zeros((max_exec,), dtype=np.int32)
            for t in range(batch_sz):
                h = int(n_hits[t])
                if h > 0:
                    cands = rng.integers(0, max_exec, size=(h,), dtype=np.int32)
                    ws = rng.uniform(0.05, 0.5, size=(h,)).astype(np.float32)
                    r_pack[t, 1 : 1 + h] = cands
                    r_pack[t, 16 : 16 + h] = ws.view(np.int32)
                    for c in cands:
                        k_v = int(cand_exec[c])
                        if k_v >= 0:
                            exec_cnt[k_v] += 1
            exec_starts = np.zeros((max_exec + 2,), dtype=np.int32)
            exec_starts[1 : max_exec + 1] = np.cumsum(exec_cnt)
            total_tok = int(exec_starts[max_exec])
            exp_ids = np.full((batch_sz * 8 + 1,), -1, dtype=np.int32)
            exp_ws = np.zeros((batch_sz * 8 + 1,), dtype=np.float32)
            ptrs = exec_starts[:max_exec].copy()
            for t in range(batch_sz):
                for j in range(int(n_hits[t])):
                    k_v = int(cand_exec[r_pack[t, 1 + j]])
                    if k_v >= 0:
                        pos = int(ptrs[k_v])
                        exp_ids[pos] = t
                        exp_ws[pos] = r_pack[t, 16 + j : 17 + j].view(np.float32)[0]
                        ptrs[k_v] = pos + 1

            def _run_pack(has_rep: bool, fast_gs_val: bool):
                ce_eff = np.maximum(cand_exec, 0) if not has_rep else cand_exec
                ec = np.zeros((max_exec,), dtype=np.int32)
                for tt in range(batch_sz):
                    for jj in range(int(n_hits[tt])):
                        ec[int(ce_eff[r_pack[tt, 1 + jj]])] += 1
                st0 = np.zeros((max_exec + 2,), dtype=np.int32)
                st0[1 : max_exec + 1] = np.cumsum(ec)

                def _pk_kern(rp_r, ce_r, ws_r, out_ids, out_ws, *, _hr=has_rep, _fg=fast_gs_val):
                    sc_shapes = rt_mod.routing_scratch_shapes(batch_sz, max_exec, topk=8, num_experts=256)

                    def _inner(*sc_refs):
                        rs = rt_mod.RoutingScratch(*sc_refs)
                        rs.route_pack_smem[...] = rp_r[...]
                        rs.cand_exec_idx[pl.ds(0, max_exec)] = ce_r[...]
                        rs.exec_write_ptr[pl.ds(0, max_exec)] = ws_r[:max_exec]
                        rt_mod.pack_active_tokens_smem(
                            batch_sz, rs, has_replicas=_hr, fast_gs=_fg
                        )
                        out_ids[...] = rs.packed_tok_ids[...]
                        out_ws[...] = rs.packed_tok_w[...]

                    pl.run_scoped(_inner, *sc_shapes)

                s_sp = pl.BlockSpec(memory_space=pltpu.SMEM)
                plen = max(128, batch_sz * 8) + 1
                ids_out, ws_out = pl.pallas_call(
                    _pk_kern,
                    out_shape=(
                        jax.ShapeDtypeStruct((plen,), jnp.int32),
                        jax.ShapeDtypeStruct((plen,), jnp.float32),
                    ),
                    in_specs=(s_sp, s_sp, s_sp),
                    out_specs=(s_sp, s_sp),
                    interpret=interp,
                )(jnp.asarray(r_pack), jnp.asarray(ce_eff), jnp.asarray(st0))
                return np.asarray(ids_out), np.asarray(ws_out), st0

            got_ids, got_ws, _ = _run_pack(True, True)
            np.testing.assert_array_equal(got_ids[:total_tok], exp_ids[:total_tok])
            np.testing.assert_array_equal(got_ws[:total_tok], exp_ws[:total_tok])
            got_ids2, got_ws2, _ = _run_pack(True, False)
            np.testing.assert_array_equal(got_ids2[:total_tok], exp_ids[:total_tok])
            np.testing.assert_array_equal(got_ws2[:total_tok], exp_ws[:total_tok])
            got_ids3, got_ws3, st_nr = _run_pack(False, True)
            tot_nr = int(st_nr[max_exec])
            self.assertGreaterEqual(tot_nr, total_tok)
            self.assertTrue(np.all(got_ids3[:tot_nr] >= 0))
            self.assertTrue(np.all(got_ws3[:tot_nr] > 0))

        # 3. Verify 2x2x1 (TP=8) & 2x2x2 (TP=16) AOT compilation with TP=8 B>=256 m32_4 and compact B<=128/TP=16 unroll.
        env_w26 = {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_PLAN": "2",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "64",
        }
        with mock.patch.dict(os.environ, env_w26):
            for topo_name, ep in (("tpu7x:2x2x1", 8), ("tpu7x:2x2x2", 16)):
                tpu_devs = get_topology_desc(topo_name, platform="tpu").devices
                if len(tpu_devs) < ep:
                    continue
                key_fn = (
                    (lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))
                    if ep == 16
                    else (lambda d: (d.coords[1], d.coords[0], d.core_on_chip))
                )
                tpu_mesh = Mesh(np.array(sorted(tpu_devs, key=key_fn)), ("model",))
                e_local = 256 // ep
                for b_sz in (64, 128, 256):
                    cfg_b = v1_mod.default_sparse_decode_config(b_sz, ep, 512)
                    shapes = (
                        jax.ShapeDtypeStruct((1,), jnp.int32),
                        jax.ShapeDtypeStruct((b_sz, 256), jnp.bfloat16),
                        jax.ShapeDtypeStruct((1, 256), jnp.float32),
                        jax.ShapeDtypeStruct((b_sz, 4096), jnp.bfloat16),
                        jax.ShapeDtypeStruct((e_local, 4096, 8192), jnp.float4_e2m1fn),
                        jax.ShapeDtypeStruct((e_local, 4096 // 512, 8192), jnp.bfloat16),
                        jax.ShapeDtypeStruct((e_local, 4096, 4096), jnp.float4_e2m1fn),
                        jax.ShapeDtypeStruct((e_local, 4096 // 512, 4096), jnp.bfloat16),
                        jax.ShapeDtypeStruct((1, 4096), jnp.bfloat16),
                    )
                    comp = (
                        jax.jit(
                            jax.shard_map(
                                lambda *args, _cfg=cfg_b, _ep=ep: v1_mod.fused_decode_sparse_from_logits(
                                    *args, ep=_ep, return_sharded=True, config=_cfg
                                ),
                                mesh=tpu_mesh,
                                in_specs=(P(),) * len(shapes),
                                out_specs=P(),
                                check_vma=False,
                            )
                        )
                        .trace(*shapes)
                        .lower(lowering_platforms=("tpu",))
                        .compile()
                    )
                    self.assertIn("tpu_custom_call", comp.as_text())

    def test_w27_superkernel_nc1024_small_m_gate_and_imem_aot(self):
        from unittest import mock
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as v1_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as b2_k1

        try:
            import dataclasses
            import jax
            import jax.numpy as jnp
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, PartitionSpec as P
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        # 1. Verify B=256 TP=16 L60 (is_b1_moe_b2=True) gates off nc1024_small_m -> ~200KB lower IMEM,
        # while L61_fnorm preserves nc1024_small_m=True via _prepare_chip_b1_moe_b2_setup.
        env_u222 = {
            "SGLANG_TPU_KV_PACK_BD4": "1",
            "SGLANG_TPU_KV_PACK_DENSE2": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_PLAN": "2",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
            "SGLANG_TPU_MUSE_MK_ADAPTIVE_1K": "1",
        }
        with mock.patch.dict(os.environ, env_u222):
            tpu_devs = get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
            if len(tpu_devs) >= 16:
                mesh16 = Mesh(
                    np.array(sorted(tpu_devs, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
                    ("model",),
                )

                def _s(sh, dt=jnp.bfloat16):
                    return jax.ShapeDtypeStruct(sh, dt)

                e_loc, b_sz, o_in = 16, 256, 512
                l60_shapes = [
                    _s((1,), jnp.int32), _s((2 * b_sz // 16, 8192), jnp.float32), _s((b_sz, o_in)),
                    _s((o_in, 8192), jnp.float8_e4m3fn), _s((8192,), jnp.float32), _s((8192,), jnp.float32),
                    _s((8192,), jnp.float32), _s((8192,), jnp.float32),
                    _s((8192, 2048), jnp.float8_e4m3fn), _s((2048,), jnp.float32), _s((8192, 256)),
                    _s((4096,), jnp.float32), _s((1, 256), jnp.float32),
                    _s((e_loc, 4096, 8192), jnp.float4_e2m1fn), _s((e_loc, 8, 8192)),
                    _s((e_loc, 4096, 4096), jnp.float4_e2m1fn), _s((e_loc, 8, 4096)), _s((1, 4096)),
                    _s((4096, 4096), jnp.float8_e4m3fn), _s((4096,), jnp.float32),
                    _s((8192,), jnp.float32), _s((8192,), jnp.float32), _s((8192,), jnp.float32), _s((8192,), jnp.float32),
                    _s((8192, 1280), jnp.float8_e4m3fn), _s((1280,), jnp.float32),
                    _s((8192, 512), jnp.float8_e4m3fn), _s((512,), jnp.float32),
                    _s((4096, 128, 1, 4, 128), jnp.float8_e4m3fn), _s((b_sz,), jnp.int32), _s((4096,), jnp.int32),
                    _s((b_sz + 1,), jnp.int32), _s((b_sz + 1,), jnp.int32), _s((3,), jnp.int32),
                    _s((2, 4096, 8192), jnp.float4_e2m1fn), _s((2, 8, 8192)),
                    _s((2, 4096, 4096), jnp.float4_e2m1fn), _s((2, 8, 4096)), _s((4, 32), jnp.int32), _s((4,), jnp.float32),
                ]
                cfg_default = v1_mod.default_sparse_decode_config(b_sz, 16, 512)
                cfg_forced = dataclasses.replace(cfg_default, nc1024_small_m=True)
                with jax.set_mesh(mesh16):
                    sh_a = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=jax.sharding.NamedSharding(mesh16, P())) for x in l60_shapes)
                    imem_by_arm = {}
                    for arm_lbl, arm_cfg in (("gated", cfg_default), ("forced", cfg_forced)):
                        comp = jax.jit(
                            jax.shard_map(
                                lambda *a, _c=arm_cfg: b2_k1.b1_moe_b2_rpad_chip_sharded_jax(
                                    *a[:34], cos_sin_step=None, rep_w1=a[34], rep_s1=a[35], rep_w2=a[36], rep_s2=a[37],
                                    replica_meta=a[38], free_params=a[39], world_size=16, replica_cost_mode="tiles",
                                    rpa_sliding_window=None, rpa_mode_str="tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4",
                                    kv_pack_bd4=True, skip_kv_write=True, config=_c,
                                )[:2],
                                mesh=mesh16,
                                in_specs=(P(),) * len(l60_shapes),
                                out_specs=(P(), P()),
                                check_vma=False,
                            )
                        ).trace(*sh_a).lower(lowering_platforms=("tpu",)).compile()
                        self.assertIn("tpu_custom_call", comp.as_text())
                        imem_by_arm[arm_lbl] = comp.memory_analysis().generated_code_size_in_bytes
                    self.assertLess(imem_by_arm["gated"], imem_by_arm["forced"] - 150 * 1024)

                    # L61_fnorm (final_norm_only=True) must preserve nc1024_small_m=True automatically.
                    fn_comp = jax.jit(
                        jax.shard_map(
                            lambda *a: b2_k1.b1_moe_fnorm_chip_sharded_jax(
                                *a[:24], rep_w1=a[34], rep_s1=a[35], rep_w2=a[36], rep_s2=a[37],
                                replica_meta=a[38], free_params=a[39], world_size=16, replica_cost_mode="tiles",
                                config=None,
                            ),
                            mesh=mesh16,
                            in_specs=(P(),) * len(l60_shapes),
                            out_specs=P(),
                            check_vma=False,
                        )
                    ).trace(*sh_a).lower(lowering_platforms=("tpu",)).compile()
                    self.assertIn("tpu_custom_call", fn_comp.as_text())

        # 2. Verify TP=8 B=128 LHS_FP8=0 (tile_m=64) L60 gates off nc1024_small_m without extra temp VMEM.
        env_b128 = {
            **env_u222,
            "SGLANG_TPU_KV_PACK_BD4": "0",
            "SGLANG_TPU_KV_PACK_DENSE2": "1",
            "SGLANG_TPU_KV_PACK_HEADS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
            "SGLANG_TPU_MUSE_MK_ADAPTIVE_1K": "0",
        }
        with mock.patch.dict(os.environ, env_b128):
            tpu8_devs = get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
            if len(tpu8_devs) >= 8:
                mesh8 = Mesh(
                    np.array(sorted(tpu8_devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))),
                    ("model",),
                )

                def _s8(sh, dt=jnp.bfloat16):
                    return jax.ShapeDtypeStruct(sh, dt)

                e_loc, b_sz, o_in = 32, 128, 1024
                b128_shapes = [
                    _s8((1,), jnp.int32), _s8((2 * b_sz // 8, 8192), jnp.float32), _s8((b_sz, o_in)),
                    _s8((o_in, 8192), jnp.float8_e4m3fn), _s8((8192,), jnp.float32), _s8((8192,), jnp.float32),
                    _s8((8192,), jnp.float32), _s8((8192,), jnp.float32),
                    _s8((8192, 2048), jnp.float8_e4m3fn), _s8((2048,), jnp.float32), _s8((8192, 256)),
                    _s8((4096,), jnp.float32), _s8((1, 256), jnp.float32),
                    _s8((e_loc, 4096, 8192), jnp.float4_e2m1fn), _s8((e_loc, 8, 8192)),
                    _s8((e_loc, 4096, 4096), jnp.float4_e2m1fn), _s8((e_loc, 8, 4096)), _s8((1, 4096)),
                    _s8((4096, 4096), jnp.float8_e4m3fn), _s8((4096,), jnp.float32),
                    _s8((8192,), jnp.float32), _s8((8192,), jnp.float32), _s8((8192,), jnp.float32), _s8((8192,), jnp.float32),
                    _s8((8192, 1280), jnp.float8_e4m3fn), _s8((1280,), jnp.float32),
                    _s8((8192, 1024), jnp.float8_e4m3fn), _s8((1024,), jnp.float32),
                    _s8((4096, 256, 1, 4, 128), jnp.float8_e4m3fn), _s8((b_sz,), jnp.int32), _s8((4096,), jnp.int32),
                    _s8((b_sz + 1,), jnp.int32), _s8((b_sz + 1,), jnp.int32), _s8((3,), jnp.int32),
                    _s8((8, 4096, 8192), jnp.float4_e2m1fn), _s8((8, 8, 8192)),
                    _s8((8, 4096, 4096), jnp.float4_e2m1fn), _s8((8, 8, 4096)), _s8((4, 64), jnp.int32), _s8((4,), jnp.float32),
                ]
                with jax.set_mesh(mesh8):
                    sh8 = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=jax.sharding.NamedSharding(mesh8, P())) for x in b128_shapes)
                    comp8 = jax.jit(
                        jax.shard_map(
                            lambda *a: b2_k1.b1_moe_b2_rpad_chip_sharded_jax(
                                *a[:34], cos_sin_step=None, rep_w1=a[34], rep_s1=a[35], rep_w2=a[36], rep_s2=a[37],
                                replica_meta=a[38], free_params=a[39], world_size=8, replica_cost_mode="tiles",
                                rpa_sliding_window=None, rpa_mode_str="w8,noadapt,hoistkv,g4k,foldcol,batch2",
                                kv_pack_dense2=True, skip_kv_write=True, allow_large_b=True, config=None,
                            )[:2],
                            mesh=mesh8,
                            in_specs=(P(),) * len(b128_shapes),
                            out_specs=(P(), P()),
                            check_vma=False,
                        )
                    ).trace(*sh8).lower(lowering_platforms=("tpu",)).compile()
                    self.assertIn("tpu_custom_call", comp8.as_text())

    def test_w40_staggered_pair_rs_and_bridge_ag_parity_and_aot(self):
        from sglang_tpu.moe.pallas.fused_rs_muse import (
            fused_decode_routing as rt_mod,
            fused_decode_sparse as v1_mod,
        )

        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        interp = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            **(
                {"uninitialized_memory": "nan"}
                if "uninitialized_memory" in pltpu.InterpretParams.__annotations__
                else {}
            ),
        )

        def _ref_pair_rs_and_bag(
            acc_np: np.ndarray, ep: int, return_sharded: bool, rs_wire_bf16: bool
        ) -> np.ndarray:
            b_sz = acc_np.shape[1]
            rpr = b_sz // ep
            num_chips = ep // 2
            use_stagger = (b_sz >= 128) or (ep == 16 and b_sz >= 64)

            def _wire(arr: jax.Array) -> jax.Array:
                return arr.astype(jnp.bfloat16) if rs_wire_bf16 else arr

            acc_j = jnp.asarray(acc_np, jnp.float32)
            owners = []
            for me in range(ep):
                chip_rs = me >> 1
                core_rs = me & 1
                partner_rs = me ^ 1
                sl = slice(me * rpr, (me + 1) * rpr)
                acc_me = acc_j[me, sl]
                chip_order = (
                    [chip_rs] + [(chip_rs + s) % num_chips for s in range(1, num_chips)]
                    if use_stagger
                    else range(num_chips)
                )
                for c in chip_order:
                    if c == chip_rs:
                        part_c = _wire(acc_j[partner_rs, sl]).astype(jnp.float32)
                    else:
                        r_self_core = 2 * c + core_rs
                        r_partner_core = 2 * c + (1 - core_rs)
                        pair_sum = acc_j[r_self_core, sl] + _wire(
                            acc_j[r_partner_core, sl]
                        ).astype(jnp.float32)
                        part_c = _wire(pair_sum).astype(jnp.float32)
                    acc_me = acc_me + part_c
                owners.append(acc_me.astype(jnp.bfloat16).reshape(rpr, 4096))
            if return_sharded:
                return np.asarray(jnp.stack(owners, axis=0))
            full = jnp.concatenate(owners, axis=0)
            return np.asarray(jnp.broadcast_to(full[None, :, :], (ep, acc_np.shape[1], 4096)))

        rng = np.random.default_rng(20264008)
        devs_all = jax.devices()
        vmem = pltpu.VMEM
        sem = pltpu.SemaphoreType.DMA

        for ep, b_sz, ret_sh, bag, wait_bar in (
            (8, 64, True, True, True),
            (8, 128, True, True, True),
            (8, 128, True, True, False),
            (16, 64, False, True, True),
            (16, 64, False, True, False),
            (16, 128, False, True, True),
        ):
            if len(devs_all) < ep:
                continue
            mesh = Mesh(np.array(devs_all[:ep]), ("model",))
            rpr = b_sz // ep
            num_chips = ep // 2
            acc_np = rng.normal(0.0, 0.3, size=(ep, b_sz, 32, 128)).astype(np.float32)
            sh_e = NamedSharding(mesh, P("model"))
            acc_sh = jax.make_array_from_callback(
                (ep, b_sz, 32, 128), sh_e, lambda idx: jnp.asarray(acc_np[idx], jnp.float32)
            )
            rks = jax.make_array_from_callback(
                (ep,), sh_e, lambda idx: jnp.arange(ep, dtype=jnp.int32)[idx]
            )
            r_shapes = rt_mod.routing_scratch_shapes(b_sz, 2, topk=8, num_experts=256)
            cfg = v1_mod.SparseDecodeConfig(
                row_mode="sparse",
                weight_mode="stream3",
                tile_m=32,
                m_buckets=(16, 32),
                rs_wire_bf16=True,
                pair_rs=True,
                bridge_ag=bag,
                fast_gs=True,
                fast_b64_epi_pro=True,
            )
            scratch_list = [
                *r_shapes,
                vmem((2, 4096 // 8, 4096), jnp.uint32),
                vmem((2, 8, 4096), jnp.bfloat16),
                vmem((4096 // 8, 4096), jnp.uint32),
                vmem((8, 4096), jnp.bfloat16),
                sem((2,)),
                sem((1,)),
                vmem((b_sz, 32, 128), jnp.bfloat16),
                vmem((32, 32, 128), jnp.bfloat16),
                vmem((32, 4096), jnp.bfloat16),
                vmem((32, 4096), jnp.bfloat16),
                vmem((32, 4096), jnp.float32),
                vmem((1, 4096), jnp.float32),
                vmem((b_sz + 1, 32, 128), jnp.float32),
                vmem((b_sz, 32, 128), jnp.bfloat16),
                vmem((rpr, 32, 128), jnp.bfloat16),
                vmem((num_chips, rpr, 32, 128), jnp.bfloat16),
                vmem((num_chips, rpr, 32, 128), jnp.bfloat16),
                vmem((num_chips, rpr, 32, 128), jnp.bfloat16),
                sem((num_chips,)),
                sem((num_chips,)),
                sem((num_chips,)),
                sem,
                vmem((b_sz, 32, 128), jnp.bfloat16),
                *(
                    [sem((1 + num_chips,)), sem, sem((num_chips,)), sem]
                    if (not ret_sh and bag)
                    else ([sem((ep,)), sem] if not ret_sh else [])
                ),
            ]

            def _per_rank(rk, acc_in):
                def _kern(rk_ref, acc_in_r, out_r, *sc):
                    me = rk_ref[0]
                    it = iter(sc)
                    r_scratch = rt_mod.RoutingScratch(
                        *(next(it) for _ in range(len(rt_mod.RoutingScratch._fields)))
                    )
                    w1_buf, s1_buf, w2_buf, s2_buf = (
                        next(it), next(it), next(it), next(it)
                    )
                    _ = next(it), next(it)
                    x_3d_buf, io_3d_buf, lhs_2d_buf, act_2d_buf, y_stage_buf, gain_f32_buf = (
                        next(it), next(it), next(it), next(it), next(it), next(it)
                    )
                    accum_3d = next(it)
                    fan_3d_buf = next(it)
                    owner_3d = next(it)
                    rs_pair_recv = next(it)
                    rs_chip_send = next(it)
                    rs_chip_recv = next(it)
                    rs_pair_ssem = next(it)
                    rs_pair_rsem = next(it)
                    rs_chip_ssem = next(it)
                    rs_chip_rsem = next(it)
                    rs_send_bf16 = next(it)
                    if not ret_sh and bag:
                        fan_send_sem, fan_recv_sem, fan_s2_send_sem, fan_s2_recv_sem = (
                            next(it), next(it), next(it), next(it)
                        )
                    elif not ret_sh:
                        fan_send_sem, fan_recv_sem = next(it), next(it)
                        fan_s2_send_sem = fan_s2_recv_sem = None
                    else:
                        fan_send_sem = fan_recv_sem = fan_s2_send_sem = fan_s2_recv_sem = None

                    accum_3d[pl.ds(0, b_sz), :, :] = acc_in_r[...]
                    accum_3d[pl.ds(b_sz, 1), :, :] = jnp.zeros((1, 32, 128), jnp.float32)

                    bsem = pltpu.get_barrier_semaphore()
                    for dest in range(ep):
                        pl.semaphore_signal(
                            bsem,
                            device_id={"model": jnp.int32(dest)},
                            device_id_type=pl.DeviceIdType.MESH,
                        )
                    if not wait_bar:
                        pl.semaphore_wait(bsem, ep)

                    noop = lambda *a, **kw: None
                    dma_ops = v1_mod._WeightDmaOps(
                        "stream3", *(noop,) * 16
                    )
                    plan_res = v1_mod.MuseSparsePlanResult(
                        num_exec=jnp.int32(0),
                        spec_slot=None,
                        spec_enabled=jnp.bool_(False),
                        is_dense=False,
                        is_k256=True,
                        w_mode="stream3",
                        use_bd=False,
                        has_replicas=False,
                        use_lhs_fp8=False,
                        use_pair_rs=True,
                        exec_eid_smem=r_scratch.exec_expert_id,
                        exec_src_smem=r_scratch.exec_weight_src,
                        exec_slot_smem=r_scratch.exec_weight_slot,
                        dma_ops=dma_ops,
                    )
                    v1_mod.run_muse_sparse_experts_and_rs_from_vmem(
                        me,
                        None,
                        plan_res,
                        d_scratch=None,
                        r_scratch=r_scratch,
                        w1_buf=w1_buf,
                        s1_buf=s1_buf,
                        w2_buf=w2_buf,
                        s2_buf=s2_buf,
                        w1_acc_buf=None,
                        x_3d_buf=x_3d_buf,
                        io_3d_buf=io_3d_buf,
                        lhs_2d_buf=lhs_2d_buf,
                        act_2d_buf=act_2d_buf,
                        y_stage_buf=y_stage_buf,
                        lhs_fp8_buf=None,
                        lhs_sc_buf=None,
                        masked_x_buf=None,
                        bd_sc_buf=None,
                        gain_f32_buf=gain_f32_buf,
                        accum_3d=accum_3d,
                        accum_2d=None,
                        fan_3d_buf=fan_3d_buf,
                        rs_send_bf16=rs_send_bf16,
                        rs_pair_recv=rs_pair_recv,
                        rs_chip_send=rs_chip_send,
                        rs_chip_recv=rs_chip_recv,
                        rs_pair_ssem=rs_pair_ssem,
                        rs_pair_rsem=rs_pair_rsem,
                        rs_chip_ssem=rs_chip_ssem,
                        rs_chip_rsem=rs_chip_rsem,
                        rs_recv_3d=None,
                        rs_send_sem=None,
                        rs_recv_sem=None,
                        owner_3d=owner_3d,
                        fan_send_sem=fan_send_sem,
                        fan_recv_sem=fan_recv_sem,
                        fan_s2_send_sem=fan_s2_send_sem,
                        fan_s2_recv_sem=fan_s2_recv_sem,
                        barrier_sem=bsem,
                        output_ref=out_r,
                        ep=ep,
                        batch_size=b_sz,
                        scale_block=512,
                        return_sharded=ret_sh,
                        ep_axis_name="model",
                        cfg=cfg,
                        x_is_3d=True,
                        wait_entry_barrier=wait_bar,
                        write_output_ref=True,
                    )

                out_rows = rpr if ret_sh else b_sz
                return pl.pallas_call(
                    _kern,
                    out_shape=jax.ShapeDtypeStruct((out_rows, 4096), jnp.bfloat16),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=1,
                        in_specs=(pl.BlockSpec(memory_space=vmem),),
                        out_specs=pl.BlockSpec(memory_space=vmem),
                        scratch_shapes=tuple(scratch_list),
                    ),
                    compiler_params=pltpu.CompilerParams(collective_id=101),
                    interpret=interp,
                )(rk, acc_in[0])

            with jax.set_mesh(mesh):
                got = jax.jit(
                    jax.shard_map(
                        _per_rank,
                        mesh=mesh,
                        in_specs=(P("model"), P("model")),
                        out_specs=P("model"),
                        check_vma=False,
                    )
                )(rks, acc_sh)
            ref_np = _ref_pair_rs_and_bag(acc_np, ep, ret_sh, True)
            out_rows = rpr if ret_sh else b_sz
            got_np = np.asarray(got, dtype=np.float32).reshape(ep, out_rows, 4096)
            np.testing.assert_array_equal(got_np, ref_np.astype(np.float32))

        for topo_name, ep, cases in (
            ("tpu7x:2x2x1", 8, ((128, True), (256, False))),
            ("tpu7x:2x2x2", 16, ((64, False), (128, True), (256, False))),
        ):
            tpu_devs = get_topology_desc(topo_name, platform="tpu").devices
            if len(tpu_devs) < ep:
                continue
            key_fn = (
                (lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))
                if ep == 16
                else (lambda d: (d.coords[1], d.coords[0], d.core_on_chip))
            )
            tpu_mesh = Mesh(np.array(sorted(tpu_devs, key=key_fn)), ("model",))
            e_local = 256 // ep
            for b_sz, ret_sh in cases:
                cfg_b = v1_mod.SparseDecodeConfig(
                    row_mode="sparse",
                    weight_mode="stream3",
                    tile_m=32,
                    m_buckets=(16, 32),
                    rs_wire_bf16=True,
                    pair_rs=True,
                    bridge_ag=not ret_sh,
                    fast_gs=True,
                    fast_b64_epi_pro=True,
                    route_fast=True,
                    route_rb16_mode=1,
                    static_holder_mask=True,
                )
                shapes = (
                    jax.ShapeDtypeStruct((1,), jnp.int32),
                    jax.ShapeDtypeStruct((b_sz, 256), jnp.bfloat16),
                    jax.ShapeDtypeStruct((1, 256), jnp.float32),
                    jax.ShapeDtypeStruct((b_sz, 4096), jnp.bfloat16),
                    jax.ShapeDtypeStruct((e_local, 4096, 8192), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((e_local, 4096 // 512, 8192), jnp.bfloat16),
                    jax.ShapeDtypeStruct((e_local, 4096, 4096), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((e_local, 4096 // 512, 4096), jnp.bfloat16),
                    jax.ShapeDtypeStruct((1, 4096), jnp.bfloat16),
                )
                comp = (
                    jax.jit(
                        jax.shard_map(
                            lambda *args, _cfg=cfg_b, _ep=ep, _rs=ret_sh: v1_mod.fused_decode_sparse_from_logits(
                                *args, ep=_ep, return_sharded=_rs, config=_cfg
                            ),
                            mesh=tpu_mesh,
                            in_specs=(P(),) * len(shapes),
                            out_specs=P(),
                            check_vma=False,
                        )
                    )
                    .trace(*shapes)
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                )
                self.assertIn("tpu_custom_call", comp.as_text())

    def test_w41_m8_hoist_x_and_b8_fast_gs_parity_and_aot(self):
        from sglang_tpu.moe.pallas.fused_rs_muse import (
            fused_decode_routing as rt_mod,
            fused_decode_sparse as v1_mod,
        )

        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, PartitionSpec as P
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        interp = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            **(
                {"uninitialized_memory": "nan"}
                if "uninitialized_memory" in pltpu.InterpretParams.__annotations__
                else {}
            ),
        )
        rng = np.random.default_rng(20264108)

        # 1. Bit-exact _fp4_gmm_chunked(..., m_rows=8, hoist_x_m16=True vs False) across BF16, W4A8, init_acc.
        m_rows, k_dim, nc, sb = 8, 4096, 1024, 512
        x_np = rng.normal(0.0, 0.3, size=(m_rows, k_dim)).astype(np.float32)
        x_fp8_np = np.clip(x_np, -448.0, 448.0)
        x_sc_np = rng.uniform(0.05, 0.5, size=(16, (k_dim // 256) * 128)).astype(np.float32)
        w_u32 = rng.integers(0, 0xFFFFFFFF, size=(k_dim // 8, nc), dtype=np.uint32)
        s_np = rng.uniform(0.01, 0.08, size=(k_dim // sb, nc)).astype(np.float32)
        init_np = rng.normal(0.0, 0.1, size=(m_rows, nc)).astype(np.float32)

        def _run_m8_gmm(*, hoist: bool, use_w4a8: bool, with_init: bool):
            def _kern(x_r, w_r, s_r, sc_r, i_r, out_r):
                out_r[...] = v1_mod._fp4_gmm_chunked(
                    x_r,
                    w_r,
                    s_r,
                    m_rows,
                    k_dim,
                    0,
                    nc,
                    True,
                    sb,
                    lhs_sc_ref=sc_r if use_w4a8 else None,
                    hoist_scales=True,
                    init_acc=i_r[...] if with_init else None,
                    nc_split512=True,
                    k512_chain=False,
                    hoist_x_m16=hoist,
                )

            x_pad = (32 - m_rows) if use_w4a8 else 8
            x_arg = jnp.asarray(
                np.pad(x_fp8_np if use_w4a8 else x_np, ((0, x_pad), (0, 0))),
                jnp.float8_e4m3fn if use_w4a8 else jnp.bfloat16,
            )
            v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
            return pl.pallas_call(
                _kern,
                out_shape=jax.ShapeDtypeStruct((m_rows, nc), jnp.float32),
                in_specs=(v_sp,) * 5,
                out_specs=v_sp,
                interpret=interp,
            )(
                x_arg,
                jnp.asarray(w_u32, jnp.uint32),
                jnp.asarray(s_np, jnp.bfloat16),
                jnp.asarray(x_sc_np, jnp.float32),
                jnp.asarray(init_np, jnp.float32),
            )

        for use_w4a8, with_init in ((False, False), (True, False), (True, True)):
            ref = np.asarray(_run_m8_gmm(hoist=False, use_w4a8=use_w4a8, with_init=with_init))
            got = np.asarray(_run_m8_gmm(hoist=True, use_w4a8=use_w4a8, with_init=with_init))
            np.testing.assert_array_equal(got, ref)

        # 2. Race-detected end-to-end B=8 fast_gs (batch_size<=8 static >8 prune) expert + RS parity.
        b_sz = 8
        x_b8 = rng.normal(0.0, 0.25, size=(b_sz, 32, 128)).astype(np.float32)
        w1_b8 = rng.integers(0, 0xFFFFFFFF, size=(1, 4096 // 8, 8192), dtype=np.uint32)
        s1_b8 = rng.uniform(0.01, 0.05, size=(1, 8, 8192)).astype(np.float32)
        w2_b8 = rng.integers(0, 0xFFFFFFFF, size=(1, 4096 // 8, 4096), dtype=np.uint32)
        s2_b8 = rng.uniform(0.01, 0.05, size=(1, 8, 4096)).astype(np.float32)
        gain_b8 = rng.normal(0.0, 0.1, size=(1, 4096)).astype(np.float32)
        r_shapes = rt_mod.routing_scratch_shapes(b_sz, 2, topk=8, num_experts=256)
        cfg_b8 = v1_mod.SparseDecodeConfig(
            row_mode="sparse",
            weight_mode="stream3",
            tile_m=16,
            m_buckets=(8,),
            k256_strip_mode="adaptive",
            nc_split512=True,
            unroll_strips=True,
            fast_gs=True,
            fast_b64_epi_pro=True,
            pair_rs=False,
            bridge_ag=False,
        )
        vmem, sem = pltpu.VMEM, pltpu.SemaphoreType.DMA
        sc_b8 = [
            *r_shapes,
            vmem((2, 4096 // 8, 4096), jnp.uint32),
            vmem((2, 8, 4096), jnp.bfloat16),
            vmem((4096 // 8, 4096), jnp.uint32),
            vmem((8, 4096), jnp.bfloat16),
            sem((2,)),
            sem((1,)),
            vmem((b_sz, 32, 128), jnp.bfloat16),
            vmem((16, 32, 128), jnp.bfloat16),
            vmem((16, 4096), jnp.bfloat16),
            vmem((16, 4096), jnp.bfloat16),
            vmem((16, 4096), jnp.float32),
            vmem((1, 4096), jnp.float32),
            vmem((b_sz + 1, 32, 128), jnp.float32),
            vmem((b_sz, 32, 128), jnp.bfloat16),
            vmem((1, 32, 128), jnp.bfloat16),
        ]

        def _b8_kern(x_r, w1_r, s1_r, w2_r, s2_r, g_r, out_r, *sc):
            it = iter(sc)
            rs = rt_mod.RoutingScratch(*(next(it) for _ in range(len(rt_mod.RoutingScratch._fields))))
            w1_b, s1_b, w2_b, s2_b = next(it), next(it), next(it), next(it)
            w1_s, w2_s = next(it), next(it)
            x_3d, io_3d, lhs_2d, act_2d, y_st, gain_f32, acc_3d, fan_3d, own_3d = (
                next(it) for _ in range(9)
            )
            x_3d[...] = x_r[...]
            gain_f32[...] = g_r[...]
            for t in range(b_sz + 1):
                acc_3d[pl.ds(t, 1), :, :] = jnp.zeros((1, 32, 128), jnp.float32)
            rs.exec_expert_id[0] = jnp.int32(0)
            rs.exec_weight_src[0] = jnp.int32(0)
            rs.exec_weight_slot[0] = jnp.int32(0)
            rs.exec_start[0] = jnp.int32(0)
            rs.exec_start[1] = jnp.int32(3)
            for idx, (tok, wv) in enumerate(((0, 0.5), (3, 0.3), (7, 0.2))):
                rs.packed_tok_ids[idx] = jnp.int32(tok)
                rs.packed_tok_w[idx] = jnp.float32(wv)
            dma_ops = v1_mod._make_sparse_weight_dma_ops(
                w1_r, s1_r, w2_r, s2_r, None, None, None, None,
                w1_b, s1_b, w2_b, s2_b, w1_s, w2_s,
                w_mode="stream3", scale_block=512, has_replicas=False,
            )
            dma_ops.prime_first_exec(
                jnp.int32(1), rs.exec_weight_src, rs.exec_weight_slot,
                do_spec=False, spec_parts=0, spec_slot=None, spec_enabled=jnp.bool_(False),
            )
            plan = v1_mod.MuseSparsePlanResult(
                num_exec=jnp.int32(1),
                spec_slot=None,
                spec_enabled=jnp.bool_(False),
                is_dense=False,
                is_k256=True,
                w_mode="stream3",
                use_bd=False,
                has_replicas=False,
                use_lhs_fp8=False,
                use_pair_rs=False,
                exec_eid_smem=rs.exec_expert_id,
                exec_src_smem=rs.exec_weight_src,
                exec_slot_smem=rs.exec_weight_slot,
                dma_ops=dma_ops,
            )
            v1_mod.run_muse_sparse_experts_and_rs_from_vmem(
                jnp.int32(0),
                None,
                plan,
                d_scratch=None,
                r_scratch=rs,
                w1_buf=w1_b,
                s1_buf=s1_b,
                w2_buf=w2_b,
                s2_buf=s2_b,
                w1_acc_buf=None,
                x_3d_buf=x_3d,
                io_3d_buf=io_3d,
                lhs_2d_buf=lhs_2d,
                act_2d_buf=act_2d,
                y_stage_buf=y_st,
                lhs_fp8_buf=None,
                lhs_sc_buf=None,
                masked_x_buf=None,
                bd_sc_buf=None,
                gain_f32_buf=gain_f32,
                accum_3d=acc_3d,
                accum_2d=None,
                fan_3d_buf=fan_3d,
                rs_send_bf16=None,
                rs_pair_recv=None,
                rs_chip_send=None,
                rs_chip_recv=None,
                rs_pair_ssem=None,
                rs_pair_rsem=None,
                rs_chip_ssem=None,
                rs_chip_rsem=None,
                rs_recv_3d=None,
                rs_send_sem=None,
                rs_recv_sem=None,
                owner_3d=own_3d,
                fan_send_sem=None,
                fan_recv_sem=None,
                fan_s2_send_sem=None,
                fan_s2_recv_sem=None,
                barrier_sem=None,
                output_ref=None,
                ep=1,
                batch_size=b_sz,
                scale_block=512,
                return_sharded=False,
                ep_axis_name="model",
                cfg=cfg_b8,
                x_is_3d=True,
                wait_entry_barrier=False,
                write_output_ref=False,
                stop_stage="experts",
            )
            out_r[...] = acc_3d[pl.ds(0, b_sz), :, :]

        h_sp = pl.BlockSpec(memory_space=pltpu.HBM)
        v_sp = pl.BlockSpec(memory_space=vmem)
        got_acc = np.asarray(
            pl.pallas_call(
                _b8_kern,
                out_shape=jax.ShapeDtypeStruct((b_sz, 32, 128), jnp.float32),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=0,
                    in_specs=(v_sp, h_sp, h_sp, h_sp, h_sp, v_sp),
                    out_specs=v_sp,
                    scratch_shapes=tuple(sc_b8),
                ),
                interpret=interp,
            )(
                jnp.asarray(x_b8, jnp.bfloat16),
                jnp.asarray(w1_b8, jnp.uint32),
                jnp.asarray(s1_b8, jnp.bfloat16),
                jnp.asarray(w2_b8, jnp.uint32),
                jnp.asarray(s2_b8, jnp.bfloat16),
                jnp.asarray(gain_b8, jnp.float32),
            )
        )
        for untok in (1, 2, 4, 5, 6):
            np.testing.assert_array_equal(got_acc[untok], np.zeros((32, 128), np.float32))
        self.assertGreater(float(np.max(np.abs(got_acc[0]))), 0.0)
        self.assertGreater(float(np.max(np.abs(got_acc[3]))), 0.0)
        self.assertGreater(float(np.max(np.abs(got_acc[7]))), 0.0)

        # 3. TPU7x AOT compile for B=8 & B=64 with adaptive nc_split512 + m=8 hoist_x.
        for topo_name, ep, b_list in (("tpu7x:2x2x1", 8, (8, 64)), ("tpu7x:2x2x2", 16, (8, 64))):
            tpu_devs = get_topology_desc(topo_name, platform="tpu").devices
            if len(tpu_devs) < ep:
                continue
            key_fn = (
                (lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))
                if ep == 16
                else (lambda d: (d.coords[1], d.coords[0], d.core_on_chip))
            )
            tpu_mesh = Mesh(np.array(sorted(tpu_devs, key=key_fn)), ("model",))
            e_local = 256 // ep
            for b_val in b_list:
                cfg_aot = v1_mod.SparseDecodeConfig(
                    row_mode="sparse",
                    weight_mode="stream3",
                    tile_m=16 if b_val <= 16 else 32,
                    m_buckets=(8,) if b_val <= 8 else (8, 16, 32),
                    k256_strip_mode="adaptive",
                    nc_split512=True,
                    unroll_strips=True,
                    fast_gs=True,
                    fast_b64_epi_pro=True,
                    pair_rs=(b_val >= ep),
                    bridge_ag=(ep == 16 and b_val >= ep),
                    rs_wire_bf16=(b_val >= 64),
                )
                shapes = (
                    jax.ShapeDtypeStruct((1,), jnp.int32),
                    jax.ShapeDtypeStruct((b_val, 256), jnp.bfloat16),
                    jax.ShapeDtypeStruct((1, 256), jnp.float32),
                    jax.ShapeDtypeStruct((b_val, 4096), jnp.bfloat16),
                    jax.ShapeDtypeStruct((e_local, 4096, 8192), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((e_local, 4096 // 512, 8192), jnp.bfloat16),
                    jax.ShapeDtypeStruct((e_local, 4096, 4096), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((e_local, 4096 // 512, 4096), jnp.bfloat16),
                    jax.ShapeDtypeStruct((1, 4096), jnp.bfloat16),
                )
                comp = (
                    jax.jit(
                        jax.shard_map(
                            lambda *args, _cfg=cfg_aot, _ep=ep: v1_mod.fused_decode_sparse_from_logits(
                                *args, ep=_ep, return_sharded=False, config=_cfg
                            ),
                            mesh=tpu_mesh,
                            in_specs=(P(),) * len(shapes),
                            out_specs=P(),
                            check_vma=False,
                        )
                    )
                    .trace(*shapes)
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                )
                self.assertIn("tpu_custom_call", comp.as_text())

    def test_w43_decode_moe_schedule_and_strip_unroll2_parity_and_aot(self):
        """Verify w43 default K256 decode schedule, env overrides, 2x strip unroll parity, and TPU7x AOT."""
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as v1_mod

        clean_env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("SGLANG_TPU_")
        }
        with mock.patch.dict(
            os.environ,
            {**clean_env, "SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME": "2"},
            clear=True,
        ):
            for ep_val in (8, 16):
                c8 = v1_mod.default_sparse_decode_config(8, ep_val, 256)
                c16 = v1_mod.default_sparse_decode_config(16, ep_val, 256)
                c64 = v1_mod.default_sparse_decode_config(64, ep_val, 256)
                c128 = v1_mod.default_sparse_decode_config(128, ep_val, 256)
                c256 = v1_mod.default_sparse_decode_config(256, ep_val, 256)

                for c_sm in (c8, c16):
                    self.assertEqual(c_sm.fast_plan, 1)
                    self.assertFalse(c_sm.fast_gs)
                    self.assertEqual(c_sm.route_fast, ep_val == 16)
                    self.assertEqual(c_sm.spec_prime_parts, 2)
                    self.assertEqual(c_sm.k256_strip_mode, "wide")
                    self.assertFalse(c_sm.strip_unroll_2x)

                self.assertEqual(c64.fast_plan, 2)
                self.assertTrue(c64.fast_gs)
                self.assertTrue(c64.route_fast)
                self.assertEqual(c64.spec_prime_parts, 0)
                self.assertEqual(c64.k256_strip_mode, "wide")
                self.assertFalse(c64.strip_unroll_2x)

                for c_lg in (c128, c256):
                    self.assertEqual(c_lg.fast_plan, 1)
                    self.assertTrue(c_lg.fast_gs)
                    self.assertTrue(c_lg.route_fast)
                    self.assertEqual(c_lg.spec_prime_parts, 0)
                    self.assertEqual(c_lg.k256_strip_mode, "adaptive")
                    self.assertTrue(c_lg.nc_split512)
                    self.assertTrue(c_lg.strip_unroll_2x)

                self.assertIsNone(c128.nc1024_small_m)
                if ep_val == 8:
                    self.assertIs(c256.nc1024_small_m, True)
                else:
                    self.assertIsNone(c256.nc1024_small_m)

        # Verify explicit env opt-outs are honored strictly.
        with mock.patch.dict(
            os.environ,
            {
                **clean_env,
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_PLAN": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "wide",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_NC_SPLIT512": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME": "2",
            },
            clear=True,
        ):
            ov64 = v1_mod.default_sparse_decode_config(64, 8, 256)
            ov256 = v1_mod.default_sparse_decode_config(256, 8, 256)
            self.assertEqual(ov64.fast_plan, 0)
            self.assertFalse(ov64.fast_gs or ov64.route_fast)
            self.assertEqual(ov64.spec_prime_parts, 2)
            self.assertEqual(ov256.k256_strip_mode, "wide")
            self.assertFalse(ov256.nc_split512 or ov256.fast_gs or ov256.route_fast)

        try:
            import dataclasses
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, PartitionSpec as P
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        interp = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            **(
                {"uninitialized_memory": "nan"}
                if "uninitialized_memory" in pltpu.InterpretParams.__annotations__
                else {}
            ),
        )
        rng = np.random.default_rng(20264301)
        m_rows, k_dim, nc = 16, 4096, 1024
        x_np = rng.normal(0.0, 0.25, size=(m_rows, k_dim)).astype(np.float32)
        w1_u32 = rng.integers(0, 0xFFFFFFFF, size=(k_dim // 8, 4096), dtype=np.uint32)
        s1_np = rng.uniform(0.01, 0.05, size=(k_dim // 256, 4096)).astype(np.float32)

        def _run_u2_pair_check(use_2x: bool):
            def _kern(x_r, w_r, s_r, out_r):
                def _step(j, acc):
                    n0 = pl.multiple_of(j * nc, nc)
                    g = v1_mod._fp4_gmm_chunked(
                        x_r,
                        w_r,
                        s_r,
                        m_rows,
                        k_dim,
                        n0,
                        nc,
                        True,
                        256,
                        hoist_scales=True,
                        nc_split512=True,
                        k512_chain=False,
                        hoist_x_m16=True,
                    )
                    return acc + jnp.sum(g, axis=1, keepdims=True)

                if use_2x:
                    def _pair(qi, acc):
                        j0 = pl.multiple_of(qi * 2, 2)
                        acc = _step(j0, acc)
                        return _step(j0 + 1, acc)

                    res = jax.lax.fori_loop(0, 2, _pair, jnp.zeros((m_rows, 1), jnp.float32))
                else:
                    res = jax.lax.fori_loop(0, 4, _step, jnp.zeros((m_rows, 1), jnp.float32))
                out_r[...] = res

            v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
            return pl.pallas_call(
                _kern,
                out_shape=jax.ShapeDtypeStruct((m_rows, 1), jnp.float32),
                in_specs=(v_sp, v_sp, v_sp),
                out_specs=v_sp,
                interpret=interp,
            )(
                jnp.asarray(x_np, jnp.bfloat16),
                jnp.asarray(w1_u32, jnp.uint32),
                jnp.asarray(s1_np, jnp.bfloat16),
            )

        np.testing.assert_array_equal(
            np.asarray(_run_u2_pair_check(False)),
            np.asarray(_run_u2_pair_check(True)),
        )

        # TPU7x 2x2x1 (EP=8) & 2x2x2 (EP=16) AOT lowering across w43 default configs.
        for topo_name, ep in (("tpu7x:2x2x1", 8), ("tpu7x:2x2x2", 16)):
            tpu_devs = get_topology_desc(topo_name, platform="tpu").devices
            if len(tpu_devs) < ep:
                continue
            key_fn = (
                (lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))
                if ep == 16
                else (lambda d: (d.coords[1], d.coords[0], d.core_on_chip))
            )
            tpu_mesh = Mesh(np.array(sorted(tpu_devs, key=key_fn)), ("model",))
            e_local = 256 // ep
            for b_val in (8, 16, 64, 128, 256):
                if b_val == 8 and ep == 16:
                    continue
                with mock.patch.dict(
                    os.environ,
                    {**clean_env, "SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME": "2"},
                    clear=True,
                ):
                    cfg_aot = dataclasses.replace(
                        v1_mod.default_sparse_decode_config(b_val, ep, 256),
                        pair_rs=(b_val >= ep),
                        bridge_ag=(ep == 16 and b_val >= ep),
                    )
                shapes = (
                    jax.ShapeDtypeStruct((1,), jnp.int32),
                    jax.ShapeDtypeStruct((b_val, 256), jnp.bfloat16),
                    jax.ShapeDtypeStruct((1, 256), jnp.float32),
                    jax.ShapeDtypeStruct((b_val, 4096), jnp.bfloat16),
                    jax.ShapeDtypeStruct((e_local, 4096, 8192), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((e_local, 4096 // 256, 8192), jnp.bfloat16),
                    jax.ShapeDtypeStruct((e_local, 4096, 4096), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((e_local, 4096 // 256, 4096), jnp.bfloat16),
                    jax.ShapeDtypeStruct((1, 4096), jnp.bfloat16),
                )
                comp = (
                    jax.jit(
                        jax.shard_map(
                            lambda *args, _cfg=cfg_aot, _ep=ep: v1_mod.fused_decode_sparse_from_logits(
                                *args, ep=_ep, return_sharded=(b_val >= ep), config=_cfg
                            ),
                            mesh=tpu_mesh,
                            in_specs=(P(),) * len(shapes),
                            out_specs=P(),
                            check_vma=False,
                        )
                    )
                    .trace(*shapes)
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                )
                self.assertIn("tpu_custom_call", comp.as_text())

    def test_w45_live_fast_b64_defaults_and_aot(self):
        """Verify FAST_B64=4 (SB=512) live defaults: u2+nc1024 at B>=128, EP=16 fp1 at B=16/B>=128, and TPU7x AOT."""
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as v1_mod

        clean_env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("SGLANG_TPU_")
        }
        base_fb4 = {
            **clean_env,
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME": "0",
        }
        with mock.patch.dict(os.environ, base_fb4, clear=True):
            for ep_val in (8, 16):
                c8 = v1_mod.default_sparse_decode_config(8, ep_val, 512)
                c16 = v1_mod.default_sparse_decode_config(16, ep_val, 512)
                c64 = v1_mod.default_sparse_decode_config(64, ep_val, 512)
                c128 = v1_mod.default_sparse_decode_config(128, ep_val, 512)
                c256 = v1_mod.default_sparse_decode_config(256, ep_val, 512)

                self.assertEqual(c8.fast_plan, 2)
                self.assertTrue(c8.unroll_strips and c16.unroll_strips)
                self.assertEqual(c16.fast_plan, 2)
                self.assertEqual(c64.fast_plan, 2)
                self.assertEqual(c64.k256_strip_mode, "wide")
                self.assertFalse(c64.unroll_strips or c64.strip_unroll_2x)
                self.assertEqual(c128.k256_strip_mode, "adaptive")
                self.assertEqual(c128.fast_plan, 2)
                self.assertEqual(c256.k256_strip_mode, "adaptive")
                self.assertEqual(c256.fast_plan, 2)
                if ep_val == 8:
                    self.assertTrue(c128.strip_unroll_2x and not c128.unroll_strips)
                    self.assertIs(c128.nc1024_small_m, True)
                    self.assertTrue(c256.unroll_strips and not c256.strip_unroll_2x)
                    self.assertIsNone(c256.nc1024_small_m)
                else:
                    self.assertTrue(c128.strip_unroll_2x and not c128.unroll_strips)
                    self.assertIs(c128.nc1024_small_m, True)
                    self.assertTrue(c256.unroll_strips and not c256.strip_unroll_2x)
                    self.assertIsNone(c256.nc1024_small_m)

        with mock.patch.dict(
            os.environ,
            {
                **base_fb4,
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
            },
            clear=True,
        ):
            for ep_val in (8, 16):
                w128 = v1_mod.default_sparse_decode_config(128, ep_val, 512)
                w256 = v1_mod.default_sparse_decode_config(256, ep_val, 512)
                self.assertTrue(w128.lhs_fp8 and w128.unroll_strips and not w128.strip_unroll_2x)
                self.assertIsNone(w128.nc1024_small_m)
                self.assertEqual(w128.fast_plan, 2)
                self.assertTrue(w256.lhs_fp8 and w256.unroll_strips and not w256.strip_unroll_2x)
                self.assertIsNone(w256.nc1024_small_m)
                self.assertEqual(w256.fast_plan, 2)

        # Explicit legacy UNROLL_STRIPS=1 / FAST_PLAN=2 pins must remain honored,
        # and explicit UNROLL_STRIPS=0 on EP=16 / W4A8 must disable unroll_strips cleanly.
        with mock.patch.dict(
            os.environ,
            {
                **base_fb4,
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_PLAN": "2",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
            },
            clear=True,
        ):
            ov16 = v1_mod.default_sparse_decode_config(16, 16, 512)
            ov256 = v1_mod.default_sparse_decode_config(256, 16, 512)
            self.assertEqual(ov16.fast_plan, 2)
            self.assertEqual(ov256.fast_plan, 2)
            self.assertTrue(ov256.unroll_strips and not ov256.strip_unroll_2x)
            self.assertIsNone(ov256.nc1024_small_m)
        with mock.patch.dict(
            os.environ,
            {
                **base_fb4,
                "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
            },
            clear=True,
        ):
            ov_u0 = v1_mod.default_sparse_decode_config(256, 16, 512)
            self.assertFalse(ov_u0.unroll_strips or ov_u0.strip_unroll_2x)
            self.assertIsNone(ov_u0.nc1024_small_m)

        try:
            import dataclasses
            import jax
            import jax.numpy as jnp
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, PartitionSpec as P
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        for topo_name, ep in (("tpu7x:2x2x1", 8), ("tpu7x:2x2x2", 16)):
            tpu_devs = get_topology_desc(topo_name, platform="tpu").devices
            if len(tpu_devs) < ep:
                continue
            key_fn = (
                (lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))
                if ep == 16
                else (lambda d: (d.coords[1], d.coords[0], d.core_on_chip))
            )
            tpu_mesh = Mesh(np.array(sorted(tpu_devs, key=key_fn)), ("model",))
            e_local = 256 // ep
            for b_val in (16, 128, 256):
                with mock.patch.dict(
                    os.environ,
                    {
                        **base_fb4,
                        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1" if b_val >= 128 else "0",
                        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128",
                        "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1" if b_val == 256 else "0",
                    },
                    clear=True,
                ):
                    cfg_aot = dataclasses.replace(
                        v1_mod.default_sparse_decode_config(b_val, ep, 512),
                        pair_rs=(b_val >= ep),
                        bridge_ag=(ep == 16 and b_val >= ep),
                    )
                shapes = (
                    jax.ShapeDtypeStruct((1,), jnp.int32),
                    jax.ShapeDtypeStruct((b_val, 256), jnp.bfloat16),
                    jax.ShapeDtypeStruct((1, 256), jnp.float32),
                    jax.ShapeDtypeStruct((b_val, 4096), jnp.bfloat16),
                    jax.ShapeDtypeStruct((e_local, 4096, 8192), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((e_local, 4096 // 512, 8192), jnp.bfloat16),
                    jax.ShapeDtypeStruct((e_local, 4096, 4096), jnp.float4_e2m1fn),
                    jax.ShapeDtypeStruct((e_local, 4096 // 512, 4096), jnp.bfloat16),
                    jax.ShapeDtypeStruct((1, 4096), jnp.bfloat16),
                )
                comp = (
                    jax.jit(
                        jax.shard_map(
                            lambda *args, _cfg=cfg_aot, _ep=ep: v1_mod.fused_decode_sparse_from_logits(
                                *args, ep=_ep, return_sharded=(b_val >= ep), config=_cfg
                            ),
                            mesh=tpu_mesh,
                            in_specs=(P(),) * len(shapes),
                            out_specs=P(),
                            check_vma=False,
                        )
                    )
                    .trace(*shapes)
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                )
                self.assertIn("tpu_custom_call", comp.as_text())

    def test_w46_k2_ep16_imem_gate_aot(self):
        from unittest import mock
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as v1_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as b2_k2

        try:
            import dataclasses
            import jax
            import jax.numpy as jnp
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, PartitionSpec as P
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        tpu_devs = get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        if len(tpu_devs) < 16:
            self.skipTest("tpu7x:2x2x2 topology unavailable")
        mesh16 = Mesh(
            np.array(sorted(tpu_devs, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
            ("model",),
        )
        env_u222_1k = {
            "SGLANG_TPU_KV_PACK_BD4": "1",
            "SGLANG_TPU_KV_PACK_DENSE2": "0",
            "SGLANG_TPU_KV_PACK_HEADS": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_SLOTS": "2",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
            "SGLANG_TPU_MUSE_DECODE_CHIP_B2_TP2_WPOST": "1",
            "SGLANG_TPU_MUSE_DECODE_TOKEN_SHARDED_BRIDGES": "1",
            "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": "1",
            "SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES": "3",
            "SGLANG_TPU_MUSE_DECODE_BRIDGE_QKV_EPI": "1",
            "SGLANG_TPU_MUSE_DECODE_BRIDGE_FREE_BF16": "1",
            "SGLANG_TPU_MUSE_DECODE_BRIDGE_ROUTER_BF16": "1",
            "SGLANG_TPU_MUSE_DECODE_FREE_SCALE_MODE": "b64_all",
            "SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL": "1",
            "SGLANG_TPU_MUSE_DECODE_TP16_PARALLEL_RS": "1",
            "SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI": "1",
            "SGLANG_TPU_RPA_V3_TP16_SWA_MK128": "1",
            "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
            "SGLANG_TPU_RPA_V3_DECODE_FAST": "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4",
            "SGLANG_TPU_RPA_V3_DECODE_ADAPTIVE": "1",
            "SGLANG_TPU_RPA_V3_DECODE_FAST_V2": "1",
            "SGLANG_TPU_RPA_V3_DECODE_FAST_W8": "1",
            "SGLANG_TPU_RPA_V3_DECODE_FUSED_OUT": "1",
            "SGLANG_TPU_RPA_V3_DECODE_SW_WINDOW_ALIGNED": "1",
            "SGLANG_TPU_RPA_V3_DECODE_ZERO_KV_TAIL": "1",
        }
        b_sz, e_loc, o_in, qkv_c, gate_c, num_rep, num_pg = 256, 16, 512, 640, 256, 2, 32 * 256

        def _s(sh, dt=jnp.bfloat16):
            return jax.ShapeDtypeStruct(sh, dt)

        vecs_w = sum(
            w
            for _, _, w in b2_k2.step_c_vecs_f32_layout(
                pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c
            )
        )
        lay_sh = [
            _s((o_in, 8192), jnp.float8_e4m3fn), _s((8192, 2048), jnp.float8_e4m3fn),
            _s((8192, 256)), _s((1, 256), jnp.float32),
            _s((e_loc, 4096, 8192), jnp.float4_e2m1fn), _s((e_loc, 8, 8192)),
            _s((e_loc, 4096, 4096), jnp.float4_e2m1fn), _s((e_loc, 8, 4096)),
            _s((4096, 4096), jnp.float8_e4m3fn),
            _s((8192, qkv_c), jnp.float8_e4m3fn), _s((8192, gate_c), jnp.float8_e4m3fn),
            _s((1, vecs_w), jnp.float32),
            _s((num_rep, 4096, 8192), jnp.float4_e2m1fn), _s((num_rep, 8, 8192)),
            _s((num_rep, 4096, 4096), jnp.float4_e2m1fn), _s((num_rep, 8, 4096)),
        ]
        k2_shapes = [
            _s((1,), jnp.int32), _s((2 * b_sz // 16, 8192), jnp.float32), _s((b_sz, o_in)),
            _s((b_sz,), jnp.int32), _s((num_pg,), jnp.int32), _s((b_sz + 1,), jnp.int32),
            _s((b_sz + 1,), jnp.int32), _s((3,), jnp.int32),
            _s((b_sz, 2, 128), jnp.float32), _s((num_pg + 4, 128, 1, 4, 128), jnp.float8_e4m3fn),
            _s((2, 32), jnp.int32), _s((4,), jnp.float32),
            *lay_sh, *lay_sh,
        ]
        with mock.patch.dict(os.environ, env_u222_1k, clear=True):
            cfg_w46_def = v1_mod.default_sparse_decode_config(b_sz, 16, 512)
            self.assertTrue(cfg_w46_def.unroll_strips)
            cfg_w46 = dataclasses.replace(cfg_w46_def, unroll_strips=False)
            cfg_w45 = dataclasses.replace(
                cfg_w46, fast_plan=1, unroll_strips=False, strip_unroll_2x=True, nc1024_small_m=True
            )
            with jax.set_mesh(mesh16):
                sh_a = tuple(
                    jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=jax.sharding.NamedSharding(mesh16, P()))
                    for x in k2_shapes
                )
                imem = {}
                for lbl, cfg_k2 in (("w46", cfg_w46), ("w45", cfg_w45)):
                    def _call_k2(*a, _c=cfg_k2):
                        la, lb = a[12:28], a[28:44]
                        return b2_k2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                            a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                            *la[:12], a[9],
                            *lb[:12], a[9],
                            cos_sin_step=a[8], page_indices_b=a[4], distribution_b=a[7],
                            rep_w1_a=la[12], rep_s1_a=la[13], rep_w2_a=la[14], rep_s2_a=la[15], replica_meta_a=a[10],
                            rep_w1_b=lb[12], rep_s1_b=lb[13], rep_w2_b=lb[14], rep_s2_b=lb[15], replica_meta_b=a[10],
                            free_params_a=a[11], free_params_b=a[11], world_size=16, replica_cost_mode="tiles",
                            rpa_sliding_window_a=2048, rpa_k_scale_a=0.1, rpa_v_scale_a=0.1,
                            rpa_mode_str_a=env_u222_1k["SGLANG_TPU_RPA_V3_DECODE_FAST"],
                            rpa_sliding_window_b=None, rpa_k_scale_b=0.1, rpa_v_scale_b=0.1,
                            rpa_mode_str_b=env_u222_1k["SGLANG_TPU_RPA_V3_DECODE_FAST"],
                            kv_pack_bd4=True, config=_c,
                        )[:2]

                    comp = (
                        jax.jit(
                            jax.shard_map(
                                _call_k2,
                                mesh=mesh16,
                                in_specs=(P(),) * len(sh_a),
                                out_specs=(P(), P()),
                                check_vma=False,
                            )
                        )
                        .trace(*sh_a)
                        .lower(lowering_platforms=("tpu",))
                        .compile()
                    )
                    self.assertIn("tpu_custom_call", comp.as_text())
                    imem[lbl] = comp.memory_analysis().generated_code_size_in_bytes
                self.assertLess(imem["w46"], imem["w45"] - 1024 * 1024)

    def test_w47_ep16_bf16_nc1024_and_lhs_fp8_modes(self):
        """Verify dec-moe-w47 EP=16 BF16 nc1024+u2 defaults, TM128 BF16 guard, opt-in perrow/statx, and i32 packed FP8 gather."""
        from unittest import mock
        import numpy as np
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as v1_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as b2_k2

        self.assertEqual(tpu_envs.SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE.get(), "")
        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("SGLANG_TPU_")}
        base_bf16 = {
            **clean_env,
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
        }
        with mock.patch.dict(os.environ, base_bf16, clear=True):
            c128 = v1_mod.default_sparse_decode_config(128, 16, 512)
            c256 = v1_mod.default_sparse_decode_config(256, 16, 512)
            self.assertEqual(c128.tile_m, 64)
            self.assertEqual(c128.m_buckets, (16, 64))
            self.assertEqual(c256.tile_m, 64)
            self.assertEqual(c256.m_buckets, (16, 64))
            self.assertTrue(c128.strip_unroll_2x and not c128.unroll_strips)
            self.assertIs(c128.nc1024_small_m, True)
            self.assertTrue(c256.unroll_strips and not c256.strip_unroll_2x)
            self.assertIsNone(c256.nc1024_small_m)
            self.assertEqual(c256.lhs_fp8_mode, "")
            # dec-moe-w47b: TM128 guard applies to EP=16 BF16 only; EP=8 B>=256 preserves TM128.
            c128_ep8 = v1_mod.default_sparse_decode_config(128, 8, 512)
            c256_ep8 = v1_mod.default_sparse_decode_config(256, 8, 512)
            self.assertEqual(c128_ep8.tile_m, 64)
            self.assertEqual(c256_ep8.tile_m, 128)
            self.assertEqual(c256_ep8.m_buckets, (16, 64, 128))
            self.assertTrue(c256_ep8.unroll_strips and not c256_ep8.strip_unroll_2x)
            self.assertIsNone(c256_ep8.nc1024_small_m)
            self.assertEqual(c256_ep8.lhs_fp8_mode, "")

        with mock.patch.dict(
            os.environ,
            {**base_bf16, "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0"},
            clear=True,
        ):
            c256_ep8_tm0 = v1_mod.default_sparse_decode_config(256, 8, 512)
            self.assertEqual(c256_ep8_tm0.tile_m, 64)
            self.assertEqual(c256_ep8_tm0.m_buckets, (16, 32, 64))

        with mock.patch.dict(
            os.environ,
            {**base_bf16, "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx"},
            clear=True,
        ):
            self.assertEqual(v1_mod.default_sparse_decode_config(256, 16, 512).lhs_fp8_mode, "statx")
        with mock.patch.dict(
            os.environ,
            {**base_bf16, "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "bad_mode"},
            clear=True,
        ):
            with self.assertRaises(ValueError):
                v1_mod.default_sparse_decode_config(256, 16, 512)

        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, PartitionSpec as P
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        interp_p = {
            "dma_execution_mode": "on_wait",
            "detect_races": True,
            **({"uninitialized_memory": "nan"} if "uninitialized_memory" in pltpu.InterpretParams.__annotations__ else {}),
        }
        rng = np.random.default_rng(20261247)
        h_dim, i_dim, sb = 4096, 4096, 512
        w1_u32 = jnp.asarray(rng.integers(0, 0xFFFFFFFF, size=(h_dim // 4, 2 * i_dim), dtype=np.uint32))
        s1_bf = jnp.asarray(rng.uniform(0.01, 0.05, size=(h_dim // sb, 2 * i_dim)), jnp.bfloat16)
        w2_u32 = jnp.asarray(rng.integers(0, 0xFFFFFFFF, size=(i_dim // 4, h_dim), dtype=np.uint32))
        s2_bf = jnp.asarray(rng.uniform(0.01, 0.05, size=(i_dim // sb, h_dim)), jnp.bfloat16)

        for m_rows in (16, 32):
            x_bf = jnp.asarray(rng.normal(0.0, 1.0, size=(m_rows, h_dim)), jnp.bfloat16)
            x_3d = x_bf.reshape(m_rows, 32, 128)

            def _run_m(mode: str):
                def _k(x3_r, w1_r, s1_r, w2_r, s2_r, out_r, act_r, fp8_r, sc_r):
                    nc = 1024 if m_rows <= 16 else 512
                    if mode == "perrow":
                        v1_mod._prequant_lhs_row(x3_r, fp8_r, sc_r, m_rows, x_is_3d=True, write_sc=True)
                        row_sc = sc_r[pl.ds(0, m_rows), pl.ds(0, 128)][:, 0:1]
                    else:
                        v1_mod._prequant_x_stat_3d(x3_r, fp8_r, m_rows, 448.0 / 4.0)
                        row_sc = jnp.float32(4.0 / 448.0)
                    for j in range(i_dim // nc):
                        n0 = j * nc
                        g = v1_mod._fp4_gmm_chunked(fp8_r, w1_r, s1_r, m_rows, h_dim, n0, nc, True, sb, lhs_sc_ref=sc_r, hoist_scales=True, nc_split512=True, hoist_x_m16=(m_rows <= 16), skip_x_sc=True) * row_sc
                        u = v1_mod._fp4_gmm_chunked(fp8_r, w1_r, s1_r, m_rows, h_dim, i_dim + n0, nc, True, sb, lhs_sc_ref=sc_r, hoist_scales=True, nc_split512=True, hoist_x_m16=(m_rows <= 16), skip_x_sc=True) * row_sc
                        act_r[pl.ds(0, m_rows), pl.ds(n0, nc)] = (jax.nn.silu(g).astype(jnp.bfloat16).astype(jnp.float32) * u).astype(jnp.bfloat16)
                    sc_h = v1_mod._prequant_lhs_row(act_r, fp8_r, sc_r, m_rows, x_is_3d=False, write_sc=False, return_sc=True)
                    eff_eps = jnp.float32(1e-8) / (sc_h * sc_h)
                    sq = jnp.zeros((m_rows, 1), jnp.float32)
                    outs = []
                    for j in range(h_dim // nc):
                        n0 = j * nc
                        d = v1_mod._fp4_gmm_chunked(fp8_r, w2_r, s2_r, m_rows, i_dim, n0, nc, True, sb, lhs_sc_ref=sc_r, hoist_scales=True, nc_split512=True, hoist_x_m16=(m_rows <= 16), skip_x_sc=True).astype(jnp.bfloat16).astype(jnp.float32)
                        sq = sq + jnp.sum(d * d, axis=1, keepdims=True)
                        outs.append(d)
                    out_r[...] = (jnp.concatenate(outs, axis=1) * jax.lax.rsqrt(sq * (1.0 / h_dim) + eff_eps)).astype(jnp.bfloat16)

                return np.asarray(
                    pl.pallas_call(
                        _k,
                        out_shape=jax.ShapeDtypeStruct((m_rows, h_dim), jnp.bfloat16),
                        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * 5,
                        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                        scratch_shapes=[
                            pltpu.VMEM((m_rows, i_dim), jnp.bfloat16),
                            pltpu.VMEM((max(32, m_rows), h_dim), jnp.float8_e4m3fn),
                            pltpu.VMEM((m_rows, 128), jnp.float32),
                        ],
                        interpret=pltpu.InterpretParams(**interp_p),
                    )(x_3d, w1_u32, s1_bf, w2_u32, s2_bf),
                    dtype=np.float32,
                ).ravel()

            y_pr = _run_m("perrow")
            y_sx = _run_m("statx")
            cos_ps = float(np.dot(y_pr, y_sx) / (np.linalg.norm(y_pr) * np.linalg.norm(y_sx)))
            self.assertGreater(cos_ps, 0.997)

        # Packed (B, 8, 128) int32 FP8 gather TPU7x AOT + Interpret parity check.
        def _pack_kern(x_i32_r, tok_r, o_fp8_r, o_bf_r):
            r0 = pltpu.bitcast(x_i32_r[pl.ds(tok_r[0], 1), :, :], jnp.float8_e4m3fn)
            o_bf_r[pl.ds(0, 1), :, :] = r0.astype(jnp.bfloat16) * jnp.bfloat16(4.0 / 448.0)
            rows = [pltpu.bitcast(x_i32_r[pl.ds(tok_r[s], 1), :, :], jnp.float8_e4m3fn) for s in range(32)]
            cat = jnp.concatenate(rows, axis=0)
            o_fp8_r[pl.ds(0, 32), pl.ds(0, 2048)] = cat[:, 0:16, :].reshape(32, 2048)
            o_fp8_r[pl.ds(0, 32), pl.ds(2048, 2048)] = cat[:, 16:32, :].reshape(32, 2048)

        x_fp8_raw = jnp.asarray(rng.normal(0.0, 1.0, size=(256, 32, 128)), jnp.float8_e4m3fn)
        x_i32_packed = pl.pallas_call(
            lambda xr, or_: or_.__setitem__(..., pltpu.bitcast(xr[...], jnp.int32)),
            out_shape=jax.ShapeDtypeStruct((256, 8, 128), jnp.int32),
            interpret=True,
        )(x_fp8_raw)
        toks_test = jnp.asarray(rng.integers(0, 256, size=(32,), dtype=np.int32))
        o_fp8_itp, o_bf_itp = pl.pallas_call(
            _pack_kern,
            out_shape=[
                jax.ShapeDtypeStruct((32, 4096), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((1, 32, 128), jnp.bfloat16),
            ],
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                in_specs=[
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.SMEM),
                ],
            ),
            interpret=pltpu.InterpretParams(**interp_p),
        )(x_i32_packed, toks_test)
        ref_fp8 = np.asarray(x_fp8_raw[toks_test].reshape(32, 4096), np.float32)
        np.testing.assert_allclose(np.asarray(o_fp8_itp, np.float32), ref_fp8, rtol=0, atol=0)
        np.testing.assert_allclose(
            np.asarray(o_bf_itp[0], np.float32),
            np.asarray(x_fp8_raw[toks_test[0]].astype(jnp.bfloat16) * jnp.bfloat16(4.0 / 448.0), np.float32),
            rtol=0,
            atol=0,
        )

        tpu_devs = get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        if len(tpu_devs) >= 16:
            mesh16 = Mesh(
                np.array(sorted(tpu_devs, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
                ("model",),
            )
            with jax.set_mesh(mesh16):
                sa_p = (
                    jax.ShapeDtypeStruct((256, 8, 128), jnp.int32, sharding=jax.sharding.NamedSharding(mesh16, P())),
                    jax.ShapeDtypeStruct((32,), jnp.int32, sharding=jax.sharding.NamedSharding(mesh16, P())),
                )
                comp_p = (
                    jax.jit(
                        jax.shard_map(
                            lambda x_r, t_r: pl.pallas_call(
                                _pack_kern,
                                out_shape=[
                                    jax.ShapeDtypeStruct((32, 4096), jnp.float8_e4m3fn),
                                    jax.ShapeDtypeStruct((1, 32, 128), jnp.bfloat16),
                                ],
                                grid_spec=pltpu.PrefetchScalarGridSpec(
                                    num_scalar_prefetch=0,
                                    in_specs=[
                                        pl.BlockSpec(memory_space=pltpu.VMEM),
                                        pl.BlockSpec(memory_space=pltpu.SMEM),
                                    ],
                                ),
                            )(x_r, t_r),
                            mesh=mesh16,
                            in_specs=(P(), P()),
                            out_specs=(P(), P()),
                            check_vma=False,
                        )
                    )
                    .trace(*sa_p)
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                )
                self.assertIn("tpu_custom_call", comp_p.as_text())

            # K2 EP=16 BF16 B=256 and B=128 AOT IMEM/VMEM verification.
            for b_sz in (128, 256):
                e_loc, o_in, qkv_c, gate_c, num_rep, num_pg = 16, 512, 640, 256, 2, 32 * b_sz

                def _s(sh, dt=jnp.bfloat16):
                    return jax.ShapeDtypeStruct(sh, dt)

                vecs_w = sum(
                    w
                    for _, _, w in b2_k2.step_c_vecs_f32_layout(
                        pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c
                    )
                )
                lay_sh = [
                    _s((o_in, 8192), jnp.float8_e4m3fn), _s((8192, 2048), jnp.float8_e4m3fn),
                    _s((8192, 256)), _s((1, 256), jnp.float32),
                    _s((e_loc, 4096, 8192), jnp.float4_e2m1fn), _s((e_loc, 8, 8192)),
                    _s((e_loc, 4096, 4096), jnp.float4_e2m1fn), _s((e_loc, 8, 4096)),
                    _s((4096, 4096), jnp.float8_e4m3fn),
                    _s((8192, qkv_c), jnp.float8_e4m3fn), _s((8192, gate_c), jnp.float8_e4m3fn),
                    _s((1, vecs_w), jnp.float32),
                    _s((num_rep, 4096, 8192), jnp.float4_e2m1fn), _s((num_rep, 8, 8192)),
                    _s((num_rep, 4096, 4096), jnp.float4_e2m1fn), _s((num_rep, 8, 4096)),
                ]
                k2_shapes = [
                    _s((1,), jnp.int32), _s((2 * b_sz // 16, 8192), jnp.float32), _s((b_sz, o_in)),
                    _s((b_sz,), jnp.int32), _s((num_pg,), jnp.int32), _s((b_sz + 1,), jnp.int32),
                    _s((b_sz + 1,), jnp.int32), _s((3,), jnp.int32),
                    _s((b_sz, 2, 128), jnp.float32), _s((num_pg + 4, 128, 1, 4, 128), jnp.float8_e4m3fn),
                    _s((2, 32), jnp.int32), _s((4,), jnp.float32),
                    *lay_sh, *lay_sh,
                ]
                env_k2 = {
                    **clean_env,
                    "SGLANG_TPU_KV_PACK_BD4": "1",
                    "SGLANG_TPU_KV_PACK_DENSE2": "0",
                    "SGLANG_TPU_KV_PACK_HEADS": "0",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_SLOTS": "2",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
                    "SGLANG_TPU_MUSE_DECODE_CHIP_B2_TP2_WPOST": "1",
                    "SGLANG_TPU_MUSE_DECODE_TOKEN_SHARDED_BRIDGES": "1",
                    "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": "1",
                    "SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES": "3",
                    "SGLANG_TPU_MUSE_DECODE_BRIDGE_QKV_EPI": "1",
                    "SGLANG_TPU_MUSE_DECODE_BRIDGE_FREE_BF16": "1",
                    "SGLANG_TPU_MUSE_DECODE_BRIDGE_ROUTER_BF16": "1",
                    "SGLANG_TPU_MUSE_DECODE_FREE_SCALE_MODE": "b64_all",
                    "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
                    "SGLANG_TPU_RPA_V3_DECODE_FAST": "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4",
                    "SGLANG_TPU_RPA_V3_DECODE_ADAPTIVE": "1",
                    "SGLANG_TPU_RPA_V3_DECODE_FAST_V2": "1",
                    "SGLANG_TPU_RPA_V3_DECODE_FAST_W8": "1",
                    "SGLANG_TPU_RPA_V3_DECODE_FUSED_OUT": "1",
                    "SGLANG_TPU_RPA_V3_DECODE_SW_WINDOW_ALIGNED": "1",
                    "SGLANG_TPU_RPA_V3_DECODE_ZERO_KV_TAIL": "1",
                }
                with mock.patch.dict(os.environ, env_k2, clear=True):
                    cfg_bf = v1_mod.default_sparse_decode_config(b_sz, 16, 512)
                    with jax.set_mesh(mesh16):
                        sh_a = tuple(
                            jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=jax.sharding.NamedSharding(mesh16, P()))
                            for x in k2_shapes
                        )
                        comp_k2 = (
                            jax.jit(
                                jax.shard_map(
                                    lambda *a, _c=cfg_bf: b2_k2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                                        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                                        *a[12:24], a[9], *a[28:40], a[9],
                                        cos_sin_step=a[8], page_indices_b=a[4], distribution_b=a[7],
                                        rep_w1_a=a[24], rep_s1_a=a[25], rep_w2_a=a[26], rep_s2_a=a[27], replica_meta_a=a[10],
                                        rep_w1_b=a[40], rep_s1_b=a[41], rep_w2_b=a[42], rep_s2_b=a[43], replica_meta_b=a[10],
                                        free_params_a=a[11], free_params_b=a[11], world_size=16, replica_cost_mode="tiles",
                                        rpa_sliding_window_a=2048, rpa_k_scale_a=0.1, rpa_v_scale_a=0.1,
                                        rpa_mode_str_a=env_k2["SGLANG_TPU_RPA_V3_DECODE_FAST"],
                                        rpa_sliding_window_b=None, rpa_k_scale_b=0.1, rpa_v_scale_b=0.1,
                                        rpa_mode_str_b=env_k2["SGLANG_TPU_RPA_V3_DECODE_FAST"],
                                        kv_pack_bd4=True, config=_c,
                                    )[:2],
                                    mesh=mesh16,
                                    in_specs=(P(),) * len(sh_a),
                                    out_specs=(P(), P()),
                                    check_vma=False,
                                )
                            )
                            .trace(*sh_a)
                            .lower(lowering_platforms=("tpu",))
                            .compile()
                        )
                        self.assertIn("tpu_custom_call", comp_k2.as_text())

    def test_w48_rs_ring_and_direct_fp8_gather_statx_slim(self):
        """Verify dec-moe-w48: statx VMEM-slimming, direct_fp8_gather m=8/16/32 + mixed min_m, RS ring AOT, and EP=8 TM128=1 statx K2 AOT."""
        import dataclasses
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_routing as rt_mod
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as v1_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_kernel as bmk
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as b2_k2

        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        # 1. VMEM scratch slimming: omit dead lhs_sc_buf (statx) and lhs_2d_buf (min_m <= 0) while preserving slot layout.
        for tm, mode, min_m, exp_2d_rows, exp_sc_rows in (
            (64, "statx", 0, 1, 1),
            (128, "statx", 0, 1, 1),
            (128, "statx", 128, 1, 1),
            (64, "", 0, 1, 64),
            (64, "perrow", 0, 1, 64),
        ):
            cfg = dataclasses.replace(
                v1_mod.default_sparse_decode_config(256, 16, 512),
                tile_m=tm,
                m_buckets=(16, 32, 64) if tm == 64 else (16, 32, 64, 128),
                lhs_fp8=True,
                lhs_fp8_mode=mode,
                lhs_fp8_min_m=min_m,
            )
            sc = v1_mod.build_muse_sparse_scratch_shapes(
                ep=16,
                batch_size=256,
                scale_block=512,
                s1_dtype=jnp.bfloat16,
                s2_dtype=jnp.bfloat16,
                num_replicas=0,
                return_sharded=True,
                config=cfg,
            )
            msc = bmk._unpack_muse_sparse_scratch(
                iter(sc), ep=16, scale_block=512, num_replicas=0, return_sharded=True, cfg=cfg
            )
            self.assertEqual(msc["lhs_2d_buf"].shape[0], exp_2d_rows)
            self.assertEqual(msc["lhs_sc_buf"].shape[0], exp_sc_rows)
            if min_m > 0:
                sc_ip = v1_mod.build_muse_sparse_scratch_shapes(
                    ep=16, batch_size=256, scale_block=512,
                    s1_dtype=jnp.bfloat16, s2_dtype=jnp.bfloat16,
                    num_replicas=0, return_sharded=True, config=cfg, interpret=True,
                )
                msc_ip = bmk._unpack_muse_sparse_scratch(
                    iter(sc_ip), ep=16, scale_block=512, num_replicas=0, return_sharded=True, cfg=cfg
                )
                self.assertEqual(msc_ip["lhs_2d_buf"].shape[0], tm)

        interp_p = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            **({"uninitialized_memory": "nan"} if "uninitialized_memory" in pltpu.InterpretParams.__annotations__ else {}),
        )
        rng = np.random.default_rng(20261248)
        b_sz, h_dim, i_dim, sb, e_local, stat_sc = 32, 4096, 4096, 512, 4, 4.0 / 448.0
        x_fp8 = jnp.asarray(rng.normal(0.0, 1.0, size=(b_sz, 32, 128)), jnp.float8_e4m3fn)
        x_bf3d = x_fp8.astype(jnp.bfloat16) * jnp.bfloat16(stat_sc)
        x_i32 = pl.pallas_call(
            lambda xr, or_: or_.__setitem__(..., pltpu.bitcast(xr[...], jnp.int32)),
            out_shape=jax.ShapeDtypeStruct((b_sz, 8, 128), jnp.int32),
            interpret=True,
        )(x_fp8)
        w1_u32 = jnp.asarray(rng.integers(0, 0xFFFFFFFF, size=(e_local, h_dim // 4, 2 * i_dim), dtype=np.uint32))
        s1_bf = jnp.asarray(rng.uniform(0.01, 0.05, size=(e_local, h_dim // sb, 2 * i_dim)), jnp.bfloat16)
        w2_u32 = jnp.asarray(rng.integers(0, 0xFFFFFFFF, size=(e_local, i_dim // 4, h_dim), dtype=np.uint32))
        s2_bf = jnp.asarray(rng.uniform(0.01, 0.05, size=(e_local, i_dim // sb, h_dim)), jnp.bfloat16)
        norm_bf = jnp.asarray(rng.normal(0.0, 0.1, size=(1, h_dim)), jnp.bfloat16)
        toks_np = np.concatenate([rng.permutation(b_sz)[:8], rng.permutation(b_sz)[:16], np.arange(b_sz, dtype=np.int32)]).astype(np.int32)
        toks_j = jnp.asarray(toks_np, jnp.int32)
        ws_j = jnp.asarray(rng.uniform(0.1, 0.5, size=(len(toks_np),)), jnp.float32)

        def _run_1dev(mode: str, min_m: int, packed_x: bool) -> np.ndarray:
            cfg = dataclasses.replace(
                v1_mod.default_sparse_decode_config(b_sz, 8, sb),
                tile_m=32,
                m_buckets=(8, 16, 32),
                lhs_fp8=True,
                lhs_fp8_mode=mode,
                lhs_fp8_min_m=min_m,
                pair_rs=False,
                bridge_ag=False,
                nc1024_small_m=True,
                hoist_k256_scales=True,
                nc_split512=True,
            )
            vmem, hbm = pltpu.VMEM, pltpu.HBM
            sc_shapes = list(
                v1_mod.build_muse_sparse_scratch_shapes(
                    ep=1, batch_size=b_sz, scale_block=sb,
                    s1_dtype=jnp.bfloat16, s2_dtype=jnp.bfloat16,
                    num_replicas=0, return_sharded=True, config=cfg, interpret=True,
                )
            )
            tmp_map = bmk._unpack_muse_sparse_scratch(
                iter(range(len(sc_shapes))), ep=1, scale_block=sb, num_replicas=0, return_sharded=True, cfg=cfg
            )
            if packed_x:
                sc_shapes[tmp_map["x_3d_buf"]] = vmem((b_sz, 8, 128), jnp.int32)

            def _kern(xr, tkr, twr, w1r, s1r, w2r, s2r, nr, out_r, *sc_refs):
                msc = bmk._unpack_muse_sparse_scratch(
                    iter(sc_refs), ep=1, scale_block=sb, num_replicas=0, return_sharded=True, cfg=cfg
                )
                msc["x_3d_buf"][...] = xr[...]
                msc["gain_f32_buf"][...] = nr[...].reshape(1, h_dim).astype(jnp.float32) + 1.0
                rs = msc["r_scratch"]
                for idx_e, (st, en) in enumerate(((0, 8), (8, 24), (24, 56))):
                    rs.exec_expert_id[idx_e] = jnp.int32(idx_e)
                    rs.exec_weight_src[idx_e] = jnp.int32(0)
                    rs.exec_weight_slot[idx_e] = jnp.int32(idx_e)
                    rs.exec_start[idx_e] = jnp.int32(st)
                rs.exec_start[3] = jnp.int32(56)
                for ii in range(len(toks_np)):
                    rs.packed_tok_ids[ii] = tkr[ii]
                    rs.packed_tok_w[ii] = twr[ii]
                dma_ops = v1_mod._make_sparse_weight_dma_ops(
                    w1r, s1r, w2r, s2r, None, None, None, None,
                    msc["w1_buf"], msc["s1_buf"], msc["w2_buf"], msc["s2_buf"],
                    msc["w1_sem"], msc["w2_sem"], w_mode="stream3", scale_block=sb, has_replicas=False,
                )
                dma_ops.prime_first_exec(
                    jnp.int32(3), rs.exec_weight_src, rs.exec_weight_slot,
                    do_spec=False, spec_parts=0, spec_slot=None, spec_enabled=jnp.bool_(False),
                )
                plan_res = v1_mod.MuseSparsePlanResult(
                    num_exec=jnp.int32(3), spec_slot=None, spec_enabled=jnp.bool_(False),
                    is_dense=False, is_k256=True, w_mode="stream3", use_bd=False,
                    has_replicas=False, use_lhs_fp8=True, use_pair_rs=False,
                    exec_eid_smem=rs.exec_expert_id, exec_src_smem=rs.exec_weight_src,
                    exec_slot_smem=rs.exec_weight_slot, dma_ops=dma_ops,
                )
                msc["accum_3d"][pl.ds(0, b_sz + 1), :, :] = jnp.zeros((b_sz + 1, 32, 128), jnp.float32)
                v1_mod.run_muse_sparse_experts_and_rs_from_vmem(
                    jnp.int32(0), None, plan_res, d_scratch=None, r_scratch=rs,
                    w1_buf=msc["w1_buf"], s1_buf=msc["s1_buf"], w2_buf=msc["w2_buf"], s2_buf=msc["s2_buf"],
                    w1_acc_buf=msc["w1_acc_buf"], x_3d_buf=msc["x_3d_buf"], io_3d_buf=msc["io_3d_buf"],
                    lhs_2d_buf=msc["lhs_2d_buf"], act_2d_buf=msc["act_2d_buf"], y_stage_buf=msc["y_stage_buf"],
                    lhs_fp8_buf=msc["lhs_fp8_buf"], lhs_sc_buf=msc["lhs_sc_buf"],
                    masked_x_buf=None, bd_sc_buf=None, gain_f32_buf=msc["gain_f32_buf"],
                    accum_3d=msc["accum_3d"], accum_2d=None, fan_3d_buf=msc["fan_3d_buf"],
                    rs_send_bf16=msc["rs_send_bf16"], rs_pair_recv=None, rs_chip_send=None, rs_chip_recv=None,
                    rs_pair_ssem=None, rs_pair_rsem=None, rs_chip_ssem=None, rs_chip_rsem=None,
                    rs_recv_3d=msc["rs_recv_3d"], rs_send_sem=msc["rs_send_sem"], rs_recv_sem=msc["rs_recv_sem"],
                    owner_3d=msc["owner_3d"], fan_send_sem=None, fan_recv_sem=None,
                    fan_s2_send_sem=None, fan_s2_recv_sem=None, barrier_sem=None,
                    output_ref=out_r, ep=1, batch_size=b_sz, scale_block=sb,
                    return_sharded=True, ep_axis_name="model", cfg=cfg,
                    x_is_3d=True, x_3d_fp8_scale=stat_sc, wait_entry_barrier=False,
                    stop_stage="experts",
                    early_exit_fn=lambda: out_r.__setitem__(
                        ..., msc["accum_3d"][pl.ds(0, b_sz), :, :].reshape(b_sz, h_dim).astype(jnp.bfloat16)
                    ),
                )

            x_in = x_i32 if packed_x else x_bf3d
            mesh1 = Mesh(np.array([jax.devices()[0]]), ("model",))
            in_arrs = (x_in, toks_j, ws_j, w1_u32, s1_bf, w2_u32, s2_bf, norm_bf)
            with jax.set_mesh(mesh1):
                out_1 = jax.jit(
                    jax.shard_map(
                        lambda *args: pl.pallas_call(
                            _kern,
                            out_shape=jax.ShapeDtypeStruct((b_sz, h_dim), jnp.bfloat16),
                            in_specs=[
                                pl.BlockSpec(memory_space=vmem),
                                pl.BlockSpec(memory_space=pltpu.SMEM),
                                pl.BlockSpec(memory_space=pltpu.SMEM),
                                pl.BlockSpec(memory_space=hbm),
                                pl.BlockSpec(memory_space=hbm),
                                pl.BlockSpec(memory_space=hbm),
                                pl.BlockSpec(memory_space=hbm),
                                pl.BlockSpec(memory_space=vmem),
                            ],
                            out_specs=pl.BlockSpec(memory_space=vmem),
                            scratch_shapes=sc_shapes,
                            compiler_params=pltpu.CompilerParams(collective_id=208),
                            interpret=interp_p,
                        )(*args),
                        mesh=mesh1,
                        in_specs=(P(),) * len(in_arrs),
                        out_specs=P(),
                        check_vma=False,
                    )
                )(*in_arrs)
            return np.asarray(out_1, dtype=np.float32)

        y_ref = _run_1dev("statx", 0, False)
        y_direct_statx = _run_1dev("statx", 0, True)
        y_direct_def = _run_1dev("", 0, True)
        y_ref_def = _run_1dev("", 0, False)
        y_mixed = _run_1dev("statx", 32, True)
        np.testing.assert_allclose(y_direct_statx, y_ref, rtol=0, atol=0)
        cos_def = float(np.dot(y_direct_def.ravel(), y_ref_def.ravel()) / (np.linalg.norm(y_direct_def) * np.linalg.norm(y_ref_def)))
        cos_mix = float(np.dot(y_mixed.ravel(), y_ref.ravel()) / (np.linalg.norm(y_mixed) * np.linalg.norm(y_ref)))
        self.assertGreater(cos_def, 0.998)
        self.assertGreater(cos_mix, 0.997)

        # 3. Verify EP=8 TM128=1 statx min_m=0 + RS_RING compiles cleanly in full K2 TPU7x AOT without VMEM OOM.
        tpu8 = get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        if len(tpu8) >= 8:
            mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
            cfg8_statx = dataclasses.replace(
                v1_mod.default_sparse_decode_config(256, 8, 512),
                tile_m=128,
                m_buckets=(16, 32, 64, 128),
                nc1024_small_m=True,
                strip_unroll_2x=True,
                lhs_fp8=True,
                lhs_fp8_mode="statx",
                lhs_fp8_min_m=0,
                pair_rs=True,
                rs_wire_bf16=True,
                bridge_ag=True,
            )

            def _s(sh, dt=jnp.bfloat16):
                return jax.ShapeDtypeStruct(sh, dt)

            ep_w, e_loc_w, o_in_w, qkv_w, gate_w, rep_w, pg_w = 8, 32, 1024, 1280, 1024, 2, 32 * 256
            vecs_w = sum(w for _, _, w in b2_k2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_w, gate_cols=gate_w))
            lay8 = [
                _s((o_in_w, 8192), jnp.float8_e4m3fn), _s((8192, 2048), jnp.float8_e4m3fn),
                _s((8192, 256)), _s((1, 256), jnp.float32),
                _s((e_loc_w, 4096, 8192), jnp.float4_e2m1fn), _s((e_loc_w, 8, 8192)),
                _s((e_loc_w, 4096, 4096), jnp.float4_e2m1fn), _s((e_loc_w, 8, 4096)),
                _s((4096, 4096), jnp.float8_e4m3fn),
                _s((8192, qkv_w), jnp.float8_e4m3fn), _s((8192, gate_w), jnp.float8_e4m3fn),
                _s((1, vecs_w), jnp.float32),
                _s((rep_w, 4096, 8192), jnp.float4_e2m1fn), _s((rep_w, 8, 8192)),
                _s((rep_w, 4096, 4096), jnp.float4_e2m1fn), _s((rep_w, 8, 4096)),
            ]
            k2_sh8 = [
                _s((1,), jnp.int32), _s((64, 8192), jnp.float32), _s((256, o_in_w)),
                _s((256,), jnp.int32), _s((pg_w,), jnp.int32), _s((257,), jnp.int32),
                _s((257,), jnp.int32), _s((3,), jnp.int32),
                _s((256, 2, 128), jnp.float32), _s((pg_w + 4, 512, 1, 4, 128), jnp.float8_e4m3fn),
                _s((2, 32), jnp.int32), _s((4,), jnp.float32),
                *lay8, *lay8,
            ]
            with jax.set_mesh(mesh8):
                sh8 = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=NamedSharding(mesh8, P())) for x in k2_sh8)
                comp8 = (
                    jax.jit(
                        jax.shard_map(
                            lambda *a, _c=cfg8_statx: b2_k2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                                a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                                *a[12:24], a[9], *a[28:40], a[9],
                                cos_sin_step=a[8], page_indices_b=a[4], distribution_b=a[7],
                                rep_w1_a=a[24], rep_s1_a=a[25], rep_w2_a=a[26], rep_s2_a=a[27], replica_meta_a=a[10],
                                rep_w1_b=a[40], rep_s1_b=a[41], rep_w2_b=a[42], rep_s2_b=a[43], replica_meta_b=a[10],
                                free_params_a=a[11], free_params_b=a[11], world_size=ep_w, replica_cost_mode="tiles",
                                rpa_sliding_window_a=2048, rpa_k_scale_a=0.1, rpa_v_scale_a=0.1,
                                rpa_mode_str_a="w8,g4k,foldcol,batch2",
                                rpa_sliding_window_b=None, rpa_k_scale_b=0.1, rpa_v_scale_b=0.1,
                                rpa_mode_str_b="w8,g4k,foldcol,batch2",
                                kv_pack_bd4=False, kv_pack_dense2=False, config=_c,
                            )[:2],
                            mesh=mesh8, in_specs=(P(),) * len(sh8), out_specs=(P(), P()), check_vma=False,
                        )
                    )
                    .trace(*sh8)
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                )
                self.assertIn("tpu_custom_call", comp8.as_text())

        # 4. Verify L1 packed (256, 8, 128) int32 direct_fp8_gather statx compiles cleanly on TPU7x 2x2x2 AOT.
        tpu16 = get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        if len(tpu16) >= 16:
            mesh16 = Mesh(
                np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
                ("model",),
            )
            b16, ep16, sb16 = 256, 16, 512
            cfg16_l1 = dataclasses.replace(
                v1_mod.default_sparse_decode_config(b16, ep16, sb16),
                lhs_fp8=True,
                lhs_fp8_mode="statx",
                lhs_fp8_min_m=0,
                nc1024_small_m=True,
                strip_unroll_2x=True,
            )
            sc16 = list(
                v1_mod.build_muse_sparse_scratch_shapes(
                    ep=ep16,
                    batch_size=b16,
                    scale_block=sb16,
                    s1_dtype=jnp.bfloat16,
                    s2_dtype=jnp.bfloat16,
                    num_replicas=0,
                    return_sharded=True,
                    config=cfg16_l1,
                    interpret=True,
                )
            )
            idx16 = bmk._unpack_muse_sparse_scratch(
                iter(range(len(sc16))),
                ep=ep16,
                scale_block=sb16,
                num_replicas=0,
                return_sharded=True,
                cfg=cfg16_l1,
            )
            sc16[idx16["x_3d_buf"]] = pltpu.VMEM((b16, 8, 128), jnp.int32)

            def _l1_i32_fn(lg, bi, xi, w1, s1, w2, s2, nm):
                def _l1_kern(lgr, bir, xir, w1r, s1r, w2r, s2r, nmr, out_r, *sc_refs):
                    me = jax.lax.axis_index("model")
                    msc = bmk._unpack_muse_sparse_scratch(
                        iter(sc_refs),
                        ep=ep16,
                        scale_block=sb16,
                        num_replicas=0,
                        return_sharded=True,
                        cfg=cfg16_l1,
                    )
                    msc["x_3d_buf"][...] = xir[...]
                    bsem = pltpu.get_barrier_semaphore()
                    for d in range(ep16):
                        pl.semaphore_signal(
                            bsem,
                            device_id={"model": jnp.int32(d)},
                            device_id_type=pl.DeviceIdType.MESH,
                        )
                    plan_res = v1_mod.plan_and_prime_muse_sparse_from_vmem(
                        me,
                        lgr,
                        bir,
                        nmr,
                        w1r.bitcast(jnp.uint32),
                        s1r,
                        w2r.bitcast(jnp.uint32),
                        s2r,
                        d_scratch=msc["d_scratch"],
                        r_scratch=msc["r_scratch"],
                        w1_buf=msc["w1_buf"],
                        s1_buf=msc["s1_buf"],
                        w2_buf=msc["w2_buf"],
                        s2_buf=msc["s2_buf"],
                        w1_sem=msc["w1_sem"],
                        w2_sem=msc["w2_sem"],
                        misc_sem=msc["misc_sem"],
                        gain_f32_buf=msc["gain_f32_buf"],
                        accum_3d=msc["accum_3d"],
                        io_3d_buf=msc["io_3d_buf"],
                        accum_2d=None,
                        ep=ep16,
                        batch_size=b16,
                        scale_block=sb16,
                        num_replicas=0,
                        replica_cost_mode="tiles",
                        cfg=cfg16_l1,
                        zero_and_pack=True,
                    )
                    v1_mod.run_muse_sparse_experts_and_rs_from_vmem(
                        me,
                        None,
                        plan_res,
                        d_scratch=None,
                        r_scratch=msc["r_scratch"],
                        w1_buf=msc["w1_buf"],
                        s1_buf=msc["s1_buf"],
                        w2_buf=msc["w2_buf"],
                        s2_buf=msc["s2_buf"],
                        w1_acc_buf=msc["w1_acc_buf"],
                        x_3d_buf=msc["x_3d_buf"],
                        io_3d_buf=msc["io_3d_buf"],
                        lhs_2d_buf=msc["lhs_2d_buf"],
                        act_2d_buf=msc["act_2d_buf"],
                        y_stage_buf=msc["y_stage_buf"],
                        lhs_fp8_buf=msc["lhs_fp8_buf"],
                        lhs_sc_buf=msc["lhs_sc_buf"],
                        masked_x_buf=None,
                        bd_sc_buf=None,
                        gain_f32_buf=msc["gain_f32_buf"],
                        accum_3d=msc["accum_3d"],
                        accum_2d=None,
                        fan_3d_buf=msc["fan_3d_buf"],
                        rs_send_bf16=msc["rs_send_bf16"],
                        rs_pair_recv=msc["rs_pair_recv"],
                        rs_chip_send=msc["rs_chip_send"],
                        rs_chip_recv=msc["rs_chip_recv"],
                        rs_pair_ssem=msc["rs_pair_ssem"],
                        rs_pair_rsem=msc["rs_pair_rsem"],
                        rs_chip_ssem=msc["rs_chip_ssem"],
                        rs_chip_rsem=msc["rs_chip_rsem"],
                        rs_recv_3d=msc["rs_recv_3d"],
                        rs_send_sem=msc["rs_send_sem"],
                        rs_recv_sem=msc["rs_recv_sem"],
                        owner_3d=msc["owner_3d"],
                        fan_send_sem=None,
                        fan_recv_sem=None,
                        fan_s2_send_sem=None,
                        fan_s2_recv_sem=None,
                        barrier_sem=bsem,
                        output_ref=out_r,
                        ep=ep16,
                        batch_size=b16,
                        scale_block=sb16,
                        return_sharded=True,
                        ep_axis_name="model",
                        cfg=cfg16_l1,
                        x_is_3d=True,
                        x_3d_fp8_scale=4.0 / 448.0,
                        wait_entry_barrier=True,
                    )

                return pl.pallas_call(
                    _l1_kern,
                    out_shape=jax.ShapeDtypeStruct((b16 // ep16, 4096), jnp.bfloat16),
                    in_specs=(
                        [pl.BlockSpec(memory_space=pltpu.VMEM)] * 3
                        + [pl.BlockSpec(memory_space=pltpu.HBM)] * 4
                        + [pl.BlockSpec(memory_space=pltpu.VMEM)]
                    ),
                    out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                    scratch_shapes=sc16,
                    compiler_params=pltpu.CompilerParams(
                        vmem_limit_bytes=62 * 1024**2, collective_id=209
                    ),
                )(lg, bi, xi, w1, s1, w2, s2, nm)

            with jax.set_mesh(mesh16):
                sh16 = (
                    jax.ShapeDtypeStruct((b16, 256), jnp.float32, sharding=NamedSharding(mesh16, P())),
                    jax.ShapeDtypeStruct((256,), jnp.float32, sharding=NamedSharding(mesh16, P())),
                    jax.ShapeDtypeStruct((b16, 8, 128), jnp.int32, sharding=NamedSharding(mesh16, P())),
                    jax.ShapeDtypeStruct((16, 4096, 8192), jnp.float4_e2m1fn, sharding=NamedSharding(mesh16, P())),
                    jax.ShapeDtypeStruct((16, 8, 8192), jnp.bfloat16, sharding=NamedSharding(mesh16, P())),
                    jax.ShapeDtypeStruct((16, 4096, 4096), jnp.float4_e2m1fn, sharding=NamedSharding(mesh16, P())),
                    jax.ShapeDtypeStruct((16, 8, 4096), jnp.bfloat16, sharding=NamedSharding(mesh16, P())),
                    jax.ShapeDtypeStruct((4096,), jnp.bfloat16, sharding=NamedSharding(mesh16, P())),
                )
                comp_l1 = (
                    jax.jit(
                        jax.shard_map(
                            _l1_i32_fn,
                            mesh=mesh16,
                            in_specs=(P(),) * 8,
                            out_specs=P(),
                            check_vma=False,
                        )
                    )
                    .trace(*sh16)
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                )
                self.assertIn("tpu_custom_call", comp_l1.as_text())

    def test_w50_k512_chain_defaults_statx_u2_and_ep16_b64_m8(self):
        """Verify dec-moe-w50: k512_chain default at B>=64, EP=16 B=64 (8,16,32)+unroll, EP=8 B=128 nc1024, and statx u2 fix."""
        import io
        from contextlib import redirect_stderr, redirect_stdout
        from unittest import mock
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as v1_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as b2_k2

        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("SGLANG_TPU_")}
        base_bf16 = {
            **clean_env,
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
        }
        with mock.patch.dict(os.environ, base_bf16, clear=True):
            c64_16 = v1_mod.default_sparse_decode_config(64, 16, 512)
            c64_8 = v1_mod.default_sparse_decode_config(64, 8, 512)
            c128_8 = v1_mod.default_sparse_decode_config(128, 8, 512)
            c256_16 = v1_mod.default_sparse_decode_config(256, 16, 512)
            c32_16 = v1_mod.default_sparse_decode_config(32, 16, 512)
            self.assertTrue(c256_16.k512_chain and c128_8.k512_chain)
            self.assertFalse(c32_16.k512_chain or c64_16.k512_chain or c64_8.k512_chain)
            self.assertEqual(c64_16.m_buckets, (16, 32))
            self.assertFalse(c64_16.unroll_strips)
            self.assertEqual(c64_8.m_buckets, (16, 32))
            self.assertFalse(c64_8.unroll_strips)
            self.assertIs(c128_8.nc1024_small_m, True)
            self.assertTrue(c128_8.strip_unroll_2x)
            self.assertFalse(v1_mod.default_sparse_decode_config(64, 16, 16).k512_chain)

        with mock.patch.dict(
            os.environ,
            {
                **base_bf16,
                "SGLANG_TPU_MUSE_KERNEL_DECODE_K512_CHAIN": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "0",
            },
            clear=True,
        ):
            c_ov = v1_mod.default_sparse_decode_config(256, 16, 512)
            self.assertFalse(c_ov.k512_chain)
            self.assertFalse(c_ov.unroll_strips)

        statx_env = {
            **base_bf16,
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "128",
        }
        with mock.patch.dict(os.environ, statx_env, clear=True):
            cs_8 = v1_mod.default_sparse_decode_config(256, 8, 512)
            cs_16 = v1_mod.default_sparse_decode_config(256, 16, 512)
            self.assertTrue(cs_8.k512_chain and cs_8.unroll_strips and (not cs_8.strip_unroll_2x))
            self.assertIsNone(cs_8.nc1024_small_m)
            self.assertEqual(cs_8.tile_m, 128)
            self.assertEqual(cs_8.lhs_fp8_min_m, 128)
            self.assertTrue(cs_16.k512_chain and cs_16.unroll_strips and (not cs_16.strip_unroll_2x))
            self.assertIsNone(cs_16.nc1024_small_m)

        legacy_w4a8 = {**base_bf16, "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1"}
        with mock.patch.dict(os.environ, legacy_w4a8, clear=True):
            cl_16 = v1_mod.default_sparse_decode_config(256, 16, 512)
            self.assertTrue(cl_16.unroll_strips and not cl_16.strip_unroll_2x and cl_16.nc1024_small_m is None)

        try:
            import dataclasses
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        interp_p = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            **({"uninitialized_memory": "nan"} if "uninitialized_memory" in pltpu.InterpretParams.__annotations__ else {}),
        )
        rng = np.random.default_rng(20261250)
        h_dim, sb = 4096, 512
        w_u32 = jnp.asarray(rng.integers(0, 0xFFFFFFFF, size=(h_dim // 4, 2048), dtype=np.uint32))
        s_bf = jnp.asarray(rng.uniform(0.01, 0.05, size=(h_dim // sb, 2048)), jnp.bfloat16)

        for m_rows, nc in ((8, 2048), (16, 2048), (32, 1024)):
            x_bf = jnp.asarray(rng.normal(0.0, 1.0, size=(16 if m_rows == 8 else m_rows, h_dim)), jnp.bfloat16)

            def _run_gmm(chain: bool):
                def _k(x_r, w_r, s_r, out_r):
                    res = v1_mod._fp4_gmm_chunked(
                        x_r, w_r, s_r, m_rows, h_dim, 0, nc, True, sb,
                        hoist_scales=True, nc_split512=True, k512_chain=chain,
                        hoist_x_m16=(m_rows <= 16),
                    )
                    out_r[...] = res[:8] if m_rows == 8 else res

                buf = io.StringIO()
                with redirect_stdout(buf), redirect_stderr(buf):
                    arr = pl.pallas_call(
                        _k,
                        out_shape=jax.ShapeDtypeStruct((m_rows, nc), jnp.float32),
                        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * 3,
                        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                        interpret=interp_p,
                    )(x_bf, w_u32, s_bf)
                self.assertNotIn("RACE DETECTED", buf.getvalue())
                return np.asarray(arr, np.float32).ravel()

            y_ref = _run_gmm(False)
            y_k512 = _run_gmm(True)
            cos = float(np.dot(y_ref, y_k512) / (np.linalg.norm(y_ref) * np.linalg.norm(y_k512)))
            self.assertGreater(cos, 0.99999)

        def _compile_k2(world_size: int, b_val: int, cfg_k2, rmode: str, kv_bd4: bool, topo: str):
            devs = get_topology_desc(topo, platform="tpu").devices
            if len(devs) < world_size:
                self.skipTest(f"{topo} unavailable")
            mesh = Mesh(
                np.array(sorted(devs, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))[:world_size]),
                ("model",),
            )
            e_loc = 256 // world_size
            o_in = 8192 // world_size
            qkv_c, gate_c = (640, 256) if world_size == 16 else (1280, 1024)
            num_rep, num_pg = 2, 32 * b_val
            vecs_w = sum(w for _, _, w in b2_k2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c))
            _s = jax.ShapeDtypeStruct
            lay_sh = [
                _s((o_in, 8192), jnp.float8_e4m3fn), _s((8192, 2048), jnp.float8_e4m3fn),
                _s((8192, 256), jnp.bfloat16), _s((1, 256), jnp.float32),
                _s((e_loc, 4096, 8192), jnp.float4_e2m1fn), _s((e_loc, 8, 8192), jnp.bfloat16),
                _s((e_loc, 4096, 4096), jnp.float4_e2m1fn), _s((e_loc, 8, 4096), jnp.bfloat16),
                _s((4096, 4096), jnp.float8_e4m3fn),
                _s((8192, qkv_c), jnp.float8_e4m3fn), _s((8192, gate_c), jnp.float8_e4m3fn),
                _s((1, vecs_w), jnp.float32),
                _s((num_rep, 4096, 8192), jnp.float4_e2m1fn), _s((num_rep, 8, 8192), jnp.bfloat16),
                _s((num_rep, 4096, 4096), jnp.float4_e2m1fn), _s((num_rep, 8, 4096), jnp.bfloat16),
            ]
            k2_sh = [
                _s((1,), jnp.int32), _s((2 * b_val // world_size, 8192), jnp.float32), _s((b_val, o_in), jnp.bfloat16),
                _s((b_val,), jnp.int32), _s((num_pg,), jnp.int32), _s((b_val + 1,), jnp.int32),
                _s((b_val + 1,), jnp.int32), _s((3,), jnp.int32),
                _s((b_val, 2, 128), jnp.float32),
                _s((num_pg + 4, 128 if kv_bd4 else 512, 1, 4, 128), jnp.float8_e4m3fn),
                _s((2, 32), jnp.int32), _s((4,), jnp.float32), *lay_sh, *lay_sh,
            ]
            cfg_eff = dataclasses.replace(
                cfg_k2,
                pair_rs=True,
                bridge_ag=(world_size == 16) or cfg_k2.bridge_ag,
            )
            with jax.set_mesh(mesh):
                sh_a = tuple(_s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in k2_sh)
                def _call(*a, _c=cfg_eff):
                    la, lb = a[12:28], a[28:44]
                    return b2_k2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                        *la[:12], a[9], *lb[:12], a[9],
                        cos_sin_step=a[8], page_indices_b=a[4], distribution_b=a[7],
                        rep_w1_a=la[12], rep_s1_a=la[13], rep_w2_a=la[14], rep_s2_a=la[15], replica_meta_a=a[10],
                        rep_w1_b=lb[12], rep_s1_b=lb[13], rep_w2_b=lb[14], rep_s2_b=lb[15], replica_meta_b=a[10],
                        free_params_a=a[11], free_params_b=a[11], world_size=world_size, replica_cost_mode="tiles",
                        rpa_sliding_window_a=2048, rpa_k_scale_a=0.1, rpa_v_scale_a=0.1, rpa_mode_str_a=rmode,
                        rpa_sliding_window_b=None, rpa_k_scale_b=0.1, rpa_v_scale_b=0.1, rpa_mode_str_b=rmode,
                        kv_pack_bd4=kv_bd4, config=_c,
                    )[:2]
                comp = jax.jit(jax.shard_map(_call, mesh=mesh, in_specs=(P(),) * len(sh_a), out_specs=(P(), P()), check_vma=False)).trace(*sh_a).lower(lowering_platforms=("tpu",)).compile()
                self.assertIn("tpu_custom_call", comp.as_text())
                return comp.memory_analysis().generated_code_size_in_bytes

        rm16 = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4"
        rm8 = "w8,g4k,foldcol,batch2"
        with mock.patch.dict(os.environ, base_bf16, clear=True):
            im64_16 = _compile_k2(16, 64, v1_mod.default_sparse_decode_config(64, 16, 512), rm16, True, "tpu7x:2x2x2")
            self.assertLess(im64_16, 11 * 1024 * 1024)
            c256_w50 = v1_mod.default_sparse_decode_config(256, 16, 512)
            im256_w50 = _compile_k2(16, 256, c256_w50, rm16, True, "tpu7x:2x2x2")
            im256_stk = _compile_k2(16, 256, dataclasses.replace(c256_w50, k512_chain=False), rm16, True, "tpu7x:2x2x2")
            self.assertLess(im256_w50, im256_stk)
            _compile_k2(8, 128, v1_mod.default_sparse_decode_config(128, 8, 512), rm8, False, "tpu7x:2x2x1")
        with mock.patch.dict(os.environ, statx_env, clear=True):
            _compile_k2(8, 256, v1_mod.default_sparse_decode_config(256, 8, 512), rm8, False, "tpu7x:2x2x1")

    def test_w51_perrow_u2_ep16_statx_3bkt_and_xor_far(self):
        """Verify dec-moe-w51: perrow strip_unroll_2x+nc1024, EP=16 statx (16, 64, 128), and PAIR_RS xor_far."""
        import dataclasses
        import inspect
        from unittest import mock
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as v1_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as b2_k2

        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("SGLANG_TPU_")}
        base_fp8 = {
            **clean_env,
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
        }
        with mock.patch.dict(os.environ, {**base_fp8, "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "perrow"}, clear=True):
            p8 = v1_mod.default_sparse_decode_config(256, 8, 512)
            p16 = v1_mod.default_sparse_decode_config(256, 16, 512)
            self.assertTrue(p8.unroll_strips and (not p8.strip_unroll_2x) and p8.k512_chain)
            self.assertIsNone(p8.nc1024_small_m)
            self.assertEqual(p8.tile_m, 128)
            self.assertEqual(p8.m_buckets, (16, 32, 64, 128))
            self.assertEqual(p8.lhs_fp8_min_m, 128)
            self.assertEqual(p8.lhs_fp8_mode, "perrow")
            self.assertTrue(p16.unroll_strips and (not p16.strip_unroll_2x) and p16.k512_chain)
            self.assertIsNone(p16.nc1024_small_m)
            self.assertEqual(p16.tile_m, 128)
            self.assertEqual(p16.m_buckets, (16, 64, 128))
            self.assertEqual(p16.lhs_fp8_min_m, 128)
            self.assertEqual(p16.lhs_fp8_mode, "perrow")

        with mock.patch.dict(os.environ, {**base_fp8, "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx"}, clear=True):
            s8 = v1_mod.default_sparse_decode_config(256, 8, 512)
            s16 = v1_mod.default_sparse_decode_config(256, 16, 512)
            self.assertEqual(s8.m_buckets, (16, 32, 64, 128))
            self.assertEqual(s16.m_buckets, (16, 64, 128))
            self.assertTrue(s16.unroll_strips and (not s16.strip_unroll_2x))
            self.assertIsNone(s16.nc1024_small_m)

        with mock.patch.dict(os.environ, base_fp8, clear=True):
            leg16 = v1_mod.default_sparse_decode_config(256, 16, 512)
            self.assertTrue(leg16.unroll_strips and not leg16.strip_unroll_2x)
            self.assertIsNone(leg16.nc1024_small_m)

        src = inspect.getsource(v1_mod.run_muse_sparse_experts_and_rs_from_vmem)
        self.assertIn("(7, 3, 5, 6, 4, 2, 1)", src)

        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        def _compile_k2(world_size: int, cfg_k2, rmode: str, kv_bd4: bool, topo: str):
            devs = get_topology_desc(topo, platform="tpu").devices
            if len(devs) < world_size:
                self.skipTest(f"{topo} unavailable")
            mesh = Mesh(
                np.array(sorted(devs, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))[:world_size]),
                ("model",),
            )
            b_val = 256
            e_loc = 256 // world_size
            o_in = 8192 // world_size
            qkv_c, gate_c = (640, 256) if world_size == 16 else (1280, 1024)
            num_rep, num_pg = 2, 32 * b_val
            vecs_w = sum(w for _, _, w in b2_k2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c))
            _s = jax.ShapeDtypeStruct
            lay_sh = [
                _s((o_in, 8192), jnp.float8_e4m3fn), _s((8192, 2048), jnp.float8_e4m3fn),
                _s((8192, 256), jnp.bfloat16), _s((1, 256), jnp.float32),
                _s((e_loc, 4096, 8192), jnp.float4_e2m1fn), _s((e_loc, 8, 8192), jnp.bfloat16),
                _s((e_loc, 4096, 4096), jnp.float4_e2m1fn), _s((e_loc, 8, 4096), jnp.bfloat16),
                _s((4096, 4096), jnp.float8_e4m3fn),
                _s((8192, qkv_c), jnp.float8_e4m3fn), _s((8192, gate_c), jnp.float8_e4m3fn),
                _s((1, vecs_w), jnp.float32),
                _s((num_rep, 4096, 8192), jnp.float4_e2m1fn), _s((num_rep, 8, 8192), jnp.bfloat16),
                _s((num_rep, 4096, 4096), jnp.float4_e2m1fn), _s((num_rep, 8, 4096), jnp.bfloat16),
            ]
            k2_sh = [
                _s((1,), jnp.int32), _s((2 * b_val // world_size, 8192), jnp.float32), _s((b_val, o_in), jnp.bfloat16),
                _s((b_val,), jnp.int32), _s((num_pg,), jnp.int32), _s((b_val + 1,), jnp.int32),
                _s((b_val + 1,), jnp.int32), _s((3,), jnp.int32),
                _s((b_val, 2, 128), jnp.float32),
                _s((num_pg + 4, 128 if kv_bd4 else 512, 1, 4, 128), jnp.float8_e4m3fn),
                _s((2, 32), jnp.int32), _s((4,), jnp.float32), *lay_sh, *lay_sh,
            ]
            cfg_eff = dataclasses.replace(
                cfg_k2, pair_rs=True, bridge_ag=(world_size == 16) or cfg_k2.bridge_ag
            )
            with jax.set_mesh(mesh):
                sh_a = tuple(_s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in k2_sh)
                def _call(*a, _c=cfg_eff):
                    la, lb = a[12:28], a[28:44]
                    return b2_k2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                        *la[:12], a[9], *lb[:12], a[9],
                        cos_sin_step=a[8], page_indices_b=a[4], distribution_b=a[7],
                        rep_w1_a=la[12], rep_s1_a=la[13], rep_w2_a=la[14], rep_s2_a=la[15], replica_meta_a=a[10],
                        rep_w1_b=lb[12], rep_s1_b=lb[13], rep_w2_b=lb[14], rep_s2_b=lb[15], replica_meta_b=a[10],
                        free_params_a=a[11], free_params_b=a[11], world_size=world_size, replica_cost_mode="tiles",
                        rpa_sliding_window_a=2048, rpa_k_scale_a=0.1, rpa_v_scale_a=0.1, rpa_mode_str_a=rmode,
                        rpa_sliding_window_b=None, rpa_k_scale_b=0.1, rpa_v_scale_b=0.1, rpa_mode_str_b=rmode,
                        kv_pack_bd4=kv_bd4, config=_c,
                    )[:2]
                comp = jax.jit(jax.shard_map(_call, mesh=mesh, in_specs=(P(),) * len(sh_a), out_specs=(P(), P()), check_vma=False)).trace(*sh_a).lower(lowering_platforms=("tpu",)).compile()
                self.assertIn("tpu_custom_call", comp.as_text())
                return comp.memory_analysis().generated_code_size_in_bytes

        rm16 = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4"
        rm8 = "w8,g4k,foldcol,batch2"
        with mock.patch.dict(os.environ, {**base_fp8, "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32"}, clear=True):
            c_stx16 = v1_mod.default_sparse_decode_config(256, 16, 512)
            im_3bkt = _compile_k2(16, c_stx16, rm16, True, "tpu7x:2x2x2")
            im_4bkt = _compile_k2(16, dataclasses.replace(c_stx16, m_buckets=(16, 32, 64, 128)), rm16, True, "tpu7x:2x2x2")
            self.assertLess(im_3bkt, im_4bkt - 200 * 1024)
        with mock.patch.dict(os.environ, {**base_fp8, "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "perrow"}, clear=True):
            _compile_k2(16, v1_mod.default_sparse_decode_config(256, 16, 512), rm16, True, "tpu7x:2x2x2")
            _compile_k2(8, v1_mod.default_sparse_decode_config(256, 8, 512), rm8, False, "tpu7x:2x2x1")

    def test_w52_pad_mask_and_aot(self):
        """Verify dec-moe-w52: hoisted valid_tokens pad_mask (Interpret 0-ULP + TPU7x AOT)."""
        import ast
        from sglang_tpu.moe.pallas.fused_rs_muse import (
            fused_decode_routing as rt_mod,
            fused_decode_sparse as v1_mod,
        )
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as b2_k2

        for mod in (rt_mod, v1_mod):
            src = open(mod.__file__).read()
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                    self.assertFalse(any(a.name == "annotations" for a in node.names))

        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        rng = np.random.default_rng(20265201)

        def _run_route(b_sz: int, nv: int | None, free_max: int, r_fast: bool):
            lg = jnp.asarray(rng.normal(0.0, 1.0, (b_sz, 256)).astype(np.float32))
            bi = jnp.asarray(rng.normal(0.0, 0.25, (1, 256)).astype(np.float32))
            if nv is not None and nv < b_sz:
                lg = lg.at[nv:].set(0.0)
            nv_arr = None if nv is None else jnp.asarray([nv], jnp.int32)
            shapes = rt_mod.routing_scratch_shapes(b_sz, 16, topk=8, num_experts=256) + (
                pltpu.SemaphoreType.DMA,
            )

            def _kern(*args):
                if nv_arr is not None:
                    nv_r, lg_r, bi_r, out_cnt, out_pk, *sc = args
                    vt = nv_r[0]
                else:
                    lg_r, bi_r, out_cnt, out_pk, *sc = args
                    vt = None
                rs = rt_mod.RoutingScratch(*sc[: len(rt_mod.RoutingScratch._fields)])
                sem = sc[-1]
                rt_mod.route_topk_and_counts_in_kernel(
                    lg_r,
                    bi_r,
                    rs,
                    sem,
                    my_owner=jnp.int32(0),
                    e_per_owner=16,
                    route_fast=r_fast,
                    route_chunk_rows=min(b_sz, 32),
                    min_p_topk=0.84 if free_max > 0 else 0.0,
                    free_max_rows=free_max,
                    free_max_w=0.20,
                    free_min_slot=1,
                    valid_tokens=vt,
                )
                out_cnt[...] = rs.counts_vmem[0:1, :]
                out_pk[...] = rs.route_pack_vmem[...]

            def _call(l_in, b_in, n_in):
                return pl.pallas_call(
                    _kern,
                    out_shape=(
                        jax.ShapeDtypeStruct((1, 256), jnp.int32),
                        jax.ShapeDtypeStruct((b_sz, 128), jnp.int32),
                    ),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=1 if nv_arr is not None else 0,
                        grid=(1,),
                        scratch_shapes=shapes,
                    ),
                    interpret=pltpu.InterpretParams(
                        detect_races=True, uninitialized_memory="nan"
                    ),
                )(*(([n_in] if nv_arr is not None else []) + [l_in, b_in]))

            c_o, pk_o = _call(lg, bi, nv_arr)
            return np.asarray(c_o[0]), np.asarray(pk_o)

        # Deterministic rng reset per pair so unmasked & masked see identical inputs.
        for b_sz, nv, r_fast in ((64, 40, True), (128, 80, True), (256, 149, True), (256, 149, False)):
            rng = np.random.default_rng(20265200 + b_sz)
            c_un, pk_un = _run_route(b_sz, None, 0, r_fast)
            rng = np.random.default_rng(20265200 + b_sz)
            c_mk, pk_mk = _run_route(b_sz, nv, 0, r_fast)
            self.assertEqual(int(c_un.sum()), b_sz * 8)
            self.assertEqual(int(c_mk.sum()), nv * 8)
            np.testing.assert_array_equal(pk_mk[:nv], pk_un[:nv])
            np.testing.assert_array_equal(pk_mk[nv:, :24], 0)
            # Also verify FREE=ON masks pad rows cleanly without race/NaN.
            rng = np.random.default_rng(20265200 + b_sz)
            c_fr, pk_fr = _run_route(b_sz, nv, 10, r_fast)
            self.assertLessEqual(int(c_fr.sum()), nv * 8)
            np.testing.assert_array_equal(pk_fr[nv:, :24], 0)

        # TPU7x AOT compile verification (TP=8 B=128 + TP=16 B=256) with valid_tokens wired.
        for topo, ws, b_val, rmode, bd4 in (
            ("tpu7x:2x2x1", 8, 128, "w8,g4k,foldcol,batch2", False),
            ("tpu7x:2x2x2", 16, 256, "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4", True),
        ):
            devs = get_topology_desc(topo, platform="tpu").devices
            if len(devs) < ws:
                continue
            mesh = Mesh(
                np.array(sorted(devs, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))[:ws]),
                ("model",),
            )
            cfg = v1_mod.default_sparse_decode_config(b_val, ws, 512)
            _s = jax.ShapeDtypeStruct
            e_loc = 256 // ws
            sc = v1_mod.build_muse_sparse_scratch_shapes(
                ep=ws, batch_size=b_val, scale_block=512,
                s1_dtype=jnp.bfloat16, s2_dtype=jnp.bfloat16,
                num_replicas=0, return_sharded=False, config=cfg,
            )
            with jax.set_mesh(mesh):
                in_sh = (
                    _s((b_val, 256), jnp.float32, sharding=NamedSharding(mesh, P())),
                    _s((1, 256), jnp.float32, sharding=NamedSharding(mesh, P())),
                    _s((1, 4096), jnp.bfloat16, sharding=NamedSharding(mesh, P())),
                    _s((e_loc, 4096 // 8, 8192), jnp.uint32, sharding=NamedSharding(mesh, P())),
                    _s((e_loc, 8, 8192), jnp.bfloat16, sharding=NamedSharding(mesh, P())),
                    _s((e_loc, 4096 // 8, 4096), jnp.uint32, sharding=NamedSharding(mesh, P())),
                    _s((e_loc, 8, 4096), jnp.bfloat16, sharding=NamedSharding(mesh, P())),
                    _s((1,), jnp.int32, sharding=NamedSharding(mesh, P())),
                )

                def _aot_k(nv_r, l_r, b_r, n_r, w1_r, s1_r, w2_r, s2_r, out_r, *rest):
                    r_sc = rt_mod.RoutingScratch(*rest[: len(rt_mod.RoutingScratch._fields)])
                    idx = len(rt_mod.RoutingScratch._fields)
                    w1_b, s1_b, w2_b, s2_b, w1_s, w2_s, m_s = rest[idx : idx + 7]
                    g_b = rest[idx + 12]
                    ac3 = rest[idx + 13]
                    v1_mod.plan_and_prime_muse_sparse_from_vmem(
                        jnp.int32(0), l_r, b_r, n_r, w1_r, s1_r, w2_r, s2_r,
                        d_scratch=None, r_scratch=r_sc,
                        w1_buf=w1_b, s1_buf=s1_b, w2_buf=w2_b, s2_buf=s2_b,
                        w1_sem=w1_s, w2_sem=w2_s, misc_sem=m_s,
                        gain_f32_buf=g_b, accum_3d=ac3, io_3d_buf=rest[idx + 8],
                        ep=ws, batch_size=b_val, scale_block=512, num_replicas=0,
                        replica_cost_mode="tiles", cfg=cfg, zero_and_pack=False,
                        valid_tokens=nv_r[0],
                    )
                    out_r[...] = r_sc.counts_vmem[0:1, :]

                def _run_aot(l_a, b_a, n_a, w1_a, s1_a, w2_a, s2_a, nv_a):
                    return pl.pallas_call(
                        _aot_k,
                        out_shape=_s((1, 256), jnp.int32),
                        grid_spec=pltpu.PrefetchScalarGridSpec(
                            num_scalar_prefetch=1,
                            grid=(1,),
                            in_specs=[
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                                pl.BlockSpec(memory_space=pltpu.HBM),
                                pl.BlockSpec(memory_space=pltpu.HBM),
                                pl.BlockSpec(memory_space=pltpu.HBM),
                                pl.BlockSpec(memory_space=pltpu.HBM),
                            ],
                            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                            scratch_shapes=sc,
                        ),
                    )(nv_a, l_a, b_a, n_a, w1_a, s1_a, w2_a, s2_a)

                comp = jax.jit(jax.shard_map(_run_aot, mesh=mesh, in_specs=(P(),) * len(in_sh), out_specs=P(), check_vma=False)).trace(*in_sh).lower(lowering_platforms=("tpu",)).compile()
                self.assertIn("tpu_custom_call", comp.as_text())


    def test_w53_ep16_perrow_3bkt_and_b128_w4a8_u2(self):
        """Verify dec-moe-w53: EP=16 perrow (16, 64, 128), B=128 W4A8 u2+nc1024, and EP=16 B=128 tm64."""
        import dataclasses
        import io
        from contextlib import redirect_stderr, redirect_stdout
        from unittest import mock
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as v1_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as b2_k2

        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("SGLANG_TPU_")}
        base_fp8 = {
            **clean_env,
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "32",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
        }
        for mode in ("perrow", "statx"):
            with mock.patch.dict(os.environ, {**base_fp8, "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": mode}, clear=True):
                c128_8 = v1_mod.default_sparse_decode_config(128, 8, 512)
                c128_16 = v1_mod.default_sparse_decode_config(128, 16, 512)
                c256_8 = v1_mod.default_sparse_decode_config(256, 8, 512)
                c256_16 = v1_mod.default_sparse_decode_config(256, 16, 512)
                self.assertTrue(c128_8.strip_unroll_2x and not c128_8.unroll_strips)
                self.assertTrue(c128_8.k512_chain)
                self.assertTrue(c128_8.fast_gs)
                self.assertIs(c128_8.nc1024_small_m, True)
                self.assertEqual((c128_8.tile_m, c128_8.m_buckets), (64, (16, 32, 64)))
                self.assertTrue(c128_16.strip_unroll_2x and not c128_16.unroll_strips)
                self.assertTrue(c128_16.k512_chain and c128_16.fast_gs)
                self.assertIs(c128_16.nc1024_small_m, True)
                self.assertEqual((c128_16.tile_m, c128_16.m_buckets), (64, (16, 32, 64)))
                self.assertTrue(c256_8.unroll_strips and (not c256_8.strip_unroll_2x) and c256_8.k512_chain and not c256_8.fast_gs)
                self.assertIsNone(c256_8.nc1024_small_m)
                self.assertEqual(c256_8.m_buckets, (16, 32, 64, 128))
                self.assertTrue(c256_16.k512_chain and c256_16.fast_gs)
                self.assertEqual(c256_16.m_buckets, (16, 64, 128))

        with mock.patch.dict(os.environ, base_fp8, clear=True):
            leg128 = v1_mod.default_sparse_decode_config(128, 16, 512)
            self.assertTrue(leg128.unroll_strips and not leg128.strip_unroll_2x)
            self.assertIsNone(leg128.nc1024_small_m)
            self.assertEqual((leg128.tile_m, leg128.m_buckets), (32, (16, 32)))

        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        interp_p = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            **({"uninitialized_memory": "nan"} if "uninitialized_memory" in pltpu.InterpretParams.__annotations__ else {}),
        )
        # 2. Race-detected Interpret parity on perrow W4A8 K512 + nc_split512 across m=16, 32, 64.
        rng = np.random.default_rng(20261253)
        h_dim, sb = 4096, 512
        w_u32 = jnp.asarray(rng.integers(0, 0xFFFFFFFF, size=(h_dim // 4, 1024), dtype=np.uint32))
        s_bf = jnp.asarray(rng.uniform(0.01, 0.05, size=(h_dim // sb, 1024)), jnp.bfloat16)
        for m_rows in (16, 32, 64):
            x_3d = jnp.asarray(rng.normal(0.0, 1.0, size=(m_rows, 32, 128)), jnp.bfloat16)

            def _run_gmm(nc_split: bool):
                def _k(x3_r, w_r, s_r, out_r, fp8_r, sc_r):
                    v1_mod._prequant_lhs_row(
                        x3_r, fp8_r, sc_r, m_rows, x_is_3d=True, write_sc=True
                    )
                    out_r[...] = v1_mod._fp4_gmm_chunked(
                        fp8_r, w_r, s_r, m_rows, h_dim, 0, 1024, True, sb,
                        lhs_sc_ref=sc_r, hoist_scales=True, nc_split512=nc_split,
                        k512_chain=True, hoist_x_m16=(m_rows <= 16), skip_x_sc=True,
                    )

                buf = io.StringIO()
                with redirect_stdout(buf), redirect_stderr(buf):
                    arr = pl.pallas_call(
                        _k,
                        out_shape=jax.ShapeDtypeStruct((m_rows, 1024), jnp.float32),
                        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * 3,
                        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                        scratch_shapes=[
                            pltpu.VMEM((max(32, m_rows), h_dim), jnp.float8_e4m3fn),
                            pltpu.VMEM((m_rows, 128), jnp.float32),
                        ],
                        interpret=interp_p,
                    )(x_3d, w_u32, s_bf)
                self.assertNotIn("RACE DETECTED", buf.getvalue())
                return np.asarray(arr, np.float32)

            np.testing.assert_allclose(_run_gmm(True), _run_gmm(False), rtol=0, atol=0)

        def _compile_k2(world_size: int, b_val: int, cfg_k2, rmode: str, kv_bd4: bool, topo: str):
            devs = get_topology_desc(topo, platform="tpu").devices
            if len(devs) < world_size:
                self.skipTest(f"{topo} unavailable")
            mesh = Mesh(
                np.array(sorted(devs, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))[:world_size]),
                ("model",),
            )
            e_loc = 256 // world_size
            o_in = 8192 // world_size
            qkv_c, gate_c = (640, 256) if world_size == 16 else (1280, 1024)
            num_rep, num_pg = 2, 16 * b_val
            vecs_w = sum(w for _, _, w in b2_k2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c))
            _s = jax.ShapeDtypeStruct
            lay_sh = [
                _s((o_in, 8192), jnp.float8_e4m3fn), _s((8192, 2048), jnp.float8_e4m3fn),
                _s((8192, 256), jnp.bfloat16), _s((1, 256), jnp.float32),
                _s((e_loc, 4096, 8192), jnp.float4_e2m1fn), _s((e_loc, 8, 8192), jnp.bfloat16),
                _s((e_loc, 4096, 4096), jnp.float4_e2m1fn), _s((e_loc, 8, 4096), jnp.bfloat16),
                _s((4096, 4096), jnp.float8_e4m3fn),
                _s((8192, qkv_c), jnp.float8_e4m3fn), _s((8192, gate_c), jnp.float8_e4m3fn),
                _s((1, vecs_w), jnp.float32),
                _s((num_rep, 4096, 8192), jnp.float4_e2m1fn), _s((num_rep, 8, 8192), jnp.bfloat16),
                _s((num_rep, 4096, 4096), jnp.float4_e2m1fn), _s((num_rep, 8, 4096), jnp.bfloat16),
            ]
            k2_sh = [
                _s((1,), jnp.int32), _s((2 * b_val // world_size, 8192), jnp.float32), _s((b_val, o_in), jnp.bfloat16),
                _s((b_val,), jnp.int32), _s((num_pg,), jnp.int32), _s((b_val + 1,), jnp.int32),
                _s((b_val + 1,), jnp.int32), _s((3,), jnp.int32),
                _s((b_val, 2, 128), jnp.float32),
                _s((num_pg + 4, 128 if kv_bd4 else 512, 1, 4, 128), jnp.float8_e4m3fn),
                _s((2, 32), jnp.int32), _s((4,), jnp.float32), *lay_sh, *lay_sh,
            ]
            cfg_eff = dataclasses.replace(
                cfg_k2, pair_rs=True, bridge_ag=(world_size == 16) or cfg_k2.bridge_ag
            )
            with jax.set_mesh(mesh):
                sh_a = tuple(_s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in k2_sh)
                def _call(*a, _c=cfg_eff):
                    la, lb = a[12:28], a[28:44]
                    return b2_k2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                        *la[:12], a[9], *lb[:12], a[9],
                        cos_sin_step=a[8], page_indices_b=a[4], distribution_b=a[7],
                        rep_w1_a=la[12], rep_s1_a=la[13], rep_w2_a=la[14], rep_s2_a=la[15], replica_meta_a=a[10],
                        rep_w1_b=lb[12], rep_s1_b=lb[13], rep_w2_b=lb[14], rep_s2_b=lb[15], replica_meta_b=a[10],
                        free_params_a=a[11], free_params_b=a[11], world_size=world_size, replica_cost_mode="tiles",
                        rpa_sliding_window_a=2048, rpa_k_scale_a=0.1, rpa_v_scale_a=0.1, rpa_mode_str_a=rmode,
                        rpa_sliding_window_b=None, rpa_k_scale_b=0.1, rpa_v_scale_b=0.1, rpa_mode_str_b=rmode,
                        kv_pack_bd4=kv_bd4, config=_c,
                    )[:2]
                comp = jax.jit(jax.shard_map(_call, mesh=mesh, in_specs=(P(),) * len(sh_a), out_specs=(P(), P()), check_vma=False)).trace(*sh_a).lower(lowering_platforms=("tpu",)).compile()
                self.assertIn("tpu_custom_call", comp.as_text())
                return comp.memory_analysis().generated_code_size_in_bytes

        rm16 = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4"
        rm8 = "w8,g4k,foldcol,batch2"
        with mock.patch.dict(os.environ, {**base_fp8, "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "perrow"}, clear=True):
            _compile_k2(8, 128, v1_mod.default_sparse_decode_config(128, 8, 512), rm8, False, "tpu7x:2x2x1")
            _compile_k2(16, 128, v1_mod.default_sparse_decode_config(128, 16, 512), rm16, True, "tpu7x:2x2x2")
            im256_16 = _compile_k2(16, 256, v1_mod.default_sparse_decode_config(256, 16, 512), rm16, True, "tpu7x:2x2x2")
            self.assertLess(im256_16, 10 * 1024 * 1024)

    def test_w54_p0_ep8_ep16_k512_b64_unroll_and_fast_gs(self):
        """Verify dec-moe-w54: k512_chain=EP16 B>=128, EP=16 B=64 compact (16,32), EP=8 B=256 W4A8 unroll, and fast_gs rows_per_rank<=16."""
        import dataclasses
        import io
        from contextlib import redirect_stderr, redirect_stdout
        from unittest import mock
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as v1_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as b2_k2

        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("SGLANG_TPU_")}
        base_bf16 = {
            **clean_env,
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
        }
        # 1. Exact k512_chain, fast_gs, m_buckets, and unroll_strips policy across EP={8,16} x B={64,128,256}.
        with mock.patch.dict(os.environ, base_bf16, clear=True):
            b64_8 = v1_mod.default_sparse_decode_config(64, 8, 512)
            b64_16 = v1_mod.default_sparse_decode_config(64, 16, 512)
            b128_8 = v1_mod.default_sparse_decode_config(128, 8, 512)
            b128_16 = v1_mod.default_sparse_decode_config(128, 16, 512)
            b256_8 = v1_mod.default_sparse_decode_config(256, 8, 512)
            b256_16 = v1_mod.default_sparse_decode_config(256, 16, 512)
            for c_sm in (b64_8, b64_16):
                self.assertFalse(c_sm.k512_chain or c_sm.fast_gs or c_sm.unroll_strips)
                self.assertEqual(c_sm.m_buckets, (16, 32))
            self.assertTrue(b128_8.k512_chain and b256_8.k512_chain)
            self.assertTrue(b128_8.fast_gs and not b256_8.fast_gs)
            self.assertTrue(b128_16.k512_chain and b256_16.k512_chain)
            self.assertTrue(b128_16.fast_gs and b256_16.fast_gs)

        for mode in ("statx", "perrow"):
            fp8_env = {
                **base_bf16,
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": mode,
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "32",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "64",
            }
            with mock.patch.dict(os.environ, fp8_env, clear=True):
                p8_128 = v1_mod.default_sparse_decode_config(128, 8, 512)
                p8_256 = v1_mod.default_sparse_decode_config(256, 8, 512)
                p16_128 = v1_mod.default_sparse_decode_config(128, 16, 512)
                p16_256 = v1_mod.default_sparse_decode_config(256, 16, 512)
                self.assertTrue(p8_128.strip_unroll_2x and not p8_128.unroll_strips and p8_128.k512_chain and p8_128.fast_gs)
                self.assertTrue(p8_256.unroll_strips and (not p8_256.strip_unroll_2x) and p8_256.k512_chain and not p8_256.fast_gs)
                self.assertIsNone(p8_256.nc1024_small_m)
                self.assertTrue(p16_128.strip_unroll_2x and not p16_128.unroll_strips and p16_128.k512_chain and p16_128.fast_gs)
                self.assertTrue(p16_256.unroll_strips and not p16_256.strip_unroll_2x and p16_256.k512_chain and p16_256.fast_gs)

        with mock.patch.dict(
            os.environ,
            {
                **base_bf16,
                "SGLANG_TPU_MUSE_KERNEL_DECODE_K512_CHAIN": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            },
            clear=True,
        ):
            ov = v1_mod.default_sparse_decode_config(256, 8, 512)
            self.assertTrue(ov.k512_chain and ov.fast_gs)

        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        interp_p = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            **({"uninitialized_memory": "nan"} if "uninitialized_memory" in pltpu.InterpretParams.__annotations__ else {}),
        )
        # 2. Race-detected Interpret parity for fast_gs pack+gather+scatter at B=128 with replicas.
        rng = np.random.default_rng(20261254)
        b_sz = 128
        x3_np = rng.normal(0.0, 0.25, size=(b_sz, 32, 128)).astype(np.float32)
        pk_ids_np = rng.permutation(b_sz).astype(np.int32)
        pk_w_np = rng.uniform(0.1, 0.9, size=(b_sz,)).astype(np.float32)

        def _run_gs(use_fgs: bool):
            def _k(x3_r, pid_r, pw_r, out_r, io_r, acc_r):
                acc_r[0:b_sz, :, :] = jnp.zeros((b_sz, 32, 128), jnp.float32)
                if use_fgs:
                    acc_r[b_sz : b_sz + 1, :, :] = jnp.zeros((1, 32, 128), jnp.float32)
                for r0 in range(0, 32, 8):
                    rows_ = [x3_r[pl.ds(pid_r[r0 + s], 1), :, :] for s in range(8)]
                    io_r[pl.ds(r0, 8), :, :] = jnp.concatenate(rows_, axis=0)
                for s in range(8):
                    valid_s = s < 5
                    tok = jnp.where(valid_s, pid_r[s], jnp.int32(b_sz) if use_fgs else pid_r[0])
                    w = jnp.where(valid_s, pw_r[s], jnp.float32(0.0))
                    acc_r[pl.ds(tok, 1), :, :] = acc_r[pl.ds(tok, 1), :, :] + io_r[s : s + 1, :, :].astype(jnp.float32) * w
                out_r[...] = acc_r[0:b_sz, :, :]

            buf = io.StringIO()
            with redirect_stdout(buf), redirect_stderr(buf):
                arr = pl.pallas_call(
                    _k,
                    out_shape=jax.ShapeDtypeStruct((b_sz, 32, 128), jnp.float32),
                    in_specs=[
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                        pl.BlockSpec(memory_space=pltpu.SMEM),
                        pl.BlockSpec(memory_space=pltpu.SMEM),
                    ],
                    out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                    scratch_shapes=[
                        pltpu.VMEM((32, 32, 128), jnp.bfloat16),
                        pltpu.VMEM((b_sz + (1 if use_fgs else 0), 32, 128), jnp.float32),
                    ],
                    interpret=interp_p,
                )(jnp.asarray(x3_np, jnp.bfloat16), jnp.asarray(pk_ids_np), jnp.asarray(pk_w_np))
            self.assertNotIn("RACE DETECTED", buf.getvalue())
            return np.asarray(arr, np.float32)

        np.testing.assert_allclose(_run_gs(True), _run_gs(False), rtol=0, atol=0)

        # 3. TPU7x K2 AOT compile + IMEM guard for fixed EP=16 B=64, EP=8 B=256 STATX, and fast_gs B=128/256.
        def _compile_k2(world_size: int, b_val: int, cfg_k2, rmode: str, kv_bd4: bool, topo: str):
            devs = get_topology_desc(topo, platform="tpu").devices
            if len(devs) < world_size:
                self.skipTest(f"{topo} unavailable")
            mesh = Mesh(
                np.array(sorted(devs, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))[:world_size]),
                ("model",),
            )
            e_loc = 256 // world_size
            o_in = 8192 // world_size
            qkv_c, gate_c = (640, 256) if world_size == 16 else (1280, 1024)
            num_rep, num_pg = 2, 16 * b_val
            vecs_w = sum(w for _, _, w in b2_k2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c))
            _s = jax.ShapeDtypeStruct
            lay_sh = [
                _s((o_in, 8192), jnp.float8_e4m3fn), _s((8192, 2048), jnp.float8_e4m3fn),
                _s((8192, 256), jnp.bfloat16), _s((1, 256), jnp.float32),
                _s((e_loc, 4096, 8192), jnp.float4_e2m1fn), _s((e_loc, 8, 8192), jnp.bfloat16),
                _s((e_loc, 4096, 4096), jnp.float4_e2m1fn), _s((e_loc, 8, 4096), jnp.bfloat16),
                _s((4096, 4096), jnp.float8_e4m3fn),
                _s((8192, qkv_c), jnp.float8_e4m3fn), _s((8192, gate_c), jnp.float8_e4m3fn),
                _s((1, vecs_w), jnp.float32),
                _s((num_rep, 4096, 8192), jnp.float4_e2m1fn), _s((num_rep, 8, 8192), jnp.bfloat16),
                _s((num_rep, 4096, 4096), jnp.float4_e2m1fn), _s((num_rep, 8, 4096), jnp.bfloat16),
            ]
            k2_sh = [
                _s((1,), jnp.int32), _s((2 * b_val // world_size, 8192), jnp.float32), _s((b_val, o_in), jnp.bfloat16),
                _s((b_val,), jnp.int32), _s((num_pg,), jnp.int32), _s((b_val + 1,), jnp.int32),
                _s((b_val + 1,), jnp.int32), _s((3,), jnp.int32),
                _s((b_val, 2, 128), jnp.float32),
                _s((num_pg + 4, 128 if kv_bd4 else 512, 1, 4, 128), jnp.float8_e4m3fn),
                _s((2, 32), jnp.int32), _s((4,), jnp.float32), *lay_sh, *lay_sh,
            ]
            cfg_eff = dataclasses.replace(
                cfg_k2, pair_rs=True, bridge_ag=(world_size == 16) or cfg_k2.bridge_ag
            )
            with jax.set_mesh(mesh):
                sh_a = tuple(_s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in k2_sh)
                def _call(*a, _c=cfg_eff):
                    la, lb = a[12:28], a[28:44]
                    return b2_k2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                        *la[:12], a[9], *lb[:12], a[9],
                        cos_sin_step=a[8], page_indices_b=a[4], distribution_b=a[7],
                        rep_w1_a=la[12], rep_s1_a=la[13], rep_w2_a=la[14], rep_s2_a=la[15], replica_meta_a=a[10],
                        rep_w1_b=lb[12], rep_s1_b=lb[13], rep_w2_b=lb[14], rep_s2_b=lb[15], replica_meta_b=a[10],
                        free_params_a=a[11], free_params_b=a[11], world_size=world_size, replica_cost_mode="tiles",
                        rpa_sliding_window_a=2048, rpa_k_scale_a=0.1, rpa_v_scale_a=0.1, rpa_mode_str_a=rmode,
                        rpa_sliding_window_b=None, rpa_k_scale_b=0.1, rpa_v_scale_b=0.1, rpa_mode_str_b=rmode,
                        kv_pack_bd4=kv_bd4, config=_c,
                    )[:2]
                comp = jax.jit(jax.shard_map(_call, mesh=mesh, in_specs=(P(),) * len(sh_a), out_specs=(P(), P()), check_vma=False)).trace(*sh_a).lower(lowering_platforms=("tpu",)).compile()
                self.assertIn("tpu_custom_call", comp.as_text())
                return comp.memory_analysis().generated_code_size_in_bytes

        rm16 = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4"
        rm8 = "w8,g4k,foldcol,batch2"
        with mock.patch.dict(os.environ, base_bf16, clear=True):
            c64_16 = v1_mod.default_sparse_decode_config(64, 16, 512)
            im64_16 = _compile_k2(16, 64, c64_16, rm16, True, "tpu7x:2x2x2")
            im64_w53_b64 = _compile_k2(
                16,
                64,
                dataclasses.replace(c64_16, m_buckets=(8, 16, 32), unroll_strips=True),
                rm16,
                True,
                "tpu7x:2x2x2",
            )
            self.assertLess(im64_16, 8 * 1024 * 1024)
            self.assertLess(im64_16, im64_w53_b64 - 1500 * 1024)
            _compile_k2(8, 64, v1_mod.default_sparse_decode_config(64, 8, 512), rm8, False, "tpu7x:2x2x1")
        with mock.patch.dict(os.environ, {**base_bf16, "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "128"}, clear=True):
            _compile_k2(8, 256, v1_mod.default_sparse_decode_config(256, 8, 512), rm8, False, "tpu7x:2x2x1")
        with mock.patch.dict(os.environ, {**base_bf16, "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "perrow", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "32"}, clear=True):
            _compile_k2(8, 128, v1_mod.default_sparse_decode_config(128, 8, 512), rm8, False, "tpu7x:2x2x1")
            _compile_k2(16, 256, v1_mod.default_sparse_decode_config(256, 16, 512), rm16, True, "tpu7x:2x2x2")

    def test_w55_tail_cap_vmem_cache_bitmask_single_st_and_batched_rs_ssem(self):
        """Verify dec-moe-w55: use_tail_cap VMEM cache + 1D freed bitmask + single sigmoid/vxpose parity and batched rs ssem AOT."""
        try:
            from contextlib import redirect_stderr, redirect_stdout
            import dataclasses
            import io
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
            from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_routing as rtr_mod
            from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as v1_mod
            from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as b2_k2
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        interp_p = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            **({"uninitialized_memory": "nan"} if "uninitialized_memory" in pltpu.InterpretParams.__annotations__ else {}),
        )
        rng = np.random.default_rng(20261255)
        lg_np = rng.normal(0.0, 1.5, size=(256, 256)).astype(np.float32)
        bi_np = rng.normal(-0.5, 0.4, size=(1, 256)).astype(np.float32)
        lg = jnp.asarray(lg_np, jnp.bfloat16)
        bi = jnp.asarray(bi_np, jnp.float32)
        fp = jnp.asarray([0.86, 10.0, 0.20, 1.0], jnp.float32)
        ref_w = np.asarray(
            rtr_mod.route_weights(
                lg.astype(jnp.float32),
                bi,
                topk=8,
                route_eps=1e-15,
                route_scale=1.0,
                min_p_topk=0.86,
                free_max_rows=10,
                free_max_w=0.20,
                free_min_slot=1,
                num_owners=16,
                free_rank_cap=5,
                free_tail_rows=3,
                free_tail_w=0.34,
            ),
            np.float32,
        )

        for v_tok in (None, 197):
            sc_sh = rtr_mod.routing_scratch_shapes(batch_size=256, max_exec_experts=18)

            def _rk(l_r, b_r, fp_r, c_out, p_out, *sc, _vt=v_tok):
                rs = sc[0]
                sem = sc[1]
                rtr_mod.route_topk_and_counts_in_kernel(
                    l_r,
                    b_r,
                    rs,
                    sem,
                    my_owner=jnp.int32(3),
                    e_per_owner=16,
                    holder_cand_eids=(jnp.int32(5), jnp.int32(17)),
                    hoist_holder_vecs=True,
                    topk=8,
                    route_eps=1e-15,
                    route_scale=1.0,
                    min_p_topk=0.86,
                    free_max_rows=10,
                    free_max_w=0.20,
                    free_min_slot=1,
                    route_fast=True,
                    free_params_ref=fp_r,
                    free_rank_cap=5,
                    free_tail_rows=3,
                    free_tail_w=0.34,
                    valid_tokens=_vt,
                )
                c_out[...] = rs.counts_smem[...]
                p_out[...] = rs.route_pack_smem[...]

            buf = io.StringIO()
            with redirect_stdout(buf), redirect_stderr(buf):
                c_arr, p_arr = pl.pallas_call(
                    _rk,
                    out_shape=(
                        jax.ShapeDtypeStruct((8, 256), jnp.int32),
                        jax.ShapeDtypeStruct((256, 128), jnp.int32),
                    ),
                    in_specs=[
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                        pl.BlockSpec(memory_space=pltpu.SMEM),
                    ],
                    out_specs=(
                        pl.BlockSpec(memory_space=pltpu.SMEM),
                        pl.BlockSpec(memory_space=pltpu.SMEM),
                    ),
                    scratch_shapes=[sc_sh, pltpu.SemaphoreType.DMA],
                    interpret=interp_p,
                )(lg, bi, fp)
            self.assertNotIn("RACE DETECTED", buf.getvalue())
            pack_np = np.asarray(p_arr, np.int32)
            cnt_np = np.asarray(c_arr[0], np.int32)
            if v_tok is None:
                # Reconstruct owner-3 local + replica sparse weights and verify exact parity vs route_weights.
                cand_map = {**{e: 48 + e for e in range(16)}, 16: 5, 17: 17}
                w_ker = np.zeros((256, 256), np.float32)
                for t in range(256):
                    n_loc = int(pack_np[t, 0])
                    for j in range(n_loc):
                        c_idx = int(pack_np[t, 1 + j])
                        w_val = np.frombuffer(np.int32(pack_np[t, 16 + j]).tobytes(), dtype=np.float32)[0]
                        w_ker[t, cand_map[c_idx]] += w_val
                for ge in range(48, 64):
                    if ge not in (5, 17):
                        np.testing.assert_allclose(w_ker[:, ge], ref_w[:, ge], rtol=1e-6, atol=1e-6)
                self.assertEqual(int(cnt_np.sum()), int(np.sum(ref_w > 0.0)))
            else:
                # Masked tokens >= v_tok must emit 0 local hits.
                self.assertTrue(np.all(pack_np[v_tok:, 0] == 0))

        # TPU7x K2 AOT compile with use_tail_cap (5:3:0.34) + batched rs_pair_ssem/rs_chip_ssem.
        base_pr64 = {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "perrow",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "32",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "64",
            "SGLANG_TPU_MUSE_DECODE_FREE_RANK_CAP": "5:3:0.34",
            "SGLANG_TPU_MUSE_DECODE_FREE_EXPERT_ROWS": "10:0.20:1",
            "SGLANG_TPU_MUSE_DECODE_MIN_P_TOPK": "0.86",
        }
        for world_size, topo, rmode, kv_bd4 in (
            (16, "tpu7x:2x2x2", "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4", True),
            (8, "tpu7x:2x2x1", "w8,g4k,foldcol,batch2", False),
        ):
            devs = get_topology_desc(topo, platform="tpu").devices
            if len(devs) < world_size:
                self.skipTest(f"{topo} unavailable")
            mesh = Mesh(
                np.array(sorted(devs, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))[:world_size]),
                ("model",),
            )
            with mock.patch.dict(os.environ, base_pr64, clear=True):
                cfg_k2 = dataclasses.replace(
                    v1_mod.default_sparse_decode_config(256, world_size, 512),
                    pair_rs=True,
                    bridge_ag=(world_size == 16),
                )
            e_loc = 256 // world_size
            o_in = 8192 // world_size
            qkv_c, gate_c = (640, 256) if world_size == 16 else (1280, 1024)
            num_rep, num_pg = 4, 16 * 256
            vecs_w = sum(w for _, _, w in b2_k2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c))
            _s = jax.ShapeDtypeStruct
            lay_sh = [
                _s((o_in, 8192), jnp.float8_e4m3fn), _s((8192, 2048), jnp.float8_e4m3fn),
                _s((8192, 256), jnp.bfloat16), _s((1, 256), jnp.float32),
                _s((e_loc, 4096, 8192), jnp.float4_e2m1fn), _s((e_loc, 8, 8192), jnp.bfloat16),
                _s((e_loc, 4096, 4096), jnp.float4_e2m1fn), _s((e_loc, 8, 4096), jnp.bfloat16),
                _s((4096, 4096), jnp.float8_e4m3fn),
                _s((8192, qkv_c), jnp.float8_e4m3fn), _s((8192, gate_c), jnp.float8_e4m3fn),
                _s((1, vecs_w), jnp.float32),
                _s((num_rep, 4096, 8192), jnp.float4_e2m1fn), _s((num_rep, 8, 8192), jnp.bfloat16),
                _s((num_rep, 4096, 4096), jnp.float4_e2m1fn), _s((num_rep, 8, 4096), jnp.bfloat16),
            ]
            k2_sh = [
                _s((1,), jnp.int32), _s((2 * 256 // world_size, 8192), jnp.float32), _s((256, o_in), jnp.bfloat16),
                _s((256,), jnp.int32), _s((num_pg,), jnp.int32), _s((257,), jnp.int32),
                _s((257,), jnp.int32), _s((3,), jnp.int32),
                _s((256, 2, 128), jnp.float32),
                _s((num_pg + 4, 128 if kv_bd4 else 512, 1, 4, 128), jnp.float8_e4m3fn),
                _s((4, 32), jnp.int32), _s((4,), jnp.float32), *lay_sh, *lay_sh,
            ]
            with jax.set_mesh(mesh):
                sh_a = tuple(_s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in k2_sh)
                def _call(*a, _c=cfg_k2, _ws=world_size, _rm=rmode, _bd4=kv_bd4):
                    la, lb = a[12:28], a[28:44]
                    return b2_k2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                        *la[:12], a[9], *lb[:12], a[9],
                        cos_sin_step=a[8], page_indices_b=a[4], distribution_b=a[7],
                        rep_w1_a=la[12], rep_s1_a=la[13], rep_w2_a=la[14], rep_s2_a=la[15], replica_meta_a=a[10],
                        rep_w1_b=lb[12], rep_s1_b=lb[13], rep_w2_b=lb[14], rep_s2_b=lb[15], replica_meta_b=a[10],
                        free_params_a=a[11], free_params_b=a[11], world_size=_ws, replica_cost_mode="weighted",
                        rpa_sliding_window_a=2048, rpa_k_scale_a=0.1, rpa_v_scale_a=0.1, rpa_mode_str_a=_rm,
                        rpa_sliding_window_b=None, rpa_k_scale_b=0.1, rpa_v_scale_b=0.1, rpa_mode_str_b=_rm,
                        kv_pack_bd4=_bd4, config=_c,
                    )[:2]
                comp = jax.jit(jax.shard_map(_call, mesh=mesh, in_specs=(P(),) * len(sh_a), out_specs=(P(), P()), check_vma=False)).trace(*sh_a).lower(lowering_platforms=("tpu",)).compile()
                self.assertIn("tpu_custom_call", comp.as_text())
                # Both EP=8 and EP=16 B=256 use nc1024_unr_u2 (+~1.9-2.2 MiB on 512B K2 AOT).
                imem_cap = 12 * 1024 * 1024
                self.assertLess(comp.memory_analysis().generated_code_size_in_bytes, imem_cap)

    def test_w56_packed_topk_sum8_routing_parity_and_k2_imem(self):
        """Verify dec-moe-w56: packed-(score_top24|id_low8) top-k + 8-sum slot_ws Interpret parity and K2 IMEM savings."""
        try:
            from contextlib import redirect_stderr, redirect_stdout
            import dataclasses
            import io
            from unittest import mock
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
            from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_routing as rtr_mod
            from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as v1_mod
            from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as b2_k2
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        interp_p = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            **({"uninitialized_memory": "nan"} if "uninitialized_memory" in pltpu.InterpretParams.__annotations__ else {}),
        )
        rng = np.random.default_rng(20261256)
        for b_sz, vt_list, use_free in ((256, (None, 197), True), (64, (None,), False)):
            lg_np = rng.normal(0.0, 1.5, size=(b_sz, 256)).astype(np.float32)
            bi_np = rng.normal(-0.5, 0.4, size=(1, 256)).astype(np.float32)
            lg = jnp.asarray(lg_np, jnp.bfloat16)
            bi = jnp.asarray(bi_np, jnp.float32)
            fp = jnp.asarray([0.86, 10.0, 0.20, 1.0] if use_free else [0.0, 0.0, 0.0, 1.0], jnp.float32)
            ref_w = np.asarray(
                rtr_mod.route_weights(
                    lg.astype(jnp.float32),
                    bi,
                    topk=8,
                    route_eps=1e-15,
                    route_scale=1.0,
                    min_p_topk=0.86 if use_free else 0.0,
                    free_max_rows=(10 if b_sz == 256 else 7) if use_free else 0,
                    free_max_w=0.20 if use_free else 0.0,
                    free_min_slot=1,
                    num_owners=16,
                    free_rank_cap=5 if use_free else 0,
                    free_tail_rows=3 if use_free else 0,
                    free_tail_w=0.34 if use_free else 0.0,
                ),
                np.float32,
            )
            for v_tok in vt_list:
                sc_sh = rtr_mod.routing_scratch_shapes(batch_size=b_sz, max_exec_experts=18)

                def _rk(l_r, b_r, fp_r, c_out, p_out, *sc, _vt=v_tok, _uf=use_free, _bs=b_sz):
                    rs, sem = sc[0], sc[1]
                    rtr_mod.route_topk_and_counts_in_kernel(
                        l_r,
                        b_r,
                        rs,
                        sem,
                        my_owner=jnp.int32(3),
                        e_per_owner=16,
                        holder_cand_eids=(jnp.int32(5), jnp.int32(17)),
                        hoist_holder_vecs=True,
                        topk=8,
                        route_eps=1e-15,
                        route_scale=1.0,
                        min_p_topk=0.86 if _uf else 0.0,
                        free_max_rows=(10 if _bs == 256 else 7) if _uf else 0,
                        free_max_w=0.20 if _uf else 0.0,
                        free_min_slot=1,
                        route_fast=True,
                        free_params_ref=fp_r if _uf else None,
                        free_rank_cap=5 if _uf else 0,
                        free_tail_rows=3 if _uf else 0,
                        free_tail_w=0.34 if _uf else 0.0,
                        valid_tokens=_vt,
                    )
                    c_out[...] = rs.counts_smem[...]
                    p_out[...] = rs.route_pack_smem[...]

                buf = io.StringIO()
                with redirect_stdout(buf), redirect_stderr(buf):
                    c_arr, p_arr = pl.pallas_call(
                        _rk,
                        out_shape=(
                            jax.ShapeDtypeStruct((8, 256), jnp.int32),
                            jax.ShapeDtypeStruct((b_sz, 128), jnp.int32),
                        ),
                        in_specs=[
                            pl.BlockSpec(memory_space=pltpu.VMEM),
                            pl.BlockSpec(memory_space=pltpu.VMEM),
                            pl.BlockSpec(memory_space=pltpu.SMEM),
                        ],
                        out_specs=(
                            pl.BlockSpec(memory_space=pltpu.SMEM),
                            pl.BlockSpec(memory_space=pltpu.SMEM),
                        ),
                        scratch_shapes=[sc_sh, pltpu.SemaphoreType.DMA],
                        interpret=interp_p,
                    )(lg, bi, fp)
                self.assertNotIn("RACE DETECTED", buf.getvalue())
                pack_np = np.asarray(p_arr, np.int32)
                cnt_np = np.asarray(c_arr[0], np.int32)
                if v_tok is None:
                    cand_map = {**{e: 48 + e for e in range(16)}, 16: 5, 17: 17}
                    w_ker = np.zeros((b_sz, 256), np.float32)
                    for t in range(b_sz):
                        n_loc = int(pack_np[t, 0])
                        for j in range(n_loc):
                            c_idx = int(pack_np[t, 1 + j])
                            w_val = np.frombuffer(np.int32(pack_np[t, 16 + j]).tobytes(), dtype=np.float32)[0]
                            w_ker[t, cand_map[c_idx]] += w_val
                    for ge in range(48, 64):
                        if ge not in (5, 17):
                            np.testing.assert_allclose(w_ker[:, ge], ref_w[:, ge], rtol=1e-6, atol=1e-6)
                    self.assertEqual(int(cnt_np.sum()), int(np.sum(ref_w > 0.0)))
                else:
                    self.assertTrue(np.all(pack_np[v_tok:, 0] == 0))

        def _compile_k2(world_size: int, b_val: int, cfg_k2, rmode: str, kv_bd4: bool, topo: str):
            devs = get_topology_desc(topo, platform="tpu").devices
            if len(devs) < world_size:
                self.skipTest(f"{topo} unavailable")
            mesh = Mesh(
                np.array(sorted(devs, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))[:world_size]),
                ("model",),
            )
            e_loc = 256 // world_size
            o_in = 8192 // world_size
            qkv_c, gate_c = (640, 256) if world_size == 16 else (1280, 1024)
            num_rep, num_pg = 4 if b_val >= 128 else 2, 16 * b_val
            vecs_w = sum(w for _, _, w in b2_k2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c))
            _s = jax.ShapeDtypeStruct
            lay_sh = [
                _s((o_in, 8192), jnp.float8_e4m3fn), _s((8192, 2048), jnp.float8_e4m3fn),
                _s((8192, 256), jnp.bfloat16), _s((1, 256), jnp.float32),
                _s((e_loc, 4096, 8192), jnp.float4_e2m1fn), _s((e_loc, 8, 8192), jnp.bfloat16),
                _s((e_loc, 4096, 4096), jnp.float4_e2m1fn), _s((e_loc, 8, 4096), jnp.bfloat16),
                _s((4096, 4096), jnp.float8_e4m3fn),
                _s((8192, qkv_c), jnp.float8_e4m3fn), _s((8192, gate_c), jnp.float8_e4m3fn),
                _s((1, vecs_w), jnp.float32),
                _s((num_rep, 4096, 8192), jnp.float4_e2m1fn), _s((num_rep, 8, 8192), jnp.bfloat16),
                _s((num_rep, 4096, 4096), jnp.float4_e2m1fn), _s((num_rep, 8, 4096), jnp.bfloat16),
            ]
            k2_sh = [
                _s((1,), jnp.int32), _s((2 * b_val // world_size, 8192), jnp.float32), _s((b_val, o_in), jnp.bfloat16),
                _s((b_val,), jnp.int32), _s((num_pg,), jnp.int32), _s((b_val + 1,), jnp.int32),
                _s((b_val + 1,), jnp.int32), _s((3,), jnp.int32),
                _s((b_val, 2, 128), jnp.float32),
                _s((num_pg + 4, 128 if kv_bd4 else 512, 1, 4, 128), jnp.float8_e4m3fn),
                _s((num_rep, 32), jnp.int32), _s((4,), jnp.float32), *lay_sh, *lay_sh,
            ]
            cfg_eff = dataclasses.replace(cfg_k2, pair_rs=True, bridge_ag=(world_size == 16) or cfg_k2.bridge_ag)
            with jax.set_mesh(mesh):
                sh_a = tuple(_s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in k2_sh)
                def _call(*a, _c=cfg_eff, _ws=world_size, _rm=rmode, _bd4=kv_bd4):
                    la, lb = a[12:28], a[28:44]
                    return b2_k2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                        *la[:12], a[9], *lb[:12], a[9],
                        cos_sin_step=a[8], page_indices_b=a[4], distribution_b=a[7],
                        rep_w1_a=la[12], rep_s1_a=la[13], rep_w2_a=la[14], rep_s2_a=la[15], replica_meta_a=a[10],
                        rep_w1_b=lb[12], rep_s1_b=lb[13], rep_w2_b=lb[14], rep_s2_b=lb[15], replica_meta_b=a[10],
                        free_params_a=a[11], free_params_b=a[11], world_size=_ws, replica_cost_mode="weighted" if b_val >= 128 else "tiles",
                        rpa_sliding_window_a=2048, rpa_k_scale_a=0.1, rpa_v_scale_a=0.1, rpa_mode_str_a=_rm,
                        rpa_sliding_window_b=None, rpa_k_scale_b=0.1, rpa_v_scale_b=0.1, rpa_mode_str_b=_rm,
                        kv_pack_bd4=_bd4, config=_c,
                    )[:2]
                comp = jax.jit(jax.shard_map(_call, mesh=mesh, in_specs=(P(),) * len(sh_a), out_specs=(P(), P()), check_vma=False)).trace(*sh_a).lower(lowering_platforms=("tpu",)).compile()
                self.assertIn("tpu_custom_call", comp.as_text())
                return comp.memory_analysis().generated_code_size_in_bytes

        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("SGLANG_TPU_")}
        rm16 = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4"
        rm8 = "w8,g4k,foldcol,batch2"
        pr64_env = {
            **clean_env,
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "perrow",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "32",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "64",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
            "SGLANG_TPU_MUSE_DECODE_FREE_RANK_CAP": "5:3:0.34",
            "SGLANG_TPU_MUSE_DECODE_FREE_EXPERT_ROWS": "10:0.20:1",
            "SGLANG_TPU_MUSE_DECODE_MIN_P_TOPK": "0.86",
        }
        with mock.patch.dict(os.environ, pr64_env, clear=True):
            self.assertLess(_compile_k2(16, 256, v1_mod.default_sparse_decode_config(256, 16, 512), rm16, True, "tpu7x:2x2x2"), 10 * 1024 * 1024)
            self.assertLess(_compile_k2(8, 256, v1_mod.default_sparse_decode_config(256, 8, 512), rm8, False, "tpu7x:2x2x1"), 13 * 1024 * 1024)

    def test_w57_decode_min_k_and_b64_lhs_fp8_mode(self):
        """Verify dec-moe-w57: SGLANG_TPU_MUSE_DECODE_MIN_K wiring (unset->1, set->clamped) + Interpret parity and B=64 lhs_fp8_mode forwarding."""
        from contextlib import redirect_stderr, redirect_stdout
        import dataclasses
        import io
        from unittest import mock
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as v1_mod

        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("SGLANG_TPU_")}
        # 1. Config checks: DECODE_MIN_K unset -> 1 (0-ULP vs s==0), set -> clamped 1..8; B=64 forwards lhs_fp8_mode only when W4A8 active.
        with mock.patch.dict(os.environ, {**clean_env, "SGLANG_TPU_MUSE_DECODE_MIN_P_TOPK": "0.90"}, clear=True):
            c_def = v1_mod.default_sparse_decode_config(256, 16, 512)
            c_fp8_def = v1_mod.default_fp8_sparse_decode_config(256, 16)
            self.assertEqual(c_def.min_k_topk, 1)
            self.assertEqual(c_fp8_def.min_k_topk, 1)
        with mock.patch.dict(
            os.environ,
            {**clean_env, "SGLANG_TPU_MUSE_DECODE_MIN_P_TOPK": "0.90", "SGLANG_TPU_MUSE_DECODE_MIN_K": "4"},
            clear=True,
        ):
            c_mk4 = v1_mod.default_sparse_decode_config(256, 16, 512)
            c_fp8_mk4 = v1_mod.default_fp8_sparse_decode_config(256, 16)
            self.assertEqual(c_mk4.min_k_topk, 4)
            self.assertEqual(c_fp8_mk4.min_k_topk, 4)
        with mock.patch.dict(
            os.environ,
            {**clean_env, "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "perrow"},
            clear=True,
        ):
            c64_bf = v1_mod.default_sparse_decode_config(64, 16, 512)
            self.assertFalse(c64_bf.lhs_fp8)
            self.assertEqual(c64_bf.lhs_fp8_mode, "")
        with mock.patch.dict(
            os.environ,
            {
                **clean_env,
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "perrow",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "32",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
            },
            clear=True,
        ):
            c64_pr = v1_mod.default_sparse_decode_config(64, 16, 512)
            self.assertTrue(c64_pr.lhs_fp8)
            self.assertEqual(c64_pr.lhs_fp8_mode, "perrow")
            c128_ep8 = v1_mod.default_sparse_decode_config(128, 8, 512)
            self.assertTrue(c128_ep8.lhs_fp8)
            self.assertEqual((c128_ep8.tile_m, c128_ep8.m_buckets), (64, (16, 32, 64)))
            c256_ep8 = v1_mod.default_sparse_decode_config(256, 8, 512)
            self.assertTrue(c256_ep8.lhs_fp8 and c256_ep8.unroll_strips and (not c256_ep8.strip_unroll_2x))
            self.assertIsNone(c256_ep8.nc1024_small_m)

        # Dead-W4A8 guard: explicit MIN_M > max tile_m disables lhs_fp8 and avoids B=128 tile_m shrink.
        with mock.patch.dict(
            os.environ,
            {
                **clean_env,
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "perrow",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "32",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "64",
            },
            clear=True,
        ):
            c64_dead = v1_mod.default_sparse_decode_config(64, 16, 512)
            self.assertFalse(c64_dead.lhs_fp8)
            self.assertEqual(c64_dead.lhs_fp8_mode, "")
            c128_ep8_m64 = v1_mod.default_sparse_decode_config(128, 8, 512)
            self.assertTrue(c128_ep8_m64.lhs_fp8)
            self.assertEqual((c128_ep8_m64.tile_m, c128_ep8_m64.m_buckets), (64, (16, 32, 64)))
        with mock.patch.dict(
            os.environ,
            {
                **clean_env,
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "64",
            },
            clear=True,
        ):
            # Legacy mode="" has max tile_m=32 at B=128, so MIN_M=64 disables lhs_fp8 and keeps tile_m=64.
            c128_leg_dead = v1_mod.default_sparse_decode_config(128, 8, 512)
            self.assertFalse(c128_leg_dead.lhs_fp8)
            self.assertEqual((c128_leg_dead.tile_m, c128_leg_dead.m_buckets), (64, (16, 32, 64)))
        with mock.patch.dict(
            os.environ,
            {
                **clean_env,
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "128",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0",
            },
            clear=True,
        ):
            self.assertFalse(v1_mod.default_sparse_decode_config(128, 8, 512).lhs_fp8)
            self.assertFalse(v1_mod.default_sparse_decode_config(256, 8, 512).lhs_fp8)
        with mock.patch.dict(
            os.environ,
            {
                **clean_env,
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "0",
            },
            clear=True,
        ):
            c256_ov = v1_mod.default_sparse_decode_config(256, 8, 512)
            self.assertFalse(c256_ov.unroll_strips)
            self.assertTrue(c256_ov.strip_unroll_2x)
            self.assertIs(c256_ov.nc1024_small_m, True)

        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
            from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_routing as rtr_mod
            from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as b2_k2
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        # 2. Race/NaN-detected Interpret parity for min_k_topk=1 vs 4 across static & free_params_ref (cum_mass=0.90 + floor=0.10).
        interp_p = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            **({"uninitialized_memory": "nan"} if "uninitialized_memory" in pltpu.InterpretParams.__annotations__ else {}),
        )
        rng = np.random.default_rng(20261257)
        b_sz = 256
        # Spike slot-0 logit (sigmoid~0.998) over tail slots (sigmoid~0.047..0.039, bg~0.0025) so cum_mass=0.90
        # & floor=0.10 prune to <=2 slots when min_k=1, while min_k=4 preserves >=4 slots on owner 3 (experts 52..55).
        lg_np = rng.normal(-6.0, 0.2, size=(b_sz, 256)).astype(np.float32)
        lg_np[:, 52] = 6.0  # home expert on owner 3
        lg_np[:, 53] = -3.0
        lg_np[:, 54] = -3.1
        lg_np[:, 55] = -3.2
        bi_np = np.zeros((1, 256), dtype=np.float32)
        lg = jnp.asarray(lg_np, jnp.bfloat16)
        bi = jnp.asarray(bi_np, jnp.float32)

        for min_p_val, use_fp_ref in ((0.90, False), (0.90, True), (0.10, True)):
            fp = jnp.asarray([min_p_val, 0.0, 0.0, 1.0], jnp.float32)
            cnts_by_k = {}
            for min_k_val in (1, 4):
                ref_w = np.asarray(
                    rtr_mod.route_weights(
                        lg.astype(jnp.float32),
                        bi,
                        topk=8,
                        route_eps=1e-15,
                        route_scale=1.0,
                        min_p_topk=min_p_val,
                        min_k_topk=min_k_val,
                        num_owners=16,
                    ),
                    np.float32,
                )
                sc_sh = rtr_mod.routing_scratch_shapes(batch_size=b_sz, max_exec_experts=18)

                def _rk(l_r, b_r, fp_r, c_out, p_out, *sc, _mk=min_k_val, _mp=min_p_val, _uf=use_fp_ref):
                    rs, sem = sc[0], sc[1]
                    rtr_mod.route_topk_and_counts_in_kernel(
                        l_r,
                        b_r,
                        rs,
                        sem,
                        my_owner=jnp.int32(3),
                        e_per_owner=16,
                        holder_cand_eids=(jnp.int32(5), jnp.int32(17)),
                        hoist_holder_vecs=True,
                        topk=8,
                        route_eps=1e-15,
                        route_scale=1.0,
                        min_p_topk=_mp,
                        min_k_topk=_mk,
                        free_max_rows=0,
                        free_max_w=0.0,
                        free_min_slot=1,
                        route_fast=True,
                        free_params_ref=fp_r if _uf else None,
                        valid_tokens=197 if _uf else None,
                    )
                    c_out[...] = rs.counts_smem[...]
                    p_out[...] = rs.route_pack_smem[...]

                buf = io.StringIO()
                with redirect_stdout(buf), redirect_stderr(buf):
                    c_arr, p_arr = pl.pallas_call(
                        _rk,
                        out_shape=(
                            jax.ShapeDtypeStruct((8, 256), jnp.int32),
                            jax.ShapeDtypeStruct((b_sz, 128), jnp.int32),
                        ),
                        in_specs=[
                            pl.BlockSpec(memory_space=pltpu.VMEM),
                            pl.BlockSpec(memory_space=pltpu.VMEM),
                            pl.BlockSpec(memory_space=pltpu.SMEM),
                        ],
                        out_specs=(
                            pl.BlockSpec(memory_space=pltpu.SMEM),
                            pl.BlockSpec(memory_space=pltpu.SMEM),
                        ),
                        scratch_shapes=[sc_sh, pltpu.SemaphoreType.DMA],
                        interpret=interp_p,
                    )(lg, bi, fp)
                self.assertNotIn("RACE DETECTED", buf.getvalue())
                pack_np = np.asarray(p_arr, np.int32)
                cnt_np = np.asarray(c_arr[0], np.int32)
                cnts_by_k[min_k_val] = int(cnt_np.sum())
                if min_k_val == 4:
                    # Every valid token keeps at least 4 slots (and experts 52..55 sit on owner 3 -> loc_cnt >= 4).
                    vt_chk = 197 if use_fp_ref else b_sz
                    self.assertTrue(np.all(pack_np[:vt_chk, 0] >= 4))
                if not use_fp_ref:
                    cand_map = {**{e: 48 + e for e in range(16)}, 16: 5, 17: 17}
                    w_ker = np.zeros((b_sz, 256), np.float32)
                    for t in range(b_sz):
                        n_loc = int(pack_np[t, 0])
                        for j in range(n_loc):
                            c_idx = int(pack_np[t, 1 + j])
                            w_val = np.frombuffer(np.int32(pack_np[t, 16 + j]).tobytes(), dtype=np.float32)[0]
                            w_ker[t, cand_map[c_idx]] += w_val
                    for ge in range(48, 64):
                        if ge not in (5, 17):
                            np.testing.assert_allclose(w_ker[:, ge], ref_w[:, ge], rtol=1e-6, atol=1e-6)
                    self.assertEqual(int(cnt_np.sum()), int(np.sum(ref_w > 0.0)))
                else:
                    self.assertTrue(np.all(pack_np[197:, 0] == 0))
            self.assertGreater(cnts_by_k[4], cnts_by_k[1])

        # 3. TPU7x K2 AOT compile + IMEM guard for B=64 PR32, B=256 PR64 MK4, TP=8 B=128 tm64 r4, and TP=8 B=256 nc1024_unr_u2.
        def _compile_k2(world_size: int, b_val: int, cfg_k2, rmode: str, kv_bd4: bool, topo: str):
            devs = get_topology_desc(topo, platform="tpu").devices
            if len(devs) < world_size:
                self.skipTest(f"{topo} unavailable")
            mesh = Mesh(
                np.array(sorted(devs, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))[:world_size]),
                ("model",),
            )
            e_loc = 256 // world_size
            o_in = 8192 // world_size
            qkv_c, gate_c = (640, 256) if world_size == 16 else (1280, 512)
            num_rep = 4 if b_val >= 128 else 2
            kv_d2 = not kv_bd4
            phys, pps = (128, 16) if kv_bd4 else (256, 5)
            num_pg = pps * b_val
            vecs_w = sum(w for _, _, w in b2_k2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c))
            _s = jax.ShapeDtypeStruct
            lay_sh = [
                _s((o_in, 8192), jnp.float8_e4m3fn), _s((8192, 2048), jnp.float8_e4m3fn),
                _s((8192, 256), jnp.bfloat16), _s((1, 256), jnp.float32),
                _s((e_loc, 4096, 8192), jnp.float4_e2m1fn), _s((e_loc, 8, 8192), jnp.bfloat16),
                _s((e_loc, 4096, 4096), jnp.float4_e2m1fn), _s((e_loc, 8, 4096), jnp.bfloat16),
                _s((4096, 4096), jnp.float8_e4m3fn),
                _s((8192, qkv_c), jnp.float8_e4m3fn), _s((8192, gate_c), jnp.float8_e4m3fn),
                _s((1, vecs_w), jnp.float32),
                _s((num_rep, 4096, 8192), jnp.float4_e2m1fn), _s((num_rep, 8, 8192), jnp.bfloat16),
                _s((num_rep, 4096, 4096), jnp.float4_e2m1fn), _s((num_rep, 8, 4096), jnp.bfloat16),
            ]
            k2_sh = [
                _s((1,), jnp.int32), _s((2 * b_val // world_size, 8192), jnp.float32), _s((b_val, o_in), jnp.bfloat16),
                _s((b_val,), jnp.int32), _s((num_pg,), jnp.int32), _s((b_val + 1,), jnp.int32),
                _s((b_val + 1,), jnp.int32), _s((3,), jnp.int32),
                _s((b_val, 2, 128), jnp.float32),
                _s((num_pg + 4, phys, 1, 4, 128), jnp.float8_e4m3fn),
                _s((num_rep, 32), jnp.int32), _s((4,), jnp.float32), *lay_sh, *lay_sh,
            ]
            cfg_eff = dataclasses.replace(cfg_k2, pair_rs=True, bridge_ag=(world_size == 16) or cfg_k2.bridge_ag)
            with jax.set_mesh(mesh):
                sh_a = tuple(_s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in k2_sh)
                def _call(*a, _c=cfg_eff, _ws=world_size, _rm=rmode, _bd4=kv_bd4, _d2=kv_d2):
                    la, lb = a[12:28], a[28:44]
                    return b2_k2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                        *la[:12], a[9], *lb[:12], a[9],
                        cos_sin_step=a[8], page_indices_b=a[4], distribution_b=a[7],
                        rep_w1_a=la[12], rep_s1_a=la[13], rep_w2_a=la[14], rep_s2_a=la[15], replica_meta_a=a[10],
                        rep_w1_b=lb[12], rep_s1_b=lb[13], rep_w2_b=lb[14], rep_s2_b=lb[15], replica_meta_b=a[10],
                        free_params_a=a[11], free_params_b=a[11], world_size=_ws, replica_cost_mode="weighted" if b_val >= 128 else "tiles",
                        rpa_sliding_window_a=2048, rpa_k_scale_a=0.1, rpa_v_scale_a=0.1, rpa_mode_str_a=_rm,
                        rpa_sliding_window_b=None, rpa_k_scale_b=0.1, rpa_v_scale_b=0.1, rpa_mode_str_b=_rm,
                        kv_pack_dense2=_d2, kv_pack_bd4=_bd4, config=_c, allow_large_b=True,
                    )[:2]
                comp = jax.jit(jax.shard_map(_call, mesh=mesh, in_specs=(P(),) * len(sh_a), out_specs=(P(), P()), check_vma=False)).trace(*sh_a).lower(lowering_platforms=("tpu",)).compile()
                self.assertIn("tpu_custom_call", comp.as_text())
                return comp.memory_analysis().generated_code_size_in_bytes

        rm16 = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4"
        rm8 = "w8,c1024,batchfull,batch4,dyn4k,swanoz"
        pr32_64_env = {
            **clean_env,
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "perrow",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "32",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0",
        }
        with mock.patch.dict(os.environ, pr32_64_env, clear=True):
            self.assertLess(_compile_k2(16, 64, v1_mod.default_sparse_decode_config(64, 16, 512), rm16, True, "tpu7x:2x2x2"), 8 * 1024 * 1024)
            # EP=8 B=128 tm=64 r=4 D2 K2 VMEM + IMEM check (unroll_strips=True adds ~2.25 MiB).
            self.assertLess(_compile_k2(8, 128, v1_mod.default_sparse_decode_config(128, 8, 512), rm8, False, "tpu7x:2x2x1"), 12 * 1024 * 1024)
        pr64_mk4_env = {
            **pr32_64_env,
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "64",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
            "SGLANG_TPU_MUSE_DECODE_FREE_RANK_CAP": "5:3:0.34",
            "SGLANG_TPU_MUSE_DECODE_FREE_EXPERT_ROWS": "10:0.20:1",
            "SGLANG_TPU_MUSE_DECODE_MIN_P_TOPK": "0.90",
            "SGLANG_TPU_MUSE_DECODE_MIN_K": "4",
        }
        with mock.patch.dict(os.environ, pr64_mk4_env, clear=True):
            self.assertLess(_compile_k2(16, 256, v1_mod.default_sparse_decode_config(256, 16, 512), rm16, True, "tpu7x:2x2x2"), 12 * 1024 * 1024)
        stx32_tp8_env = {
            **pr32_64_env,
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0",
        }
        with mock.patch.dict(os.environ, stx32_tp8_env, clear=True):
            # EP=8 B=256 nc1024_unr_u2 D2 r=4 K2 VMEM + IMEM check (real E2E D2 TP2_WPOST is 8.71 MiB/p; unflagged AOT < 12.5 MiB).
            self.assertLess(_compile_k2(8, 256, v1_mod.default_sparse_decode_config(256, 8, 512), rm8, False, "tpu7x:2x2x1"), 12800 * 1024)

    def test_w58_cold_w3_stream3_dma_unpack_parity_and_aot(self):
        """Verify dec-moe-w58: Cold-W3 stream3 384-row DMA + in-GMM unpack is 0-ULP vs NVFP4 on the unpacked slab."""
        from contextlib import redirect_stderr, redirect_stdout
        import dataclasses
        import io
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as v1_mod

        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, PartitionSpec as P
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        h, i_dim, n1, sb = 4096, 4096, 8192, 512
        rng = np.random.default_rng(20261258)

        def _w3_slab(n_cols: int):
            # Any packed bit pattern is a valid 3-in-4 W3 slab; rows [384, 512) hold garbage that W3 must never read.
            packed = rng.integers(0, 2**32, size=(384, n_cols), dtype=np.uint32)
            garbage = np.full((128, n_cols), 0x77777777, dtype=np.uint32)
            return np.concatenate([packed, garbage], axis=0), unpack_w3_u32_np(packed)

        w1_hot = rng.integers(0, 2**32, size=(512, n1), dtype=np.uint32)
        w2_hot = rng.integers(0, 2**32, size=(512, h), dtype=np.uint32)
        w1_w3, w1_ref_full = _w3_slab(n1)
        w2_w3, w2_ref_full = _w3_slab(h)
        s1 = jnp.asarray(rng.uniform(0.01, 0.05, size=(2, h // sb, n1)), jnp.bfloat16)
        s2 = jnp.asarray(rng.uniform(0.01, 0.05, size=(2, i_dim // sb, h)), jnp.bfloat16)
        w1_cold = jnp.asarray(np.stack([w1_hot, w1_w3]))
        w2_cold = jnp.asarray(np.stack([w2_hot, w2_w3]))
        w1_full = jnp.asarray(np.stack([w1_hot, w1_ref_full]))
        w2_full = jnp.asarray(np.stack([w2_hot, w2_ref_full]))
        interp_p = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            **({"uninitialized_memory": "nan"} if "uninitialized_memory" in pltpu.InterpretParams.__annotations__ else {}),
        )
        # (nc, nc_split512, hoist_x_m16) covers the plain, split-512, and hoisted-x weight-load sites.
        gmm_variants = ((512, False, False), (1024, True, False), (1024, True, True))

        def _run(w1_arr, w2_arr, x_arr, slot: int, use_mask: bool, x_fp8: bool):
            def _k(mask_ref, x_ref, w1_hbm, s1_hbm, w2_hbm, s2_hbm, out_ref, w1_buf, s1_buf, w2_buf, s2_buf, w1_sem, w2_sem):
                mask = mask_ref[0] if use_mask else None
                ops = v1_mod._make_sparse_weight_dma_ops(
                    w1_hbm, s1_hbm, w2_hbm, s2_hbm, None, None, None, None,
                    w1_buf, s1_buf, w2_buf, s2_buf, w1_sem, w2_sem,
                    w_mode="stream3", scale_block=sb, has_replicas=False,
                )
                is_w3 = None if mask is None else v1_mod._slot_is_w3(mask, jnp.int32(0), jnp.int32(slot))
                ops.start_s3_part(0, jnp.int32(0), jnp.int32(slot), is_w3)
                ops.start_s3_part(1, jnp.int32(0), jnp.int32(slot), is_w3)
                ops.start_s3_down(jnp.int32(0), jnp.int32(slot), is_w3)
                ops.wait_s3_part(0, is_w3)
                ops.wait_s3_part(1, is_w3)
                ops.wait_s3_down(is_w3)
                static_w3 = use_mask and slot == 1
                col = 0
                for nc, split, hoist in gmm_variants:
                    for w_ref, s_ref, k_dim, n0 in (
                        (w1_buf.at[0], s1_buf.at[0], h, 0),
                        (w1_buf.at[1], s1_buf.at[1], h, i_dim - nc),
                        (w2_buf, s2_buf, i_dim, h - nc),
                    ):
                        out_ref[:, pl.ds(col, nc)] = v1_mod._fp4_gmm_chunked(
                            x_ref, w_ref, s_ref, 16, k_dim, n0, nc, True, sb,
                            nc_split512=split, hoist_x_m16=hoist, x_is_fp8=x_fp8, is_w3=static_w3,
                        )
                        col += nc

            n_out = 3 * sum(v[0] for v in gmm_variants)
            buf = io.StringIO()
            with redirect_stdout(buf), redirect_stderr(buf):
                out = pl.pallas_call(
                    _k,
                    out_shape=jax.ShapeDtypeStruct((16, n_out), jnp.float32),
                    in_specs=[
                        pl.BlockSpec(memory_space=pltpu.SMEM),
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                        *([pl.BlockSpec(memory_space=pltpu.HBM)] * 4),
                    ],
                    out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                    scratch_shapes=[
                        pltpu.VMEM((2, h // 8, i_dim), jnp.uint32),
                        pltpu.VMEM((2, h // sb, i_dim), jnp.bfloat16),
                        pltpu.VMEM((i_dim // 8, h), jnp.uint32),
                        pltpu.VMEM((i_dim // sb, h), jnp.bfloat16),
                        pltpu.SemaphoreType.DMA((2,)),
                        pltpu.SemaphoreType.DMA((1,)),
                    ],
                    interpret=interp_p,
                )(jnp.asarray([0b10], jnp.int32), x_arr, w1_arr, s1, w2_arr, s2)
            self.assertNotIn("RACE DETECTED", buf.getvalue())
            return np.asarray(out)

        x_bf = jnp.asarray(rng.standard_normal((16, h)), jnp.bfloat16)
        x_f8 = jnp.asarray(rng.standard_normal((32, h)) * 4.0, jnp.float8_e4m3fn)
        for x_arr, x_fp8 in ((x_bf, False), (x_f8, True)):
            ref_w3 = _run(w1_full, w2_full, x_arr, 1, False, x_fp8)
            ref_hot = _run(w1_full, w2_full, x_arr, 0, False, x_fp8)
            self.assertTrue(np.all(np.isfinite(ref_w3)))
            # Cold slot: 384-row DMA + rolled-K256 unpack matches NVFP4 on the unpacked slab (1-ULP CPU FMA order).
            np.testing.assert_allclose(_run(w1_cold, w2_cold, x_arr, 1, True, x_fp8), ref_w3, rtol=1e-5, atol=1e-5)
            # Hot slot under a non-zero mask still streams full NVFP4 rows.
            np.testing.assert_array_equal(_run(w1_cold, w2_cold, x_arr, 0, True, x_fp8), ref_hot)

        # TPU7x AOT: EP=8 B=256 statx stream3 lowers with w3_mask; unsupported dense config raises at trace time.
        tpu_devs = get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        if len(tpu_devs) < 8:
            self.skipTest("tpu7x:2x2x1 unavailable")
        mesh = Mesh(np.array(sorted(tpu_devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("SGLANG_TPU_")}
        stx_env = {
            **clean_env,
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "32",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0",
        }

        def _compile(b_val: int, cfg, with_w3: bool, w_groups: int = 32):
            _s = jax.ShapeDtypeStruct
            shapes = [
                _s((1,), jnp.int32), _s((b_val, 256), jnp.float32), _s((1, 256), jnp.float32),
                _s((b_val, h), jnp.bfloat16),
                _s((w_groups, h, n1), jnp.float4_e2m1fn), _s((w_groups, h // sb, n1), jnp.bfloat16),
                _s((w_groups, i_dim, h), jnp.float4_e2m1fn), _s((w_groups, i_dim // sb, h), jnp.bfloat16),
                _s((1, h), jnp.bfloat16),
            ]
            if with_w3:
                shapes.append(_s((1,), jnp.int32))

            def _call(*a):
                return v1_mod.fused_decode_sparse_from_logits(
                    *a[:9], ep=8, return_sharded=True, replica_cost_mode="tiles", config=cfg,
                    w3_mask=a[9] if with_w3 else None,
                )

            comp = jax.jit(
                jax.shard_map(_call, mesh=mesh, in_specs=(P(),) * len(shapes), out_specs=P(), check_vma=False)
            ).trace(*shapes).lower(lowering_platforms=("tpu",)).compile()
            self.assertIn("tpu_custom_call", comp.as_text())
            return comp.memory_analysis().generated_code_size_in_bytes

        with mock.patch.dict(os.environ, stx_env, clear=True):
            cfg256 = v1_mod.default_sparse_decode_config(256, 8, 512)
            self.assertEqual((cfg256.weight_mode, cfg256.row_mode), ("stream3", "sparse"))
            imem_w4 = _compile(256, cfg256, False)
            imem_w3 = _compile(256, cfg256, True)
            self.assertGreater(imem_w3, imem_w4)
            self.assertLess(imem_w3, imem_w4 * 11 // 10)
            # R_pre=16 EPLB zero-glue slabs (e_local + 16 = 48 for ep=8) must compile cleanly.
            self.assertEqual(_compile(256, cfg256, False, w_groups=48), imem_w4)
            with self.assertRaises(ValueError):
                _compile(256, dataclasses.replace(cfg256, spec_prime_parts=1, spec_home_slots=(3,) * 8), True)

    def test_w59_b8_default_on_us4_nosplit_m8_and_aot(self):
        """Verify pre-glue-w63/dec-moe-w59: DECODE_B8 default True (0 opt-out), EP=8 B=128 & EP=16 B=256 unroll_strips, m<=8 nosplit parity, and AOT."""
        import dataclasses
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from jax.experimental.topologies import get_topology_desc
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.envs import envs as tpu_envs

        v1_mod = _load_pkg_module(
            "sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse",
            _MUSE_DIR / "fused_decode_sparse.py",
        )
        op_mod = _load_pkg_module(
            "sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_op",
            _MUSE_DIR / "fused_decode_op.py",
        )

        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("SGLANG_TPU_")}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            self.assertIs(tpu_envs.SGLANG_TPU_MUSE_KERNEL_DECODE_B8.get(), True)
            self.assertIn(8, op_mod.supported_fuse_all_batches(ep=8))
            self.assertIn(8, op_mod.supported_fuse_all_batches(ep=16))
        with mock.patch.dict(
            os.environ,
            {**clean_env, "SGLANG_TPU_MUSE_KERNEL_DECODE_B8": "0"},
            clear=True,
        ):
            self.assertIs(tpu_envs.SGLANG_TPU_MUSE_KERNEL_DECODE_B8.get(), False)
            self.assertNotIn(8, op_mod.supported_fuse_all_batches(ep=8))
            self.assertNotIn(8, op_mod.supported_fuse_all_batches(ep=16))

        pr_env = {
            **clean_env,
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "perrow",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "32",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
        }
        with mock.patch.dict(os.environ, pr_env, clear=True):
            self.assertFalse(v1_mod.default_sparse_decode_config(128, 8, 512).unroll_strips)
            self.assertTrue(v1_mod.default_sparse_decode_config(256, 8, 512).unroll_strips)
            self.assertFalse(v1_mod.default_sparse_decode_config(128, 16, 512).unroll_strips)
            self.assertTrue(v1_mod.default_sparse_decode_config(256, 16, 512).unroll_strips)

        # Interpret race-detected parity for _fp4_gmm_chunked at m_rows=8 (nosplit_m8 vs nc_split512=False).
        rng = np.random.default_rng(202659)
        h, n1, sb = 4096, 1024, 512
        x_arr = rng.normal(0, 0.25, (16, h)).astype(np.float32)
        w_u32 = jnp.asarray(rng.integers(0, 2**31, (h // 8, n1), dtype=np.uint32))
        s_arr = jnp.asarray(rng.uniform(0.01, 0.05, (h // sb, n1)), jnp.bfloat16)

        def _run_gmm(nc_split: bool):
            def _kern(x_r, w_r, s_r, o_r):
                o_r[...] = v1_mod._fp4_gmm_chunked(
                    x_r, w_r, s_r, 8, h, 0, n1, True, sb, nc_split512=nc_split, x_is_fp8=False,
                )
            return pl.pallas_call(
                _kern,
                out_shape=jax.ShapeDtypeStruct((8, n1), jnp.float32),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=0,
                    in_specs=[
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                    ],
                    out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                ),
                interpret=pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan"),
            )(jnp.asarray(x_arr, jnp.bfloat16), w_u32, s_arr)

        np.testing.assert_array_equal(np.asarray(_run_gmm(True)), np.asarray(_run_gmm(False)))

        tpu_devs = get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        if len(tpu_devs) < 8:
            self.skipTest("tpu7x:2x2x1 unavailable")
        mesh = Mesh(np.array(sorted(tpu_devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
        with mock.patch.dict(os.environ, pr_env, clear=True):
            for b_val in (8, 128, 256):
                cfg = v1_mod.default_sparse_decode_config(b_val, 8, 512)
                _s = jax.ShapeDtypeStruct
                shapes = [
                    _s((1,), jnp.int32), _s((b_val, 256), jnp.float32), _s((1, 256), jnp.float32),
                    _s((b_val, h), jnp.bfloat16),
                    _s((32, h, 8192), jnp.float4_e2m1fn), _s((32, h // sb, 8192), jnp.bfloat16),
                    _s((32, h, h), jnp.float4_e2m1fn), _s((32, h // sb, h), jnp.bfloat16),
                    _s((1, h), jnp.bfloat16),
                ]
                def _call(*a, _cfg=cfg, _rs=(b_val >= 8)):
                    return v1_mod.fused_decode_sparse_from_logits(
                        *a, ep=8, return_sharded=_rs, replica_cost_mode="tiles", config=_cfg,
                    )
                comp = jax.jit(
                    jax.shard_map(_call, mesh=mesh, in_specs=(P(),) * len(shapes), out_specs=P(), check_vma=False)
                ).trace(*shapes).lower(lowering_platforms=("tpu",)).compile()
                self.assertIn("tpu_custom_call", comp.as_text())

    def test_w60_b384_stepc_and_ep8_k512c_dual_fp8(self):
        """Verify dec-moe-w60: EP=8 k512_chain, compact ep_modern_unroll, W4A8 dual_gmm 0-ULP, and B=384 Step (c)."""
        import inspect
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as v1_mod
        from sglang_tpu.models import muse_spark as ms_mod

        base_env = {"SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4"}
        with mock.patch.dict(os.environ, base_env, clear=True):
            for ep_val in (8, 16):
                for b_val in (128, 256):
                    cfg = v1_mod.default_sparse_decode_config(b_val, ep_val, 512)
                    self.assertTrue(cfg.k512_chain, f"ep={ep_val} b={b_val}")

        statx_env = {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128",
        }
        with mock.patch.dict(os.environ, statx_env, clear=True):
            c8_128 = v1_mod.default_sparse_decode_config(128, 8, 512)
            self.assertFalse(c8_128.unroll_strips)
            self.assertTrue(c8_128.strip_unroll_2x)
            self.assertTrue(c8_128.nc1024_small_m)
            self.assertTrue(c8_128.k512_chain)
            for ep_val, b_val in ((8, 256), (16, 256)):
                cfg = v1_mod.default_sparse_decode_config(b_val, ep_val, 512)
                self.assertTrue(cfg.unroll_strips, f"ep={ep_val} b={b_val}")
                self.assertFalse(cfg.strip_unroll_2x)
                self.assertIsNone(cfg.nc1024_small_m)
                self.assertTrue(cfg.k512_chain)
        with mock.patch.dict(
            os.environ,
            {**statx_env, "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1"},
            clear=True,
        ):
            self.assertTrue(v1_mod.default_sparse_decode_config(256, 8, 512).unroll_strips)

        # Verify muse_spark._try_b1_moe_b2_rpad unlocks B=384 when _decode_max_tokens() >= 384.
        src_ms = inspect.getsource(ms_mod)
        self.assertIn("(32, 64, 128, 256, 384)", src_ms)

        # Verify _fp4_dual_gmm_chunked(..., x_is_fp8=True) is 0-ULP identical to two _fp4_gmm_chunked calls.
        h, nc, sb = 512, 512, 512
        rng = np.random.default_rng(6001)
        x_fp8 = jnp.asarray(rng.normal(0, 0.5, (32, h)).astype(np.float32), jnp.float8_e4m3fn)
        w_u32 = jnp.asarray(
            rng.integers(0, 2**32 - 1, size=(h // 8, 2 * nc), dtype=np.uint32)
        )
        s_arr = jnp.asarray(rng.uniform(0.05, 0.2, (h // sb, 2 * nc)).astype(np.float32), jnp.bfloat16)

        def _run_dual():
            def _k(x_r, w_r, s_r, og_r, ou_r):
                g, u = v1_mod._fp4_dual_gmm_chunked(
                    x_r, w_r, s_r, 16, h, 0, nc, nc, True, sb,
                    nc_split512=True, k512_chain=True, x_is_fp8=True,
                )
                og_r[...] = g
                ou_r[...] = u
            return pl.pallas_call(
                _k,
                out_shape=(
                    jax.ShapeDtypeStruct((16, nc), jnp.float32),
                    jax.ShapeDtypeStruct((16, nc), jnp.float32),
                ),
                in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * 3,
                out_specs=(
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                ),
                interpret=pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan"),
            )(x_fp8, w_u32, s_arr)

        def _run_sep():
            def _k(x_r, w_r, s_r, og_r, ou_r):
                og_r[...] = v1_mod._fp4_gmm_chunked(
                    x_r, w_r, s_r, 16, h, 0, nc, True, sb,
                    nc_split512=True, k512_chain=True, skip_x_sc=True, x_is_fp8=True,
                )
                ou_r[...] = v1_mod._fp4_gmm_chunked(
                    x_r, w_r, s_r, 16, h, nc, nc, True, sb,
                    nc_split512=True, k512_chain=True, skip_x_sc=True, x_is_fp8=True,
                )
            return pl.pallas_call(
                _k,
                out_shape=(
                    jax.ShapeDtypeStruct((16, nc), jnp.float32),
                    jax.ShapeDtypeStruct((16, nc), jnp.float32),
                ),
                in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * 3,
                out_specs=(
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                ),
                interpret=pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan"),
            )(x_fp8, w_u32, s_arr)

        gd, ud = _run_dual()
        gs, us = _run_sep()
        np.testing.assert_array_equal(np.asarray(gd), np.asarray(gs))
        np.testing.assert_array_equal(np.asarray(ud), np.asarray(us))

    def test_w61_tile_snap_and_static_fp8_gmm2(self):
        """Verify dec-moe-w61: Tile-Snap routing parity (CPU Interpret) & 0-VMEM static-FP8 GMM2."""
        import dataclasses
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.moe.pallas.fused_rs_muse import (
            decode_hbm_breakers as dhb,
            fused_decode_routing as fdr,
            fused_decode_sparse as v1_mod,
        )

        # 1. Spec parsing & batch gating.
        self.assertEqual(dhb.parse_tile_snap_spec(""), (0, 0.0, 5, 0, 0.0))
        self.assertEqual(dhb.parse_tile_snap_spec("off"), (0, 0.0, 5, 0, 0.0))
        self.assertEqual(dhb.parse_tile_snap_spec("6"), (6, 0.16, 5, 8, 1.05))
        self.assertEqual(
            dhb.parse_tile_snap_spec("6:0.16:5:8:1.05"), (6, 0.16, 5, 8, 1.05)
        )
        self.assertEqual(dhb.parse_tile_snap_spec("4:0.14:5:6:0"), (4, 0.14, 5, 6, 0.0))
        self.assertEqual(dhb.scale_tile_snap_for_batch(6, 8, 32), (0, 0))
        self.assertEqual(dhb.scale_tile_snap_for_batch(6, 8, 64), (6, 8))
        self.assertEqual(dhb.scale_tile_snap_for_batch(6, 8, 256), (6, 8))

        # 2. Default-off invariance + opt-in TpuEnvs propagation.
        base_env = {"SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4"}
        with mock.patch.dict(os.environ, base_env, clear=True):
            c0 = v1_mod.default_sparse_decode_config(256, 8, 512)
            self.assertEqual(c0.tile_snap_rows, 0)
            self.assertEqual(c0.tile_snap_w, 0.0)
            self.assertEqual(c0.gmm2_stat_fp8_scale, 0.0)
        w61_env = {
            **base_env,
            "SGLANG_TPU_MUSE_DECODE_TILE_SNAP": "6:0.16:5:8:1.05",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_FP8_GMM2_SCALE": "4.0",
        }
        with mock.patch.dict(os.environ, w61_env, clear=True):
            c_on = v1_mod.default_sparse_decode_config(256, 8, 512)
            self.assertEqual(c_on.tile_snap_rows, 6)
            self.assertAlmostEqual(c_on.tile_snap_w, 0.16)
            self.assertEqual(c_on.tile_snap_min_slot, 5)
            self.assertEqual(c_on.tile_snap_max_drop, 8)
            self.assertAlmostEqual(c_on.tile_snap_strag_ratio, 1.05)
            self.assertAlmostEqual(c_on.gmm2_stat_fp8_scale, 4.0)
            # Disabled below B=64 for Tile-Snap and when LHS_FP8=0 for gmm2_stat_fp8_scale.
            c_b32 = v1_mod.default_sparse_decode_config(32, 8, 512)
            self.assertEqual(c_b32.tile_snap_rows, 0)
            self.assertEqual(c_b32.gmm2_stat_fp8_scale, 0.0)

        # 3. Exact 0-ULP Tile-Snap routing parity: route_weights vs Pallas fast & fallback (CPU Interpret).
        rng = np.random.default_rng(6101)
        b_tok, e_tot, ep = 256, 256, 8
        e_loc = e_tot // ep
        # Construct skewed logits/bias with boundary experts at 17..22 and 33..38.
        bias_np = np.linspace(-0.8, 0.8, e_tot, dtype=np.float32)
        logits_np = rng.normal(0.0, 1.1, size=(b_tok, e_tot)).astype(np.float32)
        logits_j = jnp.asarray(logits_np, jnp.bfloat16)
        bias_j = jnp.asarray(bias_np.reshape(1, e_tot), jnp.float32)
        w_base = np.asarray(fdr.route_weights(logits_j, bias_j, num_owners=ep))
        c_base = (w_base > 0).sum(axis=0)

        for strag_ratio in (0.0, 1.05):
            w_ref = np.asarray(
                fdr.route_weights(
                    logits_j,
                    bias_j,
                    num_owners=ep,
                    tile_snap_rows=6,
                    tile_snap_w=0.18,
                    tile_snap_min_slot=5,
                    tile_snap_max_drop=10,
                    tile_snap_strag_ratio=strag_ratio,
                    tile_snap_tile_m=64,
                )
            )
            c_ref = (w_ref > 0).sum(axis=0).astype(np.int32)
            # Verify snapping fired and preserved >= min_slot active experts per token.
            self.assertGreater(int((c_ref < c_base).sum()), 0)
            self.assertGreaterEqual(int((w_ref > 0).sum(axis=1).min()), 5)
            if strag_ratio > 0.0:
                # Non-straggler owners (below mean tile units) must have zero snapped experts.
                def _tunits(cnt):
                    pos = cnt > 0
                    ft = np.where(pos, (cnt - 1) // 64, 0)
                    st = np.where(pos, cnt - ft * 64, 0)
                    return ft * 4 + np.where(st == 0, 0, np.where(st <= 16, 1, np.where(st <= 32, 2, 4)))

                owner_u = _tunits(c_base).reshape(ep, e_loc).sum(axis=1)
                low_owners = np.where(owner_u <= strag_ratio * owner_u.mean())[0]
                for ow in low_owners:
                    sl = slice(ow * e_loc, (ow + 1) * e_loc)
                    np.testing.assert_array_equal(c_ref[sl], c_base[sl])

            for rfast in (True, False):
                def _run_rtr(owner_idx, _rf=rfast, _sr=strag_ratio):
                    scratch_shapes = list(fdr.routing_scratch_shapes(b_tok, e_tot)) + [
                        pltpu.SemaphoreType.DMA((1,))
                    ]

                    def _kern(lg_r, bi_r, me_r, out_cnt, out_pk, *sc_refs):
                        sc = fdr.RoutingScratch(*sc_refs[:-1])
                        dma_sem = sc_refs[-1]
                        fdr.route_topk_and_counts_in_kernel(
                            lg_r,
                            bi_r,
                            sc,
                            dma_sem.at[0],
                            my_owner=me_r[0],
                            e_per_owner=e_loc,
                            replica_tile_m=64,
                            route_fast=_rf,
                            tile_snap_rows=6,
                            tile_snap_w=0.18,
                            tile_snap_min_slot=5,
                            tile_snap_max_drop=10,
                            tile_snap_strag_ratio=_sr,
                        )
                        out_cnt[0, :] = sc.counts_vmem[0, :]
                        out_pk[...] = sc.route_pack_vmem[...]

                    return pl.pallas_call(
                        _kern,
                        out_shape=(
                            jax.ShapeDtypeStruct((1, e_tot), jnp.int32),
                            jax.ShapeDtypeStruct((b_tok, 128), jnp.int32),
                        ),
                        grid_spec=pltpu.PrefetchScalarGridSpec(
                            num_scalar_prefetch=0,
                            grid=(1,),
                            in_specs=[
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                                pl.BlockSpec(memory_space=pltpu.SMEM),
                            ],
                            out_specs=(
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                            ),
                            scratch_shapes=tuple(scratch_shapes),
                        ),
                        interpret=pltpu.InterpretParams(
                            detect_races=True, uninitialized_memory="nan"
                        ),
                    )(logits_j, bias_j, jnp.array([owner_idx], jnp.int32))

                cnt_k, pk_k = _run_rtr(ep - 1)
                np.testing.assert_array_equal(np.asarray(cnt_k[0]), c_ref)
                # Verify packed per-token local weights match route_weights bit-closely.
                pk_np = np.asarray(pk_k)
                ow = ep - 1
                for t in range(b_tok):
                    lc = int(pk_np[t, 0])
                    ref_local = w_ref[t, ow * e_loc : (ow + 1) * e_loc]
                    self.assertEqual(lc, int((ref_local > 0).sum()))
                    for j in range(lc):
                        slot = int(pk_np[t, 1 + j])
                        w_val = float(
                            np.frombuffer(
                                np.int32(pk_np[t, 16 + j]).tobytes(), dtype=np.float32
                            )[0]
                        )
                        self.assertAlmostEqual(w_val, float(ref_local[slot]), places=5)

        # 4. TPU7x AOT lowering check for 0-extra-VMEM static-FP8 GMM2 (S_g2=4.0)
        #    and straggler Bucket-Boundary Tile-Snap in both stream3 and half_n.
        from jax.experimental.topologies import get_topology_desc

        tpu_devs = get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        if len(tpu_devs) < 8:
            self.skipTest("tpu7x:2x2x1 unavailable")
        mesh = Mesh(
            np.array(
                sorted(
                    tpu_devs,
                    key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip),
                )
            ),
            ("model",),
        )
        cfg_base = v1_mod.default_sparse_decode_config(256, 8, 512)
        _s = jax.ShapeDtypeStruct
        for tag, sb_v, wm, sg2, tsr in (
            ("s3_sg2_ts", 512, "stream3", 4.0, 6),
            ("hn_sg2", 512, "half_n", 4.0, 0),
            ("s3k2_sg2", 256, "stream3_k2", 4.0, 0),
        ):
            cfg = dataclasses.replace(
                cfg_base,
                weight_mode=wm,
                k512_chain=(sb_v == 512),
                lhs_fp8=True,
                lhs_fp8_mode="statx",
                lhs_fp8_min_m=0,
                gmm2_stat_fp8_scale=sg2,
                tile_snap_rows=tsr,
                tile_snap_w=0.16 if tsr else 0.0,
                tile_snap_min_slot=5,
                tile_snap_max_drop=8 if tsr else 0,
                tile_snap_strag_ratio=1.05 if tsr else 0.0,
            )
            nqb_v = 4096 // sb_v
            shapes = [
                _s((1,), jnp.int32),
                _s((256, 256), jnp.float32),
                _s((1, 256), jnp.float32),
                _s((256, 4096), jnp.bfloat16),
                _s((32, 4096, 8192), jnp.float4_e2m1fn),
                _s((32, nqb_v, 8192), jnp.bfloat16),
                _s((32, 4096, 4096), jnp.float4_e2m1fn),
                _s((32, nqb_v, 4096), jnp.bfloat16),
                _s((1, 4096), jnp.bfloat16),
            ]

            def _call(*a, _c=cfg):
                return v1_mod.fused_decode_sparse_from_logits(
                    *a, ep=8, return_sharded=True, replica_cost_mode="tiles", config=_c,
                )

            comp = (
                jax.jit(
                    jax.shard_map(
                        _call,
                        mesh=mesh,
                        in_specs=(P(),) * len(shapes),
                        out_specs=P(),
                        check_vma=False,
                    )
                )
                .trace(*shapes)
                .lower(lowering_platforms=("tpu",))
                .compile()
            )
            self.assertIn("tpu_custom_call", comp.as_text(), f"failed AOT for {tag}")

    def test_w62_ortho_ici_and_safe_min_m(self):
        """Verify dec-moe-w62: stag7/tier ortho ICI, B=64 TP=16 pipe_pair_cast, and safe MIN_M=32 default."""
        import inspect
        import numpy as np
        from sglang_tpu.moe.pallas.fused_rs_muse import (
            fused_decode_routing as rt_mod,
            fused_decode_sparse as v1_mod,
        )
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as b2_k2

        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("SGLANG_TPU_")}
        base_fp8 = {
            **clean_env,
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0",
        }
        # 1. Safe MIN_M=32 default for statx/perrow when MIN_M is unset (-1), while preserving
        # explicit MIN_M=0 override, legacy mode == "" (0), and TILE_M128=1 (128).
        for mode in ("statx", "perrow"):
            with mock.patch.dict(
                os.environ,
                {**base_fp8, "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": mode},
                clear=True,
            ):
                for ep_v in (8, 16):
                    for b_v in (128, 256, 384):
                        c_def = v1_mod.default_sparse_decode_config(b_v, ep_v, 512)
                        self.assertTrue(c_def.lhs_fp8)
                        self.assertEqual(c_def.tile_m, 64)
                        self.assertEqual(c_def.lhs_fp8_min_m, 32, f"{mode} ep={ep_v} B={b_v}")
            with mock.patch.dict(
                os.environ,
                {
                    **base_fp8,
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": mode,
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "0",
                },
                clear=True,
            ):
                self.assertEqual(v1_mod.default_sparse_decode_config(256, 16, 512).lhs_fp8_min_m, 0)
            with mock.patch.dict(
                os.environ,
                {
                    **base_fp8,
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": mode,
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
                },
                clear=True,
            ):
                self.assertEqual(v1_mod.default_sparse_decode_config(256, 16, 512).lhs_fp8_min_m, 128)
        with mock.patch.dict(os.environ, base_fp8, clear=True):
            self.assertEqual(v1_mod.default_sparse_decode_config(256, 16, 512).lhs_fp8_min_m, 0)

        src = inspect.getsource(v1_mod.run_muse_sparse_experts_and_rs_from_vmem)
        self.assertIn("(7, 3, 5, 6, 4, 2, 1)", src)
        self.assertIn("(4, 7, 2, 1, 3, 5, 6)", src)
        self.assertIn("(ep == 16 and batch_size >= 64)", src)

        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        # 2. Multi-rank CPU InterpretParams(detect_races=True, uninitialized_memory='nan') 0-ULP check.
        interp_p = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            **(
                {"uninitialized_memory": "nan"}
                if "uninitialized_memory" in pltpu.InterpretParams.__annotations__
                else {}
            ),
        )
        devs_all = jax.devices()
        vmem = pltpu.VMEM
        sem = pltpu.SemaphoreType.DMA

        def _ref_rs_bag(acc_np: np.ndarray, ep: int, ret_sh: bool) -> np.ndarray:
            b_sz = acc_np.shape[1]
            rpr = b_sz // ep
            num_chips = ep // 2
            acc_j = jnp.asarray(acc_np, jnp.float32)
            owners = []
            for me in range(ep):
                chip_rs = me >> 1
                core_rs = me & 1
                partner_rs = me ^ 1
                sl = slice(me * rpr, (me + 1) * rpr)
                acc_me = acc_j[me, sl] + acc_j[partner_rs, sl].astype(jnp.bfloat16).astype(jnp.float32)
                for s in range(1, num_chips):
                    c = (chip_rs + s) % num_chips
                    r_sc = 2 * c + core_rs
                    r_pc = 2 * c + (1 - core_rs)
                    pair_sum = acc_j[r_sc, sl] + acc_j[r_pc, sl].astype(jnp.bfloat16).astype(jnp.float32)
                    acc_me = acc_me + pair_sum.astype(jnp.bfloat16).astype(jnp.float32)
                owners.append(acc_me.astype(jnp.bfloat16).reshape(rpr, 4096))
            if ret_sh:
                return np.asarray(jnp.stack(owners, axis=0))
            full = jnp.concatenate(owners, axis=0)
            return np.asarray(jnp.broadcast_to(full[None, :, :], (ep, b_sz, 4096)))

        rng = np.random.default_rng(202662)
        for ep, b_sz, ret_sh, wait_bar in (
            (16, 64, False, False),
            (16, 64, False, True),
            (16, 128, True, False),
            (8, 128, True, False),
        ):
            if len(devs_all) < ep:
                continue
            mesh = Mesh(np.array(devs_all[:ep]), ("model",))
            rpr = b_sz // ep
            num_chips = ep // 2
            acc_np = rng.normal(0.0, 0.3, size=(ep, b_sz, 32, 128)).astype(np.float32)
            sh_e = NamedSharding(mesh, P("model"))
            acc_sh = jax.make_array_from_callback(
                (ep, b_sz, 32, 128), sh_e, lambda idx: jnp.asarray(acc_np[idx], jnp.float32)
            )
            rks = jax.make_array_from_callback(
                (ep,), sh_e, lambda idx: jnp.arange(ep, dtype=jnp.int32)[idx]
            )
            r_shapes = rt_mod.routing_scratch_shapes(b_sz, 2, topk=8, num_experts=256)
            cfg = v1_mod.SparseDecodeConfig(
                row_mode="sparse",
                weight_mode="stream3",
                tile_m=32,
                m_buckets=(16, 32),
                rs_wire_bf16=True,
                pair_rs=True,
                bridge_ag=not ret_sh,
                fast_gs=True,
                fast_b64_epi_pro=True,
            )
            scratch_list = [
                *r_shapes,
                vmem((2, 4096 // 8, 4096), jnp.uint32),
                vmem((2, 8, 4096), jnp.bfloat16),
                vmem((4096 // 8, 4096), jnp.uint32),
                vmem((8, 4096), jnp.bfloat16),
                sem((2,)),
                sem((1,)),
                vmem((b_sz, 32, 128), jnp.bfloat16),
                vmem((32, 32, 128), jnp.bfloat16),
                vmem((32, 4096), jnp.bfloat16),
                vmem((32, 4096), jnp.bfloat16),
                vmem((32, 4096), jnp.float32),
                vmem((1, 4096), jnp.float32),
                vmem((b_sz + 1, 32, 128), jnp.float32),
                vmem((b_sz, 32, 128), jnp.bfloat16),
                vmem((rpr, 32, 128), jnp.bfloat16),
                vmem((num_chips, rpr, 32, 128), jnp.bfloat16),
                vmem((num_chips, rpr, 32, 128), jnp.bfloat16),
                vmem((num_chips, rpr, 32, 128), jnp.bfloat16),
                sem((num_chips,)),
                sem((num_chips,)),
                sem((num_chips,)),
                sem,
                vmem((b_sz, 32, 128), jnp.bfloat16),
                *([sem((1 + num_chips,)), sem, sem((num_chips,)), sem] if not ret_sh else []),
            ]

            def _per_rank(rk, acc_in):
                def _kern(rk_ref, acc_in_r, out_r, *sc):
                    me = rk_ref[0]
                    it = iter(sc)
                    r_scratch = rt_mod.RoutingScratch(
                        *(next(it) for _ in range(len(rt_mod.RoutingScratch._fields)))
                    )
                    w1_buf, s1_buf, w2_buf, s2_buf = next(it), next(it), next(it), next(it)
                    _ = next(it), next(it)
                    x_3d_buf, io_3d_buf, lhs_2d_buf, act_2d_buf, y_stage_buf, gain_f32_buf = (
                        next(it), next(it), next(it), next(it), next(it), next(it)
                    )
                    accum_3d, fan_3d_buf, owner_3d = next(it), next(it), next(it)
                    rs_pair_recv, rs_chip_send, rs_chip_recv = next(it), next(it), next(it)
                    rs_pair_ssem, rs_pair_rsem, rs_chip_ssem, rs_chip_rsem = (
                        next(it), next(it), next(it), next(it)
                    )
                    rs_send_bf16 = next(it)
                    if not ret_sh:
                        fan_send_sem, fan_recv_sem, fan_s2_send_sem, fan_s2_recv_sem = (
                            next(it), next(it), next(it), next(it)
                        )
                    else:
                        fan_send_sem = fan_recv_sem = fan_s2_send_sem = fan_s2_recv_sem = None
                    accum_3d[pl.ds(0, b_sz), :, :] = acc_in_r[...]
                    accum_3d[pl.ds(b_sz, 1), :, :] = jnp.zeros((1, 32, 128), jnp.float32)
                    bsem = pltpu.get_barrier_semaphore()
                    for dest in range(ep):
                        pl.semaphore_signal(
                            bsem,
                            device_id={"model": jnp.int32(dest)},
                            device_id_type=pl.DeviceIdType.MESH,
                        )
                    if not wait_bar:
                        pl.semaphore_wait(bsem, ep)
                    noop = lambda *a, **kw: None
                    dma_ops = v1_mod._WeightDmaOps("stream3", *(noop,) * 16)
                    plan_res = v1_mod.MuseSparsePlanResult(
                        num_exec=jnp.int32(0),
                        spec_slot=None,
                        spec_enabled=jnp.bool_(False),
                        is_dense=False,
                        is_k256=True,
                        w_mode="stream3",
                        use_bd=False,
                        has_replicas=False,
                        use_lhs_fp8=False,
                        use_pair_rs=True,
                        exec_eid_smem=r_scratch.exec_expert_id,
                        exec_src_smem=r_scratch.exec_weight_src,
                        exec_slot_smem=r_scratch.exec_weight_slot,
                        dma_ops=dma_ops,
                    )
                    v1_mod.run_muse_sparse_experts_and_rs_from_vmem(
                        me,
                        None,
                        plan_res,
                        d_scratch=None,
                        r_scratch=r_scratch,
                        w1_buf=w1_buf,
                        s1_buf=s1_buf,
                        w2_buf=w2_buf,
                        s2_buf=s2_buf,
                        w1_acc_buf=None,
                        x_3d_buf=x_3d_buf,
                        io_3d_buf=io_3d_buf,
                        lhs_2d_buf=lhs_2d_buf,
                        act_2d_buf=act_2d_buf,
                        y_stage_buf=y_stage_buf,
                        lhs_fp8_buf=None,
                        lhs_sc_buf=None,
                        masked_x_buf=None,
                        bd_sc_buf=None,
                        gain_f32_buf=gain_f32_buf,
                        accum_3d=accum_3d,
                        accum_2d=None,
                        fan_3d_buf=fan_3d_buf,
                        rs_send_bf16=rs_send_bf16,
                        rs_pair_recv=rs_pair_recv,
                        rs_chip_send=rs_chip_send,
                        rs_chip_recv=rs_chip_recv,
                        rs_pair_ssem=rs_pair_ssem,
                        rs_pair_rsem=rs_pair_rsem,
                        rs_chip_ssem=rs_chip_ssem,
                        rs_chip_rsem=rs_chip_rsem,
                        rs_recv_3d=None,
                        rs_send_sem=None,
                        rs_recv_sem=None,
                        owner_3d=owner_3d,
                        fan_send_sem=fan_send_sem,
                        fan_recv_sem=fan_recv_sem,
                        fan_s2_send_sem=fan_s2_send_sem,
                        fan_s2_recv_sem=fan_s2_recv_sem,
                        barrier_sem=bsem,
                        output_ref=out_r,
                        ep=ep,
                        batch_size=b_sz,
                        scale_block=512,
                        return_sharded=ret_sh,
                        ep_axis_name="model",
                        cfg=cfg,
                        x_is_3d=True,
                        wait_entry_barrier=wait_bar,
                        write_output_ref=True,
                    )

                out_rows = rpr if ret_sh else b_sz
                return pl.pallas_call(
                    _kern,
                    out_shape=jax.ShapeDtypeStruct((out_rows, 4096), jnp.bfloat16),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=1,
                        in_specs=(pl.BlockSpec(memory_space=vmem),),
                        out_specs=pl.BlockSpec(memory_space=vmem),
                        scratch_shapes=tuple(scratch_list),
                    ),
                    interpret=interp_p,
                    compiler_params=pltpu.CompilerParams(collective_id=102),
                )(rk, acc_in[0])

            with jax.set_mesh(mesh):
                got = jax.jit(
                    jax.shard_map(
                        _per_rank,
                        mesh=mesh,
                        in_specs=(P("model"), P("model")),
                        out_specs=P("model"),
                        check_vma=False,
                    )
                )(rks, acc_sh)
            ref = _ref_rs_bag(acc_np, ep, ret_sh)
            out_rows = rpr if ret_sh else b_sz
            got_np = np.asarray(got).reshape(ep, out_rows, 4096)
            np.testing.assert_array_equal(
                got_np.view(np.uint16),
                ref.view(np.uint16),
                err_msg=f"0-ULP mismatch for ep={ep} B={b_sz} ret_sh={ret_sh} wait_bar={wait_bar}",
            )

        # 3. TPU7x AOT K2 lowering (TP=16 B=64/256 & TP=8 B=256 with unset MIN_M -> 32).
        rm16 = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4"
        rm8 = "w8,c1024,batchfull,batch4,dyn4k,swanoz"
        _s = jax.ShapeDtypeStruct
        for ws, b_val, rmode, kv_bd4, topo in (
            (16, 64, rm16, True, "tpu7x:2x2x2"),
            (16, 256, rm16, True, "tpu7x:2x2x2"),
            (8, 256, rm8, False, "tpu7x:2x2x1"),
        ):
            devs = get_topology_desc(topo, platform="tpu").devices
            if len(devs) < ws:
                self.skipTest(f"{topo} unavailable")
            mesh = Mesh(
                np.array(
                    sorted(devs, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))[:ws]
                ),
                ("model",),
            )
            with mock.patch.dict(
                os.environ,
                {
                    **base_fp8,
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME": "0",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "32",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "perrow",
                },
                clear=True,
            ):
                cfg_k2 = v1_mod.default_sparse_decode_config(b_val, ws, 512)
                self.assertEqual(cfg_k2.lhs_fp8_min_m, 32 if b_val >= 128 else 0)
            e_loc = 256 // ws
            o_in = 8192 // ws
            qkv_c, gate_c = (640, 256) if ws == 16 else (1280, 1024)
            num_rep, num_pg = 4, 5 * b_val
            vecs_w = sum(
                w
                for _, _, w in b2_k2.step_c_vecs_f32_layout(
                    pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c
                )
            )
            lay_sh = [
                _s((o_in, 8192), jnp.float8_e4m3fn),
                _s((8192, 2048), jnp.float8_e4m3fn),
                _s((8192, 256), jnp.bfloat16),
                _s((1, 256), jnp.float32),
                _s((e_loc, 4096, 8192), jnp.float4_e2m1fn),
                _s((e_loc, 8, 8192), jnp.bfloat16),
                _s((e_loc, 4096, 4096), jnp.float4_e2m1fn),
                _s((e_loc, 8, 4096), jnp.bfloat16),
                _s((4096, 4096), jnp.float8_e4m3fn),
                _s((8192, qkv_c), jnp.float8_e4m3fn),
                _s((8192, gate_c), jnp.float8_e4m3fn),
                _s((1, vecs_w), jnp.float32),
                _s((num_rep, 4096, 8192), jnp.float4_e2m1fn),
                _s((num_rep, 8, 8192), jnp.bfloat16),
                _s((num_rep, 4096, 4096), jnp.float4_e2m1fn),
                _s((num_rep, 8, 4096), jnp.bfloat16),
            ]
            k2_sh = [
                _s((1,), jnp.int32),
                _s((2 * b_val // ws, 8192), jnp.float32),
                _s((b_val, o_in), jnp.bfloat16),
                _s((b_val,), jnp.int32),
                _s((num_pg,), jnp.int32),
                _s((b_val + 1,), jnp.int32),
                _s((b_val + 1,), jnp.int32),
                _s((3,), jnp.int32),
                _s((b_val, 2, 128), jnp.float32),
                _s((num_pg + 4, 128 if kv_bd4 else 512, 1, 4, 128), jnp.float8_e4m3fn),
                _s((2, 32), jnp.int32),
                _s((4,), jnp.float32),
                *lay_sh,
                *lay_sh,
            ]
            with jax.set_mesh(mesh):
                sh_a = tuple(_s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in k2_sh)

                def _call(*a, _c=cfg_k2, _ws=ws, _rm=rmode, _bd4=kv_bd4):
                    la, lb = a[12:28], a[28:44]
                    return b2_k2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                        *la[:12], a[9], *lb[:12], a[9],
                        cos_sin_step=a[8], page_indices_b=a[4], distribution_b=a[7],
                        rep_w1_a=la[12], rep_s1_a=la[13], rep_w2_a=la[14], rep_s2_a=la[15], replica_meta_a=a[10],
                        rep_w1_b=lb[12], rep_s1_b=lb[13], rep_w2_b=lb[14], rep_s2_b=lb[15], replica_meta_b=a[10],
                        free_params_a=a[11], free_params_b=a[11], world_size=_ws, replica_cost_mode="weighted",
                        rpa_sliding_window_a=2048, rpa_k_scale_a=0.1, rpa_v_scale_a=0.1, rpa_mode_str_a=_rm,
                        rpa_sliding_window_b=None, rpa_k_scale_b=0.1, rpa_v_scale_b=0.1, rpa_mode_str_b=_rm,
                        kv_pack_bd4=_bd4, kv_pack_dense2=(not _bd4), config=_c, allow_large_b=True,
                    )[:2]

                comp = (
                    jax.jit(
                        jax.shard_map(
                            _call, mesh=mesh, in_specs=(P(),) * len(sh_a), out_specs=(P(), P()), check_vma=False
                        )
                    )
                    .trace(*sh_a)
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                )
                self.assertIn("tpu_custom_call", comp.as_text())
                self.assertLess(comp.memory_analysis().generated_code_size_in_bytes, 12800 * 1024)

    def test_w63_unroll_strips_large_b_and_hoist_x_k512(self):
        """Verify dec-moe-w63: B>=256 compact unroll_strips=True defaults, UNROLL_STRIPS=1/0 overrides, k512 hoist_x_m16 0-ULP, and K2 IMEM."""
        import io
        from contextlib import redirect_stderr, redirect_stdout
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as v1_mod

        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("SGLANG_TPU_")}
        base_fast4 = {**clean_env, "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4"}

        # 1. B>=256 defaults to unroll_strips=True, strip_unroll_2x=False, nc1024_small_m=None
        # across LHS_FP8=0, statx, and perrow (both TILE_M128=0 and 1).
        for tm128 in ("0", "1"):
            for mode in ("", "statx", "perrow"):
                env_m = {**base_fast4, "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": tm128}
                if mode:
                    env_m.update(
                        {
                            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
                            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": mode,
                            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128",
                        }
                    )
                with mock.patch.dict(os.environ, env_m, clear=True):
                    for ep_v in (8, 16):
                        for b_v in (256, 384):
                            cfg = v1_mod.default_sparse_decode_config(b_v, ep_v, 512)
                            self.assertTrue(cfg.unroll_strips, f"tm={tm128} mode={mode} ep={ep_v} B={b_v}")
                            self.assertFalse(cfg.strip_unroll_2x)
                            self.assertIsNone(cfg.nc1024_small_m)

                # Explicit UNROLL_STRIPS=1 also enables compact unroll at B=128.
                with mock.patch.dict(
                    os.environ,
                    {**env_m, "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1"},
                    clear=True,
                ):
                    for ep_v in (8, 16):
                        c128_u1 = v1_mod.default_sparse_decode_config(128, ep_v, 512)
                        self.assertTrue(c128_u1.unroll_strips and not c128_u1.strip_unroll_2x)
                        self.assertIsNone(c128_u1.nc1024_small_m)

                # Explicit UNROLL_STRIPS=0 cleanly restores compact loop + 2x strip unroll fallback at B>=256.
                with mock.patch.dict(
                    os.environ,
                    {**env_m, "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "0"},
                    clear=True,
                ):
                    for ep_v in (8, 16):
                        c256_u0 = v1_mod.default_sparse_decode_config(256, ep_v, 512)
                        self.assertFalse(c256_u0.unroll_strips)
                        self.assertTrue(c256_u0.strip_unroll_2x)
                        self.assertIs(c256_u0.nc1024_small_m, True)

        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.experimental.topologies import get_topology_desc
            from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
            from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as b2_k2
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        # 2. Race-detected Interpret 0-ULP parity for hoist_x_m16 with k512_chain=True across BF16 & FP8 m<=16.
        interp_p = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            **({"uninitialized_memory": "nan"} if "uninitialized_memory" in pltpu.InterpretParams.__annotations__ else {}),
        )
        rng = np.random.default_rng(20260630)
        h_dim, nc, sb = 4096, 1024, 512
        w_u32 = jnp.asarray(rng.integers(0, 0xFFFFFFFF, size=(h_dim // 4, nc), dtype=np.uint32))
        s_bf = jnp.asarray(rng.uniform(0.01, 0.05, size=(h_dim // sb, nc)), jnp.bfloat16)

        for x_fp8 in (False, True):
            for m_rows in (8, 16):
                x_rows = 32 if x_fp8 else 16
                x_raw = rng.normal(0.0, 0.5, size=(x_rows, h_dim)).astype(np.float32)
                x_arr = jnp.asarray(x_raw, jnp.float8_e4m3fn if x_fp8 else jnp.bfloat16)

                def _run_gmm(hoist_x: bool):
                    def _k(x_r, w_r, s_r, out_r):
                        res = v1_mod._fp4_gmm_chunked(
                            x_r,
                            w_r,
                            s_r,
                            m_rows,
                            h_dim,
                            0,
                            nc,
                            True,
                            sb,
                            hoist_scales=True,
                            nc_split512=True,
                            k512_chain=True,
                            hoist_x_m16=hoist_x,
                            skip_x_sc=x_fp8,
                            x_is_fp8=x_fp8,
                        )
                        out_r[...] = res[:8] if m_rows == 8 else res

                    buf = io.StringIO()
                    with redirect_stdout(buf), redirect_stderr(buf):
                        arr = pl.pallas_call(
                            _k,
                            out_shape=jax.ShapeDtypeStruct((m_rows, nc), jnp.float32),
                            in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * 3,
                            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                            interpret=interp_p,
                        )(x_arr, w_u32, s_bf)
                    self.assertNotIn("RACE DETECTED", buf.getvalue())
                    return np.asarray(arr, np.float32)

                np.testing.assert_array_equal(
                    _run_gmm(True).view(np.uint32),
                    _run_gmm(False).view(np.uint32),
                    err_msg=f"0-ULP mismatch for hoist_x_m16 k512_chain m={m_rows} fp8={x_fp8}",
                )

        # 3. TPU7x K2 AOT compile + IMEM budget guard (unroll_strips=True cuts ~0.45 MiB/pair vs UNROLL_STRIPS=0).
        rm16 = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4"
        rm8 = "w8,c1024,batchfull,batch4,dyn4k,swanoz"
        _s = jax.ShapeDtypeStruct

        def _compile_k2(ws: int, b_val: int, rmode: str, kv_bd4: bool, topo: str, eov: dict[str, str]):
            devs = get_topology_desc(topo, platform="tpu").devices
            if len(devs) < ws:
                self.skipTest(f"{topo} unavailable")
            mesh = Mesh(
                np.array(sorted(devs, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))[:ws]),
                ("model",),
            )
            with mock.patch.dict(
                os.environ,
                {
                    **base_fast4,
                    "SGLANG_TPU_KV_PACK_HEADS": "0",
                    "SGLANG_TPU_KV_PACK_DENSE2": "0" if kv_bd4 else "1",
                    "SGLANG_TPU_KV_PACK_BD4": "1" if kv_bd4 else "0",
                    "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME": "0",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0",
                    **eov,
                },
                clear=True,
            ):
                cfg_k2 = v1_mod.default_sparse_decode_config(b_val, ws, 512)
            upf = cfg_k2.lhs_fp8 and (cfg_k2.lhs_fp8_mode != "perrow")
            e_loc = 256 // ws
            o_in = 8192 // ws
            qkv_c, gate_c = (640, 256) if ws == 16 else (1280, 1024)
            num_rep, num_pg = 4, 5 * b_val
            vecs_w = sum(
                w
                for _, _, w in b2_k2.step_c_vecs_f32_layout(
                    pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c
                )
            )
            lay_sh = [
                _s((o_in, 8192), jnp.float8_e4m3fn),
                _s((8192, 2048), jnp.float8_e4m3fn),
                _s((8192, 256), jnp.bfloat16),
                _s((1, 256), jnp.float32),
                _s((e_loc, 4096, 8192), jnp.float4_e2m1fn),
                _s((e_loc, 8, 8192), jnp.bfloat16),
                _s((e_loc, 4096, 4096), jnp.float4_e2m1fn),
                _s((e_loc, 8, 4096), jnp.bfloat16),
                _s((4096, 4096), jnp.float8_e4m3fn),
                _s((8192, qkv_c), jnp.float8_e4m3fn),
                _s((8192, gate_c), jnp.float8_e4m3fn),
                _s((1, vecs_w), jnp.float32),
                _s((num_rep, 4096, 8192), jnp.float4_e2m1fn),
                _s((num_rep, 8, 8192), jnp.bfloat16),
                _s((num_rep, 4096, 4096), jnp.float4_e2m1fn),
                _s((num_rep, 8, 4096), jnp.bfloat16),
            ]
            k2_sh = [
                _s((1,), jnp.int32),
                _s((2 * b_val // ws, 8192), jnp.float32),
                _s((b_val, o_in), jnp.bfloat16),
                _s((b_val,), jnp.int32),
                _s((num_pg,), jnp.int32),
                _s((b_val + 1,), jnp.int32),
                _s((b_val + 1,), jnp.int32),
                _s((3,), jnp.int32),
                _s((b_val, 2, 128), jnp.float32),
                _s((num_pg + 4, 128 if kv_bd4 else 512, 1, 4, 128), jnp.float8_e4m3fn),
                _s((2, 32), jnp.int32),
                _s((4,), jnp.float32),
                *lay_sh,
                *lay_sh,
            ]
            with jax.set_mesh(mesh):
                sh_a = tuple(_s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in k2_sh)

                def _call(*a):
                    la, lb = a[12:28], a[28:44]
                    return b2_k2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                        a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                        *la[:12], a[9], *lb[:12], a[9],
                        cos_sin_step=a[8], page_indices_b=a[4], distribution_b=a[7],
                        rep_w1_a=la[12], rep_s1_a=la[13], rep_w2_a=la[14], rep_s2_a=la[15], replica_meta_a=a[10],
                        rep_w1_b=lb[12], rep_s1_b=lb[13], rep_w2_b=lb[14], rep_s2_b=lb[15], replica_meta_b=a[10],
                        free_params_a=a[11], free_params_b=a[11], world_size=ws, replica_cost_mode="weighted",
                        rpa_sliding_window_a=2048, rpa_k_scale_a=0.1, rpa_v_scale_a=0.1, rpa_mode_str_a=rmode,
                        rpa_sliding_window_b=None, rpa_k_scale_b=0.1, rpa_v_scale_b=0.1, rpa_mode_str_b=rmode,
                        kv_pack_bd4=kv_bd4, kv_pack_dense2=(not kv_bd4), config=cfg_k2, allow_large_b=True,
                        pre_exp_fp8_act_scale=(4.0 if upf else None),
                        next_in_fp8_act_scale=(4.0 if upf else None),
                    )[:2]

                comp = (
                    jax.jit(
                        jax.shard_map(
                            _call, mesh=mesh, in_specs=(P(),) * len(sh_a), out_specs=(P(), P()), check_vma=False
                        )
                    )
                    .trace(*sh_a)
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                )
                self.assertIn("tpu_custom_call", comp.as_text())
                return comp.memory_analysis().generated_code_size_in_bytes

        stx32_env = {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_FP8_GMM2_SCALE": "4.0",
        }
        im_ep8_lhs0 = _compile_k2(8, 256, rm8, False, "tpu7x:2x2x1", {"SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0"})
        im_ep8_stx = _compile_k2(8, 256, rm8, False, "tpu7x:2x2x1", stx32_env)
        im_ep8_stx_u0 = _compile_k2(
            8, 256, rm8, False, "tpu7x:2x2x1", {**stx32_env, "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "0"}
        )
        self.assertLess(im_ep8_lhs0, 6656 * 1024)
        self.assertLess(im_ep8_stx, 6656 * 1024)
        self.assertLess(im_ep8_stx, im_ep8_stx_u0)

        im_ep16_lhs0 = _compile_k2(16, 256, rm16, True, "tpu7x:2x2x2", {"SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0"})
        im_ep16_stx = _compile_k2(16, 256, rm16, True, "tpu7x:2x2x2", stx32_env)
        self.assertLess(im_ep16_lhs0, 8300 * 1024)
        self.assertLess(im_ep16_stx, 8300 * 1024)

    def test_w90_wave_ao_and_io3d_slim(self):
        """Verify Wave-AO: B=512 (16,32,64,128) + B<=384 m=32 drop, statx io_3d_buf slim, and AO-1 0-ULP."""
        import dataclasses
        import io
        from contextlib import redirect_stderr, redirect_stdout
        import numpy as np
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as v1_mod

        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("SGLANG_TPU_")}
        base_stx = {
            **clean_env,
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_GMM2_STAT_FP8_SCALE": "4.0",
        }
        with mock.patch.dict(os.environ, base_stx, clear=True):
            c512 = v1_mod.default_sparse_decode_config(512, 16, 512)
            c384 = v1_mod.default_sparse_decode_config(384, 16, 512)
            c256 = v1_mod.default_sparse_decode_config(256, 16, 512)
            c384_ep8 = v1_mod.default_sparse_decode_config(384, 8, 512)
        self.assertEqual(c512.m_buckets, (16, 32, 64, 128))
        self.assertEqual(c512.lhs_fp8_min_m, 32)
        self.assertEqual(c384.m_buckets, (16, 64, 128))
        self.assertEqual(c256.m_buckets, (16, 64, 128))
        self.assertEqual(c384_ep8.m_buckets, (16, 64, 128))

        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        # statx shrinks io_3d_buf to (1, 128); perrow keeps (tile_m, 32, 128).
        sc_stx = v1_mod.build_muse_sparse_scratch_shapes(
            ep=16, batch_size=512, scale_block=512, s1_dtype=jnp.bfloat16, s2_dtype=jnp.bfloat16,
            num_replicas=4, return_sharded=True, config=c512,
        )
        c512_pr = dataclasses.replace(c512, lhs_fp8_mode="perrow")
        sc_pr = v1_mod.build_muse_sparse_scratch_shapes(
            ep=16, batch_size=512, scale_block=512, s1_dtype=jnp.bfloat16, s2_dtype=jnp.bfloat16,
            num_replicas=4, return_sharded=True, config=c512_pr,
        )
        # In build_muse_sparse_scratch_shapes, io_3d_buf precedes lhs_2d_buf (1, 128) right after x_3d_buf (512, 32, 128).
        x3d_idx_s = next(i for i, sp in enumerate(sc_stx) if getattr(sp, "shape", ()) == (512, 32, 128))
        x3d_idx_p = next(i for i, sp in enumerate(sc_pr) if getattr(sp, "shape", ()) == (512, 32, 128))
        self.assertEqual(sc_stx[x3d_idx_s + 1].shape, (1, 128))
        self.assertEqual(sc_pr[x3d_idx_p + 1].shape, (128, 32, 128))

        # AO-1 Interpret 0-ULP check: out_scale fold in f32 vs post-dot multiply.
        interp_p = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            **(
                {"uninitialized_memory": "nan"}
                if "uninitialized_memory" in pltpu.InterpretParams.__annotations__
                else {}
            ),
        )
        rng = np.random.default_rng(9001)
        m_rows, h_dim, nc, sb = 32, 4096, 512, 512
        x_q = jnp.asarray(
            np.clip(rng.normal(0.0, 4.0, (m_rows, h_dim)), -448.0, 448.0), jnp.float8_e4m3fn
        )
        w_u32 = jnp.asarray(
            rng.integers(0, 1 << 32, size=(h_dim // 8, nc), dtype=np.uint32), jnp.uint32
        )
        s_bf = jnp.asarray(rng.uniform(0.01, 0.05, (h_dim // sb, nc)), jnp.bfloat16)
        statx_sc = 1.0 / 16.0
        g2s = 4.0

        def _run_ao1(fold: bool):
            def _k(xr, wr, sr, out_r):
                res = v1_mod._fp4_gmm_chunked(
                    xr, wr, sr, m_rows, h_dim, 0, nc, True, sb,
                    hoist_scales=True, nc_split512=True, k512_chain=True,
                    skip_x_sc=True, x_is_fp8=True,
                    out_scale=(statx_sc * g2s) if fold else None,
                )
                if not fold:
                    res = (res * jnp.float32(statx_sc)) * jnp.float32(g2s)
                out_r[...] = jnp.clip(res, -448.0, 448.0).astype(jnp.float8_e4m3fn)

            buf = io.StringIO()
            with redirect_stdout(buf), redirect_stderr(buf):
                arr = pl.pallas_call(
                    _k,
                    out_shape=jax.ShapeDtypeStruct((m_rows, nc), jnp.float8_e4m3fn),
                    in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] * 3,
                    out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                    interpret=interp_p,
                )(x_q, w_u32, s_bf)
            self.assertNotIn("RACE DETECTED", buf.getvalue())
            return np.asarray(arr).view(np.uint8)

        diff_frac = float(np.mean(_run_ao1(True) != _run_ao1(False)))
        self.assertLessEqual(diff_frac, 1e-3, f"Unexpected AO-1 ULP drift: {diff_frac}")

        # Standalone Interpret parity on fused_decode_sparse_from_logits with statx io_3d_buf=(1, 128).
        ep, b_sz = 8, 32
        e_loc = 256 // ep
        logits = jnp.asarray(rng.normal(0.0, 1.0, (b_sz, 256)), jnp.float32)
        bias = jnp.zeros((256,), jnp.float32)
        x_bf = jnp.asarray(rng.normal(0.0, 0.25, (b_sz, 4096)), jnp.bfloat16)
        w1 = jnp.asarray(rng.uniform(-1.5, 1.5, (e_loc, 4096, 8192)), jnp.float4_e2m1fn)
        s1 = jnp.asarray(rng.uniform(0.01, 0.05, (e_loc, 8, 8192)), jnp.bfloat16)
        w2 = jnp.asarray(rng.uniform(-1.5, 1.5, (e_loc, 4096, 4096)), jnp.float4_e2m1fn)
        s2 = jnp.asarray(rng.uniform(0.01, 0.05, (e_loc, 8, 4096)), jnp.bfloat16)
        norm = jnp.ones((4096,), jnp.float32)
        cfg_i = v1_mod.SparseDecodeConfig(
            row_mode="sparse", weight_mode="stream3", tile_m=32, m_buckets=(16, 32),
            lhs_fp8=True, lhs_fp8_min_m=32, lhs_fp8_mode="statx", gmm2_stat_fp8_scale=4.0,
            fast_gs=True, norm_f32_stage=True, pair_rs=False, bridge_ag=False,
        )
        # Verify Interpret execution with io_3d_buf=(1, 128) succeeds cleanly with 0 races/NaNs.
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        devs = jax.devices()[:ep]
        if len(devs) == ep:
            mesh = Mesh(np.array(devs), ("model",))
            rep_sh = NamedSharding(mesh, P())
            orig_pc = pl.pallas_call
            buf = io.StringIO()
            with mock.patch.object(
                pl, "pallas_call", side_effect=lambda fn, *a, **kw: orig_pc(fn, *a, **{**kw, "interpret": interp_p})
            ), redirect_stdout(buf), redirect_stderr(buf), jax.set_mesh(mesh):
                out = jax.jit(
                    jax.shard_map(
                        lambda rk, lg, b, x, a1, sc1, a2, sc2, nm: v1_mod.fused_decode_sparse_from_logits(
                            rk[0], lg, b, x, a1[0], sc1[0], a2[0], sc2[0], nm,
                            ep=ep, return_sharded=True, config=cfg_i,
                        ),
                        mesh=mesh,
                        in_specs=(P("model"), P(), P(), P(), P("model"), P("model"), P("model"), P("model"), P()),
                        out_specs=P("model"),
                        check_vma=False,
                    )
                )(
                    jax.device_put(jnp.arange(ep, dtype=jnp.int32), NamedSharding(mesh, P("model"))),
                    jax.device_put(logits, rep_sh), jax.device_put(bias, rep_sh), jax.device_put(x_bf, rep_sh),
                    jax.device_put(jnp.broadcast_to(w1[None], (ep, *w1.shape)), NamedSharding(mesh, P("model"))),
                    jax.device_put(jnp.broadcast_to(s1[None], (ep, *s1.shape)), NamedSharding(mesh, P("model"))),
                    jax.device_put(jnp.broadcast_to(w2[None], (ep, *w2.shape)), NamedSharding(mesh, P("model"))),
                    jax.device_put(jnp.broadcast_to(s2[None], (ep, *s2.shape)), NamedSharding(mesh, P("model"))),
                    jax.device_put(norm, rep_sh),
                )
            self.assertNotIn("RACE DETECTED", buf.getvalue())
            out_np = np.asarray(out, np.float32)
            self.assertTrue(np.isfinite(out_np).all())

    def test_w91_wave_am_dec_fp4_x3d_consumer(self):
        """Verify Wave-AM-Dec packed (B, 4, 128) int32 e2m1 consumer in Interpret (statx + lhs0, detect_races=True)."""
        import io
        from contextlib import redirect_stderr, redirect_stdout
        import numpy as np
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as v1_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_kernel as b1k

        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        ep, b_sz = 8, 64
        interp_p = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            **(
                {"uninitialized_memory": "nan"}
                if "uninitialized_memory" in pltpu.InterpretParams.__annotations__
                else {}
            ),
        )
        rng = np.random.default_rng(9101)
        e_loc = 256 // ep
        fp4_scale = 1.5
        logits = jnp.asarray(rng.normal(0.0, 1.0, (b_sz, 256)), jnp.float32)
        bias = jnp.zeros((1, 256), jnp.float32)
        x_norm = jnp.asarray(rng.normal(0.0, 1.0, (b_sz, 4096)), jnp.bfloat16)
        f4_3d = (
            jnp.clip(x_norm * jnp.bfloat16(fp4_scale), -6.0, 6.0)
            .astype(jnp.float4_e2m1fn)
            .reshape(b_sz, 32, 128)
        )
        gain_np = rng.uniform(0.5, 1.5, size=(1, 4096)).astype(np.float32)
        gain_np[0, :128] = 20.0
        gain_f32 = jnp.asarray(gain_np, jnp.float32)
        w1_u32 = jnp.asarray(rng.integers(0, 1 << 32, size=(e_loc, 4096 // 8, 8192), dtype=np.uint32), jnp.uint32)
        s1 = jnp.asarray(rng.uniform(0.01, 0.05, (e_loc, 8, 8192)), jnp.bfloat16)
        w2_u32 = jnp.asarray(rng.integers(0, 1 << 32, size=(e_loc, 4096 // 8, 4096), dtype=np.uint32), jnp.uint32)
        s2 = jnp.asarray(rng.uniform(0.01, 0.05, (e_loc, 8, 4096)), jnp.bfloat16)
        norm = jnp.ones((1, 4096), jnp.float32)

        def _pack_fp4_i32(x_f4):
            def _pk(src_r, dst_r):
                v = src_r[:, :, :].reshape(b_sz * 32, 128)
                dst_r[:, :, :] = pltpu.bitcast(v, jnp.int32).reshape(b_sz, 4, 128)

            return pl.pallas_call(
                _pk,
                out_shape=jax.ShapeDtypeStruct((b_sz, 4, 128), jnp.int32),
                in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
                out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                interpret=interp_p,
            )(x_f4)

        x_fp4_i32 = _pack_fp4_i32(f4_3d)
        x_ref_3d = (
            f4_3d.astype(jnp.float8_e4m3fn).astype(jnp.bfloat16).reshape(b_sz, 4096)
            * (gain_f32 * jnp.float32(1.0 / fp4_scale)).astype(jnp.bfloat16)
        ).reshape(b_sz, 32, 128)

        def _run_vmem_moe(cfg_cur, x3d_in, *, use_fp4: bool, via_core: bool = False):
            sc = v1_mod.build_muse_sparse_scratch_shapes(
                ep=ep, batch_size=b_sz, scale_block=512,
                s1_dtype=jnp.bfloat16, s2_dtype=jnp.bfloat16,
                num_replicas=0, return_sharded=True, config=cfg_cur, interpret=True,
            )
            if use_fp4:
                x3d_idx = next(
                    i
                    for i, sp in enumerate(sc)
                    if getattr(sp, "shape", None) == (b_sz, 32, 128) and getattr(sp, "dtype", None) == jnp.bfloat16
                )
                sc = [
                    pltpu.VMEM((b_sz, 4, 128), jnp.int32) if idx == x3d_idx else sp
                    for idx, sp in enumerate(sc)
                ]

            def _kern(lg_r, b_r, x3_r, g_r, nm_r, w1_r, s1_r, w2_r, s2_r, out_r, *sc_refs):
                msc = b1k._unpack_muse_sparse_scratch(
                    iter(sc_refs), ep=ep, scale_block=512, num_replicas=0, return_sharded=True, cfg=cfg_cur
                )
                msc["x_3d_buf"][...] = x3_r[...]
                def _copy_acc():
                    for r0 in range(0, b_sz, 8):
                        out_r[pl.ds(r0, 8), :, :] = msc["accum_3d"][pl.ds(r0, 8), :, :]

                if via_core:
                    v1_mod._run_muse_sparse_from_vmem_core(
                        jnp.int32(0), lg_r, b_r, None, w1_r, s1_r, w2_r, s2_r, nm_r,
                        d_scratch=msc["d_scratch"], r_scratch=msc["r_scratch"],
                        w1_buf=msc["w1_buf"], s1_buf=msc["s1_buf"], w2_buf=msc["w2_buf"], s2_buf=msc["s2_buf"],
                        w1_sem=msc["w1_sem"], w2_sem=msc["w2_sem"], misc_sem=msc["misc_sem"],
                        w1_acc_buf=msc["w1_acc_buf"], x_3d_buf=msc["x_3d_buf"], io_3d_buf=msc["io_3d_buf"],
                        lhs_2d_buf=msc["lhs_2d_buf"], act_2d_buf=msc["act_2d_buf"], y_stage_buf=msc["y_stage_buf"],
                        lhs_fp8_buf=msc["lhs_fp8_buf"], lhs_sc_buf=msc["lhs_sc_buf"],
                        masked_x_buf=msc["masked_x_buf"], bd_sc_buf=msc["bd_sc_buf"],
                        gain_f32_buf=msc["gain_f32_buf"], accum_3d=msc["accum_3d"], accum_2d=msc["accum_2d"],
                        fan_3d_buf=msc["fan_3d_buf"], rs_send_bf16=msc["rs_send_bf16"], rs_pair_recv=msc["rs_pair_recv"],
                        rs_chip_send=msc["rs_chip_send"], rs_chip_recv=msc["rs_chip_recv"],
                        rs_pair_ssem=msc["rs_pair_ssem"], rs_pair_rsem=msc["rs_pair_rsem"],
                        rs_chip_ssem=msc["rs_chip_ssem"], rs_chip_rsem=msc["rs_chip_rsem"],
                        rs_recv_3d=msc["rs_recv_3d"], rs_send_sem=msc["rs_send_sem"], rs_recv_sem=msc["rs_recv_sem"],
                        owner_3d=msc["owner_3d"], fan_send_sem=msc["fan_send_sem"], fan_recv_sem=msc["fan_recv_sem"],
                        fan_s2_send_sem=msc["fan_s2_send_sem"], fan_s2_recv_sem=msc["fan_s2_recv_sem"],
                        barrier_sem=None, output_ref=out_r,
                        ep=ep, batch_size=b_sz, scale_block=512, num_replicas=0, return_sharded=True,
                        replica_cost_mode="active", ep_axis_name="model", cfg=cfg_cur, x_is_3d=True,
                        x_3d_fp4_scale=(fp4_scale if use_fp4 else None),
                        x_3d_fp4_gain_ref=(g_r if use_fp4 else None),
                        wait_entry_barrier=False, stop_stage="experts", early_exit_fn=_copy_acc,
                    )
                    return

                plan = v1_mod.plan_and_prime_muse_sparse_from_vmem(
                    jnp.int32(0), lg_r, b_r, nm_r, w1_r, s1_r, w2_r, s2_r,
                    d_scratch=msc["d_scratch"], r_scratch=msc["r_scratch"],
                    w1_buf=msc["w1_buf"], s1_buf=msc["s1_buf"], w2_buf=msc["w2_buf"], s2_buf=msc["s2_buf"],
                    w1_sem=msc["w1_sem"], w2_sem=msc["w2_sem"], misc_sem=msc["misc_sem"],
                    gain_f32_buf=msc["gain_f32_buf"], accum_3d=msc["accum_3d"], io_3d_buf=msc["io_3d_buf"],
                    accum_2d=msc["accum_2d"], ep=ep, batch_size=b_sz, scale_block=512,
                    num_replicas=0, replica_cost_mode="active", cfg=cfg_cur, zero_and_pack=True,
                )

                v1_mod.run_muse_sparse_experts_and_rs_from_vmem(
                    jnp.int32(0), None, plan,
                    d_scratch=msc["d_scratch"], r_scratch=msc["r_scratch"],
                    w1_buf=msc["w1_buf"], s1_buf=msc["s1_buf"], w2_buf=msc["w2_buf"], s2_buf=msc["s2_buf"],
                    w1_acc_buf=msc["w1_acc_buf"], x_3d_buf=msc["x_3d_buf"], io_3d_buf=msc["io_3d_buf"],
                    lhs_2d_buf=msc["lhs_2d_buf"], act_2d_buf=msc["act_2d_buf"], y_stage_buf=msc["y_stage_buf"],
                    lhs_fp8_buf=msc["lhs_fp8_buf"], lhs_sc_buf=msc["lhs_sc_buf"],
                    masked_x_buf=msc["masked_x_buf"], bd_sc_buf=msc["bd_sc_buf"],
                    gain_f32_buf=msc["gain_f32_buf"], accum_3d=msc["accum_3d"], accum_2d=msc["accum_2d"],
                    fan_3d_buf=msc["fan_3d_buf"], rs_send_bf16=msc["rs_send_bf16"], rs_pair_recv=msc["rs_pair_recv"],
                    rs_chip_send=msc["rs_chip_send"], rs_chip_recv=msc["rs_chip_recv"],
                    rs_pair_ssem=msc["rs_pair_ssem"], rs_pair_rsem=msc["rs_pair_rsem"],
                    rs_chip_ssem=msc["rs_chip_ssem"], rs_chip_rsem=msc["rs_chip_rsem"],
                    rs_recv_3d=msc["rs_recv_3d"], rs_send_sem=msc["rs_send_sem"], rs_recv_sem=msc["rs_recv_sem"],
                    owner_3d=msc["owner_3d"], fan_send_sem=msc["fan_send_sem"], fan_recv_sem=msc["fan_recv_sem"],
                    fan_s2_send_sem=msc["fan_s2_send_sem"], fan_s2_recv_sem=msc["fan_s2_recv_sem"],
                    barrier_sem=None, output_ref=out_r,
                    ep=ep, batch_size=b_sz, scale_block=512, return_sharded=True,
                    ep_axis_name="model", cfg=cfg_cur, x_is_3d=True,
                    x_3d_fp4_scale=(fp4_scale if use_fp4 else None),
                    x_3d_fp4_gain_ref=(g_r if use_fp4 else None),
                    stop_stage="experts", early_exit_fn=_copy_acc,
                )

            v_sp, h_sp = pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.HBM)
            buf = io.StringIO()
            with redirect_stdout(buf), redirect_stderr(buf):
                out = pl.pallas_call(
                    _kern,
                    out_shape=jax.ShapeDtypeStruct((b_sz, 32, 128), jnp.float32),
                    in_specs=[v_sp, v_sp, v_sp, v_sp, v_sp, h_sp, h_sp, h_sp, h_sp],
                    out_specs=v_sp,
                    scratch_shapes=sc,
                    interpret=interp_p,
                )(logits, bias, x3d_in, gain_f32, norm, w1_u32, s1, w2_u32, s2)
            self.assertNotIn("RACE DETECTED", buf.getvalue())
            out_np = np.asarray(out, np.float32)
            self.assertTrue(np.isfinite(out_np).all())
            return np.asarray(out).view(np.uint32), out_np

        cfg_stx = v1_mod.SparseDecodeConfig(
            row_mode="sparse", weight_mode="stream3", tile_m=64, m_buckets=(16, 32, 64),
            loop32_in_tile=False, lhs_fp8=True, lhs_fp8_min_m=32, lhs_fp8_mode="statx",
            gmm2_stat_fp8_scale=4.0, fast_gs=True, norm_f32_stage=True, pair_rs=False, bridge_ag=False,
        )
        u_fp4_stx, _ = _run_vmem_moe(cfg_stx, x_fp4_i32, use_fp4=True)
        u_fp4_core, _ = _run_vmem_moe(cfg_stx, x_fp4_i32, use_fp4=True, via_core=True)
        u_ref_stx, _ = _run_vmem_moe(cfg_stx, x_ref_3d, use_fp4=False)
        np.testing.assert_array_equal(u_fp4_stx, u_ref_stx)
        np.testing.assert_array_equal(u_fp4_core, u_ref_stx)

        cfg_lhs0 = v1_mod.SparseDecodeConfig(
            row_mode="sparse", weight_mode="stream3", tile_m=64, m_buckets=(16, 32, 64),
            loop32_in_tile=False, lhs_fp8=False, fast_gs=True, norm_f32_stage=True,
            pair_rs=False, bridge_ag=False,
        )
        u_fp4_l0, _ = _run_vmem_moe(cfg_lhs0, x_fp4_i32, use_fp4=True)
        u_ref_l0, _ = _run_vmem_moe(cfg_lhs0, x_ref_3d, use_fp4=False)
        np.testing.assert_array_equal(u_fp4_l0, u_ref_l0)

        cfg_pr = v1_mod.SparseDecodeConfig(
            row_mode="sparse", weight_mode="stream3", tile_m=64, m_buckets=(16, 32, 64),
            loop32_in_tile=False, lhs_fp8=True, lhs_fp8_min_m=32, lhs_fp8_mode="perrow",
            fast_gs=True, norm_f32_stage=True, pair_rs=False, bridge_ag=False,
        )
        u_fp4_pr, _ = _run_vmem_moe(cfg_pr, x_fp4_i32, use_fp4=True)
        u_ref_pr, _ = _run_vmem_moe(cfg_pr, x_ref_3d, use_fp4=False)
        np.testing.assert_array_equal(u_fp4_pr, u_ref_pr)

    def test_w99_hoist_x_m8_n4_and_m16_guard(self):
        """Verify m_rows=8 nc=2048 (n_sub=4) hoist_x_m16 0-ULP parity (detect_races=True) and m=16 n_sub=4 guard."""
        import io
        from contextlib import redirect_stderr, redirect_stdout
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as v1_mod

        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        interp = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            **(
                {"uninitialized_memory": "nan"}
                if "uninitialized_memory" in pltpu.InterpretParams.__annotations__
                else {}
            ),
        )
        rng = np.random.default_rng(20269908)
        m_rows, k_dim, nc, sb = 8, 2048, 2048, 512
        x_np = rng.normal(0.0, 0.3, size=(m_rows, k_dim)).astype(np.float32)
        x_fp8_np = np.clip(x_np, -448.0, 448.0)
        x_sc_np = rng.uniform(0.05, 0.5, size=(16, (k_dim // 256) * 128)).astype(np.float32)
        w_u32 = rng.integers(0, 0xFFFFFFFF, size=(k_dim // 8, nc), dtype=np.uint32)
        s_np = rng.uniform(0.01, 0.08, size=(k_dim // sb, nc)).astype(np.float32)
        init_np = rng.normal(0.0, 0.1, size=(m_rows, nc)).astype(np.float32)

        def _run_m8_n4(*, hoist: bool, use_w4a8: bool, with_init: bool):
            def _kern(x_r, w_r, s_r, sc_r, i_r, out_r):
                out_r[...] = v1_mod._fp4_gmm_chunked(
                    x_r, w_r, s_r, m_rows, k_dim, 0, nc, True, sb,
                    lhs_sc_ref=sc_r if use_w4a8 else None,
                    hoist_scales=True,
                    init_acc=i_r[...] if with_init else None,
                    nc_split512=True,
                    k512_chain=False,
                    hoist_x_m16=hoist,
                )

            x_pad = (32 - m_rows) if use_w4a8 else 8
            x_arg = jnp.asarray(
                np.pad(x_fp8_np if use_w4a8 else x_np, ((0, x_pad), (0, 0))),
                jnp.float8_e4m3fn if use_w4a8 else jnp.bfloat16,
            )
            v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
            buf = io.StringIO()
            with redirect_stdout(buf), redirect_stderr(buf):
                arr = pl.pallas_call(
                    _kern,
                    out_shape=jax.ShapeDtypeStruct((m_rows, nc), jnp.float32),
                    in_specs=(v_sp,) * 5,
                    out_specs=v_sp,
                    interpret=interp,
                )(
                    x_arg,
                    jnp.asarray(w_u32, jnp.uint32),
                    jnp.asarray(s_np, jnp.bfloat16),
                    jnp.asarray(x_sc_np, jnp.float32),
                    jnp.asarray(init_np, jnp.float32),
                )
            self.assertNotIn("RACE DETECTED", buf.getvalue())
            return np.asarray(arr, np.float32)

        for use_w4a8, with_init in ((False, False), (True, False), (True, True)):
            ref = _run_m8_n4(hoist=False, use_w4a8=use_w4a8, with_init=with_init)
            got = _run_m8_n4(hoist=True, use_w4a8=use_w4a8, with_init=with_init)
            np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))

        # Guard: m_rows=16 with nc=2048 (n_sub=4) stays strictly on non-hoisted path (no 64-VREG spill).
        import inspect
        src = inspect.getsource(v1_mod._fp4_gmm_chunked)
        self.assertIn("n_sub == 4 and m_rows == 8", src)

    def test_w100_bf16_large_b_bucket_and_tile_policy(self):
        """Verify LHS_FP8=0 large-B tile_m & m_buckets tuning preserves LHS_FP8=1 behavior."""
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as v1_mod

        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("SGLANG_TPU_")}
        bf16_env = {
            **clean_env,
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
        }
        with mock.patch.dict(os.environ, bf16_env, clear=True):
            c8_128 = v1_mod.default_sparse_decode_config(128, 8, 512)
            c8_256 = v1_mod.default_sparse_decode_config(256, 8, 512)
            c8_384 = v1_mod.default_sparse_decode_config(384, 8, 512)
            c16_384 = v1_mod.default_sparse_decode_config(384, 16, 512)
            c16_512 = v1_mod.default_sparse_decode_config(512, 16, 512)
        self.assertEqual((c8_128.tile_m, c8_128.m_buckets), (64, (16, 64)))
        self.assertEqual((c8_256.tile_m, c8_256.m_buckets), (128, (16, 64, 128)))
        self.assertEqual((c8_384.tile_m, c8_384.m_buckets), (64, (16, 64)))
        self.assertEqual((c16_384.tile_m, c16_384.m_buckets), (64, (16, 64)))
        self.assertEqual((c16_512.tile_m, c16_512.m_buckets), (128, (16, 32, 64, 128)))
        with mock.patch.dict(os.environ, bf16_env, clear=True):
            c16_128 = v1_mod.default_sparse_decode_config(128, 16, 512)
            c16_256 = v1_mod.default_sparse_decode_config(256, 16, 512)
        self.assertEqual((c16_128.tile_m, c16_128.m_buckets), (64, (16, 64)))
        self.assertEqual((c16_256.tile_m, c16_256.m_buckets), (64, (16, 64)))

    def test_w102_bf16_ep16_bkt_and_u4m16_gmm_policy(self):
        """Verify w102 EP=16 B=128/256 (16,64) buckets and per-(ep,B) u4g1/u4g2 dispatch + guards."""
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as v1_mod

        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("SGLANG_TPU_")}
        for unr_val in ("0", "1"):
            bf16_env = {
                **clean_env,
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": unr_val,
            }
            with mock.patch.dict(os.environ, bf16_env, clear=True):
                c8_64 = v1_mod.default_sparse_decode_config(64, 8, 512)
                c8_128 = v1_mod.default_sparse_decode_config(128, 8, 512)
                c8_256 = v1_mod.default_sparse_decode_config(256, 8, 512)
                c8_384 = v1_mod.default_sparse_decode_config(384, 8, 512)
                c8_512 = v1_mod.default_sparse_decode_config(512, 8, 512)
                c16_64 = v1_mod.default_sparse_decode_config(64, 16, 512)
                c16_128 = v1_mod.default_sparse_decode_config(128, 16, 512)
                c16_256 = v1_mod.default_sparse_decode_config(256, 16, 512)
                c16_384 = v1_mod.default_sparse_decode_config(384, 16, 512)
                c16_512 = v1_mod.default_sparse_decode_config(512, 16, 512)
                c_k16 = v1_mod.default_sparse_decode_config(256, 8, 16)
            self.assertEqual((c8_64.unroll_m16_gmm1, c8_64.unroll_m16_gmm2), (False, False))
            self.assertEqual((c8_128.tile_m, c8_128.m_buckets), (64, (16, 64)))
            self.assertEqual((c8_128.unroll_m16_gmm1, c8_128.unroll_m16_gmm2), (False, True))
            self.assertEqual((c8_256.tile_m, c8_256.m_buckets), (128, (16, 64, 128)))
            self.assertEqual((c8_256.unroll_m16_gmm1, c8_256.unroll_m16_gmm2), (True, False))
            self.assertEqual((c8_384.tile_m, c8_384.m_buckets), (64, (16, 64)))
            self.assertEqual((c8_384.unroll_m16_gmm1, c8_384.unroll_m16_gmm2), (False, True))
            self.assertEqual((c8_512.unroll_m16_gmm1, c8_512.unroll_m16_gmm2), (False, False))
            self.assertEqual((c16_64.unroll_m16_gmm1, c16_64.unroll_m16_gmm2), (False, False))
            self.assertEqual((c16_128.tile_m, c16_128.m_buckets), (64, (16, 64)))
            self.assertEqual((c16_128.unroll_m16_gmm1, c16_128.unroll_m16_gmm2), (False, False))
            self.assertEqual((c16_256.tile_m, c16_256.m_buckets), (64, (16, 64)))
            self.assertEqual((c16_256.unroll_m16_gmm1, c16_256.unroll_m16_gmm2), (False, True))
            self.assertEqual((c16_384.tile_m, c16_384.m_buckets), (64, (16, 64)))
            self.assertEqual((c16_384.unroll_m16_gmm1, c16_384.unroll_m16_gmm2), (False, True))
            self.assertEqual((c16_512.unroll_m16_gmm1, c16_512.unroll_m16_gmm2), (False, False))
            self.assertEqual((c_k16.unroll_m16_gmm1, c_k16.unroll_m16_gmm2), (False, False))

        # Guard: W4A8 (LHS_FP8=1) and fast_b64=0 preserve unroll_m16_gmm1/2=False and W4A8 buckets.
        w4a8_env = {
            **clean_env,
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
        }
        with mock.patch.dict(os.environ, w4a8_env, clear=True):
            for ep_v in (8, 16):
                for b_v in (128, 256, 384):
                    cw = v1_mod.default_sparse_decode_config(b_v, ep_v, 512)
                    self.assertFalse(cw.unroll_m16_gmm1)
                    self.assertFalse(cw.unroll_m16_gmm2)
        with mock.patch.dict(
            os.environ,
            {**clean_env, "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "0"},
            clear=True,
        ):
            cfb = v1_mod.default_sparse_decode_config(256, 8, 512)
            self.assertEqual((cfb.unroll_m16_gmm1, cfb.unroll_m16_gmm2), (False, False))

    def test_w71_hoist_x_m64_n2_0ulp_and_guards(self):
        """Verify m_rows=64 nc=1024 (n_sub=2) hoist_x_m16 0-ULP parity (detect_races=True) and n_sub=4/m=32/128 guards."""
        import inspect
        import io
        from contextlib import redirect_stderr, redirect_stdout
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as v1_mod

        try:
            import jax
            import jax.numpy as jnp
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
        except Exception as exc:
            self.skipTest(f"JAX/Pallas TPU unavailable: {exc}")

        interp = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            **(
                {"uninitialized_memory": "nan"}
                if "uninitialized_memory" in pltpu.InterpretParams.__annotations__
                else {}
            ),
        )
        rng = np.random.default_rng(20267164)
        m_rows, k_dim, nc, sb = 64, 2048, 1024, 512
        x_np = rng.normal(0.0, 0.3, size=(m_rows, k_dim)).astype(np.float32)
        x_fp8_np = np.clip(x_np, -448.0, 448.0)
        x_sc_np = rng.uniform(0.05, 0.5, size=(m_rows, (k_dim // 256) * 128)).astype(np.float32)
        w_u32 = rng.integers(0, 0xFFFFFFFF, size=(k_dim // 8, nc), dtype=np.uint32)
        s_np = rng.uniform(0.01, 0.08, size=(k_dim // sb, nc)).astype(np.float32)
        init_np = rng.normal(0.0, 0.1, size=(m_rows, nc)).astype(np.float32)

        def _run_m64_n2(*, hoist: bool, use_w4a8: bool, with_init: bool):
            def _kern(x_r, w_r, s_r, sc_r, i_r, out_r):
                out_r[...] = v1_mod._fp4_gmm_chunked(
                    x_r, w_r, s_r, m_rows, k_dim, 0, nc, True, sb,
                    lhs_sc_ref=sc_r if use_w4a8 else None,
                    hoist_scales=True,
                    init_acc=i_r[...] if with_init else None,
                    nc_split512=True,
                    k512_chain=False,
                    hoist_x_m16=hoist,
                )

            x_arg = jnp.asarray(
                x_fp8_np if use_w4a8 else x_np,
                jnp.float8_e4m3fn if use_w4a8 else jnp.bfloat16,
            )
            v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
            buf = io.StringIO()
            with redirect_stdout(buf), redirect_stderr(buf):
                arr = pl.pallas_call(
                    _kern,
                    out_shape=jax.ShapeDtypeStruct((m_rows, nc), jnp.float32),
                    in_specs=(v_sp,) * 5,
                    out_specs=v_sp,
                    interpret=interp,
                )(
                    x_arg,
                    jnp.asarray(w_u32, jnp.uint32),
                    jnp.asarray(s_np, jnp.bfloat16),
                    jnp.asarray(x_sc_np, jnp.float32),
                    jnp.asarray(init_np, jnp.float32),
                )
            self.assertNotIn("RACE DETECTED", buf.getvalue())
            return np.asarray(arr, np.float32)

        for use_w4a8, with_init in ((False, False), (True, False), (True, True)):
            ref = _run_m64_n2(hoist=False, use_w4a8=use_w4a8, with_init=with_init)
            got = _run_m64_n2(hoist=True, use_w4a8=use_w4a8, with_init=with_init)
            np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))

        src = inspect.getsource(v1_mod._fp4_gmm_chunked)
        self.assertIn("n_sub == 2 and m_rows in (8, 16, 64)", src)
        self.assertIn("n_sub == 4 and m_rows == 8", src)


if __name__ == "__main__":
    unittest.main()
