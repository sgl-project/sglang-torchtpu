# SPDX-License-Identifier: Apache-2.0
"""Unit tests for fast TensorCore fused top-k (V-612) and yield-to-fill."""

import os
import unittest
from unittest import mock

os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax.numpy as jnp
import numpy as np
from jax._src.pallas.mosaic import pallas_call_registration as pcr
from jax.experimental.pallas import tpu as pltpu

from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.kernels.index_selection.fp8 import fused_topk
from sglang_tpu.models.deepseek_v41.kernels.index_candidates import sparse
from sglang_tpu.models.deepseek_v41.ops import indexer as indexer_ops
from sglang_tpu.pallas_export import tpu_info_for_cpu_export

# Non-column 128-aligned visit order exercising custom tie-order boundaries at
# 8192 and 12288 alongside the default column-order path (visit_order=None).
_NON_COLUMN_VISIT_16K = (
    (0, 2048),
    (6144, 2048),
    (4096, 2048),
    (2048, 2048),
    (14336, 2048),
    (12288, 2048),
    (10240, 2048),
    (8192, 2048),
)

register_tpu_ci(
    est_time=60,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)


def _sc_reference_topk(
    scores_2d: np.ndarray,
    block_ids: np.ndarray,
    scan_pos: np.ndarray,
    *,
    k: int = 512,
    block: int = 8,
) -> np.ndarray:
    """Exact tie-ordered top-k reference sorted ascending."""
    flat = scores_2d.reshape(-1)
    bits = flat.astype(np.float32).view(np.int32)
    keys = np.where(bits < 0, bits ^ np.int32(0x7FFFFFFF), bits)
    neg_inf_key = np.int32(-2139095041)
    perm = np.lexsort((scan_pos, -keys.astype(np.int64)))
    top_cols = perm[:k]
    top_cols = top_cols[keys[top_cols] > neg_inf_key]
    blk = block_ids[top_cols // block]
    ok = blk >= 0
    logical = np.sort((blk[ok] * block + (top_cols[ok] & (block - 1))).astype(np.int32))
    out = np.full(k, -1, dtype=np.int32)
    out[: logical.size] = logical
    return out


def _export_mosaic_ir(fn, *specs) -> str:
    """Capture the lowered Mosaic MLIR module for a single TPU7x pallas_call."""
    orig = pcr.lowering.lower_jaxpr_to_pipelined_module
    captured = []

    def hooked(*args, **kwargs):
        res = orig(*args, **kwargs)
        mod = res[0] if isinstance(res, tuple) else res
        captured.append(str(mod))
        return res

    pcr.lowering.lower_jaxpr_to_pipelined_module = hooked
    try:
        jax.export.export(fn, platforms=("tpu",))(*specs)
    finally:
        pcr.lowering.lower_jaxpr_to_pipelined_module = orig
    if len(captured) != 1:
        raise AssertionError(f"Expected 1 lowered Mosaic module, got {len(captured)}")
    return captured[0]


class TestFusedTopkFast(unittest.TestCase):
    def test_flags_default_off(self):
        with mock.patch.dict("os.environ", {}, clear=False):
            self.assertFalse(tpu_envs.SGLANG_TPU_DSV41_IDX_FUSED_TOPK_FAST.default)
            self.assertFalse(
                tpu_envs.SGLANG_TPU_DSV41_IDX_FUSED_TOPK_YIELD_TO_FILL.default
            )

    def test_v612_bit_exact_vs_sc_and_v324(self):
        visit_16k = _NON_COLUMN_VISIT_16K
        order_idx = np.concatenate(
            [np.arange(s, s + sz, dtype=np.int32) for s, sz in visit_16k]
        )
        scan_pos = np.empty(16384, dtype=np.int32)
        scan_pos[order_idx] = np.arange(16384, dtype=np.int32)

        def make_runner(fast: bool, visit_order=visit_16k):
            @jax.jit
            def run(scores_4, splits_4, block_ids_4):
                kb = fused_topk.order_keys(scores_4)
                tbl = fused_topk.candidate_byte_table(block_ids_4, 8)
                out = fused_topk.select_rows(
                    kb,
                    [splits_4[r] for r in range(4)],
                    [tbl[r] for r in range(4)],
                    k=512,
                    block=8,
                    visit_order=visit_order,
                    fast=fast,
                )
                return jnp.stack(
                    [
                        jnp.concatenate([ch.reshape(-1) for ch in row_chunks])
                        for row_chunks in out
                    ]
                )

            return run

        rng = np.random.default_rng(20261216)

        def make_blocks_and_splits():
            bids = np.full((4, 2048), -1, dtype=np.int32)
            splits = np.zeros((4,), dtype=np.int32)
            for r in range(4):
                n1 = int(rng.integers(200, 1200))
                n2 = int(rng.integers(200, 2048 - n1 + 1))
                pool = np.sort(rng.choice(16384, size=n1 + n2, replace=False))
                bids[r, :n1] = pool[:n1]
                bids[r, n1 : n1 + n2] = pool[n1 : n1 + n2]
                splits[r] = n1 * 8
            return bids, splits

        cases = []
        # 1. Continuous f32 scores (typical serving distribution).
        cases.append(
            ("continuous_f32", rng.standard_normal((4, 128, 128)).astype(np.float32))
        )
        # 2. BF16-quantized heavy ties.
        bf_scores = (
            jnp.asarray(rng.standard_normal((4, 128, 128)), jnp.float32)
            .astype(jnp.bfloat16)
            .astype(jnp.float32)
        )
        cases.append(("bf16_ties", np.asarray(bf_scores)))
        # 3. Forced ties straddling the 8192 / 12288 visit_16k boundaries.
        tied = rng.standard_normal((4, 128, 128)).astype(np.float32)
        tied[:, :, :] = -1.0
        tied[:, 0:2, :] = 3.5  # 256 winners above threshold
        tied[:, 63:66, :] = 2.0  # straddles 8192 boundary (row 64)
        tied[:, 95:98, :] = 2.0  # straddles 12288 boundary (row 96)
        cases.append(("visit_boundary_ties", tied))
        # 4. Edge rows: all-zero, all -inf, short (< 512 finite), negative zero vs +0.
        edge = np.full((4, 128, 128), -np.inf, dtype=np.float32)
        edge[0] = 0.0
        edge[1, :, :] = -np.inf
        edge[2, 0:2, :] = rng.standard_normal((2, 128)).astype(np.float32)
        edge[3, :10, :] = np.float32(-0.0)
        edge[3, 10:12, :] = np.float32(+0.0)
        cases.append(("edge_zero_neginf_short", edge))

        orig_roll = pltpu.roll
        try:
            pltpu.roll = lambda x, shift, axis: jnp.roll(x, shift, axis=axis)
            col_pos = np.arange(16384, dtype=np.int32)
            for visit_order, pos in ((visit_16k, scan_pos), (None, col_pos)):
                run_v324 = make_runner(False, visit_order=visit_order)
                run_v612 = make_runner(True, visit_order=visit_order)
                for name, scores in cases:
                    bids, splits = make_blocks_and_splits()
                    masked = scores.copy()
                    for r in range(4):
                        valid_cols = np.repeat(bids[r] >= 0, 8).reshape(128, 128)
                        masked[r] = np.where(valid_cols, masked[r], -np.inf)
                    got_v324 = np.asarray(run_v324(masked, splits, bids))
                    got_v612 = np.asarray(run_v612(masked, splits, bids))
                    for r in range(4):
                        ref = _sc_reference_topk(masked[r], bids[r], pos)
                        np.testing.assert_array_equal(
                            got_v324[r],
                            ref,
                            err_msg=f"V-324 mismatch on {name} row {r}",
                        )
                        np.testing.assert_array_equal(
                            got_v612[r],
                            ref,
                            err_msg=f"V-612 mismatch on {name} row {r}",
                        )
        finally:
            pltpu.roll = orig_roll

    @unittest.skipUnless(
        hasattr(pltpu, "annotate"),
        f"jax {jax.__version__}: the TPU7x export targets jax >= 0.11 (pltpu.annotate)",
    )
    def test_tpu7x_export_invariance_and_mosaic_ir(self):
        visit_16k = _NON_COLUMN_VISIT_16K
        rows = 12
        groups = 6
        q_s = jax.ShapeDtypeStruct((rows, 32, 128), jnp.float8_e4m3fn)
        k_s = jax.ShapeDtypeStruct((groups * 128 * 33, 128), jnp.int32)
        w_s = jax.ShapeDtypeStruct((rows, 32), jnp.float32)
        win_s = jax.ShapeDtypeStruct((rows, 4), jnp.int32)
        tbl_s = jax.ShapeDtypeStruct((rows, 48, 128), jnp.bfloat16)
        qsl_s = jax.ShapeDtypeStruct((groups + 1,), jnp.int32)

        def export_body(fast_env: str) -> str:
            with (
                mock.patch(
                    "sglang_tpu.pallas_export.get_pallas_tpu_device_kind",
                    return_value="TPU7x",
                ),
                tpu_info_for_cpu_export(),
                mock.patch.dict(
                    "os.environ",
                    {"SGLANG_TPU_DSV41_IDX_FUSED_TOPK_FAST": fast_env},
                    clear=False,
                ),
            ):
                sparse.fp8_gathered_mqa_topk.clear_cache()
                fn = jax.jit(
                    lambda q, k, w, win, tbl, qsl: sparse.fp8_gathered_mqa_topk(
                        q,
                        k,
                        w,
                        win,
                        tbl,
                        query_start_loc=qsl,
                        output_width=16384,
                        k=512,
                        block=8,
                        tie_order=visit_16k,
                    )
                )
                return _export_mosaic_ir(fn, q_s, k_s, w_s, win_s, tbl_s, qsl_s)

        try:
            body_off = export_body("0")
            body_off_repeat = export_body("0")
            body_fast = export_body("1")
        finally:
            sparse.fp8_gathered_mqa_topk.clear_cache()

        self.assertEqual(body_off, body_off_repeat)
        self.assertNotEqual(body_off, body_fast)

        # Mosaic IR safety on V-612: zero non-aligned axis-1 concats or lane slices.
        bad_concat = [
            ln
            for ln in body_fast.splitlines()
            if "tpu.concatenate" in ln and "in 1 :" in ln and "128x1x" in ln
        ]
        bad_lane_slice = [
            ln
            for ln in body_fast.splitlines()
            if "extract_strided_slice" in ln
            and "128x1x" in ln
            and "offsets = [0, 0]" not in ln
        ]
        self.assertEqual(len(bad_concat), 0)
        self.assertEqual(len(bad_lane_slice), 0)

        mm_off = body_off.count("tpu.matmul")
        mm_fast = body_fast.count("tpu.matmul")
        mr_off = body_off.count("vector.multi_reduction")
        mr_fast = body_fast.count("vector.multi_reduction")
        # V-612 cuts 28 MXU matmuls and 26 cross-lane reductions vs V-324.
        self.assertEqual(mm_off - mm_fast, 28)
        self.assertEqual(mr_off - mr_fast, 26)

    def test_yield_to_fill_allows_fenced_sc_while_keeping_tc_for_other_layers(self):
        import torch

        q = torch.empty((12, 32, 128), dtype=torch.bfloat16)
        weights = torch.empty((12, 32), dtype=torch.float32)
        lengths = torch.full((12,), 1024, dtype=torch.int32)
        prepared = (
            torch.empty((6 * 128 * 33, 128), dtype=torch.int32),
            torch.empty((12, 2048), dtype=torch.int32),
            torch.empty((7,), dtype=torch.int32),
            torch.empty((12,), dtype=torch.int32),
            torch.empty((12, 2), dtype=torch.int32),
        )
        fence = torch.zeros((1,), dtype=torch.int32)

        with mock.patch.dict(
            "os.environ",
            {
                "SGLANG_TPU_DSV41_IDX_FUSED_TOPK_MAX_ROWS": "12",
                "SGLANG_TPU_DSV41_IDX_FUSED_TOPK_YIELD_TO_FILL": "0",
            },
            clear=False,
        ):
            self.assertIsNone(
                indexer_ops.fused_topk_reason(
                    rows=12, count=2048, block_size=8, width=131072, topk=512
                )
            )
            with self.assertRaisesRegex(ValueError, "no SparseCore wait to fence"):
                indexer_ops.select_prepared_fenced(
                    q,
                    weights,
                    lengths,
                    prepared,
                    fence,
                    width=131072,
                    topk=512,
                    block_size=8,
                )

        called = {}

        def fake_op(name):
            def _fn(*args):
                del args
                called["name"] = name
                return (torch.empty((12, 512), dtype=torch.int32), fence)

            return _fn

        with (
            mock.patch.dict(
                "os.environ",
                {
                    "SGLANG_TPU_DSV41_IDX_FUSED_TOPK_MAX_ROWS": "12",
                    "SGLANG_TPU_DSV41_IDX_FUSED_TOPK_YIELD_TO_FILL": "1",
                },
                clear=False,
            ),
            mock.patch.object(indexer_ops, "_op", side_effect=fake_op),
        ):
            # Other consumer layers still use fused TC top-k.
            self.assertIsNone(
                indexer_ops.fused_topk_reason(
                    rows=12, count=2048, block_size=8, width=131072, topk=512
                )
            )
            # Consumer with an active fill yields cleanly to select_prepared_fenced.
            out_sel, out_fence = indexer_ops.select_prepared_fenced(
                q,
                weights,
                lengths,
                prepared,
                fence,
                width=131072,
                topk=512,
                block_size=8,
            )
            self.assertEqual(called["name"], "select_prepared_fenced")
            self.assertEqual(tuple(out_sel.shape), (12, 512))
            self.assertIs(out_fence, fence)


if __name__ == "__main__":
    unittest.main()
