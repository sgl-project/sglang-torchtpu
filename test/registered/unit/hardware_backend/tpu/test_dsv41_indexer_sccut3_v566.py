# SPDX-License-Identifier: Apache-2.0
"""Unit tests for cooperative block_topk_maxima (p=2/p=4) and interleaved fused_topk (V-566)."""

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
from sglang_tpu.kernels.index_selection import block_topk_maxima
from sglang_tpu.kernels.index_selection.fp8 import fused_topk
from sglang_tpu.models.deepseek_v41.kernels.index_candidates import sparse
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


def _ordered_u32_np(arr: np.ndarray) -> np.ndarray:
    bits = arr.astype(np.float32).view(np.uint32)
    sign = (bits.view(np.int32) >> 31).view(np.uint32)
    return bits ^ (sign | np.uint32(1 << 31))


def _coop_block_topk_model(
    scores_row: np.ndarray,
    length: int,
    maxima_row: np.ndarray,
    *,
    k: int = 512,
    block_size: int = 8,
    publish: int = 0,
    p: int = 2,
    stage: int = 1024,
):
    """Exact NumPy model of _block_topk_coop Stage-1/Stage-2 partitioning and rebalancing."""
    lanes = 16
    blocks = ((k + 1 + lanes - 1) // lanes) * lanes
    neg_inf_u32 = np.uint32(0xFFFFFFFF ^ 0xFF800000)
    live_blocks = (length + block_size - 1) // block_size
    total_chunks = (live_blocks + stage - 1) // stage

    # Stage 1: p contiguous stage-aligned partitions.
    part_bits = []
    part_pos = []
    for part in range(p):
        c0 = (part * total_chunks) // p
        c1 = ((part + 1) * total_chunks) // p
        b0 = c0 * stage
        b1 = min(c1 * stage, live_blocks)
        pos = np.arange(b0, b1, dtype=np.int32)
        vals = maxima_row[b0:b1].copy()
        if publish and b1 == live_blocks and live_blocks > 0:
            vals[-1] = np.float32(np.inf)
        part_bits.append(_ordered_u32_np(vals))
        part_pos.append(pos)

    def coop_select(bits_parts, id_parts, quota):
        all_bits = (
            np.concatenate(bits_parts)
            if any(b.size for b in bits_parts)
            else np.array([], np.uint32)
        )
        finite = all_bits[all_bits > neg_inf_u32]
        if finite.size == 0:
            return np.full(quota, -1, np.int32), np.uint32(neg_inf_u32 + 1)
        if finite.size <= quota:
            gate = np.uint32(neg_inf_u32 + 1)
            out_parts = [ids[b >= gate] for b, ids in zip(bits_parts, id_parts)]
            merged = np.concatenate(out_parts) if out_parts else np.array([], np.int32)
            out = np.full(quota, -1, np.int32)
            out[: merged.size] = merged
            return out, gate
        lower = np.partition(finite, finite.size - quota)[finite.size - quota]
        above_total = int((finite > lower).sum())
        rem = quota - above_total
        # Ascending-partition tie budget (prior_ties).
        ties_per_part = [int((b == lower).sum()) for b in bits_parts]
        out_parts = []
        prior = 0
        for b, ids, tc in zip(bits_parts, id_parts, ties_per_part):
            local_rem = max(rem - prior, 0)
            eq = b == lower
            ranks = np.cumsum(eq)
            sel = (b > lower) | (eq & (ranks <= local_rem))
            out_parts.append(ids[sel])
            prior += tc
        merged = np.concatenate(out_parts)
        out = np.full(quota, -1, np.int32)
        out[: merged.size] = merged
        return out, max(lower, np.uint32(neg_inf_u32 + 1))

    pub_out = None
    if publish:
        pub_out, _ = coop_select(part_bits, part_pos, publish)

    chosen_blocks_arr, s1_gate = coop_select(part_bits, part_pos, blocks)
    chosen_blocks = chosen_blocks_arr[chosen_blocks_arr >= 0]

    # Stage 2: rebalance chosen blocks evenly across p subcores in ascending order.
    s2_bits, s2_ids = [], []
    n_chosen = chosen_blocks.size
    for part in range(p):
        m0 = (part * n_chosen) // p
        m1 = ((part + 1) * n_chosen) // p
        my_b = chosen_blocks[m0:m1]
        if my_b.size == 0:
            s2_bits.append(np.array([], np.uint32))
            s2_ids.append(np.array([], np.int32))
            continue
        cols = (
            my_b[:, None] * block_size + np.arange(block_size, dtype=np.int32)[None, :]
        ).reshape(-1)
        valid = cols < length
        vals = np.where(valid, scores_row[np.where(valid, cols, 0)], -np.inf).astype(
            np.float32
        )
        bits = _ordered_u32_np(vals)
        keep = bits >= s1_gate
        s2_bits.append(bits[keep])
        s2_ids.append(cols[keep])

    sel_out, _ = coop_select(s2_bits, s2_ids, k)
    return (sel_out, pub_out) if publish else sel_out


def _export_mosaic_ir(fn, *specs) -> str:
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


class TestIndexerScCut3AndV566(unittest.TestCase):
    def test_new_flags_default_off(self):
        with mock.patch.dict("os.environ", {}, clear=False):
            self.assertFalse(tpu_envs.SGLANG_TPU_DSV41_IDX_BLOCK_TOPK_PAR.default)
            self.assertFalse(
                tpu_envs.SGLANG_TPU_DSV41_IDX_FUSED_TOPK_INTERLEAVE.default
            )

    def test_block_topk_coop_model_exact_vs_p1_reference(self):
        rng = np.random.default_rng(20261216)
        width, bs, k = 32768, 8, 512
        for publish in (0, 2048):
            for length in (0, 1, 7, 511, 512, 4224, 16384, 32768):
                scores = np.full(width, -np.inf, dtype=np.float32)
                if length > 0:
                    vals = rng.standard_normal(length).astype(np.float32)
                    # Force cross-partition ties and recency spike.
                    if length >= 8192:
                        vals[1000:1600] = np.float32(2.25)
                        vals[length - 1024 : length] += np.float32(3.0)
                    scores[:length] = vals
                maxima = scores.reshape(-1, bs).max(axis=-1)
                ref = _coop_block_topk_model(
                    scores, length, maxima, k=k, block_size=bs, publish=publish, p=1
                )
                for p in (2, 4):
                    got = _coop_block_topk_model(
                        scores, length, maxima, k=k, block_size=bs, publish=publish, p=p
                    )
                    if publish:
                        np.testing.assert_array_equal(got[0], ref[0])
                        np.testing.assert_array_equal(got[1], ref[1])
                    else:
                        np.testing.assert_array_equal(got, ref)

    def test_block_topk_par_tpu7x_export_and_default_off_invariance(self):
        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_pallas_tpu_device_kind",
                return_value="TPU7x",
            ),
            tpu_info_for_cpu_export(),
            mock.patch.object(jax, "default_backend", return_value="tpu"),
        ):
            s_s = jax.ShapeDtypeStruct((6, 524288), jnp.float32)
            l_s = jax.ShapeDtypeStruct((6,), jnp.int32)
            m_s = jax.ShapeDtypeStruct((6, 65536), jnp.float32)

            def export_with(env_val: str, partitions=None) -> str:
                with mock.patch.dict(
                    "os.environ",
                    {"SGLANG_TPU_DSV41_IDX_BLOCK_TOPK_PAR": env_val},
                    clear=False,
                ):
                    fn = jax.jit(
                        lambda s, l, m: block_topk_maxima.block_topk(
                            s,
                            l,
                            k=512,
                            block_size=8,
                            maxima=m,
                            partitions=partitions,
                        )
                    )
                    return jax.export.export(fn, platforms=("tpu",))(
                        s_s, l_s, m_s
                    ).mlir_module()

            def _strip_locs(ir: str) -> str:
                return "\n".join(
                    ln for ln in ir.splitlines() if not ln.startswith("#loc")
                )

            ir_off = export_with("0")
            ir_p1 = export_with("0", partitions=1)
            ir_on = export_with("1")
            ir_p2 = export_with("0", partitions=2)
            ir_p4 = export_with("0", partitions=4)

            self.assertEqual(_strip_locs(ir_off), _strip_locs(ir_p1))
            self.assertNotEqual(_strip_locs(ir_off), _strip_locs(ir_on))
            self.assertIn("block_topk_p2", ir_p2)
            self.assertIn("block_topk_p4", ir_p4)

    def test_fused_topk_accelerated_bit_exact_vs_sc(self):
        visit_16k = _NON_COLUMN_VISIT_16K
        order_idx = np.concatenate(
            [np.arange(s, s + sz, dtype=np.int32) for s, sz in visit_16k]
        )
        scan_pos = np.empty(16384, dtype=np.int32)
        scan_pos[order_idx] = np.arange(16384, dtype=np.int32)
        col_pos = np.arange(16384, dtype=np.int32)

        rng = np.random.default_rng(20261216)
        orig_roll = pltpu.roll
        try:
            pltpu.roll = lambda x, shift, axis: jnp.roll(x, shift, axis=axis)
            for visit_order, pos in ((visit_16k, scan_pos), (None, col_pos)):
                for active_rows in (4, 2):
                    for radix2, direct_pick in (
                        (False, False),
                        (True, False),
                        (True, True),
                    ):

                        @jax.jit
                        def run(
                            scores_4,
                            splits_4,
                            bids_4,
                            radix2=radix2,
                            direct_pick=direct_pick,
                            active_rows=active_rows,
                            visit_order=visit_order,
                        ):
                            kb = fused_topk.order_keys(scores_4)
                            tbl = fused_topk.candidate_byte_table(bids_4, 8)
                            out = fused_topk.select_rows_accelerated(
                                kb,
                                [splits_4[r] for r in range(active_rows)],
                                [tbl[r] for r in range(active_rows)],
                                k=512,
                                block=8,
                                visit_order=visit_order,
                                radix2=radix2,
                                batched_bitonic=True,
                                active_rows=active_rows,
                                direct_pick=direct_pick,
                            )
                            return jnp.stack(
                                [
                                    jnp.concatenate([ch.reshape(-1) for ch in rc])
                                    for rc in out
                                ]
                            )

                        for dist in ("cont", "bf16", "boundary_ties", "edges"):
                            bids = np.full((4, 2048), -1, dtype=np.int32)
                            splits = np.zeros((4,), dtype=np.int32)
                            for r in range(4):
                                n1 = int(rng.integers(200, 1200))
                                n2 = int(rng.integers(200, 2048 - n1 + 1))
                                pool = np.sort(
                                    rng.choice(16384, size=n1 + n2, replace=False)
                                )
                                bids[r, :n1] = pool[:n1]
                                bids[r, n1 : n1 + n2] = pool[n1 : n1 + n2]
                                splits[r] = n1 * 8

                            if dist == "cont":
                                scores = rng.standard_normal((4, 128, 128)).astype(
                                    np.float32
                                )
                            elif dist == "bf16":
                                scores = np.asarray(
                                    jnp.asarray(
                                        rng.standard_normal((4, 128, 128)), jnp.float32
                                    )
                                    .astype(jnp.bfloat16)
                                    .astype(jnp.float32)
                                )
                            elif dist == "boundary_ties":
                                scores = np.full((4, 128, 128), -1.0, dtype=np.float32)
                                scores[:, 0:2, :] = 3.5
                                scores[:, 63:66, :] = 2.0
                                scores[:, 95:98, :] = 2.0
                            else:
                                scores = np.full(
                                    (4, 128, 128), -np.inf, dtype=np.float32
                                )
                                scores[0] = 0.0
                                scores[1] = -np.inf
                                scores[2, 0:2, :] = rng.standard_normal(
                                    (2, 128)
                                ).astype(np.float32)
                                scores[3, :10, :] = np.float32(-0.0)
                                scores[3, 10:12, :] = np.float32(+0.0)

                            masked = scores.copy()
                            for r in range(4):
                                valid = np.repeat(bids[r] >= 0, 8).reshape(128, 128)
                                masked[r] = np.where(valid, masked[r], -np.inf)

                            got = np.asarray(run(masked, splits, bids))
                            for r in range(active_rows):
                                ref = _sc_reference_topk(masked[r], bids[r], pos)
                                np.testing.assert_array_equal(got[r], ref)
        finally:
            pltpu.roll = orig_roll

    @unittest.skipUnless(
        hasattr(pltpu, "annotate"),
        f"jax {jax.__version__}: the TPU7x export targets jax >= 0.11 (pltpu.annotate)",
    )
    def test_v566_tpu7x_export_invariance_and_mosaic_ir(self):
        visit_16k = _NON_COLUMN_VISIT_16K
        rows, groups = 12, 6
        q_s = jax.ShapeDtypeStruct((rows, 32, 128), jnp.float8_e4m3fn)
        k_s = jax.ShapeDtypeStruct((groups * 128 * 33, 128), jnp.int32)
        w_s = jax.ShapeDtypeStruct((rows, 32), jnp.float32)
        win_s = jax.ShapeDtypeStruct((rows, 4), jnp.int32)
        tbl_s = jax.ShapeDtypeStruct((rows, 48, 128), jnp.bfloat16)
        qsl_s = jax.ShapeDtypeStruct((groups + 1,), jnp.int32)

        def export_body(interleave_env: str, mode=None) -> str:
            with (
                mock.patch(
                    "sglang_tpu.pallas_export.get_pallas_tpu_device_kind",
                    return_value="TPU7x",
                ),
                tpu_info_for_cpu_export(),
                mock.patch.dict(
                    "os.environ",
                    {
                        "SGLANG_TPU_DSV41_IDX_FUSED_TOPK_FAST": "1",
                        "SGLANG_TPU_DSV41_IDX_FUSED_TOPK_INTERLEAVE": interleave_env,
                    },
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
                        interleave_topk=mode,
                    )
                )
                return _export_mosaic_ir(fn, q_s, k_s, w_s, win_s, tbl_s, qsl_s)

        try:
            ir_off = export_body("0")
            ir_off2 = export_body("0")
            ir_on = export_body("1")
        finally:
            sparse.fp8_gathered_mqa_topk.clear_cache()

        self.assertEqual(ir_off, ir_off2)
        self.assertNotEqual(ir_off, ir_on)
        bad_concat = [
            ln
            for ln in ir_on.splitlines()
            if "tpu.concatenate" in ln and "in 1 :" in ln and "128x1x" in ln
        ]
        bad_slice = [
            ln
            for ln in ir_on.splitlines()
            if "extract_strided_slice" in ln
            and "128x1x" in ln
            and "offsets = [0, 0]" not in ln
        ]
        self.assertEqual(len(bad_concat), 0)
        self.assertEqual(len(bad_slice), 0)


if __name__ == "__main__":
    unittest.main()
