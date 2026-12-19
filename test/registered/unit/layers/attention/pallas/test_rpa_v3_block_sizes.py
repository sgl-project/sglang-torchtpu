# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the RPA v3 kernel's default block sizes on tpu7x.

Pure arithmetic: ``get_tpu_version`` reads ``jax.devices()[0]`` and is patched
out, so the file runs on a CPU-only host as long as JAX imports.
"""

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=10, suite="stage-a-test-tpu-unit", chips=1)

import unittest
from unittest import mock

import jax.numpy as jnp

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa
from sglang_tpu.attention.pallas.rpa_rel_bias import rel_block_sizes, rel_sub_tile

MIB = 1024 * 1024
TPU7X_VMEM = 64 * MIB


def _block_sizes(
    *,
    num_q_heads,
    num_kv_heads,
    head_dim,
    kv_dtype,
    vmem_limit,
    sliding_window=None,
    page_size=128,
    tpu_version=7,
):
    """Mixed-case blocks for a 16k-token, 32k-context prefill."""
    with mock.patch.object(rpa, "get_tpu_version", return_value=tpu_version):
        return rpa.get_default_block_sizes(
            jnp.bfloat16,
            kv_dtype,
            num_q_heads,
            num_kv_heads,
            head_dim,
            page_size,
            16384,
            64,
            32768 // page_size + 2,
            case=rpa.RpaCase.MIXED,
            vmem_limit_bytes=vmem_limit,
            sliding_window=sliding_window,
        )


class TestTpu7xPrefillBlocks(CustomTestCase):
    def test_qwen3_30b_prefill_gets_128_query_rows_per_block(self):
        """32 query heads over 4 KV heads, head_dim 128, fp8 KV, the whole
        64 MiB of VMEM: the query block settles at 128 rows with 2048-row KV
        blocks. Measured on tpu7x: 128 rows run a 16k-context stage forward
        28% faster than the 32 rows a 32 MiB limit with a 4x intermediate
        estimate produced, and 256 rows run no faster than 128."""
        blocks = _block_sizes(
            num_q_heads=32,
            num_kv_heads=4,
            head_dim=128,
            kv_dtype=jnp.float8_e4m3fn,
            vmem_limit=TPU7X_VMEM,
        )
        self.assertEqual(
            (blocks["bq_sz"], blocks["bkv_sz"], blocks["bkv_csz"]), (128, 2048, 512)
        )

    def test_a_256_row_query_block_exceeds_the_estimate_budget(self):
        """The same shape halves exactly once: 256 rows are over the 60%
        budget of the whole VMEM, 128 rows are within it."""
        est = rpa.get_vmem_estimate_bytes(
            4, 8, 128, 256, 2048, jnp.bfloat16, jnp.float8_e4m3fn, bkv_csz=512
        )
        self.assertGreater(est, int(TPU7X_VMEM * 0.60))
        est_128 = rpa.get_vmem_estimate_bytes(
            4, 8, 128, 128, 2048, jnp.bfloat16, jnp.float8_e4m3fn, bkv_csz=512
        )
        self.assertLessEqual(est_128, int(TPU7X_VMEM * 0.60))

    def test_twice_the_kv_heads_in_bf16_halve_the_query_block(self):
        """gpt-oss-120b's 64 query heads over 8 KV heads keep twice as many
        heads' intermediates live at once, and bf16 KV blocks take twice the
        VMEM of fp8 ones, so the query block settles at 64 rows. Measured on
        tpu7x: 64 rows run 8 to 13% faster than 32, 128 no faster than 64."""
        blocks = _block_sizes(
            num_q_heads=64,
            num_kv_heads=8,
            head_dim=64,
            kv_dtype=jnp.bfloat16,
            vmem_limit=TPU7X_VMEM,
        )
        self.assertEqual((blocks["bq_sz"], blocks["bkv_sz"]), (64, 2048))

    def test_high_head_count_pp8_shrinks_bkv_before_collapsing_bq(self):
        """Muse Spark PP=8 (TP=1) runs 128 query heads over 16 KV heads per
        core. At bkv_sz=2048, bkv_x2 alone consumes 34 MiB of a 38.4 MiB
        budget and previously collapsed bq_sz to 8 (70.49 ms/layer). Shrinking
        bkv_sz down to bkv_csz=512 keeps bq_sz=64 (18.05 ms/layer, 38.35 MiB
        measured VMEM on tpu7x) across bf16 KV, fp8 KV, and 8-head packed KV."""
        for num_kv_heads, head_dim, kv_dtype in (
            (16, 64, jnp.bfloat16),
            (16, 64, jnp.float8_e4m3fn),
            (8, 128, jnp.float8_e4m3fn),
        ):
            blocks = _block_sizes(
                num_q_heads=128,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                kv_dtype=kv_dtype,
                vmem_limit=TPU7X_VMEM,
            )
            self.assertEqual(
                (
                    blocks["bq_sz"],
                    blocks["bkv_sz"],
                    blocks["bq_csz"],
                    blocks["bkv_csz"],
                ),
                (64, 512, 64, 512),
            )


def _as_tuple(blocks):
    return (blocks["bq_sz"], blocks["bkv_sz"], blocks["bq_csz"], blocks["bkv_csz"])


class TestTpu7xSlidingWindowPrefillBlocks(CustomTestCase):
    """A window much shorter than the KV compute chunk sizes the blocks so the
    kernel's skip of keys left of the window removes nearly all masked work."""

    def test_gpt_oss_sliding_layers_get_window_sized_compute_chunks(self):
        """gpt-oss's 128-token window with 8 query heads per KV head, at every
        TP degree and KV dtype: 128-row query blocks, 512-key KV blocks and
        128-key compute chunks. Measured on tpu7x at TP1, TP2 and TP8,
        16K-token prefills: 1.18 to 1.36x faster than the full-attention
        blocks, and at most 3% behind the best of the blocks measured around
        them."""
        for num_q_heads, num_kv_heads in ((64, 8), (32, 4), (16, 2), (8, 1)):
            for kv_dtype in (jnp.float8_e4m3fn, jnp.bfloat16):
                with self.subTest(heads=(num_q_heads, num_kv_heads), kv=kv_dtype):
                    blocks = _block_sizes(
                        num_q_heads=num_q_heads,
                        num_kv_heads=num_kv_heads,
                        head_dim=64,
                        kv_dtype=kv_dtype,
                        vmem_limit=TPU7X_VMEM,
                        sliding_window=128,
                    )
                    self.assertEqual(_as_tuple(blocks), (128, 512, 128, 128))

    def test_compute_chunks_do_not_split_a_page(self):
        """At page 256 the window-sized compute chunk rounds up to a page."""
        blocks = _block_sizes(
            num_q_heads=64,
            num_kv_heads=8,
            head_dim=64,
            kv_dtype=jnp.float8_e4m3fn,
            vmem_limit=TPU7X_VMEM,
            sliding_window=128,
            page_size=256,
        )
        self.assertEqual(_as_tuple(blocks), (128, 512, 128, 256))

    def test_the_rule_needs_a_query_chunk_and_its_window_in_one_kv_chunk(self):
        """128 query rows see 128 + window - 1 keys: up to 512 (window 385)
        the rule applies; one more key and the full-attention blocks stay."""
        kwargs = dict(
            num_q_heads=64,
            num_kv_heads=8,
            head_dim=64,
            kv_dtype=jnp.float8_e4m3fn,
            vmem_limit=TPU7X_VMEM,
        )
        self.assertEqual(
            _as_tuple(_block_sizes(sliding_window=385, **kwargs)),
            (128, 512, 128, 512),
        )
        full = _as_tuple(_block_sizes(**kwargs))
        for window in (386, 4096):
            with self.subTest(window=window):
                self.assertEqual(
                    _as_tuple(_block_sizes(sliding_window=window, **kwargs)), full
                )

    def test_v6_keeps_default_blocks(self):
        """The short-window rule is gated on v7 until v5/v6 are measured."""
        kwargs = dict(
            num_q_heads=64,
            num_kv_heads=8,
            head_dim=64,
            kv_dtype=jnp.float8_e4m3fn,
            vmem_limit=TPU7X_VMEM,
            tpu_version=6,
        )
        self.assertEqual(
            _as_tuple(_block_sizes(sliding_window=128, **kwargs)),
            _as_tuple(_block_sizes(**kwargs)),
        )


def _decode_block_sizes(*, num_q_heads, num_kv_heads, head_dim, kv_dtype, vmem_limit):
    """Decode-case blocks for a 32k-context batch at page 128."""
    with mock.patch.object(rpa, "get_tpu_version", return_value=7):
        return rpa.get_default_block_sizes(
            jnp.bfloat16,
            kv_dtype,
            num_q_heads,
            num_kv_heads,
            head_dim,
            128,
            256,
            256,
            258,
            case=rpa.RpaCase.DECODE,
            vmem_limit_bytes=vmem_limit,
        )


class TestTpu7xDecodeBlocks(CustomTestCase):
    def test_qwen3_30b_tp8_decode_keeps_8192_kv_rows_per_block(self):
        """One KV head of 4 query heads per core with fp8 KV and the whole
        64 MiB as the limit: the decode KV block stays at 8,192 rows, where it
        settled with half the capacity as the limit. Measured on tpu7x at 4K
        context with 32 concurrent requests: 16,384 rows run 14% slower per
        token."""
        blocks = _decode_block_sizes(
            num_q_heads=4,
            num_kv_heads=1,
            head_dim=128,
            kv_dtype=jnp.float8_e4m3fn,
            vmem_limit=TPU7X_VMEM,
        )
        self.assertEqual((blocks["bq_sz"], blocks["bkv_sz"]), (1, 8192))


class TestTpu7xVerifyBlocks(CustomTestCase):
    def test_verify_window_over_budget_shrinks_kv_instead_of_spinning(self):
        """A decode-shaped verify window pins the query tile at its row count,
        so an estimate still over budget must keep halving the KV tile; the
        loop once retried the pinned query tile forever. GLM-5.3-Flash's MHA
        full attention per TP8 rank (8 heads of 256) verifying 8 tokens."""
        with mock.patch.object(rpa, "get_tpu_version", return_value=7):
            blocks = rpa.get_default_block_sizes(
                jnp.bfloat16,
                jnp.bfloat16,
                8,
                8,
                256,
                128,
                8,
                1,
                82,
                case=rpa.RpaCase.DECODE,
                vmem_limit_bytes=TPU7X_VMEM,
                decode_query_size=8,
            )
        self.assertEqual(blocks["bq_sz"], 8)
        est = rpa.get_vmem_estimate_bytes(
            8,
            1,
            256,
            8,
            blocks["bkv_sz"],
            jnp.bfloat16,
            jnp.bfloat16,
            bkv_csz=blocks["bkv_csz"],
        )
        self.assertTrue(
            est <= int(TPU7X_VMEM * 0.15) or blocks["bkv_sz"] == 128, blocks
        )


BF16, FP8, F32 = jnp.bfloat16, jnp.float8_e4m3fn, jnp.float32
# (tpu, vmem MiB, q, kv, q heads, kv heads, head_dim, page, max tokens, max seqs,
#  context, case, window, decode_query_size) -> (bq_sz, bkv_sz, bq_csz, bkv_csz)
_PINNED_DEFAULT_BLOCKS = {
    "muse_spark_pp8_bf16": (
        (7, 64, BF16, BF16, 128, 16, 64, 128, 16384, 64, 32768, "MIXED", None, 1),
        (64, 512, 64, 512),
    ),
    "muse_spark_pp8_fp8": (
        (7, 64, BF16, FP8, 128, 16, 64, 128, 16384, 64, 32768, "MIXED", None, 1),
        (64, 512, 64, 512),
    ),
    "muse_spark_pp8_prefill": (
        (7, 64, BF16, FP8, 128, 16, 64, 128, 8192, 64, 32768, "PREFILL", None, 1),
        (64, 512, 64, 512),
    ),
    "muse_spark_pp8_decode": (
        (7, 64, BF16, BF16, 128, 16, 64, 128, 256, 256, 32768, "DECODE", None, 1),
        (1, 512, 1, 512),
    ),
    "gpt_oss_tp8_mixed": (
        (7, 64, BF16, FP8, 8, 1, 64, 128, 16384, 64, 32768, "MIXED", None, 1),
        (256, 2048, 128, 512),
    ),
    "gpt_oss_tp8_mixed_window": (
        (7, 64, BF16, FP8, 8, 1, 64, 128, 16384, 64, 32768, "MIXED", 128, 1),
        (128, 512, 128, 128),
    ),
    "gpt_oss_tp8_decode": (
        (7, 64, BF16, FP8, 8, 1, 64, 128, 256, 256, 131072, "DECODE", None, 1),
        (1, 8192, 1, 8192),
    ),
    "gpt_oss_tp8_decode_window": (
        (7, 64, BF16, FP8, 8, 1, 64, 128, 256, 256, 131072, "DECODE", 128, 1),
        (1, 128, 1, 128),
    ),
    "gpt_oss_tp1_mixed": (
        (7, 64, BF16, BF16, 64, 8, 64, 128, 16384, 64, 32768, "MIXED", None, 1),
        (64, 2048, 64, 512),
    ),
    "qwen3_30b_tp1_mixed": (
        (7, 64, BF16, FP8, 32, 4, 128, 128, 16384, 64, 32768, "MIXED", None, 1),
        (128, 2048, 128, 512),
    ),
    "group6_fp8_mixed": (
        (7, 64, BF16, FP8, 6, 1, 128, 128, 16384, 64, 131072, "MIXED", None, 1),
        (256, 2048, 128, 512),
    ),
    "group6_fp8_mixed_window1024": (
        (7, 64, BF16, FP8, 6, 1, 128, 128, 16384, 64, 131072, "MIXED", 1024, 1),
        (256, 2048, 128, 512),
    ),
    "group6_fp8_decode": (
        (7, 64, BF16, FP8, 6, 1, 128, 128, 512, 64, 131072, "DECODE", None, 1),
        (1, 8192, 1, 8192),
    ),
    "group6_fp8_verify8": (
        (7, 64, BF16, FP8, 6, 1, 128, 128, 512, 64, 131072, "DECODE", None, 8),
        (8, 4096, 8, 4096),
    ),
    "group6_fp8_verify8_page512_1m": (
        (7, 64, BF16, FP8, 6, 1, 128, 512, 512, 64, 1048576, "DECODE", None, 8),
        (8, 4096, 8, 4096),
    ),
    "group6_fp8_decode_window1024": (
        (7, 64, BF16, FP8, 6, 1, 128, 512, 512, 64, 1048576, "DECODE", 1024, 1),
        (1, 1024, 1, 1024),
    ),
    "group6_2kv_fp8_prefill": (
        (7, 64, BF16, FP8, 12, 2, 128, 128, 8192, 64, 131072, "PREFILL", None, 1),
        (256, 2048, 128, 512),
    ),
    "group5_bf16_mixed": (
        (7, 64, BF16, BF16, 5, 1, 128, 128, 16384, 64, 32768, "MIXED", None, 1),
        (256, 2048, 128, 512),
    ),
    "group5_bf16_verify8": (
        (7, 64, BF16, BF16, 5, 1, 128, 128, 512, 64, 32768, "DECODE", None, 8),
        (8, 4096, 8, 4096),
    ),
    "glm_mha_tp8_verify8": (
        (7, 64, BF16, BF16, 8, 8, 256, 128, 8, 1, 10496, "DECODE", None, 8),
        (8, 256, 8, 256),
    ),
    "f32_query_mixed": (
        (7, 64, F32, F32, 8, 2, 128, 128, 4096, 64, 32768, "MIXED", None, 1),
        (512, 2048, 256, 512),
    ),
    "odd_context_decode_page16": (
        (7, 64, BF16, BF16, 4, 1, 128, 16, 256, 256, 720, "DECODE", None, 1),
        (1, 720, 1, 720),
    ),
    "v6_group6_mixed": (
        (6, 128, BF16, BF16, 6, 1, 128, 128, 16384, 64, 32768, "MIXED", None, 1),
        (128, 1024, 64, 512),
    ),
    "v6_gpt_oss_tp8_decode": (
        (6, 128, BF16, FP8, 8, 1, 64, 128, 256, 256, 131072, "DECODE", None, 1),
        (1, 16384, 1, 16384),
    ),
}


class TestPinnedDefaultBlocks(CustomTestCase):
    def test_default_blocks_are_pinned(self):
        """Default tiles of the shared path across dtypes, head groups (incl.
        non-power-of-2), windows and decode widths. A change to the scratch
        dtype, the VMEM estimate or a tile rule moves some of these; re-measure
        the models it moves before updating them."""
        for name, (shape, want) in _PINNED_DEFAULT_BLOCKS.items():
            tpu, vmem, q, kv, hq, hkv, hd, page, tokens, seqs, ctx, case, window, dq = (
                shape
            )
            with self.subTest(name):
                with mock.patch.object(rpa, "get_tpu_version", return_value=tpu):
                    blocks = rpa.get_default_block_sizes(
                        q,
                        kv,
                        hq,
                        hkv,
                        hd,
                        page,
                        tokens,
                        seqs,
                        ctx // page,
                        case=rpa.RpaCase[case],
                        vmem_limit_bytes=vmem * MIB,
                        sliding_window=window,
                        decode_query_size=dq,
                    )
                self.assertEqual(_as_tuple(blocks), want)


class TestRelBiasBlocks(CustomTestCase):
    def test_wide_compute_tile_rounds_to_bias_tiles(self):
        """The bias walks a compute tile in 512-key tiles, so a wider tile that
        is not a multiple of 512 shrinks to one, and the KV block to a multiple
        of it; tiles that already fit are kept."""
        cases = {
            (720, 720): (512, 512),
            (16000, 16000): (15872, 15872),
            (2160, 720): (2048, 512),
            (8192, 8192): (8192, 8192),
            (8192, 4096): (8192, 4096),
            (2048, 512): (2048, 512),
            (384, 384): (384, 384),
        }
        for (bkv_sz, bkv_csz), want in cases.items():
            with self.subTest(bkv_sz=bkv_sz, bkv_csz=bkv_csz):
                got = rel_block_sizes(bkv_sz, bkv_csz)
                self.assertEqual(got, want)
                rel_sub_tile(got[1])  # raises if the bias cannot tile it
                self.assertEqual(got[0] % got[1], 0)

    def test_log2e_matches_math_log2_e(self):
        import math

        self.assertAlmostEqual(rpa.LOG2E, math.log2(math.e), places=15)

    def test_custom_mask_single_subtile_does_not_grow_bq_under_f32_budget(self):
        """Custom-mask prefill shapes are dominated by the int32 mask double buffer,
        not f32 l/m/acc scratch, so single-subtile f32 headroom must not grow bq."""
        with mock.patch.object(rpa, "get_tpu_version", return_value=7):
            blocks = rpa.get_default_block_sizes(
                jnp.bfloat16,
                jnp.bfloat16,
                32,
                8,
                128,
                128,
                16384,
                64,
                32768 // 128 + 2,
                case=rpa.RpaCase.MIXED,
                vmem_limit_bytes=TPU7X_VMEM,
                use_custom_mask=True,
            )
        self.assertEqual((blocks["bq_sz"], blocks["bkv_sz"]), (32, 512))

    def test_hd256_fp8_prefill_keeps_bq_128_under_f32_budget(self):
        """Multi-subtile prefill shapes (bkv_sz > bkv_csz) receive the same capped
        f32 l/m/acc headroom so head_dim=256 fp8 KV does not halve bq_sz."""
        with mock.patch.object(rpa, "get_tpu_version", return_value=7):
            for case in (rpa.RpaCase.PREFILL, rpa.RpaCase.MIXED):
                with self.subTest(case=case):
                    blocks = rpa.get_default_block_sizes(
                        jnp.bfloat16,
                        jnp.float8_e4m3fn,
                        32,
                        4,
                        256,
                        128,
                        8192,
                        64,
                        64,
                        case=case,
                        vmem_limit_bytes=TPU7X_VMEM,
                    )
                    self.assertEqual(
                        (
                            blocks["bq_sz"],
                            blocks["bkv_sz"],
                            blocks["bq_csz"],
                            blocks["bkv_csz"],
                        ),
                        (128, 2048, 128, 512),
                    )


if __name__ == "__main__":
    unittest.main()
