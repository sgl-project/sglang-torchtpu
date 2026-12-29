"""Correctness tests for the vendored Pallas ragged-paged-attention v3 kernel.

The kernel and its pure-JAX ``ref_ragged_paged_attention`` reference both
live in ``sglang_tpu.attention.pallas.ragged_paged_attention_v3``.
These tests build small inputs in both formats (fused/packed for the
kernel, unpacked pages for the reference) and assert the outputs match
within bfloat16 tolerance.

Cases covered:

* decode-only, single sequence (q_len == 1)
* extend, single sequence (q_len > 1)
* decode-only batch with multiple sequences (exercises the per-seq
  page-indices offset math)
* extend with grouped-query attention (num_q_heads > num_kv_heads)
* decode with sliding-window masking
* decode with logit soft-cap
* mixed batch: one decode sequence + one extend sequence in the same
  call (exercises the MIXED case path with heterogeneous q_lens)
* bidirectional (``causal=0`` without ``custom_mask``) on the DECODE and
  MIXED ranges, with and without a sliding window

The tests require JAX on a TPU device and are skipped otherwise. They
do **not** depend on torch_tpu or the SGLang server runtime.
"""

from __future__ import annotations

import os
import sys
import unittest
from typing import Optional

import numpy as np

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=120, suite="stage-a-test-tpu-unit", chips=1)

# This is a standalone raw-JAX kernel test, not a TorchTPU runtime process.
# SGLang platform discovery selects CPU-only JAX for export, so select the
# physical backend before the first JAX import.
assert "jax" not in sys.modules
os.environ["JAX_PLATFORMS"] = "tpu"


def _has_jax_tpu() -> bool:
    try:
        import jax
    except Exception:
        return False
    try:
        return any("TPU" in d.device_kind for d in jax.devices())
    except Exception:
        return False


_SKIP_REASON = "Requires JAX with a TPU device"


@unittest.skipIf(not _has_jax_tpu(), _SKIP_REASON)
class TestRaggedPagedAttentionV3(unittest.TestCase):
    """Compare the Pallas kernel against the in-file reference impl."""

    NUM_Q_HEADS = 4
    NUM_KV_HEADS = 1
    HEAD_DIM = 128
    PAGE_SIZE = 16
    PAGES_PER_SEQ = 4
    # Per-seq pages are assigned contiguous absolute indices, so the table
    # has to be large enough for ``max_num_seqs * PAGES_PER_SEQ``. The
    # multi-seq tests use up to 3 sequences -> 12 pages; rounded up to 16.
    TOTAL_NUM_PAGES = 16
    TOLERANCE = 0.05

    def _build_inputs(
        self,
        seqs,
        *,
        seed: int = 0,
        use_numpy_rng: bool = False,
        pad_tokens: bool = True,
        num_q_heads: Optional[int] = None,
        num_kv_heads: Optional[int] = None,
        noncontiguous_pages: bool = False,
        kv_dtype=None,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
    ):
        """Build matching kernel/reference inputs for one or more sequences.

        ``seqs`` is a list of ``(kv_len, q_len)`` pairs whose ``kv_len``
        includes the new ``q_len`` tokens the kernel appends to the cache.
        Each sequence gets its own disjoint block of pages, and ``cu_kv_lens``
        follows the backend's rectangular ``i * PAGES_PER_SEQ * PAGE_SIZE``
        convention rather than the actual KV lengths.
        """
        import jax
        import jax.numpy as jnp

        from sglang_tpu.attention.pallas.util import get_dtype_packing

        num_q_heads = num_q_heads if num_q_heads is not None else self.NUM_Q_HEADS
        num_kv_heads = num_kv_heads if num_kv_heads is not None else self.NUM_KV_HEADS
        assert num_q_heads % num_kv_heads == 0, (
            "num_q_heads must be a multiple of num_kv_heads for GQA tests"
        )

        for kv_len, q_len in seqs:
            assert kv_len >= q_len, "kv_len must include the new q_len tokens"
            assert kv_len <= self.PAGES_PER_SEQ * self.PAGE_SIZE, (
                f"kv_len={kv_len} exceeds per-seq capacity "
                f"({self.PAGES_PER_SEQ * self.PAGE_SIZE})"
            )
        num_seqs = len(seqs)
        assert num_seqs * self.PAGES_PER_SEQ <= self.TOTAL_NUM_PAGES, (
            "too many sequences for the configured page table"
        )

        dtype = jnp.bfloat16
        # KV storage dtype: bf16 by default, or fp8 (e4m3 / e5m2) to exercise
        # the quantized-cache path. Q always stays bf16 — only K/V are
        # quantized, matching the backend (q_scale is left unset).
        kv_dtype = kv_dtype if kv_dtype is not None else dtype
        is_fp8 = kv_dtype in (jnp.float8_e4m3fn, jnp.float8_e5m2)
        total_q_tokens = sum(q for _, q in seqs)
        max_num_tokens = total_q_tokens
        if pad_tokens:
            max_num_tokens = max(8, ((total_q_tokens + 7) // 8) * 8)

        def _maybe_quant(t, scale):
            """Quantize bf16 -> kv_dtype if fp8, else pass through.

            Mirrors the backend's ``_quantize_kv_to_fp8`` (divide by the
            per-tensor scale, clamp to the fp8 range, cast). Both the kernel
            and the reference then consume these *same* fp8 values, so the
            quantization error is common-mode; the kernel's internal dequant
            (``*= k_scale`` / ``*= v_scale``) is what's actually under test.
            """
            if not is_fp8:
                return t
            finfo = jnp.finfo(kv_dtype)
            s = t.astype(jnp.float32) / (scale if scale is not None else 1.0)
            s = jnp.clip(s, float(finfo.min), float(finfo.max))
            return s.astype(kv_dtype)

        if use_numpy_rng:
            rng = np.random.default_rng(seed)

            def normal(shape):
                return jnp.asarray(rng.standard_normal(shape), dtype)

        else:
            keys = iter(jax.random.split(jax.random.PRNGKey(seed), 5))

            def normal(shape):
                return jax.random.normal(next(keys), shape, dtype=dtype)

        q = normal((max_num_tokens, num_q_heads, self.HEAD_DIM))
        kv_shape = (max_num_tokens, num_kv_heads, self.HEAD_DIM)
        new_k = _maybe_quant(normal(kv_shape), k_scale)
        new_v = _maybe_quant(normal(kv_shape), v_scale)

        # Unpacked KV pages for the reference. The kernel will write its new
        # K / V into the cache itself; we pre-populate the reference's pages
        # at the same slots so both impls attend over the same KV state.
        page_shape = (self.TOTAL_NUM_PAGES, self.PAGE_SIZE, num_kv_heads, self.HEAD_DIM)
        k_pages = _maybe_quant(normal(page_shape), k_scale)
        v_pages = _maybe_quant(normal(page_shape), v_scale)

        # 2D ref page table [num_seqs, pages_per_seq] with disjoint, contiguous
        # absolute pages per seq.
        page_indices_2d = np.arange(
            num_seqs * self.PAGES_PER_SEQ, dtype=np.int32
        ).reshape(num_seqs, self.PAGES_PER_SEQ)
        if noncontiguous_pages:
            # A bijection on the page table: logical neighbours land on
            # scattered physical pages.
            page_indices_2d = (page_indices_2d * 5 + 3) % self.TOTAL_NUM_PAGES

        ref_kpages = k_pages
        ref_vpages = v_pages
        q_offset = 0
        for seq_idx, (kv_len, q_len) in enumerate(seqs):
            prefix_len = kv_len - q_len
            for tok in range(q_len):
                abs_pos = prefix_len + tok
                rel_page = abs_pos // self.PAGE_SIZE
                slot = abs_pos % self.PAGE_SIZE
                abs_page = int(page_indices_2d[seq_idx, rel_page])
                ref_kpages = ref_kpages.at[abs_page, slot].set(new_k[q_offset + tok])
                ref_vpages = ref_vpages.at[abs_page, slot].set(new_v[q_offset + tok])
            q_offset += q_len

        # Fused/packed KV cache for the kernel, built from the *pre-write*
        # pages so the kernel must perform the writes itself. The kernel's
        # ``merge_kv`` lays out heads as interleaved [K0, V0, K1, V1, ...]
        # (not [K0, K1, ..., V0, V1, ...]), so build the same order here —
        # otherwise GQA cases with num_kv_heads > 1 silently mis-feed the
        # kernel even though they'd accidentally match for num_kv_heads == 1.
        kv_packing = get_dtype_packing(kv_dtype)
        kv_interleaved = jnp.stack([k_pages, v_pages], axis=3).reshape(
            self.TOTAL_NUM_PAGES,
            self.PAGE_SIZE,
            num_kv_heads * 2,
            self.HEAD_DIM,
        )
        kv_fused = kv_interleaved.reshape(
            self.TOTAL_NUM_PAGES,
            self.PAGE_SIZE,
            (num_kv_heads * 2) // kv_packing,
            kv_packing,
            self.HEAD_DIM,
        )

        kv_lens = jnp.asarray([kv_len for kv_len, _ in seqs], dtype=jnp.int32)
        cu_q_lens = jnp.asarray(
            [0] + list(np.cumsum([q for _, q in seqs], dtype=np.int32)),
            dtype=jnp.int32,
        )
        # Rectangular cu_kv_lens layout — the kernel reads cu_kv_lens[i] only
        # as a page-indices offset (start_kv_page_idx = cdiv(cu_kv_lens[i],
        # page_size)). Per the backend convention this is i * pages_per_seq *
        # page_size, regardless of each seq's actual KV length.
        cu_kv_lens = jnp.asarray(
            [i * self.PAGES_PER_SEQ * self.PAGE_SIZE for i in range(num_seqs + 1)],
            dtype=jnp.int32,
        )
        page_indices_flat = jnp.asarray(page_indices_2d.reshape(-1), dtype=jnp.int32)
        ref_page_indices = jnp.asarray(page_indices_2d, dtype=jnp.int32)

        return {
            "q": q,
            "new_k": new_k,
            "new_v": new_v,
            "kv_fused": kv_fused,
            "ref_kpages": ref_kpages,
            "ref_vpages": ref_vpages,
            "kv_lens": kv_lens,
            "page_indices_flat": page_indices_flat,
            "ref_page_indices": ref_page_indices,
            "cu_q_lens": cu_q_lens,
            "cu_kv_lens": cu_kv_lens,
            "max_num_tokens": max_num_tokens,
            "total_q_tokens": total_q_tokens,
            "num_seqs": num_seqs,
            "num_q_heads": num_q_heads,
            "num_kv_heads": num_kv_heads,
            "k_scale": k_scale,
            "v_scale": v_scale,
        }

    def _run_and_compare(
        self,
        inputs,
        *,
        distribution,
        tolerance=None,
        check_live_cache=False,
        sm_scale=None,
        **kernel_kwargs,
    ):
        """Run kernel + reference with matching kwargs and assert close.

        ``check_live_cache`` also asserts every live K/V slot after the call.
        """
        import jax.numpy as jnp

        from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import (
            ragged_paged_attention,
            ref_ragged_paged_attention,
        )

        if sm_scale is None:
            sm_scale = 1.0 / float(np.sqrt(self.HEAD_DIM))
        # ``ref_ragged_paged_attention`` accepts a subset of the kernel
        # kwargs; forward only those it understands.
        ref_kwargs = {
            k: v
            for k, v in kernel_kwargs.items()
            if k
            in (
                "causal",
                "sliding_window",
                "sliding_window_from_block",
                "soft_cap",
                "xai_temperature_len",
            )
        }
        # fp8 KV cache: feed the same per-tensor scales to both impls so each
        # dequantizes the (identical) fp8 K/V the same way. ``None`` for the
        # bf16 path leaves the kernel's scale logic disabled.
        scale_kwargs = {}
        if inputs.get("k_scale") is not None:
            scale_kwargs["k_scale"] = inputs["k_scale"]
        if inputs.get("v_scale") is not None:
            scale_kwargs["v_scale"] = inputs["v_scale"]

        ref_out = ref_ragged_paged_attention(
            inputs["q"][: inputs["total_q_tokens"]],
            inputs["ref_kpages"],
            inputs["ref_vpages"],
            inputs["kv_lens"],
            inputs["ref_page_indices"],
            inputs["cu_q_lens"],
            jnp.array([inputs["num_seqs"]], dtype=jnp.int32),
            sm_scale=sm_scale,
            **ref_kwargs,
            **scale_kwargs,
        )

        kernel_out, updated_cache = ragged_paged_attention(
            inputs["q"],
            inputs["new_k"],
            inputs["new_v"],
            inputs["kv_fused"],
            inputs["kv_lens"],
            inputs["page_indices_flat"],
            inputs["cu_q_lens"],
            inputs["cu_kv_lens"],
            jnp.asarray(distribution, dtype=jnp.int32),
            None,  # custom_mask
            None,  # attention_sink
            sm_scale=sm_scale,
            **kernel_kwargs,
            **scale_kwargs,
        )
        if check_live_cache or "decode_query_size" in kernel_kwargs:
            self._assert_live_cache_matches_reference(inputs, updated_cache)
        kernel_out = kernel_out[: inputs["total_q_tokens"]]

        diff = jnp.abs(
            ref_out.astype(jnp.float32) - kernel_out.astype(jnp.float32)
        ).max()
        # bf16 has ~3 decimal digits of precision; outputs are O(1).
        tol = tolerance if tolerance is not None else self.TOLERANCE
        self.assertLess(
            float(diff), tol, f"max abs diff {float(diff)} >= tolerance {tol}"
        )

        return kernel_out, ref_out

    def _assert_live_cache_matches_reference(self, inputs, updated_cache):
        """Every live K/V slot equals the reference's post-write pages."""
        cache = (
            np.asarray(updated_cache)
            .reshape(
                self.TOTAL_NUM_PAGES,
                self.PAGE_SIZE,
                inputs["num_kv_heads"],
                2,
                self.HEAD_DIM,
            )
            .astype(np.float32)
        )
        # Copy the reference once rather than synchronizing per live token.
        indices = np.asarray(inputs["ref_page_indices"])
        keys = np.asarray(inputs["ref_kpages"], dtype=np.float32)
        values = np.asarray(inputs["ref_vpages"], dtype=np.float32)
        for row, length in enumerate(np.asarray(inputs["kv_lens"])):
            page, slot = divmod(np.arange(length), self.PAGE_SIZE)
            page = indices[row, page]
            np.testing.assert_array_equal(cache[page, slot, :, 0], keys[page, slot])
            np.testing.assert_array_equal(cache[page, slot, :, 1], values[page, slot])

    # ------------------------------------------------------------------ #
    # Fixed-width verification on the DECODE range (decode_query_size > 1).
    # ------------------------------------------------------------------ #

    def test_decode_query_size_matches_reference(self):
        """Wide decode rows are causal, cross pages, and keep live KV."""
        import jax.numpy as jnp

        for width in (1, 3, 4, 5):
            for kv_dtype in (jnp.bfloat16, jnp.float8_e4m3fn):
                with self.subTest(width=width, kv_dtype=kv_dtype):
                    # Row 1's new tokens straddle a page boundary.
                    inputs = self._build_inputs(
                        [(16 + width, width), (31 + width, width)],
                        num_kv_heads=2,
                        noncontiguous_pages=True,
                        kv_dtype=kv_dtype,
                        k_scale=0.5,
                        v_scale=0.25,
                    )
                    self._run_and_compare(
                        inputs, distribution=(2, 2, 2), decode_query_size=width
                    )

    def test_decode_query_size_partial_compute_tile(self):
        """Width three does not divide the two-row compute tile, so the tile
        snaps to the whole width; the context spans two KV tiles."""
        inputs = self._build_inputs([(37, 3)], noncontiguous_pages=True)
        self._run_and_compare(
            inputs,
            distribution=(1, 1, 1),
            decode_query_size=3,
            d_block_sizes=(4, 32, 2, 16),
        )

    def test_decode_query_size_nonuniform_falls_back(self):
        """Rows that do not match the static width are still processed."""
        inputs = self._build_inputs([(19, 3), (37, 5)], noncontiguous_pages=True)
        self._run_and_compare(inputs, distribution=(2, 2, 2), decode_query_size=4)

    def test_decode_query_size_features_and_causality(self):
        """The decode route keeps masks, sinks, live cache, and inactive rows."""
        import jax.numpy as jnp

        from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import (
            ragged_paged_attention,
        )

        inputs = self._build_inputs([(19, 4), (36, 4)], noncontiguous_pages=True)
        # Extra metadata row is inactive; its width must not disable the
        # static route or cause its pages to be written.
        kv_lens = jnp.append(inputs["kv_lens"], 0).astype(jnp.int32)
        cu_q = jnp.append(inputs["cu_q_lens"], 8).astype(jnp.int32)
        cu_kv = jnp.append(inputs["cu_kv_lens"], 192).astype(jnp.int32)
        pages = jnp.concatenate([inputs["page_indices_flat"], jnp.arange(4)])

        def run(width, distribution, new_v, **kwargs):
            return ragged_paged_attention(
                inputs["q"].copy(),
                inputs["new_k"].copy(),
                new_v.copy(),
                inputs["kv_fused"].copy(),
                kv_lens,
                pages,
                cu_q,
                cu_kv,
                jnp.array(distribution, jnp.int32),
                None,
                kwargs.pop("attention_sink", None),
                sm_scale=1.0 / np.sqrt(self.HEAD_DIM),
                decode_query_size=width,
                **kwargs,
            )

        for features in (
            {},
            {"sliding_window": 7},
            {"soft_cap": 2.0},
            {"attention_sink": jnp.zeros((self.NUM_Q_HEADS,), jnp.float32)},
        ):
            with self.subTest(features=tuple(features)):
                dynamic, dynamic_cache = run(1, (0, 2, 2), inputs["new_v"], **features)
                static, static_cache = run(4, (2, 2, 2), inputs["new_v"], **features)
                np.testing.assert_allclose(
                    static[:8], dynamic[:8], atol=0.05, rtol=0.05
                )
                # Compare live cache prefixes; complete-page tail writes may
                # contain intentionally unspecified values.
                cache = np.asarray(static_cache).reshape(16, 16, 2, 128)
                baseline = np.asarray(dynamic_cache).reshape(16, 16, 2, 128)
                live_pages = set()
                for row, length in enumerate((19, 36)):
                    for token in range(length):
                        page = int(inputs["ref_page_indices"][row, token // 16])
                        live_pages.add(page)
                        np.testing.assert_array_equal(
                            cache[page, token % 16], baseline[page, token % 16]
                        )
                original = np.asarray(inputs["kv_fused"]).reshape(16, 16, 2, 128)
                for page in set(range(16)) - live_pages:
                    np.testing.assert_array_equal(cache[page], original[page])
                # Causal: a later proposal token must not reach earlier rows.
                changed, _ = run(
                    4, (2, 2, 2), inputs["new_v"].at[3].set(100), **features
                )
                np.testing.assert_array_equal(changed[:3], static[:3])

    # ------------------------------------------------------------------ #
    # Bidirectional attention (causal=0 without a custom mask).
    # ------------------------------------------------------------------ #

    def test_bidirectional_decode_query_size_matches_reference(self):
        """Every row of a fixed-width block sees the whole block."""
        import jax.numpy as jnp

        for width in (1, 4, 8, 16):
            for kv_dtype in (jnp.bfloat16, jnp.float8_e4m3fn):
                with self.subTest(width=width, kv_dtype=kv_dtype):
                    inputs = self._build_inputs(
                        [(16 + width, width), (31 + width, width)],
                        num_kv_heads=2,
                        noncontiguous_pages=True,
                        kv_dtype=kv_dtype,
                        k_scale=0.5,
                        v_scale=0.25,
                    )
                    self._run_and_compare(
                        inputs,
                        distribution=(2, 2, 2),
                        causal=0,
                        decode_query_size=width,
                    )

    def test_bidirectional_sliding_window(self):
        """The window drops old keys but never future block keys."""
        for window in (5, 20):
            with self.subTest(window=window):
                inputs = self._build_inputs(
                    [(24, 8), (47, 8)], noncontiguous_pages=True
                )
                self._run_and_compare(
                    inputs,
                    distribution=(2, 2, 2),
                    causal=0,
                    decode_query_size=8,
                    sliding_window=window,
                )

    def test_bidirectional_window_from_block(self):
        """Every row of a block keeps the first row's window, on both sides of a
        page boundary and when the block spans several query tiles."""
        page = self.PAGE_SIZE
        for width in (4, 5):
            for prefix in (page + 3, 2 * page - 1, 2 * page, 2 * page + 1):
                for window in (page, page + 1, 2 * page + 1):
                    with self.subTest(width=width, prefix=prefix, window=window):
                        for distribution, blocks in (
                            ((2, 2, 2), {}),
                            ((0, 0, 2), {}),
                            ((0, 0, 2), {"m_block_sizes": (2, page, 2, page)}),
                        ):
                            # The kernel donates its inputs: build them per call.
                            inputs = self._build_inputs(
                                [
                                    (prefix + width, width),
                                    (prefix + page + width, width),
                                ],
                                noncontiguous_pages=True,
                            )
                            self._run_and_compare(
                                inputs,
                                distribution=distribution,
                                causal=0,
                                decode_query_size=width,
                                sliding_window=window,
                                sliding_window_from_block=True,
                                **blocks,
                            )

    def test_bidirectional_window_from_block_2048(self):
        """A 2048-token context at the default block sizes, just past its length."""
        self.PAGES_PER_SEQ = 2304 // self.PAGE_SIZE
        self.TOTAL_NUM_PAGES = 3 * self.PAGES_PER_SEQ
        for width in (4, 5):
            for prefix in (2047, 2048, 2053, 2200):
                with self.subTest(width=width, prefix=prefix):
                    inputs = self._build_inputs(
                        [(prefix + width, width), (100 + width, width)],
                        noncontiguous_pages=True,
                    )
                    self._run_and_compare(
                        inputs,
                        distribution=(2, 2, 2),
                        causal=0,
                        decode_query_size=width,
                        sliding_window=2049,
                        sliding_window_from_block=True,
                    )

    def test_bidirectional_mixed_range(self):
        """Ragged rows fall back to MIXED and stay bidirectional."""
        inputs = self._build_inputs([(19, 3), (37, 8)], noncontiguous_pages=True)
        self._run_and_compare(
            inputs, distribution=(2, 2, 2), causal=0, decode_query_size=8
        )
        inputs = self._build_inputs([(33, 8)])
        self._run_and_compare(inputs, distribution=(0, 0, 1), causal=0)

    def test_bidirectional_matches_all_ones_custom_mask(self):
        """No-mask bidirectional equals the custom-mask path with all ones,
        and differs from causal on the earlier rows of the block."""
        import jax.numpy as jnp

        from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import (
            ragged_paged_attention,
        )

        seqs = [(24, 8), (47, 8)]
        inputs = self._build_inputs(seqs, noncontiguous_pages=True)

        def run(causal, custom_mask=None):
            out, _ = ragged_paged_attention(
                inputs["q"].copy(),
                inputs["new_k"].copy(),
                inputs["new_v"].copy(),
                inputs["kv_fused"].copy(),
                inputs["kv_lens"],
                inputs["page_indices_flat"],
                inputs["cu_q_lens"],
                inputs["cu_kv_lens"],
                jnp.array((2, 2, 2), jnp.int32),
                custom_mask,
                None,
                causal=causal,
                sm_scale=1.0 / np.sqrt(self.HEAD_DIM),
                decode_query_size=8,
            )
            return np.asarray(out[:16]).astype(np.float32)

        ones = jnp.ones((sum(q * kv for kv, q in seqs) + 1,), jnp.int32)
        bidirectional = run(0)
        np.testing.assert_allclose(bidirectional, run(0, ones), atol=0.05, rtol=0.05)
        causal = run(1)
        # The last row of each block already sees the whole block.
        np.testing.assert_allclose(
            bidirectional[[7, 15]], causal[[7, 15]], atol=0.05, rtol=0.05
        )
        self.assertGreater(np.abs(bidirectional[0] - causal[0]).max(), 0.1)

    def test_custom_mask_requires_noncausal(self):
        import jax.numpy as jnp

        from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import (
            ragged_paged_attention,
        )

        inputs = self._build_inputs([(24, 8)])
        with self.assertRaisesRegex(ValueError, "custom_mask requires causal=0"):
            ragged_paged_attention(
                inputs["q"],
                inputs["new_k"],
                inputs["new_v"],
                inputs["kv_fused"],
                inputs["kv_lens"],
                inputs["page_indices_flat"],
                inputs["cu_q_lens"],
                inputs["cu_kv_lens"],
                jnp.array((1, 1, 1), jnp.int32),
                jnp.ones((24 * 8 + 1,), jnp.int32),
                None,
                causal=1,
            )

    # ------------------------------------------------------------------ #
    # Sliding-window compute-chunk skip.
    #
    # Explicit MIXED block sizes put several bkv_csz chunks in each KV block
    # and use a window much shorter than a block, so chunks left of the window
    # are skipped. The skip must not change any output value: compare with
    # the private _sliding_window_chunk_skip=False exactly, and with the
    # reference.
    # ------------------------------------------------------------------ #

    def _check_sliding_window_chunk_skip(self, seqs, *, sliding_window, blocks):
        import jax.numpy as jnp

        from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import (
            ragged_paged_attention,
            ref_ragged_paged_attention,
        )

        num_q_heads, num_kv_heads = 8, 2
        self.PAGES_PER_SEQ = max(kv for kv, _ in seqs) // self.PAGE_SIZE + 1
        self.TOTAL_NUM_PAGES = len(seqs) * self.PAGES_PER_SEQ
        inputs = self._build_inputs(
            seqs,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            noncontiguous_pages=True,
        )
        total = inputs["total_q_tokens"]
        sm_scale = 1.0 / float(np.sqrt(self.HEAD_DIM))
        for sinks in (None, jnp.linspace(-2.0, 2.0, num_q_heads, dtype=jnp.float32)):
            with self.subTest(sinks=sinks is not None):
                ref = ref_ragged_paged_attention(
                    inputs["q"][:total],
                    inputs["ref_kpages"],
                    inputs["ref_vpages"],
                    inputs["kv_lens"],
                    inputs["ref_page_indices"],
                    inputs["cu_q_lens"],
                    jnp.array([inputs["num_seqs"]], dtype=jnp.int32),
                    sm_scale=sm_scale,
                    sliding_window=sliding_window,
                    attention_sink=sinks,
                )
                outs = {}
                for skip in (True, False):
                    out, cache = ragged_paged_attention(
                        inputs["q"].copy(),
                        inputs["new_k"].copy(),
                        inputs["new_v"].copy(),
                        inputs["kv_fused"].copy(),
                        inputs["kv_lens"],
                        inputs["page_indices_flat"],
                        inputs["cu_q_lens"],
                        inputs["cu_kv_lens"],
                        # Extend rows on the MIXED range, as the backend runs them.
                        jnp.array([0, 0, inputs["num_seqs"]], jnp.int32),
                        None,
                        sinks,
                        sm_scale=sm_scale,
                        sliding_window=sliding_window,
                        m_block_sizes=blocks,
                        _sliding_window_chunk_skip=skip,
                    )
                    outs[skip] = (
                        np.asarray(out[:total]).astype(np.float32),
                        np.asarray(cache).astype(np.float32),
                    )
                np.testing.assert_array_equal(outs[True][0], outs[False][0])
                # The skip is compute-only, so the cache writes are identical.
                # The writes themselves are checked against the reference by
                # the test_extend_sliding_window_writes_all_new_kv* tests.
                np.testing.assert_array_equal(outs[True][1], outs[False][1])
                diff = float(
                    np.abs(outs[True][0] - np.asarray(ref).astype(np.float32)).max()
                )
                self.assertLess(diff, self.TOLERANCE)

    def test_sliding_window_chunk_skip_prefill(self):
        """One sequence from position 0; four 32-key chunks per 128-key block."""
        self._check_sliding_window_chunk_skip(
            [(256, 256)], sliding_window=40, blocks=(32, 128, 32, 32)
        )

    def test_sliding_window_chunk_skip_prefix_and_multi_seq(self):
        """A cached prefix and a second sequence shift the window per row."""
        self._check_sliding_window_chunk_skip(
            [(320, 192), (200, 200)], sliding_window=48, blocks=(32, 128, 32, 32)
        )

    def test_sliding_window_chunk_skip_query_sub_blocks(self):
        """bq_csz < bq_sz: the skip is decided by the block's first row."""
        self._check_sliding_window_chunk_skip(
            [(256, 256)], sliding_window=33, blocks=(64, 128, 32, 32)
        )

    # ------------------------------------------------------------------ #
    # Original two cases — kept (single seq), now via the multi-seq helper.
    # ------------------------------------------------------------------ #

    def test_decode_single_seq(self):
        """q_len = 1, distribution = (1, 1, 1) -> DECODE-only path."""
        inputs = self._build_inputs([(17, 1)])
        self._run_and_compare(inputs, distribution=(1, 1, 1))

    def test_extend_single_seq(self):
        """q_len > 1, distribution = (0, 0, 1) -> MIXED path."""
        inputs = self._build_inputs([(33, 8)])
        self._run_and_compare(inputs, distribution=(0, 0, 1))

    def test_extend_across_int16_boundary(self):
        """Causal spans remain valid at absolute positions >= 32,768."""
        kv_len = 32_772
        self.PAGES_PER_SEQ = (kv_len + self.PAGE_SIZE - 1) // self.PAGE_SIZE
        self.TOTAL_NUM_PAGES = self.PAGES_PER_SEQ
        inputs = self._build_inputs([(kv_len, 8)])
        self._run_and_compare(inputs, distribution=(0, 0, 1))

    def test_extend_128k_context(self):
        """Causal attention remains correct across repeated int16 wraps."""
        kv_len = 128 * 1024
        self.PAGES_PER_SEQ = (kv_len + self.PAGE_SIZE - 1) // self.PAGE_SIZE
        self.TOTAL_NUM_PAGES = self.PAGES_PER_SEQ
        inputs = self._build_inputs([(kv_len, 8)])
        self._run_and_compare(inputs, distribution=(0, 0, 1))

    # ------------------------------------------------------------------ #
    # Additional cases.
    # ------------------------------------------------------------------ #

    def test_decode_multi_seq(self):
        """3 decode seqs with different kv_lens -> exercises per-seq page
        offset math and the DECODE-path tile loop across multiple
        sequences in one call."""
        inputs = self._build_inputs([(17, 1), (33, 1), (49, 1)])
        # All 3 sequences are decode-only.
        self._run_and_compare(inputs, distribution=(3, 3, 3))

    def test_decode_cached_page_boundaries(self):
        # Empty, partial, and full cached pages, then a cache-only block
        # followed by a partial page and the new token.
        inputs = self._build_inputs(
            [(1, 1), (10, 1), (17, 1), (38, 1)], noncontiguous_pages=True
        )
        self._run_and_compare(
            inputs,
            distribution=(4, 4, 4),
            d_block_sizes=(1, 32, 1, 16),
            check_live_cache=True,
        )

    def test_decode_partial_and_multi_page_block(self):
        # The four rows fetch 0, 1, 1 and 3 cached pages. The third row
        # appends at the start of a new page.
        self.PAGE_SIZE = 128
        inputs = self._build_inputs(
            [(1, 1), (64, 1), (129, 1), (300, 1)],
            seed=42,
            use_numpy_rng=True,
            pad_tokens=False,
            num_q_heads=8,
        )
        out, ref = self._run_and_compare(
            inputs,
            distribution=(4, 4, 4),
            sm_scale=0.125,
            d_block_sizes=(1, 512, 1, 512),
            vmem_limit_bytes=64 * 1024 * 1024,
            check_live_cache=True,
        )
        np.testing.assert_allclose(
            np.asarray(out, dtype=np.float32),
            np.asarray(ref, dtype=np.float32),
            rtol=2e-2,
            atol=2e-2,
        )

    def test_extend_gqa(self):
        """GQA: num_q_heads=8, num_kv_heads=2 (group=4). Verifies the
        kernel's Q-heads-per-KV-head replication matches the reference's
        ``jnp.repeat(..., num_query_per_kv, axis=1)`` path."""
        inputs = self._build_inputs([(33, 8)], num_q_heads=8, num_kv_heads=2)
        self._run_and_compare(inputs, distribution=(0, 0, 1))

    def test_decode_sliding_window(self):
        """Sliding window of 8 over a kv_len of 33 -> only the last 8
        prefix tokens (plus the new decode token) are attended to.
        Hits the sliding-window precise-skipping path in the kernel."""
        inputs = self._build_inputs([(33, 1)])
        self._run_and_compare(inputs, distribution=(1, 1, 1), sliding_window=8)

    def test_extend_sliding_window_span_addition_overflow(self):
        """Sliding-window masking stays correct past the int16 limit."""
        kv_len = 32_752
        self.PAGES_PER_SEQ = (kv_len + self.PAGE_SIZE - 1) // self.PAGE_SIZE
        self.TOTAL_NUM_PAGES = self.PAGES_PER_SEQ
        inputs = self._build_inputs([(kv_len, 8)])
        self._run_and_compare(inputs, distribution=(0, 0, 1), sliding_window=32)

    # Each query block's KV loop starts at its window, so the last query block
    # of a long sliding-window prefill never visits the first KV blocks. Their
    # new tokens must still reach the cache: a later prefix-cache hit inside
    # this prompt reads the window before the hit from there.

    def test_extend_sliding_window_writes_all_new_kv(self):
        """The last query block's window starts one 128-key block in."""
        self.PAGES_PER_SEQ = 17
        self.TOTAL_NUM_PAGES = 17
        inputs = self._build_inputs(
            [(256, 256)], num_q_heads=8, num_kv_heads=2, noncontiguous_pages=True
        )
        self._run_and_compare(
            inputs,
            distribution=(0, 0, 1),
            sliding_window=40,
            m_block_sizes=(32, 128, 32, 32),
            check_live_cache=True,
        )

    def test_extend_sliding_window_writes_all_new_kv_prefix_multi_seq(self):
        """A cached prefix and a second sequence, several blocks per window."""
        self.PAGES_PER_SEQ = 21
        self.TOTAL_NUM_PAGES = 42
        inputs = self._build_inputs(
            [(320, 192), (200, 200)],
            num_q_heads=8,
            num_kv_heads=2,
            noncontiguous_pages=True,
        )
        self._run_and_compare(
            inputs,
            distribution=(0, 0, 2),
            sliding_window=48,
            m_block_sizes=(32, 64, 32, 32),
            check_live_cache=True,
        )

    def test_decode_soft_cap(self):
        """soft_cap rescales logits with tanh before softmax. Verifies the
        kernel's logit-cap path matches the reference's
        ``soft_cap * jnp.tanh(attn / soft_cap)``."""
        inputs = self._build_inputs([(33, 1)])
        self._run_and_compare(inputs, distribution=(1, 1, 1), soft_cap=30.0)

    def test_mixed_decode_and_extend(self):
        """One decode seq (q=1) + one extend seq (q=8) in the same batch.
        Both seqs end up on the MIXED path (chunk_prefill_size is None,
        which remaps PREFILL -> MIXED), so distribution=(1, 1, 2):
        index 0 is decode, index 1 is mixed."""
        inputs = self._build_inputs([(17, 1), (33, 8)])
        self._run_and_compare(inputs, distribution=(1, 1, 2))

    # ------------------------------------------------------------------ #
    # Per-sequence page_indices clamp.
    # ------------------------------------------------------------------ #

    def test_kv_block_past_last_page(self):
        """KV blocks that run past a row's last page, and past the table end
        for the last row, still match the reference and keep the live cache."""
        self.PAGES_PER_SEQ = 3
        inputs = self._build_inputs(
            [(48, 8), (40, 1), (48, 1)], noncontiguous_pages=True
        )
        self._run_and_compare(
            inputs,
            distribution=(0, 0, 3),
            m_block_sizes=(8, 32, 8, 16),
            check_live_cache=True,
        )

    def test_kv_len_overrun_stays_in_own_pages(self):
        """A row whose kv_len overruns its page_indices slots must not read or
        write the next row's pages (issue #2656)."""
        import jax.numpy as jnp

        from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import (
            ragged_paged_attention,
            ref_ragged_paged_attention,
        )

        self.PAGES_PER_SEQ = 2
        self.TOTAL_NUM_PAGES = 4
        # Valid layout: row 0 owns pages [0, 1], row 1 owns pages [2, 3].
        inputs = self._build_inputs([(24, 4), (24, 4)])
        # Row 0 keeps kv_len 24 (2 pages) but gets only slot 0 (page 0);
        # slots 1-2 are row 1's pages 2-3, slot 3 is unused padding.
        page_indices = jnp.asarray([0, 2, 3, 1], dtype=jnp.int32)
        cu_kv_lens = jnp.asarray([0, 1, 3], dtype=jnp.int32) * self.PAGE_SIZE
        row1_pages = [2, 3]
        sm_scale = 1.0 / float(np.sqrt(self.HEAD_DIM))

        def run(kv_fused):
            return ragged_paged_attention(
                inputs["q"].copy(),
                inputs["new_k"].copy(),
                inputs["new_v"].copy(),
                kv_fused.copy(),
                inputs["kv_lens"],
                page_indices,
                inputs["cu_q_lens"],
                cu_kv_lens,
                jnp.asarray((0, 0, 2), dtype=jnp.int32),
                None,  # custom_mask
                None,  # attention_sink
                sm_scale=sm_scale,
            )

        out, cache = run(inputs["kv_fused"])

        # Write path: row 1's pages hold only their old KV plus row 1's own
        # new tokens.
        cache = np.asarray(cache).reshape(
            self.TOTAL_NUM_PAGES, self.PAGE_SIZE, inputs["num_kv_heads"], 2, -1
        )
        for page in row1_pages:
            for kv, ref_pages in ((0, "ref_kpages"), (1, "ref_vpages")):
                np.testing.assert_array_equal(
                    cache[page, :, :, kv].astype(np.float32),
                    np.asarray(inputs[ref_pages][page]).astype(np.float32),
                )

        # Row 1's output matches the reference on its own pages.
        ref_out = ref_ragged_paged_attention(
            inputs["q"][4:8],
            inputs["ref_kpages"],
            inputs["ref_vpages"],
            inputs["kv_lens"][1:],
            jnp.asarray([row1_pages], dtype=jnp.int32),
            jnp.asarray([0, 4], dtype=jnp.int32),
            jnp.asarray([1], dtype=jnp.int32),
            sm_scale=sm_scale,
        )
        diff = jnp.abs(ref_out.astype(jnp.float32) - out[4:8].astype(jnp.float32)).max()
        self.assertLess(float(diff), self.TOLERANCE)

        # Read path: row 0's output does not depend on row 1's pages.
        kv_fused = inputs["kv_fused"]
        perturbed = kv_fused.at[jnp.asarray(row1_pages)].set(
            kv_fused[jnp.asarray(row1_pages)] * -2 + 1
        )
        out_perturbed, _ = run(perturbed)
        np.testing.assert_array_equal(
            np.asarray(out[:4], dtype=np.float32),
            np.asarray(out_perturbed[:4], dtype=np.float32),
        )

    # ------------------------------------------------------------------ #
    # fp8 KV cache cases.
    #
    # The cache is stored as fp8 (e4m3 / e5m2); K/V are quantized before the
    # kernel and dequantized inside it via ``k_scale`` / ``v_scale``. Both the
    # kernel and the reference consume the *same* fp8 K/V, so the fp8 rounding
    # error is common-mode and cancels in the diff — what these assert is that
    # the kernel's fp8 read path (fp8 matmul + scale-based dequant) matches the
    # reference's (f32 upcast + scale). The kernel uses an fp8 K in the QK
    # matmul where the reference upcasts to f32 first, so the residual diff is
    # a little larger than the bf16 cases; the tolerance is loosened to match.
    # ------------------------------------------------------------------ #

    FP8_TOLERANCE = 0.1
    # fp8 packs 4 elems per 32-bit lane, so the fused KV layout needs
    # ``num_kv_heads * 2`` aligned to 4. Use ``num_kv_heads = 2`` (2*2 == 4),
    # the natural aligned case GQA models use, so the hand-built fused cache
    # matches the kernel without replicating the pool's odd-head-count padding
    # (that padding is exercised by the bf16 cases and the pool unit tests).
    FP8_NUM_Q_HEADS = 4
    FP8_NUM_KV_HEADS = 2

    def _build_fp8_inputs(self, seqs, *, kv_dtype, k_scale, v_scale):
        return self._build_inputs(
            seqs,
            num_q_heads=self.FP8_NUM_Q_HEADS,
            num_kv_heads=self.FP8_NUM_KV_HEADS,
            kv_dtype=kv_dtype,
            k_scale=k_scale,
            v_scale=v_scale,
        )

    def test_decode_single_seq_fp8_e4m3(self):
        """fp8 e4m3 KV cache, unit scales, decode path."""
        import jax.numpy as jnp

        inputs = self._build_fp8_inputs(
            [(17, 1)], kv_dtype=jnp.float8_e4m3fn, k_scale=1.0, v_scale=1.0
        )
        self._run_and_compare(
            inputs, distribution=(1, 1, 1), tolerance=self.FP8_TOLERANCE
        )

    def test_extend_single_seq_fp8_e4m3(self):
        """fp8 e4m3 KV cache, extend path (kernel writes new fp8 K/V)."""
        import jax.numpy as jnp

        inputs = self._build_fp8_inputs(
            [(33, 8)], kv_dtype=jnp.float8_e4m3fn, k_scale=1.0, v_scale=1.0
        )
        self._run_and_compare(
            inputs, distribution=(0, 0, 1), tolerance=self.FP8_TOLERANCE
        )

    def test_extend_across_int16_boundary_fp8_e4m3(self):
        """FP8 cache causal spans remain valid at positions >= 32,768."""
        import jax.numpy as jnp

        kv_len = 32_772
        self.PAGES_PER_SEQ = (kv_len + self.PAGE_SIZE - 1) // self.PAGE_SIZE
        self.TOTAL_NUM_PAGES = self.PAGES_PER_SEQ
        inputs = self._build_fp8_inputs(
            [(kv_len, 8)], kv_dtype=jnp.float8_e4m3fn, k_scale=1.0, v_scale=1.0
        )
        self._run_and_compare(
            inputs, distribution=(0, 0, 1), tolerance=self.FP8_TOLERANCE
        )

    def test_decode_fp8_e4m3_nonunit_scales(self):
        """fp8 e4m3 with non-unit per-tensor scales (k != v) — verifies the
        kernel threads k_scale / v_scale independently and that scaled
        quantization round-trips correctly."""
        import jax.numpy as jnp

        inputs = self._build_fp8_inputs(
            [(33, 1)], kv_dtype=jnp.float8_e4m3fn, k_scale=0.5, v_scale=2.0
        )
        self._run_and_compare(
            inputs, distribution=(1, 1, 1), tolerance=self.FP8_TOLERANCE
        )

    def test_decode_multi_seq_fp8_e4m3(self):
        """fp8 e4m3 across a multi-sequence decode batch."""
        import jax.numpy as jnp

        inputs = self._build_fp8_inputs(
            [(17, 1), (33, 1), (49, 1)],
            kv_dtype=jnp.float8_e4m3fn,
            k_scale=1.0,
            v_scale=1.0,
        )
        self._run_and_compare(
            inputs, distribution=(3, 3, 3), tolerance=self.FP8_TOLERANCE
        )

    def test_decode_single_seq_fp8_e5m2(self):
        """fp8 e5m2 KV cache (wider range, coarser mantissa) — looser tol."""
        import jax.numpy as jnp

        inputs = self._build_fp8_inputs(
            [(17, 1)], kv_dtype=jnp.float8_e5m2, k_scale=1.0, v_scale=1.0
        )
        self._run_and_compare(inputs, distribution=(1, 1, 1), tolerance=0.2)


@unittest.skipIf(not _has_jax_tpu(), _SKIP_REASON)
class TestRaggedPagedAttentionV3RelBias(unittest.TestCase):
    """Learned relative-position bias + per-token sinks vs the reference.

    Sequences run past the 128-distance bias extent and the sliding window so
    in-extent, out-of-extent and windowed tiles are all covered.
    """

    NUM_Q_HEADS = 6  # 6 q heads per kv head, as in the target model
    NUM_KV_HEADS = 1
    HEAD_DIM = 128
    PAGE_SIZE = 16
    PAGES_PER_SEQ = 24
    TOTAL_NUM_PAGES = 72
    REL_DIM = 16
    EXTENT = 128
    TOLERANCE = 0.05

    _build_inputs = TestRaggedPagedAttentionV3._build_inputs

    def _rel_inputs(self, inputs, *, seed=1, with_bias=True, with_sink=True):
        import jax
        import jax.numpy as jnp

        k_r, k_p, k_s = jax.random.split(jax.random.PRNGKey(seed), 3)
        shape = (inputs["max_num_tokens"], inputs["num_q_heads"])
        out = {}
        if with_bias:
            # Bias of O(1) logits, comparable to the content score.
            out["rel_r"] = (
                jax.random.normal(k_r, (*shape, self.REL_DIM), jnp.float32) * 0.5
            ).astype(jnp.bfloat16)
            out["rel_proj"] = jax.random.normal(
                k_p, (self.REL_DIM, self.EXTENT), jnp.float32
            ).astype(jnp.bfloat16)
        if with_sink:
            out["token_sink"] = (
                jax.random.normal(k_s, shape, jnp.float32) * 2.0
            ).astype(jnp.bfloat16)
        return out

    def _run_and_compare(self, inputs, *, distribution, rel, tolerance=None, **kw):
        import jax.numpy as jnp

        from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import (
            ragged_paged_attention,
            ref_ragged_paged_attention,
        )

        n = inputs["total_q_tokens"]
        sm_scale = 1.0 / float(np.sqrt(self.HEAD_DIM))
        ref_kw = {k: v for k, v in kw.items() if k in ("causal", "sliding_window")}
        scale_kw = {
            k: inputs[k] for k in ("k_scale", "v_scale") if inputs.get(k) is not None
        }
        ref_out = ref_ragged_paged_attention(
            inputs["q"][:n],
            inputs["ref_kpages"],
            inputs["ref_vpages"],
            inputs["kv_lens"],
            inputs["ref_page_indices"],
            inputs["cu_q_lens"],
            jnp.array([inputs["num_seqs"]], dtype=jnp.int32),
            sm_scale=sm_scale,
            rel_r=rel["rel_r"][:n] if "rel_r" in rel else None,
            rel_proj=rel.get("rel_proj"),
            token_sink=rel["token_sink"][:n] if "token_sink" in rel else None,
            **ref_kw,
            **scale_kw,
        )
        out, _ = ragged_paged_attention(
            inputs["q"],
            inputs["new_k"],
            inputs["new_v"],
            inputs["kv_fused"],
            inputs["kv_lens"],
            inputs["page_indices_flat"],
            inputs["cu_q_lens"],
            inputs["cu_kv_lens"],
            jnp.asarray(distribution, dtype=jnp.int32),
            None,  # custom_mask
            None,  # attention_sink
            rel.get("rel_r"),
            rel.get("rel_proj"),
            rel.get("token_sink"),
            sm_scale=sm_scale,
            **kw,
            **scale_kw,
        )
        diff = jnp.abs(ref_out.astype(jnp.float32) - out[:n].astype(jnp.float32)).max()
        tol = tolerance if tolerance is not None else self.TOLERANCE
        self.assertLess(float(diff), tol, f"max abs diff {float(diff)} >= {tol}")

    def test_extend_full_attention(self):
        inputs = self._build_inputs([(300, 300)])
        self._run_and_compare(
            inputs, distribution=(0, 0, 1), rel=self._rel_inputs(inputs)
        )

    def test_extend_with_prefix_sliding_window(self):
        """Window equal to the extent, as in the local layers."""
        inputs = self._build_inputs([(330, 190)])
        self._run_and_compare(
            inputs,
            distribution=(0, 0, 1),
            rel=self._rel_inputs(inputs),
            sliding_window=self.EXTENT,
        )

    def test_extend_small_tiles(self):
        """Several compute tiles per query and KV block exercise the shear."""
        inputs = self._build_inputs([(300, 200)])
        self._run_and_compare(
            inputs,
            distribution=(0, 0, 1),
            rel=self._rel_inputs(inputs),
            m_block_sizes=(64, 128, 16, 32),
        )

    def test_wide_compute_tile_is_sub_tiled(self):
        """A compute tile wider than the bias tile (512 keys) is cut into bias
        tiles where the bias is non-zero and left whole elsewhere; a tile that
        is not a multiple of 512 keys is rejected."""
        inputs = self._build_inputs([(300, 300)])
        self._run_and_compare(
            inputs,
            distribution=(0, 0, 1),
            rel=self._rel_inputs(inputs),
            m_block_sizes=(64, 1024, 64, 1024),
        )
        inputs = self._build_inputs([(260, 8), (300, 8)])
        self._run_and_compare(
            inputs,
            distribution=(2, 2, 2),
            rel=self._rel_inputs(inputs),
            decode_query_size=8,
            d_block_sizes=(8, 1024, 8, 1024),
        )
        # The kernel donates its inputs: rebuild them for the next call.
        inputs = self._build_inputs([(260, 8), (300, 8)])
        with self.assertRaises(ValueError):
            self._run_and_compare(
                inputs,
                distribution=(2, 2, 2),
                rel=self._rel_inputs(inputs),
                decode_query_size=8,
                d_block_sizes=(8, 1536, 8, 768),
            )

    def test_default_tile_wider_than_bias_tile(self):
        """A 720-key context gets one 720-key default decode tile; with the bias
        it shrinks to 512-key tiles instead of failing the bias tiling."""
        self.PAGES_PER_SEQ = 45
        self.TOTAL_NUM_PAGES = 90
        inputs = self._build_inputs([(720, 1), (650, 1)])
        self._run_and_compare(
            inputs, distribution=(2, 2, 2), rel=self._rel_inputs(inputs)
        )

    def test_verify_width_not_dividing_compute_tile(self):
        """A 3-row verify snaps the 2-row compute tile up to 3 rows; the bias
        window and scratch follow the snapped tile."""
        inputs = self._build_inputs([(260, 3), (37, 3)])
        self._run_and_compare(
            inputs,
            distribution=(2, 2, 2),
            rel=self._rel_inputs(inputs),
            decode_query_size=3,
            d_block_sizes=(4, 32, 2, 16),
        )

    def test_long_context(self):
        """128k keys: only the last tiles of each row are in the bias extent,
        and the default decode tile is cut into bias tiles there."""
        kv_len = 128 * 1024
        self.PAGES_PER_SEQ = kv_len // self.PAGE_SIZE
        self.TOTAL_NUM_PAGES = 2 * self.PAGES_PER_SEQ
        for name, seqs, distribution, kw in (
            ("decode", [(kv_len, 1), (kv_len - 77, 1)], (2, 2, 2), {}),
            (
                "verify8",
                [(kv_len, 8), (kv_len - 77, 8)],
                (2, 2, 2),
                {"decode_query_size": 8},
            ),
            ("extend", [(kv_len, 200)], (0, 0, 1), {}),
            (
                "window",
                [(kv_len, 1), (kv_len - 77, 8)],
                (1, 1, 2),
                {"sliding_window": self.EXTENT},
            ),
        ):
            with self.subTest(name):
                inputs = self._build_inputs(seqs)
                self._run_and_compare(
                    inputs,
                    distribution=distribution,
                    rel=self._rel_inputs(inputs),
                    **kw,
                )

    def test_decode_multi_seq(self):
        inputs = self._build_inputs([(260, 1), (37, 1), (129, 1)])
        self._run_and_compare(
            inputs, distribution=(3, 3, 3), rel=self._rel_inputs(inputs)
        )

    def test_decode_sliding_window(self):
        inputs = self._build_inputs([(260, 1), (128, 1)])
        self._run_and_compare(
            inputs,
            distribution=(2, 2, 2),
            rel=self._rel_inputs(inputs),
            sliding_window=self.EXTENT,
        )

    def test_mixed_decode_and_extend(self):
        inputs = self._build_inputs([(200, 1), (250, 120)])
        self._run_and_compare(
            inputs, distribution=(1, 1, 2), rel=self._rel_inputs(inputs)
        )

    def test_prefill_case(self):
        """The PREFILL pallas_call (static chunk length) threads the output."""
        inputs = self._build_inputs([(100, 1), (160, 64), (64, 64)])
        self._run_and_compare(
            inputs,
            distribution=(1, 3, 3),
            rel=self._rel_inputs(inputs),
            chunk_prefill_size=64,
        )

    def test_bias_only(self):
        inputs = self._build_inputs([(300, 300)])
        self._run_and_compare(
            inputs,
            distribution=(0, 0, 1),
            rel=self._rel_inputs(inputs, with_sink=False),
        )

    def test_token_sink_only(self):
        inputs = self._build_inputs([(150, 150), (90, 1)])
        self._run_and_compare(
            inputs,
            distribution=(0, 0, 2),
            rel=self._rel_inputs(inputs, with_bias=False),
        )

    def test_gqa_two_kv_heads(self):
        inputs = self._build_inputs([(300, 140)], num_q_heads=12, num_kv_heads=2)
        self._run_and_compare(
            inputs, distribution=(0, 0, 1), rel=self._rel_inputs(inputs)
        )

    def test_fp8_kv(self):
        import jax.numpy as jnp

        # fp8 packs 4 K/V heads per word, so 2 kv heads (6 q heads each).
        inputs = self._build_inputs(
            [(260, 1), (300, 150)],
            num_q_heads=12,
            num_kv_heads=2,
            kv_dtype=jnp.float8_e4m3fn,
            k_scale=1.0,
            v_scale=1.0,
        )
        self._run_and_compare(
            inputs,
            distribution=(1, 1, 2),
            rel=self._rel_inputs(inputs),
            tolerance=0.1,
        )

    # Under speculative decoding every call is compiled with decode_query_size =
    # the verify width, prefill included.
    def test_extend_with_decode_query_size(self):
        inputs = self._build_inputs([(300, 300), (180, 70)])
        self._run_and_compare(
            inputs,
            distribution=(0, 0, 2),
            rel=self._rel_inputs(inputs),
            decode_query_size=8,
        )

    def test_extend_sliding_window_with_decode_query_size(self):
        inputs = self._build_inputs([(330, 190)])
        self._run_and_compare(
            inputs,
            distribution=(0, 0, 1),
            rel=self._rel_inputs(inputs),
            sliding_window=self.EXTENT,
            decode_query_size=8,
        )

    def test_verify_window(self):
        """Fixed-width verify: 8 query rows per sequence on the DECODE range."""
        inputs = self._build_inputs([(260, 8), (37, 8), (129, 8)])
        self._run_and_compare(
            inputs,
            distribution=(3, 3, 3),
            rel=self._rel_inputs(inputs),
            decode_query_size=8,
        )

    def test_verify_window_sliding(self):
        inputs = self._build_inputs([(300, 8), (140, 8)])
        self._run_and_compare(
            inputs,
            distribution=(2, 2, 2),
            rel=self._rel_inputs(inputs),
            sliding_window=self.EXTENT,
            decode_query_size=8,
        )


@unittest.skipIf(not _has_jax_tpu(), _SKIP_REASON)
class TestRaggedPagedAttentionV3PadLaneRowsum(unittest.TestCase):
    """Verify pad_lane_rowsum=True (MXU row-sum in V's last padding lane).

    Uses actual_head_dim=64 (< 128) so the padding lane is active, exercising
    bf16 and fp8 (v_scale) KV caches, attention_sink, and token_sink.
    """

    NUM_Q_HEADS = 8
    NUM_KV_HEADS = 2
    HEAD_DIM = 64
    PAGE_SIZE = 16
    PAGES_PER_SEQ = 8
    TOTAL_NUM_PAGES = 24
    TOLERANCE = 0.05

    _build_inputs = TestRaggedPagedAttentionV3._build_inputs

    def _compare(
        self,
        inputs,
        *,
        distribution,
        attention_sink=None,
        token_sink=None,
        tolerance=None,
        **kernel_kwargs,
    ):
        import jax.numpy as jnp

        from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import (
            ragged_paged_attention,
            ref_ragged_paged_attention,
        )

        total = inputs["total_q_tokens"]
        sm_scale = 1.0 / float(np.sqrt(self.HEAD_DIM))
        scale_kwargs = {
            k: inputs[k] for k in ("k_scale", "v_scale") if inputs.get(k) is not None
        }
        ref_out = ref_ragged_paged_attention(
            inputs["q"][:total],
            inputs["ref_kpages"],
            inputs["ref_vpages"],
            inputs["kv_lens"],
            inputs["ref_page_indices"],
            inputs["cu_q_lens"],
            jnp.array([inputs["num_seqs"]], dtype=jnp.int32),
            sm_scale=sm_scale,
            attention_sink=attention_sink,
            token_sink=token_sink[:total] if token_sink is not None else None,
            **scale_kwargs,
        )
        outs = {}
        for pad_lane_rowsum in (False, True):
            out, _ = ragged_paged_attention(
                inputs["q"].copy(),
                inputs["new_k"].copy(),
                inputs["new_v"].copy(),
                inputs["kv_fused"].copy(),
                inputs["kv_lens"],
                inputs["page_indices_flat"],
                inputs["cu_q_lens"],
                inputs["cu_kv_lens"],
                jnp.asarray(distribution, dtype=jnp.int32),
                None,  # custom_mask
                attention_sink,
                None,  # rel_r
                None,  # rel_proj
                token_sink,
                sm_scale=sm_scale,
                pad_lane_rowsum=pad_lane_rowsum,
                **scale_kwargs,
                **kernel_kwargs,
            )
            outs[pad_lane_rowsum] = np.asarray(out[:total]).astype(np.float32)

        tol = tolerance if tolerance is not None else self.TOLERANCE
        ref_np = np.asarray(ref_out).astype(np.float32)
        for label, actual in (
            ("rowsum vs ref", outs[True] - ref_np),
            ("rowsum vs default", outs[True] - outs[False]),
        ):
            diff = float(np.abs(actual).max())
            self.assertLess(diff, tol, f"{label}: max abs diff {diff} >= {tol}")

    def test_bf16_mixed_and_sinks(self):
        import jax
        import jax.numpy as jnp

        inputs = self._build_inputs(
            [(96, 64), (50, 1)],
            num_q_heads=self.NUM_Q_HEADS,
            num_kv_heads=self.NUM_KV_HEADS,
            noncontiguous_pages=True,
        )
        attn_sink = jnp.linspace(-2.0, 2.0, self.NUM_Q_HEADS, dtype=jnp.float32)
        tok_sink = (
            jax.random.normal(
                jax.random.PRNGKey(7),
                (inputs["max_num_tokens"], self.NUM_Q_HEADS),
                jnp.float32,
            )
            * 2.0
        ).astype(jnp.bfloat16)

        for name, extra in (
            ("no_sink", {}),
            ("attention_sink", {"attention_sink": attn_sink}),
            ("token_sink", {"token_sink": tok_sink}),
        ):
            with self.subTest(name):
                self._compare(
                    inputs,
                    distribution=(0, 0, 2),
                    m_block_sizes=(16, 32, 16, 16),
                    **extra,
                )

    def test_fp8_v_scale_and_attention_sink(self):
        import jax.numpy as jnp

        inputs = self._build_inputs(
            [(96, 64), (50, 1)],
            num_q_heads=self.NUM_Q_HEADS,
            num_kv_heads=self.NUM_KV_HEADS,
            noncontiguous_pages=True,
            kv_dtype=jnp.float8_e4m3fn,
            k_scale=0.5,
            v_scale=0.25,
        )
        attn_sink = jnp.linspace(-1.5, 1.5, self.NUM_Q_HEADS, dtype=jnp.float32)
        for name, sink in (("no_sink", None), ("attention_sink", attn_sink)):
            with self.subTest(name):
                self._compare(
                    inputs,
                    distribution=(0, 0, 2),
                    attention_sink=sink,
                    m_block_sizes=(16, 32, 16, 16),
                    tolerance=0.1,
                )


if __name__ == "__main__":
    unittest.main()
