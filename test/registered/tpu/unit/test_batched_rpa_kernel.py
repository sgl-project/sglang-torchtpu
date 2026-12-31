# SPDX-License-Identifier: Apache-2.0
"""Direct TPU correctness coverage for the batched-RPA kernel."""

from __future__ import annotations

import math
import os
import sys
import unittest
import unittest.mock

import numpy as np

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.ci.gate_matrix import full_matrix, sweep

register_tpu_ci(est_time=310, suite="stage-a-test-tpu-unit", chips=1)
# Every geometry and tile variant is its own compile. The gate runs a subset
# that still covers each feature; the nightly runs every case.
register_tpu_ci(
    est_time=560,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "infra", "seq-along-lane"],
)

# This is a standalone raw-JAX kernel test, not a TorchTPU runtime process.
# SGLang platform discovery selects CPU-only JAX for export, so select the
# physical backend before the first JAX import.
assert "jax" not in sys.modules
os.environ["JAX_PLATFORMS"] = "tpu"


def _has_jax_tpu() -> bool:
    try:
        import jax

        return any("TPU" in device.device_kind for device in jax.devices())
    except Exception:
        return False


@unittest.skipIf(not _has_jax_tpu(), "Requires JAX with a TPU device")
class TestBatchedRpaKernel(unittest.TestCase):
    """Compare the kernel against pure-JAX attention on the token-major layout.

    16 q heads over 8 kv heads with kv_len 2049 -- a partial last page and an
    idle lane -- plus a check that the new K/V landed in the right cache slot.
    """

    PAGE_SIZE = 256
    PAGES_PER_SEQ = 9
    NUM_Q_HEADS = 16
    NUM_KV_HEADS = 8
    HEAD_DIM = 128
    TOLERANCE = 0.05

    def test_idle_lane_multihead_decode_and_writeback_match_reference(self):
        import jax
        import jax.numpy as jnp

        from sglang_tpu.attention.pallas.batched_rpa.utils import (
            get_dtype_packing,
        )
        from sglang_tpu.attention.pallas.batched_rpa.wrapper import (
            ragged_paged_attention,
        )
        from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import (
            ref_ragged_paged_attention,
        )

        kv_dtype = jnp.bfloat16
        kv_len = 2049
        total_pages = self.PAGES_PER_SEQ
        padded_q_tokens = 8

        key = jax.random.PRNGKey(17)
        q_key, new_k_key, new_v_key, cache_k_key, cache_v_key = jax.random.split(key, 5)
        q = jax.random.normal(
            q_key,
            (padded_q_tokens, self.NUM_Q_HEADS, self.HEAD_DIM),
            dtype=jnp.bfloat16,
        )
        new_k = jax.random.normal(
            new_k_key,
            (padded_q_tokens, self.NUM_KV_HEADS, self.HEAD_DIM),
            dtype=kv_dtype,
        )
        new_v = jax.random.normal(
            new_v_key,
            (padded_q_tokens, self.NUM_KV_HEADS, self.HEAD_DIM),
            dtype=kv_dtype,
        )
        cache_k = jax.random.normal(
            cache_k_key,
            (total_pages, self.PAGE_SIZE, self.NUM_KV_HEADS, self.HEAD_DIM),
            dtype=kv_dtype,
        )
        cache_v = jax.random.normal(
            cache_v_key,
            (total_pages, self.PAGE_SIZE, self.NUM_KV_HEADS, self.HEAD_DIM),
            dtype=kv_dtype,
        )

        page_indices_host = np.arange(total_pages, dtype=np.int32).reshape(1, -1)
        new_token_pos = kv_len - 1
        rel_page, slot = divmod(new_token_pos, self.PAGE_SIZE)
        abs_page = int(page_indices_host[0, rel_page])
        ref_k = cache_k.at[abs_page, slot].set(new_k[0])
        ref_v = cache_v.at[abs_page, slot].set(new_v[0])

        packing = get_dtype_packing(kv_dtype)
        unpacked_kv_heads = self.NUM_KV_HEADS * 2
        aligned_kv_heads = ((unpacked_kv_heads + packing - 1) // packing) * packing
        kv_cache_unpacked = jnp.stack([cache_k, cache_v], axis=3).reshape(
            total_pages,
            self.PAGE_SIZE,
            unpacked_kv_heads,
            self.HEAD_DIM,
        )
        kv_cache_unpacked = jnp.pad(
            kv_cache_unpacked,
            ((0, 0), (0, 0), (0, aligned_kv_heads - unpacked_kv_heads), (0, 0)),
        )
        kv_cache = kv_cache_unpacked.reshape(
            total_pages,
            self.PAGE_SIZE,
            aligned_kv_heads // packing,
            packing,
            self.HEAD_DIM,
        )

        kv_lens = jnp.asarray([kv_len], dtype=jnp.int32)
        cu_q_lens = jnp.asarray([0, 1], dtype=jnp.int32)
        page_indices = jnp.asarray(page_indices_host.reshape(-1))
        distribution = jnp.asarray([0, 0, 1], dtype=jnp.int32)  # one decode row
        sm_scale = 1.0 / math.sqrt(self.HEAD_DIM)

        expected = ref_ragged_paged_attention(
            q[:1],
            ref_k,
            ref_v,
            kv_lens,
            jnp.asarray(page_indices_host),
            cu_q_lens,
            jnp.asarray([1], dtype=jnp.int32),
            sm_scale=sm_scale,
        )
        actual, updated_cache = ragged_paged_attention(
            q,
            new_k,
            new_v,
            kv_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            sm_scale=sm_scale,
        )

        max_diff = jnp.max(
            jnp.abs(actual[:1].astype(jnp.float32) - expected.astype(jnp.float32))
        )
        self.assertLess(float(max_diff), self.TOLERANCE)

        unpacked_cache = updated_cache.reshape(
            total_pages, self.PAGE_SIZE, aligned_kv_heads, self.HEAD_DIM
        )
        np.testing.assert_array_equal(
            np.asarray(unpacked_cache[abs_page, slot, 0:unpacked_kv_heads:2]),
            np.asarray(new_k[0]),
        )
        np.testing.assert_array_equal(
            np.asarray(unpacked_cache[abs_page, slot, 1:unpacked_kv_heads:2]),
            np.asarray(new_v[0]),
        )


def _round_through(x: np.ndarray, dtype) -> np.ndarray:
    """Round host values through ``dtype``; the f32 result casts back exactly."""
    import jax.numpy as jnp

    return np.array(jnp.asarray(x, dtype=dtype).astype(jnp.float32))


def _kv_cache_to_kernel(fused: np.ndarray, kv_dtype, kv_layout):
    """[pages, page, 2 * kv_heads, head_dim] interleaved K/V as the kernel's cache."""
    import jax.numpy as jnp

    from sglang_tpu.attention.pallas.batched_rpa import configs, wrapper

    pages, page_size, heads_x2, head_dim = fused.shape
    shape = wrapper.get_kv_cache_shape(
        pages, page_size, heads_x2 // 2, head_dim, kv_dtype, kv_layout=kv_layout
    )
    if kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
        dim = shape[2] * shape[3]
        fused = np.pad(fused, ((0, 0), (0, 0), (0, 0), (0, dim - head_dim)))
        fused = fused.transpose(0, 2, 3, 1)
    else:
        fused = np.pad(
            fused,
            (
                (0, 0),
                (0, 0),
                (0, shape[2] * shape[3] - heads_x2),
                (0, shape[4] - head_dim),
            ),
        )
    return jnp.asarray(fused.reshape(shape), dtype=kv_dtype)


def _kv_cache_from_kernel(cache, heads_x2: int, head_dim: int, kv_layout):
    """Inverse of ``_kv_cache_to_kernel``, as f32 on the host."""
    import jax.numpy as jnp

    from sglang_tpu.attention.pallas.batched_rpa import configs

    cache = np.asarray(cache.astype(jnp.float32))
    pages = cache.shape[0]
    if kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
        page_size = cache.shape[4]
        cache = cache.reshape(pages, heads_x2, -1, page_size).transpose(0, 3, 1, 2)
    else:
        cache = cache.reshape(pages, cache.shape[1], -1, cache.shape[4])
    return cache[:, :, :heads_x2, :head_dim]


@unittest.skipIf(not _has_jax_tpu(), "Requires JAX with a TPU device")
class TestBatchedRpaKernelPackedBatches(unittest.TestCase):
    """Compare every sequence of packed batches against ``ref_ragged_paged_attention``.

    Each case also checks the cache after the call: every new token's K/V is in
    its slot and no other live position changed. Sinks span logits -1..9 so
    that some heads change materially.
    """

    PAGE_SIZE = 256
    # Logits here have std 2 and the kernel rounds them to bf16 before the
    # softmax, which alone moves outputs by up to about 0.06.
    TOLERANCE = 0.1
    # Prefix 0, unaligned, and past several default KV blocks; query lengths off
    # every tile size, one spanning two q blocks; tokens padded past the last.
    EXTEND_SEQS = ((0, 300), (437, 77), (3000, 515), (1100, 1500))
    EXTEND_TOKENS = 2560

    def _check(
        self,
        *,
        seqs,
        padded_tokens,
        num_q_heads=8,
        num_kv_heads=1,
        head_dim=64,
        decode=False,
        sliding_window=None,
        use_sink=False,
        kv_dtype_name="bfloat16",
        k_scale=None,
        v_scale=None,
        seq_along_lane=False,
        share_pages=False,
        prefill_block_sizes=None,
        seed=0,
    ):
        """Runs one batch of ``(prefix_len, q_len)`` sequences and checks it.

        ``share_pages`` points every row at one page row whose cache already
        holds each row's new K/V, the layout context-parallel prefill uses.
        """
        import jax.numpy as jnp

        from sglang_tpu.attention.pallas.batched_rpa import configs
        from sglang_tpu.attention.pallas.batched_rpa.wrapper import (
            ragged_paged_attention,
        )
        from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import (
            ref_ragged_paged_attention,
        )

        kv_dtype = jnp.dtype(kv_dtype_name)
        kv_layout = (
            configs.KVLayout.SEQ_ALONG_LANE
            if seq_along_lane
            else configs.KVLayout.HEAD_ALONG_SUBLANE
        )
        page_size = self.PAGE_SIZE
        rng = np.random.default_rng(seed)
        num_seqs = len(seqs)
        # One idle slot past the distribution, as the backend pads the batch.
        max_num_seqs = num_seqs + 1
        prefix_lens = np.asarray([p for p, _ in seqs], dtype=np.int32)
        q_lens = np.asarray([q for _, q in seqs], dtype=np.int32)
        kv_lens = prefix_lens + q_lens
        cu_q_lens = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.int32)
        total_tokens = int(cu_q_lens[-1])
        self.assertLess(total_tokens, padded_tokens)

        pages_per_seq = -(-int(kv_lens.max()) // page_size)
        num_pages = max_num_seqs * pages_per_seq
        page_indices = rng.permutation(num_pages).astype(np.int32)
        page_indices = page_indices.reshape(max_num_seqs, pages_per_seq)
        if share_pages:
            page_indices[:] = page_indices[0]

        def _kv(shape, scale):
            values = rng.standard_normal(shape, dtype=np.float32)
            return _round_through(values / (scale or 1.0), kv_dtype)

        cache_shape = (num_pages, page_size, num_kv_heads, head_dim)
        cache_k = _kv(cache_shape, k_scale)
        cache_v = _kv(cache_shape, v_scale)
        q = _round_through(
            2.0
            * rng.standard_normal((padded_tokens, num_q_heads, head_dim), np.float32),
            jnp.bfloat16,
        )
        new_k = _kv((padded_tokens, num_kv_heads, head_dim), k_scale)
        new_v = _kv((padded_tokens, num_kv_heads, head_dim), v_scale)

        ref_k, ref_v = cache_k.copy(), cache_v.copy()
        # Slots no live position of any sequence covers; the kernel may fill them.
        free_slots = np.zeros((num_pages, page_size), dtype=bool)
        free_slots[page_indices[:num_seqs]] = True
        for i in range(num_seqs):
            positions = np.arange(kv_lens[i])
            pages = page_indices[i, positions // page_size]
            slots = positions % page_size
            free_slots[pages, slots] = False
            new = slice(prefix_lens[i], kv_lens[i])
            rows = slice(cu_q_lens[i], cu_q_lens[i + 1])
            if share_pages:
                new_k[rows] = cache_k[pages[new], slots[new]]
                new_v[rows] = cache_v[pages[new], slots[new]]
            ref_k[pages[new], slots[new]] = new_k[rows]
            ref_v[pages[new], slots[new]] = new_v[rows]

        def _interleave(k, v):
            return np.stack([k, v], axis=3).reshape(*k.shape[:2], -1, head_dim)

        sinks = None
        if use_sink:
            sinks = rng.permutation(np.linspace(-1.0, 9.0, num_q_heads))
            sinks = jnp.asarray(sinks, dtype=jnp.float32)

        kv_lens_padded = np.zeros(max_num_seqs, dtype=np.int32)
        kv_lens_padded[:num_seqs] = kv_lens
        cu_q_lens_padded = np.full(max_num_seqs + 1, total_tokens, dtype=np.int32)
        cu_q_lens_padded[: num_seqs + 1] = cu_q_lens
        # [mixed, mixed + prefill, total]: decode rows are the tail range.
        if decode:
            distribution = [0, 0, num_seqs]
        else:
            distribution = [num_seqs, num_seqs, num_seqs]
        sm_scale = 1.0 / math.sqrt(head_dim)

        def _reference(attention_sink):
            out = ref_ragged_paged_attention(
                jnp.asarray(q[:total_tokens], dtype=jnp.bfloat16),
                jnp.asarray(ref_k, dtype=kv_dtype),
                jnp.asarray(ref_v, dtype=kv_dtype),
                jnp.asarray(kv_lens),
                jnp.asarray(page_indices[:num_seqs]),
                jnp.asarray(cu_q_lens),
                jnp.asarray([num_seqs], dtype=jnp.int32),
                sm_scale=sm_scale,
                sliding_window=sliding_window,
                k_scale=k_scale,
                v_scale=v_scale,
                attention_sink=attention_sink,
            )
            return np.asarray(out.astype(jnp.float32))

        expected = _reference(sinks)
        sink_effect = 0.0
        if use_sink:
            sink_effect = float(np.max(np.abs(expected - _reference(None))))
            self.assertGreater(sink_effect, 3 * self.TOLERANCE)

        actual, updated_cache = ragged_paged_attention(
            jnp.asarray(q, dtype=jnp.bfloat16),
            jnp.asarray(new_k, dtype=kv_dtype),
            jnp.asarray(new_v, dtype=kv_dtype),
            _kv_cache_to_kernel(_interleave(cache_k, cache_v), kv_dtype, kv_layout),
            jnp.asarray(kv_lens_padded),
            jnp.asarray(page_indices.reshape(-1)),
            jnp.asarray(cu_q_lens_padded),
            jnp.asarray(distribution, dtype=jnp.int32),
            sinks,
            sm_scale=sm_scale,
            sliding_window=sliding_window,
            k_scale=k_scale,
            v_scale=v_scale,
            prefill_block_sizes=prefill_block_sizes,
            kv_layout=kv_layout,
        )
        actual = np.asarray(actual[:total_tokens].astype(jnp.float32))

        diffs = []
        rel_errors = []
        for i in range(num_seqs):
            rows = slice(cu_q_lens[i], cu_q_lens[i + 1])
            error = actual[rows] - expected[rows]
            diffs.append(float(np.max(np.abs(error))))
            rel_errors.append(
                float(np.linalg.norm(error) / np.linalg.norm(expected[rows]))
            )
        print(
            f"{self.id()} max_diff_per_seq={[round(d, 4) for d in diffs]}"
            f" rel_rms_per_seq={[round(r, 4) for r in rel_errors]}"
            f" sink_effect={sink_effect:.3f}"
        )
        for i, diff in enumerate(diffs):
            self.assertLess(diff, self.TOLERANCE, f"sequence {i} {seqs[i]}")

        updated = _kv_cache_from_kernel(
            updated_cache, 2 * num_kv_heads, head_dim, kv_layout
        )
        expected_cache = _interleave(ref_k, ref_v)
        if kv_layout == configs.KVLayout.HEAD_ALONG_SUBLANE:
            # Token-major writeback moves only the new tokens' rows.
            free_slots[:] = False
        np.testing.assert_array_equal(updated[~free_slots], expected_cache[~free_slots])

    def test_packed_extend_every_sequence(self):
        # The gate walks the diagonal of sink x window, which covers both on and off.
        for use_sink, sliding_window in sweep(
            full=((False, None), (False, 128), (True, None), (True, 128)),
            gate=((False, None), (True, 128)),
        ):
            with self.subTest(use_sink=use_sink, sliding_window=sliding_window):
                self._check(
                    seqs=self.EXTEND_SEQS,
                    padded_tokens=self.EXTEND_TOKENS,
                    use_sink=use_sink,
                    sliding_window=sliding_window,
                )

    def test_packed_extend_sink_uses_final_max_across_lanes(self):
        """Small blocks over two lanes: a q block's running max moves between
        k blocks and lanes, and the sink must be scaled by the final one."""
        from sglang_tpu.attention.pallas.batched_rpa.configs import (
            BlockSizes,
        )

        self._check(
            seqs=self.EXTEND_SEQS,
            padded_tokens=self.EXTEND_TOKENS,
            use_sink=True,
            prefill_block_sizes=BlockSizes(
                bq_sz=256, bq_c_sz=128, bkv_sz=512, batch_size=2, n_buffer=3
            ),
        )

    def test_packed_extend_sinks_over_several_kv_heads(self):
        self._check(
            seqs=self.EXTEND_SEQS,
            padded_tokens=self.EXTEND_TOKENS,
            num_q_heads=16,
            num_kv_heads=8,
            head_dim=128,
            use_sink=True,
            sliding_window=128,
        )

    def test_single_kv_head_geometries(self):
        """Per-rank shapes with one KV head and bf16 KV: 4 q heads at head_dim
        128 (a 4-KV-head model at TP8) and 8 q heads at head_dim 64 (gpt-oss)."""
        decode_seqs = tuple((n - 1, 1) for n in (6, 7, 300, 2049))
        cases = (
            ("extend_5", ((0, 5),), 8, False, False),
            ("extend_1000", ((0, 1000),), 1024, False, False),
            ("decode", decode_seqs, 8, True, False),
            # 4 q heads fill only part of a sink row period.
            ("decode_sinks", decode_seqs, 8, True, True),
        )
        geometries = ((4, 128), (8, 64))
        # The gate runs each case on one geometry, alternating, and each geometry twice.
        runs = sweep(
            full=[(geometry, case) for geometry in geometries for case in cases],
            gate=[
                (geometry, case)
                for i, geometry in enumerate(geometries)
                for case in cases[i::2]
            ],
        )
        for (num_q_heads, head_dim), case in runs:
            name, seqs, padded_tokens, decode, use_sink = case
            with self.subTest(q_heads=num_q_heads, head_dim=head_dim, case=name):
                self._check(
                    seqs=seqs,
                    padded_tokens=padded_tokens,
                    num_q_heads=num_q_heads,
                    num_kv_heads=1,
                    head_dim=head_dim,
                    decode=decode,
                    use_sink=use_sink,
                )

    def test_decode_batch_with_sinks_and_window(self):
        kv_lens = (1, 2, 127, 128, 129, 255, 256, 257, 511, 600, 1024, 1300, 2049)
        kv_lens += (2500, 3071, 3333)
        for seq_along_lane in (False, True):
            with self.subTest(seq_along_lane=seq_along_lane):
                self._check(
                    seqs=tuple((kv_len - 1, 1) for kv_len in kv_lens),
                    padded_tokens=24,
                    decode=True,
                    use_sink=True,
                    sliding_window=128,
                    seq_along_lane=seq_along_lane,
                )

    def test_decode_sinks_over_several_kv_blocks(self):
        """Eight KV heads shrink the decode k block to one page, so a long
        sequence's running max moves across k blocks before the sink."""
        kv_lens = (1, 255, 257, 600, 1300, 2049, 3333)
        for sliding_window in (None, 128):
            with self.subTest(sliding_window=sliding_window):
                self._check(
                    seqs=tuple((kv_len - 1, 1) for kv_len in kv_lens),
                    padded_tokens=16,
                    num_q_heads=16,
                    num_kv_heads=8,
                    head_dim=128,
                    decode=True,
                    use_sink=True,
                    sliding_window=sliding_window,
                )

    def test_repeated_decode_keeps_cached_keys(self):
        """Decoding one step again and again, over a batch that needs more kernel
        tiles than KV buffers, leaves every cached key and value as it was."""
        import jax.numpy as jnp

        from sglang_tpu.attention.pallas.batched_rpa import configs
        from sglang_tpu.attention.pallas.batched_rpa.wrapper import (
            ragged_paged_attention,
        )

        kv_layout = configs.KVLayout.SEQ_ALONG_LANE
        num_q_heads, num_kv_heads, head_dim = 16, 8, 128
        # 44 one-page KV blocks, 11 tiles of 4: rows on their first or second page.
        kv_lens = (211,) * 4 + (354,) * 4 + (258,) * 4 + (279, 279, 279, 247, 279)
        kv_lens += (247,) * 3 + (236,) * 4 + (246,) * 4 + (247,) * 4
        num_seqs, pages_per_seq = len(kv_lens), 2
        # Page 0 stays unused, as in the engine's pool.
        num_pages = 1 + num_seqs * pages_per_seq
        page_indices = np.arange(1, num_pages, dtype=np.int32)
        page_indices = page_indices.reshape(num_seqs, pages_per_seq)
        rng = np.random.default_rng(0)

        def _values(*shape):
            values = rng.standard_normal(shape, dtype=np.float32)
            return _round_through(values, jnp.bfloat16)

        fused = _values(num_pages, self.PAGE_SIZE, 2 * num_kv_heads, head_dim)
        q = _values(num_seqs, num_q_heads, head_dim)
        new_k = jnp.asarray(_values(num_seqs, num_kv_heads, head_dim), jnp.bfloat16)
        new_v = jnp.asarray(_values(num_seqs, num_kv_heads, head_dim), jnp.bfloat16)
        cache = _kv_cache_to_kernel(fused, jnp.bfloat16, kv_layout)
        # A bad buffer order tears a page on about 1 call in 400 (measured on v7x);
        # a torn page stays torn, so one check after 2000 calls sees it.
        for _ in range(2000):
            _, cache = ragged_paged_attention(
                jnp.asarray(q, dtype=jnp.bfloat16),
                new_k,
                new_v,
                cache,
                jnp.asarray(kv_lens, dtype=jnp.int32),
                jnp.asarray(page_indices.reshape(-1)),
                jnp.arange(num_seqs + 1, dtype=jnp.int32),
                jnp.asarray([0, 0, num_seqs], dtype=jnp.int32),
                sm_scale=1.0 / math.sqrt(head_dim),
                kv_layout=kv_layout,
            )

        updated = _kv_cache_from_kernel(cache, 2 * num_kv_heads, head_dim, kv_layout)
        cached = np.zeros((num_pages, self.PAGE_SIZE), dtype=bool)
        for row_pages, kv_len in zip(page_indices, kv_lens):
            positions = np.arange(kv_len - 1)
            pages = row_pages[positions // self.PAGE_SIZE]
            cached[pages, positions % self.PAGE_SIZE] = True
        np.testing.assert_array_equal(updated[cached], fused[cached])

    def test_seq_along_lane_packed_extend(self):
        for use_sink, sliding_window in ((False, None), (True, 128)):
            with self.subTest(use_sink=use_sink, sliding_window=sliding_window):
                self._check(
                    seqs=self.EXTEND_SEQS,
                    padded_tokens=self.EXTEND_TOKENS,
                    use_sink=use_sink,
                    sliding_window=sliding_window,
                    seq_along_lane=True,
                )

    def test_context_parallel_rows_share_pages(self):
        """Two rows of one sequence on the same page row; the later row reads the
        earlier row's positions from the cache in the same call."""
        self._check(
            seqs=((300, 400), (1500, 400)),
            padded_tokens=1024,
            use_sink=True,
            share_pages=True,
        )

    def test_fp8_packed_extend_with_sinks(self):
        for sliding_window, seq_along_lane in sweep(
            full=((None, False), (128, False), (128, True)),
            gate=((None, False), (128, True)),
        ):
            with self.subTest(
                sliding_window=sliding_window, seq_along_lane=seq_along_lane
            ):
                self._check(
                    seqs=self.EXTEND_SEQS,
                    padded_tokens=self.EXTEND_TOKENS,
                    kv_dtype_name="float8_e4m3fn",
                    k_scale=0.5,
                    v_scale=0.25,
                    use_sink=True,
                    sliding_window=sliding_window,
                    seq_along_lane=seq_along_lane,
                )

    def _check_prefill_tiles(self, variants):
        """Runs the fp8 SEQ_ALONG_LANE extend batch under each (env, sliding windows,
        (k_scale, v_scale)) variant."""
        import jax

        from sglang_tpu.envs import envs as tpu_envs

        for env, windows, (k_scale, v_scale) in variants:
            for sliding_window in windows:
                with (
                    self.subTest(
                        env=env,
                        sliding_window=sliding_window,
                        kv_scales=(k_scale, v_scale),
                    ),
                    unittest.mock.patch.dict(os.environ, env),
                ):
                    # The wrapper reads the flags while tracing; drop cached traces.
                    jax.clear_caches()
                    self.assertTrue(all(getattr(tpu_envs, name).get() for name in env))
                    self._check(
                        seqs=self.EXTEND_SEQS,
                        padded_tokens=self.EXTEND_TOKENS,
                        kv_dtype_name="float8_e4m3fn",
                        k_scale=k_scale,
                        v_scale=v_scale,
                        sliding_window=sliding_window,
                        seq_along_lane=True,
                    )
        jax.clear_caches()

    @unittest.skipUnless(
        full_matrix(), "nightly only; the gate runs the tiles combined, below"
    )
    def test_seq_along_lane_softmax_variants(self):
        """exp2 softmax, ones-in-V row sums and the full-tile mask skip, each alone.

        Ones-in-V also runs with a v scale other than 1, which must scale the output
        but not the row sums riding in the accumulator."""
        # Each variant recompiles; the combination is covered by the transposed test.
        self._check_prefill_tiles(
            (
                ({"SGLANG_TPU_RPA_EXP2_SOFTMAX": "1"}, (None,), (1.0, 1.0)),
                ({"SGLANG_TPU_RPA_ONES_V": "1"}, (None,), (1.0, 1.0)),
                ({"SGLANG_TPU_RPA_ONES_V": "1"}, (None,), (0.5, 0.25)),
                ({"SGLANG_TPU_RPA_SKIP_FULL_TILE_MASK": "1"}, (None,), (1.0, 1.0)),
            )
        )

    def test_seq_along_lane_transposed(self):
        """The transposed prefill tile (scores^T, split fp8 q), alone, with every other
        tile, and with KV scales other than 1, which it must apply. The sequences end in
        partial q blocks, whose padded compute blocks the tile skips."""
        all_tiles = {
            "SGLANG_TPU_RPA_TRANSPOSED": "1",
            "SGLANG_TPU_RPA_SKIP_FULL_TILE_MASK": "1",
            "SGLANG_TPU_RPA_EXP2_SOFTMAX": "1",
            "SGLANG_TPU_RPA_ONES_V": "1",
        }
        scaled_all_tiles = (all_tiles, (None,), (0.5, 0.25))
        # The tiles are opt-in flags; the gate runs them all at once with scales.
        self._check_prefill_tiles(
            sweep(
                full=(
                    ({"SGLANG_TPU_RPA_TRANSPOSED": "1"}, (None,), (1.0, 1.0)),
                    (all_tiles, (None, 128), (1.0, 1.0)),
                    scaled_all_tiles,
                ),
                gate=(scaled_all_tiles,),
            )
        )


@unittest.skipIf(not _has_jax_tpu(), "Requires JAX with a TPU device")
class _TransposedOptInsCase(unittest.TestCase):
    """The transposed prefill tile's ServingConfigs opt-ins, called on the kernel the
    way a direct caller builds it (the wrapper does not set them): 16 q heads over 2
    fp8 KV heads, head_dim 64, SEQ_ALONG_LANE, BLOCK:BLOCK blocks.

    Sequences: a 512-aligned prefix (diagonal tiles at a static query - key offset,
    multi-row blocks read wholly from the cache), an unaligned one and two ending in a
    partial q block.
    """

    PAGE_SIZE = 256
    NUM_Q_HEADS = 16
    NUM_KV_HEADS = 2
    HEAD_DIM = 64
    BLOCK = 512
    WINDOW = 1024
    SEQS = ((1024, 1536), (300, 700), (0, 256), (2048, 512))
    PADDED_TOKENS = 3072
    # Logits have std 1 (no_max needs bounded scores) and fp8 KV.
    TOLERANCE = 0.1
    NO_MAX = {"no_max": True}
    SKIP_PAD_Q = {**NO_MAX, "skip_pad_q": True}
    TRI = {**SKIP_PAD_Q, "transposed_tri": True}
    OUT_TOK = {**TRI, "transposed_out_tok": True}
    ALL = {**OUT_TOK, "guard_new_kv": True}

    @classmethod
    def setUpClass(cls):
        import jax.numpy as jnp

        rng = np.random.default_rng(3)
        prefix_lens = np.asarray([p for p, _ in cls.SEQS], dtype=np.int32)
        q_lens = np.asarray([q for _, q in cls.SEQS], dtype=np.int32)
        cls.kv_lens = prefix_lens + q_lens
        cls.cu_q_lens = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.int32)
        num_seqs = len(cls.SEQS)
        pages_per_seq = -(-int(cls.kv_lens.max()) // cls.PAGE_SIZE)
        num_pages = (num_seqs + 1) * pages_per_seq
        page_indices = rng.permutation(num_pages).astype(np.int32)
        cls.page_indices = page_indices.reshape(num_seqs + 1, pages_per_seq)

        fp8 = jnp.float8_e4m3fn
        shape = (num_pages, cls.PAGE_SIZE, cls.NUM_KV_HEADS, cls.HEAD_DIM)
        cache_k = _round_through(rng.standard_normal(shape, np.float32), fp8)
        cache_v = _round_through(rng.standard_normal(shape, np.float32), fp8)
        t = cls.PADDED_TOKENS
        new_shape = (t, cls.NUM_KV_HEADS, cls.HEAD_DIM)
        cls.new_k = _round_through(rng.standard_normal(new_shape, np.float32), fp8)
        cls.new_v = _round_through(rng.standard_normal(new_shape, np.float32), fp8)
        cls.q = _round_through(
            rng.standard_normal((t, cls.NUM_Q_HEADS, cls.HEAD_DIM), np.float32),
            jnp.bfloat16,
        )
        ref_k, ref_v = cache_k.copy(), cache_v.copy()
        cls.live = np.zeros((num_pages, cls.PAGE_SIZE), dtype=bool)
        for i in range(num_seqs):
            positions = np.arange(cls.kv_lens[i])
            pages = cls.page_indices[i, positions // cls.PAGE_SIZE]
            slots = positions % cls.PAGE_SIZE
            cls.live[pages, slots] = True
            new = slice(prefix_lens[i], cls.kv_lens[i])
            rows = slice(cls.cu_q_lens[i], cls.cu_q_lens[i + 1])
            ref_k[pages[new], slots[new]] = cls.new_k[rows]
            ref_v[pages[new], slots[new]] = cls.new_v[rows]
        cls.cache_k, cls.cache_v, cls.ref_k, cls.ref_v = cache_k, cache_v, ref_k, ref_v

    def _interleave(self, k, v):
        return np.stack([k, v], axis=3).reshape(*k.shape[:2], -1, self.HEAD_DIM)

    def _reference(self, sliding_window, k_scale, v_scale):
        import jax.numpy as jnp

        from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import (
            ref_ragged_paged_attention,
        )

        sm_scale = self.HEAD_DIM**-0.5
        n = len(self.SEQS)
        out = ref_ragged_paged_attention(
            jnp.asarray(self.q[: self.cu_q_lens[-1]], dtype=jnp.float32),
            jnp.asarray(self.ref_k, dtype=jnp.float8_e4m3fn),
            jnp.asarray(self.ref_v, dtype=jnp.float8_e4m3fn),
            jnp.asarray(self.kv_lens),
            jnp.asarray(self.page_indices[:n]),
            jnp.asarray(self.cu_q_lens),
            jnp.asarray([n], dtype=jnp.int32),
            sm_scale=sm_scale,
            sliding_window=sliding_window,
            k_scale=k_scale,
            v_scale=v_scale,
        )
        return np.asarray(out.astype(jnp.float32))

    def _configs(self, opts, sliding_window, k_scale, v_scale):
        import dataclasses

        import jax.numpy as jnp
        from jax.experimental.pallas import tpu as pltpu

        from sglang_tpu.attention.pallas.batched_rpa import configs, wrapper

        fp8 = jnp.dtype(jnp.float8_e4m3fn)
        layout = configs.KVLayout.SEQ_ALONG_LANE
        n = len(self.SEQS)
        t = self.PADDED_TOKENS
        vmem = pltpu.get_tpu_info().vmem_capacity_bytes
        model_cfgs = configs.ModelConfigs(
            num_q_heads=self.NUM_Q_HEADS,
            num_kv_heads=self.NUM_KV_HEADS,
            head_dim=self.HEAD_DIM,
            sliding_window=sliding_window,
            sm_scale=self.HEAD_DIM**-0.5,
            soft_cap=None,
            mask_value=jnp.finfo(jnp.bfloat16).min,
            has_attention_sink=False,
        )
        serve_cfgs = configs.ServingConfigs(
            num_seqs=n + 1,
            num_page_indices=self.page_indices.size,
            total_q_tokens=t,
            dtype_q=jnp.dtype(jnp.bfloat16),
            dtype_kv=fp8,
            dtype_out=jnp.dtype(jnp.bfloat16),
            page_size=self.PAGE_SIZE,
            scale_k=k_scale,
            scale_v=v_scale,
            kv_layout=layout,
            skip_full_tile_mask=True,
            transposed=True,
            **opts,
        )
        _, prefill = wrapper.calculate_block_sizes(model_cfgs, serve_cfgs, vmem)
        cfgs = configs.RpaConfigs(
            block=dataclasses.replace(
                prefill,
                bq_sz=self.BLOCK,
                bq_c_sz=math.gcd(self.BLOCK, prefill.bq_c_sz),
                bkv_sz=self.BLOCK,
            ),
            model=model_cfgs,
            serve=serve_cfgs,
            vmem_limit_bytes=vmem,
            mode=configs.RpaCase.MIXED,
        )
        self.assertTrue(cfgs.use_transposed)
        return cfgs

    def _run(self, opts, sliding_window, k_scale, v_scale):
        """(output [tokens, q heads, head_dim] f32, cache as fused [pages, page, 2 KV, D])."""
        import jax
        import jax.numpy as jnp

        from sglang_tpu.attention.pallas.batched_rpa import (
            configs,
            kernel,
            schedule,
            wrapper,
        )

        fp8 = jnp.dtype(jnp.float8_e4m3fn)
        layout = configs.KVLayout.SEQ_ALONG_LANE
        n = len(self.SEQS)
        t = self.PADDED_TOKENS
        cfgs = self._configs(opts, sliding_window, k_scale, v_scale)
        serve_cfgs = cfgs.serve

        kv_lens = np.zeros(n + 1, dtype=np.int32)
        kv_lens[:n] = self.kv_lens
        cu_q_lens = np.full(n + 2, self.cu_q_lens[-1], dtype=np.int32)
        cu_q_lens[: n + 1] = self.cu_q_lens
        # Every sequence in the MIXED range.
        distribution = jnp.asarray([n, n, n], dtype=jnp.int32)

        @jax.jit
        def call(q, k, v, cache, kv_lens, page_indices, cu_q_lens):
            q_hbm, new_kv = wrapper.prepare_inputs(
                q,
                k,
                v,
                q.dtype,
                cache.dtype,
                kv_layout=layout,
                page_size=self.PAGE_SIZE,
            )
            sched = schedule.generate_rpa_metadata(
                cu_q_lens,
                kv_lens,
                distribution,
                cfgs=cfgs,
                skip_kv_update=False,
                cp_rank=None,
                kv_lens_global=None,
            )
            o, cache, _ = kernel.rpa_kernel(
                cu_q_lens,
                kv_lens,
                page_indices,
                sched,
                q_hbm,
                new_kv,
                cache,
                None,
                cfgs=cfgs,
                lse_hbm=None,
                cp_rank=None,
                kv_lens_global=None,
            )
            if serve_cfgs.transposed_out_tok:
                # KV head 0's slot holds the tokens' heads in order.
                out = o[0].reshape(t, self.NUM_Q_HEADS, self.HEAD_DIM)
            else:
                g = self.NUM_Q_HEADS // self.NUM_KV_HEADS
                out = wrapper.prepare_outputs(o)[:, :, :g, : self.HEAD_DIM]
                out = out.swapaxes(0, 1).reshape(t, self.NUM_Q_HEADS, self.HEAD_DIM)
            return out, cache

        out, cache = call(
            jnp.asarray(self.q, dtype=jnp.bfloat16),
            jnp.asarray(self.new_k, dtype=fp8),
            jnp.asarray(self.new_v, dtype=fp8),
            _kv_cache_to_kernel(
                self._interleave(self.cache_k, self.cache_v), fp8, layout
            ),
            jnp.asarray(kv_lens),
            jnp.asarray(self.page_indices.reshape(-1)),
            jnp.asarray(cu_q_lens),
        )
        out = np.asarray(out[: self.cu_q_lens[-1]].astype(jnp.float32))
        cache = _kv_cache_from_kernel(
            cache, 2 * self.NUM_KV_HEADS, self.HEAD_DIM, layout
        )
        return out, cache

    def _check(self, arms, sliding_window, k_scale=1.0, v_scale=1.0):
        """Each arm against the reference and its new KV in the cache; an arm marked
        exact must also equal the arm before it bit for bit."""
        expected_cache = self._interleave(self.ref_k, self.ref_v)
        ref = self._reference(sliding_window, k_scale, v_scale)
        prev = None
        for name, opts, exact in arms:
            with self.subTest(arm=name, sliding_window=sliding_window):
                out, cache = self._run(opts, sliding_window, k_scale, v_scale)
                err = np.abs(out - ref)
                print(
                    f"{self.id()} {name} window={sliding_window} max_diff={err.max():.4f}"
                )
                self.assertLess(float(err.max()), self.TOLERANCE)
                np.testing.assert_array_equal(
                    cache[self.live], expected_cache[self.live]
                )
                exact_prev, prev = prev, out
                if exact:
                    np.testing.assert_array_equal(out, exact_prev)


class TestBatchedRpaTransposedOptIns(_TransposedOptInsCase):
    def test_opt_ins_cumulative(self):
        """Each opt-in on top of the previous ones; skip_pad_q, the token-major output
        and guard_new_kv change no output bit."""
        arms = (
            ("default", {}, False),
            ("no_max", self.NO_MAX, False),
            ("skip_pad_q", self.SKIP_PAD_Q, True),
            ("tri", self.TRI, False),
            ("out_tok", self.OUT_TOK, True),
            ("guard_new_kv", self.ALL, True),
        )
        # The gate runs the global layer; the window runs all at once below.
        for sliding_window in sweep(full=(None, self.WINDOW), gate=(None,)):
            self._check(arms, sliding_window)

    def test_all_opt_ins_window_with_kv_scales(self):
        self._check((("all", self.ALL, False),), self.WINDOW, k_scale=0.5, v_scale=0.25)

    @unittest.skipUnless(full_matrix(), "nightly only")
    def test_opt_ins_without_no_max(self):
        """The ones that do not need no_max, alone on the shifted tile."""
        self._check(
            (
                ("default", {}, False),
                ("out_tok", {"transposed_out_tok": True}, True),
                ("guard_new_kv", {"guard_new_kv": True}, True),
            ),
            None,
        )

    def test_skip_pad_q_and_tri_need_no_max(self):
        import jax.numpy as jnp

        from sglang_tpu.attention.pallas.batched_rpa import configs

        for opt in ("skip_pad_q", "transposed_tri"):
            with self.subTest(opt=opt), self.assertRaises(ValueError):
                configs.ServingConfigs(
                    num_seqs=1,
                    page_size=256,
                    total_q_tokens=256,
                    num_page_indices=1,
                    dtype_q=jnp.bfloat16,
                    dtype_kv=jnp.bfloat16,
                    dtype_out=jnp.bfloat16,
                    **{opt: True},
                )


class TestBatchedRpaSkipPadQGate(_TransposedOptInsCase):
    """skip_pad_q on 1024-query blocks (4 groups of 256): the first sequence's last block
    holds 300 queries (at most half its groups live: the grouped tile), the second's 700
    (more than half: the full tile). Both must match skip_pad_q off bit for bit."""

    BLOCK = 1024
    SEQS = ((1024, 1324), (0, 1724))
    PADDED_TOKENS = 3072

    def test_both_sides_of_the_gate(self):
        from sglang_tpu.attention.pallas.batched_rpa import transposed

        cfgs = self._configs(self.SKIP_PAD_Q, None, 1.0, 1.0)
        self.assertTrue(transposed.skips_pad_q(cfgs))
        self.assertTrue(300 <= transposed.skip_pad_q_max_rows(cfgs) < 700)
        for sliding_window in (None, self.WINDOW):
            self._check(
                (
                    ("skip_pad_q_off", self.NO_MAX, False),
                    ("skip_pad_q", self.SKIP_PAD_Q, True),
                ),
                sliding_window,
            )


@unittest.skipIf(not _has_jax_tpu(), "Requires JAX with a TPU device")
class TestBatchedRpaMultiQueryDecode(unittest.TestCase):
    """Compare DECODE with decode_query_size=9 against MIXED reference.

    Exercises Ergo's geometry (8 q heads, 1 kv head, head_dim=128, page_size=256,
    fp8_e4m3 SEQ_ALONG_LANE) across bs=8 mixed lengths including:
      - page-boundary crossings (prefix_len % 256 in {248..255} so 9 new tokens
        span two pages),
      - short sequences with kv_len < 9 (q_len < decode_query_size) and kv_len == 9
        (zero cached prefix),
      - multi-page context,
      - both global attention and SWA-512.
    """

    PAGE_SIZE = 256
    NUM_Q_HEADS = 8
    NUM_KV_HEADS = 1
    HEAD_DIM = 128
    DECODE_QUERY_SIZE = 9
    # (prefix_len, q_len) for 8 sequences -> kv_len = prefix_len + q_len.
    # Includes kv_len < 9 (0+5=5), kv_len == 9 (0+9=9), page-edge (247+9=256),
    # page crossings (248+9=257, 251+9=260, 255+9=264, 509+9=518), and
    # multi-block (1276+9=1285).
    SEQS = (
        (0, 5),
        (0, 9),
        (247, 9),
        (248, 9),
        (251, 9),
        (255, 9),
        (509, 9),
        (1276, 9),
    )

    def _run_case(
        self,
        sliding_window: int | None,
        *,
        kv_layout_name: str = "sal",
        kv_dtype_name: str = "fp8",
        decode_bq_sz_override: int | None = None,
    ):
        import jax.numpy as jnp

        from sglang_tpu.attention.pallas.batched_rpa import configs, wrapper

        kv_layout = (
            configs.KVLayout.SEQ_ALONG_LANE
            if kv_layout_name == "sal"
            else configs.KVLayout.HEAD_ALONG_SUBLANE
        )
        kv_dtype = jnp.float8_e4m3fn if kv_dtype_name == "fp8" else jnp.bfloat16
        k_scale = 1.0 if kv_dtype_name == "fp8" else None
        v_scale = 1.0 if kv_dtype_name == "fp8" else None

        num_seqs = len(self.SEQS)
        kv_lens_host = np.array([p + q for p, q in self.SEQS], dtype=np.int32)
        q_lens_host = np.array([q for _, q in self.SEQS], dtype=np.int32)
        cu_q_lens_host = np.concatenate(([0], np.cumsum(q_lens_host))).astype(np.int32)
        total_q = int(cu_q_lens_host[-1])
        # Pad token dimension past total_q (multiples of 16) as serving does.
        padded_q = ((total_q + 15) // 16) * 16
        pages_per_seq = int(
            np.max((kv_lens_host + self.PAGE_SIZE - 1) // self.PAGE_SIZE)
        )
        total_pages = num_seqs * pages_per_seq

        rng = np.random.default_rng(2026 + (sliding_window or 0))
        q = jnp.asarray(
            rng.standard_normal((padded_q, self.NUM_Q_HEADS, self.HEAD_DIM)),
            dtype=jnp.bfloat16,
        )
        # Generate bf16 K/V first and quantize with the same clamp+cast serving
        # runs in attention_pallas_rpa_base._quantize_kv_to_fp8 (batched_rpa
        # validate_inputs enforces k.dtype == v.dtype == kv_cache.dtype).
        new_k_bf16 = jnp.asarray(
            rng.standard_normal((padded_q, self.NUM_KV_HEADS, self.HEAD_DIM)),
            dtype=jnp.bfloat16,
        )
        new_v_bf16 = jnp.asarray(
            rng.standard_normal((padded_q, self.NUM_KV_HEADS, self.HEAD_DIM)),
            dtype=jnp.bfloat16,
        )
        if kv_dtype == jnp.float8_e4m3fn:
            finfo = jnp.finfo(kv_dtype)
            new_k = jnp.clip(
                new_k_bf16.astype(jnp.float32) / k_scale,
                float(finfo.min),
                float(finfo.max),
            ).astype(kv_dtype)
            new_v = jnp.clip(
                new_v_bf16.astype(jnp.float32) / v_scale,
                float(finfo.min),
                float(finfo.max),
            ).astype(kv_dtype)
        else:
            new_k, new_v = new_k_bf16, new_v_bf16

        cache_fused = np.clip(
            rng.standard_normal(
                (total_pages, self.PAGE_SIZE, self.NUM_KV_HEADS * 2, self.HEAD_DIM)
            ),
            -448.0,
            448.0,
        )
        cache_dec = _kv_cache_to_kernel(cache_fused, kv_dtype, kv_layout)
        cache_mix = _kv_cache_to_kernel(cache_fused, kv_dtype, kv_layout)

        # Permuted page table so logical pages are non-contiguous in HBM.
        page_perm = rng.permutation(total_pages).astype(np.int32)
        page_indices = jnp.asarray(page_perm)
        kv_lens = jnp.asarray(kv_lens_host)
        cu_q_lens = jnp.asarray(cu_q_lens_host)
        sm_scale = 1.0 / math.sqrt(self.HEAD_DIM)

        decode_block_sizes = None
        if decode_bq_sz_override is not None:
            decode_block_sizes = configs.BlockSizes(
                bq_sz=decode_bq_sz_override,
                bq_c_sz=decode_bq_sz_override,
                bkv_sz=512,
                batch_size=8,
                n_buffer=3,
            )

        # DECODE path with decode_query_size=9 (wrapper donates q, k, v, kv_cache).
        out_dec, updated_dec = wrapper.ragged_paged_attention(
            jnp.array(q, copy=True),
            jnp.array(new_k, copy=True),
            jnp.array(new_v, copy=True),
            cache_dec,
            kv_lens,
            page_indices,
            cu_q_lens,
            jnp.asarray([0, 0, num_seqs], dtype=jnp.int32),
            sm_scale=sm_scale,
            sliding_window=sliding_window,
            k_scale=k_scale,
            v_scale=v_scale,
            decode_block_sizes=decode_block_sizes,
            decode_query_size=self.DECODE_QUERY_SIZE,
            kv_layout=kv_layout,
            rpa_cases=(configs.RpaCase.DECODE,),
        )
        # Verify rpa_cases=(DECODE,) is bit-identical to rpa_cases=None on a pure DECODE batch.
        if (
            decode_bq_sz_override is None
            and kv_layout_name == "sal"
            and sliding_window is None
        ):
            cache_dec_all = _kv_cache_to_kernel(cache_fused, kv_dtype, kv_layout)
            out_dec_all, updated_dec_all = wrapper.ragged_paged_attention(
                jnp.array(q, copy=True),
                jnp.array(new_k, copy=True),
                jnp.array(new_v, copy=True),
                cache_dec_all,
                kv_lens,
                page_indices,
                cu_q_lens,
                jnp.asarray([0, 0, num_seqs], dtype=jnp.int32),
                sm_scale=sm_scale,
                sliding_window=sliding_window,
                k_scale=k_scale,
                v_scale=v_scale,
                decode_query_size=self.DECODE_QUERY_SIZE,
                kv_layout=kv_layout,
                rpa_cases=None,
            )
            np.testing.assert_array_equal(
                np.asarray(out_dec[:total_q].astype(jnp.float32)),
                np.asarray(out_dec_all[:total_q].astype(jnp.float32)),
            )
            np.testing.assert_array_equal(
                _kv_cache_from_kernel(
                    updated_dec, self.NUM_KV_HEADS * 2, self.HEAD_DIM, kv_layout
                ),
                _kv_cache_from_kernel(
                    updated_dec_all, self.NUM_KV_HEADS * 2, self.HEAD_DIM, kv_layout
                ),
            )
        # MIXED reference path (decode_query_size=1).
        out_mix, updated_mix = wrapper.ragged_paged_attention(
            jnp.array(q, copy=True),
            jnp.array(new_k, copy=True),
            jnp.array(new_v, copy=True),
            cache_mix,
            kv_lens,
            page_indices,
            cu_q_lens,
            jnp.asarray([num_seqs, num_seqs, num_seqs], dtype=jnp.int32),
            sm_scale=sm_scale,
            sliding_window=sliding_window,
            k_scale=k_scale,
            v_scale=v_scale,
            decode_query_size=1,
            kv_layout=kv_layout,
        )

        # Outputs on all active query tokens must closely match MIXED.
        dec_f32 = np.asarray(out_dec[:total_q].astype(jnp.float32))
        mix_f32 = np.asarray(out_mix[:total_q].astype(jnp.float32))
        self.assertTrue(np.all(np.isfinite(dec_f32)))
        max_diff = float(np.max(np.abs(dec_f32 - mix_f32)))
        self.assertLess(
            max_diff,
            0.05,
            f"DECODE(q=9) vs MIXED max_diff={max_diff} "
            f"(sw={sliding_window}, layout={kv_layout_name}, dtype={kv_dtype_name}, "
            f"bq_override={decode_bq_sz_override})",
        )

        # Updated KV cache must match MIXED on every valid token slot of every seq.
        dec_cache = _kv_cache_from_kernel(
            updated_dec, self.NUM_KV_HEADS * 2, self.HEAD_DIM, kv_layout
        )
        mix_cache = _kv_cache_from_kernel(
            updated_mix, self.NUM_KV_HEADS * 2, self.HEAD_DIM, kv_layout
        )
        for s_idx, (prefix_len, q_len) in enumerate(self.SEQS):
            for tok in range(prefix_len + q_len):
                rel_p, off = divmod(tok, self.PAGE_SIZE)
                phys_p = int(page_perm[s_idx * pages_per_seq + rel_p])
                np.testing.assert_array_equal(
                    dec_cache[phys_p, off],
                    mix_cache[phys_p, off],
                    err_msg=(
                        f"KV mismatch seq={s_idx} tok={tok} "
                        f"(prefix={prefix_len}, q={q_len}, sw={sliding_window}, "
                        f"layout={kv_layout_name})"
                    ),
                )

    def test_decode_q9_global_fp8_sal_matches_mixed(self):
        self._run_case(sliding_window=None, kv_layout_name="sal", kv_dtype_name="fp8")

    def test_decode_q9_swa512_fp8_sal_matches_mixed(self):
        self._run_case(sliding_window=512, kv_layout_name="sal", kv_dtype_name="fp8")

    def test_decode_q9_global_bf16_has_matches_mixed(self):
        self._run_case(sliding_window=None, kv_layout_name="has", kv_dtype_name="bf16")

    def test_decode_q9_bq16_padding_matches_mixed(self):
        self._run_case(
            sliding_window=None,
            kv_layout_name="sal",
            kv_dtype_name="fp8",
            decode_bq_sz_override=16,
        )

    def _check_decode_q9_block_sizes_and_bkv_p_new(self, sw):
        import jax.numpy as jnp
        from jax.experimental.pallas import tpu as pltpu

        from sglang_tpu.attention.pallas.batched_rpa import configs, wrapper

        vmem = pltpu.get_tpu_info().vmem_capacity_bytes
        model_cfgs = configs.ModelConfigs(
            num_q_heads=self.NUM_Q_HEADS,
            num_kv_heads=self.NUM_KV_HEADS,
            head_dim=self.HEAD_DIM,
            mask_value=float(jnp.finfo(jnp.bfloat16).min),
            sm_scale=1.0 / math.sqrt(self.HEAD_DIM),
            sliding_window=sw,
        )
        serve_q9 = configs.ServingConfigs(
            num_seqs=16,
            num_page_indices=16 * 4096,
            total_q_tokens=16 * 9,
            dtype_q=jnp.bfloat16,
            dtype_kv=jnp.float8_e4m3fn,
            dtype_out=jnp.bfloat16,
            page_size=self.PAGE_SIZE,
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
            decode_query_size=9,
            guard_new_kv=True,
        )
        dec_q9, _ = wrapper.calculate_block_sizes(model_cfgs, serve_q9, vmem)
        rpa_q9 = configs.RpaConfigs(
            block=dec_q9,
            model=model_cfgs,
            serve=serve_q9,
            vmem_limit_bytes=vmem,
            mode=configs.RpaCase.DECODE,
        )
        self.assertEqual(dec_q9.bq_sz, 9)
        self.assertEqual(dec_q9.bq_c_sz, 9)
        self.assertEqual(rpa_q9.bkv_p_new, 2)
        if sw == 512:
            self.assertEqual(dec_q9.bkv_sz, 512)
        else:
            self.assertGreaterEqual(dec_q9.bkv_sz, 512)

    def test_decode_q9_block_sizes_and_bkv_p_new_full(self):
        self._check_decode_q9_block_sizes_and_bkv_p_new(None)

    def test_decode_q9_block_sizes_and_bkv_p_new_swa512(self):
        self._check_decode_q9_block_sizes_and_bkv_p_new(512)

    def _check_decode_smem_chunking_bitwise_matches_ref(self, bs, dist_vals):
        """Chunking RpaCase.DECODE when page_indices exceeds the SMEM budget
        (bs=24, 32 at pages_per_seq=4096) is bitwise identical to a
        non-overflowing reference (pages_per_seq=2048) on both output and
        updated KV cache, including mixed+decode distributions."""
        import jax
        import jax.numpy as jnp
        from jax.experimental.pallas import tpu as pltpu

        from sglang_tpu.attention.pallas.batched_rpa import configs, wrapper

        decode_q = 9
        sm_scale = 1.0 / math.sqrt(self.HEAD_DIM)
        total_pages = 128

        # Confirm the SMEM chunking gate actually triggers for this shape at p=4096.
        vmem = pltpu.get_tpu_info().vmem_capacity_bytes
        model_cfgs = configs.ModelConfigs(
            num_q_heads=self.NUM_Q_HEADS,
            num_kv_heads=self.NUM_KV_HEADS,
            head_dim=self.HEAD_DIM,
            mask_value=float(jnp.finfo(jnp.bfloat16).min),
            sm_scale=sm_scale,
        )
        # Confirm p=16 reference is unchunked and p=4096 actually triggers chunking.
        serve_ref = configs.ServingConfigs(
            num_seqs=bs,
            num_page_indices=bs * 16,
            total_q_tokens=bs * decode_q,
            dtype_q=jnp.bfloat16,
            dtype_kv=jnp.float8_e4m3fn,
            dtype_out=jnp.bfloat16,
            page_size=self.PAGE_SIZE,
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
            decode_query_size=decode_q,
        )
        dec_ref, _ = wrapper.calculate_block_sizes(model_cfgs, serve_ref, vmem)
        self.assertEqual(wrapper._decode_smem_chunk_seqs(serve_ref, dec_ref), bs)

        serve_p4096 = configs.ServingConfigs(
            num_seqs=bs,
            num_page_indices=bs * 4096,
            total_q_tokens=bs * decode_q,
            dtype_q=jnp.bfloat16,
            dtype_kv=jnp.float8_e4m3fn,
            dtype_out=jnp.bfloat16,
            page_size=self.PAGE_SIZE,
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
            decode_query_size=decode_q,
        )
        dec_p4096, _ = wrapper.calculate_block_sizes(model_cfgs, serve_p4096, vmem)
        self.assertLess(wrapper._decode_smem_chunk_seqs(serve_p4096, dec_p4096), bs)

        m = bs * decode_q
        key = jax.random.PRNGKey(100 + bs + dist_vals[0])
        kq, kk, kv, kc = jax.random.split(key, 4)
        q = (
            jax.random.normal(
                kq, (m, self.NUM_Q_HEADS, self.HEAD_DIM), dtype=jnp.bfloat16
            )
            * 0.2
        ).astype(jnp.bfloat16)
        k = (
            jax.random.normal(
                kk, (m, self.NUM_KV_HEADS, self.HEAD_DIM), dtype=jnp.float32
            )
            * 0.2
        ).astype(jnp.float8_e4m3fn)
        v = (
            jax.random.normal(
                kv, (m, self.NUM_KV_HEADS, self.HEAD_DIM), dtype=jnp.float32
            )
            * 0.2
        ).astype(jnp.float8_e4m3fn)
        kv_shape = wrapper.get_kv_cache_shape(
            total_pages,
            self.PAGE_SIZE,
            self.NUM_KV_HEADS,
            self.HEAD_DIM,
            kv_dtype=jnp.float8_e4m3fn,
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        )
        kv_cache = jax.random.normal(kc, kv_shape, dtype=jnp.float32).astype(
            jnp.float8_e4m3fn
        )
        kv_lens = jnp.array([200 + (i * 17) % 300 for i in range(bs)], dtype=jnp.int32)
        cu_q_lens = jnp.arange(0, m + 1, decode_q, dtype=jnp.int32)
        distribution = jnp.array(dist_vals, dtype=jnp.int32)

        # Assign disjoint physical pages per sequence so writeback is deterministic.
        def make_pi(pages_per_seq):
            pi = np.zeros((bs, pages_per_seq), dtype=np.int32)
            for s in range(bs):
                pi[s, 0] = (s * 3) % total_pages
                pi[s, 1] = (s * 3 + 1) % total_pages
                pi[s, 2] = (s * 3 + 2) % total_pages
            return jnp.array(pi.reshape(-1), dtype=jnp.int32)

        o_ref, kvc_ref = wrapper.ragged_paged_attention(
            q.copy(),
            k.copy(),
            v.copy(),
            kv_cache.copy(),
            kv_lens,
            make_pi(16),
            cu_q_lens,
            distribution,
            sm_scale=sm_scale,
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
            decode_query_size=decode_q,
            rpa_cases=(configs.RpaCase.DECODE,),
            skip_kv_write=False,
        )
        o_chunk, kvc_chunk = wrapper.ragged_paged_attention(
            q.copy(),
            k.copy(),
            v.copy(),
            kv_cache.copy(),
            kv_lens,
            make_pi(4096),
            cu_q_lens,
            distribution,
            sm_scale=sm_scale,
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
            decode_query_size=decode_q,
            rpa_cases=(configs.RpaCase.DECODE,),
            skip_kv_write=False,
        )
        jax.block_until_ready((o_ref, kvc_ref, o_chunk, kvc_chunk))
        np.testing.assert_array_equal(
            np.asarray(o_chunk.view(jnp.uint16)),
            np.asarray(o_ref.view(jnp.uint16)),
        )
        np.testing.assert_array_equal(
            np.asarray(kvc_chunk.view(jnp.uint8)),
            np.asarray(kvc_ref.view(jnp.uint8)),
        )

    def test_decode_smem_chunking_bitwise_matches_ref_bs24(self):
        self._check_decode_smem_chunking_bitwise_matches_ref(24, [0, 0, 24])

    def test_decode_smem_chunking_bitwise_matches_ref_bs32(self):
        self._check_decode_smem_chunking_bitwise_matches_ref(32, [0, 0, 32])

    def test_decode_smem_chunking_bitwise_matches_ref_bs32_mixed(self):
        self._check_decode_smem_chunking_bitwise_matches_ref(32, [2, 2, 30])

    def test_force_prefill_bq_override(self):
        import jax.numpy as jnp
        from jax.experimental.pallas import tpu as pltpu

        from sglang_tpu.attention.pallas.batched_rpa import configs, wrapper
        from sglang_tpu.envs import envs

        vmem = pltpu.get_tpu_info().vmem_capacity_bytes
        model_cfgs = configs.ModelConfigs(
            num_q_heads=self.NUM_Q_HEADS,
            num_kv_heads=self.NUM_KV_HEADS,
            head_dim=self.HEAD_DIM,
            mask_value=float(jnp.finfo(jnp.bfloat16).min),
            sm_scale=1.0 / math.sqrt(self.HEAD_DIM),
        )
        serve_cfgs = configs.ServingConfigs(
            num_seqs=1,
            num_page_indices=4096,
            total_q_tokens=4096,
            dtype_q=jnp.bfloat16,
            dtype_kv=jnp.float8_e4m3fn,
            dtype_out=jnp.bfloat16,
            page_size=self.PAGE_SIZE,
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        )
        _, default_pf = wrapper.calculate_block_sizes(model_cfgs, serve_cfgs, vmem)
        with (
            envs.SGLANG_TPU_FORCE_RPA_PREFILL_BQ.override(1024),
            envs.SGLANG_TPU_FORCE_RPA_PREFILL_BKV.override(1024),
        ):
            _, forced_pf = wrapper.calculate_block_sizes(model_cfgs, serve_cfgs, vmem)
        self.assertEqual(forced_pf.bq_sz, 1024)
        self.assertEqual(forced_pf.bkv_sz, 1024)
        self.assertEqual(forced_pf.bq_c_sz, math.gcd(default_pf.bq_c_sz, 1024))

        # Values < 2 are clamped to 2 (bq_sz == 1 is decode).
        with envs.SGLANG_TPU_FORCE_RPA_PREFILL_BQ.override(1):
            _, clamped_pf = wrapper.calculate_block_sizes(model_cfgs, serve_cfgs, vmem)
        self.assertEqual(clamped_pf.bq_sz, 2)


if __name__ == "__main__":
    unittest.main()
