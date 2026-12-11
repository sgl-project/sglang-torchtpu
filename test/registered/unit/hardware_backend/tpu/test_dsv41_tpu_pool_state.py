# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the DeepSeek-V4.1 TPU KV pool's direct_compile state.

The direct tracer lifts the pool through get_state() and swaps in placeholders
with set_state(); any buffer the forward reads outside that list enters the trace
as an unregistered device tensor. Guards that every kernel accessor reads from the
state, and that set_state() rebinds what the accessors return.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

import unittest

import torch

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.models.deepseek_v41.memory_pool import DSV41TPUTokenToKVPool

RATIOS = [0, 0] + [2] * 18 + [1] * 20
SOURCES = [2, 8, 14, 20]


def _make_pool(testcase: unittest.TestCase) -> DSV41TPUTokenToKVPool:
    from sglang.srt.runtime_context import get_context

    override = get_context().override_server_args(page_size=256)
    override.install()
    testcase.addCleanup(override.restore)
    return DSV41TPUTokenToKVPool(
        max_num_reqs=4,
        num_req_slots=5,
        swa_size=1024,
        c4_size=0,
        c128_size=0,
        c4_state_pool_size=0,
        c128_state_pool_size=0,
        page_size=256,
        swa_page_size=256,
        sliding_window=128,
        dtype=torch.bfloat16,
        c4_state_dtype=torch.float32,
        c128_state_dtype=torch.float32,
        qk_nope_head_dim=448,
        qk_rope_head_dim=64,
        indexer_head_dim=128,
        layer_num=len(RATIOS),
        device="cpu",
        enable_memory_saver=False,
        compression_ratios=RATIOS,
        start_layer=0,
        end_layer=len(RATIOS),
        kv_source_layers=SOURCES,
        full_size=4096,
    )


def _accessor_roots(pool: DSV41TPUTokenToKVPool) -> list[torch.Tensor]:
    """Every root base tensor the V4.1 attention backend reads/writes."""
    roots = [pool.get_swa_root(layer) for layer in range(len(RATIOS))]
    for source in SOURCES:
        roots.extend(pool.get_main_kv_roots(source))
        roots.append(pool.get_index_k_root(source))
    for source in SOURCES:
        if RATIOS[source] == 2:
            state = pool.get_attention_compress_states(source)
            roots.append(state.state_buffer)
    return roots


def _accessor_views(pool: DSV41TPUTokenToKVPool) -> list[torch.Tensor]:
    """Derived flat/64-token views read by the V4.1 attention backend and spec workers."""
    views = [pool.get_swa_pages(layer) for layer in range(len(RATIOS))]
    views.extend(pool.get_swa_raw_buffer(layer) for layer in range(len(RATIOS)))
    views.extend(pool._swa_storage().kv_buffer)
    if pool.request_window is not None:
        views.extend(pool.request_window.buffer(layer) for layer in range(len(RATIOS)))
    for kv_pool in pool.kv_pools.values():
        if kv_pool is not None:
            views.extend(kv_pool.kv_buffer)
            views.extend(kv_pool.scale_buffer)
    for index_pool in pool.index_pools.values():
        views.extend(index_pool.index_k_with_scale_buffer)
    for source in SOURCES:
        views.extend(pool.get_main_kv(source))
        views.append(pool.get_index_k(source))
    return views


class TestDSV41TPUPoolState(CustomTestCase):
    def setUp(self):
        self.pool = _make_pool(self)

    def test_registered_index_bytes_per_full_page(self):
        """Transfer registration addresses the kernel's packed keys by full page."""
        ptrs, sizes, item_sizes = self.pool.get_contiguous_buf_infos()
        regions = dict(zip(ptrs, zip(sizes, item_sizes)))
        for source in SOURCES:
            keys = self.pool.get_index_k(source)
            # 8-row TPU tile alignment per full page: 72 rows (r=1) or 40 rows (r=2).
            full_page_bytes = {1: 36_864, 2: 20_480}[RATIOS[source]]
            with self.subTest(layer=source):
                self.assertEqual(
                    regions[keys.data_ptr()], (keys.nbytes, full_page_bytes)
                )

    def test_state_covers_every_accessor_tensor(self):
        state_ids = {id(t) for t in self.pool.get_state()}
        missing_roots = [
            t.shape for t in _accessor_roots(self.pool) if id(t) not in state_ids
        ]
        self.assertEqual(missing_roots, [])
        missing_view_bases = [
            v.shape for v in _accessor_views(self.pool) if id(v._base) not in state_ids
        ]
        self.assertEqual(missing_view_bases, [])

    def test_state_is_base_tensors_in_a_fixed_order(self):
        first = self.pool.get_state()
        self.assertTrue(all(t._base is None for t in first))
        self.assertEqual(len({id(t) for t in first}), len(first))
        self.assertEqual([id(t) for t in first], [id(t) for t in self.pool.get_state()])

    def test_set_state_rebinds_the_accessors(self):
        replacement = [torch.ones_like(t) for t in self.pool.get_state()]
        self.pool.set_state(replacement)
        replacement_ids = {id(t) for t in replacement}
        self.assertEqual(
            [id(t) for t in self.pool.get_state()], [id(t) for t in replacement]
        )
        self.assertTrue(
            all(id(t) in replacement_ids for t in _accessor_roots(self.pool))
        )
        self.assertTrue(
            all(id(v._base) in replacement_ids for v in _accessor_views(self.pool))
        )
        # TPUPairStatePool.get_state_by_state_loc also reads from the rebound root.
        for source in SOURCES:
            if RATIOS[source] == 2:
                state = self.pool.get_attention_compress_states(source)
                self.assertIn(id(state.state_buffer), replacement_ids)
                got = state.get_state_by_state_loc(torch.tensor([0], dtype=torch.int64))
                self.assertTrue(torch.all(got.kv_score == 1.0))

    def test_slot_clear_never_writes_pair_state(self):
        """Ratio-2 pair state lives in TPUPairStatePool.state_buffer, which is
        never eagerly cleared: an eager write would move the buffer Raiden
        registered, and _pair_partners routes every read a reused slot could
        see to the -1 sentinel. The bucketed slot clear and its precompile skip
        it (and never touch kv_score_buffer, which raises after init)."""
        from sglang_tpu.models.deepseek_v41.memory_pool import TPUPairStatePool

        pools = [
            p for p in self.pool.compress_state_pools if isinstance(p, TPUPairStatePool)
        ]
        self.assertTrue(pools)
        self.assertIsNone(self.pool._ring_pools())
        for pool in pools:
            pool.state_buffer.fill_(7.0)
        buffers = [pool.state_buffer for pool in pools]
        self.pool.clear_request_slots([3, 1, 4])
        self.pool.precompile_request_slot_clear()
        for pool, buffer in zip(pools, buffers):
            self.assertIs(pool.state_buffer, buffer)
            self.assertTrue(torch.all(buffer == 7.0))

    def test_set_state_rejects_a_wrong_length(self):
        with self.assertRaises(ValueError):
            self.pool.set_state(self.pool.get_state()[:-1])

    def test_request_window_state_and_non_256_chunk_alignment(self):
        """Encoder SWA replay request_window exposes 256-token k_pages roots cleanly."""
        from sglang.srt.runtime_context import get_context

        override = get_context().override_server_args(
            page_size=256,
            chunked_prefill_size=384,  # non-multiple of 256 -> rounds up to 256-token root
            enable_encoder_swa_bounded_replay=True,
        )
        override.install()
        self.addCleanup(override.restore)
        rw_pool = DSV41TPUTokenToKVPool(
            max_num_reqs=4,
            num_req_slots=5,
            swa_size=0,
            c4_size=0,
            c128_size=0,
            c4_state_pool_size=0,
            c128_state_pool_size=0,
            page_size=256,
            swa_page_size=256,
            sliding_window=128,
            dtype=torch.bfloat16,
            c4_state_dtype=torch.float32,
            c128_state_dtype=torch.float32,
            qk_nope_head_dim=448,
            qk_rope_head_dim=64,
            indexer_head_dim=128,
            layer_num=len(RATIOS),
            device="cpu",
            enable_memory_saver=False,
            compression_ratios=RATIOS,
            start_layer=0,
            end_layer=len(RATIOS),
            kv_source_layers=SOURCES,
            full_size=4096,
        )
        self.assertIsNotNone(rw_pool.request_window)
        self.assertIsNone(rw_pool.swa_kv_pool)
        state = rw_pool.get_state()
        self.assertTrue(all(t._base is None for t in state))
        state_ids = {id(t) for t in state}
        self.assertEqual(
            [t.shape for t in _accessor_roots(rw_pool) if id(t) not in state_ids], []
        )
        self.assertEqual(
            [v.shape for v in _accessor_views(rw_pool) if id(v._base) not in state_ids],
            [],
        )
        # set_state() must rebind request_window views (including get_swa_raw_buffer).
        replacement = [torch.ones_like(t) for t in state]
        rw_pool.set_state(replacement)
        replacement_ids = {id(t) for t in replacement}
        self.assertTrue(
            all(id(v._base) in replacement_ids for v in _accessor_views(rw_pool))
        )
        rw_pool.set_state(state)
        # Encoder-replay SWA buffers must also be exposed to Raiden / P/D transfer.
        raiden_swa = rw_pool.raiden_swa_buffers()
        self.assertEqual(len(raiden_swa), len(RATIOS))
        self.assertEqual(
            [id(t) for t in raiden_swa],
            [id(t) for t in rw_pool.request_window.state.k_pages],
        )
        ptrs, lens, item_lens = rw_pool.get_state_buf_infos()
        self.assertEqual(ptrs, [t.data_ptr() for t in raiden_swa])
        self.assertEqual(lens, [t.nbytes for t in raiden_swa])
        self.assertEqual(item_lens, [t[0].nbytes for t in raiden_swa])


if __name__ == "__main__":
    unittest.main()
