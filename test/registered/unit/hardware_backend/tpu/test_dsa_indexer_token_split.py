"""DSA indexer token split (always on with attention TP > 1), host-side logic without a TPU.

The windowed indexer kernel is checked bit for bit against the unsplit one on
TPU in test/registered/tpu/unit/test_dsa_index_topk.py. These cover the rest:
which batches split and into how many rows per rank, and the all-reduce that
puts the ranks' row slices together in rank order (T=4096 at TP8 and TP32,
the 4096-token prefill bucket of Kimi-K3.1).
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import functools
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.attention_pallas_mla_sparse import (
    TpuPallasSparseMlaAttnBackend,
    _assemble_split_rows,
)


def _split_rows(num_tokens, tp):
    """Rows per rank as the backend computes them: ceil(T / tp), rounded up to 8."""
    rows = -(-num_tokens // tp)
    return -(-rows // 8) * 8


def _simulate_all_reduce(slices, tp):
    """Run _assemble_split_rows on every rank with a summing all-reduce."""
    bufs = []
    for r in range(tp):
        _assemble_split_rows(
            slices[r], torch.tensor(r), tp, lambda t: (bufs.append(t), t)[1]
        )
    total = sum(bufs)
    return [
        _assemble_split_rows(slices[r], torch.tensor(r), tp, lambda t: total.clone())
        for r in range(tp)
    ]


class TestAssembleSplitRows(CustomTestCase):
    def test_assembly(self):
        # (T, tp, topk): the 4096-token prefill bucket at TP8 and TP32 (topk
        # 256 instead of 2048 keeps the 32-rank simulation small; the layout
        # does not depend on the width), and T=200 at tp=4, whose 56-row
        # windows put the last one 24 rows past T.
        for num_tokens, tp, topk in ((4096, 8, 256), (4096, 32, 256), (200, 4, 128)):
            g = torch.Generator().manual_seed(num_tokens * 100 + tp)
            rows = _split_rows(num_tokens, tp)
            # -1 padding included; window rows past T are all -1.
            full = torch.randint(-1, num_tokens, (tp * rows, topk), generator=g)
            full = full.to(torch.int32)
            full[num_tokens:] = -1
            outs = _simulate_all_reduce(list(full.view(tp, rows, topk)), tp)
            for r, out in enumerate(outs):
                with self.subTest(T=num_tokens, tp=tp, rank=r):
                    self.assertEqual(out.dtype, torch.int32)
                    self.assertTrue(torch.equal(out, full))


class _Mode:
    def __init__(self, extend):
        self.extend = extend

    def is_extend_or_draft_extend_or_mixed(self):
        return self.extend


class TestSplitRows(CustomTestCase):
    def _backend(self, tp, min_tokens=1024, decode_query_size=1):
        backend = TpuPallasSparseMlaAttnBackend.__new__(TpuPallasSparseMlaAttnBackend)
        backend._idx_split_group = SimpleNamespace(world_size=tp)
        backend._idx_split_size = tp
        backend._idx_split_min_tokens = max(min_tokens, 32 * tp)
        backend.forward_metadata = SimpleNamespace(decode_query_size=decode_query_size)
        return backend

    def _rows(self, backend, num_tokens, extend=True):
        batch = SimpleNamespace(forward_mode=_Mode(extend))
        return backend._indexer_split_rows(batch, num_tokens)

    def test_prefill_buckets(self):
        # The 93L TP32 run: 4096 -> 128 rows per rank, 1024 -> 32.
        self.assertEqual(self._rows(self._backend(32), 4096), 128)
        self.assertEqual(self._rows(self._backend(32), 1024), 32)
        # 13L TP8: 4096 -> 512 rows per rank; no cap, so 8192 -> 1024.
        self.assertEqual(self._rows(self._backend(8), 4096), 512)
        self.assertEqual(self._rows(self._backend(8), 8192), 1024)

    def test_unsplit_batches(self):
        backend = self._backend(32)
        self.assertEqual(self._rows(backend, 4096, extend=False), 0)  # decode
        self.assertEqual(self._rows(backend, 512), 0)  # below 1024 tokens
        verify = self._backend(32, decode_query_size=8)
        self.assertEqual(self._rows(verify, 4096), 0)

    def test_pooled_verify_splits_by_whole_requests(self):
        # GLM-5.3-Flash verify at TP8: 4 rows per request, windows of whole
        # requests and at least 9 rows; fewer than two full windows stay unsplit.
        backend = self._backend(8, decode_query_size=4)
        backend._kpool = 4
        for num_tokens, rows in (
            (128, 16),
            (112, 16),
            (96, 12),
            (64, 12),
            (32, 12),
            (24, 12),
            (16, 0),
            (4, 0),
        ):
            with self.subTest(T=num_tokens):
                self.assertEqual(self._rows(backend, num_tokens, extend=False), rows)
        backend.forward_metadata.decode_query_size = 8
        self.assertEqual(self._rows(backend, 256, extend=False), 32)
        self.assertEqual(self._rows(backend, 32, extend=False), 16)
        self.assertEqual(self._rows(backend, 24, extend=False), 0)
        backend.forward_metadata.decode_query_size = 2
        self.assertEqual(self._rows(backend, 64, extend=False), 10)

    def test_unpooled_verify_stays_unsplit(self):
        backend = self._backend(8, decode_query_size=4)
        backend._kpool = 1
        self.assertEqual(self._rows(backend, 128, extend=False), 0)

    def test_off_without_a_group(self):
        backend = self._backend(32)
        backend._idx_split_group = None
        self.assertEqual(self._rows(backend, 4096), 0)
        # Built without __init__ at all (as other tests do): no split.
        bare = TpuPallasSparseMlaAttnBackend.__new__(TpuPallasSparseMlaAttnBackend)
        self.assertEqual(self._rows(bare, 4096), 0)


class TestVerifySplitOp(CustomTestCase):
    """A pooled verify batch reaches the split op with its rows per request."""

    def test_verify_rows_go_to_the_split_op(self):
        num_tokens, rows, n_pick = 96, 12, 512
        split_op = MagicMock(return_value=torch.zeros(rows, n_pick, dtype=torch.int32))
        backend = SimpleNamespace(
            _idx_split_group=SimpleNamespace(world_size=8, all_reduce=lambda t: t),
            _idx_split_size=8,
            _kpool=4,
            _topk=2048,
            _kpool_width=2051,
            _dcp=1,
            raw_ring_pages_cnt=0,
            _index_topk_split_op=split_op,
            _kpool_expand_op=MagicMock(return_value="rows"),
            forward_metadata=SimpleNamespace(
                kv_lens="kv_lens",
                page_indices="page_indices",
                cu_q_lens="cu_q_lens",
                distribution="distribution",
                decode_query_size=4,
                segments="all",
            ),
            token_to_kv_pool=SimpleNamespace(
                get_index_key_cache=lambda layer_id: f"index{layer_id}",
                get_kpool_raw_cache=lambda layer_id: f"raw{layer_id}",
            ),
        )
        for name in (
            "_kv_lens",
            "_raw_ring_args",
            "_context_split_applies",
            "_indexer_split_rows",
            "_verify_split_rows",
            "_attention_split_rows",
            "_index_topk_kpool_token_split",
        ):
            setattr(
                backend,
                name,
                functools.partial(
                    getattr(TpuPallasSparseMlaAttnBackend, name), backend
                ),
            )
        q = torch.zeros(num_tokens, 1)
        with patch(
            "sglang.srt.layers.dp_attention._rank_tensor",
            return_value=torch.tensor(0),
        ):
            out = TpuPallasSparseMlaAttnBackend.index_topk_kpool(
                backend,
                forward_batch=SimpleNamespace(
                    spec_info=None, forward_mode=SimpleNamespace()
                ),
                layer_id=2,
                query=q,
                key=q,
                gate=q,
                head_weights=q,
                ape=q,
                weight_scale=1.0,
                kpool=4,
            )
        self.assertEqual(out, "rows")
        args = split_op.call_args.args
        # (..., max_query_length, row_count, raw_ring_pages_cnt, decode_query_size)
        self.assertEqual(args[-4:], (4, rows, 0, 4))
        picked = backend._kpool_expand_op.call_args.args[0]
        self.assertEqual(tuple(picked.shape), (num_tokens, n_pick))


class TestVerifyContextSplitOp(CustomTestCase):
    """With the context split ops built, a pooled verify batch scores this
    rank's page slices, all-reduces the packed candidates and merges them."""

    cu_q_lens = torch.arange(0, 49, 4, dtype=torch.int32)  # 12 slots x 4 rows

    def _backend(self, dcp=1, ranges_op=None):
        packed = torch.ones(12 + 8 - 1, 4, 2, 512, dtype=torch.int32)
        backend = SimpleNamespace(
            _idx_split_group=SimpleNamespace(
                world_size=8, all_reduce=MagicMock(side_effect=lambda t: 8 * t)
            ),
            _idx_split_size=8,
            _kpool=4,
            _topk=2048,
            _kpool_width=2051,
            _dcp=dcp,
            page_size=128,
            raw_ring_pages_cnt=0,
            _kpool_context_ops=(
                MagicMock(return_value="bounds"),
                MagicMock(return_value=packed),
                MagicMock(return_value="rows"),
            ),
            _kpool_context_ranges_op=ranges_op,
            forward_metadata=SimpleNamespace(
                kv_lens="kv_lens",
                page_indices="page_indices",
                cu_q_lens=self.cu_q_lens,
                distribution="distribution",
                decode_query_size=4,
                segments="all",
                context_split_bounds=None,
                context_split_ranges=None,
            ),
            token_to_kv_pool=SimpleNamespace(
                get_index_key_cache=lambda layer_id: f"index{layer_id}",
                get_kpool_raw_cache=lambda layer_id: f"raw{layer_id}",
            ),
        )
        for name in (
            "_kv_lens",
            "_raw_ring_args",
            "_context_split_applies",
            "_indexer_split_rows",
            "_index_topk_kpool_context_split",
            "_gather_context_slices",
        ):
            setattr(
                backend,
                name,
                functools.partial(
                    getattr(TpuPallasSparseMlaAttnBackend, name), backend
                ),
            )
        return backend

    def _layer(self, backend, layer_id, rank=3):
        q = torch.zeros(48, 1)
        with patch(
            "sglang.srt.layers.dp_attention._rank_tensor",
            return_value=torch.tensor(rank),
        ):
            return TpuPallasSparseMlaAttnBackend.index_topk_kpool(
                backend,
                forward_batch=SimpleNamespace(
                    spec_info=None, forward_mode=SimpleNamespace()
                ),
                layer_id=layer_id,
                query=q,
                key=q,
                gate=q,
                head_weights=q,
                ape=q,
                weight_scale=1.0,
                kpool=4,
            )

    def test_verify_splits_the_context(self):
        backend = self._backend()
        bounds_op, split_op, merge_op = backend._kpool_context_ops
        self.assertEqual(self._layer(backend, 2), "rows")
        self.assertEqual(self._layer(backend, 5), "rows")
        # The bounds are built once per forward, for 8 ranks of 128-token pages,
        # pools of 4 tokens and 4 rows per request.
        bounds_op.assert_called_once_with("kv_lens", "distribution", 8, 128, 4, 4)
        args = split_op.call_args.args
        self.assertEqual(args[5:7], ("raw5", "index5"))
        self.assertEqual(args[11], "bounds")
        self.assertEqual(args[12].dtype, torch.int32)
        self.assertEqual(args[12].tolist(), [3])
        # (..., max_query_length, raw_ring_pages_cnt, decode_query_size)
        self.assertEqual(args[-3:], (4, 0, 4))
        merge_args = merge_op.call_args.args
        self.assertTrue(torch.equal(merge_args[0], 8 * split_op.return_value))
        self.assertIs(merge_args[3], self.cu_q_lens)
        self.assertEqual(
            merge_args[1:3] + merge_args[4:],
            ("bounds", "kv_lens", "distribution", 2048, 4, 2051),
        )
        # Verify rows are not also split by rows.
        self.assertEqual(backend._indexer_split_rows(None, 48), 0)

    def test_world_group_gathers_each_ranks_slots(self):
        # An attention-TP group that spans the world moves the packed slots
        # with the one-shot slot gather, not the all-reduce; the ranks' slot
        # ranges are built once per forward from the bounds.
        ranges_op = MagicMock(return_value="ranges")
        backend = self._backend(ranges_op=ranges_op)
        _, split_op, merge_op = backend._kpool_context_ops
        with patch(
            "sglang_tpu.oneshot_collectives.oneshot_slot_gather",
            side_effect=lambda t, ranges, rank_input, world_size: 2 * t,
        ) as gather:
            self.assertEqual(self._layer(backend, 2), "rows")
            self.assertEqual(self._layer(backend, 5), "rows")
        ranges_op.assert_called_once_with("bounds")
        backend._idx_split_group.all_reduce.assert_not_called()
        args, kwargs = gather.call_args
        self.assertIs(args[0], split_op.return_value)
        self.assertEqual(args[1], "ranges")
        self.assertEqual(kwargs["rank_input"].tolist(), [3])
        self.assertEqual(kwargs["world_size"], 8)
        merged = merge_op.call_args.args[0]
        self.assertTrue(torch.equal(merged, 2 * split_op.return_value))

    def test_dcp_keeps_the_row_split(self):
        self.assertFalse(self._backend(dcp=8)._context_split_applies(48))

    def test_needs_decode_query_size_rows_per_slot(self):
        backend = self._backend()
        self.assertTrue(backend._context_split_applies(48))
        self.assertFalse(backend._context_split_applies(40))
        backend.forward_metadata.decode_query_size = 1
        self.assertFalse(backend._context_split_applies(12))


if __name__ == "__main__":
    unittest.main()
