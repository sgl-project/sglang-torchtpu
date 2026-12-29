"""DSA attention token split (SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT), host side.

Which batches split; index_topk keeping a rank's rows local; and the
all-to-all layout with the ranks simulated as threads: each window op gets its
window's queries for every head, its rows and the window's cu_q_lens, and each
rank ends with its heads' outputs for every token; with
SGLANG_TPU_DSA_TOKEN_SPLIT_FUSED_QUERY, the page-sharded split given
build_padded_query's whole query attends the same queries. The kernels on hardware:
test/registered/tpu/unit/test_{oneshot_all_to_all,mla_sparse_prefill_window,
mla_sparse_kernel_paths}.py.
"""

from sglang.test.ci.ci_register import register_cpu_ci, register_tpu_ci

# The q-block gate test needs JAX: it skips on the CPU runner and runs in the
# TPU unit suite.
register_cpu_ci(est_time=20, suite="base-a-test-cpu")
register_tpu_ci(est_time=20, suite="stage-a-test-tpu-unit", chips=1)

import importlib.util
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.attention_pallas_mla import TpuPallasMlaAttnBackend
from sglang_tpu.attention_pallas_mla_sparse import TpuPallasSparseMlaAttnBackend

_HAS_JAX = importlib.util.find_spec("jax") is not None


def _split_rows(num_tokens, tp):
    """Rows per rank as the backend computes them: ceil(T / tp), rounded up to 8."""
    rows = -(-num_tokens // tp)
    return -(-rows // 8) * 8


class _Mode:
    def __init__(self, extend=True, verify=False):
        self.extend, self.verify = extend, verify

    def is_extend_or_draft_extend_or_mixed(self):
        return self.extend and not self.verify

    def is_extend_without_speculative(self):
        return self.extend and not self.verify


def _backend(tp, *, pages_per_seq=1089, qblock_op=True, split=True, dqs=1):
    """A backend as the K3.1 recipe sets it up (139264 context, the q-block
    flag on), built without __init__."""
    backend = TpuPallasSparseMlaAttnBackend.__new__(TpuPallasSparseMlaAttnBackend)
    backend._idx_split_group = SimpleNamespace(world_size=tp)
    backend._idx_split_size = tp
    backend._idx_split_min_tokens = max(1024, 32 * tp)
    backend._attn_split_world = tp if split else 0
    backend._index_shards = 1
    backend._prefill_op = object() if qblock_op else None
    backend._dcp = 1
    backend.page_size = 128
    backend.forward_metadata = SimpleNamespace(
        decode_query_size=dqs,
        page_indices=torch.zeros(8 * pages_per_seq, dtype=torch.int32),
        cu_q_lens=torch.zeros(9, dtype=torch.int32),
        distribution=torch.zeros(3, dtype=torch.int32),
        segments="mixed",
    )
    return backend


def _rows(backend, num_tokens, **mode):
    batch = SimpleNamespace(forward_mode=_Mode(**mode))
    return backend._attention_split_rows(batch, num_tokens)


class TestAttentionSplitRows(CustomTestCase):
    def test_per_query_prefill_splits(self):
        # Without the q-block flag every prefill batch is attended per query.
        self.assertEqual(_rows(_backend(32, qblock_op=False), 4096), 128)
        self.assertEqual(_rows(_backend(32, qblock_op=False), 1024), 32)
        self.assertEqual(_rows(_backend(8, qblock_op=False), 4096), 512)

    def test_unsplit_batches(self):
        self.assertEqual(_rows(_backend(32), 4096, extend=False), 0)  # decode
        self.assertEqual(_rows(_backend(32), 4096, verify=True), 0)
        self.assertEqual(_rows(_backend(32, dqs=8), 4096), 0)
        self.assertEqual(_rows(_backend(32), 512), 0)  # indexer unsplit
        self.assertEqual(_rows(_backend(32, split=False), 4096), 0)  # flag off
        bare = TpuPallasSparseMlaAttnBackend.__new__(TpuPallasSparseMlaAttnBackend)
        self.assertEqual(_rows(bare, 4096), 0)

    def test_rows_that_leave_the_layer(self):
        # MTP top-k sharing and the top-k capturer need every token's rows.
        backend = _backend(32, qblock_op=False)
        seed = SimpleNamespace(dsa_seed_topk_capture=torch.zeros(1))
        for batch in (
            SimpleNamespace(forward_mode=_Mode(), reuse_dsa_topk_indices=True),
            SimpleNamespace(forward_mode=_Mode(), spec_info=seed),
        ):
            self.assertEqual(backend._attention_split_rows(batch, 4096), 0)
        with mock.patch(
            "sglang.srt.state_capturer.indexer_topk.get_global_indexer_capturer",
            lambda: object(),
        ):
            self.assertEqual(_rows(backend, 4096), 0)


@unittest.skipUnless(_HAS_JAX, "requires JAX")
class TestAttentionSplitRowsQblockGate(CustomTestCase):
    def test_gate(self):
        # 1089 pages (139264 context): the q-block kernel never takes these.
        self.assertEqual(_rows(_backend(32), 4096), 128)
        # 256 pages (32K context): it attends them, unless the flag is off.
        self.assertEqual(_rows(_backend(32, pages_per_seq=256), 4096), 0)
        backend = _backend(32, pages_per_seq=256, qblock_op=False)
        self.assertEqual(_rows(backend, 4096), 128)
        # Past the cut, a live-page bound covering the whole table makes the
        # q-block kernel take every batch; a smaller one switches at run time,
        # so the batch still splits.
        backend = _backend(32, pages_per_seq=720)
        backend._qblock_live_pages = 720
        self.assertEqual(_rows(backend, 4096), 0)
        backend._qblock_live_pages = 256
        self.assertEqual(_rows(backend, 4096), 128)


class TestAttentionSplitNeedsTheIndexerSplit(CustomTestCase):
    def test_flag_without_a_plain_indexer_split_raises(self):
        from sglang_tpu.envs import envs as tpu_envs

        # Attention TP 1 (no indexer split), and the pooled indexer's split.
        for kpool, group, size in ((1, None, 1), (4, SimpleNamespace(), 4)):
            backend = _backend(size)
            backend._kpool, backend._idx_split_group = kpool, group
            with (
                tpu_envs.SGLANG_TPU_ENABLE_DSA_ATTENTION_TOKEN_SPLIT.override(True),
                mock.patch("torch.distributed.get_world_size", return_value=4),
                mock.patch("torch.distributed.get_rank", return_value=0),
                mock.patch(
                    "sglang.srt.runtime_context.get_parallel",
                    return_value=SimpleNamespace(attn_tp_rank=0),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "plain DSA"):
                    backend._init_attention_token_split()


class TestLoopPrefixRegather(CustomTestCase):
    """SGLANG_TPU_GLM_LOOP_PREFIX_STASH_MIB: which later-cycle loop slots rebuild the
    paired scratch instead of keeping cycle 0's gathered Top-K rows alive."""

    TOPK, FIRST, LOOP = 2048, 26, 28  # GLM-5-1028: Top-K 2048, prelude 26, loop 28

    def _rebuilt(self, stash_mib, rows):
        backend = TpuPallasSparseMlaAttnBackend.__new__(TpuPallasSparseMlaAttnBackend)
        backend._loop_stash_bytes = None if stash_mib < 0 else stash_mib << 20
        backend._loop_first_slot = self.FIRST
        return [
            layer - self.FIRST
            for layer in range(self.FIRST, self.FIRST + self.LOOP)
            if backend._loop_prefix_regather(layer, rows, self.TOPK)
        ]

    def test_no_cap_keeps_every_slot(self):
        self.assertEqual(self._rebuilt(-1, rows=512), [])

    def test_cap_rebuilds_only_large_batches(self):
        # 8192 tokens at TP16: 512 rows x 2048 x 640 B = 640 MiB per slot, so 10240
        # MiB keeps 16 loop slots and the last 12 rebuild; at 4096 tokens all 28 fit.
        self.assertEqual(self._rebuilt(10240, rows=512), list(range(16, 28)))
        self.assertEqual(self._rebuilt(10240, rows=256), [])

    def test_zero_cap_rebuilds_every_slot(self):
        self.assertEqual(self._rebuilt(0, rows=8), list(range(self.LOOP)))


class TestIndexTopkKeepsLocalRows(CustomTestCase):
    def _index_topk(self, attention_split):
        # T=2048 at TP4: 512 rows per rank.
        backend = _backend(4, split=attention_split, qblock_op=False)
        local = torch.arange(512 * 16, dtype=torch.int32).view(512, 16)
        backend._index_topk_split_op = mock.MagicMock(return_value=local)
        backend._idx_split_group.all_reduce = mock.MagicMock(side_effect=lambda t: t)
        backend.token_to_kv_pool = mock.MagicMock()
        backend._kv_lens = lambda forward_batch: None
        backend._topk = 16
        with mock.patch(
            "sglang.srt.layers.dp_attention._rank_tensor",
            lambda axis, device: torch.tensor(1),
        ):
            out = backend.index_topk(
                forward_batch=SimpleNamespace(forward_mode=_Mode()),
                layer_id=0,
                query=torch.zeros(2048, 32, 128),
                key=torch.zeros(2048, 128),
                head_weights=torch.zeros(2048, 32),
                weight_scale=1.0,
            )
        return out, local, backend._idx_split_group.all_reduce

    def test_split_returns_this_ranks_rows(self):
        out, local, all_reduce = self._index_topk(attention_split=True)
        self.assertIs(out, local)
        all_reduce.assert_not_called()

    def test_without_it_the_rows_are_assembled(self):
        out, local, all_reduce = self._index_topk(attention_split=False)
        all_reduce.assert_called_once()
        self.assertEqual(tuple(out.shape), (2048, 16))
        self.assertTrue(torch.equal(out[512:1024], local))  # rank 1's slot


class _Ranks:
    """``world`` ranks as threads, and the all-to-all op they share."""

    def __init__(self, world):
        self.world = world
        self.local = threading.local()
        self.barrier = threading.Barrier(world)
        self.sent = [None] * world
        self.calls = 0

    def all_to_all(self, x):
        """The op's contract: [world, rows, 128]; block j goes to rank j."""
        me = self.local.rank
        assert x.shape[0] == self.world and x.shape[2] == 128, x.shape
        self.sent[me] = x.clone()
        self.barrier.wait()
        out = torch.stack([self.sent[i][me] for i in range(self.world)])
        self.barrier.wait()  # every rank has read before the next exchange
        self.calls += me == 0
        return out

    def xla_all_to_all(self, split_axis, concat_axis):
        """lax.all_to_all(tiled=True) semantics: block j along split_axis goes to
        rank j; the block from rank i lands at position i along concat_axis."""

        def op(x):
            me = self.local.rank
            assert x.shape[split_axis] % self.world == 0, (x.shape, split_axis)
            self.sent[me] = [b.clone() for b in x.chunk(self.world, dim=split_axis)]
            self.barrier.wait()
            out = torch.cat([self.sent[i][me] for i in range(self.world)], concat_axis)
            self.barrier.wait()
            self.calls += me == 0
            return out

        return op

    def run(self, fn):
        results, errors = [None] * self.world, []

        def worker(rank):
            self.local.rank = rank
            try:
                results[rank] = fn(rank)
            except BaseException as e:  # surface the first failure
                errors.append(e)
                self.barrier.abort()

        threads = [
            threading.Thread(target=worker, args=(r,)) for r in range(self.world)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]
        return results


class TestForwardMlaTokenSplit(CustomTestCase):
    # Narrow stand-ins for the 512 NoPE / 64 RoPE lanes keep 32 simulated
    # ranks light; the layout code reads the widths from the tensors.
    NOPE, ROPE, TOPK = 16, 8, 16

    def _run(self, world, num_tokens, cu_q_lens, heads=3, xla_a2a=False):
        rows = _split_rows(num_tokens, world)
        g = torch.Generator().manual_seed(world * 10_000 + num_tokens)
        ql = [
            torch.randn(num_tokens, heads, self.NOPE, generator=g) for _ in range(world)
        ]
        qpe = [
            torch.randn(num_tokens, heads, self.ROPE, generator=g) for _ in range(world)
        ]
        topk = torch.randint(-1, 1 << 17, (world * rows, self.TOPK), generator=g)
        cu_q_lens = torch.tensor(cu_q_lens, dtype=torch.int32)
        ranks, seen = _Ranks(world), {}

        def window_op(ql_w, qpe_w, *rest):
            # rest: the per-query op's arguments after q_pe; [7] is the
            # cu_kv_lens slot (the window's cu_q_lens), [12] the top-k rows.
            rank = ranks.local.rank
            seen[rank] = (ql_w, qpe_w, rest[7], rest[12])
            tokens = rank * rows + torch.arange(rows)
            return ql_w * 2 + tokens.view(-1, 1, 1).float()

        def rank_main(rank):
            backend = TpuPallasSparseMlaAttnBackend.__new__(
                TpuPallasSparseMlaAttnBackend
            )
            backend._attn_split_world = world
            backend._split_xla_a2a = xla_a2a
            backend._window_op = window_op
            args = (ql[rank], qpe[rank]) + (None,) * 6 + (cu_q_lens, None, None)
            args += (0.1, 1.0, 1.0)
            local_topk = topk[rank * rows : (rank + 1) * rows]
            return backend._forward_mla_token_split(args, local_topk, rows)

        with (
            mock.patch(
                "sglang_tpu.oneshot_collectives.get_oneshot_all_to_all_op",
                lambda world_size: ranks.all_to_all,
            ),
            mock.patch(
                "sglang_tpu.oneshot_collectives.get_xla_all_to_all_op",
                lambda world_size, split_axis, concat_axis: ranks.xla_all_to_all(
                    split_axis, concat_axis
                ),
            ),
            mock.patch(
                "sglang.srt.layers.dp_attention._rank_tensor",
                lambda axis, device: torch.tensor(ranks.local.rank),
            ),
        ):
            outs = ranks.run(rank_main)

        self.assertEqual(ranks.calls, 2)  # queries out, outputs back
        pad = (0, 0, 0, 0, 0, 0, 0, world * rows - num_tokens)
        all_ql = torch.nn.functional.pad(torch.stack(ql, 1), pad)
        all_qpe = torch.nn.functional.pad(torch.stack(qpe, 1), pad)
        tokens = torch.arange(num_tokens).view(-1, 1, 1).float()
        for rank in range(world):
            ql_w, qpe_w, window_cu, topk_w = seen[rank]
            win = slice(rank * rows, (rank + 1) * rows)
            with self.subTest(world=world, T=num_tokens, rank=rank):
                # Its window, every rank's heads in rank order.
                self.assertTrue(torch.equal(ql_w, all_ql[win].flatten(1, 2)))
                self.assertTrue(torch.equal(qpe_w, all_qpe[win].flatten(1, 2)))
                self.assertTrue(torch.equal(topk_w, topk[win]))
                want_cu = (cu_q_lens - rank * rows).clamp(0, rows)
                self.assertTrue(torch.equal(window_cu, want_cu.int()))
                self.assertEqual(
                    tuple(outs[rank].shape), (num_tokens, heads, self.NOPE)
                )
                self.assertTrue(torch.equal(outs[rank], ql[rank] * 2 + tokens))

    def test_layouts(self):
        # The 4096-token bucket at TP32 (K3.1) and TP8, with requests across
        # windows and padded tokens after the last; T=200 at 4 ranks, whose
        # 56-row windows end 24 rows past T and need tile padding in the
        # all-to-all.
        self._run(32, 4096, [0, 37, 1000, 4083, 4083, 4083, 4083, 4083, 4083])
        self._run(8, 4096, [0, 3000, 4096, 4096, 4096, 4096, 4096, 4096, 4096])
        self._run(4, 200, [0, 10, 170, 170, 170])

    def test_layouts_xla_all_to_all(self):
        # SGLANG_TPU_DSA_TOKEN_SPLIT_XLA_A2A: one all-to-all each way whose
        # split / concat axes do the window <-> head relayout; same layouts.
        self._run(16, 8192, [0, 37, 1000, 8000, 8000], xla_a2a=True)
        self._run(
            8, 4096, [0, 3000, 4096, 4096, 4096, 4096, 4096, 4096, 4096], xla_a2a=True
        )
        self._run(4, 200, [0, 10, 170, 170, 170], xla_a2a=True)


class TestForwardLoopTokenSplit(CustomTestCase):
    """GLM LoopLM later cycles under the split: each rank's window op gets its
    window's queries for every head, its own cycle-0 rows, its window of the
    batch's own-window rows (-1 past T) and the window cu_q_lens."""

    NOPE, ROPE, TOPK, WIN = 16, 8, 16, 4

    def _run(self, world, num_tokens, cu_q_lens, heads=2, xla_a2a=False):
        rows = _split_rows(num_tokens, world)
        g = torch.Generator().manual_seed(world * 100 + num_tokens)
        ql = [
            torch.randn(num_tokens, heads, self.NOPE, generator=g) for _ in range(world)
        ]
        qpe = [
            torch.randn(num_tokens, heads, self.ROPE, generator=g) for _ in range(world)
        ]
        prefix = torch.randint(-1, 1 << 17, (world * rows, self.TOPK), generator=g)
        window = torch.randint(-1, 1 << 17, (num_tokens, self.WIN), generator=g)
        cu_q_lens = torch.tensor(cu_q_lens, dtype=torch.int32)
        ranks, seen = _Ranks(world), {}
        caches = (torch.zeros(1), torch.ones(1))

        def window_op(ql_w, qpe_w, *rest):
            # rest: new_kv_c, new_k_pe, cache_nope, cache_rope, prefix_nope,
            # prefix_rope, kv_lens, page_indices, cu_q_lens, attend_cu_q_lens,
            # distribution, prefix_topk, window_topk, sm_scale, k_scale
            rank = ranks.local.rank
            seen[rank] = (ql_w, qpe_w, rest[4:6], rest[8], rest[9], rest[11], rest[12])
            tokens = rank * rows + torch.arange(rows)
            return ql_w * 2 + tokens.view(-1, 1, 1).float()

        def rank_main(rank):
            backend = TpuPallasSparseMlaAttnBackend.__new__(
                TpuPallasSparseMlaAttnBackend
            )
            backend._attn_split_world = world
            backend._split_xla_a2a = xla_a2a
            args = (ql[rank], qpe[rank]) + (None,) * 6 + (cu_q_lens, None, None)
            args += (0.1, None, None)
            return backend._forward_loop_token_split(
                args,
                prefix_caches=caches,
                prefix_rows=prefix[rank * rows : (rank + 1) * rows],
                window_rows=window,
                rows=rows,
            )

        with (
            mock.patch(
                "sglang_tpu.oneshot_collectives.get_oneshot_all_to_all_op",
                lambda world_size: ranks.all_to_all,
            ),
            mock.patch(
                "sglang_tpu.oneshot_collectives.get_xla_all_to_all_op",
                lambda world_size, split_axis, concat_axis: ranks.xla_all_to_all(
                    split_axis, concat_axis
                ),
            ),
            mock.patch(
                "sglang.srt.layers.dp_attention._rank_tensor",
                lambda axis, device: torch.tensor(ranks.local.rank),
            ),
            mock.patch(
                "sglang_tpu.attention_pallas_mla_sparse._build_loop_dual_bank_variant_op",
                lambda variant, live_pages=0: window_op,
            ),
        ):
            outs = ranks.run(rank_main)

        pad = (0, 0, 0, 0, 0, 0, 0, world * rows - num_tokens)
        all_ql = torch.nn.functional.pad(torch.stack(ql, 1), pad)
        all_qpe = torch.nn.functional.pad(torch.stack(qpe, 1), pad)
        window = torch.nn.functional.pad(
            window, (0, 0, 0, world * rows - num_tokens), value=-1
        )
        tokens = torch.arange(num_tokens).view(-1, 1, 1).float()
        for rank in range(world):
            ql_w, qpe_w, prefix_caches, full_cu, window_cu, prefix_w, window_w = seen[
                rank
            ]
            win = slice(rank * rows, (rank + 1) * rows)
            with self.subTest(world=world, T=num_tokens, rank=rank):
                self.assertTrue(torch.equal(ql_w, all_ql[win].flatten(1, 2)))
                self.assertTrue(torch.equal(qpe_w, all_qpe[win].flatten(1, 2)))
                self.assertIs(prefix_caches[0], caches[0])
                self.assertTrue(torch.equal(full_cu, cu_q_lens))
                want_cu = (cu_q_lens - rank * rows).clamp(0, rows)
                self.assertTrue(torch.equal(window_cu, want_cu.int()))
                self.assertTrue(torch.equal(prefix_w, prefix[win]))
                self.assertTrue(torch.equal(window_w, window[win]))
                self.assertTrue(torch.equal(outs[rank], ql[rank] * 2 + tokens))

    def test_layouts(self):
        # TP16 at the 4096 bucket (256 rows per rank), and 56-row windows at
        # 4 ranks that end 24 rows past T=200.
        self._run(16, 4096, [0, 37, 1000, 4083, 4083])
        self._run(4, 200, [0, 10, 170, 170, 170])

    def test_layouts_xla_all_to_all(self):
        self._run(16, 8192, [0, 37, 1000, 8000, 8000], xla_a2a=True)
        self._run(4, 200, [0, 10, 170, 170, 170], xla_a2a=True)


class TestKvShardSplitPaddedQuery(CustomTestCase):
    # Narrow stand-ins for 512 NoPE / 64 RoPE lanes padded to 640.
    NOPE, ROPE, PAD = 16, 8, 8

    def _run(self, world, num_tokens, cu_q_lens, *, padded, loop, heads=3):
        rows = _split_rows(num_tokens, world)
        g = torch.Generator().manual_seed(world * 1000 + num_tokens)
        ql = [
            torch.randn(num_tokens, heads, self.NOPE, generator=g) for _ in range(world)
        ]
        qpe = [
            torch.randn(num_tokens, heads, self.ROPE, generator=g) for _ in range(world)
        ]
        cu_q_lens = torch.tensor(cu_q_lens, dtype=torch.int32)
        ranks, seen = _Ranks(world), {}

        def attend(q_nope, q_rope, *rest):
            seen.setdefault(ranks.local.rank, []).append((q_nope, q_rope))
            return q_nope * 2, torch.zeros(q_nope.shape[:2])

        def merge(q_nope, q_rope, *rest):
            seen[ranks.local.rank].append((q_nope, q_rope))
            return q_nope * 3

        def rank_main(rank):
            backend = TpuPallasSparseMlaAttnBackend.__new__(
                TpuPallasSparseMlaAttnBackend
            )
            backend._attn_split_world = world
            backend._split_xla_a2a = True
            backend._kv_shard_scratch_lse_op = attend
            backend._kv_shard_scratch_merge_op = merge
            backend._kv_shard_store = lambda args: torch.zeros(1)
            backend._kv_shard_scratch = lambda caches, args, **kw: (None, None)
            backend.mla_shards = world
            # unpack_window_queries' contract (checked on TPU against XLA's transpose).
            backend._window_query_unpack_op = lambda x: x.transpose(0, 1).flatten(1, 2)
            if padded:
                zeros = torch.zeros(num_tokens, heads, self.PAD)
                q = torch.cat([ql[rank], qpe[rank], zeros], dim=-1)
                head = (q, None)
            else:
                head = (ql[rank], qpe[rank])
            new_kv_c = torch.zeros(num_tokens, self.NOPE)
            args = head + (new_kv_c,) + (None,) * 3 + (torch.zeros(1),) * 2
            args += (cu_q_lens, None, torch.tensor([0, 0, 2]), 0.1, 1.0)
            local = torch.zeros(rows, 4, dtype=torch.int32)
            if not loop:
                return backend._forward_mla_kv_shard_split(args, local, rows)
            with mock.patch(
                "sglang_tpu.glm_loop_attention.loop_window_rows",
                lambda **kw: torch.zeros(num_tokens, 4, dtype=torch.int32),
            ):
                return backend._forward_loop_kv_shard_split(
                    args, prefix_caches=(None, None), prefix_rows=local, window=128,
                    rows=rows,
                )  # fmt: skip

        with (
            mock.patch(
                "sglang_tpu.oneshot_collectives.get_xla_all_to_all_op",
                lambda world_size, split_axis, concat_axis: ranks.xla_all_to_all(
                    split_axis, concat_axis
                ),
            ),
            mock.patch(
                "sglang.srt.layers.dp_attention._rank_tensor",
                lambda axis, device: torch.tensor(ranks.local.rank),
            ),
        ):
            outs = ranks.run(rank_main)
        return outs, seen

    def _check(self, world, num_tokens, cu_q_lens, loop):
        plain, seen_plain = self._run(
            world, num_tokens, cu_q_lens, padded=False, loop=loop
        )
        padded, seen_padded = self._run(
            world, num_tokens, cu_q_lens, padded=True, loop=loop
        )
        for rank in range(world):
            with self.subTest(world=world, T=num_tokens, loop=loop, rank=rank):
                self.assertTrue(torch.equal(padded[rank], plain[rank]))
                calls = zip(seen_padded[rank], seen_plain[rank], strict=True)
                for (nope_p, rope_p), (nope, rope) in calls:
                    self.assertTrue(torch.equal(nope_p, nope))
                    self.assertTrue(torch.equal(rope_p[..., : self.ROPE], rope))
                    self.assertEqual(rope_p.shape[-1], self.ROPE + self.PAD)
                    self.assertFalse(rope_p[..., self.ROPE :].any())

    def test_first_cycle(self):
        self._check(16, 8192, [0, 37, 1000, 8000, 8000], loop=False)
        self._check(4, 200, [0, 10, 170, 170, 170], loop=False)

    def test_later_cycle_dual_bank(self):
        self._check(16, 8192, [0, 37, 1000, 8000, 8000], loop=True)
        self._check(4, 200, [0, 10, 170, 170, 170], loop=True)


class TestMlaKernelArgsPaddedQuery(CustomTestCase):
    def test_padded_query_rides_whole(self):
        backend = TpuPallasSparseMlaAttnBackend.__new__(TpuPallasSparseMlaAttnBackend)
        layer = SimpleNamespace(v_head_dim=16)
        q = torch.randn(10, 3, 32)
        q_rope = q[..., 16:24]
        seen = {}

        def base_args(self, *, q, k, layer, forward_batch, q_rope, k_rope):
            seen["q"], seen["q_rope"] = q, q_rope
            return (q, q_rope, "kv_c", "k_pe", "rest")

        with mock.patch.object(TpuPallasMlaAttnBackend, "_mla_kernel_args", base_args):
            args = backend._mla_kernel_args(
                q=q, k=None, layer=layer, forward_batch=None, q_rope=q_rope, k_rope=None
            )
            plain = backend._mla_kernel_args(
                q=q[..., :16], k=None, layer=layer, forward_batch=None, q_rope=q_rope,
                k_rope=None,
            )  # fmt: skip
        self.assertTrue(torch.equal(args[0], q))
        self.assertIsNone(args[1])
        self.assertEqual(args[2:], ("kv_c", "k_pe", "rest"))
        self.assertTrue(torch.equal(plain[0], q[..., :16]))
        self.assertIs(plain[1], q_rope)

    def test_unsharded_ops_keep_the_rope_slot(self):
        """Under the prefill fused query the unsharded ops read args[0] whole and
        args[1] fills their q_pe slot."""
        backend = TpuPallasSparseMlaAttnBackend.__new__(TpuPallasSparseMlaAttnBackend)
        backend._fused_q_min_rows = 4
        layer = SimpleNamespace(v_head_dim=16)
        q = torch.randn(10, 3, 32)
        q_rope = q[..., 16:24]

        def base_args(self, *, q, k, layer, forward_batch, q_rope, k_rope):
            return (q, q_rope, "kv_c", "k_pe", "rest")

        with mock.patch.object(TpuPallasMlaAttnBackend, "_mla_kernel_args", base_args):
            args = backend._mla_kernel_args(
                q=q, k=None, layer=layer, forward_batch=None, q_rope=q_rope, k_rope=None
            )
        self.assertTrue(torch.equal(args[0], q))
        self.assertIs(args[1], q_rope)
        self.assertEqual(args[2:], ("kv_c", "k_pe", "rest"))


class TestPaddedQueryEligible(CustomTestCase):
    def _backend(self, *, op, split_rows, raw_q_min_rows=0):
        backend = TpuPallasSparseMlaAttnBackend.__new__(TpuPallasSparseMlaAttnBackend)
        # The split's fused query builds both ops; the raw-query gather only the first.
        backend._padded_query_op = op
        backend._window_query_unpack_op = op
        backend._attention_split_rows = lambda forward_batch, num_tokens: split_rows
        backend._raw_q_min_rows = raw_q_min_rows
        backend._kv_shard_oneshot = lambda num_tokens: num_tokens <= 512
        return backend

    def test_gate(self):
        from sglang.srt.layers.rotary_embedding.rope_variant import (
            DeepseekScalingRotaryEmbedding,
        )

        rope = DeepseekScalingRotaryEmbedding.__new__(DeepseekScalingRotaryEmbedding)
        rope.rotary_dim, rope.head_size = 64, 64
        partial = DeepseekScalingRotaryEmbedding.__new__(DeepseekScalingRotaryEmbedding)
        partial.rotary_dim, partial.head_size = 32, 64
        other = SimpleNamespace(rotary_dim=64, head_size=64)
        cases = [
            (dict(op=object(), split_rows=512), rope, True),
            (dict(op=None, split_rows=512), rope, False),  # flag off
            (dict(op=object(), split_rows=0), rope, False),  # unsplit batch
            (dict(op=object(), split_rows=512), partial, False),  # pass-through lanes
            (dict(op=object(), split_rows=512), other, False),  # another rope
        ]
        for kw, rotary, want in cases:
            with self.subTest(**kw, rotary=type(rotary).__name__):
                got = self._backend(**kw).padded_query_eligible(None, 8192, rotary)
                self.assertEqual(got, want)

    def test_raw_query_gate(self):
        """Unsplit decode-sized batches take the raw-query gather from its row floor
        up to the one-shot bound; the split keeps its own gate."""
        from sglang.srt.layers.rotary_embedding.rope_variant import (
            DeepseekScalingRotaryEmbedding,
        )

        rope = DeepseekScalingRotaryEmbedding.__new__(DeepseekScalingRotaryEmbedding)
        rope.rotary_dim, rope.head_size = 64, 64
        for rows, want in ((8, False), (16, True), (512, True), (1024, False)):
            with self.subTest(rows=rows):
                backend = self._backend(op=object(), split_rows=0, raw_q_min_rows=16)
                self.assertEqual(backend.padded_query_eligible(None, rows, rope), want)
                self.assertEqual(backend._raw_q_pending, want)
        off = self._backend(op=object(), split_rows=0)
        self.assertFalse(off.padded_query_eligible(None, 64, rope))

    def test_prefill_fused_query_gate(self):
        """SGLANG_TPU_DSA_PREFILL_FUSED_QUERY_MIN_TOKENS: unsplit batches from its
        row floor take the fused query."""
        from sglang.srt.layers.rotary_embedding.rope_variant import (
            DeepseekScalingRotaryEmbedding,
        )

        rope = DeepseekScalingRotaryEmbedding.__new__(DeepseekScalingRotaryEmbedding)
        rope.rotary_dim, rope.head_size = 64, 64
        for rows, want in ((64, False), (2048, True), (8192, True)):
            with self.subTest(rows=rows):
                backend = self._backend(op=object(), split_rows=0)
                backend._fused_q_min_rows, backend._ragged_block = 2048, 0
                self.assertEqual(backend.padded_query_eligible(None, rows, rope), want)
                self.assertFalse(backend._raw_q_pending)


class TestRawQueryStash(CustomTestCase):
    """A padded query's group heads come from the raw-query stash once, else from
    gathering the padded query itself; nope and rope lanes split at 512."""

    def _backend(self):
        backend = TpuPallasSparseMlaAttnBackend.__new__(TpuPallasSparseMlaAttnBackend)
        backend._gather_group_queries_whole = lambda q: torch.cat([q, q + 1], dim=1)
        return backend

    def test_stash_is_consumed_once(self):
        backend = self._backend()
        stash = (torch.ones(3, 8, 512), torch.full((3, 8, 64), 2.0))
        backend._raw_q_stash = stash
        local = torch.zeros(3, 4, 640)
        nope, pe = backend._gather_group_queries(local, None)
        self.assertIs(nope, stash[0])
        self.assertIs(pe, stash[1])
        self.assertIsNone(backend._raw_q_stash)
        nope, pe = backend._gather_group_queries(local, None)
        self.assertEqual(tuple(nope.shape), (3, 8, 512))
        self.assertTrue(torch.equal(pe[:, 4:], torch.ones(3, 4, 64)))

    def test_split_query_gathers_concatenated(self):
        backend = self._backend()
        nope, pe = backend._gather_group_queries(
            torch.zeros(2, 4, 512), torch.ones(2, 4, 64)
        )
        self.assertEqual(
            (tuple(nope.shape), tuple(pe.shape)), ((2, 8, 512), (2, 8, 64))
        )
        self.assertTrue(torch.equal(pe[:, :4], torch.ones(2, 4, 64)))


class TestPaddedQuerySeamHook(CustomTestCase):
    """The plugin answers core's forward_mla seam by name: renaming either side
    would leave the fused query silently off. It hands back the backend only when
    the attention module keeps the plain absorbed path and the backend says yes."""

    SEAM = (
        "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla."
        "DeepseekMLAForwardMixin._padded_q_backend"
    )

    def _attn(self, **kw):
        attn = SimpleNamespace(
            rotary_emb=object(),
            use_deep_gemm_bmm=False,
            w_kc=torch.zeros(2, 4, 8, dtype=torch.bfloat16),
            kv_b_proj=SimpleNamespace(),
        )
        for name, value in kw.items():
            setattr(attn, name, value)
        return attn

    def _call(self, attn, backend, *, dcp=False):
        from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla import (
            DeepseekMLAForwardMixin,
        )
        from sglang_tpu.hooks.mla_padded_query import padded_q_backend

        original = DeepseekMLAForwardMixin.__dict__["_padded_q_backend"]
        with (
            mock.patch(
                "sglang.srt.model_executor.forward_context.get_attn_backend",
                return_value=backend,
            ),
            mock.patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(dcp_enabled=dcp),
            ),
        ):
            return padded_q_backend(original, attn, "forward_batch", 8192)

    def test_registered_on_the_core_seam(self):
        import pkgutil

        from sglang.srt.plugins.hook_registry import HookType
        from sglang_tpu.hooks import HOOKS

        targets = {target: (fn, kind) for target, fn, kind in HOOKS}
        fn, kind = targets[self.SEAM]
        self.assertIs(kind, HookType.AROUND)
        self.assertEqual(fn.__name__, "padded_q_backend")
        seam = pkgutil.resolve_name(self.SEAM.rsplit(".", 1)[0]).__dict__[
            "_padded_q_backend"
        ]
        # Core's own answer: no backend builds the query.
        self.assertIsNone(seam(None, None, 8192))

    def test_backend_only_on_the_plain_absorbed_path(self):
        calls = []

        def eligible(forward_batch, num_tokens, rotary_emb):
            calls.append((forward_batch, num_tokens))
            return True

        backend = SimpleNamespace(padded_query_eligible=eligible)
        self.assertIs(self._call(self._attn(), backend), backend)
        self.assertEqual(calls, [("forward_batch", 8192)])
        fp8_w_kc = torch.zeros(2, 4, 8, dtype=torch.float8_e4m3fn)
        lora = SimpleNamespace(set_lora=True)
        for name, attn, dcp in (
            ("no rope", self._attn(rotary_emb=None), False),
            ("deep-gemm bmm", self._attn(use_deep_gemm_bmm=True), False),
            ("fp8 w_kc", self._attn(w_kc=fp8_w_kc), False),
            ("kv_b LoRA", self._attn(kv_b_proj=lora), False),
            ("DCP", self._attn(), True),
        ):
            with self.subTest(name):
                self.assertIsNone(self._call(attn, backend, dcp=dcp))

    def test_none_unless_the_backend_takes_the_batch(self):
        say_no = SimpleNamespace(padded_query_eligible=lambda *args: False)
        self.assertIsNone(self._call(self._attn(), say_no))
        self.assertIsNone(self._call(self._attn(), SimpleNamespace()))


class TestTailQuerySeamHooks(CustomTestCase):
    """SGLANG_TPU_DSA_INDEX_TAIL_QUERY's hooks answer two core methods by name: a
    rename leaves q_b outside the indexer silently. q_b runs unless the sparse
    backend takes the layer's input, and a layer's arm never outlives it."""

    SEAMS = {
        "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla."
        "DeepseekMLAForwardMixin.forward_absorb_prepare": "arm_tail_query",
        "sglang.srt.models.deepseek_v2.DeepseekV2AttentionMLA.q_b_proj_forward": (
            "skip_q_b"
        ),
    }

    def _with_backend(self, backend):
        return mock.patch(
            "sglang.srt.model_executor.forward_context.get_attn_backend",
            return_value=backend,
        )

    def test_registered_on_the_core_seams(self):
        import pkgutil

        from sglang.srt.plugins.hook_registry import HookType
        from sglang_tpu.hooks import HOOKS

        targets = {target: (fn, kind) for target, fn, kind in HOOKS}
        for seam, name in self.SEAMS.items():
            with self.subTest(seam=seam):
                fn, kind = targets[seam]
                self.assertIs(kind, HookType.AROUND)
                self.assertEqual(fn.__name__, name)
                owner, attr = seam.rsplit(".", 1)
                self.assertIn(attr, pkgutil.resolve_name(owner).__dict__)

    def test_q_b_runs_unless_the_backend_takes_it(self):
        from sglang_tpu.hooks.dsa_tail_query import skip_q_b

        attn = SimpleNamespace(num_local_heads=4, qk_head_dim=8)
        q_lora = torch.ones(16, 32)

        def original(attn, x):
            return ("q_b", x)

        backend = TpuPallasSparseMlaAttnBackend.__new__(TpuPallasSparseMlaAttnBackend)
        with self._with_backend(backend):
            # Not armed for this layer.
            self.assertEqual(skip_q_b(original, attn, q_lora)[0], "q_b")
            with mock.patch.object(
                TpuPallasSparseMlaAttnBackend, "take_tail_q_b", return_value=True
            ):
                self.assertEqual(
                    tuple(skip_q_b(original, attn, q_lora).shape), (16, 4, 8)
                )
        with self._with_backend(SimpleNamespace()):
            self.assertEqual(skip_q_b(original, attn, q_lora)[0], "q_b")

    def test_arm_ends_with_its_layer(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.hooks.dsa_tail_query import arm_tail_query

        backend = TpuPallasSparseMlaAttnBackend.__new__(TpuPallasSparseMlaAttnBackend)
        attn = SimpleNamespace(use_dsa=True, should_run_indexer=lambda prev: True)
        seen = []

        def original(attn, positions, hidden, forward_batch, alloc, **kwargs):
            seen.append(backend._tail_layer)
            raise RuntimeError("layer failed")

        with (
            self._with_backend(backend),
            tpu_envs.SGLANG_TPU_DSA_INDEX_TAIL_QUERY.override(True),
        ):
            with self.assertRaises(RuntimeError):
                arm_tail_query(original, attn, "positions", "hidden", "batch", None)
        self.assertEqual(seen, [(attn, "positions", "batch")])
        self.assertIsNone(backend._tail_layer)


if __name__ == "__main__":
    unittest.main()
