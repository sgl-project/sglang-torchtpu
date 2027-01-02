"""Sparse MLA under decode context parallelism, host side.

The ranks run as threads over a summing all-reduce. Each rank's kernel stand-in
attends only the top-k entries its page stripe owns; gathering the heads,
attending and merging must give every rank its own heads of the unsharded
sparse attention.
The kernel on hardware: test/registered/tpu/unit/test_sparse_mla_dcp_kernel.py.

With SGLANG_TPU_DCP_SHARDED_INDEX (dsa_index_dcp): verify rows enter the
shard-scoring op as one-token sequences, the prefill's gathered stripe pages
put together by the group's all-reduce hold every rank's index keys at the
dense page table's pages, and the decode merge of every rank's shard top-k is
the unsharded top-k on every rank. The ops on hardware:
test/registered/tpu/unit/test_dsa_dcp_sharded_index.py.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import threading
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.dcp.layout import remap_dcp_sparse_indices
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.attention_pallas_mla_sparse import TpuPallasSparseMlaAttnBackend
from sglang_tpu.attention_pallas_mla_sparse_dcp import index_page_indices
from sglang_tpu.dsa_index_dcp import dcp_verify_rows
from sglang_tpu.envs import envs as tpu_envs

PAGE = 4  # tokens per page; the stripe unit


class _SumGroup:
    """In-process collective group over ``world`` threads."""

    def __init__(self, world):
        self.world = world
        self.local = threading.local()
        self.barrier = threading.Barrier(world)
        self.sent = [None] * world

    def all_reduce(self, x):
        me = self.local.rank
        self.sent[me] = x.clone()
        self.barrier.wait()
        out = sum(self.sent[i] for i in range(self.world))
        self.barrier.wait()
        return out

    def all_gather(self, x, dim=-1):
        me = self.local.rank
        self.sent[me] = x.clone()
        self.barrier.wait()
        out = torch.cat([self.sent[i] for i in range(self.world)], dim=dim)
        self.barrier.wait()
        return out

    def reduce_scatter_along_dim(self, x, dim=-1):
        me = self.local.rank
        self.sent[me] = x.clone()
        self.barrier.wait()
        summed = sum(self.sent[i] for i in range(self.world))
        chunk = summed.shape[dim] // self.world
        out = summed.narrow(dim, me * chunk, chunk).clone()
        self.barrier.wait()
        return out

    def run(self, fn):
        results, errors = [None] * self.world, []

        def worker(rank):
            self.local.rank = rank
            try:
                results[rank] = fn(rank)
            except BaseException as e:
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


def _attend(q, keys, rows, scale):
    """Sparse attention with LSE: q [T, H, D], keys [L, D] (the MLA value is the
    key), rows i32[T, K] key indices padded with -1."""
    out = torch.empty(q.shape[:2] + keys.shape[-1:], dtype=torch.float32)
    lse = torch.empty(q.shape[:2], dtype=torch.float32)
    for t in range(q.shape[0]):
        picked = keys[rows[t][rows[t] >= 0]]
        scores = (q[t].float() @ picked.float().T) * scale  # [H, n]
        lse[t] = torch.logsumexp(scores, dim=-1)
        out[t] = torch.softmax(scores, dim=-1) @ picked.float()
    return out, lse


def _stripe(keys, rank, world):
    """This rank's local cache: the pages p with p % world == rank, in order."""
    pages = keys.view(-1, PAGE, keys.shape[-1])
    return pages[rank::world].reshape(-1, keys.shape[-1])


class TestForwardSparseMlaDcp(CustomTestCase):
    def test_merged_heads_equal_unsharded_attention(self):
        world, heads, dim, tokens, width = 4, 2, 8, 5, 12
        length = PAGE * world * 3
        g = torch.Generator().manual_seed(0)
        keys = torch.randn(length, dim, generator=g)
        q_all = torch.randn(tokens, heads * world, dim, generator=g)
        rows = torch.stack(
            [torch.randperm(length, generator=g)[:width] for _ in range(tokens)]
        ).to(torch.int32)
        rows[0, 3:] = -1  # a short row
        # Every pick of token 1 on rank 0's pages: the other ranks own none.
        on_rank0 = [p for p in range(length) if (p // PAGE) % world == 0]
        rows[1] = torch.tensor(on_rank0[:width])
        scale = 0.3
        want, _ = _attend(q_all, keys, rows, scale)
        group = _SumGroup(world)

        def kernel(ql_nope, q_pe, *rest):
            topk, rank_t = rest[-2], rest[-1]
            # Explicit kv_lens / page_indices passed through _mla_kernel_args.
            assert rest[4] == "global lens", rest[4]
            assert rest[5] == "latent stripe", rest[5]
            rank = int(rank_t)
            local = remap_dcp_sparse_indices(topk, world, rank, interleave_size=PAGE)
            owns = (local >= 0).any(dim=1)
            local[:, 0] = torch.where(owns, local[:, 0], 0)  # the dummy key
            q = torch.cat([ql_nope, q_pe], dim=-1)[..., :dim]
            out, lse = _attend(q, _stripe(keys, rank, world), local, scale)
            return out, torch.where(owns[:, None], lse, float("-inf"))

        def rank_main(rank):
            mine = q_all[:, rank * heads : (rank + 1) * heads]

            def kernel_args(*, kv_lens=None, page_indices=None, **_):
                return (
                    mine,
                    torch.zeros(tokens, heads, 2),
                    "kv_c",
                    "k_pe",
                    "cache_nope",
                    "cache_rope",
                    kv_lens,
                    page_indices,
                    "cu_q_lens",
                    "cu_kv_lens",
                    "dist",
                    scale,
                    1.0,
                    1.0,
                )

            backend = SimpleNamespace(
                _mla_kernel_args=kernel_args,
                forward_metadata=SimpleNamespace(
                    page_indices="latent stripe",
                    dcp_kv_lens_global="global lens",
                    decode_query_size=1,
                    dcp_rank=torch.tensor([rank], dtype=torch.int32),
                ),
                _dcp_op=kernel,
                _dcp_group=group,
                _dcp=world,
                _zero_rope=False,
            )
            layer = SimpleNamespace(tp_q_head_num=heads, v_head_dim=dim)
            out = TpuPallasSparseMlaAttnBackend._forward_mla_dcp(
                backend,
                mine,
                None,
                layer,
                SimpleNamespace(spec_info=None),
                topk_indices=rows,
            )
            return out.view(tokens, heads, dim)

        with tpu_envs.SGLANG_TPU_DCP_REDUCE_SCATTER_DTYPE.override("fp32"):
            results = group.run(rank_main)
        for rank, got in enumerate(results):
            with self.subTest(rank=rank):
                torch.testing.assert_close(
                    got.float(),
                    want[:, rank * heads : (rank + 1) * heads],
                    rtol=1e-5,
                    atol=1e-5,
                )

    def test_zero_rope_skips_q_pe_gather(self):
        world, heads, dim, rope_dim, tokens, width = 4, 2, 8, 2, 5, 12
        length = PAGE * world * 3
        g = torch.Generator().manual_seed(1)
        keys = torch.randn(length, dim, generator=g)
        q_all = torch.randn(tokens, heads * world, dim, generator=g)
        rows = torch.stack(
            [torch.randperm(length, generator=g)[:width] for _ in range(tokens)]
        ).to(torch.int32)
        scale = 0.3
        want, _ = _attend(q_all, keys, rows, scale)
        group = _SumGroup(world)
        gathered_last_dims = []
        orig_ag = group.all_gather

        def tracking_ag(x, dim=-1):
            gathered_last_dims.append(x.shape[-1])
            return orig_ag(x, dim=dim)

        group.all_gather = tracking_ag

        def kernel(ql_nope, q_pe, *rest):
            topk, rank_t = rest[-2], rest[-1]
            self.assertEqual(tuple(q_pe.shape), (tokens, heads * world, rope_dim))
            self.assertTrue(torch.equal(q_pe, torch.zeros_like(q_pe)))
            rank = int(rank_t)
            local = remap_dcp_sparse_indices(topk, world, rank, interleave_size=PAGE)
            owns = (local >= 0).any(dim=1)
            local[:, 0] = torch.where(owns, local[:, 0], 0)
            out, lse = _attend(ql_nope, _stripe(keys, rank, world), local, scale)
            return out, torch.where(owns[:, None], lse, float("-inf"))

        def rank_main(rank):
            mine = q_all[:, rank * heads : (rank + 1) * heads]
            args = (mine, torch.zeros(tokens, heads, rope_dim)) + ("indexer",) * 12
            backend = SimpleNamespace(
                _mla_kernel_args=lambda **_: args,
                forward_metadata=SimpleNamespace(
                    page_indices="latent stripe",
                    dcp_kv_lens_global="global lens",
                    decode_query_size=1,
                    dcp_rank=torch.tensor([rank], dtype=torch.int32),
                ),
                _dcp_op=kernel,
                _dcp_group=group,
                _dcp=world,
                _zero_rope=True,
            )
            layer = SimpleNamespace(tp_q_head_num=heads, v_head_dim=dim)
            out = TpuPallasSparseMlaAttnBackend._forward_mla_dcp(
                backend,
                mine,
                None,
                layer,
                SimpleNamespace(spec_info=None),
                topk_indices=rows,
            )
            return out.view(tokens, heads, dim)

        with tpu_envs.SGLANG_TPU_DCP_REDUCE_SCATTER_DTYPE.override("fp32"):
            results = group.run(rank_main)
        for rank, got in enumerate(results):
            with self.subTest(rank=rank):
                torch.testing.assert_close(
                    got.float(),
                    want[:, rank * heads : (rank + 1) * heads],
                    rtol=1e-5,
                    atol=1e-5,
                )
        # First AG per rank is q_nope (last dim == dim, not dim + rope_dim);
        # second AG per rank is lse (last dim == heads * world).
        self.assertIn(dim, gathered_last_dims)
        self.assertNotIn(dim + rope_dim, gathered_last_dims)

    def test_dcp_replicate_q_proj_skips_q_gather(self):
        world, heads, dim, rope_dim, tokens, width = 4, 2, 10, 2, 5, 12
        length = PAGE * world * 3
        g = torch.Generator().manual_seed(2)
        keys = torch.randn(length, dim, generator=g)
        q_all = torch.randn(tokens, heads * world, dim, generator=g)
        q_pe_all = torch.zeros(tokens, heads * world, rope_dim)
        rows = torch.stack(
            [torch.randperm(length, generator=g)[:width] for _ in range(tokens)]
        ).to(torch.int32)
        scale = 0.3
        want, _ = _attend(q_all, keys, rows, scale)
        group = _SumGroup(world)
        gathered_shapes = []
        seen_q_head_nums = []
        orig_ag = group.all_gather

        def tracking_ag(x, dim=-1):
            gathered_shapes.append(tuple(x.shape))
            return orig_ag(x, dim=dim)

        group.all_gather = tracking_ag

        def kernel(ql_nope, q_pe, *rest):
            topk, rank_t = rest[-2], rest[-1]
            self.assertEqual(tuple(ql_nope.shape), (tokens, heads * world, dim))
            self.assertEqual(tuple(q_pe.shape), (tokens, heads * world, rope_dim))
            rank = int(rank_t)
            local = remap_dcp_sparse_indices(topk, world, rank, interleave_size=PAGE)
            owns = (local >= 0).any(dim=1)
            local[:, 0] = torch.where(owns, local[:, 0], 0)
            out, lse = _attend(ql_nope, _stripe(keys, rank, world), local, scale)
            return out, torch.where(owns[:, None], lse, float("-inf"))

        def rank_main(rank):
            def kernel_args(*, q_head_num=None, **_):
                seen_q_head_nums.append(q_head_num)
                return (q_all, q_pe_all) + ("indexer",) * 12

            backend = SimpleNamespace(
                _mla_kernel_args=kernel_args,
                forward_metadata=SimpleNamespace(
                    page_indices="latent stripe",
                    dcp_kv_lens_global="global lens",
                    decode_query_size=1,
                    dcp_rank=torch.tensor([rank], dtype=torch.int32),
                ),
                _dcp_op=kernel,
                _dcp_group=group,
                _dcp=world,
                _zero_rope=False,
                _dcp_replicate_q_proj=True,
            )
            layer = SimpleNamespace(tp_q_head_num=heads, v_head_dim=dim)
            out = TpuPallasSparseMlaAttnBackend._forward_mla_dcp(
                backend,
                q_all,
                None,
                layer,
                SimpleNamespace(spec_info=None),
                q_rope=q_pe_all,
                topk_indices=rows,
            )
            return out.view(tokens, heads, dim)

        with tpu_envs.SGLANG_TPU_DCP_REDUCE_SCATTER_DTYPE.override("fp32"):
            results = group.run(rank_main)
        for rank, got in enumerate(results):
            with self.subTest(rank=rank):
                torch.testing.assert_close(
                    got.float(),
                    want[:, rank * heads : (rank + 1) * heads],
                    rtol=1e-5,
                    atol=1e-5,
                )
        self.assertEqual(seen_q_head_nums, [heads * world] * world)
        # Only LSE all-gather (1 per rank, last dim == heads * world); no Q gather.
        self.assertEqual(len(gathered_shapes), world)
        for shp in gathered_shapes:
            self.assertEqual(shp[-1], heads * world)

    def test_dcp_v_weights_project_before_the_merge(self):
        # With every head's W_UV, each rank returns its heads' projected values.
        world, heads, dim, rope_dim, tokens, width, v_dim = 4, 2, 10, 2, 5, 12, 3
        length = PAGE * world * 3
        g = torch.Generator().manual_seed(4)
        keys = torch.randn(length, dim, generator=g)
        q_all = torch.randn(tokens, heads * world, dim, generator=g)
        q_pe_all = torch.zeros(tokens, heads * world, rope_dim)
        v_weights = torch.randn(heads * world, dim, v_dim, generator=g)
        rows = torch.stack(
            [torch.randperm(length, generator=g)[:width] for _ in range(tokens)]
        ).to(torch.int32)
        scale = 0.3
        want, _ = _attend(q_all, keys, rows, scale)
        want = torch.einsum("thd,hdv->thv", want, v_weights)
        group = _SumGroup(world)

        def kernel(ql_nope, q_pe, *rest):
            topk, rank_t = rest[-2], rest[-1]
            rank = int(rank_t)
            local = remap_dcp_sparse_indices(topk, world, rank, interleave_size=PAGE)
            owns = (local >= 0).any(dim=1)
            local[:, 0] = torch.where(owns, local[:, 0], 0)
            out, lse = _attend(ql_nope, _stripe(keys, rank, world), local, scale)
            return out, torch.where(owns[:, None], lse, float("-inf"))

        def rank_main(rank):
            backend = SimpleNamespace(
                _mla_kernel_args=lambda **_: (q_all, q_pe_all) + ("indexer",) * 12,
                forward_metadata=SimpleNamespace(
                    page_indices="latent stripe",
                    dcp_kv_lens_global="global lens",
                    decode_query_size=1,
                    dcp_rank=torch.tensor([rank], dtype=torch.int32),
                ),
                _dcp_op=kernel,
                _dcp_group=group,
                _dcp=world,
                _zero_rope=False,
                _dcp_replicate_q_proj=True,
            )
            layer = SimpleNamespace(tp_q_head_num=heads, v_head_dim=dim)
            out = TpuPallasSparseMlaAttnBackend._forward_mla_dcp(
                backend,
                q_all,
                None,
                layer,
                SimpleNamespace(spec_info=None),
                q_rope=q_pe_all,
                topk_indices=rows,
                dcp_v_weights=v_weights,
            )
            self.assertEqual(tuple(out.shape), (tokens, heads * v_dim))
            return out.view(tokens, heads, v_dim)

        with tpu_envs.SGLANG_TPU_DCP_REDUCE_SCATTER_DTYPE.override("fp32"):
            results = group.run(rank_main)
        for rank, got in enumerate(results):
            with self.subTest(rank=rank):
                torch.testing.assert_close(
                    got.float(),
                    want[:, rank * heads : (rank + 1) * heads],
                    rtol=1e-5,
                    atol=1e-5,
                )

    def test_gather_channelwise_fp8_linear(self):
        from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
        from sglang.srt.model_executor.model_runner import (
            _gather_channelwise_fp8_linear,
            _is_block_fp8,
            _is_channelwise_fp8,
        )

        world, k, n_local = 4, 32, 16
        group = _SumGroup(world)
        g = torch.Generator().manual_seed(3)
        full_w = torch.randn(k, n_local * world, generator=g).to(torch.float8_e4m3fn)
        full_s = torch.rand(n_local * world, 1, generator=g, dtype=torch.float32) + 0.1
        method = Fp8LinearMethod(
            Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
        )

        def rank_main(rank):
            layer = torch.nn.Module()
            layer.quant_method = method
            layer.weight = torch.nn.Parameter(
                full_w[:, rank * n_local : (rank + 1) * n_local].contiguous(),
                requires_grad=False,
            )
            layer.weight_scale = torch.nn.Parameter(
                full_s[rank * n_local : (rank + 1) * n_local].contiguous(),
                requires_grad=False,
            )
            layer.weight_block_size = None
            layer.input_scale = None
            self.assertFalse(_is_block_fp8(layer))
            self.assertTrue(_is_channelwise_fp8(layer))
            return _gather_channelwise_fp8_linear(layer, group)

        replicas = group.run(rank_main)
        for rank, rep in enumerate(replicas):
            with self.subTest(rank=rank):
                self.assertIsNone(rep.weight._base)
                self.assertIsNone(rep.weight_scale._base)
                self.assertTrue(
                    torch.equal(rep.weight.view(torch.uint8), full_w.view(torch.uint8))
                )
                torch.testing.assert_close(rep.weight_scale, full_s)


class TestIndexPageIndices(CustomTestCase):
    def test_index_pages_follow_the_allocator_slots(self):
        """A widened allocator page ``s`` holds slots ``[s * PAGE * dcp, (s + 1) *
        PAGE * dcp)``; the replicated index cache pages those slots by PAGE."""
        dcp, pages_per_seq = 4, 3
        stripe = torch.tensor([[5, 2, 9], [1, 7, 0]], dtype=torch.int32)
        got = index_page_indices(stripe.reshape(-1), num_seqs=2, dcp=dcp).view(2, -1)
        self.assertEqual(tuple(got.shape), (2, pages_per_seq * dcp))
        for seq in range(2):
            for pos in range(0, pages_per_seq * PAGE * dcp, PAGE):
                widened = int(stripe[seq, pos // (PAGE * dcp)])
                slot = widened * PAGE * dcp + pos % (PAGE * dcp)
                self.assertEqual(int(got[seq, pos // PAGE]), slot // PAGE)

    def test_rebind_dcp_metadata_preserves_base_fields(self):
        from sglang_tpu.attention_pallas_mla_sparse import (
            _index_kv_lens,
            _index_page_indices,
        )

        stripe = torch.tensor([5, 2, 9, 1, 7, 0], dtype=torch.int32)
        local_kv = torch.tensor([10, 20], dtype=torch.int32)
        global_kv = torch.tensor([40, 80], dtype=torch.int32)
        md = SimpleNamespace(
            page_indices=stripe,
            kv_lens=local_kv,
            dcp_kv_lens_global=global_kv,
            decode_query_size=1,
            cu_q_lens=torch.tensor([0, 1, 2], dtype=torch.int32),
            dcp_index_page_indices=None,
        )
        backend = SimpleNamespace(
            _dcp=4,
            forward_metadata=md,
            _kv_lens=lambda _: md.kv_lens,
        )
        TpuPallasSparseMlaAttnBackend._rebind_dcp_metadata(backend)
        self.assertIs(md.page_indices, stripe)
        self.assertIs(md.kv_lens, local_kv)
        self.assertIs(
            _index_kv_lens(backend, SimpleNamespace(spec_info=None)), global_kv
        )
        expected = index_page_indices(stripe, num_seqs=2, dcp=4)
        torch.testing.assert_close(_index_page_indices(backend), expected)

    def test_sharded_index_reads_the_stripe_table(self):
        """SGLANG_TPU_DCP_SHARDED_INDEX: the index keys share the latents'
        stripe, so the indexer reads page_indices with the global lengths and
        no replicated table is built."""
        from sglang_tpu.attention_pallas_mla_sparse import (
            _index_kv_lens,
            _index_page_indices,
        )

        stripe = torch.tensor([5, 2, 9, 1, 7, 0], dtype=torch.int32)
        local_kv = torch.tensor([10, 20], dtype=torch.int32)
        global_kv = torch.tensor([40, 80], dtype=torch.int32)
        md = SimpleNamespace(
            page_indices=stripe,
            kv_lens=local_kv,
            dcp_kv_lens_global=global_kv,
            decode_query_size=1,
            cu_q_lens=torch.tensor([0, 1, 2], dtype=torch.int32),
            dcp_index_page_indices=None,
        )
        backend = SimpleNamespace(
            _dcp=4,
            _dcp_sharded_index=True,
            forward_metadata=md,
            _kv_lens=lambda _: md.kv_lens,
        )
        TpuPallasSparseMlaAttnBackend._rebind_dcp_metadata(backend)
        self.assertIsNone(md.dcp_index_page_indices)
        self.assertIs(md.page_indices, stripe)
        self.assertIs(md.kv_lens, local_kv)
        self.assertIs(
            _index_kv_lens(backend, SimpleNamespace(spec_info=None)), global_kv
        )
        self.assertIs(_index_page_indices(backend), stripe)


class TestShardedIndexVerifyRows(CustomTestCase):
    def test_verify_rows_are_one_token_sequences(self):
        """Verify row i of a request scores as a sequence of length
        seq_len + i + 1 over the request's stripe pages, so its key lands at
        seq_len + i and it sees the rows before it; padding rows stay empty."""
        pages = torch.tensor([10, 11, 12, 20, 21, 22, 0, 0, 0], dtype=torch.int32)
        # Global lengths count the 3 verify rows: seq_lens 100 and 7, padding 0.
        global_lens = torch.tensor([103, 10, 0], dtype=torch.int32)
        # Verify metadata comes in the decode ([n, n, n]) or the mixed
        # ([0, 0, n]) encoding; the expanded rows are decode rows either way,
        # or the decode-only scoring pass would skip them.
        for distribution in ([2, 2, 2], [0, 0, 2]):
            with self.subTest(distribution=distribution):
                rows = dcp_verify_rows(
                    global_lens=global_lens,
                    page_indices=pages,
                    distribution=torch.tensor(distribution, dtype=torch.int32),
                    width=3,
                )
                self.assertEqual(
                    rows.seq_lens.tolist(), [101, 102, 103, 8, 9, 10, 0, 0, 0]
                )
                self.assertEqual(
                    rows.page_indices.tolist(),
                    [10, 11, 12] * 3 + [20, 21, 22] * 3 + [0, 0, 0] * 3,
                )
                self.assertEqual(rows.cu_q_lens.tolist(), list(range(10)))
                self.assertEqual(rows.distribution.tolist(), [6, 6, 6])
                self.assertEqual(rows.segments, "decode")


def _f32_bits(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float32).view(torch.int32)


class TestShardedIndexDecodeMerge(CustomTestCase):
    """The decode path (_index_topk_dcp_shards): each rank's shard top-k,
    gathered over the group and merged, is the unsharded top-k on every rank,
    also for a row whose positions only rank 0 owns."""

    def test_merged_rows_are_the_unsharded_top_k(self):
        world, topk = 4, 6
        lens = [PAGE * world * 3 + 2, PAGE - 1]
        length = max(lens)
        g = torch.Generator().manual_seed(2)
        # Distinct scores per (row, position), so the top-k has no ties.
        scores = torch.randperm(len(lens) * length, generator=g).float()
        scores = scores.view(len(lens), length)
        group = _SumGroup(world)

        def owned(rank, n):
            return [p for p in range(n) if (p // PAGE) % world == rank]

        def shard_topk(query, key, hw, cache, seq_lens, pages, cu, dist, rank_t,
                       weight_scale, k, segments, decode_query_size=1):  # fmt: skip
            # Stand-in for dsa_indexer_step_dcp: the best k of the owned keys.
            assert segments == "decode"
            rank = int(rank_t)
            idx = torch.full((len(lens), k), -1, dtype=torch.int32)
            sc = torch.zeros((len(lens), k), dtype=torch.int32)
            for t, n in enumerate(seq_lens.tolist()):
                mine = torch.tensor(owned(rank, n), dtype=torch.long)
                if mine.numel() == 0:
                    continue
                best = scores[t, mine].topk(min(k, mine.numel()))
                idx[t, : best.indices.numel()] = mine[best.indices].to(torch.int32)
                sc[t, : best.values.numel()] = _f32_bits(best.values)
            return idx, sc

        def merge(cand_idx, cand_scores, k):
            # Stand-in for merge_dcp_topk: top-k of the valid candidates.
            idx = cand_idx.permute(1, 0, 2).reshape(cand_idx.shape[1], -1)
            sc = cand_scores.permute(1, 0, 2).reshape(idx.shape).view(torch.float32)
            sc = torch.where(idx >= 0, sc, float("-inf"))
            best = sc.topk(k, dim=1)
            picked = idx.gather(1, best.indices)
            return torch.where(torch.isfinite(best.values), picked, -1)

        def rank_main(rank):
            md = SimpleNamespace(
                dcp_kv_lens_global=torch.tensor(lens, dtype=torch.int32),
                decode_query_size=1,
                page_indices=torch.zeros(len(lens), dtype=torch.int32),
                cu_q_lens=torch.arange(len(lens) + 1, dtype=torch.int32),
                distribution=torch.tensor([len(lens)] * 3, dtype=torch.int32),
                segments="decode",
                dcp_rank=torch.tensor([rank], dtype=torch.int32),
            )
            backend = SimpleNamespace(
                forward_metadata=md,
                _dcp=world,
                _dcp_group=group,
                _topk=topk,
                token_to_kv_pool=SimpleNamespace(get_index_key_cache=lambda i: None),
                _index_topk_dcp_op=shard_topk,
                _topk_merge_dcp_op=merge,
                _dcp_kpool_split_rows=lambda forward_batch, n: 0,
            )
            backend._dcp_rank_input = lambda: (
                TpuPallasSparseMlaAttnBackend._dcp_rank_input(backend)
            )
            backend._dcp_index_rows = lambda forward_batch: (
                TpuPallasSparseMlaAttnBackend._dcp_index_rows(backend, forward_batch)
            )
            return TpuPallasSparseMlaAttnBackend._index_topk_dcp_shards(
                backend,
                forward_batch=SimpleNamespace(
                    forward_mode=ForwardMode.DECODE,
                    reuse_dsa_topk_indices=True,
                    spec_info=None,
                ),
                layer_id=0,
                query=torch.zeros(len(lens), 2, 4),
                key=torch.zeros(len(lens), 4),
                head_weights=torch.zeros(len(lens), 2),
                weight_scale=1.0,
            )

        results = group.run(rank_main)
        for t, n in enumerate(lens):
            want = set(scores[t, :n].topk(min(topk, n)).indices.tolist())
            for rank, rows in enumerate(results):
                with self.subTest(row=t, rank=rank):
                    got = rows[t][rows[t] >= 0].tolist()
                    self.assertEqual(len(got), len(want))
                    self.assertEqual(set(got), want)


class TestKpoolShardedIndexBackend(CustomTestCase):
    """Backend wiring for pooled (kpool=4) DCP sharded index:
    * prefill scores each rank's shard directly and exchanges local scores by
      row slice via oneshot_all_to_all (never gathering pooled pages), padding
      when num_tokens % dcp != 0;
    * when topk rows leave the layer, falls back to candidate all-gather merge;
    * verify expands raw_page_base alongside seq_lens and page_indices."""

    def test_prefill_row_slice_exchange_wiring(self):
        from unittest import mock

        kpool = 4
        world = 4
        num_tokens = 130  # not divisible by world=4 -> split_rows = 33, padded = 132
        split_rows = -(-num_tokens // world)
        topk = 32
        n_pick = topk // kpool
        width = topk + kpool - 1

        # Distinct per-rank scores/indices so we verify all-to-all routing.
        rank_scores = [
            torch.full((num_tokens, n_pick), r * 100 + 1, dtype=torch.int32)
            for r in range(world)
        ]
        rank_indices = [
            torch.full((num_tokens, n_pick), r * 10, dtype=torch.int32)
            for r in range(world)
        ]
        # Store each rank's all-to-all inputs to simulate the two exchanges.
        import threading

        a2a_stage = [0] * world
        a2a_buf: dict[int, list[torch.Tensor | None]] = {
            0: [None] * world,
            1: [None] * world,
        }
        barrier = threading.Barrier(world, timeout=10)
        tls = threading.local()

        def fake_a2a(x: torch.Tensor, *, world_size: int) -> torch.Tensor:
            assert world_size == world
            rank = tls.rank
            st = a2a_stage[rank]
            a2a_stage[rank] += 1
            a2a_buf[st][rank] = x.clone()
            barrier.wait()
            out = torch.stack([a2a_buf[st][i][rank] for i in range(world)], dim=0)
            barrier.wait()
            return out

        lens = torch.tensor([130], dtype=torch.int32)
        cu_q_lens = torch.tensor([0, 130], dtype=torch.int32)
        dist_t = torch.tensor([0, 0, 1], dtype=torch.int32)
        stripe = torch.arange(4, dtype=torch.int32)

        def run_rank(rank):
            tls.rank = rank
            seen = {}

            def topk_dcp_op(*_args):
                return rank_indices[rank], rank_scores[rank]

            def cuts_op(slices: torch.Tensor, npick: int) -> torch.Tensor:
                assert npick == n_pick
                assert slices.shape == (world, split_rows * n_pick)
                seen["slices"] = slices.clone()
                # Encode (owner_rank, dest_rank) into cuts so we verify round-trip.
                out = torch.empty((world, split_rows, 2), dtype=torch.int32)
                for dest in range(world):
                    out[dest, :, 0] = rank
                    out[dest, :, 1] = dest
                return out.reshape(world, split_rows * 2)

            def cut_rows_op(
                picked, scores, cuts, kv_lens, cu, dist, dcp_rank, tk, kp, out_w
            ) -> torch.Tensor:
                assert int(dcp_rank.reshape(-1)[0]) == rank
                seen["cuts"] = cuts.reshape(-1, 2).clone()
                assert tk == topk and kp == kpool and out_w == width
                return torch.full((picked.shape[0], out_w), rank, dtype=torch.int32)

            md = SimpleNamespace(
                cu_q_lens=cu_q_lens,
                page_indices=stripe,
                dcp_kv_lens_global=lens,
                kv_lens=lens,
                distribution=dist_t,
                decode_query_size=1,
                segments="mixed",
                dcp_rank=torch.tensor([rank], dtype=torch.int32),
            )
            backend = SimpleNamespace(
                forward_metadata=md,
                _dcp=world,
                _dcp_rank=rank,
                _dcp_kpool_row_split=True,
                _topk=topk,
                _kpool=kpool,
                _kpool_width=width,
                _kpool_local_rows_width=width,
                raw_ring_pages_cnt=0,
                token_to_kv_pool=SimpleNamespace(
                    get_index_key_cache=lambda i: None,
                    get_kpool_raw_cache=lambda i: None,
                ),
                _kpool_topk_dcp_op=topk_dcp_op,
                _kpool_cuts_op=cuts_op,
                _kpool_cut_rows_op=cut_rows_op,
            )
            backend._dcp_index_rows = lambda fb: (
                TpuPallasSparseMlaAttnBackend._dcp_index_rows(backend, fb)
            )
            backend._dcp_rank_input = lambda: (
                TpuPallasSparseMlaAttnBackend._dcp_rank_input(backend)
            )
            backend._dcp_kpool_split_rows = lambda fb, n: (
                TpuPallasSparseMlaAttnBackend._dcp_kpool_split_rows(backend, fb, n)
            )
            backend._dcp_exchange_row_slice_cuts = lambda sc, sr: (
                TpuPallasSparseMlaAttnBackend._dcp_exchange_row_slice_cuts(
                    backend, sc, sr
                )
            )
            backend._index_topk_kpool_dcp_row_slice = lambda **kw: (
                TpuPallasSparseMlaAttnBackend._index_topk_kpool_dcp_row_slice(
                    backend, **kw
                )
            )
            fb = SimpleNamespace(forward_mode=ForwardMode.EXTEND, spec_info=None)
            out = TpuPallasSparseMlaAttnBackend._index_topk_kpool_dcp(
                backend,
                forward_batch=fb,
                layer_id=0,
                query=torch.zeros(num_tokens, 2, 4),
                key=torch.zeros(num_tokens, 4),
                gate=torch.zeros(num_tokens, 4),
                head_weights=torch.zeros(num_tokens, 2),
                ape=torch.zeros(kpool, 4),
                weight_scale=1.0,
                kpool=kpool,
            )
            seen["out"] = out
            return seen

        results = [None] * world

        def _worker(r):
            results[r] = run_rank(r)

        with mock.patch(
            "sglang_tpu.oneshot_collectives.oneshot_all_to_all",
            side_effect=fake_a2a,
        ):
            threads = [
                threading.Thread(target=_worker, args=(r,)) for r in range(world)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        for rank, seen in enumerate(results):
            # Rank received each peer's scores for its row slice.
            sl = seen["slices"].reshape(world, split_rows, n_pick)
            for src in range(world):
                # Non-padded rows of this slice equal src's score value.
                live = max(0, min(split_rows, num_tokens - rank * split_rows))
                if live > 0:
                    self.assertTrue(torch.all(sl[src, :live] == src * 100 + 1))
            # Rank received cuts from every owner for its own dest=rank.
            cuts = seen["cuts"]
            self.assertEqual(cuts.shape, (world * split_rows, 2))
            self.assertTrue(torch.all(cuts[:, 1] == rank))
            for owner in range(world):
                self.assertTrue(
                    torch.all(
                        cuts[owner * split_rows : (owner + 1) * split_rows, 0] == owner
                    )
                )

    def test_verify_rows_expands_raw_page_base(self):
        raw_base = torch.tensor([0, 4, 8], dtype=torch.int32)
        rows = dcp_verify_rows(
            global_lens=torch.tensor([10, 20, 0], dtype=torch.int32),
            page_indices=torch.arange(6, dtype=torch.int32),
            distribution=torch.tensor([2, 2, 2], dtype=torch.int32),
            width=3,
            raw_page_base=raw_base,
        )
        torch.testing.assert_close(
            rows.raw_page_base,
            torch.tensor([0, 0, 0, 4, 4, 4, 8, 8, 8], dtype=torch.int32),
        )

    def test_dcp_q_replicate_phase_skips_non_dcp_backend_and_draft_extend(self):
        from unittest.mock import patch

        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla import (
            DeepseekMLAForwardMixin,
        )

        parallel = SimpleNamespace(dcp_replicate_q_proj=True, attn_dcp_size=8)
        dcp_backend = SimpleNamespace(_dcp=8)
        draft_backend = SimpleNamespace(_dcp=1)
        attn = SimpleNamespace()

        with (
            patch(
                "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla.current_platform",
                SimpleNamespace(runs_mla_dcp_in_model=lambda: False),
            ),
        ):
            fn = DeepseekMLAForwardMixin.is_dcp_q_replicate_phase
            # Target DCP backend replicates Q on EXTEND / MIXED only.
            with patch(
                "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla.get_attn_backend",
                return_value=dcp_backend,
            ):
                self.assertTrue(
                    fn(attn, SimpleNamespace(forward_mode=ForwardMode.EXTEND))
                )
                self.assertTrue(
                    fn(attn, SimpleNamespace(forward_mode=ForwardMode.MIXED))
                )
                for mode in (
                    ForwardMode.DECODE,
                    ForwardMode.TARGET_VERIFY,
                    ForwardMode.DRAFT_EXTEND_V2,
                    ForwardMode.IDLE,
                ):
                    self.assertFalse(
                        fn(attn, SimpleNamespace(forward_mode=mode)),
                        msg=f"expected False for target {mode}",
                    )
            # Non-DCP draft backend (_dcp=1) never replicates Q, even on EXTEND.
            with patch(
                "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla.get_attn_backend",
                return_value=draft_backend,
            ):
                self.assertFalse(
                    fn(attn, SimpleNamespace(forward_mode=ForwardMode.EXTEND))
                )
                self.assertFalse(
                    fn(attn, SimpleNamespace(forward_mode=ForwardMode.DRAFT_EXTEND_V2))
                )

    def test_backend_dcp_v_weights_only_for_a_projecting_dcp_backend(self):
        from unittest.mock import patch

        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models.deepseek_common.attention_forward_methods import (
            forward_mla,
        )

        mod = forward_mla.__name__
        parallel = SimpleNamespace(dcp_replicate_q_proj=True, attn_dcp_size=8)
        w_vc_qrep = torch.zeros(1)
        attn = SimpleNamespace(
            w_vc_qrep=w_vc_qrep,
            is_dcp_q_replicate_phase=lambda fb: (
                forward_mla.DeepseekMLAForwardMixin.is_dcp_q_replicate_phase(attn, fb)
            ),
        )
        fn = forward_mla.DeepseekMLAForwardMixin._backend_dcp_v_weights
        extend = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        decode = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        with (
            patch(f"{mod}.get_parallel", return_value=parallel),
            patch(
                f"{mod}.current_platform",
                SimpleNamespace(runs_mla_dcp_in_model=lambda: False),
            ),
            patch(f"{mod}.is_kv_b_lora_active", return_value=False),
        ):
            for backend, mode, want in (
                (SimpleNamespace(_dcp=8, projects_dcp_values=True), extend, w_vc_qrep),
                (SimpleNamespace(_dcp=8, projects_dcp_values=True), decode, None),
                (SimpleNamespace(_dcp=8), extend, None),
                (SimpleNamespace(_dcp=1, projects_dcp_values=True), extend, None),
            ):
                with patch(f"{mod}.get_attn_backend", return_value=backend):
                    self.assertIs(fn(attn, mode), want, msg=f"{backend} {mode}")
            # A hybrid linear-attention model's wrapper forwards the flag.
            from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
                HybridLinearAttnBackend,
            )

            hybrid = object.__new__(HybridLinearAttnBackend)
            hybrid.full_attn_backend = SimpleNamespace(_dcp=8, projects_dcp_values=True)
            with patch(f"{mod}.get_attn_backend", return_value=hybrid):
                self.assertIs(fn(attn, extend), w_vc_qrep)
            attn.w_vc_qrep = None
            with patch(
                f"{mod}.get_attn_backend",
                return_value=SimpleNamespace(_dcp=8, projects_dcp_values=True),
            ):
                self.assertIsNone(fn(attn, extend))


class TestDcpShardDraftFlag(unittest.TestCase):
    def test_dsa_nextn_respects_env_flag_and_keeps_dflash_unsharded(self):
        from unittest.mock import patch

        from sglang.srt.configs.model_config import (
            dsa_draft_shards_under_dcp,
            mla_attention_dcp_size,
        )
        from sglang.srt.mem_cache.kv_cache_configurator import draft_loc_space_scale
        from sglang_tpu.tpu_platform import TpuSRTPlatform

        dsa_cfg = SimpleNamespace(
            architectures=["GlmMoeDsaForCausalLMNextN"],
            index_topk=2048,
        )
        dflash_cfg = SimpleNamespace(architectures=["DFlashDraftModel"])
        tpu_plat = TpuSRTPlatform()

        # Default (SGLANG_TPU_DCP_SHARD_DRAFT=True): DSA NEXTN shards with target.
        with (
            patch("sglang.srt.configs.model_config.current_platform", tpu_plat),
            tpu_envs.SGLANG_TPU_DCP_SHARD_DRAFT.override(True),
        ):
            self.assertTrue(dsa_draft_shards_under_dcp(dsa_cfg, 8))
            self.assertEqual(
                mla_attention_dcp_size(dsa_cfg, dcp_size=8, is_nextn=True), 8
            )
            self.assertEqual(
                draft_loc_space_scale(
                    hf_config=dsa_cfg, use_mla_backend=True, dcp_size=8
                ),
                1,
            )
            # DFlash / non-DSA remains unsharded under dcp_draft_pool_uses_token_pages.
            self.assertEqual(
                mla_attention_dcp_size(dflash_cfg, dcp_size=8, is_nextn=True), 1
            )
            self.assertEqual(
                draft_loc_space_scale(
                    hf_config=dflash_cfg, use_mla_backend=True, dcp_size=8
                ),
                8,
            )

        # Disabled (SGLANG_TPU_DCP_SHARD_DRAFT=False): A/B fallback to unsharded draft.
        with (
            patch("sglang.srt.configs.model_config.current_platform", tpu_plat),
            tpu_envs.SGLANG_TPU_DCP_SHARD_DRAFT.override(False),
        ):
            self.assertFalse(dsa_draft_shards_under_dcp(dsa_cfg, 8))
            self.assertEqual(
                mla_attention_dcp_size(dsa_cfg, dcp_size=8, is_nextn=True), 1
            )
            self.assertEqual(
                draft_loc_space_scale(
                    hf_config=dsa_cfg, use_mla_backend=True, dcp_size=8
                ),
                8,
            )

    def test_dcp_global_kv_lens_prefers_rpa_draft_kv_lens(self):
        from sglang_tpu.attention_pallas_mla_sparse import _dcp_global_kv_lens

        base_lens = torch.tensor([128, 256], dtype=torch.int32)
        draft_lens = torch.tensor([129, 257], dtype=torch.int32)
        backend = SimpleNamespace(
            forward_metadata=SimpleNamespace(dcp_kv_lens_global=base_lens)
        )
        fb_no_spec = SimpleNamespace(spec_info=None)
        self.assertIs(_dcp_global_kv_lens(backend, fb_no_spec), base_lens)
        fb_plain = SimpleNamespace(spec_info=SimpleNamespace(rpa_draft_kv_lens=None))
        self.assertIs(_dcp_global_kv_lens(backend, fb_plain), base_lens)
        fb_draft = SimpleNamespace(
            spec_info=SimpleNamespace(rpa_draft_kv_lens=draft_lens)
        )
        self.assertIs(_dcp_global_kv_lens(backend, fb_draft), draft_lens)

    def test_dcp_seed_select_only_keeps_prefill_row_slice_and_merges_seed_rows(self):
        from unittest.mock import patch

        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang_tpu.attention_pallas_mla_sparse import (
            TpuPallasSparseMlaAttnBackend,
            _dcp_seed_select_only,
        )

        world = 4
        num_tokens = 256
        bs = 2
        n_pick = 4
        kpool = 4
        topk = n_pick * kpool
        kv_lens = torch.tensor([128, 256], dtype=torch.int32)
        seed_select = torch.tensor([127, 255], dtype=torch.int64)
        seed_capture = torch.zeros((bs, topk + kpool - 1), dtype=torch.int32)

        fb = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            reuse_dsa_topk_indices=False,
            spec_info=SimpleNamespace(
                dsa_seed_topk_capture=seed_capture,
                dsa_seed_topk_select=seed_select,
            ),
        )
        self.assertIs(_dcp_seed_select_only(fb, kv_lens), seed_select)
        # Disallowed when reuse_dsa_topk_indices is True or select size != bs.
        fb_reuse = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            reuse_dsa_topk_indices=True,
            spec_info=fb.spec_info,
        )
        self.assertIsNone(_dcp_seed_select_only(fb_reuse, kv_lens))
        fb_mismatch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            reuse_dsa_topk_indices=False,
            spec_info=SimpleNamespace(
                dsa_seed_topk_capture=seed_capture,
                dsa_seed_topk_select=torch.tensor([127], dtype=torch.int64),
            ),
        )
        self.assertIsNone(_dcp_seed_select_only(fb_mismatch, kv_lens))

        # Wire _index_topk_kpool_dcp: full batch takes row-slice, only bs rows
        # cross the global all-gather + merge, and prepare_mtp_seed_indices
        # pops the merged seed.
        seen = {}
        local_idx = torch.arange(num_tokens * n_pick, dtype=torch.int32).reshape(
            num_tokens, n_pick
        )
        local_sc = torch.ones((num_tokens, n_pick), dtype=torch.int32)
        row_slice_sentinel = torch.full(
            (num_tokens, topk + kpool - 1), 7, dtype=torch.int32
        )
        seed_sentinel = torch.full((bs, topk + kpool - 1), 99, dtype=torch.int32)

        md = SimpleNamespace(
            dcp_kv_lens_global=kv_lens,
            page_indices=torch.zeros((8,), dtype=torch.int32),
            cu_q_lens=torch.tensor([0, 128, 256], dtype=torch.int32),
            distribution=torch.tensor([0, 0, bs], dtype=torch.int32),
            decode_query_size=1,
            segments="prefill",
            dcp_rank=torch.tensor([0], dtype=torch.int32),
        )
        pool = SimpleNamespace(
            get_kpool_raw_cache=lambda layer_id: torch.zeros((1,)),
            get_index_key_cache=lambda layer_id: torch.zeros((1,)),
        )
        backend = SimpleNamespace(
            _dcp=world,
            _dcp_group=None,
            _dcp_kpool_row_split=True,
            _topk=topk,
            _kpool_width=topk + kpool - 1,
            raw_ring_pages_cnt=0,
            forward_metadata=md,
            token_to_kv_pool=pool,
            _dcp_index_rows=lambda fb: SimpleNamespace(
                seq_lens=kv_lens,
                page_indices=md.page_indices,
                cu_q_lens=md.cu_q_lens,
                distribution=md.distribution,
                segments=1,
                raw_page_base=None,
            ),
            _dcp_rank_input=lambda: md.dcp_rank,
            _kpool_topk_dcp_op=lambda *a, **kw: (local_idx, local_sc),
            _topk_merge_dcp_op=lambda idx, sc, k: (
                seen.setdefault("merge_shape", tuple(idx.shape)),
                idx[0],
            )[1],
            _kpool_expand_op=lambda picked, kl, cu, dist, *rest: (
                seen.setdefault("expand_cu", cu.tolist()),
                seen.setdefault("expand_shape", tuple(picked.shape)),
                seed_sentinel,
            )[2],
            _index_topk_kpool_dcp_row_slice=lambda **kw: (
                seen.setdefault("row_slice_split", kw["split_rows"]),
                row_slice_sentinel,
            )[1],
        )
        backend._dcp_kpool_split_rows = lambda f, n: (
            TpuPallasSparseMlaAttnBackend._dcp_kpool_split_rows(backend, f, n)
        )
        backend._dcp_capture_global_seed = lambda **kw: (
            TpuPallasSparseMlaAttnBackend._dcp_capture_global_seed(backend, **kw)
        )

        with patch(
            "sglang_tpu.attention_pallas_mla_sparse._dcp_all_gather",
            side_effect=lambda x, group, w, rank, dim=0: x.repeat(w, 1, 1, 1),
        ):
            out = TpuPallasSparseMlaAttnBackend._index_topk_kpool_dcp(
                backend,
                forward_batch=fb,
                layer_id=0,
                query=torch.zeros((num_tokens, 1, 8)),
                key=torch.zeros((num_tokens, 8)),
                gate=torch.zeros((num_tokens, 8)),
                head_weights=torch.zeros((num_tokens, 1)),
                ape=torch.zeros((kpool, 8)),
                weight_scale=1.0,
                kpool=kpool,
            )

        self.assertIs(out, row_slice_sentinel)
        self.assertEqual(seen["row_slice_split"], num_tokens // world)
        self.assertEqual(seen["merge_shape"], (world, bs, n_pick))
        self.assertEqual(seen["expand_shape"], (bs, n_pick))
        self.assertEqual(seen["expand_cu"], [0, 1, 2])
        # prepare_mtp_seed_indices pops the stashed global seed once.
        popped = TpuPallasSparseMlaAttnBackend.prepare_mtp_seed_indices(
            backend, torch.zeros_like(seed_sentinel), ForwardMode.EXTEND
        )
        self.assertIs(popped, seed_sentinel)
        fallback = torch.ones_like(seed_sentinel)
        self.assertIs(
            TpuPallasSparseMlaAttnBackend.prepare_mtp_seed_indices(
                backend, fallback, ForwardMode.EXTEND
            ),
            fallback,
        )


if __name__ == "__main__":
    unittest.main()
