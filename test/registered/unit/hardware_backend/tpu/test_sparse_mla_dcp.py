"""Sparse MLA under decode context parallelism, host side.

The ranks run as threads over a summing all-reduce. Each rank's kernel stand-in
attends only the top-k entries its page stripe owns; gathering the heads,
attending and merging must give every rank its own heads of the unsharded
sparse attention.
The kernel on hardware: test/registered/tpu/unit/test_sparse_mla_dcp_kernel.py.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import threading
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.dcp.layout import remap_dcp_sparse_indices
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.attention_pallas_mla_sparse import TpuPallasSparseMlaAttnBackend
from sglang_tpu.attention_pallas_mla_sparse_dcp import index_page_indices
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
                    dcp_rank=torch.tensor([rank], dtype=torch.int32),
                ),
                _dcp_op=kernel,
                _dcp_group=group,
                _dcp=world,
                _zero_rope=False,
            )
            layer = SimpleNamespace(tp_q_head_num=heads, v_head_dim=dim)
            out = TpuPallasSparseMlaAttnBackend._forward_mla_dcp(
                backend, mine, None, layer, None, topk_indices=rows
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
                    dcp_rank=torch.tensor([rank], dtype=torch.int32),
                ),
                _dcp_op=kernel,
                _dcp_group=group,
                _dcp=world,
                _zero_rope=True,
            )
            layer = SimpleNamespace(tp_q_head_num=heads, v_head_dim=dim)
            out = TpuPallasSparseMlaAttnBackend._forward_mla_dcp(
                backend, mine, None, layer, None, topk_indices=rows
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
                backend, q_all, None, layer, None, q_rope=q_pe_all, topk_indices=rows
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
        self.assertIs(_index_kv_lens(backend, None), global_kv)
        expected = index_page_indices(stripe, num_seqs=2, dcp=4)
        torch.testing.assert_close(_index_page_indices(backend), expected)


if __name__ == "__main__":
    unittest.main()
