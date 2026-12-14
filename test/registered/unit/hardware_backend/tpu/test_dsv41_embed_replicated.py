# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_EMBED_REPLICATED: a vocab-parallel embedding (attention TP 8)
gathered whole on every rank at load, read inside compiled graphs with the
EMBED_ROWS kernel and no all-reduce. Here: the lookup equals the sharded lookup
plus the two-shot all-reduce's f32 sum bit for bit (zero rows for ids outside the
vocab, -0.0 to +0.0), the load-time refusals (tables with subnormal or non-finite
elements among them), the module patch and the hook. The row kernel and the
serving graphs are checked on TPU (the kernel runs in the DP8 recipes)."""

from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

W, V, D = 8, 64, 256


def _table(seed=0):
    gen = torch.Generator().manual_seed(seed)
    table = torch.randn(V, D, generator=gen).to(torch.bfloat16)
    table[3] = -0.0
    table[4] = 0.0
    table[5, ::7] = -0.0
    return table


def _allreduce_lookup(table, ids):
    """Each rank's VocabParallelEmbedding._embed_local_shard, then the two-shot
    all-reduce's arithmetic (column chunk c summed in f32 on rank c: its own
    partial, then the other ranks' in slot order)."""
    per = V // W
    parts = []
    for rank in range(W):
        start = rank * per
        inside = (ids >= start) & (ids < start + per)
        rows = table[start : start + per][torch.where(inside, ids - start, 0)]
        parts.append(rows.masked_fill(~inside[:, None], 0))
    chunk = D // W
    out = []
    for c in range(W):
        cols = slice(c * chunk, (c + 1) * chunk)
        total = parts[c][:, cols].float()
        for slot in range(W - 1):
            total = total + parts[(c - slot - 1) % W][:, cols].float()
        out.append(total.to(torch.bfloat16))
    return torch.cat(out, dim=1)


def _bits(x):
    return x.view(torch.int16)


def _embedding(tp_size=W, weight=None):
    """A VocabParallelEmbedding as rank 0 of tp_size holds it (no parallel state)."""
    from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

    emb = VocabParallelEmbedding.__new__(VocabParallelEmbedding)
    torch.nn.Module.__init__(emb)
    per = V // tp_size
    emb.weight = torch.nn.Parameter(
        (_table() if weight is None else weight)[:per].clone(), requires_grad=False
    )
    emb.tp_size, emb.tp_rank, emb.use_attn_tp_group = tp_size, 0, False
    emb.num_embeddings = emb.org_vocab_size = V
    emb.num_embeddings_per_partition = per
    emb.shard_indices = SimpleNamespace(org_vocab_start_index=0)
    emb.quant_method = UnquantizedEmbeddingMethod()
    emb.output_dtype = None
    emb.forward = lambda input_: "original"
    return emb


class TestLookup(CustomTestCase):
    def test_equals_the_sharded_lookup_and_all_reduce_bitwise(self):
        from sglang_tpu.models.deepseek_v41.embed_replicated import lookup

        table = _table()
        per = V // W
        edges = [0, 1, V - 1, 3, 4, 5] + [
            k * per + d for k in range(1, W) for d in (-1, 0)
        ]
        bad = [-1, -9, V, V + 3, 1 << 20]
        gen = torch.Generator().manual_seed(1)
        for rows in (5, 6, 10, 12, 24):
            for ids in (
                (edges + bad) * 2,
                torch.randint(-4, V + 4, (rows,), generator=gen).tolist(),
            ):
                ids = torch.tensor(ids[:rows])
                with self.subTest(rows=rows, ids=ids.tolist()):
                    want = _allreduce_lookup(table, ids)
                    got = lookup(table, ids, V, lambda t, i: t[i.long()])
                    self.assertTrue(torch.equal(_bits(got), _bits(want)))
        # The case the select exists for: a -0.0 row comes back +0.0.
        got = lookup(table, torch.tensor([3, 5]), V, lambda t, i: t[i.long()])
        self.assertFalse(bool((_bits(got) == -32768).any()))

    def test_element_classes_are_counted_on_bits(self):
        from sglang_tpu.models.deepseek_v41.embed_replicated import element_counts

        table = _table()
        self.assertEqual(element_counts(table)["subnormal"], 0)
        self.assertEqual(element_counts(table)["nonfinite"], 0)
        neg = int((_bits(table) == -32768).sum())
        self.assertEqual(element_counts(table)["neg_zero"], neg)
        bits = _bits(table).clone()
        bits[0, 0], bits[1, 1], bits[2, 2] = 1, -32767 + 0x41, 0x7FC0
        counts = element_counts(bits.view(torch.bfloat16), chunks=3)
        self.assertEqual((counts["subnormal"], counts["nonfinite"]), (2, 1))


class TestInstall(CustomTestCase):
    def _install(self, emb, full):
        from sglang_tpu.models.deepseek_v41 import embed_replicated as m
        from sglang_tpu.models.deepseek_v41 import embed_rows_in_graph

        gathered = []
        with (
            mock.patch(
                "sglang.srt.distributed.tensor_model_parallel_all_gather",
                lambda x, dim: gathered.append((x.shape, dim)) or full,
            ),
            # The row-gather op needs torch_tpu; compiled calls only.
            mock.patch.object(embed_rows_in_graph, "_op", object()),
        ):
            return m.install(emb), gathered

    def test_install_gathers_once_and_keeps_eager_calls(self):
        from sglang_tpu.models.deepseek_v41 import embed_replicated as m

        emb = _embedding()
        ok, gathered = self._install(emb, _table())
        self.assertTrue(ok)
        self.assertEqual(gathered, [((V // W, D), 0)])
        self.assertTrue(torch.equal(emb.get_buffer(m.TABLE), _table()))
        self.assertNotIn(m.TABLE, emb.state_dict())  # non-persistent
        patched = emb.forward
        self.assertEqual(self._install(emb, _table()), (True, []))  # idempotent
        self.assertIs(emb.forward, patched)
        # Outside a compiled graph (and for CPU ids) the original forward runs.
        self.assertEqual(emb(torch.tensor([1, 2])), "original")

    def test_refusals(self):
        from sglang_tpu.models.deepseek_v41 import embed_replicated as m

        self.assertEqual(
            m.refuse_reason(torch.nn.Embedding(4, 4)), "not_vocab_parallel"
        )
        self.assertEqual(m.refuse_reason(_embedding(tp_size=1)), "tp_size=1")
        emb = _embedding()
        emb.num_embeddings = V + 8
        self.assertEqual(m.refuse_reason(emb), "added_vocab")
        emb = _embedding()
        emb.use_attn_tp_group = True
        self.assertEqual(m.refuse_reason(emb), "attn_tp_group")
        bits = _bits(_table()).clone()
        bits[9, 9] = 1  # one subnormal element
        emb = _embedding()
        ok, _ = self._install(emb, bits.view(torch.bfloat16))
        self.assertFalse(ok)
        self.assertNotIn(m.TABLE, emb._buffers)
        self.assertEqual(emb.forward(None), "original")
        # A gather that misplaces this rank's rows fails the boot, on no rank alone.
        with self.assertRaisesRegex(RuntimeError, "does not hold rank 0's shard"):
            self._install(_embedding(), _table().roll(1, dims=0))

    def test_prepare_takes_the_target_only(self):
        from sglang_tpu.models.deepseek_v41 import embed_replicated as m

        tpu, cpu = SimpleNamespace(type="tpu"), SimpleNamespace(type="cpu")

        class DeepseekV4ForCausalLM(SimpleNamespace):
            pass

        class DeepseekV4ForCausalLMDSpark(SimpleNamespace):
            pass

        seen = []
        with mock.patch.object(m, "install", seen.append):
            target = DeepseekV4ForCausalLM(model=SimpleNamespace(embed_tokens="emb"))
            draft = DeepseekV4ForCausalLMDSpark(model=SimpleNamespace(embed_tokens="d"))
            self.assertEqual(m.prepare("r", target, tpu), "r")
            self.assertEqual(m.prepare("r", draft, tpu), "r")
            self.assertEqual(m.prepare("r", target, cpu), "r")
        self.assertEqual(seen, ["emb"])

    def test_hook_and_flag(self):
        """Off by default, keyed by compile_cache (it changes the compiled target
        and draft programs, F-0086), and the only hook is AFTER postprocess."""
        from sglang_tpu import compile_cache
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import embed_replicated as m

        flag = tpu_envs.SGLANG_TPU_DSV41_EMBED_REPLICATED
        self.assertFalse(flag.default)
        _, fields = compile_cache._scan_kernel_sources(
            compile_cache.kernel_source_roots()
        )
        self.assertIn(flag.name, fields)
        self.assertNotIn(flag.name, compile_cache._ENV_FIELDS_NOT_KEYED)
        with flag.override(False):
            self.assertEqual(m.hook_specs(), [])
        with flag.override(True):
            (spec,) = m.hook_specs()
        self.assertTrue(spec[0].endswith("DefaultModelLoader.postprocess_weights"))
        self.assertIs(spec[1], m.prepare)


if __name__ == "__main__":
    import unittest

    unittest.main()
