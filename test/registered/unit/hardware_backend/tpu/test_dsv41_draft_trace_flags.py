# SPDX-License-Identifier: Apache-2.0
"""The DSpark draft program traced with the tree's verify flags on.

Perf Lab T-316: a verify flag read in the backend's prepare_mqa_qkv, which the draft
attention also runs, broke the shared compile tracing of the draft at boot; the CPU
tests had only run that path on target-shaped layers.

Here the draft runs the real DSparkAttention (its own __init__, a small config)
through the serving hooks, as the block draft's trace does: tpu_dsv41_dspark_forward
-> dspark_forward -> each stage's attention (tpu_dsv41_dspark_attention ->
dspark_attention_forward -> the V4.1 backend's prepare_mqa_qkv) -> greedy_markov_drafts
-> the sharded Markov drafts. CSA2 (TPU only) and the Markov op are stubbed. With every
flag below that the tree defines on, at the draft block's 5 / 10 / 20 rows (1 / 2 / 4
requests x block 5) and the verify buckets' 6 / 12 / 24:
- the draft traces, its attention is the flags-off program (the same aten graph) with
  the same bits, and it never reaches the dense index scorer."""

import contextlib
import sys
import types
import unittest
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

# K-8 V-382 (b4-mk2-cov-r4k) plus r4's own indexer flag, at the trials' values.
FLAGS = {
    "SGLANG_TPU_DSV41_IDX_SCORER_V382": True,
    "SGLANG_TPU_DSV41_IDX_FUSED_TOPK_MAX_ROWS": 6,
}
BLOCK = 5  # DSpark block 5: the draft block forward runs 5 rows per request
REQUESTS = (1, 2, 4)
DRAFT_ROWS = tuple(n * BLOCK for n in REQUESTS)
VERIFY_ROWS = tuple(n * (BLOCK + 1) for n in REQUESTS)
STAGES = 3
HIDDEN = 64


def _config():
    return types.SimpleNamespace(
        model_type="deepseek_v41",
        hidden_size=HIDDEN,
        qk_rope_head_dim=64,  # the rope tables are 64 wide
        head_dim=128,
        num_attention_heads=4,
        o_groups=2,
        q_lora_rank=32,
        o_lora_rank=16,
        rms_norm_eps=1e-6,
        q_head_norm=False,
        compress_ratios=[0],
        num_key_value_heads=1,
        window_size=128,
        sliding_window=128,
        rope_theta=10000.0,
        max_position_embeddings=4096,
        rope_scaling=None,
    )


def _parallel():
    from sglang.srt.runtime_context import get_parallel

    # One rank, no process groups (wo_b reads the TP group for its memory window).
    return get_parallel().override(
        tp_size=1, tp_rank=0, attn_tp_size=1, attn_tp_rank=0, tp_group=None
    )


def _draft_attention(layer_id: int):
    """The real DSparkAttention, BF16 weights from a fixed seed."""
    from sglang.srt.models.deepseek_v4_dspark import DSparkAttention

    with _parallel():
        attn = DSparkAttention(_config(), layer_id, None, f"stages.{layer_id}")
    gen = torch.Generator().manual_seed(100 + layer_id)
    for param in attn.parameters():
        value = torch.randn(param.shape, generator=gen) * 0.05
        param.data = value.to(torch.bfloat16 if param.dim() > 1 else param.dtype)
    return attn


@contextlib.contextmanager
def _flags_on():
    """Every FLAGS entry the tree defines at its value; yields their names."""
    from sglang_tpu.envs import envs as tpu_envs

    applied = []
    with contextlib.ExitStack() as stack:
        for name, value in FLAGS.items():
            env = getattr(tpu_envs, name, None)
            if env is not None:
                stack.enter_context(env.override(value))
                applied.append(name)
        assert "SGLANG_TPU_DSV41_IDX_SCORER_V382" in applied, applied
        yield applied


class _Backend:
    """The V4.1 TPU backend's prepare_mqa_qkv, the real one; CSA2 replaced by q."""

    def __init__(self):
        from sglang_tpu.models.deepseek_v41 import attention_backend as ab

        self.impl = object.__new__(ab.DSV41TPUAttnBackend)
        self.impl.rope_owners = {}
        self.impl.qb_rope_op = None
        self.calls = []
        self.impl.forward = self._forward

    def _forward(self, q, k, v, layer, forward_batch, **kw):
        self.calls.append(kw)
        return q


class DraftTraceFlagsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stages = [_draft_attention(i) for i in range(STAGES)]

    def setUp(self):
        import sglang.srt.model_executor.forward_context as fc
        from sglang_tpu.kernels.deepseek_v41.index_selection.fp8 import dense_logits

        self.backend = _Backend()
        self.scored = []

        def scorer(*args, **kwargs):
            self.scored.append(kwargs)
            raise AssertionError("the draft reached the dense index scorer")

        for patch in (
            mock.patch.object(fc, "get_attn_backend", return_value=self.backend.impl),
            mock.patch.object(dense_logits, "_scorer_v382", side_effect=scorer),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    # -- the draft's attention ------------------------------------------------

    def _attention(self, attn, rows, seed=0):
        """One stage's attention through the serving hook: (out, q_norm outputs,
        wq_b inputs)."""
        from sglang_tpu.models.deepseek_v41 import hooks

        gen = torch.Generator().manual_seed(seed)
        hidden = (torch.randn(rows, HIDDEN, generator=gen) * 0.5).to(torch.bfloat16)
        positions = torch.arange(1000, 1000 + rows)
        normed, read = [], []
        handles = (
            attn.q_norm.register_forward_hook(lambda m, i, o: normed.append(o)),
            attn.wq_b.register_forward_pre_hook(lambda m, i: read.append(i[0])),
        )
        try:
            with _parallel():
                out = hooks.tpu_dsv41_dspark_attention(
                    None, attn, positions, hidden, None
                )
        finally:
            for handle in handles:
                handle.remove()
        return out, normed, read

    def test_every_flag_on_the_draft_attention_is_the_flags_off_program(self):
        from torch.fx.experimental.proxy_tensor import make_fx

        from sglang_tpu.models.deepseek_v41 import hooks

        def program(attn, rows):
            def fn(hidden, positions):
                with _parallel():
                    return hooks.tpu_dsv41_dspark_attention(
                        None, attn, positions, hidden, None
                    )

            hidden = torch.zeros(rows, HIDDEN, dtype=torch.bfloat16)
            return make_fx(fn)(hidden, torch.arange(rows)).code

        for rows in DRAFT_ROWS + VERIFY_ROWS:
            for attn in self.stages:
                with self.subTest(rows=rows, layer=attn.layer_id):
                    off, _, _ = self._attention(attn, rows)
                    graph_off = program(attn, rows)
                    with _flags_on():
                        on, normed, read = self._attention(attn, rows)
                        graph_on = program(attn, rows)
                    # The main wq_b reads the normed q_lora itself, as flags off.
                    self.assertEqual(len(read), 1)
                    self.assertIs(read[0], normed[0])
                    self.assertEqual(graph_on, graph_off)
                    self.assertTrue(
                        torch.equal(on.view(torch.int16), off.view(torch.int16))
                    )
        self.assertTrue(self.backend.calls)
        for kw in self.backend.calls:
            self.assertEqual(kw["compress_ratio"], 0)  # SWA only: no index layer
        self.assertEqual(self.scored, [])

    # -- the whole draft forward ----------------------------------------------

    def _draft_forward(self, requests):
        """hooks.tpu_dsv41_dspark_forward over the real stages' attention, the
        Markov drafts on the sharded path (op stubbed), as the block draft's trace."""
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang_tpu.models.deepseek_v41 import hooks
        from sglang_tpu.models.deepseek_v41 import markov_shard as ms

        rows = requests * BLOCK
        stages = self.stages

        def original(model, input_ids, positions, forward_batch, *args, **kwargs):
            x = model.embed[input_ids].to(torch.bfloat16)
            for attn in stages:
                x = x + hooks.tpu_dsv41_dspark_attention(
                    None, attn, positions, x, forward_batch
                )
            return LogitsProcessorOutput(next_token_logits=None, hidden_states=x)

        head = torch.nn.Module()
        head.vocab_size = 64
        head.markov_w1 = torch.nn.Linear(8, 64, bias=False)
        setattr(head, ms._W1, torch.zeros(8, 4, dtype=torch.bfloat16))
        setattr(head, ms._W2, torch.zeros(8, 4, dtype=torch.bfloat16))
        setattr(head, ms._RANK, torch.zeros(1, dtype=torch.int32))
        model = types.SimpleNamespace(
            gamma=BLOCK,
            sample_from_anchor=True,
            markov_head=head,
            lm_head=types.SimpleNamespace(weight=torch.zeros(8, HIDDEN)),
            embed=torch.randn(64, HIDDEN, generator=torch.Generator().manual_seed(3)),
            stages=[types.SimpleNamespace(norm=lambda x: x)],
            collapse_hc_head=lambda x: x,
        )
        built = []

        def build(*key, **kw):
            built.append(kw)
            return lambda x, prev, *rest: torch.zeros(
                prev.shape[0], BLOCK, dtype=torch.int32
            )

        input_ids = torch.arange(rows) % 64
        fb = types.SimpleNamespace(
            spec_info=types.SimpleNamespace(draft_token_num=BLOCK),
            forward_mode=types.SimpleNamespace(is_target_verify=lambda: False),
            batch_size=requests,
        )
        previous = torch.compiler._is_compiling_flag
        with (
            _parallel(),
            mock.patch.object(ms, "applies", return_value=True),
            mock.patch.object(ms, "_build_op", side_effect=build),
            mock.patch.object(ms, "_fp8_head", return_value=False),
            mock.patch("torch.distributed.get_world_size", return_value=8),
            mock.patch(
                "sglang_tpu.attn_tp_runtime.dsv41_tp8_layout_enabled",
                return_value=True,
            ),
        ):
            # As direct_compile's trace: torch.compiler.is_compiling() is True.
            torch.compiler._is_compiling_flag = True
            try:
                out = hooks.tpu_dsv41_dspark_forward(
                    original, model, input_ids, torch.arange(rows), fb
                )
            finally:
                torch.compiler._is_compiling_flag = previous
        return out, built

    def test_the_draft_forward_traces_with_every_flag_on(self):
        for requests in REQUESTS:
            with self.subTest(rows=requests * BLOCK):
                with _flags_on():
                    out, built = self._draft_forward(requests)
                self.assertEqual(tuple(out.next_draft_tokens.shape), (requests, BLOCK))
                self.assertEqual(len(built), 1)
                self.assertEqual(self.scored, [])


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
