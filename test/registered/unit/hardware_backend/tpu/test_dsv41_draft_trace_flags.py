# SPDX-License-Identifier: Apache-2.0
"""The DSpark draft program traced with the TP8 layout's verify flags on.

Perf Lab T-316: with SGLANG_TPU_DSV41_IDX_MAIN_Q_FENCE on, the shared compile tracing
of the draft failed at boot: the backend's prepare_mqa_qkv, which the draft attention
also runs, read ``layer.indexer`` on the draft's DSparkAttention, which has none. The
CPU tests had only run that path on target-shaped layers. A verify flag read in a
kernel the draft could share (the dense index scorer, K-8 V-382) gets the same check.

Here the draft runs the real DSparkAttention (its own __init__, a small config)
through the serving hooks, as the block draft's trace does: tpu_dsv41_dspark_forward
-> dspark_forward -> each stage's attention (tpu_dsv41_dspark_attention ->
dspark_attention_forward -> the V4.1 backend's prepare_mqa_qkv) -> greedy_markov_drafts
-> the sharded Markov drafts. CSA2 (TPU only) and the Markov op are stubbed. With every
flag the tree defines on, at the draft block's 5 / 10 / 20 rows (1 / 2 / 4 requests x
block 5) and the verify buckets' 6 / 12 / 24:
- the draft traces, never reaches the fence or the dense index scorer, and its
  attention is the flags-off program (the same aten graph) with the same bits;
- the target's index layers still fence, and the draft's log lines (its stage ids
  restart at 0) do not shadow theirs."""

import contextlib
import sys
import types
import unittest
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

# r6 + r5 (b4-mk2-cov-r7), K-8 V-382 (b4-mk2-cov-r4k) with r4's own indexer flag,
# and r8 (b4-mk2-cov-r9), at the trials' values; each tree sets the ones it defines
# and must define the r7 four and V-382's flag.
FLAGS = {
    "SGLANG_TPU_DSV41_IDX_MAIN_Q_FENCE": True,
    "SGLANG_TPU_DSV41_MAIN_RECORDS_SMALL_FUSED": True,
    "SGLANG_TPU_DSV41_MARKOV_REPLICATED_ROWS": True,
    "SGLANG_TPU_DSV41_L2_VERIFY_MK_ENGRAM_EXIT": True,
    "SGLANG_TPU_DSV41_IDX_SCORER_V382": True,
    "SGLANG_TPU_DSV41_IDX_FUSED_TOPK_MAX_ROWS": 6,
    "SGLANG_TPU_DSV41_ENGRAM_HBM_DMA_GATHER": True,
    "SGLANG_TPU_DSV41_ENGRAM_HBM_TP8_ALL_GATHER": True,
    "SGLANG_TPU_DSV41_IDX_PUBLISH_ASYNC_MAX_ROWS": 24,
    "SGLANG_TPU_DSV41_IDX_PUBLISH_ASYNC_WIDTH": 24576,
}
REQUIRED_FLAGS = tuple(list(FLAGS)[:5])
BLOCK = 5  # DSpark block 5: the draft block forward runs 5 rows per request
REQUESTS = (1, 2, 4)
DRAFT_ROWS = tuple(n * BLOCK for n in REQUESTS)
VERIFY_ROWS = tuple(n * (BLOCK + 1) for n in REQUESTS)
STAGES = 3
HIDDEN = 64
FENCE_LOGGER = "sglang_tpu.models.deepseek_v41.main_q_fence"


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
        assert set(REQUIRED_FLAGS) <= set(applied), applied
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
        from sglang_tpu.models.deepseek_v41 import main_q_fence

        self.backend = _Backend()
        self.fenced = []
        self.scored = []

        def fence(x):
            self.fenced.append(x)
            return x.clone()

        def scorer(*args, **kwargs):
            self.scored.append(kwargs)
            raise AssertionError("the draft reached the dense index scorer")

        for patch in (
            mock.patch.object(fc, "get_attn_backend", return_value=self.backend.impl),
            mock.patch.object(main_q_fence, "fence", side_effect=fence),
            mock.patch.object(main_q_fence, "_LOGGED", set()),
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
                    self.assertEqual(self.fenced, [])
                    # The main wq_b reads the normed q_lora itself, as flags off.
                    self.assertEqual(len(read), 1)
                    self.assertIs(read[0], normed[0])
                    self.assertEqual(graph_on, graph_off)
                    self.assertTrue(
                        torch.equal(on.view(torch.int16), off.view(torch.int16))
                    )
        self.assertTrue(self.backend.calls)
        for kw in self.backend.calls:
            # SWA only: no main records, no index layer
            self.assertEqual(kw["compress_ratio"], 0)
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
                self.fenced.clear()
                with _flags_on(), self.assertLogs(FENCE_LOGGER, level="INFO") as logs:
                    out, built = self._draft_forward(requests)
                self.assertEqual(tuple(out.next_draft_tokens.shape), (requests, BLOCK))
                self.assertEqual(self.fenced, [])
                self.assertEqual(self.scored, [])
                # MARKOV_REPLICATED_ROWS reached the draft's Markov op.
                self.assertEqual(built, [{"replicated_rows": True}])
                text = "\n".join(logs.output)
                for attn in self.stages:
                    self.assertIn(
                        f"site=idx_main_q_fence draft_stage={attn.layer_id} "
                        f"rows={requests * BLOCK} used=False why=draft",
                        text,
                    )
                # No line under a target layer's (layer, rows) key.
                self.assertNotIn(" layer=", text)

    # -- the target's index layers ---------------------------------------------

    def _target_layer(self, layer_id, indexer):
        """A target attention layer with the draft module's projections and an
        ``indexer`` attribute (a module on index layers, None elsewhere)."""
        attn = self.stages[0]
        return types.SimpleNamespace(
            layer_id=layer_id,
            q_head_norm=False,
            q_norm=attn.q_norm,
            wq_b=attn.wq_b,
            n_local_heads=attn.n_local_heads,
            head_dim=attn.head_dim,
            q_lora_rank=attn.q_lora_rank,
            freqs_cis=attn.freqs_cis,
            kv_norm=attn.kv_norm,
            wkv=attn.wkv,
            indexer=indexer,
        )

    def _prepare(self, layer, rows):
        gen = torch.Generator().manual_seed(rows)
        x = (torch.randn(rows, HIDDEN, generator=gen) * 0.5).to(torch.bfloat16)
        q_lora = (torch.randn(rows, 32, generator=gen) * 0.5).to(torch.bfloat16)
        with _parallel():
            return self.backend.impl.prepare_mqa_qkv(
                layer, x, q_lora, None, torch.arange(rows)
            )

    def test_target_index_layers_still_fence_at_6_12_24_rows(self):
        with _flags_on():
            for rows in VERIFY_ROWS:
                with self.subTest(rows=rows):
                    self.fenced.clear()
                    self._prepare(self._target_layer(2, object()), rows)
                    self.assertEqual(len(self.fenced), 1)
                    self.fenced.clear()
                    self._prepare(self._target_layer(0, None), rows)
                    self.assertEqual(self.fenced, [])

    def test_draft_lines_do_not_shadow_the_target_lines(self):
        """Draft stage 2 traces first at 6 rows; target layer 2 at 6 rows still
        fences and logs its own line."""
        with _flags_on(), self.assertLogs(FENCE_LOGGER, level="INFO") as logs:
            self._attention(self.stages[2], 6)
            self._prepare(self._target_layer(2, object()), 6)
        text = "\n".join(logs.output)
        self.assertIn("draft_stage=2 rows=6 used=False why=draft", text)
        self.assertIn(
            "site=idx_main_q_fence layer=2 rows=6 used=True why=index_layer", text
        )
        self.assertEqual(len(self.fenced), 1)


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
