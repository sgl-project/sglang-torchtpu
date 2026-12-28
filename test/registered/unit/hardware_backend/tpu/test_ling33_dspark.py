# SPDX-License-Identifier: Apache-2.0
"""Ling-3.3's DSpark draft: its config inside the bundle, weights and gated MLA."""

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from sglang.srt.configs.bailing_hybrid import BailingMoeV3VLConfig
from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.configs.model_config import is_deepseek_dsa
from sglang.srt.speculative.draft_worker_common import make_draft_block_spec_info
from sglang.srt.speculative.dspark_components.dspark_config import (
    parse_dspark_draft_config,
    resolve_namespaced_dspark_draft_config,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.attention_pallas_rpa_v3 import TpuPallasRpaV3AttnBackend
from sglang_tpu.experimental.speculative.block_spec_worker import TpuBlockSpecWorker
from sglang_tpu.experimental.speculative.spec_ops import (
    build_draft_block_inputs,
    select_block_step,
    select_verify_rows,
    shift_row_positions,
)
from sglang_tpu.experimental.speculative.spec_utils import prompt_mrope_positions
from sglang_tpu.models.ling_v3_dspark import (
    LingDSparkAttention,
    LingV3ForCausalLMDSparkMLA,
)

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def bundle_config() -> BailingMoeV3VLConfig:
    """inclusionAI/Ling-3.3-flash-dspark's config.json: the target's, plus
    dspark_config. Only the fields these checks read."""
    config = BailingMoeV3VLConfig(
        architectures=["BailingMoeV3VLForConditionalGeneration"],
        text_config=dict(
            num_hidden_layers=16,
            layer_group_size=8,
            short_conv_kernel_size=4,
            index_topk=2048,
            index_compress_ratio=4,
            index_weighted_pooling=True,
            index_k_norm_type="LayerNorm",
            index_k_norm_eps=1e-6,
            mrope_section=[8, 12, 12],
            num_experts=512,
        ),
    )
    config.dspark_bundle_format = "namespaced_safetensors"
    config.dspark_bundle_version = 1
    config.dspark_config = dict(
        architectures=["LingV3ForCausalLMDSparkMLA"],
        attention_type="mla",
        num_hidden_layers=3,
        num_target_layers=16,
        target_layer_ids=[11, 13, 15],
        first_k_dense_replace=0,
        block_size=5,
        mask_token_id=156894,
        markov_rank=256,
        markov_head_type="vanilla",
        swa_window_size=2048,
        num_experts=128,
        num_experts_per_tok=4,
    )
    return config


class TestLingDsparkConfig(CustomTestCase):
    def test_draft_config_leaves_the_target_behind(self):
        """The draft owns no indexer, no KDA state and its own layer and expert
        counts, and the shared target config is not modified."""
        bundle = bundle_config()
        draft = resolve_namespaced_dspark_draft_config(bundle)
        self.assertFalse(is_deepseek_dsa(draft))
        self.assertIsNone(
            mambaish_config(
                SimpleNamespace(hf_config=draft, linear_attn_registry_result=None)
            )
        )
        self.assertEqual((draft.num_hidden_layers, draft.num_experts), (3, 128))
        self.assertTrue(is_deepseek_dsa(bundle))
        self.assertEqual(bundle.text_config.num_hidden_layers, 16)

    def test_rows_see_the_window_and_the_whole_block(self):
        from sglang.srt.layers.radix_attention import AttentionType
        from sglang.srt.models.dflash import _get_dflash_layer_attention_params

        draft = resolve_namespaced_dspark_draft_config(bundle_config())
        self.assertEqual(
            _get_dflash_layer_attention_params(draft, 2),
            (2048, AttentionType.ENCODER_ONLY),
        )

    def test_bundle_parses_as_a_dspark_draft(self):
        parsed = parse_dspark_draft_config(draft_hf_config=bundle_config())
        self.assertEqual(
            (parsed.gamma, parsed.target_layer_ids, parsed.mask_token_id),
            (5, [11, 13, 15], 156894),
        )
        self.assertEqual(
            (parsed.markov_rank, parsed.markov_head_type), (256, "vanilla")
        )
        self.assertTrue(parsed.is_mla)

    def test_plain_drafts_are_not_projected(self):
        self.assertIsNone(resolve_namespaced_dspark_draft_config(SimpleNamespace()))


class TestLingDsparkAttention(CustomTestCase):
    def test_each_head_is_gated_before_the_output_projection(self):
        attn = object.__new__(LingDSparkAttention)
        nn.Module.__init__(attn)
        attn.num_heads, attn.v_head_dim = 2, 3
        logits = torch.tensor([[0.0, 2.0], [-1.0, 5.0]])
        attn.g_proj = lambda hidden: (logits, None)
        out = torch.arange(12.0).view(2, 6)
        got = attn._gate_output(out, torch.zeros(2, 4))
        want = torch.stack(
            [
                torch.cat(
                    [out[t, h * 3 : h * 3 + 3] * logits[t, h].sigmoid() for h in (0, 1)]
                )
                for t in (0, 1)
            ]
        )
        torch.testing.assert_close(got, want)


class TestDraftBlockLength(CustomTestCase):
    def test_the_draft_attends_to_its_context_and_block_only(self):
        """The length RPA derives for the block forward ends with the block, so no
        leftover KV slot past it is visible, on either way the inputs are built."""
        width, seq_lens = 5, torch.tensor([10, 130, 0])
        worker = object.__new__(TpuBlockSpecWorker)
        worker._draft_runner = SimpleNamespace(
            attn_backend=object.__new__(TpuPallasRpaV3AttnBackend)
        )
        self.assertTrue(worker._draft_backend_adds_width)
        live = torch.tensor([True, True, False])
        plan = torch.cat(
            [seq_lens[:, None] + torch.arange(2 * width), seq_lens[:, None]], dim=1
        )
        tail = (live, 0, width)
        bonus = torch.zeros(3, dtype=torch.int64)
        rows = select_verify_rows(plan, seq_lens, width)
        ring = build_draft_block_inputs(bonus, rows, seq_lens, *tail, True)
        fused = select_block_step(
            plan, 1, seq_lens, width, bonus, *tail, torch.zeros(1), True
        ).draft_inputs
        for inputs in (ring, fused):
            # attention_pallas_rpa_base: kv_len = seq_lens + num_tokens_per_req.
            spec_info = make_draft_block_spec_info(draft_token_num=width, device="cpu")
            kv_lens = inputs.seq_lens + spec_info.num_tokens_per_req
            self.assertEqual(kv_lens[:2].tolist(), [15, 135])
            self.assertEqual(
                (kv_lens - width)[:2].tolist(),
                inputs.positions.view(3, -1)[:2, 0].tolist(),
            )

    def test_other_draft_backends_keep_the_post_block_length(self):
        worker = object.__new__(TpuBlockSpecWorker)
        worker._draft_runner = SimpleNamespace(attn_backend=object())
        self.assertFalse(worker._draft_backend_adds_width)


class TestDraftRopePositions(CustomTestCase):
    """Prompt rows rope the target's (t, h, w); generated rows move by the delta."""

    def _inputs(self):
        # Two text tokens, a 2x2 image at t=2, then text from position 4.
        table = torch.tensor(
            [[0, 1, 2, 2, 2, 2, 4], [0, 1, 2, 2, 3, 3, 4], [0, 1, 2, 3, 2, 3, 4]]
        )
        return SimpleNamespace(
            mrope_positions=table, mrope_position_delta=torch.tensor([[-2]])
        )

    def test_prompt_rows_follow_the_table_then_the_delta(self):
        mm_input = self._inputs()
        got = prompt_mrope_positions(
            prefix_lens=[1, 3], extend_lens=[8, 2], multimodal_inputs=[mm_input, None]
        )
        tail = torch.tensor([[5, 6]]).expand(3, -1)
        text = torch.tensor([[3, 4]]).expand(3, -1)
        want = torch.cat([mm_input.mrope_positions[:, 1:], tail, text], dim=1)
        torch.testing.assert_close(got, want)

    def test_generated_rows_move_by_their_request_delta(self):
        worker = object.__new__(TpuBlockSpecWorker)
        worker.device = "cpu"
        worker._ropes_mrope_positions = True
        batch = SimpleNamespace(multimodal_inputs=[None, self._inputs()])
        deltas = worker._mrope_deltas(batch, 4)
        self.assertEqual(deltas.tolist(), [0, -2, 0, 0])
        flat = torch.arange(8)
        self.assertEqual(
            shift_row_positions(flat, deltas).tolist(), [0, 1, 0, 1, 4, 5, 6, 7]
        )

    def test_text_batches_and_other_drafts_keep_token_indices(self):
        worker = object.__new__(TpuBlockSpecWorker)
        worker.device = "cpu"
        for ropes, mm_inputs in ((True, [None, None]), (True, None)):
            worker._ropes_mrope_positions = ropes
            batch = SimpleNamespace(multimodal_inputs=mm_inputs)
            self.assertIsNone(worker._mrope_deltas(batch, 2))
        worker._ropes_mrope_positions = False
        batch = SimpleNamespace(multimodal_inputs=[self._inputs()])
        self.assertIsNone(worker._mrope_deltas(batch, 2))


class _Recorder:
    """A parameter whose loader records the shard arguments it is called with."""

    def __init__(self):
        self.calls = []

    def weight_loader(self, param, value, *args, **kwargs):
        self.calls.append((args, kwargs))


class TestLingDsparkWeights(CustomTestCase):
    def _load(self, names):
        params = {
            name: _Recorder()
            for name in (
                "fc.weight",
                "norm.weight",
                "layers.0.self_attn.o_proj.weight",
                "layers.0.mlp.shared_experts.gate_up_proj.weight",
                "layers.0.mlp.experts.w13_weight",
                "layers.0.mlp.experts.w2_weight",
            )
        }
        model = SimpleNamespace(
            named_parameters=params.items,
            config=SimpleNamespace(num_experts=1),
            confidence_head=None,
            layers=[None],
        )
        LingV3ForCausalLMDSparkMLA.load_weights(model, [(n, None) for n in names])
        return params

    names = [
        "model.layers.0.mlp.gate.weight",  # the target's, skipped
        "dspark.target_proj.weight",
        "dspark.final_layernorm.weight",
        "dspark.confidence_head.proj.bias",  # unused under static verify
        "dspark.layers.0.attention.dense.weight",
        "dspark.layers.0.mlp.shared_experts.gate_proj.weight",
        "dspark.layers.0.mlp.shared_experts.up_proj.weight",
        "dspark.layers.0.mlp.experts.0.gate_proj.weight",
        "dspark.layers.0.mlp.experts.0.up_proj.weight",
        "dspark.layers.0.mlp.experts.0.down_proj.weight",
    ]

    def test_names_reach_their_shards(self):
        params = self._load(self.names)
        shared = params["layers.0.mlp.shared_experts.gate_up_proj.weight"]
        self.assertEqual([args for args, _ in shared.calls], [(0,), (1,)])
        w13 = params["layers.0.mlp.experts.w13_weight"]
        self.assertEqual(
            [kw for _, kw in w13.calls],
            [dict(shard_id="w1", expert_id=0), dict(shard_id="w3", expert_id=0)],
        )
        for param in params.values():
            self.assertTrue(param.calls)

    def test_every_piece_of_a_fused_parameter_is_required(self):
        for name in self.names:
            if "gate_proj" in name or "up_proj" in name or "down_proj" in name:
                with (
                    self.subTest(name=name),
                    self.assertRaisesRegex(ValueError, r"missing=\[\("),
                ):
                    self._load([n for n in self.names if n != name])

    def test_a_duplicate_cannot_stand_in_for_a_missing_piece(self):
        gate, up = self.names[-3:-1]
        names = [gate if name == up else name for name in self.names]
        with self.assertRaisesRegex(ValueError, rf"unexpected=\['{gate}'\]"):
            self._load(names)

    def test_an_unknown_name_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "unexpected"):
            self._load(self.names + ["dspark.layers.0.attention.indexer.wk.weight"])


if __name__ == "__main__":
    unittest.main()
