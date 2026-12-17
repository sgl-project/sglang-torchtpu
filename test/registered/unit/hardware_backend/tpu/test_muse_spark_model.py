"""CPU tests for the Muse Spark TPU model's checkpoint mapping, config, and PP."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from parameterized import parameterized

from sglang.srt.configs.model_config import get_hybrid_layer_ids
from sglang.srt.configs.muse_spark import MuseSparkConfig
from sglang.srt.layers.quantization.modelopt_quant import ModelOptQuantConfig
from sglang.srt.runtime_context import SpawnRanks, get_parallel, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import rank_size
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.muse_spark import (
    MuseSparkForConditionalGeneration,
    MuseSparkInterleavedRope,
    MuseSparkMoE,
    MuseSparkRMSNorm,
    _experts_quant_config,
    _HostQuantizedFp8Config,
    _param_name,
    _to_interleaved_rope,
    _uses_quantized_experts,
    free_native_weights_replaced_by_ep_megakernel,
)
from sglang_tpu.quantization.modelopt_fp4 import TpuModelOptCompatibleFp4Config

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_LAYER = "model.language_model.layers.3."


def _rotate_half_rope(x, positions, base):
    """HF reference RoPE: rotates the pairs (i, i + d/2)."""
    head_dim = x.shape[-1]
    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
    )
    angles = positions.double()[:, None] * inv_freq
    cos = torch.cat([angles.cos(), angles.cos()], -1).float()[:, None]
    sin = torch.cat([angles.sin(), angles.sin()], -1).float()[:, None]
    first, second = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-second, first], -1) * sin


class TestMuseSparkExpertQuantConfig(CustomTestCase):
    def test_excluded_layers_use_fp8_unless_bf16_is_enabled(self):
        nvfp4 = MagicMock(spec=ModelOptQuantConfig)
        nvfp4.exclude_modules = ["layers.0.", "layers.61."]
        first, middle = "model.layers.0.mlp.experts", "model.layers.1.mlp.experts"
        self.assertIsInstance(
            _experts_quant_config(nvfp4, first), _HostQuantizedFp8Config
        )
        self.assertIs(_experts_quant_config(nvfp4, middle), nvfp4)
        bf16_flag = tpu_envs.SGLANG_TPU_ENABLE_MUSE_BF16_FIRST_LAST_LAYER_EXPERTS
        with bf16_flag.override(True):
            self.assertIsNone(_experts_quant_config(nvfp4, first))
            self.assertIs(_experts_quant_config(nvfp4, middle), nvfp4)
            # A BF16 checkpoint keeps every layer FP8, not only the first and last.
            self.assertIsInstance(
                _experts_quant_config(None, middle), _HostQuantizedFp8Config
            )
            with tpu_envs.SGLANG_TPU_MUSE_MEGAKERNEL.override(True):
                with self.assertRaisesRegex(ValueError, "MUSE_MEGAKERNEL"):
                    _experts_quant_config(nvfp4, first)

    def test_checkpoint_module_paths_keep_first_and_last_experts_unquantized(self):
        """The released NVFP4 config lists the BF16 experts as checkpoint module
        paths too, and ModelOpt reads those; layers 0 and 61 must stay unquantized."""
        nvfp4 = TpuModelOptCompatibleFp4Config.from_config(
            {
                "quant_algo": "NVFP4",
                "group_size": 16,
                "exclude_modules": ["layers.0.", "layers.61.", "self_attn", "lm_head"],
                "modules_to_not_convert": [
                    "lm_head",
                    "model.language_model.layers.0.mlp.experts",
                    "model.language_model.layers.1.mlp.pre_expert_proj",
                    "model.language_model.layers.61.mlp.experts",
                ],
            }
        )
        # What the model loader does with the entry class's mapper.
        nvfp4.apply_weight_name_mapper(
            MuseSparkForConditionalGeneration.hf_to_sglang_mapper
        )
        for layer, quantized in ((0, False), (1, True), (6, True), (61, False)):
            experts = f"model.layers.{layer}.mlp.experts"
            with self.subTest(experts=experts):
                self.assertEqual(_uses_quantized_experts(nvfp4, experts), quantized)

    def test_nvfp4_moe_method_reports_runner_backend(self):
        """FusedMoE reads get_moe_runner_backend() right after create_moe_runner;
        the TPU NVFP4 method never set the backend it returns (AttributeError)."""
        from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
        from sglang.srt.layers.moe.utils import MoeRunnerBackend
        from sglang_tpu.quantization import modelopt_fp4

        nvfp4 = TpuModelOptCompatibleFp4Config.from_config(
            {"quant_algo": "NVFP4", "group_size": 16}
        )
        method = modelopt_fp4.TpuModelOptNvFp4FusedMoEMethod(nvfp4)
        backend = MoeRunnerBackend.PALLAS_TPU_FUSED_RS
        with (
            patch.object(modelopt_fp4, "get_moe_runner_backend", return_value=backend),
            patch("sglang_tpu.moe.pallas.fused_moe_op._build_fused_moe_op"),
        ):
            method.create_moe_runner(torch.nn.Module(), MoeRunnerConfig())
        self.assertIs(method.get_moe_runner_backend(torch.nn.Module()), backend)


class TestMuseSparkSlotCombine(CustomTestCase):
    def test_expert_tp_sums_partial_outputs_before_the_norm(self):
        norm = MuseSparkRMSNorm(4, eps=1e-8, gain_center=1.0, scale_input=True)
        torch.nn.init.zeros_(norm.weight)
        moe = torch.nn.Module()
        moe.tp_size = moe.moe_tp_size = 2
        moe.post_expert_norm = norm
        mine = torch.arange(1.0, 25.0).reshape(2, 3, 4).to(torch.bfloat16)
        peer = mine.flip(-1)
        weights = torch.tensor([[0.5, 0.3, 0.2], [0.1, 0.2, 0.7]])

        with patch(
            "sglang_tpu.models.muse_spark.tensor_model_parallel_all_reduce",
            side_effect=lambda x: x + peer.float(),
        ) as all_reduce:
            combined = MuseSparkMoE._combine_slots(moe, mine, weights)

        all_reduce.assert_called_once()
        full = norm(mine.float() + peer.float())
        expected = (full * weights.unsqueeze(-1)).sum(dim=1)
        self.assertEqual(combined.dtype, torch.bfloat16)
        self.assertTrue(torch.allclose(combined.float(), expected, atol=1e-2))


class TestMuseSparkCheckpointMapping(CustomTestCase):
    def test_param_names(self):
        cases = {
            "lm_head.weight": "lm_head.weight",
            "model.language_model.norm.weight": "model.norm.weight",
            _LAYER
            + "self_attn.q_proj.weight": "model.layers.3.self_attn.q_proj.weight",
            _LAYER
            + "self_attn.gate_proj.weight": "model.layers.3.self_attn.gate_proj.weight",
            _LAYER + "mlp.gate.weight": "model.layers.3.mlp.gate.weight",
            _LAYER
            + "mlp.gate.e_score_correction_bias": "model.layers.3.mlp.e_score_correction_bias",
            _LAYER
            + "mlp.experts.post_expert_norm.weight": "model.layers.3.mlp.post_expert_norm.weight",
            _LAYER
            + "mlp.experts.gate_up_proj": "model.layers.3.mlp.experts.w13_weight",
            _LAYER
            + "mlp.experts.gate_up_proj_weight_scale": "model.layers.3.mlp.experts.w13_weight_scale",
            _LAYER
            + "mlp.experts.gate_up_proj_weight_scale_2": "model.layers.3.mlp.experts.w13_weight_scale_2",
            _LAYER + "mlp.experts.down_proj": "model.layers.3.mlp.experts.w2_weight",
            _LAYER
            + "mlp.experts.down_proj_weight_scale_2": "model.layers.3.mlp.experts.w2_weight_scale_2",
            _LAYER + "mlp.experts.gate_up_proj_input_scale": None,
            "model.vision_tower.layers.0.attn.qkv.weight": None,
            "model.audio_tower.proj.weight": None,
        }
        for checkpoint_name, expected in cases.items():
            with self.subTest(checkpoint_name):
                self.assertEqual(_param_name(checkpoint_name), expected)

    def test_qk_permutation_matches_half_split_rope(self):
        torch.manual_seed(0)
        heads, head_dim, hidden, tokens, base = 3, 8, 16, 5, 500000.0
        weight = torch.randn(heads * head_dim, hidden)
        x = torch.randn(tokens, hidden)
        positions = torch.tensor([0, 1, 7, 100, 4095])

        reference = _rotate_half_rope(
            (x @ weight.t()).view(tokens, heads, head_dim), positions, base
        )
        rope = MuseSparkInterleavedRope(head_dim, max_position=4096, base=base)
        permuted = x @ _to_interleaved_rope(weight, heads).t()
        rotated, _ = rope(positions, permuted, permuted)
        # Interleaved pair i holds the reference's dims (i, i + d/2).
        expected = (
            reference.view(tokens, heads, 2, head_dim // 2)
            .transpose(2, 3)
            .reshape(tokens, heads * head_dim)
        )
        torch.testing.assert_close(rotated, expected, rtol=1e-5, atol=1e-5)


class TestMuseSparkConfig(CustomTestCase):
    def test_nested_config_and_swa_layers(self):
        layer_types = ["sliding_attention", "full_attention"] * 2
        config = MuseSparkConfig(
            architectures=["MuseSparkForConditionalGeneration"],
            text_config={
                "num_hidden_layers": 4,
                "layer_types": layer_types,
                "layer_rope_theta": [500000.0, 0, 500000.0, 0],
                "mlp_layer_types": ["sparse"] * 4,
            },
        )
        text = config.text_config
        self.assertEqual(text.model_type, "muse_spark_text")
        self.assertTrue(text.is_hybrid_swa)
        swa, full = get_hybrid_layer_ids(config.architectures, text)
        self.assertEqual(swa, [0, 2])
        self.assertEqual(full, [1, 3])


class _StubAttn(torch.nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.proj = torch.nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)

    def forward(self, positions, x, forward_batch):
        return self.proj(x)


class _StubMlp(torch.nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.proj = torch.nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)

    def forward(self, x, router_input):
        return self.proj(x)


def _build_stub_text_stage(
    num_layers: int,
    start_layer: int,
    end_layer: int,
    *,
    is_first: bool,
    is_last: bool,
    ref_layers: list | None = None,
    ref_embed: torch.nn.Module | None = None,
    ref_norm: torch.nn.Module | None = None,
):
    from types import SimpleNamespace

    from sglang.srt.layers.utils import PPMissingLayer
    from sglang_tpu.models.muse_spark import (
        MuseSparkGatedResidual,
        MuseSparkRMSNorm,
        MuseSparkTextModel,
    )

    hidden, vocab = 16, 32
    stage = torch.nn.Module.__new__(MuseSparkTextModel)
    torch.nn.Module.__init__(stage)
    stage.config = SimpleNamespace(
        hidden_size=hidden,
        vocab_size=vocab,
        num_hidden_layers=num_layers,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        residual_gate_temperature=1.0,
    )
    stage.pp_group = SimpleNamespace(is_first_rank=is_first, is_last_rank=is_last)
    stage.layers_to_capture = []
    stage._capture_slots_by_layer = {}
    stage.start_layer = start_layer
    stage.end_layer = end_layer
    stage.embed_tokens = (
        (
            ref_embed
            if ref_embed is not None
            else torch.nn.Embedding(vocab, hidden, dtype=torch.bfloat16)
        )
        if is_first
        else PPMissingLayer()
    )

    def _make_layer(idx: int):
        if ref_layers is not None:
            return ref_layers[idx]
        layer = torch.nn.Module()
        layer.input_layernorm = MuseSparkRMSNorm(hidden, eps=1e-5, gain_center=1.0)
        torch.nn.init.normal_(layer.input_layernorm.weight, std=0.1)
        layer.self_attn = _StubAttn(hidden)
        layer.post_attention_layernorm = MuseSparkRMSNorm(
            hidden, eps=1e-8, has_weight=False
        )
        layer.post_attention_residual_gate = MuseSparkGatedResidual(
            hidden, temperature=1.0
        )
        torch.nn.init.normal_(layer.post_attention_residual_gate.gate, std=0.5)
        layer.post_attention_residual_gate.precompute_coefficients()
        layer.pre_feedforward_layernorm = MuseSparkRMSNorm(
            hidden, eps=1e-5, gain_center=1.0
        )
        torch.nn.init.normal_(layer.pre_feedforward_layernorm.weight, std=0.1)
        layer.mlp = _StubMlp(hidden)
        layer.post_feedforward_layernorm = MuseSparkRMSNorm(
            hidden, eps=1e-8, gain_center=1.0, scale_input=True
        )
        torch.nn.init.normal_(layer.post_feedforward_layernorm.weight, std=0.1)
        layer.post_feedforward_residual_gate = MuseSparkGatedResidual(
            hidden, temperature=1.0
        )
        torch.nn.init.normal_(layer.post_feedforward_residual_gate.gate, std=0.5)
        layer.post_feedforward_residual_gate.precompute_coefficients()

        def _fwd(positions, stream, forward_batch, lyr=layer):
            attn_in = lyr.input_layernorm(stream).to(torch.bfloat16)
            stream = lyr.post_attention_residual_gate(
                stream,
                lyr.post_attention_layernorm(
                    lyr.self_attn(positions, attn_in, forward_batch)
                ),
            )
            router_in = lyr.pre_feedforward_layernorm(stream)
            return lyr.post_feedforward_residual_gate(
                stream,
                lyr.post_feedforward_layernorm(
                    lyr.mlp(router_in.to(torch.bfloat16), router_in)
                ),
            )

        layer.forward = _fwd
        return layer

    stage.layers = torch.nn.ModuleList(
        [
            _make_layer(i) if start_layer <= i < end_layer else PPMissingLayer()
            for i in range(num_layers)
        ]
    )
    if is_last:
        if ref_norm is not None:
            stage.norm = ref_norm
        else:
            stage.norm = MuseSparkRMSNorm(hidden, eps=1e-5)
            torch.nn.init.normal_(stage.norm.weight, std=0.1)
    else:
        stage.norm = PPMissingLayer()
    return stage


class TestMuseSparkPipelineParallel(CustomTestCase):
    def test_declares_fp32_pp_transfer_dtype(self):
        from sglang_tpu.models.muse_spark import (
            MuseSparkForConditionalGeneration as TextWrapper,
        )
        from sglang_tpu.models.muse_spark_omni import (
            MuseSparkForConditionalGeneration as OmniWrapper,
        )

        self.assertIs(TextWrapper.pp_transfer_dtype, torch.float32)
        self.assertIs(OmniWrapper.pp_transfer_dtype, torch.float32)
        self.assertTrue(TextWrapper.relays_pp_aux_hidden_states)
        self.assertTrue(OmniWrapper.relays_pp_aux_hidden_states)

    def test_fp32_pp_handoff_and_aux_relay_match_pp1_bit_for_bit(self):
        from sglang.srt.model_executor.forward_batch_info import PPProxyTensors

        torch.manual_seed(42)
        num_layers = 6
        capture_ids = [5, 0, 3, 0]  # non-sorted + duplicate slot coverage
        pp1 = _build_stub_text_stage(
            num_layers, 0, num_layers, is_first=True, is_last=True
        )
        pp1._set_layers_to_capture(capture_ids)

        stages = [
            _build_stub_text_stage(
                num_layers,
                s,
                e,
                is_first=(s == 0),
                is_last=(e == num_layers),
                ref_layers=list(pp1.layers),
                ref_embed=pp1.embed_tokens,
                ref_norm=pp1.norm,
            )
            for s, e in ((0, 2), (2, 4), (4, 6))
        ]
        for st in stages:
            st._set_layers_to_capture(capture_ids)

        input_ids = torch.tensor([1, 7, 13, 29])
        positions = torch.arange(4)

        ref_hidden, ref_aux = pp1(input_ids, positions, None)

        proxy = None
        for st in stages[:-1]:
            proxy = st(input_ids, positions, None, pp_proxy_tensors=proxy)
            self.assertIsInstance(proxy, PPProxyTensors)
            self.assertEqual(proxy.tensors["hidden_states"].dtype, torch.float32)
            self.assertEqual(proxy.tensors["residual"].dtype, torch.float32)
            self.assertEqual(proxy.tensors["aux_hidden_states"].dtype, torch.bfloat16)
        pp_hidden, pp_aux = stages[-1](
            input_ids, positions, None, pp_proxy_tensors=proxy
        )
        self.assertTrue(torch.equal(pp_hidden, ref_hidden))
        self.assertTrue(torch.equal(pp_aux, ref_aux))

        # Truncating the inter-stage residual stream to bf16 breaks bit-exact parity.
        bf16_proxy = None
        for st in stages[:-1]:
            out = st(input_ids, positions, None, pp_proxy_tensors=bf16_proxy)
            bf16_proxy = PPProxyTensors(
                {
                    "hidden_states": out.tensors["hidden_states"].to(torch.bfloat16),
                    "residual": out.tensors["residual"].to(torch.bfloat16),
                    "aux_hidden_states": out.tensors["aux_hidden_states"],
                }
            )
        bf16_hidden, _ = stages[-1](
            input_ids, positions, None, pp_proxy_tensors=bf16_proxy
        )
        self.assertFalse(torch.equal(bf16_hidden, ref_hidden))

    def test_dflash_marks_every_stage_and_unpacks_on_last_stage_only(self):
        from types import SimpleNamespace

        from sglang_tpu.models.muse_spark import (
            MuseSparkForConditionalGeneration,
            MuseSparkTextModel,
        )

        for start, end, is_last, expected_slots in (
            (0, 2, False, {1: [0]}),
            (2, 4, False, {}),
            (4, 6, True, {5: [1]}),
        ):
            stage = _build_stub_text_stage(
                6, start, end, is_first=(start == 0), is_last=is_last
            )
            wrapper = SimpleNamespace(
                text_config=SimpleNamespace(num_hidden_layers=6),
                pp_group=SimpleNamespace(is_last_rank=is_last),
                model=stage,
                capture_aux_hidden_states=False,
            )
            MuseSparkForConditionalGeneration.set_dflash_layers_to_capture(
                wrapper, [1, 5]
            )
            self.assertEqual(stage.layers_to_capture, [1, 5])
            self.assertEqual(stage._capture_slots_by_layer, expected_slots)
            self.assertEqual(wrapper.capture_aux_hidden_states, is_last)
            self.assertIs(
                MuseSparkTextModel._set_layers_to_capture,
                stage._set_layers_to_capture.__func__,
            )

    def test_off_stage_param_filter(self):
        from types import SimpleNamespace

        from sglang_tpu.models.muse_spark import MuseSparkForConditionalGeneration

        for start, end, is_first, is_last in (
            (0, 7, True, False),
            (7, 15, False, False),
            (55, 62, False, True),
        ):
            stub = SimpleNamespace(
                start_layer=start,
                end_layer=end,
                pp_group=SimpleNamespace(is_first_rank=is_first, is_last_rank=is_last),
            )
            fn = MuseSparkForConditionalGeneration._is_off_stage_param
            self.assertEqual(fn(stub, "model.embed_tokens.weight"), not is_first)
            self.assertEqual(fn(stub, "lm_head.weight"), not is_last)
            self.assertEqual(fn(stub, "model.norm.weight"), not is_last)
            self.assertFalse(fn(stub, f"model.layers.{start}.mlp.gate.weight"))
            if start > 0:
                self.assertTrue(fn(stub, "model.layers.0.mlp.gate.weight"))
            if end < 62:
                self.assertTrue(fn(stub, "model.layers.61.mlp.gate.weight"))

    def test_make_pp_layers_builds_muse_spark_text_model_stages(self):
        import os
        from types import SimpleNamespace
        from unittest.mock import patch

        import sglang_tpu.models.muse_spark as muse_mod
        from sglang.srt.layers.utils import PPMissingLayer

        cfg = muse_mod.MuseSparkTextConfig(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=62,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            moe_hidden_size=16,
            moe_intermediate_size=16,
            num_local_experts=4,
            num_experts_per_tok=2,
            layer_types=["sliding_attention", "full_attention"] * 31,
            layer_rope_theta=[10000.0, 0.0] * 31,
        )

        class _FakeEmbed(torch.nn.Module):
            def __init__(self, num_embeddings, embedding_dim, **kwargs):
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.zeros(num_embeddings, embedding_dim)
                )

        class _FakeLayer(torch.nn.Module):
            def __init__(self, config, layer_idx, rotary_emb, quant_config, prefix):
                super().__init__()
                self.layer_idx = layer_idx
                self.prefix = prefix

        expected_ranges = [
            (0, 7),
            (7, 15),
            (15, 23),
            (23, 31),
            (31, 39),
            (39, 47),
            (47, 55),
            (55, 62),
        ]
        for pp_rank, expected_range in enumerate(expected_ranges):
            exp_first = pp_rank == 0
            exp_last = pp_rank == 7
            fake_parallel = SimpleNamespace(
                pp_rank=pp_rank,
                pp_size=8,
                pp_group=SimpleNamespace(
                    world_size=8,
                    rank_in_group=pp_rank,
                    is_first_rank=exp_first,
                    is_last_rank=exp_last,
                ),
            )
            with (
                patch.dict(
                    os.environ,
                    {"SGLANG_PP_LAYER_PARTITION": "7,8,8,8,8,8,8,7"},
                    clear=False,
                ),
                patch.object(muse_mod, "get_parallel", return_value=fake_parallel),
                patch(
                    "sglang.srt.layers.utils.layer_list.get_parallel",
                    return_value=fake_parallel,
                ),
                patch.object(muse_mod, "VocabParallelEmbedding", _FakeEmbed),
                patch.object(muse_mod, "MuseSparkDecoderLayer", _FakeLayer),
            ):
                model = muse_mod.MuseSparkTextModel(
                    cfg, max_position=128, quant_config=None, prefix="model"
                )
            self.assertEqual((model.start_layer, model.end_layer), expected_range)
            self.assertEqual(
                not isinstance(model.embed_tokens, PPMissingLayer), exp_first
            )
            self.assertEqual(not isinstance(model.norm, PPMissingLayer), exp_last)
            for idx in range(62):
                layer = model.layers[idx]
                if expected_range[0] <= idx < expected_range[1]:
                    self.assertIsInstance(layer, _FakeLayer)
                    self.assertEqual(layer.layer_idx, idx)
                    self.assertEqual(layer.prefix, f"model.layers.{idx}")
                else:
                    self.assertIsInstance(layer, PPMissingLayer)

    def test_omni_wrapper_gates_vision_to_first_stage_and_forwards_proxy(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        import sglang_tpu.models.muse_spark as text_mod
        import sglang_tpu.models.muse_spark_omni as omni_mod
        from sglang.srt.layers.utils import PPMissingLayer
        from sglang.srt.model_executor.forward_batch_info import PPProxyTensors

        def _fake_text_init(self, config, quant_config=None, prefix=""):
            torch.nn.Module.__init__(self)
            self.text_config = SimpleNamespace(rms_norm_eps=1e-5, hidden_size=16)
            self.pp_group = text_mod.get_parallel().pp_group
            self.logits_processor = SimpleNamespace()
            self.model = _build_stub_text_stage(
                4,
                0 if self.pp_group.is_first_rank else 2,
                2 if self.pp_group.is_first_rank else 4,
                is_first=self.pp_group.is_first_rank,
                is_last=self.pp_group.is_last_rank,
            )
            self.lm_head = (
                torch.nn.Linear(16, 32, bias=False)
                if self.pp_group.is_last_rank
                else PPMissingLayer()
            )
            self.capture_aux_hidden_states = False
            self._megakernel = None

        fake_non_first = SimpleNamespace(
            pp_group=SimpleNamespace(
                world_size=2, rank_in_group=1, is_first_rank=False, is_last_rank=False
            )
        )
        with (
            patch.object(
                text_mod.MuseSparkForConditionalGeneration, "__init__", _fake_text_init
            ),
            patch.object(text_mod, "get_parallel", return_value=fake_non_first),
            patch.object(
                omni_mod,
                "get_mm",
                return_value=SimpleNamespace(enable_multimodal=True),
            ),
        ):
            stage1 = omni_mod.MuseSparkForConditionalGeneration(SimpleNamespace())

        self.assertFalse(stage1.vision_enabled)
        self.assertIsInstance(stage1.get_input_embeddings(), PPMissingLayer)
        in_proxy = PPProxyTensors(
            {
                "hidden_states": torch.randn(3, 16, dtype=torch.float32),
                "residual": torch.zeros(3, 16, dtype=torch.float32),
            }
        )
        out_proxy = stage1(
            torch.tensor([1, 2, 3]),
            torch.arange(3),
            None,
            pp_proxy_tensors=in_proxy,
        )
        self.assertIsInstance(out_proxy, PPProxyTensors)
        self.assertEqual(out_proxy.tensors["hidden_states"].dtype, torch.float32)

        decoder = omni_mod._Decoder(stage1)
        self.assertIs(decoder.pp_group, stage1.pp_group)
        dec_proxy = decoder(
            torch.tensor([1, 2, 3]),
            torch.arange(3),
            None,
            pp_proxy_tensors=in_proxy,
        )
        self.assertIsInstance(dec_proxy, PPProxyTensors)

    def test_server_pp8_recipe_validates_under_launch_server(self):
        import pathlib
        import sys

        repo_root = str(pathlib.Path(__file__).resolve().parents[5])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)

        from benchmark.tpu.launch_server import load_recipe, plan_launch

        plan = plan_launch(
            load_recipe("recipe/configs/muse_spark/server_pp8.py"),
            inherited={},
        )
        self.assertEqual(plan.config.server_args["tp_size"], 1)
        self.assertEqual(plan.config.server_args["pp_size"], 8)
        self.assertEqual(plan.config.server_args["ep_size"], 1)
        self.assertEqual(plan.config.server_args["quantization"], "modelopt_fp4")
        self.assertEqual(plan.config.server_args["moe_runner_backend"], "auto")
        self.assertTrue(plan.config.server_args["disable_overlap_schedule"])
        self.assertEqual(plan.env["SGLANG_PP_LAYER_PARTITION"], "7,8,8,8,8,8,8,7")


class TestMuseSparkHostFp8ExpertLoad(CustomTestCase):
    def test_host_fp8_expert_stack_matches_per_expert_reference_and_frees_storage(
        self,
    ):
        from types import SimpleNamespace
        from unittest.mock import patch

        import sglang_tpu.models.muse_spark as muse_mod
        from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
        from sglang_tpu.quantization.moe import (
            _quantize_fp8_weight as _scaled_fp8_quant_tpu_weight,
        )

        torch.manual_seed(17)
        num_experts, two_inter, hidden = 8, 32, 16
        # Partition across moe_tp_size=2 to cover gate/up half-slicing as well.
        fake_parallel = SimpleNamespace(
            moe_ep_size=1,
            moe_ep_rank=0,
            moe_tp_size=2,
            moe_tp_rank=1,
            tp_size=2,
            pp_size=1,
        )
        w13_ckpt = torch.randn(num_experts, two_inter, hidden, dtype=torch.bfloat16)
        w13_param = torch.nn.Parameter(
            torch.empty(num_experts, two_inter // 2, hidden, dtype=fp8_dtype),
            requires_grad=False,
        )
        w13_scale_param = torch.nn.Parameter(
            torch.ones(num_experts, dtype=torch.float32),
            requires_grad=False,
        )
        old_w_storage = w13_param.data.untyped_storage()
        old_s_storage = w13_scale_param.data.untyped_storage()
        params = {
            "model.layers.0.mlp.experts.w13_weight": w13_param,
            "model.layers.0.mlp.experts.w13_weight_scale": w13_scale_param,
        }

        with patch.object(muse_mod, "get_parallel", return_value=fake_parallel):
            scale_name = muse_mod.MuseSparkForConditionalGeneration._load_expert_stack(
                SimpleNamespace(),
                params,
                w13_param,
                w13_ckpt,
                "model.layers.0.mlp.experts.w13_weight",
            )

        self.assertEqual(scale_name, "model.layers.0.mlp.experts.w13_weight_scale")
        self.assertEqual(old_w_storage.nbytes(), 0)
        self.assertEqual(old_s_storage.nbytes(), 0)

        half = two_inter // 2
        shard = half // 2
        expected_slice = torch.cat(
            (w13_ckpt[:, shard : 2 * shard], w13_ckpt[:, half + shard : 2 * half]),
            dim=1,
        )
        ref_q, ref_s = [], []
        for e in range(num_experts):
            _, se = _scaled_fp8_quant_tpu_weight(expected_slice[e])
            qe, _ = _scaled_fp8_quant_tpu_weight(expected_slice[e].float(), se)
            ref_q.append(qe)
            ref_s.append(se)
        self.assertTrue(
            torch.equal(
                w13_param.view(torch.uint8), torch.stack(ref_q).view(torch.uint8)
            )
        )
        self.assertTrue(torch.equal(w13_scale_param.data, torch.stack(ref_s)))


class _FakeDecoderLayer(torch.nn.Module):
    """The attributes of a decoder layer an EP megakernel's weight release walks."""

    def __init__(self, hidden: int, pooled: int, experts: int):
        super().__init__()

        def linear(n_in, n_out, dtype=torch.bfloat16):
            return torch.nn.Linear(n_in, n_out, bias=False, dtype=dtype)

        self.input_layernorm = MuseSparkRMSNorm(hidden, eps=1e-5, gain_center=1.0)
        self.self_attn = torch.nn.Module()
        self.self_attn.qkv_proj = linear(hidden, 12)
        self.self_attn.gate_proj = linear(hidden, 8)
        self.self_attn.o_proj = linear(8, hidden)
        self.mlp = torch.nn.Module()
        self.mlp.gate = linear(hidden, experts, torch.float32)
        self.mlp.pre_expert_proj = linear(hidden, pooled)
        self.mlp.post_expert_proj = linear(pooled, hidden)
        self.mlp.e_score_correction_bias = torch.nn.Parameter(torch.zeros(experts))
        self.mlp.pre_expert_norm = MuseSparkRMSNorm(pooled, eps=1e-5, gain_center=1.0)


def _fake_megakernel_model(n_layers: int = 3):
    hidden, pooled, experts, vocab = 16, 8, 4, 32
    decoder = torch.nn.Module()
    decoder.layers = torch.nn.ModuleList(
        _FakeDecoderLayer(hidden, pooled, experts) for _ in range(n_layers)
    )
    decoder.rotary_emb = MuseSparkInterleavedRope(8, max_position=64, base=10000.0)
    decoder.embed_tokens = torch.nn.Embedding(vocab, hidden, dtype=torch.bfloat16)
    decoder.norm = MuseSparkRMSNorm(hidden, eps=1e-5)
    model = torch.nn.Module()
    model.model = decoder
    model.lm_head = torch.nn.Linear(hidden, vocab, bias=False, dtype=torch.bfloat16)
    model._megakernel_enabled = True
    model._megakernel = None
    return model


_FREED_BY_EP_MEGAKERNEL = (
    "self_attn.qkv_proj.weight",
    "self_attn.gate_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate.weight",
    "mlp.pre_expert_proj.weight",
    "mlp.post_expert_proj.weight",
)


class TestMuseSparkEpMegakernelWeightRelease(CustomTestCase):
    def _precompile(self, model, moe_mode: str) -> list:
        import sglang_tpu.models.muse_spark as muse_mod
        from sglang_tpu.megakernels.muse_megakernel.ops import MuseMegakernel

        with (
            patch.object(
                MuseMegakernel,
                "from_model",
                return_value=SimpleNamespace(moe_mode=moe_mode),
            ),
            patch("sglang_tpu.fp8_lm_head.TpuFp8LmHeadMethod"),
            patch.object(
                muse_mod, "get_parallel", return_value=SimpleNamespace(tp_rank=0)
            ),
            patch.object(torch.accelerator, "synchronize"),
            self.assertLogs(muse_mod.logger, level="INFO") as logs,
        ):
            muse_mod.logger.info("precompile")
            MuseSparkForConditionalGeneration.precompile_kernels_after_loading(model)
        return logs.output[1:]

    def test_ep_frees_exactly_the_dense_weights_and_rope_tables(self):
        model = _fake_megakernel_model()
        decoder = model.model
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        storages = {
            n: p.data.untyped_storage() for n, p in model.named_parameters()
        } | {
            f"model.rotary_emb.{n}": b.untyped_storage()
            for n, b in decoder.rotary_emb.named_buffers()
        }
        intended = {
            f"model.layers.{i}.{name}"
            for i in range(len(decoder.layers))
            for name in _FREED_BY_EP_MEGAKERNEL
        } | {"model.rotary_emb.cos", "model.rotary_emb.sin"}
        expected_bytes = sum(storages[n].nbytes() for n in intended)

        logs = self._precompile(model, "ep")

        emptied = {n for n, storage in storages.items() if storage.nbytes() == 0}
        self.assertEqual(emptied, intended)
        after = dict(model.named_parameters())
        # the freed weights leave the module (no zero-size graph input); the rest is intact
        self.assertEqual(set(before) - set(after), intended & set(before))
        for name, param in after.items():
            self.assertTrue(torch.equal(param, before[name]), name)
        self.assertEqual(dict(decoder.rotary_emb.named_buffers()), {})
        self.assertTrue(decoder.native_weights_freed)
        self.assertEqual(len(logs), 1)
        self.assertIn(f"freed {expected_bytes} bytes", logs[0])
        # a second pass finds nothing left
        self.assertEqual(free_native_weights_replaced_by_ep_megakernel(decoder), 0)

    def test_ep_keeps_lm_head_embedding_and_small_parameters(self):
        model = _fake_megakernel_model()
        decoder = model.model
        head, embed = model.lm_head.weight, decoder.embed_tokens.weight
        head_before, embed_before = head.detach().clone(), embed.detach().clone()
        self._precompile(model, "ep")
        self.assertIs(model.lm_head.weight, head)
        self.assertIs(decoder.embed_tokens.weight, embed)
        self.assertTrue(torch.equal(head, head_before))
        self.assertTrue(torch.equal(embed, embed_before))
        kept = dict(model.named_parameters())
        for i in range(len(decoder.layers)):
            for name in (
                "input_layernorm.weight",
                "mlp.e_score_correction_bias",
                "mlp.pre_expert_norm.weight",
            ):
                self.assertGreater(kept[f"model.layers.{i}.{name}"].numel(), 0)
        self.assertGreater(kept["model.norm.weight"].numel(), 0)
        # device / dtype queries over the parameters still resolve
        self.assertEqual(next(model.parameters()).device.type, "cpu")

    def test_tp_megakernel_frees_nothing(self):
        model = _fake_megakernel_model()
        decoder = model.model
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        tables = {n: b.clone() for n, b in decoder.rotary_emb.named_buffers()}
        logs = self._precompile(model, "tp")
        after = dict(model.named_parameters())
        self.assertEqual(set(after), set(before))
        for name, param in after.items():
            self.assertTrue(torch.equal(param, before[name]), name)
        for name, table in decoder.rotary_emb.named_buffers():
            self.assertTrue(torch.equal(table, tables[name]), name)
        self.assertEqual(set(tables), {"cos", "sin"})
        self.assertFalse(getattr(decoder, "native_weights_freed", False))
        self.assertEqual(logs, [])

    def test_native_decoder_refuses_to_run_once_freed(self):
        from sglang_tpu.models.muse_spark import MuseSparkTextModel

        with self.assertRaisesRegex(RuntimeError, "native decoder's dense weights"):
            MuseSparkTextModel.forward(
                SimpleNamespace(native_weights_freed=True), None, None, None
            )


class TestMuseSparkCoreApi(CustomTestCase):
    """Guards the plugin model against core API changes from upstream syncs."""

    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def test_attention_partitions_projections_by_attention_tp(self):
        """Core linear layers take parallel_group, not tp_rank/tp_size; the old
        kwargs raised TypeError while building the first decoder layer."""
        import sglang_tpu.models.muse_spark as muse_mod

        publish(
            ServerArgs(model_path="dummy", device="cpu", tp_size=4, attn_dp_size=2),
            role="test",
            ranks=SpawnRanks(world_rank=3),
        )
        get_parallel().override_permanently(tp_group=None, attn_tp_group=None)
        cfg = muse_mod.MuseSparkTextConfig(
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            num_hidden_layers=1,
            layer_types=["full_attention"],
            layer_rope_theta=[0.0],
        )
        attn = muse_mod.MuseSparkAttention(cfg, 0, rotary_emb=None, prefix="attn")
        for proj in (attn.qkv_proj, attn.gate_proj, attn.o_proj):
            self.assertEqual(rank_size(proj), (1, 2))
        self.assertEqual(rank_size(attn.qkv_proj, kv=True), (1, 2))

    @parameterized.expand([("defaults_loaded", True), ("external_package", False)])
    def test_plugin_model_wins_over_core_same_name(self, _, defaults_loaded):
        """Core also ships MuseSparkForConditionalGeneration; the lazily queued
        plugin package lost the resolve fast path to it (or raised a duplicate
        error once the catalog loaded), so TPU built the CUDA-only core model."""
        from sglang.srt.models import muse_spark_omni as core_omni
        from sglang.srt.models import registry as registry_module
        from sglang_tpu import tpu_platform
        from sglang_tpu.models import muse_spark_omni as tpu_omni

        arch = "MuseSparkForConditionalGeneration"
        core_catalog = {arch: core_omni.MuseSparkForConditionalGeneration}
        registry = registry_module._ModelRegistry(
            models=dict(core_catalog) if defaults_loaded else {},
            _default_models_loaded=defaults_loaded,
        )
        real_import = registry_module.import_model_classes

        def fake_import(package_name, strict=False):
            if package_name == "sglang.srt.models":
                return dict(core_catalog)
            return real_import(package_name, strict=strict)

        with (
            patch.object(registry_module, "ModelRegistry", registry),
            patch.object(
                registry_module, "import_model_classes", side_effect=fake_import
            ),
        ):
            tpu_platform._register_models()
            model_cls, _ = registry.resolve_model_cls([arch])
            self.assertIs(model_cls, tpu_omni.MuseSparkForConditionalGeneration)
            self.assertIn(arch, registry.get_supported_archs())
            self.assertIs(
                registry.resolve_model_cls([arch])[0],
                tpu_omni.MuseSparkForConditionalGeneration,
            )


if __name__ == "__main__":
    unittest.main()
