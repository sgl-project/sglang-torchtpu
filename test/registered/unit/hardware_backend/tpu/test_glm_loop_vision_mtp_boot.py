# SPDX-License-Identifier: Apache-2.0
"""Boot-path harness for the GLM LoopLM vision MTP server (server_tp16_kvshard_mtp.py
with GLM_LOOP_VISION=1), on CPU.

Builds the real target and NextN draft from a tiny checkpoint config, composes the
compile policy the TPU graph runner composes (chain MTP over the glm_loop policy),
and hands every warmup family the inputs that policy builds, through the real
outer forward entry points with the kwargs the compiled-forward shim adds:
target extend / verify / decode, draft prompt extend (plain and input_embeds),
draft rows and the fused chain step, and the boot-time image request. The
decoder stack and the logits processor below those entry points are replaced
by stubs that bind the real signatures: their attention, indexer and MoE run
only on TPU (a VERIFY_SPMD_SAFE=1 boot traces them there).
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

import contextlib
import inspect
import json
import os
import socket
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.glm_loop import GlmLoopConfig
from sglang.srt.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.srt.layers.layer_boundary.factories import layer_stack
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.rotary_embedding import base as rope_base
from sglang.srt.layers.rotary_embedding import rope_variant
from sglang.srt.managers import mm_schedule
from sglang.srt.managers.schedule_batch import (
    Modality,
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.test_utils import CustomTestCase, publish_build_topology

_HIDDEN, _VOCAB, _STEPS = 64, 256, 5
_TOKENS, _BS = 32, 4


def _tiny_checkpoint_config() -> dict:
    """A glm_loop config with the real field set, shrunk: 1 prelude, 1 loop
    (2 cycles) and 1 coda layer, an MTP layer and a one-block vision tower."""
    layers = 3
    return {
        "architectures": ["GlmLoopForConditionalGeneration"],
        "model_type": "glm_loop",
        "text_config": {
            "model_type": "glm_loop_text",
            "hidden_size": _HIDDEN,
            "intermediate_size": 64,
            "moe_intermediate_size": 32,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "n_shared_experts": 1,
            "n_group": 1,
            "topk_group": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "q_lora_rank": 32,
            "kv_lora_rank": 32,
            "qk_nope_head_dim": 16,
            "qk_rope_head_dim": 64,
            "qk_head_dim": 80,
            "v_head_dim": 16,
            "index_topk": 2048,
            "index_head_dim": 128,
            "index_n_heads": 4,
            "num_hidden_layers": layers,
            "num_nextn_predict_layers": 1,
            "loop_prelude_layers": 1,
            "loop_layers": 1,
            "loop_cycles": 2,
            "loop_coda_layers": 1,
            "loop_swa_window": 128,
            "layer_types": ["indexed_attention"] * layers,
            "mlp_layer_types": ["dense", "sparse", "sparse"],
            "indexer_types": ["full"] * layers,
            "rope_parameters": {
                "rope_type": "default",
                "mrope_section": [8, 12, 12],
                "rope_theta": 1_000_000,
                "partial_rotary_factor": 1.0,
            },
            "position_embedding_type": "mrope-interleave",
            "rope_interleave": True,
            "indexer_rope_interleave": True,
            "max_position_embeddings": 4096,
            "vocab_size": _VOCAB,
            "eos_token_id": [1],
            "pad_token_id": 0,
        },
        "vision_config": {
            "model_type": "glm5_next_vision",
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": _HIDDEN,
            "projection_intermediate_size": 64,
            "patch_size": 14,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "in_channels": 3,
            "attention_bias": True,
            "rms_norm_eps": 1e-5,
            "swiglu_limit": 10.0,
        },
        "image_token_id": 250,
        "video_token_id": 251,
        "image_start_token_id": 248,
        "image_end_token_id": 249,
        "video_start_token_id": 252,
        "video_end_token_id": 253,
        "vocab_size": _VOCAB,
        "eos_token_id": [1],
        "pad_token_id": 0,
    }


def _stub_forward(module, result):
    """Replace ``module.forward`` with a stub that binds its real signature (a
    wrong kwarg raises TypeError as the traced call would) and records the call."""
    # The class's forward: an earlier stub on the instance must not hide it.
    signature = inspect.signature(type(module).forward)
    calls = []

    def stub(*args, **kwargs):
        bound = signature.bind(module, *args, **kwargs)
        calls.append(bound.arguments)
        return result(bound.arguments)

    module.forward = stub
    return calls


def _rows(arguments) -> int:
    embeds = arguments.get("input_embeds")
    return (embeds if embeds is not None else arguments["input_ids"]).shape[0]


def _through_shim(model, policy, args, kwargs):
    """Call ``model.forward`` through the real CompiledForwardShim, eagerly: it
    adds forward_batch.input_embeds as a kwarg and strips the draft copy."""
    from sglang_tpu.compilation.compiled_forward_shim import CompiledForwardShim

    eager_forward = type(model).forward.__get__(model)
    return CompiledForwardShim(eager_forward, policy=policy)(*args, **kwargs)


def _logits(arguments):
    rows = arguments["hidden_states"].shape[0]
    return LogitsProcessorOutput(
        next_token_logits=torch.zeros(rows, _VOCAB), hidden_states=None
    )


def _vit_runs_on_cpu(visual) -> bool:
    from sglang_tpu.attention.vision import VisionTpuAttention

    return not any(
        isinstance(block.attn.qkv_backend, VisionTpuAttention)
        for block in visual.blocks
    )


def _batch_of(args, kwargs):
    return kwargs["forward_batch"] if "forward_batch" in kwargs else args[2]


class TestGlmLoopVisionMtpBoot(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls._stack = contextlib.ExitStack()
        workdir = cls._stack.enter_context(tempfile.TemporaryDirectory())
        with open(os.path.join(workdir, "config.json"), "w") as f:
            json.dump(_tiny_checkpoint_config(), f)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            backend="gloo",
        )
        publish_build_topology(tp_size=1)
        initialize_model_parallel(backend="gloo")
        cls._stack.enter_context(
            patch.dict(os.environ, {"SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER": "1"})
        )
        # The recipe's MTP flags; NEXTN resolves to EAGLE at server-args time.
        cls._stack.enter_context(
            get_context().override_server_args(
                model_path=workdir,
                speculative_algorithm="EAGLE",
                speculative_num_steps=_STEPS,
                speculative_num_draft_tokens=_STEPS + 1,
                speculative_eagle_topk=1,
                disable_shared_experts_fusion=True,
            )
        )
        # Boot order: the scheduler creates the multimodal embedding cache in
        # build_kv_cache, after every warmup (test_boot_image_request adds it).
        cls._stack.enter_context(patch.object(mm_schedule, "embedding_cache", None))
        from sglang.srt.layers.attention.vision import (
            register_vision_attention_backend,
        )
        from sglang_tpu.attention.vision import VisionTpuAttention

        register_vision_attention_backend("tpu", VisionTpuAttention)
        cls.target = cls._build("GlmLoopForConditionalGeneration", workdir)
        cls.draft = cls._build("GlmLoopForConditionalGenerationNextN", workdir)
        cls.target_policy = cls._policy(cls.target, is_draft_worker=False)
        cls.draft_policy = cls._policy(cls.draft, is_draft_worker=True)

    @classmethod
    def tearDownClass(cls):
        cls._stack.close()
        destroy_model_parallel()
        destroy_distributed_environment()

    @staticmethod
    def _build(architecture: str, workdir: str, *, language_model_only=False):
        from sglang.srt.models.glm_loop import GlmLoopForConditionalGeneration
        from sglang.srt.models.glm_loop_nextn import (
            GlmLoopForConditionalGenerationNextN,
        )

        model_cls = {
            "GlmLoopForConditionalGeneration": GlmLoopForConditionalGeneration,
            "GlmLoopForConditionalGenerationNextN": GlmLoopForConditionalGenerationNextN,
        }[architecture]
        with open(os.path.join(workdir, "config.json")) as f:
            fields = json.load(f)
        # A fresh config per model, as each ModelConfig loads its own: the MLA
        # constructor rewrites the rope dict in place.
        config = GlmLoopConfig(**fields, language_model_only=language_model_only)
        with (
            patch.object(rope_base, "_is_tpu", True),
            patch.object(rope_variant, "_is_tpu", True),
            patch.object(rope_variant, "get_device", return_value="cpu"),
            layer_stack(),
        ):
            return model_cls(config)

    @staticmethod
    def _policy(model, *, is_draft_worker: bool, model_is_mrope: bool = True):
        from sglang_tpu.compilation.glm_loop_compile_policy import (
            GlmLoopDecoderTpuCompilePolicy,
        )
        from sglang_tpu.graph_runner.tpu_graph_runner import _augment_spec_policy

        runner = SimpleNamespace(
            device="cpu",
            dtype=torch.float32,
            model_config=SimpleNamespace(
                model_is_mrope=model_is_mrope,
                vocab_size=_VOCAB,
                hidden_size=_HIDDEN,
                context_len=4096,
            ),
            token_to_kv_pool_allocator=SimpleNamespace(
                free_pages=torch.zeros(1, dtype=torch.int32)
            ),
            spec_algorithm=SpeculativeAlgorithm.EAGLE,
            is_draft_worker=is_draft_worker,
            pp_group=None,
            model=model,
            req_to_token_pool=None,
            # No HiCache: the shim's reload gate finds no pending transfer.
            token_to_kv_pool=SimpleNamespace(layer_transfer_counter=None),
        )
        policy_cls = _augment_spec_policy(GlmLoopDecoderTpuCompilePolicy, runner)
        return policy_cls(model_runner=runner, owner=model)

    def _run_target(self, model, policy, **warmup):
        """One target warmup through prepare's embedding step and the real forward;
        returns the language model's bound arguments."""
        from sglang_tpu.compilation.glm_loop_compile_policy import (
            embed_extend_outside_graph,
        )

        language_model = _stub_forward(
            model.model, lambda a: torch.zeros(_rows(a), _HIDDEN)
        )
        _stub_forward(model.logits_processor, _logits)
        args, kwargs = policy._make_warmup_inputs(**warmup)
        batch = _batch_of(args, kwargs)
        if policy._embeds_extend_outside_graph:
            embed_extend_outside_graph(model, batch)
        _through_shim(model, policy, args, kwargs)
        return language_model[-1]

    def test_composed_policy_matches_the_tpu_graph_runner(self):
        from sglang_tpu.experimental.compilation.chain_compile_policy import (
            TpuChainSpecDecodeCompilePolicyMixin,
        )

        for policy in (self.target_policy, self.draft_policy):
            self.assertIsInstance(policy, TpuChainSpecDecodeCompilePolicyMixin)
        self.assertEqual(self.target_policy._extend_serving_variants(), ("mm_embeds",))
        self.assertTrue(self.draft_policy._target_is_multimodal)

    def test_target_families(self):
        policy = self.target_policy
        verify_width = _STEPS + 1
        families = {
            f"extend {variant}": dict(
                num_tokens=_TOKENS,
                bs=_BS,
                mode=ForwardMode.EXTEND,
                variant=variant,
                capture_hidden_mode=CaptureHiddenMode.FULL,
            )
            for variant in policy._extend_serving_variants()
        }
        families["verify"] = dict(
            num_tokens=_BS * verify_width,
            bs=_BS,
            mode=ForwardMode.TARGET_VERIFY,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            spec_info=policy.verify_spec_info_at(verify_width),
        )
        families["decode"] = dict(num_tokens=_BS, bs=_BS, mode=ForwardMode.DECODE)
        for name, warmup in families.items():
            with self.subTest(family=name):
                call = self._run_target(self.target, policy, **warmup)
                rows = warmup["num_tokens"]
                self.assertEqual(tuple(call["positions"].shape), (3, rows))
                self.assertEqual(tuple(call["input_embeds"].shape), (rows, _HIDDEN))

    def test_language_only_target_keeps_token_id_extend(self):
        with tempfile.TemporaryDirectory() as workdir:
            with open(os.path.join(workdir, "config.json"), "w") as f:
                json.dump(_tiny_checkpoint_config(), f)
            model = self._build(
                "GlmLoopForConditionalGeneration", workdir, language_model_only=True
            )
        policy = self._policy(model, is_draft_worker=False, model_is_mrope=False)
        self.assertEqual(policy._extend_serving_variants(), ("plain",))
        call = self._run_target(
            model,
            policy,
            num_tokens=_TOKENS,
            bs=_BS,
            mode=ForwardMode.EXTEND,
            variant="plain",
            capture_hidden_mode=CaptureHiddenMode.FULL,
        )
        self.assertEqual(tuple(call["positions"].shape), (_TOKENS,))

    def test_draft_families(self):
        """Every draft program's call, as chain_compile_policy traces it: the
        prompt extend in both variants (input_embeds is the multimodal one),
        the draft rows and the fused chain step."""
        from sglang_tpu.experimental.speculative.chain_draft_input import (
            chain_draft_forward_input,
        )

        draft, policy = self.draft, self.draft_policy
        backbone = _stub_forward(draft.model, lambda a: torch.zeros(_rows(a), _HIDDEN))
        _stub_forward(draft.logits_processor, _logits)

        def hidden(rows):
            return torch.zeros(rows, _HIDDEN)

        width = _STEPS + 1
        families = {
            f"prompt extend {variant}": dict(
                num_tokens=_TOKENS,
                bs=_BS,
                mode=ForwardMode.EXTEND,
                variant=variant,
                capture_hidden_mode=CaptureHiddenMode.LAST,
                spec_info=chain_draft_forward_input(
                    hidden_states=hidden(_TOKENS), width=1
                ),
            )
            for variant in ("plain", "input_embeds")
        }
        families["rows"] = dict(
            num_tokens=_BS * width,
            bs=_BS,
            mode=ForwardMode.TARGET_VERIFY,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            spec_info=chain_draft_forward_input(
                hidden_states=hidden(_BS * width), width=width
            ),
        )
        for name, warmup in families.items():
            with self.subTest(family=name):
                args, kwargs = policy._make_warmup_inputs(**warmup)
                batch = _batch_of(args, kwargs)
                _through_shim(draft, policy, args, kwargs)
                call = backbone[-1]
                # The draft ropes sequence positions, never MRoPE rows.
                self.assertEqual(call["positions"].ndim, 1)
                if warmup.get("variant") == "input_embeds":
                    self.assertIs(call["input_embeds"], batch.input_embeds)
                if name == "rows":
                    # ChainDraftWorker's fused step: model.forward(tokens, positions, batch).
                    draft.forward(batch.input_ids[:_BS], batch.positions[:_BS], batch)

    def test_boot_image_request(self):
        """The boot-time image chat request's prefill: the real ViT (CPU eager;
        TPU runs it on its bucket programs) and merge, then the real forward."""
        from sglang_tpu.compilation.glm_loop_compile_policy import (
            embed_extend_outside_graph,
        )

        language_model = _stub_forward(
            self.target.model, lambda a: torch.zeros(_rows(a), _HIDDEN)
        )
        _stub_forward(self.target.logits_processor, _logits)
        args, kwargs = self.target_policy._make_warmup_inputs(
            num_tokens=_TOKENS,
            bs=_BS,
            mode=ForwardMode.EXTEND,
            variant="mm_embeds",
            capture_hidden_mode=CaptureHiddenMode.FULL,
        )
        batch = _batch_of(args, kwargs)
        # A 4x4-patch image (4 merged tokens) opens request 0.
        pad_value = _VOCAB + 1000
        batch.extend_seq_lens_cpu = [4] + list(batch.extend_seq_lens_cpu[1:])
        input_ids = batch.input_ids.clone()
        input_ids[:4] = pad_value
        batch.input_ids = input_ids
        image = MultimodalDataItem(
            modality=Modality.IMAGE,
            hash=pad_value,
            pad_value=pad_value,
            offsets=[(0, 3)],
            feature=torch.randn(16, 3 * 2 * 14 * 14),
        )
        image.image_grid_thw = torch.tensor([[1, 4, 4]])
        batch.mm_inputs = [MultimodalInputs(mm_items=[image])] + [None] * (_BS - 1)
        embedders = None
        if not _vit_runs_on_cpu(self.target.visual):
            # A host with torch_tpu builds the TPU vision attention; take the
            # rows the ViT runner hands back instead.
            embedders = {Modality.IMAGE: lambda items: torch.zeros(4, _HIDDEN)}
        # The request arrives after build_kv_cache created the serving cache.
        with patch.object(mm_schedule, "embedding_cache", None):
            mm_schedule.init_mm_embedding_cache(1 << 24)
            embed_extend_outside_graph(
                self.target, batch, data_embedding_funcs=embedders
            )
        self.assertIsNone(batch.mm_inputs)
        self.assertEqual(tuple(batch.mm_input_embeds.shape), (_TOKENS, _HIDDEN))
        output = _through_shim(self.target, self.target_policy, args, kwargs)
        self.assertIs(language_model[-1]["input_embeds"], batch.input_embeds)
        # The shim hands the draft copy back beside the target's outputs.
        self.assertIs(output.mm_input_embeds, batch.mm_input_embeds)

    def test_eager_warmups_run_in_boot_order(self):
        """The image-prefill warmup runs inside init_model_worker, before the
        scheduler creates the multimodal embedding cache: it must not need it,
        and must leave it unset for build_kv_cache."""
        policy = self.target_policy
        _stub_forward(self.target.model, lambda a: torch.zeros(_rows(a), _HIDDEN))
        self.assertIsNone(mm_schedule.embedding_cache)
        with (
            patch.object(policy, "t_bucketer", SimpleNamespace(buckets=[_TOKENS])),
            patch.object(policy, "_extend_compile_cap", return_value=_BS),
        ):
            policy._warmup_mm_embed_ops()
        self.assertIsNone(mm_schedule.embedding_cache)

    def test_rpa_distributions_cover_every_live_count(self):
        """Serving must find the RPA distribution of any live row count already
        on device: a first upload while image-path eager ops are pending
        compiled once at serving time (mixed image + text verify)."""
        from sglang_tpu.attention_pallas_rpa_v3 import TpuPallasRpaV3AttnBackend

        backend = object.__new__(TpuPallasRpaV3AttnBackend)
        backend._distribution_cache = {}
        backend.kernel_spec = SimpleNamespace(is_batched=False)
        policy = self.target_policy
        runner = policy.model_runner
        max_live = 6
        with (
            patch.multiple(
                runner,
                create=True,
                attn_backend=backend,
                decode_attn_backend=backend,
                decode_attn_backend_group=None,
                max_running_requests=max_live,
            ),
            patch.object(policy, "b_bucketer", SimpleNamespace(max_val=8)),
        ):
            policy._warmup_rpa_distributions()
        device = torch.empty(0).device
        self.assertEqual(
            set(backend._distribution_cache),
            {
                (is_decode, live, device)
                for is_decode in (False, True)
                for live in range(1, max_live + 1)
            },
        )


if __name__ == "__main__":
    unittest.main()
