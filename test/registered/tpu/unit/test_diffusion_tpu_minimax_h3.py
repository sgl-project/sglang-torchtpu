# SPDX-License-Identifier: Apache-2.0
"""Tests for sglang_tpu's MiniMax H3 patches (sglang_tpu.multimodal_gen.minimax_h3.patches)."""

import contextlib
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import DEFAULT, Mock, patch

import torch
import torch.compiler.config as compiler_config

from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
    MINIMAX_H3_ADALN_MODALITY_NUM,
    MiniMaxH3DiTArchConfig,
    MiniMaxH3DiTConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs import (
    minimax_h3_image as image_config,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    maybe_init_distributed_environment_and_model_parallel,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import SDPAImpl
from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as dit
from sglang.multimodal_gen.runtime.models.encoders.minimax_h3_qwen3vl import (
    MiniMaxH3Qwen3VLEncoder,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
    packed_sequence,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
    MINIMAX_H3_AUDIO_ROW_WIDTH,
    MINIMAX_H3_VIDEO_ROW_WIDTH,
    MiniMaxH3DenoiseBranch,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages import (
    comfyui_step,
    denoising,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.platforms.cpu import CpuPlatform
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.server_args import auto_tune as auto_tune_module
from sglang.multimodal_gen.runtime.server_args import server_args as args_module
from sglang.multimodal_gen.runtime.utils import torch_compile
from sglang.multimodal_gen.test.single_test_file.component_accuracy.utils import (
    ensure_distributed_env_defaults,
)
from sglang.multimodal_gen.test.unit.test_minimax_h3_encoder_device import (  # noqa: F401
    TestMiniMaxH3EncoderTextPositions,
)
from sglang.multimodal_gen.test.unit.test_minimax_h3_packed_sequence import (  # noqa: F401
    TestMiniMaxH3PackedSequence as TestMiniMaxH3PackedSequenceLayouts,
)
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.multimodal_gen import worker
from sglang_tpu.multimodal_gen.minimax_h3 import image as minimax_h3_image
from sglang_tpu.multimodal_gen.minimax_h3 import patches as minimax_h3
from sglang_tpu.multimodal_gen.platform import TpuOOTPlatform
from sglang_tpu.multimodal_gen.tpu_splash_attn import TpuSplashAttentionImpl

# The TPU lane installs the diffusion_tpu extras (cache-dit) the H3 DiT imports.
# Whole node, not chips=1: the parallel-state setup runs the TPU worker
# bootstrap, which opens a chip outside the chip-parallel TPU_VISIBLE_CHIPS pin.
register_tpu_ci(est_time=30, suite="stage-a-test-tpu-unit")


def _init_parallel_state():
    """Distributed init without the TPU worker's process-wide runtime patches."""
    if model_parallel_is_initialized():
        return
    ensure_distributed_env_defaults()
    with patch.object(worker, "install_runtime_patches"):
        maybe_init_distributed_environment_and_model_parallel(tp_size=1, sp_size=1)


@contextlib.contextmanager
def _installed():
    """Run install() with every patched name restored afterwards."""
    with contextlib.ExitStack() as stack:
        for target, name in (
            (packed_sequence, "minimax_h3_padded_seq_len"),
            (dit, "_minimax_h3_attention_core_bcg"),
            (dit.MiniMaxH3DiTModel, "_compile_conditions"),
            (dit.MiniMaxH3DiTModel, "_embed"),
            (dit.MiniMaxH3DiTModel, "refine_prompt_embeds"),
            (MiniMaxH3Qwen3VLEncoder, "encode_ids"),
        ):
            stack.enter_context(patch.object(target, name, getattr(target, name)))
        minimax_h3.install()
        minimax_h3.install()  # idempotent
        yield


class TestTextBucketsKnob(CustomTestCase):
    def test_one_knob_keeps_the_stock_text_path_or_buckets_all_of_it(self):
        path = (
            (MiniMaxH3Qwen3VLEncoder, "encode_ids"),
            (dit.MiniMaxH3DiTModel, "refine_prompt_embeds"),
            (dit.MiniMaxH3DiTModel, "_embed"),
        )
        stock = [owner.__dict__[name] for owner, name in path]

        def installed_is_stock():
            return [
                owner.__dict__[name] is fn for (owner, name), fn in zip(path, stock)
            ]

        knob = tpu_envs.SGLANG_TPU_DISABLE_H3_TEXT_BUCKETS
        for disabled in (False, True):
            with knob.override(disabled), _installed():
                self.assertEqual(installed_is_stock(), [disabled] * 3)
        # The knob's former name keeps the stock path too, and says so.
        with patch.dict(os.environ, {"SGLANG_TPU_OPT_H3_SHARD_EMBEDDING": "1"}):
            knob.clear()
            with (
                self.assertWarnsRegex(FutureWarning, knob.name),
                _installed(),
            ):
                self.assertEqual(installed_is_stock(), [True] * 3)
        self.assertEqual(installed_is_stock(), [True] * 3)


def _packed(text_len):
    return packed_sequence.minimax_h3_packed_sequence(
        text_len=text_len,
        latent_t=3,
        latent_h=8,
        latent_w=8,
        audio_t=10,
        include_keyframe_cond=False,
    )


def _tiny_arch():
    hidden = 256
    return MiniMaxH3DiTArchConfig(
        num_layers=1,
        token_refiner_num_layers=1,
        hidden_size=hidden,
        num_attention_heads=2,
        attention_head_dim=128,
        ffn_hidden_size=512,
        text_dim=64,
        time_embed_hidden_size=64,
        time_embed_dim=64,
        adaln_out_features=18 * hidden,
        final_adaln_out_features=2 * hidden,
    )


class _DeviceLiveLengthAttention:
    """Reads the live length from cu_seqlens on device, like the TPU kernel:
    padding keys are masked and padding rows output zeros."""

    trailing_padding_on_device = True

    def __init__(self, scale):
        self.scale = scale

    def forward_varlen(self, q, k, v, *, cu_seqlens, max_seqlen, cu_seqlens_host):
        assert cu_seqlens_host is None
        live = torch.arange(q.shape[0], device=q.device) < cu_seqlens[1]
        scores = torch.einsum("qhd,khd->hqk", q.float(), k.float()) * self.scale
        scores = scores.masked_fill(~live[None, None, :], float("-inf"))
        out = torch.einsum("hqk,khd->qhd", scores.softmax(-1), v.float())
        return (out * live[:, None, None]).to(q.dtype)


class TestMiniMaxH3PackedSequence(CustomTestCase):
    def test_pads_to_a_multiple_of_512_and_keeps_layout(self):
        # 68 latent rows: used 128, 198 and 318 share the first bucket, 512 is
        # aligned already, 668 and ref2va's 684 (an image ref) take the second.
        buckets = {60: 512, 130: 512, 250: 512, 444: 512, 600: 1024}
        reference = {t: _packed(t) for t in buckets}
        # The core builders' own padding: the buckets below come from install().
        self.assertNotEqual(reference[600]["seq_len"], 1024)
        ref2va_args = dict(
            text_len=600,
            latent_t=3,
            latent_h=8,
            latent_w=8,
            audio_t=10,
            ref_blocks=[{"kind": "image", "latent_h": 8, "latent_w": 8}],
        )
        ref2va = packed_sequence.minimax_h3_packed_sequence_ref2va_blocks(**ref2va_args)
        empty = torch.zeros(0, dtype=torch.long)
        comfyui_layout = {
            "seq_len": 600,
            # (text, T, H, W, audio_t), as serialize_comfyui_layout exports it.
            "signature": (600, 1, 2, 2, 0),
            "position_ids": torch.ones(600, 3),
            "segments": [(0, 600, "text")],
            "img_pos": empty,
            "img_update": empty.bool(),
            "audio_pos": empty,
            "audio_update": empty.bool(),
        }
        with _installed():
            layouts = {text_len: _packed(text_len) for text_len in reference}
            other_layouts = (
                (
                    packed_sequence.minimax_h3_packed_sequence_ref2va_blocks(
                        **ref2va_args
                    ),
                    int(ref2va["cu_seqlens"][1]),
                    1024,
                ),
                (comfyui_step.comfyui_layout_to_packed(comfyui_layout), 600, 1024),
            )
        for packed, used, seq_len in other_layouts:
            self.assertEqual(packed["seq_len"], seq_len)
            self.assertEqual(packed["cu_seqlens"].tolist(), [0, used, seq_len])
            self.assertTrue((packed["img_position_ids"][used:] == 0).all())
            self.assertTrue((packed["token_tags"][used:] == -1).all())
        for text_len, packed in layouts.items():
            ref = reference[text_len]
            used = int(ref["cu_seqlens"][1])
            self.assertEqual(packed["seq_len"], buckets[text_len])
            self.assertEqual(
                packed["cu_seqlens"].tolist(), [0, used, buckets[text_len]]
            )
            torch.testing.assert_close(
                packed["img_position_ids"][:used], ref["img_position_ids"][:used]
            )
            self.assertTrue((packed["img_position_ids"][used:] == 0).all())
            self.assertTrue((packed["token_tags"][used:] == -1).all())
            for key in ("img_pos", "audio_pos", "text_pos", "update_mask"):
                torch.testing.assert_close(packed[key], ref[key])

    def test_install_keeps_a_function_set_before_it(self):
        # A hook applied around the padding before the install (the
        # HookRegistry runs before the worker's runtime patches) still runs,
        # and gets the TPU alignment.
        stock = packed_sequence.minimax_h3_padded_seq_len
        calls = []

        def hooked(used, alignment=64):
            calls.append((used, alignment))
            return stock(used, alignment)

        with (
            patch.object(packed_sequence, "minimax_h3_padded_seq_len", hooked),
            _installed(),
        ):
            packed = _packed(60)
        used = int(packed["cu_seqlens"][1])
        self.assertEqual(calls, [(used, 512)])
        self.assertEqual(packed["seq_len"], 512)
        self.assertIs(packed_sequence.minimax_h3_padded_seq_len, stock)


class TestMiniMaxH3LiveLength(CustomTestCase):
    def test_blocks_read_the_live_length_only_from_the_attention(self):
        _init_parallel_state()
        with torch.device("meta"):
            model = dit.MiniMaxH3DiTModel(
                config=MiniMaxH3DiTConfig(), hf_config={}, quant_config=None
            )
        self.assertFalse(model._attention_reads_live_length())
        attn = model.blocks[0].attn
        attn._attention_impl = _DeviceLiveLengthAttention(attn.softmax_scale)
        self.assertTrue(model._attention_reads_live_length())
        # Cache-DiT swaps the block list for its wrapper while it runs.
        model.blocks = torch.nn.ModuleList([torch.nn.Identity()])
        self.assertFalse(model._attention_reads_live_length())

    def test_live_length_attention_without_host_bounds_needs_its_kernel(self):
        # SDPA would read the dropped host bounds back and compile once per
        # live length; host bounds (the refiner's) keep per-segment SDPA.
        impl = TpuSplashAttentionImpl(
            num_heads=2,
            head_size=128,
            causal=False,
            softmax_scale=128**-0.5,
            packed_trailing_padding=True,
        )
        # As on a tpu7x worker; host tensors fail the kernel's input checks.
        impl.trailing_padding_on_device = True
        q = torch.zeros(512, 2, 128, dtype=torch.bfloat16)
        cu = torch.tensor([0, 300, 512], dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "without host bounds"):
            impl.forward_varlen(q, q, q, cu_seqlens=cu, max_seqlen=512)
        out = impl.forward_varlen(
            q, q, q, cu_seqlens=cu, max_seqlen=300, cu_seqlens_host=(0, 300, 512)
        )
        self.assertEqual(out.shape, q.shape)

    def test_forward_gives_blocks_no_host_bounds_for_a_live_length_attention(self):
        # Host bounds or a live max_seqlen would key each compiled block on
        # the prompt length; attention without the live length keeps both.
        _init_parallel_state()
        torch.manual_seed(0)
        arch = _tiny_arch()
        model = dit.MiniMaxH3DiTModel(
            config=MiniMaxH3DiTConfig(arch_config=arch), hf_config={}, quant_config=None
        )
        for param in model.parameters():
            param.data.normal_(0, 0.02)
        attn = model.blocks[0].attn
        host_bounds_impl = SDPAImpl(
            num_heads=attn.num_heads,
            head_size=attn.head_dim,
            causal=False,
            softmax_scale=attn.softmax_scale,
        )
        # Resolved, as forward would: every attention (the refiner's too) has
        # an impl, so forward keeps the ones installed here.
        for module in model.modules():
            if isinstance(module, dit.MiniMaxH3Attention):
                module._attention_impl = host_bounds_impl
        model._resolved_attention_backend = AttentionBackendEnum.TORCH_SDPA
        packed = packed_sequence.minimax_h3_packed_sequence(
            text_len=20,
            latent_t=1,
            latent_h=4,
            latent_w=4,
            audio_t=2,
            include_keyframe_cond=False,
        )
        seq_len, cu = packed["seq_len"], packed["cu_seqlens"]
        kwargs = MiniMaxH3DenoiseBranch(
            packed=packed,
            text_embeddings=torch.randn(20, arch.text_dim).bfloat16(),
            token_tags=packed["token_tags"],
            device=torch.device("cpu"),
        ).forward_kwargs(
            video_rows=torch.randn(
                packed["img_pos"].numel(), MINIMAX_H3_VIDEO_ROW_WIDTH
            ),
            audio_rows=torch.randn(
                packed["audio_pos"].numel(), MINIMAX_H3_AUDIO_ROW_WIDTH
            ),
            step_timesteps=(torch.tensor([0.5]), torch.zeros(seq_len).long(), None),
        )
        for impl, cu_seqlens_host, max_seqlen in (
            (_DeviceLiveLengthAttention(attn.softmax_scale), None, seq_len),
            (host_bounds_impl, tuple(cu.tolist()), int(cu[1])),
        ):
            attn._attention_impl = impl
            with (
                patch.object(
                    dit.MiniMaxH3DiTBlock,
                    "forward",
                    autospec=True,
                    side_effect=dit.MiniMaxH3DiTBlock.forward,
                ) as block_forward,
                torch.no_grad(),
            ):
                model(**kwargs)
            self.assertEqual(block_forward.call_count, arch.num_layers)
            self.assertEqual(
                block_forward.call_args.kwargs["cu_seqlens_host"], cu_seqlens_host
            )
            self.assertEqual(block_forward.call_args.kwargs["max_seqlen"], max_seqlen)


def _tiny_block():
    """One DiT block with a live-length attention, and a runner taking `used`."""
    _init_parallel_state()
    torch.manual_seed(0)
    seq_len = 128
    arch = _tiny_arch()
    block = dit.MiniMaxH3DiTBlock(arch, None, prefix="blocks.0")
    for param in block.parameters():
        param.data.normal_(0, 0.02)
    attn = block.attn
    attn._attention_impl = _DeviceLiveLengthAttention(attn.softmax_scale)
    attn._attention_backend_enum = AttentionBackendEnum.TORCH_SDPA

    num_timesteps = 2
    adaln_input = torch.randn(num_timesteps, arch.time_embed_dim).bfloat16()
    combined = torch.randint(
        0, num_timesteps * MINIMAX_H3_ADALN_MODALITY_NUM, (seq_len,)
    )
    freqs = torch.randn(seq_len, arch.rope_inv_freq_len * 6)
    rope_cache = (
        dit._rope_cos_sin_cache(freqs, dtype=torch.bfloat16),
        torch.arange(seq_len),
    )
    x = torch.randn(seq_len, arch.hidden_size).bfloat16()

    def run(module, used):
        return module(
            x.clone(),
            adaln_input=adaln_input,
            combined_indices=combined,
            rope_cache=rope_cache,
            cu_seqlens=torch.tensor([0, used, seq_len], dtype=torch.int32),
            cu_seqlens_host=None,
            max_seqlen=seq_len,
        )

    return block, run


class _OneBlockDiT(torch.nn.Module):
    """One block under the DiT's compile conditions."""

    def __init__(self, block):
        super().__init__()
        self.blocks = torch.nn.ModuleList([block])
        self._compile_conditions = dit.MiniMaxH3DiTModel._compile_conditions
        self._compile_regions_spmd_safe = (
            dit.MiniMaxH3DiTModel._compile_regions_spmd_safe
        )

    def forward(self, *args, **kwargs):
        return self.blocks[0](*args, **kwargs)


def _compiled_block_ops(regional):
    """The ops of one block compiled as the denoising stage compiles a DiT, by
    region or whole; the one graph matches eager across live lengths."""
    block, run = _tiny_block()
    graphs = []

    def counting_backend(graph_module, example_inputs):
        graphs.append(graph_module)
        return graph_module.forward

    compile_kwargs = dict(backend=counting_backend, fullgraph=True, dynamic=False)
    registry = torch_compile.CompiledModuleRegistry()
    with (
        _installed(),
        patch.object(torch_compile, "current_platform", TpuOOTPlatform()),
        compiler_config.patch(cache_key_tag=""),
        torch.no_grad(),
    ):
        eager = {used: run(block, used) for used in (100, 77, 128)}
        model = _OneBlockDiT(block)
        if regional:
            registry.compile_regions_once(model, compile_kwargs=compile_kwargs)
        else:
            registry.compile_once(model, compile_kwargs=compile_kwargs)
        for used, out in eager.items():
            torch.testing.assert_close(run(model, used), out)
    (graph,) = graphs
    return [n for n in graph.graph.nodes if n.op == "call_function"]


class TestMiniMaxH3CompiledBlock(CustomTestCase):
    def test_regional_block_compiles_once_across_live_lengths_marked_spmd_safe(self):
        # torch_tpu keeps the collectives of an spmd-safe graph in one program.
        ops = _compiled_block_ops(regional=True)
        self.assertTrue(ops)
        for node in ops:
            self.assertEqual(node.meta.get("custom"), {"spmd_safe": True}, node)

    def test_whole_dit_compile_leaves_blocks_unmarked(self):
        # The mark is for one program per block, not one per DiT.
        ops = _compiled_block_ops(regional=False)
        self.assertTrue(ops)
        for node in ops:
            self.assertNotIn("spmd_safe", node.meta.get("custom", {}), node)

    def test_eager_block_enters_no_spmd_safe_region(self):
        # spmd_safe's eager branch syncs every block's inputs and outputs.
        from torch_tpu._internal.distributed import tpu_distributed

        block, run = _tiny_block()
        with (
            _installed(),
            patch.multiple(
                tpu_distributed,
                enter_spmd_safe_region=DEFAULT,
                exit_spmd_safe_region=DEFAULT,
            ) as region,
            torch.no_grad(),
        ):
            run(block, 100)
        region["enter_spmd_safe_region"].assert_not_called()

    def test_only_the_dit_blocks_compile(self):
        # The refiner's blocks also match is_block and run at the prompt length.
        _init_parallel_state()
        with torch.device("meta"):
            model = dit.MiniMaxH3DiTModel(
                config=MiniMaxH3DiTConfig(arch_config=_tiny_arch()),
                hf_config={},
                quant_config=None,
            )
        with _installed():
            (condition,) = dit.MiniMaxH3DiTModel._compile_conditions
            compiled = {n for n, m in model.named_modules() if condition(n, m)}
        self.assertEqual(
            compiled, {f"blocks.{i}" for i in range(model.arch.num_layers)}
        )


class _HostTpuPlatform(TpuOOTPlatform):
    """The TPU platform with the device queries answered on the host, so the
    server-process argument checks run without a TPU."""

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        return 96 << 30

    @classmethod
    def get_available_gpu_memory(cls, *args, **kwargs) -> float:
        return 90.0


@contextlib.contextmanager
def _image_installed():
    """minimax_h3.install() and image.install() with every patched name restored."""
    with contextlib.ExitStack() as stack:
        for target, name in (
            (image_config, "_dense_attention_backend"),
            (image_config.MiniMaxH3ImagePipelineConfig, "validate_server_args"),
            (denoising, "_image_packed_seq_len"),
        ):
            stack.enter_context(patch.object(target, name, getattr(target, name)))
        stack.enter_context(_installed())
        minimax_h3_image.install()
        minimax_h3_image.install()  # idempotent
        yield


class TestMiniMaxH3Image(CustomTestCase):
    def _server_args(self, tmp, **kwargs):
        platform = _HostTpuPlatform()
        with contextlib.ExitStack() as stack:
            for module in (args_module, auto_tune_module, image_config):
                stack.enter_context(patch.object(module, "current_platform", platform))
            # The config patches the platform installs, restored afterwards.
            for target, name in (
                (image_config, "_dense_attention_backend"),
                (image_config.MiniMaxH3ImagePipelineConfig, "validate_server_args"),
            ):
                stack.enter_context(patch.object(target, name, getattr(target, name)))
            return ServerArgs(
                model_path=f"{tmp}/MiniMax-H3-Image",
                pipeline_config=image_config.MiniMaxH3ImagePipelineConfig(),
                log_level="error",
                output_path=f"{tmp}/outputs",
                input_save_path=f"{tmp}/inputs",
                **kwargs,
            )

    def test_server_args_take_the_splash_backend(self):
        # The TPU platform serves no FA: the image config must accept the splash
        # backend, and pick it for the transformer when none is given.
        ulysses = dict(num_gpus=8, sp_degree=8, ulysses_degree=8)
        with tempfile.TemporaryDirectory() as tmp:
            for kwargs in (
                {},
                {"attention_backend": "tpu_splash_attn"},
                {
                    **ulysses,
                    "attention_backend": "tpu_splash_attn",
                    "enable_torch_compile": True,
                    "regional_compile": True,
                    "encoder_parallel": "fold",
                },
            ):
                with self.subTest(**kwargs):
                    args = self._server_args(tmp, **kwargs)
                    self.assertEqual(
                        args.requested_component_attention_backend("transformer"),
                        "oot",
                    )
            # Other dense backends and ring stay refused, with advice that works
            # on TPU (it serves no FlashAttention and refuses --tp-size).
            for kwargs, error in (
                ({"attention_backend": "fa"}, "tpu_splash_attn.*; got fa$"),
                (
                    {"attention_backend": "torch_sdpa"},
                    "tpu_splash_attn.*; got torch_sdpa$",
                ),
                (
                    {"num_gpus": 2, "sp_degree": 2, "ring_degree": 2},
                    "no ring parallelism on TPU; use --ulysses-degree$",
                ),
            ):
                with self.subTest(**kwargs), self.assertRaisesRegex(ValueError, error):
                    self._server_args(tmp, **kwargs)

    def test_other_platforms_keep_the_stock_backend(self):
        # Pinned: on a TPU CI host this process's own platform is the TPU one.
        cpu = CpuPlatform()
        with patch.object(image_config, "current_platform", cpu):
            stock = image_config._dense_attention_backend()
        with _image_installed():
            self.assertIsNot(
                image_config._dense_attention_backend,
                minimax_h3_image._STOCK["_dense_attention_backend"],
            )
            with patch.object(image_config, "current_platform", cpu):
                self.assertEqual(image_config._dense_attention_backend(), stock)
                # The stock refusal, word for word, off TPU.
                config = image_config.MiniMaxH3ImagePipelineConfig()
                args = Mock(
                    backend="auto", attention_backend="torch_sdpa", ring_degree=1
                )
                args.resolve_component_attention_backend.return_value = (None, None)
                with self.assertRaisesRegex(
                    ValueError, "requires dense FlashAttention .*--attention-backend fa"
                ):
                    config.validate_server_args(args)
            with patch.object(image_config, "current_platform", _HostTpuPlatform()):
                self.assertIs(
                    image_config._dense_attention_backend(), AttentionBackendEnum.OOT
                )

    def test_image_rows_pad_to_512_row_buckets(self):
        # 2048x2048 canvas (64x64 tokens) with a 300-token prompt, and an edit
        # with one 1024x1024 reference near a bucket edge.
        cases = (
            (300, 128, 128, []),
            (480, 128, 128, []),
            (497, 128, 128, []),
            (1500, 128, 128, [{"kind": "image", "latent_h": 64, "latent_w": 64}]),
        )
        stock = {}
        for text_len, h, w, blocks in cases:
            stock[text_len] = _image_branch(text_len, h, w, blocks)
        with _image_installed():
            padded = {
                text_len: _image_branch(text_len, h, w, blocks)
                for text_len, h, w, blocks in cases
            }
        self.assertEqual(
            {t: p.packed["seq_len"] for t, p in padded.items()},
            {300: 4608, 480: 4608, 497: 5120, 1500: 6656},
        )
        for text_len, branch in padded.items():
            ref = stock[text_len].packed
            packed = branch.packed
            used = int(ref["cu_seqlens"][1])
            # The stock length keeps at least 16 padding rows; the buckets keep it.
            self.assertGreaterEqual(packed["seq_len"], ref["seq_len"])
            self.assertEqual(packed["seq_len"] // 8 % 16, 0)
            self.assertEqual(
                packed["cu_seqlens"].tolist(), [0, used, packed["seq_len"]]
            )
            torch.testing.assert_close(
                packed["img_position_ids"][:used], ref["img_position_ids"][:used]
            )
            self.assertTrue((packed["img_position_ids"][used:] == 0).all())
            self.assertTrue((packed["token_tags"][used:] == -1).all())
            torch.testing.assert_close(
                branch.token_tags[:used], stock[text_len].token_tags[:used]
            )
            for key in ("img_pos", "text_pos", "update_mask"):
                torch.testing.assert_close(packed[key], ref[key])

    def test_image_rows_take_a_padding_hook(self):
        # The megakernel's HookRegistry hook wraps minimax_h3_padded_seq_len;
        # the image stage reaches it as the other builders do.
        calls = []

        def hooked(used, alignment=64):
            calls.append(used)
            return 8 * 1024

        with (
            patch.object(packed_sequence, "minimax_h3_padded_seq_len", hooked),
            _image_installed(),
        ):
            branch = _image_branch(300, 128, 128, [])
        self.assertEqual(calls, [4416])
        self.assertEqual(branch.packed["seq_len"], 8 * 1024)


def _image_branch(text_len, latent_h, latent_w, blocks):
    embedding = {
        "text_len": text_len,
        "hidden_states": torch.zeros(text_len, 8),
        "text_token_tags": torch.ones(text_len, dtype=torch.long),
    }
    return denoising._image_branch_inputs(embedding, blocks, latent_h, latent_w)


class TestMiniMaxH3FullLoopPlatform(CustomTestCase):
    def test_full_loop_admits_tpu_and_rejects_an_unlisted_platform(self):
        listed = (
            "is_cuda",
            "is_hip",
            "is_cpu",
            "is_mps",
            "is_npu",
            "is_xpu",
            "is_out_of_tree",
        )
        past_gate = RuntimeError("past the platform gate")
        for is_tpu, error in ((True, "past the platform gate"), (False, "requires")):
            platform = Mock(**{f"{name}.return_value": False for name in listed})
            platform.is_tpu.return_value = is_tpu
            platform.get_local_torch_device.side_effect = past_gate
            with (
                patch.object(denoising, "current_platform", platform),
                patch.object(denoising, "_resolve_full_loop_context"),
                self.assertRaisesRegex(RuntimeError, error),
            ):
                denoising.MiniMaxH3DenoisingStage._run_full_loop(
                    None, batch=None, server_args=None
                )


class TestTextPathBucketing(CustomTestCase):
    def test_bucket_boundaries(self):
        self.assertEqual(minimax_h3.text_encoder_bucket(1), 128)
        self.assertEqual(minimax_h3.text_encoder_bucket(128), 128)
        self.assertEqual(minimax_h3.text_encoder_bucket(129), 256)
        self.assertEqual(minimax_h3.text_encoder_bucket(208), 256)
        self.assertEqual(minimax_h3.text_encoder_bucket(256), 256)
        self.assertEqual(minimax_h3.text_encoder_bucket(257), 512)
        self.assertEqual(minimax_h3.text_encoder_bucket(512), 512)
        self.assertEqual(minimax_h3.text_encoder_bucket(513), 1024)
        self.assertEqual(minimax_h3.refiner_bucket(1), 512)
        self.assertEqual(minimax_h3.refiner_bucket(512), 512)
        self.assertEqual(minimax_h3.refiner_bucket(513), 1024)
        with self.assertRaises(ValueError):
            minimax_h3.text_encoder_bucket(0)
        with self.assertRaises(ValueError):
            minimax_h3.refiner_bucket(0)

    def test_encode_ids_right_pads_text_only_and_releases_backing_view(self):
        import gc

        seen_shapes = []

        def fake_encode(self, input_ids, **kwargs):
            seen_shapes.append(tuple(input_ids.shape))
            return input_ids.to(torch.bfloat16).unsqueeze(1).expand(-1, 4).clone()

        wrapped = minimax_h3._bucket_encode_ids(fake_encode)
        ids = torch.arange(1, 179, dtype=torch.long)
        view = wrapped(object(), ids)
        self.assertEqual(seen_shapes[-1], (256,))
        self.assertEqual(tuple(view.shape), (178, 4))
        self.assertTrue(torch.equal(view[:, 0], ids.to(torch.bfloat16)))
        padded = minimax_h3._lookup_padded(view)
        self.assertIsNotNone(padded)
        self.assertEqual(tuple(padded.shape), (256, 4))
        self.assertTrue(
            torch.equal(padded[178:, 0], torch.zeros(78, dtype=torch.bfloat16))
        )
        key = id(view)
        del view, padded
        gc.collect()
        self.assertNotIn(key, minimax_h3._PADDED_TEXT_VIEWS)

        # Exact bucket length and multimodal calls pass straight through.
        exact = wrapped(object(), torch.arange(128, dtype=torch.long))
        self.assertEqual(seen_shapes[-1], (128,))
        self.assertIsNone(minimax_h3._lookup_padded(exact))
        mm = wrapped(
            object(),
            torch.arange(10, dtype=torch.long),
            pixel_values=torch.zeros(1),
            image_grid_thw=torch.ones(1, 3, dtype=torch.long),
        )
        self.assertEqual(seen_shapes[-1], (10,))
        self.assertEqual(tuple(mm.shape), (10, 4))

    def test_refine_prompt_embeds_buckets_with_device_live_length(self):
        _init_parallel_state()
        torch.manual_seed(0)
        arch = _tiny_arch()
        model = dit.MiniMaxH3DiTModel(
            config=MiniMaxH3DiTConfig(arch_config=arch), hf_config={}, quant_config=None
        )
        for param in model.parameters():
            param.data.normal_(0, 0.02)
        for block in model.token_refiner.blocks:
            block.attn._attention_impl = _DeviceLiveLengthAttention(
                block.attn.softmax_scale
            )
            block.attn._attention_backend_enum = AttentionBackendEnum.TORCH_SDPA
        model._resolved_attention_backend = AttentionBackendEnum.TORCH_SDPA

        text_len = 178
        padded_in = torch.randn(256, arch.text_dim, dtype=torch.bfloat16)
        prompt_view = padded_in[:text_len]
        minimax_h3._remember_padded(prompt_view, padded_in)
        cu = torch.tensor([0, text_len, text_len], dtype=torch.int32)

        # Reference: unpadded refiner using SDPAImpl on exact text_len.
        sdpa = SDPAImpl(
            num_heads=arch.num_attention_heads,
            head_size=arch.attention_head_dim,
            causal=False,
            softmax_scale=arch.attention_head_dim**-0.5,
        )
        for block in model.token_refiner.blocks:
            block.attn._attention_impl = sdpa
        with torch.no_grad():
            want = model.refine_prompt_embeds(
                prompt_view, cu, device=torch.device("cpu")
            )

        for block in model.token_refiner.blocks:
            block.attn._attention_impl = _DeviceLiveLengthAttention(
                block.attn.softmax_scale
            )
        seen_shapes = []
        orig_refiner_fwd = model.token_refiner.forward

        def spy_refiner(x, **kwargs):
            seen_shapes.append(
                (tuple(x.shape), kwargs["cu_seqlens_host"], kwargs["max_seqlen"])
            )
            return orig_refiner_fwd(x, **kwargs)

        with (
            _installed(),
            patch.object(model.token_refiner, "forward", side_effect=spy_refiner),
            torch.no_grad(),
        ):
            got = model.refine_prompt_embeds(
                prompt_view, cu, device=torch.device("cpu")
            )
        self.assertEqual(seen_shapes, [((512, arch.hidden_size), None, 512)])
        self.assertEqual(tuple(got.shape), (text_len, arch.hidden_size))
        self.assertIsNotNone(minimax_h3._lookup_padded(got))
        self.assertEqual(
            tuple(minimax_h3._lookup_padded(got).shape), (512, arch.hidden_size)
        )
        torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)

    def test_embed_static_shard_matches_stock_with_constant_projection_shape(self):
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
            _build_local_embedding_layout,
        )

        _init_parallel_state()
        torch.manual_seed(1)
        arch = _tiny_arch()
        model = dit.MiniMaxH3DiTModel(
            config=MiniMaxH3DiTConfig(arch_config=arch), hf_config={}, quant_config=None
        )
        for param in model.parameters():
            param.data.normal_(0, 0.02)
        stock_embed = dit.MiniMaxH3DiTModel.__dict__["_embed"]
        wrapped_embed = minimax_h3._embed_static_shard(stock_embed)

        world_size = 4
        proj_shapes = {rank: set() for rank in range(world_size)}
        orig_vproj = model.video_patch_proj.forward

        for text_len in (20, 47, 178, 208):
            with patch.object(
                packed_sequence,
                "minimax_h3_padded_seq_len",
                lambda used, alignment=4096: -(-used // 4096) * 4096,
            ):
                packed = packed_sequence.minimax_h3_packed_sequence(
                    text_len=text_len,
                    latent_t=52,
                    latent_h=16,
                    latent_w=16,
                    audio_t=16,
                    include_keyframe_cond=False,
                )
            seq_len = int(packed["seq_len"])
            local_len = seq_len // world_size
            img_pos = packed["img_pos"].view(-1).long()
            audio_pos = packed["audio_pos"].view(-1).long()
            text_pos = packed["text_pos"].view(-1).long()
            x = torch.zeros(1, seq_len, MINIMAX_H3_VIDEO_ROW_WIDTH)
            audio_x = torch.zeros(1, seq_len, MINIMAX_H3_AUDIO_ROW_WIDTH)
            x[0].index_copy_(
                0, img_pos, torch.randn(img_pos.numel(), MINIMAX_H3_VIDEO_ROW_WIDTH)
            )
            audio_x[0].index_copy_(
                0, audio_pos, torch.randn(audio_pos.numel(), MINIMAX_H3_AUDIO_ROW_WIDTH)
            )
            padded_text = torch.randn(512, arch.hidden_size, dtype=torch.bfloat16)
            text_view = padded_text[:text_len]
            minimax_h3._remember_padded(text_view, padded_text)
            refiner_cu = torch.tensor([0, text_len, text_len], dtype=torch.int32)
            timesteps = torch.tensor([0.5, 0.25], dtype=torch.float32)

            for rank in range(world_size):
                row_start = rank * local_len
                row_stop = row_start + local_len
                local_layout = _build_local_embedding_layout(
                    seq_len=seq_len,
                    text_pos=text_pos,
                    img_pos=img_pos,
                    audio_pos=audio_pos,
                    world_size=world_size,
                    rank=rank,
                    device=torch.device("cpu"),
                )
                kwargs = dict(
                    x=x,
                    audio_x=audio_x,
                    text_embeddings_selected=text_view,
                    unique_timesteps=timesteps,
                    img_pos=img_pos,
                    audio_pos=audio_pos,
                    text_pos=text_pos,
                    refiner_cu_seqlens=refiner_cu,
                    refiner_max_seqlen=text_len,
                    row_start=row_start,
                    row_stop=row_stop,
                    device=torch.device("cpu"),
                    refined_prompt_embeds_length=text_len,
                    local_embedding_layout=local_layout,
                )
                with torch.no_grad():
                    want_emb, want_t = stock_embed(model, **kwargs)

                    def spy_vproj(inp, _rank=rank):
                        proj_shapes[_rank].add(tuple(inp.shape))
                        return orig_vproj(inp)

                    with patch.object(
                        model.video_patch_proj, "forward", side_effect=spy_vproj
                    ):
                        got_emb, got_t = wrapped_embed(model, **kwargs)
                torch.testing.assert_close(got_emb, want_emb, rtol=1e-2, atol=1e-2)
                torch.testing.assert_close(got_t, want_t, rtol=0, atol=0)
        for rank in range(world_size):
            self.assertEqual(
                len(proj_shapes[rank]), 1, f"rank {rank}: {proj_shapes[rank]}"
            )

    def test_embed_static_shard_falls_back_on_nonpositive_text_len(self):
        stock = Mock(return_value=("emb", "t"))
        wrapped = minimax_h3._embed_static_shard(stock)
        dummy = Mock()
        for bad_len in (0, -3):
            out = wrapped(
                dummy,
                refined_prompt_embeds_length=bad_len,
                local_embedding_layout={},
            )
            self.assertEqual(out, ("emb", "t"))
        self.assertEqual(stock.call_count, 2)

    def test_refine_bucketed_releases_mps_weights_on_error(self):
        stock = Mock()
        wrapped = minimax_h3._bucket_refine_prompt_embeds(stock)
        model = Mock()
        model.condition_proj.side_effect = RuntimeError("boom")
        embeds = torch.zeros(16, 8, dtype=torch.bfloat16)
        cu = torch.tensor([0, 16, 16], dtype=torch.int32)
        with patch.object(minimax_h3, "_refiner_reads_live_length", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                wrapped(model, embeds, cu, device=torch.device("cpu"))
        model.materialize_mps_non_layer_weights.assert_called_once_with(
            "condition_proj", "token_refiner.final_norm"
        )
        model.release_mps_non_layer_weights.assert_called_once_with(
            "condition_proj", "token_refiner.final_norm"
        )

    def test_refiner_buckets_only_where_forward_varlen_takes_its_kernel(self):
        # Without host bounds TpuSplashAttentionImpl.forward_varlen raises
        # unless its live-length kernel takes the call; anything else keeps
        # the stock refiner (host bounds, per-segment SDPA).
        from sglang_tpu.multimodal_gen import tpu_splash_attn

        def refiner(head_dim=128, causal=False):
            impl = TpuSplashAttentionImpl(
                num_heads=2,
                head_size=head_dim,
                causal=causal,
                softmax_scale=head_dim**-0.5,
                packed_trailing_padding=True,
            )
            impl.trailing_padding_on_device = True  # as on a tpu7x worker
            attn = SimpleNamespace(num_heads=2, head_dim=head_dim, _attention_impl=impl)
            blocks = [SimpleNamespace(attn=attn)]
            return SimpleNamespace(token_refiner=SimpleNamespace(blocks=blocks))

        h3, head_dim_64, causal = refiner(), refiner(head_dim=64), refiner(causal=True)
        tpu = SimpleNamespace(type="tpu")
        takes = minimax_h3._refiner_reads_live_length
        with patch.object(
            tpu_splash_attn, "_check_splash_available", return_value=True
        ):
            self.assertTrue(takes(h3, tpu))
            self.assertFalse(takes(head_dim_64, tpu))
            self.assertFalse(takes(causal, tpu))
            self.assertFalse(takes(h3, torch.device("cpu")))
            stock = Mock(return_value="stock")
            embeds = torch.zeros(16, 8, dtype=torch.bfloat16)
            cu = torch.tensor([0, 16, 16], dtype=torch.int32)
            refine = minimax_h3._bucket_refine_prompt_embeds(stock)
            self.assertEqual(refine(head_dim_64, embeds, cu, device=tpu), "stock")
            stock.assert_called_once_with(head_dim_64, embeds, cu, device=tpu)
        with patch.object(
            tpu_splash_attn, "_check_splash_available", return_value=False
        ):
            self.assertFalse(takes(h3, tpu))

    def test_encoder_live_rows_do_not_see_the_right_padding(self):
        # encode_bucketed relies on Qwen3-VL's causal text attention: two
        # layers of the real text stack, random weights, SDPA attention (as TPU
        # runs prompts up to 512 tokens; longer buckets run its causal kernel).
        from transformers.models.qwen3_vl.configuration_qwen3_vl import (
            Qwen3VLTextConfig,
        )

        from sglang.multimodal_gen.runtime.layers.attention.selector import (
            global_force_attn_backend_context_manager,
        )
        from sglang.multimodal_gen.runtime.managers.forward_context import (
            set_forward_context,
        )
        from sglang.multimodal_gen.runtime.models.encoders import minimax_h3_qwen3vl
        from sglang.multimodal_gen.runtime.models.encoders.qwen3vl import (
            Qwen3VLModel,
            Qwen3VLTextModel,
        )

        _init_parallel_state()
        config = Qwen3VLTextConfig(
            vocab_size=64,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            rope_scaling={
                "rope_type": "default",
                "mrope_section": [2, 3, 3],
                "mrope_interleaved": True,
            },
        )
        torch.manual_seed(0)
        with global_force_attn_backend_context_manager(AttentionBackendEnum.TORCH_SDPA):
            language_model = Qwen3VLTextModel(config)
        for param in language_model.parameters():
            param.data.normal_(0, 0.2)
        language_model.norm = torch.nn.Identity()  # as MiniMaxH3Qwen3VLEncoder
        model = Qwen3VLModel.__new__(Qwen3VLModel)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(
            vision_config=SimpleNamespace(spatial_merge_size=2),
            image_token_id=60,
            video_token_id=61,
            vision_start_token_id=59,
            output_attentions=False,
            output_hidden_states=False,
            use_return_dict=True,
        )
        model.rope_deltas, model.visual = None, None
        model.language_model = language_model
        encoder = MiniMaxH3Qwen3VLEncoder.__new__(MiniMaxH3Qwen3VLEncoder)
        torch.nn.Module.__init__(encoder)
        encoder.model, encoder.hidden_dim = model, 64
        encoder.conditioning_projection = None
        stock = MiniMaxH3Qwen3VLEncoder.__dict__["encode_ids"]
        stock = getattr(stock, "__wrapped__", stock)
        ids = torch.randint(1, 59, (178,))
        pads = (torch.zeros(78, dtype=ids.dtype), torch.randint(1, 59, (78,)))
        with (
            patch.object(
                minimax_h3_qwen3vl, "get_local_torch_device", return_value=ids.device
            ),
            set_forward_context(0, None),
        ):
            zeros, other = (stock(encoder, torch.cat((ids, pad))) for pad in pads)
            bucketed = minimax_h3._bucket_encode_ids(stock)(encoder, ids)
            exact = stock(encoder, ids)
        # Other padding, the same live rows bit for bit.
        self.assertFalse(torch.equal(zeros[178:], other[178:]))
        self.assertTrue(torch.equal(zeros[:178], other[:178]))
        self.assertTrue(torch.equal(bucketed, zeros[:178]))
        self.assertEqual(tuple(minimax_h3._lookup_padded(bucketed).shape), (256, 64))
        # The exact length runs other shapes: equal up to rounding.
        torch.testing.assert_close(bucketed, exact, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    unittest.main()
