# SPDX-License-Identifier: Apache-2.0
"""Tests for sglang_tpu's MiniMax H3 patches (sglang_tpu.multimodal_gen.minimax_h3.patches)."""

import contextlib
import tempfile
import unittest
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
            (dit.MiniMaxH3MLP, "forward"),
        ):
            stack.enter_context(patch.object(target, name, getattr(target, name)))
        minimax_h3.install()
        minimax_h3.install()  # idempotent
        yield


class TestShardEmbedding(CustomTestCase):
    def test_full_row_embedding_unless_each_rank_embeds_its_shard(self):
        stock = dit.MiniMaxH3DiTModel.__dict__["_embed"]
        for shard in (False, True):
            with (
                tpu_envs.SGLANG_TPU_OPT_H3_SHARD_EMBEDDING.override(shard),
                _installed(),
            ):
                embed = dit.MiniMaxH3DiTModel.__dict__["_embed"]
                self.assertEqual(embed is stock, shard)
        self.assertIs(dit.MiniMaxH3DiTModel.__dict__["_embed"], stock)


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


def _meta_fc1():
    _init_parallel_state()
    with torch.device("meta"):
        return dit.MiniMaxH3MLP(_tiny_arch(), quant_config=None, prefix="test.mlp").fc1


def _lora_fc1(base, *, merged, disable_lora=False, has_lora_output_offset=False):
    """A LoRA wrapper around ``base`` in one adapter state, without adapters."""
    from sglang.multimodal_gen.runtime.layers.lora.linear import (
        MergedColumnParallelLinearWithLoRA,
    )

    wrapper = object.__new__(MergedColumnParallelLinearWithLoRA)
    torch.nn.Module.__init__(wrapper)
    wrapper.base_layer = base
    wrapper.merged = merged
    wrapper.disable_lora = disable_lora
    wrapper.has_lora_output_offset = has_lora_output_offset
    return wrapper


class TestSplittableFc1(CustomTestCase):
    """The fc1 states the SwiGLU split takes; the rest keep the stock forward."""

    def test_plain_fc1_splits(self):
        fc1 = _meta_fc1()
        self.assertIs(minimax_h3._splittable_fc1(fc1), fc1)

    def test_quantized_fc1_stays_stock(self):
        from sglang.multimodal_gen.runtime.layers.linear import UnquantizedLinearMethod

        class _QuantMethodStub(UnquantizedLinearMethod):
            pass

        fc1 = _meta_fc1()
        fc1.quant_method = _QuantMethodStub()
        self.assertIsNone(minimax_h3._splittable_fc1(fc1))

    def test_pre_hooked_fc1_stays_stock(self):
        fc1 = _meta_fc1()
        fc1.register_forward_pre_hook(lambda mod, args: args)
        self.assertIsNone(minimax_h3._splittable_fc1(fc1))

    def test_post_hooked_fc1_stays_stock(self):
        fc1 = _meta_fc1()
        fc1.register_forward_hook(lambda mod, args, out: out)
        self.assertIsNone(minimax_h3._splittable_fc1(fc1))

    def test_merged_lora_unwraps_to_base_layer(self):
        fc1 = _meta_fc1()
        wrapper = _lora_fc1(fc1, merged=True)
        self.assertIs(minimax_h3._splittable_fc1(wrapper), fc1)

    def test_disabled_lora_unwraps_to_base_layer(self):
        fc1 = _meta_fc1()
        wrapper = _lora_fc1(fc1, merged=False, disable_lora=True)
        self.assertIs(minimax_h3._splittable_fc1(wrapper), fc1)

    def test_active_unmerged_lora_stays_stock(self):
        wrapper = _lora_fc1(_meta_fc1(), merged=False)
        self.assertIsNone(minimax_h3._splittable_fc1(wrapper))

    def test_merged_lora_with_output_offset_stays_stock(self):
        wrapper = _lora_fc1(_meta_fc1(), merged=True, has_lora_output_offset=True)
        self.assertIsNone(minimax_h3._splittable_fc1(wrapper))

    def test_post_hooked_lora_wrapper_stays_stock(self):
        wrapper = _lora_fc1(_meta_fc1(), merged=True)
        wrapper.register_forward_hook(lambda mod, args, out: out)
        self.assertIsNone(minimax_h3._splittable_fc1(wrapper))

    def test_post_hooked_lora_base_layer_stays_stock(self):
        fc1 = _meta_fc1()
        fc1.register_forward_hook(lambda mod, args, out: out)
        wrapper = _lora_fc1(fc1, merged=True)
        self.assertIsNone(minimax_h3._splittable_fc1(wrapper))


class TestSwiGLUEpiloguePatch(CustomTestCase):
    # Compiled split dots vs the eager fused fc1: bf16 rounding differences.
    RTOL = 1.6e-2
    ATOL = 1e-2
    SPLIT_LINEARS = 3  # gate, up, fc2
    STOCK_LINEARS = 2  # fc1, fc2

    def _tpu_mlp(self):
        import torch_tpu  # noqa: F401

        _init_parallel_state()
        TpuOOTPlatform.set_device(TpuOOTPlatform.get_local_torch_device())
        torch.manual_seed(0)
        mlp = dit.MiniMaxH3MLP(_tiny_arch(), quant_config=None, prefix="test.mlp").to(
            "tpu"
        )
        for p in mlp.parameters():
            p.data.normal_(0.0, 0.05)
        return mlp

    def _eager_and_compiled(self, mlp, rows):
        """Eager and compiled outputs on ``rows`` rows, and the graph's targets."""
        from torch._dynamo.backends.registry import lookup_backend

        x = torch.randn(rows, 256, dtype=torch.bfloat16, device="tpu")
        targets = []
        tpu_backend = lookup_backend("tpu")

        def recording_backend(gm, example_inputs):
            targets.extend(str(node.target) for node in gm.graph.nodes)
            return tpu_backend(gm, example_inputs)

        with _installed(), torch.no_grad():
            eager_out = mlp(x)
            compiled = torch.compile(
                mlp, backend=recording_backend, dynamic=False, fullgraph=True
            )
            compiled_out = compiled(x)
        return eager_out.cpu(), compiled_out.cpu(), targets

    def _assert_graph(self, eager_out, compiled_out, targets, *, split):
        torch.testing.assert_close(
            compiled_out, eager_out, rtol=self.RTOL, atol=self.ATOL
        )
        linears = [t for t in targets if "linear" in t]
        expected = self.SPLIT_LINEARS if split else self.STOCK_LINEARS
        self.assertEqual(len(linears), expected, targets)
        barrier = any("optimization_barrier" in t for t in targets)
        self.assertEqual(barrier, split, targets)

    def test_install_wraps_mlp_forward_idempotently(self):
        stock = dit.MiniMaxH3MLP.__dict__["forward"]
        with _installed():
            wrapped = dit.MiniMaxH3MLP.__dict__["forward"]
            self.assertIsNot(wrapped, stock)
            self.assertTrue(getattr(wrapped, "__wrapped_by_sglang_tpu__", False))
        self.assertIs(dit.MiniMaxH3MLP.__dict__["forward"], stock)

    def test_tuple_input_delegates_to_stock_forward(self):
        # The pre-quantized (h_fp8, h_scales) input of the FP8 block path.
        calls = []

        def stock(mlp, x):
            calls.append(x)
            return "stock"

        mlp_forward = minimax_h3._swiglu_epilogue_forward(stock)
        x = (torch.zeros(4, 256), torch.ones(4, 1))
        with patch.object(torch.compiler, "is_compiling", return_value=True):
            self.assertEqual(mlp_forward(None, x), "stock")
        self.assertEqual(calls, [x])

    def test_compiled_mlp_splits_fc1_and_emits_optimization_barrier(self):
        mlp = self._tpu_mlp()
        eager_out, compiled_out, targets = self._eager_and_compiled(
            mlp, minimax_h3._MIN_SWIGLU_EPILOGUE_ROWS
        )
        self._assert_graph(eager_out, compiled_out, targets, split=True)

    def test_compiled_mlp_below_min_rows_keeps_stock_forward(self):
        mlp = self._tpu_mlp()
        eager_out, compiled_out, targets = self._eager_and_compiled(
            mlp, minimax_h3._MIN_SWIGLU_EPILOGUE_ROWS // 2
        )
        self._assert_graph(eager_out, compiled_out, targets, split=False)

    def test_compiled_merged_lora_fc1_uses_split_path(self):
        mlp = self._tpu_mlp()
        mlp.fc1 = _lora_fc1(mlp.fc1, merged=True)
        eager_out, compiled_out, targets = self._eager_and_compiled(
            mlp, minimax_h3._MIN_SWIGLU_EPILOGUE_ROWS
        )
        self._assert_graph(eager_out, compiled_out, targets, split=True)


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
        tpu_platform = TpuOOTPlatform()
        self.assertTrue(tpu_platform.is_out_of_tree())
        unlisted_platform = Mock(**{f"{name}.return_value": False for name in listed})
        unlisted_platform.get_local_torch_device.side_effect = past_gate
        for platform, error in (
            (tpu_platform, "past the platform gate"),
            (unlisted_platform, "requires"),
        ):
            with (
                patch.object(denoising, "current_platform", platform),
                patch.object(platform, "get_local_torch_device", side_effect=past_gate),
                patch.object(denoising, "_resolve_full_loop_context"),
                self.assertRaisesRegex(RuntimeError, error),
            ):
                denoising.MiniMaxH3DenoisingStage._run_full_loop(
                    None, batch=None, server_args=None
                )


if __name__ == "__main__":
    unittest.main()
