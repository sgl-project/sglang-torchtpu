# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the MiniMax-H3 megakernel integration (sglang_tpu.multimodal_gen.minimax_h3.megakernel).

The hook, its refusals, the plugin lifecycle, the padding seam and the
per-step input builders run in torch; the op's JAX function runs in Pallas
interpret mode on CPU devices: through ``enable`` and the stack's forward with
the served options at a small size, and on its operands against sglang's own
blocks, within the bf16 floor. One program serves every prompt length of a
21-prompt benchmark set at 1344x768x124, and the structured op lowers for
tpu7x (libtpu's compile-only client). Outside CI, tests skip without JAX,
torch_tpu or libtpu; in CI (SGLANG_IS_IN_CI) a missing one fails.
"""

import contextlib
import dataclasses
import importlib.util
import json
import logging
import os
import re
import socket
import subprocess
import sys
import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

# Host-CPU tests: in the TPU image the diffusion platform and JAX would
# otherwise select the TPU.
os.environ.setdefault("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import torch

from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (  # noqa: E402
    MINIMAX_H3_ADALN_MODALITY_NUM,
    MiniMaxH3DiTArchConfig,
    MiniMaxH3DiTConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import (
    MiniMaxH3PipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3_image import (
    MiniMaxH3ImagePipelineConfig,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    maybe_init_distributed_environment_and_model_parallel,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import (
    SDPABackend,
)
from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as dit
from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import LoRAPipeline
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    DenoisingStage,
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
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.denoising import (
    MiniMaxH3DenoisingStage,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.platforms.plugins import HookRegistry
from sglang.multimodal_gen.test.single_test_file.component_accuracy.utils import (
    ensure_distributed_env_defaults,
)
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase, is_in_ci

register_tpu_ci(
    est_time=140,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "diffusion"],
)

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir, os.pardir)
)

# sglang_tpu from the checkout where it is not installed.
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)

from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.multimodal_gen import hooks  # noqa: E402
from sglang_tpu.multimodal_gen.minimax_h3.megakernel import (  # noqa: E402
    bounds,
    hook,
    layout,
    pack,
)

_HAS_JAX = importlib.util.find_spec("jax") is not None
_HAS_TORCH_TPU = importlib.util.find_spec("torch_tpu") is not None

# SGLANG_TPU_OPT_H3_MEGAKERNEL_SHARD_ADALN is on by default; the tests that do
# not set it (with _flags or their own override) run the replicated AdaLN
# path, the one the single-process tests can vote on.
_MODULE_FLAGS = contextlib.ExitStack()


def setUpModule():
    _MODULE_FLAGS.enter_context(
        tpu_envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_SHARD_ADALN.override(False)
    )


def tearDownModule():
    _MODULE_FLAGS.close()


_HAS_LIBTPU = importlib.util.find_spec("libtpu") is not None


def _needs(available: bool, what: str):
    """Skip without ``what``, except in CI (SGLANG_IS_IN_CI): there the test
    runs, and a missing dependency fails it."""
    return unittest.skipUnless(available or is_in_ci(), f"needs {what}")


_BF16 = torch.bfloat16
# Text tokens of a 21-prompt benchmark set at 1344x768x124: its 20 measured
# prompts and its warmup (FL2VA tokenizer, no special tokens): 36-47 tokens,
# 9 distinct counts.
_SPEC_TEXT_TOKENS = {
    "prompt-01": 47,
    "prompt-02": 40,
    "prompt-03": 40,
    "prompt-04": 39,
    "prompt-05": 43,
    "prompt-06": 40,
    "prompt-07": 45,
    "prompt-08": 41,
    "prompt-09": 39,
    "prompt-10": 37,
    "prompt-11": 39,
    "prompt-12": 39,
    "prompt-13": 38,
    "prompt-14": 40,
    "prompt-15": 36,
    "prompt-16": 38,
    "prompt-17": 40,
    "prompt-18": 40,
    "prompt-19": 39,
    "prompt-20": 38,
    "warmup": 39,
}
# 1344x768, 124 frames at 24 fps: 37 latent frames of 48x84, 207 audio frames.
_SPEC_SHAPE = dict(latent_t=37, latent_h=48, latent_w=84, audio_t=207)
# The static-structure option's row counts: (devices, rows a device,
# SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS), of op.structured_rows.
_STRUCTURED = (
    (16, 2432, 2432),
    (8, 4992, None),
    (8, 4864, 4864),
    (4, 9600, None),
    (2, 19456, None),
    (2, 19200, 19200),
)
# The kernel levers every served configuration sets, and the four newest.
_COMMON_LEVERS = frozenset(
    {
        "lean_cut",
        "split_items",
        "modulate_pieces",
        "uniform_adaln",
        "zero_ahead",
        "mask_scores",
    }
)
_NEWEST_LEVERS = frozenset({"sum_vouch", "cast_first", "step_tables", "slab_modulate"})
# The served configurations, 4, 2 and 1 chips (8, 4 and 2 devices), each as
# first served and with the newest options: (devices,
# SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS, the kernel lever flags,
# SGLANG_TPU_OPT_H3_MEGAKERNEL_TILING). Each also sets STATIC_STRUCTURE,
# VOUCH and SHARD_ADALN.
_SERVED = {
    "4 chips": (8, 4864, _COMMON_LEVERS | {"wide_kv", "epilogue_chunks"}, ""),
    "4 chips, newest": (
        8,
        4864,
        _COMMON_LEVERS | _NEWEST_LEVERS | {"epilogue_chunks"},
        "block_q=4864+block_kv_compute=1024+block_kv_compute_online=512",
    ),
    "2 chips": (
        4,
        None,
        _COMMON_LEVERS | {"wide_kv_online", "prefetch_down"},
        "block_q=3840+split_q_tiles=1",
    ),
    "2 chips, newest": (
        4,
        None,
        _COMMON_LEVERS | _NEWEST_LEVERS | {"wide_kv_online", "prefetch_down"},
        "block_q=3840+split_q_tiles=1+epilogue_rows=160",
    ),
    "1 chip": (
        2,
        19200,
        _COMMON_LEVERS | {"wide_kv_online"},
        "key_tile=0+block_q=3840",
    ),
    "1 chip, newest": (
        2,
        19200,
        _COMMON_LEVERS | _NEWEST_LEVERS | {"wide_kv_online"},
        "key_tile=0+block_q=3840+epilogue_rows=160",
    ),
}


def _init_parallel():
    if not model_parallel_is_initialized():
        ensure_distributed_env_defaults()
        maybe_init_distributed_environment_and_model_parallel(tp_size=1, sp_size=1)


def _arch(heads: int = 2) -> MiniMaxH3DiTArchConfig:
    hidden = 256
    return MiniMaxH3DiTArchConfig(
        num_layers=2,
        token_refiner_num_layers=1,
        hidden_size=hidden,
        num_attention_heads=heads,
        attention_head_dim=128,
        ffn_hidden_size=512,
        text_dim=64,
        time_embed_hidden_size=64,
        time_embed_dim=64,
        adaln_out_features=18 * hidden,
        final_adaln_out_features=2 * hidden,
    )


def _randomize_block(block, arch, norm_scale: float = 1.0) -> None:
    """Projections ``1/sqrt(fan_in)``, AdaLN params O(0.1-1), q/k/v and
    gate/up at distinct scales and norm weights varying by dim, so a block
    changes its input by O(1) and a swap or a lane mixup shows."""
    for name, param in block.named_parameters():
        if name in ("attn.q_norm.weight", "attn.k_norm.weight"):
            param.data.uniform_(0.5 * norm_scale, 1.5 * norm_scale)
        elif name.startswith("norm"):
            param.data.uniform_(0.5, 1.5)
        elif name == "adaln_proj.linear.weight":
            param.data.normal_(0, 0.08)
        elif name == "adaln_proj.linear.bias":
            param.data.normal_(0, 0.3)
        elif param.dim() == 2:
            param.data.normal_(0, param.shape[1] ** -0.5)
        else:
            param.data.normal_(0, 0.1)
    heads, dim = arch.num_attention_heads, arch.attention_head_dim
    qkv = block.attn.qkv_proj.weight.data.view(3, heads, dim, -1)
    qkv[1] *= 1.3
    qkv[2] *= 0.7
    block.mlp.fc1.weight.data[: arch.ffn_hidden_size] *= 1.5


def _blocks(arch, layers: int, norm_scales=None, seed: int = 0):
    """Random sglang blocks; ``norm_scales[i]`` scales block i's q/k norms."""
    _init_parallel()
    torch.manual_seed(seed)
    blocks = []
    for index in range(layers):
        block = dit.MiniMaxH3DiTBlock(arch, None, prefix=f"blocks.{index}")
        block.requires_grad_(False)
        scale = 1.0 if norm_scales is None else norm_scales[index]
        _randomize_block(block, arch, scale)
        blocks.append(block)
    return blocks


def _request(arch, tokens: int, used: int, timesteps: int = 2, seed: int = 1):
    """One forward's block inputs, as served (bf16 AdaLN input and RoPE
    cache) and unrounded (``*_fp32``, for the fp32 floor)."""
    generator = torch.Generator().manual_seed(seed)
    rows = timesteps * MINIMAX_H3_ADALN_MODALITY_NUM
    freqs = torch.rand(tokens, arch.rope_inv_freq_len * 6, generator=generator) * 30
    adaln_input = torch.nn.functional.silu(
        torch.randn(timesteps, arch.time_embed_dim, generator=generator)
    )
    return {
        "x": torch.randn(tokens, arch.hidden_size, generator=generator).to(_BF16),
        "adaln_input": adaln_input.to(_BF16),
        "adaln_input_fp32": adaln_input,
        "combined": torch.randint(0, rows, (tokens,), generator=generator),
        "cos_sin_cache": dit._rope_cos_sin_cache(freqs, dtype=_BF16),
        "cos_sin_cache_fp32": dit._rope_cos_sin_cache(freqs, dtype=torch.float32),
        "cu_seqlens": torch.tensor([0, used, tokens], dtype=torch.int32),
    }


def _clone_block(block, arch, dtype=None):
    """A fresh copy of an sglang block (blocks hold process groups, which
    ``copy.deepcopy`` cannot copy)."""
    prefix = block.attn.prefix.rsplit(".attn", 1)[0]
    clone = dit.MiniMaxH3DiTBlock(arch, None, prefix=prefix).requires_grad_(False)
    clone.load_state_dict(block.state_dict())
    clone.attn._set_attention_backend(SDPABackend)
    return clone if dtype is None else clone.to(dtype)


def _eager_stack(blocks, request, arch, *, fp32: bool) -> torch.Tensor:
    """sglang's blocks run eagerly on one rank with SDPA attention: as served
    (bf16), or with every bf16 cast of H3's code and every weight in fp32
    (``_BF16_DTYPE`` patched, the blocks cast: the rounding floor's truth)."""
    tokens = request["x"].shape[0]
    used = int(request["cu_seqlens"][1])
    suffix = "_fp32" if fp32 else ""
    kwargs = dict(
        adaln_input=request["adaln_input" + suffix],
        combined_indices=request["combined"],
        rope_cache=(request["cos_sin_cache" + suffix], torch.arange(tokens)),
        cu_seqlens=request["cu_seqlens"],
        cu_seqlens_host=(0, used, tokens),
        max_seqlen=used,
    )
    x = request["x"].float() if fp32 else request["x"].clone()
    with contextlib.ExitStack() as stack, torch.no_grad():
        if fp32:
            stack.enter_context(patch.object(dit, "_BF16_DTYPE", torch.float32))
        for block in blocks:
            if fp32:
                block = _clone_block(block, arch, torch.float32)
            for module in block.modules():
                if isinstance(module, dit.MiniMaxH3Attention):
                    module._set_attention_backend(SDPABackend)
            x = block(x, **kwargs)
            del block
    return x.float()


def _rel(got: np.ndarray, want: np.ndarray) -> float:
    return float(np.linalg.norm(got - want) / np.linalg.norm(want))


def _kernel_config(arch, layers: int):
    """``pack.config_from_arch`` without JAX (a stand-in ``Config``)."""
    if _HAS_JAX:
        return pack.config_from_arch(arch, layers)
    return SimpleNamespace(
        hidden=arch.hidden_size,
        heads=arch.num_attention_heads,
        head_dim=arch.attention_head_dim,
        ffn=arch.ffn_hidden_size,
        layers=layers,
        rope_dims=6 * arch.rope_inv_freq_len,
        width=arch.num_attention_heads * arch.attention_head_dim,
    )


@contextlib.contextmanager
def _padding_restored():
    """The packed builders' padding hook applied, and the padding restored
    after a test."""
    with _hooked():
        yield


def _spec_layout(text_len: int):
    return packed_sequence.minimax_h3_packed_sequence(
        text_len=text_len, include_keyframe_cond=False, **_SPEC_SHAPE
    )


class TestMegakernelPadding(CustomTestCase):
    """The padding seam: the kernel's row count for every packed builder."""

    @_needs(_HAS_JAX, "JAX (tiling.padded_rows)")
    def test_1344x768x124_rows_a_device(self):
        # All 21 prompts (37,746-37,757 live rows) share one padded row
        # count per device count: the kernel's padded_rows rule (8: 4,992 a device,
        # not 512-alignment's 4,736 = 37 x 128, whose query tiles would be
        # 128 rows), or the override when a request fits it.
        config = pack.config_from_arch(MiniMaxH3DiTArchConfig(), 50)
        default = {text: _spec_layout(text) for text in (36, 47)}
        for devices, rows, override in (
            (8, 4992, None),
            (4, 9600, None),
            (2, 18944, None),
            (2, 19456, 19456),
            (8, 4864, 4864),
        ):
            with (
                _padding_restored(),
                tpu_envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS.override(override),
            ):
                hook._use_kernel_padding(devices, config, hook.read_options())
                layouts = {
                    name: _spec_layout(text) for name, text in _SPEC_TEXT_TOKENS.items()
                }
            for name, packed in layouts.items():
                used = 37_296 + 414 + _SPEC_TEXT_TOKENS[name]
                self.assertEqual(packed["seq_len"], rows * devices, (devices, name))
                self.assertEqual(
                    packed["cu_seqlens"].tolist(), [0, used, rows * devices]
                )
                self.assertTrue((packed["img_position_ids"][used:] == 0).all())
                self.assertTrue((packed["token_tags"][used:] == -1).all())
            for text, ref in default.items():
                packed = layouts["prompt-15" if text == 36 else "prompt-01"]
                used = int(ref["cu_seqlens"][1])
                torch.testing.assert_close(
                    packed["img_position_ids"][:used], ref["img_position_ids"][:used]
                )
                torch.testing.assert_close(
                    packed["token_tags"][:used], ref["token_tags"][:used]
                )
        # A request the override cannot hold pads by the rule instead, with
        # one warning for every such request.
        with (
            _padding_restored(),
            patch.object(hook, "_UNFIT_ROWS", set()),
            tpu_envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS.override(4096),
            self.assertLogs(hook.logger, logging.WARNING) as logs,
        ):
            hook._use_kernel_padding(8, config, hook.read_options())
            self.assertEqual(_spec_layout(40)["seq_len"], 4992 * 8)
            self.assertEqual(_spec_layout(41)["seq_len"], 4992 * 8)
        self.assertEqual(len(logs.output), 1)

    @_needs(_HAS_JAX, "JAX (tiling.padded_rows)")
    def test_static_structure_option_rows_a_device(self):
        # The option pads every benchmark prompt to 19,456 rows a device at 2
        # devices (padded_rows: 18,944); the other device counts keep
        # padded_rows' or the override's rows. A 2-device request padded_rows
        # gives other rows keeps them.
        for devices, rows, override in _STRUCTURED:
            config = pack.config_from_arch(MiniMaxH3DiTArchConfig(), 50, devices)
            with (
                _padding_restored(),
                tpu_envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_STATIC_STRUCTURE.override(True),
                tpu_envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS.override(override),
            ):
                hook._use_kernel_padding(devices, config, hook.read_options())
                padded = {
                    _spec_layout(text)["seq_len"] for text in _SPEC_TEXT_TOKENS.values()
                }
                self.assertEqual(padded, {rows * devices}, (devices, override))
                if devices == 2:
                    # 38,000 live rows: padded_rows gives 19,200 a device.
                    self.assertEqual(
                        packed_sequence.minimax_h3_padded_seq_len(38_000), 38_400
                    )

    @_needs(_HAS_JAX, "JAX (tiling.padded_rows)")
    def test_comfyui_layout_pads_to_the_kernel_rows(self):
        config = pack.config_from_arch(MiniMaxH3DiTArchConfig(), 50)
        empty = torch.zeros(0, dtype=torch.long)
        layout = {
            "seq_len": 37_749,
            "position_ids": torch.ones(37_749, 3),
            "segments": [(0, 37_749, "text")],
            "signature": (37_749, 1, 2, 2, 0),
            "img_pos": empty,
            "img_update": empty.bool(),
            "audio_pos": empty,
            "audio_update": empty.bool(),
        }
        with _padding_restored():
            hook._use_kernel_padding(8, config, hook.Options())
            packed = comfyui_step.comfyui_layout_to_packed(layout)
        self.assertEqual(packed["cu_seqlens"].tolist(), [0, 37_749, 39_936])

    def test_padding_unchanged_unless_packed(self):
        # Off or refused, the builders keep their own padding.
        with _padding_restored():
            model = _bare_model()
            with patch.object(hook, "_ranks_agree", lambda reason: reason):
                self.assertFalse(hook.enable(model))
            self.assertIsNone(hook._kernel_padding)
            self.assertEqual(_packed_t2va(60)["seq_len"], 128)


def _bare_model(cls=dit.MiniMaxH3DiTModel, packed: bool = False):
    """A DiT without its constructor or blocks: a 2-head arch and sglang's
    groups (TP 1, Ulysses 1), which a refusal reads (hook._unsplit_heads)."""
    _init_parallel()
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.arch = _arch()
    model.blocks = torch.nn.ModuleList()
    model.adaln_cache = None
    model.adaln_t_table = None
    model._adaln_precomputed = False
    if packed:
        model.__dict__[hook._STATE] = SimpleNamespace(
            calls=0, begin_request=lambda request_id: None, end_request=lambda: None
        )
    return model


def _packed_t2va(text_len: int):
    return packed_sequence.minimax_h3_packed_sequence(
        text_len=text_len,
        latent_t=3,
        latent_h=8,
        latent_w=8,
        audio_t=10,
        include_keyframe_cond=False,
    )


class TestMegakernelInputs(CustomTestCase):
    def test_rope_tables_reproduce_sglang_rope(self):
        # sglang's per-op eager RoPE (bf16, rounding each op, as the CUDA
        # kernels do) equals the kernel's whole-head rotation over these
        # tables, rounding where it rounds. The RotaryEmbedding path computes
        # in fp32 and rounds once: three roundings of terms bounded by the
        # head's largest input put the two within 3 bf16 eps of it.
        arch = _arch(heads=2)
        request = _request(arch, 64, 64)
        cos, sin = pack.rope_tables(request["cos_sin_cache"], 128)
        self.assertEqual((cos.shape, cos.dtype), ((64, 128), _BF16))
        self.assertTrue((cos[:, 96:] == 1).all() and (sin[:, 96:] == 0).all())
        q = torch.randn(64, 2, 128).to(_BF16)
        k = torch.randn(64, 2, 128).to(_BF16)
        once_q, once_k = dit._apply_rope_qk(
            q.clone(),
            k.clone(),
            request["cos_sin_cache"],
            torch.arange(64),
            rotary_emb=_blocks(arch, 1)[0].attn.rotary_emb,
        )
        for x, once in ((q, once_q), (k, once_k)):
            got = _kernel_rope(x, cos, sin, 96)
            want = dit._apply_rope(x, request["cos_sin_cache"])
            torch.testing.assert_close(got, want, rtol=0, atol=0)
            bound = 3 * torch.finfo(_BF16).eps * x.float().abs().amax(-1, True)
            self.assertTrue(((got.float() - once.float()).abs() <= bound).all())

    def test_onehot_selects_sglang_rows(self):
        combined = torch.tensor([0, 5, 3, 3, 1])
        table = torch.randn(16, 32).to(_BF16)
        onehot = pack.table_onehot(combined)
        self.assertEqual((onehot.shape, onehot.dtype), ((5, 128), _BF16))
        got = onehot[:, :16].float() @ table.float()
        torch.testing.assert_close(got.to(_BF16), table[combined], rtol=0, atol=0)

    def test_adaln_tables_hold_each_blocks_params(self):
        arch = _arch(heads=2)
        blocks = _blocks(arch, 2)
        adaln_input = torch.randn(3, arch.time_embed_dim).to(_BF16)
        with torch.no_grad():
            tables = pack.adaln_tables([b.adaln_proj for b in blocks], adaln_input)
            self.assertEqual(tables.shape, (2, 6, 16, arch.hidden_size))
            for layer, block in enumerate(blocks):
                for k, param in enumerate(block.adaln_proj(adaln_input)):
                    torch.testing.assert_close(
                        tables[layer, k, :9], param, rtol=0, atol=0
                    )
            self.assertFalse(tables[:, :, 9:].any())
            # Each call projects its own input: no table survives a call.
            other = pack.adaln_tables([b.adaln_proj for b in blocks], adaln_input * 2)
            self.assertFalse(torch.equal(other, tables))
            with self.assertRaisesRegex(ValueError, "AdaLN rows"):
                pack.adaln_tables(
                    [b.adaln_proj for b in blocks], adaln_input.repeat(15, 1)
                )

    def test_operands_read_the_live_length_on_device(self):
        arch = _arch(heads=2)
        blocks = _blocks(arch, 1)
        request = _request(arch, 128, 77)
        stack = hook.H3MegakernelStack(
            _bare_model(),
            [b.adaln_proj for b in blocks],
            {name: torch.zeros(1) for name in layout.WEIGHT_ORDER},
            None,
            _kernel_config(arch, 1),
            devices=1,
            options=hook.Options(),
        )
        with torch.no_grad():
            *_, used = stack.operands(
                request["adaln_input"],
                request["combined"],
                request["cos_sin_cache"],
                request["cu_seqlens"],
            )
        self.assertEqual((used.tolist(), used.dtype), ([77], torch.int32))
        self.assertEqual(used.device, request["cu_seqlens"].device)


def _kernel_rope(x, cos, sin, rope_dims):
    """The kernel's whole-head rotate-half: ``x cos + rotate(x) sin`` with
    ``rotate(x) = (-x2, x1, 0)``, each product rounded to bf16 as sglang's
    eager path rounds."""
    half = rope_dims // 2
    lane = torch.arange(x.shape[-1])
    rotated = torch.where(
        lane < half,
        -torch.roll(x, -half, -1),
        torch.where(lane < 2 * half, torch.roll(x, half, -1), 0),
    )
    return (x * cos[:, None]).to(_BF16) + (rotated * sin[:, None]).to(_BF16)


@contextlib.contextmanager
def _hook_targets_restored():
    """Every hook target, the registry and the padding restored after."""
    cls = dit.MiniMaxH3DiTModel
    names = (
        "post_load_weights",
        "validate_weight_update_source",
        "validate_lora_layers",
    )
    with (
        patch.multiple(cls, **{name: getattr(cls, name) for name in names}),
        # The staticmethod itself (getattr gives the bare function).
        patch.object(
            cls, "_validate_ulysses_heads", cls.__dict__["_validate_ulysses_heads"]
        ),
        patch.object(
            MiniMaxH3DenoisingStage,
            "_run_full_loop",
            MiniMaxH3DenoisingStage._run_full_loop,
        ),
        patch.object(
            MiniMaxH3DenoisingStage,
            "_run_image_loop",
            MiniMaxH3DenoisingStage._run_image_loop,
        ),
        patch.object(
            DenoisingStage,
            "_maybe_enable_cache_dit",
            DenoisingStage._maybe_enable_cache_dit,
        ),
        patch.object(
            LoRAPipeline,
            "_reject_lora_on_packed_weights",
            LoRAPipeline._reject_lora_on_packed_weights,
        ),
        patch.object(
            packed_sequence,
            "minimax_h3_padded_seq_len",
            packed_sequence.minimax_h3_padded_seq_len,
        ),
        patch.object(hook, "_kernel_padding", None),
        patch.object(HookRegistry, "_hooks", defaultdict(list)),
        patch.object(HookRegistry, "_patched", set()),
    ):
        yield


@contextlib.contextmanager
def _hooked(run_full_loop=None, run_image_loop=None):
    """The hooks as the plugin entry point registers them and the HookRegistry
    applies them, every target, the registry and the padding restored after;
    ``run_full_loop`` and ``run_image_loop`` stand in for the stage's video
    and image denoise loops."""
    with contextlib.ExitStack() as stack:
        stack.enter_context(_hook_targets_restored())
        for name, loop in (
            ("_run_full_loop", run_full_loop),
            ("_run_image_loop", run_image_loop),
        ):
            if loop is not None:
                stack.enter_context(patch.object(MiniMaxH3DenoisingStage, name, loop))
        with tpu_envs.SGLANG_TPU_ENABLE_H3_MEGAKERNEL.override(True):
            hooks.register()
        HookRegistry.apply_hooks()
        hooks.require_h3_megakernel_hooks()
        yield dit.MiniMaxH3DiTModel


def _tiny_model(arch=None, device=None):
    """A two-block H3 DiT with random weights and SDPA attention."""
    _init_parallel()
    torch.manual_seed(0)
    arch = arch or _arch(heads=2)
    with torch.device(device or "cpu"):
        model = dit.MiniMaxH3DiTModel(
            config=MiniMaxH3DiTConfig(arch_config=arch), hf_config={}, quant_config=None
        )
    if device is None:
        model.requires_grad_(False)
        for param in model.parameters():
            param.data.normal_(0, 0.02)
        half = arch.rope_inv_freq_len
        model.rope.inv_freq.copy_(
            10000.0 ** (-torch.arange(0, 2 * half, 2, dtype=torch.float32) / (2 * half))
        )
        for block in model.blocks:
            _randomize_block(block, arch)
        for module in model.modules():
            if isinstance(module, dit.MiniMaxH3Attention):
                module._set_attention_backend(SDPABackend)
        model._resolved_attention_backend = AttentionBackendEnum.TORCH_SDPA
    return model


def _forward_kwargs(arch, text_len: int = 52):
    """A t2va forward's DiT kwargs: 228 live rows (text 52, audio 48, video
    128) in 256 packed rows, a multiple of 128 for the stack on one rank."""
    packed = packed_sequence.minimax_h3_packed_sequence(
        text_len=text_len,
        latent_t=2,
        latent_h=16,
        latent_w=16,
        audio_t=24,
        include_keyframe_cond=False,
    )
    seq_len = packed["seq_len"]
    assert seq_len % 128 == 0, seq_len
    generator = torch.Generator().manual_seed(3)
    return MiniMaxH3DenoiseBranch(
        packed=packed,
        text_embeddings=torch.randn(text_len, arch.text_dim, generator=generator).to(
            _BF16
        ),
        token_tags=packed["token_tags"],
        device=torch.device("cpu"),
    ).forward_kwargs(
        video_rows=torch.randn(
            packed["img_pos"].numel(), MINIMAX_H3_VIDEO_ROW_WIDTH, generator=generator
        ),
        audio_rows=torch.randn(
            packed["audio_pos"].numel(), MINIMAX_H3_AUDIO_ROW_WIDTH, generator=generator
        ),
        step_timesteps=(
            torch.tensor([0.25, 0.5]),
            torch.zeros(seq_len).long(),
            None,
        ),
    )


# sglang's process-wide server arguments, which get_global_server_args reads.
_GLOBAL_SERVER_ARGS = (
    "sglang.multimodal_gen.runtime.server_args.server_args._global_server_args"
)


class _Platform:
    def __init__(self, tpu: bool):
        self.tpu = tpu

    def is_tpu(self):
        return self.tpu


def _server_args(**overrides):
    values = dict(
        minimax_h3_adaln_cache_path=None,
        minimax_h3_adaln_online=False,
        use_fsdp_inference=False,
        dit_cpu_offload=False,
        dit_layerwise_offload=False,
        enable_torch_compile=False,
        lora_path=None,
        comfyui_mode=False,
    )
    resident = overrides.pop("resident", True)
    subblock = overrides.pop("subblock", False)
    backend = overrides.pop("backend", None)
    values.update(overrides)
    return SimpleNamespace(
        residency_mode=lambda name: "resident" if resident else "offload",
        pipeline_config=SimpleNamespace(
            uses_subblock_attention=lambda server_args: subblock,
            resolve_transformer_attention_backend=lambda server_args: backend,
        ),
        **values,
    )


@contextlib.contextmanager
def _support(
    tpu=True,
    kind="TPU7x",
    ulysses=(2, 0),
    world=(2, 0),
    ring=1,
    tp=1,
    server_args=None,
    cache_dit=False,
):
    """``unsupported_reason``'s view of the world, patched; the server
    arguments through sglang's own global (get_global_server_args)."""
    state = "sglang.multimodal_gen.runtime.distributed.parallel_state"
    with (
        patch(
            "sglang.multimodal_gen.runtime.platforms.current_platform", _Platform(tpu)
        ),
        patch(f"{state}.get_ulysses_ctx", return_value=ulysses),
        patch(f"{state}.get_ring_ctx", return_value=(ring, 0)),
        patch(f"{state}.get_tp_world_size", return_value=tp),
        patch(f"{state}.get_world_size", return_value=world[0]),
        patch(f"{state}.get_world_rank", return_value=world[1]),
        patch("sglang.multimodal_gen.envs.SGLANG_CACHE_DIT_ENABLED", cache_dit),
        patch(_GLOBAL_SERVER_ARGS, server_args or _server_args()),
        patch.object(hook, "_tpu_device_kind", return_value=kind),
    ):
        yield


@contextlib.contextmanager
def _flags(
    levers=frozenset(),
    tiling="",
    *,
    vouch=False,
    rows=None,
    shard=False,
    structured=True,
):
    """The megakernel options: the static structure, exactly ``levers`` (the
    default ones through ``hook.DEFAULT_LEVERS``, the others by their flags),
    the tiling bounds, vouching, rows a device and sharded AdaLN projections."""
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

    assert set(levers) <= op.LEVERS, levers
    values = {
        "STATIC_STRUCTURE": structured,
        "TILING": tiling or None,
        "VOUCH": vouch,
        "ROWS": rows,
        "SHARD_ADALN": shard,
        **{lever.upper(): lever in levers for lever in hook._LEVER_FLAGS},
    }
    with contextlib.ExitStack() as stack:
        for name, value in values.items():
            flag = getattr(tpu_envs, f"SGLANG_TPU_OPT_H3_MEGAKERNEL_{name}")
            stack.enter_context(flag.override(value))
        stack.enter_context(
            patch.object(
                hook, "DEFAULT_LEVERS", frozenset(levers) - set(hook._LEVER_FLAGS)
            )
        )
        yield


def _served_options(name: str):
    """The options a served configuration's flags give (hook.read_options)."""
    _, rows, levers, tiling = _SERVED[name]
    with _flags(levers, tiling, vouch=True, rows=rows, shard=True):
        return hook.read_options()


class TestMegakernelRefusals(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        # A meta-device model passes the "on device" check without memory.
        cls.model = _tiny_model(device="meta")

    @_needs(_HAS_JAX, "JAX (tiling.fit)")
    def test_supported_layout_passes_and_unsplit_heads_pad_up_to_max_heads(self):
        with _support():
            self.assertIsNone(hook.unsupported_reason(self.model, hook.Options()))
        # Heads Ulysses cannot split run padded (2 heads here: 4 at Ulysses
        # 4), up to the kernel's 64: padded to the limit they pass (H3's 56
        # pad to 64 at Ulysses 16), past it they do not.
        with _support(ulysses=(4, 0), world=(4, 0)):
            self.assertIsNone(hook.unsupported_reason(self.model, hook.Options()))
            with patch.object(hook, "MAX_HEADS", 4):
                self.assertIsNone(hook.unsupported_reason(self.model, hook.Options()))
            with patch.object(hook, "MAX_HEADS", 2):
                self.assertIn(
                    "2 heads pad to 4 at Ulysses 4, over the kernel's 2",
                    hook.unsupported_reason(self.model, hook.Options()),
                )

    def test_unsplit_heads_pass_the_dit_check_only_for_the_kernel(self):
        # allow_padded_heads (AROUND the DiT's head check): H3's 56 heads at
        # Ulysses 16 and TP 1 pass; heads that split, TP > 1 or more than
        # the kernel's 64 padded heads reach sglang's own check.
        calls = []

        def validate(**kwargs):
            calls.append(kwargs)

        allowed = dict(num_heads=56, tp_size=1, ulysses_size=16)
        self.assertIsNone(hook.allow_padded_heads(validate, **allowed))
        self.assertEqual(calls, [])
        for kwargs in (
            dict(num_heads=56, tp_size=1, ulysses_size=8),
            dict(num_heads=56, tp_size=2, ulysses_size=16),
            dict(num_heads=65, tp_size=1, ulysses_size=2),
        ):
            hook.allow_padded_heads(validate, **kwargs)
        self.assertEqual(len(calls), 3)

    def test_the_hooked_dit_builds_where_ulysses_cannot_split_its_heads(self):
        # 2 heads at Ulysses 4: through the applied hooks the DiT's own init
        # check passes (the kernel will pad them to 4).
        with _hooked(), patch.object(dit, "get_ulysses_ctx", return_value=(4, 0)):
            model = _tiny_model(device="meta")
        self.assertEqual(len(model.blocks), 2)
        # The hooks undone, the DiT's own check refuses the layout again.
        with (
            patch.object(dit, "get_ulysses_ctx", return_value=(4, 0)),
            self.assertRaisesRegex(ValueError, "must be divisible by Ulysses size 4"),
        ):
            _tiny_model(device="meta")

    def test_a_refused_kernel_raises_when_the_heads_need_it(self):
        # The DiT built past its head check (allow_padded_heads: TP 1, heads
        # the Ulysses degree does not split): its torch blocks cannot run, so
        # a refusal raises instead of keeping them. Heads the Ulysses degree
        # splits keep the blocks whatever the world (56 at Ulysses 8 of 16
        # ranks, ring 2), and so does TP 2 (sglang's own check ran).
        state = "sglang.multimodal_gen.runtime.distributed.parallel_state"
        model = _bare_model()
        for heads, ulysses, world, tp, raises in (
            (2, 4, 4, 1, True),
            (2, 2, 2, 1, False),
            (56, 16, 16, 1, True),
            (56, 8, 16, 1, False),
            (56, 16, 16, 2, False),
        ):
            model.arch = _arch(heads=heads)
            model.__dict__.pop(hook._STATE, None)
            with (
                self.subTest(heads=heads, ulysses=ulysses, world=world, tp=tp),
                patch.object(hook, "unsupported_reason", return_value="--lora"),
                patch.object(hook, "_ranks_agree", lambda why: why),
                patch.object(hook, "_world_size", return_value=world),
                patch(f"{state}.get_ulysses_ctx", return_value=(ulysses, 0)),
                patch(f"{state}.get_tp_world_size", return_value=tp),
            ):
                if raises:
                    with self.assertRaisesRegex(
                        RuntimeError,
                        f"{heads} heads do not split over Ulysses degree {ulysses}",
                    ):
                        hook.enable(model)
                else:
                    self.assertFalse(hook.enable(model))

    def test_each_refusal(self):
        from sglang.multimodal_gen.runtime.layers.linear import UnquantizedLinearMethod

        model = self.model
        block = model.blocks[1]
        cases = [
            ("not a TPU platform", dict(tpu=False), None),
            ("built for TPU7x, not TPU v6 lite", dict(kind="TPU v6 lite"), None),
            ("ring degree 1 and TP 1", dict(ring=2), None),
            ("ring degree 1 and TP 1", dict(tp=2), None),
            ("Ulysses over the whole world", dict(ulysses=(1, 0), world=(1, 0)), None),
            ("Ulysses over the whole world", dict(ulysses=(2, 0), world=(4, 0)), None),
            ("Ulysses rank differs", dict(ulysses=(2, 1), world=(2, 0)), None),
            (
                "AdaLN cache (--minimax-h3",
                dict(server_args=_server_args(minimax_h3_adaln_online=True)),
                None,
            ),
            (
                "AdaLN cache (--minimax-h3",
                dict(server_args=_server_args(minimax_h3_adaln_cache_path="/x")),
                None,
            ),
            (
                "--use-fsdp-inference",
                dict(server_args=_server_args(use_fsdp_inference=True)),
                None,
            ),
            (
                "--dit-cpu-offload",
                dict(server_args=_server_args(dit_cpu_offload=True)),
                None,
            ),
            (
                "--dit-layerwise-offload",
                dict(server_args=_server_args(dit_layerwise_offload=True)),
                None,
            ),
            (
                "--enable-torch-compile",
                dict(server_args=_server_args(enable_torch_compile=True)),
                None,
            ),
            ("LoRA", dict(server_args=_server_args(lora_path="/lora")), None),
            (
                "--comfyui-mode",
                dict(server_args=_server_args(comfyui_mode=True)),
                None,
            ),
            ("not resident", dict(server_args=_server_args(resident=False)), None),
            ("sub-block sparse", dict(server_args=_server_args(subblock=True)), None),
            (
                "sparse attention backend video_sparse_attn_h3",
                dict(
                    server_args=_server_args(
                        backend=AttentionBackendEnum.VIDEO_SPARSE_ATTN_H3
                    )
                ),
                None,
            ),
            ("Cache-DiT", dict(cache_dit=True), None),
            ("AdaLN cache or curve AdaLN", {}, (model, "adaln_cache", object())),
            ("unsupported block", {}, (model.blocks, "1", torch.nn.Identity())),
            (
                "hybrid or sparse",
                {},
                (block.attn, "to_gate_compress", torch.nn.Identity()),
            ),
            (
                "not plain bf16 device tensors",
                {},
                (block.mlp.fc2, "quant_method", MagicMock(spec=object)),
            ),
            (
                "not plain bf16 device tensors",
                {},
                (
                    block.adaln_proj,
                    "linear",
                    torch.nn.Linear(4, 4, dtype=torch.float32),
                ),
            ),
        ]
        for want, support, swap in cases:
            with self.subTest(want=want, support=support, swap=swap and swap[1]):
                with contextlib.ExitStack() as stack:
                    stack.enter_context(_support(**support))
                    if swap is not None:
                        owner, name, value = swap
                        if isinstance(owner, torch.nn.ModuleList):
                            original = owner[int(name)]
                            owner[int(name)] = value
                            stack.callback(owner.__setitem__, int(name), original)
                        else:
                            stack.enter_context(patch.object(owner, name, value))
                    reason = hook.unsupported_reason(model, hook.Options())
                self.assertIsNotNone(reason)
                self.assertIn(want, reason)
        self.assertIsInstance(block.mlp.fc2.quant_method, UnquantizedLinearMethod)

    @_needs(_HAS_JAX, "JAX (tiling.fit)")
    def test_rows_override_must_tile(self):
        with tpu_envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS.override(4000):
            options = hook.read_options()
        with _support():
            self.assertIn(
                "SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS=4000",
                hook.unsupported_reason(self.model, options),
            )
            self.assertIsNone(
                hook.unsupported_reason(self.model, hook.Options(rows=(4096,)))
            )

    @_needs(_HAS_JAX, "JAX (op.parse_tiling)")
    def test_options_must_parse(self):
        # Tiling bounds and levers are read with the static-structure option
        # only, once; bounds that do not parse or levers no call takes raise,
        # which enable counts as this rank's refusal.
        knob = tpu_envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_TILING
        structured = tpu_envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_STATIC_STRUCTURE
        with structured.override(True), knob.override("block_q=x"):
            with self.assertRaisesRegex(ValueError, "tiling bound 'block_q=x'"):
                hook.read_options()
        with knob.override("block_q=x"):
            self.assertEqual(hook.read_options().tiling_overrides, ())
        with structured.override(True), knob.override("block_q=4096"):
            self.assertEqual(hook.read_options().tiling_overrides, (("block_q", 4096),))
        with (
            structured.override(True),
            tpu_envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_WIDE_KV.override(True),
            tpu_envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_WIDE_KV_ONLINE.override(True),
            self.assertRaisesRegex(ValueError, "exclusive"),
        ):
            hook.read_options()
        model = _bare_model()
        votes = []
        with (
            structured.override(True),
            knob.override("block_q=x"),
            patch.object(hook, "_ranks_agree", lambda why: votes.append(why) or why),
        ):
            self.assertFalse(hook.enable(model))
        self.assertIn("reading the options: ValueError", votes[0])
        self.assertFalse(hook.is_packed(model))

    @_needs(_HAS_JAX, "JAX (op.effective_levers)")
    def test_options_drop_levers_that_change_nothing(self):
        # sum_vouch without the vouched op and slab_modulate without
        # uniform_adaln change nothing: the options (and so the op, its name
        # and the logs) leave them out.
        with _flags({"sum_vouch", "slab_modulate", "lean_cut"}):
            self.assertEqual(hook.read_options().levers, {"lean_cut"})
        both = {"lean_cut", "sum_vouch", "slab_modulate", "uniform_adaln"}
        with _flags(both, vouch=True):
            self.assertEqual(hook.read_options().levers, both)

    @_needs(_HAS_JAX, "JAX (op.LEVERS)")
    def test_structured_options_take_every_lever_that_keeps_the_bits(self):
        # Every kernel lever is a default (it keeps the bits) or one of the
        # three flags: the key grouping, which goes with the tiling, and
        # sum_vouch, which changes rounding. With the static structure alone,
        # the options take every default; the flags add theirs. AdaLN
        # sharding (bit for bit too) is on unless a flag turns it off.
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

        flagged = set(hook._LEVER_FLAGS)
        self.assertEqual(flagged, {"wide_kv", "wide_kv_online", "sum_vouch"})
        self.assertEqual(hook.DEFAULT_LEVERS | flagged, op.LEVERS)
        self.assertFalse(hook.DEFAULT_LEVERS & flagged)
        structured = tpu_envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_STATIC_STRUCTURE
        with structured.override(True):
            self.assertEqual(hook.read_options().levers, hook.DEFAULT_LEVERS)
            with (
                tpu_envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_WIDE_KV_ONLINE.override(True),
                tpu_envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_SUM_VOUCH.override(True),
                tpu_envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_VOUCH.override(True),
            ):
                self.assertEqual(
                    hook.read_options().levers,
                    hook.DEFAULT_LEVERS | {"wide_kv_online", "sum_vouch"},
                )
        # Without the static structure there are no structured calls.
        self.assertEqual(hook.read_options().levers, frozenset())
        shard = tpu_envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_SHARD_ADALN
        with patch.dict(os.environ):
            shard.clear()
            self.assertTrue(hook.read_options().shard_adaln)

    def test_refusal_or_failing_check_leaves_the_blocks(self):
        # A rank whose check raises still joins the vote, as a refusal.
        model = _bare_model()
        votes = []
        with (
            patch.object(hook, "unsupported_reason", side_effect=KeyError("attn")),
            patch.object(hook, "_ranks_agree", lambda why: votes.append(why) or why),
        ):
            self.assertFalse(hook.enable(model))
            self.assertFalse(hook.enable(model))  # decided once
        self.assertEqual(len(votes), 1)
        self.assertIn("KeyError", votes[0])
        self.assertFalse(hook.is_packed(model))

    def test_a_refusal_through_the_hooked_post_load_weights_keeps_the_blocks(self):
        # sglang's own server-argument lookup, through the hooked
        # post_load_weights: a refusing flag, or no server arguments at all
        # (the lookup raises: fail closed), leaves the blocks and the padding
        # and logs why.
        model = _tiny_model()
        blocks = list(model.blocks)
        cases = [
            ("--enable-torch-compile", _server_args(enable_torch_compile=True)),
            ("--dit-cpu-offload", _server_args(dit_cpu_offload=True)),
            (
                "the support check: ValueError: Global sgl_diffusion args is not set.",
                None,
            ),
        ]
        with (
            patch.object(dit.MiniMaxH3DiTModel, "post_load_weights", lambda self: None),
            _hooked(),
        ):
            for want, server_args in cases:
                model.__dict__.pop(hook._STATE, None)
                with (
                    self.subTest(want=want),
                    _support(),
                    patch(_GLOBAL_SERVER_ARGS, server_args),
                    self.assertLogs(hook.logger, logging.WARNING) as logs,
                ):
                    self.assertIsNone(model.post_load_weights())
                self.assertEqual(list(model.blocks), blocks)
                self.assertFalse(hook.is_packed(model))
                self.assertIsNone(hook._kernel_padding)
                self.assertEqual(_packed_t2va(60)["seq_len"], 128)
                self.assertIn(
                    f"MiniMax H3 megakernel off (rank 0: {want}); blocks run in torch.",
                    "\n".join(logs.output),
                )

    def test_request_refusals(self):
        # Step caching before the loop; Cache-DiT where it mounts
        # (TestMegakernelHook's Cache-DiT test).
        def batch(**fields):
            params = dict(enable_spectrum=False, enable_teacache=False)
            params.update(fields)
            return SimpleNamespace(sampling_params=SimpleNamespace(**params))

        self.assertIsNone(hook.request_refusal(batch()))
        self.assertIn("Spectrum", hook.request_refusal(batch(enable_spectrum=True)))
        self.assertIn("TeaCache", hook.request_refusal(batch(enable_teacache=True)))


def _fake_op(blocks, request, packed_reference, record):
    """An op that checks the operands it gets against sglang's own values and
    runs sglang's (unpacked copies of the) blocks on them."""

    def op(x, onehot, cos, sin, tables, used, *weights):
        record.append(x)
        adaln_input = request["adaln_input"]
        want_tables = pack.adaln_tables([b.adaln_proj for b in blocks], adaln_input)
        torch.testing.assert_close(tables, want_tables, rtol=0, atol=0)
        torch.testing.assert_close(
            onehot, pack.table_onehot(request["combined_indices"]), rtol=0, atol=0
        )
        want_cos, want_sin = pack.rope_tables(request["rope_cache"][0], 128)
        torch.testing.assert_close(cos, want_cos, rtol=0, atol=0)
        torch.testing.assert_close(sin, want_sin, rtol=0, atol=0)
        assert (
            used.tolist() == [int(request["cu_seqlens"][1])]
            and used.dtype == torch.int32
        )
        for name, weight in zip(layout.WEIGHT_ORDER, weights):
            torch.testing.assert_close(weight, packed_reference[name], rtol=0, atol=0)
        hidden = x.clone()
        for block in blocks:
            hidden = block(hidden, **{k: v for k, v in request.items()})
        return hidden

    return op


class TestMegakernelHook(CustomTestCase):
    def _enabled(self, model, op_factory, devices: int = 2):
        """``hook.enable`` as on a ``devices``-rank TPU world, with
        ``op_factory``'s op (called as ``_op_for`` is: config, devices,
        options)."""
        with (
            patch.object(hook, "unsupported_reason", return_value=None),
            patch.object(hook, "_ranks_agree", lambda reason: reason),
            patch.object(hook, "_world_size", return_value=devices),
            patch.object(hook, "_op_for", side_effect=op_factory),
            patch.object(
                hook,
                "_pack_on_every_rank",
                lambda blocks, config: pack.pack_blocks(
                    blocks, config, stage_on_host=True
                ),
            ),
            self.assertLogs(hook.logger, logging.INFO) as logs,
        ):
            self.assertTrue(hook.enable(model))
        return logs.output

    @_needs(_HAS_JAX, "JAX (reference.Config, tiling)")
    def test_enable_swaps_the_blocks_and_hands_the_op_sglangs_operands(self):
        arch = _arch(heads=2)
        model = _tiny_model(arch)
        kwargs = _forward_kwargs(arch)
        # sglang's own run: the rows entering block 0, its kwargs, the output.
        seen = {}

        def pre_hook(module, args, block_kwargs):
            seen["hidden"] = args[0].clone()
            seen["kwargs"] = dict(block_kwargs)

        handle = model.blocks[0].register_forward_pre_hook(pre_hook, with_kwargs=True)
        with torch.no_grad():
            want_video, want_audio = model(**kwargs)
        handle.remove()
        originals = [_clone_block(block, arch) for block in model.blocks]
        adaln = [block.adaln_proj for block in model.blocks]
        packed_reference = pack.pack_blocks(
            [_clone_block(block, arch) for block in originals],
            pack.config_from_arch(arch, 2),
            free_originals=False,
        )
        calls = []
        request = dict(seen["kwargs"])
        with _padding_restored():
            logs = self._enabled(
                model,
                lambda config, devices, options: _fake_op(
                    originals, request, packed_reference, calls
                ),
            )
            padding = hook._kernel_padding
        self.assertEqual(padding.func, hook.padded_seq_len)
        self.assertEqual(padding.keywords["devices"], 2)
        (stack,) = model.blocks
        self.assertIsInstance(stack, hook.H3MegakernelStack)
        self.assertTrue(hook.is_packed(model))
        self.assertEqual([id(p) for p in stack.adaln], [id(p) for p in adaln])
        for name in layout.WEIGHT_ORDER:
            torch.testing.assert_close(
                getattr(stack, name), packed_reference[name], rtol=0, atol=0
            )
        self.assertNotIn("blocks.0.wqkv", model.state_dict())  # not persistent
        # The batched-AdaLN and live-length probes see the wrapper.
        self.assertFalse(model._can_batch_block_adaln())
        self.assertFalse(model._attention_reads_live_length())
        (line,) = [line for line in logs if "megakernel on" in line]
        self.assertIn("2 blocks, Ulysses 2", line)
        self.assertIn("packed bf16 weights a device", line)
        self.assertIn("2/2 layers at a fixed max (online: none)", line)
        # sglang's forward calls the stack once, with block 0's arguments,
        # and the op once; the op's rows are the blocks' output (this op runs
        # sglang's own blocks; the real op: TestServedOptionsSmall).
        real_forward = hook.H3MegakernelStack.forward

        def forward(stack_self, hidden, **block_kwargs):
            # One process here: Ulysses is what the 2-rank world would set.
            return real_forward(
                stack_self, hidden, **{**block_kwargs, "ulysses_active": True}
            )

        with (
            patch.object(
                hook.H3MegakernelStack, "forward", autospec=True, side_effect=forward
            ) as stack_forward,
            torch.no_grad(),
        ):
            got_video, got_audio = model(**kwargs)
        self.assertEqual(stack_forward.call_count, 1)
        call_kwargs = stack_forward.call_args.kwargs
        self.assertEqual(sorted(call_kwargs), sorted(seen["kwargs"]))
        torch.testing.assert_close(
            stack_forward.call_args.args[1], seen["hidden"], rtol=0, atol=0
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(stack.calls, 1)
        torch.testing.assert_close(got_video, want_video, rtol=0, atol=0)
        torch.testing.assert_close(got_audio, want_audio, rtol=0, atol=0)

    def test_stack_refuses_calls_it_cannot_run(self):
        arch = _arch(heads=2)
        model = _bare_model()
        stack = hook.H3MegakernelStack(
            model,
            [b.adaln_proj for b in _blocks(arch, 1)],
            {name: torch.zeros(1) for name in layout.WEIGHT_ORDER},
            MagicMock(),
            _kernel_config(arch, 1),
            devices=1,
            options=hook.Options(),
        )
        model.blocks = torch.nn.ModuleList([stack])
        request = _request(arch, 128, 100)
        good = dict(
            adaln_input=request["adaln_input"],
            combined_indices=request["combined"],
            rope_cache=(request["cos_sin_cache"], torch.arange(128)),
            cu_seqlens=request["cu_seqlens"],
            ulysses_active=True,
        )
        with torch.no_grad():
            stack(request["x"], **good)
        self.assertEqual(stack.op.call_count, 1)
        # Without the options: the plain op's 14 tensors, nothing kept for a
        # request.
        self.assertEqual(len(stack.op.call_args.args), 6 + len(layout.WEIGHT_ORDER))
        stack.begin_request("r1")
        self.assertIsNone(stack._vouching)
        self.assertIsNone(stack.end_request())
        for bad in (
            dict(ring_active=True),
            dict(ulysses_active=False),
            dict(adaln_params=(torch.zeros(1),) * 6),
            dict(subblock_sparse_query_block_mask=torch.zeros(1)),
            dict(cu_seqlens=torch.tensor([0, 50, 100, 128], dtype=torch.int32)),
        ):
            with self.subTest(bad=sorted(bad)), self.assertRaises(RuntimeError):
                stack(request["x"], **{**good, **bad})
        with self.assertRaisesRegex(RuntimeError, "multiple of 128"):
            stack(request["x"][:100], **good)
        with self.assertRaisesRegex(RuntimeError, "bf16"):
            stack(request["x"].float(), **good)
        # Cache-DiT puts its own wrapper in place of the block list.
        model.blocks = torch.nn.ModuleList([torch.nn.Identity()])
        with self.assertRaisesRegex(RuntimeError, "changed after packing"):
            stack(request["x"], **good)
        model.blocks = torch.nn.ModuleList([stack])
        model._resolved_attention_backend = AttentionBackendEnum.CUBE_SPARSE_ATTN
        with self.assertRaisesRegex(RuntimeError, "dense attention"):
            stack(request["x"], **good)
        self.assertEqual(stack.op.call_count, 1)

    def test_packed_model_refuses_lora_and_weight_updates(self):
        with _hooked() as cls:
            packed, plain = _bare_model(cls, packed=True), _bare_model(cls)
            with self.assertRaisesRegex(ValueError, "LoRA"):
                packed.validate_lora_layers(["blocks.0.attn.qkv_proj"])
            with self.assertRaisesRegex(ValueError, "weight updates"):
                packed.validate_weight_update_source(weights_path="/x")
            plain.validate_lora_layers(["blocks.0.attn.qkv_proj"])
            # set_lora and convert_to_lora_layers check here before any layer
            # is replaced.
            pipeline = SimpleNamespace(
                modules={"transformer": packed}, is_target_layer=lambda name: True
            )
            with self.assertRaisesRegex(ValueError, "LoRA"):
                LoRAPipeline._reject_lora_on_packed_weights(pipeline)
            pipeline.modules["transformer"] = plain
            LoRAPipeline._reject_lora_on_packed_weights(pipeline)

    def test_each_request_logs_its_op_calls_and_refuses_step_caching(self):
        model = _bare_model(packed=True)
        stack = model.__dict__[hook._STATE]

        def loop(stage, batch, server_args):
            stack.calls += 49  # one op call a denoise step

        loop_mock = MagicMock(side_effect=loop)
        stage = SimpleNamespace(transformer=model)

        def batch(rid, **fields):
            params = dict(enable_spectrum=False, enable_teacache=False)
            params.update(fields)
            return SimpleNamespace(
                request_id=rid,
                is_warmup=False,
                sampling_params=SimpleNamespace(**params),
            )

        with _hooked(run_full_loop=loop_mock):
            run = MiniMaxH3DenoisingStage._run_full_loop
            with self.assertLogs(hook.logger, logging.INFO) as logs:
                run(stage, batch("r1"), None)
                run(stage, batch("r2"), None)
            self.assertEqual(len(logs.output), 2)
            for rid, line in zip(("r1", "r2"), logs.output):
                self.assertTrue(
                    line.endswith(
                        f"MiniMax H3 megakernel: request {rid} ran the block-stack "
                        "op 49 times"
                    ),
                    line,
                )
            for fields in (dict(enable_spectrum=True), dict(enable_teacache=True)):
                with self.assertRaisesRegex(ValueError, "Spectrum|TeaCache"):
                    run(stage, batch("r3", **fields), None)
            self.assertEqual(loop_mock.call_count, 2)
            # An unpacked DiT goes straight to sglang's loop.
            stage.transformer = _bare_model()
            run(stage, batch("r4", enable_spectrum=True), None)
            self.assertEqual(loop_mock.call_count, 3)

    def test_image_requests_take_the_same_request_checks(self):
        # MiniMaxH3DenoisingStage sends image requests to _run_image_loop,
        # which never enters _run_full_loop: the hook wraps it as well, so an
        # image request on a packed DiT is refused step caching and logs its
        # op calls, and its plan reaches sglang's loop unchanged.
        model = _bare_model(packed=True)
        stack = model.__dict__[hook._STATE]

        def loop(stage, batch, plan, server_args):
            stack.calls += 49

        loop_mock = MagicMock(side_effect=loop)
        stage = SimpleNamespace(transformer=model)

        def batch(rid, **fields):
            params = dict(enable_spectrum=False, enable_teacache=False)
            params.update(fields)
            return SimpleNamespace(
                request_id=rid,
                is_warmup=False,
                sampling_params=SimpleNamespace(**params),
            )

        plan = object()
        with _hooked(run_image_loop=loop_mock):
            run = MiniMaxH3DenoisingStage._run_image_loop
            with self.assertLogs(hook.logger, logging.INFO) as logs:
                run(stage, batch("i1"), plan, None)
            self.assertTrue(
                logs.output[-1].endswith(
                    "MiniMax H3 megakernel: request i1 ran the block-stack op 49 times"
                ),
                logs.output,
            )
            self.assertIs(loop_mock.call_args.args[2], plan)
            for fields in (dict(enable_spectrum=True), dict(enable_teacache=True)):
                with self.assertRaisesRegex(ValueError, "Spectrum|TeaCache"):
                    run(stage, batch("i2", **fields), plan, None)
            self.assertEqual(loop_mock.call_count, 1)

    def test_host_waves_fit_free_memory(self):
        # 8 ranks on one host, 65 GB each, 400 GB free: 4 at a time.
        infos = [("host", 65 << 30, 400 << 30)] * 8
        group = (
            "sglang.multimodal_gen.runtime.distributed.parallel_state.get_world_group"
        )
        for rank, wave in ((0, 0), (3, 0), (4, 1), (7, 1)):
            with (
                patch.object(hook, "_gather", return_value=infos),
                patch(group, return_value=SimpleNamespace(rank_in_group=rank)),
            ):
                self.assertEqual(hook._host_waves(65 << 30), (wave, 2))

    def test_host_memory_respects_the_cgroup_limit(self):
        import builtins
        import io

        files = {
            "/sys/fs/cgroup/memory.max": str(100 << 30),
            "/sys/fs/cgroup/memory.current": str(40 << 30),
        }
        real_open = builtins.open

        def fake_open(path, *args, **kwargs):
            if path in files:
                return io.StringIO(files[path])
            return real_open(path, *args, **kwargs)

        with (
            patch(
                "psutil.virtual_memory", return_value=SimpleNamespace(available=1 << 40)
            ),
            patch("builtins.open", fake_open),
        ):
            self.assertEqual(hook._host_available(), 60 << 30)
            files["/sys/fs/cgroup/memory.max"] = "max"
            self.assertEqual(hook._host_available(), 1 << 40)

    def test_plugin_registers_the_hooks_when_enabled(self):
        # The sglang.multimodal_gen.plugins entry point registers nothing
        # without the option. With it, registering and applying the hooks
        # (every target resolves) imports no megakernel module: a hook does,
        # when it first runs. AFTER post_load_weights the hook decides.
        import tomllib

        with open(os.path.join(_REPO_ROOT, "pyproject.toml"), "rb") as f:
            entry_points = tomllib.load(f)["project"]["entry-points"]
        self.assertEqual(
            entry_points["sglang.multimodal_gen.plugins"],
            {"tpu_oot_hooks": "sglang_tpu.multimodal_gen.hooks:register"},
        )
        with (
            patch.object(HookRegistry, "_hooks", defaultdict(list)),
            tpu_envs.SGLANG_TPU_ENABLE_H3_MEGAKERNEL.override(False),
        ):
            hooks.register()
            self.assertEqual(dict(HookRegistry._hooks), {})
        megakernel = ("sglang_tpu.multimodal_gen.minimax_h3.megakernel", hook.__name__)
        with patch.dict(sys.modules, dict.fromkeys(megakernel)), _hooked():
            pass
        for _, name, _ in hooks.H3_MEGAKERNEL_HOOKS:
            self.assertTrue(callable(getattr(hook, name)), name)
        model = _bare_model()
        with (
            patch.object(dit.MiniMaxH3DiTModel, "post_load_weights", lambda self: None),
            _hooked(),
            patch.object(hook, "enable") as enable,
        ):
            self.assertIsNone(model.post_load_weights())
        enable.assert_called_once_with(model)

    def test_the_plugin_lifecycle_applies_every_hook(self):
        # Startup's route: load_plugins discovers the entry point of the
        # selected platform's dist (sglang-tpu) and runs it,
        # apply_plugin_hooks applies the hooks, and _require_hooks_applied
        # fails startup on a target of that dist that does not resolve.
        from importlib.metadata import EntryPoint

        from sglang.multimodal_gen.runtime.platforms import (
            PLATFORM_PLUGINS_GROUP,
            plugins,
        )
        from sglang.srt.environ import envs as srt_envs

        dist = SimpleNamespace(name="sglang-tpu")
        found = {
            plugins.GENERAL_PLUGINS_GROUP: [
                EntryPoint(
                    "tpu_oot_hooks",
                    "sglang_tpu.multimodal_gen.hooks:register",
                    plugins.GENERAL_PLUGINS_GROUP,
                )._for(dist)
            ],
            PLATFORM_PLUGINS_GROUP: [
                EntryPoint(
                    "tpu", "sglang_tpu.platform:Tpu", PLATFORM_PLUGINS_GROUP
                )._for(dist)
            ],
        }

        @contextlib.contextmanager
        def startup(targets):
            with (
                _hook_targets_restored(),
                patch.object(hooks, "H3_MEGAKERNEL_HOOKS", targets),
                patch.object(plugins, "entry_points", lambda group: found[group]),
                patch.object(
                    plugins, "get_selected_platform_dist", return_value="sglang-tpu"
                ),
                srt_envs.SGLANG_PLUGINS.override("tpu_oot_hooks"),
                tpu_envs.SGLANG_TPU_ENABLE_H3_MEGAKERNEL.override(True),
            ):
                plugins._reset_lifecycle_for_tests()
                try:
                    plugins.load_plugins()
                    yield
                finally:
                    plugins._reset_lifecycle_for_tests()

        served = list(hooks.H3_MEGAKERNEL_HOOKS)
        self.assertEqual(len(served), 9)
        with startup(served):
            plugins.apply_plugin_hooks()
            for target, name, hook_type in served:
                with self.subTest(target=target):
                    self.assertIn(target, HookRegistry._patched)
                    ((registered, function, source),) = HookRegistry._hooks[target]
                    self.assertEqual(registered, hook_type)
                    self.assertEqual(
                        function.__name__, f"minimax_h3.megakernel.hook.{name}"
                    )
                    self.assertEqual(
                        (source.plugin_name, source.dist_name),
                        ("tpu_oot_hooks", "sglang-tpu"),
                    )
            hooks.require_h3_megakernel_hooks()
        typo = [(served[0][0] + "_typo", *served[0][1:]), *served[1:]]
        with (
            startup(typo),
            self.assertRaisesRegex(
                RuntimeError,
                "'sglang-tpu' could not apply hooks on: .*post_load_weights_typo",
            ),
        ):
            plugins.apply_plugin_hooks()

    def test_a_packed_dit_refuses_cache_dit_where_it_mounts(self):
        # H3's stage mounts Cache-DiT (quality="high" or enable_cache_dit)
        # through DenoisingStage._maybe_enable_cache_dit: a packed DiT refuses
        # there, before its blocks change. A request without Cache-DiT does
        # not mount; an unpacked DiT reaches sglang's own mount (off here:
        # breakable CUDA graphs).
        def stage(model, breakable=False):
            stage = MiniMaxH3DenoisingStage.__new__(MiniMaxH3DenoisingStage)
            stage.transformer, stage.transformer_2 = model, None
            stage.server_args = SimpleNamespace(enable_breakable_cuda_graph=breakable)
            stage._cache_dit_enabled, stage._cache_dit_active_key = False, None
            return stage

        def batch(**fields):
            params = dict(
                quality="lossless",
                enable_cache_dit=None,
                enable_spectrum=False,
                cache_dit_params=None,
            )
            params.update(fields)
            return SimpleNamespace(sampling_params=SimpleNamespace(**params))

        packed = _bare_model(packed=True)
        blocks = [torch.nn.Identity()]
        packed.blocks = torch.nn.ModuleList(blocks)
        with _hooked():
            for fields in (dict(quality="high"), dict(enable_cache_dit=True)):
                with self.subTest(**fields):
                    on = stage(packed)
                    with self.assertRaisesRegex(
                        ValueError,
                        "a request with Cache-DiT cannot run on the packed DiT blocks",
                    ):
                        MiniMaxH3DenoisingStage._maybe_enable_cache_dit(
                            on, 49, batch(**fields)
                        )
                    self.assertEqual(list(packed.blocks), blocks)
                    self.assertFalse(on._cache_dit_enabled)
            MiniMaxH3DenoisingStage._maybe_enable_cache_dit(stage(packed), 49, batch())
            self.assertEqual(list(packed.blocks), blocks)
            plain = stage(_bare_model(), breakable=True)
            MiniMaxH3DenoisingStage._maybe_enable_cache_dit(
                plain, 49, batch(quality="high")
            )
            self.assertFalse(plain._cache_dit_enabled)

    def test_worker_requires_the_h3_hooks_when_enabled(self):
        from sglang_tpu import patches
        from sglang_tpu.multimodal_gen import rope, worker
        from sglang_tpu.multimodal_gen.minimax_h3 import patches as minimax_h3

        def install(h3_on: bool) -> None:
            with (
                patch.object(patches, "_register_aten_fallbacks"),
                patch.object(rope, "install"),
                patch.object(minimax_h3, "install") as minimax_h3_install,
                tpu_envs.SGLANG_TPU_ENABLE_H3_MEGAKERNEL.override(h3_on),
                patch.object(torch, "set_float32_matmul_precision"),
            ):
                worker.install_runtime_patches()
            minimax_h3_install.assert_called_once_with()

        install(False)
        # Enabled without the plugin's hooks: no silent fallback to torch.
        with (
            patch.object(HookRegistry, "_patched", set()),
            self.assertRaisesRegex(RuntimeError, "tpu_oot_hooks"),
        ):
            install(True)
        with _hooked():
            install(True)


# ------------------------------------------------------------ vouched heads


def _vouched_fake_op(record: list, layers: int, heads: int):
    """The vouched op's stand-in: checks its operands, records each call's
    tried heads, tally and outputs, and returns the rows unchanged, every
    head vouched (``call + 1``) and the tally plus (1 on odd calls, the
    heads it was given)."""

    def op(x, onehot, cos, sin, tables, used, vouch, tally, *weights):
        assert (vouch.shape, vouch.dtype) == ((layers, heads), torch.int32)
        assert (tally.shape, tally.dtype) == ((2,), torch.int32)
        assert used.dtype == torch.int32 and len(weights) == len(layout.WEIGHT_ORDER)
        call = len(record)
        step = torch.tensor([call % 2, int(vouch.count_nonzero())], dtype=torch.int32)
        out = (
            x.clone(),
            torch.full((layers, heads), call + 1, dtype=torch.int32),
            tally + step,
        )
        record.append(SimpleNamespace(vouch=vouch, tally=tally, out=out))
        return out

    return op


# A log reader's pattern for the per-request line (a benchmark runner counts
# the op calls of each request with it).
_OP_CALLS = (
    r"MiniMax H3 megakernel: request (?P<rid>\S+) ran the block-stack op "
    r"(?P<calls>\d+) times(?P<warmup> \(warmup\))?"
)


class TestVouchedHeads(CustomTestCase):
    """SGLANG_TPU_OPT_H3_MEGAKERNEL_VOUCH: the heads a step tries at a fixed
    max come from its own request's previous step only."""

    layers, heads = 2, 2

    def setUp(self):
        self.arch = _arch(heads=self.heads)
        request = _request(self.arch, 128, 100)
        self.x = request["x"]
        self.kwargs = dict(
            adaln_input=request["adaln_input"],
            combined_indices=request["combined"],
            rope_cache=(request["cos_sin_cache"], torch.arange(128)),
            cu_seqlens=request["cu_seqlens"],
            ulysses_active=True,
        )

    def _stack(self, op, margin=1.1, model=None, real_heads=None):
        model = model or _bare_model()
        stack = hook.H3MegakernelStack(
            model,
            [b.adaln_proj for b in _blocks(self.arch, self.layers)],
            {name: torch.zeros(1) for name in layout.WEIGHT_ORDER},
            op,
            _kernel_config(self.arch, self.layers),
            devices=1,
            options=hook.Options(vouch_margin=margin),
            real_heads=real_heads,
        )
        model.blocks = torch.nn.ModuleList([stack])
        return stack

    def _steps(self, stack, steps: int, batch=None):
        from sglang.multimodal_gen.runtime.managers.forward_context import (
            set_forward_context,
        )

        with torch.no_grad():
            for step in range(steps):
                with set_forward_context(step, None, forward_batch=batch):
                    stack(self.x, **self.kwargs)

    def assert_starts_proven_only(self, call):
        # No heads to try and a zero tally: the proven layers only.
        self.assertEqual(call.vouch.shape, (self.layers, self.heads))
        self.assertFalse(call.vouch.any())
        self.assertFalse(call.tally.any())

    def assert_chained(self, calls):
        # Each step tries exactly the heads its request's previous step
        # returned, as the same device tensors (no host round trip).
        for before, after in zip(calls, calls[1:]):
            self.assertIs(after.vouch, before.out[1])
            self.assertIs(after.tally, before.out[2])

    def test_each_request_starts_proven_only_and_keeps_only_its_own_heads(self):
        record = []
        stack = self._stack(_vouched_fake_op(record, self.layers, self.heads))
        tallies = []
        for request_id, steps in (("a", 3), ("b", 2)):
            stack.begin_request(request_id)
            self._steps(stack, steps, SimpleNamespace(request_id=request_id))
            tallies.append(stack.end_request())
            self.assertIsNone(stack._vouching)
        a, b = record[:3], record[3:]
        for calls in (a, b):
            self.assert_starts_proven_only(calls[0])
            self.assert_chained(calls)
        # b's first step saw none of a's heads: a new zero tensor, not a's
        # last output (which vouched every head).
        self.assertIsNot(b[0].vouch, a[-1].out[1])
        self.assertTrue(a[-1].out[1].all())
        # The tally is each request's own: (odd calls, heads given).
        self.assertEqual(tallies, [(1, 8), (1, 4)])
        self.assertEqual(
            hook._vouch_summary(tallies[0], 3),
            "; 2.7 heads a step at a fixed max beyond the proven layers, "
            "1 step(s) recomputed with the proven layers only",
        )

    def test_the_tally_counts_the_models_own_heads(self):
        # The model has 1 of the stack's 2 heads (pack.padded_heads added the
        # other, a zero head). The op counts the heads a step tried when it
        # kept the try, the zero head too; end_request keeps the model's.
        # Step 2 tries 3 heads, 1 of them the zero head, and keeps the try;
        # step 3 is recomputed.
        vouched = torch.tensor([[1, 0], [1, 1]], dtype=torch.int32)
        steps = iter(((0, 0), (0, 3), (1, 0)))

        def op(x, onehot, cos, sin, tables, used, vouch, tally, *weights):
            return x, vouched, tally + torch.tensor(next(steps), dtype=torch.int32)

        stack = self._stack(op, real_heads=1)
        stack.begin_request("a")
        self._steps(stack, 3, SimpleNamespace(request_id="a"))
        self.assertEqual(stack.end_request(), (1, 2))

    def test_a_forward_outside_a_request_tries_no_heads_and_keeps_none(self):
        record = []
        stack = self._stack(_vouched_fake_op(record, self.layers, self.heads))
        self._steps(stack, 2)
        for call in record:
            self.assert_starts_proven_only(call)
        self.assertIsNot(record[1].vouch, record[0].out[1])
        self.assertIsNone(stack._vouching)
        self.assertIsNone(stack.end_request())

    def test_a_forward_of_another_request_is_refused(self):
        record = []
        stack = self._stack(_vouched_fake_op(record, self.layers, self.heads))
        stack.begin_request("a")
        self._steps(stack, 1, SimpleNamespace(request_id="a"))
        with self.assertRaisesRegex(RuntimeError, "request b while request a"):
            self._steps(stack, 1, SimpleNamespace(request_id="b"))
        self.assertEqual(len(record), 1)
        # A new request drops whatever the last one left, even without its
        # end_request.
        stack.begin_request("c")
        self.assertEqual(stack._vouching.request_id, "c")
        self._steps(stack, 1, SimpleNamespace(request_id="c"))
        self.assert_starts_proven_only(record[1])
        self.assertIsNot(record[1].vouch, record[0].out[1])

    def test_requests_through_the_denoise_loop(self):
        # The hook's request scope around sglang's loop: a warmup request, a
        # request that fails mid-loop, then a measured one. Each starts at
        # the proven layers, nothing outlives its request, and each request's
        # log line reports its own tally.
        record = []
        model = _bare_model()
        stack = self._stack(
            _vouched_fake_op(record, self.layers, self.heads), model=model
        )
        model.__dict__[hook._STATE] = stack
        stage = SimpleNamespace(transformer=model)

        def loop(stage, batch, server_args):
            self.assertIsNotNone(stack._vouching)
            self.assertEqual(stack._vouching.request_id, batch.request_id)
            self._steps(stack, 2 if batch.request_id == "fails" else 3, batch)
            if batch.request_id == "fails":
                raise RuntimeError("lost a step")

        def batch(rid, warmup=False):
            return SimpleNamespace(
                request_id=rid,
                is_warmup=warmup,
                sampling_params=SimpleNamespace(
                    enable_spectrum=False, enable_teacache=False
                ),
            )

        with _hooked(run_full_loop=MagicMock(side_effect=loop)):
            run = MiniMaxH3DenoisingStage._run_full_loop
            with self.assertLogs(hook.logger, logging.INFO) as logs:
                run(stage, batch("warm", warmup=True), None)
                with self.assertRaisesRegex(RuntimeError, "lost a step"):
                    run(stage, batch("fails"), None)
                run(stage, batch("measured"), None)
        self.assertIsNone(stack._vouching)
        requests = (record[0:3], record[3:5], record[5:8])
        for calls in requests:
            self.assert_starts_proven_only(calls[0])
            self.assert_chained(calls)
        self.assertEqual(len(logs.output), 3)
        for line, (rid, calls, tally, suffix) in zip(
            logs.output,
            (
                ("warm", 3, (1, 8), " (warmup)"),
                ("fails", 2, (1, 4), ""),
                ("measured", 3, (2, 8), ""),
            ),
        ):
            want = (
                f"request {rid} ran the block-stack op {calls} times"
                + suffix
                + hook._vouch_summary(tally, calls)
            )
            self.assertTrue(line.endswith(want), line)
            # The runner's log contract still reads the request, its op
            # calls and the warmup mark.
            match = re.search(_OP_CALLS, line)
            self.assertEqual(
                (match["rid"], match["calls"], bool(match["warmup"])),
                (rid, str(calls), bool(suffix)),
            )


# ------------------------------------------------- static structure, options


def _structured_stack(model, config, devices: int, options=None):
    """A packed stack over ``config``'s loop structures with one tiny block
    (operands) and a recording op; ``options``: the static-structure option
    alone by default."""
    arch = _arch(heads=2)
    stack = hook.H3MegakernelStack(
        model,
        [block.adaln_proj for block in _blocks(arch, 1)],
        {name: torch.zeros(1) for name in layout.WEIGHT_ORDER},
        MagicMock(name="op"),
        config,
        devices=devices,
        options=options or hook.Options(structured=True),
    )
    model.blocks = torch.nn.ModuleList([stack])
    return stack


def _loops(config, devices: int, rows: int, options):
    """``kernel.loop_structure`` of a live length under the structured call's
    own plan at ``rows`` a device (``op.call_plan``: its tiling and lean cut,
    from ``options``' levers and tiling bounds)."""
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import kernel, op

    plan = op.call_plan(
        devices,
        rows,
        devices * rows,
        options.levers,
        options.tiling_overrides,
        config,
    )
    cut = plan.options.get("cut_kv_compute", 0)
    return lambda used: kernel.loop_structure(
        used, rows, devices, config, plan.tiling, cut_kv_compute=cut
    )


def _structured_call(stack, rows: int, host, used: int = 37_749):
    """One call of ``stack`` on ``rows`` rows with host bounds ``host``;
    returns the op's arguments."""
    request = _request(_arch(heads=2), rows, used)
    stack.op.reset_mock()
    with torch.no_grad():
        stack(
            request["x"],
            adaln_input=request["adaln_input"],
            combined_indices=request["combined"],
            rope_cache=(request["cos_sin_cache"], torch.arange(rows)),
            cu_seqlens=request["cu_seqlens"],
            cu_seqlens_host=host,
            ulysses_active=True,
        )
    return stack.op.call_args.args


@_needs(_HAS_JAX, "JAX (tiling, kernel.loop_structure)")
class TestStaticStructureOption(CustomTestCase):
    """SGLANG_TPU_OPT_H3_MEGAKERNEL_STATIC_STRUCTURE: each call's static
    structure from the host live length, the op that takes it, and the
    generic walk where it does not apply."""

    @classmethod
    def setUpClass(cls):
        cls.config = pack.config_from_arch(MiniMaxH3DiTArchConfig(), 50)

    def test_the_stack_passes_each_calls_structure(self):
        # Each served configuration (its levers, tiling bounds and rows a
        # device) at live lengths that end and start a 128-row step (37,761:
        # a 51-token prompt at 1344x768x124) and mid-step: the op gets a
        # static structure that runs the loops of the call's own live length
        # (kernel.loop_structure under the op's call plan) and the live
        # length as a tensor; each structure logs once.
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

        for name, (devices, _, _, _) in _SERVED.items():
            options = _served_options(name)
            local = (
                hook.padded_seq_len(
                    37_761,
                    devices=devices,
                    config=self.config,
                    rows=options.rows,
                    structured=True,
                )
                // devices
            )
            self.assertIn(local, op.structured_rows(devices))
            loops = _loops(self.config, devices, local, options)
            plain = dataclasses.replace(options, vouch_margin=None)
            stack = _structured_stack(_bare_model(), self.config, devices, plain)
            seen = {}
            with self.assertLogs(hook.logger, logging.INFO) as logs:
                for used in (37_632, 37_633, 37_749, 37_760, 37_761):
                    with self.subTest(name, used=used):
                        host = (0, used, devices * local)
                        args = _structured_call(stack, local, host, used=used)
                        self.assertEqual(args[5].tolist(), [used])
                        structure = args[-1]
                        self.assertEqual(loops(structure), loops(used))
                        self.assertLess((used - 1) // 128 * 128, structure)
                        self.assertLessEqual(structure, used)
                        seen[used] = structure
            self.assertEqual(len(logs.output), len(set(seen.values())), name)

    def test_falls_back_to_the_generic_walk(self):
        model = _bare_model()
        stack = _structured_stack(model, self.config, 8)
        # A row count without a static structure (sglang's 512-row alignment),
        # host bounds that do not match the rows, or none: structure 0.
        for rows, host in (
            (4736, (0, 37_749, 37_888)),
            (4864, (0, 37_749, 39_936)),
            (4864, None),
            (4864, (0, 0, 38_912)),
        ):
            with self.subTest(rows=rows, host=host):
                self.assertEqual(_structured_call(stack, rows, host)[-1], 0)
        # Structure 0 is the generic walk: no static structure in the call.
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

        self.assertIsNone(op.stack_kwargs(8, 0)["static_structure"])

    def test_a_key_tile_that_does_not_divide_the_rows_needs_the_dense_walk(self):
        # 2 x 19,200 rows without tiling bounds: the structured tiling's
        # 2,048-key tiles do not divide 38,400 rows, which kernel.stack takes
        # only in the dense walk (no query tile of padding: past 35,200 live
        # rows, 3,200-row query tiles); shorter requests take the generic
        # walk. The served 1-chip bounds (key_tile=0) keep every live length
        # structured.
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

        tiling = op.structured_tiling(2, 19_200).fit(self.config, 19_200, 2)
        self.assertEqual((tiling.block_q, tiling.block_kv), (3200, 2048))
        served = dataclasses.replace(_served_options("1 chip"), vouch_margin=None)
        for options, cases in (
            (
                hook.Options(structured=True),
                ((30_000, False), (35_200, False), (35_201, True)),
            ),
            (served, ((30_000, True), (35_201, True))),
        ):
            loops = _loops(self.config, 2, 19_200, options)
            stack = _structured_stack(_bare_model(), self.config, 2, options)
            for used, structured in cases:
                with self.subTest(options.tiling_overrides, used=used):
                    shape = stack.structure((0, used, 38_400), 19_200)
                    if structured:
                        self.assertGreater(shape, 0)
                        self.assertEqual(loops(shape), loops(used))
                    else:
                        self.assertEqual(shape, 0)

    def test_the_stack_passes_the_structure_to_the_vouched_op(self):
        # Both options: each call hands the vouched op its request's heads to
        # try and tally after the live length, and the static structure last.
        model = _bare_model()
        options = hook.Options(structured=True, vouch_margin=hook.VOUCH_MARGIN)
        stack = _structured_stack(model, self.config, 8, options)
        heads = torch.ones((50, 56), dtype=torch.int32)
        tally = torch.tensor([0, 3], dtype=torch.int32)
        stack.op.return_value = ("rows", heads, tally)
        stack.begin_request("r1")
        with self.assertLogs(hook.logger, logging.INFO):
            first = _structured_call(stack, 4864, (0, 37_749, 38_912))
            second = _structured_call(stack, 4864, (0, 37_757, 38_912), used=37_757)
        loops = _loops(self.config, 8, 4864, options)
        self.assertEqual([len(first), len(second)], [17, 17])
        self.assertEqual(first[-1], second[-1])
        self.assertEqual(loops(first[-1]), loops(37_749))
        self.assertEqual([first[5].tolist(), second[5].tolist()], [[37_749], [37_757]])
        # The request's first step tries no heads; the next takes its output.
        self.assertEqual((first[6].shape, first[7].shape), ((50, 56), (2,)))
        self.assertFalse(first[6].any())
        self.assertFalse(first[7].any())
        self.assertIs(second[6], heads)
        self.assertIs(second[7], tally)
        self.assertEqual(stack.end_request(), (0, 3))


@_needs(_HAS_JAX, "JAX (op.parse_tiling, op.effective_levers)")
class TestMegakernelOptions(CustomTestCase):
    """The option flags, read once (hook.read_options): the op of the options
    it takes, the stack, the padding and the startup lines."""

    def test_the_flags_reach_the_op(self):
        # Each served configuration's flags give its options, and the op's
        # build gets their levers, tiling bounds, margin and trace level; the
        # host-only options (rows, sharding) share that op, the trace level
        # (profiling only) builds its own.
        op = op_module()
        config = pack.config_from_arch(MiniMaxH3DiTArchConfig(), 50)
        for name, (devices, rows, levers, tiling) in _SERVED.items():
            with (
                self.subTest(name),
                patch.dict(hook._OPS, clear=True),
                patch.object(
                    op, "build_stack_op", side_effect=lambda *a, **k: (a, k)
                ) as build,
            ):
                options = _served_options(name)
                bounds_ = op.parse_tiling(tiling)
                self.assertEqual(
                    options,
                    hook.Options(
                        structured=True,
                        levers=frozenset(levers),
                        tiling_overrides=bounds_,
                        vouch_margin=hook.VOUCH_MARGIN,
                        shard_adaln=True,
                        rows=(rows,) if rows else (),
                    ),
                )
                built = hook._op_for(config, devices, options)
                self.assertEqual(
                    built,
                    (
                        (config, devices),
                        dict(
                            structured=True,
                            vouch_margin=hook.VOUCH_MARGIN,
                            levers=frozenset(levers),
                            tiling_overrides=bounds_,
                            span_q_tiles=False,
                            trace=0,
                        ),
                    ),
                )
                host_only = dataclasses.replace(options, rows=(), shard_adaln=False)
                self.assertIs(hook._op_for(config, devices, host_only), built)
                traced = dataclasses.replace(options, trace=2)
                self.assertEqual(hook._op_for(config, devices, traced)[1]["trace"], 2)
                self.assertEqual(build.call_count, 2)

    def test_only_the_image_pipeline_spans_query_tiles(self):
        # Spanning query tiles change rounding: the flag, off by default,
        # reaches the op on the image pipeline only. A video server warns and
        # keeps its op, with or without the static structure.
        op = op_module()
        config = pack.config_from_arch(MiniMaxH3DiTArchConfig(), 50)
        flag = tpu_envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_IMAGE_SPAN_Q_TILES
        image, video = MiniMaxH3ImagePipelineConfig(), MiniMaxH3PipelineConfig()
        for on, pipeline_config, structured, want in (
            (True, image, False, True),
            (False, image, False, False),
            (True, video, False, False),
            (True, video, True, False),
        ):
            server_args = SimpleNamespace(pipeline_config=pipeline_config)
            with (
                self.subTest(on=on, structured=structured, want=want),
                _flags(structured=structured),
                flag.override(on),
                patch(_GLOBAL_SERVER_ARGS, server_args),
                patch.dict(hook._OPS, clear=True),
                patch.object(op, "build_stack_op") as build,
                patch.object(hook.logger, "warning") as warning,
            ):
                options = hook.read_options()
                hook._op_for(config, 8, options)
                self.assertIs(options.span_q_tiles, want)
                self.assertIs(build.call_args.kwargs["span_q_tiles"], want)
                self.assertEqual(warning.called, on and pipeline_config is video)

    def test_enable_logs_the_options(self):
        # enable with the newest 4-chip flags: the op, the stack and the
        # padding take the options, and the startup lines name the static
        # structure's row counts, each lever's, the tiling bounds and how
        # the heads are vouched: by row sums (SUM_VOUCH) or by peaks.
        devices, rows, levers, tiling = _SERVED["4 chips, newest"]
        for sum_vouch in (True, False):
            flags = levers if sum_vouch else levers - {"sum_vouch"}
            model = _tiny_model(_arch(heads=2))
            built = []
            with (
                self.subTest(sum_vouch=sum_vouch),
                _flags(flags, tiling, vouch=True, rows=rows),
                _padding_restored(),
            ):
                logs = TestMegakernelHook._enabled(
                    self,
                    model,
                    lambda config, op_devices, options: (
                        built.append((op_devices, options)) or MagicMock(name="op")
                    ),
                    devices=devices,
                )
                padding = hook._kernel_padding
            ((op_devices, options),) = built
            (stack,) = model.blocks
            self.assertEqual(op_devices, devices)
            self.assertIs(stack.options, options)
            self.assertEqual(options.levers, flags)
            self.assertEqual(
                padding.keywords,
                dict(
                    devices=devices,
                    config=stack.config,
                    rows=(rows,),
                    structured=True,
                    overrides=options.tiling_overrides,
                ),
            )
            (on,) = [line for line in logs if "megakernel on" in line]
            self.assertIn(f"Ulysses {devices}", on)
            self.assertIn(f"rows a device {rows}", on)
            self.assertIn("2/2 layers at a fixed max (online: none)", on)
            if sum_vouch:
                self.assertIn(
                    "softmax row sums at a fixed max stayed 2^8 inside [2^-60, 2^104]",
                    on,
                )
                self.assertIn("structured calls at the sum_vouch row counts", on)
            else:
                self.assertIn("by margin 1.1, checked on each step's own peaks", on)
            (line,) = [line for line in logs if "static loop structure" in line]
            rows_of = re.compile(r"(\(at|lever (\w+) at|\(ignored at) ([\d, ]+) rows")
            at = {
                found[1] or found[0]: {int(count) for count in found[2].split(", ")}
                for found in rows_of.findall(line)
            }
            self.assertLessEqual({2048, 4352, 4864, 4992, 5376, 5760}, at["(at"])
            for lever in flags - {"epilogue_chunks"}:
                self.assertEqual(at[lever], at["(at"], lever)
            if "epilogue_chunks" in flags:
                self.assertLessEqual({4352, 4864, 5376}, at["epilogue_chunks"])
                self.assertFalse({2048, 5760} & at["epilogue_chunks"])
            self.assertIn(
                "tiling bounds block_kv_compute=1024, block_kv_compute_online=512, "
                "block_q=4864 (ignored at",
                line,
            )
            self.assertLessEqual({5376, 5760}, at["(ignored at"])
            self.assertFalse({2048, 4352, 4864} & at["(ignored at"])

    def test_startup_names_rows_whose_overrides_are_over_vmem(self):
        # 128-row chunks take 65.25 MiB under 2,560 rows' 640-row phase tiles
        # (libtpu has 63.94) and fit under 2,048 rows' 512-row ones.
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import reference as ref

        options = hook.Options(
            tiling_overrides=op_module().parse_tiling("chunk_rows=128")
        )
        with self.assertLogs(hook.logger, "INFO") as logs:
            hook._log_structured(8, ref.Config(), options)
        (line,) = logs.output
        ignored = re.search(r"\(ignored at ([\d, ]+) rows a device: other", line)[1]
        ignored = set(map(int, ignored.split(", ")))
        self.assertIn(2560, ignored)
        self.assertNotIn(2048, ignored)


def op_module():
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

    return op


# ------------------------------------------------- the op in interpret mode


def _bf16_numpy(tensor: torch.Tensor):
    """A bf16 tensor's values as an ml_dtypes bfloat16 array (no copy)."""
    import ml_dtypes

    return tensor.contiguous().view(torch.int16).numpy().view(ml_dtypes.bfloat16)


# Small-model kernel tests: rows a device and tile bounds that give two key
# tiles a query tile and two compute steps a key tile.
_SMALL_ROWS = 128
_SMALL_TILING = dict(
    qkv_rows=64,
    mlp_rows=64,
    block_q=128,
    block_kv=64,
    block_kv_compute=32,
    sub_rows=32,
    n_chunk=128,
    chunk_rows=16,
    epilogue_rows=32,
    stage_slots=3,
)
# The bf16 floor: the kernel's error against sglang's fp32 blocks may be at
# most this much over sglang's own bf16 blocks' error on the same inputs.
_FLOOR_RATIO = 1.25
# A planted layout bug (RoPE turned the other way, gate and up swapped) is
# far over the floor.
_BUG_RATIO = 10.0


def _to_jax(tensor: torch.Tensor):
    import jax.numpy as jnp

    if tensor.dtype == _BF16:
        return jnp.asarray(_bf16_numpy(tensor))
    return jnp.asarray(tensor.numpy())


def _run_op(mesh, config, tiling, args, races: bool):
    """The op's JAX function (op.sharded_stack) on ``args``, interpreted."""
    import jax
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

    interpret = pltpu.InterpretParams(
        detect_races=races, dma_execution_mode="eager" if races else "on_wait"
    )
    fn = op.sharded_stack(mesh, config, tiling, interpret)
    return np.asarray(jax.jit(fn)(*args), np.float32)


def _small_stack_errors(devices: int, races: bool, bugs: list[str]) -> dict:
    """Kernel vs sglang's blocks on a small model, one head a device: layer 0
    at a fixed max, layer 1 online; the live length cuts a key tile and
    leaves a padding tile. ``bugs`` adds the error of each planted bug."""
    import jax
    from jax.sharding import Mesh

    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import kernel
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import tiling as tl

    arch = _arch(heads=devices)
    blocks = _blocks(arch, 2, norm_scales=(1.0, 3.0))
    config = pack.config_from_arch(arch, 2)
    tokens = _SMALL_ROWS * devices
    used = tokens - _SMALL_ROWS - 37
    request = _request(arch, tokens, used)
    truth = _eager_stack(blocks, request, arch, fp32=True)[:used].numpy()
    served = _eager_stack(blocks, request, arch, fp32=False)[:used].numpy()
    stack = hook.H3MegakernelStack(
        _bare_model(),
        [block.adaln_proj for block in blocks],
        pack.pack_blocks(blocks, config, free_originals=False),
        None,
        config,
        devices=devices,
        options=hook.Options(),
    )
    with torch.no_grad():
        onehot, cos, sin, tables, used_t = stack.operands(
            request["adaln_input"],
            request["combined"],
            request["cos_sin_cache"],
            request["cu_seqlens"],
        )
    weights = {name: getattr(stack, name) for name in layout.WEIGHT_ORDER}
    mesh = Mesh(np.asarray(jax.devices()[:devices]), ("sp",))
    tiling = tl.Tiling(**_SMALL_TILING)

    def errors(bug=None):
        w, s = dict(weights), sin
        if bug == "rope":
            s = -sin
        elif bug == "gate_up":
            half = w["w13"].shape[-1] // 2
            w["w13"] = w["w13"].roll(half, -1)
        args = (request["x"], onehot, cos, s, tables, used_t)
        args += tuple(w[name] for name in layout.WEIGHT_ORDER)
        got = _run_op(mesh, config, tiling, tuple(map(_to_jax, args)), races)[:used]
        return got

    got = errors()
    fixed = kernel.fixed_max_layers(
        {name: _to_jax(weights[name]) for name in ("q_norm", "k_norm")}, config
    )
    return {
        "fixed": [bool(f) for f in np.asarray(fixed)],
        "proven": bounds.fixed_max_layers(
            weights["q_norm"],
            weights["k_norm"],
            head_dim=config.head_dim,
            rope_dims=config.rope_dims,
        )
        .layers.nonzero()[0]
        .tolist(),
        "finite": bool(np.isfinite(got).all()),
        "update": _rel(request["x"][:used].float().numpy(), truth),
        "floor": _rel(served, truth),
        "kernel": _rel(got, truth),
        "bugs": {bug: _rel(errors(bug), truth) for bug in bugs},
    }


def _padded_heads_outputs(heads: int, runs: list[tuple[int, int]]) -> dict:
    """A ``heads``-head model's kernel rows (sglang's 2 blocks: block 0 at a
    fixed max, block 1 online) on each of ``runs``' (devices, kernel heads):
    ``kernel heads`` above ``heads`` pads the weights with zero heads
    (pack.padded_heads' layout), at the same packed rows on every run (the
    small tiling cuts them the same at 1 to 8 devices). Returns per run its
    bits' digest and its error against sglang's fp32 blocks, the bf16 floor,
    and for each run after the first the elements that differ from the first
    and their largest difference."""
    import dataclasses
    import hashlib

    import jax
    from jax.sharding import Mesh

    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import tiling as tl

    arch = _arch(heads=heads)
    blocks = _blocks(arch, 2, norm_scales=(1.0, 3.0))
    tokens = _SMALL_ROWS * max(4, *(devices for devices, _ in runs))
    used = tokens - _SMALL_ROWS - 37
    request = _request(arch, tokens, used)
    truth = _eager_stack(blocks, request, arch, fp32=True)[:used].numpy()
    served = _eager_stack(blocks, request, arch, fp32=False)[:used].numpy()
    tiling = tl.Tiling(**_SMALL_TILING)
    outs, result = [], {"floor": _rel(served, truth), "runs": []}
    for devices, kernel_heads in runs:
        config = dataclasses.replace(pack.config_from_arch(arch, 2), heads=kernel_heads)
        stack = hook.H3MegakernelStack(
            _bare_model(),
            [block.adaln_proj for block in blocks],
            pack.pack_blocks(blocks, config, free_originals=False),
            None,
            config,
            devices=devices,
            options=hook.Options(),
        )
        with torch.no_grad():
            onehot, cos, sin, tables, used_t = stack.operands(
                request["adaln_input"],
                request["combined"],
                request["cos_sin_cache"],
                request["cu_seqlens"],
            )
        args = (request["x"], onehot, cos, sin, tables, used_t)
        args += tuple(getattr(stack, name) for name in layout.WEIGHT_ORDER)
        mesh = Mesh(np.asarray(jax.devices()[:devices]), ("sp",))
        got = _run_op(mesh, config, tiling, tuple(map(_to_jax, args)), False)[:used]
        outs.append(got)
        run = {
            "devices": devices,
            "heads": kernel_heads,
            "sha": hashlib.sha256(got.tobytes()).hexdigest()[:16],
            "finite": bool(np.isfinite(got).all()),
            "kernel": _rel(got, truth),
        }
        if len(outs) > 1:
            diff = np.abs(got - outs[0])
            run["differ"] = int((got != outs[0]).sum())
            run["max_diff"] = float(diff.max())
        result["runs"].append(run)
    return result


def _run_errors(args: list[str], devices: int, timeout: int = 3600) -> dict:
    """This file's ``args`` mode in a fresh process with ``devices`` CPU
    devices; its last stdout line, as JSON."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    env = dict(
        os.environ,
        XLA_FLAGS=f"--xla_force_host_platform_device_count={devices}",
        JAX_PLATFORMS="cpu",
        # This process may already hold the default rendezvous port.
        MASTER_PORT=str(port),
    )
    result = subprocess.run(
        [sys.executable, os.path.abspath(__file__), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise AssertionError(result.stderr[-4000:])
    if "RACE DETECTED" in result.stdout:
        raise AssertionError("race detected:\n" + result.stdout[-4000:])
    return json.loads(result.stdout.splitlines()[-1])


@_needs(_HAS_JAX, "JAX")
class TestMegakernelStackSmall(CustomTestCase):
    def test_matches_sglang_blocks_across_four_devices(self):
        # Four devices, one head each: every two-head QKV tile goes to two
        # owners, the padding starts on device 2, device 3 is all padding.
        # The race detector watches every DMA.
        errors = _run_errors(["--small-errors", "4", "1", ""], devices=4)
        self.assertEqual(errors["fixed"], [True, False])
        self.assertEqual(errors["proven"], [0])
        self.assertTrue(errors["finite"])
        self.assertGreater(errors["update"], 0.3)
        self.assertLess(errors["kernel"], _FLOOR_RATIO * errors["floor"])

    def test_layout_bugs_fail(self):
        # Negative controls: the comparison above sees each planted bug.
        errors = _run_errors(["--small-errors", "2", "0", "rope,gate_up"], devices=2)
        self.assertLess(errors["kernel"], _FLOOR_RATIO * errors["floor"])
        self.assertEqual(sorted(errors["bugs"]), ["gate_up", "rope"])
        for bug, error in errors["bugs"].items():
            self.assertGreater(error, _BUG_RATIO * errors["floor"], bug)


@_needs(_HAS_JAX, "JAX")
class TestMegakernelPaddedHeads(CustomTestCase):
    def test_zero_heads_keep_the_real_heads_bits(self):
        # 6 heads at 4 devices pad to 8 (2 a device, the bulk exchange): the
        # rows equal 6 heads' unpadded runs at 2 devices (3 a device) and 1
        # device bit for bit, and so does 6 heads padded to 12 at 4 devices.
        errors = _run_errors(
            ["--padded-heads", "6", "4:8,2:6,1:6,4:12"], devices=4, timeout=3600
        )
        first, *others = errors["runs"]
        self.assertTrue(first["finite"])
        self.assertLess(first["kernel"], _FLOOR_RATIO * errors["floor"])
        for run in others:
            self.assertEqual(run["differ"], 0, run)
            self.assertEqual(run["sha"], first["sha"], run)

    def test_padded_config_and_weights(self):
        # 56 heads: unchanged at 8, 4 and 2 devices, 64 at 16 (zero heads
        # after the real ones, which keep their columns).
        self.assertEqual(
            [pack.padded_heads(56, n) for n in (1, 2, 4, 8, 16)], [56] * 4 + [64]
        )
        arch = _arch(heads=6)
        (block,) = _blocks(arch, 1)
        config = _kernel_config(arch, 1)
        padded = pack.config_from_arch(arch, 1, 4)
        self.assertEqual(padded.heads, 8)
        tiles = pack.tile_widths(padded)
        wqkv = pack._packed_projection(block, "wqkv", padded, tiles)
        wo = pack._packed_projection(block, "wo", padded, tiles)
        real = pack._packed_projection(block, "wqkv", config, pack.tile_widths(config))
        self.assertEqual(tuple(wqkv.shape), (4, 256, 768))
        self.assertTrue(torch.equal(wqkv[:3], real))
        self.assertFalse(wqkv[3:].any())
        self.assertEqual(tuple(wo.shape[1:]), (8 * 128, 256))
        self.assertTrue(
            torch.equal(
                wo[:, : 6 * 128],
                pack._packed_projection(block, "wo", config, pack.tile_widths(config)),
            )
        )
        self.assertFalse(wo[:, 6 * 128 :].any())


# The served options at a small size: 2 devices of 256 rows, one head a
# device, 2 blocks (block 0 at a fixed max, block 1 online).
_SERVED_DEVICES = 2
_SERVED_ROWS = 256
# The small shape's structured tiling (op.STRUCTURED_TILINGS): 128-key tiles
# of one sub-block. The tiling bounds (TILING) cut them to 64-key tiles of
# 32-key fixed-max and 16-key online sub-blocks, which moves where a live
# length's structure starts.
_SERVED_TILING = dict(
    _SMALL_TILING, block_kv=128, block_kv_compute=128, block_kv_compute_online=128
)
_SERVED_BOUNDS = "block_kv=64+block_kv_compute=32+block_kv_compute_online=16"
# The newest 1-chip levers.
_SERVED_LEVERS = _COMMON_LEVERS | _NEWEST_LEVERS | {"wide_kv_online"}
# 383 live rows of 512: 63 real keys in the last key tile.
_SERVED_USED = 383
_SERVED_STEPS = 3


def _from_jax(array) -> torch.Tensor:
    import jax.numpy as jnp

    if array.dtype == jnp.bfloat16:
        return torch.from_numpy(np.asarray(array, np.float32)).to(_BF16)
    return torch.from_numpy(np.array(array))


def _served_small_errors(heads: int | None = None) -> dict:
    """The served options (_SERVED_*) through ``enable`` and one request of
    ``_SERVED_STEPS`` steps on the stack's forward, against sglang's blocks.

    The op is ``op.build_stack_op``'s own function (``op.stack_function``,
    its export stubbed) on a mesh of CPU devices in interpret mode, the small
    shape added to op's structured and lever shapes. This process is rank 0
    of ``_SERVED_DEVICES``: the op takes rank 0's rows and operands and runs
    every rank's (the same row-wise builders on the rest of the request), and
    the AdaLN shard's all-gather is emulated (rank 1's share from a copy of
    the projections). ``heads``: the model's (default one a device); heads
    that do not split over the devices run padded (pack.padded_heads)."""
    import functools
    import types

    import jax
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding

    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import tiling as tl

    devices, rows, used = _SERVED_DEVICES, _SERVED_ROWS, _SERVED_USED
    tokens, shape = devices * rows, (devices, _SERVED_ROWS)
    arch = _arch(heads=heads or devices)
    blocks = _blocks(arch, 2, norm_scales=(1.0, 3.0))
    originals = [_clone_block(block, arch) for block in blocks]
    projs = [_clone_block(block, arch).adaln_proj for block in blocks]
    model = _bare_model()
    model.arch = arch
    model.blocks = torch.nn.ModuleList(blocks)
    mesh = Mesh(np.asarray(jax.devices()[:devices]), ("sp",))
    interpret = pltpu.InterpretParams(detect_races=False, dma_execution_mode="on_wait")
    # One request: the same positions and AdaLN rows each step, new rows and
    # timesteps. The AdaLN rows as a t2va request's: text (row 4: tag 1,
    # timestep 1), audio (2: tag 2, timestep 0), video (3: tag 0, timestep 1),
    # so the video's phase C row tiles read one AdaLN row each.
    first = _request(arch, tokens, used)
    first["combined"] = torch.zeros(tokens, dtype=torch.long)
    first["combined"][:41] = 4
    first["combined"][41:101] = 2
    first["combined"][101:used] = 3
    requests = []
    for step in range(_SERVED_STEPS):
        new = _request(arch, tokens, used, seed=10 + step)
        names = ("x", "adaln_input", "adaln_input_fp32")
        requests.append({**first, **{name: new[name] for name in names}})
    current = {}

    def gather(local, out=None):
        """Every rank's share in rank order, of the input whose rank-0 share
        ``local`` is (the startup probe's or the current request's)."""
        table_shape = (
            projs[0].expand_ratio,
            projs[0].modality_num,
            projs[0].hidden_size,
        )
        inputs = [hook._shard_probe(projs[0])]
        if current:
            inputs.append(current["request"]["adaln_input"])
        for adaln_input in inputs:
            shares = []
            for rank in range(devices):
                start, end, per_rank = pack.adaln_block_range(len(projs), devices, rank)
                with torch.no_grad():
                    shares.append(
                        pack.adaln_share(
                            projs[start:end],
                            adaln_input,
                            per_rank=per_rank,
                            table_shape=table_shape,
                        )
                    )
            if torch.equal(shares[0].view(torch.int16), local.view(torch.int16)):
                got = torch.cat(shares)
                return got if out is None else out.copy_(got)
        raise AssertionError("not rank 0's share of the probe or the request")

    calls = []

    def export(name, function, *, mesh, input_partition_specs, output_partition_specs):
        structured = input_partition_specs[-1] is None
        specs = input_partition_specs[:-1] if structured else input_partition_specs
        jitted = jax.jit(function, static_argnums=(len(specs),) if structured else ())

        def run(*args):
            tensors, static = (args[:-1], args[-1:]) if structured else (args, ())
            request = current["request"]
            cos, sin = pack.rope_tables(
                request["cos_sin_cache"], arch.attention_head_dim
            )
            every = (request["x"], pack.table_onehot(request["combined"]), cos, sin)
            for mine, whole in zip(tensors[:4], every):
                assert torch.equal(mine, whole[:rows]), "not rank 0's operands"
            placed = [
                jax.device_put(_to_jax(tensor), NamedSharding(mesh, spec))
                for tensor, spec in zip((*every, *tensors[4:]), specs)
            ]
            out = jitted(*placed, *static)
            outs = [
                _from_jax(array)
                for array in (out if isinstance(out, tuple) else (out,))
            ]
            calls.append(
                dict(
                    name=name,
                    structure=static[0] if static else None,
                    rows=outs[0].float().numpy(),
                )
            )
            outs[0] = outs[0][:rows]
            return tuple(outs) if isinstance(out, tuple) else outs[0]

        return run

    real_plain, real_vouched = op.sharded_stack, op.sharded_vouched_stack

    def plain(mesh, config, tiling, interpret_=False, options=op.STACK_KWARGS):
        return real_plain(mesh, config, tiling, interpret, options)

    def vouched(
        mesh, config, tiling, margin, interpret_=False, options=op.STACK_KWARGS
    ):
        return real_vouched(mesh, config, tiling, margin, interpret, options)

    exporter = types.ModuleType("sglang_tpu.pallas_jax_op")
    exporter.cpu_export_jax_op = export
    group = SimpleNamespace(
        world_size=devices, rank_in_group=0, device_group=None, cpu_group=None
    )
    with contextlib.ExitStack() as stack:
        for patcher in (
            patch.object(
                op,
                "STRUCTURED_TILINGS",
                {shape: tl.Tiling(**_SERVED_TILING)},
            ),
            patch.object(
                op,
                "KV_GROUP_SHAPES",
                {lever: frozenset({shape}) for lever in op.KV_GROUP_SHAPES},
            ),
            patch.object(op, "sharded_stack", plain),
            patch.object(op, "sharded_vouched_stack", vouched),
            patch.object(
                op, "build_stack_op", functools.partial(op.build_stack_op, mesh=mesh)
            ),
            patch.dict(sys.modules, {"sglang_tpu.pallas_jax_op": exporter}),
            patch.object(hook, "unsupported_reason", return_value=None),
            patch.object(hook, "_world_size", return_value=devices),
            patch.object(hook, "_shard_group", return_value=group),
            patch.object(hook, "_all_gather_tables", gather),
            patch.object(hook, "_kernel_padding", None),
            patch.dict(hook._OPS, clear=True),
            _flags(_SERVED_LEVERS, _SERVED_BOUNDS, vouch=True, shard=True),
        ):
            stack.enter_context(patcher)
        assert hook.enable(model)
        (mk,) = model.blocks
        mk.begin_request("served")
        for step, request in enumerate(requests):
            current["request"] = request
            batch = SimpleNamespace(request_id="served")
            with set_forward_context(step, None, forward_batch=batch), torch.no_grad():
                mk(
                    request["x"][:rows],
                    adaln_input=request["adaln_input"],
                    combined_indices=request["combined"][:rows],
                    rope_cache=(request["cos_sin_cache"][:rows], torch.arange(rows)),
                    cu_seqlens=request["cu_seqlens"],
                    cu_seqlens_host=(0, used, tokens),
                    max_seqlen=used,
                    ulysses_active=True,
                )
        # The model's heads the last step vouched for (end_request drops them).
        vouched = int(mk._vouching.heads[:, : mk.real_heads].count_nonzero())
        tally = mk.end_request()

        def start(options):
            loops = _loops(mk.config, devices, rows, options)
            value = used
            while value > 1 and loops(value - 1) == loops(used):
                value -= 1
            return value

        want = start(mk.options)
        default = start(dataclasses.replace(mk.options, tiling_overrides=()))
        shard = mk.adaln_shard
        levers, overrides = sorted(mk.options.levers), mk.options.tiling_overrides
    kernel, floor = [], []
    for request, call in zip(requests, calls):
        truth = _eager_stack(originals, request, arch, fp32=True)[:used].numpy()
        served = _eager_stack(originals, request, arch, fp32=False)[:used].numpy()
        kernel.append(_rel(call["rows"][:used], truth))
        floor.append(_rel(served, truth))
    return {
        "levers": levers,
        "overrides": [list(pair) for pair in overrides],
        "names": sorted({call["name"] for call in calls}),
        "structures": [call["structure"] for call in calls],
        "want": want,
        "default": default,
        "sharded": [shard.first, shard.end, shard.per_rank],
        "tally": list(tally),
        "vouched": vouched,
        "heads": [mk.real_heads, mk.config.heads],
        "finite": all(bool(np.isfinite(call["rows"]).all()) for call in calls),
        "kernel": kernel,
        "floor": floor,
    }


@_needs(_HAS_JAX, "JAX")
class TestServedOptionsSmall(CustomTestCase):
    def test_the_served_options_match_sglang_blocks(self):
        # enable with the static structure, the newest levers, tiling bounds,
        # vouching and sharded AdaLN projections, then one request of three
        # steps through the stack's forward and op.build_stack_op's own
        # function (interpret mode, _served_small_errors): each step within
        # the bf16 floor of sglang's blocks.
        errors = _run_errors(["--served-small"], devices=_SERVED_DEVICES)
        self.assertEqual(errors["levers"], sorted(_SERVED_LEVERS))
        self.assertEqual(
            errors["names"],
            [
                "sglang_tpu_pallas::minimax_h3_stack_sp2_L2_vouch_structured_"
                + "_".join(sorted(_SERVED_LEVERS))
                + "_tiled"
            ],
        )
        # Rank 0 keeps block 0's projection, rank 1 block 1's.
        self.assertEqual(errors["sharded"], [0, 1, 1])
        # Every step runs the bounds' structure of the live length (the first
        # live length of its loops), not the default tiling's.
        self.assertEqual(errors["structures"], [errors["want"]] * _SERVED_STEPS)
        self.assertLess(errors["want"], _SERVED_USED)
        self.assertNotEqual(errors["default"], errors["want"])
        self.assertTrue(errors["finite"])
        # Steps after the first ran vouched heads at a fixed max.
        self.assertGreater(errors["tally"][1], 0)
        for step, (kernel, floor) in enumerate(zip(errors["kernel"], errors["floor"])):
            self.assertLess(kernel, _FLOOR_RATIO * floor, step)

    def test_the_served_options_with_padded_heads(self):
        # 3 heads at 2 devices pad to 4 (two a device; pack.padded_heads):
        # the served options through enable and the vouched, structured op,
        # each step within the bf16 floor of sglang's 3-head blocks.
        errors = _run_errors(["--served-small", "3"], devices=_SERVED_DEVICES)
        self.assertEqual(errors["heads"], [3, 4])
        self.assertEqual(errors["levers"], sorted(_SERVED_LEVERS))
        self.assertEqual(errors["structures"], [errors["want"]] * _SERVED_STEPS)
        self.assertTrue(errors["finite"])
        # The model's own heads (the zero head is always vouched) vouched and
        # ran at a fixed max.
        self.assertGreater(errors["vouched"], 0)
        self.assertGreater(errors["tally"][1], 0)
        for step, (kernel, floor) in enumerate(zip(errors["kernel"], errors["floor"])):
            self.assertLess(kernel, _FLOOR_RATIO * floor, step)


# ------------------------------------------- one program for every prompt


def _capture_op(config, devices: int, mesh, **options):
    """``op.build_stack_op``'s exported function and its export arguments."""
    from sglang_tpu import pallas_jax_op
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

    captured = {}

    def export(name, function, **kwargs):
        captured.update(name=name, function=function, **kwargs)
        return MagicMock(name=name)

    with patch.object(pallas_jax_op, "cpu_export_jax_op", export):
        op.build_stack_op(config, devices, mesh=mesh, **options)
    return captured


def _meta_operands(config, rows: int, text_len: int):
    """Rank 0's op arguments for a 1344x768x124 prompt (meta tensors, the hook's
    own builders): shapes and dtypes only."""
    _init_parallel()
    arch = MiniMaxH3DiTArchConfig()
    with torch.device("meta"):
        projs = [
            dit.MiniMaxH3AdalnProj(
                arch,
                arch.adaln_out_features,
                None,
                prefix=f"blocks.{index}.adaln_proj",
                expand_ratio=6,
                modality_num=MINIMAX_H3_ADALN_MODALITY_NUM,
            )
            for index in range(config.layers)
        ]
        stack = hook.H3MegakernelStack(
            _bare_model(),
            projs,
            _meta_packed_weights(config),
            None,
            config,
            devices=1,
            options=hook.Options(),
        )
        onehot, cos, sin, tables, used = stack.operands(
            torch.empty(2, arch.time_embed_dim, dtype=_BF16),
            torch.empty(rows, dtype=torch.long),
            torch.empty(rows, 6 * arch.rope_inv_freq_len, dtype=_BF16),
            torch.empty(3, dtype=torch.int32),
        )
        x = torch.empty(rows, config.hidden, dtype=_BF16)
    weights = [getattr(stack, name) for name in layout.WEIGHT_ORDER]
    return [x, onehot, cos, sin, tables, used, *weights]


def _meta_packed_weights(config):
    tiles = pack.tile_widths(config)
    layers, hidden, ffn = config.layers, config.hidden, config.ffn
    group = tiles["qkv_heads"]
    shapes = {
        "norm1": (layers, 1, hidden),
        "norm2": (layers, 1, hidden),
        "q_norm": (layers, 1, config.head_dim),
        "k_norm": (layers, 1, config.head_dim),
        "wqkv": (layers, config.heads // group, hidden, 3 * group * config.head_dim),
        "wo": (layers, hidden // tiles["out_cols"], config.width, tiles["out_cols"]),
        "w13": (layers, ffn // tiles["ffn_cols"], hidden, 2 * tiles["ffn_cols"]),
        "w2": (layers, hidden // tiles["down_cols"], ffn, tiles["down_cols"]),
    }
    return {
        name: torch.empty(shape, dtype=_BF16, device="meta")
        for name, shape in shapes.items()
    }


def _export_for_tpu7x(config, devices: int, rows: int, structure=None):
    """The export torch_tpu runs on the worker (pallas_jax_op) of the op at
    ``rows`` a device on ``devices`` tpu7x devices; ``structure``: of the
    structured op, with that static structure (its static argument)."""
    import jax
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from sglang_tpu import pallas_export
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

    topology = {8: "tpu7x:2x2x1", 4: "tpu7x:2x1x1", 2: "tpu7x:1x1x1"}[devices]
    mesh = Mesh(
        np.asarray(topologies.get_topology_desc(topology, "tpu").devices).reshape(
            devices
        ),
        ("sp",),
    )
    structured = structure is not None
    captured = _capture_op(config, devices, mesh, structured=structured)
    in_specs, out_spec = op.partition_specs()
    args = _meta_operands(config, rows, 40)
    placeholders = []
    for tensor, spec in zip(args, in_specs):
        shape = list(tensor.shape)
        if spec == P("sp"):
            shape[0] *= devices
        dtype = {_BF16: jax.numpy.bfloat16, torch.int32: jax.numpy.int32}[tensor.dtype]
        placeholders.append(
            jax.ShapeDtypeStruct(
                tuple(shape), dtype, sharding=NamedSharding(mesh, spec)
            )
        )
    jitted = jax.jit(
        captured["function"],
        static_argnums=(len(in_specs),) if structured else (),
        keep_unused=True,
        out_shardings=NamedSharding(mesh, out_spec),
    )
    with (
        patch.object(pallas_export, "get_torch_tpu_device_kind", return_value="TPU v7"),
        pallas_export.tpu_info_for_cpu_export(),
        jax._src.config.export_ignore_forward_compatibility(True),
    ):
        return jax.export.export(
            jitted,
            platforms=["tpu"],
            disabled_checks=[jax.export.DisabledSafetyCheck.custom_call("ALL")],
        )(*placeholders, *((structure,) if structured else ()))


@_needs(_HAS_JAX and _HAS_TORCH_TPU, "JAX and torch_tpu")
class TestOneProgramForEveryPrompt(CustomTestCase):
    def test_every_benchmark_prompt_has_one_kernel_key(self):
        # torch_tpu keys a registered kernel by its tensor arguments' shapes
        # and dtypes and its static arguments' values: the live length is a
        # [1] int32 tensor, never static, and every prompt pads to the same
        # rows, so all 21 prompts share one program.
        import inspect

        from jax.sharding import AbstractMesh
        from torch_tpu._internal.pallas import pallas as pallas_impl

        config = pack.config_from_arch(MiniMaxH3DiTArchConfig(), 50)
        captured = _capture_op(config, 8, AbstractMesh((8,), ("sp",)))
        self.assertEqual(
            captured["name"], "sglang_tpu_pallas::minimax_h3_stack_sp8_L50"
        )
        signature = inspect.signature(captured["function"], follow_wrapped=False)
        static = pallas_impl._infer_static_argnums(signature)
        self.assertEqual(static, ())
        self.assertEqual(list(signature.parameters)[5], "used")
        keys = set()
        with _padding_restored():
            hook._use_kernel_padding(8, config, hook.Options())
            for name, text_len in _SPEC_TEXT_TOKENS.items():
                seq_len = _spec_layout(text_len)["seq_len"]
                args = _meta_operands(config, seq_len // 8, text_len)
                keys.add(
                    pallas_impl._get_kernel_invocation_key(
                        captured["name"], args, {}, static
                    )
                )
        self.assertEqual(len(keys), 1, keys)
        (key,) = keys
        self.assertIn("torch.Size([4992, 5376])xtorch.bfloat16", key)
        self.assertIn("torch.Size([1])xtorch.int32", key)

    def test_every_benchmark_prompt_has_one_structured_kernel_key_a_shape(self):
        # The served configurations (vouched, with their levers and tiling
        # bounds) and the structured op alone at each structured row count:
        # the static structure is the op's last, static argument (a key
        # part); all 21 prompts pad to one row count and pass one structure,
        # and the vouched op's heads to try and tally are tensors of one
        # shape, so they share one program.
        import inspect

        from jax.sharding import AbstractMesh
        from torch_tpu._internal.pallas import pallas as pallas_impl

        cases = [
            (name, served[0], _served_options(name)) for name, served in _SERVED.items()
        ]
        cases += [
            (
                f"{devices} x {rows}",
                devices,
                hook.Options(structured=True, rows=(pad,) if pad else ()),
            )
            for devices, rows, pad in _STRUCTURED
        ]
        for name, devices, options in cases:
            config = pack.config_from_arch(MiniMaxH3DiTArchConfig(), 50, devices)
            vouched = options.vouch_margin is not None
            with self.subTest(name):
                captured = _capture_op(
                    config,
                    devices,
                    AbstractMesh((devices,), ("sp",)),
                    structured=True,
                    vouch_margin=options.vouch_margin,
                    levers=options.levers,
                    tiling_overrides=options.tiling_overrides,
                )
                signature = inspect.signature(
                    captured["function"], follow_wrapped=False
                )
                static = pallas_impl._infer_static_argnums(signature)
                tensors = 16 if vouched else 14
                self.assertEqual(static, (tensors,))
                self.assertEqual(list(signature.parameters)[tensors], "structure")
                keys, structures, local_rows = set(), set(), set()
                with _padding_restored():
                    hook._use_kernel_padding(devices, config, options)
                    stack = hook.H3MegakernelStack(
                        _bare_model(),
                        [],
                        _meta_packed_weights(config),
                        None,
                        config,
                        devices=devices,
                        options=options,
                    )
                    for text_len in _SPEC_TEXT_TOKENS.values():
                        packed = _spec_layout(text_len)
                        local = packed["seq_len"] // devices
                        structure = stack.structure(
                            tuple(packed["cu_seqlens"].tolist()), local
                        )
                        structures.add(structure)
                        local_rows.add(local)
                        args = _meta_operands(config, local, text_len)
                        if vouched:
                            vouching = stack._fresh_vouching(None)
                            args[6:6] = [vouching.heads, vouching.tally]
                        keys.add(
                            pallas_impl._get_kernel_invocation_key(
                                captured["name"], args + [structure], {}, static
                            )
                        )
                self.assertEqual(len(keys), 1, keys)
                (key,) = keys
                (structure,) = structures
                (local,) = local_rows
                self.assertGreater(structure, 0)
                self.assertIn(f"torch.Size([{local}, 5376])xtorch.bfloat16", key)
                if vouched:
                    self.assertIn("torch.Size([50, 56])xtorch.int32", key)
                    self.assertIn("torch.Size([2])xtorch.int32", key)
                # The last argument's part of the key: "<inputs>;<kwargs>".
                self.assertTrue(key.endswith(f",static_{structure};"), key[-80:])

    @_needs(_HAS_LIBTPU, "libtpu's compile-only tpu7x topology")
    def test_structured_op_lowers_for_tpu7x_at_4864_rows(self):
        # The structured op's export at 4,864 rows a device on 8 tpu7x
        # devices with the benchmark prompts' static structure: the structure is
        # no operand, the live length still is.
        config = pack.config_from_arch(MiniMaxH3DiTArchConfig(), 50)
        structure = op_module().static_structure(37_749, 8, 4864, config)
        exported = _export_for_tpu7x(config, 8, 4864, structure)
        text = exported.mlir_module()
        self.assertIn("minimax_h3_stack", text)
        start = text.index("func.func public @main(")
        signature = text[start : text.index("->", start)]
        self.assertIn("%arg5: tensor<1xi32>", signature)
        self.assertEqual(len(exported.in_avals), 14)

    @_needs(_HAS_LIBTPU, "libtpu's compile-only tpu7x topology")
    def test_lowers_for_tpu7x_at_1344x768x124(self):
        # The export torch_tpu runs on the worker (pallas_jax_op), at 4,992
        # rows a device on 8 tpu7x devices: the live length is the program's
        # [1] int32 argument, not a constant.
        config = pack.config_from_arch(MiniMaxH3DiTArchConfig(), 50)
        exported = _export_for_tpu7x(config, 8, 4992)
        text = exported.mlir_module()
        self.assertIn("tpu_custom_call", text)
        self.assertIn("minimax_h3_stack", text)
        # Argument 5 of the program is the live length.
        start = text.index("func.func public @main(")
        signature = text[start : text.index("->", start)]
        self.assertIn("%arg5: tensor<1xi32>", signature)
        self.assertEqual(len(exported.in_avals), 14)
        self.assertEqual(exported.in_avals[5].shape, (1,))


class TestFusedAdalnAndOperandReuse(CustomTestCase):
    def test_fuse_adaln_projs_matches_unfused_and_preserves_modules(self):
        _init_parallel()
        torch.manual_seed(0)
        arch = _arch()
        for layers in (2, 7):
            blocks = _blocks(arch, layers)
            projs = torch.nn.ModuleList([b.adaln_proj for b in blocks])
            orig_ids = [id(p) for p in projs]
            orig_numels = [p.linear.weight.numel() for p in projs]
            for timesteps in (1, 2, 5):
                adaln_in = torch.randn(
                    timesteps, arch.time_embed_dim, dtype=torch.bfloat16
                )
                with torch.no_grad():
                    want = pack.adaln_tables(list(projs), adaln_in)
                    fused = pack.fuse_adaln_projs(projs)
                    self.assertIsNotNone(fused)
                    got = pack.adaln_tables(projs, adaln_in)
                self.assertEqual(got.shape, want.shape)
                self.assertEqual(got.dtype, want.dtype)
                torch.testing.assert_close(got, want, rtol=1e-2, atol=1e-2)
            self.assertEqual([id(p) for p in projs], orig_ids)
            self.assertEqual([p.linear.weight.numel() for p in projs], orig_numels)
            # Idempotent and shares one backing storage across local weights.
            self.assertIs(pack.fuse_adaln_projs(projs), fused)
            self.assertEqual(
                len({p.linear.weight.untyped_storage().data_ptr() for p in projs}), 1
            )
        # Single projection is left unfused.
        single = torch.nn.ModuleList([_blocks(arch, 1)[0].adaln_proj])
        self.assertIsNone(pack.fuse_adaln_projs(single))

    def test_operands_reuses_within_request_including_inference_mode(self):
        _init_parallel()
        arch = _arch()
        blocks = _blocks(arch, 2)
        request = _request(arch, 128, 77)
        stack = hook.H3MegakernelStack(
            _bare_model(),
            [b.adaln_proj for b in blocks],
            {name: torch.zeros(1) for name in layout.WEIGHT_ORDER},
            None,
            _kernel_config(arch, 2),
            devices=1,
            options=hook.Options(),
        )
        with torch.inference_mode():
            inf_combined = request["combined"].clone()
            inf_rope = request["cos_sin_cache"].clone()
            inf_cu = request["cu_seqlens"].clone()
            inf_adaln = request["adaln_input"].clone()
            self.assertTrue(inf_rope.is_inference())
            stack.begin_request("req-1")
            try:
                oh1, c1, s1, _, u1 = stack.operands(
                    inf_adaln, inf_combined, inf_rope, inf_cu
                )
                self.assertEqual(stack._operand_reuse_hits, 0)
                oh2, c2, s2, _, u2 = stack.operands(
                    inf_adaln, inf_combined, inf_rope, inf_cu
                )
                self.assertIs(oh1, oh2)
                self.assertIs(c1, c2)
                self.assertIs(s1, s2)
                self.assertIs(u1, u2)
                self.assertEqual(stack._operand_reuse_hits, 3)
            finally:
                stack.end_request()
            # Cleared on end_request: no cross-request reuse.
            self.assertIsNone(stack._cached_onehot)
            self.assertIsNone(stack._cached_rope)
            self.assertIsNone(stack._cached_used)
            stack.begin_request("req-2")
            try:
                oh3, _, _, _, _ = stack.operands(
                    inf_adaln, inf_combined, inf_rope, inf_cu
                )
                self.assertIsNot(oh1, oh3)
                self.assertEqual(stack._operand_reuse_hits, 0)
            finally:
                stack.end_request()

        # In-place mutation of a normal (non-inference) tensor invalidates reuse.
        mut_combined = request["combined"].clone()
        stack.begin_request("req-3")
        try:
            with torch.no_grad():
                oh_a, *_ = stack.operands(
                    request["adaln_input"],
                    mut_combined,
                    request["cos_sin_cache"],
                    request["cu_seqlens"],
                )
                mut_combined[0] = (mut_combined[0] + 1) % 3
                oh_b, *_ = stack.operands(
                    request["adaln_input"],
                    mut_combined,
                    request["cos_sin_cache"],
                    request["cu_seqlens"],
                )
            self.assertIsNot(oh_a, oh_b)
            self.assertFalse(torch.equal(oh_a[0], oh_b[0]))
        finally:
            stack.end_request()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--small-errors"]:
        bugs = [bug for bug in sys.argv[4].split(",") if bug]
        print(
            json.dumps(_small_stack_errors(int(sys.argv[2]), sys.argv[3] == "1", bugs))
        )
    elif sys.argv[1:2] == ["--padded-heads"]:
        runs = [tuple(map(int, run.split(":"))) for run in sys.argv[3].split(",")]
        print(json.dumps(_padded_heads_outputs(int(sys.argv[2]), runs)))
    elif sys.argv[1:2] == ["--served-small"]:
        heads = int(sys.argv[2]) if len(sys.argv) > 2 else None
        print(json.dumps(_served_small_errors(heads)))
    else:
        unittest.main()
