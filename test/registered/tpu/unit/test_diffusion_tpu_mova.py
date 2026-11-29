# SPDX-License-Identifier: Apache-2.0
"""Tests for sglang_tpu's MOVA patches (sglang_tpu.multimodal_gen.mova) and
the MOVA denoising stage they run under."""

import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.multimodal_gen.configs.models.bridges.mova_dual_tower import (
    MOVADualTowerArchConfig,
    MOVADualTowerConfig,
)
from sglang.multimodal_gen.runtime import server_args as server_args_module
from sglang.multimodal_gen.runtime.distributed import parallel_state, sp_shard_utils
from sglang.multimodal_gen.runtime.distributed import utils as dist_utils
from sglang.multimodal_gen.runtime.layers.attention import layer as attention_layer
from sglang.multimodal_gen.runtime.layers.rotary_embedding import base as rope_base
from sglang.multimodal_gen.runtime.layers.rotary_embedding import utils as rope_utils
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.bridges import mova_dual_tower as bridges
from sglang.multimodal_gen.runtime.models.dits import mova_audio_dit as audio
from sglang.multimodal_gen.runtime.models.dits import mova_video_dit as video
from sglang.multimodal_gen.runtime.models.schedulers.flow_match_pair import (
    FlowMatchPairScheduler,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages import (
    mova as stage,
)
from sglang.multimodal_gen.test.single_test_file.component_accuracy.utils import (
    ensure_distributed_env_defaults,
)
from sglang.multimodal_gen.test.unit.conftest import _make_unit_server_args
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.multimodal_gen import mova, worker

# Nightly: the stage-a unit suite is at its time budget.
register_tpu_ci(est_time=15, suite="nightly-tpu-4-v7", nightly=True)


@contextlib.contextmanager
def _installed():
    with contextlib.ExitStack() as stack:
        for owner, name in (
            (rope_utils, "_apply_rotary_emb_complex"),
            (rope_base, "_apply_rotary_emb_complex"),
            (video.WanModel, "_init_freqs"),
            (audio.WanAudioModel, "_init_freqs"),
        ):
            stack.enter_context(patch.object(owner, name, getattr(owner, name)))
        mova.install()
        mova.install()  # idempotent
        yield


def _video_freqs(freqs, t, h, w):
    """The stage's per-token table: [t * h * w, 1, n] from the three axes."""
    return torch.cat(
        [
            freqs[0][:t].view(t, 1, 1, -1).expand(t, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(t, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(t, h, w, -1),
        ],
        dim=-1,
    ).reshape(t * h * w, 1, -1)


class TestMovaRope(CustomTestCase):
    def test_real_tables_rotate_as_the_complex_ones(self):
        head_dim, (t, h, w) = 128, (2, 3, 4)
        model = SimpleNamespace(freqs=None, dim=head_dim * 2, num_heads=2)
        complex_freqs = video.precompute_freqs_cis_3d(head_dim)
        gen = torch.Generator().manual_seed(0)
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            x = torch.randn(1, t * h * w, 2, head_dim, generator=gen).to(dtype)
            want = rope_utils._apply_rotary_emb_complex(
                x, _video_freqs(complex_freqs, t, h, w), dtype=torch.float64
            )
            with _installed():
                with patch.object(
                    video, "precompute_freqs_cis_3d", lambda d: complex_freqs
                ):
                    video.WanModel._init_freqs(model)
                self.assertFalse(any(f.is_complex() for f in model.freqs))
                got = rope_base._apply_rotary_emb_complex(
                    x, _video_freqs(model.freqs, t, h, w), dtype=torch.float64
                )
            model.freqs = None
            if dtype == torch.float32:
                torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)
            else:
                # One rounding from float32 against the stock's from float64.
                torch.testing.assert_close(
                    got.float(), want.float(), atol=2e-2, rtol=1e-2
                )
                self.assertLess((got != want).float().mean().item(), 1e-3)

    def test_complex_tables_keep_the_stock_path(self):
        x = torch.randn(1, 4, 2, 8)
        freqs = video.precompute_freqs_cis(8, 4).unsqueeze(1)
        with _installed():
            got = rope_base._apply_rotary_emb_complex(x, freqs, dtype=torch.float64)
        want = mova._STOCK_COMPLEX_ROPE(x, freqs, dtype=torch.float64)
        self.assertTrue(torch.equal(got, want))


class TestMovaCompile(CustomTestCase):
    def test_torch_compile_compiles_the_blocks(self):
        class Dit(torch.nn.Module):
            _compile_conditions = video.WanModel._compile_conditions
            _compile_regions_spmd_safe = False

            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4)])

        dit = Dit()
        denoise = stage.MOVADenoisingStage.__new__(stage.MOVADenoisingStage)
        # The denoising loop calls the blocks, never the DiT's own forward.
        args = SimpleNamespace(enable_torch_compile=True)
        denoise._maybe_enable_torch_compile(dit, args)
        self.assertIsNotNone(dit.blocks[0]._compiled_call_impl)
        self.assertIsNone(dit._compiled_call_impl)


class TestMovaCfgParallelBroadcast(CustomTestCase):
    def test_cfg_parallel_broadcast_keeps_each_ranks_scheduler(self):
        # The CFG-parallel executor pickles the batch minus these fields.
        batch = SimpleNamespace(num_inference_steps=4)
        timesteps = stage.MOVATimestepPreparationStage.__new__(
            stage.MOVATimestepPreparationStage
        )
        timesteps.scheduler = FlowMatchPairScheduler()
        timesteps.forward(batch, None)
        denoise = stage.MOVADenoisingStage.__new__(stage.MOVADenoisingStage)
        local = denoise.cfg_parallel_local_batch_fields(batch, None)
        for name in local:
            setattr(batch, name, None)
        dist_utils._dumps(batch)


class _Stop(Exception):
    pass


class _TimeEmbedding(torch.nn.Linear):
    fc_in = property(lambda self: self)


class _TimeProjection(torch.nn.Module):
    def forward(self, t):
        return t.repeat(1, 6), None


def _tiny_dit(freqs, patchify):
    """The parts of a MOVA DiT that inference_single_step reads before the blocks."""
    return SimpleNamespace(
        dim=8,
        freq_dim=8,
        freqs=freqs,
        _init_freqs=lambda: None,
        time_embedding=_TimeEmbedding(8, 8),
        time_projection=_TimeProjection(),
        text_embedding=lambda context: context,
        patchify=patchify,
    )


class TestMovaBlockInputsAreRankInvariant(CustomTestCase):
    def test_every_rank_feeds_blocks_offset_zero_shards(self):
        # 2 x 3 x 3 = 18 video tokens and 7 audio tokens at SP 4: 5 and 2 per
        # rank, the last rank's shards end in pad rows.
        world_size, (t, h, w), f = 4, (2, 3, 3), 7
        freqs = video.precompute_freqs_cis_3d(12)
        video_dit = _tiny_dit(
            freqs, lambda x: (x.flatten(2).transpose(1, 2), x.shape[2:])
        )
        audio_dit = _tiny_dit(freqs, lambda x, _: (x.transpose(1, 2), x.shape[2:]))
        latents, audio_latents = torch.randn(1, 4, t, h, w), torch.randn(1, 4, f)
        full = {
            "visual_x": latents.flatten(2).transpose(1, 2),
            "audio_x": audio_latents.transpose(1, 2),
            "visual_freqs": _video_freqs(freqs, t, h, w).unsqueeze(0),
            "audio_freqs": torch.cat([x[:f] for x in freqs], -1).view(1, f, 1, -1),
        }
        layouts = []
        for rank in range(world_size):
            denoise = stage.MOVADenoisingStage.__new__(stage.MOVADenoisingStage)
            denoise.audio_dit = audio_dit
            denoise.dual_tower_bridge = SimpleNamespace(
                build_aligned_freqs=lambda **kwargs: (None, None)
            )
            denoise._rope_freqs_cache_key = None
            fed = {}

            def record(**kwargs):
                fed.update(kwargs)
                raise _Stop

            denoise.forward_dual_tower_dit = record
            with (
                patch.object(
                    sp_shard_utils, "get_sp_world_size", return_value=world_size
                ),
                patch.object(sp_shard_utils, "get_sp_parallel_rank", return_value=rank),
                self.assertRaises(_Stop),
            ):
                denoise.inference_single_step(
                    video_dit,
                    latents,
                    audio_latents,
                    None,
                    torch.randn(1, 5, 8),
                    torch.tensor([900.0]),
                    torch.tensor([800.0]),
                    24,
                )
            layout = []
            for name, tensor in full.items():
                # Sequence on dim 1, zero-padded at its tail.
                local_len = -(-tensor.shape[1] // world_size)
                pad = tensor.new_zeros(
                    1, local_len * world_size - tensor.shape[1], *tensor.shape[2:]
                )
                padded = torch.cat([tensor, pad], dim=1)
                want = padded[:, rank * local_len : (rank + 1) * local_len]
                got = fed[name] if name.endswith("_x") else fed[name].unsqueeze(0)
                msg = f"{name} on rank {rank}"
                self.assertTrue(torch.equal(got, want), msg)
                self.assertEqual(fed[name].storage_offset(), 0, msg)
                self.assertTrue(fed[name].is_contiguous(), msg)
                layout.append((fed[name].shape, fed[name].stride()))
            layouts.append(layout)
        for rank in range(world_size):
            self.assertEqual(layouts[rank], layouts[0], f"rank {rank}")


def _tiny_bridge():
    arch = MOVADualTowerArchConfig(
        visual_layers=2,
        audio_layers=2,
        visual_hidden_dim=64,
        audio_hidden_dim=32,
        head_dim=16,
    )
    bridge = bridges.DualTowerConditionalBridge(
        config=MOVADualTowerConfig(arch_config=arch), hf_config={}
    ).eval()
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for param in bridge.parameters():
            param.copy_(torch.randn(param.shape, generator=gen) * 0.3)
    return bridge


@contextlib.contextmanager
def _sp2_without_exchange():
    """Ulysses 2 for USPAttention, with every SP exchange failing."""

    def exchange(*args, **kwargs):
        raise AssertionError("SP exchange")

    with (
        patch.object(attention_layer, "get_sequence_parallel_world_size", lambda: 2),
        patch.object(attention_layer, "get_ulysses_parallel_world_size", lambda: 2),
        patch.object(attention_layer, "_usp_input_all_to_all_qkv", exchange),
    ):
        yield


class TestMovaBridgeUnderSP(CustomTestCase):
    """Under SP the audio-to-video keys are every rank's real audio rows."""

    # 8 video tokens; 5 audio tokens, which end in a pad row at SP 2.
    GRID, AUDIO_LEN = (2, 2, 2), 5

    def setUp(self):
        self._previous_args = server_args_module._global_server_args
        server_args_module.set_global_server_args(_make_unit_server_args())
        if not parallel_state.model_parallel_is_initialized():
            ensure_distributed_env_defaults()
            with patch.object(worker, "install_runtime_patches"):
                parallel_state.maybe_init_distributed_environment_and_model_parallel(
                    tp_size=1, sp_size=1
                )

    def tearDown(self):
        server_args_module.set_global_server_args(self._previous_args)

    def test_replicated_audio_attends_without_sp(self):
        # At Ulysses 2, each rank's video rows attended to the whole real audio
        # match the full-sequence bridge on those rows, with no SP exchange.
        bridge = _tiny_bridge()
        gen = torch.Generator().manual_seed(1)
        visual = torch.randn(1, 8, 64, generator=gen)
        audio_x = torch.randn(1, self.AUDIO_LEN, 32, generator=gen)
        x_freqs, y_freqs = (
            bridges.rope_cos_sin_cache(f)
            for f in bridge.build_aligned_freqs(
                24, self.GRID, self.AUDIO_LEN, "cpu", torch.float32
            )
        )
        with set_forward_context(current_timestep=0, attn_metadata=None):
            with torch.no_grad():
                want, _ = bridge(0, visual, audio_x, x_freqs=x_freqs, y_freqs=y_freqs)
                with _sp2_without_exchange():
                    for rows in (slice(0, 4), slice(4, 8)):
                        got = bridge.apply_conditional_control(
                            0,
                            "a2v",
                            visual[:, rows],
                            audio_x,
                            x_freqs=x_freqs[rows],
                            y_freqs=y_freqs,
                            condition_replicated=True,
                        )
                        torch.testing.assert_close(got, want[:, rows])

    def test_stage_passes_every_ranks_real_audio(self):
        audio_x = torch.randn(1, self.AUDIO_LEN, 32)
        calls = []

        class Bridge:
            build_aligned_freqs = _tiny_bridge().build_aligned_freqs

            def should_interact(self, layer_idx, direction):
                return True

            def __call__(self, layer_idx, visual_x, audio_x, **kwargs):
                calls.append(kwargs)
                return visual_x, audio_x

        identity = [lambda x, *args, **kwargs: x] * 2
        freqs = video.precompute_freqs_cis_3d(12)
        dit = SimpleNamespace(blocks=identity, freqs=freqs, _init_freqs=lambda: None)
        denoise = stage.MOVADenoisingStage.__new__(stage.MOVADenoisingStage)
        denoise.dual_tower_bridge = Bridge()
        denoise.audio_dit = dit
        denoise._rope_freqs_cache_key = None

        with (
            patch.object(stage, "get_sp_world_size", return_value=2),
            patch.object(sp_shard_utils, "get_sp_world_size", return_value=2),
            patch.object(sp_shard_utils, "get_sp_parallel_rank", return_value=1),
            # The gathered audio: every rank's rows less the pad row.
            patch.object(stage, "gather_seq", lambda x, n: audio_x[:, :n]),
        ):
            tables = denoise._rope_freqs(
                dit, self.GRID, self.AUDIO_LEN, 24, torch.float32, torch.device("cpu")
            )
            denoise.forward_dual_tower_dit(
                visual_dit=dit,
                visual_x=torch.randn(1, 4, 64),
                audio_x=audio_x[:, 3:],
                visual_context=None,
                audio_context=None,
                visual_t_mod=None,
                audio_t_mod=None,
                visual_freqs=tables[0],
                audio_freqs=tables[1],
                visual_bridge_freqs=tables[2],
                audio_bridge_freqs=tables[3],
                grid_size=self.GRID,
                full_audio_seq_len=self.AUDIO_LEN,
                replicated_audio_bridge_freqs=tables[4],
            )
        full = [
            bridges.rope_cos_sin_cache(f)
            for f in Bridge.build_aligned_freqs(
                24, self.GRID, self.AUDIO_LEN, dtype=torch.float32
            )
        ]
        self.assertEqual(len(calls), 2)
        for kwargs in calls:
            self.assertTrue(torch.equal(kwargs["replicated_audio"], audio_x))
            self.assertTrue(torch.equal(kwargs["replicated_audio_freqs"], full[1]))
            # The sharded tables stay with the sharded rows (rank 1 of 2).
            self.assertTrue(torch.equal(kwargs["x_freqs"], full[0][4:]))

    def test_uneven_video_split_fails_verification(self):
        denoise = stage.MOVADenoisingStage.__new__(stage.MOVADenoisingStage)
        denoise.video_dit = SimpleNamespace(patch_size=(1, 2, 2))
        tensor = torch.zeros(1)
        batch = SimpleNamespace(
            y=tensor,
            paired_timesteps=tensor,
            # 2 x 2 x 3 = 12 video tokens.
            latents=torch.zeros(1, 4, 2, 4, 6),
            audio_latents=tensor,
            prompt_embeds=[tensor],
            negative_prompt_embeds=[tensor],
            do_classifier_free_guidance=True,
            num_inference_steps=2,
            guidance_scale=5.0,
            guidance_rescale=0.0,
        )
        for sp, failed in ((1, []), (4, []), (8, ["video_tokens"])):
            with patch.object(stage, "get_sp_world_size", return_value=sp):
                result = denoise.verify_input(batch, None)
            self.assertEqual(result.get_failed_fields(), failed, f"SP {sp}")


if __name__ == "__main__":
    import unittest

    unittest.main()
