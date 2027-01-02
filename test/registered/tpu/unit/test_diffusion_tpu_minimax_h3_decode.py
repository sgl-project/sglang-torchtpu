# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the MiniMax-H3 flat unit schedule (sglang_tpu minimax_h3/decode.py),
the decode stage's streamed MP4 on those ranks, and the MiniMax-H3-Image tile
split and row assembly (minimax_h3/image_vae.py).

Ranks run as threads joined by in-process collectives, each with its own copy
of the VAE and the stage, as each worker process holds its own.
"""

import contextlib
import copy
import filecmp
import os
import shutil
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

# Host-CPU tests: in the TPU image the diffusion platform and JAX would
# otherwise select the TPU.
os.environ.setdefault("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import av
import torch

from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import (
    MiniMaxH3PipelineConfig,
)
from sglang.multimodal_gen.configs.task_type import DataType
from sglang.multimodal_gen.runtime import distributed as sgl_distributed
from sglang.multimodal_gen.runtime.entrypoints import utils as entry_utils
from sglang.multimodal_gen.runtime.managers import gpu_worker
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3 import (
    MiniMaxH3ImageVAE,
    MiniMaxH3VideoVAE,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_audio_vae import (
    DacAudioVAE,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae import klvae
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.klvae import (
    AutoencoderKLLegacy,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages import encode_while_decoding
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
    MINIMAX_H3_DENOISE_STATE_EXTRA_KEY,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages import (
    decoding,
)
from sglang.multimodal_gen.runtime.utils.torch_compile import (
    ActiveTargetCompiledCallable,
)
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(
    est_time=150,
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
from sglang_tpu.multimodal_gen.minimax_h3 import decode as hd  # noqa: E402
from sglang_tpu.multimodal_gen.minimax_h3 import image_vae as hi  # noqa: E402

STOCK_DECODE_TEMPORAL = MiniMaxH3VideoVAE.decode_temporal


def _tiny_video_vae(
    num_layers: int = 1, dim_head: int = 16, heads: int = 2
) -> MiniMaxH3VideoVAE:
    """The H3 video VAE's temporal/tiling recipe on a small ViT decoder."""
    torch.manual_seed(0)
    vae = AutoencoderKLLegacy(
        in_channels=3,
        out_ch=3,
        ch=32,
        embed_dim=24,
        z_channels=24,
        use_3d_conv=True,
        ch_mult=[1, 1, 1, 1, 1, 1],
        space_down=[2, 2, 2, 2, 1, 1],
        space_up=[1, 2, 2, 2, 2, 1],
        time_down=[1, 2, 2, 1, 1, 1],
        padding_mode="reflect",
        use_t_isolated_gn=True,
        causal_encoder=True,
        causal_decoder=False,
        use_vit_decoder=True,
        vit_decoder_kwargs=dict(
            dim_head=dim_head,
            ffn_activation_fn="silu",
            ffn_use_gated=True,
            heads=heads,
            norm_affine=True,
            norm_type="rms_norm",
            num_layers=num_layers,
            qk_norm_affine=False,
            qk_norm_type="rms_norm",
            rope_dim_ratio=0.75,
            rope_theta=100.0,
        ),
        clip_length=17,
        token_drop=3,
        encoder_tiling=True,
        decoder_tiling=True,
        parallel_tiling=True,
        tile_size=256,
        tile_overlap_min=64,
    ).eval()
    with torch.no_grad():
        for block in vae.decoder.transformer_blocks:
            block.scale1.fill_(0.3)
            block.scale2.fill_(0.3)
    # The decode stage's video VAE class, which the platform installs on.
    vae.__class__ = MiniMaxH3VideoVAE
    return vae


def _tiny_image_vae() -> MiniMaxH3ImageVAE:
    """The H3-Image VAE's tiled decode (2D ViT decoder, 256 px tiles, 64 px
    minimum overlap, 64 tiles a call under the gate) on a small decoder."""
    torch.manual_seed(0)
    vae = AutoencoderKLLegacy(
        in_channels=3,
        out_ch=3,
        ch=32,
        embed_dim=24,
        z_channels=24,
        use_3d_conv=True,
        ch_mult=[1, 1, 1, 1, 1, 1],
        space_down=[2, 2, 2, 2, 1, 1],
        space_up=[1, 2, 2, 2, 2, 1],
        time_down=[1, 2, 2, 1, 1, 1],
        padding_mode="reflect",
        use_t_isolated_gn=True,
        causal_encoder=True,
        causal_decoder=False,
        use_vit_decoder=True,
        vit_decoder_2d=True,
        vit_decoder_kwargs=dict(
            dim_head=16,
            ffn_activation_fn="silu",
            ffn_use_gated=True,
            heads=2,
            norm_affine=True,
            norm_type="rms_norm",
            num_layers=1,
            qk_norm_affine=False,
            qk_norm_type="rms_norm",
            rope_dim_ratio=0.5,
            rope_theta=100.0,
        ),
        clip_length=17,
        token_drop=0,
        encoder_tiling=True,
        decoder_tiling=True,
        parallel_tiling=False,
        decoder_tile_batch=64,
        tile_size=256,
        tile_overlap_min=64,
    ).eval()
    with torch.no_grad():
        for block in vae.decoder.transformer_blocks:
            block.scale1.fill_(0.3)
            block.scale2.fill_(0.3)
    vae.__class__ = MiniMaxH3ImageVAE
    # What MiniMaxH3VideoVAE / MiniMaxH3ImageVAE.__init__ add for the
    # released config (use_parallel_tiling on, vae_parallel_tiling 0).
    vae.sglang_config = SimpleNamespace(use_parallel_tiling=True)
    vae.use_parallel_decode = True
    vae.parallel_decode_mode = "tiled"
    vae._sgl_gate = vae.decode_fast_path_gate = VaeFastPathGate()
    return vae


def _tiny_audio_vae() -> DacAudioVAE:
    torch.manual_seed(1)
    return DacAudioVAE(
        encoder_dim=8,
        encoder_rates=[2, 4, 4, 5, 5],
        latent_dim=64,
        decoder_dim=128,
        decoder_rates=[5, 5, 2, 2, 2, 2, 2],
        sample_rate=32000,
        vae_latent_channels=32,
        attn_proj=True,
        decoder_type="bigvgan",
    ).eval()


class _World:
    """Threads as ranks of one process group, with blocking collectives."""

    def __init__(self, world: int):
        self.world = world
        self.local = threading.local()
        self.cond = threading.Condition()
        self.generation = 0
        self.arrived = 0
        self.failed = False
        self.slots: list = [None] * world
        self.results: dict[int, list] = {}
        self.group = _Group(self)

    @property
    def rank(self) -> int:
        return self.local.rank

    def exchange(self, value):
        with self.cond:
            if self.failed:
                raise RuntimeError("a peer rank failed")
            generation = self.generation
            self.slots[self.rank] = value
            self.arrived += 1
            if self.arrived == self.world:
                self.results[generation] = list(self.slots)
                self.slots = [None] * self.world
                self.arrived = 0
                self.generation += 1
                self.cond.notify_all()
            while self.generation == generation:
                if self.failed:
                    raise RuntimeError("a peer rank failed")
                self.cond.wait()
            return self.results[generation]

    def fail(self) -> None:
        with self.cond:
            self.failed = True
            self.cond.notify_all()

    def run(self, fn):
        outputs: list = [None] * self.world
        errors: list = [None] * self.world

        def body(rank):
            self.local.rank = rank
            torch.set_num_threads(1)
            try:
                outputs[rank] = fn(rank)
            except BaseException as exc:  # surfaced to the caller
                errors[rank] = exc
                self.fail()

        threads = [threading.Thread(target=body, args=(r,)) for r in range(self.world)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        return outputs, errors

    @contextlib.contextmanager
    def installed(self):
        world = self
        with contextlib.ExitStack() as stack:
            for module in (sgl_distributed, decoding, encode_while_decoding):
                for name, value in (
                    ("model_parallel_is_initialized", lambda: True),
                    ("get_replica_group", lambda: world.group),
                ):
                    if hasattr(module, name):
                        stack.enter_context(patch.object(module, name, value))
            for module, name, value in (
                (
                    sgl_distributed,
                    "get_decode_parallel_group_coordinator",
                    lambda: world.group,
                ),
                (sgl_distributed, "get_decode_parallel_rank", lambda: world.rank),
                (klvae, "get_tile_parallel_state", lambda: (world.rank, world.world)),
                (
                    klvae,
                    "get_decode_parallel_group_coordinator",
                    lambda: world.group,
                ),
            ):
                stack.enter_context(patch.object(module, name, value))
            yield self


class _Group:
    def __init__(self, world: _World):
        self._world = world
        self.ranks = list(range(world.world))
        self.world_size = world.world

    @property
    def rank_in_group(self) -> int:
        return self._world.rank

    def all_gather(self, tensor, dim=0, separate_tensors=False):
        parts = [part.clone() for part in self._world.exchange(tensor)]
        return parts if separate_tensors else torch.cat(parts, dim=dim)

    def broadcast_object(self, obj=None, src=0):
        return self._world.exchange(obj)[src]

    def broadcast_tensor_dict(self, tensor_dict=None, src=0):
        values = self._world.exchange(tensor_dict)[src]
        if self._world.rank == src:
            return tensor_dict
        return {
            key: value.clone() if isinstance(value, torch.Tensor) else value
            for key, value in values.items()
        }


def _installed_decode(vae, z, world, *, on_frames=None, autocast_dtype=None, flat=True):
    """Every rank's output and VAE of an installed VAE's decode_temporal (the
    platform path), ranks as threads; ``on_frames(rank, vae)`` gives a rank's
    callback."""
    assert (hd.plan_units(vae, z, world) is not None) == flat
    copies = [copy.deepcopy(vae) for _ in range(world)]
    for copy_ in copies:
        hd.install(copy_)
    world_ = _World(world)

    def rank_decode(rank):
        callback = on_frames and on_frames(rank, copies[rank])
        with (
            torch.no_grad(),
            torch.autocast(
                "cpu",
                dtype=autocast_dtype or torch.bfloat16,
                enabled=bool(autocast_dtype),
            ),
        ):
            return copies[rank].decode_temporal(z, on_frames=callback)

    with world_.installed():
        outputs, errors = world_.run(rank_decode)
    for error in errors:
        if error is not None:
            raise error
    return outputs, copies


class TestPlanWaves(CustomTestCase):
    def _check_cover(self, waves, num_units, world):
        seen = []
        for wave in waves:
            owners = wave.owners()
            self.assertEqual(len(owners), wave.stop - wave.start)
            self.assertEqual(sum(wave.counts), wave.stop - wave.start)
            for rank in range(world):
                self.assertEqual(owners.count(rank), wave.counts[rank])
            seen.extend(range(wave.start, wave.stop))
        self.assertEqual(seen, list(range(num_units)))

    def test_waves_are_about_a_clip_dealt_in_turn(self):
        self.assertEqual(
            [(w.start, w.stop) for w in hd.plan_waves(168, 28, 8)],
            [(0, 32), (32, 64), (64, 96), (96, 128), (128, 160), (160, 168)],
        )
        # A tail shorter than one unit a rank joins the wave before it.
        self.assertEqual(
            [(w.start, w.stop) for w in hd.plan_waves(9, 3, 4)], [(0, 4), (4, 9)]
        )
        for num_units, tiles, world in ((168, 28, 8), (196, 28, 8), (9, 3, 4)):
            waves = hd.plan_waves(num_units, tiles, world)
            self._check_cover(waves, num_units, world)
            for wave in waves:
                for rank in range(world):
                    self.assertEqual(
                        wave.units_of(rank),
                        list(range(wave.start + rank, wave.stop, world)),
                    )

    def test_1344x768x124_deals_the_even_share(self):
        # 7 clips x 28 tiles: 25 units at most on 8 ranks (stock: 7 x 4 = 28),
        # 49 on 4 and 98 on 2, the even shares.
        for world, totals in (
            (8, [25, 25, 25, 25, 24, 24, 24, 24]),
            (4, [49] * 4),
            (2, [98] * 2),
        ):
            waves = hd.plan_waves(196, 28, world)
            self._check_cover(waves, 196, world)
            got = [sum(w.counts[r] for w in waves) for r in range(world)]
            self.assertEqual(got, totals)
        # On 2 ranks a wave is a clip and each rank's units are the stock
        # schedule's (tiles r, r + 2, ...), in its order.
        for wave in hd.plan_waves(196, 28, 2):
            self.assertEqual(wave.stop - wave.start, 28)
            self.assertEqual(
                wave.units_of(1), list(range(wave.start + 1, wave.stop, 2))
            )

    def test_the_output_rank_takes_the_free_slots(self):
        # 1344x768x124 on 8 ranks: the last wave's 4 free slots take a unit of
        # waves 1-4 from the output rank (25 -> 21 units); 4 and 2 ranks have
        # no free slot. No wave gets wider and every clip completes in its wave.
        def completing(waves, tiles):
            ends = range(tiles - 1, waves[-1].stop, tiles)
            return [next(i for i, w in enumerate(waves) if e < w.stop) for e in ends]

        for num_units, tiles, world in ((196, 28, 8), (196, 28, 4), (18, 9, 4)):
            base = hd.plan_waves(num_units, tiles, world)
            for out_rank in (0, world - 1):
                waves = hd.plan_waves(num_units, tiles, world, out_rank)
                self._check_cover(waves, num_units, world)
                widths = [max(w.counts) for w in waves]
                self.assertEqual(widths, [max(w.counts) for w in base])
                self.assertEqual(completing(waves, tiles), completing(base, tiles))
        waves = hd.plan_waves(196, 28, 8, 3)
        self.assertEqual([w.stop - w.start for w in waves], [32, 31, 31, 31, 31, 40])
        self.assertEqual([w.counts[3] for w in waves], [4, 3, 3, 3, 3, 5])
        self.assertEqual(hd.plan_waves(196, 28, 4, 0), hd.plan_waves(196, 28, 4))
        # Waves 1 and 2 giving up a unit would move clip 3's end to wave 3.
        self.assertEqual(hd.plan_waves(30, 6, 4, 0), hd.plan_waves(30, 6, 4))

    def test_the_output_rank_is_an_index_into_the_decode_group(self):
        # A decode group of global ranks 4..7 (a second data-parallel replica):
        # the replica's rank 0 maps to its index in the group.
        group = SimpleNamespace(ranks=[4, 5, 6, 7])
        for owner, index in ((4, 0), (6, 2)):
            replica = SimpleNamespace(ranks=[owner])
            with patch.object(sgl_distributed, "get_replica_group", lambda: replica):
                self.assertEqual(hd._output_rank(group), index)

    def test_rejects_what_cannot_be_dealt(self):
        with self.assertRaises(ValueError):
            hd.plan_waves(10, 3, 1)
        with self.assertRaises(ValueError):
            hd.plan_waves(3, 3, 4)


class TestFlatDecode(CustomTestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.vae = _tiny_video_vae()

    def _reference(self, z, autocast_dtype=None, on_frames=None):
        with (
            torch.no_grad(),
            torch.autocast(
                "cpu",
                dtype=autocast_dtype or torch.bfloat16,
                enabled=bool(autocast_dtype),
            ),
        ):
            return STOCK_DECODE_TEMPORAL(self.vae, z, on_frames=on_frames)

    def test_bit_identical_to_stock_decode(self):
        torch.manual_seed(3)
        # 12 latent frames: 2 clips, 16x40: 1x3 tiles; 13: a padded third clip.
        for shape, worlds in (
            ((1, 24, 12, 16, 40), (2, 3, 4, 6)),
            ((1, 24, 13, 20, 24), (2, 4)),
        ):
            z = torch.randn(shape)
            reference = self._reference(z)
            for world in worlds:
                for rank, output in enumerate(_installed_decode(self.vae, z, world)[0]):
                    self.assertTrue(
                        torch.equal(output, reference),
                        f"{shape} world={world} rank={rank}",
                    )

    def test_1344x768x124_geometry(self):
        # Latent 37 x 48 x 84 gives 7 clips x 4x7 tiles = 196 units of one
        # shape (planned only: eight decoded copies do not fit a CPU test).
        plan = hd.plan_units(self.vae, torch.zeros(1, 24, 37, 48, 84), 8)
        self.assertEqual(
            (plan.num_clips, plan.tiles_per_clip, len(plan.units)), (7, 28, 196)
        )
        self.assertEqual(tuple(plan.units[0].shape), (1, 24, 7, 16, 16))

    def test_seven_clips_under_autocast_and_list_assembly(self):
        # The temporal structure of 124 frames (7 clips) on a 2-tile canvas,
        # through the streaming and the list assembly of decode_temporal.
        torch.manual_seed(4)
        z = torch.randn(1, 24, 37, 16, 24)
        for stream in ("1", "0"):
            with patch.dict(
                os.environ, {"MINIMAX_H3_VAE_DECODER_STREAM_TEMPORAL_CAT": stream}
            ):
                reference = self._reference(z, torch.bfloat16)
                outputs, _ = _installed_decode(
                    self.vae, z, 5, autocast_dtype=torch.bfloat16
                )
            self.assertEqual(reference.shape[2], 124)
            for rank, output in enumerate(outputs):
                self.assertTrue(torch.equal(output, reference), (stream, rank))

    def test_installed_decode_keeps_on_frames(self):
        torch.manual_seed(5)
        z = torch.randn(1, 24, 13, 16, 40)
        stock_frames, frames, first = [], [[] for _ in range(3)], {}
        reference = self._reference(z, on_frames=stock_frames.append)

        def on_frames(rank, vae):
            def callback(f):
                state = vae._tpu_flat_state
                first.setdefault(rank, (state.wave, len(state.waves)))
                frames[rank].append(f)

            return callback

        outputs, copies = _installed_decode(self.vae, z, 3, on_frames=on_frames)
        for rank in range(3):
            self.assertTrue(torch.equal(outputs[rank], reference), rank)
            # Waves decode as the clips need them: not all before the first frames.
            decoded, planned = first[rank]
            self.assertLess(decoded, planned)
            # The stock streaming decode hands over every frame once, in order.
            self.assertEqual(
                [f.shape for f in frames[rank]], [f.shape for f in stock_frames]
            )
            self.assertTrue(torch.equal(torch.cat(frames[rank], dim=2), reference))
            # The instance answers its tiles only during its own decode.
            self.assertIsNone(copies[rank]._tpu_flat_state)

    def test_more_ranks_than_a_clip_has_tiles(self):
        # 2 clips x 2x3 tiles on 8 ranks: the stock tiled decode asks each rank
        # for all of a clip's tiles and skips its gather. The flat state must
        # still drop each clip's tiles before the clip's frames go out, as on
        # 2 ranks, where the gather takes them.
        torch.manual_seed(8)
        z = torch.randn(1, 24, 12, 20, 40)
        reference = self._reference(z)
        for world in (8, 2):
            held = []

            def watch(rank, vae):
                return lambda frames: held.append(vae._tpu_flat_state.tiles)

            outputs, _ = _installed_decode(self.vae, z, world, on_frames=watch)
            for rank, output in enumerate(outputs):
                self.assertTrue(torch.equal(output, reference), (world, rank))
            self.assertTrue(held)
            self.assertTrue(all(t is None for t in held), f"world={world} kept tiles")

    def test_stock_path_where_the_flat_schedule_does_not_apply(self):
        z = torch.randn(1, 24, 12, 16, 40)
        self.assertIsNone(hd.plan_units(self.vae, z, 1))
        self.assertIsNone(hd.plan_units(self.vae, z, 7))  # 6 units < 7 ranks
        for attr in ("isolated_first_frame", "isolated_last_frame"):
            with patch.object(self.vae, attr, True):
                self.assertIsNone(hd.plan_units(self.vae, z, 2), attr)
        for caps in ((0, 1), (2, 1), (1, 2)):  # the stock decode's own batching
            with patch.object(self.vae, "_batch_caps", lambda caps=caps: caps):
                self.assertIsNone(hd.plan_units(self.vae, z, 2), caps)
        with patch.object(self.vae, "parallel_tiling", False):
            self.assertIsNone(hd.plan_units(self.vae, z, 2))
        # Installed VAEs run the stock decode, their tile methods passing through
        # to the stock ones: alone (no process group), and on 2 ranks where the
        # plan does not apply (an isolated last frame).
        vae = copy.deepcopy(self.vae)
        hd.install(vae)
        with patch.object(hd, "FlatDecodeState", side_effect=AssertionError("flat")):
            with torch.no_grad():
                outputs = [vae.decode_temporal(z)]
            reference = self._reference(z)
            with patch.object(self.vae, "isolated_last_frame", True):
                outputs += _installed_decode(self.vae, z, 2, flat=False)[0]
                isolated = self._reference(z)
        for output, expected in zip(
            outputs, (reference, isolated, isolated), strict=True
        ):
            self.assertTrue(torch.equal(output, expected))

    def test_tiles_that_differ_from_the_plan_raise(self):
        torch.manual_seed(6)
        z = torch.randn(1, 24, 12, 16, 40)
        stock_tiles = hd._tile_inputs

        def shifted(vae, clip_z):  # a plan one latent row off (same shapes)
            return stock_tiles(vae, torch.roll(clip_z, 1, dims=-2))

        with patch.object(hd, "_tile_inputs", shifted):
            with self.assertRaisesRegex(RuntimeError, "differ from the planned"):
                _installed_decode(self.vae, z, 2)

        def short(vae, z_):  # a plan without the clips' overlap tokens
            return [c[:, :, :-1] for c in hd_clip_inputs(vae, z_)]

        def extra(vae, z_):  # a plan with a clip the stock decode never asks for
            return hd_clip_inputs(vae, z_) + hd_clip_inputs(vae, z_)[-1:]

        hd_clip_inputs = hd._clip_inputs
        with patch.object(hd, "_clip_inputs", short):
            with self.assertRaisesRegex(RuntimeError, "the plan has"):
                _installed_decode(self.vae, z, 2)
        clips = len(hd_clip_inputs(self.vae, z))
        with patch.object(hd, "_clip_inputs", extra):
            with self.assertRaisesRegex(RuntimeError, f"ran {clips} of {clips + 1}"):
                _installed_decode(self.vae, z, 2)


class _Batch(SimpleNamespace):
    def output_file_path(self, num_outputs=1, output_idx=None):
        return self.path


def _server_args():
    config = MiniMaxH3PipelineConfig()
    torch.manual_seed(2)
    config.vae_config.arch_config.latents_mean = (torch.randn(24) * 0.2).tolist()
    config.vae_config.arch_config.latents_std = (torch.rand(24) + 0.5).tolist()
    config.audio_vae_config.arch_config.latents_mean = (torch.randn(32) * 0.1).tolist()
    config.audio_vae_config.arch_config.latents_std = (torch.rand(32) + 0.5).tolist()
    return SimpleNamespace(
        pipeline_config=config,
        component_precisions={"video_vae": "bf16"},
        disable_autocast=False,
        enable_torch_compile=False,
    )


def _stage(server_args, video_vae, audio_vae):
    stage = decoding.MiniMaxH3DecodingStage.__new__(decoding.MiniMaxH3DecodingStage)
    stage.server_args = server_args
    stage._component_residency_manager = None
    stage._registered_stage_name = None
    stage._profile_stage_name = None
    stage.vae = video_vae
    stage.video_vae = video_vae
    stage.audio_vae = audio_vae
    stage.component_name = "video_vae"
    stage.pipeline = None
    stage._compiled_vae_decode = ActiveTargetCompiledCallable()
    stage._compiled_audio_vae_decode = ActiveTargetCompiledCallable()
    return stage


def _batch(latents, audio_latents, path=None, **overrides):
    fields = dict(
        latents=latents,
        audio_latents=audio_latents,
        extra={},
        trajectory_timesteps=None,
        trajectory_latents=None,
        rollout_trajectory_data=None,
        metrics=None,
        request_id="req",
        is_warmup=False,
        save_output=True,
        return_file_paths_only=True,
        return_raw_frames=False,
        return_frames=False,
        data_type=DataType.VIDEO,
        enable_frame_interpolation=False,
        enable_upscaling=False,
        num_outputs_per_prompt=1,
        num_frames=None,
        fps=24,
        output_compression=63,
        x264_preset="ultrafast",
        quality="lossless",
        sampling_params=SimpleNamespace(quality="lossless"),
        path=path,
    )
    fields.update(overrides)
    return _Batch(**fields)


# A request that also returns its frames is saved by the worker after the decode.
_SAVE_AFTER = {"return_file_paths_only": False}


@contextlib.contextmanager
def _encoded_frames():
    """The frames the host encoder takes, as they come."""
    written = []
    write = entry_utils.HostVideoEncoder.write

    def record(encoder, frames):
        written.append(frames.clone())
        write(encoder, frames)

    with patch.object(entry_utils.HostVideoEncoder, "write", record):
        yield written


def _copy_each_chunk():
    """A host copy per converted chunk: the writer runs during the decode."""
    return patch.object(entry_utils, "_HOST_VIDEO_COPY_BYTES", 1)


def _save_like_worker(batch, output_batch):
    """GPUWorker._save_output_paths: nothing to save once the stage wrote the
    file, else the worker's save_outputs."""
    if output_batch.output is None:
        return output_batch.output_file_paths
    return gpu_worker.save_outputs(
        output_batch.output,
        batch.data_type,
        batch.fps,
        True,
        lambda idx: batch.output_file_path(len(output_batch.output), idx),
        audio=output_batch.audio,
        audio_sample_rate=output_batch.audio_sample_rate,
        output_compression=batch.output_compression,
        x264_preset=batch.x264_preset,
    )


class StageCase(CustomTestCase):
    """The H3 decode stage's forward on 4 ranks as threads, stock VAEs vs
    installed ones; rank 0 streams the MP4 through the stage's
    EncodeWhileDecoding, or saves it after the decode as the worker does."""

    world = 4

    @classmethod
    def setUpClass(cls):
        from sglang_tpu.multimodal_gen.platform import TpuOOTPlatform

        torch.set_num_threads(1)
        # The TPU platform's host encoder, on these CPU threads.
        cls.enterClassContext(
            patch.object(
                encode_while_decoding.current_platform,
                "supports_host_video_encoder",
                TpuOOTPlatform.supports_host_video_encoder,
            )
        )
        cls.server_args = _server_args()
        cls.video_vae = _tiny_video_vae()
        cls.audio_vae = _tiny_audio_vae()
        torch.manual_seed(7)
        # 2 clips x 3x3 tiles (32x40 latent, 512x640 px), 39 frames; 9 audio latent frames.
        cls.latents = torch.randn(1, 24, 12, 32, 40)
        cls.audio_latents = torch.randn(2, 32, 9)
        cls.tmp = tempfile.mkdtemp(prefix="h3dec_")
        cls.stock = cls.run_world(False, "stock.mp4", batch_overrides=_SAVE_AFTER)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @classmethod
    def run_world(
        cls, install, name, *, batch_overrides=None, latents=None, world=None
    ):
        path = os.path.join(cls.tmp, name)
        world = _World(world or cls.world)
        stages = []
        for _ in range(world.world):
            video_vae = copy.deepcopy(cls.video_vae)
            if install:
                hd.install(video_vae)
            stages.append(
                _stage(cls.server_args, video_vae, copy.deepcopy(cls.audio_vae))
            )
        latents = cls.latents if latents is None else latents

        def rank_forward(rank):
            batch = _batch(latents, cls.audio_latents, path, **(batch_overrides or {}))
            output = stages[rank].forward(batch, cls.server_args)
            saved = _save_like_worker(batch, output) if rank == 0 else None
            return output, saved

        with world.installed():
            outputs, errors = world.run(rank_forward)
        return SimpleNamespace(path=path, outputs=outputs, errors=errors)

    def assert_same_as_stock(self, run, stock=None):
        stock = stock or self.stock
        for error in run.errors:
            if error is not None:
                raise error
        for rank in range(len(run.outputs)):
            ours, theirs = run.outputs[rank][0], stock.outputs[rank][0]
            if ours.output is not None and theirs.output is not None:
                self.assertTrue(torch.equal(ours.output, theirs.output), rank)
            self.assertTrue(torch.equal(ours.audio, theirs.audio), rank)
            self.assertEqual(ours.audio_sample_rate, theirs.audio_sample_rate)
        self.assertEqual(run.outputs[0][1], [run.path])
        self.assertTrue(filecmp.cmp(stock.path, run.path, shallow=False))

    def assert_streamed(self, run, stock=None):
        """Rank 0 wrote the stock run's file during the decode, so the worker
        has no frames to save."""
        self.assert_same_as_stock(run, stock)
        self.assertIsNone(run.outputs[0][0].output)
        self.assertEqual(run.outputs[0][0].output_file_paths, [run.path])


class TestDecodeStage(StageCase):
    def test_stock_run_saves_a_video_with_audio(self):
        self.assertTrue(all(e is None for e in self.stock.errors))
        self.assertGreater(os.path.getsize(self.stock.path), 1000)
        # The save falls back to a silent video with only a warning.
        with av.open(self.stock.path) as container:
            self.assertEqual(len(container.streams.audio), 1)
        self.assertEqual(
            tuple(self.stock.outputs[1][0].output.shape), (1, 3, 39, 512, 640)
        )

    def test_flat_schedule_is_identical(self):
        out_ranks, plan_waves = [], hd.plan_waves

        def record(*args):
            out_ranks.append(args[3])
            return plan_waves(*args)

        with _encoded_frames() as written, patch.object(hd, "plan_waves", record):
            run = self.run_world(True, "flat.mp4")
        self.assert_streamed(run)
        # The encoder took the frames the worker saves, each once, in order.
        stock_frames = self.stock.outputs[0][0].output[0]
        self.assertTrue(torch.equal(torch.cat(written, dim=1), stock_frames))
        # Every rank planned the waves with rank 0 as the MP4's writer.
        self.assertEqual(out_ranks, [0] * self.world)

    def test_padded_last_clip_and_cropped_canvas_are_identical(self):
        torch.manual_seed(10)
        latents = torch.randn(1, 24, 13, 32, 40)
        crop = {"latent_h": 30, "latent_w": 36}
        crop = {"extra": {MINIMAX_H3_DENOISE_STATE_EXTRA_KEY: crop}}
        stock = self.run_world(
            False, "pad_stock.mp4", latents=latents, batch_overrides=crop | _SAVE_AFTER
        )
        self.assertEqual(tuple(stock.outputs[0][0].output.shape[-2:]), (480, 576))
        run = self.run_world(
            True, "pad_flat.mp4", latents=latents, batch_overrides=crop
        )
        self.assert_streamed(run, stock)

    def test_a_single_rank_streams(self):
        self.assert_streamed(self.run_world(True, "single.mp4", world=1))

    def test_writer_failure_falls_back_to_the_worker_save(self):
        frames = entry_utils.HostVideoEncoder._frames

        def fail_after_a_frame(encoder):
            yield next(frames(encoder))
            raise OSError("planted writer failure")

        with (
            patch.object(entry_utils.HostVideoEncoder, "_frames", fail_after_a_frame),
            _copy_each_chunk(),
        ):
            run = self.run_world(True, "writer_fail.mp4")
        # Rank 0 finished the frames after the decode and the worker saved them.
        self.assertIsNotNone(run.outputs[0][0].output)
        self.assert_same_as_stock(run)

    def test_a_late_decode_failure_leaves_no_file(self):
        write_frames = klvae.AutoencoderKL._write_frames

        def fail_at_the_end(vae, dec, part, overlap, *, start, count):
            if start + count == dec.shape[2]:  # the last frames
                raise RuntimeError("planted late failure")
            return write_frames(vae, dec, part, overlap, start=start, count=count)

        with (
            patch.object(klvae.AutoencoderKL, "_write_frames", fail_at_the_end),
            _encoded_frames() as written,
            _copy_each_chunk(),
        ):
            run = self.run_world(True, "late_fail.mp4")
        self.assertTrue(written)  # the encode had started
        for rank in range(self.world):
            self.assertIsInstance(run.errors[rank], RuntimeError, rank)
        self.assertFalse(os.path.exists(run.path))


class TestStreamGate(CustomTestCase):
    def test_torch_compile_keeps_the_stream_where_the_vae_decode_is_eager(self):
        from sglang_tpu.multimodal_gen.platform import TpuOOTPlatform

        self.assertFalse(TpuOOTPlatform.supports_vae_torch_compile())
        self.assertTrue(TpuOOTPlatform.supports_host_video_encoder())
        batch = _batch(None, None, "clip.mp4")
        server_args = _server_args()
        server_args.enable_torch_compile = True
        platform = encode_while_decoding.current_platform
        for compiles in (False, True):
            with patch.object(
                platform, "supports_vae_torch_compile", lambda c=compiles: c
            ):
                eligible = encode_while_decoding.can_encode_while_decoding(
                    batch, server_args, 1, host_encoder=True
                )
            self.assertEqual(eligible, not compiles)


def _image_decode(vae, raw, *, gate: bool):
    """decode_image_raw as the decode stage runs it at quality "lossless"
    (gate on) or "exact" (gate off)."""
    vae.decode_fast_path_gate.enabled = gate
    try:
        return vae.decode_image_raw(raw)
    finally:
        vae.decode_fast_path_gate.enabled = False


def _installed_image_decode(vae, raw, world, *, gate=True):
    """Every rank's pixels, and its decoder calls, decoded tiles and gathers,
    ranks as threads, each with its own installed copy of ``vae``."""
    copies = [copy.deepcopy(vae) for _ in range(world)]
    seen = [{"calls": 0, "tiles": 0, "gathers": 0} for _ in range(world)]
    for rank, copy_ in enumerate(copies):
        hi.install(copy_)
        stock_decode, stock_gather = copy_.decode, copy_._all_gather_tiled_results

        def decode(z, stock=stock_decode, count=seen[rank]):
            count["calls"] += 1
            count["tiles"] += int(z.shape[0])
            return stock(z)

        def gather(*args, stock=stock_gather, count=seen[rank]):
            count["gathers"] += 1
            return stock(*args)

        copy_.decode, copy_._all_gather_tiled_results = decode, gather
    world_ = _World(world)
    with world_.installed():
        outputs, errors = world_.run(
            lambda rank: _image_decode(copies[rank], raw, gate=gate)
        )
    for error in errors:
        if error is not None:
            raise error
    return outputs, seen


def _num_tiles(vae, raw) -> int:
    height, width = (side * vae.vae_ratio for side in raw.shape[-2:])
    return len(vae.split_tiles(height, True)[0]) * len(vae.split_tiles(width, True)[0])


class TestImageTileSplit(CustomTestCase):
    # Latent (H, W): 42x52 is 672x832 px, 4x4 tiles with overlaps (128, 112,
    # 112) and (64, 64, 64); 16x40 is one row of 3 tiles.
    SHAPES = ((42, 52), (16, 40))

    def setUp(self):
        torch.set_num_threads(1)
        self.vae = _tiny_image_vae()

    def test_bit_identical_to_the_stock_decode(self):
        torch.manual_seed(3)
        for height, width in self.SHAPES:
            raw = torch.randn(1, 24, 1, height, width)
            reference = _image_decode(self.vae, raw, gate=True)
            for world in (2, 3, 8):
                if world > _num_tiles(self.vae, raw):
                    continue
                outputs, _ = _installed_image_decode(self.vae, raw, world)
                for rank, output in enumerate(outputs):
                    self.assertTrue(
                        torch.equal(output, reference),
                        f"{height}x{width} world={world} rank={rank}",
                    )

    def test_each_rank_decodes_its_share_and_gathers_once(self):
        raw = torch.randn(1, 24, 1, 42, 52)
        _, seen = _installed_image_decode(self.vae, raw, 3)
        # 16 tiles dealt round-robin over 3 ranks, each share one decoder call.
        self.assertEqual(
            seen, [{"calls": 1, "tiles": n, "gathers": 1} for n in (6, 5, 5)]
        )

    def test_parallel_decode_switches_turn_the_split_off(self):
        # The only server-wide ways to turn the split off.
        raw = torch.randn(1, 24, 1, 42, 52)
        reference = _image_decode(self.vae, raw, gate=True)
        for owner, name in (
            (self.vae, "use_parallel_decode"),
            (self.vae.sglang_config, "use_parallel_tiling"),
        ):
            with self.subTest(name), patch.object(owner, name, False):
                outputs, seen = _installed_image_decode(self.vae, raw, 3)
                self.assertEqual(
                    [(s["tiles"], s["gathers"]) for s in seen], [(16, 0)] * 3
                )
                for output in outputs:
                    self.assertTrue(torch.equal(output, reference))

    def test_other_tile_tasks_return_what_was_asked_for(self):
        # Encoder tiles, a caller's own subset, and a decode that the stock
        # code splits itself (parallel_tiling): each rank runs exactly the
        # tiles it was given and no gather joins them.
        tiles = [torch.full((1, 2), float(i)) for i in range(6)]
        for name, forward, indices, attrs in (
            ("encoder tiles", "encode", list(range(6)), {}),
            ("a subset", "decode", [0, 2, 4], {}),
            (
                "split by the stock code",
                "decode",
                list(range(6)),
                {"parallel_tiling": True},
            ),
        ):
            vae = copy.deepcopy(self.vae)
            vae.decode, vae.encode = (lambda z: z + 100), (lambda z: z + 200)
            for key, value in attrs.items():
                setattr(vae, key, value)
            vae.decode_fast_path_gate.enabled = True
            gather = MagicMock()
            vae._all_gather_tiled_results = gather
            world = _World(2)
            with self.subTest(name), world.installed():
                outputs, errors = world.run(
                    lambda rank: hi.run_tile_tasks(
                        vae, tiles, indices, getattr(vae, forward), tile_batch=64
                    )
                )
                self.assertEqual(errors, [None, None])
                gather.assert_not_called()
                offset = 100 if forward == "decode" else 200
                for output in outputs:
                    self.assertEqual(
                        [int(t[0, 0]) for t in output], [i + offset for i in indices]
                    )

    def test_exact_requests_and_small_canvases_decode_every_tile(self):
        torch.manual_seed(4)
        for (height, width), world, gate in (
            ((42, 52), 3, False),  # quality "exact": the stock decode
            ((16, 40), 4, True),  # 3 tiles on 4 ranks: no empty share
        ):
            raw = torch.randn(1, 24, 1, height, width)
            reference = _image_decode(self.vae, raw, gate=gate)
            outputs, seen = _installed_image_decode(self.vae, raw, world, gate=gate)
            tiles = _num_tiles(self.vae, raw)
            self.assertEqual(
                [(s["tiles"], s["gathers"]) for s in seen], [(tiles, 0)] * world
            )
            for output in outputs:
                self.assertTrue(torch.equal(output, reference))


class TestImageRowAssembly(CustomTestCase):
    def test_bit_identical_to_the_stock_loop(self):
        """Every product canvas geometry: split_tiles widens the first
        overlaps, so an axis has two runs of overlaps (or one, or none)."""
        vae = _tiny_image_vae()
        vae.decode_fast_path_gate.enabled = True
        torch.manual_seed(5)
        for width, height in (
            (2048, 2048),
            (2720, 1536),
            (3168, 1312),
            (672, 832),
            (256, 640),
            (640, 256),
            (256, 256),
        ):
            _, _, y_overlap = vae.split_tiles(height, True)
            _, _, x_overlap = vae.split_tiles(width, True)
            for dtype in (torch.bfloat16, torch.float32):
                rows = [
                    [
                        torch.rand(1, 3, 1, 256, 256).to(dtype)
                        for _ in range(len(x_overlap) + 1)
                    ]
                    for _ in range(len(y_overlap) + 1)
                ]
                stock = MiniMaxH3ImageVAE._assemble_tiles(
                    vae, rows, y_overlap, x_overlap
                )
                output = hi.assemble_rows(vae, rows, y_overlap, x_overlap)
                self.assertEqual(output.shape, (1, 3, 1, height, width))
                self.assertTrue(torch.equal(output, stock), f"{width}x{height} {dtype}")


def _install_parallel_encode(vae, *, encode_batch: int = 2):
    with (
        tpu_envs.SGLANG_TPU_ENABLE_H3_IMAGE_VAE_PARALLEL_ENCODE.override(True),
        tpu_envs.SGLANG_TPU_OPT_H3_IMAGE_VAE_ENCODE_BATCH.override(encode_batch),
    ):
        hi.install(vae)
    return vae


class TestImageParallelEncode(CustomTestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch._dynamo.reset()
        self.vae = _tiny_image_vae()
        # Smaller tiles keep CPU 3D-conv encoder tests fast while keeping
        # multiple overlapping tiles (64x160 -> 1x3 tiles with 16 px overlap).
        self.vae.tile_size = 64
        self.vae.tile_overlap_min = 16

    def tearDown(self):
        torch._dynamo.reset()

    def test_stage_hook_scopes_parallel_tiling_and_respects_exact(self):
        vae = _install_parallel_encode(copy.deepcopy(self.vae), encode_batch=4)
        stage = SimpleNamespace(video_vae=vae)
        seen = []

        def record(s, b, sa):
            seen.append(
                (s.video_vae.parallel_tiling, s.video_vae._sgl_tpu_encode_path.active)
            )
            return "ok"

        self.assertEqual(
            hi.parallel_encode_stage(
                record, stage, SimpleNamespace(quality="lossless"), None
            ),
            "ok",
        )
        self.assertEqual(seen, [(True, True)])
        self.assertFalse(vae.parallel_tiling)
        self.assertFalse(vae._sgl_tpu_encode_path.active)

        # "exact" keeps rank-0-only stock encode.
        seen.clear()
        hi.parallel_encode_stage(record, stage, SimpleNamespace(quality="exact"), None)
        self.assertEqual(seen, [(False, False)])

        # use_parallel_tiling=False keeps parallel_tiling=False (no deadlock)
        # while still allowing local batching.
        seen.clear()
        with patch.object(vae.sglang_config, "use_parallel_tiling", False):
            hi.parallel_encode_stage(
                record, stage, SimpleNamespace(quality="lossless"), None
            )
        self.assertEqual(seen, [(False, True)])

        # Restores state on exception.
        def boom(s, b, sa):
            raise RuntimeError("boom")

        with self.assertRaisesRegex(RuntimeError, "boom"):
            hi.parallel_encode_stage(
                boom, stage, SimpleNamespace(quality="lossless"), None
            )
        self.assertFalse(vae.parallel_tiling)
        self.assertFalse(vae._sgl_tpu_encode_path.active)

    def test_hooks_register_only_when_enabled(self):
        from sglang_tpu.multimodal_gen import hooks

        for enabled in (False, True):
            with (
                tpu_envs.SGLANG_TPU_ENABLE_H3_IMAGE_VAE_PARALLEL_ENCODE.override(
                    enabled
                ),
                patch.object(hooks.HookRegistry, "register") as reg,
            ):
                hooks.register()
            targets = [call.args[0] for call in reg.call_args_list]
            want = hooks.H3_IMAGE_VAE_ENCODE_HOOKS[0][0]
            self.assertEqual(want in targets, enabled)

    def test_compiled_batched_encode_and_multi_rank_split(self):
        from sglang.multimodal_gen.runtime.platforms import current_platform

        torch.manual_seed(5)
        x = torch.randn(1, 3, 1, 64, 160)
        with torch.no_grad():
            stock = self.vae.tiled_encode(x)

        # Single-rank compiled (aot_eager) with encode_batch=2 pads 3 tiles to
        # [2, 2] owning offset-0 chunks and syncs once per compiled key.
        vae = _install_parallel_encode(copy.deepcopy(self.vae), encode_batch=2)
        chunk_info = []
        orig_chunk = hi._run_encode_chunk

        def spy_chunk(v, p, c):
            chunk_info.append(
                (
                    int(c.shape[0]),
                    c.storage_offset(),
                    c.untyped_storage().nbytes() == c.nbytes,
                )
            )
            return orig_chunk(v, p, c)

        with (
            patch.object(
                current_platform, "get_compile_backend", return_value="aot_eager"
            ),
            patch.object(hi, "_run_encode_chunk", side_effect=spy_chunk),
            patch.object(hi, "_wait_for") as wait_for,
            hi.enable_parallel_encode(vae),
        ):
            got = vae.tiled_encode(x)
            self.assertEqual(wait_for.call_count, 1)
            vae.tiled_encode(x)
            self.assertEqual(wait_for.call_count, 1)
        self.assertEqual(chunk_info, [(2, 0, True)] * 4)
        self.assertFalse(vae._sgl_tpu_encode_path.encode_disabled)
        self.assertEqual(got.shape, stock.shape)
        self.assertEqual(got.dtype, stock.dtype)
        self.assertTrue(torch.allclose(got, stock, atol=1e-5, rtol=1e-5))

        # Multi-rank: world=2, 3 gather once; world=8 (> 3 tiles) runs locally.
        with patch.object(torch, "compile", side_effect=lambda fn, **kw: fn):
            for world in (2, 3, 8):
                copies = [
                    _install_parallel_encode(copy.deepcopy(self.vae), encode_batch=2)
                    for _ in range(world)
                ]
                world_ = _World(world)
                gathers = []
                orig_gather = world_.group.all_gather

                def record_gather(
                    tensor, dim=0, separate_tensors=False, _o=orig_gather
                ):
                    gathers.append(tuple(tensor.shape))
                    return _o(tensor, dim=dim, separate_tensors=separate_tensors)

                world_.group.all_gather = record_gather

                def run_rank(rank):
                    with hi.enable_parallel_encode(copies[rank]):
                        return copies[rank].tiled_encode(x)

                with world_.installed():
                    outputs, errors = world_.run(run_rank)
                self.assertEqual(errors, [None] * world)
                self.assertEqual(len(gathers), world if world <= 3 else 0)
                for out in outputs:
                    self.assertTrue(torch.allclose(out, stock, atol=1e-5, rtol=1e-5))

        # Outside enable_parallel_encode, no collective runs even when installed.
        idle = _install_parallel_encode(copy.deepcopy(self.vae), encode_batch=2)
        world_ = _World(2)
        world_.group.all_gather = MagicMock(
            side_effect=AssertionError("unexpected gather")
        )
        with world_.installed():
            outputs, errors = world_.run(lambda _r: idle.tiled_encode(x))
        self.assertEqual(errors, [None, None])
        self.assertEqual(world_.group.all_gather.call_count, 0)
        self.assertFalse(idle._sgl_tpu_encode_path.compile_tried)

    def test_compile_failure_recompile_limit_and_guards(self):
        from torch._dynamo.exc import FailOnRecompileLimitHit

        from sglang.multimodal_gen.runtime.platforms import current_platform

        torch.manual_seed(6)
        x = torch.randn(1, 3, 1, 64, 160)
        with torch.no_grad():
            stock = self.vae.tiled_encode(x)

        def broken(gm, example_inputs):
            raise RuntimeError("planted encoder compile failure")

        vae = _install_parallel_encode(copy.deepcopy(self.vae), encode_batch=2)
        with (
            patch.object(current_platform, "get_compile_backend", return_value=broken),
            patch.object(hi.logger, "warning") as warning,
            hi.enable_parallel_encode(vae),
        ):
            got = vae.tiled_encode(x)
        self.assertTrue(vae._sgl_tpu_encode_path.encode_disabled)
        self.assertEqual(warning.call_count, 1)
        self.assertTrue(torch.allclose(got, stock, atol=1e-5, rtol=1e-5))

        # Recompile limit skips only that key without disabling compiled_encode.
        limited = _install_parallel_encode(copy.deepcopy(self.vae), encode_batch=2)
        path = limited._sgl_tpu_encode_path
        path.compile_tried = True
        path.compiled_encode = MagicMock(
            side_effect=FailOnRecompileLimitHit("limit hit")
        )
        with (
            patch.object(hi.logger, "warning") as warning,
            hi.enable_parallel_encode(limited),
        ):
            got_lim = limited.tiled_encode(x)
        self.assertFalse(path.encode_disabled)
        self.assertIsNotNone(path.compiled_encode)
        self.assertEqual(path.compiled_encode.call_count, 1)
        self.assertEqual(len(path.skipped_keys), 1)
        self.assertEqual(warning.call_count, 1)
        self.assertTrue(torch.allclose(got_lim, stock, atol=1e-5, rtol=1e-5))

        # Hooks on quant_conv or nested encoder submodules, and loss_info, keep
        # the stock per-tile path.
        guarded = _install_parallel_encode(copy.deepcopy(self.vae), encode_batch=2)
        for mod in (guarded.quant_conv, guarded.encoder.conv_in):
            handle = mod.register_forward_hook(lambda *a: None)
            try:
                with hi.enable_parallel_encode(guarded):
                    out = guarded.tiled_encode(x)
                self.assertFalse(guarded._sgl_tpu_encode_path.compile_tried)
                self.assertTrue(torch.equal(out, stock))
            finally:
                handle.remove()
        guarded.encoder.loss_info = {}
        with hi.enable_parallel_encode(guarded):
            out = guarded.tiled_encode(x)
        self.assertFalse(guarded._sgl_tpu_encode_path.compile_tried)
        self.assertTrue(torch.equal(out, stock))


class TestInstall(CustomTestCase):
    def test_platform_installs_per_h3_vae_class(self):
        from sglang_tpu.multimodal_gen.platform import TpuOOTPlatform

        vae = _tiny_video_vae()
        self.assertIs(TpuOOTPlatform.optimize_vae(vae), vae)
        self.assertIsNone(vars(vae)["_tpu_flat_state"])
        self.assertIsNot(vars(vae)["_run_tile_tasks"].__func__, hi.run_tile_tasks)
        image = _tiny_image_vae()
        self.assertIs(TpuOOTPlatform.optimize_vae(image), image)
        self.assertIs(vars(image)["_run_tile_tasks"].__func__, hi.run_tile_tasks)
        self.assertIs(vars(image)["_assemble_tiles"].__func__, hi.assemble_tiles)
        self.assertNotIn("decode_temporal", vars(image))
        other = torch.nn.Linear(2, 2)
        self.assertIs(TpuOOTPlatform.optimize_vae(other), other)
        self.assertFalse({"decode_temporal", "_run_tile_tasks"} & set(vars(other)))


if __name__ == "__main__":
    unittest.main()
