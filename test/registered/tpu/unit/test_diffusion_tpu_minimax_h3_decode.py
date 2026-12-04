# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the MiniMax-H3 flat unit schedule (sglang_tpu minimax_h3/decode.py).

Ranks run as threads joined by in-process collectives, each with its own copy
of the VAE and the stage, as each worker process holds its own.
"""

import contextlib
import copy
import filecmp
import os
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

# Host-CPU tests: in the TPU image the diffusion platform and JAX would
# otherwise select the TPU.
os.environ.setdefault("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import torch

from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import (
    MiniMaxH3PipelineConfig,
)
from sglang.multimodal_gen.configs.task_type import DataType
from sglang.multimodal_gen.runtime import distributed as sgl_distributed
from sglang.multimodal_gen.runtime.entrypoints import utils as entry_utils
from sglang.multimodal_gen.runtime.managers import gpu_worker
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

from sglang_tpu.multimodal_gen.minimax_h3 import decode as hd  # noqa: E402
from sglang_tpu.multimodal_gen.minimax_h3 import stream as hs  # noqa: E402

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


def _flat_decode(vae, z, world, *, autocast_dtype=None):
    """Every rank's output of run_flat_decode, ranks as threads."""
    plan = hd.plan_units(vae, z, world)
    assert plan is not None
    waves = hd.plan_waves(len(plan.units), plan.tiles_per_clip, world)
    copies = [copy.deepcopy(vae) for _ in range(world)]
    world_ = _World(world)

    def rank_decode(rank):
        with (
            torch.no_grad(),
            torch.autocast(
                "cpu",
                dtype=autocast_dtype or torch.bfloat16,
                enabled=bool(autocast_dtype),
            ),
        ):
            return hd.run_flat_decode(
                copies[rank],
                z,
                plan,
                waves,
                STOCK_DECODE_TEMPORAL,
                rank,
                lambda t: world_.group.all_gather(t, separate_tensors=True),
            )

    outputs, errors = world_.run(rank_decode)
    for error in errors:
        if error is not None:
            raise error
    return outputs


def _installed_decode(vae, z, world, *, on_frames=None):
    """Every rank's output of an installed VAE's decode_temporal (the platform
    path), with each rank's on_frames callback output when given."""
    copies = [copy.deepcopy(vae) for _ in range(world)]
    for copy_ in copies:
        hd.install(copy_)
    frames: list = [[] for _ in range(world)]
    world_ = _World(world)

    def rank_decode(rank):
        callback = frames[rank].append if on_frames else None
        with torch.no_grad():
            return copies[rank].decode_temporal(z, on_frames=callback)

    with world_.installed():
        outputs, errors = world_.run(rank_decode)
    for error in errors:
        if error is not None:
            raise error
    return outputs, frames, copies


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
                for rank, output in enumerate(_flat_decode(self.vae, z, world)):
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
                outputs = _flat_decode(self.vae, z, 5, autocast_dtype=torch.bfloat16)
            self.assertEqual(reference.shape[2], 124)
            for rank, output in enumerate(outputs):
                self.assertTrue(torch.equal(output, reference), (stream, rank))

    def test_installed_decode_keeps_on_frames(self):
        torch.manual_seed(5)
        z = torch.randn(1, 24, 13, 16, 40)
        stock_frames = []
        reference = self._reference(z, on_frames=stock_frames.append)
        outputs, frames, copies = _installed_decode(self.vae, z, 3, on_frames=True)
        for rank in range(3):
            self.assertTrue(torch.equal(outputs[rank], reference), rank)
            # The stock streaming decode hands over every frame once, in order.
            self.assertEqual(
                [f.shape for f in frames[rank]], [f.shape for f in stock_frames]
            )
            self.assertTrue(torch.equal(torch.cat(frames[rank], dim=2), reference))
            # The instance answers its tiles only during its own decode.
            self.assertNotIn("_run_tile_tasks", vars(copies[rank]))
            self.assertNotIn("_all_gather_tiled_results", vars(copies[rank]))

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
        # An installed VAE alone (no process group) runs the stock decode.
        vae = copy.deepcopy(self.vae)
        hd.install(vae)
        with (
            patch.object(hd, "run_flat_decode", side_effect=AssertionError("flat")),
            torch.no_grad(),
        ):
            self.assertTrue(torch.equal(vae.decode_temporal(z), self._reference(z)))

    def test_tiles_that_differ_from_the_plan_raise(self):
        torch.manual_seed(6)
        z = torch.randn(1, 24, 12, 16, 40)
        stock_tiles = hd._tile_inputs

        def shifted(vae, clip_z):  # a plan one latent row off (same shapes)
            return stock_tiles(vae, torch.roll(clip_z, 1, dims=-2))

        with patch.object(hd, "_tile_inputs", shifted):
            with self.assertRaisesRegex(RuntimeError, "differ from the planned"):
                _flat_decode(self.vae, z, 2)

        def short(vae, z_):  # a plan without the clips' overlap tokens
            return [c[:, :, :-1] for c in hd_clip_inputs(vae, z_)]

        hd_clip_inputs = hd._clip_inputs
        with patch.object(hd, "_clip_inputs", short):
            with self.assertRaisesRegex(RuntimeError, "the plan has"):
                _flat_decode(self.vae, z, 2)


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


@contextlib.contextmanager
def _stream_hooks():
    """The stream's HookRegistry entries, wrapped as AROUND hooks wrap. Yields
    the streamed saves started."""
    stage_class = decoding.MiniMaxH3DecodingStage
    stock_forward = stage_class.forward
    stock_audio = stage_class._decode_audio
    stock_path = decoding.streamed_video_output_path
    stock_save = gpu_worker.save_outputs
    saves = []

    class CountedSave(hs.StreamedSave):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            saves.append(self)

    def forward(self, batch, server_args):
        return hs.decode_stage_forward(stock_forward, self, batch, server_args)

    def decode_audio(self, audio_latent, server_args):
        return hs.keep_stage_audio(stock_audio, self, audio_latent, server_args)

    def path(batch, server_args, batch_size):
        return hs.stream_from_flat_decode(stock_path, batch, server_args, batch_size)

    def save_outputs(*args, **kwargs):
        return hs.wait_for_streamed_save(stock_save, *args, **kwargs)

    with (
        patch.object(stage_class, "forward", forward),
        patch.object(stage_class, "_decode_audio", decode_audio),
        patch.object(decoding, "streamed_video_output_path", path),
        patch.object(gpu_worker, "save_outputs", save_outputs),
        patch.object(hs, "StreamedSave", CountedSave),
    ):
        yield saves


class StageCase(CustomTestCase):
    """The H3 decode stage's forward on 4 ranks as threads, stock VAEs vs
    installed ones; rank 0 saves as the worker does."""

    world = 4

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.server_args = _server_args()
        cls.video_vae = _tiny_video_vae()
        cls.audio_vae = _tiny_audio_vae()
        torch.manual_seed(7)
        # 2 clips x 3x3 tiles (32x40 latent, 512x640 px), 39 frames; 9 audio latent frames.
        cls.latents = torch.randn(1, 24, 12, 32, 40)
        cls.audio_latents = torch.randn(2, 32, 9)
        cls.tmp = tempfile.mkdtemp(prefix="h3dec_")
        cls.stock = cls.run_world(False, "stock.mp4")

    @classmethod
    def run_world(
        cls, install, name, *, batch_overrides=None, latents=None, stream=False
    ):
        path = os.path.join(cls.tmp, name)
        world = _World(cls.world)
        stages = []
        for _ in range(cls.world):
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

        with (
            world.installed(),
            _stream_hooks() if stream else contextlib.nullcontext([]) as saves,
            patch.object(
                entry_utils, "_save_video_ffmpeg", wraps=entry_utils._save_video_ffmpeg
            ) as encode,
        ):
            outputs, errors = world.run(rank_forward)
        return SimpleNamespace(
            path=path,
            outputs=outputs,
            errors=errors,
            encodes=encode.call_count,
            streamed=len(saves),
        )

    def assert_same_as_stock(self, run, stock=None):
        stock = stock or self.stock
        for error in run.errors:
            if error is not None:
                raise error
        for rank in range(self.world):
            ours, theirs = run.outputs[rank][0], stock.outputs[rank][0]
            if ours.output is not None and theirs.output is not None:
                self.assertTrue(torch.equal(ours.output, theirs.output), rank)
            self.assertTrue(torch.equal(ours.audio, theirs.audio), rank)
            self.assertEqual(ours.audio_sample_rate, theirs.audio_sample_rate)
        self.assertEqual(run.outputs[0][1], [run.path])
        self.assertTrue(filecmp.cmp(stock.path, run.path, shallow=False))


class TestDecodeStage(StageCase):
    def test_stock_run_saves_a_video_with_audio(self):
        self.assertTrue(all(e is None for e in self.stock.errors))
        self.assertGreater(os.path.getsize(self.stock.path), 1000)
        self.assertEqual(
            tuple(self.stock.outputs[1][0].output.shape), (1, 3, 39, 512, 640)
        )

    def test_flat_schedule_is_identical(self):
        self.assert_same_as_stock(self.run_world(True, "flat.mp4"))

    def test_padded_last_clip_is_identical(self):
        torch.manual_seed(10)
        latents = torch.randn(1, 24, 13, 32, 40)
        stock = self.run_world(False, "pad_stock.mp4", latents=latents)
        self.assert_same_as_stock(
            self.run_world(True, "pad_flat.mp4", latents=latents), stock
        )


class TestInstall(CustomTestCase):
    def test_platform_installs_on_the_h3_video_vae_only(self):
        from sglang_tpu.multimodal_gen.platform import TpuOOTPlatform

        vae = _tiny_video_vae()
        self.assertIs(TpuOOTPlatform.optimize_vae(vae), vae)
        self.assertIs(vars(vae)["decode_temporal"].__func__, hd.flat_decode_temporal)
        image = _tiny_video_vae()
        image.__class__ = MiniMaxH3ImageVAE
        other = torch.nn.Linear(2, 2)
        for module in (image, other):
            self.assertIs(TpuOOTPlatform.optimize_vae(module), module)
            self.assertNotIn("decode_temporal", vars(module))


class TestStreamedSave(StageCase):
    """The output rank's streamed save: it writes the worker's mp4 bytes while
    the flat schedule decodes, the worker takes the file, nothing else changes."""

    def assert_streamed(self, run, stock=None):
        self.assert_same_as_stock(run, stock)
        # One save, started on the output rank; one encode, its own.
        self.assertEqual(run.streamed, 1)
        self.assertEqual(run.encodes, 1)
        self.assertEqual(hs._SAVES, {})

    def test_flat_schedule_streams_the_worker_file(self):
        self.assert_streamed(self.run_world(True, "flat_stream.mp4", stream=True))

    def test_stock_schedule_saves_after_the_decode(self):
        run = self.run_world(False, "stock_stream.mp4", stream=True)
        self.assert_same_as_stock(run)
        self.assertEqual((run.streamed, run.encodes), (0, 1))

    def test_cropped_canvas_and_padded_clip_stream_the_kept_frames(self):
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
            MINIMAX_H3_DENOISE_STATE_EXTRA_KEY,
        )

        torch.manual_seed(10)
        latents = torch.randn(1, 24, 13, 32, 40)
        crop = {
            "extra": {
                MINIMAX_H3_DENOISE_STATE_EXTRA_KEY: {"latent_h": 30, "latent_w": 36}
            }
        }
        stock = self.run_world(False, "crop.mp4", latents=latents, batch_overrides=crop)
        run = self.run_world(
            True, "crop_stream.mp4", latents=latents, batch_overrides=crop, stream=True
        )
        self.assert_streamed(run, stock)
        self.assertEqual(tuple(stock.outputs[0][0].output.shape[-2:]), (480, 576))

    def test_warmup_saves_after_the_decode(self):
        run = self.run_world(
            True, "warmup.mp4", batch_overrides={"is_warmup": True}, stream=True
        )
        self.assert_same_as_stock(run)
        self.assertEqual(run.streamed, 0)

    def test_writer_failure_saves_from_the_frames(self):
        def broken(frames):
            raise RuntimeError("planted writer failure")

        with patch.object(hs._StreamedFrames, "__iter__", broken):
            run = self.run_world(True, "writer_fail.mp4", stream=True)
        self.assert_same_as_stock(run)
        self.assertEqual(run.streamed, 1)
        self.assertEqual(hs._SAVES, {})

    def test_failure_after_the_stream_started_leaves_no_file(self):
        stock_write = klvae.AutoencoderKL._write_frames
        calls = []

        def write_frames(vae, dec, part, overlap, *, start, count):
            calls.append(start)
            if start + count == dec.shape[2]:  # the last frames
                raise RuntimeError("planted late failure")
            return stock_write(vae, dec, part, overlap, start=start, count=count)

        with patch.object(klvae.AutoencoderKL, "_write_frames", write_frames):
            run = self.run_world(True, "late_fail.mp4", stream=True)
        self.assertGreater(len(calls), 1)
        self.assertEqual(run.streamed, 1)
        for rank in range(self.world):
            self.assertIsInstance(run.errors[rank], RuntimeError, rank)
        self.assertFalse(os.path.exists(run.path))
        self.assertEqual(hs._SAVES, {})

    def test_streamed_save_writes_the_worker_bytes(self):
        torch.manual_seed(8)
        video = torch.rand(3, 30, 96, 128)
        audio = torch.rand(2, 40000) * 2 - 1
        stock_path = os.path.join(self.tmp, "a.mp4")
        ours_path = os.path.join(self.tmp, "b.mp4")
        entry_utils.save_outputs(
            [video],
            DataType.VIDEO,
            24,
            True,
            lambda idx: stock_path,
            audio=audio.unsqueeze(0),
            audio_sample_rate=32000,
            output_compression=63,
            x264_preset="ultrafast",
        )
        frames = (video * 255).clamp(0, 255).to(torch.uint8).permute(1, 2, 3, 0)

        def save(path):
            return hs.StreamedSave(
                path,
                num_frames=30,
                fps=24,
                audio=audio,
                audio_sample_rate=32000,
                output_compression=63,
                x264_preset="ultrafast",
            )

        streamed = save(ours_path)
        for start, stop in ((0, 7), (7, 14), (14, 30)):
            streamed.put(frames[start:stop].contiguous())
        streamed.end()
        self.assertTrue(streamed.wait(60))
        self.assertTrue(filecmp.cmp(stock_path, ours_path, shallow=False))
        # A discarded save removes what it wrote.
        aborted = save(os.path.join(self.tmp, "c.mp4"))
        aborted.put(frames[:7].contiguous())
        hs._discard(aborted)
        self.assertFalse(os.path.exists(aborted.path))


class TestStreamHooks(CustomTestCase):
    def test_stream_path_goes_to_the_flat_decode(self):
        from sglang.multimodal_gen.runtime.platforms import current_platform

        server_args = _server_args()
        batch = _batch(torch.zeros(1), None, "/tmp/x.mp4")

        def stock(batch, server_args, batch_size):
            return None if server_args.enable_torch_compile else batch.path

        def path(batch, server_args):
            request = hs._Request(None, batch, server_args)
            token = hs._REQUEST.set(request)
            try:
                stage_path = hs.stream_from_flat_decode(stock, batch, server_args, 1)
            finally:
                hs._REQUEST.reset(token)
            return stage_path, request.path

        self.assertEqual(path(batch, server_args), (None, "/tmp/x.mp4"))
        warmup = _batch(torch.zeros(1), None, "/tmp/x.mp4", is_warmup=True)
        self.assertEqual(path(warmup, server_args), (None, None))
        # Outside a decode-stage call, and for CUDA frames, the stage streams.
        self.assertEqual(
            hs.stream_from_flat_decode(stock, batch, server_args, 1), "/tmp/x.mp4"
        )
        cuda = _batch(
            SimpleNamespace(device=SimpleNamespace(type="cuda")), None, "/tmp/x.mp4"
        )
        self.assertEqual(path(cuda, server_args), ("/tmp/x.mp4", None))
        # --enable-torch-compile streams where the platform compiles no VAE.
        server_args.enable_torch_compile = True
        for compiles, streamed in ((False, "/tmp/x.mp4"), (True, None)):
            with patch.object(
                current_platform, "supports_vae_torch_compile", return_value=compiles
            ):
                self.assertEqual(path(batch, server_args), (None, streamed))
        self.assertTrue(server_args.enable_torch_compile)

    def test_output_rank_leads_the_first_wave_on_four_or_more_ranks(self):
        replica = SimpleNamespace(ranks=[4, 5, 6, 7])
        with patch.object(sgl_distributed, "get_replica_group", lambda: replica):
            for ranks, output in (([4, 5, 6, 7], 0), ([6, 4], 1), ([0, 1], None)):
                group = SimpleNamespace(ranks=ranks, world_size=len(ranks))
                self.assertEqual(hs.output_rank(group), output)
        four = SimpleNamespace(world_size=4)
        self.assertEqual(hs.lead_rank(four, 0), 0)
        self.assertIsNone(hs.lead_rank(four, None))
        self.assertIsNone(hs.lead_rank(SimpleNamespace(world_size=2), 0))

    def test_lead_waves_are_the_recipe_plans(self):
        # The serving recipes' first waves at 1344x768x124: 4 ranks with
        # 4-unit calls (1 + 4 units), 8 ranks with single-unit calls.
        def plan(world, lead_units):
            waves = hd.plan_waves(196, 28, world, lead_rank=0, lead_units=lead_units)
            return [(w.start, w.stop, w.counts) for w in waves]

        self.assertEqual(
            plan(4, 5),
            [(0, 26, (5, 7, 7, 7))]
            + [(lo, lo + 28, (7,) * 4) for lo in range(26, 166, 28)]
            + [(166, 196, (8, 8, 7, 7))],
        )
        self.assertEqual(
            plan(8, 1),
            [(0, 29, (1,) + (4,) * 7)]
            + [(lo, lo + 32, (4,) * 8) for lo in range(29, 157, 32)]
            + [(157, 196, (5,) * 7 + (4,))],
        )
        # The tiny stage's plan: every other rank keeps a clip's share.
        self.assertEqual(
            [(w.start, w.stop, w.counts) for w in hd.plan_waves(18, 9, 4, lead_rank=0)],
            [(0, 10, (1, 3, 3, 3)), (10, 18, (2, 2, 2, 2))],
        )
        with self.assertRaises(ValueError):
            hd.plan_waves(18, 9, 4, lead_rank=4)

    def test_entries_resolve_and_call_the_stream_functions(self):
        import pkgutil

        from sglang.multimodal_gen.runtime.platforms.plugins import HookRegistry
        from sglang_tpu.multimodal_gen import hooks

        with (
            patch.object(HookRegistry, "_hooks", {}),
            patch.object(HookRegistry, "register") as register,
        ):
            hooks.register()
        targets = [c.args[0] for c in register.call_args_list]
        self.assertEqual(targets, [t for t, _, _ in hooks.H3_STREAM_HOOKS])
        for target in targets:
            pkgutil.resolve_name(target)
        names = [c.args[1].__name__ for c in register.call_args_list]
        self.assertEqual(
            names, [f"minimax_h3.stream.{name}" for _, name, _ in hooks.H3_STREAM_HOOKS]
        )
        for _, name, _ in hooks.H3_STREAM_HOOKS:
            self.assertTrue(callable(getattr(hs, name)), name)


if __name__ == "__main__":
    unittest.main()
