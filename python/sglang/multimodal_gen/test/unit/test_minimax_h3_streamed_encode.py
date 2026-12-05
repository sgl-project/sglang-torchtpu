# SPDX-License-Identifier: Apache-2.0
"""Encoding MiniMax-H3 video while it decodes must not change the MP4."""

import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.multimodal_gen.configs.task_type import DataType
from sglang.multimodal_gen.runtime.entrypoints import utils as entry_utils
from sglang.multimodal_gen.runtime.entrypoints.utils import (
    CudaVideoEncoder,
    HostVideoEncoder,
    _try_save_cuda_video_direct,
    save_outputs,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae import (
    AutoencoderKLLegacy,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.encode_while_decoding import (
    EncodeWhileDecoding,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.decoding import (
    MiniMaxH3DecodingStage,
)
from sglang.test.test_utils import CustomTestCase

FPS = 24
SAMPLE_RATE = 24000


def _temporal_vae() -> AutoencoderKLLegacy:
    """The released temporal chunking, with each clip decoded by repetition."""
    vae = AutoencoderKLLegacy.__new__(AutoencoderKLLegacy)
    torch.nn.Module.__init__(vae)
    vae.vae_ratio = 16
    vae.vae_ratio_t = 4
    vae.use_3d_conv = True
    vae.transform = None
    vae.transform_rev = None
    vae.transform_rev_inplace = None
    vae.setup_forward(clip_length=17, token_drop=3)
    vae._adaptive_decode = lambda clip_z: clip_z.repeat_interleave(4, dim=2)
    return vae.eval()


class TestDecodeHandsOutFinishedFrames(CustomTestCase):
    def test_finished_callbacks_preserve_the_decode_buffer_for_fallback(self):
        for device in ("cpu", "cuda"):
            for stream_cat in ("1", "0"):
                with (
                    self.subTest(device=device, stream_cat=stream_cat),
                    mock.patch.dict(
                        os.environ,
                        {"MINIMAX_H3_VAE_DECODER_STREAM_TEMPORAL_CAT": stream_cat},
                    ),
                ):
                    vae = _temporal_vae()
                    latents = torch.randn(1, 3, 31, 2, 2, device=device)
                    expected_decode = vae.decode_base(latents)
                    batch = SimpleNamespace(extra={})
                    parts = []

                    def finish_frames(frames):
                        parts.append(
                            MiniMaxH3DecodingStage._finish_visual_frames(
                                batch, vae, frames, batch_size=1
                            )
                        )

                    decoded = vae.decode_base(latents, on_frames=finish_frames)
                    torch.testing.assert_close(decoded, expected_decode, rtol=0, atol=0)
                    expected_output = vae.processor.revert_tensor(expected_decode)
                    torch.testing.assert_close(
                        torch.cat(parts, dim=2), expected_output, rtol=0, atol=0
                    )
                    fallback = MiniMaxH3DecodingStage._finish_visual_frames(
                        batch, vae, decoded, batch_size=1, runtime_owned=True
                    )
                    torch.testing.assert_close(
                        fallback, expected_output, rtol=0, atol=0
                    )

    def test_every_frame_arrives_once_in_order_and_final(self):
        vae = _temporal_vae()
        latents = torch.randn(1, 3, 31, 2, 2)
        for stream_cat in ("1", "0"):
            with (
                self.subTest(stream_cat=stream_cat),
                mock.patch.dict(
                    os.environ,
                    {"MINIMAX_H3_VAE_DECODER_STREAM_TEMPORAL_CAT": stream_cat},
                ),
            ):
                parts = []
                video = vae.decode_base(
                    latents, on_frames=lambda frames: parts.append(frames.clone())
                )
                self.assertTrue(torch.equal(torch.cat(parts, dim=2), video))
                self.assertEqual(len(parts) > 1, stream_cat == "1")

    def test_trimmed_decodes_refuse_the_callback(self):
        with self.assertRaises(ValueError):
            _temporal_vae().decode_base(
                torch.randn(1, 3, 31, 2, 2), frame_num=100, on_frames=print
            )


@unittest.skipUnless(condition=torch.cuda.is_available(), reason="needs CUDA")
class TestStreamedEncode(CustomTestCase):
    @staticmethod
    def _video(height: int, width: int) -> torch.Tensor:
        generator = torch.Generator(device="cuda").manual_seed(0)
        return torch.rand(3, 30, height, width, device="cuda", generator=generator)

    def test_writes_in_pieces_match_the_one_shot_save(self):
        audio = torch.sin(torch.arange(2 * 2 * SAMPLE_RATE) / 7).reshape(2, -1)
        # 70x90 is not a macroblock multiple, so it also covers the scale filter
        for height, width, with_audio in ((64, 96, False), (70, 90, True)):
            video = self._video(height, width)
            sample_audio = audio if with_audio else None
            sample_rate = SAMPLE_RATE if with_audio else None
            with (
                self.subTest(size=(height, width)),
                tempfile.TemporaryDirectory() as tmp,
            ):
                one_shot, streamed = (
                    Path(tmp, "one_shot.mp4"),
                    Path(tmp, "streamed.mp4"),
                )
                self.assertTrue(
                    _try_save_cuda_video_direct(
                        save_file_path=str(one_shot),
                        sample=(video, sample_audio) if with_audio else video,
                        fps=FPS,
                        audio_sample_rate=sample_rate,
                        output_compression=None,
                    )
                )
                encoder = CudaVideoEncoder.open(
                    str(streamed),
                    device=video.device,
                    height=height,
                    width=width,
                    fps=FPS,
                    num_frames=video.shape[1],
                    audio=sample_audio,
                    audio_sample_rate=sample_rate,
                    max_queued_frames=64,
                )
                for start, end in ((0, 1), (1, 6), (6, 25), (25, 30)):
                    encoder.write(video[:, start:end])
                encoder.close()
                self.assertEqual(one_shot.read_bytes(), streamed.read_bytes())

    def test_concurrent_encodes_both_finish(self):
        # only one staging buffer is cached, so the other one is closed on release
        video = self._video(64, 96)
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp, f"clip_{i}.mp4") for i in range(2)]
            encoders = [
                CudaVideoEncoder.open(
                    str(path),
                    device=video.device,
                    height=64,
                    width=96,
                    fps=FPS,
                    num_frames=video.shape[1],
                )
                for path in paths
            ]
            for encoder in encoders:
                encoder.write(video)
            for encoder in encoders:
                encoder.close()
            self.assertEqual(paths[0].read_bytes(), paths[1].read_bytes())

    def test_a_failed_encode_leaves_no_file(self):
        video = self._video(64, 96)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "clip.mp4")
            encoder = CudaVideoEncoder.open(
                str(path),
                device=video.device,
                height=64,
                width=96,
                fps=FPS,
                num_frames=video.shape[1],
            )
            encoder.write(video[:, :10])
            encoder._process.kill()
            encoder._process.wait()
            try:
                encoder.write(video[:, 10:])
            except RuntimeError:
                pass
            with self.assertRaises((RuntimeError, subprocess.CalledProcessError)):
                encoder.close()
            self.assertFalse(path.exists())


class TestHostStreamedEncode(CustomTestCase):
    """Frames off CUDA: the host encoder writes the worker's save as they arrive."""

    @staticmethod
    def _video(height: int, width: int) -> torch.Tensor:
        generator = torch.Generator().manual_seed(0)
        return torch.rand(3, 30, height, width, generator=generator)

    @staticmethod
    def _save(path: Path, video: torch.Tensor, audio=None, **settings) -> None:
        """The worker's save of a video off CUDA."""
        audio = None if audio is None else audio[None]
        save_outputs(
            [video],
            DataType.VIDEO,
            FPS,
            True,
            lambda idx: str(path),
            audio=audio,
            **settings,
        )

    @staticmethod
    def _open(
        path: Path, video: torch.Tensor, copy_frames=None, **settings
    ) -> HostVideoEncoder:
        """``copy_frames``: the frames of each host copy, else the default's."""
        copy_bytes = entry_utils._HOST_VIDEO_COPY_BYTES
        if copy_frames is not None:
            copy_bytes = copy_frames * 3 * video.shape[2] * video.shape[3]
        with mock.patch.object(entry_utils, "_HOST_VIDEO_COPY_BYTES", copy_bytes):
            return HostVideoEncoder.open(
                str(path),
                device=video.device,
                height=video.shape[2],
                width=video.shape[3],
                fps=FPS,
                num_frames=video.shape[1],
                max_queued_frames=8,
                **settings,
            )

    def test_writes_in_pieces_match_the_worker_save(self):
        audio = torch.sin(torch.arange(2 * 2 * SAMPLE_RATE) / 7).reshape(2, -1)
        with_audio = dict(
            audio=audio,
            audio_sample_rate=SAMPLE_RATE,
            output_compression=63,
            x264_preset="ultrafast",
        )
        # 70x90 is not a macroblock multiple, so it also covers the scale filter
        for height, width, settings in ((64, 96, {}), (70, 90, with_audio)):
            video = self._video(height, width)
            # host copies of 6, 19 and 5 frames, or one of all 30
            for copy_frames in (4, None):
                with (
                    self.subTest(size=(height, width), copy_frames=copy_frames),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    saved = Path(tmp, "saved.mp4")
                    streamed = Path(tmp, "streamed.mp4")
                    self._save(saved, video, **settings)
                    encoder = self._open(streamed, video, copy_frames, **settings)
                    for start, end in ((0, 1), (1, 6), (6, 25), (25, 30)):
                        encoder.write(video[:, start:end])
                    encoder.close()
                    self.assertEqual(saved.read_bytes(), streamed.read_bytes())

    def test_frames_reach_the_host_in_batches(self):
        # every host copy waits on the device, so the writer takes whole batches
        video = self._video(64, 96)
        with tempfile.TemporaryDirectory() as tmp:
            saved, streamed = Path(tmp, "saved.mp4"), Path(tmp, "streamed.mp4")
            self._save(saved, video)
            encoder = self._open(streamed, video, copy_frames=10)
            batches, put = [], encoder._queue.put

            def record(batch):
                batches.append(None if batch is None else len(batch))
                put(batch)

            with mock.patch.object(encoder._queue, "put", record):
                for start in range(0, 30, 3):
                    encoder.write(video[:, start : start + 3])
                encoder.close()
            self.assertEqual(batches, [12, 12, 6, None])
            self.assertEqual(saved.read_bytes(), streamed.read_bytes())

    def test_a_failed_or_aborted_encode_leaves_no_file(self):
        video = self._video(64, 96)
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(tempfile, "tempdir", tmp),
        ):
            # another frame size: the save raises, or the batch of both does
            for copy_frames in (1, None):
                failed = self._open(Path(tmp, "failed.mp4"), video, copy_frames)
                failed.write(video[:, :10])
                failed.write(video[:, 10:, :32])
                with self.assertRaises(RuntimeError):
                    failed.close()
                self.assertFalse(failed._thread.is_alive())
                self.assertEqual(os.listdir(tmp), [])
            path = Path(tmp, "aborted.mp4")
            aborted = self._open(
                path,
                video,
                copy_frames=1,
                audio=torch.zeros(2, SAMPLE_RATE),
                audio_sample_rate=SAMPLE_RATE,
            )
            aborted.write(video[:, :10])
            deadline = time.monotonic() + 60
            while not path.exists() and time.monotonic() < deadline:
                time.sleep(0.01)  # ffmpeg has started on the frames
            self.assertTrue(path.exists())
            aborted.abort()
            self.assertEqual(os.listdir(tmp), [])  # no MP4, no WAV

    def test_encode_while_decoding_takes_frames_off_cuda(self):
        video = self._video(64, 96)
        request = SimpleNamespace(
            fps=FPS, num_frames=30, output_compression=None, x264_preset=None
        )
        with tempfile.TemporaryDirectory() as tmp:
            saved, streamed = Path(tmp, "saved.mp4"), Path(tmp, "out", "streamed.mp4")
            self._save(saved, video)
            stream = EncodeWhileDecoding(str(streamed), request)
            for frames in video[None].split(7, dim=2):
                stream(frames)
            self.assertEqual(stream.finish(), [str(streamed)])
            self.assertEqual(saved.read_bytes(), streamed.read_bytes())


if __name__ == "__main__":
    unittest.main(verbosity=3)
