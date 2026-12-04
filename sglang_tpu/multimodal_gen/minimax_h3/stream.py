# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 on TPU workers: the output rank writes the mp4 while the VAE decodes.

Runtime patch, tracked debt:
- Why: the H3 decode stage hands the output rank's finished frames to
  ``EncodeWhileDecoding`` as they decode, but its encoder (CudaVideoEncoder)
  opens only for CUDA frames: on TPU the worker encodes the mp4 (libx264 and
  AAC, on the host) only after every frame is decoded. The stage's check also
  turns the stream off for servers with --enable-torch-compile, which guards a
  compiled VAE decode that ``TpuOOTPlatform.supports_vae_torch_compile`` never
  allows.
- How: HookRegistry entries (``multimodal_gen/hooks.py``) on the H3 decode
  stage and the worker's save, for frames off CUDA. The stage's
  ``streamed_video_output_path`` hands the output path to the flat unit
  schedule (minimax_h3/decode.py) instead of the stage's own stream. On the
  output rank the flat decode starts the worker's own save
  (``save_materialized_output``) on a thread after the rank's first unit, with
  the audio the stage decoded before the video, and feeds it each run of
  frames the stock ``decode_temporal`` finishes (its ``on_frames``), as the
  stage would finish them (``_finish_visual_frames``, ``post_decoding``) and
  the save would convert them; the thread copies them to the host as they
  come. The worker's ``save_outputs`` then waits for that file. On 4 or more
  ranks the output rank's first wave is lighter (:func:`lead_rank`), so its
  save starts while the other ranks decode. Any failure falls back to the
  worker's save.
- Upstream PR or issue: none.
- Remove when: EncodeWhileDecoding has an encoder for non-CUDA frames and its
  check asks the platform whether it compiles the VAE.
"""

from __future__ import annotations

import contextlib
import contextvars
import copy
import dataclasses
import os
import queue
import threading
from typing import Any

import torch

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# Seconds the worker's save waits for the streamed mp4 before encoding again.
STREAM_SAVE_TIMEOUT_S = 600.0
# Decode groups this small keep even waves: on 2 ranks those give each rank
# the stock tiled decode's tiles, and so its calls the stock grouping.
LEAD_MIN_RANKS = 4

_END = object()
_ABORT = object()


class _StreamedFrames(list):
    """A video's frames for the stock save, read from the writer's queue.

    A list to the save, with the request's frame count. ``frames[0]``, which the
    save reads for the size before it encodes, waits for the first chunk; the
    single iteration copies each uint8 chunk to the host and yields its frames
    until the input ends.
    """

    def __init__(self, chunks: queue.Queue, num_frames: int):
        super().__init__()
        self._chunks = chunks
        self._num_frames = num_frames
        self._head: list | None = None
        self._iterated = False

    def __len__(self) -> int:
        return self._num_frames

    def __bool__(self) -> bool:
        return True

    def _next_chunk(self) -> list | None:
        chunk = self._chunks.get()
        if chunk is _ABORT:
            raise RuntimeError("MiniMax H3 streamed mp4 save aborted")
        if chunk is _END:
            return None
        return list(chunk.cpu().numpy())

    def __getitem__(self, index):
        if index != 0 or self._iterated:
            raise IndexError("MiniMax H3 streamed frames: only frames[0] reads ahead")
        if self._head is None:
            self._head = self._next_chunk()
            if not self._head:
                raise RuntimeError("MiniMax H3 streamed mp4 save got no frames")
        return self._head[0]

    def __iter__(self):
        if self._iterated:
            raise RuntimeError("MiniMax H3 streamed frames were consumed already")
        self._iterated = True
        frames, self._head = self._head, None
        while True:
            if frames is None:
                frames = self._next_chunk()
                if frames is None:
                    return
            yield from frames
            frames = None


class StreamedSave:
    """The worker's save of one video on a thread, fed uint8 frames
    ([t, H, W, 3] on the device) while they decode."""

    def __init__(
        self,
        path: str,
        *,
        num_frames: int,
        fps: int,
        audio: Any,
        audio_sample_rate: int | None,
        output_compression: int | None,
        x264_preset: str | None,
    ):
        self.path = path
        self._chunks: queue.Queue = queue.Queue()
        self._frames = _StreamedFrames(self._chunks, num_frames)
        self._fps = fps
        self._audio = audio
        self._kwargs = dict(
            audio_sample_rate=audio_sample_rate,
            output_compression=output_compression,
            x264_preset=x264_preset,
        )
        self.error: BaseException | None = None
        self._done = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="minimax-h3-mp4", daemon=True
        )
        self._thread.start()

    def put(self, frames: torch.Tensor) -> None:
        self._chunks.put(frames)

    def end(self) -> None:
        """No more frames: the save finishes the file."""
        self._chunks.put(_END)

    def abort(self) -> None:
        self._chunks.put(_ABORT)

    def wait(self, timeout: float | None = None) -> bool:
        """Whether the save ended (in time) and wrote the whole video."""
        return self._done.wait(timeout) and self.error is None

    def _run(self) -> None:
        from sglang.multimodal_gen.configs.task_type import DataType
        from sglang.multimodal_gen.runtime.entrypoints.utils import (
            MaterializedOutput,
            save_materialized_output,
        )

        try:
            save_materialized_output(
                MaterializedOutput(
                    sample=None, frames=self._frames, audio=self._audio, fps=self._fps
                ),
                DataType.VIDEO,
                self.path,
                save_output=True,
                **self._kwargs,
            )
        except BaseException as exc:
            self.error = exc
            # Release the device chunks the save will not read.
            with contextlib.suppress(queue.Empty):
                while True:
                    self._chunks.get_nowait()
        finally:
            self._audio = None
            self._done.set()


@dataclasses.dataclass
class _Request:
    """One H3 decode-stage call on this rank."""

    stage: Any
    batch: Any
    server_args: Any
    # Where the output rank streams the mp4, if this request streams.
    path: str | None = None
    # The stage's audio decode (the output rank decodes it before the video).
    audio: dict | None = None
    save: StreamedSave | None = None


_REQUEST: contextvars.ContextVar[_Request | None] = contextvars.ContextVar(
    "minimax_h3_stream_request", default=None
)
# Output path -> its streamed save, on the output rank, until the worker takes it.
_SAVES: dict[str, StreamedSave] = {}


def output_rank(group) -> int | None:
    """The decode-group rank of the replica's rank 0, where the worker saves:
    the rank that streams the mp4."""
    from sglang.multimodal_gen.runtime.distributed import get_replica_group

    owner = get_replica_group().ranks[0]
    ranks = list(group.ranks)
    return ranks.index(owner) if owner in ranks else None


def lead_rank(group, rank: int | None) -> int | None:
    """``rank`` (the output rank) on decode groups of LEAD_MIN_RANKS or more:
    the rank whose first wave is lighter (minimax_h3/decode.py plan_waves)."""
    return rank if group.world_size >= LEAD_MIN_RANKS else None


def clip_writer(vae) -> _ClipWriter | None:
    """The output rank's writer for this decode, if its request streams."""
    request = _REQUEST.get()
    if request is None or request.path is None or request.audio is None:
        return None
    return _ClipWriter(vae, request)


class _ClipWriter:
    """The streamed save of one decode: :meth:`start` after the output rank's
    first unit, then each run of frames the stock ``decode_temporal`` finishes
    (``on_frames``), then :meth:`finish`."""

    def __init__(self, vae, request: _Request):
        self.vae = vae
        self.request = request

    def start(self) -> None:
        try:
            self.request.save = _start_save(self.request)
        except Exception:
            logger.warning(
                "MiniMax H3 streamed mp4 save did not start; saving after decode",
                exc_info=True,
            )
            self.request.save = None

    def __call__(self, frames: torch.Tensor) -> None:
        save = self.request.save
        if save is None:
            return
        try:
            save.put(_pixels(self.vae, self.request, frames))
        except Exception:
            logger.warning(
                "MiniMax H3 streamed mp4 save stopped; saving after decode",
                exc_info=True,
            )
            _abort_save(self.request)

    def finish(self) -> None:
        if self.request.save is not None:
            self.request.save.end()


def _pixels(vae, request: _Request, frames: torch.Tensor) -> torch.Tensor:
    """Decoded frames as the saved ones: [t, H, W, 3] uint8 on the device.

    The decode stage's steps after the video decode (``_finish_visual_frames``,
    ``post_decoding``) and the save's conversion of sample 0, per element as on
    the whole video.
    """
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages import (
        decoding,
    )
    from sglang.multimodal_gen.runtime.platforms import current_platform

    frames = decoding.MiniMaxH3DecodingStage._finish_visual_frames(
        request.batch, vae, frames, batch_size=1
    )
    with torch.autocast(device_type=current_platform.device_type, enabled=False):
        server_args = request.server_args
        frames = server_args.pipeline_config.post_decoding(frames, server_args)
        sample = frames[0]
        if sample.dim() == 3:
            sample = sample.unsqueeze(1)
        sample = (sample * 255).clamp(0, 255).to(torch.uint8)
        return sample.permute(1, 2, 3, 0).contiguous()


def _start_save(request: _Request) -> StreamedSave:
    from sglang.multimodal_gen.runtime.entrypoints.utils import select_output_audio
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages import (
        decoding,
    )

    # A save the worker never took belongs to a request that failed later.
    for stale in list(_SAVES.values()):
        _discard(stale, keep_complete=True)
    _SAVES.clear()
    payload = request.audio
    # The audio the worker's save takes: the stage's output layout, sample 0.
    audio = select_output_audio(
        decoding._canonical_output_audio_waveform(payload["waveform"], batch_size=1), 0
    )
    batch = request.batch
    save = StreamedSave(
        request.path,
        num_frames=int(batch.num_frames or 1),
        fps=batch.fps,
        audio=audio,
        audio_sample_rate=int(payload["sample_rate"]),
        output_compression=batch.output_compression,
        x264_preset=batch.x264_preset,
    )
    _SAVES[save.path] = save
    return save


def _discard(save: StreamedSave, *, keep_complete: bool = False) -> None:
    """Stop a streamed save and remove what it wrote (a whole file on request)."""
    save.abort()
    if save.wait(60.0) and keep_complete:
        return
    with contextlib.suppress(OSError):
        os.remove(save.path)


def _abort_save(request: _Request) -> None:
    save, request.save = request.save, None
    if save is None:
        return
    if _SAVES.get(save.path) is save:
        del _SAVES[save.path]
    _discard(save)


def decode_stage_forward(original, stage, batch, server_args):
    """``MiniMaxH3DecodingStage.forward``: the call's request for the hooks
    below; a failure stops its streamed save and removes the file."""
    request = _Request(stage, batch, server_args)
    token = _REQUEST.set(request)
    try:
        return original(stage, batch, server_args)
    except BaseException:
        _abort_save(request)
        raise
    finally:
        _REQUEST.reset(token)


def keep_stage_audio(original, stage, audio_latent, server_args):
    """``MiniMaxH3DecodingStage._decode_audio``: the payload, also kept for the
    streamed save (the stage decodes the audio before the video)."""
    payload = original(stage, audio_latent, server_args)
    request = _REQUEST.get()
    if request is not None and request.stage is stage and request.audio is None:
        request.audio = payload
    return payload


def stream_from_flat_decode(original, batch, server_args, batch_size):
    """``streamed_video_output_path`` in the H3 decode stage: for frames off
    CUDA the stage's own stream stays off and the path goes to the flat decode
    (:func:`clip_writer`); a server whose platform compiles no VAE is judged
    as if --enable-torch-compile were off."""
    request = _REQUEST.get()
    device = getattr(getattr(batch, "latents", None), "device", None)
    if request is None or getattr(device, "type", None) == "cuda":
        return original(batch, server_args, batch_size)
    if not getattr(batch, "is_warmup", False):
        request.path = original(
            batch, _without_uncompiled_flag(server_args), batch_size
        )
    return None


def _without_uncompiled_flag(server_args):
    """``server_args``, or a copy with --enable-torch-compile off where the
    platform compiles no VAE decode."""
    if not server_args.enable_torch_compile:
        return server_args
    from sglang.multimodal_gen.runtime.platforms import current_platform

    if current_platform.supports_vae_torch_compile():
        return server_args
    eager = copy.copy(server_args)
    eager.enable_torch_compile = False
    return eager


def wait_for_streamed_save(
    original, outputs, data_type, fps, save_output, build_output_path, **kwargs
):
    """The worker's ``save_outputs``: the streamed file of a single video once
    it is complete, else the stock save."""
    from sglang.multimodal_gen.configs.task_type import DataType

    if (
        _SAVES
        and save_output
        and data_type == DataType.VIDEO
        and len(outputs) == 1
        and kwargs.get("samples_out") is None
        and kwargs.get("audios_out") is None
        and kwargs.get("frames_out") is None
        and not kwargs.get("enable_frame_interpolation")
        and not kwargs.get("enable_upscaling")
    ):
        path = build_output_path(0)
        save = _SAVES.pop(path, None)
        if save is not None:
            if save.wait(STREAM_SAVE_TIMEOUT_S):
                return [path]
            logger.warning(
                "MiniMax H3 streamed mp4 save failed (%s); saving again", save.error
            )
            _discard(save)
    return original(outputs, data_type, fps, save_output, build_output_path, **kwargs)
