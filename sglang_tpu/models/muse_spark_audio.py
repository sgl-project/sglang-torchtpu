# SPDX-License-Identifier: Apache-2.0
# Adapted for SGLang-TorchTPU from vllm-project/vllm-torchtpu (Apache-2.0).
# Source: src/vllm_torchtpu/models/vllm/muse_spark/audio.py
"""Muse Spark bucketed waveform AutoEncoder for TPU.

Right-pads waveforms on the host to power-of-two token buckets and batch sizes
so ``_encode`` runs a bounded set of static shapes. Every layer is causal or
per-token, so right padding leaves the kept tokens unchanged.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F

from sglang.srt.configs.muse_spark import MuseSparkAudioConfig
from sglang.srt.layers.muse_spark.muse_spark_audio import (
    AudioEncoder as UpstreamAudioEncoder,
)
from sglang.srt.utils import next_power_of_2

# Minimum token bucket width and per-forward padded-token budget for batching;
# waveforms longer than _MAX_FORWARD_TOKENS run alone in a batch of one.
_MIN_BUCKET_TOKENS = 16
_MAX_FORWARD_TOKENS = 4096


def audio_bucket_tokens(num_tokens: int, max_bucket: int | None = None) -> int:
    """Return the padded token length for a waveform of ``num_tokens`` tokens."""
    bucket = max(_MIN_BUCKET_TOKENS, next_power_of_2(max(num_tokens, 1)))
    if max_bucket is not None:
        bucket = min(bucket, max(max_bucket, num_tokens))
    return bucket


def max_batch_rows(bucket: int, max_batch_tokens: int) -> int:
    """Largest power-of-two batch of ``bucket``-token rows within the budget."""
    rows = max(1, min(max_batch_tokens, _MAX_FORWARD_TOKENS) // bucket)
    return 1 << (rows.bit_length() - 1)


def reachable_audio_shapes(
    max_tokens: int, max_items: int, max_step_tokens: int
) -> list[tuple[int, int]]:
    """Return every ``(bucket_tokens, padded_batch)`` shape ``forward`` can run."""
    last = audio_bucket_tokens(max_tokens, max_step_tokens)
    buckets = [_MIN_BUCKET_TOKENS]
    while buckets[-1] < last:
        buckets.append(min(buckets[-1] * 2, last))
    shapes: list[tuple[int, int]] = []
    for i, bucket in enumerate(buckets):
        min_tokens = buckets[i - 1] + 1 if i else 1
        items = max(1, min(max_items, max_step_tokens // min_tokens))
        batch = 1
        largest = min(next_power_of_2(items), max_batch_rows(bucket, max_step_tokens))
        while batch <= largest:
            shapes.append((bucket, batch))
            batch *= 2
    return shapes


def _sync_tpu_async(tensor: torch.Tensor) -> None:
    if tensor.device.type != "tpu":
        return
    # Close the deferred TPU program at the static bucket shape so variable-length
    # output slicing does not fuse raw lengths into it.
    from torch_tpu._internal.sync.sync import synchronize

    synchronize([tensor], wait=False)


class AudioEncoder(UpstreamAudioEncoder):
    """Upstream Muse Spark AudioEncoder with bucketed, batched waveform encoding."""

    def __init__(self, config: MuseSparkAudioConfig) -> None:
        super().__init__(config)
        self.config = config

    def forward(
        self,
        waveforms: list[torch.Tensor],
        *,
        post: Callable[[torch.Tensor], torch.Tensor] | None = None,
        max_batch_tokens: int | None = None,
    ) -> list[torch.Tensor]:
        if not waveforms:
            return []
        param = next(self.parameters())
        samples = [
            wav.detach().to("cpu").reshape(-1, self.input_channels) for wav in waveforms
        ]
        if any(sample.shape[0] == 0 for sample in samples):
            raise ValueError("Muse Spark audio encoder received an empty waveform")
        num_tokens = [-(-sample.shape[0] // self.patch_size) for sample in samples]
        buckets: dict[int, list[int]] = {}
        for index, count in enumerate(num_tokens):
            buckets.setdefault(audio_bucket_tokens(count, max_batch_tokens), []).append(
                index
            )

        batches: list[tuple[int, list[int]]] = []
        batch_budget = max_batch_tokens or _MAX_FORWARD_TOKENS
        for bucket, indices in buckets.items():
            rows_per_batch = max_batch_rows(bucket, batch_budget)
            batches.extend(
                (bucket, indices[i : i + rows_per_batch])
                for i in range(0, len(indices), rows_per_batch)
            )

        embeds: dict[int, torch.Tensor] = {}
        for bucket, indices in batches:
            length = bucket * self.patch_size
            rows = [
                F.pad(samples[i], (0, 0, 0, length - samples[i].shape[0]))
                for i in indices
            ]
            rows.extend(
                torch.zeros_like(rows[0])
                for _ in range(next_power_of_2(len(rows)) - len(rows))
            )
            batch = torch.stack(rows).to(device=param.device, dtype=param.dtype)
            out = self._encode(batch)
            if post is not None:
                out = post(out)
            _sync_tpu_async(out)
            for row, index in enumerate(indices):
                embeds[index] = out[row, : num_tokens[index]]
        return [embeds[index] for index in range(len(waveforms))]


__all__ = [
    "AudioEncoder",
    "audio_bucket_tokens",
    "max_batch_rows",
    "reachable_audio_shapes",
]
