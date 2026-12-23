# SPDX-License-Identifier: Apache-2.0
"""Per-request sampling seeds without --enable-deterministic-inference.

Why: core fills SamplingBatchInfo.sampling_seed only under
     --enable-deterministic-inference, which it refuses for the TPU attention
     backends, so a request's ``seed`` never reached the TPU sampler.
How: AROUND SamplingBatchInfo.from_schedule_batch: attach row seeds
     (sampling.request_seeds) when some request of a non-speculative batch is
     seeded.
     AROUND SamplingBatchInfo.merge_batch: give the side without seeds random
     row seeds first, so _merge_params concatenates both. AROUND
     SamplingBatchInfo.filter_batch: drop host seeds once no seeded row remains,
     so unseeded batches return to the unseeded sampler. AROUND
     Sampler._sample_from_probs: core's samplers (the pytorch backend that P/D
     roles pin) draw seeded batches as TpuSampler does, not through core's
     float64 multinomial_with_seed, which compiles while serving.
Upstream PR or issue: not filed. Core could attach a request's seed regardless
     of deterministic inference.
Remove when: core attaches per-request seeds outside deterministic inference.
"""

from __future__ import annotations

import torch

from sglang.srt.utils.device import is_pin_memory_available
from sglang_tpu.experimental.sampling.sampling_batch_info import is_host_padded
from sglang_tpu.sampling.request_seeds import (
    has_user_seed,
    random_row_seeds,
    row_seeds,
)


def _store_row_seeds(info, seeds: torch.Tensor) -> None:
    """Attach [len(info)] int64 host seeds where info keeps its sampling params."""
    if is_host_padded(info):
        info.set_row_seeds(seeds)
        return
    device = info.temperatures.device
    info.sampling_seed = (
        seeds if device.type == "cpu" else seeds.to(device, non_blocking=True)
    )


def attach_request_seeds(
    original, cls, batch, vocab_size, *, sampling_params_on_cpu=False
):
    info = original(
        cls, batch, vocab_size, sampling_params_on_cpu=sampling_params_on_cpu
    )
    # The TPU spec worker refuses seeded batches; spec servers ignore seeds.
    if info.sampling_seed is None and batch.spec_algorithm.is_none():
        seeds = row_seeds(
            [req.sampling_params.sampling_seed for req in batch.reqs],
            pin_memory=is_pin_memory_available(info.device),
        )
        if seeds is not None:
            _store_row_seeds(info, seeds)
    return info


def merge_request_seeds(original, info, other):
    if (info.sampling_seed is None) != (other.sampling_seed is None):
        unseeded = info if info.sampling_seed is None else other
        _store_row_seeds(
            unseeded,
            random_row_seeds(
                len(unseeded), pin_memory=is_pin_memory_available(unseeded.device)
            ),
        )
    return original(info, other)


def filter_request_seeds(original, info, keep_indices, keep_indices_device):
    result = original(info, keep_indices, keep_indices_device)
    seeds = info.sampling_seed
    # Device seeds stay: reading them back would sync the scheduler.
    if (
        seeds is not None
        and seeds.device.type == "cpu"
        and not has_user_seed(seeds, len(info))
    ):
        info.sampling_seed = None
    return result


def sample_seeded_batches(
    original, sampler, probs, sampling_info, positions, simple_sampling_case
):
    if sampling_info.sampling_seed is None:
        return original(sampler, probs, sampling_info, positions, simple_sampling_case)
    from sglang_tpu.sampler import sample_seeded_rows

    return sample_seeded_rows(
        probs, sampling_info, positions, sampling_info.sampling_mask_batch_indices
    )


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType

    info = "sglang.srt.sampling.sampling_batch_info.SamplingBatchInfo"
    return [
        (f"{info}.from_schedule_batch", attach_request_seeds, HookType.AROUND),
        (f"{info}.merge_batch", merge_request_seeds, HookType.AROUND),
        (f"{info}.filter_batch", filter_request_seeds, HookType.AROUND),
        (
            "sglang.srt.layers.sampler.Sampler._sample_from_probs",
            sample_seeded_batches,
            HookType.AROUND,
        ),
    ]
