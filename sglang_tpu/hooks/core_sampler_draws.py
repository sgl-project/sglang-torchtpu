# SPDX-License-Identifier: Apache-2.0
"""Core's Sampler draws its sorted top-p / min-p batches as TpuSampler does.

Why: --sampling-backend pytorch builds core's Sampler; every Kimi-K3.1 P/D role
     pins it and prefill context parallelism forces it. A top-p / min-p batch
     with a row that has no top-k sorts the whole vocabulary there and scatters
     through boolean masks, programs that every new live row count compiles
     while serving: on the four-layer Kimi-K3.1 P/D pair, the first four
     concurrent top-p requests of 256 tokens take 40.5 s, against 7.0 s
     drawing as TpuSampler.
How: AROUND Sampler._sample_from_probs: such a batch of TPU tensors, unseeded,
     draws through TpuSampler._sample_from_probs (binary-search filter,
     exponential race), which reads no sampler state, on its rows padded to a
     power of two, so every live row count in a bucket shares the draw's
     programs. Every other batch keeps the wrapped method: plain and top-k-only
     batches, batches whose rows all have a top-k (core's torch.topk path),
     seeded batches and a TpuSampler's own calls, so another AROUND hook on it
     (hooks/request_seeds.py) composes in either order. A bucket's programs
     compile the first time a batch draws on it. Registered while
     SGLANG_TPU_ENABLE_BSEARCH_SAMPLING is on (the default).
Upstream PR or issue: not filed. A sampler seam would let a platform supply the
     probability draw of every sampling backend.
Remove when: core's Sampler takes a platform draw, or the TPU P/D roles serve
     the "tpu" sampling backend.
"""

from __future__ import annotations

from dataclasses import replace

from sglang_tpu.envs import envs
from sglang_tpu.row_pad import pad_rows, row_bucket

# Ghost rows, as tpu_filter_probs pads them: zero probs, k=0, top_p=1, min_p=0.
_PARAM_FILLS = (("top_ks", 0), ("top_ps", 1.0), ("min_ps", 0.0))


def draws_here(sampler, probs, sampling_info, simple_sampling_case) -> bool:
    """Whether this is an unseeded top-p / min-p batch with a row whose top-k
    does not cut the vocabulary, which core's pytorch filter sorts whole."""
    from sglang_tpu import sampler as tpu_sampler

    if (
        simple_sampling_case
        or sampling_info.sampling_seed is not None
        or isinstance(sampler, tpu_sampler.TpuSampler)
        or not (sampling_info.need_top_p_sampling or sampling_info.need_min_p_sampling)
        # Elsewhere TpuSampler sorts too, and that sort rejects the ghost rows.
        or not tpu_sampler._use_bsearch_filtering(probs)
    ):
        return False
    # Otherwise core sorts only the max_top_k leading columns (torch.topk).
    max_top_k = sampling_info.max_top_k
    return max_top_k is None or max_top_k >= probs.shape[-1]


def draw_on_row_bucket(sampler, probs, sampling_info, positions):
    from sglang_tpu.sampler import TpuSampler

    rows = probs.shape[0]
    bucket = row_bucket(rows)
    if bucket == rows:
        return TpuSampler._sample_from_probs(
            sampler, probs, sampling_info, positions, False
        )
    padded_info = replace(
        sampling_info,
        **{
            name: pad_rows(getattr(sampling_info, name), bucket, fill)
            for name, fill in _PARAM_FILLS
        },
    )
    token_ids, capture = TpuSampler._sample_from_probs(
        sampler, pad_rows(probs, bucket), padded_info, positions, False
    )
    return token_ids[:rows], capture


def draw_as_tpu_sampler(
    original, sampler, probs, sampling_info, positions, simple_sampling_case
):
    if not draws_here(sampler, probs, sampling_info, simple_sampling_case):
        return original(sampler, probs, sampling_info, positions, simple_sampling_case)
    return draw_on_row_bucket(sampler, probs, sampling_info, positions)


def hook_specs():
    if not envs.SGLANG_TPU_ENABLE_BSEARCH_SAMPLING.get():
        return []

    from sglang.srt.plugins.hook_registry import HookType

    return [
        (
            "sglang.srt.layers.sampler.Sampler._sample_from_probs",
            draw_as_tpu_sampler,
            HookType.AROUND,
        )
    ]
