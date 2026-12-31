# SPDX-License-Identifier: Apache-2.0
"""Speculative TP sync broadcasts run with eager deferral off.

broadcast_undeferred
  Why: under SGLANG_TPU_EAGER_MODE=DEFER_AND_FUSE (the Kimi-K3 serving mode), the
       in-place torch.distributed.broadcast in SpecTpSync.sync does not deliver
       rank 0's tensor: receivers read garbage (int64 token 227 arrives as
       0xe300e300e3) or zeros, and rank 0 later blocks in the collective, which
       hangs TpuBlockSpecWorker's sampled-draft warmup. DEFER_NEVER is correct.
  How: AROUND SpecTpSync.sync: run it inside
       torch.tpu.set_eager_mode(torch.tpu.EagerMode.DEFER_NEVER).
  Upstream PR or issue: not filed yet (torch_tpu in-place collective under
       DEFER_AND_FUSE).
  Remove when: torch_tpu materializes deferred inputs of in-place collectives
       under DEFER_AND_FUSE.

sampler_sync_undeferred
  Why: core Sampler._sync_token_ids_across_tp uses MIN all-reduce, which is
       unsupported on TPU, and an in-place broadcast under DEFER_AND_FUSE
       corrupts tokens or hangs. TpuSampler runs its own undeferred broadcast,
       but --sampling-backend pytorch (which prefill context parallelism
       forces) builds core's Sampler.
  How: AROUND Sampler._sync_token_ids_across_tp: delegate to TPU's undeferred
       broadcast helper (sync_tpu_token_ids_across_tp).
  Upstream PR or issue: as above.
  Remove when: as above.
"""

from __future__ import annotations

import torch


def broadcast_undeferred(original, sync, site, values: torch.Tensor) -> torch.Tensor:
    with torch.tpu.set_eager_mode(torch.tpu.EagerMode.DEFER_NEVER):
        return original(sync, site, values)


def sampler_sync_undeferred(
    original, sampler, batch_next_token_ids: torch.Tensor, sampling_info
):
    # Keep non-TPU tensors (e.g. CPU gloo unit tests with plugins loaded) on
    # core Sampler's path; TPU tensors use undeferred broadcast.
    if batch_next_token_ids.device.type != "tpu":
        return original(sampler, batch_next_token_ids, sampling_info)
    from sglang_tpu.sampler import sync_tpu_token_ids_across_tp

    return sync_tpu_token_ids_across_tp(batch_next_token_ids, sampling_info)
