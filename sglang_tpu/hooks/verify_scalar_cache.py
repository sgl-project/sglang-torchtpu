# SPDX-License-Identifier: Apache-2.0
"""The spec verify's global num_token_non_padded from a per-bucket device copy
without attention DP (SGLANG_TPU_DSV41_VERIFY_SCALAR_CACHE).

Why: on the TP8 layout (attention DP 1, EP4; the c4 recipe) every verify's
     ForwardBatch.init_new uploads the global non-padded count as a fresh pinned
     0-d tensor (_init_num_token_non_padded's .to(device)): 138 us of rank 0's host
     loop per cycle at 6 rows (T-181 py-spy, lab B-42). The value is the verify's
     padded rows, bucket x verify rows, so a handful of values serve every verify.
     SGLANG_TPU_NATIVE_MLP_SYNC_SCALAR_CACHE caches the same scalar, but only inside
     its attention-DP scope; without attention DP it never engages.
How: registered only with the env set; off, nothing is registered.
     1. AROUND TpuSpecWorker._prepare_verify_forward_batch: a plain verify build
        (attention DP off, no mixed plan, no extend in the batch) opens a scope.
        With attention DP on this hook passes through (the MLP-sync cache covers it).
     2. AROUND ForwardBatch._init_num_token_non_padded, inside the scope: the
        original's input_ids branch with the count taken from
        mlp_sync_cache.verify_count_scalar (one read-only 0-d tensor per
        (value, dtype, device), private to that module, version-checked). The first
        lookup uploads every verify bucket's count (bucket x verify rows), so a
        bucket never mixes a fresh upload with the cached buffer.
     Same dtype, shape, device and value as the upload it replaces; no device op,
     program input or compile key is added.
Upstream PR or issue: not filed (plugin-only; no core seam needed).
Remove when: the device-resident spec cycle builds the count on device.
"""

from __future__ import annotations

import logging
import threading

import torch

from sglang.srt.plugins.hook_registry import HookType

logger = logging.getLogger(__name__)

# The engagement line: first event of a kind, then every _LOG_EVERY events.
_LOG_EVERY = 4096

_state = threading.local()
_prefilled: set[str] = set()
_counts = {"scope": 0, "skip_dp": 0, "skip_mixed": 0, "skip_extend": 0, "cached": 0}


def _count(kind: str) -> None:
    _counts[kind] += 1
    n = _counts[kind]
    if n == 1 or n % _LOG_EVERY == 0:
        logger.info(
            "[dsv41] site=verify_scalar_cache event=%s used=%s %s",
            kind,
            not kind.startswith("skip"),
            " ".join(f"{k}={v}" for k, v in _counts.items()),
        )


def _scope_worker():
    return getattr(_state, "worker", None)


def _prefill_bucket_scalars(worker, device) -> None:
    from sglang_tpu.hooks.mlp_sync_cache import verify_count_scalar

    _prefilled.add(str(device))
    rows = int(worker.num_verify_rows)
    for bucket in worker._b_bucketer().buckets:
        verify_count_scalar(int(bucket) * rows, torch.int32, device)


def prepare_verify_forward_batch(original, worker, batch, spec_info, *args, **kwargs):
    """AROUND TpuSpecWorker._prepare_verify_forward_batch: the verify build's scope."""
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled

    if _scope_worker() is not None:
        return original(worker, batch, spec_info, *args, **kwargs)
    if is_dp_attention_enabled():
        _count("skip_dp")
        return original(worker, batch, spec_info, *args, **kwargs)
    if batch.mixed_verify is not None:
        _count("skip_mixed")
        return original(worker, batch, spec_info, *args, **kwargs)
    if batch.is_extend_in_batch:
        _count("skip_extend")
        return original(worker, batch, spec_info, *args, **kwargs)
    _count("scope")
    _state.worker = worker
    try:
        return original(worker, batch, spec_info, *args, **kwargs)
    finally:
        _state.worker = None


def init_num_token_non_padded(original, forward_batch, *args, device, **kwargs):
    """AROUND ForwardBatch._init_num_token_non_padded: the cached global count in
    the scope (the input_ids branch of the original; others run it)."""
    from sglang.srt.model_executor.forward_batch_info import (
        _kernel_writes_metadata,
        enable_num_token_non_padded,
    )
    from sglang_tpu.hooks.mlp_sync_cache import verify_count_scalar

    worker = _scope_worker()
    if (
        worker is None
        or forward_batch.input_ids is None
        or _kernel_writes_metadata(device)
    ):
        return original(forward_batch, *args, device=device, **kwargs)
    num_tokens = len(forward_batch.input_ids)
    if enable_num_token_non_padded():
        if str(device) not in _prefilled:
            _prefill_bucket_scalars(worker, device)
        forward_batch.global_num_token_non_padded = verify_count_scalar(
            num_tokens, torch.int32, device
        )
        _count("cached")
    forward_batch.global_num_token_non_padded_cpu = num_tokens
    return None


def reset() -> None:
    """Drop the prefill marks and counters (tests); mlp_sync_cache owns the scalars."""
    _prefilled.clear()
    _state.worker = None
    for key in _counts:
        _counts[key] = 0


def hook_specs() -> list[tuple]:
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_VERIFY_SCALAR_CACHE.get():
        return []
    return [
        (
            "sglang_tpu.experimental.speculative.base_spec_worker.TpuSpecWorker"
            "._prepare_verify_forward_batch",
            prepare_verify_forward_batch,
            HookType.AROUND,
        ),
        (
            "sglang.srt.model_executor.forward_batch_info.ForwardBatch"
            "._init_num_token_non_padded",
            init_num_token_non_padded,
            HookType.AROUND,
        ),
    ]
