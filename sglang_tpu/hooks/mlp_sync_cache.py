# SPDX-License-Identifier: Apache-2.0
"""Spec verify MLP-sync / DP prep without redundant host-to-device uploads
(SGLANG_TPU_NATIVE_MLP_SYNC_CACHE; native host route, step 1).

Why: at c4 the busy DP rank is host-paced. Each verify forward's ForwardBatch.init_new
     uploads the live DP counts twice (init_mlp_sync_metadata) and the global
     num_token_non_padded once (_init_num_token_non_padded), and
     prepare_mlp_sync_batch builds two fresh host tensors per forward (draft and
     verify) as the sources of its padded-count copies. The two init_mlp_sync_metadata
     uploads are dead: set_bucket_dp_metadata replaces every DP field they set before
     anything reads them. The scalar and the copy sources take a few values per
     batch bucket.
How: registered only with the env set; off, nothing is registered and every path is
     unchanged.
     1. AROUND TpuSpecWorker._prepare_verify_forward_batch: a plain verify build
        (attention DP on, no mixed plan, no extend in the batch) opens a scope.
        After it returns, the scope checks that set_bucket_dp_metadata replaced both
        host-built count tensors, and raises otherwise.
        With SGLANG_TPU_NATIVE_MLP_SYNC_CACHE_MIXED as well, a MIXED step's verify
        half (batch.mixed_verify set) opens the scope too (event scope_mixed). Its
        build is the same: the worker runs it inside verify_sync_fields(plan)
        (is_extend_in_batch False, every rank's verify count), at the decode bucket
        _decode_bucket picks from those counts, and set_bucket_dp_metadata replaces
        the DP fields as on a plain verify. The flag is read once per process, so
        every DP rank takes the same path.
     2. AROUND ForwardBatch.init_mlp_sync_metadata: inside the scope, the counts are
        built with device "cpu" (the same code on the host: identical lists, no
        upload).
     3. Only with SGLANG_TPU_NATIVE_MLP_SYNC_SCALAR_CACHE as well: AROUND
        ForwardBatch._init_num_token_non_padded, inside the scope, the global count
        is a cached 0-d device tensor per (value, dtype, device) instead of a fresh
        upload per verify. The first lookup uploads the value of every batch bucket
        (bucket x verify rows), so serving never mixes a fresh upload (miss) with
        a cached buffer (hit) for one bucket. The cache is private to this module,
        so the tensor never aliases another input of the same forward (such as
        host_upload.device_scalar's local count). Separate env: whether a cached
        buffer in place of a fresh upload is compile-neutral under DEFER_AND_FUSE
        is a TPU-only question (pieces 1, 2 and 4 add or replace no device input).
     4. AROUND forward_batch_info.mlp_sync_host_counts: the host sources of
        prepare_mlp_sync_batch's two copy_ calls come from a per-(values, dtype, pin)
        cache, for uniform (MAX_LEN-padded) count lists only; a ragged list (a
        SUM_LEN extend) is built as before, so prefills never churn the cache.
     No eager device compute op is added or removed: the copy_ calls, the
     torch.full of the shim and every pad run as before. Only H2D transfers go:
     two whose results were never read, and one replaced by an earlier transfer's
     buffer with the same dtype, shape, device and values.
     Cached tensors are read-only. Each cache entry keeps the tensor's _version
     from when it was built; a hit whose version moved (an in-place write somewhere)
     is dropped and rebuilt, and logged.
Upstream PR or issue: not filed yet; the core seam mlp_sync_host_counts needs one
     with any upstream PR of this change.
Remove when: the device-resident spec cycle builds these counts on device.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from typing import Any

import torch

from sglang.srt.plugins.hook_registry import HookType

logger = logging.getLogger(__name__)

# Arbitrary bounds; c4 serving uses a handful of keys per batch bucket. A full
# cache evicts its least recently used entry, so prefill counts (uniform after
# MAX_LEN padding, but arbitrary) never push out the recurring decode keys.
_MAX_SCALARS = 256
_MAX_HOST_COUNTS = 64
# The engagement line: first event of a kind, then every _LOG_EVERY events.
_LOG_EVERY = 4096

_state = threading.local()
# (value, dtype, device str) -> (tensor, version at build)
_scalars: OrderedDict[tuple, tuple[torch.Tensor, int]] = OrderedDict()
# (values, dtype, pin_memory) -> (tensor, version at build)
_host_counts: OrderedDict[tuple, tuple[torch.Tensor, int]] = OrderedDict()
# Devices whose bucket scalars were uploaded (piece 3).
_prefilled: set[str] = set()
# SGLANG_TPU_NATIVE_MLP_SYNC_CACHE_MIXED, read once per process (_scope_mixed).
_scope_mixed_flag: bool | None = None
_counts = {
    "scope": 0,
    "scope_mixed": 0,
    "skip_no_dp": 0,
    "skip_mixed": 0,
    "skip_extend": 0,
    "scalar_hit": 0,
    "scalar_miss": 0,
    "host_hit": 0,
    "host_miss": 0,
    "host_bypass": 0,
    "rebuilt": 0,
}


def _count(kind: str) -> None:
    _counts[kind] += 1
    n = _counts[kind]
    if n == 1 or n % _LOG_EVERY == 0:
        logger.info(
            "[TPU] site=native_mlp_sync_cache event=%s used=%s %s",
            kind,
            not kind.startswith("skip") and kind != "host_bypass",
            " ".join(f"{k}={v}" for k, v in _counts.items()),
        )


def _scope_mixed() -> bool:
    """Whether MIXED verify builds open the scope (read once, then fixed)."""
    global _scope_mixed_flag
    if _scope_mixed_flag is None:
        from sglang_tpu.envs import envs as tpu_envs

        _scope_mixed_flag = bool(tpu_envs.SGLANG_TPU_NATIVE_MLP_SYNC_CACHE_MIXED.get())
    return _scope_mixed_flag


def _active() -> bool:
    return getattr(_state, "dead", None) is not None


def _lookup(cache: dict, key: tuple, build, max_entries: int, kind: str):
    """The cached tensor for ``key``, built on a miss or when written in place."""
    entry = cache.get(key)
    if entry is not None:
        tensor, version = entry
        if tensor._version == version:
            cache.move_to_end(key)
            _count(kind + "_hit")
            return tensor
        # Nothing on the guarded paths writes these; reaching here means a new
        # writer, so rebuild instead of handing out a changed tensor.
        _count("rebuilt")
        logger.error(
            "[TPU] native_mlp_sync_cache: cached %s %s was written in place; rebuilt",
            kind,
            key,
        )
    _count(kind + "_miss")
    cache.pop(key, None)
    while len(cache) >= max_entries:
        cache.popitem(last=False)
    tensor = build()
    cache[key] = (tensor, tensor._version)
    return tensor


def verify_count_scalar(value: int, dtype: torch.dtype, device) -> torch.Tensor:
    """A read-only 0-d ``dtype`` tensor on ``device`` holding ``value``, uploaded
    once (non-blocking) and shared by later verify forwards."""
    value = int(value)
    return _lookup(
        _scalars,
        (value, dtype, str(device)),
        lambda: torch.tensor(value, dtype=dtype).to(device, non_blocking=True),
        _MAX_SCALARS,
        "scalar",
    )


def _prefill_bucket_scalars(device) -> None:
    """Upload the global count of every verify bucket (rows = bucket x verify rows)."""
    _prefilled.add(str(device))
    worker = getattr(_state, "worker", None)
    try:
        buckets = worker._b_bucketer().buckets
        rows = int(worker.num_verify_rows)
    except Exception:  # noqa: BLE001 - no bucket list: values fill in on first use
        logger.warning("[TPU] native_mlp_sync_cache: no verify buckets to prefill")
        return
    for bucket in buckets:
        verify_count_scalar(int(bucket) * rows, torch.int32, device)


def prepare_verify_forward_batch(original, worker, batch, spec_info, *args, **kwargs):
    """AROUND TpuSpecWorker._prepare_verify_forward_batch: the verify build's scope."""
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled

    if _active():  # not re-entered in serving; keep the outer scope's bookkeeping
        return original(worker, batch, spec_info, *args, **kwargs)
    if not is_dp_attention_enabled():
        # No set_bucket_dp_metadata: init_new's device counts are the real ones.
        _count("skip_no_dp")
        return original(worker, batch, spec_info, *args, **kwargs)
    mixed = getattr(batch, "mixed_verify", None) is not None
    if mixed and not _scope_mixed():
        _count("skip_mixed")
        return original(worker, batch, spec_info, *args, **kwargs)
    if getattr(batch, "is_extend_in_batch", False):
        _count("skip_extend")
        return original(worker, batch, spec_info, *args, **kwargs)
    _count("scope_mixed" if mixed else "scope")
    _state.worker = worker
    _state.dead = []
    try:
        forward_batch = original(worker, batch, spec_info, *args, **kwargs)
        dead = _state.dead
    finally:
        _state.dead = None
        _state.worker = None
    for tensor in dead:
        if tensor is forward_batch.global_num_tokens_gpu or (
            tensor is forward_batch.global_num_tokens_for_logprob_gpu
        ):
            raise RuntimeError(
                "SGLANG_TPU_NATIVE_MLP_SYNC_CACHE: a host-built DP count reached the "
                "verify forward (set_bucket_dp_metadata did not replace it)"
            )
    return forward_batch


def init_mlp_sync_metadata(original, forward_batch, batch, device, *args, **kwargs):
    """AROUND ForwardBatch.init_mlp_sync_metadata: host-built counts in the scope."""
    if not _active():
        return original(forward_batch, batch, device, *args, **kwargs)
    result = original(forward_batch, batch, torch.device("cpu"), *args, **kwargs)
    for name in ("global_num_tokens_gpu", "global_num_tokens_for_logprob_gpu"):
        tensor = getattr(forward_batch, name, None)
        if tensor is not None:
            _state.dead.append(tensor)
    return result


def init_num_token_non_padded(original, forward_batch, *args, device, **kwargs):
    """AROUND ForwardBatch._init_num_token_non_padded: the cached global count in
    the scope (the input_ids branch of the original; others run it)."""
    from sglang.srt.model_executor.forward_batch_info import (
        _kernel_writes_metadata,
        enable_num_token_non_padded,
    )

    if (
        not _active()
        or forward_batch.input_ids is None
        or _kernel_writes_metadata(device)
    ):
        return original(forward_batch, *args, device=device, **kwargs)
    num_tokens = len(forward_batch.input_ids)
    if enable_num_token_non_padded():
        if str(device) not in _prefilled:
            _prefill_bucket_scalars(device)
        forward_batch.global_num_token_non_padded = verify_count_scalar(
            num_tokens, torch.int32, device
        )
    forward_batch.global_num_token_non_padded_cpu = num_tokens
    return None


def mlp_sync_host_counts(original, values: Any, dtype, pin_memory) -> torch.Tensor:
    """AROUND forward_batch_info.mlp_sync_host_counts: a cached read-only source."""
    if (
        type(values) is not list
        or not all(type(v) is int for v in values)
        or len(set(values)) > 1
    ):
        _count("host_bypass")
        return original(values, dtype, pin_memory)
    return _lookup(
        _host_counts,
        (tuple(values), dtype, bool(pin_memory)),
        lambda: original(values, dtype, pin_memory),
        _MAX_HOST_COUNTS,
        "host",
    )


def reset() -> None:
    """Drop the caches and counters (tests)."""
    _scalars.clear()
    _host_counts.clear()
    _prefilled.clear()
    global _scope_mixed_flag
    _scope_mixed_flag = None
    _state.worker = None
    for key in _counts:
        _counts[key] = 0
    _state.dead = None


def hook_specs() -> list[tuple]:
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_NATIVE_MLP_SYNC_CACHE.get():
        return []
    fb = "sglang.srt.model_executor.forward_batch_info."
    specs = [
        (
            "sglang_tpu.experimental.speculative.base_spec_worker.TpuSpecWorker"
            "._prepare_verify_forward_batch",
            prepare_verify_forward_batch,
            HookType.AROUND,
        ),
        (
            fb + "ForwardBatch.init_mlp_sync_metadata",
            init_mlp_sync_metadata,
            HookType.AROUND,
        ),
        (fb + "mlp_sync_host_counts", mlp_sync_host_counts, HookType.AROUND),
    ]
    if tpu_envs.SGLANG_TPU_NATIVE_MLP_SYNC_SCALAR_CACHE.get():
        specs.append(
            (
                fb + "ForwardBatch._init_num_token_non_padded",
                init_num_token_non_padded,
                HookType.AROUND,
            )
        )
    return specs
