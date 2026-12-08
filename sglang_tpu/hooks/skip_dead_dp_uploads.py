# SPDX-License-Identifier: Apache-2.0
"""Skip prepare_mlp_sync_batch's two same-value DP-count uploads on a bucket-padded
spec forward (SGLANG_TPU_DSV41_SKIP_DEAD_DP_UPLOADS).

Why: at c4 every spec forward (draft and verify, on every DP rank) runs
     ForwardBatch.prepare_mlp_sync_batch, whose two in-place copy_ calls upload the
     padded DP counts into global_num_tokens_gpu / global_num_tokens_for_logprob_gpu:
     two s64[8] host-to-device transfers, 91-118 us per forward on the host plane.
     Under SGLANG_TPU_DP_COUNT_CACHE those two fields are the compile policy's cached
     per-(field, counts) tensors (set_dp_attention_metadata), which already hold the
     counts the copies write: at the uniform MAX_LEN bucket without attention TP/CP
     alignment the padded lists are the cache keys. The compiled-forward shim then
     rebinds both fields to fresh torch.full tensors (_dp_attn_device_counts) before
     the program, so the copies are also never read.
How: registered only with the env set; off, nothing is registered.
     1. AROUND DecoderTpuCompilePolicy._dp_count_tensor: a cached tensor the policy
        builds from its key is recorded as trusted (key, _version at birth). Only
        trusted tensors are ever skipped, so a tensor this hook did not see born
        from its key is never assumed to hold it.
     2. AROUND ForwardBatch.prepare_mlp_sync_batch. It engages only on a
        TARGET_VERIFY forward with no extend in the batch whose two device fields
        are trusted cached tensors for the batch's current host counts (identity,
        1-D of the key's length) and not written in place since they were trusted
        (_version; inference tensors have none, see below). For the call, both
        fields hold host scratch tensors holding the key, so the copies are host
        copies (no transfer). Afterwards the cached tensors go back on the batch
        (and in the DP-attention buffer state, which publishes the field during the
        call). Runtime guard: if the values the call wrote differ from the key, the
        cached tensor leaves the cache and gets exactly the write the call would
        have made (the upload); the line says used=False why=mismatch. After
        _MAX_MISMATCHES such forwards on one policy the hook stops engaging there
        (why=disabled_mismatch), so a persistent difference costs no extra uploads.
     Any other forward runs unchanged, and a cached tensor it may have written
     (version moved or unknown, or why=written) leaves the cache and loses its
     trust. Invariant: a trusted cached tensor holds its key.
     Inference tensors (SGLANG_ENABLE_TORCH_INFERENCE_MODE; serving's default is
     no_grad) carry no version counter: the hook still engages on them, the only
     writes it cannot see are writes outside prepare_mlp_sync_batch (none on the TPU
     path), and any fallback forward evicts them.
     No device op, program input or compile key changes: every field leaves the call
     as the same tensor object with the same values; only a same-value in-place write
     and its transfer are gone.
Upstream PR or issue: not filed (plugin-only; no core seam needed).
Remove when: the spec cycle builds its DP counts on the device, or upstream
     prepare_mlp_sync_batch skips writing values a field already holds.
"""

from __future__ import annotations

import logging
import weakref
from typing import Any

import torch

from sglang.srt.plugins.hook_registry import HookType

logger = logging.getLogger(__name__)

# (device field, host field, compile policy cache tag)
_FIELDS = (
    ("global_num_tokens_gpu", "global_num_tokens_cpu", "tokens"),
    (
        "global_num_tokens_for_logprob_gpu",
        "global_num_tokens_for_logprob_cpu",
        "logprob",
    ),
)
# id(cached tensor) -> (weakref, cache key, _version when trusted or None).
# Entries leave only when the tensor dies or is evicted (never by a size cap).
_trusted: dict[int, tuple[Any, tuple, int | None]] = {}
_PRUNE_AT = 1024
# Mismatching forwards per policy before the hook stops engaging there.
_MAX_MISMATCHES = 3
_MISMATCH_ATTR = "_skip_dead_dp_uploads_mismatches"
# Engagement lines already logged: (forward kind, used, why).
_logged: set[tuple] = set()
_counts = {"skipped": 0, "fallback": 0, "mismatch": 0}


def _log(kind: str, used: bool, why: str) -> None:
    key = (kind, used, why)
    if key in _logged:
        return
    _logged.add(key)
    logger.info(
        "[dsv41] site=skip_dead_dp_uploads used=%s why=%s forward=%s", used, why, kind
    )


def _version(tensor: torch.Tensor) -> int | None:
    try:
        return tensor._version
    except RuntimeError:  # inference tensors carry no version counter
        return None


def _trust(tensor: torch.Tensor, key: tuple) -> None:
    if len(_trusted) >= _PRUNE_AT:
        for ident in [i for i, (ref, _, _) in _trusted.items() if ref() is None]:
            del _trusted[ident]
    _trusted[id(tensor)] = (weakref.ref(tensor), key, _version(tensor))


def _trust_state(tensor: torch.Tensor, key: tuple) -> str | None:
    """None if ``tensor`` is trusted to hold ``key``, else why not."""
    entry = _trusted.get(id(tensor))
    if entry is None or entry[0]() is not tensor or entry[1] != key:
        return "untrusted"
    if entry[2] != _version(tensor):
        return "written"
    return None


def _evict(policy: Any, key: tuple, tensor: torch.Tensor) -> None:
    """Drop ``tensor`` from the policy cache and from trust (always together)."""
    cache = getattr(policy, "_dp_counts", None)
    if isinstance(cache, dict) and cache.get(key) is tensor:
        del cache[key]
    entry = _trusted.get(id(tensor))
    if entry is not None and entry[0]() is tensor:
        del _trusted[id(tensor)]


def dp_count_tensor(original, policy, field, counts, *args, **kwargs):
    """AROUND DecoderTpuCompilePolicy._dp_count_tensor: trust a cached tensor at
    its birth from its key (a cache miss that inserted it); a hit is left as is."""
    key = (field, tuple(counts))
    cache = getattr(policy, "_dp_counts", None)
    was_cached = isinstance(cache, dict) and key in cache
    tensor = original(policy, field, counts, *args, **kwargs)
    if not was_cached and isinstance(cache, dict) and cache.get(key) is tensor:
        _trust(tensor, key)
    return tensor


def _cached_entries(forward_batch: Any, policy: Any) -> list[tuple]:
    """(device field, cache key, cached tensor) for each device field that is the
    policy's cached tensor for the batch's current host counts."""
    cache = getattr(policy, "_dp_counts", None)
    if not isinstance(cache, dict):
        return []
    entries = []
    for name, host_name, tag in _FIELDS:
        tensor = getattr(forward_batch, name, None)
        host = getattr(forward_batch, host_name, None)
        if not isinstance(tensor, torch.Tensor) or host is None:
            continue
        key = (tag, tuple(host))
        if cache.get(key) is tensor:
            entries.append((name, key, tensor))
    return entries


def _skip_reason(forward_batch: Any, policy: Any, entries: list) -> str | None:
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled
    from sglang.srt.model_executor.forward_batch_info import _kernel_writes_metadata

    if not is_dp_attention_enabled():
        return "no_dp"
    if not isinstance(getattr(policy, "_dp_counts", None), dict):
        return "no_count_cache"
    if getattr(policy, _MISMATCH_ATTR, 0) >= _MAX_MISMATCHES:
        return "disabled_mismatch"
    if not forward_batch.forward_mode.is_target_verify():
        return "mode"
    if getattr(forward_batch, "is_extend_in_batch", False):
        return "extend_in_batch"
    if len(entries) != len(_FIELDS):
        return "not_cached"
    if entries[0][2] is entries[1][2]:
        return "aliased"
    for _, key, tensor in entries:
        if tensor.ndim != 1 or tuple(tensor.shape) != (len(key[1]),):
            return "shape"
        if _kernel_writes_metadata(tensor.device):
            return "kernel_fill"
    for _, key, tensor in entries:
        why = _trust_state(tensor, key)
        if why is not None:
            return why
    return None


def check_written(entries: list, scratch: list) -> list[tuple]:
    """Per entry, (key, the values the scratch holds after the call, whether they
    equal the cached tensor's key). The scratch starts as the key, so values equal
    to the key need no upload whether or not the call wrote them."""
    out = []
    for (_, key, _), buf in zip(entries, scratch):
        values = tuple(int(v) for v in buf.tolist())
        out.append((key, values, values == key[1]))
    return out


def _fallback(
    original, forward_batch, model_runner, policy, entries, why, args, kwargs
):
    """Run the original; any cached tensor it may have written (or that is not
    trusted) leaves the cache, so the next forward gets a trusted one."""
    before = [_version(tensor) for _, _, tensor in entries]
    try:
        return original(forward_batch, model_runner, *args, **kwargs)
    finally:
        for (_, key, tensor), version in zip(entries, before):
            if (
                why in ("written", "untrusted")
                or version is None
                or _version(tensor) != version
            ):
                _evict(policy, key, tensor)


def prepare_mlp_sync_batch(original, forward_batch, model_runner, *args, **kwargs):
    """AROUND ForwardBatch.prepare_mlp_sync_batch (see the module docstring)."""
    from sglang.srt.layers import dp_attention

    policy = getattr(model_runner, "compile_policy", None)
    kind = "draft" if getattr(model_runner, "is_draft_worker", False) else "target"
    entries = _cached_entries(forward_batch, policy)
    why = _skip_reason(forward_batch, policy, entries)
    if why is not None:
        _counts["fallback"] += 1
        result = _fallback(
            original, forward_batch, model_runner, policy, entries, why, args, kwargs
        )
        _log(kind, False, why)
        return result

    wrapper = dp_attention._DpGatheredBufferWrapper
    # Every scratch is built before any field changes (exception safety).
    scratch = [
        torch.tensor(key[1], dtype=tensor.dtype, device="cpu")
        for _, key, tensor in entries
    ]

    def restore() -> None:
        for (name, _, tensor), buf in zip(entries, scratch):
            if getattr(forward_batch, name, None) is buf:
                setattr(forward_batch, name, tensor)
            # set_dp_buffer_len_from_batch publishes the field during the call.
            if wrapper._global_num_tokens_gpu is buf:
                wrapper._global_num_tokens_gpu = tensor

    try:
        for (name, _, _), buf in zip(entries, scratch):
            setattr(forward_batch, name, buf)
        result = original(forward_batch, model_runner, *args, **kwargs)
    except BaseException:
        restore()
        for _, key, tensor in entries:
            _evict(policy, key, tensor)
        raise
    restore()

    mismatch = False
    skipped = 0
    for (_, key, tensor), buf, (_, _, equal) in zip(
        entries, scratch, check_written(entries, scratch)
    ):
        if equal:
            skipped += 1
            continue
        # The guard: the tensor leaves the cache first, then gets the write the
        # call would have made.
        mismatch = True
        _evict(policy, key, tensor)
        tensor.copy_(buf)
    if mismatch:
        _counts["mismatch"] += 1
        setattr(policy, _MISMATCH_ATTR, getattr(policy, _MISMATCH_ATTR, 0) + 1)
        _log(kind, False, "mismatch")
    else:
        _counts["skipped"] += skipped
        _log(kind, True, "same_values")
    return result


def reset() -> None:
    """Drop the bookkeeping (tests)."""
    _trusted.clear()
    _logged.clear()
    for key in _counts:
        _counts[key] = 0


def hook_specs() -> list[tuple]:
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_SKIP_DEAD_DP_UPLOADS.get():
        return []
    return [
        (
            "sglang_tpu.compilation.decoder_compile_policy.DecoderTpuCompilePolicy"
            "._dp_count_tensor",
            dp_count_tensor,
            HookType.AROUND,
        ),
        (
            "sglang.srt.model_executor.forward_batch_info.ForwardBatch"
            ".prepare_mlp_sync_batch",
            prepare_mlp_sync_batch,
            HookType.AROUND,
        ),
    ]
