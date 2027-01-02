# SPDX-License-Identifier: Apache-2.0
"""Host-only extend KV allocation fast path and zero-copy ``Req.get_fill_ids``.

Why: On single-host TPU serving with host-resident ``ReqToTokenPool`` and CPU
     batch metadata (``metadata_device() == "cpu"``,
     ``input_tensor_device == "cpu"``), ``alloc_for_extend`` still issues two
     unused PJRT H2D uploads (``prefix_lens_cpu.to(batch.device)`` and
     ``extend_lens_cpu.to(batch.device)``) even though neither tensor is ever
     read by the host-side TPU paged allocator or CPU ``req_to_token`` writer.
     On ``host>0`` batches right after HiCache submits H2D KV DMAs, those two
     unused PJRT transfers stall ``prepare_for_extend`` for 30-90 ms/batch. In
     addition, continuing ``chunked_req`` rows (``req.kv.holds_kv == True``)
     copy their entire 100k-200k-element ``req_to_token`` prefix row to int64
     only to write it back onto itself, and ``Req.get_fill_ids()`` slices a
     full copy of ``full_untruncated_fill_ids`` even when
     ``extend_end >= len(full_untruncated_fill_ids)``.
How: ``HookType.AROUND`` on:
     1. ``sglang.srt.mem_cache.allocation.alloc_for_extend``: when the batch is
        CPU-metadata + host-resident ``ReqToTokenPool`` + paged TPU allocation
        (non-dLLM, non-CP-sharded-padded, non-HiSparse, non-NPU, non-Triton),
        keeps ``prefix_lens`` and ``extend_lens`` on CPU (zero PJRT ``.to``
        calls), reads only the 1-element tail slot for ``last_loc`` on
        ``holds_kv`` rows, skips redundant self-copying of unchanged
        ``holds_kv`` prefix rows back into ``req_to_token``, and preserves
        ``alloc_aux_to_lengths`` / rollback / ``set_row_len`` /
        ``maybe_hand_to_session`` verbatim.
     2. ``sglang.srt.managers.schedule_batch.Req.get_fill_ids``: returns
        ``self.full_untruncated_fill_ids`` directly without allocating a slice
        copy when ``self.extend_end >= len(self.full_untruncated_fill_ids)``.
     Registered only when ``SGLANG_TPU_FAST_ALLOC_EXTEND=1`` (default False).
Upstream PR or issue: none yet (pending Exos 1-var A/B verification before
     upstream PR into ``allocation.py`` and ``schedule_batch.py``).
Remove when: upstream ``alloc_for_extend`` keeps ``prefix_lens``/``extend_lens``
     on ``batch.metadata_device()`` for host-resident paged allocators, skips
     ``holds_kv`` prefix self-copies, and avoids full-array copies in
     ``Req.get_fill_ids``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from sglang.srt.layers.cp.base import is_cp_sharded_padded
from sglang.srt.mem_cache import allocation as _alloc_mod
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.plugins.hook_registry import HookType
from sglang.srt.runtime_context import attention_backends
from sglang.srt.utils import is_npu, support_triton

_IS_NPU = is_npu()
_EMPTY_PREFIX_I64 = torch.empty((0,), dtype=torch.int64)
_SENTINEL_LAST_LOC_CPU = torch.full((1,), -1, dtype=torch.int64)


def _is_host_paged_extend_eligible(batch: Any) -> bool:
    """Return True iff ``batch`` satisfies all invariants for the host-only
    paged ``alloc_for_extend`` fast path (zero device transfers needed)."""
    if _IS_NPU:
        return False
    if batch.metadata_device() != "cpu":
        return False
    if getattr(batch, "input_tensor_device", None) != "cpu":
        return False
    r2t_pool = batch.req_to_token_pool
    if not getattr(r2t_pool, "host_resident", False):
        return False
    if r2t_pool.req_to_token.device.type != "cpu":
        return False
    if batch.seq_lens.device.type != "cpu":
        return False
    if batch.is_dllm():
        return False
    if is_cp_sharded_padded():
        return False
    if batch.hisparse_coordinator is not None:
        return False
    if _alloc_mod._alloc_page_size(batch) <= 1:
        return False
    prefill_backend, _ = attention_backends()
    return not support_triton(prefill_backend)


def fast_alloc_for_extend(
    original_fn: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    batch: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Host-only ``alloc_for_extend`` eliminating unused PJRT ``.to("tpu")``
    uploads and redundant ``req_to_token`` prefix self-copies on continuing
    chunked requests.

    Args:
        original_fn: Unhooked ``sglang.srt.mem_cache.allocation.alloc_for_extend``.
        batch: Extend ``ScheduleBatch`` whose ``seq_lens``, ``prefix_lens``,
            ``extend_lens``, and ``extend_num_tokens`` have been populated.
    """
    if not _is_host_paged_extend_eligible(batch):
        return original_fn(batch)

    # Free out-of-window SWA tokens identically to core alloc_for_extend.
    batch.maybe_evict_swa()

    r2t_pool = batch.req_to_token_pool
    req_to_token = r2t_pool.req_to_token

    # Collect per-request prefix indices (for new requests) and 1-element
    # last_loc slices (for both new and continuing holds_kv requests) without
    # materializing a full int64 copy of an already-written holds_kv row.
    held_row_indices: list[int | None] = []
    prefix_tensors: list[torch.Tensor | None] = []
    last_loc_parts: list[torch.Tensor] = []
    for req in batch.reqs:
        prefix_len = req.prefix_len
        if req.kv.holds_kv:
            row_idx = req.kv.req_pool_idx
            held_row_indices.append(row_idx)
            prefix_tensors.append(None)
            if prefix_len > 0:
                last_loc_parts.append(
                    req_to_token[row_idx, prefix_len - 1 : prefix_len].to(torch.int64)
                )
            else:
                last_loc_parts.append(_SENTINEL_LAST_LOC_CPU)
        else:
            held_row_indices.append(None)
            if prefix_len == 0:
                prefix_tensors.append(_EMPTY_PREFIX_I64)
                last_loc_parts.append(_SENTINEL_LAST_LOC_CPU)
            else:
                pref = batch.tree_cache.prefix_device_indices(req)
                prefix_tensors.append(pref)
                if len(pref) > 0:
                    last_loc_parts.append(pref[-1:].to(device="cpu", dtype=torch.int64))
                else:
                    last_loc_parts.append(_SENTINEL_LAST_LOC_CPU)

    prefix_lens_cpu = torch.tensor(batch.prefix_lens, dtype=torch.int64)

    storage = kv_storage_of(r2t_pool, batch.token_to_kv_pool_allocator)
    req_pool_indices = _alloc_mod.alloc_req_slots(
        storage,
        batch.token_to_kv_pool_allocator.state,
        batch.reqs,
        batch.tree_cache,
    )
    req_pool_indices_cpu = torch.tensor(req_pool_indices, dtype=torch.int64)
    # metadata_device() == "cpu" is guaranteed by the eligibility guard above.
    req_pool_indices_device = req_pool_indices_cpu

    alloc_extend_num_tokens = batch.extend_num_tokens
    out_cache_loc_host = torch.empty((alloc_extend_num_tokens,), dtype=torch.int32)
    last_loc = (
        torch.cat(last_loc_parts)
        if last_loc_parts
        else torch.empty((0,), dtype=torch.int64)
    )

    # Keep prefix_lens / seq_lens / req_pool_indices strictly on CPU: host-side
    # paged TPU/SWA allocators read prefix_lens_cpu, seq_lens_cpu, and last_loc
    # without ever touching device prefix_lens or extend_lens.
    out_cache_loc = _alloc_mod.alloc_paged_token_slots_extend(
        tree_cache=batch.tree_cache,
        prefix_lens=prefix_lens_cpu,
        prefix_lens_cpu=prefix_lens_cpu,
        seq_lens=batch.seq_lens,
        seq_lens_cpu=batch.seq_lens_cpu,
        last_loc=last_loc,
        extend_num_tokens=alloc_extend_num_tokens,
        req_pool_indices=req_pool_indices_device,
        batch=batch,
        out_cache_loc_host=out_cache_loc_host,
    )

    # Write prefix (only for newly assigned or relocated rows) and extend slots
    # directly into the host-resident ReqToTokenPool.
    pt = 0
    seq_lens_list = batch.seq_lens_cpu.tolist()
    prefix_lens_list = batch.prefix_lens
    extend_lens_list = batch.extend_lens
    for i, req_idx in enumerate(req_pool_indices):
        prefix_len = int(prefix_lens_list[i])
        seq_len = int(seq_lens_list[i])
        extend_len = int(extend_lens_list[i])
        held_idx = held_row_indices[i]
        if prefix_len > 0:
            if held_idx is None:
                pref = prefix_tensors[i]
                if pref is not None:
                    r2t_pool.write((req_idx, slice(0, prefix_len)), pref)
            elif held_idx != req_idx:
                # Defensive fallback if a borrowed/session row ever relocated.
                r2t_pool.write(
                    (req_idx, slice(0, prefix_len)),
                    req_to_token[held_idx, :prefix_len].to(torch.int64),
                )
        if extend_len > 0:
            r2t_pool.write(
                (req_idx, slice(prefix_len, seq_len)),
                out_cache_loc_host[pt : pt + extend_len],
            )
        pt += extend_len

    try:
        r2t_pool.alloc_aux_to_lengths(
            req_pool_indices_cpu=req_pool_indices_cpu,
            target_seq_lens_cpu=batch.seq_lens_cpu,
        )
    except Exception:
        storage.free_tokens(out_cache_loc)
        raise

    for req, seq_len in zip(batch.reqs, seq_lens_list):
        req.kv.set_row_len(seq_len)
        batch.tree_cache.maybe_hand_to_session(req)

    return out_cache_loc, req_pool_indices_device, req_pool_indices_cpu


def zero_copy_get_fill_ids(
    original_fn: Callable[..., Any],
    self: Any,
) -> Any:
    """Avoid slicing a full copy of ``full_untruncated_fill_ids`` when
    ``extend_end`` covers the entire array (all callers are read-only)."""
    buf = self.full_untruncated_fill_ids
    if self.extend_end >= len(buf):
        return buf
    return original_fn(self)


def hook_specs() -> list[tuple[str, object, HookType]]:
    """Return HookRegistry specs for the host-only extend allocation fast path."""
    return [
        (
            "sglang.srt.mem_cache.allocation.alloc_for_extend",
            fast_alloc_for_extend,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.schedule_batch.Req.get_fill_ids",
            zero_copy_get_fill_ids,
            HookType.AROUND,
        ),
    ]
