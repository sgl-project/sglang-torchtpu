# SPDX-License-Identifier: Apache-2.0
"""Deterministically start async HiCache H2D load-back for upcoming queued
requests right after ``get_new_batch_prefill`` so H2D overlaps the current
forward and PD bootstrap wait.

Why: Under PP8 and overlap scheduling, waiting requests whose prefixes sit in
     L2 host DRAM wait until admission inside ``get_new_batch_prefill`` before
     issuing their H2D ``load_back``. That puts the full host->device DMA on the
     critical path of the admitted batch on every PP stage. Starting lookahead
     ``load_back`` for the next microbatch's worth of ``waiting_queue``
     requests — and, under PD prefill, requests waiting in the lockstep
     ``disagg_prefill_bootstrap_queue`` — immediately after the current batch is
     built lets one merged H2D transfer overlap the current forward and
     bootstrap handshake, while guaranteeing the next step waits for completion
     before reading the loaded pages (including PD prefill early-send).
How: Gated behind ``SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK`` (default ``0``),
     with ``SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_CHUNKS`` (default ``1``) scaling
     multi-microbatch lookahead depth and
     ``SGLANG_TPU_HICACHE_LOOKAHEAD_BOOTSTRAP_EVICT_FRACTION`` (default ``0.0``)
     controlling opt-in excess evictable HBM reuse for bootstrap lookahead.
     BEFORE ``Scheduler.get_new_batch_prefill`` snapshots
     ``BatchGateCounter.latest_seq`` (``pre_build_seq``).
     AFTER ``Scheduler.get_new_batch_prefill`` stamps ``pre_build_seq`` and
     ``post_build_seq`` onto ``plan.batch_to_run`` and, if deterministic
     eligibility and capacity checks pass, packs eligible requests from
     ``waiting_queue`` (and ``disagg_prefill_bootstrap_queue.queue`` under PD
     prefill) up to ``max_chunks`` microbatches' new-token / request budget via
     ``tree_cache.load_back(best_node, mem_quota=..., req=None)`` followed by
     one merged ``tree_cache.ready_to_load_host_cache()`` call.
     Registered before ``hicache_dma_ordering`` so deferred write-through D2H
     flushes behind both the batch H2D and the lookahead H2D.
     BEFORE ``Scheduler.run_batch`` extracts host-resident prefix KV/SWA/
     DRAFT_SWA page IDs for ``batch`` (falling back to unscoped waits if
     incomplete or non-CPU), updates
     ``BatchGateCounter.set_consumer_watermark(post_build_seq, page_ids_by_pool=...)``
     so ``CompiledForwardShim`` waits only on overlapping prior lookahead loads
     even when ``batch.hicache_consumer_index == -1`` while COLD and disjoint
     WARM_HBM/CONT batches continue overlapping, and under PD prefill waits on
     overlapping loads ``<= pre_build_seq`` before
     ``maybe_send_cached_prefix_chunk`` can read lookahead-loaded pages.
Upstream PR or issue: none yet (TPU-only lookahead DMA overlap).
Remove when: upstream scheduler adds a native deterministic lookahead
     load-back hook with watermark-gated read-before-DMA-complete waits.
"""

from __future__ import annotations

import math

import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs as core_envs
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.common import _req_radix_key
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.tpu_dma_hybrid_cache_controller import (
    _KV_PAGE_POOLS,
    BatchGateCounter,
    PageIdsByPool,
    TpuDMAHybridCacheController,
)

# Cap per-tick lookahead H2D loads so multi-request warm microbatches pack
# without over-evicting live HBM prefixes.
_MAX_LOOKAHEAD_REQS = 8
# Scan past cold prompts ahead of warm turns (for example under
# shortest-prefill-first before the next admission re-sorts the queue).
_MAX_LOOKAHEAD_SCAN_REQS = 24
# Cap bootstrap-queue lookahead fan-out more conservatively because those
# requests have not finished Decode handshake yet.
_MAX_BOOTSTRAP_LOOKAHEAD_REQS = 4
_MAX_BOOTSTRAP_SCAN_REQS = 12


def _lookahead_context(
    scheduler,
) -> tuple[object, TpuDMAHybridCacheController, BatchGateCounter] | None:
    """Return ``(tree_cache, controller, counter)`` if lookahead applies."""
    if not getattr(scheduler, "enable_hierarchical_cache", False):
        return None
    tree_cache = getattr(scheduler, "tree_cache", None)
    if tree_cache is None:
        return None
    controller = getattr(tree_cache, "cache_controller", None)
    if not isinstance(controller, TpuDMAHybridCacheController):
        return None
    counter = getattr(controller, "layer_done_counter", None)
    if not isinstance(counter, BatchGateCounter):
        return None
    return tree_cache, controller, counter


def _available_deterministic_headroom(
    scheduler, tree_cache
) -> tuple[int, int | None, int]:
    """Return ``(full_headroom, swa_headroom_or_none_if_shared, swa_pages_per_id)``.

    Args:
        scheduler: Active scheduler holding ``chunked_prefill_size``.
        tree_cache: Radix cache owning device allocator and evictable counts.

    Uses only lockstep-identical counts (``available_size()``,
    ``full_evictable_size()``, ``window_evictable_size()``) so every TP and PP
    rank computes the exact same headroom in tokens.
    """
    allocator = tree_cache.token_to_kv_pool_allocator
    page_size = int(getattr(tree_cache, "page_size", 1) or 1)
    chunk_size = int(getattr(scheduler, "chunked_prefill_size", 0) or 0)
    # Keep at least one full prefill chunk (and >= 2 pages) of unencumbered
    # Full-KV headroom so lookahead never starves admission or triggers
    # preemption of running batches.
    full_reserve = max(chunk_size, 2 * page_size)
    swa_reserve = 2 * page_size

    full_alloc = getattr(allocator, "full_attn_allocator", allocator)
    swa_alloc = getattr(allocator, "swa_attn_allocator", None)

    full_avail = int(full_alloc.available_size())
    full_evict = int(tree_cache.full_evictable_size())
    full_headroom = max(0, full_avail + full_evict - full_reserve)

    # Unified shared-page allocator: Full and SWA draw from one physical pool.
    if (
        swa_alloc is not None
        and getattr(full_alloc, "held_pages", None) is not None
        and full_alloc.held_pages is getattr(swa_alloc, "held_pages", None)
    ):
        swa_pages_per_id = int(getattr(swa_alloc, "_pages_per_id", 1))
        return full_headroom, None, swa_pages_per_id

    if swa_alloc is None:
        return full_headroom, None, 0

    swa_avail = int(swa_alloc.available_size())
    swa_evict = int(tree_cache.window_evictable_size(BaseSWAKVPool.WINDOW_SUB_POOL))
    swa_headroom = max(0, swa_avail + swa_evict - swa_reserve)
    return full_headroom, swa_headroom, 1


def _compute_deterministic_budgets(
    scheduler, tree_cache, *, host_hit_tokens: int, swa_host_hit_tokens: int
) -> int | None:
    """Return Full-KV ``mem_quota`` (in tokens) if lookahead fits deterministically,
    or ``None`` if HBM headroom would be violated.

    Args:
        scheduler: Active scheduler holding ``chunked_prefill_size``.
        tree_cache: Radix cache owning device allocator and evictable counts.
        host_hit_tokens: Full-attention host-only tokens to load (in tokens).
        swa_host_hit_tokens: SWA window host-only tokens to load (in tokens).
    """
    full_headroom, swa_headroom, swa_pages_per_id = _available_deterministic_headroom(
        scheduler, tree_cache
    )
    if full_headroom <= 0:
        return None
    if swa_headroom is None and swa_pages_per_id > 0:
        total_full_equiv = host_hit_tokens + swa_host_hit_tokens * swa_pages_per_id
        if total_full_equiv > full_headroom:
            return None
        return full_headroom
    if host_hit_tokens > full_headroom:
        return None
    if swa_host_hit_tokens > 0 and swa_headroom is not None:
        if swa_host_hit_tokens > swa_headroom:
            return None
    return full_headroom


def _iter_lookahead_candidates(scheduler):
    """Yield ``(req, is_bootstrap)`` in deterministic admission order across all
    TP and PP ranks."""
    waiting_queue = getattr(scheduler, "waiting_queue", None)
    if waiting_queue:
        for req in waiting_queue:
            yield req, False
    if getattr(scheduler, "disaggregation_mode", None) == DisaggregationMode.PREFILL:
        bootstrap_obj = getattr(scheduler, "disagg_prefill_bootstrap_queue", None)
        bootstrap_queue = getattr(bootstrap_obj, "queue", None)
        if bootstrap_queue:
            for req in bootstrap_queue:
                yield req, True


def _maybe_start_lookahead_load_back(
    scheduler,
    tree_cache,
    controller: TpuDMAHybridCacheController,
    counter: BatchGateCounter,
) -> bool:
    """Start deterministic merged async lookahead ``load_back`` for the next
    microbatch of queued requests (``waiting_queue``, plus lockstep
    ``disagg_prefill_bootstrap_queue`` under PD prefill)."""
    if core_envs.SGLANG_RADIX_FORCE_MISS.get():
        return False
    if getattr(tree_cache, "buffer_pipeline", None) is not None:
        return False
    if getattr(tree_cache, "linker", None) is not None:
        return False
    if getattr(tree_cache, "supports_mamba", lambda: False)():
        # MambaComponent.prepare_load_back allocates per-request state slots
        # owned by an admitted Req; unadmitted waiting requests cannot hold them.
        return False
    if controller.load_queue:
        return False
    # Leave at least one BatchGateCounter slot free for the next admitted
    # batch's synchronous load. ``len(ack_load_queue)`` stays lockstep across
    # TP and PP ranks through ``_sync_hicache_ready_counts``.
    if len(controller.ack_load_queue) >= max(1, counter.num_counters - 1):
        return False

    max_chunks = max(1, int(tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_CHUNKS.get()))
    max_host_tokens = max(
        0, int(tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_HOST_TOKENS.get())
    )
    bootstrap_evict_frac = min(
        1.0,
        max(
            0.0,
            float(tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_BOOTSTRAP_EVICT_FRACTION.get()),
        ),
    )

    chunk_size = int(getattr(scheduler, "chunked_prefill_size", 0) or 0)
    token_budget = chunk_size * max_chunks if chunk_size > 0 else 0
    pp_max_bs = int(getattr(scheduler, "pp_max_micro_batch_size", 0) or 0)
    base_microbatch_reqs = pp_max_bs if pp_max_bs > 0 else _MAX_LOOKAHEAD_REQS
    max_microbatch_reqs = base_microbatch_reqs * max_chunks
    max_load_reqs = min(max_microbatch_reqs, _MAX_LOOKAHEAD_REQS * max_chunks)
    max_scan_reqs = max(max_microbatch_reqs, _MAX_LOOKAHEAD_SCAN_REQS * max_chunks)
    max_bootstrap_reqs = _MAX_BOOTSTRAP_LOOKAHEAD_REQS * max_chunks
    max_bootstrap_scan = _MAX_BOOTSTRAP_SCAN_REQS * max_chunks

    full_remaining, swa_remaining, swa_pages_per_id = _available_deterministic_headroom(
        scheduler, tree_cache
    )
    if full_remaining <= 0:
        return False
    # Size speculative bootstrap-queue lookahead from half of unallocated HBM
    # above full_reserve plus an opt-in fraction (default 0.0) of excess
    # evictable HBM beyond already-resident waiting_queue prefixes.
    allocator = tree_cache.token_to_kv_pool_allocator
    page_size = int(getattr(tree_cache, "page_size", 1) or 1)
    full_reserve = max(chunk_size, 2 * page_size)
    full_alloc = getattr(allocator, "full_attn_allocator", allocator)
    swa_alloc = getattr(allocator, "swa_attn_allocator", None)
    unallocated_full = max(0, int(full_alloc.available_size()) - full_reserve)
    unallocated_swa = (
        None
        if swa_remaining is None or swa_alloc is None
        else max(0, int(swa_alloc.available_size()) - 2 * page_size)
    )

    loaded_any = False
    scanned_reqs = 0
    loaded_reqs = 0
    resident_reqs = 0
    resident_tokens = 0
    bootstrap_scanned = 0
    bootstrap_loaded = 0
    bootstrap_full_used = 0
    bootstrap_swa_used = 0
    new_tokens_accum = 0
    host_tokens_accum = 0
    seen_nodes: set[object] = set()

    for req, is_bootstrap in _iter_lookahead_candidates(scheduler):
        if (
            loaded_reqs >= max_load_reqs
            or (resident_reqs + loaded_reqs) >= max_microbatch_reqs
            or scanned_reqs >= max_scan_reqs
        ):
            break
        if is_bootstrap and (
            bootstrap_loaded >= max_bootstrap_reqs
            or bootstrap_scanned >= max_bootstrap_scan
        ):
            break
        if token_budget > 0 and new_tokens_accum >= token_budget:
            break

        if (
            getattr(req, "to_finish", None) is not None
            or getattr(req, "positional_embed_overrides", None) is not None
            or getattr(req, "session", None) is not None
        ):
            continue

        token_ids = req.origin_input_ids + req.output_ids
        if not token_ids:
            continue
        compute_max = getattr(req, "_compute_max_prefix_len", None)
        max_prefix_len = (
            compute_max(len(token_ids)) if compute_max is not None else None
        )
        if max_prefix_len is not None and max_prefix_len <= 0:
            continue

        scanned_reqs += 1
        if is_bootstrap:
            bootstrap_scanned += 1

        key = _req_radix_key(tree_cache, req, token_ids, max_prefix_len=max_prefix_len)
        match = tree_cache.match_prefix(MatchPrefixParams(key=key))

        device_hit_tokens = int(getattr(match, "device_prefix_len", 0) or 0)
        host_hit_tokens = int(getattr(match, "host_hit_length", 0) or 0)
        window_hits = getattr(match, "window_host_hit_lengths", None) or {}
        swa_host_hit_tokens = sum(int(v) for v in window_hits.values())
        est_new_tokens = max(0, len(token_ids) - device_hit_tokens - host_hit_tokens)

        if host_hit_tokens <= 0 and swa_host_hit_tokens <= 0:
            if device_hit_tokens > 0:
                # Already resident in HBM (e.g. promoted by an earlier lookahead
                # tick): count against microbatch packing and subtract its
                # unlocked resident tokens from eff_full below so later loads
                # can pack the same microbatch when HBM has room without
                # ping-pong evicting these hot prefixes when HBM is tight.
                resident_reqs += 1
                resident_tokens += device_hit_tokens
                if is_bootstrap:
                    bootstrap_loaded += 1
                new_tokens_accum += est_new_tokens
            # Purely cold prompts need no H2D lookahead; skip without charging
            # so warm turns behind a cold prompt still overlap their H2D load.
            continue

        best_node = getattr(match, "best_match_node", None)
        node_key = getattr(best_node, "id", best_node)
        if (
            best_node is None
            or node_key in seen_nodes
            or node_key in tree_cache.ongoing_load_back
        ):
            continue

        # Re-read live deterministic headroom (shrinks as earlier lookahead
        # calls lock nodes), protect already-resident earlier warm turns from
        # ping-pong eviction, and cap against our running per-tick budget.
        live_full, live_swa, _ = _available_deterministic_headroom(
            scheduler, tree_cache
        )
        eff_full = min(full_remaining, max(0, live_full - resident_tokens))
        eff_swa = (
            None
            if swa_remaining is None or live_swa is None
            else min(swa_remaining, live_swa)
        )
        if is_bootstrap:
            live_full_evict = int(tree_cache.full_evictable_size())
            excess_evict_full = max(0, live_full_evict - resident_tokens)
            bootstrap_full_cap = unallocated_full // 2 + int(
                bootstrap_evict_frac * excess_evict_full
            )
            bootstrap_full_avail = max(0, bootstrap_full_cap - bootstrap_full_used)
            if bootstrap_full_avail <= 0:
                break
            eff_full = min(eff_full, bootstrap_full_avail)
            if eff_swa is not None and unallocated_swa is not None:
                live_swa_evict = int(
                    tree_cache.window_evictable_size(BaseSWAKVPool.WINDOW_SUB_POOL)
                )
                bootstrap_swa_cap = unallocated_swa + int(
                    bootstrap_evict_frac * live_swa_evict
                )
                bootstrap_swa_avail = max(0, bootstrap_swa_cap - bootstrap_swa_used)
                eff_swa = min(eff_swa, bootstrap_swa_avail)

        if eff_swa is None and swa_pages_per_id > 0:
            need_full_equiv = host_hit_tokens + swa_host_hit_tokens * swa_pages_per_id
            if need_full_equiv > eff_full:
                continue
        else:
            if host_hit_tokens > eff_full:
                continue
            if swa_host_hit_tokens > 0 and eff_swa is not None:
                if swa_host_hit_tokens > eff_swa:
                    continue

        if (
            max_host_tokens > 0
            and loaded_reqs > 0
            and (host_tokens_accum + host_hit_tokens) > max_host_tokens
        ):
            # Preserve strict FIFO lookahead order and prevent multi-chunk
            # lookahead from flooding PCIe with multiple huge H2D loads in one
            # tick, while still letting a solo huge head request prefetch.
            break

        # Passing ``req=None`` binds locks solely to
        # ``ongoing_load_back[best_node]`` (never to ``req``), so request
        # abort/cancellation or bootstrap failure before admission cannot leak
        # device/host pages or refcounts.
        if not tree_cache.load_back(best_node, mem_quota=eff_full, req=None):
            continue
        seen_nodes.add(node_key)
        loaded_any = True
        loaded_reqs += 1
        host_tokens_accum += host_hit_tokens
        if is_bootstrap:
            bootstrap_loaded += 1
        new_tokens_accum += est_new_tokens

        if eff_swa is None and swa_pages_per_id > 0:
            consumed = host_hit_tokens + swa_host_hit_tokens * swa_pages_per_id
            full_remaining = max(0, full_remaining - consumed)
            if is_bootstrap:
                bootstrap_full_used += consumed
        else:
            full_remaining = max(0, full_remaining - host_hit_tokens)
            if is_bootstrap:
                bootstrap_full_used += host_hit_tokens
                bootstrap_swa_used += swa_host_hit_tokens
            if swa_remaining is not None:
                swa_remaining = max(0, swa_remaining - swa_host_hit_tokens)

    if not loaded_any or not controller.load_queue:
        return False
    tree_cache.ready_to_load_host_cache()
    return True


def record_pre_build_seq(scheduler, *args, **kwargs):
    del args, kwargs
    if not tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK.get():
        return
    ctx = _lookahead_context(scheduler)
    scheduler._tpu_hicache_pre_build_seq = ctx[2].latest_seq if ctx is not None else -1


def stamp_and_lookahead_after_prefill_build(result, scheduler, *args, **kwargs):
    del args, kwargs
    if not tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK.get():
        return None
    ctx = _lookahead_context(scheduler)
    if ctx is None:
        return None
    tree_cache, controller, counter = ctx
    pre_build_seq = getattr(scheduler, "_tpu_hicache_pre_build_seq", -1)
    post_build_seq = counter.latest_seq
    batch = getattr(result, "batch_to_run", None)
    if batch is not None:
        batch._tpu_hicache_pre_build_seq = pre_build_seq
        batch._tpu_hicache_load_seq = post_build_seq
    _maybe_start_lookahead_load_back(scheduler, tree_cache, controller, counter)
    return None


def _batch_prefix_page_ids(scheduler, tree_cache, batch) -> PageIdsByPool | None:
    """Extract the host-resident KV page IDs read by ``batch``'s cached prefix
    (across Full KV, SWA, and DRAFT_SWA pools) without any device-to-host read.

    Returns:
        - ``{pool: frozenset()}`` for every KV page pool when every request in
          ``batch`` is purely cold (``prefix_len == 0``), allowing cold batches
          to skip waiting on unrelated in-flight lookahead DMAs.
        - A per-pool mapping of read page IDs when ``req_to_token`` and any
          active SWA/sidecar mappings are host-resident.
        - ``None`` when metadata is incomplete or non-CPU, forcing a
          conservative unscoped watermark wait on ``BatchGateCounter``.
    """
    reqs = getattr(batch, "reqs", None)
    if reqs is None:
        return None
    prefix_lens = getattr(batch, "prefix_lens", None)
    if prefix_lens is not None:
        if len(prefix_lens) != len(reqs):
            return None
        resolved_prefix_lens = [int(p) for p in prefix_lens]
    else:
        resolved_prefix_lens = []
        for req in reqs:
            p_len = getattr(req, "prefix_len", None)
            if p_len is None:
                return None
            resolved_prefix_lens.append(int(p_len))

    if not any(p > 0 for p in resolved_prefix_lens):
        return {pool: frozenset() for pool in _KV_PAGE_POOLS}

    req_to_token_pool = getattr(scheduler, "req_to_token_pool", None)
    req_to_token = getattr(req_to_token_pool, "req_to_token", None)
    if not isinstance(req_to_token, torch.Tensor) or req_to_token.device.type != "cpu":
        return None

    allocator = getattr(tree_cache, "token_to_kv_pool_allocator", None)
    page_size = int(getattr(tree_cache, "page_size", 0) or 0)
    if allocator is None or page_size <= 0:
        return None

    swa_alloc = getattr(allocator, "swa_attn_allocator", None)
    full_to_swa = None
    swa_page_size = page_size
    sidecar = None
    if swa_alloc is not None:
        full_to_swa = getattr(allocator, "full_to_swa_index_mapping", None)
        swa_page_size = int(getattr(swa_alloc, "page_size", page_size) or page_size)
        if (
            not isinstance(full_to_swa, torch.Tensor)
            or full_to_swa.device.type != "cpu"
            or swa_page_size <= 0
        ):
            return None
        sidecar = getattr(allocator, "draft_swa_sidecar", None)
        if sidecar is not None:
            sc_mapping = getattr(sidecar, "mapping", None)
            if sc_mapping is not None and (
                not isinstance(sc_mapping, torch.Tensor)
                or sc_mapping.device.type != "cpu"
            ):
                return None

    step = math.gcd(page_size, swa_page_size) if swa_alloc is not None else page_size
    if step <= 0:
        return None

    full_pages: set[int] = set()
    swa_pages: set[int] = set()
    draft_swa_pages: set[int] = set()

    for req, p_len in zip(reqs, resolved_prefix_lens, strict=True):
        if p_len <= 0:
            continue
        req_kv = getattr(req, "kv", None)
        row = getattr(req_kv, "req_pool_idx", None) if req_kv is not None else None
        if row is None:
            row = getattr(req, "req_pool_idx", None)
        if row is None or int(row) < 0:
            return None
        slots = req_to_token[int(row), :p_len:step]
        full_slots = slots[slots > 0]
        if full_slots.numel() == 0:
            continue
        full_pages.update((full_slots // page_size).tolist())

        if full_to_swa is not None:
            swa_slots = full_to_swa[full_slots]
            valid_swa = swa_slots[swa_slots > 0]
            swa_page_ids = (
                valid_swa // swa_page_size if valid_swa.numel() > 0 else valid_swa
            )
            if swa_page_ids.numel() > 0:
                swa_pages.update(swa_page_ids.tolist())
            if sidecar is not None:
                sc_mapping = getattr(sidecar, "mapping", None)
                sc_page_size = int(
                    getattr(sidecar, "page_size", swa_page_size) or swa_page_size
                )
                if sc_mapping is not None and sc_page_size > 0:
                    sc_slots = sc_mapping[full_slots]
                    valid_sc = sc_slots[sc_slots > 0]
                    if valid_sc.numel() > 0:
                        draft_swa_pages.update((valid_sc // sc_page_size).tolist())
                translate_pages = getattr(sidecar, "translate_pages", None)
                if translate_pages is not None and swa_page_ids.numel() > 0:
                    tr = translate_pages(swa_page_ids)
                    valid_tr = tr[tr > 0]
                    if valid_tr.numel() > 0:
                        draft_swa_pages.update(valid_tr.tolist())
            elif swa_page_ids.numel() > 0:
                draft_swa_pages.update(swa_page_ids.tolist())

    result: PageIdsByPool = {PoolName.KV: frozenset(full_pages)}
    if swa_alloc is not None:
        result[PoolName.SWA] = frozenset(swa_pages)
        result[PoolName.DRAFT_SWA] = frozenset(draft_swa_pages)
    return result


def gate_lookahead_before_run_batch(scheduler, batch, *args, **kwargs):
    del args, kwargs
    if not tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK.get():
        return
    ctx = _lookahead_context(scheduler)
    if ctx is None:
        return
    tree_cache, _, counter = ctx
    forward_mode = getattr(batch, "forward_mode", None)
    if forward_mode is not None and forward_mode.is_decode():
        # Decode batches only read already-resident KV pages and may reuse a
        # ScheduleBatch object promoted from an earlier prefill step.
        counter.set_consumer_watermark(-1)
        return
    pre_build_seq = getattr(batch, "_tpu_hicache_pre_build_seq", -1)
    post_build_seq = getattr(batch, "_tpu_hicache_load_seq", -1)
    batch_pages = _batch_prefix_page_ids(scheduler, tree_cache, batch)
    # CompiledForwardShim calls ``counter.wait()`` before every forward, which
    # waits on overlapping loads up to ``post_build_seq`` even when
    # ``hicache_consumer_index == -1``. Decode batches carry ``-1`` and never
    # wait on waiting-queue lookahead.
    counter.set_consumer_watermark(post_build_seq, page_ids_by_pool=batch_pages)
    # PD prefill early-send runs inside ``run_batch`` before
    # ``CompiledForwardShim`` and only clips this batch's own
    # ``hicache_load_page_ids``; wait for overlapping prior lookahead loads
    # (``<= pre_build_seq``) when any request in this batch has a cached prefix
    # so early-send never reads half-DMA'd KV pages (purely cold batches have no
    # cached prefix to send).
    reqs = getattr(batch, "reqs", None)
    prefix_lens = getattr(batch, "prefix_lens", None)
    has_prefix_hit = (
        reqs is None
        or (prefix_lens is not None and any(int(p) > 0 for p in prefix_lens))
        or (
            prefix_lens is None
            and any(int(getattr(r, "prefix_len", 1) or 0) > 0 for r in reqs)
        )
    )
    if (
        getattr(scheduler, "disaggregation_mode", None) == DisaggregationMode.PREFILL
        and pre_build_seq >= 0
        and has_prefix_hit
    ):
        counter.wait_up_to(pre_build_seq, page_ids_by_pool=batch_pages)


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType

    return [
        (
            "sglang.srt.managers.scheduler.Scheduler.get_new_batch_prefill",
            record_pre_build_seq,
            HookType.BEFORE,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler.get_new_batch_prefill",
            stamp_and_lookahead_after_prefill_build,
            HookType.AFTER,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler.run_batch",
            gate_lookahead_before_run_batch,
            HookType.BEFORE,
        ),
    ]
