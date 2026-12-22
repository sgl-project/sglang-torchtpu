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
How: Gated behind ``SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK`` (default ``0``).
     BEFORE ``Scheduler.get_new_batch_prefill`` snapshots
     ``BatchGateCounter.latest_seq`` (``pre_build_seq``).
     AFTER ``Scheduler.get_new_batch_prefill`` stamps ``pre_build_seq`` and
     ``post_build_seq`` onto ``plan.batch_to_run`` and, if deterministic
     eligibility and capacity checks pass, packs eligible requests from
     ``waiting_queue`` (and ``disagg_prefill_bootstrap_queue.queue`` under PD
     prefill) up to one microbatch's new-token / request budget via
     ``tree_cache.load_back(best_node, mem_quota=..., req=None)`` followed by
     one merged ``tree_cache.ready_to_load_host_cache()`` call.
     Registered before ``hicache_dma_ordering`` so deferred write-through D2H
     flushes behind both the batch H2D and the lookahead H2D.
     BEFORE ``Scheduler.run_batch`` updates
     ``BatchGateCounter.set_consumer_watermark(post_build_seq)`` so
     ``CompiledForwardShim`` waits on prior lookahead loads even when
     ``batch.hicache_consumer_index == -1``, and under PD prefill waits up to
     ``pre_build_seq`` before ``maybe_send_cached_prefix_chunk`` can read
     previously lookahead-loaded pages.
Upstream PR or issue: none yet (TPU-only lookahead DMA overlap).
Remove when: upstream scheduler adds a native deterministic lookahead
     load-back hook with watermark-gated read-before-DMA-complete waits.
"""

from __future__ import annotations

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs as core_envs
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.common import _req_radix_key
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.tpu_dma_hybrid_cache_controller import (
    BatchGateCounter,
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

    chunk_size = int(getattr(scheduler, "chunked_prefill_size", 0) or 0)
    pp_max_bs = int(getattr(scheduler, "pp_max_micro_batch_size", 0) or 0)
    max_microbatch_reqs = pp_max_bs if pp_max_bs > 0 else _MAX_LOOKAHEAD_REQS
    max_load_reqs = min(max_microbatch_reqs, _MAX_LOOKAHEAD_REQS)
    max_scan_reqs = max(max_microbatch_reqs, _MAX_LOOKAHEAD_SCAN_REQS)

    full_remaining, swa_remaining, swa_pages_per_id = _available_deterministic_headroom(
        scheduler, tree_cache
    )
    if full_remaining <= 0:
        return False
    # Never let speculative bootstrap-queue loads evict live HBM radix prefixes:
    # size their budget strictly from unallocated free HBM above full_reserve
    # (capped at half of that free headroom) rather than evictable HBM.
    allocator = tree_cache.token_to_kv_pool_allocator
    page_size = int(getattr(tree_cache, "page_size", 1) or 1)
    full_reserve = max(chunk_size, 2 * page_size)
    full_alloc = getattr(allocator, "full_attn_allocator", allocator)
    swa_alloc = getattr(allocator, "swa_attn_allocator", None)
    unallocated_full = max(0, int(full_alloc.available_size()) - full_reserve)
    bootstrap_full_budget = min(full_remaining, unallocated_full // 2)
    bootstrap_swa_budget = (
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
    new_tokens_accum = 0
    seen_nodes: set[object] = set()

    for req, is_bootstrap in _iter_lookahead_candidates(scheduler):
        if (
            loaded_reqs >= max_load_reqs
            or (resident_reqs + loaded_reqs) >= max_microbatch_reqs
            or scanned_reqs >= max_scan_reqs
        ):
            break
        if is_bootstrap and (
            bootstrap_loaded >= _MAX_BOOTSTRAP_LOOKAHEAD_REQS
            or bootstrap_scanned >= _MAX_BOOTSTRAP_SCAN_REQS
            or bootstrap_full_budget <= 0
        ):
            break
        if chunk_size > 0 and new_tokens_accum >= chunk_size:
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
        if is_bootstrap:
            eff_full = min(eff_full, bootstrap_full_budget)
        eff_swa = (
            None
            if swa_remaining is None or live_swa is None
            else min(swa_remaining, live_swa)
        )
        if is_bootstrap and eff_swa is not None and bootstrap_swa_budget is not None:
            eff_swa = min(eff_swa, bootstrap_swa_budget)

        if eff_swa is None and swa_pages_per_id > 0:
            need_full_equiv = host_hit_tokens + swa_host_hit_tokens * swa_pages_per_id
            if need_full_equiv > eff_full:
                break
        else:
            if host_hit_tokens > eff_full:
                break
            if swa_host_hit_tokens > 0 and eff_swa is not None:
                if swa_host_hit_tokens > eff_swa:
                    break

        # Passing ``req=None`` binds locks solely to
        # ``ongoing_load_back[best_node]`` (never to ``req``), so request
        # abort/cancellation or bootstrap failure before admission cannot leak
        # device/host pages or refcounts.
        if not tree_cache.load_back(best_node, mem_quota=eff_full, req=None):
            break
        seen_nodes.add(node_key)
        loaded_any = True
        loaded_reqs += 1
        if is_bootstrap:
            bootstrap_loaded += 1
        new_tokens_accum += est_new_tokens

        if eff_swa is None and swa_pages_per_id > 0:
            consumed = host_hit_tokens + swa_host_hit_tokens * swa_pages_per_id
            full_remaining = max(0, full_remaining - consumed)
            if is_bootstrap:
                bootstrap_full_budget = max(0, bootstrap_full_budget - consumed)
        else:
            full_remaining = max(0, full_remaining - host_hit_tokens)
            if is_bootstrap:
                bootstrap_full_budget = max(0, bootstrap_full_budget - host_hit_tokens)
                if bootstrap_swa_budget is not None:
                    bootstrap_swa_budget = max(
                        0, bootstrap_swa_budget - swa_host_hit_tokens
                    )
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


def gate_lookahead_before_run_batch(scheduler, batch, *args, **kwargs):
    del args, kwargs
    if not tpu_envs.SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK.get():
        return
    ctx = _lookahead_context(scheduler)
    if ctx is None:
        return
    _, _, counter = ctx
    forward_mode = getattr(batch, "forward_mode", None)
    if forward_mode is not None and forward_mode.is_decode():
        # Decode batches only read already-resident KV pages and may reuse a
        # ScheduleBatch object promoted from an earlier prefill step.
        counter.set_consumer_watermark(-1)
        return
    pre_build_seq = getattr(batch, "_tpu_hicache_pre_build_seq", -1)
    post_build_seq = getattr(batch, "_tpu_hicache_load_seq", -1)
    # CompiledForwardShim calls ``counter.wait()`` before every forward, which
    # waits up to ``post_build_seq`` even when ``hicache_consumer_index == -1``.
    # Decode batches carry ``-1`` and never wait on waiting-queue lookahead.
    counter.set_consumer_watermark(post_build_seq)
    # PD prefill early-send runs inside ``run_batch`` before
    # ``CompiledForwardShim`` and only clips this batch's own
    # ``hicache_load_page_ids``; wait for prior lookahead loads (``<= pre_build_seq``)
    # when any request in this batch has a cached prefix so early-send never
    # reads half-DMA'd KV pages (purely cold batches have no cached prefix to send).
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
        counter.wait_up_to(pre_build_seq)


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
