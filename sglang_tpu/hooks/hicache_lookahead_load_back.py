# SPDX-License-Identifier: Apache-2.0
"""Deterministically start async HiCache H2D load-back for the waiting_queue
head right after ``get_new_batch_prefill`` so H2D overlaps the current forward.

Why: Under PP8 and overlap scheduling, a waiting request whose prefix sits in
     L2 host DRAM waits until admission inside ``get_new_batch_prefill`` before
     issuing its H2D ``load_back``. That puts the full host->device DMA on the
     critical path of the admitted batch on every PP stage. Starting the next
     waiting request's ``load_back`` immediately after the current batch is
     built lets the DMA overlap the current batch's TPU forward, while still
     guaranteeing that the next step waits for completion before reading the
     loaded pages (including PD prefill early-send).
How: Gated behind ``SGLANG_TPU_HICACHE_LOOKAHEAD_LOAD_BACK`` (default ``0``).
     BEFORE ``Scheduler.get_new_batch_prefill`` snapshots
     ``BatchGateCounter.latest_seq`` (``pre_build_seq``).
     AFTER ``Scheduler.get_new_batch_prefill`` stamps ``pre_build_seq`` and
     ``post_build_seq`` onto ``plan.batch_to_run`` and, if deterministic
     eligibility and capacity checks pass, invokes
     ``tree_cache.load_back(best_node, mem_quota=..., req=None)`` followed by
     ``tree_cache.ready_to_load_host_cache()`` on ``waiting_queue[0]``.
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

    Uses only lockstep-identical counts (``available_size()``,
    ``full_evictable_size()``, ``window_evictable_size()``) so every TP and PP
    rank makes the exact same admission decision.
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
    full_quota = full_avail + full_evict - full_reserve
    if full_quota <= 0:
        return None

    # Unified shared-page allocator: Full and SWA draw from one physical pool.
    if (
        swa_alloc is not None
        and getattr(full_alloc, "held_pages", None) is not None
        and full_alloc.held_pages is getattr(swa_alloc, "held_pages", None)
    ):
        swa_pages_per_id = int(getattr(swa_alloc, "_pages_per_id", 1))
        total_full_equiv = host_hit_tokens + swa_host_hit_tokens * swa_pages_per_id
        if total_full_equiv > full_quota:
            return None
        return full_quota

    if host_hit_tokens > full_quota:
        return None

    if swa_host_hit_tokens > 0 and swa_alloc is not None:
        swa_avail = int(swa_alloc.available_size())
        swa_evict = int(tree_cache.window_evictable_size(BaseSWAKVPool.WINDOW_SUB_POOL))
        if swa_host_hit_tokens > swa_avail + swa_evict - swa_reserve:
            return None

    return full_quota


def _maybe_start_lookahead_load_back(
    scheduler,
    tree_cache,
    controller: TpuDMAHybridCacheController,
    counter: BatchGateCounter,
) -> bool:
    """Start deterministic async lookahead ``load_back`` for ``waiting_queue[0]``."""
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

    waiting_queue = getattr(scheduler, "waiting_queue", None)
    if not waiting_queue:
        return False
    req = waiting_queue[0]
    if (
        getattr(req, "to_finish", None) is not None
        or getattr(req, "positional_embed_overrides", None) is not None
        or getattr(req, "session", None) is not None
    ):
        return False

    token_ids = req.origin_input_ids + req.output_ids
    if not token_ids:
        return False
    compute_max = getattr(req, "_compute_max_prefix_len", None)
    max_prefix_len = compute_max(len(token_ids)) if compute_max is not None else None
    if max_prefix_len is not None and max_prefix_len <= 0:
        return False
    key = _req_radix_key(tree_cache, req, token_ids, max_prefix_len=max_prefix_len)
    match = tree_cache.match_prefix(MatchPrefixParams(key=key))

    host_hit_tokens = int(getattr(match, "host_hit_length", 0) or 0)
    window_hits = getattr(match, "window_host_hit_lengths", None) or {}
    swa_host_hit_tokens = sum(int(v) for v in window_hits.values())
    if host_hit_tokens <= 0 and swa_host_hit_tokens <= 0:
        return False

    best_node = getattr(match, "best_match_node", None)
    node_key = getattr(best_node, "id", best_node)
    if best_node is None or node_key in tree_cache.ongoing_load_back:
        return False

    mem_quota = _compute_deterministic_budgets(
        scheduler,
        tree_cache,
        host_hit_tokens=host_hit_tokens,
        swa_host_hit_tokens=swa_host_hit_tokens,
    )
    if mem_quota is None:
        return False

    # Passing ``req=None`` binds locks solely to ``ongoing_load_back[best_node]``
    # (never to ``req``), so request abort/cancellation before admission cannot
    # leak device/host pages or refcounts.
    if not tree_cache.load_back(best_node, mem_quota=mem_quota, req=None):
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
    # so early-send never reads half-DMA'd KV pages.
    if (
        getattr(scheduler, "disaggregation_mode", None) == DisaggregationMode.PREFILL
        and pre_build_seq >= 0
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
