"""PD decode prefix cache with host-RAM offload for sliding-window models.

Upstream keeps the PD decode prefix cache of sliding-window models such as
GPT-OSS in HBM only. On TPU with TPU DMA HiCache, this module also offloads it
to host RAM:

- Full-attention KV goes to RAM. A request's own restore loads only full KV,
  and prefill sends each request's SWA window fresh.
- Decode cache hits stop where the SWA window starts, so prefill always sends
  the window and the new tokens.
- With the KV offload to decode DRAM switched on
  (SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM), RAM also keeps the last
  SWA window of each cached path. Victim recall serves it from RAM;
  device-based prefix offers restore it before remote reads.
- With a draft (EAGLE3, DFlash, or DSpark on the experimental worker), the draft
  KV goes to RAM together with the full-attention KV.
- A PD prefill keeps upstream's SWA host tier in every case: the window of
  each evicted node, so requests that fork from a shared prefix resume there.

For every raiden PD decode prefix cache, sliding-window or not, a request that
reuses pages of an unfinished RAM restore waits for it. Restores that load only
auxiliary state (no KV pages) are not tracked.

``install()`` wraps a few upstream functions and registers a host stack
strategy. Except for the restore hold, each behaves exactly like upstream unless
the decode cache is one of these caches.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import logging
import sys
import weakref
from typing import Any, Callable, Iterator, Optional

import numpy as np
import torch
import torch.distributed as dist

from sglang.srt.disaggregation.decode import DecodePreallocQueue, DecodeRequest
from sglang.srt.disaggregation.decode_hicache_mixin import (
    DecodeHiCacheTransferMixin,
    DecodePrefixMatch,
    HiCacheRestoreResult,
)
from sglang.srt.disaggregation.utils import pre_alloc_fill_len
from sglang.srt.distributed.utils import get_pp_indices
from sglang.srt.environ import envs
from sglang.srt.mem_cache import kv_cache_builder
from sglang.srt.mem_cache.common import match_kv_cache
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.hicache_auto_size import (
    auto_size_hicache,
    register_sizeable_pool,
)
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    SidecarPoolSpec,
)
from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.pool_host import HostPoolGroup
from sglang.srt.mem_cache.pool_host.base import (
    host_memory_allocating_ranks_scope,
    ranks_per_host,
)
from sglang.srt.mem_cache.registry import TreeCacheBuildContext
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.components.base import CacheTransferPhase
from sglang.srt.mem_cache.unified_cache.components.swa import SWAComponent
from sglang.srt.mem_cache.unified_cache.tree_core_registry import (
    select_tree_core_backend,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_disagg, get_memory
from sglang.srt.speculative.base_spec_worker import HiCacheDraftMode, HiCacheDraftPlan
from sglang_tpu.disaggregation import is_tpu_sync_transfer_backend
from sglang_tpu.disaggregation.decode_dram_offload.startup_validation import (
    supports_host_speculation,
)
from sglang_tpu.disaggregation.raiden.dram_offload_channel import (
    decode_dram_offload_peer_pp_size,
)
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.kv_pool_host import tpu_dma_host_kv_pool_cls
from sglang_tpu.tpu_dma_hicache import (
    is_tpu_dma_hicache_backend,
    page_major_tensors,
    tpu_dma_hicache_backends,
)
from sglang_tpu.tpu_dma_hybrid_cache_controller import TpuDMAHybridCacheController
from sglang_tpu.unified_kv_pool import TpuUnifiedSWAKVPool

logger = logging.getLogger(__name__)

# Set by install(), which runs once per scheduler process.
_is_installed = False
# Decode caches whose requests restore only full KV from RAM, added by the
# host stack builder.
_full_only_host_caches: weakref.WeakSet[UnifiedRadixCache] = weakref.WeakSet()
# The subset that also keeps the last SWA window of each path in RAM.
_window_host_caches: weakref.WeakSet[UnifiedRadixCache] = weakref.WeakSet()
# The subset whose host pools store opaque pages formatted for a paired PP
# prefill stage rather than this Decode rank's own TP-sharded HBM layout.
_opaque_peer_host_caches: weakref.WeakSet[UnifiedRadixCache] = weakref.WeakSet()
# Decoupled opaque PP-peer backing-store host trees, keyed by Decode's primary
# HBM-only radix cache. Keeping the two trees separate lets Decode reuse its
# own TP-sharded HBM prefix cache (decode_prefix_len > 0) without ever mixing
# opaque PP-stage host pages into Decode's L1/L2 write-through/eviction invariants.
_opaque_offload_backing_caches: weakref.WeakKeyDictionary[
    UnifiedRadixCache, UnifiedRadixCache
] = weakref.WeakKeyDictionary()
# Set only while the prefix offer restores a window (swa_window_restore()). The
# SWA load-back and the strict match run only then: a request's own restore
# anchors at its window start, usually an SWA tombstone, which LOAD_BACK asserts on.
_swa_window_restore = False
# Raiden PD decode prefix caches whose requests wait for unfinished restores.
_restore_gated_caches: weakref.WeakSet[UnifiedRadixCache] = weakref.WeakSet()
# Owned by _build_kv_cache for the duration of one cache build. While set, the
# tree cache factory enables HiCache and _FullOnlySwaStrategy matches.
_is_building_full_only_host_cache = False
# The draft HiCache plan, target model config, and draft model config of that build.
_building_draft_plan: Optional[HiCacheDraftPlan] = None
_building_model_config: Optional[Any] = None
_building_draft_model_config: Optional[Any] = None
# Device pages of each full KV load a restore-gated cache's controller issued,
# by anchor node id. An entry is in flight while the anchor is in
# ongoing_load_back.
_load_device_pages: weakref.WeakKeyDictionary[Any, dict[int, torch.Tensor]] = (
    weakref.WeakKeyDictionary()
)


def keeps_swa_windows_in_host() -> bool:
    """Whether host RAM also keeps the last SWA window of each path, on either
    role: the KV offload to decode DRAM moves a branch with its window, and
    Adaptive Hybrid PD Decode restores full+SWA windows for local EXTEND."""
    return bool(
        tpu_envs.SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM.get()
        or tpu_envs.SGLANG_TPU_HYBRID_DECODE_LOCAL_PREFILL.get()
    )


def uses_full_only_host_cache(tree_cache: Any) -> bool:
    """Whether ``tree_cache`` is a decode cache whose requests restore only full KV."""
    return tree_cache in _full_only_host_caches


def is_building_full_only_host_cache() -> bool:
    """Whether the current thread/process is building a full-only PD decode host stack."""
    return _is_building_full_only_host_cache


def uses_window_host_cache(tree_cache: Any) -> bool:
    """Whether ``tree_cache`` also keeps the last SWA window of each path in RAM."""
    return tree_cache in _window_host_caches


def uses_opaque_peer_host_cache(tree_cache: Any) -> bool:
    """Whether ``tree_cache`` holds opaque PP-peer host pages (never H2D-loaded
    into Decode's own TP-sharded HBM, only pushed by and recalled to Prefill)."""
    return tree_cache in _opaque_peer_host_caches


def opaque_offload_cache_of(tree_cache: Any) -> Any:
    """Return the dedicated host-only opaque PP-peer offload tree paired with
    Decode's primary HBM radix cache, or ``tree_cache`` itself when single-tree."""
    try:
        return _opaque_offload_backing_caches.get(tree_cache, tree_cache)
    except TypeError:
        return tree_cache


def has_separate_opaque_offload_cache(tree_cache: Any) -> bool:
    """Whether ``tree_cache`` is Decode's HBM-only radix cache paired with a
    separate opaque PP-peer host backing store."""
    try:
        return tree_cache in _opaque_offload_backing_caches
    except TypeError:
        return False


def _uses_opaque_peer_offload() -> bool:
    """Whether this Decode builds opaque PP-peer backing-store host pools."""
    return (
        bool(tpu_envs.SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM.get())
        and decode_dram_offload_peer_pp_size() > 1
    )


def _extract_all_swa_draft_pool(
    draft_plan: Optional[HiCacheDraftPlan],
) -> Optional[Any]:
    """Return the all-SWA draft device sub-pool when ``draft_plan`` is a single
    all-SWA sidecar (e.g. windowed DFlash2), else None."""
    if draft_plan is None or draft_plan.mode != HiCacheDraftMode.SIDECAR:
        return None
    device_pools = getattr(draft_plan, "device_pools", ())
    if len(device_pools) != 1:
        return None
    pool = device_pools[0]
    if isinstance(pool, SWAKVPool):
        full_layers = getattr(getattr(pool, "full_kv_pool", None), "layer_num", 0)
        swa_pool = getattr(pool, "swa_kv_pool", None)
        if full_layers == 0 and swa_pool is not None and swa_pool.layer_num > 0:
            return swa_pool
        return None
    if getattr(pool, "follows_target_swa_ids", False) is True:
        return pool if getattr(pool, "layer_num", 0) > 0 else None
    return None


def _in_window_restore(tree_cache: Any) -> bool:
    """Whether ``tree_cache`` is restoring a window right now (inside
    ``swa_window_restore``): the one time its SWA KV is matched and loaded
    back as upstream does."""
    return _swa_window_restore and uses_window_host_cache(tree_cache)


@contextlib.contextmanager
def swa_window_restore() -> Iterator[None]:
    """Match and load back SWA windows as upstream does, for this block only."""
    global _swa_window_restore
    assert not _swa_window_restore, "nested SWA window restore"
    _swa_window_restore = True
    try:
        yield
    finally:
        _swa_window_restore = False


@contextlib.contextmanager
def _full_only_host_cache_build(
    draft_plan: Optional[HiCacheDraftPlan],
    model_config: Optional[Any] = None,
    draft_model_config: Optional[Any] = None,
) -> Iterator[None]:
    global _is_building_full_only_host_cache, _building_draft_plan
    global _building_model_config, _building_draft_model_config
    assert not _is_building_full_only_host_cache, "nested full-only cache build"
    _is_building_full_only_host_cache = True
    _building_draft_plan = draft_plan
    _building_model_config = model_config
    _building_draft_model_config = draft_model_config
    try:
        yield
    finally:
        _is_building_full_only_host_cache = False
        _building_draft_plan = None
        _building_model_config = None
        _building_draft_model_config = None


def _bigram_boundary(tree_cache: UnifiedRadixCache) -> int:
    """Extra token a prefix match needs to cover its last page under EAGLE.

    EAGLE keys the cache by token pairs, so N tokens make only N - 1 keys.
    """
    return 1 if tree_cache.tree_core.is_eagle else 0


# ---------------------------------------------------------------------------
# Cache construction
# ---------------------------------------------------------------------------


def _should_use_full_only_host_cache(
    *, enable_hierarchical_cache: bool, is_hybrid_swa: bool
) -> bool:
    disagg = get_disagg()
    return (
        enable_hierarchical_cache
        and is_hybrid_swa
        and disagg.disaggregation_mode == "decode"
        and disagg.disaggregation_decode_enable_radix_cache
    )


def _validate_full_only_host_cache_config(
    *,
    page_size: int,
    spec_algorithm: Any,
    hicache_draft_plan: Optional[HiCacheDraftPlan],
) -> None:
    """Raise for settings the full-only cache does not support."""
    memory = get_memory()
    requirements = (
        (
            is_tpu_dma_hicache_backend(memory.hicache_io_backend),
            "--hicache-io-backend must be one of "
            + ", ".join(tpu_dma_hicache_backends()),
        ),
        (
            memory.hicache_host_memory_mode == "cache",
            "--hicache-host-memory-mode must be cache to keep reusable host KV",
        ),
        (
            memory.hicache_storage_backend is None,
            "--hicache-storage-backend (L3) restores are not supported",
        ),
        (page_size > 1, "--page-size must be > 1 for the page-aligned SWA tail"),
        (
            spec_algorithm.supports_pd_decode_swa_hicache(),
            f"speculative algorithm {spec_algorithm.name} is not supported in this mode",
        ),
        # EAGLE3 and DFlash-family draft KV reaches RAM through upstream's draft
        # sidecar pool, except under DFlash2Megakernel (which keeps its own
        # ephemeral per-request FP8 draft KV ring and uses no HiCache sidecar
        # unless DRAM offload explicitly requests one).
        (
            not (spec_algorithm.is_eagle3() or spec_algorithm.is_dflash_family())
            or (
                spec_algorithm.is_dflash_family()
                and tpu_envs.SGLANG_TPU_DFLASH2_MEGAKERNEL.get()
            )
            or (
                hicache_draft_plan is not None
                and hicache_draft_plan.mode == HiCacheDraftMode.SIDECAR
            ),
            "EAGLE3, DFlash and DSpark draft KV must use the HiCache draft sidecar",
        ),
        # The victim push and host recall move FULL, SWA, and all-SWA windowed
        # draft sidecars (PoolName.DRAFT_SWA over Raiden); full-attention draft
        # sidecars (PoolName.DRAFT) are not transferred yet and stay refused.
        (
            hicache_draft_plan is None
            or not tpu_envs.SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM.get()
            or (
                _extract_all_swa_draft_pool(hicache_draft_plan) is not None
                and is_tpu_sync_transfer_backend(
                    getattr(get_disagg(), "disaggregation_transfer_backend", "raiden")
                )
            )
            or (
                hicache_draft_plan.mode == HiCacheDraftMode.NONE
                and supports_host_speculation(
                    get_disagg().disaggregation_transfer_backend,
                    memory.hicache_io_backend,
                    spec_algorithm.name,
                )
            ),
            "the KV offload to decode DRAM does not transfer full-attention "
            "HiCache draft sidecars yet; use an all-SWA draft sidecar, run the "
            "draft without a sidecar, or unset "
            "SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM",
        ),
        # A packed draft lives inside the full KV pool, which this build does
        # not lay out for.
        (
            hicache_draft_plan is None
            or hicache_draft_plan.mode != HiCacheDraftMode.PACKED,
            "A packed draft KV pool is not supported",
        ),
        # Upstream auto-sizes the host pool for it, and so would this build.
        (
            get_disagg().disaggregation_decode_retraction_backup != "host_pool",
            "--disaggregation-decode-retraction-backup host_pool is not supported",
        ),
    )
    for is_met, requirement in requirements:
        if not is_met:
            raise ValueError(
                "PD decode radix cache + HiCache for sliding-window models: "
                f"{requirement}."
            )


def _build_kv_cache(
    upstream: Callable,
    *,
    enable_hierarchical_cache: bool,
    tp_worker: Any,
    page_size: int,
    spec_algorithm: Any,
    hicache_draft_plan: Optional[HiCacheDraftPlan] = None,
    **other_kwargs,
):
    """Wraps ``build_kv_cache``: build the decode cache with a full-only RAM pool.

    Upstream rejects HiCache for this setup, so the flag goes in as False and
    ``_create_tree_cache`` turns HiCache back on, draft KV included.
    ``test_upstream_flag_uses_are_known`` fails if upstream starts reading the
    flag somewhere new.
    """
    kwargs = dict(
        tp_worker=tp_worker,
        page_size=page_size,
        spec_algorithm=spec_algorithm,
        hicache_draft_plan=hicache_draft_plan,
        **other_kwargs,
    )
    if not _should_use_full_only_host_cache(
        enable_hierarchical_cache=enable_hierarchical_cache,
        is_hybrid_swa=tp_worker.is_hybrid_swa,
    ):
        return upstream(enable_hierarchical_cache=enable_hierarchical_cache, **kwargs)
    _validate_full_only_host_cache_config(
        page_size=page_size,
        spec_algorithm=spec_algorithm,
        hicache_draft_plan=hicache_draft_plan,
    )
    logger.info(
        "PD decode SWA HiCache: requests restore full-attention KV from RAM, "
        "their SWA window comes from prefill%s.",
        (
            "; host RAM keeps the last window of each path"
            if keeps_swa_windows_in_host()
            else ""
        ),
    )
    draft_worker = getattr(tp_worker, "draft_worker", None)
    draft_model_config = getattr(
        getattr(draft_worker, "model_runner", None), "model_config", None
    )
    # Upstream rejects decode SWA radix + HiCache before it builds the tree.
    # _create_tree_cache turns HiCache back on for this build.
    with _full_only_host_cache_build(
        hicache_draft_plan,
        model_config=other_kwargs.get("model_config"),
        draft_model_config=draft_model_config,
    ):
        return upstream(enable_hierarchical_cache=False, **kwargs)


def _create_tree_cache(upstream: Callable, ctx: TreeCacheBuildContext):
    """Wraps ``create_tree_cache``: turn HiCache back on for a full-only build,
    draft KV included, and register raiden PD decode caches for the restore hold."""
    global _is_building_full_only_host_cache
    if not _is_building_full_only_host_cache:
        cache = upstream(ctx)
        _gate_decode_restores(cache)
        return cache
    draft_plan = _building_draft_plan
    # The match policy below is implemented for the Python tree core only.
    # Upstream defaults to the Rust core, which the registry resolves back to
    # Python for a TPU allocator; check what it resolves to, not the setting.
    tree_core = (
        select_tree_core_backend(ctx.params)
        if ctx.params is not None
        else envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.get()
    )
    if tree_core != "python":
        raise ValueError(
            "PD decode radix cache + HiCache for sliding-window models: "
            "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND must resolve to python, "
            f"got {tree_core!r}."
        )
    # build_kv_cache skips auto-sizing and draft registration with the flag
    # off. Sizing against the full + SWA device bytes leaves the full-only
    # host pool within budget.
    if _uses_opaque_peer_offload():
        # Decouple Decode's own TP-sharded HBM prefix cache (main_cache, pure
        # HBM with enable_hierarchical_cache=False) from Prefill's opaque
        # PP-stage DRAM backing store (offload_cache, host-only HiCache tree).
        # This preserves Decode HBM prefix reuse (decode_prefix_len > 0) while
        # keeping opaque PP-stage pages isolated from L1/L2 eviction and D2H
        # backup invariants.
        _is_building_full_only_host_cache = False
        try:
            main_cache = upstream(
                dataclasses.replace(ctx, enable_hierarchical_cache=False)
            )
        finally:
            _is_building_full_only_host_cache = True
        if not isinstance(main_cache, UnifiedRadixCache):
            raise ValueError(
                "Opaque PP decode DRAM offload needs UnifiedRadixCache for "
                f"Decode HBM prefix caching, got {type(main_cache).__name__}."
            )
        offload_params = (
            dataclasses.replace(
                ctx.params,
                enable_metrics=False,
                enable_kv_cache_events=False,
            )
            if ctx.params is not None
            else None
        )
        offload_ctx = dataclasses.replace(
            ctx, params=offload_params, enable_hierarchical_cache=True
        )
        with auto_size_hicache(ctx.params, draft_plan, enabled=True):
            offload_cache = upstream(offload_ctx)
            if not uses_opaque_peer_host_cache(offload_cache):
                raise ValueError(
                    "Opaque PP decode DRAM offload failed to build an opaque "
                    f"PP-peer host stack, got {type(offload_cache).__name__}."
                )
        _opaque_peer_host_caches.add(main_cache)
        _opaque_offload_backing_caches[main_cache] = offload_cache
        logger.info(
            "Opaque PP decode DRAM offload: decoupled Decode HBM radix cache "
            "(device-only) from opaque PP-peer host backing store."
        )
        return main_cache
    with auto_size_hicache(ctx.params, draft_plan, enabled=True):
        cache = upstream(dataclasses.replace(ctx, enable_hierarchical_cache=True))
        if not uses_full_only_host_cache(cache):
            raise ValueError(
                "PD decode SWA HiCache needs the unified radix tree with a "
                f"full-attention + SWA pool, got {type(cache).__name__}."
            )
        if draft_plan is not None and not uses_opaque_peer_host_cache(cache):
            kv_cache_builder.maybe_register_hicache_draft(
                tree_cache=cache, draft_plan=draft_plan
            )
    return cache


def _create_cache_controller(
    *,
    params: Any,
    host_pool_group: HostPoolGroup,
    transfer_layer_id_max: int,
    load_cache_event: Any,
    storage_backend: Optional[str],
    storage_backend_extra_config: Optional[dict],
    prefetch_threshold: int,
    model_name: Optional[str],
    enable_storage_metrics: bool,
) -> HybridCacheController:
    memory = get_memory()
    return HybridCacheController.create_for_backend(
        params.token_to_kv_pool_allocator,
        host_pool_group,
        params.page_size,
        params.tp_cache_group,
        load_cache_event=load_cache_event,
        attn_cp_group=params.attn_cp_cache_group,
        attn_tp_group=params.attn_tp_cache_group,
        pp_group=params.pp_cache_group,
        write_policy=memory.hicache_write_policy,
        io_backend=memory.hicache_io_backend,
        storage_backend=storage_backend,
        prefetch_threshold=prefetch_threshold,
        model_name=model_name,
        storage_backend_extra_config=storage_backend_extra_config,
        transfer_layer_id_max=transfer_layer_id_max,
        enable_storage_metrics=enable_storage_metrics,
        host_memory_mode=memory.hicache_host_memory_mode,
    )


def _register_decode_host_cache(
    cache: UnifiedRadixCache, cache_controller: HybridCacheController
) -> None:
    _full_only_host_caches.add(cache)
    _restore_gated_caches.add(cache)
    _load_device_pages[cache_controller] = {}


def _build_full_only_host_stack(
    *,
    cache: UnifiedRadixCache,
    kvcache: Any,
    params: Any,
    **controller_kwargs,
) -> hybrid_pool_assembler.StackBuildResult:
    """Build the RAM pool and its controller for full-attention KV only.

    Like ``build_hybrid_swa_stack`` without the SWA pool, so the full pool gets the
    whole host budget.
    """
    # Draft KV registers as a sidecar after this build, never packed.
    assert not params.mtp_draft_device_pools, "packed MTP draft KV is not supported"
    full_layer_mapping, swa_layer_mapping = hybrid_pool_assembler._swa_layer_mappings(
        kvcache
    )
    # Full-attention layers interleave with SWA layers. Transfers keep the
    # stage-wide layer span even though only full-attention layers move.
    transfer_layer_id_max = (
        max(full_layer_mapping.keys() | swa_layer_mapping.keys()) + 1
    )
    full_device_pool = (
        kvcache.kv_pool
        if isinstance(kvcache, TpuUnifiedSWAKVPool)
        else kvcache.full_kv_pool
    )
    memory = get_memory()
    full_host_pool = hybrid_pool_assembler.build_kv_host_pool(
        kv_pool=full_device_pool,
        page_size=params.page_size,
        host_size=memory.hicache_size if memory.hicache_size > 0 else None,
        pool_label="full",
    )
    host_pool_group = HostPoolGroup(
        [
            hybrid_pool_assembler.build_pool_entry(
                name=PoolName.KV,
                host_pool=full_host_pool,
                device_pool=full_device_pool,
                layer_mapping=full_layer_mapping,
                transfer_layer_id_max=transfer_layer_id_max,
                is_anchor=True,
            )
        ]
    )
    cache_controller = _create_cache_controller(
        params=params,
        host_pool_group=host_pool_group,
        transfer_layer_id_max=transfer_layer_id_max,
        **controller_kwargs,
    )
    _register_decode_host_cache(cache, cache_controller)
    return hybrid_pool_assembler.StackBuildResult(
        host_pool_group=host_pool_group,
        cache_controller=cache_controller,
        component_host_pools={ComponentType.FULL: full_host_pool},
        pools_desc="Full (SWA window from prefill)",
    )


def _build_full_swa_host_stack(
    *,
    cache: UnifiedRadixCache,
    kvcache: Any,
    params: Any,
    **controller_kwargs,
) -> hybrid_pool_assembler.StackBuildResult:
    """Build the full pool plus an SWA pool for the last window of each path,
    both sized as upstream sizes a hybrid host stack (``--hicache-ratio``, or
    ``--hicache-size`` split by device bytes), with the callbacks upstream's
    SWA strategy uses. The controller is this module's, so the group is built
    directly."""
    assert not params.mtp_draft_device_pools, "packed MTP draft KV is not supported"
    full_layer_mapping, swa_layer_mapping = hybrid_pool_assembler._swa_layer_mappings(
        kvcache
    )
    transfer_layer_id_max = (
        max(full_layer_mapping.keys() | swa_layer_mapping.keys()) + 1
    )
    allocator = params.token_to_kv_pool_allocator
    memory = get_memory()
    kv_host_size, swa_host_size = _upstream_host_pool_sizes(memory, kvcache)
    host_pool_group = hybrid_pool_assembler.build_hybrid_swa_group(
        page_size=params.page_size,
        full_kv_pool=kvcache.full_kv_pool,
        swa_kv_pool=kvcache.swa_kv_pool,
        full_layer_mapping=full_layer_mapping,
        swa_layer_mapping=swa_layer_mapping,
        kv_host_size=kv_host_size,
        swa_host_size=swa_host_size,
        host_swa_evict_fn=lambda n: cache.evict_host(n, ComponentType.SWA),
        device_swa_evict_fn=lambda n: hybrid_pool_assembler._evict_swa_for_device_alloc(
            cache, n
        ),
        swa_attn_allocator=allocator.swa_attn_allocator,
        transfer_layer_id_max=transfer_layer_id_max,
    )
    cache_controller = _create_cache_controller(
        params=params,
        host_pool_group=host_pool_group,
        transfer_layer_id_max=transfer_layer_id_max,
        **controller_kwargs,
    )
    _register_decode_host_cache(cache, cache_controller)
    _window_host_caches.add(cache)
    return hybrid_pool_assembler.StackBuildResult(
        host_pool_group=host_pool_group,
        cache_controller=cache_controller,
        component_host_pools={
            ComponentType.FULL: host_pool_group.get_pool(PoolName.KV),
            ComponentType.SWA: host_pool_group.get_pool(PoolName.SWA),
        },
        pools_desc="Full + SWA (path-end windows)",
    )


def _upstream_host_pool_sizes(memory: Any, kvcache: Any) -> tuple:
    """(full, SWA) host pool sizes as upstream's hybrid stack sizes them:
    ``--hicache-size`` split by the pools' device bytes or
    ``--hicache-swa-fraction``, or (None, None) for the ``--hicache-ratio``
    sizing the group applies itself."""
    if memory.hicache_size <= 0:
        return None, None
    return hybrid_pool_assembler._split_hybrid_swa_hicache_size(
        memory.hicache_size,
        full_kv_pool=kvcache.full_kv_pool,
        swa_kv_pool=kvcache.swa_kv_pool,
        swa_fraction=memory.hicache_swa_fraction,
    )


def _pool_bytes_per_token(pool: Any, page_size: int) -> int:
    """Actual padded host bytes per token for a TPU page-major device pool."""
    page_bytes = sum(
        int(np.prod(t.shape[1:])) * t.element_size() for t in page_major_tensors(pool)
    )
    return page_bytes // page_size


def _build_opaque_peer_device_pool(
    src_pool: Any,
    *,
    layer_num: int,
    start_layer: int,
    head_num: int,
) -> Any:
    """Build a 1-block dummy device pool matching a paired prefill PP stage's
    exact page byte layout.

    Args:
        src_pool: Decode's own local fused TPU sub-pool (``full_kv_pool``,
            ``swa_kv_pool``, or draft ``swa_kv_pool``).
        layer_num: Number of layers owned by the paired prefill PP stage in
            this sub-pool.
        start_layer: First global layer id of the paired prefill PP stage.
        head_num: Unpacked KV head count per rank on the paired prefill stage.
    """
    pack = int(getattr(src_pool, "kv_pack_heads", 1) or 1)
    head_dim = int(src_pool.head_dim) // pack
    v_head_dim = int(getattr(src_pool, "v_head_dim", src_pool.head_dim)) // pack
    return type(src_pool)(
        size=0,
        page_size=int(src_pool.page_size),
        dtype=src_pool.store_dtype,
        head_num=head_num,
        head_dim=head_dim,
        v_head_dim=v_head_dim,
        layer_num=layer_num,
        device=src_pool.device,
        enable_memory_saver=False,
        start_layer=start_layer,
        end_layer=start_layer + layer_num,
        allocation_label=getattr(src_pool, "allocation_label", None),
    )


def _sync_opaque_host_tokens(
    local_full_tokens: int,
    local_swa_tokens: int,
    attn_tp_group: Any,
) -> tuple[int, int]:
    """MIN-reduce opaque host token capacities across Decode's attention-TP
    ranks so every rank allocates the exact same page count despite differing
    per-stage layer counts and rank-(PP-1) DRAFT_SWA memory."""
    if (
        attn_tp_group is None
        or not dist.is_initialized()
        or dist.get_world_size(attn_tp_group) <= 1
    ):
        return local_full_tokens, local_swa_tokens
    limits = torch.tensor([local_full_tokens, local_swa_tokens], dtype=torch.int64)
    dist.all_reduce(limits, op=dist.ReduceOp.MIN, group=attn_tp_group)
    return int(limits[0].item()), int(limits[1].item())


def _opaque_draft_allocating_ranks(*, decode_attn_tp: int, peer_attn_tp: int) -> int:
    """Return how many local Decode ranks allocate the opaque ``DRAFT_SWA`` pool.

    Only Decode ranks paired with the last Prefill PP stage allocate
    ``draft_swa_host_pool`` (``peer_attn_tp`` ranks per Decode attention-TP
    group). On a host with ``local_ranks = ranks_per_host()`` ranks, there are
    ``ceil(local_ranks / decode_attn_tp)`` local groups, clamped to
    ``local_ranks`` when a single peer stage spans an entire host or more.
    """
    local_ranks = ranks_per_host()
    groups_per_host = (local_ranks + decode_attn_tp - 1) // decode_attn_tp
    return max(1, min(local_ranks, peer_attn_tp * groups_per_host))


def _build_opaque_pp_host_stack(
    *,
    cache: UnifiedRadixCache,
    kvcache: Any,
    params: Any,
    draft_plan: Optional[HiCacheDraftPlan],
    model_config: Optional[Any],
    draft_model_config: Optional[Any] = None,
    **controller_kwargs,
) -> hybrid_pool_assembler.StackBuildResult:
    """Build Decode's opaque PP-peer backing-store host stack.

    When a PP>1 prefill offloads KV to a TP>1, PP=1 decode
    (``SGLANG_RAIDEN_PIPELINE_TRANSFER=1`` and ``peer_pp_size > 1``), Decode
    rank ``r`` pairs 1-to-1 with prefill worker
    ``(pp_rank = r // peer_attn_tp, attn_tp_rank = r % peer_attn_tp)``.
    Its host pools store that stage's exact opaque page bytes (layers in
    ``[stage_start, stage_end)`` and prefill's KV head count) over 1-block
    dummy device pools (<10 MiB HBM/rank), and rank ``peer_pp_rank ==
    peer_pp_size - 1`` also stores the paired prefill last stage's
    ``PoolName.DRAFT_SWA`` sidecar. Decode never H2D-loads or D2H-backs-up
    these pools; they serve strictly as remote DRAM for prefill victim pushes
    and prefix recalls.
    """
    assert not params.mtp_draft_device_pools, "packed MTP draft KV is not supported"
    peer_pp_size = decode_dram_offload_peer_pp_size()
    attn_tp_group = params.attn_tp_cache_group
    if attn_tp_group is not None and dist.is_initialized():
        decode_attn_tp = dist.get_world_size(attn_tp_group)
        decode_rank = dist.get_rank(attn_tp_group)
    else:
        decode_attn_tp = peer_pp_size
        decode_rank = 0
    if decode_attn_tp < peer_pp_size or decode_attn_tp % peer_pp_size != 0:
        raise ValueError(
            f"Opaque PP decode DRAM offload requires decode attn_tp_size "
            f"({decode_attn_tp}) to be a positive multiple of peer_pp_size "
            f"({peer_pp_size})."
        )
    peer_attn_tp = decode_attn_tp // peer_pp_size
    peer_pp_rank = decode_rank // peer_attn_tp
    head_scale = decode_attn_tp // peer_attn_tp

    full_layer_mapping, swa_layer_mapping = hybrid_pool_assembler._swa_layer_mappings(
        kvcache
    )
    num_hidden_layers = max(full_layer_mapping.keys() | swa_layer_mapping.keys()) + 1
    stage_start, stage_end = get_pp_indices(
        num_hidden_layers, peer_pp_rank, peer_pp_size
    )
    peer_full_layers = [
        layer
        for layer in sorted(full_layer_mapping)
        if stage_start <= layer < stage_end
    ]
    peer_swa_layers = [
        layer for layer in sorted(swa_layer_mapping) if stage_start <= layer < stage_end
    ]
    if not peer_full_layers or not peer_swa_layers:
        raise ValueError(
            f"Opaque PP decode DRAM offload requires every paired prefill stage "
            f"to own both full and SWA layers; stage {peer_pp_rank} "
            f"[{stage_start}:{stage_end}) has {len(peer_full_layers)} full and "
            f"{len(peer_swa_layers)} SWA layers."
        )

    def _peer_heads(src_pool: Any, *, kind: str) -> int:
        if model_config is not None:
            if kind == "swa" and hasattr(model_config, "get_swa_num_kv_heads"):
                return int(model_config.get_swa_num_kv_heads(peer_attn_tp))
            if kind == "full" and hasattr(model_config, "get_num_kv_heads"):
                return int(model_config.get_num_kv_heads(peer_attn_tp))
        if kind == "draft":
            draft_cfg = (
                draft_model_config
                or getattr(draft_plan, "model_config", None)
                or getattr(src_pool, "_draft_model_config", None)
                or getattr(src_pool, "model_config", None)
            )
            if draft_cfg is not None and hasattr(draft_cfg, "get_swa_num_kv_heads"):
                return int(draft_cfg.get_swa_num_kv_heads(peer_attn_tp))
            if draft_cfg is not None and hasattr(draft_cfg, "get_num_kv_heads"):
                return int(draft_cfg.get_num_kv_heads(peer_attn_tp))
        pack = int(getattr(src_pool, "kv_pack_heads", 1) or 1)
        return int(src_pool.head_num) * pack * head_scale

    peer_full_dev = _build_opaque_peer_device_pool(
        kvcache.full_kv_pool,
        layer_num=len(peer_full_layers),
        start_layer=stage_start,
        head_num=_peer_heads(kvcache.full_kv_pool, kind="full"),
    )
    peer_swa_dev = _build_opaque_peer_device_pool(
        kvcache.swa_kv_pool,
        layer_num=len(peer_swa_layers),
        start_layer=stage_start,
        head_num=_peer_heads(kvcache.swa_kv_pool, kind="swa"),
    )
    draft_swa_src = (
        _extract_all_swa_draft_pool(draft_plan)
        if peer_pp_rank == peer_pp_size - 1
        else None
    )
    peer_draft_swa_dev = (
        _build_opaque_peer_device_pool(
            draft_swa_src,
            layer_num=int(draft_swa_src.layer_num),
            start_layer=int(getattr(draft_swa_src, "start_layer", 0) or 0),
            head_num=_peer_heads(draft_swa_src, kind="draft"),
        )
        if draft_swa_src is not None
        else None
    )

    page_size = int(params.page_size)
    memory = get_memory()
    full_bpt = _pool_bytes_per_token(peer_full_dev, page_size)
    swa_bpt = _pool_bytes_per_token(peer_swa_dev, page_size)
    draft_swa_bpt = (
        _pool_bytes_per_token(peer_draft_swa_dev, page_size)
        if peer_draft_swa_dev is not None
        else 0
    )
    effective_swa_bpt = swa_bpt + draft_swa_bpt
    if memory.hicache_size > 0:
        full_gb, swa_gb = _upstream_host_pool_sizes(memory, kvcache)
        # Ranks share one host's RAM; under asymmetric PP partitions (e.g.
        # rank 7 owning DRAFT_SWA at 30 KiB/tok vs 10-12 KiB/tok on ranks 0-6),
        # computing the host-wide aggregate SWA+draft budget and summing
        # effective_swa_bpt across all ranks avoids stranding ~92 GB of DRAM
        # while keeping total host memory strictly within
        # decode_attn_tp * (full_gb + swa_gb) and giving every rank identical
        # logical page capacities.
        if (
            attn_tp_group is not None
            and dist.is_initialized()
            and dist.get_world_size(attn_tp_group) > 1
        ):
            bpt_sums = torch.tensor([full_bpt, effective_swa_bpt], dtype=torch.int64)
            dist.all_reduce(bpt_sums, op=dist.ReduceOp.SUM, group=attn_tp_group)
            total_full_bpt = int(bpt_sums[0].item())
            total_swa_bpt = int(bpt_sums[1].item())
            bpt_max = torch.tensor([full_bpt, effective_swa_bpt], dtype=torch.int64)
            dist.all_reduce(bpt_max, op=dist.ReduceOp.MAX, group=attn_tp_group)
            max_full_bpt = int(bpt_max[0].item())
            max_swa_bpt = int(bpt_max[1].item())
            full_tokens = (
                int(full_gb * decode_attn_tp * 1e9 // total_full_bpt)
                if total_full_bpt > 0 and full_gb > 0
                else sys.maxsize
            )
            swa_tokens = (
                int(swa_gb * decode_attn_tp * 1e9 // total_swa_bpt)
                if total_swa_bpt > 0 and swa_gb > 0
                else sys.maxsize
            )
            # Also enforce the per-rank host ceiling (full_gb + swa_gb) on the
            # heaviest rank (e.g. rank 7 owning DRAFT_SWA) so upstream's
            # equal-per-rank host RAM preflight never rejects tight hosts.
            per_rank_budget_bytes = (full_gb + swa_gb) * 1e9
            if full_tokens < sys.maxsize and max_full_bpt > 0:
                full_tokens = min(
                    full_tokens, int(per_rank_budget_bytes // max_full_bpt)
                )
            max_rank_full_bytes = (
                full_tokens * max_full_bpt if full_tokens < sys.maxsize else 0
            )
            if max_swa_bpt > 0 and per_rank_budget_bytes > max_rank_full_bytes:
                swa_cap_tokens = int(
                    (per_rank_budget_bytes - max_rank_full_bytes) // max_swa_bpt
                )
                swa_tokens = min(swa_tokens, swa_cap_tokens)
        else:
            local_full_tokens = (
                int(full_gb * 1e9 // full_bpt)
                if full_bpt > 0 and full_gb > 0
                else sys.maxsize
            )
            local_swa_tokens = (
                int(swa_gb * 1e9 // effective_swa_bpt)
                if effective_swa_bpt > 0 and swa_gb > 0
                else sys.maxsize
            )
            full_tokens, swa_tokens = _sync_opaque_host_tokens(
                local_full_tokens, local_swa_tokens, attn_tp_group
            )
    else:
        ratio = float(memory.hicache_ratio)
        local_full_tokens = int(round(kvcache.full_kv_pool.size * ratio))
        local_swa_tokens = int(round(kvcache.swa_kv_pool.size * ratio))
        full_tokens, swa_tokens = _sync_opaque_host_tokens(
            local_full_tokens, local_swa_tokens, attn_tp_group
        )
    if full_tokens == sys.maxsize:
        full_tokens = max(
            page_size, int(round(kvcache.full_kv_pool.size * memory.hicache_ratio))
        )
    if swa_tokens == sys.maxsize:
        swa_tokens = max(
            page_size, int(round(kvcache.swa_kv_pool.size * memory.hicache_ratio))
        )
    full_tokens = max(page_size, full_tokens)
    swa_tokens = max(page_size, swa_tokens)

    host_cls = tpu_dma_host_kv_pool_cls(memory.hicache_io_backend)
    allocator_type = hybrid_pool_assembler._get_allocator_type()
    full_host_pool = host_cls(
        peer_full_dev,
        host_to_device_ratio=memory.hicache_ratio,
        host_size=0,
        page_size=page_size,
        layout=memory.hicache_mem_layout,
        allocator_type=allocator_type,
        pool_label="full",
        host_tokens=full_tokens,
    )
    swa_host_pool = host_cls(
        peer_swa_dev,
        host_to_device_ratio=memory.hicache_ratio,
        host_size=0,
        page_size=page_size,
        layout=memory.hicache_mem_layout,
        allocator_type=allocator_type,
        pool_label="swa",
        host_tokens=swa_tokens,
    )
    peer_full_mapping = {layer: idx for idx, layer in enumerate(peer_full_layers)}
    peer_swa_mapping = {layer: idx for idx, layer in enumerate(peer_swa_layers)}
    transfer_layer_id_max = stage_end
    allocator = params.token_to_kv_pool_allocator
    entries = [
        hybrid_pool_assembler.build_pool_entry(
            name=PoolName.KV,
            host_pool=full_host_pool,
            device_pool=peer_full_dev,
            layer_mapping=peer_full_mapping,
            transfer_layer_id_max=transfer_layer_id_max,
            is_anchor=True,
        ),
        hybrid_pool_assembler.build_pool_entry(
            name=PoolName.SWA,
            host_pool=swa_host_pool,
            device_pool=peer_swa_dev,
            layer_mapping=peer_swa_mapping,
            transfer_layer_id_max=transfer_layer_id_max,
            host_evict_fn=lambda n: cache.evict_host(n, ComponentType.SWA),
            device_evict_fn=lambda n: hybrid_pool_assembler._evict_swa_for_device_alloc(
                cache, n
            ),
            **hybrid_pool_assembler._swa_allocation_callbacks(
                allocator.swa_attn_allocator
            ),
        ),
    ]
    sidecars: list[SidecarPoolSpec] = []
    if peer_draft_swa_dev is not None:
        # Only Decode ranks mapped to the last paired Prefill PP stage allocate
        # draft_swa_host_pool (e.g. 1 of 8 local ranks for TP8/PP8).
        draft_alloc_ranks = _opaque_draft_allocating_ranks(
            decode_attn_tp=decode_attn_tp,
            peer_attn_tp=peer_attn_tp,
        )
        with host_memory_allocating_ranks_scope(draft_alloc_ranks):
            draft_swa_host_pool = host_cls(
                peer_draft_swa_dev,
                host_to_device_ratio=memory.hicache_ratio,
                host_size=0,
                page_size=page_size,
                layout=memory.hicache_mem_layout,
                allocator_type=allocator_type,
                pool_label="draft_swa",
                host_tokens=swa_host_pool.size,
            )
        draft_mapping = {i: i for i in range(peer_draft_swa_dev.layer_num)}
        entries.append(
            hybrid_pool_assembler.build_pool_entry(
                name=PoolName.DRAFT_SWA,
                host_pool=draft_swa_host_pool,
                device_pool=peer_draft_swa_dev,
                layer_mapping=draft_mapping,
                transfer_layer_id_max=peer_draft_swa_dev.layer_num,
            )
        )
        sidecars.append(
            SidecarPoolSpec(
                pool_name=PoolName.DRAFT_SWA,
                indices_from_pool=PoolName.SWA,
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            )
        )

    host_pool_group = HostPoolGroup(entries)
    cache_controller = _create_cache_controller(
        params=params,
        host_pool_group=host_pool_group,
        transfer_layer_id_max=transfer_layer_id_max,
        **controller_kwargs,
    )
    _register_decode_host_cache(cache, cache_controller)
    _window_host_caches.add(cache)
    _opaque_peer_host_caches.add(cache)
    logger.info(
        "Opaque PP decode DRAM host store (rank=%d -> prefill PP%d [%d:%d), "
        "head_scale=%dx): full=%d pages (%d layers), swa=%d pages (%d layers)%s",
        decode_rank,
        peer_pp_rank,
        stage_start,
        stage_end,
        head_scale,
        full_host_pool.page_num,
        len(peer_full_layers),
        swa_host_pool.page_num,
        len(peer_swa_layers),
        f", draft_swa={peer_draft_swa_dev.layer_num} layers"
        if peer_draft_swa_dev is not None
        else "",
    )
    return hybrid_pool_assembler.StackBuildResult(
        host_pool_group=host_pool_group,
        cache_controller=cache_controller,
        component_host_pools={
            ComponentType.FULL: full_host_pool,
            ComponentType.SWA: swa_host_pool,
        },
        sidecars=sidecars,
        pools_desc=f"Opaque PP{peer_pp_rank} Full + SWA"
        + (" + DRAFT_SWA" if peer_draft_swa_dev is not None else ""),
    )


class _FullOnlySwaStrategy(hybrid_pool_assembler.StackStrategy):
    """Host stack of a full-only decode cache: full-attention KV, plus the last
    SWA window of each path with the KV offload to decode DRAM on.

    ``install()`` registers it ahead of the built-in strategies. It matches only
    while ``_build_kv_cache`` builds a full-only cache, so every other cache keeps
    its upstream stack.
    """

    def matches(self, kvcache: Any, components: set[ComponentType]) -> bool:
        return (
            _is_building_full_only_host_cache
            and isinstance(kvcache, (SWAKVPool, TpuUnifiedSWAKVPool))
            and not isinstance(kvcache, DeepSeekV4TokenToKVPool)
            and components == {ComponentType.FULL, ComponentType.SWA}
        )

    def build(
        self,
        *,
        cache: UnifiedRadixCache,
        kvcache: Any,
        params: Any,
        server_args: Any,
        load_cache_event: Any,
        storage_backend: Optional[str] = None,
        storage_backend_extra_config: Optional[dict] = None,
        prefetch_threshold: int = 256,
        model_name: Optional[str] = None,
        enable_storage_metrics: bool = False,
    ) -> hybrid_pool_assembler.StackBuildResult:
        controller_kwargs = dict(
            load_cache_event=load_cache_event,
            storage_backend=storage_backend,
            storage_backend_extra_config=storage_backend_extra_config,
            prefetch_threshold=prefetch_threshold,
            model_name=model_name,
            enable_storage_metrics=enable_storage_metrics,
        )
        if not keeps_swa_windows_in_host():
            return _build_full_only_host_stack(
                cache=cache, kvcache=kvcache, params=params, **controller_kwargs
            )
        if _uses_opaque_peer_offload():
            return _build_opaque_pp_host_stack(
                cache=cache,
                kvcache=kvcache,
                params=params,
                draft_plan=_building_draft_plan,
                model_config=_building_model_config,
                draft_model_config=_building_draft_model_config,
                **controller_kwargs,
            )
        return _build_full_swa_host_stack(
            cache=cache, kvcache=kvcache, params=params, **controller_kwargs
        )


_FULL_ONLY_SWA_STRATEGY = _FullOnlySwaStrategy()


# ---------------------------------------------------------------------------
# Prefix matching
# ---------------------------------------------------------------------------


def _create_swa_match_validator(
    upstream: Callable, component: SWAComponent, match_device_only: bool = False
) -> Callable:
    """Wraps ``SWAComponent.create_match_validator``: SWA KV does not limit a match,
    except in a window restore."""
    if not uses_full_only_host_cache(component.cache) or _in_window_restore(
        component.cache
    ):
        return upstream(component, match_device_only)
    component_type = component.component_type

    def validator(node) -> bool:
        swa_data = node.component_data[component_type]
        # Decode never reads SWA KV from the tree in this mode, so a missing or
        # partial window does not end the full-attention match.
        has_swa_kv = swa_data.value is not None or (
            swa_data.host_value is not None and not match_device_only
        )
        if has_swa_kv:
            return True
        # Same rule as upstream's per-request SWA ring: a tombstoned window is a
        # valid boundary while the node's full KV is on device or backed up.
        return node.backuped or not node.evicted

    return validator


def _finalize_swa_match_result(
    upstream: Callable, component: SWAComponent, *args, **kwargs
):
    """Wraps ``SWAComponent.finalize_match_result_in_tree_core``: report no SWA
    host hit outside a window restore, which alone loads SWA KV back."""
    result = upstream(component, *args, **kwargs)
    if not uses_window_host_cache(component.cache) or _in_window_restore(
        component.cache
    ):
        return result
    return result._replace(
        window_host_hit_lengths={
            **result.window_host_hit_lengths,
            component.component_type: 0,
        }
    )


def _build_swa_hicache_transfers(
    upstream: Callable,
    component: SWAComponent,
    node: Any,
    phase: CacheTransferPhase,
    **kwargs,
):
    """Wraps ``SWAComponent.build_hicache_transfers``: no SWA load-back outside a
    window restore."""
    if (
        phase == CacheTransferPhase.LOAD_BACK
        and uses_window_host_cache(component.cache)
        and not _in_window_restore(component.cache)
    ):
        return None
    return upstream(component, node, phase, **kwargs)


def _match_prefix_and_lock(
    upstream: Callable, queue: DecodePreallocQueue, req: Any
) -> DecodePrefixMatch:
    """Wraps ``_match_prefix_and_lock``: match only up to the SWA window start,
    delegate pure-HBM decoupled opaque caches to upstream's HBM SWA matcher,
    or return an empty match when a single-tree host cache holds opaque PP-peer
    bytes."""
    if has_separate_opaque_offload_cache(queue.tree_cache):
        return upstream(queue, req)
    if uses_opaque_peer_host_cache(queue.tree_cache):
        # Opaque PP-peer host pools store another pipeline stage's bytes; never
        # match or H2D-restore them into Decode's own TP-sharded HBM.
        result = match_kv_cache(
            req,
            queue.tree_cache,
            req.origin_input_ids[:0],
            cow_mamba=False,
        )
        req.lock = queue.tree_cache.lock(result.last_device_node)
        return queue._build_decode_prefix_match(req, result)
    if not uses_full_only_host_cache(queue.tree_cache):
        return upstream(queue, req)
    assert queue._uses_swa_tail_prealloc(), "full-only caches need SWA tail prealloc"
    fill_len = pre_alloc_fill_len(req)
    swa_window_start = fill_len - max(
        queue._window_tails(fill_len).values(), default=fill_len
    )
    # Device and host hits stop at the window start. Prefill sends the window,
    # so decode reserves and restores only the prefix before it.
    match_end = swa_window_start + _bigram_boundary(queue.tree_cache)
    result = match_kv_cache(
        req,
        queue.tree_cache,
        req.origin_input_ids[:match_end],
        cow_mamba=False,
    )
    req.lock = queue.tree_cache.lock(result.last_device_node)
    return queue._build_decode_prefix_match(req, result)


# ---------------------------------------------------------------------------
# Host SWA windows
# ---------------------------------------------------------------------------


def _collect_unbacked_swa_nodes(
    upstream: Callable, component: SWAComponent, node: Any
) -> list:
    """Wraps ``SWAComponent._collect_unbacked_swa_nodes``: back up SWA KV only
    in the last window of a path.

    A node is in it when it is a leaf, or when live SWA KV leads from it down
    to a leaf in fewer than a window of tokens. Any other node's window is
    stale, so eviction tombstones it without a copy.
    """
    if not _keeps_only_path_end_windows(component):
        return upstream(component, node)
    window = component.sliding_window_size
    tail = _live_swa_tail_to_leaf(
        node, component_type=component.component_type, window=window
    )
    if tail is None:
        return []
    return _unbacked_swa_nodes_within(
        node,
        component_type=component.component_type,
        root=component.tree_core.root_node,
        num_tokens=window - tail,
    )


def _keeps_only_path_end_windows(component: SWAComponent) -> bool:
    """Whether ``component``'s cache backs up SWA KV only in the last window
    of each path: a decode with host windows, whose host SWA pool is a real
    tier (not a buffer-only one). A prefill keeps upstream's rule, the window
    of every evicted node: a request that forks from a shared prefix resumes
    at the fork only with the window that ends there."""
    tree_core = component.tree_core
    return (
        uses_window_host_cache(component.cache)
        and tree_core.has_swa_host_pool
        and not tree_core.is_host_memory_buffer_only
    )


def _live_swa_tail_to_leaf(
    node: Any, *, component_type: ComponentType, window: int
) -> Optional[int]:
    """Fewest tokens below ``node`` on a live-SWA path to a leaf, or None when
    every such path is a window or longer."""
    best: Optional[int] = None
    stack = [(node, 0)]
    while stack:
        cur, below = stack.pop()
        if not cur.children:
            best = below if best is None else min(best, below)
            continue
        for child in cur.children.values():
            child_below = below + len(child.key)
            if (
                child.component_data[component_type].value is not None
                and child_below < window
            ):
                stack.append((child, child_below))
    return best


def _unbacked_swa_nodes_within(
    node: Any, *, component_type: ComponentType, root: Any, num_tokens: int
) -> list:
    """Device-only SWA nodes in the ``num_tokens`` ending at ``node``, deepest
    first. Same walk as upstream's window collection, with a shorter span."""
    covered = 0
    unbacked = []
    cur = node
    while cur is not root and covered < num_tokens:
        if cur.write_through_pending_id is not None:
            break
        data = cur.component_data[component_type]
        value = data.value if data.value is not None else data.host_value
        if value is None:
            break
        covered += len(value)
        if data.value is not None and data.host_value is None:
            unbacked.append(cur)
        cur = cur.parent
    return unbacked


# ---------------------------------------------------------------------------
# Allocation and restore
# ---------------------------------------------------------------------------


def _commit_hicache_local_restore_to_req(
    upstream: Callable, queue: DecodeHiCacheTransferMixin, decode_req: DecodeRequest
) -> None:
    """Wraps ``_commit_hicache_local_restore_to_req``: also drop the SWA lock.

    The SWA window comes from prefill, so the request releases the SWA part of the
    restored lock, as it does after admission.
    """
    prefix_match = decode_req.prefix_match
    needs_restore = prefix_match is not None and prefix_match.needs_local_restore
    upstream(queue, decode_req)
    if not (uses_full_only_host_cache(queue.tree_cache) and needs_restore):
        return
    queue.tree_cache.release_swa(decode_req.req.lock)


def _gate_decode_restores(cache: Any) -> None:
    """Register a TPU DMA PD decode prefix cache for the restore hold."""
    disagg = get_disagg()
    if (
        disagg.disaggregation_mode == "decode"
        and disagg.disaggregation_decode_enable_radix_cache
        and isinstance(cache, UnifiedRadixCache)
        and isinstance(cache.cache_controller, TpuDMAHybridCacheController)
    ):
        _restore_gated_caches.add(cache)
        _load_device_pages[cache.cache_controller] = {}


def _controller_load(
    upstream: Callable,
    controller: TpuDMAHybridCacheController,
    host_indices: torch.Tensor,
    priority: Optional[int] = None,
    node_id: int = -1,
    extra_pools: Optional[list] = None,
) -> Optional[torch.Tensor]:
    """Wraps the hybrid controller's ``load``: remember which device pages it fills."""
    device_indices = upstream(
        controller,
        host_indices=host_indices,
        priority=priority,
        node_id=node_id,
        extra_pools=extra_pools,
    )
    loads = _load_device_pages.get(controller)
    # An auxiliary-only restore (e.g. Mamba state) fills no KV pages.
    if loads is not None and device_indices is not None and device_indices.numel():
        loads[node_id] = _page_ids(device_indices, controller.page_size)
    return device_indices


def _page_ids(kv_indices: torch.Tensor, page_size: int) -> torch.Tensor:
    # Tree values and load allocations are whole pages, so every page_size-th
    # token index names one page.
    return kv_indices[::page_size].to(torch.int64) // page_size


def _inflight_page_mask(cache: UnifiedRadixCache) -> Optional[torch.Tensor]:
    """Bool mask over device page ids a RAM restore is still filling, or None."""
    loads = _load_device_pages.get(cache.cache_controller)
    if not loads:
        return None
    # loading_check pops an anchor only after its DMA has landed.
    for node_id in [n for n in loads if n not in cache.ongoing_load_back]:
        del loads[node_id]
    if not loads:
        return None
    pages = torch.cat(tuple(loads.values()))
    # Built once per tick, so each queued request costs one lookup instead of
    # an isin against every loading page.
    mask = torch.zeros(int(pages.max()) + 1, dtype=torch.bool, device=pages.device)
    mask[pages] = True
    return mask


def _reads_any_page(
    decode_req: DecodeRequest, inflight_mask: torch.Tensor, page_size: int
) -> bool:
    """Whether the request's cached prefix uses a page in ``inflight_mask``."""
    prefix_parts = [decode_req.prefix_match.prefix_indices]
    if decode_req.hicache_restored_kv_indices is not None:
        prefix_parts.append(decode_req.hicache_restored_kv_indices)
    prefix_pages = torch.cat([_page_ids(part, page_size) for part in prefix_parts])
    # Pages past the end of the mask are not loading.
    prefix_pages = prefix_pages[prefix_pages < inflight_mask.numel()]
    return bool(inflight_mask[prefix_pages].any())


def _process_hicache_local_restores(
    upstream: Callable, queue: DecodeHiCacheTransferMixin, decode_reqs: list
) -> None:
    """Wraps ``_process_hicache_local_restores``: wait for restores into reused pages.

    A restore puts its pages in the cache before the copy lands. A request that
    reuses them looks ready to upstream, so it is held until the restore is acked.
    """
    if has_separate_opaque_offload_cache(queue.tree_cache):
        return None
    upstream(queue, decode_reqs)
    if queue.tree_cache not in _restore_gated_caches:
        return
    inflight_mask = _inflight_page_mask(queue.tree_cache)
    if inflight_mask is None:
        return
    page_size = queue.tree_cache.page_size
    for decode_req in decode_reqs:
        if (
            decode_req.hicache_restore_status == HiCacheRestoreResult.READY
            and decode_req.prefix_match is not None
            and _reads_any_page(decode_req, inflight_mask, page_size)
        ):
            decode_req.hicache_restore_status = HiCacheRestoreResult.PENDING


# ---------------------------------------------------------------------------
# Installation
# ---------------------------------------------------------------------------


def _check_hicache_events(upstream: Callable, cache: UnifiedRadixCache) -> None:
    """Wraps ``UnifiedRadixCache.check_hicache_events``: no-op on Decode's
    pure-HBM primary cache when paired with a decoupled opaque PP-peer host
    backing store (which performs no D2H/H2D DMA and is driven by the offload
    extension)."""
    if has_separate_opaque_offload_cache(cache):
        return None
    return upstream(cache)


def _patch_targets() -> tuple[tuple[Any, str, Callable], ...]:
    """The upstream functions this module wraps, as (owner, name, wrapper).

    Callers look these functions up on their module at call time, so replacing
    the module attribute reaches all of them.
    """
    return (
        # Upstream rejects decode SWA radix + HiCache at startup. Build the
        # full-only RAM cache instead.
        (kv_cache_builder, "build_kv_cache", _build_kv_cache),
        # That build passes the HiCache flag as False to get past the check,
        # so turn HiCache back on when the tree cache is created.
        (kv_cache_builder, "create_tree_cache", _create_tree_cache),
        # Decode never reads SWA KV from its cache, so missing SWA KV must not
        # end a match of full-attention KV.
        (SWAComponent, "create_match_validator", _create_swa_match_validator),
        # A request's own restore loads only full KV: no SWA host hit and no
        # SWA load-back outside a window restore.
        (
            SWAComponent,
            "finalize_match_result_in_tree_core",
            _finalize_swa_match_result,
        ),
        (SWAComponent, "build_hicache_transfers", _build_swa_hicache_transfers),
        # A decode with host windows keeps only the last SWA window of each path.
        (
            SWAComponent,
            "_collect_unbacked_swa_nodes",
            _collect_unbacked_swa_nodes,
        ),
        # Stop decode cache hits where the SWA window starts, so prefill always
        # sends the window.
        (DecodePreallocQueue, "_match_prefix_and_lock", _match_prefix_and_lock),
        # When the restore commits, also drop the SWA part of the request's
        # lock, since the SWA window comes from prefill.
        (
            DecodeHiCacheTransferMixin,
            "_commit_hicache_local_restore_to_req",
            _commit_hicache_local_restore_to_req,
        ),
        # Hold a request that reuses pages of an unfinished restore. Upstream
        # lets it decode before the copy lands.
        (
            DecodeHiCacheTransferMixin,
            "_process_hicache_local_restores",
            _process_hicache_local_restores,
        ),
        # Record the device pages each restore fills, for the hold above.
        (TpuDMAHybridCacheController, "load", _controller_load),
        # Decode's pure-HBM primary cache paired with a decoupled opaque host
        # backing store has no local HiCache DMA controller to poll.
        (UnifiedRadixCache, "check_hicache_events", _check_hicache_events),
    )


def _wrap(owner: Any, name: str, impl: Callable) -> None:
    """Replace ``owner.name`` with ``impl(upstream, *args, **kwargs)``."""
    upstream = getattr(owner, name)

    @functools.wraps(upstream)
    def wrapper(*args, **kwargs):
        return impl(upstream, *args, **kwargs)

    setattr(owner, name, wrapper)


def install() -> None:
    """Install every wrapper and the host stack strategy, once per process."""
    global _is_installed
    if _is_installed:
        return
    _is_installed = True
    for owner, name, impl in _patch_targets():
        _wrap(owner, name, impl)
    # Builds a RAM pool for full-attention KV only, with no SWA pool.
    register_sizeable_pool(TpuUnifiedSWAKVPool)
    hybrid_pool_assembler.register_stack_strategy(_FULL_ONLY_SWA_STRATEGY)
