"""Refuse settings the KV offload to decode DRAM does not support.

The offload moves full-attention KV (and a hybrid sliding-window model's last
window) between the two roles' HiCache host pools, rank to rank. Anything it
cannot move or agree on is refused here with the setting to change, at engine
start on either role, before the transfer manager is built. The registered
transport handles per-request checks between peers.

Speculative decoding: with raiden the offload moves one kind of draft KV, the
window of a windowed draft (every draft layer a sliding-window layer, its pool
in the sliding-window sub-pool of its runner's hybrid pool, or on the target's
SWA ids), which HiCache keeps in a DRAFT_SWA sidecar host pool at the SWA host
pool's indices; it travels with each window, for the same page ids. Every
other draft cache is refused: a full-attention DRAFT sidecar, a fused or
packed draft, a draft without a HiCache copy (a recalled prefix would bring no
draft KV), and the PD draft hidden pool, which is in no host pool.
``draft_plan_problem`` is the part of that verdict the draft plan decides,
shared with the decode's cache build (pd_decode_swa_hicache.py);
``_draft_sidecar_problem`` checks the sidecar the cache actually registered.
"""

from __future__ import annotations

import inspect
from typing import Any, List, NamedTuple, Optional

from sglang_tpu.disaggregation import (
    TPU_DISAGG_TRANSFER_BACKEND,
    is_tpu_sync_transfer_backend,
)
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.tpu_dma_hicache import (
    TPU_HICACHE_IO_BACKEND,
    canonical_tpu_dma_hicache_backend,
)

_SWITCH = tpu_envs.SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM
_PD_DRAFT_PREFILL = tpu_envs.SGLANG_TPU_PD_DECODE_DRAFT_PREFILL


class HostTransport(NamedTuple):
    """Startup requirements of a P/D backend that transfers host-cache pages."""

    io_backend: str
    decode_host_receive_threshold: float | None = None
    shared_target_algorithms: tuple[str, ...] = ()


_host_transports = {TPU_DISAGG_TRANSFER_BACKEND: HostTransport(TPU_HICACHE_IO_BACKEND)}


def register_host_transport(name: str, transport: HostTransport) -> None:
    """Register a P/D backend that supplies the decode DRAM channel."""
    if _host_transports.setdefault(name, transport) != transport:
        raise ValueError(f"conflicting decode DRAM transport registration for {name}")


def supports_host_speculation(backend: str, io_backend: str, algorithm: str) -> bool:
    canonical = (
        TPU_DISAGG_TRANSFER_BACKEND
        if is_tpu_sync_transfer_backend(backend)
        else backend
    )
    transport = _host_transports.get(canonical)
    return (
        transport is not None
        and canonical_tpu_dma_hicache_backend(io_backend)
        == canonical_tpu_dma_hicache_backend(transport.io_backend)
        and algorithm in transport.shared_target_algorithms
    )


class UnsupportedDramOffloadConfig(ValueError):
    """The switch is on with a setting the offload does not support."""


def _pool_facts(pool: Any) -> str:
    """What a refusal says about a draft device pool: its class and every
    attribute the verdict reads, so a wrong refusal is debugged from the log."""
    follows = getattr(pool, "follows_target_swa_ids", None)
    full_indices = getattr(pool, "swa_uses_full_indices", None)
    try:
        sub_pools = ", ".join(
            f"{getattr(sub_pool.name, 'value', sub_pool.name)}:"
            f"{len(sub_pool.layer_ids)} layers"
            for sub_pool in pool.layer_router.sub_pools()
        )
    except Exception as error:  # noqa: BLE001 - a diagnostic must not raise
        sub_pools = f"unreadable ({type(error).__name__})"
    return (
        f"{type(pool).__name__}(follows_target_swa_ids={follows}; "
        f"layer_router sub-pools [{sub_pools}]; "
        f"swa_uses_full_indices={full_indices})"
    )


def _plan_facts(plan: Any, worker: Any) -> str:
    mode = None if plan is None else plan.mode
    pools = () if plan is None else tuple(getattr(plan, "device_pools", ()))
    return (
        f" [draft worker {'none' if worker is None else type(worker).__name__}; "
        f"HiCache draft plan mode {getattr(mode, 'value', mode)}; device pools: "
        + (", ".join(_pool_facts(pool) for pool in pools) or "none")
        + "]"
    )


def _window_sidecar_pool_problem(pool: Any) -> Optional[str]:
    """Why the KV of draft device pool ``pool`` does not all move with a
    branch; None when HiCache keeps all of it in the DRAFT_SWA sidecar.

    The first part is the predicate by which core picks the sidecar of a
    sidecar plan's pool (hybrid_pool_assembler.build_hicache_draft_sidecars):
    DRAFT_SWA for a pool with a sliding-window sub-pool, a DeepSeek-V4 pool or
    a pool on the target's SWA ids, else the full-attention DRAFT sidecar.
    test_decode_dram_offload_validate.py pins the two against each other.
    On TPU the windowed DFlash draft is a hybrid-SWA model whose runner gets
    an SWAKVPool with every layer in its ``swa`` sub-pool;
    ``follows_target_swa_ids`` is set on ROCm only (pool_configurator
    .dflash_draft_kv_follows_target_swa) and is one of three ways in."""
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
    from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind

    if isinstance(pool, DeepSeekV4TokenToKVPool):
        return (
            "a DeepSeek-V4 draft pool keeps its window in paged host rows "
            "the offload does not address"
        )
    if getattr(pool, "follows_target_swa_ids", False):
        # The whole pool is the window component.
        return None
    router = getattr(pool, "layer_router", None)
    if router is None or router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is None:
        return (
            "the draft pool has no sliding-window sub-pool and is not on the "
            "target's SWA ids, so HiCache registers it as a full-attention "
            "DRAFT sidecar, which does not move with a branch"
        )
    # build_swa_draft_pools backs up the pool's sliding-window sub-pool only.
    if router.routes_to(IdSpaceKind.FULL):
        return (
            "the draft pool also has full-attention layers, whose KV is in "
            "no HiCache sidecar and does not move with a branch"
        )
    return None


def draft_plan_problem(plan: Any, worker: Any = None) -> Optional[str]:
    """Why the raiden offload cannot move the KV of a speculative draft with
    HiCache draft plan ``plan`` (None: no plan); None for the one plan it can:
    a sidecar plan whose one device pool HiCache backs up, whole, as the
    DRAFT_SWA sidecar (_window_sidecar_pool_problem), without the PD draft
    hidden pool. Whether the cache registered that sidecar, addressed as the
    workers address it, is checked on the built cache
    (_draft_sidecar_problem), which is the ground truth for what moves. A
    refusal ends with the facts it was decided on; ``worker`` (the engine's
    draft worker, when known) is named there."""
    from sglang.srt.speculative.base_spec_worker import HiCacheDraftMode

    reason = None
    mode = None if plan is None else plan.mode
    pools = () if plan is None else tuple(getattr(plan, "device_pools", ()))
    if _PD_DRAFT_PREFILL.get():
        reason = (
            "speculative decoding with the PD draft hidden pool "
            f"({_PD_DRAFT_PREFILL.name}) is not supported: the hidden rows "
            "are in no HiCache host pool and do not move with a branch"
        )
    elif mode != HiCacheDraftMode.SIDECAR:
        reason = (
            "speculative decoding is supported only with a windowed draft "
            "whose KV is a HiCache DRAFT_SWA sidecar; this draft's HiCache "
            f"plan is {'missing' if mode is None else getattr(mode, 'value', mode)} "
            "(a fused or packed draft, and a draft without a HiCache copy, "
            "do not move with a branch)"
        )
    elif len(pools) != 1:
        reason = (
            "speculative decoding is supported only with a windowed draft "
            "whose KV is a HiCache DRAFT_SWA sidecar; this draft's sidecar "
            f"plan has {len(pools)} device pools, and HiCache registers the "
            "sidecar of exactly one"
        )
    else:
        pool_problem = _window_sidecar_pool_problem(pools[0])
        if pool_problem is not None:
            reason = (
                "speculative decoding is supported only with a windowed "
                "draft (every draft layer a sliding-window layer) whose KV "
                f"is a HiCache DRAFT_SWA sidecar: {pool_problem}"
            )
    return None if reason is None else reason + _plan_facts(plan, worker)


def offload_draft_plan_problem(
    *, disagg: Any, io_backend: str, algorithm: str, plan: Any
) -> Optional[str]:
    """Why a cache built with draft plan ``plan`` cannot be used with the
    offload; None when it can. The verdict of the decode's cache build,
    before the cache exists: the same as ``_problems`` reaches on either role
    for the plan. ``disagg`` is the disaggregation context, whose transfer
    backend is read only where the verdict depends on it."""
    from sglang.srt.speculative.base_spec_worker import HiCacheDraftMode

    shared_target_only = "this transport moves shared target KV only"
    if plan.mode == HiCacheDraftMode.NONE:
        backend = disagg.disaggregation_transfer_backend
        if supports_host_speculation(backend, io_backend, algorithm):
            return None
        return draft_plan_problem(plan) if is_tpu_sync_transfer_backend(backend) else shared_target_only
    problem = draft_plan_problem(plan)
    if problem is None and not is_tpu_sync_transfer_backend(
        disagg.disaggregation_transfer_backend
    ):
        return shared_target_only
    return problem


def _draft_sidecar_problem(tree_cache: Any) -> Optional[str]:
    """Why the HiCache sidecars this engine's cache registered cannot move
    with a branch; None when the only one is DRAFT_SWA, read and written at
    the SWA host pool's page ids, on a pool with host-to-host reads. The
    workers address the sidecar by the window's host page ids, so anything
    else (another sidecar, another index source, translated page ids, another
    page size, fewer pages) is refused rather than moved wrongly."""
    from sglang.srt.mem_cache.hicache_storage import PoolName

    prefix = "speculative decoding: "
    specs = list(tree_cache.sidecar_pool_specs)
    names = sorted(str(spec.pool_name) for spec in specs)
    if names != [PoolName.DRAFT_SWA.value]:
        return (
            prefix + "the offload moves the draft's KV only as the single "
            "HiCache sidecar draft_swa; this engine's cache registered "
            + (", ".join(names) if names else "no sidecar")
        )
    if str(specs[0].indices_from_pool) != PoolName.SWA.value:
        return (
            prefix + "the draft_swa sidecar takes its indices from "
            f"{specs[0].indices_from_pool}, not from the SWA host pool"
        )
    group = tree_cache.cache_controller.mem_pool_host
    sidecar = group.get_pool(PoolName.DRAFT_SWA)
    swa = group.get_pool(PoolName.SWA)
    if getattr(sidecar, "_host_page_translator", None) is not None:
        return (
            prefix + "the draft_swa sidecar translates host page ids (a "
            "unified KV pool), so it is not addressed by the SWA host pages"
        )
    if sidecar.page_size != swa.page_size or sidecar.page_num < swa.page_num:
        return (
            prefix + "the draft_swa sidecar host pool "
            f"({sidecar.page_num} pages of {sidecar.page_size} tokens) does "
            f"not cover the SWA host pool ({swa.page_num} pages of "
            f"{swa.page_size} tokens) page for page"
        )
    transfer = getattr(sidecar, "transfer", None)
    if not callable(getattr(transfer, "register_read", None)) or not callable(
        getattr(transfer, "start_read", None)
    ):
        return prefix + "the draft_swa sidecar host pool has no host-to-host reads"
    return None


def _speculation_problem(
    *,
    scheduler: Any,
    backend: str,
    io_backend: str,
    check_raiden: bool,
    python_tree: bool,
) -> Optional[str]:
    """Why this engine's speculative decoding setting is refused; None
    without speculative decoding and for the supported settings."""
    from sglang.srt.speculative.base_spec_worker import HiCacheDraftMode

    algorithm = scheduler.spec_algorithm
    if algorithm.is_none():
        return None
    if not check_raiden:
        if (
            supports_host_speculation(backend, io_backend, algorithm.name)
            and algorithm.supports_pd_decode_swa_hicache()
            and scheduler.draft_worker is not None
            and scheduler.draft_worker.hicache_draft_plan.mode
            == HiCacheDraftMode.NONE
        ):
            return None
        return (
            "speculative decoding requires supported shared target KV "
            "without draft sidecars"
        )
    worker = scheduler.draft_worker
    problem = draft_plan_problem(
        None if worker is None else worker.hicache_draft_plan, worker
    )
    # Read the registered sidecars off the Python tree only; another tree is
    # refused on its own.
    if problem is None and python_tree:
        problem = _draft_sidecar_problem(scheduler.tree_cache)
    return problem


def _missing_tpu_sync_host_api() -> List[str]:
    """Host-to-host read parameters the installed tpu-sync lacks."""
    from tpu_sync.api.torch import kv_cache_manager

    manager = kv_cache_manager.KVCacheManager
    register = inspect.signature(manager.register_read).parameters
    start = inspect.signature(manager.start_read).parameters
    return [
        name
        for name, parameters, parameter in (
            ("register_read(source=)", register, "source"),
            ("start_read(destination=)", start, "destination"),
        )
        if parameter not in parameters
    ]


def _problems(*, role: str, scheduler: Any) -> List[str]:
    from sglang.srt.configs.hybrid_arch import mambaish_config
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.runtime_context import (
        get_device,
        get_disagg,
        get_memory,
        get_parallel,
    )

    memory = get_memory()
    server_args = scheduler.server_args
    model_config = scheduler.model_config
    tree_cache = scheduler.tree_cache
    python_tree = isinstance(tree_cache, UnifiedRadixCache) and isinstance(
        tree_cache.tree_core, UnifiedTreeCore
    )
    # The pool configurator picks the hybrid pools by these predicates
    # (mem_cache/kv_cache_configurator.py), so they name exactly the engines
    # whose transfer manager would hold sliding-window or recurrent-state
    # tensors besides the full-attention KV.
    hybrid_swa = model_config.is_hybrid_swa
    raw_backend = getattr(get_disagg(), "disaggregation_transfer_backend", None)
    if raw_backend is None:
        raw_backend = server_args.disaggregation_transfer_backend
    backend = (
        TPU_DISAGG_TRANSFER_BACKEND
        if is_tpu_sync_transfer_backend(raw_backend)
        else raw_backend
    )
    # An unknown backend is rejected below. Keep the full set of built-in
    # diagnostics for that configuration, including the tpu-sync API probe.
    transport = _host_transports.get(
        backend, _host_transports[TPU_DISAGG_TRANSFER_BACKEND]
    )
    check_raiden = (
        backend == TPU_DISAGG_TRANSFER_BACKEND or backend not in _host_transports
    )
    speculation_problem = _speculation_problem(
        scheduler=scheduler,
        backend=backend,
        io_backend=memory.hicache_io_backend,
        check_raiden=check_raiden,
        python_tree=python_tree,
    )
    requirements = [
        (
            backend in _host_transports,
            "--disaggregation-transfer-backend must be "
            + " or ".join(_host_transports),
        ),
        (
            not server_args.disable_radix_cache,
            "the radix cache must stay on (--disable-radix-cache is set)",
        ),
        (
            # It lets a request leave bootstrap before its recall is settled.
            get_disagg().optimistic_prefill_attempts == 0,
            "optimistic prefill is not supported (--optimistic-prefill-attempts, "
            "which --disaggregation-decode-allocation-policy prefill_complete sets)",
        ),
        (
            # A sleeping engine steps on requests only: it would not see its
            # peer's pushes or settle its own.
            not get_device().sleep_on_idle,
            "--sleep-on-idle is not supported",
        ),
        (
            role != "decode" or get_disagg().disaggregation_decode_enable_radix_cache,
            "the decode needs --disaggregation-decode-enable-radix-cache",
        ),
        (
            server_args.enable_hierarchical_cache,
            "--enable-hierarchical-cache is required on both roles",
        ),
        (
            canonical_tpu_dma_hicache_backend(memory.hicache_io_backend)
            == canonical_tpu_dma_hicache_backend(transport.io_backend),
            f"--hicache-io-backend must be {transport.io_backend}",
        ),
        (
            memory.hicache_storage_backend is None,
            "--hicache-storage-backend (an L3 tier) is not supported",
        ),
        (
            not memory.enable_unified_memory,
            "the unified KV pool (--enable-unified-memory) is not supported",
        ),
        (
            python_tree,
            "the Python unified radix tree is required (the Rust tree core is not supported)",
        ),
        (
            server_args.pp_size == 1,
            f"pipeline parallelism is not supported (--pp-size {server_args.pp_size})",
        ),
        (
            # A decode opts in to consume from a pipeline prefill with the env.
            not check_raiden
            or role != "decode"
            or not tpu_envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.get(),
            "the Raiden pipeline transfer is not supported "
            f"({tpu_envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.name} is set)",
        ),
        (
            server_args.dp_size == 1 and server_args.attn_dp_size == 1,
            "data parallelism is not supported",
        ),
        (
            get_parallel().attn_cp_size == 1,
            "context parallelism is not supported",
        ),
        # No speculative decoding, or the one draft cache the offload moves
        # (module docstring); the reason names what this engine has instead.
        (speculation_problem is None, speculation_problem),
        (
            mambaish_config(model_config) is None,
            "models with recurrent state (GDN/Mamba) are not supported",
        ),
        (
            # Their compressor state rings travel with neither page set.
            not model_config.is_hybrid_swa_compress,
            "hybrid sliding-window models with compressed window state are "
            "not supported",
        ),
        (
            not hybrid_swa or int(server_args.page_size) > 1,
            "a hybrid sliding-window model needs --page-size > 1",
        ),
        (
            not hybrid_swa or not python_tree or tree_cache.tree_core.has_swa_host_pool,
            "a hybrid sliding-window model needs a host tier of SWA windows, "
            "which this cache was built without",
        ),
    ]
    problems = [reason for ok, reason in requirements if not ok]
    threshold = transport.decode_host_receive_threshold
    if (
        threshold is not None
        and get_disagg().disaggregation_decode_host_receive_threshold != threshold
    ):
        problems.append(
            f"{backend} RAM offload requires --disaggregation-decode-host-receive-threshold {threshold}"
        )
    missing = _missing_tpu_sync_host_api() if check_raiden else []
    if missing:
        problems.append(
            "the installed tpu-sync has no host-to-host read API (missing "
            + ", ".join(missing)
            + ")"
        )
    return problems


def validate_engine_args(*, role: str, scheduler: Any) -> None:
    """Raise UnsupportedDramOffloadConfig for a setting the offload does not
    support. ``role`` is "prefill" or "decode". Called before the transfer
    manager is built: a refusal then leaves no transport thread behind, and
    the engine exits at once (a pipeline transfer started before the check
    held the engine's log pipe for minutes after the refusal)."""
    problems = _problems(role=role, scheduler=scheduler)
    if problems:
        raise UnsupportedDramOffloadConfig(
            f"{_SWITCH.name}=1 is not supported on this {role} engine: "
            + "; ".join(problems)
            + f" (change the setting or unset {_SWITCH.name})"
        )
