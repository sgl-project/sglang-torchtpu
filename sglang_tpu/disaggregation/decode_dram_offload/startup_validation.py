"""Refuse settings the KV offload to decode DRAM does not support.

The offload moves full-attention KV (and a hybrid sliding-window model's last
window) between the two roles' HiCache host pools, rank to rank. Anything it
cannot move or agree on is refused here with the setting to change, at engine
start on either role, before the transfer manager is built. The registered
transport handles per-request checks between peers.
"""

from __future__ import annotations

import inspect
from typing import Any, List, NamedTuple

from sglang_tpu.disaggregation import (
    TPU_DISAGG_TRANSFER_BACKEND,
    is_tpu_sync_transfer_backend,
)
from sglang_tpu.disaggregation.raiden.dram_offload_channel import (
    decode_dram_offload_peer_pp_size,
)
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.tpu_dma_hicache import (
    TPU_HICACHE_IO_BACKEND,
    canonical_tpu_dma_hicache_backend,
)

_SWITCH = tpu_envs.SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM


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


def _spec_allowed_on_raiden(
    *, scheduler: Any, tree_cache: Any, hybrid_swa: bool
) -> bool:
    """Whether speculative decoding is supported over Raiden DRAM offload.

    Supported when either:
    - No draft sidecar exists on this rank (e.g. non-last PP stages), or
    - An all-SWA windowed draft sidecar (``PoolName.DRAFT_SWA`` sharing SWA page
      ids, with no full-attention ``PoolName.DRAFT`` sidecar) is used on a
      hybrid sliding-window model (such as Muse Spark DFlash2).
    """
    from sglang.srt.mem_cache.hicache_storage import PoolName
    from sglang.srt.speculative.base_spec_worker import HiCacheDraftMode

    spec_algo = scheduler.spec_algorithm
    if spec_algo.is_none():
        return True
    supports_swa = getattr(spec_algo, "supports_pd_decode_swa_hicache", None)
    if not (callable(supports_swa) and supports_swa()):
        return False
    draft_worker = getattr(scheduler, "draft_worker", None)
    if draft_worker is None:
        try:
            from sglang.srt.runtime_context import get_parallel

            parallel = get_parallel()
            pp_size = int(parallel.pp_size)
            pp_rank = int(parallel.pp_rank)
        except Exception:  # noqa: BLE001 - unit tests without runtime context
            pp_size = int(getattr(scheduler, "pp_size", 1) or 1)
            pp_rank = int(getattr(scheduler, "pp_rank", 0) or 0)
        return pp_size > 1 and pp_rank != pp_size - 1
    mode = draft_worker.hicache_draft_plan.mode
    if mode == HiCacheDraftMode.NONE:
        return True
    if mode != HiCacheDraftMode.SIDECAR or not hybrid_swa:
        return False
    host_group = getattr(tree_cache, "host_pool_group", None)
    if host_group is not None:
        entry_map = getattr(host_group, "entry_map", None)
        if entry_map is not None:
            has_full_draft = PoolName.DRAFT in entry_map
        else:
            try:
                has_full_draft = host_group.get_pool(PoolName.DRAFT) is not None
            except KeyError:
                has_full_draft = False
        if has_full_draft:
            return False
    return True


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
    from sglang.srt.speculative.base_spec_worker import HiCacheDraftMode
    from sglang_tpu.pd_decode_swa_hicache import opaque_offload_cache_of

    memory = get_memory()
    server_args = scheduler.server_args
    model_config = scheduler.model_config
    tree_cache = scheduler.tree_cache
    offload_cache = opaque_offload_cache_of(tree_cache)
    python_tree = (
        isinstance(tree_cache, UnifiedRadixCache)
        and isinstance(tree_cache.tree_core, UnifiedTreeCore)
        and isinstance(offload_cache, UnifiedRadixCache)
        and isinstance(offload_cache.tree_core, UnifiedTreeCore)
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
            role == "prefill" or server_args.pp_size == 1,
            f"pipeline parallelism is not supported on decode (--pp-size {server_args.pp_size})",
        ),
        (
            # Opaque PP decode backing stores (pd_decode_swa_hicache.py) are
            # currently implemented for hybrid SWA models only; reject
            # non-hybrid PP offload so TP-sharded decode host pools cannot be
            # paired with PP-stage prefill host pools.
            not (
                (role == "prefill" and int(getattr(server_args, "pp_size", 1) or 1) > 1)
                or (role == "decode" and decode_dram_offload_peer_pp_size() > 1)
            )
            or bool(getattr(model_config, "is_hybrid_swa", False)),
            "PP decode DRAM offload currently requires a hybrid SWA model "
            "(is_hybrid_swa=True)",
        ),
        (
            # Pipeline decode pairs each attention-TP rank 1-to-1 with a
            # prefill (pp_rank, attn_tp_rank) worker, so decode needs
            # peer_pp_size > 1 (opaque PP backing store) dividing tp_size evenly.
            not check_raiden
            or role != "decode"
            or not tpu_envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.get()
            or (
                decode_dram_offload_peer_pp_size() > 1
                and int(getattr(server_args, "tp_size", 1) or 1)
                >= decode_dram_offload_peer_pp_size()
                and int(getattr(server_args, "tp_size", 1) or 1)
                % decode_dram_offload_peer_pp_size()
                == 0
            ),
            f"{tpu_envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.name}=1 on decode "
            f"requires peer_pp_size > 1 dividing --tp-size "
            f"({getattr(server_args, 'tp_size', 1)}) evenly "
            f"(got peer_pp_size={decode_dram_offload_peer_pp_size()})",
        ),
        (
            # Opaque PP-peer host pools store another pipeline stage's bytes
            # and cannot stage Decode's own TP-sharded KV via host receive.
            role != "decode"
            or decode_dram_offload_peer_pp_size() <= 1
            or float(
                getattr(
                    get_disagg(), "disaggregation_decode_host_receive_threshold", 1.0
                )
            )
            >= 1.0,
            "opaque PP decode DRAM offload requires "
            "--disaggregation-decode-host-receive-threshold >= 1.0",
        ),
        (
            server_args.dp_size == 1 and server_args.attn_dp_size == 1,
            "data parallelism is not supported",
        ),
        (
            get_parallel().attn_cp_size == 1,
            "context parallelism is not supported",
        ),
        (
            scheduler.spec_algorithm.is_none()
            or (
                check_raiden
                and _spec_allowed_on_raiden(
                    scheduler=scheduler,
                    tree_cache=offload_cache,
                    hybrid_swa=hybrid_swa,
                )
            )
            or (
                not check_raiden
                and supports_host_speculation(
                    backend, memory.hicache_io_backend, scheduler.spec_algorithm.name
                )
                and scheduler.spec_algorithm.supports_pd_decode_swa_hicache()
                and scheduler.draft_worker is not None
                and scheduler.draft_worker.hicache_draft_plan.mode
                == HiCacheDraftMode.NONE
            ),
            "speculative decoding requires an all-SWA draft sidecar or no draft sidecar"
            if check_raiden
            else "speculative decoding requires supported shared target KV without draft sidecars",
        ),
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
            not hybrid_swa
            or not python_tree
            or offload_cache.tree_core.has_swa_host_pool,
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
