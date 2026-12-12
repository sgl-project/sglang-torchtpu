"""Refuse settings the L2 extension into decode DRAM does not support.

The extension moves full-attention KV (and a hybrid sliding-window model's
windows) between a prefill's HiCache host pools and the decodes' slabs, rank
to rank. Anything it cannot move or agree on is refused here with the setting
to change, at engine start on either role, before the transfer manager is
built. A pair whose engines disagree fails its requests instead (the raiden
channel, ``raiden/l2_extension_channel.py``). Nothing degrades to "no
extension" silently.
"""

from __future__ import annotations

import inspect
from typing import Any, List

from sglang_tpu.envs import envs as tpu_envs

_SWITCH = tpu_envs.SGLANG_ENABLE_PREFILL_L2_EXTENSION


class UnsupportedL2ExtensionConfig(ValueError):
    """The switch is on with a setting the extension does not support."""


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


def _common_requirements(*, role: str, scheduler: Any) -> list:
    from sglang.srt.configs.hybrid_arch import mambaish_config
    from sglang.srt.runtime_context import get_memory, get_parallel

    server_args = scheduler.server_args
    model_config = scheduler.model_config
    return [
        (
            server_args.disaggregation_transfer_backend == "raiden",
            "--disaggregation-transfer-backend must be raiden",
        ),
        (
            not tpu_envs.SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM.get(),
            "SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM is set too; the "
            "L2 extension replaces it, set one only",
        ),
        (
            server_args.pp_size == 1,
            f"pipeline parallelism is not supported (--pp-size {server_args.pp_size})",
        ),
        (
            # The decode reads its P/D receives' progress off the legacy transport.
            role != "decode" or not tpu_envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.get(),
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
        (
            not get_memory().enable_unified_memory,
            "the unified KV pool (--enable-unified-memory) is not supported",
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
    ]


def _draft_shares_target_kv(scheduler: Any) -> bool:
    """Whether speculative decoding, if any, keeps no KV of its own: a
    target-verified drafter with no separate draft pool and no HiCache draft
    pools reads the target's pages, which are all a spill or fill moves."""
    from sglang.srt.speculative.base_spec_worker import HiCacheDraftMode

    algorithm = scheduler.spec_algorithm
    if algorithm.is_none():
        return True
    worker = scheduler.draft_worker
    return (
        algorithm.supports_target_verify_for_draft()
        and worker is not None
        and worker.primary_draft_kv_pool is None
        and worker.hicache_draft_plan.mode == HiCacheDraftMode.NONE
        and not worker.hicache_draft_plan.device_pools
    )


def _prefill_requirements(*, scheduler: Any) -> list:
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.runtime_context import get_device, get_disagg, get_memory
    from sglang_tpu.disaggregation.l2_extension.host_tier import supports_host_tier

    memory = get_memory()
    server_args = scheduler.server_args
    tree_cache = scheduler.tree_cache
    readable_tree = isinstance(tree_cache, UnifiedRadixCache) and supports_host_tier(
        tree_cache.tree_core
    )
    hybrid_swa = scheduler.model_config.is_hybrid_swa
    return [
        (
            not server_args.disable_radix_cache,
            "the radix cache must stay on (--disable-radix-cache is set)",
        ),
        (
            server_args.enable_hierarchical_cache,
            "--enable-hierarchical-cache is required on the prefill",
        ),
        (
            memory.hicache_io_backend == "raiden",
            "--hicache-io-backend must be raiden",
        ),
        (
            memory.hicache_storage_backend is None,
            "--hicache-storage-backend (an L3 tier) is not supported",
        ),
        (
            readable_tree,
            "the unified radix tree's core must expose its host tier (the "
            "Python core does; a native core implements NativeHostTierCore)",
        ),
        (
            # A fill joins host-only pages below nodes write-back may hold on
            # the device alone.
            memory.hicache_write_policy != "write_back",
            "--hicache-write-policy write_back is not supported",
        ),
        (
            # It lets a request leave bootstrap before its fill is settled.
            get_disagg().optimistic_prefill_attempts == 0,
            "optimistic prefill is not supported (--optimistic-prefill-attempts, "
            "which --disaggregation-decode-allocation-policy prefill_complete sets)",
        ),
        (
            # A sleeping engine steps on requests only: it would not settle
            # its spills.
            not get_device().sleep_on_idle,
            "--sleep-on-idle is not supported",
        ),
        (
            _draft_shares_target_kv(scheduler),
            "speculative decoding on the prefill needs target-verified drafting "
            "with no separate draft KV or HiCache draft pools (draft KV would "
            "not travel with the pages)",
        ),
        (
            not hybrid_swa or int(server_args.page_size) > 1,
            "a hybrid sliding-window model needs --page-size > 1",
        ),
        (
            not hybrid_swa
            or not readable_tree
            or tree_cache.tree_core.has_swa_host_pool,
            "a hybrid sliding-window model needs a host tier of SWA windows, "
            "which this cache was built without",
        ),
    ]


def _decode_requirements() -> list:
    size = tpu_envs.SGLANG_L2_EXT_DECODE_SIZE_GB
    shares = tpu_envs.SGLANG_L2_EXT_DECODE_SHARES
    return [
        (size.get() > 0, f"{size.name} must be set to the slab size in GB per rank"),
        (shares.get() >= 1, f"{shares.name} must be at least 1"),
    ]


def _problems(*, role: str, scheduler: Any) -> List[str]:
    requirements = _common_requirements(role=role, scheduler=scheduler)
    if role == "prefill":
        requirements += _prefill_requirements(scheduler=scheduler)
    else:
        requirements += _decode_requirements()
    problems = [reason for ok, reason in requirements if not ok]
    missing = _missing_tpu_sync_host_api()
    if missing:
        problems.append(
            "the installed tpu-sync has no host-to-host read API (missing "
            + ", ".join(missing)
            + ")"
        )
    return problems


def validate_engine_args(*, role: str, scheduler: Any) -> None:
    """Raise UnsupportedL2ExtensionConfig for a setting the extension does not
    support. ``role`` is "prefill" or "decode". Called before the transfer
    manager is built, so a refusal leaves no transport thread behind."""
    problems = _problems(role=role, scheduler=scheduler)
    if problems:
        raise UnsupportedL2ExtensionConfig(
            f"{_SWITCH.name}=1 is not supported on this {role} engine: "
            + "; ".join(problems)
            + f" (change the setting or unset {_SWITCH.name})"
        )
