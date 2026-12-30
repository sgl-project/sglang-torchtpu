# SPDX-License-Identifier: Apache-2.0
"""Require startup configuration for HiCache storage on multi-worker TPU servers.

Why: The first PP stage can wait for later stages before forwarding the
     request. Even peers receiving it together can disagree about readiness
     or fail backend setup locally, leaving others stuck in group creation.
How: AROUND the scheduler's attach handler, before the idle check. Delegate
     single-worker requests and updates on an already attached backend.
Upstream PR or issue: https://github.com/sgl-project/sglang/issues/53849
Remove when: every participant receives the request and agrees on readiness
     and backend setup before creating storage groups.
"""

from sglang.srt.managers.io_struct import AttachHiCacheStorageReqOutput
from sglang.srt.runtime_context import get_parallel


def guard_runtime_attach(original, scheduler, recv_req):
    if not scheduler.enable_hierarchical_cache:
        return original(scheduler, recv_req)

    # Attention DP partitions TP; independent DP replicas have separate worlds.
    parallel = get_parallel()
    if parallel.tp_size == parallel.pp_size == parallel.dp_size == 1:
        return original(scheduler, recv_req)

    cache = scheduler.tree_cache
    if (
        getattr(cache, "enable_storage", False)
        and cache.cache_controller.storage_backend_type
        == recv_req.hicache_storage_backend
    ):
        return original(scheduler, recv_req)

    return AttachHiCacheStorageReqOutput(
        success=False,
        message=(
            "Attaching or switching HiCache storage at runtime is disabled on "
            "multi-worker TPU servers. "
            "Restart with --hicache-storage-backend if supported by your layout."
        ),
    )
