# SPDX-License-Identifier: Apache-2.0
"""Temporarily require startup configuration for HiCache storage on TPU.

Why: The first PP stage can wait for later stages before forwarding the
     request. Even peers receiving it together can disagree about readiness
     or fail backend setup locally, leaving others stuck in group creation.
How: AROUND the scheduler's attach handler, before the idle check. Startup
     configuration and updates on an already attached backend do not create
     new groups here.
Upstream PR or issue: https://github.com/sgl-project/sglang-torchtpu/pull/3189
     (the original attention-DP report; this guard also covers PP and TP).
Remove when: every participant receives the request and agrees on readiness
     and backend setup before creating storage groups.
"""

from sglang.srt.managers.io_struct import AttachHiCacheStorageReqOutput


def guard_runtime_attach(original, scheduler, recv_req):
    if not scheduler.enable_hierarchical_cache:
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
            "Attaching or switching HiCache storage at runtime is disabled on TPU. "
            "Restart with --hicache-storage-backend instead."
        ),
    )
