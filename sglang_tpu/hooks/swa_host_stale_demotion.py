# SPDX-License-Identifier: Apache-2.0
"""Demote host-only stale SWA windows to the SWA host LRU eviction tail.

Why: ``SWAComponent._demote_swa`` (under ``SGLANG_OPT_SWA_EVICT_STALE_WINDOWS_FIRST``)
     demotes stale device-resident SWA nodes and marks ``skip_host_backup`` so
     later device eviction places them at the SWA host LRU tail. However, when a
     stale prior-turn or chunk-boundary SWA node was already evicted to host DRAM
     (``cd.value is None``) before a new turn extends the session, core
     ``_demote_swa`` skips it and leaves the stale window near the MRU end of
     ``host_lru_lists[ct]``, displacing live session-tip SWA windows under high
     concurrency.
How: AFTER ``sglang.srt.mem_cache.unified_cache.components.swa.SWAComponent._demote_swa``:
     when ``_evict_stale_windows_first`` is enabled and the node is a settled,
     unlocked, host-only SWA entry present in ``host_lru_lists[ct]``, move it to
     the host LRU eviction tail via ``host_lru.reset_node_lru(node)`` (which
     keeps session-referenced nodes protected in the referenced partition).
Upstream PR or issue: not filed yet (seam: demote host-only SWA entries in
     ``SWAComponent._demote_swa`` directly).
Remove when: Core ``SWAComponent._demote_swa`` demotes host-only SWA entries
     in ``host_lru_lists[self.component_type]`` directly.
"""

from __future__ import annotations

from sglang.srt.plugins.hook_registry import HookType


def demote_stale_host_swa(result, swa_comp, node):
    """Move a settled, unlocked, host-only stale SWA node to the host LRU tail."""
    if not getattr(swa_comp, "_evict_stale_windows_first", False):
        return result
    ct = swa_comp.component_type
    host_lru = swa_comp.tree_core.host_lru_lists.get(ct)
    if host_lru is None or not host_lru.in_list(node):
        return result
    cd = node.component_data[ct]
    if (
        cd.value is None
        and cd.host_value is not None
        and cd.host_lock_ref == 0
        and getattr(node, "write_through_pending_id", None) is None
    ):
        host_lru.reset_node_lru(node)
    return result


def hook_specs() -> list[tuple]:
    return [
        (
            "sglang.srt.mem_cache.unified_cache.components.swa.SWAComponent._demote_swa",
            demote_stale_host_swa,
            HookType.AFTER,
        ),
    ]
