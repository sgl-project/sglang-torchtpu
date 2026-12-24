"""The host tier of the prefill's radix tree as the L2 extension reads it: node
ids and their host-side state, on either tree core.

The extension holds no tree node object: nodes are named by id, and every read
goes through a ``HostTier``. ``PythonHostTier`` reads the Python tree core's
nodes; ``NativeHostTier`` asks a native core that implements
``NativeHostTierCore``. Both report
the host leaves the core evicted through a log the spill engine drains each
step, so eviction never calls back into the extension.
"""

from __future__ import annotations

import heapq
import weakref
from array import array
from typing import (
    Any,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    runtime_checkable,
)

import msgspec
import torch

from sglang.srt.mem_cache.hicache_storage import (
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.cache_action import FreeComponentHostSlot
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.components.base import CacheTransferPhase
from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore
from sglang.srt.mem_cache.utils import get_hash_str
from sglang_tpu.disaggregation.decode_dram_offload.radix_host_ops import (
    anchor_host_pool,
    reclaim_full_host_duplicates,
    swa_host_pool,
)

_FULL = ComponentType.FULL
_SWA = ComponentType.SWA


class HostNode(msgspec.Struct, frozen=True):
    """A tree node's host-side state."""

    node_id: int
    parent_id: int
    num_tokens: int
    num_children: int
    # The node's place in the core's eviction order (lower goes first);
    # comparable only with other stamps of the same core.
    access_stamp: float
    device_evicted: bool
    # A completed FULL host copy; False while it is being written.
    host_backed: bool
    # No host copy of any component is being written.
    settled: bool


class EvictedHostLeaf(msgspec.Struct, frozen=True):
    """A host leaf the core evicted, as it was just before."""

    node_id: int
    parent_id: int
    num_tokens: int
    access_stamp: float


@runtime_checkable
class NativeHostTierCore(Protocol):
    """What a tree core that keeps its nodes outside Python answers for the
    extension. Node tuples are ``HostNode``'s fields in order, eviction tuples
    ``EvictedHostLeaf``'s; a node id the tree no longer holds raises KeyError."""

    def host_tier_nodes(self, node_ids: Sequence[int]) -> List[tuple]: ...

    def host_tier_path(self, node_id: int) -> List[tuple]: ...

    def host_tier_key(
        self, node_id: int
    ) -> Tuple[Any, Optional[str], Optional[str]]: ...

    def host_tier_indices(
        self, node_id: int, component_type: ComponentType
    ) -> Optional[torch.Tensor]: ...

    def host_tier_eviction_order(
        self, component_type: ComponentType, limit: int
    ) -> List[int]: ...

    def host_tier_mark_first_victim(self, node_id: int, stamp: float) -> None: ...

    def host_tier_reclaim_device_copies(self, num_tokens: int) -> Any: ...

    def host_tier_record_evictions(self, enabled: bool) -> None: ...

    def host_tier_take_evictions(self) -> List[tuple]: ...


class HostTier(Protocol):
    def node(self, node_id: int) -> HostNode: ...

    def nodes(self, node_ids: Sequence[int]) -> List[HostNode]: ...

    def path(self, node_id: int) -> List[HostNode]:
        """The nodes from the root's child down to ``node_id``."""
        ...

    def key(self, node_id: int) -> RadixKey: ...

    def host_indices(
        self, node_id: int, component_type: ComponentType
    ) -> Optional[torch.Tensor]: ...

    def eviction_order(self, component_type: ComponentType, limit: int) -> List[int]:
        """Up to ``limit`` evictable host leaves, the next victim first: by
        the eviction strategy for FULL, from the cold end of the host LRU of
        windows for SWA."""
        ...

    def mark_first_victim(self, node_id: int, stamp: float) -> None:
        """Put a device-evicted node before every live one in the host
        eviction orders, with ``stamp`` as its access stamp."""
        ...

    def take_evictions(self) -> List[EvictedHostLeaf]: ...

    def reclaim_device_copies(self, cache: Any, num_tokens: int) -> int:
        """Free FULL host copies of pages the device still holds, the next
        victim first, for host room eviction cannot make; only nodes whose
        deletion by write-through device eviction would orphan no host-only
        node. Returns the tokens freed."""
        ...


def supports_host_tier(core: Any) -> bool:
    return isinstance(core, (UnifiedTreeCore, NativeHostTierCore))


def host_tier_of(core: Any) -> HostTier:
    if isinstance(core, UnifiedTreeCore):
        return PythonHostTier(core)
    if isinstance(core, NativeHostTierCore):
        return NativeHostTier(core)
    raise TypeError(f"{type(core).__name__} has no host tier the L2 extension reads")


# Tree core -> its PythonHostTier, for the host-leaf eviction hook.
_python_tiers: weakref.WeakKeyDictionary[Any, PythonHostTier] = (
    weakref.WeakKeyDictionary()
)


def record_python_eviction(core: Any, node: Any) -> None:
    """Called by the hook on ``UnifiedTreeCore._evict_host_leaf`` before the
    leaf goes."""
    tier = _python_tiers.get(core)
    if tier is not None:
        tier.log.append(tier.evicted(node))


class PythonHostTier:
    """The host tier of the Python tree core, read off its nodes."""

    def __init__(self, core: UnifiedTreeCore) -> None:
        self.core = core
        self.log: List[EvictedHostLeaf] = []
        _python_tiers[core] = self

    def _info(self, node: Any) -> HostNode:
        pending = node.write_through_pending_id is not None
        return HostNode(
            node_id=node.id,
            parent_id=node.parent.id,
            num_tokens=len(node.key.token_ids),
            num_children=len(node.children),
            access_stamp=node.last_access_time,
            device_evicted=node.evicted,
            host_backed=not pending
            and node.component_data[_FULL].host_value is not None,
            settled=not pending,
        )

    def evicted(self, node: Any) -> EvictedHostLeaf:
        return EvictedHostLeaf(
            node_id=node.id,
            parent_id=node.parent.id,
            num_tokens=len(node.key.token_ids),
            access_stamp=node.last_access_time,
        )

    def node(self, node_id: int) -> HostNode:
        return self._info(self.core.node_by_id(node_id))

    def nodes(self, node_ids: Sequence[int]) -> List[HostNode]:
        return [self.node(node_id) for node_id in node_ids]

    def path(self, node_id: int) -> List[HostNode]:
        root = self.core.root_node
        node = self.core.node_by_id(node_id)
        path = []
        while node is not root:
            path.append(self._info(node))
            node = node.parent
        path.reverse()
        return path

    def key(self, node_id: int) -> RadixKey:
        return self.core.node_by_id(node_id).key

    def host_indices(
        self, node_id: int, component_type: ComponentType
    ) -> Optional[torch.Tensor]:
        return self.core.node_by_id(node_id).component_data[component_type].host_value

    def eviction_order(self, component_type: ComponentType, limit: int) -> List[int]:
        core = self.core
        leaves = core.evictable_host_leaves
        if component_type == _FULL:
            priority = core.eviction_strategy.get_priority
            return [
                node.id
                for node in heapq.nsmallest(
                    limit, leaves, key=lambda n: (priority(n), n.id)
                )
            ]
        lru = core.host_lru_lists[component_type]
        order = []
        node = lru.get_lru_no_host_lock()
        while node is not None and len(order) < limit:
            if node in leaves:
                order.append(node.id)
            node = lru.get_prev_no_host_lock(node)
        return order

    def mark_first_victim(self, node_id: int, stamp: float) -> None:
        node = self.core.node_by_id(node_id)
        node.last_access_time = stamp
        for lru in self.core.host_lru_lists.values():
            if lru.in_list(node):
                lru.reset_node_lru(node)

    def take_evictions(self) -> List[EvictedHostLeaf]:
        log, self.log = self.log, []
        return log

    def reclaim_device_copies(self, cache: Any, num_tokens: int) -> int:
        return reclaim_full_host_duplicates(cache, num_tokens)


class NativeHostTier:
    """The host tier of a native core, through its ``host_tier_*`` methods."""

    def __init__(self, core: NativeHostTierCore) -> None:
        self.core = core
        core.host_tier_record_evictions(True)

    def node(self, node_id: int) -> HostNode:
        return self.nodes([node_id])[0]

    def nodes(self, node_ids: Sequence[int]) -> List[HostNode]:
        return [HostNode(*row) for row in self.core.host_tier_nodes(list(node_ids))]

    def path(self, node_id: int) -> List[HostNode]:
        return [HostNode(*row) for row in self.core.host_tier_path(node_id)]

    def key(self, node_id: int) -> RadixKey:
        tokens, extra_key, cache_salt = self.core.host_tier_key(node_id)
        return RadixKey(
            token_ids=array("q", tokens), extra_key=extra_key, cache_salt=cache_salt
        )

    def host_indices(
        self, node_id: int, component_type: ComponentType
    ) -> Optional[torch.Tensor]:
        return self.core.host_tier_indices(node_id, component_type)

    def eviction_order(self, component_type: ComponentType, limit: int) -> List[int]:
        return list(self.core.host_tier_eviction_order(component_type, limit))

    def mark_first_victim(self, node_id: int, stamp: float) -> None:
        self.core.host_tier_mark_first_victim(node_id, stamp)

    def take_evictions(self) -> List[EvictedHostLeaf]:
        return [EvictedHostLeaf(*row) for row in self.core.host_tier_take_evictions()]

    def reclaim_device_copies(self, cache: Any, num_tokens: int) -> int:
        result = self.core.host_tier_reclaim_device_copies(num_tokens)
        cache._apply_eviction_result(result)
        return result.tracker.get(_FULL, 0)


# ----- paths of host pages -----------------------------------------------------------


def host_backed_path(tier: HostTier, node_id: int, max_tokens: int) -> List[HostNode]:
    """The nodes from the root on the path to ``node_id`` whose FULL KV is a
    completed host copy, up to the first that is not or that would pass
    ``max_tokens``."""
    taken, tokens = [], 0
    for node in tier.path(node_id):
        if not node.host_backed or tokens + node.num_tokens > max_tokens:
            break
        taken.append(node)
        tokens += node.num_tokens
    return taken


def window_indices(
    tier: HostTier, path: List[HostNode], *, window_tokens: int
) -> Optional[torch.Tensor]:
    """The SWA host indices of the window that ends where ``path`` ends: its
    last ``window_tokens``, or all of a shorter path; None unless every node
    of it holds a settled host copy of its window slice."""
    parts = []
    remaining = min(window_tokens, sum(node.num_tokens for node in path))
    for node in reversed(path):
        if remaining <= 0:
            break
        indices = tier.host_indices(node.node_id, _SWA)
        count = min(remaining, node.num_tokens)
        if indices is None or not node.settled or len(indices) < count:
            return None
        parts.append(indices[len(indices) - count :])
        remaining -= count
    return torch.cat(parts[::-1]) if parts else torch.empty(0, dtype=torch.int64)


def lock_path(cache: Any, path: List[HostNode]) -> List[Tuple[int, Any]]:
    """Host-lock every node of ``path``; returns what ``unlock_path`` takes."""
    return [
        (node.node_id, cache.inc_host_lock_ref(node.node_id).to_dec_params())
        for node in path
    ]


def unlock_path(cache: Any, locks: List[Tuple[int, Any]]) -> None:
    for node_id, receipt in locks:
        cache.dec_host_lock_ref(node_id, receipt)


# ----- inserting a filled path -------------------------------------------------------


def _page_hashes(core: Any, tokens: List[int], page_size: int) -> List[str]:
    """Page hashes for a host insert, computed only when the tree keeps them
    (an L3 storage backend or an external cache linker), as core does for its
    own inserts."""
    if not (core.enable_storage or core.enable_external_cache_linker):
        return [""] * (len(tokens) // page_size)
    hashes = get_hash_str(tokens, None, page_size)
    return [hashes] if isinstance(hashes, str) else list(hashes)


def insert_host_path(
    cache: Any,
    key: RadixKey,
    indices: torch.Tensor,
    page_size: int,
    *,
    swa_indices: Optional[torch.Tensor] = None,
    reused_tokens: int = 0,
) -> Optional[int]:
    """Publish filled pages as a host-only path: the full KV of ``key`` at
    ``indices``, and with ``swa_indices`` the window that ends where it ends.
    Returns its last node id, or None if the tree dropped it.
    ``indices[:reused_tokens]`` is the tree's own host-backed prefix and is
    never freed here; received pages of nodes the tree already holds are."""
    core = cache.tree_core
    full_pool = anchor_host_pool(cache)
    hashes = _page_hashes(core, list(key.token_ids[: len(key)]), page_size)
    result = core.insert_host(
        core.root_node_handle(key.extra_key), key, indices, hashes
    )
    cache._apply_cache_actions(result.cache_actions)
    node_id = None if result.host_insert_dropped else result.inserted_host_node
    if node_id is None:
        full_pool.free(indices[reused_tokens:])
        if swa_indices is not None:
            swa_host_pool(cache).free(swa_indices)
        return None
    duplicates = max(reused_tokens, result.prefix_len)
    if duplicates > reused_tokens:
        full_pool.free(indices[reused_tokens:duplicates])
    if swa_indices is not None:
        _attach_window(
            cache,
            result,
            root_id=core.root_node_handle(key.extra_key),
            full_pages=len(indices) // page_size,
            swa_indices=swa_indices,
            page_size=page_size,
        )
    return node_id


def _attach_window(
    cache: Any,
    insert_result: Any,
    *,
    root_id: int,
    full_pages: int,
    swa_indices: torch.Tensor,
    page_size: int,
) -> None:
    """Make ``swa_indices`` the host window of the path ``insert_result``
    inserted, through HiCache's prefetch commit, which is how upstream
    attaches fetched windows."""
    actions = []
    cache.tree_core.commit_hicache_transfers(
        root_id,
        CacheTransferPhase.PREFETCH,
        {_SWA: [PoolTransfer(name=PoolName.SWA, host_indices=swa_indices)]},
        cache_actions=actions,
        insert_result=insert_result,
        pool_storage_result=PoolTransferResult(
            kv_hit_pages=full_pages,
            extra_pool_hit_pages={PoolName.SWA: len(swa_indices) // page_size},
        ),
    )
    # The commit drops the slices the path already holds a window for through
    # the L3 release queue, which an engine without a storage backend never
    # drains: free them here. They were never visible and their read settled.
    kept = []
    for action in actions:
        if isinstance(action, FreeComponentHostSlot) and action.component_type == _SWA:
            cache.components[_SWA].free_host_values(action.host_indices)
        else:
            kept.append(action)
    cache._apply_cache_actions(kept)
