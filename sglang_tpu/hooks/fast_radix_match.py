# SPDX-License-Identifier: Apache-2.0
"""Lossless host-side radix prefix-match accelerator for TPU serving.

Why: On long-context single-host serving (100k-200k token prompts, 15-25
     waiting requests), repeated radix matching across ``PrefillChunkSharer``,
     post-build lookahead, and defer-tick lookahead copies multi-megabyte
     ``origin_input_ids`` arrays and re-compares hundreds of thousands of
     tokens per scheduling pass (~90 s/h of pre-prefill CPU bubbles).
How: ``HookType.AROUND`` on:
     1. ``sglang.srt.mem_cache.common.match_kv_cache`` and
        ``touch_waiting_prefix`` plus
        ``sglang.srt.managers.schedule_policy.matched_prefix_len`` to reuse
        ``req.origin_input_ids`` without copying when ``req.output_ids`` is
        empty.
     2. ``sglang.srt.mem_cache.radix_cache.RadixKey.match_at`` to compare
        matching ``array.array`` buffers via zero-copy native-format
        ``memoryview`` slices (never byte-cast).
     3. ``sglang.srt.mem_cache.unified_cache.unified_tree_core.UnifiedTreeCore.match_prefix``
        to page-align keys via zero-copy ``limit`` views on the read-only match
        path (leaving ``begin_insert`` untouched) and memoize verified
        root-to-leaf node paths in a bounded per-tree LRU cache. Every cache
        hit verifies arena liveness, parent pointers, ``node.key`` identity,
        eviction/backup status, and child absence at the stopping node in
        O(depth), then re-runs all component validators without
        short-circuiting and calls ``_match_post_processor`` verbatim so LRU
        recency (Full + SWA), device/host anchors, and ``MatchResult`` are
        100% identical to an uncached walk.
     Registered by default when ``SGLANG_TPU_FAST_RADIX_MATCH=1`` (default
     True; set to ``0`` to disable).
Upstream PR or issue: tracks upstreaming zero-copy read-only ``match_prefix``
     alignment, ``memoryview``/NumPy ``RadixKey.match_at``, and path-verified
     radix match caching into ``UnifiedTreeCore`` / ``RadixKey``.
Remove when: upstream adopts zero-copy read-only ``match_prefix`` alignment,
     ``memoryview``/NumPy ``RadixKey.match_at``, and path-verified radix match
     caching.
"""

from __future__ import annotations

from array import array
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import numpy as np

from sglang.srt.mem_cache.base_prefix_cache import (
    MatchPrefixParams,
    MatchResult,
    zero_match_result,
)
from sglang.srt.mem_cache.common import _req_radix_key
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import (
    BASE_COMPONENT_TYPE,
    ComponentType,
    LRURefreshPhase,
    get_and_increase_time_counter,
)
from sglang.srt.mem_cache.unified_cache.components.full import FullComponent
from sglang.srt.mem_cache.unified_cache.components.swa import SWAComponent
from sglang.srt.plugins.hook_registry import HookType
from sglang_tpu.envs import envs as tpu_envs

# Bounded per-UnifiedTreeCore LRU capacity. Holding strong references to at most
# 256 prompt arrays (typically <= 200k int64 tokens each = <= 1.6 MiB) caps peak
# cache retention well under ~200 MiB while guaranteeing key.token_ids identity
# checks cannot suffer CPython id() reuse.
_FAST_MATCH_CACHE_MAX_ENTRIES = 256

# Integer sentinel for SWAComponent's initial ``state["len"] = float("inf")``
# (an unbroken SWA prefix from root is always >= sliding_window_size until an
# SWA tombstone resets the counter to 0).
_SWA_UNBROKEN_WINDOW_LEN = 1 << 60


class _CachedMatchPath:
    """Verified root-to-leaf node path cached for a single read-only match key."""

    __slots__ = (
        "fast_path",
        "full_kv_hit_length",
        "next_child_key",
        "path",
        "raw_buf_len",
        "token_ids_ref",
    )

    def __init__(
        self,
        token_ids_ref: array,
        raw_buf_len: int,
        path: tuple[tuple[Any, RadixKey], ...],
        full_kv_hit_length: int,
        next_child_key: Any,
        fast_path: tuple[tuple[Any, Any, RadixKey, int, Any, Any], ...] | None = None,
    ) -> None:
        self.token_ids_ref = token_ids_ref
        self.raw_buf_len = raw_buf_len
        self.path = path
        self.full_kv_hit_length = full_kv_hit_length
        self.next_child_key = next_child_key
        self.fast_path = fast_path


def zero_copy_match_kv_cache(
    original_fn: Callable[..., Any],
    req: Any,
    tree_cache: Any,
    token_ids: array | None = None,
    **kwargs: Any,
) -> Any:
    """Avoid copying ``req.origin_input_ids`` when ``req.output_ids`` is empty."""
    if token_ids is None and not req.output_ids:
        token_ids = req.origin_input_ids
    return original_fn(req, tree_cache, token_ids=token_ids, **kwargs)


def zero_copy_touch_waiting_prefix(
    original_fn: Callable[..., Any],
    req: Any,
    tree_cache: Any,
) -> Any:
    """Avoid copying ``req.origin_input_ids`` when refreshing waiting LRU."""
    if not req.output_ids:
        tree_cache.touch_prefix(_req_radix_key(tree_cache, req, req.origin_input_ids))
        return None
    return original_fn(req, tree_cache)


def zero_copy_matched_prefix_len(
    original_fn: Callable[..., Any],
    tree_cache: Any,
    req: Any,
) -> int:
    """Avoid copying ``req.origin_input_ids`` inside ``matched_prefix_len``."""
    if req.output_ids:
        return original_fn(tree_cache, req)
    from sglang.srt.environ import envs as core_envs

    token_ids = req.origin_input_ids
    match_result = tree_cache.match_prefix(
        MatchPrefixParams(key=_req_radix_key(tree_cache, req, token_ids))
    )
    if core_envs.SGLANG_RADIX_FORCE_MISS.get():
        match_result = zero_match_result(
            tree_cache, match_result, extra_key=req.extra_key
        )
    return min(
        match_result.device_prefix_len + match_result.host_hit_length,
        req._compute_max_prefix_len(len(token_ids)),
    )


# Above this comparison length (tokens), SIMD numpy zero-copy buffer equality
# beats CPython's element-by-element memoryview.__eq__ loop by ~5x-11x while
# keeping zero buffer allocations.
_NUMPY_MATCH_THRESHOLD_TOKENS = 256


def fast_radix_key_match_at(
    original_fn: Callable[..., int],
    self: RadixKey,
    other: RadixKey,
    offset: int,
    page_size: int = 1,
) -> int:
    """Compare matching ``array.array`` buffers with zero-copy views: native
    ``memoryview`` for short edges (< 256 tokens) and SIMD ``np.frombuffer``
    galloping + vectorized mismatch scan for long edges.

    Args:
        original_fn: Unhooked ``RadixKey.match_at``.
        self: Tree node key (token units, honoring ``self.limit``).
        other: Query key (token units, honoring ``other.limit``).
        offset: Starting logical unit offset inside ``other``.
        page_size: Alignment granularity in logical units (tokens or bigrams).
    """
    t0, t1 = self.token_ids, other.token_ids
    if not (
        isinstance(t0, array) and isinstance(t1, array) and t0.typecode == t1.typecode
    ):
        return original_fn(self, other, offset, page_size=page_size)

    self._check_compatible(other)
    if self.is_bigram != other.is_bigram:
        raise ValueError("RadixKey operations require matching bigram modes")
    if offset < 0 or offset > len(other):
        raise IndexError(f"RadixKey offset out of range: {offset}")

    n = min(self._raw_len(), other._raw_len() - offset)
    matched_tokens = n
    if n >= _NUMPY_MATCH_THRESHOLD_TOKENS:
        dt = np.dtype(t0.typecode)
        a0 = np.frombuffer(t0, dtype=dt)
        a1 = np.frombuffer(t1, dtype=dt)
        lo = 0
        step = _NUMPY_MATCH_THRESHOLD_TOKENS
        while lo < n:
            hi = min(n, lo + step)
            s0 = a0[lo:hi]
            s1 = a1[offset + lo : offset + hi]
            if not np.array_equal(s0, s1):
                matched_tokens = lo + int(np.argmax(s0 != s1))
                break
            lo = hi
            step *= 2
    else:
        mv0 = memoryview(t0)
        mv1 = memoryview(t1)
        lo = 0
        step = 1
        while lo < n:
            hi = min(n, lo + step)
            if mv0[lo:hi] != mv1[offset + lo : offset + hi]:
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if mv0[lo:mid] == mv1[offset + lo : offset + mid]:
                        lo = mid
                    else:
                        hi = mid
                matched_tokens = lo
                break
            lo = hi
            step *= 2

    if self.is_bigram:
        matched = max(0, min(matched_tokens - 1, len(self), len(other) - offset))
        return (matched // page_size) * page_size if page_size > 1 else matched

    matched_tokens = min(matched_tokens, len(self), len(other) - offset)
    if page_size == 1:
        return matched_tokens
    return (matched_tokens // page_size) * page_size


def _page_aligned_readonly_view(key: RadixKey, page_size: int) -> RadixKey:
    """Return a zero-copy ``limit``-capped ``RadixKey`` view aligned to
    ``page_size`` for read-only prefix matching."""
    if page_size == 1:
        return key
    cur_len = len(key)
    aligned_len = (cur_len // page_size) * page_size
    if aligned_len == cur_len:
        return key
    if aligned_len == 0:
        return RadixKey(
            key.token_ids,
            key.extra_key,
            is_bigram=key.is_bigram,
            limit=0,
            cache_salt=key.cache_salt,
        )
    new_limit = aligned_len + 1 if key.is_bigram else aligned_len
    return RadixKey(
        key.token_ids,
        key.extra_key,
        is_bigram=key.is_bigram,
        limit=new_limit,
        cache_salt=key.cache_salt,
    )


def _get_tree_match_cache(
    tree_core: Any,
) -> OrderedDict[tuple[Any, ...], _CachedMatchPath]:
    """Return the per-``UnifiedTreeCore`` LRU cache, clearing it on tree reset."""
    root = tree_core.root_node
    cache = getattr(tree_core, "_tpu_fast_match_cache", None)
    cached_root = getattr(tree_core, "_tpu_fast_match_root", None)
    if cache is None or cached_root is not root:
        cache = OrderedDict()
        tree_core._tpu_fast_match_cache = cache
        tree_core._tpu_fast_match_root = root
    return cache


def _verify_cached_path(
    tree_core: Any,
    entry: _CachedMatchPath,
    token_ids: array,
) -> Any | None:
    """Verify a cached root-to-leaf path in O(depth).

    Returns the deepest matched node (which may be ``tree_core.root_node`` for
    a verified 0-length miss) if every node on the path is live, unsplit,
    attached to its expected parent, and no live child matches
    ``entry.next_child_key``; otherwise returns ``None``.
    """
    if entry.token_ids_ref is not token_ids or entry.raw_buf_len != len(token_ids):
        return None
    arena = tree_core._node_arena
    expected_parent = tree_core.root_node
    for node, orig_key in entry.path:
        if (
            arena.get(node.id) is not node
            or node.parent is not expected_parent
            or node.key is not orig_key
            or (node.evicted and not node.backuped)
        ):
            return None
        expected_parent = node
    if entry.next_child_key is not None:
        next_child = expected_parent.children.get(entry.next_child_key)
        if next_child is not None and not (
            next_child.evicted and not next_child.backuped
        ):
            return None
    return expected_parent


def _replay_verified_path(
    tree_core: Any,
    entry: _CachedMatchPath,
    leaf_node: Any,
    params: MatchPrefixParams,
) -> Any:
    """Re-run exact component validators and ``_match_post_processor`` over a
    verified path so device/host anchors and LRU recency match an uncached walk.
    """
    separate_device_match = tree_core.enable_hicache
    validators = tree_core._create_match_validators(
        params, match_device_only=not separate_device_match
    )
    device_validators = (
        tree_core._create_match_validators(params, match_device_only=True)
        if separate_device_match
        else validators
    )

    value = []
    best_match_node = tree_core.root_node
    best_match_device_node = tree_core.root_node
    best_match_device_value_len = 0

    for node, _ in entry.path:
        if not node.evicted:
            value.append(node.component_data[BASE_COMPONENT_TYPE].value)
        # Do NOT short-circuit: SWA validators are stateful and must inspect
        # every node along the path even when an earlier validator returns False.
        matched = all([validator(node) for validator in validators])  # noqa: C419
        if matched:
            best_match_node = node
        if not separate_device_match:
            if matched:
                best_match_device_value_len = len(value)
                best_match_device_node = node
        elif all([validator(node) for validator in device_validators]):  # noqa: C419
            best_match_device_value_len = len(value)
            best_match_device_node = node

    return tree_core._match_post_processor(
        params,
        value,
        best_match_node,
        best_match_device_node,
        best_match_device_value_len,
        entry.full_kv_hit_length,
        None,
        last_visited_node_id=(
            leaf_node.id if leaf_node is not tree_core.root_node else None
        ),
        device_validators=device_validators,
    )


def _can_inline_full_swa(tree_core: Any) -> bool:
    """Return True when ``tree_core`` is a standard HiCache ``(FULL, SWA)``
    2-component tree eligible for fused single-pass path verification + replay.
    """
    if not tree_core.enable_hicache:
        return False
    comps = tree_core.components
    return (
        len(comps) == 2
        and type(comps[0]) is FullComponent
        and comps[0].component_type == ComponentType.FULL
        and type(comps[1]) is SWAComponent
        and comps[1].component_type == ComponentType.SWA
    )


def _verify_and_replay_full_swa(
    tree_core: Any,
    entry: _CachedMatchPath,
    token_ids: array,
) -> MatchResult | None:
    """Fused O(depth) path verification and exact ``(FULL, SWA)`` HiCache
    match replay with zero list allocations, zero validator closures, and zero
    ``torch.Tensor.__len__`` C++ dispatches.

    Args:
        tree_core: ``UnifiedTreeCore`` satisfying ``_can_inline_full_swa``.
        entry: Cached root-to-leaf path whose ``fast_path`` holds
            ``(node, node_id, orig_key, node_len, full_cd, swa_cd)`` tuples.
        token_ids: Query token buffer verified by object identity and length.

    Returns:
        Exact ``MatchResult`` (with ``last_access_time`` and SWA LRU updated
        identically to ``UnifiedTreeCore._match_post_processor``) if every node
        on the cached path is still live and unsplit; otherwise ``None`` with
        zero mutations to tree state.
    """
    if entry.token_ids_ref is not token_ids or entry.raw_buf_len != len(token_ids):
        return None
    fast_path = entry.fast_path
    if fast_path is None:
        return None

    root = tree_core.root_node
    arena_get = tree_core._node_arena.get
    swa_comp = tree_core.components[1]
    full_ct = ComponentType.FULL
    swa_ct = ComponentType.SWA
    sliding_window_size = swa_comp.sliding_window_size
    gates_prefix_match = swa_comp.gates_prefix_match

    expected_parent = root
    swa_len = _SWA_UNBROKEN_WINDOW_LEN
    swa_dev_len = _SWA_UNBROKEN_WINDOW_LEN
    dev_tokens = 0
    full_dev_contiguous = True
    best_match_node = root
    best_match_idx = -1
    best_match_device_node = root
    device_prefix_len = 0

    for idx, (node, node_id, orig_key, nlen, full_cd, swa_cd) in enumerate(fast_path):
        if (
            arena_get(node_id) is not node
            or node.parent is not expected_parent
            or node.key is not orig_key
        ):
            return None
        full_val = full_cd.value
        full_host = full_cd.host_value
        if full_val is None and full_host is None:
            return None
        expected_parent = node

        if full_val is not None and full_dev_contiguous:
            dev_tokens += nlen
        else:
            full_dev_contiguous = False

        swa_val = swa_cd.value
        if swa_val is not None:
            swa_len += nlen
            swa_dev_len += nlen
            if swa_len >= sliding_window_size:
                best_match_node = node
                best_match_idx = idx
            if full_dev_contiguous and swa_dev_len >= sliding_window_size:
                best_match_device_node = node
                device_prefix_len = dev_tokens
        else:
            swa_dev_len = 0
            if swa_cd.host_value is not None:
                swa_len += nlen
                if swa_len >= sliding_window_size:
                    best_match_node = node
                    best_match_idx = idx
            else:
                swa_len = 0
                if not gates_prefix_match:
                    # Verification already proved full_val or full_host is live
                    # (node.backuped or not node.evicted).
                    best_match_node = node
                    best_match_idx = idx
            if not gates_prefix_match and full_dev_contiguous:
                best_match_device_node = node
                device_prefix_len = dev_tokens

    if entry.next_child_key is not None:
        next_child = expected_parent.children.get(entry.next_child_key)
        if next_child is not None:
            nc_full_cd = next_child.component_data[full_ct]
            if nc_full_cd.value is not None or nc_full_cd.host_value is not None:
                return None

    # Path is fully verified — now perform the exact post-match LRU & timestamp
    # updates and finalize Full + SWA host-hit lengths.
    swa_comp.refresh_lru(LRURefreshPhase.MATCH_END, best_match_node, root)

    cur_time = get_and_increase_time_counter()
    node_update = best_match_node
    while node_update is not None:
        node_update.last_access_time = cur_time
        cur_time -= 0.00001
        node_update = node_update.parent

    host_hit_length = 0
    i = best_match_idx
    while i >= 0:
        n, _, _, nlen, full_cd, _ = fast_path[i]
        if n is best_match_device_node:
            break
        if full_cd.host_value is not None:
            host_hit_length += nlen
        i -= 1

    n_swa = 0
    swa_host_hit = 0
    i = best_match_idx
    while i >= 0 and n_swa < sliding_window_size:
        _, _, _, nlen, _, swa_cd = fast_path[i]
        if swa_cd.value is not None:
            n_swa += nlen
        elif swa_cd.host_value is not None:
            swa_host_hit += nlen
            n_swa += nlen
        else:
            break
        i -= 1

    swa_boundary_len = device_prefix_len + host_hit_length
    page_size = tree_core.page_size
    aligned_seqlen = (entry.full_kv_hit_length // page_size) * page_size
    branching_seqlen = aligned_seqlen if aligned_seqlen > swa_boundary_len else None

    return MatchResult(
        device_prefix_len=device_prefix_len,
        last_device_node=best_match_device_node.id,
        last_host_node=best_match_node.id,
        best_match_node=best_match_node.id,
        host_hit_length=host_hit_length,
        swa_branching_seqlen=branching_seqlen,
        full_kv_hit_length=entry.full_kv_hit_length,
        cache_actions=[],
        last_visited_node_id=(
            expected_parent.id if expected_parent is not root else None
        ),
        window_host_hit_lengths={swa_ct: swa_host_hit},
    )


def fast_unified_tree_match_prefix(
    original_fn: Callable[..., Any],
    self: Any,
    params: MatchPrefixParams,
) -> Any:
    """Zero-copy alignment + path-verified O(depth) cache for
    ``UnifiedTreeCore.match_prefix``.

    Args:
        original_fn: Unhooked ``UnifiedTreeCore.match_prefix``.
        self: ``UnifiedTreeCore`` instance.
        params: ``MatchPrefixParams`` containing the query ``RadixKey``.
    """
    del original_fn
    key = params.key
    key, _ = key.maybe_to_bigram_view(self.is_eagle)
    if len(key) == 0:
        return self._empty_match_result
    aligned_key = _page_aligned_readonly_view(key, self.page_size)
    aligned_len = len(aligned_key)
    if aligned_len == 0:
        return self._empty_match_result

    token_ids = aligned_key.token_ids
    if (
        params.cow_mamba
        or params.ignore_swa_kv_miss
        or not isinstance(token_ids, array)
        or not hasattr(self, "_node_arena")
    ):
        return self._match_prefix_helper(aligned_key, params)

    inline_full_swa = bool(
        tpu_envs.SGLANG_TPU_FAST_RADIX_MATCH_V3.get()
    ) and _can_inline_full_swa(self)
    cache = _get_tree_match_cache(self)
    cache_key = (
        id(token_ids),
        aligned_len,
        aligned_key.extra_key,
        aligned_key.cache_salt,
        aligned_key.is_bigram,
    )
    entry = cache.get(cache_key)
    if entry is not None:
        if inline_full_swa and entry.fast_path is not None:
            replayed = _verify_and_replay_full_swa(self, entry, token_ids)
            if replayed is not None:
                cache.move_to_end(cache_key)
                return replayed
        else:
            leaf_node = _verify_cached_path(self, entry, token_ids)
            if leaf_node is not None:
                cache.move_to_end(cache_key)
                return _replay_verified_path(self, entry, leaf_node, params)
        cache.pop(cache_key, None)

    result = self._match_prefix_helper(aligned_key, params)

    # Reconstruct root-to-leaf path from the walk's deepest visited node.
    arena = self._node_arena
    root = self.root_node
    last_id = result.last_visited_node_id
    path_rev: list[tuple[Any, RadixKey]] = []
    fast_path_rev: list[tuple[Any, Any, RadixKey, int, Any, Any]] | None = (
        [] if inline_full_swa else None
    )
    path_len = 0
    valid_to_cache = True
    if last_id is not None:
        cur = arena.get(last_id)
        if cur is None:
            valid_to_cache = False
        else:
            full_ct = ComponentType.FULL
            swa_ct = ComponentType.SWA
            while cur is not None and cur is not root:
                node_key = cur.key
                if node_key is None:
                    valid_to_cache = False
                    break
                nlen = len(node_key)
                path_rev.append((cur, node_key))
                if fast_path_rev is not None:
                    cds = cur.component_data
                    fast_path_rev.append(
                        (cur, cur.id, node_key, nlen, cds[full_ct], cds[swa_ct])
                    )
                path_len += nlen
                cur = cur.parent
            if cur is not root:
                valid_to_cache = False

    if valid_to_cache and path_len == result.full_kv_hit_length:
        path_rev.reverse()
        if fast_path_rev is not None:
            fast_path_rev.reverse()
        next_child_key = (
            aligned_key.child_key_at(path_len, self.page_size)
            if path_len < aligned_len
            else None
        )
        cache[cache_key] = _CachedMatchPath(
            token_ids_ref=token_ids,
            raw_buf_len=len(token_ids),
            path=tuple(path_rev),
            full_kv_hit_length=path_len,
            next_child_key=next_child_key,
            fast_path=tuple(fast_path_rev) if fast_path_rev is not None else None,
        )
        if len(cache) > _FAST_MATCH_CACHE_MAX_ENTRIES:
            cache.popitem(last=False)

    return result


def hook_specs() -> list[tuple[str, object, HookType]]:
    """Return HookRegistry specs for the lossless radix-match accelerator."""
    return [
        (
            "sglang.srt.mem_cache.common.match_kv_cache",
            zero_copy_match_kv_cache,
            HookType.AROUND,
        ),
        (
            "sglang.srt.mem_cache.common.touch_waiting_prefix",
            zero_copy_touch_waiting_prefix,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.schedule_policy.matched_prefix_len",
            zero_copy_matched_prefix_len,
            HookType.AROUND,
        ),
        (
            "sglang.srt.mem_cache.radix_cache.RadixKey.match_at",
            fast_radix_key_match_at,
            HookType.AROUND,
        ),
        (
            "sglang.srt.mem_cache.unified_cache.unified_tree_core.UnifiedTreeCore.match_prefix",
            fast_unified_tree_match_prefix,
            HookType.AROUND,
        ),
    ]
