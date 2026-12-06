# SPDX-License-Identifier: Apache-2.0
"""Radix tree child keys as bytes (SGLANG_TPU_OPT_RADIX_BYTES_CHILD_KEYS).

Why: a radix tree with pages of more than one token keys each node's children
     by the first page's ids, ``tuple(token_ids[offset:offset + page])``. On a
     K3_PROGRAM engine a page is a logical block (16384 tokens in fp8), and an
     AgentX session's prefix is a chain of single-page nodes (each turn and
     each page-sized prefill chunk inserts the pages it adds), so every match
     builds, hashes (twice) and compares a 16384-int tuple per page: ~0.9 ms a
     page, ~20 ms a match at 377k tokens, two matches (the lpm policy's and
     admission's) between a request's arrival and its prefill.
How: only with SGLANG_TPU_OPT_RADIX_BYTES_CHILD_KEYS set, AROUND
     RadixKey.child_key_at returns the page's ids as native int64 bytes for
     ``page_size > 1`` (bigram keys and single-token pages keep the original).
     Two pages' bytes are equal exactly when their ids are, which is all a
     child dict asks of its keys; every child key (insert, match, split,
     delete) comes from this method, so the tree never mixes the two forms.
     The extra_key / cache_salt namespacing is unchanged.
Upstream seam issue: not filed (sglang's paged radix keys are tuples of ints).
Remove when: sglang keys paged children by bytes or a page hash.
"""

from __future__ import annotations

from array import array
from typing import Any


def page_bytes(token_ids: Any, offset: int, page_size: int) -> bytes:
    """``token_ids[offset:offset + page_size]`` as native int64 bytes."""
    if type(token_ids) is array and token_ids.typecode == "q":
        return memoryview(token_ids)[offset : offset + page_size].tobytes()
    return array("q", token_ids[offset : offset + page_size]).tobytes()


def bytes_child_key_at(original, key: Any, offset: int, page_size: int = 1):
    """AROUND RadixKey.child_key_at."""
    if page_size == 1 or key.is_bigram:
        return original(key, offset, page_size)
    if offset < 0 or offset + page_size > len(key):
        return original(key, offset, page_size)  # raises the IndexError
    plain = page_bytes(key.token_ids, offset, page_size)
    if key.cache_salt is not None:
        return ((key.extra_key, key.cache_salt), plain)
    return plain if key.extra_key is None else (key.extra_key, plain)


def hook_specs() -> list[tuple]:
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_OPT_RADIX_BYTES_CHILD_KEYS.get():
        return []
    return [
        (
            "sglang.srt.mem_cache.radix_cache.RadixKey.child_key_at",
            bytes_child_key_at,
            HookType.AROUND,
        )
    ]
