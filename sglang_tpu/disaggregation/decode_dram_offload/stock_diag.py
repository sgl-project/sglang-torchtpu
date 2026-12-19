"""Log-only: where the Full KV of the cache tree is held, in tokens.

Why: the offload's counters are flows (pushed, recalled, landed). They do not
     say how much of the pools (device, host, the peer's host) holds the same
     tokens twice, which decides how much prefix the pools hold together.
How: with SGLANG_DRAM_OFFLOAD_STOCK_DIAG=1 (read on the first call) each role
     walks its tree on every wall-clock minute, per rank, and prints one
     "[dram-offload] stock ..." line: the Full-KV tokens on device only, on
     host only and on both. A prefill also prints the tokens of paths that a
     decode holds, as the pusher remembers them, and that are still here
     ("on_decode_*"). That memory can be stale, so every fifth minute each
     role also prints "[dram-offload] pages ..." lines: a fixed one in 128
     sample of its pages, each as a hash of the token path up to the page's
     end and a letter for where it is held (d device only, h host only,
     b both). The same page has the same hash on a prefill and on a decode:
     the samples of two engines at the same minute intersect in the pages
     both hold. Reads tree state only; a walk that fails turns it off.
Remove when: the offload reports its duplicates itself.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from array import array
from typing import Any, Dict, List, Mapping, Optional

logger = logging.getLogger(__name__)

_INTERVAL_S = 60
_KINDS = ("device_only", "host_only", "both", "neither")
_LETTER = {"device_only": "d", "host_only": "h", "both": "b", "neither": "n"}
# The page sample: every this many stock lines, one page in this many, this
# many pages a line.
_PAGES_EVERY = 5
_PAGE_SAMPLE = 128
_PAGES_PER_LINE = 100
_enabled: Optional[bool] = None


def _kind(node: Any) -> str:
    on_device, on_host = not node.evicted, node.backuped
    if on_device and on_host:
        return "both"
    if on_device:
        return "device_only"
    return "host_only" if on_host else "neither"


def tree_stock(
    root: Any, held_by: Optional[Mapping[Any, Any]] = None
) -> Dict[str, int]:
    """Full-KV tokens under ``root`` by where they are held. ``held_by`` maps
    a node to the decodes that hold the path up to it; with it, the tokens of
    such nodes are also counted per kind as ``on_decode_<kind>``."""
    stock = dict.fromkeys(("nodes",) + _KINDS, 0)
    if held_by is not None:
        stock.update(dict.fromkeys((f"on_decode_{kind}" for kind in _KINDS), 0))
    stack = list(root.children.values())
    while stack:
        node = stack.pop()
        stack.extend(node.children.values())
        key = node.key
        tokens = len(key.token_ids) if key is not None else 0
        kind = _kind(node)
        stock["nodes"] += 1
        stock[kind] += tokens
        if held_by is not None and held_by.get(node):
            stock[f"on_decode_{kind}"] += tokens
    return stock


def page_sample(root: Any, page_size: int, one_in: int = _PAGE_SAMPLE) -> List[str]:
    """One page in ``one_in`` of the tree under ``root``, chosen by its hash:
    eight hex digits of the hash of the token path up to the page's end, and a
    letter for where the page's node is held. The hash does not depend on
    where the path is split into nodes."""
    sample = []
    stack = [
        (child, hashlib.blake2b(digest_size=8), 0) for child in root.children.values()
    ]
    while stack:
        node, hasher, pos = stack.pop()
        tokens = node.key.token_ids
        if not isinstance(tokens, array):
            tokens = array("q", tokens)
        letter = _LETTER[_kind(node)]
        start, count = 0, len(tokens)
        while start < count:
            step = min(count - start, page_size - pos % page_size)
            hasher.update(tokens[start : start + step].tobytes())
            start += step
            pos += step
            if pos % page_size == 0:
                digest = hasher.digest()
                if int.from_bytes(digest[:4], "big") % one_in == 0:
                    sample.append(digest[4:].hex() + letter)
        stack.extend((child, hasher.copy(), pos) for child in node.children.values())
    return sample


def log_stock(
    cache: Any, last: List[float], held_by: Optional[Mapping[Any, Any]] = None
) -> None:
    """Print the stock line once in each wall-clock minute, and the page
    sample with every fifth; ``last[0]`` is the minute last printed. The clock
    makes every rank, and both engines, walk in the same minute."""
    global _enabled
    if _enabled is None:
        _enabled = os.environ.get("SGLANG_DRAM_OFFLOAD_STOCK_DIAG") == "1"
    if not _enabled:
        return
    minute = int(time.time()) // _INTERVAL_S
    if minute == last[0]:
        return
    last[0] = minute
    started = time.monotonic()
    try:
        root = cache.tree_core.root_node
        stock = tree_stock(root, held_by)
        stock["host_free"] = int(cache.cache_controller.mem_pool_host.available_size())
        stock["walk_ms"] = int((time.monotonic() - started) * 1000)
        logger.info(
            "[dram-offload] stock minute=%d %s",
            minute,
            " ".join(f"{k}={v}" for k, v in stock.items()),
        )
        if minute % _PAGES_EVERY == 0:
            started = time.monotonic()
            sample = page_sample(root, int(cache.tree_core.page_size), _PAGE_SAMPLE)
            walk_ms = int((time.monotonic() - started) * 1000)
            for at in range(0, max(len(sample), 1), _PAGES_PER_LINE):
                logger.info(
                    "[dram-offload] pages minute=%d one_in=%d walk_ms=%d %s",
                    minute,
                    _PAGE_SAMPLE,
                    walk_ms,
                    " ".join(sample[at : at + _PAGES_PER_LINE]),
                )
    except Exception:  # noqa: BLE001 - a diagnostic must not stop serving
        logger.exception("[dram-offload] stock walk failed; turned off")
        _enabled = False
