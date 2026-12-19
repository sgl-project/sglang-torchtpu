"""Log-only: where the Full KV of the cache tree is held, in tokens.

Why: the offload's counters are flows (pushed, recalled, landed). They do not
     say how much of the pools (device, host, the peer's host) holds the same
     tokens twice, which decides how much prefix the pools hold together.
How: with SGLANG_DRAM_OFFLOAD_STOCK_DIAG=1 (read on the first call) each role
     walks its tree once a minute per rank and prints one
     "[dram-offload] stock ..." line: the Full-KV tokens on device only, on
     host only and on both. A prefill also prints the tokens of paths that a
     decode holds, as the pusher remembers them, and that are still here
     ("on_decode_*"): a path the prefill has dropped is not in its tree, so
     the decode's own "host_only" is the total the decodes hold. Reads tree
     state only; a walk that fails turns the diagnostic off.
Remove when: the offload reports its duplicates itself.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Mapping, Optional

logger = logging.getLogger(__name__)

_INTERVAL_S = 60.0
_KINDS = ("device_only", "host_only", "both", "neither")
_enabled: Optional[bool] = None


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
        on_device, on_host = not node.evicted, node.backuped
        if on_device and on_host:
            kind = "both"
        elif on_device:
            kind = "device_only"
        elif on_host:
            kind = "host_only"
        else:
            kind = "neither"
        stock["nodes"] += 1
        stock[kind] += tokens
        if held_by is not None and held_by.get(node):
            stock[f"on_decode_{kind}"] += tokens
    return stock


def log_stock(
    cache: Any, last: List[float], held_by: Optional[Mapping[Any, Any]] = None
) -> None:
    """Print the stock line if a minute has passed since ``last[0]``."""
    global _enabled
    if _enabled is None:
        _enabled = os.environ.get("SGLANG_DRAM_OFFLOAD_STOCK_DIAG") == "1"
    if not _enabled:
        return
    now = time.monotonic()
    if now - last[0] < _INTERVAL_S:
        return
    last[0] = now
    try:
        stock = tree_stock(cache.tree_core.root_node, held_by)
        stock["host_free"] = int(cache.cache_controller.mem_pool_host.available_size())
    except Exception:  # noqa: BLE001 - a diagnostic must not stop serving
        logger.exception("[dram-offload] stock walk failed; turned off")
        _enabled = False
        return
    stock["walk_ms"] = int((time.monotonic() - now) * 1000)
    logger.info(
        "[dram-offload] stock %s", " ".join(f"{k}={v}" for k, v in stock.items())
    )
