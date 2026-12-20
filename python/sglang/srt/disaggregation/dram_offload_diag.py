"""Log-only: where the Full KV of the cache tree is held, in tokens.

Why: the decode-DRAM offload's counters are flows (pushed, recalled, landed).
     They do not say how much of the pools (device, host, the peer's host)
     holds the same tokens twice, which decides how much prefix the pools hold
     together, nor how long a recall or a push is in flight.
How: with SGLANG_DRAM_OFFLOAD_STOCK_DIAG=1 (read on the first call) each role
     walks its tree on every wall-clock minute, per rank, and prints one
     "[dram-offload] stock ..." line: the Full-KV tokens on device only, on
     host only and on both. A prefill also prints the tokens of paths that a
     decode holds, as the pusher remembers them, and that are still here
     ("on_decode_*"). That memory can be stale, so every fifth minute each
     role also prints "[dram-offload] pages ..." lines: a fixed one in 128
     sample of its pages, each as a hash of the token path up to the page's
     end, a letter for where it is held (d device only, h host only, b both)
     and a character for how long ago its node was last used (see _age). The
     same page has the same hash on a prefill and on a decode: the samples of
     two engines at the same minute intersect in the pages both hold.
     The stock line also carries, summed since start, the seconds that the
     offload's transfers were in flight ("*_s": transfers times seconds), so
     the mean time of one is the growth of that sum over the growth of the
     matching counter. Reads state only; a walk that fails turns it off.
     It lives outside sglang_tpu, whose sources are the compile cache key: a
     run with the switch on executes the same compiled programs as one without.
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
# Upper bounds, in seconds, of the age characters "0".."3"; older is "4".
_AGE_BOUNDS_S = (60, 300, 900, 2700)


class _State:
    """Of one scheduler process."""

    enabled: Optional[bool] = None
    minute = 0
    # time.monotonic() of the previous call, and the transfers-times-seconds
    # sums by name.
    at: Optional[float] = None

    def __init__(self) -> None:
        self.in_flight_s: Dict[str, float] = {}


_state = _State()


def _kind(node: Any) -> str:
    on_device, on_host = not node.evicted, node.backuped
    if on_device and on_host:
        return "both"
    if on_device:
        return "device_only"
    return "host_only" if on_host else "neither"


def _age(node: Any, now: Optional[float]) -> str:
    """How long ago ``node`` was last used: "0" under a minute, "1" under 5,
    "2" under 15, "3" under 45, "4" longer; "v" for a node marked as the next
    victim (a stamp below every clock reading); "-" when unknown."""
    stamp = getattr(node, "last_access_time", None)
    if now is None or stamp is None:
        return "-"
    if stamp < 0:
        return "v"
    age = now - stamp
    for char, bound in enumerate(_AGE_BOUNDS_S):
        if age < bound:
            return str(char)
    return str(len(_AGE_BOUNDS_S))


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


def page_sample(
    root: Any, page_size: int, one_in: int, now: Optional[float] = None
) -> List[str]:
    """One page in ``one_in`` of the tree under ``root``, chosen by its hash:
    eight hex digits of the hash of the token path up to the page's end, a
    letter for where the page's node is held, and its node's age character at
    ``now`` (a time.monotonic() reading). The hash does not depend on where
    the path is split into nodes."""
    sample = []
    stack = [
        (child, hashlib.blake2b(digest_size=8), 0) for child in root.children.values()
    ]
    while stack:
        node, hasher, pos = stack.pop()
        tokens = node.key.token_ids
        if not isinstance(tokens, array):
            tokens = array("q", tokens)
        suffix = _LETTER[_kind(node)] + _age(node, now)
        start, count = 0, len(tokens)
        while start < count:
            step = min(count - start, page_size - pos % page_size)
            hasher.update(tokens[start : start + step].tobytes())
            start += step
            pos += step
            if pos % page_size == 0:
                digest = hasher.digest()
                if int.from_bytes(digest[:4], "big") % one_in == 0:
                    sample.append(digest[4:].hex() + suffix)
        stack.extend((child, hasher.copy(), pos) for child in node.children.values())
    return sample


def _in_flight(extension: Any) -> Dict[str, int]:
    """The offload's transfers in flight now, by name: a prefill's recalls
    asked for ("pull") and of those the ones being read ("pull_read"), and its
    pushes ("push"); a decode's landings ("landing") and open offers
    ("offer")."""
    if extension is None:
        return {}
    recall = getattr(extension, "recall", None)
    if recall is not None:
        plans = list(recall._plans.values())
        return {
            "pull": len(plans),
            "pull_read": sum(1 for plan in plans if plan.started),
            "push": len(extension.push._pushes),
        }
    return {
        "landing": len(extension.landing._landings),
        "offer": len(extension.source.offers),
    }


_PROCESS_MEMORY_FIELDS = {
    "RssAnon": "rss_anon_mb",
    "RssFile": "rss_file_mb",
    "RssShmem": "rss_shmem_mb",
}


def process_memory_mb(path: str = "/proc/self/status") -> Dict[str, int]:
    """This process's resident memory by kind, in MiB: what a rank holds on
    the host beside its KV pool. Empty where the file cannot be read."""
    out: Dict[str, int] = {}
    try:
        with open(path) as status:
            for line in status:
                key, _, rest = line.partition(":")
                name = _PROCESS_MEMORY_FIELDS.get(key)
                if name is not None:
                    out[name] = int(rest.split()[0]) // 1024
    except (OSError, ValueError, IndexError):
        return {}
    return out


def log_stock(
    cache: Any,
    state: _State,
    held_by: Optional[Mapping[Any, Any]] = None,
) -> None:
    """Print the stock line once in each wall-clock minute, and the page
    sample with every fifth; ``state.minute`` is the minute last printed. The
    clock makes every rank, and both engines, walk in the same minute."""
    minute = int(time.time()) // _INTERVAL_S
    if minute == state.minute:
        return
    state.minute = minute
    started = time.monotonic()
    root = cache.tree_core.root_node
    stock: Dict[str, Any] = tree_stock(root, held_by)
    stock["host_free"] = int(cache.cache_controller.mem_pool_host.available_size())
    stock["walk_ms"] = int((time.monotonic() - started) * 1000)
    for name, seconds in state.in_flight_s.items():
        stock[f"{name}_s"] = int(seconds)
    stock.update(process_memory_mb())
    logger.info(
        "[dram-offload] stock minute=%d %s",
        minute,
        " ".join(f"{k}={v}" for k, v in stock.items()),
    )
    if minute % _PAGES_EVERY:
        return
    started = time.monotonic()
    sample = page_sample(root, int(cache.tree_core.page_size), _PAGE_SAMPLE, started)
    walk_ms = int((time.monotonic() - started) * 1000)
    for at in range(0, max(len(sample), 1), _PAGES_PER_LINE):
        logger.info(
            "[dram-offload] pages minute=%d one_in=%d walk_ms=%d %s",
            minute,
            _PAGE_SAMPLE,
            walk_ms,
            " ".join(sample[at : at + _PAGES_PER_LINE]),
        )


def log_dram_offload_diag(scheduler: Any, state: Optional[_State] = None) -> None:
    """Once per scheduler loop iteration; does nothing without the switch."""
    state = _state if state is None else state
    if state.enabled is None:
        state.enabled = os.environ.get("SGLANG_DRAM_OFFLOAD_STOCK_DIAG") == "1"
    if not state.enabled:
        return
    try:
        cache = scheduler.tree_cache
        controller = getattr(cache, "cache_controller", None)
        if controller is None:
            return
        extension = getattr(controller, "decode_dram_extension", None)
        now = time.monotonic()
        if state.at is not None:
            for name, count in _in_flight(extension).items():
                state.in_flight_s[name] = state.in_flight_s.get(name, 0.0) + count * (
                    now - state.at
                )
        state.at = now
        push = getattr(extension, "push", None)
        log_stock(cache, state, None if push is None else push._held_by)
    except Exception:  # noqa: BLE001 - a diagnostic must not stop serving
        logger.exception("[dram-offload] stock walk failed; turned off")
        state.enabled = False
