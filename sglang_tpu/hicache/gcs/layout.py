# SPDX-License-Identifier: Apache-2.0
"""Map KV pages and GC records to GCS object names.

Readers, writers and GC use `GcsStorageLayout` to derive the same paths
without listing objects. Each combination of checkpoint, layout, parallelism
and shard count needs its own `gcs_uri` prefix.

    gs://<bucket>/<namespace>/
      <shard>/                        two decimal digits (00 through 15 by default)
        kv/<key>.bin                  one page per pool and rank suffix
        access/<window>/<server_uuid>-<upload_uuid>  page hashes and pool masks
        gc/claim/<window>             empty object that gives its creator the sweep
        gc/claim/<window>.active      marker present during the sweep
      _probe/<uuid>.bin               temporary object used to check bucket access

Each key starts with a 64-digit hex hash of the prompt prefix through that
page, followed by format and rank information. Windows last
`gcs_gc_interval_sec` seconds and align to the Unix epoch. The window name
is its UTC start time in `YYYYMMDD_HHMMSS` format.
"""

import dataclasses
import re
import zlib
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import NamedTuple

from sglang.srt.mem_cache.hicache_storage import HiCacheFile, PoolName

_PAGE_HASH = re.compile(r"[0-9a-f]{64}")
_OBJECT_SUFFIX = ".bin"
_PROBE_FILENAME = re.compile(r"[0-9a-f]{32}\.bin")
_WINDOW_FORMAT = "%Y%m%d_%H%M%S"


# Stable bits in the on-disk access log.
FULL_MASK = 1 << 0
SWA_MASK = 1 << 1
ALL_POOLS = FULL_MASK | SWA_MASK


class PoolBytes(NamedTuple):
    """Bytes for one page in each pool across distinct rank suffixes."""

    full: int
    swa: int = 0

    def for_mask(self, mask: int) -> int:
        return (self.full if mask & FULL_MASK else 0) + (
            self.swa if mask & SWA_MASK else 0
        )


def _join(*parts: str) -> str:
    """Joins path parts with single slashes, dropping empty parts."""
    return "/".join(p.strip("/") for p in parts if p.strip("/"))


def page_hash_of(name: str) -> str | None:
    """The page hash a key or object basename starts with, or None for any other name.

    One page hash names one logical page: its FULL part, SWA tail and every rank's parts.
    """
    head = name[:64]
    return head if _PAGE_HASH.fullmatch(head) else None


def window_start(unix_seconds: float, interval: int) -> int:
    return int(unix_seconds) // interval * interval


def window_name(start: int) -> str:
    return datetime.fromtimestamp(start, timezone.utc).strftime(_WINDOW_FORMAT)


def parse_window(name: str) -> int | None:
    """The start (Unix seconds) of a window directory or claim name, None for any other."""
    try:
        parsed = datetime.strptime(name, _WINDOW_FORMAT)
    except ValueError:
        return None
    return int(parsed.replace(tzinfo=timezone.utc).timestamp())


def require_storage_format(host_pool) -> None:
    if not getattr(host_pool, "storage_format_tag", None):
        raise ValueError("GCS shared KV pools require a complete storage_format_tag")


class GcsStorageLayout:
    """Defines how KV cache objects are named and organized in GCS.

    FULL and sidecar objects share a page hash and shard. The filename also
    includes the pool format, model and rank suffix. Read format tags at
    path construction time because the backend registers pools later.
    """

    def __init__(self, *, root: str, num_shards: int, storage_config, pools: dict):
        self.root = root.strip("/")
        if not self.root:
            raise ValueError("GCS cache requires a dedicated bucket prefix")
        self.shard_names = tuple(f"{i:02d}" for i in range(num_shards))
        self._pools = pools
        self._page_bytes: dict = {}
        # Use the file backend's suffix rule for both local and reconstructed names.
        HiCacheFile._init_config_suffix(self, storage_config)
        cfg = storage_config
        suffixes = set()
        for tp in range(cfg.tp_size):
            for cp in range(cfg.attn_cp_size):
                other = dataclasses.replace(
                    cfg, tp_rank=tp, attn_cp_rank=cp, dcp_rank=tp % cfg.dcp_size
                )
                holder = SimpleNamespace()
                HiCacheFile._init_config_suffix(holder, other)
                suffixes.add(holder.config_suffix)
        # Replicated MLA ranks share one object.
        self._rank_suffixes = sorted(suffixes)

    def pool_bytes(self) -> PoolBytes:
        """Read fixed page sizes lazily, after host pools have registered."""
        for name, pool in self._pools.items():
            if name not in self._page_bytes:
                size = getattr(pool, "page_nbytes", None)
                if size is None:
                    page = pool.get_dummy_flat_data_page()
                    size = page.numel() * page.element_size()
                self._page_bytes[name] = size * len(self._rank_suffixes)
        return PoolBytes(
            self._page_bytes[PoolName.KV], self._page_bytes.get(PoolName.SWA, 0)
        )

    @staticmethod
    def probe_dir(root: str) -> str:
        return _join(root, "_probe") + "/"

    @classmethod
    def probe_path(cls, root: str, probe_id: str) -> str:
        """The startup probe needs only the namespace, before pools are registered."""
        return cls.probe_dir(root) + probe_id + _OBJECT_SUFFIX

    def is_probe_path(self, name: str) -> bool:
        prefix = self.probe_dir(self.root)
        return (
            name.startswith(prefix)
            and _PROBE_FILENAME.fullmatch(name[len(prefix) :]) is not None
        )

    def shard_name(self, key: str) -> str:
        """Hash only the page hash so every rank and pool uses the same shard."""
        page_hash = page_hash_of(key)
        if page_hash is None:
            return self.shard_names[0]
        index = zlib.crc32(page_hash.encode("ascii")) % len(self.shard_names)
        return self.shard_names[index]

    def access_dir(self, shard: str) -> str:
        return _join(self.root, shard, "access") + "/"

    def access_path(self, shard: str, start: int, writer: str) -> str:
        return _join(self.access_dir(shard), window_name(start), writer)

    def claim_dir(self, shard: str) -> str:
        return _join(self.root, shard, "gc", "claim") + "/"

    def claim_path(self, shard: str, start: int, *, active: bool = False) -> str:
        suffix = ".active" if active else ""
        return _join(self.claim_dir(shard), window_name(start) + suffix)

    def page_path(self, page_hash: str, pool_name=PoolName.KV) -> str:
        """The object path of this rank's page of `pool_name`."""
        directory = self._kv_dir(self.shard_name(page_hash))
        return directory + self._page_filename(page_hash, pool_name, self.config_suffix)

    def page_names(self, page_hash: str) -> tuple:
        """The object paths of one page across every pool and rank: (sidecar pools such as
        SWA, KV). The GC deletes them in this order."""
        directory = self._kv_dir(self.shard_name(page_hash))
        sidecar, full = [], []
        for suffix in self._rank_suffixes:
            for pool_name in self._pools:
                path = directory + self._page_filename(page_hash, pool_name, suffix)
                (full if pool_name == PoolName.KV else sidecar).append(path)
        return sidecar, full

    def _kv_dir(self, shard: str) -> str:
        return _join(self.root, shard, "kv") + "/"

    def _page_filename(self, page_hash: str, pool_name, suffix: str) -> str:
        if pool_name in (None, "__default__", PoolName.KV):
            key = page_hash
        else:
            pool = self._pools.get(pool_name)
            require_storage_format(pool)
            key = f"{page_hash}.{pool_name}.{pool.storage_format_tag}"
        kv_pool = self._pools.get(PoolName.KV)
        require_storage_format(kv_pool)
        return f"{key}.{kv_pool.storage_format_tag}{suffix}{_OBJECT_SUFFIX}"
