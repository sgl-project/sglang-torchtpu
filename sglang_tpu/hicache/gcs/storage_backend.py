# SPDX-License-Identifier: Apache-2.0
"""Native Cloud Storage HiCache adapter."""

import logging
import math
import threading
import time
from typing import List, Optional

import torch

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorage,
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)
from sglang_tpu.envs import envs

from .reaper import (
    BUCKET_SECS,
    LOOKBACK_HOURS,
    RECENT_HOURS,
    SHARD_NAMES,
    GcsReaper,
    bucket_start,
    is_time_bucket_name,
    retention_buckets,
    shard_name,
    time_bucket_name,
)

logger = logging.getLogger(__name__)

_MAX_REMEMBERED_KEYS = 500_000
# One lookup makes a few probe calls in a row. Once it has run this long the bucket is not
# answering, and the rest of the lookup is a miss instead of more waiting. A healthy
# lookup takes milliseconds. The value matches the client's deadline for one probe call.
_LOOKUP_BUDGET_S = 10.0


class HiCacheGCS(HiCacheStorage):
    """Native GCS transport for opaque CPU HiCache pages.

    Cache keys must name immutable model revisions. Identical engines share the
    URI and model name; rank coordinates and each pool's format isolate shards.
    """

    # (transfer, future, is_terminated) of an SWA read the controller already started;
    # set only around the sidecar read of one prefetch operation, on its IO thread.
    staged_swa = None

    def __init__(self, storage_config: HiCacheStorageConfig):
        from .client import (
            get_gcs_client,
            load_gcs_client_extension,
            parse_gcs_uri,
        )

        extra = storage_config.extra_config or {}
        gcs_dir = extra.get("gcs_uri") or ""
        gcs_dir = gcs_dir.replace("{tp_rank}", str(storage_config.tp_rank))
        resolved_gcs = parse_gcs_uri(gcs_dir)
        if resolved_gcs is None:
            raise ValueError("The gcs backend requires a gs:// URI")
        if load_gcs_client_extension() is None:
            raise RuntimeError(
                "The gcs backend requires the sglang_gcs_client Rust extension"
            )
        tp_rank, tp_size, pp_rank, pp_size, model_name, is_mla_model = (
            storage_config.tp_rank,
            storage_config.tp_size,
            storage_config.pp_rank,
            storage_config.pp_size,
            storage_config.model_name,
            storage_config.is_mla_model,
        )
        self._gcs_is_mla = is_mla_model
        self._tp_rank = tp_rank
        self._tp_size = tp_size
        attn_cp_rank = storage_config.attn_cp_rank
        attn_cp_size = storage_config.attn_cp_size
        model_name = "-".join(model_name.split("/")) if model_name else ""
        enable_pp = pp_size > 1
        self.config_suffix = f"_{model_name}"
        if not is_mla_model:
            self.config_suffix += f"_{tp_rank}_{tp_size}"
        if enable_pp:
            self.config_suffix += f"_{pp_size}_{pp_rank}"
        # Under NSA context parallel each CP rank holds a disjoint slice of every
        # page, so give each rank its own file key to avoid a cross-rank write race.
        if attn_cp_size > 1:
            self.config_suffix += f"_cp{attn_cp_rank}_{attn_cp_size}"

        self._bucket, self._root = resolved_gcs
        self._client = get_gcs_client(self._bucket)
        logger.info("HiCache GCS transport: gs://%s/%s", self._bucket, self._root)
        self._read_scratch = threading.local()
        self.gcs_overlap_swa_reads = extra.get("gcs_overlap_swa_reads") is True
        self._init_time_buckets(
            extra, gcs_dir_is_per_rank="{tp_rank}" in (extra.get("gcs_uri") or "")
        )

    def _init_time_buckets(self, extra, *, gcs_dir_is_per_rank):
        def positive_int(name, default):
            value = extra.get(name, default)
            if type(value) is not int or value < 1:
                raise ValueError(f"GCS {name} must be a positive integer")
            return value

        self._time_bucket_secs = positive_int("time_bucket_secs", BUCKET_SECS)
        if self._time_bucket_secs % 3600:
            raise ValueError("GCS time_bucket_secs must be a multiple of 3600")
        recent_hours = positive_int("lookup_recent_hours", RECENT_HOURS)
        lookback_hours = positive_int("lookup_lookback_hours", LOOKBACK_HOURS)
        self._recent_buckets = math.ceil(recent_hours * 3600 / self._time_bucket_secs)
        self._retention_buckets = retention_buckets(
            lookback_hours * 3600, self._time_bucket_secs, self._recent_buckets
        )
        self._now = time.time
        self._monotonic = time.monotonic
        # Deadline of the lookup that runs on the current thread.
        self._lookup = threading.local()
        # Bucket that holds each key found by the last lookup; reads go straight there.
        self._time_bucket_by_key = {}
        self._reaper = None
        # The reaper deletes whole buckets under the root, so the prefix must be
        # dedicated to this deployment. SGLANG_TPU_HICACHE_GCS_MAX_GB is the total for
        # all ranks and servers sharing the prefix. The capacity is a project quota, so
        # there is no default: 0 means no limit and no reaper.
        max_gb = envs.SGLANG_TPU_HICACHE_GCS_MAX_GB.get()
        if max_gb < 0:
            raise ValueError(
                "SGLANG_TPU_HICACHE_GCS_MAX_GB must be set when GCS L3 is enabled: the "
                "total capacity of the GCS cache in GiB (the zonal-bucket quota of the project "
                "and zone), or 0 for no limit and no reaper."
            )
        max_bytes = max_gb * 2**30
        if gcs_dir_is_per_rank:
            # Each rank reaps its own prefix, so each gets its share of the total.
            max_bytes //= self._tp_size
        if max_bytes and self._root and (gcs_dir_is_per_rank or self._tp_rank == 0):
            self._reaper = GcsReaper(
                client=self._client,
                root=self._root,
                max_bytes=max_bytes,
                bucket_secs=self._time_bucket_secs,
                now=lambda: self._now(),
            )
            self._reaper.start()

    def close(self):
        if self._reaper is not None:
            self._reaper.stop()

    def register_mem_host_pool_v2(self, host_pool, host_pool_name):
        if self._gcs_is_mla and host_pool_name != PoolName.KV:
            raise ValueError("GCS HiCache does not yet support MLA sidecar pools")
        self._require_storage_format(host_pool)
        return super().register_mem_host_pool_v2(host_pool, host_pool_name)

    def staging_pages(self, pool, count):
        # Only used for synchronous native reads into temporary CPU pages.
        # The caller copies successful pages into the DMA pool before the next call.
        scratch = self._read_scratch
        if getattr(scratch, "pool", None) is not pool or len(scratch.pages) < count:
            sample = pool.get_dummy_flat_data_page()
            slab = sample.new_empty((count, *sample.shape))
            scratch.pages = list(slab.unbind())
            scratch.pool = pool
        return scratch.pages[:count]

    @staticmethod
    def _cpu_buffers(keys, tensors):
        if tensors is None or len(keys) != len(tensors):
            raise ValueError("GCS keys and CPU buffers must have equal lengths")
        if any(
            not isinstance(t, torch.Tensor) or t.device.type != "cpu" for t in tensors
        ):
            raise ValueError("GCS pointer I/O requires CPU tensors")
        return [t.contiguous() for t in tensors]

    def _read_flags(self, suffixed, read):
        """Runs one native read batch; any failure is a miss for every key."""
        try:
            flags = read([self._gcs_object_key(k) for k in suffixed])
            if len(flags) != len(suffixed):
                raise RuntimeError("Rust GCS returned an incomplete read batch")
        except Exception as exc:
            logger.warning("GCS HiCache read failed: %s", exc)
            flags = [False] * len(suffixed)
        return flags

    def batch_get(self, keys, target_locations, target_sizes=None):
        buffers = self._cpu_buffers(keys, target_locations)
        if not keys:
            return []
        suffixed = [self._get_suffixed_key(k) for k in keys]
        flags = self._read_flags(
            suffixed,
            lambda object_keys: self._client.batch_read_into_ptrs(
                object_keys,
                [t.data_ptr() for t in buffers],
                [t.numel() * t.element_size() for t in buffers],
            ),
        )
        results = []
        for target, buf, ok in zip(target_locations, buffers, flags):
            if ok and target.data_ptr() != buf.data_ptr():
                target.copy_(buf)
            results.append(target if ok else None)
        return results

    def batch_get_direct(self, pool, keys, host_indices):
        """Reads pages straight into ``pool``'s host pages; one flag per key.

        Returns None when the staged copy must be used instead: the feature is off, the
        pool cannot expose its pages (see
        ``direct_read_target``), or ``host_indices`` are not whole allocated pages.

        Contract: the pages are owned by the calling operation, which has not published
        them, and no other thread touches them until this returns. A False page may be
        partly written, so the caller must treat only True pages as valid, and may publish
        only the leading run of them.
        """
        page_size = pool.page_size
        target_of = getattr(pool, "direct_read_target", None)
        if (
            not keys
            or target_of is None
            or host_indices is None
            or host_indices.device.type != "cpu"
            or host_indices.numel() != len(keys) * page_size
        ):
            return None
        try:
            target = target_of(host_indices.reshape(-1, page_size)[:, 0].tolist())
        except (ValueError, IndexError):
            return None
        if target is None:
            return None
        page_ids, (bases, sizes, num_blocks) = target
        suffixed = [self._get_suffixed_key(k) for k in keys]
        flags = self._read_flags(
            suffixed,
            lambda object_keys: self._client.batch_read_into_pages(
                object_keys, page_ids, bases, sizes, num_blocks
            ),
        )
        return flags

    def get(self, key, target_location, target_sizes=None):
        return self.batch_get([key], [target_location], target_sizes)[0]

    def _write_buffers(self, keys, values):
        buffers = self._cpu_buffers(keys, values)
        if not keys:
            return []
        suffixed = [self._get_suffixed_key(k) for k in keys]
        bucket = time_bucket_name(self._now(), self._time_bucket_secs)
        try:
            flags = self._client.batch_write_from_ptrs(
                [self._gcs_object_key(k, bucket) for k in suffixed],
                [t.data_ptr() for t in buffers],
                [t.numel() * t.element_size() for t in buffers],
            )
            if len(flags) != len(keys):
                raise RuntimeError("Rust GCS returned an incomplete write batch")
        except Exception as exc:
            logger.warning("GCS HiCache write failed: %s", exc)
            flags = [False] * len(keys)
        else:
            if not all(flags):
                logger.warning(
                    "GCS HiCache wrote %d of %d pages", sum(flags), len(flags)
                )
            for key, ok in zip(suffixed, flags):
                if ok:
                    self._remember_bucket(key, bucket)
        return flags

    def batch_set(self, keys, values=None, target_locations=None, target_sizes=None):
        return all(self._write_buffers(keys, values))

    def set(self, key, value=None, target_location=None, target_sizes=None):
        return self.batch_set([key], [value])

    def _collect_existing_component_keys(self, keys, pool_transfers=None):
        """Returns the stored objects among those a lookup needs, and whether the lookup
        probed every window of the stored FULL prefix.

        A full hit probes only the last window, so it knows nothing about shorter
        prefixes. Every other lookup probes each window up to the first missing page.
        """
        windows_known = True
        if (
            pool_transfers
            and len(pool_transfers) == 1
            and pool_transfers[0].hit_policy == PoolHitPolicy.TRAILING_PAGES
        ):
            transfer = pool_transfers[0]
            window = len(transfer.keys) if transfer.keys else 1
            start = max(0, len(keys) - window)
            full = [self._get_component_key(key, PoolName.KV) for key in keys]
            tail = [self._get_component_key(key, transfer.name) for key in keys[start:]]
            # A stored first page, last page and SWA tail in one bucket mean a full hit:
            # pages are written in order, so the pages between them share that bucket.
            # A failed write can leave a hole below, which is safe here because a
            # short hybrid read is recomputed.
            probe = [full[0], full[-1]] + tail
            found = self._existing_gcs_components(probe)
            if full[0] not in found:
                # No first page in any bucket, so no prefix: a prompt that was never
                # stored is settled here, without probing every page.
                return set(), True
            if found == set(probe):
                last_bucket = self._time_bucket_by_key.get(full[-1])
                if (
                    last_bucket is not None
                    and last_bucket == self._time_bucket_by_key.get(full[0])
                ):
                    for name in full:
                        self._remember_bucket(name, last_bucket)
                    return {f"{key}.bin" for key in full + tail}, False
            existing = self._existing_gcs_components(full + tail)
            # A full hit needs only the last window. For a partial hit, the
            # caller searches earlier windows up to the first missing KV page.
            end = next(
                (i for i, name in enumerate(full) if name not in existing), len(keys)
            )
            full_hit = end == len(keys) and all(name in existing for name in tail)
            windows_known = not full_hit
            if start and end and not full_hit:
                earlier = [
                    self._get_component_key(key, transfer.name)
                    for key in keys[: min(start, end)]
                ]
                # The controller writes a page's SWA window just before its FULL page,
                # or later with a descendant, so it is never in an hour before the one
                # that precedes the FULL page's.
                oldest = {
                    swa: self._time_bucket_by_key.get(kv, "")
                    for swa, kv in zip(earlier, full)
                }
                existing.update(
                    self._existing_gcs_components(earlier, sparse=True, oldest=oldest)
                )
        else:
            names = {PoolName.KV} | {t.name for t in pool_transfers or []}
            existing = self._existing_gcs_components(
                [
                    self._get_component_key(k, name)
                    for name in sorted(names)
                    for k in keys
                ]
            )
        return {f"{key}.bin" for key in existing}, windows_known

    def _existing_gcs_components(self, suffixed, *, sparse=False, oldest=None):
        if not suffixed:
            return set()
        try:
            found = self._locate(suffixed, sparse=sparse, oldest=oldest)
        except Exception as exc:
            logger.warning("GCS HiCache lookup failed: %s", exc)
            return set()
        for key, bucket in found.items():
            self._remember_bucket(key, bucket)
        return set(found)

    def _remember_bucket(self, suffixed, bucket):
        if len(self._time_bucket_by_key) >= _MAX_REMEMBERED_KEYS:
            self._time_bucket_by_key.clear()
        self._time_bucket_by_key[suffixed] = bucket

    def _probe(self, suffixed, buckets, oldest=None):
        """Maps each key to the newest of `buckets` that holds it, in one parallel batch.

        A key is not probed in buckets more than one older than `oldest[key]`."""
        now = self._now()
        oldest = oldest or {}
        pairs = [
            (k, b)
            for k in suffixed
            for b in buckets
            if not oldest.get(k)
            or bucket_start(b, now)
            >= bucket_start(oldest[k], now) - self._time_bucket_secs
        ]
        if not pairs:
            return {}
        if self._monotonic() > getattr(self._lookup, "deadline", math.inf):
            raise TimeoutError("the lookup ran out of time")
        flags = self._client.batch_exists(
            [self._gcs_object_key(k, b) for k, b in pairs]
        )
        if len(flags) != len(pairs):
            raise RuntimeError("Rust GCS returned an incomplete existence batch")
        found = {}
        for (key, bucket), ok in zip(pairs, flags):
            if ok and key not in found:
                found[key] = bucket
        return found

    def _locate(self, suffixed, *, sparse=False, oldest=None):
        """Finds the bucket of each stored key.

        The newest `lookup_recent_hours` of buckets are probed for every key in one batch. Missing
        keys fall back to the older buckets within retention through the first missing key
        only: a gap ends the contiguous prefix a caller can use. `sparse` keys (SWA windows
        at node ends) have no such order, so all of them are probed in the older buckets.
        """
        names = [
            time_bucket_name(
                self._now() - i * self._time_bucket_secs, self._time_bucket_secs
            )
            for i in range(self._retention_buckets)
        ]
        recent, older = names[: self._recent_buckets], names[self._recent_buckets :]
        found = self._probe(suffixed, recent)
        pending = [k for k in suffixed if k not in found]
        if sparse and older:
            found.update(self._probe(pending, older, oldest))
            return found
        while pending and older:
            hit = self._probe(pending[:1], older)
            if not hit:
                break
            found.update(hit)
            found.update(self._probe(pending[1:], [hit[pending[0]]]))
            pending = [k for k in pending if k not in found]
        return found

    def stage_swa_read(self, transfer):
        # Staged pools: detached buffers survive the worker until the caller decides whether
        # FULL succeeded and the SWA tail may be installed. Direct pools: pending is empty and
        # the worker fills this operation's own unpublished pages; the caller joins it first.
        pending = []
        results = self._gcs_batch_io_v2([transfer], write=False, pending=pending)
        return results, pending

    def _gcs_batch_io_v2(self, transfers, *, write, pending=None):
        if not write and len(transfers) == 1 and transfers[0].keys:
            # Read in place: nothing is staged, so a speculative read has nothing to install.
            transfer = transfers[0]
            flags = self.batch_get_direct(
                self.registered_pools[transfer.name],
                [self._pool_page_key(transfer.name, key) for key in transfer.keys],
                transfer.host_indices,
            )
            if flags is not None:
                return {transfer.name: flags}
        results = {}
        keys, buffers, slots = [], [], []
        for transfer in transfers:
            page_keys = transfer.keys or []
            results[transfer.name] = [False] * len(page_keys)
            pool = self.registered_pools[transfer.name]
            indices = transfer.host_indices
            page_size = pool.page_size
            if (
                indices is None
                or indices.device.type != "cpu"
                or indices.numel() != len(page_keys) * page_size
            ):
                continue
            offsets = indices.reshape(-1, page_size)[:, 0].tolist()
            for i, (key, offset) in enumerate(zip(page_keys, offsets)):
                if offset < 0 or offset % page_size:
                    continue
                # A read lands in a detached page first: a failed read must not touch the
                # pool, and a speculative one is installed only if its caller says so.
                buf = (
                    pool.get_data_page(offset, flat=True)
                    if write
                    else pool.get_dummy_flat_data_page()
                )
                keys.append(self._pool_page_key(transfer.name, key))
                buffers.append(buf)
                slots.append((transfer.name, i, pool, offset))
        if write:
            flags = self._write_buffers(keys, buffers)
        else:
            flags = [x is not None for x in self.batch_get(keys, buffers)]
        for (name, i, pool, offset), buf, ok in zip(slots, buffers, flags):
            if ok and not write:
                if pending is None:
                    pool.set_from_flat_data_page(offset, buf)
                else:
                    pending.append((pool, offset, buf))
            results[name][i] = ok
        return results

    def batch_get_v2(self, transfers, extra_info=None):
        staged = self.staged_swa
        if (
            staged is not None
            and len(transfers) == 1
            and staged[0].keys == transfers[0].keys
            and staged[0].host_indices is transfers[0].host_indices
        ):
            transfer, future, is_terminated = staged
            flags, pending = future.result()
            if is_terminated():
                return {}
            for pool, offset, buf in pending:
                pool.set_from_flat_data_page(offset, buf)
            return flags
        return self._gcs_batch_io_v2(transfers, write=False)

    def batch_set_v2(self, transfers, extra_info=None):
        return self._gcs_batch_io_v2(transfers, write=True)

    @staticmethod
    def _require_storage_format(host_pool):
        if not getattr(host_pool, "storage_format_tag", None):
            raise ValueError(
                "GCS shared KV pools require a complete storage_format_tag"
            )

    def register_mem_pool_host(self, mem_pool_host):
        self.register_mem_host_pool_v2(mem_pool_host, PoolName.KV)
        super().register_mem_pool_host(mem_pool_host)

    def _get_suffixed_key(self, key: str) -> str:
        pool = getattr(self, "registered_pools", {}).get(PoolName.KV)
        self._require_storage_format(pool)
        return f"{key}.{pool.storage_format_tag}{self.config_suffix}"

    def _get_component_key(self, key: str, component_name: Optional[str] = None) -> str:
        if component_name is None or component_name in ("__default__", PoolName.KV):
            return self._get_suffixed_key(key)
        return self._get_suffixed_key(self._pool_page_key(component_name, key))

    def _gcs_object_key(self, suffixed: str, bucket: Optional[str] = None) -> str:
        """`<root>/<shard>/<time bucket>/<key>.bin`; reads default to the bucket last found."""
        bucket = bucket or self._time_bucket_by_key.get(suffixed)
        bucket = bucket or time_bucket_name(self._now(), self._time_bucket_secs)
        return "/".join(
            filter(None, (self._root, shard_name(suffixed), bucket, f"{suffixed}.bin"))
        )

    def _pool_page_key(self, pool_name: str, key: str) -> str:
        if pool_name == PoolName.KV:
            return key
        pool = getattr(self, "registered_pools", {}).get(pool_name)
        self._require_storage_format(pool)
        return f"{key}.{pool_name}.{pool.storage_format_tag}"

    def batch_exists_v2(
        self,
        keys: List[str],
        pool_transfers: Optional[List[PoolTransfer]] = None,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> PoolTransferResult:
        self._lookup.deadline = self._monotonic() + _LOOKUP_BUDGET_S
        existing_files, windows_known = self._collect_existing_component_keys(
            keys, pool_transfers
        )

        def has_component(page_idx: int, name: str) -> bool:
            return (
                f"{self._get_component_key(keys[page_idx], name)}.bin" in existing_files
            )

        # Longest contiguous KV prefix present in storage.
        kv_pages = next(
            (
                i
                for i in range(len(keys))
                if f"{self._get_component_key(keys[i])}.bin" not in existing_files
            ),
            len(keys),
        )

        hit_count: dict[str, int] = {PoolName.KV: kv_pages} if kv_pages else {}
        # Prefix lengths, in pages, that every pool can restore.
        restorable = list(range(1, kv_pages + 1))

        for transfer in pool_transfers or []:
            if not restorable:
                break
            name = transfer.name
            stored = [has_component(i, name) for i in range(kv_pages)]
            if transfer.hit_policy == PoolHitPolicy.ALL_PAGES:
                boundary = next((i for i, ok in enumerate(stored) if not ok), kv_pages)
                served = set(range(1, boundary + 1))
            else:  # trailing_pages: the whole window that ends at the prefix
                window = len(transfer.keys or ()) or 1
                served = {
                    end
                    for end in range(1, kv_pages + 1)
                    if all(stored[max(0, end - window) : end])
                }
                boundary = max(served, default=0)
            if boundary:
                hit_count[name] = boundary
            restorable = [pages for pages in restorable if pages in served]

        final_pages = restorable[-1] if restorable else 0
        # Each rank holds its own shard, so core intersects these lengths across ranks. A
        # full hit leaves them out: core then assumes every shorter prefix restores too,
        # which lets it settle on the longest length a rank with a partial hit reports.
        return PoolTransferResult(
            final_pages, hit_count, restorable if windows_known else None
        )

    def exists(self, key: str) -> bool:
        return self.batch_exists([key]) == 1

    def batch_exists(
        self, keys: List[str], extra_info: Optional[HiCacheStorageExtraInfo] = None
    ) -> int:
        if not keys:
            return 0
        self._lookup.deadline = self._monotonic() + _LOOKUP_BUDGET_S
        suffixed = [self._get_suffixed_key(k) for k in keys]
        # No last-page shortcut: the scheduler commits to this length before it reads,
        # so a hole left by a partial write batch would fail the request.
        existing = self._existing_gcs_components(suffixed)
        return next((i for i, k in enumerate(suffixed) if k not in existing), len(keys))

    def clear(self) -> bool:
        """Deletes this namespace's page objects; other objects under the prefix stay."""
        try:
            if not self._root:
                logger.error("Refusing to clear GCS HiCache at a bucket root")
                return False
            pools = getattr(self, "registered_pools", {})
            suffixes = [self._get_component_key("", name) + ".bin" for name in pools]
            doomed = []
            root = self._root.rstrip("/") + "/"
            for shard in SHARD_NAMES:
                for bucket_dir in self._client.list_dirs(f"{root}{shard}/"):
                    bucket = bucket_dir.rstrip("/").rsplit("/", 1)[-1]
                    if is_time_bucket_name(bucket):
                        pref = f"{root}{shard}/{bucket}/"
                        doomed += self._page_objects_under(pref, suffixes)
            deleted = self._client.batch_delete(doomed)
            if deleted != len(doomed):
                logger.error(
                    "GCS HiCache clear deleted %d of %d pages", deleted, len(doomed)
                )
                return False
            self._time_bucket_by_key.clear()
            return True
        except Exception:
            logger.exception("Failed to clear GCS HiCache pages")
            return False

    def _page_objects_under(self, pref, suffixes):
        found = []
        for name in self._client.list_objects(pref):
            if not name.startswith(pref):
                continue
            filename = name[len(pref) :]
            if "/" in filename:
                continue
            for suffix in suffixes:
                if not filename.endswith(suffix):
                    continue
                page_hash = filename[: -len(suffix)]
                # Content-addressed KV pages use a SHA256 token-chain hash.
                if len(page_hash) == 64 and all(
                    c in "0123456789abcdef" for c in page_hash
                ):
                    found.append(name)
                    break
        return found
