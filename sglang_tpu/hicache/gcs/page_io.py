# SPDX-License-Identifier: Apache-2.0
"""Transfer KV pages between host buffers and GCS.

`GcsStorageLayout` maps each `(page_hash, pool_name)` pair to an object path.
"""

from itertools import chain, repeat
from typing import Callable, Sequence

import torch

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang_tpu.tpu_dma_hicache import DirectReadTarget, HostPageLayout

from .layout import GcsStorageLayout
from .metrics import GcsMetrics
from .stats import GcsStats


class PageIO:
    """Restore KV pages from GCS to host RAM and back them up from host RAM to GCS."""

    def __init__(
        self,
        *,
        client,
        layout: GcsStorageLayout,
        pools: dict,
        stats: GcsStats,
        record_access: Callable,
        metrics: GcsMetrics | None = None,
    ):
        self._client = client
        self._layout = layout
        self._pools = pools
        self._stats = stats
        self._metrics = metrics
        self._record_access = record_access

    def read(self, pages, target_locations):
        """Read pages from GCS into host RAM. Return each target or None on failure."""
        buffers = self._prepare_cpu_buffers(pages, target_locations)
        if not pages:
            return []
        pointers = [buf.data_ptr() for buf in buffers]
        sizes = [buf.numel() * buf.element_size() for buf in buffers]
        success_mask = self._read_pages(
            pages,
            sizes,
            lambda paths: self._client.batch_read_into_ptrs(paths, pointers, sizes),
        )
        results = []
        for target, buf, ok in zip(target_locations, buffers, success_mask):
            if ok and target.data_ptr() != buf.data_ptr():
                target.copy_(buf)
            results.append(target if ok else None)
        return results

    def read_direct(self, pool, page_hashes, host_indices, pool_name=PoolName.KV):
        """Read GCS objects directly into reserved host RAM, returning per-page read success.

        Returns None when the pages cannot be read in place: the pool cannot expose its
        pages (see ``direct_read_target``), or ``host_indices`` are not whole allocated pages.

        Contract: the pages are owned by the calling operation, which has not published
        them, and no other thread touches them until this returns. A False page may be
        partly written, so the caller must treat only True pages as valid, and may publish
        only the leading run of them.
        """
        target = self._direct_target(pool, page_hashes, host_indices)
        if target is None:
            return None
        return self._read_pages(
            [(h, pool_name) for h in page_hashes],
            repeat(sum(target[2])),
            lambda paths: self._client.batch_read_into_pages(paths, *target),
        )

    def batch_read_full_and_swa(self, pool, hashes, indices, pool_request):
        """Restore FULL and SWA from GCS into reserved host RAM in one batch."""
        full = self._direct_target(pool, hashes, indices)
        if full is None:
            return None
        tail = self._direct_target(
            self._pools[PoolName.SWA], pool_request.keys, pool_request.host_indices
        )
        if tail is None:
            return None
        pages = [(h, PoolName.KV) for h in hashes]
        pages.extend((h, PoolName.SWA) for h in pool_request.keys)
        success_mask = self._read_pages(
            pages,
            chain(repeat(sum(full[2]), len(hashes)), repeat(sum(tail[2]))),
            lambda paths: self._client.batch_read_into_page_groups(paths, [full, tail]),
        )
        return success_mask[: len(hashes)], success_mask[len(hashes) :]

    def write(self, pages, values):
        """Write pages from host RAM to GCS, returning per-page write success."""
        buffers = self._prepare_cpu_buffers(pages, values)
        if not pages:
            return []
        paths = self._paths(pages)
        # Only TP rank zero records access. Another rank may have written this
        # page even if the local write fails or the object already exists.
        self._record_access(pages)
        try:
            success_mask = self._client.batch_write_from_ptrs(
                paths,
                [t.data_ptr() for t in buffers],
                [t.numel() * t.element_size() for t in buffers],
            )
        except Exception as exc:
            self._stats.record_failure("write", exc, pages)
            return [False] * len(pages)
        self._stats.record_write(pages, success_mask)
        return success_mask

    def restore(self, pool_requests: Sequence[PoolTransfer]):
        """Restore pages from GCS to host RAM, returning per-pool success masks.

        Read a single eligible pool in place. Otherwise stage the batch and
        copy only successfully restored pages into their reserved host slots.
        """
        if len(pool_requests) == 1 and pool_requests[0].keys:
            pool_request = pool_requests[0]
            success_mask = self.read_direct(
                self._pools[pool_request.name],
                pool_request.keys,
                pool_request.host_indices,
                pool_name=pool_request.name,
            )
            if success_mask is not None:
                return {pool_request.name: success_mask}

        pages, slots, results = self._prepare_pages(pool_requests)
        buffers = [pool.get_dummy_flat_data_page() for _, _, pool, _ in slots]
        for (name, i, pool, offset), buf in zip(slots, self.read(pages, buffers)):
            if buf is not None:
                pool.set_from_flat_data_page(offset, buf)
            results[name][i] = buf is not None
        return results

    def backup(self, pool_requests: Sequence[PoolTransfer]):
        """Back up pages from host RAM to GCS, returning per-pool success masks."""
        pages, slots, results = self._prepare_pages(pool_requests)
        buffers = [
            pool.get_data_page(offset, flat=True) for _, _, pool, offset in slots
        ]
        for (name, i, _, _), ok in zip(slots, self.write(pages, buffers)):
            results[name][i] = ok
        return results

    @staticmethod
    def _prepare_cpu_buffers(pages, tensors):
        if tensors is None or len(pages) != len(tensors):
            raise ValueError("GCS keys and CPU buffers must have equal lengths")
        if any(
            not isinstance(t, torch.Tensor) or t.device.type != "cpu" for t in tensors
        ):
            raise ValueError("GCS pointer I/O requires CPU tensors")
        return [t.contiguous() for t in tensors]

    def _prepare_pages(self, pool_requests):
        """Pair each valid (page hash, pool name) with its host slot and result index.

        Invalid indices retain their original positions and report failure.
        """
        pages, slots, results = [], [], {}
        for pool_request in pool_requests:
            name = pool_request.name
            keys = pool_request.keys or []
            results[name] = [False] * len(keys)
            pool = self._pools[name]
            for i, offset in self._page_offsets(pool_request, pool.page_size):
                pages.append((keys[i], name))
                slots.append((name, i, pool, offset))
        return pages, slots, results

    @staticmethod
    def _page_offsets(pool_request, page_size):
        """Yield request indices and aligned token offsets for whole host pages."""
        indices = pool_request.host_indices
        if (
            indices is None
            or indices.device.type != "cpu"
            or indices.numel() != len(pool_request.keys or []) * page_size
        ):
            return
        offsets = indices.reshape(-1, page_size)[:, 0].tolist()
        for i, offset in enumerate(offsets):
            if offset >= 0 and offset % page_size == 0:
                yield i, offset

    @staticmethod
    def _direct_target(pool, page_hashes, host_indices):
        page_size = pool.page_size
        target_of = getattr(pool, "direct_read_target", None)
        if (
            not page_hashes
            or target_of is None
            or host_indices is None
            or host_indices.device.type != "cpu"
            or host_indices.numel() != len(page_hashes) * page_size
        ):
            return None
        try:
            target = target_of(host_indices.reshape(-1, page_size)[:, 0].tolist())
        except (ValueError, IndexError):
            return None
        if target is None:
            return None
        # Accept pools that still return positional tuples.
        if not isinstance(target, DirectReadTarget):
            page_ids, layout = target
            target = DirectReadTarget(page_ids, HostPageLayout(*layout))
        layout = target.layout
        return (
            target.page_ids,
            layout.layer_bases,
            layout.bytes_per_layer_page,
            layout.num_pages,
        )

    def _paths(self, pages):
        return [self._layout.page_path(page_hash, name) for page_hash, name in pages]

    def _read_pages(self, pages, sizes, read):
        """Read one batch and record successful pages. The caller recomputes misses."""
        paths = self._paths(pages)
        metrics = self._metrics
        try:
            if metrics is None:
                success_mask = read(paths)
            else:
                with (
                    metrics.read_inflight.track_inprogress(),
                    metrics.read_duration.time(),
                ):
                    success_mask = read(paths)
        except Exception as exc:
            self._stats.record_failure("read", exc, pages)
            return [False] * len(pages)
        self._stats.record_read(pages, success_mask)
        if metrics is not None:
            # A grouped batch has one latency sample but different page sizes per pool.
            totals = {"full": 0, "swa": 0}
            for (_, pool), size, ok in zip(pages, sizes, success_mask):
                if ok:
                    totals["swa" if pool == PoolName.SWA else "full"] += size
            for pool, count in totals.items():
                if count:
                    metrics.read_bytes[pool].inc(count)
        # Record successful reads for future sweeps, even beyond a prefix gap.
        self._record_access(page for page, ok in zip(pages, success_mask) if ok)
        return success_mask
