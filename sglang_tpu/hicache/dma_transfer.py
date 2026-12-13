# SPDX-License-Identifier: Apache-2.0
"""Whole-batch TPU DMA between device and host pools."""

from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.l2_transfer import TransferCompletion
from sglang_tpu.kv_free_fence import deferred_dma_read
from sglang_tpu.tpu_dma_hicache import NOOP_EVENT, CombinedFutureEvent


class TpuDMATransferEngine:
    """Submit one all-layer DMA per pool and retain every completion event."""

    def __init__(self, host_group, io_backend):
        self._host_group = host_group
        self._io_backend = io_backend

    def submit_host_to_device(self, op, fence) -> TransferCompletion:
        # Unlike KV pages, freed recurrent state slots can be reused while
        # the previous forward is still writing them.
        if fence is not None and any(
            t.name == PoolName.MAMBA for t in op.pool_transfers or ()
        ):
            fence.wait_for_in_flight()
        events = [
            entry.host_pool.load_all_layer(entry.device_pool, host, device)
            for entry, host, device in self._pools(op)
        ]
        return TransferCompletion(NOOP_EVENT, CombinedFutureEvent(events), False)

    def submit_device_to_host(self, op, fence) -> TransferCompletion:
        # A backup must see the last write of every in-flight forward.
        def issue():
            events = [
                entry.host_pool.backup_from_device_all_layer(
                    entry.device_pool, host, device, self._io_backend
                )
                for entry, host, device in self._pools(op)
            ]
            return CombinedFutureEvent(events)

        return TransferCompletion(NOOP_EVENT, deferred_dma_read(fence, issue), False)

    def _pools(self, op):
        # HostPoolGroup discards the futures, so submit directly to its children.
        anchor = self._host_group.anchor_entry
        yield anchor, op.host_indices, op.device_indices
        for transfer in op.pool_transfers or ():
            entry = self._host_group.entry_map.get(transfer.name)
            if entry is not None and entry is not anchor:
                yield entry, transfer.host_indices, transfer.device_indices
