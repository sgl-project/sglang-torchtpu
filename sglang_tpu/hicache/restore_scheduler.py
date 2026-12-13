# SPDX-License-Identifier: Apache-2.0
"""Run KV restores in parallel and acknowledge them in dequeue order."""

import logging
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from queue import Empty, Queue

from typing_extensions import override

logger = logging.getLogger(__name__)


class TimedRestoreQueue(Queue):
    """Time only the wait for I/O capacity after host buffers have been reserved."""

    def __init__(self, duration):
        super().__init__()
        self._duration = duration

    @override
    def put(self, item, block=True, timeout=None):
        if item is not None:
            item.io_queued_at = time.monotonic()
        super().put(item, block, timeout)

    @override
    def get(self, block=True, timeout=None):
        item = super().get(block, timeout)
        if item is not None:
            self._duration.observe(time.monotonic() - item.io_queued_at)
        return item


class OrderedAckQueue(Queue):
    """Capture each restore's acknowledgements until the scheduler publishes them."""

    def __init__(self):
        super().__init__()
        self._local = threading.local()

    @contextmanager
    def capture(self):
        """Collect batch acknowledgements from the current transfer thread."""
        self._local.acks = []
        try:
            yield self._local.acks
        finally:
            del self._local.acks

    @override
    def put(self, item, block=True, timeout=None):
        buffer = getattr(self._local, "acks", None)
        if buffer is None:
            return super().put(item, block, timeout)
        buffer.append(item)


class RestoreScheduler:
    """Run concurrent restores and publish the same acknowledgement order on every rank."""

    def __init__(self, *, workers: int, ack_queue: OrderedAckQueue, page_transfer):
        self._workers = workers
        self._ack_queue = ack_queue
        self._page_transfer = page_transfer

    @classmethod
    def configure_queues(cls, controller, backend):
        """Set up queues before upstream starts any producers or consumers."""
        if backend.metrics is not None:
            controller.prefetch_buffer = TimedRestoreQueue(
                backend.metrics.queue_duration
            )
        if backend.restore_workers <= 1:
            return None
        controller.prefetch_sync_queue = OrderedAckQueue()
        return cls(
            workers=backend.restore_workers,
            ack_queue=controller.prefetch_sync_queue,
            page_transfer=controller._page_transfer,
        )

    def run(self, restore_queue: Queue, should_run) -> None:
        """Bound outstanding operations and publish their results in dequeue order."""
        pending = deque()
        with ThreadPoolExecutor(
            self._workers, thread_name_prefix="hicache-restore"
        ) as pool:
            while should_run() or pending:
                while pending and pending[0].done():
                    self._publish(pending.popleft())
                if len(pending) >= self._workers:
                    self._publish(pending.popleft())
                    continue
                try:
                    operation = restore_queue.get(timeout=0.002 if pending else 1)
                except Empty:
                    continue
                if operation is not None:
                    pending.append(pool.submit(self._restore, operation))

    def _restore(self, operation):
        from sglang.srt.managers.cache_controller import PrefetchAck

        error = None
        with self._ack_queue.capture() as acks:
            try:
                self._page_transfer(operation)
            except Exception as exc:
                error = exc
        acks.append(
            PrefetchAck(
                rid=operation.request_id, completed_req=True, operation=operation
            )
        )
        return operation, acks, error

    def _publish(self, future) -> None:
        """Publish batch and completion acknowledgements before propagating a failure."""
        operation, acks, error = future.result()
        for ack in acks:
            self._ack_queue.put(ack)
        if error is not None:
            logger.error(
                "HiCache restore failed for request %s, stopping the restore worker",
                operation.request_id,
            )
            raise error
