"""Two-level request broadcast for multi-node TP groups.

The tokenizer puts multimodal tensors in shared memory on the source node.
Node leaders exchange the request metadata, then the tensor bytes, split across
parallel Gloo groups; a small batch of several tensors goes packed in one call.
Each remote leader receives into a shared-memory segment and repoints the
handles before broadcasting the small requests to its local ranks.
Tensors that could not be put in shared memory keep using the existing tensor
buffer broadcast, including within each node.

Every rank maps the segments copy-on-write in ``_finalize_shm_features``, which
also unlinks them after the TP-wide barrier. Ranks must be ordered contiguously
by node, with the same number of TP ranks on each node.
"""

from __future__ import annotations

import concurrent.futures
import logging
import math
import mmap
import os
import sys
import threading
from multiprocessing import shared_memory
from typing import Any, Callable, List, Optional, Tuple

import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    BatchTokenizedEmbeddingReqInput,
    BatchTokenizedGenerateReqInput,
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.mm_utils import ShmPointerMMData
from sglang.srt.runtime_context import get_parallel, get_serving
from sglang.srt.utils import broadcast_pyobj, print_warning_once
from sglang.srt.utils.stale_shm_cleanup import make_shm_name

logger = logging.getLogger(__name__)

_BROADCASTERS: dict[tuple[int, ...], NodeFanoutBroadcaster] = {}

# A Gloo broadcast between two leaders runs over one TCP connection, well below
# the host link's bandwidth, so leaders split the tensor bytes over this many
# groups, each driven by its own thread.
_STREAMS = 8
# Small transfers use fewer streams: about one per this many bytes.
_MIN_STREAM_BYTES = 2 << 20

# Stream j sends its (tensor index, start byte, end byte) pieces in order.
_Streams = List[List[Tuple[int, int, int]]]


def node_fanout_enabled() -> bool:
    """Use the same transport decision in the tokenizer and every scheduler.

    Group creation requires one TP group spanning the default process group.
    DP attention and pipeline parallelism retain their existing transport.
    Pre-tokenized requests also retain it because they skip SHM materialization.
    """
    if not envs.SGLANG_ENABLE_NODE_LEADER_REQUEST_BROADCAST.get():
        return False

    parallel = get_parallel()
    if parallel.nnodes <= 1:
        reason = "requires nnodes > 1"
    elif parallel.tp_size <= 1:
        reason = "requires tp_size > 1"
    elif parallel.pp_size != 1:
        reason = "requires pp_size == 1"
    elif parallel.tp_size % parallel.nnodes != 0:
        reason = "requires tp_size to be divisible by nnodes"
    elif parallel.attn_dp_enabled:
        reason = "does not support DP attention"
    elif parallel.num_dp_ranks > 1:
        # TODO: size fan-out on a replica's nodes, create its groups members-only,
        # and keep tensors inline for leaders off the tokenizer's node.
        reason = "does not support DP replicas"
    elif get_serving().skip_tokenizer_init:
        reason = "requires tokenizer initialization"
    else:
        return True

    print_warning_once(
        "SGLANG_ENABLE_NODE_LEADER_REQUEST_BROADCAST is set, but node fan-out "
        f"request broadcast is disabled: {reason}. Using the existing transport."
    )
    return False


def _tokenized(reqs: List[Any]) -> List[Any]:
    out = []
    for req in reqs:
        if isinstance(req, (TokenizedGenerateReqInput, TokenizedEmbeddingReqInput)):
            out.append(req)
        elif isinstance(
            req, (BatchTokenizedGenerateReqInput, BatchTokenizedEmbeddingReqInput)
        ):
            out.extend(req.batch)
    return out


class NodeFanoutBroadcaster:
    def __init__(self, ranks: List[int], rank_in_group: int, nnodes: int):
        assert len(ranks) % nnodes == 0, (len(ranks), nnodes)
        per_node = len(ranks) // nnodes
        # new_group is collective over the default group: every rank creates
        # every group, in the same order.
        node_groups = [
            dist.new_group(ranks[i * per_node : (i + 1) * per_node], backend="gloo")
            for i in range(nnodes)
        ]
        self._leader_group = dist.new_group(ranks[::per_node], backend="gloo")
        self._stream_groups = [self._leader_group] + [
            dist.new_group(ranks[::per_node], backend="gloo")
            for _ in range(_STREAMS - 1)
        ]
        node = rank_in_group // per_node
        self._node_group = node_groups[node]
        self._rank = ranks[rank_in_group]
        self._src = ranks[0]
        self._node_src = ranks[node * per_node]
        self._is_leader = rank_in_group % per_node == 0
        self._stream_pool = (
            concurrent.futures.ThreadPoolExecutor(
                _STREAMS - 1, thread_name_prefix="node-fanout"
            )
            if self._is_leader
            else None
        )

    def broadcast(self, reqs: Optional[List[Any]]) -> List[Any]:
        if not self._is_leader:
            return broadcast_pyobj(
                None, self._rank, self._node_group, src=self._node_src
            )
        reqs = broadcast_pyobj(reqs, self._rank, self._leader_group, src=self._src)
        tokenized = _tokenized(reqs)
        self._forward_shm_tensors(tokenized)
        # Keep inline fallbacks inline on every node. Retrying SHM allocation
        # independently could leave SHM on only some nodes, causing ranks to
        # disagree on whether to enter the finalization barrier.
        # Source pointers opened during IPC decoding; remote pointers attach in
        # in_segment. Both leaders and local receivers can now finalize them.
        return broadcast_pyobj(reqs, self._rank, self._node_group, src=self._node_src)

    def _forward_shm_tensors(self, tokenized: List[Any]) -> None:
        """Copy rank 0's /dev/shm tensors into each other node's /dev/shm."""
        slots = _shm_slots(tokenized)
        if not slots:
            return
        sizes = [_nbytes(slot.get()) for slot in slots]
        offsets, total = [], 0
        for size in sizes:
            offsets.append(total)
            total += _page_align(size)
        total = max(total, 1)
        # Every leader derives the same plan from the broadcast metadata.
        streams = _split_streams(sizes, len(self._stream_groups))
        # On one stream, each tensor costs a blocking Gloo call; packing a small
        # batch of several tensors at the receivers' offsets sends one.
        pack = len(streams) == 1 and len(slots) > 1
        if self._rank == self._src:
            # Send from the tokenizer's mappings. A segment that failed to open
            # sends zeros so the leaders stay in step. _finalize_shm_features
            # then rejects the request on every rank.
            sources = []
            for slot, size in zip(slots, sizes):
                tensor = slot.get().tensor
                sources.append(
                    torch.zeros(size, dtype=torch.uint8)
                    if tensor is None
                    else tensor.view(torch.uint8).reshape(-1)
                )
                del tensor
            if not pack:
                self._broadcast_streams(streams, lambda i, a, b: sources[i][a:b])
                return
            packed = torch.empty(total, dtype=torch.uint8)
            for source, offset in zip(sources, offsets):
                packed[offset : offset + source.numel()].copy_(source)
            dist.broadcast(packed, src=self._src, group=self._leader_group)
            return
        shm = _allocate_segment(total)
        if shm is None:
            # Stay in step with the other leaders, then leave pointers that fail
            # to open, so _finalize_shm_features rejects the request on all ranks.
            self._receive(torch.empty(total, dtype=torch.uint8), offsets, streams, pack)
            for slot in slots:
                pointer = slot.get()
                slot.set(
                    ShmPointerMMData.in_segment(
                        make_shm_name("mm-unallocated"), 0, pointer.shape, pointer.dtype
                    )
                )
            return
        try:
            # Receive straight into this node's segment: no extra copy.
            segment = torch.frombuffer(shm.buf, dtype=torch.uint8)
            self._receive(segment[:total], offsets, streams, pack)
            del segment
            for slot, offset in zip(slots, offsets):
                pointer = slot.get()
                slot.set(
                    ShmPointerMMData.in_segment(
                        shm.name,
                        offset,
                        pointer.shape,
                        pointer.dtype,
                        pointer.precomputed_hash,
                    )
                )
        finally:
            shm.close()

    def _receive(
        self, buffer: torch.Tensor, offsets: List[int], streams: _Streams, pack: bool
    ) -> None:
        """Receive into ``buffer``, which holds tensor i at ``offsets[i]``."""
        if pack:
            dist.broadcast(buffer, src=self._src, group=self._leader_group)
        else:
            self._broadcast_streams(streams, _at_offsets(buffer, offsets))

    def _broadcast_streams(
        self, streams: _Streams, piece: Callable[[int, int, int], torch.Tensor]
    ) -> None:
        """Broadcast stream j's pieces on stream group j, all streams at once.

        Pieces view the caller's buffers, so this returns only once no stream
        can still touch them.
        """

        def run(j: int) -> None:
            for index, start, end in streams[j]:
                dist.broadcast(
                    piece(index, start, end),
                    src=self._src,
                    group=self._stream_groups[j],
                )

        workers = _StreamWorkers()
        try:
            for j in range(1, len(streams)):
                # submit() queues the stream before starting a thread, so a
                # failed thread start can leave it queued without a future.
                self._stream_pool.submit(workers.run, run, j)
            if streams:
                run(0)
            workers.join(max(len(streams) - 1, 0))
        except BaseException:
            workers.cancel()
            raise


class _StreamWorkers:
    """The worker streams of one transfer.

    A stream that starts after ``cancel`` returns without running, and
    ``cancel`` waits for the streams already running. ``join(n)`` waits for
    ``n`` streams and raises the first worker error.
    """

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._cancelled = False
        self._started = 0
        self._finished = 0
        self._error: Optional[BaseException] = None

    def run(self, fn: Callable[[int], None], j: int) -> None:
        with self._changed:
            if self._cancelled:
                return
            self._started += 1
        try:
            fn(j)
        except BaseException as error:
            with self._changed:
                self._error = self._error or error
        finally:
            with self._changed:
                self._finished += 1
                self._changed.notify_all()

    def cancel(self) -> None:
        with self._changed:
            self._cancelled = True
        self._wait_for_running()

    def _wait_for_running(self) -> None:
        with self._changed:
            self._changed.wait_for(lambda: self._finished == self._started)

    def join(self, submitted: int) -> None:
        with self._changed:
            self._changed.wait_for(lambda: self._finished == submitted)
            error = self._error
        if error is not None:
            raise error


def _split_streams(sizes: List[int], max_streams: int) -> _Streams:
    """Split the tensors' bytes, in order, into near-equal runs.

    Uses about one run per ``_MIN_STREAM_BYTES`` and at most ``max_streams``.
    A tensor may span runs; zero-byte tensors send nothing.
    """
    total = sum(sizes)
    count = min(max_streams, -(-total // _MIN_STREAM_BYTES))
    if count == 0:
        return []
    per_stream = -(-total // count)
    streams: _Streams = [[]]
    room = per_stream
    for index, size in enumerate(sizes):
        start = 0
        while start < size:
            if room == 0:
                streams.append([])
                room = per_stream
            end = min(size, start + room)
            streams[-1].append((index, start, end))
            room -= end - start
            start = end
    return streams


def _at_offsets(
    buffer: torch.Tensor, offsets: List[int]
) -> Callable[[int, int, int], torch.Tensor]:
    """Pieces of a receive buffer that holds tensor i at ``offsets[i]``."""
    return lambda index, start, end: buffer[
        offsets[index] + start : offsets[index] + end
    ]


def _allocate_segment(size: int) -> Optional[shared_memory.SharedMemory]:
    try:
        shm = shared_memory.SharedMemory(
            create=True, size=size, name=make_shm_name("mm")
        )
    except OSError:
        logger.warning("Node fan-out could not create a %d-byte /dev/shm segment", size)
        return None
    if sys.platform == "linux":
        try:
            # Reserve tmpfs pages now: a full /dev/shm is an OSError here rather
            # than a SIGBUS mid-receive.
            os.posix_fallocate(shm._fd, 0, size)  # type: ignore[attr-defined]
        except OSError:
            logger.warning("Node fan-out could not reserve %d bytes of /dev/shm", size)
            shm.close()
            shm.unlink()
            return None
    return shm


class _Slot:
    """One SHM pointer inside an mm item: ``item.attr`` or ``item.attr[index]``."""

    def __init__(self, item, attr: str, index: Optional[int] = None):
        self.item, self.attr, self.index = item, attr, index

    def get(self) -> ShmPointerMMData:
        value = getattr(self.item, self.attr)
        return value if self.index is None else value[self.index]

    def set(self, pointer: ShmPointerMMData) -> None:
        if self.index is None:
            setattr(self.item, self.attr, pointer)
            return
        value = getattr(self.item, self.attr)
        items = list(value)
        items[self.index] = pointer
        setattr(self.item, self.attr, type(value)(items))


def _shm_slots(tokenized: List[Any]) -> List[_Slot]:
    slots = []
    for req in tokenized:
        if not req.mm_inputs:
            continue
        for item in req.mm_inputs.mm_items:
            for attr in ("feature", "precomputed_embeddings"):
                value = getattr(item, attr, None)
                if isinstance(value, ShmPointerMMData):
                    slots.append(_Slot(item, attr))
                elif isinstance(value, (list, tuple)):
                    slots.extend(
                        _Slot(item, attr, i)
                        for i, v in enumerate(value)
                        if isinstance(v, ShmPointerMMData)
                    )
    return slots


def _nbytes(pointer: ShmPointerMMData) -> int:
    return math.prod(pointer.shape) * pointer.dtype.itemsize


def _page_align(size: int) -> int:
    page = mmap.ALLOCATIONGRANULARITY
    return (size + page - 1) // page * page


def get_node_fanout(tp_group, nnodes: int) -> NodeFanoutBroadcaster:
    key = tuple(tp_group.ranks)
    broadcaster = _BROADCASTERS.get(key)
    if broadcaster is None:
        broadcaster = NodeFanoutBroadcaster(
            list(tp_group.ranks), tp_group.rank_in_group, nnodes
        )
        _BROADCASTERS[key] = broadcaster
        logger.info("Node fan-out request broadcast enabled over %d nodes", nnodes)
    return broadcaster
