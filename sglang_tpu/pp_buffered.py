# SPDX-License-Identifier: Apache-2.0
"""Buffered point-to-point hand-off of activations between pipeline stages.

The alternative to the lockstep wave (``pp_wave``), enabled with
``SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF=1``. Each device sends a forward's output
to the device that holds the same token rows in the next stage, its column,
with a process-group send, and that device takes it with a receive. A
transfer involves only the two devices at its ends and runs no program on
either: the receiver posts a landing buffer, and once the sender's data is
ready the runtime copies it there. So a stage waits only for its own input,
never for the other stages to reach the same point; there are no zero
launches to drain the pipeline and a small forward is not held behind a
large one on another stage. The scheduler hands a forward's output on right
after it launches the forward, not at the end of its iteration as the wave
must. Port of vllm-project/vllm-torchtpu#2527 ("buffered pipeline hand-off")
to sglang's per-stage scheduler loops.

What travels is what the wave carries: the hidden states plus any residual
in the transfer dtype, plus the aux capture slots of Eagle3 or DFlash/DSpark
in their own dtype. The next stage starts from that sum and a zero residual,
one kept per padded row count.

Every stage runs the same micro-batches in the same order, so a count of
transfers kept by each process numbers them alike on every stage: the
self-test is transfer 1 and each forward takes the next number, which is the
tag it travels with. All tensors of a transfer go in one send and one
receive call. An iteration without a forward transfers nothing.

A receive names the exact shape it takes: the padded token count of the
forward (``pp_scheduler.pp_forward_rows``), which every stage derives alike
from the batch. The posted tensors are fresh landing buffers; the host does
not wait for the data, the forward reads the tensors and the runtime runs the
forward once the data has landed. Every tensor travels as [n, 128]
(``_wire_shape``): the receive lands row-major, and only that shape is laid
out row-major on both sides whatever XLA picks for the sender's output.

A device has 8 receive flags, and a receive posted beyond them stalls its
sender without an error. A receive is outstanding until its data lands,
which is known once the forward that read it has run: the stage records a
device fence after each forward and, before posting, waits on the oldest
fences until at most ``_MAX_RECEIVES`` receive calls are outstanding. The
scheduler loop can run several micro-batches ahead of the device, so this
bound is not implied by the loop.

The scheduler thread never waits on a device fence to post: a receive that
must wait for a flag is handed to a posting thread, as in vllm-torchtpu, and
the scheduler waits for it only right before launching the forward, after
its other work between the two (the output relay). A receive that needs no
fence wait (fences that have passed are dropped first, without waiting) is
posted on the scheduler thread, which avoids a thread hop per forward.

The sender hands its output on from a helper thread. ``end_iteration``
submits the ops that produce the outgoing tensors and queues the transfer;
the helper waits until the tensors exist on the device (a send reads the
device buffer as it stands), sends them and waits until the copies are done,
keeping the tensors alive until then. A send returns only once the receiver
has posted the matching receive. At most ``depth`` transfers remain in the
queue at the next launch, including the one being sent. While retiring a
previous result the scheduler can queue one more, using the storage already
reserved for the forward it just launched.
"""

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from concurrent.futures import Future
from typing import Any

import torch

from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.layers.aux_hidden_states import AUX_HIDDEN_STATES_PROXY_KEY

logger = logging.getLogger(__name__)

HIDDEN_STATES = "hidden_states"
RESIDUAL = "residual"

# Tags are C ints; transfer numbers wrap well before they would overflow one.
_TAG_SPAN = 1 << 30

# Receive calls a device may have posted whose data has not landed. A device
# has 8 receive flags, and a receive posted beyond them stalls its sender
# without an error; the hand-off keeps one spare.
_MAX_RECEIVES = 7

# Receive posts between two logs of their time on the scheduler thread.
_POST_LOG_EVERY = 500

# Threshold (seconds) above which a recv_list() call is treated as a slow post
# and samples free device HBM for fragmentation/compaction diagnostics.
_SLOW_RECV_LOG_THRESHOLD_S = 0.010

# Width of the [n, 128] shape a tensor travels in when its own width is not a
# multiple of 128; see PPBufferedHandoff._wire_shape.
_WIRE_WIDTH = 128


def _device_memory_info(device: torch.device) -> tuple[int, int]:
    """Return ``(free_bytes, total_bytes)`` on ``device`` without allocating."""
    info = torch.accelerator.get_memory_info(device)
    if isinstance(info, dict):
        return int(info["free"]), int(info["total"])
    return int(info[0]), int(info[1])


_LIBTPU_REQUIREMENT = (
    "SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF needs a libtpu whose device transfers "
    "land in the posted receive, as libtpu 0.0.50 and later do with torch_tpu "
    "0.2.0 and later"
)


class Transport:
    """The device primitives the hand-off uses; replaced by a fake in tests."""

    def __init__(self) -> None:
        pass

    def recv_list(self, tensors: list[torch.Tensor], src: int, tag: int) -> Any:
        """Posts the receives of all ``tensors`` in one runtime call: one
        receive flag and one store round trip per transfer, not per tensor."""
        from torch.distributed.distributed_c10d import _get_default_group

        return _get_default_group().recv(tensors, src, tag)

    def send_list(self, tensors: list[torch.Tensor], dst: int, tag: int) -> Any:
        """Sends all ``tensors`` of one transfer in one runtime call."""
        from torch.distributed.distributed_c10d import _get_default_group

        return _get_default_group().send(tensors, dst, tag)

    def landing_buffer(
        self, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        """A buffer to receive into. The receive lays it out row-major whatever
        it is, so a plain allocation; a program-made buffer posted before its
        program ran crashed the sender's isend."""
        return torch.empty(shape, dtype=dtype, device=device)

    def wait_landed(self, tensor: torch.Tensor) -> None:
        """Before the host reads a received tensor. The runtime runs a read
        after the data lands, so there is nothing to wait for here."""

    def flush(self, tensors: Iterable[torch.Tensor]) -> None:
        """Submits the pending ops producing ``tensors`` without blocking."""
        from torch_tpu._internal.sync.sync import synchronize

        synchronize(list(tensors), wait=False)

    def flush_all(self) -> None:
        """Submits every pending op without blocking."""
        from torch_tpu._internal.sync.sync import synchronize

        synchronize(None, wait=False)

    def materialize(self, tensors: Iterable[torch.Tensor]) -> None:
        """Blocks until ``tensors`` exist on the device. isend reads the
        tensor's device buffer as it stands: a non-blocking flush only submits
        the producing ops to torch_tpu's materialization worker, and a send
        issued before the worker has produced them reads a buffer that is
        then replaced ("CopyToRemoteDevice() called on deleted or donated
        buffer", or a segfault in ProcessGroupTpu::CrossHostSendBuffers)."""
        from torch_tpu._internal.sync.sync import synchronize

        synchronize(list(tensors), wait=True)

    def check_free(self, nbytes: int, device: torch.device) -> None:
        """Verify ``device`` has at least ``nbytes`` of free HBM without
        allocating a monolithic probe tensor that can evict compiled programs
        from libtpu's bottom-of-memory region."""
        free, total = _device_memory_info(device)
        logger.info(
            "buffered hand-off HBM check on %s: free %.2f GiB / total %.2f GiB, "
            "need %.2f GiB",
            device,
            free / (1 << 30),
            total / (1 << 30),
            nbytes / (1 << 30),
        )
        if free < nbytes:
            raise RuntimeError(
                f"device {device} has {free / (1 << 30):.2f} GiB free HBM "
                f"(total {total / (1 << 30):.2f} GiB), below required "
                f"{nbytes / (1 << 30):.2f} GiB"
            )

    def fence(self) -> Any:
        """A device event for all work submitted so far."""
        event = torch.tpu.Event()
        event.record()
        return event


def _passed(fence: Any) -> bool:
    """Whether a device fence has passed, without waiting; a fence that cannot
    tell counts as not passed."""
    query = getattr(fence, "query", None)
    return bool(query()) if query is not None else False


def hbm_reserve_bytes(
    *,
    max_rows: int,
    hidden: int,
    num_aux: int,
    dtype: torch.dtype,
    aux_dtype: torch.dtype,
    depth: int,
    zero_residual_rows: int,
    aux_hidden: int | None = None,
    max_receives: int = _MAX_RECEIVES,
    live_receives: int | None = None,
    has_prev: bool = True,
    has_next: bool = True,
) -> int:
    """An upper bound on the device memory a stage's buffered hand-off holds
    beyond the model and the KV cache.

    When ``live_receives`` is set (decoupled from ``max_receives``), receiving
    stages account for both the wire landing buffer and the ``_from_wire``
    unpacked program output for each carried tensor whose wire shape differs
    from ``(max_rows, width)``, while keeping ``max_receives * transfer`` as a
    non-shrinking reservation floor so capping live receives does not hand
    dynamic HBM headroom back to the static KV pool.

    Args:
        max_rows: Largest padded token/batch bucket transferred between stages.
        hidden: Hidden width of the primary residual stream in elements.
        num_aux: Number of aux hidden-state capture slots relayed per transfer.
        dtype: Element dtype of the primary residual stream.
        aux_dtype: Element dtype of each aux capture slot.
        depth: Queued outgoing send depth (``SGLANG_TPU_PP_BUFFERED_SEND_DEPTH``).
        zero_residual_rows: Sum of row counts across active buckets for zero
            residuals kept on receiving stages.
        aux_hidden: Element width of one aux capture slot (defaults to ``hidden``).
        max_receives: Conservative receive reservation floor / hardware flag cap
            (bounded by 1..7 hardware receive flags).
        live_receives: Optional runtime cap on simultaneously live posted
            receives in ``[1, max_receives]``. ``None`` preserves the legacy
            ``max_receives * transfer`` receive reservation.
        has_prev: Whether this stage receives from a previous stage (False on PP0).
        has_next: Whether this stage sends to a next stage (False on last stage).
    """
    aux_hidden = hidden if aux_hidden is None else aux_hidden
    transfer = max_rows * (
        hidden * dtype.itemsize + num_aux * aux_hidden * aux_dtype.itemsize
    )
    if live_receives is not None:
        live = int(live_receives)
        if not 1 <= live <= max_receives:
            raise ValueError(
                f"the buffered hand-off needs live_receives in [1, {max_receives}], "
                f"got {live}"
            )
        unpacked_transfer = 0
        if PPBufferedHandoff._wire_shape(max_rows, hidden) != (max_rows, hidden):
            unpacked_transfer += max_rows * hidden * dtype.itemsize
        if num_aux:
            aux_width = num_aux * aux_hidden
            if PPBufferedHandoff._wire_shape(max_rows, aux_width) != (
                max_rows,
                aux_width,
            ):
                unpacked_transfer += max_rows * aux_width * aux_dtype.itemsize
        recv_bytes = max(max_receives * transfer, live * (transfer + unpacked_transfer))
    else:
        recv_bytes = max_receives * transfer
    landing = recv_bytes if has_prev else 0
    outgoing = ((depth + 1) * transfer) if has_next else 0
    zero = (zero_residual_rows * hidden * dtype.itemsize) if has_prev else 0
    return landing + outgoing + zero


class PPBufferedHandoff:
    """Per-stage state of the point-to-point hand-off; the scheduler drives it
    like ``PPWave``: ``begin_iteration``, then ``receive(rows)`` before a
    forward, then ``end_iteration`` after it."""

    KEYS = (HIDDEN_STATES, RESIDUAL)
    # The scheduler hands a forward's activations on right after it launches
    # the forward (scheduler_pp_mixin._pp_hands_off_after_launch).
    hands_off_after_launch = True

    def __init__(
        self,
        *,
        rank: int,
        size: int,
        pp_ranks: tuple[int, ...],
        hidden: int,
        num_aux: int,
        dtype: torch.dtype,
        device: torch.device,
        aux_dtype: torch.dtype | None = None,
        aux_hidden: int | None = None,
        max_rows: int,
        depth: int = 2,
        max_receives: int = _MAX_RECEIVES,
        live_receives: int | None = None,
        rows_of: Callable[[Any], int] | None = None,
        transport: Transport | None = None,
    ) -> None:
        if size < 2:
            raise ValueError("the buffered hand-off needs at least two stages")
        if depth < 1:
            raise ValueError(
                f"the buffered hand-off needs a depth of at least 1, got {depth}"
            )
        if not 1 <= max_receives <= _MAX_RECEIVES:
            raise ValueError(
                f"the buffered hand-off needs max_receives in [1, {_MAX_RECEIVES}], "
                f"got {max_receives}"
            )
        self.rank = int(rank)
        self.size = int(size)
        self.last = self.size - 1
        self.max_receives = int(max_receives)
        if live_receives is None:
            self._explicit_live_receives: int | None = None
            self.live_receives = self.max_receives
        else:
            resolved_live = int(live_receives)
            if not 1 <= resolved_live <= self.max_receives:
                raise ValueError(
                    f"the buffered hand-off needs live_receives in "
                    f"[1, {self.max_receives}], got {resolved_live}"
                )
            self._explicit_live_receives = resolved_live
            self.live_receives = resolved_live
        # The global ranks of this device's column, by stage.
        self.pp_ranks = tuple(int(r) for r in pp_ranks)
        self.global_rank = self.pp_ranks[self.rank]
        self.prev = self.pp_ranks[self.rank - 1] if self.rank > 0 else None
        self.next = self.pp_ranks[self.rank + 1] if self.rank < self.last else None
        self.hidden = int(hidden)
        self.num_aux = int(num_aux)
        # One aux capture slot is a layer's hidden state, narrower than the
        # activations for a model that hands on several mHC streams (PPAuxWave).
        self.aux_hidden = int(aux_hidden) if aux_hidden is not None else self.hidden
        # Widths of the carried tensors: the activation sum, then the aux slots.
        self.widths = (self.hidden,) + (
            (self.aux_hidden * self.num_aux,) if self.num_aux else ()
        )
        self.dtype = dtype
        # The aux capture slots stay in the compute dtype (PPAuxWave).
        self.aux_dtype = aux_dtype if aux_dtype is not None else dtype
        # Dtypes of the carried tensors, in the order of widths.
        self.dtypes = (self.dtype,) + ((self.aux_dtype,) if self.num_aux else ())
        self.device = device
        self.max_rows = int(max_rows)
        self.depth = int(depth)
        # The padded token count of a batch's forward (pp_scheduler).
        self.rows_of = rows_of
        self._transport = transport or Transport()
        # Transfers numbered alike on every stage: 1 is the self-test.
        self.transfers = 0
        self.forwards = 0
        self.sent = 0
        self._has_batch = False
        # The transfer of the forward between receive() and end_iteration().
        self._current = 0
        self._received_this_iteration = False
        # Fences after forwards that read a receive, oldest first:
        # (transfer, fence); a receive has landed once its fence has passed.
        self._landing: deque[tuple[int, Any]] = deque()
        # Zero residuals by padded row count, each its own storage: a view of
        # one larger tensor would be copied out before every forward.
        self._zero_residuals: dict[int, torch.Tensor] = {}
        # Time posting receives holds the scheduler thread (_note_post), over
        # the current logging window.
        self._post_count = 0
        self._post_total_s = 0.0
        self._post_max_s = 0.0
        self._post_alloc_max_s = 0.0
        self._post_recv_max_s = 0.0
        self._post_max_send_phase = "idle"
        self._post_live_max = 0
        self._post_slow_min_free_bytes: int | None = None
        self._thread_posts = 0
        # Diagnostic phase of the send helper thread ("idle" | "materialize" | "send").
        self._send_phase = "idle"
        self._ones: dict[torch.dtype, torch.Tensor] = {}
        # Sends queued for the helper thread, the one in progress first.
        self._cv = threading.Condition()
        self._sends: deque[tuple[int, tuple[torch.Tensor, ...]]] = deque()
        self._closing = False
        self._error: BaseException | None = None
        self._thread: threading.Thread | None = None
        # Receives queued for the posting thread, in transfer order.
        self._post_cv = threading.Condition()
        self._to_post: deque[tuple[int, int, Future]] = deque()
        self._post_closing = False
        # The posting thread is working on a receive it has taken off the queue.
        self._posting = False
        self._post_error: BaseException | None = None
        self._post_thread: threading.Thread | None = None
        # Time the scheduler waits for a queued receive to be posted, over the
        # current logging window (_note_wait).
        self._wait_count = 0
        self._wait_total_s = 0.0
        self._wait_max_s = 0.0

    # -- helpers --------------------------------------------------------------
    @staticmethod
    def _tag(transfer: int) -> int:
        return transfer % _TAG_SPAN

    def _check_rows(self, transfer: int, rows: int) -> None:
        if not 0 < rows <= self.max_rows:
            raise RuntimeError(
                f"buffered hand-off stage {self.rank}: transfer {transfer} of {rows} "
                f"rows, the hand-off holds 1 to {self.max_rows}"
            )

    def _raise_send_failure(self) -> None:
        with self._cv:
            if self._error is not None:
                raise RuntimeError(
                    f"buffered hand-off stage {self.rank}: the send thread failed"
                ) from self._error
        with self._post_cv:
            if self._post_error is not None:
                raise RuntimeError(
                    f"buffered hand-off stage {self.rank}: the posting thread failed"
                ) from self._post_error

    def _wait_for_receive_flags(self) -> None:
        """Waits until posting one more transfer keeps at most
        ``self.live_receives`` receive calls outstanding (one per transfer: its
        tensors are posted together). Runs on the posting thread; the
        scheduler thread appends a fence after each forward that received,
        and has launched every earlier forward before it queues a post."""
        while self._landing and len(self._landing) + 1 > self.live_receives:
            _, fence = self._landing.popleft()
            with torch.profiler.record_function("pp_buffered_wait_receive_flags"):
                fence.synchronize()

    def _one(self, dtype: torch.dtype) -> torch.Tensor:
        """A device scalar one of ``dtype``: multiplying by it makes a tensor a
        program's output."""
        one = self._ones.get(dtype)
        if one is None:
            one = torch.ones((), dtype=dtype, device=self.device)
            self._ones[dtype] = one
        return one

    @staticmethod
    def _wire_shape(rows: int, width: int) -> tuple[int, int]:
        """The shape a [rows, width] tensor travels in.

        A transfer is a byte copy between the sender's buffer and a buffer the
        receive allocates row-major. XLA lays a program output out by its shape
        (GPT-OSS: bf16[512, 2880] tiles column-major, 2949120 bytes, against
        3014656 row-major), and a layout that differs at the same byte size
        would scramble the copy silently. So every tensor travels as
        [rows * width / 128, 128], which both sides lay out row-major without
        padding, aligned widths included; a tensor whose size is not a multiple
        of 128 travels as it is.
        """
        if rows * width % _WIRE_WIDTH:
            return rows, width
        return rows * width // _WIRE_WIDTH, _WIRE_WIDTH

    def _to_wire(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` in its wire shape, as a tensor of its own."""
        shape = self._wire_shape(int(x.shape[0]), int(x.shape[1]))
        if tuple(x.shape) == shape:
            return x
        # A reshape alone is a view, which is handed on as its base buffer; a
        # clone() of it is not safe to send either (its device buffer can be
        # deleted under isend: "CopyToRemoteDevice() called on deleted or
        # donated buffer", or a segfault), while a program's output is.
        return x.reshape(shape) * self._one(x.dtype)

    def _from_wire(self, x: torch.Tensor, rows: int, width: int) -> torch.Tensor:
        """A received tensor back in [rows, width], as a program's output: the
        layout the compiled forward takes."""
        if tuple(x.shape) == (rows, width):
            return x
        return x.reshape(rows, width) * self._one(x.dtype)

    def _post(
        self, transfer: int, rows: int, *, threaded: bool = False
    ) -> tuple[torch.Tensor, ...]:
        """Posts the receives of one transfer of ``rows`` rows and returns the
        tensors they land in, in their wire shapes. ``threaded``: called from
        the posting thread (for the post-time log)."""
        self._check_rows(transfer, rows)
        started = time.perf_counter()
        send_phase = self._send_phase
        received = [
            self._transport.landing_buffer(
                self._wire_shape(rows, width), dtype, self.device
            )
            for width, dtype in zip(self.widths, self.dtypes)
        ]
        alloc_done = time.perf_counter()
        # The work does not wait for the data; the forward that reads the
        # tensors runs after they land.
        self._transport.recv_list(received, src=self.prev, tag=self._tag(transfer))
        ended = time.perf_counter()
        recv_s = ended - alloc_done
        free_after_bytes: int | None = None
        if recv_s >= _SLOW_RECV_LOG_THRESHOLD_S and self.device.type != "cpu":
            try:
                free_after_bytes, _ = _device_memory_info(self.device)
            except Exception:
                free_after_bytes = None
        self._note_post(
            ended - started,
            threaded=threaded,
            alloc_s=alloc_done - started,
            recv_s=recv_s,
            send_phase=send_phase,
            live_count=len(self._landing) + 1,
            free_after_bytes=free_after_bytes,
        )
        return tuple(received)

    def _note_post(
        self,
        seconds: float,
        *,
        threaded: bool = False,
        alloc_s: float = 0.0,
        recv_s: float = 0.0,
        send_phase: str = "idle",
        live_count: int = 0,
        free_after_bytes: int | None = None,
    ) -> None:
        """Track how long posting a receive takes (the allocation and a store
        round trip), on the scheduler thread or, when ``threaded``, on the
        posting thread. Every _POST_LOG_EVERY posts, log the mean and max of
        that window and how many posts took the thread, and start a new
        window, so one slow post shows up in one log line only."""
        self._post_count += 1
        self._thread_posts += int(threaded)
        self._post_total_s += seconds
        if seconds >= self._post_max_s:
            self._post_max_s = seconds
            self._post_max_send_phase = send_phase
        self._post_alloc_max_s = max(self._post_alloc_max_s, alloc_s)
        self._post_recv_max_s = max(self._post_recv_max_s, recv_s)
        self._post_live_max = max(self._post_live_max, live_count)
        if free_after_bytes is not None:
            if self._post_slow_min_free_bytes is None:
                self._post_slow_min_free_bytes = free_after_bytes
            else:
                self._post_slow_min_free_bytes = min(
                    self._post_slow_min_free_bytes, free_after_bytes
                )
        if self._post_count % _POST_LOG_EVERY == 0:
            slow_free_suffix = (
                f", slow_min_free={self._post_slow_min_free_bytes / (1 << 30):.2f} GiB"
                if self._post_slow_min_free_bytes is not None
                else ""
            )
            logger.info(
                "buffered hand-off stage %d: %d receives posted; the last %d took "
                "%.3f ms mean, %.3f ms max, %d of them on the posting thread "
                "(alloc max %.3f ms, recv max %.3f ms, max_send_phase=%s, "
                "live_max=%d/%d%s)",
                self.rank,
                self._post_count,
                _POST_LOG_EVERY,
                1000 * self._post_total_s / _POST_LOG_EVERY,
                1000 * self._post_max_s,
                self._thread_posts,
                1000 * self._post_alloc_max_s,
                1000 * self._post_recv_max_s,
                self._post_max_send_phase,
                self._post_live_max,
                self.live_receives,
                slow_free_suffix,
            )
            self._post_total_s = 0.0
            self._post_max_s = 0.0
            self._post_alloc_max_s = 0.0
            self._post_recv_max_s = 0.0
            self._post_max_send_phase = "idle"
            self._post_live_max = 0
            self._post_slow_min_free_bytes = None
            self._thread_posts = 0

    def _note_wait(self, seconds: float) -> None:
        """Track how long the scheduler waits for its queued receive to be
        posted before launching the forward, logged per window as _note_post."""
        self._wait_count += 1
        self._wait_total_s += seconds
        self._wait_max_s = max(self._wait_max_s, seconds)
        if self._wait_count % _POST_LOG_EVERY == 0:
            logger.info(
                "buffered hand-off stage %d: the scheduler waited for the last %d "
                "receives to be posted %.3f ms mean, %.3f ms max",
                self.rank,
                _POST_LOG_EVERY,
                1000 * self._wait_total_s / _POST_LOG_EVERY,
                1000 * self._wait_max_s,
            )
            self._wait_total_s = 0.0
            self._wait_max_s = 0.0

    def _zero_residual(self, rows: int) -> torch.Tensor:
        zero = self._zero_residuals.get(rows)
        if zero is None:
            zero = torch.zeros(
                (rows, self.hidden), dtype=self.dtype, device=self.device
            )
            self._zero_residuals[rows] = zero
        return zero

    # -- protocol -------------------------------------------------------------
    def begin_iteration(self, has_batch: bool) -> None:
        """Called once per scheduler iteration, before its forward if any."""
        self._raise_send_failure()
        self._has_batch = bool(has_batch)
        self._received_this_iteration = False
        if has_batch:
            self.transfers += 1
            self.forwards += 1
            self._current = self.transfers

    def post_receive(self, rows: int) -> Callable[[], dict[str, torch.Tensor]] | None:
        """Before a forward of ``rows`` padded tokens: queue its receives for
        the posting thread and return a callable that waits until they are
        posted and returns the incoming activations; None on stage 0. Call it
        right before the forward is launched."""
        if not self._has_batch:
            raise RuntimeError(
                f"buffered hand-off stage {self.rank}: receive() outside an "
                "iteration with a batch"
            )
        if self.rank == 0:
            return None
        transfer = self._current
        self._check_rows(transfer, rows)
        landing: Future = Future()
        with self._post_cv:
            idle = not self._to_post and not self._posting
            if idle:
                # Fences that have already passed free their receive flags
                # without a wait.
                while self._landing and _passed(self._landing[0][1]):
                    self._landing.popleft()
            # With the posting thread idle and a receive slot free, the post
            # needs no fence wait, so it runs here, without a thread hop.
            inline = idle and len(self._landing) + 1 <= self.live_receives
        if inline:
            try:
                with torch.profiler.record_function("pp_buffered_post"):
                    landing.set_result(self._post(transfer, rows))
            except BaseException as exc:
                raise RuntimeError(
                    f"buffered hand-off stage {self.rank}: posting transfer "
                    f"{transfer} failed"
                ) from exc
        else:
            if self._post_thread is None:
                self._post_thread = threading.Thread(
                    target=self._post_loop, name="pp-buffered-post", daemon=True
                )
                self._post_thread.start()
            with self._post_cv:
                self._to_post.append((transfer, rows, landing))
                self._post_cv.notify_all()
        self._received_this_iteration = True

        def wait() -> dict[str, torch.Tensor]:
            # Clear the closure's reference to ``landing`` as soon as we take
            # ownership so callers that retain the ``wait`` callable across
            # deferred output syncs or empty iterations do not pin the wire
            # landing tensors in HBM.
            nonlocal landing
            fut = landing
            if fut is None:
                raise RuntimeError(
                    f"buffered hand-off stage {self.rank}: transfer {transfer} "
                    "was already awaited"
                )
            landing = None
            started = time.perf_counter()
            with torch.profiler.record_function("pp_buffered_wait_posted"):
                error = fut.exception()
            self._note_wait(time.perf_counter() - started)
            if error is not None:
                raise RuntimeError(
                    f"buffered hand-off stage {self.rank}: posting transfer "
                    f"{transfer} failed"
                ) from error
            received = fut.result()
            del fut
            for x in received:
                self._transport.wait_landed(x)
            unpacked = tuple(
                self._from_wire(x, rows, width)
                for x, width in zip(received, self.widths)
            )
            del received
            return self.unpack(unpacked, rows)

        return wait

    def receive(self, rows: int) -> dict[str, torch.Tensor] | None:
        """post_receive and wait for it: the incoming activations of a forward
        of ``rows`` padded tokens; None on stage 0."""
        pending = self.post_receive(rows)
        return None if pending is None else pending()

    def receive_batch(self, batch: Any) -> Callable[[], dict[str, torch.Tensor]] | None:
        """post_receive at the padded token count of ``batch``'s forward. The
        scheduler calls the result right before launching the forward
        (scheduler_pp_mixin._pp_launch_batch)."""
        if self.rank == 0:
            return self.post_receive(0)
        assert self.rows_of is not None, (
            "the buffered hand-off needs rows_of to size receives"
        )
        return self.post_receive(self.rows_of(batch))

    def _post_loop(self) -> None:
        """The posting thread: posts queued receives in transfer order, each
        once at most _MAX_RECEIVES stay outstanding."""
        while True:
            with self._post_cv:
                self._post_cv.wait_for(
                    lambda: bool(self._to_post) or self._post_closing
                )
                if not self._to_post:
                    return
                transfer, rows, landing = self._to_post.popleft()
                self._posting = True
            try:
                self._wait_for_receive_flags()
                with torch.profiler.record_function("pp_buffered_post"):
                    received = self._post(transfer, rows, threaded=True)
            except BaseException as exc:  # re-raised on the scheduler thread
                logger.exception(
                    "buffered hand-off stage %d: posting transfer %d failed",
                    self.rank,
                    transfer,
                )
                with self._post_cv:
                    self._post_error = exc
                    failed = [landing, *(queued[2] for queued in self._to_post)]
                    self._to_post.clear()
                for future in failed:
                    future.set_exception(exc)
                return
            with self._post_cv:
                self._posting = False
            landing.set_result(received)

    def unpack(
        self, received: tuple[torch.Tensor, ...], rows: int
    ) -> dict[str, torch.Tensor]:
        """The forward's inputs: the sum arrives as the hidden states, the
        residual is zero."""
        tensors = {HIDDEN_STATES: received[0], RESIDUAL: self._zero_residual(rows)}
        if self.num_aux:
            tensors[AUX_HIDDEN_STATES_PROXY_KEY] = received[1]
        return tensors

    def merge(
        self, tensors: dict[str, torch.Tensor | None]
    ) -> tuple[torch.Tensor, ...]:
        """The outgoing tensors of a forward: its hidden states plus the
        residual when it returns one, then the aux slots; each its own
        storage."""
        aux = {AUX_HIDDEN_STATES_PROXY_KEY} if self.num_aux else set()
        if set(tensors) not in ({HIDDEN_STATES} | aux, set(self.KEYS) | aux):
            raise ValueError(
                f"the buffered hand-off requires {sorted({HIDDEN_STATES} | aux)} "
                f"and an optional {RESIDUAL}, got {sorted(tensors)}"
            )
        total = tensors[HIDDEN_STATES]
        if tensors.get(RESIDUAL) is not None:
            total = total + tensors[RESIDUAL]
        if total.dtype != self.dtype:
            raise ValueError(
                f"the buffered hand-off carries {self.dtype}, got {total.dtype}"
            )
        outgoing = [total]
        if self.num_aux:
            aux = tensors[AUX_HIDDEN_STATES_PROXY_KEY]
            if int(aux.shape[-1]) != self.widths[1]:
                raise ValueError(
                    f"the buffered hand-off carries {self.widths[1]} aux columns, "
                    f"got {int(aux.shape[-1])}"
                )
            if aux.dtype != self.aux_dtype:
                raise ValueError(
                    f"the buffered hand-off carries {self.aux_dtype} aux activations, "
                    f"got {aux.dtype}"
                )
            outgoing.append(aux)
        # Sending a view would make its copy on the send thread; copy here,
        # on the thread that traces the forward.
        # (A program's output, not clone(): see _to_wire.)
        return tuple(x if x._base is None else x * self._one(x.dtype) for x in outgoing)

    def end_iteration(
        self,
        tensors: dict[str, torch.Tensor] | None,
        *,
        wait_for_room: bool = True,
    ) -> None:
        """After the forward (``tensors`` = its outgoing activations; None
        without a forward or on the last stage): queue them for the next
        stage. When ``wait_for_room=False``, allow the already-budgeted
        ``depth + 1``-th outgoing transfer to enter the queue immediately so
        the caller can retire the completed earlier micro-batch before calling
        ``wait_send_slot()``."""
        self._raise_send_failure()
        if not self._has_batch:
            if tensors is not None:
                raise RuntimeError(
                    f"buffered hand-off stage {self.rank}: outgoing activations "
                    "from an iteration without a batch"
                )
            return
        if self._received_this_iteration:
            # The forward that read the receive must be submitted before the
            # fence that tells when its data has landed.
            self._transport.flush_all()
            self._landing.append((self._current, self._transport.fence()))
        if self.rank == self.last:
            return
        if tensors is None:
            raise RuntimeError(
                f"buffered hand-off stage {self.rank}: forward {self._current} "
                "produced nothing to hand on"
            )
        outgoing = self.merge(tensors)
        rows = int(outgoing[0].shape[0])
        self._check_rows(self._current, rows)
        if any(int(x.shape[0]) != rows for x in outgoing):
            raise RuntimeError(
                f"buffered hand-off stage {self.rank}: forward {self._current} hands "
                f"on tensors of different row counts {[tuple(x.shape) for x in outgoing]}"
            )
        outgoing = tuple(self._to_wire(x) for x in outgoing)
        self._transport.flush(outgoing)
        self._queue_send(self._current, outgoing, wait_for_room=wait_for_room)

    # -- sending --------------------------------------------------------------
    def _queue_send(
        self,
        transfer: int,
        outgoing: tuple[torch.Tensor, ...],
        *,
        wait_for_room: bool = True,
    ) -> None:
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._send_loop, name="pp-buffered-send", daemon=True
            )
            self._thread.start()
        limit = self.depth if wait_for_room else self.depth + 1
        with self._cv:
            self._wait_below(limit)
            self._sends.append((transfer, outgoing))
            self._cv.notify_all()

    def _wait_below(self, limit: int) -> None:
        """Called with the send condition held."""
        if len(self._sends) >= limit and self._error is None:
            with torch.profiler.record_function("pp_buffered_full"):
                self._cv.wait_for(
                    lambda: len(self._sends) < limit or self._error is not None
                )
        if self._error is not None:
            raise RuntimeError(
                f"buffered hand-off stage {self.rank}: the send thread failed"
            ) from self._error

    def wait_send_slot(self) -> None:
        """Restore the depth bound before the next forward builds its output."""
        with self._cv:
            self._wait_below(self.depth + 1)

    def _send(self, transfer: int, outgoing: tuple[torch.Tensor, ...]) -> None:
        """Sends one transfer once its tensors exist on the device and returns
        when the copies are done; runs on the send thread."""
        self._send_phase = "materialize"
        try:
            self._transport.materialize(outgoing)
            self._send_phase = "send"
            self._transport.send_list(
                list(outgoing), dst=self.next, tag=self._tag(transfer)
            ).wait()
        finally:
            self._send_phase = "idle"

    def _send_loop(self) -> None:
        while True:
            with self._cv:
                self._cv.wait_for(lambda: bool(self._sends) or self._closing)
                if not self._sends:
                    return
                # Stays queued, and counts against the depth, until sent.
                transfer, outgoing = self._sends[0]
            error: BaseException | None = None
            try:
                self._send(transfer, outgoing)
            except BaseException as exc:  # re-raised on the scheduler thread
                logger.exception(
                    "buffered hand-off stage %d: sending transfer %d failed",
                    self.rank,
                    transfer,
                )
                error = exc
            with self._cv:
                if error is not None:
                    self._error = error
                    self._sends.clear()
                    self._cv.notify_all()
                    return
                # Releases the tensors: the copies are done.
                self._sends.popleft()
                self.sent += 1
                self._cv.notify_all()

    def close(self) -> None:
        """Waits until every queued post and send is done, stops the posting
        and send threads and raises their failure."""
        if self._post_thread is not None:
            with self._post_cv:
                self._post_closing = True
                self._post_cv.notify_all()
            self._post_thread.join()
            self._post_thread = None
            self._post_closing = False
        if self._thread is not None:
            with self._cv:
                self._closing = True
                self._cv.notify_all()
            self._thread.join()
            self._thread = None
            self._closing = False
        self._raise_send_failure()

    def reserve_bytes(self, zero_residual_rows: int) -> int:
        """hbm_reserve_bytes for this stage's hand-off."""
        return hbm_reserve_bytes(
            max_rows=self.max_rows,
            hidden=self.hidden,
            num_aux=self.num_aux,
            dtype=self.dtype,
            aux_dtype=self.aux_dtype,
            depth=self.depth,
            zero_residual_rows=zero_residual_rows,
            aux_hidden=self.aux_hidden,
            max_receives=self.max_receives,
            live_receives=self._explicit_live_receives,
            has_prev=self.prev is not None,
            has_next=self.next is not None,
        )

    def check_hbm(self, zero_residual_rows: int) -> int:
        """At start-up, checks that the device can hold the hand-off's worst
        case (reserve_bytes) on top of the model and the KV cache, so a
        shortfall fails here rather than as an out-of-memory error under load.
        Returns the bytes checked."""
        nbytes = self.reserve_bytes(zero_residual_rows)
        try:
            self._transport.check_free(nbytes, self.device)
        except Exception as exc:
            num_recvs = self.max_receives if self.prev is not None else 0
            live_recvs = self.live_receives if self.prev is not None else 0
            num_sends = (self.depth + 1) if self.next is not None else 0
            recv_desc = (
                f"{live_recvs}/{num_recvs} live/reserved receives"
                if live_recvs != num_recvs
                else f"{num_recvs} receives"
            )
            raise RuntimeError(
                f"buffered hand-off stage {self.rank}: the device cannot hold the "
                f"hand-off's worst case of {nbytes / (1 << 30):.2f} GiB "
                f"({recv_desc} and {num_sends} sends of "
                f"{self.max_rows} rows) next to the KV cache. Lower "
                "--mem-fraction-static or --max-total-tokens, or "
                "SGLANG_TPU_PP_BUFFERED_SEND_DEPTH / "
                "SGLANG_TPU_PP_BUFFERED_MAX_RECEIVES / "
                "SGLANG_TPU_PP_BUFFERED_LAST_STAGE_LIVE_RECEIVES."
            ) from exc
        return nbytes

    # -- warmup and self-test -------------------------------------------------
    def warmup_merge(self, row_buckets: Iterable[int]) -> None:
        """Compile, for every bucket a forward hands on, the programs a
        transfer runs around the forward: the outgoing sum and its wire copy
        on a sending stage, and the copy back from the wire on a receiving
        one. Otherwise each compiles at the first request of its bucket.

        Buckets are walked in ascending order so the largest bucket runs last,
        and receiving stages pre-allocate their permanent zero residuals here
        at startup rather than lazily pinning them in the dynamic HBM heap
        during live serving."""
        for rows in sorted(row_buckets):
            if rows > self.max_rows:
                continue
            programs: list[torch.Tensor] = []
            if self.rank != self.last:
                zeros = {
                    key: torch.zeros(
                        (rows, self.hidden), dtype=self.dtype, device=self.device
                    )
                    for key in self.KEYS
                }
                if self.num_aux:
                    zeros[AUX_HIDDEN_STATES_PROXY_KEY] = torch.zeros(
                        (rows, self.widths[1]), dtype=self.aux_dtype, device=self.device
                    )
                programs.extend(self._to_wire(x) for x in self.merge(zeros))
            if self.rank > 0:
                self._zero_residual(rows)
                for width, dtype in zip(self.widths, self.dtypes):
                    wire = self._transport.landing_buffer(
                        self._wire_shape(rows, width), dtype, self.device
                    )
                    programs.append(self._from_wire(wire, rows, width))
            self._transport.flush(programs)

    def _probe_pattern(
        self, global_rank: int, rows: int, width: int, dtype: torch.dtype
    ) -> torch.Tensor:
        """What the self-test sends from ``global_rank``: values in [1, 2) in
        steps of 1/128, which bfloat16 holds exactly at any rank, varying
        along both axes so a transposed or padded layout does not compare
        equal. The rank shifts the phase, so senders whose global ranks differ
        by less than 128 send different patterns."""
        r = torch.arange(rows, dtype=torch.float32).unsqueeze(1)
        c = torch.arange(width, dtype=torch.float32).unsqueeze(0)
        pattern = 1 + torch.remainder(3 * r + c + 7 * global_rank, 128) / 128
        return pattern.to(dtype)

    def probe(self) -> bool:
        """One transfer of every carried tensor from each device to its column
        in the next stage, at a real bucket size and a pattern that varies by
        row and column; True when all of what arrived is what the previous
        stage's device of this column sent (stage 0 receives nothing)."""
        assert self.transfers == 0
        self.transfers = 1
        rows = min(512, self.max_rows)
        received: tuple[torch.Tensor, ...] = ()
        try:
            # Every stage posts before it sends, and a send waits only for the
            # next stage's post, so the chain completes from the last stage.
            if self.prev is not None:
                received = self._post(self.transfers, rows)
            if self.next is not None:
                # Made on the device by a program, as a forward's output is.
                sent = tuple(
                    self._to_wire(
                        self._probe_pattern(self.global_rank, rows, width, dtype).to(
                            self.device
                        )
                        * self._one(dtype)
                    )
                    for width, dtype in zip(self.widths, self.dtypes)
                )
                self._transport.materialize(sent)
                self._transport.send_list(
                    list(sent), dst=self.next, tag=self._tag(self.transfers)
                ).wait()
            ok = True
            for x, width, dtype in zip(received, self.widths, self.dtypes):
                self._transport.wait_landed(x)
                want = self._probe_pattern(self.prev, rows, width, dtype)
                got = self._from_wire(x, rows, width).cpu()
                ok = ok and bool(torch.equal(got, want))
        except Exception as exc:
            raise RuntimeError(
                f"buffered hand-off stage {self.rank}: the hand-off self-test failed. "
                f"{_LIBTPU_REQUIREMENT}."
            ) from exc
        return ok


def build_pp_buffered_handoff(
    pp_group: GroupCoordinator,
    *,
    world_group: GroupCoordinator,
    max_rows: int,
    hidden: int,
    num_aux: int = 0,
    dtype: torch.dtype,
    aux_dtype: torch.dtype | None = None,
    aux_hidden: int | None = None,
    device: torch.device,
    depth: int,
    max_receives: int = _MAX_RECEIVES,
    live_receives: int | None = None,
    rows_of: Callable[[Any], int],
) -> PPBufferedHandoff:
    """Create the stage's buffered hand-off on the device and verify the routing."""
    rank = pp_group.rank_in_group
    size = pp_group.world_size
    handoff = PPBufferedHandoff(
        rank=rank,
        size=size,
        pp_ranks=tuple(pp_group.ranks),
        hidden=hidden,
        num_aux=num_aux,
        dtype=dtype,
        aux_dtype=aux_dtype,
        aux_hidden=aux_hidden,
        device=device,
        max_rows=max_rows,
        depth=depth,
        max_receives=max_receives,
        live_receives=live_receives,
        rows_of=rows_of,
    )
    ok = handoff.probe()
    verdicts: list = [None] * world_group.world_size
    torch.distributed.all_gather_object(verdicts, bool(ok), group=world_group.cpu_group)
    if not all(verdicts):
        raise RuntimeError(
            f"buffered hand-off stage {rank}: the hand-off self-test failed (rank "
            f"verdicts {verdicts}, column ranks {tuple(pp_group.ranks)}). "
            f"{_LIBTPU_REQUIREMENT}."
        )
    logger.info(
        "buffered hand-off stage %d/%d: point-to-point hand-off from %s to %s, "
        "depth %d, live_receives %d/%d, carries widths %s in %s, up to %d rows",
        rank,
        size,
        handoff.prev,
        handoff.next,
        depth,
        handoff.live_receives,
        handoff.max_receives,
        handoff.widths,
        handoff.dtypes,
        max_rows,
    )
    return handoff
