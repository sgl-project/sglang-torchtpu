from __future__ import annotations

import collections
import logging
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Optional

import torch

from sglang.srt.managers.utils import GenerationBatchResult, _async_d2h
from sglang.srt.speculative.eagle_info import EagleDraftInput
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.speculative.draft_info import HostPaddedDraftInput
from sglang_tpu.experimental.speculative import packed_result as _packed_result
from sglang_tpu.experimental.speculative.packed_result import (
    PackedResult,
    copy_packed_result,
    residual_fields,
)

logger = logging.getLogger(__name__)


def _sync_d2h(tensor: torch.Tensor) -> torch.Tensor:
    """Blocking device-to-host copy (SGLANG_TPU_SYNC_DRAFT_TAIL_D2H): a failed
    transfer raises on the copy thread instead of only being logged."""
    return tensor.to("cpu", non_blocking=False)


def _early_d2h(tensor: torch.Tensor) -> torch.Tensor:
    """Non-blocking device-to-host copy into a new host tensor: TorchTPU keeps
    the destination pointer and completes it behind the stream's next event."""
    return tensor.to("cpu", non_blocking=True)


# SGLANG_TPU_DSV41_RESULT_READ_ON_MAIN values.
_READ_ON_MAIN_MODES = ("sync", "early", "check")
_READ_ON_MAIN_LOGGED: set = set()


def _read_on_main_mode(packs: bool, sync_draft_tail: bool) -> Optional[str]:
    """SGLANG_TPU_DSV41_RESULT_READ_ON_MAIN for a worker, fixed per process (the
    flag is read first; flag off logs nothing). Only packed results are read on
    the scheduler thread, so it needs SGLANG_TPU_DSV41_PACKED_RESULT_D2H; a
    blocking tail copy (SGLANG_TPU_SYNC_DRAFT_TAIL_D2H) forces "sync", where a
    failed transfer raises as it does on the copy thread."""
    mode = tpu_envs.SGLANG_TPU_DSV41_RESULT_READ_ON_MAIN.get().strip().lower()
    if not mode:
        return None
    if mode not in _READ_ON_MAIN_MODES:
        raise ValueError(
            f"SGLANG_TPU_DSV41_RESULT_READ_ON_MAIN={mode!r}: expected one of "
            f"{_READ_ON_MAIN_MODES} or empty"
        )
    if not packs:
        used, why = None, "packed_result_d2h_off"
    elif sync_draft_tail and mode != "sync":
        used, why = "sync", f"sync_draft_tail_d2h requested={mode}"
    else:
        used, why = mode, "packed_result_d2h"
    if (used, why) not in _READ_ON_MAIN_LOGGED:
        _READ_ON_MAIN_LOGGED.add((used, why))
        logger.info(
            "[dsv41] site=result_read_on_main used=%s mode=%s why=%s",
            used is not None,
            used,
            why,
        )
    return used


class MainThreadRead:
    """copy_done of a packed DSpark result that the scheduler thread reads
    itself (SGLANG_TPU_DSV41_RESULT_READ_ON_MAIN), instead of a copy-thread
    submission whose Future the scheduler waits on.

    The copy thread's blocking D2H returns into Python, so it must take the GIL
    back before its Future completes; when that falls in the scheduler's wait for
    the result, the scheduler waits for the thread's wake-up and GIL hand-off.
    Here no other thread is involved. ``issue`` reads the packed tensor on the
    worker's own main-thread stream: a non_blocking D2H plus the event record
    ("early" / "check"), or the blocking D2H the copy thread uses ("sync").
    ``synchronize`` issues it if nothing has, then waits for the event. The
    result's fields become views of the host copy at issue, as on the thread
    (unpack_host reads no data); they are read only after ``synchronize``."""

    __slots__ = (
        "event",
        "_worker",
        "_result",
        "_packed",
        "_return_logprob",
        "_return_hidden_states",
        "_host",
        "_issued",
    )

    def __init__(
        self,
        worker: "TPUAsyncCopyWorker",
        event,
        result: GenerationBatchResult,
        packed: PackedResult,
        return_logprob: bool,
        return_hidden_states: bool,
    ) -> None:
        self.event = event
        self._worker = worker
        self._result = result
        self._packed = packed
        self._return_logprob = return_logprob
        self._return_hidden_states = return_hidden_states
        self._host: Optional[torch.Tensor] = None
        self._issued = False

    @property
    def issued(self) -> bool:
        return self._issued

    def record(self) -> None:
        self.event.record()

    def issue(self, site: str) -> None:
        """Start the read on this thread (once); ``site`` names the caller for
        the engagement counters."""
        if self._issued:
            return
        self._issued = True
        worker = self._worker
        d2h = _sync_d2h if worker.read_on_main == "sync" else _early_d2h
        # Holds the host copy: TorchTPU writes into its storage until the event.
        self._host = worker._copy(
            self._result,
            None,
            self._return_logprob,
            self._return_hidden_states,
            self._packed,
            d2h=d2h,
            stream=worker.main_stream,
        )
        worker._count_read(site)

    def synchronize(self) -> None:
        if not self._issued:
            self.issue("synchronize")
        self.event.synchronize()
        if self._worker.read_on_main == "check" and self._packed is not None:
            self._check()
        # Drop the device tensor once read (the thread path's submission does).
        self._packed = None

    def query(self) -> bool:
        """Whether synchronize() would return without blocking: never before the
        read is issued."""
        return self._issued and self.event.query()

    def _check(self) -> None:
        """"check": the blocking read of the same tensor must equal the early
        one bitwise. On a mismatch the result takes the blocking read's views
        (the served values are the thread path's) and the mismatch is logged."""
        from sglang_tpu.experimental.speculative.packed_result import unpack_host

        packed, host = self._packed, self._host
        ref = packed.tensor.to("cpu")
        same = (
            host is not None
            and host.dtype == ref.dtype
            and host.shape == ref.shape
            and torch.equal(host, ref)
        )
        self._worker._count_check(same)
        if not same:
            logger.error(
                "[dsv41] site=result_read_on_main check mismatch: early=%s blocking=%s",
                None if host is None else host.tolist(),
                ref.tolist(),
            )
            result = self._result
            (
                result.next_token_ids,
                result.accept_lens,
                result.block_accept_lens,
            ) = unpack_host(ref, packed)
            self._host = ref


class TpuAsyncCopyEvent:
    """Like torch.cuda.Event(), but for an async copy.

    Call record() on the copy worker's stream after submitting the copies, and
    synchronize() to block until the copy's results are ready.
    """

    def __init__(self, event, submitted: Future[Optional[torch.Tensor]]) -> None:
        self.event = event
        self.submitted = submitted

    def record(self) -> None:
        self.event.record()

    def synchronize(self) -> None:
        """Wait for submission and transfer, propagating worker errors."""
        self.submitted.result()
        self.event.synchronize()

    def query(self) -> bool:
        """Return whether synchronize() would return without blocking.

        The worker records the event last and an unrecorded event reports
        done, so the event counts only once the submission has finished. A
        failed submission reports done so synchronize() raises its error.
        """
        if not self.submitted.done():
            return False
        if self.submitted.exception() is not None:
            return True
        return self.event.query()


def _draft_tail(result: GenerationBatchResult) -> Optional[torch.Tensor]:
    """Tail: a small tensor produced after the step's last KV write; copying it
    to host makes copy_done cover those writes, so the KV free fence can free pages."""
    draft_input = result.next_draft_input
    if isinstance(draft_input, HostPaddedDraftInput):
        # The experimental worker's commit also writes KV after verify;
        # idle steps write no freeable KV and carry none.
        return draft_input.kv_fence_tail
    if isinstance(draft_input, EagleDraftInput):
        return draft_input.topk_index
    return None


class TPUAsyncCopyWorker:
    """Keep TPU buffer-materialization waits off the scheduler thread.

    This is a workaround for TorchTPU's tensor.to("cpu", non_blocking=True):
    copy submission can still block waiting for the source TPU buffer handle.
    """

    def __init__(self, copy_draft_tail: bool = False) -> None:
        self.copy_draft_tail = copy_draft_tail
        # SGLANG_TPU_SYNC_DRAFT_TAIL_D2H: read once per worker; the tail copy blocks
        # the copy thread, so a failed transfer raises into copy_done.synchronize()
        # (query() reports a failed submission as done so its caller synchronizes and
        # sees the error; KvFreeFence.on_forward_done synchronizes before releasing).
        self.sync_draft_tail = (
            copy_draft_tail and tpu_envs.SGLANG_TPU_SYNC_DRAFT_TAIL_D2H.get()
        )
        if self.sync_draft_tail:
            logger.info("[tpu] site=sync_draft_tail_d2h used=True")
        self.device_module = torch.get_device_module("tpu")
        self.device_index = torch.accelerator.current_device_index()
        # TPU events track work by stream. Keep copy events from capturing
        # unrelated work submitted by the scheduler.
        self.stream = self.device_module.Stream(device=self.device_index)
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="result-copy"
        )
        # SGLANG_TPU_DSV41_RESULT_READ_ON_MAIN: packed results read on the
        # scheduler thread, on a stream of their own (the copy thread keeps
        # self.stream), oldest first.
        # Only results the spec worker packed take it (each submit checks).
        self.read_on_main = _read_on_main_mode(
            tpu_envs.SGLANG_TPU_DSV41_PACKED_RESULT_D2H.get(), self.sync_draft_tail
        )
        self.main_stream = (
            None
            if self.read_on_main is None
            else self.device_module.Stream(device=self.device_index)
        )
        self._pending_reads: collections.deque = collections.deque()
        self._read_counts = collections.Counter()
        if self.read_on_main is not None:
            _packed_result.MAIN_THREAD_READER[0] = self

    def issue_pending_reads(self, site: str) -> None:
        """Issue every packed read not issued yet (oldest first)."""
        pending = self._pending_reads
        while pending:
            pending.popleft().issue(site)

    def _count_read(self, site: str) -> None:
        counts = self._read_counts
        counts[site] += 1
        total = counts["synchronize"] + counts["draft"] + counts["submit"]
        if total == 1 or total % _READ_ON_MAIN_LOG_EVERY == 0:
            logger.info(
                "[dsv41] site=result_read_on_main mode=%s reads=%d issued_at "
                "draft=%d submit=%d synchronize=%d checked=%d mismatches=%d",
                self.read_on_main,
                total,
                counts["draft"],
                counts["submit"],
                counts["synchronize"],
                counts["checked"],
                counts["mismatch"],
            )

    def _count_check(self, same: bool) -> None:
        self._read_counts["checked"] += 1
        if not same:
            self._read_counts["mismatch"] += 1

    def submit(
        self,
        result: GenerationBatchResult,
        return_logprob: bool,
        return_hidden_states: bool,
    ) -> None:
        """Run result.copy_to_cpu(...) asynchronously on the worker.

        Consumers must call result.copy_done.synchronize() before reading the results.
        """
        event = result.copy_done
        # SGLANG_TPU_DSV41_PACKED_RESULT_D2H: the packed result is also the tail.
        packed = getattr(result, "_tpu_packed_result", None)
        if self.read_on_main is not None:
            # The previous result's read, if no draft launch issued it.
            self.issue_pending_reads("submit")
            if packed is not None and not residual_fields(
                result, return_logprob, return_hidden_states
            ):
                read = MainThreadRead(
                    self, event, result, packed, return_logprob, return_hidden_states
                )
                result.copy_done = read
                if self.read_on_main != "sync":
                    self._pending_reads.append(read)
                return
        tail = _draft_tail(result) if self.copy_draft_tail else None
        if packed is not None:
            tail = None
        if tail is not None and tail._base is not None:
            # A view of a pool the next step donates: clone it here, on the scheduler's
            # stream ahead of that step, so the copy thread never reads a donated buffer.
            tail = tail.clone()
        submitted = self.executor.submit(
            self._copy, result, tail, return_logprob, return_hidden_states, packed
        )
        result.copy_done = TpuAsyncCopyEvent(event, submitted)

    def close(self) -> None:
        """Drain copy submissions and stop the worker; transfers may still be pending."""
        self.executor.shutdown(wait=True)
        self._pending_reads.clear()
        if _packed_result.MAIN_THREAD_READER[0] is self:
            _packed_result.MAIN_THREAD_READER[0] = None

    @torch.inference_mode()
    def _copy(
        self,
        result: GenerationBatchResult,
        tail: Optional[torch.Tensor],
        return_logprob: bool,
        return_hidden_states: bool,
        packed: Optional[PackedResult] = None,
        *,
        d2h=None,
        stream=None,
    ) -> Optional[torch.Tensor]:
        """The copy thread's copy; MainThreadRead.issue runs it on the scheduler
        thread with its own ``d2h`` and ``stream``."""
        with (
            torch.accelerator.device_index(self.device_index),
            self.device_module.stream(self.stream if stream is None else stream),
        ):
            if packed is not None:
                # One D2H and one record. The packed tensor is the commit's KV
                # fence tail, so copy_done covers that write as the tail copy did;
                # under SGLANG_TPU_SYNC_DRAFT_TAIL_D2H it is copied synchronously,
                # like the tail, so a failed transfer fails copy_done.
                if d2h is None:
                    d2h = _sync_d2h if self.sync_draft_tail else _async_d2h
                host = copy_packed_result(
                    result,
                    packed,
                    return_logprob,
                    return_hidden_states,
                    d2h=d2h,
                )
                if host is not None:
                    return host
                # Fields the pack lacks: copy unpacked, the packed tensor as tail.
                # Whole (R * W + R + 1 int64s at most), not a slice: an eager
                # device slice here would be an unwarmed serving program.
                tail = packed.tensor if self.copy_draft_tail else None
            # EAGLE draft-extend runs after verify and writes draft KV; copying
            # one of its outputs makes copy_done cover it. The fence rejects
            # algorithms whose KV writes follow every copied tensor (see
            # supports_kv_free_fence). The returned copy stays referenced by
            # the submission future.
            draft_tail = (
                None
                if tail is None
                else tail.to("cpu", non_blocking=not self.sync_draft_tail)
            )
            # copy_to_cpu calls result.copy_done.record() after issuing the copies.
            result.copy_to_cpu(return_logprob, return_hidden_states)
            return draft_tail


_READ_ON_MAIN_LOG_EVERY = 4096
