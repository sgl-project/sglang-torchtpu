from __future__ import annotations

import logging
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Optional

import torch

from sglang.srt.managers.utils import GenerationBatchResult, _async_d2h
from sglang.srt.speculative.eagle_info import EagleDraftInput
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.speculative.draft_info import HostPaddedDraftInput
from sglang_tpu.experimental.speculative.packed_result import (
    PackedResult,
    copy_packed_result,
)
from sglang_tpu.hooks.cpu_pinning import keep_off_main_core

logger = logging.getLogger(__name__)


def _sync_d2h(tensor: torch.Tensor) -> torch.Tensor:
    """Blocking device-to-host copy (SGLANG_TPU_SYNC_DRAFT_TAIL_D2H): a failed
    transfer raises on the copy thread instead of only being logged."""
    return tensor.to("cpu", non_blocking=False)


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


def _rows_to_host(rows: list) -> list:
    """Host rows for per-request views of one device tensor, from a single copy.

    Decode top-k rows are `values[i][:k]` views of one [bs, max_k] tensor, and each
    TPU copy blocks (no pinned host memory); copy_to_cpu then finds them on host.
    """
    tensors = [r for r in rows if torch.is_tensor(r)]
    base = tensors[0]._base if tensors else None
    if (
        base is None
        or not base.is_contiguous()
        or any(t._base is not base for t in tensors)
    ):
        return rows
    host = base.to("cpu")
    offset = base.storage_offset()
    return [
        (
            host.as_strided(r.shape, r.stride(), r.storage_offset() - offset)
            if torch.is_tensor(r)
            else r
        )
        for r in rows
    ]


def _logprob_rows_to_host(logits_output) -> None:
    if logits_output.next_token_top_logprobs_val is not None:
        logits_output.next_token_top_logprobs_val = _rows_to_host(
            logits_output.next_token_top_logprobs_val
        )
    if logits_output.next_token_top_logprobs_idx is not None:
        logits_output.next_token_top_logprobs_idx = _rows_to_host(
            logits_output.next_token_top_logprobs_idx
        )
    if logits_output.next_token_token_ids_logprobs_val is not None:
        logits_output.next_token_token_ids_logprobs_val = _rows_to_host(
            logits_output.next_token_token_ids_logprobs_val
        )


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
            max_workers=1,
            thread_name_prefix="result-copy",
            # The thread starts at the first submit, in the pinned event loop.
            initializer=keep_off_main_core,
        )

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

    def copy_to_host(self, tensor: torch.Tensor) -> Future[torch.Tensor]:
        """Copy one tensor to the host on the worker; the future resolves to
        the host tensor once the transfer has landed.

        Views are copied as they are, with no device clone, so the caller must
        not pass a view of a buffer a later step donates.
        """
        return self.executor.submit(self._copy_to_host, tensor)

    def close(self) -> None:
        """Drain copy submissions and stop the worker; transfers may still be pending."""
        self.executor.shutdown(wait=True)

    @torch.inference_mode()
    def _copy(
        self,
        result: GenerationBatchResult,
        tail: Optional[torch.Tensor],
        return_logprob: bool,
        return_hidden_states: bool,
        packed: Optional[PackedResult] = None,
    ) -> Optional[torch.Tensor]:
        with (
            torch.accelerator.device_index(self.device_index),
            self.device_module.stream(self.stream),
        ):
            if packed is not None:
                # One D2H and one record. The packed tensor is the commit's KV
                # fence tail, so copy_done covers that write as the tail copy did;
                # under SGLANG_TPU_SYNC_DRAFT_TAIL_D2H it is copied synchronously,
                # like the tail, so a failed transfer fails copy_done.
                host = copy_packed_result(
                    result,
                    packed,
                    return_logprob,
                    return_hidden_states,
                    d2h=_sync_d2h if self.sync_draft_tail else _async_d2h,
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
            if return_logprob:
                _logprob_rows_to_host(result.logits_output)
            # copy_to_cpu calls result.copy_done.record() after issuing the copies.
            result.copy_to_cpu(return_logprob, return_hidden_states)
            return draft_tail

    @torch.inference_mode()
    def _copy_to_host(self, tensor: torch.Tensor) -> torch.Tensor:
        with (
            torch.accelerator.device_index(self.device_index),
            self.device_module.stream(self.stream),
        ):
            host = tensor.to("cpu", non_blocking=True)
            landed = self.device_module.Event()
            landed.record(self.stream)
        landed.synchronize()
        return host
