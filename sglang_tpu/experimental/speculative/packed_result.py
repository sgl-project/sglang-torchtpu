"""SGLANG_TPU_DSV41_PACKED_RESULT_D2H: one device-to-host copy per DSpark step.

A DSpark decode result's host-bound tensors are the accepted tokens and the
accept lengths (next_token_ids, accept_lens and block_accept_lens, which is the
same device tensor), plus the KV free fence tail. Unpacked, the result-copy
worker issues one D2H for each of them. Packed, the commit's compiled draft KV
writer also returns them as one int64 tensor (it is the step's kv_fence_tail,
so the fence still covers that write) and the worker copies only it, then
splits host views:

    [0, R * W)            accept_tokens [R, W] int64, flattened
    [R * W, + H)          accept_lens [R] int32, two per int64 word
                          (row 2i in the low half, little-endian host)
    [R * W + H, + H)      the same lengths again: block_accept_lens' own memory
    [-1]                  a value of the tail, read after the KV write

H = ceil(R / 2), R is the writer's padded batch rows and W the verify width.
The values, dtypes and shapes the scheduler reads are the unpacked path's, bit
for bit; accept_lens and block_accept_lens are distinct memory, as there. (A
host clone could not give that: the copy may still be in flight when the
views are made.)
"""

from __future__ import annotations

import dataclasses
import sys
from typing import TYPE_CHECKING

import torch

from sglang.srt.environ import envs
from sglang_tpu._logging import get_logger
from sglang_tpu.envs import envs as tpu_envs

if TYPE_CHECKING:
    from sglang.srt.managers.utils import GenerationBatchResult

logger = get_logger(__name__)

_LOGGED: set[tuple[bool, str]] = set()


def _log_once(used: bool, why: str) -> None:
    if (used, why) not in _LOGGED:
        _LOGGED.add((used, why))
        logger.info("[dsv41] site=packed_result_d2h used=%s why=%s", used, why)


def packed_result_d2h_decision(worker: object) -> bool:
    """SGLANG_TPU_DSV41_PACKED_RESULT_D2H for this worker, fixed per process.

    The flag is read first (flag off logs nothing); each outcome is logged once.
    Only a worker class that declares support in its own body packs, and only
    for DSpark. Sampled and greedy drafts share the accept layout; logprob and
    hidden-state results fall back per result (copy_packed_result).
    """
    if not tpu_envs.SGLANG_TPU_DSV41_PACKED_RESULT_D2H.get():
        return False
    algorithm = getattr(worker, "_spec_algorithm", None)
    if not vars(type(worker)).get("_supports_packed_result_d2h", False):
        used, why = False, f"unsupported_worker={type(worker).__name__}"
    elif algorithm is None or not algorithm.is_dspark():
        used, why = False, f"non_dspark={getattr(algorithm, 'name', algorithm)}"
    elif not envs.SGLANG_TPU_ASYNC_COPY_WORKER.get():
        # Only the TPU result-copy worker reads the packed tensor.
        used, why = False, "no_async_copy_worker"
    elif sys.byteorder != "little":
        used, why = False, "big_endian_host"
    else:
        used, why = True, "dspark_block_worker"
    _log_once(used, why)
    return used


def pack_result_device(
    accept_tokens: torch.Tensor, accept_lens: torch.Tensor, tail: torch.Tensor
) -> torch.Tensor:
    """The packed [R * W + 2 * ceil(R / 2) + 1] int64 result (module docstring).

    Traced inside the compiled draft KV writer, after its KV write: never call
    it on host tensors in serving.
    """
    rows = accept_lens.shape[0]
    assert accept_tokens.dim() == 2 and accept_tokens.shape[0] == rows, (
        accept_tokens.shape,
        accept_lens.shape,
    )
    # int32 tokens (EAGER_INT32_INPUTS) widen here, in the writer's program: the
    # packed layout stays int64 words, so unpack_host is unchanged.
    assert accept_tokens.dtype in (torch.int64, torch.int32), accept_tokens.dtype
    assert accept_lens.dtype == torch.int32, accept_lens.dtype
    accept_tokens = accept_tokens.to(torch.int64)
    assert tail.numel() >= 1, tail.shape
    lens = accept_lens.to(torch.int64) & 0xFFFFFFFF
    if rows % 2:
        lens = torch.nn.functional.pad(lens, (0, 1))
    pairs = lens.reshape(-1, 2)
    words = pairs[:, 0] | (pairs[:, 1] << 32)
    first = tail.reshape(-1)[:1]
    if first.is_floating_point():
        fence = torch.isfinite(first).to(torch.int64)
    else:
        # The value itself (no mask the compiler could fold to a constant).
        fence = first.to(torch.int64)
    return torch.cat([accept_tokens.reshape(-1), words, words, fence])


def packed_rows(numel: int, width: int) -> int:
    """R for a packed tensor of numel elements at verify width W."""
    guess = (numel - 1) // (width + 1)
    for r in range(max(guess - 2, 0), guess + 3):
        if r * width + 2 * ((r + 1) // 2) + 1 == numel:
            return r
    raise ValueError(f"not a packed result: numel={numel}, width={width}")


@dataclasses.dataclass(frozen=True)
class PackedResult:
    """A result's packed device tensor and the live rows the scheduler reads."""

    tensor: torch.Tensor
    width: int
    live_bs: int


def unpack_host(host: torch.Tensor, packed: PackedResult) -> tuple[torch.Tensor, ...]:
    """Host views (next_token_ids, accept_lens, block_accept_lens) of the copied
    packed tensor, the two lengths in disjoint memory; reads no data, so the
    transfer may still be in flight."""
    width, bs = packed.width, packed.live_bs
    rows = packed_rows(host.shape[0], width)
    assert 0 <= bs <= rows, (bs, rows)
    start, half = rows * width, (rows + 1) // 2
    lens = host[start : start + half]
    block_lens = host[start + half : start + 2 * half]
    return (
        host[: bs * width],
        lens.view(torch.int32)[:bs],
        block_lens.view(torch.int32)[:bs],
    )


# Every field GenerationBatchResult.copy_to_cpu (and copy_auxiliary_output_to_cpu)
# reads besides the packed ones; the test parses copy_to_cpu to keep this whole.
PACKED_FIELDS = ("next_token_ids", "accept_lens", "block_accept_lens")
RESULT_FIELDS = (
    "cap_lens",
    "routed_experts_output",
    "indexer_topk_output",
    "kv_weight_version_record",
    "expert_distribution_metrics",
    "forward_auxiliary_output",
)
LOGITS_FIELDS = (
    "hidden_states",
    "next_token_logprobs",
    "input_token_logprobs",
    "next_token_top_logprobs_val",
    "next_token_top_logprobs_idx",
    "next_token_token_ids_logprobs_val",
    "sampling_mask_output",
    "auxiliary_device_output",
)
_LOGPROB_FIELDS = LOGITS_FIELDS[1:6]


def residual_fields(
    result: GenerationBatchResult, return_logprob: bool, return_hidden_states: bool
) -> list[str]:
    """Fields copy_to_cpu would copy beyond the packed ones (conservatively:
    anything set, whether or not a gate such as auxiliary_host_output skips it)."""
    if not return_logprob and not return_hidden_states:
        if (
            getattr(result, "cap_lens", None) is None
            and getattr(result, "routed_experts_output", None) is None
            and getattr(result, "indexer_topk_output", None) is None
            and getattr(result, "kv_weight_version_record", None) is None
            and getattr(result, "expert_distribution_metrics", None) is None
            and getattr(result, "forward_auxiliary_output", None) is None
        ):
            logits = getattr(result, "logits_output", None)
            if logits is None or (
                getattr(logits, "sampling_mask_output", None) is None
                and getattr(logits, "auxiliary_device_output", None) is None
            ):
                return []
    names = ["logprobs"] if return_logprob else []
    for name in RESULT_FIELDS:
        if getattr(result, name, None) is not None:
            names.append(name)
    logits = getattr(result, "logits_output", None)
    if logits is not None:
        for name in LOGITS_FIELDS:
            if name in _LOGPROB_FIELDS and not return_logprob:
                continue
            if name == "hidden_states" and not return_hidden_states:
                continue
            if getattr(logits, name, None) is not None:
                names.append(name)
    return names


def copy_packed_result(
    result: GenerationBatchResult,
    packed: PackedResult,
    return_logprob: bool,
    return_hidden_states: bool,
    d2h,
) -> torch.Tensor | None:
    """Copy the packed tensor with d2h, point the result at host views and
    record copy_done; returns the host copy. None (nothing issued) when the
    result carries fields the pack does not: the caller copies it unpacked."""
    residual = residual_fields(result, return_logprob, return_hidden_states)
    if residual:
        _log_once(False, "residual_fields=" + ",".join(residual))
        return None
    host = d2h(packed.tensor)
    (
        result.next_token_ids,
        result.accept_lens,
        result.block_accept_lens,
    ) = unpack_host(host, packed)
    result.copy_done.record()
    return host


# SGLANG_TPU_DSV41_RESULT_READ_ON_MAIN: the result-copy worker whose packed reads
# the scheduler thread issues itself (result_copy_worker.MainThreadRead), or None.
MAIN_THREAD_READER: list = [None]


def issue_pending_reads() -> None:
    """SGLANG_TPU_DSV41_RESULT_READ_ON_MAIN ("early" / "check"): issue the pending
    packed reads now. The block spec worker calls it right after a draft launch:
    the previous step's commit, whose output the packed tensor is, was launched a
    whole host step before, so the D2H submission finds its buffer and the
    transfer runs behind this step's verify and commit. A no-op when the flag is
    off or nothing is pending."""
    reader = MAIN_THREAD_READER[0]
    if reader is not None and reader._pending_reads:
        reader.issue_pending_reads("draft")
