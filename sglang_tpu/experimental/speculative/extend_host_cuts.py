# SPDX-License-Identifier: Apache-2.0
"""Host cuts on a block-spec extend (the DSpark prompt forward), each default off.

1. SGLANG_TPU_DSV41_MID_PROMPT_SAMPLE_SKIP: an extend whose only request is the
   scheduler's chunked request (a mid-prompt chunk) has its sampled token
   discarded (process_batch_result_prefill commits nothing for
   ``batch.chunked_req``). Its sample then skips the logits preprocessing, the
   temperature softmax and the sampler glue, and runs only the draw: the same
   ``sample_exponential_race`` on a zero probability buffer of the logits' shape
   and dtype, then the same int64 cast. The draw is what advances the TPU
   generator (the compiled draw lifts its state; the eager one calls
   ``torch.rand_like``), keyed by shape, dtype and device only, so every later
   draw sees the generator stream it sees with the flag off. A zero row draws
   token 0, so the discarded tokens are zeros (the placeholder
   SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM also hands the scheduler).
   Admitted only for the sample whose generator use is that one draw: an
   all-stochastic, temperature-only HOST_PADDED sample over the full batch-bucket
   logits (no greedy row, filter, seed, logprob, grammar, penalty, bias, custom
   processor, sampling-mask capture, observer, watermark, canary, n-gram table,
   TP-deterministic draw), logits already launched, under the per-op eager
   mode (DEFER_NEVER).

2. SGLANG_TPU_DSV41_SHARED_EXTEND_POSITIONS: the writer's host positions (the
   draft SWA ring rows, the decoder-replay row mask, the padded upload) come
   from the host tensor the target forward uploaded as its positions
   (host_input_mirror) instead of being rebuilt by prompt_positions + pad_rows.

It uses one record: the target attention backend offers its forward's
positions while it builds the extend metadata (``offer_extend_positions``, the
host mirror verified to describe ``forward_batch.positions``); the spec worker
clears it before the target forward and takes it after (``take_extend_positions``).
The record is used only when the forward ran the batch's own extend: its extend
lists are the batch's (a folded encoder-SWA replay changes them) and the tensors
are fresh int64 buffers [token bucket], zero beyond the live rows (the policy's
zero padding), i.e. bitwise ``pad_rows(prompt_positions(...), rows)``.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Any, Dict, Iterator, NamedTuple, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Switches and engagement lines
# -----------------------------------------------------------------------------


def mid_prompt_sample_skip_on() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_MID_PROMPT_SAMPLE_SKIP.get())


def shared_extend_positions_on() -> bool:
    from sglang_tpu.envs import envs as tpu_envs, extend_host_fast_flag

    return extend_host_fast_flag(tpu_envs.SGLANG_TPU_DSV41_SHARED_EXTEND_POSITIONS)


STATS: Dict[str, int] = {
    "mid_prompt_sample_skip": 0,
    "mid_prompt_sample_refused": 0,  # mid-prompt extends whose sample is not admitted
    "shared_extend_positions": 0,
    "positions_record_missing": 0,  # live extends without a usable record
}
_LOGGED: set = set()


def _engaged(site: str) -> None:
    """Count the site; one engagement line per site and process."""
    STATS[site] += 1
    total = STATS[site]
    if site not in _LOGGED:
        _LOGGED.add(site)
        logger.info("[dsv41] site=%s used=True count=%d", site, total)


def reset_for_tests() -> None:
    global _MID_PROMPT, _RECORD, _RECORDING
    _MID_PROMPT = False
    _RECORD = None
    _RECORDING = False
    _LOGGED.clear()
    for k in STATS:
        STATS[k] = 0


# -----------------------------------------------------------------------------
# 1. Mid-prompt sample skip
# -----------------------------------------------------------------------------

_MID_PROMPT = False


def all_rows_mid_prompt(batch: Any) -> bool:
    """Whether every request row of ``batch`` is a mid-prompt chunk, whose sampled
    token the scheduler discards: the batch's one request is its chunked request
    (process_batch_result_prefill: ``req is batch.chunked_req`` commits nothing)."""
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    reqs = getattr(batch, "reqs", None)
    chunked = getattr(batch, "chunked_req", None)
    return (
        chunked is not None
        and reqs is not None
        and len(reqs) == 1
        and reqs[0] is chunked
        and getattr(batch, "forward_mode", None) == ForwardMode.EXTEND
        and not getattr(batch, "return_logprob", False)
    )


@contextlib.contextmanager
def mid_prompt_extend(batch: Any) -> Iterator[bool]:
    """Around an extend's target forward: marks its sample as a mid-prompt one
    when the flag is on and every row is a mid-prompt chunk. Yields the mark."""
    global _MID_PROMPT
    mark = mid_prompt_sample_skip_on() and all_rows_mid_prompt(batch)
    previous, _MID_PROMPT = _MID_PROMPT, mark
    try:
        yield mark
    finally:
        _MID_PROMPT = previous


def _admits_skip(model_runner, logits_output, forward_batch) -> bool:
    """The sample whose only generator use is one ``sample_exponential_race`` over
    probabilities of the logits' shape and dtype: TpuSampler.forward ->
    Sampler.forward's simple case -> sampling_from_probs_torch's unseeded draw."""
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang_tpu import sampler as tpu_sampler
    from sglang_tpu.experimental.sampling.sampling_batch_info import is_host_padded
    from sglang_tpu.fused_eager import pending

    sampler = model_runner.sampler
    info = forward_batch.sampling_info
    logits = logits_output.next_token_logits
    return (
        isinstance(sampler, tpu_sampler.TpuSampler)
        and not getattr(model_runner, "is_draft_worker", False)
        and getattr(model_runner, "sampling_observer", None) is None
        and getattr(model_runner, "watermark_state", None) is None
        and getattr(model_runner, "canary_manager", None) is None
        and getattr(model_runner, "uocr_greedy_graph", None) is None
        and forward_batch.forward_mode == ForwardMode.EXTEND
        and not forward_batch.return_logprob
        and getattr(forward_batch, "ngram_embedding_info", None) is None
        # The TP-deterministic draw (TP8 layout) is hashed, not the generator's,
        # and folds its tokens into the rank-check digest: keep it.
        and tpu_sampler._TP_DRAW is None
        # Sampler.forward's other branches (RL on-policy, Ascend, deterministic
        # log-softmax draws) sample differently.
        and getattr(sampler, "rl_on_policy_target", None) is None
        and not getattr(sampler, "use_ascend_backend", False)
        and not (
            getattr(sampler, "use_log_softmax_logprob", False)
            and getattr(sampler, "enable_deterministic", False)
        )
        and info is not None
        and is_host_padded(info)
        and tpu_sampler.TpuSampler.admits_cut(info, logits_output)
        and isinstance(logits, torch.Tensor)
        and logits.dim() == 2
        # A deferred logits producer would join the draw: keep the plain path.
        and not pending((logits,))
        and _per_op_eager()
    )


def _per_op_eager() -> bool:
    """Whether every eager op runs as its own program (DEFER_NEVER, the serving
    mode), or there is no TorchTPU. Under a deferring mode the plain path's dead
    ops (the sampling positions, the softmax) join the next program, so skipping
    them would change that program's key from the one warmup built."""
    if torch.compiler.is_compiling():
        return False
    try:
        from torch_tpu._internal import execution_mode
    except ImportError:
        return True
    return execution_mode.eager_mode == execution_mode.EagerMode.DEFER_NEVER


_ZERO_PROBS: Dict[Tuple[Tuple[int, ...], torch.dtype, str], torch.Tensor] = {}


def _zero_probs(logits: torch.Tensor) -> torch.Tensor:
    """A persistent zero buffer of the logits' shape and dtype on their device: an
    upload once per form (a device fill would compile per shape), never written."""
    key = (tuple(logits.shape), logits.dtype, str(logits.device))
    zeros = _ZERO_PROBS.get(key)
    if zeros is None:
        zeros = torch.zeros(tuple(logits.shape), dtype=logits.dtype)
        if logits.device.type != "cpu":
            zeros = zeros.to(logits.device)
        _ZERO_PROBS[key] = zeros
    return zeros


def _generator_draw(probs: torch.Tensor) -> torch.Tensor:
    from sglang_tpu import sampler as tpu_sampler

    return tpu_sampler.sample_exponential_race(probs)


def maybe_skip_mid_prompt_sample(
    model_runner, logits_output, forward_batch
) -> Optional[torch.Tensor]:
    """ModelRunner.sample's result for a marked mid-prompt extend: zeros [rows]
    int64 after the same generator draw; None to sample as usual."""
    if not _MID_PROMPT:
        return None
    if not _admits_skip(model_runner, logits_output, forward_batch):
        STATS["mid_prompt_sample_refused"] += 1
        return None
    from sglang_tpu import sampler as tpu_sampler
    from sglang_tpu.fused_eager import submit_pending

    logits_output.auxiliary_device_output = None
    if tpu_sampler.extend_sample_cut_enabled():
        # The forward's tail first, as sample_host_padded_grammar launches it
        # for every target extend under the cut flag (a no-op without replay).
        submit_pending((logits_output.hidden_states,))
    # The draw Sampler._sample_from_probs runs (sampling_from_probs_torch's
    # unseeded_sampling_fn) on probabilities of the same form: the same compiled
    # program (or eager rand_like), so the same generator advance.
    token_ids = _generator_draw(_zero_probs(logits_output.next_token_logits)).to(
        torch.int64
    )
    # Sampler.forward's sync, so every rank enters the same collectives.
    model_runner.sampler._sync_token_ids_across_tp(
        token_ids, forward_batch.sampling_info
    )
    _engaged("mid_prompt_sample_skip")
    return token_ids


# -----------------------------------------------------------------------------
# 2 / 3. The target forward's positions for the draft-KV write
# -----------------------------------------------------------------------------


class ExtendPositions(NamedTuple):
    prefix_lens: Tuple[int, ...]
    extend_lens: Tuple[int, ...]
    host: torch.Tensor  # [token bucket] int64, the uploaded host tensor
    device: torch.Tensor  # its upload, forward_batch.positions


_RECORD: Optional[ExtendPositions] = None
_RECORDING = False


def positions_cuts_on() -> bool:
    return shared_extend_positions_on()


def begin_extend_positions() -> None:
    """Before an extend's target forward: drop any earlier record and accept
    one offer from this forward."""
    global _RECORD, _RECORDING
    _RECORD = None
    _RECORDING = positions_cuts_on()


@contextlib.contextmanager
def extend_positions_window() -> Iterator[None]:
    """Around an extend's target forward: the only window that accepts an offer.
    The window closes when the forward returns, offer or not; a forward that
    raises also drops whatever it offered."""
    global _RECORD, _RECORDING
    begin_extend_positions()
    try:
        yield
    except BaseException:
        _RECORD = None
        raise
    finally:
        _RECORDING = False


def drop_extend_positions() -> None:
    """An extend whose write reads no record (a DP rank without prompts)."""
    global _RECORD, _RECORDING
    _RECORD = None
    _RECORDING = False


def _fresh_int64_vector(t: Any) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.dtype == torch.int64
        and t.dim() == 1
        and t.storage_offset() == 0
        and t.is_contiguous()
        and t._base is None
    )


def offer_extend_positions(forward_batch: Any, host: torch.Tensor) -> None:
    """The target attention backend's extend metadata build: ``host`` is the
    host mirror of ``forward_batch.positions`` (host_input_mirror.host_copy
    verified the field still holds its upload)."""
    global _RECORD, _RECORDING
    if not _RECORDING:
        return
    _RECORDING = False
    device = getattr(forward_batch, "positions", None)
    prefix = getattr(forward_batch, "extend_prefix_lens_cpu", None)
    extend = getattr(forward_batch, "extend_seq_lens_cpu", None)
    if (
        prefix is None
        or extend is None
        # Explicit positions (spec inputs) are not prefix + arange.
        or getattr(getattr(forward_batch, "spec_info", None), "positions", None)
        is not None
        or not _fresh_int64_vector(host)
        or not _fresh_int64_vector(device)
        or tuple(host.shape) != tuple(device.shape)
    ):
        return
    _RECORD = ExtendPositions(
        tuple(int(n) for n in prefix), tuple(int(n) for n in extend), host, device
    )


def take_extend_positions(
    batch: Any, rows: int, device: Any
) -> Optional[ExtendPositions]:
    """The record of this extend's target forward, if it describes ``batch``'s
    own extend at ``rows`` token rows on ``device``; consumed either way."""
    global _RECORD, _RECORDING
    record, _RECORD, _RECORDING = _RECORD, None, False
    if record is None:
        STATS["positions_record_missing"] += 1
        return None
    prefix = tuple(int(n) for n in batch.prefix_lens)
    extend = tuple(int(n) for n in batch.extend_lens)
    n = len(prefix)
    # The forward pads its request lists with zeros to the batch bucket.
    if (
        len(extend) != n
        or record.prefix_lens[:n] != prefix
        or record.extend_lens[:n] != extend
        or any(record.extend_lens[n:])
        or record.host.shape[0] != rows
        or sum(extend) > rows
        # The writer uploads to the worker's device ("tpu" or "tpu:0"): the type.
        or record.device.device.type != torch.device(device).type
    ):
        STATS["positions_record_missing"] += 1
        return None
    return record


def note_positions_used(*, host: bool) -> None:
    if host:
        _engaged("shared_extend_positions")
