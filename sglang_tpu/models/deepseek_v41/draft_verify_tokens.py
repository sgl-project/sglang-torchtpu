# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_DRAFT_EMITS_VERIFY_TOKENS: the DSpark draft block program
returns the verify tokens, so the spec worker launches no build_verify_tokens.

The block draft's input is ``[r, m x (width - 1)]`` per request
(``build_draft_block_inputs``), so input row 0 of each request is the bonus
token r the verify reads first, padding rows included (the op concatenates
every row of ``bonus_tokens``; only lengths are masked). ``dspark_forward``
already reads that row as the Markov anchor of its greedy drafts; with the
flag it also returns ``verify_tokens_of(r, drafts)``, the same function
``build_verify_tokens`` runs, as one more output of the same compiled program
(bitwise the same tokens and dtype, one launch fewer per cycle on every rank).

- Flag: read once, by ``TpuBlockSpecWorker`` at init, which marks the draft
  model (``mark``); the traced forward reads the mark, so the worker and the
  draft graph cannot disagree. Unmarked, this module is never imported.
- Carrier: ``direct_compile`` flattens its outputs through the registered
  ``LogitsProcessorOutput`` fields, so an undeclared attribute would be dropped;
  ``DSparkDraftOutput`` declares the extra field and is registered the same way.
- Compile: only the direct tracer emits (Dynamo traces keep the plain output).
  The draft program emits the field whenever it is traced for a block draft
  (TARGET_VERIFY), so the draft block warmup of every batch bucket
  (``block_compile_policy._precompile_draft_block``) compiles it; the key count
  is unchanged and the decision depends on the mark and the mode only (same
  graph on every rank under the shared SPMD compile). Tracing has no Python
  side effects: the engagement line is logged on the host, in ``pick``.
- Dtype: ``input_ids`` carries ``bonus_tokens``' dtype (the mask tokens are
  built in it), so the output has ``build_verify_tokens``' promoted dtype.
- Fallback: the worker uses ``build_verify_tokens`` whenever the draft did not
  return them (eager or Dynamo draft, another draft model), when the greedy
  drafts are re-broadcast after the draft (SpecTpSync ``SPEC_DRAFT_GREEDY``),
  or when the output does not match the bucket; the engagement line names the
  reason.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any, Optional

import torch
from jax import tree_util

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang_tpu.models.deepseek_v41.dspark import EMITS_VERIFY_TOKENS_ATTR

logger = logging.getLogger(__name__)

SITE = "draft_emits_verify_tokens"
_LOGGED: set[tuple] = set()


@dataclasses.dataclass
class DSparkDraftOutput(LogitsProcessorOutput):
    """A DSpark draft block output carrying the flat [pbs * (gamma + 1)] verify tokens."""

    dsv41_verify_tokens: Optional[torch.Tensor] = None
    # SGLANG_TPU_DSV41_STEP_START_IN_DRAFT: (relayed history / buffers or None,
    # StepStartRows) of the step-start op the draft program ran (draft_step_start).
    dsv41_step_start: Optional[Any] = None


# As direct_compile registers LogitsProcessorOutput: the field becomes a graph output.
tree_util.register_dataclass(DSparkDraftOutput)


def mark(model: Any) -> None:
    """Let the draft model's traced block forward return the verify tokens."""
    setattr(model, EMITS_VERIFY_TOKENS_ATTR, True)


def attach(
    out: Any,
    input_ids: torch.Tensor,
    draft_tokens: torch.Tensor,
    *,
    width: int,
    forward_batch: Any,
) -> Any:
    """``out`` as a ``DSparkDraftOutput`` with the verify tokens, inside a
    direct-tracer trace of a block draft (TARGET_VERIFY); otherwise ``out``.

    Eager forwards return nothing extra: there the tokens would be one eager op
    moved, not a launch removed, and it would join whatever else is pending.
    Dynamo traces (the torch.compile tracer) keep the plain output too."""
    if (
        torch.compiler.is_dynamo_compiling()
        or not torch.compiler.is_compiling()
        or type(out) is not LogitsProcessorOutput
        or not forward_batch.forward_mode.is_target_verify()
    ):
        return out
    from sglang_tpu.experimental.speculative.spec_ops import verify_tokens_of

    bs = draft_tokens.shape[0]
    # Row 0 of each request's block is its bonus token (build_draft_block_inputs).
    bonus = input_ids.reshape(bs, width)[:, 0]
    fields = {f.name: getattr(out, f.name) for f in dataclasses.fields(out) if f.init}
    return DSparkDraftOutput(
        **fields, dsv41_verify_tokens=verify_tokens_of(bonus, draft_tokens)
    )


def with_step_start(out: Any, value: Any) -> Any:
    """``out`` as a ``DSparkDraftOutput`` that also returns ``value`` (the carried
    step-start's outputs; draft_step_start). Called only inside a carried draft
    trace, so the field is always a graph output there."""
    if type(out) is not LogitsProcessorOutput and not isinstance(
        out, DSparkDraftOutput
    ):
        raise TypeError(f"carried draft output is a {type(out).__name__}")
    fields = {f.name: getattr(out, f.name) for f in dataclasses.fields(out) if f.init}
    fields["dsv41_step_start"] = value
    return DSparkDraftOutput(**fields)


def step_start_of(logits_output: Any) -> Optional[Any]:
    """The step-start outputs a carried draft forward returned, or None."""
    if isinstance(logits_output, DSparkDraftOutput):
        return logits_output.dsv41_step_start
    return None


def emitted(logits_output: Any) -> Optional[torch.Tensor]:
    """The verify tokens a draft forward returned, or None."""
    if isinstance(logits_output, DSparkDraftOutput):
        return logits_output.dsv41_verify_tokens
    return None


def pick(
    verify_tokens: Optional[torch.Tensor],
    *,
    bonus_tokens: torch.Tensor,
    draft_tokens: torch.Tensor,
    greedy_synced: bool,
) -> Optional[torch.Tensor]:
    """The draft's verify tokens when they are build_verify_tokens(bonus_tokens,
    draft_tokens) by construction, else None (the caller builds them). Host
    metadata checks only: no device read. Logs the engagement line once per
    (bucket, used, why)."""
    pbs, gamma = draft_tokens.shape
    if verify_tokens is None:
        why = "not_emitted"
    elif greedy_synced:
        # SPEC_DRAFT_GREEDY re-broadcasts the drafts after the draft program.
        why = "greedy_tp_sync"
    elif (
        bonus_tokens.shape != (pbs,)
        or verify_tokens.shape != (pbs * (gamma + 1),)
        or verify_tokens.device != draft_tokens.device
    ):
        why = "shape"
    elif verify_tokens.dtype != torch.promote_types(
        bonus_tokens.dtype, draft_tokens.dtype
    ):
        why = "dtype"
    else:
        why = "draft_program"
    used = why == "draft_program"
    key = (pbs, used, why)
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info("[dsv41] site=%s used=%s why=%s bucket=%d", SITE, used, why, pbs)
    return verify_tokens if used else None
