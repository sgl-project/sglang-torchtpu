# SPDX-License-Identifier: Apache-2.0
"""Request features of TpuSpecWorker's verify and prefill sampling.

With SGLANG_TPU_SPEC_REQUEST_FEATURES, TpuChainSpecWorker serves logit_bias,
frequency/presence/repetition penalties, grammar masks (structured output and
tool_choice) and output logprobs (with top_logprobs). Every device op runs at the
batch bucket, so one warmed program per (bucket, width) covers every live size:

  verify:  target logits [pbs * W, V] -> penalties, bias -> grammar mask -> accept
           -> logprobs of the committed tokens at the accepted rows
  prefill: target logits [rows, V], the same adjustments at W = 1 -> the plain
           sampler -> logprobs of the sampled token

Grammar masks follow core's EAGLE traversal over the draft chain: row j allows what
the grammar allows after d_1..d_j, so the first draft the grammar forbids has
target probability 0 and is rejected (strict acceptance, spec_ops), and the rows
after it are never read. Drafts themselves are unconstrained, as in core EAGLE.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence

import msgspec
import torch

from sglang.srt.compilation.compiled_op import warmup_compiled_op
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.logprob_processor import get_token_ids_logprobs, get_top_logprobs
from sglang.srt.speculative.spec_utils import GrammarTree, generate_token_bitmask
from sglang.srt.utils.device import async_d2h, is_pin_memory_available
from sglang_tpu.compilation.warmup_queue import eager_warmup
from sglang_tpu.experimental.speculative.request_feature_ops import (
    TOP_LOGPROBS_WIDTH,
    VerifyLogitModifiers,
    apply_logit_modifiers,
    apply_token_bitmask,
    row_logprobs,
    token_logprobs,
    top_logprobs,
)

# The supports_* a worker class answers for request admission: the scheduler
# intake gate (sglang_tpu/patches.py), verify-window planning and
# TpuSpecWorker._check_supported.
REQUEST_CAPABILITIES = (
    "supports_logprobs",
    "supports_grammar",
    "supports_additive_penalties",
    "supports_scaling_penalties",
    "supports_logit_bias",
    "supports_custom_logit_processor",
)


def without_request_features(sampling_info):
    """sampling_info without the state request features apply (grammar, bias,
    penalty snapshots), as a plain request's."""
    return dataclasses.replace(
        sampling_info,
        grammars=None,
        grammar_mask=None,
        logit_bias=None,
        acc_additive_penalties=None,
        acc_scaling_penalties=None,
    )


class GrammarRows(msgspec.Struct, frozen=True):
    """A constrained step's grammars, one per live request, and its token chain.

    A verify walks reqs over its [pbs, W] chain; a prefill (chain None) masks each
    of grammars' first tokens, one row per request, with no draft walk.
    """

    vocab_size: int
    reqs: list = []
    chain: torch.Tensor | None = None
    grammars: list = []

    def mask(
        self, logits: torch.Tensor, *, barrier: Callable[[], None] | None
    ) -> torch.Tensor:
        """logits [rows, V] with each request's grammar mask on its rows."""
        # The previous step's tokens must reach the grammars before traversal.
        if barrier is not None:
            barrier()
        bitmask, grammar = self._host_bitmask()
        if bitmask is None:
            return logits
        if bitmask.dtype != torch.int32:
            # Not a packed bitmask: the backend's own (eager) apply on the live rows.
            grammar.apply_vocab_mask(
                logits=logits[: bitmask.shape[0]],
                vocab_mask=bitmask.to(logits.device),
            )
            return logits
        padded = allow_padded_rows(bitmask, rows=logits.shape[0], device=logits.device)
        return apply_token_bitmask(logits, padded.to(logits.device, non_blocking=True))

    def _host_bitmask(self):
        if self.chain is None:
            return _first_token_bitmask(self.grammars, vocab_size=self.vocab_size)
        live = len(self.reqs)
        # Copied after the verify launch: a D2H may wait for its source (the draft),
        # which must not hold the launch back.
        tree = GrammarTree.from_linear_chain(self.chain)
        next_token, next_sibling, tokens = tree.resolve()
        return generate_token_bitmask(
            self.reqs,
            next_token[:live],
            next_sibling[:live],
            tokens[:live],
            self.vocab_size,
        )


def _first_token_bitmask(grammars: list, *, vocab_size: int):
    """The prefill's bitmask: each request's allowed next token, one row each."""
    first, bitmask = None, None
    for row, grammar in enumerate(grammars):
        if not grammar or grammar.finished or grammar.is_terminated():
            continue
        if bitmask is None:
            first = grammar
            bitmask = grammar.allocate_vocab_mask(
                vocab_size=vocab_size, batch_size=len(grammars), device="cpu"
            )
        grammar.fill_vocab_mask(bitmask, row)
    return bitmask, first


class LogitAdjustments(msgspec.Struct, frozen=True):
    """One step's logit adjustments, staged on device at the batch bucket."""

    modifiers: VerifyLogitModifiers
    grammar: GrammarRows | None = None

    def apply(
        self,
        logits: torch.Tensor,
        *,
        width: int,
        grammar_barrier: Callable[[], None] | None = None,
    ) -> torch.Tensor:
        """Penalties, bias, then the grammar mask.

        Core masks before adding the bias; the order matters only for an
        infinite bias, as -inf commutes with every finite modifier.
        """
        for name in VerifyLogitModifiers._fields:
            value = getattr(self.modifiers, name)
            if value is not None:
                # One program per kind, not one per combination of kinds.
                logits = apply_logit_modifiers(
                    logits, VerifyLogitModifiers(**{name: value}), width
                )
        if self.grammar is not None:
            logits = self.grammar.mask(logits, barrier=grammar_barrier)
        return logits


def logit_adjustments(
    *,
    reqs: list | None,
    sampling_info,
    rows: int,
    verify_tokens: torch.Tensor | None,
    has_grammar: bool,
    slots: torch.Tensor | None = None,
) -> LogitAdjustments | None:
    """The batch's adjustments at rows request rows; None when nothing edits a logit.

    verify_tokens [rows, W] is the verify chain (None for a prefill); slots the
    verify bucket's req pool indices, where decode penalties live. Call this
    before the target verify launch and apply after it: the uploads precede the
    forward, the grammar walk runs while it computes.
    """
    if sampling_info is None:
        return None
    additive, scaling = sampling_info.device_penalties(rows, slots)
    modifiers = VerifyLogitModifiers(
        additive=additive,
        scaling=scaling,
        logit_bias=sampling_info.device_logit_bias(rows),
    )
    grammar = None
    if has_grammar and verify_tokens is not None:
        grammar = GrammarRows(
            vocab_size=sampling_info.vocab_size, reqs=reqs, chain=verify_tokens
        )
    elif has_grammar:
        grammar = GrammarRows(
            vocab_size=sampling_info.vocab_size,
            grammars=list(sampling_info.grammars),
        )
    if grammar is None and all(value is None for value in modifiers):
        return None
    return LogitAdjustments(modifiers=modifiers, grammar=grammar)


class TopLogprobBlocks(msgspec.Struct, frozen=True):
    """Top logprobs on device, [rows, TOP_LOGPROBS_WIDTH] each, until the result copy.

    Parked in LogitsProcessorOutput.next_token_top_logprobs_val; the result copy
    (sglang_tpu/hooks/host_padding.py) copies both blocks on its stream, so
    copy_done covers them, and cuts each request's rows on the host.
    """

    values: torch.Tensor
    ids: torch.Tensor
    nums: list[int]
    width: int

    def to_host_rows(self) -> tuple[list, list]:
        """(values, ids): row i * width + j holds request i's first nums[i] entries."""
        return (
            _host_rows(async_d2h(self.values), self.nums, self.width),
            _host_rows(async_d2h(self.ids), self.nums, self.width),
        )


def logprob_rows(
    *,
    logits_output: LogitsProcessorOutput,
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    width: int,
    top_logprobs_nums: Sequence[int] | None,
    token_ids_logprobs: Sequence | None,
) -> torch.Tensor:
    """The [rows, V] logprob matrix of logits; sets any requested top / token-id rows.

    Take it before sampling: the sampler overwrites its logits in place. logits are
    the adjusted target logits, width rows per request.
    """
    if envs.SGLANG_RETURN_ORIGINAL_LOGPROB.get():
        temperatures = torch.ones_like(temperatures)
    logprobs = row_logprobs(logits, temperatures, width)
    nums = list(top_logprobs_nums or ())
    if any(num > 0 for num in nums):
        if max(nums) <= TOP_LOGPROBS_WIDTH:
            values, ids = top_logprobs(logprobs)
            logits_output.next_token_top_logprobs_val = TopLogprobBlocks(
                values=values, ids=ids, nums=nums, width=width
            )
            logits_output.next_token_top_logprobs_idx = None
        else:
            # Eager at the live rows: compiles per new (rows, count).
            (
                logits_output.next_token_top_logprobs_val,
                logits_output.next_token_top_logprobs_idx,
            ) = get_top_logprobs(
                logprobs[: len(nums) * width],
                [num for num in nums for _ in range(width)],
                no_copy_to_cpu=True,
            )
    ids_lists = list(token_ids_logprobs or ())
    if any(ids is not None for ids in ids_lists):
        # Request-chosen ids, eager at the live rows: compiles per new shape.
        (
            logits_output.next_token_token_ids_logprobs_val,
            logits_output.next_token_token_ids_logprobs_idx,
        ) = get_token_ids_logprobs(
            logprobs[: len(ids_lists) * width],
            [ids for ids in ids_lists for _ in range(width)],
            no_copy_to_cpu=True,
        )
    return logprobs


def attach_token_logprobs(
    *,
    logits_output: LogitsProcessorOutput,
    logprobs: torch.Tensor,
    tokens: torch.Tensor,
) -> None:
    """next_token_logprobs, shaped like tokens.

    tokens: [pbs, W] committed verify rows (-1 past a request's accept length),
    which the scheduler reads per request; or [rows] prefill samples, one each.
    """
    logits_output.next_token_logprobs = token_logprobs(logprobs, tokens)


def resolve_top_logprob_blocks(logits_output: LogitsProcessorOutput | None) -> None:
    """In the result copy: start the top-logprob D2H and cut the rows on the host."""
    if logits_output is None:
        return
    blocks = logits_output.next_token_top_logprobs_val
    if isinstance(blocks, TopLogprobBlocks):
        (
            logits_output.next_token_top_logprobs_val,
            logits_output.next_token_top_logprobs_idx,
        ) = blocks.to_host_rows()


def _host_rows(block: torch.Tensor, nums: Sequence[int], width: int) -> list:
    return [
        block[row * width + j, :num]
        for row, num in enumerate(nums)
        for j in range(width)
    ]


def allow_padded_rows(
    bitmask: torch.Tensor, *, rows: int, device: torch.device
) -> torch.Tensor:
    """The live rows' host bitmask at rows rows; padded rows allow every token."""
    padded = torch.full(
        (rows, bitmask.shape[1]),
        -1,
        dtype=torch.int32,
        pin_memory=is_pin_memory_available(device),
    )
    padded[: bitmask.shape[0]] = bitmask
    return padded


def warmup_request_features(
    *,
    device: torch.device,
    vocab_size: int,
    verify_cases: Sequence[tuple[int, int]],
    extend_rows: Sequence[int],
    extend_cap: int,
    grammar: bool,
    sync_tokens: Callable[[torch.Tensor], None],
) -> None:
    """Every program a featured step runs, with the inputs serving hands it.

    verify_cases are (width, pbs) decode verify shapes, on whole verify buffers.
    A prefill adjusts its [extend_cap, V] buffer with request rows uploaded at its
    batch bucket (extend_rows), takes logprobs of the whole buffer and gathers its
    first rows; an eager outer logits processor's padded [rows, V] logits are
    covered too. Inputs are filled device buffers, as serving's are.
    Not warmed: top logprobs past TOP_LOGPROBS_WIDTH and token-id logprobs
    (request-chosen sizes at the live rows).
    """
    pin = is_pin_memory_available(device)
    with torch.no_grad(), eager_warmup() as materialize:

        def zeros(*shape: int, dtype=torch.float32) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, device=device)

        def upload(*shape: int) -> torch.Tensor:
            value = torch.zeros(shape, pin_memory=pin).to(device, non_blocking=True)
            materialize(value)
            return value

        def adjust(logits: torch.Tensor, width: int, request_rows: int) -> None:
            uploaded = upload(request_rows, vocab_size)
            for name in VerifyLogitModifiers._fields:
                warmup_compiled_op(
                    apply_logit_modifiers,
                    logits,
                    VerifyLogitModifiers(**{name: uploaded}),
                    width,
                )
            if grammar:
                _warmup_grammar(logits, materialize=materialize)

        def log(logits: torch.Tensor, width: int, tokens: torch.Tensor) -> None:
            temperatures = upload(logits.shape[0] // width)
            warmup_compiled_op(row_logprobs, logits, temperatures, width)
            logprobs = materialized(logits.shape[0], vocab_size)
            warmup_compiled_op(token_logprobs, logprobs, tokens)
            warmup_compiled_op(top_logprobs, logprobs)
            # The result copies of the token and top logprobs.
            materialize(zeros(*tokens.shape))
            materialize(zeros(logits.shape[0], TOP_LOGPROBS_WIDTH))
            materialize(zeros(logits.shape[0], TOP_LOGPROBS_WIDTH, dtype=torch.int64))

        def materialized(*shape: int) -> torch.Tensor:
            # A filled device buffer, as a forward or op output is: an eager
            # fill would be fused into the warmed program.
            return torch.zeros(shape).to(device)

        for width, pbs in verify_cases:
            logits = zeros(pbs * width, vocab_size)
            tokens = zeros(pbs, width, dtype=torch.int64)
            adjust(logits, width, pbs)
            log(logits, width, tokens)
            if grammar:
                # The verify chain's D2H, every width.
                GrammarTree.from_linear_chain(tokens).resolve()
        # A prefill's logprobs run on its whole extend buffer.
        log(
            materialized(extend_cap, vocab_size),
            1,
            zeros(extend_cap, dtype=torch.int64),
        )
        for rows in extend_rows:
            # The extend buffer, its request rows at the batch bucket.
            adjust(materialized(extend_cap, vocab_size), 1, rows)
            tokens = zeros(rows, dtype=torch.int64)
            warmup_compiled_op(
                token_logprobs, materialized(extend_cap, vocab_size), tokens
            )
            materialize(zeros(rows))
            if rows != extend_cap:
                # An eager outer logits processor's rows, padded to the bucket.
                padded = materialized(rows, vocab_size)
                adjust(padded, 1, rows)
                log(padded, 1, tokens)
            if grammar:
                # The grammar's cross-rank token sync after prefill sampling.
                sync_tokens(tokens)
                materialize(tokens)


def warmup_penalized_verify(
    *, table, device: torch.device, verify_cases: Sequence[tuple[int, int]]
) -> None:
    """A penalized decode verify's programs as serving runs them, per case.

    The table's rows are gathered by real calls (each kind's table), and the
    modifier programs are warmed on those gathered rows, the inputs serving
    hands them, rather than on uploaded ones.
    """
    with torch.no_grad(), eager_warmup() as materialize:
        for width, pbs in verify_cases:
            # Filled device buffers, as serving's are (an eager fill would fuse).
            slots = torch.zeros((pbs,), dtype=torch.int64).to(device)
            additive, scaling = table.gather(slots, additive=True, scaling=True)
            materialize(additive)
            materialize(scaling)
            logits = torch.zeros((pbs * width, table.vocab_size)).to(device)
            for modifiers in (
                VerifyLogitModifiers(additive=additive),
                VerifyLogitModifiers(scaling=scaling),
            ):
                warmup_compiled_op(apply_logit_modifiers, logits, modifiers, width)


def _warmup_grammar(
    logits: torch.Tensor, *, materialize: Callable[[torch.Tensor], None]
) -> None:
    """A constrained step's bitmask upload and mask at one shape."""
    rows = logits.shape[0]
    no_live_rows = torch.zeros((0, (logits.shape[-1] + 31) // 32), dtype=torch.int32)
    bitmask = allow_padded_rows(no_live_rows, rows=rows, device=logits.device).to(
        logits.device, non_blocking=True
    )
    materialize(bitmask)
    warmup_compiled_op(apply_token_bitmask, logits, bitmask)
