"""Request features the shared TPU speculative verify applies to the target's logits.

TpuSpecWorker runs one stage between the target verify forward and acceptance.
A worker states which features its shared verify applies in
VerifyRequestFeatures, matching its supports_* capabilities; a worker that owns
a feature in its own verify (an adapter) leaves it off, so nothing applies it
twice.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import msgspec
import torch

from sglang.srt.compilation.compiled_op import warmup_compiled_op
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.logprob_processor import (
    get_token_ids_logprobs,
    get_top_logprobs,
)
from sglang.srt.layers.sampler import apply_custom_logit_processor
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.speculative.spec_utils import GrammarTree, generate_token_bitmask
from sglang.srt.utils.device import is_pin_memory_available
from sglang_tpu.compilation.warmup_queue import eager_warmup
from sglang_tpu.experimental.speculative.spec_ops import (
    apply_token_bitmask,
    apply_verify_logit_bias,
    apply_verify_logit_modifiers,
    verify_logprobs,
    verify_token_logprobs,
)
from sglang_tpu.experimental.speculative.verify_logits import VerifyLogitModifiers

# The penalizer snapshots and the fill that leaves a padded row unchanged.
_PENALTY_FILLS = {"acc_additive_penalties": 0.0, "acc_scaling_penalties": 1.0}


# The supports_* a worker class answers for request admission: the scheduler
# intake gate, verify-window planning and TpuSpecWorker._check_supported.
REQUEST_CAPABILITIES = (
    "supports_logprobs",
    "supports_grammar",
    "supports_additive_penalties",
    "supports_scaling_penalties",
    "supports_custom_logit_processor",
    "supports_logit_bias",
)


class VerifyGrammar(msgspec.Struct, frozen=True):
    """A constrained verify's live requests and its chain, copying to the host."""

    reqs: list
    tree: GrammarTree
    vocab_size: int

    @classmethod
    def start(
        cls,
        *,
        reqs: list,
        verify_tokens: torch.Tensor,
        padded_bs: int,
        vocab_size: int,
    ) -> VerifyGrammar:
        # The whole bucket copies, one program per bucket and width; the host
        # takes the live rows.
        tree = GrammarTree.from_linear_chain(verify_tokens.reshape(padded_bs, -1))
        return cls(reqs=reqs, tree=tree, vocab_size=vocab_size)

    def mask(
        self, logits: torch.Tensor, *, barrier: Callable[[], None] | None
    ) -> torch.Tensor:
        """logits with each request's grammar mask on its verify rows."""
        # The previous step's tokens must reach the grammars before traversal.
        if barrier is not None:
            barrier()
        live = len(self.reqs)
        next_token, next_sibling, tokens = self.tree.resolve()
        bitmask, grammar = generate_token_bitmask(
            self.reqs,
            next_token[:live],
            next_sibling[:live],
            tokens[:live],
            self.vocab_size,
        )
        if bitmask is None:
            return logits
        if bitmask.dtype != torch.int32:
            # Not a packed bitmask: the backend's own (eager) apply on the live rows.
            grammar.apply_vocab_mask(
                logits=logits[: bitmask.shape[0]],
                vocab_mask=bitmask.to(logits.device),
            )
            return logits
        padded = _allow_padded_rows(bitmask, rows=logits.shape[0], device=logits.device)
        return apply_token_bitmask(logits, padded.to(logits.device, non_blocking=True))


class VerifyAdjustments(msgspec.Struct, frozen=True):
    """One verify's logit adjustments, staged on device at the batch bucket."""

    modifiers: VerifyLogitModifiers
    # Live-row processors' sampling info; None when the stage applies none.
    custom_logit_processor: SamplingBatchInfo | None = None
    grammar: VerifyGrammar | None = None

    def apply(
        self,
        logits: torch.Tensor,
        *,
        num_verify_rows: int,
        grammar_barrier: Callable[[], None] | None = None,
    ) -> torch.Tensor:
        """The sampler's order: penalties, grammar, bias, then custom processors."""
        for name in _PENALTY_FILLS:
            value = getattr(self.modifiers, name)
            if value is not None:
                # One program per penalty kind, not one per combination of them.
                logits = apply_verify_logit_modifiers(
                    logits, VerifyLogitModifiers(**{name: value}), num_verify_rows
                )
        if self.grammar is not None:
            logits = self.grammar.mask(logits, barrier=grammar_barrier)
        bias = self.modifiers.logit_bias
        if bias is not None:
            logits = apply_verify_logit_bias(logits, bias, num_verify_rows)
        info = self.custom_logit_processor
        if info is not None:
            # User code on the live rows, eager like the sampler's own processor call.
            apply_custom_logit_processor(
                logits[: len(info) * num_verify_rows], info, num_verify_rows
            )
        return logits


class VerifyRequestFeatures(msgspec.Struct, frozen=True):
    """Which request features TpuSpecWorker's shared verify applies itself."""

    # The shared verify adds the bias (#1522's supports_logit_bias default).
    logit_bias: bool = True
    # The scheduler's additive and scaling penalty snapshots.
    penalties: bool = False
    custom_logit_processor: bool = False
    grammar: bool = False
    # Bonus-inclusive logprobs of the committed tokens.
    logprobs: bool = False

    def reads_full_vocab(self, batch) -> bool:
        """Whether the verify must gather every logit even without adjustments."""
        return self.logprobs and batch.return_logprob

    def attach_logprobs(
        self,
        *,
        batch,
        logits_output: LogitsProcessorOutput,
        accept_tokens: torch.Tensor,
        temperatures: torch.Tensor | None,
        unit_temperatures: torch.Tensor,
    ) -> None:
        """Committed-token logprobs (and any requested top or token-id ones) on logits_output.

        accept_tokens [pbs, N + 1] and the verify logits keep the batch bucket;
        the scheduler reads its live rows. temperatures is None for an all-greedy
        bucket, whose logprobs are unscaled: unit_temperatures, ones on device at
        the bucket, stand in without a per-step upload.
        """
        width = accept_tokens.shape[1]
        if temperatures is None or envs.SGLANG_RETURN_ORIGINAL_LOGPROB.get():
            temperatures = unit_temperatures
        logits = logits_output.next_token_logits
        logits_output.next_token_logprobs = verify_token_logprobs(
            logits, temperatures, accept_tokens, width
        )
        top_nums = batch.top_logprobs_nums
        token_ids = batch.token_ids_logprobs
        wants_top = bool(top_nums) and any(num > 0 for num in top_nums)
        wants_ids = bool(token_ids) and any(ids is not None for ids in token_ids)
        if not (wants_top or wants_ids):
            return
        # Requested per request and row, so eager at the live rows, as in core.
        live = len(batch.reqs)
        logprobs = verify_logprobs(logits[: live * width], temperatures[:live], width)
        if wants_top:
            (
                logits_output.next_token_top_logprobs_val,
                logits_output.next_token_top_logprobs_idx,
            ) = get_top_logprobs(
                logprobs,
                [num for num in top_nums for _ in range(width)],
                no_copy_to_cpu=True,
            )
        if wants_ids:
            (
                logits_output.next_token_token_ids_logprobs_val,
                logits_output.next_token_token_ids_logprobs_idx,
            ) = get_token_ids_logprobs(
                logprobs,
                [ids for ids in token_ids for _ in range(width)],
                no_copy_to_cpu=True,
            )

    def verify_adjustments(
        self, *, batch, padded_bs: int, verify_tokens: torch.Tensor
    ) -> VerifyAdjustments | None:
        """The batch's adjustments at padded_bs rows; None when verify edits no logit.

        Call it before the target verify launch: a grammar's chain copies to the
        host behind it, so the mask builds while the forward runs.
        """
        sampling_info = batch.sampling_info
        if sampling_info is None:
            return None
        penalties = {}
        if self.penalties:
            penalties = {
                name: _pad_rows(value, padded_bs, fill)
                for name, fill in _PENALTY_FILLS.items()
                if (value := getattr(sampling_info, name)) is not None
            }
        modifiers = VerifyLogitModifiers(
            logit_bias=(
                sampling_info.device_logit_bias(padded_bs)
                if self.logit_bias and sampling_info.logit_bias is not None
                else None
            ),
            **penalties,
        )
        processors = (
            sampling_info
            if self.custom_logit_processor and sampling_info.has_custom_logit_processor
            else None
        )
        grammar = (
            VerifyGrammar.start(
                reqs=batch.reqs,
                verify_tokens=verify_tokens,
                padded_bs=padded_bs,
                vocab_size=sampling_info.vocab_size,
            )
            if self.grammar and batch.has_grammar
            else None
        )
        if (
            processors is None
            and grammar is None
            and all(value is None for value in modifiers)
        ):
            return None
        return VerifyAdjustments(
            modifiers=modifiers, custom_logit_processor=processors, grammar=grammar
        )

    def warmup(
        self,
        *,
        device: torch.device,
        vocab_size: int,
        buckets: Sequence[int],
        widths: Sequence[int],
        sampling_info_at: Callable[[int], object],
    ) -> None:
        """Every compiled program a featured verify runs, per batch bucket and width.

        Not warmed: custom logit processors (user code), the eager pad of the
        live penalty snapshots, which the core penalizer builds at the live
        extent, and top or token-id logprobs (request-chosen sizes, live rows).
        """
        host_bias = torch.zeros((1, vocab_size))
        with torch.no_grad(), eager_warmup() as materialize:
            for pbs in buckets:
                if self.logit_bias:
                    sampling_info = sampling_info_at(pbs)
                    sampling_info.logit_bias = host_bias
                    logit_bias = sampling_info.device_logit_bias(pbs)
                    materialize(logit_bias)
                for width in widths:
                    logits = torch.zeros(
                        (pbs * width, vocab_size), dtype=torch.float32, device=device
                    )
                    if self.logit_bias:
                        warmup_compiled_op(
                            apply_verify_logit_bias, logits, logit_bias, width
                        )
                    if self.penalties:
                        for name, fill in _PENALTY_FILLS.items():
                            rows = torch.full((pbs, vocab_size), fill, device=device)
                            warmup_compiled_op(
                                apply_verify_logit_modifiers,
                                logits,
                                VerifyLogitModifiers(**{name: rows}),
                                width,
                            )
                    if self.grammar:
                        _warmup_grammar(logits, materialize=materialize, width=width)
                    if self.logprobs:
                        _warmup_logprobs(logits, width=width)


def _warmup_grammar(
    logits: torch.Tensor, *, materialize: Callable[[torch.Tensor], None], width: int
) -> None:
    """A constrained verify's chain copy, bitmask upload and mask at one bucket."""
    rows = logits.shape[0]
    tokens = torch.zeros((rows,), dtype=torch.int64, device=logits.device)
    GrammarTree.from_linear_chain(tokens.reshape(rows // width, width)).resolve()
    # The upload serving makes: a pinned host buffer padded with allow-all rows.
    no_live_rows = torch.zeros((0, (logits.shape[-1] + 31) // 32), dtype=torch.int32)
    bitmask = _allow_padded_rows(no_live_rows, rows=rows, device=logits.device).to(
        logits.device, non_blocking=True
    )
    materialize(bitmask)
    warmup_compiled_op(apply_token_bitmask, logits, bitmask)


def _warmup_logprobs(logits: torch.Tensor, *, width: int) -> None:
    """Committed-token logprobs at one bucket and width."""
    padded_bs = logits.shape[0] // width
    tokens = torch.zeros((padded_bs, width), dtype=torch.int64, device=logits.device)
    temperatures = torch.ones((padded_bs,), dtype=torch.float32, device=logits.device)
    warmup_compiled_op(verify_token_logprobs, logits, temperatures, tokens, width)


def _allow_padded_rows(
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


def _pad_rows(value: torch.Tensor, rows: int, fill: float) -> torch.Tensor:
    """Live-request rows padded with fill to rows, on their device."""
    if value.shape[0] == rows:
        return value
    return torch.nn.functional.pad(value, (0, 0, 0, rows - value.shape[0]), value=fill)


# The built-in chain and block workers verify through the shared step only.
BUILT_IN_REQUEST_FEATURES = VerifyRequestFeatures(
    penalties=True, custom_logit_processor=True, grammar=True, logprobs=True
)
