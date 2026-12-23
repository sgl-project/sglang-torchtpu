# SPDX-License-Identifier: Apache-2.0
"""Chain acceptance policy over an explicit platform operation bundle."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import msgspec
import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang_tpu.experimental.speculative import spec_ops
from sglang_tpu.experimental.speculative.spec_types import (
    AcceptResult,
    BucketState,
    DraftResult,
)


class SpecOps(NamedTuple):
    """The compiled acceptance ops a verifier runs; warmups take them from here too."""

    accept_greedy_step: Callable = spec_ops.accept_greedy_step
    accept_greedy_top_k_step: Callable = spec_ops.accept_greedy_top_k_step
    accept_target_only_step: Callable = spec_ops.accept_target_only_step
    accept_candidates_step: Callable = spec_ops.accept_candidates_step
    accept_top_k_candidates_step: Callable = spec_ops.accept_top_k_candidates_step
    accept_sampled_filtered_step: Callable = spec_ops.accept_sampled_filtered_step
    accept_sampled_step: Callable = spec_ops.accept_sampled_step
    accept_seeded_step: Callable = spec_ops.accept_seeded_step
    accept_seeded_top_k_step: Callable = spec_ops.accept_seeded_top_k_step
    finalize_accept: Callable = spec_ops.finalize_accept


class ChainVerifier(msgspec.Struct, frozen=True):
    """Lossless acceptance of a draft chain against the target's verify logits.

    Picks greedy, seeded, target-only, candidate or sampled acceptance per step
    and runs it from ops, accept and finalize in one program. Ranks agree
    without a broadcast: sampled ops draw hash_uniforms from rng_step, which
    every rank advances identically, and seeded ops hash the rows' seeds.
    """

    ops: SpecOps = SpecOps()

    def accept(
        self,
        *,
        logits_output: LogitsProcessorOutput,
        draft_result: DraftResult,
        bucket: BucketState,
        num_verify_rows: int,
        rng_step: torch.Tensor,
        threshold_single: float,
        threshold_acc: float,
        block_verification: bool,
    ) -> tuple[AcceptResult, torch.Tensor]:
        """The step's AcceptResult and the next rng_step (unchanged when greedy)."""
        ops = self.ops
        draft_tokens = draft_result.draft_tokens
        state = bucket.state
        greedy = bucket.temperatures is None or bucket.top_ks is None
        num_rows = draft_tokens.shape[0] * num_verify_rows
        if logits_output.has_next_token_global_top_k:
            top_logits = logits_output.next_token_global_top_k_logits
            top_ids = logits_output.next_token_global_top_k_token_ids
            assert top_ids.shape == (num_rows, spec_ops.TARGET_CANDIDATES), (
                top_ids.shape
            )
            if greedy:
                accept = ops.accept_greedy_top_k_step(
                    top_ids,
                    draft_tokens,
                    draft_result.num_verify_drafts,
                    state.seq_lens,
                    bucket.live_mask,
                )
                return accept, rng_step
            if bucket.sampling_seeds is not None:
                return ops.accept_seeded_top_k_step(
                    top_logits,
                    top_ids,
                    draft_tokens,
                    draft_result.num_verify_drafts,
                    bucket.temperatures,
                    bucket.top_ks,
                    bucket.sampling_seeds,
                    state.seq_lens,
                    bucket.live_mask,
                    rng_step,
                )
            assert draft_result.draft_candidates is not None
            assert bucket.target_candidates
            draft_ids, draft_logits = draft_result.draft_candidates
            return ops.accept_top_k_candidates_step(
                top_logits,
                top_ids,
                draft_tokens,
                draft_result.num_verify_drafts,
                draft_ids,
                draft_logits,
                bucket.temperatures,
                bucket.top_ks,
                state.seq_lens,
                bucket.live_mask,
                rng_step,
                block_verification,
            )
        target_logits = logits_output.next_token_logits
        assert target_logits.shape[0] == num_rows, (
            "verify logits must keep the bucket rows"
        )
        if greedy:
            accept = ops.accept_greedy_step(
                target_logits,
                draft_tokens,
                draft_result.num_verify_drafts,
                state.seq_lens,
                bucket.live_mask,
            )
            return accept, rng_step
        if bucket.sampling_seeds is not None:
            # A seeded row emits the target's seeded draws, whatever q is.
            return ops.accept_seeded_step(
                target_logits,
                draft_tokens,
                draft_result.num_verify_drafts,
                bucket.temperatures,
                bucket.top_ks,
                bucket.top_ps,
                bucket.min_ps,
                bucket.sampling_seeds,
                state.seq_lens,
                bucket.live_mask,
                rng_step,
            )
        if draft_result.draft_candidates is not None:
            # The draft only sends candidates when the bucket allows it.
            assert bucket.target_candidates
            draft_ids, draft_logits = draft_result.draft_candidates
            return ops.accept_candidates_step(
                target_logits,
                draft_tokens,
                draft_result.num_verify_drafts,
                draft_ids,
                draft_logits,
                bucket.temperatures,
                bucket.top_ks,
                state.seq_lens,
                bucket.live_mask,
                rng_step,
                block_verification,
            )
        if draft_result.draft_logits is None:
            # A deterministic draft is a one-hot q: TPU EAGLE's target-only rule.
            return ops.accept_target_only_step(
                target_logits,
                draft_tokens,
                draft_result.num_verify_drafts,
                bucket.temperatures,
                bucket.top_ks,
                bucket.top_ps,
                bucket.min_ps,
                threshold_single,
                threshold_acc,
                state.seq_lens,
                bucket.live_mask,
                rng_step,
            )
        if bucket.need_filters:
            return ops.accept_sampled_filtered_step(
                target_logits,
                draft_tokens,
                draft_result.num_verify_drafts,
                draft_result.draft_logits.float(),
                bucket.temperatures,
                bucket.top_ks,
                bucket.top_ps,
                bucket.min_ps,
                state.seq_lens,
                bucket.live_mask,
                rng_step,
            )
        return ops.accept_sampled_step(
            target_logits,
            draft_tokens,
            draft_result.num_verify_drafts,
            draft_result.draft_logits.float(),
            bucket.temperatures,
            bucket.top_ks,
            state.seq_lens,
            bucket.live_mask,
            rng_step,
        )
