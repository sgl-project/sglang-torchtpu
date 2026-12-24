# SPDX-License-Identifier: Apache-2.0
"""DFlash-family drafts: draft tokens sampled inside the draft forward on TPU.

Why: the TPU DFlash and DSpark workers read the draft's tokens (and DFlash2's
     candidate lattice) from LogitsProcessorOutput.next_draft_tokens and
     next_draft_lattice, sampled inside the compiled draft graph, so a round
     launches no separate sampling program. Core's DFlashDraftModel.forward
     returns the hidden states only, as upstream's does.
How: AFTER DFlashDraftModel.forward, which every DFlash-family draft inherits
     or calls (Inkling2 MTP), attach_draft_tokens samples from the returned
     hidden states when there are any. The model's class picks the sampler:
     under the experimental spec worker DSpark walks its markov chain and
     DFlash2 its candidate lattice; otherwise every draft takes the argmax
     over the target lm_head (dflash_utils_tpu.argmax_draft_tokens_tpu).
Upstream PR or issue: none (next_draft_tokens / next_draft_lattice are
     fork-only LogitsProcessorOutput fields; the target exists upstream).
Remove when: the TPU DFlash-family workers sample draft tokens from the hidden
     states themselves, inside their compiled draft step.
"""

from __future__ import annotations

from typing import Any, Optional

import torch

DraftLattice = Optional[tuple[torch.Tensor, torch.Tensor]]


def sample_greedy_draft_tokens(
    model: Any, hidden_states: torch.Tensor, input_ids: torch.Tensor
) -> tuple[torch.Tensor, DraftLattice]:
    """Greedy draft tokens from the target lm_head; no candidate lattice."""
    from sglang_tpu.dflash_utils_tpu import argmax_draft_tokens_tpu

    del input_ids
    if model.lm_head is None:
        raise ValueError("DFlash draft on TPU requires lm_head.")
    draft_tokens = argmax_draft_tokens_tpu(
        lm_head=model.lm_head,
        hidden_states=hidden_states,
        block_size=model.block_size,
    )
    return draft_tokens, None


def sample_draft_tokens(
    model: Any, hidden_states: torch.Tensor, input_ids: torch.Tensor
) -> tuple[torch.Tensor, DraftLattice]:
    """Draft tokens [bs, gamma] and, for DFlash2, the lattice it walked.

    DSpark's first markov step conditions on the anchor token in input_ids.
    """
    from sglang.srt.models.dflash import DFlash2DraftModel
    from sglang.srt.models.dspark import DSparkDraftModel
    from sglang_tpu.experimental import experimental_spec_enabled

    if isinstance(model, DSparkDraftModel):
        if experimental_spec_enabled():
            from sglang_tpu.experimental.models.dspark import (
                sample_draft_tokens as sample,
            )

            return sample(model, hidden_states, input_ids)
    elif isinstance(model, DFlash2DraftModel):
        if experimental_spec_enabled():
            from sglang_tpu.experimental.models.dflash2 import (
                sample_draft_tokens as sample,
            )

            return sample(model, hidden_states, input_ids)
    return sample_greedy_draft_tokens(model, hidden_states, input_ids)


@torch.no_grad()
def attach_draft_tokens(result, model, input_ids, *args, **kwargs):
    """AFTER DFlashDraftModel.forward."""
    hidden_states = result.hidden_states
    if hidden_states.numel() != 0:
        result.next_draft_tokens, result.next_draft_lattice = sample_draft_tokens(
            model, hidden_states, input_ids
        )
    return result


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType

    return [
        (
            "sglang.srt.models.dflash.DFlashDraftModel.forward",
            attach_draft_tokens,
            HookType.AFTER,
        ),
    ]
