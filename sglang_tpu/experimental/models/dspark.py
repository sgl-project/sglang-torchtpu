"""Dense DSpark markov walk: traced into the TPU draft forward, or run eagerly when sampling."""

from abc import ABC, abstractmethod
from collections.abc import Callable

import torch


class SeededDsparkDraft(ABC):
    """A DSpark draft with per-request state, seeded from the target features
    of each request's last prompt or committed token."""

    @abstractmethod
    def ensure_propose_staging(self, req_pool_size: int) -> None:
        """Allocate the state of req_pool_size request pool rows."""

    @abstractmethod
    def seed_propose_state(
        self,
        *,
        target_hidden: torch.Tensor,
        last_rows: torch.Tensor,
        stride: int,
        req_pool_indices: torch.Tensor,
    ) -> None:
        """Seed request i from target_hidden row i * stride + last_rows[i] (clamped at 0)."""

    @abstractmethod
    def stage_propose_rows(self, req_pool_indices: torch.Tensor | None) -> None:
        """Stage the rows a markov walk outside the draft forward reads; None clears them."""


def markov_walk(
    head,
    base_logits: torch.Tensor,
    *,
    first_prev_tokens: torch.Tensor,
    hidden_states: torch.Tensor,
    sampler: Callable[[torch.Tensor, int], torch.Tensor],
    collect_corrected: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Drafts [bs, gamma] from base logits [bs, gamma, V] over the head's step interface,
    and the [bs, gamma, V] step logits they were drawn from when collect_corrected.

    z_j = softcap(l_j + bias(d_{j-1}, h_j)) in the step dtype, d_0 = first_prev_tokens,
    columns from step_vocab_limit on masked, as core's _draft_step.
    """
    state = head.init_state(hidden_states)
    dtype = head.step_logits_dtype(base_logits.dtype)
    # Core's base head gains these with upstream #51298; read directly after that sync.
    softcap = getattr(head, "step_softcap", None)
    vocab_limit = getattr(head, "step_vocab_limit", None)
    prev_tokens = first_prev_tokens.long()
    tokens, step_logits = [], []
    for step in range(base_logits.shape[1]):
        bias, state = head.step_bias(
            prev_tokens, hidden_states=hidden_states[:, step], state=state
        )
        logits = (base_logits[:, step] + bias).to(dtype)
        if softcap:
            logits = torch.tanh(logits / softcap) * softcap
        if vocab_limit is not None:
            cols = torch.arange(logits.shape[-1], device=logits.device)
            logits = logits.masked_fill(cols >= vocab_limit, float("-inf"))
        prev_tokens = sampler(logits, step)
        tokens.append(prev_tokens)
        if collect_corrected:
            step_logits.append(logits)
    return (
        torch.stack(tokens, dim=1),
        torch.stack(step_logits, dim=1) if collect_corrected else None,
    )


def sample_draft_tokens(
    self, hidden_states: torch.Tensor, input_ids: torch.Tensor
) -> tuple[torch.Tensor, None]:
    """Greedy markov draft chain [bs, gamma], traced into the TPU draft graph."""
    # Anchor drafts forward [r, m x (gamma - 1)] and read every row; the rest
    # forward [r, m x gamma] and drop the anchor row.
    width = self.gamma if self.sample_from_anchor else self.gamma + 1
    hidden_3d = hidden_states.view(-1, width, hidden_states.shape[-1])
    draft_hidden = hidden_3d if self.sample_from_anchor else hidden_3d[:, 1:]
    bs = hidden_3d.shape[0]
    base_logits, _ = self.compute_base_logits(draft_hidden.reshape(bs * self.gamma, -1))
    draft_tokens, _ = markov_walk(
        self.markov_head,
        base_logits.view(bs, self.gamma, -1),
        first_prev_tokens=input_ids.view(bs, width)[:, 0],
        hidden_states=draft_hidden,
        sampler=lambda step_logits, step_idx: torch.argmax(step_logits, dim=-1),
        collect_corrected=False,
    )
    return draft_tokens, None
