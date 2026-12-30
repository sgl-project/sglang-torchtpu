"""Mixed prefill + speculative-verify steps under attention DP.

With speculative decoding and DP attention, a step in which any rank prefills is
otherwise a prefill step on every rank, so no rank decodes. With mixed verify
steps (``--enable-mixed-chunk`` on a platform that supports them), such a step
runs on every rank a verify forward of the rank's decoding requests
(``num_verify_rows`` rows each) and then an extend forward of its prompt chunk
rows, and every rank runs the same shapes:

- DECODE: no rank has prompt rows (the plain verify step).
- EXTEND: no rank has verify rows (the plain prefill step).
- MIXED: otherwise, on every rank; a rank without a part runs that forward idle.

This module holds the gate and the step-kind rules both the scheduler and the
platform's spec worker use; it has no platform dependencies.
"""

import enum
import functools
from typing import Optional, Sequence

import msgspec


class StepKind(enum.IntEnum):
    DECODE = 0
    EXTEND = 1
    MIXED = 2


class MixedVerifyPlan(msgspec.Struct, frozen=True):
    """A rank's part in a MIXED step, from the scheduler's decision gather.

    The step's batch is a container of native scheduler batches (``mixed_parts``):
    the rank's prompt batch (EXTEND) and its running batch prepared for decode
    (the verify part), either of which may be absent. The platform worker runs
    the verify part then the prompt part and derives the shapes from the
    gathered counts, identically on every rank. Neither the prompt budget nor
    the MLP-sync count carries the verify rows.
    """

    n_prompt_rows: int  # this rank's prompt tokens (folded replay rows excluded)
    n_verify: int  # this rank's verify requests
    num_verify_rows: int  # rows per verify request (speculative_num_draft_tokens)
    # Per DP rank, from the decision gather (folded replay rows included).
    global_prompt_rows: tuple[int, ...]
    global_verify_bs: tuple[int, ...]


def mixed_parts(batch):
    """(prompt batch or None, verify batch or None) of a MIXED step's container."""
    if batch is None or getattr(batch, "mixed_verify", None) is None:
        return None, None
    if batch.forward_mode.is_extend():
        return batch, batch.mixed_verify_batch
    if batch.forward_mode.is_decode():
        return None, batch
    return None, None


@functools.lru_cache(maxsize=1)
def mixed_verify_enabled() -> bool:
    """Whether this server runs mixed prefill + verify steps under DP attention."""
    from sglang.srt.platforms import current_platform
    from sglang.srt.runtime_context import get_parallel, get_schedule, get_spec

    # Mixed chunk first: off by default, and it keeps the check to one read.
    if not get_schedule().enable_mixed_chunk:
        return False
    algorithm = get_spec().speculative_algorithm
    return bool(
        algorithm is not None
        and get_parallel().attn_dp_enabled
        and current_platform.supports_spec_mixed_verify_dp(str(algorithm))
    )


def global_step_kind(
    global_prompt_rows: Sequence[int], global_verify_bs: Sequence[int]
) -> StepKind:
    """The step kind every rank derives from the same gathered counts."""
    has_prompt = any(n > 0 for n in global_prompt_rows)
    has_verify = any(n > 0 for n in global_verify_bs)
    if not has_prompt:
        return StepKind.DECODE
    if not has_verify:
        return StepKind.EXTEND
    return StepKind.MIXED


def gather_mixed_counts(prompt_rows: int, n_verify: int) -> tuple[list[int], list[int]]:
    """All-gather (prompt rows, verify requests) over the attention-DP ranks.

    One small CPU collective on the TP group's CPU group, through the MLP
    sync's exchange (dp_attn.exchange_sync_rows: gather + broadcast, one hop
    plus a log-depth tree) rather than gloo's all-gather ring of world_size - 1
    serial hops, which ran on every mixed-path step (c4: every verify step
    ~0.27 ms later). The attention-TP ranks of a DP rank hold the same batch, so
    the first of each is taken."""
    import torch

    from sglang.srt.managers.scheduler_components.dp_attn import exchange_sync_rows
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    group = parallel.tp_group
    inner = parallel.attn_cp_size * parallel.attn_tp_size
    buf = torch.empty((parallel.num_dp_ranks, inner, 2), dtype=torch.int64)
    local = torch.tensor([int(prompt_rows), int(n_verify)], dtype=torch.int64)
    exchange_sync_rows(buf.flatten(), local, group=group.cpu_group)
    per_rank = buf[:, 0, :]
    return per_rank[:, 0].tolist(), per_rank[:, 1].tolist()


def check_mixed_verify_limits(*, chunk_budget: Optional[int], overlap: bool) -> None:
    """Startup rules of mixed prefill + verify DP steps: the verify part's draft
    state relays through the overlap scheduler's future map only, and steps mix
    chunked prompts."""
    if not overlap:
        raise ValueError(
            "Mixed prefill + verify DP steps (--enable-mixed-chunk with this "
            "speculative algorithm under attention DP) require the overlap "
            "scheduler; remove --disable-overlap-schedule"
        )
    if chunk_budget is None:
        raise ValueError(
            "Mixed prefill + verify DP steps require chunked prefill "
            "(--chunked-prefill-size > 0)"
        )
