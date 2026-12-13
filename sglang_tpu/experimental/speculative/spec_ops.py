"""Device ops for TpuSpecWorker: draft sampling and lossless acceptance.

Fixed shapes only; no host reads. The compiled ops take [pbs] bucket rows and are
warmed per batch bucket, by precompile_spec_v2_ops or by the owning worker when
the warmup needs model config.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import torch

from sglang.srt.compilation.compiled_op import compiled_op
from sglang_tpu.dflash_utils_tpu import select_dflash_verify_cache_locs_tpu
from sglang_tpu.experimental.speculative.spec_types import (
    AcceptResult,
    DraftBlockInputs,
    StepStartRows,
    VerifyRows,
    map_carry,
)
from sglang_tpu.experimental.speculative.spec_utils import eager_int32, spec_int_dtype
from sglang_tpu.sampling_mask import tpu_filter_probs
from sglang_tpu.spec_op_warmup import SpecOpWarmupContext
from sglang_tpu.top_k import tpu_top_k


def sample_tokens(
    logits: torch.Tensor, temperatures: torch.Tensor, top_ks: torch.Tensor
) -> torch.Tensor:
    """Sample one token per row of [pbs, V] logits; rows with top_k <= 1 take argmax.

    Uses the exponential race argmax(p / E), E ~ Exp(1), instead of multinomial
    so the op lowers to a fixed-shape argmax on TPU.
    """
    greedy = torch.argmax(logits, dim=-1)
    temps = temperatures.float().clamp_min(1e-5)[:, None]
    probs = torch.softmax(logits.float() / temps, dim=-1)
    u = torch.rand_like(probs, dtype=torch.float32)
    return torch.where(top_ks <= 1, greedy, _exponential_race(probs, u))


# Target candidates acceptance keeps per verify row; covers top_k up to this.
TARGET_CANDIDATES = 64

# hash_uniforms streams; one step's draft walk and acceptance share its rng_step.
STREAM_DRAFT = 0
_STREAM_ACCEPT = 1
_STREAM_BONUS = 2


def _u32(value: int) -> int:
    """A uint32 constant as the int32 with the same bits."""
    return value - (1 << 32) if value >= 1 << 31 else value


def _fmix32(x: torch.Tensor) -> torch.Tensor:
    # MurmurHash3's finalizer on int32 lanes holding uint32 bits: products wrap
    # mod 2^32 and masked shifts are logical. int64 lanes are emulated on TPU.
    x = x ^ ((x >> 16) & 0xFFFF)
    x = x * _u32(0x85EBCA6B)
    x = x ^ ((x >> 13) & 0x7FFFF)
    x = x * _u32(0xC2B2AE35)
    return x ^ ((x >> 16) & 0xFFFF)


def hash_uniforms(
    rng_step: torch.Tensor, stream: int, shape: tuple[int, ...]
) -> torch.Tensor:
    """Uniforms in [0, 1) hashed from (rng_step, stream, element index).

    Every TP rank holds the same rng_step and inputs, so ranks draw identical
    samples without broadcasting them; distinct streams decorrelate the draws
    within one step.
    """
    step = rng_step.view(1).to(torch.int32)
    key = _fmix32(step * _u32(0x9E3779B1) + _u32((stream * 0x7F4A7C15) & 0xFFFFFFFF))
    index = torch.arange(math.prod(shape), dtype=torch.int32, device=rng_step.device)
    bits = _fmix32(_fmix32(index * _u32(0x632BE5AB) + key) ^ key)
    return (((bits >> 8) & 0xFFFFFF).to(torch.float32) * (1.0 / (1 << 24))).view(shape)


@compiled_op()
def pad_state_rows(
    bonus_tokens: torch.Tensor,
    seq_lens: torch.Tensor,
    draft_carry: Any,
    padded_bs: int,
) -> tuple[torch.Tensor, torch.Tensor, Any]:
    """Live [bs] decode state zero-padded to the [padded_bs] bucket in one program.

    seq_lens become int64 (both become int32 with EAGER_INT32_INPUTS, the carried
    state dtype); draft_carry is a NamedTuple of row-aligned tensors or None. The
    owning worker warms each (bs, padded_bs) pair it can serve.
    """

    def pad(rows: torch.Tensor) -> torch.Tensor:
        pad_rows = padded_bs - rows.shape[0]
        return torch.nn.functional.pad(rows, [0, 0] * (rows.dim() - 1) + [0, pad_rows])

    if eager_int32():
        bonus_tokens = bonus_tokens.to(torch.int32)
        seq_lens = seq_lens.to(torch.int32)
    return (
        pad(bonus_tokens),
        pad(seq_lens.to(spec_int_dtype())),
        map_carry(draft_carry, pad),
    )


@compiled_op()
def select_verify_rows(
    verify_cache_candidates: torch.Tensor,
    committed_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    num_rows: int | None = None,
) -> VerifyRows:
    """Select active rows; the worker warms its capacity/width combinations."""
    return _verify_rows_of(verify_cache_candidates, committed_lens, seq_lens, num_rows)


@compiled_op()
def select_verify_rows_packed(
    verify_window_packed: torch.Tensor,
    seq_lens: torch.Tensor,
    num_rows: int | None = None,
) -> VerifyRows:
    """select_verify_rows on one [pbs, 2 * capacity + 1] upload: the candidate
    window then the committed base as the last column
    (SGLANG_TPU_DSV41_VERIFY_INPUT_PACK). The split is part of this program, so
    the step launches nothing extra; the rows are select_verify_rows' bitwise."""
    return _verify_rows_of(
        verify_window_packed[:, :-1],
        verify_window_packed[:, -1],
        seq_lens,
        num_rows,
    )


@compiled_op()
def select_step_rows_packed(
    verify_window_packed: torch.Tensor,
    seq_lens: torch.Tensor,
    num_rows: int,
    bonus_tokens: torch.Tensor,
    live_mask: torch.Tensor,
    mask_token_id: int,
    width: int,
    req_pool_indices: torch.Tensor | None = None,
    ring: tuple[int, int, int] | None = None,
) -> StepStartRows:
    """The step-start programs as one (SGLANG_TPU_DSV41_STEP_START_ROWS): all
    their inputs exist when the step starts.

    - rows: select_verify_rows_packed(verify_window_packed, seq_lens, num_rows)
      (as step() selects);
    - draft_inputs: build_draft_block_inputs(bonus_tokens, rows, seq_lens,
      live_mask, mask_token_id, width);
    - ring_rows: draft_ring_rows(rows, req_pool_indices, *ring) when ring
      (the draft ring constants) is given, else None.

    Each value is its separate op's bitwise: the same functions on the same
    values. The target and ring locations stay separate leaves, and a leaf that
    would repeat another output (ring positions, the block's row slices) is its
    own copy, so no two outputs share a buffer. The owning worker warms it per
    bucket x width (_warmup_logical_bs_ops)."""
    rows = _verify_rows_of(
        verify_window_packed[:, :-1],
        verify_window_packed[:, -1],
        seq_lens,
        num_rows,
    )
    block = _draft_block_inputs_of(
        bonus_tokens, rows, seq_lens, live_mask, mask_token_id, width
    )
    # Built anew rather than with _replace, which Dynamo cannot trace.
    block = DraftBlockInputs(
        input_ids=block.input_ids,
        positions=block.positions.clone(),
        cache_locs=block.cache_locs.clone(),
        seq_lens=block.seq_lens,
        extend_prefix_lens=block.extend_prefix_lens,
        extend_seq_lens=block.extend_seq_lens,
    )
    ring_rows = None
    if ring is not None:
        assert req_pool_indices is not None
        locs = _ring_rows_of(rows, req_pool_indices, *ring)
        ring_rows = VerifyRows(
            positions=locs.positions.clone(),
            cache_locs=locs.cache_locs,
            flat_positions=locs.flat_positions.clone(),
            flat_cache_locs=locs.flat_cache_locs,
        )
    return StepStartRows(rows=rows, draft_inputs=block, ring_rows=ring_rows)


@functools.cache
def step_start_fields_op(relay_fn, row_fields_fn):
    """SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS: one compiled op running a held
    relay's function (relay_fn; None: no relay), select_step_rows_packed, and
    row_fields_fn (DSV4.1's _row_fields_tensors) on the step-start's draft block
    positions / cache slots and on its verify rows, each with its own layout.
    Every body is its separate op's function on the same values, and none reads
    another's outputs but the row fields reading the step-start's rows, as their
    separate ops read them (the forwards' positions / out_cache_loc are those
    very outputs). Returns (relay outputs or None, StepStartRows, draft fields,
    verify fields)."""
    from sglang_tpu.experimental.speculative.relay_pad import unshare_step_args

    step_fn = select_step_rows_packed.__wrapped__

    @compiled_op()
    def step_rows_fields_packed(
        relay_args, shares: str, step_args: tuple, draft_rows: tuple, verify_rows
    ) -> tuple:
        relayed = None
        if relay_args is not None:
            relayed = relay_fn(*unshare_step_args(relay_args, shares, step_args))
        start = step_fn(*step_args)
        block = start.draft_inputs
        draft = row_fields_fn(block.positions, block.cache_locs, *draft_rows)
        rows = start.rows
        verify = row_fields_fn(rows.flat_positions, rows.flat_cache_locs, *verify_rows)
        return relayed, start, draft, verify

    return step_rows_fields_packed


def _verify_rows_of(
    verify_cache_candidates: torch.Tensor,
    committed_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    num_rows: int | None,
) -> VerifyRows:
    if num_rows is None:
        num_rows = verify_cache_candidates.shape[1] // 2
    cache_locs = select_dflash_verify_cache_locs_tpu(
        verify_cache_candidates, seq_lens, committed_lens, num_rows
    )
    offsets = torch.arange(num_rows, device=seq_lens.device, dtype=seq_lens.dtype)
    positions = seq_lens[:, None] + offsets
    return VerifyRows(
        positions=positions,
        cache_locs=cache_locs,
        flat_positions=positions.reshape(-1),
        flat_cache_locs=cache_locs.reshape(-1),
    )


@compiled_op(warmup=lambda ctx: _verify_tokens_warmup_args(ctx))
def build_verify_tokens(
    bonus_tokens: torch.Tensor, draft_tokens: torch.Tensor
) -> torch.Tensor:
    return verify_tokens_of(bonus_tokens, draft_tokens)


def verify_tokens_of(
    bonus_tokens: torch.Tensor, draft_tokens: torch.Tensor
) -> torch.Tensor:
    """Flat [pbs * (N + 1)] verify input [r, d_1, ..., d_N] per row."""
    return torch.cat([bonus_tokens[:, None], draft_tokens], dim=1).reshape(-1)


@compiled_op()
def build_draft_block_inputs(
    bonus_tokens: torch.Tensor,
    rows: VerifyRows,
    seq_lens: torch.Tensor,
    live_mask: torch.Tensor,
    mask_token_id: int,
    width: int,
) -> DraftBlockInputs:
    """Block-parallel draft inputs [r, m x (width - 1)] over the first width verify rows.

    Model config sets width and mask_token_id, so the owning worker warms this op.
    """
    return _draft_block_inputs_of(
        bonus_tokens, rows, seq_lens, live_mask, mask_token_id, width
    )


def _draft_block_inputs_of(
    bonus_tokens: torch.Tensor,
    rows: VerifyRows,
    seq_lens: torch.Tensor,
    live_mask: torch.Tensor,
    mask_token_id: int,
    width: int,
) -> DraftBlockInputs:
    pbs = bonus_tokens.shape[0]
    mask_tokens = torch.full(
        (pbs, width - 1),
        mask_token_id,
        dtype=bonus_tokens.dtype,
        device=bonus_tokens.device,
    )
    return _block_inputs(
        torch.cat([bonus_tokens[:, None], mask_tokens], dim=1),
        rows,
        seq_lens,
        live_mask,
        offset=0,
    )


@compiled_op()
def build_chain_block_inputs(
    tokens: torch.Tensor,
    rows: VerifyRows,
    seq_lens: torch.Tensor,
    live_mask: torch.Tensor,
    offset: int,
) -> DraftBlockInputs:
    """Draft inputs for tokens [pbs * width] on verify rows offset .. offset + width - 1.

    The chain worker sends offset 0 at full width (draft extend) and each draft
    step at width 1, so it warms this op per offset.
    """
    # Callers pass flat tokens: a [:, None] view input costs an eager as_strided per bucket.
    tokens = tokens.reshape(seq_lens.shape[0], -1)
    inputs = _block_inputs(tokens, rows, seq_lens, live_mask, offset=offset)
    # TARGET_VERIFY RPA adds the row width to seq_lens itself; the post-row length
    # would let each row attend width stale draft KV slots past it. Built anew
    # rather than with _replace, which Dynamo cannot trace.
    return DraftBlockInputs(
        input_ids=inputs.input_ids,
        positions=inputs.positions,
        cache_locs=inputs.cache_locs,
        seq_lens=inputs.extend_prefix_lens.to(seq_lens.dtype),
        extend_prefix_lens=inputs.extend_prefix_lens,
        extend_seq_lens=inputs.extend_seq_lens,
    )


# One program per commit tail: at small batch the host's launches, not the chip,
# bound decode, and pick run eagerly launches a program per op.
@compiled_op()
def commit_carry(
    carry: torch.Tensor,
    req_pool_indices: torch.Tensor,
    rows_hidden: torch.Tensor,
    num_correct_drafts: torch.Tensor,
    seed_table: torch.Tensor | None = None,
    rows_topk: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """(carry, seed_table, last_hidden [pbs, H]) with each request's carry row set to
    the draft hidden of its last accepted verify row and, under DSA index sharing,
    its seed_table row to that row's top-k.

    rows_hidden and rows_topk are the commit forward's [pbs * (N + 1), ...] rows.
    """
    padded_bs = num_correct_drafts.shape[0]
    last_hidden = pick(
        rows_hidden.view(padded_bs, -1, rows_hidden.shape[-1]), num_correct_drafts
    )
    carry = carry.index_copy(0, req_pool_indices, last_hidden)
    if seed_table is not None:
        assert rows_topk is not None, "A seed table needs the rows' top-k."
        seeds = pick(
            rows_topk.view(padded_bs, -1, rows_topk.shape[-1]), num_correct_drafts
        )
        # pick sums a one-hot mask, which widens int32 to int64.
        seeds = seeds.to(seed_table.dtype)
        seed_table = seed_table.index_copy(0, req_pool_indices, seeds)
    return carry, seed_table, last_hidden


def _block_inputs(
    tokens: torch.Tensor,
    rows: VerifyRows,
    seq_lens: torch.Tensor,
    live_mask: torch.Tensor,
    *,
    offset: int,
) -> DraftBlockInputs:
    width = tokens.shape[1]
    live = live_mask.to(seq_lens.dtype)
    extend_seq_lens = live.to(torch.int32) * width
    end = offset + width
    return DraftBlockInputs(
        input_ids=tokens.reshape(-1),
        positions=rows.positions[:, offset:end].reshape(-1),
        cache_locs=rows.cache_locs[:, offset:end].reshape(-1),
        seq_lens=seq_lens + live * end,
        extend_prefix_lens=(seq_lens + live * offset).to(torch.int32),
        extend_seq_lens=extend_seq_lens,
    )


def accept_drafts_greedy(
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    num_verify_drafts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Greedy acceptance: d_j accepted while d_j == argmax p_j; bonus = argmax p_k.

    target_logits are the flat [pbs * (N + 1), V] verify rows; draft_tokens is
    [pbs, N] and num_verify_drafts [pbs] caps how many drafts are verified.
    Returns num_correct_drafts and bonus_tokens, [pbs] each.
    """
    bs, n = draft_tokens.shape
    target_argmax = torch.argmax(target_logits.view(bs, n + 1, -1), dim=-1)
    return _accept_argmax(target_argmax, draft_tokens, num_verify_drafts)


def _accept_argmax(
    target_argmax: torch.Tensor,
    draft_tokens: torch.Tensor,
    num_verify_drafts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """accept_drafts_greedy on the [pbs, N + 1] target argmax."""
    n = draft_tokens.shape[1]
    ok = (draft_tokens == target_argmax[:, :n]) & _verify_mask(num_verify_drafts, n)
    num_correct_drafts = _leading_true(ok).to(target_argmax.dtype)
    return num_correct_drafts, pick(target_argmax, num_correct_drafts)


def accept_drafts_sampled(
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    num_verify_drafts: torch.Tensor,
    draft_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    rng_step: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lossless acceptance of a draft chain (Leviathan et al. 2023).

    Draft j is accepted with prob min(1, p_j(d_j) / q_j(d_j)); at the first
    rejection k the bonus is drawn from norm(max(p_k - q_k, 0)), else from p_k.
    Rows with top_k <= 1 take the greedy rule. draft_logits [bs, N, V] are the
    logits q was sampled from (before temperature); temperatures and top_ks are [pbs].
    Returns num_correct_drafts and bonus_tokens, [pbs] each.
    """
    bs, n = draft_tokens.shape
    target_logits = target_logits.view(bs, n + 1, -1)
    temps = temperatures.view(-1).float().clamp_min(1e-5)[:, None, None]
    p = torch.softmax(target_logits.float() / temps, dim=-1)
    q = torch.softmax(draft_logits.float() / temps, dim=-1)
    return _accept_drafts_rejection_sampling(
        p,
        q,
        torch.argmax(target_logits, dim=-1),
        draft_tokens,
        num_verify_drafts,
        top_ks,
        rng_step,
    )


def accept_drafts_sampled_filtered(
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    num_verify_drafts: torch.Tensor,
    draft_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    rng_step: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """accept_drafts_sampled against the target filtered like the target sampler.

    Filtering only p keeps the rule lossless for the filtered target: q is the
    distribution the draft actually sampled from. Greedy rows still compare
    against the raw target_logits. The owning worker warms it.
    """
    bs, n = draft_tokens.shape
    temps = temperatures.view(-1).float().clamp_min(1e-5)[:, None, None]
    q = torch.softmax(draft_logits.float() / temps, dim=-1)
    p = _filtered_target_probs(
        target_logits, temperatures, top_ks, top_ps, min_ps, num_verify_rows=n + 1
    )
    return _accept_drafts_rejection_sampling(
        p.view(bs, n + 1, -1),
        q,
        torch.argmax(target_logits.view(bs, n + 1, -1), dim=-1),
        draft_tokens,
        num_verify_drafts,
        top_ks,
        rng_step,
    )


def _accept_drafts_rejection_sampling(
    p: torch.Tensor,
    q: torch.Tensor,
    target_argmax: torch.Tensor,
    draft_tokens: torch.Tensor,
    num_verify_drafts: torch.Tensor,
    top_ks: torch.Tensor,
    rng_step: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rejection-sampling acceptance over p [bs, N + 1, V] and q [bs, N, V]; greedy rows where top_k <= 1.

    target_argmax [bs, N + 1] comes from the raw logits: argmax over p can flip
    on probabilities that round equal.
    """
    n = draft_tokens.shape[1]
    verify_mask = _verify_mask(num_verify_drafts, n)

    greedy_ok = (draft_tokens == target_argmax[:, :n]) & verify_mask
    greedy_num_correct = _leading_true(greedy_ok)
    greedy_bonus = pick(target_argmax, greedy_num_correct)

    vocab_onehot = draft_tokens[..., None] == torch.arange(
        p.shape[-1], device=draft_tokens.device
    )
    p_draft = torch.where(vocab_onehot, p[:, :n], 0).sum(-1)
    q_draft = torch.where(vocab_onehot, q, 0).sum(-1)
    u = hash_uniforms(rng_step, _STREAM_ACCEPT, tuple(p_draft.shape))
    # u <= p / q without dividing by q.
    sample_ok = (u * q_draft <= p_draft) & verify_mask
    sample_num_correct = _leading_true(sample_ok)

    p_at = pick(p, sample_num_correct)
    q_at = pick(q, sample_num_correct.clamp_max(n - 1))
    residual = (p_at - q_at).clamp_min(0)
    # All-zero residual only arises from rounding when p == q; p is exact there.
    residual = torch.where(residual.sum(-1, keepdim=True) > 0, residual, p_at)
    rejected = (sample_num_correct < num_verify_drafts)[:, None]
    weights = torch.where(rejected, residual, p_at)
    sample_bonus = _exponential_race(
        weights, hash_uniforms(rng_step, _STREAM_BONUS, tuple(weights.shape))
    )

    greedy = (top_ks <= 1).view(-1)
    return (
        torch.where(greedy, greedy_num_correct, sample_num_correct),
        torch.where(greedy, greedy_bonus, sample_bonus),
    )


def accept_drafts_candidates(
    top_logits: torch.Tensor,
    top_ids: torch.Tensor,
    draft_tokens: torch.Tensor,
    num_verify_drafts: torch.Tensor,
    draft_ids: torch.Tensor,
    draft_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    rng_step: torch.Tensor,
    block_verification: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """accept_drafts_sampled_filtered for a top-k-only target and a q on K candidates.

    The filtered p lives on each verify row's descending top TARGET_CANDIDATES
    logits top_logits / ids top_ids [pbs * (N + 1), TARGET_CANDIDATES] and q on
    draft_ids [bs, N, K] (logits draft_logits, before temperature), so the
    whole rule runs on [bs, N + 1, TARGET_CANDIDATES] instead of the vocabulary.
    Every sampled row must have top_k <= TARGET_CANDIDATES (target_candidates).
    block_verification picks the prefix by block verification instead of token-wise
    rejection; both are lossless.
    """
    bs, n = draft_tokens.shape
    out_dtype = draft_tokens.dtype
    # Ids and indices run as int32: int64 lanes are emulated on TPU.
    top_logits = top_logits.view(bs, n + 1, -1).float()
    top_ids = top_ids.view(bs, n + 1, -1).to(torch.int32)
    draft_tokens = draft_tokens.to(torch.int32)
    draft_ids = draft_ids.to(torch.int32)
    temps = temperatures.view(-1).float().clamp_min(1e-5)[:, None, None]
    rank = torch.arange(TARGET_CANDIDATES, dtype=torch.int32, device=top_ks.device)
    kept = rank[None, None, :] < top_ks.view(-1, 1, 1)
    p = torch.softmax(torch.where(kept, top_logits / temps, float("-inf")), dim=-1)
    q = torch.softmax(draft_logits.float() / temps, dim=-1)
    verify_mask = _verify_mask(num_verify_drafts, n)

    target_argmax = top_ids[..., 0]
    greedy_ok = (draft_tokens == target_argmax[:, :n]) & verify_mask
    greedy_num_correct = _leading_true(greedy_ok).to(torch.int32)
    greedy_bonus = pick(target_argmax, greedy_num_correct)

    drafts = draft_tokens[..., None]
    p_draft = torch.where(top_ids[:, :n] == drafts, p[:, :n], 0).sum(-1)
    q_draft = torch.where(draft_ids == drafts, q, 0).sum(-1)
    u = hash_uniforms(rng_step, _STREAM_ACCEPT, tuple(p_draft.shape))
    if block_verification:
        sample_num_correct, residual_scale = _block_verify_candidates(
            p, q, top_ids, draft_ids, p_draft, q_draft, u, num_verify_drafts
        )
    else:
        sample_ok = (u * q_draft <= p_draft) & verify_mask
        sample_num_correct = _leading_true(sample_ok).to(torch.int32)
        residual_scale = torch.ones((bs,), dtype=torch.float32, device=p.device)

    p_at = pick(p, sample_num_correct)
    ids_at = pick(top_ids, sample_num_correct)
    rejected_slot = sample_num_correct.clamp_max(n - 1)
    q_at = pick(q, rejected_slot)
    q_ids_at = pick(draft_ids, rejected_slot)
    # q on the target candidates; q's other tokens have p = 0, so no residual there.
    q_on_p = torch.where(
        ids_at[:, :, None] == q_ids_at[:, None, :], q_at[:, None, :], 0
    ).sum(-1)
    rejected = (sample_num_correct < num_verify_drafts.to(torch.int32))[:, None]
    residual = (residual_scale[:, None] * p_at - q_on_p).clamp_min(0)
    residual = torch.where(residual.sum(-1, keepdim=True) > 0, residual, p_at)
    weights = torch.where(rejected, residual, p_at)
    chosen = _exponential_race(
        weights, hash_uniforms(rng_step, _STREAM_BONUS, tuple(weights.shape))
    ).to(torch.int32)
    sample_bonus = pick(ids_at, chosen)

    greedy = (top_ks <= 1).view(-1)
    return (
        torch.where(greedy, greedy_num_correct, sample_num_correct).to(torch.int64),
        torch.where(greedy, greedy_bonus, sample_bonus).to(out_dtype),
    )


def _block_verify_candidates(
    p: torch.Tensor,
    q: torch.Tensor,
    top_ids: torch.Tensor,
    draft_ids: torch.Tensor,
    p_draft: torch.Tensor,
    q_draft: torch.Tensor,
    u: torch.Tensor,
    num_verify_drafts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block verification (Sun et al. 2024, Algorithm 2) on the candidate supports.

    r_i = min(1, r_(i-1) p(d_i) / q(d_i)); prefix i < nv is accepted with prob
    h_i = m_i / (m_i + 1 - r_i), m_i = sum (r_i p_i - q_i)+ over row i, prefix nv
    with r_nv, and the longest accepted prefix tau wins. Returns tau [pbs] int32
    and r_tau [pbs] (1 at tau = 0), the scale of the correction (r_tau p - q)+.
    """
    bs, n = p_draft.shape
    nv = num_verify_drafts.to(torch.int32)
    ratio = p_draft / q_draft.clamp_min(torch.finfo(torch.float32).tiny)
    prefix = torch.ones((bs,), dtype=torch.float32, device=p.device)
    probs = []
    for slot in range(n):
        prefix = torch.clamp_max(prefix * ratio[:, slot], 1.0)
        probs.append(prefix)
    r = torch.stack(probs, dim=1)
    # q of slot i on row i's target candidates; q elsewhere meets p = 0.
    q_on_rows = torch.where(
        top_ids[:, :n, :, None] == draft_ids[:, :, None, :], q[:, :, None, :], 0
    ).sum(-1)
    # Prefix i (column i - 1) scales row i and slot i; prefix n has no next row.
    mass = (r[:, : n - 1, None] * p[:, 1:n] - q_on_rows[:, 1:n]).clamp_min(0).sum(-1)
    mass = torch.cat([mass, torch.zeros_like(mass[:, :1])], dim=1)
    lengths = torch.arange(1, n + 1, dtype=torch.int32, device=p.device)[None, :]
    h = mass / (mass + 1 - r).clamp_min(torch.finfo(torch.float32).tiny)
    exact = (lengths == nv[:, None]) | (r <= 0) | (r >= 1)
    h = torch.where(exact, r, h)
    ok = (u < h) & (lengths <= nv[:, None])
    tau = torch.where(ok, lengths, 0).amax(dim=-1)
    r_tau = torch.where(tau > 0, pick(r, (tau - 1).clamp_min(0)), 1.0)
    return tau, r_tau


def _top_k(values: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    # torch_tpu lowers aten::topk to a full sort; tpu_top_k is XLA's native TopK.
    if values.device.type == "tpu":
        return tpu_top_k(values, k)
    return torch.topk(values, k)


@compiled_op()
def _filtered_target_probs(
    target_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    *,
    num_verify_rows: int,
) -> torch.Tensor:
    """Target p [pbs * (N + 1), V]: temperature, then the target sampler's filter.

    Like TpuSampler, every cutoff is taken on the unfiltered probabilities and
    the survivors are normalized once. Runs inside the accept op's program.
    """
    temps = temperatures.view(-1).float().clamp_min(1e-5)
    temps = temps.repeat_interleave(num_verify_rows)[:, None]
    # Every flag on: disabled rows carry no-op values (TOP_K_ALL, 1.0, 0.0), so
    # this is one program per shape instead of one per flag combination.
    kept = tpu_filter_probs(
        torch.softmax(target_logits.float() / temps, dim=-1),
        top_ks.repeat_interleave(num_verify_rows),
        top_ps.repeat_interleave(num_verify_rows),
        min_ps.repeat_interleave(num_verify_rows),
        need_top_k=True,
        need_top_p=True,
        need_min_p=True,
    )
    return kept / kept.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def accept_drafts_target_only(
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    num_verify_drafts: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    threshold_single: float,
    threshold_acc: float,
    rng_step: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lossless acceptance of a deterministic draft chain against the filtered target p.

    With a one-hot draft q, Leviathan's rule reduces to: accept d_j with prob
    p_j(d_j); at the first rejection k the bonus is drawn from p_k with d_k
    zeroed, else from p_k. This is TPU EAGLE's target-only rule, including the
    speculative_accept_threshold_{single,acc} relaxations (1.0 disables them).
    target_logits are the flat [pbs * (N + 1), V] verify rows; p is filtered
    like the target sampler. Rows with top_k <= 1 take the greedy rule.
    Returns num_correct_drafts and bonus_tokens, [pbs] each.
    """
    bs, n = draft_tokens.shape
    p = _filtered_target_probs(
        target_logits, temperatures, top_ks, top_ps, min_ps, num_verify_rows=n + 1
    ).view(bs, n + 1, -1)
    verify_mask = _verify_mask(num_verify_drafts, n)

    target_argmax = torch.argmax(p, dim=-1)
    greedy_ok = (draft_tokens == target_argmax[:, :n]) & verify_mask
    greedy_num_correct = _leading_true(greedy_ok)
    greedy_bonus = pick(target_argmax, greedy_num_correct)

    vocab = torch.arange(p.shape[-1], device=draft_tokens.device)
    p_draft = torch.where(draft_tokens[..., None] == vocab, p[:, :n], 0).sum(-1)
    u = hash_uniforms(rng_step, _STREAM_ACCEPT, tuple(p_draft.shape))
    sample_ok = (
        (u * threshold_acc <= p_draft) | (p_draft >= threshold_single)
    ) & verify_mask
    sample_num_correct = _leading_true(sample_ok)

    p_at = pick(p, sample_num_correct)
    rejected = sample_num_correct < num_verify_drafts
    rejected_token = pick(draft_tokens, sample_num_correct.clamp_max(n - 1))
    rejected_mask = rejected[:, None] & (vocab[None, :] == rejected_token[:, None])
    residual = torch.where(rejected_mask, 0, p_at)
    # All-zero residual only arises from rounding when p_k(d_k) == 1.
    residual = torch.where(residual.sum(-1, keepdim=True) > 0, residual, p_at)
    sample_bonus = _exponential_race(
        residual, hash_uniforms(rng_step, _STREAM_BONUS, tuple(residual.shape))
    )

    greedy = (top_ks <= 1).view(-1)
    return (
        torch.where(greedy, greedy_num_correct, sample_num_correct),
        torch.where(greedy, greedy_bonus, sample_bonus),
    )


def simulated_real_draft_accept_inputs(
    target_argmax: torch.Tensor,
    draft_tokens: torch.Tensor,
    num_correct_drafts: torch.Tensor,
    num_verify_drafts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token: forced accept length, real tokens.

    Follows the upstream spec_utils rule: the accepted rows commit the draft's own tokens
    and the bonus is the target's token at the first unaccepted row. Eager on purpose: the
    outputs feed finalize_accept, whose programs warmup already builds per bucket.
    SGLANG_TPU_SPEC_SIM_ACCEPT_COMPILED traces it inside one program instead.

    Args:
        target_argmax: [bs, N + 1] the target's greedy token id at each verify row.
        draft_tokens: [bs, N] the draft tokens verified this step; sets the bonus dtype.
        num_correct_drafts: [bs] forced number of accepted drafts, from the simulated
            accept-length sampler.
        num_verify_drafts: [bs] drafts each request can verify this step; caps
            num_correct_drafts.

    Returns:
        num_correct_drafts clamped to num_verify_drafts, and the [bs] bonus tokens
        (target_argmax at that row, in draft_tokens' dtype).
    """
    bs = draft_tokens.shape[0]
    num_correct = torch.minimum(
        num_correct_drafts, num_verify_drafts.to(num_correct_drafts.dtype)
    )
    bonus = torch.gather(
        target_argmax.to(draft_tokens.dtype),
        1,
        num_correct.reshape(bs, 1).to(torch.int64),
    ).reshape(bs)
    return num_correct, bonus


@compiled_op(warmup=lambda ctx: _finalize_warmup_args(ctx))
def finalize_accept(
    draft_tokens: torch.Tensor,
    num_correct_drafts: torch.Tensor,
    bonus_tokens: torch.Tensor,
    seq_lens: torch.Tensor,
    live_mask: torch.Tensor,
) -> AcceptResult:
    """_finalize on its own, for accept outcomes decided outside the step ops."""
    return _finalize(
        draft_tokens, num_correct_drafts, bonus_tokens, seq_lens, live_mask
    )


def _finalize(
    draft_tokens: torch.Tensor,
    num_correct_drafts: torch.Tensor,
    bonus_tokens: torch.Tensor,
    seq_lens: torch.Tensor,
    live_mask: torch.Tensor,
) -> AcceptResult:
    """Accepted tokens and new lengths; padded rows commit nothing so their positions stay 0."""
    last_steps_dtype = torch.int64
    if eager_int32():
        # Every output keeps the carried dtypes (int32): seq_lens' for the
        # lengths, draft_tokens' for the tokens, so no output is an s64 buffer.
        num_correct_drafts = num_correct_drafts.to(seq_lens.dtype)
        bonus_tokens = bonus_tokens.to(draft_tokens.dtype)
        last_steps_dtype = seq_lens.dtype
    n = draft_tokens.shape[1]
    rows_idx = torch.arange(n + 1, device=draft_tokens.device)[None, :]
    num_correct_col = num_correct_drafts[:, None]
    padded_drafts = torch.nn.functional.pad(draft_tokens, (0, 1), value=-1)
    accept_tokens = torch.where(
        rows_idx < num_correct_col,
        padded_drafts,
        torch.where(rows_idx == num_correct_col, bonus_tokens[:, None], -1),
    )
    accept_lens = torch.where(live_mask, num_correct_drafts + 1, 0)
    return AcceptResult(
        num_correct_drafts=num_correct_drafts,
        bonus_tokens=bonus_tokens,
        accept_tokens=accept_tokens,
        accept_lens=accept_lens.to(torch.int32),
        next_seq_lens=seq_lens + accept_lens,
        # Rows past the accepted prefix only write KV past the new length, which
        # later steps overwrite before reading, so any valid id serves.
        window_tokens=accept_tokens.clamp_min(0).reshape(-1),
        window_seq_lens=seq_lens + (n + 1),
        live_mask=live_mask,
        last_steps=accept_lens.to(last_steps_dtype) - 1,
    )


@compiled_op(warmup=lambda ctx: _accept_step_warmup_args(ctx, sampled=False))
def accept_greedy_step(
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    num_verify_drafts: torch.Tensor,
    seq_lens: torch.Tensor,
    live_mask: torch.Tensor,
) -> AcceptResult:
    """accept_drafts_greedy and _finalize in one program."""
    return _accept_greedy_body(
        target_logits, draft_tokens, num_verify_drafts, seq_lens, live_mask
    )


def _accept_greedy_body(
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    num_verify_drafts: torch.Tensor,
    seq_lens: torch.Tensor,
    live_mask: torch.Tensor,
) -> AcceptResult:
    """accept_greedy_step's whole body (FUSED_ACCEPT["greedy_logits"])."""
    num_correct, bonus = accept_drafts_greedy(
        target_logits, draft_tokens, num_verify_drafts
    )
    return _finalize(draft_tokens, num_correct, bonus, seq_lens, live_mask)


@compiled_op(warmup=lambda ctx: _accept_step_warmup_args(ctx, sampled=True))
def accept_sampled_step(
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    num_verify_drafts: torch.Tensor,
    draft_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    seq_lens: torch.Tensor,
    live_mask: torch.Tensor,
    rng_step: torch.Tensor,
) -> tuple[AcceptResult, torch.Tensor]:
    """accept_drafts_sampled and _finalize in one program; also the next rng_step."""
    num_correct, bonus = accept_drafts_sampled(
        target_logits,
        draft_tokens,
        num_verify_drafts,
        draft_logits,
        temperatures,
        top_ks,
        rng_step,
    )
    accept = _finalize(draft_tokens, num_correct, bonus, seq_lens, live_mask)
    return accept, rng_step + 1


@compiled_op()
def accept_sampled_filtered_step(
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    num_verify_drafts: torch.Tensor,
    draft_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    seq_lens: torch.Tensor,
    live_mask: torch.Tensor,
    rng_step: torch.Tensor,
) -> tuple[AcceptResult, torch.Tensor]:
    """accept_drafts_sampled_filtered and _finalize in one program; the owner warms it."""
    num_correct, bonus = accept_drafts_sampled_filtered(
        target_logits,
        draft_tokens,
        num_verify_drafts,
        draft_logits,
        temperatures,
        top_ks,
        top_ps,
        min_ps,
        rng_step,
    )
    accept = _finalize(draft_tokens, num_correct, bonus, seq_lens, live_mask)
    return accept, rng_step + 1


@compiled_op()
def accept_target_only_step(
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    num_verify_drafts: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    threshold_single: float,
    threshold_acc: float,
    seq_lens: torch.Tensor,
    live_mask: torch.Tensor,
    rng_step: torch.Tensor,
) -> tuple[AcceptResult, torch.Tensor]:
    """accept_drafts_target_only and _finalize in one program; the owner warms it."""
    num_correct, bonus = accept_drafts_target_only(
        target_logits,
        draft_tokens,
        num_verify_drafts,
        temperatures,
        top_ks,
        top_ps,
        min_ps,
        threshold_single,
        threshold_acc,
        rng_step,
    )
    accept = _finalize(draft_tokens, num_correct, bonus, seq_lens, live_mask)
    return accept, rng_step + 1


@compiled_op()
def accept_candidates_step(
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    num_verify_drafts: torch.Tensor,
    draft_ids: torch.Tensor,
    draft_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    seq_lens: torch.Tensor,
    live_mask: torch.Tensor,
    rng_step: torch.Tensor,
    block_verification: bool,
) -> tuple[AcceptResult, torch.Tensor]:
    """accept_drafts_candidates and _finalize in one program; the owner warms it."""
    top_logits, top_ids = _top_k(target_logits, TARGET_CANDIDATES)
    num_correct, bonus = accept_drafts_candidates(
        top_logits,
        top_ids,
        draft_tokens,
        num_verify_drafts,
        draft_ids,
        draft_logits,
        temperatures,
        top_ks,
        rng_step,
        block_verification=block_verification,
    )
    accept = _finalize(draft_tokens, num_correct, bonus, seq_lens, live_mask)
    return accept, rng_step + 1


@compiled_op()
def accept_top_k_candidates_step(
    top_logits: torch.Tensor,
    top_ids: torch.Tensor,
    draft_tokens: torch.Tensor,
    num_verify_drafts: torch.Tensor,
    draft_ids: torch.Tensor,
    draft_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    seq_lens: torch.Tensor,
    live_mask: torch.Tensor,
    rng_step: torch.Tensor,
    block_verification: bool,
) -> tuple[AcceptResult, torch.Tensor]:
    """accept_candidates_step on the verify's distributed top-k; the owner warms it."""
    num_correct, bonus = accept_drafts_candidates(
        top_logits,
        top_ids,
        draft_tokens,
        num_verify_drafts,
        draft_ids,
        draft_logits,
        temperatures,
        top_ks,
        rng_step,
        block_verification=block_verification,
    )
    accept = _finalize(draft_tokens, num_correct, bonus, seq_lens, live_mask)
    return accept, rng_step + 1


@compiled_op(warmup=lambda ctx: _greedy_top_k_warmup_args(ctx))
def accept_greedy_top_k_step(
    top_ids: torch.Tensor,
    draft_tokens: torch.Tensor,
    num_verify_drafts: torch.Tensor,
    seq_lens: torch.Tensor,
    live_mask: torch.Tensor,
) -> AcceptResult:
    """accept_greedy_step on the verify's descending top-k ids; the owner warms it."""
    return _accept_greedy_top_k_body(
        top_ids, draft_tokens, num_verify_drafts, seq_lens, live_mask
    )


def _accept_greedy_top_k_body(
    top_ids: torch.Tensor,
    draft_tokens: torch.Tensor,
    num_verify_drafts: torch.Tensor,
    seq_lens: torch.Tensor,
    live_mask: torch.Tensor,
) -> AcceptResult:
    """accept_greedy_top_k_step's whole body, casts included
    (FUSED_ACCEPT["greedy_top_k"])."""
    bs, n = draft_tokens.shape
    # int32 compares and picks: int64 lanes are emulated on TPU.
    target_argmax = top_ids[:, 0].view(bs, n + 1).to(torch.int32)
    num_correct, bonus = _accept_argmax(
        target_argmax, draft_tokens.to(torch.int32), num_verify_drafts
    )
    return _finalize(
        draft_tokens,
        num_correct.to(torch.int64),
        bonus.to(draft_tokens.dtype),
        seq_lens,
        live_mask,
    )


@compiled_op()
def simulated_real_accept_top_k_step(
    top_ids: torch.Tensor,
    draft_tokens: torch.Tensor,
    forced_correct: torch.Tensor,
    num_verify_drafts: torch.Tensor,
    seq_lens: torch.Tensor,
    live_mask: torch.Tensor,
) -> AcceptResult:
    """SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token on the verify's top-k ids, in one
    program (SGLANG_TPU_SPEC_SIM_ACCEPT_COMPILED): the eager branch of TpuSpecWorker._accept
    traced whole. Pure tensors in and out; the owner warms it per bucket.

    Args:
        top_ids: [pbs * (N + 1), K] descending top-k ids per verify row (K =
            TARGET_CANDIDATES, or 1 for the simulated top-1 verify); reads column 0.
        draft_tokens: [pbs, N] the drafts verified this step.
        forced_correct: [pbs] forced number of accepted drafts (simulated sampler).
        num_verify_drafts: [pbs] drafts each request can verify this step.
        seq_lens: [pbs] lengths before the verify.
        live_mask: [pbs] live rows.
    """
    return _sim_accept_top_k_body(
        top_ids, draft_tokens, forced_correct, num_verify_drafts, seq_lens, live_mask
    )


def _sim_accept_top_k_body(
    top_ids: torch.Tensor,
    draft_tokens: torch.Tensor,
    forced_correct: torch.Tensor,
    num_verify_drafts: torch.Tensor,
    seq_lens: torch.Tensor,
    live_mask: torch.Tensor,
) -> AcceptResult:
    """simulated_real_accept_top_k_step's whole body (FUSED_ACCEPT["sim_top_k"])."""
    bs, n = draft_tokens.shape
    num_correct, bonus = simulated_real_draft_accept_inputs(
        top_ids[:, 0].reshape(bs, n + 1),
        draft_tokens,
        forced_correct,
        num_verify_drafts,
    )
    return _finalize(draft_tokens, num_correct, bonus, seq_lens, live_mask)


@compiled_op()
def simulated_real_accept_logits_step(
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    forced_correct: torch.Tensor,
    num_verify_drafts: torch.Tensor,
    seq_lens: torch.Tensor,
    live_mask: torch.Tensor,
) -> AcceptResult:
    """simulated_real_accept_top_k_step on full-vocab verify logits
    [pbs * (N + 1), V] float32 (the verify without distributed top-k, e.g. attention
    DP): the target's token per row is their argmax, as the eager branch takes it."""
    return _sim_accept_logits_body(
        target_logits,
        draft_tokens,
        forced_correct,
        num_verify_drafts,
        seq_lens,
        live_mask,
    )


def _sim_accept_logits_body(
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    forced_correct: torch.Tensor,
    num_verify_drafts: torch.Tensor,
    seq_lens: torch.Tensor,
    live_mask: torch.Tensor,
) -> AcceptResult:
    """simulated_real_accept_logits_step's whole body (FUSED_ACCEPT["sim_logits"])."""
    bs, n = draft_tokens.shape
    num_correct, bonus = simulated_real_draft_accept_inputs(
        torch.argmax(target_logits, dim=-1).reshape(bs, n + 1),
        draft_tokens,
        forced_correct,
        num_verify_drafts,
    )
    return _finalize(draft_tokens, num_correct, bonus, seq_lens, live_mask)


# Out of 2**24: the resolution of the hashed uniforms below.
_SIM_DRAW_SCALE = 1 << 24
_SIM_DRAW_SALT = 0x5EED51A1


def simulated_draw_params(
    simulate_acc_len: float, max_len: int
) -> tuple[int, int, int]:
    """(lower, upper, threshold) of SIMULATE_ACC_METHOD=match-expected: a request
    commits ``upper`` tokens when its 24-bit draw is below ``threshold``, else
    ``lower``; P(upper) = threshold / 2**24 = frac(simulate_acc_len), the
    weight spec_utils.sample_simulated_acc_len gives it (both clamped to
    [1, max_len])."""
    length = max(1.0, min(float(max_len), simulate_acc_len))
    lower = int(length // 1)
    upper = lower + 1 if lower < max_len else lower
    threshold = round((length - lower) * _SIM_DRAW_SCALE) if upper > lower else 0
    return lower, upper, threshold


def draw_simulated_correct(
    draft_tokens: torch.Tensor, seq_lens: torch.Tensor, draw_params: torch.Tensor
) -> torch.Tensor:
    """[pbs] forced number of accepted drafts, one draw per request on device:
    the commit length is draw_params[1] (upper) where the request's 24-bit hash
    is below draw_params[2], else draw_params[0] (lower), minus the bonus.

    The hash keys on (row, length before the verify, first draft token): every
    TP rank holds the same values, so ranks agree without a broadcast. A
    request's length grows every step, so its draws never repeat a key; the
    draft token separates two requests that pass the same length in one row.
    """
    bs, n = draft_tokens.shape
    device = draft_tokens.device
    row = torch.arange(bs, dtype=torch.int32, device=device)
    first = (
        draft_tokens[:, 0].to(torch.int32)
        if n > 0
        else torch.zeros((bs,), dtype=torch.int32, device=device)
    )
    key = _fmix32(seq_lens.to(torch.int32) * _u32(0x9E3779B1) + _u32(_SIM_DRAW_SALT))
    key = _fmix32(key ^ (row * _u32(0x85EBCA77)))
    key = _fmix32(key ^ (first * _u32(0xC2B2AE3D)))
    bits = (key >> 8) & 0xFFFFFF
    params = draw_params.to(torch.int32)
    commit = torch.where(bits < params[2], params[1], params[0])
    return (commit - 1).to(spec_int_dtype())


def _sim_drawn_accept_top_k_body(
    top_ids: torch.Tensor,
    draft_tokens: torch.Tensor,
    draw_params: torch.Tensor,
    num_verify_drafts: torch.Tensor,
    seq_lens: torch.Tensor,
    live_mask: torch.Tensor,
) -> AcceptResult:
    """FUSED_ACCEPT["sim_dev_top_k"]: _sim_accept_top_k_body on device draws
    (SGLANG_TPU_DSV41_SIM_ACCEPT_ON_DEVICE)."""
    forced = draw_simulated_correct(draft_tokens, seq_lens, draw_params)
    return _sim_accept_top_k_body(
        top_ids, draft_tokens, forced, num_verify_drafts, seq_lens, live_mask
    )


def _sim_drawn_accept_logits_body(
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    draw_params: torch.Tensor,
    num_verify_drafts: torch.Tensor,
    seq_lens: torch.Tensor,
    live_mask: torch.Tensor,
) -> AcceptResult:
    """FUSED_ACCEPT["sim_dev_logits"]: _sim_accept_logits_body on device draws."""
    forced = draw_simulated_correct(draft_tokens, seq_lens, draw_params)
    return _sim_accept_logits_body(
        target_logits, draft_tokens, forced, num_verify_drafts, seq_lens, live_mask
    )


# SGLANG_TPU_DSV41_ACCEPT_IN_WRITER: the accept ops the draft KV writer traces in
# place of their own program, by variant (a static element of the writer's key).
# Each maps to the very body its standalone op calls, so outputs are the same
# values and dtypes. Inputs: the standalone op's arguments, in its order;
# live_mask is always last.
FUSED_ACCEPT = {
    "sim_logits": _sim_accept_logits_body,
    "sim_top_k": _sim_accept_top_k_body,
    "greedy_logits": _accept_greedy_body,
    "greedy_top_k": _accept_greedy_top_k_body,
    # SGLANG_TPU_DSV41_SIM_ACCEPT_ON_DEVICE: the sim bodies on device draws; the
    # draw parameters take forced_correct's place.
    "sim_dev_logits": _sim_drawn_accept_logits_body,
    "sim_dev_top_k": _sim_drawn_accept_top_k_body,
}
# The standalone compiled op of each variant (the env-off / fallback path). The
# sim_dev variants have none: their fallback is the sim op on a host draw.
FUSED_ACCEPT_OPS = {
    "sim_logits": simulated_real_accept_logits_step,
    "sim_top_k": simulated_real_accept_top_k_step,
    "greedy_logits": accept_greedy_step,
    "greedy_top_k": accept_greedy_top_k_step,
}


def fused_accept_warm_args(
    variant: str,
    *,
    pbs: int,
    width: int,
    vocab_size: int,
    device: torch.device | str,
    forced_correct: torch.Tensor | None = None,
    num_verify_drafts: torch.Tensor | None = None,
    top_k_width: int = TARGET_CANDIDATES,
) -> tuple[torch.Tensor, ...]:
    """FUSED_ACCEPT[variant]'s inputs at bucket pbs and verify width, shaped and
    typed as serving's (the same dtypes the standalone ops' warmups use): float32
    [pbs * width, vocab_size] logits or int32 [pbs * width, top_k_width] top-k
    ids (TARGET_CANDIDATES, or 1 for the simulated top-1 verify),
    spec_int_dtype [pbs, width - 1] drafts, the simulated forced-correct
    tensor (the worker's cached [pbs] tensor; sim variants only; for sim_dev
    variants the worker's int32 [3] draw parameters), int32 [pbs]
    verify caps (or the worker's), spec_int_dtype seq_lens, bool live_mask (all
    False: the warmup commits no row, as the unfused writer warms with zero
    commit_lens). Shared by the writer's warmup and the tests, so both build the
    keys serving calls."""
    int_dtype = spec_int_dtype()
    if variant.endswith("_logits"):
        target = torch.zeros(
            (pbs * width, vocab_size), dtype=torch.float32, device=device
        )
    elif variant.endswith("_top_k"):
        target = torch.zeros(
            (pbs * width, top_k_width), dtype=torch.int32, device=device
        )
    else:
        raise ValueError(f"unknown fused accept variant {variant!r}")
    if num_verify_drafts is None:
        num_verify_drafts = torch.full(
            (pbs,), width - 1, dtype=torch.int32, device=device
        )
    head = (target, torch.zeros((pbs, width - 1), dtype=int_dtype, device=device))
    if variant.startswith("sim_dev_"):
        if forced_correct is None:
            raise ValueError("a device-drawn accept warms with its draw parameters")
        head = (*head, forced_correct)
    elif variant.startswith("sim_"):
        if forced_correct is None:
            raise ValueError("a simulated accept warms with its forced_correct tensor")
        head = (*head, forced_correct)
    elif not variant.startswith("greedy_"):
        raise ValueError(f"unknown fused accept variant {variant!r}")
    return (
        *head,
        num_verify_drafts,
        torch.zeros((pbs,), dtype=int_dtype, device=device),
        torch.zeros((pbs,), dtype=torch.bool, device=device),
    )


@compiled_op()
def draft_ring_rows(
    rows: VerifyRows,
    req_pool_indices: torch.Tensor,
    reserved_pages: int,
    ring_pages: int,
    page_tokens: int,
) -> VerifyRows:
    """``rows`` with cache_locs the draft SWA ring rows of each verify position
    (request_window.ring_rows: page reserved + slot * ring_pages + (position //
    page_tokens) % ring_pages); slot 0 (bucket padding) writes nothing (0), as the
    zero-padded host ring window gave (SGLANG_TPU_SPEC_DEVICE_DRAFT_RING_ROWS).
    A row whose target cache loc is 0 (dead: guarded or masked by the selector)
    writes nothing either. Address math in int32 (ring rows stay far below 2**31);
    the locations return int64, as VerifyRows carries them."""
    return _ring_rows_of(
        rows, req_pool_indices, reserved_pages, ring_pages, page_tokens
    )


def _ring_rows_of(
    rows: VerifyRows,
    req_pool_indices: torch.Tensor,
    reserved_pages: int,
    ring_pages: int,
    page_tokens: int,
) -> VerifyRows:
    slots = req_pool_indices.to(torch.int32)[:, None]
    positions = rows.positions.to(torch.int32)
    page = reserved_pages + slots * ring_pages + (positions // page_tokens) % ring_pages
    locs = page * page_tokens + positions % page_tokens
    live = (slots != 0) & (rows.cache_locs != 0)
    # The cache-loc dtype of the rows: int64, or int32 with EAGER_INT32_INPUTS.
    locs = torch.where(live, locs, torch.zeros_like(locs)).to(
        torch.int32 if eager_int32() else torch.int64
    )
    return VerifyRows(
        positions=rows.positions,
        cache_locs=locs,
        flat_positions=rows.flat_positions,
        flat_cache_locs=locs.reshape(-1),
    )


@compiled_op()
def live_result_rows(
    accept_tokens: torch.Tensor, accept_lens: torch.Tensor, bs: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The scheduler's [bs] accept rows as fresh buffers, flat tokens first.

    Eager [:bs] clones would defer and fuse into the next FutureMap store, one
    program per (bucket, bs, store) that warmup never builds.
    """
    return accept_tokens[:bs].reshape(-1), accept_lens[:bs]


@compiled_op()
def live_relay_rows(
    accept_tokens: torch.Tensor,
    accept_lens: torch.Tensor,
    bonus_tokens: torch.Tensor,
    seq_lens: torch.Tensor,
    bs: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """live_result_rows plus the [bs] bonus tokens and new seq lens the FutureMap
    relays (SGLANG_TPU_SPEC_FRESH_RELAY_ROWS), all fresh buffers, in one program.

    [:bs] views of the [padded_bs] state reach the eager publish / stash
    index_copy_, which can materialize each one in its own (padded_bs, bs)
    program; fresh rows make the store's input the [bs] buffer warmup builds.
    """
    return (
        accept_tokens[:bs].reshape(-1),
        accept_lens[:bs],
        bonus_tokens[:bs],
        seq_lens[:bs],
    )


def _verify_mask(num_verify_drafts: torch.Tensor, n: int) -> torch.Tensor:
    steps = torch.arange(
        n, dtype=num_verify_drafts.dtype, device=num_verify_drafts.device
    )
    return steps[None, :] < num_verify_drafts[:, None]


def _accept_warmup_args(
    ctx: SpecOpWarmupContext, *, sampled: bool
) -> tuple[torch.Tensor, ...]:
    # Must match the serving call: float32 logits, spec_int_dtype drafts (int64,
    # or int32 with EAGER_INT32_INPUTS), int32 caps.
    bs, rows = ctx.physical_bs, ctx.num_verify_tokens
    n = rows - 1
    args = (
        torch.zeros(
            (bs * rows, ctx.vocab_size), dtype=torch.float32, device=ctx.device
        ),
        torch.zeros((bs, n), dtype=spec_int_dtype(), device=ctx.device),
        torch.full((bs,), n, dtype=torch.int32, device=ctx.device),
    )
    if not sampled:
        return args
    return args + (
        torch.zeros((bs, n, ctx.vocab_size), dtype=torch.float32, device=ctx.device),
        torch.ones((bs,), dtype=torch.float32, device=ctx.device),
        torch.ones((bs,), dtype=torch.int32, device=ctx.device),
    )


def _accept_step_warmup_args(
    ctx: SpecOpWarmupContext, *, sampled: bool
) -> tuple[torch.Tensor, ...]:
    bs = ctx.physical_bs
    tail = (
        torch.zeros((bs,), dtype=spec_int_dtype(), device=ctx.device),
        torch.ones((bs,), dtype=torch.bool, device=ctx.device),
    )
    if not sampled:
        return _accept_warmup_args(ctx, sampled=False) + tail
    rng_step = torch.zeros((1,), dtype=torch.int64, device=ctx.device)
    return _accept_warmup_args(ctx, sampled=True) + tail + (rng_step,)


def _greedy_top_k_warmup_args(ctx: SpecOpWarmupContext) -> tuple[torch.Tensor, ...]:
    # The verify's distributed top-k ids are int32.
    bs, rows = ctx.physical_bs, ctx.num_verify_tokens
    top_ids = torch.zeros(
        (bs * rows, TARGET_CANDIDATES), dtype=torch.int32, device=ctx.device
    )
    return (top_ids, *_accept_step_warmup_args(ctx, sampled=False)[1:])


def _verify_tokens_warmup_args(
    ctx: SpecOpWarmupContext,
) -> tuple[torch.Tensor, torch.Tensor]:
    bs, n = ctx.physical_bs, ctx.num_verify_tokens - 1
    int_dtype = spec_int_dtype()
    return (
        torch.zeros((bs,), dtype=int_dtype, device=ctx.device),
        torch.zeros((bs, n), dtype=int_dtype, device=ctx.device),
    )


def _finalize_warmup_args(ctx: SpecOpWarmupContext) -> tuple[torch.Tensor, ...]:
    bs, n = ctx.physical_bs, ctx.num_verify_tokens - 1
    int_dtype = spec_int_dtype()
    return (
        torch.zeros((bs, n), dtype=int_dtype, device=ctx.device),
        torch.zeros((bs,), dtype=int_dtype, device=ctx.device),
        torch.zeros((bs,), dtype=int_dtype, device=ctx.device),
        torch.zeros((bs,), dtype=int_dtype, device=ctx.device),
        torch.ones((bs,), dtype=torch.bool, device=ctx.device),
    )


# TPU-safe forms, as in correct_drafts_and_bonus_tpu / sample_exponential_race:
# no cumprod, no advanced-index gather, no exponential_ (U64 lowering).
def _leading_true(mask: torch.Tensor) -> torch.Tensor:
    """Length of the all-True prefix along the last dim, [bs] int64."""
    first_false = (~mask).to(torch.int32).argmax(dim=-1)
    return torch.where(mask.all(dim=-1), mask.shape[-1], first_false)


def pick(values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """values[b, index[b], ...] via a one-hot mask, [bs, ...]."""
    # Index and sum keep their dtypes: int64 lanes are emulated on TPU.
    positions = torch.arange(values.shape[1], dtype=index.dtype, device=values.device)
    onehot = positions[None, :] == index[:, None]
    onehot = onehot.view(onehot.shape + (1,) * (values.dim() - 2))
    return torch.where(onehot, values, 0).sum(dim=1, dtype=values.dtype)


def _exponential_race(weights: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """argmax(w / E), E = -log(u) ~ Exp(1), for uniforms u shaped like weights."""
    noise = torch.log(u.clamp_min(torch.finfo(torch.float32).tiny)).neg_()
    return torch.argmax(weights / noise, dim=-1)
