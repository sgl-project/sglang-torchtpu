"""Device ops for TpuSpecWorker: draft sampling and lossless acceptance.

Fixed shapes only; no host reads. The compiled ops take [pbs] bucket rows and are
warmed per batch bucket, by precompile_spec_v2_ops or by the owning worker when
the warmup needs model config.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from sglang.srt.compilation.compiled_op import compiled_op
from sglang_tpu.dflash_utils_tpu import select_dflash_verify_cache_locs_tpu
from sglang_tpu.experimental.speculative.spec_types import (
    AcceptResult,
    BlockStep,
    DraftBlockInputs,
    VerifyRows,
    map_carry,
)
from sglang_tpu.sampling.request_seeds import seeded_exponential_race
from sglang_tpu.sampling_mask import tpu_filter_probs
from sglang_tpu.spec_op_warmup import SpecOpWarmupContext
from sglang_tpu.top_k import tpu_top_k


def sample_tokens(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    uniforms: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample one token per row of [pbs, V] logits; rows with top_k <= 1 take argmax.

    Uses the exponential race argmax(p / E), E ~ Exp(1), instead of multinomial
    so the op lowers to a fixed-shape argmax on TPU. uniforms [pbs, V] default
    to the TPU generator.
    """
    greedy = torch.argmax(logits, dim=-1)
    temps = temperatures.float().clamp_min(1e-5)[:, None]
    probs = torch.softmax(logits.float() / temps, dim=-1)
    u = torch.rand_like(probs, dtype=torch.float32) if uniforms is None else uniforms
    return torch.where(top_ks <= 1, greedy, _exponential_race(probs, u))


# Target candidates acceptance keeps per verify row; covers top_k up to this.
TARGET_CANDIDATES = 64

# hash_uniforms streams; one step's draft walk and acceptance share its rng_step.
STREAM_DRAFT = 0
_STREAM_ACCEPT = 1
_STREAM_BONUS = 2
# A DSpark walk's step j draws from stream STREAM_DRAFT_STEPS + j.
STREAM_DRAFT_STEPS = 3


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
def gather_future_bucket_state(
    output_tokens_buf: torch.Tensor,
    new_seq_lens_buf: torch.Tensor,
    padded_req_pool_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather [pbs] bonus_tokens and int64 seq_lens directly from FutureMap.

    Padded rows carry the reserved pool row 0 and are masked to 0 so the output
    matches pad_state_rows(output_tokens_buf[fi], new_seq_lens_buf[fi], None, pbs)
    without intermediate variable-bs gathers.
    """
    live = padded_req_pool_indices != 0
    bonus = torch.where(
        live,
        output_tokens_buf.index_select(0, padded_req_pool_indices).to(torch.int64),
        0,
    )
    seq_lens = torch.where(
        live,
        new_seq_lens_buf.index_select(0, padded_req_pool_indices).to(torch.int64),
        0,
    )
    return bonus, seq_lens


@compiled_op()
def seed_pd_carry_and_checkpoints(
    carry: torch.Tensor,
    rows: torch.Tensor,
    hidden: torch.Tensor,
    checkpoint_read_offsets: torch.Tensor,
    mamba_slots: torch.Tensor,
    at_slot: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse PD carry table write and GDN checkpoint offset reset into one op."""
    return (
        carry.index_copy(0, rows, hidden),
        checkpoint_read_offsets.index_fill(0, mamba_slots, at_slot),
    )


@compiled_op()
def seed_pd_carry_checkpoints_and_dsa(
    carry: torch.Tensor,
    rows: torch.Tensor,
    hidden: torch.Tensor,
    checkpoint_read_offsets: torch.Tensor,
    mamba_slots: torch.Tensor,
    at_slot: int,
    dsa_seed_topk_table: torch.Tensor,
    dsa_seeds: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse PD carry, GDN checkpoint reset, and DSA seed top-k write into one op."""
    return (
        carry.index_copy(0, rows, hidden),
        checkpoint_read_offsets.index_fill(0, mamba_slots, at_slot),
        dsa_seed_topk_table.index_copy(0, rows, dsa_seeds),
    )


@compiled_op()
def pad_state_rows(
    bonus_tokens: torch.Tensor,
    seq_lens: torch.Tensor,
    draft_carry: Any,
    padded_bs: int,
) -> tuple[torch.Tensor, torch.Tensor, Any]:
    """Live [bs] decode state zero-padded to the [padded_bs] bucket in one program.

    seq_lens become int64; draft_carry is a NamedTuple of row-aligned tensors or
    None. The owning worker warms each (bs, padded_bs) pair it can serve.
    """

    def pad(rows: torch.Tensor) -> torch.Tensor:
        pad_rows = padded_bs - rows.shape[0]
        return torch.nn.functional.pad(rows, [0, 0] * (rows.dim() - 1) + [0, pad_rows])

    return (
        pad(bonus_tokens),
        pad(seq_lens.to(torch.int64)),
        map_carry(draft_carry, pad),
    )


def _select_rows(
    verify_cache_candidates: torch.Tensor,
    committed_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    num_rows: int,
) -> VerifyRows:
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
        first_cache_locs=cache_locs[:, 0],
    )


def _plan_rows(
    verify_plan: torch.Tensor, plan_maps: int, seq_lens: torch.Tensor, num_rows: int
) -> tuple[VerifyRows, ...]:
    """Active rows of each slot map packed in TpuSpecVerifyInput.verify_plan."""
    span = (verify_plan.shape[1] - 1) // plan_maps
    committed_lens = verify_plan[:, -1]
    return tuple(
        _select_rows(
            verify_plan[:, i * span : (i + 1) * span],
            committed_lens,
            seq_lens,
            num_rows,
        )
        for i in range(plan_maps)
    )


@compiled_op()
def select_verify_rows(
    verify_plan: torch.Tensor,
    seq_lens: torch.Tensor,
    num_rows: int | None = None,
) -> VerifyRows:
    """Select active rows of a TpuSpecVerifyInput.verify_plan (candidate slots,
    then the committed base); the worker warms its capacity/width combinations."""
    verify_cache_candidates, committed_lens = verify_plan[:, :-1], verify_plan[:, -1]
    if num_rows is None:
        num_rows = verify_cache_candidates.shape[1] // 2
    return _select_rows(verify_cache_candidates, committed_lens, seq_lens, num_rows)


def _draft_block_inputs(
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
def select_block_step(
    verify_plan: torch.Tensor,
    plan_maps: int,
    seq_lens: torch.Tensor,
    num_rows: int,
    bonus_tokens: torch.Tensor,
    live_mask: torch.Tensor,
    mask_token_id: int,
    width: int,
    rng_step: torch.Tensor,
) -> BlockStep:
    """A block-draft step's verify rows per plan map, draft inputs, and next rng_step.

    Fuses select_verify_rows across packed maps with build_draft_block_inputs on
    map 0's rows and advances rng_step in the same compiled program.
    """
    rows = _plan_rows(verify_plan, plan_maps, seq_lens, num_rows)
    inputs = _draft_block_inputs(
        bonus_tokens, rows[0], seq_lens, live_mask, mask_token_id, width
    )
    return BlockStep(rows=rows, draft_inputs=inputs, next_rng_step=rng_step + 1)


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
    return _draft_block_inputs(
        bonus_tokens, rows, seq_lens, live_mask, mask_token_id, width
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
    # u < p / q without dividing by q. The uniforms are half-open, [0, 1), so the
    # strict test accepts with probability p / q and never at p = 0.
    sample_ok = (u * q_draft < p_draft) & verify_mask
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
        # Strict on the half-open uniforms, as in the full-vocabulary rule.
        sample_ok = (u * q_draft < p_draft) & verify_mask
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
    # The CUDA tree kernel's rule (upstream SGLang #35798): a draft the target gives no
    # mass is never accepted, and the strict test on half-open uniforms accepts
    # with probability p / threshold_acc.
    sample_ok = (
        (p_draft > 0)
        & ((u * threshold_acc < p_draft) | (p_draft >= threshold_single))
        & verify_mask
    )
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


@compiled_op()
def accept_real_draft_step(
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    forced_correct: torch.Tensor,
    num_verify_drafts: torch.Tensor,
    seq_lens: torch.Tensor,
    live_mask: torch.Tensor,
) -> AcceptResult:
    """_accept_real_draft on full-vocabulary verify logits; the owner warms it."""
    bs, n = draft_tokens.shape
    target_argmax = torch.argmax(target_logits.view(bs, n + 1, -1), dim=-1)
    return _accept_real_draft(
        target_argmax,
        draft_tokens,
        forced_correct,
        num_verify_drafts,
        seq_lens,
        live_mask,
    )


@compiled_op()
def accept_real_draft_top_k_step(
    top_ids: torch.Tensor,
    draft_tokens: torch.Tensor,
    forced_correct: torch.Tensor,
    num_verify_drafts: torch.Tensor,
    seq_lens: torch.Tensor,
    live_mask: torch.Tensor,
) -> AcceptResult:
    """_accept_real_draft on the verify's descending top-k ids (any width); the owner warms it."""
    bs, n = draft_tokens.shape
    return _accept_real_draft(
        top_ids[:, 0].view(bs, n + 1),
        draft_tokens,
        forced_correct,
        num_verify_drafts,
        seq_lens,
        live_mask,
    )


def _accept_real_draft(
    target_argmax: torch.Tensor,
    draft_tokens: torch.Tensor,
    forced_correct: torch.Tensor,
    num_verify_drafts: torch.Tensor,
    seq_lens: torch.Tensor,
    live_mask: torch.Tensor,
) -> AcceptResult:
    """SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token: forced accept length, real tokens.

    As upstream spec_utils: commit min(forced_correct, num_verify_drafts) of the draft's
    own tokens, then the target's [pbs, N + 1] argmax at the next row as the bonus.
    """
    # int32 compares and picks: int64 lanes are emulated on TPU.
    num_correct = torch.minimum(
        forced_correct.to(torch.int32), num_verify_drafts.to(torch.int32)
    )
    bonus = pick(target_argmax.to(torch.int32), num_correct)
    return _finalize(
        draft_tokens,
        num_correct.to(forced_correct.dtype),
        bonus.to(draft_tokens.dtype),
        seq_lens,
        live_mask,
    )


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
        last_steps=accept_lens.to(torch.int64) - 1,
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


def _verify_positions(seq_lens: torch.Tensor, num_rows: int) -> torch.Tensor:
    """[pbs, N + 1] positions of the verify rows' input tokens, as in VerifyRows."""
    offsets = torch.arange(num_rows, dtype=seq_lens.dtype, device=seq_lens.device)
    return seq_lens[:, None] + offsets


def accept_drafts_seeded(
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    num_verify_drafts: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    sampling_seeds: torch.Tensor,
    seq_lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Target-match acceptance against the target's seeded draws (request_seeds).

    Verify row j draws its token as the target sampler would, from the row's
    seed at the row's position: d_j is accepted while it equals that draw, and
    the bonus is the draw at the first mismatch. The emitted tokens are the
    target's seeded samples whatever the draft proposes, so the rule is lossless
    and a seeded request repeats itself. Rows with top_k <= 1 take the greedy
    rule. Returns num_correct_drafts and bonus_tokens, [pbs] each.
    """
    bs, n = draft_tokens.shape
    p = _filtered_target_probs(
        target_logits, temperatures, top_ks, top_ps, min_ps, num_verify_rows=n + 1
    ).view(bs, n + 1, -1)
    target = torch.where(
        (top_ks <= 1).view(-1, 1),
        torch.argmax(target_logits.view(bs, n + 1, -1), dim=-1),
        seeded_exponential_race(p, sampling_seeds, _verify_positions(seq_lens, n + 1)),
    )
    return _accept_argmax(target, draft_tokens, num_verify_drafts)


def accept_drafts_seeded_top_k(
    top_logits: torch.Tensor,
    top_ids: torch.Tensor,
    draft_tokens: torch.Tensor,
    num_verify_drafts: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    sampling_seeds: torch.Tensor,
    seq_lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """accept_drafts_seeded on the verify's descending top TARGET_CANDIDATES.

    Every sampled row keeps top_k <= TARGET_CANDIDATES and nothing else
    (target_candidates), and the race keys its draws by token id, so racing the
    candidates draws what the full-vocabulary race would.
    """
    bs, n = draft_tokens.shape
    top_logits = top_logits.view(bs, n + 1, -1).float()
    top_ids = top_ids.view(bs, n + 1, -1).to(torch.int32)
    temps = temperatures.view(-1).float().clamp_min(1e-5)[:, None, None]
    rank = torch.arange(top_ids.shape[-1], dtype=torch.int32, device=top_ids.device)
    kept = rank[None, None, :] < top_ks.view(-1, 1, 1)
    p = torch.softmax(torch.where(kept, top_logits / temps, float("-inf")), dim=-1)
    chosen = seeded_exponential_race(
        p, sampling_seeds, _verify_positions(seq_lens, n + 1), token_ids=top_ids
    ).to(torch.int32)
    sampled = torch.where(rank == chosen[..., None], top_ids, 0).sum(
        -1, dtype=torch.int32
    )
    target = torch.where((top_ks <= 1).view(-1, 1), top_ids[..., 0], sampled)
    # int32 compares and picks: int64 lanes are emulated on TPU.
    num_correct, bonus = _accept_argmax(
        target, draft_tokens.to(torch.int32), num_verify_drafts
    )
    return num_correct.to(torch.int64), bonus.to(draft_tokens.dtype)


@compiled_op()
def accept_seeded_step(
    target_logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    num_verify_drafts: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    sampling_seeds: torch.Tensor,
    seq_lens: torch.Tensor,
    live_mask: torch.Tensor,
    rng_step: torch.Tensor,
) -> tuple[AcceptResult, torch.Tensor]:
    """accept_drafts_seeded and _finalize in one program; the owner warms it."""
    num_correct, bonus = accept_drafts_seeded(
        target_logits,
        draft_tokens,
        num_verify_drafts,
        temperatures,
        top_ks,
        top_ps,
        min_ps,
        sampling_seeds,
        seq_lens,
    )
    accept = _finalize(draft_tokens, num_correct, bonus, seq_lens, live_mask)
    return accept, rng_step + 1


@compiled_op()
def accept_seeded_top_k_step(
    top_logits: torch.Tensor,
    top_ids: torch.Tensor,
    draft_tokens: torch.Tensor,
    num_verify_drafts: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    sampling_seeds: torch.Tensor,
    seq_lens: torch.Tensor,
    live_mask: torch.Tensor,
    rng_step: torch.Tensor,
) -> tuple[AcceptResult, torch.Tensor]:
    """accept_seeded_step on the verify's distributed top-k; the owner warms it."""
    num_correct, bonus = accept_drafts_seeded_top_k(
        top_logits,
        top_ids,
        draft_tokens,
        num_verify_drafts,
        temperatures,
        top_ks,
        sampling_seeds,
        seq_lens,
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
def rank_digest(
    rng_step: torch.Tensor, accept_tokens: torch.Tensor, next_seq_lens: torch.Tensor
) -> torch.Tensor:
    """[rng_step, sum(accept_tokens), sum(next_seq_lens)], the TP rank-agreement check."""
    return torch.stack([rng_step.view(()), accept_tokens.sum(), next_seq_lens.sum()])


@compiled_op()
def live_result_rows(
    accept_tokens: torch.Tensor, accept_lens: torch.Tensor, bs: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The scheduler's [bs] accept rows as fresh buffers, flat tokens first.

    Eager [:bs] clones would defer and fuse into the next FutureMap store, one
    program per (bucket, bs, store) that warmup never builds.
    """
    return accept_tokens[:bs].reshape(-1), accept_lens[:bs]


def _verify_mask(num_verify_drafts: torch.Tensor, n: int) -> torch.Tensor:
    steps = torch.arange(
        n, dtype=num_verify_drafts.dtype, device=num_verify_drafts.device
    )
    return steps[None, :] < num_verify_drafts[:, None]


def _accept_warmup_args(
    ctx: SpecOpWarmupContext, *, sampled: bool
) -> tuple[torch.Tensor, ...]:
    # Must match the serving call: float32 logits, int64 drafts, int32 caps.
    bs, rows = ctx.physical_bs, ctx.num_verify_tokens
    n = rows - 1
    args = (
        torch.zeros(
            (bs * rows, ctx.vocab_size), dtype=torch.float32, device=ctx.device
        ),
        torch.zeros((bs, n), dtype=torch.int64, device=ctx.device),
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
        torch.zeros((bs,), dtype=torch.int64, device=ctx.device),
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
    return (
        torch.zeros((bs,), dtype=torch.int64, device=ctx.device),
        torch.zeros((bs, n), dtype=torch.int64, device=ctx.device),
    )


def _finalize_warmup_args(ctx: SpecOpWarmupContext) -> tuple[torch.Tensor, ...]:
    bs, n = ctx.physical_bs, ctx.num_verify_tokens - 1
    return (
        torch.zeros((bs, n), dtype=torch.int64, device=ctx.device),
        torch.zeros((bs,), dtype=torch.int64, device=ctx.device),
        torch.zeros((bs,), dtype=torch.int64, device=ctx.device),
        torch.zeros((bs,), dtype=torch.int64, device=ctx.device),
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
