# SPDX-License-Identifier: Apache-2.0
"""GLM LoopLM later-cycle attention on the split sparse-MLA cache.

A later-cycle slot attends, in one softmax, two banks:

* prefix: the paired cycle-0 slot's KV at the Top-K positions cycle 0 attended;
* current: its own KV over ``[pos - window + 1, pos]``.

The banks are gathered from the paged FP8 caches into dense rows and attended
in fp32. Shapes are static (``T`` padded tokens, ``W = topk + window`` columns),
so the graph compiles once per token bucket.
"""

from __future__ import annotations

import torch

# Rows gathered per chunk bound the fp32 working set: [chunk, W, 576].
_TOKEN_CHUNK = 32
# FP8 bytes of a token's RoPE key at the front of its 128-byte rope row.
_ROPE_FP8_BYTES = 64


def row_positions(
    *,
    num_tokens: int,
    kv_lens: torch.Tensor,
    cu_q_lens: torch.Tensor,
    num_real_seqs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per query row ``(seq_id, position, valid)``, as the cache writer places it.

    Mirrors ``kv_cache_utils._row_positions``: a row's position counts back
    from its sequence's KV length, and rows past the real requests are invalid.
    """
    num_seqs = kv_lens.shape[0]
    tok = torch.arange(num_tokens, dtype=torch.int32, device=kv_lens.device)
    seq_ends = cu_q_lens[1:].to(torch.int32)
    seq_id = (tok.unsqueeze(1) >= seq_ends.unsqueeze(0)).sum(dim=1).to(torch.int32)
    active_end = cu_q_lens.index_select(0, num_real_seqs.reshape(1).to(torch.int64))
    valid = tok < active_end
    seq_id = seq_id.clamp(max=num_seqs - 1).to(torch.int64)
    q_start = cu_q_lens.index_select(0, seq_id)
    q_len = cu_q_lens.index_select(0, seq_id + 1) - q_start
    position = kv_lens.index_select(0, seq_id) - q_len + (tok - q_start)
    return seq_id, position.to(torch.int64), valid


def loop_window_rows(
    *,
    num_tokens: int,
    window: int,
    kv_lens: torch.Tensor,
    cu_q_lens: torch.Tensor,
    num_real_seqs: torch.Tensor,
) -> torch.Tensor:
    """i32[T, window] current-bank rows for the sparse kernel: ``pos, pos-1, ..``.

    Valid positions lead each row and the rest is -1, the order the kernel's
    valid-row count assumes; rows past the real requests are all -1.
    """
    _, position, valid = row_positions(
        num_tokens=num_tokens,
        kv_lens=kv_lens,
        cu_q_lens=cu_q_lens,
        num_real_seqs=num_real_seqs,
    )
    offsets = torch.arange(window, dtype=torch.int64, device=position.device)
    rows = position.unsqueeze(1) - offsets.unsqueeze(0)
    keep = (rows >= 0) & valid.unsqueeze(1)
    return torch.where(keep, rows, -1).to(torch.int32)


def position_slots(
    *,
    seq_id: torch.Tensor,
    positions: torch.Tensor,
    page_indices: torch.Tensor,
    num_seqs: int,
    page_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flat cache rows ``page * page_size + offset`` of ``positions`` [T, W].

    ``positions`` below zero are masked; their row reads slot 0, which the TPU
    allocator never hands to a real token.
    """
    pages = page_indices.reshape(num_seqs, -1)
    pages_per_seq = pages.shape[1]
    valid = positions >= 0
    pos = positions.clamp(min=0)
    page_col = (pos // page_size).clamp(max=pages_per_seq - 1)
    page = pages[seq_id.unsqueeze(1), page_col].to(torch.int64)
    rows = page * page_size + pos % page_size
    return torch.where(valid, rows, 0), valid


def _flat_banks(cache_nope: torch.Tensor, cache_rope: torch.Tensor):
    """The split cache's logical uint8 rows: [rows, 512] latents, [rows, 128] rope."""
    num_pages, page_size = cache_nope.shape[:2]
    nope = cache_nope.reshape(num_pages * page_size, -1)
    rope = cache_rope.reshape(num_pages * page_size, -1)
    return nope, rope


def _gather_keys(nope, rope, rows: torch.Tensor, k_scale: float):
    """fp32 ``(latent [C, W, 512], k_pe [C, W, 64])`` of the cache ``rows``."""
    flat = rows.reshape(-1)
    # Gather raw bytes, then bitcast: fp8 index_select is not on every backend.
    latent = nope.index_select(0, flat).view(torch.float8_e4m3fn).to(torch.float32)
    k_pe = (
        rope.index_select(0, flat)[:, :_ROPE_FP8_BYTES]
        .contiguous()
        .view(torch.float8_e4m3fn)
        .to(torch.float32)
    )
    if k_scale != 1.0:
        latent = latent * k_scale
        k_pe = k_pe * k_scale
    return (
        latent.reshape(*rows.shape, -1),
        k_pe.reshape(*rows.shape, -1),
    )


def _attend_chunk(
    *,
    ql_nope: torch.Tensor,
    q_pe: torch.Tensor,
    latent: torch.Tensor,
    k_pe: torch.Tensor,
    valid: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    """One softmax over every column of ``latent``: [C, H, 512] fp32."""
    logits = torch.einsum("chd,cwd->chw", ql_nope.to(torch.float32), latent)
    logits = logits + torch.einsum("chd,cwd->chw", q_pe.to(torch.float32), k_pe)
    logits = logits * sm_scale
    logits = logits.masked_fill(~valid.unsqueeze(1), float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    # A row with no valid column (padding) yields NaN; zero it.
    probs = torch.nan_to_num(probs, nan=0.0)
    return torch.einsum("chw,cwd->chd", probs, latent)


def loop_dual_bank_attention(
    *,
    ql_nope: torch.Tensor,
    q_pe: torch.Tensor,
    prefix_cache: tuple[torch.Tensor, torch.Tensor],
    current_cache: tuple[torch.Tensor, torch.Tensor],
    topk_positions: torch.Tensor,
    window: int,
    kv_lens: torch.Tensor,
    page_indices: torch.Tensor,
    cu_q_lens: torch.Tensor,
    num_real_seqs: torch.Tensor,
    page_size: int,
    sm_scale: float,
    k_scale: float,
) -> torch.Tensor:
    """Later-cycle MLA output in latent space, [T, H, 512] in ``ql_nope``'s dtype.

    ``ql_nope`` [T, H, 512] and ``q_pe`` [T, H, 64] are the absorbed query;
    ``topk_positions`` [T, K] the cycle-0 Top-K, as positions from the start of
    each row's sequence with -1 padding.
    """
    num_tokens = ql_nope.shape[0]
    num_seqs = kv_lens.shape[0]
    seq_id, position, row_valid = row_positions(
        num_tokens=num_tokens,
        kv_lens=kv_lens,
        cu_q_lens=cu_q_lens,
        num_real_seqs=num_real_seqs,
    )
    offsets = torch.arange(window, dtype=torch.int64, device=position.device)
    window_positions = position.unsqueeze(1) - offsets.unsqueeze(0)
    prefix_rows, prefix_valid = position_slots(
        seq_id=seq_id,
        positions=topk_positions[:num_tokens].to(torch.int64),
        page_indices=page_indices,
        num_seqs=num_seqs,
        page_size=page_size,
    )
    window_rows, window_valid = position_slots(
        seq_id=seq_id,
        positions=window_positions,
        page_indices=page_indices,
        num_seqs=num_seqs,
        page_size=page_size,
    )
    prefix_valid = prefix_valid & row_valid.unsqueeze(1)
    window_valid = window_valid & row_valid.unsqueeze(1)

    prefix_nope, prefix_rope = _flat_banks(*prefix_cache)
    current_nope, current_rope = _flat_banks(*current_cache)
    outputs = []
    for start in range(0, num_tokens, _TOKEN_CHUNK):
        end = min(start + _TOKEN_CHUNK, num_tokens)
        p_latent, p_pe = _gather_keys(
            prefix_nope, prefix_rope, prefix_rows[start:end], k_scale
        )
        c_latent, c_pe = _gather_keys(
            current_nope, current_rope, window_rows[start:end], k_scale
        )
        outputs.append(
            _attend_chunk(
                ql_nope=ql_nope[start:end],
                q_pe=q_pe[start:end],
                latent=torch.cat([p_latent, c_latent], dim=1),
                k_pe=torch.cat([p_pe, c_pe], dim=1),
                valid=torch.cat(
                    [prefix_valid[start:end], window_valid[start:end]], dim=1
                ),
                sm_scale=sm_scale,
            )
        )
    return torch.cat(outputs, dim=0).to(ql_nope.dtype)
