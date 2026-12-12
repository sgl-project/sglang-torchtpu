# SPDX-License-Identifier: Apache-2.0
"""Qwen4-Exp PLE batch layout for the TPU compiled forward.

Why: _prepare_ple_batch runs inside the compiled forward. It reads the token
     count and the row width from host fields (global_num_token_non_padded_cpu,
     max(extend_seq_lens_cpu)), which Dynamo guards on and direct_compile bakes
     into the graph; it builds a msgspec.Struct, which Dynamo cannot
     instantiate; and its request offsets are an int64 cumsum, which aborts
     libtpu codegen under --xla_tpu_use_associative_scan_emitter=false.
How: AROUND _prepare_ple_batch for idle, decode and extend batches: every
     shape comes from the token and batch buckets (all physical tokens are
     processed, padded ones invalid; an extend row spans the token bucket),
     the offsets are an int32 cumsum, and the batch is a NamedTuple with
     _PLEBatch's fields. Speculative and two-batch-overlap batches keep core's.
Upstream seam issue: not filed (local prototype).
Remove when: core derives the PLE layout from bucket shapes and int32 offsets.
"""

from typing import Any, Callable, NamedTuple, Optional

import torch


class PLEBatch(NamedTuple):
    """_PLEBatch's fields in its order; Dynamo can build a NamedTuple."""

    mode: Any
    use_decode_fast_path: bool
    physical_tokens: int
    processed_tokens: int
    lengths: torch.Tensor
    row_width: int
    req_indices: torch.Tensor
    token_offsets: torch.Tensor
    valid_tokens: torch.Tensor
    state_indices: torch.Tensor
    query_start_loc: Optional[torch.Tensor]
    ngram_context: Optional[torch.Tensor]
    ngram_eos_token_id: Optional[int]


def _keeps_core_layout(forward_batch: Any, mode: Any) -> bool:
    spec_algorithm = forward_batch.spec_algorithm
    return (
        mode.is_target_verify()
        or forward_batch.spec_info is not None
        or (spec_algorithm is not None and not spec_algorithm.is_none())
        or forward_batch.tbo_parent_token_range is not None
    )


def _extend_layout(extend_seq_lens: torch.Tensor, positions: torch.Tensor):
    """(lengths, req_indices, token_offsets, query_start_loc) of padded extend rows."""
    lengths = extend_seq_lens.to(torch.int32)
    # int32 is exact: the offsets are bounded by the token bucket.
    query_start_loc = torch.cat(
        [lengths.new_zeros(1), torch.cumsum(lengths, dim=0, dtype=torch.int32)]
    ).long()
    req_indices = torch.searchsorted(query_start_loc, positions, right=True) - 1
    req_indices = req_indices.clamp(min=0, max=lengths.shape[0] - 1)
    token_offsets = positions - query_start_loc.index_select(0, req_indices)
    return lengths.long(), req_indices, token_offsets, query_start_loc


def prepare_ple_batch(
    original: Callable[..., Any],
    input_ids: torch.Tensor,
    forward_batch: Any,
    *,
    ngram_size: Optional[int],
    ngram_eos_token_id: Optional[int],
) -> Optional[PLEBatch]:
    """AROUND qwen4_exp._prepare_ple_batch."""
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.models import qwen4_exp as core

    mode = core._get_ple_forward_mode(forward_batch)
    if _keeps_core_layout(forward_batch, mode):
        return original(
            input_ids,
            forward_batch,
            ngram_size=ngram_size,
            ngram_eos_token_id=ngram_eos_token_id,
        )
    core.get_req_to_token_pool().ple_window_cache = None
    if mode.is_idle():
        return None

    tokens = input_ids.reshape(-1)
    num_tokens = tokens.shape[0]
    positions = torch.arange(num_tokens, device=tokens.device, dtype=torch.long)
    is_decode = mode.is_decode()
    if is_decode:
        lengths = torch.ones(num_tokens, dtype=torch.long, device=tokens.device)
        req_indices, token_offsets = positions, torch.zeros_like(positions)
        row_width, query_start_loc = 1, None
    else:
        if forward_batch.extend_seq_lens is None:
            raise RuntimeError(f"PLE requires sequence lengths in {mode!r}")
        lengths, req_indices, token_offsets, query_start_loc = _extend_layout(
            forward_batch.extend_seq_lens, positions
        )
        row_width = num_tokens
        if mode not in (ForwardMode.EXTEND, ForwardMode.MIXED):
            query_start_loc = None
    sequence_count = lengths.shape[0]
    valid_tokens = token_offsets < lengths.index_select(0, req_indices)

    # Rows without tokens, or decode rows without a cache slot, use dummy slot 0.
    valid_rows = lengths.ne(0)
    if is_decode and forward_batch.out_cache_loc is not None:
        valid_rows = forward_batch.out_cache_loc[:sequence_count].ne(0)
    state_indices = (
        core.get_attn_backend()
        .forward_state_slots(sequence_count, None)
        .working.long()
        .clamp(min=0)
    )
    state_indices = torch.where(
        valid_rows, state_indices, torch.zeros_like(state_indices)
    )

    ngram_context = None
    if ngram_size is not None:
        eos = tokens.new_full((), ngram_eos_token_id)
        if is_decode:
            padded = tokens.unsqueeze(1)
        else:
            padded = tokens.new_full((sequence_count, row_width), ngram_eos_token_id)
            padded[req_indices, token_offsets] = torch.where(valid_tokens, tokens, eos)
        router = core.get_token_to_kv_pool().layer_router
        router.wait_for_part(core.NGRAM_PART)
        history = router.part_view(core.NGRAM_PART).get_context(state_indices)
        if history.shape[1] != ngram_size - 1:
            raise RuntimeError(
                "Qwen4 PLE N-gram cache has the wrong context width: "
                f"{history.shape[1]=} {ngram_size=}"
            )
        ngram_context = torch.cat([history, padded], dim=1)

    return PLEBatch(
        mode=mode,
        use_decode_fast_path=(
            is_decode and core.envs.SGLANG_ENABLE_QWEN4_PLE_FUSION.get()
        ),
        physical_tokens=num_tokens,
        processed_tokens=num_tokens,
        lengths=lengths,
        row_width=row_width,
        req_indices=req_indices,
        token_offsets=token_offsets,
        valid_tokens=valid_tokens,
        state_indices=state_indices,
        query_start_loc=query_start_loc,
        ngram_context=ngram_context,
        ngram_eos_token_id=ngram_eos_token_id,
    )


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType

    return [
        (
            "sglang.srt.models.qwen4_exp._prepare_ple_batch",
            prepare_ple_batch,
            HookType.AROUND,
        ),
    ]
