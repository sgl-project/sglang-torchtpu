"""TPU helpers shared by the DFlash-family draft loops (DFLASH, DSpark).

Also hosts device-resident verify-block addressing. The host trails device
acceptance by one commit, so kv_committed_len is an exact base: the true prefix
is base + commit_lens with commit_lens in [0, block_size]. That bound lets the
host pre-gather every slot the next verify block could occupy and leave the
choice to the device. page_aligned_decode_alloc_lens already reserves
2 * block_size for the lag, so the window costs no extra allocation.
"""

from __future__ import annotations

import torch
from torch import nn

from sglang.srt.distributed import model_parallel_is_initialized
from sglang.srt.runtime_context import get_parallel
from sglang_tpu.compilation.compiled_op import compiled_op
from sglang_tpu.kernels.distributed_topk import SUPPORTED_WORLD_SIZES
from sglang_tpu.spec_op_warmup import make_dflash_verify_cache_locs_args
from sglang_tpu.top_k import (
    TpuVocabShard,
    distributed_tpu_top_k,
    supports_distributed_tpu_top_k,
)


def _tp_size() -> int:
    return (
        int(get_parallel().tp_group.world_size)
        if model_parallel_is_initialized()
        else 1
    )


def _uses_pallas_top_k(lm_head: nn.Module, tp_size: int) -> bool:
    """Whether the draft argmax runs the Pallas distributed TopK on a vocab-sharded head."""
    return tp_size in SUPPORTED_WORLD_SIZES and supports_distributed_tpu_top_k(
        lm_head, top_k=1
    )


def register_argmax_draft_top_k(lm_head: nn.Module) -> None:
    """Register the distributed TopK op argmax_draft_tokens_tpu traces under TP."""
    # The target registers it when compiling its logits processor, which a P/D
    # decode engine never does; tracing would otherwise build it in the forward.
    tp_size = _tp_size()
    if _uses_pallas_top_k(lm_head, tp_size):
        from sglang_tpu.distributed_topk_pallas import (
            register_pallas_distributed_top_k_op,
        )

        register_pallas_distributed_top_k_op(tp_size)


def argmax_draft_tokens_tpu(
    *,
    lm_head: nn.Module,
    hidden_states: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    """Greedy draft tokens from the target lm_head, for the eager draft tail.

    Reads block_size - 1 rows per request: position 0 is the anchor token the
    caller already has.

    Args:
      lm_head: Target head; weight is [vocab_shard, hidden]. Under TP the shard
        is local and shard_indices carries the global offset.
      hidden_states: Draft hidden states, [bs * block_size, hidden].
      block_size: Draft rows per request.

    Returns:
      Argmax token ids in the global vocab, [bs, block_size - 1] int64.
    """
    hs_3d = hidden_states.view(-1, block_size, hidden_states.shape[-1])
    bs = hs_3d.shape[0]
    hs = hs_3d[:, 1:, :].reshape(-1, hs_3d.shape[-1])
    from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method

    # A quant method takes the activation as is, as in the logits processor; an
    # unquantized head multiplies in its weight dtype.
    if not should_apply_lm_head_quant_method(lm_head, lm_head.quant_method):
        hs = hs.to(lm_head.weight.dtype)

    tp_size = _tp_size()
    # Through the head's own quant method, so a quantized head serves the draft too.
    local_logits = lm_head.quant_method.apply(lm_head, hs)
    if _uses_pallas_top_k(lm_head, tp_size):
        _, global_token_ids = distributed_tpu_top_k(
            local_logits,
            TpuVocabShard.from_lm_head(lm_head),
            k=1,
            group=get_parallel().tp_group,
        )
        tokens = global_token_ids.squeeze(-1).to(torch.long)
        return tokens.view(bs, block_size - 1)

    shard = getattr(lm_head, "shard_indices", None)
    num_org = int(shard.num_org_elements) if shard is not None else 0
    org_vocab_start = int(shard.org_vocab_start_index) if shard is not None else 0
    if num_org > 0:
        local_logits = local_logits[:, :num_org]

    local_max, tokens = local_logits.max(dim=-1)
    tokens = tokens.to(torch.long)
    if org_vocab_start > 0:
        tokens.add_(org_vocab_start)
    if tp_size > 1 and supports_distributed_tpu_top_k(lm_head, top_k=1):
        # A vocab-sharded head outside the Pallas TopK sizes (e.g. a DP-attention
        # draft on TP2/TP4): take each shard's best and keep the global one.
        group = get_parallel().tp_group
        shard_max = group.all_gather(local_max.float().unsqueeze(-1), dim=-1)
        shard_tokens = group.all_gather(tokens.unsqueeze(-1), dim=-1)
        best_shard = shard_max.argmax(dim=-1, keepdim=True)
        tokens = shard_tokens.gather(-1, best_shard).squeeze(-1)
    return tokens.view(bs, block_size - 1)


def _select_verify_cache_locs(
    candidates: torch.Tensor,
    seq_lens: torch.Tensor,
    committed_lens: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    """Slice the block starting at seq_lens - committed_lens out of candidates.

    Args:
      candidates: Slot ids for [base, base + 2 * capacity), where capacity
        bounds both the preceding commit and the active block_size.
      seq_lens: Device prefix lengths, [bs].
      committed_lens: Device mirror of the host base, [bs].
      block_size: Verify block width.

    Returns:
      Slot ids, [bs, block_size].
    """
    device = candidates.device
    # Binds only on the zero-filled bucket-padding rows; live rows stay inside
    # [0, capacity] by the one-commit lag, even after a shorter adaptive step.
    offsets = (seq_lens.to(torch.int64) - committed_lens.to(torch.int64)).clamp_(
        0, candidates.shape[1] // 2
    )
    columns = offsets[:, None] + torch.arange(
        block_size, device=device, dtype=torch.int64
    )
    rows = torch.arange(candidates.shape[0], device=device, dtype=torch.int64)
    return candidates[rows[:, None], columns]


@compiled_op(warmup=make_dflash_verify_cache_locs_args)
def select_dflash_verify_cache_locs_tpu(
    candidates: torch.Tensor,
    seq_lens: torch.Tensor,
    committed_lens: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    """Pick the verify block's slots out of the pre-gathered candidate window.

    Args:
      candidates: Slot ids for [base, base + 2 * block_size),
        [bs, 2 * block_size].
      seq_lens: Device prefix lengths, [bs], equal to base plus the previous
        step's commit length.
      committed_lens: Device mirror of the host base, [bs].
      block_size: Verify block width.

    Returns:
      Slot ids, [bs, block_size].
    """
    return _select_verify_cache_locs(candidates, seq_lens, committed_lens, block_size)


def gather_dflash_candidate_window(
    req_to_token: torch.Tensor,
    req_pool_indices_cpu: torch.Tensor,
    committed_lens_cpu: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    """Host-gather the slots the next verify block can land on.

    The window spans [base, base + 2 * block_size): offset 0 covers an extend or
    idle predecessor that committed nothing, offset block_size the maximal
    commit, and each start needs block_size slots.

    Args:
      req_to_token: Host req-to-slot mapping, [max_num_reqs, max_context_len].
      req_pool_indices_cpu: Pool row of each request, [bs] on CPU.
      committed_lens_cpu: Host committed prefix lengths, [bs] on CPU.
      block_size: Verify block width.

    Returns:
      Slot ids spanning the window, [bs, 2 * block_size].
    """
    rows = req_pool_indices_cpu.to(torch.int64)[:, None]
    columns = committed_lens_cpu.to(torch.int64)[:, None] + torch.arange(
        2 * block_size, dtype=torch.int64
    )
    return req_to_token[rows, columns]
