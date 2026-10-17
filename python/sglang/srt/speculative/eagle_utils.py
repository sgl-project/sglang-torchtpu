from __future__ import annotations

import logging
import math
from contextlib import contextmanager
from functools import partial
from importlib import import_module
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Tuple

import torch

from sglang.kernels.ops.sampling import argmax as sampling_argmax
from sglang.kernels.ops.sampling import softmax as sampling_softmax
from sglang.kernels.ops.speculative.spec_tree import (
    TreeMaskMode,
    build_tree_kernel_efficient_func,
)
from sglang.kernels.ops.speculative.spec_tree import (
    verify_tree_greedy_func as _verify_tree_greedy_func,
)
from sglang.kernels.ops.speculative.verify_sampling import (
    chain_speculative_sampling_triton,
    tree_speculative_sampling_target_only,
)
from sglang.srt.compilation.compiled_op import compiled_op
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dsv4.dsv4_common_hooks import (
    maybe_build_dsv4_verify_bundle,
)
from sglang.srt.layers.sampling_renorm import top_k_renorm_prob, top_p_renorm_prob
from sglang.srt.mem_cache.allocation import alloc_for_spec_decode
from sglang.srt.mem_cache.allocation_sizing import (
    get_alloc_reserve_per_decode,
    page_aligned_decode_alloc_lens,
)
from sglang.srt.runtime_context import get_spec
from sglang.srt.speculative.sharded_verify import (
    VocabShard,
    gather_full_logits,
    key_splits,
    reduce_sharded_token_keys,
    sampling_allows_vocab_shards,
    sharded_target_tokens,
    spec_allows_vocab_shards,
)
from sglang.srt.speculative.spec_utils import fill_bonus_tokens_func
from sglang.srt.utils import (
    is_cpu,
    is_cuda,
    is_hip,
    is_tpu,
    is_xpu,
)
from sglang.srt.utils.async_probe import maybe_detect_nan, maybe_detect_oob

if TYPE_CHECKING:
    from sglang.srt.constrained.base_grammar_backend import GrammarMask
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
    from sglang.srt.sampling.watermarking.core import WatermarkState
    from sglang.srt.speculative.eagle_info import EagleVerifyInput

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_xpu = is_xpu()
_is_tpu = is_tpu()
_is_cpu = is_cpu()
_COMPACT_VERIFY_SAMPLING = envs.SGLANG_OPT_SPEC_COMPACT_VERIFY_SAMPLING.get()
_PACKED_VERIFY_BCAST = envs.SGLANG_OPT_SPEC_PACKED_VERIFY_BCAST.get()

# The binding defaults probe this explicit capability once instead of relying on
# exception handling in the hot path.  Runtime itself remains independent of the
# optional binding contract.
LOCAL_KEYS_SUPPORTED = True
LocalKeysFn = Callable[[Any], Optional[torch.Tensor]]
_provider_spec = import_module("sglang.kernels.plugin_kernels.nvidia.spec")
_ShardedLogitsView = getattr(_provider_spec, "ShardedLogitsView", None)
_VocabShardView = getattr(_provider_spec, "VocabShardView", None)

if _is_tpu:
    from sglang_tpu.eagle_utils_tpu import (
        build_topk1_verify_tree_tpu,
        prepare_device_accept_tpu,
        prepare_verify_cache_locs_tpu,
        top_k_renorm_prob_tpu,
        top_p_renorm_prob_tpu,
    )

logger = logging.getLogger(__name__)


def _fused_accept_enabled() -> bool:
    return envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get()


def per_step_draft_out_cache_loc(
    out_cache_loc: torch.Tensor,
    batch_size: int,
    topk: int,
    num_steps: int,
) -> torch.Tensor:
    """Per-step slice of the multi-step EAGLE draft out_cache_loc buffer.

    Single source of truth for the layout shared by EagleWorkerV2.draft_forward
    (per-step write target) and DeepseekV4AttnBackend (per-step compression
    write target baked into metadata).
    """
    expected = batch_size * topk * num_steps
    assert out_cache_loc.shape[0] == expected, (
        f"out_cache_loc.shape[0]={out_cache_loc.shape[0]} != "
        f"batch_size * topk * num_steps = {batch_size}*{topk}*{num_steps}={expected}"
    )
    # Contiguous so each step's row is a dense loc: the KV write and metadata
    # kernels read locs by flat offset, ignoring strides.
    return (
        out_cache_loc.view(batch_size, topk, num_steps)
        .permute(2, 0, 1)
        .reshape(num_steps, -1)
        .contiguous()
    )


@contextmanager
def draft_step_writes(
    forward_batch, step: int, *, topk: int, num_steps: int, enabled: bool
):
    """Bind draft step ``step``'s slice of the batch's write ids, as
    `EagleWorkerV2.draft_forward` slices them, and its columns of the
    iteration's write window, while a per-step backend derives its write
    targets (the window ids included) from the batch. A no-op unless
    ``enabled`` (the step's backend writes a window sub-pool)."""
    loc, cols = forward_batch.out_cache_loc, forward_batch.iteration_cols
    if loc is None or not enabled:
        yield
        return
    if cols is None:
        # The draft's own window, each row laid out (topk, num_steps).
        step_cols = slice(step, None, num_steps)
    else:
        # A chain draft writes the leading columns of the verify window.
        assert topk == 1 and isinstance(cols, slice) and cols.step is None
        step_cols = slice(cols.start + step, cols.start + step + 1)
    forward_batch.out_cache_loc = per_step_draft_out_cache_loc(
        loc, forward_batch.batch_size, topk, num_steps
    )[step]
    forward_batch.iteration_cols = step_cols
    try:
        yield
    finally:
        forward_batch.out_cache_loc, forward_batch.iteration_cols = loc, cols


def _eagle_prefill_tail_tokens(
    batch: ScheduleBatch, next_token_ids: torch.Tensor
) -> torch.Tensor:
    """Per-seq tail token for EAGLE prefill rotation; uses next prompt token for
    non-final chunks (chunked-prefill chain consistency, see PR #26329)."""
    tail_tokens = next_token_ids.to(batch.input_ids.dtype)
    next_prompt_token = batch.chunked_req_next_prompt_token
    if next_prompt_token is not None:
        for i, r in enumerate(batch.reqs):
            if r is batch.chunked_req:
                tail_tokens = tail_tokens.clone()
                # Keep the scalar as a kernel argument. Assigning a Python scalar
                # through scalar indexing issues a pageable H2D copy and
                # synchronizes the current CUDA stream before draft extend.
                tail_tokens[i : i + 1].fill_(next_prompt_token)
                break
    return tail_tokens


def organize_draft_results(
    score_list: List[torch.Tensor],
    token_list: List[torch.Tensor],
    parents_list: List[torch.Tensor],
    num_draft_token: int,
):
    # b, n, topk; n = 1 + (num_steps-1) * topk
    score_list = torch.cat(score_list, dim=1).flatten(1)
    # b, (topk + (num_steps-1) * topk)
    ss_token_list = torch.cat(token_list, dim=1)
    top_scores = torch.topk(score_list, num_draft_token - 1, dim=-1)
    top_scores_index = top_scores.indices
    top_scores_index = torch.sort(top_scores_index).values
    maybe_detect_oob(
        top_scores_index,
        0,
        ss_token_list.shape[1],
        "organize_draft_results: top_scores_index OOB for gather on ss_token_list",
    )
    draft_tokens = torch.gather(ss_token_list, index=top_scores_index, dim=1)

    if len(parents_list) > 1:
        parent_list = torch.cat(parents_list[:-1], dim=1)
    else:
        batch_size = parents_list[0].shape[0]
        parent_list = torch.empty(
            batch_size, 0, dtype=torch.long, device=parents_list[0].device
        )

    return parent_list, top_scores_index, draft_tokens


def default_tree_mask_mode() -> TreeMaskMode:
    # The CPU verify attention kernel (intel_amx) consumes the qlen x qlen
    # QLEN_ONLY tree mask directly; FULL_MASK is for the GPU kernels.
    return TreeMaskMode.QLEN_ONLY if _is_cpu else TreeMaskMode.FULL_MASK


def _build_tree_kernel_efficient_torch(
    topk: int,
    tree_mask_mode: TreeMaskMode,
    num_verify_tokens: int,
    bs: int,
    device: torch.device,
    seq_lens: torch.Tensor,
    positions: torch.Tensor,
    retrieve_index: torch.Tensor,
    retrieve_next_token: torch.Tensor,
):
    """TPU-specific tree construction for EAGLE (topk=1 only)."""
    assert topk == 1, (
        f"TPU EAGLE tree construction currently supports topk=1, got {topk=}."
    )
    assert tree_mask_mode == TreeMaskMode.FULL_MASK
    token_offsets = torch.arange(num_verify_tokens, device=device, dtype=torch.long)
    positions.copy_((seq_lens[:, None] + token_offsets[None, :]).flatten())
    retrieve_index.copy_(
        torch.arange(bs * num_verify_tokens, device=device, dtype=torch.long).view(
            bs, num_verify_tokens
        )
    )
    if num_verify_tokens > 1:
        retrieve_next_token[:, :-1] = torch.arange(
            1, num_verify_tokens, device=device, dtype=torch.long
        )


def build_tree_kernel_efficient(
    bonus_tokens: torch.Tensor,
    parent_list: List[torch.Tensor],
    top_scores_index: torch.Tensor,
    draft_tokens: torch.Tensor,
    seq_lens: torch.Tensor,
    seq_lens_sum: int,
    topk: int,
    spec_steps: int,
    num_verify_tokens: int,
    tree_mask_mode: TreeMaskMode = TreeMaskMode.FULL_MASK,
    tree_mask_buf: Optional[torch.Tensor] = None,
    fill_prefix_mask: bool = True,
):
    if (
        _is_tpu
        and topk == 1
        and tree_mask_mode == TreeMaskMode.FULL_MASK
        and tree_mask_buf is None
    ):
        return build_topk1_verify_tree_tpu(
            bonus_tokens=bonus_tokens, draft_tokens=draft_tokens, seq_lens=seq_lens
        )

    draft_tokens = torch.cat((bonus_tokens.unsqueeze(1), draft_tokens), dim=1).flatten()

    # seq_lens_sum == sum(seq_lens); seq_lens: sequence length without draft tokens
    bs = seq_lens.numel()
    device = seq_lens.device
    # e.g. for bs=1, tree_mask: num_draft_token, seq_lens_sum + num_draft_token (flattened)
    # where each row indicates the attending pattern of each draft token
    # if use_partial_packed_tree_mask is True, tree_mask: num_draft_token (flattened, packed)
    if tree_mask_buf is not None:
        tree_mask = tree_mask_buf
        if tree_mask_mode == TreeMaskMode.QLEN_ONLY:
            tree_mask.fill_(True)
        elif tree_mask_mode == TreeMaskMode.QLEN_ONLY_BITPACKING:
            tree_mask.fill_(0)
        elif tree_mask_mode == TreeMaskMode.FULL_MASK:
            # Only the [0, seq_len) prefix columns depend on this fill; the
            # kernel below writes every tree cell itself. Skip the (up to
            # 100s of MB) per-step memset when nothing reads the mask.
            if fill_prefix_mask:
                tree_mask.fill_(True)
        else:
            raise NotImplementedError(f"Invalid tree mask: {tree_mask_mode=}")
    elif tree_mask_mode == TreeMaskMode.QLEN_ONLY:
        tree_mask = torch.full(
            (num_verify_tokens * bs * num_verify_tokens,),
            True,
            dtype=torch.bool,
            device=device,
        )
    elif tree_mask_mode == TreeMaskMode.QLEN_ONLY_BITPACKING:
        packed_dtypes = [torch.uint8, torch.uint16, torch.uint32]
        packed_dtype_idx = int(math.ceil(math.log2((num_verify_tokens + 7) // 8)))
        tree_mask = torch.zeros(
            (num_verify_tokens * bs,),
            dtype=packed_dtypes[packed_dtype_idx],
            device=device,
        )
    elif tree_mask_mode == TreeMaskMode.FULL_MASK and _is_tpu:
        # TPU causal attention does not use the dense mask.
        tree_mask = torch.empty((0,), dtype=torch.bool, device=device)
    elif tree_mask_mode == TreeMaskMode.FULL_MASK:
        mask_shape = (
            seq_lens_sum * num_verify_tokens
            + num_verify_tokens * num_verify_tokens * bs,
        )
        # Same reasoning as the preallocated branch above.
        tree_mask = (
            torch.full(mask_shape, True, dtype=torch.bool, device=device)
            if fill_prefix_mask
            else torch.empty(mask_shape, dtype=torch.bool, device=device)
        )
    else:
        raise NotImplementedError(f"Invalid tree mask: {tree_mask_mode=}")

    # TODO: make them torch.empty and fuse them into `sgl_build_tree_kernel`
    retrieve_buf = torch.full(
        (3, bs, num_verify_tokens), -1, device=device, dtype=torch.long
    )
    retrieve_index, retrieve_next_token, retrieve_next_sibling = retrieve_buf
    # position: where each token belongs to
    # e.g. if depth of each draft token is [0, 1, 1, 2] and the prompt length is 7
    # then, positions = [7, 8, 8, 9]
    positions = torch.empty((bs * num_verify_tokens,), device=device, dtype=torch.long)

    if _is_tpu:
        _build_tree_kernel_efficient_torch(
            topk,
            tree_mask_mode,
            num_verify_tokens,
            bs,
            device,
            seq_lens,
            positions,
            retrieve_index,
            retrieve_next_token,
        )
    else:
        build_tree_kernel_efficient_func(
            parent_list,
            top_scores_index,
            seq_lens,
            tree_mask,
            positions,
            retrieve_index,
            retrieve_next_token,
            retrieve_next_sibling,
            topk,
            spec_steps,
            num_verify_tokens,
            tree_mask_mode,
        )
    return (
        tree_mask,
        positions,
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        draft_tokens,
    )


def _verify_tree_greedy_torch_inplace(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    retrieve_index: torch.Tensor,
    target_predict: torch.Tensor,
    topk: int,
):
    """TPU-specific greedy tree verification for EAGLE (topk=1 only)."""
    assert topk == 1, (
        f"TPU EAGLE greedy verification currently supports topk=1, got {topk=}."
    )

    bs, num_verify_tokens = candidates.shape
    predicts[: bs * num_verify_tokens] = target_predict.flatten().to(predicts.dtype)

    if num_verify_tokens > 1:
        matches = target_predict[:, :-1] == candidates[:, 1:]
    else:
        matches = torch.empty((bs, 0), dtype=torch.bool, device=candidates.device)

    # Vectorized accept-length computation (no Python loop, no .item()).
    # Step 1: find first mismatch per row.
    all_match = matches.all(dim=1)  # (bs,)
    # argmax on int32 of ~matches finds the first True (= first mismatch).
    # If all match, argmax returns 0 but all_match guards that case.
    first_mismatch = (~matches).to(torch.int32).argmax(dim=1)  # (bs,)
    num_correct = torch.where(all_match, num_verify_tokens - 1, first_mismatch)  # (bs,)
    accept_len = num_correct + 1  # (bs,)

    # Step 2: clamp at first invalid (-1) retrieve_index entry.
    # retrieve_index: (bs, num_verify_tokens).  Build a mask of valid
    # positions (not -1) and find the first invalid one per row.
    ri_valid = retrieve_index != -1  # (bs, num_verify_tokens)
    # For each row, check if any position up to accept_len is invalid.
    col_idx = torch.arange(
        num_verify_tokens, device=candidates.device, dtype=torch.long
    )  # (num_verify_tokens,)
    within_accept = col_idx.unsqueeze(0) < accept_len.unsqueeze(1)  # (bs, N)
    invalid_within = within_accept & ~ri_valid  # (bs, N)
    has_invalid = invalid_within.any(dim=1)  # (bs,)
    first_invalid = invalid_within.to(torch.int32).argmax(dim=1)  # (bs,)
    accept_len = torch.where(has_invalid, first_invalid, accept_len)  # (bs,)
    num_correct = accept_len - 1  # (bs,)

    # Step 3: build accept_index and accept_token_num.
    # Copy retrieve_index values where col < accept_len.
    copy_mask = col_idx.unsqueeze(0) < accept_len.unsqueeze(1)  # (bs, N)
    accept_index[:bs] = torch.where(
        copy_mask,
        retrieve_index.to(accept_index.dtype),
        torch.tensor(-1, dtype=accept_index.dtype, device=candidates.device),
    )
    accept_token_num[:bs] = num_correct.to(accept_token_num.dtype)


def _make_verify_tree_greedy_args(context):
    # Imported on first call so this module loads without sglang_tpu installed.
    from sglang_tpu.spec_op_warmup import make_verify_tree_greedy_args

    return make_verify_tree_greedy_args(context)


def _make_verify_bookkeeping_args(context):
    from sglang_tpu.spec_op_warmup import make_verify_bookkeeping_args

    return make_verify_bookkeeping_args(context)


@compiled_op(warmup=_make_verify_tree_greedy_args)
def _verify_tree_greedy_torch(
    next_token_logits: torch.Tensor,
    candidates: torch.Tensor,
    retrieve_index: torch.Tensor,
):
    bs, num_verify_tokens = candidates.shape
    target_predict = torch.argmax(next_token_logits, dim=-1).reshape(
        bs, num_verify_tokens
    )
    predicts = target_predict.flatten().to(torch.int32)
    if num_verify_tokens > 1:
        matches = target_predict[:, :-1] == candidates[:, 1:]
        all_match = matches.all(dim=1)
        first_mismatch = (~matches).to(torch.int32).argmax(dim=1)
        num_correct = torch.where(all_match, num_verify_tokens - 1, first_mismatch)
    else:
        num_correct = torch.zeros((bs,), dtype=torch.long, device=candidates.device)
    accept_len = num_correct + 1
    columns = torch.arange(num_verify_tokens, device=candidates.device)
    invalid = (columns.unsqueeze(0) < accept_len.unsqueeze(1)) & (retrieve_index == -1)
    has_invalid = invalid.any(dim=1)
    first_invalid = invalid.to(torch.int32).argmax(dim=1)
    accept_len = torch.where(has_invalid, first_invalid, accept_len)
    accept_index = torch.where(
        columns.unsqueeze(0) < accept_len.unsqueeze(1),
        retrieve_index.to(torch.int32),
        -1,
    )
    return predicts, accept_index, accept_len.to(torch.int32)


def verify_tree_greedy_func(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    retrieve_index: torch.Tensor,
    retrieve_next_token: torch.Tensor,
    retrieve_next_sibling: torch.Tensor,
    target_predict: Optional[torch.Tensor],
    next_token_logits: Optional[torch.Tensor] = None,
):
    """TPU argmaxes and verifies in one compiled op; other platforms dispatch
    through the kernel-side wrapper."""
    if _is_tpu:
        assert next_token_logits is not None
        out_predicts, out_accept_index, out_accept_token_num = (
            _verify_tree_greedy_torch(next_token_logits, candidates, retrieve_index)
        )
        bs, num_verify_tokens = candidates.shape
        predicts[: bs * num_verify_tokens] = out_predicts.to(predicts.dtype)
        accept_index[:bs] = out_accept_index.to(accept_index.dtype)
        accept_token_num[:bs] = (out_accept_token_num - 1).to(accept_token_num.dtype)
        return predicts, accept_index, accept_token_num
    return _verify_tree_greedy_func(
        predicts=predicts,
        accept_index=accept_index,
        accept_token_num=accept_token_num,
        candidates=candidates,
        retrieve_index=retrieve_index,
        retrieve_next_token=retrieve_next_token,
        retrieve_next_sibling=retrieve_next_sibling,
        target_predict=target_predict,
    )


@compiled_op(warmup=_make_verify_bookkeeping_args)
def fused_verify_bookkeeping(
    seq_lens: torch.Tensor,
    accept_lens: torch.Tensor,
    predict: torch.Tensor,
    accept_index: torch.Tensor,
):
    """Compute updated sequence lengths and bonus tokens in one dispatch."""
    new_seq_lens = seq_lens + accept_lens
    accept_tokens = predict[accept_index]
    bs = accept_lens.shape[0]
    accept_width = accept_index.shape[1]
    idx = accept_width * torch.arange(bs, device=accept_lens.device) + accept_lens - 1
    bonus_tokens = accept_tokens.reshape(-1)[idx].to(torch.int64)
    return new_seq_lens, bonus_tokens


def verify_bookkeeping_func(seq_lens, accept_lens, predict, accept_index):
    if seq_lens.numel() == 0:
        return seq_lens + accept_lens, torch.empty(
            (0,), device=seq_lens.device, dtype=torch.int64
        )
    if _is_tpu:
        return fused_verify_bookkeeping(seq_lens, accept_lens, predict, accept_index)
    new_seq_lens = seq_lens + accept_lens
    accept_tokens = predict[accept_index]
    bonus_tokens = torch.empty_like(accept_lens, dtype=torch.int32)
    fill_bonus_tokens_func(
        accept_tokens, accept_lens, bonus_tokens, accept_index.shape[1]
    )
    return new_seq_lens, bonus_tokens


def get_draft_input_from_target_hidden_dim(model_runner: ModelRunner) -> int:
    """Width of the target hidden states fed into the draft model.

    This is the single source of truth and is derived entirely from config: for
    EAGLE3 aux mode the draft consumes `num_aux` concatenated target layers
    (each `target_hidden_size` wide); every other arch consumes the per-layer
    `spec_hidden_size`.

    Do NOT read this off a draft projection's `in_features` (e.g. an `fc`
    layer): that width is arch-specific.

    Note: read entirely from the *draft* `model_runner`'s config. The non-aux
    branch assumes the draft's `spec_hidden_size` equals the target hidden width
    fed to the draft (true for standard EAGLE, where the draft mirrors the
    target hidden size); aux mode reads the explicit `target_hidden_size`.
    """
    model_config = model_runner.model_config
    hf_config = model_config.hf_config
    eagle_config = getattr(hf_config, "eagle_config", None) or {}
    get_eagle_config = (
        eagle_config.get
        if isinstance(eagle_config, dict)
        else lambda key, default=None: getattr(eagle_config, key, default)
    )
    use_aux = get_eagle_config("use_aux_hidden_state", True)
    spec_algorithm = model_runner.spec_algorithm

    if not (spec_algorithm is not None and spec_algorithm.is_eagle3() and use_aux):
        return model_config.spec_hidden_size

    target_hidden = getattr(hf_config, "target_hidden_size", None)
    if target_hidden is None:
        target_hidden = model_config.hidden_size
    num_aux = getattr(hf_config, "num_aux_hidden_states", None)
    if num_aux is None:
        layer_ids = get_eagle_config("eagle_aux_hidden_state_layer_ids", None)
        if layer_ids is None:
            layer_ids = getattr(hf_config, "eagle_aux_hidden_state_layer_ids", None)
        num_aux = len(layer_ids) if layer_ids else 3
    return target_hidden * num_aux


def get_draft_recurrent_hidden_state_spec_from_config(
    model_config, spec_algorithm
) -> tuple[Optional[int], Optional[torch.dtype]]:
    """Return hidden_states width/dtype carried between draft decode steps.

    Config-only so callers without a draft runner can reach it: prefill-side PP
    builds the draft on the last stage alone, but the PD metadata wire schema it
    feeds has to come out identical on every rank.
    """
    if spec_algorithm.is_standalone():
        return None, None
    return model_config.spec_hidden_size, model_config.dtype


def get_draft_recurrent_hidden_state_spec(
    model_runner: ModelRunner,
) -> tuple[Optional[int], Optional[torch.dtype]]:
    """Return hidden_states width/dtype carried between draft decode steps."""
    return get_draft_recurrent_hidden_state_spec_from_config(
        model_runner.model_config, model_runner.spec_algorithm
    )


_PREPARE_FOR_VERIFY_DEPS = None


def eagle_prepare_for_verify(
    verify_input: EagleVerifyInput,
    req_to_token_pool: ReqToTokenPool,
    batch: ScheduleBatch,
    target_worker: TpModelWorker,
):
    # Imports must stay lazy (import-cycle safety) but only need to resolve
    # once, not on every decode cycle of this hot path.
    global _PREPARE_FOR_VERIFY_DEPS
    if _PREPARE_FOR_VERIFY_DEPS is None:
        from sglang.kernels.ops.speculative.cache_locs import (
            assign_extend_cache_locs_uniform_func,
        )
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_mode import (
            CaptureHiddenMode,
            ForwardMode,
        )
        from sglang.srt.speculative.spec_utils import prepare_mamba_track_for_verify

        _PREPARE_FOR_VERIFY_DEPS = (
            assign_extend_cache_locs_uniform_func,
            CaptureHiddenMode,
            ForwardBatch,
            ForwardMode,
            prepare_mamba_track_for_verify,
        )
    (
        assign_extend_cache_locs_uniform_func,
        CaptureHiddenMode,
        ForwardBatch,
        ForwardMode,
        prepare_mamba_track_for_verify,
    ) = _PREPARE_FOR_VERIFY_DEPS

    if not batch.forward_mode.is_idle():
        # Assign cache locations
        bs = len(batch.req_pool_indices)
        batch.input_ids = verify_input.draft_token
        maybe_detect_oob(
            batch.input_ids,
            0,
            batch.model_config.vocab_size,
            "v2 prepare_for_verify input_ids",
        )
        device = batch.device
        if _is_tpu:
            batch.out_cache_loc = prepare_verify_cache_locs_tpu(
                verify_input, req_to_token_pool, batch
            )
        elif verify_input.prepared_out_cache_loc is not None:
            batch.out_cache_loc = verify_input.prepared_out_cache_loc
        else:
            # Uniform variant: end offsets (= start + draft_token_num) are computed
            # inside the kernel, keeping the eager `seq_lens + N` add off the host
            # critical path (bs=1 MTP inter-phase seam).
            batch.out_cache_loc = assign_extend_cache_locs_uniform_func(
                req_pool_indices=batch.req_pool_indices,
                req_to_token=req_to_token_pool.req_to_token,
                start_offset=batch.seq_lens,
                batch_size=bs,
                draft_token_num=verify_input.draft_token_num,
                device=device,
            )
        if batch.hisparse_coordinator is not None:
            batch.hisparse_coordinator.prepare_spec_verify(batch)

        batch.out_cache_loc_dsv4 = maybe_build_dsv4_verify_bundle(
            batch, verify_input.draft_token_num
        )

        prepare_mamba_track_for_verify(batch)

        # TBO's split_spec_info reads these; no-verify-sync leaves both None.
        verify_input.seq_lens_cpu = batch.seq_lens_cpu
        verify_input.seq_lens_sum = (
            int(batch.seq_lens_cpu.sum()) if batch.seq_lens_cpu is not None else None
        )

    # Get a forward batch
    batch.forward_mode = (
        ForwardMode.IDLE if batch.forward_mode.is_idle() else ForwardMode.TARGET_VERIFY
    )
    capture_mode = (
        CaptureHiddenMode.NULL
        if target_worker.model_runner.spec_algorithm.is_standalone()
        else CaptureHiddenMode.FULL
    )
    verify_forward_batch = ForwardBatch.init_new(
        batch,
        target_worker.model_runner,
        capture_hidden_mode=capture_mode,
        return_hidden_states_before_norm=False,
        spec_mrope_positions=verify_input.prepared_mrope_positions,
        iteration_ids=verify_input.iteration_ids,
    )

    # Run attention backend plan and cuda graph preparation
    can_run_cuda_graph = bool(
        target_worker.model_runner.decode_cuda_graph_runner
        and target_worker.model_runner.decode_cuda_graph_runner.can_run_graph(
            verify_forward_batch
        )
    )
    if can_run_cuda_graph:
        target_worker.model_runner.decode_cuda_graph_runner.load_batch(
            verify_forward_batch
        )
        verify_forward_batch.mark_forward_metadata_ready()
    # Non-cuda-graph: defer init to forward_extend, which runs after
    # `_forward_raw -> prepare_mlp_sync_batch` pads the batch. Initing
    # here would use pre-pad shapes and trip DSv4 indexer shape match.

    return verify_forward_batch, can_run_cuda_graph


def _seeded_verify_coins(
    *,
    sampling_seed: torch.Tensor,
    seq_lens: torch.Tensor,
    draft_token_num: int,
    device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Derive deterministic verify-side coins from per-request sampling seeds.

    Mirrors the main seeded-sampling path: murmur_hash32(seed, seq_lens,
    column) mapped to [0, 1). Columns [0, draft_token_num) drive the
    per-draft rejection coins; column draft_token_num drives the final
    fallback-sampling coin.

    Draft proposal draws use a separate domain-separated seeded stream in
    ``fast_sample``. Keeping the streams separate preserves the independence
    required by rejection sampling.
    """
    from sglang.kernels.ops.sampling.murmur_hash import murmur_hash32

    cols = torch.arange(draft_token_num + 1, device=device, dtype=torch.int64)
    hashed = murmur_hash32(
        sampling_seed.to(torch.uint64), seq_lens.to(torch.uint64), cols
    )
    uniforms = hashed.to(torch.float64) / torch.iinfo(torch.uint32).max
    # The float32 cast rounds the top 129 uint32 hashes to exactly 1.0, but
    # the sampling kernels expect half-open [0, 1) coins: a 1.0 coin walks
    # past the last CDF bucket and can return a zero-probability token.
    # Clamp to the largest float32 below one; every other coin value is
    # untouched, so previously verified bitwise baselines stay intact.
    max_coin = 1.0 - 2**-24
    coins = (
        uniforms[:, :draft_token_num].to(torch.float32).clamp_(max=max_coin)
    ).contiguous()
    coins_for_final_sampling = (
        uniforms[:, draft_token_num].to(torch.float32).clamp_(max=max_coin)
    ).contiguous()
    return coins, coins_for_final_sampling


def _verify_coins(
    *,
    sampling_info: SamplingBatchInfo,
    seq_lens: torch.Tensor,
    draft_token_num: int,
    candidates: torch.Tensor,
    device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rejection and final-sampling coins for verify: deterministic seeded
    coins when sampling_seed is set (see _seeded_verify_coins), torch.rand
    otherwise.
    """
    if sampling_info.sampling_seed is not None:
        return _seeded_verify_coins(
            sampling_seed=sampling_info.sampling_seed,
            seq_lens=seq_lens,
            draft_token_num=draft_token_num,
            device=device,
        )
    # coins for rejection sampling
    coins = torch.rand_like(candidates, dtype=torch.float32, device=device)
    # coins for final sampling
    coins_for_final_sampling = torch.rand(
        (candidates.shape[0],), dtype=torch.float32, device=device
    )
    return coins, coins_for_final_sampling


def _verify_uses_greedy(
    *,
    is_all_greedy: bool,
    is_cpu: bool,
    is_hip: bool,
    is_xpu: bool,
    use_rejection_sampling: bool,
) -> bool:
    """Whether EAGLE verify must commit argmax instead of taking the sampling path.

    HIP has no CUDA/MUSA sampling-verify kernels, so it used to be listed here
    unconditionally. Rejection sampling routes it through the pure-Triton chain
    sampler instead, so only a HIP run without that still has to go greedy. Every
    other platform reduces to the original predicate.
    """
    return is_all_greedy or is_cpu or is_xpu or (is_hip and not use_rejection_sampling)


def _can_use_sparse_uno_tree_target_sampling(
    max_top_k: Optional[int],
    sampling_info: SamplingBatchInfo,
) -> bool:
    if max_top_k is None:
        return False

    from sglang.srt.speculative.uno_utils import _SPARSE_TOP_K_LIMIT

    return bool(
        _is_cuda
        and max_top_k <= _SPARSE_TOP_K_LIMIT
        and sampling_info.sampling_seed is None
        and not sampling_info.need_min_p_sampling
        and not get_spec().speculative_use_rejection_sampling
    )


def _apply_joint_top_k_top_p(
    probs: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    draft_token_num: int,
    top_k_renorm_prob,
    top_p_renorm_prob,
) -> torch.Tensor:
    """Apply top-p to the original distribution before top-k renormalization."""
    if sampling_info.need_top_p_sampling:
        probs = top_p_renorm_prob(
            probs,
            torch.repeat_interleave(sampling_info.top_ps, draft_token_num, dim=0),
        )
        maybe_detect_nan(probs, "verify: target_probs after top_p_renorm")
    if sampling_info.need_top_k_sampling:
        probs = top_k_renorm_prob(
            probs,
            torch.repeat_interleave(sampling_info.top_ks, draft_token_num, dim=0),
        )
        maybe_detect_nan(probs, "verify: target_probs after top_k_renorm")
    return probs


def compact_verify_max_top_k(batch: ScheduleBatch) -> Optional[int]:
    """The support for eagle_sample's compact top-k branch under
    SGLANG_OPT_SPEC_COMPACT_VERIFY_SAMPLING, or None for the dense branch: every
    request must sample with a finite top-k within the compact limit."""
    if not _COMPACT_VERIFY_SAMPLING or batch.forward_mode.is_idle():
        return None
    from sglang.srt.speculative.uno_utils import _SPARSE_TOP_K_LIMIT

    top_ks = [req.sampling_params.top_k for req in batch.reqs]
    if not top_ks or any(k <= 1 or k > _SPARSE_TOP_K_LIMIT for k in top_ks):
        return None
    return max(top_ks)


def _local_key_view(
    *,
    logits: torch.Tensor,
    vocab_shard: VocabShard,
    temperatures: Optional[torch.Tensor],
    seeds: Optional[torch.Tensor],
    splits: int,
) -> Any:
    """Build the canonical provider view when binding is installed.

    Runtime-only trees deliberately do not define or import provider contracts.
    A structural fallback keeps local runtime tests useful without creating an
    ordering dependency between the two PRs.
    """
    shard = (
        _VocabShardView(
            start=vocab_shard.start,
            valid=vocab_shard.valid,
            vocab_size=vocab_shard.vocab_size,
        )
        if _VocabShardView is not None
        else SimpleNamespace(
            start=vocab_shard.start,
            valid=vocab_shard.valid,
            vocab_size=vocab_shard.vocab_size,
        )
    )
    fields = dict(
        values=logits,
        shard=shard,
        temperatures=temperatures,
        seeds=seeds,
        splits=splits,
    )
    return (
        _ShardedLogitsView(**fields)
        if _ShardedLogitsView is not None
        else SimpleNamespace(**fields)
    )


def _sharded_tokens(
    logits: torch.Tensor,
    vocab_shard: VocabShard,
    *,
    local_keys: Optional[LocalKeysFn],
    temperatures: Optional[torch.Tensor] = None,
    seeds: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Use a local key policy while keeping every cross-rank step in runtime."""
    from sglang.srt.runtime_context import get_parallel

    tp_group = get_parallel().tp_group
    if local_keys is None:
        # Runtime's built-in key path is greedy-only.  A temperature policy must
        # come through ``local_keys`` and may decline before stock sampling draws.
        if temperatures is not None:
            return None
        return sharded_target_tokens(logits, vocab_shard, tp_group)

    # Runtime selects a rank-uniform collective shape.  The final TP rank may
    # have a shorter valid vocabulary tail, while its padded local logits width
    # remains identical to every other rank.
    splits = key_splits(logits.shape[-1])
    keys = local_keys(
        _local_key_view(
            logits=logits,
            vocab_shard=vocab_shard,
            temperatures=temperatures,
            seeds=seeds,
            splits=splits,
        )
    )
    if keys is None:
        return None
    if not isinstance(keys, torch.Tensor):
        raise TypeError("local keys must be a torch.Tensor or None")
    expected_shape = (logits.shape[0],) if splits == 1 else (logits.shape[0], splits)
    if tuple(keys.shape) != expected_shape:
        raise ValueError(
            f"local keys have shape {tuple(keys.shape)}, expected {expected_shape}"
        )
    if keys.device != logits.device:
        raise ValueError(
            f"local keys are on {keys.device}, expected logits device {logits.device}"
        )
    return reduce_sharded_token_keys(keys, tp_group, splits=splits)


def _sharded_sampling_applies(
    *,
    verify_input: EagleVerifyInput,
    batch: ScheduleBatch,
    grammar_mask: Optional[GrammarMask],
    watermark: bool,
    has_local_keys: bool = False,
) -> bool:
    """Whether this verify can consume vocabulary-sharded logits directly.

    Greedy rows are bitwise-preserving and dispatch automatically. Temperature-only
    rows require a local key policy; a policy that declines returns to the stock
    gathered path before sampling. Anything that reads or edits full logits also
    stays on the stock gathered path.
    """
    return (
        _is_cuda
        and verify_input.tree_topk == 1
        and grammar_mask is None
        and not watermark
        and sampling_allows_vocab_shards(
            batch.sampling_info,
            return_logprob=batch.return_logprob,
            has_local_keys=has_local_keys,
        )
        and spec_allows_vocab_shards(get_spec())
    )


def adjust_verify_logits(
    *,
    next_token_logits: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    draft_token_num: int,
) -> None:
    """Apply accumulated penalties and logit_bias to verify logits in place.

    A relaxed version of penalties for speculative decoding: each request's
    row is repeated over its ``draft_token_num`` verify rows. Rows past
    ``len(sampling_info) * draft_token_num`` (padding) are left untouched.
    The rows span the full vocabulary; vocab-sharded verify admits none of
    these terms (``sampling_allows_vocab_shards``).
    """
    from sglang.srt.sampling.penaltylib.repetition_penalty import (
        apply_scaling_penalties,
    )

    if sampling_info.acc_additive_penalties is not None:
        additive_penalties = torch.repeat_interleave(
            sampling_info.acc_additive_penalties,
            draft_token_num,
            dim=0,
        )
        next_token_logits[: additive_penalties.shape[0]].add_(additive_penalties)
    if sampling_info.acc_scaling_penalties is not None:
        scaling_penalties = torch.repeat_interleave(
            sampling_info.acc_scaling_penalties,
            draft_token_num,
            dim=0,
        )
        apply_scaling_penalties(
            next_token_logits[: scaling_penalties.shape[0]],
            scaling_penalties,
        )
    if sampling_info.logit_bias is not None:
        logit_bias = torch.repeat_interleave(
            sampling_info.logit_bias, draft_token_num, dim=0
        )
        next_token_logits[: logit_bias.shape[0]].add_(logit_bias)


def eagle_sample(
    verify_input: EagleVerifyInput,
    batch: ScheduleBatch,
    logits_output: LogitsProcessorOutput,
    grammar_mask: Optional[GrammarMask] = None,
    uno_target_max_top_k: Optional[int] = None,
    *,
    watermark_state: Optional[WatermarkState] = None,
    watermark_full_mask: bool = True,
    simulated_acc_len: Optional[torch.Tensor] = None,
    simulated_acc_len_rng: Optional[torch.Generator] = None,
    sparse_bonus_argmax: bool = False,
    local_keys: Optional[LocalKeysFn] = None,
):
    """
    Verify and find accepted tokens based on logits output and batch
    (which contains spec decoding information). simulated_acc_len: the injected
    acceptance length already drawn on the host, as a device int64 [1], so a CUDA
    graph can replay the injection. simulated_acc_len_rng: the generator to draw
    it from here otherwise (the global CPU RNG when None). sparse_bonus_argmax: an
    injected acceptance's bonus is the target argmax on the compact top-k branch
    too, as on the dense one.
    """
    from sglang.srt.layers.dp_attention import (
        is_dp_attention_enabled,
    )
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.speculative.spec_utils import (
        SIMULATE_ACC_LEN,
        SIMULATE_ACC_TOKEN_MODE,
        generate_simulated_accept_index,
        generate_simulated_accept_index_device,
    )
    from sglang.srt.utils.async_probe import sanitize_nan_logits

    device = batch.device
    is_idle = getattr(batch, "is_idle", None)
    if is_idle is None:
        is_idle = batch.forward_mode.is_idle()
    if is_idle:
        predict = torch.empty(0, dtype=torch.int32, device=device)
        num_correct_drafts = torch.empty(0, dtype=torch.int32, device=device)
        accept_index = torch.empty(0, dtype=torch.int32, device=device)
        return predict, num_correct_drafts, accept_index

    bs = len(batch.seq_lens)
    sampling_info = batch.sampling_info
    next_token_logits = logits_output.next_token_logits
    vocab_shard = logits_output.next_token_logits_vocab_shard
    if vocab_shard is not None and not _sharded_sampling_applies(
        verify_input=verify_input,
        batch=batch,
        grammar_mask=grammar_mask,
        watermark=watermark_state is not None
        and sampling_info.has_watermark_candidates,
        has_local_keys=local_keys is not None,
    ):
        next_token_logits = gather_full_logits(
            next_token_logits, vocab_shard, get_parallel().tp_group
        )
        logits_output.next_token_logits = next_token_logits
        logits_output.next_token_logits_vocab_shard = vocab_shard = None

    sanitize_nan_logits(next_token_logits, "verify: target model logits")

    adjust_verify_logits(
        next_token_logits=next_token_logits,
        sampling_info=sampling_info,
        draft_token_num=verify_input.draft_token_num,
    )

    # Apply grammar mask if provided
    if grammar_mask is not None:
        grammar_mask.apply(next_token_logits)

    watermark_context_hashes = None
    watermark_selected = None
    if watermark_state is not None and sampling_info.has_watermark_candidates:
        if batch.return_logprob:
            # compute_spec_logprobs reads logits_output after verify.
            next_token_logits = next_token_logits.clone()
        if next_token_logits.is_cuda:
            watermark_context_hashes, watermark_selected = (
                watermark_state.force_speculative_from_tree(
                    logits=next_token_logits,
                    req_pool_indices=batch.req_pool_indices,
                    draft_tokens=verify_input.draft_token,
                    custom_mask=verify_input.custom_mask,
                    positions=verify_input.positions,
                    sampling_info=sampling_info,
                    draft_token_num=verify_input.draft_token_num,
                    full_mask=watermark_full_mask,
                )
            )
        else:
            contexts, context_lengths = watermark_state.speculative_contexts(
                req_pool_indices=batch.req_pool_indices,
                draft_tokens=verify_input.draft_token,
                custom_mask=verify_input.custom_mask,
                positions=verify_input.positions,
                draft_token_num=verify_input.draft_token_num,
                full_mask=watermark_full_mask,
                context_windows=watermark_state.context_windows(sampling_info),
            )
            watermark_context_hashes, watermark_selected = (
                watermark_state.force_speculative(
                    logits=next_token_logits,
                    req_pool_indices=batch.req_pool_indices,
                    contexts=contexts,
                    context_lengths=context_lengths,
                    sampling_info=sampling_info,
                    draft_token_num=verify_input.draft_token_num,
                )
            )

    candidates = verify_input.draft_token.reshape(bs, verify_input.draft_token_num)
    predict_shape = list(next_token_logits.shape)[:-1]
    use_rejection_sampling = get_spec().speculative_use_rejection_sampling
    greedy = _verify_uses_greedy(
        is_all_greedy=sampling_info.is_all_greedy,
        is_cpu=_is_cpu,
        is_hip=_is_hip,
        is_xpu=_is_xpu,
        use_rejection_sampling=use_rejection_sampling,
    )
    sparse = not greedy and _can_use_sparse_uno_tree_target_sampling(
        uno_target_max_top_k,
        sampling_info,
    )
    sharded_predict = None
    if vocab_shard is not None:
        temperatures = None
        if not greedy:
            temperatures = torch.repeat_interleave(
                sampling_info.temperatures.view(-1),
                verify_input.draft_token_num,
                dim=0,
            )
        sharded_predict = _sharded_tokens(
            next_token_logits,
            vocab_shard,
            local_keys=local_keys,
            temperatures=temperatures,
            seeds=sampling_info.sampling_seed,
        )
        if sharded_predict is None:
            # A local policy declines before consuming RNG. Rebuild the exact stock
            # logits, publish that mutation, and let the stock sampler consume RNG
            # in its original order.
            next_token_logits = gather_full_logits(
                next_token_logits, vocab_shard, get_parallel().tp_group
            )
            logits_output.next_token_logits = next_token_logits
            logits_output.next_token_logits_vocab_shard = vocab_shard = None
    # The generic fused chain acceptance writes every verify output itself.
    chain = _chain_accept_applies(
        verify_input=verify_input,
        logits=next_token_logits,
        simulated_acc_len=simulated_acc_len,
        simulate_acc_len=SIMULATE_ACC_LEN,
        simulate_acc_token_mode=SIMULATE_ACC_TOKEN_MODE,
        watermark=watermark_state is not None
        and sampling_info.has_watermark_candidates,
    )
    fused_verify = chain and (greedy or sparse or vocab_shard is not None)
    predict, accept_index, num_correct_drafts, verify_out = _verify_outputs(
        rows=math.prod(predict_shape),
        bs=bs,
        depth=verify_input.max_tree_depth,
        device=device,
        packed=_PACKED_VERIFY_BCAST,
        init=not fused_verify,
    )

    # Sample tokens
    target_predict = None
    accept_lens = None
    if greedy:
        if not _is_tpu:
            target_predict = (
                sampling_argmax(next_token_logits)
                if sharded_predict is None
                else sharded_predict
            )
            target_predict = target_predict.reshape(bs, verify_input.draft_token_num)
        if fused_verify:
            accept_lens, accept_index = _chain_accept(
                predict=predict,
                accept_index=accept_index,
                num_correct_drafts=num_correct_drafts,
                candidates=candidates,
                verify_input=verify_input,
                target_predict=target_predict,
                bonus_target=target_predict,
                simulated_acc_len=simulated_acc_len if SIMULATE_ACC_LEN > 0 else None,
                real_draft_tokens=SIMULATE_ACC_TOKEN_MODE == "real-draft-token",
                finish=True,
            )
        else:
            predict, accept_index, num_correct_drafts = verify_tree_greedy_func(
                predicts=predict,  # mutable
                accept_index=accept_index,  # mutable
                accept_token_num=num_correct_drafts,  # mutable
                candidates=candidates,
                retrieve_index=verify_input.retrieve_index,
                retrieve_next_token=verify_input.retrieve_next_token,
                retrieve_next_sibling=verify_input.retrieve_next_sibling,
                target_predict=target_predict,
                next_token_logits=next_token_logits,
            )

        if _is_hip:
            # On ROCm, the per-rank draft tokens can differ, so ranks accept a
            # different number of drafts, desynchronize the committed seq_lens, and
            # deadlock the next TP collective. Broadcast from rank 0 to ensure
            # consistency, the same way the sampling branch below does.
            tp_group = (
                get_parallel().attn_tp_group
                if is_dp_attention_enabled()
                else get_parallel().tp_group
            )
            if tp_group.world_size > 1:
                tp_group.broadcast(predict, src=0)
                tp_group.broadcast(accept_index, src=0)
                tp_group.broadcast(num_correct_drafts, src=0)
    elif vocab_shard is not None:
        # temperature-only rows: a Gumbel-max target sample per row, then the greedy
        # check against it (exact for a topk-1 chain, whose drafts are deterministic)
        target_predict = sharded_predict.reshape(bs, verify_input.draft_token_num)
        if fused_verify:
            _chain_accept(
                predict=predict,
                accept_index=accept_index,
                num_correct_drafts=num_correct_drafts,
                candidates=candidates,
                verify_input=verify_input,
                target_predict=target_predict,
                bonus_target=None,
                simulated_acc_len=None,
                real_draft_tokens=False,
                finish=False,
            )
        else:
            predict, accept_index, num_correct_drafts = verify_tree_greedy_func(
                predicts=predict,
                accept_index=accept_index,
                accept_token_num=num_correct_drafts,
                candidates=candidates,
                retrieve_index=verify_input.retrieve_index,
                retrieve_next_token=verify_input.retrieve_next_token,
                retrieve_next_sibling=verify_input.retrieve_next_sibling,
                target_predict=target_predict,
            )
    elif sparse:
        from sglang.srt.speculative.uno_utils import (
            sample_uno_tree_target_tokens,
        )

        target_predict = sample_uno_tree_target_tokens(
            next_token_logits=next_token_logits,
            sampling_info=sampling_info,
            batch_size=bs,
            verify_width=verify_input.draft_token_num,
            max_top_k=uno_target_max_top_k,
        )
        if fused_verify:
            _chain_accept(
                predict=predict,
                accept_index=accept_index,
                num_correct_drafts=num_correct_drafts,
                candidates=candidates,
                verify_input=verify_input,
                target_predict=target_predict,
                bonus_target=None,
                simulated_acc_len=None,
                real_draft_tokens=False,
                finish=False,
            )
        else:
            predict, accept_index, num_correct_drafts = verify_tree_greedy_func(
                predicts=predict,
                accept_index=accept_index,
                accept_token_num=num_correct_drafts,
                candidates=candidates,
                retrieve_index=verify_input.retrieve_index,
                retrieve_next_token=verify_input.retrieve_next_token,
                retrieve_next_sibling=verify_input.retrieve_next_sibling,
                target_predict=target_predict,
            )

        tp_group = (
            get_parallel().attn_tp_group
            if is_dp_attention_enabled()
            else get_parallel().tp_group
        )
        if tp_group.world_size > 1:
            if verify_out is not None:
                tp_group.broadcast(verify_out, src=0)
            else:
                tp_group.broadcast(predict, src=0)
                tp_group.broadcast(accept_index, src=0)
                tp_group.broadcast(num_correct_drafts, src=0)
    else:
        renorm_top_k = top_k_renorm_prob
        renorm_top_p = top_p_renorm_prob
        if _is_tpu:
            renorm_top_k = top_k_renorm_prob_func
            renorm_top_p = top_p_renorm_prob_func
            sampling_fn = tree_speculative_sampling_target_only_func
        elif use_rejection_sampling:
            sampling_fn = chain_speculative_sampling_triton
            if get_spec().speculative_use_block_verification:
                sampling_fn = partial(sampling_fn, block_verification=True)
        else:
            sampling_fn = tree_speculative_sampling_target_only

        target_probs = sampling_softmax(
            next_token_logits,
            temperatures=sampling_info.temperatures,
            rows_per_request=verify_input.draft_token_num,
        )  # (bs * num_draft_tokens, vocab_size)
        maybe_detect_nan(target_probs, "v2 verify: target_probs after softmax")
        target_probs = _apply_joint_top_k_top_p(
            target_probs,
            sampling_info,
            verify_input.draft_token_num,
            renorm_top_k,
            renorm_top_p,
        )
        target_probs = target_probs.reshape(bs, verify_input.draft_token_num, -1)
        draft_probs = (
            verify_input.draft_probs
            if use_rejection_sampling
            else torch.zeros_like(target_probs)
        )
        # Defense-in-depth behind the spec_hook startup allowlist: validate
        # the actual kernel inputs before the Triton kernel.
        if use_rejection_sampling and (
            draft_probs is None or draft_probs.shape[-1] != target_probs.shape[-1]
        ):
            raise ValueError(
                "Rejection sampling requires a target-vocab draft proposal "
                "distribution; the current speculative algorithm/draft worker "
                "does not produce one (draft_probs missing or vocab-mismatched)."
            )

        coins, coins_for_final_sampling = _verify_coins(
            sampling_info=sampling_info,
            seq_lens=batch.seq_lens,
            draft_token_num=verify_input.draft_token_num,
            candidates=candidates,
            device=device,
        )
        sampling_fn(
            predicts=predict,  # mutable
            accept_index=accept_index,  # mutable
            accept_token_num=num_correct_drafts,  # mutable
            candidates=candidates,
            # kwarg LHS retained as `retrive_*` to match sgl_kernel op schema.
            retrive_index=verify_input.retrieve_index,
            retrive_next_token=verify_input.retrieve_next_token,
            retrive_next_sibling=verify_input.retrieve_next_sibling,
            uniform_samples=coins,
            uniform_samples_for_final_sampling=coins_for_final_sampling,
            target_probs=target_probs,
            draft_probs=draft_probs,
            threshold_single=get_spec().speculative_accept_threshold_single,
            threshold_acc=get_spec().speculative_accept_threshold_acc,
            deterministic=True,
        )
        del (
            target_probs,
            draft_probs,
            coins,
            coins_for_final_sampling,
        )

        # Sync sampling results across TP ranks: different GPUs may
        # produce slightly different target_probs due to floating-point
        # non-determinism in softmax/top_k/top_p, causing different
        # sampled tokens. Broadcast from rank 0 to ensure consistency.
        tp_group = (
            get_parallel().attn_tp_group
            if is_dp_attention_enabled()
            else get_parallel().tp_group
        )
        if tp_group.world_size > 1:
            if verify_out is not None:
                tp_group.broadcast(verify_out, src=0)
            else:
                tp_group.broadcast(predict, src=0)
                tp_group.broadcast(accept_index, src=0)
                tp_group.broadcast(num_correct_drafts, src=0)

    if SIMULATE_ACC_LEN > 0 and accept_lens is None:
        # Do simulation. The helper builds (and returns) a replacement
        # accept_index of width spec_steps + 1, so pass max_tree_depth - 1
        # to keep the simulated width identical to the real one.
        if SIMULATE_ACC_TOKEN_MODE not in ("fixed", "real-draft-token"):
            raise ValueError(
                "Invalid SGLANG_SIMULATE_ACC_TOKEN_MODE "
                f"{SIMULATE_ACC_TOKEN_MODE!r}; expected 'fixed' or "
                "'real-draft-token'."
            )

        if SIMULATE_ACC_TOKEN_MODE == "real-draft-token":
            if verify_input.tree_topk != 1:
                raise ValueError(
                    "SGLANG_SIMULATE_ACC_LEN with real draft tokens currently "
                    "requires speculative_eagle_topk=1."
                )

            # Use target argmax as the synthetic bonus for non-greedy requests.
            if target_predict is None or sparse_bonus_argmax or vocab_shard is not None:
                bonus_predict = None
                if vocab_shard is not None:
                    bonus_predict = _sharded_tokens(
                        next_token_logits,
                        vocab_shard,
                        local_keys=local_keys,
                    )
                    if bonus_predict is None:
                        next_token_logits = gather_full_logits(
                            next_token_logits,
                            vocab_shard,
                            get_parallel().tp_group,
                        )
                        logits_output.next_token_logits = next_token_logits
                        logits_output.next_token_logits_vocab_shard = None
                        vocab_shard = None
                if bonus_predict is None:
                    bonus_predict = sampling_argmax(next_token_logits)
                target_predict = bonus_predict.reshape(bs, verify_input.draft_token_num)
        if chain:
            accept_lens, accept_index = _chain_accept(
                predict=predict,
                accept_index=accept_index,
                num_correct_drafts=num_correct_drafts,
                candidates=candidates,
                verify_input=verify_input,
                target_predict=None,
                bonus_target=target_predict,
                simulated_acc_len=simulated_acc_len,
                real_draft_tokens=SIMULATE_ACC_TOKEN_MODE == "real-draft-token",
                finish=True,
            )
        elif simulated_acc_len is not None:
            accept_index = generate_simulated_accept_index_device(
                accept_index=accept_index,
                predict=predict,  # mutable
                num_correct_drafts=num_correct_drafts,  # mutable
                candidates=candidates,
                target_predict=target_predict,
                bs=bs,
                spec_steps=verify_input.max_tree_depth - 1,
                simulate_acc_len=simulated_acc_len,
                simulate_acc_token_mode=SIMULATE_ACC_TOKEN_MODE,
            )
        else:
            accept_index = generate_simulated_accept_index(
                accept_index=accept_index,
                predict=predict,  # mutable
                num_correct_drafts=num_correct_drafts,  # mutable
                candidates=candidates,
                target_predict=target_predict,
                simulate_acc_len=SIMULATE_ACC_LEN,
                simulate_acc_token_mode=SIMULATE_ACC_TOKEN_MODE,
                bs=bs,
                spec_steps=verify_input.max_tree_depth - 1,
                generator=simulated_acc_len_rng,
            )

    # `num_correct_drafts` stays drafts-only inside this function; the returned
    # tensor includes the trailing/bonus token via out-of-place +1 so the
    # name no longer flips semantics mid-function (naming doc C2).
    if accept_lens is None:
        accept_lens = num_correct_drafts + 1
    if watermark_state is not None and sampling_info.has_watermark_candidates:
        watermark_state.record_speculative(
            batch.req_pool_indices,
            watermark_context_hashes,
            watermark_selected,
            accept_index,
            accept_lens,
        )
    return predict, accept_lens, accept_index


def _chain_accept_applies(
    *,
    verify_input: EagleVerifyInput,
    logits: torch.Tensor,
    simulated_acc_len: Optional[torch.Tensor],
    simulate_acc_len: float,
    simulate_acc_token_mode: str,
    watermark: bool,
) -> bool:
    """Whether runtime can fuse ``eagle_sample``'s chain tail.

    This requires CUDA, a chain draft whose tree width is the accept width, an
    injected length (if any) already on the device, and no watermark.
    """
    if not _fused_accept_enabled() or not logits.is_cuda or _is_hip or watermark:
        return False
    if verify_input.tree_topk != 1:
        return False
    if verify_input.draft_token_num != verify_input.max_tree_depth:
        return False
    if simulate_acc_len > 0:
        return simulated_acc_len is not None and simulate_acc_token_mode in (
            "fixed",
            "real-draft-token",
        )
    return True


def _chain_accept(
    *,
    predict: torch.Tensor,
    accept_index: torch.Tensor,
    num_correct_drafts: torch.Tensor,
    candidates: torch.Tensor,
    verify_input: EagleVerifyInput,
    target_predict: Optional[torch.Tensor],
    bonus_target: Optional[torch.Tensor],
    simulated_acc_len: Optional[torch.Tensor],
    real_draft_tokens: bool,
    finish: bool,
):
    from sglang.kernels.ops.speculative.eagle import chain_accept

    return chain_accept(
        predict=predict,
        accept_index=accept_index,
        num_correct_drafts=num_correct_drafts,
        candidates=candidates,
        retrieve_index=verify_input.retrieve_index,
        retrieve_next_token=verify_input.retrieve_next_token,
        retrieve_next_sibling=verify_input.retrieve_next_sibling,
        target_predict=target_predict,
        bonus_target=bonus_target,
        simulated_acc_len=simulated_acc_len,
        real_draft_tokens=real_draft_tokens,
        verify=target_predict is not None,
        finish=finish,
    )


def _verify_outputs(
    *, rows: int, bs: int, depth: int, device, packed: bool, init: bool = True
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """predict [rows] (zeros), accept_index [bs, depth] (-1) and num_correct_drafts
    [bs] int32; packed (SGLANG_OPT_SPEC_PACKED_VERIFY_BCAST): views of one buffer,
    returned last so a sampled result goes to the TP group in one broadcast. Without
    init they are left unset, for chain_accept to write whole."""
    if not packed:
        if not init:
            predict = torch.empty((rows,), dtype=torch.int32, device=device)
            accept_index = torch.empty((bs, depth), dtype=torch.int32, device=device)
        else:
            predict = torch.zeros((rows,), dtype=torch.int32, device=device)
            accept_index = torch.full((bs, depth), -1, dtype=torch.int32, device=device)
        num_correct_drafts = torch.empty((bs,), dtype=torch.int32, device=device)
        return predict, accept_index, num_correct_drafts, None
    out = torch.empty((rows + bs * depth + bs,), dtype=torch.int32, device=device)
    predict = out[:rows]
    accept_index = out[rows : rows + bs * depth].view(bs, depth)
    if init:
        predict.zero_()
        accept_index.fill_(-1)
    return predict, accept_index, out[rows + bs * depth :], out


def eagle_prepare_for_decode(batch: ScheduleBatch):
    batch.maybe_evict_swa()

    from sglang.srt.speculative.spec_utils import allocate_and_assign_decode_cache

    bs = batch.batch_size()

    # Accumulate penalty
    # This is a relaxed version of penalties for speculative decoding.
    if batch.sampling_info.penalizer_orchestrator.is_required:
        batch.cumulate_penalty_output_tokens()

    page_size = batch.token_to_kv_pool_allocator.page_size
    double_alloc = get_alloc_reserve_per_decode()
    # Device accept routing (prepare_device_accept_tpu) exists only with a
    # host-resident req_to_token: the device cannot write the page table, so the
    # host pre-reserves every acceptance outcome and the device selects. In
    # overlap mode its window base (req.seqlen) is one pending accepted bonus
    # ahead of kv_committed_len, which the double buffer counts from, so the
    # window needs one slot beyond it. Keep in sync with
    # ScheduleBatch._new_tokens_required_next_decode_spec_v2.
    device_accept_overlap = (
        batch.req_to_token_pool.host_resident and batch.enable_overlap
    )
    allocation_reserve = double_alloc + int(device_accept_overlap)

    cur_kv_lens, nxt_kv_lens, num_needed_tokens = page_aligned_decode_alloc_lens(
        batch.reqs,
        reserve=allocation_reserve,
        page_size=page_size,
    )
    for r in batch.reqs:
        r.decode_batch_idx += 1

    # Whole-page reserves usually cover several speculative iterations. The
    # host page table needs no update until a request crosses its reserve;
    # avoid invoking the allocator (and staging empty device tensors) otherwise.
    # num_needed_tokens == 0 means nxt == cur for every request, so the
    # kv_allocated_len bookkeeping below would be a no-op too, and the
    # page>1 topk>1 row-width assert has nothing to guard: nothing is written.
    # Eviction, penalties, per-request iteration counters and the device-accept
    # routing prepared at the end of this function all still run.
    skip_allocation = (
        num_needed_tokens == 0 and _is_tpu and batch.req_to_token_pool.host_resident
    )

    if not skip_allocation:
        cur_kv_lens_cpu = torch.tensor(cur_kv_lens, dtype=torch.int32, device="cpu")
        nxt_kv_lens_cpu = torch.tensor(nxt_kv_lens, dtype=torch.int32, device="cpu")

        # Mirrorless opt-out: publish the host-side max of the page-aligned
        # kv_allocated_len (>= committed + alloc reserve, so it upper-bounds
        # every length attention can read next round) for the NPU backend's
        # D2H-free block-table gather sizing.
        if batch.seq_lens_cpu is None:
            batch.max_seq_len_host = int(cur_kv_lens_cpu.max())

        # Fail fast if the page>1 + topk>1 draft over-allocation
        # (get_alloc_reserve_per_decode) outgrows the req_to_token row: the write below
        # would OOB and free would leak KV. The row is widened to hold it in _init_pools
        # (PR #26972); fail here with a clear error, not on a later cryptic CUDA assert.

        if page_size > 1 and (get_spec().speculative_eagle_topk or 1) > 1:
            max_alloc_len = int(nxt_kv_lens_cpu.max())
            row_width = batch.req_to_token_pool.req_to_token.shape[1]
            assert max_alloc_len <= row_width, (
                f"spec v2 page>1 topk>1 draft over-allocation ({max_alloc_len}) exceeds "
                f"req_to_token row width ({row_width}); page_size={page_size}. Widen the "
                f"row to hold committed + get_alloc_reserve_per_decode (PR #26972)."
            )

        if _is_tpu and batch.req_to_token_pool.host_resident:
            # TPU: req_to_token lives on the host, so allocate and write the page
            # table through the host mirrors instead of the device alloc path.
            allocate_and_assign_decode_cache(
                tree_cache=batch.tree_cache,
                req_to_token_pool=batch.req_to_token_pool,
                req_pool_indices=batch.req_pool_indices,
                cur_kv_lens_cpu=cur_kv_lens_cpu,
                nxt_kv_lens_cpu=nxt_kv_lens_cpu,
                num_needed_tokens=num_needed_tokens,
                batch_size=bs,
                device=batch.device,
                host_req_pool_indices=batch.req_pool_indices_cpu,
            )
            # Bookkeeping that alloc_for_spec_decode does for the device path.
            for i, req in enumerate(batch.reqs):
                req.kv.allocate_spec_decode(int(nxt_kv_lens_cpu[i]))
        else:
            # non_blocking H2D: a blocking .to() syncs the schedule stream, which the WAR
            # barrier has chained to the prev forward -> host stalls a full forward.
            cur_kv_lens_device = cur_kv_lens_cpu.to(
                device=batch.device, non_blocking=True
            )
            nxt_kv_lens_device = nxt_kv_lens_cpu.to(
                device=batch.device, non_blocking=True
            )
            alloc_for_spec_decode(
                batch.tree_cache,
                batch.req_to_token_pool,
                reqs=batch.reqs,
                req_pool_indices=batch.req_pool_indices,
                cur_kv_lens=cur_kv_lens_device,
                cur_kv_lens_cpu=cur_kv_lens_cpu,
                nxt_kv_lens=nxt_kv_lens_device,
                nxt_kv_lens_cpu=nxt_kv_lens_cpu,
                num_needed_tokens=num_needed_tokens,
                batch=batch,
            )

    if _is_tpu:
        prepare_device_accept_tpu(batch, bs=bs, double_alloc=double_alloc)


def top_k_renorm_prob_func(
    probs: torch.Tensor,
    top_ks: torch.Tensor,
    need_top_k_sampling: bool = True,
) -> torch.Tensor:
    if _is_tpu:
        if not need_top_k_sampling:
            return probs
        return top_k_renorm_prob_tpu(probs, top_ks)
    from sgl_kernel import top_k_renorm_prob

    return top_k_renorm_prob(probs, top_ks)


def top_p_renorm_prob_func(probs: torch.Tensor, top_ps: torch.Tensor) -> torch.Tensor:
    if _is_tpu:
        return top_p_renorm_prob_tpu(probs, top_ps)
    from sgl_kernel import top_p_renorm_prob

    return top_p_renorm_prob(probs, top_ps)


def _tree_speculative_sampling_target_only_torch(
    predicts: torch.Tensor,  # mutable, flat [bs * num_draft_tokens]
    accept_index: torch.Tensor,  # mutable, [bs, num_draft_tokens]
    accept_token_num: torch.Tensor,  # mutable, [bs]
    candidates: torch.Tensor,  # [bs, num_draft_tokens]
    retrive_index: torch.Tensor,  # [bs, num_draft_tokens] (global flat positions)
    uniform_samples: torch.Tensor,  # [bs, num_draft_tokens]
    uniform_samples_for_final_sampling: torch.Tensor,  # [bs]
    target_probs: torch.Tensor,  # [bs, num_draft_tokens, vocab]
    draft_probs: torch.Tensor,  # mutable, [bs, num_draft_tokens, vocab]
    threshold_single: float,
    threshold_acc: float,
    topk: int,
):
    """TPU torch port of ``tree_speculative_sampling_target_only`` for topk=1.

    For topk=1 the draft tree is a chain, so this is sequential rejection
    sampling along the chain, followed by an inverse-CDF sample of the bonus/corrected
    token from the renormalized residual.
    """
    assert topk == 1, (
        "TPU tree speculative sampling currently supports topk=1 only, "
        f"got topk={topk}."
    )
    threshold_acc = max(float(threshold_acc), 1e-9)
    bs, num_draft = candidates.shape
    device = candidates.device
    ar = torch.arange(bs, device=device)
    cand = candidates.to(torch.long)

    coin = uniform_samples[:, 0].to(target_probs.dtype).clone()
    num_acc = torch.zeros(bs, dtype=torch.long, device=device)
    active = torch.ones(bs, dtype=torch.bool, device=device)
    has_rejected = torch.zeros(bs, dtype=torch.bool, device=device)
    rejected_token = torch.zeros(bs, dtype=torch.long, device=device)
    out_tokens = torch.zeros(bs, num_draft, dtype=predicts.dtype, device=device)

    for j in range(1, num_draft):
        cur_pos = num_acc  # parent position whose target row gates candidate j
        tok_j = cand[:, j]
        tp = target_probs[ar, cur_pos, tok_j]
        accept_cond = (coin <= tp / threshold_acc) | (tp >= threshold_single)
        accept_now = active & accept_cond
        reject_now = active & ~accept_cond

        # Write the accepted draft token at column num_acc (pre-increment).
        write_col = torch.where(accept_now, num_acc, torch.zeros_like(num_acc))
        out_tokens[ar, write_col] = torch.where(
            accept_now, tok_j.to(predicts.dtype), out_tokens[ar, write_col]
        )
        rejected_token = torch.where(reject_now, tok_j, rejected_token)
        has_rejected = has_rejected | reject_now

        num_acc = num_acc + accept_now.long()
        coin = torch.where(accept_now, uniform_samples[ar, j].to(coin.dtype), coin)
        active = active & ~reject_now

    # Bonus / corrected token: sample from the renormalized residual of the
    # last accepted position's target row.
    cur_pos = num_acc
    target_row = target_probs[ar, cur_pos].to(torch.float32)
    vocab_idx = torch.arange(target_row.shape[-1], device=device).view(1, -1)
    rejected_mask = has_rejected.view(bs, 1) & (vocab_idx == rejected_token.view(bs, 1))
    resid = torch.where(rejected_mask, torch.zeros_like(target_row), target_row)
    resid_sum = resid.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    u = uniform_samples_for_final_sampling.to(torch.float32) * resid_sum.squeeze(-1)
    cdf = torch.cumsum(resid, dim=-1)
    bonus_id = (cdf < u.unsqueeze(-1)).sum(dim=-1).clamp_(max=resid.shape[-1] - 1)
    out_tokens[ar, num_acc] = bonus_id.to(predicts.dtype)

    # Scatter results: predicts[retrive_index[bx, k]] = out_tokens[bx, k] for
    # the num_acc+1 valid columns; accept_index marks them, rest = -1.
    col = torch.arange(num_draft, device=device)
    valid = col.unsqueeze(0) <= num_acc.unsqueeze(1)  # [bs, num_draft]
    idx = retrive_index.to(torch.long)
    # Static-shape scatter: boolean-mask indexing (predicts[idx[valid]] = ...)
    # lowers to nonzero() on TPU (data-dependent shape -> D2H sync/OOM), so scatter
    # all positions with an index tensor and keep the prior value where not accepted.
    # Safe for topk=1, whose retrieve chain has no -1 padding or duplicate targets.
    flat_idx = idx.reshape(-1)
    flat_valid = valid.reshape(-1)
    flat_val = out_tokens.reshape(-1).to(predicts.dtype)
    predicts[flat_idx] = torch.where(flat_valid, flat_val, predicts[flat_idx])
    accept_index[:bs] = torch.where(
        valid,
        retrive_index.to(accept_index.dtype),
        torch.tensor(-1, dtype=accept_index.dtype, device=device),
    )
    accept_token_num[:bs] = num_acc.to(accept_token_num.dtype)


def tree_speculative_sampling_target_only_func(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    retrive_index: torch.Tensor,
    retrive_next_token: torch.Tensor,
    retrive_next_sibling: torch.Tensor,
    uniform_samples: torch.Tensor,
    uniform_samples_for_final_sampling: torch.Tensor,
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor,
    threshold_single: float = 1.0,
    threshold_acc: float = 1.0,
    deterministic: bool = True,
    topk: int = 1,
):
    """Dispatch to the torch port (TPU, topk=1) or the sgl_kernel op."""
    if _is_tpu:
        _tree_speculative_sampling_target_only_torch(
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_token_num,
            candidates=candidates,
            retrive_index=retrive_index,
            uniform_samples=uniform_samples,
            uniform_samples_for_final_sampling=uniform_samples_for_final_sampling,
            target_probs=target_probs,
            draft_probs=draft_probs,
            threshold_single=threshold_single,
            threshold_acc=threshold_acc,
            topk=topk,
        )
        return
    from sgl_kernel import tree_speculative_sampling_target_only

    tree_speculative_sampling_target_only(
        predicts=predicts,
        accept_index=accept_index,
        accept_token_num=accept_token_num,
        candidates=candidates,
        retrive_index=retrive_index,
        retrive_next_token=retrive_next_token,
        retrive_next_sibling=retrive_next_sibling,
        uniform_samples=uniform_samples,
        uniform_samples_for_final_sampling=uniform_samples_for_final_sampling,
        target_probs=target_probs,
        draft_probs=draft_probs,
        threshold_single=threshold_single,
        threshold_acc=threshold_acc,
        deterministic=deterministic,
    )
