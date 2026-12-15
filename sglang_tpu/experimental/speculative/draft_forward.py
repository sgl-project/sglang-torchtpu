"""One draft forward over a slice of the verify rows, shared by the block and chain drafters."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
    enable_num_token_non_padded,
)
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang_tpu.compilation.decoder_compile_policy import DecoderTpuCompilePolicy
from sglang_tpu.experimental.speculative import host_input_memo
from sglang_tpu.experimental.speculative.host_verify_rows import (
    HostVerifyRows,
    record_host_rows,
)
from sglang_tpu.experimental.speculative.spec_types import (
    DraftBlockInputs,
    TpuSpecVerifyInput,
)
from sglang_tpu.host_upload import device_scalar

if TYPE_CHECKING:
    from sglang_tpu.models.deepseek_v41.draft_fb_memo import DraftFbMemo


def set_bucket_dp_metadata(
    forward_batch: ForwardBatch,
    *,
    runner: ModelRunner,
    num_tokens: int,
    bs: int,
    mode: ForwardMode,
) -> None:
    """Under DP attention, give a forward at the agreed batch bucket the DP metadata warmup traced.

    The scheduler's per-rank counts are live rows; the worker runs bucket rows,
    so the MLP sync would otherwise pad past them.
    """
    if not is_dp_attention_enabled():
        return
    compile_policy = runner.compile_policy
    assert isinstance(compile_policy, DecoderTpuCompilePolicy)
    compile_policy.set_dp_attention_metadata(forward_batch, num_tokens, bs, mode)


def forward_draft_rows(
    *,
    draft_runner: ModelRunner,
    spec_algorithm: SpeculativeAlgorithm,
    inputs: DraftBlockInputs,
    req_pool_indices: torch.Tensor,
    verify_input: TpuSpecVerifyInput,
    offset: int,
    width: int,
    spec_info: DFlashVerifyInput,
    capture_hidden_mode: CaptureHiddenMode,
    publish_dsa_topk: bool = False,
    host_rows: HostVerifyRows | None = None,
    step_start_carry: tuple | None = None,
    fb_memo: DraftFbMemo | None = None,
) -> LogitsProcessorOutput:
    """Draft forward of width rows per request, offset rows past seq_lens, at the batch bucket.

    Writes draft KV into the verify slots of those rows; inputs come from
    build_draft_block_inputs / build_chain_block_inputs. With publish_dsa_topk a
    DSA NextN draft leaves its indexer top-k rows in spec_info.dsa_topk_indices.
    ``fb_memo`` (SGLANG_TPU_DSV41_DRAFT_FB_MEMO, with step_start_carry only) reuses
    the batch of an earlier step at the same bucket and slots.
    """
    padded_bs = req_pool_indices.shape[0]
    bs = verify_input.seq_lens_cpu.shape[0]
    device = req_pool_indices.device
    # Padded rows carry kv len 0, so RPA keeps them inactive.
    kv_lens_cpu, kv_lens_sum = verify_input.padded_kv_lens_after_rows(offset + width)
    num_live_tokens = bs * width
    # This runs right after the verify launch, so a blocking upload would wait
    # for the whole verify; the cached scalar needs no upload at all.
    num_token_non_padded = (
        device_scalar(num_live_tokens, torch.int32, device)
        if enable_num_token_non_padded()
        else None
    )
    num_pad = padded_bs - bs
    extend_prefix_lens_cpu = _prefix_lens(verify_input, offset) + [0] * num_pad
    memo_key = None
    if fb_memo is not None and step_start_carry is not None and host_rows is None:
        memo_key = (
            padded_bs,
            bs,
            width,
            offset,
            spec_algorithm,
            capture_hidden_mode,
            publish_dsa_topk,
        )
        forward_batch = fb_memo.reuse(
            backend=draft_runner.attn_backend,
            key=memo_key,
            inputs=inputs,
            spec_info=spec_info,
            # draft_fb_memo.PER_STEP_FIELDS, as set below.
            per_step={
                "seq_lens_cpu": kv_lens_cpu,
                "seq_lens_sum": kv_lens_sum,
                "extend_prefix_lens_cpu": extend_prefix_lens_cpu,
                "req_pool_indices": req_pool_indices,
                "req_pool_indices_cpu": verify_input.req_pool_indices_cpu,
                "num_token_non_padded": num_token_non_padded,
            },
            step_start_carry=step_start_carry,
        )
        if forward_batch is not None:
            with torch.no_grad():
                return draft_runner.forward(forward_batch).logits_output
    forward_batch = ForwardBatch(
        forward_mode=ForwardMode.TARGET_VERIFY,
        out_cache_loc_is_physical=True,
        batch_size=padded_bs,
        input_ids=inputs.input_ids,
        req_pool_indices=req_pool_indices,
        req_pool_indices_cpu=verify_input.req_pool_indices_cpu,
        seq_lens=inputs.seq_lens,
        out_cache_loc=inputs.cache_locs,
        seq_lens_sum=kv_lens_sum,
        seq_lens_cpu=kv_lens_cpu,
        positions=inputs.positions,
        input_embeds=None,
        spec_algorithm=spec_algorithm,
        spec_info=spec_info,
        capture_hidden_mode=capture_hidden_mode,
        # Pallas RPA plans the draft rows as an extend from host lengths.
        extend_prefix_lens=inputs.extend_prefix_lens,
        extend_seq_lens=inputs.extend_seq_lens,
        extend_prefix_lens_cpu=extend_prefix_lens_cpu,
        extend_seq_lens_cpu=[width] * bs + [0] * num_pad,
        extend_num_tokens=num_live_tokens,
        # Only the local field, as in the warmup batch: direct_compile pins
        # Tensor-vs-None per input.
        num_token_non_padded=num_token_non_padded,
        global_num_token_non_padded_cpu=num_live_tokens,
        # Handed no shared top-k, a reusing NextN layer runs its indexer and sets
        # spec_info.dsa_topk_indices (IndexTopKShareState.publish).
        reuse_dsa_topk_indices=publish_dsa_topk,
    )
    record_host_rows(forward_batch, host_rows)
    if step_start_carry is not None:
        # SGLANG_TPU_DSV41_STEP_START_IN_DRAFT: the attention backend's draft
        # metadata takes it (deferred rows); the draft program expands it.
        forward_batch.tpu_step_start = step_start_carry
    set_bucket_dp_metadata(
        forward_batch,
        runner=draft_runner,
        num_tokens=padded_bs * width,
        bs=padded_bs,
        mode=ForwardMode.TARGET_VERIFY,
    )
    if memo_key is not None:
        fb_memo.record(
            forward_batch,
            backend=draft_runner.attn_backend,
            key=memo_key,
            inputs=inputs,
            spec_info=spec_info,
        )
    # Dynamo guards grad mode; the TPU warmup traced under no_grad.
    with torch.no_grad():
        return draft_runner.forward(forward_batch).logits_output


def _prefix_lens(verify_input: TpuSpecVerifyInput, offset: int) -> list[int]:
    memoized = host_input_memo.prefix_lens(verify_input, offset)
    if memoized is not None:
        return memoized
    return (verify_input.seq_lens_cpu + offset).tolist()
