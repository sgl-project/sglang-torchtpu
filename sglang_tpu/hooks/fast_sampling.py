# SPDX-License-Identifier: Apache-2.0
"""Opt-in fast TPU sampling hooks (sharded quaternary search and FlashNucleus).

Registered only when SGLANG_TPU_ENABLE_SHARDED_QUATERNARY_SAMPLING or
SGLANG_TPU_ENABLE_FLASH_NUCLEUS is enabled; off, no hooks are registered.

Why: at TP > 1, top-p / min-p / wide top-k batches currently all-gather full
     [B, V] logits across TP chips. At TP = 1 / DP+EP, writing full [B, V]
     logits to HBM dominates decode-tail latency.
How: AROUND LogitsProcessor.forward intercepts eligible non-greedy eager /
     outer-head decode and extend batches (outside torch.compile), runs either
     FlashNucleus (unsharded TP=1 bf16 LM head, skipping HBM logits) or sharded
     quaternary search (TP > 1, skipping logits all-gather), and attaches the
     sampled token IDs to LogitsProcessorOutput. AROUND ModelRunner.sample
     returns those pre-sampled token IDs directly.
Upstream PR or issue: not filed.
Remove when: core LogitsProcessor exposes a platform fused-sampling seam.
"""

from __future__ import annotations

import logging
from typing import NamedTuple, Optional

import torch

from sglang.srt.environ import envs as core_envs
from sglang.srt.layers.logits_processor import (
    LogitsMetadata,
    LogitsProcessor,
    LogitsProcessorOutput,
    get_in_autotune_dummy_run,
    should_apply_lm_head_quant_method,
)
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
)
from sglang.srt.runtime_context import LoRABatchLayout, get_forward, get_parallel
from sglang_tpu.envs import envs
from sglang_tpu.experimental.sampling.sampling_batch_info import is_host_padded
from sglang_tpu.sampler import _DeviceParamCache, _is_speculative_batch

logger = logging.getLogger(__name__)

# Lockstep per-process step counter shared across TP ranks executing the same
# ForwardBatch, keeping RNG seeds identical across TP without collectives.
_LOCKSTEP_STEP_COUNTER = 0
_SEED1_MULT = 0x9E3779B9
_DEVICE_PARAM_CACHE = _DeviceParamCache()


class _ShardedQuaternaryState(NamedTuple):
    logits_processor: object
    lm_head: object
    shard: object | None
    world_size: int


_SHARDED_QUATERNARY_STATES: dict[int, _ShardedQuaternaryState] = {}


def _next_lockstep_seeds(
    rows: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build tiny [rows] int32 lockstep seeds on host to avoid per-rows TPU compiles."""
    global _LOCKSTEP_STEP_COUNTER
    _LOCKSTEP_STEP_COUNTER = (_LOCKSTEP_STEP_COUNTER + 1) & 0x7FFFFFFF
    step = _LOCKSTEP_STEP_COUNTER
    seed0 = torch.full((rows,), step, dtype=torch.int32).to(device, non_blocking=True)
    seed1 = (
        torch.arange(rows, dtype=torch.int32) ^ ((step * _SEED1_MULT) & 0x7FFFFFFF)
    ).to(device, non_blocking=True)
    return seed0, seed1


def _is_lora_lm_head(lm_head) -> bool:
    return hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora")


def _is_batch_eligible(logits_processor, input_ids, forward_batch) -> bool:
    """Common eligibility check shared by FlashNucleus and sharded quaternary."""
    if not isinstance(forward_batch, ForwardBatch):
        return False
    if type(logits_processor) is not LogitsProcessor:
        return False
    if torch.compiler.is_compiling() or get_in_autotune_dummy_run():
        return False
    if envs.SGLANG_TPU_ENABLE_TRUE_ON_POLICY.get():
        return False
    if core_envs.SGLANG_SANITIZE_NAN_LOGITS.get():
        return False
    if _is_speculative_batch(forward_batch):
        return False
    mode = forward_batch.forward_mode
    if mode not in (ForwardMode.DECODE, ForwardMode.EXTEND, ForwardMode.MIXED):
        return False
    if getattr(get_forward(), "sp_active", False):
        return False
    if (
        forward_batch.return_logprob
        or getattr(forward_batch, "is_prefill_only", False)
        or getattr(forward_batch, "return_pooled_hidden_states", False)
        or getattr(logits_processor, "return_full_logits", False)
        or getattr(logits_processor, "requires_full_next_token_logits", False)
        or forward_batch.multi_item_delimiter_indices is not None
        or forward_batch.token_indices_to_pool is not None
        or logits_processor.expected_aux_hidden_states is not None
        or forward_batch.capture_hidden_mode != CaptureHiddenMode.NULL
        or getattr(forward_batch, "beam_search", None) is not None
    ):
        return False
    info = forward_batch.sampling_info
    if info is None or info.is_all_greedy or info.sampling_seed is not None:
        return False
    if (
        info.has_custom_logit_processor
        or info.logit_bias is not None
        or any(info.grammars or ())
        or info.sampling_mask_batch_indices is not None
        or info.sampling_support_logprobs_capture_indices is not None
        or info.acc_additive_penalties is not None
        or info.acc_scaling_penalties is not None
        or getattr(info, "has_watermark_candidates", False)
        or (
            info.penalizer_orchestrator is not None
            and info.penalizer_orchestrator.is_required
        )
    ):
        return False
    return True


def _materialize_sampling_info(info, rows: int):
    if is_host_padded(info):
        info = info.on_device()
        return info if info.temperatures.shape[0] == rows else None
    if info.sampling_params_on_cpu:
        if len(info) > rows:
            return None
        return _DEVICE_PARAM_CACHE.materialize(info, rows)
    return info if info.temperatures.shape[0] == rows else None


def _can_use_flash_nucleus(logits_processor, pruned_states, lm_head, info) -> bool:
    if not envs.SGLANG_TPU_ENABLE_FLASH_NUCLEUS.get():
        return False
    if (
        logits_processor.do_tensor_parallel_all_gather
        or info.need_min_p_sampling
        or logits_processor.use_fp32_lm_head
        or logits_processor.use_fp32_lm_head_output
        or getattr(lm_head, "bias", None) is not None
        or getattr(lm_head, "num_added_embeddings", 0) != 0
        or _is_lora_lm_head(lm_head)
        or should_apply_lm_head_quant_method(
            lm_head, getattr(lm_head, "quant_method", None)
        )
        or not hasattr(lm_head, "weight")
    ):
        return False
    from sglang.srt.distributed import model_parallel_is_initialized

    if model_parallel_is_initialized() and get_parallel().tp_size > 1:
        return False
    weight = lm_head.weight
    if (
        pruned_states.device.type != "tpu"
        or weight.device.type != "tpu"
        or pruned_states.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or weight.ndim != 2
        or weight.shape[1] != pruned_states.shape[1]
    ):
        return False
    num_padding = weight.shape[0] - logits_processor.vocab_size
    if not (0 <= num_padding < weight.shape[0]):
        return False
    if logits_processor.logit_scale is not None and float(logits_processor.logit_scale) <= 0.0:
        return False
    if (
        logits_processor.final_logit_softcapping is not None
        and float(logits_processor.final_logit_softcapping) <= 0.0
    ):
        return False
    return True


def _run_flash_nucleus(logits_processor, pruned_states, lm_head, info) -> torch.Tensor:
    from sglang_tpu.flash_nucleus import tpu_flash_nucleus_sample

    weight = lm_head.weight
    num_padding = weight.shape[0] - logits_processor.vocab_size
    scale = (
        1.0
        if logits_processor.logit_scale is None
        else float(logits_processor.logit_scale)
    )
    soft_cap = (
        None
        if not logits_processor.final_logit_softcapping
        else float(logits_processor.final_logit_softcapping)
    )
    with_gumbel = not (info.need_top_k_sampling or info.need_top_p_sampling)
    tokens, _ = tpu_flash_nucleus_sample(
        pruned_states,
        weight,
        info.temperatures,
        info.top_ks,
        info.top_ps,
        num_padding=num_padding,
        weight_transposed=False,
        use_pallas=True,
        with_gumbel=with_gumbel,
        scale=scale,
        soft_cap=soft_cap,
    )
    return tokens


def _negotiate_sharded_quaternary(logits_processor, lm_head) -> tuple[object | None, int]:
    """Negotiate rank-consistent sharded quaternary eligibility once per model."""
    cached = _SHARDED_QUATERNARY_STATES.get(id(logits_processor))
    if cached is not None and cached.logits_processor is logits_processor and cached.lm_head is lm_head:
        return cached.shard, cached.world_size

    from sglang.srt.distributed import model_parallel_is_initialized
    from sglang_tpu.kernels.sharded_quaternary_sampling import (
        SUPPORTED_SHARDED_WORLD_SIZES,
    )
    from sglang_tpu.top_k import (
        TpuVocabShard,
        _group_spans_world,
        _is_canonical_pallas_shard,
        _pallas_shards_cover_vocab,
    )

    if not model_parallel_is_initialized():
        return None, 0

    group = (
        get_parallel().attn_tp_group
        if getattr(logits_processor, "use_attn_tp_group", False)
        else get_parallel().tp_group
    )
    world_size = int(getattr(group, "world_size", 0))
    rank = getattr(group, "rank_in_group", None)
    local_ok = False
    shard = None
    if (
        world_size > 1
        and world_size in SUPPORTED_SHARDED_WORLD_SIZES
        and isinstance(rank, int)
        and _group_spans_world(group)
        and logits_processor.do_tensor_parallel_all_gather
        and not logits_processor.do_tensor_parallel_all_gather_dp_attn
        and getattr(lm_head, "bias", None) is None
    ):
        try:
            shard = TpuVocabShard.from_lm_head(lm_head)
        except (AttributeError, TypeError, ValueError):
            shard = None
        if (
            shard is not None
            and int(getattr(lm_head, "tp_size", 0)) == world_size
            and logits_processor.vocab_size == shard.global_vocab_size
            and _is_canonical_pallas_shard(shard, rank, world_size)
            and _pallas_shards_cover_vocab(shard, world_size)
        ):
            local_ok = True

    all_ok = all(group.all_gather_object(local_ok))
    agreed_shard = shard if all_ok else None
    _SHARDED_QUATERNARY_STATES[id(logits_processor)] = _ShardedQuaternaryState(
        logits_processor=logits_processor,
        lm_head=lm_head,
        shard=agreed_shard,
        world_size=world_size if all_ok else 0,
    )
    return agreed_shard, (world_size if all_ok else 0)


def _run_sharded_quaternary(
    logits_processor, pruned_states, lm_head, info, shard, world_size
) -> torch.Tensor:
    from sglang_tpu.sharded_sampling import tpu_sharded_quaternary_sample

    with get_forward().scoped(lora_batch_layout=LoRABatchLayout.DP_LOCAL):
        local_logits = logits_processor._compute_lm_head(pruned_states, lm_head)
    if logits_processor.logit_scale is not None:
        local_logits = local_logits * logits_processor.logit_scale
    if logits_processor.final_logit_softcapping:
        cap = float(logits_processor.final_logit_softcapping)
        local_logits = cap * torch.tanh(local_logits.float() / cap)

    seed0, seed1 = _next_lockstep_seeds(local_logits.shape[0], local_logits.device)
    return tpu_sharded_quaternary_sample(
        local_logits,
        info.temperatures,
        info.top_ks,
        info.top_ps,
        info.min_ps,
        shard=shard,
        world_size=world_size,
        need_top_k=info.need_top_k_sampling,
        need_top_p=info.need_top_p_sampling,
        need_min_p=info.need_min_p_sampling,
        seed0=seed0,
        seed1=seed1,
    )


def logits_processor_forward(
    original,
    self,
    input_ids,
    hidden_states,
    lm_head,
    logits_metadata,
    aux_hidden_states=None,
    hidden_states_before_norm=None,
):
    def _fallback():
        return original(
            self,
            input_ids,
            hidden_states,
            lm_head,
            logits_metadata,
            aux_hidden_states,
            hidden_states_before_norm,
        )

    if not _is_batch_eligible(self, input_ids, logits_metadata):
        return _fallback()

    meta = LogitsMetadata.from_forward_batch(
        logits_metadata, compute_input_logprobs=False
    )
    pruned_states, _, _, sample_indices, _, _ = self._get_pruned_states(
        hidden_states, hidden_states_before_norm, aux_hidden_states, meta
    )
    if sample_indices is not None:
        pruned_states = pruned_states[sample_indices]

    raw_info = logits_metadata.sampling_info
    use_fn = _can_use_flash_nucleus(self, pruned_states, lm_head, raw_info)
    shard, world_size = (
        (None, 0)
        if use_fn
        or not envs.SGLANG_TPU_ENABLE_SHARDED_QUATERNARY_SAMPLING.get()
        or pruned_states.device.type != "tpu"
        else _negotiate_sharded_quaternary(self, lm_head)
    )
    if not use_fn and shard is None:
        return _fallback()

    info = _materialize_sampling_info(raw_info, pruned_states.shape[0])
    if info is None:
        return _fallback()

    tokens = (
        _run_flash_nucleus(self, pruned_states, lm_head, info)
        if use_fn
        else _run_sharded_quaternary(self, pruned_states, lm_head, info, shard, world_size)
    )

    output = LogitsProcessorOutput(
        next_token_logits=None,
        mm_input_embeds=meta.mm_input_embeds,
    )
    output._tpu_pre_sampled_token_ids = tokens
    return output


def model_runner_sample(
    original, model_runner, logits_output, forward_batch, *args, **kwargs
):
    pre_sampled = getattr(logits_output, "_tpu_pre_sampled_token_ids", None)
    if pre_sampled is not None:
        if pre_sampled.shape[0] > forward_batch.batch_size:
            pre_sampled = pre_sampled[: forward_batch.batch_size]
        logits_output.auxiliary_device_output = None
        sampler = getattr(model_runner, "sampler", None)
        if sampler is not None and hasattr(sampler, "_sync_token_ids_across_tp"):
            sampler._sync_token_ids_across_tp(pre_sampled, forward_batch.sampling_info)
        canary = getattr(model_runner, "canary_manager", None)
        if canary is not None:
            canary.on_sampled(pre_sampled, forward_batch)
        ngram_mgr = getattr(model_runner, "ngram_embedding_manager", None)
        if ngram_mgr is not None:
            ngram_mgr.update_after_decode(
                next_token_ids=pre_sampled,
                forward_batch=forward_batch,
            )
        return pre_sampled
    return original(model_runner, logits_output, forward_batch, *args, **kwargs)


def hook_specs():
    if not (
        envs.SGLANG_TPU_ENABLE_SHARDED_QUATERNARY_SAMPLING.get()
        or envs.SGLANG_TPU_ENABLE_FLASH_NUCLEUS.get()
    ):
        return []

    from sglang.srt.plugins.hook_registry import HookType

    return [
        (
            "sglang.srt.layers.logits_processor.LogitsProcessor.forward",
            logits_processor_forward,
            HookType.AROUND,
        ),
        (
            "sglang.srt.model_executor.model_runner.ModelRunner.sample",
            model_runner_sample,
            HookType.AROUND,
        ),
    ]
