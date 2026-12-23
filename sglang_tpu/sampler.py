# SPDX-License-Identifier: Apache-2.0
"""TPU sampler with exact top-k reduction before vocabulary communication.
Unsupported sampling features retain the full-vocabulary PyTorch path."""

from __future__ import annotations

import contextlib
import functools
import logging
from dataclasses import replace
from typing import List, NamedTuple, Optional

import torch

from sglang.srt.compilation.compiled_op import compiled_op
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.logits_processor import DistributedTopKBackend
from sglang.srt.layers.logprob_processor import LogprobResult, OutputLogprobProcessor
from sglang.srt.layers.sampler import (
    SGLANG_RETURN_ORIGINAL_LOGPROB,
    SYNC_TOKEN_IDS_ACROSS_TP,
    Sampler,
    _SamplingMaskCapture,
    _select_sampling_mask_rows,
    sampling_from_probs_torch,
    top_k_top_p_min_p_sampling_from_probs_torch,
)
from sglang.srt.model_executor.forward_batch_info import LogitsOutputMode
from sglang.srt.runtime_context import get_parallel
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.utils.async_probe import maybe_detect_nan
from sglang_tpu.envs import envs
from sglang_tpu.experimental.sampling.sampling_batch_info import is_host_padded
from sglang_tpu.fused_eager import fused_eager_ops, submit
from sglang_tpu.host_upload import upload
from sglang_tpu.top_k import (
    PallasDistributedTopKConfig,
    TpuVocabShard,
    distributed_tpu_top_k,
    register_tpu_top_k_ops,
)

logger = logging.getLogger(__name__)

MAX_DISTRIBUTED_TOP_K = 64
_DISTRIBUTED_TOP_K_MIN_BATCH_SIZE = max(
    1, envs.SGLANG_TPU_DISTRIBUTED_TOP_K_MIN_BATCH_SIZE.get()
)
# Kill switch for the sort-free top-k/top-p/min-p filtering path.
_BSEARCH_SAMPLING_ENABLED = envs.SGLANG_TPU_ENABLE_BSEARCH_SAMPLING.get()


class _DistributedTopKState(NamedTuple):
    """Terminal capability result owned by the TPU sampling backend."""

    logits_processor: object
    lm_head: object
    config: PallasDistributedTopKConfig | None
    fallback_reason: str | None


# Retain the objects alongside their ids so a long-lived worker cannot reuse a
# stale entry after Python recycles an id. Serving workers normally own one
# target model, so this process-lifetime cache stays bounded in practice.
_DISTRIBUTED_TOP_K_STATES: dict[int, _DistributedTopKState] = {}


def distributed_top_k_min_batch_size() -> int:
    return _DISTRIBUTED_TOP_K_MIN_BATCH_SIZE


def distributed_top_k_candidate_width(logits_processor, lm_head) -> Optional[int]:
    """Negotiate once, then return the model-static Pallas candidate width.

    TPU mode selection calls this before the model forward, so the collective
    and custom-op registration never occur inside a compiled region. The same
    helper is subsequently safe to call while tracing: it only reads terminal
    TPU-owned state.
    """

    # The DSV4.1 vocab-parallel FP8 head reduces each row to its top-1 itself
    # (a load-time op, no negotiation); only eligible greedy verifies ask for
    # it, and no non-speculative sampling batch takes a width of 1.
    if getattr(lm_head, "head_op_fp8_top1", None) is not None:
        return 1

    if getattr(logits_processor, "distributed_top_k_backend", None) is None:
        return None

    state = _DISTRIBUTED_TOP_K_STATES.get(id(logits_processor))
    if state is not None:
        if (
            state.logits_processor is not logits_processor
            or state.lm_head is not lm_head
        ):
            raise RuntimeError(
                "distributed TPU TopK cannot be reinitialized for a different LM head"
            )
        return None if state.config is None else state.config.candidate_width

    from sglang.srt.distributed import model_parallel_is_initialized

    if not model_parallel_is_initialized():
        return None

    group = (
        get_parallel().attn_tp_group
        if getattr(logits_processor, "use_attn_tp_group", False)
        else get_parallel().tp_group
    )
    expected_dtype = _distributed_top_k_output_dtype(logits_processor, lm_head)
    local_fallback_reason = None
    if not getattr(logits_processor, "do_tensor_parallel_all_gather", False) or getattr(
        logits_processor, "do_tensor_parallel_all_gather_dp_attn", False
    ):
        local_fallback_reason = (
            "the logits processor does not use a supported TP gather"
        )

    from sglang_tpu.top_k import (
        negotiate_pallas_distributed_top_k_config,
    )

    negotiation = negotiate_pallas_distributed_top_k_config(
        lm_head,
        group=group,
        expected_dtype=expected_dtype,
        local_fallback_reason=local_fallback_reason,
    )
    config = negotiation.config
    if config is not None:
        from sglang_tpu.distributed_topk_pallas import (
            register_pallas_distributed_top_k_op,
        )

        register_pallas_distributed_top_k_op(config.world_size)

    # Publish only after consensus and registration both succeed. A transport
    # or export failure must remain fatal instead of becoming a local fallback.
    _DISTRIBUTED_TOP_K_STATES[id(logits_processor)] = _DistributedTopKState(
        logits_processor=logits_processor,
        lm_head=lm_head,
        config=config,
        fallback_reason=negotiation.fallback_reason,
    )
    if getattr(group, "rank_in_group", None) == 0:
        if config is None:
            logger.info(
                "Pallas distributed TopK disabled; using full-vocabulary logits: %s",
                negotiation.fallback_reason,
            )
        else:
            logger.info(
                "Pallas distributed TopK enabled: TP%d dtype=%s vocab=%d "
                "local_width=%d candidates=%d",
                config.world_size,
                config.output_dtype,
                config.shard.global_vocab_size,
                config.shard.width,
                config.candidate_width,
            )
    return None if config is None else config.candidate_width


def _distributed_top_k_output_dtype(logits_processor, lm_head) -> torch.dtype | None:
    """Resolve the compile-static dtype produced by this TPU LM head."""

    if getattr(logits_processor, "use_fp32_lm_head", False):
        return torch.float32
    if getattr(logits_processor, "rl_on_policy_target", None) is not None:
        return torch.bfloat16

    weight_dtype = getattr(getattr(lm_head, "weight", None), "dtype", None)
    if weight_dtype in (torch.bfloat16, torch.float32):
        return weight_dtype
    config_dtype = getattr(
        getattr(logits_processor, "config", None), "torch_dtype", None
    )
    if config_dtype in (torch.bfloat16, torch.float32):
        return config_dtype
    return None


def _distributed_top_k_output_head(model):
    """Resolve the output head consumed by the model's logits processor."""

    get_output_embeddings = getattr(model, "get_output_embeddings", None)
    output_head = get_output_embeddings() if callable(get_output_embeddings) else None
    if output_head is None:
        output_head = getattr(model, "lm_head", None)
    if output_head is None and getattr(
        getattr(model, "config", None), "tie_word_embeddings", False
    ):
        output_head = getattr(getattr(model, "model", None), "embed_tokens", None)
    return output_head


def distributed_top_k_candidate_width_for_model(model) -> Optional[int]:
    """Return the fixed candidate width supported by a model's output head."""

    output_head = _distributed_top_k_output_head(model)
    if output_head is None:
        return None
    return distributed_top_k_candidate_width(
        getattr(model, "logits_processor", None), output_head
    )


def negotiated_distributed_top_k_width(model) -> Optional[int]:
    """The width a past negotiation fixed for the model's logits processor; never negotiates."""
    state = _DISTRIBUTED_TOP_K_STATES.get(id(getattr(model, "logits_processor", None)))
    return (
        None if state is None or state.config is None else state.config.candidate_width
    )


def negotiate_distributed_argmax(model) -> bool:
    """Fix the model's DISTRIBUTED_TOP_K width at 1: an exact argmax over vocab shards.

    For a verify that reads only the target's argmax. Collective over the LM-head
    group, so call it on every rank at init, outside any trace; without a
    consensus nothing is registered and every rank keeps full-vocabulary logits.
    """
    from sglang.srt.distributed import model_parallel_is_initialized
    from sglang_tpu.top_k import TpuVocabShard

    logits_processor = getattr(model, "logits_processor", None)
    output_head = _distributed_top_k_output_head(model)
    if (
        output_head is None
        or getattr(logits_processor, "distributed_top_k_backend", None) is None
        or not model_parallel_is_initialized()
    ):
        return False
    if id(logits_processor) in _DISTRIBUTED_TOP_K_STATES:
        return negotiated_distributed_top_k_width(model) == 1
    group = (
        get_parallel().attn_tp_group
        if logits_processor.use_attn_tp_group
        else get_parallel().tp_group
    )
    reasons = group.all_gather_object(
        _distributed_argmax_fallback_reason(logits_processor, output_head, group)
    )
    reason = next(
        (f"rank {rank}: {r}" for rank, r in enumerate(reasons) if r is not None), None
    )
    if group.rank_in_group == 0:
        logger.info(
            "Distributed argmax for the verify %s",
            "enabled" if reason is None else f"disabled: {reason}",
        )
    if reason is not None:
        return False
    _DISTRIBUTED_TOP_K_STATES[id(logits_processor)] = _DistributedTopKState(
        logits_processor=logits_processor,
        lm_head=output_head,
        config=PallasDistributedTopKConfig(
            shard=TpuVocabShard.from_lm_head(output_head),
            world_size=group.world_size,
            model_rank=group.rank_in_group,
            candidate_width=1,
            output_dtype=torch.float32,
        ),
        fallback_reason=None,
    )
    return True


def _distributed_argmax_fallback_reason(logits_processor, lm_head, group) -> str | None:
    from sglang_tpu.top_k import TpuVocabShard, distributed_argmax_layout

    if group.world_size == 1:
        return "a single rank gathers no logits"
    if (
        not logits_processor.do_tensor_parallel_all_gather
        or logits_processor.do_tensor_parallel_all_gather_dp_attn
    ):
        return "the logits processor does not use a supported TP gather"
    if logits_processor.final_logit_softcapping:
        # Softcap after the merge can round two maxima to a tie the full row breaks by id.
        return "final logit softcapping"
    try:
        shard = TpuVocabShard.from_lm_head(lm_head)
    except (AttributeError, TypeError, ValueError):
        return "the LM head lacks an explicit sharded-vocabulary layout"
    if int(lm_head.tp_size) != group.world_size:
        return f"LM-head TP size {lm_head.tp_size} != group size {group.world_size}"
    if logits_processor.vocab_size != shard.org_vocab_size:
        return "the full-vocabulary path trims the LM-head vocabulary"
    if not distributed_argmax_layout(shard, group.rank_in_group, group.world_size):
        return "the vocabulary shard is padded or not canonical"
    return None


def _use_bsearch_filtering(probs: torch.Tensor) -> bool:
    """The sort-free mask is a TPU custom op; CPU tensors (unit tests, other
    devices) keep the generic torch fallback."""
    return _BSEARCH_SAMPLING_ENABLED and probs.device.type == "tpu"


def _filter_gathered_top_k_probs(
    top_k_probs: torch.Tensor,
    sampling_info: SamplingBatchInfo,
) -> torch.Tensor:
    """Apply top-p/min-p inside a gathered descending [bs, k] block.

    Exact versus full-width filtering: a nucleus narrower than k finds the
    same cutoff in the block, a wider one keeps the whole block (which is
    what ANDing with top-k yields), and min-p's reference max is the block's
    first column. Nothing renormalizes on this path, so gathered
    probabilities stay directly comparable to full-row ones."""

    from sglang_tpu.sampling_mask import tpu_filter_probs

    return tpu_filter_probs(
        top_k_probs,
        sampling_info.top_ks,
        sampling_info.top_ps,
        sampling_info.min_ps,
        need_top_k=False,  # gathering k columns already applied top-k
        need_top_p=sampling_info.need_top_p_sampling,
        need_min_p=sampling_info.need_min_p_sampling,
    )


def _is_speculative_batch(forward_batch) -> bool:
    # Draft and verify forwards carry spec_info even when their spec_algorithm
    # field differs between precompile and serving. Return before reading either
    # spec_algorithm or sampling_info so Dynamo does not guard those fields.
    if getattr(forward_batch, "spec_info", None) is not None:
        return True
    spec_algorithm = getattr(forward_batch, "spec_algorithm", None)
    return spec_algorithm is not None and not spec_algorithm.is_none()


def can_use_greedy_top1(batch, sampling_info=None) -> bool:
    """Return True iff a verify batch is strictly eligible for the top-1 greedy LM head.

    Every active request in the batch must be greedy (temperature == 0 / top_k == 1),
    with no logprobs, no penalties (repetition / presence / frequency / min_new_tokens),
    no logit bias, no custom logit processors, no sampling masks / watermarks, and
    no grammar / structured-output constraints.

    Applies identically in real production serving (SGLANG_SIMULATE_ACC_LEN == 0)
    and under simulated acceptance (SGLANG_SIMULATE_ACC_LEN > 0): any non-greedy
    (temp > 0) or otherwise ineligible batch falls back to full logits.
    """
    if batch is None and sampling_info is None:
        return False
    info = (
        sampling_info
        if sampling_info is not None
        else getattr(batch, "sampling_info", None)
    )
    if info is None:
        return False

    # 1. Every active request must be greedy (temperature == 0 -> top_k == 1).
    if not getattr(info, "is_all_greedy", False):
        return False
    top_ks = getattr(info, "top_ks", None)
    if isinstance(top_ks, torch.Tensor) and top_ks.device.type == "cpu":
        n_live = getattr(info, "real_batch_size", None)
        live_top_ks = top_ks[:n_live] if n_live is not None else top_ks
        if live_top_ks.numel() > 0 and bool((live_top_ks > 1).any()):
            return False

    # 2. No logprobs requested (batch-level flags).
    if getattr(batch, "return_logprob", False):
        return False
    top_logprobs_nums = getattr(batch, "top_logprobs_nums", None)
    if top_logprobs_nums and any(n and n > 0 for n in top_logprobs_nums):
        return False
    token_ids_logprobs = getattr(batch, "token_ids_logprobs", None)
    if token_ids_logprobs and any(x for x in token_ids_logprobs):
        return False

    # 3. No grammar / structured output / sampling mask constraints.
    if getattr(batch, "has_grammar", False):
        return False
    grammars = getattr(info, "grammars", None)
    if grammars and any(g is not None for g in grammars):
        return False
    if getattr(info, "sampling_mask_batch_indices", None) is not None:
        return False

    # 4. No penalties, min_new_tokens, logit_bias, custom logit processors, or watermark.
    if getattr(info, "logit_bias", None) is not None:
        return False
    if getattr(info, "acc_additive_penalties", None) is not None:
        return False
    if getattr(info, "acc_scaling_penalties", None) is not None:
        return False
    orch = getattr(info, "penalizer_orchestrator", None)
    if orch is not None and getattr(orch, "is_required", False):
        return False
    if getattr(info, "has_custom_logit_processor", False):
        return False
    if getattr(info, "custom_logit_processor", None):
        return False
    if getattr(info, "has_watermark_candidates", False):
        return False
    wm = getattr(info, "watermark_enabled", None)
    if wm is not None:
        if isinstance(wm, torch.Tensor):
            if wm.device.type != "cpu" or bool(wm.any()):
                return False
        elif bool(wm):
            return False

    # 5. Per-request checks when batch.reqs is populated (guards against
    #    unnormalized SamplingParams, min_new_tokens, penalties, structured
    #    output, and logprobs even if a penalizer orchestrator was not built).
    reqs = getattr(batch, "reqs", None)
    if reqs:
        for req in reqs:
            if getattr(req, "return_logprob", False):
                return False
            if (getattr(req, "top_logprobs_num", 0) or 0) > 0:
                return False
            if getattr(req, "token_ids_logprob", None):
                return False
            if getattr(req, "grammar", None) is not None:
                return False
            if getattr(req, "custom_logit_processor", None) is not None:
                return False
            sp = getattr(req, "sampling_params", None)
            if sp is not None:
                # SamplingParams.__init__ normalizes 0 <= temp < _SAMPLING_EPS
                # to (temperature=1.0, top_k=1), so a normalized greedy request
                # has top_k == 1 while an unnormalized greedy mock has temp == 0.
                sp_top_k = getattr(sp, "top_k", None)
                sp_temp = getattr(sp, "temperature", None)
                if sp_top_k is not None:
                    if sp_top_k > 1:
                        return False
                    if sp_top_k < 1 and (sp_temp is None or sp_temp > 0.0):
                        return False
                elif sp_temp is not None and sp_temp > 0.0:
                    return False
                if (getattr(sp, "min_new_tokens", 0) or 0) > 0:
                    return False
                if getattr(sp, "repetition_penalty", 1.0) != 1.0:
                    return False
                if getattr(sp, "presence_penalty", 0.0) != 0.0:
                    return False
                if getattr(sp, "frequency_penalty", 0.0) != 0.0:
                    return False
                if getattr(sp, "logit_bias", None) is not None:
                    return False
                if (
                    getattr(sp, "json_schema", None) is not None
                    or getattr(sp, "regex", None) is not None
                    or getattr(sp, "ebnf", None) is not None
                    or getattr(sp, "structural_tag", None) is not None
                ):
                    return False

    return True


def distributed_top_k_for_batch(
    forward_batch,
    *,
    sampling_backend: str,
) -> Optional[int]:
    """Return k only when pre-gather reduction preserves sampling semantics.
    Full-vocabulary transforms and batches below the configured cutoff fall back."""

    if sampling_backend != "tpu":
        return None
    if forward_batch is None:
        return None
    # Speculative decoding never uses the distributed TopK path. Check this
    # before sampling_info so compiled speculative forwards do not specialize
    # on request-specific sampling state.
    if _is_speculative_batch(forward_batch):
        return None
    if getattr(forward_batch, "sampling_info", None) is None:
        return None
    # Mode selection happens after TPU padding, so use the physical batch size.
    # The logical size must not become a compile-time guard.
    batch_size = getattr(forward_batch, "batch_size", 0)
    if (
        getattr(forward_batch, "return_logprob", False)
        or batch_size < _DISTRIBUTED_TOP_K_MIN_BATCH_SIZE
    ):
        return None

    mode = forward_batch.forward_mode
    if not (mode.is_decode() or mode.is_extend_without_speculative()):
        return None

    info = forward_batch.sampling_info
    top_k = info.uniform_top_k
    if (
        top_k is None
        or top_k <= 1
        or info.is_any_greedy
        or info.sampling_seed is not None
        or not info.need_top_k_sampling
        or info.need_top_p_sampling
        or info.need_min_p_sampling
    ):
        return None
    if info.has_custom_logit_processor or info.logit_bias is not None:
        return None
    if any(info.grammars or ()) or info.sampling_mask_batch_indices is not None:
        return None
    if (
        info.acc_additive_penalties is not None
        or info.acc_scaling_penalties is not None
    ):
        return None
    if (
        info.penalizer_orchestrator is not None
        and info.penalizer_orchestrator.is_required
    ):
        return None
    return top_k


def select_logits_output_mode(forward_batch, model) -> LogitsOutputMode:
    """Select full-vocabulary logits or distributed TopK candidates."""

    # Speculative forwards keep the mode their worker set (FULL_VOCAB by default);
    # a worker asking for candidates negotiated the width at init, outside any trace.
    if _is_speculative_batch(forward_batch):
        return forward_batch.logits_output_mode
    candidate_width = distributed_top_k_candidate_width_for_model(model)
    if candidate_width is None:
        return LogitsOutputMode.FULL_VOCAB
    requested_top_k = distributed_top_k_for_batch(forward_batch, sampling_backend="tpu")
    if requested_top_k is None or requested_top_k > candidate_width:
        return LogitsOutputMode.FULL_VOCAB
    return LogitsOutputMode.DISTRIBUTED_TOP_K


class TpuDistributedTopK(DistributedTopKBackend):
    """The "tpu" sampling backend's exact top-k over the TP vocabulary shards.

    Registered with ``register_distributed_top_k_backend`` next to TpuSampler.
    """

    def prepare(self, logits_processor) -> None:
        # The local TopK schema; StableHLO export itself remains lazy.
        register_tpu_top_k_ops()

    def select_logits_output_mode(self, forward_batch, model) -> LogitsOutputMode:
        return select_logits_output_mode(forward_batch, model)

    def candidate_width(self, logits_processor, lm_head) -> Optional[int]:
        return distributed_top_k_candidate_width(logits_processor, lm_head)

    def top_k(self, local_logits, lm_head, k, *, group):
        return distributed_tpu_top_k(
            local_logits, TpuVocabShard.from_lm_head(lm_head), k, group=group
        )


def sample_from_global_top_k_logits(
    global_top_k_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Normalize temperature-scaled global TopK logits and sample a position.
    Returned positions index global TopK token IDs, not the full vocabulary."""

    if top_ks is not None:
        positions = torch.arange(
            global_top_k_logits.shape[-1],
            dtype=top_ks.dtype,
            device=global_top_k_logits.device,
        )
        global_top_k_logits = global_top_k_logits.masked_fill(
            positions.unsqueeze(0) >= top_ks.unsqueeze(1), -torch.inf
        )
    global_top_k_probs = torch.softmax(global_top_k_logits / temperatures, dim=-1)
    return sampling_from_probs_torch(
        global_top_k_probs, unseeded_sampling_fn=sample_exponential_race
    )


def _sample_exponential_race(probs: torch.Tensor) -> torch.Tensor:
    """Exact categorical draw per row as argmax(p_i / E_i), E_i ~ Exp(1).

    Elementwise ops plus one reduce, so it stays inside the compiled graph;
    ``torch.multinomial`` runs eagerly on TPU. All-zero rows return 0.
    The compiled boundary keeps pending probability views out of the draw,
    so warmup and serving reuse the same program.

    Eagerly, the ops after the random draw run as one program (fused_eager.py):
    every value is that of the per-op programs, as the argmax picks the same
    index in any reduction order.
    """
    # The random draw stays outside the fused region: a fused program that
    # draws gets a different cache key on repeat calls, so it would recompile.
    u = torch.rand_like(probs)
    with fused_eager_ops(probs.device.type == "tpu") as fused:
        # -log(u) ~ Exp(1); clamp keeps u=0 from producing inf/nan.
        e = torch.log(u.clamp_min(torch.finfo(probs.dtype).tiny)).neg_()
        token_ids = torch.argmax(probs / e, dim=-1).to(torch.int32)
    if fused:
        submit((token_ids,))
    return token_ids


_compiled_sample_exponential_race = compiled_op(uses_rng=True)(_sample_exponential_race)


def _temperature_race(logits: torch.Tensor, temperatures: torch.Tensor) -> torch.Tensor:
    """SGLANG_TPU_DSV41_FUSED_TEMPERATURE_DRAW: the base sampler's temperature
    softmax (sampler_softmax: divide, softmax, then the copy into the logits'
    dtype) and the exponential race on its probabilities, in one program. The
    same ops on the same values, and the race's one draw of the probabilities'
    shape and dtype from the generator, as the compiled race takes it."""
    probs = torch.softmax(logits / temperatures, dim=-1).to(logits.dtype)
    return _sample_exponential_race(probs)


_compiled_temperature_race = compiled_op(uses_rng=True)(_temperature_race)
_FUSED_TEMPERATURE_LOGGED = [False]


def _log_fused_temperature_draw(rows: int) -> None:
    """One line at the first fused draw."""
    if _FUSED_TEMPERATURE_LOGGED[0]:
        return
    _FUSED_TEMPERATURE_LOGGED[0] = True
    logger.info("[dsv41] site=fused_temperature_draw used=True rows=%d", rows)


# (logits shape, logits dtype, temperatures shape, temperatures dtype, device) of
# the fused temperature draws warmup_sample_draw_rows built; others fall back.
_warmed_temperature_draws: set[tuple] = set()


def _temperature_draw_key(logits: torch.Tensor, temperatures: torch.Tensor) -> tuple:
    return (
        logits.shape,
        logits.dtype,
        temperatures.shape,
        temperatures.dtype,
        logits.device,
    )


# TP-deterministic draws (SGLANG_TPU_SPEC_TARGET_TP_DETERMINISTIC): while set, the
# exponential race takes hash-based uniforms keyed by (step, stream) instead of the
# device RNG, so every attention-TP rank of a DP group draws the same tokens.
_TP_DRAW: Optional[tuple[int, int]] = None


@contextlib.contextmanager
def tp_deterministic_draws(step: int, stream: int):
    """Within this block, sample_exponential_race draws from
    hash_uniforms(step, stream) (no device RNG)."""
    global _TP_DRAW
    previous, _TP_DRAW = _TP_DRAW, (int(step), int(stream))
    try:
        yield
    finally:
        _TP_DRAW = previous


def _fmix32(x: torch.Tensor) -> torch.Tensor:
    # spec_ops._fmix32 (MurmurHash3's finalizer on int32 lanes of uint32 bits).
    x = x ^ ((x >> 16) & 0xFFFF)
    x = x * -2048144789  # 0x85EBCA6B as int32
    x = x ^ ((x >> 13) & 0x7FFFF)
    x = x * -1028477387  # 0xC2B2AE35 as int32
    return x ^ ((x >> 16) & 0xFFFF)


def _hashed_race(probs: torch.Tensor, step: torch.Tensor, stream: torch.Tensor):
    """The exponential race on uniforms hashed from (step, stream, element index):
    spec_ops.hash_uniforms with the stream as a tensor, so one compiled program
    serves every step and DP group. The race runs in float32."""
    key = _fmix32(
        step.view(1).to(torch.int32) * -1640531535  # 0x9E3779B1
        + stream.view(1).to(torch.int32) * 2135587861  # 0x7F4A7C15
    )
    index = torch.arange(probs.numel(), dtype=torch.int32, device=probs.device)
    bits = _fmix32(_fmix32(index * 1663821227 + key) ^ key)  # 0x632BE5AB
    u = (((bits >> 8) & 0xFFFFFF).to(torch.float32) * (1.0 / (1 << 24))).view(
        probs.shape
    )
    e = torch.log(u.clamp_min(torch.finfo(torch.float32).tiny)).neg_()
    return torch.argmax(probs.float() / e, dim=-1).to(torch.int32)


_compiled_hashed_race = compiled_op()(_hashed_race)


def _sample_exponential_race_hashed(
    probs: torch.Tensor, step: int, stream: int
) -> torch.Tensor:
    """The TP-deterministic draw: step and stream are uploaded as tensors so the
    compiled race is reused across steps and DP groups."""
    # Non-blocking: a blocking upload waits for every queued program (the whole
    # extend forward), stalling the host before the post-forward launches.
    step_t = upload(torch.tensor([step], dtype=torch.int64), probs.device)
    stream_t = upload(torch.tensor([stream], dtype=torch.int64), probs.device)
    if torch.compiler.is_compiling() or probs.device.type != "tpu":
        return _hashed_race(probs, step_t, stream_t)
    return _compiled_hashed_race(probs, step_t, stream_t)


_warmed_sampling_draws: set[tuple[torch.Size, torch.dtype, torch.device]] = set()


@functools.wraps(_sample_exponential_race)
def sample_exponential_race(probs: torch.Tensor, *, _warmup_async=False):
    if _TP_DRAW is not None and not _warmup_async:
        return _sample_exponential_race_hashed(probs, *_TP_DRAW)
    if torch.compiler.is_compiling():
        return _sample_exponential_race(probs)
    key = (probs.shape, probs.dtype, probs.device)
    if _warmup_async:
        pending = _compiled_sample_exponential_race(probs, _warmup_async=True)
        _warmed_sampling_draws.add(key)
        return pending
    # Live-row decode modes and policies without warmup keep their eager draw.
    if key not in _warmed_sampling_draws:
        return _sample_exponential_race(probs)
    return _compiled_sample_exponential_race(probs)


# SGLANG_TPU_DSV41_LAUNCH_PREP_CUT: set by the V4.1 compile policy in the
# deployment it validated (set_extend_sample_cut, per target policy); off, no cuts.
_extend_sample_cut = False


def set_extend_sample_cut(enabled: bool) -> None:
    """Set by each target V4.1 policy at init, on or off (not an enable-only latch:
    a later policy with the flag off must turn it off)."""
    global _extend_sample_cut
    _extend_sample_cut = bool(enabled)


def extend_sample_cut_enabled() -> bool:
    return _extend_sample_cut


def warmup_sample_cut(sampler, sampling_info, logits_output):
    """A sampling warmup's twin of serving's admission (the spec worker's sample
    hook): its sample cuts the softmax when serving's would."""
    if (
        extend_sample_cut_enabled()
        and isinstance(sampler, TpuSampler)
        and sampler.admits_cut(sampling_info, logits_output)
    ):
        return sampler.cutting()
    return contextlib.nullcontext()


def cut_host_padded_probs(probs: torch.Tensor) -> None:
    """Launch the temperature softmax that produced ``probs`` (the batch-bucket
    rows of the forward's logits) as one program, keyed by the bucket. Under a
    deferring eager mode it otherwise joins whatever else is pending at the draw
    (the folded-row gather, the positions), a program per arrangement and live
    request count that warmup never builds. The spec worker's extend sampling
    warmup runs this same sampler, so it builds the program at every bucket."""
    from sglang_tpu import fused_eager

    getattr(fused_eager, "submit_pending", submit)((probs,))


def warmup_sample_draw_rows(
    *, device: torch.device, row_buckets, vocab_size: int
) -> None:
    """SGLANG_TPU_SAMPLE_DRAW_ROW_BUCKETS: precompile the compiled draw at every
    row bucket, for the full vocabulary and the gathered top-k width, so those
    draws take the compiled program instead of the eager one, whose fused
    program key differs between warmup and serving. Call it before the eager
    sampler warmup, which then runs the same draw boundaries serving runs."""
    from sglang.srt.compilation.compiled_op import warmup_compiled_op
    from sglang_tpu.compilation.warmup_queue import current_warmup_queue

    if not envs.SGLANG_TPU_SAMPLE_DRAW_ROW_BUCKETS.get():
        return
    queue = current_warmup_queue()
    if queue is not None and queue.verify:
        # The verify pass compiles no rng helper: marking its shapes warmed
        # would send serving to a draw that was never compiled.
        return
    widths = sorted({vocab_size, min(MAX_DISTRIBUTED_TOP_K, vocab_size)})
    with torch.no_grad():
        for rows in sorted(row_buckets):
            for width in widths:
                warmup_compiled_op(
                    sample_exponential_race,
                    torch.zeros((rows, width), dtype=torch.float32, device=device),
                )
        if envs.SGLANG_TPU_DSV41_FUSED_TEMPERATURE_DRAW.get():
            # Only beside the compiled race it replaces: flag off draws these rows
            # in that compiled program, the generator's same draw.
            _warmup_temperature_draws(
                device=device, row_buckets=row_buckets, vocab_size=vocab_size
            )


def _warmup_temperature_draws(*, device: torch.device, row_buckets, vocab_size: int):
    """SGLANG_TPU_DSV41_FUSED_TEMPERATURE_DRAW: the fused temperature draw at
    every row bucket, its logits the rows of a [cap, V] buffer as the sampler
    receives them (base_spec_worker._warmup_extend_logits; cap the largest row
    bucket) and [rows, 1] temperatures."""
    from sglang.srt.compilation.compiled_op import warmup_compiled_op

    cap = max(row_buckets)
    for rows in sorted(row_buckets):
        logits = torch.zeros((cap, vocab_size), dtype=torch.float32).to(device)
        logits = logits if rows == cap else logits[:rows]
        temperatures = torch.ones((rows, 1), dtype=torch.float32).to(device)
        warmup_compiled_op(_compiled_temperature_race, logits, temperatures)
        _warmed_temperature_draws.add(_temperature_draw_key(logits, temperatures))


def _capture_sampling_mask(
    weights: torch.Tensor,
    batch_next_token_ids: torch.Tensor,
    batch_indices: torch.Tensor,
    token_ids: Optional[torch.Tensor] = None,
) -> _SamplingMaskCapture:
    """Capture filtered support for the rows requested by the base sampler."""
    capture_weights = _select_sampling_mask_rows(weights, batch_indices)
    capture_tokens = _select_sampling_mask_rows(batch_next_token_ids, batch_indices)
    capture_token_ids = (
        None
        if token_ids is None
        else _select_sampling_mask_rows(token_ids, batch_indices)
    )
    if capture_token_ids is None:
        selected_weight = torch.gather(
            capture_weights,
            1,
            capture_tokens.long().view(-1, 1),
        ).squeeze(1)
    else:
        selected_weight = (
            capture_weights
            * (capture_token_ids == capture_tokens.view(-1, 1)).to(
                capture_weights.dtype
            )
        ).sum(dim=1)
    return _SamplingMaskCapture(
        weights=capture_weights,
        token_ids=capture_token_ids,
        selected_weight=selected_weight,
        batch_rows=batch_indices,
    )


_PARAM_DEFAULTS = {
    "temperatures": 1,
    "top_ps": 1,
    "top_ks": 1,
    "min_ps": 0,
    "sampling_seed": 0,
}


def supports_padded_sampling(info: SamplingBatchInfo) -> bool:
    """Whether all sampling consumers accept physical rows independently of requests.

    Biases, penalties, grammar and observers run before the sampler and still
    carry live-row state. Keep their existing contract until they are bucketed
    together with logits, rather than padding only their sampling parameters.
    """
    return (
        info.sampling_params_on_cpu
        and not info.has_custom_logit_processor
        and info.sampling_mask_batch_indices is None
        and info.sampling_support_logprobs_capture_indices is None
        and not any(info.grammars or ())
        and info.logit_bias is None
        and info.acc_additive_penalties is None
        and info.acc_scaling_penalties is None
        and not (
            info.penalizer_orchestrator is not None
            and info.penalizer_orchestrator.is_required
        )
    )


def only_sampled_token_logprob(top_logprobs_nums, token_ids_logprobs) -> bool:
    """Whether a logprob request reads only each row's sampled token (RL rollouts).

    A None list means no row asked for that kind of logprob.
    """
    return not any(x > 0 for x in top_logprobs_nums or ()) and all(
        x is None for x in token_ids_logprobs or ()
    )


def sampling_params_to_device(
    info: SamplingBatchInfo, *, padded_size: int | None = None
) -> SamplingBatchInfo:
    """Upload parameters with the same row count as the sampling inputs.

    Leave the scheduler's host snapshot intact while overlap scheduling filters
    or merges subsequent batches. A caller using bucketed logits supplies their
    row count; other callers upload live rows directly, without a device slice.
    Device-backed inputs need no preparation.
    """
    if not info.sampling_params_on_cpu:
        return info
    size = len(info)
    padded_size = size if padded_size is None else padded_size
    return replace(
        info, sampling_params_on_cpu=False, **_upload_params(info, padded_size)
    )


def _upload_params(info: SamplingBatchInfo, padded_size: int) -> dict:
    size = len(info)
    if padded_size < size:
        raise ValueError("Sampling parameter rows cannot be smaller than the batch")
    params = {}
    for name, fill in _PARAM_DEFAULTS.items():
        value = getattr(info, name)
        if value is None:
            continue
        padded = value.new_full((padded_size, *value.shape[1:]), fill)
        padded[:size].copy_(value)
        params[name] = padded.to(info.device, non_blocking=True)
    return params


class _DeviceParamCache:
    """Reuse uploaded sampling parameters while a batch keeps its composition.

    Each upload costs a fixed host launch, so per-step uploads dominate small
    decode steps. filter_batch and merge_batch rebind the host tensors, so tensor
    identity marks a composition change. Two entries cover alternating batches.
    """

    _CAPACITY = 2

    def __init__(self):
        self._entries: list[tuple[tuple, int, dict]] = []

    def materialize(
        self, info: SamplingBatchInfo, padded_size: int
    ) -> SamplingBatchInfo:
        host = tuple(getattr(info, name) for name in _PARAM_DEFAULTS)
        for index, (cached_host, cached_size, params) in enumerate(self._entries):
            if cached_size == padded_size and all(
                a is b for a, b in zip(cached_host, host)
            ):
                self._entries.append(self._entries.pop(index))
                return replace(info, sampling_params_on_cpu=False, **params)
        params = _upload_params(info, padded_size)
        # Holding the host tensors keeps their identities from being reused.
        self._entries = [*self._entries, (host, padded_size, params)][-self._CAPACITY :]
        return replace(info, sampling_params_on_cpu=False, **params)


def _sampled_token_logprobs(
    values: torch.Tensor, batch_next_token_ids: torch.Tensor, *, from_probs=False
) -> torch.Tensor:
    """Gather each row's sampled-token logprob, clamped like the full-row path.

    The log and the clamp are elementwise, so applying them after the gather
    returns the values the full-vocabulary ops would; the region is one program.
    """
    with fused_eager_ops(values.device.type == "tpu") as fused:
        token_values = torch.gather(values, 1, batch_next_token_ids.view(-1, 1))
        if from_probs:
            token_values = torch.log(token_values)
        token_logprobs = token_values.squeeze(1).clamp(
            min=torch.finfo(values.dtype).min
        )
    if fused:
        submit((token_logprobs,))
    return token_logprobs


class TpuOutputLogprobProcessor(OutputLogprobProcessor):
    """Serve sampled-token-only logprob requests with one program per step.

    The base path clamps the whole [bs, vocab] row and gathers with a fresh
    arange; each op is its own eager program on the scheduler thread.
    """

    def compute_logprobs(
        self,
        logprobs: torch.Tensor,
        top_logprobs_nums: List[int],
        token_ids_logprobs: List[List[int]],
        batch_next_token_ids: torch.Tensor,
    ) -> LogprobResult:
        if not only_sampled_token_logprob(top_logprobs_nums, token_ids_logprobs):
            return super().compute_logprobs(
                logprobs, top_logprobs_nums, token_ids_logprobs, batch_next_token_ids
            )
        return LogprobResult(
            token_logprobs=_sampled_token_logprobs(logprobs, batch_next_token_ids)
        )


class TpuSampler(Sampler):
    """Consume a pre-gather global TopK for eligible TPU sampling batches.
    Every other batch delegates to the full-vocabulary sampler implementation."""

    # SGLANG_TPU_DSV41_FUSED_TEMPERATURE_DRAW (__init__ reads it once).
    _fused_temperature_draw = False

    def __init__(self):
        super().__init__()
        self._device_params = _DeviceParamCache()
        self.output_logprob_processor = TpuOutputLogprobProcessor()
        # SGLANG_TPU_DSV41_LAUNCH_PREP_CUT: set around one admitted sample
        # (cutting(): the spec worker's sample hook in serving, warmup_cut() in its
        # extend sampling warmup): it launches its softmax as its own program.
        self.cut_this_sample = False
        # SGLANG_TPU_DSV41_FUSED_TEMPERATURE_DRAW, read once per sampler (process).
        self._fused_temperature_draw = (
            envs.SGLANG_TPU_DSV41_FUSED_TEMPERATURE_DRAW.get()
        )

    def forward(
        self,
        logits_output,
        sampling_info: SamplingBatchInfo,
        return_logprob: bool,
        top_logprobs_nums,
        token_ids_logprobs,
        positions: torch.Tensor,
    ):
        """Sample from exact global TopK when full logits gathering was skipped.
        Full-logit outputs retain the base sampler's processing and return contract."""
        if is_host_padded(sampling_info):
            sampling_info = sampling_info.on_device()
            padded_bs = sampling_info.temperatures.shape[0]
            logits = logits_output.next_token_logits
            # An eager outer logits processor (multimodal wrappers) emits live
            # rows; HOST_PADDED sampling runs at the batch bucket.
            if logits is not None and logits.shape[0] < padded_bs:
                logits_output.next_token_logits = torch.nn.functional.pad(
                    logits, (0, 0, 0, padded_bs - logits.shape[0])
                )

        live_rows = None
        if sampling_info.sampling_params_on_cpu:
            live_rows = len(sampling_info)
            logits = (
                logits_output.next_token_global_top_k_logits
                if logits_output.has_next_token_global_top_k
                else logits_output.next_token_logits
            )
            physical_rows = logits.shape[0]
            padded_rows = physical_rows != live_rows
            logprobs_fit_padding = not return_logprob or only_sampled_token_logprob(
                top_logprobs_nums, token_ids_logprobs
            )
            can_use_padded = (
                supports_padded_sampling(sampling_info) and logprobs_fit_padding
            )
            if padded_rows and not can_use_padded:
                raise ValueError("This sampling mode requires live-row logits")
            if (
                sampling_info.sampling_seed is not None
                and positions.shape[0] != physical_rows
            ):
                raise ValueError(
                    "Seeded sampling positions must match physical logits rows"
                )
            # The producer retains physical logits and forward metadata. Never
            # slice or re-pad them here. Only CPU parameters need materializing
            # at the producer's extent (prefill can use a fixed batch cap).
            if (
                sampling_info.is_all_greedy
                and not logits_output.has_next_token_global_top_k
            ):
                # Greedy argmax reads no sampling parameters.
                sampling_info = replace(sampling_info, sampling_params_on_cpu=False)
            else:
                sampling_info = self._device_params.materialize(
                    sampling_info, physical_rows
                )

        # No global TopK: sample from the full-vocabulary logits instead.
        if not logits_output.has_next_token_global_top_k:
            if return_logprob and self._sampled_logprob_from_probs(
                sampling_info, top_logprobs_nums, token_ids_logprobs
            ):
                token_ids = super().forward(
                    logits_output,
                    sampling_info,
                    False,
                    top_logprobs_nums,
                    token_ids_logprobs,
                    positions,
                )
                # Core sampler_softmax(..., out=logits) leaves the probs here;
                # test_matches_the_full_vocabulary_log fails if upstream changes it.
                probs = logits_output.next_token_logits
                LogprobResult(
                    token_logprobs=_sampled_token_logprobs(
                        probs, token_ids, from_probs=True
                    )
                ).write_output_to(logits_output)
                return token_ids
            if self._fused_temperature_draw and self._admits_fused_temperature_draw(
                logits_output, sampling_info, return_logprob
            ):
                return self._temperature_draw(logits_output, sampling_info)
            token_ids = super().forward(
                logits_output,
                sampling_info,
                return_logprob,
                top_logprobs_nums,
                token_ids_logprobs,
                positions,
            )
            return token_ids

        if return_logprob:
            raise ValueError("distributed TPU top-k cannot return full logprobs")
        sampled_top_k_position = sample_from_global_top_k_logits(
            logits_output.next_token_global_top_k_logits,
            sampling_info.temperatures,
            sampling_info.top_ks,
        )
        batch_next_token_ids = torch.gather(
            logits_output.next_token_global_top_k_token_ids,
            dim=1,
            index=sampled_top_k_position.to(torch.int64).view(-1, 1),
        ).view(-1)
        batch_next_token_ids = batch_next_token_ids.to(torch.int64)
        self._sync_token_ids_across_tp(batch_next_token_ids, sampling_info)
        return batch_next_token_ids

    def _sampled_logprob_from_probs(
        self, sampling_info, top_logprobs_nums, token_ids_logprobs
    ) -> bool:
        """Whether the base sampler would return log(probs) and only the sampled
        token's column is read, so the full-vocabulary log can be skipped."""
        return (
            not sampling_info.is_all_greedy
            and sampling_info.sampling_mask_batch_indices is None
            and not self.enable_deterministic
            and self.rl_on_policy_target is None
            and not SGLANG_RETURN_ORIGINAL_LOGPROB
            # True on-policy mode scores the tokens in its Sampler.forward hook.
            and not envs.SGLANG_TPU_ENABLE_TRUE_ON_POLICY.get()
            and only_sampled_token_logprob(top_logprobs_nums, token_ids_logprobs)
        )

    @staticmethod
    def admits_cut(sampling_info, logits_output) -> bool:
        """Whether a sample's softmax may launch as its own program
        (cut_host_padded_probs): only the sample warmup builds that program for, an
        all-stochastic, temperature-only HOST_PADDED sample over the full
        batch-bucket logits, its params already on the device (no greedy row,
        top-k / top-p / min-p filter, penalty, logit bias, custom processor, seed,
        grammar, sampling-mask or support-logprob capture)."""
        logits = logits_output.next_token_logits
        return (
            sampling_info is not None
            and is_host_padded(sampling_info)
            and not sampling_info.sampling_params_on_cpu
            and sampling_info.sampling_mask_batch_indices is None
            and sampling_info.sampling_support_logprobs_capture_indices is None
            and not sampling_info.grammars
            and sampling_info.sampling_seed is None
            and not sampling_info.is_any_greedy
            and not sampling_info.need_top_k_sampling
            and not sampling_info.need_top_p_sampling
            and not sampling_info.need_min_p_sampling
            and not sampling_info.has_custom_logit_processor
            and sampling_info.logit_bias is None
            and sampling_info.acc_additive_penalties is None
            and sampling_info.acc_scaling_penalties is None
            and not (
                sampling_info.penalizer_orchestrator
                and sampling_info.penalizer_orchestrator.is_required
            )
            and not logits_output.has_next_token_global_top_k
            and isinstance(logits, torch.Tensor)
            and logits.shape[0] == sampling_info.temperatures.shape[0]
        )

    def _admits_fused_temperature_draw(
        self, logits_output, sampling_info, return_logprob: bool
    ) -> bool:
        """SGLANG_TPU_DSV41_FUSED_TEMPERATURE_DRAW: a sample the base sampler
        would run as sampler_softmax then the unseeded exponential race and
        nothing else: all-stochastic and temperature-only, its params on the
        device (no greedy row, top-k / top-p / min-p filter, seed, logprob,
        sampling-mask or support-logprob capture, penalty, logit bias, custom
        processor, grammar), no TP-deterministic draw, the base sampler's
        standard path, and a logits / temperatures form warmup built."""
        logits = logits_output.next_token_logits
        temperatures = sampling_info.temperatures
        return (
            not return_logprob
            and _TP_DRAW is None
            and not sampling_info.sampling_params_on_cpu
            and not sampling_info.is_all_greedy
            and not sampling_info.is_any_greedy
            and not sampling_info.need_top_k_sampling
            and not sampling_info.need_top_p_sampling
            and not sampling_info.need_min_p_sampling
            and sampling_info.sampling_seed is None
            and sampling_info.sampling_mask_batch_indices is None
            and sampling_info.sampling_support_logprobs_capture_indices is None
            and not sampling_info.grammars
            and not sampling_info.has_custom_logit_processor
            and sampling_info.logit_bias is None
            and sampling_info.acc_additive_penalties is None
            and sampling_info.acc_scaling_penalties is None
            and not (
                sampling_info.penalizer_orchestrator
                and sampling_info.penalizer_orchestrator.is_required
            )
            and not self.enable_deterministic
            and self.rl_on_policy_target is None
            and not self.use_ascend_backend
            and isinstance(logits, torch.Tensor)
            and isinstance(temperatures, torch.Tensor)
            and _temperature_draw_key(logits, temperatures) in _warmed_temperature_draws
        )

    def _temperature_draw(self, logits_output, sampling_info) -> torch.Tensor:
        """The base sampler's simple stochastic sample (Sampler.forward: NaN
        probe and logits preprocessing, sampler_softmax, the race, the int64
        tokens and their TP sync) with the softmax and the race one compiled
        program. The probabilities are not written back into the logits: in this
        case nothing reads them after the draw."""
        logits = logits_output.next_token_logits
        maybe_detect_nan(logits, "sampler: next_token_logits")
        logits = self._preprocess_logits(logits, sampling_info)
        token_ids = _compiled_temperature_race(logits, sampling_info.temperatures).to(
            torch.int64
        )
        _log_fused_temperature_draw(int(logits.shape[0]))
        self._sync_token_ids_across_tp(token_ids, sampling_info)
        return token_ids

    @contextlib.contextmanager
    def cutting(self):
        """The samples inside cut their softmax (the caller checked admits_cut)."""
        self.cut_this_sample = True
        try:
            yield
        finally:
            self.cut_this_sample = False

    def _sync_token_ids_across_tp(
        self, batch_next_token_ids: torch.Tensor, sampling_info: SamplingBatchInfo
    ):
        if not (SYNC_TOKEN_IDS_ACROSS_TP or sampling_info.grammars):
            return
        parallel = get_parallel()
        if is_dp_attention_enabled():
            # A TPU subgroup collective launches on every device of the slice, and
            # only some DP groups hold grammar requests: a grammar-only sync hangs.
            if not SYNC_TOKEN_IDS_ACROSS_TP:
                return
            tp_group = parallel.attn_tp_group
        else:
            tp_group = parallel.tp_group
        # As in SpecTpSync, deferred in-place broadcasts can return corrupted
        # tokens or hang. Materialize this collective without changing the
        # surrounding sampling mode, tensor dtype, or caller-owned storage.
        import torch_tpu  # noqa: F401

        with torch.tpu.set_eager_mode(torch.tpu.EagerMode.DEFER_NEVER):
            tp_group.broadcast(batch_next_token_ids, src=0)

    def _sample_from_probs(
        self,
        probs: torch.Tensor,
        sampling_info: SamplingBatchInfo,
        positions: torch.Tensor,
        simple_sampling_case: bool,
    ) -> tuple[torch.Tensor, Optional[_SamplingMaskCapture]]:
        """Use native XLA TopK after gathering uniform small-k probability rows.
        This avoids a full sort when pre-gather reduction is not selected.

        Keep the base sampler's ``(token_ids, sampling_mask_capture)`` return
        contract. Sampling-mask requests need the filtered support as well as
        the sampled token, even though distributed TopK is disabled for them.
        """

        if is_host_padded(sampling_info) and self.cut_this_sample:
            cut_host_padded_probs(probs)
        capture_rows = sampling_info.sampling_mask_batch_indices

        if simple_sampling_case:
            batch_next_token_ids = sampling_from_probs_torch(
                probs,
                sampling_seed=sampling_info.sampling_seed,
                positions=positions,
                unseeded_sampling_fn=sample_exponential_race,
            )
            return batch_next_token_ids, (
                None
                if capture_rows is None
                else _capture_sampling_mask(probs, batch_next_token_ids, capture_rows)
            )
        top_k = sampling_info.uniform_top_k
        needs_top_p_or_min_p = (
            sampling_info.need_top_p_sampling or sampling_info.need_min_p_sampling
        )
        if (
            top_k is not None
            and 1 < top_k <= MAX_DISTRIBUTED_TOP_K
            # A Python k compiles per value; HOST_PADDED stays on the warmed tensor-k path.
            and not is_host_padded(sampling_info)
            and sampling_info.sampling_seed is None
            and sampling_info.need_top_k_sampling
            and (not needs_top_p_or_min_p or _use_bsearch_filtering(probs))
        ):
            from sglang_tpu.top_k import tpu_top_k

            # Keep the candidate shape independent of the requested k.
            # Rank masking retains exactly the requested number of candidates.
            candidate_width = min(MAX_DISTRIBUTED_TOP_K, probs.shape[-1])
            global_top_k_probs, global_top_k_token_ids = tpu_top_k(
                probs, candidate_width
            )
            ranks = torch.arange(candidate_width, device=probs.device)
            global_top_k_probs = global_top_k_probs.masked_fill(
                ranks[None, :] >= sampling_info.top_ks[:, None], 0
            )
            if needs_top_p_or_min_p:
                # Filtering the gathered block replaces ~30 full-vocabulary
                # reductions with ~30 reductions over top_k columns.
                global_top_k_probs = _filter_gathered_top_k_probs(
                    global_top_k_probs, sampling_info
                )
            sampled_top_k_position = sampling_from_probs_torch(
                global_top_k_probs, unseeded_sampling_fn=sample_exponential_race
            )
            batch_next_token_ids = torch.gather(
                global_top_k_token_ids,
                dim=1,
                index=sampled_top_k_position.to(torch.int64).view(-1, 1),
            ).view(-1)
            return batch_next_token_ids, (
                None
                if capture_rows is None
                else _capture_sampling_mask(
                    global_top_k_probs,
                    batch_next_token_ids,
                    capture_rows,
                    global_top_k_token_ids,
                )
            )

        if sampling_info.sampling_seed is None and _use_bsearch_filtering(probs):
            # Sort-free path: the torch fallback below needs a full-vocab sort
            # plus boolean-mask scatters, which run eagerly on TPU at ~415 ms
            # per decode step. The binary-search mask is one compiled program.
            from sglang_tpu.sampling_mask import tpu_filter_probs

            filtered_probs = tpu_filter_probs(
                probs,
                sampling_info.top_ks,
                sampling_info.top_ps,
                sampling_info.min_ps,
                need_top_k=sampling_info.need_top_k_sampling,
                need_top_p=sampling_info.need_top_p_sampling,
                need_min_p=sampling_info.need_min_p_sampling,
            )
            batch_next_token_ids = sample_exponential_race(filtered_probs)
            return batch_next_token_ids, (
                None
                if capture_rows is None
                else _capture_sampling_mask(
                    filtered_probs, batch_next_token_ids, capture_rows
                )
            )

        if _TP_DRAW is not None and sampling_info.sampling_seed is None:
            # This sort-based fallback draws with torch.multinomial (device RNG), which
            # tp_deterministic_draws cannot key: refuse rather than diverge.
            raise RuntimeError(
                "SGLANG_TPU_SPEC_TARGET_TP_DETERMINISTIC reached the sort-based "
                "sampling fallback (device RNG); it needs "
                "SGLANG_TPU_ENABLE_BSEARCH_SAMPLING=1"
            )
        # Seeded (deterministic) sampling keeps the sort-based reference path.
        sample_result = top_k_top_p_min_p_sampling_from_probs_torch(
            probs,
            sampling_info.top_ks,
            sampling_info.top_ps,
            sampling_info.min_ps,
            sampling_info.need_min_p_sampling,
            sampling_info.sampling_seed,
            positions,
            return_filtered_probs=capture_rows is not None,
        )
        if capture_rows is None:
            return sample_result, None

        batch_next_token_ids, filtered_probs, token_ids, _ = sample_result
        return batch_next_token_ids, _capture_sampling_mask(
            filtered_probs, batch_next_token_ids, capture_rows, token_ids
        )
