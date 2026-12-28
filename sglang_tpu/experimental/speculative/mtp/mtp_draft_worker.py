"""MTP drafter: the checkpoint's own next-token layer, one token per forward.

draft: h_1 = layer(fc(cat(norm(embed(t)), norm(target hidden)))) normed at the
       last committed row; each step feeds the previous token and the draft's
       own normed hidden; d_j ~ softmax(lm_head(h_j) / T) over the target vocab.
       A DSA checkpoint with index_share_for_mtp_iteration runs its indexer on
       the committed rows only; every step reuses the last committed row's top-k.

Not supported: draft trees (topk > 1).
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.configs.model_config import is_deepseek_dsa
from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.models.deepseek_nextn import DeepseekV3ForCausalLMNextN
from sglang.srt.models.dspark import gather_and_crop_vocab, project_through_lm_head
from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
from sglang.srt.runtime_context import get_parallel, get_spec
from sglang.srt.speculative.pp_draft_embedding import resolve_draft_embed_and_head
from sglang_tpu._logging import get_logger
from sglang_tpu.attention_pallas_mla_sparse import topk_row_width
from sglang_tpu.experimental.speculative.chain_draft_worker import (
    TpuChainDraftWorker,
)
from sglang_tpu.fp8_lm_head import TpuFp8LmHeadMethod
from sglang_tpu.mtp_fusion_proj import bind_oneshot_eh_proj_gather
from sglang_tpu.sampler import negotiate_distributed_argmax
from sglang_tpu.top_k import TpuVocabShard, distributed_argmax, oneshot_argmax_rank

logger = get_logger(__name__)

# Each reads the target hidden from spec_info.hidden_states and returns its own
# normed hidden, the logits input of its lm_head.
MTP_DRAFT_MODELS = (Qwen3_5ForCausalLMMTP, DeepseekV3ForCausalLMNextN)
_MtpDraftModel = Qwen3_5ForCausalLMMTP | DeepseekV3ForCausalLMNextN


class TpuMtpDraftWorker(TpuChainDraftWorker):
    def __init__(self, target_runner: ModelRunner) -> None:
        super().__init__(target_runner)
        draft_model = self.model_runner.model
        if not isinstance(draft_model, MTP_DRAFT_MODELS):
            raise TypeError(
                "TpuMtpDraftWorker needs one of "
                f"{[cls.__name__ for cls in MTP_DRAFT_MODELS]}, got {type(draft_model)}."
            )
        spec = get_spec()
        if spec.speculative_eagle_topk != 1:
            raise NotImplementedError(
                "TpuMtpDraftWorker drafts chains only; set --speculative-eagle-topk 1."
            )
        assert spec.speculative_num_steps is not None
        self.num_drafts = spec.speculative_num_steps
        # Both widths are the hidden size: the draft reads the target's final hidden.
        self.carry_size = int(draft_model.config.hidden_size)
        self.target_feature_size = self.carry_size
        self.dsa_seed_topk_width = _shared_dsa_topk_width(
            self.model_runner.model_config.hf_config
        )
        _share_target_vocab(draft_model=draft_model, target_runner=target_runner)
        # The fused draft is shared by all TP ranks, so shard bounds come from a rank buffer.
        draft_model.model.embed_tokens.lift_rank_to_input()
        self._draft_model = draft_model
        # Greedy fused drafts only need the argmax token per step; negotiate
        # distributed argmax on the draft LM head to replace 3x full-vocab
        # all-gathers with [world, bs, 2] pair gathers.
        self.greedy_distributed_argmax = negotiate_distributed_argmax(draft_model)
        # Every draft step and the draft commit gather eh_proj's [T, H / tp] column
        # shard: one-shot Pallas all-gather instead of XLA's (TP spanning the world).
        bind_oneshot_eh_proj_gather(draft_model)

    def first_draft_logits(self, carry: torch.Tensor) -> torch.Tensor:
        # The carry is the logits input the draft's final norm already produced.
        lm_head = self._draft_model.lm_head
        with torch.no_grad():
            return gather_and_crop_vocab(
                project_through_lm_head(carry, lm_head), lm_head
            )

    def first_draft_greedy_token(self, carry: torch.Tensor) -> torch.Tensor:
        # The carry is the logits input the draft's final norm already produced.
        lm_head = self._draft_model.lm_head
        logits_processor = self._draft_model.logits_processor
        parallel = get_parallel()
        group = (
            parallel.attn_tp_group
            if logits_processor.use_attn_tp_group
            else parallel.tp_group
        )
        with torch.no_grad():
            local_logits = project_through_lm_head(carry, lm_head)
            if logits_processor.logit_scale is not None:
                local_logits = local_logits * logits_processor.logit_scale
            _, ids = distributed_argmax(
                local_logits,
                TpuVocabShard.from_lm_head(lm_head),
                group=group,
                rank_input=oneshot_argmax_rank(lm_head),
            )
        return ids[:, 0].to(torch.int64)

    def target_tokens(self, draft_ids: torch.Tensor) -> torch.Tensor:
        return draft_ids

    def target_logits(self, draft_logits: torch.Tensor) -> torch.Tensor:
        return draft_logits


def _shared_dsa_topk_width(hf_config: PretrainedConfig) -> int | None:
    """Columns of the DSA top-k rows the draft steps share, or None when each
    step runs the draft's indexer."""
    # Read at the top level, where --json-model-override-args writes it, as core's
    # EAGLE worker and P/D seed relay read it.
    shares = getattr(hf_config, "index_share_for_mtp_iteration", False)
    if not (shares and is_deepseek_dsa(hf_config)):
        return None
    return topk_row_width(hf_config)


def _share_target_vocab(
    *, draft_model: _MtpDraftModel, target_runner: ModelRunner
) -> None:
    """Bind the target embedding and lm_head, as EAGLEWorkerV2.init_lm_head does for MTP."""
    target_model = cast(nn.Module, target_runner.model)
    model_config = target_runner.model_config
    embed, head = resolve_draft_embed_and_head(
        target_model=target_model,
        draft_model=draft_model,
        model_path=model_config.model_path,
        revision=model_config.revision,
        load_config=target_runner.load_config,
    )
    draft_model.set_embed_and_head(embed, head)
    _install_shared_fp8_lm_head(target_model=target_model, draft_model=draft_model)


def _install_shared_fp8_lm_head(
    *, target_model: nn.Module, draft_model: _MtpDraftModel
) -> None:
    """Install weight-only FP8 LM head on target and share its buffers onto draft."""
    target_lm_head = getattr(target_model, "lm_head", None)
    draft_lm_head = getattr(draft_model, "lm_head", None)
    if not isinstance(target_lm_head, ParallelLMHead) or draft_lm_head is None:
        return
    weight = getattr(target_lm_head, "weight", None)
    if (
        not isinstance(weight, torch.Tensor)
        or weight.ndim != 2
        or weight.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or getattr(draft_lm_head, "weight", None) is not weight
    ):
        return

    target_qm = getattr(target_lm_head, "quant_method", None)
    if not isinstance(target_qm, TpuFp8LmHeadMethod):
        if should_apply_lm_head_quant_method(target_lm_head, target_qm):
            return
        target_qm = TpuFp8LmHeadMethod(target_lm_head)
        target_lm_head.quant_method = target_qm

    if draft_lm_head is not target_lm_head:
        draft_lm_head.quant_method = target_qm
        draft_lm_head.register_buffer(
            "fp8_w8k", target_lm_head.fp8_w8k, persistent=False
        )
        draft_lm_head.register_buffer(
            "fp8_scale", target_lm_head.fp8_scale, persistent=False
        )
    logger.info(
        "Installed shared W8A16 FP8 LM head on target and MTP draft: "
        "weight=%s -> fp8_w8k=%s, fp8_scale=%s",
        tuple(weight.shape),
        tuple(target_lm_head.fp8_w8k.shape),
        tuple(target_lm_head.fp8_scale.shape),
    )
