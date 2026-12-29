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
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.models.deepseek_nextn import DeepseekV3ForCausalLMNextN
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.dspark import gather_and_crop_vocab, project_through_lm_head
from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
from sglang.srt.runtime_context import get_spec
from sglang.srt.speculative.pp_draft_embedding import resolve_draft_embed_and_head
from sglang_tpu.attention_pallas_mla_sparse import topk_row_width
from sglang_tpu.dp_greedy_argmax import (
    dp_greedy_argmax,
    dp_greedy_head_shard,
    dp_greedy_unsupported_reason,
)
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.speculative.chain_draft_worker import (
    TpuChainDraftWorker,
)

# Each reads the target hidden from spec_info.hidden_states and returns its own
# normed hidden, the logits input of its lm_head.
MTP_DRAFT_MODELS = (Qwen3_5ForCausalLMMTP, DeepseekV3ForCausalLMNextN)
_MtpDraftModel = Qwen3_5ForCausalLMMTP | DeepseekV3ForCausalLMNextN
# Draft-model buffer holding this DP rank's vocab rows of the shared head.
_DP_GREEDY_SHARD = "dp_greedy_head_shard"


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
        self._greedy_org_vocab = 0
        if tpu_envs.SGLANG_TPU_DP_GREEDY_LM_HEAD.get():
            self._attach_dp_greedy_head(draft_model)

    def _attach_dp_greedy_head(self, draft_model: _MtpDraftModel) -> None:
        if not isinstance(draft_model, DeepseekV3ForCausalLMNextN):
            raise ValueError(
                "SGLANG_TPU_DP_GREEDY_LM_HEAD: no hidden-only forward for "
                f"{type(draft_model).__name__}"
            )
        reason = dp_greedy_unsupported_reason(draft_model.lm_head)
        if reason is not None:
            raise ValueError(f"SGLANG_TPU_DP_GREEDY_LM_HEAD: {reason}")
        # A buffer, so the fused draft lifts each rank's shard as an input.
        draft_model.register_buffer(
            _DP_GREEDY_SHARD,
            dp_greedy_head_shard(draft_model.lm_head),
            persistent=False,
        )
        self._greedy_org_vocab = int(draft_model.lm_head.org_vocab_size)
        self.greedy_from_hidden = True

    def greedy_tokens(self, hidden: torch.Tensor) -> torch.Tensor:
        return dp_greedy_argmax(
            hidden,
            shard=getattr(self._draft_model, _DP_GREEDY_SHARD),
            org_vocab_size=self._greedy_org_vocab,
        )

    def draft_hidden(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        # The draft forward minus its logits processor, whose FULL capture stores this hidden.
        model = self._draft_model
        assert isinstance(model, DeepseekV3ForCausalLMNextN)
        return model.model(input_ids, positions, forward_batch)

    def first_draft_logits(self, carry: torch.Tensor) -> torch.Tensor:
        # The carry is the logits input the draft's final norm already produced.
        lm_head = self._draft_model.lm_head
        with torch.no_grad():
            return gather_and_crop_vocab(
                project_through_lm_head(carry, lm_head), lm_head
            )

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
    model_config = target_runner.model_config
    embed, head = resolve_draft_embed_and_head(
        target_model=cast(nn.Module, target_runner.model),
        draft_model=draft_model,
        model_path=model_config.model_path,
        revision=model_config.revision,
        load_config=target_runner.load_config,
    )
    draft_model.set_embed_and_head(embed, head)
