"""DSpark drafter: the DFlash block plus a Markov head over the target lm_head.

draft: z_j = l_j + bias(d_{j-1}, h_j), d_0 = r, d_j ~ softmax(z_j / T), so
       q_j = softmax(z_j / T), with l_j = lm_head(h_j) the base logits.

As core DSparkWorkerV2, one drafter serves the dense DSparkDraftModel and the
DeepSeek-V4 MoE DeepseekV4ForCausalLMDSpark; the MoE draft keeps the target's
placement (draft_uses_compressed_kv_attention).

Not ported yet: the confidence verify budget (num_verify_drafts is always
gamma).
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.configs.draft_parallel import DraftTPExecution
from sglang.srt.lora.layers import unwrap_lora_layer
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark
from sglang.srt.models.dspark import DSparkDraftModel
from sglang.srt.runtime_context import get_spec
from sglang.srt.speculative.dspark_components.dspark_config import (
    draft_uses_compressed_kv_attention,
    resolve_runtime_config,
)
from sglang_tpu.experimental.speculative.block_draft_worker import (
    DraftLattice,
    DraftSampler,
    SampledDrafts,
    TpuBlockDraftWorker,
    target_input_embedding,
)


class TpuDsparkDraftWorker(TpuBlockDraftWorker):
    def __init__(self, target_runner: ModelRunner) -> None:
        super().__init__(target_runner)
        draft_model = self.model_runner.model
        if not isinstance(draft_model, (DSparkDraftModel, DeepseekV4ForCausalLMDSpark)):
            raise TypeError(
                f"TpuDsparkDraftWorker needs a DSpark draft, got {type(draft_model)}."
            )
        runtime_config = resolve_runtime_config(
            draft_hf_config=self.model_runner.model_config.hf_config,
            speculative_num_draft_tokens=get_spec().speculative_num_draft_tokens,
            target_vocab_size=target_runner.model_config.vocab_size,
        )
        # The draft graph's markov chain (sample_draft_tokens_tpu) uses the config gamma.
        if draft_model.gamma != runtime_config.gamma:
            raise ValueError(
                f"Draft config gamma={draft_model.gamma} != runtime gamma={runtime_config.gamma}."
            )
        self.num_drafts = runtime_config.gamma
        # Anchor drafts read all gamma rows, so the block drops the last mask row.
        self.block_width = (
            self.num_drafts if draft_model.sample_from_anchor else self.num_drafts + 1
        )
        self.mask_token_id = runtime_config.mask_token_id
        self._dspark_model = draft_model
        from sglang_tpu.models.deepseek_v41.fused_ep_op import (
            check_draft_fused_ep_engaged,
        )

        check_draft_fused_ep_engaged(draft_model)
        from sglang_tpu.models.deepseek_v41.draft_default_paths import check_engaged

        check_engaged(draft_model)
        from sglang_tpu.models.deepseek_v41 import draft_router_check

        # SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK: the counters ride
        # the draft's KV pool only.
        draft_router_check.bind_pool(self.model_runner.token_to_kv_pool)
        _attach_target_vocab(
            draft_model=draft_model,
            target_model=cast(nn.Module, target_runner.model),
            target_hf_text_config=target_runner.model_config.hf_text_config,
        )

    def _draft_tp_execution(self) -> DraftTPExecution:
        # As core DSparkWorkerV2: the MoE draft's stages gather over DP and run
        # the target's EP MoE, so it keeps the target placement.
        from sglang_tpu.models.deepseek_v41.fused_ep_op import (
            check_draft_fused_ep_layout,
        )

        execution = (
            DraftTPExecution.TARGET_LAYOUT
            if draft_uses_compressed_kv_attention()
            else super()._draft_tp_execution()
        )
        check_draft_fused_ep_layout(
            target_layout=execution is DraftTPExecution.TARGET_LAYOUT
        )
        return execution

    def sample_drafts(
        self,
        *,
        block_hidden: torch.Tensor,
        bonus_tokens: torch.Tensor,
        draft_lattice: DraftLattice | None,
        sampler: DraftSampler,
    ) -> SampledDrafts:
        del draft_lattice
        # Anchor drafts read all gamma rows; the rest drop the anchor row, so
        # draft_hidden[:, j - 1] predicts d_j at position n + j.
        bs = block_hidden.shape[0]
        draft_model = self._dspark_model
        draft_hidden = (
            block_hidden if draft_model.sample_from_anchor else block_hidden[:, 1:]
        )
        with torch.no_grad():
            base_logits, _ = draft_model.compute_base_logits(
                draft_hidden.reshape(bs * self.num_drafts, -1)
            )
        draft_tokens, draft_logits = draft_model.markov_head.sample_block(
            base_logits.view(bs, self.num_drafts, -1),
            first_prev_tokens=bonus_tokens,
            hidden_states=draft_hidden,
            sampler=sampler,
            collect_corrected=True,
        )
        return SampledDrafts(draft_tokens, draft_logits, None)


def _attach_target_vocab(
    *,
    draft_model: DSparkDraftModel | DeepseekV4ForCausalLMDSpark,
    target_model: nn.Module,
    target_hf_text_config: PretrainedConfig,
) -> None:
    """Share the target embedding and lm_head with the draft, as DSparkWorkerV2."""
    # HF configs carry this key only for muP targets; the draft trained on the folded head.
    draft_model.logits_mup_width_multiplier = target_hf_text_config.to_dict().get(
        "logits_mup_width_multiplier"
    )
    lm_head = unwrap_lora_layer(target_model.lm_head)
    embedding = target_input_embedding(target_model)
    if embedding is None:
        draft_model.lm_head = lm_head
        return
    draft_model.attach_shared_modules(embed_tokens=embedding, lm_head=lm_head)
