"""DSpark drafter: the DFlash block plus a Markov head over the target lm_head.

draft: z_j = l_j + bias(d_{j-1}, h_j), d_0 = r, d_j ~ softmax(z_j / T), so
       q_j = softmax(z_j / T), with l_j = lm_head(h_j) the base logits.

As core DSparkWorkerV2, one drafter serves the dense DSparkDraftModel and the
DeepSeek-V4 MoE DeepseekV4ForCausalLMDSpark; the MoE draft keeps the target's
placement (draft_uses_compressed_kv_attention). A SeededDsparkDraft keeps
per-request state, seeded after extend and commit.

Sampled drafts walk the whole block in one compiled program per batch bucket,
on hash_uniforms, so every TP rank draws the same drafts without a sync.

Not ported yet: the confidence verify budget (num_verify_drafts is always
gamma).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.configs.draft_parallel import DraftTPExecution
from sglang.srt.lora.layers import unwrap_lora_layer
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig
from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark
from sglang.srt.models.dspark import DSparkDraftModel
from sglang.srt.runtime_context import get_disagg, get_spec
from sglang.srt.speculative.dspark_components.dspark_config import (
    draft_uses_compressed_kv_attention,
    resolve_runtime_config,
)
from sglang_tpu.experimental.models.dspark import SeededDsparkDraft, markov_walk
from sglang_tpu.experimental.speculative.block_draft_worker import (
    DraftLattice,
    DraftSampler,
    DraftSampling,
    SampledDrafts,
    TpuBlockDraftWorker,
    target_input_embedding,
)
from sglang_tpu.experimental.speculative.spec_ops import (
    STREAM_DRAFT_STEPS,
    hash_uniforms,
    sample_tokens,
    verify_tokens_of,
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
        # Compiled on first use: the draft's tensors are complete once the target vocab is attached.
        self._sample_block: Callable | None = None
        from sglang_tpu.models.deepseek_v41.fused_ep_op import (
            check_draft_fused_ep_engaged,
        )

        check_draft_fused_ep_engaged(draft_model)
        self.seeds_draft_state = isinstance(draft_model, SeededDsparkDraft)
        if self.seeds_draft_state and get_disagg().disaggregation_mode != "null":
            raise NotImplementedError(
                "Per-request DSpark draft state does not cross the P/D handoff."
            )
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

    def alloc_memory_pool(
        self,
        memory_pool_config: MemoryPoolConfig | None = None,
        req_to_token_pool: ReqToTokenPool | None = None,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator | None = None,
    ) -> None:
        super().alloc_memory_pool(
            memory_pool_config=memory_pool_config,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
        )
        if self.seeds_draft_state:
            assert req_to_token_pool is not None
            self._dspark_model.ensure_propose_staging(
                req_to_token_pool.req_to_token.shape[0]
            )

    def seed_draft_state(
        self,
        *,
        target_hidden: torch.Tensor,
        last_rows: torch.Tensor,
        stride: int,
        req_pool_indices: torch.Tensor,
    ) -> None:
        self._dspark_model.seed_propose_state(
            target_hidden=target_hidden,
            last_rows=last_rows,
            stride=stride,
            req_pool_indices=req_pool_indices,
        )

    def sample_drafts(
        self,
        *,
        block_hidden: torch.Tensor,
        bonus_tokens: torch.Tensor,
        draft_lattice: DraftLattice | None,
        sampler: DraftSampler,
        req_pool_indices: torch.Tensor,
    ) -> SampledDrafts:
        del draft_lattice
        if not isinstance(sampler, DraftSampling):
            raise TypeError("DSpark walks its block in one program; pass DraftSampling")
        if self._sample_block is None:
            model, width = self._dspark_model, self.block_width
            seeded = self.seeds_draft_state

            def sample_block(
                block_hidden,
                bonus_tokens,
                req_pool_indices,
                temperatures,
                top_ks,
                rng_step,
            ):
                if seeded:
                    model.stage_propose_rows(req_pool_indices)
                try:
                    return sample_block_drafts(
                        model,
                        block_hidden.view(-1, width, block_hidden.shape[-1]),
                        bonus_tokens,
                        temperatures,
                        top_ks,
                        rng_step,
                    )
                finally:
                    if seeded:
                        model.stage_propose_rows(None)

            self._sample_block = self._compile_policy().compile_draft_op(sample_block)
        draft_tokens, draft_logits, verify_tokens = self._sample_block(
            block_hidden,
            bonus_tokens,
            req_pool_indices,
            sampler.temperatures,
            sampler.top_ks,
            sampler.rng_step,
        )
        return SampledDrafts(draft_tokens, draft_logits, verify_tokens)


def sample_block_drafts(
    model: DSparkDraftModel | DeepseekV4ForCausalLMDSpark,
    block_hidden: torch.Tensor,
    bonus_tokens: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    rng_step: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sampled drafts [pbs, gamma], the float32 step logits q was drawn from, and the
    flat verify tokens, from the [pbs, width, H] block; top_k <= 1 rows take the argmax."""
    # Anchor drafts read all gamma rows; the rest drop the anchor row, so
    # draft_hidden[:, j - 1] predicts d_j at position n + j.
    draft_hidden = block_hidden if model.sample_from_anchor else block_hidden[:, 1:]
    bs, gamma = draft_hidden.shape[:2]
    base_logits, _ = model.compute_base_logits(draft_hidden.reshape(bs * gamma, -1))

    def sampler(step_logits: torch.Tensor, step: int) -> torch.Tensor:
        uniforms = hash_uniforms(
            rng_step, STREAM_DRAFT_STEPS + step, tuple(step_logits.shape)
        )
        return sample_tokens(step_logits, temperatures, top_ks, uniforms)

    draft_tokens, draft_logits = markov_walk(
        model.markov_head,
        base_logits.view(bs, gamma, -1),
        first_prev_tokens=bonus_tokens,
        hidden_states=draft_hidden,
        sampler=sampler,
        collect_corrected=True,
    )
    # float32: verify's acceptance reads q in float32, so no eager cast follows.
    return (
        draft_tokens,
        draft_logits.float(),
        verify_tokens_of(bonus_tokens, draft_tokens),
    )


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
