"""DFlash drafter: one block forward, each draft read off the target lm_head on its own.

draft: d_j ~ softmax(lm_head(h_j) / T) independently per row, so q_j is that
       softmax; greedy drafts are the in-graph argmax (sample_draft_tokens_tpu).
DFlash2 instead walks its candidate selector (models/dflash2.py): q_j is the
       softmax over the K candidates of the row d_{j-1} selects, -inf elsewhere.

Not supported: LiLiCorr, Domino projector and trained mask embeddings
(mask_embedding.pt).
"""

from __future__ import annotations

import dataclasses
import os
from typing import cast

import torch
from torch import nn

from sglang.srt.lora.layers import unwrap_lora_layer
from sglang.srt.managers.cache_controller import BatchDoneCounter
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig
from sglang.srt.models.dflash import DFlash2DraftModel, DFlashDraftModel
from sglang.srt.models.dspark import (
    DSparkDraftModel,
    gather_and_crop_vocab,
    project_through_lm_head,
)
from sglang.srt.runtime_context import get_disagg, get_schedule, get_spec
from sglang.srt.speculative.dflash_utils import (
    DFlashDraftConfig,
    parse_dflash_draft_config,
)
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.models.dflash2 import (
    build_lattice,
)
from sglang_tpu.experimental.models.dflash2 import (
    sample_drafts as sample_dflash2_drafts,
)
from sglang_tpu.experimental.speculative.block_draft_worker import (
    DraftLattice,
    DraftSampler,
    DraftSampling,
    SampledDrafts,
    TpuBlockDraftWorker,
    target_input_embedding,
)
from sglang_tpu.experimental.speculative.draft_worker import TpuDraftWorker
from sglang_tpu.megakernels.dflash2_megakernel import (
    DFlash2Megakernel,
    is_dflash2_megakernel_enabled,
    resolve_simulate_mode,
)


class TpuDflashDraftWorker(TpuBlockDraftWorker):
    _reload_pools: tuple | None = None

    def __init__(self, target_runner: ModelRunner) -> None:
        super().__init__(target_runner)
        draft_model = self.model_runner.model
        if not isinstance(draft_model, DFlashDraftModel) or isinstance(
            draft_model, DSparkDraftModel
        ):
            raise TypeError(
                f"TpuDflashDraftWorker needs a dense DFlashDraftModel, got {type(draft_model)}."
            )
        draft_config = parse_dflash_draft_config(
            draft_hf_config=self.model_runner.model_config.hf_config
        )
        _check_supported(draft_model=draft_model, draft_config=draft_config)
        # ServerArgs resolves it from --speculative-dflash-block-size or the draft config.
        block_size = get_spec().speculative_num_draft_tokens
        assert block_size is not None
        # The grouped convs and the in-graph argmax index the block at this size.
        draft_model.set_block_size(block_size)
        self.num_drafts = block_size - 1
        self.block_width = block_size
        self.mask_token_id = _resolve_mask_token_id(
            draft_config=draft_config,
            target_vocab_size=target_runner.model_config.vocab_size,
        )
        self._dflash_model = draft_model
        self._reload_pools: tuple | None = None
        target_model = cast(nn.Module, target_runner.model)
        # Nemotron 3.5 drafts embed with their own checkpoint table.
        if not draft_model.is_nemotron_35_draft:
            embedding = target_input_embedding(target_model)
            if embedding is not None:
                draft_model.embed_tokens = embedding
        draft_model.lm_head = unwrap_lora_layer(target_model.lm_head)

    def alloc_memory_pool(
        self,
        memory_pool_config: MemoryPoolConfig | None = None,
        req_to_token_pool: ReqToTokenPool | None = None,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator | None = None,
    ) -> None:
        if not is_dflash2_megakernel_enabled():
            super().alloc_memory_pool(
                memory_pool_config=memory_pool_config,
                req_to_token_pool=req_to_token_pool,
                token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            )
            return
        assert memory_pool_config is not None and req_to_token_pool is not None
        if get_disagg().disaggregation_mode == "decode":
            # In PD decode, Raiden transfers prefill's draft KV into this pool
            # at the target SWA/full slots; keep the full configured geometry so
            # Raiden transfers land verbatim before DFlash2Megakernel ingests them.
            super().alloc_memory_pool(
                memory_pool_config=memory_pool_config,
                req_to_token_pool=req_to_token_pool,
                token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            )
        else:
            # The fused DFlash2 megakernel owns a unified per-request FP8 KV ring;
            # allocate only a minimal placeholder XLA draft pool so runner invariants
            # (init_attention_backends, retraction_draft_kv_pools) stay intact without
            # reserving gigabytes of unused XLA draft KV HBM.
            page_size = max(1, int(get_schedule().page_size))
            # TPU hybrid-SWA pool sizing enforces an 8-page minimum (2048 tokens at
            # page_size=256), which costs only ~2.5 MiB for 5-layer FP8 draft KV.
            min_tokens = max(8 * page_size, 2048)
            min_config = dataclasses.replace(
                memory_pool_config,
                max_total_num_tokens=min_tokens,
                full_max_total_num_tokens=(
                    min_tokens
                    if memory_pool_config.full_max_total_num_tokens is not None
                    else None
                ),
                swa_max_total_num_tokens=(
                    min_tokens
                    if memory_pool_config.swa_max_total_num_tokens is not None
                    else None
                ),
                dflash_draft_follows_swa=False,
            )
            TpuDraftWorker.alloc_memory_pool(
                self,
                memory_pool_config=min_config,
                req_to_token_pool=req_to_token_pool,
                token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            )
        max_reqs = int(req_to_token_pool.req_to_token.shape[0])
        self.dflash2_megakernel = DFlash2Megakernel.from_models(
            draft_model=self._dflash_model,
            target_model=cast(nn.Module, self._target_runner.model),
            mask_token_id=self.mask_token_id,
            max_reqs=max_reqs,
            block_verification=tpu_envs.SGLANG_TPU_SPEC_BLOCK_VERIFICATION.get(),
            simulate_mode=resolve_simulate_mode(),
        )

    def _resolve_reload_pools(self) -> tuple:
        candidates: list = []
        attn_backend = self.model_runner.attn_backend
        if attn_backend is not None:
            candidates.append(attn_backend.token_to_kv_pool)
        outer_pool = self.model_runner.token_to_kv_pool
        candidates.append(outer_pool)
        if isinstance(outer_pool, SWAKVPool):
            if outer_pool.swa_kv_pool is not None:
                candidates.append(outer_pool.swa_kv_pool)
            if outer_pool.full_kv_pool is not None:
                candidates.append(outer_pool.full_kv_pool)
        pools: list = []
        for pool in candidates:
            if pool is not None and not any(pool is existing for existing in pools):
                pools.append(pool)
        self._reload_pools = tuple(pools)
        return self._reload_pools

    def _wait_for_hicache_reload(self) -> None:
        # Direct draft-pool reads (e.g. DFlash2Megakernel PD ingest) bypass both
        # CompiledForwardShim and draft attention metadata init; hybrid HiCache
        # attaches BatchGateCounter to the inner draft SWA sub-pool, so wait and
        # drain deferred commits across every distinct outer and inner pool.
        pools = self._reload_pools
        if pools is None:
            pools = self._resolve_reload_pools()
        waited: list[BatchDoneCounter] | None = None
        for pool in pools:
            counter = pool.layer_transfer_counter
            if counter is not None:
                if isinstance(counter, BatchDoneCounter) and (
                    waited is None
                    or not any(counter is prev for prev in waited)
                ):
                    counter.wait()
                    if waited is None:
                        waited = [counter]
                    else:
                        waited.append(counter)
                pool.tpu_commit_pending_loads()

    def sample_drafts(
        self,
        *,
        block_hidden: torch.Tensor,
        bonus_tokens: torch.Tensor,
        draft_lattice: DraftLattice | None,
        sampler: DraftSampler,
        req_pool_indices: torch.Tensor,
    ) -> SampledDrafts:
        del req_pool_indices
        # Row 0 is the root; draft_hidden[:, j - 1] predicts d_j at position n + j.
        lm_head = self._dflash_model.lm_head
        assert lm_head is not None
        if isinstance(self._dflash_model, DFlash2DraftModel):
            if not isinstance(sampler, DraftSampling):
                raise TypeError(
                    "DFlash2 walks its lattice in one program; pass DraftSampling"
                )
            if draft_lattice is None:
                raise ValueError("DFlash2 samples from the draft graph's lattice")
            candidate_ids, scores = draft_lattice
            draft_tokens, q_logits, verify_tokens = sample_dflash2_drafts(
                candidate_ids,
                scores,
                bonus_tokens,
                sampler.temperatures,
                sampler.top_ks,
                sampler.rng_step,
                int(lm_head.org_vocab_size),
                dense=not sampler.target_candidates,
            )
            if sampler.target_candidates:
                return SampledDrafts(
                    draft_tokens, None, verify_tokens, (candidate_ids, q_logits)
                )
            return SampledDrafts(draft_tokens, q_logits, verify_tokens)
        block_hidden = block_hidden.view(-1, self.block_width, block_hidden.shape[-1])
        bs = block_hidden.shape[0]
        draft_hidden = block_hidden[:, 1:].reshape(bs * self.num_drafts, -1)
        with torch.no_grad():
            draft_logits = gather_and_crop_vocab(
                project_through_lm_head(draft_hidden, lm_head), lm_head
            ).view(bs, self.num_drafts, -1)
        draft_tokens = torch.stack(
            [sampler(draft_logits[:, j], j) for j in range(self.num_drafts)], dim=1
        )
        return SampledDrafts(draft_tokens, draft_logits, None)

    def warmup_draft_lattice(
        self, *, block_hidden: torch.Tensor, bonus_tokens: torch.Tensor
    ) -> DraftLattice | None:
        if not isinstance(self._dflash_model, DFlash2DraftModel):
            return None
        # Eager, warmup only: the same build_lattice the draft graph traces.
        with torch.no_grad():
            block_hidden = block_hidden.view(
                -1, self.block_width, block_hidden.shape[-1]
            )
            return build_lattice(self._dflash_model, block_hidden[:, 1:], bonus_tokens)


def _check_supported(
    *, draft_model: DFlashDraftModel, draft_config: DFlashDraftConfig
) -> None:
    # Core's TPU DFlash bypasses these silently; reject them instead.
    if draft_model.lilicorr is not None:
        raise NotImplementedError("TpuDflashDraftWorker does not support LiLiCorr.")
    if draft_config.is_domino:
        raise NotImplementedError("TpuDflashDraftWorker does not support Domino.")
    draft_model_path = get_spec().speculative_draft_model_path
    if draft_model_path is not None and os.path.exists(
        os.path.join(draft_model_path, "mask_embedding.pt")
    ):
        raise NotImplementedError(
            "TpuDflashDraftWorker does not merge mask_embedding.pt yet."
        )


def _resolve_mask_token_id(
    *, draft_config: DFlashDraftConfig, target_vocab_size: int
) -> int:
    # Core falls back to the tokenizer (and may grow it); the experimental path
    # needs the id pinned in the draft config, as DSpark does.
    mask_token_id = draft_config.mask_token_id
    if mask_token_id is None:
        raise NotImplementedError(
            "TpuDflashDraftWorker needs dflash_config.mask_token_id in the draft config."
        )
    if mask_token_id >= target_vocab_size:
        raise ValueError(
            f"DFlash mask_token_id={mask_token_id} is outside the target vocab "
            f"size {target_vocab_size}."
        )
    return mask_token_id
