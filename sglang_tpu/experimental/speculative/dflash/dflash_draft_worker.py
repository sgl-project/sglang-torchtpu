"""DFlash drafter: one block forward, each draft read off the target lm_head on its own.

draft: d_j ~ softmax(lm_head(h_j) / T) independently per row, so q_j is that
       softmax; greedy drafts are the in-graph argmax (sample_draft_tokens_tpu).
DFlash2 instead walks its candidate selector (models/dflash2.py): q_j is the
       softmax over the K candidates of the row d_{j-1} selects, -inf elsewhere.

Not supported: LiLiCorr, Domino projector and trained mask embeddings
(mask_embedding.pt).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import cast

import torch
from torch import nn

from sglang.srt.lora.layers import unwrap_lora_layer
from sglang.srt.managers.cache_controller import BatchDoneCounter
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.models.dflash import DFlash2DraftModel, DFlashDraftModel
from sglang.srt.models.dspark import (
    DSparkDraftModel,
    gather_and_crop_vocab,
    project_through_lm_head,
)
from sglang.srt.runtime_context import get_disagg, get_parallel, get_spec
from sglang.srt.speculative.dflash_utils import (
    DFlashDraftConfig,
    parse_dflash_draft_config,
)
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental import pd_decode_draft_prefill
from sglang_tpu.experimental.models.dflash2 import (
    build_lattice,
    draft_from_candidates,
)
from sglang_tpu.experimental.models.dflash2 import (
    sample_drafts as sample_dflash2_drafts,
)
from sglang_tpu.experimental.speculative.block_draft_worker import (
    DraftLattice,
    DraftSampler,
    DraftSampling,
    DraftStep,
    SampledDrafts,
    TpuBlockDraftWorker,
    target_input_embedding,
)
from sglang_tpu.experimental.speculative.spec_ops import select_block_step
from sglang_tpu.experimental.speculative.spec_types import (
    TpuSpecVerifyInput,
    VerifyRows,
)
from sglang_tpu.experimental.speculative.spec_utils import pad_rows, padded_h2d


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
        self.draft_megakernel, self.fused_kv_writer = _step_kernel_flags(
            draft_model=draft_model, draft_config=draft_config
        )
        # ServerArgs resolves it from --speculative-dflash-block-size or the draft config.
        block_size = get_spec().speculative_num_draft_tokens
        assert block_size is not None
        if self.draft_megakernel or self.fused_kv_writer:
            from sglang_tpu.megakernels.dflash_megakernel.torch_ops import (
                max_draft_requests,
            )

            self.step_kernel_max_requests = max_draft_requests(block_size)
        self._draft_step_op: Callable[..., DraftStep] | None = None
        # The last uploaded window plan; it changes when a request crosses a page.
        self._window_plan_cpu: torch.Tensor | None = None
        self._window_plan_dev: torch.Tensor | None = None
        # Distinct draft KV pools checked for HiCache reload waits/commits on draft_step.
        self._reload_pools: tuple | None = None
        # The grouped convs and the in-graph argmax index the block at this size.
        draft_model.set_block_size(block_size)
        self.num_drafts = block_size - 1
        self.block_width = block_size
        self.mask_token_id = _resolve_mask_token_id(
            draft_config=draft_config,
            target_vocab_size=target_runner.model_config.vocab_size,
        )
        self._dflash_model = draft_model
        target_model = cast(nn.Module, target_runner.model)
        # Nemotron 3.5 drafts embed with their own checkpoint table.
        if not draft_model.is_nemotron_35_draft:
            embedding = target_input_embedding(target_model)
            if embedding is not None:
                draft_model.embed_tokens = embedding
        draft_model.lm_head = unwrap_lora_layer(target_model.lm_head)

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

    def _install_step_kernels(self) -> None:
        if not (self.draft_megakernel or self.fused_kv_writer):
            return
        from sglang_tpu.megakernels.dflash_megakernel.torch_ops import (
            DFlashMegakernel,
        )

        if self.full_to_swa is None:
            raise NotImplementedError(
                "The DFlash step kernels need the draft KV in the SWA sub-pool "
                "(a windowed draft in an SWAKVPool)."
            )
        if self.model_runner.req_to_token_pool.req_to_token.device.type != "cpu":
            raise NotImplementedError(
                "The DFlash step kernels build the draft window table from the "
                "host-resident req_to_token (SGLANG_TPU_REQ_TO_TOKEN_ON_HOST=1)."
            )
        # Under overlap the device length leads the host's by at most one verify window.
        self._dflash_model.dflash_megakernel = DFlashMegakernel.from_model(
            self._dflash_model,
            kv_pool=self.draft_kv_pool(),
            host_len_slack=self.block_width,
        )

    def build_draft_step(self, *, plan_maps: int, num_verify_rows: int) -> None:
        from sglang_tpu.megakernels.dflash_megakernel.torch_ops import draft_block

        model = self._dflash_model
        kv_pool = self.draft_kv_pool()
        mask_token_id, width = self.mask_token_id, self.block_width

        def draft_step(
            verify_plan: torch.Tensor,
            seq_lens: torch.Tensor,
            bonus_tokens: torch.Tensor,
            live_mask: torch.Tensor,
            rng_step: torch.Tensor,
            window_plan: torch.Tensor,
            temperatures: torch.Tensor,
            top_ks: torch.Tensor,
        ) -> DraftStep:
            step = select_block_step(
                verify_plan,
                plan_maps,
                seq_lens,
                num_verify_rows,
                bonus_tokens,
                live_mask,
                mask_token_id,
                width,
                rng_step,
            )
            inputs = step.draft_inputs
            candidate_ids, unary_logits, draft_hidden = draft_block(
                model,
                input_ids=inputs.input_ids,
                positions=inputs.positions,
                post_block_lens=inputs.seq_lens,
                window_plan=window_plan,
                kv_bufs=kv_pool.kv_buffer,
            )
            drafts = draft_from_candidates(
                model,
                candidate_ids=candidate_ids,
                unary_logits=unary_logits,
                draft_hidden=draft_hidden,
                bonus_tokens=bonus_tokens,
                temperatures=temperatures,
                top_ks=top_ks,
                rng_step=rng_step,
            )
            # Materialize first_cache_locs contiguously inside the compiled step so
            # torch_tpu does not launch a separate force_strides program at b >= 2.
            rows = tuple(
                VerifyRows(
                    positions=r.positions,
                    cache_locs=r.cache_locs,
                    flat_positions=r.flat_positions,
                    flat_cache_locs=r.flat_cache_locs,
                    first_cache_locs=r.first_cache_locs.clone(
                        memory_format=torch.contiguous_format
                    ),
                )
                for r in step.rows
            )
            return DraftStep(
                rows=rows,
                next_rng_step=step.next_rng_step,
                draft_tokens=drafts.draft_tokens,
                candidate_ids=drafts.candidate_ids,
                candidate_logits=drafts.candidate_logits,
                verify_tokens=drafts.verify_tokens,
            )

        self._draft_step_op = self.compile_step_op(draft_step)

    def _resolve_reload_pools(self) -> tuple:
        """Distinct draft KV pools whose HiCache reload gates draft_step must wait on."""
        pools: list = []
        for pool in (
            self.model_runner.attn_backend.token_to_kv_pool,
            self.model_runner.token_to_kv_pool,
            self.draft_kv_pool(),
        ):
            if not any(pool is existing for existing in pools):
                pools.append(pool)
        self._reload_pools = tuple(pools)
        return self._reload_pools

    def _wait_for_hicache_reload(self) -> None:
        """Gate the draft megakernel on HiCache DMA reloads and deferred commits.

        The megakernel bypasses both CompiledForwardShim (whose reload wait only
        checks the outer pool) and the draft attention backend's metadata init.
        Hybrid HiCache attaches BatchGateCounter to the inner draft SWA sub-pool,
        so wait and drain across both the outer pool and the inner draft KV pool.
        """
        pools = self._reload_pools
        if pools is None:
            pools = self._resolve_reload_pools()
        waited: BatchDoneCounter | None = None
        for pool in pools:
            counter = pool.layer_transfer_counter
            if counter is not None:
                if counter is not waited and isinstance(counter, BatchDoneCounter):
                    counter.wait()
                    waited = counter
                pool.tpu_commit_pending_loads()

    def draft_step(
        self,
        *,
        verify_plan: torch.Tensor,
        seq_lens: torch.Tensor,
        bonus_tokens: torch.Tensor,
        live_mask: torch.Tensor,
        rng_step: torch.Tensor,
        window_plan: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor,
    ) -> DraftStep:
        if self._draft_step_op is None:
            raise RuntimeError("build_draft_step must run before draft_step.")
        self._wait_for_hicache_reload()
        with torch.no_grad():
            return self._draft_step_op(
                verify_plan=verify_plan,
                seq_lens=seq_lens,
                bonus_tokens=bonus_tokens,
                live_mask=live_mask,
                rng_step=rng_step,
                window_plan=window_plan,
                temperatures=temperatures,
                top_ks=top_ks,
            )

    def window_plan(self, verify_input: TpuSpecVerifyInput) -> torch.Tensor:
        from sglang_tpu.megakernels.dflash_megakernel.torch_ops import (
            draft_window_plan,
        )

        full_to_swa = self.full_to_swa
        assert full_to_swa is not None
        geometry = self._dflash_model.dflash_megakernel.geometry
        bs = verify_input.seq_lens_cpu.shape[0]
        padded_bs = verify_input.req_pool_indices_cpu.shape[0]
        plan = pad_rows(
            draft_window_plan(
                req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                full_to_swa=full_to_swa,
                req_pool_indices=verify_input.req_pool_indices_cpu[:bs],
                seq_lens=verify_input.seq_lens_cpu,
                window=geometry.window,
                page_size=geometry.page_size,
                pages_per_req=geometry.pages_per_req,
                num_pool_pages=int(self.draft_kv_pool().kv_buffer[0].shape[0]),
            ),
            padded_bs,
        )
        cached = self._window_plan_cpu
        if (
            cached is None
            or cached.shape != plan.shape
            or not torch.equal(cached, plan)
        ):
            self._window_plan_cpu = plan
            self._window_plan_dev = padded_h2d(
                plan, padded_bs, self.model_runner.device
            )
        assert self._window_plan_dev is not None
        return self._window_plan_dev

    def fused_write_draft_kv(
        self,
        *,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        cache_loc_2d: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> torch.Tensor:
        from sglang_tpu.megakernels.dflash_megakernel.torch_ops import write_draft_kv

        return write_draft_kv(
            self._dflash_model,
            target_hidden=target_hidden,
            positions=positions,
            cache_loc_2d=cache_loc_2d,
            commit_lens=commit_lens,
            kv_pool=self.draft_kv_pool(),
        )


def _step_kernel_flags(
    *, draft_model: DFlashDraftModel, draft_config: DFlashDraftConfig
) -> tuple[bool, bool]:
    """(draft megakernel, fused KV writer) as set, after rejecting what they do not serve."""
    draft_megakernel = tpu_envs.SGLANG_TPU_DFLASH_DRAFT_MEGAKERNEL.get()
    fused_kv_writer = tpu_envs.SGLANG_TPU_DFLASH_FUSED_KV_WRITER.get()
    if tpu_envs.SGLANG_TPU_DFLASH_FUSED_HEAD_TOPK.get() != draft_megakernel:
        raise NotImplementedError(
            "SGLANG_TPU_DFLASH_FUSED_HEAD_TOPK is the draft megakernel's candidate "
            "tail: set it together with SGLANG_TPU_DFLASH_DRAFT_MEGAKERNEL."
        )
    if not (draft_megakernel or fused_kv_writer):
        return False, False
    parallel = get_parallel()
    disagg_mode = get_disagg().disaggregation_mode
    unsupported = {
        "a tensor-parallel size other than 8": parallel.tp_size != 8,
        "DP attention": parallel.attn_dp_enabled,
        "pipeline parallelism": parallel.pp_size > 1,
        "decode context parallelism": parallel.attn_dcp_size > 1,
        "P/D prefill": disagg_mode == "prefill",
        "P/D decode-side draft prefill (SGLANG_TPU_PD_DECODE_DRAFT_PREFILL)": (
            disagg_mode == "decode" and pd_decode_draft_prefill()
        ),
        "the draft KV ring (SGLANG_TPU_DFLASH_DRAFT_KV_RING)": (
            tpu_envs.SGLANG_TPU_DFLASH_DRAFT_KV_RING.get()
        ),
        "a draft without fp8 weight-only linears (SGLANG_TPU_DFLASH_FP8_DRAFT)": (
            not tpu_envs.SGLANG_TPU_DFLASH_FP8_DRAFT.get()
        ),
        "an MLA draft": draft_config.is_mla,
        "a draft other than DFlash2": not isinstance(draft_model, DFlash2DraftModel),
    }
    rejected = [name for name, hit in unsupported.items() if hit]
    if rejected:
        raise NotImplementedError(
            "SGLANG_TPU_DFLASH_DRAFT_MEGAKERNEL / SGLANG_TPU_DFLASH_FUSED_KV_WRITER "
            f"do not support {', '.join(rejected)}."
        )
    return draft_megakernel, fused_kv_writer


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
