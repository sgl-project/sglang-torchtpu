"""Block-parallel drafting (DFlash, DSpark) on the TpuSpecWorker interface.

draft:  one parallel draft forward of the block [r, m, ..., m] (m = mask token)
        over the draft context KV gives hidden h_1..h_gamma; the drafter turns
        them into d, q (TpuBlockDraftWorker.sample_drafts).
verify: shared TpuSpecWorker.verify over [r, d_1, ..., d_gamma].
commit: project target features of the committed rows into the draft context
        KV; root := bonus.
extend: target forward on new prompt tokens, inject every row's target feature
        into the draft context KV, root := first sampled token.
"""

from __future__ import annotations

import functools
import itertools
from collections.abc import Callable

import torch

from sglang.srt.compilation.compiled_op import warmup_compiled_op
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    LogitsOutputMode,
    PPProxyTensors,
)
from sglang.srt.runtime_context import get_disagg, get_parallel, get_spec
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.base_spec_worker import HiCacheDraftPlan
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.draft_worker_common import make_draft_block_spec_info
from sglang.srt.speculative.ragged_verify import (
    RaggedVerifyMode,
    read_ragged_verify_mode,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite
from sglang.srt.speculative.spec_utils import (
    SIMULATE_ACC_METHOD,
    sample_simulated_acc_len,
)
from sglang_tpu.compilation.decoder_compile_policy import DecoderTpuCompilePolicy
from sglang_tpu.compilation.recompilation_checker import (
    snapshot_recompilation_baseline,
)
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.sampling.sampling_batch_info import is_host_padded
from sglang_tpu.experimental.speculative.base_spec_worker import (
    TpuSpecWorker,
    _sampled_row_filters,
)
from sglang_tpu.experimental.speculative.block_draft_worker import (
    DraftLattice,
    DraftSampling,
    SampledDrafts,
    TpuBlockDraftWorker,
)
from sglang_tpu.experimental.speculative.block_info import HostPaddedBlockDraftInput
from sglang_tpu.experimental.speculative.dflash.dflash_draft_worker import (
    TpuDflashDraftWorker,
)
from sglang_tpu.experimental.speculative.draft_forward import forward_draft_rows
from sglang_tpu.experimental.speculative.draft_kv_retention import (
    CachePublishing,
    batch_extend_requests,
    retained_extend_rows,
    retention_for_cache,
    selects_retained_extend_rows,
)
from sglang_tpu.experimental.speculative.dspark.dspark_draft_worker import (
    TpuDsparkDraftWorker,
)
from sglang_tpu.experimental.speculative.spec_ops import (
    TARGET_CANDIDATES,
    build_draft_block_inputs,
    pad_state_rows,
    select_block_step,
    select_verify_rows,
)
from sglang_tpu.experimental.speculative.spec_types import (
    AcceptResult,
    BucketState,
    CommitResult,
    DraftBlockInputs,
    DraftResult,
    SpecState,
    TpuSpecVerifyInput,
    VerifyRows,
)
from sglang_tpu.experimental.speculative.spec_utils import (
    pad_rows,
    padded_h2d,
    prompt_positions,
)
from sglang_tpu.megakernels.dflash2_megakernel import is_dflash2_megakernel_enabled
from sglang_tpu.sampler import distributed_top_k_candidate_width_for_model

_DRAFT_WORKER_CLS: dict[SpeculativeAlgorithm, type[TpuBlockDraftWorker]] = {
    SpeculativeAlgorithm.DFLASH: TpuDflashDraftWorker,
    SpeculativeAlgorithm.DSPARK: TpuDsparkDraftWorker,
}


def committed_verify_ids(
    bonus_tokens: torch.Tensor, accept_tokens: torch.Tensor
) -> torch.Tensor:
    """[pbs, N + 2] tokens whose first accept_lens columns are the committed verify rows.

    The verify window is [r, d_1..d_N]; the committed prefix is r and the correct
    drafts, which accept_tokens holds first (then the new bonus, -1 padded).
    """
    return torch.cat([bonus_tokens.view(-1, 1), accept_tokens.clamp_min(0)], dim=1)


class TpuBlockSpecWorker(TpuSpecWorker):
    # select_step_rows' outputs for the step in flight, consumed by draft and commit.
    # Class-level defaults so test stand-ins that bypass __init__ read None.
    _step_draft_inputs: DraftBlockInputs | None = None
    _step_swa_rows: VerifyRows | None = None
    _step_next_rng_step: torch.Tensor | None = None

    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        nccl_port: int,
        target_worker: TpModelWorker,
    ) -> None:
        # The scheduler passes these to every spec worker; the draft reuses the target's.
        del server_args, gpu_id, nccl_port
        if read_ragged_verify_mode() is not RaggedVerifyMode.STATIC:
            raise NotImplementedError(
                "TpuBlockSpecWorker only supports SGLANG_RAGGED_VERIFY_MODE=static."
            )
        target_runner = target_worker.model_runner
        self._spec_algorithm = target_runner.spec_algorithm
        draft_worker = _DRAFT_WORKER_CLS[self._spec_algorithm](target_runner)
        super().__init__(target_worker, draft_worker, draft_worker.num_drafts)
        # prepare_for_decode gathers the verify window and KV reserve at this width.
        if get_spec().speculative_num_draft_tokens != self.num_verify_rows:
            raise ValueError(
                f"speculative_num_draft_tokens={get_spec().speculative_num_draft_tokens} "
                f"must equal gamma + 1 = {self.num_verify_rows}."
            )
        self._block_draft_worker = draft_worker
        self._draft_runner = draft_worker.model_runner
        self._mask_token_id = draft_worker.mask_token_id
        self._draft_block_width = draft_worker.block_width
        self._draft_block_spec_info = make_draft_block_spec_info(
            draft_token_num=self._draft_block_width, device=self.device
        )
        self._step_draft_inputs = None
        self._step_swa_rows = None
        self._step_next_rng_step = None

    def _build_hicache_draft_plan(self) -> HiCacheDraftPlan:
        # The ring holds no prefix and spans no target locs: nothing to back up.
        if self._block_draft_worker.kv_ring is not None:
            return HiCacheDraftPlan()
        if self._block_draft_worker.dflash2_megakernel is not None:
            # Under PD decode DRAM offload, Decode's host RAM stores Prefill's
            # offloaded windowed draft KV (PoolName.DRAFT_SWA) even though the
            # megakernel reads its internal ring during decode steps. Expose
            # the Raiden ingress draft pool so pd_decode_swa_hicache builds the
            # matching DRAFT_SWA host pool.
            if not (
                get_disagg().disaggregation_mode == "decode"
                and tpu_envs.SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM.get()
            ):
                return HiCacheDraftPlan()
        plan = super()._build_hicache_draft_plan()
        draft_cfg = getattr(getattr(self, "_draft_runner", None), "model_config", None)
        if draft_cfg is not None:
            for pool in getattr(plan, "device_pools", ()) or ():
                if pool is not None:
                    pool._draft_model_config = draft_cfg
                    swa_pool = getattr(pool, "swa_kv_pool", None)
                    if swa_pool is not None:
                        swa_pool._draft_model_config = draft_cfg
        return plan

    def _check_supported(
        self, *, batch: ScheduleBatch, pp_proxy_tensors: PPProxyTensors | None
    ) -> None:
        super()._check_supported(batch=batch, pp_proxy_tensors=pp_proxy_tensors)
        if self._block_draft_worker.dflash2_megakernel is None:
            return
        sampling_info = batch.sampling_info
        if sampling_info is None or sampling_info.is_all_greedy:
            return
        filters = _sampled_row_filters(sampling_info)
        if not filters["target_candidates"]:
            raise NotImplementedError(
                "SGLANG_TPU_DFLASH2_MEGAKERNEL supports greedy and sampled requests "
                f"with top_p == 1.0, min_p == 0.0, and top_k <= {TARGET_CANDIDATES}."
            )

    def init_cuda_graphs(self) -> None:
        super().init_cuda_graphs()
        mk = self._block_draft_worker.dflash2_megakernel
        if mk is not None:
            if get_disagg().disaggregation_mode == "decode":
                from sglang_tpu.experimental import register_pd_dflash2_mk_seeder

                register_pd_dflash2_mk_seeder(self.seed_dflash2_megakernel_from_pd)
                draft_kv_bufs, is_sal, page_size = self._pd_draft_kv_info()
                token_buckets: tuple[int, ...] = ()
                if tpu_envs.SGLANG_TPU_HYBRID_DECODE_LOCAL_PREFILL.get():
                    compile_policy = self.target_worker.model_runner.compile_policy
                    assert isinstance(compile_policy, DecoderTpuCompilePolicy)
                    assert compile_policy.t_bucketer is not None
                    token_buckets = tuple(compile_policy.t_bucketer.buckets)
                mk.warmup(
                    batch_buckets=self._bucket_sizes(),
                    verify_widths=tuple(self.verify_widths()),
                    token_buckets=token_buckets,
                    rng_step=self._rng_step,
                    pd_draft_kv_bufs=draft_kv_bufs,
                    pd_draft_is_sal=is_sal,
                    pd_draft_page_size=page_size,
                )
            else:
                compile_policy = self.target_worker.model_runner.compile_policy
                assert isinstance(compile_policy, DecoderTpuCompilePolicy)
                assert compile_policy.t_bucketer is not None
                mk.warmup(
                    batch_buckets=self._bucket_sizes(),
                    verify_widths=tuple(self.verify_widths()),
                    token_buckets=tuple(compile_policy.t_bucketer.buckets),
                    rng_step=self._rng_step,
                )
            self._snapshot_warm_baseline()
            return
        # Under PP (pp_size > 1), TpuBlockSpecWorker only runs on the last stage
        # of a non-decode (PD prefill) server, which projects extend draft KV and
        # never drafts or samples speculative blocks. Scope this skip strictly to
        # pp_size > 1 and disaggregation_mode != "decode" so PP prefill avoids
        # single-stage decode compilations and unsharded-lm_head draft-sampling
        # HBM spikes on the last stage, while keeping all pp_size == 1 (TP /
        # monolithic) and decode paths completely unchanged.
        is_pp_non_decode = (
            get_parallel().pp_size > 1 and get_disagg().disaggregation_mode != "decode"
        )
        if not is_pp_non_decode:
            self._warmup_draft_block_inputs()
            if self._sampled_drafts:
                self._warmup_draft_sampling()
        self._warmup_extend_draft_inputs()
        if self._block_draft_worker.seeds_draft_state:
            self._warmup_draft_state()
        # The base snapshot ran before these block-draft warmups.
        snapshot_recompilation_baseline()

    def step(
        self,
        batch: ScheduleBatch,
        bucket: BucketState,
        verify_input: TpuSpecVerifyInput,
        *,
        grammar_barrier: Callable[[], None] | None = None,
    ) -> tuple[CommitResult, LogitsProcessorOutput, AcceptResult]:
        mk = self._block_draft_worker.dflash2_megakernel
        if mk is None:
            return super().step(
                batch, bucket, verify_input, grammar_barrier=grammar_barrier
            )
        rows = self.select_step_rows(bucket, verify_input)
        state = bucket.state
        verify_tokens = mk.build_verify_tokens(
            bonus_tokens=state.bonus_tokens,
            req_pool_indices=state.req_pool_indices,
            gamma=self.num_drafts,
        )
        spec_info = self.make_verify_input(
            batch=batch, verify_tokens=verify_tokens, rows=rows
        )
        logits_output = self._forward_target_verify(
            batch=batch,
            bucket_state=state,
            verify_tokens=verify_tokens,
            rows=rows,
            verify_input=verify_input,
            spec_info=spec_info,
            logits_output_mode=LogitsOutputMode.FULL_VOCAB,
        )
        target_hidden = logits_output.last_hidden_states
        aux_hidden = logits_output.hidden_states
        if target_hidden is None or aux_hidden is None:
            raise RuntimeError(
                "SGLANG_TPU_DFLASH2_MEGAKERNEL requires target verify to return "
                "last_hidden_states and captured aux hidden_states."
            )
        sim_accept_len = 0
        if self._simulate_acc_len > 0:
            sim_accept_len = sample_simulated_acc_len(
                self._simulate_acc_len, SIMULATE_ACC_METHOD, self.num_verify_rows
            )
        live_bs = int(verify_input.seq_lens_cpu.shape[0])
        accept, self._rng_step, kv_fence_tail = mk.step(
            target_hidden=target_hidden,
            aux_hidden=aux_hidden,
            req_pool_indices=state.req_pool_indices,
            req_pool_indices_cpu=verify_input.req_pool_indices_cpu,
            live_bs=live_bs,
            seq_lens=state.seq_lens,
            live_mask=bucket.live_mask,
            q=self.num_verify_rows,
            temperatures=bucket.temperatures if self._sampled_drafts else None,
            top_ks=bucket.top_ks if self._sampled_drafts else None,
            rng_step=self._rng_step,
            sim_accept_len=sim_accept_len,
        )
        # Keep post-norm hidden off CPU: only the scheduler result tokens leave device.
        logits_output.last_hidden_states = None
        self._check_rank_agreement(accept)
        if self._target_has_linear_attn:
            self._commit_linear_attn_states(
                batch=batch,
                accept=accept,
                pre_verify_lens=state.seq_lens,
                verify_input=verify_input,
            )
        ngram = self.target_worker.model_runner.ngram_embedding_manager
        if ngram.engram_hasher is not None:
            ngram.update_after_verify(
                verify_ids_2d=committed_verify_ids(
                    state.bonus_tokens, accept.accept_tokens
                ),
                req_pool_indices=state.req_pool_indices,
                commit_lens=accept.accept_lens,
            )
        next_state = SpecState(
            bonus_tokens=accept.bonus_tokens,
            seq_lens=accept.next_seq_lens,
            req_pool_indices=state.req_pool_indices,
        )
        return (
            CommitResult(state=next_state, kv_fence_tail=kv_fence_tail),
            logits_output,
            accept,
        )

    def draft(
        self,
        batch: ScheduleBatch,
        bucket: BucketState,
        rows: VerifyRows,
        verify_input: TpuSpecVerifyInput,
    ) -> DraftResult:
        del batch
        state = bucket.state
        bs = state.seq_lens.shape[0]
        block_hidden, graph_draft_tokens, draft_lattice = self._forward_draft_block(
            state=state,
            live_mask=bucket.live_mask,
            rows=self._draft_kv_rows(rows, verify_input, state.seq_lens),
            verify_input=verify_input,
        )
        # No confidence budget yet: every bucket verifies all gamma drafts.
        num_verify_drafts = self._all_drafts[bs]
        temperatures, top_ks = bucket.temperatures, bucket.top_ks
        if temperatures is None or top_ks is None or not self._sampled_drafts:
            # The draft graph already drafted greedily (sample_draft_tokens_tpu).
            return DraftResult(
                draft_tokens=self._sync_greedy_drafts(graph_draft_tokens),
                draft_logits=None,
                num_verify_drafts=num_verify_drafts,
            )
        sampled = self._sample_draft_block(
            block_hidden,
            state.bonus_tokens,
            draft_lattice,
            temperatures,
            top_ks,
            state.req_pool_indices,
            target_candidates=bucket.target_candidates,
        )
        return DraftResult(
            draft_tokens=sampled.draft_tokens,
            draft_logits=sampled.draft_logits,
            num_verify_drafts=num_verify_drafts,
            verify_tokens=sampled.verify_tokens,
            draft_candidates=sampled.draft_candidates,
        )

    def _sample_draft_block(
        self,
        block_hidden: torch.Tensor,
        bonus_tokens: torch.Tensor,
        draft_lattice: DraftLattice | None,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor,
        req_pool_indices: torch.Tensor,
        *,
        target_candidates: bool,
    ) -> SampledDrafts:
        """Sampled [pbs, gamma] drafts and their logits from the flat [pbs * width, H] block."""
        sampling = DraftSampling(
            temperatures=temperatures,
            top_ks=top_ks,
            sync=functools.partial(
                self._tp_sync.sync, SpecTpSyncSite.SPEC_DRAFT_SAMPLE
            ),
            rng_step=self._rng_step,
            target_candidates=target_candidates,
        )
        with self._block_draft_worker.draft_context():
            return self._block_draft_worker.sample_drafts(
                block_hidden=block_hidden,
                bonus_tokens=bonus_tokens,
                draft_lattice=draft_lattice,
                sampler=sampling,
                req_pool_indices=req_pool_indices,
            )

    def _sync_greedy_drafts(self, draft_tokens: torch.Tensor) -> torch.Tensor:
        return self._tp_sync.sync(SpecTpSyncSite.SPEC_DRAFT_GREEDY, draft_tokens)

    def commit(
        self,
        batch: ScheduleBatch,
        state: SpecState,
        rows: VerifyRows,
        verify_input: TpuSpecVerifyInput,
        logits_output: LogitsProcessorOutput,
        accept: AcceptResult,
    ) -> CommitResult:
        target_hidden = logits_output.hidden_states
        assert target_hidden is not None
        assert target_hidden.shape[0] == rows.cache_locs.numel(), (
            "verify hidden must keep the batch bucket rows"
        )
        if (
            self._block_draft_worker.full_to_swa is not None
            or self._block_draft_worker.swa_ring_pool is not None
        ):
            # A hybrid-SWA or SWA-ring draft writes its slots of the same plan (map 1).
            rows = self._step_swa_rows
            if rows is None:
                raise RuntimeError("commit needs select_step_rows' SWA rows")
            self._step_swa_rows = None
        rows = self._draft_kv_rows(rows, verify_input, state.seq_lens)
        # Padded rows commit 0 tokens, so the writer skips them.
        with self._block_draft_worker.draft_context():
            kv_fence_tail = self._block_draft_worker.write_draft_kv(
                target_hidden=target_hidden,
                positions=rows.flat_positions,
                cache_loc=rows.flat_cache_locs,
                cache_loc_2d=rows.cache_locs,
                commit_lens=accept.accept_lens,
            )
            if self._block_draft_worker.seeds_draft_state:
                # Padded rows (last_steps -1) seed req pool row 0, which no request owns.
                self._block_draft_worker.seed_draft_state(
                    target_hidden=target_hidden,
                    last_rows=accept.last_steps,
                    stride=self.num_verify_rows,
                    req_pool_indices=state.req_pool_indices,
                )
        # As core DSparkWorkerV2: a verify forward commits nothing to the target's
        # per-request Engram history.
        ngram = self.target_worker.model_runner.ngram_embedding_manager
        if ngram.engram_hasher is not None:
            ngram.update_after_verify(
                verify_ids_2d=committed_verify_ids(
                    state.bonus_tokens, accept.accept_tokens
                ),
                req_pool_indices=state.req_pool_indices,
                commit_lens=accept.accept_lens,
            )
        # real-draft-token accept skips verifier.accept; advance rng_step so
        # sampled block drafts vary across decode steps (kv_ring falls back to +1).
        if self._simulate_acc_len > 0 and self._simulate_real_tokens:
            self._rng_step = (
                self._step_next_rng_step
                if self._step_next_rng_step is not None
                else self._rng_step + 1
            )
        self._step_next_rng_step = None
        # Verify rows past the new seq_lens become dead target KV; freeing them is the allocator's job.
        next_state = SpecState(
            bonus_tokens=accept.bonus_tokens,
            seq_lens=accept.next_seq_lens,
            req_pool_indices=state.req_pool_indices,
        )
        return CommitResult(state=next_state, kv_fence_tail=kv_fence_tail)

    def _draft_kv_rows(
        self,
        rows: VerifyRows,
        verify_input: TpuSpecVerifyInput,
        seq_lens: torch.Tensor,
    ) -> VerifyRows:
        """The verify rows' draft KV slots: the target's, or the draft ring's."""
        kv_ring = self._block_draft_worker.kv_ring
        if kv_ring is None:
            return rows
        floors = self._block_draft_worker.kv_ring_floors
        assert floors is not None
        target_candidates = verify_input.verify_cache_candidates_cpu
        assert target_candidates is not None and verify_input.committed_lens is not None
        bs = target_candidates.shape[0]
        req_rows = verify_input.req_pool_indices_cpu[:bs]
        ring_candidates = kv_ring.verify_candidates(
            req_rows=req_rows,
            committed_lens=verify_input.seq_lens_cpu[:bs],
            num_candidates=target_candidates.shape[1],
            floors=floors.of(req_rows),
        )
        return select_verify_rows(
            padded_h2d(ring_candidates, rows.cache_locs.shape[0], self.device),
            verify_input.committed_lens,
            seq_lens,
            self.num_verify_rows,
        )

    def _extend_draft_kv_ring_slots(
        self, batch: ScheduleBatch, positions: torch.Tensor
    ) -> torch.Tensor:
        """Draft ring slots of a prompt pass's rows. A newly placed request's
        window starts at its cached prefix: the ring never got those rows."""
        kv_ring = self._block_draft_worker.kv_ring
        floors = self._block_draft_worker.kv_ring_floors
        assert kv_ring is not None and floors is not None
        req_rows = batch.req_pool_indices_cpu[: len(batch.reqs)]
        floors.record(
            req_rows=req_rows,
            prefix_lens=batch.prefix_lens,
            req_generation=self.target_worker.model_runner.req_to_token_pool.req_generation,
        )
        return kv_ring.extend_slots(
            req_rows=req_rows,
            prefix_lens=batch.prefix_lens,
            extend_lens=batch.extend_lens,
            positions=positions,
            floors=floors.of(req_rows),
        )

    def _draft_seq_lens(
        self, seq_lens: torch.Tensor, verify_input: TpuSpecVerifyInput
    ) -> torch.Tensor:
        """[pbs] lengths the draft block attends over: the target's, or with
        the draft KV ring each request's length past its floor, so the draft
        attention starts every request at kv index 0 = its floor."""
        floors = self._block_draft_worker.kv_ring_floors
        if floors is None:
            return seq_lens
        bs = verify_input.seq_lens_cpu.shape[0]
        row_floors = floors.of(verify_input.req_pool_indices_cpu[:bs])
        # A batch without prefix hits keeps the lengths and skips the upload.
        if not bool(row_floors.any()):
            return seq_lens
        return seq_lens - padded_h2d(
            row_floors.to(seq_lens.dtype), seq_lens.shape[0], self.device
        )

    def extend(
        self, batch: ScheduleBatch, *, pp_proxy_tensors: PPProxyTensors | None
    ) -> GenerationBatchResult:
        result = self.target_worker.forward_batch_generation(
            batch,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        result.next_token_ids = self.sync_target_tokens(result.next_token_ids)
        # Sampling ran at the batch bucket; the scheduler takes live rows.
        result.next_token_ids = result.next_token_ids[: batch.seq_lens.shape[0]]
        logits_output = result.logits_output
        target_hidden = logits_output.hidden_states
        if target_hidden is None:
            raise RuntimeError("Block-draft extend requires target hidden capture.")
        assert logits_output.hidden_states_token_indices is None
        mk = self._block_draft_worker.dflash2_megakernel
        if mk is not None:
            kv_fence_tail = mk.extend_write_kv(
                aux_hidden=target_hidden,
                req_pool_indices_cpu=batch.req_pool_indices_cpu,
                prefix_lens=batch.prefix_lens,
                extend_lens=batch.extend_lens,
                req_generation=self.target_worker.model_runner.req_to_token_pool.req_generation,
            )
            logits_output.hidden_states = None
            if not batch.reqs:
                return self._idle_extend_result(result)
            kv_fence_tail = self._seed_dflash2_megakernel_after_extend(
                mk=mk, batch=batch, bonus_tokens=result.next_token_ids
            )
            next_state = SpecState(
                bonus_tokens=result.next_token_ids,
                seq_lens=batch.seq_lens,
                req_pool_indices=batch.req_pool_indices,
            )
            result.new_seq_lens = next_state.seq_lens
            next_draft_input = self.state_to_spec_info(next_state)
            next_draft_input.kv_fence_tail = kv_fence_tail
            result.next_draft_input = next_draft_input
            return result
        # Must inject before returning: the scheduler may update radix afterward,
        # invalidating out_cache_loc.
        if self.ships_pd_hidden:
            assert self._block_draft_worker.swa_ring_pool is None, (
                "PD does not serve a draft SWA ring"
            )
            # The decode projects these rows into its draft KV.
            kv_fence_tail = self.write_pd_hidden(batch, target_hidden)
        else:
            kv_fence_tail = self._write_extend_draft_kv(
                batch, target_hidden=target_hidden, target_tokens=result.next_token_ids
            )
        logits_output.hidden_states = None
        if not batch.reqs:
            return self._idle_extend_result(result)
        next_state = SpecState(
            bonus_tokens=result.next_token_ids,
            seq_lens=batch.seq_lens,
            req_pool_indices=batch.req_pool_indices,
        )
        result.new_seq_lens = next_state.seq_lens
        next_draft_input = self.state_to_spec_info(next_state)
        next_draft_input.kv_fence_tail = kv_fence_tail
        result.next_draft_input = next_draft_input
        return result

    def _write_extend_draft_kv(
        self,
        batch: ScheduleBatch,
        *,
        target_hidden: torch.Tensor,
        target_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Project the extend rows whose draft KV can be read; returns the kv_fence_tail."""
        # finalize keeps HOST_PADDED hidden at the token bucket; pad the host rows to
        # match and upload once. Padded rows write slot 0, like the target forward.
        full_hidden = target_hidden
        padded_rows = target_hidden.shape[0]
        positions_cpu, cache_loc_cpu = self._extend_rows_cpu(batch, padded_rows)
        rows = self._retained_extend_rows(batch)
        if rows is not None:
            if rows.numel() == 0:
                if self._block_draft_worker.seeds_draft_state and batch.reqs:
                    with self._block_draft_worker.draft_context():
                        self._seed_after_extend(batch, full_hidden)
                # No draft KV write: the target forward's KV writes precede its tokens.
                return target_tokens
            kept_rows = self._block_draft_worker.extend_row_bucket(rows.numel())
            if kept_rows < padded_rows:
                row_index = pad_rows(rows.to(torch.int32), kept_rows)
                target_hidden = self._block_draft_worker.gather_extend_rows(
                    target_hidden, row_index.to(self.device, non_blocking=True)
                )
                positions_cpu, cache_loc_cpu = positions_cpu[rows], cache_loc_cpu[rows]
                padded_rows = kept_rows
        positions = pad_rows(positions_cpu, padded_rows).to(
            self.device, non_blocking=True
        )
        cache_loc = pad_rows(cache_loc_cpu, padded_rows).to(
            self.device, non_blocking=True
        )
        with self._block_draft_worker.draft_context():
            kv_fence_tail = self._block_draft_worker.write_draft_kv(
                target_hidden=target_hidden, positions=positions, cache_loc=cache_loc
            )
            if self._block_draft_worker.seeds_draft_state and batch.reqs:
                self._seed_after_extend(batch, full_hidden)
        return kv_fence_tail

    def _extend_rows_cpu(
        self, batch: ScheduleBatch, padded_rows: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """CPU (positions, draft cache_loc) of the extend's live rows."""
        if not batch.reqs:
            # A DP-attention rank without prompts (DP padding relabels its batch)
            # still issues the draft KV write; all its rows are padding.
            compile_policy = self.target_worker.model_runner.compile_policy
            assert isinstance(compile_policy, DecoderTpuCompilePolicy)
            # The writer was warmed with the allocator's dtype; idle batches carry int64.
            return torch.zeros((padded_rows,), dtype=torch.int64), torch.zeros(
                (padded_rows,), dtype=compile_policy.live_cache_loc_dtype()
            )
        positions_cpu = prompt_positions(
            prefix_lens=batch.prefix_lens, extend_lens=batch.extend_lens
        )
        cache_loc_cpu = batch.out_cache_loc
        assert cache_loc_cpu.device.type == "cpu", cache_loc_cpu.device
        ring_pool = self._block_draft_worker.swa_ring_pool
        full_to_swa = self._block_draft_worker.full_to_swa
        if ring_pool is not None:
            cache_loc_cpu = _extend_ring_rows(
                ring_pool=ring_pool, batch=batch, positions=positions_cpu
            ).to(cache_loc_cpu.dtype)
        elif full_to_swa is not None:
            cache_loc_cpu = full_to_swa[cache_loc_cpu].to(cache_loc_cpu.dtype)
        if self._block_draft_worker.kv_ring is not None:
            cache_loc_cpu = self._extend_draft_kv_ring_slots(batch, positions_cpu).to(
                cache_loc_cpu.dtype
            )
        return positions_cpu, cache_loc_cpu

    def _retained_extend_rows(self, batch: ScheduleBatch) -> torch.Tensor | None:
        """Live rows whose draft KV outlives the extend; None writes every row."""
        disagg_mode = get_disagg().disaggregation_mode
        draft_window = self._block_draft_worker.draft_window
        if (
            not batch.reqs
            or self._block_draft_worker.full_to_swa is None
            or self._block_draft_worker.kv_ring is not None
            or self._block_draft_worker.swa_ring_pool is not None
            or draft_window is None
            or not selects_retained_extend_rows(disagg_mode)
        ):
            return None
        retention = retention_for_cache(
            batch.tree_cache,
            draft_window=draft_window,
            disagg_mode=disagg_mode,
        )
        if retention.publishing is CachePublishing.EVERY_ROW:
            return None
        return retained_extend_rows(batch_extend_requests(batch), retention)

    def _seed_after_extend(
        self, batch: ScheduleBatch, target_hidden: torch.Tensor
    ) -> None:
        """Seed each request from its last prompt row, padded to the largest batch bucket."""
        num_rows = self._bucket_sizes()[-1]
        last_rows = torch.tensor(batch.extend_lens, dtype=torch.int64).cumsum(0) - 1
        self._block_draft_worker.seed_draft_state(
            target_hidden=target_hidden,
            last_rows=padded_h2d(last_rows, num_rows, self.device),
            stride=0,
            req_pool_indices=padded_h2d(
                batch.req_pool_indices_cpu[: len(batch.reqs)].to(torch.int64),
                num_rows,
                self.device,
            ),
        )

    def _seed_dflash2_megakernel_after_extend(
        self,
        *,
        mk,
        batch: ScheduleBatch,
        bonus_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Run ``seed_only`` draft on newly extended requests to populate prefetched drafts."""
        live_bs = len(batch.reqs)
        padded_bs = self._pad_bs(live_bs)
        bonus_padded, seq_lens_padded, _ = pad_state_rows(
            bonus_tokens, batch.seq_lens, None, padded_bs
        )
        req_rows_cpu = batch.req_pool_indices_cpu[:live_bs].to(torch.int64)
        req_padded_cpu = pad_rows(req_rows_cpu, padded_bs)
        h2d_cache = self._host_metadata_cache
        req_dev = padded_h2d(req_rows_cpu, padded_bs, self.device)
        live_mask = h2d_cache.get_by_value(
            "live_mask", req_padded_cpu != 0, self.device
        )
        temperatures: torch.Tensor | None = None
        top_ks: torch.Tensor | None = None
        sampling_info = batch.sampling_info
        if (
            self._sampled_drafts
            and sampling_info is not None
            and not sampling_info.is_all_greedy
        ):
            assert is_host_padded(sampling_info)
            params = sampling_info.host_params_at(padded_bs)
            temperatures = h2d_cache.get_by_value(
                "temperatures", params["temperatures"].view(-1), self.device
            )
            top_ks = h2d_cache.get_by_value("top_ks", params["top_ks"], self.device)
        kv_fence_tail, self._rng_step = mk.seed(
            bonus_tokens=bonus_padded,
            req_pool_indices=req_dev,
            req_pool_indices_cpu=batch.req_pool_indices_cpu,
            live_bs=live_bs,
            seq_lens=seq_lens_padded,
            live_mask=live_mask,
            q=self.num_verify_rows,
            temperatures=temperatures,
            top_ks=top_ks,
            rng_step=self._rng_step,
        )
        return kv_fence_tail

    def _pd_draft_kv_info(self) -> tuple[list[torch.Tensor], bool, int]:
        """Return ``(draft_kv_bufs, is_sal, page_size)`` for PD decode draft-ring ingest."""
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
        from sglang_tpu.kv_pool import TpuSeqAlongLaneKVPool

        pool = self._draft_runner.token_to_kv_pool
        if isinstance(pool, SWAKVPool):
            subpool = (
                pool.swa_kv_pool
                if pool.swa_kv_pool.layer_num > 0
                else pool.full_kv_pool
            )
        else:
            subpool = pool
        mk = self._block_draft_worker.dflash2_megakernel
        assert mk is not None
        bufs = [pool.get_fused_kv_buffer(i) for i in range(mk.n_layers)]
        return bufs, type(subpool) is TpuSeqAlongLaneKVPool, int(subpool.page_size)

    def seed_dflash2_megakernel_from_pd(
        self, batch: ScheduleBatch, bonus_tokens: torch.Tensor
    ) -> torch.Tensor | None:
        """Ingest Raiden-transferred draft KV into ``DFlash2Megakernel`` and run seed draft.

        Called from ``hooks.experimental_spec.build_disagg_block_input`` when a
        prebuilt batch is admitted on a PD decode server running
        ``SGLANG_TPU_DFLASH2_MEGAKERNEL=1``.
        """
        mk = self._block_draft_worker.dflash2_megakernel
        if mk is None or not batch.reqs:
            return None
        live_bs = len(batch.reqs)
        padded_bs = self._pad_bs(live_bs)
        req_rows_cpu = batch.req_pool_indices_cpu[:live_bs].to(torch.int64)
        seq_lens_cpu = batch.seq_lens_cpu[:live_bs].to(torch.int64)
        if bonus_tokens.device.type == "cpu":
            bonus_cpu = bonus_tokens[:live_bs].to(torch.int64)
        else:
            bonus_cpu = torch.tensor(
                [req.output_ids[-1] for req in batch.reqs], dtype=torch.int64
            )
        req_padded_cpu = pad_rows(req_rows_cpu, padded_bs)
        req_dev = padded_h2d(req_rows_cpu, padded_bs, self.device)
        req_dev_i32 = padded_h2d(req_rows_cpu.to(torch.int32), padded_bs, self.device)
        seq_lens_padded = padded_h2d(seq_lens_cpu, padded_bs, self.device)
        bonus_padded = padded_h2d(bonus_cpu, padded_bs, self.device)

        req_pool = self.target_worker.model_runner.req_to_token_pool
        draft_kv_bufs, is_sal, page_size = self._pd_draft_kv_info()
        mk.ingest_pd_draft_kv(
            req_pool_indices_i32=req_dev_i32,
            req_pool_indices_cpu=req_rows_cpu,
            seq_lens_cpu=seq_lens_cpu,
            req_to_token=req_pool.req_to_token,
            full_to_swa=self._block_draft_worker.full_to_swa,
            req_generation=req_pool.req_generation,
            draft_kv_bufs=draft_kv_bufs,
            is_sal=is_sal,
            page_size=page_size,
        )

        h2d_cache = self._host_metadata_cache
        live_mask = h2d_cache.get_by_value(
            "live_mask", req_padded_cpu != 0, self.device
        )
        temperatures: torch.Tensor | None = None
        top_ks: torch.Tensor | None = None
        sampling_info = batch.sampling_info
        if (
            self._sampled_drafts
            and sampling_info is not None
            and not sampling_info.is_all_greedy
        ):
            assert is_host_padded(sampling_info)
            params = sampling_info.host_params_at(padded_bs)
            temperatures = h2d_cache.get_by_value(
                "temperatures", params["temperatures"].view(-1), self.device
            )
            top_ks = h2d_cache.get_by_value("top_ks", params["top_ks"], self.device)
        kv_fence_tail, self._rng_step = mk.seed(
            bonus_tokens=bonus_padded,
            req_pool_indices=req_dev,
            req_pool_indices_cpu=req_rows_cpu,
            live_bs=live_bs,
            seq_lens=seq_lens_padded,
            live_mask=live_mask,
            q=self.num_verify_rows,
            temperatures=temperatures,
            top_ks=top_ks,
            rng_step=self._rng_step,
        )
        return kv_fence_tail

    def verify_top_k_width(self) -> int | None:
        if is_dflash2_megakernel_enabled() and isinstance(
            self._draft_worker, TpuDflashDraftWorker
        ):
            # Target verify returns post-norm hidden states; the megakernel owns lm_head.
            return None
        # Negotiates on every TP rank here, at init, never inside a compiled verify.
        width = distributed_top_k_candidate_width_for_model(
            self._target_worker.model_runner.model
        )
        if width is not None and width != TARGET_CANDIDATES:
            raise ValueError(
                f"distributed top-k width {width} != TARGET_CANDIDATES {TARGET_CANDIDATES}"
            )
        return width

    def extend_draft_from_hidden(
        self,
        batch: ScheduleBatch,
        *,
        target_hidden: torch.Tensor,
        cache_loc: torch.Tensor,
        bonus_tokens: torch.Tensor,
    ) -> None:
        del bonus_tokens
        if (
            self._block_draft_worker.full_to_swa is not None
            or self._block_draft_worker.swa_ring_pool is not None
        ):
            raise NotImplementedError(
                "PD decode-side draft prefill does not support a hybrid-SWA draft."
            )
        positions = pad_rows(
            prompt_positions(
                prefix_lens=batch.prefix_lens, extend_lens=batch.extend_lens
            ),
            target_hidden.shape[0],
        ).to(self.device, non_blocking=True)
        with self._block_draft_worker.draft_context():
            self._block_draft_worker.write_draft_kv(
                target_hidden=target_hidden, positions=positions, cache_loc=cache_loc
            )

    def make_verify_input(
        self, *, batch: ScheduleBatch, verify_tokens: torch.Tensor, rows: VerifyRows
    ) -> DFlashVerifyInput:
        return DFlashVerifyInput(
            draft_token=verify_tokens,
            positions=rows.flat_positions,
            draft_token_num=self.num_verify_rows,
            custom_mask=None,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            live_seq_lens_cpu=batch.seq_lens_cpu,
        )

    def state_to_spec_info(self, state: SpecState) -> HostPaddedBlockDraftInput:
        return HostPaddedBlockDraftInput(
            bonus_tokens=state.bonus_tokens.to(torch.int64),
            new_seq_lens=state.seq_lens.to(torch.int64),
        )

    def get_spec_state(self, batch: ScheduleBatch) -> SpecState:
        draft_input = batch.spec_info
        if not isinstance(draft_input, HostPaddedBlockDraftInput):
            raise TypeError(
                f"Expected HostPaddedBlockDraftInput, got {type(draft_input)}."
            )
        return SpecState(
            bonus_tokens=draft_input.bonus_tokens,
            seq_lens=batch.seq_lens,
            req_pool_indices=batch.req_pool_indices,
        )

    def _forward_draft_block(
        self,
        *,
        state: SpecState,
        live_mask: torch.Tensor,
        rows: VerifyRows,
        verify_input: TpuSpecVerifyInput,
    ) -> tuple[torch.Tensor, torch.Tensor, DraftLattice | None]:
        """The block's flat [pbs * width, H] draft hidden, greedy [pbs, gamma] drafts and lattice."""
        padded_bs = state.seq_lens.shape[0]
        width = self._draft_block_width
        if self._block_draft_worker.kv_ring is not None:
            inputs = build_draft_block_inputs(
                state.bonus_tokens,
                rows,
                self._draft_seq_lens(state.seq_lens, verify_input),
                live_mask,
                self._mask_token_id,
                width,
            )
        else:
            del live_mask, rows
            inputs = self._step_draft_inputs
            if inputs is None:
                raise RuntimeError("draft needs select_step_rows' draft block inputs")
            self._step_draft_inputs = None
        # Writes the block's draft KV into the same slots target verify uses next.
        with self._block_draft_worker.draft_context():
            logits_output = forward_draft_rows(
                draft_runner=self._draft_runner,
                spec_algorithm=self._spec_algorithm,
                inputs=inputs,
                req_pool_indices=state.req_pool_indices,
                verify_input=verify_input,
                offset=0,
                width=width,
                spec_info=self._draft_block_spec_info,
                capture_hidden_mode=CaptureHiddenMode.NULL,
            )
        hidden = logits_output.hidden_states
        draft_tokens = logits_output.next_draft_tokens
        if hidden is None or draft_tokens is None:
            raise RuntimeError("Draft forward returned no hidden or draft tokens.")
        # Flat: a view fed to a compiled sampler costs an eager as_strided per step.
        return hidden, draft_tokens, logits_output.next_draft_lattice

    def _bucket_sizes(self) -> tuple[int, ...]:
        compile_policy = self.target_worker.model_runner.compile_policy
        assert isinstance(compile_policy, DecoderTpuCompilePolicy)
        assert compile_policy.b_bucketer is not None
        return tuple(compile_policy.b_bucketer.buckets)

    def verify_swa_slot_map(self) -> torch.Tensor | None:
        if self._block_draft_worker.dflash2_megakernel is not None:
            return None
        return self._block_draft_worker.full_to_swa

    def verify_extra_candidates(self, batch: ScheduleBatch) -> torch.Tensor | None:
        if self._block_draft_worker.dflash2_megakernel is not None:
            return None
        ring_pool = self._block_draft_worker.swa_ring_pool
        if ring_pool is None:
            return None
        bs = batch.seq_lens_cpu.shape[0]
        offsets = torch.arange(2 * self.verify_window_rows, dtype=torch.int64)
        return ring_pool.swa_ring_rows(
            slots=batch.req_pool_indices_cpu[:bs, None],
            positions=batch.seq_lens_cpu.to(torch.int64)[:, None] + offsets,
        )

    def _verify_plan_maps(self) -> int:
        if self._block_draft_worker.dflash2_megakernel is not None:
            return 1
        return 1 + (
            self._block_draft_worker.full_to_swa is not None
            or self._block_draft_worker.swa_ring_pool is not None
        )

    def select_step_rows(
        self, bucket: BucketState, verify_input: TpuSpecVerifyInput
    ) -> VerifyRows:
        """Verify rows, the SWA draft's rows, draft block inputs, and next rng_step in one op."""
        if (
            self._block_draft_worker.kv_ring is not None
            or self._block_draft_worker.dflash2_megakernel is not None
        ):
            return super().select_step_rows(bucket, verify_input)
        if verify_input.verify_plan is None:
            raise ValueError("The block draft needs token-slot addressing")
        maps = verify_input.verify_plan_maps
        if maps != self._verify_plan_maps():
            raise ValueError(
                f"verify_plan carries {maps} maps, expected {self._verify_plan_maps()}"
            )
        state = bucket.state
        step = select_block_step(
            verify_input.verify_plan,
            maps,
            state.seq_lens,
            self.num_verify_rows,
            state.bonus_tokens,
            bucket.live_mask,
            self._mask_token_id,
            self._draft_block_width,
            self._rng_step,
        )
        self._step_draft_inputs = step.draft_inputs
        self._step_swa_rows = step.rows[1] if maps == 2 else None
        self._step_next_rng_step = step.next_rng_step
        return step.rows[0]

    def warmup_step_rows(self, padded_bs: int, width: int) -> None:
        # Non-kv_ring block steps run select_block_step, warmed in _warmup_draft_block_inputs.
        if (
            self._block_draft_worker.kv_ring is not None
            or self._block_draft_worker.dflash2_megakernel is not None
        ):
            super().warmup_step_rows(padded_bs, width)

    def _warmup_draft_block_inputs(self) -> None:
        # Width and mask token come from the draft config, so the shared spec-op grid cannot warm it.
        with torch.no_grad():
            if self._block_draft_worker.kv_ring is not None:
                for width, padded_bs in itertools.product(
                    self.verify_widths(), self._bucket_sizes()
                ):
                    block_shape = (padded_bs, width)
                    warmup_compiled_op(
                        build_draft_block_inputs,
                        torch.zeros(
                            (padded_bs,), dtype=torch.int64, device=self.device
                        ),
                        VerifyRows(
                            positions=torch.zeros(
                                block_shape, dtype=torch.int64, device=self.device
                            ),
                            cache_locs=torch.zeros(
                                block_shape, dtype=torch.int64, device=self.device
                            ),
                            flat_positions=torch.zeros(
                                (padded_bs * width,),
                                dtype=torch.int64,
                                device=self.device,
                            ),
                            flat_cache_locs=torch.zeros(
                                (padded_bs * width,),
                                dtype=torch.int64,
                                device=self.device,
                            ),
                            first_cache_locs=torch.zeros(
                                (padded_bs,), dtype=torch.int64, device=self.device
                            ),
                        ),
                        torch.zeros(
                            (padded_bs,), dtype=torch.int64, device=self.device
                        ),
                        torch.ones((padded_bs,), dtype=torch.bool, device=self.device),
                        self._mask_token_id,
                        self._draft_block_width,
                    )
                # _draft_seq_lens' floor shift.
                for padded_bs in self._bucket_sizes():
                    seq_lens = torch.zeros(
                        (padded_bs,), dtype=torch.int64, device=self.device
                    )
                    seq_lens - padded_h2d(
                        torch.zeros((1,), dtype=torch.int64), padded_bs, self.device
                    )
                if self._simulate_acc_len > 0 and self._simulate_real_tokens:
                    (self._rng_step + 1).cpu()
                return
            maps = self._verify_plan_maps()
            plan_cols = maps * 2 * self.verify_window_rows + 1
            for width, padded_bs in itertools.product(
                self.verify_widths(), self._bucket_sizes()
            ):
                warmup_compiled_op(
                    select_block_step,
                    torch.zeros(
                        (padded_bs, plan_cols), dtype=torch.int64, device=self.device
                    ),
                    maps,
                    torch.zeros((padded_bs,), dtype=torch.int64, device=self.device),
                    width,
                    torch.zeros((padded_bs,), dtype=torch.int64, device=self.device),
                    torch.ones((padded_bs,), dtype=torch.bool, device=self.device),
                    self._mask_token_id,
                    self._draft_block_width,
                    self._rng_step,
                )

    def _warmup_draft_sampling(self) -> None:
        """The sampled-draft path at every batch bucket, plus step's verify-token cat and logits cast."""
        hidden_size = self._draft_runner.model_config.hidden_size
        with torch.no_grad():
            for padded_bs in self._bucket_sizes():
                # Materialized like the draft graph's flat hidden output.
                block_hidden = torch.zeros(
                    (padded_bs * self._draft_block_width, hidden_size),
                    dtype=self._draft_runner.dtype,
                ).to(self.device)
                bonus_tokens = torch.zeros(
                    (padded_bs,), dtype=torch.int64, device=self.device
                )
                draft_lattice = self._block_draft_worker.warmup_draft_lattice(
                    block_hidden=block_hidden, bonus_tokens=bonus_tokens
                )
                temperatures = torch.ones((padded_bs,), dtype=torch.float32).to(
                    self.device
                )
                top_ks = torch.ones((padded_bs,), dtype=torch.int32).to(self.device)
                for target_candidates in (False, True):
                    sampled = self._sample_draft_block(
                        block_hidden,
                        bonus_tokens,
                        draft_lattice,
                        temperatures,
                        top_ks,
                        torch.zeros_like(bonus_tokens),
                        target_candidates=target_candidates,
                    )
                    torch.cat(
                        [bonus_tokens[:, None], sampled.draft_tokens], dim=1
                    ).cpu()
                    if sampled.draft_logits is not None:
                        sampled.draft_logits.float().cpu()
                        self._warmup_sampled_accept(
                            padded_bs, sampled.draft_tokens, sampled.draft_logits
                        )
                    if sampled.draft_candidates is not None:
                        self._warmup_candidates_accept(
                            padded_bs, sampled.draft_tokens, sampled.draft_candidates
                        )

    def _warmup_draft_state(self) -> None:
        """Draft state seeds after extend (each token bucket) and commit (each batch bucket)."""
        compile_policy = self.target_worker.model_runner.compile_policy
        assert isinstance(compile_policy, DecoderTpuCompilePolicy)
        assert compile_policy.t_bucketer is not None
        batch_buckets = self._bucket_sizes()
        cases = [
            (tokens, batch_buckets[-1], 0)
            for tokens in compile_policy.t_bucketer.buckets
        ]
        cases += [
            (bs * self.num_verify_rows, bs, self.num_verify_rows)
            for bs in batch_buckets
        ]
        width = self._draft_runner.compile_policy.dflash_target_hidden_size
        with torch.no_grad(), self._block_draft_worker.draft_context():
            for hidden_rows, num_rows, stride in cases:
                rows = padded_h2d(
                    torch.zeros((1,), dtype=torch.int64), num_rows, self.device
                )
                self._block_draft_worker.seed_draft_state(
                    target_hidden=torch.zeros(
                        (hidden_rows, width),
                        dtype=self.target_worker.model_runner.dtype,
                    ).to(self.device),
                    last_rows=rows,
                    stride=stride,
                    req_pool_indices=rows,
                )

    def _warmup_extend_draft_inputs(self) -> None:
        """extend's draft positions / cache_loc uploads at every token bucket."""
        compile_policy = self.target_worker.model_runner.compile_policy
        assert isinstance(compile_policy, DecoderTpuCompilePolicy)
        assert compile_policy.t_bucketer is not None
        with torch.no_grad():
            for tokens in compile_policy.t_bucketer.buckets:
                for dtype in (torch.int64, torch.int32):
                    torch.zeros((tokens,), dtype=dtype).to(
                        self.device, non_blocking=True
                    ).cpu()

    # FIXME(junyanxu): metrics_reporter calls this on every DSPARK decode log;
    # report the block-accept estimate once the confidence budget is ported.
    def block_accept_estimate_log_suffix(self) -> str | None:
        return None

    # FIXME(junyanxu): internal_state calls this on any DSPARK worker for server info;
    # return the info records once the confidence budget is ported.
    def dump_info_records(self) -> dict | None:
        return None


def _extend_ring_rows(*, ring_pool, batch: ScheduleBatch, positions: torch.Tensor):
    """[T] int64 draft ring rows of an extend's tokens. Restarts the ring of each
    newly placed request at its cached prefix: the replayed rows' hidden states
    never reach the draft, so the ring holds nothing below it."""
    if batch.encoder_swa_reset is not None:
        placed = [i for i, reset in enumerate(batch.encoder_swa_reset) if reset]
        if placed:
            ring_pool.set_swa_valid_from(
                batch.req_pool_indices_cpu[placed],
                torch.tensor([batch.prefix_lens[i] for i in placed], dtype=torch.int64),
            )
    lens = torch.tensor(batch.extend_lens, dtype=torch.int64)
    slots = torch.repeat_interleave(batch.req_pool_indices_cpu.to(torch.int64), lens)
    ends = torch.repeat_interleave(
        torch.tensor(batch.prefix_lens, dtype=torch.int64) + lens, lens
    )
    return ring_pool.swa_ring_rows(slots=slots, positions=positions, ends=ends)
