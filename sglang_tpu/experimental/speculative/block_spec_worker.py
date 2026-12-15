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
import gc
import itertools
from collections.abc import Callable
from typing import NamedTuple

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
from sglang_tpu._logging import get_logger
from sglang_tpu.compilation.decoder_compile_policy import DecoderTpuCompilePolicy
from sglang_tpu.compilation.recompilation_checker import (
    snapshot_recompilation_baseline,
)
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.speculative.base_spec_worker import (
    TpuSpecWorker,
)
from sglang_tpu.experimental.speculative.block_draft_worker import (
    DraftLattice,
    DraftSampling,
    DraftStep,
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
    accept_real_draft_step,
    accept_real_draft_top_k_step,
    build_draft_block_inputs,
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
from sglang_tpu.sampler import distributed_top_k_candidate_width_for_model

_DRAFT_WORKER_CLS: dict[SpeculativeAlgorithm, type[TpuBlockDraftWorker]] = {
    SpeculativeAlgorithm.DFLASH: TpuDflashDraftWorker,
    SpeculativeAlgorithm.DSPARK: TpuDsparkDraftWorker,
}

logger = get_logger(__name__)


def committed_verify_ids(
    bonus_tokens: torch.Tensor, accept_tokens: torch.Tensor
) -> torch.Tensor:
    """[pbs, N + 2] tokens whose first accept_lens columns are the committed verify rows.

    The verify window is [r, d_1..d_N]; the committed prefix is r and the correct
    drafts, which accept_tokens holds first (then the new bonus, -1 padded).
    """
    return torch.cat([bonus_tokens.view(-1, 1), accept_tokens.clamp_min(0)], dim=1)


def _release_trace_memory() -> None:
    """Drop the JAX trace state of the step-kernel programs just built.

    Tracing one draft megakernel program takes a few hundred MB of host heap
    (215-403 MB for 1-16 requests, measured on the host), and the allocator stays
    at its high-water mark after the caches are cleared. Released per bucket, the
    mark is one bucket's trace instead of the sum over every bucket.
    """
    import jax

    # The compiled programs are owned by the device runtime, not by these caches.
    jax.clear_caches()
    gc.collect()


class DraftParity(NamedTuple):
    """How one step's megakernel drafts compare with the draft forward's.

    Attributes:
      token_matches: Draft tokens equal in both paths; -1 on a sampled bucket,
        where only the candidates are comparable.
      tokens: Draft tokens compared.
      candidates_shared: Megakernel candidates also among the reference's, per slot.
      candidates: Megakernel candidates.
      digest: A checksum of the megakernel's drafts and candidates, equal on every rank.
      slot0_matches: First-slot tokens equal in both paths; -1 on a sampled bucket.
        The first slot does not depend on the walk, so a later slot's mismatch
        after a first-slot match is a cascade through the lattice.
      slot0: First-slot tokens compared.
      slot0_outside: First-slot mismatches whose megakernel token is not among the
        reference's candidates.
      slot0_gap_milli_max: Over the other first-slot mismatches, the largest
        reference score gap between the reference's token and the megakernel's,
        in thousandths; a near-tie flip keeps it near 0.
    """

    token_matches: int
    tokens: int
    candidates_shared: int
    candidates: int
    digest: int
    slot0_matches: int
    slot0: int
    slot0_outside: int
    slot0_gap_milli_max: int


def draft_parity_stats(
    *,
    tokens: torch.Tensor,
    candidate_ids: torch.Tensor,
    reference_tokens: torch.Tensor,
    reference_ids: torch.Tensor,
    reference_scores: torch.Tensor,
    greedy: bool,
) -> DraftParity:
    """Compare host copies of one step's live rows: megakernel tokens [n, gamma] and
    candidates [n, gamma, K] against the draft forward's tokens, candidates and
    lattice scores [n, gamma, K, K]."""
    tokens = tokens.to(torch.int64)
    candidate_ids = candidate_ids.to(torch.int64)
    reference_tokens = reference_tokens.to(torch.int64)
    reference_ids = reference_ids.to(torch.int64)
    shared = (candidate_ids[..., :, None] == reference_ids[..., None, :]).any(-1)
    weights = torch.arange(1, tokens.numel() + 1, dtype=torch.int64)
    digest = int((tokens.reshape(-1) * weights).sum() + candidate_ids.sum())
    if not greedy or tokens.numel() == 0:
        return DraftParity(
            token_matches=-1 if not greedy else 0,
            tokens=tokens.numel(),
            candidates_shared=int(shared.sum()),
            candidates=shared.numel(),
            digest=digest,
            slot0_matches=-1 if not greedy else 0,
            slot0=tokens.shape[0],
            slot0_outside=0,
            slot0_gap_milli_max=0,
        )
    # Slot 0's K predecessor rows all score from the anchor: take row 0.
    slot0_scores = reference_scores[:, 0, 0].float()
    picked = reference_ids[:, 0] == tokens[:, :1]
    mismatch = tokens[:, 0] != reference_tokens[:, 0]
    inside = picked.any(-1)
    gaps = slot0_scores.max(-1).values - (slot0_scores * picked).sum(-1)
    flipped = gaps[mismatch & inside]
    return DraftParity(
        token_matches=int((tokens == reference_tokens).sum()),
        tokens=tokens.numel(),
        candidates_shared=int(shared.sum()),
        candidates=shared.numel(),
        digest=digest,
        slot0_matches=int((~mismatch).sum()),
        slot0=tokens.shape[0],
        slot0_outside=int((mismatch & ~inside).sum()),
        slot0_gap_milli_max=round(float(flipped.max()) * 1000)
        if flipped.numel()
        else 0,
    )


class TpuBlockSpecWorker(TpuSpecWorker):
    # select_step_rows' outputs for the step in flight, consumed by draft and commit.
    # Class-level defaults so test stand-ins that bypass __init__ read None.
    _step_draft_inputs: DraftBlockInputs | None = None
    _step_swa_rows: VerifyRows | None = None
    _step_next_rng_step: torch.Tensor | None = None
    # The step kernels' outputs for the step in flight: the draft step's result,
    # consumed by draft, and the fused commit's kv_fence_tail, consumed by commit.
    _step_draft_result: DraftResult | None = None
    _step_kv_fence_tail: torch.Tensor | None = None
    _draft_megakernel = False
    _fused_kv_writer = False
    _step_kernel_max_bs = 0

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
        self._draft_megakernel = draft_worker.draft_megakernel
        self._fused_kv_writer = draft_worker.fused_kv_writer
        # Largest batch bucket the step kernels are built for; 0 without them.
        self._step_kernel_max_bs = draft_worker.step_kernel_max_requests
        if self._draft_megakernel and self._tp_sync.enabled(
            SpecTpSyncSite.SPEC_DRAFT_GREEDY
        ):
            # The draft step builds the verify tokens in the same program as the drafts.
            raise NotImplementedError(
                "SGLANG_TPU_DFLASH_DRAFT_MEGAKERNEL does not broadcast greedy drafts "
                "(SGLANG_SPEC_TP_SYNC spec-draft-greedy); its ranks draft identically."
            )
        self._step_draft_result = None
        self._step_kv_fence_tail = None
        # [pbs] (temperatures, top_ks) an all-greedy bucket hands the draft step.
        self._greedy_sampling: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._commit_op: Callable[..., tuple] | None = None
        self._parity_steps_left = (
            tpu_envs.SGLANG_TPU_DFLASH_DRAFT_PARITY_STEPS.get()
            if self._draft_megakernel
            else 0
        )
        self._parity_step = 0

    def _build_hicache_draft_plan(self) -> HiCacheDraftPlan:
        # The ring holds no prefix and spans no target locs: nothing to back up.
        if self._block_draft_worker.kv_ring is not None:
            return HiCacheDraftPlan()
        return super()._build_hicache_draft_plan()

    def init_cuda_graphs(self) -> None:
        super().init_cuda_graphs()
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
        if self._draft_megakernel or self._fused_kv_writer:
            self._warmup_step_kernels()
            # Wait for the step-kernel warmups' async compiles before snapshotting.
            torch.accelerator.synchronize()
        # The base snapshot ran before these block-draft warmups.
        snapshot_recompilation_baseline()

    def draft(
        self,
        batch: ScheduleBatch,
        bucket: BucketState,
        rows: VerifyRows,
        verify_input: TpuSpecVerifyInput,
    ) -> DraftResult:
        del batch
        step_result = self._step_draft_result
        if step_result is not None:
            # select_step_rows ran the draft step: rows, drafts and verify tokens.
            self._step_draft_result = None
            return step_result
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
        kv_fence_tail = self._step_kv_fence_tail
        self._step_kv_fence_tail = None
        # Padded rows commit 0 tokens, so the writer skips them.
        with self._block_draft_worker.draft_context():
            if kv_fence_tail is None:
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

    def verify_top_k_width(self) -> int | None:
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
        return self._block_draft_worker.full_to_swa

    def verify_extra_candidates(self, batch: ScheduleBatch) -> torch.Tensor | None:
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
        return 1 + (
            self._block_draft_worker.full_to_swa is not None
            or self._block_draft_worker.swa_ring_pool is not None
        )

    def select_step_rows(
        self, bucket: BucketState, verify_input: TpuSpecVerifyInput
    ) -> VerifyRows:
        """Verify rows, the SWA draft's rows, draft block inputs, and next rng_step in one op."""
        # Clear any step-kernel stashes left by an aborted step so an unfused bucket
        # never consumes stale drafts or skips write_draft_kv.
        self._step_draft_result = None
        self._step_kv_fence_tail = None
        if self._block_draft_worker.kv_ring is not None:
            return super().select_step_rows(bucket, verify_input)
        if verify_input.verify_plan is None:
            raise ValueError("The block draft needs token-slot addressing")
        maps = verify_input.verify_plan_maps
        if maps != self._verify_plan_maps():
            raise ValueError(
                f"verify_plan carries {maps} maps, expected {self._verify_plan_maps()}"
            )
        state = bucket.state
        if self._draft_megakernel and self._step_kernels_serve(bucket):
            return self._draft_step_rows(bucket, verify_input, maps)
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
        if self._block_draft_worker.kv_ring is not None:
            super().warmup_step_rows(padded_bs, width)

    def _step_kernels_serve(self, bucket: BucketState) -> bool:
        """Whether the draft step and the fused commit run this bucket.

        They are built up to a largest batch bucket, and they draft and accept on
        the selector's candidates: an all-greedy bucket, or one whose sampled rows
        all take the candidate accept. A larger bucket, or one sampled over the
        dense vocabulary, keeps the unfused programs, warmed as before.
        """
        return bucket.state.seq_lens.shape[0] <= self._step_kernel_max_bs and (
            bucket.temperatures is None
            or bucket.top_ks is None
            or bucket.target_candidates
        )

    def _greedy_sampling_params(
        self, padded_bs: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """[pbs] temperatures and top_ks under which every row walks the argmax."""
        params = self._greedy_sampling.get(padded_bs)
        if params is None:
            # Distinct tensors typed as _bucket_state uploads a sampled bucket's.
            params = (
                torch.ones((padded_bs,), dtype=torch.float32).to(self.device),
                torch.ones((padded_bs,), dtype=torch.int32).to(self.device),
            )
            self._greedy_sampling[padded_bs] = params
        return params

    def _draft_step_rows(
        self, bucket: BucketState, verify_input: TpuSpecVerifyInput, maps: int
    ) -> VerifyRows:
        """Run the draft step: the verify rows, with the drafts stashed for draft()."""
        state = bucket.state
        padded_bs = state.seq_lens.shape[0]
        greedy = bucket.temperatures is None or bucket.top_ks is None
        temperatures, top_ks = (
            self._greedy_sampling_params(padded_bs)
            if greedy
            else (bucket.temperatures, bucket.top_ks)
        )
        drafter = self._block_draft_worker
        with drafter.draft_context():
            step = drafter.draft_step(
                verify_plan=verify_input.verify_plan,
                seq_lens=state.seq_lens,
                bonus_tokens=state.bonus_tokens,
                live_mask=bucket.live_mask,
                rng_step=self._rng_step,
                window_plan=drafter.window_plan(verify_input),
                temperatures=temperatures,
                top_ks=top_ks,
            )
        self._step_swa_rows = step.rows[1] if maps == 2 else None
        self._step_next_rng_step = step.next_rng_step
        if self._parity_steps_left > 0:
            self._parity_steps_left -= 1
            self._log_draft_parity(bucket, verify_input, maps, step, greedy=greedy)
        # No confidence budget yet: every bucket verifies all gamma drafts.
        self._step_draft_result = DraftResult(
            draft_tokens=step.draft_tokens,
            draft_logits=None,
            num_verify_drafts=self._all_drafts[padded_bs],
            verify_tokens=step.verify_tokens,
            draft_candidates=(
                None if greedy else (step.candidate_ids, step.candidate_logits)
            ),
        )
        return step.rows[0]

    def _log_draft_parity(
        self,
        bucket: BucketState,
        verify_input: TpuSpecVerifyInput,
        maps: int,
        step: DraftStep,
        *,
        greedy: bool,
    ) -> None:
        """SGLANG_TPU_DFLASH_DRAFT_PARITY_STEPS: the draft forward on the draft step's
        inputs, compared on the host and logged with a digest ranks must share."""
        state = bucket.state
        reference = select_block_step(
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
        with self._block_draft_worker.draft_context():
            logits_output = forward_draft_rows(
                draft_runner=self._draft_runner,
                spec_algorithm=self._spec_algorithm,
                inputs=reference.draft_inputs,
                req_pool_indices=state.req_pool_indices,
                verify_input=verify_input,
                offset=0,
                width=self._draft_block_width,
                spec_info=self._draft_block_spec_info,
                capture_hidden_mode=CaptureHiddenMode.NULL,
            )
        lattice = logits_output.next_draft_lattice
        reference_tokens = logits_output.next_draft_tokens
        if lattice is None or reference_tokens is None:
            raise RuntimeError("The draft parity probe needs a DFlash2 draft forward.")
        live = bucket.live_mask.cpu()
        seq_lens = state.seq_lens.cpu()[live]
        stats = draft_parity_stats(
            tokens=step.draft_tokens.cpu()[live],
            candidate_ids=step.candidate_ids.cpu()[live],
            reference_tokens=reference_tokens.cpu()[live],
            reference_ids=lattice[0].cpu()[live],
            reference_scores=lattice[1].cpu()[live],
            greedy=greedy,
        )
        # New fields go after digest: log readers match the line up to it.
        logger.info(
            "[dflash draft parity] rank=%d step=%d live_rows=%d greedy=%d "
            "token_matches=%d tokens=%d candidates_shared=%d candidates=%d digest=%d "
            "slot0_matches=%d slot0=%d slot0_outside=%d slot0_gap_milli_max=%d "
            "seq_len_min=%d seq_len_max=%d",
            self._tp_group.rank_in_group,
            self._parity_step,
            int(live.sum()),
            int(greedy),
            stats.token_matches,
            stats.tokens,
            stats.candidates_shared,
            stats.candidates,
            stats.digest,
            stats.slot0_matches,
            stats.slot0,
            stats.slot0_outside,
            stats.slot0_gap_milli_max,
            int(seq_lens.min()) if seq_lens.numel() else 0,
            int(seq_lens.max()) if seq_lens.numel() else 0,
        )
        self._parity_step += 1

    def _accept(
        self,
        bucket: BucketState,
        draft_result: DraftResult,
        logits_output: LogitsProcessorOutput,
    ) -> AcceptResult:
        if not (self._fused_kv_writer and self._step_kernels_serve(bucket)):
            self._step_kv_fence_tail = None
            return super()._accept(bucket, draft_result, logits_output)
        # One host draw per step, as the unfused accept takes.
        forced = (
            self._simulated_accept(draft_result.draft_tokens.shape[0])
            if self._simulate_acc_len > 0
            else None
        )
        return self._fused_commit(bucket, draft_result, logits_output, forced)

    def _fused_commit(
        self,
        bucket: BucketState,
        draft_result: DraftResult,
        logits_output: LogitsProcessorOutput,
        forced: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ) -> AcceptResult:
        """Accept and write the committed rows' draft KV in one program.

        forced is _simulated_accept's (num_correct, bonus, drafts) under a
        simulated acceptance length. Leaves the kv_fence_tail for commit().
        """
        rows = self._step_swa_rows
        target_hidden = logits_output.hidden_states
        if rows is None or target_hidden is None or self._commit_op is None:
            raise RuntimeError(
                "The fused commit needs select_step_rows' SWA rows, the verify "
                "hidden and its warmed program."
            )
        state = bucket.state
        tensors: dict[str, torch.Tensor | bool | None] = dict(
            top_ids=None,
            top_logits=None,
            target_logits=None,
            target_hidden=target_hidden,
            draft_tokens=draft_result.draft_tokens,
            num_verify_drafts=draft_result.num_verify_drafts,
            candidate_ids=None,
            candidate_logits=None,
            forced_correct=None,
            forced_bonus=None,
            bonus_tokens=None,
            seq_lens=state.seq_lens,
            req_pool_indices=None,
            live_mask=bucket.live_mask,
            temperatures=None,
            top_ks=None,
            rng_step=None,
            positions=rows.flat_positions,
            cache_locs=rows.cache_locs,
            target_candidates=False,
        )
        has_top_k = logits_output.has_next_token_global_top_k
        if forced is not None and self._simulate_real_tokens:
            tensors["forced_correct"] = forced[0]
            if has_top_k:
                tensors["top_ids"] = logits_output.next_token_global_top_k_token_ids
            else:
                tensors["target_logits"] = logits_output.next_token_logits
        elif forced is not None:
            tensors["forced_correct"], tensors["forced_bonus"] = forced[0], forced[1]
            tensors["draft_tokens"] = forced[2]
        else:
            if has_top_k:
                tensors["top_ids"] = logits_output.next_token_global_top_k_token_ids
                tensors["top_logits"] = logits_output.next_token_global_top_k_logits
            else:
                tensors["target_logits"] = logits_output.next_token_logits
            tensors["bonus_tokens"] = state.bonus_tokens
            tensors["req_pool_indices"] = state.req_pool_indices
            if draft_result.draft_candidates is not None:
                tensors["candidate_ids"], tensors["candidate_logits"] = (
                    draft_result.draft_candidates
                )
                tensors["temperatures"] = bucket.temperatures
                tensors["top_ks"] = bucket.top_ks
                tensors["rng_step"] = self._rng_step
                tensors["target_candidates"] = bucket.target_candidates
        with self._block_draft_worker.draft_context(), torch.no_grad():
            accept, next_rng_step, kv_fence_tail = self._commit_op(**tensors)
        if next_rng_step is not None:
            self._rng_step = next_rng_step
        self._step_kv_fence_tail = kv_fence_tail
        return accept

    def _build_commit_op(self) -> Callable[..., tuple]:
        """The commit program: accept, the fused draft KV write, the kv_fence_tail.

        One program per (bucket, accept variant): the inputs that are tensors
        rather than None select the variant, and a simulated acceptance length
        comes in as a tensor, so it adds none.
        """
        drafter = self._block_draft_worker
        verifier = self.verifier
        num_verify_rows = self.num_verify_rows
        threshold_single = self._accept_threshold_single
        threshold_acc = self._accept_threshold_acc
        block_verification = self._block_verification
        simulated = self._simulate_acc_len > 0
        simulate_real_tokens = self._simulate_real_tokens

        def commit_step(
            *,
            top_ids: torch.Tensor | None,
            top_logits: torch.Tensor | None,
            target_logits: torch.Tensor | None,
            target_hidden: torch.Tensor,
            draft_tokens: torch.Tensor,
            num_verify_drafts: torch.Tensor,
            candidate_ids: torch.Tensor | None,
            candidate_logits: torch.Tensor | None,
            forced_correct: torch.Tensor | None,
            forced_bonus: torch.Tensor | None,
            bonus_tokens: torch.Tensor | None,
            seq_lens: torch.Tensor,
            req_pool_indices: torch.Tensor | None,
            live_mask: torch.Tensor,
            temperatures: torch.Tensor | None,
            top_ks: torch.Tensor | None,
            rng_step: torch.Tensor | None,
            positions: torch.Tensor,
            cache_locs: torch.Tensor,
            target_candidates: bool,
        ) -> tuple[AcceptResult, torch.Tensor | None, torch.Tensor]:
            next_rng_step = None
            if simulated and simulate_real_tokens and top_ids is not None:
                accept = accept_real_draft_top_k_step(
                    top_ids,
                    draft_tokens,
                    forced_correct,
                    num_verify_drafts,
                    seq_lens,
                    live_mask,
                )
            elif simulated and simulate_real_tokens:
                accept = accept_real_draft_step(
                    target_logits,
                    draft_tokens,
                    forced_correct,
                    num_verify_drafts,
                    seq_lens,
                    live_mask,
                )
            elif simulated:
                accept = verifier.ops.finalize_accept(
                    draft_tokens, forced_correct, forced_bonus, seq_lens, live_mask
                )
            else:
                accept, advanced_rng_step = verifier.accept(
                    logits_output=LogitsProcessorOutput(
                        next_token_logits=target_logits,
                        next_token_global_top_k_logits=top_logits,
                        next_token_global_top_k_token_ids=top_ids,
                    ),
                    draft_result=DraftResult(
                        draft_tokens=draft_tokens,
                        draft_logits=None,
                        num_verify_drafts=num_verify_drafts,
                        draft_candidates=(
                            None
                            if candidate_ids is None
                            else (candidate_ids, candidate_logits)
                        ),
                    ),
                    bucket=BucketState(
                        key=req_pool_indices,
                        state=SpecState(
                            bonus_tokens=bonus_tokens,
                            seq_lens=seq_lens,
                            req_pool_indices=req_pool_indices,
                        ),
                        live_mask=live_mask,
                        temperatures=temperatures,
                        top_ks=top_ks,
                        target_candidates=target_candidates,
                    ),
                    num_verify_rows=num_verify_rows,
                    rng_step=rng_step,
                    threshold_single=threshold_single,
                    threshold_acc=threshold_acc,
                    block_verification=block_verification,
                )
                # A greedy accept hands rng_step back unchanged; only a draw advances it.
                if temperatures is not None:
                    next_rng_step = advanced_rng_step
            kv_fence_tail = drafter.fused_write_draft_kv(
                target_hidden=target_hidden,
                positions=positions,
                cache_loc_2d=cache_locs,
                commit_lens=accept.accept_lens,
            )
            return accept, next_rng_step, kv_fence_tail

        return drafter.compile_step_op(commit_step)

    def _warmup_step_kernels(self) -> None:
        """Run the draft step and the fused commit once per bucket and accept variant.

        Every row is padding (pool row 0, length 0, nothing committed), so the
        kernels compile and run without reading or writing a request's KV.
        Buckets past the kernels' largest variant keep the unfused programs.
        """
        buckets = [
            bucket
            for bucket in self._bucket_sizes()
            if bucket <= self._step_kernel_max_bs
        ]
        drafter = self._block_draft_worker
        maps = self._verify_plan_maps()
        if self._draft_megakernel:
            drafter.build_draft_step(
                plan_maps=maps, num_verify_rows=self.num_verify_rows
            )
        if self._fused_kv_writer:
            self._commit_op = self._build_commit_op()
        rng_step = self._rng_step
        # The parity probe compares served steps, not these all-padding ones.
        parity_steps_left, self._parity_steps_left = self._parity_steps_left, 0
        with torch.no_grad():
            for padded_bs in buckets:
                for sampled in (False, True):
                    self._warmup_step_bucket(padded_bs, maps, sampled=sampled)
                _release_trace_memory()
        # A sampled candidate accept advanced it; serving starts from the same step.
        self._rng_step = rng_step
        self._parity_steps_left = parity_steps_left

    def _warmup_step_bucket(self, padded_bs: int, maps: int, *, sampled: bool) -> None:
        """One all-padding step through the step kernels at padded_bs."""
        bucket = self._padding_bucket(padded_bs, sampled=sampled)
        verify_input = TpuSpecVerifyInput.idle(
            verify_window_rows=self.verify_window_rows,
            padded_bs=padded_bs,
            device=self.device,
            plan_maps=maps,
        )
        self.select_step_rows(bucket, verify_input)
        draft_result = self._step_draft_result
        if draft_result is None:
            # Only the fused commit is on: drafts shaped like the draft forward's.
            draft_result = self._warmup_draft_result(bucket)
        if self._fused_kv_writer:
            self._fused_commit(
                bucket,
                draft_result,
                self._warmup_verify_output(bucket, draft_result),
                self._warmup_forced_accept(padded_bs),
            )
        self._step_draft_inputs = None
        self._step_swa_rows = None
        self._step_next_rng_step = None
        self._step_draft_result = None
        self._step_kv_fence_tail = None

    def _padding_bucket(self, padded_bs: int, *, sampled: bool) -> BucketState:
        """An all-padding bucket: greedy, or sampled on the target's candidates."""

        def zeros() -> torch.Tensor:
            # One tensor per field: serving never hands a program aliased inputs.
            return torch.zeros((padded_bs,), dtype=torch.int64, device=self.device)

        temperatures = top_ks = None
        if sampled:
            temperatures, top_ks, _, _ = self._sampling_param_warmup_args(padded_bs)
        return BucketState(
            key=zeros(),
            state=SpecState(
                bonus_tokens=zeros(), seq_lens=zeros(), req_pool_indices=zeros()
            ),
            live_mask=torch.zeros((padded_bs,), dtype=torch.bool, device=self.device),
            temperatures=temperatures,
            top_ks=top_ks,
            target_candidates=sampled,
        )

    def _warmup_draft_result(self, bucket: BucketState) -> DraftResult:
        """The draft forward's DraftResult for bucket, without running the draft."""
        padded_bs = bucket.state.seq_lens.shape[0]
        num_verify_drafts = self._all_drafts[padded_bs]
        if bucket.temperatures is None or bucket.top_ks is None:
            return DraftResult(
                draft_tokens=torch.zeros(
                    (padded_bs, self.num_drafts), dtype=torch.int64, device=self.device
                ),
                draft_logits=None,
                num_verify_drafts=num_verify_drafts,
            )
        # Materialized like the draft graph's flat hidden output.
        block_hidden = torch.zeros(
            (
                padded_bs * self._draft_block_width,
                self._draft_runner.model_config.hidden_size,
            ),
            dtype=self._draft_runner.dtype,
        ).to(self.device)
        sampled = self._sample_draft_block(
            block_hidden,
            bucket.state.bonus_tokens,
            self._block_draft_worker.warmup_draft_lattice(
                block_hidden=block_hidden, bonus_tokens=bucket.state.bonus_tokens
            ),
            bucket.temperatures,
            bucket.top_ks,
            bucket.state.req_pool_indices,
            target_candidates=True,
        )
        return DraftResult(
            draft_tokens=sampled.draft_tokens,
            draft_logits=sampled.draft_logits,
            num_verify_drafts=num_verify_drafts,
            verify_tokens=sampled.verify_tokens,
            draft_candidates=sampled.draft_candidates,
        )

    def _warmup_verify_output(
        self, bucket: BucketState, draft_result: DraftResult
    ) -> LogitsProcessorOutput:
        """Zero verify outputs in the logits form serving's verify returns for bucket."""
        rows = bucket.state.seq_lens.shape[0] * self.num_verify_rows
        target_runner = self.target_worker.model_runner
        hidden_states = torch.zeros(
            (rows, self._draft_runner.compile_policy.dflash_target_hidden_size),
            dtype=target_runner.dtype,
        ).to(self.device)
        mode = self._verify_logits_output_mode(bucket, draft_result)
        if mode is LogitsOutputMode.DISTRIBUTED_TOP_K:
            top_k_width = 1 if self._verify_argmax_only else self._verify_top_k_width
            return LogitsProcessorOutput(
                next_token_logits=None,
                hidden_states=hidden_states,
                next_token_global_top_k_logits=torch.zeros(
                    (rows, top_k_width), dtype=torch.float32, device=self.device
                ),
                next_token_global_top_k_token_ids=torch.zeros(
                    (rows, top_k_width), dtype=torch.int32, device=self.device
                ),
            )
        return LogitsProcessorOutput(
            next_token_logits=torch.zeros(
                (rows, target_runner.model_config.vocab_size),
                dtype=torch.float32,
                device=self.device,
            ),
            hidden_states=hidden_states,
        )

    def _warmup_forced_accept(
        self, padded_bs: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """_simulated_accept's tensors without its host draw, which warmup must not take."""
        if self._simulate_acc_len <= 0:
            return None
        return (
            self._simulated_correct[(padded_bs, 0)],
            self._simulated_bonus[padded_bs],
            self._simulated_drafts[(padded_bs, self.num_drafts)],
        )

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
