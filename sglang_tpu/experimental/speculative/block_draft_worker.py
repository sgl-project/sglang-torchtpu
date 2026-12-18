"""Block-parallel draft model holder for TpuBlockSpecWorker, in place of a draft TpModelWorker."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable
from typing import NamedTuple

import msgspec
import torch
from torch import nn

from sglang.srt.layers.utils.common import PPMissingLayer
from sglang.srt.lora.layers import unwrap_lora_layer
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.models.dflash import DFlashDraftModel
from sglang.srt.runtime_context import get_disagg
from sglang_tpu.dflash_draft_kv_write import dflash_write_draft_kv
from sglang_tpu.experimental.compilation.block_compile_policy import (
    TpuBlockSpecDecodeCompilePolicyMixin,
)
from sglang_tpu.experimental.speculative.draft_worker import TpuDraftWorker
from sglang_tpu.experimental.speculative.packed_result import pack_result_device
from sglang_tpu.experimental.speculative.spec_ops import FUSED_ACCEPT, sample_tokens
from sglang_tpu.experimental.speculative.spec_types import AcceptResult, PendingAccept

# The fused writer returns AcceptResult minus live_mask positionally
# (_write_draft_kv_eager) and write_draft_kv rebuilds it: pin the field order.
assert AcceptResult._fields[7:] == ("live_mask", "last_steps"), AcceptResult._fields
from sglang_tpu.kv_pool import TpuFusedMHATokenToKVPool

# (step_logits [pbs, V], step_idx) -> sampled [pbs] tokens.
DraftSampler = Callable[[torch.Tensor, int], torch.Tensor]
# The draft graph's LogitsProcessorOutput.next_draft_lattice.
DraftLattice = tuple[torch.Tensor, torch.Tensor]


class SampledDrafts(NamedTuple):
    """Sampled [pbs, gamma] drafts and the q they were drawn from.

    q is either dense draft_logits [pbs, gamma, V] or draft_candidates (ids,
    logits) [pbs, gamma, K]; verify_tokens is set when the sampler built them.
    """

    draft_tokens: torch.Tensor
    draft_logits: torch.Tensor | None
    verify_tokens: torch.Tensor | None
    draft_candidates: tuple[torch.Tensor, torch.Tensor] | None = None


class DraftSampling(msgspec.Struct, frozen=True):
    """Per-row draft sampling params, the TP sync and the hash_uniforms step.

    Called as a DraftSampler it samples one dense step from the TPU generator and
    syncs it; DFlash2 instead walks its whole lattice on rng_step, unsynced.
    """

    temperatures: torch.Tensor
    top_ks: torch.Tensor
    sync: Callable[[torch.Tensor], torch.Tensor]
    rng_step: torch.Tensor
    # BucketState.target_candidates: the verify accepts a q on candidates.
    target_candidates: bool

    def __call__(self, step_logits: torch.Tensor, step_idx: int) -> torch.Tensor:
        del step_idx
        return self.sync(
            sample_tokens(
                logits=step_logits, temperatures=self.temperatures, top_ks=self.top_ks
            )
        )


class TpuBlockDraftWorker(TpuDraftWorker):
    """Block-parallel drafter; owns the draft context KV writer.

    DFlash and DSpark diverge only here: the subclass validates its draft model,
    sets the block geometry and attaches the target modules in __init__, and
    samples drafts from the block hidden.

    Attributes:
      block_width: Rows per request in the draft block forward [r, m, ..., m].
      mask_token_id: Token filling the block after the root token.
      pack_result_d2h: Commit packs the result (SGLANG_TPU_DSV41_PACKED_RESULT_D2H);
        set by the spec worker before the draft precompiles.
    """

    block_width: int
    pack_result_d2h: bool = False
    mask_token_id: int

    @abstractmethod
    def sample_drafts(
        self,
        *,
        block_hidden: torch.Tensor,
        bonus_tokens: torch.Tensor,
        draft_lattice: DraftLattice | None,
        sampler: DraftSampler,
    ) -> SampledDrafts:
        """Sampled [pbs, gamma] drafts and the [pbs, gamma, V] logits q was drawn from.

        block_hidden is the [pbs, block_width, H] draft block output. The greedy
        drafts come from the draft graph itself (sample_draft_tokens_tpu).
        """

    def warmup_draft_lattice(
        self, *, block_hidden: torch.Tensor, bonus_tokens: torch.Tensor
    ) -> DraftLattice | None:
        """Stand-in for the draft graph's lattice when warmup samples a synthetic block."""
        del block_hidden, bonus_tokens
        return None

    @property
    def full_to_swa(self) -> torch.Tensor | None:
        """Host full-to-SWA slot map when the draft KV lives in the SWA sub-pool, else None."""
        pool = self.model_runner.token_to_kv_pool
        allocator = self.model_runner.token_to_kv_pool_allocator
        if self.swa_ring_pool is not None:
            return None
        if isinstance(pool, DeepSeekV4TokenToKVPool):
            # Every DeepSeek-V4 draft stage is an SWA layer.
            return allocator.full_to_swa_index_mapping
        if not isinstance(pool, SWAKVPool):
            return None
        assert isinstance(allocator, SWATokenToKVPoolAllocator), type(allocator)
        return pool.full_to_swa_index_mapping

    @property
    def swa_ring_pool(self):
        """The DeepSeek-V4.1 draft pool when its SWA KV is a per-request ring, else None."""
        from sglang_tpu.models.deepseek_v41.memory_pool import DSV41TPUTokenToKVPool

        pool = self.model_runner.token_to_kv_pool
        if (
            isinstance(pool, DSV41TPUTokenToKVPool)
            and pool.swa_req_ring_size is not None
        ):
            return pool
        return None

    def precompile_draft(self) -> None:
        # The policy exists only once init_cuda_graphs built it.
        self._compile_policy().pack_result_d2h = self.pack_result_d2h
        self._compile_policy().precompile_draft(
            self.model_runner.attn_backend,
            kv_writer=self._write_draft_kv_eager,
            block_width=self.block_width,
        )

    def write_draft_kv(
        self,
        *,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        cache_loc: torch.Tensor,
        cache_loc_2d: torch.Tensor | None = None,
        commit_lens: torch.Tensor | None = None,
        pack_tokens: torch.Tensor | None = None,
        accept_plan: PendingAccept | None = None,
        row_index: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, AcceptResult]:
        """Project target hidden into the draft context KV (extend: all rows; commit: accepted).

        Returns the writer's kv_fence_tail: with pack_tokens (commit's accept
        tokens), the packed result (packed_result.pack_result_device). With
        accept_plan (SGLANG_TPU_DSV41_ACCEPT_IN_WRITER; in place of commit_lens
        and pack_tokens) the writer computes the accept first, in its program:
        returns the packed result and the AcceptResult, whose live_mask is the
        plan's (the bucket's) tensor. With row_index
        (extend only; SGLANG_TPU_DSV41_FOLDED_ROWS_IN_WRITER) the writer writes
        target_hidden[row_index], gathered as its first op.
        """
        if row_index is not None and (
            accept_plan is not None or cache_loc_2d is not None
        ):
            raise ValueError("row_index gathers an extend's rows (no verify forms).")
        if accept_plan is not None:
            return self._write_draft_kv_accept(
                target_hidden=target_hidden,
                positions=positions,
                cache_loc=cache_loc,
                cache_loc_2d=cache_loc_2d,
                commit_lens=commit_lens,
                pack_tokens=pack_tokens,
                accept_plan=accept_plan,
            )
        # Pads to the warmed bucket, then runs the compiled _write_draft_kv_eager.
        # pack_tokens is forwarded only when given: other calls keep their structure.
        extra = {} if pack_tokens is None else {"pack_tokens": pack_tokens}
        if row_index is not None:
            extra["row_index"] = row_index
        tail = self._compile_policy().append_target_hidden_to_draft_kv_by_loc_tpu(
            target_hidden=target_hidden,
            cache_loc=cache_loc,
            positions=positions,
            cache_loc_2d=cache_loc_2d,
            commit_lens=commit_lens,
            **extra,
        )
        assert tail is not None
        return tail

    def _write_draft_kv_accept(
        self,
        *,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        cache_loc: torch.Tensor,
        cache_loc_2d: torch.Tensor | None,
        commit_lens: torch.Tensor | None,
        pack_tokens: torch.Tensor | None,
        accept_plan: PendingAccept,
    ) -> tuple[torch.Tensor, AcceptResult]:
        """write_draft_kv's fused-accept form (SGLANG_TPU_DSV41_ACCEPT_IN_WRITER)."""
        if not self.pack_result_d2h:
            raise ValueError("The fused accept writer needs the packed result.")
        if commit_lens is not None or pack_tokens is not None:
            raise ValueError("accept_plan replaces commit_lens and pack_tokens.")
        if cache_loc_2d is None:
            raise ValueError("accept_plan is a verify commit's (cache_loc_2d).")
        # The policy canonicalises the inputs first (canonical_accept_inputs: the
        # layout the standalone op got from compiled_op's wrapper).
        out = self._compile_policy().append_target_hidden_to_draft_kv_by_loc_tpu(
            target_hidden=target_hidden,
            cache_loc=cache_loc,
            positions=positions,
            cache_loc_2d=cache_loc_2d,
            accept_variant=accept_plan.variant,
            accept_inputs=accept_plan.inputs,
        )
        return fused_accept_outputs(out, accept_plan.live_mask)

    def _write_draft_kv_eager(
        self,
        *,
        target_hidden: torch.Tensor,
        cache_loc: torch.Tensor,
        positions: torch.Tensor,
        cache_loc_2d: torch.Tensor | None = None,
        commit_lens: torch.Tensor | None = None,
        pack_tokens: torch.Tensor | None = None,
        accept_variant: str | None = None,
        accept_inputs: tuple[torch.Tensor, ...] | None = None,
        row_index: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        accept = None
        if accept_variant is not None:
            from sglang_tpu.models.deepseek_v41 import sc_wait_fills

            front = sc_wait_fills.active_commit_front()
            if front is not None and front.variant == accept_variant:
                accept = sc_wait_fills.finish_sim_accept(
                    front, accept_inputs[0], accept_inputs[1], accept_inputs[5]
                )
            else:
                # SGLANG_TPU_DSV41_ACCEPT_IN_WRITER: the accept op's whole body, traced
                # here ahead of the KV write that commits its lengths.
                accept = FUSED_ACCEPT[accept_variant](*accept_inputs)
            commit_lens, pack_tokens = accept.accept_lens, accept.accept_tokens
        tail = self._write_draft_kv_tail(
            target_hidden=target_hidden,
            cache_loc=cache_loc,
            positions=positions,
            cache_loc_2d=cache_loc_2d,
            commit_lens=commit_lens,
            # Forwarded only when given: other forms keep their structure.
            **({} if row_index is None else {"row_index": row_index}),
        )
        if pack_tokens is None:
            return tail
        # In this compiled program, after the KV write the tail reads: the packed
        # result is the step's kv_fence_tail and its one D2H (packed_result.py).
        assert commit_lens is not None
        packed = pack_result_device(pack_tokens, commit_lens, tail)
        if accept is None:
            return packed
        # Every AcceptResult field but live_mask (an input, re-attached on the host
        # by _write_draft_kv_accept), in field order.
        return (packed, *accept[:7], accept.last_steps)

    def _write_draft_kv_tail(
        self,
        *,
        target_hidden: torch.Tensor,
        cache_loc: torch.Tensor,
        positions: torch.Tensor,
        cache_loc_2d: torch.Tensor | None,
        commit_lens: torch.Tensor | None,
        row_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if row_index is not None:
            # SGLANG_TPU_DSV41_FOLDED_ROWS_IN_WRITER: the folded-row drop's gather
            # (hooks.drop_tpu_dsv41_folded_rows), first in this program, so it
            # feeds the projection instead of materializing in its own.
            target_hidden = target_hidden[row_index]
        kv_pool = self.model_runner.token_to_kv_pool
        if isinstance(kv_pool, DeepSeekV4TokenToKVPool):
            from sglang_tpu.models.deepseek_v41 import sc_wait_fills

            front = sc_wait_fills.active_commit_front()
            swa_loc = (
                front.swa_loc
                if front is not None and front.swa_loc is not None
                else swa_commit_records(cache_loc, cache_loc_2d, commit_lens)
            )
            return _write_deepseek_v4_draft_kv(
                draft_model=self.model_runner.model,
                pool=kv_pool,
                target_hidden=target_hidden,
                positions=positions,
                swa_loc=swa_loc,
            )
        # The fused rpa_v3 pool forbids set_kv_buffer (write_target_hidden_kv);
        # dense DFlash and DSpark drafts share one K/V layout and Pallas writer.
        if isinstance(kv_pool, SWAKVPool):
            # Every layer of a hybrid-SWA draft is SWA; callers pass SWA slots.
            kv_pool = kv_pool.swa_kv_pool
        if not isinstance(kv_pool, TpuFusedMHATokenToKVPool):
            raise TypeError(
                f"{type(self).__name__} needs TpuFusedMHATokenToKVPool, got {type(kv_pool)}."
            )
        draft_model = self._draft_model()
        dflash_write_draft_kv(
            draft_model=draft_model,
            kv_pool=kv_pool,
            ctx_hidden=draft_model.project_target_hidden(target_hidden),
            ctx_positions=positions,
            ctx_cache_loc=cache_loc,
            cache_loc_2d=cache_loc_2d,
            commit_lens=commit_lens,
            max_num_reqs=self.model_runner.req_to_token_pool.size,
        )
        # Read inside the compiled writer, after the write: the TPU KV free fence's tail.
        # A new tensor, not a view of the pool: the copy thread reads it after the
        # next step donates the pool, and an indexed view lowers to an as_strided
        # that relayouts the whole tiled layer on every write. Reducing a slice of
        # the two untiled leading dims avoids both.
        return kv_pool.kv_buffer[-1][:1, :1].to(torch.float32).sum(dim=(1, 2, 3, 4))

    def _draft_model(self) -> DFlashDraftModel:
        model = self.model_runner.model
        if not isinstance(model, DFlashDraftModel):
            raise TypeError(f"Expected a dense DFlash-family draft, got {type(model)}.")
        return model

    def _compile_policy(self) -> TpuBlockSpecDecodeCompilePolicyMixin:
        compile_policy = self.model_runner.compile_policy
        if not isinstance(compile_policy, TpuBlockSpecDecodeCompilePolicyMixin):
            raise TypeError(
                "The block draft needs TpuBlockSpecDecodeCompilePolicyMixin, got "
                f"{type(compile_policy).__name__}."
            )
        return compile_policy


def fused_accept_outputs(
    out: tuple[torch.Tensor, ...], live_mask: torch.Tensor
) -> tuple[torch.Tensor, AcceptResult]:
    """The fused-accept writer program's outputs as (packed result, AcceptResult)."""
    # (packed, *AcceptResult without live_mask): live_mask passes through the
    # accept unchanged, so the bucket's tensor is re-attached rather than
    # returned from the program as an input.
    assert len(out) == 9, len(out)
    return out[0], AcceptResult(*out[1:8], live_mask, out[8])


def swa_commit_records(
    cache_loc: torch.Tensor,
    cache_loc_2d: torch.Tensor | None,
    commit_lens: torch.Tensor | None,
) -> torch.Tensor:
    """[T] int32 SWA slots of the rows to write; -1 skips a row.

    Extend writes every row; verify commit writes the first commit_lens columns,
    as core TargetHiddenKvInjector masks them.
    """
    if cache_loc_2d is None:
        return cache_loc.to(torch.int32)
    assert commit_lens is not None
    cols = torch.arange(cache_loc_2d.shape[1], device=cache_loc_2d.device)
    committed = cols.unsqueeze(0) < commit_lens.to(cols.dtype).unsqueeze(-1)
    records = torch.where(committed, cache_loc_2d, torch.full_like(cache_loc_2d, -1))
    return records.reshape(-1).to(torch.int32)


def _write_deepseek_v4_draft_kv(
    *,
    draft_model: nn.Module,
    pool: DeepSeekV4TokenToKVPool,
    target_hidden: torch.Tensor,
    positions: torch.Tensor,
    swa_loc: torch.Tensor,
) -> torch.Tensor:
    """Every stage's context KV through the draft's own writer, as core
    TargetHiddenKvInjector; returns the last stage's KV free fence tail."""
    draft_model.write_target_hidden_kv(
        main_hidden=target_hidden, swa_loc=swa_loc, positions=positions, pool=pool
    )
    pages = pool.get_swa_raw_buffer(draft_model.stages[-1].self_attn.layer_id)
    # A reduction, not a view: the copy thread reads it after later donations.
    return pages[:1, :1].to(torch.float32).sum(dim=(1, 2))


def target_input_embedding(target_model: nn.Module) -> nn.Module | None:
    """The target embedding the block draft embeds with; None on a PP stage without it."""
    embedding = target_model.get_input_embeddings()
    if not isinstance(embedding, PPMissingLayer):
        return unwrap_lora_layer(embedding)
    # Only the first PP stage holds it; a PD prefill only writes draft KV, never embeds.
    if get_disagg().disaggregation_mode != "prefill":
        raise NotImplementedError(
            "The block draft needs the target embedding, which this pipeline "
            "stage does not hold; PP serves block drafts on a PD prefill only."
        )
    return None
