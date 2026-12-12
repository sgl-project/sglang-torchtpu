"""Block-parallel draft model holder for TpuBlockSpecWorker, in place of a draft TpModelWorker."""

from __future__ import annotations

import copy
import dataclasses
import math
from abc import abstractmethod
from collections.abc import Callable
from typing import NamedTuple

import msgspec
import torch
from torch import nn

from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.utils.common import PPMissingLayer
from sglang.srt.lora.layers import unwrap_lora_layer
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.kv_cache_configurator import draft_loc_space_scale
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig
from sglang.srt.models.dflash import DFlashDraftModel
from sglang.srt.runtime_context import get_disagg, get_parallel, get_schedule, get_spec
from sglang_tpu.dflash_draft_kv_write import dflash_write_draft_kv
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.compilation.block_compile_policy import (
    TpuBlockSpecDecodeCompilePolicyMixin,
)
from sglang_tpu.experimental.speculative.dflash.draft_kv_ring import (
    DraftKvRing,
    DraftKvRingFloors,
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
    syncs it; DFlash2 and DSpark instead walk their whole block on rng_step, unsynced.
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
    # Set by alloc_memory_pool when the draft KV lives in a per-request ring.
    kv_ring: DraftKvRing | None = None
    kv_ring_floors: DraftKvRingFloors | None = None
    # Whether the worker seeds per-request draft state after extend and commit.
    seeds_draft_state = False

    def _draft_model_config(self, model_config: ModelConfig) -> ModelConfig:
        # The KV writer fills one pool: a draft mixing window and full layers keeps
        # every layer in the full pool, its window layers masking by position.
        if model_config.is_hybrid_swa and model_config.full_attention_layer_ids:
            model_config.is_hybrid_swa = model_config.is_layer_types_hybrid_swa = False
            model_config.swa_attention_layer_ids = None
            model_config.full_attention_layer_ids = None
        return model_config

    def alloc_memory_pool(
        self,
        memory_pool_config: MemoryPoolConfig | None = None,
        req_to_token_pool: ReqToTokenPool | None = None,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator | None = None,
    ) -> None:
        if not tpu_envs.SGLANG_TPU_DFLASH_DRAFT_KV_RING.get():
            super().alloc_memory_pool(
                memory_pool_config=memory_pool_config,
                req_to_token_pool=req_to_token_pool,
                token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            )
            return
        assert memory_pool_config is not None and req_to_token_pool is not None
        self.kv_ring = self._create_kv_ring()
        num_req_rows, width = req_to_token_pool.req_to_token.shape
        self.kv_ring_floors = DraftKvRingFloors(num_req_rows)
        # The draft never allocates rows; it only reads its own page table.
        draft_req_pool = copy.copy(req_to_token_pool)
        draft_req_pool.req_to_token = self.kv_ring.req_to_token(
            num_req_rows=num_req_rows, width=width
        )
        # The configurator widens a replicated draft's pool under DCP; undo it.
        loc_scale = draft_loc_space_scale(
            hf_config=self.model_runner.model_config.hf_config,
            use_mla_backend=self.model_runner.use_mla_backend,
            dcp_size=get_parallel().attn_dcp_size,
        )
        ring_config = dataclasses.replace(
            memory_pool_config,
            max_total_num_tokens=math.ceil(
                self.kv_ring.num_tokens(num_req_rows) / loc_scale
            ),
        )
        super().alloc_memory_pool(
            memory_pool_config=ring_config,
            req_to_token_pool=draft_req_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
        )
        if (
            isinstance(self.model_runner.token_to_kv_pool, SWAKVPool)
            or self.swa_ring_pool is not None
        ):
            # Its page table goes through full_to_swa or its own SWA ring, which
            # would map the constant ring pages to unrelated SWA slots.
            raise NotImplementedError(
                "SGLANG_TPU_DFLASH_DRAFT_KV_RING does not support a hybrid-SWA "
                "draft KV pool."
            )
        assert self.model_runner.token_to_kv_pool.size >= self.kv_ring.num_tokens(
            num_req_rows
        ), (self.model_runner.token_to_kv_pool.size, self.kv_ring)

    def init_cuda_graphs(self) -> None:
        super().init_cuda_graphs()
        self.restore_kv_ring_table()

    def restore_kv_ring_table(self) -> None:
        """Rewrite the ring's constant page table after the draft warmups.

        Their dummy batches seed req_to_token rows like an allocator's (the spec
        compile policy's _seed_dummy_req_to_token points row 1 at page 0), but
        here the table is the ring map, which no allocator ever rewrites: left
        dirty, a request in row 1 would draft on page 0 instead of its ring.
        """
        if self.kv_ring is None:
            return
        table = self.model_runner.req_to_token_pool.req_to_token
        num_req_rows, width = table.shape
        table.copy_(self.kv_ring.req_to_token(num_req_rows=num_req_rows, width=width))

    def _create_kv_ring(self) -> DraftKvRing:
        hf_config = self.model_runner.model_config.hf_config
        layer_types = hf_config.layer_types
        window = hf_config.sliding_window
        if not window or any(t != "sliding_attention" for t in layer_types):
            raise ValueError(
                "SGLANG_TPU_DFLASH_DRAFT_KV_RING needs every draft layer to use a "
                f"sliding window; got layer_types={layer_types}, window={window}."
            )
        if get_disagg().disaggregation_mode in ("prefill", "decode"):
            raise NotImplementedError("The draft KV ring does not ship P/D hidden.")
        return DraftKvRing.create(
            window=window,
            verify_width=get_spec().speculative_num_draft_tokens,
            page_size=get_schedule().page_size,
        )

    @abstractmethod
    def sample_drafts(
        self,
        *,
        block_hidden: torch.Tensor,
        bonus_tokens: torch.Tensor,
        draft_lattice: DraftLattice | None,
        sampler: DraftSampler,
        req_pool_indices: torch.Tensor,
    ) -> SampledDrafts:
        """Sampled [pbs, gamma] drafts and the [pbs, gamma, V] logits q was drawn from.

        block_hidden is the flat [pbs * block_width, H] draft block output. The greedy
        drafts come from the draft graph itself (sample_draft_tokens_tpu).
        """

    def seed_draft_state(
        self,
        *,
        target_hidden: torch.Tensor,
        last_rows: torch.Tensor,
        stride: int,
        req_pool_indices: torch.Tensor,
    ) -> None:
        """Seed request i's draft state from target_hidden row i * stride + last_rows[i]."""
        raise NotImplementedError(f"{type(self).__name__} keeps no draft state.")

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
    ) -> torch.Tensor | tuple[torch.Tensor, AcceptResult]:
        """Project target hidden into the draft context KV (extend: all rows; commit: accepted).

        Returns the writer's kv_fence_tail: with pack_tokens (commit's accept
        tokens), the packed result (packed_result.pack_result_device). With
        accept_plan (SGLANG_TPU_DSV41_ACCEPT_IN_WRITER; in place of commit_lens
        and pack_tokens) the writer computes the accept first, in its program:
        returns the packed result and the AcceptResult, whose live_mask is the
        plan's (the bucket's) tensor.
        """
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
        # (packed, *AcceptResult without live_mask): live_mask passes through the
        # accept unchanged, so the bucket's tensor is re-attached rather than
        # returned from the program as an input.
        assert len(out) == 9, len(out)
        return out[0], AcceptResult(*out[1:8], accept_plan.live_mask, out[8])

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
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        accept = None
        if accept_variant is not None:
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
    ) -> torch.Tensor:
        kv_pool = self.model_runner.token_to_kv_pool
        if isinstance(kv_pool, DeepSeekV4TokenToKVPool):
            return _write_deepseek_v4_draft_kv(
                draft_model=self.model_runner.model,
                pool=kv_pool,
                target_hidden=target_hidden,
                positions=positions,
                swa_loc=swa_commit_records(cache_loc, cache_loc_2d, commit_lens),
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
