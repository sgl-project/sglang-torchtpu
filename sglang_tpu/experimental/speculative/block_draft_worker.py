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
from sglang_tpu.experimental.speculative.draft_kv_retention import (
    selects_retained_extend_rows,
)
from sglang_tpu.experimental.speculative.draft_worker import TpuDraftWorker
from sglang_tpu.experimental.speculative.spec_ops import sample_tokens
from sglang_tpu.experimental.speculative.spec_types import (
    TpuSpecVerifyInput,
    VerifyRows,
)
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


class DraftStep(NamedTuple):
    """Outputs of a draft megakernel step: select_block_step's, then the drafts.

    Attributes:
      rows: One VerifyRows per map packed in TpuSpecVerifyInput.verify_plan.
      next_rng_step: [1] int64 rng_step + 1.
      draft_tokens: [pbs, gamma] drafts; rows with top_k <= 1 hold the greedy path.
      candidate_ids: [pbs, gamma, K] candidates q is supported on.
      candidate_logits: [pbs, gamma, K] float32 score rows q was drawn from.
      verify_tokens: flat [pbs * (gamma + 1)] verify input.
    """

    rows: tuple[VerifyRows, ...]
    next_rng_step: torch.Tensor
    draft_tokens: torch.Tensor
    candidate_ids: torch.Tensor
    candidate_logits: torch.Tensor
    verify_tokens: torch.Tensor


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
    """

    block_width: int
    mask_token_id: int
    # Set by alloc_memory_pool when the draft KV lives in a per-request ring.
    kv_ring: DraftKvRing | None = None
    kv_ring_floors: DraftKvRingFloors | None = None
    # Whether the worker seeds per-request draft state after extend and commit.
    seeds_draft_state = False
    # SGLANG_TPU_DFLASH_DRAFT_MEGAKERNEL / SGLANG_TPU_DFLASH_FUSED_KV_WRITER, set by a
    # drafter that supports them: the draft step and the verify-path KV write run as
    # one program each (draft_step, fused_write_draft_kv).
    draft_megakernel = False
    fused_kv_writer = False
    # Largest batch bucket those programs are built for; larger buckets keep the
    # draft forward and the per-layer writer.
    step_kernel_max_requests = 0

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

    @property
    def draft_window(self) -> int | None:
        """Sliding window of a windowed (all-SWA) draft in an SWAKVPool, else None."""
        if (
            self.kv_ring is not None
            or self.swa_ring_pool is not None
            or not isinstance(self.model_runner.token_to_kv_pool, SWAKVPool)
        ):
            return None
        window = self._draft_model().get_attention_sliding_window_size()
        if window is None:
            raise ValueError("A draft in the SWA pool needs sliding_attention layers.")
        return window

    def precompile_draft(self) -> None:
        # Before any draft program compiles: the kernels' packed weights join the
        # draft model's graph inputs.
        self._install_step_kernels()
        self._compile_policy().precompile_draft(
            self.model_runner.attn_backend,
            kv_writer=self._write_draft_kv_eager,
            block_width=self.block_width,
        )
        if (
            self.full_to_swa is not None
            and self.draft_window is not None
            and selects_retained_extend_rows(get_disagg().disaggregation_mode)
        ):
            self._precompile_extend_row_gather()

    def extend_row_bucket(self, num_rows: int) -> int:
        """Token bucket the extend KV writer pads num_rows to."""
        t_bucketer = self._compile_policy().t_bucketer
        assert t_bucketer is not None
        return t_bucketer.next_bucket(num_rows)

    def _install_step_kernels(self) -> None:
        """Validate and attach the fused step kernels' weights; a no-op without them."""

    def draft_kv_pool(self) -> TpuFusedMHATokenToKVPool:
        """The fused pool the dense draft layers write: a hybrid-SWA draft's SWA sub-pool."""
        kv_pool = self.model_runner.token_to_kv_pool
        if isinstance(kv_pool, SWAKVPool):
            kv_pool = kv_pool.swa_kv_pool
        if not isinstance(kv_pool, TpuFusedMHATokenToKVPool):
            raise TypeError(
                f"{type(self).__name__} needs TpuFusedMHATokenToKVPool, got {type(kv_pool)}."
            )
        return kv_pool

    def compile_step_op(self, fn: Callable) -> Callable:
        """fn as one program per input shape over the draft's weights and KV pool."""
        return self._compile_policy().compile_draft_op(fn, uses_kv_pool=True)

    def build_draft_step(self, *, plan_maps: int, num_verify_rows: int) -> None:
        """Build draft_step's program for a verify plan of plan_maps slot maps."""
        raise NotImplementedError(f"{type(self).__name__} has no draft megakernel.")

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
        """Row selection, the block draft and its sampling in one program.

        window_plan is window_plan()'s tensor; rows with top_k <= 1 draft greedily,
        so an all-greedy bucket passes ones.
        """
        raise NotImplementedError(f"{type(self).__name__} has no draft megakernel.")

    def window_plan(self, verify_input: TpuSpecVerifyInput) -> torch.Tensor:
        """Device [pbs, pages + 1] page table of each request's draft window."""
        raise NotImplementedError(f"{type(self).__name__} has no draft megakernel.")

    def fused_write_draft_kv(
        self,
        *,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        cache_loc_2d: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> torch.Tensor:
        """The verify-path draft KV write through the fused writer, traced into the
        commit program; returns the kv_fence_tail."""
        raise NotImplementedError(f"{type(self).__name__} has no fused KV writer.")

    def gather_extend_rows(
        self, target_hidden: torch.Tensor, row_index: torch.Tensor
    ) -> torch.Tensor:
        """Rows row_index (a [bucket] int32 device tensor) of the extend's target hidden."""
        assert row_index.dtype == torch.int32, row_index.dtype
        return torch.index_select(target_hidden, 0, row_index)

    def _precompile_extend_row_gather(self) -> None:
        # Every (hidden bucket, smaller row bucket) pair the extend can gather.
        compile_policy = self._compile_policy()
        t_bucketer = compile_policy.t_bucketer
        assert t_bucketer is not None
        device = self.model_runner.device
        for rows in t_bucketer.buckets:
            target_hidden = torch.zeros(
                (rows, compile_policy.dflash_target_hidden_size),
                dtype=self.model_runner.dtype,
                device=device,
            )
            for kept in t_bucketer.buckets:
                if kept < rows:
                    self.gather_extend_rows(
                        target_hidden,
                        torch.zeros((kept,), dtype=torch.int32, device=device),
                    )

    def write_draft_kv(
        self,
        *,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        cache_loc: torch.Tensor,
        cache_loc_2d: torch.Tensor | None = None,
        commit_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project target hidden into the draft context KV (extend: all rows; commit: accepted).

        Returns the writer's kv_fence_tail.
        """
        # Pads to the warmed bucket, then runs the compiled _write_draft_kv_eager.
        tail = self._compile_policy().append_target_hidden_to_draft_kv_by_loc_tpu(
            target_hidden=target_hidden,
            cache_loc=cache_loc,
            positions=positions,
            cache_loc_2d=cache_loc_2d,
            commit_lens=commit_lens,
        )
        assert tail is not None
        return tail

    def _write_draft_kv_eager(
        self,
        *,
        target_hidden: torch.Tensor,
        cache_loc: torch.Tensor,
        positions: torch.Tensor,
        cache_loc_2d: torch.Tensor | None = None,
        commit_lens: torch.Tensor | None = None,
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
