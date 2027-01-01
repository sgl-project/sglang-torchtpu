# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import dataclasses
import functools
from abc import ABC, abstractmethod
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.attention.pallas.batched_rpa import configs, utils


class FieldOffset:
    """A Python descriptor that generates the `.at[pos + offset]` lazy lookup.

    This is necessary because JAX does not support dynamically slicing a
    range (e.g. `data.at[pos:pos+4]`) using traced indices inside a loop,
    but it natively supports retrieving/updating single dynamically-indexed
    elements (e.g. `data.at[pos+1]`).
    """

    def __init__(self, offset: int | None = None, is_abstract: bool = False):
        if offset is None:
            assert is_abstract

        self.offset = offset
        self.__isabstractmethod__ = is_abstract

    def __get__(self, obj, objtype=None):
        return obj.data.at[obj.pos + self.offset]


@dataclasses.dataclass(frozen=True)
class DmaNew(ABC):
    data: Any
    pos: Any

    # HBM address to fetch new KV tokens from
    fetch_hbm = FieldOffset(is_abstract=True)
    # VMEM offset within the block where new tokens are placed
    fetch_vmem = FieldOffset(is_abstract=True)
    # HBM address to write the updated KV cache block back to
    wb_hbm = FieldOffset(is_abstract=True)
    # VMEM offset of the cache block to write back
    wb_vmem = FieldOffset(is_abstract=True)
    # Bitpacked: Flags for whether to fetch or write back new tokens.
    _flags = FieldOffset(is_abstract=True)

    @staticmethod
    @abstractmethod
    def num_fields() -> int: ...

    @abstractmethod
    def set_flags(self, fetch_val, wb_val): ...

    @property
    @abstractmethod
    def fetch_val(self): ...

    @property
    @abstractmethod
    def wb_val(self): ...


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class SeqAlongLaneDmaNew(DmaNew):
    fetch_hbm = FieldOffset(0)
    fetch_vmem = FieldOffset(1)
    wb_hbm = FieldOffset(2)
    wb_vmem = FieldOffset(3)
    _flags = FieldOffset(4)

    @staticmethod
    def num_fields() -> int:
        return 5

    @property
    def fetch_val(self):
        return self._flags[...] & 1

    @property
    def wb_val(self):
        return (self._flags[...] >> 1) & 1

    def set_flags(self, fetch_val, wb_val):
        self._flags[...] = fetch_val | (wb_val << 1)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class HeadAlongSublaneDmaNew(DmaNew):
    wb_hbm = FieldOffset(0)
    fetch_hbm = FieldOffset(1)
    fetch_vmem = FieldOffset(2)
    wb_vmem = FieldOffset(2)
    # fetch size in the low 16 bits, writeback size in the high 16 (a page is
    # at most 2**16 tokens). They differ under context parallelism, where a
    # rank fetches every new token but writes back only its own pages.
    _flags = FieldOffset(3)

    @staticmethod
    def num_fields() -> int:
        return 4

    @property
    def fetch_val(self):
        return self._flags[...] & 0xFFFF

    @property
    def wb_val(self):
        return self._flags[...] >> 16

    def set_flags(self, fetch_val, wb_val):
        self._flags[...] = fetch_val | (wb_val << 16)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class SmemWrapper:
    """Maps physical 1-D data into logical N-D representation."""

    data: Any
    shape: tuple[int, ...] = dataclasses.field(metadata=dict(static=True))

    @classmethod
    def create_shape_dtype(cls, shape):
        return cls(data=jax.ShapeDtypeStruct((np.prod(shape),), jnp.int32), shape=shape)

    def _get_pos(self, indices):
        if not isinstance(indices, tuple):
            indices = (indices,)
        strides = pl.strides_from_shape(self.shape)
        assert len(strides) == len(indices)

        pos = 0
        for stride, idx in zip(strides, indices):
            pos += stride * idx
        return pos

    def __getitem__(self, indices):
        return self.data[self._get_pos(indices)]

    def __setitem__(self, indices, value):
        self.data[self._get_pos(indices)] = value


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class SmemArrayOfStructs(SmemWrapper):
    """Maps physical 1-D data into logical Array of Structs."""

    struct_cls: type[DmaNew] = dataclasses.field(metadata=dict(static=True))
    struct_size: int = dataclasses.field(metadata=dict(static=True))

    @classmethod
    def create_shape_dtype(cls, shape, struct_cls, struct_size):
        assert struct_size == struct_cls.num_fields()
        return cls(
            data=jax.ShapeDtypeStruct((np.prod(shape) * struct_size,), jnp.int32),
            shape=shape,
            struct_cls=struct_cls,
            struct_size=struct_size,
        )

    def _get_pos(self, indices):
        strides = pl.strides_from_shape(self.shape)
        assert len(strides) == len(indices)

        pos = 0
        for stride, idx in zip(strides, indices):
            pos += stride * idx
        return pos * self.struct_size

    def __getitem__(self, indices):
        pos_start = self._get_pos(indices)
        return self.struct_cls(self.data, pos_start)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class RpaSchedule:
    """Container for metadata arrays with integrated shape/spec logic.

    Note: ``k_idx`` stores the 0-based KV block index (``k_tok_start = k_idx * bkv_sz``)
    by default, or the starting page index (``k_tok_start = k_idx << page_size_log2``)
    when ``use_swa_page_phase(cfgs)`` is True.
    """

    s_idx: SmemWrapper  # [steps, batch]
    q_idx: SmemWrapper  # [steps, batch]
    k_idx: SmemWrapper  # [steps, batch]
    is_last_k: SmemWrapper  # [steps, batch]
    do_writeback: SmemWrapper  # [steps, batch]
    dma_q: SmemWrapper  # [steps, batch, 2]
    dma_kv_cache: SmemWrapper  # [steps, batch, bkv_p_cache, 3]
    dma_kv_new: SmemArrayOfStructs  # [steps, batch, bkv_p_new]
    total_wait_kv_in: SmemWrapper  # [steps]
    total_wait_kv_out: SmemWrapper  # [steps]
    total_wait_q_in: SmemWrapper  # [steps]
    total_wait_o_out: SmemWrapper  # [steps]
    actual_steps: Any  # [1]

    cfgs: configs.RpaConfigs = dataclasses.field(metadata=dict(static=True))

    @classmethod
    def create_shape_dtype(cls, cfgs: configs.RpaConfigs, multiplier: int = 1):
        effective_max_steps = cfgs.max_steps_ub * multiplier

        idx_wrapper = SmemWrapper.create_shape_dtype(
            (effective_max_steps, cfgs.batch_size)
        )

        steps_wrapper = SmemWrapper.create_shape_dtype((effective_max_steps,))

        return cls(
            s_idx=idx_wrapper,
            q_idx=idx_wrapper,
            k_idx=idx_wrapper,
            is_last_k=idx_wrapper,
            do_writeback=idx_wrapper,
            dma_q=SmemWrapper.create_shape_dtype(
                (effective_max_steps, cfgs.batch_size, 2)
            ),
            dma_kv_cache=SmemWrapper.create_shape_dtype(
                (effective_max_steps, cfgs.batch_size, cfgs.bkv_p_cache, 3)
            ),
            dma_kv_new=SmemArrayOfStructs.create_shape_dtype(
                (
                    effective_max_steps,
                    cfgs.batch_size,
                    cfgs.bkv_p_new,
                ),
                struct_cls=(
                    SeqAlongLaneDmaNew
                    if cfgs.serve.kv_layout == configs.KVLayout.SEQ_ALONG_LANE
                    else HeadAlongSublaneDmaNew
                ),
                struct_size=cfgs.dma_kv_new_size,
            ),
            total_wait_kv_in=steps_wrapper,
            total_wait_kv_out=steps_wrapper,
            total_wait_q_in=steps_wrapper,
            total_wait_o_out=steps_wrapper,
            actual_steps=jax.ShapeDtypeStruct((1,), jnp.int32),
            cfgs=cfgs,
        )

    def get_dma_kv_cache(
        self,
        step: jax.typing.ArrayLike,
        batch_idx: jax.typing.ArrayLike,
        page_idx: jax.typing.ArrayLike,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        # 0: src_hbm, 1: dst_vmem, 2: size
        src_off = self.dma_kv_cache[step, batch_idx, page_idx, 0]
        dst_off = self.dma_kv_cache[step, batch_idx, page_idx, 1]
        sz = self.dma_kv_cache[step, batch_idx, page_idx, 2]
        return src_off, dst_off, sz

    def get_dma_q(
        self, step: jax.typing.ArrayLike, batch_idx: jax.typing.ArrayLike
    ) -> tuple[jax.Array, jax.Array]:
        # 0: src_hbm, 1: size
        src_hbm = self.dma_q[step, batch_idx, 0]
        sz = self.dma_q[step, batch_idx, 1]
        return src_hbm, sz

    def scratch_shapes(self):
        """Returns a Pytree of SMEM scratch memory."""

        return jax.tree.map(
            lambda x: pltpu.SMEM(x.shape, x.dtype),
            self,
        )

    def in_specs(self):
        """Returns a Pytree of input BlockSpecs."""

        def wrapper(x):
            if x.size == 1:
                return pl.BlockSpec(memory_space=pltpu.SMEM)
            else:
                # Since we use maximum upper bound when allocating scheduler data,
                # it is not feasible to use scalar prefetch and fetch entire scheduler
                # data into the kernel. Instead, we stored it to HBM first and perform
                # dynamic sized DMA inside the kernel using actual number of steps.
                return pl.BlockSpec(memory_space=pltpu.HBM)

        return jax.tree.map(wrapper, self)

    def out_specs(self):
        """Returns a Pytree of output BlockSpecs."""

        return jax.tree.map(
            lambda x: pl.BlockSpec(memory_space=pltpu.HBM),
            self,
        )


def _mask_out_steps(
    step: jax.typing.ArrayLike,
    schedule_smem: RpaSchedule,
    b_idx: jax.typing.ArrayLike,
):
    """Mask out unvisited metadata schedule entries at (step, b_idx)."""
    schedule_smem.s_idx[step, b_idx] = -1
    schedule_smem.q_idx[step, b_idx] = 0
    schedule_smem.k_idx[step, b_idx] = 0
    schedule_smem.is_last_k[step, b_idx] = 0
    schedule_smem.do_writeback[step, b_idx] = 0

    schedule_smem.dma_q[step, b_idx, 0] = 0
    schedule_smem.dma_q[step, b_idx, 1] = 0

    for i in range(schedule_smem.cfgs.bkv_p_cache):
        schedule_smem.dma_kv_cache[step, b_idx, i, 0] = 0
        schedule_smem.dma_kv_cache[step, b_idx, i, 1] = 0
        schedule_smem.dma_kv_cache[step, b_idx, i, 2] = 0

    for i in range(schedule_smem.cfgs.bkv_p_new):
        dma_entry = schedule_smem.dma_kv_new[step, b_idx, i]
        dma_entry.fetch_hbm[...] = 0
        dma_entry.fetch_vmem[...] = 0
        dma_entry.wb_hbm[...] = 0
        dma_entry.wb_vmem[...] = 0
        dma_entry.set_flags(0, 0)

    schedule_smem.total_wait_kv_in[step] = 0
    schedule_smem.total_wait_kv_out[step] = 0
    schedule_smem.total_wait_q_in[step] = 0
    schedule_smem.total_wait_o_out[step] = 0


def _write_schedule_to_hbm(
    schedule_smem: RpaSchedule,
    schedule_hbm: RpaSchedule,
    hbm_offset: jax.typing.ArrayLike,
    num_steps: jax.typing.ArrayLike,
    dma_sem: jax.Ref,
    *,
    cfgs: configs.RpaConfigs,
):
    """Writes `num_steps` of metadata from `schedule_smem` to `schedule_hbm` at `hbm_offset`."""
    hbm_offset_aligned = pl.multiple_of(hbm_offset, 128)
    flat_hbm = jax.tree_util.tree_leaves(schedule_hbm)
    flat_smem = jax.tree_util.tree_leaves(schedule_smem)
    dma_list = []
    for h, s in zip(flat_hbm, flat_smem):
        element_size = s.shape[0] // cfgs.max_steps_ub
        if h.shape[0] > 1:
            write_size = num_steps * element_size
            write_size = utils.align_to(write_size, 128)
            output_offset = hbm_offset_aligned * element_size
        else:
            write_size = h.shape[0]
            output_offset = 0

        copy = pltpu.make_async_copy(
            s.at[pl.ds(0, write_size)],
            h.at[pl.ds(output_offset, write_size)],
            dma_sem.at[0],
        )
        dma_list.append(copy)

    jax.tree.map(lambda x: x.start(), dma_list)
    jax.tree.map(lambda x: x.wait(), dma_list)


def _compute_waits(
    schedule: RpaSchedule,
    start_step: jax.typing.ArrayLike,
    end_step: jax.typing.ArrayLike,
    *,
    cfgs: configs.RpaConfigs,
):
    """Computes total wait row/lane counts for a range of steps."""

    kv_bytes_per_token = cfgs.kv_bytes_per_token
    q_bytes_per_token = cfgs.q_bytes_per_token
    o_bytes_per_token = cfgs.o_bytes_per_token

    # Reshape buffers to (-1, 128) in u32 to perform contiguous 512-byte lane
    # waits (1 row of 128 u32 words = 512 bytes).
    num_lanes = pltpu.get_tpu_info().num_lanes
    dma_chunk_size = num_lanes * 4

    @jax.named_scope("compute_waits")
    def body(step, _):
        # KV IN
        kv_in_tokens = 0
        for b in range(cfgs.batch_size):
            if cfgs.serve.kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
                for i in range(cfgs.bkv_p_cache):
                    _, _, dma_valid = schedule.get_dma_kv_cache(step, b, i)
                    kv_in_tokens += dma_valid * cfgs.serve.page_size
                for i in range(cfgs.bkv_p_new):
                    dma_entry = schedule.dma_kv_new[step, b, i]
                    kv_in_tokens += jnp.where(
                        dma_entry.fetch_val > 0, cfgs.serve.page_size, 0
                    )
            else:
                for i in range(cfgs.bkv_p_cache):
                    _, _, sz = schedule.get_dma_kv_cache(step, b, i)
                    kv_in_tokens += sz
                total_new_sz = 0
                for i in range(cfgs.bkv_p_new):
                    dma_entry = schedule.dma_kv_new[step, b, i]
                    total_new_sz += dma_entry.fetch_val
                kv_in_tokens += total_new_sz

        schedule.total_wait_kv_in[step] = (
            kv_in_tokens * kv_bytes_per_token
        ) // dma_chunk_size

        # KV OUT
        kv_out_tokens = 0
        for b in range(cfgs.batch_size):
            do_writeback = schedule.do_writeback[step, b] == 1
            if cfgs.serve.kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
                for i in range(cfgs.bkv_p_new):
                    dma_entry = schedule.dma_kv_new[step, b, i]
                    kv_out_tokens += jnp.where(
                        do_writeback & (dma_entry.wb_val > 0), cfgs.serve.page_size, 0
                    )
            else:
                for i in range(cfgs.bkv_p_new):
                    dma_entry = schedule.dma_kv_new[step, b, i]
                    kv_out_tokens += jnp.where(do_writeback, dma_entry.wb_val, 0)

        schedule.total_wait_kv_out[step] = (
            kv_out_tokens * kv_bytes_per_token
        ) // dma_chunk_size

        # Q IN
        q_in_tokens = 0
        for b in range(cfgs.batch_size):
            _, q_sz = schedule.get_dma_q(step, b)
            q_in_tokens += q_sz
        schedule.total_wait_q_in[step] = (
            q_in_tokens * q_bytes_per_token
        ) // dma_chunk_size

        # O OUT
        o_out_tokens = 0
        for b in range(cfgs.batch_size):
            is_last_k = schedule.is_last_k[step, b] == 1
            _, q_sz = schedule.get_dma_q(step, b)
            o_out_tokens += jnp.where(is_last_k, q_sz, 0)
        schedule.total_wait_o_out[step] = (
            o_out_tokens * o_bytes_per_token
        ) // dma_chunk_size

    jax.lax.fori_loop(start_step, end_step, body, None)


def flush_to_hbm(
    count: jax.typing.ArrayLike,
    schedule: RpaSchedule,
    schedule_hbm_ref: RpaSchedule,
    hbm_offset: jax.typing.ArrayLike,
    dma_sem: jax.Ref,
    *,
    cfgs: configs.RpaConfigs,
):

    last_step = utils.align_to(count, cfgs.batch_size)

    @pl.loop(count, last_step)
    @jax.named_scope("mask_out_steps")
    def body(idx):
        step, b_idx = divmod(idx, cfgs.batch_size)
        _mask_out_steps(step, b_idx=b_idx, schedule_smem=schedule)

    _compute_waits(schedule, 0, last_step // cfgs.batch_size, cfgs=cfgs)
    _write_schedule_to_hbm(
        schedule,
        schedule_hbm_ref,
        hbm_offset,
        cfgs.max_steps_ub,
        dma_sem,
        cfgs=cfgs,
    )

    return hbm_offset + cfgs.max_steps_ub, 0


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class LoopCarry:
    hbm_offset: jax.Array | int
    count: jax.Array | int


def use_swa_page_phase(cfgs: configs.RpaConfigs) -> bool:
    """Whether SWA KV blocks are phase-shifted to each sequence's cached-prefix page boundary.

    When a sliding-window prefill has ``bkv_sz > page_size`` (e.g., ``bkv_sz=1024,
    page_size=256``), a sequence whose cached prefix ``ctx = k_len - q_len`` is
    page-aligned (``ctx % page_size == 0``) yet unaligned to ``bkv_sz``
    (``ctx % bkv_sz != 0``) straddles a fixed ``[k * bkv_sz, (k + 1) * bkv_sz)``
    block boundary. That forces extra KV blocks per query tile, disables the
    unmasked triangular fast path, and mixes cached and new tokens in one block.

    Shifting each sequence's KV tiling grid by ``k_shift = ctx % bkv_sz`` (a
    multiple of ``page_size``) restores ``bkv_sz`` alignment for every block at
    or after ``k_shift`` while keeping every DMA page-aligned. Requires
    ``sliding_window % bkv_sz == 0`` and ``bkv_sz % bq_sz == 0`` so every
    shifted full query block visits the minimum ``sliding_window // bkv_sz + 1``
    KV blocks (never exceeding ``max_schedule_steps``).

    Args:
        cfgs: Static RPA configuration (model, block, and serving geometry).

    Returns:
        True when per-sequence SWA page-phase shifting is enabled and
        ``RpaSchedule.k_idx`` stores the KV block's starting page index
        (``k_tok_start = k_idx << page_size_log2``) rather than ``k_idx * bkv_sz``.
    """
    sw = cfgs.model.sliding_window
    return (
        sw is not None
        and cfgs.bkv_sz > cfgs.serve.page_size
        and cfgs.bkv_sz % cfgs.serve.page_size == 0
        and sw % cfgs.bkv_sz == 0
        and cfgs.bkv_sz % cfgs.bq_sz == 0
        and cfgs.block.bq_sz > 1
        and cfgs.serve.cp_group_size is None
        and not cfgs.serve.cache_only
        and cfgs.serve.attention_scope == configs.AttentionScope.FULL
    )


def compute_metadata(
    cu_q_lens_ref: jax.Ref,
    kv_lens_ref: jax.Ref,
    distribution_ref: jax.Ref,
    schedule: RpaSchedule,
    schedule_hbm_ref: RpaSchedule,
    dma_sem: jax.Ref,
    *,
    cfgs: configs.RpaConfigs,
    skip_kv_update: bool = False,
    cp_rank_ref: jax.Ref | None = None,
    kv_lens_global_ref: jax.Ref | None = None,
) -> LoopCarry:
    """Fill metadata using triple nested loop of seq->q->k loop.

    When `skip_kv_update=True` (cross-layer KV-share path): the current step's
    K/V tokens are NOT pulled from the input k/v tensors, the whole `kv_len` is
    read from the (redirected) cache slot, and `do_writeback` is forced to 0 so
    the kernel doesn't overwrite the source layer's cache contents.

    `cfgs.serve.cache_only` reads the whole `kv_len` from the cache too, but the
    queries follow every key: no causal bound, and every q block gets at least
    one k block. `cp_rank_ref` / `kv_lens_global_ref` (with `cp_group_size`)
    move the sliding window to global positions.
    """
    page_phase = use_swa_page_phase(cfgs)
    if page_phase:
        assert kv_lens_global_ref is None, (
            "SWA page-phase shifting assumes non-CP local lengths (kv_lens_global_ref is None)"
        )

    @jax.named_scope("k_loop")
    def k_loop(
        k_idx,
        carry: LoopCarry,
        *,
        s_idx,
        q_idx,
        q_end,
        q_src,
        q_sz_task,
        k_len,
        q_len,
        num_q,
        end_k_idx,
        k_phase_p,
    ):
        count = carry.count
        step, target_lane = divmod(count, cfgs.batch_size)

        if page_phase:
            kv_p_start = k_phase_p + k_idx * cfgs.bkv_p
            kv_len_start = kv_p_start << cfgs.serve.page_size_log2
            sched_k_idx = kv_p_start
        else:
            kv_p_start = k_idx * cfgs.bkv_p
            kv_len_start = k_idx * cfgs.bkv_sz
            sched_k_idx = k_idx

        schedule.s_idx[step, target_lane] = s_idx
        schedule.q_idx[step, target_lane] = q_idx
        schedule.k_idx[step, target_lane] = sched_k_idx

        is_last_k = jnp.where(k_idx == end_k_idx - 1, 1, 0)
        schedule.is_last_k[step, target_lane] = is_last_k

        schedule.dma_q[step, target_lane, 0] = q_src
        schedule.dma_q[step, target_lane, 1] = q_sz_task

        kv_left = k_len - kv_len_start
        if cfgs.serve.cache_only:
            # Every key comes from the cache; a guard k block past the end of a
            # short shard reads none.
            kv_left = jnp.maximum(kv_left, 0)
            kv_left_frm_cache = kv_left
        elif skip_kv_update:
            # KV-share: read everything from cache. The source (target) layer's
            # call ran earlier in this step and already wrote the current-step
            # K/V into the (redirected) cache slot, so this shared layer's
            # locally-computed k/v is unused. Drives kv_left_frm_new -> 0 ->
            # new_sz -> 0 -> do_writeback -> 0 automatically.
            kv_left_frm_cache = kv_left
        elif cfgs.serve.attention_scope == configs.AttentionScope.STRIPED:
            # Under STRIPED decode, this rank only writes back if it owns the page
            # of the new token (global position k_len_global - 1).
            k_len_global = (
                kv_lens_global_ref[s_idx] if kv_lens_global_ref is not None else 0
            )
            page_size = cfgs.serve.page_size
            cp_size = cfgs.serve.cp_group_size
            rank = cp_rank_ref[0] if cp_rank_ref is not None else 0
            owns_token = (
                (k_len_global > 0)
                & (q_len == 1)
                & (((k_len_global - 1) // page_size) % cp_size == rank)
            )
            kv_left_frm_cache = jnp.where(
                owns_token, jnp.maximum(kv_left - q_len, 0), kv_left
            )
        else:
            kv_left_frm_cache = jnp.maximum(kv_left - q_len, 0)
        p_offset = s_idx * cfgs.serve.pages_per_seq + kv_p_start
        # NEW_TOKENS_ONLY keeps the cached keys' VMEM slots (so the new tokens
        # sit at their global offsets and the page-aligned writeback below
        # applies) but, on HEAD_ALONG_SUBLANE, fetches none of them; the
        # kernel masks them out. SEQ_ALONG_LANE writes back whole pages, so
        # the one page the first new token shares with cached keys is fetched
        # (its cached head would otherwise be written back stale); every
        # other cached page stays unfetched. Under cp_group_size the lengths
        # are global and the cache page-striped: global page g is local slot
        # g // cp on rank g % cp, and only that rank fetches (and writes) it.
        skip_cached = cfgs.serve.attention_scope.skips_cached_keys
        cp_size = cfgs.serve.cp_group_size
        rank = cp_rank_ref[0] if cp_rank_ref is not None else 0
        sal = cfgs.serve.kv_layout == configs.KVLayout.SEQ_ALONG_LANE

        for i in range(cfgs.bkv_p_cache):
            dst_vmem = i << cfgs.serve.page_size_log2
            dma_sz = kv_left_frm_cache - dst_vmem
            dma_sz = jnp.clip(dma_sz, 0, cfgs.serve.page_size)

            src_hbm = jnp.minimum(p_offset + i, cfgs.serve.num_page_indices - 1)
            if skip_cached:
                if sal:
                    # Only the page shared with the first new token, and only
                    # on the rank that owns it.
                    shared = (dma_sz > 0) & (dma_sz < cfgs.serve.page_size)
                    if cp_size is not None:
                        g = kv_p_start + i
                        shared &= g % cp_size == rank
                        src_hbm = s_idx * cfgs.serve.pages_per_seq + jnp.minimum(
                            g // cp_size, cfgs.serve.pages_per_seq - 1
                        )
                    dma_sz = jnp.where(shared, dma_sz, 0)
                else:
                    dma_sz = 0

            if sal:
                dma_valid = jnp.where(dma_sz > 0, 1, 0)
                schedule.dma_kv_cache[step, target_lane, i, 0] = src_hbm
                schedule.dma_kv_cache[step, target_lane, i, 1] = dst_vmem
                schedule.dma_kv_cache[step, target_lane, i, 2] = dma_valid
            else:
                schedule.dma_kv_cache[step, target_lane, i, 0] = src_hbm
                schedule.dma_kv_cache[step, target_lane, i, 1] = dst_vmem
                schedule.dma_kv_cache[step, target_lane, i, 2] = dma_sz

        kv_left_frm_new = kv_left - kv_left_frm_cache
        bkv_sz_cache = jnp.minimum(kv_left_frm_cache, cfgs.bkv_sz)
        new_sz = jnp.minimum(cfgs.bkv_sz - bkv_sz_cache, kv_left_frm_new)

        # Writeback logic: each new k block is written back by the last q block
        # of the sequence that attends to it, after every earlier q block's
        # lookahead fetch of any shared cached-prefix boundary page has completed.
        q_wb = num_q - 1
        if (sliding_window := cfgs.model.sliding_window) is not None:
            max_q_offset = (
                kv_len_start + cfgs.bkv_sz + sliding_window - 2 - (k_len - q_len)
            )
            q_wb = jnp.minimum(q_wb, jnp.maximum(0, max_q_offset) // cfgs.bq_sz)

        do_writeback = jnp.where((new_sz > 0) & (q_idx == q_wb), 1, 0)
        if cfgs.serve.skip_kv_write:
            do_writeback = 0
        schedule.do_writeback[step, target_lane] = do_writeback
        src_hbm = q_end - kv_left_frm_new

        def fill_dma_kv_new(i, dst_vmem, dma_sz, slot_start):
            dma_entry = schedule.dma_kv_new[step, target_lane, i]
            if cfgs.serve.kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
                cache_pages = pl.cdiv(bkv_sz_cache, cfgs.serve.page_size)
                hbm_token_idx_base = q_end - kv_left_frm_new
                new_tok_offset = hbm_token_idx_base % cfgs.serve.page_size
                # If new_sz = 150, new_tok_offset = 120, page_size = 128.  The new
                # tokens occupy indices 120 through 269 relative to the HBM page
                # boundaries.  This spans 3 pages: [120-127], [128-255], and [256-269].
                # (120 + 150 - 1) // 128 + 1 = 269 // 128 + 1 = 3 pages.
                num_pages_to_fetch = jnp.where(
                    new_sz > 0,
                    (new_tok_offset + new_sz - 1) // cfgs.serve.page_size + 1,
                    0,
                )
                fetch_val = jnp.where(i < num_pages_to_fetch, 1, 0)
                new_page_start = (
                    hbm_token_idx_base - new_tok_offset
                ) + i * cfgs.serve.page_size
                # Fetched pages of new tokens are placed sequentially in VMEM
                # immediately following the existing cached pages. E.g., if
                # cache_pages=2, new pages go to offsets 2*page_size, 3*page_size, etc.
                fetch_vmem = (cache_pages + i) * cfgs.serve.page_size
                tok_idx = kv_len_start + slot_start
                if skip_cached and cp_size is not None:
                    # Page-striped cache: global page g lives in local slot
                    # g // cp of rank g % cp. Only the owner writes, and only
                    # for multi-token rows (a single new token is written by
                    # the STRIPED launch that also attends it). The page's
                    # cached head was fetched above, so the whole-page write
                    # carries it back intact.
                    g = jnp.minimum(
                        tok_idx >> cfgs.serve.page_size_log2,
                        cfgs.serve.pages_per_seq * cp_size - 1,
                    )
                    p_idx = g // cp_size
                    wb_val = jnp.where(
                        (dma_sz > 0) & (g % cp_size == rank) & (q_len > 1), 1, 0
                    )
                else:
                    p_idx = jnp.minimum(
                        tok_idx >> cfgs.serve.page_size_log2,
                        cfgs.serve.pages_per_seq - 1,
                    )
                    wb_val = jnp.where(dma_sz > 0, 1, 0)
                dst_hbm = s_idx * cfgs.serve.pages_per_seq + p_idx

                dma_entry.fetch_hbm[...] = new_page_start
                dma_entry.fetch_vmem[...] = fetch_vmem
                dma_entry.wb_hbm[...] = dst_hbm
                dma_entry.wb_vmem[...] = slot_start
                dma_entry.set_flags(fetch_val, wb_val)
            else:
                tok_idx = kv_len_start + dst_vmem
                p_off = tok_idx & cfgs.serve.page_size_mask
                if skip_cached and cp_size is not None:
                    # Page-striped cache: global page g lives in local slot
                    # g // cp of rank g % cp. Only the owner writes, and only
                    # for multi-token rows (a single new token is written by
                    # the STRIPED launch that also attends it).
                    p_idx = jnp.minimum(
                        tok_idx >> cfgs.serve.page_size_log2,
                        cfgs.serve.pages_per_seq * cp_size - 1,
                    )
                    local_slot = p_idx // cp_size
                    wb_sz = jnp.where(
                        (p_idx % cp_size == rank) & (q_len > 1), dma_sz, 0
                    )
                else:
                    local_slot = jnp.minimum(
                        tok_idx >> cfgs.serve.page_size_log2,
                        cfgs.serve.pages_per_seq - 1,
                    )
                    wb_sz = dma_sz
                dst_hbm = (
                    (s_idx * cfgs.serve.pages_per_seq + local_slot)
                    << cfgs.serve.page_size_log2
                ) | p_off

                dma_entry.fetch_hbm[...] = src_hbm
                dma_entry.fetch_vmem[...] = dst_vmem
                dma_entry.wb_hbm[...] = dst_hbm
                dma_entry.set_flags(dma_sz, wb_sz)

        if cfgs.block.bq_sz == 1:
            # Decode path
            assert cfgs.bkv_p_new == 1
            slot_start = (bkv_sz_cache // cfgs.serve.page_size) * cfgs.serve.page_size
            fill_dma_kv_new(0, bkv_sz_cache, new_sz, slot_start)
        else:
            iters = max(cfgs.bkv_p, cfgs.bkv_p_new)
            for i in range(iters):
                slot_start = i * cfgs.serve.page_size
                slot_end = slot_start + cfgs.serve.page_size

                dst_vmem = jnp.maximum(slot_start, bkv_sz_cache)
                end_in_slot = jnp.minimum(slot_end, bkv_sz_cache + new_sz)
                dma_sz = jnp.maximum(0, end_in_slot - dst_vmem)

                fill_dma_kv_new(i, dst_vmem, dma_sz, slot_start)

        def flush(carry: LoopCarry):
            hbm_offset = carry.hbm_offset
            count = carry.count
            new_hbm_offset, _ = flush_to_hbm(
                count,
                schedule,
                schedule_hbm_ref,
                hbm_offset,
                dma_sem,
                cfgs=cfgs,
            )
            return LoopCarry(new_hbm_offset, 0)

        hbm_offset = carry.hbm_offset
        new_count = count + 1

        return jax.lax.cond(
            new_count < cfgs.max_steps_ub * cfgs.batch_size,
            lambda carry: carry,
            flush,
            LoopCarry(hbm_offset, new_count),
        )

    @jax.named_scope("q_loop")
    def q_loop(
        q_idx,
        carry,
        *,
        s_idx,
        q_start,
        q_end,
        k_len,
        q_len,
        num_q,
        num_k,
        q_global_start,
        k_phase_p,
        k_shift_tok,
    ):
        q_src = q_start + q_idx * cfgs.bq_sz
        q_sz_task = jnp.clip(q_end - q_src, 0, cfgs.bq_sz)

        start_k_idx = 0
        if (sliding_window := cfgs.model.sliding_window) is not None:
            if (
                q_global_start is not None
                and cfgs.serve.attention_scope.walks_cache_stripe
            ):
                # First local key inside the window of the block's first query.
                # The cache is page-striped: local page l of this rank is
                # global page l * cp_group_size + cp_rank, so the first local
                # page at or after the window's first global page p0 is
                # ceil((p0 - cp_rank) / cp_group_size); keys of that page before
                # the window are masked by the kernel.
                cp_group_size = cfgs.serve.cp_group_size
                first_global = jnp.maximum(
                    q_global_start + q_idx * cfgs.bq_sz - sliding_window + 1, 0
                )
                first_page = first_global >> cfgs.serve.page_size_log2
                first_local_page = (
                    jnp.maximum(first_page - cp_rank_ref[0] + cp_group_size - 1, 0)
                    // cp_group_size
                )
                start_k_idx = (
                    first_local_page << cfgs.serve.page_size_log2
                ) // cfgs.bkv_sz
            elif cfgs.serve.cache_only:
                sw_start_idx = k_len + q_idx * cfgs.bq_sz - sliding_window + 1
                start_k_idx = jnp.maximum(0, sw_start_idx) // cfgs.bkv_sz
            elif page_phase:
                sw_start_idx = k_len - q_len + q_idx * cfgs.bq_sz - sliding_window + 1
                start_k_idx = jnp.maximum(0, sw_start_idx - k_shift_tok) // cfgs.bkv_sz
            else:
                sw_start_idx = k_len - q_len + q_idx * cfgs.bq_sz - sliding_window + 1
                start_k_idx = jnp.maximum(0, sw_start_idx) // cfgs.bkv_sz
        if cfgs.serve.attention_scope.skips_cached_keys:
            # Cached keys are not attended: start at the block holding the
            # first new token.
            start_k_idx = jnp.maximum(start_k_idx, (k_len - q_len) // cfgs.bkv_sz)

        if cfgs.serve.cache_only or cfgs.serve.attention_scope.walks_cache_stripe:
            # No causal bound. One k block always runs, so a q block with no key
            # in range still writes output 0 and LSE -inf.
            end_k_idx = jnp.maximum(num_k, start_k_idx + 1)
        else:
            q_max_pos = k_len - q_len + q_idx * cfgs.bq_sz + q_sz_task - 1
            if page_phase:
                end_k_idx_causal = (q_max_pos - k_shift_tok) // cfgs.bkv_sz + 1
            else:
                end_k_idx_causal = q_max_pos // cfgs.bkv_sz + 1
            end_k_idx = jnp.minimum(num_k, end_k_idx_causal)
            if (
                cfgs.serve.attention_scope.skips_cached_keys
                and cfgs.serve.cp_group_size is not None
            ):
                # A single-token row is the STRIPED launch's (attended and
                # written there); leave it unprocessed here: output untouched,
                # LSE -inf.
                end_k_idx = jnp.where(q_len == 1, start_k_idx, end_k_idx)

        k_loop_fn = functools.partial(
            k_loop,
            s_idx=s_idx,
            q_idx=q_idx,
            q_end=q_end,
            q_src=q_src,
            q_sz_task=q_sz_task,
            k_len=k_len,
            q_len=q_len,
            num_q=num_q,
            end_k_idx=end_k_idx,
            k_phase_p=k_phase_p,
        )

        return jax.lax.fori_loop(start_k_idx, end_k_idx, k_loop_fn, carry)

    @jax.named_scope("seq_loop")
    def seq_loop(s_idx, carry):
        q_start = cu_q_lens_ref[s_idx]
        q_end = cu_q_lens_ref[s_idx + 1]
        k_len = kv_lens_ref[s_idx]
        q_len = q_end - q_start

        num_q = pl.cdiv(q_len, cfgs.bq_sz)
        if page_phase:
            ctx = k_len - q_len
            # Per-sequence SWA page-phase origin (see use_swa_page_phase): only
            # shift when the entire SWA window stays at or above k_shift_tok
            # (ctx >= sliding_window) and ctx lies on a KV-cache page boundary.
            # Sequences with shorter or sub-page prefixes fall back to phase 0.
            can_shift = (ctx >= cfgs.model.sliding_window) & (
                (ctx & cfgs.serve.page_size_mask) == 0
            )
            k_shift_tok = jnp.where(can_shift, ctx % cfgs.bkv_sz, 0)
            k_phase_p = k_shift_tok >> cfgs.serve.page_size_log2
            num_k = pl.cdiv(jnp.maximum(k_len - k_shift_tok, 0), cfgs.bkv_sz)
        else:
            k_shift_tok = 0
            k_phase_p = 0
            num_k = pl.cdiv(k_len, cfgs.bkv_sz)
        # Global position of the sequence's first query.
        q_global_start = None
        if kv_lens_global_ref is not None:
            q_global_start = kv_lens_global_ref[s_idx] - q_len

        q_loop_fn = functools.partial(
            q_loop,
            s_idx=s_idx,
            q_start=q_start,
            q_end=q_end,
            k_len=k_len,
            q_len=q_len,
            num_q=num_q,
            num_k=num_k,
            q_global_start=q_global_start,
            k_phase_p=k_phase_p,
            k_shift_tok=k_shift_tok,
        )

        return jax.lax.fori_loop(0, num_q, q_loop_fn, carry)

    start_seq_idx, end_seq_idx = cfgs.mode.get_range(distribution_ref)
    init_carry = LoopCarry(0, 0)
    return jax.lax.fori_loop(start_seq_idx, end_seq_idx, seq_loop, init_carry)


def rpa_metadata_schedule_kernel(
    ## Scalar prefetch.
    cu_q_lens_ref: jax.Ref,
    kv_lens_ref: jax.Ref,
    distribution_ref: jax.Ref,
    # Scalar prefetch with cp_group_size, None otherwise.
    cp_rank_ref: jax.Ref | None,
    kv_lens_global_ref: jax.Ref | None,
    # Outputs.
    schedule_hbm_ref: RpaSchedule,
    # Scratch.
    schedule_ref: RpaSchedule,
    dma_sem: jax.Ref,
    *,
    cfgs: configs.RpaConfigs,
    skip_kv_update: bool = False,
):
    """Generates the HBM-to-VMEM DMA schedule.

    This kernel:
    1. Iterates through each (potentially ragged) sequence
    2. Breaks Queries (Q) and Key-Values (KV) into blocks (bq_sz, bkv_sz).
    3. Assigns tasks to 'lanes' (TPU batch items) based on current lane occupancy
        to ensure balanced execution across the batch dimension.
    4. Encodes DMA offsets:
        - dma_q: HBM start index and size for Query blocks.
        - dma_kv_cache: Paged indices for existing KV tokens.
        - dma_kv_new: offsets for new tokens being added to the cache.
        - do_writeback: boolean flag indicating if a block should be flushed to
        HBM (ie does this block contain new tokens to add to KV cache).

    Args:
        cu_q_lens_ref: [max_num_seqs + 1]. Cumulative sum of each sequence's query
            length. queries[a:b], keys[a:b], and values[a:b] where a=cu_q_lens[i] and
            b=cu_q_lens[i+1] represents q/k/v of sequence i.
        kv_lens_ref: [max_num_seqs]. Existing kv cache length of each sequence.
        distribution_ref: [3]. Cumulative sum of the number of mixed, prefill
            and decode sequences, in that batch order (see ``RpaCase``).
        schedule_hbm_ref: HBM memory that will store output of the kernel.
        schedule_ref: Scratch memory where schedule results gets written.
        dma_sem: Semaphore used for writing scheduler output to HBM.
        cfgs: Configuration of the kernel.
    """

    # Step 1: Compute and fill scheduler metadata.
    loop_carry = compute_metadata(
        cu_q_lens_ref,
        kv_lens_ref,
        distribution_ref,
        schedule_ref,
        schedule_hbm_ref,
        dma_sem,
        cfgs=cfgs,
        skip_kv_update=skip_kv_update,
        cp_rank_ref=cp_rank_ref,
        kv_lens_global_ref=kv_lens_global_ref,
    )
    count = loop_carry.count
    hbm_offset = loop_carry.hbm_offset
    steps = pl.cdiv(count, cfgs.batch_size) + hbm_offset
    schedule_ref.actual_steps[0] = steps

    # Step 3: Mask out unvisited steps.
    flush_to_hbm(
        count,
        schedule_ref,
        schedule_hbm_ref,
        hbm_offset,
        dma_sem,
        cfgs=cfgs,
    )


def generate_rpa_metadata(
    cu_q_lens: jax.Array,
    kv_lens: jax.Array,
    distribution: jax.Array,
    cfgs: configs.RpaConfigs,
    *,
    interpret=False,
    skip_kv_update: bool = False,
    cp_rank: jax.Array | None = None,
    kv_lens_global: jax.Array | None = None,
) -> RpaSchedule:
    schedule_shaped_dtype = RpaSchedule.create_shape_dtype(cfgs)
    schedule_hbm = RpaSchedule.create_shape_dtype(
        cfgs, multiplier=cfgs.max_schedule_size_multiplier
    )

    kernel = functools.partial(
        rpa_metadata_schedule_kernel, cfgs=cfgs, skip_kv_update=skip_kv_update
    )
    scalar_prefetches = (cu_q_lens, kv_lens, distribution)
    if cfgs.serve.cp_group_size is None:
        kernel = functools.partial(utils.without_cp_refs, kernel, num_scalar_prefetch=3)
    else:
        scalar_prefetches += (cp_rank, kv_lens_global)

    return pl.pallas_call(
        kernel,
        out_shape=schedule_hbm,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(scalar_prefetches),
            in_specs=[],
            out_specs=schedule_hbm.out_specs(),
            scratch_shapes=[
                schedule_shaped_dtype.scratch_shapes(),
                pltpu.SemaphoreType.DMA((1,)),
            ],
        ),
        interpret=interpret,
        name="rpa_metadata_schedule",
    )(*scalar_prefetches)
