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
#
# Adapted for SGLang-TorchTPU from vllm-project/vllm-torchtpu (Apache-2.0).
# Source: src/vllm_torchtpu/kernels/gdn/v3/memory_ref.py
# SGLang changes: pack_metadata / unpack_metadata (PackedSmemView),
# unpack_kda_weights and the radix-snapshot copy in StateOutBufferedRef.
# Synced with vllm-project/vllm-torchtpu#1927 (split state in/out windows).

import dataclasses
import functools
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.attention.pallas.gdn import config


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ConvWeightsRef:
    weight: Any
    bias: Any | None = None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class GDNWeightsRef:
    a_log: Any
    dt_bias: Any


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class WeightRefs:
    conv: ConvWeightsRef
    gdn: GDNWeightsRef


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class SmemWrapper:
    """Maps physical 1-D data into logical N-D representation."""

    data: Any
    shape: tuple[int, ...] = dataclasses.field(metadata=dict(static=True))

    def _get_pos(self, indices):
        strides = pl.strides_from_shape(self.shape)
        assert len(strides) == len(indices)

        pos = 0
        for stride, idx in zip(strides, indices):
            pos += stride * idx
        return pos

    def __getitem__(self, indices):
        return self.data[self._get_pos(indices)]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class MetadataRef:
    num_tiles: Any
    p_id_to_s_idx: SmemWrapper
    p_id_to_r_base: SmemWrapper
    p_id_to_r_size: SmemWrapper
    p_id_is_first_tile: SmemWrapper
    p_id_is_last_tile: SmemWrapper
    s_idx_has_initial_state: Any
    s_idx_to_state_indices: Any
    # Per-sequence state read offset for speculative decoding: the initial
    # state is read from `s_idx_to_state_indices[s] + s_idx_to_read_offset[s]`
    # (the checkpoint of the last accepted token). Zero everywhere without
    # speculative decoding.
    s_idx_to_read_offset: Any
    # Speculative decoding, pooled source only: `[max_seqs, window_size]`
    # source-block index per checkpoint, so checkpoint `t` of sequence `s`
    # lives at block `s_idx_to_ckpt_indices[s, t]`. Independent blocks mean
    # the group need not fit inside one manager block, which is what keeps
    # the pool's block size independent of `window_size`. None without
    # speculative decoding, where the only checkpoint is the slot's own
    # state block (`s_idx_to_state_indices`).
    s_idx_to_ckpt_indices: Any = None

    # Optional native radix-cache snapshot. End locations are exclusive token
    # offsets in the packed input; -1 disables tracking for a sequence.
    s_idx_to_track_indices: Any = None
    s_idx_to_track_end: Any = None

    # Paged states (GDNConfig.paged_states): `[max_seqs, n_v]` page row of
    # each value head's states, and of its radix snapshot.
    s_idx_to_state_pages: Any = None
    s_idx_to_track_state_pages: Any = None

    @classmethod
    def create(
        cls,
        cfgs: config.GDNConfig,
        num_tiles: jax.Array,
        p_id_to_s_idx: jax.Array,
        p_id_to_r_base: jax.Array,
        p_id_to_r_size: jax.Array,
        p_id_is_first_tile: jax.Array,
        p_id_is_last_tile: jax.Array,
        s_idx_has_initial_state: jax.Array,
        s_idx_to_state_indices: jax.Array,
        s_idx_to_read_offset: jax.Array,
        s_idx_to_ckpt_indices: jax.Array | None = None,
    ):
        # NOTE: First dim does not matter when it comes to calculating stride.
        shape = (1, cfgs.seq_tile_size)
        return cls(
            num_tiles=num_tiles,
            p_id_to_s_idx=SmemWrapper(p_id_to_s_idx, shape),
            p_id_to_r_base=SmemWrapper(p_id_to_r_base, shape),
            p_id_to_r_size=SmemWrapper(p_id_to_r_size, shape),
            p_id_is_first_tile=SmemWrapper(p_id_is_first_tile, shape),
            p_id_is_last_tile=SmemWrapper(p_id_is_last_tile, shape),
            s_idx_has_initial_state=s_idx_has_initial_state,
            s_idx_to_state_indices=s_idx_to_state_indices,
            s_idx_to_read_offset=s_idx_to_read_offset,
            s_idx_to_ckpt_indices=s_idx_to_ckpt_indices,
        )

    def __len__(self) -> int:
        return len(jax.tree_util.tree_leaves(self))


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class PackedSmemView:
    """Logical N-D view of an int32 range inside one packed SMEM buffer."""

    data: Any
    offset: int = dataclasses.field(metadata=dict(static=True))
    shape: tuple[int, ...] = dataclasses.field(metadata=dict(static=True))
    is_bool: bool = dataclasses.field(metadata=dict(static=True))

    def __getitem__(self, indices):
        if indices is Ellipsis:
            indices = ()
        elif not isinstance(indices, tuple):
            indices = (indices,)
        pos = self.offset
        if indices:
            for stride, idx in zip(pl.strides_from_shape(self.shape), indices):
                pos += stride * idx
        value = self.data[pos]
        return value != 0 if self.is_bool else value


def pack_metadata(metadata: MetadataRef) -> tuple[jax.Array, tuple]:
    """Flatten the metadata into one int32 array (one SMEM operand instead of
    one per field, each of which XLA stages with its own copy) plus its layout.

    Walks every MetadataRef field, so a field added later is packed too rather
    than dropped; a field left out of the layout must be None, which is what
    unpack_metadata rebuilds it as.
    """
    parts, layout, offset = [], [], 0
    for field in dataclasses.fields(metadata):
        value = getattr(metadata, field.name)
        if value is None:
            continue
        if isinstance(value, SmemWrapper):
            arr, shape = value.data, value.shape
        else:
            arr = jnp.asarray(value)
            shape = arr.shape
        # Indices, sizes and flags: anything else would not survive int32.
        assert arr.dtype == jnp.bool_ or jnp.issubdtype(arr.dtype, jnp.integer), (
            field.name,
            arr.dtype,
        )
        flat = arr.reshape(-1)
        layout.append((field.name, offset, shape, arr.dtype == jnp.bool_))
        parts.append(flat.astype(jnp.int32))
        offset += flat.size
    return jnp.concatenate(parts), tuple(layout)


def unpack_metadata(packed_ref: jax.Array, layout: tuple) -> MetadataRef:
    """In-kernel MetadataRef whose fields read from the packed SMEM ref; fields
    absent from the layout were None when packed and stay None."""
    fields = {
        name: PackedSmemView(packed_ref, offset, shape, is_bool)
        for name, offset, shape, is_bool in layout
    }
    return MetadataRef(**fields)


def unpack_kda_weights(packed_ref: jax.Array, cfg: config.GDNConfig) -> WeightRefs:
    """WeightRefs viewing the packed f32 array (layout:
    hardware_backend/tpu/kda_layout.kda_packed_weights_shape)."""
    k, n_v = cfg.kernel_size, cfg.num_v_heads
    return WeightRefs(
        conv=ConvWeightsRef(
            weight=packed_ref.at[pl.ds(0, k), pl.ds(0, cfg.dim_size)], bias=None
        ),
        gdn=GDNWeightsRef(
            a_log=packed_ref.at[k + n_v, pl.ds(0, n_v)],
            dt_bias=packed_ref.at[pl.ds(k, n_v), pl.ds(0, cfg.kq_head_dim)],
        ),
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class BaseBufferedRef(pltpu.BufferedRef):
    cfg: config.GDNConfig = dataclasses.field(metadata=dict(static=True))
    # NOTE: Despite being ref, metadata_ref should be set to static. This is
    # because the memory will be allocated outside of kernel and metadata_ref
    # merely points to the reference.
    metadata_ref: MetadataRef = dataclasses.field(metadata=dict(static=True))

    @classmethod
    def create(
        cls,
        spec: pl.BlockSpec,
        dtype_or_type: jax.Array,
        buffer_type: pltpu.BufferType,
        buffer_count: int,
        use_lookahead: bool,
        cfg: config.GDNConfig,
        metadata_ref: MetadataRef,
        **fields,
    ):
        standard_ref = pltpu.BufferedRef.create(
            spec=spec,
            dtype_or_type=dtype_or_type,
            buffer_type=buffer_type,
            buffer_count=buffer_count,
            grid_rank=1,
            use_lookahead=use_lookahead,
        )
        return cls(
            cfg=cfg,
            metadata_ref=metadata_ref,
            **fields,
            **{
                f.name: getattr(standard_ref, f.name)
                for f in dataclasses.fields(pltpu.BufferedRef)
            },
        )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class InBufferedRef(BaseBufferedRef):
    def copy_in(self, src_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_recvs is not None
        assert self.window_ref is not None
        slot = self.current_copy_in_slot
        sem = self.sem_recvs.at[slot]
        vmem_ref = self.window_ref.at[slot]
        p_id = grid_indices[0]

        for idx in range(self.cfg.seq_tile_size):
            r_base = self.metadata_ref.p_id_to_r_base[p_id, idx]
            dma_size = self.metadata_ref.p_id_to_r_size[p_id, idx]
            pltpu.make_async_copy(
                src_ref.at[pl.ds(r_base, dma_size)],
                vmem_ref.at[idx, pl.ds(0, dma_size)],
                sem,
            ).start()

    def wait_in(self, src_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_recvs is not None
        assert self.window_ref is not None
        slot = self.current_wait_in_slot
        sem = self.sem_recvs.at[slot]
        vmem_ref = self.window_ref.at[slot]
        p_id = grid_indices[0]

        dma_size = 0
        for idx in range(self.cfg.seq_tile_size):
            dma_size += self.metadata_ref.p_id_to_r_size[p_id, idx]

        pltpu.make_async_copy(
            vmem_ref.at[0, pl.ds(0, dma_size)],
            vmem_ref.at[0, pl.ds(0, dma_size)],
            sem,
        ).wait()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class OutBufferedRef(BaseBufferedRef):
    def copy_out(self, dst_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_sends is not None
        assert self.window_ref is not None
        slot = self.current_copy_out_slot
        sem = self.sem_sends.at[slot]
        vmem_ref = self.window_ref.at[slot]
        p_id = grid_indices[0]

        for idx in range(self.cfg.seq_tile_size):
            r_base = self.metadata_ref.p_id_to_r_base[p_id, idx]
            dma_size = self.metadata_ref.p_id_to_r_size[p_id, idx]
            pltpu.make_async_copy(
                vmem_ref.at[idx, pl.ds(0, dma_size)],
                dst_ref.at[pl.ds(r_base, dma_size)],
                sem,
            ).start()

    def wait_out(self, dst_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_sends is not None
        assert self.window_ref is not None
        slot = self.current_wait_out_slot
        sem = self.sem_sends.at[slot]
        vmem_ref = self.window_ref.at[slot]
        p_id = grid_indices[0]

        dma_size = 0
        for idx in range(self.cfg.seq_tile_size):
            dma_size += self.metadata_ref.p_id_to_r_size[p_id, idx]

        pltpu.make_async_copy(
            vmem_ref.at[0, pl.ds(0, dma_size)],
            vmem_ref.at[0, pl.ds(0, dma_size)],
            sem,
        ).wait()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class StateInBufferedRef(BaseBufferedRef):
    """Input buffered ref for per-sequence initial state (conv / recurrent).

    The VMEM window holds one initial state per sequence in the tile,
    [seq_tile_size, 1, *state_shape], read from
    `state_indices[s] + read_offset[s]` into position 0 of row `idx`.
    """

    def copy_in(self, src_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_recvs is not None
        assert self.window_ref is not None
        slot = self.current_copy_in_slot
        sem = self.sem_recvs.at[slot]
        vmem_ref = self.window_ref.at[slot]
        p_id = grid_indices[0]

        for idx in range(self.cfg.seq_tile_size):
            is_first_tile = self.metadata_ref.p_id_is_first_tile[p_id, idx]
            s_idx = self.metadata_ref.p_id_to_s_idx[p_id, idx]
            state_idx = self.metadata_ref.s_idx_to_state_indices[s_idx]
            has_initial_state = self.metadata_ref.s_idx_has_initial_state[s_idx]
            should_read = jnp.logical_and(is_first_tile, has_initial_state)
            dma_size = jnp.where(should_read, 1, 0)

            # Resume from the checkpoint of the last accepted token.
            state_idx += self.metadata_ref.s_idx_to_read_offset[s_idx]

            pltpu.make_async_copy(
                src_ref.at[pl.ds(state_idx, dma_size)],
                vmem_ref.at[idx, pl.ds(0, dma_size)],
                sem,
            ).start()

    def wait_in(self, src_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_recvs is not None
        assert self.window_ref is not None
        slot = self.current_wait_in_slot
        sem = self.sem_recvs.at[slot]
        vmem_ref = self.window_ref.at[slot]
        p_id = grid_indices[0]

        dma_size = 0
        for idx in range(self.cfg.seq_tile_size):
            is_first_tile = self.metadata_ref.p_id_is_first_tile[p_id, idx]
            s_idx = self.metadata_ref.p_id_to_s_idx[p_id, idx]
            has_initial_state = self.metadata_ref.s_idx_has_initial_state[s_idx]
            should_read = jnp.logical_and(is_first_tile, has_initial_state)
            dma_size += jnp.where(should_read, 1, 0)

        # NOTE: With bounds checks disabled, the self-copy descriptor may
        # nominally exceed the window row; it is never executed, only used
        # to wait for the same number of bytes `copy_in` issued.
        wait_ref = vmem_ref.at[0, pl.ds(0, dma_size)]
        pltpu.make_async_copy(wait_ref, wait_ref, sem).wait()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class StateOutBufferedRef(BaseBufferedRef):
    """Output buffered ref for per-sequence state checkpoints (conv / recurrent).

    The VMEM window holds one state per window position,
    [seq_tile_size, window_size, *state_shape]. After compute, the first
    `min(r_size, window_size)` checkpoints are written back to
    `state_indices[s] .. + that many slots`. Keeping loads in a separate
    window stops the load for tile p + 2, issued during step p + 1, from
    overwriting the slot that tile p's store is still reading.
    """

    def _track_size(self, p_id, idx):
        s_idx = self.metadata_ref.p_id_to_s_idx[p_id, idx]
        r_base = self.metadata_ref.p_id_to_r_base[p_id, idx]
        r_size = self.metadata_ref.p_id_to_r_size[p_id, idx]
        end = self.metadata_ref.s_idx_to_track_end[s_idx]
        return jnp.where((r_size > 0) & (r_base + r_size == end), 1, 0)

    def copy_out(self, dst_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_sends is not None
        assert self.window_ref is not None
        slot = self.current_copy_out_slot
        sem = self.sem_sends.at[slot]
        vmem_ref = self.window_ref.at[slot]
        p_id = grid_indices[0]

        for idx in range(self.cfg.seq_tile_size):
            is_last_tile = self.metadata_ref.p_id_is_last_tile[p_id, idx]
            s_idx = self.metadata_ref.p_id_to_s_idx[p_id, idx]
            state_idx = self.metadata_ref.s_idx_to_state_indices[s_idx]
            # Write one checkpoint per valid window position, starting at the
            # group's base slot. `r_size` never exceeds `window_size` for
            # windowed sequences; the clamp is for PER_SEQ tiles, which hold
            # many tokens but keep only the final state.
            r_size = self.metadata_ref.p_id_to_r_size[p_id, idx]
            num_ckpts = jnp.minimum(r_size, self.cfg.window_size)
            dma_size = jnp.where(is_last_tile, num_ckpts, 0)

            pltpu.make_async_copy(
                vmem_ref.at[idx, pl.ds(0, dma_size)],
                dst_ref.at[pl.ds(state_idx, dma_size)],
                sem,
            ).start()
            if self.metadata_ref.s_idx_to_track_indices is not None:
                track_size = self._track_size(p_id, idx)
                track_idx = self.metadata_ref.s_idx_to_track_indices[s_idx]
                pltpu.make_async_copy(
                    vmem_ref.at[idx, pl.ds(0, track_size)],
                    dst_ref.at[pl.ds(track_idx, track_size)],
                    sem,
                ).start()
        if self.buffer_count == 1:
            # The pipeline runs the next tile's body before waiting on this
            # copy-out, so a single window must drain now (as jax's own
            # single-buffered outputs do with a sync copy).
            self._wait_copies(grid_indices)

    def wait_out(self, dst_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        if self.buffer_count > 1:
            self._wait_copies(grid_indices)

    def _wait_copies(self, grid_indices: tuple[int | jax.Array]):
        assert self.sem_sends is not None
        assert self.window_ref is not None
        slot = self.current_wait_out_slot
        sem = self.sem_sends.at[slot]
        vmem_ref = self.window_ref.at[slot]
        p_id = grid_indices[0]

        dma_size = 0
        for idx in range(self.cfg.seq_tile_size):
            is_last_tile = self.metadata_ref.p_id_is_last_tile[p_id, idx]
            r_size = self.metadata_ref.p_id_to_r_size[p_id, idx]
            num_ckpts = jnp.minimum(r_size, self.cfg.window_size)
            dma_size += jnp.where(is_last_tile, num_ckpts, 0)
            if self.metadata_ref.s_idx_to_track_indices is not None:
                # Wait for both the active-state write and the snapshot before
                # the pipeline reuses this VMEM window.
                dma_size += self._track_size(p_id, idx)

        # NOTE: With bounds checks disabled, the self-copy descriptor may
        # nominally exceed the window row; it is never executed, only used
        # to wait for the same number of bytes `copy_out` issued.
        wait_ref = vmem_ref.at[0, pl.ds(0, dma_size)]
        pltpu.make_async_copy(wait_ref, wait_ref, sem).wait()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class PagedStateInBufferedRef(StateInBufferedRef):
    """Initial state gathered from per-head page rows.

    Same window and gating as ``StateInBufferedRef``, but the source is a
    float32 view of page rows, [num_pages, R, C], and head ``h`` of
    sequence ``s`` is read from row ``s_idx_to_state_pages[s, h]``. The
    per-head copies add up to the dense path's bytes, so its wait applies.
    """

    def copy_in(self, src_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_recvs is not None
        assert self.window_ref is not None
        sem = self.sem_recvs.at[self.current_copy_in_slot]
        vmem_ref = self.window_ref.at[self.current_copy_in_slot]
        p_id = grid_indices[0]
        pages = self.metadata_ref.s_idx_to_state_pages

        for idx in range(self.cfg.seq_tile_size):
            is_first_tile = self.metadata_ref.p_id_is_first_tile[p_id, idx]
            s_idx = self.metadata_ref.p_id_to_s_idx[p_id, idx]
            has_initial_state = self.metadata_ref.s_idx_has_initial_state[s_idx]
            should_read = jnp.logical_and(is_first_tile, has_initial_state)
            dma_size = jnp.where(should_read, 1, 0)
            for head in range(self.cfg.num_v_heads):
                pltpu.make_async_copy(
                    src_ref.at[pl.ds(pages[s_idx, head], dma_size)],
                    vmem_ref.at[idx, 0, pl.ds(head, dma_size)],
                    sem,
                ).start()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class PagedStateOutBufferedRef(StateOutBufferedRef):
    """Final state (and radix snapshot) scattered to per-head page rows;
    the inverse of ``PagedStateInBufferedRef``. Without
    speculative decoding the window holds one checkpoint per sequence."""

    def copy_out(self, dst_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_sends is not None
        assert self.window_ref is not None
        sem = self.sem_sends.at[self.current_copy_out_slot]
        vmem_ref = self.window_ref.at[self.current_copy_out_slot]
        p_id = grid_indices[0]
        pages = self.metadata_ref.s_idx_to_state_pages
        track_pages = self.metadata_ref.s_idx_to_track_state_pages

        for idx in range(self.cfg.seq_tile_size):
            is_last_tile = self.metadata_ref.p_id_is_last_tile[p_id, idx]
            s_idx = self.metadata_ref.p_id_to_s_idx[p_id, idx]
            r_size = self.metadata_ref.p_id_to_r_size[p_id, idx]
            dma_size = jnp.where(is_last_tile, jnp.minimum(r_size, 1), 0)
            track_size = None
            if track_pages is not None:
                track_size = self._track_size(p_id, idx)
            for head in range(self.cfg.num_v_heads):
                pltpu.make_async_copy(
                    vmem_ref.at[idx, pl.ds(0, dma_size), head],
                    dst_ref.at[pl.ds(pages[s_idx, head], dma_size)],
                    sem,
                ).start()
                if track_size is not None:
                    pltpu.make_async_copy(
                        vmem_ref.at[idx, pl.ds(0, track_size), head],
                        dst_ref.at[pl.ds(track_pages[s_idx, head], track_size)],
                        sem,
                    ).start()
        if self.buffer_count == 1:
            self._wait_copies(grid_indices)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class ExternalStateInBufferedRef(StateInBufferedRef):
    """Initial state tiles streamed from an indexed external state source.

    Unlike ``StateInBufferedRef``'s dense per-slot state tensor, the source
    stores each slot's state as raw bytes inside a window of ``stride``
    consecutive source blocks addressed by the slot's state index;
    ``region`` selects the block/row range of this state within that
    window. copy_in moves the whole region with one contiguous async copy
    per slot, gated by the same first-tile and has_initial_state metadata as
    the dense path, so padded or invalid slots move no bytes. vmem_ldst
    applies the region's typed view when the tile is loaded.

    The VMEM tile holds one region per slot,
    [seq_tile_size, 1, nblocks, nrows, *payload]: the initial state, the
    checkpoint selected by the sequence's read offset, is read into
    position 0.
    """

    region: config.StateRegion = dataclasses.field(metadata=dict(static=True))
    stride: int = dataclasses.field(metadata=dict(static=True))

    def _ckpt_state_idx(self, s_idx, ckpt):
        """Source block holding checkpoint `ckpt` of sequence `s_idx`.

        With speculative decoding every checkpoint is an independent
        source block, so the index is looked up rather than derived from a
        base. Without it there is only checkpoint 0, in the slot's own
        state block.
        """
        ckpt_indices = self.metadata_ref.s_idx_to_ckpt_indices
        if ckpt_indices is None:
            return self.metadata_ref.s_idx_to_state_indices[s_idx]
        return ckpt_indices[s_idx, ckpt]

    def _region_slice(self, src_ref: jax.Ref, state_idx, nblocks):
        assert self.cfg.state_plan is not None
        base = state_idx * self.stride + self.region.kb0
        if self.cfg.state_plan.whole_block_dma or (
            self.region.row0 == 0 and self.region.nrows == src_ref.shape[1]
        ):
            return src_ref.at[pl.ds(base, nblocks)]
        return src_ref.at[
            pl.ds(base, nblocks), pl.ds(self.region.row0, self.region.nrows)
        ]

    def copy_in(self, src_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_recvs is not None
        assert self.window_ref is not None
        slot = self.current_copy_in_slot
        sem = self.sem_recvs.at[slot]
        vmem_ref = self.window_ref.at[slot]
        p_id = grid_indices[0]

        for idx in range(self.cfg.seq_tile_size):
            is_first_tile = self.metadata_ref.p_id_is_first_tile[p_id, idx]
            s_idx = self.metadata_ref.p_id_to_s_idx[p_id, idx]
            has_initial_state = self.metadata_ref.s_idx_has_initial_state[s_idx]
            should_read = jnp.logical_and(is_first_tile, has_initial_state)
            nblocks = jnp.where(should_read, self.region.nblocks, 0)

            # Resume from the checkpoint of the last accepted token.
            read_ckpt = self.metadata_ref.s_idx_to_read_offset[s_idx]
            state_idx = self._ckpt_state_idx(s_idx, read_ckpt)

            pltpu.make_async_copy(
                self._region_slice(src_ref, state_idx, nblocks),
                vmem_ref.at[idx, 0, pl.ds(0, nblocks)],
                sem,
            ).start()

    def wait_in(self, src_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_recvs is not None
        assert self.window_ref is not None
        slot = self.current_wait_in_slot
        sem = self.sem_recvs.at[slot]
        vmem_ref = self.window_ref.at[slot]
        p_id = grid_indices[0]

        dma_size = 0
        for idx in range(self.cfg.seq_tile_size):
            is_first_tile = self.metadata_ref.p_id_is_first_tile[p_id, idx]
            s_idx = self.metadata_ref.p_id_to_s_idx[p_id, idx]
            has_initial_state = self.metadata_ref.s_idx_has_initial_state[s_idx]
            should_read = jnp.logical_and(is_first_tile, has_initial_state)
            dma_size += jnp.where(should_read, 1, 0)

        # Each slot's copy covers one full region tile (all nblocks), read
        # into position 0 of its row; wait per slot. NOTE: With bounds checks
        # disabled, the descriptor may nominally exceed the window row; it is
        # never executed, only used to wait for the same number of bytes
        # `copy_in` issued.
        wait_ref = vmem_ref.at[0, pl.ds(0, dma_size)]
        pltpu.make_async_copy(wait_ref, wait_ref, sem).wait()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True, kw_only=True)
class ExternalStateOutBufferedRef(StateOutBufferedRef):
    """Output state checkpoint tiles streamed to an indexed external state source.

    The source layout and ``region`` addressing match
    ``ExternalStateInBufferedRef``. copy_out writes each valid window
    position's region with its own async copy, gated by the last-tile
    metadata, so padded or invalid slots move no bytes. The kernel encodes
    each checkpoint through the region's typed view before the tile is
    stored.

    The VMEM tile holds one region per window position,
    [seq_tile_size, window_size, nblocks, nrows, *payload]; after compute
    the first `min(r_size, window_size)` checkpoints are written back to the
    slot's checkpoints `0..`. Without speculative decoding `window_size` is
    1, reducing to a single region per slot.
    """

    region: config.StateRegion = dataclasses.field(metadata=dict(static=True))
    stride: int = dataclasses.field(metadata=dict(static=True))
    # The PCP fused kernel writes one compact update per sequence and applies
    # those updates to the donated pool outside Pallas.  Keeping the compact
    # output ref here lets the regular buffered pipeline retain its state
    # copy-in schedule without exposing the whole pool as a Pallas output.
    # Other V3 callers leave this unset and continue to write directly to the
    # aliased external source.
    compact_output_ref: Any | None = dataclasses.field(
        default=None, metadata=dict(static=True)
    )

    def _ckpt_state_idx(self, s_idx, ckpt):
        """Source block holding checkpoint `ckpt` of sequence `s_idx`.

        With speculative decoding every checkpoint is an independent
        source block, so the index is looked up rather than derived from a
        base. Without it there is only checkpoint 0, in the slot's own
        state block.
        """
        ckpt_indices = self.metadata_ref.s_idx_to_ckpt_indices
        if ckpt_indices is None:
            return self.metadata_ref.s_idx_to_state_indices[s_idx]
        return ckpt_indices[s_idx, ckpt]

    def _region_slice(self, src_ref: jax.Ref, state_idx, nblocks):
        assert self.cfg.state_plan is not None
        base = state_idx * self.stride + self.region.kb0
        if self.cfg.state_plan.whole_block_dma or (
            self.region.row0 == 0 and self.region.nrows == src_ref.shape[1]
        ):
            return src_ref.at[pl.ds(base, nblocks)]
        return src_ref.at[
            pl.ds(base, nblocks), pl.ds(self.region.row0, self.region.nrows)
        ]

    def _unit(self) -> int:
        return self.region.nblocks

    def _copy_out_compact(self, grid_indices: tuple[int | jax.Array]):
        """PCP fused kernel: one compact update per sequence.

        The updates are applied to the donated pool outside Pallas, so the
        pool never has to be exposed as a Pallas output. This path predates
        per-checkpoint blocks and PCP rejects speculative decoding, so it
        writes the compact tile without checkpoint addressing.
        """
        assert self.sem_sends is not None
        assert self.window_ref is not None
        assert self.compact_output_ref is not None
        slot = self.current_copy_out_slot
        sem = self.sem_sends.at[slot]
        vmem_ref = self.window_ref.at[slot]
        p_id = grid_indices[0]

        for idx in range(self.cfg.seq_tile_size):
            is_last_tile = self.metadata_ref.p_id_is_last_tile[p_id, idx]
            s_idx = self.metadata_ref.p_id_to_s_idx[p_id, idx]
            r_size = self.metadata_ref.p_id_to_r_size[p_id, idx]
            num_ckpts = jnp.minimum(r_size, self.cfg.window_size)
            dma_size = jnp.where(is_last_tile, num_ckpts * self._unit(), 0)

            pltpu.make_async_copy(
                vmem_ref.at[idx, 0, pl.ds(0, dma_size)],
                self.compact_output_ref.at[s_idx, pl.ds(0, dma_size)],
                sem,
            ).start()

    def copy_out(self, dst_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        if self.compact_output_ref is not None:
            return self._copy_out_compact(grid_indices)
        assert self.sem_sends is not None
        assert self.window_ref is not None
        slot = self.current_copy_out_slot
        sem = self.sem_sends.at[slot]
        vmem_ref = self.window_ref.at[slot]
        p_id = grid_indices[0]

        for idx in range(self.cfg.seq_tile_size):
            is_last_tile = self.metadata_ref.p_id_is_last_tile[p_id, idx]
            s_idx = self.metadata_ref.p_id_to_s_idx[p_id, idx]
            # One checkpoint per valid window position, starting at the
            # slot's checkpoint 0. `r_size` never exceeds `window_size` for
            # windowed sequences; the clamp is for PER_SEQ tiles, which
            # hold many tokens but keep only the final state.
            r_size = self.metadata_ref.p_id_to_r_size[p_id, idx]
            num_ckpts = jnp.minimum(r_size, self.cfg.window_size)

            for t in range(self.cfg.window_size):
                should_write = jnp.logical_and(is_last_tile, t < num_ckpts)
                nblocks = jnp.where(should_write, self.region.nblocks, 0)
                state_idx = self._ckpt_state_idx(s_idx, t)
                pltpu.make_async_copy(
                    vmem_ref.at[idx, t, pl.ds(0, nblocks)],
                    self._region_slice(dst_ref, state_idx, nblocks),
                    sem,
                ).start()

    def wait_out(self, dst_ref: jax.Ref, grid_indices: tuple[int | jax.Array]):
        assert self.sem_sends is not None
        assert self.window_ref is not None
        slot = self.current_wait_out_slot
        sem = self.sem_sends.at[slot]
        vmem_ref = self.window_ref.at[slot]
        p_id = grid_indices[0]

        dma_size = 0
        for idx in range(self.cfg.seq_tile_size):
            is_last_tile = self.metadata_ref.p_id_is_last_tile[p_id, idx]
            r_size = self.metadata_ref.p_id_to_r_size[p_id, idx]
            num_ckpts = jnp.minimum(r_size, self.cfg.window_size)
            dma_size += jnp.where(is_last_tile, num_ckpts, 0)

        # Each checkpoint's copy covers one full region tile; wait for that
        # many region tiles along the window dim of one sequence row (the
        # descriptor may nominally exceed it, see the NOTE in
        # ExternalStateInBufferedRef.wait_in).
        wait_ref = vmem_ref.at[0, pl.ds(0, dma_size)]
        pltpu.make_async_copy(wait_ref, wait_ref, sem).wait()


def _pipeline_mode(
    cfg: config.GDNConfig, buffer_count: int | None = None
) -> pl.Buffered:
    return pl.Buffered(
        buffer_count=cfg.num_buffers if buffer_count is None else buffer_count,
        use_lookahead=False,
    )


def _tile_spec(
    cfg: config.GDNConfig,
    block_shape: tuple[int, ...],
    buffer_count: int | None = None,
) -> pl.BlockSpec:
    return pl.BlockSpec(
        block_shape=block_shape,
        memory_space=pltpu.VMEM,
        index_map=lambda i: (i,),
        pipeline_mode=_pipeline_mode(cfg, buffer_count),
    )


def create_input_alloc(
    metadata_ref: MetadataRef,
    ref: jax.Array,
    block_shape: tuple[int, ...],
    cfg: config.GDNConfig,
) -> InBufferedRef:
    """Token-row input tile: [seq_tile_size, chunk_size, 1, cols]."""
    return InBufferedRef.input(
        spec=_tile_spec(cfg, block_shape),
        dtype_or_type=ref,
        buffer_count=cfg.num_buffers,
        use_lookahead=False,
        cfg=cfg,
        metadata_ref=metadata_ref,
    )


def create_output_alloc(
    metadata_ref: MetadataRef,
    ref: jax.Array,
    block_shape: tuple[int, ...],
    cfg: config.GDNConfig,
) -> OutBufferedRef:
    return OutBufferedRef.output(
        spec=_tile_spec(cfg, block_shape),
        dtype_or_type=ref,
        buffer_count=cfg.num_buffers,
        use_lookahead=False,
        cfg=cfg,
        metadata_ref=metadata_ref,
    )


def create_dense_state_allocs(
    metadata_ref: MetadataRef,
    state_ref: jax.Array,
    state_shape: tuple[int, ...],
    cfg: config.GDNConfig,
) -> tuple[StateInBufferedRef, StateOutBufferedRef]:
    """Dense per-slot state: one initial state per sequence in, one checkpoint
    per window position out (1 without speculative decoding)."""
    in_alloc = StateInBufferedRef.input(
        spec=_tile_spec(cfg, (cfg.seq_tile_size, 1, *state_shape)),
        dtype_or_type=state_ref,
        buffer_count=cfg.num_buffers,
        use_lookahead=False,
        cfg=cfg,
        metadata_ref=metadata_ref,
    )
    out_alloc = StateOutBufferedRef.output(
        spec=_tile_spec(
            cfg,
            (cfg.seq_tile_size, cfg.window_size, *state_shape),
            cfg.state_out_buffers,
        ),
        dtype_or_type=state_ref,
        buffer_count=cfg.state_out_buffers,
        use_lookahead=False,
        cfg=cfg,
        metadata_ref=metadata_ref,
    )
    return in_alloc, out_alloc


def _activation_shape(cfg: config.GDNConfig, cols: int) -> tuple[int, ...]:
    return (cfg.seq_tile_size, cfg.chunk_size, 1, cols)


def _qkv_out_allocs(
    metadata_ref: MetadataRef,
    qkv_ref: jax.Array,
    out_ref: jax.Array,
    cfg: config.GDNConfig,
) -> tuple[InBufferedRef, OutBufferedRef]:
    qkv_alloc = create_input_alloc(
        metadata_ref, qkv_ref, _activation_shape(cfg, cfg.dim_size), cfg
    )
    out_shape = (cfg.seq_tile_size, cfg.chunk_size, cfg.num_v_heads, cfg.v_head_dim)
    out_alloc = create_output_alloc(metadata_ref, out_ref, out_shape, cfg)
    return qkv_alloc, out_alloc


def create_conv_allocs(
    metadata_ref: MetadataRef,
    qkv_ref: jax.Array,
    out_ref: jax.Array,
    conv_state_ref: jax.Array,
    cfg: config.GDNConfig,
) -> tuple[InBufferedRef, OutBufferedRef, StateInBufferedRef, StateOutBufferedRef]:
    """(qkv, out, conv state in, conv state out) allocs over dense conv states."""
    qkv_alloc, out_alloc = _qkv_out_allocs(metadata_ref, qkv_ref, out_ref, cfg)
    conv_in_alloc, conv_out_alloc = create_dense_state_allocs(
        metadata_ref,
        conv_state_ref,
        (cfg.prev_kernel_size, 1, cfg.dim_size),
        cfg,
    )
    return qkv_alloc, out_alloc, conv_in_alloc, conv_out_alloc


def create_allocs(
    metadata_ref: MetadataRef,
    qkv_ref: jax.Array,
    b_ref: jax.Array,
    a_ref: jax.Array,
    out_ref: jax.Array,
    conv_state_ref: jax.Array,
    recurrent_state_ref: jax.Array,
    cfg: config.GDNConfig,
    conv_state_output_ref: jax.Array | None = None,
    recurrent_state_output_ref: jax.Array | None = None,
) -> tuple[
    InBufferedRef,
    InBufferedRef,
    InBufferedRef,
    StateInBufferedRef,
    StateInBufferedRef,
    OutBufferedRef,
    StateOutBufferedRef,
    StateOutBufferedRef,
]:
    compact_state_output = conv_state_output_ref is not None
    if compact_state_output != (recurrent_state_output_ref is not None):
        raise ValueError(
            "Conv and recurrent compact state outputs must be set together."
        )
    if compact_state_output and cfg.state_plan is None:
        raise ValueError("Compact state outputs require an external state source plan.")
    if compact_state_output and cfg.window_size != 1:
        raise ValueError(
            "Compact external state outputs do not support checkpoint "
            f"windows, got window_size={cfg.window_size}."
        )
    if cfg.state_out_buffers != cfg.num_buffers and cfg.state_plan is not None:
        raise ValueError("state_out_buffers applies to dense states only.")

    qkv_shape = (cfg.seq_tile_size, cfg.chunk_size, 1, cfg.dim_size)
    b_shape = (cfg.seq_tile_size, cfg.chunk_size, 1, cfg.aligned_num_v_heads)
    # Same shape as b under GDN; under KDA the gate is per-channel, so it is
    # d_k times wider (see GDNConfig.gate_dim).
    a_shape = (cfg.seq_tile_size, cfg.chunk_size, 1, cfg.aligned_gate_dim)

    out_shape = (
        cfg.seq_tile_size,
        cfg.chunk_size,
        cfg.num_v_heads,
        cfg.v_head_dim,
    )

    pipeline_mode = pl.Buffered(buffer_count=cfg.num_buffers, use_lookahead=False)

    block_spec_partial = functools.partial(
        pl.BlockSpec,
        memory_space=pltpu.VMEM,
        index_map=lambda i: (i,),
        pipeline_mode=pipeline_mode,
    )

    qkv_spec = block_spec_partial(block_shape=qkv_shape)
    b_spec = block_spec_partial(block_shape=b_shape)
    a_spec = block_spec_partial(block_shape=a_shape)
    in_buffered_partial = functools.partial(
        InBufferedRef.input,
        buffer_count=pipeline_mode.buffer_count,
        use_lookahead=pipeline_mode.use_lookahead,
        cfg=cfg,
        metadata_ref=metadata_ref,
    )
    qkv_alloc = in_buffered_partial(spec=qkv_spec, dtype_or_type=qkv_ref)
    b_alloc = in_buffered_partial(spec=b_spec, dtype_or_type=b_ref)
    a_alloc = in_buffered_partial(spec=a_spec, dtype_or_type=a_ref)

    out_alloc = OutBufferedRef.output(
        spec=block_spec_partial(block_shape=out_shape),
        dtype_or_type=out_ref,
        buffer_count=pipeline_mode.buffer_count,
        use_lookahead=pipeline_mode.use_lookahead,
        cfg=cfg,
        metadata_ref=metadata_ref,
    )

    if cfg.state_plan is None:
        # Initial state needs only 1 slot per sequence; output holds one
        # checkpoint per window position (1 without speculative decoding).
        conv_in_shape = (
            cfg.seq_tile_size,
            1,
            cfg.prev_kernel_size,
            1,
            cfg.dim_size,
        )
        recurrent_in_shape = (
            cfg.seq_tile_size,
            1,
            cfg.num_v_heads,
            cfg.kq_head_dim,
            cfg.v_head_dim,
        )
        conv_out_shape = (
            cfg.seq_tile_size,
            cfg.window_size,
            cfg.prev_kernel_size,
            1,
            cfg.dim_size,
        )
        recurrent_out_shape = (
            cfg.seq_tile_size,
            cfg.window_size,
            cfg.num_v_heads,
            cfg.kq_head_dim,
            cfg.v_head_dim,
        )
        in_cls, out_cls = StateInBufferedRef, StateOutBufferedRef
        if cfg.paged_states:
            in_cls, out_cls = PagedStateInBufferedRef, PagedStateOutBufferedRef
            # One float32 conv page row [R, C] per value head (see
            # GDNConfig.paged_states); vmem_ldst maps it to the dense state.
            conv_row = conv_state_ref.shape[1:]
            conv_in_shape = (cfg.seq_tile_size, 1, cfg.num_v_heads, *conv_row)
            conv_out_shape = (
                cfg.seq_tile_size,
                cfg.window_size,
                cfg.num_v_heads,
                *conv_row,
            )
        state_in_partial = functools.partial(
            in_cls.input,
            buffer_count=pipeline_mode.buffer_count,
            use_lookahead=pipeline_mode.use_lookahead,
            cfg=cfg,
            metadata_ref=metadata_ref,
        )
        conv_in_alloc = state_in_partial(
            spec=block_spec_partial(block_shape=conv_in_shape),
            dtype_or_type=conv_state_ref,
        )
        recurrent_in_alloc = state_in_partial(
            spec=block_spec_partial(block_shape=recurrent_in_shape),
            dtype_or_type=recurrent_state_ref,
        )
        state_out_partial = functools.partial(
            out_cls.output,
            buffer_count=cfg.state_out_buffers,
            use_lookahead=pipeline_mode.use_lookahead,
            cfg=cfg,
            metadata_ref=metadata_ref,
        )
        state_out_mode = pl.Buffered(
            buffer_count=cfg.state_out_buffers, use_lookahead=False
        )
        conv_out_alloc = state_out_partial(
            spec=block_spec_partial(
                block_shape=conv_out_shape, pipeline_mode=state_out_mode
            ),
            dtype_or_type=conv_state_ref,
        )
        recurrent_out_alloc = out_cls.output(
            spec=block_spec_partial(
                block_shape=recurrent_out_shape, pipeline_mode=state_out_mode
            ),
            dtype_or_type=recurrent_state_ref,
            buffer_count=cfg.state_out_buffers,
            use_lookahead=pipeline_mode.use_lookahead,
            cfg=cfg,
            metadata_ref=metadata_ref,
        )
    else:
        # Both state regions stream from/to the one external source ref
        # (passed as both state refs); the tiles keep the source's raw
        # block layout and vmem_ldst applies the typed region view. Like
        # the dense path, the input tile holds one region per sequence and
        # the output tile one region per window position (a single one
        # without speculative decoding).
        plan = cfg.state_plan
        if plan.whole_block_dma:
            # Whole-block DMA transfers complete pages, retaining all inner dims.
            conv_in_shape = (
                cfg.seq_tile_size,
                1,
                plan.conv.nblocks,
                *conv_state_ref.shape[1:],
            )
            recurrent_in_shape = (
                cfg.seq_tile_size,
                1,
                plan.recurrent.nblocks,
                *recurrent_state_ref.shape[1:],
            )
            conv_out_shape = (
                cfg.seq_tile_size,
                cfg.window_size,
                plan.conv.nblocks,
                *conv_state_ref.shape[1:],
            )
            recurrent_out_shape = (
                cfg.seq_tile_size,
                cfg.window_size,
                plan.recurrent.nblocks,
                *recurrent_state_ref.shape[1:],
            )
        else:
            payload = conv_state_ref.shape[2:]
            conv_in_shape = (
                cfg.seq_tile_size,
                1,
                plan.conv.nblocks,
                plan.conv.nrows,
                *payload,
            )
            recurrent_in_shape = (
                cfg.seq_tile_size,
                1,
                plan.recurrent.nblocks,
                plan.recurrent.nrows,
                *payload,
            )
            conv_out_shape = (
                cfg.seq_tile_size,
                cfg.window_size,
                plan.conv.nblocks,
                plan.conv.nrows,
                *payload,
            )
            recurrent_out_shape = (
                cfg.seq_tile_size,
                cfg.window_size,
                plan.recurrent.nblocks,
                plan.recurrent.nrows,
                *payload,
            )
        ext_in_partial = functools.partial(
            ExternalStateInBufferedRef.input,
            buffer_count=pipeline_mode.buffer_count,
            use_lookahead=pipeline_mode.use_lookahead,
            cfg=cfg,
            metadata_ref=metadata_ref,
            stride=plan.stride,
        )
        conv_in_alloc = ext_in_partial(
            spec=block_spec_partial(block_shape=conv_in_shape),
            dtype_or_type=conv_state_ref,
            region=plan.conv,
        )
        recurrent_in_alloc = ext_in_partial(
            spec=block_spec_partial(block_shape=recurrent_in_shape),
            dtype_or_type=conv_state_ref,
            region=plan.recurrent,
        )
        ext_out_partial = functools.partial(
            ExternalStateOutBufferedRef.output,
            buffer_count=pipeline_mode.buffer_count,
            use_lookahead=pipeline_mode.use_lookahead,
            cfg=cfg,
            metadata_ref=metadata_ref,
            stride=plan.stride,
        )
        conv_out_alloc = ext_out_partial(
            spec=block_spec_partial(block_shape=conv_out_shape),
            dtype_or_type=conv_state_ref,
            region=plan.conv,
            compact_output_ref=conv_state_output_ref,
        )
        recurrent_out_alloc = ext_out_partial(
            spec=block_spec_partial(block_shape=recurrent_out_shape),
            dtype_or_type=conv_state_ref,
            region=plan.recurrent,
            compact_output_ref=recurrent_state_output_ref,
        )

    return (
        qkv_alloc,
        b_alloc,
        a_alloc,
        conv_in_alloc,
        recurrent_in_alloc,
        out_alloc,
        conv_out_alloc,
        recurrent_out_alloc,
    )
