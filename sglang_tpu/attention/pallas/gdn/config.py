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
# Source: src/vllm_torchtpu/kernels/gdn/v3/config.py
# SGLang changes: GDNConfig.packed_weights.

import dataclasses
import enum
import math
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


class AttentionMode(enum.StrEnum):
    # Gated Delta Net: one scalar gate per value head.
    GDN = enum.auto()
    # Kimi Delta Attention: the gate is per-channel, so it carries
    # `kq_head_dim` values per value head instead of one.
    KDA = enum.auto()


class GDNMode(enum.StrEnum):
    # Multiple sequences per tile, one tile per sequence. Each sequence
    # carries `window_size` tokens: a single decoded token, or a speculative
    # verify window. See `GDNConfig.window_size`.
    BATCHED = enum.auto()
    PER_SEQ = enum.auto()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Dtypes:
    act_in: jnp.dtype
    act_out: jnp.dtype
    compute: jnp.dtype
    recurrent_state: jnp.dtype
    conv_state: jnp.dtype


@dataclasses.dataclass(frozen=True)
class StateRegion:
    """Copy-plan for one state region of an indexed external state source.

    A slot's region spans ``nblocks`` consecutive source blocks starting
    ``kb0`` blocks into the slot's window, rows ``[row0, row0 + nrows)``
    of each — one contiguous DMA per slot. The raw bytes are accessed
    through a typed view (``view_dtype`` elements, ``lane_split``-way
    128-lane split); the leading ``rows_used`` typed rows carry the
    state, the rest is zero padding.
    """

    kb0: int
    nblocks: int
    row0: int
    nrows: int
    view_dtype: jnp.dtype
    lane_split: int
    rows_used: int
    # Optional static typed-row permutation between the pool's stored row
    # order and the kernel's logical row order: logical_rows[i] is stored
    # at typed row rows_perm[i].  None or the identity means the stored
    # order IS the logical order.  Used by the QK pair-blocked conv layout,
    # where full-width states interleave Q and K row-pairs per tap so that
    # one whole pool token holds one head-pair's Q and K rows.
    rows_perm: tuple[int, ...] | None = None


@dataclasses.dataclass(frozen=True)
class StateSourcePlan:
    """States live in an indexed external source instead of dense per-slot
    tensors: each state index owns a window of ``stride`` consecutive
    source blocks holding both state regions.

    The plan describes one checkpoint's geometry. With speculative
    decoding every checkpoint is an independent source block named by
    ``MetadataRef.s_idx_to_ckpt_indices`` and reuses this same geometry,
    so nothing here varies with the verify window."""

    stride: int
    conv: StateRegion
    recurrent: StateRegion
    whole_block_dma: bool = False


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class GDNConfig:
    mode: GDNMode
    dtypes: Dtypes
    batch_size: int
    dim_size: int
    kernel_size: int
    tile_size: int
    num_kq_heads: int
    num_v_heads: int
    kq_head_dim: int
    v_head_dim: int
    attention_mode: AttentionMode = AttentionMode.GDN
    # KDA only, and must be negative. Selects the bounded gate form over the
    # unbounded one; see `fused_conv1d_gdn` for the two and their validation.
    gate_lower_bound: float | None = None
    num_buffers: int = 2
    # Buffers for the dense conv/recurrent state output windows. 1 when the
    # double-buffered verify checkpoints do not fit VMEM (see
    # tiling.calculate_decode_state_out_buffers); dense states only.
    state_out_buffers: int = 2
    state_plan: StateSourcePlan | None = None
    # Max tokens per speculative verify window (= num_speculative_tokens + 1),
    # which is also the number of state checkpoints kept per sequence. The
    # kernel reads a sequence's initial state from
    # `state_indices[s] + read_offset[s]` and writes one checkpoint per window
    # position to `state_indices[s] + t`, which is how rejected draft tokens
    # are rolled back (by checkpoint selection). It is 1 without speculative
    # decoding, where only the state after the last real token is kept, so
    # shapes and loops can be sized off it unconditionally and the extra axis
    # / iterations fold away in the non-speculative paths.
    window_size: int = 1
    # Run the token-recurrent scan for every tile.
    recurrent_scan: bool = False
    # KDA only: the small weights arrive as one f32 array (see
    # memory_ref.unpack_kda_weights) instead of three kernel operands.
    packed_weights: bool = False
    # KDA only (with packed_weights): fuse sigmoid-gated RMSNorm (o_norm) into
    # the kernel output epilogue with this epsilon.
    onorm_eps: float | None = None
    # Short convolution only (sconv_wrapper): no recurrent state, b, a or SiLU;
    # out = (conv(x) [+ x_t]) * output_scale.
    conv_only: bool = False
    use_residual: bool = False
    output_scale: float = 1.0
    # conv_only: per-token tap weights conv_weight[k] + dyn[t, k], dyn f32.
    dynamic: bool = False

    @property
    def chunk_size(self) -> int:
        if self.mode == GDNMode.PER_SEQ:
            return self.tile_size
        # One tile per sequence, holding its whole verify window. BATCHED is
        # the single-token case of that (window_size == 1).
        return self.window_size

    @property
    def seq_tile_size(self) -> int:
        if self.mode == GDNMode.PER_SEQ:
            return 1
        return self.tile_size

    @property
    def prev_kernel_size(self) -> int:
        return self.kernel_size - 1

    @property
    def is_kda(self) -> bool:
        return self.attention_mode == AttentionMode.KDA

    @property
    def gate_dim(self) -> int:
        """Width of the gate activation `a`, in elements per token."""
        if self.is_kda:
            return self.num_v_heads * self.kq_head_dim
        return self.num_v_heads

    @property
    def aligned_gate_dim(self) -> int:
        num_lanes = pltpu.get_tpu_info().num_lanes
        return pl.cdiv(self.gate_dim, num_lanes) * num_lanes

    @property
    def triangular_block_size(self) -> int:
        """Sub-block size of the chunked KDA intra-chunk solve.

        The diagonal sub-blocks are evaluated on the VPU/XLU with exact
        pairwise gate differences and the off-diagonal ones as MXU GEMMs,
        so this trades the two units off against each other: raising it
        moves work from MXU to XLU. More value heads already means more
        XLU work, hence the smaller blocks there.
        """
        # Within-block forward substitution issues head_groups * B / 2 broadcasts
        # per token. At 1 head group (<= 8 heads), B = 16 is optimal.
        # - GDN issues O(1 / B) between-block solver matmuls per token, so scale
        #   B inversely with head_groups (head_groups * B <= 16).
        # - KDA also tiles Aqk and L into O(1 / B^2) sub-block matmuls per token,
        #   so scale B^2 inversely with head_groups (head_groups * B**2 <= 16**2).
        head_groups = pl.cdiv(self.num_v_heads, self.HEADS_PER_GROUP)
        if self.is_kda:
            for b in (16, 8, 4):
                if head_groups * b * b <= 256:
                    return b
            return 2
        # GDN: between-block updates scale as 1 / B.
        for b in (16, 8, 4):
            if head_groups * b <= 16:
                return b
        return 2

    @property
    def use_recurrent(self) -> bool:
        """Whether GDN runs the token-recurrent scan instead of the chunked one.

        Keeping more than one state checkpoint mandates the recurrent scan,
        since the chunked path only ever produces the final state.
        `recurrent_scan` asks for it on every tile.
        """
        return self.recurrent_scan or self.chunk_size == 1 or self.window_size > 1

    @property
    def v_dim_size(self) -> int:
        return self.num_v_heads * self.v_head_dim

    @property
    def kq_dim_size(self) -> int:
        return self.num_kq_heads * self.kq_head_dim

    @property
    def v_per_kq_head(self) -> int:
        return self.num_v_heads // self.num_kq_heads

    @property
    def aligned_num_v_heads(self) -> int:
        tpu_info = pltpu.get_tpu_info()
        num_lanes = tpu_info.num_lanes
        return pl.cdiv(self.num_v_heads, num_lanes) * num_lanes

    def get_kernel_name(self) -> str:
        # Windows of different sizes compile to different kernels; keep them
        # distinguishable in profiles.
        suffix = f"_w{self.window_size}" if self.window_size > 1 else ""
        if self.conv_only:
            kind = "dynamic" if self.dynamic else "static"
            return f"sconv_{kind}_{self.mode.value}{suffix}"
        if self.is_kda and self.gate_lower_bound is not None:
            suffix += "_bounded"
        if self.onorm_eps is not None:
            suffix += "_onorm"
        return (
            f"fused_conv1d_{self.attention_mode.value}_{self.mode.value}"
            f"_b{self.seq_tile_size}_c{self.chunk_size}{suffix}"
        )

    def get_metadata(self) -> dict[str, str | int | float]:
        cfgs_dict = dataclasses.asdict(self)
        if not self.conv_only:
            # GDN / KDA kernels keep the metadata they had before the sconv fields.
            for name in ("conv_only", "use_residual", "output_scale", "dynamic"):
                del cfgs_dict[name]
        if self.onorm_eps is None:
            del cfgs_dict["onorm_eps"]
        ret = {}
        for path, val in jax.tree_util.tree_leaves_with_path(cfgs_dict):
            key = jax.tree_util.keystr(path, simple=True, separator=".")
            if not isinstance(val, str | int | float):
                val = str(val)
            ret[key] = val
        return ret

    def get_out_shape(self) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(
            (self.batch_size, self.num_v_heads, self.v_head_dim),
            self.dtypes.act_out,
        )

    # Fraction of VMEM the kernel may use. A multi-token window holds one
    # state checkpoint per position in VMEM, so for large-head models the
    # default 0.80 budget is not enough; those get a higher limit and the
    # wrapper sizes the tile against the same factor.
    DEFAULT_VMEM_FRACTION: ClassVar[float] = 0.80
    WINDOWED_VMEM_FRACTION: ClassVar[float] = 0.90
    # Headroom and floor for right-sized scoped VMEM limits on decode/verify
    # kernels (see get_vmem_limit_bytes). Leaves XLA's memory-space assignment
    # persistent VMEM room to keep weight prefetches in flight across the call.
    SCOPED_VMEM_RATIO: ClassVar[float] = 1.35
    SCOPED_VMEM_MARGIN_BYTES: ClassVar[int] = 6 * 1024 * 1024
    MIN_SCOPED_VMEM_BYTES: ClassVar[int] = 16 * 1024 * 1024
    # 64 MiB TPU v7x VMEM capacity where dynamic tile timings were calibrated;
    # capping heuristic sizing here prevents larger-VMEM chips from picking
    # untimed tiles.
    CALIBRATED_VMEM_CAPACITY_BYTES: ClassVar[int] = 64 * 1024 * 1024
    # One TPU sublane group of 8 value heads; sizes triangular_block_size head
    # groups and gates the KDA full-group prefill chunk cap.
    HEADS_PER_GROUP: ClassVar[int] = 8
    # Largest power-of-two sub-block size triangular_block_size can return.
    MAX_TRIANGULAR_BLOCK_SIZE: ClassVar[int] = 16
    # Once n_v >= HEADS_PER_GROUP fills one sublane group, C = 64 saturates the
    # KDA intra-chunk pipeline while C = 128 doubles per-token off-diagonal work.
    MAX_KDA_FULL_GROUP_CHUNK: ClassVar[int] = 64
    # Cap decode tiles at 16 sequences: larger tiles increase per-slot state DMA
    # descriptors and register spills without reducing per-slot compute.
    DECODE_TILE_SIZES: ClassVar[tuple[int, ...]] = (16, 8, 4, 2, 1)
    MIXED_TILE_SIZES: ClassVar[tuple[int, ...]] = (128, 64, 32, 16, 8, 4, 2, 1)

    @classmethod
    def get_vmem_limit_bytes(
        cls,
        window_size: int = 1,
        vmem_capacity_bytes: int | None = None,
        estimated_bytes: int | None = None,
    ) -> int:
        """Returns the VMEM limit for a kernel keeping window_size checkpoints.

        When ``estimated_bytes`` is provided, right-sizes the scoped VMEM limit
        above the kernel's estimated working set (rounded up to 1 MiB and
        clamped between ``MIN_SCOPED_VMEM_BYTES`` and the chip's fraction
        ceiling) so XLA's memory-space assignment retains VMEM room for
        overlapping weight prefetches across the kernel.
        """
        capacity = (
            pltpu.get_tpu_info().vmem_capacity_bytes
            if vmem_capacity_bytes is None
            else vmem_capacity_bytes
        )
        fraction = (
            cls.WINDOWED_VMEM_FRACTION if window_size > 1 else cls.DEFAULT_VMEM_FRACTION
        )
        ceiling = int(fraction * capacity)
        if estimated_bytes is None:
            return ceiling
        mib = 1 << 20
        raw = math.ceil(
            cls.SCOPED_VMEM_RATIO * estimated_bytes + cls.SCOPED_VMEM_MARGIN_BYTES
        )
        rounded = ((raw + mib - 1) // mib) * mib
        return min(ceiling, max(cls.MIN_SCOPED_VMEM_BYTES, rounded))

    @classmethod
    def get_tiling_vmem_limit_bytes(cls, window_size: int = 1) -> int:
        """Return heuristic VMEM budget capped at CALIBRATED_VMEM_CAPACITY_BYTES."""
        return min(
            cls.get_vmem_limit_bytes(window_size),
            cls.get_vmem_limit_bytes(
                window_size, vmem_capacity_bytes=cls.CALIBRATED_VMEM_CAPACITY_BYTES
            ),
        )

    def get_scratch_shape_dict(self) -> dict[str, Any]:
        conv_shape = (self.seq_tile_size, self.prev_kernel_size, 1, self.dim_size)
        recurrent_shape = (
            self.seq_tile_size,
            self.num_v_heads,
            self.kq_head_dim,
            self.v_head_dim,
        )

        carry_conv_scratch = carry_recurrent_scratch = None
        # NOTE: In batched mode 1 seq = 1 tile, so inter-tile carry is not
        # needed.
        if self.mode == GDNMode.PER_SEQ:
            carry_conv_scratch = pltpu.VMEM(conv_shape, jnp.float32)
            if not self.conv_only:
                carry_recurrent_scratch = pltpu.VMEM(recurrent_shape, jnp.float32)

        return dict(
            carry_conv_scratch_ref=carry_conv_scratch,
            carry_recurrent_scratch_ref=carry_recurrent_scratch,
        )
