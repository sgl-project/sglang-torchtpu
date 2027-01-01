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
import enum

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.attention.pallas.batched_rpa import utils


@dataclasses.dataclass(frozen=True)
class BlockSizes:
    """Tuning parameters for the RPA kernel."""

    bq_sz: int
    bq_c_sz: int
    bkv_sz: int
    batch_size: int
    n_buffer: int


@dataclasses.dataclass(frozen=True)
class ModelConfigs:
    """Model config that will always stay constant."""

    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    mask_value: float
    sm_scale: float = 1.0
    soft_cap: float | None = None
    sliding_window: int | None = None
    has_attention_sink: bool = False

    @property
    def num_q_heads_per_kv_head(self) -> int:
        return self.num_q_heads // self.num_kv_heads


class AttentionScope(enum.StrEnum):
    """Which KV positions to attend to.

    FULL:            attend all positions (default).
    CACHE_ONLY:      attend only cached tokens, skip new tokens.
    NEW_TOKENS_ONLY: attend only new tokens, skip cached tokens. The KV index
                     space is the sequence's global positions (``kv_lens`` is
                     the full length, the last ``q_len`` of it new), the cached
                     pages are not attended, and the new tokens are written
                     back as in FULL. HEAD_ALONG_SUBLANE fetches none of the
                     cached pages; SEQ_ALONG_LANE writes back whole pages, so
                     it fetches the cached head of the page the first new
                     token shares (and nothing else) to write it back intact.
                     With ``cp_group_size`` the cache is page-striped, so the
                     write of each new token goes to its owner rank's stripe
                     slot (``page // cp`` on rank ``page % cp``) and only the
                     owner issues it (and, under SEQ_ALONG_LANE, fetches the
                     shared page's head); a single-token row is left
                     unprocessed (output untouched, LSE -inf), its token being
                     the STRIPED launch's to attend and write.
    STRIPED:         decode under decode context parallelism in one launch:
                     attend this rank's page stripe of the cache plus the
                     sequence's new token when this rank owns its page. The
                     caller passes kv_new_lens / update_kv_cache as 1
                     on the owner and 0 elsewhere; the new token is stitched
                     and written at the end of the stripe, which is exactly
                     its slot because the owner's stripe ends on that page.
                     Decode-only (one query per sequence); the mask attends
                     every key of the stripe, so no causal offset is needed.
    """

    FULL = enum.auto()
    CACHE_ONLY = enum.auto()
    NEW_TOKENS_ONLY = enum.auto()
    STRIPED = enum.auto()

    @property
    def walks_cache_stripe(self) -> bool:
        """Whether the KV index space of this call is one rank's page stripe."""
        return self in (AttentionScope.CACHE_ONLY, AttentionScope.STRIPED)

    @property
    def skips_cached_keys(self) -> bool:
        """Whether cached keys are left unfetched and masked out."""
        return self == AttentionScope.NEW_TOKENS_ONLY


class KVLayout(enum.StrEnum):
    """Represents the different layouts for KV cache.

    - HEAD_ALONG_SUBLANE: Number of heads on sublane, head_dim on lane.
    - SEQ_ALONG_LANE: Sequence is packed along the lane, head_dim on sublane.
    """

    HEAD_ALONG_SUBLANE = enum.auto()
    SEQ_ALONG_LANE = enum.auto()


TOK_TOKENS = 256  # tokens per slice of the token-major store (transposed_out_tok)

# ServingConfigs fields added after the shared kernels shipped: left out of the kernel
# metadata at their defaults, so existing callers keep byte-identical kernels.
OPT_IN_SERVE_DEFAULTS = {
    "no_max": False,
    "skip_pad_q": False,
    "skip_pad_q_group": 256,
    "transposed_tri": False,
    "transposed_out_tok": False,
    "transposed_kv_loop": False,
    "transposed_streams_fused": False,
    "transposed_valu_exp2_every": 0,
    "transposed_valu_exp2_unmasked": False,
    "transposed_stream_piece": 32,
    "guard_new_kv": False,
    "kv_cache_row0": None,
    "dynamic_kv_cache_row0": False,
    "skip_zero_roll_stitch": False,
    "out_head_norm_eps": None,
}


@dataclasses.dataclass(frozen=True)
class ServingConfigs:
    """Serving config that can change depending on use cases."""

    num_seqs: int
    page_size: int
    total_q_tokens: int
    num_page_indices: int
    dtype_q: jnp.dtype
    dtype_kv: jnp.dtype
    dtype_out: jnp.dtype
    scale_q: int | None = None
    scale_k: int | None = None
    scale_v: int | None = None
    kv_layout: KVLayout = KVLayout.HEAD_ALONG_SUBLANE
    smem_fraction_limit_for_schedule_generation: float = 0.33
    # A floor: RpaConfigs.max_schedule_size_multiplier grows it to fit every step.
    max_schedule_size_multiplier: int = 16
    decode_query_size: int = 1
    # Context-parallel modes; see `wrapper.ragged_paged_attention`.
    cache_only: bool = False
    skip_kv_write: bool = False
    return_lse: bool = False
    cp_group_size: int | None = None
    attention_scope: AttentionScope = AttentionScope.FULL
    # Prefill tiles, env-gated in the wrapper. Exact: tiles whose every key
    # precedes every query (and lies inside the sliding window) skip the mask,
    # a power-of-two sm_scale folded into q.
    skip_full_tile_mask: bool = False
    # exp2 with log2e folded into the q scale.
    exp2_softmax: bool = False
    # Row sums from ones rows appended to V (l rides in the accumulator).
    ones_v: bool = False
    # Transposed scores with split fp8 q (see transposed.py), where use_transposed holds.
    transposed: bool = False
    # Softmax without the running row max: scores must be bounded so exp cannot overflow
    # (QK-normed models). The transposed tile then streams key chunks.
    no_max: bool = False
    # no_max transposed tiles: a partial q block (a sequence's last) at most half full runs
    # only its skip_pad_q_group-token groups up to the last query, on q blocks of at least
    # 4 groups (transposed.SKIP_PAD_Q_*); exact.
    skip_pad_q: bool = False
    skip_pad_q_group: int = 256
    # no_max transposed tile: a masked tile whose first query minus first key is a
    # multiple of gcd(bq, bkv) scores only its visible 128-key chunks; exact.
    transposed_tri: bool = False
    # Transposed tile: the output's KV head 0 slot holds the q block token major,
    # o[0] = [T, Hkv * G * head_dim] (head h = kv * G + g); slot 1 is left unwritten.
    transposed_out_tok: bool = False
    # no_max transposed tiles: roll the unmasked full tile and tile_tri across KV
    # heads with pl.loop to halve IMEM bundle size; exact.
    transposed_kv_loop: bool = False
    # no_max unmasked global transposed tiles: dual-MXU interleaved QK/PV streaming
    # (transposed_streams.py) with split-FP8 Q^T (hi + lo) and BF16 PV.
    transposed_streams_fused: bool = False
    # With transposed_streams_fused: offload every N-th piece's exp2 from EUP to
    # VALU using a 1-ULP BF16 cubic (0 disables VALU offload).
    transposed_valu_exp2_every: int = 0
    # Unmasked full-Q transposed tiles (non-streams path): compute 16 of every 64
    # exp2 rows on the VALU with a BF16 quadratic (<= 1 BF16 ULP from EUP exp2)
    # to offload the EUP. Not bit-exact vs exp2, so opt-in.
    transposed_valu_exp2_unmasked: bool = False
    # With transposed_streams_fused: keys per interleaved MXU piece (32 or 64).
    transposed_stream_piece: int = 32
    # SEQ_ALONG_LANE: fetch, stitch and write back new KV only in blocks holding new
    # tokens (multi-row q blocks read wholly from the cache skip it).
    guard_new_kv: bool = False
    # SEQ_ALONG_LANE: this call covers kv cache rows [kv_cache_row0, kv_cache_row0 +
    # 2 * num_kv_heads) of a larger pool, read and written in place (head-group calls).
    kv_cache_row0: int | None = None
    # SEQ_ALONG_LANE: same head-group slice as kv_cache_row0, supplied at runtime as
    # an int32[1] scalar prefetch so all head groups share one compiled Mosaic kernel.
    dynamic_kv_cache_row0: bool = False
    # SEQ_ALONG_LANE multi-row q blocks: skip the new-KV stitch when its roll is 0
    # (new keys already in place, e.g. page-aligned chunks); exact.
    skip_zero_roll_stitch: bool = False
    # Weightless per-head RMS norm (this eps) of the output-dtype rows.
    out_head_norm_eps: float | None = None
    # Zero out invalid V token slices before PV so NaNs in stale VMEM or shared
    # new-KV pages cannot propagate through 0.0 * NaN. Defaults to True for
    # SEQ_ALONG_LANE and False for HEAD_ALONG_SUBLANE.
    mask_invalid_v: bool | None = None

    def __post_init__(self):
        if self.cache_only and self.attention_scope == AttentionScope.FULL:
            object.__setattr__(self, "attention_scope", AttentionScope.CACHE_ONLY)
        elif self.attention_scope == AttentionScope.CACHE_ONLY and not self.cache_only:
            object.__setattr__(self, "cache_only", True)
        if (self.skip_pad_q or self.transposed_tri) and not self.no_max:
            raise ValueError("skip_pad_q and transposed_tri need no_max.")
        if self.transposed_kv_loop and not self.no_max:
            raise ValueError("transposed_kv_loop needs no_max.")
        if self.transposed_streams_fused and not (self.no_max and self.transposed):
            raise ValueError("transposed_streams_fused needs transposed and no_max.")
        if self.transposed_valu_exp2_every < 0:
            raise ValueError(f"Expected {self.transposed_valu_exp2_every=} >= 0.")
        if self.transposed_stream_piece not in (32, 64):
            raise ValueError(f"Expected {self.transposed_stream_piece=} in (32, 64).")
        if (
            self.kv_cache_row0 is not None
            or self.dynamic_kv_cache_row0
            or self.skip_zero_roll_stitch
        ) and self.kv_layout != KVLayout.SEQ_ALONG_LANE:
            raise ValueError(
                "kv_cache_row0, dynamic_kv_cache_row0 and skip_zero_roll_stitch"
                " need SEQ_ALONG_LANE."
            )
        if self.dynamic_kv_cache_row0 and self.kv_cache_row0 is not None:
            raise ValueError(
                "dynamic_kv_cache_row0 and static kv_cache_row0 are mutually exclusive."
            )
        if self.kv_cache_row0 is not None and (
            self.kv_cache_row0 < 0 or self.kv_cache_row0 % 2
        ):
            raise ValueError(f"Expected even {self.kv_cache_row0=} >= 0.")
        if self.mask_invalid_v is None:
            object.__setattr__(
                self,
                "mask_invalid_v",
                self.kv_layout == KVLayout.SEQ_ALONG_LANE,
            )

    @property
    def pages_per_seq(self) -> int:
        return self.num_page_indices // self.num_seqs

    @property
    def page_size_log2(self) -> int:
        return (self.page_size - 1).bit_length()

    @property
    def page_size_mask(self) -> int:
        return self.page_size - 1

    @property
    def packing_q(self) -> int:
        return utils.get_dtype_packing(self.dtype_q)

    @property
    def packing_kv(self) -> int:
        return utils.get_dtype_packing(self.dtype_kv)


class RpaCase(enum.StrEnum):
    """Represents the different cases for Ragged Paged Attention.

    - DECODE: Sequences are in decode-only mode (q_len = 1).
    - PREFILL: Sequences are in prefill-only mode (q_len > 1, static).
    - MIXED: Sequences can be a mix of prefill and decode (q_len > 1, dynamic).

    A batch lists its MIXED sequences first, then PREFILL, then DECODE, and
    ``distribution`` holds the cumulative counts in that order:
    ``[n_mixed, n_mixed + n_prefill, total]``. This is the order SGLang's
    scheduler produces (prefill chunks first, running decode rows appended
    after them), so a mixed batch needs no permutation of its rows.
    """

    DECODE = enum.auto()
    PREFILL = enum.auto()
    MIXED = enum.auto()

    @property
    def symbol(self):
        return {
            RpaCase.DECODE: "d",
            RpaCase.PREFILL: "p",
            RpaCase.MIXED: "m",
        }[self]

    def get_range(
        self, distribution: jax.Array
    ) -> tuple[jax.typing.ArrayLike, jax.typing.ArrayLike]:
        assert distribution.shape == (3,)
        match self:
            case RpaCase.MIXED:
                return 0, distribution[0]
            case RpaCase.PREFILL:
                return distribution[0], distribution[1]
            case RpaCase.DECODE:
                return distribution[1], distribution[2]


@dataclasses.dataclass(frozen=True, eq=True)
class RpaConfigs:
    block: BlockSizes
    model: ModelConfigs
    serve: ServingConfigs
    mode: RpaCase
    vmem_limit_bytes: int

    # Expose block sizes for ease of use.

    @property
    def bq_sz(self) -> int:
        return self.block.bq_sz

    @property
    def bq_c_sz(self) -> int:
        return self.block.bq_c_sz

    @property
    def bkv_sz(self) -> int:
        return self.block.bkv_sz

    @property
    def batch_size(self) -> int:
        return self.block.batch_size

    @property
    def n_buffer(self) -> int:
        return self.block.n_buffer

    # Define derived values.

    @property
    def max_steps_ub(self) -> int:
        """Get maximum upper bound of kernel steps based on SMEM limit."""

        fixed_bytes = 0
        fixed_bytes += self.serve.num_seqs  # kv_lens
        fixed_bytes += self.serve.num_seqs + 1  # cu_q_lens
        fixed_bytes += self.serve.num_seqs * self.serve.pages_per_seq  # page_indices
        fixed_bytes += 3  # distribution
        fixed_bytes += self.block.batch_size  # lane_lengths
        fixed_bytes += 1  # actual_steps
        if self.serve.cp_group_size is not None:
            fixed_bytes += self.serve.num_seqs + 1  # kv_lens_global, cp_rank
        if self.serve.dynamic_kv_cache_row0:
            fixed_bytes += 1  # kv_cache_row0 scalar prefetch

        word_size_bytes = 4
        fixed_bytes *= word_size_bytes

        smem_limit_bytes = (
            pltpu.get_tpu_info().smem_capacity_bytes - 32 * 1024
        ) * self.serve.smem_fraction_limit_for_schedule_generation
        available_bytes = smem_limit_bytes - fixed_bytes

        # Per step per batch item:
        # s_idx, q_idx, k_idx, is_last_k, do_writeback: 5 * 4 = 20
        # dma_q: 2 * 4 = 8
        # dma_kv_cache: bkv_p_cache * 3 * 4 = 12 * bkv_p_cache
        # dma_kv_new: bkv_p_new * self.dma_kv_new_size * 4
        bytes_per_step = (
            28 + 12 * self.bkv_p_cache + 4 * self.dma_kv_new_size * self.bkv_p_new
        )
        bytes_per_step *= self.block.batch_size
        # Add 16 bytes for the 4 total_wait fields (total_wait_kv_in, total_wait_kv_out,
        # total_wait_q_in, total_wait_o_out) which are 1D arrays (not multiplied by batch_size).
        bytes_per_step += 16

        max_steps_ub = available_bytes // bytes_per_step

        num_lanes = pltpu.get_tpu_info().num_lanes
        max_steps_ub = max(1, max_steps_ub // num_lanes) * num_lanes
        return int(max_steps_ub)

    def local_kv_cache_len(self, global_kv_cache_len, rank):
        """This call's cache length in its own KV index space. CP only.

        The cache is page-striped across the CP group, so a cache-phase call walks
        only one rank's stripe.
        """
        if (
            self.serve.cp_group_size is None
            or not self.serve.attention_scope.walks_cache_stripe
        ):
            return global_kv_cache_len
        return utils.cp_local_cache_len(
            global_kv_cache_len,
            self.serve.cp_group_size,
            rank,
            self.serve.page_size,
        )

    @property
    def bkv_p(self) -> int:
        return pl.cdiv(self.block.bkv_sz, self.serve.page_size)

    @property
    def bkv_p_cache(self) -> int:
        if self.mode == RpaCase.PREFILL:
            return 0
        return self.bkv_p

    @property
    def bkv_p_new(self) -> int:
        if self.mode == RpaCase.DECODE or self.block.bq_sz == 1:
            return 1
        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            return self.bkv_p + 1
        return self.bkv_p

    @property
    def bkv_stride(self) -> int:
        bkv_stride = pl.cdiv(self.model.num_kv_heads * 2, self.serve.packing_kv)

        if utils.has_bank_conflicts(bkv_stride):
            bkv_stride += 1
        return bkv_stride

    @property
    def aligned_q_head_dim(self) -> int:
        num_lanes = pltpu.get_tpu_info().num_lanes
        return utils.align_to(self.model.head_dim, num_lanes)

    @property
    def aligned_kv_head_dim(self) -> int:
        num_lanes = pltpu.get_tpu_info().num_lanes
        num_sublanes = pltpu.get_tpu_info().num_sublanes
        kv_packing = utils.get_dtype_packing(self.serve.dtype_kv)
        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            return utils.align_to(self.model.head_dim, num_sublanes * kv_packing)
        return utils.align_to(self.model.head_dim, num_lanes)

    @property
    def aligned_num_kv_heads_x2(self) -> int:
        packing_kv = self.serve.packing_kv
        return utils.align_to(self.model.num_kv_heads * 2, packing_kv)

    @property
    def aligned_num_q_heads_per_kv_head(self) -> int:
        packing_q = self.serve.packing_q
        return utils.align_to(self.model.num_q_heads_per_kv_head, packing_q)

    @property
    def kv_hbm_stride(self) -> int:
        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            return self.model.num_kv_heads * 2
        kv_packing = utils.get_dtype_packing(self.serve.dtype_kv)
        return utils.align_to(self.model.num_kv_heads * 2, kv_packing) // kv_packing

    @property
    def kv_cache_row_end(self) -> int:
        """One past the last kv cache row (axis 1) this call covers."""
        return (self.serve.kv_cache_row0 or 0) + self.model.num_kv_heads * 2

    @property
    def fuse_accum(self) -> bool:
        return self.mode == RpaCase.DECODE

    @property
    def kv_bytes_per_token(self) -> int:
        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            num_elements = self.model.num_kv_heads * 2 * self.aligned_kv_head_dim
        else:
            num_elements = self.aligned_num_kv_heads_x2 * self.aligned_kv_head_dim
        return num_elements * self.serve.dtype_kv.itemsize

    @property
    def q_bytes_per_token(self) -> int:
        return (
            self.model.num_kv_heads
            * self.aligned_num_q_heads_per_kv_head
            * self.aligned_q_head_dim
            * self.serve.dtype_q.itemsize
        )

    @property
    def o_bytes_per_token(self) -> int:
        return (
            self.model.num_kv_heads
            * self.aligned_num_q_heads_per_kv_head
            * self.aligned_q_head_dim
            * self.serve.dtype_out.itemsize
        )

    @property
    def q_vmem_shape(self):
        q_per_kv_packing = self.aligned_num_q_heads_per_kv_head // self.serve.packing_q
        return (
            self.block.batch_size,
            self.model.num_kv_heads,
            self.block.bq_sz,
            q_per_kv_packing,
            self.serve.packing_q,
            self.aligned_q_head_dim,
        )

    @property
    def kv_vmem_shape(self):
        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            return (
                self.block.batch_size,
                self.model.num_kv_heads * 2,
                self.aligned_kv_head_dim // self.serve.packing_kv,
                self.serve.packing_kv,
                self.block.bkv_sz + 2 * self.serve.page_size,
            )
        return (
            self.block.batch_size,
            self.block.bkv_sz,
            self.bkv_stride,
            self.serve.packing_kv,
            self.aligned_kv_head_dim,
        )

    @property
    def dma_kv_new_size(self) -> int:
        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            return 5
        return 4

    @property
    def lm_scratch_shape(self):
        num_lanes = pltpu.get_tpu_info().num_lanes
        return (
            self.model.num_kv_heads,
            self.block.bq_sz * self.aligned_num_q_heads_per_kv_head,
            num_lanes,
        )

    @property
    def lse_vmem_shape(self):
        # One f32 row of lanes per (KV head, token); lane g is aligned q head g.
        num_lanes = pltpu.get_tpu_info().num_lanes
        return (
            self.block.batch_size,
            self.model.num_kv_heads,
            self.block.bq_sz,
            1,
            num_lanes,
        )

    @property
    def lse_stage_shape(self):
        # One KV head's (token, aligned q head) rows of `lm_scratch_shape`.
        num_lanes = pltpu.get_tpu_info().num_lanes
        return (self.block.bq_sz * self.aligned_num_q_heads_per_kv_head, num_lanes)

    @property
    def acc_scratch_shape(self):
        # ones_v: the head in the low lanes, the row sum l in the lanes above it.
        width = self.acc_width if self.serve.ones_v else self.aligned_kv_head_dim
        return (
            self.model.num_kv_heads,
            self.block.bq_sz * self.aligned_num_q_heads_per_kv_head,
            width,
        )

    @property
    def acc_width(self) -> int:
        return pltpu.get_tpu_info().num_lanes

    @property
    def use_transposed(self) -> bool:
        # One sequence per tile, compute blocks of whole lane vregs, the head
        # inside half a vreg so O^T pads to one lane tile at the store.
        num_lanes = pltpu.get_tpu_info().num_lanes
        return (
            self.serve.transposed
            and self.mode != RpaCase.DECODE
            and self.batch_size == 1
            and self.bq_sz > 1
            and self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE
            and (self.bq_c_sz * self.aligned_num_q_heads_per_kv_head) % num_lanes == 0
            and self.aligned_kv_head_dim * 2 <= num_lanes
        )

    @property
    def mt_scratch_shape(self):
        return (
            self.model.num_kv_heads,
            1,
            self.block.bq_sz * self.aligned_num_q_heads_per_kv_head,
        )

    @property
    def acct_scratch_shape(self):
        # O^T rows, then one bf16 sublane tile of row sums (ones rows in V^T).
        num_sublanes = pltpu.get_tpu_info().num_sublanes
        return (
            self.model.num_kv_heads,
            self.aligned_kv_head_dim + 2 * num_sublanes,
            self.block.bq_sz * self.aligned_num_q_heads_per_kv_head,
        )

    @property
    def tok_scratch_shape(self):
        # one TOK_TOKENS-token slice of one KV head's transposed output
        return (
            TOK_TOKENS * self.aligned_num_q_heads_per_kv_head,
            self.aligned_kv_head_dim,
        )

    @property
    def qt_scratch_shape(self):
        # Q^T as fp8 hi and lo terms stacked along the contraction.
        return (
            self.model.num_kv_heads,
            2 * self.aligned_kv_head_dim,
            self.block.bq_sz * self.aligned_num_q_heads_per_kv_head,
        )

    @property
    def use_vt_scratch(self) -> bool:
        """Stage bf16 V^T [acc_rows, bkv] in VMEM when bkv > 1536 on no_max tiles.

        Above 1536 keys (e.g. bkv=2048 -> 320 KiB, bkv=4096 -> 640 KiB for head_dim=64),
        V^T exceeds the VPU register file and is staged once per KV head in VMEM so each
        key sub-chunk slices directly without repeated fp8->bf16 casts or VREG spills.
        """
        return self.use_transposed and self.serve.no_max and self.bkv_sz > 1536

    @property
    def vt_scratch_shape(self) -> tuple[int, int]:
        num_sublanes = pltpu.get_tpu_info().num_sublanes
        return (
            self.aligned_kv_head_dim + 2 * num_sublanes,
            self.block.bkv_sz,
        )

    @property
    def max_schedule_size_multiplier(self) -> int:
        """HBM schedule length, in SMEM schedules of ``max_steps_ub`` steps."""
        # The schedule kernel writes a whole SMEM schedule to HBM each time it
        # fills and once more at the end, with no bounds check.
        return max(
            self.serve.max_schedule_size_multiplier,
            self.max_schedule_steps // self.max_steps_ub + 1,
        )

    @property
    def max_schedule_steps(self) -> int:
        """Most schedule steps an input of these static shapes can produce."""
        kv_len = self.serve.pages_per_seq * self.serve.page_size
        if self.serve.attention_scope.skips_cached_keys:
            # Only the k blocks holding new tokens, a span that may start mid-block.
            # Under CP its positions are global, past this rank's stripe table.
            kv_len = self.serve.total_q_tokens + self.bkv_sz - 1
        elif (
            self.serve.skip_kv_write
            and self.serve.attention_scope == AttentionScope.FULL
        ):
            # New keys that are not written come from k/v, after the cached ones.
            kv_len += self.serve.total_q_tokens
        # Each q block visits a k block at most once.
        num_k = pl.cdiv(kv_len, self.bkv_sz)
        if self.mode == RpaCase.DECODE:
            # A decode sequence carries at most decode_query_size queries.
            num_q = self.serve.num_seqs * pl.cdiv(
                self.serve.decode_query_size, self.bq_sz
            )
        else:
            # Every sequence ends in at most one partial q block.
            num_q = pl.cdiv(self.serve.total_q_tokens, self.bq_sz) + self.serve.num_seqs
        return pl.cdiv(num_q * num_k, self.batch_size)

    def validate_inputs(
        self,
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        kv_cache: jax.Array,
        kv_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        cp_rank: jax.Array | None = None,
        kv_lens_global: jax.Array | None = None,
        kv_cache_row0: jax.Array | None = None,
    ):
        """Validate inputs to the RPA kernel statically."""

        if not q.ndim == k.ndim == v.ndim == 3:
            raise ValueError(
                f"Expected 3D array for {q.shape=}, {k.shape=}, {v.shape=}"
            )
        if k.shape != v.shape:
            raise ValueError(f"Expected {k.shape=} to be equal to {v.shape=}")
        if not (q.shape[0] == k.shape[0] == v.shape[0]):
            raise ValueError(
                "Expected number of sequences in Q, K, and V to be the same, but got"
                f" {q.shape[0]=}, {k.shape[0]=}, and {v.shape[0]=}"
            )
        if not (q.shape[2] == k.shape[2] == v.shape[2]):
            raise ValueError(
                "Expected number of head dimensions in Q, K, and V to be the same,"
                f" but got {q.shape[2]=}, {k.shape[2]=}, and {v.shape[2]=}"
            )

        if self.serve.kv_layout == KVLayout.SEQ_ALONG_LANE:
            if self.serve.page_size % 128 != 0:
                raise ValueError(
                    "Expected page_size to be a multiple of 128 for SEQ_ALONG_LANE"
                    f" tile alignment, but got {self.serve.page_size=}"
                )
            kv_rows = self.model.num_kv_heads * 2
            if self.serve.kv_cache_row0 is not None:
                if kv_cache.ndim != 5 or kv_cache.shape[1] < self.kv_cache_row_end:
                    raise ValueError(
                        f"Expected {kv_cache.shape=} to hold kv cache rows"
                        f" [{self.serve.kv_cache_row0}, {self.kv_cache_row_end})."
                    )
                kv_rows = kv_cache.shape[1]
            elif self.serve.dynamic_kv_cache_row0:
                if kv_cache.ndim != 5 or kv_cache.shape[1] < kv_rows:
                    raise ValueError(
                        f"Expected {kv_cache.shape=} to hold at least {kv_rows}"
                        " kv cache rows for dynamic_kv_cache_row0."
                    )
                kv_rows = kv_cache.shape[1]
            expected_kv_cache_shape = (
                kv_cache.shape[0],
                kv_rows,
                self.aligned_kv_head_dim // self.serve.packing_kv,
                self.serve.packing_kv,
                self.serve.page_size,
            )
        else:
            expected_kv_cache_shape = (
                kv_cache.shape[0],
                self.serve.page_size,
                self.aligned_num_kv_heads_x2 // self.serve.packing_kv,
                self.serve.packing_kv,
                self.aligned_kv_head_dim,
            )

        if kv_cache.shape != expected_kv_cache_shape:
            raise ValueError(
                f"Expected {kv_cache.shape=} to be equal to {expected_kv_cache_shape=}"
            )

        # Integer kv quantization is currently not supported.
        if not jnp.issubdtype(kv_cache.dtype, jnp.floating):
            raise ValueError(f"Expected {kv_cache.dtype=} to be a floating point.")
        if not (kv_cache.dtype == k.dtype == v.dtype):
            raise ValueError(
                "Expected KV cache dtype and K/V dtype to be the same, but got"
                f" {kv_cache.dtype=}, {k.dtype=}, and {v.dtype=}"
            )

        if not (
            jnp.int32
            == kv_lens.dtype
            == page_indices.dtype
            == cu_q_lens.dtype
            == distribution.dtype
        ):
            raise ValueError(
                f"Expected int32 dtype for {kv_lens.dtype=}, {page_indices.dtype=},"
                f" {cu_q_lens.dtype=}, {distribution.dtype=}"
            )

        if not (kv_lens.ndim == page_indices.ndim == cu_q_lens.ndim == 1):
            raise ValueError(
                f"Expected 1D array for {kv_lens.shape=}, {page_indices.shape=},"
                f" {cu_q_lens.shape=}"
            )

        max_num_seqs = kv_lens.shape[0]
        num_page_indices = page_indices.shape[0]
        if num_page_indices % max_num_seqs != 0:
            raise ValueError(
                f"Expected {num_page_indices=} to be divisible by {max_num_seqs=}."
            )
        if cu_q_lens.shape != (max_num_seqs + 1,):
            raise ValueError(
                f"Expected {cu_q_lens.shape=} to be ({max_num_seqs + 1},)."
            )
        if distribution.shape != (3,):
            raise ValueError(f"Expected {distribution.shape=} to be (3,).")
        if self.bkv_p_cache and self.block.bkv_sz % self.serve.page_size:
            # Block k's cached pages start at k * cdiv(bkv_sz, page_size).
            raise ValueError(
                f"Expected {self.block.bkv_sz=} to be a multiple of"
                f" {self.serve.page_size=} when the kernel reads cached pages."
            )

        if self.serve.no_max and (
            self.model.has_attention_sink or self.serve.return_lse
        ):
            # The sink term and the LSE read the running max.
            raise ValueError("no_max excludes attention_sink and return_lse.")

        num_lanes = pltpu.get_tpu_info().num_lanes
        if self.serve.return_lse and self.aligned_num_q_heads_per_kv_head > num_lanes:
            raise ValueError(
                f"return_lse packs {self.aligned_num_q_heads_per_kv_head=} q heads"
                f" into {num_lanes} lanes."
            )
        if self.serve.cp_group_size is not None:
            if self.serve.cp_group_size < 1:
                raise ValueError(f"Expected {self.serve.cp_group_size=} >= 1.")
            if self.serve.attention_scope == AttentionScope.FULL:
                raise ValueError(
                    "Context Parallel does not support AttentionScope.FULL"
                    " where cache is sharded."
                )
            if cp_rank is None or kv_lens_global is None:
                raise ValueError("cp_group_size requires cp_rank and kv_lens_global.")
            if cp_rank.shape != (1,) or cp_rank.dtype != jnp.int32:
                raise ValueError(f"Expected int32 {cp_rank.shape=} to be (1,).")
            if kv_lens_global.shape != kv_lens.shape or (
                kv_lens_global.dtype != jnp.int32
            ):
                raise ValueError(
                    f"Expected int32 {kv_lens_global.shape=} to be {kv_lens.shape}."
                )
        elif self.serve.attention_scope == AttentionScope.STRIPED:
            raise ValueError("AttentionScope.STRIPED requires cp_group_size.")
        elif cp_rank is not None or kv_lens_global is not None:
            raise ValueError("cp_rank and kv_lens_global require cp_group_size.")

        if self.serve.dynamic_kv_cache_row0:
            if kv_cache_row0 is None:
                raise ValueError("dynamic_kv_cache_row0 requires kv_cache_row0.")
            if kv_cache_row0.shape != (1,) or kv_cache_row0.dtype != jnp.int32:
                raise ValueError(f"Expected int32 {kv_cache_row0.shape=} to be (1,).")
        elif kv_cache_row0 is not None:
            raise ValueError("kv_cache_row0 requires dynamic_kv_cache_row0=True.")

        if self.serve.transposed_streams_fused:
            if not self.use_transposed:
                raise ValueError(
                    "transposed_streams_fused requires use_transposed=True."
                )
            if self.bkv_sz < 512 or self.bkv_sz % 512 != 0:
                raise ValueError(
                    "transposed_streams_fused requires bkv_sz >= 512 and a multiple"
                    f" of 512, got {self.bkv_sz=}."
                )
            lanes = self.bq_c_sz * self.aligned_num_q_heads_per_kv_head
            if lanes != 256:
                raise ValueError(
                    "transposed_streams_fused requires 256 query lanes per compute"
                    f" block (bq_c_sz * aligned_num_q_heads_per_kv_head), got {lanes=}."
                )
            if 2 * self.aligned_kv_head_dim > 256:
                raise ValueError(
                    "transposed_streams_fused requires 2 * aligned_kv_head_dim <= 256,"
                    f" got {2 * self.aligned_kv_head_dim=}."
                )

        if self.serve.attention_scope == AttentionScope.STRIPED:
            if self.serve.decode_query_size != 1:
                raise ValueError(
                    "AttentionScope.STRIPED requires decode_query_size == 1, got"
                    f" {self.serve.decode_query_size=}; use the CACHE_ONLY +"
                    " NEW_TOKENS_ONLY pair for multi-token decode."
                )
