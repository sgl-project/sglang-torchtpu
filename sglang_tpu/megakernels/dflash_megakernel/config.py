# SPDX-License-Identifier: Apache-2.0
"""Configuration and VMEM budget for the DFlash2 5-layer draft megakernel (K2)."""

from __future__ import annotations

import msgspec

from sglang_tpu.megakernels.muse_megakernel.common.consts import LANE

# Barrier semaphore IDs for Phase 1 DFlash2 kernels; distinct from all co-resident
# kernels (fused-RS MoE=0, host_split_gemv=2, a2a/rpa_pcp=3, k3_mk=4, oneshot_ag=5,
# muse_mk=6, twoshot_ar=7, prefill/k3_draft=9..10, sp=11..12, sptp=15/17, K3 head=18).
DFLASH_KV_WRITER_COLLECTIVE_ID = 19
DFLASH_DRAFT_COLLECTIVE_ID = 20

# Hardware VMEM capacity per TPUv7x TensorCore: 64 MiB.
TPU_V7X_VMEM_CAPACITY_BYTES = 64 * 1024 * 1024
# Reserve 8 MiB (1/8 of capacity) for compiler temporaries so declared scratch
# stays <= 56 MiB with zero VMEM/HBM spills.
VMEM_COMPILER_HEADROOM_BYTES = 8 * 1024 * 1024
DEFAULT_VMEM_LIMIT_BYTES = 58 * 1024 * 1024

# Uniform weight-ring slot geometry: [2048, 512] u32 = [8192, 512] fp8 = 4.0 MiB/slot.
# Matches [8192, 2048] conv (4 tiles), [8192, 1280] qkv (2x512 + 1x256), [8192, 7168]
# gate_up (14 tiles, interleaved gate/up), [3584, 8192] down (16 tiles), [1024, 8192]
# o_proj (16 tiles), and hands directly (zero reshape) to K3 fp8_head_topk_body.
DFLASH_RING_SLOT_K_U32 = 2048
DFLASH_RING_SLOT_N = 512
DFLASH_RING_SLOT_BYTES = DFLASH_RING_SLOT_K_U32 * DFLASH_RING_SLOT_N * 4

# Row layout of the per-layer f32 smalls slab [n_layers, DFLASH_SMALL_ROWS, hidden].
# 24 rows = 3 sublane tiles (8 rows/tile) -> 768 KiB/layer, 1.50 MiB double-buffered.
DFLASH_SMALL: dict[str, int] = {
    "input_norm_w": 0,
    "post_attn_norm_w": 1,
    "q_norm_w": 2,
    "k_norm_w": 3,
    "aconv_base_in_t0": 4,
    "aconv_base_in_t1": 5,
    "aconv_base_out_t0": 6,
    "aconv_base_out_t1": 7,
    "mconv_base_in_t0": 8,
    "mconv_base_in_t1": 9,
    "mconv_base_out_t0": 10,
    "mconv_base_out_t1": 11,
    "aconv_s": 12,
    "qkv_s": 13,
    "o_s": 14,
    "mconv_s": 15,
    "gate_up_s": 16,
    "down_s": 17,
}
DFLASH_SMALL_ROWS = 24

# MXU 0/1 group-to-channel expansion tile: 128 groups * 16 channels/group = 2048 cols.
CONV_EXPAND_GROUPS = 128
CONV_EXPAND_COLS = 2048

# Muse Spark Open DFlash2 model defaults (TP8 on 4-chip TPUv7x 2x2x1).
MUSE_DFLASH_OUTPUT_MULTIPLIER = 0.1767766952966369
MUSE_DFLASH_FINAL_LOGIT_SOFTCAPPING = 20.0
MUSE_DFLASH_VOCAB_SIZE = 202048
MUSE_DFLASH_V_LOCAL = 25256
MUSE_DFLASH_V_PAD = 25600


def pad_rows_to_sublane(num_rows: int) -> int:
    """Round a row count up to the smallest positive multiple of 8 (TPU sublane tile)."""
    if num_rows <= 0:
        raise ValueError(f"num_rows must be positive, got {num_rows}")
    return -(-num_rows // 8) * 8


class DFlashMKConfig(msgspec.Struct, frozen=True):
    """Static compile-time configuration for one DFlash2 draft megakernel variant.

    Args:
      tp: Tensor-parallel world size (8 for Muse Spark TPUv7x; 1 allowed for CPU tests).
      n_layers: Number of draft transformer layers (5 for Muse Spark DFlash2).
      hidden: Model hidden width in elements (8192).
      q_heads: Local query heads per TP rank (8 at TP8 for 64 total).
      kv_heads: Local KV heads per TP rank (1 at TP8 for 8 total).
      head_dim: Attention head dimension in elements (128).
      inter_local: Local MLP intermediate width per TP rank (3584 at TP8 for 28672 total).
      block_size: Tokens per DFlash block (4 or 8; 1 anchor + block_size - 1 draft tokens).
      conv_taps: Temporal taps in DFlashGroupedConv (2).
      conv_groups: Number of channel groups in DFlashGroupedConv (512).
      conv_group_size: Channels per conv group (16; conv_groups * conv_group_size == hidden).
      vocab_size: Full target vocabulary size (202048).
      v_local: Org-vocab rows owned by each TP rank (25256).
      v_pad: Padded lm_head columns per TP rank, multiple of 512 (25600).
      top_k: Global candidate top-k width per draft slot (16).
      page_size: Tokens per draft KV page (256).
      sliding_window: Sliding attention window length in tokens (2048).
      max_pages_per_req: Static page-table stride per request in pages (10).
      kv_dtype: Draft KV cache element type ("fp8_e4m3" or "bfloat16").
      rms_eps: RMSNorm epsilon (1e-5 for Muse Spark DFlash2).
      output_multiplier: Post-topk unary logit multiplier (0.1767766952966369).
      final_logit_softcapping: Post-topk tanh softcap (20.0), or None to disable.
      n_req: Number of requests b in this bucket (1..64 // block_size).
      rows: Padded total block rows R = ceil(n_req * block_size / 8) * 8.
      row_tile: Inner compute row tile RT for R > 32 (0 = untiled when R <= 32).
      conv_slice: Column-slice replicated kernel_projection across TP8 + all-gather.
      emb_is_partial: Run initial in-kernel all-reduce on partial block embeddings.
      ring_slots: Number of 4.0 MiB slots in the unified HBM->VMEM weight ring.
      stream_depth: Weight tiles prefetched ahead in the ring (<= ring_slots - 1).
      kv_chunk_pages: Pages fetched per double-buffered SWA KV chunk (4 = 1024 tokens).
      head_num_prefetch: Parallel DMAs used by the K3 fp8_head_topk_body tail.
      pair_ag: Enable 2-step chip-pair all-gather in Coll on 2x2x1 TP8.
      use_gather_few: Use single-round gather_few collective when rows <= 8.
      collective_id: Unique Pallas barrier semaphore ID for this kernel.
      vmem_limit_bytes: Pallas compiler VMEM limit in bytes.
    """

    tp: int = 8
    n_layers: int = 5
    hidden: int = 8192
    q_heads: int = 8
    kv_heads: int = 1
    head_dim: int = 128
    inter_local: int = 3584
    block_size: int = 4
    conv_taps: int = 2
    conv_groups: int = 512
    conv_group_size: int = 16
    vocab_size: int = MUSE_DFLASH_VOCAB_SIZE
    v_local: int = MUSE_DFLASH_V_LOCAL
    v_pad: int = MUSE_DFLASH_V_PAD
    top_k: int = 16
    page_size: int = 256
    sliding_window: int = 2048
    max_pages_per_req: int = 10
    kv_dtype: str = "fp8_e4m3"
    rms_eps: float = 1e-5
    output_multiplier: float = MUSE_DFLASH_OUTPUT_MULTIPLIER
    final_logit_softcapping: float | None = MUSE_DFLASH_FINAL_LOGIT_SOFTCAPPING
    n_req: int = 1
    rows: int = 8
    row_tile: int = 0
    conv_slice: bool = False
    emb_is_partial: bool = True
    ring_slots: int = 6
    stream_depth: int = 4
    kv_chunk_pages: int = 4
    head_num_prefetch: int = 4
    pair_ag: int = 1
    use_gather_few: bool = False
    collective_id: int = DFLASH_DRAFT_COLLECTIVE_ID
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES

    @property
    def gamma(self) -> int:
        return self.block_size - 1

    @property
    def draft_rows(self) -> int:
        return self.n_req * self.gamma

    @property
    def draft_rows_pad(self) -> int:
        return pad_rows_to_sublane(self.draft_rows)

    @property
    def hidden_local(self) -> int:
        return self.hidden // self.tp

    @property
    def q_dim(self) -> int:
        return self.q_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def qkv_dim(self) -> int:
        return self.q_dim + 2 * self.kv_dim

    @property
    def gate_up_dim(self) -> int:
        return 2 * self.inter_local

    @property
    def conv_proj_out(self) -> int:
        return 2 * self.conv_taps * self.conv_groups

    @property
    def conv_proj_local(self) -> int:
        return self.conv_proj_out // self.tp if self.conv_slice else self.conv_proj_out

    @property
    def kv_packing(self) -> int:
        return 4 if self.kv_dtype == "fp8_e4m3" else 2

    @property
    def kv_heads_packed(self) -> int:
        return -(-(2 * self.kv_heads) // self.kv_packing)

    @property
    def effective_row_tile(self) -> int:
        if self.row_tile > 0:
            return self.row_tile
        return min(self.rows, 32)

    @property
    def few_rows_mode(self) -> bool:
        return self.tp > 1 and self.use_gather_few and self.rows <= 8

    @classmethod
    def for_muse_spark(
        cls,
        *,
        b: int,
        block_size: int = 4,
        conv_slice: bool = False,
        tp: int = 8,
        emb_is_partial: bool = True,
        kv_dtype: str = "fp8_e4m3",
        ring_slots: int | None = None,
        stream_depth: int | None = None,
        head_num_prefetch: int = 4,
    ) -> DFlashMKConfig:
        """Build a validated Muse Spark DFlash2 config for batch size b.

        Args:
          b: Number of active requests (1..64 // block_size; rows = ceil(block_size * b / 8) * 8).
          block_size: Tokens per DFlash block (4 or 8).
          conv_slice: Column-slice replicated kernel_projection across TP8.
          tp: Tensor-parallel world size (default 8).
          emb_is_partial: Whether input embeddings require an initial all-reduce.
          kv_dtype: Draft KV cache dtype ("fp8_e4m3" or "bfloat16").
          ring_slots: Optional override for 4 MiB weight-ring slot count.
          stream_depth: Optional override for weight-ring prefetch depth.
          head_num_prefetch: Parallel DMAs for the K3 lm_head tail.
        """
        rows = pad_rows_to_sublane(b * block_size)
        # Keep VALU conv/norm row tiles <= 16 so VREG pressure stays well under 64 even at R=32..64.
        # Matvec dots run all R rows in a single pass over w_slot (split along N=256) to avoid weight reloads.
        row_tile = 0 if rows <= 16 else (16 if rows % 16 == 0 else 8)
        # Calibrated from Stage 0 arm 104 (4 parallel DMAs = 3.18 TB/s, eta=0.86) and
        # arm 110 (RS+AG beats gather_few 1.65x even at R=4..8). 6 ring slots = 24 MiB,
        # leaving >24 MiB compiler headroom on 64 MiB TPUv7x VMEM for 0 spills.
        default_slots = 6
        slots = default_slots if ring_slots is None else ring_slots
        depth = min(slots - 1, 4) if stream_depth is None else stream_depth
        return cls(
            tp=tp,
            block_size=block_size,
            n_req=b,
            rows=rows,
            row_tile=row_tile,
            conv_slice=conv_slice,
            emb_is_partial=emb_is_partial,
            kv_dtype=kv_dtype,
            ring_slots=slots,
            stream_depth=depth,
            head_num_prefetch=head_num_prefetch,
            use_gather_few=False,
        ).validate()

    def validate(self) -> DFlashMKConfig:
        """Validate geometry, alignment, and VMEM headroom; raise on unsupported configs."""
        if self.tp not in (1, 8):
            raise ValueError(f"DFlashMKConfig supports tp in (1, 8), got tp={self.tp}")
        if self.block_size not in (4, 8):
            raise ValueError(
                f"DFlashMKConfig requires block_size in (4, 8) (Muse Spark DFlash2), got {self.block_size}"
            )
        max_req = 64 // self.block_size
        if self.n_req < 1 or self.n_req > max_req:
            raise ValueError(
                f"n_req must be in 1..{max_req} for block_size={self.block_size}, got {self.n_req}"
            )
        if self.rows < self.n_req * self.block_size or self.rows % 8 != 0:
            raise ValueError(
                f"rows={self.rows} must be a multiple of 8 and >= {self.n_req * self.block_size}"
            )
        if self.row_tile > 0 and (
            self.row_tile % 8 != 0 or self.rows % self.row_tile != 0
        ):
            raise ValueError(
                f"row_tile={self.row_tile} must be a multiple of 8 dividing rows={self.rows}"
            )
        if self.effective_row_tile % self.block_size != 0:
            raise ValueError(
                f"effective_row_tile={self.effective_row_tile} must be divisible by "
                f"block_size={self.block_size}"
            )
        if self.hidden % (self.tp * LANE) != 0:
            raise ValueError(
                f"hidden={self.hidden} must be divisible by tp * {LANE} ({self.tp * LANE})"
            )
        if self.head_dim != LANE:
            raise ValueError(f"head_dim must be {LANE}, got {self.head_dim}")
        if self.kv_heads != 1:
            raise ValueError(
                f"DFlashMKConfig expects 1 local kv_head per rank (8 total / TP8), got {self.kv_heads}"
            )
        if self.conv_taps != 2:
            raise ValueError(f"conv_taps must be 2, got {self.conv_taps}")
        if self.conv_groups * self.conv_group_size != self.hidden:
            raise ValueError(
                f"conv_groups ({self.conv_groups}) * conv_group_size ({self.conv_group_size}) "
                f"!= hidden ({self.hidden})"
            )
        if max(self.qkv_dim, self.gate_up_dim, self.conv_proj_out) > self.hidden:
            raise ValueError(
                f"Per-layer scale widths (qkv={self.qkv_dim}, gate_up={self.gate_up_dim}, "
                f"conv={self.conv_proj_out}) must fit within smalls width hidden={self.hidden}"
            )
        if self.conv_slice and self.conv_proj_out % (self.tp * LANE) != 0:
            raise ValueError(
                f"conv_slice requires conv_proj_out={self.conv_proj_out} divisible by tp * {LANE}"
            )
        if self.kv_dtype not in ("fp8_e4m3", "bfloat16"):
            raise ValueError(f"Unsupported kv_dtype={self.kv_dtype!r}")
        if self.stream_depth < 1 or self.stream_depth >= self.ring_slots:
            raise ValueError(
                f"stream_depth={self.stream_depth} must be in [1, ring_slots - 1] "
                f"(ring_slots={self.ring_slots})"
            )
        if self.v_pad % 512 != 0 or self.v_local > self.v_pad:
            raise ValueError(
                f"v_pad={self.v_pad} must be a multiple of 512 and >= v_local={self.v_local}"
            )
        budget = dflash_vmem_budget_bytes(self)
        max_declared = TPU_V7X_VMEM_CAPACITY_BYTES - VMEM_COMPILER_HEADROOM_BYTES
        if budget > max_declared:
            raise ValueError(
                f"Declared VMEM {budget / (1024 * 1024):.2f} MiB exceeds "
                f"{max_declared / (1024 * 1024):.2f} MiB budget "
                f"(64 MiB capacity minus 8 MiB compiler headroom)"
            )
        return self


def dflash_vmem_budget_bytes(cfg: DFlashMKConfig) -> int:
    """Compute exact declared VMEM bytes for K2 + fused K3 head/top-k tail.

    Args:
      cfg: Validated or candidate DFlashMKConfig.

    Returns:
      Total declared VMEM bytes across weight ring, activation staging,
      SWA KV chunk ring, collective pads, and K3 top-k tail scratch.
    """
    r = cfg.rows
    h = cfg.hidden
    hl = cfg.hidden_local
    m_pad = cfg.draft_rows_pad
    tp = cfg.tp

    # 1. Unified weight prefetch ring (reused by K3 head tail as [slots, 2048, 512] u32).
    ring_bytes = cfg.ring_slots * DFLASH_RING_SLOT_BYTES
    # 2. Double-buffered per-layer smalls slab + final_norm [8, H] f32 + head_s [8, v_pad] f32.
    smalls_bytes = 2 * DFLASH_SMALL_ROWS * h * 4
    final_norm_bytes = 8 * h * 4
    head_scale_bytes = 8 * cfg.v_pad * 4
    # 3. Activations & intermediates in VMEM (zero HBM spill even at R = 64).
    residual_bytes = r * h * 4
    lhs_bytes = r * h * 2
    conv_expand_bytes = CONV_EXPAND_GROUPS * CONV_EXPAND_COLS * 2
    # Both side-0 (prepare) and side-1 (finish) conv deltas [R, 1024] f32.
    conv_delta_bytes = 2 * r * (cfg.conv_proj_out // 2) * 4
    q_attn_bytes = 2 * r * cfg.q_dim * 4
    kv_own_bytes = 2 * r * cfg.kv_dim * 4
    rope_bytes = 2 * r * cfg.head_dim * 4
    act_bytes = r * cfg.inter_local * 2
    # Single 512-col f32 staging buffer so gate->up SiLU*mul stays f32-exact with 0 carried VREGs.
    gate_tmp_bytes = r * DFLASH_RING_SLOT_N * 4
    draft_h_bytes = m_pad * h * 2
    # 4. Double-buffered SWA KV chunk ring (2 slots x kv_chunk_pages pages).
    kv_elem_bytes = 1 if cfg.kv_dtype == "fp8_e4m3" else 2
    kv_ring_bytes = (
        2
        * cfg.kv_chunk_pages
        * cfg.page_size
        * cfg.kv_heads_packed
        * cfg.kv_packing
        * cfg.head_dim
        * kv_elem_bytes
    )
    # 5. Collective send buffers and peer receive pads.
    if tp == 1:
        coll_bytes = 0
    elif cfg.few_rows_mode:
        # gather_few pads for o_proj and down_proj (separate kinds to avoid semaphore reuse).
        coll_bytes = (r * (h // 2) * 4) + 2 * (tp * r * (h // 2) * 4)
    else:
        # RS + AG buffers (o_rs, o_ag, d_rs, d_ag) + xpack + ag_send.
        xpack_bytes = r * (h // 2) * 4
        ag_send_bytes = r * (hl // 2) * 4
        pad_bytes = 4 * (tp * r * (hl // 2) * 4)
        coll_bytes = xpack_bytes + ag_send_bytes + pad_bytes
    if tp > 1 and cfg.conv_slice:
        # Two conv all-gather kinds (aconv_ag, mconv_ag): [tp, R, conv_proj_local // 2] u32.
        conv_w_u32 = cfg.conv_proj_local // 2
        coll_bytes += (r * conv_w_u32 * 4) + 2 * (tp * r * conv_w_u32 * 4)
    # 6. K3 streaming top-k tail scratch (top_v, top_i, ag_send, coll_pad [tp, m_pad, 128]).
    head_topk_bytes = (
        2 * m_pad * LANE * 4
        + m_pad * LANE * 4
        + (tp * m_pad * LANE * 4 if tp > 1 else 0)
    )
    return (
        ring_bytes
        + smalls_bytes
        + final_norm_bytes
        + head_scale_bytes
        + residual_bytes
        + lhs_bytes
        + conv_expand_bytes
        + conv_delta_bytes
        + q_attn_bytes
        + kv_own_bytes
        + rope_bytes
        + act_bytes
        + gate_tmp_bytes
        + draft_h_bytes
        + kv_ring_bytes
        + coll_bytes
        + head_topk_bytes
    )
