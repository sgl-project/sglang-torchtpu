# SPDX-License-Identifier: Apache-2.0
"""Configuration, tile planning, and VMEM scratch accounting for the DFlash2 megakernel."""

from __future__ import annotations

import dataclasses
import math

# TPU7x physical lane and sublane dimensions.
TPU_SUBLANES = 8
TPU_LANES = 128

# Target LM head vocab tile width (1024 columns = 8 lane-widths per streamed chunk).
LM_TILE_COLS = 1024

# Unified 4-slot weight ring geometry: 4 slots x [2048, 1024] uint32 = 32 MiB VMEM.
# Each slot holds one 8 MiB weight slab (e.g., [8192, 1024] fp8 or [4096, 1024] bf16).
WEIGHT_RING_SLOTS = 4
WEIGHT_RING_ROWS_U32 = 2048
WEIGHT_RING_COLS_U32 = 1024

# NVFP4 quantization block size along K and nibble packing factor (8 fp4 per uint32).
NVFP4_QBLOCK = 256
NVFP4_PACK = 8

# MLP gate/up chunk width per rank: 512 gate + 512 up = 1024 columns per streamed slab.
WGU_HALF_COLS = 512

# Target candidate support width for lossless top-k candidate acceptance (matches spec_ops).
TARGET_CANDIDATES = 64

# Maximum total token rows per group inside the multi-batch kernel so VMEM scratch
# stays below ~44 MiB (leaving >12 MiB headroom for compiler temporaries under 56 MiB).
MAX_GROUP_ROWS = 64

# Compiler VMEM limit passed to pltpu.CompilerParams (56 MiB, leaving ~8 MiB headroom
# under TPU7x's 64 MiB scoped VMEM ceiling for LLO spill/temporary allocations).
KERNEL_VMEM_LIMIT_BYTES = 56 * 2**20

# Declared scratch budget cap used by config validation (48 MiB, leaving 8 MiB
# headroom under KERNEL_VMEM_LIMIT_BYTES for compiler temporaries).
DECLARED_SCRATCH_BUDGET_BYTES = 48 * 2**20

# Simulation modes matching TpuSpecWorker's SGLANG_SIMULATE_ACC_TOKEN_MODE.
SIMULATE_OFF = 0
SIMULATE_FIXED = 1
SIMULATE_REAL_DRAFT = 2

# Scale table stride per draft layer in sc_fp8 [SC_ROWS, HL] float32:
#   +0: wkp[l, 0] (attn conv), +1: wkp[l, 1] (mlp conv), +2: wq[l], +3: wkv[l],
#   +4..+11: wo[l] (8 peers in diagonal-first order),
#   +12..+12+n_wgu-1: wgu[l, 0..n_wgu-1],
#   +12+n_wgu..+19+n_wgu: wd[l] (8 peers in diagonal-first order).
SC_HEADER_ROWS = 8


def sc_layer_stride(n_wgu: int, tp: int = 8) -> int:
    """Rows reserved per draft layer in the FP8 channelwise scale table."""
    return 4 + tp + n_wgu + tp


def sc_total_rows(n_layers: int, n_wgu: int, tp: int = 8) -> int:
    """Total rows in sc_fp8, rounded up to a multiple of TPU_SUBLANES (8)."""
    raw = SC_HEADER_ROWS + n_layers * sc_layer_stride(n_wgu, tp)
    return _round_up(raw, TPU_SUBLANES)


def sc_layer_row(layer: int, offset: int, n_wgu: int, tp: int = 8) -> int:
    """Row index of a layer's scale vector inside sc_fp8."""
    return SC_HEADER_ROWS + layer * sc_layer_stride(n_wgu, tp) + offset


def _round_up(n: int, m: int) -> int:
    return ((n + m - 1) // m) * m


def batch_tile_plan(bs: int, q: int) -> tuple[int, int, int]:
    """Choose ``(n_groups, b_tile, r_chunk)`` for batch size ``bs`` and block width ``q``.

    At ``bs == 1``, returns ``(1, 1, 8)`` for the single-request fast path.
    For ``bs > 1``, picks the largest request tile ``b_tile`` whose token rows
    fit within ``MAX_GROUP_ROWS`` (64) and align to 8 rows when ``n_groups > 1``
    so every HBM slice into ``target_hid`` / ``aux`` begins on an 8-row sublane boundary.

    Args:
      bs: Padded batch size (number of requests in the bucket).
      q: Verify/draft block width per request (``gamma + 1``, in ``[2, 8]``).

    Returns:
      Tuple ``(n_groups, b_tile, r_chunk)`` where ``n_groups * b_tile >= bs``,
      ``r_chunk = round_up(b_tile * q, 8) <= MAX_GROUP_ROWS``, and when
      ``n_groups > 1`` we guarantee ``(b_tile * q) % 8 == 0`` (no inter-group
      row padding gap).
    """
    if bs < 1:
        raise ValueError(f"bs must be >= 1, got {bs}")
    if not (2 <= q <= TPU_SUBLANES):
        raise ValueError(f"q must be in [2, {TPU_SUBLANES}], got {q}")
    if bs == 1:
        return 1, 1, TPU_SUBLANES

    max_b = MAX_GROUP_ROWS // q
    if bs <= max_b:
        return 1, bs, _round_up(bs * q, TPU_SUBLANES)

    # Multi-group path: require (b_tile * q) % 8 == 0 so group g starts at
    # exact row g * b_tile * q (multiple of 8) with zero gaps in HBM.
    step = TPU_SUBLANES // math.gcd(TPU_SUBLANES, q)
    b_tile = (max_b // step) * step
    if b_tile < 1:
        raise ValueError(f"Cannot tile q={q} within MAX_GROUP_ROWS={MAX_GROUP_ROWS}")
    n_groups = (bs + b_tile - 1) // b_tile
    r_chunk = b_tile * q
    return n_groups, b_tile, r_chunk


@dataclasses.dataclass(frozen=True)
class DFlash2MKConfig:
    """Static compile-time configuration for one compiled DFlash2 megakernel program."""

    # Model geometry
    n_layers: int = 5
    hidden: int = 8192
    inter: int = 28672
    q_heads: int = 8  # local query heads per TP rank
    kv_heads: int = 1  # local KV heads per TP rank
    head_dim: int = 128
    n_caps: int = 5  # number of captured target layers projected by fc
    window: int = 2048  # SWA ring window (power of 2)
    vocab_size: int = 202048  # full original vocabulary size
    vocab_pad: int = 25600  # per-rank LM head column width padded to multiple of 1024
    embed_rows: int = 25256  # per-rank embed_tokens rows (multiple of 8)
    max_position: int = 131072  # RoPE table length
    mask_token_id: int = 200002
    conv_taps: int = 2
    conv_group_size: int = 16
    sel_rank: int = 256
    sel_topk: int = 16
    target_candidates: int = TARGET_CANDIDATES
    is_causal: bool = True
    rms_eps: float = 1e-5
    embed_norm_eps: float = 0.0  # > 0 enables weightless RMS norm on token embeddings (_NormalizedEmbedding)
    target_output_mult: float = 1.0
    target_softcap: float = 0.0  # <= 0 disables softcapping
    draft_output_mult: float = 1.0
    draft_softcap: float = 0.0  # <= 0 disables softcapping

    # Execution & state dimensions
    tp: int = 8
    bs: int = 1
    q: int = 8
    max_reqs: int = 64

    # Precision & verification mode
    weight_dtype: str = "fp8"  # "fp8" or "nvfp4"
    target_lm_dtype: str = "fp8"  # "fp8" or "bf16"
    draft_lm_dtype: str = "fp8"  # "fp8" or "nvfp4" (Stage-4 draft LM head only)
    sampled: bool = True
    block_verification: bool = False
    simulate_mode: int = SIMULATE_OFF
    seed_only: bool = False
    external_verify: bool = False

    @property
    def gamma(self) -> int:
        return self.q - 1

    @property
    def hl(self) -> int:
        return self.hidden // self.tp

    @property
    def il(self) -> int:
        return self.inter // self.tp

    @property
    def q_dim(self) -> int:
        return self.q_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def n_wgu(self) -> int:
        return self.il // WGU_HALF_COLS

    @property
    def lm_chunks(self) -> int:
        return self.vocab_pad // LM_TILE_COLS

    @property
    def lm_s_rows(self) -> int:
        return _round_up(self.lm_chunks, TPU_SUBLANES)

    @property
    def use_fp4(self) -> bool:
        return self.weight_dtype == "nvfp4"

    @property
    def bf16_tlm(self) -> bool:
        return self.target_lm_dtype == "bf16"

    @property
    def fp4_dlm(self) -> bool:
        return self.draft_lm_dtype == "nvfp4"

    @property
    def sc_rows(self) -> int:
        return sc_total_rows(self.n_layers, self.n_wgu, self.tp)

    @property
    def bs_pad8(self) -> int:
        return _round_up(self.bs, TPU_SUBLANES)

    @property
    def tile_plan(self) -> tuple[int, int, int]:
        return batch_tile_plan(self.bs, self.q)

    @property
    def req_meta_rows(self) -> int:
        """Row count of SMEM request metadata and step output tables (multiple of 8)."""
        n_groups, b_tile, _ = self.tile_plan
        return _round_up(n_groups * b_tile, TPU_SUBLANES)

    @property
    def kernel_rows(self) -> int:
        """Total padded token rows expected in ``target_hid`` / ``aux`` HBM buffers."""
        n_groups, _, r_chunk = self.tile_plan
        return n_groups * r_chunk

    @property
    def r_draft(self) -> int:
        """Padded draft-slot row count per group for Stage 4 (multiple of 8)."""
        _, b_tile, _ = self.tile_plan
        return (
            TPU_SUBLANES
            if self.bs == 1
            else _round_up(b_tile * self.gamma, TPU_SUBLANES)
        )

    def validate(self) -> DFlash2MKConfig:
        """Validate model geometry, TPU alignment invariants, and VMEM scratch budget."""
        if self.tp != 8:
            raise NotImplementedError(
                f"DFlash2 megakernel requires TP=8 (2x2x1 single-host mesh), got tp={self.tp}"
            )
        if self.n_layers != 5:
            raise NotImplementedError(
                f"DFlash2 megakernel expects 5 draft layers (4-layer + 1-layer wkv_ctx), "
                f"got n_layers={self.n_layers}"
            )
        if self.hidden != 8192:
            raise NotImplementedError(
                f"DFlash2 megakernel expects hidden=8192 (4-slot 8 MiB w_ring), got {self.hidden}"
            )
        if self.head_dim != TPU_LANES:
            raise NotImplementedError(
                f"DFlash2 megakernel expects head_dim={TPU_LANES}, got {self.head_dim}"
            )
        if self.kv_heads != 1:
            raise NotImplementedError(
                f"DFlash2 megakernel expects 1 local KV head per rank, got kv_heads={self.kv_heads}"
            )
        if self.q_dim != self.hl:
            raise NotImplementedError(
                f"DFlash2 megakernel expects q_heads * head_dim == hidden // tp ({self.hl}), "
                f"got {self.q_dim}"
            )
        if self.il % WGU_HALF_COLS != 0 or self.il % NVFP4_QBLOCK != 0:
            raise ValueError(
                f"inter // tp ({self.il}) must be divisible by {WGU_HALF_COLS} and {NVFP4_QBLOCK}"
            )
        if self.n_caps < 1 or self.n_caps > SC_HEADER_ROWS - 2:
            raise ValueError(
                f"n_caps must be in [1, {SC_HEADER_ROWS - 2}], got {self.n_caps}"
            )
        if (
            self.window <= 0
            or (self.window & (self.window - 1)) != 0
            or self.window % 512 != 0
        ):
            raise ValueError(
                f"window must be a power of 2 divisible by 512, got {self.window}"
            )
        if self.vocab_pad <= 0 or self.vocab_pad % LM_TILE_COLS != 0:
            raise ValueError(
                f"vocab_pad must be a positive multiple of {LM_TILE_COLS}, got {self.vocab_pad}"
            )
        if self.embed_rows <= 0 or self.embed_rows % TPU_SUBLANES != 0:
            raise ValueError(
                f"embed_rows must be a positive multiple of {TPU_SUBLANES}, got {self.embed_rows}"
            )
        if self.conv_taps != 2 or self.conv_group_size != 16:
            raise NotImplementedError(
                f"DFlash2 megakernel expects 2-tap grouped conv with group_size=16, "
                f"got taps={self.conv_taps}, group_size={self.conv_group_size}"
            )
        if self.sel_rank != 256 or self.sel_topk != 16:
            raise NotImplementedError(
                f"DFlash2 megakernel expects CandidateSelector(rank=256, top_k=16), "
                f"got rank={self.sel_rank}, top_k={self.sel_topk}"
            )
        if self.target_candidates != TARGET_CANDIDATES:
            raise ValueError(
                f"target_candidates must equal {TARGET_CANDIDATES}, got {self.target_candidates}"
            )
        if self.weight_dtype not in ("fp8", "nvfp4"):
            raise ValueError(
                f"weight_dtype must be 'fp8' or 'nvfp4', got {self.weight_dtype!r}"
            )
        if self.target_lm_dtype not in ("fp8", "bf16"):
            raise ValueError(
                f"target_lm_dtype must be 'fp8' or 'bf16', got {self.target_lm_dtype!r}"
            )
        if self.draft_lm_dtype not in ("fp8", "nvfp4"):
            raise ValueError(
                f"draft_lm_dtype must be 'fp8' or 'nvfp4', got {self.draft_lm_dtype!r}"
            )
        if self.use_fp4 and 2 * (self.il // NVFP4_QBLOCK) > 32:
            raise ValueError(
                f"NVFP4 coalesced wd scale rows 2 * ({self.il} // {NVFP4_QBLOCK}) "
                f"exceed 32-row s_ring capacity"
            )
        if self.fp4_dlm and (
            self.hidden % NVFP4_QBLOCK != 0 or self.hidden // NVFP4_QBLOCK > 32
        ):
            raise ValueError(
                f"NVFP4 Stage-4 draft LM head requires hidden ({self.hidden}) divisible "
                f"by {NVFP4_QBLOCK} with at most 32 qblocks"
            )
        if self.simulate_mode not in (
            SIMULATE_OFF,
            SIMULATE_FIXED,
            SIMULATE_REAL_DRAFT,
        ):
            raise ValueError(f"Unsupported simulate_mode={self.simulate_mode}")
        if self.target_output_mult <= 0.0 or self.draft_output_mult <= 0.0:
            raise ValueError(
                f"output multipliers must be positive for monotonic Top-K invariance, "
                f"got target={self.target_output_mult}, draft={self.draft_output_mult}"
            )
        if self.embed_norm_eps < 0.0:
            raise ValueError(f"embed_norm_eps must be >= 0, got {self.embed_norm_eps}")
        if self.seed_only and self.external_verify:
            raise ValueError("seed_only and external_verify cannot both be True")
        if self.max_reqs < 2:
            raise ValueError(
                f"max_reqs must be >= 2 (row 0 is reserved), got {self.max_reqs}"
            )
        # Validates bs and q via tile_plan.
        _ = self.tile_plan
        vmem = scratch_vmem_bytes(self)
        if vmem > DECLARED_SCRATCH_BUDGET_BYTES:
            raise ValueError(
                f"Declared VMEM scratch {vmem / 2**20:.2f} MiB exceeds budget "
                f"{DECLARED_SCRATCH_BUDGET_BYTES / 2**20:.2f} MiB for {self}"
            )
        return self


def scratch_vmem_bytes(cfg: DFlash2MKConfig) -> int:
    """Exact declared VMEM scratch bytes for a ``DFlash2MKConfig`` program.

    Args:
      cfg: Megakernel configuration.

    Returns:
      Declared VMEM scratch allocation in bytes (excluding compiler temporaries).
    """
    _, b_tile, r_chunk = cfg.tile_plan
    r_draft = cfg.r_draft
    rope_batch = 1 if cfg.bs == 1 else min(b_tile, 16)
    b_per_ar = 1 if cfg.bs == 1 else (r_chunk // TPU_SUBLANES)
    pref_slots = 1 if cfg.bs == 1 else b_tile
    walk_wave = 1 if cfg.bs == 1 else min(b_tile, 8)
    r_chunk_pad16 = ((r_chunk + 15) // 16) * 16

    total = 0
    # 4-slot weight ring: (4, 2048, 1024) uint32 = 32 MiB
    total += WEIGHT_RING_SLOTS * WEIGHT_RING_ROWS_U32 * WEIGHT_RING_COLS_U32 * 4
    # Static model metadata cached in VMEM: norms, qk_norms, base0, base1, expand_128, lm_s, mask_emb
    total += 16 * cfg.hidden * 2  # norms_v bf16
    total += 16 * cfg.head_dim * 2  # qk_norms_v bf16
    total += 32 * cfg.hidden * 2  # base0_v bf16
    total += 32 * cfg.hl * 2  # base1_v bf16
    total += 32 * (128 * cfg.conv_group_size) * 4  # expand_v u32 (256 KiB)
    total += cfg.lm_s_rows * LM_TILE_COLS * 4  # lm_s_v f32
    total += TPU_SUBLANES * cfg.hidden * 2  # mask_emb_v bf16 (128 KiB)
    # Per-group activation & embedding staging
    if not cfg.seed_only:
        if not cfg.external_verify:
            total += r_chunk * cfg.hidden * 2  # thid_v bf16
        total += 2 * r_chunk * cfg.hidden * 2  # aux_v double-buffered bf16
        if cfg.bs == 1:
            total += 16 * cfg.head_dim * 4  # rope_w_v f32 (bs > 1 reuses rope_b_v)
    total += (
        pref_slots * TPU_SUBLANES * TPU_LANES * 4
    )  # prev_ids_v i32 (Stage 1 ping-pong read + Stage 4 double-buffered writeback)
    total += (
        pref_slots * TPU_SUBLANES * TPU_LANES * 4
    )  # prev_ql_v f32 (Stage 1 ping-pong read + Stage 4 double-buffered writeback)
    total += b_per_ar * TPU_SUBLANES * cfg.hidden * 2  # bonus_emb_v bf16
    total += rope_batch * 16 * cfg.head_dim * 4  # rope_b_v f32
    # Ping-pong FP8 KV ring staging (2 slots x K + V)
    total += 2 * (cfg.head_dim // 4) * cfg.window * 4  # kv_k_v u32 (512 KiB)
    total += 2 * (cfg.window // 4) * cfg.head_dim * 4  # kv_v_v u32 (512 KiB)
    if cfg.bs > 1:
        # bf16 VMEM dynamic slices require 16-row alignment on TPU7x.
        ao_win = 16 if (16 % cfg.q == 0) else 32
        ao_rows = ((r_chunk - 1) // 16) * 16 + ao_win
        kv_in_cols = (2 if cfg.seed_only else 4) * cfg.head_dim
        total += ao_rows * cfg.q_dim * 2  # ao_v bf16
        total += ao_rows * cfg.q_dim * 2  # q_in_v bf16
        total += ao_rows * kv_in_cols * 2  # kv_in_v bf16
        if not cfg.seed_only:
            # 2-slot ping-pong KV writeback staging (32 KiB K + 8 KiB V).
            total += 2 * (cfg.head_dim // 4) * 128 * 4  # kv_wk_v u32
            total += 2 * 8 * cfg.head_dim * 4  # kv_wv_v u32
            # Stage-2 context KV staging (enables rolled middle Stage-3 layers
            # and frees 10 cross-layer SSA tensors; 80-160 KiB).
            total += cfg.n_layers * r_chunk_pad16 * 2 * cfg.head_dim * 2  # s2_kv_v bf16
        total += (r_draft + TPU_SUBLANES) * cfg.sel_rank * 4  # h_proj_v f32
    # CandidateSelector parallel gather staging.
    # bs > 1 uses 8-row bf16 tiles with WALK_WAVE=min(B_TILE, 8) to halve
    # per-token VLOADs and wave barriers while saving 64 KiB VMEM.
    if cfg.bs == 1:
        total += 16 * cfg.sel_rank * 2  # sel_pred_v bf16
        total += cfg.sel_topk * 16 * cfg.sel_rank * 2  # sel_succ_v bf16
    else:
        total += b_tile * 8 * cfg.sel_rank * 2  # sel_pred_v bf16 (lockstep wave)
        total += (
            2 * walk_wave * cfg.sel_topk * 8 * cfg.sel_rank * 2
        )  # sel_succ_v bf16 (2 ping-pong banks of walk_wave requests)
        total += TPU_SUBLANES * TPU_LANES * 4  # walk_tok_v i32 bridge
    # Top-K staging (logits_v only kept in VMEM at bs == 1; bs > 1 re-streams on overflow)
    if cfg.bs == 1:
        total += (
            cfg.lm_chunks * TPU_SUBLANES * LM_TILE_COLS * 4
        )  # logits_v f32 (800 KiB)
    total += (
        (r_chunk + TPU_SUBLANES) * TPU_LANES * 4
    )  # topk_v f32 (with 8-row alignment guard)
    total += (
        (r_chunk + TPU_SUBLANES) * TPU_LANES * 4
    )  # topk_i i32 (with 8-row alignment guard)
    # Ping-pong remote-DMA collective pads
    total += 2 * cfg.tp * r_chunk * (cfg.hl // 2) * 4  # pad_hid u32
    total += 2 * cfg.tp * r_chunk * (cfg.hl // 2) * 4  # send_hid u32
    total += 2 * cfg.tp * r_chunk_pad16 * TPU_LANES * 2  # pad_d0 bf16
    total += 2 * r_chunk_pad16 * TPU_LANES * 2  # send_d0 bf16
    total += 2 * cfg.tp * r_chunk * TPU_LANES * 4  # pad_meta u32
    total += 2 * r_chunk * TPU_LANES * 4  # send_meta u32
    # VMEM <-> SMEM scalar bridge (out_step lives in SMEM)
    total += TPU_SUBLANES * TPU_LANES * 4  # tmp_i32_v
    # Quantization scale tables
    if cfg.use_fp4 or cfg.fp4_dlm:
        total += WEIGHT_RING_SLOTS * 32 * 1024 * 2  # s_ring bf16 (256 KiB)
    if not cfg.use_fp4:
        total += cfg.sc_rows * cfg.hl * 4  # sc_v f32 (~640 KiB)
    return total


def weight_keys_for_config(cfg: DFlash2MKConfig) -> tuple[str, ...]:
    """Deterministic ordered tuple of weight keys passed to the Pallas megakernel."""
    keys = [
        "lm_fp8",
        "lm_fp8_s",
        "norms",
        "qk_norms",
        "base0",
        "base1",
        "embed",
        "mask_emb",
        "rope",
        "expand_128",
        "sel_proj",
        "sel_pred",
        "sel_succ",
    ]
    if cfg.bf16_tlm:
        keys.append("lm_bf16")
    if cfg.fp4_dlm:
        keys.extend(["lm_fp4", "lm_fp4_s"])
    if cfg.use_fp4:
        keys.extend(
            [
                "wfc",
                "s_wfc",
                "wkv_ctx_q",
                "s_wkv_ctx_q",
                "wkv_ctx_tail",
                "s_wkv_ctx_tail",
                "wkp",
                "s_wkp",
                "wq",
                "s_wq",
                "wkv",
                "s_wkv",
                "wo",
                "s_wo",
                "wgu",
                "s_wgu",
                "wd",
                "s_wd",
            ]
        )
    else:
        keys.extend(
            [
                "wfc",
                "wkv_ctx_q",
                "wkv_ctx_tail",
                "wkp",
                "wq",
                "wkv",
                "wo",
                "wgu",
                "wd",
                "sc_fp8",
            ]
        )
    return tuple(keys)
