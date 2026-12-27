# SPDX-License-Identifier: Apache-2.0
"""Explicit dual-MXU fused streaming tiles and VALU BF16 exp2 for transposed batched RPA.

Unmasked global prefill tiles in ``transposed.tile`` (``no_max=True``) dominate long-context
attention latency (100k-700k prefix). Running ``S^T = [K^T, K^T] [hi; lo]``, ``exp2``, and
``O^T = V^T P^T`` as one compiler-scheduled loop leaves one MXU idle while the EUP drains
``exp2`` and serializes QK against PV.

This module splits each ``<= 1024``-key macro-chunk across both TPU7x MXUs (MXU 0 owns the
lower key half, MXU 1 owns the upper key half) and interleaves popping chunk ``c``'s scores
with issuing chunk ``c + 1``'s QK pieces on the same MXU, while optionally offloading every
N-th score piece's ``exp2`` from the EUP to the VALU using a 1-ULP BF16 cubic approximation.

Hardware budgets (TPU7x):
- MXU contraction / column width: 256.
- MXU accumulator space per MXU: 128 ``pltpu.ACC`` entries of ``[8, 256]`` f32 (= 256 MRB
  units of ``[8, 128]`` f32 = 1 MiB).
  - Each ``[piece, 256]`` QK pop consumes ``piece // 8`` ACC entries (``piece // 4`` MRB
    units): 4 entries at piece=32, 8 entries at piece=64.
  - Each ``[acc_rows, 256]`` PV accumulator consumes ``acc_rows // 8`` ACC entries
    (``acc_rows // 4`` MRB units): 10 entries at head_dim=64 (acc_rows=80); double-buffered
    = 20 ACC entries (40 MRB units).
  - Remaining QK ring capacity: 108 ACC entries (216 MRB units) per MXU.
- Macro-chunk cap ``MAX_STREAM_KC = 1024`` keys (``half = 512`` keys/MXU -> 64 active QK
  ACC entries; with 2 WAR extra slots: 92/128 entries at piece=32 [28% headroom] and
  100/128 entries at piece=64 [22% headroom], while keeping ``bkv = 1024`` as one single
  macro-chunk with zero duplicate ``Q^T`` / ``acc_ref`` traffic).
- Accumulator ref lifetime: ``MxuAccPool.create`` must be called once at the top level of
  the ``pallas_call`` kernel (outside ``emit_pipeline``, loops, and conditionals) so every
  lowered copy of the pipeline body shares the same ``<= 100/128``-entry pool per MXU.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.experimental.pallas as pl
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
from jax import lax

from sglang_tpu.attention.pallas.batched_rpa import configs

# TPU7x MXU and accumulator geometry constants.
MXU_WIDTH = 256
# 128 [8, 256] f32 ACC entries per MXU == 256 [8, 128] f32 MRB units (1 MiB/MXU).
ACC_TOTAL_ENTRIES = 128
MRB_TOTAL_UNITS = ACC_TOTAL_ENTRIES * 2
PV_ACC_BUFFERS = 2
# Maximum keys per dual-MXU fused macro-chunk: half=512 keys/MXU uses 64 active QK ACC
# entries (128 MRB units), keeping bkv=1024 as one macro-chunk with 28-36 ACC entries
# (22-28%) of free headroom per MXU across bkv=1024/1536/2048/4096.
MAX_STREAM_KC = 1024
# Extra QK accumulator slots beyond active in-flight pieces to prevent pop->acc WAR stalls
# while holding total usage <= 100/128 ACC entries at both piece=32 (92) and piece=64 (100).
QK_WAR_EXTRA_SLOTS = 2
VALID_STREAM_PIECES = (32, 64)

# VALU BF16 exp2 constants:
# - Magic 192.0 = 1.5 * 2^7 places rounded integer n in bits [0..6] of the BF16 mantissa
#   with exponent fixed at 7 whenever 192 + n lies in [128, 255], i.e. n in [-64, 63].
# - Clamping input x to [-62.0, 63.0] prevents exponent drop (< 128) or jump (>= 256) on
#   extreme negative scores (where wrap-around would produce 2^+62).
# - Cubic Taylor coefficients of 2^f = exp(f * ln(2)) on f in [-0.5, 0.5] achieve <= 1 BF16
#   ULP error across all 34,038 finite BF16 inputs in [-62.0, 63.0].
_EXP2_VALU_MIN = -62.0
_EXP2_VALU_MAX = 63.0
_EXP2_VALU_MAGIC = 192.0
_EXP2_CUBIC_COEFFS = (1.0, 0.69314718, 0.24022651, 0.05550411)
# Degree-2 Chebyshev minimax fit of 2^f on f in [-0.5, 0.5]; <= 1 BF16 ULP error across
# [-62.0, 63.0] while saving 2 VALU ops per vector relative to the cubic polynomial.
# Pre-scaling by 2^-64 places poly(f) in [0.707 * 2^-64, 1.414 * 2^-64] (BF16 biased
# exponent 62 or 63, sign bit 0), so adding ((u & 0x7F) << 7) directly into its uint32
# bit pattern adds (n + 64) to the exponent with zero carry into the sign bit or upper
# packed half-word — saving another 2 VALU ops (bias add + BF16 multiply) per vector.
_EXP2_QUAD_COEFFS = (0.99994822, 0.70151027, 0.24229484)
_EXP2_QUAD_PRESCALE = 2.0 ** (-64)


@dataclasses.dataclass(frozen=True)
class MrbPlan:
    """Static accumulator allocation plan and macro-chunk decomposition for one MXU.

    Attributes:
        macro_spans: Key counts of consecutive macro-chunks summing to ``bkv``; each span
            is either 1024 or 512 so every MXU half (512 or 256) is an exact multiple of
            ``MXU_WIDTH`` (256) and needs no partial PV zero-padding.
        piece: Keys per interleaved MXU pop/issue piece (32 or 64).
        qk_entries: ``pltpu.ACC`` entries per QK slot (``piece // 8``).
        pv_entries: ``pltpu.ACC`` entries per PV slot (``acc_rows // 8``).
        qk_units: MRB ``[8, 128]`` units per QK accumulator slot (``piece // 4``).
        pv_units: MRB ``[8, 128]`` units per PV accumulator slot (``acc_rows // 4``).
        max_active_pieces: Peak simultaneously live unpopped QK pieces per MXU.
        n_qk_slots: QK accumulator ring depth per MXU.
        n_pv_slots: PV accumulator ring depth per MXU (``PV_ACC_BUFFERS``).
        total_entries_per_mxu: Total ``pltpu.ACC`` entries reserved per MXU (must be <= 128).
        total_units_per_mxu: Total MRB units reserved on each MXU (must be <= 256).
    """

    macro_spans: tuple[int, ...]
    piece: int
    qk_entries: int
    pv_entries: int
    qk_units: int
    pv_units: int
    max_active_pieces: int
    n_qk_slots: int
    n_pv_slots: int
    total_entries_per_mxu: int
    total_units_per_mxu: int


def use_streams_mxu(cfgs: configs.RpaConfigs) -> bool:
    """Return True when all attention matmuls in the kernel use explicit MXU ops.

    Mosaic forbids mixing low-level MXU primitives (``matmul_push_rhs`` /
    ``matmul_acc_lhs`` / ``matmul_pop``) with high-level ``lax.dot_general`` inside
    the same ``pallas_call`` program. When this returns True, hot unmasked full tiles
    run ``streams_fused_tile``, cold masked or partial-Q tiles run ``mxu_tile_loop``,
    and ``tile_tri`` falls through to the masked ``mxu_tile_loop`` path.
    """
    return (
        cfgs.use_transposed
        and cfgs.serve.no_max
        and cfgs.serve.transposed_streams_fused
        and cfgs.model.sliding_window is None
        and cfgs.serve.skip_full_tile_mask
    )


def stream_macro_spans(bkv: int) -> tuple[int, ...]:
    """Split ``bkv`` (a multiple of 512) into 1024/512-key macro-chunks."""
    if bkv < 512 or bkv % 512 != 0:
        raise ValueError(
            f"streams_fused requires bkv >= 512 and multiple of 512, got {bkv}."
        )
    spans = []
    rem = bkv
    while rem > 0:
        span = min(MAX_STREAM_KC, rem)
        spans.append(span)
        rem -= span
    return tuple(spans)


def compute_mrb_plan(bkv: int, acc_rows: int, piece: int) -> MrbPlan:
    """Compute and validate the static MRB plan for dual-MXU fused streaming.

    Args:
        bkv: Static KV block length in tokens (multiple of 512).
        acc_rows: Rows of ``V^T`` / ``acc_ref`` (``aligned_kv_head_dim + 16``, 80 for D=64).
        piece: Keys per interleaved QK piece (32 or 64; must divide 256).

    Returns:
        Validated ``MrbPlan`` guaranteeing zero MRB overflow and >= 1 slot of WAR margin.
    """
    if piece not in VALID_STREAM_PIECES:
        raise ValueError(
            f"transposed_stream_piece={piece} must be in {VALID_STREAM_PIECES}."
        )
    if acc_rows % 16 != 0:
        raise ValueError(
            f"acc_rows={acc_rows} must be a multiple of 16 for MRB alignment."
        )
    spans = stream_macro_spans(bkv)
    max_half = max(spans) // 2
    if max_half % MXU_WIDTH != 0 or max_half % piece != 0:
        raise ValueError(f"Incompatible macro half={max_half} for piece={piece}.")

    qk_entries = piece // 8
    pv_entries = acc_rows // 8
    qk_units = piece // 4
    pv_units = acc_rows // 4
    pv_entries_budget = PV_ACC_BUFFERS * pv_entries
    qk_entries_budget = ACC_TOTAL_ENTRIES - pv_entries_budget
    max_active_pieces = max_half // piece
    max_qk_slots = qk_entries_budget // qk_entries
    if max_qk_slots < max_active_pieces + 1:
        raise ValueError(
            f"ACC/MRB budget exceeded: need >= {max_active_pieces + 1} QK slots "
            f"({(max_active_pieces + 1) * qk_entries} entries) + {pv_entries_budget} "
            f"PV entries > {ACC_TOTAL_ENTRIES}."
        )
    n_qk_slots = min(max_active_pieces + QK_WAR_EXTRA_SLOTS, max_qk_slots)
    total_entries = n_qk_slots * qk_entries + pv_entries_budget
    total_units = total_entries * 2
    return MrbPlan(
        macro_spans=spans,
        piece=piece,
        qk_entries=qk_entries,
        pv_entries=pv_entries,
        qk_units=qk_units,
        pv_units=pv_units,
        max_active_pieces=max_active_pieces,
        n_qk_slots=n_qk_slots,
        n_pv_slots=PV_ACC_BUFFERS,
        total_entries_per_mxu=total_entries,
        total_units_per_mxu=total_units,
    )


class _MrbRing:
    """Local circular MRB address ring (in units of [8, 128] f32 accumulators)."""

    def __init__(self, base: int, size: int):
        self.base = base
        self.size = size
        self.next = 0

    def take(self, n: int) -> int:
        if n > self.size:
            raise ValueError(f"MRB request {n} exceeds ring size {self.size}.")
        if self.next + n > self.size:
            self.next = 0
        addr = self.base + self.next
        self.next += n
        return addr


def _uses_acc_refs() -> bool:
    """JAX >= 0.11 exposes ``pltpu.ACC(mxu)`` refs; JAX 0.10 uses integer MRB addresses."""
    return hasattr(pltpu, "ACC")


class MxuAccPool:
    """Per-call MXU accumulator pool supporting both JAX 0.11 ``pltpu.ACC`` refs and
    JAX 0.10 explicit MRB addresses with zero module-global mutable state."""

    def __init__(
        self,
        plan: MrbPlan,
        *,
        acc_rows: int,
        use_acc_refs: bool,
        qk_slots: tuple[tuple, tuple] | None = None,
        pv_slots: tuple[tuple, tuple] | None = None,
        qk_rings: tuple[_MrbRing, _MrbRing] | None = None,
        pv_rings: tuple[_MrbRing, _MrbRing] | None = None,
    ):
        self.plan = plan
        self.acc_rows = acc_rows
        self.use_acc_refs = use_acc_refs
        self._qk_slots = qk_slots
        self._pv_slots = pv_slots
        self._qk_idx = [0, 0]
        self._pv_idx = [0, 0]
        self._qk_rings = qk_rings
        self._pv_rings = pv_rings

    @classmethod
    def create(cls, *, bkv: int, acc_rows: int, piece: int) -> MxuAccPool:
        """Allocate a fresh accumulator pool once at the top level of ``pallas_call``.

        Must be called outside ``emit_pipeline``, loops, and conditionals so JAX 0.11
        ``pltpu.ACC`` refs are allocated once across all lowered copies of the body.
        """
        plan = compute_mrb_plan(bkv, acc_rows, piece)
        if _uses_acc_refs():
            qk_slots = tuple(
                tuple(
                    jax.empty_ref(
                        jax.ShapeDtypeStruct((plan.piece, MXU_WIDTH), jnp.float32),
                        memory_space=pltpu.ACC(m),
                    )
                    for _ in range(plan.n_qk_slots)
                )
                for m in (0, 1)
            )
            pv_slots = tuple(
                tuple(
                    jax.empty_ref(
                        jax.ShapeDtypeStruct((acc_rows, MXU_WIDTH), jnp.float32),
                        memory_space=pltpu.ACC(m),
                    )
                    for _ in range(plan.n_pv_slots)
                )
                for m in (0, 1)
            )
            return cls(
                plan,
                acc_rows=acc_rows,
                use_acc_refs=True,
                qk_slots=qk_slots,
                pv_slots=pv_slots,
            )
        qk_budget = plan.n_qk_slots * plan.qk_units
        pv_budget = plan.n_pv_slots * plan.pv_units
        qk_rings = (_MrbRing(0, qk_budget), _MrbRing(0, qk_budget))
        pv_rings = (_MrbRing(qk_budget, pv_budget), _MrbRing(qk_budget, pv_budget))
        return cls(
            plan,
            acc_rows=acc_rows,
            use_acc_refs=False,
            qk_rings=qk_rings,
            pv_rings=pv_rings,
        )

    def reset(self) -> None:
        """Reset slot cursors before starting a new fully-drained streaming tile."""
        self._qk_idx = [0, 0]
        self._pv_idx = [0, 0]
        if self._qk_rings is not None:
            for ring in self._qk_rings:
                ring.next = 0
        if self._pv_rings is not None:
            for ring in self._pv_rings:
                ring.next = 0

    def take_qk(self, mxu: int):
        if self.use_acc_refs:
            slots = self._qk_slots[mxu]
            idx = self._qk_idx[mxu]
            self._qk_idx[mxu] = (idx + 1) % len(slots)
            return slots[idx]
        return (self._qk_rings[mxu].take(self.plan.qk_units), self.plan.piece, mxu)

    def take_pv(self, mxu: int):
        if self.use_acc_refs:
            slots = self._pv_slots[mxu]
            idx = self._pv_idx[mxu]
            self._pv_idx[mxu] = (idx + 1) % len(slots)
            return slots[idx]
        return (self._pv_rings[mxu].take(self.plan.pv_units), self.acc_rows, mxu)

    def acc_lhs(self, slot, lhs: jax.Array, *, load_staged_rhs: int | None = None):
        if self.use_acc_refs:
            pltpu.matmul_acc_lhs(slot, lhs, load_staged_rhs=load_staged_rhs)
        else:
            addr, _, mxu = slot
            pltpu.matmul_acc_lhs(
                addr, lhs, mxu_index=mxu, load_staged_rhs=load_staged_rhs
            )

    def pop(self, slot) -> jax.Array:
        if self.use_acc_refs:
            return pltpu.matmul_pop(slot)
        addr, rows, mxu = slot
        return pltpu.matmul_pop(addr, (rows, MXU_WIDTH), jnp.float32, mxu_index=mxu)


def exp2_valu_quad_bf16(x: jax.Array) -> jax.Array:
    """Compute ``2^x`` for BF16 ``x`` on the TPU VALU using a degree-2 Chebyshev fit.

    Args:
        x: BF16 score tensor of shape ``[rows, lanes]`` inside a Pallas TPU kernel
            (with ``rows`` a multiple of 16 and ``lanes`` a multiple of 128).

    Returns:
        BF16 approximation of ``2^x`` accurate to <= 1 BF16 ULP over ``[-62, 63]``,
        safely clamped outside ``[-62, 63]`` so extreme scores never wrap exponents.
    """
    x = jnp.clip(x, jnp.bfloat16(_EXP2_VALU_MIN), jnp.bfloat16(_EXP2_VALU_MAX))
    magic = jnp.bfloat16(_EXP2_VALU_MAGIC)
    t = x + magic
    f = x - (t - magic)
    c0, c1, c2 = (jnp.bfloat16(c * _EXP2_QUAD_PRESCALE) for c in _EXP2_QUAD_COEFFS)
    poly = c0 + f * (c1 + f * c2)
    u = pltpu.bitcast(t, jnp.uint32)
    pu = pltpu.bitcast(poly, jnp.uint32)
    res_u = pu + ((u & jnp.uint32(0x007F007F)) << jnp.uint32(7))
    return pltpu.bitcast(res_u, jnp.bfloat16)


def exp2_valu_bf16(x: jax.Array) -> jax.Array:
    """Compute ``2^x`` for BF16 ``x`` on the TPU VALU (offloading the EUP).

    Args:
        x: BF16 score tensor of shape ``[piece, 256]`` inside a Pallas TPU kernel.

    Returns:
        BF16 approximation of ``2^x`` accurate to <= 1 BF16 ULP over ``[-62, 63]``,
        safely clamped outside ``[-62, 63]`` so extreme scores never wrap exponents.
    """
    x = jnp.clip(x, jnp.bfloat16(_EXP2_VALU_MIN), jnp.bfloat16(_EXP2_VALU_MAX))
    magic = jnp.bfloat16(_EXP2_VALU_MAGIC)
    t = x + magic
    f = x - (t - magic)
    c0, c1, c2, c3 = (jnp.bfloat16(c) for c in _EXP2_CUBIC_COEFFS)
    poly = c0 + f * (c1 + f * (c2 + f * c3))
    u = pltpu.bitcast(t, jnp.uint32)
    bits = ((u & jnp.uint32(0x007F007F)) + jnp.uint32(0x003F003F)) << jnp.uint32(7)
    return poly * pltpu.bitcast(bits, jnp.bfloat16)


def exp2_valu_bf16_ref(x: jax.Array) -> jax.Array:
    """Portable JAX reference bit-identical to ``exp2_valu_bf16`` for CPU tests."""
    x = jnp.clip(x, jnp.bfloat16(_EXP2_VALU_MIN), jnp.bfloat16(_EXP2_VALU_MAX))
    magic = jnp.bfloat16(_EXP2_VALU_MAGIC)
    t = x + magic
    f = x - (t - magic)
    c0, c1, c2, c3 = (jnp.bfloat16(c) for c in _EXP2_CUBIC_COEFFS)
    poly = c0 + f * (c1 + f * (c2 + f * c3))
    u = lax.bitcast_convert_type(t, jnp.uint16).astype(jnp.uint32)
    bits = (((u & 0x7F) + 0x3F) << 7).astype(jnp.uint16)
    return poly * lax.bitcast_convert_type(bits, jnp.bfloat16)


def exp2_valu_quad_bf16_ref(x: jax.Array) -> jax.Array:
    """Portable JAX reference bit-identical to ``exp2_valu_quad_bf16`` for CPU tests."""
    x = jnp.clip(x, jnp.bfloat16(_EXP2_VALU_MIN), jnp.bfloat16(_EXP2_VALU_MAX))
    magic = jnp.bfloat16(_EXP2_VALU_MAGIC)
    t = x + magic
    f = x - (t - magic)
    c0, c1, c2 = (jnp.bfloat16(c * _EXP2_QUAD_PRESCALE) for c in _EXP2_QUAD_COEFFS)
    poly = c0 + f * (c1 + f * c2)
    u = lax.bitcast_convert_type(t, jnp.uint16).astype(jnp.uint32)
    pu = lax.bitcast_convert_type(poly, jnp.uint16).astype(jnp.uint32)
    res_u = (pu + ((u & 0x7F) << 7)).astype(jnp.uint16)
    return lax.bitcast_convert_type(res_u, jnp.bfloat16)


def padded_kt_hilo(kh: jax.Array) -> jax.Array:
    """Build ``[span, 256]`` FP8 ``[K^T, K^T, 0]`` matching split-FP8 ``Q^T = [hi; lo; 0]``.

    Args:
        kh: One KV head's FP8 keys of shape ``[hd, span]`` with ``2 * hd <= 256``.

    Returns:
        FP8 array ``[span, 256]`` ready as the MXU LHS against padded ``[256, 256]`` ``Q^T``.
    """
    hd, span = kh.shape
    if 2 * hd > MXU_WIDTH:
        raise ValueError(f"2 * head_dim={2 * hd} exceeds MXU_WIDTH={MXU_WIDTH}.")
    # e4m3fn -> bf16 -> e4m3fn is lossless; stacking [kh; kh] along sublanes before
    # transposing yields [span, 2 * hd] (128 lanes at head_dim=64) so both the XLU
    # transpose and any trailing zero-pad concat stay 128-lane aligned.
    kh_bf16 = kh.astype(jnp.bfloat16)
    kt2 = jnp.concatenate([kh_bf16, kh_bf16], axis=0).T  # [span, 2 * hd] bf16
    pad = MXU_WIDTH - 2 * hd
    if pad > 0:
        kt2 = jnp.concatenate([kt2, jnp.zeros((span, pad), jnp.bfloat16)], axis=1)
    return kt2.astype(kh.dtype)


def streams_fused_tile(
    kh: jax.Array,
    vt,
    qt_ref: jax.Ref,
    acc_ref: jax.Ref,
    kv_head,
    chunks: list[slice],
    *,
    cfgs: configs.RpaConfigs,
    acc_pool: MxuAccPool,
    vt_is_ref: bool = False,
):
    """Run one KV head's unmasked full tile with dual-MXU interleaved QK/PV streaming.

    Splits ``bkv`` into ``<= 1024``-key macro-chunks (1024/512) so each MXU's key half
    (512/256) fits cleanly inside the 216-unit QK MRB ring with zero wrap-around. Within
    each macro-chunk, MXU 0 owns ``[0, half)`` and MXU 1 owns ``[half, span)``; for each
    query chunk ``c``, popping chunk ``c``'s QK piece ``i`` is interleaved with issuing
    chunk ``c + 1``'s QK piece ``i`` on the same MXU, and every 256 keys push a BF16 PV
    tile into double-buffered PV accumulators.

    Args:
        kh: One KV head's FP8 keys ``[hd, bkv]``.
        vt: Either an SSA BF16 array ``[acc_rows, bkv]`` (``vt_is_ref=False``) or the
            VMEM ``vt_scratch`` ref ``[acc_rows, bkv]`` (``vt_is_ref=True``).
        qt_ref: VMEM cached split-FP8 ``Q^T`` ``[Hkv, 2 * hd, bq * G]``.
        acc_ref: VMEM output and row-sum accumulator ``[Hkv, acc_rows, bq * G]`` f32.
        kv_head: Static int or traced ``pl.loop`` KV head index.
        chunks: Compute-block lane slices ``slice(bq_start * G, bq_start * G + 256)``.
        cfgs: Static RPA kernel configuration.
        acc_pool: Per-call ``MxuAccPool`` allocated outside the KV-head loop.
        vt_is_ref: True when ``vt`` is a VMEM ref sliced with ``pl.ds``.
    """
    hd = cfgs.aligned_kv_head_dim
    piece = acc_pool.plan.piece
    ve = cfgs.serve.transposed_valu_exp2_every
    qt_pad = MXU_WIDTH - 2 * hd
    # Every prior streaming tile drains all QK and PV accumulators before returning.
    acc_pool.reset()

    def qt_of(cs: slice) -> jax.Array:
        qt = qt_ref[kv_head, :, cs]  # [2 * hd, 256] fp8 (hi, lo)
        if qt_pad > 0:
            qt = jnp.concatenate([qt, jnp.zeros((qt_pad, MXU_WIDTH), qt.dtype)], axis=0)
        return qt

    k0 = 0
    for span in acc_pool.plan.macro_spans:
        half = span // 2
        n_pieces = half // piece
        kht = padded_kt_hilo(kh[:, k0 : k0 + span])  # [span, 256] fp8

        def issue_piece(m: int, qt: jax.Array, i: int, need_load: bool):
            slot = acc_pool.take_qk(m)
            if need_load:
                pltpu.matmul_push_rhs(qt, 0, m)
            lhs = kht[m * half + i * piece : m * half + (i + 1) * piece]
            acc_pool.acc_lhs(slot, lhs, load_staged_rhs=0 if need_load else None)
            return slot

        cur = None  # (slots[m][i], cs)
        for c in range(len(chunks) + 1):
            qt_next = qt_of(chunks[c]) if c < len(chunks) else None
            nxt = [[], []] if qt_next is not None else None
            pa = [acc_pool.take_pv(m) for m in (0, 1)] if cur is not None else None
            ps: list[list[jax.Array]] = [[], []]
            tiles = [0, 0]
            reload = [True, True]
            for i in range(n_pieces):
                for m in (0, 1):
                    if cur is not None:
                        sj = acc_pool.pop(cur[0][m][i]).astype(jnp.bfloat16)
                        on_valu = ve > 0 and (i * 2 + m) % ve == ve - 1
                        ps[m].append(exp2_valu_bf16(sj) if on_valu else jnp.exp2(sj))
                        if len(ps[m]) * piece == MXU_WIDTH:
                            t = tiles[m]
                            key_off = k0 + m * half + t * MXU_WIDTH
                            p_tile = jnp.concatenate(ps[m], axis=0)  # [256, 256] bf16
                            v_lhs = (
                                vt[:, pl.ds(key_off, MXU_WIDTH)]
                                if vt_is_ref
                                else vt[:, key_off : key_off + MXU_WIDTH]
                            )
                            pltpu.matmul_push_rhs(p_tile, 1, m)
                            acc_pool.acc_lhs(pa[m], v_lhs, load_staged_rhs=1)
                            ps[m] = []
                            tiles[m] += 1
                            reload[m] = True
                    if nxt is not None:
                        nxt[m].append(issue_piece(m, qt_next, i, reload[m]))
                        reload[m] = False
            if cur is not None:
                o_t = acc_pool.pop(pa[0]) + acc_pool.pop(pa[1])
                acc_ref[kv_head, :, cur[1]] = acc_ref[kv_head, :, cur[1]] + o_t
            cur = (nxt, chunks[c]) if nxt is not None else None
        k0 += span


def mxu_tile_loop(
    kh: jax.Array,
    vt,
    qt_ref: jax.Ref,
    acc_ref: jax.Ref,
    kv_head,
    *,
    n_chunks,
    cfgs: configs.RpaConfigs,
    acc_pool: MxuAccPool,
    vt_is_ref: bool = False,
    apply_mask: bool = False,
    offset: jax.Array | None = None,
    mask_value: float = 0.0,
):
    """Run one KV head's masked or partial-Q tile with explicit dual-MXU ops.

    Reuses the top-level ``acc_pool`` with zero ``lax.dot_general`` ops so Mosaic
    never sees mixed low-level MXU and high-level matmul ops in the same kernel.
    Uses exact EUP ``jnp.exp2``, a rolled ``lax.fori_loop`` over ``n_chunks``
    compute blocks to keep IMEM compact, and a ``[piece, 256]`` int32 relative-diff
    tile (32-64 KiB) instead of materializing a full ``[bkv, 256]`` mask tensor.

    Args:
        kh: One KV head's FP8 keys ``[hd, bkv]``.
        vt: Either an SSA BF16 array ``[acc_rows, bkv]`` (``vt_is_ref=False``) or the
            VMEM ``vt_scratch`` ref ``[acc_rows, bkv]`` (``vt_is_ref=True``).
        qt_ref: VMEM cached split-FP8 ``Q^T`` ``[Hkv, 2 * hd, bq * G]``.
        acc_ref: VMEM output and row-sum accumulator ``[Hkv, acc_rows, bq * G]`` f32.
        kv_head: Static int or traced ``pl.loop`` KV head index.
        n_chunks: Number of consecutive 256-lane compute blocks to run (static ``n_qc``
            for full-Q masked tiles, or dynamic ``live_groups * per_group`` for
            ``skip_pad_q`` partial-Q tiles).
        cfgs: Static RPA kernel configuration (must have ``sliding_window is None``).
        acc_pool: Top-level ``MxuAccPool`` shared with ``streams_fused_tile``.
        vt_is_ref: True when ``vt`` is a VMEM ref sliced with ``pl.ds``.
        apply_mask: True to apply causal masking (``key_pos <= query_pos``).
        offset: Scalar ``processed_kv_len - processed_q_len`` when ``apply_mask`` is True.
        mask_value: BF16-safe floor value applied to masked-out logits.
    """
    assert cfgs.model.sliding_window is None
    hd = cfgs.aligned_kv_head_dim
    heads = cfgs.aligned_num_q_heads_per_kv_head
    piece = acc_pool.plan.piece
    lanes = MXU_WIDTH
    qt_pad = MXU_WIDTH - 2 * hd
    mask_val_bf16 = jnp.bfloat16(mask_value)
    base_diff = None
    if apply_mask:
        assert offset is not None
        kv_iota = lax.broadcasted_iota(jnp.int32, (piece, lanes), 0)
        q_iota = lax.broadcasted_iota(jnp.int32, (piece, lanes), 1) // heads
        base_diff = q_iota - kv_iota  # [piece, 256] int32 (32-64 KiB)

    k0 = 0
    for span in acc_pool.plan.macro_spans:
        half = span // 2
        n_tiles = half // MXU_WIDTH
        n_sub = MXU_WIDTH // piece
        kht = padded_kt_hilo(kh[:, k0 : k0 + span])  # [span, 256] fp8

        def _chunk_body(i, carry, *, kht=kht, k0=k0, half=half, n_tiles=n_tiles):
            acc_pool.reset()
            bq_start = i * cfgs.bq_c_sz
            cs = pl.ds(pl.multiple_of(i * lanes, lanes), lanes)
            qt = qt_ref[kv_head, :, cs]  # [2 * hd, 256] fp8
            if qt_pad > 0:
                qt = jnp.concatenate(
                    [qt, jnp.zeros((qt_pad, MXU_WIDTH), qt.dtype)], axis=0
                )
            pa = [acc_pool.take_pv(m) for m in (0, 1)]
            mask_base = offset - bq_start if apply_mask else None
            for t in range(n_tiles):
                qk_slots: list[list] = [[], []]
                for m in (0, 1):
                    pltpu.matmul_push_rhs(qt, 0, m)
                    base_row = m * half + t * MXU_WIDTH
                    for j in range(n_sub):
                        slot = acc_pool.take_qk(m)
                        lhs = kht[base_row + j * piece : base_row + (j + 1) * piece]
                        acc_pool.acc_lhs(
                            slot, lhs, load_staged_rhs=0 if j == 0 else None
                        )
                        qk_slots[m].append(slot)
                for m in (0, 1):
                    ps = []
                    base_row = m * half + t * MXU_WIDTH
                    for j in range(n_sub):
                        sj = acc_pool.pop(qk_slots[m][j]).astype(jnp.bfloat16)
                        if apply_mask:
                            row0 = k0 + base_row + j * piece
                            sj = jnp.where(
                                base_diff >= mask_base + row0, sj, mask_val_bf16
                            )
                        ps.append(jnp.exp2(sj))
                    p_tile = jnp.concatenate(ps, axis=0)  # [256, 256] bf16
                    key_off = k0 + base_row
                    v_lhs = (
                        vt[:, pl.ds(key_off, MXU_WIDTH)]
                        if vt_is_ref
                        else vt[:, key_off : key_off + MXU_WIDTH]
                    )
                    pltpu.matmul_push_rhs(p_tile, 1, m)
                    acc_pool.acc_lhs(pa[m], v_lhs, load_staged_rhs=1)
            o_t = acc_pool.pop(pa[0]) + acc_pool.pop(pa[1])
            acc_ref[kv_head, :, cs] = acc_ref[kv_head, :, cs] + o_t
            return carry

        lax.fori_loop(0, n_chunks, _chunk_body, 0, unroll=False)
        k0 += span
