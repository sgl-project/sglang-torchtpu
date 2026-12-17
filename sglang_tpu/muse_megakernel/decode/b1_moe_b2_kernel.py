# SPDX-License-Identifier: Apache-2.0
"""Wave-9 Step (b) Decode Superkernel: Chip-Sharded Bridge 1b + Sparse NVFP4 MoE + Bridge 2b.

Fuses an entire decode transformer layer transition ``attn_{L} -> MoE_{L} -> attn_{L+1}``
in a single ``pallas_call`` across ``TP = EP in (8, 16)`` and ``B in (32, 64, 128)``:

  1. ``_run_chip_b1_vmem_core`` (``skip_stream_store=True``, ``early_router_and_log_ag=True``):
     - Aliases ``wo_buf`` inside MoE ``w2_buf`` / ``w1_buf[0]``.
     - Keeps ``PostAttn``-updated ``s_buf`` ``[r_pair, 8192] f32`` live in VMEM across
       the whole MoE (eliminating both ``b1``'s ``512 KiB`` HBM stream store and ``b2``'s
       ``512 KiB`` HBM stream load).
     - Overlaps ``plan_and_prime_muse_sparse_from_vmem(..., zero_and_pack=False)``
       and ``zero_and_pack_muse_sparse_from_vmem`` inside ``ag_exp``.
  2. ``run_muse_sparse_experts_and_rs_from_vmem`` (``wait_entry_barrier=False``):
     - Uses ``on_experts_done_fn()`` to immediately launch ``34 MiB`` of ``chip_b2``
       weight DMAs (``w_post_tp2 -> w1_buf`` (``16 MiB``), ``w_qkv -> w_pre_pair_buf[:, :qkv_cols]``,
       ``w_gate -> w_pre_pair_buf[:, qkv_cols:]``) overlapped under ``PAIR_RS``.
  3. ``_run_chip_b2_vmem_core`` (``skip_barrier_signal=True``, ``skip_barrier_wait=True``,
     ``skip_stream_load=True``, ``prestarted_w_*_dma=True``):
     - Reads live ``s_buf`` and ``moe_out`` directly from VMEM (``sharded_moe_in=True``
       when ``B // EP >= 8``, ``False`` on ``TP=16 B=64`` / ``TP=8 B=32``).
     - Emits ``(new_stream_chip, q_5d, kv_merged, gate)`` (or ``(new_stream_chip, qkv, gate)``).
  4. Enforces the ``#3706`` / ``#3707`` / ``#3708`` barrier-free non-aliasing contract:
     ``MoE`` ``PAIR_RS`` receive buffers (``rs_pair_recv``, ``rs_chip_recv``, ``rs_recv_3d``)
     and receive semaphores (``rs_pair_rsem``, ``rs_chip_rsem``, ``rs_recv_sem``) are never
     shared with ``chip_b1`` or ``chip_b2``.
"""

# PEP 563 must stay off so cpu_export_jax_op sees real jax.Array annotations.

import dataclasses
import functools
import inspect
import math
import jax
import jax.numpy as jnp

from sglang_tpu.kernels import decode_collective_bridges_w8 as _bridges_w8
from sglang_tpu.kernels.decode_collective_bridges_w8 import (
    SUPPORTED_WORLD_SIZES,
    _W8_CID_BASE,
    _ag_chip_sharded_half_col_xor1,
    _as_2d_f32,
    _as_dot_scale_f32,
    _dma_wait,
    _run_chip_b1_vmem_core,
    _run_chip_b2_vmem_core,
    _run_chip_sharded_post_fast_core,
    _signal_barrier,
    _wait_barrier,
)
from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_routing import (
    pack_active_tokens_smem,
)
from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
    SparseDecodeConfig,
    build_muse_sparse_scratch_shapes,
    default_sparse_decode_config,
    plan_and_prime_muse_sparse_from_vmem,
    run_muse_sparse_experts_and_rs_from_vmem,
    zero_and_pack_muse_sparse_from_vmem,
)
from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import (
    _E_TOTAL,
    _H,
    _alias_wo_buf,
    _unpack_muse_sparse_scratch,
)

def _zero_muse_sparse_buffers_only(
    plan_res,
    *,
    accum_3d,
    io_3d_buf,
    accum_2d,
    batch_size: int,
    cfg: SparseDecodeConfig,
) -> None:
    """Zero MoE accumulators/staging buffers when SMEM bucket packing already ran in B1 D2D2."""
    from jax import lax
    from jax.experimental import pallas as pl

    if plan_res.is_dense:
        for s_col in range(0, _H, 1024):
            accum_2d[:, pl.ds(s_col, 1024)] = jnp.zeros(
                (batch_size, 1024), dtype=jnp.float32
            )
        return

    tile_m = cfg.tile_m
    if (cfg.fast_b64_epi_pro and batch_size <= 64) or (
        cfg.fast_gs and batch_size <= 256
    ):
        z_chunk = min(batch_size, 32)
        z_acc = jnp.zeros((z_chunk, 32, 128), dtype=jnp.float32)
        for r0 in range(0, batch_size, z_chunk):
            accum_3d[pl.ds(r0, z_chunk), :, :] = z_acc
        if cfg.fast_gs:
            accum_3d[pl.ds(batch_size, 1), :, :] = jnp.zeros(
                (1, 32, 128), dtype=jnp.float32
            )
        if io_3d_buf is not None and io_3d_buf.ndim == 3 and int(io_3d_buf.shape[0]) >= tile_m:
            z_io_chunk = min(tile_m, 32)
            z_io = jnp.zeros((z_io_chunk, 32, 128), dtype=jnp.bfloat16)
            for r0 in range(0, tile_m, z_io_chunk):
                io_3d_buf[pl.ds(r0, z_io_chunk), :, :] = z_io
    else:
        zero_rc = min(batch_size, 8)
        zeros_acc = jnp.zeros((zero_rc, 32, 128), dtype=jnp.float32)

        def _zero_acc_chunk(ci, _):
            accum_3d[pl.ds(ci * zero_rc, zero_rc), :, :] = zeros_acc
            return _

        lax.fori_loop(0, batch_size // zero_rc, _zero_acc_chunk, jnp.int32(0))
        if cfg.fast_gs:
            accum_3d[pl.ds(batch_size, 1), :, :] = jnp.zeros(
                (1, 32, 128), dtype=jnp.float32
            )
        if io_3d_buf is not None and io_3d_buf.ndim == 3 and int(io_3d_buf.shape[0]) >= tile_m:
            zeros_io = jnp.zeros((8, 32, 128), dtype=jnp.bfloat16)

            def _zero_io_chunk(ci, _):
                io_3d_buf[pl.ds(ci * 8, 8), :, :] = zeros_io
                return _

            lax.fori_loop(0, tile_m // 8, _zero_io_chunk, jnp.int32(0))


# Wave-59 3-scope (B>=256, r_pair>=32) static FP8 bridge scales:
# - Lever 1 (pre_exp_norm -> packed (B, 8, 128) i32 FP8 ag_exp): 1/16 gives 6.12 sigma headroom
#   even on the single largest pre_expert_norm gain channel across all 62 Muse-Spark layers.
# - Lever 2 (next_in_norm -> FP8 in_AG + W8A8 QKV/Gate): 1/32 matches kernel_a1.STATIC_A1_ACT_SCALE.
_STEP_B3_PRE_EXP_FP8_ACT_SCALE = 1.0 / 16.0
_STEP_B3_NEXT_IN_FP8_ACT_SCALE = 1.0 / 32.0

_CHIP_B1_SUPPORTS_PRE_EXP_FP8 = (
    "pre_exp_fp8_act_scale" in inspect.signature(_run_chip_b1_vmem_core).parameters
)
_CHIP_B2_SUPPORTS_NEXT_IN_FP8 = (
    "next_in_fp8_act_scale" in inspect.signature(_run_chip_b2_vmem_core).parameters
)
_CHIP_B2_SUPPORTS_NEXT_IN_PACKED_I32 = bool(
    getattr(_bridges_w8, "CHIP_B2_SUPPORTS_NEXT_IN_PACKED_I32", False)
)
_MOE_SUPPORTS_X3D_FP8 = (
    "x_3d_fp8_scale" in inspect.signature(run_muse_sparse_experts_and_rs_from_vmem).parameters
)


def _resolve_decode_fp8_bridge_plan(
    *,
    use_3scope: bool,
    has_rpad: bool,
    use_3d_x: bool,
    rows: int = 64,
    r_pair: int,
    hidden: int,
    final_norm_only: bool,
    lhs_fp8_direct_gather: bool = False,
    pre_exp_fp8_act_scale: float | None = None,
    next_in_fp8_act_scale: float | None = None,
    b1_supports_fp8: bool = _CHIP_B1_SUPPORTS_PRE_EXP_FP8,
    b2_supports_fp8: bool = _CHIP_B2_SUPPORTS_NEXT_IN_FP8,
    b2_supports_packed_i32: bool = _CHIP_B2_SUPPORTS_NEXT_IN_PACKED_I32,
    moe_supports_fp8: bool = _MOE_SUPPORTS_X3D_FP8,
) -> tuple[float | None, float | None, bool]:
    """Resolve Lever 1 (``x_3d_buf``) & Lever 2 (``next_in_vmem``) FP8 scales and L2 layout.

    Returns ``(eff_l1, eff_l2, l2_packed_i32)``:
      - **3-scope (``B >= 256``, ``r_pair >= 32``)**: auto-enables L1 (``1/16``, ``r_pair % 16 == 0``)
        and either native 2D FP8 L2 (``1/32``, ``r_pair % 32 == 0``) or 3D packed ``(B, H // 512, 128)
        int32`` L2 (``1/32``, e.g. ``B=384 TP=16`` ``r_pair=48``) when bridge/MoE support is available.
      - **2-scope Step (c) (``has_rpad=True``, ``use_3d_x=True``)**:
        - L1 (``1/16``): auto-enabled for ``r_pair >= 32`` (``% 16 == 0``) only when MoE uses
          direct FP8 gather (``lhs_fp8_direct_gather=True``, avoiding BF16 dequant overhead);
          explicit positive scales are allowed whenever ``r_pair >= 32`` + support exist.
        - L2 (``1/32``): native 2D ``(B, H) fp8`` for ``r_pair >= 32`` (``% 32 == 0``, keeping
          2-slab XY + ``d2d2_qkv`` overlap), or 3D packed ``(B, H // 512, 128) int32`` for
          ``B >= 64`` & ``r_pair % 8 == 0`` (``H % 512 == 0``, e.g. ``r_pair in (8, 16)``) when
          ``b2_supports_packed_i32`` (``B <= 32`` stays BF16 since ``TP=8 B=32`` is latency-bound).
      - ``<= 0.0`` explicitly forces BF16; ``L61 FinalNorm`` (``final_norm_only=True``) always
        keeps ``next_in`` untouched BF16.
    """
    l1_supported = (
        use_3d_x
        and r_pair >= 32
        and (r_pair % 16 == 0)
        and b1_supports_fp8
        and moe_supports_fp8
        and (use_3scope or has_rpad)
    )
    if pre_exp_fp8_act_scale is None:
        eff_l1 = (
            _STEP_B3_PRE_EXP_FP8_ACT_SCALE
            if (l1_supported and ((use_3scope and rows > 128) or lhs_fp8_direct_gather))
            else None
        )
    elif float(pre_exp_fp8_act_scale) <= 0.0:
        eff_l1 = None
    else:
        if not l1_supported:
            raise ValueError(
                "pre_exp_fp8_act_scale requires 3-scope or 2-scope Step (c) with "
                f"use_3d_x=True, r_pair>=32 (%16==0), and bridge/MoE FP8 support, got "
                f"use_3scope={use_3scope}, has_rpad={has_rpad}, use_3d_x={use_3d_x}, "
                f"r_pair={r_pair}, b1={b1_supports_fp8}, moe={moe_supports_fp8}"
            )
        eff_l1 = float(pre_exp_fp8_act_scale)

    if final_norm_only:
        if next_in_fp8_act_scale is not None and float(next_in_fp8_act_scale) > 0.0:
            raise ValueError("next_in_fp8_act_scale is not supported when final_norm_only=True")
        return eff_l1, None, False

    l2_native_ok = (
        r_pair >= 32
        and (r_pair % 32 == 0)
        and b2_supports_fp8
        and (use_3scope or (has_rpad and use_3d_x))
    )
    l2_packed_ok = (
        (not l2_native_ok)
        and use_3d_x
        and rows >= 64
        and r_pair >= 8
        and (r_pair % 8 == 0)
        and (hidden % 512 == 0)
        and b2_supports_fp8
        and b2_supports_packed_i32
        and (use_3scope or has_rpad)
    )
    l2_supported = l2_native_ok or l2_packed_ok

    if next_in_fp8_act_scale is None:
        eff_l2 = _STEP_B3_NEXT_IN_FP8_ACT_SCALE if l2_supported else None
    elif float(next_in_fp8_act_scale) <= 0.0:
        eff_l2 = None
    else:
        if not l2_supported:
            raise ValueError(
                "next_in_fp8_act_scale requires 3-scope (r_pair>=32 %32==0) or 2-scope Step (c) "
                f"(r_pair>=32 native FP8, or r_pair>=8 %8==0 with packed i32 bridge support), got "
                f"use_3scope={use_3scope}, has_rpad={has_rpad}, use_3d_x={use_3d_x}, "
                f"r_pair={r_pair}, b2={b2_supports_fp8}, b2_i32={b2_supports_packed_i32}"
            )
        eff_l2 = float(next_in_fp8_act_scale)

    return eff_l1, eff_l2, bool(eff_l2 is not None and l2_packed_ok)


def _resolve_step_b3_fp8_scales(
    *,
    use_3scope: bool,
    r_pair: int,
    final_norm_only: bool,
    pre_exp_fp8_act_scale: float | None,
    next_in_fp8_act_scale: float | None,
    b1_supports_fp8: bool = _CHIP_B1_SUPPORTS_PRE_EXP_FP8,
    b2_supports_fp8: bool = _CHIP_B2_SUPPORTS_NEXT_IN_FP8,
    moe_supports_fp8: bool = _MOE_SUPPORTS_X3D_FP8,
) -> tuple[float | None, float | None]:
    """Resolve 3-scope (B>=256, r_pair>=32) Lever 1 & Lever 2 FP8 dequant scales."""
    eff_l1, eff_l2, _ = _resolve_decode_fp8_bridge_plan(
        use_3scope=use_3scope,
        has_rpad=False,
        use_3d_x=True,
        rows=256,
        r_pair=r_pair,
        hidden=2 * _H,
        final_norm_only=final_norm_only,
        pre_exp_fp8_act_scale=pre_exp_fp8_act_scale,
        next_in_fp8_act_scale=next_in_fp8_act_scale,
        b1_supports_fp8=b1_supports_fp8,
        b2_supports_fp8=b2_supports_fp8,
        b2_supports_packed_i32=False,
        moe_supports_fp8=moe_supports_fp8,
    )
    return eff_l1, eff_l2


def _slice_pair_hbm_ref(hbm_ref, *, pair_cols: int, side):
    """Zero-copy slice replicated pair weights ``(..., 2 * pair_cols)`` to ``side``."""
    from jax.experimental import pallas as pl

    if hbm_ref.shape[1] == 2 * pair_cols:
        return hbm_ref.at[:, pl.ds(pl.multiple_of(side * pair_cols, 128), pair_cols)]
    return hbm_ref


@functools.lru_cache(maxsize=1)
def _rpa_quest_uses_4d_slots() -> bool:
    """Return True when ``rpa_v3_decode_fast`` uses 4D ``(n_kmm_slots, ...)`` Quest KMM."""
    import inspect
    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as _rpa_fast

    try:
        src = inspect.getsource(_rpa_fast._run_rpad_vmem_core)
    except Exception:
        return False
    return "quest_kmm_vmem_ref.shape[2]" in src


@functools.lru_cache(maxsize=1)
def _rpa_quest_single_slot_ok() -> bool:
    """Return True when ``rpa_v3_decode_fast`` runs ring Quest KMM from one DMA slot."""
    import inspect
    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as _rpa_fast

    try:
        src = inspect.getsource(_rpa_fast._run_rpad_vmem_core)
    except Exception:
        return False
    return "quest_kmm_vmem_ref.shape[0]" in src


def _quest_n_kmm_slots(rpa_cfg) -> int:
    """Return Quest KMM DMA slot count matching ``rpa_v3_decode_fast``."""
    if not _rpa_quest_uses_4d_slots():
        return 1
    sh_grp = rpa_cfg.shared_group_size or (16 if rpa_cfg.loop_kind == "shared16" else 0)
    return 1 if sh_grp > 0 else 2


def _need_outer_quest_sem(
    *,
    world_size: int,
    rpa_num_slots: int,
    rpa_skip_kv_write: bool,
    has_quest: bool,
    quest_sem_slots: int,
    max_aliased_sems: int = 8,
    base_off: int = 0,
) -> bool:
    """Return True when Quest DMA semaphores must be allocated in ``outer_rpad_meta``."""
    if not has_quest or quest_sem_slots <= 0:
        return False
    if world_size == 8:
        return True
    sem_off = base_off + rpa_num_slots + (0 if rpa_skip_kv_write else 1)
    return (sem_off + quest_sem_slots) > max_aliased_sems


def _resolve_quest_rpad_plan(
    k_summary: jax.Array | None,
    *,
    rpa_cfg,
    sliding_window: int | None,
    pages_per_seq: int,
    max_num_seqs: int,
    smem_words: int,
    extra_smem_words: int = 0,
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
    pg_in_hbm: bool = False,
    allow_dual_kmm_d2_large_b: bool = False,
) -> dict:
    """Validate optional Quest ``k_summary`` and resolve SMEM offset + VMEM shapes."""
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import align_to

    k_sum_in = (
        k_summary[:, None, :]
        if (k_summary is not None and k_summary.ndim == 2)
        else k_summary
    )
    sh_grp = rpa_cfg.shared_group_size or (16 if rpa_cfg.loop_kind == "shared16" else 0)
    quest_top_k = int(getattr(rpa_cfg, "quest_top_k", 0) or 0)
    has_quest = (
        k_sum_in is not None
        and k_sum_in.ndim == 3
        and k_sum_in.shape[-1] == 256
        and quest_top_k > 0
        and sliding_window is None
        and pages_per_seq > quest_top_k
        and pages_per_seq <= 1024
        and (rpa_cfg.loop_kind == "ring4k" or sh_grp > 0)
    )
    quest_buf_pg = align_to(pages_per_seq, 128) if has_quest else 0
    use_quest_sub = (
        has_quest
        and bool(getattr(rpa_cfg, "quest_subpage", False))
        and (k_sum_in.shape[1] == 4)
        and (kv_pack_bd4 or kv_pack_dense2)
        and (quest_buf_pg * 4 <= 4096)
    )
    q_smem_mult = 4 if use_quest_sub else 1
    quest_smem_base = smem_words
    if has_quest:
        base_q_smem = quest_top_k if sh_grp > 0 else max_num_seqs * quest_top_k
        q_smem_words = base_q_smem * q_smem_mult
        pg_smem_words = 0 if pg_in_hbm else max_num_seqs * pages_per_seq
        if (
            pg_smem_words + extra_smem_words + smem_words + q_smem_words
        ) * 4 > 960 * 1024:
            if (
                use_quest_sub
                and (
                    pg_smem_words
                    + extra_smem_words
                    + smem_words
                    + base_q_smem
                ) * 4 <= 960 * 1024
            ):
                use_quest_sub = False
                q_smem_mult = 1
                smem_words += base_q_smem
            else:
                has_quest = False
                use_quest_sub = False
                q_smem_mult = 1
        else:
            smem_words += q_smem_words
    if not has_quest:
        return dict(
            has_quest=False,
            k_sum_in=None,
            n_kmm_slots=0,
            quest_smem_base=quest_smem_base,
            smem_words=smem_words,
            quest_vmem_shapes=(),
        )
    vmem = pltpu.VMEM
    use_4d = _rpa_quest_uses_4d_slots()
    # n_sub > 1 slots are n_sub x larger (1 MiB at 512 pages): keep SH64 and D2 B>=384
    # (which hits 63.30M in K=2 unless opted in) on 1 slot when 1-slot ring Quest is supported.
    one_slot = sh_grp > 0 or (
        k_sum_in.shape[1] > 1
        and kv_pack_dense2
        and max_num_seqs >= 384
        and (not allow_dual_kmm_d2_large_b)
        and _rpa_quest_single_slot_ok()
    )
    n_kmm_slots = (1 if one_slot else 2) if use_4d else 1
    kmm_shape = (
        (n_kmm_slots, quest_buf_pg, k_sum_in.shape[1], 256)
        if use_4d
        else (quest_buf_pg, k_sum_in.shape[1], 256)
    )
    quest_vmem_shapes = (
        vmem(kmm_shape, k_sum_in.dtype),
        vmem((8, quest_buf_pg * q_smem_mult), jnp.float32),
        vmem((128 if use_quest_sub else 8, 128), jnp.int32),
    )
    return dict(
        has_quest=True,
        k_sum_in=k_sum_in,
        n_kmm_slots=n_kmm_slots,
        quest_smem_base=quest_smem_base,
        smem_words=smem_words,
        quest_vmem_shapes=quest_vmem_shapes,
    )


def resolve_step_c_pg_hbm_stride(
    plan: dict,
    *,
    max_num_seqs: int,
    pages_per_seq: int,
    interpret: bool = False,
) -> int:
    """Return 128-aligned SMEM group staging stride when large ``page_indices`` moves to HBM."""
    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import align_to

    cfg = plan["cfg"]
    total_pgs = max_num_seqs * pages_per_seq
    need_hbm = (
        (max_num_seqs >= 128 and total_pgs > 24_000)
        or (total_pgs > 75_000)
        or (max_num_seqs >= 512 and pages_per_seq >= 128)
    )
    sh_grp = cfg.shared_group_size or (16 if cfg.loop_kind == "shared16" else 0)
    swa_ok = cfg.loop_kind == "swabatch" and cfg.duo_sink_tokens == 0
    ring_ok = cfg.loop_kind == "ring4k" and cfg.ring_group_size > 1
    if (
        interpret
        or (not (ring_ok or sh_grp > 0 or swa_ok))
        or (not need_hbm)
        or (total_pgs % 128) != 0
    ):
        return 0
    span_seqs = max(
        8 if (plan.get("has_quest", False) or swa_ok) else 4,
        cfg.ring_group_size,
        cfg.priv_group_size,
        cfg.swabatch_group_size if swa_ok else 1,
    )
    stride = align_to(span_seqs * pages_per_seq + 256, 128)
    return stride if (total_pgs >= stride) else 0


def _alias_w_post_buf(w1_buf, *, w_mode: str):
    """Alias ``w_post_tp2`` ``(4096, 4096) fp8`` inside dead MoE ``w1_buf``."""
    if w_mode == "stream3_k2":
        raise ValueError("b1_moe_b2 aliasing requires 4096-col w1_buf (not stream3_k2)")
    if w1_buf.shape != (2, 512, 4096):
        raise ValueError(f"Expected w1_buf shape (2, 512, 4096), got {w1_buf.shape}")
    return w1_buf.bitcast(jnp.float8_e4m3fn).reshape((4096, 4096))


def _alias_b2_weights(
    w1_buf,
    w_pre_pair_buf,
    *,
    w_mode: str,
    qkv_cols: int,
    gate_cols: int,
):
    """Alias ``(w_post_tp2, w_qkv, w_gate)`` inside dead MoE + b1 weight buffers."""
    from jax.experimental import pallas as pl

    w_post_buf = _alias_w_post_buf(w1_buf, w_mode=w_mode)
    w_qkv_buf = w_pre_pair_buf.at[:, pl.ds(0, qkv_cols)]
    w_gate_buf = w_pre_pair_buf.at[:, pl.ds(qkv_cols, gate_cols)]
    return w_post_buf, w_qkv_buf, w_gate_buf


def _can_alias_scope1_rs_in_w1(
    w1_shape: tuple[int, ...],
    *,
    r_pair: int,
    interpret_mode: bool,
) -> bool:
    """Return True when Scope-1 ``rs1_a/b, rs2_a/b`` safely alias dead ``w1_buf[1]``.

    Requires ``r_pair >= 16`` (multiple of 16) so every row slice of
    ``w1_buf[1].bitcast(bf16)`` (``(1024, 4096)`` tiled ``(16, 128)(2, 1)``) stays
    tile-aligned and contiguous along the minor dimension (excludes ``r_pair == 8``
    such as ``TP=8 B=32`` / ``TP=16 B=64``).
    """
    return (
        (not interpret_mode)
        and (w1_shape == (2, 512, 4096))
        and (16 <= r_pair <= 128)
        and (r_pair % 16 == 0)
    )


def _unpack_scope1_b1_refs(
    b1_s1,
    w1_buf,
    *,
    world_size: int,
    r_pair: int,
    half: int,
    use_xy: bool,
    need_b1_exp_in: bool,
    interpret_mode: bool,
):
    """Unpack Scope-1 Bridge-1b refs, aliasing dead ``rs1/rs2`` inside ``w1_buf[1]`` when safe."""
    from jax.experimental import pallas as pl

    w_router_buf = b1_s1[0]
    if _can_alias_scope1_rs_in_w1(
        w1_buf.shape, r_pair=r_pair, interpret_mode=interpret_mode
    ):
        # Stage-1 RS runs after the B1 entry barrier and waits on all sends/recvs before
        # _during_ag_exp_ici touches w1_buf; wo_buf only occupies w1_buf[0] (or w2_buf).
        w1_rs = w1_buf.at[1].bitcast(jnp.bfloat16)
        two_pair = 2 * r_pair
        four_pair = 4 * r_pair
        if use_xy:
            q_cols = half // 2
            rs1_a = w1_rs.at[pl.ds(0, two_pair), pl.ds(0, q_cols)]
            rs1_b = w1_rs.at[pl.ds(two_pair, two_pair), pl.ds(0, q_cols)]
            rs2_a = w1_rs.at[pl.ds(2 * two_pair, r_pair), pl.ds(0, q_cols)]
            rs2_b = w1_rs.at[pl.ds(2 * two_pair + r_pair, r_pair), pl.ds(0, q_cols)]
        else:
            r1a_r = four_pair if world_size == 16 else 8
            r1a_c = half if world_size == 16 else 128
            rs1_a = w1_rs.at[pl.ds(0, r1a_r), pl.ds(0, r1a_c)]
            rs1_b = w1_rs.at[pl.ds(r1a_r, two_pair), pl.ds(0, half)]
            rs2_a = w1_rs.at[pl.ds(r1a_r + two_pair, r_pair), pl.ds(0, half)]
            r2b_r = r_pair if r_pair == 8 else 8
            r2b_c = half if r_pair == 8 else 128
            rs2_b = w1_rs.at[pl.ds(r1a_r + two_pair + r_pair, r2b_r), pl.ds(0, r2b_c)]
        reuse_sq_pair = (not interpret_mode) and (r_pair != 8)
        b1_ephem = (
            (
                rs1_a,
                rs1_b,
                rs2_a,
                rs2_b,
                b1_s1[1],
                b1_s1[2],
                b1_s1[3],
                b1_s1[4],
                b1_s1[1],
                b1_s1[5],
            )
            if reuse_sq_pair
            else (rs1_a, rs1_b, rs2_a, rs2_b, *b1_s1[1:7])
        )
        exp_in_s1 = (b1_s1[6] if reuse_sq_pair else b1_s1[7]) if need_b1_exp_in else None
        return w_router_buf, b1_ephem, exp_in_s1
    if (not interpret_mode) and (r_pair != 8):
        return (
            w_router_buf,
            (*b1_s1[1:9], b1_s1[5], b1_s1[9]),
            (b1_s1[10] if need_b1_exp_in else None),
        )
    return w_router_buf, b1_s1[1:11], (b1_s1[11] if need_b1_exp_in else None)


def _unpack_rpad_outer_meta(it, msc_outer, *, world_size: int, rpa_cfg, rpa_skip_kv_write: bool):
    """Unpack outer Step (c) RPAd metadata SMEM and DMA semaphores."""
    from jax.experimental import pallas as pl

    written_cnt_smem_ref = next(it)
    if world_size == 16:
        rpad_bkv_sems = msc_outer["rs_pair_ssem"].at[pl.ds(0, rpa_cfg.num_slots)]
        rpad_cache_write_sem = (
            None
            if rpa_skip_kv_write
            else msc_outer["rs_pair_ssem"].at[pl.ds(rpa_cfg.num_slots, 1)]
        )
    else:
        rpad_bkv_sems = next(it)
        rpad_cache_write_sem = None if rpa_skip_kv_write else next(it)
    return written_cnt_smem_ref, rpad_bkv_sems, rpad_cache_write_sem


def _unpack_rpad_scope_refs(
    s_it,
    *,
    rpa_skip_kv_write: bool,
    rpa_kv_pack_dense2: bool,
    rpa_kv_pack_bd4: bool,
    rpa_cfg,
    rpa_use_grp_vec: bool,
    has_short_full: bool = False,
) -> tuple:
    """Unpack Scope 2 / Scope 3 RPAd VMEM buffers from a scoped ref iterator."""
    rpad_q_vmem = next(s_it)
    rpad_kv_vmem = None if rpa_skip_kv_write else next(s_it)
    rpad_gate_vmem = next(s_it)
    bkv_vmem_ref = next(s_it)
    state_vmem_ref = next(s_it)
    o_vmem_ref = next(s_it)
    kv_write_vmem_ref = (
        next(s_it)
        if ((rpa_kv_pack_dense2 or rpa_kv_pack_bd4) and not rpa_skip_kv_write)
        else None
    )
    init_sv_vmem_ref = (
        next(s_it)
        if (getattr(rpa_cfg, "hoist_new_kv", False) or rpa_use_grp_vec or has_short_full)
        else None
    )
    return (
        rpad_q_vmem,
        rpad_kv_vmem,
        rpad_gate_vmem,
        bkv_vmem_ref,
        state_vmem_ref,
        o_vmem_ref,
        kv_write_vmem_ref,
        init_sv_vmem_ref,
    )


def _unpack_rpad_quest_refs(s_it, *, has_quest: bool) -> tuple:
    """Unpack trailing optional Quest VMEM buffers appended at the end of RPAd Scope 2."""
    if not has_quest:
        return (None, None, None)
    return (next(s_it), next(s_it), next(s_it))


def _unpack_rpad_quest_sem(
    it,
    msc_outer,
    *,
    world_size: int,
    rpa_num_slots: int,
    rpa_skip_kv_write: bool,
    has_quest: bool,
    quest_sem_slots: int = 1,
):
    """Unpack or alias the Quest ``k_summary`` DMA semaphore."""
    if not has_quest or quest_sem_slots <= 0:
        return None
    if world_size == 16:
        sem_off = rpa_num_slots + (0 if rpa_skip_kv_write else 1)
        rs_ssem = msc_outer["rs_pair_ssem"]
        if (sem_off + quest_sem_slots) <= int(rs_ssem.shape[0]):
            from jax.experimental import pallas as pl

            return rs_ssem.at[pl.ds(sem_off, quest_sem_slots)]
    return next(it)


def _prepare_rpad_dmas_maybe_short(
    *,
    kv_lens_ref,
    page_indices_ref,
    cu_q_lens_ref,
    cu_kv_lens_ref,
    distribution_ref,
    kv_cache_hbm_ref,
    bkv_vmem_ref,
    bkv_sems,
    sliding_window: int | None,
    cfg,
    one_block_per_seq: bool,
    kv_pack_dense2: bool,
    kv_pack_bd4: bool,
    interpret_mode: bool,
    b_tokens: int,
    init_sv_vmem_ref,
    use_grp_vec: bool,
    short_cfg=None,
    short_cap_tokens: int = 0,
    short_meta_smem=None,
    skip_kv_write: bool = True,
    swa_compact_w_pg: int | None = None,
    swa_hoist_smem=None,
    ful_hoist_smem=None,
):
    """Pre-start RPAd DMAs, branching in-kernel to ``short_cfg`` when active full-attn KV fits."""
    from jax import lax
    from jax.experimental import pallas as pl
    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
        prepare_and_start_rpad_dmas,
    )

    if short_cfg is None:
        return prepare_and_start_rpad_dmas(
            kv_lens_ref=kv_lens_ref,
            page_indices_ref=page_indices_ref,
            cu_q_lens_ref=cu_q_lens_ref,
            cu_kv_lens_ref=cu_kv_lens_ref,
            distribution_ref=distribution_ref,
            kv_cache_hbm_ref=kv_cache_hbm_ref,
            bkv_vmem_ref=bkv_vmem_ref,
            bkv_sems=bkv_sems,
            sliding_window=sliding_window,
            cfg=cfg,
            one_block_per_seq=one_block_per_seq,
            decode_query_size=1,
            kv_pack_dense2=kv_pack_dense2,
            interpret_mode=interpret_mode,
            b_tokens=b_tokens,
            init_sv_vmem_ref=init_sv_vmem_ref,
            use_grp_vec=use_grp_vec,
            kv_pack_bd4=kv_pack_bd4,
            swa_compact_w_pg=swa_compact_w_pg,
            swa_hoist_smem=swa_hoist_smem,
            ful_hoist_smem=ful_hoist_smem,
        )

    max_num_seqs = kv_lens_ref.shape[0]
    n_act = jnp.clip(distribution_ref[0], 0, max_num_seqs)
    max_kvl = lax.fori_loop(
        0,
        n_act,
        lambda s_i, mx: jnp.maximum(
            mx,
            jnp.where(
                (cu_q_lens_ref[s_i + 1] - cu_q_lens_ref[s_i]) > 0,
                kv_lens_ref[s_i],
                jnp.int32(0),
            ),
        ),
        jnp.int32(0),
    )
    kvl_thresh = jnp.int32(short_cap_tokens + (1 if skip_kv_write else 0))
    is_short = max_kvl <= kvl_thresh
    short_meta_smem[0] = jnp.where(is_short, jnp.int32(1), jnp.int32(0))

    @pl.when(is_short)
    def _prestart_short():
        pre_s = prepare_and_start_rpad_dmas(
            kv_lens_ref=kv_lens_ref,
            page_indices_ref=page_indices_ref,
            cu_q_lens_ref=cu_q_lens_ref,
            cu_kv_lens_ref=cu_kv_lens_ref,
            distribution_ref=distribution_ref,
            kv_cache_hbm_ref=kv_cache_hbm_ref,
            bkv_vmem_ref=bkv_vmem_ref,
            bkv_sems=bkv_sems,
            sliding_window=None,
            cfg=short_cfg,
            one_block_per_seq=True,
            decode_query_size=1,
            kv_pack_dense2=kv_pack_dense2,
            interpret_mode=interpret_mode,
            b_tokens=b_tokens,
            init_sv_vmem_ref=init_sv_vmem_ref,
            use_grp_vec=True,
            kv_pack_bd4=kv_pack_bd4,
            ful_hoist_smem=ful_hoist_smem,
        )
        short_meta_smem[1] = pre_s[0].astype(jnp.int32)
        short_meta_smem[2] = pre_s[1].astype(jnp.int32)
        short_meta_smem[3] = jnp.where(pre_s[2], jnp.int32(1), jnp.int32(0))

    if one_block_per_seq:
        @pl.when(~is_short)
        def _prestart_long():
            prepare_and_start_rpad_dmas(
                kv_lens_ref=kv_lens_ref,
                page_indices_ref=page_indices_ref,
                cu_q_lens_ref=cu_q_lens_ref,
                cu_kv_lens_ref=cu_kv_lens_ref,
                distribution_ref=distribution_ref,
                kv_cache_hbm_ref=kv_cache_hbm_ref,
                bkv_vmem_ref=bkv_vmem_ref,
                bkv_sems=bkv_sems,
                sliding_window=sliding_window,
                cfg=cfg,
                one_block_per_seq=one_block_per_seq,
                decode_query_size=1,
                kv_pack_dense2=kv_pack_dense2,
                interpret_mode=interpret_mode,
                b_tokens=b_tokens,
                init_sv_vmem_ref=init_sv_vmem_ref,
                use_grp_vec=use_grp_vec,
                kv_pack_bd4=kv_pack_bd4,
                swa_compact_w_pg=swa_compact_w_pg,
                swa_hoist_smem=swa_hoist_smem,
                ful_hoist_smem=ful_hoist_smem,
            )

        return ()
    return None


def _run_rpad_vmem_maybe_short(
    *,
    kv_lens_ref,
    page_indices_ref,
    cu_q_lens_ref,
    cu_kv_lens_ref,
    distribution_ref,
    q_vmem_ref,
    kv_merged_vmem_ref,
    gate_vmem_ref,
    kv_cache_hbm_ref,
    o_out_vmem_ref,
    updated_kv_cache_hbm_ref,
    bkv_vmem_ref,
    state_vmem_ref,
    o_vmem_ref,
    kv_write_vmem_ref,
    init_sv_vmem_ref,
    written_cnt_smem_ref,
    bkv_sems,
    cache_write_sem,
    sm_scale: float,
    sliding_window: int | None,
    k_scale: float | None,
    v_scale: float | None,
    cfg,
    one_block_per_seq: bool,
    out_norm_eps: float,
    kv_pack_dense2: bool,
    kv_pack_bd4: bool,
    interpret_mode: bool,
    prestarted_bkv_state,
    use_grp_vec: bool,
    skip_kv_write: bool,
    short_cfg=None,
    short_meta_smem=None,
    k_summary_hbm_ref=None,
    quest_kmm_vmem_ref=None,
    quest_sc_vmem_ref=None,
    quest_words_vmem_ref=None,
    quest_dma_sem=None,
    quest_smem_base: int = 0,
    pg_hbm_buf=None,
    pg_hbm_meta=None,
    pg_hbm_sem=None,
    swa_compact_w_pg: int | None = None,
    swa_hoist_smem=None,
    ful_hoist_smem=None,
    reset_pg_hbm_meta: bool = True,
    cache_ful_sched: bool = False,
    ful_sched_meta_off: int | None = None,
) -> None:
    """Execute VMEM RPAd core, dispatching in-kernel to ``short_cfg`` when active KV fits."""
    from jax.experimental import pallas as pl
    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import _run_rpad_vmem_core

    quest_kw = (
        dict(
            k_summary_hbm_ref=k_summary_hbm_ref,
            quest_kmm_vmem_ref=quest_kmm_vmem_ref,
            quest_sc_vmem_ref=quest_sc_vmem_ref,
            quest_words_vmem_ref=quest_words_vmem_ref,
            quest_dma_sem=quest_dma_sem,
            quest_smem_base=quest_smem_base,
        )
        if (
            k_summary_hbm_ref is not None
            and quest_kmm_vmem_ref is not None
            and quest_sc_vmem_ref is not None
            and quest_words_vmem_ref is not None
            and quest_dma_sem is not None
        )
        else {}
    )
    pg_hbm_kw = (
        dict(pg_hbm_buf=pg_hbm_buf, pg_hbm_meta=pg_hbm_meta, pg_hbm_sem=pg_hbm_sem)
        if pg_hbm_buf is not None
        else {}
    )
    common_kw = dict(
        kv_lens_ref=kv_lens_ref,
        page_indices_ref=page_indices_ref,
        cu_q_lens_ref=cu_q_lens_ref,
        cu_kv_lens_ref=cu_kv_lens_ref,
        distribution_ref=distribution_ref,
        q_vmem_ref=q_vmem_ref,
        kv_merged_vmem_ref=kv_merged_vmem_ref,
        gate_vmem_ref=gate_vmem_ref,
        kv_cache_hbm_ref=kv_cache_hbm_ref,
        o_out_vmem_ref=o_out_vmem_ref,
        updated_kv_cache_hbm_ref=updated_kv_cache_hbm_ref,
        bkv_vmem_ref=bkv_vmem_ref,
        state_vmem_ref=state_vmem_ref,
        o_vmem_ref=o_vmem_ref,
        kv_write_vmem_ref=kv_write_vmem_ref,
        init_sv_vmem_ref=init_sv_vmem_ref,
        written_cnt_smem_ref=written_cnt_smem_ref,
        bkv_sems=bkv_sems,
        cache_write_sem=cache_write_sem,
        sm_scale=sm_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        decode_query_size=1,
        in_kernel_pack2=True,
        has_gate=True,
        out_norm_eps=out_norm_eps,
        kv_pack_dense2=kv_pack_dense2,
        interpret_mode=interpret_mode,
        skip_kv_write=skip_kv_write,
        kv_pack_bd4=kv_pack_bd4,
    )
    if short_cfg is None:
        _run_rpad_vmem_core(
            **common_kw,
            sliding_window=sliding_window,
            cfg=cfg,
            one_block_per_seq=one_block_per_seq,
            prestarted_bkv_state=prestarted_bkv_state,
            use_grp_vec=use_grp_vec,
            swa_compact_w_pg=swa_compact_w_pg,
            swa_hoist_smem=swa_hoist_smem,
            ful_hoist_smem=ful_hoist_smem,
            reset_pg_hbm_meta=reset_pg_hbm_meta,
            cache_ful_sched=cache_ful_sched,
            ful_sched_meta_off=ful_sched_meta_off,
            **quest_kw,
            **pg_hbm_kw,
        )
        return

    is_short = short_meta_smem[0] != jnp.int32(0)

    @pl.when(is_short)
    def _run_short():
        pre_s = (
            short_meta_smem[1],
            short_meta_smem[2],
            short_meta_smem[3] != jnp.int32(0),
        )
        eff_short_cfg = (
            dataclasses.replace(short_cfg, quest_top_k=0)
            if getattr(short_cfg, "quest_top_k", 0)
            else short_cfg
        )
        _run_rpad_vmem_core(
            **common_kw,
            sliding_window=None,
            cfg=eff_short_cfg,
            one_block_per_seq=True,
            prestarted_bkv_state=pre_s,
            use_grp_vec=True,
            ful_hoist_smem=ful_hoist_smem,
        )

    @pl.when(~is_short)
    def _run_long():
        _run_rpad_vmem_core(
            **common_kw,
            sliding_window=sliding_window,
            cfg=cfg,
            one_block_per_seq=one_block_per_seq,
            prestarted_bkv_state=prestarted_bkv_state,
            use_grp_vec=use_grp_vec,
            swa_compact_w_pg=swa_compact_w_pg,
            swa_hoist_smem=swa_hoist_smem,
            ful_hoist_smem=ful_hoist_smem,
            reset_pg_hbm_meta=reset_pg_hbm_meta,
            cache_ful_sched=cache_ful_sched,
            ful_sched_meta_off=ful_sched_meta_off,
            **quest_kw,
            **pg_hbm_kw,
        )


def _b1_moe_b2_chip_sharded_impl(
    all_refs,
    *,
    world_size: int,
    scale_block: int,
    num_replicas: int,
    sharded_moe_in: bool,
    replica_cost_mode: str,
    ep_axis_name: str,
    pa_eps: float,
    pre_ff_eps: float,
    pre_ff_scale_input: bool,
    router_multiplier: float,
    pre_exp_eps: float,
    pre_exp_scale_input: bool,
    post_ff_eps: float,
    post_ff_scale_input: bool,
    next_in_eps: float,
    next_in_scale_input: bool,
    fuse_qkv_epi: bool,
    qkv_norm_eps: float,
    query_scale: float,
    k_scale: float,
    v_scale: float,
    has_rope: bool,
    cfg: SparseDecodeConfig,
    has_spec_slot_arg: bool,
    has_free_params_arg: bool,
    interpret_mode: bool,
    alias_mate_recv: bool,
    has_rpad: bool,
    # RPAd options (used only when has_rpad=True).
    rpa_sm_scale: float = 1.0,
    rpa_sliding_window: int | None = None,
    rpa_k_scale: float | None = None,
    rpa_v_scale: float | None = None,
    rpa_out_norm_eps: float = 1e-5,
    rpa_cfg=None,
    rpa_one_block_per_seq: bool = True,
    rpa_kv_pack_dense2: bool = False,
    rpa_kv_pack_bd4: bool = False,
    rpa_use_grp_vec: bool = False,
    rpa_skip_kv_write: bool = False,
    rpa_short_cfg=None,
    rpa_short_cap_tokens: int = 0,
    rpa_short_meta_off: int = 0,
    rpa_has_quest: bool = False,
    rpa_quest_smem_base: int = 0,
    step_c_moe_is_scope1: tuple[bool, ...] = (),
    step_c_n_moe_outer: int = 0,
    step_c_n_moe_scope1: int = 0,
    step_c_n_b1_scope1: int = 0,
    step_c_scope1_shapes: tuple = (),
    step_c_scope2_shapes: tuple = (),
    step_b3_n_moe_outer: int = 0,
    step_b3_moe_scope_tier: tuple[int, ...] = (),
    step_b3_s12_shapes: tuple = (),
    step_b3_scope1_shapes: tuple = (),
    step_b3_scope2_shapes: tuple = (),
    step_b3_scope3_shapes: tuple = (),
    step_b3_hoist_w_pre: bool = False,
    step_b3_hoist_w_gate: bool = False,
    alias_b3_s1_in_w1: bool = False,
    use_3scope: bool = False,
    split_b2_rpad: bool = False,
    final_norm_only: bool = False,
    pre_exp_fp8_act_scale: float | None = None,
    next_in_fp8_act_scale: float | None = None,
    scoped_2s_l2: bool = False,
) -> None:
    """Shared Pallas kernel body for Step (b), Step (c) (``+ RPAd``), and fused L61 Final Norm."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    it = iter(all_refs)
    # Scalar prefetch.
    rank_ref = next(it)
    replica_meta_ref = next(it) if num_replicas > 0 else None
    spec_slot_ref = next(it) if has_spec_slot_arg else None
    free_params_ref = next(it) if has_free_params_arg else None
    if has_rpad:
        kv_lens_ref = next(it)
        page_indices_ref = next(it)
        cu_q_lens_ref = next(it)
        cu_kv_lens_ref = next(it)
        distribution_ref = next(it)
    else:
        kv_lens_ref = page_indices_ref = cu_q_lens_ref = None
        cu_kv_lens_ref = distribution_ref = None

    # Bridge 1b inputs.
    stream_chip_hbm = next(it)
    gated_ref = next(it)
    wo_hbm = next(it)
    wo_scale_ref = next(it)
    pa_alpha_ref = next(it)
    pa_beta_ref = next(it)
    pre_ff_gain_ref = next(it)
    w_pre_pair_hbm = next(it)
    w_pre_pair_scale_ref = next(it)
    w_router_hbm = next(it)
    pre_exp_gain_ref = next(it)

    # MoE inputs.
    bias_ref = next(it)
    w1_ref = next(it)
    s1_ref = next(it)
    w2_ref = next(it)
    s2_ref = next(it)
    post_exp_norm_ref = next(it)
    if num_replicas > 0:
        rep_w1_ref = next(it)
        rep_s1_ref = next(it)
        rep_w2_ref = next(it)
        rep_s2_ref = next(it)
    else:
        rep_w1_ref = rep_s1_ref = rep_w2_ref = rep_s2_ref = None

    # Bridge 2b / L61 Final Norm inputs.
    w_post_hbm = next(it)
    s_post_ref = next(it)
    post_ff_gain_ref = next(it)
    pf_alpha_ref = next(it)
    pf_beta_ref = next(it)
    next_in_gain_ref = next(it)
    if not final_norm_only:
        next_w_qkv_hbm = next(it)
        next_s_qkv_ref = next(it)
        next_w_gate_hbm = next(it)
        next_s_gate_ref = next(it)
        cos_sin_ref = next(it) if has_rope else None
    else:
        next_w_qkv_hbm = next_s_qkv_ref = None
        next_w_gate_hbm = next_s_gate_ref = cos_sin_ref = None
    kv_cache_hbm_ref = next(it) if has_rpad else None
    k_summary_hbm_ref = next(it) if (has_rpad and rpa_has_quest) else None

    # Outputs.
    if final_norm_only:
        out_hidden_ref = next(it)
        out_stream_chip_hbm = out_hidden_ref
        out_qkv_or_q_ref = out_kv_or_gate_ref = out_gate_epi_ref = None
        out_gated_ref = out_kv_cache_hbm_ref = out_kv_merged_ref = None
    elif has_rpad:
        out_stream_chip_hbm = next(it)
        out_gated_ref = next(it)
        if rpa_skip_kv_write:
            out_kv_merged_ref = next(it)
            out_kv_cache_hbm_ref = None
        else:
            out_kv_cache_hbm_ref = next(it)
            out_kv_merged_ref = None
        out_qkv_or_q_ref = out_kv_or_gate_ref = out_gate_epi_ref = None
        out_hidden_ref = None
    else:
        out_stream_chip_hbm = next(it)
        out_qkv_or_q_ref = next(it)
        out_kv_or_gate_ref = next(it)
        out_gate_epi_ref = next(it) if fuse_qkv_epi else None
        out_gated_ref = out_kv_cache_hbm_ref = out_kv_merged_ref = None
        out_hidden_ref = None

    rows = gated_ref.shape[0]
    o_in = gated_ref.shape[1]
    r_pair = stream_chip_hbm.shape[0]
    rows_per_rank = rows // world_size
    hidden = wo_hbm.shape[1]
    half = hidden // 2
    qkv_cols = 0 if final_norm_only else next_w_qkv_hbm.shape[1]
    gate_cols = 0 if final_norm_only else next_w_gate_hbm.shape[1]
    n_chips = world_size // 2
    use_xy = world_size == 8 and r_pair >= 16
    use_3d_x = cfg.row_mode != "dense"
    need_b1_exp_in = (not use_3d_x) and (interpret_mode or not sharded_moe_in)

    me = rank_ref[0]
    side = me & jnp.int32(1)
    pre_pair_cols = (
        w_pre_pair_hbm.shape[1] // 2
        if w_pre_pair_hbm.shape[1] == _H
        else w_pre_pair_hbm.shape[1]
    )
    w_pre_pair_hbm = _slice_pair_hbm_ref(
        w_pre_pair_hbm, pair_cols=pre_pair_cols, side=side
    )
    post_cols = (
        w_post_hbm.shape[1] // 2
        if w_post_hbm.shape[1] == 2 * _H
        else w_post_hbm.shape[1]
    )
    w_post_hbm = _slice_pair_hbm_ref(w_post_hbm, pair_cols=post_cols, side=side)
    w1_u32 = w1_ref if w1_ref.dtype == jnp.uint32 else w1_ref.bitcast(jnp.uint32)
    w2_u32 = w2_ref if w2_ref.dtype == jnp.uint32 else w2_ref.bitcast(jnp.uint32)
    rep_w1_u32 = (
        (rep_w1_ref if rep_w1_ref.dtype == jnp.uint32 else rep_w1_ref.bitcast(jnp.uint32))
        if num_replicas > 0
        else None
    )
    rep_w2_u32 = (
        (rep_w2_ref if rep_w2_ref.dtype == jnp.uint32 else rep_w2_ref.bitcast(jnp.uint32))
        if num_replicas > 0
        else None
    )

    def _unpack_sems(cur_it, *, rs_pair_ssem, rs_chip_ssem, fan_send_sem) -> dict:
        w_pre_sem = next(cur_it)
        w_router_sem = next(cur_it)
        s_in_sem = next(cur_it)
        s_out_sem = next(cur_it)
        if sharded_moe_in or world_size == 8:
            w_post_sem = next(cur_it)
            w_qkv_sem = next(cur_it)
            w_gate_sem = next(cur_it)
        else:
            w_post_sem, w_qkv_sem, w_gate_sem = w_pre_sem, w_router_sem, s_in_sem
        c1a_send = next(cur_it)
        c1a_recv = next(cur_it)
        rs1_send = next(cur_it)
        rs1_recv = next(cur_it)
        if use_xy:
            rs2_send = next(cur_it)
            rs2_recv = next(cur_it)
        else:
            rs2_send, rs2_recv = rs1_send, rs1_recv
        rs3_send, rs3_recv = rs1_send, rs1_recv
        if sharded_moe_in or world_size == 8:
            c1c_send = next(cur_it)
            c1c_recv = next(cur_it)
            pre_send = next(cur_it)
            pre_recv = next(cur_it)
            ag_exp_d2d_send = next(cur_it)
            ag_exp_d2d_recv = next(cur_it)
            ag_exp_recv = next(cur_it)
            ag_log_recv = next(cur_it)
        else:
            c1c_send, c1c_recv = c1a_send, c1a_recv
            pre_send, pre_recv = rs1_send, rs1_recv
            ag_exp_d2d_send, ag_exp_d2d_recv = c1a_send, c1a_recv
            ag_exp_recv = fan_send_sem.at[pl.ds(0, n_chips - 1)]
            ag_log_recv = next(cur_it)
        if rs_pair_ssem is not None:
            ag_exp_send = rs_pair_ssem
            ag_log_send = rs_chip_ssem
        else:
            ag_exp_send = next(cur_it)
            ag_log_send = next(cur_it)
        return dict(
            w_pre_sem=w_pre_sem, w_router_sem=w_router_sem, s_in_sem=s_in_sem, s_out_sem=s_out_sem,
            w_post_sem=w_post_sem, w_qkv_sem=w_qkv_sem, w_gate_sem=w_gate_sem,
            c1a_send=c1a_send, c1a_recv=c1a_recv, rs1_send=rs1_send, rs1_recv=rs1_recv,
            rs2_send=rs2_send, rs2_recv=rs2_recv, rs3_send=rs3_send, rs3_recv=rs3_recv,
            c1c_send=c1c_send, c1c_recv=c1c_recv, pre_send=pre_send, pre_recv=pre_recv,
            ag_exp_d2d_send=ag_exp_d2d_send, ag_exp_d2d_recv=ag_exp_d2d_recv,
            ag_exp_send=ag_exp_send, ag_exp_recv=ag_exp_recv,
            ag_log_send=ag_log_send, ag_log_recv=ag_log_recv,
        )

    def _run_stage1_4_b1_moe(
        *,
        msc: dict,
        w_pre_core_buf,
        wo_buf,
        w_router_buf,
        s_buf,
        send_half,
        mate_recv,
        own_half,
        b1_ephem: tuple,
        my_pair_bf16,
        recv_pair_bf16,
        ffn_pair_buf,
        exp_3d_buf,
        moe_dst_vmem,
        expert_in_vmem,
        w_post_buf,
        w_qkv_buf,
        w_gate_buf,
        sems: dict,
    ) -> None:
        (
            rs1_a_or_z_recv,
            rs1_b_or_y_recv,
            rs2_a_or_x_recv,
            rs2_b_recv,
            sq_pair_pa_buf,
            router_pair_buf,
            pre_my_half,
            pre_mate_half,
            sq_pair_pre_buf,
            logits_vmem,
        ) = b1_ephem
        plan_holder = []

        def _during_ag_exp_ici() -> None:
            plan_res = plan_and_prime_muse_sparse_from_vmem(
                me,
                logits_vmem,
                bias_ref,
                post_exp_norm_ref,
                w1_u32,
                s1_ref,
                w2_u32,
                s2_ref,
                d_scratch=msc["d_scratch"],
                r_scratch=msc["r_scratch"],
                w1_buf=msc["w1_buf"],
                s1_buf=msc["s1_buf"],
                w2_buf=msc["w2_buf"],
                s2_buf=msc["s2_buf"],
                w1_sem=msc["w1_sem"],
                w2_sem=msc["w2_sem"],
                misc_sem=msc["misc_sem"],
                gain_f32_buf=msc["gain_f32_buf"],
                accum_3d=msc["accum_3d"],
                io_3d_buf=msc["io_3d_buf"],
                accum_2d=msc["accum_2d"],
                rep_w1_u32=rep_w1_u32,
                rep_s1_ref=rep_s1_ref,
                rep_w2_u32=rep_w2_u32,
                rep_s2_ref=rep_s2_ref,
                replica_meta_ref=replica_meta_ref,
                owner_load_smem=msc["owner_load_smem"],
                moved_flag_smem=msc["moved_flag_smem"],
                local_suppress_smem=msc["local_suppress_smem"],
                holder_slot_expert_smem=msc["holder_slot_expert_smem"],
                holder_cand_smem=msc["holder_cand_smem"],
                spec_slot_ref=spec_slot_ref,
                free_params_ref=free_params_ref,
                ep=world_size,
                batch_size=rows,
                scale_block=scale_block,
                num_replicas=num_replicas,
                replica_cost_mode=replica_cost_mode,
                cfg=cfg,
                zero_and_pack=(r_pair == 8),
            )
            plan_holder.append(plan_res)

        def _during_ag_exp_d2d2() -> None:
            zero_and_pack_muse_sparse_from_vmem(
                plan_holder[0],
                r_scratch=msc["r_scratch"],
                accum_3d=msc["accum_3d"],
                io_3d_buf=msc["io_3d_buf"],
                accum_2d=msc["accum_2d"],
                batch_size=rows,
                cfg=cfg,
            )

        _run_chip_b1_vmem_core(
            stream_chip_hbm,
            gated_ref,
            wo_hbm,
            wo_scale_ref,
            pa_alpha_ref,
            pa_beta_ref,
            pre_ff_gain_ref,
            w_pre_pair_hbm,
            w_pre_pair_scale_ref,
            w_router_hbm,
            pre_exp_gain_ref,
            out_stream_chip_hbm,
            logits_vmem,
            None if use_3d_x else expert_in_vmem,
            wo_buf,
            w_pre_core_buf,
            w_router_buf,
            s_buf,
            send_half,
            mate_recv,
            own_half,
            rs1_a_or_z_recv,
            rs1_b_or_y_recv,
            rs2_a_or_x_recv,
            rs2_b_recv,
            my_pair_bf16,
            recv_pair_bf16,
            sq_pair_pa_buf,
            ffn_pair_buf,
            router_pair_buf,
            pre_my_half,
            pre_mate_half,
            sq_pair_pre_buf,
            exp_3d_buf,
            msc["w1_sem"],
            sems["w_pre_sem"],
            sems["w_router_sem"],
            sems["s_in_sem"],
            sems["s_out_sem"],
            sems["c1a_send"],
            sems["c1a_recv"],
            sems["rs1_send"],
            sems["rs1_recv"],
            sems["rs2_send"],
            sems["rs2_recv"],
            sems["rs3_send"],
            sems["rs3_recv"],
            sems["c1c_send"],
            sems["c1c_recv"],
            sems["pre_send"],
            sems["pre_recv"],
            sems["ag_exp_send"],
            sems["ag_exp_recv"],
            sems["ag_exp_d2d_send"],
            sems["ag_exp_d2d_recv"],
            sems["ag_log_send"],
            sems["ag_log_recv"],
            world_size=world_size,
            pa_eps=pa_eps,
            pre_ff_eps=pre_ff_eps,
            pre_ff_scale_input=pre_ff_scale_input,
            router_multiplier=router_multiplier,
            pre_exp_eps=pre_exp_eps,
            pre_exp_scale_input=pre_exp_scale_input,
            skip_barrier_signal=False,
            skip_barrier_wait=False,
            skip_stream_load=False,
            skip_stream_store=True,
            early_router_and_log_ag=True,
            during_ag_exp_ici_fn=_during_ag_exp_ici,
            during_ag_exp_d2d2_fn=None if r_pair == 8 else _during_ag_exp_d2d2,
            out_expert_3d_ref=msc["x_3d_buf"] if use_3d_x else None,
            **(
                {"pre_exp_fp8_act_scale": pre_exp_fp8_act_scale}
                if pre_exp_fp8_act_scale is not None
                else {}
            ),
        )

        def _on_experts_done() -> None:
            pltpu.make_async_copy(w_post_hbm, w_post_buf, sems["w_post_sem"].at[0]).start()
            if not final_norm_only:
                pltpu.make_async_copy(next_w_qkv_hbm, w_qkv_buf, sems["w_qkv_sem"].at[0]).start()
                pltpu.make_async_copy(next_w_gate_hbm, w_gate_buf, sems["w_gate_sem"].at[0]).start()

        run_muse_sparse_experts_and_rs_from_vmem(
            me,
            None if use_3d_x else expert_in_vmem,
            plan_holder[0],
            d_scratch=msc["d_scratch"],
            r_scratch=msc["r_scratch"],
            w1_buf=msc["w1_buf"],
            s1_buf=msc["s1_buf"],
            w2_buf=msc["w2_buf"],
            s2_buf=msc["s2_buf"],
            w1_acc_buf=msc["w1_acc_buf"],
            x_3d_buf=msc["x_3d_buf"],
            io_3d_buf=msc["io_3d_buf"],
            lhs_2d_buf=msc["lhs_2d_buf"],
            act_2d_buf=msc["act_2d_buf"],
            y_stage_buf=msc["y_stage_buf"],
            lhs_fp8_buf=msc["lhs_fp8_buf"],
            lhs_sc_buf=msc["lhs_sc_buf"],
            masked_x_buf=msc["masked_x_buf"],
            bd_sc_buf=msc["bd_sc_buf"],
            gain_f32_buf=msc["gain_f32_buf"],
            accum_3d=msc["accum_3d"],
            accum_2d=msc["accum_2d"],
            fan_3d_buf=msc["fan_3d_buf"],
            rs_send_bf16=msc["rs_send_bf16"],
            rs_pair_recv=msc["rs_pair_recv"],
            rs_chip_send=msc["rs_chip_send"],
            rs_chip_recv=msc["rs_chip_recv"],
            rs_pair_ssem=msc["rs_pair_ssem"],
            rs_pair_rsem=msc["rs_pair_rsem"],
            rs_chip_ssem=msc["rs_chip_ssem"],
            rs_chip_rsem=msc["rs_chip_rsem"],
            rs_recv_3d=msc["rs_recv_3d"],
            rs_send_sem=msc["rs_send_sem"],
            rs_recv_sem=msc["rs_recv_sem"],
            owner_3d=msc["owner_3d"],
            fan_send_sem=msc["fan_send_sem"],
            fan_recv_sem=msc["fan_recv_sem"],
            fan_s2_send_sem=msc["fan_s2_send_sem"],
            fan_s2_recv_sem=msc["fan_s2_recv_sem"],
            barrier_sem=None,
            output_ref=moe_dst_vmem,
            ep=world_size,
            batch_size=rows,
            scale_block=scale_block,
            return_sharded=sharded_moe_in,
            return_chip_pair=(
                (not sharded_moe_in)
                and (r_pair == 8)
                and (rows_per_rank == 4)
                and use_3d_x
                and (not interpret_mode)
            ),
            ep_axis_name=ep_axis_name,
            cfg=cfg,
            x_is_3d=use_3d_x,
            wait_entry_barrier=False,
            write_output_ref=True,
            on_experts_done_fn=_on_experts_done,
            **(
                {"x_3d_fp8_scale": pre_exp_fp8_act_scale}
                if pre_exp_fp8_act_scale is not None
                else {}
            ),
        )

    def _run_stage5_6_b2_rpad(
        *,
        moe_dst_vmem,
        w_post_buf,
        w_qkv_buf,
        w_gate_buf,
        s_buf,
        next_in_vmem,
        send_half,
        mate_recv,
        my_pair_bf16,
        recv_pair_bf16,
        ffn_pair_buf,
        b2_scalar_dummy_post,
        b2_scalar_dummy_cols,
        exp_3d_buf,
        sems: dict,
        rpad_refs: tuple | None,
        quest_refs: tuple | None = None,
        written_cnt_smem_ref=None,
        rpad_bkv_sems=None,
        rpad_cache_write_sem=None,
        quest_dma_sem=None,
        sync_entry_barrier: bool = False,
        prestarted_w_qkv_dma: bool = True,
        prestarted_w_gate_dma: bool = True,
        qkv_vmem_override=None,
        moe_full_override=None,
    ) -> None:
        if final_norm_only:
            mate_tok_slice = (
                send_half.at[pl.ds(0, rows_per_rank), :]
                if sharded_moe_in
                else b2_scalar_dummy_post
            )
            moe_full_slice = (
                moe_full_override
                if moe_full_override is not None
                else mate_recv.at[pl.ds(0, r_pair), :]
            )
            if sync_entry_barrier:
                _signal_barrier(me, world_size)
            _run_chip_sharded_post_fast_core(
                moe_dst_vmem,
                w_post_buf,
                s_post_ref,
                s_buf,
                post_ff_gain_ref,
                pf_alpha_ref,
                pf_beta_ref,
                next_in_gain_ref,
                ffn_pair_buf,
                mate_tok_slice,
                moe_full_slice,
                b2_scalar_dummy_post,
                my_pair_bf16,
                recv_pair_bf16,
                ffn_pair_buf,
                b2_scalar_dummy_cols,
                sems["w_post_sem"],
                sems["s_in_sem"],
                sems["c1a_send"],
                sems["c1a_recv"],
                sems["ag_log_send"],
                sems["ag_log_recv"],
                sems["pre_send"],
                sems["pre_recv"],
                sems["ag_exp_send"],
                sems["ag_exp_recv"],
                me=me,
                world_size=world_size,
                sharded_moe_in=sharded_moe_in,
                post_ff_eps=post_ff_eps,
                post_ff_scale_input=post_ff_scale_input,
                next_in_eps=next_in_eps,
                next_in_scale_input=next_in_scale_input,
                round_stream_bf16_for_norm=True,
                on_stream_updated_fn=None,
                tok_d2d2_send=sems["ag_exp_d2d_send"],
                tok_d2d2_recv=sems["ag_exp_d2d_recv"],
                out_next_full_ref=(out_hidden_ref if r_pair >= 16 else None),
                skip_barrier_wait=not sync_entry_barrier,
                skip_stream_load=True,
            )
            eff_l61_s, eff_l61_r = sems["ag_log_send"], sems["ag_log_recv"]
            if (
                world_size == 8
                and r_pair >= 32
                and sems["ag_exp_send"] is not sems["ag_log_send"]
                and sems["ag_exp_recv"] is not sems["ag_log_recv"]
                and min(int(sems["ag_log_send"].shape[0]), int(sems["ag_log_recv"].shape[0])) < 5
                and int(sems["ag_exp_send"].shape[0]) >= 2
                and int(sems["ag_exp_recv"].shape[0]) >= 2
            ):
                from sglang_tpu.kernels.decode_collective_bridges_w8 import (
                    _CombinedSemSeq,
                )

                eff_l61_s = _CombinedSemSeq(
                    [
                        sems["ag_log_send"].at[0],
                        sems["ag_log_send"].at[1],
                        sems["ag_log_send"].at[2],
                        sems["ag_exp_send"].at[0],
                        sems["ag_exp_send"].at[1],
                    ]
                )
                eff_l61_r = _CombinedSemSeq(
                    [
                        sems["ag_log_recv"].at[0],
                        sems["ag_log_recv"].at[1],
                        sems["ag_log_recv"].at[2],
                        sems["ag_exp_recv"].at[0],
                        sems["ag_exp_recv"].at[1],
                    ]
                )
            _ag_chip_sharded_half_col_xor1(
                ffn_pair_buf if r_pair == 8 else None,
                out_hidden_ref,
                eff_l61_s,
                eff_l61_r,
                sems["c1c_send"],
                sems["c1c_recv"],
                me=me,
                world_size=world_size,
                ag_3d_buf=exp_3d_buf,
                r_pair_in=r_pair,
                copy_local_from_pair=(r_pair == 8),
            )
            return

        qkv_vmem_slice = (
            qkv_vmem_override
            if qkv_vmem_override is not None
            else mate_recv.at[:, pl.ds(0, qkv_cols)]
        )
        # Keep 2-scope ts1 mate_tok_slice off next_in_vmem (in_AG ICI target) and off my_pair_bf16
        # (mate_post_shard op_pd2d target); mate_recv[r_pair : r_pair + rows_per_rank] is disjoint
        # from moe_full_slice (mate_recv[:r_pair]) and 16-row aligned whenever sharded_moe_in=True.
        mate_tok_slice = (
            mate_recv.at[pl.ds(r_pair, rows_per_rank), :]
            if (sharded_moe_in and not use_3scope)
            else (
                send_half.at[pl.ds(0, rows_per_rank), :]
                if sharded_moe_in
                else b2_scalar_dummy_post
            )
        )
        moe_full_slice = (
            moe_full_override
            if moe_full_override is not None
            else mate_recv.at[pl.ds(0, r_pair), :]
        )

        if rpad_refs is not None:
            (
                rpad_q_vmem,
                rpad_kv_vmem,
                rpad_gate_vmem,
                bkv_vmem_ref,
                state_vmem_ref,
                o_vmem_ref,
                kv_write_vmem_ref,
                init_sv_vmem_ref,
            ) = rpad_refs
            short_meta_smem = (
                written_cnt_smem_ref.at[pl.ds(rpa_short_meta_off, 4)]
                if rpa_short_cfg is not None
                else None
            )
            pre_state_holder = []

            def _after_qkv_epi() -> None:
                pre_state = _prepare_rpad_dmas_maybe_short(
                    kv_lens_ref=kv_lens_ref,
                    page_indices_ref=page_indices_ref,
                    cu_q_lens_ref=cu_q_lens_ref,
                    cu_kv_lens_ref=cu_kv_lens_ref,
                    distribution_ref=distribution_ref,
                    kv_cache_hbm_ref=kv_cache_hbm_ref,
                    bkv_vmem_ref=bkv_vmem_ref,
                    bkv_sems=rpad_bkv_sems,
                    sliding_window=rpa_sliding_window,
                    cfg=rpa_cfg,
                    one_block_per_seq=rpa_one_block_per_seq,
                    kv_pack_dense2=rpa_kv_pack_dense2,
                    kv_pack_bd4=rpa_kv_pack_bd4,
                    interpret_mode=interpret_mode,
                    b_tokens=rows,
                    init_sv_vmem_ref=init_sv_vmem_ref,
                    use_grp_vec=rpa_use_grp_vec,
                    short_cfg=rpa_short_cfg,
                    short_cap_tokens=rpa_short_cap_tokens,
                    short_meta_smem=short_meta_smem,
                    skip_kv_write=rpa_skip_kv_write,
                )
                pre_state_holder.append(pre_state)

            b2_out_q = rpad_q_vmem
            b2_out_kv = out_kv_merged_ref if rpa_skip_kv_write else rpad_kv_vmem
            b2_out_gate_arg = rpad_gate_vmem
            b2_gate_dst = rpad_gate_vmem
            # Wave-27 (w43): on TP=8 B>=128 (r_pair>=32) with in-kernel short_cfg
            # (@pl.when(is_short)), _run_chip_b2_vmem_core forces during_ici_early=True inside
            # _tp8_parallel_xy_ag, which silently corrupts RPAd outputs when _after_qkv_epi
            # branches mid-ICI; route only short_cfg layers to after_qkv_epi_fn (0.0 bit-exact)
            # while keeping non-short layers (SWA/D2, verified 0.0 bit-exact) overlapped in ICI.
            use_bkv_in_ici = (
                (not rpa_kv_pack_dense2 or rpa_use_grp_vec or use_3scope)
                and (world_size != 16 or rpa_cfg.num_slots <= 4)
                and not (world_size == 8 and r_pair >= 32 and rpa_short_cfg is not None)
            )
            b2_during_in_ici_fn = _after_qkv_epi if use_bkv_in_ici else None
            b2_during_in_ici_early = use_bkv_in_ici and world_size == 16 and r_pair >= 16
            b2_after_qkv_fn = None if use_bkv_in_ici else _after_qkv_epi
            defer_store_wait = True
        else:
            b2_out_q = out_qkv_or_q_ref
            b2_out_kv = out_kv_or_gate_ref
            b2_out_gate_arg = out_gate_epi_ref
            b2_gate_dst = None
            b2_during_in_ici_fn = None
            b2_during_in_ici_early = False
            b2_after_qkv_fn = None
            defer_store_wait = False

        _run_chip_b2_vmem_core(
            stream_chip_hbm,
            moe_dst_vmem,
            w_post_hbm,
            s_post_ref,
            post_ff_gain_ref,
            pf_alpha_ref,
            pf_beta_ref,
            next_in_gain_ref,
            next_w_qkv_hbm,
            next_s_qkv_ref,
            next_w_gate_hbm,
            next_s_gate_ref,
            cos_sin_ref,
            out_stream_chip_hbm,
            b2_out_q,
            b2_out_kv,
            b2_out_gate_arg,
            w_post_buf,
            w_qkv_buf,
            w_gate_buf,
            s_buf,
            ffn_pair_buf,
            next_in_vmem,
            qkv_vmem_slice,
            mate_tok_slice,
            moe_full_slice,
            b2_scalar_dummy_post,
            my_pair_bf16,
            recv_pair_bf16,
            ffn_pair_buf,
            b2_scalar_dummy_cols,
            exp_3d_buf,
            sems["w_post_sem"],
            sems["w_qkv_sem"],
            sems["w_gate_sem"],
            sems["s_in_sem"],
            sems["s_out_sem"],
            sems["c1a_send"],
            sems["c1a_recv"],
            sems["ag_log_send"],
            sems["ag_log_recv"],
            sems["ag_exp_d2d_send"],
            sems["ag_exp_d2d_recv"],
            sems["pre_send"],
            sems["pre_recv"],
            sems["ag_exp_send"],
            sems["ag_exp_recv"],
            sems["ag_log_send"],
            sems["ag_log_recv"],
            sems["c1c_send"],
            sems["c1c_recv"],
            world_size=world_size,
            sharded_moe_in=sharded_moe_in,
            post_ff_eps=post_ff_eps,
            post_ff_scale_input=post_ff_scale_input,
            next_in_eps=next_in_eps,
            next_in_scale_input=next_in_scale_input,
            fuse_qkv_epi=fuse_qkv_epi,
            qkv_norm_eps=qkv_norm_eps,
            query_scale=query_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            has_rope=has_rope,
            interpret_mode=interpret_mode,
            skip_barrier_signal=not sync_entry_barrier,
            skip_barrier_wait=not sync_entry_barrier,
            skip_stream_load=True,
            skip_stream_store=False,
            prestarted_w_post_dma=True,
            prestarted_w_qkv_dma=prestarted_w_qkv_dma,
            prestarted_w_gate_dma=prestarted_w_gate_dma,
            gate_dst_ref=b2_gate_dst,
            after_qkv_epi_fn=b2_after_qkv_fn,
            defer_stream_store_wait=defer_store_wait,
            during_in_ici_fn=b2_during_in_ici_fn,
            during_in_ici_early=b2_during_in_ici_early,
            **(
                {"next_in_fp8_act_scale": next_in_fp8_act_scale}
                if next_in_fp8_act_scale is not None
                else {}
            ),
        )

        if rpad_refs is not None:
            if rpa_kv_pack_bd4:
                # TP=16 bd4 packs [K_even | K_odd] across lanes 0..63 and 64..127, so populate
                # sublanes 8..15 with [0, Q] matching the [Q, 0] in sublanes 0..7.
                q_rows_tot = rpad_q_vmem.shape[0]
                step_q = math.gcd(q_rows_tot, 8)
                for q0 in range(0, q_rows_tot, step_q):
                    q_sl = pl.ds(q0, step_q)
                    q_lo_2d = rpad_q_vmem[q_sl, pl.ds(0, 8), :].reshape(step_q * 8, 128)
                    q_hi_2d = (
                        jnp.roll(q_lo_2d, 64, axis=1)
                        if interpret_mode
                        else pltpu.roll(q_lo_2d, 64, axis=1)
                    )
                    rpad_q_vmem[q_sl, pl.ds(8, 8), :] = q_hi_2d.reshape(step_q, 8, 128)
                q_for_rpa = rpad_q_vmem
            elif world_size == 16:
                q_for_rpa = rpad_q_vmem.at[:, pl.ds(0, 8), :]
            else:
                q_for_rpa = rpad_q_vmem
            _run_rpad_vmem_maybe_short(
                kv_lens_ref=kv_lens_ref,
                page_indices_ref=page_indices_ref,
                cu_q_lens_ref=cu_q_lens_ref,
                cu_kv_lens_ref=cu_kv_lens_ref,
                distribution_ref=distribution_ref,
                q_vmem_ref=q_for_rpa,
                kv_merged_vmem_ref=b2_out_kv,
                gate_vmem_ref=rpad_gate_vmem,
                kv_cache_hbm_ref=kv_cache_hbm_ref,
                o_out_vmem_ref=out_gated_ref,
                updated_kv_cache_hbm_ref=out_kv_cache_hbm_ref,
                bkv_vmem_ref=bkv_vmem_ref,
                state_vmem_ref=state_vmem_ref,
                o_vmem_ref=o_vmem_ref,
                kv_write_vmem_ref=kv_write_vmem_ref,
                init_sv_vmem_ref=init_sv_vmem_ref,
                written_cnt_smem_ref=written_cnt_smem_ref,
                bkv_sems=rpad_bkv_sems,
                cache_write_sem=rpad_cache_write_sem,
                sm_scale=rpa_sm_scale,
                sliding_window=rpa_sliding_window,
                k_scale=rpa_k_scale,
                v_scale=rpa_v_scale,
                cfg=rpa_cfg,
                one_block_per_seq=rpa_one_block_per_seq,
                out_norm_eps=rpa_out_norm_eps,
                kv_pack_dense2=rpa_kv_pack_dense2,
                kv_pack_bd4=rpa_kv_pack_bd4,
                interpret_mode=interpret_mode,
                prestarted_bkv_state=(pre_state_holder[0] if pre_state_holder else None),
                use_grp_vec=rpa_use_grp_vec,
                skip_kv_write=rpa_skip_kv_write,
                short_cfg=rpa_short_cfg,
                short_meta_smem=short_meta_smem,
                k_summary_hbm_ref=k_summary_hbm_ref,
                quest_kmm_vmem_ref=(quest_refs[0] if quest_refs is not None else None),
                quest_sc_vmem_ref=(quest_refs[1] if quest_refs is not None else None),
                quest_words_vmem_ref=(quest_refs[2] if quest_refs is not None else None),
                quest_dma_sem=quest_dma_sem,
                quest_smem_base=rpa_quest_smem_base,
            )
            _dma_wait(out_stream_chip_hbm, sems["s_out_sem"].at[0])

    if (not has_rpad) and (not use_3scope):
        msc = _unpack_muse_sparse_scratch(
            it,
            ep=world_size,
            scale_block=scale_block,
            num_replicas=num_replicas,
            return_sharded=sharded_moe_in,
            cfg=cfg,
        )
        w_pre_pair_buf = next(it)
        w_router_buf = next(it)
        s_buf = next(it)
        next_in_vmem = next(it)
        if alias_mate_recv:
            mate_bf = msc["y_stage_buf"].bitcast(jnp.bfloat16)
            mate_recv = mate_bf if mate_bf.shape[0] == rows else mate_bf.at[pl.ds(0, rows), :]
        else:
            mate_recv = next(it)
        if interpret_mode:
            send_half = next(it)
            own_half = next(it)
        else:
            own_half = next_in_vmem.at[:, pl.ds(0, 4096)]
            send_half = next_in_vmem.at[:, pl.ds(4096, 4096)]
        rs1_a_or_z_recv = next(it)
        rs1_b_or_y_recv = next(it)
        rs2_a_or_x_recv = next(it)
        rs2_b_recv = next(it)
        my_pair_bf16 = next(it)
        recv_pair_bf16 = next(it)
        sq_pair_pa_buf = next(it)
        ffn_pair_buf = next(it)
        router_pair_buf = next(it)
        pre_my_half = next(it)
        pre_mate_half = next(it)
        sq_pair_pre_buf = next(it)
        exp_3d_buf = next(it)
        logits_vmem = next(it)
        if use_3d_x:
            expert_in_vmem = None
        elif (not interpret_mode) and sharded_moe_in:
            expert_in_vmem = next_in_vmem.at[:, pl.ds(0, 4096)]
        else:
            expert_in_vmem = next(it)
        moe_sh_vmem = next(it) if sharded_moe_in else None
        moe_rep_vmem = (
            next(it) if ((not sharded_moe_in) and use_3d_x and interpret_mode) else None
        )
        b2_scalar_dummy_post = next(it)
        b2_scalar_dummy_cols = next(it)
        sems = _unpack_sems(
            it,
            rs_pair_ssem=msc["rs_pair_ssem"],
            rs_chip_ssem=msc["rs_chip_ssem"],
            fan_send_sem=msc["fan_send_sem"],
        )
        if interpret_mode:
            wo_buf = next(it)
            w_pre_core_buf = w_pre_pair_buf
            if final_norm_only:
                w_post_buf = next(it)
                w_qkv_buf = w_gate_buf = None
            else:
                w_post_buf, w_qkv_buf, w_gate_buf = next(it), next(it), next(it)
        else:
            wo_buf = _alias_wo_buf(
                msc["w1_buf"], msc["w2_buf"], w_mode=msc["w_mode"], o_in=o_in, half=half,
            )
            w_pre_core_buf = (
                w_pre_pair_buf
                if w_pre_pair_buf.shape[1] == pre_pair_cols
                else w_pre_pair_buf.at[:, pl.ds(0, pre_pair_cols)]
            )
            if final_norm_only:
                w_post_buf = _alias_w_post_buf(msc["w1_buf"], w_mode=msc["w_mode"])
                w_qkv_buf = w_gate_buf = None
            else:
                w_post_buf, w_qkv_buf, w_gate_buf = _alias_b2_weights(
                    msc["w1_buf"], w_pre_pair_buf, w_mode=msc["w_mode"], qkv_cols=qkv_cols, gate_cols=gate_cols,
                )
        if sharded_moe_in:
            moe_dst_vmem = moe_sh_vmem
        elif (r_pair == 8) and (rows_per_rank == 4) and use_3d_x and (not interpret_mode):
            moe_dst_vmem = mate_recv.at[pl.ds(0, r_pair), :]
        elif use_3d_x:
            moe_dst_vmem = moe_rep_vmem if interpret_mode else next_in_vmem.at[:, pl.ds(0, 4096)]
        else:
            moe_dst_vmem = expert_in_vmem

        _run_stage1_4_b1_moe(
            msc=msc,
            w_pre_core_buf=w_pre_core_buf,
            wo_buf=wo_buf,
            w_router_buf=w_router_buf,
            s_buf=s_buf,
            send_half=send_half,
            mate_recv=mate_recv,
            own_half=own_half,
            b1_ephem=(
                rs1_a_or_z_recv, rs1_b_or_y_recv, rs2_a_or_x_recv, rs2_b_recv,
                sq_pair_pa_buf, router_pair_buf, pre_my_half, pre_mate_half,
                sq_pair_pre_buf, logits_vmem,
            ),
            my_pair_bf16=my_pair_bf16,
            recv_pair_bf16=recv_pair_bf16,
            ffn_pair_buf=ffn_pair_buf,
            exp_3d_buf=exp_3d_buf,
            moe_dst_vmem=moe_dst_vmem,
            expert_in_vmem=expert_in_vmem,
            w_post_buf=w_post_buf,
            w_qkv_buf=w_qkv_buf,
            w_gate_buf=w_gate_buf,
            sems=sems,
        )
        _run_stage5_6_b2_rpad(
            moe_dst_vmem=moe_dst_vmem,
            w_post_buf=w_post_buf,
            w_qkv_buf=w_qkv_buf,
            w_gate_buf=w_gate_buf,
            s_buf=s_buf,
            next_in_vmem=next_in_vmem,
            send_half=send_half,
            mate_recv=mate_recv,
            my_pair_bf16=my_pair_bf16,
            recv_pair_bf16=recv_pair_bf16,
            ffn_pair_buf=ffn_pair_buf,
            b2_scalar_dummy_post=b2_scalar_dummy_post,
            b2_scalar_dummy_cols=b2_scalar_dummy_cols,
            exp_3d_buf=exp_3d_buf,
            sems=sems,
            rpad_refs=None,
        )
        return

    if use_3scope:
        # 3-Scope Step (b) and Step (c) for rows > 128:
        # Wrap Scope 1 + Scope 2 in s12 so MoE w2_buf/x_3d_buf/s1/s2/gain_f32 (~10.5 MiB)
        # are freed before Scope 3; hoist w_pre_pair_buf to outer when non-L61 so
        # _on_experts_done_b3 prestarts w_qkv (+ w_gate on TP=16) under PAIR_RS.
        moe_outer_refs = [next(it) for _ in range(step_b3_n_moe_outer)]
        w_pre_outer = next(it) if step_b3_hoist_w_pre else None
        s_buf = next(it)
        moe_sh_vmem = next(it) if sharded_moe_in else None
        b2_scalar_dummy_post = next(it)
        b2_scalar_dummy_cols = next(it)

        o_it_b3 = iter(moe_outer_refs)
        stitched_outer_b3 = [
            next(o_it_b3) if tier == 0 else None for tier in step_b3_moe_scope_tier
        ]
        msc_outer_b3 = _unpack_muse_sparse_scratch(
            iter(stitched_outer_b3),
            ep=world_size,
            scale_block=scale_block,
            num_replicas=num_replicas,
            return_sharded=sharded_moe_in,
            cfg=cfg,
        )
        sems = _unpack_sems(
            it,
            rs_pair_ssem=msc_outer_b3["rs_pair_ssem"],
            rs_chip_ssem=msc_outer_b3["rs_chip_ssem"],
            fan_send_sem=msc_outer_b3["fan_send_sem"],
        )
        if interpret_mode:
            w_post_buf = next(it)
        else:
            w_post_buf = _alias_w_post_buf(
                msc_outer_b3["w1_buf"], w_mode=msc_outer_b3["w_mode"]
            )
        if step_b3_hoist_w_pre:
            w_qkv_outer = (
                w_pre_outer
                if qkv_cols == w_pre_outer.shape[1]
                else w_pre_outer.at[:, pl.ds(0, qkv_cols)]
            )
            w_gate_outer = (
                w_pre_outer.at[:, pl.ds(qkv_cols, gate_cols)]
                if step_b3_hoist_w_gate
                else None
            )
        else:
            w_qkv_outer = w_gate_outer = None
        if has_rpad:
            written_cnt_smem_ref, rpad_bkv_sems, rpad_cache_write_sem = (
                _unpack_rpad_outer_meta(
                    it,
                    msc_outer_b3,
                    world_size=world_size,
                    rpa_cfg=rpa_cfg,
                    rpa_skip_kv_write=rpa_skip_kv_write,
                )
            )
            quest_dma_sem = _unpack_rpad_quest_sem(
                it,
                msc_outer_b3,
                world_size=world_size,
                rpa_num_slots=rpa_cfg.num_slots,
                rpa_skip_kv_write=rpa_skip_kv_write,
                has_quest=rpa_has_quest,
                quest_sem_slots=(_quest_n_kmm_slots(rpa_cfg) if rpa_has_quest else 0),
            )
        else:
            written_cnt_smem_ref = None
            rpad_bkv_sems = None
            rpad_cache_write_sem = None
            quest_dma_sem = None

        def _run_b3_s12(*s12_refs) -> None:
            o_it_s12 = iter(moe_outer_refs)
            s12_it = iter(s12_refs)
            stitched_s12 = [
                next(o_it_s12)
                if tier == 0
                else (next(s12_it) if tier == 1 else None)
                for tier in step_b3_moe_scope_tier
            ]
            msc_s12 = _unpack_muse_sparse_scratch(
                iter(stitched_s12),
                ep=world_size,
                scale_block=scale_block,
                num_replicas=num_replicas,
                return_sharded=sharded_moe_in,
                cfg=cfg,
            )
            plan_holder_b3 = []

            def _run_b3_scope1(*s1_refs) -> tuple:
                s1_it = iter(s1_refs)
                w_pre_core_buf = (
                    (
                        w_pre_outer
                        if w_pre_outer.shape[1] == pre_pair_cols
                        else w_pre_outer.at[:, pl.ds(0, pre_pair_cols)]
                    )
                    if step_b3_hoist_w_pre
                    else next(s1_it)
                )
                w_router_buf = next(s1_it)
                if final_norm_only and not interpret_mode:
                    own_half = out_hidden_ref.at[:, pl.ds(0, 4096)]
                    send_half = out_hidden_ref.at[:, pl.ds(4096, 4096)]
                    if (
                        (rows > 256)
                        and (half == 4096)
                        and (msc_s12["w1_buf"].shape == (2, 512, 4096))
                        and ((rows + 3 * r_pair <= 1024) if use_xy else (rows + 7 * r_pair <= 1024))
                    ):
                        w1_bf = msc_s12["w1_buf"].at[1].bitcast(jnp.bfloat16)
                        mate_recv = w1_bf.at[pl.ds(0, rows), :]
                        if use_xy:
                            rs1_a_s1 = w1_bf.at[pl.ds(rows, 2 * r_pair), pl.ds(0, half // 2)]
                            rs1_b_s1 = w1_bf.at[pl.ds(rows, 2 * r_pair), pl.ds(half // 2, half // 2)]
                            rs2_a_s1 = w1_bf.at[pl.ds(rows + 2 * r_pair, r_pair), pl.ds(0, half // 2)]
                        else:
                            rs1_a_s1 = w1_bf.at[pl.ds(rows, 4 * r_pair), :]
                            rs1_b_s1 = w1_bf.at[pl.ds(rows + 4 * r_pair, 2 * r_pair), :]
                            rs2_a_s1 = w1_bf.at[pl.ds(rows + 6 * r_pair, r_pair), :]
                    else:
                        mate_recv = next(s1_it)
                        rs1_a_s1 = next(s1_it)
                        rs1_b_s1 = next(s1_it)
                        rs2_a_s1 = next(s1_it)
                elif alias_b3_s1_in_w1:
                    w1_bf = msc_s12["w1_buf"].at[1].bitcast(jnp.bfloat16)
                    if 2 * wo_hbm.shape[1] == hidden:
                        # Keep own_half un-aliased in s1: w1_buf u32->bf16->f32 double-bitcast drifts.
                        own_half = next(s1_it)
                        send_half = w1_bf.at[pl.ds(0, rows), :]
                        mate_recv = w1_bf.at[pl.ds(rows, rows), :]
                        rs1_a_s1 = rs1_b_s1 = rs2_a_s1 = own_half
                    else:
                        own_half = w1_bf.at[pl.ds(0, rows), :]
                        send_half = w1_bf.at[pl.ds(rows, rows), :]
                        mate_recv = next(s1_it)
                        if use_xy:
                            rs1_a_s1 = w1_bf.at[pl.ds(2 * rows, 2 * r_pair), pl.ds(0, half // 2)]
                            rs1_b_s1 = w1_bf.at[pl.ds(2 * rows, 2 * r_pair), pl.ds(half // 2, half // 2)]
                            rs2_a_s1 = next(s1_it)
                        elif 2 * rows + 6 * r_pair <= 1024:
                            rs1_a_s1 = w1_bf.at[pl.ds(2 * rows, 4 * r_pair), :]
                            rs1_b_s1 = w1_bf.at[pl.ds(2 * rows + 4 * r_pair, 2 * r_pair), :]
                            rs2_a_s1 = next(s1_it)
                        else:
                            rs1_a_s1 = next(s1_it)
                            rs1_b_s1 = next(s1_it)
                            rs2_a_s1 = next(s1_it)
                else:
                    own_half = next(s1_it)
                    send_half = next(s1_it)
                    mate_recv = next(s1_it)
                    rs1_a_s1 = next(s1_it)
                    rs1_b_s1 = next(s1_it)
                    rs2_a_s1 = next(s1_it)
                rs2_b_recv = next(s1_it)
                my_pair_bf16 = next(s1_it)
                recv_pair_bf16 = next(s1_it)
                ffn_pair_buf = next(s1_it)
                exp_3d_buf = next(s1_it)
                logits_vmem = next(s1_it)
                sq_pair_pa_buf = next(s1_it)
                router_pair_buf = next(s1_it)
                pre_my_half = next(s1_it)
                pre_mate_half = next(s1_it)
                sq_pair_pre_buf = sq_pair_pa_buf if (not interpret_mode and r_pair != 8) else next(s1_it)
                wo_buf = (
                    next(s1_it)
                    if interpret_mode
                    else _alias_wo_buf(
                        msc_s12["w1_buf"],
                        msc_s12["w2_buf"],
                        w_mode=msc_s12["w_mode"],
                        o_in=o_in,
                        half=half,
                    )
                )

                def _during_ag_exp_ici_b3() -> None:
                    plan_res = plan_and_prime_muse_sparse_from_vmem(
                        me,
                        logits_vmem,
                        bias_ref,
                        post_exp_norm_ref,
                        w1_u32,
                        s1_ref,
                        w2_u32,
                        s2_ref,
                        d_scratch=msc_s12["d_scratch"],
                        r_scratch=msc_s12["r_scratch"],
                        w1_buf=msc_s12["w1_buf"],
                        s1_buf=msc_s12["s1_buf"],
                        w2_buf=msc_s12["w2_buf"],
                        s2_buf=msc_s12["s2_buf"],
                        w1_sem=msc_s12["w1_sem"],
                        w2_sem=msc_s12["w2_sem"],
                        misc_sem=msc_s12["misc_sem"],
                        gain_f32_buf=msc_s12["gain_f32_buf"],
                        accum_3d=None,
                        io_3d_buf=None,
                        accum_2d=None,
                        rep_w1_u32=rep_w1_u32,
                        rep_s1_ref=rep_s1_ref,
                        rep_w2_u32=rep_w2_u32,
                        rep_s2_ref=rep_s2_ref,
                        replica_meta_ref=replica_meta_ref,
                        owner_load_smem=msc_s12["owner_load_smem"],
                        moved_flag_smem=msc_s12["moved_flag_smem"],
                        local_suppress_smem=msc_s12["local_suppress_smem"],
                        holder_slot_expert_smem=msc_s12["holder_slot_expert_smem"],
                        holder_cand_smem=msc_s12["holder_cand_smem"],
                        spec_slot_ref=spec_slot_ref,
                        free_params_ref=free_params_ref,
                        ep=world_size,
                        batch_size=rows,
                        scale_block=scale_block,
                        num_replicas=num_replicas,
                        replica_cost_mode=replica_cost_mode,
                        cfg=cfg,
                        zero_and_pack=False,
                    )
                    plan_holder_b3.append(plan_res)

                _run_chip_b1_vmem_core(
                    stream_chip_hbm,
                    gated_ref,
                    wo_hbm,
                    wo_scale_ref,
                    pa_alpha_ref,
                    pa_beta_ref,
                    pre_ff_gain_ref,
                    w_pre_pair_hbm,
                    w_pre_pair_scale_ref,
                    w_router_hbm,
                    pre_exp_gain_ref,
                    out_stream_chip_hbm,
                    logits_vmem,
                    None,
                    wo_buf,
                    w_pre_core_buf,
                    w_router_buf,
                    s_buf,
                    send_half,
                    mate_recv,
                    own_half,
                    rs1_a_s1,
                    rs1_b_s1,
                    rs2_a_s1,
                    rs2_b_recv,
                    my_pair_bf16,
                    recv_pair_bf16,
                    sq_pair_pa_buf,
                    ffn_pair_buf,
                    router_pair_buf,
                    pre_my_half,
                    pre_mate_half,
                    sq_pair_pre_buf,
                    exp_3d_buf,
                    msc_s12["w1_sem"],
                    sems["w_pre_sem"],
                    sems["w_router_sem"],
                    sems["s_in_sem"],
                    sems["s_out_sem"],
                    sems["c1a_send"],
                    sems["c1a_recv"],
                    sems["rs1_send"],
                    sems["rs1_recv"],
                    sems["rs2_send"],
                    sems["rs2_recv"],
                    sems["rs3_send"],
                    sems["rs3_recv"],
                    sems["c1c_send"],
                    sems["c1c_recv"],
                    sems["pre_send"],
                    sems["pre_recv"],
                    sems["ag_exp_send"],
                    sems["ag_exp_recv"],
                    sems["ag_exp_d2d_send"],
                    sems["ag_exp_d2d_recv"],
                    sems["ag_log_send"],
                    sems["ag_log_recv"],
                    world_size=world_size,
                    pa_eps=pa_eps,
                    pre_ff_eps=pre_ff_eps,
                    pre_ff_scale_input=pre_ff_scale_input,
                    router_multiplier=router_multiplier,
                    pre_exp_eps=pre_exp_eps,
                    pre_exp_scale_input=pre_exp_scale_input,
                    skip_barrier_signal=False,
                    skip_barrier_wait=False,
                    skip_stream_load=False,
                    skip_stream_store=True,
                    early_router_and_log_ag=True,
                    during_ag_exp_ici_fn=_during_ag_exp_ici_b3,
                    during_ag_exp_d2d2_fn=(
                        lambda: (
                            None
                            if plan_holder_b3[0].is_dense
                            else pack_active_tokens_smem(
                                rows,
                                msc_s12["r_scratch"],
                                has_replicas=plan_holder_b3[0].has_replicas,
                                fast_gs=cfg.fast_gs,
                            )
                        )
                    ),
                    out_expert_3d_ref=msc_s12["x_3d_buf"],
                    **(
                        {"pre_exp_fp8_act_scale": pre_exp_fp8_act_scale}
                        if pre_exp_fp8_act_scale is not None
                        else {}
                    ),
                )
                p_b3 = plan_holder_b3[0]
                return (
                    p_b3.num_exec,
                    jnp.int32(0) if p_b3.spec_slot is None else p_b3.spec_slot,
                    p_b3.spec_enabled,
                )

            b3_num_exec, b3_spec_slot, b3_spec_en = pl.run_scoped(
                _run_b3_scope1, *step_b3_scope1_shapes
            )

            def _on_experts_done_b3() -> None:
                pltpu.make_async_copy(w_post_hbm, w_post_buf, sems["w_post_sem"].at[0]).start()
                if step_b3_hoist_w_pre:
                    pltpu.make_async_copy(
                        next_w_qkv_hbm, w_qkv_outer, sems["w_qkv_sem"].at[0]
                    ).start()
                if step_b3_hoist_w_gate:
                    pltpu.make_async_copy(
                        next_w_gate_hbm, w_gate_outer, sems["w_gate_sem"].at[0]
                    ).start()
                _wait_barrier(world_size)

            def _run_b3_scope2(*s2_refs) -> None:
                o_it_s2 = iter(moe_outer_refs)
                s12_it_s2 = iter(s12_refs)
                s2_it = iter(s2_refs)
                stitched_s2 = [
                    next(o_it_s2)
                    if tier == 0
                    else (next(s12_it_s2) if tier == 1 else next(s2_it))
                    for tier in step_b3_moe_scope_tier
                ]
                msc_s2 = _unpack_muse_sparse_scratch(
                    iter(stitched_s2),
                    ep=world_size,
                    scale_block=scale_block,
                    num_replicas=num_replicas,
                    return_sharded=sharded_moe_in,
                    cfg=cfg,
                )
                p_tmpl = plan_holder_b3[0]
                plan_s2 = dataclasses.replace(
                    p_tmpl,
                    num_exec=b3_num_exec,
                    spec_slot=None if p_tmpl.spec_slot is None else b3_spec_slot,
                    spec_enabled=b3_spec_en,
                )
                _signal_barrier(me, world_size)
                _zero_muse_sparse_buffers_only(
                    plan_s2,
                    accum_3d=msc_s2["accum_3d"],
                    io_3d_buf=msc_s2["io_3d_buf"],
                    accum_2d=msc_s2["accum_2d"],
                    batch_size=rows,
                    cfg=cfg,
                )
                run_muse_sparse_experts_and_rs_from_vmem(
                    me,
                    None,
                    plan_s2,
                    d_scratch=msc_s2["d_scratch"],
                    r_scratch=msc_s2["r_scratch"],
                    w1_buf=msc_s2["w1_buf"],
                    s1_buf=msc_s2["s1_buf"],
                    w2_buf=msc_s2["w2_buf"],
                    s2_buf=msc_s2["s2_buf"],
                    w1_acc_buf=msc_s2["w1_acc_buf"],
                    x_3d_buf=msc_s2["x_3d_buf"],
                    io_3d_buf=msc_s2["io_3d_buf"],
                    lhs_2d_buf=msc_s2["lhs_2d_buf"],
                    act_2d_buf=msc_s2["act_2d_buf"],
                    y_stage_buf=msc_s2["y_stage_buf"],
                    lhs_fp8_buf=msc_s2["lhs_fp8_buf"],
                    lhs_sc_buf=msc_s2["lhs_sc_buf"],
                    masked_x_buf=msc_s2["masked_x_buf"],
                    bd_sc_buf=msc_s2["bd_sc_buf"],
                    gain_f32_buf=msc_s2["gain_f32_buf"],
                    accum_3d=msc_s2["accum_3d"],
                    accum_2d=msc_s2["accum_2d"],
                    fan_3d_buf=msc_s2["fan_3d_buf"],
                    rs_send_bf16=msc_s2["rs_send_bf16"],
                    rs_pair_recv=msc_s2["rs_pair_recv"],
                    rs_chip_send=msc_s2["rs_chip_send"],
                    rs_chip_recv=msc_s2["rs_chip_recv"],
                    rs_pair_ssem=msc_s2["rs_pair_ssem"],
                    rs_pair_rsem=msc_s2["rs_pair_rsem"],
                    rs_chip_ssem=msc_s2["rs_chip_ssem"],
                    rs_chip_rsem=msc_s2["rs_chip_rsem"],
                    rs_recv_3d=msc_s2["rs_recv_3d"],
                    rs_send_sem=msc_s2["rs_send_sem"],
                    rs_recv_sem=msc_s2["rs_recv_sem"],
                    owner_3d=msc_s2["owner_3d"],
                    fan_send_sem=msc_s2["fan_send_sem"],
                    fan_recv_sem=msc_s2["fan_recv_sem"],
                    fan_s2_send_sem=msc_s2["fan_s2_send_sem"],
                    fan_s2_recv_sem=msc_s2["fan_s2_recv_sem"],
                    barrier_sem=None,
                    output_ref=moe_sh_vmem,
                    ep=world_size,
                    batch_size=rows,
                    scale_block=scale_block,
                    return_sharded=sharded_moe_in,
                    ep_axis_name=ep_axis_name,
                    cfg=cfg,
                    x_is_3d=True,
                    wait_entry_barrier=False,
                    write_output_ref=True,
                    on_experts_done_fn=_on_experts_done_b3,
                    **(
                        {"x_3d_fp8_scale": pre_exp_fp8_act_scale}
                        if pre_exp_fp8_act_scale is not None
                        else {}
                    ),
                )

            pl.run_scoped(_run_b3_scope2, *step_b3_scope2_shapes)

        pl.run_scoped(_run_b3_s12, *step_b3_s12_shapes)

        def _unpack_b3_s3_base(s3_it):
            if final_norm_only:
                next_in_vmem = None
                qkv_vmem_b2 = None
                moe_full_b2 = next(s3_it)
                mate_tok_b2 = next(s3_it)
                my_pair_bf16 = next(s3_it)
                recv_pair_bf16 = next(s3_it)
                ffn_pair_buf = next(s3_it)
                w_qkv_buf = w_gate_buf = None
            else:
                next_in_vmem = next(s3_it)
                qkv_vmem_b2 = next(s3_it)
                moe_full_b2 = next(s3_it)
                mate_tok_b2 = next(s3_it)
                my_pair_bf16 = next(s3_it)
                recv_pair_bf16 = next(s3_it)
                ffn_pair_buf = next(s3_it)
                w_qkv_buf = w_qkv_outer if step_b3_hoist_w_pre else next(s3_it)
                w_gate_buf = w_gate_outer if step_b3_hoist_w_gate else next(s3_it)
            # use_3scope requires r_pair >= 16 != 8, so ag_3d_buf is unused (-2 MiB).
            return (
                next_in_vmem, qkv_vmem_b2, moe_full_b2, mate_tok_b2,
                my_pair_bf16, recv_pair_bf16, ffn_pair_buf, None,
                w_qkv_buf, w_gate_buf,
            )

        def _run_b3_scope3(*s3_refs) -> None:
            s3_it = iter(s3_refs)
            (
                next_in_vmem, qkv_vmem_b2, moe_full_b2, mate_tok_b2,
                my_pair_bf16, recv_pair_bf16, ffn_pair_buf, exp_3d_buf,
                w_qkv_buf, w_gate_buf,
            ) = _unpack_b3_s3_base(s3_it)
            rpad_refs_b3 = (
                _unpack_rpad_scope_refs(
                    s3_it,
                    rpa_skip_kv_write=rpa_skip_kv_write,
                    rpa_kv_pack_dense2=rpa_kv_pack_dense2,
                    rpa_kv_pack_bd4=rpa_kv_pack_bd4,
                    rpa_cfg=rpa_cfg,
                    rpa_use_grp_vec=rpa_use_grp_vec,
                    has_short_full=(rpa_short_cfg is not None),
                )
                if (has_rpad and not final_norm_only)
                else None
            )
            quest_refs_b3 = (
                _unpack_rpad_quest_refs(s3_it, has_quest=rpa_has_quest)
                if (has_rpad and not final_norm_only)
                else None
            )
            _run_stage5_6_b2_rpad(
                moe_dst_vmem=moe_sh_vmem,
                w_post_buf=w_post_buf,
                w_qkv_buf=w_qkv_buf,
                w_gate_buf=w_gate_buf,
                s_buf=s_buf,
                next_in_vmem=next_in_vmem,
                send_half=mate_tok_b2,
                mate_recv=None,
                my_pair_bf16=my_pair_bf16,
                recv_pair_bf16=recv_pair_bf16,
                ffn_pair_buf=ffn_pair_buf,
                b2_scalar_dummy_post=b2_scalar_dummy_post,
                b2_scalar_dummy_cols=b2_scalar_dummy_cols,
                exp_3d_buf=exp_3d_buf,
                sems=sems,
                rpad_refs=rpad_refs_b3,
                quest_refs=quest_refs_b3,
                written_cnt_smem_ref=written_cnt_smem_ref,
                rpad_bkv_sems=rpad_bkv_sems,
                rpad_cache_write_sem=rpad_cache_write_sem,
                quest_dma_sem=quest_dma_sem,
                sync_entry_barrier=True,
                prestarted_w_qkv_dma=step_b3_hoist_w_pre,
                prestarted_w_gate_dma=step_b3_hoist_w_gate,
                qkv_vmem_override=qkv_vmem_b2,
                moe_full_override=moe_full_b2,
            )

        if has_rpad and split_b2_rpad and not final_norm_only:
            n_shared = 2 if rpa_skip_kv_write else 3

            def _run_b3_split34(*shared_refs) -> None:
                sh_it = iter(shared_refs)
                rpad_q_vmem = next(sh_it)
                rpad_kv_vmem = None if rpa_skip_kv_write else next(sh_it)
                rpad_gate_vmem = next(sh_it)
                b2_out_kv = out_kv_merged_ref if rpa_skip_kv_write else rpad_kv_vmem

                def _run_b3_b2_only(*b2_refs) -> None:
                    (
                        next_in_vmem, qkv_vmem_b2, moe_full_b2, mate_tok_b2,
                        my_pair_bf16, recv_pair_bf16, ffn_pair_buf, exp_3d_buf,
                        w_qkv_buf, w_gate_buf,
                    ) = _unpack_b3_s3_base(iter(b2_refs))
                    qkv_vmem_slice = qkv_vmem_b2
                    mate_tok_slice = mate_tok_b2.at[pl.ds(0, rows_per_rank), :]
                    moe_full_slice = moe_full_b2
                    _run_chip_b2_vmem_core(
                        stream_chip_hbm,
                        moe_sh_vmem,
                        w_post_hbm,
                        s_post_ref,
                        post_ff_gain_ref,
                        pf_alpha_ref,
                        pf_beta_ref,
                        next_in_gain_ref,
                        next_w_qkv_hbm,
                        next_s_qkv_ref,
                        next_w_gate_hbm,
                        next_s_gate_ref,
                        cos_sin_ref,
                        out_stream_chip_hbm,
                        rpad_q_vmem,
                        b2_out_kv,
                        rpad_gate_vmem,
                        w_post_buf,
                        w_qkv_buf,
                        w_gate_buf,
                        s_buf,
                        ffn_pair_buf,
                        next_in_vmem,
                        qkv_vmem_slice,
                        mate_tok_slice,
                        moe_full_slice,
                        b2_scalar_dummy_post,
                        my_pair_bf16,
                        recv_pair_bf16,
                        ffn_pair_buf,
                        b2_scalar_dummy_cols,
                        exp_3d_buf,
                        sems["w_post_sem"],
                        sems["w_qkv_sem"],
                        sems["w_gate_sem"],
                        sems["s_in_sem"],
                        sems["s_out_sem"],
                        sems["c1a_send"],
                        sems["c1a_recv"],
                        sems["ag_log_send"],
                        sems["ag_log_recv"],
                        sems["ag_exp_d2d_send"],
                        sems["ag_exp_d2d_recv"],
                        sems["pre_send"],
                        sems["pre_recv"],
                        sems["ag_exp_send"],
                        sems["ag_exp_recv"],
                        sems["ag_log_send"],
                        sems["ag_log_recv"],
                        sems["c1c_send"],
                        sems["c1c_recv"],
                        world_size=world_size,
                        sharded_moe_in=sharded_moe_in,
                        post_ff_eps=post_ff_eps,
                        post_ff_scale_input=post_ff_scale_input,
                        next_in_eps=next_in_eps,
                        next_in_scale_input=next_in_scale_input,
                        fuse_qkv_epi=fuse_qkv_epi,
                        qkv_norm_eps=qkv_norm_eps,
                        query_scale=query_scale,
                        k_scale=k_scale,
                        v_scale=v_scale,
                        has_rope=has_rope,
                        interpret_mode=interpret_mode,
                        skip_barrier_signal=False,
                        skip_barrier_wait=False,
                        skip_stream_load=True,
                        skip_stream_store=False,
                        prestarted_w_post_dma=True,
                        prestarted_w_qkv_dma=step_b3_hoist_w_pre,
                        prestarted_w_gate_dma=step_b3_hoist_w_gate,
                        gate_dst_ref=rpad_gate_vmem,
                        after_qkv_epi_fn=None,
                        defer_stream_store_wait=True,
                        during_in_ici_fn=None,
                        during_in_ici_early=False,
                        **(
                            {"next_in_fp8_act_scale": next_in_fp8_act_scale}
                            if next_in_fp8_act_scale is not None
                            else {}
                        ),
                    )

                pl.run_scoped(_run_b3_b2_only, *step_b3_scope3_shapes)

                def _run_b3_rpad_only(*r_refs) -> None:
                    r_it = iter(r_refs)
                    bkv_vmem_ref = next(r_it)
                    state_vmem_ref = next(r_it)
                    o_vmem_ref = next(r_it)
                    kv_write_vmem_ref = (
                        next(r_it)
                        if ((rpa_kv_pack_dense2 or rpa_kv_pack_bd4) and not rpa_skip_kv_write)
                        else None
                    )
                    init_sv_vmem_ref = (
                        next(r_it)
                        if (
                            rpa_cfg.hoist_new_kv
                            or rpa_use_grp_vec
                            or (rpa_short_cfg is not None)
                        )
                        else None
                    )
                    quest_kmm_vmem_ref, quest_sc_vmem_ref, quest_words_vmem_ref = (
                        _unpack_rpad_quest_refs(r_it, has_quest=rpa_has_quest)
                    )
                    short_meta_smem = (
                        written_cnt_smem_ref.at[pl.ds(rpa_short_meta_off, 4)]
                        if rpa_short_cfg is not None
                        else None
                    )
                    pre_state = _prepare_rpad_dmas_maybe_short(
                        kv_lens_ref=kv_lens_ref,
                        page_indices_ref=page_indices_ref,
                        cu_q_lens_ref=cu_q_lens_ref,
                        cu_kv_lens_ref=cu_kv_lens_ref,
                        distribution_ref=distribution_ref,
                        kv_cache_hbm_ref=kv_cache_hbm_ref,
                        bkv_vmem_ref=bkv_vmem_ref,
                        bkv_sems=rpad_bkv_sems,
                        sliding_window=rpa_sliding_window,
                        cfg=rpa_cfg,
                        one_block_per_seq=rpa_one_block_per_seq,
                        kv_pack_dense2=rpa_kv_pack_dense2,
                        kv_pack_bd4=rpa_kv_pack_bd4,
                        interpret_mode=interpret_mode,
                        b_tokens=rows,
                        init_sv_vmem_ref=init_sv_vmem_ref,
                        use_grp_vec=rpa_use_grp_vec,
                        short_cfg=rpa_short_cfg,
                        short_cap_tokens=rpa_short_cap_tokens,
                        short_meta_smem=short_meta_smem,
                        skip_kv_write=rpa_skip_kv_write,
                    )
                    if rpa_kv_pack_bd4:
                        q_rows_tot = rpad_q_vmem.shape[0]
                        step_q = math.gcd(q_rows_tot, 8)
                        for q0 in range(0, q_rows_tot, step_q):
                            q_sl = pl.ds(q0, step_q)
                            q_lo_2d = rpad_q_vmem[q_sl, pl.ds(0, 8), :].reshape(step_q * 8, 128)
                            q_hi_2d = (
                                jnp.roll(q_lo_2d, 64, axis=1)
                                if interpret_mode
                                else pltpu.roll(q_lo_2d, 64, axis=1)
                            )
                            rpad_q_vmem[q_sl, pl.ds(8, 8), :] = q_hi_2d.reshape(step_q, 8, 128)
                        q_for_rpa = rpad_q_vmem
                    elif world_size == 16:
                        q_for_rpa = rpad_q_vmem.at[:, pl.ds(0, 8), :]
                    else:
                        q_for_rpa = rpad_q_vmem
                    _run_rpad_vmem_maybe_short(
                        kv_lens_ref=kv_lens_ref,
                        page_indices_ref=page_indices_ref,
                        cu_q_lens_ref=cu_q_lens_ref,
                        cu_kv_lens_ref=cu_kv_lens_ref,
                        distribution_ref=distribution_ref,
                        q_vmem_ref=q_for_rpa,
                        kv_merged_vmem_ref=b2_out_kv,
                        gate_vmem_ref=rpad_gate_vmem,
                        kv_cache_hbm_ref=kv_cache_hbm_ref,
                        o_out_vmem_ref=out_gated_ref,
                        updated_kv_cache_hbm_ref=out_kv_cache_hbm_ref,
                        bkv_vmem_ref=bkv_vmem_ref,
                        state_vmem_ref=state_vmem_ref,
                        o_vmem_ref=o_vmem_ref,
                        kv_write_vmem_ref=kv_write_vmem_ref,
                        init_sv_vmem_ref=init_sv_vmem_ref,
                        written_cnt_smem_ref=written_cnt_smem_ref,
                        bkv_sems=rpad_bkv_sems,
                        cache_write_sem=rpad_cache_write_sem,
                        sm_scale=rpa_sm_scale,
                        sliding_window=rpa_sliding_window,
                        k_scale=rpa_k_scale,
                        v_scale=rpa_v_scale,
                        cfg=rpa_cfg,
                        one_block_per_seq=rpa_one_block_per_seq,
                        out_norm_eps=rpa_out_norm_eps,
                        kv_pack_dense2=rpa_kv_pack_dense2,
                        kv_pack_bd4=rpa_kv_pack_bd4,
                        interpret_mode=interpret_mode,
                        prestarted_bkv_state=pre_state,
                        use_grp_vec=rpa_use_grp_vec,
                        skip_kv_write=rpa_skip_kv_write,
                        short_cfg=rpa_short_cfg,
                        short_meta_smem=short_meta_smem,
                        k_summary_hbm_ref=k_summary_hbm_ref,
                        quest_kmm_vmem_ref=quest_kmm_vmem_ref,
                        quest_sc_vmem_ref=quest_sc_vmem_ref,
                        quest_words_vmem_ref=quest_words_vmem_ref,
                        quest_dma_sem=quest_dma_sem,
                        quest_smem_base=rpa_quest_smem_base,
                    )
                    _dma_wait(out_stream_chip_hbm, sems["s_out_sem"].at[0])

                pl.run_scoped(_run_b3_rpad_only, *step_c_scope2_shapes[n_shared:])

            pl.run_scoped(_run_b3_split34, *step_c_scope2_shapes[:n_shared])
            return

        scope3_shapes = step_b3_scope3_shapes + (
            tuple(step_c_scope2_shapes) if has_rpad else ()
        )
        pl.run_scoped(_run_b3_scope3, *scope3_shapes)
        return

    # 2-Scope Step (c): Outer (live + sems) -> Scope 1 (Stage 1..4) -> Scope 2 (b2 + RPAd)
    moe_outer_refs = [next(it) for _ in range(step_c_n_moe_outer)]
    w_pre_pair_buf = next(it)
    s_buf = next(it)
    next_in_vmem = None if scoped_2s_l2 else next(it)
    mate_recv = next(it)
    if interpret_mode:
        send_half = next(it)
        own_half = next(it)
    elif scoped_2s_l2:
        send_half = own_half = None
    else:
        own_half = next_in_vmem.at[:, pl.ds(0, 4096)]
        send_half = next_in_vmem.at[:, pl.ds(4096, 4096)]
    my_pair_bf16 = next(it)
    recv_pair_bf16 = next(it)
    ffn_pair_buf = next(it)
    exp_3d_buf = next(it)
    moe_sh_vmem = next(it) if sharded_moe_in else None
    moe_rep_vmem = (
        next(it)
        if ((not sharded_moe_in) and use_3d_x and (interpret_mode or scoped_2s_l2))
        else None
    )
    if (not interpret_mode) and sharded_moe_in and (r_pair != 8):
        b2_scalar_dummy_post = b2_scalar_dummy_cols = exp_3d_buf
    else:
        b2_scalar_dummy_post = next(it)
        b2_scalar_dummy_cols = next(it)

    o_it_init = iter(moe_outer_refs)
    stitched_outer_only = [
        None if flg else next(o_it_init) for flg in step_c_moe_is_scope1
    ]
    msc_outer = _unpack_muse_sparse_scratch(
        iter(stitched_outer_only),
        ep=world_size,
        scale_block=scale_block,
        num_replicas=num_replicas,
        return_sharded=sharded_moe_in,
        cfg=cfg,
    )
    sems = _unpack_sems(
        it,
        rs_pair_ssem=msc_outer["rs_pair_ssem"],
        rs_chip_ssem=msc_outer["rs_chip_ssem"],
        fan_send_sem=msc_outer["fan_send_sem"],
    )
    if interpret_mode:
        w_post_outer, w_qkv_outer, w_gate_outer = next(it), next(it), next(it)
        w_pre_core_buf = w_pre_pair_buf
    else:
        w_pre_core_buf = (
            w_pre_pair_buf
            if w_pre_pair_buf.shape[1] == pre_pair_cols
            else w_pre_pair_buf.at[:, pl.ds(0, pre_pair_cols)]
        )
        w_mode_eff = (
            "stream3"
            if (cfg.weight_mode == "stream3_k2" and (_H // scale_block) < 16)
            else cfg.weight_mode
        )
        w_post_outer, w_qkv_outer, w_gate_outer = _alias_b2_weights(
            msc_outer["w1_buf"],
            w_pre_pair_buf,
            w_mode=w_mode_eff,
            qkv_cols=qkv_cols,
            gate_cols=gate_cols,
        )

    written_cnt_smem_ref, rpad_bkv_sems, rpad_cache_write_sem = (
        _unpack_rpad_outer_meta(
            it,
            msc_outer,
            world_size=world_size,
            rpa_cfg=rpa_cfg,
            rpa_skip_kv_write=rpa_skip_kv_write,
        )
    )
    quest_dma_sem = (
        _unpack_rpad_quest_sem(
            it,
            msc_outer,
            world_size=world_size,
            rpa_num_slots=rpa_cfg.num_slots,
            rpa_skip_kv_write=rpa_skip_kv_write,
            has_quest=rpa_has_quest,
            quest_sem_slots=(_quest_n_kmm_slots(rpa_cfg) if rpa_has_quest else 0),
        )
        if has_rpad
        else None
    )

    if sharded_moe_in:
        moe_dst_vmem = moe_sh_vmem
    elif (r_pair == 8) and (rows_per_rank == 4) and use_3d_x and (not interpret_mode):
        moe_dst_vmem = mate_recv.at[pl.ds(0, r_pair), :]
    elif use_3d_x:
        moe_dst_vmem = (
            moe_rep_vmem if (interpret_mode or scoped_2s_l2) else next_in_vmem.at[:, pl.ds(0, 4096)]
        )
    else:
        moe_dst_vmem = None

    def _run_scope1(*s1_refs) -> None:
        moe_s1 = list(s1_refs[:step_c_n_moe_scope1])
        b1_s1 = s1_refs[step_c_n_moe_scope1 : step_c_n_moe_scope1 + step_c_n_b1_scope1]
        b1_i_s1 = s1_refs[step_c_n_moe_scope1 + step_c_n_b1_scope1 :]

        if scoped_2s_l2 and (not interpret_mode):
            b1_ni_s1 = b1_s1[-1]
            b1_s1_core = b1_s1[:-1]
            s1_own_half = b1_ni_s1.at[:, pl.ds(0, 4096)]
            s1_send_half = b1_ni_s1.at[:, pl.ds(4096, 4096)]
        else:
            b1_s1_core = b1_s1
            s1_own_half = own_half
            s1_send_half = send_half

        o_it = iter(moe_outer_refs)
        s1_it = iter(moe_s1)
        stitched_moe = [next(s1_it) if flg else next(o_it) for flg in step_c_moe_is_scope1]
        msc = _unpack_muse_sparse_scratch(
            iter(stitched_moe),
            ep=world_size,
            scale_block=scale_block,
            num_replicas=num_replicas,
            return_sharded=sharded_moe_in,
            cfg=cfg,
        )
        w_router_buf, b1_ephem, exp_in_s1 = _unpack_scope1_b1_refs(
            b1_s1_core,
            msc["w1_buf"],
            world_size=world_size,
            r_pair=r_pair,
            half=half,
            use_xy=use_xy,
            need_b1_exp_in=need_b1_exp_in,
            interpret_mode=interpret_mode,
        )
        if use_3d_x:
            expert_in_vmem = None
        elif (not interpret_mode) and sharded_moe_in:
            expert_in_vmem = next_in_vmem.at[:, pl.ds(0, 4096)]
        else:
            expert_in_vmem = exp_in_s1
        wo_buf = (
            b1_i_s1[0]
            if interpret_mode
            else _alias_wo_buf(
                msc["w1_buf"], msc["w2_buf"], w_mode=msc["w_mode"], o_in=o_in, half=half,
            )
        )
        _run_stage1_4_b1_moe(
            msc=msc,
            w_pre_core_buf=w_pre_core_buf,
            wo_buf=wo_buf,
            w_router_buf=w_router_buf,
            s_buf=s_buf,
            send_half=s1_send_half,
            mate_recv=mate_recv,
            own_half=s1_own_half,
            b1_ephem=b1_ephem,
            my_pair_bf16=my_pair_bf16,
            recv_pair_bf16=recv_pair_bf16,
            ffn_pair_buf=ffn_pair_buf,
            exp_3d_buf=exp_3d_buf,
            moe_dst_vmem=(moe_dst_vmem if moe_dst_vmem is not None else expert_in_vmem),
            expert_in_vmem=expert_in_vmem,
            w_post_buf=w_post_outer,
            w_qkv_buf=w_qkv_outer,
            w_gate_buf=w_gate_outer,
            sems=sems,
        )

    pl.run_scoped(_run_scope1, *step_c_scope1_shapes)

    def _run_scope2(*s2_refs) -> None:
        ni_s2 = s2_refs[-1] if scoped_2s_l2 else next_in_vmem
        s2_core = s2_refs[:-1] if scoped_2s_l2 else s2_refs
        s2_iter = iter(s2_core)
        rpad_refs_s2 = _unpack_rpad_scope_refs(
            s2_iter,
            rpa_skip_kv_write=rpa_skip_kv_write,
            rpa_kv_pack_dense2=rpa_kv_pack_dense2,
            rpa_kv_pack_bd4=rpa_kv_pack_bd4,
            rpa_cfg=rpa_cfg,
            rpa_use_grp_vec=rpa_use_grp_vec,
            has_short_full=(rpa_short_cfg is not None),
        )
        quest_refs_s2 = _unpack_rpad_quest_refs(s2_iter, has_quest=rpa_has_quest)
        _run_stage5_6_b2_rpad(
            moe_dst_vmem=moe_dst_vmem,
            w_post_buf=w_post_outer,
            w_qkv_buf=w_qkv_outer,
            w_gate_buf=w_gate_outer,
            s_buf=s_buf,
            next_in_vmem=ni_s2,
            send_half=send_half,
            mate_recv=mate_recv,
            my_pair_bf16=my_pair_bf16,
            recv_pair_bf16=recv_pair_bf16,
            ffn_pair_buf=ffn_pair_buf,
            b2_scalar_dummy_post=b2_scalar_dummy_post,
            b2_scalar_dummy_cols=b2_scalar_dummy_cols,
            exp_3d_buf=exp_3d_buf,
            sems=sems,
            rpad_refs=rpad_refs_s2,
            quest_refs=quest_refs_s2,
            written_cnt_smem_ref=written_cnt_smem_ref,
            rpad_bkv_sems=rpad_bkv_sems,
            rpad_cache_write_sem=rpad_cache_write_sem,
            quest_dma_sem=quest_dma_sem,
            sync_entry_barrier=scoped_2s_l2,
        )

    pl.run_scoped(_run_scope2, *step_c_scope2_shapes)


def _b1_moe_b2_chip_sharded_kernel(*all_refs, **kwargs) -> None:
    """Fused Step (b) ``[chip_b1 + muse_sparse(fb0) + chip_b2]`` Pallas kernel body."""
    _b1_moe_b2_chip_sharded_impl(all_refs, has_rpad=False, **kwargs)


def _b1_moe_b2_rpad_chip_sharded_kernel(*all_refs, **kwargs) -> None:
    """Fused Step (c) ``[chip_b1 + muse_sparse(3d) + chip_b2 + RPAd]`` Pallas kernel body."""
    _b1_moe_b2_chip_sharded_impl(all_refs, has_rpad=True, **kwargs)


def _b1_moe_fnorm_chip_sharded_kernel(*all_refs, **kwargs) -> None:
    """Fused L61 ``[chip_b1 + muse_sparse + post_ff_norm + final_norm]`` Pallas kernel body."""
    _b1_moe_b2_chip_sharded_impl(all_refs, has_rpad=False, final_norm_only=True, **kwargs)


def _prepare_chip_b1_moe_b2_setup(
    rank: jax.Array,
    stream_chip: jax.Array,
    gated_attn: jax.Array,
    wo_w8k: jax.Array,
    wo_scale: jax.Array,
    pa_alpha: jax.Array,
    pa_beta: jax.Array,
    pre_ff_gain: jax.Array,
    w_pre_pair_w8k: jax.Array,
    w_pre_pair_scale: jax.Array,
    w_router_km: jax.Array,
    pre_exp_gain: jax.Array,
    bias: jax.Array,
    w1: jax.Array,
    s1: jax.Array,
    w2: jax.Array,
    s2: jax.Array,
    post_exp_norm: jax.Array,
    w_post_tp2_w8k: jax.Array,
    s_post_tp2: jax.Array,
    post_ff_gain: jax.Array,
    pf_alpha: jax.Array,
    pf_beta: jax.Array,
    next_in_gain: jax.Array,
    next_w_qkv_w8k: jax.Array | None,
    next_s_qkv: jax.Array | None,
    next_w_gate_w8k: jax.Array | None,
    next_s_gate: jax.Array | None,
    cos_sin_step: jax.Array | None,
    rep_w1: jax.Array | None,
    rep_s1: jax.Array | None,
    rep_w2: jax.Array | None,
    rep_s2: jax.Array | None,
    replica_meta: jax.Array | None,
    spec_home_slot: jax.Array | None,
    free_params: jax.Array | None,
    *,
    world_size: int,
    fuse_qkv_epi: bool,
    config: SparseDecodeConfig | None,
    interpret,
    has_rpad: bool = False,
    final_norm_only: bool = False,
    pre_exp_fp8_act_scale: float | None = None,
    next_in_fp8_act_scale: float | None = None,
    b1_supports_fp8: bool = _CHIP_B1_SUPPORTS_PRE_EXP_FP8,
    force_3scope: bool | None = None,
) -> dict:
    """Validate shapes and construct shared specs/scratches for Step (b), Step (c), and L61."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"b1_moe_b2 superkernel requires world_size in {SUPPORTED_WORLD_SIZES}, got {world_size}"
        )
    rows, o_in = gated_attn.shape
    r_pair, hidden = stream_chip.shape
    n_chips = world_size // 2
    two_pair = 2 * r_pair
    four_pair = 4 * r_pair
    _, raw_pre_pair_cols = w_pre_pair_w8k.shape
    pre_pair_cols = raw_pre_pair_cols // 2 if raw_pre_pair_cols == _H else raw_pre_pair_cols
    h_pre = 2 * pre_pair_cols
    _, n_exp = w_router_km.shape
    _, raw_post_cols = w_post_tp2_w8k.shape
    post_cols = raw_post_cols // 2 if raw_post_cols == 2 * _H else raw_post_cols
    if final_norm_only:
        qkv_cols = 0
        gate_cols = 0
    else:
        _, qkv_cols = next_w_qkv_w8k.shape
        _, gate_cols = next_w_gate_w8k.shape

    valid_rows = (32, 64, 128, 256, 384, 512) if world_size == 8 else (64, 128, 256, 384, 512)
    if (
        rows not in valid_rows
        or rows != n_chips * r_pair
        or r_pair < 8
        or r_pair % 8 != 0
        or hidden != 8192
        or h_pre != _H
        or n_exp != _E_TOTAL
        or post_cols != _H
        or w_post_tp2_w8k.shape[0] != _H
    ):
        raise ValueError(
            f"Unsupported b1_moe_b2 shapes world_size={world_size}, stream={stream_chip.shape}, "
            f"gated={gated_attn.shape}, w_pre={w_pre_pair_w8k.shape}, w_post={w_post_tp2_w8k.shape}"
        )

    scale_block = _H // s1.shape[1]
    if scale_block not in (16, 256, 512):
        raise ValueError(f"Expected K16/K256/K512 scales, got s1.shape={s1.shape}")

    rep_args = (rep_w1, rep_s1, rep_w2, rep_s2, replica_meta)
    has_replicas = any(a is not None for a in rep_args)
    if has_replicas:
        if any(a is None for a in rep_args):
            raise ValueError(
                "All of rep_w1, rep_s1, rep_w2, rep_s2, replica_meta must be provided together"
            )
        num_replicas = int(rep_w1.shape[0])
    else:
        num_replicas = 0

    if config is None:
        import dataclasses

        base_cfg = default_sparse_decode_config(rows, world_size, scale_block)
        safe_wm = (
            base_cfg.weight_mode
            if base_cfg.weight_mode in ("stream3", "half_n")
            else ("stream3" if rows <= 64 else "half_n")
        )
        l61_kw = (
            {"nc1024_small_m": True}
            if (final_norm_only and hasattr(base_cfg, "nc1024_small_m"))
            else {}
        )
        config = dataclasses.replace(
            base_cfg,
            weight_mode=safe_wm,
            pair_rs=True,
            bridge_ag=(world_size == 16) or base_cfg.bridge_ag,
            **l61_kw,
        )

    rows_per_rank = rows // world_size
    sharded_moe_in = rows_per_rank >= 8 and (rows_per_rank % 8 == 0)
    half = hidden // 2
    q_cols = half // 2
    is_r16 = w_router_km.dtype == jnp.bfloat16
    use_xy = world_size == 8 and r_pair >= 16
    use_pair_rs = config.pair_rs and (world_size in (8, 16))
    if world_size == 16 and not use_pair_rs:
        raise ValueError(
            "TP=16 b1_moe_b2 superkernel requires config.pair_rs=True to stay <= 64 DMA semaphores"
        )
    has_rope = bool(fuse_qkv_epi and cos_sin_step is not None)
    cs_in = cos_sin_step[:rows] if (has_rope and cos_sin_step.shape[0] != rows) else cos_sin_step

    vmem, hbm, sem = pltpu.VMEM, pltpu.HBM, pltpu.SemaphoreType.DMA
    v_sp, h_sp = pl.BlockSpec(memory_space=vmem), pl.BlockSpec(memory_space=hbm)
    if isinstance(interpret, bool):
        interpret_arg = (
            pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
            if interpret
            else False
        )
    else:
        interpret_arg = interpret
    interpret_mode = interpret_arg is not False

    moe_scratch = build_muse_sparse_scratch_shapes(
        ep=world_size,
        batch_size=rows,
        scale_block=scale_block,
        s1_dtype=s1.dtype,
        s2_dtype=s2.dtype,
        num_replicas=num_replicas,
        return_sharded=sharded_moe_in,
        config=config,
        interpret=interpret_mode,
    )
    use_3d_x = config.row_mode != "dense"
    # Wave-54 (w70): L61 final_norm_only at B=128 uses 3-scope (when sharded_moe_in=True,
    # r_pair>=16), freeing ~20 MiB VMEM (cures TP=16 B=128 k256 r4 63.46M > 63.00M OOM,
    # #11722) and activating pack_smem_d2d2 + Bubble A with 0 extra HBM DMAs (0-ULP).
    use_3scope = (
        bool(force_3scope)
        if force_3scope is not None
        else ((rows >= 128) if (final_norm_only and sharded_moe_in) else (rows > 128))
    )
    if use_3scope and not sharded_moe_in:
        raise ValueError(
            f"3-scope decode superkernel requires sharded_moe_in=True, got B={rows}, world_size={world_size}"
        )
    lhs_fp8_direct_gather = (
        (scale_block >= 256)
        and bool(getattr(config, "lhs_fp8", False))
        and (getattr(config, "lhs_fp8_mode", "") != "perrow")
    )
    eff_pre_exp_fp8_scale, eff_next_in_fp8_scale, l2_packed_i32 = _resolve_decode_fp8_bridge_plan(
        use_3scope=use_3scope,
        has_rpad=has_rpad,
        use_3d_x=use_3d_x,
        rows=rows,
        r_pair=r_pair,
        hidden=hidden,
        final_norm_only=final_norm_only,
        lhs_fp8_direct_gather=lhs_fp8_direct_gather,
        pre_exp_fp8_act_scale=pre_exp_fp8_act_scale,
        next_in_fp8_act_scale=next_in_fp8_act_scale,
        b1_supports_fp8=b1_supports_fp8,
        b2_supports_packed_i32=_CHIP_B2_SUPPORTS_NEXT_IN_PACKED_I32,
    )
    scoped_2s_l2 = (not use_3scope) and (eff_next_in_fp8_scale is not None)
    scoped_2s_l2_i32 = scoped_2s_l2 and l2_packed_i32
    scoped_2s_l2_next_in_shape = (
        (vmem((rows, hidden // 512, 128), jnp.int32),)
        if scoped_2s_l2_i32
        else ((vmem((rows, hidden), jnp.float8_e4m3fn),) if scoped_2s_l2 else ())
    )
    w_pre_cols_buf = pre_pair_cols if interpret_mode else max(pre_pair_cols, qkv_cols + gate_cols)
    alias_mate_recv = (
        (not has_rpad)
        and (not use_3scope)
        and (not interpret_mode)
        and config.row_mode != "dense"
        and config.norm_f32_stage
        and (not config.loop32_in_tile)
        and (not (scale_block >= 256 and config.lhs_fp8))
        and (2 * config.tile_m >= rows)
    )
    v_w_pre_pair_buf = vmem((hidden, w_pre_cols_buf), w_pre_pair_w8k.dtype)
    v_w_router_buf = vmem((hidden, n_exp), w_router_km.dtype)
    v_s_buf = vmem((r_pair, hidden), jnp.float32)
    v_next_in_vmem = vmem((rows, hidden), jnp.bfloat16)
    v_mate_recv = [] if alias_mate_recv else [vmem((rows, half), jnp.bfloat16)]
    v_interp_halves = (
        [vmem((rows, half), jnp.bfloat16), vmem((rows, half), jnp.bfloat16)]
        if interpret_mode
        else []
    )
    v_rs1_a = vmem(
        (two_pair, q_cols) if use_xy else ((four_pair, half) if world_size == 16 else (8, 128)),
        jnp.bfloat16,
    )
    v_rs1_b = vmem((two_pair, q_cols) if use_xy else (two_pair, half), jnp.bfloat16)
    v_rs2_a = vmem((r_pair, q_cols) if use_xy else (r_pair, half), jnp.bfloat16)
    v_rs_slice_shapes = [v_rs1_a, v_rs1_b, v_rs2_a]
    v_rs2_b = vmem(
        (r_pair, q_cols) if use_xy else ((r_pair, half) if r_pair == 8 else (8, 128)),
        jnp.bfloat16,
    )
    v_my_pair_bf16 = vmem((r_pair, half), jnp.bfloat16)
    v_recv_pair_bf16 = vmem((r_pair, half), jnp.bfloat16)
    v_sq_pair_pa = vmem((r_pair, 128), jnp.float32)
    v_ffn_pair = vmem((r_pair, hidden), jnp.bfloat16)
    v_router_pair = vmem((8, 128) if is_r16 else (r_pair, hidden), jnp.float32)
    v_pre_my = vmem((r_pair, pre_pair_cols), jnp.bfloat16)
    v_pre_mate = (
        vmem((r_pair, pre_pair_cols), jnp.bfloat16)
        if r_pair == 8
        else vmem((r_pair, 128), jnp.float32)
    )
    v_sq_pair_pre = vmem((r_pair, 128), jnp.float32)
    v_exp_3d = vmem((n_chips, 8, h_pre) if r_pair == 8 else (8, 128), jnp.bfloat16)
    v_logits = vmem((rows, n_exp), jnp.float32)
    v_exp_in = (
        [vmem((rows, h_pre), jnp.bfloat16)]
        if ((not use_3d_x) and (interpret_mode or not sharded_moe_in))
        else []
    )
    v_moe_sh = [vmem((rows_per_rank, h_pre), jnp.bfloat16)] if sharded_moe_in else []
    v_moe_rep = (
        [vmem((rows, h_pre), jnp.bfloat16)]
        if ((not sharded_moe_in) and use_3d_x and (interpret_mode or scoped_2s_l2))
        else []
    )
    v_b2_dummy_post = vmem((8, 128), jnp.bfloat16)
    v_b2_dummy_cols = vmem((8, 128), jnp.bfloat16)

    outer_sems = [
        sem((1,)),  # w_pre_sem
        sem((1,)),  # w_router_sem
        sem((1,)),  # s_in_sem
        sem((1,)),  # s_out_sem
        *(
            [
                sem((1,)),  # w_post_sem
                sem((1,)),  # w_qkv_sem
                sem((1,)),  # w_gate_sem
            ]
            if (sharded_moe_in or world_size == 8)
            else []
        ),
        sem((1,)),  # c1a_send
        sem((1,)),  # c1a_recv
        sem((3 if use_xy else 1,)),  # rs1_send
        sem((3 if use_xy else 1,)),  # rs1_recv
        *(([sem((2,)), sem((2,))]) if use_xy else []),
        *(
            [
                sem((1,)),  # c1c_send
                sem((1,)),  # c1c_recv
                sem((1,)),  # pre_send
                sem((1,)),  # pre_recv
                sem((1,)),  # ag_exp_d2d_send
                sem((1,)),  # ag_exp_d2d_recv
                sem((n_chips - 1,)),  # ag_exp_recv
                sem((n_chips - 1,)),  # ag_log_recv
            ]
            if (sharded_moe_in or world_size == 8)
            else [
                sem((n_chips - 1,)),  # ag_log_recv (disjoint from Stage-4 fan_*)
            ]
        ),
        *(() if use_pair_rs else [sem((n_chips - 1,)), sem((n_chips - 1,))]),
    ]
    v_interp_wo = (
        [
            vmem(
                (2, (2 * o_in if (2 * wo_w8k.shape[1] == hidden) else o_in), half),
                wo_w8k.dtype,
            )
        ]
        if interpret_mode
        else []
    )
    v_interp_b2 = (
        (
            [vmem((_H, post_cols), w_post_tp2_w8k.dtype)]
            if final_norm_only
            else [
                vmem((_H, post_cols), w_post_tp2_w8k.dtype),
                vmem((hidden, qkv_cols), next_w_qkv_w8k.dtype),
                vmem((hidden, gate_cols), next_w_gate_w8k.dtype),
            ]
        )
        if interpret_mode
        else []
    )
    shared_scratch = [
        v_w_pre_pair_buf,
        v_w_router_buf,
        v_s_buf,
        v_next_in_vmem,
        *v_mate_recv,
        *v_interp_halves,
        *v_rs_slice_shapes,
        v_rs2_b,
        v_my_pair_bf16,
        v_recv_pair_bf16,
        v_sq_pair_pa,
        v_ffn_pair,
        v_router_pair,
        v_pre_my,
        v_pre_mate,
        v_sq_pair_pre,
        v_exp_3d,
        v_logits,
        *v_exp_in,
        *v_moe_sh,
        *v_moe_rep,
        v_b2_dummy_post,
        v_b2_dummy_cols,
        *outer_sems,
        *v_interp_wo,
        *v_interp_b2,
    ]

    b3_idx_map = _unpack_muse_sparse_scratch(
        iter(range(len(moe_scratch))),
        ep=world_size,
        scale_block=scale_block,
        num_replicas=num_replicas,
        return_sharded=sharded_moe_in,
        cfg=config,
    )
    b3_n_route_sc = 6 if config.row_mode == "dense" else 12
    b3_outer_vmem = {b3_idx_map["w1_buf"]}
    b3_s12_vmem = {
        *range(b3_n_route_sc),
        b3_idx_map["s1_buf"],
        b3_idx_map["w2_buf"],
        b3_idx_map["s2_buf"],
        b3_idx_map["gain_f32_buf"],
        b3_idx_map["x_3d_buf"],
    }
    step_b3_moe_scope_tier = tuple(
        0
        if (getattr(sp, "memory_space", None) != vmem or idx in b3_outer_vmem)
        else (1 if idx in b3_s12_vmem else 2)
        for idx, sp in enumerate(moe_scratch)
    )
    x_3d_idx = b3_idx_map["x_3d_buf"]
    step_b3_moe_outer = [
        sp for sp, tier in zip(moe_scratch, step_b3_moe_scope_tier) if tier == 0
    ]
    # Wave-55 (w71): at B=384 (rows > 256), r_pair*4096 can alias w1_buf[1] ONLY when
    # w1_buf[0] holds wo (NOT w_pre+wo!). Here TP=16 B=384 uses wo_tp2 (2*512=1024 <= 2048 ->
    # o_in == 512 < 1024), so w1_buf[0] is (512,4096) u32 = (1024,4096) fp8! And in 3-scope,
    # own_half/send_half (384,4096)bf16 = 3.0M each fit inside w1_buf[1] (4.0M)!
    # Keep step_b3_s12_shapes x_3d_buf packed i32 at rows>256 when eff_pre_exp_fp8_scale is active.
    step_b3_s12_shapes = tuple(
        (
            vmem((rows, h_pre // 512, 128), jnp.int32)
            if (eff_pre_exp_fp8_scale is not None and idx == x_3d_idx)
            else sp
        )
        for idx, (sp, tier) in enumerate(zip(moe_scratch, step_b3_moe_scope_tier))
        if tier == 1
    )
    step_b3_moe_scope2 = tuple(
        sp for sp, tier in zip(moe_scratch, step_b3_moe_scope_tier) if tier == 2
    )
    step_b3_hoist_w_pre = (not final_norm_only) and (rows <= 256) and (qkv_cols + gate_cols <= pre_pair_cols)
    step_b3_hoist_w_gate = step_b3_hoist_w_pre
    step_b3_w_pre_cols = pre_pair_cols
    v_interp_b3_post = (
        [vmem((_H, post_cols), w_post_tp2_w8k.dtype)] if interpret_mode else []
    )
    step_b3_outer_scratch = [
        *step_b3_moe_outer,
        *(
            [vmem((hidden, step_b3_w_pre_cols), w_pre_pair_w8k.dtype)]
            if step_b3_hoist_w_pre
            else []
        ),
        v_s_buf,
        *v_moe_sh,
        v_b2_dummy_post,
        v_b2_dummy_cols,
        *outer_sems,
        *v_interp_b3_post,
    ]
    is_tp2_wo_setup = 2 * wo_w8k.shape[1] == hidden
    alias_b3_s1_in_w1 = (
        use_3scope
        and (rows > 256)
        and (not interpret_mode)
        and (not final_norm_only)
        and (half == 4096)
        and (2 * rows <= 1024)
        and (moe_scratch[b3_idx_map["w1_buf"]].shape == (2, 512, 4096))
        and (not (is_tp2_wo_setup and o_in == 1024))
    )
    alias_fnorm_s1_in_w1 = (
        use_3scope
        and final_norm_only
        and (rows > 256)
        and (not interpret_mode)
        and (half == 4096)
        and (moe_scratch[b3_idx_map["w1_buf"]].shape == (2, 512, 4096))
        and ((rows + 3 * r_pair <= 1024) if use_xy else (rows + 7 * r_pair <= 1024))
    )
    # Also free w_router_buf/mate_recv? Better: on TP=16 B=384, pre_exp L1 stays BF16 -> s12 exp_in is 6M.
    # Instead, hoist only w_router_buf into w1_buf? Wait: s12 vs s1 lifetime: s1 lives INSIDE s12!
    # In s1, w1_buf[1] is 4.0 MiB (1024, 4096) bf16, and 2*384 = 768 rows = 3.0 MiB!
    # The remaining 1.0 MiB = (256, 4096) bf16 can ALSO hold pre_my_half & pre_mate_half ((48,4096)x2 = 0.75M)
    # OR rs1_a/b + rs2_a/b on non-use_xy (world_size==16: 4*48 + 2*48 + 48 = 336 rows? No, 1024-768=256).
    # What IS 256 rows? pre_my_half (48, 4096) + pre_mate_half (48, 4096) + sq_pair_pa (48, 128) = 96 rows!
    # Wait: pre_my_half & pre_mate_half are ONLY needed AFTER _own_pa_sq finishes, and own_half/send_half
    # are ONLY needed until op_c1c finishes... wait pre_my_half shares lifetime with own_half ONLY during
    # Stage 4 (pre-FFN -> pre_my_half). Still: 768 + 48 + 48 = 864 <= 1024 rows! Totally disjoint!
    v_w_pre_core = (
        []
        if step_b3_hoist_w_pre
        else [vmem((hidden, pre_pair_cols), w_pre_pair_w8k.dtype)]
    )
    reuse_b3_sq = use_3scope and (not interpret_mode) and (r_pair != 8)
    step_b3_scope1_shapes = tuple(
        [
            *v_w_pre_core,
            v_w_router_buf,
            *(
                []
                if alias_fnorm_s1_in_w1
                else (
                    [vmem((rows, half), jnp.bfloat16)]
                    if (final_norm_only and not interpret_mode)
                    else (
                        [vmem((two_pair if is_tp2_wo_setup else rows, half), jnp.bfloat16)]
                        if alias_b3_s1_in_w1
                        else [
                            vmem((rows, half), jnp.bfloat16),
                            vmem((rows, half), jnp.bfloat16),
                            vmem((rows, half), jnp.bfloat16),
                        ]
                    )
                )
            ),
            *(
                []
                if alias_fnorm_s1_in_w1
                else (
                    []
                    if (alias_b3_s1_in_w1 and is_tp2_wo_setup)
                    else (
                        v_rs_slice_shapes[2:]
                        if (alias_b3_s1_in_w1 and (use_xy or (2 * rows + 6 * r_pair <= 1024)))
                        else v_rs_slice_shapes
                    )
                )
            ),
            v_rs2_b,
            v_my_pair_bf16,
            v_recv_pair_bf16,
            v_ffn_pair,
            v_exp_3d,
            v_logits,
            v_sq_pair_pa,
            v_router_pair,
            v_pre_my,
            v_pre_mate,
            *([] if reuse_b3_sq else [v_sq_pair_pre]),
            *v_interp_wo,
        ]
    )
    step_b3_scope3_shapes = (
        (
            vmem((r_pair, _H), jnp.bfloat16),
            vmem((rows_per_rank, _H), jnp.bfloat16),
            v_my_pair_bf16,
            v_recv_pair_bf16,
            v_ffn_pair,
        )
        if final_norm_only
        else (
            (
                vmem((rows, hidden // 512, 128), jnp.int32)
                if l2_packed_i32
                else vmem(
                    (rows, hidden),
                    jnp.float8_e4m3fn if eff_next_in_fp8_scale is not None else jnp.bfloat16,
                )
            ),
            vmem((rows, qkv_cols), jnp.bfloat16),
            vmem((r_pair, _H), jnp.bfloat16),
            vmem((rows_per_rank, _H), jnp.bfloat16),
            v_my_pair_bf16,
            v_recv_pair_bf16,
            v_ffn_pair,
            *(
                ()
                if step_b3_hoist_w_pre
                else (vmem((hidden, qkv_cols), next_w_qkv_w8k.dtype),)
            ),
            *(
                ()
                if step_b3_hoist_w_gate
                else (vmem((hidden, gate_cols), next_w_gate_w8k.dtype),)
            ),
        )
    )

    is_dense_cfg = config.row_mode == "dense"
    n_route_sc = 6 if is_dense_cfg else 12
    n_rep_sc = (
        0
        if num_replicas == 0
        else (4 if (is_dense_cfg or config.static_holder_mask) else 5)
    )
    w1_idx = n_route_sc + n_rep_sc
    moe_is_scope1 = tuple(
        (idx != w1_idx) and (getattr(sp, "memory_space", None) == vmem)
        for idx, sp in enumerate(moe_scratch)
    )
    moe_outer = [sp for sp, flg in zip(moe_scratch, moe_is_scope1) if not flg]
    moe_scope1 = [
        (
            vmem((rows, h_pre // 512, 128), jnp.int32)
            if ((not use_3scope) and eff_pre_exp_fp8_scale is not None and idx == x_3d_idx)
            else sp
        )
        for idx, (sp, flg) in enumerate(zip(moe_scratch, moe_is_scope1))
        if flg
    ]
    reuse_2s_b2_dummy = (not interpret_mode) and sharded_moe_in and (r_pair != 8)
    outer_shared_vmem = [
        v_w_pre_pair_buf,
        v_s_buf,
        *([] if scoped_2s_l2 else [v_next_in_vmem]),
        *v_mate_recv,
        *v_interp_halves,
        v_my_pair_bf16,
        v_recv_pair_bf16,
        v_ffn_pair,
        v_exp_3d,
        *v_moe_sh,
        *v_moe_rep,
        *([] if reuse_2s_b2_dummy else [v_b2_dummy_post, v_b2_dummy_cols]),
    ]
    alias_rs_in_w1 = _can_alias_scope1_rs_in_w1(
        moe_scratch[w1_idx].shape, r_pair=r_pair, interpret_mode=interpret_mode
    )
    reuse_2s_sq_pair = (not interpret_mode) and (r_pair != 8)
    scope1_b1_vmem = [
        v_w_router_buf,
        *([] if alias_rs_in_w1 else [v_rs1_a, v_rs1_b, v_rs2_a, v_rs2_b]),
        v_sq_pair_pa,
        v_router_pair,
        v_pre_my,
        v_pre_mate,
        *([] if reuse_2s_sq_pair else [v_sq_pair_pre]),
        v_logits,
        *v_exp_in,
        *([v_next_in_vmem] if (scoped_2s_l2 and not interpret_mode) else []),
    ]

    bias_2d = bias.reshape(1, _E_TOTAL)
    norm_2d = post_exp_norm.reshape(1, _H)
    has_spec_slot_arg = spec_home_slot is not None
    has_free_params_arg = free_params is not None
    scalar_args = [jnp.atleast_1d(rank).astype(jnp.int32)]
    if has_replicas:
        scalar_args.append(replica_meta)
    if has_spec_slot_arg:
        scalar_args.append(jnp.atleast_1d(spec_home_slot).astype(jnp.int32))
    if has_free_params_arg:
        fp_arg = free_params.reshape(-1).astype(jnp.float32)
        if fp_arg.shape != (4,):
            raise ValueError(f"Expected free_params shape (4,), got {free_params.shape}")
        scalar_args.append(fp_arg)

    b1_in_specs = (
        h_sp, v_sp, h_sp, v_sp, v_sp, v_sp, v_sp, h_sp, v_sp, h_sp, v_sp,
    )
    moe_in_specs = (v_sp, h_sp, h_sp, h_sp, h_sp, v_sp) + (
        (h_sp, h_sp, h_sp, h_sp) if has_replicas else ()
    )
    b2_in_specs = (
        (h_sp, v_sp, v_sp, v_sp, v_sp, v_sp)
        if final_norm_only
        else (
            (h_sp, v_sp, v_sp, v_sp, v_sp, v_sp, h_sp, v_sp, h_sp, v_sp)
            + ((v_sp,) if has_rope else ())
        )
    )
    in_specs = b1_in_specs + moe_in_specs + b2_in_specs

    b1_args = (
        stream_chip.astype(jnp.float32),
        gated_attn.astype(jnp.bfloat16),
        wo_w8k,
        _as_dot_scale_f32(wo_scale, hidden),
        _as_2d_f32(pa_alpha, hidden),
        _as_2d_f32(pa_beta, hidden),
        _as_2d_f32(pre_ff_gain, hidden),
        w_pre_pair_w8k,
        _as_dot_scale_f32(w_pre_pair_scale, pre_pair_cols),
        w_router_km,
        _as_2d_f32(pre_exp_gain, h_pre),
    )
    moe_args = (bias_2d, w1, s1, w2, s2, norm_2d) + (
        (rep_w1, rep_s1, rep_w2, rep_s2) if has_replicas else ()
    )
    b2_args = (
        w_post_tp2_w8k,
        _as_dot_scale_f32(s_post_tp2, post_cols),
        _as_2d_f32(post_ff_gain, hidden),
        _as_2d_f32(pf_alpha, hidden),
        _as_2d_f32(pf_beta, hidden),
        _as_2d_f32(next_in_gain, hidden),
    ) + (
        ()
        if final_norm_only
        else (
            next_w_qkv_w8k,
            _as_dot_scale_f32(next_s_qkv, qkv_cols),
            next_w_gate_w8k,
            _as_dot_scale_f32(next_s_gate, gate_cols),
        )
        + ((cs_in,) if has_rope else ())
    )

    return dict(
        rows=rows,
        r_pair=r_pair,
        hidden=hidden,
        qkv_cols=qkv_cols,
        gate_cols=gate_cols,
        scale_block=scale_block,
        num_replicas=num_replicas,
        sharded_moe_in=sharded_moe_in,
        is_r16=is_r16,
        has_rope=has_rope,
        config=config,
        interpret_arg=interpret_arg,
        interpret_mode=interpret_mode,
        alias_mate_recv=alias_mate_recv,
        has_spec_slot_arg=has_spec_slot_arg,
        has_free_params_arg=has_free_params_arg,
        v_sp=v_sp,
        h_sp=h_sp,
        vmem=vmem,
        hbm=hbm,
        sem=sem,
        scalar_args=scalar_args,
        in_specs=in_specs,
        base_call_tensors=(*b1_args, *moe_args, *b2_args),
        scratch_shapes=moe_scratch + shared_scratch,
        use_3scope=use_3scope,
        step_b3_outer_scratch=step_b3_outer_scratch,
        step_b3_moe_scope_tier=step_b3_moe_scope_tier,
        step_b3_n_moe_outer=len(step_b3_moe_outer),
        step_b3_s12_shapes=step_b3_s12_shapes,
        step_b3_scope1_shapes=step_b3_scope1_shapes,
        step_b3_scope2_shapes=step_b3_moe_scope2,
        step_b3_scope3_shapes=step_b3_scope3_shapes,
        step_b3_hoist_w_pre=step_b3_hoist_w_pre,
        step_b3_hoist_w_gate=step_b3_hoist_w_gate,
        alias_b3_s1_in_w1=alias_b3_s1_in_w1,
        pre_exp_fp8_act_scale=eff_pre_exp_fp8_scale,
        next_in_fp8_act_scale=eff_next_in_fp8_scale,
        scoped_2s_l2=scoped_2s_l2,
        scoped_2s_l2_i32=scoped_2s_l2_i32,
        scoped_2s_l2_next_in_shape=scoped_2s_l2_next_in_shape,
        step_c_outer_scratch=moe_outer + outer_shared_vmem + outer_sems + v_interp_b2,
        step_c_moe_is_scope1=moe_is_scope1,
        step_c_n_moe_outer=len(moe_outer),
        step_c_n_moe_scope1=len(moe_scope1),
        step_c_n_b1_scope1=len(scope1_b1_vmem),
        step_c_scope1_shapes=tuple(moe_scope1 + scope1_b1_vmem + v_interp_wo),
    )


def b1_moe_b2_chip_sharded_jax(
    rank: jax.Array,
    stream_chip: jax.Array,
    gated_attn: jax.Array,
    wo_w8k: jax.Array,
    wo_scale: jax.Array,
    pa_alpha: jax.Array,
    pa_beta: jax.Array,
    pre_ff_gain: jax.Array,
    w_pre_pair_w8k: jax.Array,
    w_pre_pair_scale: jax.Array,
    w_router_km: jax.Array,
    pre_exp_gain: jax.Array,
    bias: jax.Array,
    w1: jax.Array,
    s1: jax.Array,
    w2: jax.Array,
    s2: jax.Array,
    post_exp_norm: jax.Array,
    w_post_tp2_w8k: jax.Array,
    s_post_tp2: jax.Array,
    post_ff_gain: jax.Array,
    pf_alpha: jax.Array,
    pf_beta: jax.Array,
    next_in_gain: jax.Array,
    next_w_qkv_w8k: jax.Array,
    next_s_qkv: jax.Array,
    next_w_gate_w8k: jax.Array,
    next_s_gate: jax.Array,
    cos_sin_step: jax.Array | None = None,
    rep_w1: jax.Array | None = None,
    rep_s1: jax.Array | None = None,
    rep_w2: jax.Array | None = None,
    rep_s2: jax.Array | None = None,
    replica_meta: jax.Array | None = None,
    spec_home_slot: jax.Array | None = None,
    free_params: jax.Array | None = None,
    *,
    world_size: int = 8,
    pa_eps: float = 1e-8,
    pre_ff_eps: float = 1e-5,
    pre_ff_scale_input: bool = False,
    router_multiplier: float = 1.0,
    pre_exp_eps: float = 1e-5,
    pre_exp_scale_input: bool = False,
    post_ff_eps: float = 1e-8,
    post_ff_scale_input: bool = True,
    next_in_eps: float = 1e-5,
    next_in_scale_input: bool = False,
    fuse_qkv_epi: bool = True,
    qkv_norm_eps: float = 1e-5,
    query_scale: float = 1.0,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    replica_cost_mode: str = "active",
    ep_axis_name: str = "model",
    config: SparseDecodeConfig | None = None,
    collective_id: int = _W8_CID_BASE + 20,
    interpret: bool = False,
    pre_exp_fp8_act_scale: float | None = None,
    next_in_fp8_act_scale: float | None = None,
):
    """Fused Step (b) superkernel: ``attn_{L} -> MoE_{L} -> attn_{L+1}``."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    st = _prepare_chip_b1_moe_b2_setup(
        rank, stream_chip, gated_attn, wo_w8k, wo_scale, pa_alpha, pa_beta,
        pre_ff_gain, w_pre_pair_w8k, w_pre_pair_scale, w_router_km, pre_exp_gain,
        bias, w1, s1, w2, s2, post_exp_norm,
        w_post_tp2_w8k, s_post_tp2, post_ff_gain, pf_alpha, pf_beta, next_in_gain,
        next_w_qkv_w8k, next_s_qkv, next_w_gate_w8k, next_s_gate,
        cos_sin_step, rep_w1, rep_s1, rep_w2, rep_s2, replica_meta,
        spec_home_slot, free_params,
        world_size=world_size, fuse_qkv_epi=fuse_qkv_epi, config=config, interpret=interpret,
        pre_exp_fp8_act_scale=pre_exp_fp8_act_scale,
        next_in_fp8_act_scale=next_in_fp8_act_scale,
    )
    rows = st["rows"]
    r_pair = st["r_pair"]
    hidden = st["hidden"]
    qkv_cols = st["qkv_cols"]
    gate_cols = st["gate_cols"]
    v_sp, h_sp = st["v_sp"], st["h_sp"]
    scalar_args = st["scalar_args"]
    call_args = (*scalar_args, *st["base_call_tensors"])

    if fuse_qkv_epi:
        out_shape = (
            jax.ShapeDtypeStruct((r_pair, hidden), jnp.float32),
            jax.ShapeDtypeStruct((rows, 16, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((rows, 1, 4, 128), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((rows, gate_cols), jnp.bfloat16),
        )
        out_specs = (h_sp, v_sp, v_sp, v_sp)
    else:
        out_shape = (
            jax.ShapeDtypeStruct((r_pair, hidden), jnp.float32),
            jax.ShapeDtypeStruct((rows, qkv_cols), jnp.bfloat16),
            jax.ShapeDtypeStruct((rows, gate_cols), jnp.bfloat16),
        )
        out_specs = (h_sp, v_sp, v_sp)

    kernel_fn = functools.partial(
        _b1_moe_b2_chip_sharded_kernel,
        world_size=world_size,
        scale_block=st["scale_block"],
        num_replicas=st["num_replicas"],
        sharded_moe_in=bool(st["sharded_moe_in"]),
        replica_cost_mode=replica_cost_mode,
        ep_axis_name=ep_axis_name,
        pa_eps=float(pa_eps),
        pre_ff_eps=float(pre_ff_eps),
        pre_ff_scale_input=bool(pre_ff_scale_input),
        router_multiplier=float(router_multiplier),
        pre_exp_eps=float(pre_exp_eps),
        pre_exp_scale_input=bool(pre_exp_scale_input),
        post_ff_eps=float(post_ff_eps),
        post_ff_scale_input=bool(post_ff_scale_input),
        next_in_eps=float(next_in_eps),
        next_in_scale_input=bool(next_in_scale_input),
        fuse_qkv_epi=bool(fuse_qkv_epi),
        qkv_norm_eps=float(qkv_norm_eps),
        query_scale=float(query_scale),
        k_scale=float(k_scale),
        v_scale=float(v_scale),
        has_rope=st["has_rope"],
        cfg=st["config"],
        has_spec_slot_arg=st["has_spec_slot_arg"],
        has_free_params_arg=st["has_free_params_arg"],
        interpret_mode=st["interpret_mode"],
        alias_mate_recv=st["alias_mate_recv"],
        use_3scope=st["use_3scope"],
        step_b3_n_moe_outer=st["step_b3_n_moe_outer"],
        step_b3_moe_scope_tier=st["step_b3_moe_scope_tier"],
        step_b3_s12_shapes=st["step_b3_s12_shapes"],
        step_b3_scope1_shapes=st["step_b3_scope1_shapes"],
        step_b3_scope2_shapes=st["step_b3_scope2_shapes"],
        step_b3_scope3_shapes=st["step_b3_scope3_shapes"],
        step_b3_hoist_w_pre=st["step_b3_hoist_w_pre"],
        step_b3_hoist_w_gate=st["step_b3_hoist_w_gate"],
        alias_b3_s1_in_w1=st["alias_b3_s1_in_w1"],
        pre_exp_fp8_act_scale=st["pre_exp_fp8_act_scale"],
        next_in_fp8_act_scale=st["next_in_fp8_act_scale"],
    )

    res = pl.pallas_call(
        kernel_fn,
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(scalar_args),
            grid=(1,),
            in_specs=st["in_specs"],
            out_specs=out_specs,
            scratch_shapes=(
                st["step_b3_outer_scratch"] if st["use_3scope"] else st["scratch_shapes"]
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=(63 if rows > 64 else 60) * 1024**2,
            collective_id=collective_id,
            disable_bounds_checks=True,
        ),
        interpret=st["interpret_arg"],
        name=(
            f"muse_w9_b1_moe_b2_b{rows}_tp{world_size}_k{st['scale_block']}"
            f"_r{st['num_replicas']}_{'r16' if st['is_r16'] else 'r32'}"
            f"{'_dfp' if st['has_free_params_arg'] else ''}"
            f"{'_epi_' + ('rope' if st['has_rope'] else 'nope') if fuse_qkv_epi else ''}"
        ),
    )(*call_args)
    if fuse_qkv_epi:
        st_ch, q_3d, kv_m, gate = res
        return st_ch, q_3d.reshape(1, rows, 8, 2, 128), kv_m, gate
    return res


def b1_moe_fnorm_chip_sharded_jax(
    rank: jax.Array,
    stream_chip: jax.Array,
    gated_attn: jax.Array,
    wo_w8k: jax.Array,
    wo_scale: jax.Array,
    pa_alpha: jax.Array,
    pa_beta: jax.Array,
    pre_ff_gain: jax.Array,
    w_pre_pair_w8k: jax.Array,
    w_pre_pair_scale: jax.Array,
    w_router_km: jax.Array,
    pre_exp_gain: jax.Array,
    bias: jax.Array,
    w1: jax.Array,
    s1: jax.Array,
    w2: jax.Array,
    s2: jax.Array,
    post_exp_norm: jax.Array,
    w_post_tp2_w8k: jax.Array,
    s_post_tp2: jax.Array,
    post_ff_gain: jax.Array,
    pf_alpha: jax.Array,
    pf_beta: jax.Array,
    final_gain: jax.Array,
    rep_w1: jax.Array | None = None,
    rep_s1: jax.Array | None = None,
    rep_w2: jax.Array | None = None,
    rep_s2: jax.Array | None = None,
    replica_meta: jax.Array | None = None,
    spec_home_slot: jax.Array | None = None,
    free_params: jax.Array | None = None,
    *,
    world_size: int = 8,
    pa_eps: float = 1e-8,
    pre_ff_eps: float = 1e-5,
    pre_ff_scale_input: bool = False,
    router_multiplier: float = 1.0,
    pre_exp_eps: float = 1e-5,
    pre_exp_scale_input: bool = False,
    post_ff_eps: float = 1e-8,
    post_ff_scale_input: bool = True,
    final_eps: float = 1e-5,
    final_scale_input: bool = False,
    replica_cost_mode: str = "active",
    ep_axis_name: str = "model",
    config: SparseDecodeConfig | None = None,
    collective_id: int = _W8_CID_BASE + 28,
    interpret: bool | object = False,
    pre_exp_fp8_act_scale: float | None = None,
) -> jax.Array:
    """Fused L61 superkernel: ``attn_{L61} -> MoE_{L61} -> post_ff_norm -> final_norm``."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    st = _prepare_chip_b1_moe_b2_setup(
        rank, stream_chip, gated_attn, wo_w8k, wo_scale, pa_alpha, pa_beta,
        pre_ff_gain, w_pre_pair_w8k, w_pre_pair_scale, w_router_km, pre_exp_gain,
        bias, w1, s1, w2, s2, post_exp_norm,
        w_post_tp2_w8k, s_post_tp2, post_ff_gain, pf_alpha, pf_beta, final_gain,
        None, None, None, None, None,
        rep_w1, rep_s1, rep_w2, rep_s2, replica_meta,
        spec_home_slot, free_params,
        world_size=world_size, fuse_qkv_epi=False, config=config, interpret=interpret,
        final_norm_only=True,
        pre_exp_fp8_act_scale=pre_exp_fp8_act_scale,
    )
    rows = st["rows"]
    hidden = st["hidden"]
    scalar_args = st["scalar_args"]
    call_args = (*scalar_args, *st["base_call_tensors"])
    kernel_fn = functools.partial(
        _b1_moe_fnorm_chip_sharded_kernel,
        world_size=world_size,
        scale_block=st["scale_block"],
        num_replicas=st["num_replicas"],
        sharded_moe_in=bool(st["sharded_moe_in"]),
        replica_cost_mode=replica_cost_mode,
        ep_axis_name=ep_axis_name,
        pa_eps=float(pa_eps),
        pre_ff_eps=float(pre_ff_eps),
        pre_ff_scale_input=bool(pre_ff_scale_input),
        router_multiplier=float(router_multiplier),
        pre_exp_eps=float(pre_exp_eps),
        pre_exp_scale_input=bool(pre_exp_scale_input),
        post_ff_eps=float(post_ff_eps),
        post_ff_scale_input=bool(post_ff_scale_input),
        next_in_eps=float(final_eps),
        next_in_scale_input=bool(final_scale_input),
        fuse_qkv_epi=False,
        qkv_norm_eps=1e-5,
        query_scale=1.0,
        k_scale=1.0,
        v_scale=1.0,
        has_rope=False,
        cfg=st["config"],
        has_spec_slot_arg=st["has_spec_slot_arg"],
        has_free_params_arg=st["has_free_params_arg"],
        interpret_mode=st["interpret_mode"],
        alias_mate_recv=st["alias_mate_recv"],
        use_3scope=st["use_3scope"],
        step_b3_n_moe_outer=st["step_b3_n_moe_outer"],
        step_b3_moe_scope_tier=st["step_b3_moe_scope_tier"],
        step_b3_s12_shapes=st["step_b3_s12_shapes"],
        step_b3_scope1_shapes=st["step_b3_scope1_shapes"],
        step_b3_scope2_shapes=st["step_b3_scope2_shapes"],
        step_b3_scope3_shapes=st["step_b3_scope3_shapes"],
        step_b3_hoist_w_pre=st["step_b3_hoist_w_pre"],
        step_b3_hoist_w_gate=st["step_b3_hoist_w_gate"],
        alias_b3_s1_in_w1=st["alias_b3_s1_in_w1"],
        pre_exp_fp8_act_scale=st["pre_exp_fp8_act_scale"],
        next_in_fp8_act_scale=st["next_in_fp8_act_scale"],
    )
    return pl.pallas_call(
        kernel_fn,
        out_shape=jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(scalar_args),
            grid=(1,),
            in_specs=st["in_specs"],
            out_specs=st["v_sp"],
            scratch_shapes=(
                st["step_b3_outer_scratch"] if st["use_3scope"] else st["scratch_shapes"]
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=(63 if rows > 64 else 60) * 1024**2,
            collective_id=collective_id,
            disable_bounds_checks=True,
        ),
        interpret=st["interpret_arg"],
        name=(
            f"muse_w9_b1_moe_fnorm_b{rows}_tp{world_size}_k{st['scale_block']}"
            f"_r{st['num_replicas']}_{'r16' if st['is_r16'] else 'r32'}"
            f"{'_dfp' if st['has_free_params_arg'] else ''}"
        ),
    )(*call_args)


_STEP_C_BASE_MAX_BKV_ROWS = 80 * 512
_STEP_C_GROUP_MAX_BKV_ROWS = 80 * 512
_STEP_C_SWABATCH_WIDE_GRP_MAX_BKV_ROWS = 60 * 512
_STEP_C_LARGE_B_MAX_BKV_ROWS = 16 * 512
_STEP_C_LARGE_B_RING_GRP_MAX_BKV_ROWS = 48 * 512
_STEP_C_B128_MAX_BKV_ROWS = 40 * 512


def _step_c_max_bkv_rows(
    eff_b: int,
    *,
    kv_pack_dense2: bool,
    kv_pack_bd4: bool,
    allow_large_b: bool,
    base_rows: int,
) -> int:
    if not kv_pack_bd4 and eff_b in (128, 256, 384, 512) and (not kv_pack_dense2 or allow_large_b):
        return _STEP_C_B128_MAX_BKV_ROWS
    return _STEP_C_LARGE_B_MAX_BKV_ROWS if eff_b > 64 else base_rows


def resolve_step_c_short_full_plan(
    rpa_mode_str: str,
    *,
    rpa_cfg,
    one_block_per_seq: bool,
    bkv_slot_pages: int,
    sliding_window: int | None,
    pages_per_seq: int,
    phys_page_rows: int,
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
    b_tokens: int,
    max_num_seqs: int,
    shared_group_size: int = 0,
    cap_tokens: int | None = None,
):
    """Return ``(short_cfg, short_cap_tokens)`` for in-kernel short Full-Attn ``swabatch``, or ``(None, 0)``.

    Reuses the exact ``(rpa_cfg.num_slots, bkv_slot_pages, ...)`` VMEM buffer and
    ``bkv_sems`` of the outer ``ring4k``/``w7auto`` Full-Attn plan so short batches
    branch in-kernel via ``@pl.when`` with zero outer ``lax.cond`` overhead.
    Defaults to ``2048`` tokens for ``BD4`` (``g=8, 4p=32<=slot_pg``),
    ``1024`` tokens for uncompressed ``512B`` (``g=4, 2p=8<=slot_pg``, avoiding
    ``w_pg=3/4`` IMEM & ``16 MiB`` bkv overhead on ``1/1K``), ``1024`` tokens for
    ``D2`` ``1/1K`` (``pages_per_seq <= 4``), and ``2048`` tokens for ``D2`` ``8K/1K``
    (``5 <= pages_per_seq <= 32``, ``-94.2 / -74.8 us/pair`` ``B=256`` and
    ``-20.7 / -11.3 us/pair`` ``B=128``, ``7/7``); disabled for ``D2`` LC
    (``pages_per_seq > 32``) so ``D2`` LC pays zero IMEM overhead.
    """
    import dataclasses

    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
        can_use_swabatch_group_runtime,
        parse_decode_fast_config,
    )

    if kv_pack_bd4:
        kv_pack_dense2 = False
    eff_cap = (
        (2048 if (kv_pack_bd4 or (kv_pack_dense2 and pages_per_seq > 4)) else 1024)
        if cap_tokens is None
        else int(cap_tokens)
    )
    page_size = (
        phys_page_rows * 4
        if kv_pack_bd4
        else (phys_page_rows * 2 if kv_pack_dense2 else phys_page_rows)
    )
    if (
        eff_cap <= 0
        or (kv_pack_dense2 and pages_per_seq > 32)
        or sliding_window is not None
        or getattr(rpa_cfg, "duo_sink_tokens", 0) > 0
        or (one_block_per_seq and rpa_cfg.loop_kind != "w7auto")
        or shared_group_size != 0
        or rpa_cfg.loop_kind not in ("ring4k", "w7auto")
        or rpa_cfg.fp8_dots
        or rpa_cfg.num_slots < 2
        or b_tokens < 32
        or max_num_seqs != b_tokens
        or eff_cap < page_size
        or (eff_cap % page_size) != 0
    ):
        return None, 0
    short_pages = eff_cap // page_size
    if pages_per_seq <= short_pages:
        return None, 0

    max_g = 8 if kv_pack_bd4 else 4
    short_grp = 0
    for g in (8, 4, 2):
        if g <= max_g and (b_tokens % g) == 0 and (g * short_pages) <= bkv_slot_pages:
            short_grp = g
            break
    if short_grp < 2:
        return None, 0

    eff_mode = f"{rpa_mode_str},batchfull" if rpa_mode_str else "w8,batchfull"
    base_short = parse_decode_fast_config(
        eff_mode,
        sliding_window=None,
        pages_per_seq=short_pages,
        page_size=page_size,
        decode_query_size=1,
        shared_group=0,
        kv_pack_dense2=kv_pack_dense2,
        kv_pack_bd4=kv_pack_bd4,
        b_tokens=b_tokens,
    )
    raw_toks = set(
        (rpa_mode_str or "").strip().lower().replace(",", "_").replace("-", "_").split("_")
    )
    no_fold = "nofold" in raw_toks
    short_cfg = dataclasses.replace(
        base_short,
        loop_kind="swabatch",
        num_slots=rpa_cfg.num_slots,
        max_ring_pages=short_pages,
        chunk_sz=max(short_pages * page_size, page_size),
        lazy_slot_zero=(rpa_cfg.lazy_slot_zero if kv_pack_dense2 else False),
        coalesce_dma=False,
        hoist_new_kv=False,
        swabatch_group_size=short_grp,
        dense2_group=kv_pack_dense2,
        ring_group_size=1,
        u4_flat=False,
        pv_bf16=rpa_cfg.pv_bf16,
        page_reduce=rpa_cfg.page_reduce,
        fold_col=(not no_fold),
        fold_128=(not no_fold),
    )
    if not can_use_swabatch_group_runtime(
        short_cfg,
        one_block_per_seq=True,
        decode_query_size=1,
        kv_pack_dense2=kv_pack_dense2,
        probe=None,
        b_tokens=b_tokens,
        max_num_seqs=max_num_seqs,
        bkv_slot_pages=bkv_slot_pages,
        has_init_sv=True,
    ):
        return None, 0
    return short_cfg, int(eff_cap)


def resolve_step_c_rpa_plan(
    rpa_mode_str: str,
    *,
    sliding_window: int | None,
    pages_per_seq: int,
    phys_page_rows: int,
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
    b_tokens: int | None = None,
    max_num_seqs: int | None = None,
    shared_group_size: int = 0,
    has_shared_prefix: bool = False,
    allow_large_b: bool | None = None,
    world_size: int | None = None,
    k2_fused: bool = False,
    allow_b128_swa_g16: bool = False,
    pg_in_hbm: bool = False,
):
    """Resolve Step (c) RPAd config, ``one_block_per_seq``, ``bkv_slot_pages``, and ``use_grp_vec``."""
    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as _rpa_mod
    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
        _priv_group_plan,
        _uses_swabatch_group,
        can_use_ring4k_group_runtime,
        get_shared_group_size,
        parse_decode_fast_config,
    )

    if kv_pack_bd4:
        kv_pack_dense2 = False
    page_size = (
        phys_page_rows * 4
        if kv_pack_bd4
        else (phys_page_rows * 2 if kv_pack_dense2 else phys_page_rows)
    )
    eff_b = int(b_tokens) if b_tokens is not None else 64
    eff_seqs = int(max_num_seqs) if max_num_seqs is not None else eff_b
    if allow_large_b is None:
        try:
            from sglang_tpu.envs import envs as tpu_envs

            allow_large_b = bool(tpu_envs.SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B.get())
        except Exception:
            allow_large_b = False

    if shared_group_size > 0:
        eff_shared_grp = int(shared_group_size)
    elif has_shared_prefix:
        eff_shared_grp = get_shared_group_size(rpa_mode_str)
    else:
        eff_shared_grp = 0

    cfg_rpa = parse_decode_fast_config(
        rpa_mode_str,
        sliding_window=sliding_window,
        pages_per_seq=pages_per_seq,
        page_size=page_size,
        decode_query_size=1,
        shared_group=eff_shared_grp,
        kv_pack_dense2=kv_pack_dense2,
        kv_pack_bd4=kv_pack_bd4,
        b_tokens=eff_b,
    )
    one_block_per_seq = (
        False
        if cfg_rpa.loop_kind == "ring4k"
        else (
            True
            if (sliding_window is not None or getattr(cfg_rpa, "duo_sink_tokens", 0) > 0)
            else (pages_per_seq <= cfg_rpa.max_ring_pages)
        )
    )
    if eff_b > 64 and kv_pack_dense2 and not allow_large_b:
        return cfg_rpa, one_block_per_seq, cfg_rpa.max_ring_pages, False, False
    sh_grp = cfg_rpa.shared_group_size or (16 if cfg_rpa.loop_kind == "shared16" else 0)
    shared_bad = (
        (has_shared_prefix and shared_group_size <= 0)
        or (sh_grp > 0 and (shared_group_size <= 0 or eff_b < eff_seqs or (eff_seqs % sh_grp) != 0))
        or (sh_grp == 0 and cfg_rpa.loop_kind.startswith("shared"))
    )
    max_bkv_rows = _step_c_max_bkv_rows(
        eff_b,
        kv_pack_dense2=kv_pack_dense2,
        kv_pack_bd4=kv_pack_bd4,
        allow_large_b=bool(allow_large_b),
        base_rows=_STEP_C_BASE_MAX_BKV_ROWS,
    )
    raw_toks = set(
        (rpa_mode_str or "").strip().lower().replace(",", "_").replace("-", "_").split("_")
    )
    if (
        (not shared_bad)
        and sh_grp >= 64
        and (not kv_pack_dense2)
        and (not kv_pack_bd4)
    ):
        eff_c = min(cfg_rpa.chunk_sz, 4096)
        eff_slots = cfg_rpa.num_slots
        c_pgs = max(1, eff_c // max(page_size, 1))
        use_512_sh64_opt = (eff_b == 64) and (eff_c == 4096)
        if use_512_sh64_opt and cfg_rpa.shared_fp8_qkpv:
            # Wave-35 (w51): 512B B=64 shared64 shfp8 (u221/pd221-p64k/128k/256k-c64) keeps
            # c=4096 s=4 (8.0 MiB bkv; defer_b2_weights in K=2 restores ici=1 for -7.9..-12.5 us)
            # while setting sub=0; fused K=2 (k2_fused=True) promotes q=256->1024 (-33.9/-58.5/
            # -105.3 us/pair), whereas K=1 stays q<=256 to fit under 63.94 MiB VMEM.
            if k2_fused:
                eff_q = (
                    cfg_rpa.shared_q_tile
                    if (raw_toks & {"q128", "shq256", "q512"})
                    else 1024
                )
            else:
                eff_q = min(cfg_rpa.shared_q_tile, 256)
            eff_sub = (
                (min(cfg_rpa.sh_sub_chunk, 2048) if cfg_rpa.sh_sub_chunk > 0 else 0)
                if (raw_toks & {"shsub1k", "shsub2k", "shsub512"})
                else 0
            )
        elif use_512_sh64_opt:
            # Wave-35/37 (w51/w53): 512B B=64 shared64 !shfp8 (bf16) promotes to c=8192 s=3 q=1024
            # sub=2048 (12 MiB via defer_b2_weights) on TP=8 K=2 LC (pps>=64: -31.1/-43.7/-61.3 us
            # = -4.0%/-4.9%/-5.8% across 64K/128K/256K), while K=1 / TP=16 / opt-out keeps w51
            # c=4096 s=4 q=512 sub=2048.
            use_512_sh64_bf16_c8k = (
                k2_fused
                and (world_size is None or int(world_size) == 8)
                and page_size >= 512
                and pages_per_seq >= 64
                and not (raw_toks & {"shc4096", "shc1024", "c2048", "s2"})
                and 3 * max(1, 8192 // max(page_size, 1)) * phys_page_rows <= max_bkv_rows
            )
            if use_512_sh64_bf16_c8k:
                eff_c = 8192
                eff_slots = 3
                c_pgs = max(1, eff_c // max(page_size, 1))
                eff_q = (
                    cfg_rpa.shared_q_tile
                    if (raw_toks & {"q128", "shq256", "q512"})
                    else 1024
                )
            else:
                eff_q = (
                    cfg_rpa.shared_q_tile
                    if (raw_toks & {"q128", "shq256"})
                    else 512
                )
            eff_sub = (
                (min(cfg_rpa.sh_sub_chunk, 2048) if cfg_rpa.sh_sub_chunk > 0 else 0)
                if (raw_toks & {"shsub1k", "shsub512", "noshsub"})
                else 2048
            )
        else:
            eff_q = min(cfg_rpa.shared_q_tile, 256)
            eff_sub = min(cfg_rpa.sh_sub_chunk, 2048) if cfg_rpa.sh_sub_chunk > 0 else 0
        if (
            eff_c != cfg_rpa.chunk_sz
            or eff_slots != cfg_rpa.num_slots
            or eff_q != cfg_rpa.shared_q_tile
            or eff_sub != cfg_rpa.sh_sub_chunk
        ):
            cfg_rpa = dataclasses.replace(
                cfg_rpa,
                chunk_sz=eff_c,
                num_slots=eff_slots,
                shared_q_tile=eff_q,
                max_ring_pages=c_pgs,
                sh_sub_chunk=eff_sub,
            )
    if (
        (not shared_bad)
        and sh_grp in (8, 16)
        and eff_b == sh_grp
        and kv_pack_bd4
        and page_size >= 512
        and pages_per_seq >= 64
        and cfg_rpa.chunk_sz <= 16384
        and not (raw_toks & {"shc4096", "shc1024", "c2048", "c8192", "c8k", "s2"})
        and 3 * max(1, 16384 // max(page_size, 1)) * phys_page_rows <= max_bkv_rows
    ):
        # Wave-33/36 (w49/w52): on BD4 B=16/B=8 shared16/shared8 (both shfp8 & !shfp8, e.g.
        # u222/pd222-p64k/128k/256k-b16s & c8), c=16384 s=3 sub=0 pg=4/8 (6 MiB bkv) avoids the
        # s=4 VMEM spill wall (+10 us) and beats c=8192 s=4 across shfp8 (-16.7..-21.8 us B=16,
        # -7.4..-9.0 us B=8 incl. -1.2..-1.6 us from pg=4/8) and !shfp8 (-11.6/-22.2/-43.4 us/pair
        # = -5.1%/-8.9%/-14.9% on B=8 and -10.4/-16.3/-28.6 us/pair = -3.6%/-5.4%/-8.0% on B=16).
        c_pgs = max(1, 16384 // max(page_size, 1))
        use_bd4_sh_pg4 = (
            sh_grp >= 8
            and not (raw_toks & {"noprivgrp", "b1", "nobatch4", "noringgrp"})
        )
        eff_pg = 4 if use_bd4_sh_pg4 else cfg_rpa.priv_group_size
        eff_pbp = (
            max(cfg_rpa.priv_blk_pages, min(8, c_pgs))
            if use_bd4_sh_pg4
            else cfg_rpa.priv_blk_pages
        )
        cfg_rpa = dataclasses.replace(
            cfg_rpa,
            chunk_sz=16384,
            num_slots=3,
            max_ring_pages=c_pgs,
            sh_sub_chunk=(
                cfg_rpa.sh_sub_chunk
                if (raw_toks & {"shsub1k", "shsub2k", "shsub4k", "shsub8k"})
                else 0
            ),
            priv_group_size=eff_pg,
            priv_blk_pages=eff_pbp,
        )
    if (
        (not shared_bad)
        and sh_grp >= 64
        and kv_pack_bd4
        and cfg_rpa.chunk_sz >= 8192
        and not (raw_toks & {"c16384", "c16k", "shsub4k", "shsub8k"})
    ):
        # Wave-30/31/32 (w46/w47/w48): inside fused K=2 (63 MiB shared with B1+MoE+B2), BD4
        # shared64 c16k_s2_sub8k hits the VMEM spill wall; capping to c8k_s3 saves -55.4/-79.8 us,
        # non-shfp8 sh_sub_chunk=1024 saves a further -7.42/-13.32/-29.45 us across 64K/128K/256K,
        # and shfp8 sh_sub_chunk=0 (full 8K chunk, avoiding sub-chunk loop without VREG spills)
        # saves -5.87/-11.53/-26.22 us (-1.31%/-2.33%/-4.50%) across 64K/128K/256K (beating
        # sub4k and c16k_s2_sub8k while c8k_s4 OOMs).
        eff_c = min(cfg_rpa.chunk_sz, 8192)
        c_pgs = max(1, eff_c // max(page_size, 1))
        # Wave-114 (dec-rpa-w114, approved #23315 under #22526/#22839 online-softmax associativity,
        # K=1 cos>=0.99999957, md<=0.000977, 0 KV-skip, 0 expert-drop): on K>2 TP=16 BD4 BF16:
        # - shared128 (B=128/256/384): sh_sub_chunk=2048 cuts -18..-19KB IMEM and wins -0.36..
        #   -1.57ms (-1.52%..-2.89% SH480P, 0 regressions across MIX_P96..SH480P); keeps shared256
        #   at sub=1024 (sub=2048 OOMs VMEM on shared256).
        # - shared64 B=64 pps>160 (w109 pg=2/pbp=32/s=3 regime): sh_sub_chunk=4096 wins 8/8
        #   (55/56 rounds: -0.55..-0.91ms / -2.06%..-5.46% across 128K/MIX_P272/SH208P/256K/
        #   MIX544/SH256P/SH480P); keeps pps<=160 & privg4/s4 opt-outs at sub=1024.
        use_bd4_sh128_bf16_sub2k = (
            (not k2_fused)
            and (world_size is None or int(world_size) == 16)
            and sh_grp == 128
            and eff_b in (128, 256, 384)
            and not (cfg_rpa.shared_fp8_qkpv or cfg_rpa.shared_fp8_pv_only)
            and not (raw_toks & {"shsub1k", "shsub512", "noshsub"})
        )
        use_bd4_sh64_b64_bf16_sub4k = (
            (not k2_fused)
            and (world_size is None or int(world_size) == 16)
            and sh_grp == 64
            and eff_b == 64
            and pages_per_seq > 160
            and not (cfg_rpa.shared_fp8_qkpv or cfg_rpa.shared_fp8_pv_only)
            and not (
                raw_toks
                & {
                    "shsub1k",
                    "shsub2k",
                    "shsub512",
                    "noshsub",
                    "noprivgrp",
                    "privg2",
                    "privg4",
                    "s2",
                    "s4",
                }
            )
        )
        use_bd4_sh64_sub1k = (
            not (cfg_rpa.shared_fp8_qkpv or cfg_rpa.shared_fp8_pv_only)
            and not use_bd4_sh128_bf16_sub2k
            and not use_bd4_sh64_b64_bf16_sub4k
            and not (raw_toks & {"shsub2k", "shsub512", "noshsub"})
        )
        use_bd4_sh64_fp8_sub0 = (
            bool(cfg_rpa.shared_fp8_qkpv)
            and sh_grp <= 64
            and (eff_b < 256 or k2_fused)
            and not (raw_toks & {"shsub1k", "shsub2k", "shsub512"})
        )
        # Wave-79 (w79): when full 8K chunk OOMs VMEM (Wave-AS sh_grp>64 or KN B>=256),
        # sh_sub_chunk=4096 halves sub-chunk iterations vs 2048 while staying <= 63 MiB VMEM
        # (-3.09 ms / -5.53% & -112 KB IMEM on KN60 B=256 256K Q48; -22.5..-116.6 us/L on Wave-AS).
        use_bd4_sh64_fp8_sub4k = (
            bool(cfg_rpa.shared_fp8_qkpv)
            and (sh_grp > 64 or (eff_b >= 256 and (not k2_fused)))
            and not (raw_toks & {"shsub2k", "shsub1k", "shsub512", "noshsub"})
        )
        eff_sub = (
            2048
            if use_bd4_sh128_bf16_sub2k
            else (
                4096
                if use_bd4_sh64_b64_bf16_sub4k
                else (
                    1024
                    if use_bd4_sh64_sub1k
                    else (
                        0
                        if use_bd4_sh64_fp8_sub0
                        else (
                            4096
                            if use_bd4_sh64_fp8_sub4k
                            else (
                                min(cfg_rpa.sh_sub_chunk, 2048)
                                if cfg_rpa.sh_sub_chunk > 0
                                else 0
                            )
                        )
                    )
                )
            )
        )
        # Wave-105 / Wave-95 / Wave-109 (dec-rpa-w95/w109): on K>2 (not k2_fused) BD4 shared64,
        # promote num_slots=4 for shfp8 (64<=B<=384, preserving sh_sub_chunk=0 on B<256 and
        # shsub4k on B>=256) AND for TP=16 BD4 !shfp8 B=64 (64K/128K/256K: -204/-190/-134 us,
        # 0-ULP); on K>2 TP=16 BD4 shared128/shared256 shfp8 (128<=B<=384), promote c=4096 sub=0
        # (s=4 for B=128/384, s=3 for B=256: -349KB IMEM vs c8k sub=4096 and -17%..-45.5% w/ w109
        # pg=2/pbp=32), preserving B>=512, k2_fused=True, and explicit opt-outs.
        sh_s4 = (
            (not k2_fused)
            and (
                (bool(cfg_rpa.shared_fp8_qkpv) and (64 <= eff_b <= 384))
                or (
                    (not (cfg_rpa.shared_fp8_qkpv or cfg_rpa.shared_fp8_pv_only))
                    and (world_size is None or int(world_size) == 16)
                    and (eff_b == 64)
                )
            )
            and sh_grp <= 64
            and not (raw_toks & {"s2", "s3"})
        )
        use_bd4_sh128_256_fp8_c4k = (
            (not k2_fused)
            and bool(cfg_rpa.shared_fp8_qkpv)
            and sh_grp in (128, 256)
            and (world_size is None or int(world_size) == 16)
            and eff_b in (128, 256, 384)
            and not (
                raw_toks
                & {
                    "c8192",
                    "c8k",
                    "shsub4k",
                    "shsub2k",
                    "shsub1k",
                    "shsub512",
                    "noshsub",
                    "s2",
                    "s3",
                    "noprivgrp",
                    "privg2",
                    "privg4",
                }
            )
        )
        eff_sh_slots = (
            (3 if eff_b == 256 else 4)
            if use_bd4_sh128_256_fp8_c4k
            else (4 if sh_s4 else max(cfg_rpa.num_slots, 3))
        )
        # Wave-92 (dec-rpa-w92): on K>2 (not k2_fused) BD4 shared64 shfp8 (256<=B<=384),
        # c=4096 s=4 sub=0 matches c=8192 s=4 sub=4096 at strict 0-ULP while cutting -649 KB
        # IMEM and winning -446us (128K B=256), -570us (256K B=256), -17.8ms (128K B=384),
        # and -269us (256K B=384), preserving explicit c8192/shsub*/s2/s3 opt-outs.
        use_bd4_sh64_fp8_c4k_s4 = (
            sh_s4
            and (256 <= eff_b <= 384)
            and not (
                raw_toks
                & {
                    "c8192",
                    "c8k",
                    "shsub4k",
                    "shsub2k",
                    "shsub1k",
                    "shsub512",
                    "noshsub",
                }
            )
        )
        # Wave-111/112 (dec-rpa-w111/w112): on K>2 (not k2_fused) TP=16 BD4 shared64 shfp8:
        # - B=64 with pps>160 (w111): c=4096 s=4 sub=0 + pg=2/pbp=32 (-7.08%..-12.71%, -450KB IMEM).
        # - B=128 all pps (w112): c=4096 s=4 sub=0 + pg=2/pbp=32 fixes live 70.21M VMEM OOM on
        #   c=8192 s=4 sub=0 (even s=3 66.21M & sub=4096 64.27M OOM), beats last-fitting
        #   c=8192 pg=4/pbp=8/s=4 by -5.22%..-28.46% across P96..256K + SH256P (-223..-281KB IMEM).
        # Preserves B=64 pps<=160 and explicit opt-outs.
        use_bd4_sh64_fp8_b64_b128_c4k = (
            sh_s4
            and bool(cfg_rpa.shared_fp8_qkpv)
            and (world_size is None or int(world_size) == 16)
            and sh_grp == 64
            and (
                (eff_b == 64 and pages_per_seq > 160)
                or (eff_b == 128)
            )
            and not (
                raw_toks
                & {
                    "c8192",
                    "c8k",
                    "shsub4k",
                    "shsub2k",
                    "shsub1k",
                    "shsub512",
                    "noshsub",
                    "s2",
                    "s3",
                    "s4",
                    "noprivgrp",
                    "privg2",
                    "privg4",
                    "privg8",
                    "privg16",
                }
            )
        )
        if use_bd4_sh64_fp8_c4k_s4 or use_bd4_sh64_fp8_b64_b128_c4k or use_bd4_sh128_256_fp8_c4k:
            eff_c = 4096
            c_pgs = max(1, eff_c // max(page_size, 1))
            eff_sub = 0
        if (
            eff_c != cfg_rpa.chunk_sz
            or eff_sub != cfg_rpa.sh_sub_chunk
            or eff_sh_slots != cfg_rpa.num_slots
        ):
            cfg_rpa = dataclasses.replace(
                cfg_rpa,
                chunk_sz=eff_c,
                num_slots=eff_sh_slots,
                max_ring_pages=c_pgs,
                sh_sub_chunk=eff_sub,
            )
    if (
        (not shared_bad)
        and sliding_window is None
        and sh_grp == 0
        and eff_b == 128
        and kv_pack_dense2
        and allow_large_b
        and cfg_rpa.loop_kind == "w7auto"
        and cfg_rpa.num_slots > 2
        and cfg_rpa.num_slots * cfg_rpa.max_ring_pages * phys_page_rows > max_bkv_rows
        and 2 * cfg_rpa.max_ring_pages * phys_page_rows <= max_bkv_rows
    ):
        cfg_rpa = dataclasses.replace(cfg_rpa, num_slots=2)
    pg_smem_words = 0 if pg_in_hbm else eff_seqs * pages_per_seq
    if (
        (not shared_bad)
        and sliding_window is None
        and sh_grp == 0
        and cfg_rpa.loop_kind in ("w7auto", "ring4k", "streamdyn")
        and cfg_rpa.num_slots * cfg_rpa.max_ring_pages * phys_page_rows > max_bkv_rows
    ):
        cand_rings = (
            ((3, 4096), (2, 4096), (4, 8192), (3, 8192))
            if (kv_pack_bd4 and eff_b > 64 and cfg_rpa.ring_group_size > 1)
            else (((4, 8192), (3, 8192), (3, 4096)) if kv_pack_bd4 else ((3, 4096),))
        )
        for c_slots, c_chunk in cand_rings:
            if c_chunk < page_size or (c_chunk % page_size) != 0:
                continue
            c_ring_pgs = max(1, c_chunk // page_size)
            c_blks_4k = (max(pages_per_seq, 1) + c_ring_pgs - 1) // c_ring_pgs
            c_smem_bytes = (
                pg_smem_words + 2 + c_slots + 4 * eff_seqs * c_blks_4k
            ) * 4
            if (
                c_slots * c_ring_pgs * phys_page_rows <= max_bkv_rows
                and c_smem_bytes <= 960 * 1024
            ):
                cfg_rpa = dataclasses.replace(
                    cfg_rpa,
                    loop_kind="ring4k",
                    num_slots=c_slots,
                    chunk_sz=c_chunk,
                    max_ring_pages=c_ring_pgs,
                    lazy_slot_zero=True,
                    coalesce_dma=False,
                    swabatch_group_size=1,
                )
                one_block_per_seq = False
                break
    ring_smem_over = False
    if cfg_rpa.loop_kind == "ring4k" and sh_grp == 0:
        blks_4k = (max(pages_per_seq, 1) + max(cfg_rpa.max_ring_pages, 1) - 1) // max(
            cfg_rpa.max_ring_pages, 1
        )
        ring_smem_over = (
            pg_smem_words + 2 + cfg_rpa.num_slots + 4 * eff_seqs * blks_4k
        ) * 4 > 960 * 1024
    if (
        shared_bad
        or ring_smem_over
        or cfg_rpa.num_slots * cfg_rpa.max_ring_pages * phys_page_rows > max_bkv_rows
    ):
        return cfg_rpa, one_block_per_seq, cfg_rpa.max_ring_pages, False, False

    # Wave-24: auto-promote uncompressed 512B swabatch grouping inside fused Step (c) when not
    # explicitly opted out (nobatch4/b1/s2): on TPU7x silicon (both TP=8 and TP=16), g=4 s=4
    # dominates B=32/64 (-17.4/-33.6 us/pair TP=8 & -29.4 us/pair TP=16 vs g=1; -6.1/-11.5/-11.9
    # us/pair vs batch2), while grp_limit=40*512 cleanly caps B=128/256 at g=2 s=4 (-34.6..-79.9
    # us/pair vs g=1).
    if (
        cfg_rpa.loop_kind == "swabatch"
        and (
            (
                (not kv_pack_dense2)
                and (not kv_pack_bd4)
                and eff_b >= 32
                and not (raw_toks & {"nobatch4", "b1"})
            )
            or (
                kv_pack_dense2
                and cfg_rpa.batch_full
                and eff_b >= 64
                and not (raw_toks & {"nobatch4", "b1", "b2", "nod2grp"})
            )
        )
        and one_block_per_seq
        and (not cfg_rpa.fp8_dots)
        and eff_b == eff_seqs
        and sh_grp == 0
        and cfg_rpa.num_slots >= 3
        and cfg_rpa.swabatch_group_size < 4
    ):
        no_fold = "nofold" in raw_toks
        cfg_rpa = dataclasses.replace(
            cfg_rpa,
            swabatch_group_size=4,
            dense2_group=(cfg_rpa.dense2_group or kv_pack_dense2),
            fold_col=(cfg_rpa.fold_col or (not no_fold)),
            fold_128=(cfg_rpa.fold_128 or (not no_fold)),
        )
    if (
        cfg_rpa.loop_kind == "swabatch"
        and kv_pack_bd4
        and one_block_per_seq
        and (not cfg_rpa.fp8_dots)
        and eff_b >= 64
        and eff_b == eff_seqs
        and sh_grp == 0
        and cfg_rpa.num_slots >= 3
        and not (raw_toks & {"nobatch8", "nobatch4", "b1", "b2", "batch2"})
        and cfg_rpa.swabatch_group_size == 4
    ):
        # Wave-40/80 (w56/w80): live TP=16 BD4 B>=64 specs pass batch4 without batch2, capping
        # swabatch_group_size=4 (5 MiB) instead of 8 (10 MiB); promoting BD4 B>=64 (both K=2 and
        # K=1/KN) to g=8 s=4 (slot_pg=40) saves -4.26..-4.71 us/pair on K=2 and -73.0/-184.8/
        # -291.5 us on KN60 (B=256 8K/1K, B=256 256K, B=128 256K; 10-11/11, 0-ULP).
        no_fold = "nofold" in raw_toks
        cfg_rpa = dataclasses.replace(
            cfg_rpa,
            swabatch_group_size=8,
            fold_col=(cfg_rpa.fold_col or (not no_fold)),
            fold_128=(cfg_rpa.fold_128 or (not no_fold)),
        )
    if (
        k2_fused
        and cfg_rpa.loop_kind == "w7auto"
        and kv_pack_bd4
        and sliding_window is None
        and sh_grp == 0
        and (not cfg_rpa.fp8_dots)
        and eff_b == 16
        and eff_b == eff_seqs
        and 8 < pages_per_seq < 64
        and not (raw_toks & {"w7auto", "w7auto2", "b1", "nobatch4", "noringgrp", "dyn2k", "streamdyn"})
    ):
        # Wave-40 (w56): live TP=16 BD4 B=16 8k1k specs (tp16,w8,noadapt,hoistkv,g4k,foldcol)
        # omit batch4/batchfull and fall back to w7auto g=1; promoting K=2 BD4 B=16 non-LC
        # (8 < pps < 64) to ring4k c=4096 s=4 g=4 (8 MiB) saves -4.90..-5.19 us/pair (0-ULP).
        no_fold = "nofold" in raw_toks
        c_pgs = max(1, 4096 // max(page_size, 1))
        cfg_rpa = dataclasses.replace(
            cfg_rpa,
            loop_kind="ring4k",
            chunk_sz=4096,
            max_ring_pages=c_pgs,
            ring_group_size=4,
            swabatch_group_size=1,
            lazy_slot_zero=True,
            coalesce_dma=False,
            fold_col=(cfg_rpa.fold_col or (not no_fold)),
            fold_128=(cfg_rpa.fold_128 or (not no_fold)),
        )
        one_block_per_seq = False

    eff_grp = 1
    use_grp_vec = False
    if cfg_rpa.swabatch_group_size > 1 and eff_b >= 32 and eff_b == eff_seqs and sh_grp == 0:
        grp_limit = _step_c_max_bkv_rows(
            eff_b,
            kv_pack_dense2=kv_pack_dense2,
            kv_pack_bd4=kv_pack_bd4,
            allow_large_b=bool(allow_large_b),
            base_rows=_STEP_C_GROUP_MAX_BKV_ROWS,
        )
        wide_grp_limit = (
            _STEP_C_SWABATCH_WIDE_GRP_MAX_BKV_ROWS
            if kv_pack_bd4
            else min(grp_limit, _STEP_C_SWABATCH_WIDE_GRP_MAX_BKV_ROWS)
        )
        # Wave-30 (w46): on TP=16 BD4 B>=64, g8 s4 (10 MiB bkv) beats g8 s3 across B=64 (-0.69 us
        # -0.17%) & B=256 (-1.33 us -0.18%, 0-ULP); on TP=16 512B B=256, g4 s4 (20 MiB bkv, unsplit
        # via deferred state+o+init_sv) beats g4 s3 by -2.18 us (-0.31%, 0-ULP); on TP=8 D2 B in [64, 384)
        # (and B>=384 on 1K pps<=5 or LC pps>=64), g4 s4 (10 MiB bkv) beats g8 s3/s2 across B=64..256
        # and avoids the 1K >4096 KB IMEM cliff (+670 us w/ su2_T), while B>=384 8K/16K (5 < pps < 64)
        # unlocks g8 s2 (-440.1 us standalone / -465.7 us w/ w100+su2_T, 17/17, 0-ULP) and explicit batch8/b8 is preserved.
        d2_prefer_g4_s4 = (
            kv_pack_dense2
            and (64 <= eff_b < 384 or (eff_b >= 384 and not (5 < pages_per_seq < 64)))
            and ("batch8" not in raw_toks)
            and ("b8" not in raw_toks)
        )
        # Wave-101/127: on TP=16 BD4 B=128 K>2 (not k2_fused), pps>5 SWA g=8 s=4
        # (w127 supersedes w101 b4s3 after w102..w126 cut -900KB IMEM & added 2-half SWA:
        # -0.133..-0.556ms across 8K/256K/BF128/SH64/SH128, 0-ULP).
        bd4_kn_b128_swa_b4s3 = (
            (not bool(getattr(_rpa_mod, "_ENABLE_W127_PK2_T64_SWA_G8", False)))
            and (not k2_fused)
            and kv_pack_bd4
            and eff_b == 128
            and (sliding_window is not None)
            and pages_per_seq > 5
            and one_block_per_seq
            and cfg_rpa.num_slots >= 3
            and not (raw_toks & {"batch8", "b8", "s4"})
        )
        # Wave-93/128: on K>2 (not k2_fused) TP=16 BD4 B=256 SWA (pps>5), w128 promotes
        # g=8 s=3 -> g=8 s=4 (same 0 extra VMEM inside FUL bkv, -0.056..-0.073ms / -0.20..-0.26%
        # across SH128/BF128/SH64 256K 11..13/13 at 0-ULP; paired w/ PK2 single-rsqrt -0.5KB IMEM),
        # preserving 1K (pps<=5), B!=256, k2_fused=True, TP=8, and explicit opt-outs.
        bd4_kn_b256_swa_s3 = (
            (not bool(getattr(_rpa_mod, "_ENABLE_W128_PK2_RSQRT_B256_S4", False)))
            and (not k2_fused)
            and kv_pack_bd4
            and int(world_size or 0) == 16
            and eff_b == 256
            and (sliding_window is not None)
            and pages_per_seq > 5
            and one_block_per_seq
            and cfg_rpa.num_slots >= 3
            and not (
                raw_toks
                & {"s4", "batch16", "b16", "nobatch8", "b2", "batch2", "nobatch4", "b1"}
            )
        )
        bd4_swa_s4 = (
            kv_pack_bd4
            and eff_b >= 64
            and cfg_rpa.num_slots >= 3
            and (not bd4_kn_b128_swa_b4s3)
            and (not bd4_kn_b256_swa_s3)
            and ("s3" not in raw_toks)
            and ("s2" not in raw_toks)
        )
        u512_b256_s4 = (
            (not kv_pack_dense2)
            and (not kv_pack_bd4)
            and eff_b >= 256
            and bool(allow_large_b)
            and int(world_size or 0) >= 16
            and cfg_rpa.num_slots >= 3
            and ("s3" not in raw_toks)
            and ("s2" not in raw_toks)
        )
        # Wave-45/47/51 (w61/w63/w67): on TP=16 BD4 K=2 SWA layers, promoting to g=16 s=3 (15 MiB
        # <= wide_grp_limit, unsplit) saves -10.30..-12.53 us/pair on B=256 Full+SWA, -4.70..-9.37
        # us/pair on B=256 SWA+SWA, and -2.64 us (2K) / -0.70 us (64K) on B=128 homogeneous SWA+SWA
        # via allow_b128_swa_g16 (6/6, 0-ULP); B=64 stays g=8 s=4 (g=16 regresses +0.40..+6.49 us
        # on live dec-moe-w54) and B=128 hetero Full+SWA stays g=8 s=4 (0 +11.2 us spill loss).
        bd4_b256_swa_g16 = (
            k2_fused
            and kv_pack_bd4
            and (sliding_window is not None)
            and one_block_per_seq
            and (not cfg_rpa.fp8_dots)
            and (eff_b == 256 or (eff_b == 128 and bool(allow_b128_swa_g16)))
            and int(world_size or 0) == 16
            and bool(allow_large_b)
            and cfg_rpa.num_slots >= 3
            and cfg_rpa.swabatch_group_size >= 4
            and not (
                raw_toks
                & {"nobatch16", "nobatch8", "nobatch4", "b1", "b2", "batch8", "b8", "s4", "s2"}
            )
        )
        if bd4_b256_swa_g16 and cfg_rpa.swabatch_group_size < 16:
            cfg_rpa = dataclasses.replace(cfg_rpa, swabatch_group_size=16)
        grp_cands = []
        grp_order = (
            (4, 2)
            if (d2_prefer_g4_s4 or bd4_kn_b128_swa_b4s3)
            else ((16, 8, 4, 2) if bd4_b256_swa_g16 else (8, 4, 2))
        )
        for g in grp_order:
            if g > cfg_rpa.swabatch_group_size:
                continue
            if g == 16:
                slot_opts = (3,)
            elif g == 8:
                slot_opts = (
                    (3,)
                    if bd4_kn_b256_swa_s3
                    else (
                        (4, 3)
                        if bd4_swa_s4
                        else (
                            (3, 4)
                            if (kv_pack_bd4 and cfg_rpa.num_slots == 4)
                            else (cfg_rpa.num_slots, 3, 2)
                        )
                    )
                )
            elif g == 4 and (
                (kv_pack_bd4 and cfg_rpa.num_slots == 4)
                or u512_b256_s4
                or (
                    (not kv_pack_dense2)
                    and (not kv_pack_bd4)
                    and eff_b >= 128
                    and cfg_rpa.num_slots >= 3
                )
            ):
                slot_opts = (
                    (3,)
                    if bd4_kn_b128_swa_b4s3
                    else (
                        (4, 3)
                        if u512_b256_s4
                        else ((cfg_rpa.num_slots, 3) if cfg_rpa.num_slots > 3 else (cfg_rpa.num_slots,))
                    )
                )
            else:
                slot_opts = (cfg_rpa.num_slots,)
            max_g_slots = (
                3
                if (
                    (bd4_b256_swa_g16 and g == 16)
                    or (bd4_kn_b128_swa_b4s3 and g == 4)
                    or (bd4_kn_b256_swa_s3 and g == 8)
                )
                else (
                    4
                    if ((bd4_swa_s4 and g == 8) or (u512_b256_s4 and g == 4))
                    else cfg_rpa.num_slots
                )
            )
            for s in slot_opts:
                if s <= max_g_slots and (s, g) not in grp_cands:
                    grp_cands.append((s, g))
        for cand_slots, cand_grp in grp_cands:
            max_c_slots = (
                3
                if (
                    (bd4_b256_swa_g16 and cand_grp == 16)
                    or (bd4_kn_b128_swa_b4s3 and cand_grp == 4)
                    or (bd4_kn_b256_swa_s3 and cand_grp == 8)
                )
                else (
                    4
                    if ((bd4_swa_s4 and cand_grp == 8) or (u512_b256_s4 and cand_grp == 4))
                    else cfg_rpa.num_slots
                )
            )
            if (
                cand_slots > max_c_slots
                or cand_grp > cfg_rpa.swabatch_group_size
                or (eff_b % cand_grp) != 0
            ):
                continue
            if cand_grp > 4:
                cand_limit = wide_grp_limit
            elif (
                cand_grp == 4
                and (not kv_pack_dense2)
                and (not kv_pack_bd4)
                and eff_b >= 128
                and (
                    cand_slots <= 3
                    or (u512_b256_s4 and cand_slots <= 4)
                )
            ):
                # Wave-25/30 (w41/w46): 512B B=128 and split TP=8 B=256 stay g=4 s=3 (15 MiB);
                # unsplit TP=16 B=256 promotes to g=4 s=4 (80*512 = 20 MiB: -1.84..-2.18 us, 0-ULP).
                cand_limit = (
                    _STEP_C_GROUP_MAX_BKV_ROWS
                    if u512_b256_s4
                    else _STEP_C_SWABATCH_WIDE_GRP_MAX_BKV_ROWS
                )
            else:
                cand_limit = grp_limit
            cand_cfg = dataclasses.replace(
                cfg_rpa, num_slots=cand_slots, swabatch_group_size=cand_grp
            )
            if (
                _uses_swabatch_group(
                    cand_cfg,
                    one_block_per_seq=one_block_per_seq,
                    decode_query_size=1,
                    kv_pack_dense2=kv_pack_dense2,
                    probe=None,
                    b_tokens=eff_b,
                    max_num_seqs=eff_seqs,
                )
                and cand_cfg.num_slots * cand_grp * cand_cfg.max_ring_pages * phys_page_rows
                <= cand_limit
            ):
                cfg_rpa = cand_cfg
                eff_grp = cand_grp
                use_grp_vec = True
                break
        if eff_b > 64 and not use_grp_vec:
            return cfg_rpa, one_block_per_seq, cfg_rpa.max_ring_pages, False, False
    elif (
        k2_fused
        and cfg_rpa.loop_kind == "swabatch"
        and sliding_window is not None
        and one_block_per_seq
        and (not cfg_rpa.fp8_dots)
        and eff_b in (8, 16)
        and eff_b == eff_seqs
        and sh_grp == 0
        and cfg_rpa.num_slots >= 3
        and not (raw_toks & {"nobatch4", "b1"})
    ):
        # Wave-42/53 (w58/w69): silicon-proven K=2 replicated B=8/16 SWA2047 swabatch_group wins
        # across all 4 topologies: BD4 B=16 g=4 s=4 beats g=8 s=3 by -11.11 us/pair (-3.91%, 6/6,
        # 0-ULP, -405 KB IMEM, -2.25 MiB VMEM), BD4 B=8 g=4 s=4 (-4.17 us alt, 0-ULP), D2 B=16
        # g=4 s=4 beats g=4 s=3 by -0.98 us/pair (6/6, 0-ULP, 10 MiB unsplit; B=8 stays s=3),
        # and 512B B=8 g=2 s=4 (-2.11 us alt; s=3 on !shfp8 LC <=8M); keep 512B B=16 at g=1.
        if kv_pack_bd4:
            target_g = 4
            target_s = 4
        elif kv_pack_dense2:
            target_g = 1 if ("nod2grp" in raw_toks) else 4
            target_s = (
                4
                if (eff_b == 16 and not (raw_toks & {"shared", "shared8", "shared16", "shared32", "shared64", "shared128", "shared256"}))
                else 3
            )
        elif eff_b == 8:
            target_g = 2
            target_s = 3 if (("shared8" in raw_toks) and ("shfp8" not in raw_toks)) else 4
        else:
            target_g, target_s = 1, cfg_rpa.num_slots
        if raw_toks & {"b2", "batch2"}:
            target_g = min(target_g, 2)
        if "s2" in raw_toks:
            target_s = 2
        elif "s3" in raw_toks:
            target_s = 3
        elif "s4" in raw_toks:
            target_s = 4
        if target_g > 1 and (eff_b % target_g) == 0:
            grp_limit = _step_c_max_bkv_rows(
                eff_b,
                kv_pack_dense2=kv_pack_dense2,
                kv_pack_bd4=kv_pack_bd4,
                allow_large_b=bool(allow_large_b),
                base_rows=_STEP_C_GROUP_MAX_BKV_ROWS,
            )
            no_fold = "nofold" in raw_toks
            cand_cfg = dataclasses.replace(
                cfg_rpa,
                num_slots=target_s,
                swabatch_group_size=target_g,
                dense2_group=(cfg_rpa.dense2_group or kv_pack_dense2),
                lazy_slot_zero=cfg_rpa.lazy_slot_zero,
                coalesce_dma=False,
                hoist_new_kv=False,
                fold_col=(cfg_rpa.fold_col or (not no_fold)),
                fold_128=(cfg_rpa.fold_128 or (not no_fold)),
            )
            if (
                _uses_swabatch_group(
                    cand_cfg,
                    one_block_per_seq=one_block_per_seq,
                    decode_query_size=1,
                    kv_pack_dense2=kv_pack_dense2,
                    probe=None,
                    b_tokens=eff_b,
                    max_num_seqs=eff_seqs,
                )
                and target_s * target_g * cand_cfg.max_ring_pages * phys_page_rows <= grp_limit
            ):
                cfg_rpa = cand_cfg
                eff_grp = target_g
                use_grp_vec = True
    elif (
        cfg_rpa.loop_kind == "ring4k"
        and cfg_rpa.ring_group_size > 1
        and eff_b == eff_seqs
        and eff_b >= 8
        and sh_grp == 0
        and (kv_pack_bd4 or kv_pack_dense2)
    ):
        # Wave-26/27/28 (w42/w43/w44):
        # - BD4 LC (pps>=64, B>=8): s=2 g=4 c16k (16 MiB unsplit) beats c8k/c4k across
        #   B=8 (-0.31%..-1.52%), B=16 (-1.09%..-2.06%), B=64 (-3.94%..-5.28%),
        #   B=128 (-4.16%..-5.78%), and B=256 (-4.87%..-6.22%), while 8K/1K (pps<64) keeps c8k/c4k.
        # - BD4 B>=64 8K/1K (pps>=16): c8k s=3 g=4 (12 MiB) beats c4k by -8.1/-15.7/-31.2 us.
        # - D2 B=256 (pps>=16): c8k s=3 g=4 (24 MiB, 3-scope split) beats c4k g=2 by -86.94 us (-9.75%).
        # - Wave-71 (w71): BD4 LC 64K/128K B>=256 (64<=pps<=272) & K=2 B=64 Quest promote
        #   c8k s=3 g=4 (12 MiB: -19.9%/-18.6% at 64K/128K, -4.64% on K=2 B=64 256K), while
        #   B>=256 pps>272 keeps 0-ULP c16k s=2 g=4 unless explicitly opted into c8k.
        has_shared_tok = bool(
            raw_toks
            & {
                "shared",
                "shared8",
                "shared16",
                "shared32",
                "shared64",
                "shared128",
                "shared256",
            }
        )
        explicit_ring_c4k = (
            ("c4k" in raw_toks)
            or ("ringc4096" in raw_toks)
            or (("c4096" in raw_toks) and (("ring4k" in raw_toks) or (not has_shared_tok)))
        )
        prefer_bd4_lc_c8k = (
            kv_pack_bd4
            and not (raw_toks & {"c16384", "c16k"})
            and (
                (eff_b >= 256 and pages_per_seq <= 272)
                or (k2_fused and getattr(cfg_rpa, "quest_top_k", 0) > 0 and eff_b == 64)
                or (
                    (not k2_fused)
                    and 32 <= eff_b <= 64
                    and (pages_per_seq * page_size) >= 65536
                    and "s2" not in raw_toks
                )
            )
        )
        bd4_lc_c16k = (
            kv_pack_bd4
            and eff_b >= 8
            and pages_per_seq >= 64
            and (not prefer_bd4_lc_c8k)
            and (not explicit_ring_c4k)
            and not (raw_toks & {"c8192", "c8k", "ring4k", "ring8k", "s3", "s4"})
        )
        # Wave-30/101/134 (w46/w101/dec-rpa-w134): BD4 8K/1K..16K (16 <= pps < 64, B>=64) promotes
        # c8k s=3 -> s=4 g=4 (16 MiB unsplit: -1.25..-1.47 us B=256, -0.40..-0.61 us B=64,
        # -70..-377 us B=128 8K/16K 12-13/13 +0.0KB IMEM 0-ULP).
        bd4_8k_s4 = (
            kv_pack_bd4
            and eff_b >= 64
            and 16 <= pages_per_seq < 64
            and cfg_rpa.num_slots >= 3
            and (not explicit_ring_c4k)
            and not (raw_toks & {"s2", "s3"})
        )
        d2_b8_b16_lc_c8k = (
            kv_pack_dense2
            and (eff_b == 8 or (eff_b == 16 and sliding_window is not None))
            and pages_per_seq >= 64
            and (not explicit_ring_c4k)
            and ("ring4k" not in raw_toks)
            and not getattr(cfg_rpa, "quest_top_k", 0)
        )
        d2_b128_lc_c8k = (
            kv_pack_dense2
            and k2_fused
            and (world_size is None or int(world_size) == 8)
            and eff_b == 128
            and bool(allow_large_b)
            and pages_per_seq >= 64
            and (not explicit_ring_c4k)
            and not (raw_toks & {"ring4k", "s3", "s4"})
        )
        # Wave-95/134 (dec-rpa-w95/w134): on K>2 (not k2_fused) TP=8 D2 ring4k B=128 (pps>=16),
        # promote c4k s=4 g=4 (16 MiB: wins -340/-297 us 8K/1K, -555/-441/-1,486 us at 64K/128K/256K,
        # +0.0KB IMEM, 0-ULP), preserving 1K (pps<16), K=2, TP=16, B!=128, and explicit opt-outs.
        d2_kn_b128_lc_c4k_s4 = (
            (not k2_fused)
            and kv_pack_dense2
            and (world_size is None or int(world_size) == 8)
            and eff_b == 128
            and bool(allow_large_b)
            and pages_per_seq >= 16
            and cfg_rpa.num_slots >= 3
            and not (raw_toks & {"c8192", "c8k", "ring8k", "s2", "s3"})
        )
        # Wave-96 (dec-rpa-w96): promote K>2 (not k2_fused) ring4k LC s=3->4 g=4 (0-ULP):
        # - TP=16 BD4 B=64 LC (64K..256K, c8k s=4 g=4: -58/-334/-543 us, 10..13/13)
        # - TP=16 BD4 B=256 (64<=pps<=272, c8k s=4 g=4: -23 us 64K / -1,088 us 128K, 13/13; 256K stays c16k s=2)
        # - TP=8 D2 B=64 LC (pps>=64, c4k s=4 g=4: -226 us 64K / -240 us 128K, 13/13; 256K already s=4)
        bd4_kn_b64_lc_c8k_s4 = (
            (not k2_fused)
            and kv_pack_bd4
            and (world_size is None or int(world_size) == 16)
            and eff_b == 64
            and (pages_per_seq * page_size) >= 65536
            and (not explicit_ring_c4k)
            and not (raw_toks & {"c16384", "c16k", "ring4k", "s2", "s3"})
        )
        bd4_kn_b256_lc_c8k_s4 = (
            (not k2_fused)
            and kv_pack_bd4
            and (world_size is None or int(world_size) == 16)
            and eff_b == 256
            and bool(allow_large_b)
            and 64 <= pages_per_seq <= 272
            and cfg_rpa.num_slots >= 3
            and (not explicit_ring_c4k)
            and not (raw_toks & {"c16384", "c16k", "ring4k", "s2", "s3"})
        )
        # Wave-133/134 (dec-rpa-w133/w134): promote K>2 (not k2_fused) TP=16 BD4 non-shared (sh_grp==0)
        # ring4k c=8192 B in (128, 256) (B=128 pps>=16, B=256 pps>=64) from s=3->4 g=4 (64*512 = 16 MiB:
        # B=128 8K -0.073ms, 16K -0.382ms, 64K -0.430ms, 128K -0.723ms, 256K -1.575ms; B=256 256K -3.181ms,
        # +0.0..-0.5KB IMEM, 0-ULP), preserving bd4_lc_c16k, B=384, K=2, 1K, and opt-outs.
        bd4_kn_lrg_c8k_s4 = (
            (not k2_fused)
            and kv_pack_bd4
            and (world_size is None or int(world_size) == 16)
            and sh_grp == 0
            and eff_b in (128, 256)
            and bool(allow_large_b)
            and pages_per_seq >= (16 if eff_b == 128 else 64)
            and cfg_rpa.num_slots >= 3
            and (not explicit_ring_c4k)
            and (not bd4_lc_c16k)
            and not (raw_toks & {"c16384", "c16k", "c4096", "c4k", "s2", "s3"})
        )
        d2_kn_b64_lc_c4k_s4 = (
            (not k2_fused)
            and kv_pack_dense2
            and (world_size is None or int(world_size) == 8)
            and eff_b == 64
            and pages_per_seq >= 64
            and cfg_rpa.num_slots >= 3
            and not (raw_toks & {"c8192", "c8k", "ring8k", "s2", "s3"})
        )
        if eff_b > 64 and kv_pack_bd4:
            rg_limit = (
                (64 * 512)
                if (
                    bd4_lc_c16k
                    or bd4_8k_s4
                    or bd4_kn_b256_lc_c8k_s4
                    or bd4_kn_lrg_c8k_s4
                )
                else _STEP_C_LARGE_B_RING_GRP_MAX_BKV_ROWS
            )
        elif kv_pack_dense2 and bool(allow_large_b) and eff_b >= 256:
            # Wave-26/71 (w42/w71): B=256 (and K=2 B=384 split) D2 runs c8k s=3 g=4 (24 MiB),
            # whereas K=60 B>=384 VMEM-OOMs (65.19M > 63.94M) with c8k and fits c4k s=3 g=4 (12 MiB).
            rg_limit = (
                (96 * 512)
                if (eff_b == 256 or k2_fused)
                else _STEP_C_LARGE_B_RING_GRP_MAX_BKV_ROWS
            )
        elif kv_pack_dense2 and bool(allow_large_b) and eff_b == 128:
            # Wave-26/37/95 (w42/w53/dec-rpa-w95): B=128 D2 8K/1K (pps<64) & K=1 fit unsplit s=3 g=4 c4k (12 MiB);
            # TP=8 K=2 LC (pps>=64) uses defer_b2_weights to unlock c8k s=2 g=4 (64*512 = 16 MiB);
            # TP=8 K>2 LC (pps>=64) promotes c4k s=4 g=4 (64*512 = 16 MiB).
            rg_limit = (
                (64 * 512)
                if (d2_b128_lc_c8k or d2_kn_b128_lc_c4k_s4)
                else _STEP_C_LARGE_B_RING_GRP_MAX_BKV_ROWS
            )
        elif d2_b8_b16_lc_c8k and eff_b == 8:
            # Wave-31 (w47): TP=8 B=8 D2 LC (pps>=64) replicated K=2 fits c8k s=3 g=4 (24 MiB:
            # -2.18/-5.23/-11.24 us at 64K/128K/256K vs c4k s=4 g=4; 8K1K pps<64 stays c4k).
            rg_limit = 96 * 512
        else:
            rg_limit = _step_c_max_bkv_rows(
                eff_b,
                kv_pack_dense2=kv_pack_dense2,
                kv_pack_bd4=kv_pack_bd4,
                allow_large_b=bool(allow_large_b),
                base_rows=_STEP_C_GROUP_MAX_BKV_ROWS,
            )
        ring_cands = []
        d2_b256_c8k = (
            kv_pack_dense2
            and (eff_b == 256 or k2_fused)
            and eff_b >= 256
            and bool(allow_large_b)
            and pages_per_seq >= 16
            and (not explicit_ring_c4k)
        )
        bd4_b16_short_c4k = (
            kv_pack_bd4
            and eff_b == 16
            and pages_per_seq < 64
            and not (raw_toks & {"c8192", "c8k", "ring8k", "s2", "s3"})
        )
        if bd4_lc_c16k:
            base_chunks = (16384, 8192, 4096)
        elif bd4_b16_short_c4k:
            # Wave-35 (w51): BD4 B=16 non-LC (pps<64, u222/pd222-p0k-b16s & 11k-f18) cuts
            # bkv 12->8 MiB with c4k s=4 g=4 (-8.40..-12.55 us/pair = -2.8%..-4.4% across 1K..24K).
            base_chunks = (4096, 8192)
        elif (
            kv_pack_dense2
            and eff_b == 8
            and pages_per_seq >= 64
            and getattr(cfg_rpa, "quest_top_k", 0) > 0
            and not (raw_toks & {"c8192", "c8k", "ring8k"})
        ):
            # Replicated K=2 B=8 D2 + Quest (n_sub=4) overflows 63.94 MiB VMEM with c8k; use c4k.
            base_chunks = (4096, 8192)
        elif (
            kv_pack_bd4
            and (eff_b >= 64 or prefer_bd4_lc_c8k)
            and pages_per_seq >= 16
            and (not explicit_ring_c4k)
        ) or d2_b256_c8k or d2_b8_b16_lc_c8k or d2_b128_lc_c8k:
            base_chunks = (8192, 4096)
        else:
            base_chunks = (cfg_rpa.chunk_sz,)
        d2_lc_s2g4 = (
            kv_pack_dense2
            and 16 <= eff_b <= 64
            and pages_per_seq >= 64
            and ("s3" not in raw_toks)
            and ("s4" not in raw_toks)
        )
        if (
            kv_pack_dense2
            and cfg_rpa.batch_full
            and eff_b >= 64
            and cfg_rpa.ring_group_size == 2
            and not (raw_toks & {"nobatch4", "b1", "b2", "noringgrp"})
        ):
            no_fold = "nofold" in raw_toks
            cfg_rpa = dataclasses.replace(
                cfg_rpa,
                ring_group_size=4,
                fold_col=(cfg_rpa.fold_col or (not no_fold)),
                fold_128=(cfg_rpa.fold_128 or (not no_fold)),
            )
        for c_chunk in base_chunks:
            if c_chunk < page_size or (c_chunk % page_size) != 0:
                continue
            c_pgs = max(1, c_chunk // page_size)
            if kv_pack_bd4 and c_chunk >= 16384:
                slot_grp_pairs = ((2, 4),)
            elif bd4_b16_short_c4k and c_chunk == 4096:
                slot_grp_pairs = ((4, 4), (3, 4), (cfg_rpa.num_slots, 2), (2, 4))
            elif bd4_8k_s4 and c_chunk == 8192:
                slot_grp_pairs = ((4, 4), (3, 4), (cfg_rpa.num_slots, 2), (2, 4))
            elif (bd4_kn_b64_lc_c8k_s4 or bd4_kn_b256_lc_c8k_s4 or bd4_kn_lrg_c8k_s4) and c_chunk == 8192:
                slot_grp_pairs = ((4, 4), (3, 4), (cfg_rpa.num_slots, 2), (2, 4))
            elif kv_pack_bd4 and (eff_b >= 64 or (prefer_bd4_lc_c8k and eff_b >= 32)) and (
                cfg_rpa.num_slots >= 3
                or (prefer_bd4_lc_c8k and c_chunk == 8192 and "s2" not in raw_toks)
            ):
                slot_grp_pairs = ((3, 4), (cfg_rpa.num_slots, 4), (cfg_rpa.num_slots, 2), (2, 4))
            elif d2_b128_lc_c8k and c_chunk >= 8192:
                slot_grp_pairs = ((2, 4), (3, 2))
            elif (d2_kn_b128_lc_c4k_s4 or d2_kn_b64_lc_c4k_s4) and c_chunk == 4096:
                slot_grp_pairs = ((4, 4), (3, 4), (3, 2), (2, 4))
            elif kv_pack_dense2 and eff_b >= 128 and bool(allow_large_b) and cfg_rpa.num_slots >= 3:
                slot_grp_pairs = ((3, 4), (cfg_rpa.num_slots, 4), (3, 2), (cfg_rpa.num_slots, 2))
            elif d2_b8_b16_lc_c8k and eff_b == 8 and c_chunk >= 8192:
                slot_grp_pairs = ((3, 4), (2, 4), (cfg_rpa.num_slots, 2))
            elif d2_lc_s2g4 and c_chunk >= 8192:
                # Wave-26/31 (w42/w47): D2 LC s=2 g=4 c8k (16 MiB unsplit, 0-ULP) beats s3 g2 c8k
                # on B=64 (-23.3/-48.8 us at 64K/128K) & B=16 (-6.21/-15.11/-32.58 us at 64K..256K).
                slot_grp_pairs = ((cfg_rpa.num_slots, 4), (3, 4), (2, 4), (cfg_rpa.num_slots, 2))
            else:
                slot_grp_pairs = (
                    (cfg_rpa.num_slots, 4),
                    (3, 4),
                    (cfg_rpa.num_slots, 2),
                    (2, 4),
                )
            for c_slots, c_grp in slot_grp_pairs:
                ring_cands.append((c_slots, c_grp, c_chunk, c_pgs))
        for cand_slots, cand_grp, cand_chunk, cand_pgs in ring_cands:
            max_r_slots = (
                4
                if (
                    (bd4_8k_s4 and cand_chunk == 8192)
                    or ((bd4_kn_b64_lc_c8k_s4 or bd4_kn_b256_lc_c8k_s4 or bd4_kn_lrg_c8k_s4) and cand_chunk == 8192)
                    or (bd4_b16_short_c4k and cand_chunk == 4096)
                    or ((d2_kn_b128_lc_c4k_s4 or d2_kn_b64_lc_c4k_s4) and cand_chunk == 4096)
                )
                else (
                    max(3, cfg_rpa.num_slots)
                    if (prefer_bd4_lc_c8k and cand_chunk == 8192 and "s2" not in raw_toks)
                    else cfg_rpa.num_slots
                )
            )
            if (
                cand_slots > max_r_slots
                or cand_grp > cfg_rpa.ring_group_size
                or (eff_b % cand_grp) != 0
            ):
                continue
            cand_cfg = dataclasses.replace(
                cfg_rpa,
                num_slots=cand_slots,
                chunk_sz=cand_chunk,
                max_ring_pages=cand_pgs,
                ring_group_size=cand_grp,
                swabatch_group_size=1,
            )
            if (
                can_use_ring4k_group_runtime(
                    cand_cfg,
                    decode_query_size=1,
                    kv_pack_dense2=kv_pack_dense2,
                    kv_pack_bd4=kv_pack_bd4,
                    probe=None,
                    b_tokens=eff_b,
                    max_num_seqs=eff_seqs,
                    bkv_slot_pages=cand_grp * cand_pgs,
                    has_init_sv=True,
                )
                and cand_slots * cand_grp * cand_pgs * phys_page_rows <= rg_limit
            ):
                cfg_rpa = cand_cfg
                eff_grp = cand_grp
                use_grp_vec = True
                break
    if not use_grp_vec:
        cfg_rpa = dataclasses.replace(cfg_rpa, swabatch_group_size=1, ring_group_size=1)

    bkv_slot_pages = eff_grp * cfg_rpa.max_ring_pages
    # Wave-27/38 (w43/w54): keep uncompressed 512B Full ring4k bkv at 8 pages/slot (g=4 x 2p = 1024
    # tokens, avoiding w_pg=3/4 +420 KB IMEM & 16 MiB bkv overhead on 1/1K B=64/256) and promote
    # s=3->4 (8 MiB <= max_bkv_rows=10 MiB unsplit) across B=32..256 (-18.7 us B<=64; -53.1 us
    # -5.1% B=128 & -108.8 us -6.3% B=256 on 8K/1K, 0-ULP) unless explicitly opted out (s2/s3/b1).
    if (
        cfg_rpa.loop_kind == "ring4k"
        and sliding_window is None
        and (not kv_pack_dense2)
        and (not kv_pack_bd4)
        and sh_grp == 0
        and (not cfg_rpa.fp8_dots)
        and eff_b >= 32
        and eff_b == eff_seqs
        and pages_per_seq > 4
        and cfg_rpa.num_slots >= 3
        and ("nobatch4" not in raw_toks)
        and ("b1" not in raw_toks)
        and (eff_b % 4) == 0
    ):
        # Wave-41 (w57): on K=2 uncompressed 512B Full ring4k B in (64, 128) with pps > 16
        # (live u221/pd221/u222/pd222-11k-f18 & f18rc + B=128 8K+/11K), c=8192 s=4 (16 MiB:
        # unsplit on B=64 & TP=16 B=128; defer_b2 on TP=8 B=128) saves -13.85..-19.26 us TP=8 B=64,
        # -12.41..-20.93 us TP=16 B=64, and -25.76..-36.74 us TP=8 B=128 across 8.7K/11K while
        # keeping 1K (short_cfg) & 4K flat (+0.08..+0.65 us, 0-ULP).
        use_512_ring8k_s4 = (
            k2_fused
            and eff_b in (64, 128)
            and page_size >= 512
            and pages_per_seq > 16
            and not (raw_toks & {"c4096", "c4k", "ring4k", "s2", "s3"})
        )
        if use_512_ring8k_s4:
            c8_pgs = max(1, 8192 // max(page_size, 1))
            ring8k_lim = (64 * 512) if eff_b == 128 else max_bkv_rows
            if 4 * c8_pgs * phys_page_rows <= ring8k_lim:
                cfg_rpa = dataclasses.replace(
                    cfg_rpa,
                    chunk_sz=8192,
                    max_ring_pages=c8_pgs,
                    num_slots=max(cfg_rpa.num_slots, 4),
                )
                bkv_slot_pages = max(bkv_slot_pages, c8_pgs)
        if (
            not use_512_ring8k_s4
            and not (raw_toks & {"s2", "s3"})
            and 4 * 8 * phys_page_rows <= max_bkv_rows
        ):
            cfg_rpa = dataclasses.replace(cfg_rpa, num_slots=max(cfg_rpa.num_slots, 4))
        bkv_slot_pages = max(bkv_slot_pages, 8)
    priv_grp, priv_blk_pg = _priv_group_plan(
        cfg_rpa,
        kv_pack_dense2=kv_pack_dense2,
        kv_pack_bd4=kv_pack_bd4,
    )
    _w106_bd4_bf16 = (
        kv_pack_bd4
        and (not k2_fused)
        and (world_size is None or int(world_size) == 16)
        and eff_b in (64, 128, 256, 384)
        and sh_grp in (64, 128, 256)
        and (not (cfg_rpa.shared_fp8_qkpv or cfg_rpa.shared_fp8_pv_only))
        and not (raw_toks & {"noprivgrp", "privg2"})
    )
    if (priv_grp > 1 or _w106_bd4_bf16) and kv_pack_bd4:
        # Wave-103..109 (dec-rpa-w103..w109): on K>2 TP=16 BD4 shared64/128/256:
        # - w107: shared64 B=128/256/384 -> pg=2/pbp=32 (s=4 on B=128/384, s=3 on B=256).
        # - w109: (a) BF16 B=64 pps>160 -> pg=2/pbp=32/s=3 (MIX_P272 -2.05%, 128K -2.88%,
        #   MIX_P544 -6.83%, 256K -3.78% 9/9; pps<=160 stays pg=4/pbp=8/s=4); (b) shared128
        #   (B=128/256/384) & shared256 (B=256) BF16 & SHFP8 promoted from scalar pg=1/pbp=0 to
        #   pg=2/pbp=32 (BF16 -30.5%..-71.1% / -13.5..-280.7ms; SHFP8 c4k -16.9%..-45.5%, 9/9).
        _w104_bd4_big = (
            (not k2_fused)
            and (world_size is None or int(world_size) == 16)
            and eff_b in (128, 256, 384)
            and sh_grp in (64, 128, 256)
            and cfg_rpa.shared_fp8_qkpv
            and not (raw_toks & {"noprivgrp", "privg2"})
        )
        _w105_bd4_pg = (
            (8 if eff_b == 256 else 16)
            if (
                _w104_bd4_big
                and eff_b in (256, 384)
                and cfg_rpa.chunk_sz == 4096
                and cfg_rpa.max_ring_pages == 8
                and not (raw_toks & {"privg4", "s4"})
            )
            else 4
        )
        if _w106_bd4_bf16:
            if eff_b == 64:
                if pages_per_seq > 160 and not (raw_toks & {"privg4", "s2", "s4"}):
                    _pg_w106, _pbp_w106, _ns_w106 = 2, 32, 3
                else:
                    _pg_w106, _pbp_w106, _ns_w106 = 4, 8, cfg_rpa.num_slots
            elif raw_toks & {"privg4", "s2", "s4"}:
                _pg_w106, _pbp_w106, _ns_w106 = 4, 8, min(cfg_rpa.num_slots, 4)
            elif not (raw_toks & {"privg8", "privg16", "s3"}):
                # Wave-107/109: pg=2 + pbp=32 (spg=64).
                # shared64: B=128/384 s=4, B=256 s=3 (s=4 OOMs on shared64 B=256).
                # shared128/256 BF16: B=128/256/384 s=4 fits VMEM (-53.6%..-71.1%, 9/9).
                _pg_w106, _pbp_w106 = 2, 32
                _ns_w106 = 3 if (eff_b == 256 and sh_grp == 64) else 4
            else:
                _pg_w106 = 16 if eff_b == 384 else 8
                _pbp_w106 = 8
                _ns_w106 = 3 if cfg_rpa.num_slots > 3 else cfg_rpa.num_slots
            cfg_rpa = dataclasses.replace(
                cfg_rpa, priv_group_size=_pg_w106, priv_blk_pages=_pbp_w106, num_slots=_ns_w106
            )
            priv_grp = _pg_w106
            priv_blk_pg = _pbp_w106
        elif (
            (not k2_fused)
            and (world_size is None or int(world_size) == 16)
            and sh_grp in (64, 128, 256)
            and cfg_rpa.shared_fp8_qkpv
            and (priv_grp == 2 if sh_grp == 64 else priv_grp == 4)
            and priv_blk_pg == 8
            and (
                (eff_b == 64 and (cfg_rpa.num_slots * max(bkv_slot_pages, 32) * phys_page_rows <= max_bkv_rows))
                or _w104_bd4_big
            )
        ):
            _w111_sh_b64 = (
                eff_b == 64
                and sh_grp == 64
                and pages_per_seq > 160
                and cfg_rpa.chunk_sz == 4096
                and cfg_rpa.max_ring_pages == 8
                and not (
                    raw_toks
                    & {"c8192", "c8k", "noprivgrp", "privg2", "privg4", "privg8", "privg16", "s2", "s3", "s4"}
                )
            )
            _w107_sh = _w111_sh_b64 or (
                _w104_bd4_big
                and (
                    (cfg_rpa.chunk_sz == 4096 and cfg_rpa.max_ring_pages == 8)
                    or (eff_b == 128 and cfg_rpa.chunk_sz == 8192 and cfg_rpa.max_ring_pages == 16)
                )
                and not (raw_toks & {"privg4", "privg8", "privg16", "s2", "s3", "s4"})
            )
            if _w107_sh:
                # Wave-107/109/111/112: SHFP8 pg=2/pbp=32 (spg=64):
                # shared64: B=64 (pps>160 c4k sub=0) / B=128 (c4k sub=0) / B=384 s=4, B=256 s=3.
                # shared128/256 (c4k sub=0): B=128/384 s=4 (-21%..-42%), B=256 s=3 (-17%..-45.5%).
                _pg_w107, _pbp_w107 = 2, 32
                _ns_w107 = 3 if eff_b == 256 else 4
                cfg_rpa = dataclasses.replace(
                    cfg_rpa, priv_group_size=_pg_w107, priv_blk_pages=_pbp_w107, num_slots=_ns_w107
                )
                priv_grp = _pg_w107
                priv_blk_pg = _pbp_w107
            else:
                _ns_w104 = (
                    3
                    if ((eff_b == 128 or _w105_bd4_pg > 4) and cfg_rpa.num_slots > 3)
                    else cfg_rpa.num_slots
                )
                cfg_rpa = dataclasses.replace(
                    cfg_rpa, priv_group_size=_w105_bd4_pg, priv_blk_pages=8, num_slots=_ns_w104
                )
                priv_grp = _w105_bd4_pg
        else:
            _w111_sh_b64 = False
        need_slot_pg = max(bkv_slot_pages, priv_grp * priv_blk_pg)
        if (
            (_w104_bd4_big and priv_grp * priv_blk_pg in (32, 64, 128))
            or (_w106_bd4_bf16 and priv_blk_pg in (8, 32))
            or (_w111_sh_b64 and priv_grp * priv_blk_pg == 64)
            or (cfg_rpa.num_slots * need_slot_pg * phys_page_rows <= max_bkv_rows)
        ):
            bkv_slot_pages = need_slot_pg
        else:
            cfg_rpa = dataclasses.replace(cfg_rpa, priv_group_size=1, priv_blk_pages=0)
    elif priv_grp > 1 and kv_pack_dense2 and bkv_slot_pages >= 16 and sh_grp >= 64:
        # Wave-28/33/39 (w44/w49/w55): on TP=8 D2 shared64 c=8192 (live u221/pd221-p64k/128k/256k-c64):
        # - K=2 (k2_fused=True, TP=8, B=64, pps>=64): defer_b2_weights frees 18 MiB w_pre_pair_buf
        #   with zero overhead (-0.2..-1.1 us, 0-ULP on B=64 PAIR_RS=1), unlocking s=4 + pg=4/8
        #   (16 MiB) + sh_sub_chunk=4096 for shfp8 (-11.73/-10.97/-16.66 us/pair uniform, -10.47/
        #   -11.52/-11.58 us minimal-MoE sparse, -3.33 us p=512 & -2.80 us p=2K across 64K..256K).
        # - K=1 (k2_fused=False): s<=3 stays 6 MiB unsplit (pg=2/8); s>=4 promotes pg=4/8 (16 MiB).
        need_pg4_slot = max(bkv_slot_pages, 32)
        d2_sh64_k2 = (
            k2_fused
            and (world_size is None or int(world_size) == 8)
            and eff_b == 64
            and pages_per_seq >= 64
            and cfg_rpa.num_slots >= 3
        )
        eff_s = (
            max(cfg_rpa.num_slots, 4)
            if (d2_sh64_k2 and not (raw_toks & {"s2", "s3"}))
            else cfg_rpa.num_slots
        )
        if (
            (eff_s >= 4 or d2_sh64_k2)
            and eff_s * need_pg4_slot * phys_page_rows <= max_bkv_rows
        ):
            eff_sub = (
                4096
                if (
                    d2_sh64_k2
                    and cfg_rpa.shared_fp8_qkpv
                    and cfg_rpa.chunk_sz == 8192
                    and not (raw_toks & {"shsub1k", "shsub2k", "shsub512", "noshsub"})
                )
                else cfg_rpa.sh_sub_chunk
            )
            cfg_rpa = dataclasses.replace(
                cfg_rpa,
                num_slots=eff_s,
                sh_sub_chunk=eff_sub,
                priv_group_size=4,
                priv_blk_pages=8,
            )
            bkv_slot_pages = need_pg4_slot
        elif (
            (not k2_fused)
            and (world_size is None or int(world_size) == 8)
            and (
                (eff_b in (64, 128) and not (cfg_rpa.shared_fp8_qkpv or cfg_rpa.shared_fp8_pv_only))
                or (eff_b in (64, 128, 256, 384) and not (raw_toks & {"noprivgrp", "privg2"}))
            )
        ):
            # Wave-107/108/109/112 (dec-rpa-w107..w112): on K>2 TP=8 D2 shared>=64:
            # - B=128: pg=2, pbp=16, s=5 (MIX_P544 -9.9..-10.2ms -13%).
            # - B=64 (pps>160): pg=2, pbp=16 (BF16 s=4: -17.15%; SHFP8 s=5: -18.50%).
            # - B=256 (pps>160 & TILE_M128=1, w112): pg=2, pbp=16, s=3 (+ c4k below: when
            #   tile_m>=128 disables 18 MiB outer promote_tp8_b3_hoist in K=N, fits VMEM cleanly
            #   and beats pg=4/pbp=8/s=3 on top of w110 across shared64/128/256 BF16 & SHFP8 by
            #   -14.4ms -16.3% MIX_P272, -1.6..-1.7ms 128K, -29.2..-29.6ms -20.3%..-20.6% MIX_P544,
            #   -2.1..-2.4ms 256K 9/9; pps<=160 & TILE_M128=0 stay pg=4/pbp=8/s=3).
            # - B=384: pg=2, pbp=16, s=3 (+ c4k below: fixes CompileTimeScopedVmemOom on c8k s=4
            #   and beats pg=4/pbp=8/s=3 by -32.6..-32.9ms -14.5% MIX_P544, -575..-631KB IMEM).
            _tp8_b256_tm128 = False
            if eff_b == 256 and pages_per_seq > 160 and not (raw_toks & {"privg4", "s2", "s4"}):
                try:
                    from sglang_tpu.envs import envs as _tpu_envs_w112

                    _tp8_b256_tm128 = bool(
                        _tpu_envs_w112.SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128.get()
                    )
                except Exception:
                    _tp8_b256_tm128 = False
            if eff_b == 128 and not (raw_toks & {"privg4", "s4"}):
                cfg_rpa = dataclasses.replace(cfg_rpa, priv_group_size=2, priv_blk_pages=16)
            elif eff_b == 384 and not (raw_toks & {"privg4", "s4"}):
                cfg_rpa = dataclasses.replace(cfg_rpa, priv_group_size=2, priv_blk_pages=16, num_slots=3)
            elif _tp8_b256_tm128:
                cfg_rpa = dataclasses.replace(cfg_rpa, priv_group_size=2, priv_blk_pages=16, num_slots=3)
            elif eff_b == 64 and pages_per_seq > 160 and not (raw_toks & {"privg4", "s2", "s3"}):
                _ns_w108 = 5 if (cfg_rpa.shared_fp8_qkpv and not (raw_toks & {"s4"})) else 4
                cfg_rpa = dataclasses.replace(
                    cfg_rpa, priv_group_size=2, priv_blk_pages=16, num_slots=_ns_w108
                )
            else:
                _ns_fb = (
                    3
                    if (eff_b == 384 and not (raw_toks & {"s4"}))
                    else cfg_rpa.num_slots
                )
                cfg_rpa = dataclasses.replace(cfg_rpa, priv_group_size=4, priv_blk_pages=8, num_slots=_ns_fb)
            bkv_slot_pages = need_pg4_slot
        else:
            cfg_rpa = dataclasses.replace(cfg_rpa, priv_group_size=2, priv_blk_pages=8)
    elif (
        priv_grp > 1
        and kv_pack_dense2
        and sh_grp == 32
        and eff_b <= 384
        and (not (cfg_rpa.shared_fp8_qkpv or cfg_rpa.shared_fp8_pv_only))
        and priv_grp == 2
        and priv_blk_pg == 16
        and bool(getattr(_rpa_mod, "_is_shared32_pg1_enabled", lambda: False)())
    ):
        bkv_slot_pages = max(bkv_slot_pages, 32)
    elif priv_grp > 1:
        cfg_rpa = dataclasses.replace(cfg_rpa, priv_group_size=1, priv_blk_pages=0)
    if (
        (not shared_bad)
        and sh_grp >= 64
        and kv_pack_dense2
        and (not k2_fused)
        and (world_size is None or int(world_size) == 8)
        and eff_b in (128, 256, 384)
        and not (raw_toks & {"c8192", "c8k", "s2", "s3"})
    ):
        # Wave-101/109/113 (dec-rpa-w101/w109/w113): on K>2 (not k2_fused) TP=8 D2 shared>=64
        # B in (128, 256, 384), keep sh_sub_chunk=2048 (STRICT 0-ULP!) and slot schedule:
        # - shared64: promote c=4096 (beats c=8192 across 64K..256K and SH256P/SH480P by -0.30..-2.32ms).
        # - shared128/256 (w113, when priv_group_size * priv_blk_pages >= 16 and not shc4096/noprivgrp):
        #   promote c=8192 max_ring_pages=16 (0 extra bkv VMEM since bkv_slot_pages=32 >= 16), keeping
        #   s=5 on B=128 & s=3 on B=256/384 and q=512 (beats c=4096 STRICT 0-ULP across 64K/256K/MIX544/
        #   SH256P/SH480P by -0.16..-7.81ms / up to -8.76% BF16 & -0.09..-0.92ms / -0.5..-6KB IMEM SHFP8).
        # Keep B=64 at c8k (BF16 B=64 c4k regresses +0.791ms; SHFP8 B=64 c8k+unr_sm0 wins -1.006ms).
        if 4 * 8 * phys_page_rows <= max_bkv_rows:
            _is_fp8_w101 = bool(cfg_rpa.shared_fp8_qkpv or cfg_rpa.shared_fp8_pv_only)
            _sub_keep_w101 = (
                cfg_rpa.sh_sub_chunk
                if cfg_rpa.sh_sub_chunk > 0
                else (2048 if _is_fp8_w101 else 0)
            )
            if eff_b in (256, 384) and (cfg_rpa.priv_group_size == 4 or cfg_rpa.priv_blk_pages == 16):
                _ns_w101 = 3
            elif eff_b == 128 and cfg_rpa.priv_blk_pages == 16 and not (raw_toks & {"s4"}):
                _ns_w101 = 5
            else:
                _ns_w101 = 4
            _use_c8k_w113 = (
                sh_grp >= 128
                and (cfg_rpa.priv_group_size * cfg_rpa.priv_blk_pages >= 16)
                and not (raw_toks & {"shc4096", "shc1024", "c2048", "noprivgrp"})
            )
            _c_w101 = 8192 if _use_c8k_w113 else 4096
            _mrp_w101 = 16 if _use_c8k_w113 else 8
            cfg_rpa = dataclasses.replace(
                cfg_rpa,
                chunk_sz=_c_w101,
                max_ring_pages=_mrp_w101,
                num_slots=_ns_w101,
                sh_sub_chunk=_sub_keep_w101,
            )
            bkv_slot_pages = max(
                _mrp_w101,
                (
                    cfg_rpa.priv_group_size * cfg_rpa.priv_blk_pages
                    if cfg_rpa.priv_group_size > 1
                    else _mrp_w101
                ),
            )
    if (
        (not shared_bad)
        and sh_grp >= 64
        and kv_pack_dense2
        and (not k2_fused)
        and (world_size is None or int(world_size) == 8)
        and not (cfg_rpa.shared_fp8_qkpv or cfg_rpa.shared_fp8_pv_only)
        and cfg_rpa.shared_q_tile == 1024
        and not (raw_toks & {"q1024", "q128", "shq256", "forceq256"})
    ):
        # Wave-94 (dec-rpa-w94): on K>2 (not k2_fused) TP=8 D2 !shfp8 shared64 (B>=64),
        # shared_q_tile=512 keeps sh_sub_chunk=2048 (0-ULP) while cutting -80.5..-90.0 KB
        # IMEM and winning -103..-1,659 us (-0.47%..-2.58%, 9/9 across 64K..256K x B=64..256),
        # preserving K=2, shfp8, BD4, and explicit q1024/q128/shq256/forceq256 opt-outs.
        cfg_rpa = dataclasses.replace(cfg_rpa, shared_q_tile=512)
    _is_shfp8_w119 = bool(cfg_rpa.shared_fp8_qkpv and (not cfg_rpa.shared_fp8_pv_only))
    _is_bf_w119 = bool(not (cfg_rpa.shared_fp8_qkpv or cfg_rpa.shared_fp8_pv_only))
    _w119_c16k_d2 = (
        kv_pack_dense2
        and (world_size is None or int(world_size) == 8)
        and (
            (
                _is_shfp8_w119
                and (
                    (sh_grp == 128 and eff_b in (128, 256, 384))
                    or (sh_grp == 256 and eff_b == 256)
                )
            )
            or (_is_bf_w119 and sh_grp == 128 and eff_b in (256, 384))
        )
        and not (
            raw_toks
            & {"c8192", "c8k", "shc4096", "shc1024", "c2048", "noprivgrp", "s2", "s3"}
        )
    )
    _w119_c16k_bd4 = (
        kv_pack_bd4
        and (world_size is None or int(world_size) == 16)
        and _is_bf_w119
        and sh_grp == 128
        and eff_b in (256, 384)
        and cfg_rpa.priv_group_size == 2
        and cfg_rpa.priv_blk_pages == 32
        and not (
            raw_toks
            & {
                "c8192",
                "c8k",
                "shc4096",
                "shc1024",
                "c2048",
                "noprivgrp",
                "privg4",
                "s2",
                "s3",
            }
        )
    )
    if (
        bool(getattr(_rpa_mod, "_ENABLE_SH_C16K_W119", True))
        and (not shared_bad)
        and (not k2_fused)
        and (page_size == 512)
        and cfg_rpa.chunk_sz == 8192
        and cfg_rpa.max_ring_pages == 16
        and cfg_rpa.sh_sub_chunk == 2048
        and bkv_slot_pages >= 32
        and (_w119_c16k_d2 or _w119_c16k_bd4)
    ):
        # Wave-119 (dec-rpa-w119): promote c=8192 -> c=16384 (max_ring_pages=32, 0 extra
        # bkv VMEM since bkv_slot_pages>=32, preserving sh_sub_chunk=2048 for STRICT 0-ULP)
        # paired with u32 hoisted-offset full-block shared DMA and unified 4-QT sub-chunked
        # tails (-65..-290KB IMEM across TP=8 D2 SH128/SH256/BF128 & TP=16 BD4 BF128).
        cfg_rpa = dataclasses.replace(
            cfg_rpa,
            chunk_sz=16384,
            max_ring_pages=32,
        )
    if (
        bool(getattr(_rpa_mod, "_ENABLE_W125_PG1_QUAD_SH_LEAN", False))
        and (not shared_bad)
        and (not k2_fused)
        and kv_pack_bd4
        and (world_size is None or int(world_size) == 16)
        and _is_shfp8_w119
        and sh_grp == 128
        and eff_b == 384
        and (page_size == 512)
        and cfg_rpa.chunk_sz == 4096
        and cfg_rpa.max_ring_pages == 8
        and cfg_rpa.sh_sub_chunk == 0
        and bkv_slot_pages >= 32
        and not (
            raw_toks
            & {"c8192", "c8k", "shc4096", "shc1024", "c2048", "noprivgrp", "s2", "s3"}
        )
    ):
        # Wave-125 (dec-rpa-w125): On K>2 TP=16 BD4 shfp8 shared128 B=384, promote
        # c=4096 sub=0 -> c=16384 mrp=32 sub=4096 (0 extra VMEM since bkv_slot_pages=64>=32,
        # preserving sub_w=4096 for STRICT 0-ULP: -85KB IMEM, -0.15ms SH480P, -0.08ms SH256P;
        # preserves B=256 where c16k exceeds 63.94M VMEM and B=512).
        cfg_rpa = dataclasses.replace(
            cfg_rpa,
            chunk_sz=16384,
            max_ring_pages=32,
            sh_sub_chunk=4096,
        )
    return cfg_rpa, one_block_per_seq, bkv_slot_pages, use_grp_vec, True


def b1_moe_b2_rpad_chip_sharded_jax(
    rank: jax.Array,
    stream_chip: jax.Array,
    gated_attn: jax.Array,
    wo_w8k: jax.Array,
    wo_scale: jax.Array,
    pa_alpha: jax.Array,
    pa_beta: jax.Array,
    pre_ff_gain: jax.Array,
    w_pre_pair_w8k: jax.Array,
    w_pre_pair_scale: jax.Array,
    w_router_km: jax.Array,
    pre_exp_gain: jax.Array,
    bias: jax.Array,
    w1: jax.Array,
    s1: jax.Array,
    w2: jax.Array,
    s2: jax.Array,
    post_exp_norm: jax.Array,
    w_post_tp2_w8k: jax.Array,
    s_post_tp2: jax.Array,
    post_ff_gain: jax.Array,
    pf_alpha: jax.Array,
    pf_beta: jax.Array,
    next_in_gain: jax.Array,
    next_w_qkv_w8k: jax.Array,
    next_s_qkv: jax.Array,
    next_w_gate_w8k: jax.Array,
    next_s_gate: jax.Array,
    kv_cache_fused: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    cu_kv_lens: jax.Array,
    distribution: jax.Array,
    cos_sin_step: jax.Array | None = None,
    rep_w1: jax.Array | None = None,
    rep_s1: jax.Array | None = None,
    rep_w2: jax.Array | None = None,
    rep_s2: jax.Array | None = None,
    replica_meta: jax.Array | None = None,
    spec_home_slot: jax.Array | None = None,
    free_params: jax.Array | None = None,
    layer_idx: jax.Array | None = None,
    *,
    world_size: int = 8,
    pa_eps: float = 1e-8,
    pre_ff_eps: float = 1e-5,
    pre_ff_scale_input: bool = False,
    router_multiplier: float = 1.0,
    pre_exp_eps: float = 1e-5,
    pre_exp_scale_input: bool = False,
    post_ff_eps: float = 1e-8,
    post_ff_scale_input: bool = True,
    next_in_eps: float = 1e-5,
    next_in_scale_input: bool = False,
    qkv_norm_eps: float = 1e-5,
    query_scale: float = 1.0,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    rpa_sm_scale: float = 1.0,
    rpa_sliding_window: int | None = None,
    rpa_k_scale: float = 1.0,
    rpa_v_scale: float = 1.0,
    rpa_out_norm_eps: float = 1e-5,
    rpa_mode_str: str | None = None,
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
    replica_cost_mode: str = "active",
    ep_axis_name: str = "model",
    config: SparseDecodeConfig | None = None,
    collective_id: int = _W8_CID_BASE + 22,
    interpret: bool = False,
    skip_kv_write: bool = False,
    allow_large_b: bool | None = None,
    allow_adaptive_1k: bool | None = None,
    short_full_cap: int | None = None,
    pre_exp_fp8_act_scale: float | None = None,
    next_in_fp8_act_scale: float | None = None,
    k_summary: jax.Array | None = None,
):
    """Fused Step (c) superkernel: ``[chip_b1 + muse_sparse(3d) + chip_b2 + RPAd]``."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import align_to, cdiv

    if kv_pack_bd4:
        if world_size != 16:
            raise ValueError(f"Step (c) kv_pack_bd4 requires world_size=16, got {world_size}")
        kv_pack_dense2 = False

    st = _prepare_chip_b1_moe_b2_setup(
        rank, stream_chip, gated_attn, wo_w8k, wo_scale, pa_alpha, pa_beta,
        pre_ff_gain, w_pre_pair_w8k, w_pre_pair_scale, w_router_km, pre_exp_gain,
        bias, w1, s1, w2, s2, post_exp_norm,
        w_post_tp2_w8k, s_post_tp2, post_ff_gain, pf_alpha, pf_beta, next_in_gain,
        next_w_qkv_w8k, next_s_qkv, next_w_gate_w8k, next_s_gate,
        cos_sin_step, rep_w1, rep_s1, rep_w2, rep_s2, replica_meta,
        spec_home_slot, free_params,
        world_size=world_size, fuse_qkv_epi=True, config=config, interpret=interpret,
        has_rpad=True,
        pre_exp_fp8_act_scale=pre_exp_fp8_act_scale,
        next_in_fp8_act_scale=next_in_fp8_act_scale,
    )
    rows = st["rows"]
    r_pair = st["r_pair"]
    hidden = st["hidden"]
    max_step_c_rows = 512 if world_size == 16 else 384
    if rows > max_step_c_rows:
        raise ValueError(f"Step (c) requires B <= {max_step_c_rows} to fit VMEM, got B={rows}")

    eff_sw = None if (rpa_sliding_window is None or rpa_sliding_window <= 0) else int(rpa_sliding_window)
    kv_cache_flat = kv_cache_fused
    eff_page_indices = page_indices
    if layer_idx is not None:
        num_blocks, layer_num = kv_cache_fused.shape[:2]
        kv_cache_flat = kv_cache_fused.reshape(
            (num_blocks * layer_num,) + kv_cache_fused.shape[2:]
        )
        eff_page_indices = page_indices * jnp.int32(layer_num) + layer_idx.reshape(()).astype(jnp.int32)

    if rpa_mode_str is None:
        try:
            from sglang_tpu.envs import envs as tpu_envs

            rpa_mode_str = str(tpu_envs.SGLANG_TPU_RPA_V3_DECODE_FAST.get()).strip()
        except Exception:
            rpa_mode_str = ""
        if not rpa_mode_str:
            rpa_mode_str = "v2"

    max_num_seqs = kv_lens.shape[0]
    pages_per_seq = eff_page_indices.shape[0] // max_num_seqs
    phys_page_rows = kv_cache_flat.shape[1]
    dist_len = int(distribution.shape[0])
    has_shared_prefix = dist_len > 3
    shared_group_size = (
        max_num_seqs // (dist_len - 3)
        if (has_shared_prefix and (max_num_seqs % (dist_len - 3)) == 0)
        else 0
    )
    cfg_rpa, one_block_per_seq, bkv_slot_pages, use_grp_vec, is_ok = resolve_step_c_rpa_plan(
        rpa_mode_str,
        sliding_window=eff_sw,
        pages_per_seq=pages_per_seq,
        phys_page_rows=phys_page_rows,
        kv_pack_dense2=kv_pack_dense2,
        kv_pack_bd4=kv_pack_bd4,
        b_tokens=rows,
        max_num_seqs=max_num_seqs,
        shared_group_size=shared_group_size,
        has_shared_prefix=has_shared_prefix,
        allow_large_b=allow_large_b,
        world_size=world_size,
    )
    if not is_ok:
        raise ValueError(
            "Step (c) requires RPAd bkv within VMEM budget and compatible shared_group; "
            f"got num_slots={cfg_rpa.num_slots}, max_ring_pages={cfg_rpa.max_ring_pages}, "
            f"phys_page_rows={phys_page_rows}, loop_kind={cfg_rpa.loop_kind!r}, B={rows}"
        )
    if world_size == 16 and cfg_rpa.num_slots > 4:
        raise ValueError(
            f"TP=16 Step (c) aliases bkv_sems on rs_pair_ssem (8); requires num_slots <= 4, got {cfg_rpa.num_slots}"
        )

    q_heads = 8 if world_size == 16 else 16
    pack2_cols = 512 if world_size == 16 else 1024
    vmem, hbm, sem = st["vmem"], st["hbm"], st["sem"]
    v_sp, h_sp = st["v_sp"], st["h_sp"]
    interpret_mode = st["interpret_mode"]
    smem = pltpu.SMEM
    b_pad32 = align_to(max(rows, 1), 32)

    scalar_args = [
        *st["scalar_args"],
        kv_lens,
        eff_page_indices,
        cu_q_lens,
        cu_kv_lens,
        distribution,
    ]
    in_specs = st["in_specs"] + (h_sp,)
    kv_in_arg = (
        kv_cache_flat
        if interpret_mode
        else pltpu.with_memory_space_constraint(kv_cache_flat, hbm)
    )
    call_args = (*scalar_args, *st["base_call_tensors"], kv_in_arg)
    kv_cache_pallas_in = len(scalar_args) + len(st["base_call_tensors"])

    if skip_kv_write:
        kv_out_shape = jax.ShapeDtypeStruct((rows, 1, 4, 128), jnp.float8_e4m3fn)
        kv_out_spec = v_sp
        pallas_aliases = {}
    else:
        kv_out_shape = (
            jax.ShapeDtypeStruct(kv_cache_flat.shape, kv_cache_flat.dtype)
            if interpret_mode
            else pltpu.HBM(kv_cache_flat.shape, kv_cache_flat.dtype)
        )
        kv_out_spec = h_sp
        pallas_aliases = {kv_cache_pallas_in: 2}

    out_shape = (
        jax.ShapeDtypeStruct((r_pair, hidden), jnp.float32),
        jax.ShapeDtypeStruct((rows, pack2_cols), jnp.bfloat16),
        kv_out_shape,
    )
    out_specs = (h_sp, v_sp, kv_out_spec)
    pack_tag = "_bd4" if kv_pack_bd4 else ("_d2" if kv_pack_dense2 else "")

    def _invoke_step_c(
        run_cfg,
        run_one_blk: bool,
        run_slot_pg: int,
        run_grp_vec: bool,
        suffix: str = "",
        run_short_cfg=None,
        run_short_cap: int = 0,
    ):
        max_blks_4k = (
            cdiv(max(pages_per_seq, 1), run_cfg.max_ring_pages)
            if run_cfg.loop_kind == "ring4k"
            else 0
        )
        sh_grp = run_cfg.shared_group_size or (16 if run_cfg.loop_kind == "shared16" else 0)
        max_blks_sh = (
            cdiv(max(pages_per_seq, 1), run_cfg.max_ring_pages) if sh_grp > 0 else 0
        )
        sh_smem_words = 4 * max(sh_grp * max_blks_sh, 0)
        if (max_num_seqs * pages_per_seq + 2 + run_cfg.num_slots + sh_smem_words) * 4 > 960 * 1024:
            sh_smem_words = 0
        smem_words = (
            2
            + run_cfg.num_slots
            + max(4 * max(max_num_seqs * max_blks_4k, 0), sh_smem_words)
        )
        q_plan = _resolve_quest_rpad_plan(
            k_summary,
            rpa_cfg=run_cfg,
            sliding_window=eff_sw,
            pages_per_seq=pages_per_seq,
            max_num_seqs=max_num_seqs,
            smem_words=smem_words,
            kv_pack_dense2=kv_pack_dense2,
            kv_pack_bd4=kv_pack_bd4,
        )
        has_quest = q_plan["has_quest"]
        quest_smem_base = q_plan["quest_smem_base"]
        smem_words = q_plan["smem_words"]
        has_short = run_short_cfg is not None
        rg_grp = (
            run_cfg.ring_group_size
            if (run_grp_vec and run_cfg.loop_kind == "ring4k")
            else 1
        )
        state_rows = q_heads * max(sh_grp, rg_grp)
        has_init_sv = bool(run_cfg.hoist_new_kv or run_grp_vec or has_short)
        scope2_rpad_vmem = (
            vmem((rows, 16, 128), jnp.bfloat16),  # rpad_q_vmem
            *(
                ()
                if skip_kv_write
                else (vmem((rows, 1, 4, 128), jnp.float8_e4m3fn),)  # rpad_kv_vmem
            ),
            vmem((rows, pack2_cols), jnp.bfloat16),  # rpad_gate_vmem
            vmem(
                (run_cfg.num_slots, run_slot_pg, phys_page_rows, 1, 4, 128),
                kv_cache_flat.dtype,
            ),
            vmem((3, state_rows, 128), jnp.float32),
            vmem((rows, q_heads, 128), jnp.bfloat16),
            *(
                (vmem((max(rows, 8), 8, 1, 4, 128), kv_cache_flat.dtype),)
                if ((kv_pack_dense2 or kv_pack_bd4) and not skip_kv_write)
                else ()
            ),
            *(
                (vmem((2, b_pad32, q_heads, 128), jnp.float32),)
                if has_init_sv
                else ()
            ),
            *q_plan["quest_vmem_shapes"],
        )
        outer_rpad_meta = [
            smem((smem_words + (4 if has_short else 0),), jnp.int32),
            *(
                (
                    ([sem((run_cfg.num_slots,))])
                    if skip_kv_write
                    else ([sem((run_cfg.num_slots,)), sem((1,))])
                )
                if world_size == 8
                else []
            ),
            *(
                ([sem((q_plan["n_kmm_slots"],))])
                if _need_outer_quest_sem(
                    world_size=world_size,
                    rpa_num_slots=run_cfg.num_slots,
                    rpa_skip_kv_write=skip_kv_write,
                    has_quest=has_quest,
                    quest_sem_slots=q_plan["n_kmm_slots"],
                )
                else []
            ),
        ]
        eff_in_specs = in_specs + ((h_sp,) if has_quest else ())
        k_sum_arg = (
            (
                q_plan["k_sum_in"]
                if interpret_mode
                else pltpu.with_memory_space_constraint(q_plan["k_sum_in"], hbm)
            ),
        ) if has_quest else ()
        eff_call_args = (*call_args, *k_sum_arg)
        kernel_fn = functools.partial(
            _b1_moe_b2_rpad_chip_sharded_kernel,
            world_size=world_size,
            scale_block=st["scale_block"],
            num_replicas=st["num_replicas"],
            sharded_moe_in=bool(st["sharded_moe_in"]),
            replica_cost_mode=replica_cost_mode,
            ep_axis_name=ep_axis_name,
            pa_eps=float(pa_eps),
            pre_ff_eps=float(pre_ff_eps),
            pre_ff_scale_input=bool(pre_ff_scale_input),
            router_multiplier=float(router_multiplier),
            pre_exp_eps=float(pre_exp_eps),
            pre_exp_scale_input=bool(pre_exp_scale_input),
            post_ff_eps=float(post_ff_eps),
            post_ff_scale_input=bool(post_ff_scale_input),
            next_in_eps=float(next_in_eps),
            next_in_scale_input=bool(next_in_scale_input),
            fuse_qkv_epi=True,
            qkv_norm_eps=float(qkv_norm_eps),
            query_scale=float(query_scale),
            k_scale=float(k_scale),
            v_scale=float(v_scale),
            has_rope=st["has_rope"],
            cfg=st["config"],
            has_spec_slot_arg=st["has_spec_slot_arg"],
            has_free_params_arg=st["has_free_params_arg"],
            interpret_mode=interpret_mode,
            alias_mate_recv=st["alias_mate_recv"],
            rpa_sm_scale=float(rpa_sm_scale),
            rpa_sliding_window=eff_sw,
            rpa_k_scale=float(rpa_k_scale) if rpa_k_scale is not None else None,
            rpa_v_scale=float(rpa_v_scale) if rpa_v_scale is not None else None,
            rpa_out_norm_eps=float(rpa_out_norm_eps),
            rpa_cfg=run_cfg,
            rpa_one_block_per_seq=bool(run_one_blk),
            rpa_kv_pack_dense2=bool(kv_pack_dense2),
            rpa_kv_pack_bd4=bool(kv_pack_bd4),
            rpa_use_grp_vec=bool(run_grp_vec),
            rpa_skip_kv_write=bool(skip_kv_write),
            rpa_short_cfg=run_short_cfg,
            rpa_short_cap_tokens=int(run_short_cap),
            rpa_short_meta_off=int(smem_words),
            rpa_has_quest=has_quest,
            rpa_quest_smem_base=quest_smem_base,
            use_3scope=st["use_3scope"],
            split_b2_rpad=bool(
                st["use_3scope"]
                and (not kv_pack_bd4)
                and (
                    run_cfg.num_slots
                    * run_slot_pg
                    * phys_page_rows
                    * (4 * 128 * jnp.dtype(kv_cache_flat.dtype).itemsize)
                    + ((2 * b_pad32 * q_heads * 128 * 4) if has_init_sv else 0)
                    > 10 * 1024**2
                )
            ),
            step_b3_moe_scope_tier=st["step_b3_moe_scope_tier"],
            step_b3_n_moe_outer=st["step_b3_n_moe_outer"],
            step_b3_s12_shapes=st["step_b3_s12_shapes"],
            step_b3_scope1_shapes=st["step_b3_scope1_shapes"],
            step_b3_scope2_shapes=st["step_b3_scope2_shapes"],
            step_b3_scope3_shapes=st["step_b3_scope3_shapes"],
            step_b3_hoist_w_pre=st["step_b3_hoist_w_pre"],
            step_b3_hoist_w_gate=st["step_b3_hoist_w_gate"],
            alias_b3_s1_in_w1=st["alias_b3_s1_in_w1"],
            pre_exp_fp8_act_scale=st["pre_exp_fp8_act_scale"],
            next_in_fp8_act_scale=st["next_in_fp8_act_scale"],
            scoped_2s_l2=st["scoped_2s_l2"],
            step_c_moe_is_scope1=st["step_c_moe_is_scope1"],
            step_c_n_moe_outer=st["step_c_n_moe_outer"],
            step_c_n_moe_scope1=st["step_c_n_moe_scope1"],
            step_c_n_b1_scope1=st["step_c_n_b1_scope1"],
            step_c_scope1_shapes=st["step_c_scope1_shapes"],
            step_c_scope2_shapes=(
                scope2_rpad_vmem
                if st["use_3scope"]
                else (*scope2_rpad_vmem, *st["scoped_2s_l2_next_in_shape"])
            ),
        )
        outer_scratch = (
            st["step_b3_outer_scratch"] if st["use_3scope"] else st["step_c_outer_scratch"]
        )
        return pl.pallas_call(
            kernel_fn,
            out_shape=out_shape,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=len(scalar_args),
                grid=(1,),
                in_specs=eff_in_specs,
                out_specs=out_specs,
                scratch_shapes=outer_scratch + outer_rpad_meta,
            ),
            input_output_aliases=pallas_aliases,
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=63 * 1024**2,
                collective_id=collective_id,
                disable_bounds_checks=True,
            ),
            interpret=st["interpret_arg"],
            name=(
                f"muse_w9_b1_moe_b2_rpad_b{rows}_tp{world_size}_k{st['scale_block']}"
                f"_r{st['num_replicas']}_{'r16' if st['is_r16'] else 'r32'}"
                f"{'_dfp' if st['has_free_params_arg'] else ''}"
                f"{pack_tag}{suffix}"
                f"_{'rope' if st['has_rope'] else 'nope'}"
            ),
        )(*eff_call_args)

    eff_short_cap = 0 if allow_adaptive_1k is False else short_full_cap
    short_cfg, short_cap = resolve_step_c_short_full_plan(
        rpa_mode_str,
        rpa_cfg=cfg_rpa,
        one_block_per_seq=one_block_per_seq,
        bkv_slot_pages=bkv_slot_pages,
        sliding_window=eff_sw,
        pages_per_seq=pages_per_seq,
        phys_page_rows=phys_page_rows,
        kv_pack_dense2=kv_pack_dense2,
        kv_pack_bd4=kv_pack_bd4,
        b_tokens=rows,
        max_num_seqs=max_num_seqs,
        shared_group_size=shared_group_size,
        cap_tokens=eff_short_cap,
    )
    st_ch, next_gated, kv_out = _invoke_step_c(
        cfg_rpa,
        one_block_per_seq,
        bkv_slot_pages,
        use_grp_vec,
        run_short_cfg=short_cfg,
        run_short_cap=short_cap,
    )
    return st_ch, next_gated, (kv_out if skip_kv_write else kv_out.reshape(kv_cache_fused.shape))


def _read_vmem_row_u32(rmw_vmem, idx, r_sub8, *, interpret_mode: bool):
    """Read row ``idx`` from a ``(..., 8, 1, 4, 128)`` FP8 VMEM buffer as ``(1, 128)`` uint32."""
    from jax import lax

    if interpret_mode:
        old_u8 = lax.bitcast_convert_type(rmw_vmem[idx, 0], jnp.uint8)
        return (
            old_u8[:, 0, :].astype(jnp.uint32)
            | (old_u8[:, 1, :].astype(jnp.uint32) << jnp.uint32(8))
            | (old_u8[:, 2, :].astype(jnp.uint32) << jnp.uint32(16))
            | (old_u8[:, 3, :].astype(jnp.uint32) << jnp.uint32(24))
        )
    rmw_u32_ref = rmw_vmem.bitcast(jnp.uint32).reshape(-1, 8, 128)
    sub_u32 = rmw_u32_ref[idx]
    return jnp.sum(
        jnp.where(r_sub8 == 0, sub_u32.astype(jnp.int32), jnp.int32(0)),
        axis=0,
        keepdims=True,
    ).astype(jnp.uint32)


def _store_vmem_row_and_dma(
    w_vmem,
    w_idx,
    cache_out_ref,
    dst_row,
    packed_u32,
    out_sem,
    *,
    interpret_mode: bool,
):
    """Store packed ``(1, 128)`` uint32 into ``w_vmem[w_idx]`` and start 1-row async HBM DMA."""
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    if interpret_mode:
        b0 = packed_u32.astype(jnp.uint8)
        b1 = (packed_u32 >> jnp.uint32(8)).astype(jnp.uint8)
        b2 = (packed_u32 >> jnp.uint32(16)).astype(jnp.uint8)
        b3 = (packed_u32 >> jnp.uint32(24)).astype(jnp.uint8)
        row_f8 = lax.bitcast_convert_type(
            jnp.stack([b0, b1, b2, b3], axis=1)[:, None, :, :],
            jnp.float8_e4m3fn,
        )
        w_vmem[w_idx] = jnp.broadcast_to(row_f8, (8, 1, 4, 128))
    else:
        w_u32_ref = w_vmem.bitcast(jnp.uint32).reshape(-1, 8, 128)
        w_u32_ref[w_idx] = jnp.broadcast_to(packed_u32, (8, 128))
    pltpu.make_async_copy(
        src_ref=w_vmem.at[w_idx, pl.ds(0, 1)],
        dst_ref=cache_out_ref.at[pl.ds(dst_row, 1)],
        sem=out_sem.at[0],
    ).start()


def _pack_kv_slot_rmw_u32(
    old_u32,
    u16_ev,
    slot,
    lane_lt_64,
    *,
    kv_pack_bd4: bool,
    interpret_mode: bool,
):
    """Merge ``u16_ev`` at non-zero sub-row ``slot`` into ``old_u32`` for bd4 or dense2."""
    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import _roll_lanes_fast

    if kv_pack_bd4:
        u16_od = jnp.where(
            lane_lt_64,
            jnp.uint32(0),
            _roll_lanes_fast(u16_ev, 64, interpret_mode=interpret_mode),
        )
        keep_lo = jnp.where(
            (slot >= 2) | ((slot == 1) & lane_lt_64),
            jnp.uint32(0x0000FFFF),
            jnp.uint32(0),
        )
        keep_hi = jnp.where(
            (slot == 3) & lane_lt_64,
            jnp.uint32(0xFFFF0000),
            jnp.uint32(0),
        )
        new_v = jnp.where((slot & 1) != 0, u16_od, u16_ev)
        new_sh = jnp.where((slot & 2) != 0, new_v << jnp.uint32(16), new_v)
        return (old_u32 & (keep_lo | keep_hi)) | new_sh
    return (old_u32 & jnp.uint32(0x0000FFFF)) | (u16_ev << jnp.uint32(16))


def _packed_kv_write_fallback_eligible(
    t_tokens: int,
    max_num_seqs: int,
    kv_trailing_shape: tuple[int, ...],
    kv_dtype,
    *,
    kv_pack_dense2: bool,
    kv_pack_bd4: bool,
) -> bool:
    """Return True when packed VMEM fast KV writer constraints are NOT met."""
    is_packed_vmem = kv_pack_bd4 or kv_pack_dense2
    # Packed BD4/D2 writers fit up to B=512 (vb_packed=64 / seqblk_r=16 divide 512);
    # unpacked 512B stays capped at 256 tokens/seqs.
    max_rows = 512 if is_packed_vmem else 256
    if t_tokens > max_rows or max_num_seqs > max_rows:
        return True
    if is_packed_vmem and (
        t_tokens < 8
        or (t_tokens % 8) != 0
        or kv_trailing_shape != (1, 4, 128)
        or kv_dtype != jnp.float8_e4m3fn
    ):
        return True
    return False


def write_decode_kv_merged_jax(
    kv_new: jax.Array,
    kv_cache_fused: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    cu_kv_lens: jax.Array,
    distribution: jax.Array,
    *,
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
    interpret: bool | object = False,
) -> jax.Array:
    """Fast per-device KV append for Step (c) (single packed SMEM prefetch + VMEM scatter)."""
    if kv_pack_bd4:
        kv_pack_dense2 = False
    is_packed_vmem = kv_pack_bd4 or kv_pack_dense2
    if _packed_kv_write_fallback_eligible(
        kv_new.shape[0],
        kv_lens.shape[0],
        kv_new.shape[1:],
        kv_new.dtype,
        kv_pack_dense2=kv_pack_dense2,
        kv_pack_bd4=kv_pack_bd4,
    ):
        from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import (
            write_kv_only_rpa_v3,
        )

        return write_kv_only_rpa_v3(
            kv_new,
            kv_cache_fused,
            kv_lens,
            page_indices,
            cu_q_lens,
            cu_kv_lens,
            distribution,
            interpret=bool(interpret),
            kv_pack_dense2=kv_pack_dense2,
            kv_pack_bd4=kv_pack_bd4,
        )

    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.attention.pallas.util import align_to, cdiv, get_tpu_version

    if kv_new.shape[1:] != kv_cache_fused.shape[2:]:
        raise ValueError(
            f"kv_new trailing shape {kv_new.shape[1:]} != kv_cache trailing shape {kv_cache_fused.shape[2:]}"
        )
    if kv_new.dtype != kv_cache_fused.dtype:
        raise ValueError(f"kv_new dtype {kv_new.dtype} != kv_cache dtype {kv_cache_fused.dtype}")
    if kv_pack_bd4 and (kv_new.shape[1:] != (1, 4, 128) or kv_new.dtype != jnp.float8_e4m3fn):
        raise ValueError(
            f"kv_pack_bd4 requires kv_new trailing shape (1, 4, 128) fp8, got {kv_new.shape[1:]} {kv_new.dtype}"
        )

    phys_page_size = kv_cache_fused.shape[1]
    max_num_seqs = kv_lens.shape[0]
    num_page_indices = page_indices.shape[0]
    flat_cache = kv_cache_fused.reshape(
        (kv_cache_fused.shape[0] * phys_page_size, *kv_cache_fused.shape[2:])
    )

    # Pack all 5 scalar-prefetch vectors into 1 contiguous SMEM buffer so XLA issues
    # a single HBM->SMEM transfer instead of 5 per layer (#4345/#4346).
    off_pg = max_num_seqs
    off_cq = off_pg + num_page_indices
    off_ckv = off_cq + (max_num_seqs + 1)
    off_dist = off_ckv + (max_num_seqs + 1)
    meta_packed = jnp.concatenate(
        [
            kv_lens.reshape(-1),
            page_indices.reshape(-1),
            cu_q_lens.reshape(-1),
            cu_kv_lens.reshape(-1),
            distribution.reshape(-1),
        ],
        axis=0,
    ).astype(jnp.int32)

    interpret_mode = interpret is not False
    tpu_version = 0 if interpret_mode else get_tpu_version()
    out_shape = (
        pltpu.HBM(shape=flat_cache.shape, dtype=flat_cache.dtype)
        if tpu_version >= 7
        else jax.ShapeDtypeStruct(shape=flat_cache.shape, dtype=flat_cache.dtype)
    )
    can_2page = phys_page_size >= kv_new.shape[0]

    def _kv_write_small_vmem_kernel(
        meta_ref,
        kv_new_ref,
        cache_in_ref,
        cache_out_ref,
        out_sem,
        wr_cnt_smem,
    ):
        del cache_in_ref
        n_seqs = jnp.clip(meta_ref[off_dist + 2], 0, max_num_seqs)

        def _seq_body(seq_idx, wr_cnt):
            q_start = meta_ref[off_cq + seq_idx]
            q_len = meta_ref[off_cq + seq_idx + 1] - q_start
            kv_len = meta_ref[seq_idx]
            active = (q_len > 0) & (kv_len >= q_len)

            if can_2page:
                @pl.when(active & (q_len == 1))
                def _write_single():
                    pos = kv_len - 1
                    seq_pg_base = cdiv(meta_ref[off_ckv + seq_idx], phys_page_size)
                    pg = meta_ref[
                        off_pg + jnp.minimum(seq_pg_base + (pos // phys_page_size), num_page_indices - 1)
                    ]
                    dst_row = pg * phys_page_size + (pos % phys_page_size)
                    pltpu.make_async_copy(
                        src_ref=kv_new_ref.at[pl.ds(q_start, 1)],
                        dst_ref=cache_out_ref.at[pl.ds(dst_row, 1)],
                        sem=out_sem.at[0],
                    ).start()

                @pl.when(active & (q_len > 1))
                def _write_multi_2page():
                    kv_start = kv_len - q_len
                    p0 = kv_start // phys_page_size
                    seq_pg_base = cdiv(meta_ref[off_ckv + seq_idx], phys_page_size)
                    tok_hi0 = jnp.minimum(kv_len, (p0 + 1) * phys_page_size)
                    n0 = tok_hi0 - kv_start
                    pg0 = meta_ref[off_pg + jnp.minimum(seq_pg_base + p0, num_page_indices - 1)]
                    dst_row0 = pg0 * phys_page_size + (kv_start - p0 * phys_page_size)
                    pltpu.make_async_copy(
                        src_ref=kv_new_ref.at[pl.ds(q_start, n0)],
                        dst_ref=cache_out_ref.at[pl.ds(dst_row0, n0)],
                        sem=out_sem.at[0],
                    ).start()

                    @pl.when(tok_hi0 < kv_len)
                    def _write_tail_page():
                        n1 = kv_len - tok_hi0
                        pg1 = meta_ref[off_pg + jnp.minimum(seq_pg_base + p0 + 1, num_page_indices - 1)]
                        pltpu.make_async_copy(
                            src_ref=kv_new_ref.at[pl.ds(q_start + n0, n1)],
                            dst_ref=cache_out_ref.at[pl.ds(pg1 * phys_page_size, n1)],
                            sem=out_sem.at[0],
                        ).start()
            else:
                @pl.when(active)
                def _write_seq():
                    kv_start = kv_len - q_len
                    p_start = kv_start // phys_page_size
                    p_end = cdiv(kv_len, phys_page_size)
                    seq_pg_base = cdiv(meta_ref[off_ckv + seq_idx], phys_page_size)

                    @pl.loop(p_start, p_end)
                    def _page(p):
                        tok_lo = jnp.maximum(kv_start, p * phys_page_size)
                        tok_hi = jnp.minimum(kv_len, (p + 1) * phys_page_size)
                        n = tok_hi - tok_lo
                        src_row = q_start + (tok_lo - kv_start)
                        pg = meta_ref[off_pg + jnp.minimum(seq_pg_base + p, num_page_indices - 1)]
                        dst_row = pg * phys_page_size + (tok_lo - p * phys_page_size)
                        pltpu.make_async_copy(
                            src_ref=kv_new_ref.at[pl.ds(src_row, n)],
                            dst_ref=cache_out_ref.at[pl.ds(dst_row, n)],
                            sem=out_sem.at[0],
                        ).start()

            return wr_cnt + jnp.where(active, q_len, jnp.int32(0))

        wr_cnt_smem[0] = lax.fori_loop(0, n_seqs, _seq_body, jnp.int32(0))
        w_cnt = wr_cnt_smem[0]

        @pl.when(w_cnt > 0)
        def _wait_all():
            src = kv_new_ref.at[pl.ds(0, w_cnt)]
            pltpu.make_async_copy(src, src, out_sem.at[0]).wait()

    def _kv_write_packed_vmem_kernel(
        meta_ref,
        kv_new_ref,
        cache_in_ref,
        cache_out_ref,
        rmw_vmem,
        w_vmem,
        in_sem,
        out_sem,
        cnt_smem,
    ):
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            _load_new_kv_1row_u16,
            _roll_lanes_fast,
        )

        pack_factor = 4 if kv_pack_bd4 else 2
        pack_mask = pack_factor - 1
        page_size = phys_page_size * pack_factor
        n_seqs = jnp.clip(meta_ref[off_dist + 2], 0, max_num_seqs)
        lane_lt_64 = (
            lax.broadcasted_iota(jnp.int32, (1, 128), 1) < 64
            if kv_pack_bd4
            else None
        )
        r_sub8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)

        def _rmw_prefetch_body(seq_idx, rmw_cnt):
            q_start = meta_ref[off_cq + seq_idx]
            q_len = meta_ref[off_cq + seq_idx + 1] - q_start
            kv_len = meta_ref[seq_idx]
            kv_start = kv_len - q_len
            need_rmw = (q_len > 0) & (kv_len >= q_len) & ((kv_start & pack_mask) != 0)

            @pl.when(need_rmw)
            def _fetch_row():
                p0 = kv_start // page_size
                seq_pg_base = cdiv(meta_ref[off_ckv + seq_idx], page_size)
                pg0 = meta_ref[off_pg + jnp.minimum(seq_pg_base + p0, num_page_indices - 1)]
                dst_row0 = pg0 * phys_page_size + ((kv_start % page_size) // pack_factor)
                pltpu.make_async_copy(
                    src_ref=cache_in_ref.at[pl.ds(dst_row0, 1)],
                    dst_ref=rmw_vmem.at[seq_idx, pl.ds(0, 1)],
                    sem=in_sem.at[0],
                ).start()

            return rmw_cnt + jnp.where(need_rmw, jnp.int32(1), jnp.int32(0))

        cnt_smem[0] = lax.fori_loop(0, n_seqs, _rmw_prefetch_body, jnp.int32(0))
        rmw_cnt = cnt_smem[0]

        @pl.when(rmw_cnt > 0)
        def _wait_rmw():
            w_ref = rmw_vmem.at[pl.ds(0, rmw_cnt), pl.ds(0, 1)]
            pltpu.make_async_copy(w_ref, w_ref, in_sem.at[0]).wait()

        def _write_packed_body(seq_idx, w_cur):
            q_start = meta_ref[off_cq + seq_idx]
            q_len = meta_ref[off_cq + seq_idx + 1] - q_start
            kv_len = meta_ref[seq_idx]
            active = (q_len > 0) & (kv_len >= q_len)
            seq_pg_base = cdiv(meta_ref[off_ckv + seq_idx], page_size)

            @pl.when(active & (q_len == 1))
            def _write_packed_single():
                pos = kv_len - 1
                pg = meta_ref[
                    off_pg + jnp.minimum(seq_pg_base + (pos // page_size), num_page_indices - 1)
                ]
                dst_row = pg * phys_page_size + ((pos % page_size) // pack_factor)
                slot = pos & pack_mask
                raw_u16 = _load_new_kv_1row_u16(
                    kv_new_ref, q_start, interpret_mode=interpret_mode
                )
                u16_ev = jnp.where(lane_lt_64, raw_u16, jnp.uint32(0)) if kv_pack_bd4 else raw_u16

                @pl.when(slot == 0)
                def _s0():
                    _store_vmem_row_and_dma(
                        w_vmem, w_cur, cache_out_ref, dst_row, u16_ev, out_sem,
                        interpret_mode=interpret_mode,
                    )

                @pl.when(slot != 0)
                def _s_rmw():
                    old_u32 = _read_vmem_row_u32(
                        rmw_vmem, seq_idx, r_sub8, interpret_mode=interpret_mode
                    )
                    packed = _pack_kv_slot_rmw_u32(
                        old_u32, u16_ev, slot, lane_lt_64,
                        kv_pack_bd4=kv_pack_bd4, interpret_mode=interpret_mode,
                    )
                    _store_vmem_row_and_dma(
                        w_vmem, w_cur, cache_out_ref, dst_row, packed, out_sem,
                        interpret_mode=interpret_mode,
                    )

            @pl.when(active & (q_len > 1))
            def _write_packed_multi():
                kv_start = kv_len - q_len

                @pl.when((kv_start & pack_mask) == 0)
                def _zero_unused_rmw():
                    rmw_vmem[seq_idx] = jnp.zeros((8, 1, 4, 128), kv_new_ref.dtype)

                old_u32 = _read_vmem_row_u32(
                    rmw_vmem, seq_idx, r_sub8, interpret_mode=interpret_mode
                )
                q_first = kv_start // pack_factor
                q_last = cdiv(kv_len, pack_factor)

                @pl.loop(q_first, q_last)
                def _packed_row(q_idx):
                    tok_base = q_idx * pack_factor
                    pg = meta_ref[
                        off_pg + jnp.minimum(seq_pg_base + (tok_base // page_size), num_page_indices - 1)
                    ]
                    dst_row = pg * phys_page_size + ((tok_base % page_size) // pack_factor)
                    w_vmem_idx = w_cur + (q_idx - q_first)
                    if kv_pack_bd4:
                        k_lo = jnp.where(
                            (tok_base + 1 < kv_start) | ((tok_base < kv_start) & lane_lt_64),
                            jnp.uint32(0x0000FFFF),
                            jnp.uint32(0),
                        )
                        k_hi = jnp.where(
                            (tok_base + 3 < kv_start) | ((tok_base + 2 < kv_start) & lane_lt_64),
                            jnp.uint32(0xFFFF0000),
                            jnp.uint32(0),
                        )
                        keep_mask = k_lo | k_hi
                    else:
                        keep_mask = jnp.uint32(0x0000FFFF)
                    acc_base = jnp.where(
                        tok_base < kv_start, old_u32 & keep_mask, jnp.uint32(0)
                    )

                    def _add_tok(s_off, acc_in):
                        tok_s = tok_base + s_off
                        tok_ok = (tok_s >= kv_start) & (tok_s < kv_len)
                        safe_row = q_start + jnp.clip(tok_s - kv_start, 0, q_len - 1)
                        raw_s = _load_new_kv_1row_u16(
                            kv_new_ref, safe_row, interpret_mode=interpret_mode
                        )
                        if kv_pack_bd4:
                            ev_s = jnp.where(lane_lt_64, raw_s, jnp.uint32(0))
                            if s_off & 1:
                                val_s = jnp.where(
                                    lane_lt_64,
                                    jnp.uint32(0),
                                    _roll_lanes_fast(ev_s, 64, interpret_mode=interpret_mode),
                                )
                            else:
                                val_s = ev_s
                            sh_s = (val_s << jnp.uint32(16)) if (s_off & 2) else val_s
                        else:
                            sh_s = (raw_s << jnp.uint32(16)) if s_off else raw_s
                        return jnp.where(tok_ok, acc_in | sh_s, acc_in)

                    packed = acc_base
                    for s_off in range(pack_factor):
                        packed = _add_tok(s_off, packed)
                    _store_vmem_row_and_dma(
                        w_vmem, w_vmem_idx, cache_out_ref, dst_row, packed, out_sem,
                        interpret_mode=interpret_mode,
                    )

            n_packed = jnp.where(
                active,
                jnp.where(
                    q_len == 1,
                    jnp.int32(1),
                    cdiv(kv_len, pack_factor) - ((kv_len - q_len) // pack_factor),
                ),
                jnp.int32(0),
            )
            return w_cur + n_packed

        cnt_smem[1] = lax.fori_loop(0, n_seqs, _write_packed_body, jnp.int32(0))
        w_cnt = cnt_smem[1]

        @pl.when(w_cnt > 0)
        def _wait_out():
            src = w_vmem.at[pl.ds(0, w_cnt), pl.ds(0, 1)]
            pltpu.make_async_copy(src, src, out_sem.at[0]).wait()

    if is_packed_vmem:
        scratches = [
            pltpu.VMEM((align_to(max(max_num_seqs, 1), 8), 8, 1, 4, 128), kv_new.dtype),
            pltpu.VMEM((align_to(max(kv_new.shape[0], 1), 8), 8, 1, 4, 128), kv_new.dtype),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SMEM((2,), jnp.int32),
        ]
        k_fn = _kv_write_packed_vmem_kernel
        k_name = (
            f"StepC_write_kv_only_bd4-p_{phys_page_size * 4}"
            if kv_pack_bd4
            else f"StepC_write_kv_only_d2-p_{phys_page_size * 2}"
        )
    else:
        scratches = [
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SMEM((1,), jnp.int32),
        ]
        k_fn = _kv_write_small_vmem_kernel
        k_name = f"StepC_write_kv_only-p_{phys_page_size}"

    pallas_kwargs = {
        "grid_spec": pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            grid=(1,),
            scratch_shapes=scratches,
        ),
        "out_shape": out_shape,
        "input_output_aliases": {2: 0},
        "name": k_name,
    }
    if interpret_mode:
        pallas_kwargs["interpret"] = (
            pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
            if isinstance(interpret, bool)
            else interpret
        )
    else:
        pallas_kwargs["compiler_params"] = pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            disable_bounds_checks=True,
        )
    kernel = pl.pallas_call(k_fn, **pallas_kwargs)
    cache_in = (
        pltpu.with_memory_space_constraint(flat_cache, pltpu.HBM)
        if tpu_version >= 7
        else flat_cache
    )
    updated = kernel(meta_packed, kv_new, cache_in)
    return updated.reshape(kv_cache_fused.shape)


def _read_4d_8rows_u32(buf_4d, base8, *, interpret_mode: bool, n_rows: int = 8):
    """Read ``n_rows`` contiguous rows from a ``(N, 1, 4, 128)`` FP8 VMEM buffer as ``(n_rows, 128)`` uint32."""
    from jax import lax
    from jax.experimental import pallas as pl

    if interpret_mode:
        blk = buf_4d[pl.ds(base8, n_rows)].reshape(n_rows, 4, 128)
        u8 = lax.bitcast_convert_type(blk, jnp.uint8)
        return (
            u8[:, 0, :].astype(jnp.uint32)
            | (u8[:, 1, :].astype(jnp.uint32) << jnp.uint32(8))
            | (u8[:, 2, :].astype(jnp.uint32) << jnp.uint32(16))
            | (u8[:, 3, :].astype(jnp.uint32) << jnp.uint32(24))
        )
    u32_ref = buf_4d.bitcast(jnp.uint32).reshape(buf_4d.shape[0], 128)
    return u32_ref[pl.ds(pl.multiple_of(base8, 8), n_rows)]


def _store_4d_8rows_u32(buf_4d, base8, packed_u32, *, interpret_mode: bool, n_rows: int = 8):
    """Store ``(n_rows, 128)`` uint32 into contiguous rows of a ``(N, 1, 4, 128)`` FP8 VMEM buffer."""
    from jax import lax
    from jax.experimental import pallas as pl

    if interpret_mode:
        b0 = packed_u32.astype(jnp.uint8)
        b1 = (packed_u32 >> jnp.uint32(8)).astype(jnp.uint8)
        b2 = (packed_u32 >> jnp.uint32(16)).astype(jnp.uint8)
        b3 = (packed_u32 >> jnp.uint32(24)).astype(jnp.uint8)
        buf_4d[pl.ds(base8, n_rows)] = lax.bitcast_convert_type(
            jnp.stack([b0, b1, b2, b3], axis=1)[:, None, :, :],
            jnp.float8_e4m3fn,
        )
        return
    u32_ref = buf_4d.bitcast(jnp.uint32).reshape(buf_4d.shape[0], 128)
    u32_ref[pl.ds(pl.multiple_of(base8, 8), n_rows)] = packed_u32


def write_decode_kv_multi_layer_jax(
    kv_new_layers: jax.Array | tuple[jax.Array, ...] | list[jax.Array],
    kv_caches: jax.Array | tuple[jax.Array, ...] | list[jax.Array],
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    cu_kv_lens: jax.Array,
    distribution: jax.Array,
    *,
    layer_ids: jax.Array | None = None,
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
    assume_decode_q1: bool = False,
    interpret: bool | object = False,
) -> jax.Array | tuple[jax.Array, ...]:
    """Batched multi-layer Step (c) KV append for 6D bundles or <=48 5D layer buffers."""
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.attention.pallas.util import align_to, cdiv, get_tpu_version

    if kv_pack_bd4:
        kv_pack_dense2 = False
    is_packed = kv_pack_bd4 or kv_pack_dense2
    kv_in_is_seq = not isinstance(kv_new_layers, jax.Array)
    if kv_in_is_seq:
        kv_seq = tuple(kv_new_layers)
        if len(kv_seq) == 0 or kv_seq[0].ndim != 4:
            raise ValueError(
                f"Expected non-empty sequence of 4D kv_new (T, 1, 4, 128), got {len(kv_seq)} arrays"
            )
        ref_kv_shape, kv_dtype = kv_seq[0].shape, kv_seq[0].dtype
        for idx, k in enumerate(kv_seq):
            if k.shape != ref_kv_shape or k.dtype != kv_dtype:
                raise ValueError(
                    f"kv_new_layers[{idx}] shape/dtype {(k.shape, k.dtype)} != {(ref_kv_shape, kv_dtype)}"
                )
        n_wr_layers, t_tokens = len(kv_seq), ref_kv_shape[0]
        kv_tail_shape = ref_kv_shape[1:]
        kv_payload: jax.Array | tuple[jax.Array, ...] = kv_seq
    else:
        if kv_new_layers.ndim != 5:
            raise ValueError(
                f"Expected 5D kv_new_layers (L, T, 1, 4, 128), got {kv_new_layers.shape}"
            )
        n_wr_layers, t_tokens = kv_new_layers.shape[0], kv_new_layers.shape[1]
        kv_tail_shape = kv_new_layers.shape[2:]
        kv_dtype = kv_new_layers.dtype
        kv_payload = kv_new_layers

    is_bundle = layer_ids is not None
    if is_bundle:
        if not isinstance(kv_caches, jax.Array) or kv_caches.ndim != 6:
            raise ValueError(
                f"Expected single 6D kv_cache when layer_ids is provided, got {getattr(kv_caches, 'shape', type(kv_caches))}"
            )
        layer_ids_1d = layer_ids.reshape(-1).astype(jnp.int32)
        if layer_ids_1d.shape[0] != n_wr_layers:
            raise ValueError(
                f"layer_ids length {layer_ids_1d.shape[0]} != n_wr_layers {n_wr_layers}"
            )
        if kv_tail_shape != kv_caches.shape[3:]:
            raise ValueError(
                f"kv_new trailing shape {kv_tail_shape} != kv_cache trailing shape {kv_caches.shape[3:]}"
            )
        if kv_dtype != kv_caches.dtype:
            raise ValueError(
                f"kv_new dtype {kv_dtype} != kv_cache dtype {kv_caches.dtype}"
            )
        phys_page_size = kv_caches.shape[2]
        n_pool_layers = kv_caches.shape[1]
        cache_dtype = kv_caches.dtype
    else:
        caches_seq = (
            (kv_caches,) if isinstance(kv_caches, jax.Array) else tuple(kv_caches)
        )
        if len(caches_seq) != n_wr_layers or n_wr_layers == 0:
            raise ValueError(
                f"Expected {n_wr_layers} 5D kv_caches, got {len(caches_seq)}"
            )
        ref_shape = caches_seq[0].shape
        cache_dtype = caches_seq[0].dtype
        if len(ref_shape) != 5:
            raise ValueError(f"Expected 5D per-layer kv_cache, got {ref_shape}")
        for idx, c in enumerate(caches_seq):
            if c.shape != ref_shape or c.dtype != cache_dtype:
                raise ValueError(
                    f"kv_caches[{idx}] shape/dtype {(c.shape, c.dtype)} != {(ref_shape, cache_dtype)}"
                )
        if kv_tail_shape != ref_shape[2:]:
            raise ValueError(
                f"kv_new trailing shape {kv_tail_shape} != kv_cache trailing shape {ref_shape[2:]}"
            )
        if kv_dtype != cache_dtype:
            raise ValueError(
                f"kv_new dtype {kv_dtype} != kv_cache dtype {cache_dtype}"
            )
        phys_page_size = ref_shape[1]
        n_pool_layers = 1

    max_num_seqs = kv_lens.shape[0]
    num_page_indices = page_indices.shape[0]

    def _fallback_per_layer(kv_in, caches_in):
        if is_bundle:
            kv_arr = jnp.stack(kv_in, axis=0) if isinstance(kv_in, tuple) else kv_in
            n_blk = caches_in.shape[0]
            flat_2d = caches_in.reshape(
                (n_blk * n_pool_layers, phys_page_size, *caches_in.shape[3:])
            )

            def _loop_body(i, cur_flat):
                pg_i = page_indices * jnp.int32(n_pool_layers) + layer_ids_1d[i]
                return write_decode_kv_merged_jax(
                    kv_arr[i],
                    cur_flat,
                    kv_lens,
                    pg_i,
                    cu_q_lens,
                    cu_kv_lens,
                    distribution,
                    kv_pack_dense2=kv_pack_dense2,
                    kv_pack_bd4=kv_pack_bd4,
                    interpret=interpret,
                )

            return lax.fori_loop(0, n_wr_layers, _loop_body, flat_2d).reshape(
                caches_in.shape
            )

        out_list = []
        for i, c_i in enumerate(caches_in):
            out_list.append(
                write_decode_kv_merged_jax(
                    kv_in[i],
                    c_i,
                    kv_lens,
                    page_indices,
                    cu_q_lens,
                    cu_kv_lens,
                    distribution,
                    kv_pack_dense2=kv_pack_dense2,
                    kv_pack_bd4=kv_pack_bd4,
                    interpret=interpret,
                )
            )
        return tuple(out_list)

    if not is_bundle and n_wr_layers > 48:
        out_chunks: list[jax.Array] = []
        for lo in range(0, n_wr_layers, 48):
            hi = min(lo + 48, n_wr_layers)
            res = write_decode_kv_multi_layer_jax(
                kv_payload[lo:hi],
                caches_seq[lo:hi],
                kv_lens,
                page_indices,
                cu_q_lens,
                cu_kv_lens,
                distribution,
                layer_ids=None,
                kv_pack_dense2=kv_pack_dense2,
                kv_pack_bd4=kv_pack_bd4,
                assume_decode_q1=assume_decode_q1,
                interpret=interpret,
            )
            out_chunks.extend(res)
        return tuple(out_chunks)

    if n_wr_layers <= 1 or _packed_kv_write_fallback_eligible(
        t_tokens,
        max_num_seqs,
        kv_tail_shape,
        kv_dtype,
        kv_pack_dense2=kv_pack_dense2,
        kv_pack_bd4=kv_pack_bd4,
    ):
        return _fallback_per_layer(
            kv_payload, kv_caches if is_bundle else caches_seq
        )

    pack_factor = 4 if kv_pack_bd4 else (2 if kv_pack_dense2 else 1)
    pack_mask = pack_factor - 1
    page_size = phys_page_size * pack_factor
    use_vec8_4d = is_packed
    layer_chunk = min(n_wr_layers, 48) if is_bundle else n_wr_layers
    t_pad = align_to(max(t_tokens, 1), 8)
    seq_pad = align_to(max(max_num_seqs, 1), 8)

    off_pg = max_num_seqs
    off_cq = off_pg + num_page_indices
    off_ckv = off_cq + (max_num_seqs + 1)
    off_dist = off_ckv + (max_num_seqs + 1)
    off_lids = off_dist + distribution.shape[0]
    meta_parts = [
        kv_lens.reshape(-1),
        page_indices.reshape(-1),
        cu_q_lens.reshape(-1),
        cu_kv_lens.reshape(-1),
        distribution.reshape(-1),
    ]
    if is_bundle:
        meta_parts.append(layer_ids_1d)
    meta_packed = jnp.concatenate(meta_parts, axis=0).astype(jnp.int32)

    interpret_mode = interpret is not False
    tpu_version = 0 if interpret_mode else get_tpu_version()

    def _run_multi_fast(kv_in, caches_in):
        direct_seq_hbm = (
            isinstance(kv_in, tuple)
            and ((t_tokens % 8) == 0)
            and ((not is_bundle) or (n_wr_layers <= layer_chunk))
        )
        if direct_seq_hbm:
            kv_args = kv_in
        else:
            kv_arr = jnp.stack(kv_in, axis=0) if isinstance(kv_in, tuple) else kv_in
            kv_args = (kv_arr.reshape((n_wr_layers * t_tokens, *kv_tail_shape)),)
        n_kv_in = len(kv_args)
        if is_bundle:
            flat_caches = (
                caches_in.reshape(
                    (
                        caches_in.shape[0] * n_pool_layers * phys_page_size,
                        *caches_in.shape[3:],
                    )
                ),
            )
        else:
            flat_caches = tuple(
                c.reshape((c.shape[0] * phys_page_size, *c.shape[2:])) for c in caches_in
            )
        n_bufs = len(flat_caches)

        vb_packed = (
            64
            if (use_vec8_4d and t_tokens >= 64 and (t_tokens % 64) == 0 and seq_pad >= 64)
            else (
                32
                if (use_vec8_4d and t_tokens >= 32 and (t_tokens % 32) == 0 and seq_pad >= 32)
                else 8
            )
        )
        # Wave-30 (w46): 5D seq-block ping-pong (blk_r=16, rmw_sem[0/1]) for large layer pools
        # (n_wr_layers>=24, B>=128) eliminates 4-wave barriers & mask reloads (-13.9%..-14.3%
        # on BD4 m_29 B=256, -14.0%/-9.4% on D2 m_29 B=256, -3.5%..-4.9% on B=128, 0-ULP);
        # smaller pools (m_16/m_17) and B<=64 stay on w44's 2-wave pw=8 pipeline.
        seqblk_r = 16
        use_seqblk_5d = bool(
            use_vec8_4d
            and (not is_bundle)
            and (n_wr_layers >= 24)
            and (t_tokens >= 128)
            and (max_num_seqs >= 128)
            and ((t_tokens % seqblk_r) == 0)
        )

        def _multi_kernel(*refs):
            meta_ref = refs[0]
            kv_in_refs = refs[1 : 1 + n_kv_in]
            cache_in_refs = refs[1 + n_kv_in : 1 + n_kv_in + n_bufs]
            cache_out_refs = refs[1 + n_kv_in + n_bufs : 1 + n_kv_in + 2 * n_bufs]
            scratch_refs = refs[1 + n_kv_in + 2 * n_bufs :]
            if use_vec8_4d:
                sc_it = iter(scratch_refs)
                kv_chunk_vmem = next(sc_it)
                rmw_vmem = next(sc_it)
                w_vmem = next(sc_it)
                w_sc_5d = next(sc_it)
                km_vmem = next(sc_it)
                hf_vmem = next(sc_it)
                of_vmem = next(sc_it) if kv_pack_bd4 else None
                kv_in_sem = next(sc_it)
                rmw_sem = next(sc_it)
                out_sem = next(sc_it)
                dst_smem = next(sc_it)
                rmw_seq_smem = next(sc_it)
                rmw_dst_smem = next(sc_it)
                blk_r_end_smem = next(sc_it) if use_seqblk_5d else None
                act_q_smem = None
            elif is_bundle:
                (
                    kv_chunk_vmem,
                    kv_in_sem,
                    out_sem,
                    dst_smem,
                    act_q_smem,
                ) = scratch_refs
                w_sc_5d = km_vmem = hf_vmem = of_vmem = None
                rmw_seq_smem = rmw_dst_smem = None
                del cache_in_refs
            else:
                kv_chunk_vmem, kv_in_sem, out_sem = scratch_refs
                w_sc_5d = km_vmem = hf_vmem = of_vmem = None
                dst_smem = act_q_smem = rmw_seq_smem = rmw_dst_smem = None
                del cache_in_refs

            # Wave-28 (w44): pre-start chunk-0 kv_in DMA before metadata prep (_prep_*_seq /
            # _prep_vec_masks) so kv_new HBM->VMEM load overlaps with SMEM/mask setup for free.
            pre_l_cnt = min(layer_chunk, n_wr_layers) if is_bundle else n_wr_layers
            if direct_seq_hbm:
                for li in range(n_wr_layers):
                    pltpu.make_async_copy(
                        src_ref=kv_in_refs[li],
                        dst_ref=kv_chunk_vmem.at[pl.ds(li * t_pad, t_tokens)],
                        sem=kv_in_sem.at[0],
                    ).start()
            else:
                pltpu.make_async_copy(
                    src_ref=kv_in_refs[0].at[pl.ds(0, pre_l_cnt * t_tokens)],
                    dst_ref=kv_chunk_vmem.at[pl.ds(0, pre_l_cnt * t_tokens)],
                    sem=kv_in_sem.at[0],
                ).start()

            n_seqs = jnp.clip(meta_ref[off_dist + 2], 0, max_num_seqs)
            lane_lt_64_8 = (
                lax.broadcasted_iota(jnp.int32, (8, 128), 1) < 64
                if (kv_pack_bd4 and use_vec8_4d)
                else None
            )
            lane_lt_64_sb = (
                lax.broadcasted_iota(jnp.int32, (seqblk_r, 128), 1) < 64
                if (kv_pack_bd4 and use_seqblk_5d)
                else None
            )
            lane_lt_64_vb = (
                (
                    lane_lt_64_8
                    if vb_packed == 8
                    else (lax.broadcasted_iota(jnp.int32, (vb_packed, 128), 1) < 64)
                )
                if (kv_pack_bd4 and use_vec8_4d)
                else None
            )
            lane_lt_64 = (
                lax.broadcasted_iota(jnp.int32, (1, 128), 1) < 64
                if kv_pack_bd4
                else None
            )
            r_sub8 = (
                lax.broadcasted_iota(jnp.int32, (8, 128), 0) if is_packed else None
            )

            def _seq_meta(seq_idx):
                q_start = meta_ref[off_cq + seq_idx]
                q_len = meta_ref[off_cq + seq_idx + 1] - q_start
                kv_len = meta_ref[seq_idx]
                active = (q_len > 0) & (kv_len >= q_len)
                pos = kv_len - 1
                seq_pg_base = cdiv(meta_ref[off_ckv + seq_idx], page_size)
                pg = meta_ref[
                    off_pg
                    + jnp.minimum(
                        seq_pg_base + (pos // page_size), num_page_indices - 1
                    )
                ]
                row_in_pg = (pos % page_size) // pack_factor
                return q_start, q_len, active, pos, pg, row_in_pg

            def _dst_base_for(pg, row_in_pg):
                if is_bundle:
                    return pg * (n_pool_layers * phys_page_size) + row_in_pg
                return pg * phys_page_size + row_in_pg

            # Wave-31 (w47): single-wave inline RMW for BD4 m_16/m_17 B>=256 (-1.20/-1.34 us on
            # m_16, -0.25/-0.91 us on m_17, 0-ULP; D2 and B<256 keep pw=8).
            pipe_w_5d = (
                n_wr_layers
                if (kv_pack_bd4 and t_tokens >= 256 and 16 <= n_wr_layers <= 17)
                else 8
            )
            w0_5d = min(pipe_w_5d, n_wr_layers) if (use_vec8_4d and not is_bundle) else 0
            if use_vec8_4d:
                pre_r0_lim = (
                    jnp.where(n_seqs >= seqblk_r, jnp.int32(seqblk_r), jnp.int32(8))
                    if use_seqblk_5d
                    else jnp.int32(0)
                )

                def _prep_packed_seq(seq_idx, acc):
                    r_cnt, all_iota = acc
                    q_start, q_len, active, pos, pg, row_in_pg = _seq_meta(seq_idx)
                    dst_b = _dst_base_for(pg, row_in_pg)
                    dst_smem[seq_idx] = dst_b
                    need_rmw = active & (q_len == 1) & ((pos & pack_mask) != 0)

                    @pl.when(need_rmw)
                    def _rec_rmw():
                        rmw_seq_smem[r_cnt] = seq_idx
                        rmw_dst_smem[r_cnt] = dst_b
                        if use_seqblk_5d:
                            # Wave-30/34 (w46/w50): issue Block-0 (0..16, or 0..8 when n_seqs<16)
                            # RMW reads inline at t~0.
                            @pl.when(seq_idx < pre_r0_lim)
                            def _start_b0_sb():
                                for li in range(n_wr_layers):
                                    pltpu.make_async_copy(
                                        src_ref=cache_in_refs[li].at[pl.ds(dst_b, 1)],
                                        dst_ref=rmw_vmem.at[
                                            pl.ds(li * seq_pad + seq_idx, 1)
                                        ],
                                        sem=rmw_sem.at[0],
                                    ).start()
                        elif not is_bundle:
                            # Wave-28 (w44): issue 5D Wave-0 RMW reads inline at t~0 so
                            # _prep_packed_seq & _prep_vec_masks hide behind Wave-0 DMAs.
                            for li in range(w0_5d):
                                pltpu.make_async_copy(
                                    src_ref=cache_in_refs[li].at[pl.ds(dst_b, 1)],
                                    dst_ref=rmw_vmem.at[
                                        pl.ds(li * seq_pad + seq_idx, 1)
                                    ],
                                    sem=rmw_sem.at[0],
                                ).start()

                    r_next = r_cnt + jnp.where(need_rmw, jnp.int32(1), jnp.int32(0))
                    if use_seqblk_5d:
                        @pl.when(((seq_idx + 1) % 8) == 0)
                        def _rec_blk_end():
                            blk_r_end_smem[seq_idx // 8] = r_next

                    return (
                        r_next,
                        all_iota & active & (q_len == 1) & (q_start == seq_idx),
                    )

                r_per_layer, is_iota = lax.fori_loop(
                    0, n_seqs, _prep_packed_seq, (jnp.int32(0), jnp.bool_(True))
                )
                n_blk8 = n_seqs // 8
                n_blk8_ceil = (n_seqs + 7) // 8
                n_sblk = (n_seqs // seqblk_r) if use_seqblk_5d else jnp.int32(0)
                has_rem8_sb = (
                    (n_blk8 > (n_sblk * 2)) if use_seqblk_5d else jnp.bool_(False)
                )
                n_vblk_sb = (
                    (n_sblk + jnp.where(has_rem8_sb, jnp.int32(1), jnp.int32(0)))
                    if use_seqblk_5d
                    else jnp.int32(0)
                )
                n_vec = n_blk8 * 8
                n_tail = n_seqs - n_vec
                w_stride = n_blk8_ceil * 8
                n_vb = n_seqs // vb_packed
                v_end = n_vb * vb_packed
                n_rem8 = (n_vec - v_end) // 8
                use_fast_vec = is_iota & ((t_tokens % 8) == 0) & (n_seqs <= t_tokens)

                @pl.when(use_fast_vec & (n_blk8_ceil > 0))
                def _prep_vec_masks():
                    @pl.loop(0, n_blk8_ceil)
                    def _mk_blk8(bi):
                        bs = bi * 8
                        sl_b = jnp.zeros((8, 128), jnp.int32)
                        for k in range(8):
                            sl_k = (
                                meta_ref[jnp.minimum(bs + k, max_num_seqs - 1)] - 1
                            ) & pack_mask
                            sl_b = jnp.where(r_sub8 == k, sl_k, sl_b)
                        if kv_pack_bd4:
                            k_lo = jnp.where(
                                (sl_b >= 2) | ((sl_b == 1) & lane_lt_64_8),
                                jnp.uint32(0x0000FFFF),
                                jnp.uint32(0),
                            )
                            k_hi = jnp.where(
                                (sl_b == 3) & lane_lt_64_8,
                                jnp.uint32(0xFFFF0000),
                                jnp.uint32(0),
                            )
                            km_8 = k_lo | k_hi
                            hf_8 = jnp.where((sl_b & 2) != 0, jnp.uint32(1), jnp.uint32(0))
                            of_8 = jnp.where((sl_b & 1) != 0, jnp.uint32(1), jnp.uint32(0))
                            _store_4d_8rows_u32(
                                of_vmem, bs, of_8, interpret_mode=interpret_mode
                            )
                        else:
                            km_8 = jnp.where(
                                (sl_b & 1) != 0, jnp.uint32(0x0000FFFF), jnp.uint32(0)
                            )
                            hf_8 = jnp.where((sl_b & 1) != 0, jnp.uint32(1), jnp.uint32(0))
                        _store_4d_8rows_u32(
                            km_vmem, bs, km_8, interpret_mode=interpret_mode
                        )
                        _store_4d_8rows_u32(
                            hf_vmem, bs, hf_8, interpret_mode=interpret_mode
                        )

                n_act = jnp.int32(0)
            elif is_bundle:

                def _prep_unpacked_seq(seq_idx, a_cnt):
                    q_start, q_len, active, _pos, pg, row_in_pg = _seq_meta(seq_idx)
                    is_act = active & (q_len == 1)

                    @pl.when(is_act)
                    def _rec_act():
                        act_q_smem[a_cnt] = q_start
                        dst_smem[a_cnt] = _dst_base_for(pg, row_in_pg)

                    return a_cnt + jnp.where(is_act, jnp.int32(1), jnp.int32(0))

                n_act = lax.fori_loop(0, n_seqs, _prep_unpacked_seq, jnp.int32(0))
                r_per_layer = jnp.int32(0)
                is_iota = jnp.bool_(False)
                n_blk8 = n_vec = n_vb = v_end = n_rem8 = jnp.int32(0)
                use_fast_vec = jnp.bool_(False)
            else:
                # Wave-28 (w44): 5D 512B skips serial prep and computes _seq_meta inline inside
                # the seq-outer / layer-inner DMA loop so metadata hides behind in-flight DMAs.
                n_act = jnp.int32(0)
                r_per_layer = jnp.int32(0)
                is_iota = jnp.bool_(False)
                n_blk8 = n_vec = n_vb = v_end = n_rem8 = jnp.int32(0)
                use_fast_vec = jnp.bool_(False)

            kv_stride = t_pad if direct_seq_hbm else t_tokens

            def _emit_chunk(ch_idx):
                l_lo = ch_idx * layer_chunk
                l_cnt = (
                    jnp.minimum(layer_chunk, n_wr_layers - l_lo)
                    if is_bundle
                    else n_wr_layers
                )
                if not direct_seq_hbm:
                    @pl.when(ch_idx > 0)
                    def _start_next_kvin():
                        pltpu.make_async_copy(
                            src_ref=kv_in_refs[0].at[
                                pl.ds(l_lo * t_tokens, l_cnt * t_tokens)
                            ],
                            dst_ref=kv_chunk_vmem.at[pl.ds(0, l_cnt * t_tokens)],
                            sem=kv_in_sem.at[0],
                        ).start()

                def _issue_rmw_range(li_lo, li_cnt, sem_slot: int):
                    r16 = r_per_layer // 16
                    r16_end = r16 * 16

                    @pl.when(r_per_layer > 0)
                    def _do_rmw_rng():
                        if is_bundle:
                            @pl.loop(li_lo, li_lo + li_cnt)
                            def _r_li(li):
                                lid_off = meta_ref[off_lids + l_lo + li] * phys_page_size
                                r_lbase = li * seq_pad

                                @pl.loop(0, r16)
                                def _r_i16(bi):
                                    bs = bi * 16
                                    for k in range(16):
                                        pltpu.make_async_copy(
                                            src_ref=cache_in_refs[0].at[
                                                pl.ds(rmw_dst_smem[bs + k] + lid_off, 1)
                                            ],
                                            dst_ref=rmw_vmem.at[
                                                pl.ds(r_lbase + rmw_seq_smem[bs + k], 1)
                                            ],
                                            sem=rmw_sem.at[sem_slot],
                                        ).start()

                                @pl.loop(r16_end, r_per_layer)
                                def _r_it(ri):
                                    pltpu.make_async_copy(
                                        src_ref=cache_in_refs[0].at[
                                            pl.ds(rmw_dst_smem[ri] + lid_off, 1)
                                        ],
                                        dst_ref=rmw_vmem.at[
                                            pl.ds(r_lbase + rmw_seq_smem[ri], 1)
                                        ],
                                        sem=rmw_sem.at[sem_slot],
                                    ).start()

                        else:
                            @pl.loop(0, r_per_layer)
                            def _r_ri_5d(ri):
                                rd = rmw_dst_smem[ri]
                                rs = rmw_seq_smem[ri]
                                for li in range(li_lo, li_lo + li_cnt):
                                    pltpu.make_async_copy(
                                        src_ref=cache_in_refs[li].at[pl.ds(rd, 1)],
                                        dst_ref=rmw_vmem.at[
                                            pl.ds(li * seq_pad + rs, 1)
                                        ],
                                        sem=rmw_sem.at[sem_slot],
                                    ).start()

                pipe_w = 4 if is_bundle else pipe_w_5d
                do_wave_pipe = (
                    (use_fast_vec & (n_seqs > 0))
                    if use_vec8_4d
                    else jnp.bool_(False)
                )
                if use_vec8_4d and is_bundle:
                    @pl.when(do_wave_pipe)
                    def _start_rmw_w0():
                        _issue_rmw_range(
                            jnp.int32(0), jnp.minimum(jnp.int32(pipe_w), l_cnt), 0
                        )

                    @pl.when(~do_wave_pipe)
                    def _start_rmw_all():
                        _issue_rmw_range(jnp.int32(0), l_cnt, 0)

                elif use_seqblk_5d:
                    # Block-0 (0..pre_r0_lim) RMW reads were already started inline in _prep_packed_seq.
                    @pl.when(~do_wave_pipe)
                    def _start_rmw_5d_sb_rem():
                        r0_done = jnp.where(
                            n_seqs >= seqblk_r,
                            blk_r_end_smem[1],
                            jnp.where(n_seqs >= 8, blk_r_end_smem[0], r_per_layer),
                        )

                        @pl.loop(r0_done, r_per_layer)
                        def _r_sb_rem(ri):
                            rd = rmw_dst_smem[ri]
                            rs = rmw_seq_smem[ri]
                            for li in range(n_wr_layers):
                                pltpu.make_async_copy(
                                    src_ref=cache_in_refs[li].at[pl.ds(rd, 1)],
                                    dst_ref=rmw_vmem.at[
                                        pl.ds(li * seq_pad + rs, 1)
                                    ],
                                    sem=rmw_sem.at[0],
                                ).start()

                elif use_vec8_4d:
                    # Wave-0 (0..w0_5d) was already started inline during _prep_packed_seq.
                    if w0_5d < n_wr_layers:
                        @pl.when(~do_wave_pipe)
                        def _start_rmw_5d_rem():
                            _issue_rmw_range(w0_5d, n_wr_layers - w0_5d, 0)

                pltpu.make_async_copy(
                    kv_chunk_vmem.at[pl.ds(0, l_cnt * t_tokens)],
                    kv_chunk_vmem.at[pl.ds(0, l_cnt * t_tokens)],
                    kv_in_sem.at[0],
                ).wait()

                if use_vec8_4d:
                    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
                        _load_new_kv_1row_u16,
                        _roll_lanes_fast,
                    )

                    r_tot = r_per_layer * l_cnt

                    @pl.when((~do_wave_pipe) & (r_tot > 0))
                    def _wait_rmw():
                        w_ref = rmw_vmem.at[pl.ds(0, r_tot)]
                        pltpu.make_async_copy(w_ref, w_ref, rmw_sem.at[0]).wait()

                    def _pack_vec_blk(
                        li, dst_out_ref, lid_off, bs, n_r: int, l_lt64, n_dma=None
                    ):
                        raw = _read_4d_8rows_u32(
                            kv_chunk_vmem,
                            li * t_pad + bs,
                            interpret_mode=interpret_mode,
                            n_rows=n_r,
                        ) & jnp.uint32(0xFFFF)
                        old = _read_4d_8rows_u32(
                            rmw_vmem,
                            li * seq_pad + bs,
                            interpret_mode=interpret_mode,
                            n_rows=n_r,
                        )
                        km = _read_4d_8rows_u32(
                            km_vmem, bs, interpret_mode=interpret_mode, n_rows=n_r
                        )
                        hf = (
                            _read_4d_8rows_u32(
                                hf_vmem, bs, interpret_mode=interpret_mode, n_rows=n_r
                            )
                            != jnp.uint32(0)
                        )
                        if kv_pack_bd4:
                            of = (
                                _read_4d_8rows_u32(
                                    of_vmem,
                                    bs,
                                    interpret_mode=interpret_mode,
                                    n_rows=n_r,
                                )
                                != jnp.uint32(0)
                            )
                            ev = jnp.where(l_lt64, raw, jnp.uint32(0))
                            od = jnp.where(
                                l_lt64,
                                jnp.uint32(0),
                                _roll_lanes_fast(
                                    ev, 64, interpret_mode=interpret_mode
                                ),
                            )
                            nv = jnp.where(of, od, ev)
                            sh = jnp.where(hf, nv << jnp.uint32(16), nv)
                        else:
                            sh = jnp.where(hf, raw << jnp.uint32(16), raw)
                        w_lbase = li * w_stride + bs
                        _store_4d_8rows_u32(
                            w_vmem,
                            w_lbase,
                            (old & km) | sh,
                            interpret_mode=interpret_mode,
                            n_rows=n_r,
                        )
                        if n_dma is None:
                            for k in range(n_r):
                                pltpu.make_async_copy(
                                    src_ref=w_vmem.at[pl.ds(w_lbase + k, 1)],
                                    dst_ref=dst_out_ref.at[
                                        pl.ds(dst_smem[bs + k] + lid_off, 1)
                                    ],
                                    sem=out_sem.at[0],
                                ).start()
                        else:
                            @pl.loop(0, n_dma)
                            def _dma_vb_t(k):
                                pltpu.make_async_copy(
                                    src_ref=w_vmem.at[pl.ds(w_lbase + k, 1)],
                                    dst_ref=dst_out_ref.at[
                                        pl.ds(dst_smem[bs + k] + lid_off, 1)
                                    ],
                                    sem=out_sem.at[0],
                                ).start()

                    def _emit_vec_layer(li, dst_out_ref, lid_off):
                        @pl.loop(0, n_vb)
                        def _bi_vb(bi):
                            _pack_vec_blk(
                                li,
                                dst_out_ref,
                                lid_off,
                                bi * vb_packed,
                                vb_packed,
                                lane_lt_64_vb,
                            )

                        if vb_packed > 8:
                            @pl.loop(0, n_rem8)
                            def _bi_r8(ri):
                                _pack_vec_blk(
                                    li,
                                    dst_out_ref,
                                    lid_off,
                                    v_end + ri * 8,
                                    8,
                                    lane_lt_64_8,
                                )

                        @pl.when(n_tail > 0)
                        def _bi_t8():
                            _pack_vec_blk(
                                li,
                                dst_out_ref,
                                lid_off,
                                n_vec,
                                8,
                                lane_lt_64_8,
                                n_dma=n_tail,
                            )

                    def _wr_seq_scalar(s_idx, _unused):
                        qs, ql, act, pos, pg, rip = _seq_meta(s_idx)

                        @pl.when(act & (ql == 1))
                        def _pack_tail():
                            slot = pos & pack_mask

                            def _one_sc(li, dst_out_ref, dst_row):
                                raw_u16 = _load_new_kv_1row_u16(
                                    kv_chunk_vmem,
                                    li * kv_stride + qs,
                                    interpret_mode=interpret_mode,
                                )
                                u16_ev = (
                                    jnp.where(lane_lt_64, raw_u16, jnp.uint32(0))
                                    if kv_pack_bd4
                                    else raw_u16
                                )

                                @pl.when(slot == 0)
                                def _s0_sc():
                                    _store_vmem_row_and_dma(
                                        w_sc_5d,
                                        li,
                                        dst_out_ref,
                                        dst_row,
                                        u16_ev,
                                        out_sem,
                                        interpret_mode=interpret_mode,
                                    )

                                @pl.when(slot != 0)
                                def _srmw_sc():
                                    blk_u32 = _read_4d_8rows_u32(
                                        rmw_vmem,
                                        li * seq_pad + (s_idx // 8) * 8,
                                        interpret_mode=interpret_mode,
                                    )
                                    old_u32 = jnp.sum(
                                        jnp.where(
                                            r_sub8 == (s_idx & 7),
                                            blk_u32.astype(jnp.int32),
                                            jnp.int32(0),
                                        ),
                                        axis=0,
                                        keepdims=True,
                                    ).astype(jnp.uint32)
                                    pk = _pack_kv_slot_rmw_u32(
                                        old_u32,
                                        u16_ev,
                                        slot,
                                        lane_lt_64,
                                        kv_pack_bd4=kv_pack_bd4,
                                        interpret_mode=interpret_mode,
                                    )
                                    _store_vmem_row_and_dma(
                                        w_sc_5d,
                                        li,
                                        dst_out_ref,
                                        dst_row,
                                        pk,
                                        out_sem,
                                        interpret_mode=interpret_mode,
                                    )

                            if is_bundle:
                                @pl.loop(0, l_cnt)
                                def _li_sc(li):
                                    lid = meta_ref[off_lids + l_lo + li]
                                    _one_sc(
                                        li,
                                        cache_out_refs[0],
                                        (pg * n_pool_layers + lid) * phys_page_size + rip,
                                    )

                            else:
                                dst_row = pg * phys_page_size + rip
                                for li in range(n_wr_layers):
                                    _one_sc(li, cache_out_refs[li], dst_row)

                            wref = w_sc_5d.at[pl.ds(0, l_cnt), pl.ds(0, 1)]
                            pltpu.make_async_copy(wref, wref, out_sem.at[0]).wait()

                        return jnp.int32(0)

                    @pl.when(do_wave_pipe)
                    def _fast_path():
                        if is_bundle:
                            # Wave-28 (w44): 2-wave ping-pong RMW read/write pipeline (pw=4 layers,
                            # static rmw_sem[0/1]) overlaps Wave w+1 HBM reads with Wave w VPU
                            # packing & HBM writes (-21.5%..-25.0% BD4, -25.2%..-29.8% D2, 0.0).
                            n_pairs = (l_cnt + jnp.int32(2 * pipe_w - 1)) // jnp.int32(2 * pipe_w)

                            @pl.loop(0, n_pairs)
                            def _wpi(pi):
                                lo0 = pi * jnp.int32(2 * pipe_w)
                                cnt0 = jnp.minimum(jnp.int32(pipe_w), l_cnt - lo0)
                                lo1 = lo0 + jnp.int32(pipe_w)
                                has1 = lo1 < l_cnt

                                @pl.when(has1)
                                def _st1():
                                    _issue_rmw_range(
                                        lo1, jnp.minimum(jnp.int32(pipe_w), l_cnt - lo1), 1
                                    )

                                @pl.when((r_per_layer * cnt0) > 0)
                                def _wt0():
                                    wr = rmw_vmem.at[pl.ds(0, r_per_layer * cnt0)]
                                    pltpu.make_async_copy(wr, wr, rmw_sem.at[0]).wait()

                                @pl.loop(lo0, lo0 + cnt0)
                                def _li0(li):
                                    lid_off = meta_ref[off_lids + l_lo + li] * phys_page_size
                                    _emit_vec_layer(li, cache_out_refs[0], lid_off)

                                @pl.when(has1)
                                def _do1():
                                    cnt1 = jnp.minimum(jnp.int32(pipe_w), l_cnt - lo1)
                                    lo2 = lo1 + jnp.int32(pipe_w)

                                    @pl.when(lo2 < l_cnt)
                                    def _st2():
                                        _issue_rmw_range(
                                            lo2, jnp.minimum(jnp.int32(pipe_w), l_cnt - lo2), 0
                                        )

                                    @pl.when((r_per_layer * cnt1) > 0)
                                    def _wt1():
                                        wr = rmw_vmem.at[pl.ds(0, r_per_layer * cnt1)]
                                        pltpu.make_async_copy(wr, wr, rmw_sem.at[1]).wait()

                                    @pl.loop(lo1, lo1 + cnt1)
                                    def _li1(li):
                                        lid_off = meta_ref[off_lids + l_lo + li] * phys_page_size
                                        _emit_vec_layer(li, cache_out_refs[0], lid_off)

                        elif use_seqblk_5d:
                            # Wave-30/34 (w46/w50): 5D seq-block ping-pong (blk_r=16 + vectorized
                            # 8-row half-block & 1..7 partial-tail with overlapped RMW prefetch,
                            # rmw_sem[0/1]) for n_wr_layers>=24 & B>=128: keeps full-batch
                            # -13.9%..-15.0% win while eliminating +23% (n_seqs % 16 != 0) drops.
                            def _start_sb_rmw(r_lo, r_hi, sn: int):
                                @pl.loop(r_lo, r_hi)
                                def _r_n_sb(ri):
                                    rd = rmw_dst_smem[ri]
                                    rs = rmw_seq_smem[ri]
                                    for li in range(n_wr_layers):
                                        pltpu.make_async_copy(
                                            src_ref=cache_in_refs[li].at[pl.ds(rd, 1)],
                                            dst_ref=rmw_vmem.at[
                                                pl.ds(li * seq_pad + rs, 1)
                                            ],
                                            sem=rmw_sem.at[sn],
                                        ).start()

                            def _emit_sb_pack_dma(bs, n_rows: int, l_lt64, n_dma=None):
                                km = _read_4d_8rows_u32(
                                    km_vmem, bs, interpret_mode=interpret_mode, n_rows=n_rows
                                )
                                hf = (
                                    _read_4d_8rows_u32(
                                        hf_vmem,
                                        bs,
                                        interpret_mode=interpret_mode,
                                        n_rows=n_rows,
                                    )
                                    != jnp.uint32(0)
                                )
                                of = (
                                    (
                                        _read_4d_8rows_u32(
                                            of_vmem,
                                            bs,
                                            interpret_mode=interpret_mode,
                                            n_rows=n_rows,
                                        )
                                        != jnp.uint32(0)
                                    )
                                    if kv_pack_bd4
                                    else None
                                )
                                dst_b = (
                                    [dst_smem[bs + k] for k in range(n_rows)]
                                    if n_dma is None
                                    else None
                                )
                                for li in range(n_wr_layers):
                                    raw = _read_4d_8rows_u32(
                                        kv_chunk_vmem,
                                        li * kv_stride + bs,
                                        interpret_mode=interpret_mode,
                                        n_rows=n_rows,
                                    ) & jnp.uint32(0xFFFF)
                                    old = _read_4d_8rows_u32(
                                        rmw_vmem,
                                        li * seq_pad + bs,
                                        interpret_mode=interpret_mode,
                                        n_rows=n_rows,
                                    )
                                    if kv_pack_bd4:
                                        ev = jnp.where(l_lt64, raw, jnp.uint32(0))
                                        od = _roll_lanes_fast(
                                            ev, 64, interpret_mode=interpret_mode
                                        )
                                        nv = jnp.where(of, od, ev)
                                        sh = jnp.where(hf, nv << jnp.uint32(16), nv)
                                    else:
                                        sh = jnp.where(
                                            hf, raw << jnp.uint32(16), raw
                                        )
                                    wb = li * w_stride + bs
                                    _store_4d_8rows_u32(
                                        w_vmem,
                                        wb,
                                        (old & km) | sh,
                                        interpret_mode=interpret_mode,
                                        n_rows=n_rows,
                                    )
                                    if n_dma is None:
                                        for k in range(n_rows):
                                            pltpu.make_async_copy(
                                                src_ref=w_vmem.at[pl.ds(wb + k, 1)],
                                                dst_ref=cache_out_refs[li].at[
                                                    pl.ds(dst_b[k], 1)
                                                ],
                                                sem=out_sem.at[0],
                                            ).start()
                                    else:
                                        @pl.loop(0, n_dma)
                                        def _dma_sb_t(k):
                                            pltpu.make_async_copy(
                                                src_ref=w_vmem.at[pl.ds(wb + k, 1)],
                                                dst_ref=cache_out_refs[li].at[
                                                    pl.ds(dst_smem[bs + k], 1)
                                                ],
                                                sem=out_sem.at[0],
                                            ).start()

                            def _do_sb_5d(bi, sc: int, sn: int):
                                bs = bi * seqblk_r
                                r0 = jnp.where(
                                    bi > 0,
                                    blk_r_end_smem[jnp.maximum(2 * bi - 1, 0)],
                                    jnp.int32(0),
                                )
                                r1 = blk_r_end_smem[2 * bi + 1]
                                rc = r1 - r0
                                nr1 = jnp.where(
                                    (bi + 1) < n_vblk_sb,
                                    blk_r_end_smem[
                                        jnp.minimum(2 * bi + 3, jnp.maximum(n_blk8 - 1, 0))
                                    ],
                                    r_per_layer,
                                )
                                _start_sb_rmw(r1, nr1, sn)

                                @pl.when(rc > 0)
                                def _wt_sb():
                                    wr = rmw_vmem.at[pl.ds(0, rc * n_wr_layers)]
                                    pltpu.make_async_copy(wr, wr, rmw_sem.at[sc]).wait()

                                _emit_sb_pack_dma(bs, seqblk_r, lane_lt_64_sb)

                            @pl.loop(0, (n_sblk + 1) // 2)
                            def _pair_sb_5d(pi):
                                b0 = pi * 2
                                _do_sb_5d(b0, 0, 1)

                                @pl.when(b0 + 1 < n_sblk)
                                def _b1_sb():
                                    _do_sb_5d(b0 + 1, 1, 0)

                            @pl.when(has_rem8_sb)
                            def _do_rem8_sb_5d():
                                r0 = jnp.where(
                                    n_sblk > 0,
                                    blk_r_end_smem[jnp.maximum(2 * n_sblk - 1, 0)],
                                    jnp.int32(0),
                                )
                                r1 = blk_r_end_smem[jnp.maximum(n_blk8 - 1, 0)]
                                rc = r1 - r0

                                @pl.when((n_sblk & 1) == 0)
                                def _r8_s0():
                                    _start_sb_rmw(r1, r_per_layer, 1)

                                    @pl.when(rc > 0)
                                    def _w0():
                                        wr = rmw_vmem.at[pl.ds(0, rc * n_wr_layers)]
                                        pltpu.make_async_copy(wr, wr, rmw_sem.at[0]).wait()

                                @pl.when((n_sblk & 1) != 0)
                                def _r8_s1():
                                    _start_sb_rmw(r1, r_per_layer, 0)

                                    @pl.when(rc > 0)
                                    def _w1():
                                        wr = rmw_vmem.at[pl.ds(0, rc * n_wr_layers)]
                                        pltpu.make_async_copy(wr, wr, rmw_sem.at[1]).wait()

                                _emit_sb_pack_dma(n_sblk * seqblk_r, 8, lane_lt_64_8)

                            @pl.when(n_tail > 0)
                            def _do_tail_sb_5d():
                                t_r0 = jnp.where(
                                    n_blk8 > 0,
                                    blk_r_end_smem[jnp.maximum(n_blk8 - 1, 0)],
                                    jnp.int32(0),
                                )
                                t_rc = r_per_layer - t_r0

                                @pl.when(t_rc > 0)
                                def _wt_t_sb():
                                    wr = rmw_vmem.at[pl.ds(0, t_rc * n_wr_layers)]

                                    @pl.when((n_vblk_sb & 1) == 0)
                                    def _wt0():
                                        pltpu.make_async_copy(wr, wr, rmw_sem.at[0]).wait()

                                    @pl.when((n_vblk_sb & 1) != 0)
                                    def _wt1():
                                        pltpu.make_async_copy(wr, wr, rmw_sem.at[1]).wait()

                                _emit_sb_pack_dma(n_vec, 8, lane_lt_64_8, n_dma=n_tail)

                        else:
                            # Wave-28/31/34 (w44/w47/w50): 5D wave ping-pong (pw=8; single-wave
                            # for BD4 m_16/m_17 B>=256) with inline Wave-0 RMW, blk32 VPU batching
                            # on BD4 B=32..64, and vectorized partial-8 tail for n_seqs % 8 != 0.
                            use_blk32_5d = bool(
                                kv_pack_bd4 and 32 <= t_tokens <= 64 and seq_pad >= 32
                            )
                            lane_lt_64_32 = (
                                lax.broadcasted_iota(jnp.int32, (32, 128), 1) < 64
                                if use_blk32_5d
                                else None
                            )
                            n_blk32_5d = n_vec // 32 if use_blk32_5d else 0
                            rem8_base_5d = n_blk32_5d * 32
                            n_rem8_5d = (n_vec - rem8_base_5d) // 8 if use_blk32_5d else n_blk8

                            def _emit_5d_wave_blk(
                                bs, n_r: int, l64, _lo: int, _hi: int, n_dma=None
                            ):
                                km = _read_4d_8rows_u32(
                                    km_vmem, bs, interpret_mode=interpret_mode, n_rows=n_r
                                )
                                hf = (
                                    _read_4d_8rows_u32(
                                        hf_vmem,
                                        bs,
                                        interpret_mode=interpret_mode,
                                        n_rows=n_r,
                                    )
                                    != jnp.uint32(0)
                                )
                                of = (
                                    (
                                        _read_4d_8rows_u32(
                                            of_vmem,
                                            bs,
                                            interpret_mode=interpret_mode,
                                            n_rows=n_r,
                                        )
                                        != jnp.uint32(0)
                                    )
                                    if kv_pack_bd4
                                    else None
                                )
                                dst_b = (
                                    [dst_smem[bs + k] for k in range(n_r)]
                                    if n_dma is None
                                    else None
                                )
                                for li in range(_lo, _hi):
                                    raw = _read_4d_8rows_u32(
                                        kv_chunk_vmem,
                                        li * kv_stride + bs,
                                        interpret_mode=interpret_mode,
                                        n_rows=n_r,
                                    ) & jnp.uint32(0xFFFF)
                                    old = _read_4d_8rows_u32(
                                        rmw_vmem,
                                        li * seq_pad + bs,
                                        interpret_mode=interpret_mode,
                                        n_rows=n_r,
                                    )
                                    if kv_pack_bd4:
                                        ev = jnp.where(l64, raw, jnp.uint32(0))
                                        od = _roll_lanes_fast(
                                            ev, 64, interpret_mode=interpret_mode
                                        )
                                        nv = jnp.where(of, od, ev)
                                        sh = jnp.where(hf, nv << jnp.uint32(16), nv)
                                    else:
                                        sh = jnp.where(
                                            hf, raw << jnp.uint32(16), raw
                                        )
                                    wb = li * w_stride + bs
                                    _store_4d_8rows_u32(
                                        w_vmem,
                                        wb,
                                        (old & km) | sh,
                                        interpret_mode=interpret_mode,
                                        n_rows=n_r,
                                    )
                                    if n_dma is None:
                                        for k in range(n_r):
                                            pltpu.make_async_copy(
                                                src_ref=w_vmem.at[pl.ds(wb + k, 1)],
                                                dst_ref=cache_out_refs[li].at[
                                                    pl.ds(dst_b[k], 1)
                                                ],
                                                sem=out_sem.at[0],
                                            ).start()
                                    else:
                                        @pl.loop(0, n_dma)
                                        def _dma_w_t(k):
                                            pltpu.make_async_copy(
                                                src_ref=w_vmem.at[pl.ds(wb + k, 1)],
                                                dst_ref=cache_out_refs[li].at[
                                                    pl.ds(dst_smem[bs + k], 1)
                                                ],
                                                sem=out_sem.at[0],
                                            ).start()

                            for w_idx, lo in enumerate(range(0, n_wr_layers, pipe_w)):
                                hi = min(lo + pipe_w, n_wr_layers)
                                cnt_w = hi - lo
                                sem_cur = w_idx & 1
                                sem_nxt = (w_idx + 1) & 1
                                if hi < n_wr_layers:
                                    _issue_rmw_range(
                                        hi, min(pipe_w, n_wr_layers - hi), sem_nxt
                                    )

                                @pl.when((r_per_layer * cnt_w) > 0)
                                def _wt_5d(_cnt=cnt_w, _sc=sem_cur):
                                    wr = rmw_vmem.at[pl.ds(0, r_per_layer * _cnt)]
                                    pltpu.make_async_copy(wr, wr, rmw_sem.at[_sc]).wait()

                                if use_blk32_5d:
                                    @pl.loop(0, n_blk32_5d)
                                    def _bi_5d_32(bi, _lo=lo, _hi=hi):
                                        _emit_5d_wave_blk(
                                            bi * 32, 32, lane_lt_64_32, _lo, _hi
                                        )

                                    @pl.loop(0, n_rem8_5d)
                                    def _bi_5d_r8(ri, _lo=lo, _hi=hi):
                                        _emit_5d_wave_blk(
                                            rem8_base_5d + ri * 8,
                                            8,
                                            lane_lt_64_8,
                                            _lo,
                                            _hi,
                                        )
                                else:
                                    @pl.loop(0, n_blk8)
                                    def _bi_5d(bi, _lo=lo, _hi=hi):
                                        _emit_5d_wave_blk(
                                            bi * 8, 8, lane_lt_64_8, _lo, _hi
                                        )

                                @pl.when(n_tail > 0)
                                def _bi_5d_t8(_lo=lo, _hi=hi):
                                    _emit_5d_wave_blk(
                                        n_vec, 8, lane_lt_64_8, _lo, _hi, n_dma=n_tail
                                    )
                        src = w_vmem.at[pl.ds(0, l_cnt * n_seqs)]
                        pltpu.make_async_copy(src, src, out_sem.at[0]).wait()

                    @pl.when(~use_fast_vec)
                    def _slow_path():
                        lax.fori_loop(0, n_seqs, _wr_seq_scalar, jnp.int32(0))
                elif is_bundle:
                    n_act8 = n_act // 8
                    act8_end = n_act8 * 8

                    def _emit_u_layer(li, dst_out_ref, lid_off):
                        kv_lbase = li * kv_stride

                        @pl.loop(0, n_act8)
                        def _bi_u(bi):
                            bs = bi * 8
                            for k in range(8):
                                pltpu.make_async_copy(
                                    src_ref=kv_chunk_vmem.at[
                                        pl.ds(kv_lbase + act_q_smem[bs + k], 1)
                                    ],
                                    dst_ref=dst_out_ref.at[
                                        pl.ds(dst_smem[bs + k] + lid_off, 1)
                                    ],
                                    sem=out_sem.at[0],
                                ).start()

                        @pl.loop(act8_end, n_act)
                        def _tail_u(k):
                            pltpu.make_async_copy(
                                src_ref=kv_chunk_vmem.at[
                                    pl.ds(kv_lbase + act_q_smem[k], 1)
                                ],
                                dst_ref=dst_out_ref.at[
                                    pl.ds(dst_smem[k] + lid_off, 1)
                                ],
                                sem=out_sem.at[0],
                            ).start()

                    @pl.when(n_act > 0)
                    def _run_u():
                        @pl.loop(0, l_cnt)
                        def _li_u(li):
                            lid_off = meta_ref[off_lids + l_lo + li] * phys_page_size
                            _emit_u_layer(li, cache_out_refs[0], lid_off)

                        src = kv_chunk_vmem.at[pl.ds(0, l_cnt * n_act)]
                        pltpu.make_async_copy(src, src, out_sem.at[0]).wait()
                else:
                    # Wave-28 (w44): 5D 512B zero-prep seq-outer / layer-inner scatter hides
                    # _seq_meta behind n_wr_layers concurrent per-buffer HBM DMAs (-13.6%..-15.5%
                    # vs w43, recovering 100% of #7018 and matching/beating cand_w9_39).
                    def _wr_seq_u5d(seq_idx, w_cur):
                        q_start, q_len, active, _pos, pg, row_in_pg = _seq_meta(seq_idx)
                        is_act = active & (q_len == 1)

                        @pl.when(is_act)
                        def _emit_u5d_seq():
                            dst_row = pg * phys_page_size + row_in_pg
                            for li in range(n_wr_layers):
                                pltpu.make_async_copy(
                                    src_ref=kv_chunk_vmem.at[
                                        pl.ds(li * kv_stride + q_start, 1)
                                    ],
                                    dst_ref=cache_out_refs[li].at[pl.ds(dst_row, 1)],
                                    sem=out_sem.at[0],
                                ).start()

                        return w_cur + jnp.where(
                            is_act, jnp.int32(n_wr_layers), jnp.int32(0)
                        )

                    w_tot = lax.fori_loop(0, n_seqs, _wr_seq_u5d, jnp.int32(0))

                    @pl.when(w_tot > 0)
                    def _wait_u5d():
                        src = kv_chunk_vmem.at[pl.ds(0, w_tot)]
                        pltpu.make_async_copy(src, src, out_sem.at[0]).wait()

            if is_bundle and not direct_seq_hbm:
                @pl.loop(0, cdiv(n_wr_layers, layer_chunk))
                def _chunk_loop(ch_idx):
                    _emit_chunk(ch_idx)
            else:
                _emit_chunk(jnp.int32(0))

        if use_vec8_4d:
            eff_ch = layer_chunk if is_bundle else n_wr_layers
            scratches = [
                pltpu.VMEM((eff_ch * t_pad, *kv_tail_shape), cache_dtype),
                pltpu.VMEM((eff_ch * seq_pad, 1, 4, 128), cache_dtype),
                pltpu.VMEM((eff_ch * t_pad, 1, 4, 128), cache_dtype),
                pltpu.VMEM((eff_ch, 8, 1, 4, 128), cache_dtype),
                pltpu.VMEM((t_pad, 1, 4, 128), cache_dtype),
                pltpu.VMEM((t_pad, 1, 4, 128), cache_dtype),
                *([pltpu.VMEM((t_pad, 1, 4, 128), cache_dtype)] if kv_pack_bd4 else []),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SMEM((seq_pad,), jnp.int32),
                pltpu.SMEM((seq_pad,), jnp.int32),
                pltpu.SMEM((seq_pad,), jnp.int32),
                *(
                    [pltpu.SMEM((max(seq_pad // 8, 1),), jnp.int32)]
                    if use_seqblk_5d
                    else []
                ),
            ]
        elif is_bundle:
            scratches = [
                pltpu.VMEM((layer_chunk * t_pad, *kv_tail_shape), cache_dtype),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SMEM((seq_pad,), jnp.int32),
                pltpu.SMEM((seq_pad,), jnp.int32),
            ]
        else:
            scratches = [
                pltpu.VMEM((layer_chunk * t_pad, *kv_tail_shape), cache_dtype),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((1,)),
            ]
        out_shape = tuple(
            pltpu.HBM(shape=fc.shape, dtype=fc.dtype)
            if tpu_version >= 7
            else jax.ShapeDtypeStruct(shape=fc.shape, dtype=fc.dtype)
            for fc in flat_caches
        )
        pallas_kwargs = {
            "grid_spec": pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * (n_kv_in + n_bufs),
                out_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * n_bufs,
                grid=(1,),
                scratch_shapes=scratches,
            ),
            "out_shape": out_shape,
            "input_output_aliases": {(1 + n_kv_in) + i: i for i in range(n_bufs)},
            "name": (
                f"StepC_write_kv_multi_{'bd4' if kv_pack_bd4 else ('d2' if kv_pack_dense2 else 'u')}"
                f"-p_{page_size}-m_{n_bufs}"
            ),
        }
        if interpret_mode:
            pallas_kwargs["interpret"] = (
                pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
                if isinstance(interpret, bool)
                else interpret
            )
        else:
            # B>256 x 46 layers needs ~28 MiB of RMW/kv VMEM scratch: raise the scoped limit.
            vmem_kw = (
                {"vmem_limit_bytes": 48 * 1024 * 1024}
                if (t_pad > 256 or seq_pad > 256)
                else {}
            )
            pallas_kwargs["compiler_params"] = pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                disable_bounds_checks=True,
                **vmem_kw,
            )
        kernel = pl.pallas_call(_multi_kernel, **pallas_kwargs)
        kv_hbm_args = tuple(
            k if interpret_mode else pltpu.with_memory_space_constraint(k, pltpu.HBM)
            for k in kv_args
        )
        cache_args = tuple(
            fc
            if interpret_mode
            else pltpu.with_memory_space_constraint(fc, pltpu.HBM)
            for fc in flat_caches
        )
        updated = kernel(meta_packed, *kv_hbm_args, *cache_args)
        if is_bundle:
            return updated[0].reshape(caches_in.shape)
        return tuple(u.reshape(c.shape) for u, c in zip(updated, caches_in))

    if assume_decode_q1:
        return _run_multi_fast(kv_payload, kv_caches if is_bundle else caches_seq)

    q_lens_vec = cu_q_lens[1:] - cu_q_lens[:-1]
    n_s = jnp.clip(distribution[2], 0, max_num_seqs)
    has_multi_q = jnp.any(
        jnp.where(jnp.arange(max_num_seqs) < n_s, q_lens_vec > 1, False)
    )
    return lax.cond(
        has_multi_q,
        lambda args: _fallback_per_layer(*args),
        lambda args: _run_multi_fast(*args),
        (kv_payload, kv_caches if is_bundle else caches_seq),
    )
