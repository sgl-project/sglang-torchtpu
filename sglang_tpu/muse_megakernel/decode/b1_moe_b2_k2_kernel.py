# SPDX-License-Identifier: Apache-2.0
"""Wave-20 K=2 Fused Two-Layer Decode Superkernel (`Step (c) x 2` in one ``pallas_call``).

Fuses two consecutive decode layer transitions
``[b1_A + MoE_A + b2_A + RPAd_A] -> [b1_B + MoE_B + b2_B + RPAd_B]`` into a single
Pallas TPU custom call for both chip-sharded 2-scope (``B in (32, 64, 128)``) and
replicated (``B in (8, 16)``) decode across ``TP = EP in (8, 16)``:

  1. Keeps ``s_buf`` (``f32`` residual stream) and ``mid_gated_buf`` (``[B, o_in] bf16``
     attention output) 100% VMEM-resident across ``Layer A -> Layer B`` (zero inter-layer
     HBM round-trip and zero inter-layer Pallas launch/prologue/epilogue).
  2. Prestarts ``Layer B``'s ``wo`` (``4..8 MiB`` FP8, plus optional ``w_pre`` on replicated
     ``B=8/16``) HBM DMAs directly into ``Layer A``'s dead outer ``w1_buf[0]`` / ``w_b_outer``
     buffers overlapped with ``Layer A``'s ``RPAd`` (zero extra VMEM, zero semaphore conflict).
  3. Packs the 14 static per-layer 1D ``f32`` norm/scale vectors into a single 128-aligned
     ``(1, total_cols) f32`` VMEM buffer (keeping ``bias_2d`` separate for live EPLB updates),
     fitting the entire 2-layer TorchTPU ``custom_op`` schema cleanly under PyTorch's 64-arg cap
     (even with replicas, ``free_params``, ``spec_home_slot``, ``layer_idx``, and heterogeneous
     ``(Full, SWA)`` pairs).
"""

# PEP 563 must stay off so cpu_export_jax_op sees real jax.Array annotations.

import dataclasses
import functools
import inspect
import math

import jax
import jax.numpy as jnp

from sglang_tpu.kernels.decode_collective_bridges import (
    _run_rep_b1_vmem_core,
)
from sglang_tpu.kernels.decode_collective_bridges_w8 import (
    SUPPORTED_WORLD_SIZES,
    _CombinedSemSeq,
    _W8_CID_BASE,
    _ag_chip_sharded_half_col_xor1,
    _dma_wait,
    _run_chip_b1_vmem_core,
    _run_chip_b2_vmem_core,
    _run_chip_sharded_post_fast_core,
    _run_rep_b2_vmem_core,
    _signal_barrier,
    _wait_barrier,
)
from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_routing import (
    pack_active_tokens_smem,
)
from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
    SparseDecodeConfig,
    default_sparse_decode_config,
    plan_and_prime_muse_sparse_from_vmem,
    run_muse_sparse_experts_and_rs_from_vmem,
    zero_and_pack_muse_sparse_from_vmem,
)
from sglang_tpu.muse_megakernel.decode.b1_moe_b2_b16_kernel import (
    _pad_rep_b16_inputs_to_8,
    _pad_rep_rpad_meta_to_8,
    _prepare_rep_b16_setup,
    _run_rep_fnorm_epilogue,
)
from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as _mkb_mod
from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
    _alias_b2_weights,
    _alias_w_post_buf,
    _need_outer_quest_sem,
    _prepare_chip_b1_moe_b2_setup,
    _prepare_rpad_dmas_maybe_short,
    _quest_n_kmm_slots,
    _resolve_quest_rpad_plan,
    _run_rpad_vmem_maybe_short,
    _slice_pair_hbm_ref,
    _unpack_rpad_outer_meta,
    _unpack_rpad_quest_refs,
    _unpack_rpad_quest_sem,
    _unpack_rpad_scope_refs,
    _unpack_scope1_b1_refs,
    _zero_muse_sparse_buffers_only,
    resolve_step_c_rpa_plan,
    resolve_step_c_short_full_plan,
)
from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import (
    _E_TOTAL,
    _H,
    _alias_wo_buf,
    _unpack_muse_sparse_scratch,
)

_CHIP_B1_SUPPORTS_PRESTARTED_WO = (
    "prestarted_wo_dma" in inspect.signature(_run_chip_b1_vmem_core).parameters
)
_REP_B1_SUPPORTS_PRESTARTED_WO = (
    "prestarted_wo_dma" in inspect.signature(_run_rep_b1_vmem_core).parameters
)
_HAS_PLAN_VALID_TOKENS = (
    "valid_tokens" in inspect.signature(plan_and_prime_muse_sparse_from_vmem).parameters
)
_resolve_step_c_pg_hbm_stride = getattr(_mkb_mod, "resolve_step_c_pg_hbm_stride", None)
_RPA_PLAN_SUPPORTS_PG_IN_HBM = (
    "pg_in_hbm" in inspect.signature(_mkb_mod.resolve_step_c_rpa_plan).parameters
)
_QUEST_PLAN_SUPPORTS_PG_IN_HBM = (
    "pg_in_hbm" in inspect.signature(_mkb_mod._resolve_quest_rpad_plan).parameters
)
_QUEST_PLAN_SUPPORTS_DUAL_KMM_D2 = (
    "allow_dual_kmm_d2_large_b" in inspect.signature(_mkb_mod._resolve_quest_rpad_plan).parameters
)
_RUN_RPAD_SUPPORTS_PG_HBM = (
    "pg_hbm_buf" in inspect.signature(_mkb_mod._run_rpad_vmem_maybe_short).parameters
)
_HAS_PG_HBM_API = (
    (_resolve_step_c_pg_hbm_stride is not None)
    and _RPA_PLAN_SUPPORTS_PG_IN_HBM
    and _QUEST_PLAN_SUPPORTS_PG_IN_HBM
    and _RUN_RPAD_SUPPORTS_PG_HBM
)


def _plan_valid_tokens_kw(lay: dict, rows: int) -> dict:
    """Return ``valid_tokens`` kwarg for ``pad_mask`` when ``dec-moe-w52+`` is present."""
    if not _HAS_PLAN_VALID_TOKENS:
        return {}
    n_act = lay["distribution_ref"][0]
    return {"valid_tokens": jnp.where(n_act > 0, n_act, jnp.int32(rows))}


def step_c_vecs_f32_layout(
    *, pre_cols: int, post_cols: int, qkv_cols: int, gate_cols: int
) -> tuple[tuple[str, int, int], ...]:
    """Return ``(name, col_offset, width)`` for the 14 static 128-aligned ``f32`` vectors."""
    widths = (
        ("wo_scale", 8192),
        ("pa_alpha", 8192),
        ("pa_beta", 8192),
        ("pre_ff_gain", 8192),
        ("w_pre_scale", int(pre_cols)),
        ("pre_exp_gain", _H),
        ("post_exp_norm", _H),
        ("s_post", int(post_cols)),
        ("post_ff_gain", 8192),
        ("pf_alpha", 8192),
        ("pf_beta", 8192),
        ("next_in_gain", 8192),
        ("next_s_qkv", int(qkv_cols)),
        ("next_s_gate", int(gate_cols)),
    )
    out = []
    off = 0
    for nm, w in widths:
        if w % 128 != 0:
            raise ValueError(f"Packed Step (c) vector {nm} width {w} must be a multiple of 128")
        out.append((nm, off, w))
        off += w
    return tuple(out)


def pack_step_c_vecs_f32(
    wo_scale: jax.Array,
    pa_alpha: jax.Array,
    pa_beta: jax.Array,
    pre_ff_gain: jax.Array,
    w_pre_scale: jax.Array,
    pre_exp_gain: jax.Array,
    post_exp_norm: jax.Array,
    s_post: jax.Array,
    post_ff_gain: jax.Array,
    pf_alpha: jax.Array,
    pf_beta: jax.Array,
    next_in_gain: jax.Array,
    next_s_qkv: jax.Array,
    next_s_gate: jax.Array,
) -> jax.Array:
    """Pack the 14 static per-layer ``f32`` vectors into one ``(1, total_cols)`` ``f32`` array."""
    parts = [
        jnp.asarray(v, dtype=jnp.float32).reshape(1, -1)
        for v in (
            wo_scale,
            pa_alpha,
            pa_beta,
            pre_ff_gain,
            w_pre_scale,
            pre_exp_gain,
            post_exp_norm,
            s_post,
            post_ff_gain,
            pf_alpha,
            pf_beta,
            next_in_gain,
            next_s_qkv,
            next_s_gate,
        )
    ]
    return jnp.concatenate(parts, axis=1)


def _slice_step_c_vecs_f32(
    vecs_ref,
    *,
    pre_cols: int,
    post_cols: int,
    qkv_cols: int,
    gate_cols: int,
) -> dict:
    """Zero-copy tile-aligned VMEM sub-refs for the 14 packed ``f32`` vectors."""
    from jax.experimental import pallas as pl

    layout = step_c_vecs_f32_layout(
        pre_cols=pre_cols, post_cols=post_cols, qkv_cols=qkv_cols, gate_cols=gate_cols
    )
    return {nm: vecs_ref.at[:, pl.ds(off, w)] for nm, off, w in layout}


def _alias_wo_from_w1_outer(
    w1_buf, *, o_in: int, half: int, is_tp2_wo: bool = False
):
    """Alias ``wo_buf`` inside outer ``w1_buf`` (``(2, 2*o_in, 4096)`` for ``TP2_WO``, else ``(2, o_in, 4096)``)."""
    from jax.experimental import pallas as pl

    if half != 4096 or w1_buf.shape != (2, 512, 4096):
        raise ValueError(f"Expected half=4096 and w1_buf=(2, 512, 4096), got {half}, {w1_buf.shape}")
    if is_tp2_wo:
        if o_in == 1024:
            return w1_buf.bitcast(jnp.float8_e4m3fn).reshape((2, 2048, 4096))
        if o_in == 512:
            return w1_buf.at[0].bitcast(jnp.float8_e4m3fn).reshape((2, 1024, 4096))
        raise ValueError(f"Unsupported o_in={o_in} for outer w1_buf tp2_wo alias")
    base_u32 = w1_buf.at[0]
    if o_in == 1024:
        return base_u32.bitcast(jnp.float8_e4m3fn).reshape((2, 1024, 4096))
    if o_in == 512:
        return (
            base_u32.at[pl.ds(0, 256), :]
            .bitcast(jnp.float8_e4m3fn)
            .reshape((2, 512, 4096))
        )
    raise ValueError(f"Unsupported o_in={o_in} for outer w1_buf wo alias")


def _start_wo_prestart_dma(
    wo_hbm,
    wo_buf_outer,
    w1_sem,
    *,
    own_c0,
    other_c0,
    half: int,
    is_tp2_wo: bool,
) -> None:
    """Start async HBM->VMEM ``wo`` prefetch for the upcoming K=2 layer."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    if is_tp2_wo:
        pltpu.make_async_copy(
            wo_hbm.at[pl.ds(0, wo_buf_outer.shape[1]), :],
            wo_buf_outer.at[0],
            w1_sem.at[0],
        ).start()
        return
    pltpu.make_async_copy(
        wo_hbm.at[:, pl.ds(other_c0, half)],
        wo_buf_outer.at[0],
        w1_sem.at[0],
    ).start()
    pltpu.make_async_copy(
        wo_hbm.at[:, pl.ds(own_c0, half)],
        wo_buf_outer.at[1],
        w1_sem.at[1],
    ).start()


def _build_rpad_scope_plan(
    *,
    world_size: int,
    rows: int,
    qkv_cols: int,
    max_num_seqs: int,
    pages_per_seq: int,
    phys_page_rows: int,
    kv_dtype,
    sliding_window: int | None,
    rpa_mode_str: str,
    kv_pack_dense2: bool,
    kv_pack_bd4: bool,
    shared_group_size: int,
    has_shared_prefix: bool,
    allow_large_b: bool | None,
    replicated: bool,
    short_full_cap: int | None = 0,
    allow_b128_swa_g16: bool = False,
    k_summary: jax.Array | None = None,
    extra_smem_words: int = 0,
    k2_fused: bool = True,
    pg_in_hbm: bool = False,
    allow_dual_kmm_d2_large_b: bool = False,
) -> dict:
    """Resolve one layer's Step (c) RPAd plan and Scope-2 VMEM/SMEM shapes."""
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import align_to, cdiv

    rpa_plan_kw = {"pg_in_hbm": pg_in_hbm} if _RPA_PLAN_SUPPORTS_PG_IN_HBM else {}
    cfg_rpa, one_blk, slot_pg, grp_vec, is_ok = resolve_step_c_rpa_plan(
        rpa_mode_str,
        sliding_window=sliding_window,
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
        k2_fused=k2_fused,
        allow_b128_swa_g16=allow_b128_swa_g16,
        **rpa_plan_kw,
    )
    if not is_ok:
        raise ValueError(
            f"K=2 Step (c) RPAd plan rejected: mode={rpa_mode_str!r}, sw={sliding_window}, "
            f"pps={pages_per_seq}, phys={phys_page_rows}, B={rows}, d2={kv_pack_dense2}, bd4={kv_pack_bd4}"
        )
    if world_size == 16 and cfg_rpa.num_slots > 4:
        raise ValueError(
            f"TP=16 K=2 Step (c) requires num_slots <= 4, got {cfg_rpa.num_slots}"
        )
    vmem = pltpu.VMEM
    q_heads = 16 if world_size == 8 else 8
    pack2_cols = 1024 if world_size == 8 else 512
    max_blks_4k = (
        cdiv(max(pages_per_seq, 1), cfg_rpa.max_ring_pages)
        if cfg_rpa.loop_kind == "ring4k"
        else 0
    )
    sh_grp = cfg_rpa.shared_group_size or (16 if cfg_rpa.loop_kind == "shared16" else 0)
    max_blks_sh = (
        cdiv(max(pages_per_seq, 1), cfg_rpa.max_ring_pages) if sh_grp > 0 else 0
    )
    pg_smem_words = 0 if pg_in_hbm else max_num_seqs * pages_per_seq
    sh_smem_words = 4 * max(sh_grp * max_blks_sh, 0)
    if (pg_smem_words + 2 + cfg_rpa.num_slots + sh_smem_words) * 4 > 960 * 1024:
        sh_smem_words = 0
    smem_words = (
        2
        + cfg_rpa.num_slots
        + max(4 * max(max_num_seqs * max_blks_4k, 0), sh_smem_words)
    )
    q_plan_kw = {
        **({"pg_in_hbm": pg_in_hbm} if _QUEST_PLAN_SUPPORTS_PG_IN_HBM else {}),
        **(
            {"allow_dual_kmm_d2_large_b": allow_dual_kmm_d2_large_b}
            if _QUEST_PLAN_SUPPORTS_DUAL_KMM_D2
            else {}
        ),
    }
    q_plan = _resolve_quest_rpad_plan(
        k_summary,
        rpa_cfg=cfg_rpa,
        sliding_window=sliding_window,
        pages_per_seq=pages_per_seq,
        max_num_seqs=max_num_seqs,
        smem_words=smem_words,
        extra_smem_words=extra_smem_words,
        kv_pack_dense2=kv_pack_dense2,
        kv_pack_bd4=kv_pack_bd4,
        **q_plan_kw,
    )
    smem_words = q_plan["smem_words"]
    rg_grp = (
        cfg_rpa.ring_group_size if (grp_vec and cfg_rpa.loop_kind == "ring4k") else 1
    )
    state_rows = q_heads * max(sh_grp, rg_grp)
    short_cfg, short_cap = (
        (None, 0)
        if (
            replicated
            or pg_in_hbm
            or (short_full_cap is not None and short_full_cap <= 0)
            or getattr(cfg_rpa, "duo_sink_tokens", 0) > 0
        )
        else resolve_step_c_short_full_plan(
            rpa_mode_str,
            rpa_cfg=cfg_rpa,
            one_block_per_seq=one_blk,
            bkv_slot_pages=slot_pg,
            sliding_window=sliding_window,
            pages_per_seq=pages_per_seq,
            phys_page_rows=phys_page_rows,
            kv_pack_dense2=kv_pack_dense2,
            kv_pack_bd4=kv_pack_bd4,
            b_tokens=rows,
            max_num_seqs=max_num_seqs,
            shared_group_size=shared_group_size,
            cap_tokens=short_full_cap,
        )
    )
    has_init_sv = bool(cfg_rpa.hoist_new_kv or grp_vec or (short_cfg is not None))
    b_pad32 = align_to(rows, 32)
    rpad_vmem = (
        *((vmem((rows, qkv_cols), jnp.bfloat16),) if replicated else ()),
        vmem((rows, 16, 128), jnp.bfloat16),  # rpad_q_vmem
        vmem((rows, pack2_cols), jnp.bfloat16),  # rpad_gate_vmem
        vmem((cfg_rpa.num_slots, slot_pg, phys_page_rows, 1, 4, 128), kv_dtype),
        vmem((3, state_rows, 128), jnp.float32),
        vmem((rows, q_heads, 128), jnp.bfloat16),
        *(
            (vmem((2, b_pad32, q_heads, 128), jnp.float32),)
            if has_init_sv
            else ()
        ),
        *q_plan["quest_vmem_shapes"],
    )
    return dict(
        cfg=cfg_rpa,
        one_blk=bool(one_blk),
        slot_pg=int(slot_pg),
        grp_vec=bool(grp_vec),
        short_cfg=short_cfg,
        short_cap=int(short_cap),
        smem_words=int(smem_words),
        scope2_shapes=rpad_vmem,
        has_quest=bool(q_plan["has_quest"]),
        n_kmm_slots=int(q_plan["n_kmm_slots"]),
        k_sum_in=q_plan["k_sum_in"],
        quest_smem_base=int(q_plan["quest_smem_base"]),
    )


def _flatten_kv_cache_and_pages(
    kv_cache_fused: jax.Array,
    page_indices: jax.Array,
    layer_idx: jax.Array | None,
) -> tuple[jax.Array, jax.Array]:
    """Flatten optional 6D stacked KV bundle to 5D and offset ``page_indices`` by ``layer_idx``."""
    if layer_idx is None:
        return kv_cache_fused, page_indices
    num_blocks, layer_num = kv_cache_fused.shape[:2]
    kv_flat = kv_cache_fused.reshape((num_blocks * layer_num,) + kv_cache_fused.shape[2:])
    eff_pg = page_indices * jnp.int32(layer_num) + layer_idx.reshape(()).astype(jnp.int32)
    return kv_flat, eff_pg


def _validate_k2_layer_parity(
    *,
    wo_a,
    wo_b,
    w_pre_a,
    w_pre_b,
    w_rtr_a,
    w_rtr_b,
    bias_a,
    bias_b,
    w1_a,
    w1_b,
    s1_a,
    s1_b,
    w2_a,
    w2_b,
    s2_a,
    s2_b,
    w_post_a,
    w_post_b,
    w_qkv_a,
    w_qkv_b,
    w_gate_a,
    w_gate_b,
    v_a_2d,
    v_b_2d,
    rep_w1_a=None,
    rep_w1_b=None,
    rep_s1_a=None,
    rep_s1_b=None,
    rep_w2_a=None,
    rep_w2_b=None,
    rep_s2_a=None,
    rep_s2_b=None,
    replica_meta_a=None,
    replica_meta_b=None,
) -> None:
    """Reject heterogeneous Layer A/B non-KV weight/scale shapes before Pallas lowering."""
    if bias_a.size != bias_b.size or bias_a.dtype != bias_b.dtype:
        raise ValueError(
            f"K=2 requires matching Layer A/B bias size/dtype, got "
            f"{(bias_a.shape, bias_a.dtype)} vs {(bias_b.shape, bias_b.dtype)}"
        )
    pairs = [
        ("wo", wo_a, wo_b),
        ("w_pre", w_pre_a, w_pre_b),
        ("w_rtr", w_rtr_a, w_rtr_b),
        ("w1", w1_a, w1_b),
        ("s1", s1_a, s1_b),
        ("w2", w2_a, w2_b),
        ("s2", s2_a, s2_b),
        ("w_post", w_post_a, w_post_b),
        ("w_qkv", w_qkv_a, w_qkv_b),
        ("w_gate", w_gate_a, w_gate_b),
        ("vecs_f32", v_a_2d, v_b_2d),
    ]
    if rep_w1_a is not None and rep_w1_b is not None:
        pairs.extend(
            [
                ("rep_w1", rep_w1_a, rep_w1_b),
                ("rep_s1", rep_s1_a, rep_s1_b),
                ("rep_w2", rep_w2_a, rep_w2_b),
                ("rep_s2", rep_s2_a, rep_s2_b),
                ("replica_meta", replica_meta_a, replica_meta_b),
            ]
        )
    for nm, a, b in pairs:
        if a is None or b is None:
            continue
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError(
                f"K=2 requires matching Layer A/B {nm} shape/dtype, got "
                f"{(a.shape, a.dtype)} vs {(b.shape, b.dtype)}"
            )


def _pg_hbm_call_kw(
    rpa_pg_stride: int, pg_hbm_buf, pg_hbm_meta, pg_hbm_sem
) -> dict:
    """Return ``pg_hbm_*`` kwargs for ``_run_rpad_vmem_maybe_short`` when HBM staging is active."""
    if rpa_pg_stride <= 0 or pg_hbm_buf is None or (not _RUN_RPAD_SUPPORTS_PG_HBM):
        return {}
    from jax.experimental import pallas as pl

    buf = (
        pg_hbm_buf
        if rpa_pg_stride == pg_hbm_buf.shape[0] // 2
        else pg_hbm_buf.at[pl.ds(0, 2 * rpa_pg_stride)]
    )
    return dict(pg_hbm_buf=buf, pg_hbm_meta=pg_hbm_meta, pg_hbm_sem=pg_hbm_sem)


def _q_roll_bd4_inplace(rpad_q_vmem, *, interpret_mode: bool) -> None:
    """Populate TP=16 bd4 sublanes 8..15 with ``[0, Q]`` matching ``[Q, 0]`` in 0..7."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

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


def _k2_chip_sharded_kernel(
    *all_refs,
    world_size: int,
    rows: int,
    o_in: int,
    scale_block: int,
    num_replicas: int,
    sharded_moe_in: bool,
    replica_cost_mode: str,
    ep_axis_name: str,
    has_spec_slot: bool,
    has_free_params: bool,
    has_hetero_b_meta: bool,
    has_rope_a: bool,
    has_rope_b: bool,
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
    qkv_norm_eps: float,
    query_scale: float,
    k_scale_a: float,
    v_scale_a: float,
    k_scale_b: float,
    v_scale_b: float,
    rpa_sm_scale_a: float,
    rpa_sliding_window_a: int | None,
    rpa_k_scale_a: float,
    rpa_v_scale_a: float,
    rpa_out_norm_eps_a: float,
    rpa_cfg_a,
    rpa_one_blk_a: bool,
    rpa_grp_vec_a: bool,
    rpa_short_cfg_a,
    rpa_short_cap_a: int,
    rpa_sm_scale_b: float,
    rpa_sliding_window_b: int | None,
    rpa_k_scale_b: float,
    rpa_v_scale_b: float,
    rpa_out_norm_eps_b: float,
    rpa_cfg_b,
    rpa_one_blk_b: bool,
    rpa_grp_vec_b: bool,
    rpa_short_cfg_b,
    rpa_short_cap_b: int,
    rpa_short_meta_off: int,
    rpa_kv_pack_dense2: bool,
    rpa_kv_pack_bd4: bool,
    cfg: SparseDecodeConfig,
    interpret_mode: bool,
    alias_mate_recv: bool,
    step_c_moe_is_scope1: tuple[bool, ...],
    step_c_n_moe_outer: int,
    step_c_n_moe_scope1: int,
    step_c_n_b1_scope1: int,
    step_c_scope1_shapes: tuple,
    step_c_scope2_shapes_a: tuple,
    step_c_scope2_shapes_b: tuple,
    prestart_wo: bool,
    prestart_wo_a: bool,
    b1_core_fn,
    split_b2_rpad: bool = False,
    defer_b2_weights: bool = False,
    b2_weight_shapes: tuple = (),
    pre_exp_fp8_act_scale: float | None = None,
    next_in_fp8_act_scale: float | None = None,
    scoped_2s_l2: bool = False,
    b2_next_in_shape: tuple = (),
    outer_2s_l2: bool = False,
    scope2_fnorm_shapes: tuple = (),
    final_norm_only_b: bool = False,
    final_eps_b: float = 1e-5,
    final_scale_input_b: bool = False,
    has_quest_a: bool = False,
    has_quest_b: bool = False,
    quest_smem_base_a: int = 0,
    quest_smem_base_b: int = 0,
    chip_pair_moe: bool = True,
    pg_stride_a: int = 0,
    pg_stride_b: int = 0,
) -> None:
    """Pallas TPU kernel body for chip-sharded 2-scope K=2 Step (c)."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    it = iter(all_refs)
    # 1. Scalar prefetch SMEM refs
    rank_smem = next(it)
    rep_meta_a = next(it) if num_replicas > 0 else None
    rep_meta_b = next(it) if num_replicas > 0 else None
    spec_slot_a = next(it) if has_spec_slot else None
    spec_slot_b = next(it) if has_spec_slot else None
    fp_a = next(it) if has_free_params else None
    fp_b = next(it) if has_free_params else None
    kv_lens_ref = next(it)
    page_indices_a = next(it) if pg_stride_a <= 0 else None
    page_indices_b = next(it) if pg_stride_b <= 0 else None
    cu_q_lens_ref = next(it)
    cu_kv_lens_ref = next(it)
    dist_a = next(it)
    dist_b = next(it) if has_hetero_b_meta else dist_a

    # 2. Shared input refs
    stream_chip_hbm = next(it)
    gated_in_ref = next(it)
    cos_sin_ref = next(it) if (has_rope_a or has_rope_b) else None
    me = rank_smem[0]
    side = me & jnp.int32(1)
    other_side = jnp.int32(1) - side

    # 3. Per-layer input refs (13 base + 4 replicas if num_replicas > 0)
    def _unpack_layer(rep_meta, spec_slot, fp_ref, pg_ref, dist_ref):
        wo_hbm = next(it)
        w_pre_hbm = next(it)
        w_rtr_hbm = next(it)
        bias_ref = next(it)
        w1_ref = next(it)
        s1_ref = next(it)
        w2_ref = next(it)
        s2_ref = next(it)
        w_post_hbm = next(it)
        w_qkv_hbm = next(it)
        w_gate_hbm = next(it)
        vecs_ref = next(it)
        kv_cache_hbm = next(it)
        w_pre_cols_eff = w_pre_hbm.shape[1] // 2 if w_pre_hbm.shape[1] == _H else w_pre_hbm.shape[1]
        w_pre_hbm = _slice_pair_hbm_ref(w_pre_hbm, pair_cols=w_pre_cols_eff, side=side)
        w_post_cols_eff = w_post_hbm.shape[1] // 2 if w_post_hbm.shape[1] == 2 * _H else w_post_hbm.shape[1]
        w_post_hbm = _slice_pair_hbm_ref(w_post_hbm, pair_cols=w_post_cols_eff, side=side)
        if num_replicas > 0:
            rw1 = next(it)
            rs1 = next(it)
            rw2 = next(it)
            rs2 = next(it)
            rw1_u32 = rw1 if rw1.dtype == jnp.uint32 else rw1.bitcast(jnp.uint32)
            rw2_u32 = rw2 if rw2.dtype == jnp.uint32 else rw2.bitcast(jnp.uint32)
        else:
            rw1_u32 = rs1 = rw2_u32 = rs2 = None
        w1_u32 = w1_ref if w1_ref.dtype == jnp.uint32 else w1_ref.bitcast(jnp.uint32)
        w2_u32 = w2_ref if w2_ref.dtype == jnp.uint32 else w2_ref.bitcast(jnp.uint32)
        return dict(
            wo_hbm=wo_hbm,
            w_pre_hbm=w_pre_hbm,
            w_rtr_hbm=w_rtr_hbm,
            bias_ref=bias_ref,
            w1_u32=w1_u32,
            s1_ref=s1_ref,
            w2_u32=w2_u32,
            s2_ref=s2_ref,
            w_post_hbm=w_post_hbm,
            w_qkv_hbm=w_qkv_hbm,
            w_gate_hbm=w_gate_hbm,
            vecs_hbm=vecs_ref,
            kv_cache_hbm=kv_cache_hbm,
            rep_w1_u32=rw1_u32,
            rep_s1_ref=rs1,
            rep_w2_u32=rw2_u32,
            rep_s2_ref=rs2,
            rep_meta_ref=rep_meta,
            spec_slot_ref=spec_slot,
            free_params_ref=fp_ref,
            page_indices_ref=pg_ref,
            distribution_ref=dist_ref,
        )

    lay_a = _unpack_layer(rep_meta_a, spec_slot_a, fp_a, page_indices_a, dist_a)
    lay_b = _unpack_layer(rep_meta_b, spec_slot_b, fp_b, page_indices_b, dist_b)
    k_summary_a_hbm = next(it) if has_quest_a else None
    k_summary_b_hbm = next(it) if has_quest_b else None
    if pg_stride_a > 0:
        lay_a["page_indices_ref"] = next(it)
    if pg_stride_b > 0:
        lay_b["page_indices_ref"] = next(it)

    # 4. Output refs
    if final_norm_only_b:
        out_hidden_ref = next(it)
        out_stream_chip_hbm = out_hidden_ref
        out_kv_merged_a = next(it)
        out_gated_ref = None
        out_kv_merged_b = None
    else:
        out_hidden_ref = None
        out_stream_chip_hbm = next(it)
        out_gated_ref = next(it)
        out_kv_merged_a = next(it)
        out_kv_merged_b = next(it)

    # 5. Outer scratches (matches 2-scope Step (c) + mid_gated_buf)
    use_3d_x = cfg.row_mode != "dense"
    n_chips = world_size // 2
    r_pair = stream_chip_hbm.shape[0]
    rows_per_rank = rows // world_size
    half = 4096
    is_tp2_wo = (2 * lay_a["wo_hbm"].shape[1]) == (2 * half)
    use_xy = world_size == 8 and r_pair >= 16
    use_pair_rs = cfg.pair_rs and (world_size in (8, 16))
    pre_pair_cols = lay_a["w_pre_hbm"].shape[1]
    qkv_cols = lay_a["w_qkv_hbm"].shape[1]
    gate_cols = lay_a["w_gate_hbm"].shape[1]
    need_b1_exp_in = (not use_3d_x) and (interpret_mode or not sharded_moe_in)

    moe_outer_refs = [next(it) for _ in range(step_c_n_moe_outer)]
    w_pre_pair_buf = None if (split_b2_rpad or defer_b2_weights) else next(it)
    s_buf = next(it)
    next_in_vmem = None if scoped_2s_l2 else next(it)
    mate_recv = None if alias_mate_recv else next(it)
    if interpret_mode:
        send_half = next(it)
        own_half = next(it)
    elif scoped_2s_l2:
        send_half = own_half = None
    else:
        send_half = next_in_vmem.at[:, pl.ds(0, half)]
        own_half = next_in_vmem.at[:, pl.ds(half, half)]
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
    stitched_outer = [
        None if flg else next(o_it_init) for flg in step_c_moe_is_scope1
    ]
    msc_outer = _unpack_muse_sparse_scratch(
        iter(stitched_outer),
        ep=world_size,
        scale_block=scale_block,
        num_replicas=num_replicas,
        return_sharded=sharded_moe_in,
        cfg=cfg,
    )

    # Unpack outer semaphores (exact match to b1_moe_b2_kernel._unpack_sems)
    w_pre_sem = next(it)
    w_router_sem = next(it)
    s_in_sem = next(it)
    s_out_sem = next(it)
    if sharded_moe_in or world_size == 8:
        w_post_sem = next(it)
        w_qkv_sem = next(it)
        w_gate_sem = next(it)
    else:
        w_post_sem, w_qkv_sem, w_gate_sem = w_pre_sem, w_router_sem, s_in_sem
    c1a_send = next(it)
    c1a_recv = next(it)
    rs1_send = next(it)
    rs1_recv = next(it)
    if use_xy:
        rs2_send = next(it)
        rs2_recv = next(it)
    else:
        rs2_send, rs2_recv = rs1_send, rs1_recv
    rs3_send, rs3_recv = rs1_send, rs1_recv
    if sharded_moe_in or world_size == 8:
        c1c_send = next(it)
        c1c_recv = next(it)
        pre_send = next(it)
        pre_recv = next(it)
        ag_exp_d2d_send = next(it)
        ag_exp_d2d_recv = next(it)
        ag_exp_recv = next(it)
        ag_log_recv = next(it)
    else:
        c1c_send, c1c_recv = c1a_send, c1a_recv
        pre_send, pre_recv = rs1_send, rs1_recv
        ag_exp_d2d_send, ag_exp_d2d_recv = c1a_send, c1a_recv
        ag_exp_recv = msc_outer["fan_send_sem"].at[pl.ds(0, n_chips - 1)]
        ag_log_recv = next(it)
    if msc_outer["rs_pair_ssem"] is not None:
        ag_exp_send = msc_outer["rs_pair_ssem"]
        ag_log_send = msc_outer["rs_chip_ssem"]
    else:
        ag_exp_send = next(it)
        ag_log_send = next(it)

    if interpret_mode:
        w_post_outer, w_qkv_outer, w_gate_outer = next(it), next(it), next(it)
        w_pre_core_buf = w_pre_pair_buf
        wo_buf_outer = None
        w_mode_eff = cfg.weight_mode
    else:
        w_mode_eff = (
            "stream3"
            if (cfg.weight_mode == "stream3_k2" and (_H // scale_block) < 16)
            else cfg.weight_mode
        )
        if split_b2_rpad or defer_b2_weights:
            w_pre_core_buf = w_qkv_outer = w_gate_outer = None
            w_post_outer = _alias_w_post_buf(msc_outer["w1_buf"], w_mode=w_mode_eff)
        else:
            w_pre_core_buf = (
                w_pre_pair_buf
                if w_pre_pair_buf.shape[1] == pre_pair_cols
                else w_pre_pair_buf.at[:, pl.ds(0, pre_pair_cols)]
            )
            w_post_outer, w_qkv_outer, w_gate_outer = _alias_b2_weights(
                msc_outer["w1_buf"],
                w_pre_pair_buf,
                w_mode=w_mode_eff,
                qkv_cols=qkv_cols,
                gate_cols=gate_cols,
            )
        wo_buf_outer = (
            _alias_wo_from_w1_outer(
                msc_outer["w1_buf"], o_in=o_in, half=half, is_tp2_wo=is_tp2_wo
            )
            if msc_outer["w1_buf"].shape == (2, 512, 4096)
            else None
        )

    max_slots = max(rpa_cfg_a.num_slots, rpa_cfg_b.num_slots)
    written_cnt_smem_ref = next(it)
    if world_size == 16:
        rpad_bkv_sems_max = msc_outer["rs_pair_ssem"].at[pl.ds(0, max_slots)]
    else:
        rpad_bkv_sems_max = next(it)
    quest_dma_sem = _unpack_rpad_quest_sem(
        it,
        msc_outer,
        world_size=world_size,
        rpa_num_slots=max_slots,
        rpa_skip_kv_write=True,
        has_quest=(has_quest_a or has_quest_b),
        quest_sem_slots=max(
            _quest_n_kmm_slots(rpa_cfg_a) if has_quest_a else 0,
            _quest_n_kmm_slots(rpa_cfg_b) if has_quest_b else 0,
        ),
    )
    any_pg_hbm = (pg_stride_a > 0) or (pg_stride_b > 0)
    pg_hbm_buf = next(it) if any_pg_hbm else None
    pg_hbm_meta = next(it) if any_pg_hbm else None
    pg_hbm_sem = next(it) if any_pg_hbm else None
    vecs_vmem = next(it)
    rpad_q_outer = next(it) if split_b2_rpad else None
    rpad_gate_outer = next(it) if split_b2_rpad else None
    if outer_2s_l2:
        next_in_vmem = next(it)
    if final_norm_only_b:
        out_gated_ref = next(it)
    scoped_b2_ni = scoped_2s_l2 and (not outer_2s_l2)
    v_shared = _slice_step_c_vecs_f32(
        vecs_vmem,
        pre_cols=pre_pair_cols,
        post_cols=lay_a["w_post_hbm"].shape[1],
        qkv_cols=qkv_cols,
        gate_cols=gate_cols,
    )

    own_c0 = pl.multiple_of(side * half, 128)
    other_c0 = pl.multiple_of(other_side * half, 128)

    qkv_vmem_slice = mate_recv.at[:, pl.ds(0, qkv_cols)]
    # Keep ts1 mate_tok_slice disjoint from both next_in_vmem (in_AG target) and my_pair_bf16
    # (mate_post_shard op_pd2d target) as well as moe_full_slice (mate_recv[:r_pair]).
    mate_tok_slice = (
        mate_recv.at[pl.ds(r_pair, rows_per_rank), :]
        if sharded_moe_in
        else b2_scalar_dummy_post
    )
    moe_full_slice = mate_recv.at[pl.ds(0, r_pair), :]
    use_chip_pair_moe = bool(
        chip_pair_moe
        and (not sharded_moe_in)
        and (r_pair == 8)
        and (rows_per_rank == 4)
        and use_3d_x
        and (not interpret_mode)
    )

    if sharded_moe_in:
        moe_dst_vmem = moe_sh_vmem
    elif use_chip_pair_moe:
        moe_dst_vmem = moe_full_slice
    elif use_3d_x:
        moe_dst_vmem = (
            moe_rep_vmem if (interpret_mode or scoped_2s_l2) else next_in_vmem.at[:, pl.ds(0, 4096)]
        )
    else:
        moe_dst_vmem = None

    def _run_layer(
        lay: dict,
        *,
        gated_src,
        gated_dst,
        kv_merged_dst,
        has_rope: bool,
        k_scale: float,
        v_scale: float,
        rpa_sm_scale: float,
        rpa_sw: int | None,
        rpa_k_scale: float,
        rpa_v_scale: float,
        rpa_out_norm_eps: float,
        rpa_cfg,
        rpa_one_blk: bool,
        rpa_grp_vec: bool,
        rpa_short_cfg,
        rpa_short_cap: int,
        scope2_shapes: tuple,
        skip_s_load: bool,
        skip_s_store: bool,
        prestarted_wo: bool,
        next_lay_wo_hbm=None,
        next_lay_vecs_hbm=None,
        is_fnorm: bool = False,
        rpa_has_quest: bool = False,
        rpa_quest_smem_base: int = 0,
        k_summary_hbm=None,
        rpa_pg_stride: int = 0,
    ) -> None:
        v = v_shared
        bkv_sems = (
            rpad_bkv_sems_max
            if rpa_cfg.num_slots == max_slots
            else rpad_bkv_sems_max.at[pl.ds(0, rpa_cfg.num_slots)]
        )

        def _run_b2_call(
            rpad_q_dst,
            rpad_gate_dst,
            w_qkv_buf,
            w_gate_buf,
            *,
            after_qkv_fn,
            during_in_ici_fn,
            during_in_ici_early: bool,
            next_in_ref=None,
        ) -> None:
            eff_next_in = next_in_vmem if next_in_ref is None else next_in_ref
            _run_chip_b2_vmem_core(
                stream_chip_hbm,
                moe_dst_vmem,
                lay["w_post_hbm"],
                v["s_post"],
                v["post_ff_gain"],
                v["pf_alpha"],
                v["pf_beta"],
                v["next_in_gain"],
                lay["w_qkv_hbm"],
                v["next_s_qkv"],
                lay["w_gate_hbm"],
                v["next_s_gate"],
                cos_sin_ref if has_rope else None,
                out_stream_chip_hbm,
                rpad_q_dst,
                kv_merged_dst,
                rpad_gate_dst,
                w_post_outer,
                w_qkv_buf,
                w_gate_buf,
                s_buf,
                ffn_pair_buf,
                eff_next_in,
                qkv_vmem_slice,
                mate_tok_slice,
                moe_full_slice,
                b2_scalar_dummy_post,
                my_pair_bf16,
                recv_pair_bf16,
                ffn_pair_buf,
                b2_scalar_dummy_cols,
                exp_3d_buf,
                w_post_sem,
                w_qkv_sem,
                w_gate_sem,
                s_in_sem,
                s_out_sem,
                c1a_send,
                c1a_recv,
                ag_log_send,
                ag_log_recv,
                ag_exp_d2d_send,
                ag_exp_d2d_recv,
                pre_send,
                pre_recv,
                ag_exp_send,
                ag_exp_recv,
                ag_log_send,
                ag_log_recv,
                c1c_send,
                c1c_recv,
                world_size=world_size,
                sharded_moe_in=sharded_moe_in,
                post_ff_eps=post_ff_eps,
                post_ff_scale_input=post_ff_scale_input,
                next_in_eps=next_in_eps,
                next_in_scale_input=next_in_scale_input,
                fuse_qkv_epi=True,
                qkv_norm_eps=qkv_norm_eps,
                query_scale=query_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                has_rope=has_rope,
                interpret_mode=interpret_mode,
                skip_barrier_signal=(not scoped_b2_ni),
                skip_barrier_wait=(not scoped_b2_ni),
                skip_stream_load=True,
                skip_stream_store=skip_s_store,
                prestarted_w_post_dma=True,
                prestarted_w_qkv_dma=(not defer_b2_weights),
                prestarted_w_gate_dma=(not defer_b2_weights),
                gate_dst_ref=rpad_gate_dst,
                after_qkv_epi_fn=after_qkv_fn,
                defer_stream_store_wait=(not skip_s_store),
                during_in_ici_fn=during_in_ici_fn,
                during_in_ici_early=during_in_ici_early,
                **(
                    {"next_in_fp8_act_scale": next_in_fp8_act_scale}
                    if next_in_fp8_act_scale is not None
                    else {}
                ),
            )

        def _scope1(*s1_refs) -> None:
            moe_s1 = list(s1_refs[:step_c_n_moe_scope1])
            b1_s1 = s1_refs[step_c_n_moe_scope1 : step_c_n_moe_scope1 + step_c_n_b1_scope1]
            b1_i_s1 = s1_refs[step_c_n_moe_scope1 + step_c_n_b1_scope1 :]
            if split_b2_rpad:
                w_pre_s1 = b1_i_s1[-1]
                w_pre_core_s1 = (
                    w_pre_s1
                    if w_pre_s1.shape[1] == pre_pair_cols
                    else w_pre_s1.at[:, pl.ds(0, pre_pair_cols)]
                )
                _, w_qkv_s1, w_gate_s1 = _alias_b2_weights(
                    msc_outer["w1_buf"],
                    w_pre_s1,
                    w_mode=w_mode_eff,
                    qkv_cols=qkv_cols,
                    gate_cols=gate_cols,
                )
            elif defer_b2_weights:
                w_pre_core_s1 = b1_i_s1[-1]
                w_qkv_s1 = w_gate_s1 = None
            else:
                w_pre_core_s1 = w_pre_core_buf
                w_qkv_s1 = w_qkv_outer
                w_gate_s1 = w_gate_outer

            o_it = iter(moe_outer_refs)
            s1_it = iter(moe_s1)
            stitched = [next(s1_it) if flg else next(o_it) for flg in step_c_moe_is_scope1]
            msc = _unpack_muse_sparse_scratch(
                iter(stitched),
                ep=world_size,
                scale_block=scale_block,
                num_replicas=num_replicas,
                return_sharded=sharded_moe_in,
                cfg=cfg,
            )
            if scoped_2s_l2 and (not interpret_mode):
                b1_ni_s1 = b1_s1[-1]
                b1_s1_core = b1_s1[:-1]
                s1_send_half = b1_ni_s1.at[:, pl.ds(0, half)]
                s1_own_half = b1_ni_s1.at[:, pl.ds(half, half)]
            else:
                b1_s1_core = b1_s1
                s1_send_half = send_half
                s1_own_half = own_half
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
            (
                rs1_a, rs1_b, rs2_a, rs2_b, sq_pa, rtr_pair, pre_my, pre_mate, sq_pre, logits_vmem
            ) = b1_ephem
            if use_3d_x:
                expert_in_vmem = None
            elif (not interpret_mode) and sharded_moe_in:
                expert_in_vmem = next_in_vmem.at[:, pl.ds(0, 4096)]
            else:
                expert_in_vmem = exp_in_s1
            if interpret_mode:
                wo_buf = b1_i_s1[0]
            elif prestarted_wo and (wo_buf_outer is not None):
                wo_buf = wo_buf_outer
            elif is_tp2_wo:
                wo_buf = _alias_wo_from_w1_outer(
                    msc["w1_buf"], o_in=o_in, half=half, is_tp2_wo=True
                )
            else:
                wo_buf = _alias_wo_buf(
                    msc["w1_buf"], msc["w2_buf"], w_mode=msc["w_mode"], o_in=o_in, half=half
                )

            plan_holder = []

            def _during_ag_exp_ici() -> None:
                plan_holder.append(
                    plan_and_prime_muse_sparse_from_vmem(
                        me,
                        logits_vmem,
                        lay["bias_ref"],
                        v["post_exp_norm"],
                        lay["w1_u32"],
                        lay["s1_ref"],
                        lay["w2_u32"],
                        lay["s2_ref"],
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
                        rep_w1_u32=lay["rep_w1_u32"],
                        rep_s1_ref=lay["rep_s1_ref"],
                        rep_w2_u32=lay["rep_w2_u32"],
                        rep_s2_ref=lay["rep_s2_ref"],
                        replica_meta_ref=lay["rep_meta_ref"],
                        owner_load_smem=msc["owner_load_smem"],
                        moved_flag_smem=msc["moved_flag_smem"],
                        local_suppress_smem=msc["local_suppress_smem"],
                        holder_slot_expert_smem=msc["holder_slot_expert_smem"],
                        holder_cand_smem=msc["holder_cand_smem"],
                        spec_slot_ref=lay["spec_slot_ref"],
                        free_params_ref=lay["free_params_ref"],
                        ep=world_size,
                        batch_size=rows,
                        scale_block=scale_block,
                        num_replicas=num_replicas,
                        replica_cost_mode=replica_cost_mode,
                        cfg=cfg,
                        zero_and_pack=(r_pair == 8),
                        **_plan_valid_tokens_kw(lay, rows),
                    )
                )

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

            b1_extra = {"prestarted_wo_dma": True} if prestarted_wo else {}
            b1_core_fn(
                stream_chip_hbm,
                gated_src,
                lay["wo_hbm"],
                v["wo_scale"],
                v["pa_alpha"],
                v["pa_beta"],
                v["pre_ff_gain"],
                lay["w_pre_hbm"],
                v["w_pre_scale"],
                lay["w_rtr_hbm"],
                v["pre_exp_gain"],
                out_stream_chip_hbm,
                logits_vmem,
                None if use_3d_x else expert_in_vmem,
                wo_buf,
                w_pre_core_s1,
                w_router_buf,
                s_buf,
                s1_send_half,
                mate_recv,
                s1_own_half,
                rs1_a,
                rs1_b,
                rs2_a,
                rs2_b,
                my_pair_bf16,
                recv_pair_bf16,
                sq_pa,
                ffn_pair_buf,
                rtr_pair,
                pre_my,
                pre_mate,
                sq_pre,
                exp_3d_buf,
                msc["w1_sem"],
                w_pre_sem,
                w_router_sem,
                s_in_sem,
                s_out_sem,
                c1a_send,
                c1a_recv,
                rs1_send,
                rs1_recv,
                rs2_send,
                rs2_recv,
                rs3_send,
                rs3_recv,
                c1c_send,
                c1c_recv,
                pre_send,
                pre_recv,
                ag_exp_send,
                ag_exp_recv,
                ag_exp_d2d_send,
                ag_exp_d2d_recv,
                ag_log_send,
                ag_log_recv,
                world_size=world_size,
                pa_eps=pa_eps,
                pre_ff_eps=pre_ff_eps,
                pre_ff_scale_input=pre_ff_scale_input,
                router_multiplier=router_multiplier,
                pre_exp_eps=pre_exp_eps,
                pre_exp_scale_input=pre_exp_scale_input,
                skip_barrier_signal=False,
                skip_barrier_wait=False,
                skip_stream_load=skip_s_load,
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
                **b1_extra,
            )

            def _on_experts_done() -> None:
                pltpu.make_async_copy(lay["w_post_hbm"], w_post_outer, w_post_sem.at[0]).start()
                if (not defer_b2_weights) and (not is_fnorm):
                    pltpu.make_async_copy(lay["w_qkv_hbm"], w_qkv_s1, w_qkv_sem.at[0]).start()
                    pltpu.make_async_copy(lay["w_gate_hbm"], w_gate_s1, w_gate_sem.at[0]).start()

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
                output_ref=(moe_dst_vmem if moe_dst_vmem is not None else expert_in_vmem),
                ep=world_size,
                batch_size=rows,
                scale_block=scale_block,
                return_sharded=sharded_moe_in,
                return_chip_pair=use_chip_pair_moe,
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
            if split_b2_rpad and (not is_fnorm):
                if scoped_2s_l2:
                    pl.run_scoped(
                        lambda ni_s1: _run_b2_call(
                            rpad_q_outer,
                            rpad_gate_outer,
                            w_qkv_s1,
                            w_gate_s1,
                            after_qkv_fn=None,
                            during_in_ici_fn=None,
                            during_in_ici_early=False,
                            next_in_ref=ni_s1,
                        ),
                        *b2_next_in_shape,
                    )
                else:
                    _run_b2_call(
                        rpad_q_outer,
                        rpad_gate_outer,
                        w_qkv_s1,
                        w_gate_s1,
                        after_qkv_fn=None,
                        during_in_ici_fn=None,
                        during_in_ici_early=False,
                    )

        pl.run_scoped(_scope1, *step_c_scope1_shapes)

        if is_fnorm:
            def _scope2_fnorm(*fn_refs) -> None:
                (out_hidden_vmem,) = fn_refs
                _signal_barrier(me, world_size)
                _run_chip_sharded_post_fast_core(
                    moe_dst_vmem,
                    w_post_outer,
                    v["s_post"],
                    s_buf,
                    v["post_ff_gain"],
                    v["pf_alpha"],
                    v["pf_beta"],
                    v["next_in_gain"],
                    ffn_pair_buf,
                    mate_tok_slice,
                    moe_full_slice,
                    b2_scalar_dummy_post,
                    my_pair_bf16,
                    recv_pair_bf16,
                    ffn_pair_buf,
                    b2_scalar_dummy_cols,
                    w_post_sem,
                    s_in_sem,
                    c1a_send,
                    c1a_recv,
                    ag_log_send,
                    ag_log_recv,
                    pre_send,
                    pre_recv,
                    ag_exp_send,
                    ag_exp_recv,
                    me=me,
                    world_size=world_size,
                    sharded_moe_in=sharded_moe_in,
                    post_ff_eps=post_ff_eps,
                    post_ff_scale_input=post_ff_scale_input,
                    next_in_eps=final_eps_b,
                    next_in_scale_input=final_scale_input_b,
                    round_stream_bf16_for_norm=True,
                    on_stream_updated_fn=None,
                    tok_d2d2_send=ag_exp_d2d_send,
                    tok_d2d2_recv=ag_exp_d2d_recv,
                    out_next_full_ref=(out_hidden_vmem if r_pair >= 16 else None),
                    skip_barrier_wait=False,
                    skip_stream_load=True,
                )
                eff_l61_s, eff_l61_r = ag_log_send, ag_log_recv
                if (
                    world_size == 8
                    and r_pair >= 32
                    and ag_exp_send is not ag_log_send
                    and ag_exp_recv is not ag_log_recv
                    and min(int(ag_log_send.shape[0]), int(ag_log_recv.shape[0])) < 5
                    and int(ag_exp_send.shape[0]) >= 2
                    and int(ag_exp_recv.shape[0]) >= 2
                ):
                    eff_l61_s = _CombinedSemSeq([ag_log_send.at[0], ag_log_send.at[1], ag_log_send.at[2], ag_exp_send.at[0], ag_exp_send.at[1]])
                    eff_l61_r = _CombinedSemSeq([ag_log_recv.at[0], ag_log_recv.at[1], ag_log_recv.at[2], ag_exp_recv.at[0], ag_exp_recv.at[1]])
                _ag_chip_sharded_half_col_xor1(
                    ffn_pair_buf if r_pair == 8 else None,
                    out_hidden_vmem,
                    eff_l61_s,
                    eff_l61_r,
                    c1c_send,
                    c1c_recv,
                    me=me,
                    world_size=world_size,
                    ag_3d_buf=(exp_3d_buf if r_pair == 8 else None),
                    r_pair_in=r_pair,
                    copy_local_from_pair=(r_pair == 8),
                )
                _cp_h = pltpu.make_async_copy(out_hidden_vmem, out_hidden_ref, s_out_sem.at[0])
                _cp_h.start()
                _cp_h.wait()

            pl.run_scoped(_scope2_fnorm, *scope2_fnorm_shapes)
            return

        short_meta_smem = (
            written_cnt_smem_ref.at[pl.ds(rpa_short_meta_off, 4)]
            if rpa_short_cfg is not None
            else None
        )
        has_init_sv_lay = bool(
            getattr(rpa_cfg, "hoist_new_kv", False)
            or rpa_grp_vec
            or (rpa_short_cfg is not None)
        )
        use_bkv_in_ici = (
            (not rpa_kv_pack_dense2 or rpa_grp_vec)
            and (world_size != 16 or rpa_cfg.num_slots <= 4)
            and not (world_size == 8 and r_pair >= 32 and rpa_short_cfg is not None)
        )

        def _finish_rpad(
            rpad_q_vmem,
            rpad_gate_vmem,
            bkv_vmem_ref,
            state_vmem_ref,
            o_vmem_ref,
            kv_write_vmem_ref,
            init_sv_vmem_ref,
            pre_state,
            quest_refs=(None, None, None),
        ) -> None:
            # Overlap Layer B's critical-path wo (4..8 MiB) & packed vecs (~328 KiB) DMAs with Layer A's RPAd!
            if next_lay_vecs_hbm is not None:
                pltpu.make_async_copy(next_lay_vecs_hbm, vecs_vmem, s_out_sem.at[0]).start()
            if (
                next_lay_wo_hbm is not None
                and prestart_wo
                and (wo_buf_outer is not None)
                and (not interpret_mode)
            ):
                _start_wo_prestart_dma(
                    next_lay_wo_hbm,
                    wo_buf_outer,
                    msc_outer["w1_sem"],
                    own_c0=own_c0,
                    other_c0=other_c0,
                    half=half,
                    is_tp2_wo=is_tp2_wo,
                )

            if rpa_kv_pack_bd4:
                _q_roll_bd4_inplace(rpad_q_vmem, interpret_mode=interpret_mode)
                q_for_rpa = rpad_q_vmem
            elif world_size == 16:
                q_for_rpa = rpad_q_vmem.at[:, pl.ds(0, 8), :]
            else:
                q_for_rpa = rpad_q_vmem

            _run_rpad_vmem_maybe_short(
                kv_lens_ref=kv_lens_ref,
                page_indices_ref=lay["page_indices_ref"],
                cu_q_lens_ref=cu_q_lens_ref,
                cu_kv_lens_ref=cu_kv_lens_ref,
                distribution_ref=lay["distribution_ref"],
                q_vmem_ref=q_for_rpa,
                kv_merged_vmem_ref=kv_merged_dst,
                gate_vmem_ref=rpad_gate_vmem,
                kv_cache_hbm_ref=lay["kv_cache_hbm"],
                o_out_vmem_ref=gated_dst,
                updated_kv_cache_hbm_ref=None,
                bkv_vmem_ref=bkv_vmem_ref,
                state_vmem_ref=state_vmem_ref,
                o_vmem_ref=o_vmem_ref,
                kv_write_vmem_ref=kv_write_vmem_ref,
                init_sv_vmem_ref=init_sv_vmem_ref,
                written_cnt_smem_ref=written_cnt_smem_ref,
                bkv_sems=bkv_sems,
                cache_write_sem=None,
                sm_scale=rpa_sm_scale,
                sliding_window=rpa_sw,
                k_scale=rpa_k_scale,
                v_scale=rpa_v_scale,
                cfg=rpa_cfg,
                one_block_per_seq=rpa_one_blk,
                out_norm_eps=rpa_out_norm_eps,
                kv_pack_dense2=rpa_kv_pack_dense2,
                kv_pack_bd4=rpa_kv_pack_bd4,
                interpret_mode=interpret_mode,
                prestarted_bkv_state=pre_state,
                use_grp_vec=rpa_grp_vec,
                skip_kv_write=True,
                short_cfg=rpa_short_cfg,
                short_meta_smem=short_meta_smem,
                k_summary_hbm_ref=k_summary_hbm,
                quest_kmm_vmem_ref=quest_refs[0],
                quest_sc_vmem_ref=quest_refs[1],
                quest_words_vmem_ref=quest_refs[2],
                quest_dma_sem=quest_dma_sem,
                quest_smem_base=rpa_quest_smem_base,
                **_pg_hbm_call_kw(rpa_pg_stride, pg_hbm_buf, pg_hbm_meta, pg_hbm_sem),
            )
            if next_lay_vecs_hbm is not None:
                pltpu.make_async_copy(next_lay_vecs_hbm, vecs_vmem, s_out_sem.at[0]).wait()
            if not skip_s_store:
                _dma_wait(out_stream_chip_hbm, s_out_sem.at[0])

        if defer_b2_weights:
            def _scope2_defer(*s2_shared) -> None:
                rpad_q_vmem, rpad_gate_vmem, bkv_vmem_ref = s2_shared

                def _b2_inner(*b2w_refs):
                    w_qkv_s2, w_gate_s2 = b2w_refs[0], b2w_refs[1]
                    ni_s2 = b2w_refs[2] if scoped_b2_ni else None
                    pre_holder = []

                    def _start_bkv() -> None:
                        pre_holder.append(
                            _prepare_rpad_dmas_maybe_short(
                                kv_lens_ref=kv_lens_ref,
                                page_indices_ref=lay["page_indices_ref"],
                                cu_q_lens_ref=cu_q_lens_ref,
                                cu_kv_lens_ref=cu_kv_lens_ref,
                                distribution_ref=lay["distribution_ref"],
                                kv_cache_hbm_ref=lay["kv_cache_hbm"],
                                bkv_vmem_ref=bkv_vmem_ref,
                                bkv_sems=bkv_sems,
                                sliding_window=rpa_sw,
                                cfg=rpa_cfg,
                                one_block_per_seq=rpa_one_blk,
                                kv_pack_dense2=rpa_kv_pack_dense2,
                                kv_pack_bd4=rpa_kv_pack_bd4,
                                interpret_mode=interpret_mode,
                                b_tokens=rows,
                                init_sv_vmem_ref=(bkv_vmem_ref if has_init_sv_lay else None),
                                use_grp_vec=rpa_grp_vec,
                                short_cfg=rpa_short_cfg,
                                short_cap_tokens=rpa_short_cap,
                                short_meta_smem=short_meta_smem,
                                skip_kv_write=True,
                            )
                        )

                    _run_b2_call(
                        rpad_q_vmem,
                        rpad_gate_vmem,
                        w_qkv_s2,
                        w_gate_s2,
                        after_qkv_fn=None if use_bkv_in_ici else _start_bkv,
                        during_in_ici_fn=_start_bkv if use_bkv_in_ici else None,
                        during_in_ici_early=(use_bkv_in_ici and world_size == 16 and r_pair >= 16),
                        next_in_ref=ni_s2,
                    )
                    return pre_holder[0]

                pre_state = pl.run_scoped(_b2_inner, *b2_weight_shapes)

                def _rpad_inner(*rpad_tail_refs) -> None:
                    r_it = iter(rpad_tail_refs)
                    state_vmem_ref = next(r_it)
                    o_vmem_ref = next(r_it)
                    init_sv_vmem_ref = next(r_it) if has_init_sv_lay else None
                    quest_refs = _unpack_rpad_quest_refs(r_it, has_quest=rpa_has_quest)
                    _finish_rpad(
                        rpad_q_vmem,
                        rpad_gate_vmem,
                        bkv_vmem_ref,
                        state_vmem_ref,
                        o_vmem_ref,
                        None,
                        init_sv_vmem_ref,
                        pre_state,
                        quest_refs,
                    )

                pl.run_scoped(_rpad_inner, *scope2_shapes[3:])

            pl.run_scoped(_scope2_defer, *scope2_shapes[:3])
        else:
            def _scope2(*s2_refs) -> None:
                if split_b2_rpad and (not is_fnorm):
                    s2_it = iter(s2_refs)
                    rpad_q_vmem = rpad_q_outer
                    rpad_gate_vmem = rpad_gate_outer
                    bkv_vmem_ref = next(s2_it)
                    state_vmem_ref = next(s2_it)
                    o_vmem_ref = next(s2_it)
                    kv_write_vmem_ref = None
                    init_sv_vmem_ref = next(s2_it) if has_init_sv_lay else None
                    quest_refs = _unpack_rpad_quest_refs(s2_it, has_quest=rpa_has_quest)
                else:
                    ni_s2 = s2_refs[-1] if scoped_b2_ni else None
                    s2_core = s2_refs[:-1] if scoped_b2_ni else s2_refs
                    s2_iter = iter(s2_core)
                    (
                        rpad_q_vmem,
                        _,
                        rpad_gate_vmem,
                        bkv_vmem_ref,
                        state_vmem_ref,
                        o_vmem_ref,
                        kv_write_vmem_ref,
                        init_sv_vmem_ref,
                    ) = _unpack_rpad_scope_refs(
                        s2_iter,
                        rpa_skip_kv_write=True,
                        rpa_kv_pack_dense2=rpa_kv_pack_dense2,
                        rpa_kv_pack_bd4=rpa_kv_pack_bd4,
                        rpa_cfg=rpa_cfg,
                        rpa_use_grp_vec=rpa_grp_vec,
                        has_short_full=(rpa_short_cfg is not None),
                    )
                    quest_refs = _unpack_rpad_quest_refs(s2_iter, has_quest=rpa_has_quest)
                pre_holder = []

                def _start_bkv() -> None:
                    pre_holder.append(
                        _prepare_rpad_dmas_maybe_short(
                            kv_lens_ref=kv_lens_ref,
                            page_indices_ref=lay["page_indices_ref"],
                            cu_q_lens_ref=cu_q_lens_ref,
                            cu_kv_lens_ref=cu_kv_lens_ref,
                            distribution_ref=lay["distribution_ref"],
                            kv_cache_hbm_ref=lay["kv_cache_hbm"],
                            bkv_vmem_ref=bkv_vmem_ref,
                            bkv_sems=bkv_sems,
                            sliding_window=rpa_sw,
                            cfg=rpa_cfg,
                            one_block_per_seq=rpa_one_blk,
                            kv_pack_dense2=rpa_kv_pack_dense2,
                            kv_pack_bd4=rpa_kv_pack_bd4,
                            interpret_mode=interpret_mode,
                            b_tokens=rows,
                            init_sv_vmem_ref=init_sv_vmem_ref,
                            use_grp_vec=rpa_grp_vec,
                            short_cfg=rpa_short_cfg,
                            short_cap_tokens=rpa_short_cap,
                            short_meta_smem=short_meta_smem,
                            skip_kv_write=True,
                        )
                    )

                if split_b2_rpad and (not is_fnorm):
                    _start_bkv()
                else:
                    _run_b2_call(
                        rpad_q_vmem,
                        rpad_gate_vmem,
                        w_qkv_outer,
                        w_gate_outer,
                        after_qkv_fn=None if use_bkv_in_ici else _start_bkv,
                        during_in_ici_fn=_start_bkv if use_bkv_in_ici else None,
                        during_in_ici_early=(use_bkv_in_ici and world_size == 16 and r_pair >= 16),
                        next_in_ref=ni_s2,
                    )

                _finish_rpad(
                    rpad_q_vmem,
                    rpad_gate_vmem,
                    bkv_vmem_ref,
                    state_vmem_ref,
                    o_vmem_ref,
                    kv_write_vmem_ref,
                    init_sv_vmem_ref,
                    pre_holder[0],
                    quest_refs,
                )

            pl.run_scoped(_scope2, *scope2_shapes)

    use_pre_wo_a = bool(prestart_wo_a and (wo_buf_outer is not None) and (not interpret_mode))
    pltpu.make_async_copy(lay_a["vecs_hbm"], vecs_vmem, s_out_sem.at[0]).start()
    if use_pre_wo_a:
        _start_wo_prestart_dma(
            lay_a["wo_hbm"],
            wo_buf_outer,
            msc_outer["w1_sem"],
            own_c0=own_c0,
            other_c0=other_c0,
            half=half,
            is_tp2_wo=is_tp2_wo,
        )
    pltpu.make_async_copy(lay_a["vecs_hbm"], vecs_vmem, s_out_sem.at[0]).wait()
    _run_layer(
        lay_a,
        gated_src=gated_in_ref,
        gated_dst=out_gated_ref,
        kv_merged_dst=out_kv_merged_a,
        has_rope=has_rope_a,
        k_scale=k_scale_a,
        v_scale=v_scale_a,
        rpa_sm_scale=rpa_sm_scale_a,
        rpa_sw=rpa_sliding_window_a,
        rpa_k_scale=rpa_k_scale_a,
        rpa_v_scale=rpa_v_scale_a,
        rpa_out_norm_eps=rpa_out_norm_eps_a,
        rpa_cfg=rpa_cfg_a,
        rpa_one_blk=rpa_one_blk_a,
        rpa_grp_vec=rpa_grp_vec_a,
        rpa_short_cfg=rpa_short_cfg_a,
        rpa_short_cap=rpa_short_cap_a,
        scope2_shapes=step_c_scope2_shapes_a,
        skip_s_load=False,
        skip_s_store=True,
        prestarted_wo=use_pre_wo_a,
        next_lay_wo_hbm=lay_b["wo_hbm"],
        next_lay_vecs_hbm=lay_b["vecs_hbm"],
        rpa_has_quest=has_quest_a,
        rpa_quest_smem_base=quest_smem_base_a,
        k_summary_hbm=k_summary_a_hbm,
        rpa_pg_stride=pg_stride_a,
    )
    _run_layer(
        lay_b,
        gated_src=out_gated_ref,
        gated_dst=out_gated_ref,
        kv_merged_dst=out_kv_merged_b,
        has_rope=has_rope_b,
        k_scale=k_scale_b,
        v_scale=v_scale_b,
        rpa_sm_scale=rpa_sm_scale_b,
        rpa_sw=rpa_sliding_window_b,
        rpa_k_scale=rpa_k_scale_b,
        rpa_v_scale=rpa_v_scale_b,
        rpa_out_norm_eps=rpa_out_norm_eps_b,
        rpa_cfg=rpa_cfg_b,
        rpa_one_blk=rpa_one_blk_b,
        rpa_grp_vec=rpa_grp_vec_b,
        rpa_short_cfg=rpa_short_cfg_b,
        rpa_short_cap=rpa_short_cap_b,
        scope2_shapes=(() if final_norm_only_b else step_c_scope2_shapes_b),
        skip_s_load=True,
        skip_s_store=final_norm_only_b,
        prestarted_wo=(prestart_wo and (wo_buf_outer is not None) and (not interpret_mode)),
        next_lay_wo_hbm=None,
        next_lay_vecs_hbm=None,
        is_fnorm=final_norm_only_b,
        rpa_has_quest=has_quest_b,
        rpa_quest_smem_base=quest_smem_base_b,
        k_summary_hbm=k_summary_b_hbm,
        rpa_pg_stride=pg_stride_b,
    )


def _k2_chip_sharded_3scope_kernel(
    *all_refs,
    world_size: int,
    rows: int,
    o_in: int,
    scale_block: int,
    num_replicas: int,
    sharded_moe_in: bool,
    replica_cost_mode: str,
    ep_axis_name: str,
    has_spec_slot: bool,
    has_free_params: bool,
    has_hetero_b_meta: bool,
    has_rope_a: bool,
    has_rope_b: bool,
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
    qkv_norm_eps: float,
    query_scale: float,
    k_scale_a: float,
    v_scale_a: float,
    k_scale_b: float,
    v_scale_b: float,
    rpa_sm_scale_a: float,
    rpa_sliding_window_a: int | None,
    rpa_k_scale_a: float,
    rpa_v_scale_a: float,
    rpa_out_norm_eps_a: float,
    rpa_cfg_a,
    rpa_one_blk_a: bool,
    rpa_grp_vec_a: bool,
    rpa_short_cfg_a,
    rpa_short_cap_a: int,
    rpa_sm_scale_b: float,
    rpa_sliding_window_b: int | None,
    rpa_k_scale_b: float,
    rpa_v_scale_b: float,
    rpa_out_norm_eps_b: float,
    rpa_cfg_b,
    rpa_one_blk_b: bool,
    rpa_grp_vec_b: bool,
    rpa_short_cfg_b,
    rpa_short_cap_b: int,
    rpa_short_meta_off: int,
    rpa_kv_pack_dense2: bool,
    rpa_kv_pack_bd4: bool,
    cfg: SparseDecodeConfig,
    interpret_mode: bool,
    step_b3_moe_scope_tier: tuple[int, ...],
    step_b3_n_moe_outer: int,
    step_b3_s12_shapes: tuple,
    step_b3_scope1_shapes: tuple,
    step_b3_scope2_shapes: tuple,
    step_b3_scope3_shapes: tuple,
    step_b3_hoist_w_pre: bool,
    step_b3_hoist_w_gate: bool,
    step_c_scope2_shapes_a: tuple,
    step_c_scope2_shapes_b: tuple,
    split_b2_rpad_a: bool,
    split_b2_rpad_b: bool,
    prestart_wo: bool,
    prestart_wo_a: bool,
    b1_core_fn,
    pre_exp_fp8_act_scale: float | None = None,
    pre_exp_fp4_act_scale: float | None = None,
    next_in_fp8_act_scale: float | None = None,
    outer_b2_nobar: bool = False,
    alias_b3_s3_moe_in_ffn: bool = False,
    alias_b3_s1_in_w1: bool = False,
    alias_b3_s1_tp8_b512: bool = False,
    step_b3_scope3_fnorm_shapes: tuple = (),
    final_norm_only_b: bool = False,
    final_eps_b: float = 1e-5,
    final_scale_input_b: bool = False,
    has_quest_a: bool = False,
    has_quest_b: bool = False,
    quest_smem_base_a: int = 0,
    quest_smem_base_b: int = 0,
    chip_pair_moe: bool = True,
    compact_imem: bool = False,
    pg_stride_a: int = 0,
    pg_stride_b: int = 0,
    cs_in_hbm: bool = False,
) -> None:
    """Pallas TPU kernel body for chip-sharded 3-scope K=2 Step (c) (``B = 256``)."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    b1_compact_kw = (
        {"compact_imem": True}
        if (compact_imem and ("compact_imem" in inspect.signature(b1_core_fn).parameters))
        else {}
    )
    b2_compact_kw = (
        {"compact_imem": True}
        if (
            compact_imem
            and ("compact_imem" in inspect.signature(_run_chip_b2_vmem_core).parameters)
        )
        else {}
    )

    it = iter(all_refs)
    rank_smem = next(it)
    rep_meta_a = next(it) if num_replicas > 0 else None
    rep_meta_b = next(it) if num_replicas > 0 else None
    spec_slot_a = next(it) if has_spec_slot else None
    spec_slot_b = next(it) if has_spec_slot else None
    fp_a = next(it) if has_free_params else None
    fp_b = next(it) if has_free_params else None
    kv_lens_ref = next(it)
    page_indices_a = next(it) if pg_stride_a <= 0 else None
    page_indices_b = next(it) if pg_stride_b <= 0 else None
    cu_q_lens_ref = next(it)
    cu_kv_lens_ref = next(it)
    dist_a = next(it)
    dist_b = next(it) if has_hetero_b_meta else dist_a

    stream_chip_hbm = next(it)
    gated_in_ref = next(it)
    cos_sin_ref = next(it) if (has_rope_a or has_rope_b) else None
    me = rank_smem[0]
    side = me & jnp.int32(1)
    other_side = jnp.int32(1) - side

    def _unpack_layer(rep_meta, spec_slot, fp_ref, pg_ref, dist_ref):
        wo_hbm = next(it)
        w_pre_hbm = next(it)
        w_rtr_hbm = next(it)
        bias_ref = next(it)
        w1_ref = next(it)
        s1_ref = next(it)
        w2_ref = next(it)
        s2_ref = next(it)
        w_post_hbm = next(it)
        w_qkv_hbm = next(it)
        w_gate_hbm = next(it)
        vecs_ref = next(it)
        kv_cache_hbm = next(it)
        w_pre_cols_eff = w_pre_hbm.shape[1] // 2 if w_pre_hbm.shape[1] == _H else w_pre_hbm.shape[1]
        w_pre_hbm = _slice_pair_hbm_ref(w_pre_hbm, pair_cols=w_pre_cols_eff, side=side)
        w_post_cols_eff = w_post_hbm.shape[1] // 2 if w_post_hbm.shape[1] == 2 * _H else w_post_hbm.shape[1]
        w_post_hbm = _slice_pair_hbm_ref(w_post_hbm, pair_cols=w_post_cols_eff, side=side)
        if num_replicas > 0:
            rw1 = next(it)
            rs1 = next(it)
            rw2 = next(it)
            rs2 = next(it)
            rw1_u32 = rw1 if rw1.dtype == jnp.uint32 else rw1.bitcast(jnp.uint32)
            rw2_u32 = rw2 if rw2.dtype == jnp.uint32 else rw2.bitcast(jnp.uint32)
        else:
            rw1_u32 = rs1 = rw2_u32 = rs2 = None
        w1_u32 = w1_ref if w1_ref.dtype == jnp.uint32 else w1_ref.bitcast(jnp.uint32)
        w2_u32 = w2_ref if w2_ref.dtype == jnp.uint32 else w2_ref.bitcast(jnp.uint32)
        return dict(
            wo_hbm=wo_hbm,
            w_pre_hbm=w_pre_hbm,
            w_rtr_hbm=w_rtr_hbm,
            bias_ref=bias_ref,
            w1_u32=w1_u32,
            s1_ref=s1_ref,
            w2_u32=w2_u32,
            s2_ref=s2_ref,
            w_post_hbm=w_post_hbm,
            w_qkv_hbm=w_qkv_hbm,
            w_gate_hbm=w_gate_hbm,
            vecs_hbm=vecs_ref,
            kv_cache_hbm=kv_cache_hbm,
            rep_w1_u32=rw1_u32,
            rep_s1_ref=rs1,
            rep_w2_u32=rw2_u32,
            rep_s2_ref=rs2,
            rep_meta_ref=rep_meta,
            spec_slot_ref=spec_slot,
            free_params_ref=fp_ref,
            page_indices_ref=pg_ref,
            distribution_ref=dist_ref,
        )

    lay_a = _unpack_layer(rep_meta_a, spec_slot_a, fp_a, page_indices_a, dist_a)
    lay_b = _unpack_layer(rep_meta_b, spec_slot_b, fp_b, page_indices_b, dist_b)
    k_summary_a_hbm = next(it) if has_quest_a else None
    k_summary_b_hbm = next(it) if has_quest_b else None
    if pg_stride_a > 0:
        lay_a["page_indices_ref"] = next(it)
    if pg_stride_b > 0:
        lay_b["page_indices_ref"] = next(it)

    if final_norm_only_b:
        out_hidden_ref = next(it)
        out_stream_chip_hbm = out_hidden_ref
        out_kv_merged_a = next(it)
        out_gated_ref = None
        out_kv_merged_b = None
    else:
        out_hidden_ref = None
        out_stream_chip_hbm = next(it)
        out_gated_ref = next(it)
        out_kv_merged_a = next(it)
        out_kv_merged_b = next(it)

    n_chips = world_size // 2
    r_pair = stream_chip_hbm.shape[0]
    rows_per_rank = rows // world_size
    half = 4096
    is_tp2_wo = (2 * lay_a["wo_hbm"].shape[1]) == (2 * half)
    use_xy = world_size == 8 and r_pair >= 16
    pre_pair_cols = lay_a["w_pre_hbm"].shape[1]
    qkv_cols = lay_a["w_qkv_hbm"].shape[1]
    gate_cols = lay_a["w_gate_hbm"].shape[1]

    moe_outer_refs = [next(it) for _ in range(step_b3_n_moe_outer)]
    w_pre_outer = next(it) if step_b3_hoist_w_pre else None
    s_buf = next(it)
    moe_sh_vmem = next(it) if sharded_moe_in else None
    b2_scalar_dummy_post = next(it)
    b2_scalar_dummy_cols = next(it)

    o_it_init = iter(moe_outer_refs)
    stitched_outer = [
        next(o_it_init) if tier == 0 else None for tier in step_b3_moe_scope_tier
    ]
    msc_outer = _unpack_muse_sparse_scratch(
        iter(stitched_outer),
        ep=world_size,
        scale_block=scale_block,
        num_replicas=num_replicas,
        return_sharded=sharded_moe_in,
        cfg=cfg,
    )

    # Unpack outer semaphores (exact match to b1_moe_b2_kernel._unpack_sems)
    w_pre_sem = next(it)
    w_router_sem = next(it)
    s_in_sem = next(it)
    s_out_sem = next(it)
    if sharded_moe_in or world_size == 8:
        w_post_sem = next(it)
        w_qkv_sem = next(it)
        w_gate_sem = next(it)
    else:
        w_post_sem, w_qkv_sem, w_gate_sem = w_pre_sem, w_router_sem, s_in_sem
    c1a_send = next(it)
    c1a_recv = next(it)
    rs1_send = next(it)
    rs1_recv = next(it)
    if use_xy:
        rs2_send = next(it)
        rs2_recv = next(it)
    else:
        rs2_send, rs2_recv = rs1_send, rs1_recv
    rs3_send, rs3_recv = rs1_send, rs1_recv
    if sharded_moe_in or world_size == 8:
        c1c_send = next(it)
        c1c_recv = next(it)
        pre_send = next(it)
        pre_recv = next(it)
        ag_exp_d2d_send = next(it)
        ag_exp_d2d_recv = next(it)
        ag_exp_recv = next(it)
        ag_log_recv = next(it)
    else:
        c1c_send, c1c_recv = c1a_send, c1a_recv
        pre_send, pre_recv = rs1_send, rs1_recv
        ag_exp_d2d_send, ag_exp_d2d_recv = c1a_send, c1a_recv
        ag_exp_recv = msc_outer["fan_send_sem"].at[pl.ds(0, n_chips - 1)]
        ag_log_recv = next(it)
    if msc_outer["rs_pair_ssem"] is not None:
        ag_exp_send = msc_outer["rs_pair_ssem"]
        ag_log_send = msc_outer["rs_chip_ssem"]
    else:
        ag_exp_send = next(it)
        ag_log_send = next(it)

    if interpret_mode:
        w_post_outer = next(it)
        wo_buf_outer = None
    else:
        w_post_outer = _alias_w_post_buf(msc_outer["w1_buf"], w_mode=msc_outer["w_mode"])
        wo_buf_outer = (
            _alias_wo_from_w1_outer(
                msc_outer["w1_buf"], o_in=o_in, half=half, is_tp2_wo=is_tp2_wo
            )
            if msc_outer["w1_buf"].shape == (2, 512, 4096)
            else None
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

    max_slots = max(rpa_cfg_a.num_slots, rpa_cfg_b.num_slots)
    written_cnt_smem_ref = next(it)
    if world_size == 16:
        rpad_bkv_sems_max = msc_outer["rs_pair_ssem"].at[pl.ds(0, max_slots)]
    else:
        rpad_bkv_sems_max = next(it)
    quest_dma_sem = _unpack_rpad_quest_sem(
        it,
        msc_outer,
        world_size=world_size,
        rpa_num_slots=max_slots,
        rpa_skip_kv_write=True,
        has_quest=(has_quest_a or has_quest_b),
        quest_sem_slots=max(
            _quest_n_kmm_slots(rpa_cfg_a) if has_quest_a else 0,
            _quest_n_kmm_slots(rpa_cfg_b) if has_quest_b else 0,
        ),
    )
    any_pg_hbm = (pg_stride_a > 0) or (pg_stride_b > 0)
    pg_hbm_buf = next(it) if any_pg_hbm else None
    pg_hbm_meta = next(it) if any_pg_hbm else None
    pg_hbm_sem = next(it) if any_pg_hbm else None
    vecs_vmem = next(it)
    outer_b2_next_in = next(it) if outer_b2_nobar else None
    outer_b2_mate_tok = next(it) if outer_b2_nobar else None
    outer_b2_recv_pair = next(it) if outer_b2_nobar else None
    if final_norm_only_b:
        out_gated_ref = next(it)
    v_shared = _slice_step_c_vecs_f32(
        vecs_vmem,
        pre_cols=pre_pair_cols,
        post_cols=lay_a["w_post_hbm"].shape[1],
        qkv_cols=qkv_cols,
        gate_cols=gate_cols,
    )

    own_c0 = pl.multiple_of(side * half, 128)
    other_c0 = pl.multiple_of(other_side * half, 128)

    def _unpack_b3_s3_base(s3_it):
        if outer_b2_nobar:
            next_in_vmem = outer_b2_next_in
            qkv_vmem_b2 = next(s3_it)
            moe_full_b2 = next(s3_it)
            mate_tok_b2 = outer_b2_mate_tok
            my_pair_bf16 = next(s3_it)
            recv_pair_bf16 = outer_b2_recv_pair
            ffn_pair_buf = next(s3_it)
        elif alias_b3_s3_moe_in_ffn:
            next_in_vmem = next(s3_it)
            qkv_vmem_b2 = next(s3_it)
            my_pair_bf16 = next(s3_it)
            recv_pair_bf16 = next(s3_it)
            ffn_pair_buf = next(s3_it)
            moe_full_b2 = ffn_pair_buf.at[:, pl.ds(0, half)]
            mate_tok_b2 = ffn_pair_buf.at[:, pl.ds(half, half)]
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
        cos_sin_s3 = next(s3_it) if cs_in_hbm else None
        return (
            next_in_vmem,
            qkv_vmem_b2,
            moe_full_b2,
            mate_tok_b2,
            my_pair_bf16,
            recv_pair_bf16,
            ffn_pair_buf,
            None,
            w_qkv_buf,
            w_gate_buf,
            cos_sin_s3,
        )

    def _run_layer_b3(
        lay: dict,
        *,
        gated_src,
        gated_dst,
        kv_merged_dst,
        has_rope: bool,
        k_scale: float,
        v_scale: float,
        rpa_sm_scale: float,
        rpa_sw: int | None,
        rpa_k_scale: float,
        rpa_v_scale: float,
        rpa_out_norm_eps: float,
        rpa_cfg,
        rpa_one_blk: bool,
        rpa_grp_vec: bool,
        rpa_short_cfg,
        rpa_short_cap: int,
        scope2_shapes: tuple,
        split_b2_rpad_lay: bool,
        skip_s_load: bool,
        skip_s_store: bool,
        prestarted_wo: bool,
        next_lay_wo_hbm=None,
        next_lay_vecs_hbm=None,
        is_fnorm: bool = False,
        rpa_has_quest: bool = False,
        rpa_quest_smem_base: int = 0,
        k_summary_hbm=None,
        rpa_pg_stride: int = 0,
    ) -> None:
        v = v_shared
        bkv_sems = (
            rpad_bkv_sems_max
            if rpa_cfg.num_slots == max_slots
            else rpad_bkv_sems_max.at[pl.ds(0, rpa_cfg.num_slots)]
        )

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
                if alias_b3_s1_tp8_b512:
                    w2_bf = msc_s12["w2_buf"].bitcast(jnp.bfloat16)
                    own_half = w2_bf.at[pl.ds(0, 2 * r_pair), :]
                    send_half = next(s1_it)
                    mate_recv = next(s1_it)
                    rs1_a_s1 = rs1_b_s1 = rs2_a_s1 = rs2_b_recv = own_half
                    my_pair_bf16 = w2_bf.at[pl.ds(3 * r_pair, r_pair), :]
                    recv_pair_bf16 = next(s1_it)
                elif alias_b3_s1_in_w1:
                    w1_bf = msc_s12["w1_buf"].at[1].bitcast(jnp.bfloat16)
                    if is_tp2_wo:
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
                    rs2_b_recv = next(s1_it)
                    my_pair_bf16 = next(s1_it)
                    recv_pair_bf16 = next(s1_it)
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
                pre_my_half = (
                    msc_s12["w2_buf"]
                    .bitcast(jnp.bfloat16)
                    .at[pl.ds(2 * r_pair, r_pair), pl.ds(0, pre_pair_cols)]
                    if alias_b3_s1_tp8_b512
                    else next(s1_it)
                )
                pre_mate_half = next(s1_it)
                sq_pair_pre_buf = sq_pair_pa_buf if (not interpret_mode and r_pair != 8) else next(s1_it)
                use_pre_wo = prestarted_wo and (wo_buf_outer is not None) and (not interpret_mode)
                wo_buf = (
                    next(s1_it)
                    if interpret_mode
                    else (
                        wo_buf_outer
                        if use_pre_wo
                        else (
                            _alias_wo_from_w1_outer(
                                msc_s12["w1_buf"], o_in=o_in, half=half, is_tp2_wo=True
                            )
                            if is_tp2_wo
                            else _alias_wo_buf(
                                msc_s12["w1_buf"],
                                msc_s12["w2_buf"],
                                w_mode=msc_s12["w_mode"],
                                o_in=o_in,
                                half=half,
                            )
                        )
                    )
                )

                def _during_ag_exp_ici_b3() -> None:
                    plan_holder_b3.append(
                        plan_and_prime_muse_sparse_from_vmem(
                            me,
                            logits_vmem,
                            lay["bias_ref"],
                            v["post_exp_norm"],
                            lay["w1_u32"],
                            lay["s1_ref"],
                            lay["w2_u32"],
                            lay["s2_ref"],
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
                            rep_w1_u32=lay["rep_w1_u32"],
                            rep_s1_ref=lay["rep_s1_ref"],
                            rep_w2_u32=lay["rep_w2_u32"],
                            rep_s2_ref=lay["rep_s2_ref"],
                            replica_meta_ref=lay["rep_meta_ref"],
                            owner_load_smem=msc_s12["owner_load_smem"],
                            moved_flag_smem=msc_s12["moved_flag_smem"],
                            local_suppress_smem=msc_s12["local_suppress_smem"],
                            holder_slot_expert_smem=msc_s12["holder_slot_expert_smem"],
                            holder_cand_smem=msc_s12["holder_cand_smem"],
                            spec_slot_ref=lay["spec_slot_ref"],
                            free_params_ref=lay["free_params_ref"],
                            ep=world_size,
                            batch_size=rows,
                            scale_block=scale_block,
                            num_replicas=num_replicas,
                            replica_cost_mode=replica_cost_mode,
                            cfg=cfg,
                            zero_and_pack=False,
                            **_plan_valid_tokens_kw(lay, rows),
                        )
                    )

                b1_extra = {"prestarted_wo_dma": True} if use_pre_wo else {}
                b1_core_fn(
                    stream_chip_hbm,
                    gated_src,
                    lay["wo_hbm"],
                    v["wo_scale"],
                    v["pa_alpha"],
                    v["pa_beta"],
                    v["pre_ff_gain"],
                    lay["w_pre_hbm"],
                    v["w_pre_scale"],
                    lay["w_rtr_hbm"],
                    v["pre_exp_gain"],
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
                    w_pre_sem,
                    w_router_sem,
                    s_in_sem,
                    s_out_sem,
                    c1a_send,
                    c1a_recv,
                    rs1_send,
                    rs1_recv,
                    rs2_send,
                    rs2_recv,
                    rs3_send,
                    rs3_recv,
                    c1c_send,
                    c1c_recv,
                    pre_send,
                    pre_recv,
                    ag_exp_send,
                    ag_exp_recv,
                    ag_exp_d2d_send,
                    ag_exp_d2d_recv,
                    ag_log_send,
                    ag_log_recv,
                    world_size=world_size,
                    pa_eps=pa_eps,
                    pre_ff_eps=pre_ff_eps,
                    pre_ff_scale_input=pre_ff_scale_input,
                    router_multiplier=router_multiplier,
                    pre_exp_eps=pre_exp_eps,
                    pre_exp_scale_input=pre_exp_scale_input,
                    skip_barrier_signal=False,
                    skip_barrier_wait=False,
                    skip_stream_load=skip_s_load,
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
                        {"pre_exp_fp4_act_scale": pre_exp_fp4_act_scale}
                        if pre_exp_fp4_act_scale is not None
                        else (
                            {"pre_exp_fp8_act_scale": pre_exp_fp8_act_scale}
                            if pre_exp_fp8_act_scale is not None
                            else {}
                        )
                    ),
                    **b1_extra,
                    **b1_compact_kw,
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
                pltpu.make_async_copy(lay["w_post_hbm"], w_post_outer, w_post_sem.at[0]).start()
                if (not is_fnorm) and step_b3_hoist_w_pre:
                    pltpu.make_async_copy(lay["w_qkv_hbm"], w_qkv_outer, w_qkv_sem.at[0]).start()
                if (not is_fnorm) and step_b3_hoist_w_gate:
                    pltpu.make_async_copy(lay["w_gate_hbm"], w_gate_outer, w_gate_sem.at[0]).start()
                # Defer Scope-2 cross-chip barrier wait until right before MoE RS so both
                # zero_and_pack, local experts, and Scope-3 HBM DMA launches overlap any skew
                # while keeping wait_entry_barrier=False (preserves pipe_pair_cast).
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
                        {
                            "x_3d_fp4_scale": pre_exp_fp4_act_scale,
                            "x_3d_fp4_gain_ref": v["pre_exp_gain"],
                        }
                        if pre_exp_fp4_act_scale is not None
                        else (
                            {"x_3d_fp8_scale": pre_exp_fp8_act_scale}
                            if pre_exp_fp8_act_scale is not None
                            else {}
                        )
                    ),
                )

            pl.run_scoped(_run_b3_scope2, *step_b3_scope2_shapes)

        pl.run_scoped(_run_b3_s12, *step_b3_s12_shapes)

        if is_fnorm:
            def _run_b3_scope3_fnorm(*fn_refs) -> None:
                moe_full_b2, mate_tok_b2, my_pair_bf16, recv_pair_bf16, ffn_pair_buf, out_hidden_vmem = fn_refs
                _signal_barrier(me, world_size)
                _run_chip_sharded_post_fast_core(
                    moe_sh_vmem,
                    w_post_outer,
                    v["s_post"],
                    s_buf,
                    v["post_ff_gain"],
                    v["pf_alpha"],
                    v["pf_beta"],
                    v["next_in_gain"],
                    ffn_pair_buf,
                    mate_tok_b2.at[pl.ds(0, rows_per_rank), :],
                    moe_full_b2,
                    b2_scalar_dummy_post,
                    my_pair_bf16,
                    recv_pair_bf16,
                    ffn_pair_buf,
                    b2_scalar_dummy_cols,
                    w_post_sem,
                    s_in_sem,
                    c1a_send,
                    c1a_recv,
                    ag_log_send,
                    ag_log_recv,
                    pre_send,
                    pre_recv,
                    ag_exp_send,
                    ag_exp_recv,
                    me=me,
                    world_size=world_size,
                    sharded_moe_in=sharded_moe_in,
                    post_ff_eps=post_ff_eps,
                    post_ff_scale_input=post_ff_scale_input,
                    next_in_eps=final_eps_b,
                    next_in_scale_input=final_scale_input_b,
                    round_stream_bf16_for_norm=True,
                    on_stream_updated_fn=None,
                    tok_d2d2_send=ag_exp_d2d_send,
                    tok_d2d2_recv=ag_exp_d2d_recv,
                    out_next_full_ref=(out_hidden_vmem if r_pair >= 16 else None),
                    skip_barrier_wait=False,
                    skip_stream_load=True,
                )
                eff_l61_s, eff_l61_r = ag_log_send, ag_log_recv
                if (
                    world_size == 8
                    and r_pair >= 32
                    and ag_exp_send is not ag_log_send
                    and ag_exp_recv is not ag_log_recv
                    and min(int(ag_log_send.shape[0]), int(ag_log_recv.shape[0])) < 5
                    and int(ag_exp_send.shape[0]) >= 2
                    and int(ag_exp_recv.shape[0]) >= 2
                ):
                    eff_l61_s = _CombinedSemSeq([ag_log_send.at[0], ag_log_send.at[1], ag_log_send.at[2], ag_exp_send.at[0], ag_exp_send.at[1]])
                    eff_l61_r = _CombinedSemSeq([ag_log_recv.at[0], ag_log_recv.at[1], ag_log_recv.at[2], ag_exp_recv.at[0], ag_exp_recv.at[1]])
                _ag_chip_sharded_half_col_xor1(
                    ffn_pair_buf if r_pair == 8 else None,
                    out_hidden_vmem,
                    eff_l61_s,
                    eff_l61_r,
                    c1c_send,
                    c1c_recv,
                    me=me,
                    world_size=world_size,
                    ag_3d_buf=None,
                    r_pair_in=r_pair,
                    copy_local_from_pair=(r_pair == 8),
                )
                _cp_h = pltpu.make_async_copy(out_hidden_vmem, out_hidden_ref, s_out_sem.at[0])
                _cp_h.start()
                _cp_h.wait()

            pl.run_scoped(_run_b3_scope3_fnorm, *step_b3_scope3_fnorm_shapes)
            return

        def _run_b2_b3_call(
            s3_base: tuple,
            rpad_q_dst,
            rpad_gate_dst,
            *,
            after_qkv_fn,
            during_in_ici_fn,
            during_in_ici_early: bool,
        ) -> None:
            (
                next_in_vmem,
                qkv_vmem_b2,
                moe_full_b2,
                mate_tok_b2,
                my_pair_bf16,
                recv_pair_bf16,
                ffn_pair_buf,
                exp_3d_buf,
                w_qkv_buf,
                w_gate_buf,
                cos_sin_s3,
            ) = s3_base
            if cs_in_hbm and has_rope:
                cs_dma = pltpu.make_async_copy(cos_sin_ref, cos_sin_s3, s_in_sem.at[0])
                cs_dma.start()
                cs_dma.wait()
            eff_cs_b2 = (cos_sin_s3 if cs_in_hbm else cos_sin_ref) if has_rope else None
            _run_chip_b2_vmem_core(
                stream_chip_hbm,
                moe_sh_vmem,
                lay["w_post_hbm"],
                v["s_post"],
                v["post_ff_gain"],
                v["pf_alpha"],
                v["pf_beta"],
                v["next_in_gain"],
                lay["w_qkv_hbm"],
                v["next_s_qkv"],
                lay["w_gate_hbm"],
                v["next_s_gate"],
                eff_cs_b2,
                out_stream_chip_hbm,
                rpad_q_dst,
                kv_merged_dst,
                rpad_gate_dst,
                w_post_outer,
                w_qkv_buf,
                w_gate_buf,
                s_buf,
                ffn_pair_buf,
                next_in_vmem,
                qkv_vmem_b2,
                mate_tok_b2.at[pl.ds(0, rows_per_rank), :],
                moe_full_b2,
                b2_scalar_dummy_post,
                my_pair_bf16,
                recv_pair_bf16,
                ffn_pair_buf,
                b2_scalar_dummy_cols,
                exp_3d_buf,
                w_post_sem,
                w_qkv_sem,
                w_gate_sem,
                s_in_sem,
                s_out_sem,
                c1a_send,
                c1a_recv,
                ag_log_send,
                ag_log_recv,
                ag_exp_d2d_send,
                ag_exp_d2d_recv,
                pre_send,
                pre_recv,
                ag_exp_send,
                ag_exp_recv,
                ag_log_send,
                ag_log_recv,
                c1c_send,
                c1c_recv,
                world_size=world_size,
                sharded_moe_in=sharded_moe_in,
                post_ff_eps=post_ff_eps,
                post_ff_scale_input=post_ff_scale_input,
                next_in_eps=next_in_eps,
                next_in_scale_input=next_in_scale_input,
                fuse_qkv_epi=True,
                qkv_norm_eps=qkv_norm_eps,
                query_scale=query_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                has_rope=has_rope,
                interpret_mode=interpret_mode,
                skip_barrier_signal=outer_b2_nobar,
                skip_barrier_wait=outer_b2_nobar,
                skip_stream_load=True,
                skip_stream_store=skip_s_store,
                prestarted_w_post_dma=True,
                prestarted_w_qkv_dma=step_b3_hoist_w_pre,
                prestarted_w_gate_dma=step_b3_hoist_w_gate,
                gate_dst_ref=rpad_gate_dst,
                after_qkv_epi_fn=after_qkv_fn,
                defer_stream_store_wait=(not skip_s_store),
                during_in_ici_fn=during_in_ici_fn,
                during_in_ici_early=during_in_ici_early,
                **(
                    {"next_in_fp8_act_scale": next_in_fp8_act_scale}
                    if next_in_fp8_act_scale is not None
                    else {}
                ),
                **b2_compact_kw,
            )

        def _finish_rpad_and_prestarts(
            rpad_q_vmem,
            rpad_gate_vmem,
            bkv_vmem_ref,
            state_vmem_ref,
            o_vmem_ref,
            kv_write_vmem_ref,
            init_sv_vmem_ref,
            pre_state,
            quest_refs=(None, None, None),
        ) -> None:
            if next_lay_vecs_hbm is not None:
                pltpu.make_async_copy(next_lay_vecs_hbm, vecs_vmem, s_out_sem.at[0]).start()
            if (
                next_lay_wo_hbm is not None
                and prestart_wo
                and wo_buf_outer is not None
                and (not interpret_mode)
            ):
                _start_wo_prestart_dma(
                    next_lay_wo_hbm,
                    wo_buf_outer,
                    msc_outer["w1_sem"],
                    own_c0=own_c0,
                    other_c0=other_c0,
                    half=half,
                    is_tp2_wo=is_tp2_wo,
                )

            if rpa_kv_pack_bd4:
                _q_roll_bd4_inplace(rpad_q_vmem, interpret_mode=interpret_mode)
                q_for_rpa = rpad_q_vmem
            elif world_size == 16:
                q_for_rpa = rpad_q_vmem.at[:, pl.ds(0, 8), :]
            else:
                q_for_rpa = rpad_q_vmem

            short_meta_smem = (
                written_cnt_smem_ref.at[pl.ds(rpa_short_meta_off, 4)]
                if rpa_short_cfg is not None
                else None
            )
            _run_rpad_vmem_maybe_short(
                kv_lens_ref=kv_lens_ref,
                page_indices_ref=lay["page_indices_ref"],
                cu_q_lens_ref=cu_q_lens_ref,
                cu_kv_lens_ref=cu_kv_lens_ref,
                distribution_ref=lay["distribution_ref"],
                q_vmem_ref=q_for_rpa,
                kv_merged_vmem_ref=kv_merged_dst,
                gate_vmem_ref=rpad_gate_vmem,
                kv_cache_hbm_ref=lay["kv_cache_hbm"],
                o_out_vmem_ref=gated_dst,
                updated_kv_cache_hbm_ref=None,
                bkv_vmem_ref=bkv_vmem_ref,
                state_vmem_ref=state_vmem_ref,
                o_vmem_ref=o_vmem_ref,
                kv_write_vmem_ref=kv_write_vmem_ref,
                init_sv_vmem_ref=init_sv_vmem_ref,
                written_cnt_smem_ref=written_cnt_smem_ref,
                bkv_sems=bkv_sems,
                cache_write_sem=None,
                sm_scale=rpa_sm_scale,
                sliding_window=rpa_sw,
                k_scale=rpa_k_scale,
                v_scale=rpa_v_scale,
                cfg=rpa_cfg,
                one_block_per_seq=rpa_one_blk,
                out_norm_eps=rpa_out_norm_eps,
                kv_pack_dense2=rpa_kv_pack_dense2,
                kv_pack_bd4=rpa_kv_pack_bd4,
                interpret_mode=interpret_mode,
                prestarted_bkv_state=pre_state,
                use_grp_vec=rpa_grp_vec,
                skip_kv_write=True,
                short_cfg=rpa_short_cfg,
                short_meta_smem=short_meta_smem,
                k_summary_hbm_ref=k_summary_hbm,
                quest_kmm_vmem_ref=quest_refs[0],
                quest_sc_vmem_ref=quest_refs[1],
                quest_words_vmem_ref=quest_refs[2],
                quest_dma_sem=quest_dma_sem,
                quest_smem_base=rpa_quest_smem_base,
                **_pg_hbm_call_kw(rpa_pg_stride, pg_hbm_buf, pg_hbm_meta, pg_hbm_sem),
            )
            if next_lay_vecs_hbm is not None:
                pltpu.make_async_copy(next_lay_vecs_hbm, vecs_vmem, s_out_sem.at[0]).wait()
            if not skip_s_store:
                _dma_wait(out_stream_chip_hbm, s_out_sem.at[0])

        short_meta_smem = (
            written_cnt_smem_ref.at[pl.ds(rpa_short_meta_off, 4)]
            if rpa_short_cfg is not None
            else None
        )
        if split_b2_rpad_lay:
            def _run_b3_split34(*shared_refs) -> None:
                rpad_q_vmem, rpad_gate_vmem = shared_refs

                def _run_b3_b2_only(*b2_refs) -> None:
                    _run_b2_b3_call(
                        _unpack_b3_s3_base(iter(b2_refs)),
                        rpad_q_vmem,
                        rpad_gate_vmem,
                        after_qkv_fn=None,
                        during_in_ici_fn=None,
                        during_in_ici_early=False,
                    )

                pl.run_scoped(_run_b3_b2_only, *step_b3_scope3_shapes)

                def _run_b3_rpad_only(*r_refs) -> None:
                    r_it = iter(r_refs)
                    bkv_vmem_ref = next(r_it)
                    state_vmem_ref = next(r_it)
                    o_vmem_ref = next(r_it)
                    init_sv_vmem_ref = (
                        next(r_it)
                        if (
                            getattr(rpa_cfg, "hoist_new_kv", False)
                            or rpa_grp_vec
                            or (rpa_short_cfg is not None)
                        )
                        else None
                    )
                    quest_refs = _unpack_rpad_quest_refs(r_it, has_quest=rpa_has_quest)
                    pre_state = _prepare_rpad_dmas_maybe_short(
                        kv_lens_ref=kv_lens_ref,
                        page_indices_ref=lay["page_indices_ref"],
                        cu_q_lens_ref=cu_q_lens_ref,
                        cu_kv_lens_ref=cu_kv_lens_ref,
                        distribution_ref=lay["distribution_ref"],
                        kv_cache_hbm_ref=lay["kv_cache_hbm"],
                        bkv_vmem_ref=bkv_vmem_ref,
                        bkv_sems=bkv_sems,
                        sliding_window=rpa_sw,
                        cfg=rpa_cfg,
                        one_block_per_seq=rpa_one_blk,
                        kv_pack_dense2=rpa_kv_pack_dense2,
                        kv_pack_bd4=rpa_kv_pack_bd4,
                        interpret_mode=interpret_mode,
                        b_tokens=rows,
                        init_sv_vmem_ref=init_sv_vmem_ref,
                        use_grp_vec=rpa_grp_vec,
                        short_cfg=rpa_short_cfg,
                        short_cap_tokens=rpa_short_cap,
                        short_meta_smem=short_meta_smem,
                        skip_kv_write=True,
                    )
                    _finish_rpad_and_prestarts(
                        rpad_q_vmem,
                        rpad_gate_vmem,
                        bkv_vmem_ref,
                        state_vmem_ref,
                        o_vmem_ref,
                        None,
                        init_sv_vmem_ref,
                        pre_state,
                        quest_refs,
                    )

                pl.run_scoped(_run_b3_rpad_only, *scope2_shapes[2:])

            pl.run_scoped(_run_b3_split34, *scope2_shapes[:2])
        else:
            # Wave-30 (w46): hold only (rpad_q, rpad_gate, bkv) across _run_b2_inner and defer
            # (state_vmem, o_vmem, init_sv_vmem) into sibling _run_rpad_inner after B2 VMEM is
            # released (-5.1 MiB on TP=8 B=256, -2.55 MiB on TP=16 B=256). On TP=8 3-scope
            # (r_pair>=32), routing _start_bkv to after_qkv_fn avoids _tp8_parallel_xy_ag
            # during_ici_early=True @pl.when hazards while overlapping bkv prefetch with Gate
            # (unlocking unsplit TP=8 B=256 D2 SWA s4_g4: -11.4..-12.0 us/pair, 0-ULP).
            has_init_sv_lay = bool(
                getattr(rpa_cfg, "hoist_new_kv", False)
                or rpa_grp_vec
                or (rpa_short_cfg is not None)
            )

            def _run_b3_scope3(*shared_bkv_refs) -> None:
                rpad_q_vmem, rpad_gate_vmem, bkv_vmem_ref = shared_bkv_refs
                # Wave-46/47 (w62/w63): on TP=8 3-scope (r_pair>=32), enable during_in_ici_fn=_start_bkv
                # when rpa_short_cfg is None (zero @pl.when hazard) for all 512B pairs (-8.02/-7.93
                # us SWA+SWA, -4.10..-4.44 us FUL+SWA, 6/6, 0-ULP), D2 hetero Full+SWA (-3.98..-4.17
                # us, 6/6, 0-ULP), and hoisted D2 SWA+SWA (-1.84/-7.43/-7.90 us, 4/4, 0-ULP; safe now
                # that w63 prestarts all 18 MiB w_qkv+w_gate during MoE RS), keeping short_full and
                # unhoisted D2 SWA+SWA on after_qkv_fn.
                is_hetero_pair = (rpa_sliding_window_a is None) != (rpa_sliding_window_b is None)
                tp8_b3_after_qkv = (
                    world_size == 8
                    and r_pair >= 32
                    and (
                        (rpa_short_cfg is not None)
                        or (
                            rpa_kv_pack_dense2
                            and (not is_hetero_pair)
                            and not (step_b3_hoist_w_pre and step_b3_hoist_w_gate)
                        )
                    )
                )
                use_bkv_in_ici = (
                    (world_size != 16 or rpa_cfg.num_slots <= 4)
                    and not tp8_b3_after_qkv
                )

                def _run_b2_inner(*b2_refs):
                    pre_holder = []

                    def _start_bkv() -> None:
                        pre_holder.append(
                            _prepare_rpad_dmas_maybe_short(
                                kv_lens_ref=kv_lens_ref,
                                page_indices_ref=lay["page_indices_ref"],
                                cu_q_lens_ref=cu_q_lens_ref,
                                cu_kv_lens_ref=cu_kv_lens_ref,
                                distribution_ref=lay["distribution_ref"],
                                kv_cache_hbm_ref=lay["kv_cache_hbm"],
                                bkv_vmem_ref=bkv_vmem_ref,
                                bkv_sems=bkv_sems,
                                sliding_window=rpa_sw,
                                cfg=rpa_cfg,
                                one_block_per_seq=rpa_one_blk,
                                kv_pack_dense2=rpa_kv_pack_dense2,
                                kv_pack_bd4=rpa_kv_pack_bd4,
                                interpret_mode=interpret_mode,
                                b_tokens=rows,
                                init_sv_vmem_ref=(bkv_vmem_ref if has_init_sv_lay else None),
                                use_grp_vec=rpa_grp_vec,
                                short_cfg=rpa_short_cfg,
                                short_cap_tokens=rpa_short_cap,
                                short_meta_smem=short_meta_smem,
                                skip_kv_write=True,
                            )
                        )

                    _run_b2_b3_call(
                        _unpack_b3_s3_base(iter(b2_refs)),
                        rpad_q_vmem,
                        rpad_gate_vmem,
                        after_qkv_fn=None if use_bkv_in_ici else _start_bkv,
                        during_in_ici_fn=_start_bkv if use_bkv_in_ici else None,
                        # Wave-46 (w62): on TP=16 B=256 (r_pair>=32, paired with w59 L2 FP8 &
                        # bridges-w51 d2d2_qkv), keeping during_in_ici_early=False avoids starving
                        # B2 w_qkv/w_gate DMAs (-9.84 us 1k, -4.04 us 8k, -7.10 us SWA+SWA, 0-ULP).
                        during_in_ici_early=(
                            use_bkv_in_ici and world_size == 16 and r_pair >= 16 and rows < 256
                        ),
                    )
                    return pre_holder[0]

                pre_state = pl.run_scoped(_run_b2_inner, *step_b3_scope3_shapes)

                def _run_rpad_inner(*rpad_tail_refs) -> None:
                    r_it = iter(rpad_tail_refs)
                    state_vmem_ref = next(r_it)
                    o_vmem_ref = next(r_it)
                    init_sv_vmem_ref = next(r_it) if has_init_sv_lay else None
                    quest_refs = _unpack_rpad_quest_refs(r_it, has_quest=rpa_has_quest)
                    _finish_rpad_and_prestarts(
                        rpad_q_vmem,
                        rpad_gate_vmem,
                        bkv_vmem_ref,
                        state_vmem_ref,
                        o_vmem_ref,
                        None,
                        init_sv_vmem_ref,
                        pre_state,
                        quest_refs,
                    )

                pl.run_scoped(_run_rpad_inner, *scope2_shapes[3:])

            pl.run_scoped(_run_b3_scope3, *scope2_shapes[:3])

    use_pre_wo_a = bool(prestart_wo_a and (wo_buf_outer is not None) and (not interpret_mode))
    pltpu.make_async_copy(lay_a["vecs_hbm"], vecs_vmem, s_out_sem.at[0]).start()
    pltpu.make_async_copy(gated_in_ref, out_gated_ref, s_in_sem.at[0]).start()
    if use_pre_wo_a:
        _start_wo_prestart_dma(
            lay_a["wo_hbm"],
            wo_buf_outer,
            msc_outer["w1_sem"],
            own_c0=own_c0,
            other_c0=other_c0,
            half=half,
            is_tp2_wo=is_tp2_wo,
        )
    pltpu.make_async_copy(lay_a["vecs_hbm"], vecs_vmem, s_out_sem.at[0]).wait()
    pltpu.make_async_copy(gated_in_ref, out_gated_ref, s_in_sem.at[0]).wait()
    _run_layer_b3(
        lay_a,
        gated_src=out_gated_ref,
        gated_dst=out_gated_ref,
        kv_merged_dst=out_kv_merged_a,
        has_rope=has_rope_a,
        k_scale=k_scale_a,
        v_scale=v_scale_a,
        rpa_sm_scale=rpa_sm_scale_a,
        rpa_sw=rpa_sliding_window_a,
        rpa_k_scale=rpa_k_scale_a,
        rpa_v_scale=rpa_v_scale_a,
        rpa_out_norm_eps=rpa_out_norm_eps_a,
        rpa_cfg=rpa_cfg_a,
        rpa_one_blk=rpa_one_blk_a,
        rpa_grp_vec=rpa_grp_vec_a,
        rpa_short_cfg=rpa_short_cfg_a,
        rpa_short_cap=rpa_short_cap_a,
        scope2_shapes=step_c_scope2_shapes_a,
        split_b2_rpad_lay=split_b2_rpad_a,
        skip_s_load=False,
        skip_s_store=True,
        prestarted_wo=use_pre_wo_a,
        next_lay_wo_hbm=lay_b["wo_hbm"],
        next_lay_vecs_hbm=lay_b["vecs_hbm"],
        rpa_has_quest=has_quest_a,
        rpa_quest_smem_base=quest_smem_base_a,
        k_summary_hbm=k_summary_a_hbm,
        rpa_pg_stride=pg_stride_a,
    )
    _run_layer_b3(
        lay_b,
        gated_src=out_gated_ref,
        gated_dst=out_gated_ref,
        kv_merged_dst=out_kv_merged_b,
        has_rope=has_rope_b,
        k_scale=k_scale_b,
        v_scale=v_scale_b,
        rpa_sm_scale=rpa_sm_scale_b,
        rpa_sw=rpa_sliding_window_b,
        rpa_k_scale=rpa_k_scale_b,
        rpa_v_scale=rpa_v_scale_b,
        rpa_out_norm_eps=rpa_out_norm_eps_b,
        rpa_cfg=rpa_cfg_b,
        rpa_one_blk=rpa_one_blk_b,
        rpa_grp_vec=rpa_grp_vec_b,
        rpa_short_cfg=rpa_short_cfg_b,
        rpa_short_cap=rpa_short_cap_b,
        scope2_shapes=step_c_scope2_shapes_b,
        split_b2_rpad_lay=split_b2_rpad_b,
        skip_s_load=True,
        skip_s_store=final_norm_only_b,
        prestarted_wo=(prestart_wo and (wo_buf_outer is not None) and (not interpret_mode)),
        next_lay_wo_hbm=None,
        next_lay_vecs_hbm=None,
        is_fnorm=final_norm_only_b,
        rpa_has_quest=has_quest_b,
        rpa_quest_smem_base=quest_smem_base_b,
        k_summary_hbm=k_summary_b_hbm,
        rpa_pg_stride=pg_stride_b,
    )


def b1_moe_b2_rpad_k2_chip_sharded_jax(
    rank: jax.Array,
    stream_chip: jax.Array,
    gated_attn: jax.Array,
    kv_lens: jax.Array,
    page_indices_a: jax.Array,
    cu_q_lens: jax.Array,
    cu_kv_lens: jax.Array,
    distribution_a: jax.Array,
    # Layer A weights (13 tensors: 11 HBM weights/KV + bias_2d + packed vecs_f32)
    wo_a: jax.Array,
    w_pre_a: jax.Array,
    w_rtr_a: jax.Array,
    bias_a: jax.Array,
    w1_a: jax.Array,
    s1_a: jax.Array,
    w2_a: jax.Array,
    s2_a: jax.Array,
    w_post_a: jax.Array,
    w_qkv_a: jax.Array,
    w_gate_a: jax.Array,
    vecs_f32_a: jax.Array,
    kv_cache_a: jax.Array,
    # Layer B weights (13 tensors)
    wo_b: jax.Array,
    w_pre_b: jax.Array,
    w_rtr_b: jax.Array,
    bias_b: jax.Array,
    w1_b: jax.Array,
    s1_b: jax.Array,
    w2_b: jax.Array,
    s2_b: jax.Array,
    w_post_b: jax.Array,
    w_qkv_b: jax.Array,
    w_gate_b: jax.Array,
    vecs_f32_b: jax.Array,
    kv_cache_b: jax.Array,
    # Optional shared / per-layer inputs
    cos_sin_step: jax.Array | None = None,
    page_indices_b: jax.Array | None = None,
    distribution_b: jax.Array | None = None,
    rep_w1_a: jax.Array | None = None,
    rep_s1_a: jax.Array | None = None,
    rep_w2_a: jax.Array | None = None,
    rep_s2_a: jax.Array | None = None,
    replica_meta_a: jax.Array | None = None,
    rep_w1_b: jax.Array | None = None,
    rep_s1_b: jax.Array | None = None,
    rep_w2_b: jax.Array | None = None,
    rep_s2_b: jax.Array | None = None,
    replica_meta_b: jax.Array | None = None,
    spec_home_slot_a: jax.Array | None = None,
    spec_home_slot_b: jax.Array | None = None,
    free_params_a: jax.Array | None = None,
    free_params_b: jax.Array | None = None,
    layer_idx_a: jax.Array | None = None,
    layer_idx_b: jax.Array | None = None,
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
    has_rope_a: bool = True,
    has_rope_b: bool = True,
    k_scale_a: float = 1.0,
    v_scale_a: float = 1.0,
    k_scale_b: float = 1.0,
    v_scale_b: float = 1.0,
    rpa_sm_scale_a: float = 1.0,
    rpa_sliding_window_a: int | None = None,
    rpa_k_scale_a: float = 1.0,
    rpa_v_scale_a: float = 1.0,
    rpa_out_norm_eps_a: float = 1e-5,
    rpa_mode_str_a: str | None = None,
    rpa_sm_scale_b: float = 1.0,
    rpa_sliding_window_b: int | None = None,
    rpa_k_scale_b: float = 1.0,
    rpa_v_scale_b: float = 1.0,
    rpa_out_norm_eps_b: float = 1e-5,
    rpa_mode_str_b: str | None = None,
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
    replica_cost_mode: str = "active",
    ep_axis_name: str = "model",
    config: SparseDecodeConfig | None = None,
    collective_id: int = _W8_CID_BASE + 70,
    interpret: bool = False,
    allow_large_b: bool | None = None,
    prestart_wo: bool | None = None,
    prestart_wo_a: bool | None = None,
    short_full_cap: int | None = None,
    b1_core_fn=None,
    defer_b2_weights: bool | None = None,
    pre_exp_fp8_act_scale: float | None = None,
    pre_exp_fp4_act_scale: float | None = None,
    next_in_fp8_act_scale: float | None = None,
    final_norm_only_b: bool = False,
    final_eps_b: float = 1e-5,
    final_scale_input_b: bool = False,
    k_summary_a: jax.Array | None = None,
    k_summary_b: jax.Array | None = None,
    chip_pair_moe: bool = True,
):
    """Fused K=2 chip-sharded Step (c) superkernel (2-scope ``B<=128``, 3-scope ``B=256``)."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    if kv_pack_bd4:
        if world_size != 16:
            raise ValueError(f"K=2 Step (c) kv_pack_bd4 requires world_size=16, got {world_size}")
        kv_pack_dense2 = False
    if pre_exp_fp4_act_scale is not None:
        fp4_val = float(pre_exp_fp4_act_scale)
        if fp4_val < 0.0 or fp4_val > 6.0:
            raise ValueError(
                f"pre_exp_fp4_act_scale must be in [0, 6.0], got {fp4_val}"
            )
        if (
            fp4_val > 0.0
            and pre_exp_fp8_act_scale is not None
            and float(pre_exp_fp8_act_scale) > 0.0
        ):
            raise ValueError(
                "Cannot specify both pre_exp_fp8_act_scale and pre_exp_fp4_act_scale > 0"
            )
    rows, o_in = gated_attn.shape

    eff_b1_core = _run_chip_b1_vmem_core if b1_core_fn is None else b1_core_fn
    b1_sig_params = inspect.signature(eff_b1_core).parameters
    b1_supports_wo = (
        _CHIP_B1_SUPPORTS_PRESTARTED_WO
        if b1_core_fn is None
        else ("prestarted_wo_dma" in b1_sig_params)
    )
    b1_supports_fp8 = "pre_exp_fp8_act_scale" in b1_sig_params
    b1_supports_fp4 = "pre_exp_fp4_act_scale" in b1_sig_params
    moe_supports_fp4 = (
        "x_3d_fp4_scale" in inspect.signature(run_muse_sparse_experts_and_rs_from_vmem).parameters
    )
    eff_prestart_wo = b1_supports_wo if prestart_wo is None else (bool(prestart_wo) and b1_supports_wo)
    eff_prestart_wo_a = (
        b1_supports_wo if prestart_wo_a is None else (bool(prestart_wo_a) and b1_supports_wo)
    )

    # Reuse _prepare_chip_b1_moe_b2_setup with dummy 1D slices of vecs_f32_a for exact 2-scope scratches.
    raw_pre_cols = int(w_pre_a.shape[1])
    pre_cols = raw_pre_cols // 2 if raw_pre_cols == _H else raw_pre_cols
    raw_post_cols = int(w_post_a.shape[1])
    post_cols = raw_post_cols // 2 if raw_post_cols == 2 * _H else raw_post_cols
    qkv_cols = int(w_qkv_a.shape[1])
    gate_cols = int(w_gate_a.shape[1])
    layout = step_c_vecs_f32_layout(
        pre_cols=pre_cols, post_cols=post_cols, qkv_cols=qkv_cols, gate_cols=gate_cols
    )
    v_a_2d = vecs_f32_a.reshape(1, -1).astype(jnp.float32)
    v_b_2d = vecs_f32_b.reshape(1, -1).astype(jnp.float32)
    _validate_k2_layer_parity(
        wo_a=wo_a,
        wo_b=wo_b,
        w_pre_a=w_pre_a,
        w_pre_b=w_pre_b,
        w_rtr_a=w_rtr_a,
        w_rtr_b=w_rtr_b,
        bias_a=bias_a,
        bias_b=bias_b,
        w1_a=w1_a,
        w1_b=w1_b,
        s1_a=s1_a,
        s1_b=s1_b,
        w2_a=w2_a,
        w2_b=w2_b,
        s2_a=s2_a,
        s2_b=s2_b,
        w_post_a=w_post_a,
        w_post_b=w_post_b,
        w_qkv_a=w_qkv_a,
        w_qkv_b=w_qkv_b,
        w_gate_a=w_gate_a,
        w_gate_b=w_gate_b,
        v_a_2d=v_a_2d,
        v_b_2d=v_b_2d,
        rep_w1_a=rep_w1_a,
        rep_w1_b=rep_w1_b,
        rep_s1_a=rep_s1_a,
        rep_s1_b=rep_s1_b,
        rep_w2_a=rep_w2_a,
        rep_w2_b=rep_w2_b,
        rep_s2_a=rep_s2_a,
        rep_s2_b=rep_s2_b,
        replica_meta_a=replica_meta_a,
        replica_meta_b=replica_meta_b,
    )
    eff_has_rope_b = bool(has_rope_b and not final_norm_only_b)
    eff_cfg = config
    if eff_cfg is None and rows <= 384:
        # Keep 2-scope K=2 (e.g. L60+L61 w20_k2 at B<=384) rolled with strip_unroll_2x=True on
        # B in {128,256,384} BF16 tm=64 (16, 64) (-41..-155 us, -81..-1,584 KB IMEM) even when
        # E2E passes DECODE_UNROLL_STRIPS=1, while preserving W4A8 (LHS_FP8=1) at B>128.
        scale_block_k2 = _H // int(s1_a.shape[1])
        base_cfg = default_sparse_decode_config(rows, world_size, scale_block_k2)
        is_bf16_k256 = (
            world_size in (8, 16)
            and scale_block_k2 >= 256
            and (not bool(getattr(base_cfg, "lhs_fp8", False)))
        )
        if rows <= 128 or (is_bf16_k256 and rows in (256, 384)):
            safe_wm = (
                base_cfg.weight_mode
                if base_cfg.weight_mode in ("stream3", "half_n")
                else ("stream3" if rows <= 64 else "half_n")
            )
            k2_kw = {}
            if hasattr(base_cfg, "nc1024_small_m"):
                k2_kw["nc1024_small_m"] = False if (rows == 128 and is_bf16_k256) else True
            if hasattr(base_cfg, "unroll_strips"):
                k2_kw["unroll_strips"] = False
            if hasattr(base_cfg, "strip_unroll_2x"):
                k2_kw["strip_unroll_2x"] = bool(rows in (128, 256, 384) and is_bf16_k256)
            if hasattr(base_cfg, "unroll_m16_gmm1"):
                k2_kw["unroll_m16_gmm1"] = False
            if hasattr(base_cfg, "unroll_m16_gmm2"):
                k2_kw["unroll_m16_gmm2"] = False
            if is_bf16_k256 and rows in (128, 256, 384):
                k2_kw["tile_m"] = 64
                k2_kw["m_buckets"] = (16, 64)
            eff_cfg = dataclasses.replace(
                base_cfg,
                weight_mode=safe_wm,
                pair_rs=True,
                bridge_ag=(world_size == 16) or base_cfg.bridge_ag,
                **k2_kw,
            )
    v_slices_a = {nm: v_a_2d[0, off : off + w] for nm, off, w in layout}
    st = _prepare_chip_b1_moe_b2_setup(
        rank,
        stream_chip,
        gated_attn,
        wo_a,
        v_slices_a["wo_scale"],
        v_slices_a["pa_alpha"],
        v_slices_a["pa_beta"],
        v_slices_a["pre_ff_gain"],
        w_pre_a,
        v_slices_a["w_pre_scale"],
        w_rtr_a,
        v_slices_a["pre_exp_gain"],
        bias_a,
        w1_a,
        s1_a,
        w2_a,
        s2_a,
        v_slices_a["post_exp_norm"],
        w_post_a,
        v_slices_a["s_post"],
        v_slices_a["post_ff_gain"],
        v_slices_a["pf_alpha"],
        v_slices_a["pf_beta"],
        v_slices_a["next_in_gain"],
        w_qkv_a,
        v_slices_a["next_s_qkv"],
        w_gate_a,
        v_slices_a["next_s_gate"],
        cos_sin_step if (has_rope_a or eff_has_rope_b) else None,
        rep_w1_a,
        rep_s1_a,
        rep_w2_a,
        rep_s2_a,
        replica_meta_a,
        spec_home_slot_a,
        free_params_a,
        world_size=world_size,
        fuse_qkv_epi=True,
        config=eff_cfg,
        interpret=interpret,
        has_rpad=True,
        pre_exp_fp8_act_scale=pre_exp_fp8_act_scale,
        next_in_fp8_act_scale=next_in_fp8_act_scale,
        b1_supports_fp8=b1_supports_fp8,
    )

    if 2 * wo_a.shape[1] == st["hidden"] and not b1_supports_wo:
        raise ValueError("TP2_WO in K=2 requires decode_collective_bridges_w8 with stream16 TP2_WO support")

    if rpa_mode_str_a is None:
        from sglang_tpu.envs import envs as tpu_envs

        rpa_mode_str_a = str(tpu_envs.SGLANG_TPU_RPA_V3_DECODE_FAST.get()).strip()
    if rpa_mode_str_b is None:
        rpa_mode_str_b = rpa_mode_str_a

    eff_sw_a = None if (rpa_sliding_window_a is None or rpa_sliding_window_a <= 0) else int(rpa_sliding_window_a)
    eff_sw_b = (
        None
        if (final_norm_only_b or rpa_sliding_window_b is None or rpa_sliding_window_b <= 0)
        else int(rpa_sliding_window_b)
    )
    pg_b_in = page_indices_a if page_indices_b is None else page_indices_b
    kv_flat_a, eff_pg_a = _flatten_kv_cache_and_pages(kv_cache_a, page_indices_a, layer_idx_a)
    kv_flat_b, eff_pg_b = _flatten_kv_cache_and_pages(kv_cache_b, pg_b_in, layer_idx_b)
    has_hetero_b_meta = distribution_b is not None
    eff_dist_b = distribution_a if distribution_b is None else distribution_b

    max_num_seqs = int(kv_lens.shape[0])
    pps_a = int(eff_pg_a.shape[0]) // max(1, max_num_seqs)
    pps_b = int(eff_pg_b.shape[0]) // max(1, max_num_seqs)
    phys_a = int(kv_flat_a.shape[1])
    phys_b = int(kv_flat_b.shape[1])
    dist_len_a = int(distribution_a.shape[0])
    dist_len_b = int(eff_dist_b.shape[0])
    sh_grp_a = max_num_seqs // (dist_len_a - 3) if (dist_len_a > 3 and max_num_seqs % (dist_len_a - 3) == 0) else 0
    sh_grp_b = max_num_seqs // (dist_len_b - 3) if (dist_len_b > 3 and max_num_seqs % (dist_len_b - 3) == 0) else 0

    homo_swa_pair = (eff_sw_a is not None) and (eff_sw_b is not None or final_norm_only_b)
    cand_pg_hbm_a = _HAS_PG_HBM_API and (not interpret)
    cand_pg_hbm_b = _HAS_PG_HBM_API and (not final_norm_only_b) and (not interpret)

    def _build_pair_plans(use_hbm_a: bool, use_hbm_b: bool):
        pa = _build_rpad_scope_plan(
            world_size=world_size,
            rows=rows,
            qkv_cols=qkv_cols,
            max_num_seqs=max_num_seqs,
            pages_per_seq=pps_a,
            phys_page_rows=phys_a,
            kv_dtype=kv_flat_a.dtype,
            sliding_window=eff_sw_a,
            rpa_mode_str=rpa_mode_str_a,
            kv_pack_dense2=kv_pack_dense2,
            kv_pack_bd4=kv_pack_bd4,
            shared_group_size=sh_grp_a,
            has_shared_prefix=(dist_len_a > 3),
            allow_large_b=allow_large_b,
            replicated=False,
            short_full_cap=(0 if use_hbm_a else short_full_cap),
            allow_b128_swa_g16=homo_swa_pair,
            k_summary=k_summary_a,
            extra_smem_words=(
                0 if (pg_b_in is page_indices_a or use_hbm_b) else int(eff_pg_b.size)
            ),
            pg_in_hbm=use_hbm_a,
            allow_dual_kmm_d2_large_b=(rows <= 512),
        )
        pb = (
            pa
            if final_norm_only_b
            else _build_rpad_scope_plan(
                world_size=world_size,
                rows=rows,
                qkv_cols=qkv_cols,
                max_num_seqs=max_num_seqs,
                pages_per_seq=pps_b,
                phys_page_rows=phys_b,
                kv_dtype=kv_flat_b.dtype,
                sliding_window=eff_sw_b,
                rpa_mode_str=rpa_mode_str_b,
                kv_pack_dense2=kv_pack_dense2,
                kv_pack_bd4=kv_pack_bd4,
                shared_group_size=sh_grp_b,
                has_shared_prefix=(dist_len_b > 3),
                allow_large_b=allow_large_b,
                replicated=False,
                short_full_cap=(0 if use_hbm_b else short_full_cap),
                allow_b128_swa_g16=homo_swa_pair,
                k_summary=k_summary_b,
                extra_smem_words=(
                    0 if (pg_b_in is page_indices_a or use_hbm_a) else int(eff_pg_a.size)
                ),
                pg_in_hbm=use_hbm_b,
                allow_dual_kmm_d2_large_b=(rows <= 512),
            )
        )
        sa = (
            int(
                _resolve_step_c_pg_hbm_stride(
                    pa, max_num_seqs=max_num_seqs, pages_per_seq=pps_a, interpret=interpret
                )
            )
            if use_hbm_a
            else 0
        )
        sb = (
            int(
                _resolve_step_c_pg_hbm_stride(
                    pb, max_num_seqs=max_num_seqs, pages_per_seq=pps_b, interpret=interpret
                )
            )
            if (use_hbm_b and not final_norm_only_b)
            else 0
        )
        return pa, pb, sa, sb

    plan_a, plan_b, pg_stride_a, pg_stride_b = _build_pair_plans(
        cand_pg_hbm_a, cand_pg_hbm_b
    )
    if (cand_pg_hbm_a and pg_stride_a == 0) or (cand_pg_hbm_b and pg_stride_b == 0):
        plan_a, plan_b, pg_stride_a, pg_stride_b = _build_pair_plans(
            pg_stride_a > 0, pg_stride_b > 0
        )
    pg_a_in_hbm = pg_stride_a > 0
    pg_b_in_hbm = pg_stride_b > 0
    max_pg_stride = max(pg_stride_a, pg_stride_b)

    vmem, hbm, smem, sem = pltpu.VMEM, pltpu.HBM, pltpu.SMEM, pltpu.SemaphoreType.DMA
    v_sp, h_sp = pl.BlockSpec(memory_space=vmem), pl.BlockSpec(memory_space=hbm)
    max_slots = max(plan_a["cfg"].num_slots, plan_b["cfg"].num_slots)
    max_smem = max(plan_a["smem_words"], plan_b["smem_words"])
    has_quest_a = bool(plan_a["has_quest"])
    has_quest_b = bool((not final_norm_only_b) and plan_b["has_quest"])
    any_quest = has_quest_a or has_quest_b
    q_sem_slots = max(
        plan_a["n_kmm_slots"] if has_quest_a else 0,
        plan_b["n_kmm_slots"] if has_quest_b else 0,
    )
    has_short_any = (plan_a["short_cfg"] is not None) or (plan_b["short_cfg"] is not None)
    outer_rpad_meta = [
        smem((max_smem + (4 if has_short_any else 0),), jnp.int32),
        *([sem((max_slots,))] if world_size == 8 else []),
        *(
            ([sem((q_sem_slots,))])
            if _need_outer_quest_sem(
                world_size=world_size,
                rpa_num_slots=max_slots,
                rpa_skip_kv_write=True,
                has_quest=any_quest,
                quest_sem_slots=q_sem_slots,
            )
            else []
        ),
        *(
            [smem((2 * max_pg_stride,), jnp.int32), smem((4,), jnp.int32), sem((1,))]
            if max_pg_stride > 0
            else []
        ),
    ]
    use_cs = bool(has_rope_a or eff_has_rope_b)
    use_3scope = bool(st["use_3scope"])
    cs_in_hbm = bool(use_3scope and use_cs and (not st["interpret_mode"]) and (rows > 384))
    if use_3scope:
        def _need_b3_split(plan_d, phys_rows: int, kv_dtype) -> bool:
            if kv_pack_bd4:
                return False
            cfg_p = plan_d["cfg"]
            bkv_b = (
                cfg_p.num_slots
                * plan_d["slot_pg"]
                * phys_rows
                * (4 * 128 * jnp.dtype(kv_dtype).itemsize)
            )
            # Wave-30 (w46) / Wave-45 (w61): deferring state+o+init_sv into sibling _run_rpad_inner
            # gives 20 MiB unsplit bkv headroom on TP=16 and 12 MiB on TP=8 (BF16 L2); w59 L2 FP8
            # (-2 MiB next_in_vmem) raises TP=8 unsplit headroom to 15 MiB (512B B=256 SWA g4_s3
            # 15 MiB: -1.12..-3.09 us/pair SWA+SWA, -0.46..-1.10 us/pair FUL+SWA, 6/6, 0-ULP).
            tp8_limit_mib = (
                15
                if (
                    st["next_in_fp8_act_scale"] is not None
                    and w_qkv_a.dtype == jnp.float8_e4m3fn
                    and w_gate_a.dtype == jnp.float8_e4m3fn
                    and w_qkv_b.dtype == jnp.float8_e4m3fn
                    and w_gate_b.dtype == jnp.float8_e4m3fn
                )
                else 12
            )
            limit_b = (20 if world_size == 16 else (9 if rows >= 512 else tp8_limit_mib)) * 1024**2
            return bkv_b > limit_b

        split_b2_rpad_a = _need_b3_split(plan_a, phys_a, kv_flat_a.dtype)
        split_b2_rpad_b = False if final_norm_only_b else _need_b3_split(plan_b, phys_b, kv_flat_b.dtype)
        # Wave-47 (w63): on TP=8 3-scope when neither layer splits B2/RPAd (512B SWA+SWA/FUL+SWA
        # and D2 SWA+SWA; D2 FUL+SWA splits Layer A at 16 MiB so stays unhoisted to avoid 71.8M
        # VMEM OOM), widen outer w_pre_outer to max(pre_cols, qkv_cols + gate_cols) (18 MiB) so
        # _on_experts_done_b3 prestarts all 18 MiB w_qkv+w_gate during MoE RS (unlocking D2 SWA+SWA
        # in-ICI bkv overlap -1.84/-7.43/-7.90 us/pair & -16.64/-12.05 us/pair 512B synergy, 0-ULP).
        promote_tp8_b3_hoist = (
            (not st["step_b3_hoist_w_pre"])
            and (rows <= 256)
            and (not split_b2_rpad_a)
            and (not split_b2_rpad_b)
            and (st["config"].tile_m < 128)
            and (
                w_pre_a.dtype
                == w_qkv_a.dtype
                == w_gate_a.dtype
                == w_pre_b.dtype
                == w_qkv_b.dtype
                == w_gate_b.dtype
            )
        )
        if promote_tp8_b3_hoist:
            n_mo_b3 = st["step_b3_n_moe_outer"]
            w_pre_cols_b3 = max(pre_cols, qkv_cols + gate_cols)
            b3_outer_base = (
                *st["step_b3_outer_scratch"][:n_mo_b3],
                vmem((st["hidden"], w_pre_cols_b3), w_pre_a.dtype),
                *st["step_b3_outer_scratch"][n_mo_b3:],
            )
            eff_b3_scope1_shapes = st["step_b3_scope1_shapes"][1:]
            eff_b3_scope3_shapes = st["step_b3_scope3_shapes"][:-2]
            eff_b3_hoist_w_pre = True
            eff_b3_hoist_w_gate = True
        else:
            b3_outer_base = tuple(st["step_b3_outer_scratch"])
            eff_b3_scope1_shapes = st["step_b3_scope1_shapes"]
            eff_b3_scope3_shapes = st["step_b3_scope3_shapes"]
            eff_b3_hoist_w_pre = bool(st["step_b3_hoist_w_pre"])
            eff_b3_hoist_w_gate = bool(st["step_b3_hoist_w_gate"])
        eff_scope1_shapes = ()
        eff_scope2_a = plan_a["scope2_shapes"]
        eff_scope2_b = plan_b["scope2_shapes"]
        # Wave-64/67/w90: hoist only the 3 remote-written B2 ICI recv buffers (next_in_vmem,
        # mate_tok_b2, recv_pair_bf16) into outer_scratch while keeping local moe_full_b2 +
        # ffn_pair_buf inside Scope 3 (-2.5 MiB Scope-3 VMEM), skipping both B2 barriers
        # cleanly on TP=16 (slot_pg <= 64) and TP=8 non-BD4 B<=256 FP8-L2 (slot_pg <= 20);
        # otherwise alias moe_full_b2 + mate_tok_b2 onto ffn_pair_buf on TP=8 (r_pair >= 48).
        max_slot_pg = max(plan_a["slot_pg"], plan_b["slot_pg"])
        outer_b2_nobar = (
            (
                (world_size == 16)
                or (
                    world_size == 8
                    and (rows <= 256)
                    and (not promote_tp8_b3_hoist)
                    and (not kv_pack_bd4)
                    and (max_slot_pg <= 20)
                    and (st["next_in_fp8_act_scale"] is not None)
                    and (getattr(st["config"], "lhs_fp8_mode", "") != "perrow")
                )
            )
            and (not st["interpret_mode"])
            and (
                (
                    (rows <= 256)
                    and (
                        (st["config"].tile_m < 128)
                        or (
                            world_size == 8
                            and getattr(st["config"], "lhs_fp8_mode", "") == "statx"
                        )
                    )
                )
                or (
                    (256 < rows <= 512)
                    and (st["next_in_fp8_act_scale"] is not None)
                    and (st["num_replicas"] <= 8)
                    and (max_slot_pg <= 64)
                    and (not has_quest_a)
                    and (not has_quest_b)
                    and (not split_b2_rpad_a)
                    and (not split_b2_rpad_b)
                    and (st["config"].tile_m <= 128)
                    and (getattr(st["config"], "lhs_fp8_mode", "") != "perrow")
                )
            )
        )
        eff_b3_s12_shapes = st["step_b3_s12_shapes"]
        eff_pre_exp_fp4_scale = (
            float(pre_exp_fp4_act_scale)
            if (
                pre_exp_fp4_act_scale is not None
                and float(pre_exp_fp4_act_scale) > 0.0
                and b1_supports_fp4
                and moe_supports_fp4
                and (st["config"].row_mode != "dense")
                and (not pre_exp_scale_input)
                and st["hidden"] == 8192
                and st["r_pair"] >= 16
            )
            else None
        )
        if eff_pre_exp_fp4_scale is not None:
            eff_b3_s12_shapes = tuple(
                vmem((rows, _H // 1024, 128), jnp.int32)
                if (
                    getattr(sp, "shape", None) in ((rows, 32, 128), (rows, _H // 512, 128))
                    and getattr(sp, "dtype", None) in (jnp.bfloat16, jnp.int32)
                )
                else sp
                for sp in eff_b3_s12_shapes
            )
        has_w2_8m_s12 = any(
            getattr(sp, "shape", None) == (512, 4096)
            and getattr(sp, "dtype", None) == jnp.uint32
            for sp in eff_b3_s12_shapes
        )
        is_tp2_wo_k2 = 2 * int(wo_a.shape[1]) == st["hidden"]
        b1_pre_n_k2 = 1 if eff_b3_hoist_w_pre else 2
        alias_b3_s1_tp8_b512 = bool(
            (world_size == 8)
            and (rows >= 512)
            and (not st["interpret_mode"])
            and (not st["alias_b3_s1_in_w1"])
            and st["sharded_moe_in"]
            and is_tp2_wo_k2
            and (o_in == 1024)
            and (st["hidden"] == 8192)
            and has_w2_8m_s12
            and (4 * st["r_pair"] <= 1024)
            and (len(eff_b3_scope1_shapes) >= b1_pre_n_k2 + 10)
            and (eff_b3_scope1_shapes[-2].shape == (st["r_pair"], pre_cols))
            and (eff_b3_scope1_shapes[-2].dtype == jnp.bfloat16)
        )
        if alias_b3_s1_tp8_b512:
            eff_b3_scope1_shapes = (
                eff_b3_scope1_shapes[:b1_pre_n_k2]
                + (
                    vmem((rows, 2 * o_in), jnp.bfloat16),
                    vmem((rows, o_in), jnp.bfloat16),
                )
                + eff_b3_scope1_shapes[b1_pre_n_k2 + 8 : -2]
                + (eff_b3_scope1_shapes[-1],)
            )
        alias_b3_s3_moe_in_ffn = bool(
            (world_size == 8)
            and (not outer_b2_nobar)
            and (not promote_tp8_b3_hoist)
            and (rows > 256)
            and (not st["interpret_mode"])
            and st["sharded_moe_in"]
            and (st["hidden"] == 8192)
            and (st["r_pair"] >= 48)
        )
        b3_s3_outer_ici = ()
        if outer_b2_nobar:
            b3_s3_outer_ici = (
                eff_b3_scope3_shapes[0],
                eff_b3_scope3_shapes[3],
                eff_b3_scope3_shapes[5],
            )
            eff_b3_scope3_shapes = (
                eff_b3_scope3_shapes[1],
                eff_b3_scope3_shapes[2],
                eff_b3_scope3_shapes[4],
                *eff_b3_scope3_shapes[6:],
            )
        elif alias_b3_s3_moe_in_ffn:
            eff_b3_scope3_shapes = eff_b3_scope3_shapes[:2] + eff_b3_scope3_shapes[4:]
        if cs_in_hbm:
            eff_b3_scope3_shapes = (*eff_b3_scope3_shapes, vmem((rows, 2, 128), jnp.float32))
        outer_scratch = (
            *b3_outer_base,
            *outer_rpad_meta,
            vmem(v_a_2d.shape, jnp.float32),
            *b3_s3_outer_ici,
        )
        split_b2_rpad = False
        outer_2s_l2 = False
    else:
        outer_b2_nobar = False
        alias_b3_s3_moe_in_ffn = False
        split_b2_rpad_a = False
        split_b2_rpad_b = False
        has_shared_lc = (sh_grp_a > 0) or (sh_grp_b > 0)
        sh_bkv_bytes = max(
            (
                plan_a["cfg"].num_slots
                * plan_a["slot_pg"]
                * phys_a
                * (4 * 128 * jnp.dtype(kv_flat_a.dtype).itemsize)
                if sh_grp_a > 0
                else 0
            ),
            (
                plan_b["cfg"].num_slots
                * plan_b["slot_pg"]
                * phys_b
                * (4 * 128 * jnp.dtype(kv_flat_b.dtype).itemsize)
                if sh_grp_b > 0
                else 0
            ),
        )
        bkv_bytes_a = (
            plan_a["cfg"].num_slots
            * plan_a["slot_pg"]
            * phys_a
            * (4 * 128 * jnp.dtype(kv_flat_a.dtype).itemsize)
        )
        bkv_bytes_b = (
            plan_b["cfg"].num_slots
            * plan_b["slot_pg"]
            * phys_b
            * (4 * 128 * jnp.dtype(kv_flat_b.dtype).itemsize)
        )
        bkv_bytes_max = max(bkv_bytes_a, bkv_bytes_b)
        # Wave-27/37/41/49 (w43/w53/w57/w65): on TP=8 2-scope, deferring w_qkv/w_gate into nested
        # _b2_inner frees 18 MiB w_pre_pair_buf before _rpad_inner while preserving B2 ICI/Gate
        # bkv overlap (0-ULP vs split_b2_rpad: 512B sh64, D2 sh64 s4, D2 B=128 LC c8k/s2, and
        # all TP=8 B=128 512B/D2 configs <=20M incl. SWA+SWA under STATIC_HOLDER_MASK=1, saving
        # 2 MiB Scope-1/outer VMEM so outer_2s_l2 stays ON <=16M); keep bkv>20M on split_b2_rpad
        # fallback and keep D2 sh64 s3 (<=6M) & 512B B=64 ring8k s4 (16M) unsplit.
        auto_defer_b2 = (
            (world_size == 8)
            and (bkv_bytes_max <= 20 * 1024**2)
            and (
                (has_shared_lc and ((not kv_pack_dense2) or (sh_bkv_bytes > 6 * 1024**2)))
                or (rows == 128 and (not kv_pack_bd4))
            )
        )
        eff_defer_b2 = (not st["interpret_mode"]) and (
            auto_defer_b2 if defer_b2_weights is None else bool(defer_b2_weights)
        )
        split_b2_rpad = (
            (not eff_defer_b2)
            and (not st["interpret_mode"])
            and (world_size == 8)
            and has_shared_lc
            and ((not kv_pack_dense2) or (sh_bkv_bytes > 6 * 1024**2))
        )
        scoped_2s_l2 = bool(st["scoped_2s_l2"])
        b2_ni_shape = st["scoped_2s_l2_next_in_shape"]
        # Wave-47 (w63): on 2-scope K=2 when bkv <= 16 MiB (or <= 20 MiB when not eff_defer_b2)
        # and not split_b2_rpad, keep the compact 0.5-1.0 MiB FP8 next_in_vmem in outer_scratch
        # (fixed VMEM address across scopes), eliminating both full cross-chip B2 ICI barriers per
        # K=2 call (-3.30..-5.85 us/pair TP=16 B=64, -3.95..-4.22 us TP=16 B=128 SWA+SWA,
        # -1.64..-3.15 us TP=8 B=64/128, 0-ULP).
        outer_2s_l2 = (
            scoped_2s_l2
            and (not split_b2_rpad)
            and (bkv_bytes_max <= (16 if eff_defer_b2 else 20) * 1024**2)
        )
        eff_b2_ni_shape = () if outer_2s_l2 else b2_ni_shape
        b2_weight_shapes = (
            (
                vmem((st["hidden"], qkv_cols), w_qkv_a.dtype),
                vmem((st["hidden"], gate_cols), w_gate_a.dtype),
                *eff_b2_ni_shape,
            )
            if eff_defer_b2
            else ()
        )
        if split_b2_rpad:
            wb_idx = st["step_c_n_moe_outer"]
            w_b_shape = st["step_c_outer_scratch"][wb_idx]
            outer_base = (
                st["step_c_outer_scratch"][:wb_idx]
                + st["step_c_outer_scratch"][wb_idx + 1 :]
            )
            eff_scope1_shapes = (*st["step_c_scope1_shapes"], w_b_shape)
            eff_scope2_a = plan_a["scope2_shapes"][2:]
            eff_scope2_b = plan_b["scope2_shapes"][2:]
            outer_scratch = (
                *outer_base,
                *outer_rpad_meta,
                vmem(v_a_2d.shape, jnp.float32),
                vmem((rows, 16, 128), jnp.bfloat16),
                vmem((rows, o_in), jnp.bfloat16),
            )
        elif eff_defer_b2:
            wb_idx = st["step_c_n_moe_outer"]
            outer_base = (
                st["step_c_outer_scratch"][:wb_idx]
                + st["step_c_outer_scratch"][wb_idx + 1 :]
            )
            eff_scope1_shapes = (
                *st["step_c_scope1_shapes"],
                vmem((st["hidden"], pre_cols), w_pre_a.dtype),
            )
            eff_scope2_a = plan_a["scope2_shapes"]
            eff_scope2_b = plan_b["scope2_shapes"]
            outer_scratch = (
                *outer_base,
                *outer_rpad_meta,
                vmem(v_a_2d.shape, jnp.float32),
                *(b2_ni_shape if outer_2s_l2 else ()),
            )
        else:
            eff_scope1_shapes = st["step_c_scope1_shapes"]
            eff_scope2_a = (*plan_a["scope2_shapes"], *eff_b2_ni_shape)
            eff_scope2_b = (*plan_b["scope2_shapes"], *eff_b2_ni_shape)
            outer_scratch = (
                *st["step_c_outer_scratch"],
                *outer_rpad_meta,
                vmem(v_a_2d.shape, jnp.float32),  # shared vecs_vmem (replaces dual VMEM vecs + mid_gated_buf)
                *(b2_ni_shape if outer_2s_l2 else ()),
            )

    num_rep = st["num_replicas"]
    has_spec = spec_home_slot_a is not None
    has_fp = free_params_a is not None
    if has_spec != (spec_home_slot_b is not None):
        raise ValueError("K=2 requires both spec_home_slot_a and spec_home_slot_b or neither")
    if has_fp != (free_params_b is not None):
        raise ValueError("K=2 requires both free_params_a and free_params_b or neither")
    if num_rep > 0 and any(a is None for a in (rep_w1_b, rep_s1_b, rep_w2_b, rep_s2_b, replica_meta_b)):
        raise ValueError("K=2 requires replica tensors on both layers when num_replicas > 0")

    scalar_args = [jnp.atleast_1d(rank).astype(jnp.int32)]
    if num_rep > 0:
        scalar_args.extend([replica_meta_a, replica_meta_b])
    if has_spec:
        scalar_args.extend([
            jnp.atleast_1d(spec_home_slot_a).astype(jnp.int32),
            jnp.atleast_1d(spec_home_slot_b).astype(jnp.int32),
        ])
    if has_fp:
        scalar_args.extend([
            free_params_a.reshape(-1).astype(jnp.float32),
            free_params_b.reshape(-1).astype(jnp.float32),
        ])
    scalar_args.append(kv_lens)
    if not pg_a_in_hbm:
        scalar_args.append(eff_pg_a)
    if not pg_b_in_hbm:
        scalar_args.append(
            jnp.zeros((1,), jnp.int32)
            if (final_norm_only_b and pg_a_in_hbm)
            else eff_pg_b
        )
    scalar_args.extend([cu_q_lens, cu_kv_lens, distribution_a])
    if has_hetero_b_meta:
        scalar_args.append(eff_dist_b)

    if use_cs and cos_sin_step is None:
        raise ValueError("K=2 requires cos_sin_step when has_rope_a or has_rope_b is True")
    cs_in = (
        cos_sin_step[:rows]
        if (use_cs and cos_sin_step.shape[0] != rows)
        else cos_sin_step
    )
    lay_specs = (
        h_sp, h_sp, h_sp, v_sp, h_sp, h_sp, h_sp, h_sp, h_sp, h_sp, h_sp, h_sp, h_sp
    ) + ((h_sp, h_sp, h_sp, h_sp) if num_rep > 0 else ())
    in_specs = (
        (h_sp, h_sp if use_3scope else v_sp)
        + (((h_sp if cs_in_hbm else v_sp),) if use_cs else ())
        + lay_specs
        + lay_specs
        + ((h_sp,) if has_quest_a else ())
        + ((h_sp,) if has_quest_b else ())
        + ((h_sp,) if pg_a_in_hbm else ())
        + ((h_sp,) if pg_b_in_hbm else ())
    )

    lay_a_args = (
        wo_a, w_pre_a, w_rtr_a, bias_a.reshape(1, _E_TOTAL),
        w1_a, s1_a, w2_a, s2_a, w_post_a, w_qkv_a, w_gate_a, v_a_2d, kv_flat_a,
    ) + ((rep_w1_a, rep_s1_a, rep_w2_a, rep_s2_a) if num_rep > 0 else ())
    lay_b_args = (
        wo_b, w_pre_b, w_rtr_b, bias_b.reshape(1, _E_TOTAL),
        w1_b, s1_b, w2_b, s2_b, w_post_b, w_qkv_b, w_gate_b, v_b_2d, kv_flat_b,
    ) + ((rep_w1_b, rep_s1_b, rep_w2_b, rep_s2_b) if num_rep > 0 else ())
    quest_args = (
        *(
            (
                plan_a["k_sum_in"]
                if st["interpret_mode"]
                else pltpu.with_memory_space_constraint(plan_a["k_sum_in"], hbm),
            )
            if has_quest_a
            else ()
        ),
        *(
            (
                plan_b["k_sum_in"]
                if st["interpret_mode"]
                else pltpu.with_memory_space_constraint(plan_b["k_sum_in"], hbm),
            )
            if has_quest_b
            else ()
        ),
    )
    pg_hbm_args = (
        *(
            (
                eff_pg_a
                if st["interpret_mode"]
                else pltpu.with_memory_space_constraint(eff_pg_a, hbm),
            )
            if pg_a_in_hbm
            else ()
        ),
        *(
            (
                eff_pg_b
                if st["interpret_mode"]
                else pltpu.with_memory_space_constraint(eff_pg_b, hbm),
            )
            if pg_b_in_hbm
            else ()
        ),
    )

    call_args = (
        *scalar_args,
        stream_chip.astype(jnp.float32),
        gated_attn.astype(jnp.bfloat16),
        *([cs_in] if use_cs else []),
        *lay_a_args,
        *lay_b_args,
        *quest_args,
        *pg_hbm_args,
    )
    kv_out_shape = jax.ShapeDtypeStruct((rows, 1, 4, 128), jnp.float8_e4m3fn)
    out_shape = (
        jax.ShapeDtypeStruct(stream_chip.shape, jnp.float32),
        jax.ShapeDtypeStruct((rows, o_in), jnp.bfloat16),
        kv_out_shape,
        kv_out_shape,
    )
    out_specs = (h_sp, v_sp, v_sp, v_sp)
    pack_tag = "_bd4" if kv_pack_bd4 else ("_d2" if kv_pack_dense2 else "")
    pair_tag = (
        f"{'swa' if eff_sw_a else 'full'}_"
        f"{'fnorm' if final_norm_only_b else ('swa' if eff_sw_b else 'full')}"
    )

    common_kw = dict(
        world_size=world_size,
        rows=rows,
        o_in=o_in,
        scale_block=st["scale_block"],
        num_replicas=num_rep,
        sharded_moe_in=bool(st["sharded_moe_in"]),
        replica_cost_mode=replica_cost_mode,
        ep_axis_name=ep_axis_name,
        has_spec_slot=has_spec,
        has_free_params=has_fp,
        has_hetero_b_meta=has_hetero_b_meta,
        has_rope_a=bool(has_rope_a),
        has_rope_b=eff_has_rope_b,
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
        qkv_norm_eps=float(qkv_norm_eps),
        query_scale=float(query_scale),
        k_scale_a=float(k_scale_a),
        v_scale_a=float(v_scale_a),
        k_scale_b=float(k_scale_b),
        v_scale_b=float(v_scale_b),
        rpa_sm_scale_a=float(rpa_sm_scale_a),
        rpa_sliding_window_a=eff_sw_a,
        rpa_k_scale_a=float(rpa_k_scale_a),
        rpa_v_scale_a=float(rpa_v_scale_a),
        rpa_out_norm_eps_a=float(rpa_out_norm_eps_a),
        rpa_cfg_a=plan_a["cfg"],
        rpa_one_blk_a=plan_a["one_blk"],
        rpa_grp_vec_a=plan_a["grp_vec"],
        rpa_short_cfg_a=plan_a["short_cfg"],
        rpa_short_cap_a=plan_a["short_cap"],
        rpa_sm_scale_b=float(rpa_sm_scale_b),
        rpa_sliding_window_b=eff_sw_b,
        rpa_k_scale_b=float(rpa_k_scale_b),
        rpa_v_scale_b=float(rpa_v_scale_b),
        rpa_out_norm_eps_b=float(rpa_out_norm_eps_b),
        rpa_cfg_b=plan_b["cfg"],
        rpa_one_blk_b=plan_b["one_blk"],
        rpa_grp_vec_b=plan_b["grp_vec"],
        rpa_short_cfg_b=plan_b["short_cfg"],
        rpa_short_cap_b=plan_b["short_cap"],
        rpa_short_meta_off=int(max_smem),
        rpa_kv_pack_dense2=bool(kv_pack_dense2),
        rpa_kv_pack_bd4=bool(kv_pack_bd4),
        cfg=st["config"],
        interpret_mode=st["interpret_mode"],
        step_c_scope2_shapes_a=eff_scope2_a,
        step_c_scope2_shapes_b=eff_scope2_b,
        prestart_wo=eff_prestart_wo,
        prestart_wo_a=eff_prestart_wo_a,
        b1_core_fn=eff_b1_core,
        has_quest_a=has_quest_a,
        has_quest_b=has_quest_b,
        quest_smem_base_a=plan_a["quest_smem_base"],
        quest_smem_base_b=plan_b["quest_smem_base"],
        pg_stride_a=pg_stride_a,
        pg_stride_b=pg_stride_b,
    )
    if use_3scope:
        r_pair_l = stream_chip.shape[0]
        rows_per_rank_l = rows // world_size
        fnorm_s3 = (
            (
                vmem((r_pair_l, _H), jnp.bfloat16),
                vmem((rows_per_rank_l, _H), jnp.bfloat16),
                vmem((r_pair_l, 4096), jnp.bfloat16),
                vmem((r_pair_l, 4096), jnp.bfloat16),
                vmem((r_pair_l, st["hidden"]), jnp.bfloat16),
                vmem((rows, st["hidden"]), jnp.bfloat16),
            )
            if final_norm_only_b
            else ()
        )
        if final_norm_only_b:
            out_shape = (
                jax.ShapeDtypeStruct((rows, st["hidden"]), jnp.bfloat16),
                kv_out_shape,
            )
            out_specs = (h_sp, v_sp)
            outer_scratch = (*outer_scratch, vmem((rows, o_in), jnp.bfloat16))
        compact_imem_k2 = bool(
            (not interpret)
            and use_3scope
            and (rows <= 512)
            and (
                (
                    world_size == 8
                    and max(plan_a["cfg"].max_ring_pages, plan_b["cfg"].max_ring_pages) >= 16
                )
                or (world_size == 16 and (any_quest or max(pps_a, pps_b) >= 64))
            )
        )
        kernel_fn = functools.partial(
            _k2_chip_sharded_3scope_kernel,
            **common_kw,
            step_b3_moe_scope_tier=st["step_b3_moe_scope_tier"],
            step_b3_n_moe_outer=st["step_b3_n_moe_outer"],
            step_b3_s12_shapes=eff_b3_s12_shapes,
            step_b3_scope1_shapes=eff_b3_scope1_shapes,
            step_b3_scope2_shapes=st["step_b3_scope2_shapes"],
            step_b3_scope3_shapes=eff_b3_scope3_shapes,
            step_b3_hoist_w_pre=eff_b3_hoist_w_pre,
            step_b3_hoist_w_gate=eff_b3_hoist_w_gate,
            split_b2_rpad_a=split_b2_rpad_a,
            split_b2_rpad_b=split_b2_rpad_b,
            pre_exp_fp8_act_scale=(
                None if eff_pre_exp_fp4_scale is not None else st["pre_exp_fp8_act_scale"]
            ),
            pre_exp_fp4_act_scale=eff_pre_exp_fp4_scale,
            next_in_fp8_act_scale=st["next_in_fp8_act_scale"],
            outer_b2_nobar=outer_b2_nobar,
            alias_b3_s3_moe_in_ffn=alias_b3_s3_moe_in_ffn,
            alias_b3_s1_in_w1=st["alias_b3_s1_in_w1"],
            alias_b3_s1_tp8_b512=alias_b3_s1_tp8_b512,
            step_b3_scope3_fnorm_shapes=fnorm_s3,
            final_norm_only_b=bool(final_norm_only_b),
            final_eps_b=float(final_eps_b),
            final_scale_input_b=bool(final_scale_input_b),
            chip_pair_moe=bool(chip_pair_moe),
            compact_imem=compact_imem_k2,
            cs_in_hbm=cs_in_hbm,
        )
    else:
        fnorm_2s = (vmem((rows, st["hidden"]), jnp.bfloat16),) if final_norm_only_b else ()
        if final_norm_only_b:
            out_shape = (
                jax.ShapeDtypeStruct((rows, st["hidden"]), jnp.bfloat16),
                kv_out_shape,
            )
            out_specs = (h_sp, v_sp)
            outer_scratch = (*outer_scratch, vmem((rows, o_in), jnp.bfloat16))
        kernel_fn = functools.partial(
            _k2_chip_sharded_kernel,
            **common_kw,
            alias_mate_recv=st["alias_mate_recv"],
            step_c_moe_is_scope1=st["step_c_moe_is_scope1"],
            step_c_n_moe_outer=st["step_c_n_moe_outer"],
            step_c_n_moe_scope1=st["step_c_n_moe_scope1"],
            step_c_n_b1_scope1=st["step_c_n_b1_scope1"],
            step_c_scope1_shapes=eff_scope1_shapes,
            split_b2_rpad=split_b2_rpad,
            defer_b2_weights=eff_defer_b2,
            b2_weight_shapes=b2_weight_shapes,
            pre_exp_fp8_act_scale=st["pre_exp_fp8_act_scale"],
            next_in_fp8_act_scale=st["next_in_fp8_act_scale"],
            scoped_2s_l2=scoped_2s_l2,
            b2_next_in_shape=b2_ni_shape,
            outer_2s_l2=outer_2s_l2,
            scope2_fnorm_shapes=fnorm_2s,
            final_norm_only_b=bool(final_norm_only_b),
            final_eps_b=float(final_eps_b),
            final_scale_input_b=bool(final_scale_input_b),
            chip_pair_moe=bool(chip_pair_moe),
        )

    return pl.pallas_call(
        kernel_fn,
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(scalar_args),
            grid=(1,),
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=outer_scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=63 * 1024**2,
            collective_id=collective_id,
            disable_bounds_checks=True,
        ),
        interpret=st["interpret_arg"],
        name=(
            f"muse_w20_k2_rpad_b{rows}_tp{world_size}_k{st['scale_block']}"
            f"_r{num_rep}_{'r16' if st['is_r16'] else 'r32'}"
            f"{'_dfp' if has_fp else ''}{pack_tag}_{pair_tag}"
        ),
    )(*call_args)


def _k2_replicated_b16_kernel(
    *all_refs,
    world_size: int,
    rows: int,
    o_in: int,
    scale_block: int,
    num_replicas: int,
    replica_cost_mode: str,
    ep_axis_name: str,
    has_spec_slot: bool,
    has_free_params: bool,
    has_hetero_b_meta: bool,
    has_rope_a: bool,
    has_rope_b: bool,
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
    qkv_norm_eps: float,
    query_scale: float,
    k_scale_a: float,
    v_scale_a: float,
    k_scale_b: float,
    v_scale_b: float,
    rpa_sm_scale_a: float,
    rpa_sliding_window_a: int | None,
    rpa_k_scale_a: float,
    rpa_v_scale_a: float,
    rpa_out_norm_eps_a: float,
    rpa_cfg_a,
    rpa_one_blk_a: bool,
    rpa_grp_vec_a: bool,
    rpa_sm_scale_b: float,
    rpa_sliding_window_b: int | None,
    rpa_k_scale_b: float,
    rpa_v_scale_b: float,
    rpa_out_norm_eps_b: float,
    rpa_cfg_b,
    rpa_one_blk_b: bool,
    rpa_grp_vec_b: bool,
    rpa_kv_pack_dense2: bool,
    rpa_kv_pack_bd4: bool,
    cfg: SparseDecodeConfig,
    interpret_mode: bool,
    step_c_moe_is_scope1: tuple[bool, ...],
    step_c_n_moe_outer: int,
    step_c_n_moe_scope1: int,
    step_c_n_b1_scope1: int,
    step_c_scope1_shapes: tuple,
    step_c_scope2_shapes_a: tuple,
    step_c_scope2_shapes_b: tuple,
    prestart_wo: bool,
    prestart_wpre: bool,
    split_b2_rpad: bool = False,
    defer_b2_weights: bool = False,
    b2_weight_shapes: tuple = (),
    final_norm_only_b: bool = False,
    final_eps_b: float = 1e-5,
    final_scale_input_b: bool = False,
    has_quest_a: bool = False,
    has_quest_b: bool = False,
    quest_smem_base_a: int = 0,
    quest_smem_base_b: int = 0,
    chip_pair_moe: bool = True,
) -> None:
    """Pallas TPU kernel body for replicated ``B=8/16`` K=2 Step (c)."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
        _run_rpad_vmem_core,
        prepare_and_start_rpad_dmas,
    )

    it = iter(all_refs)
    rank_smem = next(it)
    rep_meta_a = next(it) if num_replicas > 0 else None
    rep_meta_b = next(it) if num_replicas > 0 else None
    spec_slot_a = next(it) if has_spec_slot else None
    spec_slot_b = next(it) if has_spec_slot else None
    fp_a = next(it) if has_free_params else None
    fp_b = next(it) if has_free_params else None
    kv_lens_ref = next(it)
    page_indices_a = next(it)
    page_indices_b = next(it)
    cu_q_lens_ref = next(it)
    cu_kv_lens_ref = next(it)
    dist_a = next(it)
    dist_b = next(it) if has_hetero_b_meta else dist_a

    stream_hbm = next(it)
    gated_in_ref = next(it)
    cos_sin_ref = next(it) if (has_rope_a or has_rope_b) else None

    def _unpack_layer(rep_meta, spec_slot, fp_ref, pg_ref, dist_ref):
        wo_hbm = next(it)
        w_pre_hbm = next(it)
        w_rtr_hbm = next(it)
        bias_ref = next(it)
        w1_ref = next(it)
        s1_ref = next(it)
        w2_ref = next(it)
        s2_ref = next(it)
        w_post_hbm = next(it)
        w_qkv_hbm = next(it)
        w_gate_hbm = next(it)
        vecs_ref = next(it)
        kv_cache_hbm = next(it)
        if num_replicas > 0:
            rw1 = next(it)
            rs1 = next(it)
            rw2 = next(it)
            rs2 = next(it)
            rw1_u32 = rw1 if rw1.dtype == jnp.uint32 else rw1.bitcast(jnp.uint32)
            rw2_u32 = rw2 if rw2.dtype == jnp.uint32 else rw2.bitcast(jnp.uint32)
        else:
            rw1_u32 = rs1 = rw2_u32 = rs2 = None
        w1_u32 = w1_ref if w1_ref.dtype == jnp.uint32 else w1_ref.bitcast(jnp.uint32)
        w2_u32 = w2_ref if w2_ref.dtype == jnp.uint32 else w2_ref.bitcast(jnp.uint32)
        return dict(
            wo_hbm=wo_hbm,
            w_pre_hbm=w_pre_hbm,
            w_rtr_hbm=w_rtr_hbm,
            bias_ref=bias_ref,
            w1_u32=w1_u32,
            s1_ref=s1_ref,
            w2_u32=w2_u32,
            s2_ref=s2_ref,
            w_post_hbm=w_post_hbm,
            w_qkv_hbm=w_qkv_hbm,
            w_gate_hbm=w_gate_hbm,
            vecs_hbm=vecs_ref,
            kv_cache_hbm=kv_cache_hbm,
            rep_w1_u32=rw1_u32,
            rep_s1_ref=rs1,
            rep_w2_u32=rw2_u32,
            rep_s2_ref=rs2,
            rep_meta_ref=rep_meta,
            spec_slot_ref=spec_slot,
            free_params_ref=fp_ref,
            page_indices_ref=pg_ref,
            distribution_ref=dist_ref,
        )

    lay_a = _unpack_layer(rep_meta_a, spec_slot_a, fp_a, page_indices_a, dist_a)
    lay_b = _unpack_layer(rep_meta_b, spec_slot_b, fp_b, page_indices_b, dist_b)
    k_summary_a_hbm = next(it) if has_quest_a else None
    k_summary_b_hbm = next(it) if has_quest_b else None

    if final_norm_only_b:
        out_hidden_ref = next(it)
        out_stream_hbm = out_hidden_ref
        out_kv_merged_a = next(it)
        out_gated_ref = None
        out_kv_merged_b = None
    else:
        out_hidden_ref = None
        out_stream_hbm = next(it)
        out_gated_ref = next(it)
        out_kv_merged_a = next(it)
        out_kv_merged_b = next(it)

    use_3d_x = cfg.row_mode != "dense"
    n_chips = world_size // 2
    half = 4096
    is_r16 = lay_a["w_rtr_hbm"].dtype == jnp.bfloat16
    pre_cols = lay_a["w_pre_hbm"].shape[1]
    post_cols = lay_a["w_post_hbm"].shape[1]
    qkv_cols = lay_a["w_qkv_hbm"].shape[1]
    gate_cols = lay_a["w_gate_hbm"].shape[1]

    moe_outer_refs = [next(it) for _ in range(step_c_n_moe_outer)]
    o_it_init = iter(moe_outer_refs)
    stitched_outer = [None if flg else next(o_it_init) for flg in step_c_moe_is_scope1]
    msc_outer = _unpack_muse_sparse_scratch(
        iter(stitched_outer),
        ep=world_size,
        scale_block=scale_block,
        num_replicas=num_replicas,
        return_sharded=False,
        cfg=cfg,
    )
    if interpret_mode:
        w_post_outer, w_qkv_outer, w_gate_outer = next(it), next(it), next(it)
        w_b_outer = None
        wo_buf_outer = None
        w_pre_outer = None
    else:
        no_wb = split_b2_rpad or defer_b2_weights
        w_b_outer = None if no_wb else next(it)
        w_qkv_outer = None if no_wb else w_b_outer.at[:, pl.ds(0, qkv_cols)]
        w_gate_outer = None if no_wb else w_b_outer.at[:, pl.ds(qkv_cols, gate_cols)]
        w_post_outer = (
            msc_outer["w1_buf"]
            .bitcast(jnp.float8_e4m3fn)
            .reshape((_H, _H))
            .at[:, pl.ds(0, post_cols)]
        )
        wo_buf_outer = _alias_wo_from_w1_outer(
            msc_outer["w1_buf"], o_in=o_in, half=half
        )
        w_pre_outer = None if no_wb else w_b_outer.at[:, pl.ds(0, pre_cols)]

    s_buf = next(it)
    ffn_vmem = next(it)
    own_half = next(it)
    post_shard = next(it)
    half_a = next(it)
    half_b = next(it)
    dummy_bf16 = next(it)
    dummy_f32 = next(it)

    # Unpack replicated semaphores (exact match to b1_moe_b2_b16_kernel._unpack_rep_sems)
    use_hr_rep = rows >= 32 and rows % 32 == 0
    b1_sems = next(it)
    w_pre_sem = b1_sems.at[0:1]
    w_router_sem = b1_sems.at[1:2]
    s_in_sem = b1_sems.at[2:3]
    s_out_sem = b1_sems.at[3:5] if use_hr_rep else b1_sems.at[3:4]
    w_post_sem = w_pre_sem
    w_qkv_sem = w_router_sem
    w_gate_sem = s_in_sem
    if world_size == 8:
        ar1a_s, ar1a_r = next(it), next(it)
        ar2b_s, ar2b_r = next(it), next(it)
        ag1_s, ag1_r = next(it), next(it)
        ag3_s, ag3_r = next(it), next(it)
        ar1b_s, ar1b_r = next(it), next(it)
        ar2a_s, ar2a_r = next(it), next(it)
        ag2_s, ag2_r = next(it), next(it)
        b2_ag1_s, b2_ag2_s, b2_ag3_s = ag1_s, ag2_s, ag3_s
        b2_ag2_r = ag2_r
    else:
        ar1a_r = next(it)
        ar2b_r = next(it)
        ag1_r = next(it)
        ag3_r = next(it)
        ar1b_r = next(it)
        ar2a_r = next(it)
        ag2_r = ar1b_r
        b2_ag2_r = ar1b_r
        ar1a_s = msc_outer["rs_send_sem"].at[0:1]
        ar2b_s = msc_outer["rs_send_sem"].at[1:2]
        ag1_s = msc_outer["rs_send_sem"].at[2:3]
        ag3_s = msc_outer["rs_send_sem"].at[3:4]
        ar1b_s = msc_outer["rs_send_sem"].at[0 : n_chips - 1]
        ar2a_s = msc_outer["rs_send_sem"].at[n_chips - 1 : 2 * (n_chips - 1)]
        ag2_s = msc_outer["rs_send_sem"].at[0 : n_chips - 1]
        b2_ag1_s = msc_outer["fan_send_sem"].at[n_chips - 1 : n_chips]
        b2_ag2_s = msc_outer["fan_send_sem"].at[0 : n_chips - 1]
        b2_ag3_s = msc_outer["fan_send_sem"].at[n_chips : n_chips + 1]

    max_slots = max(rpa_cfg_a.num_slots, rpa_cfg_b.num_slots)
    written_cnt_smem_ref = next(it)
    if world_size == 16:
        rpad_bkv_sems_max = msc_outer["fan_send_sem"].at[pl.ds(9, max_slots)]
        if has_quest_a or has_quest_b:
            q_sem_slots = max(
                _quest_n_kmm_slots(rpa_cfg_a) if has_quest_a else 0,
                _quest_n_kmm_slots(rpa_cfg_b) if has_quest_b else 0,
            )
            q_sem_off = 9 + max_slots
            fan_ssem = msc_outer["fan_send_sem"]
            quest_dma_sem = (
                fan_ssem.at[pl.ds(q_sem_off, q_sem_slots)]
                if (q_sem_off + q_sem_slots) <= int(fan_ssem.shape[0])
                else next(it)
            )
        else:
            quest_dma_sem = None
    else:
        rpad_bkv_sems_max = next(it)
        quest_dma_sem = next(it) if (has_quest_a or has_quest_b) else None
    vecs_vmem = next(it)
    rpad_q_outer = next(it) if split_b2_rpad else None
    rpad_gate_outer = next(it) if split_b2_rpad else None
    if final_norm_only_b:
        out_gated_ref = next(it)
    v_shared = _slice_step_c_vecs_f32(
        vecs_vmem,
        pre_cols=pre_cols,
        post_cols=post_cols,
        qkv_cols=qkv_cols,
        gate_cols=gate_cols,
    )

    me = rank_smem[0]
    side = me & jnp.int32(1)
    other_side = jnp.int32(1) - side
    own_c0 = pl.multiple_of(side * half, 128)
    other_c0 = pl.multiple_of(other_side * half, 128)

    def _run_layer(
        lay: dict,
        *,
        gated_src,
        gated_dst,
        kv_merged_dst,
        has_rope: bool,
        k_scale: float,
        v_scale: float,
        rpa_sm_scale: float,
        rpa_sw: int | None,
        rpa_k_scale: float,
        rpa_v_scale: float,
        rpa_out_norm_eps: float,
        rpa_cfg,
        rpa_one_blk: bool,
        rpa_grp_vec: bool,
        scope2_shapes: tuple,
        skip_s_load: bool,
        skip_s_store: bool,
        prestarted_wo: bool,
        prestarted_wpre: bool,
        next_lay_wo_hbm=None,
        next_lay_wpre_hbm=None,
        next_lay_vecs_hbm=None,
        is_fnorm: bool = False,
        rpa_has_quest: bool = False,
        rpa_quest_smem_base: int = 0,
        k_summary_hbm=None,
    ) -> None:
        v = v_shared
        bkv_sems = (
            rpad_bkv_sems_max
            if rpa_cfg.num_slots == max_slots
            else rpad_bkv_sems_max.at[pl.ds(0, rpa_cfg.num_slots)]
        )

        def _run_rep_b2_call(
            rpad_q_dst,
            rpad_gate_dst,
            qkv_vmem_buf,
            w_qkv_buf,
            w_gate_buf,
            *,
            after_qkv_fn,
        ) -> None:
            _run_rep_b2_vmem_core(
                stream_hbm,
                own_half,
                lay["w_post_hbm"],
                v["s_post"],
                v["post_ff_gain"],
                v["pf_alpha"],
                v["pf_beta"],
                v["next_in_gain"],
                lay["w_qkv_hbm"],
                v["next_s_qkv"],
                lay["w_gate_hbm"],
                v["next_s_gate"],
                cos_sin_ref if has_rope else None,
                out_stream_hbm,
                rpad_q_dst,
                kv_merged_dst,
                rpad_gate_dst,
                w_post_outer,
                w_qkv_buf,
                w_gate_buf,
                s_buf,
                ffn_vmem,
                qkv_vmem_buf,
                post_shard,
                half_a,
                half_b,
                dummy_bf16,
                dummy_bf16,
                w_post_sem,
                w_qkv_sem,
                w_gate_sem,
                s_in_sem,
                s_out_sem,
                b2_ag1_s,
                ag1_r,
                b2_ag2_s,
                b2_ag2_r,
                b2_ag3_s,
                ag3_r,
                ar1a_s,
                ar1a_r,
                ar2b_s,
                ar2b_r,
                world_size=world_size,
                post_ff_eps=post_ff_eps,
                post_ff_scale_input=post_ff_scale_input,
                next_in_eps=next_in_eps,
                next_in_scale_input=next_in_scale_input,
                sharded_moe_in=False,
                qkv_norm_eps=qkv_norm_eps,
                query_scale=query_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                has_rope=has_rope,
                norm_before_s3=False,
                interpret_mode=interpret_mode,
                skip_barrier_signal=True,
                skip_barrier_wait=True,
                skip_stream_load=True,
                skip_stream_store=skip_s_store,
                prestarted_w_post_dma=True,
                prestarted_w_qkv_dma=(not defer_b2_weights),
                prestarted_w_gate_dma=(not defer_b2_weights),
                gate_dst_ref=rpad_gate_dst,
                after_qkv_epi_fn=after_qkv_fn,
                defer_stream_store_wait=(not skip_s_store),
            )

        def _scope1(*s1_refs) -> None:
            moe_s1 = list(s1_refs[:step_c_n_moe_scope1])
            b1_s1 = s1_refs[step_c_n_moe_scope1 : step_c_n_moe_scope1 + step_c_n_b1_scope1]
            b1_i_s1 = s1_refs[step_c_n_moe_scope1 + step_c_n_b1_scope1 :]
            if split_b2_rpad:
                w_b_s1, qkv_vmem_s1 = b1_i_s1[-2], b1_i_s1[-1]
                w_pre_s1 = w_b_s1.at[:, pl.ds(0, pre_cols)]
                w_qkv_s1 = w_b_s1.at[:, pl.ds(0, qkv_cols)]
                w_gate_s1 = w_b_s1.at[:, pl.ds(qkv_cols, gate_cols)]
            elif defer_b2_weights:
                qkv_vmem_s1 = w_qkv_s1 = w_gate_s1 = None
                w_pre_s1 = b1_i_s1[-1]
            else:
                qkv_vmem_s1 = None
                w_pre_s1 = w_pre_outer
                w_qkv_s1 = w_qkv_outer
                w_gate_s1 = w_gate_outer

            o_it = iter(moe_outer_refs)
            s1_it = iter(moe_s1)
            stitched = [next(s1_it) if flg else next(o_it) for flg in step_c_moe_is_scope1]
            msc = _unpack_muse_sparse_scratch(
                iter(stitched),
                ep=world_size,
                scale_block=scale_block,
                num_replicas=num_replicas,
                return_sharded=False,
                cfg=cfg,
            )
            s1_b_it = iter(b1_s1)
            w_router_buf = next(s1_b_it)
            send_half = next(s1_b_it)
            mate_recv = next(s1_b_it)
            scatter_ref = next(s1_b_it)
            own_chunk = next(s1_b_it)
            sq_buf = next(s1_b_it)
            pre_sh = next(s1_b_it)
            logits_vmem = next(s1_b_it)
            router_vmem = next(s1_b_it) if not is_r16 else logits_vmem
            expert_in_vmem = next(s1_b_it) if not use_3d_x else None
            if interpret_mode:
                wo_buf, w_pre_buf = b1_i_s1
            else:
                wo_buf = (
                    wo_buf_outer
                    if prestarted_wo
                    else _alias_wo_buf(
                        msc["w1_buf"], msc["w2_buf"], w_mode=msc["w_mode"], o_in=o_in, half=half
                    )
                )
                w_pre_buf = w_pre_s1

            plan_holder = []

            def _during_ag_exp_ici() -> None:
                plan_holder.append(
                    plan_and_prime_muse_sparse_from_vmem(
                        me,
                        logits_vmem,
                        lay["bias_ref"],
                        v["post_exp_norm"],
                        lay["w1_u32"],
                        lay["s1_ref"],
                        lay["w2_u32"],
                        lay["s2_ref"],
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
                        rep_w1_u32=lay["rep_w1_u32"],
                        rep_s1_ref=lay["rep_s1_ref"],
                        rep_w2_u32=lay["rep_w2_u32"],
                        rep_s2_ref=lay["rep_s2_ref"],
                        replica_meta_ref=lay["rep_meta_ref"],
                        owner_load_smem=msc["owner_load_smem"],
                        moved_flag_smem=msc["moved_flag_smem"],
                        local_suppress_smem=msc["local_suppress_smem"],
                        holder_slot_expert_smem=msc["holder_slot_expert_smem"],
                        holder_cand_smem=msc["holder_cand_smem"],
                        spec_slot_ref=lay["spec_slot_ref"],
                        free_params_ref=lay["free_params_ref"],
                        ep=world_size,
                        batch_size=rows,
                        scale_block=scale_block,
                        num_replicas=num_replicas,
                        replica_cost_mode=replica_cost_mode,
                        cfg=cfg,
                        zero_and_pack=True,
                        **_plan_valid_tokens_kw(lay, rows),
                    )
                )

            _run_rep_b1_vmem_core(
                stream_hbm,
                gated_src,
                lay["wo_hbm"],
                v["wo_scale"],
                v["pa_alpha"],
                v["pa_beta"],
                v["pre_ff_gain"],
                lay["w_pre_hbm"],
                v["w_pre_scale"],
                lay["w_rtr_hbm"],
                v["pre_exp_gain"],
                out_stream_hbm,
                logits_vmem,
                None if use_3d_x else expert_in_vmem,
                wo_buf,
                w_pre_buf,
                w_router_buf,
                s_buf,
                router_vmem,
                dummy_f32,
                ffn_vmem,
                send_half,
                mate_recv,
                own_half,
                scatter_ref,
                own_chunk,
                sq_buf,
                pre_sh,
                half_a,
                half_b,
                dummy_bf16,
                dummy_f32,
                msc["w1_sem"],
                w_pre_sem,
                w_router_sem,
                s_in_sem,
                s_out_sem,
                ar1a_s,
                ar1a_r,
                ar1b_s,
                ar1b_r,
                ar2a_s,
                ar2a_r,
                ar2b_s,
                ar2b_r,
                ag1_s,
                ag1_r,
                ag2_s,
                ag2_r,
                ag3_s,
                ag3_r,
                world_size=world_size,
                pa_eps=pa_eps,
                pre_ff_eps=pre_ff_eps,
                pre_ff_scale_input=pre_ff_scale_input,
                router_multiplier=router_multiplier,
                pre_exp_eps=pre_exp_eps,
                pre_exp_scale_input=pre_exp_scale_input,
                use_w8a8=False,
                router_d2d_overlap=False,
                skip_barrier_signal=False,
                skip_barrier_wait=False,
                skip_stream_load=skip_s_load,
                skip_stream_store=True,
                prestarted_wo_dma=prestarted_wo,
                prestarted_w_pre_dma=prestarted_wpre,
                during_ag_exp_ici_fn=_during_ag_exp_ici,
                out_expert_3d_ref=msc["x_3d_buf"] if use_3d_x else None,
            )

            def _on_experts_done() -> None:
                pltpu.make_async_copy(lay["w_post_hbm"], w_post_outer, w_post_sem.at[0]).start()
                if (not defer_b2_weights) and (not is_fnorm):
                    pltpu.make_async_copy(lay["w_qkv_hbm"], w_qkv_s1, w_qkv_sem.at[0]).start()
                    pltpu.make_async_copy(lay["w_gate_hbm"], w_gate_s1, w_gate_sem.at[0]).start()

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
                output_ref=own_half,
                ep=world_size,
                batch_size=rows,
                scale_block=scale_block,
                return_sharded=False,
                ep_axis_name=ep_axis_name,
                cfg=cfg,
                x_is_3d=use_3d_x,
                wait_entry_barrier=False,
                write_output_ref=True,
                on_experts_done_fn=_on_experts_done,
            )
            if split_b2_rpad and (not is_fnorm):
                _run_rep_b2_call(
                    rpad_q_outer,
                    rpad_gate_outer,
                    qkv_vmem_s1,
                    w_qkv_s1,
                    w_gate_s1,
                    after_qkv_fn=None,
                )

        pl.run_scoped(_scope1, *step_c_scope1_shapes)

        if is_fnorm:
            _run_rep_fnorm_epilogue(
                moe_out_vmem=own_half,
                w_post_buf=w_post_outer,
                s_post_ref=v["s_post"],
                s_buf=s_buf,
                post_ff_gain_ref=v["post_ff_gain"],
                pf_alpha_ref=v["pf_alpha"],
                pf_beta_ref=v["pf_beta"],
                final_gain_ref=v["next_in_gain"],
                out_hidden_ref=out_hidden_ref,
                post_shard=post_shard,
                half_a=half_a,
                half_b=half_b,
                w_post_sem=w_post_sem,
                b2_ag1_s=b2_ag1_s,
                ag1_r=ag1_r,
                b2_ag2_s=b2_ag2_s,
                b2_ag2_r=b2_ag2_r,
                b2_ag3_s=b2_ag3_s,
                ag3_r=ag3_r,
                me=me,
                world_size=world_size,
                rows=rows,
                post_cols=post_cols,
                hidden=2 * half,
                post_ff_eps=post_ff_eps,
                post_ff_scale_input=post_ff_scale_input,
                final_eps=final_eps_b,
                final_scale_input=final_scale_input_b,
            )
            return

        has_init_sv_lay = bool(getattr(rpa_cfg, "hoist_new_kv", False) or rpa_grp_vec)

        def _finish_rep_rpad(
            rpad_q_vmem,
            rpad_gate_vmem,
            bkv_vmem_ref,
            state_vmem_ref,
            o_vmem_ref,
            kv_write_vmem_ref,
            init_sv_vmem_ref,
            pre_state,
            quest_refs=(None, None, None),
        ) -> None:
            # Overlap Layer B's wo (4..8 MiB), optional w_pre (2..4 MiB), & packed vecs (~300 KiB) DMAs with Layer A's RPAd!
            if next_lay_vecs_hbm is not None:
                pltpu.make_async_copy(next_lay_vecs_hbm, vecs_vmem, s_out_sem.at[0]).start()
            if not interpret_mode:
                if next_lay_wo_hbm is not None and prestart_wo:
                    pltpu.make_async_copy(
                        next_lay_wo_hbm.at[:, pl.ds(other_c0, half)],
                        wo_buf_outer.at[0],
                        msc_outer["w1_sem"].at[0],
                    ).start()
                    pltpu.make_async_copy(
                        next_lay_wo_hbm.at[:, pl.ds(own_c0, half)],
                        wo_buf_outer.at[1],
                        msc_outer["w1_sem"].at[1],
                    ).start()
                if next_lay_wpre_hbm is not None and prestart_wpre:
                    pltpu.make_async_copy(
                        next_lay_wpre_hbm,
                        w_pre_outer,
                        w_pre_sem.at[0],
                    ).start()

            if rpa_kv_pack_bd4:
                _q_roll_bd4_inplace(rpad_q_vmem, interpret_mode=interpret_mode)
                q_for_rpa = rpad_q_vmem
            elif world_size == 16:
                q_for_rpa = rpad_q_vmem.at[:, pl.ds(0, 8), :]
            else:
                q_for_rpa = rpad_q_vmem

            _run_rpad_vmem_core(
                kv_lens_ref=kv_lens_ref,
                page_indices_ref=lay["page_indices_ref"],
                cu_q_lens_ref=cu_q_lens_ref,
                cu_kv_lens_ref=cu_kv_lens_ref,
                distribution_ref=lay["distribution_ref"],
                q_vmem_ref=q_for_rpa,
                kv_merged_vmem_ref=kv_merged_dst,
                gate_vmem_ref=rpad_gate_vmem,
                kv_cache_hbm_ref=lay["kv_cache_hbm"],
                o_out_vmem_ref=gated_dst,
                updated_kv_cache_hbm_ref=None,
                bkv_vmem_ref=bkv_vmem_ref,
                state_vmem_ref=state_vmem_ref,
                o_vmem_ref=o_vmem_ref,
                kv_write_vmem_ref=kv_write_vmem_ref,
                init_sv_vmem_ref=init_sv_vmem_ref,
                written_cnt_smem_ref=written_cnt_smem_ref,
                bkv_sems=bkv_sems,
                cache_write_sem=None,
                sm_scale=rpa_sm_scale,
                sliding_window=rpa_sw,
                k_scale=rpa_k_scale,
                v_scale=rpa_v_scale,
                cfg=rpa_cfg,
                one_block_per_seq=rpa_one_blk,
                decode_query_size=1,
                in_kernel_pack2=True,
                has_gate=True,
                out_norm_eps=rpa_out_norm_eps,
                kv_pack_dense2=rpa_kv_pack_dense2,
                interpret_mode=interpret_mode,
                prestarted_bkv_state=pre_state,
                use_grp_vec=rpa_grp_vec,
                skip_kv_write=True,
                kv_pack_bd4=rpa_kv_pack_bd4,
                **(
                    dict(
                        k_summary_hbm_ref=k_summary_hbm,
                        quest_kmm_vmem_ref=quest_refs[0],
                        quest_sc_vmem_ref=quest_refs[1],
                        quest_words_vmem_ref=quest_refs[2],
                        quest_dma_sem=quest_dma_sem,
                        quest_smem_base=rpa_quest_smem_base,
                    )
                    if (
                        rpa_has_quest
                        and k_summary_hbm is not None
                        and quest_refs[0] is not None
                        and quest_dma_sem is not None
                    )
                    else {}
                ),
            )
            if next_lay_vecs_hbm is not None:
                pltpu.make_async_copy(next_lay_vecs_hbm, vecs_vmem, s_out_sem.at[0]).wait()
            if not skip_s_store:
                if use_hr_rep:
                    half_r = rows // 2
                    parity = me & jnp.int32(1)
                    my_r0 = pl.multiple_of(parity * half_r, 16)
                    mate_r0 = pl.multiple_of((jnp.int32(1) - parity) * half_r, 16)
                    _dma_wait(out_stream_hbm.at[pl.ds(my_r0, half_r), :], s_out_sem.at[0])
                    _dma_wait(out_stream_hbm.at[pl.ds(mate_r0, half_r), :], s_out_sem.at[1])
                else:
                    _dma_wait(out_stream_hbm, s_out_sem.at[0])

        if defer_b2_weights:
            def _scope2_rep_defer(*s2_shared) -> None:
                rpad_q_vmem, rpad_gate_vmem, bkv_vmem_ref = s2_shared

                def _b2_rep_inner(qkv_vmem_s2, w_qkv_s2, w_gate_s2):
                    pre_holder = []

                    def _after_qkv_epi() -> None:
                        pre_holder.append(
                            prepare_and_start_rpad_dmas(
                                kv_lens_ref=kv_lens_ref,
                                page_indices_ref=lay["page_indices_ref"],
                                cu_q_lens_ref=cu_q_lens_ref,
                                cu_kv_lens_ref=cu_kv_lens_ref,
                                distribution_ref=lay["distribution_ref"],
                                kv_cache_hbm_ref=lay["kv_cache_hbm"],
                                bkv_vmem_ref=bkv_vmem_ref,
                                bkv_sems=bkv_sems,
                                sliding_window=rpa_sw,
                                cfg=rpa_cfg,
                                one_block_per_seq=rpa_one_blk,
                                decode_query_size=1,
                                kv_pack_dense2=rpa_kv_pack_dense2,
                                interpret_mode=interpret_mode,
                                b_tokens=rows,
                                init_sv_vmem_ref=(bkv_vmem_ref if has_init_sv_lay else None),
                                use_grp_vec=rpa_grp_vec,
                                kv_pack_bd4=rpa_kv_pack_bd4,
                            )
                        )

                    _run_rep_b2_call(
                        rpad_q_vmem,
                        rpad_gate_vmem,
                        qkv_vmem_s2,
                        w_qkv_s2,
                        w_gate_s2,
                        after_qkv_fn=_after_qkv_epi,
                    )
                    return pre_holder[0]

                pre_state = pl.run_scoped(_b2_rep_inner, scope2_shapes[0], *b2_weight_shapes)

                def _rpad_rep_inner(*rpad_tail_refs) -> None:
                    r_it = iter(rpad_tail_refs)
                    state_vmem_ref = next(r_it)
                    o_vmem_ref = next(r_it)
                    init_sv_vmem_ref = next(r_it) if has_init_sv_lay else None
                    quest_refs = _unpack_rpad_quest_refs(r_it, has_quest=rpa_has_quest)
                    _finish_rep_rpad(
                        rpad_q_vmem,
                        rpad_gate_vmem,
                        bkv_vmem_ref,
                        state_vmem_ref,
                        o_vmem_ref,
                        None,
                        init_sv_vmem_ref,
                        pre_state,
                        quest_refs,
                    )

                pl.run_scoped(_rpad_rep_inner, *scope2_shapes[4:])

            pl.run_scoped(_scope2_rep_defer, *scope2_shapes[1:4])
        else:
            def _scope2(*s2_refs) -> None:
                s2_it = iter(s2_refs)
                if split_b2_rpad and (not is_fnorm):
                    qkv_vmem_slice = None
                    rpad_q_vmem = rpad_q_outer
                    rpad_gate_vmem = rpad_gate_outer
                    bkv_vmem_ref = next(s2_it)
                    state_vmem_ref = next(s2_it)
                    o_vmem_ref = next(s2_it)
                    kv_write_vmem_ref = None
                    init_sv_vmem_ref = next(s2_it) if has_init_sv_lay else None
                    quest_refs = _unpack_rpad_quest_refs(s2_it, has_quest=rpa_has_quest)
                else:
                    qkv_vmem_slice = next(s2_it)
                    (
                        rpad_q_vmem,
                        _,
                        rpad_gate_vmem,
                        bkv_vmem_ref,
                        state_vmem_ref,
                        o_vmem_ref,
                        kv_write_vmem_ref,
                        init_sv_vmem_ref,
                    ) = _unpack_rpad_scope_refs(
                        s2_it,
                        rpa_skip_kv_write=True,
                        rpa_kv_pack_dense2=rpa_kv_pack_dense2,
                        rpa_kv_pack_bd4=rpa_kv_pack_bd4,
                        rpa_cfg=rpa_cfg,
                        rpa_use_grp_vec=rpa_grp_vec,
                    )
                    quest_refs = _unpack_rpad_quest_refs(s2_it, has_quest=rpa_has_quest)
                pre_holder = []

                def _after_qkv_epi() -> None:
                    pre_holder.append(
                        prepare_and_start_rpad_dmas(
                            kv_lens_ref=kv_lens_ref,
                            page_indices_ref=lay["page_indices_ref"],
                            cu_q_lens_ref=cu_q_lens_ref,
                            cu_kv_lens_ref=cu_kv_lens_ref,
                            distribution_ref=lay["distribution_ref"],
                            kv_cache_hbm_ref=lay["kv_cache_hbm"],
                            bkv_vmem_ref=bkv_vmem_ref,
                            bkv_sems=bkv_sems,
                            sliding_window=rpa_sw,
                            cfg=rpa_cfg,
                            one_block_per_seq=rpa_one_blk,
                            decode_query_size=1,
                            kv_pack_dense2=rpa_kv_pack_dense2,
                            interpret_mode=interpret_mode,
                            b_tokens=rows,
                            init_sv_vmem_ref=init_sv_vmem_ref,
                            use_grp_vec=rpa_grp_vec,
                            kv_pack_bd4=rpa_kv_pack_bd4,
                        )
                    )

                if split_b2_rpad and (not is_fnorm):
                    _after_qkv_epi()
                else:
                    _run_rep_b2_call(
                        rpad_q_vmem,
                        rpad_gate_vmem,
                        qkv_vmem_slice,
                        w_qkv_outer,
                        w_gate_outer,
                        after_qkv_fn=_after_qkv_epi,
                    )

                _finish_rep_rpad(
                    rpad_q_vmem,
                    rpad_gate_vmem,
                    bkv_vmem_ref,
                    state_vmem_ref,
                    o_vmem_ref,
                    kv_write_vmem_ref,
                    init_sv_vmem_ref,
                    pre_holder[0],
                    quest_refs,
                )

            pl.run_scoped(_scope2, *scope2_shapes)

    pltpu.make_async_copy(lay_a["vecs_hbm"], vecs_vmem, s_out_sem.at[0]).start()
    pltpu.make_async_copy(lay_a["vecs_hbm"], vecs_vmem, s_out_sem.at[0]).wait()
    _run_layer(
        lay_a,
        gated_src=gated_in_ref,
        gated_dst=out_gated_ref,
        kv_merged_dst=out_kv_merged_a,
        has_rope=has_rope_a,
        k_scale=k_scale_a,
        v_scale=v_scale_a,
        rpa_sm_scale=rpa_sm_scale_a,
        rpa_sw=rpa_sliding_window_a,
        rpa_k_scale=rpa_k_scale_a,
        rpa_v_scale=rpa_v_scale_a,
        rpa_out_norm_eps=rpa_out_norm_eps_a,
        rpa_cfg=rpa_cfg_a,
        rpa_one_blk=rpa_one_blk_a,
        rpa_grp_vec=rpa_grp_vec_a,
        scope2_shapes=step_c_scope2_shapes_a,
        skip_s_load=False,
        skip_s_store=True,
        prestarted_wo=False,
        prestarted_wpre=False,
        next_lay_wo_hbm=lay_b["wo_hbm"],
        next_lay_wpre_hbm=lay_b["w_pre_hbm"],
        next_lay_vecs_hbm=lay_b["vecs_hbm"],
        rpa_has_quest=has_quest_a,
        rpa_quest_smem_base=quest_smem_base_a,
        k_summary_hbm=k_summary_a_hbm,
    )
    _run_layer(
        lay_b,
        gated_src=out_gated_ref,
        gated_dst=out_gated_ref,
        kv_merged_dst=out_kv_merged_b,
        has_rope=has_rope_b,
        k_scale=k_scale_b,
        v_scale=v_scale_b,
        rpa_sm_scale=rpa_sm_scale_b,
        rpa_sw=rpa_sliding_window_b,
        rpa_k_scale=rpa_k_scale_b,
        rpa_v_scale=rpa_v_scale_b,
        rpa_out_norm_eps=rpa_out_norm_eps_b,
        rpa_cfg=rpa_cfg_b,
        rpa_one_blk=rpa_one_blk_b,
        rpa_grp_vec=rpa_grp_vec_b,
        scope2_shapes=(() if final_norm_only_b else step_c_scope2_shapes_b),
        skip_s_load=True,
        skip_s_store=final_norm_only_b,
        prestarted_wo=(prestart_wo and (wo_buf_outer is not None) and (not interpret_mode)),
        prestarted_wpre=(prestart_wpre and (not interpret_mode)),
        next_lay_wo_hbm=None,
        next_lay_wpre_hbm=None,
        next_lay_vecs_hbm=None,
        is_fnorm=final_norm_only_b,
        rpa_has_quest=has_quest_b,
        rpa_quest_smem_base=quest_smem_base_b,
        k_summary_hbm=k_summary_b_hbm,
    )


def b1_moe_b2_rpad_k2_replicated_b16_jax(
    rank: jax.Array,
    stream: jax.Array,
    gated_attn: jax.Array,
    kv_lens: jax.Array,
    page_indices_a: jax.Array,
    cu_q_lens: jax.Array,
    cu_kv_lens: jax.Array,
    distribution_a: jax.Array,
    # Layer A weights (13 tensors)
    wo_a: jax.Array,
    w_pre_a: jax.Array,
    w_rtr_a: jax.Array,
    bias_a: jax.Array,
    w1_a: jax.Array,
    s1_a: jax.Array,
    w2_a: jax.Array,
    s2_a: jax.Array,
    w_post_a: jax.Array,
    w_qkv_a: jax.Array,
    w_gate_a: jax.Array,
    vecs_f32_a: jax.Array,
    kv_cache_a: jax.Array,
    # Layer B weights (13 tensors)
    wo_b: jax.Array,
    w_pre_b: jax.Array,
    w_rtr_b: jax.Array,
    bias_b: jax.Array,
    w1_b: jax.Array,
    s1_b: jax.Array,
    w2_b: jax.Array,
    s2_b: jax.Array,
    w_post_b: jax.Array,
    w_qkv_b: jax.Array,
    w_gate_b: jax.Array,
    vecs_f32_b: jax.Array,
    kv_cache_b: jax.Array,
    # Optional shared / per-layer inputs
    cos_sin_step: jax.Array | None = None,
    page_indices_b: jax.Array | None = None,
    distribution_b: jax.Array | None = None,
    rep_w1_a: jax.Array | None = None,
    rep_s1_a: jax.Array | None = None,
    rep_w2_a: jax.Array | None = None,
    rep_s2_a: jax.Array | None = None,
    replica_meta_a: jax.Array | None = None,
    rep_w1_b: jax.Array | None = None,
    rep_s1_b: jax.Array | None = None,
    rep_w2_b: jax.Array | None = None,
    rep_s2_b: jax.Array | None = None,
    replica_meta_b: jax.Array | None = None,
    spec_home_slot_a: jax.Array | None = None,
    spec_home_slot_b: jax.Array | None = None,
    free_params_a: jax.Array | None = None,
    free_params_b: jax.Array | None = None,
    layer_idx_a: jax.Array | None = None,
    layer_idx_b: jax.Array | None = None,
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
    has_rope_a: bool = True,
    has_rope_b: bool = True,
    k_scale_a: float = 1.0,
    v_scale_a: float = 1.0,
    k_scale_b: float = 1.0,
    v_scale_b: float = 1.0,
    rpa_sm_scale_a: float = 1.0,
    rpa_sliding_window_a: int | None = None,
    rpa_k_scale_a: float = 1.0,
    rpa_v_scale_a: float = 1.0,
    rpa_out_norm_eps_a: float = 1e-5,
    rpa_mode_str_a: str | None = None,
    rpa_sm_scale_b: float = 1.0,
    rpa_sliding_window_b: int | None = None,
    rpa_k_scale_b: float = 1.0,
    rpa_v_scale_b: float = 1.0,
    rpa_out_norm_eps_b: float = 1e-5,
    rpa_mode_str_b: str | None = None,
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
    replica_cost_mode: str = "active",
    ep_axis_name: str = "model",
    config: SparseDecodeConfig | None = None,
    collective_id: int = _W8_CID_BASE + 75,
    interpret: bool = False,
    prestart_wo: bool = True,
    prestart_wpre: bool = False,
    defer_b2_weights: bool | None = None,
    final_norm_only_b: bool = False,
    final_eps_b: float = 1e-5,
    final_scale_input_b: bool = False,
    k_summary_a: jax.Array | None = None,
    k_summary_b: jax.Array | None = None,
    chip_pair_moe: bool = True,
):
    """Fused K=2 replicated ``B=1..16`` (and ``TP=16 B=32``) Step (c) superkernel."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    if kv_pack_bd4:
        if world_size != 16:
            raise ValueError(f"K=2 replicated kv_pack_bd4 requires world_size=16, got {world_size}")
        kv_pack_dense2 = False
    orig_rows = int(gated_attn.shape[0])
    if orig_rows in (1, 2, 4):
        stream, gated_attn, cos_sin_step = _pad_rep_b16_inputs_to_8(
            stream, gated_attn, cos_sin_step
        )
        orig_max_seqs = int(kv_lens.shape[0])
        kv_lens, page_indices_a, cu_q_lens, cu_kv_lens = _pad_rep_rpad_meta_to_8(
            kv_lens, page_indices_a, cu_q_lens, cu_kv_lens
        )
        if page_indices_b is not None and orig_max_seqs < 8:
            pps_b_in = int(page_indices_b.shape[0]) // max(1, orig_max_seqs)
            page_indices_b = jnp.pad(page_indices_b, (0, (8 - orig_max_seqs) * pps_b_in))
    rows, o_in = gated_attn.shape
    pre_cols = int(w_pre_a.shape[1])
    post_cols = int(w_post_a.shape[1])
    qkv_cols = int(w_qkv_a.shape[1])
    gate_cols = int(w_gate_a.shape[1])
    layout = step_c_vecs_f32_layout(
        pre_cols=pre_cols, post_cols=post_cols, qkv_cols=qkv_cols, gate_cols=gate_cols
    )
    v_a_2d = vecs_f32_a.reshape(1, -1).astype(jnp.float32)
    v_b_2d = vecs_f32_b.reshape(1, -1).astype(jnp.float32)
    _validate_k2_layer_parity(
        wo_a=wo_a,
        wo_b=wo_b,
        w_pre_a=w_pre_a,
        w_pre_b=w_pre_b,
        w_rtr_a=w_rtr_a,
        w_rtr_b=w_rtr_b,
        bias_a=bias_a,
        bias_b=bias_b,
        w1_a=w1_a,
        w1_b=w1_b,
        s1_a=s1_a,
        s1_b=s1_b,
        w2_a=w2_a,
        w2_b=w2_b,
        s2_a=s2_a,
        s2_b=s2_b,
        w_post_a=w_post_a,
        w_post_b=w_post_b,
        w_qkv_a=w_qkv_a,
        w_qkv_b=w_qkv_b,
        w_gate_a=w_gate_a,
        w_gate_b=w_gate_b,
        v_a_2d=v_a_2d,
        v_b_2d=v_b_2d,
        rep_w1_a=rep_w1_a,
        rep_w1_b=rep_w1_b,
        rep_s1_a=rep_s1_a,
        rep_s1_b=rep_s1_b,
        rep_w2_a=rep_w2_a,
        rep_w2_b=rep_w2_b,
        rep_s2_a=rep_s2_a,
        rep_s2_b=rep_s2_b,
        replica_meta_a=replica_meta_a,
        replica_meta_b=replica_meta_b,
    )
    eff_has_rope_b = bool(has_rope_b and not final_norm_only_b)
    v_slices_a = {nm: v_a_2d[0, off : off + w] for nm, off, w in layout}
    st = _prepare_rep_b16_setup(
        rank,
        stream,
        gated_attn,
        wo_a,
        v_slices_a["wo_scale"],
        v_slices_a["pa_alpha"],
        v_slices_a["pa_beta"],
        v_slices_a["pre_ff_gain"],
        w_pre_a,
        v_slices_a["w_pre_scale"],
        w_rtr_a,
        v_slices_a["pre_exp_gain"],
        bias_a,
        w1_a,
        s1_a,
        w2_a,
        s2_a,
        v_slices_a["post_exp_norm"],
        w_post_a,
        v_slices_a["s_post"],
        v_slices_a["post_ff_gain"],
        v_slices_a["pf_alpha"],
        v_slices_a["pf_beta"],
        v_slices_a["next_in_gain"],
        w_qkv_a,
        v_slices_a["next_s_qkv"],
        w_gate_a,
        v_slices_a["next_s_gate"],
        cos_sin_step if (has_rope_a or eff_has_rope_b) else None,
        rep_w1_a,
        rep_s1_a,
        rep_w2_a,
        rep_s2_a,
        replica_meta_a,
        spec_home_slot_a,
        free_params_a,
        world_size=world_size,
        fuse_qkv_epi=True,
        config=config,
        interpret=interpret,
    )
    if rpa_mode_str_a is None:
        from sglang_tpu.envs import envs as tpu_envs

        rpa_mode_str_a = str(tpu_envs.SGLANG_TPU_RPA_V3_DECODE_FAST.get()).strip()
    if rpa_mode_str_b is None:
        rpa_mode_str_b = rpa_mode_str_a

    eff_sw_a = None if (rpa_sliding_window_a is None or rpa_sliding_window_a <= 0) else int(rpa_sliding_window_a)
    eff_sw_b = (
        None
        if (final_norm_only_b or rpa_sliding_window_b is None or rpa_sliding_window_b <= 0)
        else int(rpa_sliding_window_b)
    )
    pg_b_in = page_indices_a if page_indices_b is None else page_indices_b
    kv_flat_a, eff_pg_a = _flatten_kv_cache_and_pages(kv_cache_a, page_indices_a, layer_idx_a)
    kv_flat_b, eff_pg_b = _flatten_kv_cache_and_pages(kv_cache_b, pg_b_in, layer_idx_b)
    has_hetero_b_meta = distribution_b is not None
    eff_dist_b = distribution_a if distribution_b is None else distribution_b

    max_num_seqs = int(kv_lens.shape[0])
    pps_a = int(eff_pg_a.shape[0]) // max(1, max_num_seqs)
    pps_b = int(eff_pg_b.shape[0]) // max(1, max_num_seqs)
    phys_a = int(kv_flat_a.shape[1])
    phys_b = int(kv_flat_b.shape[1])
    dist_len_a = int(distribution_a.shape[0])
    dist_len_b = int(eff_dist_b.shape[0])
    sh_grp_a = max_num_seqs // (dist_len_a - 3) if (dist_len_a > 3 and max_num_seqs % (dist_len_a - 3) == 0) else 0
    sh_grp_b = max_num_seqs // (dist_len_b - 3) if (dist_len_b > 3 and max_num_seqs % (dist_len_b - 3) == 0) else 0

    plan_a = _build_rpad_scope_plan(
        world_size=world_size,
        rows=rows,
        qkv_cols=qkv_cols,
        max_num_seqs=max_num_seqs,
        pages_per_seq=pps_a,
        phys_page_rows=phys_a,
        kv_dtype=kv_flat_a.dtype,
        sliding_window=eff_sw_a,
        rpa_mode_str=rpa_mode_str_a,
        kv_pack_dense2=kv_pack_dense2,
        kv_pack_bd4=kv_pack_bd4,
        shared_group_size=sh_grp_a,
        has_shared_prefix=(dist_len_a > 3),
        allow_large_b=False,
        replicated=True,
        k_summary=k_summary_a,
        extra_smem_words=(int(eff_pg_b.size) if (pg_b_in is not page_indices_a) else 0),
    )
    plan_b = (
        plan_a
        if final_norm_only_b
        else _build_rpad_scope_plan(
            world_size=world_size,
            rows=rows,
            qkv_cols=qkv_cols,
            max_num_seqs=max_num_seqs,
            pages_per_seq=pps_b,
            phys_page_rows=phys_b,
            kv_dtype=kv_flat_b.dtype,
            sliding_window=eff_sw_b,
            rpa_mode_str=rpa_mode_str_b,
            kv_pack_dense2=kv_pack_dense2,
            kv_pack_bd4=kv_pack_bd4,
            shared_group_size=sh_grp_b,
            has_shared_prefix=(dist_len_b > 3),
            allow_large_b=False,
            replicated=True,
            k_summary=k_summary_b,
            extra_smem_words=(int(eff_pg_a.size) if (pg_b_in is not page_indices_a) else 0),
        )
    )

    vmem, hbm, smem, sem = pltpu.VMEM, pltpu.HBM, pltpu.SMEM, pltpu.SemaphoreType.DMA
    v_sp, h_sp = pl.BlockSpec(memory_space=vmem), pl.BlockSpec(memory_space=hbm)
    max_slots = max(plan_a["cfg"].num_slots, plan_b["cfg"].num_slots)
    max_smem = max(plan_a["smem_words"], plan_b["smem_words"])
    has_quest_a = bool(plan_a["has_quest"])
    has_quest_b = bool((not final_norm_only_b) and plan_b["has_quest"])
    any_quest = has_quest_a or has_quest_b
    q_sem_slots = max(
        plan_a["n_kmm_slots"] if has_quest_a else 0,
        plan_b["n_kmm_slots"] if has_quest_b else 0,
    )
    outer_rpad_meta = [
        smem((max_smem,), jnp.int32),
        *([sem((max_slots,))] if world_size == 8 else []),
        *(
            ([sem((q_sem_slots,))])
            if _need_outer_quest_sem(
                world_size=world_size,
                rpa_num_slots=max_slots,
                rpa_skip_kv_write=True,
                has_quest=any_quest,
                quest_sem_slots=q_sem_slots,
                max_aliased_sems=16,
                base_off=9,
            )
            else []
        ),
    ]
    bkv_bytes_a = (
        plan_a["cfg"].num_slots
        * plan_a["slot_pg"]
        * phys_a
        * (4 * 128 * jnp.dtype(kv_flat_a.dtype).itemsize)
    )
    bkv_bytes_b = (
        plan_b["cfg"].num_slots
        * plan_b["slot_pg"]
        * phys_b
        * (4 * 128 * jnp.dtype(kv_flat_b.dtype).itemsize)
    )
    has_shared_lc = (sh_grp_a > 0) or (sh_grp_b > 0)
    all_shared_fp8 = (
        has_shared_lc
        and (sh_grp_a == 0 or bool(plan_a["cfg"].shared_fp8_qkpv))
        and (sh_grp_b == 0 or bool(plan_b["cfg"].shared_fp8_qkpv))
    )
    # Wave-32/34/37/41 (w48/w50/w53/w57): keep 16 MiB unsplit on B<=8 shfp8 (preserves B=8 512B
    # sh8 c=8192 s=4 unsplit win) and 8 MiB on B=16 (live XProf #8544 proved TP=8 512B B=16 sh16
    # c=8192 s=3 regresses K2_full_swa +344..+402 us/step vs c=4096 s=4 8 MiB unsplit); for TP=8
    # LC > rep_split_limit_bytes, defer_b2_weights frees 18 MiB w_b_outer before RPAd.
    rep_split_limit_bytes = (16 if (all_shared_fp8 and rows <= 8) else 8) * 1024**2
    rep_bkv_max = max(bkv_bytes_a, bkv_bytes_b)
    auto_defer_b2 = (
        (world_size == 8)
        and has_shared_lc
        and (rep_split_limit_bytes < rep_bkv_max <= 20 * 1024**2)
    )
    eff_defer_b2 = (not st["interpret_mode"]) and (
        auto_defer_b2 if defer_b2_weights is None else bool(defer_b2_weights)
    )
    split_b2_rpad = (
        (not eff_defer_b2)
        and (not st["interpret_mode"])
        and (world_size == 8)
        and has_shared_lc
        and rep_bkv_max > rep_split_limit_bytes
    )
    b2_weight_shapes = (
        (vmem((st["hidden"], qkv_cols), w_qkv_a.dtype), vmem((st["hidden"], gate_cols), w_gate_a.dtype))
        if eff_defer_b2
        else ()
    )
    if split_b2_rpad:
        wb_idx = st["step_c_n_moe_outer"]
        w_b_shape = st["step_c_outer_scratch"][wb_idx]
        outer_base = (
            st["step_c_outer_scratch"][:wb_idx]
            + st["step_c_outer_scratch"][wb_idx + 1 :]
        )
        eff_scope1_shapes = (
            *st["step_c_scope1_shapes"],
            w_b_shape,
            vmem((rows, qkv_cols), jnp.bfloat16),
        )
        eff_scope2_a = plan_a["scope2_shapes"][3:]
        eff_scope2_b = plan_b["scope2_shapes"][3:]
        outer_scratch = (
            *outer_base,
            *outer_rpad_meta,
            vmem(v_a_2d.shape, jnp.float32),
            vmem((rows, 16, 128), jnp.bfloat16),
            vmem((rows, o_in), jnp.bfloat16),
        )
    elif eff_defer_b2:
        wb_idx = st["step_c_n_moe_outer"]
        outer_base = (
            st["step_c_outer_scratch"][:wb_idx]
            + st["step_c_outer_scratch"][wb_idx + 1 :]
        )
        eff_scope1_shapes = (
            *st["step_c_scope1_shapes"],
            vmem((st["hidden"], pre_cols), w_pre_a.dtype),
        )
        eff_scope2_a = plan_a["scope2_shapes"]
        eff_scope2_b = plan_b["scope2_shapes"]
        outer_scratch = (
            *outer_base,
            *outer_rpad_meta,
            vmem(v_a_2d.shape, jnp.float32),
        )
    else:
        eff_scope1_shapes = st["step_c_scope1_shapes"]
        eff_scope2_a = plan_a["scope2_shapes"]
        eff_scope2_b = plan_b["scope2_shapes"]
        outer_scratch = (
            *st["step_c_outer_scratch"],
            *outer_rpad_meta,
            vmem(v_a_2d.shape, jnp.float32),  # shared vecs_vmem (replaces dual VMEM vecs + mid_gated_buf)
        )

    num_rep = st["num_replicas"]
    has_spec = spec_home_slot_a is not None
    has_fp = free_params_a is not None
    if has_spec != (spec_home_slot_b is not None):
        raise ValueError("K=2 requires both spec_home_slot_a and spec_home_slot_b or neither")
    if has_fp != (free_params_b is not None):
        raise ValueError("K=2 requires both free_params_a and free_params_b or neither")
    if num_rep > 0 and any(a is None for a in (rep_w1_b, rep_s1_b, rep_w2_b, rep_s2_b, replica_meta_b)):
        raise ValueError("K=2 requires replica tensors on both layers when num_replicas > 0")

    scalar_args = [jnp.atleast_1d(rank).astype(jnp.int32)]
    if num_rep > 0:
        scalar_args.extend([replica_meta_a, replica_meta_b])
    if has_spec:
        scalar_args.extend([
            jnp.atleast_1d(spec_home_slot_a).astype(jnp.int32),
            jnp.atleast_1d(spec_home_slot_b).astype(jnp.int32),
        ])
    if has_fp:
        scalar_args.extend([
            free_params_a.reshape(-1).astype(jnp.float32),
            free_params_b.reshape(-1).astype(jnp.float32),
        ])
    scalar_args.extend([kv_lens, eff_pg_a, eff_pg_b, cu_q_lens, cu_kv_lens, distribution_a])
    if has_hetero_b_meta:
        scalar_args.append(eff_dist_b)

    use_cs = bool(has_rope_a or eff_has_rope_b)
    if use_cs and cos_sin_step is None:
        raise ValueError("K=2 requires cos_sin_step when has_rope_a or has_rope_b is True")
    cs_in = (
        cos_sin_step[:rows]
        if (use_cs and cos_sin_step.shape[0] != rows)
        else cos_sin_step
    )
    lay_specs = (
        h_sp, h_sp, h_sp, v_sp, h_sp, h_sp, h_sp, h_sp, h_sp, h_sp, h_sp, h_sp, h_sp
    ) + ((h_sp, h_sp, h_sp, h_sp) if num_rep > 0 else ())
    in_specs = (
        (h_sp, v_sp)
        + ((v_sp,) if use_cs else ())
        + lay_specs
        + lay_specs
        + ((h_sp,) if has_quest_a else ())
        + ((h_sp,) if has_quest_b else ())
    )

    lay_a_args = (
        wo_a, w_pre_a, w_rtr_a, bias_a.reshape(1, _E_TOTAL),
        w1_a, s1_a, w2_a, s2_a, w_post_a, w_qkv_a, w_gate_a, v_a_2d, kv_flat_a,
    ) + ((rep_w1_a, rep_s1_a, rep_w2_a, rep_s2_a) if num_rep > 0 else ())
    lay_b_args = (
        wo_b, w_pre_b, w_rtr_b, bias_b.reshape(1, _E_TOTAL),
        w1_b, s1_b, w2_b, s2_b, w_post_b, w_qkv_b, w_gate_b, v_b_2d, kv_flat_b,
    ) + ((rep_w1_b, rep_s1_b, rep_w2_b, rep_s2_b) if num_rep > 0 else ())
    quest_args = (
        *(
            (
                plan_a["k_sum_in"]
                if st["interpret_mode"]
                else pltpu.with_memory_space_constraint(plan_a["k_sum_in"], hbm),
            )
            if has_quest_a
            else ()
        ),
        *(
            (
                plan_b["k_sum_in"]
                if st["interpret_mode"]
                else pltpu.with_memory_space_constraint(plan_b["k_sum_in"], hbm),
            )
            if has_quest_b
            else ()
        ),
    )

    call_args = (
        *scalar_args,
        stream.astype(jnp.float32),
        gated_attn.astype(jnp.bfloat16),
        *([cs_in] if use_cs else []),
        *lay_a_args,
        *lay_b_args,
        *quest_args,
    )
    kv_out_shape = jax.ShapeDtypeStruct((rows, 1, 4, 128), jnp.float8_e4m3fn)
    if final_norm_only_b:
        out_shape = (
            jax.ShapeDtypeStruct((rows, st["hidden"]), jnp.bfloat16),
            kv_out_shape,
        )
        out_specs = (v_sp, v_sp)
        outer_scratch = (*outer_scratch, vmem((rows, o_in), jnp.bfloat16))
    else:
        out_shape = (
            jax.ShapeDtypeStruct(stream.shape, jnp.float32),
            jax.ShapeDtypeStruct((rows, o_in), jnp.bfloat16),
            kv_out_shape,
            kv_out_shape,
        )
        out_specs = (h_sp, v_sp, v_sp, v_sp)
    pack_tag = "_bd4" if kv_pack_bd4 else ("_d2" if kv_pack_dense2 else "")
    pair_tag = (
        f"{'swa' if eff_sw_a else 'full'}_"
        f"{'fnorm' if final_norm_only_b else ('swa' if eff_sw_b else 'full')}"
    )

    res = pl.pallas_call(
        functools.partial(
            _k2_replicated_b16_kernel,
            world_size=world_size,
            rows=rows,
            o_in=o_in,
            scale_block=st["scale_block"],
            num_replicas=num_rep,
            replica_cost_mode=replica_cost_mode,
            ep_axis_name=ep_axis_name,
            has_spec_slot=has_spec,
            has_free_params=has_fp,
            has_hetero_b_meta=has_hetero_b_meta,
            has_rope_a=bool(has_rope_a),
            has_rope_b=eff_has_rope_b,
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
            qkv_norm_eps=float(qkv_norm_eps),
            query_scale=float(query_scale),
            k_scale_a=float(k_scale_a),
            v_scale_a=float(v_scale_a),
            k_scale_b=float(k_scale_b),
            v_scale_b=float(v_scale_b),
            rpa_sm_scale_a=float(rpa_sm_scale_a),
            rpa_sliding_window_a=eff_sw_a,
            rpa_k_scale_a=float(rpa_k_scale_a),
            rpa_v_scale_a=float(rpa_v_scale_a),
            rpa_out_norm_eps_a=float(rpa_out_norm_eps_a),
            rpa_cfg_a=plan_a["cfg"],
            rpa_one_blk_a=plan_a["one_blk"],
            rpa_grp_vec_a=plan_a["grp_vec"],
            rpa_sm_scale_b=float(rpa_sm_scale_b),
            rpa_sliding_window_b=eff_sw_b,
            rpa_k_scale_b=float(rpa_k_scale_b),
            rpa_v_scale_b=float(rpa_v_scale_b),
            rpa_out_norm_eps_b=float(rpa_out_norm_eps_b),
            rpa_cfg_b=plan_b["cfg"],
            rpa_one_blk_b=plan_b["one_blk"],
            rpa_grp_vec_b=plan_b["grp_vec"],
            rpa_kv_pack_dense2=bool(kv_pack_dense2),
            rpa_kv_pack_bd4=bool(kv_pack_bd4),
            cfg=st["config"],
            interpret_mode=st["interpret_mode"],
            step_c_moe_is_scope1=st["step_c_moe_is_scope1"],
            step_c_n_moe_outer=st["step_c_n_moe_outer"],
            step_c_n_moe_scope1=st["step_c_n_moe_scope1"],
            step_c_n_b1_scope1=st["step_c_n_b1_scope1"],
            step_c_scope1_shapes=eff_scope1_shapes,
            step_c_scope2_shapes_a=eff_scope2_a,
            step_c_scope2_shapes_b=eff_scope2_b,
            prestart_wo=bool(prestart_wo and _REP_B1_SUPPORTS_PRESTARTED_WO),
            prestart_wpre=(not split_b2_rpad) and (not eff_defer_b2) and bool(prestart_wpre and _REP_B1_SUPPORTS_PRESTARTED_WO),
            split_b2_rpad=split_b2_rpad,
            defer_b2_weights=eff_defer_b2,
            b2_weight_shapes=b2_weight_shapes,
            final_norm_only_b=bool(final_norm_only_b),
            final_eps_b=float(final_eps_b),
            final_scale_input_b=bool(final_scale_input_b),
            has_quest_a=has_quest_a,
            has_quest_b=has_quest_b,
            quest_smem_base_a=plan_a["quest_smem_base"],
            quest_smem_base_b=plan_b["quest_smem_base"],
        ),
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(scalar_args),
            grid=(1,),
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=outer_scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=63 * 1024**2,
            collective_id=collective_id,
            disable_bounds_checks=True,
        ),
        interpret=st["interpret_arg"],
        name=(
            f"muse_w20_k2_rep_rpad_b{rows}_tp{world_size}_k{st['scale_block']}"
            f"_r{num_rep}_{'r16' if st['is_r16'] else 'r32'}"
            f"{'_dfp' if has_fp else ''}{pack_tag}_{pair_tag}"
        ),
    )(*call_args)
    if orig_rows in (1, 2, 4):
        return tuple(arr[:orig_rows] for arr in res)
    return res
