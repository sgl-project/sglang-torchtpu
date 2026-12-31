# SPDX-License-Identifier: Apache-2.0
"""The per-device body of the SP + TP prefill program (served with TP experts).

Dense path as prefill/spep (rank m owns rows [m * Ts, (m + 1) * Ts), Ts = rows / tp), MoE
expert-TP fused-RS (every rank 1/tp of every expert's intermediate). Per layer:

    own rows --AG (e4m3 + row scale)--> qkvg and attention on every row with this rank's heads
      -> gated output --a2a by row (e4m3 + row scale)--> o proj on own rows (replicated wo)
      -> attention residual, router + replicated pool + pre-expert norm on own rows
      -> AG of the expert input (e4m3 + row scale) and routing: every row
      -> fused-RS expert-TP MoE: this rank's rows of the combined output
      -> replicated unpool and FFN residual on own rows

Weights: wqkvg this rank's heads (as both programs); wo / wpool / wunpool replicated as
prefill/spep; experts as expert units (common/plan.py), W4A16 on requantized fp4 layers. KV:
one pool per layer, or TpuUnifiedSWAKVPool's shared buffers (PFConfig kv_buf_map).
"""

import jax
import jax.numpy as jnp

from sglang_tpu.megakernels.muse_megakernel.common import plan
from sglang_tpu.megakernels.muse_megakernel.common.config import PFConfig
from sglang_tpu.megakernels.muse_megakernel.common.consts import (
    LANE,
    SMALL,
    SPTP_PA_COLLECTIVE_ID,
    small_row,
)
from sglang_tpu.megakernels.muse_megakernel.common.numerics import _rms
from sglang_tpu.megakernels.muse_megakernel.common.trace import _scope
from sglang_tpu.megakernels.muse_megakernel.prefill.spep.program import (
    _BF16,
    _F32,
    _bf,
    _fp8_rows,
    ag,
    dense,
    residual,
)
from sglang_tpu.megakernels.muse_megakernel.prefill.sptp.fused_rs_pair.fused_moe import (
    moe_gmm_local_rs_pair_q8,
)
from sglang_tpu.megakernels.muse_megakernel.prefill.sptp.ogate import o_gate_call
from sglang_tpu.megakernels.muse_megakernel.prefill.sptp.postattn import (
    oproj_a2a_call,
    pool_call,
)
from sglang_tpu.megakernels.muse_megakernel.prefill.sptp.rpa import (
    rpa_prepared,
    rpa_schedule,
)
from sglang_tpu.megakernels.muse_megakernel.prefill.sptp.xag_qkvg import xag_qkvg_call
from sglang_tpu.megakernels.muse_megakernel.prefill.sptp.xe_ag import (
    xe_unpack_gathered_call,
)
from sglang_tpu.moe.pallas.fused_rs.fused_moe import moe_gmm_local_rs_nodedup

# Leading operands before the weights: meta, pos, kv_lens, cu_q, dist, pf, psw, emb.
N_STEP_ARGS = 8
# from this many rows the MoE combines by the on-chip pair exchange (fused_rs_pair/)
PAIR_MIN_TOKENS = 2048
# the in-kernel o proj a2a's row groups: up to this many own rows each (o accumulator in VMEM)
PA_GROUP_ROWS = 512


def n_expert_refs(c: PFConfig) -> int:
    """The expert operands: (w13, s13, w2, s2) per expert unit."""
    return plan.n_expert_refs(c)


def expert_moe(
    c: PFConfig,
    l: int,
    xe,
    ids,
    tw,
    counts,
    experts,
    group_offset,
    sm,
    axis,
    *,
    xe_scales=None,
):
    """Layer l's expert-TP fused-RS MoE of every row (routing equal on every rank, per-expert
    counts given) -> this rank's token block as (e4m3 rows, f32 row scales), post-expert norm
    and top-k sum applied."""
    u, in_group = plan.layer_units(c)[l]
    w13, s13, w2, s2 = experts[4 * u : 4 * u + 4]
    go = (
        group_offset
        if in_group is None
        else jnp.stack([group_offset[0], jnp.int32(in_group)])
    )
    args = (
        xe,
        w13,
        s13,
        None,
        w2,
        s2,
        None,
        None,
        None,
        go,
        tw[:, : c.top_k].astype(_BF16),
        ids[:, : c.top_k],
        # fused-RS applies (w + 1): hand it the zero-centered weight
        (sm[SMALL["post_expert_w"], : c.expert_hidden] - 1.0).astype(_BF16),
    )
    kw = dict(
        activation="silu",
        topk=c.top_k,
        ep_size=c.tp,
        ep_axis_name=axis,
        fp4_w4a16=l in c.w4a16_layers,
        # ids / tw are all-gathered (equal on every rank) and counted over every rank
        group_sizes=counts,
    )
    if c.rows >= PAIR_MIN_TOKENS:
        # pair sums on chip, e4m3 rows and row scales out of the combine
        return moe_gmm_local_rs_pair_q8(*args, **kw, hidden_row_scales=xe_scales)
    y = moe_gmm_local_rs_nodedup(
        *args,
        **kw,
        has_post_norm=True,
        # the output stays token-sharded
        sp_enabled=False,
        expert_tp=True,
        fused_combine=True,
    )
    return _fp8_rows(y.astype(_F32))


def pa_groups(c: PFConfig) -> int:
    """Row groups of the in-kernel o proj a2a (one call each): up to PA_GROUP_ROWS own rows,
    128-row multiples."""
    Ts = c.rows // c.tp
    ng = 1
    if Ts > PA_GROUP_ROWS:
        ng = -(-Ts // PA_GROUP_ROWS)
        while Ts % ng or (Ts // ng) % 128:
            ng += 1
            if ng > Ts // 128:
                raise ValueError(
                    f"{c.rows} rows do not split into 128-row o proj groups"
                )
    return ng


def build_attention(c: PFConfig, axis: str = "model", *, xe_tiles: bool):
    """Layer l's SP dense path through the pool, shared by prefill/sptp and prefill/spep:
    (l, me, stream, rope_rows, kv, kv_lens, pf, swa_tables, cu_q, dist, smalls, wqkvg, wo,
    wrouter, wpool) -> (stream, ids [k, Ts] i32, tw [k, Ts] f32, xe8 e4m3, xs [1, Ts] f32), own
    rows; kv (a list) gets the layer's pool back. xe8 is [Ts, He], or with xe_tiles and 2+ o
    proj row groups the MoE's row-tiled [Ts, He / 128, 128] (no relayout after its AG)."""
    T, tp, hd = c.rows, c.tp, c.head_dim
    Ts = T // tp
    if Ts % 128:
        raise ValueError(f"{T} rows: rows / tp must be a multiple of 128")
    gq = c.q_heads // c.kv_heads
    # x_norm AG by in-kernel remote DMA inside qkvg, with the input norm and e4m3 row quant
    xag_k = {r: xag_qkvg_call(c, r, axis) for r in (True, False)}
    # RPA fuses weightless per-head output RMS norm into store_tile; o_gate only gates and quants
    o_gate = o_gate_call(c, head_norm=False)
    pa_ng = pa_groups(c)
    xe3d = xe_tiles and pa_ng >= 2
    pool = pool_call(c)

    def layer(
        l, me, stream, rope_rows, kv, kv_lens, pf, swa_tables, cu_q, dist, smalls, wqkvg,
        wo, wrouter, wpool, *, sched=None,
    ):  # fmt: skip
        with _scope("sp_xag_qkvg"):
            q, kvs, gate = xag_k[c.use_rope(l)](
                jnp.full((1,), l, jnp.int32), stream, rope_rows, wqkvg, smalls
            )
        kvd = c.kv_dim
        is_global = l in c.global_layers
        k_in = kvs[:, :kvd].astype(jnp.float8_e4m3fn).reshape(T, c.kv_heads, hd)
        v_in = kvs[:, kvd:].astype(jnp.float8_e4m3fn).reshape(T, c.kv_heads, hd)
        b = c.layer_kv_buf(l)
        o, kv[b] = rpa_prepared(
            q.reshape(c.kv_heads, T, gq // 2, 2, 128),
            k_in,
            v_in,
            kv[b],
            kv_lens,
            pf if is_global else swa_tables[c.layer_swa_group(l)],
            cu_q,
            dist,
            num_q_heads=c.q_heads,
            sm_scale=c.attn_scale,
            sliding_window=None if is_global else c.window,
            out_head_norm_eps=c.rms_eps,
            sched=sched,
        )
        with _scope("sp_o_gate"):
            g8, g_s = o_gate(o, gate)
        with _scope("sp_postattn"):
            ids = tw = xe8 = xs = None
            for gj in range(pa_ng):
                grp = (gj, pa_ng) if pa_ng > 1 else ()
                pa_o = oproj_a2a_call(c, wrouter.shape[-1], SPTP_PA_COLLECTIVE_ID, grp)
                args = (l, me, g8, g_s.reshape(1, T), stream, smalls, wo, wrouter)
                prev = (ids, tw) if gj else ()
                stream, ids, tw, f8, f_s = pa_o(*args, prev=prev)
                pk = pool_call(c, grp, xe3d=xe3d) if pa_ng > 1 else pool
                prev = (xe8, xs) if gj else ()
                xe8, xs = pk(l, f8, f_s, smalls, wpool, prev=prev)
        return stream, ids, tw, xe8, xs

    return layer


def build_forward(c: PFConfig, axis: str = "model"):
    """(meta, pos, kv_lens, cu_q, dist, pf, psw, emb, *weights in kernel.WEIGHT_NAMES order,
    *experts, *kv) -> (hidden, aux, *kv), dense path sequence-parallel, MoE expert-TP. kv holds
    one pool per layer, or the unified pool's c.n_kv_buffers buffers; then psw is the SWA
    groups' page tables back to back."""
    c.validate()
    if c.sp:
        raise ValueError("prefill/sptp takes a config without sp")
    L, T, tp = c.n_layers, c.rows, c.tp
    Ts = T // tp
    H, He = c.hidden, c.expert_hidden
    ne = n_expert_refs(c)
    # row-group pools write the e4m3 row tiles one AG gathers (unpacked row by row)
    attn_layer = build_attention(c, axis, xe_tiles=True)
    pool3d = pa_groups(c) >= 2

    def forward(
        meta,
        pos,
        kv_lens,
        cu_q,
        dist,
        pf,
        psw,
        emb,
        rope,
        final_norm,
        smalls,
        wqkvg,
        wo,
        wpool,
        wrouter,
        wunpool,
        *rest,
    ):
        experts, kv = rest[:ne], list(rest[ne:])
        # the TP rank from meta: axis_index lowers to partition-id, which this export rejects
        me = meta[1]
        # expert TP: this rank's slices are virtual experts [rank * E, (rank + 1) * E)
        group_offset = (me * c.n_experts).reshape(1).astype(jnp.int32)
        rope_rows = jnp.take(rope, pos, axis=0)
        own = jax.lax.dynamic_slice_in_dim(emb, me * Ts, Ts, axis=0)
        # the native decoder streams the bf16-rounded normalized embedding
        stream = _bf(_rms(own, c.rms_eps))
        aux = []
        swa_tables = psw.reshape(c.n_swa_groups, -1)
        # Hoist RPA schedules once per forward pass (2 calls instead of L=62).
        global_l = next((i for i in range(L) if i in c.global_layers), None)
        swa_l = next((i for i in range(L) if i not in c.global_layers), None)
        global_sched = (
            rpa_schedule(
                kv_lens,
                cu_q,
                dist,
                num_q_heads=c.q_heads,
                num_kv_heads=c.kv_heads,
                head_dim=c.head_dim,
                total_q_tokens=T,
                num_page_indices=pf.shape[0],
                dtype_q=_BF16,
                dtype_kv=kv[c.layer_kv_buf(global_l)].dtype,
                page_size=kv[c.layer_kv_buf(global_l)].shape[4],
                sm_scale=c.attn_scale,
                sliding_window=None,
                out_head_norm_eps=c.rms_eps,
            )
            if global_l is not None
            else None
        )
        swa_sched = (
            rpa_schedule(
                kv_lens,
                cu_q,
                dist,
                num_q_heads=c.q_heads,
                num_kv_heads=c.kv_heads,
                head_dim=c.head_dim,
                total_q_tokens=T,
                num_page_indices=swa_tables.shape[1],
                dtype_q=_BF16,
                dtype_kv=kv[c.layer_kv_buf(swa_l)].dtype,
                page_size=kv[c.layer_kv_buf(swa_l)].shape[4],
                sm_scale=c.attn_scale,
                sliding_window=c.window,
                out_head_norm_eps=c.rms_eps,
            )
            if swa_l is not None
            else None
        )
        for l in range(L):
            sm = smalls[l]
            stream, ids, tw, xe8, xs = attn_layer(
                l, me, stream, rope_rows, kv, kv_lens, pf, swa_tables, cu_q, dist, smalls,
                wqkvg, wo, wrouter, wpool,
                sched=global_sched if (l in c.global_layers) else swa_sched,
            )  # fmt: skip
            with _scope("sp_xe_ag"):
                # lane-dense [k, Ts] / [1, Ts] kernel outputs: gather on the row axis
                def ag1(x):
                    return jax.lax.all_gather(x, axis, axis=1, tiled=True)

                ids_all, tw_all = ag1(ids).T, ag1(tw).T
                ids_own = ids.T
                xs_all = ag1(xs).reshape(T, 1)
                u_l, _ = plan.layer_units(c)[l]
                is_quant_moe = experts[4 * u_l + 1] is not None
                if is_quant_moe and c.rows >= PAIR_MIN_TOKENS:
                    # Direct pre-quantized FP8 activation path for all quantized MoE
                    # layers (both FP4 W4A8 and FP8 W8A8): skip xe_unpack bf16 expansion
                    # and pass the already-quantized e4m3 rows and f32 row scales.
                    xe = ag(xe8, axis)
                    xe_scales = xs_all.reshape(T)
                else:
                    if pool3d:
                        xe = xe_unpack_gathered_call(T, He, tp, 1024)(
                            ag(xe8, axis), xs_all
                        )
                    else:
                        xe = (ag(xe8, axis).astype(_F32) * xs_all).astype(_BF16)
                    xe_scales = None
                # per-expert counts of own rows' slots, summed over ranks (the MoE's one-hot
                # count over every rank's slots, 1/tp of the compares); out-of-range ids
                # count as expert 0, as the MoE routes them
                ids_c = jnp.where(
                    (ids_own >= 0) & (ids_own < c.n_experts), ids_own, 0
                ).reshape(-1)
                own = jnp.sum(
                    (ids_c[:, None] == jnp.arange(c.n_experts)[None, :]).astype(
                        jnp.int32
                    ),
                    axis=0,
                )
                counts = jnp.sum(ag(own[None], axis), axis=0)
            with _scope("sp_moe"):
                u8, u_s = expert_moe(
                    c,
                    l,
                    xe,
                    ids_all,
                    tw_all,
                    counts,
                    experts,
                    group_offset,
                    sm,
                    axis,
                    xe_scales=xe_scales,
                )
            with _scope("sp_unpool"):
                # bf16: the unpool output feeds the post-FFN norm
                f = dense(u8, u_s, wunpool[l], sm, "wunpool", H).astype(_BF16)
            with _scope("sp_ffn_res"):
                stream = residual(
                    c,
                    stream,
                    sm,
                    "ffn",
                    f.astype(_F32) * small_row(sm, "post_ffn_w"),
                )
            if l in c.capture_layers:
                # gathered at capture time: the AG overlaps the later layers
                aux.append(ag(stream.astype(_BF16), axis))
        hidden = (_rms(stream.astype(_BF16), c.rms_eps) * final_norm[0]).astype(_BF16)
        aux_out = jnp.concatenate(aux, axis=1) if aux else jnp.zeros((Ts, LANE), _BF16)
        if not aux:
            aux_out = ag(aux_out, axis)
        return (ag(hidden, axis), aux_out, *kv)

    return forward
