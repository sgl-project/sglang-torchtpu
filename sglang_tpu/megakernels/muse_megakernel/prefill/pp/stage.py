# SPDX-License-Identifier: Apache-2.0
"""One PP prefill stage: the stage's whole layers over one chunk on one TensorCore.

Per layer (fp4 experts; layers 0 and 61 take moe_fp8):

    stream f32 --(pre-attn rms + e4m3 rows: the previous layer's unpool kernel, or pre-quant)
      -> qkvg dot + epilogue (q head-rms * scale + rope in the RPA layout, gate, new K/V in the
         SEQ_ALONG_LANE layout) -> batched RPA per 2 kv heads on the layer's pool in place
      -> o-gate quant -> o-proj dot + attn residual + pre-ffn rms + router logits (one kernel)
      -> pool dot + router top-8 (one kernel) -> experts (experts.py)
      -> unpool dot + ffn residual + the next layer's pre-attn e4m3 rows (one kernel)

The stage takes and returns the f32 residual stream (serving's PP hand-off dtype).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp

from sglang_tpu.megakernels.muse_megakernel.prefill.pp.experts import (
    moe_fp4,
    moe_fp8,
)
from sglang_tpu.megakernels.muse_megakernel.prefill.pp.kernels import (
    ATTN_SCALE,
    BF16,
    EXPERT_HIDDEN,
    F32,
    HIDDEN,
    KV_GROUP,
    KV_HEADS,
    N_EXPERTS,
    N_KV_GROUPS,
    Q_HEADS,
    RMS_EPS,
    S_ATTN_A,
    S_ATTN_B,
    S_EXPERT_BIAS,
    S_FFN_A,
    S_FFN_B,
    S_POST_EXPERT,
    S_POST_FFN,
    S_PRE_ATTN,
    S_PRE_EXPERT,
    S_PRE_FFN,
    S_WO,
    S_WPOOL,
    S_WUNPOOL,
    WINDOW,
    _dense_pallas,
    _dot_res_ws_pallas,
    _ogate_pallas,
    _pre_quant_pallas,
    _qkvg_pallas,
    _residual,
    _row,
    rope_tables,
)
from sglang_tpu.megakernels.muse_megakernel.prefill.pp.rpa import (
    DEFAULT_GLOBAL_BKV,
    DEFAULT_STREAM_PIECE,
    GLOBAL_BQ,
    SWA_BLOCKS,
    global_blocks,
    rpa_group,
    rpa_schedule,
    streams_fused_options,
)

# qkvg kernel (recipe QKVG_VARIANTS 46): 512-row sub-blocks, 1024-column tiles; sub-block 1's
# epilogue runs under the next step's dot; new K / V written in 256-row pieces
QKVG_KNOBS: dict[str, int | bool] = {
    "sub": 512,
    "tn": 1024,
    "xp": 256,
    "one": True,
    "qd": True,
    "kvx": 256,
}
# Default RPA (bq, bkv): global, swa (global bkv is configurable via
# SGLANG_TPU_PP_RPA_GLOBAL_BKV; see rpa.global_blocks() for VMEM budgets).
RPA_BLOCKS = ((GLOBAL_BQ, DEFAULT_GLOBAL_BKV), SWA_BLOCKS)
# _dense_pallas (tm, tn)
DENSE_TILES = (1024, 1024)
# Fuse o-gate quant into _dot_res_ws_pallas (tm=512) once NI = T // 512 >= 8 so the
# prologue row (i=-1) and spill expansion are amortized; T <= 2048 stays unfused.
FUSE_OGATE_MIN_TOKENS = 4096
# rows a chunk pads to (qkvg row tile)
ROW_ALIGN = 1024
# stage operands before the weights: pos, kv_lens, cu_q, dist, pf, psw, stream
N_STEP_ARGS = 7
N_DENSE_WEIGHTS = 7  # rope, smalls, wqkvg, wo, wpool, wrouter, wunpool


def build_stage(
    layers: Sequence[int],
    kinds: Sequence[str],
    global_layers: Sequence[int],
    capture_layers: Sequence[int] = (),
) -> Callable[..., tuple[jax.Array, ...]]:
    """-> body(pos, kv_lens, cu_q, dist, pf, psw, stream, rope, smalls, wqkvg, wo, wpool,
    wrouter, wunpool, *experts (4 per layer), *kv (one pool per layer)) -> (stream', [aux',] *kv').

    stream f32 [T, H] (T a multiple of ROW_ALIGN); pf / psw the batched-RPA page tables of
    the global / sliding-window pools; kv [pages, 2 * KV_HEADS, 16, 4, 256] fp8 per layer.
    When capture_layers is non-empty, each listed local layer's post-FFN residual stream
    (cast to bf16) is concatenated along the last axis and returned as aux' [T, C * H]
    between stream' and *kv'."""
    layers = tuple(layers)
    kinds = tuple(kinds)
    capture_layers = tuple(capture_layers)
    if len(kinds) != len(layers) or set(kinds) - {"fp4", "fp8"}:
        raise ValueError(f"expert kinds {kinds} for layers {layers}")
    bad_capture = [l for l in capture_layers if l not in layers]
    if bad_capture:
        raise ValueError(f"capture layers {bad_capture} not in stage layers {layers}")
    glob = frozenset(global_layers)
    capture_set = frozenset(capture_layers)
    n_layers = len(layers)
    gq = Q_HEADS // KV_HEADS

    def body(*xs: jax.Array) -> tuple[jax.Array, ...]:
        pos, kv_lens, cu_q, dist, pf, psw, stream = xs[:N_STEP_ARGS]
        w = xs[N_STEP_ARGS : N_STEP_ARGS + N_DENSE_WEIGHTS]
        rope, smalls, wqkvg, wo, wpool, wrouter, wunpool = w
        e0 = N_STEP_ARGS + N_DENSE_WEIGHTS
        experts = xs[e0 : e0 + 4 * n_layers]
        kv = list(xs[e0 + 4 * n_layers :])
        if len(kv) != n_layers:
            raise ValueError(f"{len(kv)} KV pools for {n_layers} layers")
        T = stream.shape[0]
        if T % ROW_ALIGN:
            raise ValueError(f"{T} rows: the PP stage needs multiples of {ROW_ALIGN}")
        rope2 = rope_tables(jnp.take(rope, pos, axis=0))
        stream = stream.astype(F32)
        xq = None
        captured: dict[int, jax.Array] = {}
        glob_blocks = global_blocks()
        glob_streams_fused, glob_valu_exp2_every, glob_stream_piece = (
            streams_fused_options()
        )
        # Hoist RPA schedule generation out of the layer and KV-group loops: every
        # global layer shares one schedule and every SWA layer shares one (2 calls
        # per step instead of n_layers * N_KV_GROUPS = 64).
        first_global = next((i for i, l in enumerate(layers) if l in glob), None)
        first_swa = next((i for i, l in enumerate(layers) if l not in glob), None)
        sched_global = (
            rpa_schedule(
                kv_lens,
                cu_q,
                dist,
                num_q_heads=KV_GROUP * gq,
                num_kv_heads=KV_GROUP,
                head_dim=kv[first_global].shape[2] * kv[first_global].shape[3],
                total_q_tokens=T,
                num_page_indices=pf.shape[0],
                dtype_q=BF16,
                dtype_kv=kv[first_global].dtype,
                page_size=kv[first_global].shape[4],
                sm_scale=ATTN_SCALE,
                sliding_window=None,
                blocks=glob_blocks,
                skip_zero_roll_stitch=True,
                out_head_norm_eps=RMS_EPS,
                streams_fused=glob_streams_fused,
                valu_exp2_every=glob_valu_exp2_every,
                stream_piece=glob_stream_piece,
            )
            if first_global is not None
            else None
        )
        sched_swa = (
            rpa_schedule(
                kv_lens,
                cu_q,
                dist,
                num_q_heads=KV_GROUP * gq,
                num_kv_heads=KV_GROUP,
                head_dim=kv[first_swa].shape[2] * kv[first_swa].shape[3],
                total_q_tokens=T,
                num_page_indices=psw.shape[0],
                dtype_q=BF16,
                dtype_kv=kv[first_swa].dtype,
                page_size=kv[first_swa].shape[4],
                sm_scale=ATTN_SCALE,
                sliding_window=WINDOW,
                blocks=SWA_BLOCKS,
                skip_zero_roll_stitch=True,
                out_head_norm_eps=RMS_EPS,
            )
            if first_swa is not None
            else None
        )
        for i, l in enumerate(layers):
            sm = smalls[i]
            swa = l not in glob
            pages = psw if swa else pf
            sched = sched_swa if swa else sched_global
            blocks = SWA_BLOCKS if swa else glob_blocks
            with jax.named_scope("pp_qkvg"):
                x8, xs_ = (
                    xq
                    if xq is not None
                    else _pre_quant_pallas(stream, _row(sm, S_PRE_ATTN))
                )
                qs, gate, kvn = _qkvg_pallas(
                    x8,
                    xs_,
                    wqkvg,
                    smalls,
                    i,
                    rope2,
                    use_rope=swa,
                    kv_direct=True,
                    **QKVG_KNOBS,
                )
            with jax.named_scope("pp_rpa"):
                os_ = []
                for g in range(N_KV_GROUPS):
                    og, kv[i] = rpa_group(
                        qs[g],
                        kvn[g],
                        kv[i],
                        kv_lens,
                        pages,
                        cu_q,
                        dist,
                        head0=2 * KV_GROUP * g,
                        num_q_heads=KV_GROUP * gq,
                        sm_scale=ATTN_SCALE,
                        sliding_window=WINDOW if swa else None,
                        blocks=blocks,
                        skip_zero_roll_stitch=True,
                        # the model's weightless attention-output head norm (the o-gate
                        # has none)
                        out_head_norm_eps=RMS_EPS,
                        sched=sched,
                        streams_fused=False if swa else glob_streams_fused,
                        valu_exp2_every=0 if swa else glob_valu_exp2_every,
                        stream_piece=(
                            DEFAULT_STREAM_PIECE if swa else glob_stream_piece
                        ),
                    )
                    os_.append(og)
            if stream.shape[0] >= FUSE_OGATE_MIN_TOKENS:
                with jax.named_scope("pp_oproj"):
                    stream, f8, fs, logits = _dot_res_ws_pallas(
                        None,
                        None,
                        wo,
                        i,
                        _row(sm, S_WO),
                        stream,
                        _row(sm, S_ATTN_A),
                        _row(sm, S_ATTN_B),
                        _row(sm, S_PRE_FFN),
                        wr=wrouter[i],
                        tm=512,
                        tn=1024,
                        pin=False,
                        sv=True,
                        dsplit=2,
                        og=(os_, gate),
                    )
            else:
                with jax.named_scope("pp_ogate"):
                    a8, as_ = _ogate_pallas(os_, gate)
                with jax.named_scope("pp_oproj"):
                    stream, f8, fs, logits = _dot_res_ws_pallas(
                        a8,
                        as_,
                        wo,
                        i,
                        _row(sm, S_WO),
                        stream,
                        _row(sm, S_ATTN_A),
                        _row(sm, S_ATTN_B),
                        _row(sm, S_PRE_FFN),
                        wr=wrouter[i],
                        tm=512,
                        tn=1024,
                        pin=False,
                        sv=True,
                    )
            with jax.named_scope("pp_router_pool"):
                xe, ids, tw = _dense_pallas(
                    f8,
                    fs,
                    wpool,
                    i,
                    _row(sm, S_WPOOL, EXPERT_HIDDEN),
                    *DENSE_TILES,
                    topk=(logits, _row(sm, S_EXPERT_BIAS, N_EXPERTS)),
                    tk_sub=32,
                    tk_first=True,
                )
            moe = moe_fp4 if kinds[i] == "fp4" else moe_fp8
            u8, us = moe(
                ids,
                tw,
                xe,
                _row(sm, S_PRE_EXPERT, EXPERT_HIDDEN),
                _row(sm, S_POST_EXPERT, EXPERT_HIDDEN),
                *experts[4 * i : 4 * i + 4],
            )
            with jax.named_scope("pp_unpool_res"):
                if i + 1 < n_layers:
                    stream, x8, xs_ = _dot_res_ws_pallas(
                        u8,
                        us,
                        wunpool,
                        i,
                        _row(sm, S_WUNPOOL),
                        stream,
                        _row(sm, S_FFN_A),
                        _row(sm, S_FFN_B),
                        _row(smalls[i + 1], S_PRE_ATTN),
                        post=_row(sm, S_POST_FFN),
                        tm=256,
                        tn=2048,
                        rsub=32,
                        ry=True,
                    )
                    xq = (x8, xs_)
                elif stream.shape[0] >= FUSE_OGATE_MIN_TOKENS:
                    # Fuse the final layer's unpool dot + post-FFN residual into one
                    # streaming kernel emitting the f32 PP hand-off stream directly
                    # (T <= 2048 stays unfused so small-chunk weight-DMA bandwidth is unchanged).
                    stream = _dot_res_ws_pallas(
                        u8,
                        us,
                        wunpool,
                        i,
                        _row(sm, S_WUNPOOL),
                        stream,
                        _row(sm, S_FFN_A),
                        _row(sm, S_FFN_B),
                        _row(sm, S_PRE_ATTN),
                        post=_row(sm, S_POST_FFN),
                        tm=512,
                        tn=2048,
                        rsub=32,
                        ry=False,
                        sv=True,
                        pin=False,
                        il=True,
                        last=True,
                        last_f32=True,
                    )
                else:
                    f = _dense_pallas(
                        u8, us, wunpool, i, _row(sm, S_WUNPOOL, HIDDEN), *DENSE_TILES
                    ).astype(BF16)
                    stream = _residual(
                        stream,
                        sm,
                        S_FFN_A,
                        S_FFN_B,
                        f.astype(F32) * _row(sm, S_POST_FFN),
                    )
            if l in capture_set:
                # Drafts read the operator dtype, not the fp32 residual.
                captured[l] = stream.astype(BF16)
        if capture_layers:
            aux_cat = jnp.concatenate([captured[l] for l in capture_layers], axis=-1)
            return (stream, aux_cat, *kv)
        return (stream, *kv)

    return body
