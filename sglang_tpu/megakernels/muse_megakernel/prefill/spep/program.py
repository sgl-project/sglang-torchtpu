# SPDX-License-Identifier: Apache-2.0
"""The per-device body of the sequence-parallel prefill program (EP MoE).

Between layers rank m owns rows [m * Ts, (m + 1) * Ts) of the chunk (Ts = rows / tp). Per layer:

    own rows -> prefill/sptp's dense path (sptp/program.build_attention: qkvg with the AG,
      attention, o gate, o proj with the a2a, router, replicated pool) -> own rows' expert input
      -> each (row, slot) --remote-DMA a2a (common/a2a.py: e4m3 + row scale, expert-grouped)--> its
         expert's rank (E / tp whole experts) -> grouped whole-expert FFN, streamed per expert
         chunk --remote-DMA a2a (bf16)--> the row owner
      -> post-expert norm, weighted sum, replicated unpool and FFN residual on own rows

Dtypes: e4m3 activations (a row scale each) into the experts and the unpool; f32 at the norms
and the residual; bf16 only for sums that feed a norm (the expert outputs, the unpool output).

Weights: wqkvg is this rank's head slice; wo / wpool / wunpool are replicated ([qd * tp, H] /
[H, He] / [He, H], scales over every column); a layer's experts are this rank's whole experts
as (w13, s13, w2, s2): u32 words [E/tp, K / pack, N] of e2m1 (8) or e4m3 (4) codes along K,
scales [E/tp, K / block, 1, N]. K order / w13 columns: natural / [all gate | all up], or with
sp_ep_layout decode/spep's (fp4 kperm / per-chunk [gate | up]).
"""

import os

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.megakernels.muse_megakernel.common import a2a
from sglang_tpu.megakernels.muse_megakernel.common.config import PFConfig
from sglang_tpu.megakernels.muse_megakernel.common.consts import LANE, small_row
from sglang_tpu.megakernels.muse_megakernel.common.numerics import _rms
from sglang_tpu.megakernels.muse_megakernel.common.plan import expert_units, layer_units

# dtype instances: RPA / gmm_v2 configs read .itemsize
_F32, _BF16, _FP8 = (
    jnp.dtype(t) for t in (jnp.float32, jnp.bfloat16, jnp.float8_e4m3fn)
)
_FP8_MAX = 448.0
# expert gmm tiles (tm, tk, tn, row_level) per kind, swept on tpu7x 8192 / 4096 rows (group C):
# tn 4096 halves lhs re-reads; row levels run a short body on ragged expert tails
EXPERT_TILES = {"fp4": (320, 4096, 4096, 80), "fp8": (256, 4096, 4096, 64)}
# few rows per expert want a small tile_m (swept on v7x, 6 layers, ctx 4096: R=64 rows 64 beat 256)
SMALL_TILES = (64, 4096, 2048, 0)
# local experts per chunk of the streamed MoE all-to-alls: small first / last chunks shorten the
# exposed first arrival and last return; tpu7x 8192 / 4096 rows ms: (4, 8, 8, 8, 4) 156.7 / 93.4,
# (6, 11, 10, 5) 157.3 / 91.5, (4, 11, 11, 6) 158.3 / 91.9, 4 x 8 158.9 / 93.6
CHUNK_EXPERTS = (4, 8, 8, 8, 4)
# post-expert norm + slot sum + e4m3 quantization: 0 XLA (bit-equal to v1), 1 one Pallas pass on
# bf16 rows (group D), 2 one Pallas pass on the u32 row tiles (no bf16 copy; -9.8 ms vs 0 on tpu7x
# 8192 rows). Pallas sums slots in order, XLA as a tree: 1 / 2 are not bit-equal.
WSUM_MODE = 2
CHECKS: list = []  # dev (SPEP_V3_CHECK=1): (layer, v3 vs #2655 MoE l2 error), traced
CHECKS_X: list = []  # dev: (layer, per-pair stats of v3's vs #2655's expert outputs)
WSUM_PALLAS = WSUM_MODE > 0
WSUM_ROWS = 64
# sp_ep_layout: w13 reads the receive row tiles and w2 writes the combine's u32 row tiles
# (gmm_v2 lhs_row_scales / out_row_tiles): no repack / pack_y pass
FUSED_RELAYOUT = True
# FUSED_RELAYOUT w13 tiles at 1025..4096 rows: tm 256 beat 320 by 1.1 ms on tpu7x 4096 rows
# (320 wins at 8192)
FUSED_W13_TILES_4096 = {"fp4": (256, 4096, 2048, 64)}


def _bf(x):
    """x rounded to bf16, back in f32."""
    return x.astype(_BF16).astype(_F32)


def _v3_config(V3Config):
    """dev: fused_moe/v3's Config for the spep fp4 layers; V3CFG="field=int,..." overrides."""
    kw = dict(
        activation_block=int(os.environ.get("V3AB", "2048")),
        token_block=0,
        result_rows="bf16",
    )
    for item in filter(None, os.environ.get("V3CFG", "").split(",")):
        k, v = item.split("=")
        kw[k] = bool(int(v)) if k in ("sorted_rows", "bounds_checks") else int(v)
    return V3Config(**kw)


def _ep_to_v3(w13, s13, w2, s2, *, chunk: int):
    """One layer's decode-EP fp4 experts (u32 words of e2m1 codes along K, nibble j of word w =
    row 8w + j; w13 columns per-chunk [gate | up]) -> fused_moe/v3's (e2m1 [E, K, N], w13
    [all gate | all up], f32 [E, K / block, N] scales). K rows keep their (kperm) order: x's
    columns and w2's rows come in the same order, so the dots are unchanged."""
    import numpy as np

    from sglang_tpu.megakernels.muse_megakernel.common.ep_layout import chunk_cols

    def codes(w):
        u = jax.lax.bitcast_convert_type(w, jnp.uint32)
        e, kw, n = u.shape
        sh = (jnp.arange(8, dtype=jnp.uint32) * 4)[None, None, :, None]
        c = ((u[:, :, None, :] >> sh) & 0xF).astype(jnp.uint8).reshape(e, kw * 8, n)
        return jax.lax.bitcast_convert_type(c.astype(jnp.uint4), jnp.float4_e2m1fn)

    n13 = w13.shape[-1]
    nat = np.argsort(chunk_cols(n13, chunk))
    e = w13.shape[0]
    return (
        codes(w13)[..., nat],
        s13.reshape(e, -1, n13)[..., nat].astype(_F32),
        codes(w2),
        s2.reshape(e, -1, s2.shape[-1]).astype(_F32),
    )


def n_expert_refs(c: PFConfig) -> int:
    """Expert operands of the SP program: (w13, s13, w2, s2) per expert unit (a layer or a
    stacked group, common/plan.expert_units)."""
    return 4 * len(expert_units(c))


def _stacked_group_sizes(group_sizes, *, in_group, n_experts: int, n_rhs: int):
    """gmm_v2 group sizes for one layer's expert FFN.

    gmm_v2 runs lhs group g on rhs[g - group_offset] (offset 1: group 0 is the padding
    group). A layer at index in_group of a stacked group runs on the group's flattened
    [n * n_experts, ...] refs, so k * n_experts empty groups go right after the padding
    group; rows keep their layout. Zero groups pad to n_rhs + 1, as gmm_v2 needs a size
    per rhs expert (also for EP replica slots past the received experts)."""
    if in_group is not None:
        group_sizes = jnp.concatenate(
            [
                group_sizes[:1],
                jnp.zeros((in_group * n_experts,), group_sizes.dtype),
                group_sizes[1:],
            ]
        )
    short = n_rhs + 1 - group_sizes.shape[0]
    if short > 0:
        group_sizes = jnp.concatenate(
            [group_sizes, jnp.zeros((short,), group_sizes.dtype)]
        )
    return group_sizes


def _fp8_rows(x):
    """f32 rows -> (e4m3 rows, f32 [n, 1] scales): each row scaled to e4m3's range."""
    s = jnp.maximum(jnp.max(jnp.abs(x), axis=1, keepdims=True), 1e-30) / _FP8_MAX
    return (x / s).astype(_FP8), s


def ag(x, axis: str = "model"):
    """Every rank's rows of x, in rank order."""
    return jax.lax.all_gather(x, axis, axis=0, tiled=True)


def dense(x8, xs, w, sm, name: str, n: int):
    """e4m3 rows (row scales xs) @ an e4m3 K-major slab, times its per-output-channel
    scales -> f32."""
    y = jnp.dot(x8, w, preferred_element_type=_F32)
    return y * xs * small_row(sm, name + "_s")[:, :n]


def residual(c: PFConfig, stream, sm, name: str, delta):
    return small_row(sm, name + "_alpha") * stream + small_row(
        sm, name + "_beta"
    ) * _bf(_rms(delta, c.post_eps))


def _live_counts(ids, me, n_live, ts: int, n_experts: int):
    """[E] int32: picks per expert among this rank's live rows (rows me * ts + i < n_live);
    ids [ts, K]."""
    live = (me * ts + jnp.arange(ts, dtype=jnp.int32)) < n_live
    w = jnp.broadcast_to(live[:, None], ids.shape).astype(jnp.int32)
    return jnp.zeros((n_experts,), jnp.int32).at[ids.reshape(-1)].add(w.reshape(-1))


def build_forward(c: PFConfig, axis: str = "model"):
    """prefill/sptp's (meta, pos, kv_lens, cu_q, dist, pf, psw, emb, *weights, *experts, *kv) ->
    (hidden, aux, *kv), computed in the sequence-parallel layout with an EP MoE."""
    # sptp/program imports this module's helpers
    from sglang_tpu.megakernels.muse_megakernel.prefill.sptp.program import (
        build_attention,
    )
    from sglang_tpu.moe.pallas.gmm_v2 import TileSizes, gmm_v2

    c.validate()
    if len(c.expert_kinds) != c.n_layers:
        raise ValueError(f"expert_kinds {c.expert_kinds}: one per layer needed")
    L, T, tp, K = c.n_layers, c.rows, c.tp, c.top_k
    Ts, El = T // tp, c.n_experts // tp
    H, He = c.hidden, c.expert_hidden
    P = Ts * K  # (row, slot) pairs this rank routes
    # receive rows: every rank's every slot, GROUP_ALIGN gaps, whole unpack blocks
    cap = (
        T * K + El * (a2a.GROUP_ALIGN - 1) + len(CHUNK_EXPERTS) * (a2a.UNPACK_ROWS - 1)
    )
    cap = -(-cap // a2a.UNPACK_ROWS) * a2a.UNPACK_ROWS
    chunk_experts = CHUNK_EXPERTS
    if sum(chunk_experts) != El or He != a2a.X_SUB * LANE or P % a2a.SORT_ROWS:
        raise ValueError(
            f"EP a2a geometry: El {El} chunks {chunk_experts}, He {He}, {P} pairs"
        )
    bounds = tuple(sum(chunk_experts[:i]) for i in range(len(chunk_experts) + 1))
    nc = len(chunk_experts)
    # xe8 as row tiles when the pool writes them ([Ts, He / 128, 128]): one row DMA per pair
    attn_layer = build_attention(c, axis, xe_tiles=True)
    # dev (SPEP_V3_MOE=1): fp4 layers' MoE on vllm fused_moe/v3 (sglang_tpu/dev/fused_moe_v3),
    # experts as fp4 [E/tp, He, 2I] ([all gate | all up]) with f32 [E/tp, He / block, 2I]
    # scales; the fp8 layers keep the a2a path
    v3_on = os.environ.get("SPEP_V3_MOE", "0") == "1"
    v3_fns = {}
    # dev bisect (SPEP_V3_LAYERS=lo:hi[,lo:hi..]): v3 only on fp4 layers in a range, #2655 elsewhere
    _v3r = [
        tuple(map(int, r.split(":")))
        for r in os.environ.get("SPEP_V3_LAYERS", "0:1073741824").split(",")
    ]

    def v3_layer_on(l):
        return any(lo <= l < hi for lo, hi in _v3r)

    def v3_moe(me, xe8, xs, ids, tw, w13, s13, w2, s2, expert_offset=0):
        """Slot-major [K * Ts, He] bf16 pair rows through fused_moe/v3."""
        from sglang_tpu.dev.fused_moe_v3 import layer as v3_layer
        from sglang_tpu.dev.fused_moe_v3.config import Config as V3Config

        ep_chunk = 0
        # serving's EP refs are e2m1 [E, K, N] (TorchTPU's float4_e2m1fn_x2 through the bridge):
        # the same K-packed words in HBM, chunked w13 columns too (dev SPEP_V3_FP4EP=0: as before)
        fp4_ep = (
            w13.dtype == jnp.float4_e2m1fn
            and os.environ.get("SPEP_V3_FP4EP", "1") == "1"
        )
        if (w13.dtype == jnp.int32 or fp4_ep) and os.environ.get("SPEP_V3_EPW") == "1":
            # the decode EP layout read in place: u32 words, chunked w13 columns, bf16 scales
            ep_chunk = w13.shape[-1] // (2 * tp)
            inter = w2.shape[1] * 8 if w2.dtype == jnp.int32 else w2.shape[1]
        elif (
            w13.dtype == jnp.int32
        ):  # numerics dev: decode EP layout converted per layer (slow)
            # tied to this layer's rows: XLA may not hoist every layer's conversion (HBM)
            w13, s13, w2, s2, xe8 = jax.lax.optimization_barrier(
                (w13, s13, w2, s2, xe8)
            )
            w13, s13, w2, s2 = _ep_to_v3(
                w13, s13, w2, s2, chunk=w13.shape[-1] // (2 * tp)
            )
        if not ep_chunk:
            inter = w2.shape[1]
        key = (inter, s13.shape[1], ep_chunk, expert_offset)
        if key not in v3_fns:
            v3_fns[key] = v3_layer.shard_moe_fn(
                tokens_per_shard=Ts, num_shards=tp, hidden=He, inter=inter,
                experts_per_shard=El, top_k=K, tile_rows=int(os.environ.get("V3TILE", "256")), axis=axis,
                weight_format="fp4", weight_block=He // s13.shape[1],
                config=_v3_config(V3Config), ep_chunk=ep_chunk, expert_offset=expert_offset,
            )  # fmt: skip
        x = None
        if os.environ.get("SPEP_V3_BF16IN") == "1":
            x = (xe8.reshape(Ts, He).astype(_F32) * xs).astype(_BF16)
        if os.environ.get("SPEP_V3_IDS") == "shift":
            # dev: v3 alone routes the last 64 rows' pairs to the next expert (a check control)
            ids = ids.at[Ts - 64 :, :].set((ids[Ts - 64 :, :] + 1) % (tp * El))
        if os.environ.get("SPEP_V3_IDS") in (
            "oob",
            "neg",
        ):  # dev: a padded row's garbage ids
            bad = -1 if os.environ["SPEP_V3_IDS"] == "neg" else tp * El + 7
            ids = ids.at[Ts - 64 :, :].set(bad)
        if (
            os.environ.get("SPEP_V3_IDS") == "same"
        ):  # dev: a warmup's identical tokens, one expert set
            ids = (
                jnp.broadcast_to(jnp.arange(K, dtype=jnp.int32)[None], (Ts, K))
                + 0 * ids
            )
        if os.environ.get("SPEP_V3_SYNC") == "1":
            # dev: an XLA all-reduce every shard reaches only after the previous layer's v3
            # kernels, gating this layer's: no shard enters a v3 barrier while a peer is still
            # one barrier behind (counting barrier semaphores let a late signal stand in)
            tok = jax.lax.psum(xs.reshape(-1)[:1].astype(_F32), axis)
            xe8, xs, tok = jax.lax.optimization_barrier((xe8, xs, tok))
        if os.environ.get("SPEP_V3_SYNTH") == "1":
            # dev: the microbench's data (uniform ids, random rows) in the model's context
            kk = jax.random.split(jax.random.fold_in(jax.random.key(0), me), 3)
            dep = 0.0 * xe8.reshape(Ts, He)[:1, :1].astype(_F32)
            x = (jax.random.normal(kk[0], (Ts, He)) + dep).astype(_BF16)
            ids = jax.random.randint(kk[1], (Ts, K), 0, tp * El).astype(jnp.int32)
            tw = jax.random.uniform(kk[2], (Ts, K), minval=0.05, maxval=1.0) + dep
        elif os.environ.get("SPEP_V3_BF16IN") != "1":
            # the pool's e4m3 rows and row scales go out as they are (no bf16 round trip)
            return v3_fns[key](
                xe8.reshape(Ts, He),
                ids,
                tw.astype(_F32),
                w13,
                w2,
                s13,
                s2,
                me.reshape(1),
                row_scales=xs.reshape(Ts, 1).astype(_F32),
            )
        return v3_fns[key](x, ids, tw.astype(_F32), w13, w2, s13, s2, me.reshape(1))

    # few rows per expert want a small tile_m (swept on v7x, 6 layers, ctx 4096: R=64 rows 64
    # beat 256 by 4%)
    tiles_of = {k: SMALL_TILES if T <= 1024 else t for k, t in EXPERT_TILES.items()}
    unit_of = layer_units(c)

    def expert_ffn(
        kind: str, x8, scale, group_sizes, w13, s13, w2, s2, in_group, lo, hi, yw
    ):
        """silu(x @ gate) * (x @ up) @ w2 over rows grouped by local expert -> bf16 [cap, He],
        or with FUSED_RELAYOUT the u32 row tiles [cap, 16, 128] (a2a.pack_y) written into yw.
        x8 / scale: the e4m3 receive row tiles and their row scales; gmm_v2 quantizes h to e4m3
        (W4A8 / W8A8) and accumulates in f32.

        in_group: the layer's index in its stacked expert group (refs [n, E, ...]), or None;
        a stacked layer runs on the group's refs flattened to [n * E, ...]."""
        q_dtype = jnp.float4_e2m1fn if kind == "fp4" else jnp.float8_e4m3fn
        n_e = w13.shape[1] if in_group is not None else 0
        if in_group is not None:
            w13, s13, w2, s2 = (t.reshape(-1, *t.shape[2:]) for t in (w13, s13, w2, s2))
        group_sizes = _stacked_group_sizes(
            group_sizes, in_group=in_group, n_experts=n_e, n_rhs=w13.shape[0]
        )
        group_offset = jnp.ones((1,), jnp.int32)

        expert_tiles = tiles_of[kind]

        def gmm(lhs, rhs, scale, fuse_act=None, packed=False, tiles=expert_tiles, **kw):
            return gmm_v2(
                lhs=lhs,
                rhs=rhs,
                group_sizes=group_sizes,
                group_offset=group_offset,
                rhs_scale=scale,
                # rows outside the groups (receive padding) are never read back
                zero_initialize=False,
                preferred_element_type=_BF16,
                rhs_quant_dtype=q_dtype,
                maybe_quantize_lhs=True,
                lhs_scale_per_row=True,
                fuse_act=fuse_act,
                tile_info=TileSizes(*tiles),
                lhs_packed_rows=packed,
                **kw,
            )

        if not c.sp_ep_layout:
            # silu(gate) * up in the w13 kernel's epilogue
            x = a2a.unpack_rows(x8, scale, lo, hi)
            return gmm(gmm(x, w13, s13, fuse_act="silu"), w2, s2)
        # decode EP layout: w13 reads the e4m3 rows (gmm_v2 packed rows, no requantization) and
        # its columns are per-chunk [gate | up] (decode/spep chunk_cols, chunk = I / tp):
        # silu(gate) * up in the epilogue over whole chunk pairs (output tile = half the rhs tile).
        # Group C3's stream w13 (rolled column groups) ran 1.4 ms slower here: its gain is reading
        # / quantizing the bf16 lhs once, and this lhs arrives quantized.
        tiles = (*expert_tiles[:2], expert_tiles[2] // 2, expert_tiles[3])
        chunk = w13.shape[-1] // (2 * tp)
        if FUSED_RELAYOUT:
            t13 = FUSED_W13_TILES_4096.get(kind, tiles) if 1024 < T <= 4096 else tiles
            act = gmm(
                x8, w13, s13, f"silu_chunks:{chunk}", tiles=t13,
                lhs_row_scales=scale.reshape(-1, LANE),
            )  # fmt: skip
            # staged packing: -2.3 ms of w2 on tpu7x 8192 rows; fp8's 16 MiB rhs tiles leave no
            # VMEM for it. A staged w13 prologue (whole-tile loads, in-register transpose) lost
            # 1.7 / 3.7 ms at 4096 / 8192 rows.
            # out_row_tiles needs tile_n == size_n: SMALL_TILES (rows <= 1024) splits the columns
            return gmm(
                act, w2, s2, out_row_tiles=True, out_prev=yw,
                out_row_tiles_staged=kind == "fp4", tiles=EXPERT_TILES[kind],
            )  # fmt: skip
        x = a2a.repack_rows(x8, scale, lo, hi)
        act = gmm(x, w13, s13, f"silu_chunks:{chunk}", packed=True, tiles=tiles)
        return gmm(act, w2, s2)

    def _ck26():
        return "cksum" in os.environ.get("V3DEV", "").split(
            ","
        ) and "ck26" in os.environ.get("V3DEV", "").split(",")

    def moe(l, me, xe8, xs, ids, experts):
        """Own rows' expert outputs [Ts, top_k, He] bf16: each (row, slot)'s e4m3 row (row scale
        xs) to its expert's rank and back by streamed remote-DMA all-to-alls (common/a2a.py):
        chunk j's expert FFN runs while chunk j + 1 arrives and chunk j - 1 returns."""
        pln = a2a.plan(
            ids.reshape(P),
            me,
            tp=tp,
            el=El,
            bounds=bounds,
            gather=lambda x: ag(x, axis),
        )
        me1 = me.reshape(1)
        xs8, xs_sorted = a2a.sort_rows(
            xe8.reshape(Ts, a2a.X_SUB, LANE), xs.reshape(Ts), pln.order // K
        )
        back_row = jax.ShapeDtypeStruct((a2a.Y_SUB, LANE), jnp.uint32)
        if os.environ.get("SPEP_A2A_SYNC") == "1":
            # dev: an XLA all-reduce every rank reaches only after its earlier ops, gating the
            # dispatch: no peer's DMAs can land in a rank's receive buffer before it is live
            tok = jax.lax.psum(xs8.reshape(-1)[:1].astype(jnp.float32), axis)
            xs8, tok = jax.lax.optimization_barrier((xs8, tok))
        recv, back, xs8, *dsems = a2a.dispatch(pln, bounds, me1, xs8, cap, Ts, back_row)
        # under chunk 0's arrival
        scale = a2a.recv_scales(
            pln, cap, ag(xs_sorted[None], axis).reshape(-1), after=recv
        )
        yw = None
        for j in range(nc):
            # chunk j's arrivals; the last wait also drains this rank's sends
            # chunk 0's wait after the scales: they fill its arrival time
            sems, cnts, held = [dsems[j]], [pln.recv_n[j]], (scale,) if j == 0 else ()
            if j == nc - 1:
                sems.append(dsems[nc])
                cnts.append(jnp.sum(pln.sent_n))
                held += (xs8,)
            recv = a2a.wait_rows(recv, jnp.stack(cnts), sems, *held)
            lo, hi = pln.chunk_rows[j], pln.chunk_rows[j + 1]
            y = expert_ffn(
                c.expert_kinds[l],
                recv,
                scale,
                a2a.chunk_group_sizes(pln, bounds, j),
                *experts[4 * unit_of[l][0] : 4 * unit_of[l][0] + 4],
                unit_of[l][1],
                lo,
                hi,
                yw,
            )
            # every chunk packs into the same [cap, 16, 128] buffer (one per chunk was ~0.5 GiB
            # each at 8192 rows), the rows its combine sends; the last wait keeps it alive
            yw = (
                y
                if FUSED_RELAYOUT and c.sp_ep_layout
                else a2a.pack_y(y, lo, hi, prev=yw)
            )
            back, yw = a2a.combine(pln, bounds, j, me1, yw, Ts, back, *dsems[nc + 1 :])
            # pin the order: chunk j + 1's wait after chunk j's FFN and combine start
            recv, back, dsems, yw = jax.lax.optimization_barrier(
                (recv, back, dsems, yw)
            )
        cnts = jnp.stack([jnp.sum(pln.back_n), jnp.sum(pln.back_sent_n)])
        back = a2a.wait_rows(back, cnts, dsems[nc + 1 :], yw)
        if l == 0 and _ck26():
            from sglang_tpu.dev.fused_moe_v3 import layer as _vlm

            # the receive rows that hold real pairs: every (source, expert) segment of comb_seg
            st = pln.comb_seg[..., 0].reshape(-1)
            en = st + pln.comb_seg[..., 2].reshape(-1)
            edges = jnp.zeros((cap + 1,), jnp.int32).at[jnp.minimum(st, cap)].add(1)
            edges = edges.at[jnp.minimum(en, cap)].add(-1)
            live = jnp.cumsum(edges)[:cap] > 0

            def _m(a):
                return jnp.where(
                    live.reshape((cap,) + (1,) * (a.ndim - 1)), a, jnp.zeros_like(a)
                )

            for a in (xs8, _m(recv), _m(yw), back):
                _vlm.CKSUM.append(list(jax.lax.all_gather(_vlm._ck(a), axis)))
        # sorted rows back to pair order
        if WSUM_MODE == 2:
            # slot-major u32 row tiles: the wsum kernel unpacks them itself
            return back[pln.inv.reshape(Ts, K).T.reshape(-1)]
        y = a2a.unpack_y(back)
        if WSUM_PALLAS:
            # slot-major [K * Ts, He]: the Pallas wsum sums slots as whole row blocks
            return y[pln.inv.reshape(Ts, K).T.reshape(-1)]
        return y[pln.inv].reshape(Ts, K, He)

    def combine(y, tw, sm):
        """(u8, u_s): e4m3 rows (row scales) of the sum over slots of weight *
        norm(post_expert_w * y)."""
        post = small_row(sm, "post_expert_w")[0, :He]
        if WSUM_MODE == 2:
            return _wsum_tiles(y.reshape(K, Ts, a2a.Y_SUB, LANE), tw, post[None])
        if WSUM_PALLAS:
            return _wsum_pallas(y.reshape(K, Ts, He), tw, post[None])
        ynorm = _rms(y.astype(_F32) * post, c.post_eps)
        return _fp8_rows(jnp.sum(ynorm * tw[:, :, None], axis=1))

    def _wsum_tiles(yw, tw, post):
        """_wsum_pallas on the slot-major u32 row tiles yw [K, Ts, 16, 128] (a2a.Y_SUB word order),
        unpacking them in VMEM: no bf16 copy in HBM. All 32
        column accumulators stay in vregs (spills included): an 8-row VMEM accumulator ran 1.21x
        and per-half accumulators 1.19x slower on tpu7x."""
        R, SUB, NS = WSUM_ROWS, 8, a2a.Y_SUB
        if Ts % R:
            raise ValueError(f"{Ts} own rows: a multiple of {R} needed")
        tw3 = tw.astype(_F32).T.reshape(K, Ts, 1)

        # int32 words (v3's gather) read as they are: an XLA bitcast to u32 is an HBM copy; the
        # high half's arithmetic >> then << 16 equals the logical one

        def kernel(y_ref, tw_ref, post_ref, u_ref, s_ref, q_ref):
            y2 = y_ref.reshape(K * R * NS, LANE)
            pw = [post_ref[:, j * LANE : (j + 1) * LANE] for j in range(2 * NS)]

            def rows8(i, carry):
                r0 = pl.multiple_of(i * SUB, SUB)
                acc = [None] * (2 * NS)
                for k in range(K):
                    # column block 2j / 2j + 1: low / high halves of word j
                    xs = []
                    for j in range(NS):
                        w = y2[pl.ds((k * R + r0) * NS + j, SUB, stride=NS), :]
                        xs.append(pltpu.bitcast(w << 16, _F32))
                        xs.append(pltpu.bitcast((w >> 16) << 16, _F32))
                    xs = [x * pw[j] for j, x in enumerate(xs)]
                    ss = xs[0] * xs[0]
                    for x in xs[1:]:
                        ss = ss + x * x
                    ms = jnp.sum(ss, axis=-1, keepdims=True) * (1.0 / He)
                    f = jax.lax.rsqrt(ms + c.post_eps) * tw_ref[k, pl.ds(r0, SUB), :]
                    acc = [x * f if a is None else a + x * f for a, x in zip(acc, xs)]
                m = jnp.abs(acc[0])
                for a in acc[1:]:
                    m = jnp.maximum(m, jnp.abs(a))
                s = jnp.maximum(jnp.max(m, axis=1, keepdims=True), 1e-30) * (
                    1.0 / _FP8_MAX
                )
                for j, a in enumerate(acc):
                    q_ref[pl.ds(r0, SUB), j * LANE : (j + 1) * LANE] = a / s
                s_ref[pl.ds(r0, SUB), :] = s
                return carry

            jax.lax.fori_loop(0, R // SUB, rows8, 0)
            u_ref[...] = q_ref[...].astype(_FP8)

        return pl.pallas_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((Ts, He), _FP8),
                jax.ShapeDtypeStruct((Ts, 1), _F32),
            ),
            grid=(Ts // R,),
            in_specs=[
                pl.BlockSpec((K, R, NS, LANE), lambda i: (0, i, 0, 0)),
                pl.BlockSpec((K, R, 1), lambda i: (0, i, 0)),
                pl.BlockSpec((1, He), lambda i: (0, 0)),
            ],
            out_specs=(
                pl.BlockSpec((R, He), lambda i: (i, 0)),
                pl.BlockSpec((R, 1), lambda i: (i, 0)),
            ),
            scratch_shapes=[pltpu.VMEM((R, He), _F32)],
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel",), vmem_limit_bytes=48 * 2**20
            ),
            name="sp_moe_wsum_tiles",
        )(yw, tw3, post)

    def _wsum_pallas(y3, tw, post):
        """combine() in one pass over the slot-major y3 [K, Ts, He]: slots summed in order
        0..K-1 (XLA sums them as a tree, so not bit-equal), quantized in place."""
        R, SUB = WSUM_ROWS, 16  # bf16 rows: whole (16, 128) tiles
        if Ts % R:
            raise ValueError(f"{Ts} own rows: a multiple of {R} needed")
        tw3 = tw.astype(_F32).T.reshape(K, Ts, 1)

        def kernel(y_ref, tw_ref, post_ref, u_ref, s_ref, q_ref):
            pw = post_ref[...]

            def rows8(i, carry):
                r0 = pl.multiple_of(i * SUB, SUB)
                acc = None
                for k in range(K):
                    x = y_ref[k, pl.ds(r0, SUB), :].astype(_F32) * pw
                    ms = jnp.sum(x * x, axis=-1, keepdims=True) * (1.0 / He)
                    z = (
                        x
                        * jax.lax.rsqrt(ms + c.post_eps)
                        * tw_ref[k, pl.ds(r0, SUB), :]
                    )
                    acc = z if acc is None else acc + z
                s = jnp.maximum(jnp.max(jnp.abs(acc), axis=1, keepdims=True), 1e-30) * (
                    1.0 / _FP8_MAX
                )
                q_ref[pl.ds(r0, SUB), :] = acc / s
                s_ref[pl.ds(r0, SUB), :] = s
                return carry

            jax.lax.fori_loop(0, R // SUB, rows8, 0)
            u_ref[...] = q_ref[...].astype(_FP8)

        return pl.pallas_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((Ts, He), _FP8),
                jax.ShapeDtypeStruct((Ts, 1), _F32),
            ),
            grid=(Ts // R,),
            in_specs=[
                pl.BlockSpec((K, R, He), lambda i: (0, i, 0)),
                pl.BlockSpec((K, R, 1), lambda i: (0, i, 0)),
                pl.BlockSpec((1, He), lambda i: (0, 0)),
            ],
            out_specs=(
                pl.BlockSpec((R, He), lambda i: (i, 0)),
                pl.BlockSpec((R, 1), lambda i: (i, 0)),
            ),
            scratch_shapes=[pltpu.VMEM((R, He), _F32)],
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel",), vmem_limit_bytes=48 * 2**20
            ),
            name="sp_moe_wsum",
        )(y3, tw3, post)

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
        ne = n_expert_refs(c)
        experts, kv = rest[:ne], list(rest[ne : ne + c.n_kv_buffers])
        pf_log = rest[ne + c.n_kv_buffers] if c.ep_stats else None
        pf_counts = []
        # the TP rank from meta: axis_index lowers to partition-id, which this export rejects
        me = meta[1]
        rope_rows = jnp.take(rope, pos, axis=0)
        own = jax.lax.dynamic_slice_in_dim(emb, me * Ts, Ts, axis=0)
        # the native decoder streams the bf16-rounded normalized embedding
        stream = _bf(_rms(own, c.rms_eps))
        if os.environ.get("SPEP_FWD_SYNC") == "1":
            # dev: an all-reduce before the first layer: every rank has left the previous
            # program before any rank's first collective kernel (a barrier, a remote DMA)
            tok = jax.lax.psum(stream[:1, :1].astype(_F32), axis)
            stream, tok = jax.lax.optimization_barrier((stream, tok))
        if os.environ.get("SPEP_PADZERO") == "1":
            live0 = (me * Ts + jnp.arange(Ts)) < meta[0]
            stream = jnp.where(live0[:, None], stream, jnp.zeros_like(stream))
        aux = []
        swa_tables = psw.reshape(c.n_swa_groups, -1)
        CHECKS.clear()
        CHECKS_X.clear()
        from sglang_tpu.dev.fused_moe_v3 import layer as _vl0

        _vl0.SEMDBG.clear()
        _vl0.CKSUM.clear()
        a2a.A2A_SEMDBG.clear()
        if _vl0._cksum_on() and "ckdev" in os.environ.get("V3DEV", "").split(","):
            # dev (V3DEV=cksum,ckdev): every shard's inputs, one entry per input (8 shards)
            for a in (own, emb, pos, kv_lens):
                _vl0.CKSUM.append(list(jax.lax.all_gather(_vl0._ck(a), axis)))
            if "ckkv" in os.environ.get("V3DEV", "").split(","):
                # the KV caches at forward start: every shard's, the first 8 arrays one by one
                for a in kv[:8]:
                    _vl0.CKSUM.append(list(jax.lax.all_gather(_vl0._ck(a), axis)))
        if _vl0._cksum_on() and "ck26" in os.environ.get("V3DEV", "").split(","):
            # dev (V3DEV=cksum,ck26): layer 0's (fp8, #2655) expert refs, every shard
            for a in experts[4 * unit_of[0][0] : 4 * unit_of[0][0] + 4]:
                _vl0.CKSUM.append(list(jax.lax.all_gather(_vl0._ck(a), axis)))
        if _vl0._cksum_on() and "ckw" in os.environ.get("V3DEV", "").split(","):
            # dev (V3DEV=cksum,ckw): entry #1 = weight checksums at forward start (persistent
            # buffers: a stray write in forward n shows in forward n+1)
            def _ckw(a):
                try:
                    return _vl0._ck(a)
                except Exception:  # noqa: BLE001 - dtypes without a bitcast (packed fp4)
                    return jnp.uint32(0xFFFFFFFF)

            _vl0.CKSUM.append(
                [
                    _ckw(a)
                    for a in (
                        emb,
                        wqkvg,
                        wo,
                        wpool,
                        wrouter,
                        wunpool,
                        experts[0],
                        experts[len(experts) // 2],
                    )
                ]
            )
        canary = [None]  # dev (V3DEV=ckcan)
        for l in range(L):
            sm = smalls[l]
            stream, ids, tw, xe8, xs = attn_layer(
                l, me, stream, rope_rows, kv, kv_lens, pf, swa_tables, cu_q, dist, smalls,
                wqkvg, wo, wrouter, wpool,
            )  # fmt: skip
            # lane-dense [k, Ts] / [1, Ts] kernel outputs -> per own row
            ids, tw, xs = ids.T, tw.T, xs.reshape(Ts, 1)
            if c.ep_stats:
                pf_counts.append(_live_counts(ids, me, meta[0], Ts, c.n_experts))
            ckl = (
                l < 2
                and _vl0._cksum_on()
                and "ckl" in os.environ.get("V3DEV", "").split(",")
            )
            ck0 = (
                l < 3
                and _vl0._cksum_on()
                and "ck0" in os.environ.get("V3DEV", "").split(",")
            )
            live_ = (me * Ts + jnp.arange(Ts)) < meta[0]

            def _nf(
                a,
            ):  # dev (ck0): [real rows' non-finite count (all shards), per shard 0..6] + 1
                bad = jnp.sum(~jnp.isfinite(a.reshape(Ts, -1).astype(_F32)), axis=1)
                nr = jax.lax.psum(jnp.sum(jnp.where(live_, bad, 0)), axis)
                na = jax.lax.all_gather(jnp.sum(bad), axis)
                return [(nr + 1).astype(jnp.uint32)] + [
                    (na[i] + 1).astype(jnp.uint32) for i in range(7)
                ]

            if ck0:
                # dev (V3DEV=cksum,ck0): layers 0-2 stage by stage: attention's stream, the MoE
                # input (dequantized), then (below) the MoE output and the post-FFN stream
                _vl0.CKSUM.append(_nf(stream))
                _vl0.CKSUM.append(
                    _nf(xe8.reshape(Ts, -1).astype(_F32) * xs.reshape(Ts, 1))
                )
            if ckl:
                # dev (V3DEV=cksum,ckl): every shard's stream / MoE input / ids after the
                # attention of layers 0, 1
                for a in (stream, xe8, ids):
                    _vl0.CKSUM.append(list(jax.lax.all_gather(_vl0._ck(a), axis)))
            if os.environ.get("SPEP_V3_ZEROROWS"):
                # dev: the last n own rows all zero, scale 0 (a padded extend's rows); both see it
                nz = int(os.environ["SPEP_V3_ZEROROWS"])
                xe8 = xe8.reshape(Ts, -1).at[Ts - nz :].set(0).reshape(xe8.shape)
                xs = xs.reshape(Ts, 1).at[Ts - nz :].set(0).reshape(xs.shape)
            if os.environ.get("SPEP_V3_OUTLIER"):
                # dev: 8 pooled channels SPEP_V3_OUTLIER x larger (real activations' outliers),
                # requantized per row; both MoEs see it
                xo = xe8.reshape(Ts, -1).astype(_F32) * xs.reshape(Ts, 1)
                xo = xo.at[:, :8].multiply(float(os.environ["SPEP_V3_OUTLIER"]))
                so = (
                    jnp.maximum(jnp.max(jnp.abs(xo), axis=1, keepdims=True), 1e-30)
                    / _FP8_MAX
                )
                xe8 = (xo / so).astype(xe8.dtype).reshape(xe8.shape)
                xs = so.reshape(xs.shape).astype(xs.dtype)
            if os.environ.get("SPEP_V3_RANDIN"):
                # dev: random rows (row-scaled e4m3) and uniform distinct ids for both MoEs:
                # serving's inputs out of the picture
                kx, ki = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(l), me))
                xr = jax.random.normal(kx, (Ts, He), _F32)
                sr_ = jnp.max(jnp.abs(xr), axis=1, keepdims=True) / _FP8_MAX
                ri = os.environ["SPEP_V3_RANDIN"]
                if ri != "ids":
                    xe8 = (xr / sr_).astype(xe8.dtype).reshape(xe8.shape)
                    xs = sr_.reshape(xs.shape).astype(xs.dtype)
                if ri != "x":
                    ids = jnp.argsort(jax.random.uniform(ki, (Ts, tp * El)), axis=1)[
                        :, :K
                    ].astype(ids.dtype)
            if os.environ.get("SPEP_V3_SAME"):
                # dev: every row on experts 0..k-1 (a warmup's identical tokens): T pairs per
                # expert; both MoEs see it
                ids = (
                    jnp.broadcast_to(jnp.arange(K, dtype=ids.dtype)[None], ids.shape)
                    + 0 * ids
                )
            if os.environ.get("SPEP_V3_SKEW"):
                # dev: every pair on ranks 0..n-1 (both MoEs see it), a routing-skew stress
                ids = ids % (El * int(os.environ["SPEP_V3_SKEW"]))
            if v3_on and c.expert_kinds[l] == "fp4" and v3_layer_on(l):
                u = 4 * unit_of[l][0]
                w13, s13, w2, s2 = experts[u : u + 4]
                ig = unit_of[l][1]
                # a stacked layer's experts start at ig * (its per-layer slots): E / tp, plus
                # the online EPLB's replica slots when it is on
                off = ig * w13.shape[1] if ig is not None else 0
                if ig is not None:  # a stacked expert group: refs [n, E, ...] flattened
                    w13, s13, w2, s2 = (
                        t.reshape(-1, *t.shape[2:]) for t in (w13, s13, w2, s2)
                    )
                y = v3_moe(me, xe8, xs, ids, tw, w13, s13, w2, s2, off)
                post = small_row(sm, "post_expert_w")[0, :He]
                # the gathered [K * Ts, 16, 128] row words as they are (a2a.Y_SUB word order)
                u8, u_s = _wsum_tiles(y.reshape(K, Ts, *y.shape[1:]), tw, post[None])
                if os.environ.get("SPEP_V3_CHECK") == "1":
                    # dev: #2655's MoE on the same input; the error of v3's, then continue on
                    # the reference so the next layer's input is the same for both
                    # dev SPEP_V3_CHECK_VAR: noref = no #2655 MoE (the reference is v3 itself),
                    # nostats = #2655 runs, no stats / psums (only the barrier ties them)
                    var = os.environ.get("SPEP_V3_CHECK_VAR", "")
                    if var == "noref":
                        yr, r8, r_s = y, u8, u_s
                    else:
                        yr = moe(l, me, xe8, xs, ids, experts)
                        r8, r_s = combine(yr, tw, sm)

                    if var != "nostats":
                        tsub = min(
                            Ts, 128
                        )  # the first rows of each slot: stats, not HBM

                        def _pairs(
                            w,
                        ):  # [K * Ts, 16, 128] bf16-pair words -> f32 [K * tsub, He]
                            w = jax.lax.bitcast_convert_type(w, jnp.uint32).reshape(
                                K, Ts, -1
                            )
                            w = w[:, :tsub].reshape(K * tsub, -1)
                            lo = jax.lax.bitcast_convert_type(w << 16, _F32)
                            hi = jax.lax.bitcast_convert_type(
                                w & jnp.uint32(0xFFFF0000), _F32
                            )
                            return jnp.concatenate([lo, hi], axis=1)

                        pa, pr = _pairs(y), _pairs(yr)
                        pe = jnp.sqrt(
                            jnp.sum(jnp.square(pa - pr), 1)
                            / jnp.maximum(jnp.sum(jnp.square(pr), 1), 1e-30)
                        )
                        n_p = jax.lax.psum(jnp.float32(K * tsub), axis)
                        sr = jax.lax.psum(jnp.sum(jnp.square(pr)), axis)
                        CHECKS_X.append(
                            (
                                l,
                                {
                                    "pbad": jax.lax.psum(
                                        jnp.sum((pe > 0.2).astype(_F32)), axis
                                    )
                                    / n_p,
                                    "pmean": jax.lax.psum(jnp.sum(pe), axis) / n_p,
                                    "pmax": jax.lax.pmax(jnp.max(pe), axis),
                                    "pratio": jax.lax.psum(
                                        jnp.sum(jnp.square(pa)), axis
                                    )
                                    / sr,
                                    "pdot": jax.lax.psum(jnp.sum(pa * pr), axis) / sr,
                                    # |mean pair error|^2 / mean |pair error|^2: ~1 / pairs if random, ~1 if a
                                    # shared offset
                                    "pbias": jax.lax.pmax(
                                        jnp.sum(jnp.square(jnp.mean(pa - pr, 0)))
                                        / jnp.mean(jnp.sum(jnp.square(pa - pr), 1)),
                                        axis,
                                    ),
                                    # the same over the error's sign agreement with the reference: > 0.5
                                    # if v3 shrinks / grows values systematically
                                    "psign": jax.lax.psum(
                                        jnp.sum(((pa - pr) * pr > 0).astype(_F32)), axis
                                    )
                                    / jax.lax.psum(
                                        jnp.sum((pa != pr).astype(_F32)), axis
                                    ),
                                },
                            )
                        )
                        a = u8.astype(_F32) * u_s
                        r = r8.astype(_F32) * r_s
                        num = jax.lax.psum(jnp.sum(jnp.square(a - r)), axis)
                        den = jax.lax.psum(jnp.sum(jnp.square(r)), axis)
                        CHECKS.append((l, jnp.sqrt(num / den)))
                    # keep v3's output live: serving never reads CHECKS, and without side
                    # effects XLA would drop the whole v3 MoE
                    v8, v_s, r8, r_s = jax.lax.optimization_barrier((u8, u_s, r8, r_s))
                    # dev: the first SPEP_V3_CHECK_USE fp4 layers continue on v3's output
                    n_use = int(os.environ.get("SPEP_V3_CHECK_USE", "0"))
                    fp4_idx = sum(k == "fp4" for k in c.expert_kinds[:l])
                    u8, u_s = (v8, v_s) if fp4_idx < n_use else (r8, r_s)
            else:
                u8, u_s = combine(moe(l, me, xe8, xs, ids, experts), tw, sm)
            if ck0:
                _vl0.CKSUM.append(
                    _nf(u8.reshape(Ts, -1).astype(_F32) * u_s.reshape(Ts, 1))
                )
            # bf16: the unpool output feeds the post-FFN norm
            f = dense(u8, u_s, wunpool[l], sm, "wunpool", H).astype(_BF16)
            stream = residual(
                c, stream, sm, "ffn", f.astype(_F32) * small_row(sm, "post_ffn_w")
            )
            if os.environ.get("SPEP_PADZERO") == "1":
                # dev: padding rows (global row >= meta[0]) zeroed after every layer: their
                # garbage (NaN) never reaches the KV cache or the MoE's shared buffers
                live = (me * Ts + jnp.arange(Ts)) < meta[0]
                stream = jnp.where(live[:, None], stream, jnp.zeros_like(stream))
            if ck0:
                _vl0.CKSUM.append(_nf(stream))
            if "ckrl" in os.environ.get("V3DEV", "").split(",") and _vl0._cksum_on():
                # dev (V3DEV=cksum,ckrl): every shard's stream after each layer, real rows only
                # (global row < meta[0], the active token count); entry 0 holds meta[0]
                if l == 0:
                    _vl0.CKSUM.append(
                        list(jax.lax.all_gather(meta[0].astype(jnp.uint32) + 1, axis))
                    )
                real = (me * Ts + jnp.arange(Ts)) < meta[0]
                if "ckna" in os.environ.get("V3DEV", "").split(","):
                    # dev (ckna): non-finite counts instead: [real rows (all shards summed),
                    # every row of shards 0..6]
                    bad = jnp.sum(~jnp.isfinite(stream.astype(_F32)), axis=1)
                    nr = jax.lax.psum(jnp.sum(jnp.where(real, bad, 0)), axis)
                    na = jax.lax.all_gather(jnp.sum(bad), axis)
                    _vl0.CKSUM.append(
                        [(nr + 1).astype(jnp.uint32)]
                        + [(na[i] + 1).astype(jnp.uint32) for i in range(7)]
                    )
                else:
                    sr = jnp.where(real[:, None], stream, jnp.zeros_like(stream))
                    _vl0.CKSUM.append(list(jax.lax.all_gather(_vl0._ck(sr), axis)))
            if "ckcan" in os.environ.get("V3DEV", "").split(",") and _vl0._cksum_on():
                # dev (V3DEV=cksum,ckcan): layer CAN's output stream kept alive as a canary and
                # checksummed after every later layer, each sum pinned before the next layer:
                # the first layer after which it changes overwrote a buffer it does not own
                can_l = int(os.environ.get("SPEP_CAN_LAYER", "3"))
                if l == can_l:
                    canary[0] = stream
                if canary[0] is not None and l >= can_l:
                    ckv = jax.lax.all_gather(_vl0._ck(canary[0]), axis)
                    stream, canary[0], ckv = jax.lax.optimization_barrier(
                        (stream, canary[0], ckv)
                    )
                    _vl0.CKSUM.append([jnp.uint32(l + 1)] + [ckv[i] for i in range(7)])
            if ckl:  # dev: and after the layer's MoE
                _vl0.CKSUM.append(list(jax.lax.all_gather(_vl0._ck(stream), axis)))
            if l in c.capture_layers:
                # gathered now (sptp's way), not all at the end
                aux.append(ag(stream.astype(_BF16), axis))
        if os.environ.get("SPEP_FWD_SYNC") == "1":
            # dev: and one after the last layer: no rank leaves while a peer's DMAs may land
            tok = jax.lax.psum(stream[:1, :1].astype(_F32), axis)
            stream, tok = jax.lax.optimization_barrier((stream, tok))
        hidden = (_rms(stream.astype(_BF16), c.rms_eps) * final_norm[0]).astype(_BF16)
        aux_out = (
            jnp.concatenate(aux, axis=1)
            if aux
            else ag(jnp.zeros((Ts, LANE), _BF16), axis)
        )
        if os.environ.get("SPEP_V3_CHECK") == "1" and CHECKS:
            # dev: the per-layer check stats in the last 3 rows' first lanes of the aux output
            # (the draft's captured hidden of a padding / last token: only speculation acceptance
            # can change), for ops.py to log: row -3 l2 error, -2 worst pair error, -1 pairs > 20%
            st = jnp.zeros((3, LANE), _F32)
            for i, ((_, e), (_, d)) in enumerate(zip(CHECKS[:LANE], CHECKS_X[:LANE])):
                st = st.at[0, i].set(e).at[1, i].set(d["pmax"]).at[2, i].set(d["pbad"])
            aux_out = aux_out.at[-3:, :LANE].set(st.astype(aux_out.dtype))
        from sglang_tpu.dev.fused_moe_v3 import ffn_kernel as _fk
        from sglang_tpu.dev.fused_moe_v3 import layer as _vl

        if _vl.SEMDBG and os.environ.get("SPEP_V3_CHECK") != "1":
            # dev (V3DEV=semdbg): per v3 FFN call, sum |semaphore| at entry / at exit / the
            # first nonzero exit semaphore (-1: none), logged as l2= / pmax= / pbad=
            k = _fk.SEMDBG_N
            st = jnp.zeros((3, LANE), _F32)
            for i, v in enumerate(_vl.SEMDBG[:LANE]):
                x = jnp.abs(v[k : 2 * k])
                idx = jnp.where(jnp.any(x > 0), jnp.argmax(x > 0).astype(_F32), -1.0)
                st = (
                    st.at[0, i]
                    .set(jnp.sum(jnp.abs(v[:k])))
                    .at[1, i]
                    .set(jnp.sum(x))
                    .at[2, i]
                    .set(idx)
                )
            aux_out = aux_out.at[-3:, :LANE].set(st.astype(aux_out.dtype))
        if _vl.CKSUM and a2a.A2A_SEMDBG:
            # dev (V3DEV=cksum,cka2a): each #2655 dispatch's semaphores at kernel entry
            for v in a2a.A2A_SEMDBG:
                _vl.CKSUM.append(list(v.astype(jnp.uint32)))
        if _vl.CKSUM and "ckkv" in os.environ.get("V3DEV", "").split(","):
            if "ckkvall" in os.environ.get("V3DEV", "").split(","):
                # dev (ckkvall): every KV array at forward end, shard 0, 8 per entry, each entry
                # led by nothing: entry g holds kv[8g..8g+7] (a KV array's layer = its index)
                for g in range(0, len(kv), 8):
                    _vl.CKSUM.append(
                        [jax.lax.all_gather(_vl._ck(a), axis)[0] for a in kv[g : g + 8]]
                    )
            else:
                # dev: the first 8 KV arrays at forward end (after every layer's KV write)
                _vl.CKSUM.append(
                    [jax.lax.all_gather(_vl._ck(a), axis)[0] for a in kv[:8]]
                )
                _vl.CKSUM.append(
                    [jax.lax.all_gather(_vl._ck(a), axis)[2] for a in kv[:8]]
                )
        if _vl.CKSUM:
            # dev (V3DEV=cksum): 8 uint32 values per v3 call as bytes (0..255, exact in bf16)
            # in aux rows -24..-5 (the check stats keep -3..-1)
            vals = jnp.stack(
                [jnp.stack((c + [jnp.uint32(0)] * 8)[:8]) for c in _vl.CKSUM[:80]]
            )
            by = jnp.stack([(vals >> (8 * k)) & jnp.uint32(255) for k in range(4)], -1)
            by = jnp.pad(by.reshape(-1).astype(_F32), (0, 20 * LANE))[
                : 20 * LANE
            ].reshape(20, LANE)
            aux_out = aux_out.at[-24:-4, :LANE].set(by.astype(aux_out.dtype))
        if c.ep_stats:
            # one all-reduce per chunk: every rank keeps the same totals
            add = jax.lax.psum(jnp.stack(pf_counts), axis)
            return (ag(hidden, axis), aux_out, *kv, pf_log + add)
        return (ag(hidden, axis), aux_out, *kv)

    return forward
