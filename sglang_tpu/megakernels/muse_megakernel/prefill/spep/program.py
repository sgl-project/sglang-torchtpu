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
    # c.fused_moe: the fp4 layers' MoE on moe/pallas/fused_moe_v3, reading decode EP's layout
    # (u32 / e2m1 words along K, per-chunk [gate | up] w13 columns) in place
    fused_fns = {}

    def fused_moe(me, xe8, xs, ids, w13, s13, w2, s2, expert_offset=0):
        """Slot-major [K * Ts, 16, 128] bf16 pair-row words through fused_moe_v3."""
        from sglang_tpu.moe.pallas import fused_moe_v3

        ep_chunk = w13.shape[-1] // (2 * tp)
        inter = w2.shape[1] * 8 if w2.dtype == jnp.int32 else w2.shape[1]
        key = (inter, s13.shape[1], expert_offset)
        if key not in fused_fns:
            fused_fns[key] = fused_moe_v3.shard_moe_fn(
                tokens_per_shard=Ts, num_shards=tp, hidden=He, inter=inter,
                experts_per_shard=El, top_k=K, tile_rows=256, axis=axis,
                weight_block=He // s13.shape[1],
                config=fused_moe_v3.Config(activation_block=2048),
                ep_chunk=ep_chunk, expert_offset=expert_offset,
            )  # fmt: skip
        # the pool's e4m3 rows and row scales go in as they are (no bf16 round trip)
        return fused_fns[key](
            xe8.reshape(Ts, He),
            ids,
            w13,
            w2,
            s13,
            s2,
            me.reshape(1),
            row_scales=xs.reshape(Ts, 1).astype(_F32),
        )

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

        # fused_moe_v3's int32 row words are read as they are (an XLA bitcast to u32 would be an
        # HBM copy): the high half's arithmetic >> then << 16 equals the logical one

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
        experts, kv = rest[: n_expert_refs(c)], list(rest[n_expert_refs(c) :])
        # the TP rank from meta: axis_index lowers to partition-id, which this export rejects
        me = meta[1]
        rope_rows = jnp.take(rope, pos, axis=0)
        own = jax.lax.dynamic_slice_in_dim(emb, me * Ts, Ts, axis=0)
        # the native decoder streams the bf16-rounded normalized embedding
        stream = _bf(_rms(own, c.rms_eps))
        aux = []
        swa_tables = psw.reshape(c.n_swa_groups, -1)
        for l in range(L):
            sm = smalls[l]
            stream, ids, tw, xe8, xs = attn_layer(
                l, me, stream, rope_rows, kv, kv_lens, pf, swa_tables, cu_q, dist, smalls,
                wqkvg, wo, wrouter, wpool,
            )  # fmt: skip
            # lane-dense [k, Ts] / [1, Ts] kernel outputs -> per own row
            ids, tw, xs = ids.T, tw.T, xs.reshape(Ts, 1)
            if c.fused_moe and c.expert_kinds[l] == "fp4":
                u = 4 * unit_of[l][0]
                w13, s13, w2, s2 = experts[u : u + 4]
                ig = unit_of[l][1]
                off = 0
                if ig is not None:  # a stacked expert group: refs [n, E, ...] flattened
                    off = ig * w13.shape[1]  # this layer's first expert slot
                    w13, s13, w2, s2 = (
                        t.reshape(-1, *t.shape[2:]) for t in (w13, s13, w2, s2)
                    )
                y = fused_moe(me, xe8, xs, ids, w13, s13, w2, s2, off)
                post = small_row(sm, "post_expert_w")[0, :He]
                # the gathered [K * Ts, 16, 128] row words as they are (a2a.Y_SUB word order)
                u8, u_s = _wsum_tiles(y.reshape(K, Ts, *y.shape[1:]), tw, post[None])
            else:
                u8, u_s = combine(moe(l, me, xe8, xs, ids, experts), tw, sm)
            # bf16: the unpool output feeds the post-FFN norm
            f = dense(u8, u_s, wunpool[l], sm, "wunpool", H).astype(_BF16)
            stream = residual(
                c, stream, sm, "ffn", f.astype(_F32) * small_row(sm, "post_ffn_w")
            )
            if l in c.capture_layers:
                # gathered now (sptp's way), not all at the end
                aux.append(ag(stream.astype(_BF16), axis))
        hidden = (_rms(stream.astype(_BF16), c.rms_eps) * final_norm[0]).astype(_BF16)
        aux_out = (
            jnp.concatenate(aux, axis=1)
            if aux
            else ag(jnp.zeros((Ts, LANE), _BF16), axis)
        )
        return (ag(hidden, axis), aux_out, *kv)

    return forward
