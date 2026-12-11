# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash Layout 2 (TP8 attention) decode megakernel, rung 1a: one Pallas call per device for
csa2 output -> wo_a -> wo_b (row-parallel, FP8) -> all-reduce -> the attention->MoE mHC seam (K-10) + its gates.

The reduce-scatter is streamed in wo_b's owner-column order (each [rows, 640] partial leaves as soon as it is
computed), summed in the two-shot kernel's order, and the all-gather is folded into the seam chunk by chunk. One entry
barrier, collective_id 19, rank as an input. Replaces, per layer: the XLA FP8 wo_a / wo_b linears, the two-shot
all-reduce (kernels/twoshot_all_reduce.py), shifted_post_pre_rms._shifted_jax and its _pre_gates call.

Not wired into serving yet (no flag, no custom op). The Perf Lab option for the pack
`sglang-dsv41-l2-layer-unfused` (K-25) embeds the code between the markers below verbatim and is the measured
path; its notes (design, VMEM budget, expected saving, risks) live with that option, outside the tree.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# ===================================================================================== rung 1a core
# Kept free of Perf Lab and spec imports so serving can lift it as is.

COLLECTIVE_ID = 19
WORLD = 8  # TP8 attention over the 8 TensorCores of one tpu7x 2x2x1 host
HIDDEN = 5120
MULT = 4  # mHC streams
WIDTH = MULT * HIDDEN
MIXES = MULT * (MULT + 2)
KA = 8 * 512  # local heads x head dim: wo_a's K per rank
O_RANK = 1024  # one o-group per rank: wo_a's N, wo_b's K
CHUNK = HIDDEN // WORLD  # 640 output columns per reduce-scatter owner
KA_TILE = 512
FP8_MAX = 448.0  # finfo(float8_e4m3fn).max
NORM_COLS = 256  # the production seam's collapse_columns
MAX_ROWS = 32  # residual, partials and pads all live in VMEM (base-program regime)
# Local DMAs in flight (F-0003: ~10 saturate HBM); not a sweep knob (F-0131).
DEFAULT_DMA_DEPTH = 12

_LANES = 128


def n_local_dmas(weights_vmem: bool) -> int:
    """o, [wo_a K tiles, wo_b owner chunks,] residual, mix weight."""
    return 1 + (0 if weights_vmem else KA // KA_TILE + WORLD) + 1 + MULT


def rows_supported(rows: int) -> bool:
    """The c4 verify buckets 6/12/18/24 (and 30): even, at most 32."""
    return 0 < rows <= MAX_ROWS and rows % 2 == 0


def _padded_rows(rows: int) -> int:
    return -(-rows // 16) * 16


def _padded_bytes(shape, itemsize: int) -> int:
    """sglang_tpu.kernels.vmem_limit.padded_bytes: (sublane, 128-lane) tiles."""
    shape = tuple(int(d) for d in shape) or (1,)
    lanes = -(-shape[-1] // 128) * 128
    sub = 8 * max(1, 4 // itemsize)
    rows = -(-(shape[-2] if len(shape) > 1 else 1) // sub) * sub
    lead = 1
    for d in shape[:-2]:
        lead *= d
    return lead * rows * lanes * itemsize


class _IssueWindow:
    """Local DMAs started in a fixed order, at most `depth` ahead of the last one waited for. Buffers are never
    reused, so the window only sets bandwidth and priority (the first-needed bytes land first)."""

    def __init__(self, copies, depth):
        self.copies, self.depth = copies, max(1, int(depth))
        self.issued, self.waited = 0, set()

    def _issue(self):
        self.copies[self.issued].start()
        self.issued += 1

    def prologue(self):
        while self.issued < min(self.depth, len(self.copies)):
            self._issue()

    def wait(self, i):
        assert i < self.issued and i not in self.waited, (i, self.issued)
        self.copies[i].wait()
        self.waited.add(i)
        if self.issued < len(self.copies):
            self._issue()


def _make_kernel(
    *,
    t,
    g,
    depth,
    weights_vmem,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult,
    sinkhorn,
    norm_eps,
):
    n_ka = KA // KA_TILE
    f32, bf16, fp8 = jnp.float32, jnp.bfloat16, jnp.float8_e4m3fn
    mesh_id = pl.DeviceIdType.MESH

    def kernel(
        rank_ref,  # SMEM [1] int32: this device's mesh position
        o_hbm, res_hbm, gin_ref, woa_hbm, woa_s_ref, wob_hbm, wob_s_ref, mix_hbm, scale_ref, base_ref, norm_ref,
        res_out_hbm, x_out_ref, pre_out, post_out, comb_out,
        *scratch,
    ):  # fmt: skip
        if weights_vmem:  # wo_a / wo_b arrive as VMEM operands (XLA prefetches them, as for the unfused linears)
            woa_v = wob_v = None
            (o_t, o_g, mix_v, res_t, res_g, rmix, part_g, send_t, rs_pad, xg, xpad, ysc, res_o_t, val_g,
             rsq_s, vsq_s, proj_s, dma_sems, out_sems, rs_send, rs_recv, ag_send, ag_recv) = scratch  # fmt: skip
        else:  # wo_a / wo_b stream from HBM through this kernel's own DMAs
            (o_t, o_g, woa_v, wob_v, mix_v, res_t, res_g, rmix, part_g, send_t, rs_pad, xg, xpad, ysc, res_o_t, val_g,
             rsq_s, vsq_s, proj_s, dma_sems, out_sems, rs_send, rs_recv, ag_send, ag_recv) = scratch  # fmt: skip
        me = rank_ref[0]

        def peer(k):
            return jax.lax.rem(me + k, WORLD)

        def dyn_cols(c):
            return pl.ds(pl.multiple_of(c * CHUNK, _LANES), CHUNK)

        # ---- 1. local DMAs, in the order they are consumed
        copies = [pltpu.make_async_copy(o_hbm, o_t, dma_sems.at[0])]
        wob_order = list(range(1, WORLD)) + [
            0
        ]  # owner me+k: peers first, own chunk last
        woa_at, wob_at = {}, {}
        if not weights_vmem:
            for k in range(n_ka):
                woa_at[k] = len(copies)
                src = woa_hbm.at[pl.ds(k * KA_TILE, KA_TILE), :]
                copies.append(
                    pltpu.make_async_copy(src, woa_v.at[k], dma_sems.at[len(copies)])
                )
            for k in wob_order:
                wob_at[k] = len(copies)
                src = wob_hbm.at[:, dyn_cols(peer(k))]
                copies.append(
                    pltpu.make_async_copy(src, wob_v.at[k], dma_sems.at[len(copies)])
                )
        res_at = len(copies)
        copies.append(pltpu.make_async_copy(res_hbm, res_t, dma_sems.at[len(copies)]))
        mix_at = len(copies)
        for j in range(MULT):
            rows = pl.ds(j * HIDDEN, HIDDEN)
            copies.append(
                pltpu.make_async_copy(
                    mix_hbm.at[rows, :], mix_v.at[rows, :], dma_sems.at[len(copies)]
                )
            )
        assert len(copies) == n_local_dmas(weights_vmem)
        issue = _IssueWindow(copies, depth)
        issue.prologue()

        # ---- 2. entry barrier: signal now, wait before the first remote write
        barrier = pltpu.get_barrier_semaphore()
        for k in range(1, WORLD):
            pl.semaphore_signal(
                barrier, 1, device_id=(peer(k),), device_id_type=mesh_id
            )

        # padding rows of the g-row compute buffers stay zero (as the seam's logical-rows path)
        if g > t:
            for ref, width in ((o_g, KA), (res_g, WIDTH), (xpad, CHUNK)):
                ref[pl.ds(t, g - t), :] = jnp.zeros((g - t, width), bf16)
        # per-token gate columns [g, 1]: gin rows are post 0-3, comb[i, j] at 4 + 4i + j, pre 20-23
        gates = gin_ref[...]
        if g > t:
            gates = jnp.pad(gates, ((0, 0), (0, g - t)))
        col = [gates[r : r + 1, :].T for r in range(MIXES)]
        post_c, pre_c = col[0:MULT], col[MIXES - MULT : MIXES]
        comb_c = [[col[MULT + MULT * i + j] for j in range(MULT)] for i in range(MULT)]

        # ---- 3. wo_a with fp8_linear's per-row FP8 activations; bf16(fp8 codes) x fp8 is exact on the MXU (F-0135)
        issue.wait(0)
        o_g[pl.ds(0, t), :] = o_t[...]
        amax = None
        for k in range(n_ka):
            blk = jnp.max(
                jnp.abs(o_g[:, pl.ds(k * KA_TILE, KA_TILE)].astype(f32)),
                axis=1,
                keepdims=True,
            )
            amax = blk if amax is None else jnp.maximum(amax, blk)
        xs = jnp.maximum(amax / FP8_MAX, 1e-12)
        for k in range(n_ka):
            sl = pl.ds(k * KA_TILE, KA_TILE)
            o_g[:, sl] = (o_g[:, sl].astype(f32) / xs).astype(fp8).astype(bf16)
        acc = None
        for k in range(n_ka):
            if weights_vmem:
                w_tile = woa_hbm[pl.ds(k * KA_TILE, KA_TILE), :]
            else:
                issue.wait(woa_at[k])
                w_tile = woa_v[k]
            part = jnp.dot(
                o_g[:, pl.ds(k * KA_TILE, KA_TILE)], w_tile, preferred_element_type=f32
            )
            acc = part if acc is None else acc + part
        # [g, O_RANK]: the unfused wo_a output (fp8_linear rounds it to bf16)
        oa = (acc * xs * woa_s_ref[...]).astype(bf16)
        oaf = oa.astype(f32)
        xs2 = jnp.maximum(jnp.max(jnp.abs(oaf), axis=1, keepdims=True) / FP8_MAX, 1e-12)
        oaq = (oaf / xs2).astype(fp8).astype(bf16)

        # ---- 4. wo_b by owner chunk; each partial leaves for its owner as soon as it is rounded
        # my partial for owner me+k -> its pad slot k; the owner's slot k holds (owner - k)'s
        def rs_copy(k):
            return pltpu.make_async_remote_copy(
                send_t.at[k],
                rs_pad.at[k],
                rs_send.at[k],
                rs_recv.at[k],
                device_id=(peer(k),),
                device_id_type=mesh_id,
            )

        for k in wob_order:
            if weights_vmem:
                w_chunk = wob_hbm[:, dyn_cols(peer(k))]
            else:
                issue.wait(wob_at[k])
                w_chunk = wob_v[k]
            p = jnp.dot(oaq, w_chunk, preferred_element_type=f32)
            part_g[...] = (p * xs2 * wob_s_ref[:, dyn_cols(peer(k))]).astype(bf16)
            if k == 0:
                rs_pad[0] = part_g[pl.ds(0, t), :]
            else:
                send_t[k] = part_g[pl.ds(0, t), :]
                if k == 1:
                    pl.semaphore_wait(barrier, WORLD - 1)
                rs_copy(k).start()

        # ---- 5. under the reduce-scatter round: rmix_j = sum_i comb[i, j] * residual_i for every column
        issue.wait(res_at)
        for s in range(WORLD):
            for i in range(MULT):
                cs = pl.ds(i * HIDDEN + s * CHUNK, CHUNK)
                res_g[pl.ds(0, t), cs] = res_t[:, cs]
            for j in range(MULT):
                r_acc = None
                for i in range(MULT):
                    term = comb_c[i][j] * res_g[
                        :, pl.ds(i * HIDDEN + s * CHUNK, CHUNK)
                    ].astype(f32)
                    r_acc = term if r_acc is None else r_acc + term
                rmix[j, :, pl.ds(s * CHUNK, CHUNK)] = r_acc

        # ---- 6a. finish the reduce-scatter (two-shot order: own, me-1, me-2, ...) and start the all-gather
        for k in range(1, WORLD):
            rs_copy(k).wait_recv()
        total = rs_pad[0].astype(f32)
        for k in range(1, WORLD):
            total = total + rs_pad[k].astype(f32)
        xg[:, dyn_cols(me)] = total.astype(bf16)

        # owner's chunk to owner+k, counted on semaphore index k at both ends
        def ag_copy(owner, k):
            cs = dyn_cols(owner)
            return pltpu.make_async_remote_copy(
                xg.at[:, cs], xg.at[:, cs], ag_send.at[k], ag_recv.at[k],
                device_id=(jax.lax.rem(owner + k, WORLD),), device_id_type=mesh_id,
            )  # fmt: skip

        for k in range(1, WORLD):
            ag_copy(me, k).start()

        # ---- 6b. the all-gather folded into the seam, in arrival order: own chunk (during the round), then the
        # chunk of me-1, me-2, ... (each owner sends to owner+1 first). Per-chunk partial sums go to slots indexed by
        # the chunk and are added in chunk order afterwards, so every rank rounds them the same way.
        for j in range(MULT):
            issue.wait(mix_at + j)

        # new residual columns of stream j, chunk c (the k-th chunk processed)
        def out_copy(k, c, j):
            cs = pl.ds(pl.multiple_of(j * HIDDEN + c * CHUNK, _LANES), CHUNK)
            return pltpu.make_async_copy(
                res_o_t.at[:, cs], res_out_hbm.at[:, cs], out_sems.at[k * MULT + j]
            )

        out_copies = []
        for k in range(WORLD):
            # traced chunk id; its sender used semaphore index k
            c = jax.lax.rem(me - k + WORLD, WORLD)
            if k:
                ag_copy(c, k).wait_recv()
            cs = dyn_cols(c)
            xpad[pl.ds(0, t), :] = xg[:, cs]
            x = xpad[...].astype(f32)
            terms, rsq, proj = [], None, None
            for j in range(MULT):
                y = (post_c[j] * x + rmix[j, :, cs]).astype(bf16)
                ysc[j] = y
                res_o_t[
                    :, pl.ds(pl.multiple_of(j * HIDDEN + c * CHUNK, _LANES), CHUNK)
                ] = ysc[j, pl.ds(0, t), :]
                yf = y.astype(f32)
                for lane in range(CHUNK // _LANES):
                    q = yf[:, lane * _LANES : (lane + 1) * _LANES]
                    rsq = q * q if rsq is None else rsq + q * q
                terms.append(pre_c[j] * yf)
                w_rows = pl.ds(pl.multiple_of(j * HIDDEN + c * CHUNK, _LANES), CHUNK)
                pj = jnp.dot(y, mix_v[w_rows, :], preferred_element_type=f32)
                proj = pj if proj is None else proj + pj
            v = functools.reduce(jnp.add, terms).astype(bf16)
            val_g[:, cs] = v
            vf = v.astype(f32)
            vsq = None
            for lane in range(CHUNK // _LANES):
                q = vf[:, lane * _LANES : (lane + 1) * _LANES]
                vsq = q * q if vsq is None else vsq + q * q
            rsq_s[c] = rsq
            vsq_s[c] = vsq
            proj_s[c] = proj
            for j in range(MULT):
                out_copies.append(out_copy(k, c, j))
                out_copies[-1].start()
        rsq = vsq = proj = None
        for c in range(WORLD):  # chunk order on every rank
            rsq = rsq_s[c] if rsq is None else rsq + rsq_s[c]
            vsq = vsq_s[c] if vsq is None else vsq + vsq_s[c]
            proj = proj_s[c] if proj is None else proj + proj_s[c]

        # ---- 7. gates: shifted_post_pre_rms.finish_projection + the _pre_gates body on one 128-token block
        pt = proj.T  # [128, g]
        mix = pt[0:MIXES] + pt[MIXES : 2 * MIXES] + pt[2 * MIXES : 3 * MIXES]
        sq = jnp.sum(rsq, axis=1, keepdims=True).T  # [1, g]
        if g < _LANES:
            mix = jnp.pad(mix, ((0, 0), (0, _LANES - g)))
            sq = jnp.pad(sq, ((0, 0), (0, _LANES - g)))
        m = MULT
        mixed = mix * jax.lax.rsqrt(sq / (m * HIDDEN) + rms_eps)
        scales = scale_ref[...][:, None]
        bias = base_ref[...][:, None]
        pre_logits = mixed[:m, :] * scales[:1, :] + bias[:m, :]
        pre_mix = jax.nn.sigmoid(pre_logits) + hc_pre_eps
        post_logits = mixed[m : 2 * m, :] * scales[1:2, :] + bias[m : 2 * m, :]
        post_mix = jax.nn.sigmoid(post_logits) * hc_post_mult
        comb_logits = (mixed[2 * m :, :] * scales[2:3, :] + bias[2 * m :, :]).reshape(
            m, m, _LANES
        )
        comb_mix = jax.nn.softmax(comb_logits, axis=1) + hc_sinkhorn_eps
        comb_mix = comb_mix / (
            jnp.sum(comb_mix, axis=0, keepdims=True) + hc_sinkhorn_eps
        )
        for _ in range(sinkhorn - 1):
            comb_mix = comb_mix / (
                jnp.sum(comb_mix, axis=1, keepdims=True) + hc_sinkhorn_eps
            )
            comb_mix = comb_mix / (
                jnp.sum(comb_mix, axis=0, keepdims=True) + hc_sinkhorn_eps
            )
        pre_out[...] = pre_mix[:, :t]
        post_out[...] = post_mix[:, :t]
        comb_out[...] = comb_mix[..., :t]

        # value RMS norm (shifted_post_pre_rms._rms_norm_inplace)
        inv = jax.lax.rsqrt(jnp.sum(vsq, axis=1, keepdims=True) / HIDDEN + norm_eps)
        for cb in range(HIDDEN // NORM_COLS):
            sl = pl.ds(cb * NORM_COLS, NORM_COLS)
            part = val_g[:, sl].astype(f32)
            w = norm_ref[sl].astype(f32)[None, :]
            val_g[:, sl] = (part * inv * w).astype(bf16)
        x_out_ref[...] = val_g[pl.ds(0, t), :]

        # ---- 8. drain: residual write-back and every send (sources stay live until they are read)
        for cp in out_copies:
            cp.wait()
        for k in range(1, WORLD):
            rs_copy(k).wait_send()
            ag_copy(me, k).wait_send()

    return kernel, n_local_dmas(weights_vmem)


def _scratch(t, g, weights_vmem=False):
    f32, bf16, fp8 = jnp.float32, jnp.bfloat16, jnp.float8_e4m3fn
    weights = [] if weights_vmem else [
        ("woa_v", (KA // KA_TILE, KA_TILE, O_RANK), fp8),
        ("wob_v", (WORLD, O_RANK, CHUNK), fp8),
    ]  # fmt: skip
    return [
        ("o_t", (t, KA), bf16),
        ("o_g", (g, KA), bf16),
        *weights,
        ("mix_v", (WIDTH, _LANES), bf16),
        ("res_t", (t, WIDTH), bf16),
        ("res_g", (g, WIDTH), bf16),
        ("rmix", (MULT, g, HIDDEN), f32),
        ("part_g", (g, CHUNK), bf16),
        ("send_t", (WORLD, t, CHUNK), bf16),
        ("rs_pad", (WORLD, t, CHUNK), bf16),
        ("xg", (t, HIDDEN), bf16),
        ("xpad", (g, CHUNK), bf16),
        ("ysc", (MULT, g, CHUNK), bf16),
        ("res_o_t", (t, WIDTH), bf16),
        ("val_g", (g, HIDDEN), bf16),
        (
            "rsq_s",
            (WORLD, g, _LANES),
            f32,
        ),  # per-chunk partial square sums of the new residual
        ("vsq_s", (WORLD, g, _LANES), f32),  # ... of the value
        ("proj_s", (WORLD, g, _LANES), f32),  # ... mix projection
    ]


def vmem_budget(rows: int, weights_vmem: bool = False) -> dict:
    """Declared VMEM per device (padded tiles): scratch + the VMEM-blocked operands, and the limit passed to Mosaic.
    With weights_vmem, wo_a / wo_b (9.4 MiB) are VMEM operands that XLA places (not in the kernel's scoped limit)."""
    t, g = rows, _padded_rows(rows)
    scratch = {
        name: _padded_bytes(shape, jnp.dtype(dt).itemsize)
        for name, shape, dt in _scratch(t, g, weights_vmem)
    }
    blocks = {
        "gin": _padded_bytes((MIXES, t), 4), "woa_s": _padded_bytes((1, O_RANK), 4),
        "wob_s": _padded_bytes((1, HIDDEN), 4), "scale+base": 2 * _padded_bytes((1, 128), 4),
        "norm": _padded_bytes((HIDDEN,), 2), "x_out": _padded_bytes((t, HIDDEN), 2),
        "gates_out": 2 * _padded_bytes((MULT, t), 4) + _padded_bytes((MULT, MULT, t), 4),
    }  # fmt: skip
    xla_vmem_operands = (
        {
            "wo_a": _padded_bytes((KA, O_RANK), 1),
            "wo_b": _padded_bytes((O_RANK, HIDDEN), 1),
        }
        if weights_vmem
        else {}
    )
    need = sum(scratch.values()) + sum(blocks.values())
    # vmem_limit.scoped_limit's rule: need * 1.25 + 4 MiB, rounded up to a MiB
    limit = -(-int(need * 1.25 + (4 << 20)) // (1 << 20)) * (1 << 20)
    return {
        "scratch": scratch,
        "blocks": blocks,
        "xla_vmem_operands": xla_vmem_operands,
        "need": need,
        "limit": limit,
    }


def rung1a_call(
    o2, residual, gin, wo_a, wo_a_s, wo_b, wo_b_s, mix, scale, base, norm, rank, *,
    rms_eps=1e-6, hc_eps=1e-6, sinkhorn=20, norm_eps=1e-6, hc_post_mult=2.0,
    depth=DEFAULT_DMA_DEPTH, weights_vmem=False, interpret=None,
):  # fmt: skip
    """Per-device body (inside a shard_map over the ("model",) TP8 mesh).

    o2 [t, 4096] bf16 (csa2 output, local heads), residual [t, 20480] bf16, gin [24, t] f32 (post | comb[i, j] | pre,
    tokens on lanes), wo_a [4096, 1024] fp8, wo_a_s [1, 1024] f32, wo_b [1024, 5120] fp8 (row-parallel shard),
    wo_b_s [1, 5120] f32, mix [20480, 128] bf16 (pack_mix_weight), scale [3] f32, base [24] f32, norm [5120] bf16,
    rank [1] int32. weights_vmem: wo_a / wo_b as VMEM operands (XLA prefetches them across ops, as it does for the
    unfused XLA linears) instead of streaming them from HBM inside the kernel. Returns (residual [t, 20480] bf16, x [t, 5120] bf16 (RMS-normed MoE input), pre [4, t],
    post [4, t], comb [4, 4, t] f32).
    """
    t = residual.shape[0]
    assert rows_supported(t), (
        f"rung 1a serves even row counts up to {MAX_ROWS}, got {t}"
    )
    assert o2.shape == (t, KA) and o2.dtype == jnp.bfloat16
    assert residual.shape == (t, WIDTH) and residual.dtype == jnp.bfloat16
    assert gin.shape == (MIXES, t) and gin.dtype == jnp.float32
    assert wo_a.shape == (KA, O_RANK) and wo_b.shape == (O_RANK, HIDDEN)
    assert wo_a_s.shape == (1, O_RANK) and wo_b_s.shape == (1, HIDDEN)
    assert (
        mix.shape == (WIDTH, _LANES)
        and scale.shape == (3,)
        and base.shape == (MIXES,)
        and norm.shape == (HIDDEN,)
    )
    g = _padded_rows(t)
    kernel, n_local = _make_kernel(
        t=t, g=g, depth=depth, weights_vmem=weights_vmem, rms_eps=rms_eps, hc_pre_eps=hc_eps, hc_sinkhorn_eps=hc_eps,
        hc_post_mult=hc_post_mult, sinkhorn=sinkhorn, norm_eps=norm_eps,
    )  # fmt: skip
    any_ = pl.BlockSpec(memory_space=pl.ANY)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    scratch = [pltpu.VMEM(shape, dt) for _, shape, dt in _scratch(t, g, weights_vmem)]
    scratch += [
        pltpu.SemaphoreType.DMA((n_local,)),
        pltpu.SemaphoreType.DMA((WORLD * MULT,)),
        pltpu.SemaphoreType.DMA((WORLD,)),
        pltpu.SemaphoreType.DMA((WORLD,)),
        pltpu.SemaphoreType.DMA((WORLD,)),
        pltpu.SemaphoreType.DMA((WORLD,)),
    ]
    wspec = vmem if weights_vmem else any_
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(),
        in_specs=[any_, any_, vmem, wspec, vmem, wspec, vmem, any_, vmem, vmem, vmem],
        out_specs=[any_, vmem, vmem, vmem, vmem],
        scratch_shapes=scratch,
    )
    f32 = jnp.float32
    out_shape = [
        jax.ShapeDtypeStruct((t, WIDTH), jnp.bfloat16),
        jax.ShapeDtypeStruct((t, HIDDEN), jnp.bfloat16),
        jax.ShapeDtypeStruct((MULT, t), f32),
        jax.ShapeDtypeStruct((MULT, t), f32),
        jax.ShapeDtypeStruct((MULT, MULT, t), f32),
    ]
    extra = {} if interpret is None else {"interpret": interpret}
    return pl.pallas_call(
        kernel,
        out_shape=out_shape,
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID,
            vmem_limit_bytes=vmem_budget(t, weights_vmem)["limit"],
        ),
        name=f"dsv41_l2_mk_rung1a{'_wv' if weights_vmem else ''}_tp{WORLD}",
        **extra,
    )(
        jnp.asarray(rank, jnp.int32).reshape(1),
        o2,
        residual,
        gin,
        wo_a,
        wo_a_s,
        wo_b,
        wo_b_s,
        mix,
        scale,
        base,
        norm,
    )


def rung1a_fused(
    o, residual, post, comb, pre, w, rank, *, rms_eps, hc_eps, sinkhorn, norm_eps, depth, weights_vmem=False,
    interpret=None,
):  # fmt: skip
    """The rung-1a span with the unfused chain's inputs and outputs: o [t, 8, 512] (csa2), residual, post [t, 4],
    comb [t, 4, 4], pre [t, 4], this layer's weights `w` (pack names) -> (residual, post [t, 4], comb, x, pre)."""
    t = residual.shape[0]
    gin = jnp.concatenate(
        [
            post.reshape(t, MULT).T,
            comb.transpose(1, 2, 0).reshape(MULT * MULT, t),
            pre.T,
        ],
        axis=0,
    ).astype(jnp.float32)
    res, x, pre_o, post_o, comb_o = rung1a_call(
        o.reshape(t, KA), residual, gin,
        w["wo_a"], w["wo_a_s"].reshape(1, O_RANK), w["wo_b"], w["wo_b_s"].reshape(1, HIDDEN),
        w["ffn_mix"], w["ffn_scale"], w["ffn_base"], w["ffn_norm"], rank,
        rms_eps=rms_eps, hc_eps=hc_eps, sinkhorn=sinkhorn, norm_eps=norm_eps, depth=depth,
        weights_vmem=weights_vmem, interpret=interpret,
    )  # fmt: skip
    return res, post_o.T, comb_o.transpose(2, 0, 1), x, pre_o.T


# ===================================================================================== end of rung 1a core
