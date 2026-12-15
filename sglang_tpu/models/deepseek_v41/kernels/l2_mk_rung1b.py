"""Perf Lab code option for `sglang-dsv41-l2-layer-unfused` (K-25): DeepSeek-V4.1-Flash Layout-2 megakernel rung 1b.

One mechanism: the layer's MoE span plus the NEXT layer's MoE->attention seam run as ONE pallas_call per device instead of
    XLA router dot + sqrtsoftplus + router_topk choice kernel + XLA renorm / local-id masking / pads
    -> local_expert_loop (Pallas) + XLA FP8 TP8 shared expert (2 linears + quantization + SwiGLU)
    -> two-shot all-reduce (Pallas, collective_id 7)
    -> next layer's K-9 qa_chain_op._boundary_qa_rope (Pallas mHC seam + wqkv_a W8A8 epilogue) + _pre_gates (Pallas).
Everything else in the layer (qb, csa2, wo_a/wo_b + its all-reduce, K-10) is the baseline's code: `build` below is the
pack's `spec.build` with that span swapped for `moe_seam_fused` (the first layer's K-9 stays unfused because its y is the
case input; the last layer's MoE runs the same kernel without the seam and returns y).

Inside the call (per device, rank r of the TP8 ("model",) mesh, rank taken as a scalar input, never axis_index;
chip = r // 2 = EP rank, chip-mate = r ^ 1 = the moe-TP2 partner holding the other intermediate half):
  1. Entry: start the router weight (4 K-chunk DMAs into the last expert ring slot, a u32 view), shared-expert weight
     (4 + 1 DMAs) and residual DMAs; signal the barrier to the 7 peers.
  2. Router in VMEM: bf16 x @ gate_w (f32, split-K as the chunks land), sqrt(softplus), + bias + per-row choice bias,
     the production top-6 choice kernel body (router_topk._topk_kernel), renorm x 1.5, local ids of this EP rank;
     ids/weights VMEM -> SMEM.
  3. Distinct local experts deduplicated in SMEM in OWNER-BLOCK order (below), each expert's slab DMA started on
     pick for the first `depth`; under those DMAs the shared expert (FP8 activations, bf16(fp8) x fp8 dots, clamped
     SwiGLU, TP8 slice) and the y-independent half of the seam, rmix_j = sum_i comb[i, j] * residual_i (f32).
  4. The production expert loop body (fused_moe_v2.expert_ffn_blockscale over the VMEM ring, MXFP4 block-512).
     After each expert the blocks it closes leave at once (F-0014). Rows are split into 8 owner blocks of Rc rows; rank r
     closes them in the order
        3 x (mate-core blocks of the other chips) -> the mate's own block -> 3 x (own-core blocks of other chips) -> own,
     so a block's partial is sent when its last expert finishes:
        * mate-core block: rank partial P (bf16 as the unfused partial) -> chip-mate over die-to-die (F-0026);
        * own-core block of chip c': P + the mate's P (f32 chip sum) -> its owner on chip c' (3 cross-chip sends,
          half the ICI bytes of a flat reduce-scatter, F-0025);
     then an unconditional tail flush closes every block no expert closed (n_u = 0 or empty blocks: F-0236).
  5. Own block: own chip sum + the 3 chip sums from the other chips, fixed chip order 0..3 in f32 -> bf16 y block ->
     all-gather: to the mate and the same-core ranks of the other chips; each rank forwards the 3 cross-chip blocks it
     receives to its mate over die-to-die (pair route).
  6. As expert ring slots free up at the end of the loop, the next layer's wqkv_a (2 K halves) and mHC mix weight
     stream into them (u32 views; no extra VMEM), so they land under the loop tail and the all-gather.
  7. Seam (next layer's K-9, the production math): residual update bf16(post*y + rmix), collapse with the incoming
     pre, square sums, mix projection (3-part bf16 weight), the gate kernel body (sigmoid, softmax, 20 Sinkhorn
     rounds), RMSNorm, wqkv_a W8A8 + q/kv RMSNorm + kv RoPE (qa_chain._finish).

Collective id 20 (rung 1a took 19; >= 19 per the megakernel-build skill; unused at c0573d5a94). No operand is aliased
(F-0134). Every DMA semaphore is waited exactly once; every send is waited before exit. All dots are jax.lax.dot_general
/ jnp.dot (one MXU API, F-0183).

Numerics vs the unfused span: router logits (split-K) and the shared expert are the same math in a different
association; the all-reduce sums the same bf16 rank partials in f32 in another order (chip pairs first); the seam's
residual update is f32 on the VPU instead of the 3-part bf16 MXU dot; wqkv_a and the mix projection are split-K dots.
Not bit-exact: it needs the accuracy gate before serving (F-0115, F-0159).

Knobs (cfg): expert_loop_depth (the pack's, default 3; the ring keeps >= 3 slots for the seam weights), mk_shared
(1: shared expert in the kernel; 0: the baseline's XLA shared expert feeds the kernel), mk_strided (1: strided loads
unpack the gathered y; 0: single-row copies), mk_vmem_mib (scoped VMEM limit; default declared + 16 MiB, cap 62).

See NOTES.md next to this file for the design, VMEM/SMEM budget, expected saving and risks.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# ===================================================================================== rung 1b core
# Free of Perf Lab imports; production helpers are imported lazily (the tree must be importable, e.g. via
# spec._modules(), which stubs torch-facing packages).

COLLECTIVE_ID = 20
WORLD = 8  # TP8 over the 8 TensorCores of one tpu7x 2x2x1 host; chip = rank // 2
CHIPS = WORLD // 2
HIDDEN = 5120
MULT = 4
WIDTH = MULT * HIDDEN
MIXES = MULT * (MULT + 2)
EXPERTS = 384
N_LOCAL = 96  # EP4: experts per EP rank (= chip)
TOPK = 6
QB = 512
INTER_HALF = 1152  # moe-TP2 half of 2304
INTER_PAD = 1536
SHARED_LOCAL = 2304 // WORLD  # 288
Q_RANK = 1280
KV_DIM = 512
QA_N = Q_RANK + KV_DIM  # 1792
FP8_MAX = 448.0
ROUTED_SCALE = 1.5
RENORM_EPS = 1e-20
SWIGLU_LIMIT = 10.0
HC_POST_MULT = 2.0
LANE = 128
CH = HIDDEN // LANE  # 40 lane chunks per hidden row: an owner block is [Rc * 40, 128] f32 (row-packed)
NORM_COLS = 256  # the production seam's collapse_columns
QA_CHUNK = 256  # qa_chain.CHUNK_N
N_QA = QA_N // QA_CHUNK  # 7
MIX_CHUNKS = 16  # mix weight [20480, 128] bf16 = u32 [10240, 128] -> 16 x [640, 128] into one ring slot
MAX_ROWS = 32
SEAM_SLOTS = 3  # ring slots 0/1 take wqkv_a's two K halves, slot 2 the mix weight
GW_CHUNKS = 4  # router / shared-expert weights in K-row chunks: several DMAs in flight (one stream ~1.13 TB/s, F-0003)


def rows_supported(rows: int) -> bool:
    return 0 < rows <= MAX_ROWS


def dims(rows: int) -> dict:
    """Tp: expert-loop rows (local_expert_moe.LOOP_ROW_ALIGN = 8); Rc rows per owner block; Ts seam rows (16-padded as
    the production seam's single tile)."""
    tp = -(-rows // 8) * 8
    return dict(t=rows, tp=tp, rc=tp // WORLD, ts=-(-rows // 16) * 16)


def ring_slots(depth: int, with_seam: bool) -> int:
    """Expert ring slots: `depth` (production), at least SEAM_SLOTS when the seam weights reuse them."""
    return max(depth, SEAM_SLOTS) if with_seam else depth


def _align(n, m):
    return -(-n // m) * m


def _ring_dims():
    from sglang_tpu.moe.pallas.fused_moe_v2.host import PACK4, fp4_scale_rows
    from sglang_tpu.moe.pallas.fused_moe_v2.kernel import FP4_OUTPUT_CHUNK

    ring_half = _align(INTER_HALF, FP4_OUTPUT_CHUNK)
    return dict(
        ring_half=ring_half,
        k_rows=HIDDEN // PACK4,  # 640 u32 rows of a w1 slab
        w2_rows=INTER_HALF // PACK4,  # 144
        s1_rows=fp4_scale_rows(HIDDEN, QB, padded=True),
        s2_rows=fp4_scale_rows(INTER_PAD, QB, padded=True),
        nb1=HIDDEN // QB,
        nb2=-(-INTER_HALF // QB),
    )


def _bf16r(v):
    return v.astype(jnp.bfloat16).astype(jnp.float32)


def _owner(me, j):
    """Owner rank of block position j in rank `me`'s close order (scalar)."""
    chip, core = me // 2, me % 2
    if j < 3:
        return 2 * ((chip + j + 1) % CHIPS) + (1 - core)
    if j == 3:
        return me + 1 - 2 * core  # the chip-mate
    if j < 7:
        return 2 * ((chip + j - 3) % CHIPS) + core
    return me


def _names(*, with_seam, out_y, mk_shared):
    """(inputs, outputs) names of the pallas_call after the scalar-prefetched rank."""
    ins = ["x", "route_bias", "gate_bias", "gate_w"]
    ins += ["sh_w13", "sh_s13", "sh_w2", "sh_s2"] if mk_shared else ["sh_in"]
    ins += ["w1", "w2", "s1", "s2"]
    if with_seam:
        ins += ["residual", "post", "comb", "pre", "mix", "mscale", "mbase", "norm_w",
                "qa_w", "qa_s", "q_norm", "kv_norm", "cos_sin"]  # fmt: skip
    outs = ["y_out"] if out_y else []
    if with_seam:
        outs += ["res_out", "pre_out", "post_out", "comb_out", "q_out", "kv_out"]
    return ins, outs


_HBM_INPUTS = ("gate_w", "sh_w13", "sh_w2", "w1", "w2", "s1", "s2", "residual", "mix", "qa_w")


def _scratch(d, *, depth, with_seam, mk_shared):
    """[(name, shape)] in call order. Budget in NOTES.md (vmem_budget)."""
    rd = _ring_dims()
    t, tp, rc, ts = d["t"], d["tp"], d["rc"], d["ts"]
    blk = rc * CH
    slots = ring_slots(depth, with_seam)
    s = [
        ("xs", pltpu.VMEM((tp, HIDDEN), jnp.bfloat16)),
        ("sc_v", pltpu.VMEM((tp, EXPERTS), jnp.float32)),
        ("ch_v", pltpu.VMEM((tp, EXPERTS), jnp.float32)),
        ("wk_v", pltpu.VMEM((tp, TOPK), jnp.float32)),
        ("ik_v", pltpu.VMEM((tp, TOPK), jnp.int32)),
        ("ids_v", pltpu.VMEM((tp, LANE), jnp.int32)),
        ("wts_v", pltpu.VMEM((tp, LANE), jnp.float32)),
        ("ids_s", pltpu.SMEM((tp, LANE), jnp.int32)),
        ("wts_s", pltpu.SMEM((tp, LANE), jnp.float32)),
        ("own", pltpu.SMEM((WORLD,), jnp.int32)),
        ("blk_end", pltpu.SMEM((WORLD,), jnp.int32)),
        ("seen", pltpu.SMEM((N_LOCAL,), jnp.int32)),
        ("lid", pltpu.SMEM((N_LOCAL,), jnp.int32)),
        ("wmat", pltpu.SMEM((N_LOCAL * tp,), jnp.float32)),
        ("cnt", pltpu.SMEM((1,), jnp.int32)),
        ("w1r", pltpu.VMEM((slots, rd["k_rows"], 2 * rd["ring_half"]), jnp.uint32)),
        ("w2r", pltpu.VMEM((slots, rd["w2_rows"], HIDDEN), jnp.uint32)),
        ("s1r", pltpu.VMEM((slots, rd["s1_rows"], 2 * rd["ring_half"]), jnp.float32)),
        ("s2r", pltpu.VMEM((slots, rd["s2_rows"], HIDDEN), jnp.float32)),
        ("rsem", pltpu.SemaphoreType.DMA((slots, 4))),
        ("acc", pltpu.VMEM((tp, HIDDEN), jnp.float32)),  # routed partial (f32, natural layout)
        ("sh_o", pltpu.VMEM((tp, HIDDEN), jnp.float32)),  # shared-expert partial, bf16 values
        ("stA", pltpu.VMEM((4, blk, LANE), jnp.float32)),  # rank partials of the mate-core blocks
        ("rxA", pltpu.VMEM((CHIPS, blk, LANE), jnp.float32)),  # the mate's partials of my-core blocks, by chip
        ("stB", pltpu.VMEM((3, blk, LANE), jnp.float32)),  # chip sums of the other chips' my-core blocks
        ("rxB", pltpu.VMEM((CHIPS, blk, LANE), jnp.float32)),  # the other chips' sums of my block, by chip
        ("cown", pltpu.VMEM((blk, LANE), jnp.float32)),
        ("agb", pltpu.VMEM((WORLD, blk, LANE), jnp.bfloat16)),  # all-gathered y blocks (bf16), by owner
        ("yst", pltpu.VMEM((tp * CH, LANE), jnp.float32)),  # y row-packed, f32
        ("ynat", pltpu.VMEM((ts, HIDDEN), jnp.float32)),  # y natural layout (bf16 values), zero rows >= t
        ("lsem", pltpu.SemaphoreType.DMA((8,))),  # local: (2) w2, residual in (3) / out (4), ids (5), wts (6)
        ("gsem", pltpu.SemaphoreType.DMA((2, GW_CHUNKS))),  # gate_w / sh_w13 K-row chunks
        ("sA", pltpu.SemaphoreType.DMA((4,))),
        ("rA", pltpu.SemaphoreType.DMA((CHIPS,))),
        ("sB", pltpu.SemaphoreType.DMA((3,))),
        ("rB", pltpu.SemaphoreType.DMA((CHIPS,))),
        ("sC", pltpu.SemaphoreType.DMA((4,))),
        ("rC", pltpu.SemaphoreType.DMA((WORLD,))),
        ("sF", pltpu.SemaphoreType.DMA((3,))),
    ]
    if mk_shared:
        s += [
            ("w13v", pltpu.VMEM((HIDDEN, 2 * SHARED_LOCAL), jnp.float8_e4m3fn)),
            ("w2v", pltpu.VMEM((SHARED_LOCAL, HIDDEN), jnp.float8_e4m3fn)),
        ]
    if with_seam:
        s += [
            ("res_st", pltpu.VMEM((t, WIDTH), jnp.bfloat16)),  # residual in (DMA), then out (DMA)
            ("rmix", pltpu.VMEM((MULT, ts, HIDDEN), jnp.float32)),  # sum_i comb[i, j] * residual_i, before y lands
            ("res_n", pltpu.VMEM((ts, WIDTH), jnp.bfloat16)),  # updated residual
            ("gpo", pltpu.VMEM((ts, LANE), jnp.float32)),  # incoming gates, rows >= t zero: post (lanes 0..3),
            ("gcb", pltpu.VMEM((ts, LANE), jnp.float32)),  # comb (lanes 0..15, i * 4 + j),
            ("gpr", pltpu.VMEM((ts, LANE), jnp.float32)),  # pre (lanes 0..3)
            ("valr", pltpu.VMEM((ts, HIDDEN), jnp.bfloat16)),
            ("mh", pltpu.VMEM((MIXES, LANE), jnp.float32)),
            ("sqh", pltpu.VMEM((1, LANE), jnp.float32)),
            ("qy", pltpu.VMEM((ts, QA_N), jnp.bfloat16)),
            ("qsem", pltpu.SemaphoreType.DMA((2, N_QA))),
            ("msem", pltpu.SemaphoreType.DMA((MIX_CHUNKS,))),
        ]
    return s


def vmem_budget(rows: int, depth: int = 3, with_seam: bool = True, mk_shared: bool = True) -> dict:
    """Declared VMEM / SMEM bytes of the scratch (tile-padded) and the limit the call asks for."""
    d = dims(rows)

    def padded(shape, itemsize):
        shape = tuple(shape)
        lanes = -(-shape[-1] // 128) * 128
        sub = 8 * max(1, 4 // itemsize)
        rows_ = -(-shape[-2] // sub) * sub if len(shape) >= 2 else 1
        lead = 1
        for x in shape[:-2]:
            lead *= x
        return lead * rows_ * lanes * itemsize

    vmem = smem = 0
    for _, spec_ in _scratch(d, depth=depth, with_seam=with_seam, mk_shared=mk_shared):
        space = str(spec_.memory_space)
        if space == "smem":
            n = 1
            for x in spec_.shape:
                n *= x
            smem += n * 4
        elif space == "vmem":
            vmem += padded(spec_.shape, jnp.dtype(spec_.dtype).itemsize)
    # VMEM-resident operands (inputs and outputs Pallas places in VMEM).
    t, ts = d["t"], d["ts"]
    io = [((t, HIDDEN), 2), ((t, EXPERTS), 4), ((1, EXPERTS), 4)]
    io += [((1, 2 * SHARED_LOCAL), 4), ((1, HIDDEN), 4)] if mk_shared else [((t, HIDDEN), 2)]
    io += [((t, HIDDEN), 2)]  # y out
    if with_seam:
        io += [((t, MULT), 4), ((t, MULT * MULT), 4), ((t, MULT), 4), ((1, 3), 4), ((1, MIXES), 4),
               ((1, HIDDEN), 2), ((1, QA_N), 4), ((1, Q_RANK), 2), ((1, KV_DIM), 2), ((ts, 64), 4),
               ((MULT, LANE), 4), ((MULT, LANE), 4), ((MULT, MULT, LANE), 4), ((ts, Q_RANK), 2), ((ts, KV_DIM), 2)]  # fmt: skip
    vmem += sum(padded(s, i) for s, i in io)
    limit = min(vmem + (16 << 20), 62 << 20)
    return dict(declared=vmem, smem=smem, limit=limit)


def _make_kernel(d, *, depth, with_seam, out_y, mk_shared, mk_strided, rms_eps, hc_eps, sinkhorn, norm_eps, qa_eps):
    from sglang_tpu.kernels.router_topk import _topk_kernel
    from sglang_tpu.models.deepseek_v41.fused_ep import ACT_FN
    from sglang_tpu.models.deepseek_v41.kernels.qa_chain import _finish, _quantize
    from sglang_tpu.moe.pallas.fused_moe_v2.host import FP4, FP8, PACK4
    from sglang_tpu.moe.pallas.fused_moe_v2.kernel import expert_ffn_blockscale, rowquant_fp8

    rd = _ring_dims()
    t, tp, rc, ts = d["t"], d["tp"], d["rc"], d["ts"]
    blk = rc * CH
    slots = ring_slots(depth, with_seam)
    ring_half, w2_rows, s1_rows, s2_rows, nb1, nb2 = (rd[k] for k in ("ring_half", "w2_rows", "s1_rows", "s2_rows", "nb1", "nb2"))  # fmt: skip
    ins, outs = _names(with_seam=with_seam, out_y=out_y, mk_shared=mk_shared)
    scratch = [n for n, _ in _scratch(d, depth=depth, with_seam=with_seam, mk_shared=mk_shared)]
    names = ins + outs + scratch
    mesh_id = pl.DeviceIdType.MESH

    def kernel(rank_ref, *refs):
        R = dict(zip(names, refs, strict=True))
        me = rank_ref[0]
        chip, core = me // 2, me % 2
        mate = me + 1 - 2 * core

        def live(o):  # owner o holds at least one live row (same predicate on every rank)
            return o * rc < t

        def u32(ref):
            return ref if ref.dtype == jnp.uint32 else ref.bitcast(jnp.uint32)

        # ---- 1. entry: local DMAs, barrier signal ------------------------------------------------------------
        lsem, gsem = R["lsem"], R["gsem"]
        kc = HIDDEN // GW_CHUNKS

        def chunk_copy(src, dst, j, k):
            return pltpu.make_async_copy(src.at[pl.ds(k * kc, kc), :], dst.at[pl.ds(k * kc, kc), :], gsem.at[j, k])

        # The router weight lands in the last expert ring slot (u32 view: bf16 rows 2r, 2r+1 = u32 row r), whose
        # first expert slab is only issued by the dedup, after the router has run.
        gw_u, gw_slot, gw_rows = u32(R["gate_w"]), slots - 1, kc // 2
        c_gw = [
            pltpu.make_async_copy(gw_u.at[pl.ds(k * gw_rows, gw_rows), :],
                                  R["w1r"].at[gw_slot, pl.ds(0, gw_rows), pl.ds(k * EXPERTS, EXPERTS)], gsem.at[0, k])
            for k in range(GW_CHUNKS)
        ]  # fmt: skip
        for cp in c_gw:
            cp.start()
        if mk_shared:
            c_w13 = [chunk_copy(R["sh_w13"], R["w13v"], 1, k) for k in range(GW_CHUNKS)]
            c_w2 = pltpu.make_async_copy(R["sh_w2"], R["w2v"], lsem.at[2])
            for cp in c_w13:
                cp.start()
            c_w2.start()
        if with_seam:
            c_res = pltpu.make_async_copy(R["residual"], R["res_st"], lsem.at[3])
            c_res.start()
        barrier = pltpu.get_barrier_semaphore()
        for off in range(1, WORLD):
            pl.semaphore_signal(barrier, 1, device_id=(jnp.mod(me + off, WORLD),), device_id_type=mesh_id)

        # ---- 2. router -----------------------------------------------------------------------------------------
        xs = R["xs"]
        xs[pl.ds(0, t), :] = R["x"][...]
        if tp > t:
            xs[pl.ds(t, tp - t), :] = jnp.zeros((tp - t, HIDDEN), jnp.bfloat16)
        logits = None
        for k, cp in enumerate(c_gw):  # split-K as the chunks land
            cp.wait()
            wk = pltpu.bitcast(R["w1r"][gw_slot, pl.ds(0, gw_rows), pl.ds(k * EXPERTS, EXPERTS)], jnp.bfloat16)
            part = jnp.dot(xs[:, pl.ds(k * kc, kc)], wk, preferred_element_type=jnp.float32)
            logits = part if logits is None else logits + part
        # jax.nn.softplus = logaddexp(x, 0) = max(x, 0) + log1p(exp(-|x|))
        scores = jnp.sqrt(jnp.maximum(logits, 0.0) + jnp.log1p(jnp.exp(-jnp.abs(logits))))
        R["sc_v"][...] = scores
        R["ch_v"][...] = scores + R["gate_bias"][...]
        R["ch_v"][pl.ds(0, t), :] = R["ch_v"][pl.ds(0, t), :] + R["route_bias"][...]
        _topk_kernel(R["sc_v"], R["ch_v"], R["wk_v"], R["ik_v"], k=TOPK, renormalize=False, eps=0.0, scale=1.0,
                     prescored=True, with_choice=True)  # fmt: skip
        wsel = R["wk_v"][...]
        wsel = wsel / (jnp.sum(wsel, axis=-1, keepdims=True) + RENORM_EPS) * ROUTED_SCALE
        local = R["ik_v"][...] - chip * N_LOCAL
        row = jax.lax.broadcasted_iota(jnp.int32, (tp, TOPK), 0)
        valid = (local >= 0) & (local < N_LOCAL) & (row < t)
        R["ids_v"][...] = jnp.full((tp, LANE), -1, jnp.int32)
        R["ids_v"][:, pl.ds(0, TOPK)] = jnp.where(valid, local, -1)
        R["wts_v"][...] = jnp.zeros((tp, LANE), jnp.float32)
        R["wts_v"][:, pl.ds(0, TOPK)] = jnp.where(valid, wsel, 0.0)
        c_ids = pltpu.make_async_copy(R["ids_v"], R["ids_s"], lsem.at[5])
        c_wts = pltpu.make_async_copy(R["wts_v"], R["wts_s"], lsem.at[6])
        c_ids.start()
        c_wts.start()
        own, blk_end = R["own"], R["blk_end"]
        for j in range(WORLD):
            own[j] = _owner(me, j)
        c_ids.wait()
        c_wts.wait()

        # ---- 3. dedup in owner-block order; first `depth` slabs start on pick ----------------------------------
        w1u, w2u = u32(R["w1"]), u32(R["w2"])
        s1h, s2h = R["s1"], R["s2"]
        w1r, w2r, s1r, s2r, rsem = R["w1r"], R["w2r"], R["s1r"], R["s2r"], R["rsem"]
        ids_s, wts_s, seen, lid, wmat, cnt = R["ids_s"], R["wts_s"], R["seen"], R["lid"], R["wmat"], R["cnt"]

        def copies(j, slot):
            e = lid[j]
            return (
                pltpu.make_async_copy(w1u.at[e, :, pl.ds(0, INTER_HALF)], w1r.at[slot, :, pl.ds(0, INTER_HALF)],
                                      rsem.at[slot, 0]),
                pltpu.make_async_copy(w1u.at[e, :, pl.ds(INTER_PAD, INTER_HALF)],
                                      w1r.at[slot, :, pl.ds(ring_half, INTER_HALF)], rsem.at[slot, 0]),
                pltpu.make_async_copy(w2u.at[e, pl.ds(0, w2_rows), :], w2r.at[slot], rsem.at[slot, 1]),
                pltpu.make_async_copy(s1h.at[pl.ds(e * s1_rows, s1_rows), pl.ds(0, INTER_HALF)],
                                      s1r.at[slot, :, pl.ds(0, INTER_HALF)], rsem.at[slot, 2]),
                pltpu.make_async_copy(s1h.at[pl.ds(e * s1_rows, s1_rows), pl.ds(INTER_PAD, INTER_HALF)],
                                      s1r.at[slot, :, pl.ds(ring_half, INTER_HALF)], rsem.at[slot, 2]),
                pltpu.make_async_copy(s2h.at[pl.ds(e * s2_rows, s2_rows), :], s2r.at[slot], rsem.at[slot, 3]),
            )  # fmt: skip

        def clear_seen(e, c):
            seen[e] = jnp.int32(-1)
            return c

        jax.lax.fori_loop(0, N_LOCAL, clear_seen, 0)
        cnt[0] = jnp.int32(0)

        def pick(p, c):
            r, k = p // TOPK, p % TOPK
            e = ids_s[r, k]

            @pl.when((e >= 0) & (e < N_LOCAL))
            def _():
                @pl.when(seen[e] < 0)
                def _():
                    n = cnt[0]
                    seen[e] = n
                    lid[n] = e
                    cnt[0] = n + 1

                    def clear_row(r2, c2):
                        wmat[n * tp + r2] = jnp.float32(0)
                        return c2

                    jax.lax.fori_loop(0, tp, clear_row, 0)

                    @pl.when(n < depth)
                    def _():
                        for c3 in copies(n, n):
                            c3.start()

                jj = seen[e]
                wmat[jj * tp + r] = wmat[jj * tp + r] + wts_s[r, k]

            return c

        def scan_block(j, c):
            r0 = own[j] * rc
            nrow = jnp.clip(t - r0, 0, rc)
            jax.lax.fori_loop(r0 * TOPK, (r0 + nrow) * TOPK, pick, 0)
            blk_end[j] = cnt[0]
            return c

        jax.lax.fori_loop(0, WORLD, scan_block, 0)
        n_u = cnt[0]

        # Next-layer seam weights go into ring slots no expert uses any more (u32 views, see module doc).
        if with_seam:
            qa_u, mix_u = u32(R["qa_w"]), u32(R["mix"])
            qrows = qa_u.shape[0] // 2  # 640 u32 rows = 2560 fp8 rows per K half

            def seam_copies(s):
                if s < 2:
                    return [
                        pltpu.make_async_copy(qa_u.at[pl.ds(s * qrows, qrows), pl.ds(c * QA_CHUNK, QA_CHUNK)],
                                              w1r.at[s, pl.ds(0, qrows), pl.ds(c * QA_CHUNK, QA_CHUNK)],
                                              R["qsem"].at[s, c])
                        for c in range(N_QA)
                    ]  # fmt: skip
                mrows = mix_u.shape[0] // MIX_CHUNKS
                return [
                    pltpu.make_async_copy(mix_u.at[pl.ds(k * mrows, mrows), :],
                                          w1r.at[2, pl.ds(0, mrows), pl.ds(k * LANE, LANE)], R["msem"].at[k])
                    for k in range(MIX_CHUNKS)
                ]  # fmt: skip

            def issue_seam(slot):
                for s in range(SEAM_SLOTS):

                    @pl.when(slot == s)
                    def _():
                        for cp in seam_copies(s):
                            cp.start()

            for s in range(SEAM_SLOTS):

                @pl.when(n_u <= s)
                def _():
                    for cp in seam_copies(s):
                        cp.start()

        # ---- shared expert (TP8 slice), rounded to bf16 like the unfused partial ------------------------------
        sh_o = R["sh_o"]
        if mk_shared:
            for cp in c_w13:
                cp.wait()
            c_w2.wait()
            xf = xs[...].astype(jnp.float32)
            xsc = jnp.maximum(jnp.max(jnp.abs(xf), axis=1, keepdims=True) / FP8_MAX, 1e-12)
            xq = (xf / xsc).astype(jnp.float8_e4m3fn).astype(jnp.bfloat16)  # bf16(fp8) x fp8 is exact (F-0135)
            gu = jnp.dot(xq, R["w13v"][...], preferred_element_type=jnp.float32) * xsc * R["sh_s13"][...]
            gu = _bf16r(gu)
            gate = jnp.minimum(jax.nn.silu(gu[:, :SHARED_LOCAL]), SWIGLU_LIMIT)
            up = jnp.clip(gu[:, SHARED_LOCAL:], -SWIGLU_LIMIT, SWIGLU_LIMIT)
            hf = _bf16r(gate * up)
            hsc = jnp.maximum(jnp.max(jnp.abs(hf), axis=1, keepdims=True) / FP8_MAX, 1e-12)
            hq = (hf / hsc).astype(jnp.float8_e4m3fn).astype(jnp.bfloat16)
            so = jnp.dot(hq, R["w2v"][...], preferred_element_type=jnp.float32) * hsc * R["sh_s2"][...]
            sh_o[...] = _bf16r(so)
        else:
            sh_o[pl.ds(0, t), :] = R["sh_in"][...].astype(jnp.float32)
            if tp > t:
                sh_o[pl.ds(t, tp - t), :] = jnp.zeros((tp - t, HIDDEN), jnp.float32)
        acc = R["acc"]
        acc[...] = jnp.zeros((tp, HIDDEN), jnp.float32)
        if with_seam:
            # the y-independent half of the seam while the first expert slabs land
            _seam_prep(R, d, c_res=c_res)

        # ---- 4. block closes (y-block sends) ---------------------------------------------------------------------
        stA, rxA, stB, rxB = R["stA"], R["rxA"], R["stB"], R["rxB"]
        sA, rA, sB, rB = R["sA"], R["rA"], R["sB"], R["rB"]

        def pack(o, dst):
            """Owner o's rows of the rank partial bf16(bf16(routed) + shared) into dst [Rc*40, 128] f32."""
            for r in range(rc):
                rr = o * rc + r
                p = _bf16r(_bf16r(acc[pl.ds(rr, 1), :]) + sh_o[pl.ds(rr, 1), :])
                for c in range(CH):
                    dst[pl.ds(r * CH + c, 1), :] = p[:, c * LANE : (c + 1) * LANE]

        def send_a(j):
            return pltpu.make_async_remote_copy(stA.at[j], rxA.at[own[j] // 2], sA.at[j], rA.at[own[j] // 2],
                                                device_id=(mate,), device_id_type=mesh_id)  # fmt: skip

        def recv_a(slot):
            return pltpu.make_async_remote_copy(stA.at[0], rxA.at[slot], sA.at[0], rA.at[slot],
                                                device_id=(mate,), device_id_type=mesh_id)  # fmt: skip

        def send_b(j):
            o = own[j]
            return pltpu.make_async_remote_copy(stB.at[j - 4], rxB.at[chip], sB.at[j - 4], rB.at[chip],
                                                device_id=(o,), device_id_type=mesh_id)  # fmt: skip

        def close(nb):
            o = own[nb]

            @pl.when((nb < 4) & live(o))
            def _():
                pack(o, stA.at[nb])
                send_a(nb).start()

            @pl.when((nb >= 4) & live(o))
            def _():
                slot = o // 2
                recv_a(slot).wait_recv()
                jj = nb - 4
                pack(o, stB.at[jj])
                stB[jj] = stB[jj] + rxA[slot]
                send_b(nb).start()

            return nb + 1

        pl.semaphore_wait(barrier, WORLD - 1)  # every peer is resident before the first remote write
        # blocks no expert touches are final now (shared expert only)
        nb0 = jax.lax.while_loop(lambda nb: (nb < WORLD - 1) & (blk_end[nb] <= 0), close, jnp.int32(0))

        # ---- the expert loop (production body) -------------------------------------------------------------------
        act_q, act_scale = rowquant_fp8(xs[...])
        row_id = jax.lax.broadcasted_iota(jnp.int32, (tp, 1), 0)

        def body(i, nb):
            slot = jax.lax.rem(i, slots)
            for cp in copies(i, slot):
                cp.wait()

            def w1_block(b, n0, n1):
                return pltpu.bitcast(w1r[slot, pl.ds(b * (QB // PACK4), QB // PACK4), pl.ds(n0, n1 - n0)],
                                     FP4).astype(FP8)  # fmt: skip

            def w2_block(b, n0, n1, *, block_rows=None):
                active = QB if block_rows is None else block_rows
                return pltpu.bitcast(w2r[slot, pl.ds(b * (QB // PACK4), active // PACK4), pl.ds(n0, n1 - n0)],
                                     FP4).astype(FP8)  # fmt: skip

            acc2, mid_scale = expert_ffn_blockscale(
                act_q, act_scale, w1_block, w2_block, s1r[slot, pl.ds(0, nb1), :], s2r[slot, pl.ds(0, nb2), :],
                qb=QB, act_fn=ACT_FN, logical_intermediate_size=INTER_HALF,
            )  # fmt: skip

            @pl.when(i + depth < n_u)
            def _():
                for cp in copies(i + depth, jax.lax.rem(i + depth, slots)):
                    cp.start()

            if with_seam:  # no later expert lands in this slot: the next layer's seam weights may
                pl.when(i + slots >= n_u)(lambda: issue_seam(slot))

            col = jnp.zeros((tp, 1), jnp.float32)
            for r in range(tp):
                col = jnp.where(row_id == r, wmat[i * tp + r], col)
            acc[...] += jnp.where(col != 0, acc2 * mid_scale * col, 0.0)
            return jax.lax.while_loop(lambda nb: (nb < WORLD - 1) & (blk_end[nb] <= i + 1), close, nb)

        nb1_ = jax.lax.fori_loop(0, n_u, body, nb0)
        # Tail flush (F-0236): close every block no expert closed (n_u = 0, NaN routes, blocks without experts).
        jax.lax.while_loop(lambda nb: nb < WORLD - 1, close, nb1_)

        # ---- 5. own block: chip sum + 3 chip sums -> y block; all-gather (pair route) ------------------------------
        agb, cown, sC, rC, sF = R["agb"], R["cown"], R["sC"], R["rC"], R["sF"]
        others = [(chip + 1 + jj) % CHIPS for jj in range(3)]

        def send_c(dst, sem):
            return pltpu.make_async_remote_copy(agb.at[me], agb.at[me], sem, rC.at[me], device_id=(dst,),
                                                device_id_type=mesh_id)  # fmt: skip

        def recv_c(o):
            return pltpu.make_async_remote_copy(agb.at[o], agb.at[o], sF.at[0], rC.at[o], device_id=(mate,),
                                                device_id_type=mesh_id)  # fmt: skip

        def fwd(o, jj):
            return pltpu.make_async_remote_copy(agb.at[o], agb.at[o], sF.at[jj], rC.at[o], device_id=(mate,),
                                                device_id_type=mesh_id)  # fmt: skip

        @pl.when(live(me))
        def _():
            recv_a(chip).wait_recv()
            pack(me, cown)
            cown[...] = cown[...] + rxA[chip]
            for ch in range(CHIPS):

                @pl.when(ch != chip)
                def _():
                    pltpu.make_async_remote_copy(stB.at[0], rxB.at[ch], sB.at[0], rB.at[ch], device_id=(mate,),
                                                 device_id_type=mesh_id).wait_recv()  # fmt: skip

            total = jnp.zeros((blk, LANE), jnp.float32)
            for ch in range(CHIPS):  # fixed chip order: identical rounding on every owner
                total = total + jnp.where(chip == ch, cown[...], rxB[ch])
            agb[me] = total.astype(jnp.bfloat16)
            send_c(mate, sC.at[0]).start()
            for jj, ch in enumerate(others):
                send_c(2 * ch + core, sC.at[1 + jj]).start()

        # receive: same-core blocks of the other chips (forward each to the mate), the mate's, the forwarded ones
        for jj, ch in enumerate(others):
            o = 2 * ch + core

            @pl.when(live(o))
            def _():
                recv_c(o).wait_recv()
                fwd(o, jj).start()

        pl.when(live(mate))(lambda: recv_c(mate).wait_recv())
        for ch in others:
            o = 2 * ch + (1 - core)
            pl.when(live(o))(lambda o=o: recv_c(o).wait_recv())

        # ---- unpack the all-gathered y to the natural layout (rows >= t stay zero) ---------------------------------
        yst, ynat = R["yst"], R["ynat"]
        for o in range(WORLD):
            if o * rc < t:
                yst[pl.ds(o * blk, blk), :] = agb[o].astype(jnp.float32)
        if ts > t:
            ynat[pl.ds(t, ts - t), :] = jnp.zeros((ts - t, HIDDEN), jnp.float32)
        if mk_strided:
            for c in range(CH):
                ynat[pl.ds(0, t), pl.ds(c * LANE, LANE)] = yst[pl.ds(c, t, stride=CH), :]
        else:
            for r in range(t):
                for c in range(CH):
                    ynat[pl.ds(r, 1), pl.ds(c * LANE, LANE)] = yst[pl.ds(r * CH + c, 1), :]
        if out_y:
            R["y_out"][...] = ynat[pl.ds(0, t), :].astype(jnp.bfloat16)

        # ---- 7. the next layer's K-9 seam ------------------------------------------------------------------------
        if with_seam:
            _seam(R, d, rms_eps=rms_eps, hc_eps=hc_eps, sinkhorn=sinkhorn, norm_eps=norm_eps,
                  qa_eps=qa_eps, seam_copies=seam_copies, finish=_finish, quantize=_quantize)  # fmt: skip

        # ---- every send completes before exit ---------------------------------------------------------------------
        for j in range(4):
            pl.when(live(own[j]))(lambda j=j: send_a(j).wait_send())
        for j in range(4, 7):
            pl.when(live(own[j]))(lambda j=j: send_b(j).wait_send())

        @pl.when(live(me))
        def _():
            send_c(mate, sC.at[0]).wait_send()
            for jj, ch in enumerate(others):
                send_c(2 * ch + core, sC.at[1 + jj]).wait_send()

        for jj, ch in enumerate(others):
            o = 2 * ch + core
            pl.when(live(o))(lambda o=o, jj=jj: fwd(o, jj).wait_send())

    return kernel


def _seam_prep(R, d, *, c_res):
    """Before the expert loop: the incoming gates padded to ts rows, and rmix_j = sum_i comb[i, j] * residual_i in f32
    for every column (the seam's y-independent half; rows >= t zero)."""
    t, ts = d["t"], d["ts"]
    res_st, rmix = R["res_st"], R["rmix"]
    for name, n in (("post", MULT), ("comb", MULT * MULT), ("pre", MULT)):
        ref = R[{"post": "gpo", "comb": "gcb", "pre": "gpr"}[name]]
        ref[...] = jnp.zeros((ts, LANE), jnp.float32)
        ref[pl.ds(0, t), pl.ds(0, n)] = R[name][...]
    comb = _columns(R["gcb"], MULT * MULT, rows=t)
    comb_c = [[comb[i * MULT + j] for j in range(MULT)] for i in range(MULT)]
    c_res.wait()
    for j in range(MULT):
        if ts > t:
            rmix[j, pl.ds(t, ts - t), :] = jnp.zeros((ts - t, HIDDEN), jnp.float32)
    for ec in range(HIDDEN // NORM_COLS):
        cs = pl.ds(ec * NORM_COLS, NORM_COLS)
        rv = [res_st[:, pl.ds(i * HIDDEN + ec * NORM_COLS, NORM_COLS)].astype(jnp.float32) for i in range(MULT)]
        for j in range(MULT):
            acc = comb_c[0][j] * rv[0]
            for i in range(1, MULT):
                acc = acc + comb_c[i][j] * rv[i]
            rmix[j, pl.ds(0, t), cs] = acc


def _columns(ref, n, rows=None):
    """[rows, 1] coefficient columns 0..n-1 of a [ts, 128] gate ref, by a masked lane sum (no unaligned lane slices)."""
    g = ref[...] if rows is None else ref[pl.ds(0, rows), :]
    lane = jax.lax.broadcasted_iota(jnp.int32, g.shape, 1)
    return [jnp.sum(jnp.where(lane == j, g, 0.0), axis=1, keepdims=True) for j in range(n)]


def _seam(R, d, *, rms_eps, hc_eps, sinkhorn, norm_eps, qa_eps, seam_copies, finish, quantize):
    """shifted_post_pre_rms (logical rows, early prep) + _pre_gates + the qa_chain epilogue, on VMEM refs, after y."""
    t, ts = d["t"], d["ts"]
    res_st, res_n, valr, ynat, rmix = R["res_st"], R["res_n"], R["valr"], R["ynat"], R["rmix"]
    post_c, pre_c = _columns(R["gpo"], MULT), _columns(R["gpr"], MULT)

    # residual update + collapse, 256 columns at a time (the production seam's column loop)
    rsq = jnp.zeros((ts, LANE), jnp.float32)
    vsq = jnp.zeros((ts, LANE), jnp.float32)
    for ec in range(HIDDEN // NORM_COLS):
        cs = pl.ds(ec * NORM_COLS, NORM_COLS)
        yv = ynat[:, cs]
        news = []
        for j in range(MULT):
            nbf = (post_c[j] * yv + rmix[j, :, cs]).astype(jnp.bfloat16)
            res_n[:, pl.ds(j * HIDDEN + ec * NORM_COLS, NORM_COLS)] = nbf
            nf = nbf.astype(jnp.float32)
            for k in range(NORM_COLS // LANE):
                q = nf[:, k * LANE : (k + 1) * LANE]
                rsq = rsq + q * q
            news.append(nf)
        terms = [pre_c[j] * news[j] for j in range(MULT)]
        val = functools.reduce(jnp.add, terms).astype(jnp.bfloat16)
        valr[:, cs] = val
        vf = val.astype(jnp.float32)
        for k in range(NORM_COLS // LANE):
            q = vf[:, k * LANE : (k + 1) * LANE]
            vsq = vsq + q * q
    sq_res = jnp.sum(rsq, axis=1, keepdims=True)  # [ts, 1]
    sq_val = jnp.sum(vsq, axis=1, keepdims=True)
    # updated residual -> HBM (logical rows), overlapping the rest of the seam
    res_st[...] = res_n[pl.ds(0, t), :]
    c_out = pltpu.make_async_copy(res_st, R["res_out"], R["lsem"].at[4])
    c_out.start()
    # value RMSNorm (_rms_norm_inplace)
    inv = jax.lax.rsqrt(sq_val / HIDDEN + norm_eps)
    for ec in range(HIDDEN // NORM_COLS):
        cs = pl.ds(ec * NORM_COLS, NORM_COLS)
        part = valr[:, cs].astype(jnp.float32)
        valr[:, cs] = (part * inv * R["norm_w"][:, cs].astype(jnp.float32)).astype(jnp.bfloat16)

    # wqkv_a W8A8 (two K halves from ring slots 0/1) + q/kv RMSNorm + kv RoPE
    w1r = R["w1r"]
    x_q, x_scale = quantize(valr, jnp.float8_e4m3fn)
    half = HIDDEN // 2
    for s in range(2):
        for cp in seam_copies(s):
            cp.wait()
    for c in range(N_QA):
        cols = pl.ds(c * QA_CHUNK, QA_CHUNK)
        acc = None
        for s in range(2):
            w = pltpu.bitcast(w1r[s, pl.ds(0, half // 4), cols], jnp.float8_e4m3fn)
            part = jax.lax.dot_general(x_q[:, s * half : (s + 1) * half], w, (((1,), (0,)), ((), ())),
                                       preferred_element_type=jnp.float32)  # fmt: skip
            acc = part if acc is None else acc + part
        R["qy"][:, cols] = (acc * x_scale * R["qa_s"][:, cols]).astype(jnp.bfloat16)
    finish(R["qy"], R["q_norm"], R["kv_norm"], R["cos_sin"], R["q_out"], R["kv_out"], q_rank=Q_RANK, eps=qa_eps)

    # mix projection (3-part bf16 weight from ring slot 2) + gates (_pre_gates' gate kernel body)
    for cp in seam_copies(2):
        cp.wait()
    krows = WIDTH // MIX_CHUNKS  # 1280 bf16 rows per chunk
    proj = None
    for k in range(MIX_CHUNKS):
        w = pltpu.bitcast(w1r[2, pl.ds(0, krows // 2), pl.ds(k * LANE, LANE)], jnp.bfloat16)
        part = jnp.dot(res_n[:, pl.ds(k * krows, krows)], w, preferred_element_type=jnp.float32)
        proj = part if proj is None else proj + part
    pt = proj.T  # [128, ts]
    mix = pt[:MIXES] + pt[MIXES : 2 * MIXES] + pt[2 * MIXES : 3 * MIXES]
    R["mh"][...] = jnp.zeros((MIXES, LANE), jnp.float32)
    R["mh"][:, pl.ds(0, ts)] = mix
    R["sqh"][...] = jnp.zeros((1, LANE), jnp.float32)
    R["sqh"][:, pl.ds(0, ts)] = sq_res.T
    m = MULT
    mixed = R["mh"][...] * jax.lax.rsqrt(R["sqh"][...] / (m * HIDDEN) + rms_eps)
    scales = R["mscale"][...][:, None]
    bias = R["mbase"][...][:, None]
    pre_mix = jax.nn.sigmoid(mixed[:m, :] * scales[:1, :] + bias[:m, :]) + hc_eps
    post_mix = jax.nn.sigmoid(mixed[m : 2 * m, :] * scales[1:2, :] + bias[m : 2 * m, :]) * HC_POST_MULT
    comb_logits = (mixed[2 * m :, :] * scales[2:3, :] + bias[2 * m :, :]).reshape(m, m, LANE)
    comb_mix = jax.nn.softmax(comb_logits, axis=1) + hc_eps
    comb_mix = comb_mix / (jnp.sum(comb_mix, axis=0, keepdims=True) + hc_eps)
    for _ in range(sinkhorn - 1):
        comb_mix = comb_mix / (jnp.sum(comb_mix, axis=1, keepdims=True) + hc_eps)
        comb_mix = comb_mix / (jnp.sum(comb_mix, axis=0, keepdims=True) + hc_eps)
    R["pre_out"][...] = pre_mix
    R["post_out"][...] = post_mix
    R["comb_out"][...] = comb_mix
    c_out.wait()


@functools.cache
def build_call(rows: int, *, depth: int = 3, with_seam: bool = True, out_y: bool = False, mk_shared: bool = True,
               mk_strided: bool = True, vmem_limit_mib: int | None = None, rms_eps: float = 1e-6,
               hc_eps: float = 1e-6, sinkhorn: int = 20, norm_eps: float = 1e-6, qa_eps: float = 1e-6):  # fmt: skip
    """The per-device pallas_call: fn(rank [1] i32, *inputs in `_names` order) -> outputs in `_names` order."""
    if not rows_supported(rows):
        raise ValueError(f"rung 1b takes 1..{MAX_ROWS} rows (base-program regime), got {rows}")
    if depth < 1:
        raise ValueError(f"expert_loop_depth must be >= 1, got {depth}")
    d = dims(rows)
    t, ts = d["t"], d["ts"]
    ins, outs = _names(with_seam=with_seam, out_y=out_y, mk_shared=mk_shared)
    kernel = _make_kernel(d, depth=depth, with_seam=with_seam, out_y=out_y, mk_shared=mk_shared, mk_strided=mk_strided,
                          rms_eps=rms_eps, hc_eps=hc_eps, sinkhorn=sinkhorn, norm_eps=norm_eps, qa_eps=qa_eps)  # fmt: skip
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    out_shapes = {
        "y_out": ((t, HIDDEN), jnp.bfloat16),
        "res_out": ((t, WIDTH), jnp.bfloat16),
        "pre_out": ((MULT, LANE), jnp.float32),
        "post_out": ((MULT, LANE), jnp.float32),
        "comb_out": ((MULT, MULT, LANE), jnp.float32),
        "q_out": ((ts, Q_RANK), jnp.bfloat16),
        "kv_out": ((ts, KV_DIM), jnp.bfloat16),
    }
    budget = vmem_budget(rows, depth, with_seam, mk_shared)
    limit = budget["limit"] if vmem_limit_mib is None else int(vmem_limit_mib) << 20
    call = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(),
            in_specs=[hbm if n in _HBM_INPUTS else vmem for n in ins],
            out_specs=[hbm if n == "res_out" else vmem for n in outs],
            scratch_shapes=[s for _, s in _scratch(d, depth=depth, with_seam=with_seam, mk_shared=mk_shared)],
        ),
        out_shape=[jax.ShapeDtypeStruct(*out_shapes[n]) for n in outs],
        compiler_params=pltpu.CompilerParams(collective_id=COLLECTIVE_ID, vmem_limit_bytes=limit),
        name=f"dsv41_l2_moe_seam_mk_t{rows}_d{depth}{'' if with_seam else '_noseam'}",
    )
    return call, ins, outs


def moe_seam_fused(x, residual, post, comb, pre, w, nxt, shared, rank, *, cfg, eps, out_y=None):
    """One device's span. x [T, H] bf16 (K-10 output), residual/post/comb/pre the K-10 state; w this layer's router /
    shared weights; nxt the next layer's seam weights or None (last layer: returns y); shared: route_bias, expert tables,
    positions, rope table. Returns a dict: y (last layer, or out_y=True), and with a next layer residual, post, comb,
    pre, q_lora, kv in the unfused chain's shapes."""
    t = x.shape[0]
    with_seam = nxt is not None
    out_y = (not with_seam) if out_y is None else bool(out_y)
    mk_shared = bool(int(cfg.get("mk_shared", 1)))
    call, ins, outs = build_call(t, depth=int(cfg.get("expert_loop_depth", 3)), with_seam=with_seam,
                                 out_y=out_y, mk_shared=mk_shared,
                                 mk_strided=bool(int(cfg.get("mk_strided", 1))),
                                 vmem_limit_mib=cfg.get("mk_vmem_mib"), **eps)  # fmt: skip
    d = dims(t)
    args = dict(x=x, route_bias=shared["route_bias"], gate_bias=w["gate_bias"].reshape(1, EXPERTS),
                gate_w=w["gate_w"], w1=shared["w1"], w2=shared["w2"], s1=shared["s1"], s2=shared["s2"])  # fmt: skip
    if mk_shared:
        args.update(sh_w13=w["sh_w13"], sh_s13=w["sh_s13"].reshape(1, -1), sh_w2=w["sh_w2"],
                    sh_s2=w["sh_s2"].reshape(1, HIDDEN))  # fmt: skip
    else:
        args.update(sh_in=shared_expert_xla(x, w))
    if with_seam:
        from sglang_tpu.dsv4.rope import cos_sin_rows

        positions = jnp.pad(shared["positions"].astype(jnp.int32), (0, d["ts"] - t))
        args.update(residual=residual, post=post.reshape(t, MULT), comb=comb.reshape(t, MULT * MULT),
                    pre=pre.reshape(t, MULT), mix=nxt["attn_mix"], mscale=nxt["attn_scale"], mbase=nxt["attn_base"],
                    norm_w=nxt["attn_norm"].reshape(1, HIDDEN), qa_w=nxt["qa_w"], qa_s=nxt["qa_s"].reshape(1, QA_N),
                    q_norm=nxt["q_norm"].reshape(1, Q_RANK), kv_norm=nxt["kv_norm"].reshape(1, KV_DIM),
                    cos_sin=cos_sin_rows(shared["rope_table"], positions).astype(jnp.float32))  # fmt: skip
    res = dict(zip(outs, call(rank.reshape(1).astype(jnp.int32), *[args[n] for n in ins]), strict=True))
    out = {"y": res["y_out"]} if out_y else {}
    if with_seam:
        out.update(
            residual=res["res_out"],
            post=res["post_out"][:, :t].T,
            comb=res["comb_out"][:, :, :t].transpose(2, 0, 1),
            pre=res["pre_out"][:, :t].T,
            q_lora=res["q_out"][:t],
            kv=res["kv_out"][:t],
        )
    return out


def _fp8_linear(x, w, s):
    """spec._fp8_linear (fp8_linear.apply_tpu_fp8_linear, XLA path)."""
    t = x.shape[0]
    pad = -t % 16
    if pad:
        x = jnp.pad(x, ((0, pad), (0, 0)))
    xf = x.astype(jnp.float32)
    xs = jnp.maximum(jnp.max(jnp.abs(xf), axis=1, keepdims=True) / float(jnp.finfo(w.dtype).max), 1e-12)
    xq = (xf / xs).astype(w.dtype)
    out = jax.lax.dot_general(xq, w, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
    out = out * xs * s.reshape(1, -1).astype(jnp.float32)
    if pad:
        out = out[:t]
    return out.astype(x.dtype)


def shared_expert_xla(x, w):
    """The baseline's TP8 shared expert (mk_shared = 0 keeps it in XLA)."""
    gu = _fp8_linear(x, w["sh_w13"], w["sh_s13"]).astype(jnp.float32)
    gate = jnp.minimum(jax.nn.silu(gu[:, :SHARED_LOCAL]), SWIGLU_LIMIT)
    up = jnp.clip(gu[:, SHARED_LOCAL:], -SWIGLU_LIMIT, SWIGLU_LIMIT)
    return _fp8_linear((gate * up).astype(x.dtype), w["sh_w2"], w["sh_s2"])


# ===================================================================================== Perf Lab variant
def build(case, cfg, mesh):
    """spec.build with the MoE span + next K-9 fused (same inputs, same five outputs)."""
    import spec
    from jax.sharding import PartitionSpec as P

    m = spec._modules()
    d = spec._dims(case)
    t, n_layers, ratio = d["rows"], d["layers"], d["ratio"]
    if not rows_supported(t):
        raise ValueError(f"rung 1b: rows {t} > {MAX_ROWS}")
    n_shared, n_layer = len(spec._shared_table(d)), len(spec._layer_table(d))
    names = [name for name, *_ in spec._layer_table(d)]
    shared_names = [name for name, *_ in spec._shared_table(d)]
    bq = 6 if t <= 384 else 16
    eps = dict(rms_eps=spec.RMS_EPS, hc_eps=spec.HC_EPS, sinkhorn=spec.SINKHORN, norm_eps=spec.NORM_EPS,
               qa_eps=spec.QA_EPS)  # fmt: skip

    def all_reduce(x, rank):
        return m["twoshot"].twoshot_all_reduce(x, world_size=WORLD, rank=rank)

    def attention_and_seam(residual, post, comb, pre, q_lora, w, sh):
        q = spec._fp8_linear(q_lora, w["wq_b"], w["wq_b_s"]).reshape(t, spec.HEADS_LOCAL, spec.HEAD_DIM)
        q = m["rope"].rope(q, sh["positions"], sh["rope_table"])
        o = m["csa2"].csa2(
            q, sh["main_words"], sh["main_scales"], w["swa"], sh["starts"], sh["positions"], w["sink"],
            sh["inv_rope"], swa_metadata=sh["swa_meta"], main_lengths=sh["main_counts"], compress_ratio=ratio, bq=bq,
            packed_operands=True,
        )  # fmt: skip
        o = spec._fp8_linear(o.reshape(t, spec.HEADS_LOCAL * spec.HEAD_DIM), w["wo_a"], w["wo_a_s"])
        attn = all_reduce(spec._fp8_linear(o, w["wo_b"], w["wo_b_s"]), sh["rank"])
        residual, post, comb, x, pre = m["mhc"]._shifted_jax(
            attn, residual, post, comb, w["ffn_mix"], w["ffn_scale"], w["ffn_base"], pre, w["ffn_norm"],
            spec.RMS_EPS, spec.HC_EPS, spec.SINKHORN, spec.NORM_EPS,
        )  # fmt: skip
        return residual, post.reshape(t, MULT), comb, x, pre

    def body(*args):
        y, residual, post, comb, pre = args[:5]
        sh = dict(zip(shared_names, args[:n_shared], strict=True))
        layers = [
            dict(zip(names, args[n_shared + i * n_layer : n_shared + (i + 1) * n_layer], strict=True))
            for i in range(n_layers)
        ]
        w0 = layers[0]
        # layer 0's K-9 consumes the case input y: unfused, as the baseline
        residual, post, comb, _, pre, q_lora, _kv = m["qa"]._boundary_qa_rope(
            y, residual, post, comb, w0["attn_mix"], w0["attn_scale"], w0["attn_base"], pre, w0["attn_norm"],
            w0["qa_w"], w0["qa_s"], w0["q_norm"], w0["kv_norm"], sh["positions"], sh["rope_table"],
            spec.RMS_EPS, spec.HC_EPS, spec.SINKHORN, spec.NORM_EPS, spec.Q_RANK, spec.QA_EPS,
        )  # fmt: skip
        post = post.reshape(t, MULT)
        for i, w in enumerate(layers):
            residual, post, comb, x, pre = attention_and_seam(residual, post, comb, pre, q_lora, w, sh)
            nxt = layers[i + 1] if i + 1 < n_layers else None
            out = moe_seam_fused(x, residual, post, comb, pre, w, nxt, sh, sh["rank"], cfg=cfg, eps=eps)
            if nxt is None:
                y = out["y"]
            else:
                residual, post, comb, pre, q_lora = (out[k] for k in ("residual", "post", "comb", "pre", "q_lora"))
        return y, residual, post, comb, pre

    return jax.shard_map(body, mesh=mesh, in_specs=tuple(spec.in_specs(case)), out_specs=(P(),) * 5, check_vma=False)
