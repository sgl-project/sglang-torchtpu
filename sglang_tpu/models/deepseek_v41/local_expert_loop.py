# SPDX-License-Identifier: Apache-2.0
"""The TP8 layout's decode MoE partial as one expert loop: a single pallas_call
with an SMEM-deduplicated expert list and a VMEM weight ring.

One rank's routed partial ``sum_k w_k * expert_k(x)`` over its local experts in
one pallas_call, for decode-sized row counts:

- the routed picks are deduplicated in SMEM into the distinct local experts, in
  first-pick order; the first ``depth`` experts' weight copies start as they are
  found;
- a ``depth``-slot VMEM ring streams each distinct expert's logical weight
  bytes only;
- every row goes through each expert's FFN (the push kernel's FFN body:
  per-row FP8 activations, block-512 FP4 weights, clamped SwiGLU), and the f32
  partial accumulates ``part * w[:, e]`` (zero for rows that did not pick e).

No dispatch tables, sort, exchange or combine: at decode the cost is the weight
stream (one copy per distinct expert) plus a few microseconds.

Operands are the push op's K512 forms (fused_ep_op conversions): w1 float4
``[E, H, 2 * IP]`` (gate | up, each padded to IP), w2 float4 ``[E, IP, H]``,
and their row-padded flat f32 scale tables. ``stacked``: the tables hold
several layers' experts (local_expert_moe.stack_layers) and a ``base`` [1] i32
operand names this layer's first expert row; local expert e streams from row
base + e, so the layer is read in place, never sliced out.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.moe.pallas.fused_moe_v2.host import FP4, FP8, PACK4, fp4_scale_rows
from sglang_tpu.moe.pallas.fused_moe_v2.kernel import (
    FP4_OUTPUT_CHUNK,
    expert_ffn_blockscale,
    rowquant_fp8,
)
from sglang_tpu.pallas_hbm_pin import with_hbm_pins

QB = 512
_HBM = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
_VMEM = pl.BlockSpec(memory_space=pltpu.MemorySpace.VMEM)


def _align(n, m):
    return -(-n // m) * m


@functools.cache
def build_expert_loop(
    *,
    rows: int,
    topk: int,
    n_local: int,
    hidden: int,
    padded_inter: int,
    logical_inter: int,
    act_fn: str,
    depth: int = 3,
    stacked: bool = False,
):
    """``fn(x [rows, hidden], local_ids [rows, topk] i32 (-1 elsewhere),
    weights [rows, topk] f32, w1, w2, w1_scale, w2_scale[, base]) -> [rows,
    hidden]`` in x's dtype (``base`` only when ``stacked``). ``depth`` 3 keeps
    two copies in flight while an expert computes."""
    if hidden % QB or padded_inter % QB or not 0 < logical_inter <= padded_inter:
        raise ValueError(
            f"expert loop needs hidden / padded_inter multiples of {QB} and "
            f"0 < logical <= padded; got {hidden}, {padded_inter}, {logical_inter}"
        )
    # The ring keeps the up half at a chunk-aligned column past the logical gate
    # half, so the FFN body's half-relative chunk trim sees halves of `ring_half`.
    ring_half = _align(logical_inter, FP4_OUTPUT_CHUNK)
    k_rows = hidden // PACK4  # u32 rows of a w1 slab (K packed 8 per word)
    if logical_inter % 128:
        raise ValueError(
            f"expert loop needs a 128-aligned logical size; got {logical_inter}"
        )
    w2_rows = logical_inter // PACK4  # the down matmul reads the logical K rows only
    s1_rows = fp4_scale_rows(hidden, QB, padded=True)
    s2_rows = fp4_scale_rows(padded_inter, QB, padded=True)
    # Down blocks: the logical K rows only (block-512 scales; the last one partial).
    nb1, nb2 = hidden // QB, -(-logical_inter // QB)

    def kernel(ids_sm, w_sm, *refs):
        base_sm = refs[0] if stacked else None
        (
            x_vm, w1_hbm, w2_hbm, s1_hbm, s2_hbm,
            out_vm, w1r, w2r, s1r, s2r, sems, seen, lid, wmat, cnt,
        ) = refs[int(stacked) :]  # fmt: skip
        w1u, w2u = w1_hbm.bitcast(jnp.uint32), w2_hbm.bitcast(jnp.uint32)

        def copies(j, slot):
            # The table row of local expert lid[j]: this layer's block of a stack.
            e = lid[j] if base_sm is None else lid[j] + base_sm[0]
            return (
                pltpu.make_async_copy(
                    w1u.at[e, :, pl.ds(0, logical_inter)],
                    w1r.at[slot, :, pl.ds(0, logical_inter)],
                    sems.at[slot, 0],
                ),
                pltpu.make_async_copy(
                    w1u.at[e, :, pl.ds(padded_inter, logical_inter)],
                    w1r.at[slot, :, pl.ds(ring_half, logical_inter)],
                    sems.at[slot, 0],
                ),
                pltpu.make_async_copy(
                    w2u.at[e, pl.ds(0, w2_rows), :], w2r.at[slot], sems.at[slot, 1]
                ),
                pltpu.make_async_copy(
                    s1_hbm.at[pl.ds(e * s1_rows, s1_rows), pl.ds(0, logical_inter)],
                    s1r.at[slot, :, pl.ds(0, logical_inter)],
                    sems.at[slot, 2],
                ),
                pltpu.make_async_copy(
                    s1_hbm.at[
                        pl.ds(e * s1_rows, s1_rows), pl.ds(padded_inter, logical_inter)
                    ],
                    s1r.at[slot, :, pl.ds(ring_half, logical_inter)],
                    sems.at[slot, 2],
                ),
                pltpu.make_async_copy(
                    s2_hbm.at[pl.ds(e * s2_rows, s2_rows), :],
                    s2r.at[slot],
                    sems.at[slot, 3],
                ),
            )

        # Dedup in first-pick order; start the first `depth` experts' copies on
        # discovery so they overlap the rest of the scan.
        def clear_seen(e, c):
            seen[e] = jnp.int32(-1)
            return c

        jax.lax.fori_loop(0, n_local, clear_seen, 0)
        cnt[0] = jnp.int32(0)

        def pick(p, c):
            t, k = p // topk, p % topk
            e = ids_sm[t, k]

            @pl.when((e >= 0) & (e < n_local))
            def _():
                @pl.when(seen[e] < 0)
                def _():
                    n = cnt[0]
                    seen[e] = n
                    lid[n] = e
                    cnt[0] = n + 1

                    def clear_row(r, c2):
                        wmat[n * rows + r] = jnp.float32(0)
                        return c2

                    jax.lax.fori_loop(0, rows, clear_row, 0)

                    @pl.when(n < depth)
                    def _():
                        for c3 in copies(n, n):
                            c3.start()

                j = seen[e]
                wmat[j * rows + t] = wmat[j * rows + t] + w_sm[t, k]

            return c

        # Rolled scalar loops: the trace stays O(1) in rows (no unrolled stores).
        jax.lax.fori_loop(0, rows * topk, pick, 0)

        n = cnt[0]
        act_q, act_scale = rowquant_fp8(x_vm[...].astype(jnp.bfloat16))
        out_vm[...] = jnp.zeros(out_vm.shape, jnp.float32)
        row_id = jax.lax.broadcasted_iota(jnp.int32, (rows, 1), 0)

        def body(j, carry):
            slot = jax.lax.rem(j, depth)
            for c in copies(j, slot):
                c.wait()

            def w1_block(b, n0, n1):
                return pltpu.bitcast(
                    w1r[
                        slot, pl.ds(b * (QB // PACK4), QB // PACK4), pl.ds(n0, n1 - n0)
                    ],
                    FP4,
                ).astype(FP8)

            def w2_block(b, n0, n1, *, block_rows=None):
                active = QB if block_rows is None else block_rows
                return pltpu.bitcast(
                    w2r[
                        slot,
                        pl.ds(b * (QB // PACK4), active // PACK4),
                        pl.ds(n0, n1 - n0),
                    ],
                    FP4,
                ).astype(FP8)

            acc2, mid_scale = expert_ffn_blockscale(
                act_q,
                act_scale,
                w1_block,
                w2_block,
                s1r[slot, pl.ds(0, nb1), :],
                s2r[slot, pl.ds(0, nb2), :],
                qb=QB,
                act_fn=act_fn,
                logical_intermediate_size=logical_inter,
            )

            @pl.when(j + depth < n)
            def _():
                for c in copies(j + depth, slot):
                    c.start()

            col = jnp.zeros((rows, 1), jnp.float32)
            for r in range(rows):
                col = jnp.where(row_id == r, wmat[j * rows + r], col)
            # A row that did not pick this expert adds an exact zero, even if the
            # expert's (unused) result for it is not finite.
            out_vm[...] += jnp.where(col != 0, acc2 * mid_scale * col, 0.0)
            return carry

        jax.lax.fori_loop(0, n, body, 0)

    vmem_bytes = depth * (
        k_rows * 2 * ring_half * 4
        + w2_rows * hidden * 4
        + s1_rows * 2 * ring_half * 4
        + s2_rows * hidden * 4
    )

    def fn(x, local_ids, weights, w1, w2, w1_scale, w2_scale, base=None):
        if (base is not None) != stacked:
            raise ValueError(f"expert loop stacked={stacked} takes base exactly then")
        prefetch = (local_ids.astype(jnp.int32), weights.astype(jnp.float32))
        if stacked:
            prefetch += (base.reshape(1).astype(jnp.int32),)
        call = pl.pallas_call(
            kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=len(prefetch),
                in_specs=[_VMEM, _HBM, _HBM, _HBM, _HBM],
                out_specs=_VMEM,
                grid=(),
                scratch_shapes=[
                    pltpu.VMEM((depth, k_rows, 2 * ring_half), jnp.uint32),
                    pltpu.VMEM((depth, w2_rows, hidden), jnp.uint32),
                    pltpu.VMEM((depth, s1_rows, 2 * ring_half), jnp.float32),
                    pltpu.VMEM((depth, s2_rows, hidden), jnp.float32),
                    pltpu.SemaphoreType.DMA((depth, 4)),
                    pltpu.SMEM((n_local,), jnp.int32),
                    pltpu.SMEM((n_local,), jnp.int32),
                    pltpu.SMEM((n_local * rows,), jnp.float32),
                    pltpu.SMEM((1,), jnp.int32),
                ],
            ),
            out_shape=jax.ShapeDtypeStruct((rows, hidden), jnp.float32),
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=min(vmem_bytes + (24 << 20), 100 << 20)
            ),
            name=f"dsv41_local_expert_loop_t{rows}_g{n_local}_i{logical_inter}_d{depth}"
            + ("_stk" if stacked else ""),
        )
        if stacked:
            # The kernel DMAs the stacked tables as HBM: unpinned, XLA may prefetch
            # one into VMEM (BoundsCheck on dma.hbm_to_vmem, Perf Lab A-417). Only
            # the _stk build (inside the verify megakernel's segments) is pinned:
            # the unstacked one runs on every layer outside them (Perf Lab A-573).
            call = with_hbm_pins(call, range(-4, 0))
        out = call(*prefetch, x, w1, w2, w1_scale, w2_scale)
        return out.astype(x.dtype)

    return fn
