"""Scatter a step's new nope rows into serving's latent pools.

A separate local kernel: XLA copies every operand that a kernel with remote DMA aliases,
so the megakernel emits its rows as outputs and this one writes them; the pools are
aliased outputs (donated by serving). Raw index rows and pooled records are sub-tile
slices of their pools, which a DMA cannot address; `runner` scatters those with XLA,
as serving's kpool step does. The KDA checkpoints are written by the megakernel itself,
in place: it holds all of VMEM, so XLA can stage none of its operands there (a small
kernel's operand may be handed over as a VMEM copy, which would drop in-place writes).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .decode import AXIS


def row_write_call(spec, cfg, tp):
    """`f(meta, pos, tab, nkv, *nope) -> nope`, tab [n_req, 1, pages_per_seq] in HBM. Row
    r = b*Q + qi is token pos[b]+qi of request b. A split latent cache takes a row only on
    the rank holding its offset (this chip's mesh position), at its row in that rank's
    share of the page."""
    B, Q = cfg.n_req, cfg.n_query
    ps, pps = cfg.page_size, cfg.pages_per_seq
    n_dsa = len(spec.dsa_layers)
    MS = cfg.mla_shards
    sub = ps // MS  # tokens of every page this rank's nope pool holds

    def kernel(meta_ref, pos_ref, tab_ref, nkv, *rest):
        nope, sems = rest[n_dsa : 2 * n_dsa], rest[2 * n_dsa]
        tab_sm, tsem = rest[2 * n_dsa + 1], rest[2 * n_dsa + 2]
        n_live = meta_ref[0]
        # In the kernel, as decode's `me`: an XLA partition-id is refused by SPMD export.
        role = jax.lax.axis_index(AXIS) if MS > 1 else 0
        issued = []
        for b in range(B):
            live = b < n_live
            p = pos_ref[b]
            # This request's page table into SMEM (the previous request's reads are done).
            cp_tab = pltpu.make_async_copy(tab_ref.at[b], tab_sm, tsem)
            cp_tab.start()
            cp_tab.wait()
            for qi in range(Q):
                r = b * Q + qi
                tok = p + qi
                page = tab_sm[0, jnp.minimum(tok // ps, pps - 1)]
                off = tok % ps
                mine = live
                if MS > 1:
                    mine = live & (off // sub == role)
                    off = off % sub
                for d in range(n_dsa):
                    cp = pltpu.make_async_copy(
                        nkv.at[d, r], nope[d].at[page, off], sems.at[d]
                    )
                    pl.when(mine)(cp.start)
                    issued.append((mine, cp))
        for live, cp in issued:
            pl.when(live)(cp.wait)

    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    anyspace = pl.BlockSpec(memory_space=pl.ANY)
    n_in = 4

    def call(meta, pos, tab, nkv, *nope):
        assert len(nope) == n_dsa, (len(nope), n_dsa)
        return pl.pallas_call(
            kernel,
            out_shape=tuple(jax.ShapeDtypeStruct(c.shape, c.dtype) for c in nope),
            in_specs=[smem, smem, anyspace] + [anyspace] * (1 + n_dsa),
            out_specs=(anyspace,) * n_dsa,
            scratch_shapes=[
                pltpu.SemaphoreType.DMA((n_dsa,)),
                pltpu.SMEM((1, pps), tab.dtype),
                pltpu.SemaphoreType.DMA,
            ],
            input_output_aliases={n_in + i: i for i in range(n_dsa)},
            name=f"glm_flash_mk_write_r{cfg.rows}",
        )(meta, pos, tab, nkv, *nope)

    return call
