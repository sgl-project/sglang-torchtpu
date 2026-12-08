"""Scatter a step's new nope rows and KDA conv checkpoints into serving's pools in place.

A separate local kernel: XLA copies every operand that a kernel with remote DMA
aliases, so the megakernel emits its rows as outputs and this one writes them.
Raw index rows and pooled records are sub-tile slices of their pools, which a DMA
cannot address, and the KDA temporal checkpoints are too big for an HBM->HBM DMA
(~33 GB/s on v7x); `runner` scatters those with XLA, as serving's kpool step does.
The conv checkpoints (36 KB per row) go here: an XLA scatter on the [slots, K-1, 1,
dim] pool squeezes the unit dim and relayouts the whole pool three times per layer.
Staging conv through double-buffered VMEM avoids the slow HBM->HBM DMA path (~33 GB/s)
and uses the full HBM<->VMEM DMA bandwidth (~1.6 TB/s).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .decode import AXIS


def row_write_call(spec, cfg):
    """`f(meta, pos, tab, ckrow, nkv, conv, *nope, *conv_pools) -> (*nope, *conv_pools)`.
    Row r = b*Q + qi is token pos[b]+qi of request b; its conv checkpoint goes to
    pool row ckrow[r]. A split latent cache takes a row only on the rank holding its
    offset (this chip's mesh position), at its row in that rank's share of the page."""
    B, Q, R = cfg.n_req, cfg.n_query, cfg.rows
    ps, pps = cfg.page_size, cfg.pages_per_seq
    n_dsa, n_kda = len(spec.dsa_layers), len(spec.kda_layers)
    MS = cfg.mla_shards
    sub = ps // MS  # tokens of every page this rank's nope pool holds

    def kernel(meta_ref, pos_ref, tab_ref, ckrow_ref, nkv, conv, *rest):
        nope = rest[n_dsa + n_kda : 2 * n_dsa + n_kda]
        cpool = rest[2 * n_dsa + n_kda : 2 * (n_dsa + n_kda)]
        sems = rest[2 * (n_dsa + n_kda)]
        csem_in = rest[2 * (n_dsa + n_kda) + 1]
        csem_out = rest[2 * (n_dsa + n_kda) + 2]
        cbuf = rest[2 * (n_dsa + n_kda) + 3]
        tab_sm = rest[2 * (n_dsa + n_kda) + 4]
        tsem = rest[2 * (n_dsa + n_kda) + 5]
        n_live = meta_ref[0]
        # In the kernel, as decode's `me`: an XLA partition-id is refused by SPMD export.
        role = jax.lax.axis_index(AXIS) if MS > 1 else 0
        nope_issued = []
        for b in range(B):
            live = b < n_live
            p = pos_ref[b]
            cp_tab = pltpu.make_async_copy(tab_ref.at[b], tab_sm, tsem)
            cp_tab.start()
            cp_tab.wait()
            for qi in range(Q):
                r = b * Q + qi
                tok = p + qi
                page = tab_sm[jnp.minimum(tok // ps, pps - 1)]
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
                    nope_issued.append((mine, cp))

        # Stage conv checkpoints through double-buffered VMEM (HBM->VMEM->HBM) to
        # bypass the ~33 GB/s HBM->HBM DMA path on v7x.
        if n_kda > 0:
            ckrows = [ckrow_ref[r] for r in range(R)]
            lives = [b < n_live for b in range(B)]
            cin = [None, None]
            issued_out = [[], []]

            cin[0] = pltpu.make_async_copy(conv.at[0], cbuf.at[0], csem_in.at[0])
            cin[0].start()
            for k in range(n_kda):
                s = k % 2
                cin[s].wait()
                if k + 1 < n_kda:
                    ns = (k + 1) % 2
                    for live, cp in issued_out[ns]:
                        pl.when(live)(cp.wait)
                    issued_out[ns] = []
                    cin[ns] = pltpu.make_async_copy(
                        conv.at[k + 1], cbuf.at[ns], csem_in.at[ns]
                    )
                    cin[ns].start()
                out_s = []
                for b in range(B):
                    live = lives[b]
                    for qi in range(Q):
                        r = b * Q + qi
                        cp = pltpu.make_async_copy(
                            cbuf.at[s, r], cpool[k].at[ckrows[r]], csem_out.at[s]
                        )
                        pl.when(live)(cp.start)
                        out_s.append((live, cp))
                issued_out[s] = out_s
            for s in (0, 1):
                for live, cp in issued_out[s]:
                    pl.when(live)(cp.wait)

        for live, cp in nope_issued:
            pl.when(live)(cp.wait)

    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    anyspace = pl.BlockSpec(memory_space=pl.ANY)
    n_in = 6

    def call(meta, pos, tab, ckrow, nkv, conv, *pools):
        assert len(pools) == n_dsa + n_kda, (len(pools), n_dsa, n_kda)
        return pl.pallas_call(
            kernel,
            out_shape=tuple(jax.ShapeDtypeStruct(c.shape, c.dtype) for c in pools),
            in_specs=[smem, smem, anyspace, smem] + [anyspace] * (2 + len(pools)),
            out_specs=(anyspace,) * len(pools),
            scratch_shapes=[
                pltpu.SemaphoreType.DMA((n_dsa,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.VMEM((2,) + conv.shape[1:], conv.dtype),
                pltpu.SMEM((pps,), tab.dtype),
                pltpu.SemaphoreType.DMA,
            ],
            input_output_aliases={n_in + i: i for i in range(len(pools))},
            name=f"glm_flash_mk_write_r{R}",
        )(meta, pos, tab, ckrow, nkv, conv, *pools)

    return call
