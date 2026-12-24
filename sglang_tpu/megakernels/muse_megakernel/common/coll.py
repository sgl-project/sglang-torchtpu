# SPDX-License-Identifier: Apache-2.0
"""In-kernel remote-DMA collectives of the Muse megakernels.

At tp 8 ranks 2c and 2c + 1 are the two cores of chip c, and the 4 chips form a 2x2 grid
(chip ^ 1 / ^ 2 one ICI hop away, chip ^ 3 two). Three routes, one per message regime:

  direct  every rank sends to every other rank: 1 step, ~8 blocks of ICI link traffic per
          rank (diagonal sends cross 2 links). Latency-bound (small) steps.
  pair    the same core of the 3 other chips, then the partner core over die-to-die: 2 steps,
          half the ICI bytes. Coll.all_gather_start waits for every chip before relaying;
          Coll.all_gather_blocks_* and pair_all_gather_start relay each block on arrival.
  grid    two 1-hop cross-chip phases with relay, then the partner (GridColl): 3 steps, the
          fewest link bytes (3 blocks), no 2-hop routes; its reduce-scatter sums the pair
          first. Bandwidth-bound (prefill) steps, pipelined over row tiles (run_pipeline).

Coll serves direct and pair (decode), GridColl grid (prefill).
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.megakernels.muse_megakernel.common.consts import LANE
from sglang_tpu.megakernels.muse_megakernel.common.packing import (
    _pack_bf16x2,
    _unpack_bf16x2,
)
from sglang_tpu.megakernels.muse_megakernel.common.plan import PAIR_WO_SEQ

_FP8_MAX = 448.0


def pair_wo_col(me, ni: int):
    """Target column-block rank for step ``ni`` of ``PAIR_WO_SEQ`` on 2x2x1 TP8.

    Chip order: diagonal (``chip ^ 3``) at ``s=0``, 1-hop X/Y with opposite link
    parity per core at ``s=1..2``, own chip last at ``s=3``.
    """
    s, is_partner = PAIR_WO_SEQ[ni]
    tcore = (1 - (me % 2)) if is_partner else (me % 2)
    if s == 0:
        dm = 3
    elif s == 3:
        dm = 0
    elif s == 1:
        dm = jnp.where(tcore == 0, 2, 1)
    else:
        dm = jnp.where(tcore == 0, 1, 2)
    tc = jnp.bitwise_xor(me // 2, dm)
    return 2 * tc + tcore


class Topo:
    """Rank arithmetic of tp 8 as 4 chips x 2 cores."""

    def __init__(self, me):
        self.me = me
        self.core, self.chip, self.partner = me % 2, me // 2, jnp.bitwise_xor(me, 1)

    @staticmethod
    def rank(chip, core):
        return chip * 2 + core

    def far(self, d):
        """This core's rank on chip ^ d (d in 1, 2, 3)."""
        return 2 * jnp.bitwise_xor(self.chip, d) + self.core

    def far_all(self) -> list:
        return [self.far(d) for d in (1, 2, 3)]


# ----------------------------------------------------------------------------- direct / pair
class Coll:
    """One-hop collectives over the mesh axis as remote DMAs into peers' VMEM pads.

    Every collective kind has its own pad and its own send/receive semaphores: a
    peer
    one round ahead then cannot satisfy this round's receive wait with its next
    round's
    bytes. A kind's pad is reused only after at least one other rendezvous round,
    so a
    single buffer per kind suffices. ``slot`` is the sender's position in the
    gathered
    result (its TP rank for column-parallel outputs, its mesh index otherwise).
    """

    def __init__(
        self,
        tp,
        me,
        axis,
        pads,
        ssems,
        rsems,
        order="ring",
        pair_ag=0,
        pair_ssems=None,
        pair_rsems=None,
        can_pair_fold=False,
        pair_fold_g1=False,
        pair_ag_relay=False,
        pair_per_src_rsems=None,
        defer_o_rs_send=False,
        pair_o_rs=False,
        row_limits=None,
    ):
        self.tp, self.me, self.axis = tp, me, axis
        self.pads, self.ssems, self.rsems = pads, ssems, rsems
        self.kinds = {k: i for i, k in enumerate(pads)}
        self.order = order if tp & (tp - 1) == 0 else "ring"
        self.pair_ag = pair_ag if (tp == 8 and pair_ssems is not None) else 0
        self.pair_ssems = pair_ssems
        self.pair_rsems = pair_rsems
        self.can_pair_fold = bool(self.pair_ag and can_pair_fold)
        self.pair_fold_g1 = bool(self.can_pair_fold and pair_fold_g1)
        self.pair_ag_relay = bool(self.pair_ag and pair_ag_relay)
        self.pair_per_src_rsems = pair_per_src_rsems or {}
        self.defer_o_rs_send = bool(defer_o_rs_send)
        self.pair_o_rs = bool(
            pair_o_rs and tp == 8 and pair_ssems is not None and pair_rsems is not None
        )
        self.row_limits = dict(row_limits or {})
        self.topo = Topo(me)

    def _slot_ref(self, kind, pad, slot):
        """Return ``pad.at[slot]`` trimmed to ``row_limits[kind]`` rows when active."""
        r_lim = self.row_limits.get(kind)
        if r_lim is None or r_lim >= pad.shape[1]:
            return pad.at[slot]
        return pad.at[slot, pl.ds(0, r_lim)]

    def _src_ref(self, kind, ref):
        """Return 2D ``[R, W]`` ``ref`` trimmed to ``row_limits[kind]`` rows when active."""
        r_lim = self.row_limits.get(kind)
        if r_lim is None or r_lim >= ref.shape[0]:
            return ref
        return ref.at[pl.ds(0, r_lim)]

    def _peer(self, d):
        if self.order == "xor":
            return jnp.bitwise_xor(self.me, d)
        return jax.lax.rem(self.me + d, self.tp)

    def _diag_first_peers(self):
        """Peer list in farthest-hop-first order with opposite X/Y link parity per core.

        On 2x2x1 TP=8 (order == "xor"): sends 2-hop diagonal peers (chip ^ 3) first,
        alternates 1-hop X and Y peers with core-0 X-first / core-1 Y-first so both
        ICI axes stay busy simultaneously, and ends with the intra-chip D2D partner.
        """
        if self.tp == 8 and self.order == "xor":
            is_c1 = jnp.bitwise_and(self.me, 1) != 0
            m_a0 = jnp.where(is_c1, 2, 4)
            m_b0 = jnp.where(is_c1, 4, 2)
            m_a1 = jnp.where(is_c1, 3, 5)
            m_b1 = jnp.where(is_c1, 5, 3)
            return [
                jnp.bitwise_xor(self.me, d) for d in (6, 7, m_a0, m_b0, m_a1, m_b1, 1)
            ]
        return [self._peer(d) for d in range(1, self.tp)]

    def _pair_far_order(self):
        """Cross-chip XOR masks (diagonal first, then X/Y with opposite core parity)."""
        is_c1 = jnp.bitwise_and(self.me, 1) != 0
        d1 = jnp.where(is_c1, 1, 2)
        d2 = jnp.where(is_c1, 2, 1)
        return (3, d1, d2)

    def _copy(self, kind, src, dst, peer):
        i = self.kinds[kind]
        return pltpu.make_async_remote_copy(
            src_ref=src,
            dst_ref=dst,
            send_sem=self.ssems.at[i],
            recv_sem=self.rsems.at[i],
            device_id=(peer,),
        )

    def all_gather(
        self,
        kind,
        src_ref,
        slot,
        live=None,
        *,
        src_in_pad=False,
        defer_send=False,
    ):
        """``src_ref`` from every device into ``pad[slot_of_sender]``; returns the pad ref.

        ``src_ref is None`` means the caller already wrote directly into ``pad[slot]``.
        ``live(m)``: whether device m's part is needed at all; parts of dead devices
        are neither sent nor waited for, and their pad slots hold stale data.
        ``src_in_pad``: caller already wrote local data into ``pad[own_slot]``; skips
        the local VMEM copy and sends directly from the pad.
        ``defer_send``: returns ``(pad, wait_send)`` so the caller can drain send
        semaphores later, right before ``src_ref`` / ``pad`` is next overwritten.
        """
        relay, wait_recv, wait_send = self.all_gather_staged_start(
            kind,
            src_ref,
            slot,
            live=live,
            src_in_pad=bool(src_in_pad or src_ref is None),
        )
        relay()
        pad = wait_recv()
        if defer_send:
            return pad, wait_send
        wait_send()
        return pad

    def gather_few(self, kind, src_ref, slot):
        """``src_ref [F, W]`` from every device into ``pad[slot_of_sender]`` of the pad ``[tp, F, W]``."""
        pad = self.pads[kind]
        cps = [
            self._copy(kind, src_ref, pad.at[slot], peer)
            for peer in self._diag_first_peers()
        ]
        for c in cps:
            c.start()
        pad[slot] = src_ref[...]
        for c in cps:
            c.wait_recv()
        for c in cps:
            c.wait_send()
        return pad

    def all_gather_staged_start(
        self, kind, src_ref, slot, live=None, *, src_in_pad=False
    ):
        """Issue ``all_gather`` split into ``(relay, wait_recv, wait_send)``.

        ``src_ref is None`` is equivalent to ``src_in_pad=True``.
        In pair mode, calling ``relay()`` once cross-chip copies have landed (e.g. mid-
        routing) launches the three intra-chip D2D relays early so they overlap with
        subsequent compute; ``wait_recv()`` waits only for incoming bytes and returns
        the pad; ``wait_send()`` drains outgoing send semaphores before buffer reuse.
        """
        pad = self.pads[kind]
        in_pad = bool(src_in_pad or src_ref is None)
        if self.pair_ag >= 1:
            ik = self.kinds[kind]
            partner = self.topo.partner
            dst_me = self._slot_ref(kind, pad, self.me)
            src = dst_me if in_pad else self._src_ref(kind, src_ref)
            me_live = live(self.me) if live is not None else None
            if not in_pad:
                r_lim = self.row_limits.get(kind)
                if r_lim is not None and r_lim < pad.shape[1]:
                    r_sl = pl.ds(0, r_lim)
                    if me_live is not None:
                        pl.when(me_live)(
                            lambda: pad.__setitem__((self.me, r_sl), src_ref[r_sl])
                        )
                    else:
                        pad[self.me, r_sl] = src_ref[r_sl]
                elif me_live is not None:
                    pl.when(me_live)(lambda: pad.__setitem__(self.me, src_ref[...]))
                else:
                    pad[self.me] = src_ref[...]
            if self.pair_ag_relay:
                psem = self.pair_per_src_rsems.get(kind)
                if psem is not None:
                    # Immediate own-slot partner forward + per-source far-chip relay on
                    # arrival: launch 2-hop diagonal first on the wire, then wait/relay
                    # the two 1-hop chips first while the 2-hop diagonal finishes flying.
                    dummy_ref = self._slot_ref(kind, pad, 0)
                    own_pair_cp = pltpu.make_async_remote_copy(
                        src_ref=src,
                        dst_ref=dst_me,
                        send_sem=self.pair_ssems.at[ik],
                        recv_sem=psem.at[self.me],
                        device_id=(partner,),
                    )
                    far = [self.topo.far(d) for d in self._pair_far_order()]
                    # Send order is (diag, 1-hop-a, 1-hop-b); arrival/relay order puts
                    # the two 1-hop peers before the 2-hop diagonal.
                    far_recv = (far[1], far[2], far[0])
                    cross_cps = [
                        pltpu.make_async_remote_copy(
                            src_ref=src,
                            dst_ref=dst_me,
                            send_sem=self.ssems.at[ik],
                            recv_sem=psem.at[self.me],
                            device_id=(rk,),
                        )
                        for rk in far
                    ]
                    if me_live is not None:

                        @pl.when(me_live)
                        def _start_own_and_cross():
                            own_pair_cp.start()
                            for cp in cross_cps:
                                cp.start()

                    else:
                        own_pair_cp.start()
                        for cp in cross_cps:
                            cp.start()
                    relay_cps = [
                        (
                            rk,
                            pltpu.make_async_remote_copy(
                                src_ref=self._slot_ref(kind, pad, rk),
                                dst_ref=self._slot_ref(kind, pad, rk),
                                send_sem=self.pair_ssems.at[ik],
                                recv_sem=psem.at[rk],
                                device_id=(partner,),
                            ),
                        )
                        for rk in far_recv
                    ]

                    def relay_per_src():
                        for rk, rcp in relay_cps:

                            def _one_relay(rk=rk, rcp=rcp):
                                pltpu.make_async_copy(
                                    dummy_ref, dummy_ref, psem.at[rk]
                                ).wait()
                                rcp.start()

                            if live is not None:
                                pl.when(live(rk))(_one_relay)
                            else:
                                _one_relay()

                        def _wait_partner():
                            pltpu.make_async_copy(
                                dummy_ref, dummy_ref, psem.at[partner]
                            ).wait()

                        if live is not None:
                            pl.when(live(partner))(_wait_partner)
                        else:
                            _wait_partner()

                    def wait_recv_per_src():
                        for rk in far_recv:
                            rk_p = jnp.bitwise_xor(rk, 1)

                            def _wait_relayed(rk_p=rk_p):
                                pltpu.make_async_copy(
                                    dummy_ref,
                                    dummy_ref,
                                    psem.at[rk_p],
                                ).wait()

                            if live is not None:
                                pl.when(live(rk_p))(_wait_relayed)
                            else:
                                _wait_relayed()
                        return pad

                    def wait_send_per_src():
                        def _drain_own_and_cross():
                            own_pair_cp.wait_send()
                            for cp in cross_cps:
                                cp.wait_send()

                        if me_live is not None:
                            pl.when(me_live)(_drain_own_and_cross)
                        else:
                            _drain_own_and_cross()
                        for rk, rcp in relay_cps:
                            if live is not None:
                                pl.when(live(rk))(rcp.wait_send)
                            else:
                                rcp.wait_send()

                    return relay_per_src, wait_recv_per_src, wait_send_per_src

            # Start own-slot partner D2D forward immediately: it depends on
            # nothing from remote chips and overlaps with the cross-chip copies.
            own_pair_cp = pltpu.make_async_remote_copy(
                src_ref=src,
                dst_ref=dst_me,
                send_sem=self.pair_ssems.at[ik],
                recv_sem=self.pair_rsems.at[ik],
                device_id=(partner,),
            )
            far_ord = [self.topo.far(d) for d in self._pair_far_order()]
            cross_cps = [self._copy(kind, src, dst_me, rk) for rk in far_ord]
            if me_live is not None:

                @pl.when(me_live)
                def _start_own_and_cross():
                    own_pair_cp.start()
                    for cp in cross_cps:
                        cp.start()

            else:
                own_pair_cp.start()
                for cp in cross_cps:
                    cp.start()
            far_d = [self.topo.far(d) for d in (1, 2, 3)]
            far_pair_cps = [
                pltpu.make_async_remote_copy(
                    src_ref=self._slot_ref(kind, pad, rk),
                    dst_ref=self._slot_ref(kind, pad, rk),
                    send_sem=self.pair_ssems.at[ik],
                    recv_sem=self.pair_rsems.at[ik],
                    device_id=(partner,),
                )
                for rk in far_d
            ]

            def relay():
                if live is not None:
                    for rk, cp in zip(far_ord, cross_cps):
                        pl.when(live(rk))(cp.wait_recv)
                    for rk, cp in zip(far_d, far_pair_cps):
                        pl.when(live(rk))(cp.start)
                    pl.when(live(partner))(own_pair_cp.wait_recv)
                else:
                    for cp in cross_cps:
                        cp.wait_recv()
                    for cp in far_pair_cps:
                        cp.start()
                    # own_pair_cp was issued at start() over intra-chip D2D; draining its
                    # recv here guarantees partner's slot is ready alongside our 4 same-core
                    # slots during any split consumer overlap before wait_recv().
                    own_pair_cp.wait_recv()

            def wait_recv():
                if live is not None:
                    for rk, cp in zip(far_d, far_pair_cps):
                        pl.when(live(jnp.bitwise_xor(rk, 1)))(cp.wait_recv)
                else:
                    for cp in far_pair_cps:
                        cp.wait_recv()
                return pad

            def wait_send():
                def _drain_own_and_cross():
                    for cp in cross_cps:
                        cp.wait_send()
                    own_pair_cp.wait_send()

                if me_live is not None:
                    pl.when(me_live)(_drain_own_and_cross)
                    for rk, cp in zip(far_d, far_pair_cps):
                        pl.when(live(rk))(cp.wait_send)
                else:
                    _drain_own_and_cross()
                    for cp in far_pair_cps:
                        cp.wait_send()

            return relay, wait_recv, wait_send

        dst_slot = self._slot_ref(kind, pad, slot)
        src = dst_slot if in_pad else self._src_ref(kind, src_ref)
        peers = self._diag_first_peers()
        if live is not None:
            cps = [(p, self._copy(kind, src, dst_slot, p)) for p in peers]

            def local():
                if not in_pad:
                    r_lim = self.row_limits.get(kind)
                    if r_lim is not None and r_lim < pad.shape[1]:
                        r_sl = pl.ds(0, r_lim)
                        pad[slot, r_sl] = src_ref[r_sl]
                    else:
                        pad[slot] = src_ref[...]

            @pl.when(live(self.me))
            def _():
                for _, c in cps:
                    c.start()
                local()

            if not in_pad:
                pl.when(jnp.logical_not(live(self.me)))(local)

            def relay():
                return None

            def wait_recv():
                for p, c in cps:

                    @pl.when(live(p))
                    def _(c=c):
                        c.wait_recv()

                return pad

            def wait_send():
                @pl.when(live(self.me))
                def _():
                    for _, c in cps:
                        c.wait_send()

            return relay, wait_recv, wait_send

        cps = [self._copy(kind, src, dst_slot, peer) for peer in peers]
        for c in cps:
            c.start()
        if not in_pad:
            r_lim = self.row_limits.get(kind)
            if r_lim is not None and r_lim < pad.shape[1]:
                r_sl = pl.ds(0, r_lim)
                pad[slot, r_sl] = src_ref[r_sl]
            else:
                pad[slot] = src_ref[...]

        def relay():
            return None

        def wait_recv():
            for c in cps:
                c.wait_recv()
            return pad

        def wait_send():
            for c in cps:
                c.wait_send()

        return relay, wait_recv, wait_send

    def all_gather_start(self, kind, src_ref, slot, live=None, *, src_in_pad=False):
        """Issue ``all_gather``; returns the function that waits for it and returns the pad."""
        relay, wait_recv, wait_send = self.all_gather_staged_start(
            kind,
            src_ref,
            slot,
            live=live,
            src_in_pad=bool(src_in_pad or src_ref is None),
        )

        def wait():
            relay()
            pad = wait_recv()
            wait_send()
            return pad

        return wait

    def _block_copy_to(self, kind, src_ref, dst_slot, rsems, peer):
        return pltpu.make_async_remote_copy(
            src_ref=self._src_ref(kind, src_ref),
            dst_ref=self._slot_ref(kind, self.pads[kind], dst_slot),
            send_sem=self.ssems.at[self.kinds[kind]],
            recv_sem=rsems.at[dst_slot],
            device_id=(peer,),
        )

    def all_gather_blocks_start(self, kind, src_ref, slot, rsems, *, src_in_pad=False):
        """all_gather whose sends signal the receiver's rsems[slot], so a receiver can wait

        for one sender's block (all_gather_blocks_wait).
        """
        pad = self.pads[kind]
        if self.can_pair_fold:
            ik = self.kinds[kind]
            partner = self.topo.partner
            dst_me = self._slot_ref(kind, pad, self.me)
            src = dst_me if src_in_pad else self._src_ref(kind, src_ref)
            if not src_in_pad:
                r_lim = self.row_limits.get(kind)
                if r_lim is not None and r_lim < pad.shape[1]:
                    r_sl = pl.ds(0, r_lim)
                    pad[self.me, r_sl] = src_ref[r_sl]
                else:
                    pad[self.me] = src_ref[...]
            pltpu.make_async_remote_copy(
                src_ref=src,
                dst_ref=dst_me,
                send_sem=self.pair_ssems.at[ik],
                recv_sem=rsems.at[self.me],
                device_id=(partner,),
            ).start()
            for d in (1, 2, 3):
                peer = self.topo.far(d)
                self._block_copy_to(kind, src, self.me, rsems, peer).start()
            return

        src = (
            self._slot_ref(kind, pad, slot)
            if src_in_pad
            else self._src_ref(kind, src_ref)
        )
        for d in range(1, self.tp):
            self._block_copy_to(kind, src, slot, rsems, self._peer(d)).start()
        if not src_in_pad:
            r_lim = self.row_limits.get(kind)
            if r_lim is not None and r_lim < pad.shape[1]:
                r_sl = pl.ds(0, r_lim)
                pad[slot, r_sl] = src_ref[r_sl]
            else:
                pad[slot] = src_ref[...]

    def all_gather_blocks_wait(self, kind, src_ref, slot, rsems, *, src_in_pad=False):
        """(wait_block(k), finish()) of an all_gather_blocks_start: the first waits

        for pad slot k (own slot: no-op), the second for this device's sends.
        """
        pad = self.pads[kind]
        if self.can_pair_fold:
            ik = self.kinds[kind]
            core, chip, partner = self.topo.core, self.topo.chip, self.topo.partner
            dst_me = self._slot_ref(kind, pad, self.me)
            src = dst_me if src_in_pad else self._src_ref(kind, src_ref)

            if self.pair_fold_g1:
                step = [0]

                def wait_block_pair(k):
                    s = step[0]
                    step[0] = s + 1
                    if s == 0:
                        return
                    slot_k = self._slot_ref(kind, pad, k)
                    if 2 <= s <= 4:
                        # Same-core remote chip far(1..3): wait cross-chip ICI and
                        # immediately relay to partner; partner consumes it 3 full
                        # K-blocks later (s=5..7), hiding D2D latency completely.
                        self._block_copy_to(kind, src, k, rsems, self.me).wait_recv()
                        pltpu.make_async_remote_copy(
                            src_ref=slot_k,
                            dst_ref=slot_k,
                            send_sem=self.pair_ssems.at[ik],
                            recv_sem=rsems.at[k],
                            device_id=(partner,),
                        ).start()
                        return
                    # s == 1 (partner from start) or s in (5, 6, 7) (relayed far(1..3)^1).
                    pltpu.make_async_remote_copy(
                        src_ref=slot_k,
                        dst_ref=slot_k,
                        send_sem=self.pair_ssems.at[ik],
                        recv_sem=rsems.at[k],
                        device_id=(self.me,),
                    ).wait_recv()

            else:

                def wait_block_pair(k):
                    pg = k // 2
                    is_self = (k % 2) == core
                    slot_k = self._slot_ref(kind, pad, k)

                    @pl.when((pg != chip) & is_self)
                    def _():
                        # Receive this core's half from the same-core peer on chip pg
                        # and immediately relay it to the intra-chip partner so both
                        # relays fly while both cores compute their own half k_self.
                        self._block_copy_to(kind, src, k, rsems, self.me).wait_recv()
                        pltpu.make_async_remote_copy(
                            src_ref=slot_k,
                            dst_ref=slot_k,
                            send_sem=self.pair_ssems.at[ik],
                            recv_sem=rsems.at[k],
                            device_id=(partner,),
                        ).start()

                    # Own chip's own slot (pg == chip and is_self) is already local;
                    # every partner slot (~is_self) arrives over die-to-die from partner.
                    @pl.when(~is_self)
                    def _():
                        pltpu.make_async_remote_copy(
                            src_ref=slot_k,
                            dst_ref=slot_k,
                            send_sem=self.pair_ssems.at[ik],
                            recv_sem=rsems.at[k],
                            device_id=(self.me,),
                        ).wait_recv()

            def finish_pair():
                # Drain the own-slot partner forward and the three intra-chip
                # relays (all started on pair_ssems[ik]) plus the three cross-chip
                # sends before src or pad can be overwritten.
                pltpu.make_async_remote_copy(
                    src_ref=src,
                    dst_ref=dst_me,
                    send_sem=self.pair_ssems.at[ik],
                    recv_sem=rsems.at[self.me],
                    device_id=(partner,),
                ).wait_send()
                for d in (1, 2, 3):
                    k_self = self.topo.far(d)
                    slot_self = self._slot_ref(kind, pad, k_self)
                    pltpu.make_async_remote_copy(
                        src_ref=slot_self,
                        dst_ref=slot_self,
                        send_sem=self.pair_ssems.at[ik],
                        recv_sem=rsems.at[k_self],
                        device_id=(partner,),
                    ).wait_send()
                for d in (1, 2, 3):
                    peer = self.topo.far(d)
                    self._block_copy_to(kind, src, self.me, rsems, peer).wait_send()

            return wait_block_pair, finish_pair

        src = (
            self._slot_ref(kind, pad, slot)
            if src_in_pad
            else self._src_ref(kind, src_ref)
        )

        def wait_block(k):
            pl.when(k != slot)(
                self._block_copy_to(kind, src, k, rsems, self.me).wait_recv
            )

        def finish():
            for d in range(1, self.tp):
                self._block_copy_to(kind, src, slot, rsems, self._peer(d)).wait_send()

        return wait_block, finish

    def block_copy(self, kind, send_ref, owner, rows_per, src_blk=None):
        """Rows ``[blk*rows_per, ...)`` of ``send_ref`` into ``owner``'s pad slot ``me``."""
        blk = owner if src_blk is None else src_blk
        return self._copy(
            kind,
            send_ref.at[pl.ds(pl.multiple_of(blk * rows_per, rows_per), rows_per)],
            self.pads[kind].at[self.me],
            owner,
        )

    def reduce_scatter_rows(
        self,
        kind,
        send_ref,
        rows_per,
        n_live,
        started=False,
        blk_of_rank=None,
        *,
        defer_send=False,
    ):
        """bf16-packed ``send_ref [tp*rows_per, ...]``: device m receives everyone's rows

        ``[blk_of_rank(m)*rows_per, ...)``; returns the pad ``[tp, rows_per, ...]`` (own slot
        filled locally). Devices whose rows are all past ``n_live`` neither receive nor get
        sent to. ``started``: every live owner's ``block_copy`` was already started; only
        wait.
        ``defer_send``: returns ``(pad, wait_send)`` without blocking on ``wait_send``
        before returning the received pad.
        """
        pad = self.pads[kind]
        bof = (lambda m: m) if blk_of_rank is None else blk_of_rank
        my_blk = bof(self.me)
        my_live = my_blk * rows_per < n_live

        def local():
            @pl.when(my_live)
            def _():
                pad[self.me] = send_ref[
                    pl.ds(pl.multiple_of(my_blk * rows_per, rows_per), rows_per)
                ]

        cps = []
        for peer in self._diag_first_peers():
            p_blk = bof(peer)
            cps.append(
                (
                    p_blk,
                    self.block_copy(kind, send_ref, peer, rows_per, src_blk=p_blk),
                )
            )
        if not started:
            for p_blk, cp in cps:
                pl.when(p_blk * rows_per < n_live)(cp.start)
        local()

        @pl.when(my_live)
        def _():
            for _, cp in cps:
                cp.wait_recv()

        def wait_send():
            for p_blk, cp in cps:
                pl.when(p_blk * rows_per < n_live)(cp.wait_send)

        if defer_send:
            return pad, wait_send
        wait_send()
        return pad

    def _cols_copy(self, kind, src_ref, width, m):
        c0 = m * width if isinstance(m, int) else pl.multiple_of(m * width, LANE)
        return self._copy(
            kind, src_ref.at[:, pl.ds(c0, width)], self.pads[kind].at[self.me], m
        )

    def reduce_scatter_cols(self, kind, src_ref, width):
        """``src_ref [R, tp*width]`` f32: device m receives everyone's columns ``[m*width, ...)``."""
        if self.pair_o_rs and kind == "o_rs":
            send, finish = self.reduce_scatter_cols_streamed(kind, src_ref, width)
            for ni in range(len(PAIR_WO_SEQ)):
                send(pair_wo_col(self.me, ni))
            return finish()
        pad = self.pads[kind]

        def local():
            pad[self.me] = src_ref[
                :, pl.ds(pl.multiple_of(self.me * width, LANE), width)
            ]

        cps = [
            self._cols_copy(kind, src_ref, width, peer)
            for peer in self._diag_first_peers()
        ]
        for c in cps:
            c.start()
        local()
        for c in cps:
            c.wait_recv()
        for c in cps:
            c.wait_send()
        return pad

    def wait_o_rs_send(self, src_ref, width):
        """Drain deferred ``o_rs`` send semaphores before ``src_ref`` is next overwritten."""
        if self.pair_o_rs:
            ik = self.kinds["o_rs"]
            pad = self.pads["o_rs"]
            partner = self.topo.partner
            # Drain all 4 partner D2D sends (s=0..3 on pair_ssems[8+s]) plus
            # the 3 cross-chip pair-sum sends (s=0..2).
            for s in range(4):
                pltpu.make_async_remote_copy(
                    src_ref=pad.at[s],
                    dst_ref=pad.at[s],
                    send_sem=self.pair_ssems.at[8 + s],
                    recv_sem=self.pair_rsems.at[8 + s],
                    device_id=(partner,),
                ).wait_send()
            for s in range(3):
                pltpu.make_async_remote_copy(
                    src_ref=pad.at[4 + s],
                    dst_ref=pad.at[4 + s],
                    send_sem=self.ssems.at[ik],
                    recv_sem=self.rsems.at[ik],
                    device_id=(self.me,),
                ).wait_send()
            return
        for d in range(1, self.tp):
            self._cols_copy("o_rs", src_ref, width, self._peer(d)).wait_send()

    def reduce_scatter_cols_streamed(self, kind, src_ref, width):
        """``reduce_scatter_cols`` issued one column block at a time: ``send(m)`` once

        ``src_ref[:, m*width:...]`` is written; ``finish()`` waits and returns the
        pad.
        """
        pad = self.pads[kind]
        if self.pair_o_rs and kind == "o_rs":
            # Pipelined 2-stage chip-pair reduce-scatter in PAIR_WO_SEQ order.
            ik = self.kinds[kind]
            partner = self.topo.partner
            step = [0]

            def pair_cp(src_slice, s):
                return pltpu.make_async_remote_copy(
                    src_ref=src_slice,
                    dst_ref=pad.at[s],
                    send_sem=self.pair_ssems.at[8 + s],
                    recv_sem=self.pair_rsems.at[8 + s],
                    device_id=(partner,),
                )

            def send_pair(m):
                ni = step[0]
                step[0] += 1
                s, is_partner = PAIR_WO_SEQ[ni]
                c0 = (
                    m * width if isinstance(m, int) else pl.multiple_of(m * width, LANE)
                )
                col_ref = src_ref.at[:, pl.ds(c0, width)]
                if is_partner:
                    pair_cp(col_ref, s).start()
                    return
                if s == 3:
                    # Own-chip pair sum is overlapped in finish() with cross-chip s=2.
                    return
                pair_cp(pad.at[s], s).wait_recv()
                pair_sum = _unpack_bf16x2(col_ref[...]) + _unpack_bf16x2(pad[s])
                col_ref[...] = _pack_bf16x2(pair_sum)
                pltpu.make_async_remote_copy(
                    src_ref=col_ref,
                    dst_ref=pad.at[4 + s],
                    send_sem=self.ssems.at[ik],
                    recv_sem=self.rsems.at[ik],
                    device_id=(m,),
                ).start()

            def finish_pair():
                assert step[0] == 8
                pair_cp(pad.at[3], 3).wait_recv()
                own_c0 = pl.multiple_of(self.me * width, LANE)
                own_sum = _unpack_bf16x2(
                    src_ref[:, pl.ds(own_c0, width)]
                ) + _unpack_bf16x2(pad[3])
                pad[7] = _pack_bf16x2(own_sum)
                for s in range(3):
                    pltpu.make_async_remote_copy(
                        src_ref=pad.at[4 + s],
                        dst_ref=pad.at[4 + s],
                        send_sem=self.ssems.at[ik],
                        recv_sem=self.rsems.at[ik],
                        device_id=(self.me,),
                    ).wait_recv()
                if not (self.defer_o_rs_send and kind == "o_rs"):
                    self.wait_o_rs_send(src_ref, width)
                return pad

            return send_pair, finish_pair

        def send(m):
            cp = self._cols_copy(kind, src_ref, width, m)
            pl.when(self.me != m)(cp.start)

            @pl.when(self.me == m)
            def _():
                c0 = (
                    m * width if isinstance(m, int) else pl.multiple_of(m * width, LANE)
                )
                pad[self.me] = src_ref[:, pl.ds(c0, width)]

        def finish():
            # every block is the same size: these descriptors count the same bytes
            cps = [
                self._cols_copy(kind, src_ref, width, self._peer(d))
                for d in range(1, self.tp)
            ]
            for cp in cps:
                cp.wait_recv()
            if not (self.defer_o_rs_send and kind == "o_rs"):
                for cp in cps:
                    cp.wait_send()
            return pad

        return send, finish


# ----------------------------------------------------------------------------- counted all-gathers
def _count_wait(tmpl, n: int) -> None:
    for _ in range(n):
        tmpl.wait()


def direct_all_gather_start(buf, me, tp: int, ssem, rsem):
    """direct: buf[me] into every rank's buf[me], counted on one (send, receive) semaphore
    pair; returns the wait."""
    for d in range(1, tp):
        pltpu.make_async_remote_copy(
            src_ref=buf.at[me],
            dst_ref=buf.at[me],
            send_sem=ssem,
            recv_sem=rsem,
            device_id=((me + d) % tp,),
        ).start()

    def wait():
        _count_wait(pltpu.make_async_copy(buf.at[0], buf.at[0], rsem), tp - 1)
        _count_wait(pltpu.make_async_copy(buf.at[0], buf.at[0], ssem), tp - 1)

    return wait


def pair_all_gather_start(buf, me, ssem, psem):
    """pair (tp 8): own block to the partner and to the same core of the 3 other chips; the
    wait relays each other chip's block to the partner on arrival. psem[k] counts block k."""
    topo = Topo(me)

    def send(k, peer):
        pltpu.make_async_remote_copy(
            src_ref=buf.at[k],
            dst_ref=buf.at[k],
            send_sem=ssem,
            recv_sem=psem.at[k],
            device_id=(peer,),
        ).start()

    def arrived(k):
        pltpu.make_async_copy(buf.at[0], buf.at[0], psem.at[k]).wait()

    far = topo.far_all()
    send(me, topo.partner)
    for k in far:
        send(me, k)

    def wait():
        for k in far:
            arrived(k)
            send(k, topo.partner)
        arrived(topo.partner)
        for k in far:
            arrived(jnp.bitwise_xor(k, 1))
        _count_wait(pltpu.make_async_copy(buf.at[0], buf.at[0], ssem), 7)

    return wait


# ----------------------------------------------------------------------------- grid
def ag_kinds(kind: str) -> tuple:
    """Semaphore kinds of one grid all-gather: the two cross-chip phases, then the pair share."""
    return (kind + "_x", kind + "_y", kind + "_pair")


RS_KINDS = ("rs_pair", "rs_x", "rs_y")


class GridColl:
    """grid reduce-scatter / all-gather of [rows, tp * W] tiles (tp 8).

    Column block r belongs to rank r. sems[kind] holds a (send, receive) semaphore array with
    one entry per pad slot. Core parity 0 goes along x then y, parity 1 along y then x, so both
    links carry traffic in both phases.
    """

    def __init__(self, tp: int, me, sems: dict):
        if tp != 8:
            raise ValueError(f"GridColl routes over a 2x2 chip grid (tp 8), got {tp}")
        self.tp, self.me, self.sems = tp, me, sems
        self.nchip = tp // 2
        self.topo = Topo(me)
        self.core, self.chip, self.partner = (
            self.topo.core,
            self.topo.chip,
            self.topo.partner,
        )
        self.rank = Topo.rank

    def peers(self) -> list:
        """The partner core and the same core of every other chip."""
        return [self.partner] + [
            self.rank(jax.lax.rem(self.chip + d, self.nchip), self.core)
            for d in range(1, self.nchip)
        ]

    def barrier(self) -> None:
        sem = pltpu.get_barrier_semaphore()
        peers = self.peers()
        for p in peers:
            pl.semaphore_signal(
                sem, device_id=(p,), device_id_type=pl.DeviceIdType.MESH
            )
        pl.semaphore_wait(sem, len(peers))

    def _cp(self, kind, slot, src, dst, peer):
        ss, rs = self.sems[kind]
        return pltpu.make_async_remote_copy(
            src_ref=src,
            dst_ref=dst,
            send_sem=ss.at[slot],
            recv_sem=rs.at[slot],
            device_id=(peer,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    @staticmethod
    def _cols(ref, r, w):
        return ref.at[:, pl.ds(pl.multiple_of(r * w, w), w)]

    # ------------------------------------------------------------------ reduce-scatter
    def rs_pair(self, slot, src, pad, w):
        """src [rows, tp * W]: the partner core's blocks go to the partner's pad[slot, chip]."""
        other = 1 - self.core
        return [
            self._cp(
                "rs_pair",
                slot,
                self._cols(src, self.rank(c, other), w),
                pad.at[slot, c],
                self.partner,
            )
            for c in range(self.nchip)
        ]

    def rs_pair_sum(self, slot, src, pad, w, c):
        """This core's block of chip c's ranks, summed over the pair (f32)."""
        mine = self._cols(src, self.rank(c, self.core), w)[...].astype(jnp.float32)
        return mine + pad[slot, c].astype(jnp.float32)

    # Chips form a 2x2 grid: chip ^ 2 / chip ^ 1 / chip ^ 3 is the x / y / diagonal neighbour
    # (make_mesh orders chips by coords; any numbering is correct, only slower).
    def masks(self):
        """(first, second) neighbour masks of this core's parity."""
        m1 = jnp.where(self.core == 0, 2, 1).astype(jnp.int32)
        return m1, 3 - m1

    def _nbr(self, m):
        return self.rank(jnp.bitwise_xor(self.chip, m), self.core)

    def rs2_first(self, slot, pair_sums, pad):
        """Phase 1: the first neighbour's block and the diagonal chip's (which it relays) to
        its pad[slot, 0] / pad[slot, 1]."""
        m1, _ = self.masks()
        nb = self._nbr(m1)
        return [
            self._cp(
                "rs_x",
                slot,
                pair_sums.at[jnp.bitwise_xor(self.chip, m)],
                pad.at[slot, i],
                nb,
            )
            for i, m in enumerate((m1, 3))
        ]

    def rs2_second(self, slot, pad):
        """Phase 2: the second neighbour's block plus the relayed partial (pad[slot, 3]) to
        its pad[slot, 2]."""
        _, m2 = self.masks()
        return [self._cp("rs_y", slot, pad.at[slot, 3], pad.at[slot, 2], self._nbr(m2))]

    # ------------------------------------------------------------------ all-gather
    def ag2_first(self, kind, slot, pad):
        """Phase 1: this rank's block to the first neighbour."""
        m1, _ = self.masks()
        own = pad.at[slot, self.me]
        return [self._cp(kind + "_x", slot, own, own, self._nbr(m1))]

    def ag2_second(self, kind, slot, pad):
        """Phase 2: this rank's block and the first neighbour's to the second neighbour."""
        m1, m2 = self.masks()
        nb = self._nbr(m2)
        return [
            self._cp(kind + "_y", slot, pad.at[slot, r], pad.at[slot, r], nb)
            for r in (self.me, self._nbr(m1))
        ]

    def ag_pair(self, kind, slot, pad):
        """This core's gathered blocks (one per chip) to the partner."""
        return [
            self._cp(
                kind + "_pair",
                slot,
                pad.at[slot, self.rank(c, self.core)],
                pad.at[slot, self.rank(c, self.core)],
                self.partner,
            )
            for c in range(self.nchip)
        ]

    def ag_start(self, kinds_pads, slot) -> None:
        # scale pads (listed last) go first
        for kind, pad in reversed(kinds_pads):
            for cp in self.ag2_first(kind, slot, pad):
                cp.start()

    def ag_relay(self, kinds_pads, slot) -> None:
        """Phase 1 landed: own and relayed blocks go along the second dimension."""
        for kind, pad in kinds_pads:
            wait_all(self.ag2_first(kind, slot, pad))
            for cp in self.ag2_second(kind, slot, pad):
                cp.start()

    def ag_to_partner(self, kinds_pads, slot) -> None:
        """Phase 2 landed: share this core's parity blocks on-chip."""
        for kind, pad in kinds_pads:
            wait_all(self.ag2_second(kind, slot, pad))
            for cp in self.ag_pair(kind, slot, pad):
                cp.start()

    def ag_wait(self, kinds_pads, slot) -> None:
        for kind, pad in kinds_pads:
            wait_all(self.ag_pair(kind, slot, pad))


def wait_all(cps) -> None:
    for cp in cps:
        cp.wait_recv()
    for cp in cps:
        cp.wait_send()


def to_fp8(x):
    """f32 block -> (e4m3 block, [8, 128] f32 holding its one scale)."""
    sc = jnp.maximum(jnp.max(jnp.abs(x)), 1e-30) / _FP8_MAX
    return (x / sc).astype(jnp.float8_e4m3fn), jnp.full((8, 128), sc, jnp.float32)


def gathered(pad, sc_pad, slot, n: int):
    """The n gathered blocks of pad[slot] side by side, dequantized when sc_pad is given."""
    if sc_pad is None:
        return jnp.concatenate([pad[slot, r] for r in range(n)], axis=1)
    return jnp.concatenate(
        [
            pad[slot, r].astype(jnp.float32) * sc_pad[slot, r][0:1, 0:1]
            for r in range(n)
        ],
        axis=1,
    )


def run_pipeline(stages: tuple, nt: int, gap: int = 0) -> None:
    """Software pipeline over nt row tiles: iteration i runs stage k on tile i - k.

    gap idle iterations follow every stage, so its remote DMAs get 1 + gap iterations to land
    before the next stage waits on them. Later stages run first in an iteration, so a stage's
    sends overlap the next stage's compute.
    """
    spaced = []
    for st in stages:
        spaced += [st] + [None] * gap
    spaced = spaced[: len(spaced) - gap]

    def body(i, carry):
        for k in reversed(range(len(spaced))):
            if spaced[k] is None:
                continue
            j = i - k

            @pl.when(jnp.logical_and(j >= 0, j < nt))
            def _(st=spaced[k], j=j):
                st(j)

        return carry

    jax.lax.fori_loop(0, nt + len(spaced) - 1, body, 0)
