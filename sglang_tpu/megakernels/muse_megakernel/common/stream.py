# SPDX-License-Identifier: Apache-2.0
"""The dense weight stream (ring of K-major tiles)."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.megakernels.muse_megakernel.common.consts import LANE, SMALL
from sglang_tpu.megakernels.muse_megakernel.common.plan import _PACK
from sglang_tpu.megakernels.muse_megakernel.common.trace import _scope


class _CopyPair:
    """Two half-height async DMAs sharing one ring-slot semaphore.

    TPU DMA semaphores accumulate byte counts, so launching both 256 KiB halves
    on ``self.sems.at[s_]`` and awaiting both handles ensures all 512 KiB have
    landed before consumers read the slot.
    """

    def __init__(self, cp0, cp1):
        self.cp0 = cp0
        self.cp1 = cp1

    def start(self):
        self.cp0.start()
        self.cp1.start()

    def wait(self):
        self.cp0.wait()
        self.cp1.wait()


def _dot_tile(lhs_x, w_tile):
    """BF16/FP8 dot supporting a side-by-side split K-tile ``(w_lo, w_hi)``."""
    if isinstance(w_tile, tuple):
        w_lo, w_hi = w_tile
        hk = w_lo.shape[0]
        return jnp.dot(
            lhs_x[:, :hk], w_lo, preferred_element_type=jnp.float32
        ) + jnp.dot(lhs_x[:, hk:], w_hi, preferred_element_type=jnp.float32)
    return jnp.dot(lhs_x, w_tile, preferred_element_type=jnp.float32)


def _pair_fold_block(own, j: int):
    """Arrival-ordered K-block for pair-AG fold (G=1, tp=8).

    Visits own (j=0), on-chip partner (j=1), all three same-core remote chips
    (j=2..4, launching each D2D relay on arrival), then all three partner-relayed
    remote chips (j=5..7, each 3 full K-blocks after its D2D relay started).
    """
    chip = own // 2
    core = own % 2
    if j == 0:
        return own
    if j == 1:
        return jnp.bitwise_xor(own, 1)
    if j <= 4:
        return 2 * jnp.bitwise_xor(chip, j - 1) + core
    return 2 * jnp.bitwise_xor(chip, j - 4) + (1 - core)


def _fold_square_sum(parts, paired=False):
    """Reduce per-shard squares independently of the receiving rank.

    Args:
        parts: Partial sums in the static fold traversal order.
        paired: Whether partner relays arrive after all same-core blocks.

    XOR with the rank only swaps siblings of a balanced binary tree.
    Restore XOR order first for the TP8 arrival-ordered relay schedule.
    """
    assert len(parts) > 0 and len(parts) & (len(parts) - 1) == 0
    if paired:
        assert len(parts) == 8
        parts = [parts[i] for i in (0, 1, 2, 5, 3, 6, 4, 7)]
    while len(parts) > 1:
        parts = [a + b for a, b in zip(parts[::2], parts[1::2])]
    return parts[0]


def _stream_fold_square_step(
    state: dict,
    ss_k,
    ss_buf,
    s_tmp,
    r_sl,
    paired: bool = False,
):
    """Stream one TP8 shard's lane-squares into ``(ss_buf, s_tmp)`` bit-exact with
    ``_fold_square_sum(parts, paired=paired)``.

    Args:
        state: Per-row-chunk mutable dict ``{"i": int, "saved": list}`` held across
            the 8 K-blocks of one ``mv_fold`` call.
        ss_k: Current shard's ``[rc, LANE]`` f32 lane-square sum.
        ss_buf: Destination VMEM ref ``[R, LANE]`` f32 (``fold_stage[:, 0:LANE]``).
        s_tmp: Scratch VMEM ref ``[R, LANE]`` f32 (``fold_stage[:, LANE:2*LANE]``),
            dead until after ``mv_fold`` completes.
        r_sl: Row slice into ``ss_buf`` / ``s_tmp`` (``slice(None)`` or ``pl.ds(...)``).
        paired: ``True`` for the arrival-ordered ``G=1`` TP8 relay schedule
            ``(0, 1, 2, 5, 3, 6, 4, 7)``; ``False`` for XOR-ordered groups.
    """
    idx = state["i"]
    state["i"] = idx + 1
    saved = state["saved"]
    if not paired:
        # Exact tree: ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))
        if idx == 0:
            ss_buf[r_sl, :] = ss_k
        elif idx == 1:
            ss_buf[r_sl, :] = ss_buf[r_sl, :] + ss_k
        elif idx == 2:
            s_tmp[r_sl, :] = ss_k
        elif idx == 3:
            ss_buf[r_sl, :] = ss_buf[r_sl, :] + (s_tmp[r_sl, :] + ss_k)
        elif idx == 4:
            s_tmp[r_sl, :] = ss_k
        elif idx == 5:
            s_tmp[r_sl, :] = s_tmp[r_sl, :] + ss_k
        elif idx == 6:
            saved.append(ss_k)
        elif idx == 7:
            s6 = saved.pop()
            ss_buf[r_sl, :] = ss_buf[r_sl, :] + (s_tmp[r_sl, :] + (s6 + ss_k))
        return
    # Paired exact tree: ((s0 + s1) + (s2 + s5)) + ((s3 + s6) + (s4 + s7))
    if idx == 0:
        ss_buf[r_sl, :] = ss_k
    elif idx == 1:
        ss_buf[r_sl, :] = ss_buf[r_sl, :] + ss_k
    elif idx == 2:
        s_tmp[r_sl, :] = ss_k
    elif idx == 3 or idx == 4:
        saved.append(ss_k)
    elif idx == 5:
        ss_buf[r_sl, :] = ss_buf[r_sl, :] + (s_tmp[r_sl, :] + ss_k)
    elif idx == 6:
        s3 = saved.pop(0)
        s_tmp[r_sl, :] = s3 + ss_k
    elif idx == 7:
        s4 = saved.pop(0)
        ss_buf[r_sl, :] = ss_buf[r_sl, :] + (s_tmp[r_sl, :] + (s4 + ss_k))


class _WeightStream:
    """Every dense weight of a layer as one static tile sequence through one VMEM ring.

    The sequence is identical for every layer, so tile t of any layer lives in
    slot
    ``t % slots`` and the issue window runs ``depth`` tiles ahead across matvec
    and layer
    boundaries: attention, collectives and the expert phase do not leave the DMA
    engine idle
    while there is dense weight left to fetch. ``depth <= slots - 1``: the slot a
    new tile lands
    in held the tile consumed just before it. Slots are u32 words, viewed as the
    tile's dtype.
    """

    def __init__(self, W, buf, sems, tiles, depth, col_rot=None, k_rot=None):
        self.W, self.buf, self.sems = W, buf, sems
        # name -> traced shift: column tile ni of that weight streams physical column
        # (ni + shift) % n_cols (a per-device order)
        self.col_rot = col_rot or {}
        # name -> (traced own block, blocks per group G, tiles per group s_per): logical K tile
        # j * s_per + s streams the physical tile of group (own // G) ^ j (fold arrival order)
        self.k_rot = k_rot or {}
        # LAZY: while hold is set, refills of tiles >= hold go to self.held (issued by flush)
        self.hold, self.held = None, []
        self.slots = buf.shape[0]
        self.tiles, self.ranges = tiles, {}
        for t, (name, _, ni, tk, tn, dt) in enumerate(tiles):
            t0 = self.ranges[name][0] if name in self.ranges else t
            self.ranges[name] = (t0, t + 1, tk, tn, ni + 1, dt)
        self.T = len(self.tiles)
        self.depth = min(depth, self.slots - 1, self.T)

    def _slot(self, l, t):
        """Ring slot index for layer ``l`` and tile ``t``.

        When ``T % slots == 0``, every layer starts at slot 0 and ``t % slots`` is
        a static Python int. Otherwise (e.g. 4-slot ring over 30 tiles/layer,
        ``30 % 4 == 2``), slot advances monotonically across layers via
        ``(l * T + t) % slots``.
        """
        if self.T % self.slots == 0:
            return t % self.slots
        if isinstance(l, int):
            return (l * self.T + t) % self.slots
        t_mod = self.T % self.slots
        if self.slots & (self.slots - 1) == 0:
            if t_mod == self.slots // 2:
                return jnp.bitwise_and(
                    jnp.bitwise_and(l, 1) * t_mod + t, self.slots - 1
                )
            return jnp.bitwise_and(l * t_mod + t, self.slots - 1)
        return (l * t_mod + t) % self.slots

    def tile_ref(self, l, t):
        """Return the bitcast VMEM slice ref for a standard-height tile ``t``."""
        _, _, _, tk, _, dt = self.tiles[t]
        pack = _PACK[jnp.dtype(dt)]
        assert tk // pack <= self.buf.shape[1]
        return self.buf.at[self._slot(l, t)].bitcast(dt)

    def tile_val(self, l, t):
        """Read tile ``t`` from VMEM, returning ``(w_lo, w_hi)`` for side-by-side split tiles."""
        _, _, _, tk, tn, dt = self.tiles[t]
        pack = _PACK[jnp.dtype(dt)]
        r_u32 = tk // pack
        b_ref = self.buf.at[self._slot(l, t)].bitcast(dt)
        if r_u32 > self.buf.shape[1]:
            assert r_u32 == 2 * self.buf.shape[1]
            hk = self.buf.shape[1] * pack
            return (
                b_ref[pl.ds(0, hk), pl.ds(0, tn)],
                b_ref[pl.ds(0, hk), pl.ds(tn, tn)],
            )
        return b_ref[pl.ds(0, tk), pl.ds(0, tn)]

    def _copy(self, l, t):
        name, ki, ni, tk, tn, dt = self.tiles[t]
        pack = _PACK[jnp.dtype(dt)]
        r_u32 = tk // pack
        s_ = self._slot(l, t)
        col = self.phys_col(name, ni)
        c0 = ni * tn if isinstance(col, int) else pl.multiple_of(col * tn, LANE)
        pk = self.phys_k(name, ki)
        r0 = pk * r_u32 if isinstance(pk, int) else pl.multiple_of(pk * r_u32, 8)
        w_u32 = self.W[name].bitcast(jnp.uint32)
        h_u32 = self.buf.shape[1]
        if r_u32 <= h_u32:
            src = w_u32.at[l, pl.ds(r0, r_u32), pl.ds(c0, tn)]
            return pltpu.make_async_copy(
                src,
                self.buf.at[s_, pl.ds(0, r_u32), pl.ds(0, tn)],
                self.sems.at[s_],
            )
        assert r_u32 == 2 * h_u32 and 2 * tn <= self.buf.shape[2]
        r1 = r0 + h_u32 if isinstance(pk, int) else pl.multiple_of(r0 + h_u32, 8)
        cp0 = pltpu.make_async_copy(
            w_u32.at[l, pl.ds(r0, h_u32), pl.ds(c0, tn)],
            self.buf.at[s_, pl.ds(0, h_u32), pl.ds(0, tn)],
            self.sems.at[s_],
        )
        cp1 = pltpu.make_async_copy(
            w_u32.at[l, pl.ds(r1, h_u32), pl.ds(c0, tn)],
            self.buf.at[s_, pl.ds(0, h_u32), pl.ds(tn, tn)],
            self.sems.at[s_],
        )
        return _CopyPair(cp0, cp1)

    def phys_k(self, name, ki):
        if name not in self.k_rot:
            return ki
        own, G, s_per, xor_sub, pair_seq = self.k_rot[name]
        if pair_seq:
            return _pair_fold_block(own, ki)
        pg = jnp.bitwise_xor(own // G, ki // s_per)
        s = ki % s_per
        if xor_sub and s_per >= G:
            t_per_blk = s_per // G
            s = jnp.bitwise_xor(own % G, s // t_per_blk) * t_per_blk + (s % t_per_blk)
        return pg * s_per + s

    def refill(self, l, t, next_l):
        """Issue the tile depth past tile t, which was just consumed."""
        u = t + self.depth
        if self.hold is not None and u >= self.hold:
            self.held.append((l, t, next_l))
            return
        if u < self.T:
            self._copy(l, u).start()
        elif next_l is not None:
            cp = self._copy(next_l, u - self.T)
            if isinstance(next_l, int):
                cp.start()
            else:
                # a rolled loop's last layer has no next layer
                pl.when(next_l < self.W["smalls"].shape[0])(cp.start)

    def flush_prefix(self, n: int):
        """Issue the first ``n`` held refills while keeping ``hold`` active for the rest."""
        if n <= 0 or not self.held:
            return
        old = self.hold
        early, self.held = self.held[:n], self.held[n:]
        self.hold = None
        for l, t, next_l in early:
            self.refill(l, t, next_l)
        self.hold = old

    def flush(self):
        """Issue the held refills."""
        held, self.held, self.hold = self.held, [], None
        for l, t, next_l in held:
            self.refill(l, t, next_l)

    def mv_fold(
        self,
        l,
        names,
        next_l,
        G,
        bw,
        wait_block,
        lhs_block,
        acc0_refs=None,
        acc1_refs=None,
        row_chunk=0,
    ):
        """Matvecs of the fold group names over arriving K blocks of width bw.

        Group j holds the G physical blocks k = ((own // G) ^ j) * G + sub; per block,
        wait_block(k) waits for it and lhs_block(k) (or lhs_block(k, rs) when
        ``row_chunk > 0``) gives the bf16 LHS of its K rows (one [rc, bw] array,
        or a (lhs0, lhs1) pair for split accumulation). Tiles are waited on their
        first sub-block and refilled in FIFO tile order after their last sub-block
        completes.
        """
        own, _, _, xor_sub, pair_seq = self.k_rot[names[0]]
        geo = {n: self.ranges[n] for n in names}
        acc = {n: [None] * geo[n][4] for n in names}
        written = {n: [False] * geo[n][4] for n in names}
        acc0_refs = acc0_refs or {}
        acc1_refs = acc1_refs or {}
        t, t_end = min(geo[n][0] for n in names), max(geo[n][1] for n in names)

        def group_of(u):
            return self.tiles[u][1] // (G * bw // self.tiles[u][3])

        def _ref_and_slice(ref_entry, ni, tn):
            if isinstance(ref_entry, (tuple, list)):
                return ref_entry[ni], slice(None)
            return ref_entry, pl.ds(ni * tn, tn)

        if row_chunk:
            any_ref = next(iter(acc0_refs.values()))
            r_total = (
                any_ref[0].shape[0]
                if isinstance(any_ref, (tuple, list))
                else any_ref.shape[0]
            )
            assert r_total % row_chunk == 0
            row_ranges = [pl.ds(rb, row_chunk) for rb in range(0, r_total, row_chunk)]
        else:
            row_ranges = [None]

        def _dot_f32(x_in, w):
            return _dot_tile(x_in, w)

        while t < t_end:
            j, gt = group_of(t), []
            while t < t_end and group_of(t) == j:
                gt.append(t)
                t += 1
            spans = {}
            for u in gt:
                _, ki, _, tk, _, _ = self.tiles[u]
                bpt = tk // bw
                s = ki % (G // bpt)
                spans[u] = (s * bpt, (s + 1) * bpt - 1)
            done = set()
            next_refill = gt[0]
            pg = None if pair_seq else jnp.bitwise_xor(own // G, j)
            for i in range(G):
                if pair_seq:
                    k = _pair_fold_block(own, j)
                else:
                    sub = jnp.bitwise_xor(own % G, i) if xor_sub else i
                    k = pg * G + sub
                wait_block(k)
                for u in gt:
                    if spans[u][0] == i:
                        with _scope("ring_wait"):
                            self._copy(l, u).wait()
                for c_idx, rs in enumerate(row_ranges):
                    lhs = lhs_block(k) if rs is None else lhs_block(k, rs)
                    for u in gt:
                        lo, hi = spans[u]
                        if not (lo <= i <= hi):
                            continue
                        name, ki, ni, tk, tn, dt = self.tiles[u]
                        bpt = tk // bw
                        pack = _PACK[jnp.dtype(dt)]
                        if tk // pack > self.buf.shape[1]:
                            assert bpt == 1
                            w = self.tile_val(l, u)
                        elif bpt > 1 and xor_sub:
                            r0_u32 = pl.multiple_of((sub % bpt) * (bw // pack), 8)
                            w = pltpu.bitcast(
                                self.buf[
                                    self._slot(l, u),
                                    pl.ds(r0_u32, bw // pack),
                                    pl.ds(0, tn),
                                ],
                                dt,
                            )
                        else:
                            r0 = (i % bpt) * bw
                            w = self.buf.at[self._slot(l, u)].bitcast(dt)[
                                pl.ds(r0, bw), pl.ds(0, tn)
                            ]
                        first_w = not written[name][ni]
                        if name in acc0_refs:
                            ref0, c_sl0 = _ref_and_slice(acc0_refs[name], ni, tn)
                            r_sl = slice(None) if rs is None else rs
                            if name in acc1_refs:
                                ref1, c_sl1 = _ref_and_slice(acc1_refs[name], ni, tn)
                                if isinstance(lhs, tuple):
                                    # Store p0 before computing p1 so only one
                                    # fold-half accumulator is live in VRF at a time.
                                    p0 = _dot_f32(lhs[0], w)
                                    if first_w:
                                        ref0[r_sl, c_sl0] = p0
                                    else:
                                        ref0[r_sl, c_sl0] = ref0[r_sl, c_sl0] + p0
                                    p1 = _dot_f32(lhs[1], w)
                                    if first_w:
                                        ref1[r_sl, c_sl1] = p1
                                    else:
                                        ref1[r_sl, c_sl1] = ref1[r_sl, c_sl1] + p1
                                else:
                                    part = _dot_f32(lhs, w)
                                    half = part.shape[0] // 2
                                    p0, p1 = part[:half], part[half:]
                                    if first_w:
                                        ref0[r_sl, c_sl0] = p0
                                        ref1[r_sl, c_sl1] = p1
                                    else:
                                        ref0[r_sl, c_sl0] = ref0[r_sl, c_sl0] + p0
                                        ref1[r_sl, c_sl1] = ref1[r_sl, c_sl1] + p1
                            elif isinstance(lhs, tuple):
                                p0 = _dot_f32(lhs[0], w)
                                if first_w:
                                    ref0[r_sl, c_sl0] = p0
                                else:
                                    ref0[r_sl, c_sl0] = ref0[r_sl, c_sl0] + p0
                                p1 = _dot_f32(lhs[1], w)
                                if first_w:
                                    acc[name][ni] = p1
                                else:
                                    acc[name][ni] = acc[name][ni] + p1
                            else:
                                p0 = _dot_f32(lhs, w)
                                if first_w:
                                    ref0[r_sl, c_sl0] = p0
                                else:
                                    ref0[r_sl, c_sl0] = ref0[r_sl, c_sl0] + p0
                        else:
                            part = _dot_f32(lhs, w)
                            acc[name][ni] = (
                                part if acc[name][ni] is None else acc[name][ni] + part
                            )
                    if c_idx == len(row_ranges) - 1:
                        for u in gt:
                            lo, hi = spans[u]
                            if lo <= i <= hi:
                                name, _, ni, _, _, _ = self.tiles[u]
                                written[name][ni] = True
                            if i == hi:
                                done.add(u)
                                while next_refill in done:
                                    self.refill(l, next_refill, next_l)
                                    next_refill += 1
        return {
            n: None
            if (n in acc0_refs and (n in acc1_refs or acc[n][0] is None))
            else (
                a
                if n in acc0_refs
                else (a[0] if len(a) == 1 else jnp.concatenate(a, axis=1))
            )
            for n, a in acc.items()
        }

    def phys_col(self, name, ni):
        if name not in self.col_rot:
            return ni
        rot = self.col_rot[name]
        if callable(rot):
            return rot(ni)
        return jax.lax.rem(ni + rot, self.ranges[name][4])

    def prologue(self, l):
        for t in range(self.depth):
            self._copy(l, t).start()

    def mv(self, x, l, name, next_l, sm=None, on_col=None, sm_ref=None):
        """``x [R, K]`` @ ``W_l[name]`` -> f32 ``[R, N]``; fp8 weights take their scale row from ``sm``.

        ``on_col(ni, col)`` gets each finished (scaled) column tile as soon as its
        last K tile is in.
        """
        assert name not in self.k_rot, "folded weights stream through mv_fold"
        t0, t1, tk, tn, nn, dt = self.ranges[name]
        nk = (t1 - t0) // nn
        is_fp8 = jnp.dtype(dt) == jnp.dtype(jnp.float8_e4m3fn)
        xb = x.astype(jnp.bfloat16)
        cols = [None] * nn
        for t in range(t0, t1):
            with _scope("ring_wait"):
                self._copy(l, t).wait()
            _, ki, ni, _, _, _ = self.tiles[t]
            w = self.tile_val(l, t)
            lhs_s = xb[:, ki * tk : (ki + 1) * tk]
            part = _dot_tile(lhs_s, w)
            cols[ni] = part if cols[ni] is None else cols[ni] + part
            self.refill(l, t, next_l)
            if on_col is not None and ki == nk - 1:
                col = self.phys_col(name, ni)
                if is_fp8 and isinstance(col, int):
                    r = SMALL[name + "_s"]
                    sc_col = sm[r : r + 1, ni * tn : (ni + 1) * tn]
                    cols[ni] = cols[ni] * sc_col
                elif (
                    is_fp8
                ):  # a rotated column's scales: a dynamic lane window of the ref
                    r = SMALL[name + "_s"]
                    sc_col = sm_ref[
                        r : r + 1, pl.ds(pl.multiple_of(col * tn, LANE), tn)
                    ]
                    cols[ni] = cols[ni] * sc_col
                on_col(col, cols[ni])
                cols[ni] = None
        if on_col is not None:
            return None
        out = cols[0] if nn == 1 else jnp.concatenate(cols, axis=1)
        if is_fp8 and on_col is None:
            r = SMALL[name + "_s"]
            sc_col = sm[r : r + 1, : out.shape[1]]
            out = out * sc_col
        return out
