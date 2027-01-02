# SPDX-License-Identifier: Apache-2.0
"""Online expert placement and hot-expert replicas of the EP decode megakernel
(SGLANG_TPU_MUSE_MK_EPLB).

An EP decode step waits on the rank that streams the most distinct experts, and which experts
are hot depends on the traffic. Nothing here is computed offline: the server measures its own
routing and re-places experts while it serves.

1. Statistics. The gather arm writes each layer's per-expert slot counts of the live rows into
   an HBM output (decode/spep/gather._log_hits); the jitted step appends them to a ring of the
   last `window` steps, ``log [1 + window, L, E]`` int32, aliased like the KV pools. Header
   ``log[0, 0, 0]`` counts the steps seen; step s sits at ``log[1 + s % window]``. Every rank
   sees every row, so every rank holds the same ring.
2. Trigger. After `interval` decode / verify forwards (ModelRunner.forward, outside the
   compiled step; every rank runs the same forwards), doubling after each rebalance up to
   `interval_max` (a rebalance stalls every rank for seconds), the steps logged since the previous
   rebalance are read back. Fewer than `min_steps`: wait.
3. Plan (rank 0, broadcast to every rank), per fp4 layer, in the current slot space (slot s on
   rank s // EL):
   - placement: swaps of two experts on different ranks, from the busiest rank (by mean active
     experts) to a light one, kept while they lower the summed busiest-rank active experts over
     the logged steps; at most `max_swaps` per layer, each slot in at most one swap.
   - replicas: the hottest experts by step-active rate (the share of steps in which the expert
     gets a token), each onto the lightest other rank with a free replica slot.
4. Apply: the expert weights move with one all-gather per round (each rank sends at most one
   expert per round; swaps first, then the replica fills, which read the swapped weights), and
   the router columns, the score-correction bias and the replica table (smalls rows) are
   permuted to match. Both run as exported programs over the TP mesh with the weights donated
   and aliased, so the compiled step programs keep their operands.

The model computes the same function before and after: a slot's router column, bias and expert
weights always move together.
"""

from __future__ import annotations

import logging
import time

import msgspec
import numpy as np

logger = logging.getLogger(__name__)

# the replica table's smalls row: lane h * slots + j, one 128-lane row
REPLICA_LANES = 128


# ===== Statistics (inside the jitted step) =====


def append_stats(log, hits):
    """log [1 + window, L, E] i32 with hits [L, 8, E] (row 0: slot counts) as the next step."""
    import jax

    window = log.shape[0] - 1
    n = log[0, 0, 0]
    slot = 1 + jax.lax.rem(n, window)
    log = jax.lax.dynamic_update_slice(log, hits[None, :, 0, :], (slot, 0, 0))
    return log.at[0, 0, 0].set(n + 1)


# ===== Planning (host, numpy) =====


def busiest_sum(active: np.ndarray, el: int, tp: int) -> float:
    """Summed over steps: the busiest rank's active experts. active [S, E] in slot space."""
    load = active.reshape(active.shape[0], tp, el).sum(-1)
    return float(load.max(1).sum())


# A prefill rank's expert matmul time per chunk (us) from its experts' rows: rows, the rows each
# expert's tail pads to 80, and 320-row tiles. Fit (R2 0.999) on the spep prefill trace of 8192-row
# chunks on tpu7x; only the relative cost of two placements matters here.
_PF_US_PER_ROW, _PF_US_PER_PAD, _PF_US_PER_TILE = 0.0540, 0.0519, 5.74


def pf_rank_cost(tok: np.ndarray) -> float:
    """Predicted prefill expert time of one rank holding experts with tok rows per chunk."""
    pad = np.ceil(tok / 80) * 80 - tok
    return float(
        _PF_US_PER_ROW * tok.sum()
        + _PF_US_PER_PAD * pad.sum()
        + _PF_US_PER_TILE * np.ceil(tok / 320).sum()
    )


def plan_swaps(
    active: np.ndarray,
    el: int,
    tp: int,
    max_swaps: int,
    candidates: int = 8,
    min_gain: float = 0.0,
    tok: np.ndarray | None = None,
    lam: float = 0.0,
) -> list[tuple[int, int]]:
    """Slot pairs (x, y) on different ranks to swap, in order. active [S, E] 0/1 in slot space;
    tok [E]: prefill rows per expert per chunk (slot space), or None.

    The objective is J = decode / decode0 + lam * prefill / prefill0: decode the summed
    busiest-rank active experts over the steps, prefill the busiest rank's predicted expert time
    (pf_rank_cost), each relative to its value before the swaps. Candidates move an expert off
    the busiest rank (by mean active experts, and by prefill cost when lam > 0) onto one of the
    three lightest, among the pairs whose gap best halves the two ranks' difference; the one that
    lowers J most is taken. Stops when none lowers J by min_gain (each swap moves two experts'
    weights)."""
    a = active.astype(np.float32).copy()
    n_experts = a.shape[1]
    rank = np.arange(n_experts) // el
    load = a.reshape(a.shape[0], tp, el).sum(-1)  # [S, tp]
    rate = a.mean(0)
    dec0 = max(load.max(1).sum(), 1e-9)
    joint = tok is not None and lam > 0
    tok = tok.astype(np.float64).copy() if joint else None
    pf = (
        np.array([pf_rank_cost(tok[r * el : (r + 1) * el]) for r in range(tp)])
        if joint
        else None
    )
    pf0 = max(pf.max(), 1e-9) if joint else 1.0

    def objective(dec_sum, pf_max):
        return dec_sum / dec0 + (lam * pf_max / pf0 if joint else 0.0)

    best = objective(dec0, pf.max() if joint else 0.0)
    used = np.zeros(n_experts, bool)
    swaps: list[tuple[int, int]] = []
    for _ in range(max_swaps):
        sources = [(load.mean(0), rate)]
        if joint:
            sources.append((pf, tok))
        cands = set()
        for per_rank, weight in sources:
            hi = int(np.argmax(per_rank))
            for lo in [int(r) for r in np.argsort(per_rank) if r != hi][:3]:
                xs = np.where((rank == hi) & ~used)[0]
                ys = np.where((rank == lo) & ~used)[0]
                if not len(xs) or not len(ys):
                    continue
                d = weight[xs][:, None] - weight[ys][None, :]
                gap = (per_rank[hi] - per_rank[lo]) / 2
                if weight is tok:  # prefill cost per row ~ _PF_US_PER_ROW
                    gap /= _PF_US_PER_ROW
                score = np.where(d > 0, np.abs(d - gap), np.inf).ravel()
                for flat in np.argsort(score, kind="stable")[:candidates]:
                    if not np.isfinite(score[flat]):
                        break
                    cands.add((int(xs[flat // len(ys)]), int(ys[flat % len(ys)])))
        pick, pick_j = None, best - min_gain
        for x, y in cands:
            rx, ry = int(rank[x]), int(rank[y])
            dl = a[:, y] - a[:, x]
            l2 = load.copy()
            l2[:, rx] += dl
            l2[:, ry] -= dl
            pf_max = 0.0
            if joint:
                t2 = tok.copy()
                t2[[x, y]] = t2[[y, x]]
                p2 = pf.copy()
                p2[rx] = pf_rank_cost(t2[rx * el : (rx + 1) * el])
                p2[ry] = pf_rank_cost(t2[ry * el : (ry + 1) * el])
                pf_max = p2.max()
            jv = objective(l2.max(1).sum(), pf_max)
            if jv < pick_j:
                pick, pick_j = (x, y, l2, p2 if joint else None), jv
        if pick is None:
            break
        x, y, load, p2 = pick
        a[:, [x, y]] = a[:, [y, x]]
        rate[[x, y]] = rate[[y, x]]
        if joint:
            tok[[x, y]] = tok[[y, x]]
            pf = p2
        used[[x, y]] = True
        best = pick_j
        swaps.append((x, y))
    return swaps


def apply_swaps(active: np.ndarray, swaps: list[tuple[int, int]]) -> np.ndarray:
    """active's columns after the swaps (slot x then holds what slot y held)."""
    out = active.copy()
    for x, y in swaps:
        out[:, [x, y]] = out[:, [y, x]]
    return out


def plan_replicas(
    rate: np.ndarray, el: int, tp: int, slots: int, prev: list | None = None
) -> list[list[int]]:
    """[rank][slot j]: the expert slot rank holds as replica j (-1 unused). The tp * slots
    hottest experts by step-active rate get one; a replica already held (prev, same slot
    space) stays where it is, so its weights need no reload; the others go hottest first onto
    the lightest other rank with room. A replica halves its expert's expected load between
    owner and holder (the kernel's per-step choice)."""
    n = len(rate)
    rank = np.arange(n) // el
    load = np.bincount(rank, weights=rate, minlength=tp).astype(float)
    want = [
        int(e) for e in np.argsort(-rate, kind="stable")[: slots * tp] if rate[e] > 0
    ]
    held = [[-1] * slots for _ in range(tp)]
    placed = set()
    for h, g in enumerate(prev or ()):
        for j, e in enumerate(g):
            if e >= 0 and e in want and rank[e] != h and e not in placed:
                held[h][j] = e
                placed.add(e)
                load[rank[e]] -= rate[e] / 2
                load[h] += rate[e] / 2
    for e in want:
        if e in placed:
            continue
        cand = [h for h in range(tp) if h != rank[e] and -1 in held[h]]
        if not cand:
            continue
        h = min(cand, key=lambda r: load[r])
        held[h][held[h].index(-1)] = e
        load[rank[e]] -= rate[e] / 2
        load[h] += rate[e] / 2
    return held


def replica_busiest_sum(active: np.ndarray, el: int, tp: int, held) -> float:
    """busiest_sum after the kernel's replica moves (decode/spep/gather._replica_moves)."""
    n_experts = active.shape[1]
    rank = np.arange(n_experts) // el
    act = active.astype(bool)
    cnt = np.stack([act[:, rank == r].sum(1) for r in range(tp)], 1)
    for h, g in enumerate(held):
        for e in g:
            if e < 0:
                continue
            o = e // el
            move = act[:, e] & (cnt[:, o] - cnt[:, h] >= 2)
            cnt[:, o] -= move
            cnt[:, h] += move
    return float(cnt.max(1).sum())


class LayerPlan(msgspec.Struct, frozen=True):
    swaps: list = []  # [(slot x, slot y)]
    held: list = []  # [rank][j] -> expert slot or -1
    before: float = 0.0  # summed busiest-rank active experts over the logged steps
    after: float = 0.0
    pf_before: float = (
        0.0  # busiest rank's predicted prefill expert time (us per chunk)
    )
    pf_after: float = 0.0


def plan_layer(
    active: np.ndarray,
    el: int,
    tp: int,
    max_swaps: int,
    slots: int,
    prev: list | None = None,
    min_gain: float = 0.0,
    tok: np.ndarray | None = None,
    lam: float = 0.0,
) -> LayerPlan:
    """prev: the replicas held now, [rank][j] slots in active's slot space; tok: prefill rows
    per expert per chunk in that slot space (None: decode only)."""
    swaps = plan_swaps(active, el, tp, max_swaps, min_gain=min_gain, tok=tok, lam=lam)
    act2 = apply_swaps(active, swaps)
    where = np.arange(active.shape[1])  # slot before the swaps -> slot after
    for x, y in swaps:
        where[[x, y]] = where[[y, x]]
    moved_prev = [[int(where[e]) if e >= 0 else -1 for e in g] for g in prev or ()]
    held = plan_replicas(act2.mean(0), el, tp, slots, moved_prev) if slots else []
    after = (
        replica_busiest_sum(act2, el, tp, held) if slots else busiest_sum(act2, el, tp)
    )
    pf_before = pf_after = 0.0
    if tok is not None:
        t2 = tok.astype(np.float64).copy()
        pf_before = max(pf_rank_cost(t2[r * el : (r + 1) * el]) for r in range(tp))
        for x, y in swaps:
            t2[[x, y]] = t2[[y, x]]
        pf_after = max(pf_rank_cost(t2[r * el : (r + 1) * el]) for r in range(tp))
    return LayerPlan(
        swaps=swaps,
        held=held,
        before=busiest_sum(active, el, tp),
        after=after,
        pf_before=pf_before,
        pf_after=pf_after,
    )


# ===== Transfer schedule =====


class LayerMoves(msgspec.Struct, frozen=True):
    """One layer's weight moves. Every source is read before anything is written (the gather
    program reads, then the write program writes), so a swap needs no ordering."""

    sends: list  # [round][rank]: local slot the rank contributes, -1 none
    recvs: (
        list  # [round][rank][source rank]: the item's index in rank's buffer, -1 none
    )
    writes: list  # [rank]: local slot of each buffer entry, in buffer order


def layer_moves(transfers: list[tuple[int, int, int, int]], tp: int) -> LayerMoves:
    """transfers: (source rank, source local slot, dest rank, dest local slot), sources as the
    weights are before the moves. Each rank sends one distinct expert per round; an expert
    going to several ranks is sent once."""
    items: list[dict] = [{} for _ in range(tp)]
    for sr, ss, dr, ds in transfers:
        items[sr].setdefault(ss, []).append((dr, ds))
    lists = [list(d.items()) for d in items]
    sends, recvs, writes = [], [], [[] for _ in range(tp)]
    for k in range(max(map(len, lists), default=0)):
        send, recv = [-1] * tp, [[-1] * tp for _ in range(tp)]
        for r in range(tp):
            if k < len(lists[r]):
                send[r], dests = lists[r][k]
                for dr, ds in dests:
                    recv[dr][r] = len(writes[dr])
                    writes[dr].append(ds)
        sends.append(send)
        recvs.append(recv)
    return LayerMoves(sends=sends, recvs=recvs, writes=writes)


# ===== Device programs =====
# Gather and write are two programs: with a collective in it, XLA copies every aliased operand,
# so the weights are donated only to the write program, which has none.


def _item(ref, stacked: bool):
    """(leading index count, one expert's shape) of an expert ref."""
    lead = 2 if stacked else 1
    return lead, ref.shape[lead:]


def gather_body(tp: int, stacked: bool, n_buf: int, axis: str = "model"):
    """Per device: (tab [1 + T, 2 + tp] i32, *refs) -> a [n_buf, ...] buffer per ref.

    tab[0, 0]: rounds; row 1 + r: (layer within the unit, send slot, buffer index of each
    source rank's item, -1 none). Per round every rank contributes one expert (a dummy when it
    sends none) to an all-gather and keeps the items addressed to it. The refs are only read."""
    import jax
    import jax.numpy as jnp

    def body(tab, *refs):
        n = tab[0, 0]
        bufs = tuple(jnp.zeros((n_buf, *_item(r, stacked)[1]), r.dtype) for r in refs)

        def one(k, bufs):
            row = tab[1 + k]
            li, send = row[0], jnp.maximum(row[1], 0)
            out = []
            for ref, buf in zip(refs, bufs):
                lead, shape = _item(ref, stacked)
                zeros = (0,) * len(shape)
                at = (li, send) if stacked else (send,)
                item = jax.lax.dynamic_slice(ref, at + zeros, (1,) * lead + shape)
                item = item.reshape(1, *shape)
                every = _from_bytes(
                    jax.lax.all_gather(_to_bytes(item), axis, axis=0, tiled=True),
                    item.dtype,
                )
                for q in range(tp):
                    idx = row[2 + q]
                    pos = (jnp.maximum(idx, 0),) + zeros
                    cur = jax.lax.dynamic_slice(buf, pos, (1, *shape))
                    val = jnp.where(
                        idx >= 0, jax.lax.slice_in_dim(every, q, q + 1), cur
                    )
                    buf = jax.lax.dynamic_update_slice(buf, val, pos)
                out.append(buf)
            return tuple(out)

        return jax.lax.fori_loop(0, n, one, bufs)

    return body


def write_body(stacked: bool):
    """Per device: (tab [1 + n_buf, 2] i32, *4 buffers, *4 refs) -> the refs with buffer entry
    k written at row 1 + k's (layer within the unit, local slot); tab[0, 0] entries."""
    import jax

    def body(tab, *xs):
        bufs, refs = xs[:4], xs[4:]

        def one(k, refs):
            li, slot = tab[1 + k, 0], tab[1 + k, 1]
            out = []
            for buf, ref in zip(bufs, refs):
                lead, shape = _item(ref, stacked)
                zeros = (0,) * len(shape)
                val = jax.lax.dynamic_slice(buf, (k,) + zeros, (1, *shape))
                val = val.reshape((1,) * lead + shape)
                at = (li, slot) if stacked else (slot,)
                out.append(jax.lax.dynamic_update_slice(ref, val, at + zeros))
            return tuple(out)

        return jax.lax.fori_loop(0, tab[0, 0], one, tuple(refs))

    return body


def _to_bytes(x):
    """Sub-byte (fp4) items travel as u8 pairs through the collective."""
    import jax
    import jax.numpy as jnp

    if jnp.dtype(x.dtype).name not in _SUB_BYTE:
        return x
    pairs = x.reshape(*x.shape[:-1], x.shape[-1] // 2, 2)
    return jax.lax.bitcast_convert_type(pairs, jnp.uint8)


def _from_bytes(x, dtype):
    import jax
    import jax.numpy as jnp

    if jnp.dtype(dtype).name not in _SUB_BYTE:
        return x
    pairs = jax.lax.bitcast_convert_type(x, dtype)
    return pairs.reshape(*pairs.shape[:-2], pairs.shape[-2] * 2)


_SUB_BYTE = ("float4_e2m1fn", "int4", "uint4")


def build_gather_program(tp: int, stacked: bool, n_buf: int, tag: str):
    """gather_body over the TP mesh; nothing donated."""
    from sglang_tpu.megakernels.muse_megakernel.ops import _export_program

    return _export_program(
        gather_body(tp, stacked, n_buf), tp=tp, n_args=5, kv0=5, n_out=4, tag=tag
    )


def build_write_program(tp: int, stacked: bool, tag: str):
    """write_body over the TP mesh, the 4 expert refs donated and aliased."""
    from sglang_tpu.megakernels.muse_megakernel.ops import _export_program

    return _export_program(
        write_body(stacked), tp=tp, n_args=9, kv0=5, n_out=4, tag=tag
    )


def table_body(bias_row: int, rep_row: int, lanes: int):
    """Per device: (colidx [L, Ep] i32, reprow [L, lanes] f32, smalls [L, 16, H] f32,
    wrouter [L, H, Ep]) -> (smalls, wrouter): router columns and score-correction bias
    gathered by colidx (column s takes current column colidx[l, s]), the replica row reprow."""
    import jax.numpy as jnp

    def body(colidx, reprow, smalls, wrouter):
        ep = wrouter.shape[-1]
        wr = jnp.take_along_axis(wrouter, colidx[:, None, :], axis=2)
        bias = jnp.take_along_axis(smalls[:, bias_row, :ep], colidx, axis=1)
        smalls = smalls.at[:, bias_row, :ep].set(bias)
        smalls = smalls.at[:, rep_row, :lanes].set(reprow)
        return smalls, wr

    return body


def build_table_program(tp: int, bias_row: int, rep_row: int, lanes: int, tag: str):
    """table_body over the TP mesh, smalls and wrouter donated and aliased."""
    from sglang_tpu.megakernels.muse_megakernel.ops import _export_program

    return _export_program(
        table_body(bias_row, rep_row, lanes), tp=tp, n_args=4, kv0=2, n_out=2, tag=tag
    )


# ===== The server-side state =====


class ExpertUnit(msgspec.Struct, frozen=True):
    """One expert operand group of the kernel: 4 refs (w13, s13, w2, s2) holding `layers`,
    stacked ([n, EL + X, ...]) or one layer ([EL + X, ...])."""

    refs: tuple[int, ...]  # indices into the megakernel's expert refs
    layers: tuple[int, ...]
    stacked: bool


class OnlineEPLB:
    """Per-rank state of the online EPLB: the ring, the current placement and replicas."""

    def __init__(
        self,
        *,
        n_layers: int,
        n_experts: int,
        tp: int,
        rank: int,
        layers: tuple[int, ...],
        units: tuple[ExpertUnit, ...],
        slots: int,
        window: int,
        interval: int,
        interval_max: int,
        min_steps: int,
        max_swaps: int,
        min_gain: float,
        lam: float,
        top_k: int,
        device,
    ):
        import torch

        if slots * tp > min(REPLICA_LANES, n_experts):
            raise ValueError(
                f"Muse EPLB: {slots} replica slots x {tp} ranks overflow the table row"
            )
        self.n_layers, self.n_experts, self.tp, self.rank = (
            n_layers,
            n_experts,
            tp,
            rank,
        )
        self.el = n_experts // tp
        self.layers = layers  # the layers it re-places (fp4)
        self.units = tuple(u for u in units if set(u.layers) & set(layers))
        self.slots, self.window, self.interval = slots, window, interval
        self.interval_max = max(interval_max, interval)
        self.next_at = interval  # forward count of the next rebalance attempt
        self.min_steps, self.max_swaps, self.min_gain = min_steps, max_swaps, min_gain
        # weight of the prefill term in the swap objective (0: decode statistics only)
        self.lam, self.top_k = lam, top_k
        # arbitrary: prefill rows needed before the prefill term counts (four 8192-row chunks)
        self.min_pf_rows = 4 * 8192
        self.device = device
        self.log = torch.zeros(
            (1 + window, n_layers, n_experts), dtype=torch.int32, device=device
        )
        # prefill picks per layer and expert, accumulated by the prefill program
        self.pf_log = torch.zeros(
            (n_layers, n_experts), dtype=torch.int32, device=device
        )
        self.pf_seen = np.zeros((n_layers, n_experts), np.int64)
        # slot -> checkpoint expert, and each replica slot's checkpoint expert (-1: none)
        self.perm = np.tile(np.arange(n_experts), (n_layers, 1))
        self.replica = np.full((n_layers, tp, slots), -1, np.int64)
        self.forwards = 0
        self.seen = 0  # ring steps consumed by earlier rebalances
        self.rebalances = 0
        self._move_ops: dict = {}
        self._unit_of = {
            li: (u, k) for u in self.units for k, li in enumerate(u.layers)
        }
        # a rank sends each expert once per round: at most its swaps plus every replica fill
        self._max_rounds = max_swaps + tp * slots
        # a rank receives one expert per swap it is in, plus its own replica fills
        self._n_buf = max_swaps + slots
        self._table_op = None

    # --- trigger ---

    def after_forward(self, mk) -> None:
        self.forwards += 1
        if self.forwards < self.next_at:
            return
        if self.rebalance(mk):
            self.interval = min(2 * self.interval, self.interval_max)
        self.next_at = self.forwards + self.interval

    # --- one rebalance ---

    def rebalance(self, mk) -> bool:
        t0 = time.perf_counter()
        steps, n = self._new_steps()
        pf_now = self.pf_log.cpu().numpy().astype(np.int64)
        plans = self._plan(steps, pf_now - self.pf_seen)
        if plans is None:
            return False
        self.seen = n  # later rebalances see only steps logged under the new placement
        self.pf_seen = pf_now
        t1 = time.perf_counter()
        moved = self._apply(mk, plans)
        import torch

        torch.accelerator.synchronize()
        self.rebalances += 1
        before = sum(p.before for p in plans.values())
        after = sum(p.after for p in plans.values())
        n = max(len(steps), 1)
        logger.info(
            "Muse EPLB rebalance %d: %d steps, %d swaps, %d experts moved; busiest-rank "
            "active experts per step (summed over layers) %.1f -> %.1f (%+.1f%%); "
            "prefill busiest-rank expert us per chunk (mean over layers) %.0f -> %.0f; "
            "plan %.2fs, move %.2fs",
            self.rebalances,
            len(steps),
            sum(len(p.swaps) for p in plans.values()),
            moved,
            before / n,
            after / n,
            100 * (after / max(before, 1) - 1),
            np.mean([p.pf_before for p in plans.values()]),
            np.mean([p.pf_after for p in plans.values()]),
            t1 - t0,
            time.perf_counter() - t1,
        )
        return True

    def _new_steps(self) -> tuple[np.ndarray, int]:
        """([S, L, E] slot counts of the steps logged since the previous rebalance, steps
        logged so far)."""
        log = self.log.cpu().numpy()
        n = int(log[0, 0, 0])
        start = max(self.seen, n - self.window)
        return log[1 + np.arange(start, n) % self.window], n

    def _plan(self, steps: np.ndarray, pf: np.ndarray) -> dict[int, LayerPlan] | None:
        """pf [L, E]: prefill picks per layer and slot since the previous rebalance."""
        plans = None
        if self.rank == 0 and len(steps) >= self.min_steps:
            active = steps > 0
            tok = _per_chunk(pf, self.top_k, self.min_pf_rows) if self.lam > 0 else None
            plans = {
                li: plan_layer(
                    active[:, li],
                    self.el,
                    self.tp,
                    self.max_swaps,
                    self.slots,
                    prev=self._held_slots(li),
                    min_gain=self.min_gain,
                    tok=None if tok is None else tok[li],
                    lam=self.lam,
                )
                for li in self.layers
            }
        return _broadcast(plans, self.tp)

    def _held_slots(self, li: int) -> list[list[int]]:
        """The replicas held on layer li, as current slots (-1 none)."""
        where = np.argsort(self.perm[li])  # checkpoint expert -> slot
        return [[int(where[c]) if c >= 0 else -1 for c in g] for g in self.replica[li]]

    def _apply(self, mk, plans: dict[int, LayerPlan]) -> int:
        """Move the weights and rewrite the tables; returns the experts moved (all ranks)."""
        import torch

        old_perm = self.perm
        self.perm, self.replica, moves, moved = plan_transfers(
            plans=plans, perm=old_perm, replica=self.replica, el=self.el, tp=self.tp
        )
        experts = mk.expert_refs()
        for li, mv in moves.items():
            if mv.sends:
                unit, k = self._unit_of[li]
                self._move(unit, k, mv, [experts[i] for i in unit.refs])
        smalls, wrouter = mk.eplb_table_refs()
        colidx, reprow = table_inputs(
            old_perm=old_perm, perm=self.perm, plans=plans, n_cols=wrouter.shape[-1]
        )
        if self._table_op is None:
            self._table_op = mk.eplb_table_program()
        self._table_op(
            torch.as_tensor(colidx, dtype=torch.int32, device=self.device),
            torch.as_tensor(reprow, dtype=torch.float32, device=self.device),
            smalls,
            wrouter,
        )
        return moved

    def _move(self, unit: ExpertUnit, k: int, mv: LayerMoves, refs: list) -> None:
        """One layer's moves: gather the items addressed to this rank, then write them."""
        import torch

        gtab, wtab = move_tables(
            mv=mv,
            rank=self.rank,
            layer=k if unit.stacked else 0,
            rounds=self._max_rounds,
            n_buf=self._n_buf,
        )
        key = (tuple((tuple(r.shape), r.dtype) for r in refs), unit.stacked)
        if key not in self._move_ops:
            tag = f"muse_eplb_{len(self._move_ops)}"
            self._move_ops[key] = (
                build_gather_program(
                    self.tp, unit.stacked, self._n_buf, tag + "_gather"
                ),
                build_write_program(self.tp, unit.stacked, tag + "_write"),
            )
        gather, write = self._move_ops[key]
        dev = self.device
        bufs = gather(torch.as_tensor(gtab, dtype=torch.int32, device=dev), *refs)
        write(torch.as_tensor(wtab, dtype=torch.int32, device=dev), *bufs, *refs)


def plan_transfers(
    *, plans: dict, perm: np.ndarray, replica: np.ndarray, el: int, tp: int
):
    """-> (perm, replica, {layer: LayerMoves}, experts moved) after the plans.

    perm [L, E]: slot -> checkpoint expert; replica [L, tp, slots]: each replica slot's
    checkpoint expert (-1 none). A replica slot is reloaded only when its expert changes, from
    where that expert sits before the swaps (every source is read before any write)."""
    old_perm, perm, replica = perm, perm.copy(), replica.copy()
    slots = replica.shape[-1]
    moves, moved = {}, 0
    for li, p in plans.items():
        transfers = []
        for x, y in p.swaps:
            perm[li, x], perm[li, y] = perm[li, y], perm[li, x]
            transfers += [
                (x // el, x % el, y // el, y % el),
                (y // el, y % el, x // el, x % el),
            ]
        before = np.argsort(old_perm[li])  # checkpoint expert -> slot before the moves
        for h in range(tp):
            for j in range(slots):
                s = p.held[h][j] if p.held else -1
                want = int(perm[li, s]) if s >= 0 else -1
                if want >= 0 and want != replica[li, h, j]:
                    src = int(before[want])
                    transfers.append((src // el, src % el, h, el + j))
                replica[li, h, j] = want
        moves[li] = layer_moves(transfers, tp)
        moved += len(transfers)
    return perm, replica, moves, moved


def move_tables(*, mv: LayerMoves, rank: int, layer: int, rounds: int, n_buf: int):
    """(gather_body's tab [1 + rounds, 2 + tp], write_body's tab [1 + n_buf, 2]) for rank."""
    n_rounds, mine = len(mv.sends), mv.writes[rank]
    if n_rounds > rounds or len(mine) > n_buf:
        raise RuntimeError(
            f"Muse EPLB: {n_rounds} rounds / {len(mine)} receives over {rounds} / {n_buf}"
        )
    gtab = np.full((1 + rounds, 2 + len(mv.sends[0])), -1, np.int32)
    gtab[0, 0] = n_rounds
    for k, (send, recv) in enumerate(zip(mv.sends, mv.recvs)):
        gtab[1 + k] = [layer, send[rank], *recv[rank]]
    wtab = np.full((1 + n_buf, 2), -1, np.int32)
    wtab[0, 0] = len(mine)
    for k, slot in enumerate(mine):
        wtab[1 + k] = [layer, slot]
    return gtab, wtab


def table_inputs(*, old_perm: np.ndarray, perm: np.ndarray, plans: dict, n_cols: int):
    """table_body's (colidx [L, n_cols] i32, reprow [L, REPLICA_LANES] f32)."""
    n_layers, n_experts = perm.shape
    colidx = np.tile(np.arange(n_cols, dtype=np.int32), (n_layers, 1))
    for li in range(n_layers):
        where = np.argsort(old_perm[li])  # checkpoint expert -> its slot before
        colidx[li, :n_experts] = where[perm[li]]
    reprow = np.full((n_layers, REPLICA_LANES), -1.0, np.float32)
    for li, p in plans.items():
        if p.held:
            flat = np.asarray(p.held, np.float32).reshape(-1)
            reprow[li, : len(flat)] = flat
    return colidx, reprow


# the serving megakernel and its EPLB state (one per process), for the ModelRunner hook
ACTIVE: list = []


def after_forward() -> None:
    state, mk = ACTIVE[0]
    state.after_forward(mk)


def _per_chunk(pf: np.ndarray, top_k: int, min_rows: int, chunk_rows: int = 8192):
    """[L, E] prefill picks -> rows per expert per chunk_rows-row chunk (the cost model's unit),
    or None before min_rows rows were seen. Every layer sees the same rows: picks / top_k."""
    rows = pf[0].sum() / top_k
    if rows < min_rows:
        return None
    return pf * (chunk_rows / rows)


def _broadcast(obj, tp: int):
    """rank 0's object on every TP rank."""
    if tp == 1:
        return obj
    from sglang.srt.distributed import get_tp_group

    return get_tp_group().broadcast_object(obj, src=0)
