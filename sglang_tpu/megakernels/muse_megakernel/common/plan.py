# SPDX-License-Identifier: Apache-2.0
"""Dense tile plan, fold groups, expert units and compact row buckets."""

import functools

import jax.numpy as jnp

from sglang_tpu.megakernels.muse_megakernel.common.consts import LANE


@functools.lru_cache(maxsize=None)
def _choose_tile(K, N, tk_max, tn_max):
    tns = [d for d in range(LANE, min(N, tn_max) + 1, LANE) if N % d == 0] or [N]
    tks = [d for d in range(16, min(K, tk_max) + 1, 16) if K % d == 0] or [K]
    return max(tks), max(tns)


# ----------------------------------------------------------------------------- weight stream
_PACK = {jnp.dtype(jnp.bfloat16): 2, jnp.dtype(jnp.float8_e4m3fn): 4}

# Pipelined 2-stage chip-pair o-proj column visit order: (chip_slot s, is_partner).
# Starts all 3 remote partner D2D sends first (P0, P1, P2; diagonal s=0 first),
# then their 3 own tiles (O0, O1, O2; each 3 wo tiles after its D2D start -> hides
# D2D latency while launching O0/O1/O2 with 4/3/2 tiles of cross-chip ICI flight
# before o_allreduce), then own-chip P3, O3 at ni=6, 7.
PAIR_WO_SEQ = (
    (0, True),  # ni=0: P0 (diag)
    (1, True),  # ni=1: P1 (1-hop A)
    (2, True),  # ni=2: P2 (1-hop B)
    (0, False),  # ni=3: O0 (diag) -> 3 wo tiles after P0, 4 tiles before o_allreduce
    (1, False),  # ni=4: O1 (1-hop A) -> 3 wo tiles after P1, 3 tiles before o_allreduce
    (2, False),  # ni=5: O2 (1-hop B) -> 3 wo tiles after P2, 2 tiles before o_allreduce
    (3, True),  # ni=6: P3 (own chip)
    (3, False),  # ni=7: O3 (own chip)
)
PAIR_WO_OWN_NI = tuple(
    next(ni for ni, (s_, p_) in enumerate(PAIR_WO_SEQ) if s_ == s and not p_)
    for s in range(4)
)


def dense_plan(c):
    """(name, K, N, dtype) of every dense per-layer weight, in consumption order."""
    shapes = (
        ("wqkvg", c.hidden, c.qkvg_dim),
        ("wo", c.q_dim, c.hidden),
        ("wpool", c.hidden, c.expert_hidden_local),
        ("wrouter", c.hidden, c.n_experts_padded),
        ("wunpool", c.expert_hidden, c.hidden_local),
    )
    # qkvg / o / pool / unpool stream as fp8 e4m3 with per-output-channel scales
    fp8 = ("wqkvg", "wo", "wpool", "wunpool")
    return tuple(
        (n, K, N, jnp.float8_e4m3fn if n in fp8 else jnp.bfloat16)
        for n, K, N in shapes
        if n not in c.dense_skip
    )


# Pair-AG G=1 (1-block K tiles, T=44 with compact half-height slots) fits rows <= 64
# at 11 ring slots (stream_depth=10, 12.375 MiB ring VMEM); above 64 rows, larger
# per-block compute hides D2D under G=2 without splitting dense tiles.
_PAIR_FOLD_G1_MAX_ROWS = 64


def _compact_g1_ring(c) -> bool:
    """Whether G=1 dense weights use compact half-height ``(256, 1152)`` u32 ring slots.

    In G=1 (``T = 42``), ``wqkvg``/``wo``/``wpool`` are 256 u32 rows tall and
    ``wrouter`` is ``(512, 256)`` u32 (0.5 MiB), so a ``(512, 1152)`` (2.25 MiB) slot
    leaves 50-78% empty solely for 2-tile ``wunpool``. Halving slot height to
    ``(256, 1152)`` u32 (1.125 MiB, storing ``wrouter``'s two ``(256, 256)`` halves
    side-by-side in columns ``0:256`` and ``256:512`` without reshaping the ring) and
    tiling ``wunpool`` into 4 ``(256, 1024)`` u32 tiles gives ``T = 44`` with static
    ``ring_slots = 11`` (``stream_depth = 10``) in 12.375 MiB total VMEM.

    Args:
        c: MKConfig for the compiled decode/verify step.
    """
    return bool(
        _pair_fold_g1(c)
        and c.tile_k == 1024
        and c.tile_n == 1152
        and c.hidden_local == 1024
        and 2 * c.n_experts_padded <= c.tile_n
        and c.expert_hidden % 1024 == 0
    )


def ring_slot_shape(c):
    """u32 words per ring slot: one [tile_k, tile_n] bf16 tile (or compact G=1 slot)."""
    if _compact_g1_ring(c):
        return (c.tile_k // 4, c.tile_n)
    return (c.tile_k // 2, c.tile_n)


def _weight_tile_caps(c, name, N, dt, rk, rn, g1, is_folded):
    """Return ``(tk_cap, tn_cap)`` for one dense weight inside ``ring_slot_shape(c)``."""
    pack = _PACK[jnp.dtype(dt)]
    if _compact_g1_ring(c) and jnp.dtype(dt) == jnp.dtype(jnp.bfloat16) and 2 * N <= rn:
        tk_cap = 2 * rk * pack
        tn_cap = rn // 2
    else:
        tk_cap = rk * pack
        tn_cap = min(rn, c.tile_n)
    if g1 and is_folded:
        tk_cap = min(tk_cap, c.hidden_local)
    return tk_cap, tn_cap


def fold_groups(c):
    """Weights whose matvecs consume an all-gather's column blocks as they arrive."""
    return (("wqkvg",),) * c.fold_f + (("wpool", "wrouter"),) * c.fold_o


def _pair_fold_g1(c) -> bool:
    """Whether pair-AG folded weights use 1-block (Hl) K tiles (G = 1).

    Splitting K into single-block tiles lets mv_fold consume own, partner, and
    all three same-core remote blocks (firing each D2D relay on arrival) before
    waiting on any partner-relayed remote block (3 full K-blocks later, hiding
    D2D latency without prematurely blocking on cross-chip ICI).
    Active for rows <= 64 (and QBLOCK rows <= 128), where compact half-height
    ring slots pack T=44 tiles/layer into an 11-slot ring (stream_depth=10,
    12.375 MiB — 1.125 MiB smaller than 6 full-height slots).
    """
    return bool(
        c.pair_ag >= 1
        and c.tp == 8
        and (c.fold_f or c.fold_o)
        and (c.rows <= _PAIR_FOLD_G1_MAX_ROWS or (c.rows <= 128 and c.qblock > 0))
        and c.hidden % c.hidden_local == 0
    )


def _fold_g(c, grp):
    """Column blocks per fold group: the widest K tile of the group, in blocks."""
    rk, rn = ring_slot_shape(c)
    g1 = _pair_fold_g1(c)
    return max(
        1,
        max(
            _choose_tile(
                K,
                N,
                *_weight_tile_caps(c, name, N, dt, rk, rn, g1, is_folded=True),
            )[0]
            for name, K, N, dt in dense_plan(c)
            if name in grp
        )
        // c.hidden_local,
    )


def owner_window_rows(c):
    """Returns the rows of the 8-row-aligned window around an owner block.

    Owner blocks of rows_per_dev rows start at 8-row boundaries only when
    rows_per_dev is a multiple of 8; otherwise the block is read from the aligned
    window around it.

    Args:
        c: the MKConfig.
    """
    rc = c.rows_per_dev
    return rc if rc % 8 == 0 else -(-(rc + 7) // 8) * 8


def _fold_tile_span(g: int, hl: int, tk: int, ki: int) -> tuple[int, int]:
    """Returns the inclusive sub-block range (first_i, last_i) a tile covers in its fold group."""
    if tk < hl:
        sub_per_blk = hl // tk
        b = (ki // sub_per_blk) % g
        return b, b
    bpt = tk // hl
    s = ki % (g // bpt)
    return s * bpt, (s + 1) * bpt - 1


def fold_fits(c):
    """Returns whether every fold group's tiles fit in the weight stream.

    Tiles within a fold group are waited on their first sub-block and refilled
    in FIFO tile order once their last sub-block completes, so a 3-slot ring
    (stream depth 2) fits whenever at most 2 tiles are live per sub-block.

    Args:
        c: the MKConfig, with its ring and stream depth chosen.
    """
    hl = c.hidden_local
    tiles = dense_tiles(c)
    for grp in fold_groups(c):
        g = _fold_g(c, grp)
        grp_all = [t for t in tiles if t[0] in grp]
        if any(t[3] < hl or t[3] % hl != 0 for t in grp_all):
            return False
        gt = [t for t in grp_all if t[1] < g // (t[3] // hl)]
        spans = [_fold_tile_span(g, hl, t[3], t[1]) for t in gt]
        for i in range(g):
            n_refilled = 0
            while n_refilled < len(spans) and spans[n_refilled][1] < i:
                n_refilled += 1
            need = [idx for idx, (lo, _) in enumerate(spans) if lo <= i]
            if need and max(need) - n_refilled >= c.stream_depth:
                return False
    return True


def dense_tiles(c):
    """(name, ki, ni, tk, tn, dtype) of every ring tile of one layer, in consumption order.

    A fold group's tiles run K group by K group (all its weights per group); ki is
    then logical:
    group j holds the physical K blocks a fold consumes j-th
    (_WeightStream.phys_k). Within each K group, tiles are ordered by
    (first_i, last_i) so shorter-lived tiles finish and refill before later
    sub-blocks' tiles are waited.
    """
    rk, rn = ring_slot_shape(c)
    folded = {n: grp for grp in fold_groups(c) for n in grp}
    g1 = _pair_fold_g1(c)
    geo = {}
    for name, K, N, dt in dense_plan(c):
        tk_cap, tn_cap = _weight_tile_caps(
            c, name, N, dt, rk, rn, g1, is_folded=(name in folded)
        )
        geo[name] = (K, N, dt) + _choose_tile(K, N, tk_cap, tn_cap)
    tiles, done = [], set()
    for name, K, N, dt in dense_plan(c):
        if name in done:
            continue
        if name not in folded:
            _, _, _, tk, tn = geo[name]
            tiles += [
                (name, ki, ni, tk, tn, dt)
                for ni in range(N // tn)
                for ki in range(K // tk)
            ]
            continue
        grp = folded[name]
        G = _fold_g(c, grp)
        reorder = c.stream_depth < 3
        for j in range(K // (G * c.hidden_local)):
            grp_tiles = []
            for w_idx, w in enumerate(grp):
                _, Nw, dtw, tk, tn = geo[w]
                s_per = G * c.hidden_local // tk
                for s in range(s_per):
                    ki = j * s_per + s
                    lo, hi = _fold_tile_span(G, c.hidden_local, tk, ki)
                    for ni in range(Nw // tn):
                        key = (lo, hi, w_idx, ni) if reorder else (w_idx, s, ni)
                        grp_tiles.append((key, (w, ki, ni, tk, tn, dtw)))
            grp_tiles.sort(key=lambda item: item[0])
            tiles += [t for _, t in grp_tiles]
        done |= set(grp)
    return tuple(tiles)


def fit_ring_slots(c, cap, *, allow_non_divisor: bool = False):
    """Largest ring size <= cap (dividing the dense tiles per layer unless ``allow_non_divisor``)."""
    T = len(dense_tiles(c))
    if allow_non_divisor:
        return min(cap, T)
    return max(d for d in range(2, cap + 1) if T % d == 0)


def expert_units(c):
    """Expert operand units in order: ("layer", l) with 4 refs, or ("group", lo, hi) with 4

    stacked refs.
    """
    units, l = [], 0
    starts = {lo: hi for lo, hi in c.expert_groups}
    while l < c.n_layers:
        if l in starts:
            units.append(("group", l, starts[l]))
            l = starts[l]
        else:
            units.append(("layer", l))
            l += 1
    return units


def n_expert_refs(c):
    return 4 * len(expert_units(c))


def layer_units(c):
    """Per layer: (expert unit index, the layer's index in its stacked group or None)."""
    out: list = [None] * c.n_layers
    for u, unit in enumerate(expert_units(c)):
        if unit[0] == "group":
            for li in range(unit[1], unit[2]):
                out[li] = (u, li - unit[1])
        else:
            out[unit[1]] = (u, None)
    return out


def route_blocks(c):
    """Lane blocks per vec_route field: (row, slot) pairs and distinct experts both fit."""
    return -(-c.rows * c.top_k // LANE)


def split_rows8(c) -> int:
    """Second routing split threshold (8 rows) on large row-tiled steps (rows > 128) when
    ex_pair pairs both <=4 (ex_p4) and 5..8 (ex_p8) compact buckets.

    At rows <= 128, ``tail_p8_enabled`` (plus ``tail_p16_enabled`` at rows 64..128)
    sub-sorts 5..8 and 9..16 inside each owner group without extra routing rows,
    enabling software-pipelined ``ex_p4`` / ``ex_p8`` / ``ex_p16`` loops and odd-tail
    merging across adjacent buckets.
    """
    return (
        8
        if (
            c.row_tile
            and c.rows > 128
            and c.split_rows == 4
            and c.compact_rows >= 8
            and c.ex_pair
            and 8 in compact_buckets(c)
        )
        else 0
    )


def split_rows16(c) -> int:
    """Third routing split threshold (16 rows) at rows > 128 when ex_pair16 is enabled.

    At rows > 128 (q6-b32, q8-b32), a large share of active experts have
    9..16 rows; grouping them into blk_mid16 lets static_pairs run staged ex_p16 pairs
    instead of single-expert ex_f16 arms.
    """
    return (
        16
        if (
            c.ex_pair16
            and split_rows8(c) == 8
            and c.rows > 128
            and c.ex_w2_stage
            and c.qblock > 0
        )
        else 0
    )


def tail_p8_enabled(c) -> bool:
    """Whether ``rows <= 128`` row-tiled steps pair ``<=8``-row experts in ``ex_p8``.

    Sub-sorts ``5..8``-row experts before ``>8``-row experts inside each owner group's
    busy tail (without adding a ``blk_mid8`` routing row or extra ``static_pairs`` loops)
    so a single tail loop pairs both ``(5..8, 5..8)`` and any odd ``<=4`` tail with the
    first ``5..8`` expert into software-pipelined ``ex_p8``.

    Args:
        c: MKConfig for the compiled decode/verify step.
    """
    return bool(
        c.row_tile
        and c.ex_pair
        and c.split_rows == 4
        and split_rows8(c) == 0
        and split_rows16(c) == 0
        and c.compact_rows >= 8
        and 8 in compact_buckets(c)
    )


def tail_p16_enabled(c) -> bool:
    """Whether ``tail_p8_enabled`` sub-sorts ``9..16`` before ``>16`` to pair ``<=16`` experts.

    Active at ``rows == 128`` (4 owner groups/layer, ~3.5 pairs/group) and at
    ``rows == 64`` with ``bf16_collectives``. At ``rows in (80, 96)`` (8 owner
    groups/layer), ``9..16``-row experts average <1 pair/group so adding an
    extra ``ex_p16`` loop bloats IMEM without amortizing entry overhead.

    Args:
        c: MKConfig for the compiled decode/verify step.
    """
    return bool(
        tail_p8_enabled(c)
        and (c.rows == 128 or (c.rows == 64 and c.bf16_collectives))
        and c.ex_w2_stage
        and c.qblock > 0
        and (c.expert_hidden // 2) % c.qblock == 0
        and c.expert_hidden <= c.hidden
    )


def route_rows(c):
    """vec_route table rows: uniq, count, offset, perm fields, then n_u, blk_end (and blk_mid / blk_mid8 / blk_mid16)."""
    return (
        -(
            -(
                4 * route_blocks(c)
                + 2
                + bool(c.split_rows)
                + bool(split_rows8(c))
                + bool(split_rows16(c))
            )
            // 8
        )
        * 8
    )


def compact_buckets(c):
    """Row buckets of the compact expert variants, ascending: an expert with n live pairs runs

    the smallest bucket >= n (busier experts take the full path).
    """
    arms = c.compact_arms
    if (
        not arms
        and c.ex_opt
        and c.compact_rows == 8
        and c.rows <= 64
        and len(expert_units(c)) <= 8
    ):
        arms = (1, 2, 4, 6, 8)
    if arms:
        # buckets past the first that covers every row are unreachable (one pair per row)
        cover = [b for b in arms if b >= c.rows][:1]
        return tuple(b for b in arms if b < c.rows) + tuple(cover)
    return tuple(b for b in (1, 2, 4, 8) if b <= c.compact_rows)


def few_rows(c):
    """Rows a step can have, if few enough for the gather-only collectives (else 1, unused)."""
    n = c.n_req * c.rows_per_req
    return n if n <= c.few_rows_max else 1
