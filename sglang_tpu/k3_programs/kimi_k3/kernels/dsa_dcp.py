# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1's DSA indexer on the K3 programs' decode context parallelism.

Index keys live in one uint8 pool per MLA layer beside the unified pools
(``kimi_k3/layout.index_block_shape``): pool row ``r`` holds the index keys of
the tokens whose latents are in block ``r`` (``layout.tokens_per_block`` of
them, the rank's DCP chunk), in 128-token sub-pages of 33 rows x 4 x 128
bytes: rows 0..31 hold four tokens' 128 fp8 key bytes each (token ``t`` of the
sub-page: row ``t // 4``, sublane ``t % 4``), row 32 sublane 0 lane ``t``
holds its UE8M0 scale byte (``exponent + 127``). The selection itself is in
``kimi_k3/dsa.py`` (reference) and the decode kernel.

This module holds the layout helpers and the XLA-level commit of the new
tokens' index keys (after a decode step, as ``paged.commit_latent_rows`` for
the latents).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

from sglang_tpu.k3_programs.kimi_k3.layout import (
    INDEX_SUBPAGE_ROWS,
    INDEX_SUBPAGE_TOKENS,
)

HEAD_DIM = 128
RECORD = HEAD_DIM + 1  # key bytes, then the scale byte


def record_place(token):
    """``(row, sublane)`` of token ``token``'s key bytes in a pool row, and the
    ``(row, lane)`` of its scale byte (sublane 0); ``token`` is the offset in
    the row (traced or not)."""
    subpage, t = token // INDEX_SUBPAGE_TOKENS, token % INDEX_SUBPAGE_TOKENS
    base = subpage * INDEX_SUBPAGE_ROWS
    return (base + t // 4, t % 4), (base + INDEX_SUBPAGE_ROWS - 1, t)


def key_records(keys: jax.Array) -> jax.Array:
    """Normed index keys f32/bf16 ``[..., 128]`` -> uint8 records ``[..., 129]``
    (fp8 E4M3 bytes at the UE8M0 scale, then ``exponent + 127``), as
    ``kimi_k3/dsa.quantize_fp8``."""
    x = keys.astype(jnp.float32)
    bits = jax.lax.bitcast_convert_type(
        jnp.max(jnp.abs(x), axis=-1, keepdims=True), jnp.int32
    )
    biased = bits >> 23
    exp = biased - (127 + 8) + ((bits & 0x7FFFFF) > 0x600000).astype(jnp.int32)
    exp = jnp.where(biased == 0, jnp.where(bits == 0, 0, -126), exp)
    exp = jnp.clip(exp, -126, 127)
    inv = jax.lax.bitcast_convert_type((127 - exp) << 23, jnp.float32)
    values = jnp.clip(x * inv, -448.0, 448.0).astype(jnp.float8_e4m3fn)
    key_bytes = jax.lax.bitcast_convert_type(values, jnp.uint8)
    return jnp.concatenate([key_bytes, (exp + 127).astype(jnp.uint8)], axis=-1)


def commit_index_rows(
    index_pools,
    records,
    block_tables,
    positions,
    *,
    group=32,
    owner_table=None,
    page_tokens=None,
    global_pages=False,
):
    """Write each row's new index-key records into the DSA index pools on the
    rank that owns its position (XLA level, inside ``shard_map`` over ``tp``):
    MLA layer ``m``'s record ``records[b, m]`` (uint8 ``[129]``) of the token
    at ``positions[b]`` lands in ``index_pools[m]`` in the block the row's
    latent goes to (``paged.commit_latent_rows``'s rule: global page ``p //
    page_tokens`` is owned by member ``p % group``, local tables hold one entry
    per ``group`` pages). Rows this rank does not own are dropped."""
    from sglang_tpu.k3_programs.kimi_k3.kernels import mla_dcp

    member = mla_dcp.owner_index(owner_table) % group
    pools = list(index_pools)
    if page_tokens is None:
        subpages = pools[0].shape[1] // INDEX_SUBPAGE_ROWS
        page_tokens = subpages * INDEX_SUBPAGE_TOKENS
    rows = records.shape[0]
    pos = positions[:rows]
    pages = pos // page_tokens
    owned = pages % group == member
    blocks = block_tables[jnp.arange(rows), pages if global_pages else pages // group]
    (key_row, sublane), (scale_row, lane) = record_place(pos % page_tokens)
    for m, pool in enumerate(pools):
        target = jnp.where(owned, blocks, pool.shape[0])
        pool = pool.at[target, key_row, sublane, :].set(
            records[:, m, :HEAD_DIM], mode="drop"
        )
        pools[m] = pool.at[target, scale_row, 0, lane].set(
            records[:, m, HEAD_DIM], mode="drop"
        )
    return tuple(pools)


def index_rows(keys: jax.Array, pages: int) -> jax.Array:
    """A prefill window's normed index keys ``[W, 128]`` -> index-pool rows
    ``[pages, R, 4, 128]`` uint8, ``W / pages`` tokens a row (the layout
    above; what ``commit_index_rows`` writes token by token)."""
    records = key_records(keys)  # [W, 129]
    subpages = keys.shape[0] // pages // INDEX_SUBPAGE_TOKENS
    key_rows = records[:, :HEAD_DIM].reshape(pages, subpages, 32, 4, HEAD_DIM)
    scale_rows = (
        jnp.zeros((pages, subpages, 1, 4, HEAD_DIM), jnp.uint8)
        .at[:, :, 0, 0, :]
        .set(records[:, HEAD_DIM].reshape(pages, subpages, INDEX_SUBPAGE_TOKENS))
    )
    return jnp.concatenate((key_rows, scale_rows), axis=2).reshape(
        pages, subpages * INDEX_SUBPAGE_ROWS, 4, HEAD_DIM
    )


def read_records(pool_row: jax.Array, tokens: int) -> tuple[jax.Array, jax.Array]:
    """One index pool row -> (fp8-valued key f32 ``[tokens, 128]``, exponent
    i32 ``[tokens, 1]``): the inverse of the layout (host checks and tests)."""
    subpages = tokens // INDEX_SUBPAGE_TOKENS
    rows = pool_row.reshape(subpages, INDEX_SUBPAGE_ROWS, 4, HEAD_DIM)
    keys = rows[:, :32].reshape(subpages * INDEX_SUBPAGE_TOKENS, HEAD_DIM)
    exps = (
        rows[:, 32, 0].reshape(subpages * INDEX_SUBPAGE_TOKENS, 1).astype(jnp.int32)
        - 127
    )
    values = jax.lax.bitcast_convert_type(keys, jnp.float8_e4m3fn).astype(jnp.float32)
    return values, exps


# ------------------------------------------------------------------ selection kernel
INT_MIN = -(2**31)
INT_MAX = 2**31 - 1
LANES = 128
DIGIT_BITS = 4
CANDIDATES = (1 << DIGIT_BITS) - 1  # thresholds counted per round
POSITION_BITS = 24
KEY_SHIFTS = tuple(range(32 - DIGIT_BITS, -1, -DIGIT_BITS))  # 8 rounds
POSITION_SHIFTS = tuple(
    range(POSITION_BITS - DIGIT_BITS, -1, -DIGIT_BITS)
)  # 6 rounds (ties only)
CHUNK_ROWS = (
    64  # key rows (of 128 tokens) a counting step reads (from WIDE_CHUNK_BATCH rows)
)
WIDE_CHUNK_BATCH = 64  # below that many rows the count passes read 8 rows a step
WIDE_CHUNK_ROWS = 128  # below WIDE_CHUNK_MAX_BATCH rows: a long-context row's keys in one step a round
WIDE_CHUNK_MAX_BATCH = (
    32  # the 32-row verify's decode VMEM has no room for the wide chunks
)
# DMA ring depths: a page or chunk step computes little, so several copies stay
# in flight (one HBM -> VMEM copy is ~0.9 us; a ring of two waits on each).
PAGE_SLOTS = 4  # index pages (scoring)
PAGE_SPLIT = (
    1  # copies an index page is fetched in (its subpages; > 1: more DMAs in flight)
)
SCORE_TILE_VREGS = (
    32  # f32 logits vregs one scoring product may produce (fewer, larger products)
)
KEY_SLOTS = 8  # key chunks (counting, step activity)
WIDE_BATCH = 64  # from this many rows: rings of 3 and 4 (the decode's VMEM plan)
# A row holds topk / group selected tokens a rank (64 over DCP32): with at most
# this many local attention steps per row nearly every step holds one, so the
# step activity marks them all instead of scanning the keys.
ACTIVITY_MIN_STEPS = 16


def _scope(name):
    """A named phase scope for XProf (KernelConfig.phase_scopes), else nothing."""
    import contextlib

    from sglang_tpu.k3_programs.kimi_k3.config import active

    config = active()
    return (
        jax.named_scope(name)
        if config is not None and config.phase_scopes
        else contextlib.nullcontext()
    )


def chunk_rows(batch: int, sequence_rows: int = 1) -> int:
    """Key rows a counting step reads (a step's overhead outweighs its rows; the
    wider chunk's ring needs VMEM the wider verifies lack: 32 rows, and 16 rows
    of eight-row sequences)."""
    narrow = batch >= WIDE_CHUNK_MAX_BATCH or (batch >= 16 and sequence_rows >= 8)
    return CHUNK_ROWS if narrow else WIDE_CHUNK_ROWS


def ring_slots(batch: int) -> tuple[int, int]:
    """(page ring, key ring) depths of a ``batch``-row selection."""
    if batch >= WIDE_BATCH:
        return min(PAGE_SLOTS, 3), min(KEY_SLOTS, 4)
    return deep_page_slots(batch) or PAGE_SLOTS, KEY_SLOTS


# Selections up to this many rows may take a deeper page ring
# (KernelConfig.dsa_page_slots): their decode VMEM has room for it.
DEEP_PAGE_MAX_BATCH = 8


def deep_page_slots(batch: int) -> int:
    """``KernelConfig.dsa_page_slots`` where it applies (``batch`` up to
    ``DEEP_PAGE_MAX_BATCH`` rows), else 0."""
    from sglang_tpu.k3_programs.kimi_k3.config import active

    slots = active().dsa_page_slots
    if slots and slots < 2:
        raise ValueError("dsa_page_slots is 0 (the default ring) or at least 2")
    return slots if batch <= DEEP_PAGE_MAX_BATCH else 0


def stage_slots() -> int:
    """Slots of the scoring loop's key stage ring (``KernelConfig.dsa_stage_slots``)."""
    from sglang_tpu.k3_programs.kimi_k3.config import active

    slots = active().dsa_stage_slots
    if slots < 2:
        raise ValueError("dsa_stage_slots is at least 2")
    return slots


# The resident-keys scoring (KernelConfig.dsa_resident_keys) holds one group
# of rows: selections of up to 8.
RESIDENT_MAX_BATCH = 8


def resident_keys(batch: int, key_rows: int, sequence_rows: int = 1) -> bool:
    """Whether a selection's scoring writes its keys straight into the count
    passes' chunks (``KernelConfig.dsa_resident_keys``): up to
    ``RESIDENT_MAX_BATCH`` rows whose key rows fit the buffer's two chunks
    (then every count pass reads them in place)."""
    from sglang_tpu.k3_programs.kimi_k3.config import active

    if not active().dsa_resident_keys or batch > RESIDENT_MAX_BATCH:
        return False
    chunk = min(chunk_rows(batch, sequence_rows), key_rows)
    return batch < WIDE_CHUNK_BATCH and key_rows <= 2 * chunk


def patch_loop() -> bool:
    """``KernelConfig.dsa_patch_loop``."""
    from sglang_tpu.k3_programs.kimi_k3.config import active

    return bool(active().dsa_patch_loop)


def early_plan() -> bool:
    """``KernelConfig.dsa_early_plan``."""
    from sglang_tpu.k3_programs.kimi_k3.config import active

    return bool(active().dsa_early_plan)


def live_activity() -> bool:
    """``KernelConfig.dsa_live_activity``."""
    from sglang_tpu.k3_programs.kimi_k3.config import active

    return bool(active().dsa_live_activity)


def live_activity_steps(longest, subpages: int, span_rows: int, steps: int):
    """The step activity entries a sequence's first row needs
    (``KernelConfig.dsa_live_activity``): the steps of the selection's
    longest row (``longest`` local pages) and one more, at most ``steps``.
    The attention reads a row's steps below its own page count, from its
    limit: the row's position (plain rows, below the selection's ``position
    + 1``) or, for a sequence of ``S`` cached verify rows, its first row's
    position ``+ S - 1``, at most ``S - 2`` tokens past the first row's
    selection limit: one page, so one step, more."""
    return jnp.minimum((longest * subpages + span_rows - 1) // span_rows + 1, steps)


def odd_stride() -> bool:
    """``KernelConfig.dsa_odd_stride``."""
    from sglang_tpu.k3_programs.kimi_k3.config import active

    return bool(active().dsa_odd_stride)


def group_stride(chunk: int) -> int:
    """Rows between two rows' chunks in the grouped count buffer with
    ``KernelConfig.dsa_odd_stride``: an odd number of 8-row tiles (``chunk``,
    or ``chunk + 8`` when ``chunk / 8`` is even). A key row's strided load of
    the group's 8 rows (``pl.ds(k, 8, stride)``) is then two VMEM loads of 4
    sublanes; 2 mod 4 tiles apart it is four loads, 0 mod 4 (e.g. 128 rows,
    the chunk of a 1M-context table) eight, each OR-ed into the vreg."""
    return chunk + 8 if chunk // 8 % 2 == 0 else chunk


def exchange_fill() -> bool:
    """``KernelConfig.dsa_exchange_fill``."""
    from sglang_tpu.k3_programs.kimi_k3.config import active

    return bool(active().dsa_exchange_fill)


def vector_patch() -> bool:
    """``KernelConfig.dsa_vector_patch``."""
    from sglang_tpu.k3_programs.kimi_k3.config import active

    return bool(active().dsa_vector_patch)


def skip_empty_subpages() -> bool:
    """``KernelConfig.dsa_skip_empty_subpages`` (it applies where a page is
    more than one product: sequences of 4+ rows)."""
    from sglang_tpu.k3_programs.kimi_k3.config import active

    return bool(active().dsa_skip_empty_subpages)


COUNT_ROWS = 16  # candidate sublanes of the count exchange
BINS = 16  # a round's digit values (DIGIT_BITS = 4)
# State rows (lanes: batch rows). _WINDOW: the seeded window's start - 2^19.
_PREFIX, _UPPER, _LOWER, _POSITION, _LIMIT, _KEY_ROWS, _WINDOW = range(7)
# Gather finish (KernelConfig.dsa_gather_finish): once every row's threshold bin
# holds at most GATHER_SLOTS keys over the group, each rank sends its keys in the
# bin (with their positions) and every rank finishes the rounds on them locally.
GATHER_SLOTS = 16
GATHER_MAX_BATCH = (
    8  # the 16-row verify's decode VMEM has no room for its exchange buffer
)
GATHER_FROM_ROUND = 3  # the last key round before the first check (16 bits resolved)


def select_rounds() -> int:
    """Key rounds of the selection (``KernelConfig.dsa_select_rounds``; 8: the
    exact top-k)."""
    from sglang_tpu.k3_programs.kimi_k3.config import active

    config = active()
    rounds = len(KEY_SHIFTS) if config is None else config.dsa_select_rounds
    if not 2 <= rounds <= len(KEY_SHIFTS):
        raise ValueError(f"dsa_select_rounds is 2 .. {len(KEY_SHIFTS)}")
    return rounds


# Widest bin-selection digit: 2^7 bins, a row's candidates on one vreg row.
MAX_DIGIT_BITS = 7
# Wide rounds send a row a sublane: at most the exchange's COUNT_ROWS sublanes.
WIDE_MAX_BATCH = 16


def digit_widths(batch: int, rounds: int | None = None) -> tuple[int, ...]:
    """Key bits resolved by each exchange round. The exact selection (8
    rounds) resolves ``DIGIT_BITS`` a round. Bin selection needs only the top
    ``DIGIT_BITS * rounds`` bits of the ``topk``-th key -- a prefix that does
    not depend on how the rounds split it -- so up to ``WIDE_MAX_BATCH`` rows
    it takes them in as few exchanges as digits of up to ``MAX_DIGIT_BITS``
    allow (``_key_round_wide``): a round's counting grows with its bins, but
    its exchange (a barrier over the DCP group) costs several times more."""
    rounds = select_rounds() if rounds is None else rounds
    if rounds == len(KEY_SHIFTS) or batch > WIDE_MAX_BATCH:
        return (DIGIT_BITS,) * rounds
    bits = DIGIT_BITS * rounds
    count = -(-bits // MAX_DIGIT_BITS)
    width, extra = divmod(bits, count)
    return tuple(width + 1 if i < extra else width for i in range(count))


# Seeded window (KernelConfig.dsa_seeded_window), in the 20-bit bin selection
# of up to WIDE_MAX_BATCH rows (digit widths 7, 7, 6). Keys as unsigned bits
# u = key ^ INT_MIN: the first round counts 63 coarse thresholds c << 26 (c =
# 1 .. 63) and 64 fine ones F + k << 19 (k = 0 .. 63) from a row's window
# start F (its centre - 32 << 19, 2^12-aligned, inside [2^19, 2^32 - 2^25]).
# A key's digit -- the thresholds at or below it -- is u >> 26 plus its fine
# count, so the candidate counts are the counts at the sorted thresholds and
# the round's digit names the bin between two of them that holds the
# topk-th key. When every active row's bin is at most 2^19 wide one 7-bit
# round at shift 12 resolves the 20-bit prefix (two exchanges); otherwise
# rounds at shifts 19 and 12 do (three; every bin is at most 2^26 wide). The
# prefix is the largest 20-bit p with count(u >= p << 12) >= topk either way.
WINDOW_WIDTHS = (7, 7, 6)
COARSE_SHIFT = 26
FINE_SHIFT = 19
FINE_THRESHOLDS = 64
# A centre's window start - 2^19 stays in [INT_MIN, 2^31 - 2^25 - 2^19]:
# centres clamp to [INT_MIN + 2^19 + 2^24, 2^31 - 2^24] (multiples of 2^19).
CENTRE_LOW = INT_MIN + (1 << FINE_SHIFT) + (1 << 24)
CENTRE_HIGH = (1 << 31) - (1 << 24)


def seeded_window(batch: int, rounds: int | None = None) -> bool:
    """Whether a ``batch``-row selection takes the seeded window
    (``KernelConfig.dsa_seeded_window`` with the (7, 7, 6) bin selection)."""
    from sglang_tpu.k3_programs.kimi_k3.config import active

    config = active()
    return bool(
        config is not None
        and config.dsa_seeded_window
        and digit_widths(batch, rounds) == WINDOW_WIDTHS
    )


def window_start(centre):
    """A row's window start - 2^19 (signed key space) from its centre (any
    int32; scalar or array): ``centre`` without its low 12 bits, clamped,
    less 32 fine steps and one."""
    centre = jnp.clip(centre & jnp.int32(-4096), CENTRE_LOW, CENTRE_HIGH)
    return centre - jnp.int32((1 << 24) + (1 << FINE_SHIFT))


def window_digit(key, start):
    """The seeded round's digit of a key (signed, any shape): the coarse
    thresholds at or below it, ``u >> 26`` (``key >> 26`` + 32), plus the fine
    ones, ``clamp(key, start, start + 65 << 19 - 1) - start >> 19`` with
    ``start`` the window start - 2^19 (no int32 overflow: ``window_start``)."""
    span = ((FINE_THRESHOLDS + 1) << FINE_SHIFT) - 1
    coarse = (key >> COARSE_SHIFT) + 32
    fine = (jnp.clip(key, start, start + span) - start) >> FINE_SHIFT
    return coarse + fine


def window_thresholds(start, lane):
    """The seeded round's sorted thresholds (signed): lane ``j`` (``lane`` an
    iota, ``start`` the rows' window starts - 2^19 broadcastable against it)
    holds the ``(j + 1)``-th smallest of the coarse and fine thresholds, lane
    127 ``INT_MIN`` (2^32: the top bin's end). With ``a`` coarse thresholds
    below the window and ``f`` fine ones below the next coarse one ``e``:
    lanes ``< a`` coarse, ``a .. a + f - 1`` fine, ``a + f`` ``e``, then the
    other fine ones up to lane ``a + 64``, then coarse."""
    w = start + jnp.int32(1 << FINE_SHIFT)  # the first fine threshold
    a = ((w - 1) >> COARSE_SHIFT) + 32  # coarse thresholds below it, 0 .. 63
    e = (a - 31) << COARSE_SHIFT  # coarse threshold a + 1 (a = 63: INT_MIN)
    f = jnp.where(
        a == 63,
        FINE_THRESHOLDS,
        jnp.minimum((e - w + ((1 << FINE_SHIFT) - 1)) >> FINE_SHIFT, FINE_THRESHOLDS),
    )
    return jnp.where(
        lane < a,
        (lane - 31) << COARSE_SHIFT,
        jnp.where(
            lane < a + f,
            w + ((lane - a) << FINE_SHIFT),
            jnp.where(
                lane == a + f,
                e,
                jnp.where(
                    lane <= a + FINE_THRESHOLDS,
                    w + ((lane - a - 1) << FINE_SHIFT),
                    (lane - 95) << COARSE_SHIFT,
                ),
            ),
        ),
    )


def gather_centres(centres, slots, sequence_rows):
    """The decode kernel's window centres ``[L * B]`` (MLA layer ``m``'s row
    ``b`` at ``m B + b``) from the slot array ``centres [S, L, R]``: row ``b``
    reads slot ``slots[b]``, row ``b % sequence_rows`` of its request."""
    rows = jnp.arange(slots.shape[0]) % sequence_rows
    return centres[slots, :, rows].T.reshape(-1)


def scatter_centres(centres, slots, sequence_rows, new):
    """``gather_centres``' inverse for the kernel's next centres ``new``: every
    row's into its slot, except the null slot 0's (padding rows may share it;
    dropping their writes keeps the array the same on every rank)."""
    rows = jnp.arange(slots.shape[0]) % sequence_rows
    target = jnp.where(slots != 0, slots, centres.shape[0])
    return centres.at[target, :, rows].set(
        new.reshape(centres.shape[1], slots.shape[0]).T, mode="drop"
    )


CENTRE_ROWS = 8  # rows of a slot's centres (DecodeOps.VERIFY_ROWS)


def centres_slot_slice(batch: int, sequence_rows: int) -> bool:
    """``KernelConfig.dsa_centres_slot_slice`` applies: a one-request step of
    a slot's ``CENTRE_ROWS`` rows (a verify's rows share their slot; plain
    one-row steps keep the per-row gather). Its centres travel row-major: row
    ``b``'s MLA layer ``m`` at ``b L + m``, as the slot array keeps them."""
    from sglang_tpu.k3_programs.kimi_k3.config import active

    config = active()
    return bool(
        config is not None
        and config.dsa_centres_slot_slice
        and sequence_rows == batch == CENTRE_ROWS
    )


def gather_centres_slot(centres, slot):
    """``gather_centres`` of one request in slot ``slot`` (its ``R`` rows the
    slot's), row-major (``centres_slot_slice``): row ``b``'s MLA layer ``m``
    at ``b L + m``."""
    return jax.lax.dynamic_index_in_dim(centres, slot, 0, keepdims=False).T.reshape(-1)


def scatter_centres_slot(centres, slot, new):
    """``scatter_centres`` of one request's row-major centres ``new``: its
    ``[L, R]`` slice rewritten in place, unchanged for the null slot 0."""
    old = jax.lax.dynamic_index_in_dim(centres, slot, 0, keepdims=True)
    new = new.reshape(old.shape[2], old.shape[1]).T.reshape(old.shape)
    return jax.lax.dynamic_update_index_in_dim(
        centres, jnp.where(slot != 0, new, old), slot, 0
    )


def gather_finish(batch: int) -> bool:
    """Whether a ``batch``-row selection uses the gather finish."""
    from sglang_tpu.k3_programs.kimi_k3.config import active

    config = active()
    return bool(
        config is not None and config.dsa_gather_finish and batch <= GATHER_MAX_BATCH
    )


def gather_rows(batch: int) -> int:
    """Sublanes of a rank's candidates: row ``b``'s keys at sublane ``b``, lanes
    ``0 .. GATHER_SLOTS - 1``, their positions at lanes ``GATHER_SLOTS ..``."""
    return -(-batch // 8) * 8


def key_rows_for(pages: int, page_tokens: int, span: int = 1) -> int:
    """Rows of a row's keys in the keys scratch: ``pages`` local pages
    (rounded up to whole ``span``-page attention steps), 128 keys a row,
    in whole vregs."""
    rows = -(-pages // span) * span * page_tokens // LANES
    return -(-rows // 8) * 8


def _i32(value: int) -> int:
    """A Python int as the int32 of the same low 32 bits."""
    value &= 0xFFFFFFFF
    return value - (1 << 32) if value >= 1 << 31 else value


def selected(keys, positions, tau, p_tie):
    """The selection mask of keys at positions given a row's threshold."""
    return (keys > tau) | ((keys == tau) & (positions <= p_tie))


def _monotone(scores):
    """f32 -> int32 keys of the same order (``kimi_k3/dsa.monotone_key``)."""
    bits = jax.lax.bitcast_convert_type(scores, jnp.int32)
    return bits ^ ((bits >> 31) & jnp.int32(0x7FFFFFFF))


def _pow2(biased):
    """``2^(biased - 127)`` for an int32 biased exponent (UE8M0 byte)."""
    return jax.lax.bitcast_convert_type(biased << 23, jnp.float32)


def record_key(q32, k, w_col, biased_exp):
    """The key of one record (``k`` f32 ``[1, 128]`` fp8 values, its UE8M0
    byte ``biased_exp``) for a query (``q32`` f32 ``[32, 128]``, head weights
    ``w_col`` ``[32, 1]``): ``[1, LANES]`` (every lane)."""
    logits = jnp.sum(q32 * k, axis=1, keepdims=True)  # [32, 1]
    score = jnp.sum(jnp.maximum(logits, 0.0) * w_col, axis=0, keepdims=True)  # [1, 1]
    exp = jnp.full((1, LANES), biased_exp, jnp.int32)
    return _monotone(jnp.broadcast_to(score, (1, LANES)) * _pow2(exp))


def _row_scalar(vector, row):
    """Lane ``row`` of a ``[1, LANES]`` int32 vector as a scalar."""
    lane = jax.lax.broadcasted_iota(jnp.int32, vector.shape, 1)
    return jnp.sum(jnp.where(lane == row, vector, 0))


def _row_scalar_col(column, row):
    """Sublane ``row`` of a ``[rows, 1]`` int32 column as a scalar."""
    sub = jax.lax.broadcasted_iota(jnp.int32, column.shape, 0)
    return jnp.sum(jnp.where(sub == row, column, 0))


def _locate(starts_ref, step, batch):
    """``(row, step - starts[row])`` with ``row`` the last with ``starts[row] <= step``."""
    row = jnp.int32(0)
    for bit in range(max(batch - 1, 1).bit_length() - 1, -1, -1):
        candidate = jnp.minimum(row + (1 << bit), batch - 1)
        row = jnp.where(starts_ref[candidate] <= step, candidate, row)
    return row, step - starts_ref[row]


class IndexSelect:
    """The exact top-``topk`` index selection of ``batch`` decode rows over a
    DCP group, inside a Pallas kernel (every rank of the group runs it).

    Row ``b`` (``position_ref[b]`` its token's position) selects among
    positions ``0 .. position_ref[b]``: the pool tokens below its sequence's
    first position (``sequence_rows`` consecutive rows are one sequence's
    in-flight tokens) and the sequence's in-flight tokens up to its own, whose
    records (``new_k8_ref`` f32 ``[B, 128]`` fp8 values, ``new_exp_ref`` SMEM
    ``[B]`` UE8M0 bytes) are not in the pool yet.

    1. ``score``: each rank scores its own pages (one index page per step, a
       DMA ring) into keys, the monotone int32 of ``sum_h relu(q_h . k) w_h
       2^e``, ``INT_MIN`` past the row's tokens; in-flight tokens on its pages
       are scored from their records. Keys go to the HBM scratch ``keys``
       ``[B, pages * T / 128, 128]`` (row ``b``'s local page ``j`` at rows
       ``j T / 128 ..``).
    2. ``select``: the threshold ``tau``, the ``topk``-th largest key, by
       rounds over its bits, ``DIGIT_BITS`` a round: every rank counts its
       keys at or above ``CANDIDATES`` thresholds per row (full vregs, one
       compare and add each), the counts are summed over the group (remote
       copies into every peer's slot), and the largest threshold still
       reaching ``topk`` extends the prefix. When more keys tie at ``tau``
       than remain to take, rounds over the tied keys' positions find
       ``p_tie``, keeping the lowest positions. Rows with at most ``topk``
       tokens select everything (``tau = INT_MIN``, ``p_tie = -1``).

    ``tau`` / ``p_tie`` land in SMEM (``refs["tau"]``, ``refs["p_tie"]``); a
    local token is selected when ``selected(key, position, tau, p_tie)``.
    ``refs["own"][b]`` is 1 when row ``b``'s own token is selected (every
    rank computes the in-flight keys alike: ``in_flight``).
    """

    def __init__(
        self,
        *,
        pools,
        layer,
        table_ref,
        pages,
        page_tokens,
        group,
        owner,
        member,
        base,
        position_ref,
        new_exp_ref,
        batch,
        topk,
        refs,
        sequence_rows=1,
        global_pages=False,
        table_row=None,
        centres=None,
    ):
        # KernelConfig.dsa_seeded_window: ``(centres_in, centres_out, base)``,
        # SMEM refs holding row b's window centre at base + b (in: the previous
        # step's threshold; out: this step's, see _finish_tau); ``(..., base,
        # stride)``: at base + b * stride (KernelConfig.dsa_centres_slot_slice).
        self.centres = centres
        self.seeded = centres is not None and seeded_window(batch)
        self.pools, self.layer, self.table_ref, self.pages = (
            tuple(pools),
            layer,
            table_ref,
            pages,
        )
        self.T, self.group, self.owner, self.member, self.base = (
            page_tokens,
            group,
            owner,
            member,
            base,
        )
        self.position_ref, self.new_exp_ref, self.batch, self.topk = (
            position_ref,
            new_exp_ref,
            batch,
            topk,
        )
        self.refs, self.S, self.global_pages, self.table_row = (
            refs,
            sequence_rows,
            global_pages,
            table_row,
        )
        self.subpages = page_tokens // INDEX_SUBPAGE_TOKENS
        self._sent_rows = {}  # exchange slot -> sublanes of its last round's sends
        self.key_rows = refs["keys"].shape[1]  # >= pages * subpages, whole vregs
        self.page_slots, self.key_slots = (
            refs["page_buf"].shape[0],
            refs["key_buf"].shape[0],
        )
        self.chunk = refs["key_buf"].shape[
            1
        ]  # select_scratch: min(chunk_rows(batch), key_rows)
        # Below WIDE_CHUNK_BATCH rows the count passes read 8 rows a step (select_scratch).
        self.grouped = "group_buf" in refs
        self.groups = -(-batch // 8)
        self.gchunk = self.chunk if self.grouped else 0
        # Rows between two rows' chunks in the count buffer (group_stride).
        self.gstride = refs["group_buf"].shape[1] // 8 if self.grouped else 0
        if self.gstride not in (self.gchunk, group_stride(self.gchunk)):
            raise ValueError(
                "the count buffer's rows are chunk or group_stride rows apart"
            )
        self.group_rows = min(
            8, batch
        )  # rows a group holds (batches: 1, 2, 4 or multiples of 8)
        if self.grouped and batch > 8 and batch % 8:
            raise ValueError("grouped index selection: batch <= 8 or a multiple of 8")
        if batch > LANES or self.key_rows % 8 or batch % sequence_rows:
            raise ValueError(
                "index selection: batch <= 128, key rows in whole vregs, whole sequences"
            )
        self.stage_slots = refs["stage"].shape[0]
        # KernelConfig.dsa_resident_keys: the scoring writes key row j of row
        # r into the count chunks, slot j >= gchunk at r * gstride + j - its
        # chunk's first row (the count passes' _group_copy layout).
        self.resident = self.grouped and resident_keys(
            batch, self.key_rows, sequence_rows
        )
        self.second_start = min(self.gchunk, self.key_rows - self.gchunk)
        self._wait_fill = None  # KernelConfig.dsa_exchange_fill: the first wait's work

    # ------------------------------------------------------------------ plan
    def plan(self):
        """Per-row local page counts and the flat step starts (SMEM)."""
        refs, T, group = self.refs, self.T, self.group
        page_start, chunk_start = jnp.int32(0), jnp.int32(0)
        state = jnp.zeros((8, LANES), jnp.int32)
        lane = jax.lax.broadcasted_iota(jnp.int32, (8, LANES), 1)
        sub = jax.lax.broadcasted_iota(jnp.int32, (8, LANES), 0)
        seq_count = jnp.int32(0)
        counts = []
        for b in range(self.batch):
            limit = self.position_ref[b] + 1
            needed = (limit + T - 1) // T
            count = jnp.maximum(needed - self.owner + group - 1, 0) // group
            counts.append(count)
            refs["counts"][b] = count
            refs["chunk_starts"][b] = chunk_start
            chunk_start = (
                chunk_start + (count * self.subpages + self.chunk - 1) // self.chunk
            )
            state = jnp.where((lane == b) & (sub == _LIMIT), limit, state)
            state = jnp.where(
                (lane == b) & (sub == _KEY_ROWS), count * self.subpages, state
            )  # the row's local key rows
            state = jnp.where(
                (lane == b) & (sub == _LOWER), INT_MAX, state
            )  # no bin yet
            if self.seeded:
                centres_in, _, centre_base, *stride = self.centres
                stride = stride[0] if stride else 1
                state = jnp.where(
                    (lane == b) & (sub == _WINDOW),
                    window_start(centres_in[centre_base + b * stride]),
                    state,
                )
            # Scoring steps go by sequence (its rows share their pages): its
            # longest row's page count.
            seq_count = count if b % self.S == 0 else jnp.maximum(seq_count, count)
            if b % self.S == self.S - 1:
                refs["page_starts"][b // self.S] = page_start
                page_start = page_start + seq_count
        refs["page_starts"][self.batch // self.S] = page_start
        refs["chunk_starts"][self.batch] = chunk_start

        # Each key-chunk step's (row, chunk): the count passes and the step
        # activity read them instead of searching chunk_starts every step.
        def fill(b, carry):
            first = refs["chunk_starts"][b]

            def one(j, carry):
                refs["step_row"][first + j] = b
                refs["step_local"][first + j] = j
                return carry

            return jax.lax.fori_loop(0, refs["chunk_starts"][b + 1] - first, one, carry)

        jax.lax.fori_loop(0, self.batch, fill, 0)

        # Each scoring step's (sequence, local page), likewise.
        def fill_pages(seq, carry):
            first = refs["page_starts"][seq]

            def one(j, carry):
                refs["page_seq"][first + j] = seq
                refs["page_local"][first + j] = j
                return carry

            return jax.lax.fori_loop(
                0, refs["page_starts"][seq + 1] - first, one, carry
            )

        jax.lax.fori_loop(0, self.batch // self.S, fill_pages, 0)
        if self.grouped:
            # Grouped counting: each step reads a chunk of 8 rows' keys (its
            # group's longest row sets the chunk count).
            gstart = jnp.int32(0)
            for g in range(self.groups):
                rows = counts[8 * g : 8 * g + 8]
                longest = rows[0]
                for c in rows[1:]:
                    longest = jnp.maximum(longest, c)
                refs["group_rows"][g] = longest * self.subpages
                refs["gstep_starts"][g] = gstart
                gstart = (
                    gstart + (longest * self.subpages + self.gchunk - 1) // self.gchunk
                )
            refs["gstep_starts"][self.groups] = gstart

            def fill_groups(g, carry):
                first = refs["gstep_starts"][g]

                def one(j, carry):
                    refs["gstep_group"][first + j] = g
                    refs["gstep_local"][first + j] = j
                    return carry

                return jax.lax.fori_loop(
                    0, refs["gstep_starts"][g + 1] - first, one, carry
                )

            jax.lax.fori_loop(0, self.groups, fill_groups, 0)
        refs["state"][...] = state

    # ------------------------------------------------------------------ scoring
    def _w_col(self, w_t_ref, row):
        lane = jax.lax.broadcasted_iota(jnp.int32, w_t_ref.shape, 1)
        return jnp.sum(
            jnp.where(lane == row, w_t_ref[...], 0.0), axis=1, keepdims=True
        )  # [32, 1]

    def in_flight(self, query, w_t_ref, new_k8_ref):
        """``refs["in_flight"][b, n]``: the key of row ``b``'s sequence's
        in-flight token ``n`` (rows ``b - b % S + n``, up to ``b``) under row
        ``b``'s query, ``INT_MIN`` past its own."""
        lane = jax.lax.broadcasted_iota(jnp.int32, (1, LANES), 1)
        for b in range(self.batch):
            first, r = b - b % self.S, b % self.S
            q32 = query(b).astype(jnp.float32)
            w_col = self._w_col(w_t_ref, b)
            keys = jnp.full((1, LANES), INT_MIN, jnp.int32)
            for n in range(r + 1):
                key = record_key(
                    q32,
                    new_k8_ref[first + n : first + n + 1, :],
                    w_col,
                    self.new_exp_ref[first + n],
                )
                keys = jnp.where(lane == n, key, keys)
            self.refs["in_flight"][b : b + 1, :] = keys

    def _block(self, row, local):
        entry = local * self.group + self.member if self.global_pages else local
        if self.table_row is not None:
            row = self.table_row(row)
        return self.table_ref[row * self.pages + entry]

    def _page_copy(self, step):
        from jax.experimental.pallas import tpu as pltpu

        seq, local = self.refs["page_seq"][step], self.refs["page_local"][step]
        slot = step % self.page_slots
        block = self._block(seq * self.S, local)
        rows = self.refs["page_buf"].shape[1] // PAGE_SPLIT

        for index, pool in enumerate(self.pools):

            @pl_when(self.layer == index if len(self.pools) > 1 else True)
            def start(pool=pool):
                for part in range(PAGE_SPLIT):  # one wait covers every part's bytes
                    at = pl_ds(part * rows, rows)
                    pltpu.make_async_copy(
                        pool.at[block] if PAGE_SPLIT == 1 else pool.at[block, at],
                        self.refs["page_buf"].at[slot]
                        if PAGE_SPLIT == 1
                        else self.refs["page_buf"].at[slot, at],
                        self.refs["page_sems"].at[slot],
                    ).start()

    def _wait_page(self, step):
        from jax.experimental.pallas import tpu as pltpu

        buf = self.refs["page_buf"].at[step % self.page_slots]
        pltpu.make_async_copy(
            buf, buf, self.refs["page_sems"].at[step % self.page_slots]
        ).wait()

    def _stage_copy(self, slot, row=0, local=0):
        from jax.experimental.pallas import tpu as pltpu

        return pltpu.make_async_copy(
            self.refs["stage"].at[slot],
            self.refs["keys"].at[
                pl_ds(row, self.S), pl_ds(local * self.subpages, self.subpages)
            ],
            self.refs["stage_sems"].at[slot],
        )

    def start_pages(self):
        """The scoring ring's first index-page copies (after ``plan``; they
        need neither the queries nor the in-flight keys)."""
        total = self.refs["page_starts"][self.batch // self.S]
        if deep_page_slots(self.batch):
            # The ring's first copies from one loop (the issue code once).
            def first_copies(step, carry):
                self._page_copy(step)
                return carry

            jax.lax.fori_loop(
                0, jnp.minimum(total, self.page_slots - 1), first_copies, 0
            )
        else:
            for step in range(self.page_slots - 1):
                pl_when(step < total)(lambda step=step: self._page_copy(step))

    def score(self, query, w_t_ref, query_rows=None, pages_started=False, during=None):
        """``query(row)``: the row's fp8 ``[32, 128]`` index query heads
        (``row`` traced or not); ``query_rows(first)``: the ``S`` rows of the
        sequence starting at row ``first`` as one ``[S * 32, 128]`` block
        (default: ``query``'s, concatenated); ``w_t_ref`` f32 ``[32, 128]``
        head weights (column ``b``: row ``b``); after ``in_flight``. A
        sequence's rows share its pages: each page is copied and scored once
        for all of them (one ``[S * 32, 128] x [128, 128]`` product a subpage).
        ``pages_started``: ``start_pages`` already ran. ``during`` ``(k,
        fn)``: ``fn()`` once, at the start of page step ``k`` (after the
        steps, when there are no more than ``k``)."""
        refs, T, S = self.refs, self.T, self.S
        sequences = self.batch // S
        if query_rows is None:

            def query_rows(first):
                if S > 1:
                    return jnp.concatenate([query(first + r) for r in range(S)], axis=0)
                return query(first)

        total = refs["page_starts"][sequences]
        stages, resident = self.stage_slots, self.resident
        if not pages_started:
            self.start_pages()
        lane_row = jax.lax.broadcasted_iota(jnp.int32, (1, LANES), 1)

        def page_step(step, carry):
            if during is not None:
                pl_when(step == during[0])(during[1])
            seq, local = refs["page_seq"][step], refs["page_local"][step]
            first_row = seq * S
            slot, stage = step % self.page_slots, step % stages
            self._wait_page(step)
            pl_when(step + self.page_slots - 1 < total)(
                lambda: self._page_copy(step + self.page_slots - 1)
            )
            if resident:
                # The page's key rows j0 .. in the count chunks (row r of the
                # sequence at base + r * gstride); no stage ring.
                gchunk, gstride, j0 = self.gchunk, self.gstride, local * self.subpages
                if self.key_rows > gchunk:
                    second = (j0 >= gchunk).astype(jnp.int32)
                    held = refs["group_buf"].at[second]
                    base = first_row * gstride + j0 - second * self.second_start
                else:
                    held, base = refs["group_buf"].at[0], first_row * gstride + j0

                def put(r, sub, key):
                    held[pl_ds(base + r * gstride + sub, 1), :] = key

                def get(r, sub):
                    return held[pl_ds(base + r * gstride + sub, 1), :]

                # The rows' key row ``sub`` as one [S, LANES] block (put's stride).
                def rows_at(sub):
                    if S == 1:
                        return pl_ds(base + sub, 1)
                    from jax.experimental import pallas as pl

                    return pl.ds(base + sub, S, stride=gstride)

                def put_rows(sub, rows):
                    held[rows_at(sub), :] = rows

                def get_rows(sub):
                    return held[rows_at(sub), :]

            else:
                pl_when(step >= stages)(lambda: self._stage_copy(stage).wait())

                def put(r, sub, key):
                    refs["stage"][stage, r, pl_ds(sub, 1), :] = key

                def get(r, sub):
                    return refs["stage"][stage, r, pl_ds(sub, 1), :]

                def put_rows(sub, rows):
                    for r in range(S):
                        put(r, sub, rows[r : r + 1])

                def get_page(r):  # row r's page: [subpages, LANES]
                    return refs["stage"][stage, r]

                def put_page(r, page):
                    refs["stage"][stage, r] = page

            # A product per as many subpages as keep its logits ([S * 32, tokens]
            # f32) within 32 vregs: each product is mostly MXU latency, so fewer
            # and larger ones -- the whole page up to two rows a sequence, two
            # subpages at four, one at eight.
            per = max(
                1,
                min(
                    self.subpages,
                    SCORE_TILE_VREGS * 1024 // (S * 32 * INDEX_SUBPAGE_TOKENS),
                ),
            )
            parts = [
                tuple(range(i, min(i + per, self.subpages)))
                for i in range(0, self.subpages, per)
            ]
            # KernelConfig.dsa_skip_empty_subpages (pages of several equal parts):
            # the parts' operands are loaded inside each branch.
            skip = (
                skip_empty_subpages()
                and len(parts) > 1
                and len(set(map(len, parts))) == 1
                and per & (per - 1) == 0
            )
            q = None if skip else query_rows(first_row)  # [S * 32, 128] fp8
            if S > 1:
                # The rows' head weights, lane-broadcast once a sequence (its
                # first page) rather than reduced out of w_t every page.
                @pl_when(local == 0)
                def _():
                    for r in range(S):
                        refs["w_rows"][r] = jnp.broadcast_to(
                            self._w_col(w_t_ref, first_row + r), (32, LANES)
                        )

                def head_weights():
                    return [refs["w_rows"][r] for r in range(S)]

            else:

                def head_weights():
                    return [self._w_col(w_t_ref, first_row)]

            w_cols = None if skip else head_weights()

            def row_limits():
                return [self.position_ref[first_row + r] + 1 for r in range(S)]

            # (The skip's branches read the limits where they use them: fewer
            # scalars live across the branches.)
            limits = None if skip else row_limits()
            first = (local * self.group + self.owner) * T  # the page's first position

            def subpage_keys(sp):
                raw = refs["page_buf"][
                    slot, pl_ds(sp * INDEX_SUBPAGE_ROWS, 32)
                ]  # [32, 4, 128] u8
                return jax.lax.bitcast_convert_type(
                    raw.reshape(INDEX_SUBPAGE_TOKENS, 128), jnp.float8_e4m3fn
                )

            def subpage_scale(sp):
                return _pow2(
                    refs["page_buf"][slot, sp * INDEX_SUBPAGE_ROWS + 32].astype(
                        jnp.int32
                    )[0:1]
                )

            def score_part(part, q, w_cols, limits):  # its subpages: static or traced
                k8 = (
                    jnp.concatenate([subpage_keys(sp) for sp in part], axis=0)
                    if len(part) > 1
                    else subpage_keys(part[0])
                )
                logits = jax.lax.dot_general(
                    q, k8, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )  # [S * 32 heads, tokens]
                scales = [subpage_scale(sp) for sp in part]
                for r in range(S):
                    heads = logits[r * 32 : (r + 1) * 32]
                    w = w_cols[r]
                    if (
                        S > 1 and heads.shape[1] > LANES
                    ):  # whole-page product: the lanes repeat
                        w = jnp.concatenate([w] * (heads.shape[1] // LANES), axis=1)
                    score = jnp.sum(
                        jnp.maximum(heads, 0.0) * w, axis=0, keepdims=True
                    )  # [1, tokens]
                    for i, sp in enumerate(part):
                        position = first + sp * INDEX_SUBPAGE_TOKENS + lane_row
                        piece = score[
                            :, i * INDEX_SUBPAGE_TOKENS : (i + 1) * INDEX_SUBPAGE_TOKENS
                        ]
                        key = jnp.where(
                            position < limits[r], _monotone(piece * scales[i]), INT_MIN
                        )
                        put(r, sp, key)

            def in_flight_page():
                # The sequence's in-flight tokens span at most two pages: one
                # test skips every row's patch on the others.
                return (self.position_ref[first_row] < first + T) & (
                    self.position_ref[first_row + S - 1] >= first
                )

            def patch_rows():
                if vector_patch():
                    self._patch_vector(
                        first_row,
                        first,
                        rows=(get_rows, put_rows) if resident else None,
                        pages=None if resident else (get_page, put_page),
                    )
                    return
                if patch_loop():
                    self._patch_tokens(first_row, first, get, put)
                    return
                for r in range(S):
                    self._patch_in_flight(first_row + r, first, r, get, put)

            if skip:
                # A page holding in-flight tokens (the sequence's last page
                # among them) scores only its parts below the sequence's last
                # position, one loop over them; the parts past it hold INT_MIN
                # keys (the products' masked value there). Other pages keep the
                # straight-line parts.
                pages_in_flight = in_flight_page()

                @pl_when(jnp.logical_not(pages_in_flight))
                def whole_page():
                    q, w_cols = query_rows(first_row), head_weights()
                    limits = row_limits()
                    for part in parts:
                        score_part(part, q, w_cols, limits)

                @pl_when(pages_in_flight)
                def page_in_flight():
                    limits = row_limits()
                    last = limits[0]
                    for limit in limits[1:]:
                        last = jnp.maximum(last, limit)
                    width = per * INDEX_SUBPAGE_TOKENS  # a power of two
                    live = jnp.minimum(
                        (jnp.maximum(last - first, 0) + width - 1)
                        >> (width.bit_length() - 1),
                        len(parts),
                    )

                    def live_part(p, carry):
                        score_part(
                            tuple(p * per + i for i in range(per)),
                            query_rows(first_row),
                            head_weights(),
                            row_limits(),
                        )
                        return carry

                    def empty_part(p, carry):
                        empty = jnp.full((S, LANES), INT_MIN, jnp.int32)
                        for i in range(per):
                            put_rows(p * per + i, empty)
                        return carry

                    jax.lax.fori_loop(0, live, live_part, 0)
                    jax.lax.fori_loop(live, len(parts), empty_part, 0)
                    patch_rows()

            else:
                for part in parts:
                    score_part(part, q, w_cols, limits)
                if vector_patch():
                    # A loop of zero or one trip (its count read at run time)
                    # rather than a branch: the compiler if-converts a branch
                    # of straight-line code into the page body, which would run
                    # the predicated patch on every page.
                    def patch_trip(_, carry):
                        patch_rows()
                        return carry

                    jax.lax.fori_loop(
                        0, in_flight_page().astype(jnp.int32), patch_trip, 0
                    )
                else:
                    pl_when(in_flight_page())(patch_rows)

            if not resident:
                self._stage_copy(stage, first_row, local).start()
            return carry

        jax.lax.fori_loop(0, total, page_step, 0)
        if during is not None:
            pl_when(total <= during[0])(during[1])
        if resident:
            self._keys_out(start=True)
            return
        if stages > 2:

            def drain(step, carry):
                self._stage_copy(step % stages).wait()
                return carry

            jax.lax.fori_loop(jnp.maximum(total - stages, 0), total, drain, 0)
            return
        for back in (1, 2):
            pl_when(total >= back)(
                lambda back=back: self._stage_copy((total - back) % 2).wait()
            )

    def _keys_out(self, start):
        """The resident chunks into the HBM keys scratch (``start``: start the
        copies, else wait for them), one copy a row and chunk: slot 0 holds key
        rows ``0 .. gchunk - 1``; slot 1, when a row has more, rows ``gchunk ..
        key_rows - 1`` at its last ``second_start`` rows."""
        from jax.experimental.pallas import tpu as pltpu

        refs, chunk, rows = self.refs, self.gchunk, self.second_start
        stride = self.gstride
        held, sems = refs["group_buf"], refs["group_sems"]
        if not start:
            first = held.at[0, pl_ds(0, self.batch * chunk)]
            pltpu.make_async_copy(first, first, sems.at[0]).wait()
            if self.key_rows > chunk:
                rest = held.at[1, pl_ds(0, self.batch * rows)]
                pl_when(refs["group_rows"][0] > chunk)(
                    lambda: pltpu.make_async_copy(rest, rest, sems.at[1]).wait()
                )
            return
        for r in range(self.batch):
            pltpu.make_async_copy(
                held.at[0, pl_ds(r * stride, chunk)],
                refs["keys"].at[r, pl_ds(0, chunk)],
                sems.at[0],
            ).start()
        if self.key_rows > chunk:

            @pl_when(refs["group_rows"][0] > chunk)
            def rest():
                for r in range(self.batch):
                    pltpu.make_async_copy(
                        held.at[1, pl_ds(r * stride + chunk - rows, rows)],
                        refs["keys"].at[r, pl_ds(chunk, rows)],
                        sems.at[1],
                    ).start()

    def _patch_in_flight(self, row, first, stage_row, get, put):
        """Keys of the row's sequence's in-flight tokens (up to its own) that
        fall on this page, from ``refs["in_flight"]`` (``get(stage_row, sub)``
        / ``put(stage_row, sub, key)``: the page's key row ``sub`` of the row)."""
        refs, S = self.refs, self.S
        seq_first = row - row % S if S > 1 else row
        lane_row = jax.lax.broadcasted_iota(jnp.int32, (1, LANES), 1)
        lo, hi = first, first + self.T

        @pl_when((self.position_ref[seq_first] < hi) & (self.position_ref[row] >= lo))
        def patch():
            table = refs["in_flight"][pl_ds(row, 1), :]  # [1, LANES]
            for n in range(S):
                token_row = seq_first + n
                position = self.position_ref[token_row]

                @pl_when((token_row <= row) & (position >= lo) & (position < hi))
                def one(n=n, position=position):
                    key = jnp.full((1, LANES), _row_scalar(table, n), jnp.int32)
                    offset = position - lo
                    sub = offset // INDEX_SUBPAGE_TOKENS
                    put(
                        stage_row,
                        sub,
                        jnp.where(
                            lane_row == offset % INDEX_SUBPAGE_TOKENS,
                            key,
                            get(stage_row, sub),
                        ),
                    )

    def _patch_tokens(self, first_row, first, get, put):
        """``_patch_in_flight`` for every row of the sequence starting at
        ``first_row`` in one loop over its in-flight tokens
        (``KernelConfig.dsa_patch_loop``): token ``n`` on this page updates
        rows ``n ..`` (each row's tokens in the same order, so the same keys)."""
        refs, S = self.refs, self.S
        lane = jax.lax.broadcasted_iota(jnp.int32, (1, LANES), 1)

        def token(n, carry):
            position = self.position_ref[first_row + n]

            @pl_when((position >= first) & (position < first + self.T))
            def on_page():
                offset = position - first
                sub = offset // INDEX_SUBPAGE_TOKENS
                hit = lane == offset % INDEX_SUBPAGE_TOKENS
                for r in range(S):
                    table = refs["in_flight"][pl_ds(first_row + r, 1), :]
                    key = jnp.broadcast_to(
                        jnp.sum(jnp.where(lane == n, table, 0), axis=1, keepdims=True),
                        (1, LANES),
                    )  # row r's key of token n
                    put(r, sub, jnp.where(hit & (n <= r), key, get(r, sub)))

            return carry

        jax.lax.fori_loop(0, S, token, 0)

    def _patch_vector(self, first_row, first, rows=None, pages=None):
        """``_patch_tokens`` without lane sums (``KernelConfig.dsa_vector_patch``):
        the sequence's rows' in-flight keys ``[S, LANES]`` (row ``r``'s key of
        token ``n`` at lane ``n``) rotated so that lane ``n`` lands on token
        ``n``'s lane give the token's keys for every row at once; they replace
        the key at its page offset in rows ``n ..`` (tokens in order, so each
        row takes the same keys as ``_patch_tokens``, whatever the positions;
        a token off the page matches no offset). ``rows = (get, put)``: the
        rows' key row ``sub`` of the page as one ``[S, LANES]`` block
        (``get(sub)``, ``put(sub, block)``; the resident chunks); ``pages =
        (get, put)``: row ``r``'s page as one ``[subpages, LANES]`` block
        (``get(r)``, ``put(r, block)``; the stage ring). Every key row of the
        page is loaded and stored once."""
        from jax.experimental.pallas import tpu as pltpu

        refs, S = self.refs, self.S
        if S % 8 == 0:
            table = refs["in_flight"][pl_ds(pl_multiple_of(first_row, 8), S), :]
        else:
            parts = [refs["in_flight"][pl_ds(first_row + r, 1), :] for r in range(S)]
            table = jnp.concatenate(parts, axis=0) if S > 1 else parts[0]
        tokens = []  # (page offset, keys [S, LANES] with token n's at offset % 128)
        for n in range(S):
            offset = self.position_ref[first_row + n] - first
            tokens.append((offset, pltpu.roll(table, (offset - n) & (LANES - 1), 1)))
        if rows is not None:
            get, put = rows
            sub = jax.lax.broadcasted_iota(jnp.int32, (S, LANES), 0)
            lane = jax.lax.broadcasted_iota(jnp.int32, (S, LANES), 1)
            for sp in range(self.subpages):
                at = lane + sp * INDEX_SUBPAGE_TOKENS  # the block's page offsets
                block = get(sp)
                for n, (offset, moved) in enumerate(tokens):
                    block = jnp.where((at == offset) & (sub >= n), moved, block)
                put(sp, block)
            return
        get, put = pages
        shape = (self.subpages, LANES)
        at = jax.lax.broadcasted_iota(jnp.int32, shape, 0) * INDEX_SUBPAGE_TOKENS
        at = at + jax.lax.broadcasted_iota(jnp.int32, shape, 1)  # page offsets
        for r in range(S):
            block = get(r)
            for offset, moved in tokens[: r + 1]:
                block = jnp.where(
                    at == offset, jnp.broadcast_to(moved[r : r + 1], shape), block
                )
            put(r, block)

    # ------------------------------------------------------------------ selection
    def _chunk_copy(self, step):
        from jax.experimental.pallas import tpu as pltpu

        row, local = self.refs["step_row"][step], self.refs["step_local"][step]
        start = jnp.minimum(local * self.chunk, self.key_rows - self.chunk)
        pltpu.make_async_copy(
            self.refs["keys"].at[row, pl_ds(start, self.chunk)],
            self.refs["key_buf"].at[step % self.key_slots],
            self.refs["key_sems"].at[step % self.key_slots],
        ).start()

    def _wait_chunk(self, step):
        from jax.experimental.pallas import tpu as pltpu

        buf = self.refs["key_buf"].at[step % self.key_slots]
        pltpu.make_async_copy(
            buf, buf, self.refs["key_sems"].at[step % self.key_slots]
        ).wait()

    def _loads(self, first):
        """Whether a key pass copies its chunks: always the selection's first
        pass; later passes only when the chunks outnumber the ring's slots
        (else each still holds its chunk, step ``s`` in slot ``s``)."""
        return True if first else self.refs["chunk_starts"][self.batch] > self.key_slots

    def _count(self, params_of, digits, prefix=False, first=False):
        """This rank's counts ``[COUNT_ROWS, LANES]`` (sublane ``j``: candidate
        ``j + 1``, lane ``b``: row ``b``) from a 16-bin histogram of its keys'
        digits: ``digits(params, key, position, valid) -> (digit, counted)``,
        ``digit`` in ``0 .. 15``, ``params = params_of(row)`` the row's SMEM
        scalars (``[8, 1]`` columns of 8 rows' scalars in a grouped pass). A
        key round's candidate ``j`` counts the digits above ``j``; a tie
        round's (``prefix``) the digits up to ``j`` (``first``: the
        selection's first pass). One digit a key, not a compare per candidate."""
        if self.grouped:
            return self._count_groups(params_of, digits, prefix, first)
        from jax.experimental import pallas as pl

        refs, chunk = self.refs, self.chunk
        assert chunk // 8 <= 16, (
            "8 unrolled vregs, then at most 8 a loop (a 4-bit field each)"
        )
        total = refs["chunk_starts"][self.batch]
        load = self._loads(first)
        refs["local"][...] = jnp.zeros((COUNT_ROWS, LANES), jnp.int32)
        for step in range(self.key_slots - 1):
            pl_when(load & (step < total))(lambda step=step: self._chunk_copy(step))
        sub8 = jax.lax.broadcasted_iota(jnp.int32, (8, LANES), 0)
        lane8 = jax.lax.broadcasted_iota(jnp.int32, (8, LANES), 1)
        lane16 = jax.lax.broadcasted_iota(jnp.int32, (COUNT_ROWS, LANES), 1)
        zeros = tuple(jnp.zeros((8, LANES), jnp.int32) for _ in range(BINS))

        def step_fn(step, bins):
            row, local = refs["step_row"][step], refs["step_local"][step]
            pl_when(load)(lambda: self._wait_chunk(step))
            pl_when(load & (step + self.key_slots - 1 < total))(
                lambda: self._chunk_copy(step + self.key_slots - 1)
            )
            start = jnp.minimum(local * chunk, self.key_rows - chunk)
            rows_valid = refs["counts"][row] * self.subpages
            bins = [jnp.where(local == 0, 0, a) for a in bins]
            params = params_of(row)

            # The step's histogram in two accumulators of eight 4-bit fields
            # (bins 0-7, 8-15; a field holds up to 15): the first 8 vregs
            # unrolled (they overlap the step's fixed work), the rest -- only
            # those holding the row's keys -- one a loop iteration.
            def vreg(v, carry):
                low, high = carry
                key = refs["key_buf"][
                    step % self.key_slots, pl_ds(pl.multiple_of(v * 8, 8), 8), :
                ]
                key_row = start + v * 8 + sub8
                valid = (key_row >= local * chunk) & (key_row < rows_valid)
                page = key_row // self.subpages
                position = (
                    (page * self.group + self.owner) * self.T
                    + (key_row % self.subpages) * INDEX_SUBPAGE_TOKENS
                    + lane8
                )
                digit, counted = digits(params, key, position, valid)
                one = jnp.where(
                    counted, jnp.left_shift(jnp.ones_like(digit), (digit & 7) << 2), 0
                )
                upper = digit >= 8
                return low + jnp.where(upper, 0, one), high + jnp.where(upper, one, 0)

            def unpack(bins, low, high):
                return [
                    bins[i]
                    + (
                        jax.lax.shift_right_logical(low if i < 8 else high, 4 * (i % 8))
                        & 15
                    )
                    for i in range(BINS)
                ]

            zero8 = jnp.zeros((8, LANES), jnp.int32)
            carry = (zero8, zero8)
            for v in range(min(8, chunk // 8)):
                carry = vreg(v, carry)
            bins = unpack(bins, *carry)
            if chunk // 8 > 8:
                end_v = (jnp.minimum(rows_valid, (local + 1) * chunk) - start + 7) // 8
                carry = jax.lax.fori_loop(
                    8, jnp.clip(end_v, 8, chunk // 8), vreg, (zero8, zero8)
                )
                bins = unpack(bins, *carry)
            last = local == (rows_valid + chunk - 1) // chunk - 1

            @pl_when(last)
            def column():
                # Bin sums -> candidate counts (suffix or prefix sums), stacked
                # into one [16, LANES] block, then a single lane reduction.
                sums = [
                    jnp.sum(a, axis=0, keepdims=True) for a in bins
                ]  # [1, LANES] each
                counts, running = [None] * CANDIDATES, None
                for j in range(CANDIDATES) if prefix else range(CANDIDATES - 1, -1, -1):
                    term = sums[j] if prefix else sums[j + 1]
                    running = term if running is None else running + term
                    counts[j] = running
                partial = jnp.concatenate(
                    counts + [jnp.zeros((COUNT_ROWS - CANDIDATES, LANES), jnp.int32)],
                    axis=0,
                )  # [16, LANES]
                total = jnp.sum(partial, axis=1, keepdims=True)  # [16, 1]
                refs["local"][...] = jnp.where(lane16 == row, total, refs["local"][...])

            return tuple(bins)

        jax.lax.fori_loop(0, total, step_fn, zeros)
        return refs["local"][...]

    def _group_loads(self, first, total):
        """Whether a grouped pass copies its chunks: the selection's first pass
        (unless the scoring left them resident: ``self.resident``); later
        passes only when the group steps outnumber the buffer's two slots."""
        if self.resident:
            return False
        return True if first else total > 2

    def _group_copy(self, step):
        """Group step ``step``'s chunk of its rows' keys into slot ``step % 2``
        (row ``r`` at slot rows ``[r * gstride, r * gstride + chunk)``)."""
        from jax.experimental.pallas import tpu as pltpu

        refs, chunk = self.refs, self.gchunk
        g, local = refs["gstep_group"][step], refs["gstep_local"][step]
        start = jnp.minimum(local * chunk, self.key_rows - chunk)
        for r in range(self.group_rows):
            pltpu.make_async_copy(
                refs["keys"].at[8 * g + r, pl_ds(start, chunk)],
                refs["group_buf"].at[step % 2, pl_ds(r * self.gstride, chunk)],
                refs["group_sems"].at[step % 2],
            ).start()

    def _group_wait(self, step):
        """All of the step's row copies (one wait for their bytes)."""
        from jax.experimental.pallas import tpu as pltpu

        buf = self.refs["group_buf"].at[
            step % 2, pl_ds(0, self.group_rows * self.gchunk)
        ]
        pltpu.make_async_copy(buf, buf, self.refs["group_sems"].at[step % 2]).wait()

    def _count_groups(self, params_of, digits, prefix, first=True):
        """``_count`` reading 8 rows a step: a vreg holds one key row of each of
        the group's rows (rows on sublanes), so a round is ~key rows / 8 steps
        per group instead of a step per row and chunk, and the rows' counts
        are 16 lane sums at the group's end. When the selection's group steps
        fit the buffer's two slots, later passes read the chunks the first
        pass copied (step ``s`` stays in slot ``s``)."""
        from jax.experimental import pallas as pl

        refs, chunk, batch = self.refs, self.gchunk, self.batch
        total = refs["gstep_starts"][self.groups]
        refs["local"][...] = jnp.zeros((COUNT_ROWS, LANES), jnp.int32)
        load = self._group_loads(first, total)
        if load is not False:
            pl_when(load & (total > 0))(lambda: self._group_copy(0))
        col = jax.lax.broadcasted_iota(jnp.int32, (8, 1), 0)
        sub8 = jax.lax.broadcasted_iota(jnp.int32, (8, LANES), 0)
        lane8 = jax.lax.broadcasted_iota(jnp.int32, (8, LANES), 1)
        zeros = tuple(jnp.zeros((8, LANES), jnp.int32) for _ in range(BINS))

        def column(values):
            """8 row scalars -> an ``[8, 1]`` column (row ``r`` at sublane ``r``)."""
            out = jnp.zeros((8, 1), values[0].dtype)
            for r, value in enumerate(values):
                out = jnp.where(col == r, value, out)
            return out

        def unpack(bins, low, high):
            return [
                bins[i]
                + (
                    jax.lax.shift_right_logical(low if i < 8 else high, 4 * (i % 8))
                    & 15
                )
                for i in range(BINS)
            ]

        def step_fn(step, bins):
            g, local = refs["gstep_group"][step], refs["gstep_local"][step]
            if load is not False:
                pl_when(load)(lambda: self._group_wait(step))
                pl_when(load & (step + 1 < total))(lambda: self._group_copy(step + 1))
            start = jnp.minimum(local * chunk, self.key_rows - chunk)
            bins = [jnp.where(local == 0, 0, a) for a in bins]
            rows = [jnp.minimum(8 * g + r, batch - 1) for r in range(8)]
            limit = column(
                [
                    jnp.where(
                        8 * g + r < batch, refs["counts"][rows[r]] * self.subpages, 0
                    )
                    for r in range(8)
                ]
            )  # [8, 1] each row's valid key rows
            params = tuple(
                jnp.broadcast_to(column(list(p)), (8, LANES))
                for p in zip(*(params_of(row) for row in rows))
            )
            limit = jnp.broadcast_to(limit, (8, LANES))
            first_row = (
                local * chunk - start
            )  # the chunk's first new key row in the slot
            end_row = jnp.minimum(refs["group_rows"][g], (local + 1) * chunk) - start
            slot = refs["group_buf"].at[step % 2]

            # Blocks of 8 key rows holding the group's keys; a key row of the 8
            # rows is one strided load (rows on sublanes). Two accumulators of
            # eight 4-bit fields (bins 0-7, 8-15), unpacked a block at a time.
            def block(b, bins):
                low = high = jnp.zeros((8, LANES), jnp.int32)
                for i in range(8):
                    k = pl.multiple_of(b * 8, 8) + i
                    key = slot[pl.ds(k, 8, stride=self.gstride), :]  # [8 rows, 128]
                    key_row = start + k
                    valid = (k >= first_row) & (key_row < limit)
                    page = key_row // self.subpages
                    position = (
                        (page * self.group + self.owner) * self.T
                        + (key_row % self.subpages) * INDEX_SUBPAGE_TOKENS
                        + lane8
                    )
                    digit, counted = digits(params, key, position, valid)
                    one = jnp.where(
                        counted,
                        jnp.left_shift(jnp.ones_like(digit), (digit & 7) << 2),
                        0,
                    )
                    upper = digit >= 8
                    low = low + jnp.where(upper, 0, one)
                    high = high + jnp.where(upper, one, 0)
                return tuple(unpack(bins, low, high))

            bins = list(
                jax.lax.fori_loop(
                    first_row // 8,
                    jnp.clip((end_row + 7) // 8, 0, chunk // 8),
                    block,
                    tuple(bins),
                )
            )
            last = local == (refs["group_rows"][g] + chunk - 1) // chunk - 1

            @pl_when(last)
            def finish():
                # Each bin's lane sums: a column of the rows' counts; candidate
                # counts as suffix (key rounds) or prefix (tie rounds) sums; each
                # column then to lanes 8 g .. 8 g + 7 of its candidate's sublane.
                sums = [jnp.sum(a, axis=1, keepdims=True) for a in bins]  # [8, 1] each
                counts, running = [None] * CANDIDATES, None
                for j in range(CANDIDATES) if prefix else range(CANDIDATES - 1, -1, -1):
                    term = sums[j] if prefix else sums[j + 1]
                    running = term if running is None else running + term
                    counts[j] = running
                place = lane8 == 8 * g + sub8
                rows_out = [
                    jnp.sum(jnp.where(place, c, 0), axis=0, keepdims=True)
                    for c in counts
                ]
                partial = jnp.concatenate(
                    rows_out + [jnp.zeros((COUNT_ROWS - CANDIDATES, LANES), jnp.int32)],
                    axis=0,
                )
                refs["local"][...] = refs["local"][...] + partial

            return tuple(bins)

        jax.lax.fori_loop(0, total, step_fn, zeros)
        return refs["local"][...]

    def _packing(self):
        """``(k, rows)``: a round sends its counts packed ``k`` candidates a
        sublane (candidate ``j``, row ``b`` at lane ``(j % k) B + b`` of
        sublane ``j // k``), ``rows`` sublanes in all (one at B8, the full
        ``COUNT_ROWS`` from 128 rows)."""
        k = max(1, LANES // self.batch)
        return k, -(-COUNT_ROWS // k)

    def _pack(self, local):
        """``[COUNT_ROWS, LANES]`` counts (sublane: candidate, lane: row) ->
        ``[rows, LANES]`` (``_packing``)."""
        k, rows = self._packing()
        if k == 1:
            return local
        lane = jax.lax.broadcasted_iota(jnp.int32, (1, LANES), 1)
        out = []
        for s in range(rows):
            row = jnp.zeros((1, LANES), jnp.int32)
            for i in range(k):
                j = s * k + i
                if j < COUNT_ROWS:
                    moved = pltpu_roll(local[j : j + 1], i * self.batch)
                    row = jnp.where(
                        (lane >= i * self.batch) & (lane < (i + 1) * self.batch),
                        moved,
                        row,
                    )
            out.append(row)
        return jnp.concatenate(out, axis=0) if rows > 1 else out[0]

    def _unpack(self, packed):
        """The inverse of ``_pack`` (lanes ``>= B`` zero)."""
        k, rows = self._packing()
        if k == 1:
            return packed
        lane = jax.lax.broadcasted_iota(jnp.int32, (1, LANES), 1)
        out = []
        for j in range(COUNT_ROWS):
            s, i = divmod(j, k)
            moved = pltpu_roll(packed[s : s + 1], (LANES - i * self.batch) % LANES)
            out.append(jnp.where(lane < self.batch, moved, 0))
        return jnp.concatenate(out, axis=0)

    def _sent(self, parity):
        """Wait for this rank's copies out of exchange slot ``parity`` (sent
        two rounds earlier: a round waits only for what it receives)."""
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu

        rows = self._packing()[1]
        if isinstance(
            parity, int
        ):  # wide rounds' slots (traced parities: 4-bit rounds)
            rows = self._sent_rows.get(parity, rows)
        others = self.refs["exchange"].at[
            parity, pl.ds(0, self.group - 1), pl.ds(0, rows)
        ]
        pltpu.make_async_copy(
            others, others, self.refs["exchange_sems"].at[0, parity]
        ).wait()

    def _all_reduce(self, local, parity, pending=False, in_exchange=None):
        """The counts summed over the group (``pending``: this slot's sends of
        two rounds earlier are still out; wait for them before rewriting it;
        ``in_exchange`` runs between the sends and the wait)."""
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu

        refs, group, member = self.refs, self.group, self.member
        _, rows = self._packing()
        if pending:
            self._sent(parity)
        if isinstance(parity, int):
            self._sent_rows[parity] = rows
        mine = refs["exchange"].at[parity, member, pl.ds(0, rows)]
        mine[...] = self._pack(local)
        for peer in range(group):

            @pl.when(peer != member)
            def send(peer=peer):
                pltpu.make_async_remote_copy(
                    mine,
                    mine,
                    refs["exchange_sems"].at[0, parity],
                    refs["exchange_sems"].at[1, parity],
                    device_id=(self.base + peer,),
                    device_id_type=pl.DeviceIdType.MESH,
                ).start()

        self._fill_wait()
        if in_exchange is not None:
            in_exchange()
        others = refs["exchange"].at[parity, pl.ds(0, group - 1), pl.ds(0, rows)]
        pltpu.make_async_copy(
            others, others, refs["exchange_sems"].at[1, parity]
        ).wait()
        total = jnp.sum(
            refs["exchange"][parity, :, pl.ds(0, rows)], axis=0
        )  # [rows, LANES]
        return self._unpack(total)  # [COUNT_ROWS, LANES]

    def _fill_wait(self):
        """The work queued for the first count exchange's wait
        (``KernelConfig.dsa_exchange_fill``), once its remote copies are in
        flight: the first exchange the trace reaches, which every path of the
        rounds runs (the first round is never conditional)."""
        fill, self._wait_fill = self._wait_fill, None
        if fill is not None:
            fill()

    def _row_scalars(self, state_row, name):
        """Lanes ``0 .. B - 1`` of state row ``state_row`` into SMEM
        ``refs[name]`` (one read per row a round, not per chunk step)."""
        vector = self.refs["state"][state_row : state_row + 1]
        for b in range(self.batch):
            self.refs[name][b] = _row_scalar(vector, b)

    def _key_digits(self, shift, width=DIGIT_BITS, positive=False):
        """A key round's ``digits`` (see ``_count``): candidate ``j``'s threshold is
        ``base + (j + 1) << shift``; a key's digit is ``(key - base) >> shift``, 15 for
        all above the round's range (``shift`` may be traced; ``positive``: a
        traced shift that is never 0)."""

        top = (1 << width) - 1

        def key_digits(params, key, position, valid):
            (base,) = params
            diff = key - base  # wraps only from 2^31 above base: far above the range
            if positive:
                digit = jnp.minimum(jax.lax.shift_right_logical(diff, shift), top)
            elif isinstance(shift, int):
                if shift:
                    digit = jnp.minimum(jax.lax.shift_right_logical(diff, shift), top)
                else:
                    digit = jnp.where(diff < 0, top, jnp.minimum(diff, top))
            else:
                q = jax.lax.shift_right_logical(diff, shift)
                digit = jnp.where(q < 0, top, jnp.minimum(q, top))
            return digit, valid & (key >= base)

        return key_digits

    def _key_update(self, total, shift):
        """Extend every row's prefix by the round's digit: the largest candidate
        whose count still reaches ``topk`` (``total`` [COUNT_ROWS, LANES])."""
        refs, topk = self.refs, self.topk
        cand = jax.lax.broadcasted_iota(jnp.int32, (COUNT_ROWS, LANES), 0)
        ge = ((total >= topk) & (cand < CANDIDATES)).astype(jnp.int32)
        digit = jnp.sum(ge, axis=0, keepdims=True)  # [1, LANES]
        upper = jnp.sum(jnp.where(cand == digit, total, 0), axis=0, keepdims=True)
        lower = jnp.sum(jnp.where(cand == digit - 1, total, 0), axis=0, keepdims=True)
        state = refs["state"]
        state[_PREFIX : _PREFIX + 1] = state[_PREFIX : _PREFIX + 1] + (
            digit << shift
        )  # wraps: unsigned bits
        state[_UPPER : _UPPER + 1] = jnp.where(
            digit < CANDIDATES, upper, state[_UPPER : _UPPER + 1]
        )
        state[_LOWER : _LOWER + 1] = jnp.where(
            digit >= 1, lower, state[_LOWER : _LOWER + 1]
        )

    def _tie_update(self, total, shift):
        """Extend every row's tie position floor by the round's digit."""
        refs, topk = self.refs, self.topk
        cand = jax.lax.broadcasted_iota(jnp.int32, (COUNT_ROWS, LANES), 0)
        need = topk - refs["state"][_UPPER : _UPPER + 1]
        below = ((total < need) & (cand < CANDIDATES)).astype(jnp.int32)
        digit = jnp.sum(below, axis=0, keepdims=True)
        refs["state"][_POSITION : _POSITION + 1] = refs["state"][
            _POSITION : _POSITION + 1
        ] + (digit << shift)

    def _key_round(self, shift, parity, pending, first, in_exchange=None):
        """One distributed key round (``shift`` / ``parity`` may be traced;
        ``in_exchange``: see ``_all_reduce``)."""
        refs = self.refs
        self._row_scalars(_PREFIX, "row_prefix")
        counts = self._count(
            lambda row: (refs["row_prefix"][row] ^ INT_MIN,),
            self._key_digits(shift),
            first=first,
        )
        total = self._all_reduce(
            counts, parity, pending=pending, in_exchange=in_exchange
        )
        self._key_update(total, shift)

    def _key_round_wide(self, shift, width, parity, pending, first, in_exchange=None):
        """A key round of a ``width``-bit digit (bin selection, up to
        ``WIDE_MAX_BATCH`` rows; ``digit_widths``). Counts travel transposed:
        ``[8 groups, LANES]`` with row ``b`` at sublane ``b`` and candidate
        ``j`` (keys at or above ``base + (j + 1) << shift``) at lane ``j``, so
        nothing is packed or unpacked and a row's digit is one lane sum."""
        bins = 1 << width
        counts = self._count_groups_wide(self._key_digits(shift, width), bins, first)
        total = self._exchange_wide(counts, parity, pending, in_exchange)
        self._wide_update(total, shift, bins - 1)

    def _exchange_wide(self, counts, parity, pending, in_exchange=None):
        """A wide round's counts ``[8 groups, LANES]`` summed over the group
        (``parity`` may be traced: then both slots' sends are of these rows;
        ``in_exchange``: see ``_all_reduce``)."""
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu

        refs, group, member = self.refs, self.group, self.member
        rows = 8 * self.groups
        if pending:
            self._sent(parity)
        if isinstance(parity, int):
            self._sent_rows[parity] = rows
        else:
            self._sent_rows[0] = self._sent_rows[1] = rows
        mine = refs["exchange"].at[parity, member, pl.ds(0, rows)]
        mine[...] = counts
        for peer in range(group):

            @pl.when(peer != member)
            def send(peer=peer):
                pltpu.make_async_remote_copy(
                    mine,
                    mine,
                    refs["exchange_sems"].at[0, parity],
                    refs["exchange_sems"].at[1, parity],
                    device_id=(self.base + peer,),
                    device_id_type=pl.DeviceIdType.MESH,
                ).start()

        self._fill_wait()
        if in_exchange is not None:
            with _scope("d3_hook"):
                in_exchange()
        others = refs["exchange"].at[parity, pl.ds(0, group - 1), pl.ds(0, rows)]
        with _scope("d3_wait"):
            pltpu.make_async_copy(
                others, others, refs["exchange_sems"].at[1, parity]
            ).wait()
        return jnp.sum(refs["exchange"][parity, :, pl.ds(0, rows)], axis=0)

    def _wide_update(self, total, shift, candidates):
        """Extend every row's prefix by a wide round's digit (``shift`` may be
        traced): the largest candidate whose count still reaches topk."""
        refs, topk = self.refs, self.topk
        lane = jax.lax.broadcasted_iota(jnp.int32, total.shape, 1)
        sub = jax.lax.broadcasted_iota(jnp.int32, total.shape, 0)
        digit = jnp.sum(
            ((total >= topk) & (lane < candidates)).astype(jnp.int32),
            axis=1,
            keepdims=True,
        )  # [rows, 1]
        upper = jnp.sum(jnp.where(lane == digit, total, 0), axis=1, keepdims=True)
        lower = jnp.sum(jnp.where(lane == digit - 1, total, 0), axis=1, keepdims=True)

        def to_lanes(column):  # [rows, 1] -> [1, LANES] (row b at lane b)
            return jnp.sum(jnp.where(sub == lane, column, 0), axis=0, keepdims=True)

        digit, upper, lower = to_lanes(digit), to_lanes(upper), to_lanes(lower)
        state = refs["state"]
        state[_PREFIX : _PREFIX + 1] = state[_PREFIX : _PREFIX + 1] + (
            digit << shift
        )  # wraps: unsigned bits
        state[_UPPER : _UPPER + 1] = jnp.where(
            digit < candidates, upper, state[_UPPER : _UPPER + 1]
        )
        state[_LOWER : _LOWER + 1] = jnp.where(
            digit >= 1, lower, state[_LOWER : _LOWER + 1]
        )

    def _window_update(self, total):
        """The seeded round's digit -> each row's bin ``[lo, hi)`` between two
        sorted thresholds (``window_thresholds``; ``lo`` ``INT_MIN`` below the
        first): the prefix becomes ``lo`` (2^12-aligned) and
        ``refs["window"][0]`` 1 when every active row's bin is at most 2^19
        wide (the same on every rank: summed counts, the same centres)."""
        refs, topk = self.refs, self.topk
        lane = jax.lax.broadcasted_iota(jnp.int32, total.shape, 1)
        sub = jax.lax.broadcasted_iota(jnp.int32, total.shape, 0)
        state = refs["state"]
        start = jnp.sum(
            jnp.where(sub == lane, state[_WINDOW : _WINDOW + 1], 0),
            axis=1,
            keepdims=True,
        )  # [rows, 1] row b's window start - 2^19
        thresholds = window_thresholds(start, lane)
        candidates = (1 << MAX_DIGIT_BITS) - 1
        digit = jnp.sum(
            ((total >= topk) & (lane < candidates)).astype(jnp.int32),
            axis=1,
            keepdims=True,
        )  # [rows, 1]
        lo = jnp.where(
            digit == 0,
            INT_MIN,
            jnp.sum(jnp.where(lane == digit - 1, thresholds, 0), axis=1, keepdims=True),
        )
        hi = jnp.sum(jnp.where(lane == digit, thresholds, 0), axis=1, keepdims=True)
        # The bin's width (lane 127's INT_MIN is 2^32: int32 differences wrap).
        fine = (hi - lo <= (1 << FINE_SHIFT)).astype(jnp.int32)
        upper = jnp.sum(jnp.where(lane == digit, total, 0), axis=1, keepdims=True)
        lower = jnp.sum(jnp.where(lane == digit - 1, total, 0), axis=1, keepdims=True)

        def to_lanes(column):  # [rows, 1] -> [1, LANES] (row b at lane b)
            return jnp.sum(jnp.where(sub == lane, column, 0), axis=0, keepdims=True)

        digit, lo, fine = to_lanes(digit), to_lanes(lo), to_lanes(fine)
        upper, lower = to_lanes(upper), to_lanes(lower)
        state[_PREFIX : _PREFIX + 1] = lo ^ INT_MIN  # unsigned bits
        state[_UPPER : _UPPER + 1] = jnp.where(
            digit < candidates, upper, state[_UPPER : _UPPER + 1]
        )
        state[_LOWER : _LOWER + 1] = jnp.where(
            digit >= 1, lower, state[_LOWER : _LOWER + 1]
        )
        misses = jnp.sum((self._active_rows() & (fine == 0)).astype(jnp.int32))
        refs["window"][0] = (misses == 0).astype(jnp.int32)

    def _seeded_rounds(self, in_exchange=None):
        """The seeded window's rounds (``seeded_window``): the window round,
        then one 7-bit round at shift 12 when every active row's bin is fine
        (``_window_update``), else rounds at shifts 19 and 12 -- one loop body
        (the 7-bit count code once), its shift and exchange slot traced.
        ``in_exchange`` (``select``) runs in the second exchange, the loop's
        first round (which every path runs), between its sends and its
        wait."""
        refs = self.refs
        bins = 1 << MAX_DIGIT_BITS
        counts = self._count_groups_wide(
            lambda params, key, position, valid: (window_digit(key, params[0]), valid),
            bins,
            True,
            window=True,
        )
        total = self._exchange_wide(counts, 0, False)
        self._window_update(total)
        later = 2 - refs["window"][0]  # 7-bit rounds left
        last_shift = FINE_SHIFT - MAX_DIGIT_BITS  # 12: the 20-bit prefix's last bit

        def round_(i, carry):
            shift = jnp.where(i == later - 1, last_shift, FINE_SHIFT)
            # Rounds 1, 2 use slots 1, 0; round 2 rewrites the window round's.
            pl_when(i > 0)(lambda: self._sent(0))
            counts = self._count_groups_wide(
                self._key_digits(shift, MAX_DIGIT_BITS, positive=True), bins, False
            )
            during = None
            if in_exchange is not None:

                def during():
                    pl_when(i == 0)(in_exchange)

            total = self._exchange_wide(counts, (i + 1) % 2, False, during)
            self._wide_update(total, shift, bins - 1)
            return carry

        jax.lax.fori_loop(0, later, round_, 0)

    def _count_groups_wide(self, digits, bins, first, window=False):
        """This rank's transposed counts of a wide key round (see
        ``_key_round_wide``), reading 8 rows a step like ``_count_groups``. A
        block of 8 key rows histograms into ``bins / 8`` accumulators of 4-bit
        fields (a lane gains at most one count a key row), folded at the
        block's end into ``bins / 4`` accumulators of 8-bit fields (a step
        reads at most ``gchunk`` < 256 key rows). At the step's end each bin's
        lane sum (two bins a 16-bit-field sum) lands on its lane; a reversed
        lane scan turns the bins into candidate counts, added to the group's
        sublanes of ``refs["wide_local"]`` (counts are linear in the keys).
        A step's rows' prefixes and key-row counts come straight from the
        state rows (lanes -> sublanes), not through SMEM scalars (``window``:
        the rows' window starts, for ``window_digit``)."""
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu

        refs, chunk = self.refs, self.gchunk
        assert chunk < 256 and bins % 8 == 0 and bins <= LANES
        nibbles, bytes_ = bins // 8, bins // 4
        rows = 8 * self.groups
        local = refs["wide_local"].at[pl.ds(0, rows)]
        local[...] = jnp.zeros((rows, LANES), jnp.int32)
        total = refs["gstep_starts"][self.groups]
        load = self._group_loads(first, total)
        if load is not False:
            pl_when(load & (total > 0))(lambda: self._group_copy(0))
        sub8 = jax.lax.broadcasted_iota(jnp.int32, (8, LANES), 0)
        lane8 = jax.lax.broadcasted_iota(jnp.int32, (8, LANES), 1)
        state = refs["state"]

        def rows_of(state_row, g):  # lanes 8 g .. 8 g + 7 -> [8, LANES] (sublane r)
            picked = jnp.where(
                lane8 == 8 * g + sub8, state[state_row : state_row + 1], 0
            )
            return jnp.broadcast_to(jnp.sum(picked, axis=1, keepdims=True), (8, LANES))

        def step_fn(step, carry):
            g, part = refs["gstep_group"][step], refs["gstep_local"][step]
            if load is not False:
                pl_when(load)(lambda: self._group_wait(step))
                pl_when(load & (step + 1 < total))(lambda: self._group_copy(step + 1))
            start = jnp.minimum(part * chunk, self.key_rows - chunk)
            limit = rows_of(_KEY_ROWS, g)  # zero past the batch's rows
            params = (
                (rows_of(_WINDOW, g),) if window else (rows_of(_PREFIX, g) ^ INT_MIN,)
            )
            first_row = part * chunk - start
            end_row = jnp.minimum(refs["group_rows"][g], (part + 1) * chunk) - start
            slot = refs["group_buf"].at[step % 2]

            def block(b, wide):
                narrow = [jnp.zeros((8, LANES), jnp.int32) for _ in range(nibbles)]
                for i in range(8):
                    k = pl.multiple_of(b * 8, 8) + i
                    key = slot[pl.ds(k, 8, stride=self.gstride), :]  # [8 rows, 128]
                    valid = (k >= first_row) & (start + k < limit)
                    digit, counted = digits(params, key, None, valid)
                    one = jnp.where(
                        counted,
                        jnp.left_shift(jnp.ones_like(digit), (digit & 7) << 2),
                        0,
                    )
                    high = jax.lax.shift_right_logical(digit, 3)
                    for a in range(nibbles):
                        narrow[a] = narrow[a] + jnp.where(high == a, one, 0)
                # Nibbles 0/2/4/6 of accumulator a -> bytes of wide[2a]
                # (bins 8a + 2q), nibbles 1/3/5/7 -> wide[2a + 1] (bins 8a + 2q + 1).
                wide = list(wide)
                for a in range(nibbles):
                    wide[2 * a] = wide[2 * a] + (narrow[a] & 0x0F0F0F0F)
                    wide[2 * a + 1] = wide[2 * a + 1] + (
                        jax.lax.shift_right_logical(narrow[a], 4) & 0x0F0F0F0F
                    )
                return tuple(wide)

            wide = jax.lax.fori_loop(
                first_row // 8,
                jnp.clip((end_row + 7) // 8, 0, chunk // 8),
                block,
                tuple(jnp.zeros((8, LANES), jnp.int32) for _ in range(bytes_)),
            )
            per_bin = jnp.zeros((8, LANES), jnp.int32)  # lane: bin
            for i in range(bytes_):
                a, p = divmod(i, 2)
                for shift_, pair in ((0, (0, 2)), (8, (1, 3))):
                    half = jax.lax.shift_right_logical(wide[i], shift_) & 0x00FF00FF
                    both = jnp.sum(half, axis=1, keepdims=True)  # two 16-bit sums
                    per_bin = jnp.where(
                        lane8 == 8 * a + 2 * pair[0] + p, both & 0xFFFF, per_bin
                    )
                    per_bin = jnp.where(
                        lane8 == 8 * a + 2 * pair[1] + p,
                        jax.lax.shift_right_logical(both, 16),
                        per_bin,
                    )
            # Candidate j counts the bins above j: a reversed inclusive scan, then
            # each lane takes its right neighbour's.
            scan = per_bin
            shift_ = 1
            while shift_ < bins:
                scan = scan + jnp.where(
                    lane8 + shift_ < LANES, pltpu.roll(scan, LANES - shift_, 1), 0
                )
                shift_ *= 2
            counts = jnp.where(lane8 < bins - 1, pltpu.roll(scan, LANES - 1, 1), 0)
            at = pl.ds(pl.multiple_of(8 * g, 8), 8)
            local[at] = local[at] + counts
            return carry

        jax.lax.fori_loop(0, total, step_fn, 0)
        return local[...]

    def _active_rows(self):
        state = self.refs["state"]
        lane = jax.lax.broadcasted_iota(jnp.int32, (1, LANES), 1)
        return (state[_LIMIT : _LIMIT + 1] > self.topk) & (lane < self.batch)

    def _small(self):
        """Whether every active row's threshold bin holds at most
        ``GATHER_SLOTS`` keys over the group (the same on every rank)."""
        state = self.refs["state"]
        population = state[_LOWER : _LOWER + 1] - state[_UPPER : _UPPER + 1]
        return jnp.max(jnp.where(self._active_rows(), population, 0)) <= GATHER_SLOTS

    def _extract(self, bits):
        """This rank's keys in each row's bin ``[lo, lo + 2^bits)`` (``lo`` the
        row's prefix) with their positions: row ``b`` of ``refs["cand"]`` holds
        its keys at lanes ``0 ..`` and their positions at ``GATHER_SLOTS ..``
        (-1: none), ``refs["cand_n"][b]`` their count. Grouped selections whose
        chunks stayed resident (``_count_groups``) scan them in place; others
        copy each row's chunks through the key ring."""
        from jax.experimental import pallas as pl

        refs, cand = self.refs, self.refs["cand"]
        cand_lane = jax.lax.broadcasted_iota(jnp.int32, cand.shape, 1)
        cand[...] = jnp.where(cand_lane >= GATHER_SLOTS, -1, INT_MIN)
        for b in range(self.batch):
            refs["cand_n"][b] = 0
        sub8 = jax.lax.broadcasted_iota(jnp.int32, (8, LANES), 0)
        lane8 = jax.lax.broadcasted_iota(jnp.int32, (8, LANES), 1)
        flat8 = sub8 * LANES + lane8
        lane1 = jax.lax.broadcasted_iota(jnp.int32, (1, LANES), 1)

        def scan(row, key_at, chunk, local, start):
            """Row ``row``'s keys of chunk ``local`` (``key_at(v)``: its vreg
            ``v``, key rows ``start + 8 v ..``) into the candidates."""
            rows_valid = refs["counts"][row] * self.subpages
            lo = refs["row_prefix"][row] ^ INT_MIN

            def hits(v):
                key = key_at(v)
                key_row = start + v * 8 + sub8
                valid = (key_row >= local * chunk) & (key_row < rows_valid)
                in_bin = (key >= lo) & (
                    jax.lax.shift_right_logical(key - lo, bits) == 0
                )
                return key, key_row, valid & in_bin

            def vreg(v, carry):
                key, key_row, hit = hits(v)
                n = jnp.sum(hit.astype(jnp.int32))

                @pl_when(n > 0)
                def take():
                    page = key_row // self.subpages
                    position = (
                        (page * self.group + self.owner) * self.T
                        + (key_row % self.subpages) * INDEX_SUBPAGE_TOKENS
                        + lane8
                    )

                    def one(i, mask):
                        idx = jnp.min(jnp.where(mask != 0, flat8, 1 << 20))
                        at = flat8 == idx
                        k = jnp.sum(jnp.where(at, key, 0))
                        p = jnp.sum(jnp.where(at, position, 0))
                        c = refs["cand_n"][row]

                        @pl_when(c < GATHER_SLOTS)
                        def put():
                            cur = cand[pl_ds(row, 1), :]
                            cur = jnp.where(lane1 == c, k, cur)
                            cand[pl_ds(row, 1), :] = jnp.where(
                                lane1 == GATHER_SLOTS + c, p, cur
                            )

                        refs["cand_n"][row] = c + 1
                        return jnp.where(at, 0, mask)

                    jax.lax.fori_loop(0, n, one, hit.astype(jnp.int32))

                return carry

            first_v = (local * chunk - start) // 8
            end_v = jnp.maximum(
                (jnp.minimum(rows_valid, (local + 1) * chunk) - start + 7) // 8, first_v
            )
            # Bin keys are rare (at most GATHER_SLOTS a row over the group): one
            # reduction for the chunk, a per-vreg pass only when it holds any.
            any_hit = jax.lax.fori_loop(
                first_v,
                end_v,
                lambda v, acc: acc + hits(v)[2].astype(jnp.int32),
                jnp.zeros((8, LANES), jnp.int32),
            )

            @pl_when(jnp.sum(any_hit) > 0)
            def rescan():
                jax.lax.fori_loop(first_v, end_v, vreg, 0)

        def scan_chunk(row, buf, base, chunk, local, start):
            """``scan`` of a whole resident chunk (``buf`` rows ``base ..``) at
            once: its vregs' bin tests in one pass, then one reduction per bin
            key (a row holds few: at most GATHER_SLOTS over the group)."""
            rows_valid = refs["counts"][row] * self.subpages
            lo = refs["row_prefix"][row] ^ INT_MIN
            keys, rows_of, hits = [], [], []
            for v in range(chunk // 8):
                key = buf[pl_ds(pl.multiple_of(base + v * 8, 8), 8), :]
                key_row = start + v * 8 + sub8
                valid = (key_row >= local * chunk) & (key_row < rows_valid)
                in_bin = (key >= lo) & (
                    jax.lax.shift_right_logical(key - lo, bits) == 0
                )
                keys.append(key)
                rows_of.append(key_row)
                hits.append((valid & in_bin).astype(jnp.int32))
            total_hits = hits[0]
            for h in hits[1:]:
                total_hits = total_hits + h
            n = jnp.sum(total_hits)
            flat = [v * 8 * LANES + flat8 for v in range(chunk // 8)]

            def one(i, masks):
                masks = list(masks)
                best = jnp.where(masks[0] != 0, flat[0], 1 << 24)
                for v in range(1, len(masks)):
                    best = jnp.minimum(best, jnp.where(masks[v] != 0, flat[v], 1 << 24))
                idx = jnp.min(best)
                k = p = None
                for v in range(len(masks)):
                    at = flat[v] == idx
                    page = rows_of[v] // self.subpages
                    position = (
                        (page * self.group + self.owner) * self.T
                        + (rows_of[v] % self.subpages) * INDEX_SUBPAGE_TOKENS
                        + lane8
                    )
                    kv = jnp.where(at, keys[v], 0)
                    pv = jnp.where(at, position, 0)
                    k = kv if k is None else k + kv
                    p = pv if p is None else p + pv
                    masks[v] = jnp.where(at, 0, masks[v])
                k, p = jnp.sum(k), jnp.sum(p)
                c = refs["cand_n"][row]

                @pl_when(c < GATHER_SLOTS)
                def put():
                    cur = cand[pl_ds(row, 1), :]
                    cur = jnp.where(lane1 == c, k, cur)
                    cand[pl_ds(row, 1), :] = jnp.where(
                        lane1 == GATHER_SLOTS + c, p, cur
                    )

                refs["cand_n"][row] = c + 1
                return tuple(masks)

            jax.lax.fori_loop(0, n, one, tuple(hits))

        def through_ring():
            chunk, total = self.chunk, refs["chunk_starts"][self.batch]
            for step in range(self.key_slots - 1):
                pl_when(step < total)(lambda step=step: self._chunk_copy(step))

            def step_fn(step, carry):
                row, local = refs["step_row"][step], refs["step_local"][step]
                self._wait_chunk(step)
                pl_when(step + self.key_slots - 1 < total)(
                    lambda: self._chunk_copy(step + self.key_slots - 1)
                )
                start = jnp.minimum(local * chunk, self.key_rows - chunk)
                slot = step % self.key_slots
                scan(
                    row,
                    lambda v: refs["key_buf"][
                        slot, pl_ds(pl.multiple_of(v * 8, 8), 8), :
                    ],
                    chunk,
                    local,
                    start,
                )
                return carry

            jax.lax.fori_loop(0, total, step_fn, 0)

        if not self.grouped:
            through_ring()
            return
        gchunk, total = self.gchunk, refs["gstep_starts"][self.groups]

        def resident():
            def step_fn(step, carry):
                g, local = refs["gstep_group"][step], refs["gstep_local"][step]
                start = jnp.minimum(local * gchunk, self.key_rows - gchunk)
                slot = refs["group_buf"].at[step % 2]
                for r in range(self.group_rows):
                    row = jnp.minimum(8 * g + r, self.batch - 1)

                    @pl_when(8 * g + r < self.batch)
                    def one_row(r=r, row=row):
                        scan_chunk(row, slot, r * self.gstride, gchunk, local, start)

                return carry

            jax.lax.fori_loop(0, total, step_fn, 0)

        pl_when(total <= 2)(resident)
        pl_when(total > 2)(through_ring)

    def _exchange_candidates(self):
        """Every rank's candidates (slot ``m``: member ``m``'s ``refs["cand"]``)."""
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu

        refs, group, member = self.refs, self.group, self.member
        gather, sems = refs["gather"], refs["gather_sems"]
        for peer in range(group):

            @pl.when(peer != member)
            def send(peer=peer):
                pltpu.make_async_remote_copy(
                    refs["cand"],
                    gather.at[member],
                    sems.at[0],
                    sems.at[1],
                    device_id=(self.base + peer,),
                    device_id_type=pl.DeviceIdType.MESH,
                ).start()

        gather[member] = refs["cand"][...]
        others = gather.at[pl.ds(0, group - 1)]
        pltpu.make_async_copy(others, others, sems.at[1]).wait()
        pltpu.make_async_copy(others, others, sems.at[0]).wait()

    def _gather_finish(self, first_round):
        """The thresholds from the gathered candidates, every rank alike: per
        row, the ``need``-th of its candidates (``need = topk - UPPER``, the
        keys above the bin) in key order, ties by position (lowest first); then
        the count slots' last sends. ``first_round`` (traced): the first key
        round not taken (the bin is ``32 - 4 first_round`` bits wide)."""
        refs, topk = self.refs, self.topk
        self._row_scalars(_PREFIX, "row_prefix")
        self._extract(32 - DIGIT_BITS * first_round)
        self._exchange_candidates()
        rows = refs["cand"].shape[0]
        gathered = refs["gather"][
            : self.group
        ]  # the buffer may have room for a larger group
        lane = jax.lax.broadcasted_iota(jnp.int32, gathered.shape, 2)
        keys = gathered
        positions = pltpu_roll(
            gathered, LANES - GATHER_SLOTS
        )  # position lanes onto their keys
        live = (lane < GATHER_SLOTS) & (positions >= 0)
        state = refs["state"]
        sub = jax.lax.broadcasted_iota(jnp.int32, (rows, 1), 0)
        lane1 = jax.lax.broadcasted_iota(jnp.int32, (1, LANES), 1)
        upper = jnp.zeros(
            (rows, 1), jnp.int32
        )  # the keys above the bin, a row a sublane
        limit = jnp.zeros((rows, 1), jnp.int32)
        for b in range(self.batch):
            upper = jnp.where(
                sub == b, _row_scalar(state[_UPPER : _UPPER + 1], b), upper
            )
            limit = jnp.where(
                sub == b, _row_scalar(state[_LIMIT : _LIMIT + 1], b), limit
            )
        need = topk - upper
        # The active rows' largest need (at most GATHER_SLOTS: their bins hold that many).
        picks = jnp.clip(jnp.max(jnp.where(limit > topk, need, 0)), 0, GATHER_SLOTS)

        def pick(
            i, carry
        ):  # the rows' (i + 1)-th candidates in key order, ties by position
            left, tau, ptie = carry  # left: int32 mask of the candidates not taken yet
            key_max = jnp.max(
                jnp.max(jnp.where(left != 0, keys, INT_MIN), axis=0),
                axis=1,
                keepdims=True,
            )
            top = (left != 0) & (keys == key_max[None])
            pos_min = jnp.min(
                jnp.min(jnp.where(top, positions, INT_MAX), axis=0),
                axis=1,
                keepdims=True,
            )
            taken = top & (positions == pos_min[None])
            nth = i + 1 == need
            return (
                jnp.where(taken, 0, left),
                jnp.where(nth, key_max, tau),
                jnp.where(nth, pos_min, ptie),
            )

        zero = jnp.zeros((rows, 1), jnp.int32)
        _, tau, ptie = jax.lax.fori_loop(
            0, picks, pick, (live.astype(jnp.int32), zero, zero)
        )
        above = jnp.sum(
            jnp.sum((live & (keys > tau[None])).astype(jnp.int32), axis=0),
            axis=1,
            keepdims=True,
        )
        at_or_above = jnp.sum(
            jnp.sum((live & (keys >= tau[None])).astype(jnp.int32), axis=0),
            axis=1,
            keepdims=True,
        )
        # Rows on sublanes -> the state's lanes (the distributed rounds' state:
        # prefix = tau, UPPER / LOWER the keys above / at or above it).
        prefix, upper_n, lower_n, position = (
            state[_PREFIX : _PREFIX + 1],
            state[_UPPER : _UPPER + 1],
            state[_LOWER : _LOWER + 1],
            jnp.zeros((1, LANES), jnp.int32),
        )
        for b in range(self.batch):
            at = lane1 == b
            prefix = jnp.where(at, _row_scalar_col(tau, b) ^ INT_MIN, prefix)
            upper_n = jnp.where(at, _row_scalar_col(upper + above, b), upper_n)
            lower_n = jnp.where(at, _row_scalar_col(upper + at_or_above, b), lower_n)
            position = jnp.where(at, _row_scalar_col(ptie, b), position)
        state[_PREFIX : _PREFIX + 1] = prefix
        state[_UPPER : _UPPER + 1] = upper_n
        state[_LOWER : _LOWER + 1] = lower_n
        state[_POSITION : _POSITION + 1] = position
        refs["sel_done"][0] = 1
        self._sent(0)  # the count rounds' last two sends
        self._sent(1)

    def select(self, in_exchange=None, keys_ready=None, fill=None):
        """The rounds; ``tau`` / ``p_tie`` per row into SMEM. ``in_exchange``
        (independent work, e.g. the attention's prologue) runs once, in the
        second exchange round between its sends and its wait; ``keys_ready``
        once the HBM keys scratch is complete (e.g. the attention's first key
        copies), before the thresholds are extracted; ``fill``: work that
        needs no threshold, run in the first count exchange's wait with the
        selection's own (``KernelConfig.dsa_exchange_fill``, which also runs
        ``keys_ready`` there, right after the resident keys' copy wait).
        Each hook is traced once whatever the rounds (seeded or not, bins or
        exact, the gather finish); a hook another path skipped or repeated
        raises here."""
        traced = {}

        def once(name, hook):
            if hook is None:
                return None
            traced[name] = 0

            def run():
                traced[name] += 1
                hook()

            return run

        self._select(
            once("in_exchange", in_exchange),
            once("keys_ready", keys_ready),
            once("fill", fill),
        )
        wrong = {name: count for name, count in traced.items() if count != 1}
        if wrong:
            raise RuntimeError(f"selection hooks traced other than once: {wrong}")

    def _select(self, in_exchange, keys_ready, fill):
        """``select``'s rounds."""
        refs, topk = self.refs, self.topk
        cand = jax.lax.broadcasted_iota(jnp.int32, (COUNT_ROWS, LANES), 0)
        rounds = select_rounds()
        gather = gather_finish(self.batch) and rounds == len(KEY_SHIFTS)
        prefilled = exchange_fill()
        if prefilled:
            self._wait_fill = functools.partial(
                self._prefill, fill, rounds < len(KEY_SHIFTS), keys_ready
            )
            keys_ready = None  # (_prefill runs it)
        elif fill is not None:
            raise ValueError("select(fill=...) needs KernelConfig.dsa_exchange_fill")
        if gather:
            refs["sel_done"][0] = 0
        static_rounds = GATHER_FROM_ROUND + 1 if gather else rounds
        if rounds < len(KEY_SHIFTS):
            # Bin selection (KernelConfig.dsa_select_rounds): every key at or
            # above the bin's lower bound, a superset of the top-k; its prefix
            # bits in ``digit_widths`` exchange rounds (seeded: two or three).
            if self.seeded:
                self._seeded_rounds(in_exchange)
            else:
                shift = 32
                for round_, width in enumerate(digit_widths(self.batch, rounds)):
                    shift -= width
                    during = in_exchange if round_ == 1 else None
                    if width == DIGIT_BITS:
                        self._key_round(
                            shift, round_ % 2, round_ >= 2, round_ == 0, during
                        )
                    else:
                        self._key_round_wide(
                            shift, width, round_ % 2, round_ >= 2, round_ == 0, during
                        )
            self._sent(0)
            self._sent(1)
            self._fill_wait()  # (every path has run it: the first round's wait)
            self._finish_tau(bin_only=True, prefilled=prefilled, keys_ready=keys_ready)
            return
        parity = 0
        for round_, shift in enumerate(KEY_SHIFTS[:static_rounds]):
            self._key_round(
                shift,
                parity,
                round_ >= 2,
                round_ == 0,
                in_exchange if round_ == 1 else None,
            )
            parity ^= 1
        if gather:
            # Later rounds as a loop: before each, the gather finish once every
            # row's bin is small (then the rest are skipped).
            def later(i, carry):
                round_ = static_rounds + i
                pl_when((refs["sel_done"][0] == 0) & self._small())(
                    lambda: self._gather_finish(round_)
                )
                pl_when(refs["sel_done"][0] == 0)(
                    lambda: self._key_round(
                        32 - DIGIT_BITS * (round_ + 1), round_ % 2, True, False
                    )
                )
                return carry

            jax.lax.fori_loop(0, len(KEY_SHIFTS) - static_rounds, later, 0)
            parity = len(KEY_SHIFTS) % 2

        def distributed_finish():
            state = refs["state"]
            tie = self._active_rows() & (
                state[_LOWER : _LOWER + 1] > topk
            )  # more tied keys than the rest
            state[_POSITION : _POSITION + 1] = jnp.zeros((1, LANES), jnp.int32)
            any_tie = jnp.sum(tie.astype(jnp.int32)) > 0

            @pl_when(jnp.logical_not(any_tie))
            def drain():  # the last two key rounds' sends
                self._sent(0)
                self._sent(1)

            @pl_when(any_tie)
            def ties():
                tie_parity = parity
                self._row_scalars(_PREFIX, "row_prefix")
                for shift in POSITION_SHIFTS:
                    self._row_scalars(_POSITION, "row_position")

                    def position_digits(params, key, position, valid, shift=shift):
                        # Candidate j: tied keys at positions below floor + (j + 1) << shift.
                        tau, floor = params
                        return jnp.clip((position - floor) >> shift, 0, 15), valid & (
                            key == tau
                        )

                    counts = self._count(
                        lambda row: (
                            refs["row_prefix"][row] ^ INT_MIN,
                            refs["row_position"][row],
                        ),
                        position_digits,
                        prefix=True,
                    )
                    total = self._all_reduce(counts, tie_parity, pending=True)
                    tie_parity ^= 1
                    self._tie_update(total, shift)
                self._sent(0)  # the last two tie rounds' sends
                self._sent(1)

        if gather:
            pl_when(refs["sel_done"][0] == 0)(distributed_finish)
        else:
            distributed_finish()

        del cand
        self._fill_wait()
        self._finish_tau(prefilled=prefilled, keys_ready=keys_ready)

    def _prefill(self, fill, bin_only, keys_ready=None):
        """The selection's work that needs no threshold (``KernelConfig.
        dsa_exchange_fill``: the first count exchange's wait): ``fill``, then
        each row's own in-flight key into ``refs["own"]`` (``_finish_tau``
        makes it the row's flag), bin selection's ``p_tie`` (``INT_MAX`` on
        rows past ``topk`` tokens, else -1: the rows' limits alone) and, with
        resident keys, the wait for the HBM keys' copies (started after the
        scoring; the count passes only read the chunks they copy); then
        ``keys_ready`` (``select``: the keys scratch is complete -- the
        scoring drained a stage ring's copies -- and its reader's buffers are
        none of the rounds')."""
        if fill is not None:
            fill()
        refs = self.refs
        for b in range(self.batch):
            refs["own"][b] = _row_scalar(refs["in_flight"][b : b + 1, :], b % self.S)
        if bin_only:
            p_tie = jnp.where(self._active_rows(), INT_MAX, -1)
            for b in range(self.batch):
                refs["p_tie"][b] = _row_scalar(p_tie, b)
        if self.resident:
            self._keys_out(start=False)
        if keys_ready is not None:
            keys_ready()

    def _finish_tau(self, bin_only=False, prefilled=False, keys_ready=None):
        """``tau`` / ``p_tie`` / ``own`` per row from the state (``bin_only``:
        the prefix bin's lower bound, no tie position). With resident keys,
        first the HBM keys' copies (the step activity and the attention read
        them; the next layer's scoring rewrites the chunks); then
        ``keys_ready``. ``prefilled``: ``_prefill`` ran (the own keys, bin
        selection's ``p_tie`` and the copies' wait are done). With centres
        (``self.centres``) each row's next centre: seeded, an active row's
        ``tau`` with bit 0 set when the window round hit (``tau``'s low 12
        bits are zero; ``window_start`` drops them); otherwise the row's
        centre unchanged."""
        if self.resident and not prefilled:
            self._keys_out(start=False)
        if keys_ready is not None:
            keys_ready()
        refs, topk = self.refs, self.topk
        state = refs["state"]
        active = self._active_rows()
        ties = not (prefilled and bin_only)  # p_tie from the state
        if ties:
            tie = active & (state[_LOWER : _LOWER + 1] > topk) & (not bin_only)
        tau = jnp.where(active, state[_PREFIX : _PREFIX + 1] ^ INT_MIN, INT_MIN)
        if ties:
            p_tie = jnp.where(
                active, jnp.where(tie, state[_POSITION : _POSITION + 1], INT_MAX), -1
            )
        for b in range(self.batch):
            if prefilled:
                tau_b = _row_scalar(tau, b)
                refs["tau"][b] = tau_b
                if bin_only:
                    p_tie_b = refs["p_tie"][b]
                else:
                    p_tie_b = _row_scalar(p_tie, b)
                    refs["p_tie"][b] = p_tie_b
                own_key = refs["own"][b]
            else:
                tau_b, p_tie_b = _row_scalar(tau, b), _row_scalar(p_tie, b)
                refs["tau"][b] = tau_b
                refs["p_tie"][b] = p_tie_b
                own_key = _row_scalar(refs["in_flight"][b : b + 1, :], b % self.S)
            refs["own"][b] = selected(
                own_key, self.position_ref[b], tau_b, p_tie_b
            ).astype(jnp.int32)
            if self.centres is not None:
                centres_in, centres_out, centre_base, *stride = self.centres
                stride = stride[0] if stride else 1
                centre = centres_in[centre_base + b * stride]
                if self.seeded:
                    centre = jnp.where(
                        self.position_ref[b] + 1 > topk,
                        tau_b | refs["window"][0],
                        centre,
                    )
                centres_out[centre_base + b * stride] = centre


def _step_activity(self, span_rows: int, active_ref, steps: int, part="all"):
    """``active_ref[b * steps + s]`` = 1 where attention step ``s`` (key rows
    ``[s span_rows, (s + 1) span_rows)``) of row ``b``'s sequence (``b`` its
    first row) holds a selected token of any of its rows; after ``select``.
    When no row has more than ``ACTIVITY_MIN_STEPS`` local steps every step
    is marked (the attention masks the tokens either way).
    ``KernelConfig.dsa_live_activity``: only each sequence's first row's
    steps up to ``live_activity_steps`` are written (all the attention
    reads); the rest keep stale values. ``part``: "all"; "dense", that
    regime's marks alone (they need no threshold: ``KernelConfig.
    dsa_exchange_fill`` runs them in the first count exchange's wait);
    "scan", the rest."""
    refs, chunk = self.refs, self.chunk
    if chunk % span_rows or self.key_rows % span_rows:
        raise ValueError("attention steps must tile the key chunks")

    def fill(value):
        def one(i, carry):
            active_ref[i] = value
            return carry

        if live_activity():
            live = live_activity_steps(longest, self.subpages, span_rows, steps)

            def sequence(seq, carry):
                first = seq * (self.S * steps)
                return jax.lax.fori_loop(first, first + live, one, carry)

            if self.batch == self.S:
                sequence(0, 0)
            else:
                jax.lax.fori_loop(0, self.batch // self.S, sequence, 0)
            return
        jax.lax.fori_loop(0, self.batch * steps, one, 0)

    longest = refs["counts"][0]
    for b in range(1, self.batch):
        longest = jnp.maximum(longest, refs["counts"][b])
    dense = (longest * self.subpages + span_rows - 1) // span_rows <= ACTIVITY_MIN_STEPS
    if part != "scan":
        pl_when(dense)(lambda: fill(jnp.int32(1)))
    if part == "dense":
        return

    @pl_when(jnp.logical_not(dense))
    def scan():
        fill(jnp.int32(0))
        total = refs["chunk_starts"][self.batch]
        load = self._loads(False)
        for step in range(self.key_slots - 1):
            pl_when(load & (step < total))(lambda step=step: self._chunk_copy(step))
        sub = jax.lax.broadcasted_iota(jnp.int32, (span_rows, LANES), 0)
        lane = jax.lax.broadcasted_iota(jnp.int32, (span_rows, LANES), 1)

        def step_fn(step, carry):
            row, local = refs["step_row"][step], refs["step_local"][step]
            pl_when(load)(lambda: self._wait_chunk(step))
            pl_when(load & (step + self.key_slots - 1 < total))(
                lambda: self._chunk_copy(step + self.key_slots - 1)
            )
            start = jnp.minimum(local * chunk, self.key_rows - chunk)
            rows_valid = refs["counts"][row] * self.subpages
            tau, p_tie = refs["tau"][row], refs["p_tie"][row]
            target = row - row % self.S if self.S > 1 else row
            for v in range(chunk // span_rows):
                key = refs["key_buf"][
                    step % self.key_slots, pl_ds(v * span_rows, span_rows), :
                ]
                key_row = start + v * span_rows + sub
                valid = (key_row >= local * chunk) & (key_row < rows_valid)
                page = key_row // self.subpages
                position = (
                    (page * self.group + self.owner) * self.T
                    + (key_row % self.subpages) * INDEX_SUBPAGE_TOKENS
                    + lane
                )
                hit = jnp.sum(
                    (valid & selected(key, position, tau, p_tie)).astype(jnp.int32)
                )
                index = target * steps + (start + v * span_rows) // span_rows

                @pl_when(hit > 0)
                def mark(index=index):
                    active_ref[index] = jnp.int32(1)

            return carry

        jax.lax.fori_loop(0, total, step_fn, 0)


def _dense_activity(self, span_rows: int, active_ref, steps: int):
    """``step_activity(part="dense")`` (``select(fill=...)``)."""
    _step_activity(self, span_rows, active_ref, steps, part="dense")


IndexSelect.step_activity = _step_activity
IndexSelect.dense_activity = _dense_activity


def pltpu_roll(x, shift):
    """``x`` rotated right by ``shift`` lanes (``jnp.roll`` semantics on the last axis)."""
    from jax.experimental.pallas import tpu as pltpu

    if shift % x.shape[-1] == 0:
        return x
    return pltpu.roll(x, shift, x.ndim - 1)


def pl_when(condition):
    from jax.experimental import pallas as pl

    if condition is True:
        return lambda f: f()
    return pl.when(condition)


def pl_ds(start, size):
    from jax.experimental import pallas as pl

    return pl.ds(start, size)


def pl_multiple_of(value, multiple):
    from jax.experimental import pallas as pl

    return pl.multiple_of(value, multiple)


def select_scratch(batch, pool_block_shape, key_rows, group=32, sequence_rows=1):
    """Scratch of an ``IndexSelect`` (names -> shapes), in ``refs`` order."""
    from jax.experimental.pallas import tpu as pltpu

    vmem = pltpu.VMEM
    subpages = pool_block_shape[0] // INDEX_SUBPAGE_ROWS
    page_slots, key_slots = ring_slots(batch)
    # Resident-key scorings use no stage ring (the slots stay at two).
    stages = 2 if resident_keys(batch, key_rows, sequence_rows) else stage_slots()
    return {
        "page_buf": vmem((page_slots, *pool_block_shape), jnp.uint8),
        "page_sems": pltpu.SemaphoreType.DMA((page_slots,)),
        "stage": vmem((stages, sequence_rows, subpages, LANES), jnp.int32),
        "stage_sems": pltpu.SemaphoreType.DMA((stages,)),
        "key_buf": vmem(
            (key_slots, min(chunk_rows(batch, sequence_rows), key_rows), LANES),
            jnp.int32,
        ),
        "key_sems": pltpu.SemaphoreType.DMA((key_slots,)),
        "exchange": vmem((2, group, COUNT_ROWS, LANES), jnp.int32),
        "exchange_sems": pltpu.SemaphoreType.DMA((2, 2)),
        "local": vmem((COUNT_ROWS, LANES), jnp.int32),
        "state": vmem((8, LANES), jnp.int32),
        "in_flight": vmem((batch, LANES), jnp.int32),
        "w_rows": vmem((sequence_rows, 32, LANES), jnp.float32),
        "counts": pltpu.SMEM((batch,), jnp.int32),
        "page_starts": pltpu.SMEM((batch + 1,), jnp.int32),
        "chunk_starts": pltpu.SMEM((batch + 1,), jnp.int32),
        "step_row": pltpu.SMEM(
            (batch * -(-key_rows // min(chunk_rows(batch, sequence_rows), key_rows)),),
            jnp.int32,
        ),
        "step_local": pltpu.SMEM(
            (batch * -(-key_rows // min(chunk_rows(batch, sequence_rows), key_rows)),),
            jnp.int32,
        ),
        "page_seq": pltpu.SMEM(
            (batch * -(-key_rows * LANES // (subpages * INDEX_SUBPAGE_TOKENS)),),
            jnp.int32,
        ),
        "page_local": pltpu.SMEM(
            (batch * -(-key_rows * LANES // (subpages * INDEX_SUBPAGE_TOKENS)),),
            jnp.int32,
        ),
        "row_prefix": pltpu.SMEM((batch,), jnp.int32),
        "row_position": pltpu.SMEM((batch,), jnp.int32),
        **(
            _group_scratch(batch, key_rows, sequence_rows)
            if batch < WIDE_CHUNK_BATCH
            else {}
        ),
        **(_gather_scratch(batch, group) if gather_finish(batch) else {}),
        **(
            {"wide_local": vmem((8 * -(-batch // 8), LANES), jnp.int32)}
            if max(digit_widths(batch)) > DIGIT_BITS
            else {}
        ),
        # Seeded window: 1 when the window round hit (two exchanges).
        **({"window": pltpu.SMEM((1,), jnp.int32)} if seeded_window(batch) else {}),
    }


def _gather_scratch(batch, group):
    """The gather finish's buffers: this rank's candidates, every rank's (by
    member) and their copies' semaphores (sends, receives)."""
    from jax.experimental.pallas import tpu as pltpu

    rows = gather_rows(batch)
    return {
        "cand": pltpu.VMEM((rows, LANES), jnp.int32),
        "gather": pltpu.VMEM((group, rows, LANES), jnp.int32),
        "gather_sems": pltpu.SemaphoreType.DMA((2,)),
        "cand_n": pltpu.SMEM((batch,), jnp.int32),
        "sel_done": pltpu.SMEM((1,), jnp.int32),
    }


def _group_scratch(batch, key_rows, sequence_rows=1):
    """The grouped count passes' buffers (``IndexSelect._count_groups``): two
    slots of 8 rows' key chunks and the group steps' SMEM tables."""
    from jax.experimental.pallas import tpu as pltpu

    groups, chunk = -(-batch // 8), min(chunk_rows(batch, sequence_rows), key_rows)
    stride = group_stride(chunk) if odd_stride() else chunk
    return {
        "group_buf": pltpu.VMEM(
            (2, 8 * stride, LANES), jnp.int32
        ),  # row r's chunk at r * stride
        "group_sems": pltpu.SemaphoreType.DMA((2,)),
        "group_rows": pltpu.SMEM((groups,), jnp.int32),
        "gstep_starts": pltpu.SMEM((groups + 1,), jnp.int32),
        "gstep_group": pltpu.SMEM((groups * -(-key_rows // chunk),), jnp.int32),
        "gstep_local": pltpu.SMEM((groups * -(-key_rows // chunk),), jnp.int32),
    }


def dsa_select(
    q8,
    w,
    pool,
    tables,
    positions,
    new_k8,
    new_exp,
    *,
    topk: int = 2048,
    group: int = 32,
    max_local_pages: int,
    sequence_rows: int = 1,
    owner_table=None,
    interpret=None,
    axis: str = "tp",
    centres=None,
    centres_layout=None,
):
    """``IndexSelect`` as its own kernel (per rank, inside ``shard_map`` over
    ``axis``): ``(tau i32 [B], p_tie i32 [B], own i32 [B], keys i32 [B,
    key_rows_for(max_local_pages, T), 128])``; with ``centres`` (i32 ``[B]``,
    ``KernelConfig.dsa_seeded_window``: the rows' window centres, e.g. the
    previous step's output) the rows' next centres i32 ``[B]`` too.

    ``q8`` ``[B, 32, 128]`` fp8-valued index queries, ``w`` f32 ``[B, 32]``
    head weights (incl. the queries' scales, 32^-0.5 and 128^-0.5), ``pool``
    this layer's index-key pool ``[N, R, 4, 128]`` uint8, ``tables`` i32
    ``[B, P]`` local block tables, ``positions`` i32 ``[B]`` the rows' token
    positions, ``new_k8`` ``[B, 128]`` / ``new_exp`` i32 ``[B]`` the rows'
    own tokens' key records (fp8 values, UE8M0 bytes)."""
    batch = q8.shape[0]
    w_t = (
        jnp.zeros((w.shape[1], LANES), jnp.float32)
        .at[:, :batch]
        .set(w.astype(jnp.float32).T)
    )
    return select_call(
        q8.astype(jnp.float8_e4m3fn),
        w_t,
        new_k8.astype(jnp.float32),
        pool,
        tables.reshape(-1),
        positions,
        new_exp,
        pages=tables.shape[1],
        topk=topk,
        group=group,
        max_local_pages=max_local_pages,
        sequence_rows=sequence_rows,
        owner_table=owner_table,
        interpret=interpret,
        axis=axis,
        centres=centres,
        centres_layout=centres_layout,
    )


def select_call(
    q8,
    w_t,
    new_k8,
    pool,
    tables,
    positions,
    new_exp,
    *,
    pages: int,
    topk: int,
    group: int,
    max_local_pages: int,
    sequence_rows: int = 1,
    owner_table=None,
    interpret=None,
    axis: str = "tp",
    centres=None,
    centres_layout=None,
):
    """``dsa_select``'s kernel on prepared inputs: ``q8`` fp8, ``w_t`` f32
    ``[32, 128]`` (column ``b``: row ``b``'s head weights), ``new_k8`` f32,
    ``tables`` flat ``[B * pages]``; ``centres``: as ``dsa_select``'s, or with
    ``centres_layout`` ``(base, stride)`` row ``b``'s at ``base + b * stride``
    of a longer array (the decode's row-major centres; the next centres array
    has its size, other entries unwritten)."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.k3_programs.kimi_k3.kernels import mla_dcp

    batch = q8.shape[0]
    block_shape = pool.shape[1:]
    subpages = block_shape[0] // INDEX_SUBPAGE_ROWS
    page_tokens = subpages * INDEX_SUBPAGE_TOKENS
    key_rows = key_rows_for(max_local_pages, page_tokens)
    scratch = select_scratch(batch, block_shape, key_rows, group, sequence_rows)
    names = list(scratch)
    seeded = centres is not None

    def kernel(positions_ref, exp_ref, tables_ref, *refs):
        centres_ref = None
        if seeded:
            centres_ref, *refs = refs
        q8_ref, w_t_ref, new_k8_ref, pool_ref, tau_ref, ptie_ref, own_ref, keys_ref = (
            refs[:8]
        )
        centres_out = None
        if seeded:
            centres_out = refs[8]
        scratch_refs = refs[8 + int(seeded) :]
        rank = jax.lax.axis_index(axis)
        member = rank % group
        owner = (
            member if owner_table is None else mla_dcp.owner_index(owner_table) % group
        )
        refs = dict(
            zip(names, scratch_refs),
            keys=keys_ref,
            tau=tau_ref,
            p_tie=ptie_ref,
            own=own_ref,
        )
        select = IndexSelect(
            pools=(pool_ref,),
            layer=0,
            table_ref=tables_ref,
            pages=pages,
            page_tokens=page_tokens,
            group=group,
            owner=owner,
            member=member,
            base=rank - member,
            position_ref=positions_ref,
            new_exp_ref=exp_ref,
            batch=batch,
            topk=topk,
            refs=refs,
            sequence_rows=sequence_rows,
            centres=(
                (centres_ref, centres_out, *(centres_layout or (0,)))
                if seeded
                else None
            ),
        )
        select.plan()
        select.in_flight(lambda row: q8_ref[row], w_t_ref, new_k8_ref)
        select.score(
            lambda row: q8_ref[row],
            w_t_ref,
            lambda first: q8_ref[pl.ds(first, sequence_rows)].reshape(
                sequence_rows * 32, 128
            ),
        )
        select.select()

    vmem = pltpu.VMEM if hasattr(pltpu, "VMEM") else pltpu.MemorySpace.VMEM
    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((batch,), jnp.int32),
            jax.ShapeDtypeStruct((batch,), jnp.int32),
            jax.ShapeDtypeStruct((batch,), jnp.int32),
            jax.ShapeDtypeStruct((batch, key_rows, LANES), jnp.int32),
            *((jax.ShapeDtypeStruct(jnp.shape(centres), jnp.int32),) if seeded else ()),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3 + int(seeded),
            in_specs=[
                pl.BlockSpec(memory_space=vmem),
                pl.BlockSpec(memory_space=vmem),
                pl.BlockSpec(memory_space=vmem),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=[
                pl.BlockSpec(memory_space=pltpu.SMEM),
                pl.BlockSpec(memory_space=pltpu.SMEM),
                pl.BlockSpec(memory_space=pltpu.SMEM),
                pl.BlockSpec(memory_space=pl.ANY),
                *((pl.BlockSpec(memory_space=pltpu.SMEM),) if seeded else ()),
            ],
            scratch_shapes=[scratch[name] for name in names],
        ),
        compiler_params=pltpu.CompilerParams(has_side_effects=True),
        interpret=interpret,
    )(
        positions,
        new_exp,
        tables,
        *((jnp.asarray(centres, jnp.int32),) if seeded else ()),
        q8,
        w_t,
        new_k8,
        pool,
    )


def _scoped(name, fn):
    @functools.wraps(fn)
    def inner(*args, **kwargs):
        with _scope(name):
            return fn(*args, **kwargs)

    return inner


# XProf phase scopes (KernelConfig.phase_scopes): the selection's parts.
for _name, _method in (
    ("d0_plan", "plan"),
    ("d0_in_flight", "in_flight"),
    ("d1_score", "score"),
    ("d1_pages", "start_pages"),
    ("d2_count", "_count"),
    ("d2_count", "_count_groups_wide"),
    ("d3_exchange", "_all_reduce"),
    ("d3_exchange", "_exchange_wide"),
    ("d3_fill", "_fill_wait"),
    ("d3_update", "_wide_update"),
    ("d3_update", "_window_update"),
    ("d7_tau", "_finish_tau"),
    ("d4_select", "select"),
    ("d6_activity", "step_activity"),
    ("d6_activity", "dense_activity"),
    ("d7_extract", "_extract"),
    ("d7_gather", "_exchange_candidates"),
    ("d7_finish", "_gather_finish"),
):
    setattr(IndexSelect, _method, _scoped(_name, getattr(IndexSelect, _method)))
