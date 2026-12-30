"""Sliding-window bank of sparse MLA prefill as band attention.

A window bank's rows are each query's last ``window`` positions (``pos``,
``pos - 1``, ..). Consecutive queries of a request share all but one of them,
so a block of ``block`` query tokens attends one contiguous key band of
``block + window - 1`` positions, read page by page from the cache with
TensorCore DMAs; there is no per-query gather. The grid walks passes: one per
(token block, request) overlap, the tokens past the real requests as one
request with no keys (zero output, the floor lse), so every block's output and
lse leave in one DMA.
"""

import functools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

NOPE_DIM = 512
CHUNK = 64  # key rows per page DMA
BLOCK = 64  # query tokens per pass; a band of 256 keys at window 128
_QK_SPLIT = 8  # score matmuls per head group: 2 to 16 measured, 8 best
_NEG = float(jnp.finfo(jnp.float32).min)
# Per-pass scalars in the flat meta table.
_BLK, _R0, _R1, _POS, _KVL, _A0, _FIRST, _LAST = range(8)
_NF = 8


def band_keys(block: int, window: int) -> int:
    """Key rows a pass loads: its band from a CHUNK-aligned start."""
    return -(-(block + window - 1 + CHUNK - 1) // CHUNK) * CHUNK


def band_supported(num_tokens: int, page_size: int, block: int) -> bool:
    return num_tokens % block == 0 and page_size % CHUNK == 0


class _Tables(NamedTuple):
    """Per-pass scalars (``meta``), each pass's key-chunk pages and offsets."""

    meta: jax.Array
    pages: jax.Array
    offs: jax.Array


def _pass_tables(
    kv_lens, page_indices, cu_q_lens, distribution, *, num_tokens, block, window,
    page_size, num_pages, keys,
) -> _Tables:  # fmt: skip
    """Passes ordered by token block, then request: the requests past
    ``distribution[2]`` are empty and the padding tokens form one more request
    whose kv length is 0."""
    num_seqs = kv_lens.shape[0]
    pps = page_indices.shape[0] // num_seqs
    cu = jnp.minimum(cu_q_lens[: num_seqs + 1], cu_q_lens[distribution[2]])
    starts = jnp.concatenate([cu[:num_seqs], cu[num_seqs:]])
    lens = jnp.concatenate([cu[1:] - cu[:num_seqs], num_tokens - cu[num_seqs:]])
    kvl = jnp.concatenate([kv_lens, jnp.zeros((1,), jnp.int32)])
    first_blk = starts // block
    nblk = jnp.where(lens > 0, (starts + lens - 1) // block - first_blk + 1, 0)
    ends = jnp.cumsum(nblk)
    grid = num_tokens // block + num_seqs + 1
    i = jnp.arange(grid, dtype=jnp.int32)
    seg = jnp.minimum(jnp.searchsorted(ends, i, side="right"), num_seqs).astype(
        jnp.int32
    )
    blk = first_blk[seg] + i - (ends[seg] - nblk[seg])
    tok0 = blk * block
    r0 = jnp.maximum(starts[seg] - tok0, 0)
    r1 = jnp.minimum(starts[seg] + lens[seg] - tok0, block)
    pos = kvl[seg] - lens[seg] + tok0 + r0 - starts[seg]  # position of row r0
    a0 = (pos - window + 1) // CHUNK * CHUNK
    live = i < ends[num_seqs]
    blk = jnp.where(live, blk, -1)
    prev = jnp.concatenate([jnp.full((1,), -2, jnp.int32), blk[:-1]])
    nxt = jnp.concatenate([blk[1:], jnp.full((1,), -2, jnp.int32)])
    meta = jnp.stack(
        [blk, r0, r1, pos, kvl[seg], a0, (blk != prev) & live, (blk != nxt) & live],
        axis=1,
    ).astype(jnp.int32)
    cpos = a0[:, None] + jnp.arange(keys // CHUNK, dtype=jnp.int32)[None, :] * CHUNK
    row = jnp.minimum(seg, num_seqs - 1)[:, None] * pps + jnp.clip(
        cpos // page_size, 0, pps - 1
    )
    pages = jnp.clip(page_indices[row], 0, num_pages - 1)
    offs = jnp.mod(cpos, page_size)
    return _Tables(
        meta=meta.reshape(-1), pages=pages.reshape(-1), offs=offs.reshape(-1)
    )


def _band_kernel(
    meta_ref, pages_ref, offs_ref, q_hbm, nope_hbm, rope_hbm, *refs,
    block, window, keys, head_group, scale, k_scale, merge, head_major,
):  # fmt: skip
    if merge:
        po_hbm, pl_hbm, o_hbm, lse_hbm = refs[:4]
        q_buf, nope_buf, rope_buf, o_buf, lse_buf, po_buf, pl_buf, sems = refs[4:]
    else:
        o_hbm, lse_hbm, q_buf, nope_buf, rope_buf, o_buf, lse_buf, sems = refs
    i, grid = pl.program_id(0), pl.num_programs(0)
    nc = keys // CHUNK
    heads, dim = q_buf.shape[1 if head_major else 2], q_buf.shape[3]
    num_tokens = q_hbm.shape[1 if head_major else 0]

    def tokens(hbm, rows):
        # Head-major arrays [heads, T, d]: a block is a strided copy over heads.
        return hbm.at[:, rows] if head_major else hbm.at[rows]

    def meta(k, f):
        return meta_ref[k * _NF + f]

    def q_copies(k):
        b = meta(k, _BLK)
        rows = pl.ds(b * block, block)
        out = [
            pltpu.make_async_copy(
                tokens(q_hbm, rows), q_buf.at[b % 2], sems.at[0, b % 2]
            )
        ]
        if merge:
            out.append(
                pltpu.make_async_copy(
                    tokens(po_hbm, rows), po_buf.at[b % 2], sems.at[5, b % 2]
                )
            )
            out.append(
                pltpu.make_async_copy(
                    pl_hbm.at[rows], pl_buf.at[b % 2], sems.at[6, b % 2]
                )
            )
        return out

    def key_copies(k):
        out = []
        for c in range(nc):
            pg, off = pages_ref[k * nc + c], offs_ref[k * nc + c]
            out.append(pltpu.make_async_copy(
                nope_hbm.at[pg, pl.ds(off, CHUNK)], nope_buf.at[k % 2, c], sems.at[1, k % 2]
            ))  # fmt: skip
            out.append(pltpu.make_async_copy(
                rope_hbm.at[pg, pl.ds(off // 4, CHUNK // 4)], rope_buf.at[k % 2, c],
                sems.at[2, k % 2],
            ))  # fmt: skip
        return out

    def out_copies(b):
        return (
            pltpu.make_async_copy(o_buf.at[b % 2], tokens(o_hbm, pl.ds(b * block, block)), sems.at[3, b % 2]),
            pltpu.make_async_copy(lse_buf.at[b % 2], lse_hbm.at[pl.ds(b * block, block)], sems.at[4, b % 2]),
        )  # fmt: skip

    def wait_out(b):
        for cp in out_copies(b):
            cp.wait()

    live = meta(i, _BLK) >= 0

    @pl.when(live & (i == 0))
    def _():
        for cp in q_copies(0):
            cp.start()
        for cp in key_copies(0):
            cp.start()

    @pl.when(live & (i + 1 < grid))
    def _():
        @pl.when(meta(jnp.minimum(i + 1, grid - 1), _BLK) >= 0)
        def _():
            nxt = jnp.minimum(i + 1, grid - 1)
            for cp in key_copies(nxt):
                cp.start()

            @pl.when(meta(nxt, _FIRST) == 1)
            def _():
                for cp in q_copies(nxt):
                    cp.start()

    @pl.when(live)
    def _():
        b = meta(i, _BLK)

        @pl.when(meta(i, _FIRST) == 1)
        def _():
            @pl.when(b >= 2)
            def _():
                wait_out(b - 2)  # its slot is this block's

            for cp in q_copies(i):
                cp.wait()

        for cp in key_copies(i):
            cp.wait()
        _band_pass(
            q_buf.at[b % 2], nope_buf.at[i % 2], rope_buf.at[i % 2],
            o_buf.at[b % 2], lse_buf.at[b % 2],
            (po_buf.at[b % 2], pl_buf.at[b % 2]) if merge else None,
            r0=meta(i, _R0), r1=meta(i, _R1), pos=meta(i, _POS), kv_len=meta(i, _KVL),
            a0=meta(i, _A0), single=(meta(i, _FIRST) + meta(i, _LAST)) == 2,
            block=block, window=window, keys=keys, heads=heads, dim=dim,
            head_group=head_group, scale=scale, k_scale=k_scale, head_major=head_major,
        )  # fmt: skip

        @pl.when(meta(i, _LAST) == 1)
        def _():
            for cp in out_copies(b):
                cp.start()

    @pl.when(i == grid - 1)
    def _():
        nb = num_tokens // block
        for b in range(max(nb - 2, 0), nb):
            wait_out(b)


def _band_pass(
    q_ref, nope_ref, rope_ref, o_ref, lse_ref, prior, *, r0, r1, pos, kv_len, a0,
    single, block, window, keys, heads, dim, head_group, scale, k_scale, head_major,
):  # fmt: skip
    """Rows ``[r0, r1)`` of one token block over its key band; row ``r0`` is at ``pos``.
    ``head_major``: q, out and the prior out are ``[heads, block, d]``."""
    nope = nope_ref[...].reshape(keys * 4, 128).reshape(keys, NOPE_DIM)
    rope = rope_ref[...].reshape(keys, 128)
    k = jnp.concatenate(
        [
            pltpu.bitcast(nope, jnp.float8_e4m3fn),
            pltpu.bitcast(rope, jnp.float8_e4m3fn),
        ],
        axis=-1,
    )[:, :dim].astype(jnp.bfloat16)
    kpos = a0 + lax.broadcasted_iota(jnp.int32, (keys, 1), 0)
    # Rows outside the request (unwritten slots, other pages) may decode to NaN.
    k = jnp.where((kpos >= 0) & (kpos < kv_len), k, 0)
    v = k[:, :NOPE_DIM]
    # The band depends on (token, key) only; heads broadcast it.
    tok = lax.broadcasted_iota(jnp.int32, (block, keys), 0)
    kp = a0 + lax.broadcasted_iota(jnp.int32, (block, keys), 1)
    qpos = pos - r0 + tok
    valid = (kp <= qpos) & (kp > qpos - window) & (kp >= 0) & (tok >= r0) & (tok < r1)
    if head_major:
        _band_pass_heads(
            q_ref, k, v, o_ref, lse_ref, prior, valid, r0=r0, r1=r1, single=single,
            block=block, heads=heads, head_group=head_group, scale=scale,
            k_scale=k_scale,
        )  # fmt: skip
        return
    valid = valid[:, None, :]
    sel = lax.broadcasted_iota(jnp.int32, (block, head_group, 1), 0)
    sel = (sel >= r0) & (sel < r1)

    def run(merge):
        # One basic block over every head group, so groups overlap in the schedule.
        for g in range(heads // head_group):
            hs = pl.ds(g * head_group, head_group)
            out, lse = _attend_group(
                q_ref[:, hs, :], k, v, valid, scale=scale, k_scale=k_scale,
                prior=None
                if prior is None
                else (prior[0][:, hs, :], prior[1][:, hs][..., None]),
            )  # fmt: skip
            out, lse = out.astype(o_ref.dtype), lse[..., 0]
            if merge:
                out = jnp.where(sel, out, o_ref[:, hs, :])
                lse = jnp.where(sel[..., 0], lse, lse_ref[:, hs])
            o_ref[:, hs, :] = out
            lse_ref[:, hs] = lse

    pl.when(single)(functools.partial(run, False))
    pl.when(jnp.logical_not(single))(functools.partial(run, True))


def _band_pass_heads(
    q_ref, k, v, o_ref, lse_ref, prior, valid, *, r0, r1, single, block, heads,
    head_group, scale, k_scale,
):  # fmt: skip
    """_band_pass on head-major q / out / prior out ``[heads, block, d]``: rows
    (head, token), the band mask broadcast over the leading heads; lse stays
    ``[block, heads]``."""
    valid = valid[None]
    tok = lax.broadcasted_iota(jnp.int32, (block, 1), 0)
    sel_lse = (tok >= r0) & (tok < r1)
    sel = sel_lse[None]

    def run(merge):
        for g in range(heads // head_group):
            hs = pl.ds(g * head_group, head_group)
            pri = None
            if prior is not None:
                pri = (prior[0][hs], prior[1][:, hs].T[..., None])
            out, lse = _attend_group(
                q_ref[hs], k, v, valid, scale=scale, k_scale=k_scale, prior=pri
            )
            out, lse = out.astype(o_ref.dtype), lse[..., 0].T
            if merge:
                out = jnp.where(sel, out, o_ref[hs])
                lse = jnp.where(sel_lse, lse, lse_ref[:, hs])
            o_ref[hs] = out
            lse_ref[:, hs] = lse

    pl.when(single)(functools.partial(run, False))
    pl.when(jnp.logical_not(single))(functools.partial(run, True))


def _attend_group(q, k, v, valid, *, scale, k_scale, prior):
    """``q [block, heads, dim]`` (or [heads, block, dim]: rows are q's two leading
    dims) over the band ``k``: (out f32, lse) per row, merged with ``prior``
    (another key set's normalized out and ``lse [..., 1]``) when given; lse
    ``[..., 1]``."""
    block, heads, dim = q.shape
    keys = k.shape[0]
    rows = q.reshape(block * heads, dim)
    # Independent row slices: one 256-key matmul would keep a single MXU busy.
    split = math.gcd(_QK_SPLIT, block * heads // 16)
    part = block * heads // split
    s = jnp.concatenate(
        [
            jnp.einsum(
                "nd,md->nm", rows[i * part : (i + 1) * part], k,
                preferred_element_type=jnp.float32,
            )
            for i in range(split)
        ],
        axis=0,
    )  # fmt: skip
    s = jnp.where(valid, (s * scale).reshape(block, heads, keys), _NEG)
    m = jnp.max(s, axis=2, keepdims=True)
    p = jnp.exp(s - m)
    l_sum = jnp.sum(p, axis=2, keepdims=True)
    pv = jnp.einsum(
        "nm,md->nd", p.reshape(block * heads, keys).astype(jnp.bfloat16), v,
        preferred_element_type=jnp.float32,
    ).reshape(block, heads, NOPE_DIM)  # fmt: skip
    # A row without keys has m at the floor: zero output, floor lse.
    has = m > _NEG
    inv = jnp.where(has, k_scale * pltpu.reciprocal(l_sum, approx=True), 0.0)
    lse = jnp.where(has, m + jnp.log(l_sum), _NEG)
    if prior is None:
        return pv * inv, lse
    # kv_shard.merge_two_partials as this side's share 1 / (1 + exp(lse_p - lse)),
    # its 1/l folded in; the merged lse is not computed (the lse out is this side's).
    p_out = prior[0].astype(jnp.float32)
    share = 1.0 / (1.0 + jnp.exp(prior[1] - lse))
    return pv * (inv * share) + p_out * (1.0 - share), lse


def band_attention(
    q: jax.Array,  # [T, H, D]: absorbed nope (512) then rope, D = 576 or padded 640
    cache_nope: jax.Array,  # u8[pages, page_size, 4, 128]
    cache_rope: jax.Array,  # u8[pages, page_size // 4, 4, 128]
    kv_lens: jax.Array,  # i32[max_num_seqs]; counts this step's tokens
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]; [2] is the number of real requests
    *,
    window: int,
    sm_scale: float,
    k_scale: float,
    block: int = BLOCK,
    head_group: int = 64,
    prior: tuple[jax.Array, jax.Array] | None = None,
    head_major: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Each query over its request's positions ``(pos - window, pos]``:
    ``(out [T, H, 512] in q's dtype, lse f32[T, H])``, the empty-row lse the
    f32 floor. ``prior`` (normalized ``out [T, H, 512]``, natural-log ``lse
    [T, H]`` over a disjoint key set) is merged into ``out`` as one softmax;
    ``lse`` stays this side's. ``head_major``: q, prior out and out are
    ``[H, T, d]``; lse stays ``[T, H]``."""
    if head_major:
        heads, num_tokens, dim = q.shape
    else:
        num_tokens, heads, dim = q.shape
    num_pages, page_size = cache_nope.shape[:2]
    assert band_supported(num_tokens, page_size, block), (num_tokens, page_size)
    head_group = math.gcd(heads, head_group)
    keys = band_keys(block, window)
    tabs = _pass_tables(
        kv_lens, page_indices, cu_q_lens, distribution, num_tokens=num_tokens,
        block=block, window=window, page_size=page_size, num_pages=num_pages, keys=keys,
    )  # fmt: skip
    grid = num_tokens // block + kv_lens.shape[0] + 1
    kernel = functools.partial(
        _band_kernel, block=block, window=window, keys=keys, head_group=head_group,
        scale=sm_scale * k_scale, k_scale=k_scale, merge=prior is not None,
        head_major=head_major,
    )  # fmt: skip
    rows_shape = (heads, block) if head_major else (block, heads)
    nc = keys // CHUNK
    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    extra_in, extra_scratch = (), []
    if prior is not None:
        extra_in = (prior[0].astype(q.dtype), prior[1].astype(jnp.float32))
        extra_scratch = [
            pltpu.VMEM((2, *rows_shape, NOPE_DIM), q.dtype),
            pltpu.VMEM((2, block, heads), jnp.float32),
        ]
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(grid,),
            in_specs=[hbm_spec] * (3 + len(extra_in)),
            out_specs=[hbm_spec] * 2,
            scratch_shapes=[
                pltpu.VMEM((2, *rows_shape, dim), q.dtype),
                pltpu.VMEM((2, nc, CHUNK, 4, 128), jnp.uint8),
                pltpu.VMEM((2, nc, CHUNK // 4, 4, 128), jnp.uint8),
                pltpu.VMEM((2, *rows_shape, NOPE_DIM), q.dtype),
                pltpu.VMEM((2, block, heads), jnp.float32),
                *extra_scratch,
                pltpu.SemaphoreType.DMA((7, 2)),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct(
                (heads, num_tokens, NOPE_DIM)
                if head_major
                else (num_tokens, heads, NOPE_DIM),
                q.dtype,
            ),
            jax.ShapeDtypeStruct((num_tokens, heads), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=56 << 20
        ),
        name=f"mla_window_band_b{block}_w{window}"
        + ("_merge" if prior is not None else "")
        + ("_hm" if head_major else ""),
    )(tabs.meta, tabs.pages, tabs.offs, q, cache_nope, cache_rope, *extra_in)
