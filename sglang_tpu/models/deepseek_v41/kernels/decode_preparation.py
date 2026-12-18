# SPDX-License-Identifier: Apache-2.0
"""Experimental decode preparation boundaries for measured decode buckets.

These functions keep communication and SparseCore producers outside the
TensorCore preparation call. Callers retain their general-shape paths.

Every fused region asks `admit` before taking its fused path. Token buckets
below are the counts whose fused lowering and native parity were measured on
v7; layout contracts are checked by the region and passed in as a problem
string. A miss takes the native path.
"""

import logging

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

logger = logging.getLogger(__name__)

# Measured buckets per region. A count above a region's largest bucket is a
# prefill-sized call and falls back silently.
SWA_PACK_TOKENS = frozenset({96, 192, 288})
# The c256 bs-24 bucket, with SGLANG_TPU_DSV41_SWA_PACK_144 (bitwise).
_SWA_PACK_144_TOKENS = frozenset({144})
# (tokens, requests): both regions build token x request matrices.
SWA_BATCHES = frozenset({(96, 16), (192, 32), (288, 32), (288, 48)})
MAIN_RECORD_BATCHES = SWA_BATCHES
# The c256 bs-24 bucket, with SGLANG_TPU_DSV41_B24_FUSED_PATHS (bitwise).
_B24_MAIN_RECORD_BATCHES = frozenset({(144, 24)})


def main_record_batches() -> frozenset:
    """MAIN_RECORD_BATCHES, plus (144, 24) with SGLANG_TPU_DSV41_B24_FUSED_PATHS."""
    from sglang_tpu.envs import envs as tpu_envs

    if tpu_envs.SGLANG_TPU_DSV41_B24_FUSED_PATHS.get():
        return MAIN_RECORD_BATCHES | _B24_MAIN_RECORD_BATCHES
    return MAIN_RECORD_BATCHES


def swa_pack_tokens() -> frozenset:
    """SWA_PACK_TOKENS, plus 144 with SGLANG_TPU_DSV41_SWA_PACK_144. Every reader of
    the swa_pack buckets asks here, so they agree on which counts take the pack."""
    from sglang_tpu.envs import envs as tpu_envs

    if tpu_envs.SGLANG_TPU_DSV41_SWA_PACK_144.get():
        return SWA_PACK_TOKENS | _SWA_PACK_144_TOKENS
    return SWA_PACK_TOKENS


_SC_PACK_BUCKETS_LOGGED: set = set()


def sc_pack_takes_bucket(tokens: int) -> bool:
    """SGLANG_TPU_DSV41_SWA_SC_PACK_BUCKETS: whether a publish of ``tokens`` rows
    at a swa_pack_tokens() bucket takes the planned SparseCore pack instead of the
    fused sort + pack: the flag, and the SC pack taking this count (SWA_SC_PACK;
    paged_swa's row limit, raised by SWA_SC_PACK_EXTEND). Flag off it reads
    nothing else. Logged once per (rows, used)."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_SWA_SC_PACK_BUCKETS.get():
        return False
    from sglang_tpu.models.deepseek_v41.kernels.paged_swa import (
        SC_PACK_EXTEND_MAX_ROWS,
        SC_PACK_MAX_ROWS,
    )

    limit = (
        SC_PACK_EXTEND_MAX_ROWS
        if tpu_envs.SGLANG_TPU_DSV41_SWA_SC_PACK_EXTEND.get()
        else SC_PACK_MAX_ROWS
    )
    used = bool(tpu_envs.SGLANG_TPU_DSV41_SWA_SC_PACK.get()) and tokens <= limit
    if (tokens, used) not in _SC_PACK_BUCKETS_LOGGED:
        _SC_PACK_BUCKETS_LOGGED.add((tokens, used))
        logger.info("[dsv41] site=swa_sc_pack_buckets rows=%d used=%s", tokens, used)
    return used


# The main-record kernel's one-hot gather costs O(T * requests * columns);
# smaller page tables than the largest measured one are strictly cheaper.
MAIN_RECORD_MAX_COLUMNS = 772
# SGLANG_TPU_DSV41_MAIN_RECORDS_SMALL_FUSED: the verify buckets of 1-4 requests x 6
# rows (the TP8 layout's), whose page tables run to 4096 columns; T * requests *
# columns stays below the largest bucket above. Lowering-checked, not yet timed.
SMALL_MAIN_RECORD_BATCHES = frozenset({(6, 1), (12, 2), (18, 3), (24, 4)})
SMALL_MAIN_RECORD_MAX_COLUMNS = 4096

_reported: set[tuple[str, str]] = set()


def admit(
    region: str,
    problem: str | None = None,
    *,
    tokens: int | tuple[int, ...] | None = None,
    buckets: frozenset | None = None,
    backend: bool = True,
    report: bool = True,
) -> bool:
    """Whether ``region`` takes its fused path.

    ``problem`` names a violated layout contract. ``tokens`` is checked
    against ``buckets``; any hashable bucket key works, with ``tokens`` an
    int or a tuple whose first item is the token count. ``backend`` requires
    a TPU. A decode-sized miss is logged once per reason. ``report=False``
    marks a region whose miss takes another tuned path, so it does not log.
    """
    if backend and jax.default_backend() != "tpu":
        return False  # interpret/CPU runs always take the native path
    if problem is None and buckets is not None and tokens not in buckets:
        count = tokens[0] if isinstance(tokens, tuple) else tokens
        largest = max(b[0] if isinstance(b, tuple) else b for b in buckets)
        if count is not None and count > largest:
            return False
        problem = f"{tokens} is not a measured bucket {sorted(buckets)}"
    if problem is None:
        return True
    if not report:
        return False
    if (region, problem) not in _reported:
        _reported.add((region, problem))
        logger.warning("DSv4.1 decode fusion '%s' falls back: %s", region, problem)
    return False


def first_problem(*checks: tuple[bool, str]) -> str | None:
    """Description of the first failed ``(ok, description)`` layout check."""
    return next((description for ok, description in checks if not ok), None)


def take_along(values, indices, axis):
    """Explicit batched gather; retain singleton dimensions for Mosaic."""
    batch = tuple(i for i in range(values.ndim) if i != axis)
    return lax.gather(
        values,
        indices[..., None],
        lax.GatherDimensionNumbers(
            offset_dims=(),
            collapsed_slice_dims=(axis,),
            start_index_map=(axis,),
            operand_batching_dims=batch,
            start_indices_batching_dims=batch,
        ),
        slice_sizes=(1,) * values.ndim,
        mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS,
    )


def fuse_function(fn, args, *, name, interpret=False):
    """Real Pallas boundary, with the same externally visible array outputs."""
    out_shape = jax.eval_shape(fn, *args)
    leaves, tree = jax.tree.flatten(out_shape)

    def kernel(*refs):
        outputs = fn(*(r[...] for r in refs[: len(args)]))
        for ref, value in zip(refs[len(args) :], jax.tree.leaves(outputs)):
            ref[...] = value

    call = pl.pallas_call(
        kernel,
        out_shape=tuple(leaves),
        name=name,
        interpret=interpret,
        compiler_params=None if interpret else _half_vmem(),
    )
    return lambda *xs: jax.tree.unflatten(tree, call(*xs))


def _half_vmem() -> pltpu.CompilerParams:
    return pltpu.CompilerParams(
        vmem_limit_bytes=pltpu.get_tpu_info().vmem_capacity_bytes // 2
    )


def pack_matrix(records, values, *, base, capacity, padded):
    n = values.shape[0]
    local = jnp.where(
        (max(base, 64) <= records.T) & (base + capacity > records.T),
        records.T - base,
        capacity,
    )
    idx = jnp.arange(n, dtype=jnp.int32)[:, None]
    ranks = jnp.sum(
        (local > local.T) | ((local == local.T) & (idx > idx.T)), axis=1, keepdims=True
    )
    permutation = idx == ranks.T
    ids = jnp.sum(jnp.where(permutation, local.T, 0), axis=1, keepdims=True)
    next_ids = jnp.concatenate((ids[1:], jnp.full((1, 1), capacity, jnp.int32)), axis=0)
    pairs = ids // 2
    boundary = (ids < capacity) & (
        jnp.concatenate(
            (jnp.ones((1, 1), jnp.int32), (pairs[1:] != pairs[:-1]).astype(jnp.int32)),
            axis=0,
        )
        != 0
    )
    even = ids % 2 == 0
    odd = (~even) | (next_ids // 2 == pairs)
    value_bits = lax.bitcast_convert_type(values, jnp.uint16).astype(jnp.uint32)
    bits = jnp.dot(
        permutation.astype(jnp.float32),
        value_bits.astype(jnp.float32),
        precision=lax.Precision.HIGHEST,
    ).astype(jnp.uint32)
    next_bits = jnp.concatenate((bits[1:], jnp.zeros((1, 512), jnp.uint32)), axis=0)
    low = jnp.where(even, bits, jnp.uint32(0))
    high = jnp.where(odd, jnp.where(even, next_bits, bits), jnp.uint32(0))
    words = lax.bitcast_convert_type(low | (high << 16), jnp.int32)
    masks = jnp.where(even, jnp.int32(65535), jnp.int32(0)) | jnp.where(
        odd, jnp.int32(-65536), jnp.int32(0)
    )
    return (
        jnp.pad(
            jnp.where(boundary, pairs, -1),
            ((0, padded - n), (0, 0)),
            constant_values=-1,
        ),
        jnp.broadcast_to(jnp.pad(masks, ((0, padded - n), (0, 0))), (padded, 512)),
        jnp.pad(words, ((0, padded - n), (0, 0))),
    )


def main_records_call(xs, *, page_size):
    selected, pages, starts = xs
    t, k = selected.shape
    body = _main_records_body(t, pages.shape, page_size)
    fused = fuse_function(body, xs, name="dsv41_main_records_matrix")

    def call(*xs):
        records, counts = fused(*xs)
        return records, counts.reshape(t)

    return call


def main_records_masked_call(
    xs, *, page_size, compress_ratio, interpret=False, pipelined=False
):
    """``main_records_call`` over (selected, positions, pages, starts) that first
    drops the ids at or past each token's compressed length, as the CSA2 gather
    callers do before ``prepare_main_records``: one Pallas call for the mask,
    the page lookup, the records and the valid counts."""
    if pipelined:
        return main_records_masked_pipelined_call(
            xs,
            page_size=page_size,
            compress_ratio=compress_ratio,
            interpret=interpret,
        )
    selected, positions, pages, starts = xs
    t, k = selected.shape
    records_of = _main_records_body(t, pages.shape, page_size)

    def body(sel, pos, table, boundaries):
        lengths = (pos + 1) // compress_ratio
        sel = jnp.where(sel < lengths[:, None], sel, -1)
        return records_of(sel, table, boundaries)

    fused = fuse_function(
        body, xs, name="dsv41_main_records_masked", interpret=interpret
    )

    def call(*xs):
        records, counts = fused(*xs)
        return records, counts.reshape(t)

    return call


# Right-sized scoped VMEM budget for the pipelined main-records kernel (~0.5 MiB
# actual working set vs 32 MiB _half_vmem()), keeping XLA MSA buffers resident.
_MAIN_RECORDS_PIPE_VMEM_BYTES = 2 << 20


def main_records_masked_pipelined_call(
    xs,
    *,
    page_size: int,
    compress_ratio: int,
    hbm_pages: bool = True,
    early_stop_chunks: int = 8,
    interpret: bool = False,
):
    """Pipelined low-VMEM ``dsv41_main_records_masked`` (100% bit-exact).

    Eliminates XLA memory-space-assignment (MSA) serialized copy-done stalls
    and 32 MiB ``_half_vmem()`` VMEM evictions:
    - Pins the ``[requests, pps]`` page table in HBM (when ``hbm_pages=True``)
      and launches a single aligned async HBM->VMEM DMA at kernel entry,
      overlapping it with the mask/index preamble and early ``counts`` write.
    - Right-sizes ``vmem_limit_bytes`` from 32 MiB down to 2 MiB and sets
      ``disable_bounds_checks=True``.
    - Replaces the 4 byte-limb MXU matmuls and ``[T, pps]`` window allocation
      with precomputed ``req_masks`` VPU row selects.
    - Precomputes ``page_hi = page >> 7`` and ``page_lo = page & 127`` once,
      removing per-chunk ``sub``/``clip``/``>=``/``<``/``&`` VPU ops, and uses
      power-of-2 bitshifts for ``compress_ratio`` and ``page_size``.
    - Uses a static 2-block early stop (``max(page_hi) >= early_stop_chunks``)
      to skip chunks 8..31 on contexts <= 1024 pages without dynamic ``fori_loop``
      scheduling overhead.
    """
    from sglang_tpu.pallas_hbm_pin import with_hbm_pins

    selected, positions, pages, starts = xs
    t, k = selected.shape
    requests, pps = pages.shape
    padded_pps = -(-pps // 128) * 128
    n_chunks = padded_pps // 128

    pow2_page = page_size > 0 and (page_size & (page_size - 1)) == 0
    pshift = page_size.bit_length() - 1 if pow2_page else 0
    pmask = page_size - 1
    pow2_cr = compress_ratio > 0 and (compress_ratio & (compress_ratio - 1)) == 0
    cr_shift = compress_ratio.bit_length() - 1 if pow2_cr else 0

    def _preamble(sel, pos, boundaries):
        lengths = (pos + 1) >> cr_shift if pow2_cr else (pos + 1) // compress_ratio
        sel = jnp.where(sel < lengths[:, None], sel, -1)
        token = jnp.arange(t, dtype=jnp.int32)
        req = jnp.sum(token[:, None] >= boundaries[None, 1:], axis=1)
        req = jnp.minimum(req, requests - 1)
        valid = (sel >= 0) & (token[:, None] < boundaries[-1])
        logical = jnp.maximum(sel, 0)
        if pow2_page:
            page = jnp.clip(logical >> pshift, 0, pps - 1)
            offset = logical & pmask
        else:
            page = jnp.clip(logical // page_size, 0, pps - 1)
            offset = logical % page_size
        counts = jnp.sum(valid, axis=1, keepdims=True, dtype=jnp.int32).T
        return req, valid, page >> 7, page & 127, offset, counts

    def _finish(valid, physical, offset):
        if pow2_page:
            return jnp.where(valid, (physical << pshift) | offset, -1)
        return jnp.where(valid, physical * page_size + offset, -1)

    def _lookup(tab, req, page_hi, page_lo):
        req_masks = [req[:, None] == r for r in range(1, requests)]

        def _row_sel(chunk_r):
            out = jnp.broadcast_to(chunk_r[0:1, :], (t, 128))
            for r, m in enumerate(req_masks, start=1):
                out = jnp.where(m, chunk_r[r : r + 1, :], out)
            return out

        def _run_range(c_lo, c_hi, physical):
            for c in range(c_lo, c_hi):
                chunk_t = _row_sel(tab[:, c * 128 : (c + 1) * 128])
                val = take_along(chunk_t, page_lo, axis=1)
                physical = jnp.where(page_hi == c, val, physical)
            return physical

        chunk0 = _row_sel(tab[:, 0:128])
        physical = take_along(chunk0, page_lo, axis=1)
        split = int(early_stop_chunks)
        if split <= 0 or n_chunks <= split:
            return _run_range(1, n_chunks, physical)

        physical = _run_range(1, split, physical)
        max_hi = jnp.max(page_hi)
        return lax.cond(
            max_hi >= split,
            lambda p: _run_range(split, n_chunks, p),
            lambda p: p,
            physical,
        )

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    cparams = (
        None
        if interpret
        else pltpu.CompilerParams(
            vmem_limit_bytes=_MAIN_RECORDS_PIPE_VMEM_BYTES,
            disable_bounds_checks=True,
        )
    )

    if hbm_pages:

        def kernel(
            sel_ref, pos_ref, tab_hbm, bnd_ref, rec_ref, cnt_ref, tab_v, sem_tab
        ):
            c_tab = pltpu.make_async_copy(tab_hbm, tab_v, sem_tab.at[0])
            c_tab.start()
            req, valid, page_hi, page_lo, offset, counts = _preamble(
                sel_ref[...], pos_ref[...], bnd_ref[...]
            )
            cnt_ref[...] = counts
            c_tab.wait()
            physical = _lookup(tab_v[...], req, page_hi, page_lo)
            rec_ref[...] = _finish(valid, physical, offset)

        call = pl.pallas_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((t, k), jnp.int32),
                jax.ShapeDtypeStruct((1, t), jnp.int32),
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(),
                in_specs=[vmem, vmem, hbm, vmem],
                out_specs=(vmem, vmem),
                scratch_shapes=[
                    pltpu.VMEM((requests, padded_pps), jnp.int32),
                    pltpu.SemaphoreType.DMA((1,)),
                ],
            ),
            compiler_params=cparams,
            interpret=interpret,
            name="dsv41_main_records_masked_pipe_hbm",
        )
        if not interpret:
            call = with_hbm_pins(call, (2,))
    else:

        def kernel(sel_ref, pos_ref, tab_ref, bnd_ref, rec_ref, cnt_ref):
            req, valid, page_hi, page_lo, offset, counts = _preamble(
                sel_ref[...], pos_ref[...], bnd_ref[...]
            )
            physical = _lookup(tab_ref[...], req, page_hi, page_lo)
            rec_ref[...] = _finish(valid, physical, offset)
            cnt_ref[...] = counts

        call = pl.pallas_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((t, k), jnp.int32),
                jax.ShapeDtypeStruct((1, t), jnp.int32),
            ),
            in_specs=[vmem, vmem, vmem, vmem],
            out_specs=(vmem, vmem),
            compiler_params=cparams,
            interpret=interpret,
            name="dsv41_main_records_masked_pipe_vmem",
        )

    def call_fn(sel, pos, tab, bounds):
        if padded_pps != pps:
            tab = jnp.pad(tab, ((0, 0), (0, padded_pps - pps)))
        records, counts = call(sel, pos, tab, bounds)
        return records, counts.reshape(t)

    return call_fn


def _main_records_body(t, pages_shape, page_size):
    requests, pps = pages_shape
    padded_pps = (pps + 127) // 128 * 128

    def body(sel, table, boundaries):
        token = jnp.arange(t, dtype=jnp.int32)
        req = jnp.sum(token[:, None] >= boundaries[None, 1:], axis=1)
        req = jnp.minimum(req, requests - 1)
        onehot = (req[:, None] == jnp.arange(requests)[None, :]).astype(jnp.bfloat16)
        table = jnp.pad(table, ((0, 0), (0, padded_pps - pps)))
        window = jnp.zeros((t, padded_pps), jnp.int32)
        # Four exact byte limbs preserve every INT32 page id, including -1.
        # 4*2*T*requests*padded_pps = 56.6 MFLOP for this shape.
        for shift in (0, 8, 16, 24):
            limb = ((table >> shift) & 255).astype(jnp.bfloat16)
            gathered = jnp.dot(onehot, limb, preferred_element_type=jnp.float32).astype(
                jnp.int32
            )
            window = window | (gathered << shift)
        valid = (sel >= 0) & (token[:, None] < boundaries[-1])
        logical = jnp.maximum(sel, 0)
        page = jnp.clip(logical // page_size, 0, pps - 1)
        physical = jnp.zeros_like(page)
        for c in range(padded_pps // 128):
            local = page - c * 128
            chunk = window[:, c * 128 : (c + 1) * 128]
            value = take_along(chunk, jnp.clip(local, 0, 127), axis=1)
            physical = jnp.where((local >= 0) & (local < 128), value, physical)
        records = jnp.where(valid, physical * page_size + logical % page_size, -1)
        return records, jnp.sum(valid, axis=1, keepdims=True, dtype=jnp.int32).T

    return body


# SGLANG_TPU_DSV41_MAIN_RECORDS_WIDE admits every decode-sized call (at most
# this many tokens, any request count) with a page table up to this width.
MAIN_RECORD_WIDE_MAX_TOKENS = 384
MAIN_RECORD_WIDE_MAX_COLUMNS = 4096


# CSA2 main selections are [T, 512] (prepare_main_records' fused-path contract).
MAIN_RECORD_SELECTION_WIDTH = 512


def main_records_wide_admits(
    tokens: int, table_shape: tuple, width: int = MAIN_RECORD_SELECTION_WIDTH
) -> tuple[bool, str]:
    """SGLANG_TPU_DSV41_MAIN_RECORDS_WIDE's layout admission (prepare_main_records,
    trace time): (admitted, why not)."""
    if tokens > MAIN_RECORD_WIDE_MAX_TOKENS:
        return False, "extend_rows"
    if width != MAIN_RECORD_SELECTION_WIDTH:
        return False, f"selection width {width}"
    if len(table_shape) != 2 or table_shape[1] > MAIN_RECORD_WIDE_MAX_COLUMNS:
        return False, (
            f"page table {list(table_shape)} exceeds "
            f"{MAIN_RECORD_WIDE_MAX_COLUMNS} columns"
        )
    return True, ""


_MAIN_RECORDS_WIDE_LOGGED: set[tuple] = set()


def note_main_records_wide(tokens: int, table_shape: tuple, used: bool) -> None:
    """One engagement line per traced (rows, page table, used)."""
    key = (tokens, tuple(table_shape), used)
    if key not in _MAIN_RECORDS_WIDE_LOGGED:
        _MAIN_RECORDS_WIDE_LOGGED.add(key)
        logger.info(
            "[dsv41] site=main_records_wide rows=%d table=%s used=%s",
            tokens,
            list(table_shape),
            used,
        )


def main_records_wide_call(xs, *, page_size):
    """``main_records_call`` for wide page tables. The one-hot byte-limb window
    is built one 128-page chunk at a time (the four limbs in one matmul), and only
    up to the chunk of the largest selected page, which the kernel reduces and
    uses as its loop's trip count. Chunks past it select nothing, so the records
    and counts are the same, and neither the [T, columns] window nor the unused
    chunks are materialized."""
    selected, pages, starts = xs
    t, k = selected.shape
    requests, pps = pages.shape
    rows = -(-requests // 8) * 8
    padded_pps = -(-pps // 128) * 128

    def kernel(sel_ref, table_ref, bounds_ref, records_ref, counts_ref):
        sel = sel_ref[...]
        boundaries = bounds_ref[...]
        token = jnp.arange(t, dtype=jnp.int32)
        ends = boundaries[1:] - boundaries[0]
        req = jnp.sum(ends[None, :] <= token[:, None], axis=1, dtype=jnp.int32)
        req = jnp.minimum(req, requests - 1)
        onehot = (req[:, None] == jnp.arange(rows)[None, :]).astype(jnp.bfloat16)
        valid = (sel >= 0) & (token[:, None] < boundaries[-1])
        logical = jnp.maximum(sel, 0)
        page = jnp.clip(logical // page_size, 0, pps - 1)

        def chunk(c, physical):
            start = pl.multiple_of(c * 128, 128)
            table = table_ref[:, pl.ds(start, 128)]
            # Four exact byte limbs preserve every INT32 page id, including -1.
            limbs = jnp.concatenate(
                [(table >> shift) & 255 for shift in (0, 8, 16, 24)], axis=1
            ).astype(jnp.bfloat16)
            gathered = jnp.dot(
                onehot, limbs, preferred_element_type=jnp.float32
            ).astype(jnp.int32)
            window = (
                gathered[:, 0:128]
                | (gathered[:, 128:256] << 8)
                | (gathered[:, 256:384] << 16)
                | (gathered[:, 384:512] << 24)
            )
            local = page - c * 128
            value = take_along(window, jnp.clip(local, 0, 127), axis=1)
            return jnp.where((local >= 0) & (local < 128), value, physical)

        trips = jnp.max(page) // 128 + 1
        physical = lax.fori_loop(0, trips, chunk, jnp.zeros_like(page))
        records_ref[...] = jnp.where(
            valid, physical * page_size + logical % page_size, -1
        )
        counts_ref[...] = jnp.sum(valid, axis=1, keepdims=True, dtype=jnp.int32).T

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    fused = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((t, k), jnp.int32),
            jax.ShapeDtypeStruct((1, t), jnp.int32),
        ),
        in_specs=[vmem, vmem, vmem],
        out_specs=(vmem, vmem),
        compiler_params=_half_vmem(),
        name="dsv41_main_records_wide",
    )

    def call(selected, pages, starts):
        if (rows, padded_pps) != (requests, pps):
            pages = jnp.pad(pages, ((0, rows - requests), (0, padded_pps - pps)))
        records, counts = fused(selected, pages, starts)
        return records, counts.reshape(t)

    return call


def _swa_capacities(banks):
    info = pltpu.get_tpu_info().sparse_core
    assert info is not None
    lanes_cores = info.num_lanes * info.num_cores * info.num_subcores
    return tuple(bank.shape[0] * bank.shape[1] for bank in banks), lanes_cores


def swa_pack(banks, records, values):
    capacities, lanes_cores = _swa_capacities(banks)
    padded = (values.shape[0] + lanes_cores - 1) // lanes_cores * lanes_cores

    def body(records, values):
        result, base = [], 0
        for capacity in capacities:
            result.append(
                pack_matrix(
                    records, values, base=base, capacity=capacity, padded=padded
                )
            )
            base += capacity
        return tuple(result)

    prepared = fuse_function(
        body, (records[None, :], values), name="decode_swa_sort_pack"
    )(records[None, :], values)
    return tuple((p[0].reshape(-1), *p[1:]) for p in prepared)
