# SPDX-License-Identifier: Apache-2.0
"""SparseCore weighted top-k combine of an EP rank's owned rows, written as bf16.

``owned_gather_reduce(x, sorted_pos, topk_weights, num_owned, topk)[t]`` is the
weighted sum, in slot order, of ``x[sorted_pos[s]] * topk_weights[s]`` over the
slots ``s`` of token ``t`` with ``sorted_pos[s] < num_owned``, accumulated in f32
and rounded once to bf16; a token with no owned slot gets zeros. Rows of ``x`` at
or past ``num_owned`` are never read. This is ``ragged_gather_reduce_v2`` with
``valid_rows_mask = sorted_pos < num_owned`` followed by its wrapper's masked
f32 -> bf16 pass, bit for bit, without that kernel's TensorCore work:

- the validity sort and masks: each vector subcore compacts its own slots with
  ``store_compressed``;
- the f32 [T + 32, H] output and the TensorCore pass that masks it and casts it
  to bf16 (0.098 ms per GLM LoopLM layer at 8192 tokens on tpu7x): each subcore
  accumulates a block of tokens in a VMEM tile and DMAs it out as bf16 row pairs,
  zeros included, so every output row is written once by one DMA;
- the per-source-row scatter DMAs (one per owned row, half of them to garbage
  rows at EP8);
- ``core_map``'s aliased ``lax.empty`` output, which XLA can copy in a large graph
  (``core_map_helper``): this kernel goes through ``pl.kernel``.

Layout: token blocks of ``block_tokens`` go round-robin to the 32 vector subcores
(interleaved, so routing locality inside a chunk does not load one subcore). A
subcore compacts all its blocks once, zeroes a f32 [block_tokens, col_chunk] tile
per block, then per column chunk gathers the block's owned rows 16 at a time (u32
row pairs, as ``ragged_gather_reduce_v2`` does), accumulates them in registers in
slot order (the running sum of a token continues across 16-row steps through the
tile), packs the tile into bf16 row pairs and starts one DMA to the output.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

# Tokens per block and columns per tile pass. VMEM per subcore (512 KiB on
# tpu7x) holds the f32 tile [block_tokens + 8, col_chunk], its packed copy and
# the double-buffered 16-row gather. tpu7x, GLM LoopLM 8192 x 6144: 32 x 1024 is
# 6-12% faster than 64 x 512 and 128 x 256 is slower, as are two gathers per step
# (streams=2; 32 x 1024 x 2 does not fit).
DEFAULT_BLOCK_TOKENS = 32
DEFAULT_COL_CHUNK = 1024


def supported(
    x: jax.Array,
    topk: int,
    block_tokens: int = DEFAULT_BLOCK_TOKENS,
    col_chunk: int = DEFAULT_COL_CHUNK,
) -> bool:
    """Whether ``owned_gather_reduce`` takes ``x`` (else use ragged_gather_reduce_v2)."""
    sc = pltpu.get_tpu_info().sparse_core
    if sc is None or sc.num_lanes != 16:
        return False
    n, h = x.shape
    if x.dtype != jnp.bfloat16 or n % topk:
        return False
    tokens = n // topk
    return (
        16 % topk == 0
        and block_tokens % 16 == 0
        and tokens % block_tokens == 0
        and h % col_chunk == 0
        and col_chunk % 128 == 0
        and n % 2 == 0
    )


def _kernel(
    x_hbm,  # bf16 [n, h]
    pos_hbm,  # i32 [n]: sorted row of each slot
    w_hbm,  # f32 [n]: routing weight of each slot
    owned_hbm,  # i32 [16]: num_owned, broadcast
    out_hbm,  # bf16 [tokens, h]
    pos_v,
    w_v,
    src_l,
    wl_l,
    tok_l,
    fst_l,
    owned_v,
    blk_start,
    blk_end,
    pending,
    tile,
    stage,
    in_sem,
    out_sem,
    *,
    topk: int,
    block_tokens: int,
    col_chunk: int,
    num_blocks: int,
    streams: int,
):
    lanes = 16
    step_rows = lanes * streams
    num_cores = lax.axis_size(("core", "subcore"))
    core = lax.axis_index(("core", "subcore"))
    slots_per_block = block_tokens * topk
    h = x_hbm.shape[1]
    num_col_chunks = h // col_chunk
    pairs = block_tokens // 2
    dummy_row = block_tokens  # tile row for padding rows; never packed
    # Blocks core, core + num_cores, ... (interleaved over the chunk).
    my_blocks = (num_blocks - core + num_cores - 1) // num_cores

    def block_of(j):
        return core + j * num_cores

    # Phase 1: stage this subcore's slots (sorted rows, weights) and num_owned.
    cp = pltpu.make_async_copy(owned_hbm, owned_v, in_sem.at[0])
    cp.start()
    cp.wait()
    num_owned = owned_v[...][0]

    def load_copies(j):
        src = pl.ds(block_of(j) * slots_per_block, slots_per_block)
        dst = pl.ds(j * slots_per_block, slots_per_block)
        return (
            pltpu.make_async_copy(pos_hbm.at[src], pos_v.at[dst], in_sem.at[0]),
            pltpu.make_async_copy(w_hbm.at[src], w_v.at[dst], in_sem.at[1]),
        )

    def start_loads(j, carry):
        for c in load_copies(j):
            c.start()
        return carry

    def wait_loads(j, carry):
        for c in load_copies(j):
            c.wait()
        return carry

    lax.fori_loop(0, my_blocks, start_loads, 0)
    lax.fori_loop(0, my_blocks, wait_loads, 0)

    # Phase 2: compact the owned slots in slot order. Per entry: sorted row,
    # weight, subcore-local token id (j * block_tokens + token in block), and
    # whether it is the token's first owned slot. A 16-slot vector holds whole
    # tokens (16 % topk == 0), so the first-slot test stays inside the vector.
    lane = lax.iota(jnp.int32, lanes)
    tok_in_vec = lane // topk

    def compact_vector(i, cnt, j):
        off = i * lanes
        pos = pos_v[pl.ds(j * slots_per_block + off, lanes)]
        w = w_v[pl.ds(j * slots_per_block + off, lanes)]
        owned = pos < num_owned
        seen = jnp.cumsum(owned.astype(jnp.int32))  # inclusive count over lanes
        # Owned count of the earlier tokens of this vector, per lane.
        before = jnp.zeros((lanes,), jnp.int32)
        for t in range(1, lanes // topk):
            before = jnp.where(tok_in_vec >= t, seen[t * topk - 1], before)
        first = (owned & (seen - before == 1)).astype(jnp.int32)
        tok = j * block_tokens + off // topk + tok_in_vec
        dst = pl.ds(cnt, lanes)
        plsc.store_compressed(src_l.at[dst], pos, mask=owned)
        plsc.store_compressed(wl_l.at[dst], w, mask=owned)
        plsc.store_compressed(tok_l.at[dst], tok, mask=owned)
        plsc.store_compressed(fst_l.at[dst], first, mask=owned)
        return cnt + plsc.all_reduce_population_count(owned)[0]

    all_lanes = lane >= 0

    def pad(cnt):
        # Entries past a block's end: a valid gather row (0), never accumulated.
        dst = pl.ds(cnt, lanes)
        plsc.store_compressed(
            src_l.at[dst], jnp.zeros((lanes,), jnp.int32), mask=all_lanes
        )
        plsc.store_compressed(
            tok_l.at[dst], jnp.full((lanes,), -1, jnp.int32), mask=all_lanes
        )
        plsc.store_compressed(
            fst_l.at[dst], jnp.ones((lanes,), jnp.int32), mask=all_lanes
        )
        plsc.store_compressed(
            wl_l.at[dst], jnp.zeros((lanes,), jnp.float32), mask=all_lanes
        )

    def compact_block(j, cnt):
        # Each block's entries start 16-aligned: the steps then load aligned
        # vectors; the last step's extra rows read the padding.
        cnt = pl.cdiv(cnt, lanes) * lanes
        blk_start[j] = cnt
        cnt = lax.fori_loop(
            0, slots_per_block // lanes, lambda i, c: compact_vector(i, c, j), cnt
        )
        blk_end[j] = cnt
        for st in range(streams):
            pad(cnt + st * lanes)
        return cnt

    lax.fori_loop(0, my_blocks, compact_block, jnp.int32(0))

    # Phase 3: per block, per column chunk: zero the tile, accumulate the
    # block's owned rows 16 at a time, pack, write.
    x_u32 = x_hbm.bitcast(jnp.uint32)  # [n / 2, h]: bf16 row pairs
    out_u32 = out_hbm.bitcast(jnp.uint32)  # [tokens / 2, h]
    pending[0] = 0

    def out_copy(pair0, c):
        return pltpu.make_async_copy(
            stage,
            out_u32.at[pl.ds(pair0, pairs), pl.ds(c * col_chunk, col_chunk)],
            out_sem.at[0],
        )

    def run_block(j, carry):
        start = blk_start[j]
        end = blk_end[j]
        num_steps = jnp.maximum(pl.cdiv(end - start, step_rows), 1)
        tok0 = j * block_tokens
        pair0 = block_of(j) * pairs

        def body(*gather_refs):
            c = pl.program_id(0)
            s = pl.program_id(1)

            # Zero once per block: a token with an owned row gets its first row's
            # product (not a sum) in every column pass, and the rows of tokens
            # without one are never written, so they stay zero for every chunk.
            @pl.when((s == 0) & (c == 0))
            def _():
                @plsc.parallel_loop(0, col_chunk, step=lanes)
                def _(col):
                    zeros = jnp.zeros((lanes,), jnp.float32)
                    for r in range(block_tokens):
                        tile[r, pl.ds(col, lanes)] = zeros

            meta = []
            for st in range(streams):
                base = start + (s * streams + st) * lanes
                rows = pl.ds(base, lanes)
                valid = base + lane < end
                meta.append(
                    (
                        jnp.where(valid, tok_l[rows] - tok0, dummy_row),
                        jnp.where(valid, fst_l[rows], 1),
                        wl_l[rows],
                        # The wanted bf16 row is the low (even) or high (odd) half.
                        jnp.where(jnp.bitwise_and(src_l[rows], 1) == 0, 16, 0),
                    )
                )

            @plsc.parallel_loop(0, col_chunk, step=lanes)
            def _(col):
                cols = pl.ds(col, lanes)
                # Running sum of a token continued from the previous step.
                acc = tile[meta[0][0][0], cols]
                for gather_ref, (row_v, fst_v, w_vec, shift_v) in zip(
                    gather_refs, meta
                ):
                    for r in range(lanes):
                        val = gather_ref[r, cols]
                        data = plsc.bitcast(
                            jnp.bitwise_and(
                                jnp.left_shift(val, shift_v[r].astype(jnp.uint32)),
                                jnp.uint32(0xFFFF0000),
                            ),
                            jnp.float32,
                        )
                        d = data * w_vec[r]
                        acc = jnp.where(fst_v[r] != 0, d, acc + d)
                        tile[row_v[r], cols] = acc

            @pl.when(s == num_steps - 1)
            def _():
                @pl.when(pending[0] != 0)
                def _():
                    out_copy(0, 0).wait()

                @plsc.parallel_loop(0, col_chunk, step=lanes)
                def _(col):
                    cols = pl.ds(col, lanes)
                    for q in range(pairs):
                        packed = plsc.pack(
                            tile[2 * q, cols],
                            tile[2 * q + 1, cols],
                            format=plsc.PackFormat.INTERLEAVED,
                            preferred_element_type=jnp.bfloat16,
                        )
                        stage[q, cols] = plsc.bitcast(packed, jnp.uint32)

                out_copy(pair0, c).start()
                pending[0] = 1

        pltpu.emit_pipeline(
            body,
            grid=(num_col_chunks, num_steps),
            # One Indirect gather of 16 rows per stream: more reads in flight.
            in_specs=tuple(
                pl.BlockSpec(
                    (pl.Indirect(lanes), col_chunk),
                    lambda c, s, st=st: (
                        jnp.right_shift(
                            src_l[pl.ds(start + (s * streams + st) * lanes, lanes)], 1
                        ),
                        c,
                    ),
                )
                for st in range(streams)
            ),
        )(*([x_u32] * streams))
        return carry

    lax.fori_loop(0, my_blocks, run_block, 0)

    @pl.when(pending[0] != 0)
    def _():
        out_copy(0, 0).wait()


@functools.partial(
    jax.jit, static_argnames=("topk", "block_tokens", "col_chunk", "streams")
)
def owned_gather_reduce(
    x: jax.Array,
    sorted_pos: jax.Array,
    topk_weights: jax.Array,
    num_owned: jax.Array,
    topk: int,
    block_tokens: int = DEFAULT_BLOCK_TOKENS,
    col_chunk: int = DEFAULT_COL_CHUNK,
    streams: int = 1,
) -> jax.Array:
    """Weighted top-k sum of the owned rows of ``x`` per token, as bf16.

    Args:
      x: bf16 [n, h], the expert-major GMM2 rows; rows at or past
        ``num_owned`` are never read.
      sorted_pos: i32 [n], the row of ``x`` holding slot ``s`` (token
        ``s // topk``).
      topk_weights: [n // topk, topk] or [n] routing weights (bf16 or f32).
      num_owned: i32 scalar or [1]; slot ``s`` is owned iff
        ``sorted_pos[s] < num_owned``.
      topk: slots per token.

    Returns:
      bf16 [n // topk, h].
    """
    assert supported(x, topk, block_tokens, col_chunk), (x.shape, x.dtype, topk)
    assert sorted_pos.shape == (x.shape[0],), (sorted_pos.shape, x.shape)
    sc = pltpu.get_tpu_info().sparse_core
    n, h = x.shape
    tokens = n // topk
    num_cores = sc.num_cores * sc.num_subcores
    num_blocks = tokens // block_tokens
    blocks_per_core = pl.cdiv(num_blocks, num_cores)
    list_len = blocks_per_core * (block_tokens * topk + 16) + 16 * streams
    weights = topk_weights.reshape(-1).astype(jnp.float32)
    owned_end = jnp.broadcast_to(num_owned.astype(jnp.int32).reshape(-1)[:1], (16,))
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core",
        subcore_axis_name="subcore",
        num_cores=sc.num_cores,
        num_subcores=sc.num_subcores,
    )
    return pl.kernel(
        functools.partial(
            _kernel,
            topk=topk,
            block_tokens=block_tokens,
            col_chunk=col_chunk,
            num_blocks=num_blocks,
            streams=streams,
        ),
        out_type=jax.ShapeDtypeStruct((tokens, h), jnp.bfloat16),
        mesh=mesh,
        scratch_types=[
            pltpu.VMEM((blocks_per_core * block_tokens * topk,), jnp.int32),  # pos_v
            pltpu.VMEM((blocks_per_core * block_tokens * topk,), jnp.float32),  # w_v
            pltpu.VMEM((list_len,), jnp.int32),  # src_l
            pltpu.VMEM((list_len,), jnp.float32),  # wl_l
            pltpu.VMEM((list_len,), jnp.int32),  # tok_l
            pltpu.VMEM((list_len,), jnp.int32),  # fst_l
            pltpu.VMEM((16,), jnp.int32),  # owned_v
            pltpu.SMEM((blocks_per_core,), jnp.int32),  # blk_start
            pltpu.SMEM((blocks_per_core,), jnp.int32),  # blk_end
            pltpu.SMEM((1,), jnp.int32),  # pending
            pltpu.VMEM((block_tokens + 8, col_chunk), jnp.float32),  # tile
            pltpu.VMEM((block_tokens // 2, col_chunk), jnp.uint32),  # stage
            pltpu.SemaphoreType.DMA((2,)),  # in_sem
            pltpu.SemaphoreType.DMA((1,)),  # out_sem
        ],
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=True,
            needs_layout_passes=False,
            disable_bounds_checks=True,
        ),
        name="sc_owned_gather_reduce",
    )(x, sorted_pos.astype(jnp.int32), weights, owned_end)


def reference(x, sorted_pos, topk_weights, num_owned, topk):
    """Plain-JAX statement of the result (what ragged_gather_reduce_v2 + its
    wrapper compute): f32 products summed in slot order, one bf16 rounding."""
    n, h = x.shape
    w = topk_weights.reshape(-1).astype(jnp.float32)
    owned = sorted_pos < num_owned
    rows = x[jnp.where(owned, sorted_pos, 0)].astype(jnp.float32) * w[:, None]
    rows = rows.reshape(n // topk, topk, h)
    owned = owned.reshape(n // topk, topk)
    acc = jnp.zeros((n // topk, h), jnp.float32)
    started = jnp.zeros((n // topk,), bool)
    for k in range(topk):
        take = owned[:, k]
        acc = jnp.where(
            take[:, None],
            jnp.where(started[:, None], acc + rows[:, k], rows[:, k]),
            acc,
        )
        started = started | take
    return jnp.where(started[:, None], acc, 0).astype(jnp.bfloat16)
