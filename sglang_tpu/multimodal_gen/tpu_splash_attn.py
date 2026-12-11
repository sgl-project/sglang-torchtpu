# SPDX-License-Identifier: Apache-2.0
"""TPU Pallas attention backend (``--attention-backend tpu_splash_attn``).

A flash attention kernel with an online exp2 softmax and a v7x block-size
model for non-causal attention over at least 512 keys, and JAX's
``make_splash_mha`` for causal attention, queries shorter than 256 rows and
cross-attention to fewer than 512 aligned keys. Both run as ``cpu_export_jax_op`` torch ops; block sizes,
padding and query scaling are resolved inside the jitted JAX function from the
static shapes.

Against stock ``make_splash_mha`` with its best of 9 tuned block sizes (one
tpu7x core, 10 heads, bf16, non-causal; libtpu 0.0.50): 56.6 vs 97.1 ms at
75600 tokens, 13.2 vs 18.5 ms at 32760, 0.98 vs 1.92 ms at 9680. Worth keeping
across jax upgrades: the LLO scheduler flag (about a third of the gap), query
blocks above splash's 2048-4096 that the VMEM model allows, and the softmax
scale applied to the float32 scores inside an exp2 softmax.
"""

import functools
import math
import threading

import numpy as np
import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import (
    SDPABackend,
    SDPAImpl,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

LOG2_E = math.log2(math.e)
NUM_SUBLANES = 8
NT_DIM_NUMBERS = (((1,), (1,)), ((), ()))
# Finite stand-in for -inf scores: exp2 of it is 0 without inf - inf.
_MASK_VALUE = -0.7 * float(np.finfo(np.float32).max)
# The kernels mask raw scores with _MASK_VALUE before scaling: for a scale
# above ~1.43 the product overflows to -inf, which exp2 still maps to 0.
# Block sizes and the VMEM model below are tuned and validated on v7x only.
_SUPPORTED_PALLAS_DEVICE_KINDS = frozenset({"TPU7x"})

_SPLASH_AVAILABLE: bool | None = None
_logged_sdpa_fallbacks: set[tuple] = set()

_FLASH_OP = None
_FLASH_RING_OP = None
_FLASH_RING_LAZY_OP = None
_FLASH_RING_LAZY_PREFIX_OP = None
_FLASH_LIVE_LENGTH_OP = None
_FLASH_LIVE_LENGTH_PARTS_OP = None
_SPLASH_MHA_OP = None
_OPS_LOCK = threading.Lock()
_resolved_mode_logged = False


def _log_resolved_mode_once(use_splash: bool, dropout: float) -> None:
    global _resolved_mode_logged
    if _resolved_mode_logged:
        return
    _resolved_mode_logged = True
    if use_splash:
        logger.info("TPU splash attention: splash=on (per-shape SDPA fallback).")
    else:
        reason = f"dropout={dropout}" if dropout != 0.0 else "kernels unavailable"
        logger.info(
            "TPU splash attention: splash=off (%s); every call uses SDPA.", reason
        )


def _check_splash_available() -> bool:
    global _SPLASH_AVAILABLE
    if _SPLASH_AVAILABLE is not None:
        return _SPLASH_AVAILABLE
    try:
        import jax  # noqa: F401
        from jax.experimental import pallas  # noqa: F401
        from jax.experimental.pallas.ops.tpu.splash_attention import (  # noqa: F401
            splash_attention_kernel,
        )

        from sglang_tpu.pallas_export import (
            get_pallas_tpu_device_kind,
        )
        from sglang_tpu.pallas_jax_op import (  # noqa: F401
            cpu_export_jax_op,
        )

        device_kind = get_pallas_tpu_device_kind()
        if device_kind not in _SUPPORTED_PALLAS_DEVICE_KINDS:
            raise RuntimeError(f"kernels are tuned for TPU v7x only, not {device_kind}")
        _SPLASH_AVAILABLE = True
    except Exception as exc:
        logger.warning(
            "TPU Pallas splash attention unavailable (%s); using XLA attention.", exc
        )
        _SPLASH_AVAILABLE = False
    return _SPLASH_AVAILABLE


def _round_up(x: int, multiple: int) -> int:
    return ((x + multiple - 1) // multiple) * multiple


def _round_down(x: int, multiple: int) -> int:
    """Round ``x`` down to a multiple, but never below one ``multiple``.

    For ``x < multiple`` this rounds *up* to ``multiple``.
    """
    return max((x // multiple) * multiple, multiple)


# TPU v7x VMEM per TensorCore. The kernel passes the live
# ``get_tpu_info().vmem_capacity_bytes`` to both the block-size model and
# Mosaic's ``vmem_limit_bytes``; this default serves CPU-side callers.
_V7X_VMEM_CAPACITY_BYTES = 64 * 2**20
# Live-length tiles (packed rows with trailing padding) of the running-max
# kernel, used below _LIVE_LENGTH_LAZY_MIN_SEQ rows.
_LIVE_LENGTH_BLOCK_Q = 2048
_LIVE_LENGTH_BLOCK_KV = 1024
# Above this many rows and keys the lazy-offset kernel (live_kernel) runs,
# with query blocks of at most 2048 rows (split evenly) and one 2048-key
# chunk per grid step. On tpu7x (32768 rows, 7 heads) its fast path is
# 7.9 ms at 2048x2048 and ~36 ms at 4096x2048 or 3072x2048 once the exact
# redo path is in the same kernel. At 2048 rows with 220 padding rows it was
# 0.90-0.95x the running-max kernel.
_LIVE_LENGTH_LAZY_MIN_SEQ = 2048
# Up to this many keys the lazy-offset kernel takes 1024-key blocks: with
# 2048-key blocks, 4096 rows with 220 padding rows ran at 0.97x the
# running-max kernel (the block holding the last live key is half the work).
_LIVE_LENGTH_NARROW_MAX_SEQ = 4096
# Above this many rows, a sequence whose last 2048-key block would hold more
# than one edge chunk of keys is padded with zero rows to whole 2048-row
# blocks instead of taking 1024-key blocks: on tpu7x 1.36x vs 1.20x the
# running-max kernel at S = 37888 and 1.32x vs 1.22x at 17920, the pad copies
# included; at S <= 7680 the copies cost more than the wider blocks save.
_LIVE_LENGTH_PAD_MIN_SEQ = 8192
_LIVE_LENGTH_MAX_BLOCK_Q = 2048
_LIVE_LENGTH_WIDE_BLOCK_KV = 2048
# The KV block holding the last live key runs in chunks of this many keys, so a
# nearly empty edge block costs one small chunk.
_LIVE_LENGTH_EDGE_CHUNK = 512
# Live-length softmax offset, log2 units (see live_kernel): after every chunk
# the offset is rebased by a whole number to about the state's log2-sum-exp
# plus this headroom, so the state sits at ~2^-20 and probabilities down to
# 2^-126 (~105 below it) stay normal floats.
_LIVE_LENGTH_HEADROOM = 20.0
# A chunk whose probability sum in a query column exceeds this (scores ~89
# above the state's log2-sum-exp, or inf) is dropped for that column and redone
# exactly. Sums stay below 2^92, rebase factors above 2^-112 (normal floats).
_LIVE_LENGTH_SUM_LIMIT = 2.0**80
# Exact steps (first chunk of a query block, redone chunks) run in sub-chunks
# of this many keys.
_LIVE_LENGTH_EXACT_CHUNK = 2048
# Headroom for buffers the model does not count, chiefly the double-buffered
# bf16 output block (3.1 MiB at block_q=6400).
_VMEM_BUDGET_FRACTION = 0.93
# Shapes where a block sweep on device beat the model's pick, keyed by
# (q_seq, kv_seq, carry_bytes_per_q_row). Wan2.2-TI2V-5B 1280x704x121 ring
# resume step: 2.47 vs 2.88 ms.
_MEASURED_BLOCK_SIZES = {(13640, 13640, 2176): (6912, 1024, 1024)}


def _score_tile_bytes(
    block_q: int,
    block_kv_compute: int,
    head_dim: int = 128,
    block_kv: int = 2048,
    bytes_per_element: int = 2,
    carry_bytes_per_q_row: int = 0,
) -> int:
    score_f32 = block_kv_compute * block_q * 4
    qkv_2x = 2 * (block_q + 2 * block_kv) * head_dim * bytes_per_element
    output_f32 = block_q * head_dim * 4
    max_sum_scratch = 2 * 8 * block_q * 4
    carry = carry_bytes_per_q_row * block_q
    return score_f32 + qkv_2x + output_f32 + max_sum_scratch + carry


def _autotune_block_sizes(
    q_seq: int,
    kv_seq: int,
    head_dim: int = 128,
    vmem_capacity_bytes: int = _V7X_VMEM_CAPACITY_BYTES,
    carry_bytes_per_q_row: int = 0,
) -> tuple[int, int, int]:
    """``(block_q, block_kv, block_kv_compute)`` of the flash kernel on TPU v7x.

    Minimizes grid-cell cost under a VMEM budget, keeping at least two query
    blocks per head. The VMEM model holds on v7x only.
    ``carry_bytes_per_q_row`` is VMEM per query row beyond the score tile,
    e.g. a ring step's float32 carry blocks.
    """
    measured = _MEASURED_BLOCK_SIZES.get((q_seq, kv_seq, carry_bytes_per_q_row))
    if measured is not None:
        return measured
    mxu_dim = 256
    safe_kv_block = 2048
    vmem_budget = int(vmem_capacity_bytes * _VMEM_BUDGET_FRACTION)
    # Cap block_q: the VMEM model leaves out the double-buffered bf16 output
    # block (4 * block_q * head_dim bytes). For short KV the model alone would
    # allow block_q up to ~19.7k at block_kv=512 and overflow once that block
    # is added. 9472 is the largest size validated on device (37800x512,
    # 18900x600).
    max_block_q = 9472

    if q_seq < mxu_dim or kv_seq < mxu_dim:
        return 256, 256, 256

    block_kv = _round_down(min(safe_kv_block, kv_seq), mxu_dim)
    block_kv_compute = block_kv

    vmem_max = mxu_dim
    bq = mxu_dim
    while bq <= min(q_seq, max_block_q):
        tile_bytes = _score_tile_bytes(
            bq, block_kv_compute, head_dim, block_kv, 2, carry_bytes_per_q_row
        )
        if tile_bytes <= vmem_budget:
            vmem_max = bq
            bq += mxu_dim
        else:
            break

    candidates = [
        c for c in range(mxu_dim, vmem_max + 1, mxu_dim) if math.ceil(q_seq / c) >= 2
    ]
    if not candidates:
        candidates = [min(vmem_max, _round_down(q_seq, mxu_dim))]

    cell_overhead = mxu_dim * safe_kv_block

    def _cost(cand_bq: int) -> tuple[int, int]:
        cells = math.ceil(q_seq / cand_bq) * math.ceil(kv_seq / block_kv)
        return (cells * (cand_bq * block_kv + cell_overhead), -cand_bq)

    best_bq = min(candidates, key=_cost)
    return best_bq, block_kv, block_kv_compute


def _use_custom_kernel(q_seq: int, kv_seq: int, is_causal: bool) -> bool:
    """Non-causal attention with at least 512 keys: long-KV self-attention, SP
    query shards and text cross-attention. The kernel masks ragged edge
    blocks, so no query or KV padding is needed."""
    return (not is_causal) and q_seq >= 256 and kv_seq >= 512


def _cross_attn_block_kv(kv_seq: int) -> int:
    """KV block dividing ``kv_seq``, a multiple of 128 below 512.

    Only kv in {128, 256, 384} reaches here: 512 or more keys go to the
    custom kernel.
    """
    return 256 if kv_seq % 256 == 0 else 128


def _splash_mha_block_sizes(
    q_seq: int, kv_seq: int, is_causal: bool
) -> tuple[int, int]:
    """``(block_q, block_kv)`` of ``make_splash_mha`` for a non-custom shape."""
    # Long query against short 128-aligned KV: block_kv divides kv_seq.
    if not is_causal and q_seq >= 2048 and kv_seq % 128 == 0:
        return 2048, _cross_attn_block_kv(kv_seq)
    # Causal attention, and short queries against long KV.
    if q_seq % 1024 == 0 and kv_seq % 1024 == 0:
        return 1024, 1024
    if q_seq >= 512 and kv_seq >= 512:
        return 512, 512
    return 256, 256


def _flash_call(
    q_seq: int,
    kv_seq: int,
    head_dim: int,
    scale: float,
    *,
    num_rows: int,
    heads: int,
    kv_heads: int,
    out_dtype,
    return_lse: bool = False,
    resume: bool = False,
    runtime_kv: bool = False,
    rows_in: bool = False,
    lazy_offset: bool = False,
    block_sizes: tuple[int, int, int] | None = None,
    cost_estimate=None,
    parts_in: tuple[int, int] | None = None,
):
    """``pallas_call`` of the flash kernel over ``[rows, S, D]`` arrays.

    Query row ``h`` is (batch ``h // heads``, head ``h % heads``); it reads KV
    row ``(h // heads) * kv_heads + head // (heads // kv_heads)``.

    - ``return_lse``: also return the base-2 log-sum-exp of the scaled scores,
      ``[rows, NUM_SUBLANES, q_seq]`` float32 with identical sublane rows.
    - ``resume``: two more inputs, the output and base-2 log-sum-exp of
      attention over other keys; the softmax continues from them.
    - ``runtime_kv``: a leading int32 ``[row offset, real keys]`` input read at
      run time: KV rows shift by ``offset`` and only their first ``real keys``
      keys count. A rank-dependent shard choice then compiles one program.
    - ``rows_in`` (``runtime_kv`` only; q and KV are one sequence): q/k/v and
      the output are ``[S, rows * D]``, row ``h`` the ``h``-th ``D``-wide
      column block, read in place (no transposes). Query rows from the real
      key count on are padding and output zeros.
    - ``lazy_offset`` (``rows_in`` and ``runtime_kv`` only): the live-length
      kernel without a per-chunk running max (``live_kernel``).
    - ``block_sizes``: ``(block_q, block_kv, block_kv_compute)`` instead of the
      autotuned ones.
    - ``cost_estimate``: a ``pl.CostEstimate`` for XLA's scheduler, which
      otherwise sees the kernel as free and keeps no collective in flight
      across it.
    - ``parts_in = (col, shard_rows)`` (``rows_in`` only): q, k and v are one
      ``[W, P, shard_rows, D]`` array, passed three times, whose sequence row
      ``w * shard_rows + r`` of head ``h`` is ``[w, col + 3h + (0, 1, 2), r]``
      for (q, k, v) (e.g. a Ulysses exchange buffer, read in place: every
      block stays one contiguous run). The output is ``[W, rows, shard_rows,
      D]``. Blocks must divide ``shard_rows``.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    q_heads_per_kv_head = heads // kv_heads
    carry_bytes_per_q_row = 0
    if runtime_kv:
        # A ring step writes its float32 output and log-sum-exp and, resuming,
        # reads the previous ones: double-buffered blocks per query row.
        carry_bytes_per_q_row = (1 + resume) * 2 * (head_dim + NUM_SUBLANES) * 4
    # One VMEM figure feeds both the block-size model and Mosaic's limit.
    vmem_capacity_bytes = pltpu.get_tpu_info().vmem_capacity_bytes
    if rows_in and (return_lse or resume):
        raise ValueError("rows_in takes neither return_lse nor resume")
    if rows_in and not runtime_kv:
        raise ValueError("rows_in needs runtime_kv")
    if lazy_offset and not rows_in:
        raise ValueError("lazy_offset needs rows_in")
    if parts_in is not None and not rows_in:
        raise ValueError("parts_in needs rows_in")
    block_q, block_kv, block_kv_compute = block_sizes or _autotune_block_sizes(
        q_seq, kv_seq, head_dim, vmem_capacity_bytes, carry_bytes_per_q_row
    )
    grid_width = pl.cdiv(kv_seq, block_kv)
    qk_scale = scale * LOG2_E
    logger.info(
        "TPU splash attention: q_seq=%d kv_seq=%d -> flash kernel blocks=%s%s",
        q_seq,
        kv_seq,
        (block_q, block_kv, block_kv_compute),
        " (live length)" if rows_in else " (ring)" if runtime_kv else "",
    )

    def store_output(o_ref, out, kv_info_ref):
        if rows_in:
            rows = pl.program_id(1) * block_q + lax.broadcasted_iota(
                jnp.int32, out.shape, 0
            )
            out = jnp.where(rows < kv_info_ref[1], out, jnp.zeros_like(out))
        o_ref[...] = out

    def kernel(*refs):
        if runtime_kv:
            kv_info_ref, *refs = refs
        q_ref, k_ref, v_ref, *refs = refs
        if resume:
            o_prev_ref, lse_prev_ref, *refs = refs
        o_ref, *refs = refs
        if return_lse:
            lse_ref, *refs = refs
        m_scratch_ref, l_scratch_ref, o_scratch_ref = refs
        float32 = jnp.float32
        sv_dims = (((0,), (0,)), ((), ()))
        j = pl.program_id(2)

        @pl.when(j == 0)
        def init():
            if resume:
                # The earlier keys enter as one pseudo-key with score lse_prev
                # and value o_prev: sum(exp2(s) v) = exp2(lse_prev) o_prev.
                o_scratch_ref[...] = o_prev_ref[...].astype(float32).T
                l_scratch_ref[...] = jnp.ones_like(l_scratch_ref)
                m_scratch_ref[...] = lse_prev_ref[...]
            else:
                o_scratch_ref[...] = jnp.zeros_like(o_scratch_ref)
                l_scratch_ref[...] = jnp.zeros_like(l_scratch_ref)
                m_scratch_ref[...] = jnp.full_like(m_scratch_ref, _MASK_VALUE)

        def update(slice_k, real=None):
            q_tile = q_ref[...]
            k_chunk = k_ref[slice_k, :]
            v_chunk = v_ref[slice_k, :]
            qk = lax.dot_general(
                k_chunk, q_tile, NT_DIM_NUMBERS, preferred_element_type=float32
            )
            if real is not None:
                # Rows from `real` on are padding or past the array: drop their
                # scores and zero their values (they may hold NaN).
                rows = lax.broadcasted_iota(jnp.int32, (qk.shape[0], 1), 0)
                qk = jnp.where(rows < real, qk, _MASK_VALUE)
                v_chunk = jnp.where(rows < real, v_chunk, jnp.zeros_like(v_chunk))
            m_prev, l_prev = m_scratch_ref[...], l_scratch_ref[...]
            # Max of raw scores (qk_scale > 0): qk * c - m is one FMA.
            m_curr = qk.max(axis=0)[None, :] * qk_scale
            m_next = jnp.maximum(m_prev, m_curr)
            s_curr = jnp.exp2(qk * qk_scale - m_next[0:1])
            l_curr = s_curr.sum(axis=0, keepdims=True)
            alpha = jnp.exp2(m_prev - m_next)
            o_curr = lax.dot_general(
                v_chunk,
                s_curr.astype(jnp.bfloat16),
                sv_dims,
                preferred_element_type=float32,
            )
            o_scratch_ref[:] = alpha[0:1, ...] * o_scratch_ref[:] + o_curr
            m_scratch_ref[...], l_scratch_ref[...] = m_next, l_curr + alpha * l_prev

        def compute_body(kv_compute_index, _):
            update(pl.ds(kv_compute_index * block_kv_compute, block_kv_compute))

        def last_body():
            # The ragged last KV block: read only the keys the array holds.
            remain = kv_seq - (grid_width - 1) * block_kv
            full, tail = divmod(remain, block_kv_compute)
            lax.fori_loop(0, full, compute_body, None, unroll=True)
            if tail:
                update(pl.ds(full * block_kv_compute, tail))

        if runtime_kv:
            # A count past the array would read stale VMEM rows unmasked.
            real_keys = jnp.minimum(kv_info_ref[1], kv_seq)
            start = j * block_kv

            @pl.when(start + block_kv <= real_keys)
            def body():
                lax.fori_loop(
                    0, block_kv // block_kv_compute, compute_body, None, unroll=True
                )

            if kv_seq % block_kv:
                # A shard without padding takes the static ragged tail.
                pl.when((j == grid_width - 1) & (real_keys == kv_seq))(last_body)

            # In a padded shard, the block holding the last real key masks the
            # rest; blocks past it are skipped.
            @pl.when(
                (start < real_keys)
                & (start + block_kv > real_keys)
                & (real_keys < kv_seq)
            )
            def edge_body():
                for c in range(block_kv // block_kv_compute):
                    chunk_start = start + c * block_kv_compute

                    @pl.when(chunk_start < real_keys)
                    def _():
                        update(
                            pl.ds(c * block_kv_compute, block_kv_compute),
                            real=real_keys - chunk_start,
                        )

        elif kv_seq % block_kv == 0:
            # Every KV block is whole: one body, not a second identical copy.
            lax.fori_loop(
                0, block_kv // block_kv_compute, compute_body, None, unroll=True
            )
        else:

            @pl.when(j != grid_width - 1)
            def body():
                lax.fori_loop(
                    0, block_kv // block_kv_compute, compute_body, None, unroll=True
                )

            pl.when(j == grid_width - 1)(last_body)

        @pl.when(j == grid_width - 1)
        def end():
            # No real keys (an all-padding shard) leaves l == 0: output 0 and a
            # _MASK_VALUE log-sum-exp, which a later resume treats exactly.
            l = l_scratch_ref[...]
            l_safe = jnp.where(l > 0, l, 1.0)
            # l is replicated across the sublanes; tile it to the [D, block_q]
            # scratch and write the [block_q, D] output tile.
            l_inv = jnp.tile(1.0 / l_safe, (head_dim // NUM_SUBLANES, 1))
            out = (o_scratch_ref[...] * l_inv).T.astype(o_ref.dtype)
            store_output(o_ref, out, kv_info_ref if runtime_kv else None)
            if return_lse:
                lse_ref[...] = jnp.where(
                    l > 0, m_scratch_ref[...] + jnp.log2(l_safe), _MASK_VALUE
                )

    def live_kernel(
        kv_info_ref,
        q_ref,
        k_ref,
        v_ref,
        o_ref,
        m_scratch_ref,
        l_scratch_ref,
        o_scratch_ref,
        redo_scratch_ref,
        mode_ref,
    ):
        """Live-length kernel: a lazily moved softmax offset instead of a
        per-element running max.

        m_scratch holds an offset, not the running max: a fast chunk adds
        exp2(scores - offset) straight from the QK result, with no max pass,
        then rebases the offset to the state's log2-sum-exp plus
        _LIVE_LENGTH_HEADROOM (a per-column rescale). Exact steps (the first
        chunk of a query block, redone chunks) do the reference step with
        offset max(state log2-sum-exp, chunk max) + headroom. Any offset gives
        the same softmax; it only has to keep terms finite and the largest
        ones normal. A fast chunk whose sum in a query column exceeds
        _LIVE_LENGTH_SUM_LIMIT (or is inf: exp2 saturates) adds nothing to
        that column; the column is flagged in redo_scratch (one row per chunk
        of the grid step) and the chunk is redone exactly for the flagged
        columns. After a redo the rest of the query block runs exact
        (mode_ref). NaN columns (NaN padding queries) are never flagged; the
        caller zeroes their rows.

        The redo runs in its own region after the fast chunks, reading the
        flags from VMEM: a redo nested in the fast chunk's region, consuming
        its values, made the fast path itself ~4x slower on tpu7x.
        """
        float32 = jnp.float32
        sv_dims = (((0,), (0,)), ((), ()))
        j = pl.program_id(2)

        @pl.when(j == 0)
        def init():
            o_scratch_ref[...] = jnp.zeros_like(o_scratch_ref)
            l_scratch_ref[...] = jnp.zeros_like(l_scratch_ref)
            m_scratch_ref[...] = jnp.full_like(m_scratch_ref, _MASK_VALUE)
            mode_ref[0] = 0

        def chunk_inputs(lo, size, real):
            # Keys lo .. lo + size of the block (static); `real` counts the
            # live keys from lo (traced) or is None when all are live.
            k_chunk = k_ref[pl.ds(lo, size), :]
            v_chunk = v_ref[pl.ds(lo, size), :]
            qk = lax.dot_general(
                k_chunk, q_ref[...], NT_DIM_NUMBERS, preferred_element_type=float32
            )
            if real is not None:
                # Rows from `real` on are padding or past the array: drop their
                # scores and zero their values (they may hold NaN).
                rows = lax.broadcasted_iota(jnp.int32, (qk.shape[0], 1), 0)
                qk = jnp.where(rows < real, qk, _MASK_VALUE)
                v_chunk = jnp.where(rows < real, v_chunk, jnp.zeros_like(v_chunk))
            return qk, v_chunk

        def exact_update(lo, size, real, redo=None):
            # Online-softmax steps over sub-chunks of at most
            # _LIVE_LENGTH_EXACT_CHUNK keys (VMEM: the fast path's score tile
            # stays allocated). With `redo` ([1, block_q] bool) only those
            # columns change; the others keep their state.
            for sub in range(lo, lo + size, _LIVE_LENGTH_EXACT_CHUNK):
                sub_size = min(_LIVE_LENGTH_EXACT_CHUNK, lo + size - sub)
                sub_real = None if real is None else real - (sub - lo)
                exact_step(sub, sub_size, sub_real, redo)

        def exact_step(lo, size, real, redo):
            qk, v_chunk = chunk_inputs(lo, size, real)
            m_prev, l_prev = m_scratch_ref[...], l_scratch_ref[...]
            # The state's own log2-sum-exp relative to its offset: fast chunks
            # may have left terms far above the offset.
            pos = l_prev > 0
            log_l = jnp.log2(jnp.where(pos, l_prev, 1.0))
            m_curr = qk.max(axis=0)[None, :] * qk_scale
            # A new max sets offset = max + headroom (the reference kernel's
            # probabilities times 2^-headroom, same bf16 rounding); otherwise
            # the offset moves by a whole number (an exact rescale).
            new_max = jnp.logical_not(pos) | (m_curr >= m_prev + log_l)
            m_next = jnp.where(
                new_max,
                m_curr + _LIVE_LENGTH_HEADROOM,
                m_prev + jnp.round(log_l) + _LIVE_LENGTH_HEADROOM,
            )
            if redo is not None:
                m_next = jnp.where(redo, m_next, m_prev)
            s_curr = jnp.exp2(qk * qk_scale - m_next[0:1])
            if redo is not None:
                s_curr = jnp.where(redo, s_curr, 0.0)
            l_curr = s_curr.sum(axis=0, keepdims=True)
            alpha = jnp.exp2(m_prev - m_next)
            o_curr = lax.dot_general(
                v_chunk,
                s_curr.astype(jnp.bfloat16),
                sv_dims,
                preferred_element_type=float32,
            )
            o_scratch_ref[:] = alpha[0:1, ...] * o_scratch_ref[:] + o_curr
            m_scratch_ref[...], l_scratch_ref[...] = m_next, l_curr + alpha * l_prev

        def fast_update(lo, size, real, c):
            qk, v_chunk = chunk_inputs(lo, size, real)
            s_curr = jnp.exp2(qk * qk_scale - m_scratch_ref[0:1, :])
            l_curr = s_curr.sum(axis=0, keepdims=True)
            o_curr = lax.dot_general(
                v_chunk,
                s_curr.astype(jnp.bfloat16),
                sv_dims,
                preferred_element_type=float32,
            )
            # NaN compares false: a NaN column is never redone.
            over = l_curr > _LIVE_LENGTH_SUM_LIMIT
            if q_seq % block_q:
                # A ragged last query block holds stale VMEM rows past q_seq:
                # never flag them, or they could switch the whole block to
                # exact mode (mode_ref) and change the real rows' rounding.
                cols = pl.program_id(1) * block_q + lax.broadcasted_iota(
                    jnp.int32, over.shape, 1
                )
                over = over & (cols < q_seq)
            l_next = l_scratch_ref[0:1, :] + jnp.where(over, 0.0, l_curr)
            o_next = o_scratch_ref[:] + jnp.where(over, 0.0, o_curr)
            # Rebase the offset to the state's log2-sum-exp plus the headroom
            # (a per-column rescale, no per-score work): the state is then
            # 2^-headroom and the next chunk may grow by ~limit + headroom.
            # The shift is a whole number, so the rescale is exact and the
            # probabilities keep the bf16 rounding the exact step set up.
            pos = l_next > 0
            shift = jnp.where(
                pos,
                jnp.round(jnp.log2(jnp.where(pos, l_next, 1.0)))
                + _LIVE_LENGTH_HEADROOM,
                0.0,
            )
            alpha = jnp.exp2(-shift)
            o_next = alpha * o_next
            l_next = alpha * l_next
            m_next = m_scratch_ref[0:1, :] + shift
            m_scratch_ref[...] = jnp.broadcast_to(m_next, m_scratch_ref.shape)
            o_scratch_ref[:] = o_next
            l_scratch_ref[...] = jnp.broadcast_to(l_next, l_scratch_ref.shape)
            redo_scratch_ref[c : c + 1, :] = jnp.where(over, 1.0, 0.0)

        def update(lo, size, real, c, first):
            # `first`: traced bool, the query block's first chunk, or None.
            # Chunk `c` of the grid step owns redo_scratch row c. Exact for
            # the first chunk and, once a chunk of this query block was redone
            # (mode_ref), for the rest of the block: redoing costs a fast plus
            # an exact pass, so scores that outgrow the offset again and again
            # (huge logits) fall back to the reference cost, not twice it.
            exact = mode_ref[0] > 0
            if first is not None:
                exact = exact | first

            @pl.when(exact)
            def _():
                exact_update(lo, size, real)
                redo_scratch_ref[c : c + 1, :] = jnp.zeros(
                    (1, redo_scratch_ref.shape[1]), float32
                )

            pl.when(jnp.logical_not(exact))(lambda: fast_update(lo, size, real, c))

        def redo_if_flagged(lo, size, real, c):
            flags = redo_scratch_ref[c : c + 1, :]

            @pl.when(jnp.max(flags) > 0.0)
            def _():
                exact_update(lo, size, real, redo=redo_scratch_ref[c : c + 1, :] > 0.0)
                mode_ref[0] = 1

        def run_chunks(chunks):
            # chunks: [(lo, size, real, first)]; fast passes, then redos.
            for c, (lo, size, real, first) in enumerate(chunks):
                update(lo, size, real, c, first)
            for c, (lo, size, real, _) in enumerate(chunks):
                redo_if_flagged(lo, size, real, c)

        # A count past the array would read stale VMEM rows unmasked.
        real_keys = jnp.minimum(kv_info_ref[1], kv_seq)
        start = j * block_kv
        first_block = j == 0

        @pl.when(start + block_kv <= real_keys)
        def body():
            run_chunks(
                [
                    (lo, block_kv_compute, None, first_block if lo == 0 else None)
                    for lo in range(0, block_kv, block_kv_compute)
                ]
            )

        if kv_seq % block_kv:

            @pl.when((j == grid_width - 1) & (real_keys == kv_seq))
            def last_body():
                # The ragged last KV block of an unpadded shard: read only the
                # keys the array holds.
                remain = kv_seq - (grid_width - 1) * block_kv
                first = first_block if grid_width == 1 else None
                run_chunks(
                    [
                        (
                            lo,
                            min(block_kv_compute, remain - lo),
                            None,
                            first if lo == 0 else None,
                        )
                        for lo in range(0, remain, block_kv_compute)
                    ]
                )

        # The block holding the last live key masks the rest, in chunks of
        # edge_chunk keys; chunks past the last live key are skipped.
        edge_chunk = block_kv_compute
        if block_kv % _LIVE_LENGTH_EDGE_CHUNK == 0:
            edge_chunk = min(block_kv_compute, _LIVE_LENGTH_EDGE_CHUNK)

        @pl.when(
            (start < real_keys) & (start + block_kv > real_keys) & (real_keys < kv_seq)
        )
        def edge_body():
            chunks = [
                (
                    lo,
                    edge_chunk,
                    real_keys - start - lo,
                    first_block if lo == 0 else None,
                )
                for lo in range(0, block_kv, edge_chunk)
            ]
            for c, (lo, size, real, first) in enumerate(chunks):
                pl.when(start + lo < real_keys)(
                    functools.partial(update, lo, size, real, c, first)
                )
            for c, (lo, size, real, _) in enumerate(chunks):
                pl.when(start + lo < real_keys)(
                    functools.partial(redo_if_flagged, lo, size, real, c)
                )

        @pl.when(j == grid_width - 1)
        def end():
            l = l_scratch_ref[...]
            l_safe = jnp.where(l > 0, l, 1.0)
            l_inv = jnp.tile(1.0 / l_safe, (head_dim // NUM_SUBLANES, 1))
            out = (o_scratch_ref[...] * l_inv).T.astype(o_ref.dtype)
            store_output(o_ref, out, kv_info_ref)

    if parts_in is not None:
        parts_col, shard_rows = parts_in
        if shard_rows % block_q or shard_rows % block_kv:
            raise ValueError(
                f"blocks {block_q}/{block_kv} must divide {shard_rows} shard rows"
            )
        q_per_shard, kv_per_shard = shard_rows // block_q, shard_rows // block_kv

    def q_index(h, i, j, *_):
        if parts_in is not None:
            return (i // q_per_shard, parts_col + 3 * h, i % q_per_shard, 0)
        return (i, h) if rows_in else (h, i, 0)

    def out_index(h, i, j, *_):
        if parts_in is not None:
            return (i // q_per_shard, h, i % q_per_shard, 0)
        return (i, h) if rows_in else (h, i, 0)

    def kv_index(h, i, j, *scalars, part):
        row = (h // heads) * kv_heads + (h % heads) // q_heads_per_kv_head
        if scalars:
            # Blocks past the last real key skip compute; repeating the last
            # real block's index there lets the pipeline skip their K/V copies.
            real = jnp.minimum(scalars[0][1], kv_seq)
            last = jnp.maximum((real + block_kv - 1) // block_kv - 1, 0)
            row, j = row + scalars[0][0], jnp.minimum(j, last)
        if parts_in is not None:
            return (j // kv_per_shard, parts_col + 3 * row + part, j % kv_per_shard, 0)
        return (j, row) if rows_in else (row, j, 0)

    def lse_index(h, i, j, *_):
        return (h, 0, i)

    q_block = (block_q, head_dim) if rows_in else (None, block_q, head_dim)
    kv_block = (block_kv, head_dim) if rows_in else (None, block_kv, head_dim)
    if parts_in is not None:
        q_block = (None, None, block_q, head_dim)
        kv_block = (None, None, block_kv, head_dim)
    in_specs = [
        pl.BlockSpec(q_block, q_index),
        pl.BlockSpec(kv_block, functools.partial(kv_index, part=1)),
        pl.BlockSpec(kv_block, functools.partial(kv_index, part=2)),
    ]
    if resume:
        in_specs += [
            pl.BlockSpec((None, block_q, head_dim), q_index),
            pl.BlockSpec((None, NUM_SUBLANES, block_q), lse_index),
        ]
    out_specs = pl.BlockSpec(q_block, out_index)
    if parts_in is not None:
        out_dims = (q_seq // shard_rows, num_rows, shard_rows, head_dim)
    elif rows_in:
        out_dims = (q_seq, num_rows * head_dim)
    else:
        out_dims = (num_rows, q_seq, head_dim)
    out_shape = jax.ShapeDtypeStruct(out_dims, out_dtype)
    if return_lse:
        out_specs = [out_specs, pl.BlockSpec((None, NUM_SUBLANES, block_q), lse_index)]
        out_shape = [
            out_shape,
            jax.ShapeDtypeStruct((num_rows, NUM_SUBLANES, q_seq), jnp.float32),
        ]
    grid = (num_rows, pl.cdiv(q_seq, block_q), grid_width)
    scratch_shapes = [
        pltpu.VMEM((NUM_SUBLANES, block_q), jnp.float32),
        pltpu.VMEM((NUM_SUBLANES, block_q), jnp.float32),
        pltpu.VMEM((head_dim, block_q), jnp.float32),
    ]
    if lazy_offset:
        # Redo flags, one row per chunk of a grid step.
        chunks_per_step = max(
            block_kv // block_kv_compute,
            block_kv // min(block_kv_compute, _LIVE_LENGTH_EDGE_CHUNK),
        )
        scratch_shapes += [
            pltpu.VMEM(
                (_round_up(chunks_per_step, NUM_SUBLANES), block_q), jnp.float32
            ),
            # 1 once a chunk of the query block was redone: exact from then on.
            pltpu.SMEM((1,), jnp.int32),
        ]
    compiler_params = pltpu.CompilerParams(
        dimension_semantics=("parallel", "parallel", "arbitrary"),
        # Mosaic's LLO scheduler: 56.6 vs 87.4 ms at 75600 tokens, 13.2 vs
        # 16.3 ms at 32760 (one tpu7x core, libtpu 0.0.50, identical output).
        flags={"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True},
        # Autotuned score tiles exceed Mosaic's 32 MiB default.
        vmem_limit_bytes=vmem_capacity_bytes,
    )
    name = (
        "diffusion_flash_attention_live_length"
        if rows_in
        else "diffusion_flash_attention_ring"
        if runtime_kv
        else "diffusion_flash_attention"
    )
    if runtime_kv:
        return pl.pallas_call(
            live_kernel if lazy_offset else kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=grid,
                in_specs=in_specs,
                out_specs=out_specs,
                scratch_shapes=scratch_shapes,
            ),
            compiler_params=compiler_params,
            out_shape=out_shape,
            name=name,
            cost_estimate=cost_estimate,
        )
    return pl.pallas_call(
        kernel,
        grid=grid,
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=scratch_shapes,
        compiler_params=compiler_params,
        out_shape=out_shape,
        name=name,
    )


def _flash_attention(q, k, v, scale):
    """Flash attention with an online exp2 softmax on ``[B, H, S, D]`` arrays.

    Takes the unscaled query: the softmax scale is applied to the float32
    scores. Inputs are not padded; Mosaic masks the ragged query edge block and
    the last KV block reads only real keys.
    """
    import jax

    heads, q_seq, head_dim = q.shape[1:]
    call = _flash_call(
        q_seq,
        k.shape[2],
        head_dim,
        scale,
        num_rows=heads,
        heads=heads,
        kv_heads=k.shape[1],
        out_dtype=q.dtype,
    )
    return jax.vmap(call)(q, k, v)


def _flash_attention_ring(q, k, v, kv_info, out_prev, lse_prev, scale):
    """One ring step of flash attention with a run-time KV shard choice.

    ``q`` is ``[B, H, S, D]``; ``k``/``v`` stack shards ``[N, H_kv, S_kv, D]``
    (``N >= B``), and ``kv_info`` = int32 ``[row offset, real keys]`` picks KV
    rows ``offset .. offset + B * H_kv`` of the batch-flattened stack (``None``:
    ``k``/``v`` are ``[B, H_kv, S_kv, D]`` and every key counts). With
    ``out_prev``/``lse_prev`` the softmax resumes from earlier shards. Returns
    the output, float32 for a ring step (``kv_info`` given) so the carry is
    not rounded between steps and ``q``'s dtype otherwise, and the base-2
    log-sum-exp ``[B, H, NUM_SUBLANES, S]`` float32.
    """
    import jax.numpy as jnp

    batch, heads, q_seq, head_dim = q.shape
    resume = out_prev is not None
    runtime_kv = kv_info is not None
    call = _flash_call(
        q_seq,
        k.shape[2],
        head_dim,
        scale,
        num_rows=batch * heads,
        heads=heads,
        kv_heads=k.shape[1],
        out_dtype=jnp.float32 if runtime_kv else q.dtype,
        return_lse=True,
        resume=resume,
        runtime_kv=runtime_kv,
    )

    # The offset may address any batch row of the stack, so batch folds into
    # the row axis instead of being mapped over.
    def flat(t):
        return t.reshape(-1, *t.shape[2:])

    info = (kv_info,) if runtime_kv else ()
    prev = (flat(out_prev), flat(lse_prev)) if resume else ()
    out, lse = call(*info, flat(q), flat(k), flat(v), *prev)
    return out.reshape(q.shape), lse.reshape(batch, heads, NUM_SUBLANES, q_seq)


def _live_length_kernel(q_seq: int, kv_seq: int):
    """``(block_sizes, lazy_offset, rows)`` of a live-length call: block sizes
    (None for the autotuned ones), whether the lazy-offset kernel runs, and
    the row count it runs over (the sequence zero-padded to ``rows``)."""
    if q_seq <= _LIVE_LENGTH_LAZY_MIN_SEQ or kv_seq <= _LIVE_LENGTH_LAZY_MIN_SEQ:
        if q_seq >= _LIVE_LENGTH_BLOCK_Q and kv_seq >= _LIVE_LENGTH_BLOCK_KV:
            blocks = (
                _LIVE_LENGTH_BLOCK_Q,
                _LIVE_LENGTH_BLOCK_KV,
                _LIVE_LENGTH_BLOCK_KV,
            )
            return blocks, False, q_seq
        return None, False, q_seq
    rows = q_seq
    kv_block = _LIVE_LENGTH_WIDE_BLOCK_KV
    if kv_seq <= _LIVE_LENGTH_NARROW_MAX_SEQ:
        kv_block //= 2
    if kv_seq % kv_block > _LIVE_LENGTH_EDGE_CHUNK:
        # A last KV block that runs past the array end and holds more than
        # one edge chunk of keys ran 2-6x slower on tpu7x once it also held
        # the last live key (S % 2048 = 1024 or 1536).
        if q_seq == kv_seq and kv_seq > _LIVE_LENGTH_PAD_MIN_SEQ:
            rows = kv_seq = _round_up(kv_seq, kv_block)
        while kv_seq % kv_block > _LIVE_LENGTH_EDGE_CHUNK:
            kv_block //= 2
    # Fewest query blocks of at most _LIVE_LENGTH_MAX_BLOCK_Q rows, split
    # evenly so the ragged last block wastes little.
    num_q_blocks = -(-rows // _LIVE_LENGTH_MAX_BLOCK_Q)
    block_q = _round_up(-(-rows // num_q_blocks), 128)
    return (block_q, kv_block, kv_block), True, rows


def _live_length_cost(q_seq: int, kv_seq: int, head_dim: int, num_heads: int):
    """Every key live (the upper bound): with it XLA's scheduler overlaps
    collectives, such as the next Ulysses head group's exchange, with the
    kernel."""
    from jax.experimental import pallas as pl

    return pl.CostEstimate(
        flops=4 * q_seq * kv_seq * head_dim * num_heads,
        transcendentals=q_seq * kv_seq * num_heads,
        bytes_accessed=2 * 4 * q_seq * head_dim * num_heads,
    )


def _live_length_parts_fit(shards: int, shard_rows: int) -> bool:
    """Whether :func:`_flash_attention_live_length_parts` takes ``shards``
    runs of ``shard_rows`` rows: the live-length kernel runs over exactly
    those rows (no padding) and its blocks tile each run."""
    seq = shards * shard_rows
    blocks, _, rows = _live_length_kernel(seq, seq)
    return (
        blocks is not None
        and rows == seq
        and shard_rows % blocks[0] == 0
        and shard_rows % blocks[1] == 0
    )


def _flash_attention_live_length_parts(qkv, live, scale, num_heads, col):
    """:func:`_flash_attention_live_length` reading q|k|v from one array.

    ``qkv`` is ``[W, P, R, 128]`` with sequence row ``w * R + r``; head ``h``'s
    q, k and v are parts ``col + 3h``, ``col + 3h + 1`` and ``col + 3h + 2``
    (e.g. a Ulysses exchange buffer, read in place). Returns ``[W, num_heads,
    R, 128]``. Needs :func:`_live_length_parts_fit` of ``(W, R)``.
    """
    import jax.numpy as jnp

    shards, _, shard_rows, head_dim = qkv.shape
    seq = shards * shard_rows
    if not _live_length_parts_fit(shards, shard_rows):
        raise ValueError(f"{shards} x {shard_rows} rows do not fit the kernel blocks")
    blocks, lazy_offset, _ = _live_length_kernel(seq, seq)
    call = _flash_call(
        seq,
        seq,
        head_dim,
        scale,
        num_rows=num_heads,
        heads=num_heads,
        kv_heads=num_heads,
        out_dtype=qkv.dtype,
        runtime_kv=True,
        rows_in=True,
        lazy_offset=lazy_offset,
        block_sizes=blocks,
        cost_estimate=_live_length_cost(seq, seq, head_dim, num_heads),
        parts_in=(col, shard_rows),
    )
    live = jnp.minimum(live.astype(jnp.int32).reshape(1), seq)
    return call(jnp.concatenate([jnp.zeros_like(live), live]), qkv, qkv, qkv)


def _flash_attention_live_length(q, k, v, live, scale, num_heads):
    """Flash attention over one packed sequence's ``[S, H * D]`` rows whose
    rows from ``live`` (int32 ``[1]``) on are padding.

    A ``runtime_kv`` call with row offset 0 and ``live`` real keys: keys past
    it are masked and KV blocks past it skipped. Padding rows output zeros. The
    length is read on device, so one kernel serves every live length of a
    padded shape.
    """
    import jax.numpy as jnp

    seq, kv_seq = q.shape[0], k.shape[0]
    head_dim = q.shape[1] // num_heads
    blocks, lazy_offset, q_seq = _live_length_kernel(seq, kv_seq)
    if q_seq != seq:
        # Zero rows past the sequence: past the live length, so masked.
        q, k, v = (jnp.pad(t, ((0, q_seq - seq), (0, 0))) for t in (q, k, v))
        kv_seq = q_seq
    call = _flash_call(
        q_seq,
        kv_seq,
        head_dim,
        scale,
        num_rows=num_heads,
        heads=num_heads,
        kv_heads=k.shape[1] // head_dim,
        out_dtype=q.dtype,
        runtime_kv=True,
        rows_in=True,
        lazy_offset=lazy_offset,
        block_sizes=blocks,
        cost_estimate=_live_length_cost(q_seq, kv_seq, head_dim, num_heads),
    )
    # At most seq: the zero rows a padded call adds never count as keys.
    live = jnp.minimum(live.astype(jnp.int32).reshape(1), seq)
    out = call(jnp.concatenate([jnp.zeros_like(live), live]), q, k, v)
    return out if q_seq == seq else out[:seq]


def _splash_mha(q, k, v, scale, is_causal):
    """Stock ``make_splash_mha`` on ``[B, H, S, D]`` arrays.

    The query is scaled and padded to a block multiple; zero-padded keys are
    excluded by segment ids. Causal attention only reaches here with
    ``q_seq == kv_seq`` and equal blocks, so real rows never see padded keys.
    """
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas.ops.tpu.splash_attention import (
        splash_attention_kernel as splash,
    )
    from jax.experimental.pallas.ops.tpu.splash_attention import (
        splash_attention_mask as sam,
    )

    num_q_heads, q_seq = q.shape[1], q.shape[2]
    num_kv_heads, kv_seq = k.shape[1], k.shape[2]
    block_q, block_kv = _splash_mha_block_sizes(q_seq, kv_seq, is_causal)
    q_padded, kv_padded = _round_up(q_seq, block_q), _round_up(kv_seq, block_kv)
    logger.info(
        "TPU splash attention: q_seq=%d kv_seq=%d causal=%s -> make_splash_mha "
        "blocks=(%d, %d)",
        q_seq,
        kv_seq,
        is_causal,
        block_q,
        block_kv,
    )

    # make_splash_mha takes no scale. Keep the scaled query in f32: rounding
    # it to bf16 perturbs logits enough to change high-gain attention weights.
    output_dtype = q.dtype
    q = q.astype(jnp.float32) * scale
    k = k.astype(jnp.float32)
    if num_q_heads != num_kv_heads:
        k = jnp.repeat(k, num_q_heads // num_kv_heads, axis=1)
        v = jnp.repeat(v, num_q_heads // num_kv_heads, axis=1)
    q = jnp.pad(q, ((0, 0), (0, 0), (0, q_padded - q_seq), (0, 0)))
    k = jnp.pad(k, ((0, 0), (0, 0), (0, kv_padded - kv_seq), (0, 0)))
    v = jnp.pad(v, ((0, 0), (0, 0), (0, kv_padded - kv_seq), (0, 0)))

    mask_cls = sam.CausalMask if is_causal else sam.FullMask
    kernel = splash.make_splash_mha(
        sam.MultiHeadMask([mask_cls((q_padded, kv_padded))] * num_q_heads),
        head_shards=1,
        q_seq_shards=1,
        block_sizes=splash.BlockSizes(
            block_q=block_q,
            block_kv=block_kv,
            block_kv_compute=min(block_kv, 512),
        ),
    )
    with jax.default_matmul_precision("highest"):
        if kv_padded == kv_seq:
            out = jax.vmap(kernel)(q, k, v)
        else:
            segment_ids = splash.SegmentIds(
                q=jnp.ones((q_padded,), jnp.int32),
                kv=(jnp.arange(kv_padded) < kv_seq).astype(jnp.int32),
            )
            out = jax.vmap(functools.partial(kernel, segment_ids=segment_ids))(q, k, v)
    return out[:, :, :q_seq].astype(output_dtype)


def _register_ops() -> None:
    """Create the kernel ops; must run before torch.compile traces a model.

    A failure marks the kernels unavailable, so callers fall back to SDPA
    instead of retrying a half-registered ``torch.library`` op.
    """
    global _FLASH_OP, _FLASH_RING_OP, _FLASH_LIVE_LENGTH_OP, _SPLASH_MHA_OP
    global _FLASH_LIVE_LENGTH_PARTS_OP, _FLASH_RING_LAZY_OP, _FLASH_RING_LAZY_PREFIX_OP
    global _SPLASH_AVAILABLE
    if _FLASH_OP is not None or _SPLASH_AVAILABLE is False:
        return
    with _OPS_LOCK:
        if _FLASH_OP is not None or _SPLASH_AVAILABLE is False:
            return
        try:
            import jax

            from sglang_tpu.pallas_jax_op import cpu_export_jax_op

            def flash(
                q: jax.Array, k: jax.Array, v: jax.Array, scale: float
            ) -> jax.Array:
                return _flash_attention(q, k, v, scale)

            def flash_ring(
                q: jax.Array,
                k: jax.Array,
                v: jax.Array,
                kv_info: jax.Array | None,
                out_prev: jax.Array | None,
                lse_prev: jax.Array | None,
                scale: float,
            ) -> tuple[jax.Array, jax.Array]:
                return _flash_attention_ring(
                    q, k, v, kv_info, out_prev, lse_prev, scale
                )

            def flash_ring_lazy(
                q: jax.Array,
                k: jax.Array,
                v: jax.Array,
                kv_info: jax.Array,
                out_prev: jax.Array | None,
                lse_prev: jax.Array | None,
                qs_prev: jax.Array | None,
                scale: float,
            ) -> tuple[jax.Array, jax.Array]:
                # A resumed step, or a carry-less one over more keys than
                # the prefix kernel takes (an edit's image prefix).
                if out_prev is None:
                    out, (lse,) = _flash_attention_ring_lazy(
                        q, k, v, kv_info, None, None, scale
                    )
                    return out, lse
                carry = (lse_prev,) if qs_prev is None else (lse_prev, qs_prev)
                return _flash_attention_ring_lazy(
                    q, k, v, kv_info, out_prev, carry, scale
                )

            def flash_ring_lazy_prefix(
                q: jax.Array,
                k: jax.Array,
                v: jax.Array,
                kv_info: jax.Array,
                scale: float,
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                out, (lse, qs) = _flash_attention_ring_lazy(
                    q, k, v, kv_info, None, None, scale
                )
                return out, lse, qs

            def flash_live_length(
                q: jax.Array,
                k: jax.Array,
                v: jax.Array,
                live: jax.Array,
                scale: float,
                num_heads: int,
            ) -> jax.Array:
                return _flash_attention_live_length(q, k, v, live, scale, num_heads)

            def flash_live_length_parts(
                qkv: jax.Array,
                live: jax.Array,
                scale: float,
                num_heads: int,
                col: int,
            ) -> jax.Array:
                return _flash_attention_live_length_parts(
                    qkv, live, scale, num_heads, col
                )

            def splash_mha(
                q: jax.Array, k: jax.Array, v: jax.Array, scale: float, is_causal: bool
            ) -> jax.Array:
                return _splash_mha(q, k, v, scale, is_causal)

            def flash_fake(q, k, v, scale):
                return q.new_empty(q.shape)

            def flash_ring_fake(q, k, v, kv_info, out_prev, lse_prev, scale):
                batch, heads, q_seq = q.shape[:3]
                lse_shape = (batch, heads, NUM_SUBLANES, q_seq)
                # A ring step (kv_info given) returns its float32 carry.
                out_dtype = torch.float32 if kv_info is not None else q.dtype
                return (
                    q.new_empty(q.shape, dtype=out_dtype),
                    q.new_empty(lse_shape, dtype=torch.float32),
                )

            def flash_ring_lazy_fake(
                q, k, v, kv_info, out_prev, lse_prev, qs_prev, scale
            ):
                batch, heads, q_seq, head_dim = q.shape
                # A carry-less step returns its output transposed.
                out_shape = (batch, heads, head_dim, q_seq)
                if out_prev is not None:
                    out_shape = q.shape
                return (
                    q.new_empty(out_shape, dtype=torch.float32),
                    q.new_empty(
                        (batch, heads, NUM_SUBLANES, q_seq), dtype=torch.float32
                    ),
                )

            def flash_ring_lazy_prefix_fake(q, k, v, kv_info, scale):
                batch, heads, q_seq, head_dim = q.shape
                return (
                    q.new_empty((batch, heads, head_dim, q_seq), dtype=torch.float32),
                    q.new_empty(
                        (batch, heads, NUM_SUBLANES, q_seq), dtype=torch.float32
                    ),
                    q.new_empty(
                        (batch, heads, q_seq, 2 * head_dim), dtype=torch.bfloat16
                    ),
                )

            def flash_live_length_fake(q, k, v, live, scale, num_heads):
                return q.new_empty(q.shape)

            def flash_live_length_parts_fake(qkv, live, scale, num_heads, col):
                shards, _, shard_rows, head_dim = qkv.shape
                return qkv.new_empty((shards, num_heads, shard_rows, head_dim))

            def splash_mha_fake(q, k, v, scale, is_causal):
                return q.new_empty(q.shape)

            splash_mha_op = cpu_export_jax_op(
                "sglang_tpu_pallas::diffusion_splash_mha", splash_mha
            )
            splash_mha_op.register_fake(splash_mha_fake)
            flash_op = cpu_export_jax_op(
                "sglang_tpu_pallas::diffusion_flash_attention", flash
            )
            flash_op.register_fake(flash_fake)
            flash_ring_op = cpu_export_jax_op(
                "sglang_tpu_pallas::diffusion_flash_attention_ring", flash_ring
            )
            flash_ring_op.register_fake(flash_ring_fake)
            flash_ring_lazy_op = cpu_export_jax_op(
                "sglang_tpu_pallas::diffusion_flash_attention_ring_lazy",
                flash_ring_lazy,
            )
            flash_ring_lazy_op.register_fake(flash_ring_lazy_fake)
            flash_ring_lazy_prefix_op = cpu_export_jax_op(
                "sglang_tpu_pallas::diffusion_flash_attention_ring_lazy_prefix",
                flash_ring_lazy_prefix,
            )
            flash_ring_lazy_prefix_op.register_fake(flash_ring_lazy_prefix_fake)
            flash_live_length_op = cpu_export_jax_op(
                "sglang_tpu_pallas::diffusion_flash_attention_live_length",
                flash_live_length,
            )
            flash_live_length_op.register_fake(flash_live_length_fake)
            flash_live_length_parts_op = cpu_export_jax_op(
                "sglang_tpu_pallas::diffusion_flash_attention_live_length_parts",
                flash_live_length_parts,
            )
            flash_live_length_parts_op.register_fake(flash_live_length_parts_fake)
        except Exception as exc:
            logger.warning(
                "TPU Pallas splash attention ops failed to register (%s); using SDPA.",
                exc,
            )
            _SPLASH_AVAILABLE = False
            return
        _SPLASH_MHA_OP = splash_mha_op
        _FLASH_RING_OP = flash_ring_op
        _FLASH_RING_LAZY_OP = flash_ring_lazy_op
        _FLASH_RING_LAZY_PREFIX_OP = flash_ring_lazy_prefix_op
        _FLASH_LIVE_LENGTH_OP = flash_live_length_op
        _FLASH_LIVE_LENGTH_PARTS_OP = flash_live_length_parts_op
        _FLASH_OP = flash_op


def _sdpa_fallback_reason(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, is_causal: bool
) -> str | None:
    q_seq, kv_seq = query.shape[2], key.shape[2]
    if q_seq == 0 or kv_seq == 0:
        return "empty"
    # Short sequences, and cross-attention to fewer than 512 keys that
    # make_splash_mha cannot block without padding, stay on SDPA.
    if (q_seq <= 512 and kv_seq <= 512) or (
        not is_causal
        and q_seq != kv_seq
        and kv_seq < 512
        and (q_seq < 2048 or kv_seq % 128 != 0)
    ):
        return "short"
    if is_causal and q_seq != kv_seq:
        return "ragged causal"
    return _kernel_input_fallback_reason(query, key, value)


def _kernel_input_fallback_reason(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> str | None:
    """Why the kernels cannot take these ``[B, H, S, D]`` inputs, else None."""
    if query.shape[-1] != 128 or key.shape[-1] != 128 or value.shape[-1] != 128:
        return f"head_dim={query.shape[-1]}/{value.shape[-1]}"
    if query.shape[1] % key.shape[1] != 0:
        return f"heads={query.shape[1]}/{key.shape[1]}"
    # SDPA reports a malformed value tensor with a clear shape error.
    if value.shape[:3] != key.shape[:3]:
        return f"value shape={tuple(value.shape)} key shape={tuple(key.shape)}"
    # The kernels compute in bf16.
    if not query.dtype == key.dtype == value.dtype == torch.bfloat16:
        return f"dtype={query.dtype}/{key.dtype}/{value.dtype}"
    if not _check_splash_available():
        return "pallas unavailable"
    return None


def tpu_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float | None = None,
    is_causal: bool = False,
) -> torch.Tensor:
    """``[B, H, S, D]`` attention on TPU through the Pallas kernels, else SDPA.

    Ragged causal attention (``q_seq != kv_seq``) is rejected: SDPA's
    top-left causal mask differs from ``SDPAImpl``'s bottom-right one, so
    callers pick the semantics (``TpuSplashAttentionImpl`` routes it to
    ``SDPAImpl``).
    """
    if scale is None:
        scale = query.shape[-1] ** -0.5
    # The kernels take the row max of the raw scores, which is the max of the
    # scaled scores only for a positive scale.
    if scale <= 0:
        raise ValueError(f"tpu_attention needs a positive scale, got {scale}")
    q_seq, kv_seq = query.shape[2], key.shape[2]
    if is_causal and q_seq != kv_seq:
        raise NotImplementedError(
            f"tpu_attention: ragged causal attention (q_seq={q_seq}, "
            f"kv_seq={kv_seq}) is ambiguous; use SDPAImpl's bottom-right mask."
        )

    reason = _sdpa_fallback_reason(query, key, value, is_causal)
    if reason is None:
        _register_ops()
        if _FLASH_OP is None:
            reason = "pallas registration failed"
    if reason is None:
        q, k, v = query.contiguous(), key.contiguous(), value.contiguous()
        if _use_custom_kernel(q_seq, kv_seq, is_causal):
            return _FLASH_OP(q, k, v, scale)
        return _SPLASH_MHA_OP(q, k, v, scale, is_causal)

    log_key = (q_seq, kv_seq, is_causal, reason)
    # Logging breaks a torch.compile graph; eager runs report the fallback.
    if not torch.compiler.is_compiling() and log_key not in _logged_sdpa_fallbacks:
        _logged_sdpa_fallbacks.add(log_key)
        logger.info(
            "TPU splash attention: q_seq=%d kv_seq=%d causal=%s -> sdpa (%s)",
            q_seq,
            kv_seq,
            is_causal,
            reason,
        )
    # torch_tpu's bf16 SDPA is 1.6-2x flash attention's error (4.2e-3 against
    # 2.6e-3 relative at a 512-token causal text-encoder shape); the fallback
    # shapes are short, so float32 costs ~0.3 ms a call and lands at 3e-5.
    return F.scaled_dot_product_attention(
        query.float(),
        key.float(),
        value.float(),
        is_causal=is_causal,
        scale=scale,
        enable_gqa=query.shape[1] != key.shape[1],
    ).to(query.dtype)


def _ring_kernel_fallback_reason(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> str | None:
    if not _use_custom_kernel(query.shape[2], key.shape[2], False):
        return "short"
    return _sdpa_fallback_reason(query, key, value, False)


# float32 score bytes per query chunk of the reference attention.
_REFERENCE_SCORE_BYTES = 256 << 20


def _reference_chunk_rows(query: torch.Tensor, key: torch.Tensor) -> int:
    batch, heads, kv_seq = query.shape[0], query.shape[1], key.shape[2]
    return max(1, _REFERENCE_SCORE_BYTES // (4 * batch * heads * max(kv_seq, 1)))


def _attention_with_lse_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
    *,
    real_keys: torch.Tensor | int | None = None,
    is_causal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """float32 ``[B, H, S, D]`` attention and its natural-log LSE ``[B, H, S]``.

    Query rows run in chunks, so the float32 scores stay bounded.
    """
    if query.shape[1] != key.shape[1]:
        repeat = query.shape[1] // key.shape[1]
        key = key.repeat_interleave(repeat, dim=1)
        value = value.repeat_interleave(repeat, dim=1)
    batch, heads, q_seq, _ = query.shape
    kv_seq = key.shape[2]
    key_t, value = key.float().transpose(-1, -2), value.float()
    cols = torch.arange(kv_seq, device=query.device)
    if real_keys is not None:
        real = cols < real_keys
        # Keys past the real count may hold NaN; they must add nothing.
        value = torch.where(real[:, None], value, 0.0)
    chunk = _reference_chunk_rows(query, key)
    outs, lses = [], []
    for start in range(0, q_seq, chunk):
        scores = torch.matmul(query[:, :, start : start + chunk].float(), key_t) * scale
        if real_keys is not None:
            scores = scores.masked_fill(~real, float("-inf"))
        if is_causal:
            rows = torch.arange(start, start + scores.shape[2], device=query.device)
            scores = scores.masked_fill(cols > rows[:, None], float("-inf"))
        lse = torch.logsumexp(scores, dim=-1)
        # Rows without a real key: output 0, log-sum-exp -inf.
        probs = torch.exp(scores - lse[..., None]).nan_to_num(0.0)
        outs.append(torch.matmul(probs, value))
        lses.append(lse)
    return torch.cat(outs, dim=2), torch.cat(lses, dim=2)


def _merge_attention(
    out: torch.Tensor,
    lse: torch.Tensor,
    out_prev: torch.Tensor,
    lse_prev: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attention over two key sets from each set's output and natural-log LSE."""
    peak = torch.maximum(lse, lse_prev)
    peak = torch.where(torch.isinf(peak), torch.zeros_like(peak), peak)
    w, w_prev = torch.exp(lse - peak), torch.exp(lse_prev - peak)
    total = w + w_prev
    merged = out.float() * w[..., None] + out_prev.float() * w_prev[..., None]
    merged = merged / torch.where(total > 0, total, 1.0)[..., None]
    return merged, peak + torch.log(total)


def tpu_attention_with_lse(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
    is_causal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``[B, H, S, D]`` attention and its natural-log log-sum-exp ``[B, H, S]``
    float32, the ``return_softmax_lse`` contract of the ring merge."""
    if not is_causal and _ring_kernel_fallback_reason(query, key, value) is None:
        _register_ops()
        out, lse2 = _FLASH_RING_OP(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            None,
            None,
            None,
            scale,
        )
        return out, lse2[:, :, 0] * math.log(2.0)
    if is_causal and query.shape[2] != key.shape[2]:
        raise NotImplementedError("ragged causal attention with LSE")
    out, lse = _attention_with_lse_reference(
        query, key, value, scale, is_causal=is_causal
    )
    return out.to(query.dtype), lse


def tpu_ring_attention_step(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kv_info: torch.Tensor,
    carry: tuple[torch.Tensor, ...] | None,
    scale: float,
    *,
    lazy_offset: bool = False,
) -> tuple[torch.Tensor | None, tuple[torch.Tensor, ...]]:
    """One all-gather ring step; see ``AttentionImpl.forward_ring_resume``.

    Steps carry the float32 partial output and its log-sum-exp (base 2 from
    the kernel; natural log from the reference, which serves the shapes the
    kernel does not take), so only the returned output is rounded to the
    query dtype. The carry layouts differ by path, chosen statically from the
    shapes: kernel ``(out [B, H, S, D], lse [B, H, NUM_SUBLANES, S])`` with
    identical sublane rows, reference ``(out, lse [B, H, S])``.

    ``lazy_offset`` runs the kernel path with a lazily moved softmax offset
    instead of a running max (:func:`_flash_attention_ring_lazy`). Its
    carry-less step returns no output (``None``) and its own carry, which only
    a lazy step resumes: the output unnormalized and transposed ``[B, H, D,
    S]``, ``[B, H, NUM_SUBLANES, S]`` with rows [log-sum-exp, offset], and q
    * scale as bf16 hi | lo ``[B, H, S, 2D]`` (``None`` past
    ``_RING_LAZY_PREFIX_MAX_KEYS`` keys), so the resumed step must take the
    same queries. A resumed lazy step returns the output and the kernel carry
    above.
    """
    assert kv_info.dtype == torch.int32 and tuple(kv_info.shape) == (2,), (
        f"kv_info must be int32 [row offset, real keys], got "
        f"{kv_info.dtype} {tuple(kv_info.shape)}"
    )
    reason = _ring_kernel_fallback_reason(query, key, value)
    if reason is None:
        _register_ops()
        args = (query.contiguous(), key.contiguous(), value.contiguous(), kv_info)
        if lazy_offset and carry is None:
            if key.shape[2] <= _RING_LAZY_PREFIX_MAX_KEYS:
                return None, _FLASH_RING_LAZY_PREFIX_OP(*args, scale)
            return None, (*_FLASH_RING_LAZY_OP(*args, None, None, None, scale), None)
        if lazy_offset:
            assert len(carry) == 3, "a lazy step resumes a lazy carry-less step"
            out, lse2 = _FLASH_RING_LAZY_OP(*args, *carry, scale)
        else:
            out_prev, lse_prev = carry if carry is not None else (None, None)
            out, lse2 = _FLASH_RING_OP(*args, out_prev, lse_prev, scale)
        return out.to(query.dtype), (out, lse2)
    log_key = ("ring", query.shape[2], key.shape[2], reason)
    # Logging breaks a torch.compile graph; eager runs report the fallback.
    if not torch.compiler.is_compiling() and log_key not in _logged_sdpa_fallbacks:
        _logged_sdpa_fallbacks.add(log_key)
        logger.info(
            "TPU ring attention step: q_seq=%d kv_seq=%d -> float32 reference "
            "(%s); %d query chunks per step.",
            query.shape[2],
            key.shape[2],
            reason,
            -(-query.shape[2] // _reference_chunk_rows(query, key)),
        )
    # Same shard selection as the kernel's index map, as device data.
    batch, kv_heads = query.shape[0], key.shape[1]
    rows = kv_info[0] + torch.arange(batch * kv_heads, device=key.device)
    shard = (batch, kv_heads, *key.shape[2:])
    key = key.reshape(-1, *key.shape[2:]).index_select(0, rows).view(shard)
    value = value.reshape(-1, *value.shape[2:]).index_select(0, rows).view(shard)
    out, lse = _attention_with_lse_reference(
        query, key, value, scale, real_keys=kv_info[1]
    )
    if carry is not None:
        out, lse = _merge_attention(out, lse, *carry)
    return out.to(query.dtype), (out, lse)


class TpuSplashAttentionBackend(SDPABackend):
    """TPU Pallas attention, tuned on v7x; uncovered shapes fall back to SDPA."""

    @staticmethod
    def get_enum() -> AttentionBackendEnum:
        # The platform's own backend; TpuOOTPlatform names it tpu_splash_attn.
        return AttentionBackendEnum.OOT

    @classmethod
    def supports_ring_rotation(cls) -> bool:
        # Ring by K/V all-gather (usp.allgather_kv_ring_attn), not p2p.
        return True

    @staticmethod
    def get_impl_cls() -> type["TpuSplashAttentionImpl"]:
        return TpuSplashAttentionImpl


class TpuSplashAttentionImpl(SDPAImpl):
    """Routes eligible attention to the Pallas kernels, else to SDPA."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        causal: bool,
        softmax_scale: float,
        num_kv_heads: int | None = None,
        prefix: str = "",
        **extra_impl_args,
    ) -> None:
        super().__init__(
            num_heads=num_heads,
            head_size=head_size,
            causal=causal,
            softmax_scale=softmax_scale,
            num_kv_heads=num_kv_heads,
            prefix=prefix,
            **extra_impl_args,
        )
        if self.dropout != 0.0:
            logger.info(
                "%s: dropout=%s, using SDPA instead of the TPU splash kernels.",
                prefix or type(self).__name__,
                self.dropout,
            )
        self.use_splash = self.dropout == 0.0 and _check_splash_available()
        if self.use_splash:
            _register_ops()
            self.use_splash = _FLASH_OP is not None
        _log_resolved_mode_once(self.use_splash, self.dropout)
        # One live segment plus trailing padding (MiniMax H3's packed layout)
        # runs as one kernel call that reads the live length on device, so
        # callers pass no host bounds and a padded shape compiles once.
        self.trailing_padding_on_device = self.use_splash and bool(
            extra_impl_args.get("packed_trailing_padding", False)
        )
        # Other packed layouts stay on plain SDPA, one call per segment.
        self._sdpa = SDPAImpl(
            num_heads=num_heads,
            head_size=head_size,
            causal=causal,
            softmax_scale=softmax_scale,
            num_kv_heads=num_kv_heads,
            prefix=prefix,
            **extra_impl_args,
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata,
        return_softmax_lse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if return_softmax_lse:
            # [b, s, h, d] output and [b, h, s] natural-log LSE.
            if not self.use_splash or query.device.type != "tpu":
                output, lse = _attention_with_lse_reference(
                    query.transpose(1, 2),
                    key.transpose(1, 2),
                    value.transpose(1, 2),
                    self.softmax_scale,
                    is_causal=self.causal,
                )
                return output.to(query.dtype).transpose(1, 2), lse
            output, lse = tpu_attention_with_lse(
                query.transpose(1, 2),
                key.transpose(1, 2),
                value.transpose(1, 2),
                scale=self.softmax_scale,
                is_causal=self.causal,
            )
            return output.transpose(1, 2), lse
        # Inputs are [b, s, h, d]. Ragged causal attention needs SDPAImpl's
        # bottom-right mask, which the kernels do not take.
        if (
            not self.use_splash
            or query.device.type != "tpu"
            or (self.causal and query.shape[1] != key.shape[1])
        ):
            return super().forward(query, key, value, attn_metadata)

        output = tpu_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            scale=self.softmax_scale,
            is_causal=self.causal,
        )
        return output.transpose(1, 2)

    def forward_ring_resume(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_info: torch.Tensor,
        carry: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        # carry = (float32 partial output, log-sum-exp); its layout depends on
        # whether the kernel or the reference ran (tpu_ring_attention_step).
        # Treat it as opaque.
        if self.causal:
            raise NotImplementedError("the all-gather ring is non-causal only")
        return tpu_ring_attention_step(
            query, key, value, kv_info, carry, scale=self.softmax_scale
        )

    def forward_varlen(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cu_seqlens_host: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        # cu_seqlens = [0, used, total] without host bounds: rows [used, total)
        # are padding. Callers that pass host bounds (e.g. H3's token refiner,
        # whose length varies per prompt) keep the per-segment SDPA path.
        if self.trailing_padding_on_device and cu_seqlens_host is None:
            # [S, H, D] views in the kernel's [B, H, S, D] terms, for the checks.
            q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in (query, key, value))
            if (
                not self.causal
                and query.device.type == "tpu"
                and cu_seqlens.shape == (3,)
                and query.shape[0] >= 512
                and key.shape[0] == query.shape[0]
                and _kernel_input_fallback_reason(q, k, v) is None
            ):
                # [S, H * D] rows: one lane-dense copy of a strided view, where
                # .contiguous() pads 7 heads to 8 sublanes and the kernel's
                # reshape then relayouts again.
                rows = (t.reshape(t.shape[0], -1) for t in (query, key, value))
                output = _FLASH_LIVE_LENGTH_OP(
                    *rows,
                    cu_seqlens[1:2].to(torch.int32),
                    self.softmax_scale,
                    query.shape[1],
                )
                return output.view(query.shape)
            # The caller dropped its host bounds for this kernel; SDPA would
            # read them back and compile once per live length.
            raise ValueError(
                "live-length attention without host bounds needs the kernel: "
                f"q {tuple(query.shape)} {query.dtype} on {query.device}, "
                f"k {tuple(key.shape)}, cu_seqlens {tuple(cu_seqlens.shape)}, "
                f"causal={self.causal}"
            )
        # Packed segment lengths vary per request. Each new length compiles
        # under either backend (dynamic=False); SDPA skips the Pallas trace,
        # export and Mosaic compile on top of that, so segments stay on SDPA.
        return self._sdpa.forward_varlen(
            query,
            key,
            value,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            cu_seqlens_host=cu_seqlens_host,
        )


# Ring steps with a lazily moved softmax offset (_flash_attention_ring_lazy).
# Query blocks of at most this many rows, split evenly (16384 rows: 4 x 4096;
# 16752 / 16800 / 16512: 4 x 4224; 5 smaller blocks were 4-6% slower on tpu7x;
# 3 x 5632 (whole 256-column MXU tiles) was 3.5% better in the static schedule
# but 10% slower measured).
_RING_LAZY_MAX_BLOCK_Q = 4352
# KV blocks of at most this many keys; a whole block runs as one fast tile.
_RING_LAZY_BLOCK_KV = 2048
# Keys per sub-chunk of the rolled loop that runs everything else (exact steps,
# the partly real edge block, redos); a step over a single KV block (the prompt
# prefix) uses the short values.
_RING_LAZY_SUB = 512
_RING_LAZY_SHORT_BLOCK_Q = 4096
_RING_LAZY_SHORT_SUB = 256
# A carry-less step over at most this many keys (the prompt prefix) runs one
# exact softmax per query block (_ring_lazy_prefix_call), query blocks of
# about _RING_LAZY_PREFIX_SCORES / keys rows.
_RING_LAZY_PREFIX_MAX_KEYS = 1024
_RING_LAZY_PREFIX_SCORES = 4 * 2**20
# The prefix step's offset: its first 128 keys' max plus this (log2 units).
_RING_LAZY_PREFIX_HEADROOM = 64.0
# A prefix column whose probability sum passes this is redone exactly.
_RING_LAZY_PREFIX_SUM_LIMIT = 2.0**100
# A ragged last KV block of at most this many keys (rounded up to 128) runs as
# its own small static fast tile instead of the rolled sub-chunk loop.
_RING_LAZY_EDGE_MAX = 512


def _ring_lazy_blocks(q_seq: int, kv_seq: int) -> tuple[int, int, int]:
    """``(block_q, block_kv, sub)`` of a lazy ring step."""
    block_kv = min(_RING_LAZY_BLOCK_KV, _round_up(kv_seq, 128))
    sub = math.gcd(block_kv, _RING_LAZY_SUB)
    max_block_q = _RING_LAZY_MAX_BLOCK_Q
    if kv_seq <= block_kv:
        max_block_q = _RING_LAZY_SHORT_BLOCK_Q
        sub = math.gcd(block_kv, _RING_LAZY_SHORT_SUB)
    num_q_blocks = -(-q_seq // max_block_q)
    block_q = _round_up(-(-q_seq // num_q_blocks), 128)
    return block_q, block_kv, sub


def _ring_lazy_call(
    q_seq: int,
    kv_seq: int,
    head_dim: int,
    scale: float,
    *,
    num_rows: int,
    heads: int,
    kv_heads: int,
    resume: bool,
    qs_in: bool = False,
):
    """``pallas_call`` of a ring step with the live-length kernel's lazy
    softmax offset (see ``live_kernel`` in :func:`_flash_call`).

    Inputs: int32 ``[row offset, real keys]`` (scalar prefetch), q
    ``[rows, S, D]`` (``qs_in``: q * scale * log2(e) as bf16 hi | lo
    ``[rows, S, 2D]``), k/v ``[kv rows, S_kv, D]`` and, resuming, the carry:
    the previous output unnormalized and transposed ``[rows, D, S]`` float32
    and ``[rows, 8, S]`` with rows 0 / 1 the base-2 log-sum-exp and the offset
    the output is relative to (output = o * 2^(offset - lse)). A resumed step
    returns the float32 output ``[rows, S, D]`` and its log-sum-exp
    ``[rows, 8, S]``; a carry-less step returns its carry (same layouts as
    above).

    m holds an offset, not the running max. At the start of each KV block the
    offset moves by a whole number to the state's log2-sum-exp plus
    _LIVE_LENGTH_HEADROOM (an exact per-column rescale; the accumulator takes
    it inside the block's accumulate pass), then a fast block adds
    exp2(scores - offset) straight from the QK result. The carry enters as one
    pseudo-key (score lse_prev, value out_prev) at offset lse_prev + headroom,
    so a resumed step runs fast from its first key; a step without carry
    starts with one exact sub-chunk (offset = its max + headroom). A fast
    block or sub-chunk whose per-column sum exceeds _LIVE_LENGTH_SUM_LIMIT (or
    is inf) adds nothing to that column and is redone exactly for the flagged
    columns; the query block then stays exact.

    tpu7x notes (one TensorCore, measured): a whole KV block is one static
    [block_kv, block_q] tile, the only full-size code in the kernel (Mosaic
    unrolls every vector op; a version with fast, exact and redo copies of
    whole, ragged and edge blocks ran 5-9x slower); a ragged last block of
    at most _RING_LAZY_EDGE_MAX keys gets a second, small static tile (its
    dead keys zeroed by the P truncation mask); everything else is a rolled
    loop of sub-chunks. Resumed steps feed q * scale to the MXU as bf16
    hi + lo halves against [k, k]: K = 256 fills the MXU depth a 128-deep
    contraction leaves idle (QK alone 935 -> 969 us), so scores come out
    scaled. P is truncated to bf16 by bit mask and its sum taken over exactly
    that P: a dominant key's rounding then cancels between numerator and
    denominator (an f32 sum of the unrounded P had 1.2-1.6x the running-max
    kernel's error; the running max makes its largest P exactly 1). A
    pl.when on a vector reduction waits for the vector pipeline (~0.16 us),
    so a whole block checks its redo flags once.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    block_q, block_kv, sub = _ring_lazy_blocks(q_seq, kv_seq)
    grid_width = pl.cdiv(kv_seq, block_kv)
    subs_per_block = block_kv // sub
    # Rows of the array in the last KV block; a short ragged block runs as
    # its own static tile (a second full-size copy would cost code size).
    edge_keys = kv_seq - (grid_width - 1) * block_kv
    edge_tile = 0
    if (
        grid_width > 1
        and edge_keys < block_kv
        and _round_up(edge_keys, 128) <= _RING_LAZY_EDGE_MAX
    ):
        edge_tile = _round_up(edge_keys, 128)
    q_heads_per_kv_head = heads // kv_heads
    qk_scale = scale * LOG2_E
    headroom = _LIVE_LENGTH_HEADROOM
    # Scores scaled on the MXU (q * scale as bf16 hi + lo against [k, k]) in
    # the resumed step; a carry-less step is mostly exact steps, where the
    # split did not pay.
    qsplit = resume
    float32 = jnp.float32
    sv_dims = (((0,), (0,)), ((), ()))
    vmem_capacity_bytes = pltpu.get_tpu_info().vmem_capacity_bytes
    logger.info(
        "TPU splash attention: q_seq=%d kv_seq=%d -> lazy ring blocks=%s%s",
        q_seq,
        kv_seq,
        (block_q, block_kv, sub),
        " (resume)" if resume else "",
    )

    def kernel(kv_info_ref, q_ref, k_ref, v_ref, *refs):
        if resume:
            o_prev_ref, lse_prev_ref, *refs = refs
        o_ref, lse_ref, m_ref, l_ref, acc_ref, redo_ref, mode_ref, *refs = refs
        if qsplit and not qs_in:
            (qs_ref,) = refs
        # Read the grid indices here, not inside a pl.when region (Pallas's
        # CPU interpret mode cannot lower program_id there).
        i, j = pl.program_id(1), pl.program_id(2)

        @pl.when(j == 0)
        def init():
            mode_ref[0] = 0
            if qsplit and not qs_in:
                qc = q_ref[...].astype(float32) * qk_scale
                q_hi = qc.astype(jnp.bfloat16)
                q_lo = (qc - q_hi.astype(float32)).astype(jnp.bfloat16)
                qs_ref[...] = jnp.concatenate([q_hi, q_lo], axis=1)
            if resume:
                # The earlier keys as one pseudo-key with score lse_prev and
                # value o_prev, held at 2^-headroom of the offset. The carry
                # holds o_prev unnormalized relative to an offset m_prev, rows
                # [lse_prev, m_prev]: the normalized output is
                # o_prev * 2^(m_prev - lse_prev) (0 where lse_prev is masked).
                lse = lse_prev_ref[0:1, :]
                has = lse > 0.5 * _MASK_VALUE
                scale_prev = jnp.exp2(
                    jnp.where(has, lse_prev_ref[1:2, :] - lse - headroom, 0.0)
                )
                acc_ref[...] = o_prev_ref[...] * jnp.where(has, scale_prev, 0.0)
                shape = (NUM_SUBLANES, block_q)
                l_ref[...] = jnp.broadcast_to(
                    jnp.where(has, 2.0**-headroom, 0.0), shape
                )
                m_ref[...] = jnp.broadcast_to(
                    jnp.where(has, lse + headroom, _MASK_VALUE), shape
                )
            else:
                acc_ref[...] = jnp.zeros_like(acc_ref)
                l_ref[...] = jnp.zeros_like(l_ref)
                m_ref[...] = jnp.full_like(m_ref, _MASK_VALUE)

        def chunk_inputs(c, real, size=sub, mask_scores=True):
            # Chunk c of `size` keys of the block (c traced, or a static int);
            # `real` counts its live keys (traced) or is None when all are
            # live. Returns scaled scores [size, block_q], the values and the
            # per-key mask that truncates P to bf16 (zero for dead keys).
            lo = c * size if isinstance(c, int) else pl.multiple_of(c * size, size)
            k_chunk = k_ref[pl.ds(lo, size), :]
            v_chunk = v_ref[pl.ds(lo, size), :]
            if qsplit:
                qk = lax.dot_general(
                    jnp.concatenate([k_chunk, k_chunk], axis=1),
                    (q_ref if qs_in else qs_ref)[...],
                    NT_DIM_NUMBERS,
                    preferred_element_type=float32,
                )
            else:
                qk = (
                    lax.dot_general(
                        k_chunk,
                        q_ref[...],
                        NT_DIM_NUMBERS,
                        preferred_element_type=float32,
                    )
                    * qk_scale
                )
            keep = jnp.uint32(0xFFFF0000)
            if real is not None:
                # Keys from `real` on are padding or past the array: drop their
                # scores (or P, by the mask) and zero their values (they may
                # hold NaN).
                rows = lax.broadcasted_iota(jnp.int32, (size, 1), 0)
                if mask_scores:
                    qk = jnp.where(rows < real, qk, _MASK_VALUE)
                else:
                    keep = jnp.where(rows < real, keep, jnp.uint32(0))
                v_chunk = jnp.where(rows < real, v_chunk, jnp.zeros_like(v_chunk))
            return qk, v_chunk, keep

        def pv(s_curr, v_chunk, keep=jnp.uint32(0xFFFF0000)):
            # (probability sum [1, block_q], P^T V [D, block_q]) of P truncated
            # to bf16 (bit mask); the sum is over exactly that P.
            bits = lax.bitcast_convert_type(s_curr, jnp.uint32)
            s_curr = lax.bitcast_convert_type(bits & keep, float32)
            o_curr = lax.dot_general(
                v_chunk,
                s_curr.astype(jnp.bfloat16),
                sv_dims,
                preferred_element_type=float32,
            )
            return s_curr.sum(axis=0, keepdims=True), o_curr

        def exact_step(c, real, redo=None):
            # The reference step with offset max(state log2-sum-exp, chunk
            # max) + headroom; with `redo` ([1, block_q] bool) only those
            # columns change.
            qk, v_chunk, _ = chunk_inputs(c, real)
            m_prev, l_prev = m_ref[...], l_ref[...]
            pos = l_prev > 0
            log_l = jnp.log2(jnp.where(pos, l_prev, 1.0))
            m_curr = qk.max(axis=0)[None, :]
            new_max = jnp.logical_not(pos) | (m_curr >= m_prev + log_l)
            m_next = jnp.where(
                new_max,
                m_curr + headroom,
                m_prev + jnp.round(log_l) + headroom,
            )
            if redo is not None:
                m_next = jnp.where(redo, m_next, m_prev)
            s_curr = jnp.exp2(qk - m_next[0:1])
            if redo is not None:
                s_curr = jnp.where(redo, s_curr, 0.0)
            l_curr, o_curr = pv(s_curr, v_chunk)
            alpha = jnp.exp2(m_prev - m_next)
            acc_ref[...] = alpha[0:1, ...] * acc_ref[...] + o_curr
            m_ref[...], l_ref[...] = m_next, l_curr + alpha * l_prev

        def fast_step(c, real, size=sub, alpha=None):
            # exp2(scores - offset) with no max pass. `alpha`: the block's
            # rebase factor, applied in this accumulate pass.
            qk, v_chunk, keep = chunk_inputs(c, real, size, mask_scores=False)
            l_curr, o_curr = pv(jnp.exp2(qk - m_ref[0:1, :]), v_chunk, keep)
            # NaN compares false: a NaN column is never redone.
            over = l_curr > _LIVE_LENGTH_SUM_LIMIT
            if q_seq % block_q:
                # Stale VMEM columns past q_seq never switch the block to exact.
                cols = i * block_q + lax.broadcasted_iota(jnp.int32, over.shape, 1)
                over = over & (cols < q_seq)
            acc_prev = acc_ref[...]
            if alpha is not None:
                acc_prev = alpha * acc_prev
            l_ref[...] = l_ref[...] + jnp.where(over, 0.0, l_curr)
            acc_ref[...] = acc_prev + jnp.where(over, 0.0, o_curr)
            # One flag row per call: a static tile's sub-chunks share it.
            redo_ref[c] = jnp.broadcast_to(
                jnp.where(over, 1.0, 0.0), (NUM_SUBLANES, block_q)
            )

        def step(c, real):
            exact = mode_ref[0] > 0
            if not resume:
                # Without a carry the query block's first sub-chunk sets the
                # offset.
                exact = exact | ((j == 0) & (c == 0))

            @pl.when(exact)
            def _():
                exact_step(c, real)
                redo_ref[c] = jnp.zeros((NUM_SUBLANES, block_q), float32)

            pl.when(jnp.logical_not(exact))(lambda: fast_step(c, real))

        def rebase(apply_acc):
            # Offset to the state's log2-sum-exp plus the headroom, by a whole
            # number (an exact rescale), before a block's keys: the block may
            # then grow each column by ~limit + headroom. Returns the factor;
            # the accumulator takes it here or in its next accumulate pass.
            l_now = l_ref[0:1, :]
            pos = l_now > 0
            shift = jnp.where(
                pos, jnp.round(jnp.log2(jnp.where(pos, l_now, 1.0))) + headroom, 0.0
            )
            alpha = jnp.exp2(-shift)
            m_ref[...] = m_ref[...] + shift
            l_ref[...] = alpha * l_ref[...]
            if apply_acc:
                acc_ref[...] = alpha * acc_ref[...]
            return alpha

        # A count past the array would read stale VMEM rows unmasked.
        real_keys = jnp.minimum(kv_info_ref[1], kv_seq)
        # Real keys of this block (0 for blocks past the last one).
        n = jnp.clip(real_keys - j * block_kv, 0, block_kv)
        full, tail = n // sub, n % sub
        whole_fast = (n == block_kv) & (mode_ref[0] == 0)
        if not resume:
            whole_fast = whole_fast & (j > 0)
        fast = whole_fast
        if edge_tile:
            # The ragged last block (the array's last edge_keys rows, any of
            # them live): one static fast tile of edge_tile keys.
            edge_fast = (j == grid_width - 1) & (n > 0) & (mode_ref[0] == 0)
            if not resume:
                edge_fast = edge_fast & (j > 0)
            fast = whole_fast | edge_fast

            @pl.when(edge_fast)
            def edge_block():
                fast_step(0, n, edge_tile, alpha=rebase(apply_acc=False))

        @pl.when(whole_fast)
        def whole_block():
            fast_step(0, None, block_kv, alpha=rebase(apply_acc=False))

        @pl.when(jnp.logical_not(fast))
        def sub_chunks():
            @pl.when(n > 0)
            def _():
                rebase(apply_acc=True)

            def full_body(c, carry):
                step(c, None)
                return carry

            lax.fori_loop(0, full, full_body, 0)
            pl.when(tail > 0)(lambda: step(full, tail))

        def redo_body(c, carry, shared=False):
            flags = redo_ref[0 if shared else c]

            @pl.when(jnp.max(flags) > 0.0)
            def _():
                exact_step(c, jnp.minimum(n - c * sub, sub), redo=flags[0:1] > 0.0)
                mode_ref[0] = 1

            return carry

        # A fast tile flags all its sub-chunks alike: one check.
        @pl.when(fast)
        def _():
            @pl.when(jnp.max(redo_ref[0]) > 0.0)
            def _():
                lax.fori_loop(
                    0,
                    (n + sub - 1) // sub,
                    functools.partial(redo_body, shared=True),
                    0,
                )

        @pl.when(jnp.logical_not(fast))
        def _():
            lax.fori_loop(0, full + (tail > 0).astype(jnp.int32), redo_body, 0)

        @pl.when(j == grid_width - 1)
        def end():
            l = l_ref[...]
            l_safe = jnp.where(l > 0, l, 1.0)
            lse = jnp.where(l > 0, m_ref[...] + jnp.log2(l_safe), _MASK_VALUE)
            if resume:
                l_inv = jnp.tile(1.0 / l_safe, (head_dim // NUM_SUBLANES, 1))
                o_ref[...] = (acc_ref[...] * l_inv).T.astype(o_ref.dtype)
                lse_ref[...] = lse
            else:
                # The carry: the accumulator unnormalized and rows [lse, m].
                o_ref[...] = acc_ref[...]
                row = lax.broadcasted_iota(jnp.int32, lse.shape, 0)
                lse_ref[...] = jnp.where(row == 1, m_ref[...], lse)

    def q_index(h, i, j, *_):
        return (h, i, 0)

    def kv_index(h, i, j, kv_info):
        row = (h // heads) * kv_heads + (h % heads) // q_heads_per_kv_head
        # Blocks past the last real key skip compute; repeating the last real
        # block's index there lets the pipeline skip their K/V copies.
        real = jnp.minimum(kv_info[1], kv_seq)
        last = jnp.maximum((real + block_kv - 1) // block_kv - 1, 0)
        return (row + kv_info[0], jnp.minimum(j, last), 0)

    def lse_index(h, i, j, *_):
        return (h, 0, i)

    in_specs = [
        pl.BlockSpec((None, block_q, 2 * head_dim if qs_in else head_dim), q_index),
        pl.BlockSpec((None, block_kv, head_dim), kv_index),
        pl.BlockSpec((None, block_kv, head_dim), kv_index),
    ]
    # The carry between the steps holds the output transposed ([rows, D, S]):
    # the accumulator's own layout, so neither step transposes it.
    carry_spec = pl.BlockSpec((None, head_dim, block_q), lse_index)
    if resume:
        in_specs += [carry_spec, pl.BlockSpec((None, NUM_SUBLANES, block_q), lse_index)]
        out_specs = [pl.BlockSpec((None, block_q, head_dim), q_index)]
        out_shape = [jax.ShapeDtypeStruct((num_rows, q_seq, head_dim), jnp.float32)]
    else:
        out_specs = [carry_spec]
        out_shape = [jax.ShapeDtypeStruct((num_rows, head_dim, q_seq), jnp.float32)]
    out_specs.append(pl.BlockSpec((None, NUM_SUBLANES, block_q), lse_index))
    out_shape.append(jax.ShapeDtypeStruct((num_rows, NUM_SUBLANES, q_seq), jnp.float32))
    scratch_shapes = [
        pltpu.VMEM((NUM_SUBLANES, block_q), jnp.float32),  # offset m
        pltpu.VMEM((NUM_SUBLANES, block_q), jnp.float32),  # sum l
        pltpu.VMEM((head_dim, block_q), jnp.float32),  # accumulator (transposed)
        # Redo flags of the grid step's sub-chunks.
        pltpu.VMEM((subs_per_block, NUM_SUBLANES, block_q), jnp.float32),
        # 1 once a sub-chunk of the query block was redone: exact from then on.
        pltpu.SMEM((1,), jnp.int32),
    ]
    if qsplit and not qs_in:
        scratch_shapes.append(pltpu.VMEM((block_q, 2 * head_dim), jnp.bfloat16))
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_rows, pl.cdiv(q_seq, block_q), grid_width),
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            flags={"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True},
            vmem_limit_bytes=vmem_capacity_bytes,
        ),
        out_shape=out_shape,
        name="diffusion_flash_attention_ring_lazy",
    )


def _ring_lazy_prefix_call(
    q_seq: int,
    kv_seq: int,
    head_dim: int,
    scale: float,
    *,
    num_rows: int,
    heads: int,
    kv_heads: int,
):
    """``pallas_call`` of a carry-less ring step whose keys fit one block (the
    prompt prefix). Same inputs as :func:`_ring_lazy_call` without the carry;
    returns the carry of :func:`_ring_lazy_call` (output unnormalized and
    transposed, rows [lse, offset]) plus q * scale * log2(e) as bf16 hi | lo
    ``[rows, S, 2D]``, the resume step's query operand.

    One pass over the block with a fixed offset per query: the max of its
    first 128 keys plus _RING_LAZY_PREFIX_HEADROOM (64; keys up to ~190 above
    it stay finite in float32, keys 60 below the true max still count fully).
    P is truncated to bf16 and masked to the live keys by one AND. A column
    whose sum passes 2^100 (or is NaN) sends the query block to an exact
    rolled running-max loop over 128-key chunks. tpu7x (static schedule,
    8192 x 512 step): one pass 9.8k bundles vs the running-max kernel's
    10k + 1.9k transposes; a separate first-chunk product for the offset or
    chunks skipped when dead (pl.when regions) were slower."""
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    block_kv = _round_up(kv_seq, 128)
    max_block_q = min(max(_RING_LAZY_PREFIX_SCORES // block_kv, 1024), 8192)
    num_q_blocks = -(-q_seq // max_block_q)
    block_q = _round_up(-(-q_seq // num_q_blocks), 128)
    q_heads_per_kv_head = heads // kv_heads
    qk_scale = scale * LOG2_E
    float32 = jnp.float32
    sv_dims = (((0,), (0,)), ((), ()))
    first = min(block_kv, 128)
    headroom = _RING_LAZY_PREFIX_HEADROOM
    limit = _RING_LAZY_PREFIX_SUM_LIMIT
    redo_sub = min(block_kv, 128)
    vmem_capacity_bytes = pltpu.get_tpu_info().vmem_capacity_bytes
    logger.info(
        "TPU splash attention: q_seq=%d kv_seq=%d -> lazy ring prefix blocks=%s",
        q_seq,
        kv_seq,
        (block_q, block_kv),
    )

    def kernel(
        kv_info_ref, q_ref, k_ref, v_ref, o_ref, lse_ref, qs_ref, m_ref, l_ref, acc_ref
    ):
        real = jnp.minimum(kv_info_ref[1], kv_seq)
        # q * scale as bf16 hi + lo against [k, k] (K = 256, scaled scores),
        # written to the carry: the resume step multiplies with it too.
        qc = q_ref[...].astype(float32) * qk_scale
        q_hi = qc.astype(jnp.bfloat16)
        q_lo = (qc - q_hi.astype(float32)).astype(jnp.bfloat16)
        qs_ref[...] = jnp.concatenate([q_hi, q_lo], axis=1)

        def scores(lo, size):
            # Raw scaled scores [size, block_q] (padding keys unmasked), the
            # values with padding rows zeroed, and the per-key bit mask that
            # truncates P to bf16 and zeroes padding keys in one AND.
            k = k_ref[pl.ds(lo, size), :]
            qk = lax.dot_general(
                jnp.concatenate([k, k], axis=1),
                qs_ref[...],
                NT_DIM_NUMBERS,
                preferred_element_type=float32,
            )
            rows = lo + lax.broadcasted_iota(jnp.int32, (size, 1), 0)
            live = rows < real
            v = jnp.where(live, v_ref[pl.ds(lo, size), :], jnp.zeros((), v_ref.dtype))
            keep = jnp.where(live, jnp.uint32(0xFFFF0000), jnp.uint32(0))
            return qk, v, live, keep

        def pv(s_curr, v, keep):
            # P truncated to bf16 (bit mask, padding keys -> 0); the sum is
            # over exactly that P.
            bits = lax.bitcast_convert_type(s_curr, jnp.uint32)
            p = lax.bitcast_convert_type(bits & keep, float32)
            o = lax.dot_general(
                v, p.astype(jnp.bfloat16), sv_dims, preferred_element_type=float32
            )
            return p.sum(axis=0, keepdims=True), o

        def finish(m, l, o):
            # The carry: o unnormalized (relative to offset m), then rows
            # [lse, m] (see _ring_lazy_call's init).
            has = l > 0
            o_ref[...] = o
            lse = jnp.where(has, m + jnp.log2(jnp.where(has, l, 1.0)), _MASK_VALUE)
            row = lax.broadcasted_iota(jnp.int32, (NUM_SUBLANES, block_q), 0)
            lse_ref[...] = jnp.where(row == 1, m, lse)

        # One pass with a fixed offset: the first chunk's max plus a headroom
        # that keeps every key up to ~headroom + 2^7 above it finite.
        qk, v, live, keep = scores(0, block_kv)
        m = (
            jnp.where(live[:first], qk[:first], _MASK_VALUE).max(axis=0, keepdims=True)
            + headroom
        )
        l, o = pv(jnp.exp2(qk - m), v, keep)
        ok = l < limit
        finish(m, l, o)

        # A column past the limit (or NaN): redo the block exactly, a rolled
        # running-max loop over chunks of keys.
        @pl.when(jnp.min(jnp.where(ok, 1.0, 0.0)) < 1.0)
        def _():
            m_ref[...] = jnp.full_like(m_ref, _MASK_VALUE)
            l_ref[...] = jnp.zeros_like(l_ref)
            acc_ref[...] = jnp.zeros_like(acc_ref)

            def body(c, carry):
                lo = pl.multiple_of(c * redo_sub, redo_sub)
                qk, v, live, keep = scores(lo, redo_sub)
                qk = jnp.where(live, qk, _MASK_VALUE)
                m_prev = m_ref[...]
                m_next = jnp.maximum(m_prev, qk.max(axis=0, keepdims=True))
                l_c, o_c = pv(jnp.exp2(qk - m_next), v, keep)
                alpha = jnp.exp2(m_prev - m_next)
                m_ref[...] = m_next
                l_ref[...] = alpha * l_ref[...] + l_c
                acc_ref[...] = alpha * acc_ref[...] + o_c
                return carry

            lax.fori_loop(0, pl.cdiv(real, redo_sub), body, 0)
            finish(m_ref[...], l_ref[...], acc_ref[...])

    def q_index(h, i, *_):
        return (h, i, 0)

    def kv_index(h, i, kv_info):
        row = (h // heads) * kv_heads + (h % heads) // q_heads_per_kv_head
        return (row + kv_info[0], 0, 0)

    def t_index(h, i, *_):
        return (h, 0, i)

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_rows, pl.cdiv(q_seq, block_q)),
            in_specs=[
                pl.BlockSpec((None, block_q, head_dim), q_index),
                pl.BlockSpec((None, block_kv, head_dim), kv_index),
                pl.BlockSpec((None, block_kv, head_dim), kv_index),
            ],
            out_specs=[
                pl.BlockSpec((None, head_dim, block_q), t_index),
                pl.BlockSpec((None, NUM_SUBLANES, block_q), t_index),
                pl.BlockSpec((None, block_q, 2 * head_dim), q_index),
            ],
            scratch_shapes=[
                pltpu.VMEM((1, block_q), jnp.float32),
                pltpu.VMEM((1, block_q), jnp.float32),
                pltpu.VMEM((head_dim, block_q), jnp.float32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            flags={"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True},
            vmem_limit_bytes=vmem_capacity_bytes,
        ),
        out_shape=[
            jax.ShapeDtypeStruct((num_rows, head_dim, q_seq), jnp.float32),
            jax.ShapeDtypeStruct((num_rows, NUM_SUBLANES, q_seq), jnp.float32),
            jax.ShapeDtypeStruct((num_rows, q_seq, 2 * head_dim), jnp.bfloat16),
        ],
        name="diffusion_flash_attention_ring_lazy_prefix",
    )


def _flash_attention_ring_lazy(q, k, v, kv_info, out_prev, lse_prev, scale):
    """Qwen-Image 2.1's ring step (prefix step, then the resumed target step)
    with the live-length kernel's lazy softmax offset instead of a running
    max. Arguments as :func:`_flash_attention_ring` with ``kv_info`` given
    (q ``[B, H, S, D]``; k/v ``[N, H_kv, S_kv, D]``, kv_info = int32 ``[row
    offset, real keys]``). The carry between the two steps is this
    function's own: a carry-less step returns ``(out, carry)`` with ``out``
    float32 ``[B, H, D, S]`` (unnormalized, transposed) and ``carry`` a tuple
    of ``[B, H, NUM_SUBLANES, S]`` (rows [lse, offset]) and, from the prefix
    kernel, q * scale * log2(e) as bf16 hi | lo ``[B, H, S, 2D]``; the
    resumed step takes them as ``(out_prev, lse_prev)`` and returns the
    float32 output ``[B, H, S, D]`` and its base-2 log-sum-exp."""
    batch, heads, q_seq, head_dim = q.shape
    resume = out_prev is not None
    dims = dict(num_rows=batch * heads, heads=heads, kv_heads=k.shape[1])

    def flat(t):
        return t.reshape(-1, *t.shape[2:])

    if resume:
        # The carry: (lse,) or (lse, q * scale as bf16 hi | lo).
        lse_prev, *qs = lse_prev
        call = _ring_lazy_call(
            q_seq, k.shape[2], head_dim, scale, resume=True, qs_in=bool(qs), **dims
        )
        q_in = flat(qs[0]) if qs else flat(q)
        out, lse = call(kv_info, q_in, flat(k), flat(v), flat(out_prev), flat(lse_prev))
        return out.reshape(q.shape), lse.reshape(batch, heads, NUM_SUBLANES, q_seq)
    if k.shape[2] <= _RING_LAZY_PREFIX_MAX_KEYS:
        call = _ring_lazy_prefix_call(q_seq, k.shape[2], head_dim, scale, **dims)
    else:
        call = _ring_lazy_call(q_seq, k.shape[2], head_dim, scale, resume=False, **dims)
    out, lse, *qs = call(kv_info, flat(q), flat(k), flat(v))
    # A carry-less step returns its output transposed ([B, H, D, S]) and, as
    # the carry, its base-2 log-sum-exp [B, H, 8, S] and (prefix kernel) the
    # split q its resume step multiplies with.
    carry = (lse.reshape(batch, heads, NUM_SUBLANES, q_seq),)
    if qs:
        carry += (qs[0].reshape(batch, heads, q_seq, 2 * head_dim),)
    return out.reshape(batch, heads, head_dim, q_seq), carry
