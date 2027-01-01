# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Prefill tiles with transposed scores: S^T = K Q^T, O^T = V P^T.

The standard tile computes scores [(token, q head) rows, keys] and is bound by
MXU result pops: every f32 [8, 256] half of a QK or PV matmul is popped, the
PV result is as wide as a vreg although the head is 64 lanes, and the running
max / sum need cross-lane reductions and lane-replicated carries. With keys
along sublanes and (token, q head) rows along lanes:

* the column max and sum are elementwise across vregs (no cross-lane work),
* m, l and alpha are one lane vector per 128 rows instead of [rows, 128],
* O^T = V^T P^T is [head_dim, rows], 4x fewer MXU rows and result pops than
  P V, and a block of ones rows in V^T yields l for free,
* K streams through the MXU as the LHS; with fp8 K and fp8 q it takes one
  MXU op per 32 keys. A bf16 q would upcast K and cost 3-4x, so Q^T is stored
  as two fp8 terms hi + lo (about bf16 precision) and S^T = [K; K]^T [hi; lo]
  is one fp8 matmul whose contraction 2 * head_dim still fits one MXU pass.
  The fp8 MXU result itself is only about bf16 precise (not f32 accumulated),
  so scores stay noisier than the standard tile's.

One compute block is bq_c tokens x q heads = 128k lanes; scratch carries are
m [KV, 1, rows] and acc [KV, head_dim + 16, rows] in f32, and Q^T is built
once per (sequence, q block) in VMEM.
"""

import dataclasses
import math

import jax
import jax.experimental.pallas as pl
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
from jax import lax

from sglang_tpu.attention.pallas.batched_rpa import configs, transposed_streams, utils

LOG2E = 1.0 / math.log(2.0)


@dataclasses.dataclass(frozen=True)
class LazyQ:
    """The q block left in VMEM: refresh_qt loads one KV head's rows when it rebuilds Q^T."""

    ref: jax.Ref  # u32 [KV * head_rows, aligned_q_head_dim]
    head_rows: int  # u32 rows of one KV head
    dtype: jnp.dtype

    def head(self, kv_head: int) -> jax.Array:
        """[rows, aligned_q_head_dim] of one KV head."""
        return utils.strided_load(
            self.ref, kv_head * self.head_rows, self.head_rows, 1, dtype=self.dtype
        )

    def all_heads(self, num_kv_heads: int) -> jax.Array:
        """[1, KV, rows, aligned_q_head_dim] in one load."""
        q = utils.strided_load(
            self.ref, 0, num_kv_heads * self.head_rows, 1, dtype=self.dtype
        )
        return q.reshape(1, num_kv_heads, -1, q.shape[-1])


def _partial_q_io_blocks(
    q_rows: jax.Array,
    partial_q: jax.Array,
    *,
    bq_sz: int,
    main_tokens: int,
    tail_tokens: int,
) -> tuple[jax.Array, jax.Array]:
    """Partition live query tokens into ``main_tokens`` blocks and ``tail_tokens`` tail.

    Shared by ``refresh_qt`` and ``store_tile`` so partial-Q input quantization,
    output normalization/packing, and ``acc_ref`` zeroing cover identical token
    ranges. Full-Q blocks (``partial_q == False``) cover all ``bq_sz`` tokens;
    partial-Q blocks round ``q_rows`` up to whole ``tail_tokens`` groups matching
    the ``skip_pad_q`` compute loop.

    Args:
        q_rows: Dynamic live query rows remaining in the current q block (tokens).
        partial_q: Boolean scalar; ``True`` when the block takes the grouped
            partial-Q compute path.
        bq_sz: Static q-block size in tokens (multiple of ``main_tokens``).
        main_tokens: Static main-loop slice width in tokens (``TOK_TOKENS = 256``).
        tail_tokens: Static tail-loop slice width in tokens (``skip_group_tokens``,
            e.g. 64; strictly divides ``main_tokens``).

    Returns:
        ``(n_main, n_tail)`` int32 loop trip counts such that
        ``n_main * main_tokens + n_tail * tail_tokens == live_tokens``.
    """
    n_groups = bq_sz // tail_tokens
    live_groups = jnp.clip((q_rows + tail_tokens - 1) // tail_tokens, 1, n_groups)
    live_tokens = jnp.where(partial_q, live_groups * tail_tokens, bq_sz)
    n_main = live_tokens // main_tokens
    n_tail = (live_tokens - n_main * main_tokens) // tail_tokens
    return n_main, n_tail


def refresh_qt(
    q: LazyQ,
    qt_ref: jax.Ref,  # [KV, 2 * aligned_kv_head_dim, rows]: hi, then lo
    qkey_ref: jax.Ref,  # SMEM [2]: (s_idx, q_idx) the cached Q^T belongs to
    s_idx: jax.Array,
    q_idx: jax.Array,
    *,
    cfgs: configs.RpaConfigs,
    q_rows: jax.Array | None = None,
    partial_q: jax.Array | None = None,
):
    """Rebuilds the fp8 Q^T when the step moved to another (sequence, q block).

    When ``no_max`` and ``skip_pad_q`` are active with aligned ``TOK_TOKENS``
    and ``skip_group_tokens`` slices, quantizes only the live query blocks in a
    rolled ``TOK_TOKENS`` (256-token) main loop plus an optional
    ``skip_group_tokens`` (64-token) tail loop, keeping padded partial-Q rows
    untouched and bounding IMEM footprint.
    """
    changed = jnp.logical_or(s_idx != qkey_ref[0], q_idx != qkey_ref[1])

    @pl.when(changed)
    def _():
        scale = cfgs.model.sm_scale * LOG2E * (cfgs.serve.scale_k or 1.0)
        hd = cfgs.aligned_kv_head_dim
        info = jnp.finfo(qt_ref.dtype)
        heads = cfgs.aligned_num_q_heads_per_kv_head
        q_p = heads // cfgs.serve.packing_q
        main_tokens = configs.TOK_TOKENS
        tail_tokens = skip_group_tokens(cfgs) if skips_pad_q(cfgs) else cfgs.bq_sz
        tail_rows = tail_tokens * q_p
        tail_lanes = tail_tokens * heads
        if (
            _ENABLE_PARTIAL_Q_IO
            and cfgs.serve.no_max
            and skips_pad_q(cfgs)
            and q_rows is not None
            and partial_q is not None
            and q.ref.shape[-1] == pltpu.get_tpu_info().num_lanes
            and cfgs.bq_sz % main_tokens == 0
            and main_tokens % tail_tokens == 0
            and tail_tokens < main_tokens
            and (main_tokens * q_p) % 8 == 0
            and tail_rows % 8 == 0
            and q.head_rows % 8 == 0
            and tail_lanes % 128 == 0
        ):
            main_rows = main_tokens * q_p
            main_lanes = main_tokens * heads
            n_main, n_tail = _partial_q_io_blocks(
                q_rows,
                partial_q,
                bq_sz=cfgs.bq_sz,
                main_tokens=main_tokens,
                tail_tokens=tail_tokens,
            )

            def _quantize_slice(tok_base, n_rows, n_lanes):
                cols = pl.ds(pl.multiple_of(tok_base * heads, 128), n_lanes)
                for kv_head in range(cfgs.model.num_kv_heads):
                    start_row = pl.multiple_of(
                        kv_head * q.head_rows + tok_base * q_p, 8
                    )
                    q_blk = utils.strided_load(
                        q.ref, start_row, n_rows, 1, dtype=q.dtype
                    )
                    qt = q_blk.T[:hd].astype(jnp.float32) * scale
                    qt = jnp.clip(qt, float(info.min), float(info.max))
                    hi = qt.astype(qt_ref.dtype)
                    lo = (qt - hi.astype(jnp.float32)).astype(qt_ref.dtype)
                    qt_ref[kv_head, :, cols] = jnp.concatenate([hi, lo], axis=0)

            def _qt_main(i, carry):
                _quantize_slice(i * main_tokens, main_rows, main_lanes)
                return carry

            lax.fori_loop(0, n_main, _qt_main, 0, unroll=False)

            base_tok = n_main * main_tokens

            @pl.when(n_tail > 0)
            def _():
                def _qt_tail(i, carry):
                    _quantize_slice(base_tok + i * tail_tokens, tail_rows, tail_lanes)
                    return carry

                lax.fori_loop(0, n_tail, _qt_tail, 0, unroll=False)
        else:
            # no_max: per KV head, transposed in q's dtype (half the f32 transposes); the
            # shifted tile keeps its one load and f32 transpose (unchanged lowering).
            q_all = None if cfgs.serve.no_max else q.all_heads(cfgs.model.num_kv_heads)
            for kv_head in range(cfgs.model.num_kv_heads):
                if cfgs.serve.no_max:
                    qt = (
                        q.head(kv_head).T[:hd].astype(jnp.float32) * scale
                    )  # [hd, rows]
                else:
                    qt = (q_all[0, kv_head].astype(jnp.float32) * scale).T[:hd]
                qt = jnp.clip(qt, float(info.min), float(info.max))
                # Scores reach ~44 in log2 units: a lone e4m3 q (3 mantissa bits) puts
                # whole units of error into exp2; lo brings q to ~2^-8.
                hi = qt.astype(qt_ref.dtype)
                lo = (qt - hi.astype(jnp.float32)).astype(qt_ref.dtype)
                qt_ref[kv_head] = jnp.concatenate([hi, lo], axis=0)
        qkey_ref[0] = s_idx
        qkey_ref[1] = q_idx


# skip_pad_q's grouped tile runs its groups in a rolled loop, which costs more per row
# than the unrolled full tile. Measured on TPU7x (16 q / 2 KV heads, head_dim 64):
# - Fewer than 4 groups per q block always loses, so require at least 4 groups.
# - For Global attention (sliding_window is None) with bq_sz >= 1024 and fine groups
#   (groups >= 16, e.g. 16 groups of 64), the 4-chunk interleaved grouped loop beats
#   the full tile up to 75% live rows (768/1024; 832..896 rows run faster on the
#   unrolled full tile).
# - Smaller q blocks (512 SWA, 256), sliding-window configs, and coarser group counts
#   (e.g. 4 groups of 256) keep the 50% cap.
SKIP_PAD_Q_MIN_GROUPS = 4
SKIP_PAD_Q_MAX_LIVE_FRACTION = 0.5
SKIP_PAD_Q_LARGE_BQ_MIN_TOKENS = 1024
SKIP_PAD_Q_LARGE_BQ_MIN_GROUPS = 16
SKIP_PAD_Q_LARGE_BQ_MAX_LIVE_FRACTION = 0.75

# Interleaved EUP/VALU exp2 split for unmasked full-Q global tiles (kc >= 1024):
# offloading 16 of every 64 key rows (25%) onto VALU via degree-2 Chebyshev exp2
# removes dynamic EUP stalls while keeping VALU under the MXU MRB pop wall.
_UNMASKED_EXP2_STRIP_ROWS = 64
_UNMASKED_EXP2_EUP_ROWS = 48
_UNMASKED_EXP2_MIN_KC = 1024
# At bkv >= 2048 keys/tile, roll the KV-head loop on unmasked full-Q tiles so
# total VLIW bundles stay near ~38.6K (~10K headroom under TPU7x's ~48.5K IMEM
# cliff) even with 4x masked-loop unrolling.
_UNMASKED_KV_LOOP_MIN_BKV = 2048
_MASKED_LOOP_UNROLL = 4


def skip_group_tokens(cfgs: configs.RpaConfigs) -> int:
    """Query tokens per partial-block loop iteration: the configured group rounded down
    to whole compute blocks, and to a divisor of the q block (the whole block if none)."""
    per = max(1, cfgs.serve.skip_pad_q_group // cfgs.bq_c_sz)
    n_blocks = cfgs.bq_sz // cfgs.bq_c_sz
    while n_blocks % per:
        per -= 1
    return per * cfgs.bq_c_sz


def skips_pad_q(cfgs: configs.RpaConfigs) -> bool:
    """Whether skip_pad_q compiles the grouped tile: enough groups per q block."""
    groups = cfgs.bq_sz // skip_group_tokens(cfgs)
    return cfgs.serve.skip_pad_q and groups >= SKIP_PAD_Q_MIN_GROUPS


def skip_pad_q_max_rows(cfgs: configs.RpaConfigs) -> int:
    """The most real queries a partial q block may hold to take the grouped tile.

    Args:
        cfgs: Static batched-RPA kernel configuration.
    """
    group_tokens = skip_group_tokens(cfgs)
    groups = cfgs.bq_sz // group_tokens
    if (
        cfgs.model.sliding_window is None
        and cfgs.bq_sz >= SKIP_PAD_Q_LARGE_BQ_MIN_TOKENS
        and groups >= SKIP_PAD_Q_LARGE_BQ_MIN_GROUPS
    ):
        max_live_fraction = SKIP_PAD_Q_LARGE_BQ_MAX_LIVE_FRACTION
    else:
        max_live_fraction = SKIP_PAD_Q_MAX_LIVE_FRACTION
    max_rows = int(groups * max_live_fraction) * group_tokens
    assert max_rows % group_tokens == 0
    return max_rows


def _head(x: jax.Array, kv_head) -> jax.Array:
    """Select ``x[0, kv_head]`` from ``[1, Hkv, rows, cols]`` fp8.

    When ``transposed_kv_loop`` traces ``kv_head`` inside ``pl.loop``, selects
    among the packed uint32 words of each head.
    """
    if isinstance(kv_head, int):
        return x[0, kv_head]
    words = [pltpu.bitcast(x[0, h], jnp.uint32) for h in range(x.shape[1])]
    out = words[0]
    for h in range(1, len(words)):
        out = jnp.where(kv_head == h, words[h], out)
    return pltpu.bitcast(out, x.dtype)


def _kq(k: jax.Array, kv_head, cfgs: configs.RpaConfigs) -> jax.Array:
    """[2 * hd, bkv] fp8 K of one head, contracted on dim 0 against Q^T (hi, lo)."""
    kh = _head(k, kv_head)
    return jnp.concatenate([kh, kh], axis=0)


def _vt(v: jax.Array, kv_head, cfgs: configs.RpaConfigs) -> jax.Array:
    """[acc rows, bkv] bf16 V^T of one head with the ones rows that yield l."""
    ones_rows = cfgs.acct_scratch_shape[1] - cfgs.aligned_kv_head_dim
    return jnp.concatenate(
        [
            _head(v, kv_head).astype(jnp.bfloat16),
            jnp.ones((ones_rows, cfgs.bkv_sz), jnp.bfloat16),
        ],
        axis=0,
    )


# Largest key sub-chunk streamed in a single pass for no_max tiles. At
# head_dim=64 and 256 query lanes, 2048 keys eliminate the inner key-chunk
# loop on bkv=2048 tiles and double PV contraction depth while staying inside
# VMEM; wider bkv tiles (e.g. 4096) stage V^T in VMEM and stream sub-chunks.
_NO_MAX_KEY_CHUNK_CAP = 2048

# Key sub-chunk width for interleaved static-head masked tiles. At 256 query
# lanes (bq_c_sz=32, 8 q-heads/kv-head), [256, 256] int32 q_kv_diff occupies
# 256 KiB (64 VREG tiles) vs 1 MiB (256 VREG tiles) at bkv=1024, keeping the
# shared causal/window mask live across both static KV heads without spilling.
_MASKED_INTERLEAVE_KEY_CHUNK = 256

# Maximum causal-prefix sub-chunks specialized on grouped partial-Q masked
# tiles before falling back to the full ``bkv // kc_m`` straight-line body.
# At ``kc_m = 256``, specializing 1-chunk (<= 256 live keys) and 2-chunk
# (<= 512 live keys) cuts 1-chunk masked compute by ~2.5x and 2-chunk by ~1.7x
# on packed batches while keeping Global & SWA IMEM comfortably under 48K.
_MASKED_PREFIX_MAX_CHUNKS = 2

# Toggles used by TPU parity tests to compare optimized paths against baseline.
_ENABLE_INTERLEAVED_MASKED_TILE = True
_ENABLE_PARTIAL_Q_IO = True
_ENABLE_GROUPED_MASKED_PREFIX = True


def _grouped_masked_prefix_dead_bounds(
    base_lo: jax.Array | int,
    sub_tokens: int,
    kc_m: int,
    n_kc: int,
) -> tuple[jax.Array | bool, jax.Array | bool | None]:
    """Return causal dead-suffix predicates for grouped partial-Q masked tiles.

    For sub-chunk ``m`` covering keys ``[m * kc_m, (m + 1) * kc_m)`` and queries
    ``[0, sub_tokens)`` of the current sub-group, every pair ``(q_rel, k_rel)``
    with ``k_rel >= m * kc_m`` is causally masked iff the maximum difference
    ``(sub_tokens - 1) - (m * kc_m) < offset - bq_base``, equivalently
    ``base_lo + m * kc_m >= sub_tokens``. Because ``base_lo + m * kc_m`` increases
    monotonically with ``m``, this bound is exact for arbitrary (including
    non-multiple-of-64) context offsets and remains sufficient when a sliding
    window tightens the mask further.

    Args:
        base_lo: ``offset - bq_base`` in tokens for query 0 and key 0 of the
            current sub-group.
        sub_tokens: Number of query tokens in the sub-group (``count * bq_c_sz``,
            e.g. 64 tokens for ``skip_pad_q_group=64``).
        kc_m: Static key sub-chunk width in tokens (``256`` for ``bkv=1024``).
        n_kc: Total key sub-chunks in the KV tile (``bkv // kc_m``).

    Returns:
        ``(dead_after_1, dead_after_2)`` where:
        - ``dead_after_1`` is ``True`` iff all sub-chunks ``m >= 1`` are causally
          dead (at most sub-chunk 0 can have unmasked keys);
        - ``dead_after_2`` is ``True`` iff all sub-chunks ``m >= 2`` are causally
          dead (only sub-chunks ``0, 1`` can have unmasked keys), or ``None``
          when ``n_kc <= _MASKED_PREFIX_MAX_CHUNKS``.
    """
    dead_after_1 = (base_lo + kc_m) >= sub_tokens
    dead_after_2 = (
        (base_lo + _MASKED_PREFIX_MAX_CHUNKS * kc_m) >= sub_tokens
        if n_kc > _MASKED_PREFIX_MAX_CHUNKS
        else None
    )
    return dead_after_1, dead_after_2


def _masked_subchunk_live(
    lo_base: jax.Array | int,
    sub_tokens: int,
    kc_m: int,
    window: int | None,
) -> jax.Array | bool:
    """Return whether any (query, key) pair in a masked sub-chunk is unmasked.

    Args:
        lo_base: ``offset - bq_base + c0`` for query 0 of the sub-group and key
            ``c0`` of the ``kc_m``-token key sub-chunk (all in tokens).
        sub_tokens: Number of query tokens covered by the sub-group
            (``count * bq_c_sz``).
        kc_m: Number of key tokens in the sub-chunk (divides ``bkv``).
        window: Optional sliding-window size in tokens, or ``None`` for causal
            global attention.

    Returns:
        Boolean scalar predicate that is ``True`` iff at least one pair
        ``(q_rel in [0, sub_tokens), k_rel in [c0, c0 + kc_m))`` satisfies
        ``q_rel - k_rel >= offset - bq_base`` and (when ``window`` is set)
        ``q_rel - k_rel < offset - bq_base + window``.
        Causal extremum: ``q_rel = sub_tokens - 1, k_rel = c0`` ->
        ``lo_base < sub_tokens``. Window extremum: ``q_rel = 0, k_rel = c0 + kc_m - 1`` ->
        ``lo_base + window > -(kc_m - 1)``.
    """
    live = lo_base < sub_tokens
    if window is not None:
        live = jnp.logical_and(live, lo_base + window > -(kc_m - 1))
    return live


def _key_chunk_size(bkv: int, cap: int = _NO_MAX_KEY_CHUNK_CAP) -> int:
    """Largest divisor of ``bkv`` not exceeding ``cap`` (keys per QK/PV sub-chunk).

    Args:
        bkv: Static KV block length in tokens (multiple of page_size).
        cap: Maximum keys per sub-chunk kept live across QK -> exp2 -> PV.

    Returns:
        Positive divisor ``kc`` of ``bkv`` with ``kc <= min(bkv, cap)``.
        For example: 1024 -> 1024, 1536 -> 1536, 2048 -> 2048, 4096 -> 2048.
    """
    if bkv <= cap:
        return bkv
    n_chunks = (bkv + cap - 1) // cap
    while bkv % n_chunks:
        n_chunks += 1
    return bkv // n_chunks


def tile(
    step: jax.Array,
    k: jax.Array,  # [1, KV, aligned_kv_head_dim, bkv] fp8
    v: jax.Array,  # [1, KV, aligned_kv_head_dim, bkv] fp8
    schedule_ref,
    m_ref: jax.Ref,  # [KV, 1, rows] f32, base-2 running max
    acc_ref: jax.Ref,  # [KV, acc_rows, rows] f32: O^T, then l in row aligned_kv_head_dim
    qt_ref: jax.Ref,  # [KV, 2 * aligned_kv_head_dim, rows] fp8: hi, then lo
    *,
    processed_q_len: jax.Array,
    processed_kv_len: jax.Array,
    apply_mask: bool,
    cfgs: configs.RpaConfigs,
    q_rows: jax.Array | None = None,
    vt_ref: jax.Ref | None = None,
    acc_pool: transposed_streams.MxuAccPool | None = None,
):
    """The online-softmax transposed tile (running base-2 max), or with no_max the
    unshifted streaming tile.

    Args:
        step: Dynamic pipeline step index.
        k: Loaded FP8 keys ``[1, Hkv, aligned_kv_head_dim, bkv]``.
        v: Loaded FP8 values ``[1, Hkv, aligned_kv_head_dim, bkv]``.
        schedule_ref: SMEM schedule metadata for the current chunk.
        m_ref: VMEM running base-2 max carry ``[Hkv, 1, bq * G]`` f32.
        acc_ref: VMEM output and row-sum accumulator ``[Hkv, acc_rows, bq * G]`` f32.
        qt_ref: VMEM cached split-FP8 ``Q^T`` ``[Hkv, 2 * aligned_kv_head_dim, bq * G]``.
        processed_q_len: Global token position of query 0 in this tile.
        processed_kv_len: Global token position of key 0 in this tile.
        apply_mask: Whether causal / sliding-window masking is active.
        cfgs: Static RPA kernel configuration.
        q_rows: Optional live query count for ``skip_pad_q`` partial q blocks.
        vt_ref: Optional VMEM scratch ``[acc_rows, bkv]`` bf16 used when
            ``bkv > 1536`` (320 KiB at bkv=2048, 640 KiB at bkv=4096) so ``V^T``
            is materialized once per KV head without overflowing VREGs.
        acc_pool: Optional top-level ``MxuAccPool`` allocated once at the outer
            ``pallas_call`` scope so lowered copies of ``rpa_body`` share the same
            ``pltpu.ACC`` refs without overflowing the 128-entry MXU accumulator space.
    """
    heads = cfgs.aligned_num_q_heads_per_kv_head
    bkv = cfgs.bkv_sz
    lanes = cfgs.bq_c_sz * heads
    offset = processed_kv_len - processed_q_len  # kv index of the first query
    # The scores are bf16: an f32 minimum would round to -inf (exp2 of -inf - -inf).
    mask_value = max(cfgs.model.mask_value, float(jnp.finfo(jnp.bfloat16).min))

    use_mxu = transposed_streams.use_streams_mxu(cfgs)

    if not cfgs.serve.no_max:
        q_kv_diff = None
        if apply_mask and not use_mxu:
            kv_iota = lax.broadcasted_iota(jnp.int32, (bkv, lanes), 0)
            q_iota = lax.broadcasted_iota(jnp.int32, (bkv, lanes), 1) // heads
            q_kv_diff = q_iota - kv_iota
        assert q_rows is None
        _tile_shifted(
            step,
            k,
            v,
            schedule_ref,
            m_ref,
            acc_ref,
            qt_ref,
            q_kv_diff=q_kv_diff,
            offset=offset,
            mask_value=mask_value,
            apply_mask=apply_mask,
            cfgs=cfgs,
        )
        return

    # Unshifted softmax (QK-normed models: |base-2 score| <= ~64, so exp2 cannot
    # overflow bf16 / the f32 sums): stream the tile in key chunks so a chunk's scores
    # and probabilities stay bounded in VMEM/VREGs, and drop the running max, its
    # reduction and the alpha rescale. store_tile() clears acc after each finished
    # q block, so skipped groups keep acc == 0.
    kc = _key_chunk_size(bkv)
    group_tokens = skip_group_tokens(cfgs)
    assert cfgs.bq_sz % group_tokens == 0 and group_tokens % cfgs.bq_c_sz == 0, (
        cfgs.bq_sz,
        group_tokens,
        cfgs.bq_c_sz,
    )
    per_group = group_tokens // cfgs.bq_c_sz
    n_groups = cfgs.bq_sz // group_tokens
    grouped = q_rows is not None and n_groups > 1
    n_qc = cfgs.bq_sz // cfgs.bq_c_sz
    # Roll masked tiles once n_qc * num_kv_heads >= 32 (both bq=1024 global and
    # bq=512 SWA with 2 KV heads) to keep the hot full tile unrolled under 48K IMEM.
    mask_loop_unroll = (
        _MASKED_LOOP_UNROLL
        if apply_mask and n_qc * cfgs.model.num_kv_heads >= 32
        else 0
    )
    use_streams = use_mxu and not apply_mask and not grouped
    if use_mxu and acc_pool is None:
        acc_pool = transposed_streams.MxuAccPool.create(
            bkv=bkv,
            acc_rows=cfgs.acct_scratch_shape[1],
            piece=cfgs.serve.transposed_stream_piece,
        )
    stream_chunks = (
        [
            slice(b * heads, b * heads + lanes)
            for b in range(0, cfgs.bq_sz, cfgs.bq_c_sz)
        ]
        if use_streams
        else None
    )

    # Interleave static KV heads (<= 2 to stay under 48K IMEM) inside one grouped
    # 4-chunk loop and 2-chunk tail when V^T stays out of shared vt_ref (bkv <= 1536).
    if (
        grouped
        and not apply_mask
        and not use_mxu
        and vt_ref is None
        and cfgs.model.num_kv_heads <= 2
        and not cfgs.serve.transposed_kv_loop
    ):
        num_kv_heads = cfgs.model.num_kv_heads
        kqs = [_kq(k, h, cfgs) for h in range(num_kv_heads)]
        vts = [_vt(v, h, cfgs) for h in range(num_kv_heads)]

        def q_chunk_h(h, cs):
            kq = kqs[h]
            vt = vts[h]
            qt = qt_ref[h, :, cs]  # [2 * hd, lanes] fp8
            o_t = None
            for c0 in range(0, bkv, kc):
                s = lax.dot_general(
                    kq[:, c0 : c0 + kc],
                    qt,
                    (((0,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                ).astype(jnp.bfloat16)  # [kc, lanes]
                p = jnp.exp2(s)  # [kc, lanes] bf16
                part = lax.dot_general(
                    vt[:, c0 : c0 + kc],
                    p,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )  # [acc rows, lanes]
                o_t = part if o_t is None else o_t + part
            acc_ref[h, :, cs] = acc_ref[h, :, cs] + o_t

        def run_head_chunks(h, base_lanes, count):
            for j in range(count):
                lane0 = pl.multiple_of(base_lanes + j * lanes, lanes)
                q_chunk_h(h, pl.ds(lane0, lanes))

        live_groups = jnp.clip((q_rows + group_tokens - 1) // group_tokens, 1, n_groups)
        n_chunks = live_groups * per_group
        n4 = n_chunks >> 2
        sub4_lanes = 4 * lanes

        def run_group4_all_heads(i, carry):
            bl = i * sub4_lanes
            for h in range(num_kv_heads):
                run_head_chunks(h, bl, 4)
            return carry

        lax.fori_loop(0, n4, run_group4_all_heads, 0)
        if per_group % 4 != 0:
            base_lanes = n4 * sub4_lanes

            @pl.when((n_chunks & 2) != 0)
            def _():
                for h in range(num_kv_heads):
                    run_head_chunks(h, base_lanes, 2)

            if per_group & 1:
                tail2_off = n_chunks & 2

                @pl.when((n_chunks & 1) != 0)
                def _():
                    for h in range(num_kv_heads):
                        run_head_chunks(h, base_lanes + tail2_off * lanes, 1)

        return

    # Interleave 2 static KV heads on masked tiles (both rolled full-Q and
    # grouped partial-Q) with a compact [kc_m, lanes] diff tensor. Computing
    # each mask once and sharing it immediately across both KV heads eliminates
    # duplicate mask VPU work and cross-head VREG spills. On full-Q tiles
    # (count=4, 128 queries), guarding each kc_m=256 key sub-chunk with
    # pl.when(live) skips all-masked sub-chunks (exact +0 because
    # exp2(bf16(mask_value)) == 0.0) on unaligned SWA and diagonal global tiles;
    # on grouped partial-Q tiles (count=2, 64 queries), keeping the 4 key
    # sub-chunks in one straight-line block avoids per-subchunk branch drain
    # and extra acc_ref VMEM round-trips.
    if (
        _ENABLE_INTERLEAVED_MASKED_TILE
        and apply_mask
        and (grouped or (mask_loop_unroll and n_qc > 1))
        and not use_mxu
        and vt_ref is None
        and bkv % 128 == 0
        and cfgs.model.num_kv_heads == 2
        and not cfgs.serve.transposed_kv_loop
    ):
        num_kv_heads = cfgs.model.num_kv_heads
        kc_m = math.gcd(bkv, _MASKED_INTERLEAVE_KEY_CHUNK)
        assert kc_m % 128 == 0, kc_m
        assert lanes == cfgs.bq_c_sz * heads, (lanes, cfgs.bq_c_sz, heads)
        assert group_tokens == per_group * cfgs.bq_c_sz, (
            group_tokens,
            per_group,
            cfgs.bq_c_sz,
        )
        kv_iota_m = lax.broadcasted_iota(jnp.int32, (kc_m, lanes), 0)
        q_iota_m = lax.broadcasted_iota(jnp.int32, (kc_m, lanes), 1) // heads
        diff_m = q_iota_m - kv_iota_m
        kqs = [_kq(k, h, cfgs) for h in range(num_kv_heads)]
        vts = [_vt(v, h, cfgs) for h in range(num_kv_heads)]
        window = cfgs.model.sliding_window
        skip_dead_subchunks = not grouped

        def run_masked_sub(bq_base, base_lanes, count):
            sub_tokens = count * cfgs.bq_c_sz

            def body_c0(c0, lo_base):
                for j in range(count):
                    lo = lo_base - j * cfgs.bq_c_sz
                    mask = diff_m >= lo
                    if window is not None:
                        mask = jnp.logical_and(mask, diff_m < lo + window)
                    lane0 = pl.multiple_of(base_lanes + j * lanes, lanes)
                    cs = pl.ds(lane0, lanes)
                    for h in range(num_kv_heads):
                        qt = qt_ref[h, :, cs]
                        s = lax.dot_general(
                            kqs[h][:, c0 : c0 + kc_m],
                            qt,
                            (((0,), (0,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        ).astype(jnp.bfloat16)
                        s = jnp.where(mask, s, mask_value)
                        p = jnp.exp2(s)
                        part = lax.dot_general(
                            vts[h][:, c0 : c0 + kc_m],
                            p,
                            (((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                        acc_ref[h, :, cs] = acc_ref[h, :, cs] + part

            if grouped and _ENABLE_GROUPED_MASKED_PREFIX:
                n_kc = bkv // kc_m
                base_lo = offset - bq_base

                def _run_c0s(c0s):
                    for c0 in c0s:
                        body_c0(c0, base_lo + c0)

                def _case_le1():
                    c0_live = _masked_subchunk_live(base_lo, sub_tokens, kc_m, window)
                    pl.when(c0_live)(lambda: _run_c0s((0,)))

                all_c0s = tuple(range(0, bkv, kc_m))
                if n_kc == 1:
                    _case_le1()
                else:
                    dead_after_1, dead_after_2 = _grouped_masked_prefix_dead_bounds(
                        base_lo, sub_tokens, kc_m, n_kc
                    )
                    if dead_after_2 is not None:

                        def _case_ge2():
                            lax.cond(
                                dead_after_2,
                                lambda: _run_c0s((0, kc_m)),
                                lambda: _run_c0s(all_c0s),
                            )

                        lax.cond(dead_after_1, _case_le1, _case_ge2)
                    else:
                        lax.cond(
                            dead_after_1,
                            _case_le1,
                            lambda: _run_c0s(all_c0s),
                        )
                return

            for c0 in range(0, bkv, kc_m):
                lo_base = offset - bq_base + c0
                if skip_dead_subchunks:
                    pl.when(_masked_subchunk_live(lo_base, sub_tokens, kc_m, window))(
                        lambda c0=c0, lo_base=lo_base: body_c0(c0, lo_base)
                    )
                else:
                    body_c0(c0, lo_base)

        if grouped:
            live_groups = jnp.clip(
                (q_rows + group_tokens - 1) // group_tokens, 1, n_groups
            )
            sub = math.gcd(per_group, 2)
            sub_tokens = sub * cfgs.bq_c_sz
            sub_lanes = sub * lanes

            def run_grp(i, carry):
                run_masked_sub(i * sub_tokens, i * sub_lanes, sub)
                return carry

            lax.fori_loop(0, live_groups * (per_group // sub), run_grp, 0)
        else:
            sub = math.gcd(n_qc, mask_loop_unroll)
            sub_tokens = sub * cfgs.bq_c_sz
            sub_lanes = sub * lanes

            def run_full(i, carry):
                run_masked_sub(i * sub_tokens, i * sub_lanes, sub)
                return carry

            lax.fori_loop(0, n_qc // sub, run_full, 0)
        return

    q_kv_diff = None
    if apply_mask and not use_mxu:
        kv_iota = lax.broadcasted_iota(jnp.int32, (bkv, lanes), 0)
        q_iota = lax.broadcasted_iota(jnp.int32, (bkv, lanes), 1) // heads
        q_kv_diff = q_iota - kv_iota

    def head_body(kv_head):
        if use_mxu:
            if vt_ref is not None:
                vt_ref[...] = _vt(v, kv_head, cfgs)
                vt = vt_ref
            else:
                vt = _vt(v, kv_head, cfgs)
            if use_streams:
                transposed_streams.streams_fused_tile(
                    _head(k, kv_head),
                    vt,
                    qt_ref,
                    acc_ref,
                    kv_head,
                    stream_chunks,
                    cfgs=cfgs,
                    acc_pool=acc_pool,
                    vt_is_ref=vt_ref is not None,
                )
            else:
                if grouped:
                    live_groups = jnp.clip(
                        (q_rows + group_tokens - 1) // group_tokens, 1, n_groups
                    )
                    n_chunks = live_groups * per_group
                else:
                    n_chunks = n_qc
                transposed_streams.mxu_tile_loop(
                    _head(k, kv_head),
                    vt,
                    qt_ref,
                    acc_ref,
                    kv_head,
                    n_chunks=n_chunks,
                    cfgs=cfgs,
                    acc_pool=acc_pool,
                    vt_is_ref=vt_ref is not None,
                    apply_mask=apply_mask,
                    offset=offset,
                    mask_value=mask_value,
                )
            return

        kq = _kq(k, kv_head, cfgs)
        if vt_ref is not None:
            vt_ref[...] = _vt(v, kv_head, cfgs)
            vt = vt_ref
        else:
            vt = _vt(v, kv_head, cfgs)

        def q_chunk(bq_start, cs, kq=kq, vt=vt, kv_head=kv_head):
            qt = qt_ref[kv_head, :, cs]  # [2 * hd, lanes] fp8
            o_t = None
            for c0 in range(0, bkv, kc):
                s = lax.dot_general(
                    kq[:, c0 : c0 + kc],
                    qt,
                    (((0,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                ).astype(jnp.bfloat16)  # [kc, lanes]
                if apply_mask:
                    diff = q_kv_diff[c0 : c0 + kc]
                    mask = diff >= offset - bq_start
                    if (window := cfgs.model.sliding_window) is not None:
                        mask = jnp.logical_and(mask, diff < window + offset - bq_start)
                    s = jnp.where(mask, s, mask_value)
                if (
                    cfgs.serve.transposed_valu_exp2_unmasked
                    and not apply_mask
                    and not grouped
                    and kc >= _UNMASKED_EXP2_MIN_KC
                    and kc % _UNMASKED_EXP2_STRIP_ROWS == 0
                ):
                    p_parts = []
                    for r0 in range(0, kc, _UNMASKED_EXP2_STRIP_ROWS):
                        eup_end = r0 + _UNMASKED_EXP2_EUP_ROWS
                        p_parts.append(jnp.exp2(s[r0:eup_end]))
                        p_parts.append(
                            transposed_streams.exp2_valu_quad_bf16(
                                s[eup_end : r0 + _UNMASKED_EXP2_STRIP_ROWS]
                            )
                        )
                    p = jnp.concatenate(p_parts, axis=0)
                else:
                    p = jnp.exp2(s)  # [kc, lanes] bf16
                vt_slice = (
                    vt[:, pl.ds(c0, kc)] if vt_ref is not None else vt[:, c0 : c0 + kc]
                )
                part = lax.dot_general(
                    vt_slice,
                    p,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )  # [acc rows, lanes]
                o_t = part if o_t is None else o_t + part
            acc_ref[kv_head, :, cs] = acc_ref[kv_head, :, cs] + o_t

        if grouped:
            live_groups = jnp.clip(
                (q_rows + group_tokens - 1) // group_tokens, 1, n_groups
            )
            if not apply_mask:
                # 4-chunk main loop + binary tails (2-chunk, optional 1-chunk) keeps
                # 4-chunk MXU/VPU scheduling at q >= 128 when skip_pad_q_group=64.
                n_chunks = live_groups * per_group
                n4 = n_chunks >> 2
                sub4_tokens = 4 * cfgs.bq_c_sz
                sub4_lanes = 4 * lanes

                def run_group4(i, carry, q_chunk=q_chunk):
                    for j in range(4):
                        bq_start = i * sub4_tokens + j * cfgs.bq_c_sz
                        lane0 = pl.multiple_of(i * sub4_lanes + j * lanes, lanes)
                        q_chunk(bq_start, pl.ds(lane0, lanes))
                    return carry

                lax.fori_loop(0, n4, run_group4, 0)
                if per_group % 4 != 0:
                    base_tokens = n4 * sub4_tokens
                    base_lanes = n4 * sub4_lanes

                    @pl.when((n_chunks & 2) != 0)
                    def _(
                        q_chunk=q_chunk,
                        base_tokens=base_tokens,
                        base_lanes=base_lanes,
                    ):
                        for j in range(2):
                            lane0 = pl.multiple_of(base_lanes + j * lanes, lanes)
                            q_chunk(base_tokens + j * cfgs.bq_c_sz, pl.ds(lane0, lanes))

                    if per_group & 1:
                        tail2_off = n_chunks & 2

                        @pl.when((n_chunks & 1) != 0)
                        def _(
                            q_chunk=q_chunk,
                            base_tokens=base_tokens,
                            base_lanes=base_lanes,
                            tail2_off=tail2_off,
                        ):
                            lane0 = pl.multiple_of(
                                base_lanes + tail2_off * lanes, lanes
                            )
                            q_chunk(
                                base_tokens + tail2_off * cfgs.bq_c_sz,
                                pl.ds(lane0, lanes),
                            )
            else:
                sub = math.gcd(per_group, 2)
                sub_tokens = sub * cfgs.bq_c_sz
                sub_lanes = sub * lanes

                def run_group(i, carry, q_chunk=q_chunk, sub=sub):
                    for j in range(sub):
                        bq_start = i * sub_tokens + j * cfgs.bq_c_sz
                        lane0 = pl.multiple_of(i * sub_lanes + j * lanes, lanes)
                        q_chunk(bq_start, pl.ds(lane0, lanes))
                    return carry

                lax.fori_loop(0, live_groups * (per_group // sub), run_group, 0)
        elif mask_loop_unroll and n_qc > 1:

            def body(i, carry, q_chunk=q_chunk):
                cs = pl.ds(pl.multiple_of(i * lanes, lanes), lanes)
                q_chunk(i * cfgs.bq_c_sz, cs)
                return carry

            lax.fori_loop(0, n_qc, body, 0, unroll=min(mask_loop_unroll, n_qc))
        else:
            for bq_start in range(0, cfgs.bq_sz, cfgs.bq_c_sz):
                q_chunk(bq_start, slice(bq_start * heads, bq_start * heads + lanes))

    roll_kv_heads = cfgs.serve.transposed_kv_loop or (
        not apply_mask and not grouped and bkv >= _UNMASKED_KV_LOOP_MIN_BKV
    )
    if roll_kv_heads and (use_mxu or not apply_mask):
        pl.loop(0, cfgs.model.num_kv_heads)(head_body)
    else:
        for kv_head in range(cfgs.model.num_kv_heads):
            head_body(kv_head)


def _tile_shifted(
    step,
    k,
    v,
    schedule_ref,
    m_ref,
    acc_ref,
    qt_ref,
    *,
    q_kv_diff,
    offset,
    mask_value,
    apply_mask,
    cfgs,
):
    """The online-softmax transposed tile (running base-2 max)."""
    heads = cfgs.aligned_num_q_heads_per_kv_head
    lanes = cfgs.bq_c_sz * heads

    def block(kv_head, kq, vt, bq_start, cs):
        """One compute block: queries [bq_start, bq_start + bq_c_sz) of the q block."""
        qt = qt_ref[kv_head, :, cs]  # [2 * hd, lanes] fp8
        s = lax.dot_general(
            kq, qt, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )  # [bkv, lanes]: K^T hi + K^T lo
        s = s.astype(jnp.bfloat16)
        if apply_mask:
            # key index kv_iota + processed_kv_len <= query index
            # q_iota + bq_start + processed_q_len, i.e. q_kv_diff >= offset - bq_start.
            mask = q_kv_diff >= offset - bq_start
            if (window := cfgs.model.sliding_window) is not None:
                mask = jnp.logical_and(mask, q_kv_diff < window + offset - bq_start)
            s = jnp.where(mask, s, mask_value)
        m_prev = m_ref[kv_head, :, cs]  # [1, lanes]
        m_cur = jnp.max(s, axis=0, keepdims=True).astype(jnp.float32)
        m_new = jnp.maximum(m_prev, m_cur)
        alpha = jnp.exp2(m_prev - m_new)
        p = jnp.exp2(s - m_new.astype(jnp.bfloat16))  # [bkv, lanes] bf16
        o_t = lax.dot_general(
            vt, p, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )  # [acc rows, lanes]: O^T rows, then the row sums
        acc_ref[kv_head, :, cs] = alpha * acc_ref[kv_head, :, cs] + o_t
        # A finished q block starts its next one from -inf (alpha == 0 then
        # clears acc and l).
        m_ref[kv_head, :, cs] = jnp.where(
            schedule_ref.is_last_k[step, 0], -jnp.inf, m_new
        )

    for kv_head in range(cfgs.model.num_kv_heads):
        kq = _kq(k, kv_head, cfgs)  # the MXU LHS
        vt = _vt(v, kv_head, cfgs)
        for bq_start in range(0, cfgs.bq_sz, cfgs.bq_c_sz):
            cs = slice(bq_start * heads, bq_start * heads + lanes)
            block(kv_head, kq, vt, bq_start, cs)


def store_tile(
    step: jax.Array,
    schedule_ref,
    acc_ref: jax.Ref,
    o_vref: jax.Ref,
    *,
    cfgs: configs.RpaConfigs,
    tok_ref: list | tuple = (),
    q_rows: jax.Array | None = None,
    partial_q: jax.Array | None = None,
):
    """Normalizes and writes the completed q block on its final k step.

    Emitted once after the full / masked tile dispatch, not per branch, to keep
    IMEM in budget at bq=1024.
    """
    heads = cfgs.aligned_num_q_heads_per_kv_head
    hd = cfgs.aligned_kv_head_dim
    rows = cfgs.bq_sz * heads
    no_max = cfgs.serve.no_max
    is_last_k = schedule_ref.is_last_k[step, 0] == 1

    def normalized(acc, l):
        if no_max and skips_pad_q(cfgs):
            # Skipped groups keep acc == 0 (l == 0): output 0 there, not NaN.
            # Exact for real rows, whose l >= 2^-64 (a query sees its own key).
            l = jnp.maximum(l, 1e-30)
        o_t = acc * pltpu.reciprocal(l, approx=True)
        # no_max drops a unit V scale; the shifted tile keeps it (unchanged lowering).
        if cfgs.serve.scale_v is not None and (cfgs.serve.scale_v != 1 or not no_max):
            o_t = o_t * cfgs.serve.scale_v
        if cfgs.serve.out_head_norm_eps is not None:
            o_t = utils.head_norm(
                o_t.astype(cfgs.serve.dtype_out),
                0,
                cfgs.model.head_dim,
                cfgs.serve.out_head_norm_eps,
            )
        return o_t

    def store_tok():
        """o[0] as the q block's [bq, Hkv * G * hd] rows. Per KV head and TOK_TOKENS-token
        slice: bf16 O^T is transposed into tok_ref ([(token, head), hd], i.e. u32 rows
        (token, head pair) holding heads (2m, 2m + 1)); u32 row (t, r) of slot 0 takes heads
        (4r, 4r + 2) at lanes 0..63 and (4r + 1, 4r + 3) at 64..127 (low, high half)."""
        (xt_ref,) = tok_ref
        assert heads == 8 and hd == 64 and cfgs.aligned_q_head_dim == 128
        assert cfgs.bq_sz % configs.TOK_TOKENS == 0
        o_u32 = o_vref.at[0].bitcast(jnp.uint32).reshape(-1, cfgs.aligned_q_head_dim)
        xt_u32 = xt_ref.bitcast(jnp.uint32)  # [(token, head pair), hd]
        main_tokens = configs.TOK_TOKENS
        lo16, hi16 = jnp.uint32(0xFFFF), jnp.uint32(0xFFFF0000)
        tail_tokens = skip_group_tokens(cfgs) if skips_pad_q(cfgs) else cfgs.bq_sz
        if (
            _ENABLE_PARTIAL_Q_IO
            and no_max
            and skips_pad_q(cfgs)
            and q_rows is not None
            and partial_q is not None
            and cfgs.model.num_kv_heads == 2
            and main_tokens % tail_tokens == 0
            and tail_tokens < main_tokens
            and (main_tokens * 4) % 8 == 0
            and (tail_tokens * 4) % 8 == 0
            and (tail_tokens * heads) % 128 == 0
        ):
            n_main, n_tail = _partial_q_io_blocks(
                q_rows,
                partial_q,
                bq_sz=cfgs.bq_sz,
                main_tokens=main_tokens,
                tail_tokens=tail_tokens,
            )
            main_lanes = main_tokens * heads
            main_u32_rows = main_tokens * 4
            zero_acc_main = jnp.zeros(
                (cfgs.acct_scratch_shape[1], main_lanes), jnp.float32
            )

            def _store_slice(tok_base, n_toks, n_lanes, n_u32_rows, xt, xt_u, zero_acc):
                cols = pl.ds(pl.multiple_of(tok_base * heads, 128), n_lanes)
                o_blk = o_u32.at[pl.ds(pl.multiple_of(tok_base * 4, 8), n_u32_rows)]
                for kv_head in range(cfgs.model.num_kv_heads):
                    o_t = normalized(
                        acc_ref[kv_head, :hd, cols],
                        acc_ref[kv_head, hd : hd + 1, cols],
                    )
                    xt[...] = o_t.astype(cfgs.serve.dtype_out).T
                    for j in range(2):
                        a = xt_u[pl.ds(2 * j, n_toks, 4)]
                        b = xt_u[pl.ds(2 * j + 1, n_toks, 4)]
                        w = jnp.concatenate(
                            [(a & lo16) | (b << 16), (a >> 16) | (b & hi16)], axis=1
                        )
                        o_blk[pl.ds(kv_head * 2 + j, n_toks, 4)] = w
                    acc_ref[kv_head, :, cols] = zero_acc

            def _store_main(i, carry):
                _store_slice(
                    i * main_tokens,
                    main_tokens,
                    main_lanes,
                    main_u32_rows,
                    xt_ref,
                    xt_u32,
                    zero_acc_main,
                )
                return carry

            lax.fori_loop(0, n_main, _store_main, 0, unroll=False)

            base_tok = n_main * main_tokens
            tail_lanes = tail_tokens * heads
            tail_u32_rows = tail_tokens * 4
            zero_acc_tail = jnp.zeros(
                (cfgs.acct_scratch_shape[1], tail_lanes), jnp.float32
            )
            xt_sub = xt_ref.at[: tail_tokens * heads]
            xt_sub_u32 = xt_sub.bitcast(jnp.uint32)

            @pl.when(n_tail > 0)
            def _():
                def _store_tail(i, carry):
                    _store_slice(
                        base_tok + i * tail_tokens,
                        tail_tokens,
                        tail_lanes,
                        tail_u32_rows,
                        xt_sub,
                        xt_sub_u32,
                        zero_acc_tail,
                    )
                    return carry

                lax.fori_loop(0, n_tail, _store_tail, 0, unroll=False)

            return

        nt = main_tokens

        for kv_head in range(cfgs.model.num_kv_heads):
            for t0 in range(0, cfgs.bq_sz, nt):
                cols = pl.ds(t0 * heads, nt * heads)
                o_t = normalized(
                    acc_ref[kv_head, :hd, cols], acc_ref[kv_head, hd : hd + 1, cols]
                )
                xt_ref[...] = o_t.astype(cfgs.serve.dtype_out).T
                for j in range(2):
                    a = xt_u32[pl.ds(2 * j, nt, 4)]  # heads (4j, 4j + 1)
                    b = xt_u32[pl.ds(2 * j + 1, nt, 4)]  # heads (4j + 2, 4j + 3)
                    w = jnp.concatenate(
                        [(a & lo16) | (b << 16), (a >> 16) | (b & hi16)], axis=1
                    )
                    r = kv_head * 2 + j
                    o_u32[pl.ds(t0 * 4 + r, nt, 4)] = w
        if no_max:
            acc_ref[...] = jnp.zeros_like(acc_ref)

    def store():
        outs = []
        for kv_head in range(cfgs.model.num_kv_heads):
            acc = acc_ref[kv_head]  # [acc rows, rows]
            l = acc[hd : hd + 1]
            o_t = normalized(acc[:hd], l)
            pad = cfgs.aligned_q_head_dim - hd
            if pad:
                o_t = jnp.concatenate([o_t, jnp.zeros((pad, rows), o_t.dtype)], axis=0)
            outs.append(
                o_t.T.astype(cfgs.serve.dtype_out)
            )  # [rows, aligned_q_head_dim]
        out = jnp.stack(outs, axis=0)
        o_u32_vref = o_vref.at[0].bitcast(jnp.uint32)
        out_ref = o_u32_vref.reshape(-1, cfgs.aligned_q_head_dim)
        out = pltpu.bitcast(out, out_ref.dtype).reshape(out_ref.shape)
        utils.strided_store(out_ref, 0, out_ref.shape[0], 1, out)
        if no_max:
            # No alpha == 0 restart without a running max: clear for the next block.
            acc_ref[...] = jnp.zeros_like(acc_ref)

    lax.cond(
        is_last_k, store_tok if cfgs.serve.transposed_out_tok else store, lambda: None
    )


TRI_CHUNK = 128  # keys per chunk of tile_tri: K and V^T hold keys along lanes


def tri_offsets(cfgs: configs.RpaConfigs) -> tuple[int, ...]:
    """First query minus first key of the masked tiles tile_tri covers: every multiple of
    gcd(bq, bkv) whose tile is neither full nor empty (contexts aligned to that gcd)."""
    w = cfgs.model.sliding_window
    bq, bkv = cfgs.bq_sz, cfgs.bkv_sz
    g = math.gcd(bq, bkv)
    out = []
    for r in range(-(bq // g) * g, bkv + (w or 0) + g, g):
        empty = r + bq - 1 < 0 or (w is not None and r - (bkv - 1) >= w)
        full = r >= bkv - 1 and (w is None or r + bq - 1 < w)
        if not empty and not full:
            out.append(r)
    assert len(out) <= 4, (bq, bkv, w, out)
    return tuple(out)


def _tri_range(rel: int, q_lo: int, q_hi: int, cfgs: configs.RpaConfigs):
    """Static visible key range [a, b) (TRI_CHUNK aligned) of one compute block (queries
    q_lo..q_hi of the tile) and the starts of its TRI_CHUNK chunks that need the mask."""
    w = cfgs.model.sliding_window
    bkv, c = cfgs.bkv_sz, TRI_CHUNK
    live, masked = [], []
    for a in range(0, bkv, c):
        b = min(bkv, a + c)
        # query - key over the chunk
        d_min, d_max = rel + q_lo - (b - 1), rel + q_hi - a
        if d_max < 0 or (w is not None and d_min >= w):
            continue
        live.append(a)
        if not (d_min >= 0 and (w is None or d_max < w)):
            masked.append(a)
    if not live:
        return None
    return live[0], min(bkv, live[-1] + c), masked


def tile_tri(
    k: jax.Array,  # [1, KV, aligned_kv_head_dim, bkv] fp8
    v: jax.Array,  # [1, KV, aligned_kv_head_dim, bkv] fp8
    acc_ref: jax.Ref,
    qt_ref: jax.Ref,
    *,
    rel: int,
    cfgs: configs.RpaConfigs,
    vt_ref: jax.Ref | None = None,
):
    """The unshifted streaming tile of a masked tile with a static first query minus first
    key (rel): each compute block scores only its visible key range, one QK and one PV
    matmul (chunked at kc when the visible span exceeds _NO_MAX_KEY_CHUNK_CAP), with an
    additive mask on the boundary chunks (shared static patterns)."""
    assert cfgs.serve.no_max
    heads = cfgs.aligned_num_q_heads_per_kv_head
    lanes = cfgs.bq_c_sz * heads
    w = cfgs.model.sliding_window
    c = TRI_CHUNK
    kc = _key_chunk_size(cfgs.bkv_sz)
    biases = {}

    def bias(d0: int) -> jax.Array:
        """0 / -3e4 for key row r, lane l of a chunk whose query - key is d0 + l // heads - r."""
        if d0 not in biases:
            d = (
                lax.broadcasted_iota(jnp.int32, (c, lanes), 1) // heads
                - lax.broadcasted_iota(jnp.int32, (c, lanes), 0)
                + d0
            )
            ok = d >= 0
            if w is not None:
                ok = jnp.logical_and(ok, d < w)
            biases[d0] = jnp.where(ok, 0.0, -3e4).astype(jnp.bfloat16)
        return biases[d0]

    blocks = []
    for bq_start in range(0, cfgs.bq_sz, cfgs.bq_c_sz):
        rng = _tri_range(rel, bq_start, bq_start + cfgs.bq_c_sz - 1, cfgs)
        if rng is not None:
            blocks.append((bq_start, rng))

    def _run_head_blocks(kv_head, kq, vt):
        for bq_start, (a, b, masked) in blocks:
            cs = slice(bq_start * heads, bq_start * heads + lanes)
            qt = qt_ref[kv_head, :, cs]
            if b - a <= _NO_MAX_KEY_CHUNK_CAP:
                spans = ((a, b),)
            else:
                spans = tuple((s0, min(b, s0 + kc)) for s0 in range(a, b, kc))
            o_t = None
            for s0, s1 in spans:
                s = lax.dot_general(
                    kq[:, s0:s1],
                    qt,
                    (((0,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                ).astype(jnp.bfloat16)  # [s1 - s0, lanes]
                sub_masked = [m0 for m0 in masked if s0 <= m0 < s1]
                if sub_masked:
                    pieces, r = [], s0
                    for m0 in sub_masked:
                        if m0 > r:
                            pieces.append(s[r - s0 : m0 - s0])
                        pieces.append(
                            s[m0 - s0 : m0 - s0 + c] + bias(rel + bq_start - m0)
                        )
                        r = m0 + c
                    if r < s1:
                        pieces.append(s[r - s0 :])
                    s = (
                        jnp.concatenate(pieces, axis=0)
                        if len(pieces) > 1
                        else pieces[0]
                    )
                p = jnp.exp2(s)
                vt_slice = (
                    vt[:, pl.ds(s0, s1 - s0)] if vt_ref is not None else vt[:, s0:s1]
                )
                part = lax.dot_general(
                    vt_slice,
                    p,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                o_t = part if o_t is None else o_t + part
            acc_ref[kv_head, :, cs] = acc_ref[kv_head, :, cs] + o_t

    if cfgs.serve.transposed_kv_loop:

        @pl.loop(0, cfgs.model.num_kv_heads)
        def _(kv_head):
            # Bias constants must be traced inside the loop body.
            biases.clear()
            if vt_ref is not None:
                vt_ref[...] = _vt(v, kv_head, cfgs)
                _run_head_blocks(kv_head, _kq(k, kv_head, cfgs), vt_ref)
            else:
                vt = _vt(v, kv_head, cfgs)
                _run_head_blocks(kv_head, _kq(k, kv_head, cfgs), vt)

    elif vt_ref is not None:
        # Stream one KV head at a time through the shared VMEM V^T scratch.
        for kv_head in range(cfgs.model.num_kv_heads):
            vt_ref[...] = _vt(v, kv_head, cfgs)
            _run_head_blocks(kv_head, _kq(k, kv_head, cfgs), vt_ref)
    else:
        # V^T before K: the op order the unrolled kernel was tuned with.
        kvs = [
            (_vt(v, h, cfgs), _kq(k, h, cfgs)) for h in range(cfgs.model.num_kv_heads)
        ]
        for kv_head, (vt, kq) in enumerate(kvs):
            _run_head_blocks(kv_head, kq, vt)
