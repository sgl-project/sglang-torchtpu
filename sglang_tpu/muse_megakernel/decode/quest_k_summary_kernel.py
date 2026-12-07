# SPDX-License-Identifier: Apache-2.0
"""Decode-side Quest ``k_summary`` updater for the Step (c) Full-layer KV flush.

Quest page selection in ``rpa_v3_decode_fast.py`` scores every middle page of a
sequence from a per-page (or per-sub-page, ``n_sub in (1, 4, 8)``) ``k_summary``
row ``[k_max(128) | k_min(128)]`` (``float8_e4m3fn``, indexed by physical page id
and sub-page index ``(pos % page_size) // (page_size // n_sub)``). The prefill
writer seeds those rows; this kernel keeps them exact while decode appends one
token per sequence:

* first token of a sub-page (``pos % sub_toks == 0``): the sub-page row is reset
  to ``[k, k]`` (never merged into a recycled page's stale bounds);
* any later token: ``[max(k_max, k), min(k_min, k)]`` read-modify-write.

``k`` is the FP8 K vector exactly as written to the KV cache (``kv_new`` sublane 0),
so the summary holds stored FP8 values and every update is bit-exact. On BD4
(``head_dim=64``) only lanes ``0..63`` carry K; they are mirrored into ``64..127``
to match the ``[max_64, max_64] | [min_64, min_64]`` row contract.

One ``pallas_call`` updates all Full layers of a flush: per-sequence page lookups run
once on the scalar core, row reads for every layer are in flight together, the merge
is one vectorized pass per layer, and row writes drain at the end.

Layer-major pools pass one root summary ``(layer_num * num_blocks, n_sub, 256)`` with
per-layer page offsets instead of per-layer views (see ``layer_page_offsets``).
"""

from typing import Sequence

import jax
import jax.numpy as jnp

_SUMMARY_COLS = 256
_K_COLS = 128
_VALID_N_SUB = (1, 4, 8)


def _fp8_low_byte_to_f32(word: jax.Array) -> jax.Array:
    """Decode ``float8_e4m3fn`` bit patterns in the low byte of uint32 to exact f32.

    K rows never hold NaN, so only normal and subnormal encodings are handled.
    """
    from jax import lax

    b = word.astype(jnp.int32) & 0xFF
    sign_bit = (b & 0x80) << 24
    exp = (b >> 3) & 0xF
    man = b & 0x7
    normal = lax.bitcast_convert_type(
        sign_bit | ((exp + 120) << 23) | (man << 20), jnp.float32
    )
    subnormal = man.astype(jnp.float32) * jnp.float32(2.0**-9)
    subnormal = jnp.where(sign_bit != 0, -subnormal, subnormal)
    return jnp.where(exp == 0, subnormal, normal)


def merge_quest_summary_rows(
    old_rows: jax.Array, k_rows: jax.Array, fresh: jax.Array
) -> jax.Array:
    """Return updated ``(T, 256)`` summary rows: reset to ``[k, k]`` on ``fresh``, else max/min."""
    k_max = jnp.where(fresh, k_rows, jnp.maximum(old_rows[:, :_K_COLS], k_rows))
    k_min = jnp.where(fresh, k_rows, jnp.minimum(old_rows[:, _K_COLS:], k_rows))
    return jnp.concatenate([k_max, k_min], axis=1)


def update_quest_k_summary_multi_layer_jax(
    kv_new_layers: Sequence[jax.Array],
    k_summaries: Sequence[jax.Array],
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    cu_kv_lens: jax.Array,
    distribution: jax.Array,
    *,
    page_size: int,
    kv_pack_bd4: bool = False,
    interpret: bool | object = False,
    layer_page_offsets: jax.Array | None = None,
) -> tuple[jax.Array, ...]:
    """Apply one decode step of Quest ``k_summary`` updates to every given layer.

    Args:
        kv_new_layers: per-layer new KV rows ``(T, 1, 4, 128)`` FP8. Decode-only
            (``q_len == 1`` per sequence), so token row ``s`` belongs to sequence ``s``.
        k_summaries: per-layer ``(num_pool_pages, n_sub, 256)`` FP8 summaries
            (``n_sub in (1, 4, 8)`` dividing ``page_size``), aliased to the
            outputs and updated in place.
        kv_lens, page_indices, cu_q_lens, cu_kv_lens, distribution: Step (c) metadata
            (``kv_lens`` already counts the new token).
        page_size: tokens per KV page (``phys_page_rows * pack_factor``).
        kv_pack_bd4: K occupies only lanes ``0..63`` (``head_dim=64``).
        interpret: Pallas interpret mode (bool or ``pltpu.InterpretParams``).
        layer_page_offsets: optional ``(L,)`` int32 row offsets; when given,
            ``k_summaries`` is one root shared by all layers and layer ``li``
            updates rows ``page + layer_page_offsets[li]``.

    Returns:
        The updated ``k_summaries``.
    """
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    n_layers = len(kv_new_layers)
    n_sum = 1 if layer_page_offsets is not None else n_layers
    if n_layers == 0 or n_sum != len(k_summaries):
        raise ValueError(
            f"Expected {n_sum} k_summaries for {n_layers} kv_new layers "
            f"(root={layer_page_offsets is not None}), got {len(k_summaries)}"
        )
    if layer_page_offsets is not None and layer_page_offsets.shape != (n_layers,):
        raise ValueError(
            f"layer_page_offsets must be ({n_layers},), got {layer_page_offsets.shape}"
        )
    t_tokens = kv_new_layers[0].shape[0]
    if t_tokens % 8 != 0:
        raise ValueError(f"Expected T % 8 == 0, got T={t_tokens}")
    for kv in kv_new_layers:
        if kv.shape != (t_tokens, 1, 4, 128) or kv.dtype != jnp.float8_e4m3fn:
            raise ValueError(
                f"kv_new must be ({t_tokens}, 1, 4, 128) fp8, got {kv.shape} {kv.dtype}"
            )
    if k_summaries[0].ndim != 3:
        raise ValueError(
            f"k_summary must be 3D (n_pages, n_sub, {_SUMMARY_COLS}) fp8, got "
            f"{k_summaries[0].shape} {k_summaries[0].dtype}"
        )
    n_pages, n_sub, _ = k_summaries[0].shape
    if n_sub not in _VALID_N_SUB or page_size % n_sub != 0:
        raise ValueError(
            f"k_summary n_sub must be in {_VALID_N_SUB} and divide page_size={page_size}, "
            f"got n_sub={n_sub}"
        )
    for ks in k_summaries:
        if ks.shape != (n_pages, n_sub, _SUMMARY_COLS) or ks.dtype != jnp.float8_e4m3fn:
            raise ValueError(
                f"k_summary must be ({n_pages}, {n_sub}, {_SUMMARY_COLS}) fp8, got "
                f"{ks.shape} {ks.dtype}"
            )
    sub_toks = page_size // n_sub

    max_num_seqs = kv_lens.shape[0]
    num_page_indices = page_indices.shape[0]
    n_rows = min(t_tokens, max_num_seqs)
    raw_meta_words = (
        max_num_seqs
        + num_page_indices
        + 2 * (max_num_seqs + 1)
        + distribution.shape[0]
        + (0 if layer_page_offsets is None else n_layers)
    )
    scratch_smem_words = 3 * t_tokens + 2
    pg_pre_gathered = (raw_meta_words + scratch_smem_words) * 4 > 400 * 1024
    if pg_pre_gathered:
        # 256K LC page tables (pps=544) exceed TPU7x's 445 KiB SMEM cliff / 1 MiB limit;
        # pre-gather the 1 active last-page ID per sequence in JAX so SMEM stays <= 15 KiB.
        pos_vec = jnp.maximum(kv_lens.reshape(-1).astype(jnp.int32)[:n_rows], 1) - 1
        ckv_vec = cu_kv_lens.reshape(-1).astype(jnp.int32)[:n_rows]
        pg_base_vec = (ckv_vec + (page_size - 1)) // page_size
        eff_pg = page_indices.reshape(-1)[
            jnp.clip(pg_base_vec + (pos_vec // page_size), 0, num_page_indices - 1)
        ]
        eff_n_pg = n_rows
    else:
        eff_pg = page_indices.reshape(-1)
        eff_n_pg = num_page_indices

    off_pg = max_num_seqs
    off_ckv = off_pg + eff_n_pg + (max_num_seqs + 1)
    off_dist = off_ckv + (max_num_seqs + 1)
    off_lofs = off_dist + distribution.shape[0]
    meta_packed = jnp.concatenate(
        [
            kv_lens.reshape(-1),
            eff_pg,
            cu_q_lens.reshape(-1),
            cu_kv_lens.reshape(-1),
            distribution.reshape(-1),
            *(() if layer_page_offsets is None else (layer_page_offsets.reshape(-1),)),
        ],
        axis=0,
    ).astype(jnp.int32)
    # The merge pass needs each row's kv_len as a vector; rows >= max_num_seqs are idle.
    kv_lens_col = jnp.pad(
        kv_lens.astype(jnp.int32)[:n_rows], (0, t_tokens - n_rows)
    ).reshape(t_tokens, 1)
    interpret_mode = interpret is not False

    def _kernel(meta_ref, kv_lens_col_ref, *refs):
        kv_refs = refs[:n_layers]
        sum_in_refs = refs[n_layers : n_layers + n_sum]
        sum_out_refs = refs[n_layers + n_sum : n_layers + 2 * n_sum]
        row_bufs = refs[n_layers + 2 * n_sum : 2 * n_layers + 2 * n_sum]
        pg_smem, read_rows_smem, wr_rows_smem, cnt_smem, in_sems, out_sems = refs[
            2 * n_layers + 2 * n_sum :
        ]
        n_seqs = jnp.clip(meta_ref[off_dist + 2], 0, n_rows)

        def _row(li, pg):
            """(summary ref index, row) of layer ``li`` for page ``pg``."""
            if layer_page_offsets is None:
                return li, pg
            return 0, jnp.clip(pg + meta_ref[off_lofs + li], 0, n_pages - 1)

        def _gather_body(s, n_read):
            kv_len = meta_ref[s]
            if pg_pre_gathered:
                pg = meta_ref[off_pg + s]
            else:
                pos = kv_len - 1
                seq_pg_base = (meta_ref[off_ckv + s] + (page_size - 1)) // page_size
                pg = meta_ref[
                    off_pg + jnp.clip(seq_pg_base + pos // page_size, 0, eff_n_pg - 1)
                ]
            pg = jnp.clip(pg, 0, n_pages - 1)
            active = kv_len > 0
            pg_smem[s] = jnp.where(active, pg, jnp.int32(-1))

            @pl.when(active)
            def _start_reads():
                read_rows_smem[n_read] = s
                for li in range(n_layers):
                    si, row = _row(li, pg)
                    pltpu.make_async_copy(
                        sum_in_refs[si].at[pl.ds(row, 1)],
                        row_bufs[li].at[pl.ds(s, 1)],
                        in_sems.at[li],
                    ).start()

            return n_read + jnp.where(active, jnp.int32(1), jnp.int32(0))

        cnt_smem[0] = lax.fori_loop(0, n_seqs, _gather_body, jnp.int32(0))
        n_read = cnt_smem[0]

        if n_sub == 1:
            fresh = ((kv_lens_col_ref[...] - 1) % page_size) == 0
            lane = lax.broadcasted_iota(jnp.int32, (t_tokens, _K_COLS), 1)
        else:
            chunk_t = 16 if t_tokens % 16 == 0 else 8
            lane_c = lax.broadcasted_iota(jnp.int32, (chunk_t, _K_COLS), 1)
            sub_iota = lax.broadcasted_iota(jnp.int32, (chunk_t, n_sub, 1), 1)
        for li in range(n_layers):

            @pl.when(n_read == n_seqs)
            def _wait_reads_fast(li=li):
                @pl.when(n_seqs > 0)
                def _w():
                    w = row_bufs[li].at[pl.ds(0, n_seqs)]
                    pltpu.make_async_copy(w, w, in_sems.at[li]).wait()

            @pl.when((n_read > 0) & (n_read < n_seqs))
            def _wait_reads_sparse(li=li):
                @pl.loop(0, n_read)
                def _wait_r(ri):
                    s = read_rows_smem[ri]
                    w = row_bufs[li].at[pl.ds(s, 1)]
                    pltpu.make_async_copy(w, w, in_sems.at[li]).wait()

            if n_sub == 1:
                if interpret_mode:
                    kv_u8 = lax.bitcast_convert_type(
                        kv_refs[li][...].reshape(t_tokens, 4, 128), jnp.uint8
                    )
                    k_word = kv_u8[:, 0, :].astype(jnp.uint32)
                else:
                    k_word = kv_refs[li].bitcast(jnp.uint32).reshape(t_tokens, 128)[...]
                k_rows = _fp8_low_byte_to_f32(k_word)
                if kv_pack_bd4:
                    k_rows = jnp.where(lane < 64, k_rows, pltpu.roll(k_rows, 64, 1))
                old_rows = row_bufs[li][:, 0, :].astype(jnp.float32)
                row_bufs[li][:, 0, :] = merge_quest_summary_rows(
                    old_rows, k_rows, fresh
                ).astype(jnp.float8_e4m3fn)
            else:

                @pl.loop(0, t_tokens // chunk_t)
                def _merge_sub_chunk(ci, li=li):
                    t0 = ci * chunk_t
                    pos_c = kv_lens_col_ref[pl.ds(t0, chunk_t), :] - 1
                    fresh_b = ((pos_c % sub_toks) == 0)[:, :, None]
                    match_b = ((pos_c % page_size) // sub_toks)[:, :, None] == sub_iota
                    if interpret_mode:
                        kv_u8 = lax.bitcast_convert_type(
                            kv_refs[li][pl.ds(t0, chunk_t), ...].reshape(chunk_t, 4, 128),
                            jnp.uint8,
                        )
                        k_word = kv_u8[:, 0, :].astype(jnp.uint32)
                    else:
                        k_word = kv_refs[li].bitcast(jnp.uint32).reshape(t_tokens, 128)[
                            pl.ds(t0, chunk_t), :
                        ]
                    k_c = _fp8_low_byte_to_f32(k_word)
                    if kv_pack_bd4:
                        k_c = jnp.where(lane_c < 64, k_c, pltpu.roll(k_c, 64, 1))
                    k_b = k_c[:, None, :]
                    old_fp8 = row_bufs[li][pl.ds(t0, chunk_t), :, :]
                    old_f32 = old_fp8.astype(jnp.float32)
                    k_max = jnp.where(fresh_b, k_b, jnp.maximum(old_f32[:, :, :_K_COLS], k_b))
                    k_min = jnp.where(fresh_b, k_b, jnp.minimum(old_f32[:, :, _K_COLS:], k_b))
                    upd_fp8 = jnp.concatenate([k_max, k_min], axis=2).astype(jnp.float8_e4m3fn)
                    row_bufs[li][pl.ds(t0, chunk_t), :, :] = jnp.where(match_b, upd_fp8, old_fp8)

        def _scatter_body(s, n_wr):
            pg = pg_smem[s]
            active = pg >= 0

            @pl.when(active)
            def _start_writes():
                wr_rows_smem[n_wr] = s
                for li in range(n_layers):
                    si, row = _row(li, pg)
                    pltpu.make_async_copy(
                        row_bufs[li].at[pl.ds(s, 1)],
                        sum_out_refs[si].at[pl.ds(row, 1)],
                        out_sems.at[li],
                    ).start()

            return n_wr + jnp.where(active, jnp.int32(1), jnp.int32(0))

        cnt_smem[1] = lax.fori_loop(0, n_seqs, _scatter_body, jnp.int32(0))
        n_wr = cnt_smem[1]

        @pl.when(n_wr == n_seqs)
        def _wait_writes_fast():
            @pl.when(n_seqs > 0)
            def _w():
                for li in range(n_layers):
                    w = row_bufs[li].at[pl.ds(0, n_seqs)]
                    pltpu.make_async_copy(w, w, out_sems.at[li]).wait()

        @pl.when((n_wr > 0) & (n_wr < n_seqs))
        def _wait_writes_sparse():
            for li in range(n_layers):

                @pl.loop(0, n_wr)
                def _wait_w(wi):
                    s = wr_rows_smem[wi]
                    w = row_bufs[li].at[pl.ds(s, 1)]
                    pltpu.make_async_copy(w, w, out_sems.at[li]).wait()

    def _vmem_full(shape):
        return pl.BlockSpec(shape, lambda *_: (0,) * len(shape), memory_space=pltpu.VMEM)

    in_specs = (
        [_vmem_full((t_tokens, 1))]
        + [_vmem_full((t_tokens, 1, 4, 128)) for _ in range(n_layers)]
        + [pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(n_sum)]
    )
    scratch_shapes = [
        pltpu.VMEM((t_tokens, n_sub, _SUMMARY_COLS), jnp.float8_e4m3fn)
        for _ in range(n_layers)
    ] + [
        pltpu.SMEM((t_tokens,), jnp.int32),
        pltpu.SMEM((t_tokens,), jnp.int32),
        pltpu.SMEM((t_tokens,), jnp.int32),
        pltpu.SMEM((2,), jnp.int32),
        pltpu.SemaphoreType.DMA((n_layers,)),
        pltpu.SemaphoreType.DMA((n_layers,)),
    ]
    # Operand order: meta (scalar prefetch), kv_lens_col, kv_new[L], k_summary[L].
    outs = pl.pallas_call(
        _kernel,
        out_shape=tuple(jax.ShapeDtypeStruct(ks.shape, ks.dtype) for ks in k_summaries),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=in_specs,
            out_specs=tuple(pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(n_sum)),
            scratch_shapes=scratch_shapes,
        ),
        input_output_aliases={2 + n_layers + si: si for si in range(n_sum)},
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        interpret=interpret,
        name=(
            f"StepC_quest_k_summary_l{n_layers}"
            f"{'_root' if layer_page_offsets is not None else ''}"
            f"{f'_sub{n_sub}' if n_sub > 1 else ''}"
            f"{'_bd4' if kv_pack_bd4 else ''}"
        ),
    )(meta_packed, kv_lens_col, *kv_new_layers, *k_summaries)
    return tuple(outs)
