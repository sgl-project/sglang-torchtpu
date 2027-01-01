# SPDX-License-Identifier: Apache-2.0
"""Fused TP8 hierarchical all-reduce + mHC site kernel (post and post_pre).

Combines the TPU v7x 2x2x1 TP8 hierarchical all-reduce (on-die D2D + 4-chip
ICI one-shot for payloads <= 96 KiB, or 3-stage D2D + dual-link 1-hop 2D torus
butterfly for payloads > 96 KiB up to 1024 KiB, single-f32 accumulation) with
the immediately following mHC residual remix (hc_post) and optional next-stage
gate projection / Sinkhorn-20 / stream collapse / RMSNorm (hc_pre).

Eliminates the HBM round-trip of the reduced bf16[T, d] activation and the
second Pallas kernel launch at every Attn->FFN and FFN->next sublayer boundary,
and for T <= 32 overlaps the x-independent stream mix
``comb_mix[j] = sum_i comb[i, j] * res[i]`` behind the Stage 2 / 2b ICI flight.
Only 16 <= T <= 32 tokens (``MHC_AR_TP8_MIN_ROWS`` .. ``MHC_AR_TP8_MAX_ROWS``,
butterfly-only at d=4096) take the fused kernel; smaller (T <= 12 oneshot) and
larger (T > 32) payloads keep the unfused twoshot_all_reduce + mhc_site path.
"""

import functools

from sglang_tpu.kernels.twoshot_all_reduce import TWOSHOT_ALL_REDUCE_MAX_BYTES

try:
    from sglang_tpu.kernels.twoshot_all_reduce import (
        DEFAULT_TP8_ICI_PEER_OFFSETS,
        HIER_ONESHOT_PREFERRED_MAX_BYTES,
    )
except ImportError:
    DEFAULT_TP8_ICI_PEER_OFFSETS = (2, 6)
    HIER_ONESHOT_PREFERRED_MAX_BYTES = 96 * 1024

# Dedicated barrier semaphore namespace, isolated from twoshot_all_reduce (7),
# oneshot_all_gather (5), oneshot_all_to_all (3), and moe_tp_decode (0).
MHC_ALL_REDUCE_COLLECTIVE_ID = 8

# Largest token count for which we precompute comb_mix [T, hc*d] f32 during the
# ICI flight (<= 2 MiB at T=32, hc=4, d=4096).
_OVERLAP_COMB_MAX_ROWS = 32

# Token count range routed to the fused kernel:
# - The fused butterfly path beats unfused twoshot_all_reduce + mhc_site on
#   16 <= T <= 32 (128..256 KiB at d=4096, e.g. bs=4..8 verify at nextn=3,
#   where comb_mix overlaps Stage 2b ICI flight), while T <= 12 oneshot is
#   neutral and adds scoped-VMEM pressure.
# - T >= 48 regresses in the 16-row stripped epilogue.
MHC_AR_TP8_MIN_ROWS = 16
MHC_AR_TP8_MAX_ROWS = _OVERLAP_COMB_MAX_ROWS

# Right-sized scoped VMEM budgets matching sglang_tpu/kernels/mhc.py tiers so
# peak scoped VMEM stays tight for XLA MSA async weight prefetches.
_VMEM_TIERS = (
    (16, 12 << 20),
    (32, 16 << 20),
    (48, 20 << 20),
    (64, 24 << 20),
    (96, 36 << 20),
    (128, 48 << 20),
)
_VMEM_HEADROOM_BYTES = 4 << 20
_VMEM_MAX_BYTES = 60 << 20


def can_use_mhc_ar_tp8(rows: int, d: int, itemsize: int, hc: int) -> bool:
    """Whether (rows, d) bf16 with hc streams fits the TP8 fused kernel."""
    return (
        hc == 4
        and itemsize == 2
        and d > 0
        and d <= 4096
        and d % 512 == 0
        and MHC_AR_TP8_MIN_ROWS <= rows <= MHC_AR_TP8_MAX_ROWS
        and 0 < rows * d * itemsize <= TWOSHOT_ALL_REDUCE_MAX_BYTES
    )


def _pad(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def _vmem_2d(rows: int, cols: int, itemsize: int) -> int:
    row_align = 16 if itemsize == 2 else 8
    return _pad(rows, row_align) * _pad(cols, 128) * itemsize


def _mhc_ar_vmem_limit(
    rows: int,
    d: int,
    hc: int,
    *,
    has_pre: bool,
    has_norm: bool,
    fn_itemsize: int,
    use_oneshot: bool,
    dense_pack: bool,
    overlap_comb: bool,
) -> int:
    """Compute a tight scoped VMEM limit covering IO, AR scratch, and temps."""
    base = next(
        (limit for max_r, limit in _VMEM_TIERS if rows <= max_r),
        _VMEM_TIERS[-1][1],
    )
    width = hc * d
    half = d // 2
    quarter = d // 4
    mix = (2 + hc) * hc

    # Input + output refs (all BlockSpec(memory_space=VMEM)).
    io_vmem = (
        _vmem_2d(rows, d, 2)  # x_ref
        + _vmem_2d(rows, width, 2)  # res_ref
        + _vmem_2d(rows, hc, 4)  # post_in_ref
        + _vmem_2d(rows, hc * hc, 4)  # comb_in_ref
        + _vmem_2d(rows, width, 2)  # new_res_ref
    )
    if has_pre:
        io_vmem += (
            _vmem_2d(mix, width, fn_itemsize)  # fn_ref
            + _vmem_2d(1, 128, 4)  # vec_ref
            + _vmem_2d(rows, d, 2)  # layer_ref
            + _vmem_2d(rows, hc, 4)  # post_out_ref
            + _vmem_2d(rows, hc * hc, 4)  # comb_out_ref
        )
        if has_norm:
            io_vmem += _vmem_2d(1, d, 4)  # norm_ref

    # AR scratch + x_full_ref.
    scratch_vmem = _vmem_2d(rows, d, 2)  # x_full_ref
    if use_oneshot:
        if dense_pack:
            pack_rows = (rows * half) // 128
            scratch_vmem += 4 * _vmem_2d(pack_rows, 128, 2)
            scratch_vmem += 5 * _vmem_2d(pack_rows, 128, 4)
        else:
            scratch_vmem += 2 * _vmem_2d(rows, half, 2)
            scratch_vmem += 5 * _vmem_2d(rows, half, 4)
    else:
        if dense_pack:
            h_pack_rows = (rows * half) // 128
            q_pack_rows = h_pack_rows // 2
            scratch_vmem += 4 * _vmem_2d(h_pack_rows, 128, 2)
            scratch_vmem += 8 * _vmem_2d(q_pack_rows, 128, 4)
        else:
            scratch_vmem += 2 * _vmem_2d(rows, half, 2)
            scratch_vmem += 8 * _vmem_2d(rows, quarter, 4)

    if overlap_comb:
        scratch_vmem += _vmem_2d(rows, width, 4)  # comb_mix_ref

    declared = io_vmem + scratch_vmem
    return min(_VMEM_MAX_BYTES, max(base, declared + _VMEM_HEADROOM_BYTES))


def _compute_comb_mix(res_ref, comb_in_ref, comb_mix_ref, *, hc: int, d: int) -> None:
    """Precompute comb_mix[j] = sum_i comb[i, j] * res[i] in f32 during ICI flight."""
    import jax.numpy as jnp

    comb = comb_in_ref[...]
    old = [res_ref[:, i * d : (i + 1) * d].astype(jnp.float32) for i in range(hc)]
    for j in range(hc):
        acc = comb[:, j : j + 1] * old[0]
        for i in range(1, hc):
            acc = acc + comb[:, i * hc + j : i * hc + j + 1] * old[i]
        comb_mix_ref[:, j * d : (j + 1) * d] = acc


def _project_stream(rounded, w, *, fn_is_bf16: bool):
    import jax
    import jax.numpy as jnp

    dims = (((1,), (1,)), ((), ()))
    if fn_is_bf16:
        return [
            jax.lax.dot_general(rounded, w, dims, preferred_element_type=jnp.float32)
        ]
    hi = w.astype(jnp.bfloat16)
    lo = (w - hi.astype(jnp.float32)).astype(jnp.bfloat16)
    return [
        jax.lax.dot_general(rounded, hi, dims, preferred_element_type=jnp.float32),
        jax.lax.dot_general(rounded, lo, dims, preferred_element_type=jnp.float32),
    ]


def _finish_pre(
    sq_terms,
    proj_terms,
    new_res_ref,
    vec_ref,
    norm_ref,
    layer_ref,
    post_out_ref,
    comb_out_ref,
    *,
    row_slice,
    hc: int,
    d: int,
    iters: int,
    rms_eps: float,
    hc_eps: float,
    norm_eps: float,
) -> None:
    """Gate projection completion, Sinkhorn-20, stream collapse, and optional RMSNorm.

    Math and accumulation order match sglang_tpu/kernels/mhc.py::_gates_and_collapse.
    """
    import jax
    import jax.numpy as jnp

    mix = (2 + hc) * hc
    sq = functools.reduce(jnp.add, sq_terms)
    rms = jax.lax.rsqrt(sq / (hc * d) + rms_eps)
    mixes = functools.reduce(jnp.add, proj_terms) * rms

    vec = vec_ref[...]
    base = vec[:, :mix]
    s0, s1, s2 = (
        vec[:, mix : mix + 1],
        vec[:, mix + 1 : mix + 2],
        vec[:, mix + 2 : mix + 3],
    )

    pre = jax.nn.sigmoid(mixes[:, :hc] * s0 + base[:, :hc]) + hc_eps
    post_out_ref[row_slice, :] = 2.0 * jax.nn.sigmoid(
        mixes[:, hc : 2 * hc] * s1 + base[:, hc : 2 * hc]
    )

    # Tokens on lanes: row and column sums are elementwise adds of hc rows.
    logits = (mixes[:, 2 * hc :] * s2 + base[:, 2 * hc :]).T
    c = [[logits[i * hc + j : i * hc + j + 1] for j in range(hc)] for i in range(hc)]

    def row_sum(r):
        return functools.reduce(jnp.add, r)

    for i in range(hc):
        top = functools.reduce(jnp.maximum, c[i])
        e = [jnp.exp(v - top) for v in c[i]]
        total = row_sum(e)
        c[i] = [v / total + hc_eps for v in e]

    def col_norm(c):
        cols = [row_sum([c[i][j] for i in range(hc)]) + hc_eps for j in range(hc)]
        return [[c[i][j] / cols[j] for j in range(hc)] for i in range(hc)]

    c = col_norm(c)
    for _ in range(iters - 1):
        c = [[v / (row_sum(c[i]) + hc_eps) for v in c[i]] for i in range(hc)]
        c = col_norm(c)
    comb_out_ref[row_slice, :] = jnp.concatenate([v for r in c for v in r], axis=0).T

    # Stream collapse from VMEM-resident new_res_ref (avoids spilling 4 f32
    # streams across the 20-iter Sinkhorn loop while matching rounded.astype(f32)).
    layer_acc = pre[:, 0:1] * new_res_ref[row_slice, 0:d].astype(jnp.float32)
    for i in range(1, hc):
        layer_acc = (
            layer_acc
            + pre[:, i : i + 1]
            * new_res_ref[row_slice, i * d : (i + 1) * d].astype(jnp.float32)
        )
    layer = layer_acc.astype(layer_ref.dtype)
    if norm_ref is not None:
        x = layer.astype(jnp.float32)
        x = x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + norm_eps)
        layer = (x * norm_ref[...]).astype(layer_ref.dtype)
    layer_ref[row_slice, :] = layer


def _mhc_epilogue(
    x_full_ref,
    res_ref,
    post_in_ref,
    comb_in_ref,
    comb_mix_ref,
    fn_ref,
    vec_ref,
    norm_ref,
    new_res_ref,
    layer_ref,
    post_out_ref,
    comb_out_ref,
    *,
    rows: int,
    hc: int,
    d: int,
    has_pre: bool,
    overlap_comb: bool,
    iters: int,
    rms_eps: float,
    hc_eps: float,
    norm_eps: float,
) -> None:
    """Run mHC post remix (and optional pre gates/collapse/norm) on VMEM x_full_ref."""
    import jax.numpy as jnp
    from jax.experimental import pallas as pl

    if overlap_comb:
        x = x_full_ref[...].astype(jnp.float32)
        post = post_in_ref[...]
        if has_pre:
            sq_terms = []
            proj_terms = []
            fn_is_bf16 = fn_ref.dtype == jnp.bfloat16
            for j in range(hc):
                acc = post[:, j : j + 1] * x + comb_mix_ref[:, j * d : (j + 1) * d]
                rounded = acc.astype(new_res_ref.dtype)
                new_res_ref[:, j * d : (j + 1) * d] = rounded
                s_f32 = rounded.astype(jnp.float32)
                sq_terms.append(jnp.sum(s_f32 * s_f32, axis=-1, keepdims=True))
                proj_terms.extend(
                    _project_stream(
                        rounded, fn_ref[:, j * d : (j + 1) * d], fn_is_bf16=fn_is_bf16
                    )
                )
            _finish_pre(
                sq_terms,
                proj_terms,
                new_res_ref,
                vec_ref,
                norm_ref,
                layer_ref,
                post_out_ref,
                comb_out_ref,
                row_slice=slice(None),
                hc=hc,
                d=d,
                iters=iters,
                rms_eps=rms_eps,
                hc_eps=hc_eps,
                norm_eps=norm_eps,
            )
        else:
            for j in range(hc):
                acc = post[:, j : j + 1] * x + comb_mix_ref[:, j * d : (j + 1) * d]
                new_res_ref[:, j * d : (j + 1) * d] = acc.astype(new_res_ref.dtype)
        return

    # For rows > 32, strip into 16-row (bf16/f32 tile-aligned) chunks whenever
    # rows % 16 == 0 (48, 64, 80, 96, 112, 128) so f32 stream temporaries stay
    # <= 1.5 MiB instead of scaling with rows.
    mhc_row_slices = (
        tuple(pl.ds(r0, 16) for r0 in range(0, rows, 16))
        if rows % 16 == 0
        else (slice(None),)
    )
    fn_is_bf16 = has_pre and fn_ref.dtype == jnp.bfloat16
    for r in mhc_row_slices:
        x = x_full_ref[r, :].astype(jnp.float32)
        post = post_in_ref[r, :]
        comb = comb_in_ref[r, :]
        old = [res_ref[r, i * d : (i + 1) * d].astype(jnp.float32) for i in range(hc)]
        if has_pre:
            sq_terms = []
            proj_terms = []
            for j in range(hc):
                acc = post[:, j : j + 1] * x
                for i in range(hc):
                    acc = acc + comb[:, i * hc + j : i * hc + j + 1] * old[i]
                rounded = acc.astype(new_res_ref.dtype)
                new_res_ref[r, j * d : (j + 1) * d] = rounded
                s_f32 = rounded.astype(jnp.float32)
                sq_terms.append(jnp.sum(s_f32 * s_f32, axis=-1, keepdims=True))
                proj_terms.extend(
                    _project_stream(
                        rounded, fn_ref[:, j * d : (j + 1) * d], fn_is_bf16=fn_is_bf16
                    )
                )
            _finish_pre(
                sq_terms,
                proj_terms,
                new_res_ref,
                vec_ref,
                norm_ref,
                layer_ref,
                post_out_ref,
                comb_out_ref,
                row_slice=r,
                hc=hc,
                d=d,
                iters=iters,
                rms_eps=rms_eps,
                hc_eps=hc_eps,
                norm_eps=norm_eps,
            )
        else:
            for j in range(hc):
                acc = post[:, j : j + 1] * x
                for i in range(hc):
                    acc = acc + comb[:, i * hc + j : i * hc + j + 1] * old[i]
                new_res_ref[r, j * d : (j + 1) * d] = acc.astype(new_res_ref.dtype)


def _unpack_io_refs(refs_list, *, has_pre: bool, has_norm: bool):
    x_ref, res_ref, post_in_ref, comb_in_ref = refs_list[:4]
    del refs_list[:4]
    fn_ref = vec_ref = norm_ref = None
    if has_pre:
        fn_ref, vec_ref = refs_list[:2]
        del refs_list[:2]
        if has_norm:
            norm_ref = refs_list.pop(0)
    new_res_ref = refs_list.pop(0)
    layer_ref = post_out_ref = comb_out_ref = None
    if has_pre:
        layer_ref, post_out_ref, comb_out_ref = refs_list[:3]
        del refs_list[:3]
    return (
        x_ref,
        res_ref,
        post_in_ref,
        comb_in_ref,
        fn_ref,
        vec_ref,
        norm_ref,
        new_res_ref,
        layer_ref,
        post_out_ref,
        comb_out_ref,
    )


def _mhc_ar_oneshot_kernel(
    *refs,
    rows: int,
    d: int,
    half: int,
    pack_rows: int,
    hc: int,
    has_pre: bool,
    has_norm: bool,
    overlap_comb: bool,
    iters: int,
    rms_eps: float,
    hc_eps: float,
    norm_eps: float,
) -> None:
    """TP8 split-barrier 4-chip ICI one-shot AR (<= 96 KiB) + mHC epilogue."""
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    refs_list = list(refs)
    (
        x_ref,
        res_ref,
        post_in_ref,
        comb_in_ref,
        fn_ref,
        vec_ref,
        norm_ref,
        new_res_ref,
        layer_ref,
        post_out_ref,
        comb_out_ref,
    ) = _unpack_io_refs(refs_list, has_pre=has_pre, has_norm=has_norm)

    (
        d2d_s1_recv_ref,
        chip_ref,
        gather_ref,
        d2d_s3_send_ref,
        x_full_ref,
        d2d_s1_send_sem,
        d2d_s1_recv_sem,
        ici_send_sem,
        ici_recv_sem,
        d2d_s3_send_sem,
        d2d_s3_recv_sem,
    ) = refs_list[:11]
    del refs_list[:11]

    dense_pack = pack_rows > 0
    d2d_s1_send_ref = d2d_s3_recv_ref = None
    if dense_pack:
        d2d_s1_send_ref, d2d_s3_recv_ref = refs_list[:2]
        del refs_list[:2]
    comb_mix_ref = refs_list.pop(0) if overlap_comb else None
    assert not refs_list, f"unexpected leftover refs: {len(refs_list)}"

    me = lax.axis_index("model").astype(jnp.int32)
    chip = me // 2
    half_bit = me & 1
    peer_bit = 1 - half_bit
    partner = me ^ 1
    mesh_id = pl.DeviceIdType.MESH

    # Weighted 4-peer split entry barrier (identical to twoshot_all_reduce.py):
    # partner signals 4, remote same-bit peers signal 1 each (1+1+1 < 4).
    barrier = pltpu.get_barrier_semaphore()
    pl.semaphore_signal(barrier, 4, device_id=(partner,), device_id_type=mesh_id)
    for off in (2, 4, 6):
        pl.semaphore_signal(barrier, 1, device_id=(me ^ off,), device_id_type=mesh_id)

    own_cols = pl.ds(pl.multiple_of(half_bit * half, 128), half)
    peer_cols = pl.ds(pl.multiple_of(peer_bit * half, 128), half)

    if dense_pack:
        d2d_s1_send_ref[...] = x_ref[:, peer_cols].reshape(pack_rows, 128)
        own_f32 = x_ref[:, own_cols].reshape(pack_rows, 128).astype(jnp.float32)
    else:
        own_f32 = x_ref[:, own_cols].astype(jnp.float32)

    pl.semaphore_wait(barrier, 4)

    # Stage 1: on-die D2D column-half reduce-scatter with partner = me ^ 1.
    d2d_s1 = pltpu.make_async_remote_copy(
        d2d_s1_send_ref if dense_pack else x_ref.at[:, peer_cols],
        d2d_s1_recv_ref,
        d2d_s1_send_sem,
        d2d_s1_recv_sem,
        device_id=(partner,),
        device_id_type=mesh_id,
    )
    d2d_s1.start()
    d2d_s1.wait_recv()
    chip_ref[...] = own_f32 + d2d_s1_recv_ref[...].astype(jnp.float32)

    pl.semaphore_wait(barrier, 3)

    # Stage 2: 4-chip ICI one-shot in f32; overlap comb_mix on idle VPU while
    # remote ICI DMAs (including 2-hop diagonal) are in flight.
    ici_copies = []
    for off in (2, 4, 6):
        c = pltpu.make_async_remote_copy(
            chip_ref,
            gather_ref.at[chip],
            ici_send_sem,
            ici_recv_sem,
            device_id=(me ^ off,),
            device_id_type=mesh_id,
        )
        c.start()
        ici_copies.append(c)
    gather_ref[chip] = chip_ref[...]
    if overlap_comb:
        _compute_comb_mix(res_ref, comb_in_ref, comb_mix_ref, hc=hc, d=d)
    for c in ici_copies:
        c.wait_recv()
    total = (gather_ref[0] + gather_ref[1]) + (gather_ref[2] + gather_ref[3])

    # Stage 3: on-die D2D half-swap directly into VMEM scratch x_full_ref.
    reduced = total.astype(x_ref.dtype)
    d2d_s3_send_ref[...] = reduced
    d2d_s3 = pltpu.make_async_remote_copy(
        d2d_s3_send_ref,
        d2d_s3_recv_ref if dense_pack else x_full_ref.at[:, own_cols],
        d2d_s3_send_sem,
        d2d_s3_recv_sem,
        device_id=(partner,),
        device_id_type=mesh_id,
    )
    d2d_s3.start()
    if dense_pack:
        x_full_ref[:, own_cols] = reduced.reshape(rows, half)
    else:
        x_full_ref[:, own_cols] = reduced
    d2d_s3.wait_recv()
    if dense_pack:
        x_full_ref[:, peer_cols] = d2d_s3_recv_ref[...].reshape(rows, half)

    _mhc_epilogue(
        x_full_ref,
        res_ref,
        post_in_ref,
        comb_in_ref,
        comb_mix_ref,
        fn_ref,
        vec_ref,
        norm_ref,
        new_res_ref,
        layer_ref,
        post_out_ref,
        comb_out_ref,
        rows=rows,
        hc=hc,
        d=d,
        has_pre=has_pre,
        overlap_comb=overlap_comb,
        iters=iters,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        norm_eps=norm_eps,
    )

    # Drain all outgoing send semaphores before exit (overlapped with epilogue).
    d2d_s1.wait_send()
    for c in ici_copies:
        c.wait_send()
    d2d_s3.wait_send()


def _mhc_ar_butterfly_kernel(
    *refs,
    rows: int,
    d: int,
    half: int,
    quarter: int,
    h_pack_rows: int,
    q_pack_rows: int,
    off_x: int,
    off_y: int,
    hc: int,
    has_pre: bool,
    has_norm: bool,
    overlap_comb: bool,
    iters: int,
    rms_eps: float,
    hc_eps: float,
    norm_eps: float,
) -> None:
    """TP8 split-barrier 2D torus butterfly AR (> 96..1024 KiB) + mHC epilogue."""
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    refs_list = list(refs)
    (
        x_ref,
        res_ref,
        post_in_ref,
        comb_in_ref,
        fn_ref,
        vec_ref,
        norm_ref,
        new_res_ref,
        layer_ref,
        post_out_ref,
        comb_out_ref,
    ) = _unpack_io_refs(refs_list, has_pre=has_pre, has_norm=has_norm)

    (
        d2d_s1_recv_ref,
        q0_send_ref,
        q1_send_ref,
        q0_s2a_recv_ref,
        q1_s2a_recv_ref,
        q0_x_ref,
        q1_y_ref,
        q0_s2b_recv_ref,
        q1_s2b_recv_ref,
        d2d_s3_send_ref,
        x_full_ref,
        d2d_s1_send_sem,
        d2d_s1_recv_sem,
        s2a_q0_send_sem,
        s2a_q0_recv_sem,
        s2a_q1_send_sem,
        s2a_q1_recv_sem,
        s2b_q0_send_sem,
        s2b_q0_recv_sem,
        s2b_q1_send_sem,
        s2b_q1_recv_sem,
        d2d_s3_send_sem,
        d2d_s3_recv_sem,
    ) = refs_list[:23]
    del refs_list[:23]

    dense_pack = h_pack_rows > 0
    d2d_s1_send_ref = d2d_s3_recv_ref = None
    if dense_pack:
        d2d_s1_send_ref, d2d_s3_recv_ref = refs_list[:2]
        del refs_list[:2]
    comb_mix_ref = refs_list.pop(0) if overlap_comb else None
    assert not refs_list, f"unexpected leftover refs: {len(refs_list)}"

    strip_large = (not dense_pack) and (rows > 64 or rows * half > 128 * 1024)

    me = lax.axis_index("model").astype(jnp.int32)
    half_bit = me & 1
    peer_bit = 1 - half_bit
    partner = me ^ 1
    x_peer = me ^ off_x
    y_peer = me ^ off_y
    mesh_id = pl.DeviceIdType.MESH

    # Weighted 3-peer 1-hop-only split entry barrier (identical to twoshot_all_reduce.py).
    barrier = pltpu.get_barrier_semaphore()
    pl.semaphore_signal(barrier, 3, device_id=(partner,), device_id_type=mesh_id)
    pl.semaphore_signal(barrier, 1, device_id=(x_peer,), device_id_type=mesh_id)
    pl.semaphore_signal(barrier, 1, device_id=(y_peer,), device_id_type=mesh_id)

    own_col0 = pl.multiple_of(half_bit * half, 128)
    own_cols = pl.ds(own_col0, half)
    peer_cols = pl.ds(pl.multiple_of(peer_bit * half, 128), half)

    if dense_pack:
        d2d_s1_send_ref[...] = x_ref[:, peer_cols].reshape(h_pack_rows, 128)
        own_f32 = x_ref[:, own_cols].reshape(h_pack_rows, 128).astype(jnp.float32)
    elif strip_large:
        own_q0_cols = pl.ds(own_col0, quarter)
        own_q1_cols = pl.ds(pl.multiple_of(own_col0 + quarter, 128), quarter)
        row_slices = (
            tuple(pl.ds(r0, 16) for r0 in range(0, rows, 16))
            if rows >= 32 and rows % 16 == 0
            else (slice(None),)
        )
        for r in row_slices:
            q0_send_ref[r, :] = x_ref[r, own_q0_cols].astype(jnp.float32)
            q1_send_ref[r, :] = x_ref[r, own_q1_cols].astype(jnp.float32)
    else:
        own_f32 = x_ref[:, own_cols].astype(jnp.float32)

    pl.semaphore_wait(barrier, 3)

    # Stage 1: on-die D2D column-half reduce-scatter with partner = me ^ 1.
    d2d_s1 = pltpu.make_async_remote_copy(
        d2d_s1_send_ref if dense_pack else x_ref.at[:, peer_cols],
        d2d_s1_recv_ref,
        d2d_s1_send_sem,
        d2d_s1_recv_sem,
        device_id=(partner,),
        device_id_type=mesh_id,
    )
    d2d_s1.start()
    d2d_s1.wait_recv()

    # Stage 2a: simultaneous dual-link 1-hop ICI exchange in f32.
    s2a_q0 = pltpu.make_async_remote_copy(
        q0_send_ref,
        q0_s2a_recv_ref,
        s2a_q0_send_sem,
        s2a_q0_recv_sem,
        device_id=(x_peer,),
        device_id_type=mesh_id,
    )
    s2a_q1 = pltpu.make_async_remote_copy(
        q1_send_ref,
        q1_s2a_recv_ref,
        s2a_q1_send_sem,
        s2a_q1_recv_sem,
        device_id=(y_peer,),
        device_id_type=mesh_id,
    )
    if strip_large:
        for r in row_slices:
            q0_send_ref[r, :] = q0_send_ref[r, :] + d2d_s1_recv_ref[
                r, :quarter
            ].astype(jnp.float32)
        pl.semaphore_wait(barrier, 2)
        s2a_q0.start()
        for r in row_slices:
            q1_send_ref[r, :] = q1_send_ref[r, :] + d2d_s1_recv_ref[
                r, quarter:
            ].astype(jnp.float32)
        s2a_q1.start()
    else:
        if dense_pack:
            chip_f32 = own_f32 + d2d_s1_recv_ref[...].astype(jnp.float32)
            q0_send_ref[...] = chip_f32[:q_pack_rows, :]
            q1_send_ref[...] = chip_f32[q_pack_rows:, :]
        else:
            q0_send_ref[...] = own_f32[:, :quarter] + d2d_s1_recv_ref[
                :, :quarter
            ].astype(jnp.float32)
            q1_send_ref[...] = own_f32[:, quarter:] + d2d_s1_recv_ref[
                :, quarter:
            ].astype(jnp.float32)
        pl.semaphore_wait(barrier, 2)
        s2a_q0.start()
        s2a_q1.start()

    # Stage 2b: orthogonal 1-hop ICI exchange; overlap comb_mix behind Stage 2b
    # flight for T <= 32 without delaying s2b_q0 / s2b_q1 issue.
    s2a_q0.wait_recv()
    if strip_large:
        for r in row_slices:
            q0_x_ref[r, :] = q0_send_ref[r, :] + q0_s2a_recv_ref[r, :]
    else:
        q0_x_ref[...] = q0_send_ref[...] + q0_s2a_recv_ref[...]
    s2b_q0 = pltpu.make_async_remote_copy(
        q0_x_ref,
        q0_s2b_recv_ref,
        s2b_q0_send_sem,
        s2b_q0_recv_sem,
        device_id=(y_peer,),
        device_id_type=mesh_id,
    )
    s2b_q0.start()

    s2a_q1.wait_recv()
    if strip_large:
        for r in row_slices:
            q1_y_ref[r, :] = q1_send_ref[r, :] + q1_s2a_recv_ref[r, :]
    else:
        q1_y_ref[...] = q1_send_ref[...] + q1_s2a_recv_ref[...]
    s2b_q1 = pltpu.make_async_remote_copy(
        q1_y_ref,
        q1_s2b_recv_ref,
        s2b_q1_send_sem,
        s2b_q1_recv_sem,
        device_id=(x_peer,),
        device_id_type=mesh_id,
    )
    s2b_q1.start()

    if overlap_comb:
        _compute_comb_mix(res_ref, comb_in_ref, comb_mix_ref, hc=hc, d=d)

    # Stage 3: single f32 -> bf16 rounding and on-die D2D half-swap into x_full_ref.
    if strip_large:
        s2b_q0.wait_recv()
        for r in row_slices:
            d2d_s3_send_ref[r, :quarter] = (
                q0_x_ref[r, :] + q0_s2b_recv_ref[r, :]
            ).astype(x_ref.dtype)
        s2b_q1.wait_recv()
        for r in row_slices:
            d2d_s3_send_ref[r, quarter:] = (
                q1_y_ref[r, :] + q1_s2b_recv_ref[r, :]
            ).astype(x_ref.dtype)
    else:
        s2b_q0.wait_recv()
        q0_tot = q0_x_ref[...] + q0_s2b_recv_ref[...]
        s2b_q1.wait_recv()
        q1_tot = q1_y_ref[...] + q1_s2b_recv_ref[...]
        concat_axis = 0 if dense_pack else 1
        reduced = jnp.concatenate([q0_tot, q1_tot], axis=concat_axis).astype(
            x_ref.dtype
        )
        d2d_s3_send_ref[...] = reduced

    d2d_s3 = pltpu.make_async_remote_copy(
        d2d_s3_send_ref,
        d2d_s3_recv_ref if dense_pack else x_full_ref.at[:, own_cols],
        d2d_s3_send_sem,
        d2d_s3_recv_sem,
        device_id=(partner,),
        device_id_type=mesh_id,
    )
    d2d_s3.start()
    if dense_pack:
        x_full_ref[:, own_cols] = reduced.reshape(rows, half)
    elif strip_large:
        for r in row_slices:
            x_full_ref[r, own_cols] = d2d_s3_send_ref[r, :]
    else:
        x_full_ref[:, own_cols] = reduced
    d2d_s3.wait_recv()
    if dense_pack:
        x_full_ref[:, peer_cols] = d2d_s3_recv_ref[...].reshape(rows, half)

    _mhc_epilogue(
        x_full_ref,
        res_ref,
        post_in_ref,
        comb_in_ref,
        comb_mix_ref,
        fn_ref,
        vec_ref,
        norm_ref,
        new_res_ref,
        layer_ref,
        post_out_ref,
        comb_out_ref,
        rows=rows,
        hc=hc,
        d=d,
        has_pre=has_pre,
        overlap_comb=overlap_comb,
        iters=iters,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        norm_eps=norm_eps,
    )

    # Drain all outgoing send semaphores before exit (overlapped with epilogue).
    d2d_s1.wait_send()
    s2a_q0.wait_send()
    s2a_q1.wait_send()
    s2b_q0.wait_send()
    s2b_q1.wait_send()
    d2d_s3.wait_send()


def mhc_site_all_reduce_tp8(
    x,
    res,
    post,
    comb,
    fn,
    vec,
    *,
    hc: int,
    iters: int,
    rms_eps: float,
    hc_eps: float,
    norm_weight=None,
    norm_eps: float = 0.0,
    collective_id: int = MHC_ALL_REDUCE_COLLECTIVE_ID,
    ici_peer_offsets: tuple[int, int] | None = None,
):
    """Fused TP8 all-reduce of ``x`` [T, d] + mHC post (and optional pre).

    Must be called inside ``jax.shard_map`` over a 1-D ``"model"`` mesh of size
    8 where ``x`` is sharded per rank and ``res/post/comb/fn/vec/norm_weight``
    are replicated. Returns ``(new_res, layer_input, post_out, comb_out)`` when
    ``fn`` is provided, or ``(new_res,)`` otherwise (matching ``mhc_site``).
    """
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    rows, d = x.shape
    width = hc * d
    itemsize = jnp.dtype(x.dtype).itemsize
    if not can_use_mhc_ar_tp8(rows, d, itemsize, hc):
        raise ValueError(
            f"Unsupported mhc_site_all_reduce_tp8 shape/dtype: "
            f"x={x.shape} {x.dtype}, res={res.shape} {res.dtype}, hc={hc}"
        )

    has_pre = fn is not None
    has_norm = has_pre and norm_weight is not None
    overlap_comb = rows <= _OVERLAP_COMB_MAX_ROWS
    payload_bytes = rows * d * itemsize
    use_oneshot = payload_bytes <= HIER_ONESHOT_PREFERRED_MAX_BYTES

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    operands = [x, res, post.astype(jnp.float32), comb.astype(jnp.float32)]
    out_shape = [jax.ShapeDtypeStruct((rows, width), res.dtype)]
    fn_itemsize = 2
    if has_pre:
        fn_op = fn if fn.dtype == jnp.bfloat16 else fn.astype(jnp.float32)
        fn_itemsize = jnp.dtype(fn_op.dtype).itemsize
        operands += [fn_op, vec]
        if norm_weight is not None:
            operands.append(norm_weight.astype(jnp.float32).reshape(1, d))
        out_shape += [
            jax.ShapeDtypeStruct((rows, d), res.dtype),
            jax.ShapeDtypeStruct((rows, hc), jnp.float32),
            jax.ShapeDtypeStruct((rows, hc * hc), jnp.float32),
        ]
    in_specs = [vmem] * len(operands)
    out_specs = [vmem] * len(out_shape)

    half = d // 2
    quarter = d // 4
    dense_pack = rows < 16 and (rows * half) % (16 * 128) == 0

    if use_oneshot:
        pack_rows = (rows * half) // 128 if dense_pack else 0
        buf_shape = (pack_rows, 128) if dense_pack else (rows, half)
        scratch_shapes = [
            pltpu.VMEM(buf_shape, x.dtype),
            pltpu.VMEM(buf_shape, jnp.float32),
            pltpu.VMEM((4, *buf_shape), jnp.float32),
            pltpu.VMEM(buf_shape, x.dtype),
            pltpu.VMEM((rows, d), x.dtype),
            *(pltpu.SemaphoreType.DMA for _ in range(6)),
        ]
        if dense_pack:
            scratch_shapes.extend(
                [
                    pltpu.VMEM(buf_shape, x.dtype),
                    pltpu.VMEM(buf_shape, x.dtype),
                ]
            )
        if overlap_comb:
            scratch_shapes.append(pltpu.VMEM((rows, width), jnp.float32))
        kernel = functools.partial(
            _mhc_ar_oneshot_kernel,
            rows=rows,
            d=d,
            half=half,
            pack_rows=pack_rows,
            hc=hc,
            has_pre=has_pre,
            has_norm=has_norm,
            overlap_comb=overlap_comb,
            iters=iters,
            rms_eps=rms_eps,
            hc_eps=hc_eps,
            norm_eps=norm_eps,
        )
        name = (
            f"mhc_ar_{'postpre' if has_pre else 'post'}_tp8_oneshot"
            f"{'_packed' if dense_pack else ''}"
        )
    else:
        off_x, off_y = (
            DEFAULT_TP8_ICI_PEER_OFFSETS
            if ici_peer_offsets is None
            else ici_peer_offsets
        )
        if off_x not in (2, 4, 6) or off_y not in (2, 4, 6) or off_x == off_y:
            raise ValueError(
                "ici_peer_offsets must be two distinct values from (2, 4, 6), "
                f"got {(off_x, off_y)}"
            )
        h_pack_rows = (rows * half) // 128 if dense_pack else 0
        q_pack_rows = h_pack_rows // 2
        half_shape = (h_pack_rows, 128) if dense_pack else (rows, half)
        quarter_shape = (q_pack_rows, 128) if dense_pack else (rows, quarter)
        scratch_shapes = [
            pltpu.VMEM(half_shape, x.dtype),
            pltpu.VMEM(quarter_shape, jnp.float32),
            pltpu.VMEM(quarter_shape, jnp.float32),
            pltpu.VMEM(quarter_shape, jnp.float32),
            pltpu.VMEM(quarter_shape, jnp.float32),
            pltpu.VMEM(quarter_shape, jnp.float32),
            pltpu.VMEM(quarter_shape, jnp.float32),
            pltpu.VMEM(quarter_shape, jnp.float32),
            pltpu.VMEM(quarter_shape, jnp.float32),
            pltpu.VMEM(half_shape, x.dtype),
            pltpu.VMEM((rows, d), x.dtype),
            *(pltpu.SemaphoreType.DMA for _ in range(12)),
        ]
        if dense_pack:
            scratch_shapes.extend(
                [
                    pltpu.VMEM(half_shape, x.dtype),
                    pltpu.VMEM(half_shape, x.dtype),
                ]
            )
        if overlap_comb:
            scratch_shapes.append(pltpu.VMEM((rows, width), jnp.float32))
        kernel = functools.partial(
            _mhc_ar_butterfly_kernel,
            rows=rows,
            d=d,
            half=half,
            quarter=quarter,
            h_pack_rows=h_pack_rows,
            q_pack_rows=q_pack_rows,
            off_x=off_x,
            off_y=off_y,
            hc=hc,
            has_pre=has_pre,
            has_norm=has_norm,
            overlap_comb=overlap_comb,
            iters=iters,
            rms_eps=rms_eps,
            hc_eps=hc_eps,
            norm_eps=norm_eps,
        )
        name = (
            f"mhc_ar_{'postpre' if has_pre else 'post'}_tp8_butterfly"
            f"{'_packed' if dense_pack else ''}"
        )

    vmem_limit_bytes = _mhc_ar_vmem_limit(
        rows,
        d,
        hc,
        has_pre=has_pre,
        has_norm=has_norm,
        fn_itemsize=fn_itemsize,
        use_oneshot=use_oneshot,
        dense_pack=dense_pack,
        overlap_comb=overlap_comb,
    )
    outs = pl.pallas_call(
        kernel,
        out_shape=out_shape,
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=scratch_shapes,
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        name=name,
    )(*operands)
    return tuple(outs)
