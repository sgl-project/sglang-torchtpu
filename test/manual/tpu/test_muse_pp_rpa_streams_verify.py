# SPDX-License-Identifier: Apache-2.0
"""Standalone 1-chip TPU7x numerical & latency verification for Muse PP prefill RPA Phase 1 vs Phase 2.

Verifies ``rpa_group`` (dynamic ``head0``, hoisted ``rpa_schedule``, global ``bkv=1024/2048/4096``,
and Phase 2 ``streams_fused`` + ``transposed_kv_loop`` + ``exp2_valu_bf16``) across short,
medium, unaligned/partial-page, ragged multi-request, partial-Q (``skip_pad_q``), all-8-KV-group,
and long-context (128k / 512k) shapes against both the Phase 1 kernel and a pure F32 attention
reference, and reports steady-state kernel latency and speedup.

Example Pod 0 invocation (single TPU7x chip, after killing any active server):

    PYTHONPATH=python:. python3 test/manual/tpu/test_muse_pp_rpa_streams_verify.py \
        --bkv 2048 --valu-every 3 --piece 32 --bench-iters 10
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import math
import time

import jax
import jax.numpy as jnp
import numpy as np

from sglang_tpu.megakernels.muse_megakernel.prefill.pp import kernels as ppk
from sglang_tpu.megakernels.muse_megakernel.prefill.pp import rpa as pprpa
from sglang_tpu.megakernels.muse_megakernel.prefill.sptp import rpa as sprpa

PAGE_SIZE = 256
HEAD_DIM = ppk.HEAD_DIM  # 64
KV_HEADS = ppk.KV_HEADS  # 16
Q_HEADS = ppk.Q_HEADS  # 128
KV_GROUP = ppk.KV_GROUP  # 2
N_KV_GROUPS = ppk.N_KV_GROUPS  # 8
GQA_G = Q_HEADS // KV_HEADS  # 8
GROUP_Q_HEADS = KV_GROUP * GQA_G  # 16
SM_SCALE = ppk.ATTN_SCALE  # 0.125
RMS_EPS = ppk.RMS_EPS  # 1e-5
WINDOW = ppk.WINDOW  # 2048


@dataclasses.dataclass(frozen=True)
class VerifyCase:
    name: str
    ctxs: tuple[int, ...]
    q_lens: tuple[int, ...]
    total_q_tokens: int
    sliding_window: int | None = None
    all_groups: bool = False
    check_f32_ref: bool = True
    bench: bool = False


DEFAULT_CASES: dict[str, VerifyCase] = {
    c.name: c
    for c in (
        VerifyCase("short_ctx0_t1024", (0,), (1024,), 1024),
        VerifyCase("short_swa_t1024", (3000,), (1024,), 1024, sliding_window=WINDOW),
        VerifyCase("unaligned_ctx1333_t1024", (1333,), (1024,), 1024),
        VerifyCase("unaligned_ctx5000_t2048", (5000,), (2048,), 2048),
        VerifyCase(
            "ragged_multi_req",
            (1900, 1980, 2050, 2100),
            (300, 512, 128, 700),
            2048,
        ),
        VerifyCase("partial_q_skip_pad_q", (16384,), (300,), 1024),
        VerifyCase("medium_ctx8192_t8192", (8192,), (8192,), 8192, bench=True),
        VerifyCase("all_8_groups_ctx4096", (4096,), (1024,), 1024, all_groups=True),
        VerifyCase(
            "long_ctx128k_t8192",
            (131072,),
            (8192,),
            8192,
            check_f32_ref=False,
            bench=True,
        ),
        VerifyCase(
            "long_ctx512k_t8192",
            (524288,),
            (8192,),
            8192,
            check_f32_ref=False,
            bench=True,
        ),
    )
}


def _rms_norm_last(x: np.ndarray, eps: float = RMS_EPS) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x / rms


def _pack_q_layout(q_thgd: np.ndarray) -> jax.Array:
    """Pack Q ``[T, Hkv, G, D]`` bf16 -> kernel layout ``[Hkv, T, G // 2, 2, 128]``."""
    t, hkv, g, d = q_thgd.shape
    assert g == GQA_G and d == HEAD_DIM
    q_pad = np.zeros((t, hkv, g, 128), dtype=np.float32)
    q_pad[..., :d] = q_thgd
    q_bf16 = jnp.asarray(q_pad, dtype=jnp.bfloat16)
    return q_bf16.transpose(1, 0, 2, 3).reshape(hkv, t, g // 2, 2, 128)


def _unpack_o_tok(o: jax.Array, t: int) -> np.ndarray:
    """Unpack ``transposed_out_tok`` output ``o[0]`` -> ``[T, GROUP_Q_HEADS, HEAD_DIM]`` f32."""
    # store_tok packs u32 row (t, r) with low16=[heads 4r, 4r+1], high16=[heads 4r+2, 4r+3].
    o0 = np.asarray(o[0].astype(jnp.float32))  # [T, 4, 2, 128]
    return o0.reshape(t, GROUP_Q_HEADS, HEAD_DIM)


def _build_pool_and_inputs(
    case: VerifyCase,
    *,
    num_kv_groups: int,
    seed: int = 1234,
):
    """Build seeded QK-normed Q, new K/V, and SEQ_ALONG_LANE paged KV pool."""
    rng = np.random.default_rng(seed)
    n_seqs = len(case.ctxs)
    n_live_q = sum(case.q_lens)
    assert n_live_q <= case.total_q_tokens
    max_total_kv = max(c + q for c, q in zip(case.ctxs, case.q_lens))
    pages_per_seq = math.ceil(max_total_kv / PAGE_SIZE)
    total_pages = n_seqs * pages_per_seq + 2  # +1 for 1-based indexing + slack

    # Permuted 1-based page table.
    perm = rng.permutation(total_pages - 1).astype(np.int32) + 1
    page_table = perm[: n_seqs * pages_per_seq].reshape(n_seqs, pages_per_seq)

    cu_q = np.zeros(n_seqs + 1, dtype=np.int32)
    cu_q[1:] = np.cumsum(case.q_lens, dtype=np.int32)
    kv_lens = np.array([c + q for c, q in zip(case.ctxs, case.q_lens)], dtype=np.int32)
    dist = np.array([0, 0, n_seqs], dtype=np.int32)

    # Full 16-KV-head pool [pages, 32, 16, 4, 256] fp8 (populated for active groups).
    # Build directly in float8_e4m3fn (1 byte/elem) so 512k context stays ~1 GB on host.
    kv_pool_np = np.zeros(
        (total_pages, 2 * KV_HEADS, HEAD_DIM // 4, 4, PAGE_SIZE),
        dtype=np.dtype(jnp.float8_e4m3fn),
    )
    # Only generate dense reference K/V arrays when check_f32_ref is enabled (saves host RAM at 512k).
    ref_k_cached: list[list[np.ndarray]] = []
    ref_v_cached: list[list[np.ndarray]] = []
    active_kv_heads = num_kv_groups * KV_GROUP

    for s in range(n_seqs):
        ctx = case.ctxs[s]
        n_ctx_pages = math.ceil(ctx / PAGE_SIZE)
        if case.check_f32_ref:
            ks_s = _rms_norm_last(
                rng.standard_normal((ctx, active_kv_heads, HEAD_DIM)).astype(np.float32)
            )
            vs_s = (
                rng.standard_normal((ctx, active_kv_heads, HEAD_DIM)).astype(np.float32)
                * 0.5
            )
            ref_k_cached.append([ks_s[:, h] for h in range(active_kv_heads)])
            ref_v_cached.append([vs_s[:, h] for h in range(active_kv_heads)])
            for p_idx in range(n_ctx_pages):
                p_id = int(page_table[s, p_idx])
                t0 = p_idx * PAGE_SIZE
                t1 = min(ctx, t0 + PAGE_SIZE)
                span = t1 - t0
                for h in range(active_kv_heads):
                    kv_pool_np[p_id, 2 * h, :, :, :span] = (
                        ks_s[t0:t1, h]
                        .T.reshape(HEAD_DIM // 4, 4, span)
                        .astype(kv_pool_np.dtype)
                    )
                    kv_pool_np[p_id, 2 * h + 1, :, :, :span] = (
                        vs_s[t0:t1, h]
                        .T.reshape(HEAD_DIM // 4, 4, span)
                        .astype(kv_pool_np.dtype)
                    )
        else:
            # Long-context synthetic pool: fill pages with deterministic non-zero unit-RMS
            # keys/values without allocating multi-GB dense float32 reference arrays.
            tile_k = _rms_norm_last(
                rng.standard_normal((active_kv_heads, PAGE_SIZE, HEAD_DIM)).astype(
                    np.float32
                )
            )
            tile_v = (
                rng.standard_normal((active_kv_heads, PAGE_SIZE, HEAD_DIM)).astype(
                    np.float32
                )
                * 0.5
            )
            tile_k_pos = (
                tile_k.transpose(0, 2, 1)
                .reshape(active_kv_heads, HEAD_DIM // 4, 4, PAGE_SIZE)
                .astype(kv_pool_np.dtype)
            )
            tile_k_neg = (
                (-tile_k)
                .transpose(0, 2, 1)
                .reshape(active_kv_heads, HEAD_DIM // 4, 4, PAGE_SIZE)
                .astype(kv_pool_np.dtype)
            )
            tile_v_pos = (
                tile_v.transpose(0, 2, 1)
                .reshape(active_kv_heads, HEAD_DIM // 4, 4, PAGE_SIZE)
                .astype(kv_pool_np.dtype)
            )
            tile_v_neg = (
                (-tile_v)
                .transpose(0, 2, 1)
                .reshape(active_kv_heads, HEAD_DIM // 4, 4, PAGE_SIZE)
                .astype(kv_pool_np.dtype)
            )
            for p_idx in range(n_ctx_pages):
                p_id = int(page_table[s, p_idx])
                even = (p_idx % 2) == 0
                kv_pool_np[p_id, 0 : 2 * active_kv_heads : 2] = (
                    tile_k_pos if even else tile_k_neg
                )
                kv_pool_np[p_id, 1 : 2 * active_kv_heads : 2] = (
                    tile_v_pos if even else tile_v_neg
                )

    q_all = np.zeros(
        (case.total_q_tokens, active_kv_heads, GQA_G, HEAD_DIM), dtype=np.float32
    )
    k_new_all = np.zeros(
        (case.total_q_tokens, active_kv_heads, HEAD_DIM), dtype=np.float32
    )
    v_new_all = np.zeros(
        (case.total_q_tokens, active_kv_heads, HEAD_DIM), dtype=np.float32
    )
    q_all[:n_live_q] = _rms_norm_last(
        rng.standard_normal((n_live_q, active_kv_heads, GQA_G, HEAD_DIM)).astype(
            np.float32
        )
    )
    k_new_all[:n_live_q] = _rms_norm_last(
        rng.standard_normal((n_live_q, active_kv_heads, HEAD_DIM)).astype(np.float32)
    )
    v_new_all[:n_live_q] = (
        rng.standard_normal((n_live_q, active_kv_heads, HEAD_DIM)).astype(np.float32)
        * 0.5
    )

    qs = [
        _pack_q_layout(q_all[:, g * KV_GROUP : (g + 1) * KV_GROUP])
        for g in range(num_kv_groups)
    ]
    kvns = [
        sprpa.new_kv(
            jnp.asarray(
                k_new_all[:, g * KV_GROUP : (g + 1) * KV_GROUP],
                dtype=jnp.float8_e4m3fn,
            ),
            jnp.asarray(
                v_new_all[:, g * KV_GROUP : (g + 1) * KV_GROUP],
                dtype=jnp.float8_e4m3fn,
            ),
            PAGE_SIZE,
        )
        for g in range(num_kv_groups)
    ]
    kv_pool = jnp.asarray(kv_pool_np, dtype=jnp.float8_e4m3fn)

    return (
        qs,
        kvns,
        kv_pool,
        jnp.asarray(kv_lens),
        jnp.asarray(page_table.reshape(-1)),
        jnp.asarray(cu_q),
        jnp.asarray(dist),
        (q_all, k_new_all, v_new_all, ref_k_cached, ref_v_cached, cu_q),
    )


def _f32_reference_group(
    case: VerifyCase,
    ref_pack,
    group_idx: int,
) -> np.ndarray:
    """Compute exact F32 causal (or SWA) attention with output head RMSNorm for one group."""
    q_all, k_new_all, v_new_all, ref_k_cached, ref_v_cached, cu_q = ref_pack
    h0 = group_idx * KV_GROUP
    out = np.zeros((case.total_q_tokens, GROUP_Q_HEADS, HEAD_DIM), dtype=np.float32)
    for s, (ctx, q_len) in enumerate(zip(case.ctxs, case.q_lens)):
        qs0, qs1 = int(cu_q[s]), int(cu_q[s + 1])
        total_k = ctx + q_len
        q_pos = np.arange(ctx, ctx + q_len)[:, None]
        k_pos = np.arange(total_k)[None, :]
        mask = k_pos <= q_pos
        if case.sliding_window is not None:
            mask &= (q_pos - k_pos) < case.sliding_window
        for lh in range(KV_GROUP):
            h = h0 + lh
            k_cat = (
                np.concatenate([ref_k_cached[s][h], k_new_all[qs0:qs1, h]], axis=0)
                if ctx > 0
                else k_new_all[qs0:qs1, h]
            )
            v_cat = (
                np.concatenate([ref_v_cached[s][h], v_new_all[qs0:qs1, h]], axis=0)
                if ctx > 0
                else v_new_all[qs0:qs1, h]
            )
            # Quantize K/V to FP8 e4m3fn to match the pool representation.
            k_q = np.asarray(
                jnp.asarray(k_cat, dtype=jnp.float8_e4m3fn).astype(jnp.float32)
            )
            v_q = np.asarray(
                jnp.asarray(v_cat, dtype=jnp.float8_e4m3fn).astype(jnp.float32)
            )
            for g in range(GQA_G):
                qg = np.asarray(
                    jnp.asarray(q_all[qs0:qs1, h, g], dtype=jnp.bfloat16).astype(
                        jnp.float32
                    )
                )
                scores = (qg @ k_q.T) * SM_SCALE
                scores = np.where(mask, scores, -1e30)
                scores -= scores.max(axis=-1, keepdims=True)
                p = np.exp(scores)
                p /= p.sum(axis=-1, keepdims=True)
                o = _rms_norm_last(p @ v_q, eps=RMS_EPS)
                out[qs0:qs1, lh * GQA_G + g] = o
    return out


def _metrics(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    diff = a - b
    max_abs = float(np.max(np.abs(diff)))
    rel_l2 = float(np.linalg.norm(diff) / (np.linalg.norm(b) + 1e-12))
    cos = float(
        np.dot(a.ravel(), b.ravel())
        / (np.linalg.norm(a.ravel()) * np.linalg.norm(b.ravel()) + 1e-12)
    )
    return max_abs, rel_l2, cos


def run_case(
    case: VerifyCase,
    *,
    bkv: int,
    valu_every: int,
    piece: int,
    bench_iters: int,
) -> bool:
    blocks = (
        pprpa.SWA_BLOCKS if case.sliding_window is not None else (pprpa.GLOBAL_BQ, bkv)
    )
    n_groups = N_KV_GROUPS if case.all_groups else 1
    (
        qs,
        kvns,
        kv_pool,
        kv_lens,
        page_indices,
        cu_q,
        dist,
        ref_pack,
    ) = _build_pool_and_inputs(case, num_kv_groups=n_groups)
    n_live_q = sum(case.q_lens)

    def run_variant(streams_fused: bool):
        sched = pprpa.rpa_schedule(
            kv_lens,
            cu_q,
            dist,
            num_q_heads=GROUP_Q_HEADS,
            num_kv_heads=KV_GROUP,
            head_dim=HEAD_DIM,
            total_q_tokens=case.total_q_tokens,
            num_page_indices=int(page_indices.shape[0]),
            dtype_q=jnp.bfloat16,
            dtype_kv=jnp.float8_e4m3fn,
            page_size=PAGE_SIZE,
            sm_scale=SM_SCALE,
            sliding_window=case.sliding_window,
            blocks=blocks,
            skip_zero_roll_stitch=True,
            out_head_norm_eps=RMS_EPS,
            streams_fused=streams_fused,
            valu_exp2_every=valu_every if streams_fused else 0,
            stream_piece=piece if streams_fused else 32,
        )
        pool = kv_pool.copy()
        outs = []
        for g in range(n_groups):
            og, pool = pprpa.rpa_group(
                qs[g],
                kvns[g],
                pool,
                kv_lens,
                page_indices,
                cu_q,
                dist,
                head0=2 * KV_GROUP * g,
                num_q_heads=GROUP_Q_HEADS,
                sm_scale=SM_SCALE,
                sliding_window=case.sliding_window,
                blocks=blocks,
                skip_zero_roll_stitch=True,
                out_head_norm_eps=RMS_EPS,
                sched=sched,
                streams_fused=streams_fused,
                valu_exp2_every=valu_every if streams_fused else 0,
                stream_piece=piece if streams_fused else 32,
            )
            outs.append(og)
        jax.block_until_ready((outs, pool))
        return sched, outs, pool

    sched_p1, outs_p1, pool_p1 = run_variant(False)
    sched_p2, outs_p2, pool_p2 = run_variant(True)

    # KV writeback must be bit-identical between Phase 1 and Phase 2.
    kv_exact = bool(
        np.array_equal(
            np.asarray(jax.lax.bitcast_convert_type(pool_p1, jnp.uint8)),
            np.asarray(jax.lax.bitcast_convert_type(pool_p2, jnp.uint8)),
        )
    )

    worst_p12 = (0.0, 0.0, 1.0)
    worst_f32 = (0.0, 0.0, 1.0)
    for g in range(n_groups):
        o1 = _unpack_o_tok(outs_p1[g], case.total_q_tokens)[:n_live_q]
        o2 = _unpack_o_tok(outs_p2[g], case.total_q_tokens)[:n_live_q]
        m12 = _metrics(o2, o1)
        worst_p12 = (
            max(worst_p12[0], m12[0]),
            max(worst_p12[1], m12[1]),
            min(worst_p12[2], m12[2]),
        )
        if case.check_f32_ref:
            oref = _f32_reference_group(case, ref_pack, g)[:n_live_q]
            mf32 = _metrics(o2, oref)
            worst_f32 = (
                max(worst_f32[0], mf32[0]),
                max(worst_f32[1], mf32[1]),
                min(worst_f32[2], mf32[2]),
            )

    bench_str = ""
    if case.bench and bench_iters > 0:

        def time_one(streams_fused: bool, sched) -> float:
            # Donate kv_cache so steady-state timing measures the in-place RPA kernel
            # without a 1+ GB HBM buffer copy on 512k contexts.
            @functools.partial(jax.jit, donate_argnums=(0,))
            def step(pool_in):
                return pprpa.rpa_group(
                    qs[0],
                    kvns[0],
                    pool_in,
                    kv_lens,
                    page_indices,
                    cu_q,
                    dist,
                    head0=0,
                    num_q_heads=GROUP_Q_HEADS,
                    sm_scale=SM_SCALE,
                    sliding_window=case.sliding_window,
                    blocks=blocks,
                    skip_zero_roll_stitch=True,
                    out_head_norm_eps=RMS_EPS,
                    sched=sched,
                    streams_fused=streams_fused,
                    valu_exp2_every=valu_every if streams_fused else 0,
                    stream_piece=piece if streams_fused else 32,
                )

            pool_cur = kv_pool.copy()
            for _ in range(2):
                og, pool_cur = step(pool_cur)
            jax.block_until_ready((og, pool_cur))
            t0 = time.perf_counter()
            for _ in range(bench_iters):
                og, pool_cur = step(pool_cur)
            jax.block_until_ready((og, pool_cur))
            return (time.perf_counter() - t0) * 1000.0 / bench_iters

        ms_p1 = time_one(False, sched_p1)
        ms_p2 = time_one(True, sched_p2)
        bench_str = f" | P1={ms_p1:.3f}ms P2={ms_p2:.3f}ms speedup={ms_p1 / ms_p2:.2f}x"

    ok_p12 = kv_exact and worst_p12[2] > 0.9995 and worst_p12[0] < 5e-2
    ok_f32 = (not case.check_f32_ref) or (worst_f32[2] > 0.995)
    passed = ok_p12 and ok_f32
    f32_str = (
        f" | vs_f32 max={worst_f32[0]:.4g} rel={worst_f32[1]:.4g} cos={worst_f32[2]:.6f}"
        if case.check_f32_ref
        else ""
    )
    status = "PASS" if passed else "FAIL"
    print(
        f"[{status}] {case.name} blocks={blocks} groups={n_groups} "
        f"kv_exact={kv_exact} | P2_vs_P1 max={worst_p12[0]:.4g} "
        f"rel={worst_p12[1]:.4g} cos={worst_p12[2]:.6f}{f32_str}{bench_str}",
        flush=True,
    )
    return passed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        default="all",
        help=f"Comma-separated subset of {list(DEFAULT_CASES)} or 'all'.",
    )
    parser.add_argument(
        "--bkv", type=int, default=2048, choices=(1024, 1536, 2048, 4096)
    )
    parser.add_argument("--valu-every", type=int, default=3)
    parser.add_argument("--piece", type=int, default=32, choices=(32, 64))
    parser.add_argument("--bench-iters", type=int, default=10)
    args = parser.parse_args()

    selected = (
        list(DEFAULT_CASES.values())
        if args.cases == "all"
        else [DEFAULT_CASES[name] for name in args.cases.split(",")]
    )
    print(
        f"Backend={jax.default_backend()} devices={jax.device_count()} "
        f"bkv={args.bkv} valu_every={args.valu_every} piece={args.piece}",
        flush=True,
    )
    all_ok = True
    for case in selected:
        all_ok &= run_case(
            case,
            bkv=args.bkv,
            valu_every=args.valu_every,
            piece=args.piece,
            bench_iters=args.bench_iters,
        )
    print(
        "MUSE_PP_RPA_STREAMS_VERIFY_PASS"
        if all_ok
        else "MUSE_PP_RPA_STREAMS_VERIFY_FAIL"
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
