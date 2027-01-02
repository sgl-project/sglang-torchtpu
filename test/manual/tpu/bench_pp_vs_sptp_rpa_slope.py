# SPDX-License-Identifier: Apache-2.0
"""Standalone 1-chip TPU7x slope benchmark: PP8 prefill RPA vs SPEP/SPTP prefill RPA.

Times steady-state attention latency (warmup + median over ``--iters`` runs on 1 TPU core)
across context lengths ``kv_len in [8k, 32k, 64k, 128k, 256k, 512k]`` and extend chunk sizes
``q_len in [2048, 4096, 8192]`` for:

  1. ``sptp_rpa_prepared``: Exact ``sptp/rpa.py:rpa_prepared`` (also called by ``spep/program.py``)
     with ``Hkv=2, G=8, D=64, bq=1024, bkv=1024`` on a 2-KV-head pool ``[P, 4, 16, 4, 256]``
     (includes inline ``new_kv`` + ``generate_rpa_metadata``).
  2. ``sptp_kernel_only``: Pure ``batched_rpa`` kernel for SPTP/SPEP (pre-packed ``kvn`` + hoisted
     schedule on ``[P, 4, 16, 4, 256]``, static ``row0=0``, no ``out_head_norm_eps``) — the strict
     per-group floor we must never be slower than.
  3. ``pp_g2_bkv{1024,1536,2048,4096}``: ``pp/rpa.py:rpa_group`` Phase 1 (``KV_GROUP=2``, dynamic
     ``head0``, hoisted ``rpa_schedule``, ``skip_zero_roll_stitch=True``, ``out_head_norm_eps=1e-5``)
     on the full 16-KV-head PP8 pool ``[P, 32, 16, 4, 256]``.
  4. ``pp_g2_bkv1024_layer8``: Full 8-group PP8 layer (all 16 KV heads in one jitted step sharing
     one hoisted schedule and one compiled Mosaic kernel).
  5. ``pp_g4_bkv1024`` / ``pp_g8_bkv1024``: Larger KV-group probes (``KV_GROUP=4`` and ``8`` with
     ``transposed_kv_loop=True`` and ``transposed_out_tok=False``) to check VMEM feasibility and
     whether amortizing kernel launch overhead reduces latency.

All timed steps donate ``kv_cache`` in place so XLA never performs a spurious 1.1 GiB HBM copy
between iterations. Reports per-group ms, normalized full-layer (16 KV heads) ms, marginal
``us / 1k-kv-tok`` slope, linear-fit slope across context lengths, and ``PP / SPTP`` ratio.

Example Pod 0/1 invocation (single TPU7x core, after stopping any active server):

    PYTHONPATH=python:. python3 test/manual/tpu/bench_pp_vs_sptp_rpa_slope.py
    PYTHONPATH=python:. python3 test/manual/tpu/bench_pp_vs_sptp_rpa_slope.py --quick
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
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.attention.pallas.batched_rpa import kernel as rpa_kernel
from sglang_tpu.attention.pallas.batched_rpa import schedule as rpa_sched
from sglang_tpu.megakernels.muse_megakernel.prefill.pp import kernels as ppk
from sglang_tpu.megakernels.muse_megakernel.prefill.pp import rpa as pprpa
from sglang_tpu.megakernels.muse_megakernel.prefill.sptp import rpa as sprpa

PAGE_SIZE = 256
HEAD_DIM = ppk.HEAD_DIM  # 64
KV_HEADS = ppk.KV_HEADS  # 16
Q_HEADS = ppk.Q_HEADS  # 128
GQA_G = Q_HEADS // KV_HEADS  # 8
SM_SCALE = ppk.ATTN_SCALE  # 0.125
RMS_EPS = ppk.RMS_EPS  # 1e-5

DEFAULT_KV_LENS = (8192, 32768, 65536, 131072, 262144, 524288)
DEFAULT_Q_LENS = (2048, 4096, 8192)
QUICK_KV_LENS = (8192, 131072, 524288)
QUICK_Q_LENS = (8192,)

ALL_VARIANTS = (
    "sptp_rpa_prepared",
    "sptp_kernel_only",
    "pp_g2_bkv1024",
    "pp_g2_bkv1024_layer8",
    "pp_g2_bkv1024_layer8_fori",
    "pp_g2_bkv1536",
    "pp_g2_bkv1536_kvl",
    "pp_g2_bkv2048",
    "pp_g2_bkv4096",
    "pp_g4_bkv1024",
    "pp_g8_bkv1024",
)


def _pack_q(q_len: int, hkv: int, rng: np.random.Generator) -> jax.Array:
    """Create unit-RMS Q in the RPA kernel layout ``[Hkv, T, G // 2, 2, 128]`` bf16."""
    q = rng.standard_normal((q_len, hkv, GQA_G, HEAD_DIM)).astype(np.float32)
    q /= np.sqrt(np.mean(q * q, axis=-1, keepdims=True) + RMS_EPS)
    q_pad = np.zeros((q_len, hkv, GQA_G, 128), dtype=np.float32)
    q_pad[..., :HEAD_DIM] = q
    return (
        jnp.asarray(q_pad, dtype=jnp.bfloat16)
        .transpose(1, 0, 2, 3)
        .reshape(hkv, q_len, GQA_G // 2, 2, 128)
    )


def _make_new_kv_raw(q_len: int, hkv: int, rng: np.random.Generator):
    """Create raw FP8 ``k, v`` of shape ``[T, Hkv, D]`` for ``sptp/rpa.py``."""
    k = rng.standard_normal((q_len, hkv, HEAD_DIM)).astype(np.float32)
    k /= np.sqrt(np.mean(k * k, axis=-1, keepdims=True) + RMS_EPS)
    v = rng.standard_normal((q_len, hkv, HEAD_DIM)).astype(np.float32) * 0.5
    return (
        jnp.asarray(k, dtype=jnp.float8_e4m3fn),
        jnp.asarray(v, dtype=jnp.float8_e4m3fn),
    )


def _make_kv_pool(total_pages: int, hkv: int, seed: int = 42) -> jax.Array:
    """Allocate a deterministic non-zero FP8 SEQ_ALONG_LANE pool directly on device."""
    rng = np.random.default_rng(seed)
    # Build two small 1-page templates on host and broadcast on device to avoid
    # multi-GB host allocations at 512k context.
    k_tile = rng.standard_normal((hkv, HEAD_DIM, PAGE_SIZE)).astype(np.float32)
    k_tile /= np.sqrt(np.mean(k_tile * k_tile, axis=1, keepdims=True) + RMS_EPS)
    v_tile = rng.standard_normal((hkv, HEAD_DIM, PAGE_SIZE)).astype(np.float32) * 0.5
    page0 = np.empty((2 * hkv, HEAD_DIM // 4, 4, PAGE_SIZE), dtype=np.float32)
    page0[0::2] = k_tile.reshape(hkv, HEAD_DIM // 4, 4, PAGE_SIZE)
    page0[1::2] = v_tile.reshape(hkv, HEAD_DIM // 4, 4, PAGE_SIZE)
    page0_fp8 = jnp.asarray(page0, dtype=jnp.float8_e4m3fn)

    @jax.jit
    def _fill(tpl):
        sign = jnp.where((jnp.arange(total_pages) % 2) == 0, 1.0, -1.0).astype(
            jnp.bfloat16
        )
        return (
            tpl.astype(jnp.bfloat16)[None, ...] * sign[:, None, None, None, None]
        ).astype(jnp.float8_e4m3fn)

    return _fill(page0_fp8).block_until_ready()


def _make_meta(prefix_kv_len: int, q_len: int, max_pages: int):
    """Build single-sequence extend metadata for ``prefix_kv_len`` cached + ``q_len`` new.

    Uses a fixed-length ``page_indices`` array (``max_pages - 1`` entries) so each
    ``(variant, q_len)`` compiles once and reuses the compiled TPU executable across
    every ``kv_len`` in the sweep.
    """
    total_kv = prefix_kv_len + q_len
    n_pages = math.ceil(total_kv / PAGE_SIZE)
    assert n_pages < max_pages, f"Need {n_pages + 1} pages, pool has {max_pages}"
    cu_q = jnp.array([0, q_len], dtype=jnp.int32)
    kv_lens = jnp.array([total_kv], dtype=jnp.int32)
    dist = jnp.array([0, 0, 1], dtype=jnp.int32)
    # 1-based contiguous page indices (page 0 reserved as padding slot).
    page_indices = jnp.arange(1, max_pages, dtype=jnp.int32)
    return cu_q, kv_lens, page_indices, dist


def _time_donated(fn, kv_cache, static_args, *, warmup: int, iters: int):
    """Run ``warmup`` + ``iters`` timed iterations donating ``kv_cache`` in place."""
    cur_kv = kv_cache
    for _ in range(warmup):
        out, cur_kv = fn(*static_args, cur_kv)
        jax.block_until_ready((out, cur_kv))

    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out, cur_kv = fn(*static_args, cur_kv)
        jax.block_until_ready((out, cur_kv))
        times_ms.append((time.perf_counter() - t0) * 1e3)
    arr = np.asarray(times_ms, dtype=np.float64)
    return float(np.median(arr)), float(np.min(arr)), float(np.max(arr)), cur_kv


def _build_sptp_prepared_fn(num_q_heads: int):
    @functools.partial(jax.jit, donate_argnums=(7,))
    def step(q, k_raw, v_raw, kv_lens, page_indices, cu_q, dist, kv_cache):
        return sprpa.rpa_prepared(
            q,
            k_raw,
            v_raw,
            kv_cache,
            kv_lens,
            page_indices,
            cu_q,
            dist,
            num_q_heads=num_q_heads,
            sm_scale=SM_SCALE,
            sliding_window=None,
        )

    return step


def _build_sptp_kernel_only_fn(cfgs):
    @functools.partial(jax.jit, donate_argnums=(6,))
    def step(cu_q, kv_lens, page_indices, sched, q, kvn, kv_cache):
        o, kvc, _ = rpa_kernel.rpa_kernel(
            cu_q,
            kv_lens,
            page_indices,
            sched,
            q,
            kvn,
            kv_cache,
            None,
            cfgs=cfgs,
            lse_hbm=None,
            cp_rank=None,
            kv_lens_global=None,
        )
        return o, kvc

    return step


def _make_pp_cfgs(
    *,
    num_q_heads: int,
    num_kv_heads: int,
    q_len: int,
    num_page_indices: int,
    blocks: tuple[int, int],
    transposed_kv_loop: bool = False,
    transposed_out_tok: bool = True,
):
    cfgs = pprpa.pp_rpa_configs(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=HEAD_DIM,
        total_q_tokens=q_len,
        num_seqs=1,
        num_page_indices=num_page_indices,
        dtype_q=jnp.bfloat16,
        dtype_kv=jnp.float8_e4m3fn,
        page_size=PAGE_SIZE,
        sm_scale=SM_SCALE,
        sliding_window=None,
        vmem_limit_bytes=pltpu.get_tpu_info().vmem_capacity_bytes,
        blocks=blocks,
        skip_zero_roll_stitch=True,
        out_head_norm_eps=RMS_EPS,
        streams_fused=False,
    )
    return dataclasses.replace(
        cfgs,
        serve=dataclasses.replace(
            cfgs.serve,
            transposed_kv_loop=transposed_kv_loop,
            transposed_out_tok=transposed_out_tok,
        ),
    )


def _build_pp_single_group_fn(cfgs):
    @functools.partial(jax.jit, donate_argnums=(6,))
    def step(cu_q, kv_lens, page_indices, sched, q, kvn, kv_cache):
        head0_arr = jnp.zeros((1,), dtype=jnp.int32)
        o, kvc, _ = rpa_kernel.rpa_kernel(
            cu_q,
            kv_lens,
            page_indices,
            sched,
            q,
            kvn,
            kv_cache,
            None,
            cfgs=cfgs,
            lse_hbm=None,
            cp_rank=None,
            kv_lens_global=None,
            kv_cache_row0=head0_arr,
        )
        return o, kvc

    return step


def _build_pp_layer8_fn(*, blocks: tuple[int, int]):
    """Time all 8 KV groups (16 KV heads) in one jitted layer using pp/rpa.py directly."""

    @functools.partial(jax.jit, donate_argnums=(6,))
    def step(qs, kvns, kv_lens, page_indices, cu_q, dist, kv_cache):
        sched = pprpa.rpa_schedule(
            kv_lens,
            cu_q,
            dist,
            num_q_heads=2 * GQA_G,
            num_kv_heads=2,
            head_dim=HEAD_DIM,
            total_q_tokens=qs[0].shape[1],
            num_page_indices=page_indices.shape[0],
            dtype_q=qs[0].dtype,
            dtype_kv=kv_cache.dtype,
            page_size=PAGE_SIZE,
            sm_scale=SM_SCALE,
            sliding_window=None,
            blocks=blocks,
            skip_zero_roll_stitch=True,
            out_head_norm_eps=RMS_EPS,
            streams_fused=False,
        )
        outs = []
        kvc = kv_cache
        for g in range(8):
            o, kvc = pprpa.rpa_group(
                qs[g],
                kvns[g],
                kvc,
                kv_lens,
                page_indices,
                cu_q,
                dist,
                head0=g * 4,
                num_q_heads=2 * GQA_G,
                sm_scale=SM_SCALE,
                sliding_window=None,
                blocks=blocks,
                skip_zero_roll_stitch=True,
                out_head_norm_eps=RMS_EPS,
                sched=sched,
                streams_fused=False,
            )
            outs.append(o)
        return outs[-1], kvc

    return step


def _build_pp_layer8_fori_fn(*, blocks: tuple[int, int]):
    """Time all 8 KV groups via lax.fori_loop so all 8 groups share one 2.8 MiB IMEM body."""

    @functools.partial(jax.jit, donate_argnums=(6,))
    def step(qs_stacked, kvns_stacked, kv_lens, page_indices, cu_q, dist, kv_cache):
        sched = pprpa.rpa_schedule(
            kv_lens,
            cu_q,
            dist,
            num_q_heads=2 * GQA_G,
            num_kv_heads=2,
            head_dim=HEAD_DIM,
            total_q_tokens=qs_stacked.shape[2],
            num_page_indices=page_indices.shape[0],
            dtype_q=qs_stacked.dtype,
            dtype_kv=kv_cache.dtype,
            page_size=PAGE_SIZE,
            sm_scale=SM_SCALE,
            sliding_window=None,
            blocks=blocks,
            skip_zero_roll_stitch=True,
            out_head_norm_eps=RMS_EPS,
            streams_fused=False,
        )

        def body(g, carry):
            _, kvc = carry
            o, kvc = pprpa.rpa_group(
                qs_stacked[g],
                kvns_stacked[g],
                kvc,
                kv_lens,
                page_indices,
                cu_q,
                dist,
                head0=g * 4,
                num_q_heads=2 * GQA_G,
                sm_scale=SM_SCALE,
                sliding_window=None,
                blocks=blocks,
                skip_zero_roll_stitch=True,
                out_head_norm_eps=RMS_EPS,
                sched=sched,
                streams_fused=False,
            )
            return (o, kvc)

        init_o = jnp.zeros_like(qs_stacked[0])
        return jax.lax.fori_loop(0, 8, body, (init_o, kv_cache))

    return step


def _linear_slope_us_per_1k(
    kv_lens_list: list[int], ms_list: list[float]
) -> tuple[float, float]:
    """Fit ``ms = intercept_ms + (slope_us_per_1k / 1000) * (kv_len / 1024)``."""
    x_k = np.asarray(kv_lens_list, dtype=np.float64) / 1024.0
    y_ms = np.asarray(ms_list, dtype=np.float64)
    if len(x_k) < 2:
        return float("nan"), float("nan")
    slope_ms_per_1k, intercept_ms = np.polyfit(x_k, y_ms, 1)
    return float(slope_ms_per_1k * 1e3), float(intercept_ms)


def main():
    parser = argparse.ArgumentParser(
        description="TPU7x silicon slope benchmark: PP8 prefill RPA vs SPEP/SPTP prefill RPA."
    )
    parser.add_argument(
        "--kv-lens",
        type=int,
        nargs="+",
        default=None,
        help="Prefix KV lengths before new q_len (default: 8k 32k 64k 128k 256k 512k).",
    )
    parser.add_argument(
        "--q-lens",
        type=int,
        nargs="+",
        default=None,
        help="Extend q_len chunk sizes (default: 2048 4096 8192).",
    )
    parser.add_argument(
        "--variants",
        type=str,
        nargs="+",
        default=list(ALL_VARIANTS),
        choices=list(ALL_VARIANTS),
        help="Subset of variants to run.",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast smoke sweep: q_len=8192, kv_lens=[8k, 128k, 512k].",
    )
    args = parser.parse_args()

    kv_lens_sweep = tuple(
        args.kv_lens
        if args.kv_lens is not None
        else (QUICK_KV_LENS if args.quick else DEFAULT_KV_LENS)
    )
    q_lens_sweep = tuple(
        args.q_lens
        if args.q_lens is not None
        else (QUICK_Q_LENS if args.quick else DEFAULT_Q_LENS)
    )
    variants = tuple(args.variants)

    print(f"JAX devices: {jax.devices()} | TPU info: {pltpu.get_tpu_info()}")
    print(
        f"q_lens={q_lens_sweep} | kv_lens={kv_lens_sweep} | warmup={args.warmup} iters={args.iters}"
    )
    print(f"variants={variants}\n", flush=True)

    max_pages = math.ceil((max(kv_lens_sweep) + max(q_lens_sweep)) / PAGE_SIZE) + 2
    need_sptp = any(v.startswith("sptp_") for v in variants)
    need_pp = any(v.startswith("pp_") for v in variants)

    kv_pool_sptp = _make_kv_pool(max_pages, 2, seed=101) if need_sptp else None
    kv_pool_pp = _make_kv_pool(max_pages, KV_HEADS, seed=202) if need_pp else None

    # results[(q_len, variant)] = list of (kv_len, per_2kv_ms, full_layer_ms)
    results: dict[tuple[int, str], list[tuple[int, float, float]]] = {}

    failed = False
    for q_len in q_lens_sweep:
        rng = np.random.default_rng(1000 + q_len)
        q2 = _pack_q(q_len, 2, rng)
        k2_raw, v2_raw = _make_new_kv_raw(q_len, 2, rng)
        kvn2 = sprpa.new_kv(k2_raw, v2_raw, PAGE_SIZE).block_until_ready()

        qs8 = tuple([q2] * 8) if "pp_g2_bkv1024_layer8" in variants else None
        kvns8 = tuple([kvn2] * 8) if "pp_g2_bkv1024_layer8" in variants else None
        qs8_stack = (
            jnp.broadcast_to(q2[None, ...], (8,) + q2.shape).copy().block_until_ready()
            if "pp_g2_bkv1024_layer8_fori" in variants
            else None
        )
        kvns8_stack = (
            jnp.broadcast_to(kvn2[None, ...], (8,) + kvn2.shape)
            .copy()
            .block_until_ready()
            if "pp_g2_bkv1024_layer8_fori" in variants
            else None
        )

        q4 = _pack_q(q_len, 4, rng) if "pp_g4_bkv1024" in variants else None
        kvn4 = (
            sprpa.new_kv(
                *_make_new_kv_raw(q_len, 4, rng), PAGE_SIZE
            ).block_until_ready()
            if "pp_g4_bkv1024" in variants
            else None
        )
        q8 = _pack_q(q_len, 8, rng) if "pp_g8_bkv1024" in variants else None
        kvn8 = (
            sprpa.new_kv(
                *_make_new_kv_raw(q_len, 8, rng), PAGE_SIZE
            ).block_until_ready()
            if "pp_g8_bkv1024" in variants
            else None
        )

        # Build jitted step callables + configs once per q_len so fixed-shape
        # page_indices reuses the compiled TPU executable across all kv_lens.
        num_page_indices = max_pages - 1
        fn_cache: dict[str, tuple] = {}
        for variant in variants:
            try:
                if variant == "sptp_rpa_prepared":
                    fn_cache[variant] = (_build_sptp_prepared_fn(2 * GQA_G), None)
                elif variant == "sptp_kernel_only":
                    cfgs = sprpa.rpa_configs(
                        num_q_heads=2 * GQA_G,
                        num_kv_heads=2,
                        head_dim=HEAD_DIM,
                        total_q_tokens=q_len,
                        num_seqs=1,
                        num_page_indices=num_page_indices,
                        dtype_q=q2.dtype,
                        dtype_kv=kv_pool_sptp.dtype,
                        page_size=PAGE_SIZE,
                        sm_scale=SM_SCALE,
                        sliding_window=None,
                        vmem_limit_bytes=pltpu.get_tpu_info().vmem_capacity_bytes,
                        blocks=(1024, 1024),
                    )
                    fn_cache[variant] = (_build_sptp_kernel_only_fn(cfgs), cfgs)
                elif variant == "pp_g2_bkv1024_layer8":
                    fn_cache[variant] = (_build_pp_layer8_fn(blocks=(1024, 1024)), None)
                elif variant == "pp_g2_bkv1024_layer8_fori":
                    fn_cache[variant] = (
                        _build_pp_layer8_fori_fn(blocks=(1024, 1024)),
                        None,
                    )
                elif variant.startswith("pp_g2_bkv"):
                    kvl = variant.endswith("_kvl")
                    bkv = int(variant.replace("pp_g2_bkv", "").replace("_kvl", ""))
                    cfgs = _make_pp_cfgs(
                        num_q_heads=2 * GQA_G,
                        num_kv_heads=2,
                        q_len=q_len,
                        num_page_indices=num_page_indices,
                        blocks=(1024, bkv),
                        transposed_kv_loop=kvl,
                        transposed_out_tok=True,
                    )
                    fn_cache[variant] = (_build_pp_single_group_fn(cfgs), cfgs)
                elif variant in ("pp_g4_bkv1024", "pp_g8_bkv1024"):
                    hkv_g = 4 if variant == "pp_g4_bkv1024" else 8
                    cfgs = _make_pp_cfgs(
                        num_q_heads=hkv_g * GQA_G,
                        num_kv_heads=hkv_g,
                        q_len=q_len,
                        num_page_indices=num_page_indices,
                        blocks=(1024, 1024),
                        transposed_kv_loop=True,
                        transposed_out_tok=False,
                    )
                    fn_cache[variant] = (_build_pp_single_group_fn(cfgs), cfgs)
            except Exception as exc:
                fn_cache[variant] = (None, exc)

        print("=" * 119)
        print(f"q_len = {q_len}")
        print(
            f"{'kv_len':>8s} | {'variant':25s} | {'1-grp(2KVh) ms':>14s} | "
            f"{'layer(16KVh) ms':>15s} | {'min..max ms':>15s} | {'PP/SPTP':>8s}"
        )
        print("-" * 119, flush=True)

        for kv_len in kv_lens_sweep:
            cu_q, kv_lens, page_indices, dist = _make_meta(kv_len, q_len, max_pages)
            ext_dist = sprpa.extend_distribution(dist)
            sptp_ref_ms = None

            for variant in variants:
                fn, cfgs = fn_cache[variant]
                if fn is None:
                    failed = True
                    msg = str(cfgs).splitlines()[0][:70]
                    print(
                        f"{kv_len:8d} | {variant:25s} | FAILED: {msg}",
                        flush=True,
                    )
                    continue
                try:
                    if variant == "sptp_rpa_prepared":
                        med, lo, hi, kv_pool_sptp = _time_donated(
                            fn,
                            kv_pool_sptp,
                            (q2, k2_raw, v2_raw, kv_lens, page_indices, cu_q, dist),
                            warmup=args.warmup,
                            iters=args.iters,
                        )
                        per2_ms = med
                        layer_ms = med * 8.0
                        sptp_ref_ms = per2_ms

                    elif variant == "sptp_kernel_only":
                        sched = rpa_sched.generate_rpa_metadata(
                            cu_q,
                            kv_lens,
                            ext_dist,
                            cfgs=cfgs,
                            skip_kv_update=False,
                            cp_rank=None,
                            kv_lens_global=None,
                        )
                        med, lo, hi, kv_pool_sptp = _time_donated(
                            fn,
                            kv_pool_sptp,
                            (cu_q, kv_lens, page_indices, sched, q2, kvn2),
                            warmup=args.warmup,
                            iters=args.iters,
                        )
                        per2_ms = med
                        layer_ms = med * 8.0
                        sptp_ref_ms = per2_ms  # strictest pure-kernel reference

                    elif variant == "pp_g2_bkv1024_layer8":
                        med, lo, hi, kv_pool_pp = _time_donated(
                            fn,
                            kv_pool_pp,
                            (qs8, kvns8, kv_lens, page_indices, cu_q, dist),
                            warmup=args.warmup,
                            iters=args.iters,
                        )
                        layer_ms = med
                        per2_ms = med / 8.0

                    elif variant == "pp_g2_bkv1024_layer8_fori":
                        med, lo, hi, kv_pool_pp = _time_donated(
                            fn,
                            kv_pool_pp,
                            (qs8_stack, kvns8_stack, kv_lens, page_indices, cu_q, dist),
                            warmup=args.warmup,
                            iters=args.iters,
                        )
                        layer_ms = med
                        per2_ms = med / 8.0

                    elif variant.startswith("pp_g2_bkv"):
                        sched = rpa_sched.generate_rpa_metadata(
                            cu_q,
                            kv_lens,
                            ext_dist,
                            cfgs=cfgs,
                            skip_kv_update=False,
                            cp_rank=None,
                            kv_lens_global=None,
                        )
                        med, lo, hi, kv_pool_pp = _time_donated(
                            fn,
                            kv_pool_pp,
                            (cu_q, kv_lens, page_indices, sched, q2, kvn2),
                            warmup=args.warmup,
                            iters=args.iters,
                        )
                        per2_ms = med
                        layer_ms = med * 8.0

                    elif variant in ("pp_g4_bkv1024", "pp_g8_bkv1024"):
                        hkv_g = 4 if variant == "pp_g4_bkv1024" else 8
                        qg = q4 if hkv_g == 4 else q8
                        kvng = kvn4 if hkv_g == 4 else kvn8
                        sched = rpa_sched.generate_rpa_metadata(
                            cu_q,
                            kv_lens,
                            ext_dist,
                            cfgs=cfgs,
                            skip_kv_update=False,
                            cp_rank=None,
                            kv_lens_global=None,
                        )
                        med, lo, hi, kv_pool_pp = _time_donated(
                            fn,
                            kv_pool_pp,
                            (cu_q, kv_lens, page_indices, sched, qg, kvng),
                            warmup=args.warmup,
                            iters=args.iters,
                        )
                        layer_ms = med * (KV_HEADS / hkv_g)
                        per2_ms = layer_ms / 8.0

                    results.setdefault((q_len, variant), []).append(
                        (kv_len, per2_ms, layer_ms)
                    )
                    ratio_str = (
                        f"{per2_ms / sptp_ref_ms:7.3f}x"
                        if (sptp_ref_ms and not variant.startswith("sptp_"))
                        else "    ref "
                    )
                    print(
                        f"{kv_len:8d} | {variant:25s} | {per2_ms:14.3f} | "
                        f"{layer_ms:15.3f} | {lo:6.2f}..{hi:<7.2f} | {ratio_str}",
                        flush=True,
                    )
                except Exception as exc:
                    failed = True
                    msg = str(exc).splitlines()[0][:70]
                    print(
                        f"{kv_len:8d} | {variant:25s} | FAILED: {msg}",
                        flush=True,
                    )
                    fn_cache[variant] = (None, exc)
            print("-" * 119, flush=True)

    # Final linear slope summary table per q_len.
    print("\n" + "=" * 119)
    print("LINEAR SLOPE SUMMARY (ms = intercept + slope_us_per_1k * (kv_len / 1024))")
    print(
        f"{'q_len':>6s} | {'variant':25s} | {'2KVh slope (us/1k)':>18s} | "
        f"{'16KVh slope (us/1k)':>19s} | {'2KVh intercept ms':>17s} | {'slope PP/SPTP':>13s}"
    )
    print("-" * 119)
    for q_len in q_lens_sweep:
        sptp_slope = None
        for ref_name in ("sptp_kernel_only", "sptp_rpa_prepared"):
            pts = results.get((q_len, ref_name), [])
            if len(pts) >= 2:
                sptp_slope, _ = _linear_slope_us_per_1k(
                    [p[0] for p in pts], [p[1] for p in pts]
                )
                break
        for variant in variants:
            pts = results.get((q_len, variant), [])
            if len(pts) < 2:
                continue
            s2, ic2 = _linear_slope_us_per_1k([p[0] for p in pts], [p[1] for p in pts])
            s16, _ = _linear_slope_us_per_1k([p[0] for p in pts], [p[2] for p in pts])
            ratio_s = (
                f"{s2 / sptp_slope:12.3f}x"
                if (sptp_slope and not variant.startswith("sptp_"))
                else "          ref"
            )
            print(
                f"{q_len:6d} | {variant:25s} | {s2:18.3f} | "
                f"{s16:19.3f} | {ic2:17.3f} | {ratio_s}"
            )
        print("-" * 119)

    if failed:
        raise SystemExit("Incomplete RPA sweep. See FAILED rows above.")


if __name__ == "__main__":
    main()
