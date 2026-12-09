#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""TPU7x (Ghostfish) SparseCore + TensorCore silicon microbenchmark suite for MiniMax-H3.

Measures the exact hardware quantities needed before landing a 50-layer
persistent TC+SC megakernel rewrite on TPU7x:

1. ``core_bridge``:
   - One-shot and 50-layer persistent ``VMEM_SHARED (SPMEM) -> pltpu.VMEM @ tc_mesh``
     Core-Bridge ``dma.general`` bandwidth (GB/s) vs baseline TC ``HBM -> VMEM``.
   - Tests whether persistent mutable ``VMEM @ tc_mesh`` double buffers survive
     MSA + ``_scheduling_group_id`` on TPU7x (``SupportsScVmemStream=False``).

2. ``lockstep``:
   - 50-layer persistent lockstep TC + Dual-SC
     (``[ScalarSubcoreMesh(2), VectorSubcoreMesh(2, 16)]``) handshake using
     ``jax.new_ref(..., memory_space=pltpu.HBM)``, ``_unsafe_no_write_effect=True``,
     SCS fan-out (TC -> SCS1 -> 16 TEC1 -> TC), and ``skip_device_barrier=True`` on TC.
   - Shared HBM0 contention matrix comparing TC Phase A/C (HBM-heavy) vs Phase B
     (MXU-heavy / 94% HBM-idle) with SC1 idle vs SC1 streaming HBM reads.

3. ``fp8_wire``:
   - 16-TEC deterministic RTNE FP8 quant/pack/unpack (power-of-two absmax scaling,
     ``[-448, 448]`` saturation, compressed ``bitcast`` pack, push-stream fence).
   - On multi-chip hosts (4 or 8 TCs), runs live ``ScalarSubcoreMesh`` ICI A/B:
     unpaced ``(me + offset) % P`` BF16 vs physical 2x2 XOR waves (BF16 vs FP8-wire).

4. ``sparse_compact``:
   - 32-TEC SubBlock-75% block-index compaction (``plsc.store_compressed`` +
     ``plsc.all_reduce_population_count``) at H3's exact ``590`` K64-block grid.
   - Direct crossover benchmark on TPU7x: TC 4-deep async contiguous ``16 KiB`` K64
     HBM->VMEM DMA ring vs 32-TEC SC ``pl.Indirect(16)`` gather.

Usage (on a TPU7x host):
  # Standalone JAX backend (single-chip or multi-chip):
  LIBTPU_INIT_ARGS="--xla_mosaic_unsafe_allow_multicore_remote_dma=true \
    --xla_tpu_use_tc_device_shape_on_sc=true \
    --xla_tpu_enable_concurrent_sparse_core_offloading=true \
    --xla_tpu_dvfs_p_state=7" \
    python3 benchmark/tpu/diffusion/minimax_h3_sc_probes.py --backend jax --probe all

  # TorchTPU backend (via sglang_tpu.pallas_jax_op / torch.tpu.pallas.jax_op):
  python3 benchmark/tpu/diffusion/minimax_h3_sc_probes.py --backend torchtpu --probe all
"""

from __future__ import annotations

import argparse
import functools
import inspect
import json
import os
import statistics
import time
from typing import Any

import numpy as np

# Physical 2x2 Ghostfish (4-chip, 8-TC) XOR peer wave schedule:
# TorchTPU host ranks follow Gray-code physical order [0, 1, 4, 5, 6, 7, 2, 3].
# Wave 0 = D2D sibling (^1); waves 1..4 = balanced 4 X + 4 Y links; waves 5..6 = diagonals.
XOR_PEERS_4C: tuple[tuple[int, ...], ...] = (
    (1, 6, 7, 2, 3, 4, 5),
    (0, 3, 2, 7, 6, 5, 4),
    (3, 4, 5, 0, 1, 6, 7),
    (2, 1, 0, 5, 4, 7, 6),
    (5, 2, 3, 6, 7, 0, 1),
    (4, 7, 6, 3, 2, 1, 0),
    (7, 0, 1, 4, 5, 2, 3),
    (6, 5, 4, 1, 0, 3, 2),
)

XOR_PEERS_2C: tuple[tuple[int, ...], ...] = (
    (1, 2, 3),
    (0, 3, 2),
    (3, 0, 1),
    (2, 1, 0),
)

REQUIRED_COMPILER_OPTIONS: dict[str, str] = {
    "xla_mosaic_unsafe_allow_multicore_remote_dma": "true",
    "xla_tpu_use_tc_device_shape_on_sc": "true",
    "xla_tpu_enable_concurrent_sparse_core_offloading": "true",
}

FP8_E4M3_MAX = 448.0


def _import_jax_pallas():
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental import xla_metadata
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental.pallas import tpu_sc as plsc

    return jax, jnp, lax, pl, pltpu, plsc, xla_metadata


def _sc_info(plsc):
    """Return (num_cores, num_subcores, num_lanes) for the active TPU."""
    info = plsc.get_sparse_core_info()
    return info.num_cores, info.num_subcores, info.num_lanes


def _make_sc_push_helpers(pltpu):
    """Version-safe SparseCore VMEM -> HBM push stream helpers (JAX >= 0.12 vs older)."""
    has_src_sem = "src_sem" in inspect.signature(pltpu.make_async_copy).parameters

    def push_copy(src_ref, dst_ref, sem, **kwargs):
        if has_src_sem:
            return pltpu.make_async_copy(
                src_ref, dst_ref, sem=None, src_sem=sem, **kwargs
            )
        return pltpu.make_async_copy(src_ref, dst_ref, sem, **kwargs)

    def fence_readback(hbm_slice, vmem_slice, sem, **kwargs):
        if not has_src_sem:
            rb = pltpu.make_async_copy(hbm_slice, vmem_slice, sem, **kwargs)
            rb.start()
            rb.wait()

    return push_copy, fence_readback


def _bitcast_has_dim(pltpu) -> bool:
    return "dim" in inspect.signature(pltpu.bitcast).parameters


def _pow2_scale_from_amax(amax, jnp, lax):
    """Exact power-of-two scale ``2^ceil(log2(amax / 448))`` (1.0 for zeros)."""
    ratio = jnp.maximum(amax / jnp.float32(FP8_E4M3_MAX), jnp.float32(2.0**-120))
    bits = lax.bitcast_convert_type(ratio, jnp.int32)
    exp_bits = (bits + jnp.int32(0x007FFFFF)) & jnp.int32(0x7F800000)
    scale = lax.bitcast_convert_type(exp_bits, jnp.float32)
    inv_bits = (jnp.int32(254) << 23) - exp_bits
    inv_scale = lax.bitcast_convert_type(inv_bits, jnp.float32)
    is_zero = amax == jnp.float32(0.0)
    return (
        jnp.where(is_zero, jnp.float32(1.0), scale),
        jnp.where(is_zero, jnp.float32(1.0), inv_scale),
    )


def _time_fn(fn, args, *, backend: str, warmup: int, iters: int):
    """Run warmup + timed iterations and return (median_ms, p90_ms, last_out)."""
    if backend == "torchtpu":
        import torch

        def sync(_):
            torch.tpu.synchronize()

    else:
        import jax

        def sync(x):
            jax.block_until_ready(x)

    out = None
    for _ in range(warmup):
        out = fn(*args)
        sync(out)

    samples_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn(*args)
        sync(out)
        samples_ms.append((time.perf_counter() - t0) * 1e3)
    samples_ms.sort()
    p90 = samples_ms[min(len(samples_ms) - 1, int(0.9 * len(samples_ms)))]
    return statistics.median(samples_ms), p90, out


def _compile_and_wrap(fn, name: str, *, backend: str, compiler_options: dict[str, str]):
    """Compile a JAX function via JAX JIT or TorchTPU ``cpu_export_jax_op``."""
    import jax

    if backend == "jax":
        bool_opts = {
            k: (True if v == "true" else False if v == "false" else v)
            for k, v in compiler_options.items()
        }
        return jax.jit(fn, compiler_options=bool_opts)

    import torch
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    op = cpu_export_jax_op(f"h3_sc_probe::{name}", fn)

    def wrapped(*torch_args):
        with torch.tpu.compiler.custom_compiler_options(compiler_options):
            return op(*torch_args)

    return wrapped


def _to_backend_array(arr_np: np.ndarray, *, backend: str, dtype_name: str):
    if backend == "torchtpu":
        import torch

        dtype = getattr(torch, dtype_name)
        return torch.from_numpy(arr_np).to(dtype=dtype, device="tpu")
    import jax.numpy as jnp

    dtype = getattr(jnp, dtype_name)
    return jnp.asarray(arr_np, dtype=dtype)


def _to_numpy(arr, *, backend: str) -> np.ndarray:
    if backend == "torchtpu":
        import torch

        t = arr.detach().cpu()
        if t.dtype == torch.bfloat16:
            return t.float().numpy()
        return t.numpy()
    return np.asarray(arr, dtype=np.float32)


# ---------------------------------------------------------------------------
# Probe 1: Core-Bridge dma.general Bandwidth & Persistent MSA VMEM @ tc_mesh
# ---------------------------------------------------------------------------


def run_probe_core_bridge(
    *,
    backend: str,
    rows: int = 2048,
    cols: int = 128,
    layers: int = 50,
    warmup: int = 3,
    iters: int = 15,
) -> dict[str, Any]:
    """Measure one-shot and persistent 50-layer Core-Bridge DMA bandwidth on TPU7x."""
    jax, jnp, lax, pl, pltpu, plsc, xla_metadata = _import_jax_pallas()
    tc_mesh = pltpu.TensorCoreMesh(axis_name="tc", num_cores=1)
    scs_mesh = plsc.ScalarSubcoreMesh(axis_name="sc", num_cores=1)
    tile_bytes = rows * cols * 2  # bf16
    results: dict[str, Any] = {
        "probe": "core_bridge",
        "shape": [rows, cols],
        "tile_kib": tile_bytes / 1024.0,
        "layers": layers,
    }

    # Baseline: TC direct HBM -> TC VMEM (L iterations inside one kernel)
    def tc_hbm_baseline(x: jax.Array) -> jax.Array:
        def tc_body(x_ref, out_ref, vmem_buf, dma_sem):
            def step(_, __):
                pltpu.async_copy(x_ref, vmem_buf, dma_sem).wait()
                return None

            lax.fori_loop(0, layers, step, None)
            vmem_buf[...] = (vmem_buf[...].astype(jnp.float32) + 1.0).astype(
                jnp.bfloat16
            )
            pltpu.async_copy(vmem_buf, out_ref, dma_sem).wait()

        return pl.kernel(
            tc_body,
            out_type=jax.ShapeDtypeStruct(x.shape, x.dtype),
            mesh=tc_mesh,
            scratch_types=[
                pltpu.VMEM(x.shape, x.dtype),
                pltpu.SemaphoreType.DMA(()),
            ],
            name=f"probe_tc_hbm_r{rows}_L{layers}",
        )(x)

    # Variant 1A: One-shot SC VMEM_SHARED -> pltpu.VMEM @ tc_mesh
    def sc_core_bridge_oneshot(x: jax.Array) -> jax.Array:
        def sc_fn(x_ref, out_tc_vmem, tc_sem, sc_sem, spmem_buf):
            pltpu.sync_copy(x_ref, spmem_buf)
            pltpu.async_remote_copy(
                spmem_buf, out_tc_vmem, sc_sem, tc_sem, device_id={"tc": 0}
            ).wait_send()

        def tc_fn(x_ref, out_tc_vmem, tc_sem, out_ref, out_vmem, local_sem):
            pltpu.make_async_copy(x_ref, out_tc_vmem, tc_sem).wait()
            out_vmem[...] = (out_tc_vmem[...].astype(jnp.float32) + 1.0).astype(
                jnp.bfloat16
            )
            pltpu.async_copy(out_vmem, out_ref, local_sem).wait()

        x_ref = jax.new_ref(x)
        tc_vmem, tc_sem = pl.kernel(
            sc_fn,
            mesh=scs_mesh,
            out_type=(
                pltpu.VMEM(x.shape, x.dtype) @ tc_mesh,
                pltpu.SemaphoreType.DMA(()) @ tc_mesh,
            ),
            scratch_types=[
                pltpu.SemaphoreType.DMA(()),
                pltpu.VMEM_SHARED(x.shape, x.dtype),
            ],
            name=f"probe_cb_oneshot_sc_r{rows}",
        )(x_ref)
        tc_vmem_ref = jax.new_ref(tc_vmem, memory_space=pltpu.VMEM @ tc_mesh)
        tc_sem_ref = jax.new_ref(tc_sem, memory_space=pltpu.SEMAPHORE @ tc_mesh)
        return pl.kernel(
            tc_fn,
            mesh=tc_mesh,
            out_type=jax.ShapeDtypeStruct(x.shape, x.dtype),
            scratch_types=[
                pltpu.VMEM(x.shape, x.dtype),
                pltpu.SemaphoreType.DMA(()),
            ],
            name=f"probe_cb_oneshot_tc_r{rows}",
        )(x_ref, tc_vmem_ref, tc_sem_ref)

    # Variant 1B: 50-layer persistent double-buffered Core-Bridge under _scheduling_group_id
    def sc_core_bridge_persistent(x: jax.Array) -> jax.Array:
        tc_vmem_buf = pl.kernel(
            lambda *_: None,
            mesh=tc_mesh,
            out_type=pltpu.VMEM((2, rows, cols), x.dtype) @ tc_mesh,
            name="alloc_cb_vmem",
        )()
        tc_dma_sem = pl.kernel(
            lambda *_: None,
            mesh=tc_mesh,
            out_type=pltpu.SemaphoreType.DMA((2,)) @ tc_mesh,
            name="alloc_cb_tc_dma_sem",
        )()
        sc_free_sem = pl.kernel(
            lambda *_: None,
            mesh=scs_mesh,
            out_type=pltpu.SemaphoreType.REGULAR((2,)) @ scs_mesh,
            name="alloc_cb_sc_free_sem",
        )()

        tc_vmem_ref = jax.new_ref(tc_vmem_buf, memory_space=pltpu.VMEM @ tc_mesh)
        tc_dma_ref = jax.new_ref(tc_dma_sem, memory_space=pltpu.SEMAPHORE @ tc_mesh)
        sc_free_ref = jax.new_ref(sc_free_sem, memory_space=pltpu.SEMAPHORE @ scs_mesh)
        x_hbm = pltpu.with_memory_space_constraint(x, pltpu.HBM)

        def sc_body(x_ref, tc_vmem, tc_sem, sc_free, dummy_out, sc_dma_sem, spmem_buf):
            del dummy_out
            pltpu.sync_copy(x_ref, spmem_buf)

            def step(i, _):
                slot = i % 2
                pl.when(i >= 2)(
                    lambda: pl.semaphore_wait(
                        sc_free.at[slot], 1, _unsafe_no_write_effect=True
                    )
                )
                pltpu.async_remote_copy(
                    spmem_buf,
                    tc_vmem.at[slot],
                    sc_dma_sem.at[slot],
                    tc_sem.at[slot],
                    device_id={"tc": 0},
                    _unsafe_no_write_effect=True,
                ).wait_send()
                return None

            lax.fori_loop(0, layers, step, None)

        def tc_body(x_ref, tc_vmem, tc_sem, sc_free, out_ref, out_vmem, local_sem):
            def step(i, _):
                slot = i % 2
                pltpu.make_async_copy(
                    x_ref,
                    tc_vmem.at[slot],
                    tc_sem.at[slot],
                    _unsafe_no_write_effect=True,
                ).wait()
                pl.when(i + 2 < layers)(
                    lambda: pl.semaphore_signal(
                        sc_free.at[slot],
                        1,
                        device_id={"sc": 0},
                        _unsafe_no_write_effect=True,
                    )
                )
                return None

            lax.fori_loop(0, layers, step, None)
            last = (layers - 1) % 2
            out_vmem[...] = (tc_vmem[last].astype(jnp.float32) + 1.0).astype(
                jnp.bfloat16
            )
            pltpu.async_copy(out_vmem, out_ref, local_sem).wait()

        sc_cost = pl.CostEstimate(
            flops=0, bytes_accessed=layers * tile_bytes, transcendentals=0
        )
        tc_cost = pl.CostEstimate(
            flops=0, bytes_accessed=layers * tile_bytes, transcendentals=0
        )

        with xla_metadata.set_xla_metadata(_scheduling_group_id="1"):
            _ = pl.kernel(
                sc_body,
                mesh=scs_mesh,
                out_type=jax.ShapeDtypeStruct((16,), jnp.int32),
                scratch_types=[
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.VMEM_SHARED(x.shape, x.dtype),
                ],
                cost_estimate=sc_cost,
                compiler_params=pltpu.CompilerParams(
                    has_side_effects=True, use_tc_tiling_on_sc=True
                ),
                name=f"probe_cb_persist_sc_r{rows}_L{layers}",
            )(x_hbm, tc_vmem_ref, tc_dma_ref, sc_free_ref)

        with xla_metadata.set_xla_metadata(_scheduling_group_id="1"):
            return pl.kernel(
                tc_body,
                mesh=tc_mesh,
                out_type=jax.ShapeDtypeStruct(x.shape, x.dtype),
                scratch_types=[
                    pltpu.VMEM(x.shape, x.dtype),
                    pltpu.SemaphoreType.DMA(()),
                ],
                cost_estimate=tc_cost,
                compiler_params=pltpu.CompilerParams(skip_device_barrier=True),
                name=f"probe_cb_persist_tc_r{rows}_L{layers}",
            )(x_hbm, tc_vmem_ref, tc_dma_ref, sc_free_ref)

    rng = np.random.default_rng(0)
    x_np = rng.standard_normal((rows, cols)).astype(np.float32)
    x_dev = _to_backend_array(x_np, backend=backend, dtype_name="bfloat16")
    want = x_np + 1.0

    fn_base = _compile_and_wrap(
        tc_hbm_baseline,
        "cb_tc_hbm",
        backend=backend,
        compiler_options=REQUIRED_COMPILER_OPTIONS,
    )
    med_ms, p90_ms, out = _time_fn(
        fn_base, (x_dev,), backend=backend, warmup=warmup, iters=iters
    )
    results["tc_hbm_baseline"] = {
        "median_ms": round(med_ms, 4),
        "p90_ms": round(p90_ms, 4),
        "us_per_tile": round(med_ms * 1e3 / layers, 2),
        "gbps": round((layers * tile_bytes) / (med_ms * 1e-3) / 1e9, 1),
        "max_err": float(np.max(np.abs(_to_numpy(out, backend=backend) - want))),
    }

    try:
        fn_1s = _compile_and_wrap(
            sc_core_bridge_oneshot,
            "cb_oneshot",
            backend=backend,
            compiler_options=REQUIRED_COMPILER_OPTIONS,
        )
        med_ms, p90_ms, out = _time_fn(
            fn_1s, (x_dev,), backend=backend, warmup=warmup, iters=iters
        )
        results["core_bridge_oneshot"] = {
            "status": "PASS",
            "median_us": round(med_ms * 1e3, 2),
            "p90_us": round(p90_ms * 1e3, 2),
            "eff_gbps_incl_launch": round(tile_bytes / (med_ms * 1e-3) / 1e9, 1),
            "max_err": float(np.max(np.abs(_to_numpy(out, backend=backend) - want))),
        }
    except Exception as exc:  # noqa: BLE001
        results["core_bridge_oneshot"] = {"status": "FAIL", "error": repr(exc)}

    try:
        fn_p = _compile_and_wrap(
            sc_core_bridge_persistent,
            "cb_persistent",
            backend=backend,
            compiler_options=REQUIRED_COMPILER_OPTIONS,
        )
        med_ms, p90_ms, out = _time_fn(
            fn_p, (x_dev,), backend=backend, warmup=warmup, iters=iters
        )
        results["core_bridge_persistent_50L"] = {
            "status": "PASS",
            "median_ms": round(med_ms, 4),
            "p90_ms": round(p90_ms, 4),
            "us_per_tile": round(med_ms * 1e3 / layers, 2),
            "sustained_gbps": round((layers * tile_bytes) / (med_ms * 1e-3) / 1e9, 1),
            "max_err": float(np.max(np.abs(_to_numpy(out, backend=backend) - want))),
        }
    except Exception as exc:  # noqa: BLE001
        results["core_bridge_persistent_50L"] = {"status": "FAIL", "error": repr(exc)}

    return results


# ---------------------------------------------------------------------------
# Probe 2: Persistent 50-Layer TC + Dual-SC [SCS, TEC] Lockstep & HBM0 Matrix
# ---------------------------------------------------------------------------


def run_probe_lockstep(
    *,
    backend: str,
    layers: int = 50,
    slab_cols: int = 6144,  # 16 TECs * 384 (exact 128-lane TC-tiled alignment!)
    table_rows: int = 16,
    warmup: int = 3,
    iters: int = 15,
) -> dict[str, Any]:
    """Benchmark 50-layer TC + Dual-SC [scs, tec] lockstep sflag sync & HBM0 contention."""
    jax, jnp, lax, pl, pltpu, plsc, xla_metadata = _import_jax_pallas()
    num_sc, num_subcores, _ = _sc_info(plsc)
    push_copy, fence_readback = _make_sc_push_helpers(pltpu)

    cols_per_tec = slab_cols // num_subcores
    if slab_cols % num_subcores != 0 or cols_per_tec % 128 != 0:
        raise ValueError(
            f"slab_cols ({slab_cols}) must be a multiple of {num_subcores * 128}"
        )

    tc_mesh = pltpu.TensorCoreMesh(axis_name="tc", num_cores=1)
    scs_mesh = plsc.ScalarSubcoreMesh(axis_name="sc_core", num_cores=num_sc)
    tec_mesh = plsc.VectorSubcoreMesh(
        core_axis_name="sc_core",
        subcore_axis_name="subcore",
        num_cores=num_sc,
        num_subcores=num_subcores,
    )

    def persistent_lockstep(src_tables: jax.Array, tc_x: jax.Array) -> jax.Array:
        tc_to_scs = pl.kernel(
            lambda *_: None,
            mesh=scs_mesh,
            out_type=pltpu.SemaphoreType.REGULAR((2,)) @ scs_mesh,
            name="alloc_tc_to_scs",
        )()
        scs_to_tc = pl.kernel(
            lambda *_: None,
            mesh=tc_mesh,
            out_type=pltpu.SemaphoreType.REGULAR((2,)) @ tc_mesh,
            name="alloc_scs_to_tc",
        )()

        s_tc_to_scs = jax.new_ref(tc_to_scs, memory_space=pltpu.SEMAPHORE @ scs_mesh)
        s_scs_to_tc = jax.new_ref(scs_to_tc, memory_space=pltpu.SEMAPHORE @ tc_mesh)

        shared_arr = pltpu.with_memory_space_constraint(
            lax.empty((2, table_rows, slab_cols), jnp.bfloat16), pltpu.HBM
        )
        shared_ref = jax.new_ref(shared_arr, memory_space=pltpu.HBM)
        src_hbm = pltpu.with_memory_space_constraint(src_tables, pltpu.HBM)
        tc_x_hbm = pltpu.with_memory_space_constraint(tc_x, pltpu.HBM)

        def scs_body(
            src_r,
            sh_r,
            sem_from_tc,
            sem_to_tc,
            dummy_out,
            scs_to_tec_sem,
            tec_to_scs_sem,
            tec_in_vmem,
            tec_dma_sem,
        ):
            del src_r, sh_r, dummy_out, tec_in_vmem, tec_dma_sem
            sc_id = lax.axis_index("sc_core")

            @pl.when(sc_id == (num_sc - 1))
            def _sc1_coordinator():
                def step(layer, _):
                    p = layer % 2
                    pl.semaphore_wait(
                        sem_from_tc.at[p], 1, _unsafe_no_write_effect=True
                    )
                    for tid in range(num_subcores):
                        pl.semaphore_signal(
                            scs_to_tec_sem.at[p],
                            1,
                            device_id={"sc_core": sc_id, "subcore": tid},
                        )
                    pl.semaphore_wait(tec_to_scs_sem.at[p], num_subcores)
                    pl.semaphore_signal(
                        sem_to_tc.at[p],
                        1,
                        device_id={"tc": 0},
                        _unsafe_no_write_effect=True,
                    )
                    return None

                lax.fori_loop(0, layers, step, None)

        def tec_body(
            src_r,
            sh_r,
            sem_from_tc,
            sem_to_tc,
            dummy_out,
            scs_to_tec_sem,
            tec_to_scs_sem,
            tec_in_vmem,
            tec_dma_sem,
        ):
            del sem_from_tc, sem_to_tc, dummy_out
            sc_id = lax.axis_index("sc_core")
            tid = lax.axis_index("subcore")

            @pl.when(sc_id == (num_sc - 1))
            def _sc1_worker():
                cs = pl.ds(tid * cols_per_tec, cols_per_tec)

                def step(layer, _):
                    p = layer % 2
                    pl.semaphore_wait(scs_to_tec_sem.at[p], 1)
                    rd = pltpu.make_async_copy(
                        src_r.at[layer, :, cs], tec_in_vmem, tec_dma_sem.at[0]
                    )
                    rd.start()
                    rd.wait()
                    for r0 in range(0, table_rows, 8):
                        for c0 in range(0, cols_per_tec, 128):
                            rs = pl.ds(r0, 8)
                            cl = pl.ds(c0, 128)
                            tec_in_vmem[rs, cl] = (
                                tec_in_vmem[rs, cl].astype(jnp.float32)
                                + jnp.float32(0.5)
                            ).astype(jnp.bfloat16)
                    wr = push_copy(
                        tec_in_vmem,
                        sh_r.at[p, :, cs],
                        tec_dma_sem.at[1],
                        _unsafe_no_write_effect=True,
                    )
                    wr.start()
                    wr.wait()
                    fence_readback(
                        sh_r.at[p, pl.ds(0, 8), pl.ds(tid * cols_per_tec, 128)],
                        tec_in_vmem.at[pl.ds(0, 8), pl.ds(0, 128)],
                        tec_dma_sem.at[0],
                    )
                    pl.semaphore_signal(
                        tec_to_scs_sem.at[p], 1, device_id={"sc_core": sc_id}
                    )
                    return None

                lax.fori_loop(0, layers, step, None)

        def tc_body(
            x_r, sh_r, sem_to_scs, sem_from_scs, out_r, tc_vmem, acc_vmem, dma_sem
        ):
            pltpu.async_copy(x_r, acc_vmem, dma_sem.at[0]).wait()

            def step(layer, _):
                p = layer % 2
                pl.semaphore_signal(
                    sem_to_scs.at[p],
                    1,
                    device_id={"sc_core": num_sc - 1},
                    _unsafe_no_write_effect=True,
                )
                pl.semaphore_wait(
                    sem_from_scs.at[p], 1, _unsafe_no_write_effect=True
                )
                pltpu.async_copy(
                    sh_r.at[p], tc_vmem, dma_sem.at[1], _unsafe_no_write_effect=True
                ).wait()
                acc_vmem[...] = (
                    acc_vmem[...].astype(jnp.float32)
                    + tc_vmem[...].astype(jnp.float32)
                ).astype(jnp.bfloat16)
                return None

            lax.fori_loop(0, layers, step, None)
            pltpu.async_copy(acc_vmem, out_r, dma_sem.at[0]).wait()

        bytes_total = layers * table_rows * slab_cols * 2 * 2
        sc_cost = pl.CostEstimate(
            flops=0, bytes_accessed=bytes_total, transcendentals=0
        )
        tc_cost = pl.CostEstimate(
            flops=0, bytes_accessed=bytes_total, transcendentals=0
        )

        with xla_metadata.set_xla_metadata(_scheduling_group_id="1"):
            _ = pl.kernel(
                body=[scs_body, tec_body],
                mesh=[scs_mesh, tec_mesh],
                out_type=jax.ShapeDtypeStruct((16,), jnp.int32),
                scratch_types=[
                    pltpu.SemaphoreType.REGULAR((2,)) @ tec_mesh,
                    pltpu.SemaphoreType.REGULAR((2,)) @ scs_mesh,
                    pltpu.VMEM((table_rows, cols_per_tec), jnp.bfloat16) @ tec_mesh,
                    pltpu.SemaphoreType.DMA((2,)) @ tec_mesh,
                ],
                cost_estimate=sc_cost,
                compiler_params=pltpu.CompilerParams(
                    has_side_effects=True, use_tc_tiling_on_sc=True
                ),
                name=f"probe_lockstep_dual_sc_L{layers}",
            )(src_hbm, shared_ref, s_tc_to_scs, s_scs_to_tc)

        with xla_metadata.set_xla_metadata(_scheduling_group_id="1"):
            return pl.kernel(
                tc_body,
                mesh=tc_mesh,
                out_type=jax.ShapeDtypeStruct(tc_x.shape, tc_x.dtype),
                scratch_types=[
                    pltpu.VMEM((table_rows, slab_cols), jnp.bfloat16),
                    pltpu.VMEM((table_rows, slab_cols), jnp.bfloat16),
                    pltpu.SemaphoreType.DMA((2,)),
                ],
                cost_estimate=tc_cost,
                compiler_params=pltpu.CompilerParams(skip_device_barrier=True),
                name=f"probe_lockstep_tc_L{layers}",
            )(tc_x_hbm, shared_ref, s_tc_to_scs, s_scs_to_tc)

    # Variant 2B: Shared HBM0 contention matrix (Phase A/C HBM-heavy vs Phase B MXU-heavy)
    def make_hbm_contention_fn(*, tc_mxu_repeats: int, with_sc_stream: bool):
        # 4 MiB TC weight tiles (1024 x 2048 bf16) streamed 32x with double buffering.
        # When tc_mxu_repeats=1: HBM-heavy (Phase A/C proxy).
        # When tc_mxu_repeats=12: MXU-heavy / HBM-idle (Phase B proxy).
        sc_tiles = 32
        tc_tiles = 32

        def fn(tc_a: jax.Array, tc_w: jax.Array, sc_src: jax.Array) -> jax.Array:
            sc_hbm = pltpu.with_memory_space_constraint(sc_src, pltpu.HBM)

            if with_sc_stream:
                sc_single_mesh = plsc.ScalarSubcoreMesh(axis_name="sc", num_cores=1)

                def sc_stream_body(src_r, dummy_out, spmem_buf, dma_sem):
                    del dummy_out

                    def step(i, _):
                        slot = i % 2
                        pltpu.async_copy(
                            src_r.at[i % src_r.shape[0]],
                            spmem_buf.at[slot],
                            dma_sem.at[slot],
                        ).wait()
                        return None

                    lax.fori_loop(0, sc_tiles, step, None)

                sc_bytes = sc_tiles * sc_src.shape[1] * sc_src.shape[2] * 2
                with xla_metadata.set_xla_metadata(_scheduling_group_id="2"):
                    _ = pl.kernel(
                        sc_stream_body,
                        mesh=sc_single_mesh,
                        out_type=jax.ShapeDtypeStruct((16,), jnp.int32),
                        scratch_types=[
                            pltpu.VMEM_SHARED(
                                (2, sc_src.shape[1], sc_src.shape[2]), jnp.bfloat16
                            ),
                            pltpu.SemaphoreType.DMA((2,)),
                        ],
                        cost_estimate=pl.CostEstimate(
                            flops=0, bytes_accessed=sc_bytes, transcendentals=0
                        ),
                        compiler_params=pltpu.CompilerParams(
                            has_side_effects=True, use_tc_tiling_on_sc=True
                        ),
                        name=f"probe_sc_hbm_bg_r{tc_mxu_repeats}",
                    )(sc_hbm)

            def tc_work_body(a_r, w_r, out_r, a_vmem, w_vmem, acc_vmem, dma_sem):
                pltpu.async_copy(a_r, a_vmem, dma_sem.at[0]).wait()
                acc_vmem[...] = jnp.zeros(acc_vmem.shape, jnp.float32)
                pltpu.make_async_copy(w_r.at[0], w_vmem.at[0], dma_sem.at[0]).start()

                def step(i, _):
                    slot = i % 2
                    nxt = i + 1
                    nxt_slot = nxt % 2
                    pltpu.make_async_copy(
                        w_r.at[i % w_r.shape[0]], w_vmem.at[slot], dma_sem.at[slot]
                    ).wait()
                    pl.when(nxt < tc_tiles)(
                        lambda: pltpu.make_async_copy(
                            w_r.at[nxt % w_r.shape[0]],
                            w_vmem.at[nxt_slot],
                            dma_sem.at[nxt_slot],
                        ).start()
                    )
                    for _ in range(tc_mxu_repeats):
                        acc_vmem[...] = acc_vmem[...] + jnp.dot(
                            a_vmem[...],
                            w_vmem[slot],
                            preferred_element_type=jnp.float32,
                        )
                    return None

                lax.fori_loop(0, tc_tiles, step, None)
                rs = pl.ds(0, tc_a.shape[0])
                w_vmem[0, rs, :] = acc_vmem[...].astype(jnp.bfloat16)
                pltpu.async_copy(w_vmem.at[0, rs, :], out_r, dma_sem.at[0]).wait()

            tc_flops = (
                32
                * tc_mxu_repeats
                * 2
                * tc_a.shape[0]
                * tc_a.shape[1]
                * tc_w.shape[2]
            )
            with xla_metadata.set_xla_metadata(_scheduling_group_id="2"):
                return pl.kernel(
                    tc_work_body,
                    mesh=tc_mesh,
                    out_type=jax.ShapeDtypeStruct(
                        (tc_a.shape[0], tc_w.shape[2]), jnp.bfloat16
                    ),
                    scratch_types=[
                        pltpu.VMEM(tc_a.shape, jnp.bfloat16),
                        pltpu.VMEM((2, tc_w.shape[1], tc_w.shape[2]), jnp.bfloat16),
                        pltpu.VMEM((tc_a.shape[0], tc_w.shape[2]), jnp.float32),
                        pltpu.SemaphoreType.DMA((2,)),
                    ],
                    cost_estimate=pl.CostEstimate(
                        flops=tc_flops,
                        bytes_accessed=32 * tc_w.shape[1] * tc_w.shape[2] * 2,
                        transcendentals=0,
                    ),
                    compiler_params=pltpu.CompilerParams(skip_device_barrier=True),
                    name=f"probe_tc_hbm_fg_r{tc_mxu_repeats}_sc{int(with_sc_stream)}",
                )(tc_a, tc_w)

        return fn

    rng = np.random.default_rng(1)
    src_np = (rng.standard_normal((layers, table_rows, slab_cols)) * 0.1).astype(
        np.float32
    )
    x_np = np.zeros((table_rows, slab_cols), dtype=np.float32)
    src_dev = _to_backend_array(src_np, backend=backend, dtype_name="bfloat16")
    x_dev = _to_backend_array(x_np, backend=backend, dtype_name="bfloat16")

    out_summary: dict[str, Any] = {
        "probe": "lockstep",
        "layers": layers,
        "slab_shape": [table_rows, slab_cols],
        "num_sc": num_sc,
        "num_subcores": num_subcores,
    }
    try:
        fn = _compile_and_wrap(
            persistent_lockstep,
            "lockstep_50L",
            backend=backend,
            compiler_options=REQUIRED_COMPILER_OPTIONS,
        )
        med_ms, p90_ms, out = _time_fn(
            fn, (src_dev, x_dev), backend=backend, warmup=warmup, iters=iters
        )
        got = _to_numpy(out, backend=backend)
        want = np.sum(src_np + 0.5, axis=0)
        rel_err = float(np.linalg.norm(got - want) / (np.linalg.norm(want) + 1e-6))
        out_summary["dual_sc_lockstep_50L"] = {
            "status": "PASS",
            "median_ms": round(med_ms, 4),
            "p90_ms": round(p90_ms, 4),
            "us_per_layer": round(med_ms * 1e3 / layers, 2),
            "rel_l2_err": round(rel_err, 5),
        }
    except Exception as exc:  # noqa: BLE001
        out_summary["dual_sc_lockstep_50L"] = {"status": "FAIL", "error": repr(exc)}

    # HBM0 contention matrix
    try:
        a_dev = _to_backend_array(
            rng.standard_normal((512, 1024)).astype(np.float32),
            backend=backend,
            dtype_name="bfloat16",
        )
        w_dev = _to_backend_array(
            rng.standard_normal((4, 1024, 2048)).astype(np.float32),
            backend=backend,
            dtype_name="bfloat16",
        )
        sc_dev = _to_backend_array(
            rng.standard_normal((4, 1024, 1024)).astype(np.float32),
            backend=backend,
            dtype_name="bfloat16",
        )
        matrix: dict[str, Any] = {}
        for label, repeats in (("phase_ac_hbm_heavy", 1), ("phase_b_mxu_heavy", 12)):
            fn_solo = _compile_and_wrap(
                make_hbm_contention_fn(tc_mxu_repeats=repeats, with_sc_stream=False),
                f"hbm_{label}_solo",
                backend=backend,
                compiler_options=REQUIRED_COMPILER_OPTIONS,
            )
            fn_both = _compile_and_wrap(
                make_hbm_contention_fn(tc_mxu_repeats=repeats, with_sc_stream=True),
                f"hbm_{label}_with_sc",
                backend=backend,
                compiler_options=REQUIRED_COMPILER_OPTIONS,
            )
            solo_ms, _, _ = _time_fn(
                fn_solo, (a_dev, w_dev, sc_dev), backend=backend, warmup=warmup, iters=iters
            )
            both_ms, _, _ = _time_fn(
                fn_both, (a_dev, w_dev, sc_dev), backend=backend, warmup=warmup, iters=iters
            )
            matrix[label] = {
                "tc_only_ms": round(solo_ms, 4),
                "tc_plus_sc_hbm_ms": round(both_ms, 4),
                "slowdown_pct": round((both_ms / solo_ms - 1.0) * 100.0, 2),
            }
        out_summary["hbm0_contention_matrix"] = {"status": "PASS", **matrix}
    except Exception as exc:  # noqa: BLE001
        out_summary["hbm0_contention_matrix"] = {"status": "FAIL", "error": repr(exc)}

    return out_summary


# ---------------------------------------------------------------------------
# Probe 3: 16-TEC RTNE FP8 Quant/Pack/Unpack + Multi-Chip SCS0 2x2 XOR A/B
# ---------------------------------------------------------------------------


def run_probe_fp8_wire(
    *,
    backend: str,
    rows: int = 4864,
    cols: int = 128,
    warmup: int = 3,
    iters: int = 20,
) -> dict[str, Any]:
    """Benchmark 16-TEC RTNE FP8 quant/pack/unpack + multi-chip SCS0 XOR ICI A/B."""
    jax, jnp, lax, pl, pltpu, plsc, _ = _import_jax_pallas()
    _, num_subcores, _ = _sc_info(plsc)
    push_copy, fence_readback = _make_sc_push_helpers(pltpu)
    has_bitcast_dim = _bitcast_has_dim(pltpu)

    tile_rows = 32
    rows_per_tec = -(-rows // num_subcores)
    rows_per_tec = -(-rows_per_tec // tile_rows) * tile_rows
    padded_rows = rows_per_tec * num_subcores
    tiles_per_tec = rows_per_tec // tile_rows

    tec_mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core",
        subcore_axis_name="subcore",
        num_cores=1,
        num_subcores=num_subcores,
    )

    def sc_fp8_roundtrip(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        def body(x_hbm, out_fp8_hbm, out_bf16_hbm, in_vmem, fp8_vmem, out_vmem, sems):
            tid = lax.axis_index("subcore")
            base_row = tid * rows_per_tec

            def step(t, _):
                rs = pl.ds(base_row + t * tile_rows, tile_rows)
                rd = pltpu.make_async_copy(x_hbm.at[rs, :], in_vmem, sems.at[0])
                rd.start()
                rd.wait()

                vals_f32 = in_vmem[...].astype(jnp.float32)
                amax = jnp.max(jnp.abs(vals_f32))
                scale, inv_scale = _pow2_scale_from_amax(amax, jnp, lax)
                scaled = jnp.clip(vals_f32 * inv_scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
                if has_bitcast_dim:
                    q_raw = scaled.astype(jnp.float8_e4m3fn)
                    u32 = pltpu.bitcast(q_raw, jnp.uint32, dim=-1)
                    fp8_vmem[...] = pltpu.bitcast(u32, jnp.float8_e4m3fn, dim=-2)
                else:
                    fp8_vmem[...] = scaled.astype(jnp.float8_e4m3fn)

                wr_fp8 = push_copy(fp8_vmem, out_fp8_hbm.at[rs, :], sems.at[1])
                wr_fp8.start()
                wr_fp8.wait()

                if has_bitcast_dim:
                    u32_in = pltpu.bitcast(fp8_vmem[...], jnp.uint32, dim=-2)
                    deq = pltpu.bitcast(u32_in, jnp.float8_e4m3fn, dim=-1).astype(
                        jnp.float32
                    )
                else:
                    deq = fp8_vmem[...].astype(jnp.float32)
                out_vmem[...] = (deq * scale).astype(jnp.bfloat16)

                wr_bf16 = push_copy(out_vmem, out_bf16_hbm.at[rs, :], sems.at[2])
                wr_bf16.start()
                wr_bf16.wait()
                return None

            lax.fori_loop(0, tiles_per_tec, step, None)
            fence_readback(
                out_bf16_hbm.at[pl.ds(base_row, 8), pl.ds(0, 128)],
                in_vmem.at[pl.ds(0, 8), pl.ds(0, 128)],
                sems.at[0],
            )

        return pl.kernel(
            body,
            mesh=tec_mesh,
            out_type=(
                jax.ShapeDtypeStruct((padded_rows, cols), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((padded_rows, cols), jnp.bfloat16),
            ),
            scratch_types=[
                pltpu.VMEM((tile_rows, cols), jnp.bfloat16),
                pltpu.VMEM((tile_rows, cols), jnp.float8_e4m3fn),
                pltpu.VMEM((tile_rows, cols), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((3,)),
            ],
            compiler_params=pltpu.CompilerParams(
                use_tc_tiling_on_sc=True, disable_bounds_checks=True
            ),
            name=f"probe_sc_fp8_wire_r{padded_rows}",
        )(x)

    rng = np.random.default_rng(2)
    x_np = (rng.standard_normal((padded_rows, cols)) * 2.5).astype(np.float32)
    x_dev = _to_backend_array(x_np, backend=backend, dtype_name="bfloat16")
    bf16_bytes = padded_rows * cols * 2
    fp8_bytes = padded_rows * cols * 1

    res: dict[str, Any] = {
        "probe": "fp8_wire",
        "padded_shape": [padded_rows, cols],
        "bf16_kib": round(bf16_bytes / 1024.0, 1),
        "fp8_kib": round(fp8_bytes / 1024.0, 1),
        "bitcast_dim_supported": has_bitcast_dim,
    }
    try:
        fn = _compile_and_wrap(
            sc_fp8_roundtrip,
            "sc_fp8_wire",
            backend=backend,
            compiler_options=REQUIRED_COMPILER_OPTIONS,
        )
        med_ms, p90_ms, outs = _time_fn(
            fn, (x_dev,), backend=backend, warmup=warmup, iters=iters
        )
        deq_np = _to_numpy(outs[1], backend=backend)
        rel_l2 = float(np.linalg.norm(deq_np - x_np) / np.linalg.norm(x_np))
        res["tec16_rtne_roundtrip"] = {
            "status": "PASS",
            "median_us": round(med_ms * 1e3, 2),
            "p90_us": round(p90_ms * 1e3, 2),
            "eff_gbps_bf16_in": round(bf16_bytes / (med_ms * 1e-3) / 1e9, 1),
            "rel_l2_err": round(rel_l2, 5),
        }
    except Exception as exc:  # noqa: BLE001
        res["tec16_rtne_roundtrip"] = {"status": "FAIL", "error": repr(exc)}

    # Multi-chip (4 or 8 TCs, JAX backend) SCS0 all-to-all A/B: unpaced vs 2x2 XOR vs FP8-wire
    if backend == "jax" and jax.device_count() in (4, 8):
        n_dev = jax.device_count()
        mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:n_dev]), ("sp",))
        P = jax.sharding.PartitionSpec
        peer_table = XOR_PEERS_4C if n_dev == 8 else XOR_PEERS_2C
        scs_single = plsc.ScalarSubcoreMesh(axis_name="sc", num_cores=1)
        # 1 H3 head slice per peer: [n_dev, 3, rows, 128]
        chunk_rows = 4864 if n_dev == 8 else 9600
        a2a_res: dict[str, Any] = {"devices": n_dev, "chunk_rows": chunk_rows}

        for mode, dtype, row_div, use_xor in (
            ("unpaced_bf16", jnp.bfloat16, 1, False),
            ("xor_waves_bf16", jnp.bfloat16, 1, True),
            # Packed 4x FP8 -> uint32 (1 byte/elem wire volume, 32-bit HBM DMA safe).
            ("xor_waves_fp8_packed", jnp.uint32, 4, True),
        ):
            wire_rows = chunk_rows // row_div
            elem_bytes = 2 if dtype == jnp.bfloat16 else 4
            total_sent = (n_dev - 1) * 3 * wire_rows * cols * elem_bytes

            def _make_a2a(dtype_=dtype, use_xor_=use_xor):
                def local(src_local):
                    # shard_map over P("sp") gives shape (1, n_dev, 3, wire_rows, cols).
                    src_4d = src_local[0]

                    def sc_a2a(
                        src_hbm, dst_hbm, ready_sem, send_sems, recv_sem, peers_smem
                    ):
                        me = lax.axis_index("sp")
                        if use_xor_:
                            def write_row(row):
                                for w, peer in enumerate(row):
                                    peers_smem[w] = jnp.int32(peer)

                            for r, row in enumerate(peer_table):
                                pl.when(me == r)(functools.partial(write_row, row))

                        # Global entry barrier via scratch REGULAR semaphore before
                        # remote writes (matches tpu_sparsecore_pallas_distributed_test).
                        for off in range(1, n_dev):
                            pl.semaphore_signal(
                                ready_sem, 1, device_id={"sp": (me + off) % n_dev}
                            )
                        pl.semaphore_wait(ready_sem, n_dev - 1)

                        # FIFO injection order matches H3 kernel.py's xor_bulk vs default.
                        if use_xor_:
                            for w in range(n_dev - 1):
                                peer = peers_smem[w]
                                pltpu.make_async_remote_copy(
                                    src_hbm.at[peer],
                                    dst_hbm.at[me],
                                    send_sems.at[w],
                                    recv_sem,
                                    device_id={"sp": peer},
                                ).start()
                            for w in range(n_dev - 1):
                                pltpu.make_async_remote_copy(
                                    src_hbm.at[0],
                                    dst_hbm.at[0],
                                    send_sems.at[w],
                                    recv_sem,
                                    device_id={"sp": me},
                                ).wait_send()
                        else:
                            for off in range(1, n_dev):
                                peer = (me + off) % n_dev
                                pltpu.make_async_remote_copy(
                                    src_hbm.at[peer],
                                    dst_hbm.at[me],
                                    send_sems.at[0],
                                    recv_sem,
                                    device_id={"sp": peer},
                                ).start()
                            for _ in range(1, n_dev):
                                pltpu.make_async_remote_copy(
                                    src_hbm.at[0],
                                    dst_hbm.at[0],
                                    send_sems.at[0],
                                    recv_sem,
                                    device_id={"sp": me},
                                ).wait_send()

                        # Wait for all (n_dev - 1) peers' bytes into dst_hbm
                        pltpu.make_async_remote_copy(
                            dst_hbm.at[pl.ds(0, n_dev - 1)],
                            dst_hbm.at[pl.ds(0, n_dev - 1)],
                            send_sems.at[0],
                            recv_sem,
                            device_id={"sp": me},
                        ).wait_recv()

                    out_4d = pl.kernel(
                        sc_a2a,
                        mesh=scs_single,
                        out_type=jax.ShapeDtypeStruct(src_4d.shape, dtype_),
                        scratch_types=[
                            pltpu.SemaphoreType.REGULAR(()),
                            pltpu.SemaphoreType.DMA((n_dev - 1 if use_xor_ else 1,)),
                            pltpu.SemaphoreType.DMA(()),
                            pltpu.SMEM((n_dev - 1,), jnp.int32),
                        ],
                        name=f"probe_scs_a2a_{mode}",
                    )(src_4d)
                    return out_4d[None]

                return jax.jit(
                    jax.shard_map(
                        local,
                        mesh=mesh,
                        in_specs=(P("sp"),),
                        out_specs=P("sp"),
                        check_vma=False,
                    )
                )

            try:
                fn_a2a = _make_a2a()
                arr = jax.device_put(
                    jnp.zeros((n_dev, n_dev, 3, wire_rows, cols), dtype),
                    jax.sharding.NamedSharding(mesh, P("sp")),
                )
                med_ms, p90_ms, _ = _time_fn(
                    fn_a2a, (arr,), backend="jax", warmup=warmup, iters=iters
                )
                a2a_res[mode] = {
                    "status": "PASS",
                    "median_us": round(med_ms * 1e3, 2),
                    "p90_us": round(p90_ms * 1e3, 2),
                    "per_tc_egress_gbps": round(
                        total_sent / (med_ms * 1e-3) / 1e9, 1
                    ),
                }
            except Exception as exc:  # noqa: BLE001
                a2a_res[mode] = {"status": "FAIL", "error": repr(exc)}
        res["scs0_multichip_a2a"] = a2a_res

    return res


# ---------------------------------------------------------------------------
# Probe 4: 32-TEC SubBlock-75% Compaction + TC 16 KiB DMA vs SC Indirect Gather
# ---------------------------------------------------------------------------


def run_probe_sparse_compact(
    *,
    backend: str,
    num_super_queries: int = 384,  # 7 heads x ~55 super-queries (B_q=512..1024)
    num_kv_blocks: int = 590,
    keep_ratio: float = 0.25,
    head_dim: int = 128,
    block_kv_rows: int = 64,
    warmup: int = 3,
    iters: int = 20,
) -> dict[str, Any]:
    """Benchmark 32-TEC SubBlock-75% index compaction and TC 16 KiB DMA vs SC gather."""
    jax, jnp, lax, pl, pltpu, plsc, _ = _import_jax_pallas()
    num_sc, num_subcores, num_lanes = _sc_info(plsc)
    cores_total = num_sc * num_subcores

    width = -(-num_kv_blocks // num_lanes) * num_lanes  # 590 -> 608 (38 * 16)
    num_waves = -(-num_super_queries // cores_total)
    padded_b = num_waves * cores_total
    chunks = width // num_lanes

    sc_mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core",
        subcore_axis_name="subcore",
        num_cores=num_sc,
        num_subcores=num_subcores,
    )

    def sc_compact_indices(vals: jax.Array) -> jax.Array:
        def pack_body(vals_hbm, out_hbm, rowbuf_vmem):
            flat = lax.axis_index("core") * num_subcores + lax.axis_index("subcore")

            def step(step_idx, vals_vmem, out_vmem):
                row = step_idx.index[0] * cores_total + flat

                def fill(i):
                    rowbuf_vmem[pl.ds(i * num_lanes, num_lanes)] = jnp.full(
                        (num_lanes,), -1, jnp.int32
                    )

                plsc.parallel_loop(0, chunks, unroll=4)(fill)

                def emit(i, woff):
                    v = vals_vmem[pl.ds(i * num_lanes, num_lanes)]
                    keep = v >= 0
                    plsc.store_compressed(
                        rowbuf_vmem.at[pl.ds(woff, num_lanes)], v, mask=keep
                    )
                    return woff + plsc.all_reduce_population_count(keep)[0]

                plsc.parallel_loop(
                    0,
                    jnp.where(row < num_super_queries, chunks, 0),
                    unroll=8,
                    carry=jnp.int32(0),
                )(emit)

                def copy_out(i):
                    out_vmem[pl.ds(i * num_lanes, num_lanes)] = rowbuf_vmem[
                        pl.ds(i * num_lanes, num_lanes)
                    ]

                plsc.parallel_loop(0, chunks, unroll=4)(copy_out)

            bufs = 1 if num_waves == 1 else 2
            spec = pl.BlockSpec(
                (width,),
                lambda w: (w * cores_total + flat,),
                pipeline_mode=pl.Buffered(bufs),
            )
            pltpu.emit_pipeline(
                step,
                grid=(num_waves,),
                in_specs=(spec,),
                out_specs=spec,
                _explicit_indices=True,
            )(vals_hbm, out_hbm)

        out = pl.kernel(
            pack_body,
            mesh=sc_mesh,
            out_type=jax.ShapeDtypeStruct((padded_b * width,), jnp.int32),
            scratch_types=(pltpu.VMEM((width + num_lanes,), jnp.int32),),
            compiler_params=pltpu.CompilerParams(
                disable_bounds_checks=True, needs_layout_passes=False
            ),
            name=f"probe_sc_compact_b{padded_b}_w{width}",
        )(vals.reshape(-1))
        return out.reshape(padded_b, width)

    # TC direct 4-deep overlapped async DMA ring (8 slots = 4 load + 4 store in flight)
    k_kept = int(round(num_kv_blocks * keep_ratio))
    k_kept = max(32, (k_kept // 32) * 32)  # multiple of 32 for 32-TEC comparison
    lead = 4
    ring_depth = 2 * lead
    tc_mesh = pltpu.TensorCoreMesh(axis_name="tc", num_cores=1)

    def tc_direct_k64_gather(kv_blocks: jax.Array, block_ids: jax.Array) -> jax.Array:
        def tc_body(kv_hbm, ids_hbm, out_hbm, ring_vmem, ids_smem, sems):
            pltpu.async_copy(ids_hbm, ids_smem, sems.at[2 * ring_depth]).wait()
            for i in range(lead):
                pltpu.make_async_copy(
                    kv_hbm.at[ids_smem[i]], ring_vmem.at[i], sems.at[i]
                ).start()

            def step(i, _):
                slot = i % ring_depth
                pltpu.make_async_copy(
                    kv_hbm.at[ids_smem[i]], ring_vmem.at[slot], sems.at[slot]
                ).wait()
                pltpu.make_async_copy(
                    ring_vmem.at[slot], out_hbm.at[i], sems.at[ring_depth + slot]
                ).start()
                nxt = i + lead
                nxt_slot = nxt % ring_depth

                def _refill():
                    # Wait for store(i - lead) from nxt_slot (4 steps old) before reuse.
                    pl.when(i >= lead)(
                        lambda: pltpu.make_async_copy(
                            ring_vmem.at[nxt_slot],
                            out_hbm.at[jnp.maximum(i - lead, 0)],
                            sems.at[ring_depth + nxt_slot],
                        ).wait()
                    )
                    pltpu.make_async_copy(
                        kv_hbm.at[ids_smem[jnp.minimum(nxt, k_kept - 1)]],
                        ring_vmem.at[nxt_slot],
                        sems.at[nxt_slot],
                    ).start()

                pl.when(nxt < k_kept)(_refill)
                return None

            lax.fori_loop(0, k_kept, step, None)
            # Drain final ring_depth outbound stores not waited inside the loop.
            for tail in range(max(0, k_kept - ring_depth), k_kept):
                slot = tail % ring_depth
                pltpu.make_async_copy(
                    ring_vmem.at[slot], out_hbm.at[tail], sems.at[ring_depth + slot]
                ).wait()

        return pl.kernel(
            tc_body,
            mesh=tc_mesh,
            out_type=jax.ShapeDtypeStruct(
                (k_kept, block_kv_rows, head_dim), jnp.bfloat16
            ),
            scratch_types=[
                pltpu.VMEM((ring_depth, block_kv_rows, head_dim), jnp.bfloat16),
                pltpu.SMEM((k_kept,), jnp.int32),
                pltpu.SemaphoreType.DMA((2 * ring_depth + 1,)),
            ],
            compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
            name=f"probe_tc_k64_dma_k{k_kept}",
        )(kv_blocks, block_ids)

    # 32-TEC SC pl.Indirect(16) token-level gather (VMEM-resident index table!)
    total_tokens = num_kv_blocks * block_kv_rows
    gathered_tokens = k_kept * block_kv_rows
    tokens_per_tec = gathered_tokens // cores_total
    atoms_per_tec = tokens_per_tec // num_lanes

    def sc_indirect_token_gather(kv_flat: jax.Array, tok_ids: jax.Array) -> jax.Array:
        # tok_ids: [cores_total, atoms_per_tec, num_lanes] int32
        def body(kv_hbm, ids_hbm, out_hbm, ids_vmem, dma_sem):
            flat = lax.axis_index("core") * num_subcores + lax.axis_index("subcore")
            base = flat * tokens_per_tec
            pltpu.async_copy(ids_hbm.at[flat], ids_vmem, dma_sem).wait()

            def step(kv_tile, out_tile):
                out_tile[...] = kv_tile[...]

            pltpu.emit_pipeline(
                step,
                grid=(atoms_per_tec,),
                in_specs=(
                    pl.BlockSpec(
                        (pl.Indirect(num_lanes), head_dim),
                        lambda a: (ids_vmem[a, :], 0),
                        pipeline_mode=pl.Buffered(2),
                    ),
                ),
                out_specs=pl.BlockSpec(
                    (num_lanes, head_dim),
                    lambda a: (base + a * num_lanes, 0),
                    pipeline_mode=pl.Buffered(2),
                ),
            )(kv_hbm, out_hbm)

        return pl.kernel(
            body,
            mesh=sc_mesh,
            out_type=jax.ShapeDtypeStruct((gathered_tokens, head_dim), jnp.bfloat16),
            scratch_types=[
                pltpu.VMEM((atoms_per_tec, num_lanes), jnp.int32),
                pltpu.SemaphoreType.DMA(()),
            ],
            compiler_params=pltpu.CompilerParams(
                use_tc_tiling_on_sc=False, disable_bounds_checks=True
            ),
            name=f"probe_sc_indirect_tok{gathered_tokens}",
        )(kv_flat, tok_ids)

    rng = np.random.default_rng(3)
    mask = rng.random((padded_b, width)) < keep_ratio
    raw_vals = np.where(
        mask,
        np.broadcast_to(np.arange(width, dtype=np.int32), (padded_b, width)),
        -1,
    )
    raw_vals[num_super_queries:, :] = -1
    raw_vals[:, num_kv_blocks:] = -1
    want_compact = np.full_like(raw_vals, -1)
    for r in range(num_super_queries):
        kept = raw_vals[r][raw_vals[r] >= 0]
        want_compact[r, : len(kept)] = kept

    res: dict[str, Any] = {
        "probe": "sparse_compact",
        "super_queries": num_super_queries,
        "kv_blocks": num_kv_blocks,
        "padded_width": width,
        "k_kept_blocks": k_kept,
        "gathered_tokens": gathered_tokens,
    }

    try:
        vals_dev = _to_backend_array(raw_vals, backend=backend, dtype_name="int32")
        fn_c = _compile_and_wrap(
            sc_compact_indices,
            "sc_compact",
            backend=backend,
            compiler_options=REQUIRED_COMPILER_OPTIONS,
        )
        med_ms, p90_ms, out = _time_fn(
            fn_c, (vals_dev,), backend=backend, warmup=warmup, iters=iters
        )
        got = _to_numpy(out, backend=backend).astype(np.int32)
        exact = bool(
            np.array_equal(got[:num_super_queries], want_compact[:num_super_queries])
        )
        res["sc32_index_compaction"] = {
            "status": "PASS" if exact else "MISMATCH",
            "median_us": round(med_ms * 1e3, 2),
            "p90_us": round(p90_ms * 1e3, 2),
            "exact_match": exact,
        }
    except Exception as exc:  # noqa: BLE001
        res["sc32_index_compaction"] = {"status": "FAIL", "error": repr(exc)}

    kv_np = rng.standard_normal((num_kv_blocks, block_kv_rows, head_dim)).astype(
        np.float32
    )
    blk_ids_np = np.sort(
        rng.choice(num_kv_blocks, size=k_kept, replace=False)
    ).astype(np.int32)
    tok_ids_np = (
        blk_ids_np[:, None] * block_kv_rows
        + np.arange(block_kv_rows, dtype=np.int32)[None, :]
    ).reshape(cores_total, atoms_per_tec, num_lanes)
    moved_bytes = gathered_tokens * head_dim * 2 * 2

    want_gather = kv_np[blk_ids_np]

    try:
        kv_dev = _to_backend_array(kv_np, backend=backend, dtype_name="bfloat16")
        ids_dev = _to_backend_array(blk_ids_np, backend=backend, dtype_name="int32")
        fn_tc = _compile_and_wrap(
            tc_direct_k64_gather,
            "tc_k64_gather",
            backend=backend,
            compiler_options=REQUIRED_COMPILER_OPTIONS,
        )
        med_ms, p90_ms, out = _time_fn(
            fn_tc, (kv_dev, ids_dev), backend=backend, warmup=warmup, iters=iters
        )
        got_tc = _to_numpy(out, backend=backend)
        res["tc_direct_16kib_k64_dma"] = {
            "status": "PASS",
            "median_us": round(med_ms * 1e3, 2),
            "p90_us": round(p90_ms * 1e3, 2),
            "rw_gbps": round(moved_bytes / (med_ms * 1e-3) / 1e9, 1),
            "max_err": float(np.max(np.abs(got_tc - want_gather))),
        }
    except Exception as exc:  # noqa: BLE001
        res["tc_direct_16kib_k64_dma"] = {"status": "FAIL", "error": repr(exc)}

    try:
        kv_flat_dev = _to_backend_array(
            kv_np.reshape(total_tokens, head_dim), backend=backend, dtype_name="bfloat16"
        )
        tok_dev = _to_backend_array(tok_ids_np, backend=backend, dtype_name="int32")
        fn_sc = _compile_and_wrap(
            sc_indirect_token_gather,
            "sc_indirect_gather",
            backend=backend,
            compiler_options=REQUIRED_COMPILER_OPTIONS,
        )
        med_ms, p90_ms, out = _time_fn(
            fn_sc, (kv_flat_dev, tok_dev), backend=backend, warmup=warmup, iters=iters
        )
        got_sc = _to_numpy(out, backend=backend).reshape(want_gather.shape)
        res["sc32_indirect_token_gather"] = {
            "status": "PASS",
            "median_us": round(med_ms * 1e3, 2),
            "p90_us": round(p90_ms * 1e3, 2),
            "rw_gbps": round(moved_bytes / (med_ms * 1e-3) / 1e9, 1),
            "max_err": float(np.max(np.abs(got_sc - want_gather))),
        }
    except Exception as exc:  # noqa: BLE001
        res["sc32_indirect_token_gather"] = {"status": "FAIL", "error": repr(exc)}

    return res


def main() -> None:
    parser = argparse.ArgumentParser(
        description="TPU7x SparseCore + TensorCore silicon probes for MiniMax-H3"
    )
    parser.add_argument(
        "--backend", choices=("jax", "torchtpu"), default="jax", help="Execution backend"
    )
    parser.add_argument(
        "--probe",
        choices=("all", "core_bridge", "lockstep", "fp8_wire", "sparse_compact"),
        default="all",
        help="Which silicon probe(s) to run",
    )
    parser.add_argument(
        "--layers", type=int, default=50, help="Layers for persistent probes"
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument(
        "--json-out", type=str, default=None, help="Optional JSON output path"
    )
    args = parser.parse_args()

    if args.backend == "torchtpu":
        import torch_tpu  # noqa: F401

    probes = (
        ("core_bridge", "lockstep", "fp8_wire", "sparse_compact")
        if args.probe == "all"
        else (args.probe,)
    )
    report: dict[str, Any] = {
        "backend": args.backend,
        "compiler_options": REQUIRED_COMPILER_OPTIONS,
        "probes": {},
    }
    for name in probes:
        print(
            f"=== Running TPU7x probe: {name} (backend={args.backend}) ===",
            flush=True,
        )
        if name == "core_bridge":
            report["probes"][name] = run_probe_core_bridge(
                backend=args.backend,
                layers=args.layers,
                warmup=args.warmup,
                iters=args.iters,
            )
        elif name == "lockstep":
            report["probes"][name] = run_probe_lockstep(
                backend=args.backend,
                layers=args.layers,
                warmup=args.warmup,
                iters=args.iters,
            )
        elif name == "fp8_wire":
            report["probes"][name] = run_probe_fp8_wire(
                backend=args.backend, warmup=args.warmup, iters=args.iters
            )
        elif name == "sparse_compact":
            report["probes"][name] = run_probe_sparse_compact(
                backend=args.backend, warmup=args.warmup, iters=args.iters
            )
        print(json.dumps(report["probes"][name], indent=2), flush=True)

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
