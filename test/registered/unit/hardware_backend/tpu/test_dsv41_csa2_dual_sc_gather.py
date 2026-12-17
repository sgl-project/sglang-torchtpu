# SPDX-License-Identifier: Apache-2.0
"""CPU verification for SGLANG_TPU_DSV41_CSA2_GATHER_DUAL_SC.

Verifies:
- 100% bitwise parity with the original single-SC gather across 6r, 12r, 24r,
  33r, 48r (1 and 2 banks, shallow and deep, exact_rows off/on, live_rows
  off/on, dead rows, negative/OOB IDs, bank boundaries), with strict zero-race
  and semaphore balance checks across all 32 vector subcores (SC0 + SC1);
- symmetric SC0/SC1 subcore utilization (12 SC0 + 12 SC1 at 6r and 12r,
  instead of leaving SC1 idle at 6r/12r), while rows > 16 (24r, 48r, 96r,
  2048r) stay gated to the exact unchanged baseline path with zero IR change;
- TPU7x Mosaic lowering cleanly passes with zero ``stablehlo.pad`` when
  ``exact_rows=True`` and ``dual_sc=True``, and VMEM well inside SC limits;
- flag-off invariance: lowering with ``SGLANG_TPU_DSV41_CSA2_GATHER_DUAL_SC=0``
  is identical to ``dual_sc=False``.
"""

import contextlib
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41.kernels.csa2 import cache, pipeline
from sglang_tpu.models.deepseek_v41.ops import csa2 as ops_csa2

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

SC_VMEM_BYTES = 524288  # 512 KiB per SparseCore on TPU7x


@contextlib.contextmanager
def _tpu7x_info():
    from jax._src import tpu_info as core_tpu_info
    from jax._src.pallas.mosaic import tpu_info

    info = tpu_info.get_tpu_info_for_chip(
        tpu_info.chip_version_from_device_kind("TPU7x"), 1
    )
    saved = (
        pltpu.get_tpu_info,
        tpu_info.get_tpu_info,
        core_tpu_info.get_tpu_info,
        core_tpu_info.get_device_kind,
        core_tpu_info.is_tpu_device,
    )
    pltpu.get_tpu_info = tpu_info.get_tpu_info = core_tpu_info.get_tpu_info = (
        lambda: info
    )
    core_tpu_info.get_device_kind = lambda: "TPU7x"
    core_tpu_info.is_tpu_device = lambda: True
    try:
        yield info
    finally:
        (
            pltpu.get_tpu_info,
            tpu_info.get_tpu_info,
            core_tpu_info.get_tpu_info,
            core_tpu_info.get_device_kind,
            core_tpu_info.is_tpu_device,
        ) = saved


class _MemRef:
    """In-memory buffer view supporting .at[...], pl.ds, and plsc.Indices."""

    def __init__(self, arr: np.ndarray, *, owner: str = "", write_log=None):
        self.arr = arr
        self.owner = owner
        self.write_log = write_log

    @property
    def shape(self):
        return self.arr.shape

    @property
    def dtype(self):
        return self.arr.dtype

    def _norm_idx(self, idx):
        if not isinstance(idx, tuple):
            idx = (idx,)
        out = []
        for item in idx:
            if isinstance(item, pl.Slice):
                start = int(np.asarray(item.start))
                size = int(np.asarray(item.size))
                out.append(slice(start, start + size))
            elif isinstance(item, plsc.Indices):
                out.append(item)
            elif isinstance(item, slice):
                out.append(item)
            elif item is Ellipsis:
                out.append(item)
            else:
                out.append(int(np.asarray(item)))
        return tuple(out)

    @property
    def at(self):
        parent = self

        class _At:
            def __getitem__(self, idx):
                return _SliceView(parent, parent._norm_idx(idx))

        return _At()

    def __getitem__(self, idx):
        norm = self._norm_idx(idx)
        return jnp.asarray(self.arr[norm])

    def __setitem__(self, idx, val):
        norm = self._norm_idx(idx)
        self.arr[norm] = np.asarray(val, dtype=self.arr.dtype)


class _SliceView:
    def __init__(self, ref: _MemRef, idx: tuple):
        self.ref = ref
        self.idx = idx


class _FakeCopy:
    def __init__(self, src: _SliceView, dst: _SliceView, sem_key, pending, stats):
        self.src = src
        self.dst = dst
        self.sem_key = sem_key
        self.pending = pending
        self.stats = stats

    def start(self):
        s_idx = self.src.idx
        d_idx = self.dst.idx
        if len(s_idx) >= 1 and isinstance(s_idx[0], plsc.Indices):
            ind = s_idx[0]
            rows = np.asarray(ind.values, dtype=np.int64)
            ignored = int(ind.ignored_value)
            mask = rows != ignored
            if np.any(mask):
                valid_rows = rows[mask]
                if np.any((valid_rows < 0) | (valid_rows >= self.src.ref.shape[0])):
                    raise AssertionError(
                        f"Out-of-bounds SC gather row {valid_rows} vs {self.src.ref.shape[0]}"
                    )
                payload = self.src.ref.arr[valid_rows]
            else:
                payload = None
            op = ("gather", mask, payload, d_idx)
        else:
            # Contiguous VMEM -> HBM output write
            payload = self.src.ref.arr[s_idx].copy()
            # Track HBM output writes for strict race detection
            if self.dst.ref.write_log is not None:
                sl = d_idx[0]
                assert isinstance(sl, slice), f"expected slice write, got {d_idx}"
                assert sl.start >= 0 and sl.stop <= self.dst.ref.shape[0], (
                    f"OOB write [{sl.start}:{sl.stop}] into {self.dst.ref.shape}"
                )
                assert sl.start % 16 == 0 and (sl.stop - sl.start) % 16 == 0, (
                    f"Unaligned SC write [{sl.start}:{sl.stop}]"
                )
                self.dst.ref.write_log.append((sl.start, sl.stop))
            op = ("write", payload, d_idx)
        self.pending.setdefault(self.sem_key, []).append((self.dst.ref, op))
        self.stats["starts"] += 1

    def wait(self):
        q = self.pending.get(self.sem_key, [])
        if not q:
            raise AssertionError(f"DMA wait with no matching start on {self.sem_key}")
        dst_ref, op = q.pop(0)
        if op[0] == "gather":
            _, mask, payload, d_idx = op
            if payload is not None:
                target = dst_ref.arr[d_idx]
                target[mask] = payload
                dst_ref.arr[d_idx] = target
        else:
            _, payload, d_idx = op
            dst_ref.arr[d_idx] = payload
        self.stats["waits"] += 1


def _run_sc_gather_emulated(
    words, scales, records, *, deep, exact_rows, live_rows, dual_sc
):
    """Execute cache.gather_csa2_kv_sc's real Pallas kernel across 2x16 subcores."""
    state = {"sc": 0, "subcore": 0, "pid": 0}
    activity = {0: set(), 1: set()}  # sc -> set of subcores that wrote output
    dma_stats = {"starts": 0, "waits": 0}

    def fake_axis_index(axis):
        if axis == "core":
            return jnp.int32(state["sc"])
        if axis == "subcore":
            return jnp.int32(state["subcore"])
        if axis == ("core", "subcore"):
            return jnp.int32(state["sc"] * 16 + state["subcore"])
        raise AssertionError(f"unexpected axis {axis}")

    def fake_program_id(axis):
        assert axis == 0
        return jnp.int32(state["pid"])

    def fake_when(cond):
        flag = bool(np.asarray(cond))

        def deco(fn):
            if flag:
                fn()

        return deco

    def fake_fori(lower, upper, body_fun, init_val):
        val = init_val
        for i in range(int(lower), int(upper)):
            val = body_fun(jnp.int32(i), val)
        return val

    def fake_kernel(body, out_type, *, mesh, scratch_types, compiler_params, name):
        def launcher(*args):
            word_args = args[0]
            scale_args = args[1]
            word_refs = tuple(_MemRef(np.asarray(w)) for w in word_args)
            scale_refs = tuple(_MemRef(np.asarray(s)) for s in scale_args)
            extra = [_MemRef(np.asarray(a)) for a in args[2:]]

            w_log, s_log = [], []
            word_out = _MemRef(
                np.full(out_type[0].shape, -777, dtype=np.int32),
                owner="word_out",
                write_log=w_log,
            )
            scale_out = _MemRef(
                np.full(out_type[1].shape, -777.0, dtype=np.float32),
                owner="scale_out",
                write_log=s_log,
            )

            for sc in range(mesh.num_cores):
                for subcore in range(mesh.num_subcores):
                    state["sc"] = sc
                    state["subcore"] = subcore
                    pending = {}
                    # Fresh per-subcore VMEM scratch filled with poison to catch
                    # any uninitialized read or slot hazard.
                    w_buf = _MemRef(
                        np.full(scratch_types[0].shape, -999, dtype=np.int32)
                    )
                    s_buf = _MemRef(
                        np.full(scratch_types[1].shape, -999.0, dtype=np.float32)
                    )

                    class _Sem:
                        def __init__(self, tag):
                            self.tag = tag

                        @property
                        def at(self):
                            tag = self.tag

                            class _SAt:
                                def __getitem__(self, idx):
                                    if not isinstance(idx, tuple):
                                        idx = (idx,)
                                    return (tag,) + tuple(int(np.asarray(x)) for x in idx)

                            return _SAt()

                    r_sem = _Sem("read")
                    w_sem = _Sem("write")

                    def fake_emit_pipeline(outer_fn, *, grid, in_specs):
                        def run_pipe(ids_ref):
                            spec = in_specs[0]
                            blk = spec.block_shape[0]
                            for b in range(int(grid[0])):
                                state["pid"] = b
                                (blk_idx,) = spec.index_map(jnp.int32(b))
                                bi = int(np.asarray(blk_idx))
                                start = bi * blk
                                stop = start + blk
                                if start < 0 or stop > ids_ref.shape[0]:
                                    raise AssertionError(
                                        f"BlockSpec OOB [{start}:{stop}] vs {ids_ref.shape}"
                                    )
                                before = len(w_log)
                                outer_fn(_MemRef(ids_ref.arr[start:stop].copy()))
                                if len(w_log) > before:
                                    activity[sc].add(subcore)

                        return run_pipe

                    def fake_make_async_copy(src, dst, sem):
                        return _FakeCopy(src, dst, sem, pending, dma_stats)

                    with (
                        mock.patch.object(pltpu, "emit_pipeline", fake_emit_pipeline),
                        mock.patch.object(
                            pltpu, "make_async_copy", fake_make_async_copy
                        ),
                    ):
                        body(
                            word_refs,
                            scale_refs,
                            *extra,
                            word_out,
                            scale_out,
                            w_buf,
                            s_buf,
                            r_sem,
                            w_sem,
                        )
                    leftover = {k: len(v) for k, v in pending.items() if v}
                    if leftover:
                        raise AssertionError(
                            f"Unwaited DMAs on sc={sc} sub={subcore}: {leftover}"
                        )

            # Strict race check: every output index in [0, rows_out) written
            # by at most one (subcore, step), and every real index in [0, count)
            # written exactly once.
            w_hits = np.zeros(out_type[0].shape[0], dtype=np.int32)
            s_hits = np.zeros(out_type[1].shape[0], dtype=np.int32)
            for a, b in w_log:
                w_hits[a:b] += 1
            for a, b in s_log:
                s_hits[a:b] += 1
            assert np.all(w_hits == 1), (
                f"word_out write race/missing: min={w_hits.min()} max={w_hits.max()}"
            )
            assert np.all(s_hits == 1), (
                f"scale_out write race/missing: min={s_hits.min()} max={s_hits.max()}"
            )
            return jnp.asarray(word_out.arr), jnp.asarray(scale_out.arr)

        return launcher

    with (
        _tpu7x_info(),
        mock.patch.object(pl, "kernel", fake_kernel),
        mock.patch.object(pl, "program_id", fake_program_id),
        mock.patch.object(pl, "when", fake_when),
        mock.patch.object(jax.lax, "axis_index", fake_axis_index),
        mock.patch.object(jax.lax, "fori_loop", fake_fori),
    ):
        # Call un-jitted inner function directly so Python mocks execute eagerly.
        banks = words if isinstance(words, tuple) else (words,)
        scale_banks = scales if isinstance(scales, tuple) else (scales,)
        if deep:
            out = cache._gather_sc_banked_deep(
                banks, scale_banks, records, exact_rows, live_rows, dual_sc
            )
        else:
            out = cache._gather_sc_banked(
                banks, scale_banks, records, exact_rows, dual_sc
            )
    return out, activity, dma_stats


def _reference_gather(words, scales, records):
    banks = words if isinstance(words, tuple) else (words,)
    scale_banks = scales if isinstance(scales, tuple) else (scales,)
    w_all = np.concatenate([np.asarray(b) for b in banks], axis=0)
    s_all = np.concatenate([np.asarray(b) for b in scale_banks], axis=0)
    ids = np.asarray(records)
    valid = (ids >= 0) & (ids < w_all.shape[0])
    safe = np.where(valid, ids, 0)
    ref_w = np.where(valid[..., None], w_all[safe], 0).astype(np.int32)
    ref_s = np.where(valid, s_all[safe], 0.0).astype(np.float32)
    return ref_w, ref_s


def _make_inputs(rows, banks, seed):
    rng = np.random.default_rng(seed)
    total = 2048
    half = total // banks
    w = tuple(
        jnp.asarray(rng.integers(-(2**30), 2**30, (half, 128), dtype=np.int32))
        for _ in range(banks)
    )
    s = tuple(
        jnp.asarray(rng.uniform(0.01, 5.0, (half,)).astype(np.float32))
        for _ in range(banks)
    )
    ids = rng.integers(0, total, (rows, 512), dtype=np.int32)
    ids[rng.random(ids.shape) < 0.08] = -1
    # Dead query row, partial-dead query row (only 1st 128-unit live), bank edges, OOB
    ids[0] = -1
    if rows > 1:
        ids[1, 128:] = -1
    if rows > 2:
        ids[2, :5] = [0, half - 1, half, total - 1, total]
    words = w[0] if banks == 1 else w
    scales = s[0] if banks == 1 else s
    return words, scales, jnp.asarray(ids)


class Csa2DualScGatherTest(CustomTestCase):
    def test_bitwise_parity_zero_races_and_sc0_sc1_balance(self):
        for rows in (6, 12, 24, 33, 48):
            for banks in (1, 2):
                words, scales, ids = _make_inputs(rows, banks, seed=rows * 13 + banks)
                ref_w, ref_s = _reference_gather(words, scales, ids)
                for deep in (False, True):
                    for exact_rows in (False, True):
                        live_opts = (False, True) if deep else (False,)
                        for live_rows in live_opts:
                            with self.subTest(
                                rows=rows,
                                banks=banks,
                                deep=deep,
                                exact=exact_rows,
                                live=live_rows,
                            ):
                                (gw, gs), activity, stats = _run_sc_gather_emulated(
                                    words,
                                    scales,
                                    ids,
                                    deep=deep,
                                    exact_rows=exact_rows,
                                    live_rows=live_rows,
                                    dual_sc=True,
                                )
                                np.testing.assert_array_equal(
                                    np.asarray(gw).view(np.uint32),
                                    ref_w.view(np.uint32),
                                )
                                np.testing.assert_array_equal(
                                    np.asarray(gs).view(np.uint32),
                                    ref_s.view(np.uint32),
                                )
                                self.assertEqual(stats["starts"], stats["waits"])
                                if exact_rows and rows in (6, 12):
                                    # Exact symmetric 12 SC0 + 12 SC1 balance for rows <= 16.
                                    self.assertEqual(len(activity[0]), 12)
                                    self.assertEqual(len(activity[1]), 12)
                                elif exact_rows and rows == 24:
                                    # rows > 16 stays gated on the unchanged baseline path.
                                    self.assertEqual(len(activity[0]), 16)
                                    self.assertEqual(len(activity[1]), 8)

    def test_baseline_leaves_sc1_idle_while_dual_sc_balances(self):
        for rows, exp_base, exp_dual in (
            (6, (6, 0), (12, 12)),
            (12, (12, 0), (12, 12)),
            (24, (16, 8), (16, 8)),
        ):
            words, scales, ids = _make_inputs(rows, banks=1, seed=100 + rows)
            _, act_base, _ = _run_sc_gather_emulated(
                words,
                scales,
                ids,
                deep=True,
                exact_rows=True,
                live_rows=True,
                dual_sc=False,
            )
            _, act_dual, _ = _run_sc_gather_emulated(
                words,
                scales,
                ids,
                deep=True,
                exact_rows=True,
                live_rows=True,
                dual_sc=True,
            )
            self.assertEqual((len(act_base[0]), len(act_base[1])), exp_base)
            self.assertEqual((len(act_dual[0]), len(act_dual[1])), exp_dual)

    def test_tpu7x_mosaic_lowering_no_pad_and_vmem_budget(self):
        R = 16384
        with (
            _tpu7x_info() as info,
            jax._src.config.export_ignore_forward_compatibility(True),
        ):
            sc_info = info.sparse_core
            for rows in (6, 12, 24, 48, 96, 2048):
                for banks in (1, 2):
                    w = (
                        jax.ShapeDtypeStruct((R, 128), jnp.int32)
                        if banks == 1
                        else (
                            jax.ShapeDtypeStruct((R, 128), jnp.int32),
                            jax.ShapeDtypeStruct((R, 128), jnp.int32),
                        )
                    )
                    s = (
                        jax.ShapeDtypeStruct((R,), jnp.float32)
                        if banks == 1
                        else (
                            jax.ShapeDtypeStruct((R,), jnp.float32),
                            jax.ShapeDtypeStruct((R,), jnp.float32),
                        )
                    )
                    ids = jax.ShapeDtypeStruct((rows, 512), jnp.int32)
                    lo = (
                        jax.jit(
                            lambda w, s, ids: cache.gather_csa2_kv_sc(
                                w,
                                s,
                                ids,
                                deep=True,
                                exact_rows=True,
                                live_rows=True,
                                dual_sc=True,
                            )
                        )
                        .trace(w, s, ids)
                        .lower(lowering_platforms=("tpu",))
                    )
                    txt = lo.as_text()
                    if rows <= cache.DUAL_SC_GATHER_MAX_ROWS:
                        self.assertNotIn("stablehlo.pad", txt)
                    else:
                        lo_base = (
                            jax.jit(
                                lambda w, s, ids: cache.gather_csa2_kv_sc(
                                    w,
                                    s,
                                    ids,
                                    deep=True,
                                    exact_rows=True,
                                    live_rows=True,
                                    dual_sc=False,
                                )
                            )
                            .trace(w, s, ids)
                            .lower(lowering_platforms=("tpu",))
                        )
                        self.assertEqual(txt, lo_base.as_text())
                    # Check SC scratch VMEM footprint stays well under 512 KiB
                    streams = 4 if banks == 1 else 2
                    slots = 3
                    split = (
                        cache._sc_gather_split(
                            rows, sc_info.num_cores * sc_info.num_subcores
                        )
                        if rows <= cache.DUAL_SC_GATHER_MAX_ROWS
                        else 1
                    )
                    ids_vmem = 2 * (512 // split) * 4
                    buf_vmem = slots * streams * sc_info.num_lanes * (128 + 1) * 4
                    self.assertLess(ids_vmem + buf_vmem, SC_VMEM_BYTES)

    def test_flag_off_invariance_and_forwarding(self):
        R = 16384
        with (
            _tpu7x_info(),
            jax._src.config.export_ignore_forward_compatibility(True),
        ):
            for rows in (6, 12, 24, 96):
                w = jax.ShapeDtypeStruct((R, 128), jnp.int32)
                s = jax.ShapeDtypeStruct((R,), jnp.float32)
                ids = jax.ShapeDtypeStruct((rows, 512), jnp.int32)
                lo_default = (
                    jax.jit(
                        lambda w, s, ids: cache.gather_csa2_kv_sc(
                            w, s, ids, deep=True, exact_rows=True, live_rows=True
                        )
                    )
                    .trace(w, s, ids)
                    .lower(lowering_platforms=("tpu",))
                    .as_text()
                )
                lo_false = (
                    jax.jit(
                        lambda w, s, ids: cache.gather_csa2_kv_sc(
                            w,
                            s,
                            ids,
                            deep=True,
                            exact_rows=True,
                            live_rows=True,
                            dual_sc=False,
                        )
                    )
                    .trace(w, s, ids)
                    .lower(lowering_platforms=("tpu",))
                    .as_text()
                )
                self.assertEqual(lo_default, lo_false)

        # Verify pipeline and ops._gather_main forward the env flag.
        seen = []

        def fake_gather(words, scales, records, **kw):
            seen.append(kw)
            raise RuntimeError("stop")

        with (
            tpu_envs.SGLANG_TPU_DSV41_CSA2_GATHER_DUAL_SC.override(True),
            mock.patch.object(pipeline, "gather_csa2_kv_sc", fake_gather),
        ):
            with self.assertRaisesRegex(RuntimeError, "stop"):
                pipeline.csa2_pipeline(
                    jnp.zeros((12, 64, 512), jnp.bfloat16),
                    None,
                    None,
                    jnp.zeros((12, 512), jnp.int32),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    jnp.zeros((12,), jnp.int32),
                    chunk_size=12,
                    bq=6,
                    scale=1.0,
                    compress_ratio=2,
                    deep_gather=True,
                )
        self.assertEqual(len(seen), 1)
        self.assertTrue(seen[0]["dual_sc"])

        seen.clear()
        with (
            tpu_envs.SGLANG_TPU_DSV41_CSA2_GATHER_DUAL_SC.override(True),
            mock.patch.object(ops_csa2, "_main_records", return_value=(jnp.zeros((12, 512), jnp.int32), jnp.zeros((12,), jnp.int32))),
            mock.patch.object(ops_csa2, "gather_csa2_kv_sc", fake_gather),
        ):
            with self.assertRaisesRegex(RuntimeError, "stop"):
                ops_csa2._gather_main(None, None, None, None, None, None, 128, 2)
        self.assertEqual(len(seen), 1)
        self.assertTrue(seen[0]["dual_sc"])


if __name__ == "__main__":
    unittest.main()
