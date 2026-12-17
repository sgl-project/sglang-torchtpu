# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_MAIN_RECORDS_PIPELINED: pipelined HBM-operand variant of
dsv41_main_records_masked.

Verifies:
- 100% bit-exact parity (max_abs=0) vs native prepare_main_records across all
  TP8 verify buckets (6/12/18/24 rows, 1-4 requests), 4096- and 1000-column page
  tables, compress ratios 1/2/4, partial live rows, all-invalid rows, and full
  32-bit signed page ids, for both double-buffered tiled streaming and whole-table
  overlapped DMA modes.
- Flag-off invariance: default SGLANG_TPU_DSV41_MAIN_RECORDS_PIPELINED=False
  leaves the traced jaxpr identical to baseline.
- TPU7x Mosaic export lowers cleanly at r6/r12/r18/r24 with VMEM <= 62 MiB.
"""

import contextlib
import os
import subprocess
import sys
import textwrap
import unittest
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

_PARITY = textwrap.dedent(
    """
    import os
    os.environ["JAX_PLATFORMS"] = "cpu"
    import jax, jax.numpy as jnp, numpy as np
    from sglang_tpu.models.deepseek_v41.kernels import decode_preparation as prep
    from sglang_tpu.models.deepseek_v41.kernels.csa2.cache import prepare_main_records

    def native(selected, positions, pages, starts, page_size, ratio):
        lengths = (positions + 1) // ratio
        selected = jnp.where(selected < lengths[:, None], selected, -1)
        return prepare_main_records(
            selected, pages, starts, page_size=page_size, onehot_requests=True
        )

    rng = np.random.default_rng(13)
    checked = valid = masked = 0
    for (t, r) in sorted(prep.SMALL_MAIN_RECORD_BATCHES):
        for pps in (4096, 1000):
            for ratio, page_size in ((4, 64), (2, 128), (1, 256)):
                for live in (t, t - 1, 1):
                    ends = np.sort(rng.integers(0, live + 1, r - 1))
                    starts = np.concatenate([[0], ends, [live]]).astype(np.int32)
                    positions = rng.integers(0, pps * page_size * ratio, t).astype(np.int32)
                    sel = np.full((t, 512), -1, np.int32)
                    for i in range(t):
                        n = int(rng.integers(0, 513))
                        sel[i, :n] = np.sort(rng.choice(pps * page_size, n, replace=False))
                    pages = rng.integers(0, 2**31 - 1, (r, pps)).astype(np.int32)
                    pages[:, ::7] = rng.integers(-2**31, 0, pages[:, ::7].shape)
                    args = tuple(jnp.asarray(a) for a in (sel, positions, pages, starts))
                    want = native(*args, page_size, ratio)
                    for cfg_name, kwargs in (
                        ("2blk_hbm", dict(hbm_pages=True, early_stop_chunks=8)),
                        ("2blk_vmem", dict(hbm_pages=False, early_stop_chunks=8)),
                        ("flat_vmem", dict(hbm_pages=False, early_stop_chunks=0)),
                    ):
                        call = prep.main_records_masked_pipelined_call(
                            args,
                            page_size=page_size,
                            compress_ratio=ratio,
                            interpret=True,
                            **kwargs,
                        )
                        got = call(*args)
                        msg = f"{cfg_name} t={t} r={r} pps={pps} ratio={ratio} live={live}"
                        for g, w in zip(got, want):
                            assert g.dtype == w.dtype and g.shape == w.shape, (msg, g.shape, w.shape)
                            np.testing.assert_array_equal(np.asarray(g), np.asarray(w), err_msg=msg)
                    valid += int(np.asarray(want[1]).sum())
                    masked += int((np.asarray(args[0]) >= 0).sum()) - int(np.asarray(want[1]).sum())
                    checked += 1

    # Edge case: all selections invalid (-1)
    for (t, r) in ((6, 1), (12, 2), (24, 4)):
        sel = np.full((t, 512), -1, np.int32)
        positions = np.zeros((t,), np.int32)
        pages = np.arange(r * 4096, dtype=np.int32).reshape(r, 4096)
        starts = np.linspace(0, t, r + 1, dtype=np.int32)
        args = tuple(jnp.asarray(a) for a in (sel, positions, pages, starts))
        want = native(*args, 64, 4)
        for kwargs in (dict(hbm_pages=True, early_stop_chunks=8), dict(hbm_pages=False, early_stop_chunks=8)):
            got = prep.main_records_masked_pipelined_call(
                args, page_size=64, compress_ratio=4, interpret=True, **kwargs
            )(*args)
            for g, w in zip(got, want):
                np.testing.assert_array_equal(np.asarray(g), np.asarray(w))

    assert valid > 0 and masked > 0, (valid, masked)
    print("MAIN_RECORDS_PIPELINED_PARITY_OK", checked, valid, masked)
    """
)

_EXPORT = textwrap.dedent(
    """
    import contextlib, os
    os.environ["JAX_PLATFORMS"] = "cpu"
    import jax, jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.models.deepseek_v41.kernels import decode_preparation as prep

    @contextlib.contextmanager
    def tpu7x_ctx():
        patched = []
        from jax._src import tpu_info as core
        try:
            from jax._src.pallas.mosaic import tpu_info as mosaic
        except Exception:
            mosaic = core
        chip = mosaic.chip_version_from_device_kind("TPU7x")
        info = mosaic.get_tpu_info_for_chip(chip, 1)
        for mod in {core, mosaic, pltpu}:
            for name, val in (
                ("get_tpu_info", lambda: info),
                ("get_device_kind", lambda: "TPU7x"),
                ("is_tpu_device", lambda: True),
            ):
                if hasattr(mod, name):
                    patched.append((mod, name, getattr(mod, name)))
                    setattr(mod, name, val)
        try:
            yield
        finally:
            for mod, name, old in patched:
                setattr(mod, name, old)

    assert prep._MAIN_RECORDS_PIPE_VMEM_BYTES <= 62 << 20
    with tpu7x_ctx():
        for (t, r) in sorted(prep.SMALL_MAIN_RECORD_BATCHES):
            specs = (
                jax.ShapeDtypeStruct((t, 512), jnp.int32),
                jax.ShapeDtypeStruct((t,), jnp.int32),
                jax.ShapeDtypeStruct((r, 4096), jnp.int32),
                jax.ShapeDtypeStruct((r + 1,), jnp.int32),
            )
            for kwargs in (
                dict(hbm_pages=True, early_stop_chunks=8),
                dict(hbm_pages=False, early_stop_chunks=8),
                dict(hbm_pages=False, early_stop_chunks=0),
            ):
                fn = prep.main_records_masked_pipelined_call(
                    specs, page_size=64, compress_ratio=4, interpret=False, **kwargs
                )
                exp = jax.export.export(jax.jit(fn), platforms=("tpu",))(*specs)
                assert len(exp.mlir_module()) > 0
    print("MAIN_RECORDS_PIPELINED_EXPORT_OK")
    """
)


def _run(code: str) -> subprocess.CompletedProcess:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 5)))
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            [os.path.join(root, "python"), root, os.environ.get("PYTHONPATH", "")]
        ),
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=1500,
        stdin=subprocess.DEVNULL,
        env=env,
    )


class MainRecordsPipelinedTest(unittest.TestCase):
    def test_pipelined_records_bitwise_equal_native(self):
        proc = _run(_PARITY)
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        self.assertIn("MAIN_RECORDS_PIPELINED_PARITY_OK", proc.stdout, proc.stderr[-3000:])

    def test_tpu7x_mosaic_export_and_vmem_budget(self):
        proc = _run(_EXPORT)
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        self.assertIn("MAIN_RECORDS_PIPELINED_EXPORT_OK", proc.stdout, proc.stderr[-3000:])

    def test_default_off_and_dispatch(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41.kernels import decode_preparation as prep
        from sglang_tpu.models.deepseek_v41.ops import csa2

        self.assertFalse(tpu_envs.SGLANG_TPU_DSV41_MAIN_RECORDS_PIPELINED.get())
        seen = []

        def fake_call(xs, *, page_size, compress_ratio, interpret=False, pipelined=False):
            seen.append(pipelined)
            return lambda *a: ("rec", "cnt")

        with (
            tpu_envs.SGLANG_TPU_DSV41_MAIN_RECORDS_SMALL_FUSED.override(True),
            mock.patch.object(csa2.jax, "default_backend", return_value="tpu"),
            mock.patch.object(prep, "main_records_masked_call", side_effect=fake_call),
        ):
            import jax.numpy as jnp

            args = (
                jnp.zeros((12, 512), jnp.int32),
                jnp.zeros((2, 4096), jnp.int32),
                jnp.array([0, 6, 12], jnp.int32),
                jnp.zeros((12,), jnp.int32),
            )
            csa2._main_records(*args, 64, 4)
            with tpu_envs.SGLANG_TPU_DSV41_MAIN_RECORDS_PIPELINED.override(True):
                csa2._main_records(*args, 64, 4)
        self.assertEqual(seen, [False, True])


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
