"""SGLANG_TPU_DSV41_MAIN_RECORDS_SMALL_FUSED: the CSA2 main-KV gather's length mask,
page lookup, records and valid counts as one Pallas call
(decode_preparation.main_records_masked_call) are bitwise those of the native mask +
prepare_main_records on CPU (Pallas interpret mode) at the TP8 layout's verify buckets
(6/12/18/24 rows, 1-4 requests), 4096- and 1000-column page tables, ratios 1/2/4, ids
past the compressed length, padded rows past the last request and page ids using
every byte. The flag-off records path traces exactly the original ops; the fused path
engages only on TPU at its buckets and widths, and logs site=main_records_small."""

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
        return prepare_main_records(selected, pages, starts, page_size=page_size, onehot_requests=True)

    rng = np.random.default_rng(7)
    checked = valid = masked = 0
    for (t, r) in sorted(prep.SMALL_MAIN_RECORD_BATCHES):
        for pps in (4096, 1000):
            for ratio, page_size in ((4, 64), (2, 128), (1, 256)):
                for live in (t, t - 1, 1):
                    # Rows past the last request's end are padding (as a partly filled bucket).
                    ends = np.sort(rng.integers(0, live + 1, r - 1))  # a request may be empty
                    starts = np.concatenate([[0], ends, [live]]).astype(np.int32)
                    positions = rng.integers(0, pps * page_size * ratio, t).astype(np.int32)
                    sel = np.full((t, 512), -1, np.int32)
                    for i in range(t):
                        n = int(rng.integers(0, 513))
                        ids = np.sort(rng.choice(pps * page_size, n, replace=False))
                        sel[i, :n] = ids  # some fall at or past the row's length
                    pages = rng.integers(0, 2**31 - 1, (r, pps)).astype(np.int32)
                    pages[:, ::7] = rng.integers(-2**31, 0, pages[:, ::7].shape)  # every byte, sign bit
                    args = tuple(jnp.asarray(a) for a in (sel, positions, pages, starts))
                    want = native(*args, page_size, ratio)
                    call = prep.main_records_masked_call(
                        args, page_size=page_size, compress_ratio=ratio, interpret=True
                    )
                    got = call(*args)
                    msg = f"t={t} r={r} pps={pps} ratio={ratio} live={live}"
                    for g, w in zip(got, want):
                        assert g.dtype == w.dtype and g.shape == w.shape, (msg, g.shape, w.shape)
                        np.testing.assert_array_equal(np.asarray(g), np.asarray(w), err_msg=msg)
                    valid += int(np.asarray(want[1]).sum())
                    masked += int((np.asarray(args[0]) >= 0).sum()) - int(np.asarray(want[1]).sum())
                    checked += 1
    assert valid > 0 and masked > 0, (valid, masked)
    print("MAIN_RECORDS_SMALL_PARITY_OK", checked, valid, masked)
    """
)


def _run(code):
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


class MainRecordsSmallFusedTest(unittest.TestCase):
    def test_fused_records_bitwise_equal_native(self):
        proc = _run(_PARITY)
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        self.assertIn("MAIN_RECORDS_SMALL_PARITY_OK", proc.stdout, proc.stderr[-3000:])

    def test_flag_off_traces_the_original_ops(self):
        import jax
        import jax.numpy as jnp

        from sglang_tpu.models.deepseek_v41.kernels.csa2.cache import (
            prepare_main_records,
        )
        from sglang_tpu.models.deepseek_v41.ops import csa2

        def original(selected, pages, starts, positions):
            lengths = (positions + 1) // 4
            selected = jnp.where(selected < lengths[:, None], selected, -1)
            return prepare_main_records(
                selected, pages, starts, page_size=64, onehot_requests=True
            )

        def routed(selected, pages, starts, positions):
            return csa2._main_records(selected, pages, starts, positions, 64, 4)

        args = (
            jnp.zeros((12, 512), jnp.int32),
            jnp.zeros((2, 4096), jnp.int32),
            jnp.array([0, 6, 12], jnp.int32),
            jnp.zeros((12,), jnp.int32),
        )
        self.assertEqual(
            str(jax.make_jaxpr(routed)(*args)), str(jax.make_jaxpr(original)(*args))
        )

    def test_engages_on_tpu_at_its_buckets_only(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41.ops import csa2

        flag = tpu_envs.SGLANG_TPU_DSV41_MAIN_RECORDS_SMALL_FUSED
        self.assertFalse(flag.get())
        self.assertFalse(csa2._small_records_fused(12, (2, 4096)))
        with flag.override(True):
            # CPU (and interpret) runs keep the native path.
            self.assertFalse(csa2._small_records_fused(12, (2, 4096)))
            with (
                mock.patch.object(csa2.jax, "default_backend", return_value="tpu"),
                self.assertLogs("sglang_tpu.models.deepseek_v41.ops.csa2", "INFO") as logs,
            ):
                csa2._RECORDS_LOGGED.clear()
                for rows, requests in ((6, 1), (12, 2), (18, 3), (24, 4)):
                    self.assertTrue(csa2._small_records_fused(rows, (requests, 4096)))
                self.assertFalse(csa2._small_records_fused(12, (3, 4096)))
                self.assertFalse(csa2._small_records_fused(96, (16, 772)))
                self.assertFalse(csa2._small_records_fused(12, (2, 4097)))
        text = "\n".join(logs.output)
        self.assertIn(
            "site=main_records_small rows=12 requests=2 columns=4096 used=True why=on",
            text,
        )
        self.assertIn("rows=12 requests=3 columns=4096 used=False why=bucket", text)
        self.assertIn("rows=12 requests=2 columns=4097 used=False why=columns", text)


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
