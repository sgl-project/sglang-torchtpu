# SPDX-License-Identifier: Apache-2.0
"""Strict 0.0 bit-exact CPU unit tests for K-80 / OPT-166 / V-847:
1-call async-DMA Engram HBM gather (``SGLANG_TPU_DSV41_ENGRAM_HBM_GATHER_V1``):
- 0.0 bit-exact int32 parity vs ``gather_packed`` for both FP8-word (64+2)
  and MXFP4 (32+2) packed shards at 6r/12r/18r/24r including invalid (-1)
  slots and boundary rows.
- ``packed_shape(..., row_align=8)`` guarantees zero OOB 8-row DMA.
- Safe fallback for T > 24 (48r/96r) and unaligned tables.
- Default-off and ``MEGA_V4_BITWISE_BUNDLE`` resolution checks.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import unittest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


def _run_jax_cpu(code: str) -> str:
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=240,
    )
    if res.returncode != 0:
        raise AssertionError(
            f"JAX CPU subprocess failed (rc={res.returncode}):\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res.stdout


_TEST_V847_BITWISE = textwrap.dedent(
    """
    import os
    os.environ["JAX_PLATFORMS"] = "cpu"
    import numpy as np
    import jax.numpy as jnp
    from sglang_tpu.models.deepseek_v41 import engram_hbm
    from sglang_tpu.models.deepseek_v41.kernels import engram_hbm_gather as ehg

    checked = 0
    for raw_words, scale_words in ((64, 2), (32, 2)):
        logical_rows = 1037  # Intentionally non-multiple of 8 packed rows!
        raw_shape = engram_hbm.packed_shape(logical_rows, raw_words, row_align=8)
        sc_shape = engram_hbm.packed_shape(logical_rows, scale_words, row_align=8)
        assert raw_shape[0] % 8 == 0 and sc_shape[0] % 8 == 0
        rng = np.random.default_rng(42 + raw_words)
        table = jnp.array(rng.integers(-2**30, 2**30, size=raw_shape, dtype=np.int32))
        scales = jnp.array(rng.integers(-2**30, 2**30, size=sc_shape, dtype=np.int32))

        for T in (6, 12, 18, 24):
            n_slots = T * 3
            assert ehg.can_use_pallas_gather(
                tokens=T, n_slots=n_slots, raw_words=raw_words, scale_words=scale_words,
                table_rows=raw_shape[0], scale_rows=sc_shape[0],
            )
            row_np = rng.integers(0, logical_rows, size=(n_slots,), dtype=np.int32)
            # Hit exact first and last logical rows to test 8-row alignment boundary!
            row_np[0] = 0
            row_np[-1] = logical_rows - 1
            valid_np = np.ones((n_slots,), dtype=bool)
            valid_np[-2] = False
            row = jnp.array(row_np)
            valid = jnp.array(valid_np)

            ref_raw = engram_hbm.gather_packed(table, row, raw_words, sparse_core=False)
            ref_sc = engram_hbm.gather_packed(scales, row, scale_words, sparse_core=False)
            ref = jnp.concatenate(
                [jnp.where(valid[:, None], ref_raw, 0), jnp.where(valid[:, None], ref_sc, -1)],
                axis=-1,
            )
            got = ehg.engram_hbm_gather_owned_words(
                row, valid, table, scales, raw_words=raw_words, scale_words=scale_words, interpret=True
            )
            assert got.shape == ref.shape and got.dtype == ref.dtype
            assert np.array_equal(np.asarray(got), np.asarray(ref)), (raw_words, T)
            checked += 1

        # Guard: T=48 / 96 or unaligned tables must fall back cleanly.
        assert not ehg.can_use_pallas_gather(
            tokens=48, n_slots=144, raw_words=raw_words, scale_words=scale_words,
            table_rows=raw_shape[0], scale_rows=sc_shape[0],
        )
        assert not ehg.can_use_pallas_gather(
            tokens=6, n_slots=18, raw_words=raw_words, scale_words=scale_words,
            table_rows=raw_shape[0] - 1, scale_rows=sc_shape[0],
        )
    print(f"V847_OK checked={checked}")
    """
)


class MegaV5bBitwiseTests(unittest.TestCase):
    def test_v847_engram_hbm_gather_bitwise_all_buckets(self):
        out = _run_jax_cpu(_TEST_V847_BITWISE)
        self.assertIn("V847_OK checked=8", out)

    def test_engram_hbm_gather_v1_flag_and_bundle_resolution(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import engram_hbm

        saved = os.environ.pop("SGLANG_TPU_DSV41_ENGRAM_HBM_GATHER_V1", None)
        try:
            with tpu_envs.SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE.override(False):
                self.assertFalse(engram_hbm.engram_hbm_gather_v1_enabled())

            with tpu_envs.SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE.override(True):
                self.assertTrue(engram_hbm.engram_hbm_gather_v1_enabled())

            with (
                tpu_envs.SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE.override(True),
                tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_GATHER_V1.override(False),
            ):
                self.assertFalse(engram_hbm.engram_hbm_gather_v1_enabled())
        finally:
            if saved is not None:
                os.environ["SGLANG_TPU_DSV41_ENGRAM_HBM_GATHER_V1"] = saved


if __name__ == "__main__":
    unittest.main()
