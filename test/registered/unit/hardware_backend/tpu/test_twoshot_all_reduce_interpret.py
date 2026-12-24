"""kernels/twoshot_all_reduce.py in Pallas TPU interpret mode on 16 CPU devices.

The TP all-reduce hook sends bf16 [M, H] all-reduces of 2-48 rows to this kernel
(SGLANG_TPU_TWOSHOT_ALLREDUCE_MAX_ROWS). Its result must be the same on every rank
and equal, element for element, to the bf16 rounding of the exact f32 sum: it
accumulates in f32 and rounds once. Row counts cover the MTP verify rows (6, 12,
24), which are not multiples of the bf16 sublane tile, and the decode batches
around the hook's bound. The device count is fixed when JAX starts, so the check
runs in a child process.
"""

import os
import subprocess
import sys
import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

_WORLD, _HIDDEN = 16, 6144
_ROWS = (1, 2, 6, 8, 12, 24, 48, 64)
_CHILD_FLAG = "--interpret-child"


def _child():
    import functools

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    assert jax.device_count() == _WORLD, jax.devices()
    pl.pallas_call = functools.partial(
        pl.pallas_call, interpret=pltpu.InterpretParams()
    )
    from sglang_tpu.kernels.twoshot_all_reduce import twoshot_all_reduce

    mesh = Mesh(np.array(jax.devices()), ("model",))
    fn = jax.jit(
        jax.shard_map(
            functools.partial(twoshot_all_reduce, world_size=_WORLD),
            mesh=mesh,
            in_specs=P("model"),
            out_specs=P("model"),
            check_vma=False,
        )
    )
    failures = []
    for rows in _ROWS:
        rng = np.random.default_rng(rows)
        x = jnp.asarray(rng.standard_normal((_WORLD * rows, _HIDDEN)), jnp.bfloat16)
        got = np.asarray(fn(x).astype(jnp.float32)).reshape(_WORLD, rows, _HIDDEN)
        exact = np.asarray(x, np.float64).reshape(_WORLD, rows, _HIDDEN).sum(axis=0)
        want = np.asarray(
            jnp.asarray(exact.astype(np.float32))
            .astype(jnp.bfloat16)
            .astype(jnp.float32)
        )
        for rank in range(_WORLD):
            if not np.array_equal(got[rank], want):
                failures.append(f"rows={rows} rank={rank}")
    if failures:
        print("FAILED: " + "; ".join(failures), flush=True)
        sys.exit(1)
    print("OK", flush=True)


class TestTwoShotAllReduceInterpret(CustomTestCase):
    def test_correctly_rounded_on_every_rank(self):
        env = dict(
            os.environ,
            JAX_PLATFORMS="cpu",
            XLA_FLAGS=f"--xla_force_host_platform_device_count={_WORLD}",
        )
        proc = subprocess.run(
            [sys.executable, __file__, _CHILD_FLAG],
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )
        self.assertEqual(proc.returncode, 0, (proc.stdout + proc.stderr)[-6000:])
        self.assertIn("OK", proc.stdout)


if __name__ == "__main__":
    if sys.argv[1:] == [_CHILD_FLAG]:
        _child()
    else:
        unittest.main()
