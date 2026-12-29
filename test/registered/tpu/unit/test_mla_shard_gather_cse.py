"""XLA must keep a later loop cycle's ordered scratch gather (compile-only).

GLM LoopLM later cycles rebuild the paired layer's scratch (mla_shard_gather) after
their own query, on the same cache and page list as cycle 0. Ordered through an
optimization barrier, XLA merged the rebuild into cycle 0's call, which kept cycle
0's gathered rows alive across the loop (17.5 GiB of an 8192-token extend program
at TP16). With ``order=`` (an operand the kernel never reads) both calls must
survive optimization; the barrier variant pins the merge that made the operand
necessary.
"""

import os
import sys

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=60, suite="stage-a-test-tpu-unit", chips=1)

assert "jax" not in sys.modules
os.environ.setdefault("JAX_PLATFORMS", "tpu")

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from sglang.test.test_utils import CustomTestCase

_LOCAL_PAGES = 16
_ROWS = 256


def _gather_calls(ordered: bool) -> int:
    """mla_shard_gather custom calls in the optimized HLO of two scratch builds
    on the same pages, the second after a query that depends on the first."""
    from sglang_tpu.kernels.mla_shard_gather import mla_shard_gather

    devices = jax.devices()
    world = len(devices)
    mesh = Mesh(np.array(devices), ("model",))

    def scratch(nope, rope, pages, counts, role, dep):
        if ordered:
            return mla_shard_gather(
                nope, rope, pages, counts, role, shards=world, order=dep
            )
        nope, rope, _ = jax.lax.optimization_barrier((nope, rope, dep))
        return mla_shard_gather(nope, rope, pages, counts, role, shards=world)

    def per_device(nope, rope, pages, counts, role, q, idx):
        first, _ = scratch(nope, rope, pages, counts, role, q[0, :1])
        rows = jnp.take(first.reshape(-1, 512), idx, axis=0).astype(jnp.float32)
        out = q @ rows.T
        second, _ = scratch(nope, rope, pages, counts, role, out[0, :1])
        rows = jnp.take(second.reshape(-1, 512), idx, axis=0).astype(jnp.float32)
        return (out + 1.0) @ rows

    fn = jax.jit(
        jax.shard_map(
            per_device,
            mesh=mesh,
            in_specs=(P("model"),) * 7,
            out_specs=P("model"),
            check_vma=False,
        )
    )
    sharding = NamedSharding(mesh, P("model"))

    def spec(shape, dtype):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=sharding)

    args = (
        spec((world * _LOCAL_PAGES, 128, 4, 128), jnp.uint8),
        spec((world * _LOCAL_PAGES, 32, 4, 128), jnp.uint8),
        spec((world * _LOCAL_PAGES,), jnp.int32),
        spec((world * world,), jnp.int32),
        spec((world,), jnp.int32),
        spec((world * 8, 512), jnp.float32),
        spec((world * _ROWS,), jnp.int32),
    )
    hlo = fn.lower(*args).compile().as_text()
    return sum(
        "custom-call(" in line and "mla_shard_gather" in line
        for line in hlo.splitlines()
    )


def _tpu_devices() -> int:
    try:
        return jax.device_count() if jax.default_backend() == "tpu" else 0
    except RuntimeError:
        return 0


@unittest.skipUnless(_tpu_devices() >= 2, "needs a TPU backend with 2+ devices")
class TestOrderedScratchGatherSurvivesCse(CustomTestCase):
    def test_ordering_operand_keeps_both_calls(self):
        self.assertEqual(_gather_calls(ordered=True), 2)

    def test_barrier_order_is_merged(self):
        # If XLA stops merging these, the ordering operand is no longer needed.
        self.assertEqual(_gather_calls(ordered=False), 1)


if __name__ == "__main__":
    unittest.main()
