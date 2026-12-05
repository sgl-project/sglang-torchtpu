"""K3 prefill TP32 ring knobs, lowered for a tpu7x 2x2x4 slice without a
TPU: the embedding's reduce-scatter (KernelConfig.prefill_embedding_ring)
and layer 0's dense FFN reduce-scatter (prefill_dense_ring) and all-gather
(prefill_dense_ring_gather) run as the TP32 ring kernels instead of XLA's
collectives, and keep XLA's collectives when off. check embed and check
dense compare their outputs on the TPU."""

import re
import unittest
from unittest import mock

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

# Needs jax and libtpu's topology description, which the CPU runners do not
# install; test_k3_programs_nightly.py runs it in the TPU nightly.
register_tpu_ci(
    est_time=30,
    suite="nightly-tpu-4-v7",
    nightly=True,
    disabled="runs in the TPU nightly through test_k3_programs_nightly.py",
)

WINDOW = 2048


def _lowered(**fields):
    """The embedding's and the dense FFN's lowered modules under ``fields``."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.k3_programs.kimi_k3.config import KernelConfig
    from sglang_tpu.k3_programs.kimi_k3.kernels import prefill_megakernel as k

    topology = topologies.get_topology_desc("tpu7x:2x2x4", "tpu")
    devices = sorted(topology.devices, key=lambda d: int(d.id))
    mesh = Mesh(np.asarray(devices), ("k3_sp",))
    shard, rep = NamedSharding(mesh, P("k3_sp")), NamedSharding(mesh, P())

    def sds(shape, dtype, sharding=shard):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=sharding)

    rows, bf16 = WINDOW // 32, jnp.bfloat16
    length = sds((1,), jnp.int32, rep)
    with mock.patch.object(k, "_config", lambda: KernelConfig(**fields)):
        embed = k.make_embedding_sp(mesh, seq_len=WINDOW).lower(
            sds((32, rows), jnp.int32), sds((32, 5120, 7168), bf16), length
        )
        dense = k.make_dense_ffn_sp(mesh, seq_len=WINDOW).lower(
            sds((32, rows, 7168), bf16),
            sds((32, rows, 7168), bf16),
            sds((32, 7168, 2304), bf16),
            sds((32, 1152, 7168), bf16),
            length,
        )
    return embed.as_text(), dense.as_text()


def _ops(text):
    """XLA collectives and Pallas kernels of a lowered module."""
    return {
        "reduce_scatter": "stablehlo.reduce_scatter" in text,
        "all_gather": "stablehlo.all_gather" in text,
        "kernels": set(re.findall(r'kernel_name = "([^"]+)"', text)),
    }


class TestPrefillRings(CustomTestCase):
    def test_rings(self):
        ring, gather = "kimi_prefill_fp32_ring_rs", "kimi_prefill_dense_ag"
        embed, dense = map(_ops, _lowered())
        self.assertTrue(embed["reduce_scatter"] and not embed["kernels"])
        self.assertTrue(dense["reduce_scatter"] and dense["all_gather"])
        self.assertFalse(dense["kernels"])

        embed, dense = map(_ops, _lowered(prefill_embedding_ring=True))
        self.assertEqual(embed["kernels"], {ring})
        self.assertFalse(embed["reduce_scatter"])
        self.assertFalse(dense["kernels"])

        _, dense = map(_ops, _lowered(prefill_dense_ring=True))
        self.assertEqual(dense["kernels"], {ring})
        self.assertFalse(dense["reduce_scatter"])
        self.assertTrue(dense["all_gather"])

        _, dense = map(_ops, _lowered(prefill_dense_ring_gather=True))
        self.assertEqual(dense["kernels"], {gather})
        self.assertFalse(dense["all_gather"])
        self.assertTrue(dense["reduce_scatter"])


if __name__ == "__main__":
    unittest.main()
