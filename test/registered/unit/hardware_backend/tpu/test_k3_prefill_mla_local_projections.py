"""K3 prefill MLA projections with the shared ones on each rank's own rows
(prefill_megakernel.mla_projections_sharded) give the same queries, keys,
values, output gates and latents (with the DSA index keys) as every rank
projecting every row, on 32 host devices. The window and the shared weights
take values in {-1, 0, 1} with eight nonzeros a weight column, so every FP32
sum is exact in any order: the comparison is bit for bit and checks which rows
each rank projects and where the all-gather puts them."""

import importlib.util
import os
import subprocess
import sys
import textwrap
import unittest

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

# Needs jax, which the CPU runners do not install; the TPU unit stage's time
# budget is spent, so test_k3_programs_nightly.py runs it in the TPU nightly.
register_tpu_ci(
    est_time=120,
    suite="nightly-tpu-4-v7",
    nightly=True,
    disabled="runs in the TPU nightly through test_k3_programs_nightly.py",
)

SCRIPT = """
    import os
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=32"
    os.environ["JAX_PLATFORMS"] = "cpu"
    import numpy as np, jax, jax.numpy as jnp
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.k3_programs.kimi_k3.kernels import dsa_decode
    from sglang_tpu.k3_programs.kimi_k3.kernels import prefill_megakernel as k

    mesh = Mesh(np.asarray(jax.devices()), ("k3_sp",))
    rng = np.random.default_rng(0)

    def signs(rows, cols, nonzero):
        # {-1, 0, 1} with ``nonzero`` entries a column.
        out = np.zeros((rows, cols), np.float32)
        for c in range(cols):
            out[rng.choice(rows, nonzero, replace=False), c] = rng.choice((-1, 1), nonzero)
        return out

    def bf16(x):
        return jnp.asarray(x, jnp.bfloat16)

    shared = {
        "query_down_projection": bf16(signs(7168, 1536, 8)),
        "key_value_down_projection": bf16(signs(7168, 640, 8)),
        "query_normalization": bf16(rng.choice((0.5, 1.0, 1.5), (1, 1536))),
        "key_value_normalization": bf16(rng.choice((0.5, 1.0, 2.0), (1, 512))),
    }
    index = (bf16(signs(7168, 128, 8)), bf16(rng.choice((0.5, 1.0), (2, 128))))
    heads = {  # per rank
        "query_up_projection": bf16(rng.normal(0, 0.03, (32, 1536, 768))),
        "key_value_up_projection": bf16(rng.normal(0, 0.05, (32, 512, 768))),
        "output_gate_projection": bf16(rng.normal(0, 0.01, (32, 7168, 384))),
    }

    def every_row(hidden, weights, query_scale, epsilon=1e-5):
        # Every row on every rank: the queries, keys, values, output gates and
        # [T, 576] latents (the normalized 512-lane latent, the 64 rope lanes).
        tokens = hidden.shape[0]
        query_latent = k._dot(hidden, weights.query_down_projection)
        query_latent = (
            query_latent
            * jax.lax.rsqrt(
                jnp.mean(query_latent * query_latent, axis=1, keepdims=True) + epsilon
            )
            * weights.query_normalization
        ).astype(jnp.bfloat16)
        query = (k._dot(query_latent, weights.query_up_projection) * query_scale).astype(
            jnp.bfloat16
        )
        query = query.reshape(tokens, 3, 256)
        compressed = k._dot(hidden, weights.key_value_down_projection).astype(jnp.bfloat16)
        kv_latent = compressed[:, :512].astype(jnp.float32)
        kv_latent = (
            kv_latent
            * jax.lax.rsqrt(jnp.mean(kv_latent * kv_latent, axis=1, keepdims=True) + epsilon)
            * weights.key_value_normalization
        ).astype(jnp.bfloat16)
        expanded = k._dot(kv_latent, weights.key_value_up_projection).astype(jnp.bfloat16)
        expanded = expanded.reshape(tokens, 3, 256)
        new_key = jnp.concatenate(
            (
                expanded[:, :, :128],
                jnp.broadcast_to(compressed[:, None, 512:576], (tokens, 3, 64)),
                jnp.zeros((tokens, 3, 64), jnp.bfloat16),
            ),
            axis=2,
        )
        output_gate = k._dot(hidden, weights.output_gate_projection).astype(jnp.bfloat16)
        latent = jnp.concatenate((kv_latent, compressed[:, 512:576]), axis=1)
        return query, new_key, expanded[:, :, 128:], output_gate, latent

    def local(hidden, qb, kvb, gate):
        w = dict(shared, query_up_projection=qb[0], key_value_up_projection=kvb[0],
                 output_gate_projection=gate[0])
        weights = k.ProjectionWeights(*(w[n] for n in k._PROJECTION_NAMES))
        query, key, value, out_gate, latent = every_row(hidden, weights, k.SCALE_LOG2)
        raw = jnp.dot(hidden, index[0], preferred_element_type=jnp.float32)
        raw = raw.astype(jnp.bfloat16).astype(jnp.float32)
        norm = index[1].astype(jnp.float32)
        keys = dsa_decode.layer_norm(raw, norm[0:1], norm[1:2], 1e-5)
        latent = jnp.concatenate((latent, keys.astype(jnp.bfloat16)), axis=-1)
        own = k.mla_projections_sharded(
            hidden, weights, index_key=index, query_scale=k.SCALE_LOG2)
        return tuple(x[None] for x in (query, key, value, out_gate, latent) + own)

    run = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(P(),) + (P("k3_sp"),) * 3,
                                out_specs=(P("k3_sp"),) * 10, check_vma=False))
    names = ("queries", "keys", "values", "output gates", "latents")
    for window in (512, 1024, 4096):
        hidden = bf16(rng.choice((-1.0, 0.0, 1.0), (window, 7168)))
        out = [np.asarray(x).view(np.uint16) for x in run(hidden, *heads.values())]
        for i, name in enumerate(names):
            want, got = out[i], out[5 + i]
            assert want.shape == got.shape, (window, name, want.shape, got.shape)
            differ = int((want != got).sum())
            assert differ == 0, f"window {window} {name}: {differ} elements differ"
        assert np.any(out[4][:, :, 576:] != 0), "the index keys are all zero"
    print("OK")
"""


class TestMlaLocalProjections(CustomTestCase):
    def test_same_bits_as_every_row(self):
        if importlib.util.find_spec("jax") is None:
            self.skipTest("no jax")
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(SCRIPT)],
            capture_output=True,
            text=True,
            env=env,
            timeout=900,
        )
        self.assertIn(
            "OK",
            result.stdout.splitlines()[-1:] or [""],
            result.stdout[-2000:] + result.stderr[-3000:],
        )


if __name__ == "__main__":
    unittest.main()
