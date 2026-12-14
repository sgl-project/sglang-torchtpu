"""Anvil recipe: the XLA relayout transposed_out_tok saves a token-major consumer.

Usage: python3 -m anvil sweep create --script benchmark/kernels/pallas_batched_rpa/anvil_out_tok_relayout.py
    --checkout <worktree> --llo all

Per rank: batched RPA's head-major output o [Hkv=2, T, G/2=4, 2, 128] bf16 (head_dim 64 in lanes 0..63)
-> token-major rows [T, Hkv * G * 64] (head h = kv * G + g). 8 ranks on one tpu7x 2x2x1 host. rows: T.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from anvil.agent_sdk.lib import JaxKernelBenchCase, Shape, compile_dim
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

TOPOLOGY = "2x2x1"
TP, KVH, G, HD = 8, 2, 8, 64


@dataclass(frozen=True, order=True)
class RShape(Shape):
    rows: int = compile_dim("query tokens per rank")


class Relayout(JaxKernelBenchCase):
    SHAPE = RShape
    GRID = {"rows": [8192]}

    def mesh(self, devices):
        return jax.sharding.Mesh(
            np.asarray(sorted(devices, key=lambda d: d.id)[:TP]), ("model",)
        )

    def inputs(self, mesh, b):
        sh = NamedSharding(mesh, P("model"))
        return {
            "o": jax.ShapeDtypeStruct(
                (TP * KVH, b.rows, G // 2, 2, 128), jnp.bfloat16, sharding=sh
            )
        }

    def step(self, weights, inputs, b):
        T = b.rows

        def body(o):
            x = o.reshape(KVH, T, G, 128)[..., :HD]
            return x.transpose(1, 0, 2, 3).reshape(T, KVH * G * HD)

        return jax.shard_map(
            body, in_specs=(P("model"),), out_specs=P("model"), check_vma=False
        )(inputs["o"])
