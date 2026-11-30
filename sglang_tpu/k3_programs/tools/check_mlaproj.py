# SPDX-License-Identifier: Apache-2.0
"""``check mlaproj``: the dense prefill MLA's projections with the shared
ones on each rank's own rows (``mla_projections_sharded``,
``KernelConfig.prefill_mla_local_projections``) against every rank
projecting every row (``mla_projections`` and the DSA index keys), on the
same random window and weights.

Reported per window and output (queries, keys, values, output gates, the
latents with their index keys): the share of BF16 elements that differ and
the largest difference. Both forms do the same math for each token; any
difference comes from the compiler adding a row's FP32 products or its norm
sums in another order. ``--require-identical`` fails on any difference.
"""

from __future__ import annotations

from sglang_tpu.k3_programs.tools import harness


def add_arguments(sub) -> None:
    parser = sub.add_parser(
        "mlaproj", help="the MLA shared projections on each rank's rows vs all rows"
    )
    parser.add_argument("--windows", default="512,2048,8192")
    parser.add_argument("--require-identical", action="store_true")
    parser.add_argument("--seed", type=int, default=0)


def run_mlaproj(args, records: harness.Records) -> None:
    import jax
    import jax.numpy as jnp
    import torch
    import torch.distributed as dist
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.k3_programs import bridge
    from sglang_tpu.k3_programs.kimi_k3.kernels import dsa_decode
    from sglang_tpu.k3_programs.kimi_k3.kernels import prefill_megakernel as k
    from sglang_tpu.k3_programs.kimi_k3.prefill import AXIS

    mesh, _ = bridge.kernel_mesh(AXIS, 32)
    sharded, replicated = P(AXIS), P()
    shapes = {  # per rank; the shared ones are the same on every rank
        "query_down_projection": (7168, 1536),
        "query_up_projection": (1536, 768),
        "key_value_down_projection": (7168, 640),
        "key_value_up_projection": (512, 768),
        "output_gate_projection": (7168, 384),
        "query_normalization": (1, 1536),
        "key_value_normalization": (1, 512),
        "index_key_projection": (7168, 128),
        "index_key_norm": (2, 128),
    }
    shared = (
        "query_down_projection",
        "key_value_down_projection",
        "query_normalization",
        "key_value_normalization",
        "index_key_projection",
        "index_key_norm",
    )
    names = tuple(shapes)
    outputs = ("query", "key", "value", "gate", "latent")

    def local(hidden, *weights):
        w = {n: v[0] for n, v in zip(names, weights)}
        projections = k.ProjectionWeights(*(w[n] for n in k._PROJECTION_NAMES))
        index = (w["index_key_projection"], w["index_key_norm"])
        query, key, value, gate, latent = k.mla_projections(
            hidden, projections, return_latent=True, query_scale=k.SCALE_LOG2
        )
        raw = (
            jnp.dot(hidden, index[0], preferred_element_type=jnp.float32)
            .astype(jnp.bfloat16)
            .astype(jnp.float32)
        )
        norm = index[1].astype(jnp.float32)
        index_key = dsa_decode.layer_norm(raw, norm[0:1], norm[1:2], 1e-5)
        latent = jnp.concatenate((latent, index_key.astype(jnp.bfloat16)), axis=-1)
        every = (query, key, value, gate, latent)
        own = k.mla_projections_sharded(
            hidden, projections, index_key=index, query_scale=k.SCALE_LOG2
        )
        return tuple(x[None] for x in every + tuple(own))

    run = jax.jit(
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(replicated,) + (sharded,) * len(names),
            out_specs=(sharded,) * (2 * len(outputs)),
            check_vma=False,
        )
    )
    # Every rank draws the same shared weights and window, its own head weights.
    common = torch.Generator().manual_seed(args.seed)
    own = torch.Generator().manual_seed(args.seed * 1000 + 1 + harness.rank())
    weights = []
    for name, shape in shapes.items():
        generator = common if name in shared else own
        if name.endswith(("normalization", "norm")):
            value = 1 + 0.1 * torch.randn((1, *shape), generator=generator)
        else:
            value = torch.randn((1, *shape), generator=generator) / shape[0] ** 0.5
        weights.append(value.to(torch.bfloat16).to("tpu"))
    failed = False
    for window in [int(w) for w in args.windows.split(",") if w]:
        op = bridge.register_global_op(
            f"pallas::k3_check_mlaproj_w{window}",
            mesh,
            run,
            (replicated,) + (sharded,) * len(names),
            (sharded,) * (2 * len(outputs)),
        )
        hidden = torch.randn((window, 7168), generator=common).to(torch.bfloat16)
        results = op(hidden.to("tpu"), *weights)
        for i, name in enumerate(outputs):
            want, got = results[i], results[len(outputs) + i]
            differ = (got.view(torch.int16) != want.view(torch.int16)).sum().float()
            peak = (got.float() - want.float()).abs().max().reshape(1)
            dist.all_reduce(differ, op=dist.ReduceOp.SUM)
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            share = float(differ.cpu()) / (32 * want.numel())
            peak = float(peak.cpu()[0])
            identical = share == 0
            failed |= args.require_identical and not identical
            harness.log(
                f"mlaproj w{window} {name}: "
                + (
                    "bit-identical"
                    if identical
                    else f"{100 * share:.5f}% of BF16 elements differ, "
                    f"max |diff| {peak:.3e}"
                )
            )
            records.add(
                check="mlaproj", window=window, output=name, differ=share, max_abs=peak
            )
    if failed:
        harness.fail("check mlaproj: the sharded projections differ")
