# SPDX-License-Identifier: Apache-2.0
"""``check dense``: the prefill's layer-0 dense FFN (``make_dense_ffn_sp``)
with the installed kernel config against the same config with the
``--variant`` fields changed, bit for bit (e.g. ``--variant
prefill_dense_ring_gather=true``: the TP32 ring's all-gather and the plain
matmul against XLA's all-gather, which the serving LIBTPU flags fold into a
collective-matmul loop; run it under the serving flags).

Each rank draws its own rows, residual rows and weight shards; each window
runs with every row valid and with its last rows padding. Both forms are
built and traced in one process with the module's config patched.

A standalone dense op may not get the collective-matmul loop the serving
program gets, so each window also compares the gate/up matmul over the
gathered rows as one dot against 32 row-chunk dots (the loop's split, each
rank's rows as they arrive): equal bits there mean the loop's matmul is the
plain one's.
"""

from __future__ import annotations

from sglang_tpu.k3_programs.tools import harness


def add_arguments(sub) -> None:
    parser = sub.add_parser(
        "dense",
        help="the layer-0 dense FFN, installed config vs --variant, bit for bit",
    )
    parser.add_argument(
        "--variant",
        required=True,
        help="FIELD=VALUE[,FIELD=VALUE]: the KernelConfig changes to compare",
    )
    parser.add_argument("--windows", default="512,1024,2048,4096,6144,8192")
    parser.add_argument("--seed", type=int, default=0)


def run_dense(args, records: harness.Records) -> None:
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import torch
    import torch.distributed as dist
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.k3_programs import bridge
    from sglang_tpu.k3_programs.kimi_k3 import config
    from sglang_tpu.k3_programs.kimi_k3.kernels import prefill_megakernel as k
    from sglang_tpu.k3_programs.kimi_k3.prefill import AXIS

    base = config.active()
    fields = dict(item.split("=", 1) for item in args.variant.split(",") if item)
    variant = base.replace(**fields)
    if variant == base:
        harness.fail("check dense: --variant changes nothing")
    mesh, _ = bridge.kernel_mesh(AXIS, 32)
    sharded, replicated = P(AXIS), P()
    generator = torch.Generator().manual_seed(args.seed * 1000 + harness.rank())

    def draw(shape, scale):
        value = scale * torch.randn(shape, generator=generator)
        return value.to(torch.bfloat16).to("tpu")

    def chunked_vs_whole(x, w):
        def dot(rows):
            return jax.lax.dot_general(
                rows, w[0], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )

        # A loop over the 32 row chunks, as the collective-matmul loop runs
        # (a loop keeps XLA from merging the chunk dots back into one).
        chunks = jax.lax.map(dot, x[0].reshape(32, -1, x.shape[-1]))
        return dot(x[0])[None], chunks.reshape(1, -1, chunks.shape[-1])

    failed = False
    for window in [int(w) for w in args.windows.split(",") if w]:
        rows = window // 32
        split_op = bridge.register_op(
            f"pallas::k3_check_dense_split_w{window}",
            mesh,
            chunked_vs_whole,
            (sharded, sharded),
            (sharded, sharded),
        )
        gathered = draw((1, window, 7168), 1.0)
        whole, chunked = split_op(gathered, draw((1, 7168, 2304), 7168**-0.5))
        split_differ = (
            whole.cpu().view(torch.int32) != chunked.cpu().view(torch.int32)
        ).sum()
        split_differ = torch.tensor([float(split_differ)]).to("tpu")
        dist.all_reduce(split_differ, op=dist.ReduceOp.SUM)
        split_differ = int(split_differ.cpu()[0])
        harness.log(
            f"dense w{window} gate/up as 32 row-chunk dots vs one dot: "
            + (
                f"{split_differ} FP32 elements differ"
                if split_differ
                else "bit-identical"
            )
        )
        records.add(check="dense_split", window=window, differ=split_differ)
        ops = {}
        for tag, cfg in (("base", base), ("variant", variant)):
            with mock.patch.object(k, "_config", lambda cfg=cfg: cfg):
                layer = k.make_dense_ffn_sp(mesh, seq_len=window)

            def body(*inputs, layer=layer, cfg=cfg):
                with mock.patch.object(k, "_config", lambda cfg=cfg: cfg):
                    return layer(*inputs)

            ops[tag] = bridge.register_global_op(
                f"pallas::k3_check_dense_{tag}_w{window}",
                mesh,
                body,
                (sharded,) * 4 + (replicated,),
                sharded,
            )
        inputs = (
            draw((1, rows, 7168), 1.0),
            draw((1, rows, 7168), 0.25),
            draw((1, 7168, 2304), 7168**-0.5),
            draw((1, 1152, 7168), 1152**-0.5),
        )
        for length in (window, window - window // 8 - 3):
            scalar = torch.tensor([length], dtype=torch.int32).to("tpu")
            (got,) = ops["variant"](*inputs, scalar)
            (want,) = ops["base"](*inputs, scalar)
            differ = (got.cpu().view(torch.int16) != want.cpu().view(torch.int16)).sum()
            differ = torch.tensor([float(differ)]).to("tpu")
            dist.all_reduce(differ, op=dist.ReduceOp.SUM)
            differ = int(differ.cpu()[0])
            failed |= differ != 0
            harness.log(
                f"dense w{window} length {length}: "
                + (f"{differ} BF16 elements differ" if differ else "bit-identical")
            )
            records.add(check="dense", window=window, length=length, differ=differ)
    if failed:
        harness.fail(f"check dense: {args.variant} changes the dense FFN's bits")
