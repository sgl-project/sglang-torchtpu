# SPDX-License-Identifier: Apache-2.0
"""``check embed``: the prefill embedding (``make_embedding_sp``) as the
installed kernel config runs it (``KernelConfig.prefill_embedding_ring``)
against its XLA form (FP32 ``psum_scatter``), and the TP32 ring
reduce-scatter (``_ring_reduce_scatter_local``) against ``psum_scatter`` on
random FP32 partials, the layer-0 dense FFN's reduction
(``KernelConfig.prefill_dense_ring``).

The embedding draws random token IDs (most in the first vocabulary shard, as
in real text; a few past the vocabulary) over a random BF16 table with signed
zeros, once with every row valid and once with the last rows padding: the
outputs must match bit for bit, since one rank holds each token's row and the
others add zeros. The ring adds the dense partials in another FP32 order than
XLA, so its sums may differ in the last places: the relative L2 distance, the
largest difference and the share of BF16 outputs that differ are reported,
failing above ``--tolerance``.
"""

from __future__ import annotations

from sglang_tpu.k3_programs.tools import harness


def add_arguments(sub) -> None:
    parser = sub.add_parser(
        "embed", help="the prefill embedding and the TP32 ring against psum_scatter"
    )
    parser.add_argument("--windows", default="512,1024,2048,4096,6144,8192")
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=0)


def run_embed(args, records: harness.Records) -> None:
    import jax
    import jax.numpy as jnp
    import torch
    import torch.distributed as dist
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.k3_programs import bridge
    from sglang_tpu.k3_programs.kimi_k3 import config
    from sglang_tpu.k3_programs.kimi_k3.kernels import prefill_megakernel as k
    from sglang_tpu.k3_programs.kimi_k3.prefill import AXIS

    path = "ring" if config.active().prefill_embedding_ring else "psum_scatter"
    mesh, _ = bridge.kernel_mesh(AXIS, 32)
    tables = k._sp_ring_tables(mesh)
    sharded, replicated = P(AXIS), P()
    vocab = 5120
    generator = torch.Generator().manual_seed(args.seed * 1000 + harness.rank())
    failed = False

    def xla_embedding(seq_len):
        rows = seq_len // 32

        def local(tokens, embedding, length):
            rank = jax.lax.axis_index(AXIS)
            ids = jax.lax.all_gather(tokens[0], AXIS).reshape(seq_len) - rank * vocab
            matched = (ids >= 0) & (ids < vocab)
            partial = jnp.where(
                matched[:, None], embedding[0][jnp.clip(ids, 0, vocab - 1)], 0
            ).astype(jnp.float32)
            hidden = jax.lax.psum_scatter(
                partial, AXIS, scatter_dimension=0, tiled=True
            ).astype(jnp.bfloat16)
            index = k.sp_token_index(rank, jnp.arange(rows), k.window_stripe(rows))
            return jnp.where((index < length[0])[:, None], hidden, 0)[None]

        return jax.jit(
            jax.shard_map(
                local,
                mesh=mesh,
                in_specs=(sharded, sharded, replicated),
                out_specs=sharded,
                check_vma=False,
            )
        )

    def local_reductions(part):
        ring = k._ring_reduce_scatter_local(
            part[0], tables, collective_id=46, dtype=jnp.float32
        )
        xla = jax.lax.psum_scatter(part[0], AXIS, scatter_dimension=0, tiled=True)
        return ring[None], xla[None]

    reductions = jax.jit(
        jax.shard_map(
            local_reductions,
            mesh=mesh,
            in_specs=sharded,
            out_specs=(sharded, sharded),
            check_vma=False,
        )
    )
    for window in [int(w) for w in args.windows.split(",") if w]:
        rows = window // 32
        ops = {
            tag: bridge.register_global_op(
                f"pallas::k3_check_embed_{tag}_w{window}",
                mesh,
                body,
                (sharded, sharded, replicated),
                sharded,
            )
            for tag, body in (
                ("kernel", k.make_embedding_sp(mesh, seq_len=window)),
                ("xla", xla_embedding(window)),
            )
        }
        reduce = bridge.register_global_op(
            f"pallas::k3_check_embed_ring_w{window}",
            mesh,
            reductions,
            (sharded,),
            (sharded, sharded),
        )
        # 60% of real text's tokens fall in the first 5120-entry shard.
        ids = torch.randint(0, 32 * vocab, (1, rows), generator=generator)
        hot = torch.rand((1, rows), generator=generator) < 0.6
        ids = torch.where(hot, ids % vocab, ids)
        ids[0, :2] = 32 * vocab + torch.arange(2)  # past the vocabulary
        table = torch.randn((1, vocab, 7168), generator=generator).to(torch.bfloat16)
        table[0, ::7, ::5] = -0.0
        ids, table = ids.to(torch.int32).to("tpu"), table.to("tpu")
        for length in (window, window - window // 8 - 3):
            scalar = torch.tensor([length], dtype=torch.int32).to("tpu")
            (got,) = ops["kernel"](ids, table, scalar)
            (want,) = ops["xla"](ids, table, scalar)
            same = torch.equal(
                got.cpu().view(torch.int16), want.cpu().view(torch.int16)
            )
            same = torch.tensor([0.0 if same else 1.0]).to("tpu")
            dist.all_reduce(same, op=dist.ReduceOp.SUM)
            exact = float(same.cpu()[0]) == 0
            failed |= not exact
            harness.log(
                f"embed ({path}) w{window} length {length}: "
                f"{'bit-identical' if exact else 'DIFFERS'}"
            )
            records.add(
                check="embed", path=path, window=window, length=length, exact=exact
            )
        partials = torch.randn((1, window, 7168), generator=generator).to("tpu")
        ring, xla = reduce(partials)
        diff = ring - xla
        stats = torch.stack(
            (
                diff.square().sum(),
                xla.square().sum(),
                (ring.to(torch.bfloat16) != xla.to(torch.bfloat16)).sum().float(),
            )
        )
        peak = diff.abs().max().reshape(1)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        stats = stats.cpu().numpy()
        rel = float((stats[0] / max(stats[1], 1e-30)) ** 0.5)
        share = float(stats[2]) / (window * 7168)
        ok = rel <= args.tolerance
        failed |= not ok
        harness.log(
            f"ring w{window}: rel L2 {rel:.2e}, max |diff| "
            f"{float(peak.cpu()[0]):.3e}, BF16 outputs differing {100 * share:.4f}% "
            f"{'ok' if ok else 'FAIL'}"
        )
        records.add(
            check="ring",
            window=window,
            rel_l2=rel,
            max_abs=float(peak.cpu()[0]),
            bf16_differ=share,
        )
    if failed:
        harness.fail("check embed: the embedding or the TP32 ring departs from XLA")
