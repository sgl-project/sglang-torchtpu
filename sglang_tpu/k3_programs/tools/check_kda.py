# SPDX-License-Identifier: Apache-2.0
"""``check kda``: the fused prefill KDA layer (``make_norm_gather_kda_sp``:
residual mixture and RMSNorm, window all-gather, chunked delta rule, output
projection and reduce-scatter) with the installed kernel config against the
same config with the ``--variant`` fields changed, bit for bit.

Each rank draws its own residual rows, earlier blocks, layer weights (two
layers: ``--slots`` picks which run, slot 0 replacing the partial sum at the
start of a residual block) and incoming states; a window packs ``count``
sequences, the last ending inside a tile, each with a checkpoint. Every
output (normalized rows, the gathered window, attended rows, final and
checkpoint states, the layer output) must match: a restructuring that keeps
each operation and its order gives the same bits. Interpret mode on a CPU
can't show this (the CPU compiler may reorder FP math between the two
kernel bodies), so the comparison runs on the TPU.
"""

from __future__ import annotations

from sglang_tpu.k3_programs.tools import harness

OUTPUTS = (
    "normalized",
    "gathered",
    "attended",
    "rec",
    "hist",
    "output",
    "rec_at",
    "hist_at",
)


def add_arguments(sub) -> None:
    parser = sub.add_parser(
        "kda", help="the fused KDA layer, installed config vs --variant, bit for bit"
    )
    parser.add_argument(
        "--variant",
        required=True,
        help="FIELD=VALUE[,FIELD=VALUE]: the KernelConfig changes to compare",
    )
    parser.add_argument("--windows", default="512,2048,8192")
    parser.add_argument("--slots", default="0,1", help="layer slots (of two) to run")
    parser.add_argument("--seed", type=int, default=0)


def _descriptor(window, count):
    """Offsets | lengths | checkpoint positions of ``count`` packed
    sequences: equal page-aligned shares, the last ending inside a tile."""
    share = window // count
    offsets = [s * share for s in range(count)]
    lengths = [share] * (count - 1) + [share - 37]
    checkpoints = [(s % 3) * 128 % share for s in range(count)]
    return offsets + lengths + checkpoints


def run_kda(args, records: harness.Records) -> None:
    from unittest import mock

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
        harness.fail("check kda: --variant changes nothing")
    mesh, _ = bridge.kernel_mesh(AXIS, 32)
    sharded, replicated = P(AXIS), P()
    bf16, f32 = torch.bfloat16, torch.float32
    families = (  # name, per-layer shape, dtype, scale
        ("k_gate", (7168, 128), bf16, 7168**-0.5),
        ("k_fb", (128, 384), bf16, 128**-0.5),
        ("k_projection", (7168, 1664), bf16, 7168**-0.5),
        ("k_conv", (4, 3, 3, 128), f32, 0.5),
        ("k_a_log", (3, 1), f32, 0.5),
        ("k_dt", (3, 128), f32, 0.5),
        ("k_norm", (8, 128), f32, 0.1),
        ("k_o", (384, 7168), bf16, 384**-0.5),
    )
    names = tuple(name for name, *_ in families)
    generator = torch.Generator().manual_seed(args.seed * 1000 + harness.rank())

    def draw(shape, dtype, scale, offset=0.0):
        value = offset + scale * torch.randn(shape, generator=generator)
        return value.to(dtype).to("tpu")

    failed = False
    for window in [int(w) for w in args.windows.split(",") if w]:
        rows = window // 32
        count = max(1, min(4, window // 512))
        ops = {}
        for tag, cfg in (("base", base), ("variant", variant)):
            with mock.patch.object(k, "_config", lambda cfg=cfg: cfg):
                layer = k.make_norm_gather_kda_sp(mesh, seq_len=window, segments=count)

            def body(prefix, blocks, folded, norm, *rest, layer=layer, cfg=cfg):
                weights = dict(zip(names, rest[: len(names)]))
                with mock.patch.object(k, "_config", lambda cfg=cfg: cfg):
                    return layer(
                        prefix, blocks, folded, norm, weights, *rest[len(names) :]
                    )

            ops[tag] = bridge.register_global_op(
                f"pallas::k3_check_kda_{tag}_w{window}",
                mesh,
                body,
                (sharded,) * (4 + len(names) + 2) + (replicated,) * 4,
                (sharded, replicated) + (sharded,) * 6,
            )
        prefix = draw((1, rows, 7168), bf16, 1.0)
        blocks = draw((1, 8, rows, 7168), bf16, 1.0)
        folded = draw((1, 1, 7168), f32, 0.02)
        norm = draw((1, 1, 7168), bf16, 0.1, 1.0)
        weights = [
            draw((1, 2, *shape), dtype, scale, 1.0 if name == "k_norm" else 0.0)
            for name, shape, dtype, scale in families
        ]
        rec = draw((1, count, 3, 128, 128), f32, 0.1)
        hist = draw((1, count, 3, 3, 3, 128), bf16, 0.5)
        desc = torch.tensor(_descriptor(window, count), dtype=torch.int32).to("tpu")
        length = torch.tensor([window - 37], dtype=torch.int32).to("tpu")
        active = torch.tensor([3], dtype=torch.int32).to("tpu")
        for slot in [int(s) for s in args.slots.split(",") if s]:
            scalars = (
                active,
                length,
                torch.tensor([slot], dtype=torch.int32).to("tpu"),
            )
            inputs = (prefix, blocks, folded, norm, *weights, rec, hist, *scalars, desc)
            got = ops["variant"](*inputs)
            want = ops["base"](*inputs)
            counts = []
            for a, b in zip(got, want):
                view = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
                counts.append((a.cpu().view(view) != b.cpu().view(view)).sum().item())
            counts = torch.tensor(counts, dtype=f32).to("tpu")
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            counts = [int(c) for c in counts.cpu().tolist()]
            failed |= any(counts)
            harness.log(
                f"kda w{window} slot {slot}: "
                + (
                    ", ".join(f"{n} {c} differ" for n, c in zip(OUTPUTS, counts) if c)
                    or f"all {len(OUTPUTS)} outputs bit-identical"
                )
            )
            for name, differ in zip(OUTPUTS, counts):
                records.add(
                    check="kda", window=window, slot=slot, output=name, differ=differ
                )
    if failed:
        harness.fail(f"check kda: {args.variant} changes the KDA layer's bits")
