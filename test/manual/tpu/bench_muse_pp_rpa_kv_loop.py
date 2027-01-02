# SPDX-License-Identifier: Apache-2.0
"""Time all eight PP global RPA groups on one TPU7x core, including KV writes.

Compare the serving default with a rolled KV-head loop. Keep fused streams and
exponential offload disabled. Use --bkv 1024 to isolate the loop. Small cases
also check both paths against the existing FP32 reference. For a failed small
case use --audit-writes --cases ragged_multi_req to inspect the page writes.
"""

import argparse
import dataclasses
import functools
import json
import time

import jax
import jax.numpy as jnp
import numpy as np
import test_muse_pp_rpa_streams_verify as verify
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.attention.pallas.batched_rpa import kernel, schedule
from sglang_tpu.megakernels.muse_megakernel.prefill.pp import rpa
from sglang_tpu.megakernels.muse_megakernel.prefill.sptp import rpa as sprpa

CASES = {
    name: verify.DEFAULT_CASES[name]
    for name in (
        "short_ctx0_t1024",
        "unaligned_ctx1333_t1024",
        "ragged_multi_req",
        "partial_q_skip_pad_q",
    )
}
for ctx, live, padded in (
    (131072, 300, 1024),
    (131072, 1024, 1024),
    (524288, 1024, 1024),
    (131072, 4096, 4096),
    (131072, 8192, 8192),
):
    name = f"ctx{ctx}_q{live}"
    CASES[name] = verify.VerifyCase(
        name, (ctx,), (live,), padded, check_f32_ref=False, bench=True
    )


@functools.partial(jax.jit, donate_argnums=(0,), static_argnames=("bkv", "rolled"))
def layer(pool, qs, new_kv, lengths, pages, cu_q, dist, *, bkv, rolled):
    # The serving wrapper couples the KV loop to streams. Set the loop alone
    # before building the shared schedule, then retain every group's output.
    cfg = rpa.pp_rpa_configs(
        num_q_heads=verify.GROUP_Q_HEADS,
        num_kv_heads=verify.KV_GROUP,
        head_dim=verify.HEAD_DIM,
        total_q_tokens=qs[0].shape[1],
        num_seqs=lengths.shape[0],
        num_page_indices=pages.size,
        dtype_q=qs[0].dtype,
        dtype_kv=pool.dtype,
        page_size=verify.PAGE_SIZE,
        sm_scale=verify.SM_SCALE,
        sliding_window=None,
        blocks=(rpa.GLOBAL_BQ, bkv),
        vmem_limit_bytes=pltpu.get_tpu_info().vmem_capacity_bytes,
        skip_zero_roll_stitch=True,
        out_head_norm_eps=verify.RMS_EPS,
        streams_fused=False,
    )
    cfg = dataclasses.replace(
        cfg, serve=dataclasses.replace(cfg.serve, transposed_kv_loop=rolled)
    )
    sched = schedule.generate_rpa_metadata(
        cu_q,
        lengths,
        sprpa.extend_distribution(dist),
        cfgs=cfg,
        skip_kv_update=False,
        cp_rank=None,
        kv_lens_global=None,
    )
    outputs = []
    for g in range(verify.N_KV_GROUPS):
        out, pool, _ = kernel.rpa_kernel(
            cu_q,
            lengths,
            pages,
            sched,
            qs[g],
            new_kv[g],
            pool,
            None,
            cfgs=cfg,
            lse_hbm=None,
            cp_rank=None,
            kv_lens_global=None,
            kv_cache_row0=jnp.array([g * 2 * verify.KV_GROUP], dtype=jnp.int32),
        )
        outputs.append(out)
    return pool, outputs


def compare(case, refs, control, candidate):
    def kv_bytes(pool):
        return np.asarray(jax.lax.bitcast_convert_type(pool, jnp.uint8))

    kv_exact = np.array_equal(kv_bytes(control[0]), kv_bytes(candidate[0]))
    n = sum(case.q_lens)
    exact = True
    max_abs = 0.0
    min_cos = 1.0
    f32_cos = [1.0, 1.0] if case.check_f32_ref else None
    for g in range(verify.N_KV_GROUPS):
        a, b = [
            verify._unpack_o_tok(result[1][g], case.total_q_tokens)[:n]
            for result in (control, candidate)
        ]
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError(f"Nonfinite output in {case.name}, group {g}")
        exact &= np.array_equal(a.view(np.uint32), b.view(np.uint32))
        error, _, cosine = verify._metrics(b, a)
        max_abs = max(max_abs, error)
        min_cos = min(min_cos, cosine)
        if f32_cos is not None:
            target = verify._f32_reference_group(case, refs, g)[:n]
            if not np.isfinite(target).all():
                raise ValueError(f"Nonfinite reference in {case.name}, group {g}")
            for i, value in enumerate((a, b)):
                f32_cos[i] = min(f32_cos[i], verify._metrics(value, target)[2])

    # Match the absolute and cosine thresholds of the streams verifier.
    passed = kv_exact and max_abs < 0.05 and min_cos > 0.9995
    if f32_cos is not None:
        passed &= min(f32_cos) > 0.995
    return {
        "case": case.name,
        "kv_exact": kv_exact,
        "output_exact": exact,
        "max_abs": max_abs,
        "min_cos": min_cos,
        "f32_cos": f32_cos,
        "passed": passed,
    }


def write_errors(case, pages, before, new_kv, actual, reference):
    """Check bytes by logical region, independent of the kernel write schedule.

    The fixture gives every sequence its own permuted page IDs. Keep padding
    separate from live tokens, including page zero and stray unmapped pages.
    """
    page_size = before.shape[-1]
    table = pages.reshape(len(case.ctxs), -1)
    if (
        np.unique(table).size != table.size
        or table.min() < 1
        or table.max() >= len(before)
    ):
        raise ValueError("expected disjoint one-based page IDs")
    if before.shape != actual.shape or before.shape != reference.shape:
        raise ValueError("incompatible pools")
    if new_kv.shape[:-1] != before.shape[1:-1] or new_kv.shape[-1] < sum(case.q_lens):
        raise ValueError("incomplete KV operand")

    regions = np.zeros((len(before), page_size), dtype=np.int8)
    expected = before.copy()
    offset = 0
    for ids, ctx, count in zip(table, case.ctxs, case.q_lens, strict=True):
        for pos in range(ctx + count):
            page = ids[pos // page_size]
            lane = pos % page_size
            if pos < ctx:
                regions[page, lane] = 1
            else:
                regions[page, lane] = 2
                expected[page, ..., lane] = new_kv[..., offset + pos - ctx]
        offset += count

    def errors(other):
        diff = (actual != other).reshape(len(before), -1, page_size)
        by_lane = np.count_nonzero(diff, axis=1)
        return {
            name: int(by_lane[regions == index].sum())
            for index, name in enumerate(("unused", "prefix", "append"))
        }

    return {"vs_expected": errors(expected), "vs_default": errors(reference)}


def audit_writes(case, bkv):
    """Cross the KV block size and loop flag on small fixtures without timing."""
    qs, kv, pool, lengths, pages, cu_q, dist, _ = verify._build_pool_and_inputs(
        case, num_kv_groups=verify.N_KV_GROUPS
    )
    before = np.asarray(pool).view(np.uint8)
    operands = np.concatenate([np.asarray(group).view(np.uint8) for group in kv])
    reference = None
    passed = True
    for size in dict.fromkeys((rpa.DEFAULT_GLOBAL_BKV, bkv)):
        for rolled in (False, True):
            result, out = layer(
                pool.copy(), qs, kv, lengths, pages, cu_q, dist, bkv=size, rolled=rolled
            )
            jax.block_until_ready((result, out))
            actual = np.asarray(result).view(np.uint8)
            if reference is None:
                reference = actual
            counts = write_errors(
                case, np.asarray(pages), before, operands, actual, reference
            )
            ok = not any(counts["vs_default"].values()) and not any(
                counts["vs_expected"][key] for key in ("prefix", "append")
            )
            print(
                json.dumps(
                    {
                        "audit": case.name,
                        "bkv": size,
                        "rolled": rolled,
                        "mismatched_bytes": counts,
                        "passed": ok,
                    }
                ),
                flush=True,
            )
            passed &= ok
    return passed


def run(case, bkv, rounds, iters):
    qs, kv, pool, lengths, pages, cu_q, dist, refs = verify._build_pool_and_inputs(
        case, num_kv_groups=verify.N_KV_GROUPS
    )
    args = (qs, kv, lengths, pages, cu_q, dist)
    steps = (
        functools.partial(layer, bkv=rpa.DEFAULT_GLOBAL_BKV, rolled=False),
        functools.partial(layer, bkv=bkv, rolled=True),
    )
    results = [jax.block_until_ready(step(pool.copy(), *args)) for step in steps]
    row = compare(case, refs, *results)
    if case.bench:
        # Separate donated buffers. Compare fresh outputs above and warm up
        # both paths before alternating the order of the timed calls.
        pools = [x[0] for x in results]
        samples = [[], []]
        for r in range(rounds + 1):
            for i in (r % 2, 1 - r % 2):
                start = time.perf_counter()
                for _ in range(iters):
                    pools[i], out = steps[i](pools[i], *args)
                jax.block_until_ready((pools[i], out))
                if r:
                    samples[i].append(1000 * (time.perf_counter() - start) / iters)
        row.update(baseline_ms=samples[0], rolled_ms=samples[1])
    print(json.dumps(row, allow_nan=False), flush=True)
    return row["passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bkv", type=int, choices=rpa.VALID_GLOBAL_BKV, default=1536)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=6)
    parser.add_argument(
        "--audit-writes",
        action="store_true",
        help="Check small-case KV writes against the input bytes for both loop settings. Skip timings.",
    )
    args = parser.parse_args()
    if args.rounds < 2 or args.rounds % 2 or args.iters < 1:
        parser.error("Use a positive even round count and at least one iteration")
    if jax.default_backend() != "tpu":
        parser.error("Run on TPU")
    if args.audit_writes:
        if any(not CASES[name].check_f32_ref for name in args.cases):
            parser.error("--audit-writes requires explicit small cases")
        passed = True
        for name in args.cases:
            passed &= audit_writes(CASES[name], args.bkv)
        return 0 if passed else 1
    print(
        f"baseline={rpa.DEFAULT_GLOBAL_BKV} rolled={args.bkv} "
        f"groups={verify.N_KV_GROUPS} rounds={args.rounds} iters={args.iters}",
        flush=True,
    )
    passed = True
    for case in args.cases:
        passed &= run(CASES[case], args.bkv, args.rounds, args.iters)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
