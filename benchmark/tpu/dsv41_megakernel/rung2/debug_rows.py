#!/usr/bin/env python3
"""Debug aid: per-row errors of the full layer chain (fused vs reference), and the reference's own sensitivity:
the reference chain run again with ONE bf16 ulp added to one element of the input residual.

    python debug_rows.py ROWS LAYERS ROUTING [SEG]
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_cpu as cc  # noqa: E402

import numpy as np  # noqa: E402


def stats(name, r, g, t):
    d = np.abs(g - r)
    spec, _ = cc._spec()
    tol = spec.TOLERANCE
    bad = ~(d <= tol["atol"] + tol["rtol"] * np.abs(r))
    rows = d.reshape(t, -1) if d.shape[0] == t else d.reshape(d.shape[0], t, -1).transpose(1, 0, 2).reshape(t, -1)
    rr = r.reshape(rows.shape)
    rel_rows = np.linalg.norm(rows, axis=1) / np.maximum(np.linalg.norm(rr, axis=1), 1e-30)
    print(f"  {name:9s} rel_l2 {np.linalg.norm(d) / max(np.linalg.norm(r), 1e-30):.2e} tol_fail {int(bad.sum())} "
          f"rms_ref {np.sqrt(np.mean(r * r)):.3g}  per-row rel " + " ".join(f"{x:.1e}" for x in rel_rows))


def main():
    import jax
    import jax.numpy as jnp
    import ml_dtypes
    from jax.experimental.pallas import tpu as pltpu

    rows, layers, routing = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    seg = int(sys.argv[4]) if len(sys.argv) > 4 else layers
    spec, m = cc._spec()
    mk = cc._mk()
    lel_u32 = cc._ref_expert_loop(m["loop"])
    mesh = spec.mesh({}, jax.devices()[:8])
    case, names, values, ids = cc.make_case(rows, layers, routing, 2, 32768, seed=rows + layers)
    ref_args = {n: values[n] for n in names}
    fused_args = dict(ref_args)
    for li in range(layers):
        for n in cc.BIG_U32:
            fused_args[f"u.l{li}.{n}"] = cc._u32(values[f"l{li}.{n}"])
    kinds = (2,) * layers
    with cc._interp_ctx(spec):
        pltpu.reset_tpu_interpret_mode_state()
        ref = jax.block_until_ready(cc._sharded(cc.ref_chain(spec, m, lel_u32, case, False, True, kinds), ref_args,
                                                cc._specs_for(spec, case, list(ref_args)), mesh))  # fmt: skip
        pert_args = dict(ref_args)
        res = np.array(ref_args["residual"])
        bits = res.view(np.uint16)
        bits[2, 7] += 1  # one bf16 ulp in one element of the input residual
        pert_args["residual"] = bits.view(ml_dtypes.bfloat16)
        pltpu.reset_tpu_interpret_mode_state()
        pert = jax.block_until_ready(cc._sharded(cc.ref_chain(spec, m, lel_u32, case, False, True, kinds), pert_args,
                                                 cc._specs_for(spec, case, list(pert_args)), mesh))  # fmt: skip
    mk.build_call.cache_clear()
    with cc._interp_ctx(spec):
        pltpu.reset_tpu_interpret_mode_state()
        got = jax.block_until_ready(cc._sharded(cc.fused_chain(mk, case, {}, seg, False, True, kinds), fused_args,
                                                cc._specs_for(spec, case, list(fused_args)), mesh))  # fmt: skip
    f = lambda x: np.asarray(x[0].astype(jnp.float32))  # noqa: E731
    print(f"fused (seg {seg}) vs reference:")
    for k in ("y", "residual", "post", "pre", "kv"):
        stats(k, f(ref[k]), f(got[k]), rows)
    print("reference with 1 ulp on residual[2, 7] vs reference:")
    for k in ("y", "residual", "post", "pre", "kv"):
        stats(k, f(ref[k]), f(pert[k]), rows)


if __name__ == "__main__":
    main()
