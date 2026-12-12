#!/usr/bin/env python3
"""results_lower.json + results_numerics.json -> results.md (the tables NOTES.md §5 quotes)."""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    path = os.path.join(HERE, name)
    return json.load(open(path)) if os.path.exists(path) else {}


def main():
    lo, nu_all = load("results_lower.json"), load("results_numerics.json")
    nu = nu_all.get("numerics", {})
    out = ["# Rung 1 / rung 2 CPU check results", ""]
    env = nu_all.get("env") or lo.get("env") or {}
    out += [f"jax {env.get('jax')}, {env.get('devices')} CPU devices, tree {env.get('tree')} @ {env.get('tree_head')}, "
            f"XLA_FLAGS `{env.get('xla_flags')}`", ""]  # fmt: skip
    if "lower" in lo:
        out += ["## Lowering for tpu7x (the lab's export stage; in-process export for the Mosaic calls)", "",
                "| case | rung 1: ok / Mosaic calls | rung 2: ok / Mosaic calls | baseline Mosaic calls | rung-2 call (collective id, scoped VMEM, body KB) |",
                "|---|---|---|---|---|"]  # fmt: skip
        for key, v in lo["lower"]["lab_export"].items():
            r1, r2, base = v.get("rung1", {}), v.get("rung2", {}), v.get("baseline", {})
            mk = lo["lower"]["inproc"].get(key, {}).get("rung2", {}).get("mk", [])
            mks = ", ".join(f"id {c['collective_id']}, {c['vmem_mib']} MiB, {c['body'] // 1000} KB" for c in mk[:1])
            def cell(r):
                if not r:
                    return ""
                return f"{r.get('ok')} / {r.get('n_kernels')}" + ("" if r.get("ok") else f" {r.get('error_kind')}: {str(r.get('error'))[:120]}")
            out.append(f"| {key} | {cell(r1)} | {cell(r2)} | {base.get('n_kernels', '')} | {mks} |")
        out += ["", "VMEM budget (L = 5):", ""]
        for rows, b in lo["lower"]["budget"].items():
            out.append(f"- rows {rows}: declared {b['declared_mib']} MiB (ring + mix buffer {b['ring_mib']}), limit "
                       f"{b['limit_mib']} MiB, SMEM {b['smem_kib']} KiB; largest {b['top']}")
    if "csa2" in lo:
        out += ["", "## csa2 XLA model vs the repository's dense float64 reference", ""]
        for k, v in lo["csa2"].items():
            if "negative_controls" in v:
                out.append(f"- {k} (main counts 0, sink x4 + 2): rel L2 {v['rel_l2']:.2e}; the model with a deliberate error: "
                           + ", ".join(f"{n} {x:.2e}" for n, x in v["negative_controls"].items()))
            else:
                out.append(f"- {k}: rel L2 {v['rel_l2']:.2e}, max abs {v['max_abs']:.3g} (reference |max| {v['ref_absmax']:.3g})")
    if "cases" in nu:
        out += ["", f"## Numerics (Pallas TPU interpret mode, 8 CPU devices, {nu.get('e_local')} experts / device)", "",
                "Columns: rel L2 / elements outside the pack TOLERANCE (rtol = atol = 5e-2). Stage cases: one layer, "
                "rung 1, the reference chain's intermediates included (q_lora, roped q, attention output, K-10 "
                "residual, MoE input x). Segment cases: rung 2 (one call) vs the reference chain, and rung 2 vs rung 1 "
                "(L calls) bit for bit.", "",
                "| case | n_u per EP rank | q_lora | q | attention | K-10 residual | x | y | residual | post / comb / pre | kv | ranks identical | rung 2 == rung 1 | races |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for key, v in nu["cases"].items():
            if "error" in v:
                out.append(f"| {key} | ERROR {v['error'][:300]} |||||||||||||")
                continue
            r = v.get("vs_ref", {})

            def f(k):
                return f"{r[k]['rel_l2']:.1e} / {r[k]['tol_fail']}" if k in r else ""

            gates = " ; ".join(f"{r[k]['rel_l2']:.0e}" for k in ("post", "comb", "pre") if k in r)
            eq = v.get("rung2_eq_rung1")
            out.append(f"| {key} | {v.get('n_u_per_ep')} | {f('t_qlr')} | {f('t_q3')} | {f('t_o3')} | {f('t_res_k10')} | "
                       f"{f('t_x')} | {f('y')} | {f('residual')} | {gates} | {f('kv')} | "
                       f"{'' if 'rank_spread' not in v else v['rank_spread'] == 0} | {'' if eq is None else all(eq.values())} | "
                       f"{'' if v.get('races') is None else v['races']} |")  # fmt: skip
        if "knobs" in nu:
            out += ["", f"Schedule independence on `{nu['knobs']['case']}` (bit-identical to the default):", ""]
            out += [f"- {k}: {v}" for k, v in nu["knobs"]["bit_identical"].items()]
        if "control" in nu:
            c = nu["control"]
            out += ["", f"Control ({c['case']}): {c['what']}: " + ", ".join(
                f"{k} {v['rel_l2']:.1e} / {v['tol_fail']}" for k, v in c["outputs"].items())]  # fmt: skip
        out += ["", f"Race-detector control kernel: {nu.get('race_control')}", "", f"Note: {nu.get('note', '')}"]
    open(os.path.join(HERE, "results.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
