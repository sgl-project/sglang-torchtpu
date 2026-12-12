#!/usr/bin/env python3
"""Debug aid: one layer, the fused kernel's intermediates (taps) vs the reference chain's, stage by stage.

    python debug_taps.py ROWS ROUTING [KIND]
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_cpu as cc  # noqa: E402  (sets the env / paths)

import numpy as np  # noqa: E402


def main():
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu

    rows, routing = int(sys.argv[1]), sys.argv[2]
    kind = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    spec, m = cc._spec()
    mk = cc._mk()
    lel_u32 = cc._ref_expert_loop(m["loop"])
    mesh = spec.mesh({}, jax.devices()[:8])
    case, names, values, ids = cc.make_case(rows, 1, routing, kind, 32768, seed=rows + 1)
    t = rows
    ref_args = {n: values[n] for n in names}
    fused_args = dict(ref_args)
    for n in cc.BIG_U32:
        fused_args[f"u.l0.{n}"] = cc._u32(values[f"l0.{n}"])

    def ref_fn(a):
        w = {k.split(".", 1)[1]: v for k, v in a.items() if k.startswith("l0.")}
        rank = a["rank"]
        residual, post, comb, _, pre, q_lora, kv = m["qa"]._boundary_qa_rope(
            a["y"], a["residual"], a["post"], a["comb"], w["attn_mix"], w["attn_scale"], w["attn_base"], a["pre"],
            w["attn_norm"], w["qa_w"], w["qa_s"], w["q_norm"], w["kv_norm"], a["positions"], a["rope_table"],
            spec.RMS_EPS, spec.HC_EPS, spec.SINKHORN, spec.NORM_EPS, spec.Q_RANK, spec.QA_EPS,
        )  # fmt: skip
        post = post.reshape(t, 4)
        q = spec._fp8_linear(q_lora[:t], w["wq_b"], w["wq_b_s"]).reshape(t, 8, 512)
        q = m["rope"].rope(q, a["positions"], a["rope_table"])
        o = cc.csa2_xla(q, a["main_words"], a["main_scales"], w["swa"], a["starts"], a["positions"], w["sink"],
                        a["inv_rope"], a["swa_meta"], a["main_counts"], 512**-0.5)  # fmt: skip
        oa = spec._fp8_linear(o.reshape(t, 4096), w["wo_a"], w["wo_a_s"])
        attn = m["twoshot"].twoshot_all_reduce(spec._fp8_linear(oa, w["wo_b"], w["wo_b_s"]), world_size=8, rank=rank)
        residual2, post2, comb2, x, pre2 = m["mhc"]._shifted_jax(
            attn, residual, post, comb, w["ffn_mix"], w["ffn_scale"], w["ffn_base"], pre, w["ffn_norm"],
            spec.RMS_EPS, spec.HC_EPS, spec.SINKHORN, spec.NORM_EPS,
        )  # fmt: skip
        return dict(qlr=q_lora[:t], q3=q.astype(jnp.float32).reshape(t * 8, 512), o3=o.astype(jnp.float32).reshape(t * 8, 512),
                    x=x[:t], res_k10=residual2[:t], attn=attn)  # fmt: skip

    def fused_fn(a):
        w = {k.split(".", 1)[1]: v for k, v in a.items() if k.startswith("l0.")}
        w.update({k.split(".", 2)[2]: v for k, v in a.items() if k.startswith("u.l0.")})
        taps = {}
        mk.segment_call(a["y"], a["residual"], a["post"], a["comb"], a["pre"], a["positions"], a["rope_table"],
                        a["inv_rope"], a["starts"], a["swa_meta"], a["main_words"], a["main_scales"], a["main_counts"],
                        [w], (a["w1"], a["w2"], a["s1"], a["s2"]), a["rank"], route_bias=a["route_bias"],
                        swa_overlay=False, taps=("qlr", "q3", "o3", "x", "res_k10"), taps_out=taps)  # fmt: skip
        out = mk.segment_call(a["y"], a["residual"], a["post"], a["comb"], a["pre"], a["positions"], a["rope_table"],
                              a["inv_rope"], a["starts"], a["swa_meta"], a["main_words"], a["main_scales"],
                              a["main_counts"], [w], (a["w1"], a["w2"], a["s1"], a["s2"]), a["rank"],
                              route_bias=a["route_bias"], swa_overlay=False)  # fmt: skip
        return {"qlr": taps["qlr"][:t], "q3": taps["q3"][: t * 8], "o3": taps["o3"][: t * 8], "x": taps["x"][:t],
                "res_k10": taps["res_k10"][:t], "y": out.y}  # fmt: skip

    with cc._interp_ctx(spec):
        pltpu.reset_tpu_interpret_mode_state()
        ref = jax.block_until_ready(cc._sharded(ref_fn, ref_args, cc._specs_for(spec, case, list(ref_args)), mesh))
    mk.build_call.cache_clear()
    with cc._interp_ctx(spec):
        pltpu.reset_tpu_interpret_mode_state()
        got = jax.block_until_ready(cc._sharded(fused_fn, fused_args, cc._specs_for(spec, case, list(fused_args)), mesh))
    # the reference MoE on the kernel's own x
    lel = lel_u32

    def moe_ref(a):
        import jax.numpy as jnp
        w = {k.split(".", 1)[1]: v for k, v in a.items() if k.startswith("l0.")}
        x, rank = a["x"], a["rank"]
        loop_rows = t + (-t % 8)
        expert_loop = lel.build_expert_loop(rows=loop_rows, topk=6, n_local=96, hidden=5120, padded_inter=1536,
                                            logical_inter=1152, act_fn=m["fe"].ACT_FN, depth=3)
        logits = jnp.dot(x, w["gate_w"], preferred_element_type=jnp.float32)
        scores = jnp.sqrt(jax.nn.softplus(logits))
        choice = scores + w["gate_bias"][None, :] + a["route_bias"]
        weights, ids = m["router"].router_topk_jax(scores, jnp.zeros((384,), jnp.float32), 6, False, 0.0, 1.0,
                                                   prescored=True, choice=choice)
        weights = weights / (jnp.sum(weights, axis=-1, keepdims=True) + 1e-20) * 1.5
        local = ids - (rank[0] // 2) * 96
        valid = (local >= 0) & (local < 96)
        weights = jnp.where(valid, weights, 0.0)
        local = jnp.where(valid, local, -1).astype(jnp.int32)
        pad = loop_rows - t
        xl, ll, wl = x, local, weights
        if pad:
            xl = jnp.pad(xl, ((0, pad), (0, 0)))
            ll = jnp.pad(ll, ((0, pad), (0, 0)), constant_values=-1)
            wl = jnp.pad(wl, ((0, pad), (0, 0)))
        routed = expert_loop(xl, ll, wl, a["w1"], a["w2"], a["s1"], a["s2"])[:t]
        gu = spec._fp8_linear(x, w["sh_w13"], w["sh_s13"]).astype(jnp.float32)
        gate = jnp.minimum(jax.nn.silu(gu[:, :288]), 10.0)
        up = jnp.clip(gu[:, 288:], -10.0, 10.0)
        shared_out = spec._fp8_linear((gate * up).astype(x.dtype), w["sh_w2"], w["sh_s2"])
        return {"y": m["twoshot"].twoshot_all_reduce(routed + shared_out, world_size=8, rank=rank),
                "routed": routed, "shared": shared_out}

    margs = dict(ref_args)
    margs["x"] = np.asarray(got["x"][0])
    from jax.sharding import PartitionSpec as P
    mspecs = cc._specs_for(spec, case, [k for k in margs if k != "x"]) 
    keys = [k for k in margs if k != "x"] + ["x"]
    with cc._interp_ctx(spec):
        pltpu.reset_tpu_interpret_mode_state()
        mref = jax.block_until_ready(cc._sharded(moe_ref, {k: margs[k] for k in keys}, mspecs + [P()], mesh))
    r = np.asarray(mref["y"][0].astype(jnp.float32)); g = np.asarray(got["y"][0].astype(jnp.float32))
    d = np.abs(g - r)
    print("MoE on the kernel's x: y rel_l2", np.linalg.norm(d) / np.linalg.norm(r), "per-row",
          np.round(np.linalg.norm(d, axis=1) / np.linalg.norm(r, axis=1), 5))
    for k in got:
        if k == "y":
            continue
        r = np.asarray(ref[k][0].astype(jnp.float32))
        g = np.asarray(got[k][0].astype(jnp.float32))
        d = np.abs(g - r)
        print(f"{k:8s} rel_l2 {np.linalg.norm(d) / max(np.linalg.norm(r), 1e-30):.3e} max_abs {d.max():.3e} "
              f"absmax {np.abs(r).max():.3e} mismatch_frac {np.mean(d > 0):.3f} finite {np.isfinite(g).all()}")
        if k in ("x", "res_k10"):
            print("   per-row mismatch frac", np.round(np.mean(d > 0, axis=1), 3), " per-row max", np.round(d.max(axis=1), 4))
        if k in ("o3", "q3") and d.max() > 0:
            per_row = (np.abs(g - r).reshape(t, 8, 512).max(axis=(1, 2)))
            print("   per-token max abs", np.round(per_row, 4))
            hd = d.reshape(t, 8, 512)
            print("   per-head max", np.round(hd.max(axis=(0, 2)), 4), " lanes>=384 max", hd[..., 384:].max(), " <384", hd[..., :384].max())


if __name__ == "__main__":
    main()
