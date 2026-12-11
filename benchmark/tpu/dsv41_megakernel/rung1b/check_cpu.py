#!/usr/bin/env python3
"""CPU checks for the rung-1b code option (kernel.py next to this file), no TPU:

  lower     the Perf Lab export stage (bench_runner.py --stage export, the lab's own code) of the variant and of the
            baseline for rows 6/12/24 x layers 1/2 (+ knob variants), plus an in-process export of each case that reads
            the Mosaic custom calls (names, collective ids, VMEM limits) out of the lowered module;
  numerics  the fused span vs the unfused production span (router -> local_expert_loop + XLA shared expert -> two-shot
            all-reduce -> next layer's K-9 _boundary_qa_rope), both in Pallas TPU interpret mode over 8 CPU devices
            (XLA_FLAGS=--xla_force_host_platform_device_count=8), rows 6/12/24 x routing uniform / skewed / empty-rank,
            the last-layer (no seam) form, the knob variants, and a race-detector run with its control.

Interpret mode cannot take a ref bitcast inside a DMA (BitcastTransform has no `indices`): the expert tables (both
kernels) and the router weight, wqkv_a and the mix weight (fused kernel only) are therefore handed over pre-bitcast to
uint32 with pltpu.bitcast (the same packing the kernels' value bitcasts undo); the reference expert loop is the
production source with its one HBM bitcast line removed. On TPU the fused kernel bitcasts the HBM refs itself. The expert tables hold E_LOCAL experts per device instead of 96 (memory); routing only picks those.

    XLA_FLAGS=--xla_force_host_platform_device_count=8 python check_cpu.py [--only lower|numerics] [--quick]
Writes results.json and results.md next to this file.
"""

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import time
import traceback
import types

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.join(HERE, "pack")  # a copy of ~/.perf-lab/imports/I-29 (pack.toml + spec.py), unchanged
TREE = os.environ.setdefault("SGLANG_TORCHTPU_TREE", os.path.expanduser("~/work/sglang-torchtpu-mk-rung1b"))
RUNNER = os.path.expanduser("~/work/sglang-tools/tools/perf_lab/perflab/runner/bench_runner.py")
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
for p in (HERE, PACK):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

E_LOCAL = 12  # experts per device in the reduced tables (routing never picks local ids >= E_LOCAL)


# ------------------------------------------------------------------------------------------------ lowering
def lab_export(case, cfg, variant=True):
    """The lab's export stage, as a subprocess (fresh jax, the runner's own code)."""
    out = os.path.join(HERE, ".export.json")
    cmd = [sys.executable, RUNNER, "--pack", PACK, "--stage", "export", "--case", json.dumps(case), "--cfg",
           json.dumps(cfg), "--devices", "8", "--out", out]  # fmt: skip
    if variant:
        cmd += ["--variant", os.path.join(HERE, "kernel.py")]
    env = dict(os.environ, XLA_FLAGS="--xla_force_host_platform_device_count=8", JAX_PLATFORMS="cpu")
    t0 = time.time()
    subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=900)
    try:
        res = json.load(open(out))
    finally:
        if os.path.exists(out):
            os.remove(out)
    keep = ("ok", "kernel_hash", "n_kernels", "error_kind", "error")
    return {**{k: res[k] for k in keep if k in res}, "wall_s": round(time.time() - t0, 1)}


def mosaic_calls(text):
    """(name, collective_id, scoped VMEM bytes) of every Mosaic custom call in a lowered module."""
    import re

    calls = []
    for m in re.finditer(r'backend_config = "((?:[^"\\]|\\.)*)"(?:, kernel_name = "([^"]*)")?', text):
        un = re.sub(r"\\([0-9A-Fa-f]{2})", lambda h: chr(int(h.group(1), 16)), m.group(1))
        try:
            outer = json.loads(un)
            cfg = outer["custom_call_config"]
        except (ValueError, KeyError, TypeError):
            continue
        vmem = [c.get("size") for c in outer.get("scoped_memory_configs", []) if c.get("memory_space") == 1]
        calls.append(dict(name=m.group(2), collective_id=cfg.get("collective_id"), vmem=vmem[0] if vmem else None))
    return calls


def inproc_export(case, cfg):
    """Export of the variant as the lab's export stage does it, keeping the module text."""
    import jax
    from jax.sharding import NamedSharding

    import kernel
    import spec

    devices = jax.devices()[:8]
    mesh = spec.mesh(case, devices)
    shapes = spec.input_specs(case)
    specs = spec.in_specs(case)
    abstract = [jax.ShapeDtypeStruct(s, dt, sharding=NamedSharding(mesh, sp)) for (s, dt), sp in zip(shapes, specs)]
    from jax._src import config as jax_config

    with spec.export_context(), jax_config.export_ignore_forward_compatibility(True):
        fn = kernel.build(case, cfg, mesh)
        exported = jax.export.export(jax.jit(fn), platforms=["tpu"])(*abstract)
        text = exported.mlir_module()
    calls = mosaic_calls(text)
    mk = [c for c in calls if c["name"] and "moe_seam_mk" in c["name"]]
    return dict(n_kernels=len(calls), mk=mk, names=sorted({c["name"] for c in calls if c["name"]}),
                collective_ids=sorted({c["collective_id"] for c in calls if c["collective_id"] is not None}))  # fmt: skip


def run_lower(quick):
    import kernel

    rows_list = (24,) if quick else (6, 12, 24)
    res = {"budget": {}, "lab_export": {}, "inproc": {}}
    for rows in (6, 12, 24):
        res["budget"][rows] = {k: kernel.vmem_budget(rows, with_seam=s) for k, s in (("seam", True), ("noseam", False))}
    base = dict(ratio=2, routing="random", id_pool=64, context=32768)
    for rows in rows_list:
        for layers in (1, 2):
            case = dict(base, rows=rows, layers=layers)
            key = f"r{rows}-L{layers}"
            res["lab_export"][key] = {"variant": lab_export(case, {}), "baseline": lab_export(case, {}, variant=False)}
            res["inproc"][key] = inproc_export(case, {})
            print("lower", key, res["lab_export"][key], flush=True)
    if not quick:  # longer chains, ratio-1 layers, uniform routing (variant only)
        for extra in (dict(rows=6, layers=4, routing="uniform"), dict(rows=24, layers=5),
                      dict(rows=24, layers=8, ratio=1), dict(rows=12, layers=8, ratio=1, routing="uniform")):  # fmt: skip
            case = dict(base, **extra)
            key = f"r{case['rows']}-L{case['layers']}-ratio{case['ratio']}-{case['routing']}"
            res["lab_export"][key] = {"variant": lab_export(case, {})}
            print("lower", key, res["lab_export"][key], flush=True)
    case = dict(base, rows=24, layers=2)
    for cfg in ({"mk_shared": 0}, {"mk_strided": 0}, {"expert_loop_depth": 4}, {"expert_loop_depth": 2}):
        key = "r24-L2 " + json.dumps(cfg)
        res["lab_export"][key] = {"variant": lab_export(case, cfg)}
        print("lower", key, res["lab_export"][key], flush=True)
    return res


# ------------------------------------------------------------------------------------------------ numerics
def _setup():
    import jax  # noqa: F401
    import spec

    m = spec._modules()
    return spec, m


def _u32(a):
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu

    return np.asarray(jax.jit(lambda v: pltpu.bitcast(v, jnp.uint32))(jnp.asarray(a)))


def _ref_expert_loop(lel):
    """local_expert_loop with the HBM ref bitcast removed (tables arrive as uint32): the rest is the production code."""
    import inspect

    src = inspect.getsource(lel)
    line = "w1u, w2u = w1_hbm.bitcast(jnp.uint32), w2_hbm.bitcast(jnp.uint32)"
    assert src.count(line) == 1, "local_expert_loop changed: update the check"
    mod = types.ModuleType("local_expert_loop_u32")
    exec(compile(src.replace(line, "w1u, w2u = w1_hbm, w2_hbm"), lel.__file__ + ":u32", "exec"), mod.__dict__)
    return mod


def routing_ids(rows, routing, rng):
    """[rows, 6] global expert ids (local id < E_LOCAL on its EP rank), distinct per row."""
    ids = np.zeros((rows, 6), np.int64)
    for r in range(rows):
        if routing == "uniform":  # picks cycle over the 4 EP ranks
            k = r * 6 + np.arange(6)
            eps, loc = k % 4, (k // 4) % E_LOCAL
        elif routing == "skewed":  # EP rank 0 takes half the picks, ranks 1-3 one each
            eps = np.array([0, 0, 0, 1, 2, 3])
            loc = np.concatenate([rng.choice(E_LOCAL, 3, replace=False), rng.choice(E_LOCAL, 3)])
        elif routing == "empty":  # EP rank 3 (ranks 6, 7) gets no expert: n_u = 0, only the flush sends
            eps = np.array([0, 0, 1, 1, 2, 2])
            loc = np.concatenate([rng.choice(E_LOCAL, 2, replace=False) for _ in range(3)])
        elif routing == "few":  # one row-block's worth of experts: most blocks close before the loop
            eps = np.array([0, 1, 2, 3, 0, 1])
            loc = np.array([0, 0, 0, 0, 1, 1]) if r == 0 else np.array([2, 2, 2, 2, 3, 3])
        else:
            raise ValueError(routing)
        ids[r] = eps * 96 + loc
    assert all(len(set(row)) == 6 for row in ids)
    return ids


def make_case(rows, routing, seed=0):
    """Global numpy inputs of the span (one layer's MoE + the next layer's seam weights)."""
    import ml_dtypes

    import spec

    rng = np.random.default_rng(seed)
    dt = spec._dtypes()
    d = spec._dims(dict(rows=rows, layers=2, ratio=2, routing="random", id_pool=64, context=32768))
    w = spec.WORLD
    layer = dict(zip([n for n, *_ in spec._layer_table(d)], spec._layer_inputs(d, rng, dt), strict=True))
    nxt = dict(zip([n for n, *_ in spec._layer_table(d)], spec._layer_inputs(d, rng, dt), strict=True))
    t = rows
    ids = routing_ids(t, routing, rng)
    bias = np.zeros((t, spec.EXPERTS), np.float32)
    for r in range(t):
        bias[r, ids[r]] = 1000.0 - np.arange(6, dtype=np.float32)
    first = d["context"] + 37 * np.arange(d["batch"])
    positions = (first[:, None] + np.arange(6)[None, :]).reshape(-1).astype(np.int32)
    comb = rng.random((t, 4, 4)).astype(np.float32) + 0.1
    comb /= comb.sum(axis=2, keepdims=True)
    x = (rng.standard_normal((t, spec.HIDDEN)) * (1 + 0.1 * rng.standard_normal(spec.HIDDEN))).astype(dt["bf16"])
    shared = dict(
        x=x,
        residual=spec._normal(rng, (t, 4 * spec.HIDDEN), 1.0, dt["bf16"]),
        post=(2 / (1 + np.exp(-rng.standard_normal((t, 4))))).astype(np.float32),
        comb=comb,
        pre=(1 / (1 + np.exp(-rng.standard_normal((t, 4)))) + 1e-6).astype(np.float32),
        route_bias=bias,
        positions=positions,
        rope_table=spec._rope_plain(d["max_pos"]).reshape(-1, 128),
        rank=np.arange(w, dtype=np.int32),
        w1=spec._fp4_experts(rng, (w * E_LOCAL, spec.HIDDEN, 2 * spec.INTER_PAD), dt),
        w2=spec._fp4_experts(rng, (w * E_LOCAL, spec.INTER_PAD, spec.HIDDEN), dt),
        s1=spec._expert_scales(rng, w * E_LOCAL, spec._s1_rows(), spec.HIDDEN // spec.QB, 2 * spec.INTER_PAD,
                               1.0 / (2.9 * np.sqrt(spec.HIDDEN))),
        s2=spec._expert_scales(rng, w * E_LOCAL, spec._s2_rows(), spec.INTER_PAD // spec.QB, spec.HIDDEN,
                               1.0 / (2.9 * np.sqrt(spec.INTER_HALF))),
    )  # fmt: skip
    # fp4 templates alternate per expert in spec._fp4_experts; give every expert distinct codes instead
    for name in ("w1", "w2"):
        codes = rng.integers(0, 16, size=shared[name].shape, dtype=np.uint8)
        shared[name] = codes.view(ml_dtypes.float4_e2m1fn)
    shared["w1"] = _u32(shared["w1"])
    shared["w2"] = _u32(shared["w2"])
    return d, layer, nxt, shared, ids


SPECS = {  # PartitionSpec axes of the span's inputs (the pack's in_specs)
    "rank": ("model",), "w1": ("model", None, None), "w2": ("model", None, None), "s1": ("model", None),
    "s2": ("model", None), "sh_w13": (None, "model"), "sh_s13": ("model",), "sh_w2": ("model", None),
}  # fmt: skip
LAYER_KEYS = ("gate_w", "gate_bias", "sh_w13", "sh_s13", "sh_w2", "sh_s2")
NEXT_KEYS = ("attn_mix", "attn_scale", "attn_base", "attn_norm", "qa_w", "qa_s", "q_norm", "kv_norm")
STATE = ("x", "residual", "post", "comb", "pre")
SHARED_KEYS = ("route_bias", "positions", "rope_table", "rank", "w1", "w2", "s1", "s2")


def _sharded(fn, args, mesh):
    """shard_map of fn(dict of local arrays) -> dict of outputs, every output stacked per device ([8, ...])."""
    import jax
    from jax.sharding import PartitionSpec as P

    keys = sorted(args)
    in_specs = tuple(P(*SPECS.get(k.split(".", 1)[-1], ())) for k in keys)

    def body(*vals):
        out = fn(dict(zip(keys, vals)))
        return {k: v[None] for k, v in out.items()}

    sm = jax.shard_map(body, mesh=mesh, in_specs=in_specs, out_specs=P("model"), check_vma=False)
    return jax.jit(sm)(*[args[k] for k in keys])


def ref_span(spec, m, lel_u32, with_seam):
    import jax
    import jax.numpy as jnp

    def fn(a):
        x, residual, post, comb, pre = (a[k] for k in STATE)
        w = {k: a["w." + k] for k in LAYER_KEYS}
        rank = a["rank"]
        t = x.shape[0]
        loop_rows = t + (-t % 8)
        expert_loop = lel_u32.build_expert_loop(rows=loop_rows, topk=spec.TOPK, n_local=spec.N_LOCAL, hidden=spec.HIDDEN,
                                                padded_inter=spec.INTER_PAD, logical_inter=spec.INTER_HALF,
                                                act_fn=m["fe"].ACT_FN, depth=3)  # fmt: skip
        # --- spec.build's layer, from the router on (verbatim) ---
        logits = jnp.dot(x, w["gate_w"], preferred_element_type=jnp.float32)
        router_scores = jnp.sqrt(jax.nn.softplus(logits))
        choice = router_scores + w["gate_bias"][None, :] + a["route_bias"]
        weights, ids = m["router"].router_topk_jax(
            router_scores, jnp.zeros((spec.EXPERTS,), jnp.float32), spec.TOPK, False, 0.0, 1.0, prescored=True,
            choice=choice,
        )  # fmt: skip
        routed_sum = jnp.sum(weights, axis=-1, keepdims=True, dtype=jnp.float32)
        weights = weights / (routed_sum + spec.RENORM_EPS) * spec.ROUTED_SCALE
        local = ids - (rank[0] // 2) * spec.N_LOCAL
        valid = (local >= 0) & (local < spec.N_LOCAL)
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
        gate = jnp.minimum(jax.nn.silu(gu[:, : spec.SHARED_LOCAL]), spec.SWIGLU_LIMIT)
        up = jnp.clip(gu[:, spec.SHARED_LOCAL :], -spec.SWIGLU_LIMIT, spec.SWIGLU_LIMIT)
        shared_out = spec._fp8_linear((gate * up).astype(x.dtype), w["sh_w2"], w["sh_s2"])
        y = m["twoshot"].twoshot_all_reduce(routed + shared_out, world_size=spec.WORLD, rank=rank)
        out = {"y": y}
        if with_seam:
            n = {k: a["n." + k] for k in NEXT_KEYS}
            residual, post, comb, _, pre, q_lora, kv = m["qa"]._boundary_qa_rope(
                y, residual, post, comb, n["attn_mix"], n["attn_scale"], n["attn_base"], pre, n["attn_norm"],
                n["qa_w"], n["qa_s"], n["q_norm"], n["kv_norm"], a["positions"], a["rope_table"],
                spec.RMS_EPS, spec.HC_EPS, spec.SINKHORN, spec.NORM_EPS, spec.Q_RANK, spec.QA_EPS,
            )  # fmt: skip
            out.update(residual=residual, post=post.reshape(t, 4), comb=comb, pre=pre, q_lora=q_lora, kv=kv)
        return out

    return fn


def fused_span(spec, kernel, with_seam, cfg):
    eps = dict(rms_eps=spec.RMS_EPS, hc_eps=spec.HC_EPS, sinkhorn=spec.SINKHORN, norm_eps=spec.NORM_EPS,
               qa_eps=spec.QA_EPS)  # fmt: skip

    def fn(a):
        x, residual, post, comb, pre = (a[k] for k in STATE)
        w = {k: a["u." + k] if "u." + k in a else a["w." + k] for k in LAYER_KEYS}
        nxt = {k: a["u." + k] if "u." + k in a else a["n." + k] for k in NEXT_KEYS} if with_seam else None
        sh = {k: a[k] for k in SHARED_KEYS}
        return kernel.moe_seam_fused(x, residual, post, comb, pre, w, nxt, sh, a["rank"], cfg=cfg, eps=eps, out_y=True)

    return fn


def compare(ref, got, t):
    """Per output: max abs, max |diff| / max |ref|, rel L2, elements outside the pack TOLERANCE, bf16 mismatches,
    cross-rank spread of the fused output."""
    import spec

    tol = spec.TOLERANCE
    rep = {}
    for k, r in ref.items():
        r = np.asarray(r, np.float32)
        g = np.asarray(got[k], np.float32)
        d = np.abs(g - r)
        bad = ~(d <= tol["atol"] + tol["rtol"] * np.abs(r))
        spread = float(np.max(np.abs(g - g[:1])))
        rep[k] = dict(max_abs=float(d.max()), max_rel=float(d.max() / max(np.abs(r).max(), 1e-30)),
                      rel_l2=float(np.linalg.norm(d) / max(np.linalg.norm(r), 1e-30)),
                      mismatch_frac=float(np.mean(d > 0)), tol_fail=int(bad.sum()), finite=bool(np.isfinite(g).all()),
                      rank_spread=spread)  # fmt: skip
    return rep


def _interp_ctx(spec, races=False):
    from jax.experimental.pallas import tpu as pltpu

    params = pltpu.InterpretParams(detect_races=True, dma_execution_mode="eager") if races else pltpu.InterpretParams()
    stack = contextlib.ExitStack()
    stack.enter_context(spec.export_context())  # TPU7x info for the production kernels' asserts
    stack.enter_context(pltpu.force_tpu_interpret_mode(params))
    return stack


def run_numerics(quick):
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc

    spec, m = _setup()
    import kernel

    lel_u32 = _ref_expert_loop(m["loop"])
    # pallas_call fixes interpret mode when it is built: drop the calls the lowering phase cached
    kernel.build_call.cache_clear()
    mesh = spec.mesh({}, jax.devices()[:8])
    cases = []
    for rows in (6, 12, 24):
        for routing in ("uniform", "skewed", "empty"):
            cases.append(dict(rows=rows, routing=routing, cfg={}, seam=True))
    cases += [
        dict(rows=24, routing="uniform", cfg={}, seam=False),
        dict(rows=6, routing="empty", cfg={}, seam=False),
        dict(rows=12, routing="few", cfg={}, seam=True),
        dict(rows=12, routing="skewed", cfg={"mk_shared": 0}, seam=True),
        dict(rows=12, routing="skewed", cfg={"mk_strided": 0}, seam=True),
        dict(rows=24, routing="skewed", cfg={"expert_loop_depth": 4}, seam=True),
        dict(rows=12, routing="empty", cfg={}, seam=True, races=True),
        dict(rows=24, routing="skewed", cfg={"expert_loop_depth": 2}, seam=True),
        dict(rows=18, routing="skewed", cfg={}, seam=True),
    ]
    if quick:
        cases = [c for c in cases if c["rows"] == 12 and not c["cfg"]][:2]
    out = {"e_local": E_LOCAL, "cases": {}}
    for c in cases:
        key = f"r{c['rows']}-{c['routing']}{'' if c['seam'] else '-noseam'}{' ' + json.dumps(c['cfg']) if c['cfg'] else ''}"
        key += " races" if c.get("races") else ""
        t0 = time.time()
        try:
            d, layer, nxt, shared, ids = make_case(c["rows"], c["routing"], seed=c["rows"])
            args = {**{k: shared[k] for k in SHARED_KEYS}, **{k: shared[k] for k in STATE}}
            args.update({"w." + k: layer[k] for k in LAYER_KEYS})
            args.update({"n." + k: nxt[k] for k in NEXT_KEYS})
            ref_args = dict(args)
            fused_args = dict(args)
            fused_args["u.qa_w"] = _u32(nxt["qa_w"])
            fused_args["u.attn_mix"] = _u32(nxt["attn_mix"])
            fused_args["u.gate_w"] = _u32(layer["gate_w"])
            # distinct experts per EP rank (what each rank's loop streams)
            n_u = [len({int(e) % 96 for e in ids.reshape(-1) if int(e) // 96 == ep}) for ep in range(4)]
            with _interp_ctx(spec):
                pltpu.reset_tpu_interpret_mode_state()
                ref = jax.block_until_ready(_sharded(ref_span(spec, m, lel_u32, c["seam"]), ref_args, mesh))
            ref = {k: np.asarray(v[0].astype(jnp.float32)) for k, v in ref.items()}  # replicated: rank 0
            t1 = time.time()
            with _interp_ctx(spec, races=c.get("races", False)):
                pltpu.reset_tpu_interpret_mode_state()
                with contextlib.redirect_stdout(io.StringIO()) as race_log:
                    got = jax.block_until_ready(_sharded(fused_span(spec, kernel, c["seam"], c["cfg"]), fused_args, mesh))
                races = bool(ipc.races.races_found) if c.get("races") else None
            got = {k: np.asarray(v.astype(jnp.float32)) for k, v in got.items()}
            rep = compare(ref, {k: got[k] for k in ref}, c["rows"])
            out["cases"][key] = dict(n_u_per_ep=n_u, ref_s=round(t1 - t0, 1), fused_s=round(time.time() - t1, 1),
                                     outputs=rep, races=races,
                                     race_log=race_log.getvalue()[-2000:] if races else "")  # fmt: skip
            worst = max(v["tol_fail"] for v in rep.values())
            print(f"numerics {key}: n_u/EP {n_u}  tol_fail {worst}  " + "  ".join(
                f"{k} rel_l2 {v['rel_l2']:.2e} max_abs {v['max_abs']:.3g} spread {v['rank_spread']:.1g}"
                for k, v in rep.items()) + (f"  races {races}" if races is not None else ""), flush=True)  # fmt: skip
        except Exception as e:  # noqa: BLE001
            out["cases"][key] = dict(error=f"{type(e).__name__}: {str(e)[:2000]}", tb=traceback.format_exc()[-4000:])
            print("numerics", key, "ERROR", type(e).__name__, str(e)[:500], flush=True)
    # race-detector control: the detector must flag a read before the DMA wait
    out["race_control"] = race_control()
    print("race control", out["race_control"], flush=True)
    return out


def race_control():
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc

    def make(read_early):
        def body(x_hbm, o_ref, buf, sem):
            copy = pltpu.make_async_copy(x_hbm, buf, sem)
            copy.start()
            if read_early:
                o_ref[...] = buf[...]
            copy.wait()
            if not read_early:
                o_ref[...] = buf[...]

        return pl.pallas_call(body, out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
                              in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
                              out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                              scratch_shapes=[pltpu.VMEM((8, 128), jnp.float32), pltpu.SemaphoreType.DMA(())])  # fmt: skip

    res = {}
    for name, early in (("racy", True), ("clean", False)):
        with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(detect_races=True)):
            pltpu.reset_tpu_interpret_mode_state()
            with contextlib.redirect_stdout(io.StringIO()):
                jax.block_until_ready(make(early)(jnp.ones((8, 128), jnp.float32)))
            res[name] = bool(ipc.races.races_found)
    return res


# ------------------------------------------------------------------------------------------------ report
def to_md(res):
    lines = ["# rung 1b CPU check results", ""]
    if "lower" in res:
        lo = res["lower"]
        lines += ["## Lowering for TPU (jax.export, platform tpu, 8 CPU devices)", "",
                  "| case | variant ok | variant kernels | baseline kernels | rung-1b calls (name, collective id, scoped VMEM) |",
                  "|---|---|---|---|---|"]  # fmt: skip
        for key, v in lo["lab_export"].items():
            var, base = v["variant"], v.get("baseline", {})
            mk = lo["inproc"].get(key, {}).get("mk", [])
            mks = ", ".join(f"{c['name']} (id {c['collective_id']}, {c['vmem'] / 2**20:.1f} MiB)" for c in mk)
            err = "" if var.get("ok") else f" {var.get('error_kind')}: {str(var.get('error'))[:160]}"
            lines.append(f"| {key} | {var.get('ok')}{err} | {var.get('n_kernels', '')} | {base.get('n_kernels', '')} | {mks} |")
        lines += ["", "VMEM budget (declared scratch + VMEM operands, MiB; limit asked):", ""]
        for rows, b in lo["budget"].items():
            s, n = b["seam"], b["noseam"]
            lines.append(f"- rows {rows}: seam {s['declared'] / 2**20:.1f} (limit {s['limit'] / 2**20:.1f}, SMEM "
                         f"{s['smem'] / 1024:.1f} KiB); no seam {n['declared'] / 2**20:.1f}")  # fmt: skip
    if "numerics" in res:
        nu = res["numerics"]
        lines += ["", f"## Numerics vs the unfused span (interpret mode, 8 CPU devices, {nu['e_local']} experts/device)",
                  "", "| case | distinct experts per EP rank | outputs outside TOLERANCE | worst rel L2 (output) | "
                  "max cross-rank spread | races |", "|---|---|---|---|---|---|"]  # fmt: skip
        for key, v in nu["cases"].items():
            if "error" in v:
                lines.append(f"| {key} | ERROR {v['error'][:200]} | | | | |")
                continue
            o = v["outputs"]
            worst = max(o.items(), key=lambda kv: kv[1]["rel_l2"])
            fails = sum(x["tol_fail"] for x in o.values())
            spread = max(x["rank_spread"] for x in o.values())
            lines.append(f"| {key} | {v['n_u_per_ep']} | {fails} | {worst[1]['rel_l2']:.2e} ({worst[0]}) | "
                         f"{spread:.3g} | {v['races']} |")  # fmt: skip
        lines += ["", f"Race-detector control: {nu.get('race_control')}", ""]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["lower", "numerics"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "results.json"))
    args = ap.parse_args()
    _setup()  # the tree on sys.path (before any editable install) and its torch-facing packages stubbed
    res = {}
    if os.path.exists(args.out) and args.only:
        res = json.load(open(args.out))
    import jax

    res["env"] = dict(jax=jax.__version__, devices=len(jax.devices()), tree=TREE,
                      tree_head=subprocess.run(["git", "-C", TREE, "rev-parse", "--short=10", "HEAD"],
                                               capture_output=True, text=True).stdout.strip())  # fmt: skip
    if args.only in (None, "lower"):
        res["lower"] = run_lower(args.quick)
    if args.only in (None, "numerics"):
        res["numerics"] = run_numerics(args.quick)
    json.dump(res, open(args.out, "w"), indent=1, default=str)
    open(os.path.splitext(args.out)[0] + ".md", "w").write(to_md(res))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
