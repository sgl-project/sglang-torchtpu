#!/usr/bin/env python3
"""CPU checks of the rung-1 / rung-2 segment megakernel (sglang_tpu/models/deepseek_v41/kernels/l2_mk_segment.py on
branch mk/dsv41-l2-rung2, copied into kernel_rung1.py / kernel_rung2.py), no TPU:

  lower     the Perf Lab export stage (bench_runner.py --stage export, the lab's own code) of both options and of the
            baseline, plus an in-process export that reads the Mosaic custom calls (name, collective id, scoped VMEM,
            serialized body size as a code-size proxy) out of the lowered module;
  csa2      the XLA model of csa2's arithmetic used by the reference chain, against the repository's dense float64
            reference semantics (test_dsv41_csa2_ops.py: decoded records x scales, causal 128-position SWA window,
            sink, conj(e^{i theta}) on the last 64 features). Production csa2 drives the MXU with low-level ops that
            Pallas interpret mode cannot run, so it cannot be run on the Mac;
  numerics  the fused segment vs the unfused chain (spec.build's layer: production K-9, wq_b + V4 RoPE, two-shot
            all-reduces, K-10, router top-k, the production expert loop, all in Pallas TPU interpret mode over 8 CPU
            devices; csa2 replaced by the XLA model), rows 6/12/24 x L 1/3/5 x layer kind ratio 2 / ratio 1 x routing
            uniform / skewed / empty EP rank, the SWA overlay (serving) against a chain that publishes kv first,
            knob variants (bit-identical schedule independence), every rank's outputs identical, the race detector.

Interpret mode cannot take a ref bitcast inside a DMA, so every weight the kernel streams through u32 ring views is
handed over pre-bitcast with pltpu.bitcast (the packing its value bitcasts undo); the reference expert loop is the
production source with its one HBM bitcast line removed (as the rung-1b check). Expert tables hold E_LOCAL experts per
device instead of 96 (host memory); routing picks only those.

    XLA_FLAGS="--xla_force_host_platform_device_count=8 --xla_allow_excess_precision=false" JAX_PLATFORMS=cpu \
    ~/work/tmp/cpuenv-torchtpu/bin/python check_cpu.py [--only lower|csa2|numerics] [--cases KEY,...] [--quick]
Writes results.json / results.md next to this file.
"""

import argparse
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import time
import traceback
import types

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.join(HERE, "pack")  # unmodified copy of ~/.perf-lab/imports/I-29 (pack.toml + spec.py)
TREE = os.environ.setdefault("SGLANG_TORCHTPU_TREE", os.path.expanduser("~/work/sglang-torchtpu-mk-rung2"))
RUNNER = os.path.expanduser("~/work/sglang-tools/tools/perf_lab/perflab/runner/bench_runner.py")
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8 --xla_allow_excess_precision=false")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
for p in (HERE, PACK):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

E_LOCAL = 12  # experts per device in the reduced tables
BIG_U32 = ("attn_mix", "qa_w", "wq_b", "wo_a", "wo_b", "ffn_mix", "gate_w", "sh_w13", "sh_w2")


def _spec():
    import spec

    return spec, spec._modules()


def _mk():
    from sglang_tpu.models.deepseek_v41.kernels import l2_mk_segment as mk

    return mk


# ------------------------------------------------------------------------------------------------ lowering
def mosaic_calls(text):
    """(name, collective id, scoped VMEM MiB, serialized body bytes) of every Mosaic custom call in a module."""
    calls = []
    for m in re.finditer(r'backend_config = "((?:[^"\\]|\\.)*)"(?:, kernel_name = "([^"]*)")?', text):
        un = re.sub(r"\\([0-9A-Fa-f]{2})", lambda h: chr(int(h.group(1), 16)), m.group(1))
        try:
            outer = json.loads(un)
            cfg = outer["custom_call_config"]
        except (ValueError, KeyError, TypeError):
            continue
        vmem = [c.get("size") for c in outer.get("scoped_memory_configs", []) if c.get("memory_space") == 1]
        calls.append(dict(name=m.group(2), collective_id=cfg.get("collective_id"),
                          vmem_mib=round(vmem[0] / 2**20, 1) if vmem else None, body=len(cfg.get("body", ""))))  # fmt: skip
    return calls


def lab_export(case, cfg, variant):
    """The lab's export stage as a subprocess (fresh jax, the runner's own code)."""
    out = os.path.join(HERE, f".export-{os.getpid()}.json")
    cmd = [sys.executable, RUNNER, "--pack", PACK, "--stage", "export", "--case", json.dumps(case), "--cfg",
           json.dumps(cfg), "--devices", "8", "--out", out]  # fmt: skip
    if variant:
        cmd += ["--variant", os.path.join(HERE, variant)]
    env = dict(os.environ, XLA_FLAGS="--xla_force_host_platform_device_count=8", JAX_PLATFORMS="cpu")
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
    try:
        res = json.load(open(out))
    except (OSError, ValueError):
        res = dict(ok=False, error_kind="runner", error=proc.stderr[-1500:])
    finally:
        if os.path.exists(out):
            os.remove(out)
    keep = ("ok", "kernel_hash", "n_kernels", "error_kind", "error")
    return {**{k: res[k] for k in keep if k in res}, "wall_s": round(time.time() - t0, 1)}


def inproc_export(case, cfg, variant):
    import importlib.util

    import jax
    from jax._src import config as jax_config
    from jax.sharding import NamedSharding

    spec, _ = _spec()
    mod_spec = importlib.util.spec_from_file_location(f"variant_{variant[:-3]}", os.path.join(HERE, variant))
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    mesh = spec.mesh(case, jax.devices()[:8])
    abstract = [jax.ShapeDtypeStruct(s, dt, sharding=NamedSharding(mesh, sp))
                for (s, dt), sp in zip(spec.input_specs(case), spec.in_specs(case))]  # fmt: skip
    with spec.export_context(), jax_config.export_ignore_forward_compatibility(True):
        exported = jax.export.export(jax.jit(mod.build(case, cfg, mesh)), platforms=["tpu"])(*abstract)
        text = exported.mlir_module()
    calls = mosaic_calls(text)
    return dict(n_kernels=len(calls), mk=[c for c in calls if c["name"] and "mk_segment" in c["name"]])


def run_lower(quick):
    mk = _mk()
    res = {"budget": {}, "lab_export": {}, "inproc": {}}
    for rows in (6, 12, 18, 24, 30):
        b = mk.vmem_budget(rows, 5)
        res["budget"][rows] = dict(declared_mib=round(b["declared"] / 2**20, 2), ring_mib=round(b["ring"] / 2**20, 2),
                                   limit_mib=round(b["limit"] / 2**20, 2), smem_kib=round(b["smem"] / 1024, 1),
                                   top={k: round(v / 2**20, 2) for k, v in sorted(b["scratch"].items(),
                                                                                  key=lambda kv: -kv[1])[:8]})  # fmt: skip
    base = dict(ratio=2, routing="random", id_pool=64, context=32768)
    plan = [(r, l_) for r in ((24,) if quick else (6, 12, 24)) for l_ in ((1, 3) if quick else (1, 2, 3, 5))]
    for rows, layers in plan:
        case = dict(base, rows=rows, layers=layers)
        key = f"r{rows}-L{layers}"
        entry = {"rung1": lab_export(case, {}, "kernel_rung1.py"), "rung2": lab_export(case, {}, "kernel_rung2.py")}
        if layers in (1, 3):
            entry["baseline"] = lab_export(case, {}, None)
        res["lab_export"][key] = entry
        res["inproc"][key] = {"rung1": inproc_export(case, {}, "kernel_rung1.py"),
                              "rung2": inproc_export(case, {}, "kernel_rung2.py")}  # fmt: skip
        print("lower", key, json.dumps(entry), flush=True)
    if not quick:
        extra = [(dict(rows=24, layers=8, ratio=1), {}), (dict(rows=6, layers=4, routing="uniform"), {}),
                 (dict(rows=24, layers=5), {"mk_prefetch": 0}), (dict(rows=24, layers=5), {"mk_prefetch": 2}),
                 (dict(rows=24, layers=5), {"mk_layer_loop": 0}), (dict(rows=24, layers=5), {"mk_strided": 0}),
                 (dict(rows=24, layers=5), {"expert_loop_depth": 2}), (dict(rows=24, layers=5), {"expert_loop_depth": 4}),
                 (dict(rows=24, layers=8), {"mk_segment": 5})]  # fmt: skip
        for extra_case, cfg in extra:
            case = dict(base, **extra_case)
            key = f"r{case['rows']}-L{case['layers']}-ratio{case['ratio']}-{case['routing']} {json.dumps(cfg)}"
            res["lab_export"][key] = {"rung2": lab_export(case, cfg, "kernel_rung2.py")}
            res["inproc"][key] = {"rung2": inproc_export(case, cfg, "kernel_rung2.py")}
            print("lower", key, json.dumps(res["lab_export"][key]), flush=True)
    return res


# ------------------------------------------------------------------------------------------------ csa2 model
def _unpack_records(words):
    """[..., 512, 128] i32 packed FP8 -> [..., 512, 512] fp8 (byte g of word w -> dim g * 128 + w)."""
    import jax.numpy as jnp

    u = words.astype(jnp.uint32)
    planes = [((u >> (8 * g)) & 255).astype(jnp.uint8) for g in range(4)]
    out = jnp.concatenate(planes, axis=-1)
    return jax_bitcast(out, jnp.float8_e4m3fn)


def jax_bitcast(x, dtype):
    import jax

    return jax.lax.bitcast_convert_type(x, dtype)


def csa2_xla(q, words, scales, swa, starts, positions, sink, inv_rope, meta, counts, scale):
    """csa2's arithmetic in XLA for uniform 6-row tiles (one per request), the rounding points of the kernel:
    SWA window = 4 pages from the window's 64-aligned start (keys outside [left, right) zeroed); logits in exp2 units;
    main weights bf16(e * scale_k), SWA weights bf16(e); PV accumulated in f32; inverse RoPE on the last 128 lanes."""
    import jax
    import jax.numpy as jnp

    f32, bf16 = jnp.float32, jnp.bfloat16
    t = q.shape[0]
    nt = t // 6
    log2e = float(np.log2(np.e))
    hp = jax.lax.Precision.HIGHEST
    dec = _unpack_records(words).astype(f32)  # [t, 512, 512]
    out_rows = []
    for b in range(nt):
        pos0 = positions[6 * b]
        uniform = (starts[b] == 6 * b) & (starts[b + 1] == 6 * b + 6)
        left = jnp.maximum(jnp.maximum(pos0 - 127, 0), meta[b, 1])
        right = jnp.where(uniform, pos0 + 6, left)
        anchor = left // 64 * 64
        n_cols = meta.shape[1] - 2
        pages = []
        for p in range(4):
            col = jnp.clip((anchor + 64 * p - meta[b, 0]) // 64, 0, n_cols - 1)
            phys = jnp.clip(meta[b, 2 + col], 0, swa.shape[0] - 1)
            pages.append(swa[phys])
        win = jnp.concatenate(pages, axis=0)  # [256, 512] bf16
        kpos = anchor + jnp.arange(256)
        win = jnp.where(((kpos >= left) & (kpos < right))[:, None], win, 0).astype(f32)
        for i in range(6):
            r = 6 * b + i
            qi = q[r].astype(f32)  # [8, 512]
            s_swa = jnp.dot(qi, win.T, precision=hp)
            pos_i = pos0 + i
            lo, hi = jnp.maximum(left, pos_i - 127), jnp.minimum(right, pos_i + 1)
            s_swa = jnp.where(((kpos >= lo) & (kpos < hi))[None, :], s_swa * (scale * log2e), -jnp.inf)
            s_m = jnp.dot(qi, dec[r].T, precision=hp)
            s_m = jnp.where((jnp.arange(512) < counts[r])[None, :], s_m * (scales[r][None, :] * scale * log2e), -jnp.inf)
            logits = jnp.concatenate([s_m, s_swa], axis=1)
            sk = sink.reshape(-1)[:, None].astype(f32) * log2e
            mx = jnp.maximum(sk, jnp.max(logits, axis=1, keepdims=True))
            e = jnp.exp2(logits - mx)
            den = jnp.exp2(sk - mx) + jnp.sum(e, axis=1, keepdims=True)
            p_m = (e[:, :512] * scales[r][None, :]).astype(bf16).astype(f32)
            p_s = e[:, 512:].astype(bf16).astype(f32)
            o = (jnp.dot(p_m, dec[r], precision=hp) + jnp.dot(p_s, win, precision=hp)) * (1.0 / den)
            tail = o[:, 384:]
            partner = tail[:, jnp.arange(128) ^ 1]
            rot = tail * inv_rope[r, 0][None, :] + partner * inv_rope[r, 1][None, :]
            o = jnp.concatenate([o[:, :384], rot], axis=1)
            valid = uniform & (r < starts[nt])
            out_rows.append(jnp.where(valid, o, 0.0).astype(bf16))
    return jnp.stack(out_rows)


def csa2_dense_f64(q, words, scales, swa, positions, sink, theta, meta, counts, scale, minimum):
    """The dense float64 reference of test_dsv41_csa2_ops.py (per token: the causal 128-position SWA window from the
    request's minimum plus the selected records, sink, conj(e^{i theta}) on the last 64 features) for uniform 6-row
    requests whose SWA pages are given by meta."""
    import ml_dtypes

    t = q.shape[0]
    bits = np.asarray(words).view(np.uint32)
    planes = np.stack([((bits >> (8 * g)) & 255).astype(np.uint8) for g in range(4)], axis=-2)  # [t, 512, 4, 128]
    dec = planes.reshape(t, 512, 512).view(ml_dtypes.float8_e4m3fn).astype(np.float64) * np.asarray(scales)[..., None]
    swa64 = np.asarray(swa).astype(np.float64)
    out = np.zeros((t, q.shape[1], 512))
    for r in range(t):
        b = r // 6
        p = int(positions[r])
        low = max(p - 127, int(minimum[b]), 0)
        keys_swa = []
        for kp in range(low, p + 1):
            page = int(meta[b, 2 + (kp - int(meta[b, 0])) // 64])
            keys_swa.append(swa64[page, kp % 64])
        keys = np.concatenate([dec[r, : int(counts[r])], np.stack(keys_swa)])
        logits = np.asarray(q[r]).astype(np.float64) @ keys.T * scale
        sk = np.asarray(sink).reshape(-1).astype(np.float64)
        mx = np.maximum(logits.max(axis=1), sk)
        w = np.exp(logits - mx[:, None])
        w /= (w.sum(axis=1) + np.exp(sk - mx))[:, None]
        o = w @ keys
        tail = o[:, 448:].reshape(o.shape[0], 32, 2)
        z = (tail[..., 0] + 1j * tail[..., 1]) * np.exp(-1j * theta[p])[None, :]
        o[:, 448:] = np.stack([z.real, z.imag], axis=-1).reshape(o.shape[0], 64)
        out[r] = o
    return out


def run_csa2(quick):
    """csa2_xla vs the dense float64 reference on the pack's own case inputs (one layer, rows 6 / 24)."""
    import jax.numpy as jnp

    spec, m = _spec()
    res = {}
    for rows, context, ratio in ((6, 700, 2), (24, 32768, 2)) if not quick else ((6, 700, 2),):
        case = dict(rows=rows, layers=1, ratio=ratio, routing="random", id_pool=64, context=context)
        d = spec._dims(case)
        inputs = dict(zip([n for n, *_ in spec._table(case)], spec.make_inputs(case, seed=rows), strict=True))
        rng = np.random.default_rng(rows)
        q = (rng.standard_normal((rows, 8, 512)) * 2).astype(spec._dtypes()["bf16"])
        args = [jnp.asarray(inputs[k]) for k in ("main_words", "main_scales", "l0.swa", "starts", "positions",
                                                 "l0.sink", "inv_rope", "swa_meta", "main_counts")]  # fmt: skip
        sink_local = args[5][:, :8]
        got = np.asarray(csa2_xla(jnp.asarray(q), *args[:5], sink_local, *args[6:], 512**-0.5).astype(jnp.float32))
        theta = np.arange(d["max_pos"])[:, None] * (10000.0 ** (-np.arange(0, 64, 2) / 64))[None, :]
        want = csa2_dense_f64(q, inputs["main_words"], inputs["main_scales"], inputs["l0.swa"], inputs["positions"],
                              np.asarray(sink_local), theta, inputs["swa_meta"], inputs["main_counts"], 512**-0.5,
                              np.zeros(d["batch"], np.int64))  # fmt: skip
        diff = np.abs(got - want)
        res[f"r{rows}-ctx{context}"] = dict(max_abs=float(diff.max()), rel_l2=float(np.linalg.norm(diff) / np.linalg.norm(want)),
                                            ref_absmax=float(np.abs(want).max()))  # fmt: skip
        print("csa2", rows, context, res[f"r{rows}-ctx{context}"], flush=True)
        if rows == 6:  # SWA window + sink only (no main records): the window / sink terms dominate; negative controls
            zero, sink4 = np.zeros_like(inputs["main_counts"]), np.asarray(sink_local) * 4 + 2.0
            want0 = csa2_dense_f64(q, inputs["main_words"], inputs["main_scales"], inputs["l0.swa"], inputs["positions"],
                                   sink4, theta, inputs["swa_meta"], zero, 512**-0.5, np.zeros(d["batch"], np.int64))  # fmt: skip

            def model(**kw):
                a = dict(zip(("words", "scales", "swa", "starts", "positions", "sink", "inv_rope", "meta", "counts"),
                             (*args[:5], jnp.asarray(sink4), *args[6:8], jnp.asarray(zero))))  # fmt: skip
                a.update({k: jnp.asarray(v) for k, v in kw.items()})
                g0 = np.asarray(csa2_xla(jnp.asarray(q), *a.values(), 512**-0.5).astype(jnp.float32))
                return float(np.linalg.norm(g0 - want0) / np.linalg.norm(want0))

            meta2 = np.array(inputs["swa_meta"])
            meta2[:, 1] = meta2[:, 0] + 70
            res["r6-swa-only"] = dict(
                rel_l2=model(),
                negative_controls={"sink dropped": model(sink=np.full_like(sink4, -1e9)),
                                   "positions + 1": model(positions=inputs["positions"] + 1),
                                   "minimum visible moved": model(meta=meta2)})  # fmt: skip
            print("csa2 swa-only", res["r6-swa-only"], flush=True)
    return res


# ------------------------------------------------------------------------------------------------ numerics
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
    """[rows, 6] global expert ids (local id < E_LOCAL on its EP rank), distinct per row (as the rung-1b check)."""
    ids = np.zeros((rows, 6), np.int64)
    for r in range(rows):
        if routing == "uniform":
            k = r * 6 + np.arange(6)
            eps, loc = k % 4, (k // 4) % E_LOCAL
        elif routing == "skewed":  # EP rank 0 takes half the picks
            eps = np.array([0, 0, 0, 1, 2, 3])
            loc = np.concatenate([rng.choice(E_LOCAL, 3, replace=False), rng.choice(E_LOCAL, 3)])
        elif routing == "empty":  # EP rank 3 (ranks 6, 7) gets no expert: n_u = 0 there, only the flush sends
            eps = np.array([0, 0, 1, 1, 2, 2])
            loc = np.concatenate([rng.choice(E_LOCAL, 2, replace=False) for _ in range(3)])
        else:
            raise ValueError(routing)
        ids[r] = eps * 96 + loc
    assert all(len(set(row)) == 6 for row in ids)
    return ids


def make_case(rows, layers, routing, ratio, context, seed, pad_requests=0, stacked=False):
    """Global inputs in the pack's table order (spec._table), reduced expert tables, pinned routing; returns
    (case, names, values, ids)."""
    import ml_dtypes

    spec, _ = _spec()
    case = dict(rows=rows, layers=layers, ratio=ratio, routing="random", id_pool=64, context=context)
    d = spec._dims(case)
    dt = spec._dtypes()
    rng = np.random.default_rng(seed)
    t, b, w = rows, d["batch"], spec.WORLD
    starts = (np.minimum(np.arange(b + 1), b - pad_requests) * 6).astype(np.int32)  # padding requests: 0 rows
    first = d["context"] + 37 * np.arange(b)
    positions = (first[:, None] + np.arange(6)[None, :]).reshape(-1).astype(np.int32)
    plain = spec._rope_plain(d["max_pos"])
    comb = rng.random((t, 4, 4)).astype(np.float32) + 0.1
    comb /= comb.sum(axis=2, keepdims=True)
    words = rng.integers(0, 256, size=(t, 512, 512), dtype=np.uint8) & np.uint8(0xF7)
    ids = routing_ids(t, routing, rng)
    bias = np.zeros((t, spec.EXPERTS), np.float32)
    for r in range(t):
        bias[r, ids[r]] = 1000.0 - np.arange(6, dtype=np.float32)
    ne = E_LOCAL * (layers if stacked else 1)  # stacked: device d holds layer l's experts at rows l * E_LOCAL ..
    w1 = rng.integers(0, 16, size=(w * ne, spec.HIDDEN, 2 * spec.INTER_PAD), dtype=np.uint8)
    w2 = rng.integers(0, 16, size=(w * ne, spec.INTER_PAD, spec.HIDDEN), dtype=np.uint8)
    shared = dict(
        y=(rng.standard_normal((t, spec.HIDDEN)) * 0.5).astype(dt["bf16"]),
        residual=spec._normal(rng, (t, 4 * spec.HIDDEN), 1.0, dt["bf16"]),
        post=(2 / (1 + np.exp(-rng.standard_normal((t, 4))))).astype(np.float32),
        comb=comb,
        pre=(1 / (1 + np.exp(-rng.standard_normal((t, 4)))) + 1e-6).astype(np.float32),
        positions=positions,
        rope_table=plain.reshape(-1, 128),
        inv_rope=spec._inverse_rope(plain[positions]),
        starts=starts,
        swa_meta=spec._swa_metadata(d, positions, starts),
        main_words=words.view(np.int32),
        main_scales=np.abs(spec._normal(rng, (t, 512), 0.01, np.float32)) + 0.01,
        main_counts=np.minimum((positions + 1) // ratio, 512).astype(np.int32),
        route_bias=bias,
        rank=np.arange(w, dtype=np.int32),
        w1=_u32(w1.view(ml_dtypes.float4_e2m1fn)),
        w2=_u32(w2.view(ml_dtypes.float4_e2m1fn)),
        s1=spec._expert_scales(rng, w * ne, spec._s1_rows(), spec.HIDDEN // spec.QB, 2 * spec.INTER_PAD,
                               1.0 / (2.9 * np.sqrt(spec.HIDDEN))),
        s2=spec._expert_scales(rng, w * ne, spec._s2_rows(), spec.INTER_PAD // spec.QB, spec.HIDDEN,
                               1.0 / (2.9 * np.sqrt(spec.INTER_HALF))),
    )  # fmt: skip
    del w1, w2
    names = [n for n, *_ in spec._shared_table(d)]
    values = dict(shared)
    lnames = [n for n, *_ in spec._layer_table(d)]
    for li in range(layers):
        lw = dict(zip(lnames, spec._layer_inputs(d, rng, dt), strict=True))
        lw["swa"] = (rng.standard_normal(lw["swa"].shape) * 1.5).astype(dt["bf16"])  # attention scores of O(1)
        for n in lnames:
            values[f"l{li}.{n}"] = lw[n]
            names.append(f"l{li}.{n}")
    return case, names, values, ids


def _specs_for(spec, case, names):
    """PartitionSpecs by name (the pack's in_specs; u32 copies share their source's)."""
    from jax.sharding import PartitionSpec as P

    table = {n: s for n, s in zip([n for n, *_ in spec._table(case)], spec.in_specs(case), strict=True)}
    return [table[n.removeprefix("u.")] if n.removeprefix("u.") in table else P() for n in names]


def ref_chain(spec, m, lel_u32, case, overlay, have_counts, kinds, taps=False, n_live=None, stacked=False):
    """spec.build's layer chain, csa2 -> csa2_xla, expert loop -> u32 tables; overlay: publish each layer's kv into its
    SWA pool before attention (what serving's write_swa_pages does) instead of reading the pool as is. taps: also the
    last layer's intermediates (q_lora, roped q, attention output, K-10 residual, MoE input x)."""
    import jax
    import jax.numpy as jnp

    d = spec._dims(case)
    t, n_layers = d["rows"], d["layers"]
    loop_rows = t + (-t % 8)

    def fn(a):
        expert_loop = lel_u32.build_expert_loop(rows=loop_rows, topk=spec.TOPK, n_local=spec.N_LOCAL, hidden=spec.HIDDEN,
                                                padded_inter=spec.INTER_PAD, logical_inter=spec.INTER_HALF,
                                                act_fn=m["fe"].ACT_FN, depth=3)  # fmt: skip
        rank = a["rank"]
        y, residual, post, comb, pre = (a[k] for k in ("y", "residual", "post", "comb", "pre"))
        kvs, tp = [], {}
        for li in range(n_layers):
            w = {k.split(".", 1)[1]: v for k, v in a.items() if k.startswith(f"l{li}.")}
            residual, post, comb, _, pre, q_lora, kv = m["qa"]._boundary_qa_rope(
                y, residual, post, comb, w["attn_mix"], w["attn_scale"], w["attn_base"], pre, w["attn_norm"],
                w["qa_w"], w["qa_s"], w["q_norm"], w["kv_norm"], a["positions"], a["rope_table"],
                spec.RMS_EPS, spec.HC_EPS, spec.SINKHORN, spec.NORM_EPS, spec.Q_RANK, spec.QA_EPS,
            )  # fmt: skip
            kvs.append(kv[:t])
            post = post.reshape(t, 4)
            swa = w["swa"]
            if overlay:
                meta = a["swa_meta"]
                for r in range(t):
                    b, p = r // 6, a["positions"][r]
                    page = meta[b, 2 + (p - meta[b, 0]) // 64]
                    swa = swa.at[page, p % 64].set(kv[r])
            q = spec._fp8_linear(q_lora[:t], w["wq_b"], w["wq_b_s"]).reshape(t, spec.HEADS_LOCAL, spec.HEAD_DIM)
            q = m["rope"].rope(q, a["positions"], a["rope_table"])
            counts = a["main_counts"] if have_counts else jnp.minimum((a["positions"] + 1) // kinds[li], 512)
            o = csa2_xla(q, a["main_words"], a["main_scales"], swa, a["starts"], a["positions"], w["sink"],
                         a["inv_rope"], a["swa_meta"], counts, 512**-0.5)  # fmt: skip
            oa = spec._fp8_linear(o.reshape(t, 4096), w["wo_a"], w["wo_a_s"])
            attn = m["twoshot"].twoshot_all_reduce(spec._fp8_linear(oa, w["wo_b"], w["wo_b_s"]), world_size=8, rank=rank)
            residual, post, comb, x, pre = m["mhc"]._shifted_jax(
                attn, residual, post, comb, w["ffn_mix"], w["ffn_scale"], w["ffn_base"], pre, w["ffn_norm"],
                spec.RMS_EPS, spec.HC_EPS, spec.SINKHORN, spec.NORM_EPS,
            )  # fmt: skip
            post = post.reshape(t, 4)
            tp = dict(t_qlr=q_lora[:t], t_q3=q.reshape(t * 8, 512), t_o3=o.reshape(t * 8, 512), t_res_k10=residual[:t],
                      t_x=x[:t])  # fmt: skip
            logits = jnp.dot(x, w["gate_w"], preferred_element_type=jnp.float32)
            scores = jnp.sqrt(jax.nn.softplus(logits))
            choice = scores + w["gate_bias"][None, :] + a["route_bias"]
            weights, ids = m["router"].router_topk_jax(scores, jnp.zeros((spec.EXPERTS,), jnp.float32), spec.TOPK,
                                                       False, 0.0, 1.0, prescored=True, choice=choice)  # fmt: skip
            weights = weights / (jnp.sum(weights, axis=-1, keepdims=True) + spec.RENORM_EPS) * spec.ROUTED_SCALE
            local = ids - (rank[0] // 2) * spec.N_LOCAL
            valid = (local >= 0) & (local < spec.N_LOCAL)
            weights = jnp.where(valid, weights, 0.0)
            local = jnp.where(valid, local, -1).astype(jnp.int32)
            if n_live is not None:  # LOCAL_EXPERT_LIVE_ROWS: padding rows pick no expert
                local = jnp.where(jnp.arange(t)[:, None] < n_live, local, -1)
            pad = loop_rows - t
            xl, ll, wl = x, local, weights
            if pad:
                xl = jnp.pad(xl, ((0, pad), (0, 0)))
                ll = jnp.pad(ll, ((0, pad), (0, 0)), constant_values=-1)
                wl = jnp.pad(wl, ((0, pad), (0, 0)))
            tables = (a["w1"], a["w2"], a["s1"], a["s2"])
            if stacked:  # layer li's own experts
                tables = (a["w1"][li * E_LOCAL : (li + 1) * E_LOCAL], a["w2"][li * E_LOCAL : (li + 1) * E_LOCAL],
                          a["s1"].reshape(n_layers, -1, a["s1"].shape[-1])[li],
                          a["s2"].reshape(n_layers, -1, a["s2"].shape[-1])[li])  # fmt: skip
            routed = expert_loop(xl, ll, wl, *tables)[:t]
            gu = spec._fp8_linear(x, w["sh_w13"], w["sh_s13"]).astype(jnp.float32)
            gate = jnp.minimum(jax.nn.silu(gu[:, : spec.SHARED_LOCAL]), spec.SWIGLU_LIMIT)
            up = jnp.clip(gu[:, spec.SHARED_LOCAL :], -spec.SWIGLU_LIMIT, spec.SWIGLU_LIMIT)
            shared_out = spec._fp8_linear((gate * up).astype(x.dtype), w["sh_w2"], w["sh_s2"])
            y = m["twoshot"].twoshot_all_reduce(routed + shared_out, world_size=8, rank=rank)
        out = dict(y=y, residual=residual, post=post, comb=comb, pre=pre, kv=jnp.stack(kvs))
        if taps:
            out.update(tp)
        return out

    return fn


TAPS = ("qlr", "q3", "o3", "res_k10", "x")


def fused_chain(mk, case, cfg, segment, overlay, have_counts, kinds, taps=False, enter="pending_y", spec=None, m=None,
                hoist=False, stacked=False):  # fmt: skip
    """The fused path: calls of `segment` layers each (1 = rung 1). taps: the last call's last-layer intermediates.
    enter="residual": the first layer's K-9 runs as the production _boundary_qa_rope outside (serving's boundary) and
    the first call starts after it. hoist: the Perf Lab options' form (prepare_step / small_slab once, raw gates between
    calls)."""
    import jax.numpy as jnp

    t, n_layers = case["rows"], case["layers"]

    def fn(a):
        y, residual, post, comb, pre = (a[k] for k in ("y", "residual", "post", "comb", "pre"))
        kvs, tp = [], {}
        entry = {}
        if enter == "residual":
            w = {k.split(".", 1)[1]: v for k, v in a.items() if k.startswith("l0.")}
            residual, post, comb, _, pre, q_lora, kv = m["qa"]._boundary_qa_rope(
                y, residual, post, comb, w["attn_mix"], w["attn_scale"], w["attn_base"], pre, w["attn_norm"],
                w["qa_w"], w["qa_s"], w["q_norm"], w["kv_norm"], a["positions"], a["rope_table"],
                spec.RMS_EPS, spec.HC_EPS, spec.SINKHORN, spec.NORM_EPS, spec.Q_RANK, spec.QA_EPS,
            )  # fmt: skip
            y, post = None, post.reshape(t, 4)
            entry = dict(enter="residual", q_lora=q_lora[:t], kv=kv[:t])
        layers_all = []
        for li in range(n_layers):
            w = {k.split(".", 1)[1]: v for k, v in a.items() if k.startswith(f"l{li}.")}
            w.update({k.split(".", 2)[2]: v for k, v in a.items() if k.startswith(f"u.l{li}.")})
            layers_all.append(w)
        hoisted = {}
        if hoist:
            step = mk.prepare_step(a["positions"], a["rope_table"], a["inv_rope"], a["starts"], a["swa_meta"],
                                   a["main_scales"], a["main_counts"] if have_counts else None,
                                   route_bias=a["route_bias"])  # fmt: skip
            hoisted = dict(step=step, slab=mk.small_slab(layers_all))
            gl = mk.gates_raw(post, comb, pre) if enter == "pending_y" else None
        for s0 in range(0, n_layers, segment):
            lws, raw = [], {}
            if hoist and gl is None:  # enter="residual": the first call's gates are the seam's
                gl = mk.gates_raw(post, comb, pre)
            for li in range(s0, min(n_layers, s0 + segment)):
                w = {k.split(".", 1)[1]: v for k, v in a.items() if k.startswith(f"l{li}.")}
                w.update({k.split(".", 2)[2]: v for k, v in a.items() if k.startswith(f"u.l{li}.")})
                lws.append(w)
            out = mk.segment_call(
                y, residual, post, comb, pre, a["positions"], a["rope_table"], a["inv_rope"], a["starts"],
                a["swa_meta"], a["main_words"], a["main_scales"], a["main_counts"] if have_counts else None, lws,
                _tables(a, s0, len(lws), n_layers) if stacked else (a["w1"], a["w2"], a["s1"], a["s2"]), a["rank"],
                experts_stacked=stacked, layer_kinds=kinds[s0 : s0 + len(lws)],
                route_bias=a["route_bias"], swa_overlay=overlay, cfg=cfg, taps=TAPS if taps else (), taps_out=tp,
                **(entry if s0 == 0 else {}),
                **(dict(hoisted, slab_offset=s0, raw_out=raw, gl_in=gl) if hoist else {}),
            )  # fmt: skip
            y, residual, post, comb, pre = out.y, out.residual, out.post, out.comb, out.pre
            if hoist:
                gl = raw["gl"]
            kvs.append(out.kv)
        res = dict(y=y, residual=residual, post=post, comb=comb, pre=pre, kv=jnp.concatenate(kvs)[:, :t])
        if taps:
            res.update(t_qlr=tp["qlr"][:t], t_q3=tp["q3"][: t * 8], t_o3=tp["o3"][: t * 8],
                       t_res_k10=tp["res_k10"][:t], t_x=tp["x"][:t])  # fmt: skip
        return res

    return fn


def _tables(a, s0, n, n_layers):
    """Rows of this call's layers out of the per-device stacked tables (a load-time slice in serving)."""
    e0, e1 = s0 * E_LOCAL, (s0 + n) * E_LOCAL
    s1 = a["s1"].reshape(n_layers, -1, a["s1"].shape[-1])[s0 : s0 + n].reshape(-1, a["s1"].shape[-1])
    s2 = a["s2"].reshape(n_layers, -1, a["s2"].shape[-1])[s0 : s0 + n].reshape(-1, a["s2"].shape[-1])
    return a["w1"][e0:e1], a["w2"][e0:e1], s1, s2


def _sharded(fn, args, specs, mesh):
    """shard_map of fn(dict) -> dict of outputs, each stacked per device ([8, ...])."""
    import jax
    from jax.sharding import PartitionSpec as P

    keys = list(args)

    def body(*vals):
        out = fn(dict(zip(keys, vals)))
        return {k: v[None] for k, v in out.items()}

    sm = jax.shard_map(body, mesh=mesh, in_specs=tuple(specs), out_specs=P("model"), check_vma=False)
    return jax.jit(sm)(*[args[k] for k in keys])


def _interp_ctx(spec, races=False):
    from jax.experimental.pallas import tpu as pltpu

    params = pltpu.InterpretParams(detect_races=True, dma_execution_mode="eager") if races else pltpu.InterpretParams()
    stack = contextlib.ExitStack()
    stack.enter_context(spec.export_context())
    stack.enter_context(pltpu.force_tpu_interpret_mode(params))
    return stack


def compare(ref, got):
    spec, _ = _spec()
    tol = spec.TOLERANCE
    rep = {}
    for k, r in ref.items():
        r = np.asarray(r, np.float32)
        g = np.asarray(got[k], np.float32)
        dd = np.abs(g - r)
        bad = ~(dd <= tol["atol"] + tol["rtol"] * np.abs(r))
        rep[k] = dict(max_abs=float(np.nanmax(dd)), rel_l2=float(np.linalg.norm(dd) / max(np.linalg.norm(r), 1e-30)),
                      mismatch=float(np.mean(dd > 0)), tol_fail=int(bad.sum()), finite=bool(np.isfinite(g).all()))  # fmt: skip
    return rep


def _cases(quick):
    """stage: one layer, rung 1 (one call) vs the reference, intermediates included.
    segment: rung 2 (one call of L layers) vs rung 1 (L calls) bit for bit, and vs the reference chain."""
    cs = [dict(kind="stage", rows=r, layers=1, routing=rt, ratio=2) for r in (6, 12, 24) for rt in ("uniform", "skewed", "empty")]
    cs += [dict(kind="stage", rows=12, layers=1, routing="skewed", ratio=k, counts=False, context=700) for k in (1, 2)]
    cs += [dict(kind="stage", rows=r, layers=1, routing="skewed", ratio=2, overlay=True) for r in (12, 24)]
    cs += [dict(kind="stage", rows=12, layers=1, routing="skewed", ratio=2, enter="residual"),
           dict(kind="stage", rows=24, layers=1, routing="skewed", ratio=2, gate_t=True),
           dict(kind="stage", rows=24, layers=1, routing="uniform", ratio=2, pad_requests=1)]  # fmt: skip
    cs += [dict(kind="segment", rows=r, layers=3, routing="uniform", ratio=1, counts=False, context=700) for r in (6, 12, 24)]
    cs += [dict(kind="segment", rows=r, layers=5, routing="skewed", ratio=2) for r in (6, 12, 24)]
    cs += [dict(kind="segment", rows=24, layers=3, routing="empty", ratio=2),
           dict(kind="segment", rows=12, layers=2, routing="uniform", ratio=2, overlay=True),
           dict(kind="segment", rows=12, layers=3, routing="skewed", ratio=2, mixed=True, counts=False, context=700),
           dict(kind="segment", rows=12, layers=3, routing="skewed", ratio=2, enter="residual", gate_t=True),
           dict(kind="segment", rows=6, layers=2, routing="uniform", ratio=2, stacked=True),
           dict(kind="races", rows=12, layers=2, routing="skewed", ratio=2),
           dict(kind="races", rows=6, layers=3, routing="empty", ratio=2)]  # fmt: skip
    if quick:
        cs = [c for c in cs if c.get("enter") or c.get("gate_t") or c.get("pad_requests")]
    return cs


KNOBS = ({"mk_prefetch": 0}, {"mk_prefetch": 1}, {"mk_layer_loop": 0}, {"mk_strided": 0}, {"expert_loop_depth": 2},
         {"expert_loop_depth": 4})  # fmt: skip (mk_prefetch 2 is the default)


def _key(c):
    return (f"{c['kind']} r{c['rows']}-L{c['layers']}-ratio{c['ratio']}{'+1' if c.get('mixed') else ''}-{c['routing']}"
            f"{'-derivedcounts' if not c.get('counts', True) else ''}"
            f"{'-ctx' + str(c['context']) if c.get('context', 32768) != 32768 else ''}{'-overlay' if c.get('overlay') else ''}"
            f"{'-enter_residual' if c.get('enter') == 'residual' else ''}{'-gateT' if c.get('gate_t') else ''}"
            f"{'-padreq' + str(c['pad_requests']) if c.get('pad_requests') else ''}{'-stackedexperts' if c.get('stacked') else ''}")


def run_numerics(quick, only_keys=None, knob_case=True):
    import jax
    import jax.numpy as jnp
    import ml_dtypes
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
    from jax.experimental.pallas import tpu as pltpu

    spec, m = _spec()
    mk = _mk()
    lel_u32 = _ref_expert_loop(m["loop"])
    mesh = spec.mesh({}, jax.devices()[:8])
    out = {"e_local": E_LOCAL, "cases": {}}

    def run(fn, args, races=False):
        mk.build_call.cache_clear()  # pallas_call fixes interpret mode when it is built
        with _interp_ctx(spec, races=races):
            pltpu.reset_tpu_interpret_mode_state()
            with contextlib.redirect_stdout(io.StringIO()) as log:
                res = jax.block_until_ready(_sharded(fn, args, _specs_for(spec, case, list(args)), mesh))
            found = bool(ipc.races.races_found) if races else None
        return {k: np.asarray(v.astype(jnp.float32)) for k, v in res.items()}, found, log.getvalue()

    for c in _cases(quick):
        key = _key(c)
        if only_keys and key not in only_keys:
            continue
        have_counts, overlay, context = c.get("counts", True), c.get("overlay", False), c.get("context", 32768)
        kinds = tuple((1 if (c.get("mixed") and li % 2) else c["ratio"]) for li in range(c["layers"]))
        t0 = time.time()
        try:
            case, names, values, ids = make_case(c["rows"], c["layers"], c["routing"], c["ratio"], context,
                                                 seed=c["rows"] + c["layers"], pad_requests=c.get("pad_requests", 0),
                                                 stacked=c.get("stacked", False))  # fmt: skip
            enter = c.get("enter", "pending_y")
            n_live = c["rows"] - 6 * c.get("pad_requests", 0) if c.get("pad_requests") else None
            n_u = [len({int(e) % 96 for e in ids.reshape(-1) if int(e) // 96 == ep}) for ep in range(4)]
            ref_args = {n: values[n] for n in names}
            fused_args = dict(ref_args)
            for li in range(c["layers"]):
                for n in BIG_U32:
                    v = values[f"l{li}.{n}"]
                    if n == "gate_w" and c.get("gate_t"):  # serving's nn.Linear form [384, 5120]
                        v = np.ascontiguousarray(v.T)
                    fused_args[f"u.l{li}.{n}"] = _u32(v)
            fz = dict(enter=enter, spec=spec, m=m, stacked=c.get("stacked", False))
            entry = dict(n_u_per_ep=n_u, kinds=kinds)
            if c["kind"] == "races":
                got, races, log = run(fused_chain(mk, case, {}, c["layers"], overlay, have_counts, kinds, **fz), fused_args,
                                      races=True)  # fmt: skip
                entry.update(races=races, race_log=log[-1500:] if races else "",
                             finite=all(bool(np.isfinite(v).all()) for v in got.values()))  # fmt: skip
            else:
                taps = c["kind"] == "stage"
                ref, _, _ = run(ref_chain(spec, m, lel_u32, case, overlay, have_counts, kinds, taps=taps, n_live=n_live,
                                          stacked=c.get("stacked", False)), ref_args)  # fmt: skip
                ref = {k: v[0] for k, v in ref.items()}
                got, _, _ = run(fused_chain(mk, case, {}, c["layers"], overlay, have_counts, kinds, taps=taps, **fz),
                                fused_args)  # fmt: skip
                # replicated outputs only (the q / o taps hold each rank's own heads)
                entry["rank_spread"] = max(float(np.max(np.abs(v - v[:1]))) for k, v in got.items()
                                           if k not in ("t_q3", "t_o3"))  # fmt: skip
                entry["vs_ref"] = compare(ref, {k: v[0] for k, v in got.items()})
                if c["kind"] == "segment":  # rung 2 vs rung 1: the same per-layer arithmetic, one call vs L calls
                    r1, _, _ = run(fused_chain(mk, case, {}, 1, overlay, have_counts, kinds, **fz), fused_args)
                    entry["rung2_eq_rung1"] = {k: bool(np.array_equal(r1[k], got[k])) for k in r1}
                    if knob_case and "knobs" not in out and c["layers"] == 3:
                        knobs = {}
                        for seg_h in (c["layers"], 1):
                            alt, _, _ = run(fused_chain(mk, case, {}, seg_h, overlay, have_counts, kinds, hoist=True, **fz),
                                            fused_args)  # fmt: skip
                            ref_h = got if seg_h == c["layers"] else r1
                            knobs[f"hoisted step / slab / raw gates, {seg_h} layer(s) per call"] = all(
                                np.array_equal(alt[k], ref_h[k]) for k in got)  # fmt: skip
                        for cfg in KNOBS:
                            alt, _, _ = run(fused_chain(mk, case, cfg, c["layers"], overlay, have_counts, kinds, **fz),
                                            fused_args)  # fmt: skip
                            knobs[json.dumps(cfg)] = all(np.array_equal(alt[k], got[k]) for k in got)
                            print("  knob", json.dumps(cfg), knobs[json.dumps(cfg)], flush=True)
                        out["knobs"] = dict(case=key, bit_identical=knobs)
                if c["kind"] == "stage" and "control" not in out:
                    # the reference's own sensitivity: one bf16 ulp on one input residual element
                    pert = dict(ref_args)
                    bits = np.array(ref_args["residual"]).view(np.uint16)
                    bits[min(2, c["rows"] - 1), 7] += 1
                    pert["residual"] = bits.view(ml_dtypes.bfloat16)
                    rp, _, _ = run(ref_chain(spec, m, lel_u32, case, overlay, have_counts, kinds), pert)
                    out["control"] = dict(case=key, what="reference with one bf16 ulp on residual[2, 7] vs reference",
                                          outputs=compare({k: ref[k] for k in rp}, {k: v[0] for k, v in rp.items()}))  # fmt: skip
            entry["seconds"] = round(time.time() - t0, 1)
            out["cases"][key] = entry
            line = f"numerics {key}: n_u/EP {n_u}"
            if "vs_ref" in entry:
                line += " | " + " ".join(f"{k} {v['rel_l2']:.1e}/{v['tol_fail']}" for k, v in entry["vs_ref"].items())
                line += f" | spread {entry['rank_spread']:.2g}"
            if "rung2_eq_rung1" in entry:
                line += f" | rung2==rung1 {all(entry['rung2_eq_rung1'].values())}"
            if c["kind"] == "races":
                line += f" | races {entry['races']} finite {entry['finite']}"
            print(line + f" ({entry['seconds']} s)", flush=True)
        except Exception as e:  # noqa: BLE001
            out["cases"][key] = dict(error=f"{type(e).__name__}: {str(e)[:3000]}", tb=traceback.format_exc()[-6000:])
            print("numerics", key, "ERROR", type(e).__name__, str(e)[:1500], flush=True)
    out["race_control"] = race_control()
    print("race control", out["race_control"], flush=True)
    return out


def race_control():
    import jax
    import jax.numpy as jnp
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["lower", "csa2", "numerics"])
    ap.add_argument("--cases", default="")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-knobs", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "results.json"))
    args = ap.parse_args()
    _spec()
    res = json.load(open(args.out)) if os.path.exists(args.out) else {}
    import jax

    res["env"] = dict(jax=jax.__version__, devices=len(jax.devices()), tree=TREE, xla_flags=os.environ["XLA_FLAGS"],
                      tree_head=subprocess.run(["git", "-C", TREE, "rev-parse", "--short=10", "HEAD"],
                                               capture_output=True, text=True).stdout.strip())  # fmt: skip
    if args.only in (None, "lower"):
        res["lower"] = run_lower(args.quick)
        json.dump(res, open(args.out, "w"), indent=1, default=str)
    if args.only in (None, "csa2"):
        res["csa2"] = run_csa2(args.quick)
        json.dump(res, open(args.out, "w"), indent=1, default=str)
    if args.only in (None, "numerics"):
        only = set(filter(None, args.cases.split(","))) or None
        new = run_numerics(args.quick, only, knob_case=not args.no_knobs)
        if only and "numerics" in res:
            res["numerics"]["cases"].update(new["cases"])
            for k in ("knobs", "race_control"):
                if k in new:
                    res["numerics"][k] = new[k]
        else:
            res["numerics"] = new
    json.dump(res, open(args.out, "w"), indent=1, default=str)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
