#!/usr/bin/env python3
"""Smoke test: lower one segment call for TPU (jax.export, platform tpu) on the Mac and list its Mosaic calls.

    python smoke_lower.py ROWS LAYERS [cfg-json]
"""

import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("SGLANG_TORCHTPU_TREE", os.path.expanduser("~/work/sglang-torchtpu-mk-rung2"))
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(HERE, "pack"))

import spec  # noqa: E402


def main():
    rows, layers = int(sys.argv[1]), int(sys.argv[2])
    cfg = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    spec._modules()
    import jax
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.models.deepseek_v41.kernels import l2_mk_segment as mk

    case = dict(rows=rows, layers=layers, ratio=2, routing="random", id_pool=64, context=32768)
    d = spec._dims(case)
    mesh = spec.mesh(case, jax.devices()[:8])
    shapes, specs = spec.input_specs(case), spec.in_specs(case)
    abstract = [jax.ShapeDtypeStruct(s, dt, sharding=NamedSharding(mesh, sp)) for (s, dt), sp in zip(shapes, specs)]
    shared_names = [n for n, *_ in spec._shared_table(d)]
    names = [n for n, *_ in spec._layer_table(d)]
    n_shared, n_layer = len(shared_names), len(names)

    def body(*args):
        sh = dict(zip(shared_names, args[:n_shared]))
        lw = [dict(zip(names, args[n_shared + i * n_layer : n_shared + (i + 1) * n_layer])) for i in range(layers)]
        extra = {}
        if os.environ.get("SMOKE_GATE_T"):
            lw = [dict(w, gate_w=w["gate_w"].T) for w in lw]
        if os.environ.get("SMOKE_ENTER") == "residual":
            extra = dict(enter="residual", q_lora=sh["y"][:, :1280], kv=sh["y"][:, :512])
        if os.environ.get("SMOKE_NLIVE"):
            extra["n_live"] = sh["starts"][-1] - 6
        out = mk.segment_call(
            None if extra.get("enter") else sh["y"], sh["residual"], sh["post"], sh["comb"], sh["pre"], sh["positions"],
            sh["rope_table"], sh["inv_rope"], sh["starts"], sh["swa_meta"], sh["main_words"], sh["main_scales"],
            sh["main_counts"], lw, (sh["w1"], sh["w2"], sh["s1"], sh["s2"]), sh["rank"], route_bias=sh["route_bias"],
            swa_overlay=False, cfg=cfg, **extra,
        )
        return out.y, out.residual, out.post, out.comb, out.pre

    fn = jax.shard_map(body, mesh=mesh, in_specs=tuple(specs), out_specs=(P(),) * 5, check_vma=False)
    from jax._src import config as jax_config

    t0 = time.time()
    with spec.export_context(), jax_config.export_ignore_forward_compatibility(True):
        exported = jax.export.export(jax.jit(fn), platforms=["tpu"])(*abstract)
        text = exported.mlir_module()
    calls = []
    for m in re.finditer(r'backend_config = "((?:[^"\\]|\\.)*)"(?:, kernel_name = "([^"]*)")?', text):
        un = re.sub(r"\\([0-9A-Fa-f]{2})", lambda h: chr(int(h.group(1), 16)), m.group(1))
        try:
            outer = json.loads(un)
            c = outer["custom_call_config"]
        except (ValueError, KeyError, TypeError):
            continue
        vmem = [x.get("size") for x in outer.get("scoped_memory_configs", []) if x.get("memory_space") == 1]
        body_len = len(c.get("body", ""))
        calls.append(dict(name=m.group(2), collective_id=c.get("collective_id"),
                          vmem_mib=round(vmem[0] / 2**20, 1) if vmem else None, body_bytes=body_len))  # fmt: skip
    print(json.dumps(dict(rows=rows, layers=layers, cfg=cfg, seconds=round(time.time() - t0, 1), calls=calls,
                          budget={k: round(v / 2**20, 2) for k, v in mk.vmem_budget(rows, layers).items()
                                  if isinstance(v, int)})))  # fmt: skip


if __name__ == "__main__":
    main()
