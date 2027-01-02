# SPDX-License-Identifier: Apache-2.0
"""Step time of the Muse Spark v2 decode megakernel (decode/tp) on one 2x2x1 host, no server.

The v2 counterpart of bench_muse_megakernel_step.py: random weights at the real per-device
geometry (the seeded builders of test_muse_megakernel_numerics.py), a reduced layer count with
the serving share of full-attention layers, and fp8 SEQ_ALONG_LANE KV pools that give every
request a long cached context. The program is the serving one: ``MuseMegakernel.config`` picks
the plan from the environment, ``callable_for`` builds megakernel + KV write, and the step goes
through ``torch.ops.sglang_tpu_pallas.muse_megakernel``. Run one process per device, with the
serving decode's environment exported first:

    eval $(python3 -m torch.tpu.distributed)
    export TORCH_TPU_TOPOLOGY TORCH_TPU_SLICEBUILDER_ADDRESSES WORLD_SIZE
    torchrun --nproc_per_node="$WORLD_SIZE" test/manual/tpu/bench_muse_megakernel_step.py \
        --cases 8x4@150000 16x4@150000 --layers 8 --global-layers 1,5 --steps 20

A case is <requests>x<rows per request>@<cached tokens per request> (one number, or a comma
list with one per request). Rank 0 prints one MK_BENCH
line per case: wall time per step (median, min, p90) of the compiled call, the same scaled to
62 layers, and the plan that was compiled (``cfg``). The q4 defaults (paired expert arms,
depth-5 expert ring, fp8 QK, pipelined attention tail) need SGLANG_TPU_MUSE_MK_QBLOCK=256 and
16 / 32 / 64 rows of 4 (ops._q4_tuned); with the env set, the fp4 experts are built in the
block-scaled layout (one bf16 scale row per QBLOCK K rows), as expert_requant leaves them.

Weights are random, so routing is uniform over the experts (more distinct experts per step than
serving): compare trends, not absolute MoE time.
"""

import argparse
import importlib.util
import json
import os
import statistics
import time
from types import SimpleNamespace

import msgspec
import torch
import torch.distributed as dist

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "mk_numerics", os.path.join(_HERE, "test_muse_megakernel_numerics.py")
)
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)

SERVING_LAYERS = 62
# cached K/V generated once per layer and repeated: the timing does not depend on the values
_SEED_PAGES = 64
# MKConfig fields reported per case (prefix match): the plan the planner picked
_CFG_PREFIXES = (
    "rows",
    "attn_",
    "kv_",
    "sal_",
    "swa_",
    "chunk_",
    "ex_",
    "expert_",
    "compact_",
    "qblock",
    "fp4_",
    "row_tile",
    "tile_loops",
    "tiled_",
    "pair_",
    "y_",
    "fold_",
    "alias_",
    "ring_slots",
    "stream_depth",
    "vmem_limit_bytes",
    "topk_",
    "untiled_max_rows",
)


class _RunnerV2(T._Runner):
    """T._Runner on muse_megakernel_v2: the attributes v2's MuseMegakernel.config and
    callable_for read (moe_mode "tp"), v2's module layout for the constants, and block-scaled
    fp4 expert slabs under SGLANG_TPU_MUSE_MK_QBLOCK."""

    def __init__(
        self, ops, n_layers: int, global_layers: tuple, rank: int, max_position: int
    ):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.megakernels.muse_megakernel.common import consts, plan, scratch

        # the names T._Runner reads off the v1 kernel module
        self.K = SimpleNamespace(
            SMALL=consts.SMALL,
            SMALL_ROWS=consts.SMALL_ROWS,
            NEG=consts.NEG,
            WEIGHT_NAMES=scratch.WEIGHT_NAMES,
            expert_units=plan.expert_units,
        )
        self.ops, self.rank = ops, rank
        self.n_layers, self.global_layers = n_layers, global_layers
        self.kinds = T._kinds(n_layers)
        self.overrides: dict = {}
        self.last_cfg = None
        self.qblock = tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.get()
        runner = self

        class _Fake:
            callable_for = ops.MuseMegakernel.callable_for

            def config(self, **kw):
                cfg = ops.MuseMegakernel.config(self, **kw)
                if runner.overrides:
                    cfg = msgspec.structs.replace(cfg, **runner.overrides)
                runner.last_cfg = cfg
                return cfg

        mk = _Fake()
        mk.geo = T._geometry(n_layers, global_layers)
        mk.tp_size = T.TP
        mk.kinds = self.kinds
        mk.max_position = max_position
        mk.chunk_pages = ops._CHUNK_PAGES
        mk.kv_packed = True
        mk.expert_groups = ()
        mk.moe_mode = "tp"
        mk._ops = {}
        self.mk = mk
        ops._INSTANCE[:] = [mk]
        ops._register_op()
        self.device = torch.device("tpu")
        # v2 serving has no KPERM layout on the TP decode (from_model refuses the env)
        self.kperm = False
        self.weights = self._weights(max_position)
        self.per_layer_experts = [
            [
                torch.stack(t).to(self.device)
                for t in zip(
                    *(self._slabs(l, e, k) for e in range(T.N_EXPERTS))
                )
            ]
            for l, k in enumerate(self.kinds)
        ]

    def _slabs(self, l: int, e: int, kind: str) -> list:
        w13, s13, w2, s2 = T.expert_slabs(l, self.rank, e, kind)
        if kind == "fp4" and self.qblock:
            # expert_requant's layout: scales [K / qblock, N] (the values do not matter here)
            s13 = s13[: T.EXPERT_HIDDEN // self.qblock].contiguous()
            s2 = s2[: T.INTER_LOCAL // self.qblock].contiguous()
        return [w13, s13, w2, s2]


def parse_case(s: str) -> "T.Case":
    shape, ctx = s.split("@")
    n_req, q = (int(x) for x in shape.split("x"))
    # one context for every request, or a comma list with one per request (requests of
    # different lengths share the page-table geometry of the longest, as in serving)
    ctxs = tuple(int(c) for c in ctx.split(","))
    if len(ctxs) == 1:
        ctxs = ctxs * n_req
    if len(ctxs) != n_req:
        raise ValueError(f"case {s!r}: {len(ctxs)} contexts for {n_req} requests")
    return T.Case(f"bench_{n_req}x{q}_{ctx.replace(',', '_')}", "sal_fp8", n_req, q, ctxs)


def pools(runner, case, st) -> list:
    out = []
    for l in range(runner.n_layers):
        pages = T.n_pool_pages(case, st, l, runner.global_layers)
        seed = T.pool_layout(
            T.kv_logical(case, l, runner.rank, min(pages, _SEED_PAGES)), case.kv
        )
        reps = -(-pages // seed.shape[0])
        out.append(seed.repeat(reps, 1, 1, 1, 1)[:pages].contiguous().to(runner.device))
    return out


def _plan(cfg) -> dict:
    if cfg is None:
        return {}
    return {
        k: getattr(cfg, k)
        for k in cfg.__struct_fields__
        if k.startswith(_CFG_PREFIXES)
        and isinstance(getattr(cfg, k), (bool, int, float, str))
    }


def bench(runner, case, expert_group, steps, warmup, overrides, xprof_dir=""):
    st = T.step_inputs(case)
    kv = pools(runner, case, st)
    runner.overrides = dict(overrides)
    runner.last_cfg = None
    experts = runner.experts(expert_group)
    d = runner.device
    meta = torch.tensor([st.n_live, runner.rank], dtype=torch.int32, device=d)
    op = torch.ops.sglang_tpu_pallas.muse_megakernel
    capture = []

    def run(meta, pos, pf, psw, emb, weights, experts, kv):
        return op(meta, pos, pf, psw, emb, weights, experts, kv, case.q, case.n_req, capture)

    torch._dynamo.reset()
    compiled = torch.compile(run, fullgraph=True, dynamic=False)
    args = (meta, st.pos.to(d), st.pf.to(d), st.psw.to(d), st.emb.to(d), runner.weights, experts, kv)
    times = []
    t_compile = time.perf_counter()
    for i in range(warmup + steps):
        dist.barrier()
        t0 = time.perf_counter()
        hid = compiled(*args)[0]
        # one scalar back to the host: the call has finished on this rank's device
        float(hid[0, 0].float().item())
        times.append(time.perf_counter() - t0)
        if i == 0:
            t_compile = time.perf_counter() - t_compile
    if xprof_dir:
        # every rank runs the traced steps; only rank 0 records them
        from pathlib import Path

        from sglang_tpu.profiler import start_tpu_profile, stop_tpu_profile

        dist.barrier()
        trace = (
            start_tpu_profile(output_dir=Path(xprof_dir) / case.name, with_cpu=False)
            if runner.rank == 0
            else None
        )
        for _ in range(3):
            dist.barrier()
            float(compiled(*args)[0][0, 0].float().item())
        if trace is not None:
            stop_tpu_profile(trace)
    dump_dir = os.environ.get("MUSE_BENCH_DUMP_DIR", "")
    if dump_dir:
        # after the timing: one more step, its hidden output saved per rank (same seeded
        # inputs and step count in every run, so two plans can be compared offline)
        import hashlib

        import numpy as np

        dist.barrier()
        out = compiled(*args)[0].float().cpu().numpy()
        os.makedirs(dump_dir, exist_ok=True)
        np.save(os.path.join(dump_dir, f"{case.name}_rank{runner.rank}.npy"), out)
        print(
            "MK_BENCH_DIGEST "
            + json.dumps(
                {
                    "case": case.name,
                    "rank": runner.rank,
                    "shape": list(out.shape),
                    "sha256": hashlib.sha256(out.tobytes()).hexdigest()[:16],
                    "absmax": float(np.abs(out).max()),
                }
            ),
            flush=True,
        )
        dist.barrier()
    t = sorted(times[warmup:])
    cfg = runner.last_cfg
    # ops._q4_tuned exists once the 4-token decode plan is in the tree
    _q4 = getattr(runner.ops, "_q4_tuned", None)
    # the report field only: newer trees pass the plan's geometry to _q4_tuned, read cfg instead
    try:
        q4 = (
            _q4(opt=bool(cfg.ex_opt), moe_mode="tp", rows=st.rows, q=case.q)
            if cfg is not None and _q4 is not None
            else None
        )
    except TypeError:
        q4 = None
    return {
        "kernel": "v2",
        "case": case.name,
        "rows": st.rows,
        "layers": runner.n_layers,
        "global_layers": len(runner.global_layers),
        "step_ms_median": round(statistics.median(t) * 1e3, 3),
        "step_ms_min": round(t[0] * 1e3, 3),
        "step_ms_p90": round(t[int(len(t) * 0.9) - 1] * 1e3, 3),
        "scaled_62_layers_ms": round(statistics.median(t) * 1e3 * SERVING_LAYERS / runner.n_layers, 2),
        "first_call_s": round(t_compile, 1),
        # False: the program came from the compile cache, so the plan below is unknown and
        # --cfg overrides were NOT applied
        "traced": cfg is not None,
        "qblock_env": runner.qblock,
        # ops._q4_tuned for this shape: the q4 decode defaults were on
        "q4_tuned": q4,
        "expert_groups": [list(g) for g in runner.mk.expert_groups],
        "overrides": {k: str(v) for k, v in overrides.items()},
        "cfg": _plan(cfg),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--global-layers", default="1,5")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--expert-group", type=int, default=2)
    ap.add_argument("--max-position", type=int, default=1048576)
    # MKConfig overrides, as the numerics test's --base-cfg (name=value)
    ap.add_argument("--cfg", nargs="*", default=[])
    # after the timed steps, record 3 more on rank 0 as an xprof trace under <dir>/<case>
    ap.add_argument("--xprof-dir", default="")
    args = ap.parse_args()

    dist.init_process_group(backend="tpu_dist")
    rank = dist.get_rank()
    if dist.get_world_size() != T.TP:
        raise RuntimeError(f"needs {T.TP} processes, got {dist.get_world_size()}")
    torch.set_num_threads(max(1, (os.cpu_count() or 8) // T.TP))
    torch._dynamo.config.cache_size_limit = 256
    from sglang_tpu.megakernels.muse_megakernel import ops

    cases = [parse_case(c) for c in args.cases]
    overrides = dict(T._parse_flag(f) for f in args.cfg)
    global_layers = tuple(int(x) for x in args.global_layers.split(",") if x)
    max_position = max([args.max_position] + [T.step_inputs(c).max_position for c in cases])
    t0 = time.time()
    runner = _RunnerV2(ops, args.layers, global_layers, rank, max_position)
    if rank == 0:
        mk_env = {k: v for k, v in sorted(os.environ.items()) if "_MK_" in k or "MUSE" in k}
        print(
            "MK_BENCH_SETUP "
            + json.dumps({"kernel": "v2", "weights_s": round(time.time() - t0, 1), "qblock": runner.qblock, "env": mk_env}),
            flush=True,
        )
    for case in cases:
        dist.barrier()
        try:
            res = bench(runner, case, args.expert_group, args.steps, args.warmup, overrides, args.xprof_dir)
        except Exception as exc:  # a plan that does not compile must not hide the other cases
            if rank == 0:
                print("MK_BENCH_FAIL " + json.dumps({"case": case.name, "error": repr(exc)[:400]}), flush=True)
            raise
        if rank == 0:
            print("MK_BENCH " + json.dumps(res, default=str), flush=True)
    print(f"MK_BENCH_DONE rank={rank}", flush=True)


if __name__ == "__main__":
    main()
