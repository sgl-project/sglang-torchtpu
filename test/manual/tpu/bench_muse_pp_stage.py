# SPDX-License-Identifier: Apache-2.0
"""Step time of the Muse Spark PP-stage prefill program (prefill/pp), without a server.

One pipeline stage as PP8 runs it: --layers layers whole on one device (tp 1: 128 query heads,
16 KV heads, 256 whole experts), one request, one --rows-token chunk after --ctx cached tokens.
Random weights and K/V in the serving layouts and dtypes at the real geometry (fp8
SEQ_ALONG_LANE KV pools of page 256, block-256 fp4 experts, e4m3 dense weights): timing does
not depend on the values.

Every process runs the same stage on its own device at the same time, as the eight stages of
the pipeline do:

    eval $(python3 -m torch.tpu.distributed)
    export TORCH_TPU_TOPOLOGY TORCH_TPU_SLICEBUILDER_ADDRESSES WORLD_SIZE
    torchrun --nproc_per_node="$WORLD_SIZE" test/manual/tpu/bench_muse_pp_stage.py \
        --ctx 0 172000 580000 --rows 4096 --layers 8 --global-layers 1,5 --steps 8

Each rank prints one `PPMK_BENCH {json}` line per context: wall ms per step (median, min, p90)
after the compile and --warmup steps, each step synchronized. One program is compiled for all
contexts (the page tables are sized for the largest). --xprof-dir: rank 0 captures 3 more
steps per context. MUSE_PP_RPA_OPTS / MUSE_PP_RPA_BLOCKS (prefill/pp/rpa.py) pick the
attention tile options and blocks.

Numerics (--check): every layer of the stage is run alone as a one-layer program on the
reference's own input stream and compared with the CPU reference of pp_stage_ref.py (stream
out, and the chunk's K/V read back from the pool); then the whole stage end to end. A small
case runs in minutes:

    torchrun --nproc_per_node="$WORLD_SIZE" test/manual/tpu/bench_muse_pp_stage.py \
        --check --ctx 3000 --rows 1024 --layers 3 --global-layers 1

prints `PPMK_CHECK {layer, rel_rms, max_rel_row, ok, ...}` per rank and layer and
`PPMK_CHECK_PASS` / `PPMK_CHECK_FAIL` per rank.

A/B of two variants of the program on identical inputs (--ab, or compare_variants() from
another script): the two environments are given as `K=V;K=V` or `K=V%K=V` (`-` is the
default environment), e.g. another window block against the default:

    ... bench_muse_pp_stage.py --ctx 3000 --rows 1024 --layers 2 --global-layers 1 \
        --ab - MUSE_PP_RPA_BLOCKS=256:768:128:512

prints `PPMK_AB {what, rel_rms, max_rel_row}` for the stream out and every layer's new K/V.
"""

import argparse
import contextlib
import json
import math
import os
import statistics
import sys
import time
import traceback

_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

HIDDEN, HEAD_DIM, Q_HEADS, KV_HEADS = 8192, 64, 128, 16
N_EXPERTS, TOP_K, EXPERT_HIDDEN, INTER = 256, 8, 4096, 4096
RMS_EPS, POST_EPS = 1e-5, 1e-8
SCALE_QUERY_BY, ATTN_SCALE = 5.473, 0.125
ROUTER_MULT, ROUTE_SCALE, ROUTER_EPS = 0.1768, 1.0, 1e-15
WINDOW, PAGE, ROPE_BASE = 2048, 256, 10000.0
QBLOCK = 256
_SEED_PAGES = 16
_OP_NS = "sglang_tpu_pallas"
_STATE: dict = {}


def _gen(rank: int, *key) -> torch.Generator:
    return torch.Generator().manual_seed(hash((rank, *key)) % (2**31))


def _fp8(t: torch.Tensor) -> torch.Tensor:
    return t.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)


def _rope_table(max_position: int) -> torch.Tensor:
    inv = 1.0 / (
        ROPE_BASE ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float64) / HEAD_DIM)
    )
    ang = torch.arange(max_position, dtype=torch.float64)[:, None] * inv
    return torch.cat(
        [ang.cos().repeat_interleave(2, 1), ang.sin().repeat_interleave(2, 1)], dim=1
    ).float()


def _dense_fp8(g, k: int, n: int):
    """(e4m3 [k, n] K-major slab, f32 [n] per-output-channel scales): outputs of order one."""
    w = _fp8(torch.randn(k, n, generator=g) * 32.0)
    s = torch.full((n,), 1.0 / (32.0 * math.sqrt(k)))
    return w, s


def build_weights(n_layers: int, max_position: int, rank: int, device) -> list:
    """rope, final_norm, smalls, wqkvg, wo, wpool, wrouter, wunpool on the device."""
    from sglang_tpu.megakernels.muse_megakernel.common.consts import (
        NEG,
        SMALL,
        SMALL_ROWS,
    )

    qd, kvd = Q_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
    qkvg = 2 * qd + 2 * kvd
    width = max(HIDDEN, qkvg)
    smalls = torch.zeros(n_layers, SMALL_ROWS, width)
    by = {"wqkvg": [], "wo": [], "wpool": [], "wunpool": [], "wrouter": []}
    shapes = {
        "wqkvg": (HIDDEN, qkvg),
        "wo": (qd, HIDDEN),
        "wpool": (HIDDEN, EXPERT_HIDDEN),
        "wunpool": (EXPERT_HIDDEN, HIDDEN),
    }
    for l in range(n_layers):
        g = _gen(rank, "dense", l)
        for name in ("pre_attn_w", "pre_ffn_w", "post_ffn_w"):
            smalls[l, SMALL[name], :HIDDEN] = torch.rand(HIDDEN, generator=g) * 0.4 + 0.8
        for name in ("pre_expert_w", "post_expert_w"):
            smalls[l, SMALL[name], :EXPERT_HIDDEN] = (
                torch.rand(EXPERT_HIDDEN, generator=g) * 0.4 + 0.8
            )
        for name, v in (
            ("attn_alpha", 1.0),
            ("attn_beta", 0.5),
            ("ffn_alpha", 1.0),
            ("ffn_beta", 0.5),
        ):
            smalls[l, SMALL[name], :HIDDEN] = v
        smalls[l, SMALL["expert_bias"]] = NEG
        # MUSE_PP_ROUTE_SKEW=<std>: a wider router bias, so rows per expert are uneven (the
        # default routes almost uniformly; serving routing is skewed)
        smalls[l, SMALL["expert_bias"], :N_EXPERTS] = torch.randn(
            N_EXPERTS, generator=g
        ) * max(0.01, float(os.environ.get("MUSE_PP_ROUTE_SKEW", "0") or 0))
        for name, (k, n) in shapes.items():
            w, s = _dense_fp8(g, k, n)
            by[name].append(w.to(device))
            smalls[l, SMALL[name + "_s"], :n] = s
        by["wrouter"].append(
            (torch.randn(HIDDEN, N_EXPERTS, generator=g) / math.sqrt(HIDDEN))
            .to(torch.bfloat16)
            .to(device)
        )
    final = torch.zeros(8, HIDDEN)
    final[0] = 1.0
    stacked = {n: torch.stack(v) for n, v in by.items()}
    return [
        _rope_table(max_position).to(device),
        final.to(device),
        smalls.to(device),
        stacked["wqkvg"],
        stacked["wo"],
        stacked["wpool"],
        stacked["wrouter"],
        stacked["wunpool"],
    ]


def build_experts(n_layers: int, rank: int, device, share: bool) -> list:
    """Per layer (w13, s13, w2, s2): block-QBLOCK fp4 experts, int32 words of 8 e2m1 codes along
    K, bf16 scales [E, K / QBLOCK, 1, N]. One expert's random words repeated over the experts
    (timing does not read the values); share: one layer's device tensors serve every layer."""

    def layer(l: int) -> list:
        g = _gen(rank, "experts", l)
        out = []
        for k, n in ((EXPERT_HIDDEN, 2 * INTER), (INTER, EXPERT_HIDDEN)):
            one = torch.randint(
                -(2**31), 2**31 - 1, (k // 8, n), dtype=torch.int64, generator=g
            ).to(torch.int32)
            words = one[None].repeat(N_EXPERTS, 1, 1)
            scale = (
                (torch.rand(N_EXPERTS, k // QBLOCK, 1, n, generator=g) * 0.5 + 0.75)
                / (3.0 * math.sqrt(k))
            ).to(torch.bfloat16)
            out += [words.to(device), scale.to(device)]
        return out

    if share:
        first = layer(0)
        return [t for _ in range(n_layers) for t in first]
    return [t for l in range(n_layers) for t in layer(l)]


def build_pools(n_layers: int, global_layers: tuple, pages_full: int, pages_swa: int,
                rank: int, device) -> list:
    """One fp8 SEQ_ALONG_LANE pool per layer: [pages, 2 * kv_heads (K_h0, V_h0, K_h1, ...),
    head_dim / 4, 4, page], page 0 unused; a few random pages repeated."""
    pools = []
    for l in range(n_layers):
        g = _gen(rank, "kv", l)
        x = torch.randn(_SEED_PAGES, PAGE, KV_HEADS, 2, HEAD_DIM, generator=g)
        k = x[..., 0, :]
        x[..., 0, :] = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + RMS_EPS)
        seed = (
            _fp8(x)
            .view(torch.uint8)
            .permute(0, 2, 3, 4, 1)
            .reshape(_SEED_PAGES, 2 * KV_HEADS, HEAD_DIM // 4, 4, PAGE)
            .contiguous()
        )
        pages = (pages_full if l in global_layers else pages_swa) + 1
        reps = -(-pages // _SEED_PAGES)
        pool = seed.repeat(reps, 1, 1, 1, 1)[:pages].contiguous()
        pools.append(pool.view(torch.float8_e4m3fn).to(device))
    return pools


def make_config(rows: int, n_layers: int, global_layers: tuple):
    from sglang_tpu.megakernels.muse_megakernel.common.config import PFConfig

    return PFConfig(
        hidden=HIDDEN,
        head_dim=HEAD_DIM,
        q_heads=Q_HEADS,
        kv_heads=KV_HEADS,
        n_layers=n_layers,
        n_experts=N_EXPERTS,
        top_k=TOP_K,
        expert_hidden=EXPERT_HIDDEN,
        tp=1,
        rms_eps=RMS_EPS,
        post_eps=POST_EPS,
        scale_query_by=SCALE_QUERY_BY,
        attn_scale=ATTN_SCALE,
        router_mult=ROUTER_MULT,
        route_scale=ROUTE_SCALE,
        router_eps=ROUTER_EPS,
        window=WINDOW,
        global_layers=global_layers,
        capture_layers=(),
        rows=rows,
        expert_kinds=("fp4",) * n_layers,
    )


def _jax_compat() -> None:
    """The tree targets JAX 0.11; on 0.10 alias what moved."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    if not hasattr(pltpu, "reciprocal") and hasattr(pl, "reciprocal"):
        pltpu.reciprocal = pl.reciprocal
    for name in ("semaphore_wait", "semaphore_signal", "semaphore_read", "DeviceIdType"):
        if not hasattr(pl, name) and hasattr(pltpu, name):
            setattr(pl, name, getattr(pltpu, name))


def fused_from_env(program) -> tuple:
    """PPMK_FUSED: comma-separated prefill/pp fused segments (program.FUSED_SEGMENTS), or
    `v1` / `all` for every one; empty is v0. --variant sets it for the whole run, --ab per arm
    (e.g. --ab - PPMK_FUSED=v1)."""
    spec = os.environ.get("PPMK_FUSED", "")
    if spec in ("v1", "all"):
        return tuple(program.FUSED_ALL)
    if spec == "v2":
        return tuple(program.FUSED_V2)
    if spec.startswith("v1,") or spec.startswith("v2,"):
        base = program.FUSED_ALL if spec[:2] == "v1" else program.FUSED_V2
        return tuple(base) + tuple(x for x in spec[3:].split(",") if x)
    return tuple(x for x in spec.split(",") if x)


def build_callable(cfg, first_stage: bool, last_stage: bool):
    """prefill/pp's body as one jitted program on this process's device (no mesh), exported
    for torch with the KV pools donated and aliased (as ops._export_program does on a mesh)."""
    import jax
    from torch_tpu._internal.pallas import pallas as pallas_impl

    from sglang_tpu.megakernels.muse_megakernel.prefill.pp import program
    from sglang_tpu.pallas_jax_op import _CpuExportJaxCallable

    fused = fused_from_env(program)
    body = program.build_forward(
        cfg, first_stage=first_stage, last_stage=last_stage, fused=fused
    )
    L = cfg.n_layers
    n_args = program.N_STEP_ARGS + program.N_WEIGHTS + program.n_expert_refs(cfg) + L
    kv0 = n_args - L

    def fn(*xs):
        # runs once per trace: compare_variants checks that each of its programs was traced
        _STATE["traces"] = _STATE.get("traces", 0) + 1
        return tuple(body(*xs))

    donate = tuple(range(kv0, n_args))
    jit_fn = jax.jit(fn, donate_argnums=donate, keep_unused=True)
    tag = (
        f"muse_prefill_pp_r{cfg.rows}_l{L}_f{int(first_stage)}{int(last_stage)}"
        + ("_" + "_".join(fused) if fused else "")
    )
    trace_key = pallas_impl._get_kernel_invocation_key(
        f"{tag}_{id(fn)}", [], {"donate": donate}
    )
    callable_ = _CpuExportJaxCallable(
        name=f"jax_{tag}",
        jit_fn=jit_fn,
        trace_key=trace_key,
        mesh=None,
        input_partition_specs=None,
        static_argnums=(),
        donate_argnums=donate,
        input_output_aliases={kv0 + i: 1 + i for i in range(L)},
    )
    callable_.sglang_output_shardings = ()
    return callable_


def register_op(key: str = "") -> None:
    """The stage op `muse_pp_prefill_stage<key>`, running _STATE["callable<key>"]: one op per
    program, so several programs (--check, compare_variants) compile side by side."""

    @torch.library.custom_op(
        f"{_OP_NS}::muse_pp_prefill_stage{key}", mutates_args=("kv",), device_types=["tpu"]
    )
    def op(
        meta: torch.Tensor,
        pos: torch.Tensor,
        kv_lens: torch.Tensor,
        cu_q: torch.Tensor,
        dist_: torch.Tensor,
        pf: torch.Tensor,
        psw: torch.Tensor,
        x: torch.Tensor,
        weights: list[torch.Tensor],
        experts: list[torch.Tensor],
        kv: list[torch.Tensor],
    ) -> torch.Tensor:
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with tpu_info_for_cpu_export():
            outs = _STATE["callable" + key](
                meta, pos, kv_lens, cu_q, dist_, pf, psw, x, *weights, *experts, *kv
            )
        return outs[0]

    @op.register_fake
    def _(meta, pos, kv_lens, cu_q, dist_, pf, psw, x, weights, experts, kv):
        return x.new_empty(x.shape, dtype=torch.bfloat16)


def make_runner(key: str, cfg, first_stage: bool = False, last_stage: bool = False,
                eager: bool = False, build=None):
    """A compiled callable (meta, pos, kv_lens, cu_q, dist, pf, psw, x, weights, experts, kv)
    -> stream out for one program, registered under its own op name. build: a function
    (cfg, first_stage, last_stage) -> exported callable replacing build_callable (a variant
    whose body lives elsewhere)."""
    _STATE["callable" + key] = (build or build_callable)(cfg, first_stage, last_stage)
    register_op(key)
    op = getattr(getattr(torch.ops, _OP_NS), "muse_pp_prefill_stage" + key)

    def run(meta, pos, kv_lens, cu_q, dist_, pf, psw, x, weights, experts, kv):
        return op(meta, pos, kv_lens, cu_q, dist_, pf, psw, x, weights, experts, kv)

    return run if eager else torch.compile(run, fullgraph=True, dynamic=False)


def step_inputs(ctx: int, rows: int, pps: int, swa_pages: int, rank: int) -> list:
    """CPU step operands [meta, pos, kv_lens, cu_q, dist, pf, psw, x] of one request's chunk
    of rows tokens after ctx cached ones."""
    g = _gen(rank, "step", ctx)
    n_pages = -(-(ctx + rows) // PAGE)
    pf = torch.zeros(pps, dtype=torch.int32)
    pf[:n_pages] = torch.arange(1, n_pages + 1, dtype=torch.int32)
    return [
        torch.tensor([rows, 0], dtype=torch.int32),
        torch.arange(ctx, ctx + rows, dtype=torch.int32),
        torch.tensor([ctx + rows], dtype=torch.int32),
        torch.tensor([0, rows], dtype=torch.int32),
        torch.tensor([1, 1, 1], dtype=torch.int32),
        pf,
        (torch.arange(pps, dtype=torch.int32) % swa_pages) + 1,
        torch.randn(rows, HIDDEN, generator=g).to(torch.bfloat16),
    ]


@contextlib.contextmanager
def _env(overrides: dict):
    old = {k: os.environ.get(k) for k in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _pool_bytes(pool: torch.Tensor) -> torch.Tensor:
    """A device fp8 pool as CPU uint8."""
    try:
        return pool.cpu().view(torch.uint8)
    except Exception:
        return pool.view(torch.uint8).cpu()


def _layer_slice(weights: list, experts: list, l: int):
    """The weights and experts of layer l alone, as a one-layer stage reads them."""
    rope, final = weights[0], weights[1]
    return [rope, final] + [w[l : l + 1] for w in weights[2:]], experts[4 * l : 4 * l + 4]


# --check tolerances: those of test_muse_mk_prefill_numerics.py for the same class of program
# (per row 5e-2 x 1.5, mean 3.5e-2 x 1.5): the attention tile's bf16 scores and fp8 Q^T and
# the e4m3 x e4m3 dense matmuls differ from f32 by a few percent, evenly over the rows; an
# indexing or layout mistake moves the rows it touches by O(10%) or more. Rows whose k-th
# and (k+1)-th router scores are within 1e-3 are left out (near_tie_rows): the device may
# route them to the other expert. The chunk's K/V are e4m3 values of the dense matmul's
# output, so a difference of bf16 size in it flips about one rounding in ten.
TOL_REL_RMS, TOL_ROW_REL, TOL_KV_REL_RMS = 5.25e-2, 7.5e-2, 4e-2
# The layer amplifies small differences: every dense matmul reads e4m3 rows, so a relative
# change of 1e-3 in its input flips a few percent of the roundings (each worth about 6%), and
# the router changes an expert wherever two scores are within the change. --check prints the
# reference's own response to a 1e-3 perturbation of layer 0's input (ref_sensitivity). So
# the stage end to end is not compared with the reference (measured on v0: median row 16%
# after three layers). Its composition (layer order, each layer's weights, experts and pool)
# is checked device against device: the whole stage against its layers run one by one as
# one-layer programs, each fed the previous one's output. That hand-off is rounded to bf16,
# the stage's own is f32, so the two drift apart by the same amplification (measured on v0
# with 3 layers: K/V of layer 0 identical, median row 2.8% and 6.9% on the K/V of layers 1
# and 2, 9.5% on the stream out). A layer wired to another layer's weights or pool has
# unrelated outputs (about 50% or more), so the gate is: layer 0's K/V identical and every
# median row under 20%. Use it with 2 or 3 layers; with more the drift itself grows.
TOL_CHAIN_KV0, TOL_CHAIN_MEDIAN_ROW = 1e-3, 2e-1


def run_check(args, rank: int, device) -> bool:
    """Teacher-forced per-layer check and an end-to-end check of the stage against the CPU
    reference (see the module docstring). One context (args.ctx[0])."""
    import pp_stage_ref as R
    from sglang_tpu.megakernels.muse_megakernel.common.consts import SMALL

    ctx, rows, L = args.ctx[0], args.rows, args.layers
    global_layers = tuple(int(x) for x in args.global_layers.split(",") if x)
    pps = -(-(ctx + rows) // PAGE)
    swa_pages = -(-(WINDOW + rows) // PAGE) + 1
    cpu = torch.device("cpu")
    w_cpu = build_weights(L, -(-(ctx + rows + 8) // 8) * 8, rank, cpu)
    e_cpu = build_experts(L, rank, cpu, not args.own_experts)
    kv_cpu = build_pools(L, global_layers, pps, swa_pages, rank, cpu)
    step_cpu = step_inputs(ctx, rows, pps, swa_pages, rank)
    pos, pf, psw, x = step_cpu[1], step_cpu[5], step_cpu[6], step_cpu[7]
    w_dev = [t.to(device) for t in w_cpu]
    e_dev = [t.to(device) for t in e_cpu]
    step_dev = [t.to(device) for t in step_cpu]
    geo = R.Geometry(sys.modules[__name__])
    R.LayerRef.quantize_expert_inputs = not args.check_ideal_experts
    one = {
        True: make_runner("_chk1g", make_config(rows, 1, (0,)), eager=args.eager),
        False: make_runner("_chk1w", make_config(rows, 1, ()), eager=args.eager),
    }
    kpos = torch.arange(ctx, ctx + rows)
    ok_all = True
    stream = x.float()
    chain = step_dev[7]
    chain_kv = []
    for l in range(L):
        is_global = l in global_layers
        t0 = time.time()
        ref = R.LayerRef(geo, SMALL, w_cpu, l, e_cpu[4 * l : 4 * l + 4])
        table = pf if is_global else psw
        out = ref.forward(stream, pos, kv_cpu[l].view(torch.uint8), table, is_global)
        ref_s = time.time() - t0
        sens = None
        if l == 0:
            # the reference's response to a relative 1e-3 perturbation of its input
            gp = _gen(rank, "perturb")
            pert = stream * (1.0 + 1e-3 * torch.randn(stream.shape, generator=gp))
            out_p = ref.forward(pert, pos, kv_cpu[l].view(torch.uint8), table, is_global)
            sens = {
                "stream": round(R.rel_errors(out_p["out"], out["out"], out["tie"] | out_p["tie"])[0], 5),
                "new_k": round(R.rel_errors(out_p["k_new"], out["k_new"])[0], 5),
                "rows_rerouted": int((out_p["ids"] != out["ids"]).any(1).sum()),
            }
        w_l, e_l = _layer_slice(w_dev, e_dev, l)
        pool = kv_cpu[l].to(device)
        inp = list(step_dev)
        inp[7] = stream.to(torch.bfloat16).to(device)
        dev = one[is_global](*inp, w_l, e_l, [pool])
        torch.accelerator.synchronize()
        tie = out["tie"]
        dev_cpu = dev.float().cpu()
        rel, row = R.rel_errors(dev_cpu, R.bf(out["out"]), tie)
        rel_all, _ = R.rel_errors(dev_cpu, R.bf(out["out"]))
        dk, dv = ref.pool_keys(_pool_bytes(pool), table, kpos)
        k_rel, _ = R.rel_errors(dk, out["k_new"])
        v_rel, _ = R.rel_errors(dv, out["v_new"])
        ok = (
            rel <= TOL_REL_RMS
            and row <= TOL_ROW_REL
            and k_rel <= TOL_KV_REL_RMS
            and v_rel <= TOL_KV_REL_RMS
        )
        ok_all &= ok
        print(
            "PPMK_CHECK "
            + json.dumps(
                {
                    "rank": rank,
                    "layer": l,
                    "kind": "global" if is_global else "window",
                    "rel_rms": round(rel, 5),
                    "max_rel_row": round(row, 5),
                    "rel_rms_all_rows": round(rel_all, 5),
                    "new_k_rel_rms": round(k_rel, 5),
                    "new_v_rel_rms": round(v_rel, 5),
                    "near_tie_rows": int(tie.sum()),
                    "ref_s": round(ref_s, 1),
                    **({"ref_sensitivity_1e-3": sens} if sens else {}),
                    "ok": ok,
                }
            ),
            flush=True,
        )
        stream = R.bf(out["out"])
        # the device chain: this layer on the previous one-layer program's own output
        pool_c = kv_cpu[l].to(device)
        inp[7] = chain
        chain = one[is_global](*inp, w_l, e_l, [pool_c])
        torch.accelerator.synchronize()
        chain_kv.append(ref.pool_keys(_pool_bytes(pool_c), table, kpos))
    # composition: the whole stage against its layers chained as one-layer programs
    full = make_runner("_chkfull", make_config(rows, L, global_layers), eager=args.eager)
    pools = [p.to(device) for p in kv_cpu]
    dev = full(*step_dev, w_dev, e_dev, pools)
    torch.accelerator.synchronize()
    rows_err = R.row_errors(dev.float().cpu(), chain.float().cpu())
    med = float(rows_err.median())
    reader = R.LayerRef.__new__(R.LayerRef)
    reader.g = geo
    kv_err = []
    for l in range(L):
        k, v = reader.pool_keys(
            _pool_bytes(pools[l]), pf if l in global_layers else psw, kpos
        )
        kv_err.append(
            max(
                float(R.row_errors(k, chain_kv[l][0]).median()),
                float(R.row_errors(v, chain_kv[l][1]).median()),
            )
        )
    ok = (
        med <= TOL_CHAIN_MEDIAN_ROW
        and kv_err[0] <= TOL_CHAIN_KV0
        and max(kv_err) <= TOL_CHAIN_MEDIAN_ROW
    )
    ok_all &= ok
    print(
        "PPMK_CHECK "
        + json.dumps(
            {
                "rank": rank,
                "layer": "all",
                "against": "one-layer programs chained",
                "layers": L,
                "median_rel_row": round(med, 5),
                "max_rel_row": round(float(rows_err.max()), 5),
                "kv_median_rel_row_per_layer": [round(e, 5) for e in kv_err],
                "ok": ok,
            }
        ),
        flush=True,
    )
    print(("PPMK_CHECK_PASS" if ok_all else "PPMK_CHECK_FAIL") + f" rank={rank}", flush=True)
    return ok_all


def compare_variants(variant_a: dict, variant_b: dict, case: dict) -> dict:
    """Run two variants of the stage program on identical inputs and print how far apart
    their outputs are.

    variant: {"name": str (op-name suffix, unique in the process), "cfg": PFConfig,
      "env": {VAR: value} set while the variant is built and run (default {}),
      "first_stage" / "last_stage": bool (default False),
      "build": optional (cfg, first_stage, last_stage) -> exported callable, for a body that
        is not prefill/pp's build_forward (default: build_callable)}
    case: {"ctx": int, "rank": int, "device": torch.device, "own_experts": bool (False),
      "eager": bool (False)}; rows, layers and global layers come from variant_a's cfg, and
      variant_b's must agree.

    Prints one `PPMK_AB {what, rel_rms, max_rel_row}` line for the stream out ("stream") and
    for the chunk's K and V of every layer read back from the pools ("k[l]", "v[l]"); b is
    measured against a. Returns {what: (rel_rms, max_rel_row)}. Bit-identical variants give 0.
    """
    import pp_stage_ref as R

    ca, cb = variant_a["cfg"], variant_b["cfg"]
    if (ca.rows, ca.n_layers, ca.global_layers) != (cb.rows, cb.n_layers, cb.global_layers):
        raise ValueError("compare_variants: the two configs differ in rows or layers")
    rows, L, global_layers = ca.rows, ca.n_layers, tuple(ca.global_layers)
    ctx, rank, device = case["ctx"], case["rank"], case["device"]
    pps = -(-(ctx + rows) // PAGE)
    swa_pages = -(-(WINDOW + rows) // PAGE) + 1
    cpu = torch.device("cpu")
    w_dev = [
        t.to(device) for t in build_weights(L, -(-(ctx + rows + 8) // 8) * 8, rank, cpu)
    ]
    e_dev = build_experts(L, rank, device, not case.get("own_experts", False))
    kv_cpu = build_pools(L, global_layers, pps, swa_pages, rank, cpu)
    step_cpu = step_inputs(ctx, rows, pps, swa_pages, rank)
    step_dev = [t.to(device) for t in step_cpu]
    pf, psw = step_cpu[5], step_cpu[6]
    kpos = torch.arange(ctx, ctx + rows)
    geo = R.Geometry(sys.modules[__name__])
    reader = R.LayerRef.__new__(R.LayerRef)
    reader.g = geo
    res = {}
    for v in (variant_a, variant_b):
        with _env(v.get("env", {})):
            fn = make_runner(
                "_ab_" + v["name"],
                v["cfg"],
                v.get("first_stage", False),
                v.get("last_stage", False),
                eager=case.get("eager", False),
                build=v.get("build"),
            )
            pools = [p.to(device) for p in kv_cpu]
            traces0 = _STATE.get("traces", 0)
            out = fn(*step_dev, w_dev, e_dev, pools)
            torch.accelerator.synchronize()
            if _STATE.get("traces", 0) == traces0:
                raise RuntimeError(
                    f"compare_variants: variant {v['name']} ran a cached executable "
                    "(its program was not traced)"
                )
        got = {"stream": out.float().cpu()}
        for l in range(L):
            k, val = reader.pool_keys(
                _pool_bytes(pools[l]), pf if l in global_layers else psw, kpos
            )
            got[f"k[{l}]"], got[f"v[{l}]"] = k, val
        res[v["name"]] = got
    a, b = res[variant_a["name"]], res[variant_b["name"]]
    out = {}
    for what in a:
        rel, row = R.rel_errors(b[what], a[what])
        out[what] = (rel, row)
        print(
            "PPMK_AB "
            + json.dumps(
                {
                    "rank": rank,
                    "a": variant_a["name"],
                    "b": variant_b["name"],
                    "what": what,
                    "rel_rms": round(rel, 6),
                    "max_rel_row": round(row, 6),
                }
            ),
            flush=True,
        )
    return out


def _parse_env(spec: str) -> dict:
    """`K=V;K=V` (or `%` between the pairs, which needs no shell quoting); `-` or an empty
    string is the default environment."""
    if spec in ("", "-"):
        return {}
    return dict(kv.split("=", 1) for kv in spec.replace("%", ";").split(";") if kv)


def bench_ctx(ctx: int, args, static: dict, rank: int, device) -> dict:
    rows = args.rows
    g = _gen(rank, "step", ctx)
    pps, swa_pages = static["pps"], static["swa_pages"]
    n_pages = -(-(ctx + rows) // PAGE)
    pos = torch.arange(ctx, ctx + rows, dtype=torch.int32)
    pf = torch.zeros(pps, dtype=torch.int32)
    pf[:n_pages] = torch.arange(1, n_pages + 1, dtype=torch.int32)
    psw = (torch.arange(pps, dtype=torch.int32) % swa_pages) + 1
    x = torch.randn(rows, HIDDEN, generator=g).to(torch.bfloat16)
    step = [
        torch.tensor([rows, 0], dtype=torch.int32),
        pos,
        torch.tensor([ctx + rows], dtype=torch.int32),
        torch.tensor([0, rows], dtype=torch.int32),
        torch.tensor([1, 1, 1], dtype=torch.int32),
        pf,
        psw,
        x,
    ]
    step = [t.to(device) for t in step]
    op = getattr(torch.ops, _OP_NS).muse_pp_prefill_stage
    weights, experts, kv = static["weights"], static["experts"], static["kv"]

    def call():
        out = static["fn"](*step, weights, experts, kv)
        torch.accelerator.synchronize()
        return out

    t0 = time.perf_counter()
    dist.barrier()
    out = call()
    first_s = time.perf_counter() - t0
    finite = bool(torch.isfinite(out.float()).all().item())
    times = []
    for _ in range(args.warmup + args.steps):
        dist.barrier()
        t0 = time.perf_counter()
        call()
        times.append(time.perf_counter() - t0)
    if args.xprof_dir:
        from pathlib import Path

        from sglang_tpu.profiler import start_tpu_profile, stop_tpu_profile

        dist.barrier()
        trace = (
            start_tpu_profile(output_dir=Path(args.xprof_dir) / f"ctx{ctx}", with_cpu=False)
            if rank == 0
            else None
        )
        for _ in range(3):
            dist.barrier()
            call()
        if trace is not None:
            stop_tpu_profile(trace)
    t = sorted(times[args.warmup :])
    med = statistics.median(t)
    return {
        "rank": rank,
        "ctx": ctx,
        "rows": rows,
        "layers": args.layers,
        "global_layers": list(static["global_layers"]),
        "ms_median": round(med * 1e3, 2),
        "ms_min": round(t[0] * 1e3, 2),
        "ms_p90": round(t[max(0, int(len(t) * 0.9) - 1)] * 1e3, 2),
        "ms_per_layer": round(med * 1e3 / args.layers, 2),
        "tok_per_s": round(rows / med, 0),
        "first_call_s": round(first_s, 1),
        "finite": finite,
        "rpa_opts": os.environ.get("MUSE_PP_RPA_OPTS", "default"),
        "rpa_blocks": os.environ.get("MUSE_PP_RPA_BLOCKS", "default"),
        "variant": os.environ.get("PPMK_FUSED", "") or "v0",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", nargs="+", type=int, required=True)
    ap.add_argument("--rows", type=int, default=4096)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--global-layers", default="1,5")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--xprof-dir", default="")
    ap.add_argument("--first-stage", action="store_true")
    ap.add_argument("--last-stage", action="store_true")
    # every layer its own expert tensors (HBM as in serving) instead of one layer's shared
    ap.add_argument("--own-experts", action="store_true")
    ap.add_argument("--eager", action="store_true")
    # numerics: per-layer and end-to-end check against the CPU reference (first --ctx only)
    ap.add_argument("--check", action="store_true")
    # --check: reference without the e4m3 rounding of the expert matmuls' inputs (diagnosis)
    ap.add_argument("--check-ideal-experts", action="store_true")
    # A/B of two environments ("K=V;K=V" or "K=V%K=V", "-" = default) on identical inputs
    ap.add_argument("--ab", nargs=2, metavar=("ENV_A", "ENV_B"), default=None)
    # prefill/pp fused segments for the whole run: comma list, or v1 for all (default v0)
    ap.add_argument("--variant", default=None)
    args = ap.parse_args()
    if args.variant is not None:
        os.environ["PPMK_FUSED"] = "" if args.variant in ("v0", "-") else args.variant

    dist.init_process_group(backend="tpu_dist")
    rank = dist.get_rank()
    torch.set_num_threads(max(1, (os.cpu_count() or 8) // max(1, dist.get_world_size())))
    torch._dynamo.config.cache_size_limit = 256
    device = torch.device("tpu")
    global_layers = tuple(int(x) for x in args.global_layers.split(",") if x)
    try:
        t0 = time.time()
        max_ctx = max(args.ctx)
        pps = -(-(max_ctx + args.rows) // PAGE)
        swa_pages = -(-(WINDOW + args.rows) // PAGE) + 1
        _jax_compat()
        if args.check or args.ab:
            torch._dynamo.reset()
            if args.check:
                ok = run_check(args, rank, device)
            else:
                cfg = make_config(args.rows, args.layers, global_layers)
                case = {
                    "ctx": args.ctx[0],
                    "rank": rank,
                    "device": device,
                    "own_experts": args.own_experts,
                    "eager": args.eager,
                }
                compare_variants(
                    {"name": "a", "cfg": cfg, "env": _parse_env(args.ab[0])},
                    {"name": "b", "cfg": cfg, "env": _parse_env(args.ab[1])},
                    case,
                )
                ok = True
            print(f"PPMK_DONE rank={rank}", flush=True)
            dist.barrier()
            if not ok:
                raise SystemExit(1)
            return
        cfg = make_config(args.rows, args.layers, global_layers)
        _STATE["callable"] = build_callable(cfg, args.first_stage, args.last_stage)
        register_op()
        op = getattr(torch.ops, _OP_NS).muse_pp_prefill_stage

        def run(meta, pos, kv_lens, cu_q, dist_, pf, psw, x, weights, experts, kv):
            return op(meta, pos, kv_lens, cu_q, dist_, pf, psw, x, weights, experts, kv)

        fn = run
        if not args.eager:
            torch._dynamo.reset()
            fn = torch.compile(run, fullgraph=True, dynamic=False)
        static = {
            "fn": fn,
            "pps": pps,
            "swa_pages": swa_pages,
            "global_layers": global_layers,
            "weights": build_weights(
                args.layers, -(-(max_ctx + args.rows + 8) // 8) * 8, rank, device
            ),
            "experts": build_experts(args.layers, rank, device, not args.own_experts),
            "kv": build_pools(args.layers, global_layers, pps, swa_pages, rank, device),
        }
        if rank == 0:
            print(
                "PPMK_SETUP "
                + json.dumps(
                    {
                        "world": dist.get_world_size(),
                        "setup_s": round(time.time() - t0, 1),
                        "layers": args.layers,
                        "global_layers": list(global_layers),
                        "rows": args.rows,
                        "pps": pps,
                    }
                ),
                flush=True,
            )
        for ctx in args.ctx:
            dist.barrier()
            res = bench_ctx(ctx, args, static, rank, device)
            print("PPMK_BENCH " + json.dumps(res), flush=True)
    except Exception as exc:
        tb = traceback.format_exc().replace("\n", " | ")
        print(
            "PPMK_FAIL "
            + json.dumps({"rank": rank, "error": repr(exc)[:1500], "tb": tb[-3000:]}),
            flush=True,
        )
        raise
    print(f"PPMK_DONE rank={rank}", flush=True)


if __name__ == "__main__":
    main()
