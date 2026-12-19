"""Anvil recipe: batched RPA's transposed prefill tile with its ServingConfigs opt-ins added in turn.

Usage: python3 -m anvil sweep create --script benchmark/kernels/pallas_batched_rpa/anvil_transposed_opts.py
    --checkout <worktree> --llo all [--dim context=0,8192,131072,262144,524288,786432]

Per-rank geometry of an SP + TP prefill on a QK-normed model: 16 q heads over 2 fp8 KV heads, head_dim
64, SEQ_ALONG_LANE pool with page 256, q already in the kernel layout. 8 ranks on one tpu7x 2x2x1 host
run the same chunk. Calls kernel.rpa_kernel directly (the wrapper sets no opt-in).

arm (cumulative): 0 transposed only (what main runs), 1 + no_max, 2 + skip_pad_q, 3 + transposed_tri,
  4 + transposed_out_tok, 5 + guard_new_kv (all)
layer: 0 global (blocks 1024:1024), 1 sliding window 2048 (512:512)
numerics: k in 1..4 -> 1 + METRICS[k - 1] as the only output (ref_err = the metric): rel-L2 / max |diff|
  against an f32 softmax on every 32nd query row ("ref"), or against arm 0's kernel ("ab")
rows: q tokens per rank; context: cached tokens before the chunk (runtime).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from anvil.agent_sdk.lib import JaxKernelBenchCase, Shape, compile_dim, runtime_dim
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

TOPOLOGY = "2x2x1"
TP, HD, QH, KVH = 8, 64, 16, 2
G = QH // KVH
PAGE, PACK = 256, 4
WINDOW = 2048
N_PAGES = 3104  # context 786432 + rows 8192 = 3104 pages, plus the null page
N_IDX = 4098
REF_ROWS = (
    256  # numerics: the f32 reference on every 32nd query row (keys up to 794624)
)
REF_IDX = np.arange(REF_ROWS, dtype=np.int32) * 32 + 31
SWA_PAGES = 41  # the sptp recipe's ring: ceil((2048 + 8192) / 256) + 1
FP8 = jnp.float8_e4m3fn
Q_GAIN = 5.473  # scale_query_by: q is rms-normed per head times this, k rms-normed
SM_SCALE = HD**-0.5

METRICS = ("ref_rel", "ref_max", "ab_rel", "ab_max")

ARMS = (
    {},
    {"no_max": True},
    {"no_max": True, "skip_pad_q": True},
    {"no_max": True, "skip_pad_q": True, "transposed_tri": True},
    {
        "no_max": True,
        "skip_pad_q": True,
        "transposed_tri": True,
        "transposed_out_tok": True,
    },
    {
        "no_max": True,
        "skip_pad_q": True,
        "transposed_tri": True,
        "transposed_out_tok": True,
        "guard_new_kv": True,
    },
)


@dataclass(frozen=True, order=True)
class OptShape(Shape):
    arm: int = compile_dim("0 transposed .. 5 all opt-ins (cumulative)")
    layer: int = compile_dim("0 global, 1 swa")
    numerics: int = compile_dim("1: error metrics instead of the output")
    rows: int = compile_dim("q tokens per rank")
    context: int = runtime_dim("cached tokens")


def _hash(shape, salt):
    i = jnp.zeros(shape, jnp.uint32)
    for d in range(len(shape)):
        i = i * jnp.uint32(shape[d]) + jax.lax.broadcasted_iota(jnp.uint32, shape, d)
    x = i * jnp.uint32(2654435761) + jnp.uint32(salt * 40503 + 1)
    x = x ^ (x >> 15)
    x = x * jnp.uint32(2246822519)
    return x ^ (x >> 13)


def _normal(shape, salt):  # approx N(0, 1): sum of 4 uniforms
    u = sum(
        (_hash(shape, salt * 7 + j) >> 8).astype(jnp.float32) / 2.0**23 - 1.0
        for j in range(4)
    )
    return u * (3.0 / 4.0) ** 0.5


def _rms(x, gain=1.0):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-5) * gain


def _cfgs(opts, *, rows, window, n_idx):
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.attention.pallas.batched_rpa import configs
    from sglang_tpu.attention.pallas.batched_rpa.wrapper import calculate_block_sizes

    model = configs.ModelConfigs(
        num_q_heads=QH,
        num_kv_heads=KVH,
        head_dim=HD,
        sliding_window=window,
        sm_scale=SM_SCALE,
        soft_cap=None,
        mask_value=jnp.finfo(jnp.bfloat16).min,
        has_attention_sink=False,
    )
    serve = configs.ServingConfigs(
        num_seqs=1,
        num_page_indices=n_idx,
        total_q_tokens=rows,
        dtype_q=jnp.dtype(jnp.bfloat16),
        dtype_kv=jnp.dtype(FP8),
        dtype_out=jnp.dtype(jnp.bfloat16),
        page_size=PAGE,
        scale_q=None,
        scale_k=1.0,
        scale_v=1.0,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        cache_only=False,
        skip_kv_write=False,
        return_lse=False,
        cp_group_size=None,
        skip_full_tile_mask=True,
        transposed=True,
        **opts,
    )
    vmem = pltpu.get_tpu_info().vmem_capacity_bytes
    _, pre = calculate_block_sizes(model, serve, vmem)
    bq, bkv = (1024, 1024) if window is None else (512, 512)
    blk = dataclasses.replace(
        pre, bq_sz=bq, bq_c_sz=math.gcd(bq, pre.bq_c_sz), bkv_sz=bkv
    )
    return configs.RpaConfigs(
        block=blk,
        model=model,
        serve=serve,
        vmem_limit_bytes=vmem,
        mode=configs.RpaCase.MIXED,
    )


def _new_kv(k, v):
    t = k.shape[0]
    tp = -(-t // PAGE) * PAGE
    kv = jnp.pad(
        jnp.concatenate([k, v], axis=-1).reshape(t, 2 * KVH, HD),
        ((0, tp - t), (0, 0), (0, 0)),
    )
    return kv.reshape(tp, 2 * KVH, HD // PACK, PACK).transpose(1, 2, 3, 0)


def _rpa(opts, window, q, k, v, kv, kv_lens, pt, cu_q):
    """-> (o as [KVH, T, G, HD], kv)."""
    from sglang_tpu.attention.pallas.batched_rpa import kernel, schedule

    t = k.shape[0]
    cfgs = _cfgs(opts, rows=t, window=window, n_idx=pt.shape[0])
    dist = jnp.ones((3,), jnp.int32)
    sched = schedule.generate_rpa_metadata(
        cu_q,
        kv_lens,
        dist,
        cfgs=cfgs,
        skip_kv_update=False,
        cp_rank=None,
        kv_lens_global=None,
    )
    o, kv, _ = kernel.rpa_kernel(
        cu_q,
        kv_lens,
        pt,
        sched,
        q,
        _new_kv(k, v),
        kv,
        None,
        cfgs=cfgs,
        lse_hbm=None,
        cp_rank=None,
        kv_lens_global=None,
    )
    if cfgs.serve.transposed_out_tok:
        o = o[0].reshape(t, KVH, G, HD).transpose(1, 0, 2, 3)
    else:
        o = o.reshape(KVH, t, G, 128)[..., :HD]
    return o, kv


class RpaOpts(JaxKernelBenchCase):
    SHAPE = OptShape
    GRID = {
        "arm": [0, 1, 2, 3, 4, 5],
        "layer": [0, 1],
        "numerics": [0],
        "rows": [8192],
        "context": [0, 8192, 131072, 262144, 524288, 786432],
    }
    CARRY = True

    def mesh(self, devices):
        return jax.sharding.Mesh(
            np.asarray(sorted(devices, key=lambda d: d.id)[:TP]), ("model",)
        )

    def inputs(self, mesh, b):
        T = b.rows
        sh = NamedSharding(mesh, P("model"))

        def s(shape, dt):
            return jax.ShapeDtypeStruct((TP * shape[0], *shape[1:]), dt, sharding=sh)

        return {
            "q": s((KVH, T, G // 2, 2, 128), jnp.bfloat16),
            "kall": s((N_PAGES * PAGE, KVH, HD), FP8),
            "vall": s((N_PAGES * PAGE, KVH, HD), FP8),
            "kv": s((N_PAGES + 1, 2 * KVH, HD // PACK, PACK, PAGE), FP8),
            "kv_lens": s((1,), jnp.int32),
            "pt": s((N_IDX,), jnp.int32),
            "cu_q": s((2,), jnp.int32),
        }

    def init_inputs(self, mesh, b, runtime):
        context = runtime["context"]
        T = b.rows
        specs = self.inputs(mesh, b)
        swa = b.layer == 1

        def make(context):
            q = _rms(_normal((T, QH, HD), 1), Q_GAIN).astype(jnp.bfloat16)
            q = jnp.pad(
                q.reshape(T, KVH, G // 2, 2, HD), ((0, 0),) * 4 + ((0, 128 - HD),)
            )
            q = jnp.tile(q.swapaxes(0, 1), (TP, 1, 1, 1, 1))
            n = N_PAGES * PAGE
            kall = _rms(_normal((n, KVH, HD), 2)).astype(FP8)
            vall = (_normal((n, KVH, HD), 3) * 0.5).astype(FP8)
            kvt = jnp.concatenate([kall, vall], axis=-1).reshape(
                N_PAGES, PAGE, 2 * KVH, HD // PACK, PACK
            )
            kvt = kvt.transpose(0, 2, 3, 4, 1)
            live = (jnp.arange(N_PAGES) * PAGE < context)[:, None, None, None, None]
            kvt = jnp.where(live, kvt, jnp.zeros_like(kvt))
            pool = jnp.concatenate([jnp.zeros((1, *kvt.shape[1:]), FP8), kvt])
            p = jnp.arange(N_IDX, dtype=jnp.int32)
            if swa:  # the ring maps logical page i -> 1 + i % 41; slot s holds the last cached page
                # with i % 41 == s - 1 (the chunk's pages are written by the kernel)
                last = (context + PAGE - 1) // PAGE - 1
                r = jnp.arange(SWA_PAGES)
                i = last - jnp.mod(last - r, SWA_PAGES)
                ring = jnp.where(
                    (i >= 0)[:, None, None, None, None], kvt[jnp.maximum(i, 0)], 0
                )
                pool = jnp.zeros_like(pool).at[1 : 1 + SWA_PAGES].set(ring.astype(FP8))
                pt = 1 + p % SWA_PAGES
            else:
                pt = 1 + jnp.minimum(p, N_PAGES - 1)
            rep = lambda x: jnp.tile(x, (TP,) + (1,) * (x.ndim - 1))
            return {
                "q": q,
                "kall": rep(kall),
                "vall": rep(vall),
                "kv": rep(pool),
                "kv_lens": jnp.full((TP,), context + T, jnp.int32),
                "pt": rep(pt),
                "cu_q": jnp.tile(jnp.array([0, T], jnp.int32), TP),
            }

        return jax.jit(make, out_shardings={k: s.sharding for k, s in specs.items()})(
            context
        )

    def step(self, weights, inputs, b):
        T = b.rows
        window = WINDOW if b.layer == 1 else None
        opts = ARMS[b.arm]

        def call(opts, q, kall, vall, kv, kv_lens, pt, cu_q):
            ctx = kv_lens[0] - T
            k = jax.lax.dynamic_slice_in_dim(kall, ctx, T, 0)
            v = jax.lax.dynamic_slice_in_dim(vall, ctx, T, 0)
            return _rpa(opts, window, q, k, v, kv, kv_lens, pt, cu_q)

        def ref(q, kall, vall, kv_lens):
            """f32 softmax on the REF_IDX query rows."""
            ctx = kv_lens[0] - T
            qf = q[..., :HD].astype(jnp.float32).reshape(KVH, T, G, HD)[:, REF_IDX]
            sc = SM_SCALE
            kf = kall.astype(jnp.float32)
            vf = vall.astype(jnp.float32)
            n = kf.shape[0]
            nb = REF_ROWS // 32
            qb = qf.reshape(KVH, nb, 32, G, HD).transpose(1, 0, 2, 3, 4)

            def blk(args):
                i, qq = args
                tb = qq.shape[1]
                pos = ctx + jax.lax.dynamic_slice_in_dim(
                    jnp.asarray(REF_IDX), i * tb, tb
                )
                d = pos[:, None] - jnp.arange(n)[None, :]
                m = d >= 0
                if window is not None:
                    m = m & (d < window)
                s = jnp.einsum("htgd,nhd->htgn", qq, kf, precision="highest") * sc
                s = jnp.where(m[None, :, None, :], s, -jnp.inf)
                return jnp.einsum(
                    "htgn,nhd->htgd",
                    jax.nn.softmax(s, axis=-1),
                    vf,
                    precision="highest",
                )

            o = jax.lax.map(blk, (jnp.arange(nb), qb))
            return o.transpose(1, 0, 2, 3, 4).reshape(KVH, REF_ROWS, G, HD)

        def body(q, kall, vall, kv, kv_lens, pt, cu_q):
            o, kv2 = call(opts, q, kall, vall, kv, kv_lens, pt, cu_q)
            if not b.numerics:
                return o, kv2
            out = {}

            def metrics(name, x, y):
                x = x.astype(jnp.float32)
                y = y.astype(jnp.float32)
                num = jax.lax.psum(jnp.sum((x - y) ** 2), "model")
                den = jax.lax.psum(jnp.sum(y * y), "model")
                out[f"{name}_rel"] = jnp.full(
                    (1,), 1.0 + jnp.sqrt(num / den), jnp.float32
                )
                out[f"{name}_max"] = jnp.full(
                    (1,),
                    1.0 + jax.lax.pmax(jnp.max(jnp.abs(x - y)), "model"),
                    jnp.float32,
                )

            name = METRICS[b.numerics - 1]
            kind = name.split("_")[0]
            if kind == "ab":
                other, _ = call(ARMS[0], q, kall, vall, kv, kv_lens, pt, cu_q)
            else:
                other = ref(q, kall, vall, kv_lens)
            metrics(kind, o if kind == "ab" else o[:, REF_IDX], other)
            out = {name: out[name]}
            return out, kv2

        names = ["q", "kall", "vall", "kv", "kv_lens", "pt", "cu_q"]
        args = [inputs[n] for n in names]
        if not b.numerics:
            f = jax.shard_map(
                body,
                in_specs=(P("model"),) * 7,
                out_specs=(P("model"), P("model")),
                check_vma=False,
            )
            o, kv = f(*args)
            return o, {**inputs, "kv": kv}
        mnames = [METRICS[b.numerics - 1]]
        f = jax.shard_map(
            body,
            in_specs=(P("model"),) * 7,
            out_specs=({n: P("model") for n in mnames}, P("model")),
            check_vma=False,
        )
        o, kv = f(*args)
        return o, {**inputs, "kv": kv}

    def reference_step(self, weights, inputs, b):
        if not b.numerics:
            return self.step(weights, inputs, b)
        mnames = [METRICS[b.numerics - 1]]
        return {n: jnp.ones((TP,), jnp.float32) for n in mnames}, inputs
