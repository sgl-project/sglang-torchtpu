"""Anvil recipe: removal ablation of batched RPA's transposed prefill opt-ins on partial q blocks.

Usage: python3 -m anvil sweep create --script benchmark/kernels/pallas_batched_rpa/anvil_transposed_ablation.py
    --checkout <worktree> --llo all

Geometry as anvil_transposed_opts.py (16 q heads over 2 fp8 KV heads per rank, head_dim 64, SEQ_ALONG_LANE,
page 256), 8 ranks on one tpu7x 2x2x1 host, each the same batch. Calls kernel.rpa_kernel directly.

arm: 0 all opt-ins, 1 all minus skip_pad_q, 2 all minus transposed_out_tok
layer: 0 global (blocks 1024:1024), 1 sliding window 2048 (512:512)
case (query tokens per sequence, in a buffer of 8192 tokens; last global / window q block fill):
  0 one of 8192 (full / full)    1 one of 8000 (832 / 320)    2 one of 7700 (532 / 20)
  3 four of 1900, 1980, 2050, 2100 (876, 956, 2, 52 / 364, 444, 2, 52)
context: cached tokens before the chunk, the same for every sequence (runtime).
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
T_BUF = 8192
PPS = 64  # page-table entries per sequence: context 8192 + 8192 tokens
SWA_PAGES = 41  # a sequence's SWA ring: ceil((2048 + 8192) / 256) + 1
FP8 = jnp.float8_e4m3fn
Q_GAIN = 5.473
SM_SCALE = HD**-0.5

CASES = ((8192,), (8000,), (7700,), (1900, 1980, 2050, 2100))
ALL = {
    "no_max": True,
    "skip_pad_q": True,
    "transposed_tri": True,
    "transposed_out_tok": True,
    "guard_new_kv": True,
}
ARMS = (ALL, {**ALL, "skip_pad_q": False}, {**ALL, "transposed_out_tok": False})


@dataclass(frozen=True, order=True)
class AblShape(Shape):
    arm: int = compile_dim("0 all, 1 all - skip_pad_q, 2 all - out_tok")
    layer: int = compile_dim("0 global, 1 swa")
    case: int = compile_dim("sequence lengths, see CASES")
    context: int = runtime_dim("cached tokens per sequence")


def _hash(shape, salt):
    i = jnp.zeros(shape, jnp.uint32)
    for d in range(len(shape)):
        i = i * jnp.uint32(shape[d]) + jax.lax.broadcasted_iota(jnp.uint32, shape, d)
    x = i * jnp.uint32(2654435761) + jnp.uint32(salt * 40503 + 1)
    x = x ^ (x >> 15)
    x = x * jnp.uint32(2246822519)
    return x ^ (x >> 13)


def _normal(shape, salt):
    u = sum(
        (_hash(shape, salt * 7 + j) >> 8).astype(jnp.float32) / 2.0**23 - 1.0
        for j in range(4)
    )
    return u * (3.0 / 4.0) ** 0.5


def _rms(x, gain=1.0):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-5) * gain


def _cfgs(opts, *, n_seqs, window):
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
        num_seqs=n_seqs,
        num_page_indices=n_seqs * PPS,
        total_q_tokens=T_BUF,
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
    kv = jnp.concatenate([k, v], axis=-1).reshape(t, 2 * KVH, HD)
    return kv.reshape(t, 2 * KVH, HD // PACK, PACK).transpose(1, 2, 3, 0)


class RpaAblate(JaxKernelBenchCase):
    SHAPE = AblShape
    GRID = {
        "arm": [0, 1, 2],
        "layer": [0, 1],
        "case": [0, 1, 2, 3],
        "context": [0, 8192],
    }
    CARRY = True

    def mesh(self, devices):
        return jax.sharding.Mesh(
            np.asarray(sorted(devices, key=lambda d: d.id)[:TP]), ("model",)
        )

    def inputs(self, mesh, b):
        n = len(CASES[b.case])
        sh = NamedSharding(mesh, P("model"))
        ring = PPS if b.layer == 0 else SWA_PAGES

        def s(shape, dt):
            return jax.ShapeDtypeStruct((TP * shape[0], *shape[1:]), dt, sharding=sh)

        return {
            "q": s((KVH, T_BUF, G // 2, 2, 128), jnp.bfloat16),
            "kall": s((PPS * PAGE, KVH, HD), FP8),
            "vall": s((PPS * PAGE, KVH, HD), FP8),
            "kv": s((1 + n * ring, 2 * KVH, HD // PACK, PACK, PAGE), FP8),
            "kv_lens": s((n,), jnp.int32),
            "pt": s((n * PPS,), jnp.int32),
            "cu_q": s((n + 1,), jnp.int32),
        }

    def init_inputs(self, mesh, b, runtime):
        lens = CASES[b.case]
        n = len(lens)
        specs = self.inputs(mesh, b)
        swa = b.layer == 1

        def make(context):
            q = _rms(_normal((T_BUF, QH, HD), 1), Q_GAIN).astype(jnp.bfloat16)
            q = jnp.pad(
                q.reshape(T_BUF, KVH, G // 2, 2, HD), ((0, 0),) * 4 + ((0, 128 - HD),)
            )
            q = jnp.tile(q.swapaxes(0, 1), (TP, 1, 1, 1, 1))
            nk = PPS * PAGE
            kall = _rms(_normal((nk, KVH, HD), 2)).astype(FP8)
            vall = (_normal((nk, KVH, HD), 3) * 0.5).astype(FP8)
            kvt = jnp.concatenate([kall, vall], axis=-1).reshape(
                PPS, PAGE, 2 * KVH, HD // PACK, PACK
            )
            kvt = kvt.transpose(0, 2, 3, 4, 1)
            live = (jnp.arange(PPS) * PAGE < context)[:, None, None, None, None]
            kvt = jnp.where(
                live, kvt, jnp.zeros_like(kvt)
            )  # every sequence: the same keys
            p = jnp.arange(PPS, dtype=jnp.int32)
            if (
                swa
            ):  # ring slot r of a sequence: its last cached page i with i % 41 == r
                last = (context + PAGE - 1) // PAGE - 1
                r = jnp.arange(SWA_PAGES)
                i = last - jnp.mod(last - r, SWA_PAGES)
                seq = jnp.where(
                    (i >= 0)[:, None, None, None, None], kvt[jnp.maximum(i, 0)], 0
                )
                seq = seq.astype(FP8)
                ring, local = SWA_PAGES, p % SWA_PAGES
            else:
                seq, ring, local = kvt, PPS, p
            pool = jnp.concatenate([jnp.zeros((1, *kvt.shape[1:]), FP8)] + [seq] * n)
            pt = jnp.concatenate([1 + s * ring + local for s in range(n)])
            rep = lambda x: jnp.tile(x, (TP,) + (1,) * (x.ndim - 1))
            return {
                "q": q,
                "kall": rep(kall),
                "vall": rep(vall),
                "kv": rep(pool),
                "kv_lens": rep(context + jnp.asarray(lens, jnp.int32)),
                "pt": rep(pt),
                "cu_q": rep(
                    jnp.asarray(np.concatenate([[0], np.cumsum(lens)]), jnp.int32)
                ),
            }

        return jax.jit(make, out_shardings={k: s.sharding for k, s in specs.items()})(
            runtime["context"]
        )

    def step(self, weights, inputs, b):
        from sglang_tpu.attention.pallas.batched_rpa import kernel, schedule

        lens = CASES[b.case]
        n = len(lens)
        window = WINDOW if b.layer == 1 else None
        cfgs = _cfgs(ARMS[b.arm], n_seqs=n, window=window)

        def body(q, kall, vall, kv, kv_lens, pt, cu_q):
            ctx = kv_lens[0] - lens[0]
            parts = [
                jax.lax.dynamic_slice_in_dim(x, ctx, L, 0)
                for L in lens
                for x in (kall,)
            ]
            vparts = [jax.lax.dynamic_slice_in_dim(vall, ctx, L, 0) for L in lens]
            pad = T_BUF - sum(lens)
            k = jnp.pad(jnp.concatenate(parts), ((0, pad), (0, 0), (0, 0)))
            v = jnp.pad(jnp.concatenate(vparts), ((0, pad), (0, 0), (0, 0)))
            dist = jnp.full((3,), n, jnp.int32)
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
                o = o[:1]  # slot 1 is left unwritten: keep it out of the checked output
            return o, kv

        names = ["q", "kall", "vall", "kv", "kv_lens", "pt", "cu_q"]
        f = jax.shard_map(
            body,
            in_specs=(P("model"),) * 7,
            out_specs=(P("model"), P("model")),
            check_vma=False,
        )
        o, kv = f(*[inputs[k] for k in names])
        return o, {**inputs, "kv": kv}
