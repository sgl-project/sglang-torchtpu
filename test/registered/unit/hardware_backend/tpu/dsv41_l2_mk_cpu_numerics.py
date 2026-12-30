# SPDX-License-Identifier: Apache-2.0
"""Test support for test_dsv41_l2_verify_mk.py: one verify of a Layout-2 segment
through the integration's custom op on 8 interpreted CPU devices.

``python dsv41_l2_mk_cpu_numerics.py '<json>'`` with
``{"segment": [21, 22, 23], "rows": 12, "pad_requests": 0,
   "runs": [[name, kernel, entry, tables], ...]}`` (kernel "stub" or
"l2_mk_segment", entry "residual" or "pending_y", tables null or "reversed";
an optional fifth item: that run's own knobs string;
optional "knobs": the kernel's SGLANG_TPU_DSV41_L2_VERIFY_MK_KNOBS string,
"ref": the run the others are compared with (default "stub"),
"captured": the DSpark capture layers, whose loop reads come back as cap<layer>,
"index": "split" with the segment led by its index layer (entry "attention": its
q, its qb on each rank in XLA, and kv go in as the hook's _index_entry hands
them over) and "exit": the next layer, whose K-9 the call runs; the outputs are
then the state handed to it, y its input, exit_q_lora / exit_kv its stash;
"local_experts": experts per device per layer (default 2); "route": "skew"
pins 4 experts of EP rank 0, 1 of ranks 2 and 3, none of rank 1 per layer (the
replica plan then moves 2 of rank 0's to rank 1), "skew_last" on the last layer
only; "replica_runs": the runs with SGLANG_TPU_DSV41_L2_MK_REPLICAS's plan and
operands (per rank R = 4 flexible experts per layer, local slots 0..3 rotated
by layer and rank, built by l2_verify_mk.build_replicas over the 8 ranks'
tables; needs local_experts 4); "replica_shift": their source rank r + shift
instead of the ring's (a negative control))
prints ``RESULTS{json}``: per run vs the first, each output's rel L2 / max abs /
elements outside the Perf Lab pack's elementwise 5e-2, plus every run's rank
spread and whether pool rows other than the written ones changed.

Each run is serving's path from ``l2_verify_mk.forward_layer`` on the segment's
first layer to the closing ``run_moe_post``: the entry state as
``qa_chain_op.try_boundary_qa`` leaves it (the preceding index layer's boundary
= ``_boundary_qa_rope``, K-9 + qa epilogue with kv RoPE, stashed), the load-time
buffers (``build_buffers`` per rank: slab, stacked expert tables), the op with
its real operand order and pool copy-back, ``l2_mk_program.build_program``'s
shard_map program (prepare_step, kernel or stub, local writer). Every operand
is the 8 ranks' local tensors stacked on dim 0, which is what P("model")
assembles in serving. Weights are random in serving forms ([384, 5120] router,
[N, 1] scales, bf16 norms); routing is pinned through the router bias (6
experts per layer, every row) so both sides route alike.

What the CPU cannot run is replaced the way the rung-2 checks do it
(benchmark/tpu/dsv41_megakernel/rung2/check_cpu.py): production csa2 (low-level
MXU ops, no interpret rule) by its arithmetic in XLA (vs the dense f64 reference:
rel L2 2.3e-3); the HBM ref bitcasts by u32 views handed over (``pltpu.bitcast``
of the streamed weights for the kernel; u32 expert slabs for both, and the
expert loop's one bitcast line removed); 2 experts per device per layer instead
of 96 (host memory). Not covered: Mosaic compilation, TPU fp8 rounding (F-0135),
timing.
"""

import functools
import gc
import importlib.util
import inspect
import json
import os
import sys
import time
import types
from types import SimpleNamespace
from unittest import mock

os.environ["JAX_PLATFORMS"] = "cpu"
flags = [
    f
    for f in os.environ.get("XLA_FLAGS", "").split()
    if not f.startswith(
        ("--xla_force_host_platform_device_count", "--xla_allow_excess_precision")
    )
]
# F-0137: CPU interpret fp8 needs excess precision off.
os.environ["XLA_FLAGS"] = " ".join(
    flags
    + ["--xla_force_host_platform_device_count=8", "--xla_allow_excess_precision=false"]
)
# The c4 recipe's flags the wrapped production kernels read at trace time.
for key in (
    "SGLANG_TPU_PALLAS_FORI_NO_REMAINDER",
    "SGLANG_TPU_DSV41_MHC_SIX_ROWS",
    "SGLANG_TPU_DSV41_DECODE_VMEM_SEAM",
    "SGLANG_TPU_DSV41_TWOSHOT_RANK_INPUT",
    "SGLANG_TPU_DSV41_MHC_RESIDUAL_ALIAS",
    "SGLANG_TPU_DSV41_MHC_QA_EPILOGUE",
    "SGLANG_TPU_DSV41_QA_KV_ROPE",
    "SGLANG_TPU_DSV41_SHIFTED_MHC_MIN_ROWS",
    "SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE",
    "SGLANG_TPU_DSV41_ATTN_SINK_ROW",
    "SGLANG_TPU_DSV4_ROPE_VMEM_SIZED",
    "SGLANG_TPU_DSV41_ROUTER_TOPK_384",
    "SGLANG_TPU_DSV41_ROUTER_TOPK_CHOICE",
    "SGLANG_TPU_DSV41_TP8_WO_A_FP8",
    "SGLANG_TPU_DSV41_LOCAL_EXPERT_MOE",
    "SGLANG_TPU_DSV41_LOCAL_EXPERT_LIVE_ROWS",
):
    os.environ[key] = "1"
os.environ["SGLANG_TPU_DSV41_LOCAL_EXPERT_LOOP_MAX_ROWS"] = "64"

import jax
import jax.numpy as jnp
import ml_dtypes
import msgspec
import numpy as np
import torch
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

for name in (
    "sglang_tpu.moe",
    "sglang_tpu.moe.pallas",
    "sglang_tpu.moe.pallas.fused_moe_v2",
):
    pkg = types.ModuleType(name)
    pkg.__path__ = list(importlib.util.find_spec(name).submodule_search_locations)
    sys.modules[name] = pkg
from sglang_tpu import pallas_export as pe

pe.get_pallas_tpu_device_kind = lambda: "TPU7x"
from sglang_tpu.env_override import apply_pallas_fori_no_remainder

apply_pallas_fori_no_remainder()
from sglang.kernels.ops.layernorm.mhc import mhc_stream_mean
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang_tpu.models.deepseek_v41 import l2_mk_program as prog
from sglang_tpu.models.deepseek_v41 import l2_verify_mk as l2
from sglang_tpu.models.deepseek_v41 import local_expert_loop as lel
from sglang_tpu.models.deepseek_v41 import qa_chain_op
from sglang_tpu.models.deepseek_v41.kernels import l2_mk_segment as mk
from sglang_tpu.models.deepseek_v41.kernels import l2_mk_unfused as stub

try:
    from sglang.test.ci.ci_register import register_cpu_ci
except ImportError:  # minimal env without SGLang's runtime dependencies

    def register_cpu_ci(*_args, **_kwargs):
        return None


# Every .py under test/registered/ must carry a registration; the test that runs
# this script (test_dsv41_l2_verify_mk.py) registers the real row.
register_cpu_ci(est_time=0, suite="base-a-test-cpu", disabled="helper module, no tests")

ARGS = json.loads(sys.argv[1]) if __name__ == "__main__" else {"segment": [21, 22, 23]}
W, HID, CTX, RATIO = 8, 5120, 700, 1
E_LOCAL = int(ARGS.get("local_experts", 2))
REP_R = 4  # flexible experts per EP rank in the replica runs
SEGMENT = tuple(ARGS["segment"])
EXIT = ARGS.get("exit")
INDEX = (2, 8, 14, 20, 24, 28, 32, 36)
BF, FP8, FP4 = ml_dtypes.bfloat16, ml_dtypes.float8_e4m3fn, ml_dtypes.float4_e2m1fn
MESH = Mesh(np.array(jax.devices()[:W]), ("model",))
INTERP = pltpu.InterpretParams()


# ---------------------------------------------------------------- test doubles for what CPU cannot run
def csa2_model(
    q, words, scales, swa, starts, positions, sink, inv_rope, meta, counts, scale
):
    """csa2's arithmetic in XLA for 6-row requests (benchmark/tpu/dsv41_megakernel/rung2/check_cpu.py csa2_xla:
    checked against the dense f64 reference at rel L2 2.3e-3): production csa2's low-level MXU ops have no
    interpret rule."""
    f32, bf16 = jnp.float32, jnp.bfloat16
    t = q.shape[0]
    log2e = float(np.log2(np.e))
    hp = jax.lax.Precision.HIGHEST
    u = words.astype(jnp.uint32)
    planes = [((u >> (8 * g)) & 255).astype(jnp.uint8) for g in range(4)]
    dec = jax.lax.bitcast_convert_type(
        jnp.concatenate(planes, axis=-1), jnp.float8_e4m3fn
    ).astype(f32)
    rows = []
    for b in range(t // 6):
        pos0 = positions[6 * b]
        uniform = (starts[b] == 6 * b) & (starts[b + 1] == 6 * b + 6)
        left = jnp.maximum(jnp.maximum(pos0 - 127, 0), meta[b, 1])
        right = jnp.where(uniform, pos0 + 6, left)
        anchor = left // 64 * 64
        n_cols = meta.shape[1] - 2
        pages = []
        for p in range(4):
            col = jnp.clip((anchor + 64 * p - meta[b, 0]) // 64, 0, n_cols - 1)
            pages.append(swa[jnp.clip(meta[b, 2 + col], 0, swa.shape[0] - 1)])
        win = jnp.concatenate(pages, axis=0)
        kpos = anchor + jnp.arange(256)
        win = jnp.where(((kpos >= left) & (kpos < right))[:, None], win, 0).astype(f32)
        for i in range(6):
            r = 6 * b + i
            qi = q[r].astype(f32)
            pos_i = pos0 + i
            lo, hi = jnp.maximum(left, pos_i - 127), jnp.minimum(right, pos_i + 1)
            s_swa = jnp.dot(qi, win.T, precision=hp)
            s_swa = jnp.where(
                ((kpos >= lo) & (kpos < hi))[None, :], s_swa * (scale * log2e), -jnp.inf
            )
            s_m = jnp.dot(qi, dec[r].T, precision=hp)
            s_m = jnp.where(
                (jnp.arange(512) < counts[r])[None, :],
                s_m * (scales[r][None, :] * scale * log2e),
                -jnp.inf,
            )
            logits = jnp.concatenate([s_m, s_swa], axis=1)
            sk = sink.reshape(-1)[:, None].astype(f32) * log2e
            mx = jnp.maximum(sk, jnp.max(logits, axis=1, keepdims=True))
            e = jnp.exp2(logits - mx)
            den = jnp.exp2(sk - mx) + jnp.sum(e, axis=1, keepdims=True)
            p_m = (e[:, :512] * scales[r][None, :]).astype(bf16).astype(f32)
            p_s = e[:, 512:].astype(bf16).astype(f32)
            o = (
                jnp.dot(p_m, dec[r], precision=hp) + jnp.dot(p_s, win, precision=hp)
            ) * (1.0 / den)
            tail = o[:, 384:]
            rot = (
                tail * inv_rope[r, 0][None, :]
                + tail[:, jnp.arange(128) ^ 1] * inv_rope[r, 1][None, :]
            )
            o = jnp.concatenate([o[:, :384], rot], axis=1)
            rows.append(jnp.where(uniform & (r < starts[-1]), o, 0.0).astype(bf16))
    return jnp.stack(rows)


def stub_attention(
    q, w, *, ratio, main, positions, inv_rope, starts, swa_meta, sm_scale, swa
):
    words, scales, counts = main
    return csa2_model(
        q,
        words,
        scales,
        swa,
        starts,
        positions,
        w["sink"],
        inv_rope,
        swa_meta,
        counts,
        sm_scale,
    )


stub._attention = stub_attention
# The expert loop with its HBM ref bitcast removed (tables arrive as uint32; interpret mode cannot bitcast a
# ref inside a DMA). Everything else is the production source.
_src = inspect.getsource(lel)
_line = "w1u, w2u = w1_hbm.bitcast(jnp.uint32), w2_hbm.bitcast(jnp.uint32)"
assert _src.count(_line) == 1, "local_expert_loop changed: update the test"
_u32loop = types.ModuleType("local_expert_loop_u32")
exec(
    compile(
        _src.replace(_line, "w1u, w2u = w1_hbm, w2_hbm"), lel.__file__ + ":u32", "exec"
    ),
    _u32loop.__dict__,
)
lel.build_expert_loop = _u32loop.build_expert_loop


def kernel_u32(*args, **kwargs):
    """The segment kernel with its streamed weights handed over as u32 views (pltpu.bitcast), as the rung-2 CPU
    checks do: interpret mode cannot take the kernel's HBM ref bitcasts."""

    def u32(w):
        return {
            n: (pltpu.bitcast(v, jnp.uint32) if n in prog.BIG_WEIGHTS else v)
            for n, v in w.items()
        }

    layers = [u32(w) for w in args[13]]
    if kwargs.get("exit_layer") is not None:
        kwargs["exit_layer"] = u32(kwargs["exit_layer"])
    return mk.segment_call(*args[:13], layers, *args[14:], **kwargs)


_resolve = prog.resolve_kernel
prog.resolve_kernel = lambda kind: (
    (kernel_u32, False) if kind == "l2_mk_segment" else _resolve(kind)
)


# ---------------------------------------------------------------- torch <-> jax on the 8-device mesh
def to_jax(name, t):
    if t.dtype == torch.bfloat16:
        a = t.view(torch.int16).numpy().view(BF)
    elif t.dtype == torch.float8_e4m3fn:
        a = t.view(torch.uint8).numpy().view(FP8)
    else:
        a = t.numpy()
        if name in ("w1", "w2", "rw1", "rw2"):  # u32 expert slabs (held as int32 by torch)
            a = a.view(np.uint32)
    return jax.device_put(a, NamedSharding(MESH, P("model")))


def to_torch(x):
    a = np.asarray(x)
    if a.dtype == BF:
        return torch.from_numpy(a.view(np.int16).copy()).view(torch.bfloat16)
    return torch.from_numpy(a.copy())


def cpu_program(static):
    """l2._program on CPU: the same jitted shard_map program over 8 interpreted devices, each torch operand
    the 8 ranks' local tensors concatenated (what P("model") assembles in serving)."""
    jit_fn, _, _, _ = prog.build_program(static, MESH)
    names = prog.operand_names(
        len(static.layers),
        static.enter,
        static.exit_layer is not None,
        static.exit_engram is not None,
        static.replicas,
    )

    def run(*tensors):
        xs = [to_jax(n, t) for n, t in zip(names, tensors, strict=True)]
        with pltpu.force_tpu_interpret_mode(INTERP):
            outs = jax.block_until_ready(jit_fn(*xs))
        return [to_torch(o) for o in outs]

    return run


# ---------------------------------------------------------------- inputs (the Perf Lab pack's generators)
def normal(rng, shape, std, dtype):
    return (rng.standard_normal(shape, dtype=np.float32) * std).astype(dtype)


def pack_mix(fn):
    def trunc(v):
        return (v.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)

    high = trunc(fn)
    middle = trunc((fn - high).astype(np.float32))
    low = (fn - high - middle).astype(np.float32)
    parts = np.concatenate([high, middle, low]).astype(BF)
    out = np.zeros((fn.shape[1], 128), BF)
    out[:, : parts.shape[0]] = parts.T
    return out


def u32(a):
    return np.asarray(jax.jit(lambda v: pltpu.bitcast(v, jnp.uint32))(jnp.asarray(a)))


def expert_scales(rng, experts, rows_per, live_rows, cols, std):
    out = np.zeros((experts * rows_per, cols), np.float32)
    out.reshape(experts, rows_per, cols)[:, :live_rows] = (
        np.abs(rng.standard_normal((1, live_rows, cols), dtype=np.float32)) * 0.25 * std
        + std
    )
    return out


def pinned(index):
    """Six experts per layer (global ids, local id < E_LOCAL on each EP rank), boosted through the router bias so
    every row picks exactly these whatever the rounding (order fixed: steps of 100). Route "skew": EP rank 0's
    locals 0..3 (rotated by layer), rank 2's and rank 3's local 0, none on rank 1; "skew_last": that on the
    segment's last layer only."""
    route = ARGS.get("route")
    if route == "skew" or (route == "skew_last" and index == SEGMENT[-1]):
        assert E_LOCAL >= 4, "route skew needs local_experts >= 4"
        ids = [(index + k) % 4 for k in range(4)] + [2 * 96, 3 * 96]
    else:
        loc = [index % 2, 0, 1, (index + 1) % 2, (index + 1) % 2, 0]
        ep = [0, 1, 2, 3, 0, 2]
        ids = [e * 96 + l for e, l in zip(ep, loc)]
    assert len(set(ids)) == 6
    return ids


def hot_set():
    """The replica runs' l2_mk_replicas.HotSet: per layer and EP rank, local slots 0..3 rotated by layer + rank (k
    order differs from the slot order, and from layer to layer)."""
    from sglang_tpu.models.deepseek_v41 import l2_mk_replicas

    flex = {
        i: tuple(tuple((i + h + k) % REP_R for k in range(REP_R)) for h in range(4))
        for i in SEGMENT
    }
    return l2_mk_replicas.HotSet(REP_R, flex, "harness", "")


def build_replicas(models):
    """Every rank's replica operands through l2_verify_mk.build_replicas, its gather answering with the asked
    rank's own rows (the ranks run one after the other here; serving's all-gather has them all at once).
    "replica_shift" (negative control): the source rank is r + shift instead of l2_mk_replicas.source_rank."""
    from sglang_tpu.models.deepseek_v41 import l2_mk_replicas as rep

    assert E_LOCAL >= REP_R, "replica runs need local_experts >= 4"
    hot = hot_set()
    own = {}
    for r, m in enumerate(models):
        first = m.layers[SEGMENT[0]].mlp.experts
        tables = [getattr(first, n) for n in rep._tables()]
        own[r] = [rep.words(parts) for parts in rep.own_rows(tables, [hot.flex[i][r // 2] for i in SEGMENT])]
    shift = ARGS.get("replica_shift")
    source = rep.source_rank if shift is None else (lambda me: (me + shift) % W)
    for r, m in enumerate(models):
        fed = {s: iter(own[s]) for s in range(W)}
        mine = iter(own[r])

        def gather(words, src, fed=fed, mine=mine):
            assert torch.equal(words, next(mine)), "a rank entered the gather with other rows than its own"
            return next(fed[src])

        with mock.patch.object(rep, "source_rank", side_effect=source):
            calls, _ = l2.build_replicas(m, hot, r, gather, lambda host: host)
        assert calls == 1, calls
    return hot


@functools.cache
def replicated_arrays(index):
    """The layer's tensors every rank holds the same copy of (generated once, shared by the ranks)."""
    rep = np.random.default_rng(1000 + index)
    hc = lambda: dict(
        mix=pack_mix(normal(rep, (24, 20480), 1.0 / np.sqrt(20480), np.float32)),  # noqa: E731
        scale=np.full((3,), 0.5, np.float32),
        base=normal(rep, (24,), 0.5, np.float32),
        norm=(1.0 + normal(rep, (HID,), 0.1, np.float32)).astype(BF),
    )
    attn, ffn = hc(), hc()
    chan = lambda n, k, col=True: np.full(
        (n, 1) if col else (n,), 1.0 / np.sqrt(k), np.float32
    )  # noqa: E731
    bias = normal(rep, (384,), 0.01, np.float32)
    bias[pinned(index)] += 1000.0 - 100.0 * np.arange(6, dtype=np.float32)
    a = dict(
        attn_mix=attn["mix"],
        attn_scale=attn["scale"],
        attn_base=attn["base"],
        attn_norm=attn["norm"],
        qa_w=normal(rep, (HID, 1792), 1.0, FP8),
        qa_s=chan(1792, HID),
        q_norm=(1.0 + normal(rep, (1280,), 0.1, np.float32)).astype(BF),
        kv_norm=(1.0 + normal(rep, (512,), 0.1, np.float32)).astype(BF),
        ffn_mix=ffn["mix"],
        ffn_scale=ffn["scale"],
        ffn_base=ffn["base"],
        ffn_norm=ffn["norm"],
        gate_w=normal(rep, (384, HID), 1.0 / np.sqrt(HID), BF),
        gate_bias=bias,
        wo_b_s=chan(HID, 8192),
        sh_s2=chan(HID, 2304),
    )
    return a


@functools.cache
def shard_arrays(index, half):
    """The large rank-sharded tensors (wq_b / wo_a / wo_b / shared expert / expert tables): one set per layer and
    chip-half (ranks 2c + half), shared by the 4 chips to keep host memory down; the per-rank sink and channel
    scales below still differ on every rank."""
    own = np.random.default_rng(2000 + 10 * index + half)
    return dict(
        wq_b=normal(own, (1280, 4096), 1.0, FP8),
        wo_a=normal(own, (4096, 1024), 1.0, FP8),
        wo_b=normal(own, (1024, HID), 1.0, FP8),
        sh_w13=normal(own, (HID, 576), 1.0, FP8),
        sh_w2=normal(own, (288, HID), 1.0, FP8),
        w1=u32(
            own.integers(0, 16, size=(E_LOCAL, HID, 3072), dtype=np.uint8).view(FP4)
        ).view(np.int32),
        w2=u32(
            own.integers(0, 16, size=(E_LOCAL, 1536, HID), dtype=np.uint8).view(FP4)
        ).view(np.int32),
        s1=expert_scales(own, E_LOCAL, 16, 10, 3072, 1.0 / (2.9 * np.sqrt(HID))),
        s2=expert_scales(own, E_LOCAL, 8, 3, HID, 1.0 / (2.9 * np.sqrt(1152))),
    )


def layer_arrays(index, rank):
    """One layer's local tensors on `rank` in serving forms."""
    own = np.random.default_rng(3000 + 10 * index + rank)
    chan = lambda n, k, col=True: (
        np.full((n, 1) if col else (n,), 1.0 / np.sqrt(k), np.float32)  # noqa: E731
        * (1.0 + 0.1 * own.random((n, 1) if col else (n,))).astype(np.float32)
    )
    a = dict(replicated_arrays(index))
    a.update(shard_arrays(index, rank % 2))
    a.update(
        wq_b_s=chan(4096, 1280),
        sink=normal(own, (1, 8), 0.5, np.float32),
        wo_a_s=chan(1024, 4096, col=False),
        sh_s13=chan(576, HID),
    )
    return a


def tt(a):
    """numpy (ml_dtypes) -> torch, sharing memory."""
    if a.dtype == BF:
        return torch.from_numpy(a.view(np.int16)).view(torch.bfloat16)
    if a.dtype == FP8:
        return torch.from_numpy(a.view(np.uint8)).view(torch.float8_e4m3fn)
    return torch.from_numpy(a)


def fake_layer(index, rank):
    """A serving decoder layer as l2_verify_mk reads it, with real local tensors."""
    from sglang_tpu.models.deepseek_v41 import local_expert_moe, tp8_wo_a
    from sglang_tpu.models.deepseek_v41.attention_tp import SINK_ROW
    from sglang_tpu.models.deepseek_v41.ops.mhc import _PACKED

    a = {k: tt(v) for k, v in layer_arrays(index, rank).items()}
    norm = lambda w, mix=None: SimpleNamespace(
        weight=w, variance_epsilon=1e-6, **({_PACKED: mix} if mix is not None else {})
    )  # noqa: E731
    lin = lambda w, s: SimpleNamespace(weight=w, weight_scale=s)  # noqa: E731
    mqa = SimpleNamespace(scaling=512**-0.5)
    setattr(mqa, SINK_ROW, a["sink"])
    attn = SimpleNamespace(
        compress_ratio=RATIO,
        compressor=None,
        indexer=None,
        use_mega_attention=False,
        fuse_wqa_wkv=True,
        eps=1e-6,
        wqkv_a=lin(a["qa_w"], a["qa_s"]),
        q_norm=norm(a["q_norm"]),
        kv_norm=norm(a["kv_norm"]),
        wq_b=lin(a["wq_b"], a["wq_b_s"]),
        attn_mqa=mqa,
        dsv41_tp8_wa=a["wo_a"],
        dsv41_tp8_sa=a["wo_a_s"],
        wo_b=lin(a["wo_b"], a["wo_b_s"]),
    )
    setattr(attn, tp8_wo_a._ATTR, True)
    experts = SimpleNamespace(
        _local_expert_w1=a["w1"],
        _local_expert_w2=a["w2"],
        _local_expert_w1_scale=a["s1"],
        _local_expert_w2_scale=a["s2"],
    )
    setattr(experts, local_expert_moe.READY_ATTR, True)
    setattr(experts, local_expert_moe._KEY_ATTR, (E_LOCAL, 1152))
    setattr(experts, local_expert_moe.STACK_BASE, None)
    mlp = SimpleNamespace(
        gate=SimpleNamespace(
            weight=a["gate_w"], e_score_correction_bias=a["gate_bias"]
        ),
        shared_experts=SimpleNamespace(
            gate_up_proj=lin(a["sh_w13"], a["sh_s13"]),
            down_proj=lin(a["sh_w2"], a["sh_s2"]),
        ),
        experts=experts,
        routed_scaling_factor=1.5,
        tp_size=W,
    )
    return SimpleNamespace(
        layer_id=index,
        engram=None,
        self_attn=attn,
        mlp=mlp,
        ffn_hc=f"ffn_hc{index}",
        next_boundary=f"boundary{index + 1}",
        _init_boundaries=lambda: None,
        hc_cfg=mhc.HcConfig(
            mult=4,
            sinkhorn_iters=20,
            eps=1e-6,
            rms_eps=1e-6,
            hidden=HID,
            pre_from_prev=True,
            cp_prefill=False,
        ),
        input_layernorm=norm(a["attn_norm"], a["attn_mix"]),
        post_attention_layernorm=norm(a["ffn_norm"], a["ffn_mix"]),
        hc_attn_scale=a["attn_scale"],
        hc_attn_base=a["attn_base"],
        hc_ffn_scale=a["ffn_scale"],
        hc_ffn_base=a["ffn_base"],
    )


def step_arrays(t, pad_requests):
    rng = np.random.default_rng(t)
    b = t // 6
    starts = (np.minimum(np.arange(b + 1), b - pad_requests) * 6).astype(np.int32)
    first = CTX + 37 * np.arange(b)
    positions = (first[:, None] + np.arange(6)[None, :]).reshape(-1).astype(np.int32)
    max_pos = CTX + 64 * b + 1024
    inv = 10000.0 ** (-np.arange(0, 64, 2, dtype=np.float64) / 64)
    ang = np.arange(max_pos, dtype=np.float64)[:, None] * inv[None, :]
    plain = np.concatenate([np.cos(ang), np.sin(ang)], axis=1).astype(np.float32)
    rows = plain[positions]
    cos = np.concatenate(
        [np.ones((t, 64), np.float32), np.repeat(rows[:, :32], 2, axis=1)], axis=1
    )
    sin = (
        np.repeat(rows[:, 32:], 2, axis=1)
        * np.where(np.arange(64) % 2 == 0, 1.0, -1.0)[None, :]
    )
    sin = np.concatenate(
        [np.zeros((t, 64), np.float32), sin.astype(np.float32)], axis=1
    )
    cols = (t + 128 + 63) // 64 + 1
    meta = np.zeros((b, 2 + cols), np.int32)
    for q in range(b):
        p0, count = (
            int(positions[starts[q]]) if starts[q] < t else 0,
            int(starts[q + 1] - starts[q]),
        )
        left, right = max(p0 - 127, 0), p0 + count
        meta[q, 0] = left // 64 * 64
        for j in range(cols):
            if (left // 64 + j) * 64 < right:
                meta[q, 2 + j] = 1 + q * cols + j
    records = np.full((t,), -1, np.int32)
    for r in range(int(starts[-1])):
        q, p = r // 6, int(positions[r])
        records[r] = meta[q, 2 + (p - meta[q, 0]) // 64] * 64 + p % 64
    words = rng.integers(0, 256, size=(t, 512, 512), dtype=np.uint8) & np.uint8(0xF7)
    comb = rng.random((t, 4, 4)).astype(np.float32) + 0.1
    return dict(
        positions=positions,
        rope_table=plain.reshape(-1, 128),
        inv_rope=np.stack([cos, sin], axis=1).astype(np.float32),
        starts=starts,
        swa_meta=meta,
        main_words=words.view(np.int32),
        main_scales=np.abs(normal(rng, (t, 512), 0.01, np.float32)) + 0.01,
        main_counts=np.minimum((positions + 1) // RATIO, 512).astype(np.int32),
        swa_records=records,
        n_live=np.array([starts[-1]], np.int32),
        pages=1 + b * cols,
        # The index layer's MoE output and gates entering the boundary (the state before the segment's K-9).
        y=normal(rng, (t, HID), 0.5, BF),
        residual=normal(rng, (t, 4 * HID), 1.0, BF),
        post=(2 / (1 + np.exp(-rng.standard_normal((t, 4))))).astype(np.float32),
        comb=comb / comb.sum(axis=2, keepdims=True),
        pre=(1 / (1 + np.exp(-rng.standard_normal((t, 4)))) + 1e-6).astype(np.float32),
        swa=[
            normal(np.random.default_rng(3000 + i), (1 + b * cols, 64, 512), 1.5, BF)
            for i in SEGMENT
        ],
    )


def boundary(s, layer0):
    """The preceding index layer's exit boundary into the segment's first layer, as c4 serves it
    (qa_chain_op.try_boundary_qa: _boundary_qa_rope = K-9 seam + qa epilogue with kv RoPE), on one device."""
    a = layer_arrays(SEGMENT[0], 0)
    fn = functools.partial(
        qa_chain_op._boundary_qa_rope,
        rms_eps=1e-6,
        hc_eps=1e-6,
        sinkhorn_iters=20,
        norm_eps=1e-6,
        q_rank=1280,
        qa_eps=1e-6,
    )
    args = [
        s["y"],
        s["residual"],
        s["post"],
        s["comb"],
        a["attn_mix"],
        a["attn_scale"],
        a["attn_base"],
        s["pre"],
        a["attn_norm"],
        a["qa_w"],
        a["qa_s"],
        a["q_norm"],
        a["kv_norm"],
        s["positions"],
        s["rope_table"],
    ]
    with pe.tpu_info_for_cpu_export(), pltpu.force_tpu_interpret_mode(INTERP):
        outs = jax.block_until_ready(jax.jit(fn)(*[jnp.asarray(x) for x in args]))
    return [np.asarray(o) for o in outs]


def rep(a):
    """A replicated local tensor as the op's global operand: the 8 ranks' copies stacked on dim 0."""
    return torch.cat([tt(np.ascontiguousarray(a))] * W)


def index_q(s, q_lora):
    """The leading index layer's q on every rank (its 8 heads: wq_b FP8 + RoPE, the stub's XLA qb), stacked."""
    from sglang_tpu.dsv4.rope import rope

    t = q_lora.shape[0]

    def qb(q_lora, wq_b, wq_b_s, positions, table):
        q = stub._fp8_linear(q_lora, wq_b, wq_b_s).reshape(t, 8, 512)
        return rope(q, positions, table).reshape(t, 8 * 512)

    out = []
    for r in range(W):
        a = layer_arrays(SEGMENT[0], r)
        args = [q_lora, a["wq_b"], a["wq_b_s"], s["positions"], s["rope_table"]]
        with pe.tpu_info_for_cpu_export(), pltpu.force_tpu_interpret_mode(INTERP):
            out.append(np.asarray(jax.jit(qb)(*[jnp.asarray(x) for x in args])))
    return torch.cat([tt(np.ascontiguousarray(q)) for q in out])


def make_plan(kind, knobs=""):
    index = ARGS.get("index", "off")
    segments = prog.plain_segments(40, INDEX)
    if index != "off":
        segments = prog.index_segments(segments, INDEX)
    return l2.Plan(
        mode="segment",
        kernel=kind,
        writer="xla",
        segments=segments,
        allowed=frozenset({(SEGMENT[0], SEGMENT[-1])}),
        loop_max_rows=64,
        max_rows=48,
        topk=6,
        moe_tp=2,
        knobs=prog.parse_knobs(knobs),
        index=index,
        index_layers=INDEX,
        exits=(((SEGMENT[0], SEGMENT[-1]), EXIT),) if EXIT is not None else (),
    )


def run(kind, t, models, s, seam, entry="residual", tables=None, knobs=None, replicas=0):
    """One verify through l2_verify_mk.forward_layer over the segment's layers with `kind` as the kernel;
    ``replicas``: the plan's replica slots (build_replicas set the operands)."""
    updated, n_post, n_comb, normed, n_pre, q_lora, kv = seam
    plan = make_plan(kind, ARGS.get("knobs", "") if knobs is None else knobs)
    plan = msgspec.structs.replace(plan, replicas=replicas)
    for table in (l2._STATICS, l2._STAND_INS):
        table.clear()
    l2._PLAN[:] = [plan]
    l2._MODEL[:] = [lambda: models[0]]
    pages = {i: rep(p) for i, p in zip(SEGMENT, s["swa"])}
    shared = {
        n: rep(s[n])
        for n in (
            "positions",
            "rope_table",
            "inv_rope",
            "starts",
            "swa_meta",
            "main_words",
            "main_scales",
            "main_counts",
            "swa_records",
            "n_live",
        )
    }
    shared["rank"] = torch.arange(W, dtype=torch.int32)
    pool = SimpleNamespace(get_swa_pages=lambda i: pages[i])
    normed_t = rep(normed)
    stats = (rep(n_pre), rep(n_post.reshape(t, 4)), rep(n_comb))
    state = mhc.HcState(
        rep(updated).view(W * t, 4, HID), rep(s["pre"]), mhc.HcNormed(normed_t), stats
    )
    if entry == "residual":
        qa_chain_op.stash(normed_t, rep(q_lora), rep(kv), roped=True)
    q_all = index_q(s, q_lora) if entry == "attention" else None

    def index_entry(layer, state, positions, forward_batch):
        """l2._index_entry once the index layer's own path ran: its q / kv and the boundary's triplet."""
        residual = state.residual
        pre, post, comb = state.stats
        state.release()
        return residual, dict(post=post, comb=comb, pre=pre, q=q_all, kv=rep(kv))

    closed = {}

    def close(hc, y, residual, **kw):
        closed.update(
            y=y,
            residual=residual,
            pre=kw["precomputed"][0],
            post=kw["precomputed"][1],
            comb=kw["precomputed"][2],
        )
        return mhc.HcState(residual)

    def big(layer):
        return [
            torch.cat(ts)
            for ts in zip(*(orig_big(m.layers[layer.layer_id]) for m in models))
        ]

    def exits(layer):
        return [
            torch.cat(ts)
            for ts in zip(*(orig_exit(m.layers[layer.layer_id]) for m in models))
        ]

    def buffers(model, ids):
        per_rank = [orig_buffers(m, ids) for m in models]
        if tables is not None:  # negative control: a wrong integration's tables
            per_rank = [[b[0], *tables(b[1:])] for b in per_rank]
        return [torch.cat(ts) for ts in zip(*per_rank)]

    def replica_buffers(model, ids):
        return [torch.cat(ts) for ts in zip(*(orig_replicas(m, ids) for m in models))]

    fb = SimpleNamespace(forward_mode=SimpleNamespace(is_target_verify=lambda: True))
    captured = models[0].dspark_layers_to_capture or ()
    caps = {}
    with (
        mock.patch.object(l2, "_call_reason", return_value=None),
        mock.patch.object(l2, "_step_inputs", return_value=(shared, pool)),
        mock.patch.object(l2, "_program", side_effect=cpu_program),
        mock.patch.object(l2, "big_weights", side_effect=big),
        mock.patch.object(l2, "call_buffers", side_effect=buffers),
        mock.patch.object(l2, "replica_buffers", side_effect=replica_buffers),
        mock.patch.object(mhc, "run_moe_post", side_effect=close),
        mock.patch.object(l2, "_index_entry", side_effect=index_entry),
        mock.patch.object(l2, "exit_weights", side_effect=exits),
        mock.patch.object(l2, "_exit_structure_reason", return_value=None),
        mock.patch(
            "sglang.srt.model_executor.forward_context.get_attn_backend",
            return_value=SimpleNamespace(decoder_stop_layer=None),
        ),
    ):
        for i in SEGMENT:
            if i in captured:  # the model loop's DSpark read before layer i
                caps[f"cap{i}"] = mhc_stream_mean(state.residual)
            state = l2.forward_layer(
                lambda *a, **k: None,
                models[0].layers[i],
                positions=None,
                state=state,
                input_ids=None,
                forward_batch=fb,
                input_ids_global=None,
            )
    # With an exit: the state handed to the exit layer, as try_boundary_qa returns it.
    if EXIT is not None:
        stash = qa_chain_op.take_precomputed(state.input.rows, with_rope=True)
        assert stash is not None and stash[2], (
            "no (q_lora, kv RoPE'd) stashed for the exit layer"
        )
        closed.update(
            y=state.input.rows,
            residual=state.residual,
            pre=state.stats[0],
            post=state.stats[1],
            comb=state.stats[2],
            exit_q_lora=stash[0],
            exit_kv=stash[1],
        )
    assert not l2._STAND_INS and closed, "the segment did not close"
    out = {k: v.float().reshape(W, t, -1).numpy() for k, v in {**closed, **caps}.items()}
    rows = np.asarray(s["swa_records"])
    for i in (
        SEGMENT
    ):  # the written rows of each new pool (the rest is checked unchanged below)
        p = pages[i].float().reshape(W, -1, 512).numpy()
        valid = rows[rows >= 0]
        out[f"kv{i}"] = p[:, valid]
        untouched = np.ones(p.shape[1], bool)
        untouched[valid] = False
        out[f"pool{i}_rest_changed"] = float(
            np.abs(
                p[:, untouched]
                - rep(s["swa"][SEGMENT.index(i)])
                .float()
                .reshape(W, -1, 512)
                .numpy()[:, untouched]
            ).max()
        )
    return out


orig_big, orig_buffers, orig_exit = l2.big_weights, l2.call_buffers, l2.exit_weights
orig_replicas = l2.replica_buffers


def reversed_layers(tables):
    """A wrong integration for the negative control: the call's stacked expert
    tables with the layers in reverse order."""
    n = len(SEGMENT)
    return [x.reshape(n, -1, *x.shape[1:]).flip(0).reshape(x.shape) for x in tables]


def main():
    results = {}
    for t, pad in [(ARGS["rows"], ARGS.get("pad_requests", 0))]:
        t0 = time.time()
        models = []
        for r in range(W):
            layers = [SimpleNamespace(layer_id=i) for i in range(40)]
            for i in SEGMENT + ((EXIT,) if EXIT is not None else ()):
                layers[i] = fake_layer(i, r)
            models.append(
                SimpleNamespace(
                    layers=layers,
                    dspark_layers_to_capture=ARGS.get("captured"),
                    end_layer=40,
                )
            )
        plan = make_plan("stub")
        with (
            # the gates' dtype checks want fp4 tables
            mock.patch.object(l2, "_buffer_reason", return_value=None),
            # the stacked layers' unfused MoE op (needs the TPU mesh; not run here)
            mock.patch("sglang_tpu.models.deepseek_v41.local_expert_moe._get_op"),
        ):
            for m in models:
                built, _ = l2.build_buffers(m, plan)
                assert built == [SEGMENT], built
        replica_runs = set(ARGS.get("replica_runs", ()))
        hot = build_replicas(models) if replica_runs else None
        s = step_arrays(t, pad)
        seam = boundary(s, models[0].layers[SEGMENT[0]])
        case = {}
        timings = {}
        for name, kind, entry, tables, *knobs in ARGS["runs"]:
            t1 = time.time()
            reverse = reversed_layers if tables == "reversed" else None
            # Interpret mode keeps every run's device memory otherwise.
            pltpu.reset_tpu_interpret_mode_state()
            case[name] = run(
                kind, t, models, s, seam, entry=entry, tables=reverse,
                knobs=knobs[0] if knobs else None,
                replicas=hot.slots if name in replica_runs else 0,
            )  # fmt: skip
            timings[name] = round(time.time() - t1, 1)
            gc.collect()
        report = {"seconds": timings, "rank_spread": {}, "pool_rest_changed": {}}
        for name, out in case.items():
            report["rank_spread"][name] = max(
                float(np.abs(v - v[:1]).max())
                for k, v in out.items()
                if not k.endswith("_changed")
            )
            report["pool_rest_changed"][name] = max(
                v for k, v in out.items() if k.endswith("_changed")
            )
        ref_name = ARGS.get("ref", "stub")
        ref = case[ref_name]
        for name, out in case.items():
            if name == ref_name:
                continue
            report[name] = {}
            for k, r in ref.items():
                if k.endswith("_changed"):
                    continue
                r0, g0 = r[0], out[k][0]
                n_live = int(s["n_live"][0])
                if k in (
                    "y",
                    "residual",
                    "post",
                    "comb",
                    "pre",
                    "exit_q_lora",
                    "exit_kv",
                ) or k.startswith("cap"):  # the real rows (padding rows carry no request)
                    r0, g0 = r0[:n_live], g0[:n_live]
                d = np.abs(g0 - r0)
                report[name][k] = dict(
                    rel_l2=float(np.linalg.norm(d) / max(np.linalg.norm(r0), 1e-30)),
                    max_abs=float(d.max()),
                    outside_5e2=int((d > 5e-2 + 5e-2 * np.abs(r0)).sum()),
                )
        report["total_seconds"] = round(time.time() - t0, 1)
        results[f"r{t}" + (f"-pad{pad}" if pad else "")] = report
        print("CASE", t, pad, json.dumps(report), flush=True)
        del models, s, seam, case
        gc.collect()
    print("RESULTS" + json.dumps(results))


def engram_exit_main():
    """{"engram_exit": true, "segment": [8..13], "index": "split", "exit": 14, "rows", "knobs"}:
    SGLANG_TPU_DSV41_L2_VERIFY_MK_ENGRAM_EXIT vs the serving path on the same verify.
    "plain": layer 14 without Engram, so the call's exit hands over its folded residual h;
    "eg": layer 14 with Engram through the hook (the stashed hash ids, the module's lookup and
    a TP8 split wkv returning each rank's slice), the program's gather and the kernel's gate.
    The serving path's gate is engram_tp8_split's program on h with the same slices.
    Prints RESULTS{json}: eg vs that gate (real rows of rank 0) and the eg call's static."""
    from jax.sharding import Mesh as _Mesh

    from sglang_tpu.models.deepseek_v41 import engram_tp8_split as es

    t, m, eps = ARGS["rows"], 4, 1e-6
    models = []
    for r in range(W):
        layers = [SimpleNamespace(layer_id=i, engram=None) for i in range(40)]
        for i in SEGMENT + (EXIT,):
            layers[i] = fake_layer(i, r)
        models.append(
            SimpleNamespace(layers=layers, dspark_layers_to_capture=None, end_layer=40)
        )
    with (
        mock.patch.object(l2, "_buffer_reason", return_value=None),
        mock.patch("sglang_tpu.models.deepseek_v41.local_expert_moe._get_op"),
    ):
        for model in models:
            assert l2.build_buffers(model, make_plan("stub"))[0] == [SEGMENT]
    s = step_arrays(t, 0)
    seam = boundary(s, models[0].layers[SEGMENT[0]])
    rng = np.random.default_rng(11)
    kv = torch.from_numpy(
        np.concatenate(
            [
                rng.standard_normal((t, m * HID), dtype=np.float32),
                rng.standard_normal((t, HID), dtype=np.float32) * 0.05,
            ],
            axis=1,
        )
    ).bfloat16()
    slices = torch.cat(
        [
            torch.cat([kv[:, c] for c in es.split_columns(kv.shape[1], HID, r, W)], 1)
            for r in range(W)
        ]
    )  # the op's operand: rank r's slice at rows r * t
    weight = (
        torch.from_numpy(1 + 0.1 * rng.standard_normal((m, HID), dtype=np.float32))
        * torch.from_numpy(1 + 0.1 * rng.standard_normal((m, HID), dtype=np.float32))
    ).float()
    hash_ids = torch.arange(W * t * 2, dtype=torch.int32).reshape(W * t, 2)
    engram = SimpleNamespace(
        layer_hash_index=1, eps=eps, clamp_value=eps, image_token_id=None,
        q_weight=weight, k_weight=torch.ones(m, HID),
        embed_rows=lambda ids, fb, cp: torch.zeros(W * t, 2, 16, dtype=torch.bfloat16),
        wkv=lambda x: (slices, None),
    )  # fmt: skip
    orig_try = l2._try_segment

    def try_segment(plan, layer, state, forward_batch, positions):
        l2._HASH_IDS[:] = [(forward_batch, hash_ids)]  # the forward's hasher ran first
        return orig_try(plan, layer, state, forward_batch, positions)

    outs = {}
    for name in ("plain", "eg"):
        pltpu.reset_tpu_interpret_mode_state()
        models[0].layers[EXIT].engram = engram if name == "eg" else None
        with (
            mock.patch.object(l2, "_try_segment", side_effect=try_segment),
            # Operands stack the 8 ranks' rows (W * t): the kernel itself sees t.
            mock.patch.object(l2, "_engram_max_rows", return_value=W * t),
            mock.patch.object(
                l2, "_engram_gate_weight", side_effect=lambda e: torch.cat([weight] * W)
            ),
        ):
            outs[name] = run("l2_mk_segment", t, models, s, seam, entry="attention")
        gc.collect()
    statics = [[x.tag, list(x.exit_engram or ())] for x in l2._STATICS.values()]
    done = [[x.layer, x.skipped] for x in l2._ENGRAM_DONE]
    h = outs["plain"]["residual"].reshape(W * t, m, HID)
    gate = jax.jit(
        es.sharded_gate(_Mesh(np.array(jax.devices()[:W]), (es._AXIS,)), W, eps, eps)
    )
    ref = gate(
        jnp.asarray(h).astype(jnp.bfloat16),
        jnp.asarray(slices.float().numpy()).astype(jnp.bfloat16),
        jnp.asarray(np.concatenate([weight.numpy()] * W)),
        jnp.arange(W, dtype=jnp.int32),
    )
    ref = np.asarray(ref.astype(jnp.float32)).reshape(W, t, m, HID)
    got = outs["eg"]["residual"].reshape(W, t, m, HID)
    n_live = int(s["n_live"][0])
    g0, r0 = got[0, :n_live], ref[0, :n_live]
    d = np.abs(g0 - r0)
    ulp = np.abs(g0.view(np.int32).astype(np.int64) - r0.view(np.int32).astype(np.int64)) >> 16
    report = dict(
        statics=statics, engram_done=done,
        rank_spread=float(np.abs(got - got[:1]).max()),
        max_abs=float(d.max()), scale=float(np.abs(r0).max()),
        differ=int((d > 0).sum()), of=int(d.size), max_ulp=int(ulp.max()),
        moved=int((g0 != h.reshape(W, t, m, HID)[0, :n_live]).sum()),
    )  # fmt: skip
    print("RESULTS" + json.dumps(report))


if __name__ == "__main__":
    engram_exit_main() if ARGS.get("engram_exit") else main()
