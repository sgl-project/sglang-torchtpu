"""Device test of GLM LoopLM's fused EP MoE slot, in pure JAX on eight devices.

``sglang_tpu.glm_loop_fused_ep_moe.fused_moe_rows_jax`` is one sequence-parallel
MoE slot: token-sharded normed rows and router logits in, this rank's rows of the
routed + shared-expert sum out. At GLM's per-rank geometry (hidden 6144,
intermediate 2048, 16 experts a rank, sigmoid + correction-bias top-8, routed scale
2.5, one shared expert) its rows are held to a dense f32 reference, and the gate is
relative to today's SP route on the same data: the fused_moe_op EP kernel on the
all-gathered rows plus the TP shared-expert partial, reduce-scattered. The fused
route is not bit-exact with it (fp8 result rows on the wire, per-row activation
scales), so it may sit at most a little further from the reference.
"""

import os

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=300,
    suite="nightly-tpu-4-v7",
    nightly=True,
    chips=4,
    labels=["singlehost", "glm-loop"],
)

# Read when gmm_v2 / fused_moe_op import: GLM's serving recipe values.
os.environ.setdefault("SGLANG_TPU_FP8_MOE_FP32_SCALES", "1")
os.environ.setdefault("SGLANG_TPU_ENABLE_MOE_PREQUANT_DISPATCH", "1")

import functools  # noqa: E402
import sys  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from jax import lax  # noqa: E402
from jax.sharding import Mesh, NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from sglang_tpu.glm_loop_fused_ep_moe import (  # noqa: E402
    _per_row_fp8,
    fused_moe_rows_jax,
)
from sglang_tpu.moe.pallas.fused_moe_op import _fused_moe_jax  # noqa: E402

pytestmark = pytest.mark.multichip

EP, AXIS = 8, "model"
HIDDEN, INTER, EXPERTS_PER_RANK, TOPK, SCALE = 6144, 2048, 16, 8, 2.5
EXPERTS = EP * EXPERTS_PER_RANK
ROWS = 128  # per rank: EP16's 2048-token bucket
TOKENS = EP * ROWS
FP8 = jnp.float8_e4m3fn
# Rows per rank held to the f32 reference (its dense loop runs every expert).
SAMPLE_ROWS = 16
# Measured on a 2x2x1 tpu7x host (relative L2 / worst token vs the reference):
# today's route 0.046 / 0.049, fused 0.049-0.050 / 0.052-0.054.
FP8_RELATIVE_BOUND = 0.06
FP8_TOKEN_BOUND = 0.08
VS_TODAY_FACTOR = 1.35


@pytest.fixture(scope="module", autouse=True)
def _require_eight_devices():
    """A fixture, not a skipif: jax.device_count() at collection would lock libtpu."""
    if jax.device_count() < EP:
        pytest.skip("the fused EP MoE slot is an eight-way collective")


def _mesh():
    return Mesh(np.asarray(jax.devices()[:EP]), (AXIS,))


def _channel_fp8(w, axis):
    amax = jnp.max(jnp.abs(w), axis=axis, keepdims=True)
    scale = jnp.where(amax == 0, 1.0, amax / float(jnp.finfo(FP8).max))
    return (w / scale).astype(FP8), scale.astype(jnp.float32)


@functools.cache
def _problem():
    """Weights, inputs and the TP shared-expert slices, as served (fp8, channel scales)."""
    mesh = _mesh()
    shard, rep = NamedSharding(mesh, P(AXIS)), NamedSharding(mesh, P())

    def experts(_):
        me = lax.axis_index(AXIS)
        k1, k2 = jax.random.split(jax.random.fold_in(jax.random.key(3), me))
        w1, s1 = _channel_fp8(
            jax.random.normal(k1, (EXPERTS_PER_RANK, HIDDEN, 2 * INTER)) / 10, 1
        )
        w2, s2 = _channel_fp8(
            jax.random.normal(k2, (EXPERTS_PER_RANK, INTER, HIDDEN)) / 10, 1
        )
        return w1, w2, s1[:, :, None, :], s2[:, :, None, :]

    w1, w2, s1, s2 = jax.jit(
        jax.shard_map(
            experts,
            mesh=mesh,
            in_specs=P(AXIS),
            out_specs=(P(AXIS),) * 4,
            check_vma=False,
        )
    )(jnp.zeros((EP,)))

    @jax.jit
    def rest():
        k = jax.random.split(jax.random.key(4), 5)
        g13, s13 = _channel_fp8(jax.random.normal(k[0], (HIDDEN, 2 * INTER)) / 10, 0)
        g2, gs2 = _channel_fp8(jax.random.normal(k[1], (INTER, HIDDEN)) / 10, 0)
        x = (jax.random.normal(k[2], (TOKENS, HIDDEN)) * 2).astype(jnp.bfloat16)
        logits = jax.random.normal(k[3], (TOKENS, EXPERTS)) * 2
        bias = jax.random.uniform(k[4], (EXPERTS,), minval=-0.05, maxval=0.05)
        return g13, s13.reshape(-1, 1), g2, gs2.reshape(-1, 1), x, logits, bias

    g13, s13, g2, gs2, x, logits, bias = rest()
    n = INTER // EP
    # Rank r's MergedColumnParallelLinear [gate_r | up_r] and RowParallelLinear rows,
    # stacked on dim 0 so a P(AXIS) operand hands each rank its own slice.
    gate, up = (
        g13[:, :INTER].reshape(HIDDEN, EP, n),
        g13[:, INTER:].reshape(HIDDEN, EP, n),
    )
    tp = (
        jnp.concatenate([gate, up], 2).transpose(1, 0, 2).reshape(EP * HIDDEN, 2 * n),
        jnp.concatenate(
            [s13[:INTER].reshape(EP, n), s13[INTER:].reshape(EP, n)], 1
        ).reshape(-1, 1),
        g2,
        jnp.tile(gs2, (EP, 1)),
    )
    put = lambda a, s: jax.device_put(a, s)  # noqa: E731
    return dict(
        mesh=mesh,
        experts=(w1, w2, s1, s2),
        shared=(g13, s13, g2, gs2),
        tp=tuple(put(a, shard) for a in tp),
        x=put(x, shard),
        logits=put(logits, shard),
        bias=put(bias, rep),
        rank=put(jnp.arange(EP, dtype=jnp.int32).reshape(EP, 1), shard),
    )


def _route(logits, bias):
    """GLM's router: sigmoid scores, top-8 by score + bias, renormalized, x 2.5."""
    scores = jax.nn.sigmoid(logits.astype(jnp.float32))
    _, ids = lax.top_k(scores + bias[None, :], TOPK)
    weights = jnp.take_along_axis(scores, ids, axis=-1)
    return weights / weights.sum(-1, keepdims=True) * SCALE, ids.astype(jnp.int32)


def _fp8_linear(x, w, s):
    """sglang_tpu.fp8_linear.apply_tpu_fp8_linear on [K, N] fp8 + [N, 1] scales."""
    q, sx = _per_row_fp8(x)
    out = jnp.dot(q, w, preferred_element_type=jnp.float32) * sx * s.reshape(1, -1)
    return out.astype(x.dtype)


def _shared_mlp(x, w13, s13, w2, s2):
    h = _fp8_linear(x, w13, s13)
    n = h.shape[-1] // 2
    return _fp8_linear(jax.nn.silu(h[:, :n]) * h[:, n:], w2, s2)


def _todays_route(p):
    """Today's SP MoE slot: routes of the own rows gathered, bf16 rows gathered, the
    EP kernel on every row with this rank's expert window, + the TP shared partial,
    reduce-scattered."""

    def body(x_l, lg_l, w1, w2, s1, s2, bias, rank, *tp):
        weights, ids = _route(lg_l, bias)
        ids = lax.all_gather(ids, AXIS, axis=0, tiled=True)
        weights = lax.all_gather(weights, AXIS, axis=0, tiled=True)
        x_g = lax.all_gather(x_l, AXIS, axis=0, tiled=True)
        routed = _fused_moe_jax(
            x_g, w1, w2, weights.astype(x_g.dtype), ids, s1, s2, None, None, TOPK,
            "silu", global_num_experts=EXPERTS, use_sc_gather=1,
            permute_dense_threshold=1024,
            expert_group_offset_tensor=(rank[0, 0] * EXPERTS_PER_RANK).reshape(1),
        )  # fmt: skip
        partial = routed + _shared_mlp(x_g, *tp)
        return lax.psum_scatter(partial, AXIS, scatter_dimension=0, tiled=True)

    return jax.jit(
        jax.shard_map(
            body,
            mesh=p["mesh"],
            in_specs=(P(AXIS),) * 6 + (P(), P(AXIS)) + (P(AXIS),) * 4,
            out_specs=P(AXIS),
            check_vma=False,
        )
    )(p["x"], p["logits"], *p["experts"], p["bias"], p["rank"], *p["tp"])


def _fused(p, shared):
    run = functools.partial(
        fused_moe_rows_jax, mesh=p["mesh"], topk=TOPK, routed_scaling_factor=SCALE
    )
    args = (p["x"], p["logits"], *p["experts"], p["bias"], p["rank"])
    if shared == "tp":
        return jax.jit(lambda *a: run(*a, p["tp"]))(*args)
    routed = jax.jit(run)(*args)
    # The replicated shared expert runs as a torch module on the own rows; same math.
    return jax.jit(
        jax.shard_map(
            lambda x_l, r_l, *g: r_l + _shared_mlp(x_l, *g),
            mesh=p["mesh"],
            in_specs=(P(AXIS), P(AXIS)) + (P(),) * 4,
            out_specs=P(AXIS),
            check_vma=False,
        )
    )(p["x"], routed, *p["shared"])


def _sample():
    return np.concatenate(
        [np.arange(r * ROWS, r * ROWS + SAMPLE_ROWS) for r in range(EP)]
    )


@functools.cache
def _reference():
    """Dense f32 routed + shared rows of the sample: every expert, no activation quant."""
    p = _problem()
    rows = _sample()
    x, logits = p["x"][rows], p["logits"][rows]

    def body(x_s, lg_s, w1, w2, s1, s2, bias, rank):
        weights, ids = _route(lg_s, bias)
        first = rank[0, 0] * EXPERTS_PER_RANK
        x32 = x_s.astype(jnp.float32)

        def expert(e, acc):
            w1e = w1[e].astype(jnp.float32) * s1[e].reshape(1, -1)
            w2e = w2[e].astype(jnp.float32) * s2[e].reshape(1, -1)
            h = jnp.dot(x32, w1e, precision=lax.Precision.HIGHEST)
            row = jnp.dot(
                jax.nn.silu(h[:, :INTER]) * h[:, INTER:],
                w2e,
                precision=lax.Precision.HIGHEST,
            )
            gate = jnp.sum(jnp.where(ids == first + e, weights, 0.0), axis=-1)
            return acc + gate[:, None] * row

        return lax.psum(
            lax.fori_loop(0, EXPERTS_PER_RANK, expert, jnp.zeros_like(x32)), AXIS
        )

    routed = jax.jit(
        jax.shard_map(
            body,
            mesh=p["mesh"],
            in_specs=(P(), P()) + (P(AXIS),) * 4 + (P(), P(AXIS)),
            out_specs=P(),
            check_vma=False,
        )
    )(x, logits, *p["experts"], p["bias"], p["rank"])
    g13, s13, g2, gs2 = (a.astype(jnp.float32) for a in p["shared"])
    h = jnp.dot(x.astype(jnp.float32), g13 * s13.reshape(1, -1), precision="highest")
    shared = jnp.dot(
        jax.nn.silu(h[:, :INTER]) * h[:, INTER:],
        g2 * gs2.reshape(1, -1),
        precision="highest",
    )
    return np.asarray(routed + shared, np.float64)


def _errors(out):
    got = np.asarray(out[_sample()].astype(jnp.float32), np.float64)
    want = _reference()
    assert np.isfinite(got).all()
    rel = np.linalg.norm(got - want) / np.linalg.norm(want)
    worst = np.max(np.linalg.norm(got - want, axis=-1) / np.linalg.norm(want, axis=-1))
    return float(rel), float(worst)


@functools.cache
def _todays_errors():
    return _errors(_todays_route(_problem()))


@pytest.mark.parametrize("shared", ["tp", "replicated"])
def test_fused_slot_rows_match_todays_route_band(shared):
    """The fused slot's rows sit within the fp8 band of the dense reference and
    within a small factor of today's route: a wrong owner row, a dropped
    reduce-scatter of the shared partial or a misread row scale breaks both."""
    rel, worst = _errors(_fused(_problem(), shared))
    today_rel, today_worst = _todays_errors()
    print(
        f"shared={shared}: fused rel {rel:.4f} worst {worst:.4f}; "
        f"today rel {today_rel:.4f} worst {today_worst:.4f}"
    )
    assert rel < FP8_RELATIVE_BOUND and worst < FP8_TOKEN_BOUND
    assert rel < VS_TODAY_FACTOR * today_rel


def test_shared_rows_added_in_op_equal_adding_after():
    """SGLANG_TPU_GLM_LOOP_DP_PREFILL_FUSED_MOE_SHARED_IN_OP moves the replicated
    shared expert's add into the op, tied to the row all-gather; the served rows
    must keep their bits."""
    p = _problem()
    run = functools.partial(
        fused_moe_rows_jax, mesh=p["mesh"], topk=TOPK, routed_scaling_factor=SCALE
    )
    args = (p["x"], p["logits"], *p["experts"], p["bias"], p["rank"])
    shared = jax.jit(
        jax.shard_map(
            lambda x_l, *g: _shared_mlp(x_l, *g),
            mesh=p["mesh"],
            in_specs=(P(AXIS),) + (P(),) * 4,
            out_specs=P(AXIS),
            check_vma=False,
        )
    )(p["x"], *p["shared"])
    after = jax.jit(lambda s, *a: run(*a) + s)(shared, *args)
    inside = jax.jit(lambda s, *a: run(*a, None, s))(shared, *args)
    np.testing.assert_array_equal(np.asarray(inside), np.asarray(after))


def test_combine_scales_in_kernel_keep_rows():
    """SGLANG_TPU_GLM_LOOP_DP_PREFILL_FUSED_MOE_COMBINE_SCALES forms the combine's
    coefficients inside its kernel (taken from 256 rows a rank); the rows must
    keep their bits."""
    p = _problem()
    rows = 512
    k = jax.random.split(jax.random.key(7), 2)
    shard = NamedSharding(p["mesh"], P(AXIS))
    x = jax.device_put(
        (jax.random.normal(k[0], (EP * rows, HIDDEN)) * 2).astype(jnp.bfloat16), shard
    )
    logits = jax.device_put(jax.random.normal(k[1], (EP * rows, EXPERTS)) * 2, shard)
    args = (x, logits, *p["experts"], p["bias"], p["rank"])
    outs = [
        jax.jit(
            functools.partial(
                fused_moe_rows_jax,
                mesh=p["mesh"],
                topk=TOPK,
                routed_scaling_factor=SCALE,
                combine_fuse_scales=fuse,
            )
        )(*args)
        for fuse in (False, True)
    ]
    np.testing.assert_array_equal(np.asarray(outs[1]), np.asarray(outs[0]))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
