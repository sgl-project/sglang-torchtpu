# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 DSpark drafter MoE on fused EP vs gmm_v2's semantics, EP8.

SGLANG_TPU_DSV41_DRAFT_FUSED_EP runs the drafter's routed experts (128 routed,
top-3) through fused_ep_moe_v2 at the drafter's draft-block rows. This checks
the real op (K512 FP4 experts, push dispatch with the in-op FP8 shared expert,
and the all-gather op drafts take above PUSH_MAX_ROWS) against an FP32
reference of the gmm_v2 path: the V4.1 gate (sqrt(softplus) + correction bias,
top-3, renormalized, x1.5), each expert dequantized from the same FP4 weights
and scales, the clamped SwiGLU, plus the shared expert from the same FP8
weights (the gmm layout and the kernel layout dequantize alike: CPU-checked in
test_dsv41_fused_ep_op). Every op input is a jit argument.

Bounds on rows whose top-3 is tie-free (a gap > 1e-3 to the 4th score): per-row
relative L2 error <= RTOL_ROW and every element within ATOL_RMS x the row's RMS;
a control routes the reference one expert over and must miss by MISROUTED_MIN
on every such row, so the bound separates a routing error from quantization. Padding rows (all -inf logits) return
exactly zero. Patterns: the c256 skew, the smallest and largest draft buckets,
c4 with idle ranks, all ranks idle.
"""

import os
import sys

from sglang.test.ci.ci_register import register_tpu_ci

# Nightly only: ~124 s in the whole-host phase, too slow for the 45-minute TPU
# PR gate (execution budget) on this branch.
register_tpu_ci(
    est_time=300,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy"],
)

os.environ.setdefault("JAX_PLATFORMS", "tpu")
# The shared fused EP reference lives with the CPU fused EP tests.
sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        *[".."] * 2,
        "unit/hardware_backend/tpu",
    ),
)

import jax
import jax.numpy as jnp
import numpy as np
import pytest

EP, G, TOPK = 8, 16, 3
E = EP * G
HID, INTER, LOGICAL, LIMIT, SCALE = 5120, 2560, 2304, 10.0, 1.5
# The kernel quantizes each token to FP8 (e4m3) ahead of the expert matmuls:
# A kernel A/B (j-037cc991) measured 0.051-0.058 on every tie-free row, uniformly, push
# and all-gather alike. A misrouted row is >= MISROUTED_MIN off (checked below).
RTOL_ROW, ATOL_RMS, MISROUTED_MIN = 0.08, 0.5, 0.3
PATTERNS = {
    "c256_skew": (80, [80, 40, 26, 20, 13, 10, 8, 8]),
    "bucket_min": (40, [40] * EP),
    "bucket_max": (320, [320] * EP),
    "c4_idle_ranks": (10, [5, 5, 5, 5, 0, 0, 0, 0]),
    "all_idle": (40, [0] * EP),
}


def _fp4_experts(key, k, n):
    from sglang_tpu.moe.pallas.fused_moe_v2.host import fp4_scale_rows

    raw = jax.random.normal(key, (E, k, n), jnp.float32) * 0.1
    if k == INTER:
        raw = jnp.where(jnp.arange(k)[None, :, None] < LOGICAL, raw, 0)
    else:
        raw = jnp.where((jnp.arange(n) % INTER)[None, None, :] < LOGICAL, raw, 0)
    grouped = raw.reshape(E, k // 512, 512, n)
    scale = jnp.maximum(jnp.max(jnp.abs(grouped), axis=2) / 6, 1e-12)
    w = (grouped / scale[:, :, None, :]).reshape(E, k, n)
    rows = fp4_scale_rows(k, 512, padded=True)
    padded = jnp.zeros((E, rows, n), jnp.float32).at[:, : k // 512].set(scale)
    return w.astype(jnp.float4_e2m1fn), padded.reshape(E * rows, n)


@pytest.fixture(scope="module")
def setup():
    if jax.default_backend() != "tpu" or len(jax.devices()) < EP:
        pytest.skip(f"needs {EP} TPU devices")
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    mesh = Mesh(np.array(jax.devices()[:EP]), ("ep",))
    shard, rep = NamedSharding(mesh, P("ep")), NamedSharding(mesh, P())
    w1, s1 = jax.jit(
        lambda k: _fp4_experts(k, HID, 2 * INTER), out_shardings=(shard,) * 2
    )(jax.random.key(1))
    w2, s2 = jax.jit(lambda k: _fp4_experts(k, INTER, HID), out_shardings=(shard,) * 2)(
        jax.random.key(2)
    )
    rng = np.random.default_rng(5)
    f8 = jnp.float8_e4m3fn
    shared = (
        jnp.asarray(rng.standard_normal((HID, 2 * LOGICAL)) * 0.5, jnp.float32).astype(
            f8
        ),
        jnp.asarray(rng.uniform(0.001, 0.01, (2 * LOGICAL,)), jnp.float32),
        jnp.asarray(rng.standard_normal((LOGICAL, HID)) * 0.5, jnp.float32).astype(f8),
        jnp.asarray(rng.uniform(0.001, 0.01, (HID,)), jnp.float32),
    )
    bias = rng.normal(0.0, 0.05, E).astype(np.float32)  # nonzero (selection only)
    return dict(
        mesh=mesh,
        shard=shard,
        rep=rep,
        weights=(w1, w2, s1, s2),
        shared=shared,
        bias=bias,
        gate=(rng.standard_normal((HID, E)) * 0.02).astype(np.float32),
    )


def _reference(setup, x, logits, *, expert_shift=0):
    """FP32 gmm_v2 semantics on one device; experts dequantized one at a time."""
    import dsv41_fused_ep_reference as ref
    from jax import lax

    from sglang_tpu.moe.pallas.fused_moe_v2.host import fp4_scale_rows

    dev = jax.devices()[0]
    w1, w2, s1, s2 = (jax.device_put(a, dev) for a in setup["weights"])
    a13, b13, a2, b2 = (jax.device_put(a, dev) for a in setup["shared"])
    rows1 = fp4_scale_rows(HID, 512, padded=True)
    rows2 = fp4_scale_rows(INTER, 512, padded=True)

    def expert(w, s, rows):
        def get(e):
            we = lax.dynamic_index_in_dim(w, e, 0, keepdims=False)[None]
            return ref.dequantize_kernel_layout(
                we, lax.dynamic_slice_in_dim(s, e * rows, rows, 0)
            )[0]

        return get

    @jax.jit
    def run(x, g, w1, w2, s1, s2, bias, a13, b13, a2, b2):
        weights, ids, valid = ref.route(
            g, bias, topk=TOPK, renormalize=True, routed_scaling_factor=SCALE
        )
        ids = (ids + expert_shift) % E
        hi = lax.Precision.HIGHEST
        routed = ref._expert_sum(
            x,
            weights,
            ids,
            expert(w1, s1, rows1),
            expert(w2, s2, rows2),
            E,
            0,
            inter=INTER,
            logical=LOGICAL,
            limit=LIMIT,
            precision=hi,
        )
        h = jnp.dot(x, a13.astype(jnp.float32) * b13, precision=hi)
        act = ref.clamped_swiglu(h[:, :LOGICAL], h[:, LOGICAL:], LIMIT)
        shared = jnp.dot(act, a2.astype(jnp.float32) * b2, precision=hi)
        return jnp.where(valid, routed, 0.0), shared

    args = (jax.device_put(x.astype(jnp.float32), dev), jax.device_put(logits, dev))
    routed, shared = run(
        *args, w1, w2, s1, s2, jax.device_put(jnp.asarray(setup["bias"]), dev),
        a13, b13, a2, b2,
    )  # fmt: skip
    return np.asarray(routed), np.asarray(shared)


def _inputs(setup, t, live):
    x = np.zeros((EP, t, HID), np.float32)
    mask = np.zeros((EP, t), bool)
    rng = np.random.default_rng(t + sum(live))
    for r in range(EP):
        x[r, : live[r]] = rng.standard_normal((live[r], HID)) * 0.5
        mask[r, : live[r]] = True
    x = jnp.asarray(x.reshape(EP * t, HID)).astype(jnp.bfloat16)
    mask = mask.reshape(-1)
    gate = jnp.asarray(setup["gate"]).astype(jnp.bfloat16)
    # local_gating_logits: BF16 gate matmul, FP32 upcast, padding rows -inf.
    logits = jnp.dot(x, gate, preferred_element_type=jnp.bfloat16).astype(jnp.float32)
    return x, jnp.where(jnp.asarray(mask)[:, None], logits, -jnp.inf), mask


def _clear_rows(logits, mask, bias):
    scores = np.sqrt(np.log1p(np.exp(np.clip(np.asarray(logits, np.float64), -80, 80))))
    top = -np.sort(-(scores + bias), axis=1)
    return mask & ((top[:, TOPK - 1] - top[:, TOPK]) > 1e-3)


def _row_errors(got, want):
    rel = np.linalg.norm(got - want, axis=1) / np.maximum(
        np.linalg.norm(want, axis=1), 1e-6
    )
    rms = np.sqrt((want**2).mean(axis=1, keepdims=True))
    return rel, (np.abs(got - want) / np.maximum(rms, 1e-12)).max(axis=1)


def _check(name, got, want, logits, mask, bias):
    clear = _clear_rows(logits, mask, bias)
    assert np.isfinite(got).all()
    assert (got[~mask] == 0).all(), "a padding row is not exactly zero"
    if not clear.any():
        print(f"{name}: no live rows")
        return
    rel, elem = _row_errors(got, want)
    print(
        f"{name}: tie-free rows {int(clear.sum())}/{int(mask.sum())}, row rel max "
        f"{rel[clear].max():.4f} median {np.median(rel[clear]):.4f}, element/RMS max "
        f"{elem[clear].max():.3f}"
    )
    assert rel[clear].max() <= RTOL_ROW, rel[clear].max()
    assert elem[clear].max() <= ATOL_RMS, elem[clear].max()


@pytest.mark.parametrize("pattern", sorted(PATTERNS))
def test_push_with_in_op_shared_expert_matches_gmm_v2(setup, pattern):
    from sglang_tpu.models.deepseek_v41 import fused_ep as fe

    t, live = PATTERNS[pattern]
    op = fe.make_fused_ep_moe(
        setup["mesh"],
        topk=TOPK,
        expert_format=fe.EXPERT_FORMAT_K512,
        dispatch=fe.DISPATCH_PUSH,
        jit=False,
        shared_limit=LIMIT,
    )
    x, logits, mask = _inputs(setup, t, live)
    shard, rep = setup["shard"], setup["rep"]
    fused = jax.jit(
        lambda xx, gg, a, b, c, d, bb, *sh: op(xx, gg, a, b, c, d, bb, shared=sh)
    )
    got = fused(
        jax.device_put(x, shard),
        jax.device_put(logits, shard),
        *setup["weights"],
        jax.device_put(jnp.asarray(setup["bias"]), rep),
        *(jax.device_put(a, rep) for a in setup["shared"]),
    )
    got = np.asarray(got, np.float32)
    routed, shared = _reference(setup, x, logits)
    _check(
        f"push+shared_inop {pattern}", got, routed + shared, logits, mask, setup["bias"]
    )
    if pattern == "c256_skew":
        wrong, _ = _reference(setup, x, logits, expert_shift=1)
        clear = _clear_rows(logits, mask, setup["bias"])
        rel, _ = _row_errors(got, wrong + shared)
        print(f"misrouted control: row rel min {rel[clear].min():.4f}")
        assert rel[clear].min() >= MISROUTED_MIN, rel[clear].min()


def test_all_gather_op_matches_gmm_v2(setup):
    """The op draft forwards above PUSH_MAX_ROWS take (same weights); the
    layer adds the shared expert outside it."""
    from sglang_tpu.models.deepseek_v41 import fused_ep as fe

    t, live = PATTERNS["c256_skew"]
    op = fe.make_fused_ep_moe(
        setup["mesh"],
        topk=TOPK,
        expert_format=fe.EXPERT_FORMAT_K512,
        dispatch=fe.DISPATCH,
        jit=False,
    )
    x, logits, mask = _inputs(setup, t, live)
    got = jax.jit(op)(
        jax.device_put(x, setup["shard"]),
        jax.device_put(logits, setup["shard"]),
        *setup["weights"],
        jax.device_put(jnp.asarray(setup["bias"]), setup["rep"]),
    )
    routed, _ = _reference(setup, x, logits)
    _check(
        "all_gather c256_skew",
        np.asarray(got, np.float32),
        routed,
        logits,
        mask,
        setup["bias"],
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s", "-p", "no:cacheprovider"]))
