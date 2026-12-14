# SPDX-License-Identifier: Apache-2.0
"""CPU checks for layout 2's local MoE op (SGLANG_TPU_DSV41_LOCAL_EXPERT_MOE).

The push kernel is replaced by a reference of its precomputed-routing contract
(each top-1 row: weight * expert(x), all -inf gating rows exactly zero), so the
row expansion, the fold, the local-id mask and the load-time wiring run on CPU.

    PYTHONPATH=<tree>/python:<tree> python -m pytest -q <this file>
"""

import os
import sys
from types import SimpleNamespace

if "jax" not in sys.modules:
    os.environ["JAX_PLATFORMS"] = "cpu"

import numpy as np
import pytest

try:
    from sglang.test.ci.ci_register import register_tpu_ci
except ImportError:  # minimal env without SGLang's runtime dependencies

    def register_tpu_ci(*_args, **_kwargs):
        return None


register_tpu_ci(est_time=10, suite="stage-a-test-tpu-unit", chips=1)

jax = pytest.importorskip("jax")
torch = pytest.importorskip("torch")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402

from sglang_tpu.models.deepseek_v41 import fused_ep as fe  # noqa: E402
from sglang_tpu.models.deepseek_v41 import fused_ep_op  # noqa: E402
from sglang_tpu.models.deepseek_v41 import local_expert_moe as local_moe  # noqa: E402

G, H, T, K = 8, 16, 5, 6


def _expert_mats(seed=0):
    return np.random.default_rng(seed).normal(0, 1, (G, H, H)).astype(np.float32)


def _reference_factory(mats, calls):
    """fe.make_fused_ep_moe's precomputed-routing contract at ep 1."""

    def factory(
        mesh,
        *,
        ep,
        topk,
        logical_intermediate_size,
        jit,
        expert_format,
        dispatch,
        axis_name,
    ):
        assert (ep, jit, axis_name) == (1, False, "ep") and topk in (1, 3, K)
        assert (expert_format, dispatch) == (fe.EXPERT_FORMAT_K512, fe.DISPATCH_PUSH)
        calls.append(logical_intermediate_size)

        def moe(x, gating, w1, w2, s1, s2, bias, rank, *, topk_ids, topk_weights):
            assert topk_ids.shape == topk_weights.shape == (x.shape[0], topk)
            # The op's own constants: a zero score bias over the local experts
            # and rank 0 on the size-1 ep axis.
            assert bias.shape == (G,) and not np.asarray(bias).any()
            assert rank.shape == (1, 1) and rank.dtype == jnp.int32
            assert not np.asarray(rank).any()
            # The decode combines take multiples of 16 rows (local_moe.ROW_ALIGN).
            if topk == K:
                assert x.shape[0] % local_moe.ROW_ALIGN == 0
            finite = np.isfinite(np.asarray(gating))
            ids, w = np.asarray(topk_ids), np.asarray(topk_weights)
            nowhere = ids >= G
            # The op's premise: a padding row is padding in every column, its
            # routed ids are distinct, and a nowhere slot carries weight 0.
            assert gating.shape[1] == G and (finite.any(1) == finite.all(1)).all()
            assert not w[nowhere].any()
            for row, dead in zip(ids, nowhere):
                assert len(set(row[~dead].tolist())) == (~dead).sum()
            routes = jnp.asarray(finite.all(1, keepdims=True))
            mats_k = jnp.asarray(mats)[np.where(nowhere, 0, ids)]  # [t, k, H, H]
            y = jnp.einsum("th,tkhj->tkj", x.astype(jnp.float32), mats_k)
            out = (jnp.asarray(w)[:, :, None] * y).sum(axis=1)
            return jnp.where(routes, out, 0.0).astype(x.dtype)

        return moe

    return factory


def _routing(ep_rank, seed=1):
    rng = np.random.default_rng(seed)
    ids = np.stack([rng.permutation(4 * G)[:K] for _ in range(T)]).astype(np.int32)
    ids[T - 1] = -1  # a padding token
    w = rng.uniform(0.1, 1.0, (T, K)).astype(np.float32)
    local = ids - ep_rank * G
    local = np.where((ids >= 0) & (local >= 0) & (local < G), local, -1)
    return ids, w, local


def _reference(x, local, w, mats):
    out = np.zeros((T, H), np.float32)
    for t in range(T):
        for k in range(K):
            if local[t, k] >= 0:
                out[t] += w[t, k] * (x[t] @ mats[local[t, k]])
    return out


def test_logical_width_keeps_v41_half_expert_exact():
    # V4.1's 2304 split over moe_tp 2 is whole 128-lane tiles: no rounding.
    assert local_moe.logical_width(1152) == 1152
    assert local_moe.logical_width(1100) == 1152


def test_op_body_sums_local_picks_and_zeros_padding(monkeypatch):
    mats, calls = _expert_mats(), []
    monkeypatch.setattr(local_moe, "_MOE_FACTORY", _reference_factory(mats, calls))
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("ep",))
    fn, in_specs, out_specs = local_moe._make_jax_fn(mesh, G, 1280)
    # x, the four weight operands, ids, weights: no bias / rank inputs (an
    # input the traced program never reads makes direct_compile retain all).
    assert len(in_specs) == 7 and len(out_specs) == 1
    x = np.random.default_rng(2).normal(0, 1, (T, H)).astype(np.float32)
    _, w, local = _routing(ep_rank=1)
    assert (local >= 0).any() and (local < 0).any()
    out = fn(jnp.asarray(x), *(None,) * 4, jnp.asarray(local), jnp.asarray(w))
    assert out.dtype == jnp.float32 and out.shape == (T, H)
    np.testing.assert_allclose(
        np.asarray(out), _reference(x, local, w, mats), rtol=1e-5, atol=1e-5
    )
    assert not np.asarray(out[T - 1]).any()


def _layer(
    *, n_local=G, hidden=1024, inter=640, padded=1024, with_bias=False, clamp=10.0
):
    """A FusedMoE stand-in in the gmm_v2 FP4 layout (dsv4_mxfp4_moe's output)."""
    qb = fe.RHS_QB
    return SimpleNamespace(
        w13_weight=torch.zeros((n_local, hidden // 2, 2 * padded), dtype=torch.uint8),
        w13_weight_scale=torch.zeros((n_local, hidden // qb, 1, 2 * padded)),
        w2_weight=torch.zeros((n_local, padded // 2, hidden), dtype=torch.uint8),
        w2_weight_scale=torch.zeros((n_local, padded // qb, 1, hidden)),
        intermediate_size_per_partition=inter,
        num_local_experts=n_local,
        num_fused_shared_experts=0,
        with_bias=with_bias,
        moe_runner_config=SimpleNamespace(
            activation="silu", swiglu_limit=clamp, no_combine=False
        ),
        layer_id=3,
    )


def _moe_args(**kw):
    args = dict(
        enable_eplb=False, ep_num_redundant_experts=0, init_expert_location="trivial"
    )
    args.update(kw)
    return SimpleNamespace(**args)


def test_global_requirements(monkeypatch):
    monkeypatch.setattr(fused_ep_op, "is_dsv41_fused_ep_enabled", lambda: False)

    def unmet(ep=4, pp=1, **kw):
        return local_moe.unmet_global_requirements(
            ep_size=ep, pp_size=pp, moe_args=_moe_args(**kw)
        )

    assert unmet() == []
    for bad in (
        dict(ep=1),
        dict(pp=2),
        dict(enable_eplb=True),
        dict(ep_num_redundant_experts=8),
        dict(init_expert_location="random"),
    ):
        assert len(unmet(**bad)) == 1, bad
    monkeypatch.setattr(fused_ep_op, "is_dsv41_fused_ep_enabled", lambda: True)
    assert len(unmet()) == 1


def test_layer_requirements():
    assert local_moe.unmet_layer_requirements(_layer()) == []
    for bad in (
        # The logical width equals the padded width: nothing left to trim.
        _layer(inter=512, padded=512),
        _layer(n_local=126),
        _layer(with_bias=True),
        # Refused before the destructive conversion, not at the first forward.
        _layer(clamp=None),
    ):
        assert len(local_moe.unmet_layer_requirements(bad)) == 1


class _Module(torch.nn.Module):
    def __init__(self, ns):
        super().__init__()
        for name, value in vars(ns).items():
            if isinstance(value, torch.Tensor):
                self.register_parameter(
                    name, torch.nn.Parameter(value, requires_grad=False)
                )
            else:
                setattr(self, name, value)


def test_prepare_converts_with_the_padded_widths(monkeypatch):
    monkeypatch.setattr(fused_ep_op, "is_dsv41_fused_ep_enabled", lambda: False)
    built, converted = [], []
    monkeypatch.setattr(
        local_moe, "_get_op", lambda g, logical: built.append((g, logical))
    )

    def weight(layer, name):
        converted.append((name, None))
        return torch.ones(1)

    def scale(layer, name, *, k):
        converted.append((name, k))
        return torch.ones(2)

    monkeypatch.setattr(fused_ep_op, "_convert_weight", weight)
    monkeypatch.setattr(fused_ep_op, "_convert_scale", scale)
    layer = _Module(_layer())
    local_moe.prepare_layer(layer, ep_size=4, pp_size=1, moe_args=_moe_args())
    assert built == [(G, 640)]
    assert converted == [
        ("w13_weight", None),
        ("w2_weight", None),
        ("w13_weight_scale", 1024),
        ("w2_weight_scale", 1024),
    ]
    assert getattr(layer, local_moe.READY_ATTR)
    local_moe.prepare_layer(
        layer, ep_size=4, pp_size=1, moe_args=_moe_args()
    )  # idempotent
    assert len(built) == 1


def test_prepare_refuses_before_converting(monkeypatch):
    monkeypatch.setattr(fused_ep_op, "is_dsv41_fused_ep_enabled", lambda: False)
    converted = []
    monkeypatch.setattr(fused_ep_op, "_convert_weight", lambda *a: converted.append(a))
    with pytest.raises(ValueError, match="layer 3 cannot run it"):
        local_moe.prepare_layer(
            _Module(_layer(with_bias=True)), ep_size=4, pp_size=1, moe_args=_moe_args()
        )
    with pytest.raises(ValueError, match="EPLB"):
        local_moe.prepare_layer(
            _Module(_layer()),
            ep_size=4,
            pp_size=1,
            moe_args=_moe_args(enable_eplb=True),
        )
    assert converted == []


def test_apply_passes_this_ranks_local_ids(monkeypatch):
    import sglang.srt.runtime_context as rc
    from sglang_tpu.moe import ep_rank

    monkeypatch.setattr(rc, "get_parallel", lambda: SimpleNamespace(moe_ep_rank=2))
    monkeypatch.setattr(ep_rank, "traced_moe_ep_rank", lambda: None)
    seen = {}

    def op(*args):
        seen["args"] = args
        return args[0]

    monkeypatch.setattr(local_moe, "_get_op", lambda g, logical: op)
    layer = _Module(_layer())
    setattr(layer, local_moe._KEY_ATTR, (G, 768))
    for name in (local_moe.W1, local_moe.W2, local_moe.W1_SCALE, local_moe.W2_SCALE):
        layer.register_buffer(name, torch.zeros(1), persistent=False)
    ids, w, local = _routing(ep_rank=2)
    x = torch.zeros((T, H), dtype=torch.bfloat16)
    local_moe.apply(
        layer,
        x,
        torch.from_numpy(w),
        torch.from_numpy(ids),
        activation="silu",
        swiglu_limit=10.0,
        no_combine=False,
    )
    got_ids, got_w = seen["args"][-2:]
    np.testing.assert_array_equal(got_ids.numpy(), local)
    np.testing.assert_array_equal(got_w.numpy(), np.where(local >= 0, w, 0))
    assert got_ids.dtype == torch.int32 and got_w.dtype == torch.float32
    with pytest.raises(ValueError, match="no_combine=True"):
        local_moe.apply(
            layer,
            x,
            torch.from_numpy(w),
            torch.from_numpy(ids),
            activation="silu",
            swiglu_limit=10.0,
            no_combine=True,
        )
    with pytest.raises(ValueError, match="SwiGLU"):
        local_moe.apply(
            layer,
            x,
            torch.from_numpy(w),
            torch.from_numpy(ids),
            activation="silu",
            swiglu_limit=None,
            no_combine=False,
        )


@pytest.mark.parametrize(
    "live_rows,bound,want_real",
    [(True, 3, 3), (True, None, T), (False, 3, T), (True, 0, 0)],
)
def test_apply_routes_only_rows_before_the_moe_bound(
    monkeypatch, live_rows, bound, want_real
):
    """SGLANG_TPU_DSV41_LOCAL_EXPERT_LIVE_ROWS: rows at or past the forward's MoE padded-row
    bound pick no expert (id -1, weight 0); rows before it are unchanged."""
    import sglang.srt.runtime_context as rc
    from sglang.srt.model_executor import forward_context as fc
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.moe import ep_rank

    monkeypatch.setattr(rc, "get_parallel", lambda: SimpleNamespace(moe_ep_rank=2))
    monkeypatch.setattr(ep_rank, "traced_moe_ep_rank", lambda: None)
    seen = {}

    def op(*args):
        seen["args"] = args
        return args[0]

    monkeypatch.setattr(local_moe, "_get_op", lambda g, logical: op)
    layer = _Module(_layer())
    setattr(layer, local_moe._KEY_ATTR, (G, 768))
    for name in (local_moe.W1, local_moe.W2, local_moe.W1_SCALE, local_moe.W2_SCALE):
        layer.register_buffer(name, torch.zeros(1), persistent=False)
    ids, w, local = _routing(ep_rank=2)
    ctx = fc.ForwardContext(
        attn_backend=None,
        moe_num_token_non_padded=lambda: (
            None if bound is None else torch.tensor([bound], dtype=torch.int32)
        ),
    )
    with (
        tpu_envs.SGLANG_TPU_DSV41_LOCAL_EXPERT_MOE.override(True),
        tpu_envs.SGLANG_TPU_DSV41_LOCAL_EXPERT_LIVE_ROWS.override(live_rows),
        fc.forward_context(ctx),
    ):
        local_moe.apply(
            layer,
            torch.zeros((T, H), dtype=torch.bfloat16),
            torch.from_numpy(w),
            torch.from_numpy(ids),
            activation="silu",
            swiglu_limit=10.0,
            no_combine=False,
        )
    got_ids, got_w = (a.numpy() for a in seen["args"][-2:])
    real = np.arange(T)[:, None] < want_real
    np.testing.assert_array_equal(got_ids, np.where(real, local, -1))
    np.testing.assert_array_equal(got_w, np.where(real & (local >= 0), w, 0))


def test_push_nowhere_slots_read_their_rows_first_routed_arrival():
    """A nowhere slot of a routed row has no arrival row of its own; one it
    reads unwritten may hold NaN, and 0 * NaN poisons the row's sum."""
    import dsv41_fused_ep_reference as ref

    try:
        ref.import_fused_moe_v2(isolated=True)
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"fused_moe_v2 does not import here: {exc!r}")
    from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import layer_k512

    e_total = 8
    ids = jnp.asarray([[e_total, 3, e_total], [5, e_total, 2], [e_total] * 3])
    pos = jnp.asarray([[90, 11, 91], [20, 92, 21], [93, 94, 95]])
    mirror = pos + 1000
    got_pos, got_mirror = layer_k512._nowhere_slots_read_a_routed_row(
        pos, mirror, ids, e_total
    )
    # A padding row (all nowhere) is zeroed after the combine whatever it reads.
    want = [[11, 11, 11], [20, 20, 21], [93, 93, 93]]
    np.testing.assert_array_equal(np.asarray(got_pos), want)
    np.testing.assert_array_equal(np.asarray(got_mirror), np.asarray(want) + 1000)


@pytest.mark.parametrize("max_rows,uses_loop", [(0, False), (T, True), (T - 1, False)])
def test_expert_loop_takes_batches_up_to_its_row_bound(
    monkeypatch, max_rows, uses_loop
):
    """SGLANG_TPU_DSV41_LOCAL_EXPERT_LOOP_MAX_ROWS routes a batch of at most that
    many rows to the expert loop (rows padded to whole sublane tiles, sliced
    back) and every other batch to the push op."""
    import dsv41_fused_ep_reference as ref

    from sglang_tpu.envs import envs as tpu_envs

    try:
        ref.import_fused_moe_v2(isolated=True)
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"fused_moe_v2 does not import here: {exc!r}")
    from sglang_tpu.models.deepseek_v41 import local_expert_loop

    mats, calls, built = _expert_mats(), [], []
    monkeypatch.setattr(local_moe, "_MOE_FACTORY", _reference_factory(mats, calls))

    def fake_loop(**kw):
        built.append(kw)
        assert (
            kw["rows"] % local_moe.LOOP_ROW_ALIGN == 0 and kw["logical_inter"] == 1280
        )

        def loop(x, ids, w, *weights):
            y = jnp.einsum("th,tkhj->tkj", x, jnp.asarray(mats)[jnp.maximum(ids, 0)])
            return (jnp.where(ids >= 0, w, 0.0)[:, :, None] * y).sum(axis=1)

        return loop

    monkeypatch.setattr(local_expert_loop, "build_expert_loop", fake_loop)
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("ep",))
    with tpu_envs.SGLANG_TPU_DSV41_LOCAL_EXPERT_LOOP_MAX_ROWS.override(max_rows):
        fn, _, _ = local_moe._make_jax_fn(mesh, G, 1280)
    x = np.random.default_rng(3).normal(0, 1, (T, H)).astype(np.float32)
    _, w, local = _routing(ep_rank=2)
    w2 = jnp.zeros((G, 1536, H))
    out = fn(
        jnp.asarray(x),
        None,
        w2,
        None,
        None,
        jnp.asarray(local),
        jnp.asarray(w),
    )
    assert bool(built) == uses_loop
    assert out.shape == (T, H)
    np.testing.assert_allclose(
        np.asarray(out), _reference(x, local, w, mats), rtol=1e-4, atol=1e-4
    )


def test_expert_loop_row_bound_is_checked():
    from sglang_tpu.envs import envs as tpu_envs

    for bad in (-1, local_moe.LOOP_MAX_ROWS_CAP + 1):
        with tpu_envs.SGLANG_TPU_DSV41_LOCAL_EXPERT_LOOP_MAX_ROWS.override(bad):
            with pytest.raises(ValueError, match="EXPERT_LOOP_MAX_ROWS"):
                local_moe._loop_max_rows()


def test_op_body_takes_the_draft_top3(monkeypatch):
    """The DSpark draft MoE routes top-3 through the same op as the target's
    top-6: each top-k traces its own push op (top-k is in its shapes)."""
    mats, calls = _expert_mats(), []
    monkeypatch.setattr(local_moe, "_MOE_FACTORY", _reference_factory(mats, calls))
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("ep",))
    fn, _, _ = local_moe._make_jax_fn(mesh, G, 1280)
    x = np.random.default_rng(4).normal(0, 1, (T, H)).astype(np.float32)
    _, w, local = _routing(ep_rank=1)
    for k in (K, 3):
        out = fn(
            jnp.asarray(x),
            *(None,) * 4,
            jnp.asarray(local[:, :k]),
            jnp.asarray(w[:, :k]),
        )
        want = _reference(x, np.where(np.arange(K) < k, local, -1), w, mats)
        np.testing.assert_allclose(np.asarray(out), want, rtol=1e-5, atol=1e-5)
    assert len(calls) == 2
