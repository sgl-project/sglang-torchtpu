# SPDX-License-Identifier: Apache-2.0
"""CPU checks of SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK
(draft_router_check): the in-graph comparison of the matched op's routing with
the default router on the same logits, its stats buffer, the host log lines,
the startup check, and that the switch off changes nothing.

The default router here is torch's CPU biased_topk_impl (uncompiled). On CPU
torch's BF16 softplus computes inside in f32, unlike torch_tpu's BF16 exp ->
log1p lowering, so on the review's near-tie logits the matched router (BF16
through exp) and this CPU router pick different experts: exactly the kind of
difference the check exists to report on the served path.

    PYTHONPATH=<tree>/python:<tree> python -m pytest -q <this file>
"""

import os
import sys
import types
from types import SimpleNamespace

if "jax" not in sys.modules:
    os.environ["JAX_PLATFORMS"] = "cpu"
    if "device_count" not in os.environ.get("XLA_FLAGS", ""):
        os.environ["XLA_FLAGS"] = (
            os.environ.get("XLA_FLAGS", "")
            + " --xla_force_host_platform_device_count=8"
        ).strip()

import numpy as np
import pytest

try:
    from sglang.test.ci.ci_register import register_tpu_ci
except ImportError:  # minimal env without SGLang's runtime dependencies

    def register_tpu_ci(*_args, **_kwargs):
        return None


register_tpu_ci(est_time=30, suite="stage-a-test-tpu-unit", chips=1)

jax = pytest.importorskip("jax")
torch = pytest.importorskip("torch")


def _stub_torch_tpu():
    try:
        import torch_tpu._internal.pallas  # noqa: F401

        return
    except ImportError:
        pass
    for name in ("torch_tpu", "torch_tpu._internal", "torch_tpu._internal.pallas"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["torch_tpu._internal.pallas"].jax_op = None


_stub_torch_tpu()

import jax.numpy as jnp  # noqa: E402

from sglang_tpu.models.deepseek_v41 import draft_fused_ep_matched as mm  # noqa: E402
from sglang_tpu.models.deepseek_v41 import draft_router_check as rc  # noqa: E402
from sglang_tpu.models.deepseek_v41 import fused_ep as fe  # noqa: E402
from sglang_tpu.models.deepseek_v41 import fused_ep_op as op_mod  # noqa: E402
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import (  # noqa: E402
    layer_k512,
)

E, TOPK = 8, 3


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    """A clean check state, and torch's uncompiled CPU router."""
    from sglang.srt.layers.moe import topk as topk_module

    monkeypatch.setattr(rc, "HOLDER", SimpleNamespace(stats=[]))
    monkeypatch.setattr(rc, "_LAYERS", [])
    monkeypatch.setattr(
        rc,
        "_STATE",
        {"rank": 0, "reads": 0, "done": False, "listed": False, "last": {}},
    )
    monkeypatch.setattr(rc, "_DRAFT_MODELS", set())
    raw = getattr(topk_module.biased_topk_impl, "_torchdynamo_orig_callable", None)
    if raw is not None:
        monkeypatch.setattr(topk_module, "biased_topk_impl", raw)


def _logits():
    """Rows: the review's near tie (A 0.7421875 + 1e-3 vs B 0.75), random rows,
    one exact tie at the last slot, two padding rows."""
    rng = np.random.default_rng(0)
    x = rng.normal(0, 2, (12, E)).astype(np.float32)
    x[0] = [4.0, 3.0, 0.7421875, 0.75, -4, -4, -4, -4]
    x[1] = [4.0, 3.0, -4, -4, 1.0, 1.0, -4, -4]  # experts 4 and 5 tie exactly
    x = np.array(jnp.asarray(x, jnp.bfloat16).astype(jnp.float32))
    x[-2:] = -np.inf
    bias = np.zeros(E, np.float32)
    bias[2] = 0.001
    return torch.from_numpy(x), torch.from_numpy(bias)


def _default_routing(gating, bias):
    """The CPU default router's routing in the op's form (padding: E, 0)."""
    from sglang.srt.layers.moe import topk as topk_module

    logits = gating.to(torch.bfloat16)
    w, ids = topk_module.biased_topk_impl(
        logits, logits, bias, TOPK, True, scoring_func="sqrtsoftplus"
    )
    live = torch.isfinite(gating).any(-1, keepdim=True)
    w = torch.where(live, w.to(torch.bfloat16).float(), 0.0)
    ids = torch.where(live, ids.to(torch.int32), E)
    return ids, w


def _matched_routing(gating, bias):
    """The matched op's router (layer_k512.bq_router_scores: BF16 through exp),
    selection, renormalization and BF16 weights, as select_local runs them."""
    scores = layer_k512.bq_router_scores(jnp.asarray(gating.numpy()), "sqrtsoftplus")
    _, ids = jax.lax.top_k(scores + jnp.asarray(bias.numpy()), TOPK)
    w = jnp.take_along_axis(scores, ids, axis=-1)
    w = (w / (w.sum(-1, keepdims=True) + 1e-20)).astype(jnp.bfloat16)
    live = np.isfinite(gating.numpy()).any(-1, keepdims=True)
    w = np.where(live, np.asarray(w.astype(jnp.float32)), 0.0).astype(np.float32)
    ids = np.where(live, np.asarray(ids), E).astype(np.int32)
    return torch.from_numpy(ids), torch.from_numpy(w)


def _stats(**kw):
    return dict(zip(rc.FIELDS, rc.compare(**kw).tolist()))


def test_compare_counts_exact_ties_and_mismatches():
    gating, bias = _logits()
    ids, w = _default_routing(gating, bias)
    kw = dict(gating=gating, correction_bias=bias, topk=TOPK, renormalize=True)
    # The default router's own routing: every live row exact.
    assert _stats(ids=ids, weights=w, **kw) == dict(
        calls=1, rows=10, exact=10, ties=0, mismatch=0
    )
    # Swap the tied row's last pick (4 <-> 5): a true tie, not a mismatch.
    tied = ids.clone()
    tied[1] = torch.where(tied[1] == 4, 5, torch.where(tied[1] == 5, 4, tied[1]))
    assert _stats(ids=tied, weights=w, **kw)["ties"] == 1
    # A weight off by one BF16 step: a mismatch.
    off = w.clone()
    off[5, 0] = float(torch.tensor(off[5, 0].item()).to(torch.bfloat16).float() * 1.01)
    got = _stats(ids=ids, weights=off, **kw)
    assert got["mismatch"] == 1 and got["exact"] == 9
    # A padding row that routes somewhere: a mismatch.
    pad = ids.clone()
    pad[-1, 0] = 0
    assert _stats(ids=pad, weights=w, **kw)["mismatch"] == 1


def test_compare_detects_a_router_precision_difference():
    """The matched router (BF16 exp before log1p) against torch's CPU router
    (f32 inside softplus) on the review's near tie: the check reports it."""
    gating, bias = _logits()
    ids, w = _matched_routing(gating, bias)
    assert sorted(ids[0].tolist()) == [0, 1, 2]  # BF16 through exp picks A
    fb_ids, _ = _default_routing(gating, bias)
    assert sorted(fb_ids[0].tolist()) == [0, 1, 3]  # f32 inside softplus picks B
    got = _stats(
        gating=gating,
        correction_bias=bias,
        ids=ids,
        weights=w,
        topk=TOPK,
        renormalize=True,
    )
    assert got["mismatch"] >= 1 and got["exact"] + got["ties"] + got["mismatch"] == 10


class _Moe(torch.nn.Module):
    def __init__(self, bias, layer_id=7):
        super().__init__()
        self.layer_id = layer_id
        self.gate = SimpleNamespace(e_score_correction_bias=bias)
        self.config = SimpleNamespace(num_experts_per_tok=TOPK, norm_topk_prob=True)


def test_record_stops_at_n_and_logs_parseable_lines(monkeypatch, caplog):
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED", "1")
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK", "3")
    gating, bias = _logits()
    moe = _Moe(bias)
    model = torch.nn.Module()
    model.moe = moe
    rc.attach(moe, ep_rank=2, device="cpu")
    rc.register_model(model)
    assert rc.state_slots() == [(rc.HOLDER, "stats", 0)]
    with pytest.raises(RuntimeError, match="after the KV pool listed"):
        rc.attach(_Moe(bias, 8), ep_rank=2, device="cpu")
    ids, w = _matched_routing(gating, bias)
    runner = SimpleNamespace(model=model)
    other = SimpleNamespace(model=torch.nn.Module())
    caplog.set_level("INFO", rc.logger.name)
    for _ in range(5):
        rc.record(moe, gating, ids, w)
        rc.after_model_forward(None, other)  # a target forward: no read
        rc.after_model_forward(None, runner)
    calls, rows, exact, ties, mismatch = rc.HOLDER.stats[0].tolist()
    assert calls == 3 and rows == 30 and exact + ties + mismatch == 30
    assert rc._STATE["reads"] == 3 and rc._STATE["done"]
    lines = [r.getMessage() for r in caplog.records]
    parsed = [rc.LINE_RE.match(line) for line in lines if "check layer" in line]
    assert [m["calls"] for m in parsed] == ["1", "2", "3"]
    assert all(m["layer"] == "7" and m["rank"] == "2" for m in parsed)
    (summary,) = [rc.SUMMARY_RE.match(x) for x in lines if "summary" in x]
    assert summary["calls"] == "3" and summary["rows"] == "30"
    assert int(summary["mismatch"]) == mismatch >= 3  # the near-tie row each call


def test_startup_refuses_the_check_without_the_matched_mode(monkeypatch):
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK", "4")
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED", "0")
    with pytest.raises(
        ValueError, match="needs SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED=1"
    ):
        mm.check_env()
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK", "0")
    mm.check_env()
    assert rc.hook_specs() == []
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK", "4")
    assert len(rc.hook_specs()) == 1


def test_switch_off_keeps_the_op_key_and_forward(monkeypatch):
    """Off: the matched key, name and outputs are today's; on: one more key field,
    `_rc` in the name, and the forward feeds the routing to record()."""
    base = dict(
        expert_format=fe.EXPERT_FORMAT_K512_BQ,
        dispatch=fe.DISPATCH_PUSH,
        shared_limit=10.0,
    )
    off = op_mod._op_key(8, 3, True, 1.5, 2304, matched=(5120, 512, 8), **base)
    on = op_mod._op_key(8, 3, True, 1.5, 2304, matched=(5120, 512, 8, 1), **base)
    assert off[13] == (5120, 512, 8) and on[13] == (5120, 512, 8, 1)
    assert not op_mod.key_checks_router(off[13]) and op_mod.key_checks_router(on[13])
    assert op_mod._op_name(*on) == op_mod._op_name(*off) + "_rc"
    assert not op_mod._route_reason(off).endswith("router_check")
    # The forward: a plain op output is returned as is, without touching record.
    recorded = []
    monkeypatch.setattr(rc, "record", lambda *a: recorded.append(a))
    gating = torch.zeros(8, E)
    moe = SimpleNamespace(
        **{
            op_mod._KEY_ATTR: off,
            op_mod._DRAFT_ATTR: False,
            op_mod._LARGE_KEY_ATTR: None,
        },
        layer_id=1,
    )
    monkeypatch.setattr(op_mod, "check_equal_dp_rows", lambda *a: None)
    monkeypatch.setattr(op_mod, "real_row_count", lambda fb: None)
    monkeypatch.setattr(op_mod, "local_gating_logits", lambda m, h, n: gating)
    h = torch.randn(8, 16)
    monkeypatch.setattr(op_mod, "apply_fused_ep", lambda m, hs, g, *, key: hs * 2)
    out = op_mod.forward_fused_ep_moe(moe, h, SimpleNamespace())
    assert torch.equal(out, h * 2) and not recorded
    setattr(moe, op_mod._KEY_ATTR, on)
    ids, w = torch.zeros(8, 3, dtype=torch.int32), torch.zeros(8, 3)
    monkeypatch.setattr(
        op_mod, "apply_fused_ep", lambda m, hs, g, *, key: (hs * 2, ids, w)
    )
    out = op_mod.forward_fused_ep_moe(moe, h, SimpleNamespace())
    assert torch.equal(out, h * 2) and len(recorded) == 1
    assert recorded[0][1] is gating


def test_memory_pool_lists_the_buffers_only_when_on(monkeypatch):
    """The KV-pool state slots gain the stats buffers only with the switch on."""
    from sglang_tpu.models.deepseek_v41 import memory_pool

    pool = memory_pool.DSV41TPUTokenToKVPool.__new__(memory_pool.DSV41TPUTokenToKVPool)
    swa = SimpleNamespace(kv_buffer=[])
    pool._swa_storage = lambda: swa
    pool.kv_pools, pool.index_pools = {}, {}
    pool.compress_state_pools, pool.indexer_compress_state_pools = (), ()
    rc.HOLDER.stats.append(torch.zeros(5, dtype=torch.int32))
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK", "0")
    assert pool._state_slots() == [] and not rc._STATE["listed"]
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK", "2")
    assert pool._state_slots() == [(rc.HOLDER, "stats", 0)]
