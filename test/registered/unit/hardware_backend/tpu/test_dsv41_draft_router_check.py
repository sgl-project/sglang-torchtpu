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

    monkeypatch.setattr(rc, "HOLDER", SimpleNamespace(stats=None))
    monkeypatch.setattr(rc, "_LAYERS", [])
    monkeypatch.setattr(
        rc,
        "_STATE",
        {
            "rank": 0,
            "reads": 0,
            "done": False,
            "listed": False,
            "last": {},
            "device": None,
        },
    )
    monkeypatch.setattr(rc, "_DRAFT_MODELS", set())
    raw = getattr(topk_module.biased_topk_impl, "_torchdynamo_orig_callable", None)
    if raw is not None:
        monkeypatch.setattr(topk_module, "biased_topk_impl", raw)


def _logits():
    """Rows: the review's near tie (A 0.7421875 + 1e-3 vs B 0.75), random rows,
    one exact tie at the last slot (experts 4 and 5), and the forward's 12 rows;
    10 are live (num_real), 2 are padding, plus 4 push-padding op rows."""
    rng = np.random.default_rng(0)
    x = rng.normal(0, 2, (12, E)).astype(np.float32)
    x[0] = [4.0, 3.0, 0.7421875, 0.75, -4, -4, -4, -4]
    x[1] = [4.0, 3.0, -4, -4, 1.0, 1.0, -4, -4]
    x = np.array(jnp.asarray(x, jnp.bfloat16).astype(jnp.float32))
    bias = np.zeros(E, np.float32)
    bias[2] = 0.001
    return torch.from_numpy(x), torch.from_numpy(bias)


LIVE, OP_ROWS = 10, 16


def _live():
    return torch.arange(OP_ROWS) < LIVE


def _padded(logits):
    return torch.nn.functional.pad(
        logits, (0, 0, 0, OP_ROWS - logits.shape[0]), value=float("-inf")
    )


def _op_form(ids, w):
    """Routing for every op row: non-live rows the sentinel E and zero weights."""
    live = _live()[:, None]
    ids = torch.nn.functional.pad(ids, (0, 0, 0, OP_ROWS - ids.shape[0]))
    w = torch.nn.functional.pad(w, (0, 0, 0, OP_ROWS - w.shape[0]))
    return torch.where(live, ids.to(torch.int32), E), torch.where(live, w, 0.0)


def _default_routing(logits, bias):
    """The CPU default router's routing in the op's form."""
    from sglang.srt.layers.moe import topk as topk_module

    b = logits.to(torch.bfloat16)
    w, ids = topk_module.biased_topk_impl(
        b, b, bias, TOPK, True, scoring_func="sqrtsoftplus"
    )
    return _op_form(ids, w.to(torch.bfloat16).float())


def _matched_routing(logits, bias):
    """The matched op's router (layer_k512.bq_router_scores: BF16 through exp),
    selection, renormalization and BF16 weights, as select_local runs them."""
    scores = layer_k512.bq_router_scores(jnp.asarray(logits.numpy()), "sqrtsoftplus")
    _, ids = jax.lax.top_k(scores + jnp.asarray(bias.numpy()), TOPK)
    w = jnp.take_along_axis(scores, ids, axis=-1)
    w = layer_k512.bf16_round(w / (w.sum(-1, keepdims=True) + 1e-20))
    return _op_form(torch.from_numpy(np.asarray(ids)), torch.from_numpy(np.asarray(w)))


def _stats(logits, bias, ids, w, live=None):
    got = rc.compare(
        _padded(logits), bias, ids, w, _live() if live is None else live,
        topk=TOPK, renormalize=True,
    )  # fmt: skip
    return dict(zip(rc.FIELDS, got.tolist()))


def test_compare_counts_exact_ties_and_mismatches():
    logits, bias = _logits()
    ids, w = _default_routing(logits, bias)
    assert _stats(logits, bias, ids, w) == dict(
        calls=1, rows=LIVE, exact=LIVE, ties=0, mismatch=0
    )
    # A swap at the boundary (4 <-> 5, equal scores), weights recomputed for
    # the swapped set (equal here): a true tie.
    tied = ids.clone()
    tied[1] = torch.where(tied[1] == 4, 5, torch.where(tied[1] == 5, 4, tied[1]))
    assert _stats(logits, bias, tied, w)["ties"] == 1
    # A weight one BF16 step off: a mismatch.
    off = w.clone()
    off[5, 0] = torch.tensor(off[5, 0].item()).to(torch.bfloat16).float() * 1.01
    got = _stats(logits, bias, ids, off)
    assert got["mismatch"] == 1 and got["exact"] == LIVE - 1
    # A padding row (forward padding or push padding) that routes somewhere.
    for row in (11, 14):
        pad = ids.clone()
        pad[row, 0] = 0
        assert _stats(logits, bias, pad, w)["mismatch"] == 1


@pytest.mark.parametrize("corruption", ["same_ids_zero_w", "drop_higher", "sentinel"])
def test_boundary_tie_rows_do_not_hide_corruption(corruption):
    """The review's corruptions of the tied row all count as mismatches."""
    logits, bias = _logits()
    ids, w = _default_routing(logits, bias)
    bad_ids, bad_w = ids.clone(), w.clone()
    if corruption == "same_ids_zero_w":
        bad_ids[1] = bad_ids[1, 0]
        bad_w[1] = 0.0
    elif corruption == "drop_higher":
        higher = int((ids[1] == 0).nonzero()[0, 0])  # expert 0 scores highest
        bad_ids[1, higher] = 6 if 6 not in ids[1].tolist() else 7
    else:
        bad_ids[1] = E
        bad_w[1] = 0.0
    got = _stats(logits, bias, bad_ids, bad_w)
    assert got["mismatch"] == 1 and got["ties"] == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_padding_weights_must_be_positive_zero(dtype):
    """Non-live rows carry +0 weights bitwise, as the op writes them; -0 (equal
    to 0 as a float) on a forward-padding or push-padding row is a mismatch."""
    logits, bias = _logits()
    ids, w = _default_routing(logits, bias)
    w = w.to(dtype)
    assert _stats(logits, bias, ids, w)["mismatch"] == 0
    for row in (11, 14):
        neg = w.clone()
        neg[row, 1] = -0.0
        assert bool(neg[row, 1] == 0)
        got = _stats(logits, bias, ids, neg)
        assert got["mismatch"] == 1 and got["exact"] == LIVE


def test_live_row_routed_nowhere_is_a_mismatch():
    """Live rows come from the device row count, so a live row returned as
    padding (sentinel, zero weights) is a mismatch, not padding."""
    logits, bias = _logits()
    ids, w = _default_routing(logits, bias)
    ids[3], w[3] = E, 0.0
    assert _stats(logits, bias, ids, w)["mismatch"] == 1


def test_compare_detects_a_router_precision_difference():
    """The matched router (BF16 exp before log1p) against torch's CPU router
    (f32 inside softplus) on the review's near tie: the check reports it."""
    logits, bias = _logits()
    ids, w = _matched_routing(logits, bias)
    assert sorted(ids[0].tolist()) == [0, 1, 2]
    fb_ids, _ = _default_routing(logits, bias)
    assert sorted(fb_ids[0].tolist()) == [0, 1, 3]
    got = _stats(logits, bias, ids, w)
    assert got["mismatch"] >= 1 and got["exact"] + got["ties"] + got["mismatch"] == LIVE


class _Moe(torch.nn.Module):
    def __init__(self, bias, layer_id=7):
        super().__init__()
        self.layer_id = layer_id
        self.gate = SimpleNamespace(e_score_correction_bias=bias)
        self.config = SimpleNamespace(num_experts_per_tok=TOPK, norm_topk_prob=True)


# Where each warmup mode ends: asynchronous warmups join in WarmupQueue.wait;
# with SGLANG_DIRECT_COMPILE_ASYNC=0 there is no queue, and both modes end in
# Scheduler.init_all_cuda_graphs.
WARMUP_END = {
    "async": "sglang_tpu.compilation.warmup_queue.WarmupQueue.wait",
    "sync": "sglang.srt.managers.scheduler.Scheduler.init_all_cuda_graphs",
}


@pytest.mark.parametrize("mode", sorted(WARMUP_END))
def test_warmups_are_not_counted_and_lines_parse(monkeypatch, caplog, mode):
    """N = 1: the warmup's call is discarded by the re-arm the registered hook
    runs where that warmup mode ends, and the one line and the summary report
    the served call alone."""
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED", "1")
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK", "1")
    logits, bias = _logits()
    moe = _Moe(bias)
    model = torch.nn.Module()
    model.moe = moe
    rc.attach(moe, ep_rank=2, device="cpu")
    rc.register_model(model)
    num_real = torch.tensor(LIVE, dtype=torch.int32)
    ids, w = _matched_routing(logits, bias)
    good_ids, good_w = _default_routing(logits, bias)
    # Warmup: a wrong routing (all mismatches), then the warmup queue finishes.
    rc.record(moe, logits, torch.full_like(ids, E), torch.zeros_like(w), num_real)
    assert rc.HOLDER.stats[0, 4] == LIVE
    (hook,) = [fn for t, fn, _ in rc.hook_specs() if t == WARMUP_END[mode]]
    hook(None, object())
    assert not rc.HOLDER.stats.any()
    runner = SimpleNamespace(model=model)
    caplog.set_level("INFO", rc.logger.name)
    rc.after_model_forward(None, SimpleNamespace(model=torch.nn.Module()))  # target
    rc.record(moe, logits, good_ids, good_w, num_real)  # served
    rc.record(moe, logits, ids, w, num_real)  # past N: not counted
    rc.after_model_forward(None, runner)
    rc.after_model_forward(None, runner)  # done: no more reads
    assert rc._STATE["reads"] == 1 and rc._STATE["done"]
    lines = [r.getMessage() for r in caplog.records]
    (line,) = [rc.LINE_RE.match(x) for x in lines if "check layer" in x]
    assert (line["layer"], line["rank"], line["calls"], line["rows"]) == (
        "7",
        "2",
        "1",
        "10",
    )
    assert (line["exact"], line["ties"], line["mismatch"]) == ("10", "0", "0")
    (summary,) = [rc.SUMMARY_RE.match(x) for x in lines if "summary" in x]
    assert summary["calls"] == "1" and summary["mismatch"] == "0"


def test_startup_needs_skip_server_warmup(monkeypatch):
    """The HTTP startup and custom warmup requests run the served path, so the
    check refuses to start without --skip-server-warmup or with --warmups; off,
    nothing is checked."""
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK", "1")
    with pytest.raises(ValueError, match="needs --skip-server-warmup"):
        rc.check_server_args(SimpleNamespace(skip_server_warmup=False))
    rc.check_server_args(SimpleNamespace(skip_server_warmup=True))
    rc.check_server_args(SimpleNamespace(skip_server_warmup=True, warmups=None))
    rc.check_server_args(SimpleNamespace(skip_server_warmup=True, warmups=""))
    # Custom warmups also send generate requests before ready.
    with pytest.raises(ValueError, match="refuses --warmups=voice_chat"):
        rc.check_server_args(
            SimpleNamespace(skip_server_warmup=True, warmups="voice_chat")
        )
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK", "0")
    rc.check_server_args(SimpleNamespace(skip_server_warmup=False))
    rc.check_server_args(SimpleNamespace(skip_server_warmup=False, warmups="a"))


def test_attach_after_the_pool_listed_is_refused(monkeypatch):
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK", "2")
    bias = torch.zeros(E)
    rc.attach(_Moe(bias), ep_rank=0, device="cpu")
    pool = SimpleNamespace()
    rc.bind_pool(pool)
    assert rc.state_slots(pool) == [(rc.HOLDER, "stats", None)]
    assert rc.state_slots(SimpleNamespace()) == []  # an unbound (target) pool
    with pytest.raises(RuntimeError, match="after the draft KV pool listed"):
        rc.attach(_Moe(bias, 8), ep_rank=0, device="cpu")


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
    targets = {t for t, _, _ in rc.hook_specs()}
    assert targets == {
        "sglang.srt.model_executor.model_runner.ModelRunner.forward",
        "sglang_tpu.compilation.warmup_queue.WarmupQueue.wait",
        "sglang.srt.managers.scheduler.Scheduler.init_all_cuda_graphs",
    }


@pytest.mark.parametrize("pad", [0, 8])
def test_forward_off_unchanged_on_feeds_the_whole_routing(monkeypatch, pad):
    """Off: the op output is returned as is and record is never called. On: the
    whole routing (push padding rows included) reaches record with the unmasked
    logits and the device row count."""
    base = dict(
        expert_format=fe.EXPERT_FORMAT_K512_BQ,
        dispatch=fe.DISPATCH_PUSH,
        shared_limit=10.0,
    )
    off = op_mod._op_key(8, 3, True, 1.5, 2304, matched=(5120, 512, 8), **base)
    on = op_mod._op_key(8, 3, True, 1.5, 2304, matched=(5120, 512, 8, 1), **base)
    assert off[13] == (5120, 512, 8) and on[13] == (5120, 512, 8, 1)
    assert op_mod._op_name(*on) == op_mod._op_name(*off) + "_rc"
    recorded = []
    monkeypatch.setattr(rc, "record", lambda *a: recorded.append(a))
    t = 40
    num_real = torch.tensor(33)
    raw = torch.randn(t, E)
    moe = SimpleNamespace(
        **{
            op_mod._KEY_ATTR: off,
            op_mod._DRAFT_ATTR: True,
            op_mod._LARGE_KEY_ATTR: None,
        },
        layer_id=1,
        gate=lambda h: raw.to(torch.bfloat16),
    )
    monkeypatch.setattr(op_mod, "check_equal_dp_rows", lambda *a: None)
    monkeypatch.setattr(op_mod, "draft_live_rows", lambda fb: num_real)
    monkeypatch.setattr(op_mod, "_log_draft_forward_once", lambda *a, **k: None)
    monkeypatch.setattr(op_mod, "push_pad_rows", lambda n, key, **k: n + pad)
    h = torch.randn(t, 16)

    def fake_apply(m, hs, g, *, key):
        out = hs * 2
        if not op_mod.key_checks_router(key[13]):
            return out
        rows = hs.shape[0]
        return out, torch.zeros(rows, 3, dtype=torch.int32), torch.zeros(rows, 3)

    monkeypatch.setattr(op_mod, "apply_fused_ep", fake_apply)
    out = op_mod.forward_fused_ep_moe(moe, h, SimpleNamespace())
    assert torch.equal(out, h * 2) and not recorded
    setattr(moe, op_mod._KEY_ATTR, on)
    out = op_mod.forward_fused_ep_moe(moe, h, SimpleNamespace())
    assert torch.equal(out, h * 2)
    ((_, logits, ids, weights, live_count),) = recorded
    assert ids.shape == weights.shape == (t + pad, 3)
    assert torch.equal(logits, raw.to(torch.bfloat16).float())  # unmasked
    assert live_count is num_real


def _pool(tensor):
    from sglang_tpu.models.deepseek_v41 import memory_pool

    pool = memory_pool.DSV41TPUTokenToKVPool.__new__(memory_pool.DSV41TPUTokenToKVPool)
    swa = SimpleNamespace(kv_buffer=[tensor])
    pool._swa_storage = lambda: swa
    pool.kv_pools, pool.index_pools = {}, {}
    pool.compress_state_pools, pool.indexer_compress_state_pools = (), ()
    return pool


def test_counters_ride_the_draft_pool_only(monkeypatch):
    """The counters are a state slot of the bound draft pool only, so the
    WRITER_IN_TAIL program (target pool + draft pool, compile_policy's
    _WriterKVPool) donates them once; listed by both pools, it refuses."""
    from sglang_tpu.models.deepseek_v41.compile_policy import _WriterKVPool

    target, draft = _pool(torch.zeros(4)), _pool(torch.zeros(4))
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK", "0")
    rc.attach(_Moe(torch.zeros(E)), ep_rank=0, device="cpu")
    assert len(draft._state_slots()) == 1  # off: no counters anywhere
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK", "2")
    rc.bind_pool(draft)
    assert len(target._state_slots()) == 1 and len(draft._state_slots()) == 2
    state = _WriterKVPool(primary=target, draft_pool=draft).get_state()
    assert len(state) == 3 and state[-1] is rc.HOLDER.stats
    rc.bind_pool(target)  # what listing them in every pool amounts to
    with pytest.raises(ValueError, match="cannot donate one tensor twice"):
        _WriterKVPool(primary=target, draft_pool=draft).get_state()


def _torch_tpu_pallas_py():
    """torch_tpu's pallas.py (the schema conversion of cpu_export_jax_op), from
    the installed wheel or TORCH_TPU_PALLAS_PY, without importing torch_tpu
    (which needs a TPU runtime)."""
    import importlib.util
    import pathlib

    path = os.environ.get("TORCH_TPU_PALLAS_PY")
    if not path:
        try:
            spec = importlib.util.find_spec("torch_tpu")
        except ValueError:  # this file's stand-in module (no spec)
            spec = None
        if spec is not None and spec.submodule_search_locations:
            path = str(
                pathlib.Path(list(spec.submodule_search_locations)[0])
                / "_internal/pallas/pallas.py"
            )
    if not path or not os.path.exists(path):
        pytest.skip("torch_tpu's pallas.py is not available")
    return path


class _Any(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)

        def deco(*a, **k):
            if len(a) == 1 and callable(a[0]) and not k:
                return a[0]
            return lambda f: f

        return deco


def _load_pallas(path):
    """Load pallas.py with its runtime-only imports stubbed (device backends,
    the .so); the signature and schema conversion are the real code."""
    import importlib.util

    names = [
        "torch_tpu", "torch_tpu._internal", "torch_tpu._internal.device",
        "torch_tpu._internal.device._device_ops_backend", "torch_tpu._internal.distributed",
        "torch_tpu._internal.distributed.device_mesh", "torch_tpu._internal.pallas",
        "torch_tpu._internal.pallas._compat", "torch_tpu._internal.pallas.tpu_torch_pallas",
        "torch_tpu._internal.pallas._mock_device", "torch_tpu._internal.utils",
        "torch_tpu._internal.utils.annotations",
    ]  # fmt: skip
    for optional in ("absl", "frozendict"):
        try:
            __import__(optional)
        except ImportError:
            names += [optional] + (["absl.logging"] if optional == "absl" else [])
    saved = {n: sys.modules.get(n) for n in names}
    for n in names:
        sys.modules[n] = _Any(n)
    for n in names:
        if "." in n:
            parent, child = n.rsplit(".", 1)
            setattr(sys.modules[parent], child, sys.modules[n])
    sys.modules["torch_tpu._internal.pallas._mock_device"]._PallasDevice = object
    if "frozendict" in names:
        sys.modules["frozendict"].frozendict = dict
    try:
        spec = importlib.util.spec_from_file_location("_tt_pallas_schema", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        for n, m in saved.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m
    return mod


@pytest.mark.parametrize("checked", [False, True])
def test_custom_op_schema_through_torch_registration(checked):
    """The exported matched op's TorchTPU custom-op schema, derived by torch_tpu's
    own signature conversion and registered with torch.library: three Tensors
    for the router-checked op (its first call returns three), one otherwise.
    The device execution is a stand-in returning the outputs the op declares."""
    import inspect

    pallas = _load_pallas(_torch_tpu_pallas_py())
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:1]), ("ep",))
    matched = (5120, 512, 8, 1) if checked else (5120, 512, 8)
    fn, _, out_specs = op_mod._make_jax_fn(
        mesh, 1, TOPK, True, 1.5, 2304, "ep",
        expert_format=fe.EXPERT_FORMAT_K512_BQ, dispatch=fe.DISPATCH_PUSH,
        shared_limit=10.0, matched=matched,
    )  # fmt: skip
    sig = inspect.signature(fn, eval_str=True)
    torch_sig = pallas._get_torch_signature(sig)
    n_out = len(out_specs)
    assert n_out == (3 if checked else 1)

    def device_standin(*args):
        x = args[0]
        outs = (
            x.clone(),
            torch.zeros(x.shape[0], TOPK, dtype=torch.int32),
            torch.zeros(x.shape[0], TOPK),
        )
        return outs if checked else outs[0]

    device_standin.__signature__ = torch_sig
    name = f"dsv41_rc_schema_test::op_{int(checked)}"
    op = torch.library.custom_op(name, device_standin, mutates_args=())
    schema = str(op._opoverload._schema)
    assert schema.endswith("-> (Tensor, Tensor, Tensor)" if checked else "-> Tensor")
    args = [torch.zeros(4, 8)] + [torch.zeros(1)] * (len(torch_sig.parameters) - 1)
    out = op(*args)
    assert (len(out) == 3) if checked else isinstance(out, torch.Tensor)


def _bias_tie(logits):
    """Row 2: experts 2 and 3 tie exactly on the biased score although their
    unbiased scores differ (bias = the difference), behind experts 0 and 1."""
    logits = logits.clone()
    logits[2] = torch.tensor([4.0, 3.0, 0.5, 1.0, -4, -4, -4, -4])
    b = logits[2:3].to(torch.bfloat16)
    s = torch.nn.functional.softplus(b).sqrt().float()[0]
    bias = torch.zeros(E)
    bias[2] = s[3] - s[2]
    assert s[2] != s[3] and s[2] + bias[2] == s[3]
    return logits, bias


def _route_with(logits, bias, choose, renormalize):
    """Routing in the op's form for an explicit id set per row (default router's
    scores, BF16 weights normalized or not)."""
    b = logits.to(torch.bfloat16)
    scores = torch.nn.functional.softplus(b).sqrt()
    ids = torch.tensor(choose, dtype=torch.int64)
    g = torch.gather(scores, 1, ids)
    if renormalize:
        g = g / (g.sum(-1, keepdim=True, dtype=torch.float32) + 1e-20)
    return _op_form(ids, g.to(torch.bfloat16).float())


def test_bias_tie_with_different_unbiased_scores_recomputes_all_weights():
    """A correction-bias tie whose experts' unbiased scores differ changes the
    renormalization: the swapped set is a tie only with ALL k weights
    recomputed for it; the default set's weights on the swapped ids mismatch."""
    logits, _ = _logits()
    logits, bias = _bias_tie(logits)
    fb_ids, fb_w = _default_routing(logits, bias)
    chosen = sorted(fb_ids[2].tolist())
    other = 3 if 2 in chosen else 2
    swapped = [x if x not in (2, 3) else other for x in chosen]
    rows = [sorted(r.tolist()) for r in fb_ids[:LIVE]]
    rows += [[0, 1, 2]] * (logits.shape[0] - LIVE)  # non-live: masked to (E, 0)
    rows[2] = swapped
    ids, w = _route_with(logits, bias, rows, True)
    got = _stats(logits, bias, ids, w)
    assert got["ties"] == 1 and got["mismatch"] == 0
    stale = w.clone()
    stale[2] = fb_w[2]  # the default set's weights (other denominator)
    got = _stats(logits, bias, ids, stale)
    assert got["mismatch"] == 1 and got["ties"] == 0


def test_normalization_follows_the_layer_config():
    """norm_topk_prob=False: unnormalized weights are exact and a boundary swap
    a tie; normalized weights mismatch. The configured value is read from the
    layer's TopK config (as the default router runs) before the model config."""
    from sglang.srt.layers.moe import topk as topk_module

    logits, bias = _logits()
    b = logits.to(torch.bfloat16)
    w, ids = topk_module.biased_topk_impl(
        b, b, bias, TOPK, False, scoring_func="sqrtsoftplus"
    )
    ids, w = _op_form(ids, w.to(torch.bfloat16).float())
    live = _live()

    def stats(i, ww, renorm):
        got = rc.compare(
            _padded(logits), bias, i, ww, live, topk=TOPK, renormalize=renorm
        )
        return dict(zip(rc.FIELDS, got.tolist()))

    assert stats(ids, w, False)["exact"] == LIVE
    tied = ids.clone()
    tied[1] = torch.where(tied[1] == 4, 5, torch.where(tied[1] == 5, 4, tied[1]))
    assert stats(tied, w, False)["ties"] == 1
    n_ids, n_w = _default_routing(logits, bias)  # normalized weights
    assert stats(n_ids, n_w, False)["mismatch"] == LIVE  # normalized: wrong here
    assert stats(n_ids, n_w, True)["exact"] == LIVE
    moe = _Moe(bias)
    moe.config.norm_topk_prob = True
    moe.topk = SimpleNamespace(topk_config=SimpleNamespace(renormalize=False))
    assert rc._renormalize(moe) is False
    del moe.topk
    assert rc._renormalize(moe) is True


def test_draft_pool_bound_after_allocation(monkeypatch):
    """The real TpuDsparkDraftWorker constructor and allocation order (model load
    stubbed): the constructor runs before the draft KV pool exists, so nothing
    reads it there; alloc_memory_pool binds the pool, with the check on only.
    Off, draft_router_check is never touched."""
    import contextlib

    from sglang.srt.configs.draft_parallel import DraftTPExecution
    from sglang_tpu.experimental.speculative import draft_worker as dw
    from sglang_tpu.experimental.speculative.dspark import dspark_draft_worker as dsw

    class FakeDraftModel:
        gamma, sample_from_anchor = 4, False

    class FakeRunner:
        """ModelRunner after construction: no token_to_kv_pool until allocated."""

        def __init__(self, **kwargs):
            self.model = FakeDraftModel()
            self.model_config = SimpleNamespace(hf_config=None)

        def alloc_memory_pool(self, config):
            self.token_to_kv_pool = SimpleNamespace()

    monkeypatch.setattr(dw, "ModelRunner", FakeRunner)
    monkeypatch.setattr(
        dw.ModelConfig, "from_server_args", staticmethod(lambda *a, **k: None)
    )
    monkeypatch.setattr(dw, "resolve_draft_parallel_layout", lambda spec: None)
    monkeypatch.setattr(dw, "get_spec", lambda: SimpleNamespace(
        speculative_draft_model_path=None, speculative_draft_model_revision=None))  # fmt: skip
    monkeypatch.setattr(
        dw, "get_schedule", lambda: SimpleNamespace(mem_fraction_static=0.5)
    )
    monkeypatch.setattr(dw.TpuDraftWorker, "draft_context", contextlib.nullcontext)
    monkeypatch.setattr(dsw, "DSparkDraftModel", FakeDraftModel)
    monkeypatch.setattr(
        dsw, "get_spec", lambda: SimpleNamespace(speculative_num_draft_tokens=5)
    )
    monkeypatch.setattr(
        dsw,
        "resolve_runtime_config",
        lambda **k: SimpleNamespace(gamma=4, mask_token_id=1),
    )
    monkeypatch.setattr(dsw, "_attach_target_vocab", lambda **k: None)
    monkeypatch.setattr(
        dsw.TpuDsparkDraftWorker, "_draft_tp_execution",
        lambda self: DraftTPExecution.SINGLE_GROUP,
    )  # fmt: skip
    target = SimpleNamespace(
        server_args=SimpleNamespace(skip_server_warmup=False),
        model_config=SimpleNamespace(
            context_len=64, vocab_size=128, hf_text_config=None
        ),
        model=torch.nn.Module(),
    )
    alloc = dict(memory_pool_config=None, req_to_token_pool=object(),
                 token_to_kv_pool_allocator=object())  # fmt: skip
    # Off: the constructor and the allocation never reach the check (server
    # warmup on is fine).
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK", "0")
    touched = []
    monkeypatch.setattr(rc, "bind_pool", lambda pool: touched.append(pool))
    worker = dsw.TpuDsparkDraftWorker(target)
    worker.alloc_memory_pool(**alloc)
    assert not touched
    monkeypatch.setattr(rc, "bind_pool", _real_bind_pool)
    # On: bound at allocation, after the constructor. (The engagement checks the
    # matched mode turns on need a real draft model; not what this checks.)
    from sglang_tpu.models.deepseek_v41 import draft_default_paths

    monkeypatch.setattr(draft_default_paths, "check_engaged", lambda model: None)
    monkeypatch.setattr(op_mod, "check_draft_fused_ep_engaged", lambda model: None)
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED", "1")
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK", "1")
    rc.attach(_Moe(torch.zeros(E)), ep_rank=0, device="cpu")
    # The server's startup warmup would be counted: refused at construction.
    with pytest.raises(ValueError, match="needs --skip-server-warmup"):
        dsw.TpuDsparkDraftWorker(target)
    target.server_args.skip_server_warmup = True
    worker = dsw.TpuDsparkDraftWorker(target)
    assert not hasattr(worker.model_runner, "token_to_kv_pool")
    worker.alloc_memory_pool(**alloc)
    pool = worker.model_runner.token_to_kv_pool
    assert getattr(pool, rc.POOL_ATTR) is True
    assert rc.state_slots(pool) == [(rc.HOLDER, "stats", None)]


_real_bind_pool = rc.bind_pool


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
