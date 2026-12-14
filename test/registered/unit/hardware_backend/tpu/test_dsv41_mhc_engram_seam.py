"""SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM: the Engram-aware mHC seam.

- flag off: no hook, no op, no mark; the Engram gate hook never defers;
- routing through the real hooks (the layer loop's lines: the declined post,
  the Engram gate inside an Engram forward, state.with_residual): the post +
  Engram + pre call when the post is in the program, the Engram + pre call from
  a carried residual (the c256 split tail, via the identity post), the stock gate when the rows are
  not admitted;
- the kernel (Pallas interpret mode on the CPU) against the unfused chain,
  within tolerance, and against an f64 reference no worse than the unfused
  chain.
"""

import contextlib
import gc
import importlib
import sys
import weakref
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import hooks
from sglang_tpu.models.deepseek_v41.kernels.mhc import engram_seam_reference as ref
from sglang_tpu.models.deepseek_v41.kernels.mhc import shifted_post_pre_rms as kernel
from sglang_tpu.models.deepseek_v41.ops import mhc as seam_ops
from sglang_tpu.models.deepseek_v41.ops import mhc_engram_seam as seam

register_cpu_ci(est_time=600, suite="base-a-test-cpu")

ENV = tpu_envs.SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM.name
M, D = 4, 5120
CONSTS = dict(rms_eps=1e-6, hc_eps=1e-6, sinkhorn_iters=20, norm_eps=1e-6)
ENGRAM_EPS, CLAMP = 1e-6, 1e-6
IMAGE_TOKEN = 7


@contextlib.contextmanager
def _tpu7x_interpret():
    """The TPU7x kernel interpreted on the CPU (as test_dsv41_qa_chain)."""
    from jax.experimental.pallas import tpu as pltpu

    try:
        from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh
    except ImportError:
        AbstractDevice = None
    with contextlib.ExitStack() as stack:
        if AbstractDevice is not None:
            mesh = AbstractMesh(
                (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
            )
            stack.enter_context(jax.default_device(jax.devices("cpu")[0]))
            stack.enter_context(use_abstract_mesh(mesh))
            stack.enter_context(pltpu.force_tpu_interpret_mode(pltpu.InterpretParams()))
        else:
            from jax._src.pallas.mosaic import tpu_info

            info = tpu_info.get_tpu_info_for_chip(
                tpu_info.chip_version_from_device_kind("TPU7x"), 1
            )
            saved = pltpu.get_tpu_info, tpu_info.get_tpu_info
            pltpu.get_tpu_info = tpu_info.get_tpu_info = lambda: info
            stack.callback(
                lambda: (
                    setattr(pltpu, "get_tpu_info", saved[0])
                    or setattr(tpu_info, "get_tpu_info", saved[1])
                )
            )
            stack.enter_context(pltpu.force_tpu_interpret_mode())
        yield


# ---------------------------------------------------------------------------
# Flag off: inert
# ---------------------------------------------------------------------------


def test_flag_off_registers_nothing(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setattr(hooks, "_ENGRAM_SEAM", [False])
    assert hooks.engram_seam_hook_specs() == []
    assert hooks._ENGRAM_SEAM == [False]
    assert seam.hook_specs() == []


def test_flag_on_hooks(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    monkeypatch.setattr(hooks, "_ENGRAM_SEAM", [False])
    specs = {(t, f, k.name) for t, f, k in hooks.engram_seam_hook_specs()}
    assert hooks._ENGRAM_SEAM == [True]
    assert specs == {
        (
            "sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM.post_load_weights",
            seam.prepare_after_load,
            "AFTER",
        ),
        (
            "sglang.srt.models.deepseek_v4.DeepseekV4Model"
            "._forward_layers_hc_pre_from_prev",
            seam.tpu_dsv41_engram_seam_layer_loop,
            "AROUND",
        ),
        (
            "sglang.srt.layers.engram.Engram.forward",
            seam.tpu_dsv41_engram_seam_forward,
            "AROUND",
        ),
        (
            "sglang.srt.models.deepseek_v4_mhc.HcState.with_residual",
            seam.tpu_dsv41_engram_seam_with_residual,
            "AROUND",
        ),
    }
    for target, _, _ in specs:
        module, cls, attr = target.rsplit(".", 2)
        assert callable(getattr(getattr(importlib.import_module(module), cls), attr))


def test_hooked_signatures():
    """The hooks forward these arguments positionally."""
    import inspect

    from sglang.srt.layers import engram
    from sglang.srt.models import deepseek_v4_mhc as mhc

    assert list(inspect.signature(mhc.HcState.with_residual).parameters) == [
        "self",
        "residual",
    ]
    assert list(inspect.signature(engram.Engram.forward).parameters)[:3] == [
        "self",
        "x",
        "hash_ids",
    ]


def test_prepare_skips_cpu_and_nextn_models(monkeypatch):
    monkeypatch.setattr(seam, "register_ops", lambda: pytest.fail("must not bind"))
    seam.prepare_after_load(None, torch.nn.Linear(2, 2))
    # NextN (DeepseekV4ForCausalLMNextN.post_load_weights passes is_nextn=True)
    # owns ``decoder``, not ``model.layers``: never marked.
    nextn = SimpleNamespace(parameters=lambda: pytest.fail("must not inspect"))
    seam.prepare_after_load(None, nextn, is_nextn=True)
    seam.prepare_after_load(None, nextn, True, None)
    assert seam.mark_model(SimpleNamespace(decoder=None)) == 0


def test_flag_off_gate_never_defers(monkeypatch):
    monkeypatch.setattr(hooks, "_ENGRAM_SEAM", [False])
    monkeypatch.setattr(seam, "defer_gate", lambda *a: pytest.fail("deferred"))
    x, kv, q, k = _gate_inputs(16)
    out = hooks.tpu_dsv41_engram_gate(None, x, kv, q, k, ENGRAM_EPS, CLAMP)
    assert out.shape == x.shape


# ---------------------------------------------------------------------------
# Routing through the real hooks
# ---------------------------------------------------------------------------


def _gate_inputs(rows, seed=3):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(rows, M, D, generator=g) * 0.5).bfloat16()
    kv = (torch.randn(rows, (M + 1) * D, generator=g) * 0.5).bfloat16()
    q = 1 + 0.2 * torch.randn(M, D, generator=g)
    k = 1 + 0.2 * torch.randn(M, D, generator=g)
    return x, kv, q, k


class _Layer:
    """What the seam reads off the Engram's decoder layer (weak-referenceable)."""

    def __init__(self, attn_hc):
        self.attn_hc = attn_hc


class _Engram(torch.nn.Module):
    """Engram.forward with the lookup + wkv replaced by a given kv."""

    def __init__(self, q, k):
        super().__init__()
        self.q_weight = torch.nn.Parameter(q, requires_grad=False)
        self.k_weight = torch.nn.Parameter(k, requires_grad=False)
        self.eps, self.clamp_value, self.image_token_id = ENGRAM_EPS, CLAMP, IMAGE_TOKEN

    def forward(self, x, kv, forward_batch=None, *, input_ids):
        from sglang.srt.layers import engram

        return engram.engram_gate(
            x,
            kv,
            self.q_weight,
            self.k_weight,
            self.eps,
            self.clamp_value,
            input_ids,
            self.image_token_id,
        )


def _hc(seed):
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.models.deepseek_v4_mhc import HcConfig, HcSubLayer

    g = torch.Generator().manual_seed(seed)
    fn = torch.randn(M * (M + 2), M * D, generator=g) * 0.01
    norm = RMSNorm(D, eps=CONSTS["norm_eps"])
    norm.weight = torch.nn.Parameter(
        (1 + 0.1 * torch.randn(D, generator=g)).bfloat16(), requires_grad=False
    )
    norm.register_buffer(
        seam_ops._PACKED, seam_ops.pack_mix_weight(fn), persistent=False
    )
    cfg = HcConfig(
        M, CONSTS["sinkhorn_iters"], CONSTS["hc_eps"], CONSTS["rms_eps"], D, True, False
    )
    scale = torch.tensor([0.1, 0.2, 0.3])
    base = torch.randn(M * (M + 2), generator=g) * 0.1
    return HcSubLayer(cfg, fn, scale, base, norm)


def _interpreted(fn, n_static):
    """A TorchTPU op stand-in: the JAX kernel interpreted on the CPU."""

    def to_jax(t):
        if t.dtype == torch.bfloat16:
            return jnp.asarray(t.float().numpy()).astype(jnp.bfloat16)
        return jnp.asarray(t.numpy())

    def to_torch(a):
        a = np.asarray(a.astype(jnp.float32) if a.dtype == jnp.bfloat16 else a)
        out = torch.from_numpy(a.copy())
        return out

    def op(*args):
        calls.append(args)
        arrays = [to_jax(a) for a in args[: len(args) - n_static]]
        with _tpu7x_interpret():
            outs = jax.jit(fn, static_argnums=tuple(range(len(arrays), len(args))))(
                *arrays, *args[len(arrays) :]
            )
        res = [to_torch(o) for o in outs]
        res[0], res[3] = res[0].bfloat16(), res[3].bfloat16()
        return tuple(res)

    calls = []
    op.calls = calls
    return op


@pytest.fixture
def hooked(monkeypatch):
    """The served TPU hooks on these targets (the registry's own wrapper) with the
    flag on, the ops as the interpreted kernel and the CPU tensors as TPU."""
    from sglang.srt.plugins.hook_registry import HookType, _wrap_fn
    from sglang_tpu.hooks.dsv4 import tpu_dsv4_hc_split_sinkhorn

    monkeypatch.setenv(ENV, "1")
    monkeypatch.setenv("SGLANG_TPU_DSV41_SHIFTED_MHC", "1")
    monkeypatch.setenv("SGLANG_TPU_DSV41_SHIFTED_MHC_MIN_ROWS", "16")
    monkeypatch.setenv("SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE", "1")
    # The env defaults the TPU DeepSeek-V4 resolution hook sets for a served model
    # (sglang_tpu/hooks/dsv4.py): no TileLang / DeepGEMM mHC paths.
    for name in (
        "SGLANG_OPT_USE_TILELANG_MHC_POST",
        "SGLANG_OPT_USE_TILELANG_MHC_PRE",
        "SGLANG_OPT_DEEPGEMM_HC_PRENORM",
        "SGLANG_OPT_FUSE_MHC_POST_PRE",
    ):
        monkeypatch.setenv(name, "0")
    monkeypatch.setattr(hooks, "_ENGRAM_SEAM", [False])
    specs = [
        (
            "sglang.kernels.ops.layernorm.mhc.hc_split_sinkhorn",
            tpu_dsv4_hc_split_sinkhorn,
            HookType.AROUND,
        ),
        (
            "sglang.kernels.ops.layernorm.mhc.mhc_combine",
            hooks.tpu_dsv41_hc_combine,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.engram.engram_gate",
            hooks.tpu_dsv41_engram_gate,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.deepseek_v4_mhc._post_fusion",
            hooks.tpu_dsv41_shifted_mhc,
            HookType.AROUND,
        ),
    ]
    specs += [
        s
        for s in hooks.engram_seam_hook_specs()
        if s[0] != "sglang.srt.layers.engram.Engram.forward" and s[2] is HookType.AROUND
    ]
    for target, fn, kind in specs:
        module, _, attr = target.rpartition(".")
        try:
            owner = importlib.import_module(module)
        except ImportError:
            mod, cls = module.rsplit(".", 1)
            owner = getattr(importlib.import_module(mod), cls)
        monkeypatch.setattr(owner, attr, _wrap_fn(getattr(owner, attr), fn, kind))
    monkeypatch.setattr(
        _Engram,
        "forward",
        _wrap_fn(_Engram.forward, seam.tpu_dsv41_engram_seam_forward, HookType.AROUND),
    )
    monkeypatch.setattr(seam, "_on_tpu", lambda t: True)
    monkeypatch.setattr(
        seam, "_seam_op", _interpreted(kernel._engram_seam_jax, n_static=6)
    )
    monkeypatch.setattr(seam, "_POST", [None])
    monkeypatch.setattr(seam, "_PENDING", [None])
    monkeypatch.setattr(seam, "_CURRENT", [None])
    modes = []
    monkeypatch.setattr(seam, "_log", lambda rows, mode: modes.append((mode, rows)))
    seam.modes = modes
    return seam


def _boundary_case(rows, seed=11):
    g = torch.Generator().manual_seed(seed)
    y = (torch.randn(rows, D, generator=g) * 0.5).bfloat16()
    residual = (torch.randn(rows, M, D, generator=g) * 0.5).bfloat16()
    pre = torch.randn(rows, M, generator=g).sigmoid() + 1e-6
    post = torch.randn(rows, M, generator=g).sigmoid() * 2
    comb = torch.randn(rows, M, M, generator=g).softmax(-1)
    ids = torch.randint(0, 50, (rows,), generator=g)
    ids[1] = IMAGE_TOKEN  # an image row keeps R'
    _, kv, q, k = _gate_inputs(rows, seed + 1)
    return y, residual, (pre, post, comb), ids, kv, q, k


def _producer(prev_hc, case, carried):
    """Layer cut - 1's output state. Its operands are producer-local copies
    that only the returned HcState (and the seam's record) can keep alive, as in
    the served FFN producer."""
    from sglang.srt.models import deepseek_v4_mhc as mhc

    y, residual = case[0].clone(), case[1].clone()
    coefficients = tuple(c.clone() for c in case[2])
    if carried:
        # The c256 split tail: the carry stands in for layer cut - 1.
        return mhc.HcState(
            mhc.post(prev_hc.cfg, y, residual, *coefficients[1:]), coefficients[0]
        )
    return mhc._post_fusion(prev_hc, y, residual, coefficients, None)


def _loop(prev_hc, layer, engram, case, *, carried=False, rows_hook=None):
    """The layer loop's lines at the boundary into an Engram layer, inside the
    seam's layer-loop scope."""
    from sglang.srt.models import deepseek_v4_mhc as mhc

    def body():
        state = _producer(prev_hc, case, carried)
        gc.collect()  # anything only weakly held is gone here
        rows = engram(state.residual, case[4], None, input_ids=case[3])
        if rows_hook is not None:
            rows = rows_hook(rows)
        state = state.with_residual(rows)
        hc = layer.attn_hc
        x = mhc.combine(hc, state)
        stats = state.stats
        if stats is None:
            stats = mhc.mix_stats(hc, state.residual)
        return state.residual, x, stats

    return seam.tpu_dsv41_engram_seam_layer_loop(body)


def _compare(got, want, *, tol):
    names = ("residual", "normalized", "pre", "post", "comb")
    flat = (got[0], got[1], *got[2]), (want[0], want[1], *want[2])
    for name, a, b in zip(names, *flat, strict=True):
        a, b = a.float(), b.float()
        assert a.shape == b.shape, name
        err = (a - b).norm() / b.norm().clamp_min(1e-12)
        assert err <= tol, (name, err.item())


@pytest.mark.parametrize("zero_y", [False, True], ids=["y", "zero_y"])
@pytest.mark.parametrize("carried", [False, True], ids=["full", "pre"])
def test_routing_matches_the_unfused_chain(hooked, carried, zero_y, monkeypatch):
    monkeypatch.setenv(
        "SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM_ZERO_Y", "1" if zero_y else "0"
    )
    rows = 32
    prev_hc, hc = _hc(1), _hc(2)
    case = _boundary_case(rows)
    layer = _Layer(hc)
    engram = _Engram(case[5], case[6])
    want = _loop(prev_hc, layer, engram, case, carried=carried)  # not marked: stock
    assert not seam._seam_op.calls
    setattr(prev_hc.norm, seam.FEEDS_ENGRAM, True)
    setattr(engram, seam.SEAM_LAYER, weakref.ref(layer))
    got = _loop(prev_hc, layer, engram, case, carried=carried)
    calls = seam._seam_op.calls
    assert len(calls) == 1
    assert seam.modes == [("carried" if carried else "full", rows)]
    y, residual, (pre, post, comb) = case[0], case[1], case[2]
    if carried:
        # The identity post on the carried R': stream 0 (y zeros with ZERO_Y), post 0, comb I.
        if zero_y:
            assert calls[0][0].shape == (len(pre), D) and not calls[0][0].any()
        else:
            assert torch.equal(calls[0][0], calls[0][1][:, :D])
        assert not calls[0][2].any()
        assert torch.equal(calls[0][3], torch.eye(M).expand(len(pre), M, M))
    else:
        # The post's own (producer-local) operands reached the seam call.
        for got_t, want_t in zip(calls[0][:4], (y, residual.flatten(1), post, comb)):
            assert torch.equal(got_t, want_t)
    assert seam._PENDING == [None] and seam._POST == [None]
    _compare(got, want, tol=3e-3)
    # The image row keeps R' (the gate skipped): exactly from a carried R'; from
    # the post, up to the seam's own post rounding (its MXU sum order).
    image_got, image_want = got[0][1].float(), want[0][1].float()
    if carried:
        assert torch.equal(image_got, image_want)
    else:
        bound = 2**-7 * image_want.abs().max()
        assert (image_got - image_want).abs().max() <= bound


@pytest.mark.parametrize(
    ("env", "value"),
    [
        ("SGLANG_TPU_DSV41_SHIFTED_MHC_MIN_ROWS", "96"),
        ("SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM_MAX_ROWS", "16"),
    ],
    ids=["under_min", "over_max"],
)
def test_rows_outside_the_seam_keep_the_stock_gate(hooked, monkeypatch, env, value):
    monkeypatch.setenv(env, value)
    prev_hc, hc = _hc(1), _hc(2)
    case = _boundary_case(32)
    layer = _Layer(hc)
    engram = _Engram(case[5], case[6])
    want = _loop(prev_hc, layer, engram, case)
    setattr(prev_hc.norm, seam.FEEDS_ENGRAM, True)
    setattr(engram, seam.SEAM_LAYER, weakref.ref(layer))
    got = _loop(prev_hc, layer, engram, case)
    assert not seam._seam_op.calls
    for a, b in zip((got[0], got[1], *got[2]), (want[0], want[1], *want[2])):
        assert torch.equal(a, b)
    assert seam._POST == [None]  # the unused record is dropped


def test_unapplied_gate_fails_only_its_layer_loop(hooked):
    case = _boundary_case(32)
    layer = _Layer(_hc(2))
    engram = _Engram(case[5], case[6])
    setattr(engram, seam.SEAM_LAYER, weakref.ref(layer))
    x = case[1]

    def broken_loop():
        assert engram(x, case[4], None, input_ids=case[3]) is x  # deferred
        engram(x, case[4], None, input_ids=case[3])  # no with_residual between

    with pytest.raises(RuntimeError, match="never applied"):
        seam.tpu_dsv41_engram_seam_layer_loop(broken_loop)
    assert seam._PENDING == [None] and seam._POST == [None]


def test_gate_outside_the_layer_loop_is_not_deferred(hooked):
    """An Engram forward outside the layer loop runs the stock gate."""
    case = _boundary_case(32)
    layer = _Layer(_hc(2))
    engram = _Engram(case[5], case[6])
    want = engram(case[1], case[4], None, input_ids=case[3])
    setattr(engram, seam.SEAM_LAYER, weakref.ref(layer))
    got = engram(case[1], case[4], None, input_ids=case[3])
    assert got is not case[1] and torch.equal(got, want)
    assert seam._PENDING == [None]


def test_gate_pending_at_loop_return_fails_the_loop(hooked):
    case = _boundary_case(32)
    layer = _Layer(_hc(2))
    engram = _Engram(case[5], case[6])
    setattr(engram, seam.SEAM_LAYER, weakref.ref(layer))
    x = case[1]

    def last_engram_loop():
        assert engram(x, case[4], None, input_ids=case[3]) is x  # deferred

    with pytest.raises(RuntimeError, match="never applied"):
        seam.tpu_dsv41_engram_seam_layer_loop(last_engram_loop)
    assert seam._PENDING == [None] and seam._IN_LOOP == [False]


def test_exception_between_gate_and_residual_does_not_poison(hooked):
    """An exception after the deferral (a raising forward hook, say) leaves no
    slot behind: the next layer loop serves normally."""
    prev_hc, hc = _hc(1), _hc(2)
    case = _boundary_case(32)
    layer = _Layer(hc)
    engram = _Engram(case[5], case[6])
    setattr(prev_hc.norm, seam.FEEDS_ENGRAM, True)
    setattr(engram, seam.SEAM_LAYER, weakref.ref(layer))

    def boom(rows):
        raise ValueError("hook")

    with pytest.raises(ValueError, match="hook"):
        _loop(prev_hc, layer, engram, case, rows_hook=boom)
    assert seam._PENDING == [None] and seam._POST == [None]
    _loop(prev_hc, layer, engram, case)
    assert seam.modes == [("full", 32)]


def test_replaced_rows_take_the_stock_gate(hooked):
    """Rows replaced between the gate and with_residual (a forward hook
    returning a clone): the stock gate on those rows, no seam call."""
    prev_hc, hc = _hc(1), _hc(2)
    case = _boundary_case(32)
    layer = _Layer(hc)
    engram = _Engram(case[5], case[6])
    want = _loop(prev_hc, layer, engram, case)
    setattr(prev_hc.norm, seam.FEEDS_ENGRAM, True)
    setattr(engram, seam.SEAM_LAYER, weakref.ref(layer))
    got = _loop(prev_hc, layer, engram, case, rows_hook=lambda rows: rows.clone())
    assert not seam._seam_op.calls
    for a, b in zip((got[0], got[1], *got[2]), (want[0], want[1], *want[2])):
        assert torch.equal(a, b)


def test_post_record_is_held_for_the_loop(hooked):
    """The record keeps its operands alive however the producer drops them, and
    is gone once the layer loop exits."""
    prev_hc = _hc(1)
    setattr(prev_hc.norm, seam.FEEDS_ENGRAM, True)
    case = _boundary_case(32)
    seen = []

    def body():
        state = _producer(prev_hc, case, carried=False)
        gc.collect()
        record = seam._POST[0]
        seen.append(record is not None and record.out is state.residual)
        seen.append(torch.equal(record.y, case[0]))

    seam.tpu_dsv41_engram_seam_layer_loop(body)
    assert seen == [True, True]
    assert seam._POST == [None]


def test_mark_model():
    from sglang.srt.models.deepseek_v4_platform_stage import NonCudaDecoderMixin

    class Layer(NonCudaDecoderMixin):
        def __init__(self, engram):
            self.engram = engram
            self.hc_pre_from_prev_sublayer = True
            self.ffn_hc = SimpleNamespace(norm=SimpleNamespace())
            self.attn_hc = SimpleNamespace(norm=SimpleNamespace())

    engrams = [None, torch.nn.Module(), None, None, torch.nn.Module()]
    layers = [Layer(e) for e in engrams]
    model = SimpleNamespace(model=SimpleNamespace(layers=layers))
    assert seam.mark_model(model) == 2
    for i in (1, 4):
        assert getattr(engrams[i], seam.SEAM_LAYER)() is layers[i]
        assert getattr(layers[i - 1].ffn_hc.norm, seam.FEEDS_ENGRAM)
    assert not hasattr(layers[1].ffn_hc.norm, seam.FEEDS_ENGRAM)


# ---------------------------------------------------------------------------
# The kernel against the unfused chain (interpret mode)
# ---------------------------------------------------------------------------


def _kernel_case(rows, seed):
    ks = jax.random.split(jax.random.key(seed), 11)
    return dict(
        y=(0.5 * jax.random.normal(ks[0], (rows, D))).astype(jnp.bfloat16),
        residual=(0.5 * jax.random.normal(ks[1], (rows, M * D))).astype(jnp.bfloat16),
        post_mix=2 * jax.nn.sigmoid(jax.random.normal(ks[2], (rows, M))),
        comb=jax.nn.softmax(jax.random.normal(ks[3], (rows, M, M)), -1),
        pre=jax.nn.sigmoid(jax.random.normal(ks[4], (rows, M))) + 1e-6,
        fn=jax.random.normal(ks[5], (M * (M + 2), M * D)) * 0.01,
        scale=jnp.asarray([0.1, 0.2, 0.3], jnp.float32),
        base=jax.random.normal(ks[6], (M * (M + 2),)) * 0.1,
        norm_weight=(1 + 0.1 * jax.random.normal(ks[7], (D,))).astype(jnp.bfloat16),
        kv=(0.5 * jax.random.normal(ks[8], (rows, (M + 1) * D))).astype(jnp.bfloat16),
        gate_weight=1 + 0.2 * jax.random.normal(ks[9], (M, D)),
        keep=(jax.random.uniform(ks[10], (rows,)) < 0.1).astype(jnp.float32),
    )


@pytest.mark.parametrize(
    ("rows", "post"), [(32, True), (32, False), (24, True), (192, True), (144, False)]
)
def test_kernel_matches_unfused_chain(rows, post):
    c = _kernel_case(rows, 100 + rows)
    packed = kernel.pack_mix_weight(c["fn"])
    n_static = (*CONSTS.values(), ENGRAM_EPS, CLAMP)
    tail = (packed, c["scale"], c["base"], c["pre"], c["norm_weight"], c["kv"])
    tail += (c["gate_weight"], c["keep"])
    if post:
        y, post_mix, comb = c["y"], c["post_mix"], c["comb"]
    else:
        # The carried form: the identity post on R' (as the hook builds it).
        y = c["residual"][:, :D]
        post_mix = c["pre"] * 0.0
        comb = post_mix[:, :, None] + jnp.eye(M, dtype=jnp.float32)
    with _tpu7x_interpret():
        fn = jax.jit(kernel._engram_seam_jax, static_argnums=tuple(range(12, 18)))
        out = fn(y, c["residual"], post_mix, comb, *tail, *n_static)
    got = (out[0], out[3], out[4], out[1][..., 0], out[2])
    args = dict(c, y=c["y"] if post else None)
    kw = dict(CONSTS, eps=ENGRAM_EPS, clamp_value=CLAMP)
    # Today's chain: served rounding points, DEFAULT-precision mix projection.
    today = ref.chain(**args, **kw)
    with jax.enable_x64(True):
        exact = ref.chain(**args, **kw, dtype=jnp.float64, round_bf16=False)
        exact = [np.asarray(e, np.float64) for e in exact]
    for name, g, t, e in zip(
        ("residual", "normalized", "pre", "post", "comb"), got, today, exact
    ):
        g = np.asarray(g, np.float64)
        t = np.asarray(t, np.float64).reshape(g.shape)
        e = e.reshape(g.shape)
        assert np.isfinite(g).all(), name
        l2 = np.linalg.norm(g - t) / max(np.linalg.norm(t), 1e-12)
        assert l2 <= 2e-3, (name, l2)
        # No worse than the unfused chain against f64 (5 % slack for ties).
        err_g = np.linalg.norm(g - e) / np.linalg.norm(e)
        err_t = np.linalg.norm(t - e) / np.linalg.norm(e)
        assert err_g <= 1.05 * err_t + 1e-7, (name, err_g, err_t)
    keep = np.asarray(c["keep"]) > 0
    if post:
        r1 = np.asarray(
            ref.post(
                c["y"], c["residual"].reshape(rows, M, D), c["post_mix"], c["comb"]
            )
        ).reshape(rows, -1)
    else:
        r1 = np.asarray(c["residual"], np.float32)
    # Image rows: R'' is R' (up to the post's own rounding order).
    assert np.abs(np.asarray(got[0], np.float32)[keep] - r1[keep]).max() <= 2**-6 * (
        np.abs(r1[keep]).max()
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
