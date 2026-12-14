# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM in situ: a direct-compiled program shaped like
the served boundary into an Engram layer, with the TPU hooks applied through
the hook registry's own wrapper (as plugin load does):

    state = deepseek_v4_mhc._post_fusion(prev_hc, y, residual, triplet, None)
    rows = engram(state.residual, kv, input_ids)        # the Engram gate
    state = state.with_residual(rows)
    hidden = combine(attn_hc, state); stats = state.stats or mix_stats(...)

flag off (the stock chain: the post -- the exact post at >= 96 rows, as the v14
recipes run it --, tpu_dsv41_engram_gate, the flat collapse + RMSNorm,
mix_stats) vs flag on (one seam call). Also the c256 split tail's form, where
the residual is the head's carry (the same call on the identity post).

Not bitwise: the outputs agree within tolerance, the fused outputs are no
further from an f32 reference of the chain than the stock ones, and the seam
op engages (trace-time calls) exactly once per program in the on arm only.
A negative control (one value row changed) moves that row only.

Gaps against the served model: the Engram lookup and wkv are an input kv; the
program holds this boundary only.
"""

import importlib
import importlib.util
import os
import sys
import weakref

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import pytest
import torch

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=900,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

M, D = 4, 5120
RMS_EPS, HC_EPS, NORM_EPS, SINKHORN_ITERS = 1e-6, 1e-6, 1e-6, 20
ENGRAM_EPS, CLAMP, IMAGE_TOKEN = 1e-6, 1e-6, 7
ENV = "SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM"
# Decode buckets (one tile up to 128 rows; 144 = 3 x 48) and an extend chunk
# (32 x 64-row tiles with in-loop prefetch; the stock gate is the prefill-gate
# kernel there).
ROWS = [24, 96, 112, 144, 2048]
OUTPUTS = ("residual", "hidden", "next_pre", "next_post", "next_comb")


@pytest.fixture(scope="module")
def tpu():
    if importlib.util.find_spec("torch_tpu") is None:
        pytest.skip("requires TorchTPU")
    import torch_tpu  # noqa: F401

    from sglang_tpu.models.deepseek_v41.ops import mhc as seam_ops
    from sglang_tpu.models.deepseek_v41.ops import mhc_engram_seam as seam
    from sglang_tpu.models.deepseek_v41.ops import mhc_exact_post as exact_ops
    from sglang_tpu.pallas_export import get_pallas_tpu_device_kind

    if get_pallas_tpu_device_kind() != "TPU7x":
        pytest.skip("the seam kernel needs TPU7x")
    seam_ops.register_shifted_mhc_op()
    exact_ops.register_exact_post_op()
    seam.register_ops()
    return torch.device("tpu")


class _Engram(torch.nn.Module):
    """Engram.forward with the lookup + wkv as an input kv."""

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


class _Layer:
    def __init__(self, root):
        self.root = root

    @property
    def attn_hc(self):
        return _hc(self.root, "next")


def _apply_hooks(monkeypatch, originals, on):
    from sglang.srt.plugins.hook_registry import HookType, _wrap_fn
    from sglang_tpu.hooks.dsv4 import tpu_dsv4_hc_split_sinkhorn
    from sglang_tpu.models.deepseek_v41 import hooks
    from sglang_tpu.models.deepseek_v41.ops import mhc_engram_seam as seam

    monkeypatch.setenv(ENV, "1" if on else "0")
    for name, value in (
        ("SGLANG_TPU_DSV41_MHC_EXACT_POST", "1"),
        ("SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE", "1"),
        ("SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE_BF16", "1"),
        ("SGLANG_TPU_DSV41_ENGRAM_PREFILL_GATE", "1"),
        ("SGLANG_TPU_DSV41_SHIFTED_MHC", "1"),
        ("SGLANG_TPU_DSV41_SHIFTED_MHC_MIN_ROWS", "1"),
        ("SGLANG_OPT_USE_TILELANG_MHC_POST", "0"),
        ("SGLANG_OPT_USE_TILELANG_MHC_PRE", "0"),
        ("SGLANG_OPT_DEEPGEMM_HC_PRENORM", "0"),
        ("SGLANG_OPT_FUSE_MHC_POST_PRE", "0"),
    ):
        monkeypatch.setenv(name, value)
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
    specs += [s for s in hooks.exact_post_hook_specs() if s[2] is HookType.AROUND]
    seam_specs = hooks.engram_seam_hook_specs()
    assert bool(seam_specs) == on and hooks._ENGRAM_SEAM == [on]
    specs += [s for s in seam_specs if s[0].endswith("with_residual")]
    for target, fn, kind in specs:
        module, _, attr = target.rpartition(".")
        try:
            owner = importlib.import_module(module)
        except ImportError:
            mod, cls = module.rsplit(".", 1)
            owner = getattr(importlib.import_module(mod), cls)
        key = (id(owner), attr)
        originals.setdefault(key, getattr(owner, attr))
        monkeypatch.setattr(owner, attr, _wrap_fn(originals[key], fn, kind))
    forward = originals.setdefault("engram", _Engram.forward)
    monkeypatch.setattr(
        _Engram,
        "forward",
        _wrap_fn(forward, seam.tpu_dsv41_engram_seam_forward, HookType.AROUND)
        if on
        else forward,
    )
    from sglang_tpu.models.deepseek_v41 import engram_prefill_gate

    # ENGRAM_PREFILL_GATE (v14): the stock gate's Pallas form at >= 1024 rows.
    engram_prefill_gate._gate_op(M, D, ENGRAM_EPS, CLAMP)
    monkeypatch.setattr(hooks, "_ENGRAM_PREFILL_GATE", [True])


def _counting(monkeypatch):
    from sglang_tpu.models.deepseek_v41.ops import mhc_engram_seam as seam

    calls = []
    for name in ("_seam_op",):
        real = getattr(seam, name)

        def op(*args, real=real, name=name):
            calls.append((name, tuple(args[0].shape)))
            return real(*args)

        monkeypatch.setattr(seam, name, op)
    return calls


def _mark(root, on):
    """The load-time marks (mark_model), only in the enabled arm."""
    from sglang_tpu.models.deepseek_v41.ops import mhc_engram_seam as seam

    if on:
        setattr(root.engram, seam.SEAM_LAYER, weakref.ref(root._layer))
        setattr(root.prev_norm, seam.FEEDS_ENGRAM, True)
    else:
        for module, name in (
            (root.engram, seam.SEAM_LAYER),
            (root.prev_norm, seam.FEEDS_ENGRAM),
        ):
            if hasattr(module, name):
                delattr(module, name)


def _model(rows, device, seed):
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang_tpu.models.deepseek_v41.ops import mhc as seam_ops

    g = torch.Generator().manual_seed(seed)

    def normal(*shape):
        return torch.randn(shape, generator=g)

    root = torch.nn.Module()
    for name in ("prev", "next"):
        fn = normal(M * (M + 2), M * D) * 0.01
        root.register_parameter(
            f"{name}_fn", torch.nn.Parameter(fn, requires_grad=False)
        )
        root.register_parameter(
            f"{name}_scale",
            torch.nn.Parameter(torch.tensor([0.1, 0.2, 0.3]), requires_grad=False),
        )
        root.register_parameter(
            f"{name}_base",
            torch.nn.Parameter(normal(M * (M + 2)) * 0.1, requires_grad=False),
        )
        norm = RMSNorm(D, eps=NORM_EPS)
        norm.weight = torch.nn.Parameter(
            (1 + 0.1 * normal(D)).bfloat16(), requires_grad=False
        )
        norm.register_buffer(
            seam_ops._PACKED, seam_ops.pack_mix_weight(fn), persistent=False
        )
        setattr(root, f"{name}_norm", norm)
    root.engram = _Engram(1 + 0.2 * normal(M, D), 1 + 0.2 * normal(M, D))
    root.to(device)
    layer = _Layer(root)
    root._layer = layer  # keeps the weakly referenced layer alive
    ids = torch.randint(0, 50, (rows,), generator=g)
    ids[1] = IMAGE_TOKEN
    inputs = (
        (normal(rows, D) * 0.5).bfloat16(),  # y: the MoE rows at the declined post
        (normal(rows, M, D) * 0.5).bfloat16(),  # residual
        normal(rows, M).sigmoid() + HC_EPS,  # pre
        normal(rows, M).sigmoid() * 2,  # post
        normal(rows, M, M).softmax(-1),  # comb
        (normal(rows, (M + 1) * D) * 0.5).bfloat16(),  # kv (Engram keys + value)
        ids,
    )
    return root, tuple(t.to(device) for t in inputs)


def _hc(root, name):
    from sglang.srt.models.deepseek_v4_mhc import HcConfig, HcSubLayer

    cfg = HcConfig(M, SINKHORN_ITERS, HC_EPS, RMS_EPS, D, True, False)
    return HcSubLayer(
        cfg,
        getattr(root, f"{name}_fn"),
        getattr(root, f"{name}_scale"),
        getattr(root, f"{name}_base"),
        getattr(root, f"{name}_norm"),
    )


def _programs(root):
    from sglang.srt.models import deepseek_v4_mhc as mhc

    def tail(state, kv, ids):
        rows = root.engram(state.residual, kv, None, input_ids=ids)
        state = state.with_residual(rows)
        hc = _hc(root, "next")
        hidden = mhc.combine(hc, state)
        stats = state.stats
        if stats is None:
            stats = mhc.mix_stats(hc, state.residual)
        return (state.residual, hidden, *stats)

    def boundary(y, residual, pre, post, comb, kv, ids):
        # Producer-local operands (only the state and the seam's record hold
        # them), as in the served FFN producer.
        y, residual, post, comb = (t.clone() for t in (y, residual, post, comb))
        state = mhc._post_fusion(
            _hc(root, "prev"), y, residual, (pre, post, comb), None
        )
        return tail(state, kv, ids)

    def carried(y, residual, pre, post, comb, kv, ids):
        # The c256 split tail: the head's carry (R', pre) stands in for the post.
        return tail(mhc.HcState(residual, pre), kv, ids)

    return {"boundary": boundary, "carried": carried}


def _compile(fn, root, name):
    from sglang_tpu.compilation.direct_compile import direct_compile

    return direct_compile(
        fn,
        model=root,
        specialization_key=lambda *args: args[0].shape,
        name=name,
        spmd_safe=True,
    )


def _reference(root, inputs, carried):
    """The chain in f32 at HIGHEST precision, without the BF16 rounding points."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from sglang_tpu.models.deepseek_v41.kernels.mhc import engram_seam_reference as ref

    def j(t):
        return jnp.asarray(t.detach().float().cpu().numpy())

    y, residual, pre, post, comb, kv, ids = inputs
    with jax.default_device(jax.devices("cpu")[0]):
        out = ref.chain(
            None if carried else j(y),
            j(residual).reshape(residual.shape[0], -1),
            j(post),
            j(comb),
            j(pre),
            j(root.next_fn),
            j(root.next_scale),
            j(root.next_base),
            j(root.next_norm.weight),
            j(kv),
            j(root.engram.q_weight) * j(root.engram.k_weight),
            (j(ids) == IMAGE_TOKEN).astype(jnp.float32),
            rms_eps=RMS_EPS,
            hc_eps=HC_EPS,
            sinkhorn_iters=SINKHORN_ITERS,
            norm_eps=NORM_EPS,
            eps=ENGRAM_EPS,
            clamp_value=CLAMP,
            round_bf16=False,
            precision=jax.lax.Precision.HIGHEST,
        )
    return [torch.from_numpy(np.asarray(o, np.float32)) for o in out]


def _rel(a, b):
    a, b = a.detach().float().cpu().reshape(-1), b.detach().float().cpu().reshape(-1)
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


@pytest.mark.parametrize("program", ["boundary", "carried"])
@pytest.mark.parametrize("rows", ROWS)
def test_engram_seam_in_situ(tpu, monkeypatch, rows, program):
    root, inputs = _model(rows, tpu, seed=2000 + rows)
    originals, results = {}, {}
    from sglang_tpu.models.deepseek_v41.ops import mhc_engram_seam as seam

    for on in (False, True):
        _apply_hooks(monkeypatch, originals, on)
        _mark(root, on)
        calls = _counting(monkeypatch)
        modes = []
        monkeypatch.setattr(seam, "_log", lambda r, mode: modes.append((mode, r)))
        monkeypatch.setattr(seam, "_POST", [None])
        program_fn = _programs(root)[program]
        if on:
            # The layer-loop scope the served hook puts around the loop.
            def fn(*args, program_fn=program_fn):
                return seam.tpu_dsv41_engram_seam_layer_loop(program_fn, *args)
        else:
            fn = program_fn
        compiled = _compile(fn, root, f"test/engram_seam_insitu/{program}/{int(on)}")
        results[on] = (compiled, compiled(*inputs))
        assert calls == ([("_seam_op", (rows, D))] if on else []), calls
        mode = "carried" if program == "carried" else "full"
        assert modes == ([(mode, rows)] if on else []), modes
        assert seam._POST == [None]  # off: never recorded; on: cleared
    ref = _reference(root, inputs, program == "carried")
    table = []
    for name, off, on, r in zip(OUTPUTS, results[False][1], results[True][1], ref):
        assert off.shape == on.shape and off.dtype == on.dtype, name
        assert on.float().isfinite().all(), name
        table.append((name, _rel(on, off), _rel(off, r), _rel(on, r)))
        print(
            "rows %d %-8s %-10s on~off %.2e  off~ref %.2e  on~ref %.2e"
            % (rows, program, *table[-1])
        )
    for name, on_off, off_ref, on_ref in table:
        assert on_off <= 3e-3, (name, on_off)
        # No worse than today's chain against the f32 reference (10 % slack).
        assert on_ref <= 1.1 * off_ref + 1e-6, (name, on_ref, off_ref)
    # The image row keeps R' in both arms (bitwise from a carried R').
    if program == "carried":
        assert torch.equal(results[True][1][0][1].cpu(), inputs[1][1].cpu())
    # Negative control: another value in row 0 moves R'' row 0 and nothing else.
    nudged = list(inputs)
    kv = nudged[5].clone()
    kv[0, M * D :] = kv[0, M * D :] * 1.5 + 0.25
    nudged[5] = kv
    changed = results[True][0](*nudged)[0].cpu()
    base = results[True][1][0].cpu()
    rows_changed = (changed != base).flatten(1).any(1)
    assert rows_changed[0] and not rows_changed[1:].any()


@pytest.mark.parametrize("rows", ROWS + [4096])
def test_carried_zero_y_matches(tpu, monkeypatch, rows):
    """SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM_ZERO_Y: the carried form with y = zeros
    equals the stream-0 y form on every output up to the sign of zero (post is 0),
    and the seam op runs in both arms (the zero y itself is checked on CPU in
    test_dsv41_mhc_engram_seam.py::test_routing_matches_the_unfused_chain)."""
    root, inputs = _model(rows, tpu, seed=3000 + rows)
    originals, results = {}, {}
    from sglang_tpu.models.deepseek_v41.ops import mhc_engram_seam as seam

    for zero_y in (False, True):
        monkeypatch.setenv(
            "SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM_ZERO_Y", "1" if zero_y else "0"
        )
        _apply_hooks(monkeypatch, originals, True)
        _mark(root, True)
        seen = []
        engaged = []
        # Engagement without holding traced tensors: the trace-time decision the
        # carried branch logs. An ignored flag would record False in the on arm.
        monkeypatch.setattr(
            seam, "_log_zero_y", lambda r, used: engaged.append((r, bool(used)))
        )
        real = seam._seam_op

        def spy(y, *rest, real=real):
            # Count only: y is a traced value here (holding it breaks async
            # execution, and the compile path may trace more than once).
            seen.append(tuple(y.shape))
            return real(y, *rest)

        monkeypatch.setattr(seam, "_seam_op", spy)
        monkeypatch.setattr(seam, "_POST", [None])
        program_fn = _programs(root)["carried"]

        def fn(*args, program_fn=program_fn):
            return seam.tpu_dsv41_engram_seam_layer_loop(program_fn, *args)

        compiled = _compile(fn, root, f"test/engram_seam_zero_y/{rows}/{int(zero_y)}")
        results[zero_y] = compiled(*inputs)
        assert seen and all(shape == (rows, D) for shape in seen), seen
        assert engaged and all(e == (rows, zero_y) for e in engaged), engaged
    for name, a, b in zip(OUTPUTS, results[False], results[True]):
        a, b = a.detach().cpu(), b.detach().cpu()
        assert a.shape == b.shape and a.dtype == b.dtype, name
        # Equal values (so +0 == -0), and the same NaN-free finite pattern.
        assert torch.equal(a, b), name


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
