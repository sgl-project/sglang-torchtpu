# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_ENGRAM_GATE_NO_RELAYOUT in situ on TPU7x.

One direct-compiled program shaped like the served Engram sites: two chained
sites, each

    Engram gate (the TPU hook) -> the Engram layer's attention combine
    (MHC_FLAT_COLLAPSE + RMSNorm) and mix_stats -> the attention post (the
    exact mHC post kernel, which reads the residual as [T, 4D] like the seam)

on a residual that enters as flat [T, 4D] rows viewed [T, 4, D] (as the post
ops hand it over). Extend rows take the fused prefill gate kernel; decode rows
take the XLA gate, where the flag changes nothing.

The flag moves data only: the gate's rows are the same kernel's bits. With it
off, XLA relays them out to a 3-D layout and, at some row counts, reduces the
next combine's RMSNorm on that layout: measured on TPU7x, at 1024 / 2048 rows
11 / 32 of the first site's combined hidden elements are 1 BF16 ulp apart
(everything downstream of them then differs too), while at 4096 rows (the c256
extend) every output is bitwise. With the flag on, the combine equals the same
ops compiled alone on the gate's rows. The test pins: decode and 4096 rows
bitwise everywhere (in a program that returns the gate outputs and in one that
does not, as served); other extend rows bitwise gate rows, an on-arm hidden
equal to the isolated combine, and an off-vs-on hidden bound (1 ulp, 1e-5 of
elements). Engagement: the flat prefill gate op runs in the on arm at extend
rows, the 3-D op in the off arm. Positive control: one flipped bit in the
first site's kv row 0 changes the outputs.
"""

import importlib
import importlib.util
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import pytest
import torch

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=600,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

M, D = 4, 5120
N_MIX = M * (M + 2)
EPS, CLAMP = 1e-6, 1e-6
RMS_EPS, HC_EPS, NORM_EPS, SINKHORN_ITERS = 1e-6, 1e-6, 1e-6, 20
SITES = 2
ENV = "SGLANG_TPU_DSV41_ENGRAM_GATE_NO_RELAYOUT"
DECODE_ROWS = [24, 96, 144]
EXTEND_ROWS = [2048, 4096]
ROWS = DECODE_ROWS + EXTEND_ROWS
# Rows at which every output is bitwise off vs on (TPU7x, libtpu of 2026-12).
BITWISE_ROWS = frozenset(DECODE_ROWS) | {4096}
MAX_HIDDEN_ULP = 1
MAX_HIDDEN_FRACTION = 1e-5
# Outside BITWISE_ROWS the downstream stages inherit the first hidden's 1-ulp moves.
# Bound every output so a corrupted downstream stage cannot pass: changed fraction
# and the largest difference relative to the output's scale.
MAX_DOWNSTREAM_FRACTION = 0.02
MAX_DOWNSTREAM_REL = 0.05


@pytest.fixture(scope="module")
def tpu():
    if importlib.util.find_spec("torch_tpu") is None:
        pytest.skip("requires TorchTPU")
    import torch_tpu  # noqa: F401

    from sglang_tpu.models.deepseek_v41 import engram_prefill_gate as epg
    from sglang_tpu.models.deepseek_v41.ops import mhc_exact_post as exact_ops
    from sglang_tpu.pallas_export import get_pallas_tpu_device_kind

    if get_pallas_tpu_device_kind() != "TPU7x":
        pytest.skip("the exact mHC post's sum-order table is for TPU7x")
    exact_ops.register_exact_post_op()
    for flat in (False, True):
        epg._gate_op(M, D, EPS, CLAMP, flat)
    return torch.device("tpu")


def apply_hooks(monkeypatch, originals, on):
    """The served TPU hooks on the mHC targets the chain reads (wrapped by the
    registry's own _wrap_fn), the prefill gate armed, and the flag."""
    from sglang.srt.plugins.hook_registry import HookType, _wrap_fn
    from sglang_tpu.hooks.dsv4 import tpu_dsv4_hc_split_sinkhorn
    from sglang_tpu.models.deepseek_v41 import engram_prefill_gate as epg
    from sglang_tpu.models.deepseek_v41 import hooks

    monkeypatch.setenv(ENV, "1" if on else "0")
    monkeypatch.setenv("SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE", "1")
    monkeypatch.setenv("SGLANG_TPU_DSV41_ENGRAM_GLUE_FUSE", "0")
    for name in (
        "SGLANG_OPT_USE_TILELANG_MHC_POST",
        "SGLANG_OPT_USE_TILELANG_MHC_PRE",
        "SGLANG_OPT_DEEPGEMM_HC_PRENORM",
        "SGLANG_OPT_FUSE_MHC_POST_PRE",
    ):
        monkeypatch.setenv(name, "0")
    monkeypatch.setattr(hooks, "_ENGRAM_PREFILL_GATE", [True])
    monkeypatch.setattr(hooks, "_ENGRAM_TP8_SPLIT", [False])
    monkeypatch.setattr(epg, "_DISABLED", [False])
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
    ]
    for target, fn, kind in specs:
        module, attr = target.rsplit(".", 1)
        module = importlib.import_module(module)
        originals.setdefault(target, getattr(module, attr))
        monkeypatch.setattr(module, attr, _wrap_fn(originals[target], fn, kind))


def count_gate_ops(monkeypatch):
    """Trace-time calls of the prefill gate ops, as (flat, rows)."""
    from sglang_tpu.models.deepseek_v41 import engram_prefill_gate as epg

    calls, ops = [], {}
    for key, real in epg._OPS.items():
        flat = key[-1]

        def op(*args, _real=real, _flat=flat):
            calls.append((_flat, int(args[0].shape[0])))
            return _real(*args)

        ops[key] = op
    monkeypatch.setattr(epg, "_OPS", ops)
    return calls


def make_model(rows, device, seed):
    """Parameters as one module (direct_compile lifts them as model inputs) and
    the program inputs."""
    from sglang.srt.layers.layernorm import RMSNorm

    g = torch.Generator().manual_seed(seed)

    def normal(*shape):
        return torch.randn(shape, generator=g)

    root = torch.nn.Module()

    def param(name, value):
        root.register_parameter(name, torch.nn.Parameter(value, requires_grad=False))

    param("scale", torch.tensor([0.1, 0.2, 0.3]))
    for s in range(SITES):
        param(f"q{s}", (1 + 0.2 * normal(M, D)).bfloat16())
        param(f"k{s}", (1 + 0.2 * normal(M, D)).bfloat16())
        param(f"fn{s}", normal(N_MIX, M * D) * 0.01)
        param(f"base{s}", normal(N_MIX) * 0.1)
        norm = RMSNorm(D, eps=NORM_EPS)
        norm.weight = torch.nn.Parameter(
            (1 + 0.1 * normal(D)).bfloat16(), requires_grad=False
        )
        setattr(root, f"norm{s}", norm)
    root.to(device)
    inputs = [(normal(rows, M * D) * 0.5).bfloat16()]  # residual rows, flat
    inputs += [(normal(rows, (M + 1) * D) * 0.5).bfloat16() for _ in range(SITES)]
    inputs += [normal(rows, M).sigmoid() + HC_EPS for _ in range(SITES)]  # pre
    return root, [t.to(device) for t in inputs]


def hook_gate(x, kv, q_weight, k_weight):
    from sglang_tpu.models.deepseek_v41 import hooks

    return hooks.tpu_dsv41_engram_gate(None, x, kv, q_weight, k_weight, EPS, CLAMP)


def make_chain(root, rows, *, gate=hook_gate, return_gates=True):
    """The program: SITES chained Engram sites on the flat residual rows."""
    from sglang.srt.models import deepseek_v4_mhc as mhc
    from sglang_tpu.models.deepseek_v41.ops import mhc_exact_post as exact_ops

    def chain(residual_rows, *rest):
        kvs, pre_rows = rest[:SITES], rest[SITES:]
        residual = residual_rows.view(rows, M, D)
        outs, gates = [], []
        for s in range(SITES):
            gated = gate(
                residual, kvs[s], getattr(root, f"q{s}"), getattr(root, f"k{s}")
            )
            cfg = mhc.HcConfig(M, SINKHORN_ITERS, HC_EPS, RMS_EPS, D, True, False)
            hc = mhc.HcSubLayer(
                cfg,
                getattr(root, f"fn{s}"),
                root.scale,
                getattr(root, f"base{s}"),
                getattr(root, f"norm{s}"),
            )
            hidden = mhc.combine(hc, mhc.HcState(gated, pre_rows[s]))
            pre, post, comb = mhc.mix_stats(hc, gated)
            # The attention post on the gated residual (its rows: the hidden).
            residual = exact_ops._exact_post_op(
                hidden, gated.flatten(1), post, comb
            ).view(rows, M, D)
            outs += [hidden, pre, post, comb]
            gates.append(gated.flatten(1))
        outs.append(residual.flatten(1))
        return tuple(outs + gates) if return_gates else tuple(outs)

    return chain


def compile_chain(fn, root, name):
    from sglang_tpu.compilation.direct_compile import direct_compile

    return direct_compile(
        fn,
        model=root,
        specialization_key=lambda *args: args[0].shape,
        name=name,
        spmd_safe=True,
    )


def output_names(return_gates=True):
    names = [f"{n}{s}" for s in range(SITES) for n in ("hidden", "pre", "post", "comb")]
    names.append("residual_out")
    if return_gates:
        names += [f"gate{s}" for s in range(SITES)]
    return names


def max_ulp(a, b):
    def ordered(t):
        w = _bits(t).long()
        sign = 1 << (8 * t.element_size() - 1)
        return torch.where(w < 0, -(w & (sign - 1)), w)

    return int((ordered(a) - ordered(b)).abs().max())


def combine_alone(root, rows, site):
    """The first consumer of a site's gate rows (combine + RMSNorm) on its own."""
    from sglang.srt.models import deepseek_v4_mhc as mhc

    def program(gate_rows, pre):
        cfg = mhc.HcConfig(M, SINKHORN_ITERS, HC_EPS, RMS_EPS, D, True, False)
        hc = mhc.HcSubLayer(
            cfg,
            getattr(root, f"fn{site}"),
            root.scale,
            getattr(root, f"base{site}"),
            getattr(root, f"norm{site}"),
        )
        return (mhc.combine(hc, mhc.HcState(gate_rows.view(rows, M, D), pre)),)

    return program


def _bits(t):
    t = t.detach().cpu().contiguous()
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


def mismatches(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    return int((_bits(a) != _bits(b)).sum())


@pytest.mark.parametrize("rows", ROWS)
def test_no_relayout_in_situ(tpu, monkeypatch, rows):
    root, inputs = make_model(rows, tpu, seed=7000 + rows)
    flipped = list(inputs)
    flipped[1] = inputs[1].clone()
    flipped[1].view(torch.int16)[0, 0] ^= 0x0100
    originals, results, engaged = {}, {}, {}
    for on in (False, True):
        apply_hooks(monkeypatch, originals, on)
        calls = count_gate_ops(monkeypatch)
        for check in (True, False):
            program = compile_chain(
                make_chain(root, rows, return_gates=check),
                root,
                f"test/engram_gate_no_relayout/{rows}/{int(on)}/{int(check)}",
            )
            results[on, check] = program(*inputs)
            if on and check:
                results["control"] = program(*flipped)
        engaged[on] = sorted(set(calls))
    extend = rows >= 1024
    assert engaged[False] == ([(False, rows)] if extend else []), engaged
    assert engaged[True] == ([(True, rows)] if extend else []), engaged

    table = []
    for check in (True, False):
        for name, a, b in zip(
            output_names(check), results[False, check], results[True, check]
        ):
            table.append((check, name, mismatches(a, b), a.numel(), max_ulp(a, b)))
    control = sum(
        mismatches(a, b) for a, b in zip(results[True, True], results["control"])
    )
    for check, name, bad, total, ulp in table:
        print(
            f"rows {rows} {'check' if check else 'served'} {name:12s} "
            f"mismatches {bad} / {total} max ulp {ulp}"
        )
    print(f"rows {rows} control (kv0 bit flip) mismatches: {control}")
    assert control > 0
    if rows in BITWISE_ROWS:
        assert all(r[2] == 0 for r in table), [r for r in table if r[2]]
        return
    # Data movement only: the first site's gate rows are the same bits.
    names = output_names(True)
    gate0 = names.index("gate0")
    assert mismatches(results[False, True][gate0], results[True, True][gate0]) == 0
    # The on arm's combine is the combine on its own; the off arm's is within a bound.
    alone = compile_chain(
        combine_alone(root, rows, 0),
        root,
        f"test/engram_gate_no_relayout/{rows}/combine_alone",
    )
    hidden0 = names.index("hidden0")
    ref = alone(results[True, True][gate0], inputs[1 + SITES])[0]
    assert mismatches(ref, results[True, True][hidden0]) == 0
    for check in (True, False):
        off, on = results[False, check][hidden0], results[True, check][hidden0]
        assert max_ulp(off, on) <= MAX_HIDDEN_ULP
        assert mismatches(off, on) <= MAX_HIDDEN_FRACTION * off.numel()
    for check in (True, False):
        for name, off, on in zip(
            output_names(check), results[False, check], results[True, check]
        ):
            off32, on32 = off.float().cpu(), on.float().cpu()
            scale = float(off32.abs().max()) or 1.0
            rel = float((off32 - on32).abs().max()) / scale
            frac = mismatches(off, on) / off.numel()
            assert frac <= MAX_DOWNSTREAM_FRACTION and rel <= MAX_DOWNSTREAM_REL, (
                name,
                frac,
                rel,
            )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
