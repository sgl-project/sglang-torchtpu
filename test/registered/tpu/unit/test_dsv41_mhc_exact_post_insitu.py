# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_MHC_EXACT_POST in situ: inside a direct-compiled program
shaped like the served declined boundaries, the post's own outputs (residual
streams, combined rows, normalized hidden) are bitwise equal with the flag off
(TorchTPU's XLA lowering of the torch post) and on (the exact kernel), and the
kernel engages in the on arm.

The flag is NOT end-to-end bitwise: with it off, XLA changes the numerics of
the f32 reductions that read the post's output in the same program (the next
layer's mix_stats, hc_head_torch; under MHC_FLAT_COLLAPSE at T4096 also the next
layer's combine + RMSNorm hidden, by 1 BF16 ulp), so those differ. With it on they equal the
same reductions compiled on the kernel's output as an input. The test pins that:
in the on arm mix_stats and the final tail (combine, hc_head, RMSNorms) match
those compiles bitwise, and the FP32
mix_stats outputs stay within a small f32-ulp bound of the off arm.

Programs (real core functions from deepseek_v4_mhc, real RMSNorm, the TPU hooks
applied through the hook registry's own wrapper, as plugin load does):

(a) seam -> declined MoE post -> Engram-like residual update -> next layer:
    ops.fused_boundary (shifted seam, next boundary given), then
    deepseek_v4_mhc._post_fusion(next=None) -> post, then
    state.with_residual(residual + engram_rows), then the next layer's
    combine (pre from the previous post) and mix_stats.
(b) the final-layer form: post -> mhc_combine(rows, last_pre) -> RMSNorm, plus
    the hc_head_torch form -> RMSNorm.

Gaps against the served model: the MoE / Engram outputs are inputs here (the
MoE rows derive from the seam's normalized rows by one add, the Engram update
is a BF16 residual add), and the program is these few ops, not a whole
decoder forward, so XLA's fusion context around the post is smaller.
"""

import importlib
import importlib.util
import os
import sys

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
RMS_EPS, HC_EPS, NORM_EPS, SINKHORN_ITERS = 1e-6, 1e-6, 1e-6, 20
ENV = "SGLANG_TPU_DSV41_MHC_EXACT_POST"
ROWS = [96, 144, 192, 4096]


@pytest.fixture(scope="module")
def tpu():
    if importlib.util.find_spec("torch_tpu") is None:
        pytest.skip("requires TorchTPU")
    import torch_tpu  # noqa: F401

    from sglang_tpu.models.deepseek_v41.ops import mhc as seam_ops
    from sglang_tpu.models.deepseek_v41.ops import mhc_exact_post as exact_ops
    from sglang_tpu.pallas_export import get_pallas_tpu_device_kind

    if get_pallas_tpu_device_kind() != "TPU7x":
        pytest.skip("the shifted seam and the sum-order table need TPU7x")
    seam_ops.register_shifted_mhc_op()
    exact_ops.register_exact_post_op()
    return torch.device("tpu")


def _apply_hooks(monkeypatch, originals, on, flat):
    """The served TPU hooks on these targets, wrapped by the registry's own
    _wrap_fn; the exact post only from exact_post_hook_specs() with the flag."""
    from sglang.srt.plugins.hook_registry import HookType, _wrap_fn
    from sglang_tpu.hooks.dsv4 import tpu_dsv4_hc_split_sinkhorn
    from sglang_tpu.models.deepseek_v41 import hooks

    monkeypatch.setenv(ENV, "1" if on else "0")
    # The served recipes set MHC_FLAT_COLLAPSE (mhc_combine sums FP32 column slices
    # instead of the view lowering's BF16-rounded products); both forms are tested.
    monkeypatch.setenv("SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE", "1" if flat else "0")
    # The env defaults the TPU DeepSeek-V4 resolution hook sets for a served model
    # (sglang_tpu/hooks/dsv4.py): no TileLang / DeepGEMM mHC paths.
    for name in (
        "SGLANG_OPT_USE_TILELANG_MHC_POST",
        "SGLANG_OPT_USE_TILELANG_MHC_PRE",
        "SGLANG_OPT_DEEPGEMM_HC_PRENORM",
        "SGLANG_OPT_FUSE_MHC_POST_PRE",
    ):
        monkeypatch.setenv(name, "0")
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
            "sglang.srt.models.deepseek_v4_mhc._post_fusion",
            hooks.tpu_dsv41_shifted_mhc,
            HookType.AROUND,
        ),
    ]
    exact = [s for s in hooks.exact_post_hook_specs() if s[2] is HookType.AROUND]
    assert bool(exact) == on
    targets = {"sglang.srt.models.deepseek_v4_mhc.post"}
    for target in targets | {s[0] for s in specs}:
        module, attr = target.rsplit(".", 1)
        module = importlib.import_module(module)
        originals.setdefault(target, getattr(module, attr))
        monkeypatch.setattr(module, attr, originals[target])
    for target, fn, kind in specs + exact:
        module, attr = target.rsplit(".", 1)
        module = importlib.import_module(module)
        monkeypatch.setattr(module, attr, _wrap_fn(originals[target], fn, kind))


def _counting_op(monkeypatch):
    """Count trace-time calls of the exact post op (its engagement)."""
    from sglang_tpu.models.deepseek_v41.ops import mhc_exact_post as exact_ops

    real, calls = exact_ops._exact_post_op, []

    def op(*args):
        calls.append(tuple(args[0].shape))
        return real(*args)

    monkeypatch.setattr(exact_ops, "_exact_post_op", op)
    return calls


def _model(rows, device, seed):
    """Parameters as one module (direct_compile lifts them as model inputs)."""
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang_tpu.models.deepseek_v41.ops import mhc as seam_ops

    g = torch.Generator().manual_seed(seed)

    def normal(*shape):
        return torch.randn(shape, generator=g)

    fn = normal(M * (M + 2), M * D) * 0.01
    root = torch.nn.Module()
    root.register_parameter("fn", torch.nn.Parameter(fn, requires_grad=False))
    root.register_parameter(
        "scale", torch.nn.Parameter(torch.tensor([0.1, 0.2, 0.3]), requires_grad=False)
    )
    root.register_parameter(
        "base", torch.nn.Parameter(normal(M * (M + 2)) * 0.1, requires_grad=False)
    )
    for name in ("norm", "final_norm"):
        norm = RMSNorm(D, eps=NORM_EPS)
        norm.weight = torch.nn.Parameter(
            (1 + 0.1 * normal(D)).bfloat16(), requires_grad=False
        )
        setattr(root, name, norm)
    root.norm.register_buffer(
        "_tpu_shifted_mhc_mix_weight", seam_ops.pack_mix_weight(fn), persistent=False
    )
    root.register_parameter(
        "head_fn", torch.nn.Parameter(normal(M, M * D) * 0.01, requires_grad=False)
    )
    root.register_parameter(
        "head_scale", torch.nn.Parameter(torch.tensor([0.5]), requires_grad=False)
    )
    root.register_parameter(
        "head_base", torch.nn.Parameter(normal(M) * 0.1, requires_grad=False)
    )
    root.to(device)
    inputs = (
        (normal(rows, D) * 0.5).bfloat16(),  # y: the sublayer rows at the seam
        (normal(rows, M, D) * 0.5).bfloat16(),  # residual
        normal(rows, M).sigmoid() + HC_EPS,  # pre
        normal(rows, M).sigmoid() * 2,  # post
        normal(rows, M, M).softmax(-1),  # comb
        (normal(rows, D) * 0.5).bfloat16(),  # MoE rows (added to the normed rows)
        (normal(rows, M, D) * 0.05).bfloat16(),  # Engram-like residual update
        normal(rows, M).sigmoid() + HC_EPS,  # last_pre (final layer)
    )
    return root, tuple(t.to(device) for t in inputs)


def _hc(root):
    from sglang.srt.models.deepseek_v4_mhc import HcConfig, HcSubLayer

    cfg = HcConfig(M, SINKHORN_ITERS, HC_EPS, RMS_EPS, D, True, False)
    return HcSubLayer(cfg, root.fn, root.scale, root.base, root.norm)


def _programs(root):
    from sglang.srt.models import deepseek_v4 as v4
    from sglang.srt.models import deepseek_v4_mhc as mhc
    from sglang.srt.models.deepseek_v4_mhc import HcNextBoundary
    from sglang_tpu.models.deepseek_v41.ops import mhc as seam_ops

    def declined_boundary_chain(y, residual, pre, post, comb, moe, engram, last_pre):
        hc = _hc(root)  # read at trace time: direct_compile swaps the parameters
        boundary = HcNextBoundary(root.norm, False, True, hc)
        seam = seam_ops.fused_boundary(hc, y, residual, (pre, post, comb), boundary, hc)
        assert seam is not None, "the shifted seam declined"
        rows = (seam.input.rows + moe).to(torch.bfloat16)  # the MoE output
        declined = mhc._post_fusion(hc, rows, seam.residual, seam.stats, None)
        updated = declined.with_residual(declined.residual + engram)  # Engram
        hidden = mhc.combine(hc, updated)
        next_pre, next_post, next_comb = mhc.mix_stats(hc, updated.residual)
        return (
            seam.residual,
            declined.residual,
            updated.residual,
            hidden,
            next_pre,
            next_post,
            next_comb,
        )

    def final_layer_chain(y, residual, pre, post, comb, moe, engram, last_pre):
        from sglang.kernels.ops.layernorm.mhc import mhc_combine

        streams = mhc.post(_hc(root).cfg, moe, residual, post, comb)
        combined = mhc_combine(streams.flatten(1), last_pre, M, streams.dtype)
        head = v4.hc_head_torch(
            streams,
            root.head_fn,
            root.head_scale,
            root.head_base,
            norm_eps=RMS_EPS,
            hc_eps=HC_EPS,
        )
        return streams, combined, root.final_norm(combined), root.final_norm(head)

    return {"declined": declined_boundary_chain, "final": final_layer_chain}


def _compile(fn, root, name):
    from sglang_tpu.compilation.direct_compile import direct_compile

    return direct_compile(
        fn,
        model=root,
        specialization_key=lambda *args: args[0].shape,
        name=name,
        spmd_safe=True,
    )


OUTPUTS = {
    "declined": (
        "seam_residual",
        "declined_residual",
        "engram_residual",
        "next_hidden",
        "next_pre",
        "next_post",
        "next_comb",
    ),
    "final": ("final_streams", "combined", "final_hidden", "hc_head_hidden"),
}


# Reductions over the post's output that XLA fuses with the torch post in the off
# arm. The FP32 mix_stats outputs get an f32-ulp bound (measured on TPU7x: <= 9).
# The BF16 hc_head hidden (not on DSV4.1's served path, which is mhc_combine) has
# no ulp bound: in the on arm it must equal the final tail compiled on the streams.
REDUCTIONS = ("next_pre", "next_post", "next_comb", "hc_head_hidden")
F32_REDUCTIONS = REDUCTIONS[:3]
MAX_REDUCTION_ULP = 16
# Under MHC_FLAT_COLLAPSE the next layer's combine + RMSNorm (BF16) is fused with
# the torch post in the off arm too, which can move a few elements by 1 BF16 ulp.
# Bounded: at most 1 ulp on at most 1e-4 of elements.
FLAT_HIDDEN = "next_hidden"
MAX_FLAT_HIDDEN_ULP = 1
MAX_FLAT_HIDDEN_FRACTION = 1e-4


def _ordered(t):
    """Bits as integers ordered like the floats (ulp distance)."""
    b = _bits(t).long()
    sign = 1 << (8 * t.element_size() - 1)
    return torch.where(b < 0, -(b & (sign - 1)), b)


def _bits(t):
    t = t.detach().cpu().contiguous()
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


@pytest.mark.parametrize("flat", [True, False], ids=["flat", "view"])
@pytest.mark.parametrize("rows", ROWS)
def test_exact_post_in_situ(tpu, monkeypatch, rows, flat):
    from sglang_tpu.models.deepseek_v41.kernels.mhc import exact_post as kernel

    assert kernel.sum_order(rows) is not None
    root, inputs = _model(rows, tpu, seed=1000 + rows)
    originals = {}
    results = {}
    for on in (False, True):
        _apply_hooks(monkeypatch, originals, on, flat)
        calls = _counting_op(monkeypatch)
        arm = {}
        for name, fn in _programs(root).items():
            compiled = _compile(
                fn, root, f"test/exact_post_insitu/{name}/{int(on)}/{int(flat)}"
            )
            arm[name] = (compiled, compiled(*inputs))
        # The declined MoE post and the final post each run the kernel once.
        assert calls == ([(rows, D), (rows, D)] if on else []), calls
        results[on] = arm

    # Every output of both programs, then one assert, so a failure names them all.
    table = []
    for name, (_, off) in results[False].items():
        on = results[True][name][1]
        for index, (a, b) in enumerate(zip(off, on, strict=True)):
            assert a.shape == b.shape and a.dtype == b.dtype, (name, index)
            diff = _bits(a) != _bits(b)
            ulp = 0
            if diff.any():
                ulp = int((_ordered(a) - _ordered(b)).abs().max())
            table.append((name, OUTPUTS[name][index], int(diff.sum()), a.numel(), ulp))
    # Diagnostic: the next layer's mix stats compiled alone on the off arm's
    # updated residual (which arm, if any, matches the op in isolation).
    from sglang.srt.models import deepseek_v4_mhc as mhc

    alone = _compile(
        lambda residual: mhc.mix_stats(_hc(root), residual),
        root,
        f"test/exact_post_insitu/mix_stats_alone/{int(flat)}",
    )(results[False]["declined"][1][2])
    alone_mismatch = {}
    for k, stat in enumerate(("next_pre", "next_post", "next_comb")):
        for on in (False, True):
            got = results[on]["declined"][1][4 + k]
            alone_mismatch[stat, on] = int((_bits(alone[k]) != _bits(got)).sum())
            print(
                f"rows {rows} mix_stats alone vs {'on' if on else 'off'} {stat}: "
                f"{alone_mismatch[stat, on]} mismatches"
            )
    # The final layer's consumers of the post (mhc_combine, hc_head_torch, the
    # RMSNorms) compiled on the streams as a program input: the on arm's kernel
    # output is an opaque custom call, so its consumers must compile the same.
    # The kernel returns [T, 4D] and the post views it as [T, 4, D], so the tail
    # takes the flat streams and views them in-graph: a 3-D program input gets
    # XLA's default [T, 4, D] layout, and hc_head's reduction then tiles
    # differently at some T (T144 / T4096 on TPU7x).
    from sglang.kernels.ops.layernorm.mhc import mhc_combine
    from sglang.srt.models import deepseek_v4 as v4

    def final_tail(flat_streams, last_pre):
        streams = flat_streams.view(rows, M, D)
        combined = mhc_combine(streams.flatten(1), last_pre, M, streams.dtype)
        head = v4.hc_head_torch(
            streams,
            root.head_fn,
            root.head_scale,
            root.head_base,
            norm_eps=RMS_EPS,
            hc_eps=HC_EPS,
        )
        return combined, root.final_norm(combined), root.final_norm(head)

    tail_program = _compile(
        final_tail, root, f"test/exact_post_insitu/final_tail/{int(flat)}"
    )
    tail = tail_program(results[True]["final"][1][0].flatten(1), inputs[7])
    # Negative control: one ulp off in every element of the first row must show
    # in the tail comparison (it is not a tautology of compiling the same thing
    # twice; a whole row so no single rounding can absorb it).
    nudged = results[True]["final"][1][0].clone()
    words = nudged.view(torch.int16 if nudged.element_size() == 2 else torch.int32)
    words[0] ^= 1
    nudged_tail = tail_program(nudged.flatten(1), inputs[7])
    nudged_mismatch = sum(
        int((_bits(t) != _bits(got)).sum())
        for t, got in zip(nudged_tail, results[True]["final"][1][1:], strict=True)
    )
    print(f"rows {rows} final tail on nudged streams vs on: {nudged_mismatch}")
    tail_mismatch = {
        name: int((_bits(t) != _bits(got)).sum())
        for name, t, got in zip(
            ("combined", "final_hidden", "hc_head_hidden"),
            tail,
            results[True]["final"][1][1:],
            strict=True,
        )
    }
    print(f"rows {rows} final tail on the streams vs on: {tail_mismatch}")
    for row in table:
        print("rows %d %-9s %-18s mismatches %d / %d  max ulp %d" % (rows, *row))
    # Positive control: one flipped bit in the MoE rows reaches the outputs the
    # comparison above checks, in both arms.
    flipped = list(inputs)
    moe = flipped[5].clone()
    moe.view(torch.int16)[0, 0] ^= 0x0080
    flipped[5] = moe
    for on in (False, True):
        for name, (compiled, base) in results[on].items():
            changed = compiled(*flipped)
            first_post = 1 if name == "declined" else 0
            assert (_bits(changed[first_post]) != _bits(base[first_post])).any(), (
                name,
                on,
            )

    # The post's own outputs: bitwise. The f32 reductions over them: the on arm
    # equals the standalone compile, and the off arm (XLA-fused) is a few ulp off.
    loose = REDUCTIONS + ((FLAT_HIDDEN,) if flat else ())
    exact = [r for r in table if r[1] not in loose]
    assert all(r[2] == 0 for r in exact), [r for r in exact if r[2]]
    if flat:
        hidden = [r for r in table if r[1] == FLAT_HIDDEN]
        assert all(
            r[4] <= MAX_FLAT_HIDDEN_ULP and r[2] <= MAX_FLAT_HIDDEN_FRACTION * r[3]
            for r in hidden
        ), hidden
    assert all(alone_mismatch[s, True] == 0 for s in F32_REDUCTIONS), alone_mismatch
    assert not any(tail_mismatch.values()), tail_mismatch
    assert nudged_mismatch > 0, "negative control: a 1-ulp stream change went unseen"
    reduced = [r for r in table if r[1] in F32_REDUCTIONS]
    assert all(r[4] <= MAX_REDUCTION_ULP for r in reduced), reduced


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
