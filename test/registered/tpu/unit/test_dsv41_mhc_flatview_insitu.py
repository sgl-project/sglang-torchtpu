# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_MHC_TAIL_GATHER_FLAT and SGLANG_TPU_DSV41_MHC_STREAM_MEAN_FLAT
in situ on TPU7x: every output of a direct-compiled program shaped like the
served path is bitwise equal with each flag off and on.

The program is three chained shifted-mHC seams (ops.fused_boundary, the residual
leaves each as a [T, 4D] buffer viewed [T, 4, D]), each followed by the DSpark
capture (core's mhc_stream_mean through the TPU hook, written into an
AuxHiddenStatePacker slot as the model does). The tail form (an extend) runs the
first seam at the full T, narrows the state with core's HcState.take_rows through
the TPU DecoderTail.rows (the late-layer split at late_layer_start), then the
rest at the tail rows; the decode form (a verify) has no narrowing.

- TAIL_GATHER_FLAT gathers the narrowed residual (and the [T, 4, 4] comb) on the
  flat view; a row gather, so bitwise by construction; the test pins that the
  consumers (the next seams, the capture) are unchanged too.
- STREAM_MEAN_FLAT sums the four FP32 column slices in the order XLA reduces the
  view's stream axis. The residual streams have a wide exponent spread (comb
  near the identity), so a different order changes the mean: the test pins that
  a sequential order ((s0 + s1) + s2) + s3 is NOT bitwise on the same data
  (the comparison discriminates orders).

Both output forms run through all four flag combinations: the check form returns
every intermediate (3-D residuals included), the served form only what the served
program keeps (captures, last rows, the flat last residual), since returning a
3-D residual changes how XLA lays it out.

Engagement: the flat gather and the flat mean each log their row count in the
on arm only. Positive control: one kept row of the input residual, moved far
beyond a rounding step, changes every output on its own, in the all-off and the
all-on program.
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
TAIL_ENV = "SGLANG_TPU_DSV41_MHC_TAIL_GATHER_FLAT"
MEAN_ENV = "SGLANG_TPU_DSV41_MHC_STREAM_MEAN_FLAT"
CAPTURES = 3
# (full rows, tail rows): verify buckets (c64 24 / 48, c256 48-192) have no tail;
# extends narrow T2048 (c64 / c128) to 128 / 256 rows and T4096 (c256) to 512.
CASES = [
    (24, None),
    (48, None),
    (96, None),
    (144, None),
    (192, None),
    (2048, 128),
    (2048, 256),
    (4096, 512),
]
ARMS = ((False, False), (True, False), (False, True), (True, True))


@pytest.fixture(scope="module")
def tpu():
    if importlib.util.find_spec("torch_tpu") is None:
        pytest.skip("requires TorchTPU")
    import torch_tpu  # noqa: F401

    from sglang_tpu.models.deepseek_v41.ops import mhc as seam_ops
    from sglang_tpu.pallas_export import get_pallas_tpu_device_kind

    if get_pallas_tpu_device_kind() != "TPU7x":
        pytest.skip("measured on TPU7x")
    seam_ops.register_shifted_mhc_op()
    return torch.device("tpu")


def apply_hooks(monkeypatch, originals, tail_flat, mean_flat, mean_hook=None):
    """The served TPU hooks on these targets, wrapped by the registry's own
    _wrap_fn (as plugin load does); ``mean_hook`` swaps the stream-mean hook
    (the order control)."""
    from sglang.srt.plugins.hook_registry import HookType, _wrap_fn
    from sglang_tpu.hooks.dsv4 import tpu_dsv4_hc_split_sinkhorn
    from sglang_tpu.models.deepseek_v41 import hooks

    monkeypatch.setenv(TAIL_ENV, "1" if tail_flat else "0")
    monkeypatch.setenv(MEAN_ENV, "1" if mean_flat else "0")
    # The served stack: seams down to the smallest decode bucket (16-row pads),
    # the flat BF16 collapse.
    monkeypatch.setenv("SGLANG_TPU_DSV41_SHIFTED_MHC", "1")
    monkeypatch.setenv("SGLANG_TPU_DSV41_SHIFTED_MHC_MIN_ROWS", "1")
    monkeypatch.setenv("SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE", "1")
    monkeypatch.setenv("SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE_BF16", "1")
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
        ),
        ("sglang.kernels.ops.layernorm.mhc.mhc_combine", hooks.tpu_dsv41_hc_combine),
        (
            "sglang.kernels.ops.layernorm.mhc.mhc_stream_mean",
            mean_hook or hooks.tpu_dsv41_mhc_stream_mean,
        ),
    ]
    for target, fn in specs:
        module, attr = target.rsplit(".", 1)
        module = importlib.import_module(module)
        originals.setdefault(target, getattr(module, attr))
        monkeypatch.setattr(
            module, attr, _wrap_fn(originals[target], fn, HookType.AROUND)
        )


def count_engagements(monkeypatch):
    """Trace-time engagements of the two flat forms, by row count."""
    from sglang_tpu.models.deepseek_v41 import decoder_replay, hooks

    calls = {"gather": [], "mean": []}
    monkeypatch.setattr(
        decoder_replay,
        "_log_tail_gather_flat",
        lambda rows: calls["gather"].append(rows),
    )
    monkeypatch.setattr(
        hooks, "_log_stream_mean_flat", lambda rows: calls["mean"].append(rows)
    )
    return calls


def sequential_mean_hook(original, x, out=None):
    """Control: the flat mean in another order, ((s0 + s1) + s2) + s3."""
    m, hc, d = x.shape
    flat = x.flatten(1)
    s = [flat[:, k * d : (k + 1) * d].float() for k in range(hc)]
    y = ((((s[0] + s[1]) + s[2]) + s[3]) / hc).to(x.dtype)
    return y if out is None else out.copy_(y)


def make_model(rows, tail_rows, device, seed):
    """Parameters as one module (direct_compile lifts them as model inputs) and
    the program inputs. The residual streams have a wide exponent spread and comb
    is near the identity, so the updated streams keep it (order-sensitive mean)."""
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
    norm = RMSNorm(D, eps=NORM_EPS)
    norm.weight = torch.nn.Parameter(
        (1 + 0.1 * normal(D)).bfloat16(), requires_grad=False
    )
    root.norm = norm
    root.norm.register_buffer(
        "_tpu_shifted_mhc_mix_weight", seam_ops.pack_mix_weight(fn), persistent=False
    )
    root.to(device)
    exponent = torch.randint(-20, 21, (rows, M, D), generator=g).float()
    sign = torch.randint(0, 2, (rows, M, D), generator=g).float() * 2 - 1
    residual = (
        sign * (1 + torch.rand(rows, M, D, generator=g)) * 2**exponent
    ).bfloat16()
    keep = tail_rows or rows
    # Tail rows: an ascending selection with the bucket padding repeating a row,
    # as decoder_replay.pad_tail_rows builds it.
    picked = torch.randperm(rows, generator=g)[: max(keep - 3, 1)].sort().values
    gather = torch.cat([picked, picked[-1:].expand(keep - picked.shape[0])])
    inputs = (
        (normal(rows, D) * 0.01).bfloat16(),  # y: the sublayer rows at the seam
        residual,
        normal(rows, M).sigmoid() + HC_EPS,  # pre
        normal(rows, M).sigmoid() * 2,  # post
        (normal(rows, M, M) + 30 * torch.eye(M)).softmax(-1),  # comb ~ identity
        (normal(keep, D) * 0.01).bfloat16(),  # the tail sublayer's update
        gather.to(torch.int32),
        torch.arange(keep, dtype=torch.int64),  # tail positions
    )
    return root, tuple(t.to(device) for t in inputs)


def _hc(root):
    from sglang.srt.models.deepseek_v4_mhc import HcConfig, HcSubLayer

    cfg = HcConfig(M, SINKHORN_ITERS, HC_EPS, RMS_EPS, D, True, False)
    return HcSubLayer(cfg, root.fn, root.scale, root.base, root.norm)


SERVED_OUTPUTS = ("captures", "last_rows", "last_residual")
OUTPUTS = (
    "narrowed_residual",
    "narrowed_rows",
    "narrowed_pre",
    "narrowed_post",
    "narrowed_comb",
    "seam1_residual",
    "seam1_rows",
    "seam2_residual",
    "seam2_rows",
    "captures",
)


def make_program(root, rows, tail_rows, served=False):
    """``served``: return only what the served program keeps (the captures, the
    last seam's rows and its residual as the flat buffer): a 3-D residual output
    would itself be materialized in a 3-D layout."""
    from sglang.srt.layers.aux_hidden_states import AuxHiddenStatePacker
    from sglang.srt.models.deepseek_v4_mhc import HcNextBoundary
    from sglang_tpu.models.deepseek_v41.decoder_replay import DecoderTail
    from sglang_tpu.models.deepseek_v41.ops import mhc as seam_ops

    def program(y, residual, pre, post, comb, update, gather, positions):
        import sglang.kernels.ops.layernorm.mhc as mhc_ops

        hc = _hc(root)  # read at trace time: direct_compile swaps the parameters
        boundary = HcNextBoundary(root.norm, False, True, hc)
        packer = AuxHiddenStatePacker(CAPTURES)

        def capture(state):
            aux = state.residual
            mhc_ops.mhc_stream_mean(aux, out=packer.slot(aux[:, 0]))

        state = seam_ops.fused_boundary(
            hc, y, residual, (pre, post, comb), boundary, hc
        )
        assert state is not None, "the shifted seam declined"
        if tail_rows is not None:
            tail = DecoderTail(gather=gather, positions=positions, num_tokens=rows)
            state = state.take_rows(tail.rows)
        narrowed = state
        capture(state)
        outs = []
        for _ in range(2):
            y_next = (state.input.rows.float() * 0.01 + update.float()).bfloat16()
            state = seam_ops.fused_boundary(
                hc, y_next, state.residual, state.stats, boundary, hc
            )
            assert state is not None, "the shifted seam declined"
            capture(state)
            outs += [state.residual, state.input.rows]
        if served:
            return packer.finalize(), state.input.rows, state.residual.flatten(1)
        return (
            narrowed.residual,
            narrowed.input.rows,
            *narrowed.stats,
            *outs,
            packer.finalize(),
        )

    return program


def compile_program(fn, root, name):
    from sglang_tpu.compilation.direct_compile import direct_compile

    return direct_compile(
        fn,
        model=root,
        specialization_key=lambda *args: args[0].shape,
        name=name,
        spmd_safe=True,
    )


def bits(t):
    t = t.detach().cpu().contiguous()
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


def mismatches(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    return int((bits(a) != bits(b)).sum())


def run_arms(
    device, monkeypatch, rows, tail_rows, arms=ARMS, mean_hook=None, served=False
):
    """Compile and run the program per arm (``served``: the served output form);
    returns ({arm: outputs}, {arm: calls}, {arm: compiled}, root, inputs)."""
    root, inputs = make_model(
        rows, tail_rows, device, seed=3000 + rows + (tail_rows or 0)
    )
    originals, outs, calls, programs = {}, {}, {}, {}
    for arm in arms:
        apply_hooks(monkeypatch, originals, *arm, mean_hook=mean_hook)
        calls[arm] = count_engagements(monkeypatch)
        name = f"test/mhc_flatview/{rows}/{tail_rows}/{int(arm[0])}{int(arm[1])}"
        name += "/served" if served else "/check"
        if mean_hook is not None:
            name += "/control"
        programs[arm] = compile_program(
            make_program(root, rows, tail_rows, served=served), root, name
        )
        outs[arm] = programs[arm](*inputs)
    return outs, calls, programs, root, inputs


def perturbed(inputs):
    """The residual with one kept row moved by far more than a rounding step in
    every element (halved and offset by 3), so it survives every later rounding."""
    flipped = list(inputs)
    residual = flipped[1].clone()
    row = int(inputs[6][0])
    residual[row] = (residual[row].float() * 0.5 + 3.0).bfloat16()
    flipped[1] = residual
    return flipped


@pytest.mark.parametrize("served", [False, True], ids=["check", "served"])
@pytest.mark.parametrize("rows,tail_rows", CASES)
def test_flatview_in_situ(tpu, monkeypatch, rows, tail_rows, served):
    names = SERVED_OUTPUTS if served else OUTPUTS
    outs, calls, programs, _, inputs = run_arms(
        tpu, monkeypatch, rows, tail_rows, served=served
    )
    keep = tail_rows or rows
    base = outs[False, False]
    table = {}
    for arm in ARMS[1:]:
        table[arm] = {
            name: mismatches(a, b)
            for name, a, b in zip(names, base, outs[arm], strict=True)
        }
        print(f"rows {rows} tail {tail_rows} served {served} arm {arm}: {table[arm]}")
    # Engagement: the flat gather narrows the 3-D residual and comb once (tail
    # only); the flat mean runs at every capture.
    for (tail_flat, mean_flat), got in calls.items():
        want_gather = [keep, keep] if tail_flat and tail_rows is not None else []
        assert got["gather"] == want_gather, (tail_flat, mean_flat, got)
        assert got["mean"] == ([keep] * CAPTURES if mean_flat else []), got
    # Order control: a sequential flat mean is not bitwise on the same data.
    control, _, _, _, _ = run_arms(
        tpu,
        monkeypatch,
        rows,
        tail_rows,
        arms=((False, True),),
        mean_hook=sequential_mean_hook,
        served=served,
    )
    cap = names.index("captures")
    control_bad = mismatches(control[False, True][cap], base[cap])
    print(f"rows {rows} tail {tail_rows} served {served} sequential: {control_bad}")
    # Positive control: a kept row's residual, perturbed beyond rounding, reaches
    # every output that depends on it (each checked on its own), in both the
    # all-off and the all-on program.
    flipped = perturbed(inputs)
    unseen = {}
    for arm in ((False, False), (True, True)):
        changed = programs[arm](*flipped)
        for name, a, b in zip(names, changed, outs[arm], strict=True):
            if mismatches(a, b) == 0:
                unseen.setdefault(arm, []).append(name)
    print(f"rows {rows} tail {tail_rows} served {served} unseen perturbation: {unseen}")
    assert all(not any(t.values()) for t in table.values()), table
    assert control_bad > 0, "the stream-mean comparison does not discriminate orders"
    assert not unseen, unseen


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
