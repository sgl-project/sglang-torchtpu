# SPDX-License-Identifier: Apache-2.0
import functools
import importlib.util
import os
from types import SimpleNamespace

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import pytest
import torch

from sglang.srt.layers.linear import ColumnParallelLinear
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.models.deepseek_v41.ops.qb_rope import (
    register_qb_rope_op,
    supports_qb_rope,
)

register_tpu_ci(
    est_time=120,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)


def _module():
    linear = ColumnParallelLinear.__new__(ColumnParallelLinear)
    torch.nn.Module.__init__(linear)
    linear.quant_method = Fp8LinearMethod.__new__(Fp8LinearMethod)
    linear.quant_method.use_marlin = False
    linear.quant_method.use_mxfp8 = False
    linear.quant_method.block_fp8_as_mxfp8 = False
    linear.quant_method.block_quant = True
    linear.weight_block_size = None
    linear.gather_output = False
    linear.output_size = linear.output_size_per_partition = 32768
    linear.bias = None
    linear.weight = torch.empty(1280, 32768, device="meta", dtype=torch.float8_e4m3fn)
    linear.weight_scale = torch.empty(32768, 1, device="meta")
    return SimpleNamespace(wq_b=linear, head_dim=512, n_local_heads=64)


def test_fallback_formats_and_linear_behavior():
    from sglang_tpu.envs import envs as tpu_envs

    with tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_SMALL_ROWS.override(False):
        _check_fallbacks()


def _check_fallbacks():
    layer = _module()
    x = torch.empty(24, 1280, device="meta", dtype=torch.bfloat16)
    pos = torch.empty(24, device="meta", dtype=torch.int64)
    table = torch.empty(2**19, 128, device="meta")
    assert supports_qb_rope(layer, x, pos, table)
    assert not supports_qb_rope(layer, x[:0], pos[:0], table)
    assert not supports_qb_rope(
        layer, x[:1].expand(2049, -1), pos[:1].expand(2049), table
    )
    assert not supports_qb_rope(layer, x.float(), pos, table)
    assert not supports_qb_rope(layer, x, pos[:1], table)
    assert not supports_qb_rope(layer, x, pos, table[:, :32])
    for tokens in (1, 6, 7, 12, 48, 64, 128, 163, 512):
        assert not supports_qb_rope(
            layer, x[:1].expand(tokens, -1), pos[:1].expand(tokens), table
        )
    linear = layer.wq_b
    for owner, name, value in (
        (linear, "weight", linear.weight.T),
        (linear, "weight", linear.weight.T.contiguous().T),
        (linear, "weight_scale", linear.weight_scale[:1]),
        (linear, "weight_scale", linear.weight_scale.T),
        (linear, "weight_block_size", [128, 128]),
        (linear, "bias", linear.weight_scale),
        (linear, "output_size", linear.output_size * 2),
        (linear, "gather_output", True),
        (linear.quant_method, "use_mxfp8", True),
        (linear, "quant_method", object()),
    ):
        original = getattr(owner, name)
        setattr(owner, name, value)
        assert not supports_qb_rope(layer, x, pos, table)
        setattr(owner, name, original)
    linear.register_forward_hook(lambda *_: None)
    assert not supports_qb_rope(layer, x, pos, table)


def test_small_verify_rows_need_the_flag():
    from sglang_tpu.envs import envs as tpu_envs

    layer = _module()
    table = torch.empty(2**19, 128, device="meta")

    def admits(tokens):
        x = torch.empty(tokens, 1280, device="meta", dtype=torch.bfloat16)
        pos = torch.empty(tokens, device="meta", dtype=torch.int64)
        return supports_qb_rope(layer, x, pos, table)

    with tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_SMALL_ROWS.override(False):
        assert not admits(6) and not admits(12) and admits(24)
    with tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_SMALL_ROWS.override(True):
        assert admits(6) and admits(12) and admits(24)
        assert not admits(7) and not admits(48)


def test_mid_rows_need_their_flags():
    """SGLANG_TPU_DSV41_QB_ROPE_MID_ROWS_EXACT admits exactly 144/240 and
    SGLANG_TPU_DSV41_QB_ROPE_MID_ROWS_48 exactly 48, each only with its own flag
    (the small-row flag admits neither)."""
    from sglang_tpu.envs import envs as tpu_envs

    layer = _module()
    table = torch.empty(2**19, 128, device="meta")

    def admits(tokens):
        x = torch.empty(tokens, 1280, device="meta", dtype=torch.bfloat16)
        pos = torch.empty(tokens, device="meta", dtype=torch.int64)
        return supports_qb_rope(layer, x, pos, table)

    from sglang_tpu.models.deepseek_v41.ops import qb_rope

    qb_rope._LOGGED_SMALL_ROWS.clear()  # admits(6) below logs; keep test order free
    qb_rope._LOGGED_MID_ROWS.clear()
    exact = tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_MID_ROWS_EXACT
    rows48 = tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_MID_ROWS_48
    with tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_SMALL_ROWS.override(True):
        with exact.override(False), rows48.override(False):
            assert [admits(t) for t in (48, 144, 240, 96)] == [
                False,
                False,
                False,
                True,
            ]
    with exact.override(True), rows48.override(False):
        assert [admits(t) for t in (48, 144, 240)] == [False, True, True]
    with exact.override(False), rows48.override(True):
        assert [admits(t) for t in (48, 144, 240)] == [True, False, False]
    with exact.override(True), rows48.override(True):
        assert all(admits(t) for t in (48, 144, 240, 96, 24))
        assert not admits(6) and not admits(64) and not admits(47)


def test_rows_4096_need_their_flag():
    """SGLANG_TPU_DSV41_QB_ROPE_ROWS_4096 admits exactly 4096 rows; 2048 stays
    admitted without it."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.ops import qb_rope

    layer = _module()
    table = torch.empty(2**19, 128, device="meta")

    def admits(tokens):
        x = torch.empty(tokens, 1280, device="meta", dtype=torch.bfloat16)
        pos = torch.empty(tokens, device="meta", dtype=torch.int64)
        return supports_qb_rope(layer, x, pos, table)

    qb_rope._LOGGED_MID_ROWS.clear()
    flag = tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_ROWS_4096
    with flag.override(False):
        assert [admits(t) for t in (4096, 2048)] == [False, True]
    with flag.override(True):
        assert [admits(t) for t in (4096, 2048, 4064, 8192)] == [
            True,
            True,
            False,
            False,
        ]


def test_rows_4096_fit_one_vmem_segment():
    """4096 rows use 2048's tuned block sizes and fit one resident segment."""
    from sglang_tpu.models.deepseek_v41.kernels import qb_rope as kernel

    tuned = kernel.QB_ROPE_TUNING[(7, 2048, 1280, 32768)]
    config = kernel.default_config(4096, 1280, 64)
    assert config == tuned
    assert kernel._segment_tokens(config, 4096, 1280, 64, 512) == 4096
    kernel.check_config(config, 4096, 64)


def test_draft_rows_need_the_flag_and_a_draft_layer():
    """SGLANG_TPU_DSV41_DRAFT_QB_ROPE admits 5/10 rows for DSpark draft stages only,
    and only those prepared for the chip pair."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.ops import qb_rope

    qb_rope._LOGGED_DRAFT_ROWS.clear()
    from sglang_tpu.models.deepseek_v41.qb_rope_pair import IDS_ATTR

    target = _module()
    draft = type("DSparkAttention", (SimpleNamespace,), {})(**vars(_module()))
    unpaired = type("DSparkAttention", (SimpleNamespace,), {})(**vars(_module()))
    ids = torch.zeros(2, dtype=torch.int32, device="meta")
    setattr(draft, IDS_ATTR, ids)
    setattr(target, IDS_ATTR, ids)
    table = torch.empty(2**19, 128, device="meta")

    def admits(layer, tokens):
        x = torch.empty(tokens, 1280, device="meta", dtype=torch.bfloat16)
        pos = torch.empty(tokens, device="meta", dtype=torch.int64)
        return supports_qb_rope(layer, x, pos, table)

    flag = tpu_envs.SGLANG_TPU_DSV41_DRAFT_QB_ROPE
    with flag.override(False):
        assert not admits(draft, 5) and not admits(draft, 10) and admits(draft, 24)
    with flag.override(True):
        assert admits(draft, 5) and admits(draft, 10)
        assert not admits(target, 5) and not admits(target, 10)  # target keeps its path
        assert not admits(draft, 6) and not admits(draft, 15)
        # No chip-pair ids (CHIP_SPLIT off or no pairs): the slower per-rank op is
        # never chosen for the draft.
        assert not admits(unpaired, 5) and not admits(unpaired, 10)


def _p999(t):
    """The 99.9th percentile (lower); torch.quantile rejects inputs past 2**24
    elements (4096 rows x 64 heads x 512 is 2**27)."""
    flat = t.flatten()
    return flat.kthvalue(max(1, int(0.999 * (flat.numel() - 1)) + 1)).values.item()


@pytest.mark.skipif(
    importlib.util.find_spec("torch_tpu") is None, reason="requires TorchTPU"
)
@pytest.mark.parametrize("tokens", [48, 144, 240, 4096])
def test_mid_rows_numerics_vs_unfused_and_oracle(tokens):
    """144/240 (MID_ROWS_EXACT) and 4096 (the c256 extend chunk, ROWS_4096) are
    bitwise with the unfused path; 48 (MID_ROWS_48) is not (its unfused FP8 GEMM lowers differently). Both TPU paths are compared
    with a float64 staged reference of the served math (per-row E4M3 activation
    quant as fp8_linear, channel-scaled FP8 weight, projection rounded to BF16, then
    RoPE on the last 64 channels), separately on the RoPE and the NoPE channels and
    per head (worst and mean head): the fused error must stay within 1.25x of the
    unfused one in each."""
    import torch_tpu  # noqa: F401 - registers the TPU device

    from sglang_tpu.dsv4.dsv4_attention_backend import (
        _register_rope_op,
        apply_tpu_dsv4_rope,
    )
    from sglang_tpu.fp8_linear import apply_tpu_fp8_linear
    from sglang_tpu.pallas_export import get_pallas_tpu_device_kind

    if get_pallas_tpu_device_kind() != "TPU7x":
        pytest.skip("requires TPU7x")
    generator = torch.Generator().manual_seed(11)
    x = torch.randn(tokens, 1280, generator=generator).bfloat16()
    x[0] = 0  # zero and tiny rows exercise the activation-scale floor
    x[1] *= 1e-11
    weight = (torch.randn(1280, 32768, generator=generator) * 28).to(
        torch.float8_e4m3fn
    )
    scale = torch.rand(32768, 1, generator=generator) * 0.03
    angles = torch.randn(4096, 32, generator=generator)
    table = torch.cat((angles.cos(), angles.sin()), dim=-1)
    positions = torch.randint(4096, (tokens,), generator=generator, dtype=torch.int32)
    args = tuple(t.to("tpu") for t in (x, weight, scale, positions, table))

    def unfused(x, weight, scale, positions, table):
        q = apply_tpu_fp8_linear(x, weight, scale).reshape(tokens, 64, 512)
        return apply_tpu_dsv4_rope(q, positions, table)

    _register_rope_op()
    fused_op = register_qb_rope_op()
    expected = torch.compile(unfused, backend="tpu", fullgraph=True, dynamic=False)(
        *args
    ).cpu()
    actual = torch.compile(fused_op, backend="tpu", fullgraph=True, dynamic=False)(
        *args
    ).cpu()
    bits = actual.view(torch.int16).int() - expected.view(torch.int16).int()
    if tokens in (144, 240, 4096):
        assert (bits == 0).all(), "exact buckets must match bit for bit"
    # Direct fused-vs-unfused bound in BF16 ulps of max(|fused|, |unfused|, head
    # RMS): the element's own ulp where it is large, the (row, head) RMS's ulp near
    # zero, where cancellation makes per-element ulps meaningless.
    a64, e64 = actual.double()[1:], expected.double()[1:]
    rms = e64.pow(2).mean(dim=-1, keepdim=True).sqrt()
    mag = torch.maximum(torch.maximum(a64.abs(), e64.abs()), rms).clamp_min(2.0**-126)
    ulps = (a64 - e64).abs() / torch.exp2(torch.floor(torch.log2(mag)) - 7)
    # Staged float64 reference of the served math.
    xf = x.double()
    x_scale = (xf.abs().amax(dim=1, keepdim=True) / 448.0).clamp_min(1e-12)
    xq = (xf / x_scale).float().to(torch.float8_e4m3fn).double() * x_scale
    q = (xq @ (weight.double() * scale.double().T)).bfloat16().double()
    q = q.reshape(tokens, 64, 512)
    rot = q[..., -64:].clone()
    cos = table[positions.long(), :32].double()[:, None, :]
    sin = table[positions.long(), 32:].double()[:, None, :]
    even, odd = rot[..., 0::2], rot[..., 1::2]
    q[..., -64:] = torch.stack(
        (even * cos - odd * sin, even * sin + odd * cos), dim=-1
    ).flatten(-2)
    live = slice(
        1, None
    )  # row 0 (zero) is checked for exact zeros below; row 1 (tiny) is live

    def rel(out, part):
        o, r = out.double()[live][..., part], q[live][..., part]
        return ((o - r).abs() / r.abs().clamp_min(1e-30)).median().item()

    def per_head(out):
        o, r = out.double()[live], q[live]
        err = (o - r).abs().flatten(2).amax(dim=2)  # [rows, heads]
        return err / r.abs().flatten(2).amax(dim=2).clamp_min(1e-30)

    nope, rope = slice(0, 448), slice(448, 512)
    stats = {
        name: (rel(actual, part), rel(expected, part))
        for name, part in (("nope", nope), ("rope", rope))
    }
    head_f, head_u = per_head(actual), per_head(expected)
    print(
        f"qb_rope mid rows tokens={tokens}: fused-vs-unfused differing="
        f"{(bits != 0).float().mean().item():.4f} ulps p99.9="
        f"{_p999(ulps):.2f} max={ulps.max().item():.2f} "
        f"median rel err fused/unfused nope={stats['nope'][0]:.3e}/{stats['nope'][1]:.3e} "
        f"rope={stats['rope'][0]:.3e}/{stats['rope'][1]:.3e} "
        f"worst head rel err fused/unfused={head_f.max().item():.3e}/{head_u.max().item():.3e}"
    )
    # Positive control: a broken RoPE tail (zeroed) must fail the RoPE bound.
    broken = actual.clone()
    broken[..., 448:] = 0
    assert rel(broken, rope) > stats["rope"][1] * 1.25 + 1e-4
    assert torch.isfinite(actual.float()).all()
    assert (actual[0] == 0).all(), "a zero row must project to zeros"
    # Bounds ~1.5-2x the 48-row distribution observed on this seed (p99.9 3, max 9
    # ulps); bitwise buckets read 0. A structural error is far outside: zeroing one
    # channel in every head (positive control) is ~2^7 ulps on that column.
    assert _p999(ulps) <= 4.0, _p999(ulps)
    assert ulps.max().item() <= 16.0, ulps.max()
    zeroed = a64.clone()
    zeroed[..., 7] = 0
    zeroed_ulps = (zeroed - e64).abs() / torch.exp2(
        torch.floor(
            torch.log2(
                torch.maximum(torch.maximum(zeroed.abs(), e64.abs()), rms).clamp_min(
                    2.0**-126
                )
            )
        )
        - 7
    )
    assert zeroed_ulps.max().item() > 16.0, zeroed_ulps.max()
    for name, (rel_f, rel_u) in stats.items():
        assert rel_f <= rel_u * 1.25 + 1e-4, (name, rel_f, rel_u)
    # Per head, as envelopes (cell-by-cell comparison of two independently rounded
    # errors is noise): a broken head (error ~1) fails both.
    assert head_f.max() <= head_u.max() * 1.25 + 1e-3, (head_f.max(), head_u.max())
    assert head_f.mean() <= head_u.mean() * 1.25, (head_f.mean(), head_u.mean())


def test_head_shards_are_not_admitted():
    """The fused kernel serves 64 local heads only: a column shard of wq_b (the
    TP8 layout's 8 heads, or 32) takes the module's own forward."""
    layer = _module()
    linear = layer.wq_b
    x = torch.empty(24, 1280, device="meta", dtype=torch.bfloat16)
    pos = torch.empty(24, device="meta", dtype=torch.int64)
    table = torch.empty(2**19, 128, device="meta")
    for heads in (32, 8):
        width = heads * 512
        linear.output_size_per_partition = width
        linear.weight = torch.empty(
            1280, width, device="meta", dtype=torch.float8_e4m3fn
        )
        linear.weight_scale = torch.empty(width, 1, device="meta")
        layer.n_local_heads = heads
        assert not supports_qb_rope(layer, x, pos, table)


@pytest.mark.skipif(
    importlib.util.find_spec("torch_tpu") is None, reason="requires TorchTPU"
)
@pytest.mark.parametrize(
    ("tokens", "packed", "seed", "any_rows"),
    [
        (6, False, 137, False),
        (6, True, 137, False),
        (12, False, 137, False),
        (12, True, 137, False),
        (6, False, 7, False),
        (12, True, 7, False),
        (24, False, 137, False),
        (96, True, 137, False),
        # SGLANG_TPU_DSV41_DRAFT_QB_ROPE: the DSpark draft forwards (5 / 10 rows).
        (5, False, 137, False),
        (10, True, 7, False),
        # SGLANG_TPU_DSV41_DRAFT_QB_ROPE_WIDE_ROWS: the wider draft forwards the chip
        # pair takes (20 / 40 / 80 rows per rank); the pair equals this per-rank op
        # bit for bit (test_dsv41_qb_rope_pair_jax.py), and this test compares the
        # per-rank op with the draft's unfused path under the served torch_tpu compile.
        (20, True, 137, True),
        (40, True, 7, False),
        (80, True, 137, False),
        # SGLANG_TPU_DSV41_QB_ROPE_ANY_ROWS: exact rows for ragged counts, incl.
        # a partial tile alone (6), whole + partial (12, 13), and over a block (45).
        (6, False, 137, True),
        (12, True, 137, True),
        (13, False, 7, True),
        (45, True, 7, True),
        (24, False, 137, True),
        # Block boundaries (token_block 32 below 64 rows): tails of 1 / 7 / 8 / 9 /
        # 31 rows after zero or one whole block.
        (1, False, 7, True),
        (7, True, 7, True),
        (9, False, 7, True),
        (31, True, 7, True),
        (33, False, 7, True),
        (39, True, 7, True),
    ],
)
def test_qb_rope_matches_channelwise_linear_and_rope(tokens, packed, seed, any_rows):
    from sglang_tpu.envs import envs as tpu_envs

    with tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_ANY_ROWS.override(any_rows):
        _check_qb_rope(tokens, packed, seed)


def _check_qb_rope(tokens, packed, seed):
    import torch_tpu  # noqa: F401 - registers the TPU device

    # One compile per case: the 24 parametrized cases would otherwise share one
    # dynamo cache and hit its recompile limit after 8 shapes.
    torch._dynamo.reset()

    from sglang_tpu.dsv4.dsv4_attention_backend import (
        _register_rope_op,
        apply_tpu_dsv4_rope,
    )
    from sglang_tpu.fp8_linear import apply_tpu_fp8_linear
    from sglang_tpu.pallas_export import get_pallas_tpu_device_kind

    if get_pallas_tpu_device_kind() != "TPU7x":
        pytest.skip("requires TPU7x")
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, 1280, generator=generator).bfloat16()
    x[0] = 0
    if tokens > 1:
        x[1] *= 1e-11
    weight = (torch.randn(1280, 32768, generator=generator) * 28).to(
        torch.float8_e4m3fn
    )
    scale = torch.rand(32768, 1, generator=generator) * 0.03
    angles = torch.randn(4096, 32, generator=generator)
    table = torch.cat((angles.cos(), angles.sin()), dim=-1)
    if packed:
        table = table.reshape(-1, 128)
    positions = torch.randint(4096, (tokens,), generator=generator, dtype=torch.int32)
    edges = torch.tensor([4095, 4094, 0], dtype=torch.int32)[: min(3, tokens)]
    positions[: len(edges)] = edges
    x, weight, scale, positions, table = (
        t.to("tpu") for t in (x, weight, scale, positions, table)
    )

    def unfused(x, weight, scale, positions, table):
        q = apply_tpu_fp8_linear(x, weight, scale).reshape(tokens, 64, 512)
        return apply_tpu_dsv4_rope(q, positions, table)

    _register_rope_op()
    fused = register_qb_rope_op()
    args = (x, weight, scale, positions, table)
    expected = torch.compile(unfused, backend="tpu", fullgraph=True, dynamic=False)(
        *args
    )
    actual = torch.compile(fused, backend="tpu", fullgraph=True, dynamic=False)(*args)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)
    # Raw bits too (assert_close treats +0 and -0 as equal).
    assert torch.equal(actual.cpu().view(torch.int16), expected.cpu().view(torch.int16))


@pytest.mark.skipif(
    importlib.util.find_spec("torch_tpu") is None, reason="requires TorchTPU"
)
@pytest.mark.parametrize(
    ("tokens", "any_rows"),
    [
        (6, False),
        (6, True),
        (12, True),
        (16, False),
        (32, False),
        (48, False),
        (64, False),
        (96, False),
    ],
)
def test_resident_head_is_bitwise(tokens, any_rows):
    """SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD: the head copy gives the streamed
    result bit for bit; a wrong copy (the next 4 pairs) changes it only where the
    head is read (<= 64 rows), so the head path is really taken."""
    import torch_tpu  # noqa: F401 - registers the TPU device

    from sglang_tpu.models.deepseek_v41.ops.qb_rope import _register_qb_rope_op
    from sglang_tpu.pallas_export import get_pallas_tpu_device_kind

    if get_pallas_tpu_device_kind() != "TPU7x":
        pytest.skip("requires TPU7x")
    generator = torch.Generator().manual_seed(11)
    x = torch.randn(tokens, 1280, generator=generator).bfloat16()
    weight = (torch.randn(1280, 32768, generator=generator) * 28).to(
        torch.float8_e4m3fn
    )
    scale = torch.rand(32768, 1, generator=generator) * 0.03
    angles = torch.randn(4096, 32, generator=generator)
    table = torch.cat((angles.cos(), angles.sin()), dim=-1)
    positions = torch.randint(4096, (tokens,), generator=generator, dtype=torch.int32)
    head = weight[:, :4096].contiguous()
    wrong = weight[:, 4096:8192].contiguous()
    x, weight, scale, positions, table, head, wrong = (
        t.to("tpu") for t in (x, weight, scale, positions, table, head, wrong)
    )
    args = (x, weight, scale, positions, table)
    compile_ = functools.partial(
        torch.compile, backend="tpu", fullgraph=True, dynamic=False
    )
    streamed = compile_(_register_qb_rope_op(any_rows))(*args).cpu()
    with_head = compile_(_register_qb_rope_op(any_rows, head=True))
    bits = lambda t: t.view(torch.int16)  # noqa: E731
    assert torch.equal(bits(with_head(*args, head).cpu()), bits(streamed))
    negative = bits(with_head(*args, wrong).cpu())
    assert torch.equal(negative, bits(streamed)) == (tokens > 64)


@pytest.mark.skipif(
    importlib.util.find_spec("jax") is None
    or importlib.util.find_spec("torch_tpu") is None,
    reason="requires TorchTPU",
)
@pytest.mark.parametrize(("tokens", "half"), [(32, 0), (32, 1), (16, 1)])
def test_resident_head_pair_half_is_bitwise(tokens, half):
    """Chip-pair half (32 heads at head_offset 0 / 32) with this half's head copy
    equals the streamed half bit for bit; the other half's copy does not. 16 rows
    also takes the in-VMEM row pad."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from sglang_tpu.dsv4.rope import cos_sin_rows
    from sglang_tpu.models.deepseek_v41.kernels import qb_rope
    from sglang_tpu.pallas_export import get_pallas_tpu_device_kind

    if get_pallas_tpu_device_kind() != "TPU7x" or jax.default_backend() != "tpu":
        pytest.skip("requires a TPU7x JAX backend")
    rng = np.random.default_rng(5)
    x = jnp.asarray(rng.standard_normal((tokens, 1280)), jnp.bfloat16)
    w = jnp.asarray(rng.uniform(-400, 400, (1280, 32768)), jnp.float8_e4m3fn)
    s = jnp.asarray(rng.uniform(1e-4, 1e-2, (32768,)), jnp.float32)
    ang = rng.uniform(0, 6.28, (4096, 32))
    table = jnp.asarray(np.concatenate([np.cos(ang), np.sin(ang)], 1), jnp.float32)
    pos = jnp.asarray(rng.integers(0, 4096, (tokens,)), jnp.int32)
    start = half * 32 * 512

    @jax.jit
    def run(head):
        return qb_rope.fused_qb_rope(
            x,
            w,
            s,
            cos_sin_rows(table, pos),
            exact_rows=True,
            heads=32,
            head_offset=jnp.int32(half * 32),
            head=head,
        )

    streamed = qb_rope.fused_qb_rope(
        x,
        w,
        s,
        cos_sin_rows(table, pos),
        exact_rows=True,
        heads=32,
        head_offset=jnp.int32(half * 32),
    )
    bits = lambda a: np.asarray(jax.lax.bitcast_convert_type(a, jnp.uint16))  # noqa: E731
    assert (bits(run(w[:, start : start + 4096])) == bits(streamed)).all()
    other = (1 - half) * 32 * 512
    assert not (bits(run(w[:, other : other + 4096])) == bits(streamed)).all()


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))


def _count_prims(jaxpr, name):
    """Equations named `name` in a jaxpr and every sub-jaxpr (pjit, cond, ...)."""
    total = 0
    for eqn in jaxpr.eqns:
        total += eqn.primitive.name == name
        for v in eqn.params.values():
            for sub in v if isinstance(v, (list, tuple)) else [v]:
                inner = getattr(sub, "jaxpr", sub)
                if hasattr(inner, "eqns"):
                    total += _count_prims(inner, name)
    return total


@pytest.mark.parametrize("vmem_pad", [False, True])
def test_vmem_row_pad_drops_the_xla_pads_at_144(vmem_pad, monkeypatch):
    """SGLANG_TPU_DSV41_QB_ROPE_VMEM_ROW_PAD: a one-tile 144-row call (a 160-row
    tile) pads its rows in VMEM, so the traced program has no XLA pad of qr or the
    rope rows; off, both pads stay (today's program)."""
    import jax
    import jax.numpy as jnp

    from sglang_tpu.models.deepseek_v41.kernels import qb_rope as kernel

    monkeypatch.setattr(kernel, "get_tpu_generation", lambda: 7)
    monkeypatch.setenv(
        "SGLANG_TPU_DSV41_QB_ROPE_VMEM_ROW_PAD", "1" if vmem_pad else "0"
    )
    t, rank, width = 144, 1280, 32768
    sds = jax.ShapeDtypeStruct
    jaxpr = jax.make_jaxpr(
        lambda q, w, s, r: kernel.fused_qb_rope(q, w, s, r, exact_rows=True)
    )(
        sds((t, rank), jnp.bfloat16),
        sds((rank, width), jnp.float8_e4m3fn),
        sds((width,), jnp.float32),
        sds((t, 64), jnp.float32),
    )
    assert _count_prims(jaxpr.jaxpr, "pad") == (0 if vmem_pad else 2)
