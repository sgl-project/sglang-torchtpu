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


def test_small_rows_engagement_line(caplog):
    import logging

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.ops import qb_rope

    layer = _module()
    table = torch.empty(2**19, 128, device="meta")
    x = torch.empty(12, 1280, device="meta", dtype=torch.bfloat16)
    pos = torch.empty(12, device="meta", dtype=torch.int64)
    qb_rope._LOGGED_SMALL_ROWS.clear()
    with caplog.at_level(logging.INFO, logger=qb_rope.__name__):
        with tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_SMALL_ROWS.override(True):
            supports_qb_rope(layer, x, pos, table)
            supports_qb_rope(layer, x, pos, table)  # logged once per bucket
    lines = [
        r.getMessage() for r in caplog.records if "qb_rope_small_rows" in r.getMessage()
    ]
    assert lines == ["[dsv41] site=qb_rope_small_rows tokens=12 used=True"]


@pytest.fixture(autouse=True)
def _fresh_dynamo():
    """Each case compiles the same functions at a new shape. Without a reset the
    parametrized cases pass dynamo's recompile limit (8), which fullgraph=True
    turns into a hard failure."""
    torch._dynamo.reset()
    yield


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
    edge = min(3, tokens)
    positions[:edge] = torch.tensor([4095, 4094, 0][:edge])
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
