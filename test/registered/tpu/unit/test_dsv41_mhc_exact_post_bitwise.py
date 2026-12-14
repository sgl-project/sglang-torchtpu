# SPDX-License-Identifier: Apache-2.0
"""The exact mHC post op (SGLANG_TPU_DSV41_MHC_EXACT_POST) against TorchTPU's
compiled torch post (deepseek_v4_mhc.post_torch_impl): raw BF16 bits equal at
pairwise- and sequential-order row counts, with positive controls."""

import importlib.util
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest
import torch

from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.models.deepseek_v41.kernels.mhc import exact_post as kernel
from sglang_tpu.models.deepseek_v41.ops import mhc_exact_post as ops

register_tpu_ci(
    est_time=180,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

M, D = 4, 5120


def post_torch_impl(x, residual, post_mix, comb):  # deepseek_v4_mhc.post, verbatim
    return (
        post_mix.unsqueeze(-1) * x.unsqueeze(1)
        + (comb.unsqueeze(-1) * residual.unsqueeze(2)).sum(dim=1)
    ).type_as(x)


@pytest.fixture(scope="module")
def tpu():
    if importlib.util.find_spec("torch_tpu") is None:
        pytest.skip("requires TorchTPU")
    import torch_tpu  # noqa: F401

    from sglang_tpu.pallas_export import get_pallas_tpu_device_kind

    if get_pallas_tpu_device_kind() != "TPU7x":
        pytest.skip("the sum-order table was measured on TPU7x")
    ops.register_exact_post_op()
    return torch.device("tpu")


def _inputs(rows):
    g = torch.Generator().manual_seed(9100 + rows)
    x = torch.randn(rows, D, generator=g).to(torch.bfloat16)
    residual = torch.randn(rows, M, D, generator=g).to(torch.bfloat16)
    post = 2 * torch.sigmoid(torch.randn(rows, M, generator=g))
    comb = torch.softmax(torch.randn(rows, M, M, generator=g), dim=-1)
    return x, residual, post, comb


def _emulate(order, x, residual, post, comb):
    """Host FP32 emulation (IEEE, one rounding per op) of the torch post in
    ``order``."""
    xf, rf = x.float().numpy(), residual.float().numpy()
    scaled = post.numpy()[:, :, None] * xf[:, None, :]
    terms = [comb.numpy()[:, i, :, None] * rf[:, i, None, :] for i in range(M)]
    if order == "pair":
        mixed = (terms[0] + terms[1]) + (terms[2] + terms[3])
    else:
        mixed = ((terms[0] + terms[1]) + terms[2]) + terms[3]
    return torch.from_numpy(scaled + mixed).to(torch.bfloat16)


def _bits(t):
    return t.contiguous().view(torch.int16).numpy().view(np.uint16)


@pytest.mark.parametrize("rows", [48, 96, 144, 1024, 4096])
def test_bitwise_with_torchtpu_post(tpu, rows):
    order = kernel.sum_order(rows)
    assert order is not None
    host = _inputs(rows)
    x, residual, post, comb = (t.to(tpu) for t in host)
    torch_post = torch.compile(
        post_torch_impl, backend="tpu", fullgraph=True, dynamic=False
    )
    want = _bits(torch_post(x, residual, post, comb).cpu())
    got = _bits(ops._exact_post_op(x, residual.flatten(1), post, comb).cpu())
    assert got.shape == (rows, M * D) and (got.reshape(want.shape) == want).all()

    # Positive controls: the comparison sees a one-bit input change, and the
    # other sum order is not bitwise equal at these inputs.
    assert (_bits(_emulate(order, *host)) == want).all()
    other = "seq" if order == "pair" else "pair"
    assert (_bits(_emulate(other, *host)) != want).any()
    flipped = host[0].clone()
    flipped.view(torch.int16)[0, 0] ^= 0x0080
    got_flipped = _bits(
        ops._exact_post_op(flipped.to(tpu), residual.flatten(1), post, comb).cpu()
    )
    assert (got_flipped != got).any()


def test_hook_serves_the_post(tpu):
    from types import SimpleNamespace

    cfg = SimpleNamespace(mult=M, hidden=D)
    x, residual, post, comb = (t.to(tpu) for t in _inputs(96))
    out = ops.tpu_dsv41_mhc_exact_post(
        lambda *a: pytest.fail("must not fall back"), cfg, x, residual, post, comb
    )
    assert out.shape == residual.shape and out.dtype == torch.bfloat16
    unmeasured = _inputs(120)
    fallback = ops.tpu_dsv41_mhc_exact_post(
        lambda *a: "original", cfg, *(t.to(tpu) for t in unmeasured)
    )
    assert fallback == "original"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
