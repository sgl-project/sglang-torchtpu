# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for TpuFp8LmHeadMethod row chunking."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.fp8_lm_head import _MAX_M_PER_CALL, TpuFp8LmHeadMethod

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    ("shape", "with_bias", "expected_chunks"),
    [
        ((1, 16), False, [1]),
        ((_MAX_M_PER_CALL, 16), False, [_MAX_M_PER_CALL]),
        ((_MAX_M_PER_CALL + 1, 16), True, [_MAX_M_PER_CALL, 1]),
        ((2, _MAX_M_PER_CALL + 100, 16), True, [_MAX_M_PER_CALL, _MAX_M_PER_CALL, 200]),
    ],
)
def test_fp8_lm_head_chunks_rows_under_vmem_cap(
    shape: tuple[int, ...], with_bias: bool, expected_chunks: list[int]
) -> None:
    torch.manual_seed(0)
    vocab_rows = 37
    padded_vocab = 64
    hidden = shape[-1]

    w8k = torch.randn(hidden, padded_vocab, dtype=torch.float32)
    scale = torch.randn(1, padded_vocab, dtype=torch.float32)
    layer = SimpleNamespace(fp8_w8k=w8k, fp8_scale=scale)

    seen_rows: list[int] = []

    def fake_op(
        x_chunk: torch.Tensor, w: torch.Tensor, s: torch.Tensor
    ) -> torch.Tensor:
        seen_rows.append(int(x_chunk.shape[0]))
        return (x_chunk @ w) * s

    method = object.__new__(TpuFp8LmHeadMethod)
    method.vocab_rows = vocab_rows
    method._op = fake_op

    x = torch.randn(*shape, dtype=torch.float32)
    bias = torch.randn(vocab_rows, dtype=torch.float32) if with_bias else None

    out = method.apply(layer, x, bias=bias)
    expected = ((x.reshape(-1, hidden) @ w8k) * scale)[:, :vocab_rows]
    if bias is not None:
        expected = expected + bias
    expected = expected.reshape(*shape[:-1], vocab_rows)

    assert seen_rows == expected_chunks
    assert all(rows <= _MAX_M_PER_CALL for rows in seen_rows)
    assert torch.allclose(out, expected, atol=1e-5, rtol=1e-5)
