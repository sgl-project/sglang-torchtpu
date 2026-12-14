# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_SHARED_ROPE_ROWS through the torch ops on a TPU: one compiled
graph with the shared rows (csa2.rope_rows once, then csa2.inverse_rope_rows, the
dsv4_rope_rows op on kv and indexer q, and the qb_rope from-rows op) equals today's
graph (csa2.inverse_rope, dsv4_rope, the qb_rope op on positions + table) bit for
bit, at T 48 / 1024 / 4096 on a lane-packed table. Positive control: the shared
graph at other positions differs. JAX exports the custom calls on the CPU, as in
test_dsv41_qb_rope.py."""

import importlib.util
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import pytest  # noqa: E402
import torch  # noqa: E402

from sglang.test.ci.ci_register import register_tpu_ci  # noqa: E402

register_tpu_ci(
    est_time=300,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

MAX_POS = 8193


def _lane_table():
    from sglang_tpu.dsv4 import dsv4_memory_pool

    dsv4_memory_pool._ROPE_LANE_TABLE.clear()
    inv = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
    angles = torch.outer(torch.arange(MAX_POS, dtype=torch.float32), inv)
    freqs = torch.polar(torch.ones_like(angles), angles)
    return dsv4_memory_pool.get_or_build_rope_lane_table(freqs)


@pytest.mark.skipif(
    importlib.util.find_spec("torch_tpu") is None, reason="requires TorchTPU"
)
@pytest.mark.parametrize("tokens", [48, 96, 144, 192, 1024, 4096])
def test_shared_rows_graph_is_bitwise(tokens):
    import torch_tpu  # noqa: F401 - registers the TPU device

    from sglang_tpu.dsv4.dsv4_attention_backend import (
        _register_rope_op,
        _register_rope_rows_op,
        apply_tpu_dsv4_rope,
        apply_tpu_dsv4_rope_rows,
    )
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.ops import csa2
    from sglang_tpu.models.deepseek_v41.ops.qb_rope import register_qb_rope_op
    from sglang_tpu.pallas_export import get_pallas_tpu_device_kind

    if get_pallas_tpu_device_kind() != "TPU7x":
        pytest.skip("requires TPU7x")
    g = torch.Generator().manual_seed(tokens)
    x = torch.randn(tokens, 1280, generator=g).bfloat16()
    weight = (torch.randn(1280, 32768, generator=g) * 28).to(torch.float8_e4m3fn)
    scale = torch.rand(32768, 1, generator=g) * 0.03
    kv = torch.randn(tokens, 512, generator=g).bfloat16()
    iq = torch.randn(tokens, 64, 128, generator=g).bfloat16()
    positions = torch.randint(MAX_POS, (tokens,), generator=g, dtype=torch.int32)
    positions[:8] = torch.tensor(
        [0, 1, MAX_POS - 2, MAX_POS - 1, -1, MAX_POS, MAX_POS + 1, MAX_POS + 9]
    )
    table = _lane_table()
    x, weight, scale, kv, iq, positions, table = (
        t.to("tpu") for t in (x, weight, scale, kv, iq, positions, table)
    )

    with tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_ANY_ROWS.override(True):
        _register_rope_op()
        _register_rope_rows_op()
        csa2.register_csa2_ops()
        csa2.register_shared_rope_rows_ops()
        qb = register_qb_rope_op()
        qb_rows = register_qb_rope_op(from_rows=True)

    def today(x, weight, scale, kv, iq, positions, table):
        q = qb(x, weight, scale, positions, table)
        return (
            q,
            apply_tpu_dsv4_rope(kv, positions, table),
            apply_tpu_dsv4_rope(iq, positions, table),
            csa2.inverse_rope(table, positions),
        )

    def shared(x, weight, scale, kv, iq, positions, table):
        rows = csa2.rope_rows(table, positions)
        return (
            qb_rows(x, weight, scale, rows),
            apply_tpu_dsv4_rope_rows(kv, rows),
            apply_tpu_dsv4_rope_rows(iq, rows),
            csa2.inverse_rope_rows(rows),
        )

    def run(fn, *args):
        compiled = torch.compile(fn, backend="tpu", fullgraph=True, dynamic=False)
        return [t.cpu() for t in compiled(*args)]

    args = (x, weight, scale, kv, iq, positions, table)
    expected = run(today, *args)
    actual = run(shared, *args)
    bits = lambda t: t.view(torch.int16 if t.element_size() == 2 else torch.int32)  # noqa: E731
    for name, a, e in zip(("q", "kv", "index_q", "rotation"), actual, expected):
        assert a.shape == e.shape and a.dtype == e.dtype, name
        assert torch.equal(bits(a), bits(e)), name
    moved = (positions + 1) % MAX_POS
    control = run(shared, x, weight, scale, kv, iq, moved, table)
    for name, c, e in zip(("q", "kv", "index_q", "rotation"), control, expected):
        assert not torch.equal(bits(c), bits(e)), name


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
