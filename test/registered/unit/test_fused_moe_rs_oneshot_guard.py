# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for prepare_fused_moe_rs one-shot all-gather guard."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

OP_PATH = (
    Path(__file__).resolve().parents[3] / "sglang_tpu/moe/pallas/fused_moe_rs_op.py"
)


def _load_op_module(monkeypatch):
    expert_tp_mod = types.ModuleType("sglang_tpu.moe.expert_tp")
    expert_tp_mod.is_fused_moe_rs_expert_tp = lambda ep, mtp, tp: False
    monkeypatch.setitem(sys.modules, "sglang_tpu", types.ModuleType("sglang_tpu"))
    monkeypatch.setitem(
        sys.modules, "sglang_tpu.moe", types.ModuleType("sglang_tpu.moe")
    )
    monkeypatch.setitem(sys.modules, "sglang_tpu.moe.expert_tp", expert_tp_mod)
    spec = importlib.util.spec_from_file_location("_test_fused_moe_rs_op", OP_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _run_prepare(
    monkeypatch,
    *,
    expert_tp: bool,
    tp_size: int,
    moe_ep_size: int,
    tp_rank: int,
    moe_ep_rank: int,
):
    op_mod = _load_op_module(monkeypatch)

    parallel = types.SimpleNamespace(
        moe_ep_size=moe_ep_size,
        moe_tp_size=1 if not expert_tp else tp_size,
        tp_size=tp_size,
        moe_ep_rank=moe_ep_rank,
        moe_tp_rank=tp_rank,
        tp_rank=tp_rank,
    )
    rt_ctx = types.ModuleType("sglang.srt.runtime_context")
    rt_ctx.get_parallel = lambda: parallel
    monkeypatch.setitem(sys.modules, "sglang", types.ModuleType("sglang"))
    monkeypatch.setitem(sys.modules, "sglang.srt", types.ModuleType("sglang.srt"))
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", rt_ctx)

    oneshot_called = []
    oneshot_mod = types.ModuleType("sglang_tpu.oneshot_collectives")
    oneshot_mod.get_oneshot_all_gather_op = lambda sz: oneshot_called.append(sz)
    monkeypatch.setitem(sys.modules, "sglang_tpu.oneshot_collectives", oneshot_mod)

    monkeypatch.setattr(
        op_mod, "is_fused_moe_rs_expert_tp", lambda ep, mtp, tp: expert_tp
    )
    monkeypatch.setattr(op_mod, "_build_fused_moe_rs_op", lambda *a, **kw: None)

    layer = torch.nn.Module()
    layer.num_local_experts = 4
    layer.w13_weight = torch.zeros((1,), dtype=torch.float32)
    op_mod.prepare_fused_moe_rs(layer)
    return layer, oneshot_called


@pytest.mark.parametrize(
    "expert_tp,tp_size,moe_ep_size,tp_rank,moe_ep_rank,expect_oneshot",
    [
        (True, 2, 1, 1, 0, True),
        (False, 2, 2, 1, 1, True),
        (False, 4, 4, 3, 3, True),
        (False, 1, 1, 0, 0, False),
        (False, 2, 4, 1, 1, False),
        (False, 2, 2, 0, 1, False),  # DP/EP rank mismatch must stay guarded
    ],
)
def test_prepare_fused_moe_rs_oneshot_guard(
    monkeypatch, expert_tp, tp_size, moe_ep_size, tp_rank, moe_ep_rank, expect_oneshot
):
    layer, oneshot_called = _run_prepare(
        monkeypatch,
        expert_tp=expert_tp,
        tp_size=tp_size,
        moe_ep_size=moe_ep_size,
        tp_rank=tp_rank,
        moe_ep_rank=moe_ep_rank,
    )
    if expect_oneshot:
        assert oneshot_called == [tp_size]
        assert int(layer._buffers["_tpu_oneshot_rank"].item()) == tp_rank
    else:
        assert oneshot_called == []
        assert "_tpu_oneshot_rank" not in layer._buffers
