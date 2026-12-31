# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for SGLANG_TPU_SKIP_MOE_ROUTE_PSUM op-cache isolation and plumbing."""

import ast
import importlib.util
import sys
import types
from pathlib import Path

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

OP_PATH = (
    Path(__file__).resolve().parents[3] / "sglang_tpu/moe/pallas/fused_moe_rs_op.py"
)
MOE_PATH = (
    Path(__file__).resolve().parents[3] / "sglang_tpu/moe/pallas/fused_rs/fused_moe.py"
)


def _load_op_module(monkeypatch):
    expert_tp_mod = types.ModuleType("sglang_tpu.moe.expert_tp")
    expert_tp_mod.is_fused_moe_rs_expert_tp = lambda ep, mtp, tp: False
    monkeypatch.setitem(sys.modules, "sglang_tpu", types.ModuleType("sglang_tpu"))
    monkeypatch.setitem(
        sys.modules, "sglang_tpu.moe", types.ModuleType("sglang_tpu.moe")
    )
    monkeypatch.setitem(sys.modules, "sglang_tpu.moe.expert_tp", expert_tp_mod)
    spec = importlib.util.spec_from_file_location("_test_fused_moe_rs_op_pr08", OP_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_skip_moe_route_psum_post_import_env_isolates_op_cache(monkeypatch):
    op_mod = _load_op_module(monkeypatch)
    registered = []
    forwarded_flags = []

    class _DummyOp:
        def __init__(self, name, fn):
            self.name = name
            self.fn = fn

        def register_fake(self, fake_fn):
            self.fake_fn = fake_fn

    dummy_pallas = types.SimpleNamespace(
        jax_op=lambda name, fn, **kw: (
            registered.append((name, fn)) or _DummyOp(name, fn)
        )
    )
    dummy_tpu = types.SimpleNamespace(pallas=dummy_pallas)
    monkeypatch.setattr(torch, "tpu", dummy_tpu, raising=False)
    monkeypatch.setattr(
        op_mod, "_get_mesh", lambda: types.SimpleNamespace(shape={"model": 2})
    )

    fake_fused_mod = types.ModuleType("sglang_tpu.moe.pallas.fused_rs.fused_moe")

    def _fake_fused_moe_func_rs(**kw):
        forwarded_flags.append(kw["skip_route_psum"])
        return kw["hidden_states"]

    fake_fused_mod.fused_moe_func_rs = _fake_fused_moe_func_rs
    monkeypatch.setitem(
        sys.modules, "sglang_tpu.moe.pallas", types.ModuleType("sglang_tpu.moe.pallas")
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang_tpu.moe.pallas.fused_rs",
        types.ModuleType("sglang_tpu.moe.pallas.fused_rs"),
    )
    monkeypatch.setitem(
        sys.modules, "sglang_tpu.moe.pallas.fused_rs.fused_moe", fake_fused_mod
    )
    monkeypatch.setattr(
        op_mod, "pad_moe_tokens", lambda h, w, i, padded_tokens: (h, w, i)
    )

    # 1. Default ("0") registers standard op name
    monkeypatch.delenv("SGLANG_TPU_SKIP_MOE_ROUTE_PSUM", raising=False)
    op_default = op_mod._build_fused_moe_rs_op()
    assert op_default.name == "sglang_tpu_pallas::fused_moe_rs"

    # 2. Setting env AFTER module import registers a distinct op name without collision
    monkeypatch.setenv("SGLANG_TPU_SKIP_MOE_ROUTE_PSUM", "1")
    op_skip = op_mod._build_fused_moe_rs_op()
    assert op_skip.name == "sglang_tpu_pallas::fused_moe_rs_no_route_psum"
    assert op_skip is not op_default

    # 3. Verify each wrapper forwards its bound skip_route_psum boolean explicitly
    import jax.numpy as jnp

    h = jnp.zeros((16, 4), dtype=jnp.float32)
    z = jnp.zeros((1,), dtype=jnp.float32)
    op_default.fn(h, z, z, None, None, z, z, z, z, 2, "silu", True, False, False, False)
    op_skip.fn(h, z, z, None, None, z, z, z, z, 2, "silu", True, False, False, False)
    assert forwarded_flags == [False, True]


def test_fused_moe_exposes_skip_route_psum_as_static_arg():
    tree = ast.parse(MOE_PATH.read_text())
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "fused_moe_func_rs"
    )
    arg_names = [a.arg for a in fn.args.args] + [a.arg for a in fn.args.kwonlyargs]
    assert "skip_route_psum" in arg_names
    dec_src = " ".join(ast.unparse(d) for d in fn.decorator_list)
    assert "'skip_route_psum'" in dec_src or '"skip_route_psum"' in dec_src
