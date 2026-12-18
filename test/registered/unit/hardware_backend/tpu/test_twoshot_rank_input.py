"""SGLANG_TPU_DSV41_TWOSHOT_RANK_INPUT: the two-shot all-reduce kernel takes each
rank's mesh position as an input instead of lax.axis_index. The default build
keeps axis_index; the rank-input build has no axis_index in the kernel and lowers
for TPU; the op wiring passes this rank's [1] int32 only when the env is on."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest

from sglang_tpu import twoshot_all_reduce

_LOWER = textwrap.dedent(
    """
    import os
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    import jax, jax.numpy as jnp, numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import sglang_tpu.pallas_export as pallas_export
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export
    from sglang_tpu.kernels.twoshot_all_reduce import twoshot_all_reduce
    pallas_export.get_torch_tpu_device_kind = lambda: "TPU7x"
    W = 8
    mesh = Mesh(np.array(jax.devices()[:W]), ("model",))
    S = lambda shape, dt: jax.ShapeDtypeStruct(shape, dt, sharding=NamedSharding(mesh, P("model")))
    x = S((W * 6, 5120), jnp.bfloat16)
    r = S((W,), jnp.int32)
    plain = jax.shard_map(lambda a: twoshot_all_reduce(a, world_size=W), mesh=mesh,
                          in_specs=(P("model"),), out_specs=P(), check_vma=False)
    ranked = jax.shard_map(lambda a, k: twoshot_all_reduce(a, world_size=W, rank=k), mesh=mesh,
                           in_specs=(P("model"), P("model")), out_specs=P(), check_vma=False)
    with tpu_info_for_cpu_export():
        jp = str(jax.make_jaxpr(plain)(x))
        jr = str(jax.make_jaxpr(ranked)(x, r))
        jax.jit(plain).trace(x).lower(lowering_platforms=("tpu",))
        jax.jit(ranked).trace(x, r).lower(lowering_platforms=("tpu",))
    assert "axis_index" in jp, "the default kernel reads lax.axis_index"
    assert "axis_index" not in jr, "the rank-input kernel must not"
    assert "twoshot_all_reduce_ri_tp8" in jr and "twoshot_all_reduce_tp8" in jp
    print("OK")
    """
)


def test_rank_input_kernel_lowers_without_axis_index():
    jax = pytest.importorskip("jax")
    try:
        from jax._src import tpu_info  # noqa: F401
    except ImportError:
        pytest.skip(f"jax {jax.__version__}: TPU export needs jax._src.tpu_info")
    result = subprocess.run(
        [sys.executable, "-c", _LOWER], capture_output=True, text=True
    )
    assert result.returncode == 0 and "OK" in result.stdout, result.stderr[-4000:]


def test_op_wiring_follows_the_env(monkeypatch):
    from sglang_tpu.envs import envs as tpu_envs

    calls = []
    monkeypatch.setattr(
        twoshot_all_reduce,
        "_build_rank_input_op",
        lambda world: lambda x, rank: calls.append(("ri", world, x, rank)) or "ri",
    )
    monkeypatch.setattr(twoshot_all_reduce, "_mesh_rank", lambda world: 3)
    monkeypatch.setattr(twoshot_all_reduce, "_rank_input_unusable", lambda world: None)
    monkeypatch.setattr(twoshot_all_reduce, "_ensure_rank_tensors", lambda: None)
    monkeypatch.setattr(
        twoshot_all_reduce, "_rank_tensor", lambda device: ("rank-of", device)
    )
    x = SimpleNamespace(device="tpu:0")
    with tpu_envs.SGLANG_TPU_DSV41_TWOSHOT_RANK_INPUT.override(True):
        op = twoshot_all_reduce._build_op(8)
        assert op(x) == "ri"
    assert calls == [("ri", 8, x, ("rank-of", "tpu:0"))]
    assert not twoshot_all_reduce.rank_input_enabled()


def test_rank_operand_is_the_tracers_lifted_rank_tensor(monkeypatch):
    """A rank tensor captured at op build reached the decode
    program as a constant the direct tracer never provides ('argument that was
    not provided: 1xint32'). Inside the tracer's binding scope
    (use_attention_rank_tensors, what decode tracing enters) the op's rank operand
    must be derived from the bound placeholder, not from the eager tensor."""
    import torch

    from sglang.srt.layers import dp_attention
    from sglang_tpu.compilation.attention_rank_inputs import (
        use_attention_rank_tensors,
    )
    from sglang_tpu.envs import envs as tpu_envs

    seen = []
    monkeypatch.setattr(
        twoshot_all_reduce,
        "_build_rank_input_op",
        lambda world: lambda x, rank: seen.append(rank) or x,
    )
    monkeypatch.setattr(twoshot_all_reduce, "_mesh_rank", lambda world: 3)
    monkeypatch.setattr(twoshot_all_reduce, "_rank_input_unusable", lambda world: None)
    cpu = torch.device("cpu")
    eager = {("attn_tp", cpu): torch.tensor(3), ("attn_dp", cpu): torch.tensor(0)}
    monkeypatch.setattr(dp_attention, "_RANK_TENSORS", dict(eager))
    monkeypatch.setattr(twoshot_all_reduce, "_ensure_rank_tensors", lambda: None)
    with tpu_envs.SGLANG_TPU_DSV41_TWOSHOT_RANK_INPUT.override(True):
        op = twoshot_all_reduce._build_op(8)
    # The tracer binds placeholders (here distinct values 5 / 0) for the lifted inputs.
    placeholder = torch.tensor(5)
    x = torch.zeros(1, 1024, dtype=torch.bfloat16)
    with use_attention_rank_tensors((placeholder, torch.tensor(0))):
        op(x)
    op(x)  # eager, outside the scope: the eager rank
    traced, eager_call = seen
    assert traced.dtype == torch.int32 and tuple(traced.shape) == (1,)
    assert int(traced[0]) == 5, "rank operand did not come from the bound placeholder"
    assert int(eager_call[0]) == 3


def test_build_creates_the_rank_tensors_eagerly(monkeypatch):
    import torch

    from sglang.srt.layers import dp_attention
    from sglang_tpu.envs import envs as tpu_envs

    ensured = []
    monkeypatch.setattr(
        twoshot_all_reduce, "_ensure_rank_tensors", lambda: ensured.append(True)
    )
    monkeypatch.setattr(twoshot_all_reduce, "_mesh_rank", lambda world: 0)
    monkeypatch.setattr(twoshot_all_reduce, "_rank_input_unusable", lambda world: None)
    monkeypatch.setattr(
        twoshot_all_reduce, "_build_rank_input_op", lambda world: lambda x, r: x
    )
    with tpu_envs.SGLANG_TPU_DSV41_TWOSHOT_RANK_INPUT.override(True):
        twoshot_all_reduce._build_op(8)
    assert ensured == [True]
    # _ensure_rank_tensors creates them once, outside any trace.
    created = []
    monkeypatch.undo()
    monkeypatch.setattr(dp_attention, "_RANK_TENSORS", {})
    monkeypatch.setattr(dp_attention, "_init_rank_tensors", created.append)
    twoshot_all_reduce._ensure_rank_tensors(torch.device("cpu"))
    assert created == [torch.device("cpu")]
    dp_attention._RANK_TENSORS[("attn_tp", torch.device("cpu"))] = torch.tensor(0)
    twoshot_all_reduce._ensure_rank_tensors(torch.device("cpu"))
    assert created == [torch.device("cpu")]  # already there: not recreated


def test_mesh_rank_refuses_a_tp_group_that_is_not_the_world(monkeypatch):
    from types import SimpleNamespace

    import torch.distributed as dist

    import sglang.srt.distributed.parallel_state as ps

    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(dist, "get_rank", lambda: 3)
    monkeypatch.setattr(
        ps, "get_tp_group", lambda: SimpleNamespace(world_size=8, rank_in_group=3)
    )
    assert twoshot_all_reduce._mesh_rank(8) == 3
    monkeypatch.setattr(
        ps, "get_tp_group", lambda: SimpleNamespace(world_size=4, rank_in_group=3)
    )
    with pytest.raises(ValueError):
        twoshot_all_reduce._mesh_rank(8)
    monkeypatch.setattr(
        ps, "get_tp_group", lambda: SimpleNamespace(world_size=8, rank_in_group=2)
    )
    with pytest.raises(ValueError):
        twoshot_all_reduce._mesh_rank(8)


def test_dp_attention_layouts_keep_the_axis_index_kernel(monkeypatch):
    """The attention-TP rank tensor is the TP rank only when attention TP spans
    TP: under DP8 or DP4 x TP2 RANK_INPUT=1 keeps the axis_index kernel (logged)
    instead of failing the boot."""
    import sglang.srt.distributed.parallel_state as ps
    import sglang.srt.runtime_context as rc
    from sglang_tpu.envs import envs as tpu_envs

    monkeypatch.setattr(
        ps, "get_tp_group", lambda: SimpleNamespace(world_size=8, rank_in_group=5)
    )
    monkeypatch.setattr(twoshot_all_reduce, "_mesh_rank", lambda world: 5)
    built = []
    monkeypatch.setattr(
        twoshot_all_reduce,
        "_build_rank_input_op",
        lambda world: built.append("ri") or (lambda x, r: x),
    )
    monkeypatch.setattr(twoshot_all_reduce, "_ensure_rank_tensors", lambda: None)
    cases = {
        "TP8": (SimpleNamespace(attn_tp_size=8, attn_tp_rank=5), True),
        "DP8": (SimpleNamespace(attn_tp_size=1, attn_tp_rank=0), False),
        "DP4xTP2": (SimpleNamespace(attn_tp_size=2, attn_tp_rank=1), False),
    }
    for name, (par, rank_input) in cases.items():
        monkeypatch.setattr(rc, "get_parallel", lambda par=par: par)
        assert (twoshot_all_reduce._rank_input_unusable(8) is None) == rank_input, name
    # Building under DP8 must not raise and must not build the rank-input op.
    monkeypatch.setattr(rc, "get_parallel", lambda: cases["DP8"][0])
    monkeypatch.setattr(twoshot_all_reduce, "_LOGGED_FALLBACK", set())
    with tpu_envs.SGLANG_TPU_DSV41_TWOSHOT_RANK_INPUT.override(True):
        try:
            twoshot_all_reduce._build_op(8)
        except ValueError:
            raise
        except Exception:  # noqa: BLE001 - the axis_index build needs torch_tpu here
            pass
    assert built == []
    assert [r for r in twoshot_all_reduce._LOGGED_FALLBACK if "does not span" in r]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
