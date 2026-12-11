# SPDX-License-Identifier: Apache-2.0
"""qb_rope resident head (SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD) on CPU: which calls
take the head and the in-VMEM row pad, the TPU export, the load-time copies, and
routing. Kernel values (head on == off, bit for bit) are checked on TPU in
test/registered/tpu/unit/test_dsv41_qb_rope.py."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import subprocess
import sys
import textwrap
from types import SimpleNamespace as N

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.models.deepseek_v41 import qb_rope_head, qb_rope_pair  # noqa: E402
from sglang_tpu.models.deepseek_v41.kernels import qb_rope  # noqa: E402


def _call_kwargs(monkeypatch, tokens, *, heads=None, with_head=True):
    """fused_qb_rope's _segment_call kwargs (the kernel itself is not run)."""
    jnp = pytest.importorskip("jax.numpy")
    seen = []

    def fake(qr, weight, scale, rope_rows, out, **kw):
        seen.append(dict(kw, qr_rows=qr.shape[0]))
        return jnp.zeros((kw["out_tokens"], kw["heads"], 512), jnp.bfloat16)

    monkeypatch.setattr(qb_rope, "_segment_call", fake)
    n = heads or 64
    padded = -(-tokens // 32) * 32
    config = qb_rope.default_config(padded, 1280, n)
    head = (
        jnp.zeros((1280, qb_rope.head_columns(1280, n)), jnp.float8_e4m3fn)
        if with_head
        else None
    )
    qb_rope.fused_qb_rope(
        jnp.zeros((tokens, 1280), jnp.bfloat16),
        jnp.zeros((1280, 32768), jnp.float8_e4m3fn),
        jnp.zeros((32768,), jnp.float32),
        jnp.zeros((tokens, 64), jnp.float32),
        config=config,
        exact_rows=True,
        heads=heads,
        head_offset=None if heads is None else jnp.int32(0),
        head=head,
    )
    return seen


@pytest.mark.parametrize(
    ("tokens", "resident", "real_rows"),
    [
        (6, True, None),  # 6 rows: not a whole BF16 tile -> XLA pad, head kept
        (16, True, 16),
        (32, True, None),
        (48, True, 48),
        (64, True, None),
        (96, False, None),  # past RESIDENT_WEIGHT_MAX_TOKENS: streamed as before
    ],
)
def test_which_calls_take_the_head(monkeypatch, tokens, resident, real_rows):
    (kw,) = _call_kwargs(monkeypatch, tokens)
    assert (kw["head"] is not None) == resident
    assert kw["real_rows"] == real_rows
    assert kw["qr_rows"] == (tokens if real_rows else -(-tokens // 32) * 32)


def test_without_head_nothing_changes(monkeypatch):
    for tokens in (6, 16, 64):
        (kw,) = _call_kwargs(monkeypatch, tokens, with_head=False)
        assert kw["head"] is None and kw["real_rows"] is None


def test_pair_half_takes_its_head(monkeypatch):
    # Chip-pair mode: 32 heads (one half), 2T rows.
    (kw,) = _call_kwargs(monkeypatch, 16, heads=32)
    assert kw["head"] is not None and kw["real_rows"] == 16
    assert kw["head"].shape == (1280, 4096)


def test_head_shape_is_checked(monkeypatch):
    jnp = pytest.importorskip("jax.numpy")
    with pytest.raises(ValueError, match="head must be"):
        qb_rope.fused_qb_rope(
            jnp.zeros((6, 1280), jnp.bfloat16),
            jnp.zeros((1280, 32768), jnp.float8_e4m3fn),
            jnp.zeros((32768,), jnp.float32),
            jnp.zeros((6, 64), jnp.float32),
            exact_rows=True,
            head=jnp.zeros((1280, 1000), jnp.float8_e4m3fn),
        )


def test_head_columns():
    # Four head pairs of 512-wide heads, inside the first 16-head window.
    assert qb_rope.head_columns(1280, 64) == 4096
    assert qb_rope.head_columns(1280, 32) == 4096


class MQALayer(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.wq_b = torch.nn.Module()
        w = torch.randint(-100, 100, (1280, 32768), generator=g, dtype=torch.int8)
        self.wq_b.weight = torch.nn.Parameter(
            w.to(torch.float8_e4m3fn), requires_grad=False
        )
        self.wq_b.weight_scale = torch.nn.Parameter(
            torch.ones(32768), requires_grad=False
        )


class DeepseekV4ForCausalLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([MQALayer(1), MQALayer(2)])


def _bits(t):
    return t.view(torch.uint8)


@pytest.fixture
def tpu7x(monkeypatch):
    import sglang_tpu.pallas_export as pallas_export

    monkeypatch.setattr(pallas_export, "get_pallas_tpu_device_kind", lambda: "TPU7x")


@pytest.mark.parametrize("case", ["not_tpu7x", "wrong_shape"])
def test_ineligible_prepares_nothing(monkeypatch, case):
    """Without the fused op's static requirements no copy is made and weight
    updates stay allowed (a [32768, 1280] weight must not be copied whole)."""
    import sglang_tpu.pallas_export as pallas_export

    kind = "TPU7x" if case == "wrong_shape" else "TPU v6 lite"
    monkeypatch.setattr(pallas_export, "get_pallas_tpu_device_kind", lambda: kind)
    model = DeepseekV4ForCausalLM()
    if case == "wrong_shape":
        w = model.layers[1].wq_b.weight
        model.layers[1].wq_b.weight = torch.nn.Parameter(w.t(), requires_grad=False)
    with tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD.override(True):
        assert qb_rope_head.prepare_model(model) == 0
    for layer in model.layers:
        assert qb_rope_head.HEAD_ATTR not in layer._buffers
        assert "_derived_weight_cache_error" not in vars(layer.wq_b)


def test_prepare_per_rank(monkeypatch, tpu7x):
    model = DeepseekV4ForCausalLM()
    with tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD.override(True):
        assert qb_rope_head.prepare_model(model) == 2
    for layer in model.layers:
        head = getattr(layer, qb_rope_head.HEAD_ATTR)
        assert qb_rope_head.PAIR_HEAD_ATTR not in layer._buffers
        assert head.is_contiguous() and head.shape == (1280, 4096)
        assert torch.equal(_bits(head), _bits(layer.wq_b.weight[:, :4096]))
        assert "Online weight updates" in layer.wq_b._derived_weight_cache_error
        assert qb_rope_head.HEAD_ATTR not in layer.state_dict()


@pytest.mark.parametrize("half", [0, 1])
def test_prepare_pair_half(monkeypatch, half, tpu7x):
    built = []
    monkeypatch.setattr(qb_rope_pair, "register_op", lambda *a: built.append(a))
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 8)
    model = DeepseekV4ForCausalLM()
    ids = torch.tensor([3, half], dtype=torch.int32)
    for layer in model.layers:
        layer.register_buffer(qb_rope_pair.IDS_ATTR, ids, persistent=False)
    with tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD.override(True):
        assert qb_rope_head.prepare_model(model) == 2
    start = half * 32 * 512
    for layer in model.layers:
        assert qb_rope_head.HEAD_ATTR not in layer._buffers
        head = getattr(layer, qb_rope_head.PAIR_HEAD_ATTR)
        want = layer.wq_b.weight[:, start : start + 4096]
        assert torch.equal(_bits(head), _bits(want))
    # A swapped half must not match (control for the slice).
    other = (1 - half) * 32 * 512
    layer = model.layers[0]
    assert not torch.equal(
        _bits(getattr(layer, qb_rope_head.PAIR_HEAD_ATTR)),
        _bits(layer.wq_b.weight[:, other : other + 4096]),
    )
    assert built == [(8, 1, True, False)]
    # With QB_ROPE_PAIR_FUSED the head prepare registers the fused head variant,
    # the one maybe_project calls.
    built.clear()
    fresh = DeepseekV4ForCausalLM()
    for layer in fresh.layers:
        layer.register_buffer(qb_rope_pair.IDS_ATTR, ids, persistent=False)
    with (
        tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD.override(True),
        tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_PAIR_FUSED.override(True),
    ):
        assert qb_rope_head.prepare_model(fresh) == 2
    assert built == [(8, 1, True, True)]


def test_env_off_builds_nothing():
    from sglang_tpu.models.deepseek_v41 import hooks
    from sglang_tpu.models.deepseek_v41.ops.qb_rope import register_qb_rope_head_op

    model = DeepseekV4ForCausalLM()
    with tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD.override(False):
        assert qb_rope_head.prepare_model(model) == 0
        assert hooks.qb_rope_head_hook_specs() == []
        assert register_qb_rope_head_op() is None
    assert not any(qb_rope_head.HEAD_ATTR in m._buffers for m in model.layers)
    with tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD.override(True):
        assert len(hooks.qb_rope_head_hook_specs()) == 1


def test_hook_runs_after_the_pair_hook():
    from sglang_tpu.models.deepseek_v41 import hooks

    with (
        tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD.override(True),
        tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_CHIP_SPLIT.override(True),
    ):
        fns = [spec[1] for spec in hooks.hook_specs()]
    pair = fns.index(hooks.prepare_tpu_dsv41_qb_rope_pair)
    assert fns.index(hooks.prepare_tpu_dsv41_qb_rope_head) == pair + 1


def test_pair_routing_passes_the_head(monkeypatch):
    calls = []

    def op(*args):
        calls.append(len(args))
        return "pair"

    monkeypatch.setattr(qb_rope_pair, "register_op", lambda *a: op)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 8)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    layer = N()
    setattr(layer, qb_rope_pair.IDS_ATTR, torch.tensor([1, 0], dtype=torch.int32))
    x, scale = torch.zeros(6, 1280), torch.zeros(32768)
    assert qb_rope_pair.maybe_project(layer, x, None, scale, None, None, True)
    setattr(layer, qb_rope_head.PAIR_HEAD_ATTR, torch.zeros(1280, 4096))
    assert qb_rope_pair.maybe_project(layer, x, None, scale, None, None, True)
    assert calls == [6, 7]


def test_exports_for_tpu():
    jax = pytest.importorskip("jax")
    from jax.experimental.pallas import tpu as pltpu

    try:
        from jax._src import tpu_info  # noqa: F401
    except ImportError:
        tpu_info = None
    if not hasattr(pltpu, "matmul_push_rhs") or tpu_info is None:
        pytest.skip(f"jax {jax.__version__}: the kernels target jax 0.11.2")
    result = subprocess.run(
        [sys.executable, "-c", _EXPORT_SCRIPT], capture_output=True, text=True
    )
    assert result.returncode == 0 and "OK" in result.stdout, result.stderr[-4000:]


_EXPORT_SCRIPT = textwrap.dedent(
    """
    import os
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    import jax, jax.numpy as jnp, numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import sglang_tpu.pallas_export as pallas_export
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export
    from sglang_tpu.models.deepseek_v41.kernels import qb_rope
    from sglang_tpu.models.deepseek_v41 import qb_rope_pair as qp
    pallas_export.get_torch_tpu_device_kind = lambda: "TPU7x"

    def export(fn, *shapes):
        args = [jax.ShapeDtypeStruct(s, d) for s, d in shapes]
        with tpu_info_for_cpu_export():
            return jax.export.export(jax.jit(fn), platforms=("tpu",))(*args).mlir_module()

    base = [((1280, 32768), jnp.float8_e4m3fn), ((32768,), jnp.float32),
            ((4096, 64), jnp.float32)]
    for t in (6, 16, 64, 96):
        rows = [((t, 1280), jnp.bfloat16)]
        pos = [((t,), jnp.int32)]
        shapes = rows + base[:2] + pos + base[2:]
        off = export(qb_rope.project_q, *shapes)
        on = export(qb_rope.project_q_head, *shapes, ((1280, 4096), jnp.float8_e4m3fn))
        kernel_ops = on.count("tpu_custom_call")
        assert kernel_ops == off.count("tpu_custom_call"), t
        if t <= 64:
            assert on != off, t
        if t == 16:
            assert "stablehlo.pad" in off and "stablehlo.pad" not in on, t
    W = 8
    mesh = Mesh(np.array(jax.devices()[:W]), (qp.AXIS,))
    project, specs, _ = qp.make_projection(mesh, 1, True)
    assert len(specs) == 7
    for t in (6, 16):
        shapes = [((W * t, 1280), jnp.bfloat16), ((W * 1280, 32768), jnp.float8_e4m3fn),
                  ((W * 32768,), jnp.float32), ((W * t,), jnp.int32),
                  ((W * 4096, 64), jnp.float32), ((W * 2,), jnp.int32),
                  ((W * 1280, 4096), jnp.float8_e4m3fn)]
        args = [jax.ShapeDtypeStruct(s, d, sharding=NamedSharding(mesh, sp))
                for (s, d), sp in zip(shapes, specs)]
        with tpu_info_for_cpu_export():
            exp = jax.export.export(jax.jit(project), platforms=("tpu",))(*args)
        assert "partition_id" not in exp.mlir_module()
        assert exp.out_avals[0].shape == (W * t, 64, 512)
    print("OK")
    """
)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
