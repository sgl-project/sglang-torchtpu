# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_QB_ROPE_CHIP_SPLIT: Q-B + RoPE split over each chip's two
ranks (models/deepseek_v41/qb_rope_pair.py, kernels/chip_pair.py).

- the SPMD op's layout end to end on a CPU mesh: the exchanges emulated with
  grouped all-gathers (their contract: own rows at ``half * T``, columns
  swapped back by half) and qb_rope emulated per head (honouring the head
  offset), the result equals the whole per-rank projection for every rank,
  including padded row counts; the per-rank ids decide the halves;
- the lowering has no partition_id (the serving SPMD compile refuses it);
- with jax 0.11.2: the real op exports for TPU with both exchange kernels;
- eligibility, routing and the off paths; collective id 14 is used only by
  chip_pair (positive control on the scan)."""

import ast
import pathlib
import subprocess
import sys
import textwrap
from types import SimpleNamespace as N

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

from sglang_tpu.kernels import chip_pair  # noqa: E402
from sglang_tpu.models.deepseek_v41 import qb_rope_pair  # noqa: E402

ROOT = pathlib.Path(chip_pair.__file__).resolve().parents[1]


def test_pair_ids_and_rows():
    groups = ((0, 1), (3, 2))
    assert chip_pair.pair_ids(groups, 0) == (1, 0)
    assert chip_pair.pair_ids(groups, 2) == (3, 1)
    with pytest.raises(ValueError):
        chip_pair.pair_ids(((0, 1, 2, 3),), 0)
    assert [qb_rope_pair.padded_rows(t) for t in (0, 1, 6, 12, 16, 17, 24)] == [
        None,
        16,
        16,
        16,
        16,
        None,
        None,
    ]


_MESH_SCRIPT = textwrap.dedent(
    """
    import os, sys
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    fused = len(sys.argv) > 1 and sys.argv[1] == "1"
    import jax, jax.numpy as jnp, numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.kernels import chip_pair
    from sglang_tpu.models.deepseek_v41 import qb_rope_pair as qp
    from sglang_tpu.models.deepseek_v41.kernels import qb_rope

    W, K, H, D = 8, 16, qp.HEADS, 8
    groups = ((1, 0), (2, 3), (4, 5), (7, 6))
    pairs = [chip_pair.pair_ids(groups, r) for r in range(W)]
    split = [list(g) for g in groups]

    def gather(xs, ids):
        # Contract: [2T] rows, this core's at half * T (member order = half).
        out = []
        for x in xs:
            both = jax.lax.all_gather(x, qp.AXIS, axis_index_groups=split)
            out.append(both.reshape((-1,) + x.shape[1:]))
        return tuple(out)

    def swap(y, ids):
        t = y.shape[0] // 2
        both = jax.lax.all_gather(y, qp.AXIS, axis_index_groups=split)  # [2, 2T, W..]
        half = ids[1]
        mine = jax.lax.dynamic_slice_in_dim(both, half * t, t, axis=1)  # [2, T, W..]
        return jnp.concatenate([mine[0], mine[1]], axis=1)

    def fake_qb(x, w, s, rope, *, exact_rows, heads=None, head_offset=None):
        # Per head h: a per-row function of x, w's head-h columns and rope.
        heads = heads or w.shape[1] // D
        off = 0 if head_offset is None else head_offset
        wh = jax.lax.dynamic_slice_in_dim(w, off * D, heads * D, axis=1)
        sh = jax.lax.dynamic_slice_in_dim(s, off * D, heads * D, axis=0)
        y = (x.astype(jnp.float32) @ wh) * sh + rope[:, :1]
        return y.reshape(x.shape[0], heads, D).astype(jnp.bfloat16)

    chip_pair.pair_gather_rows = gather
    chip_pair.pair_swap_columns = swap
    qb_rope.fused_qb_rope = fake_qb
    mesh = Mesh(np.array(jax.devices()[:W]), (qp.AXIS,))
    project, specs, _ = qp.make_projection(mesh, 1)
    project = jax.jit(project)
    put = lambda a, spec: jax.device_put(a, NamedSharding(mesh, spec))
    rng = np.random.default_rng(0)
    w = jnp.asarray(rng.integers(-3, 4, (K, H * D)), jnp.float32)
    s = jnp.asarray(rng.integers(1, 4, (H * D,)), jnp.float32)
    table = jnp.asarray(rng.integers(0, 5, (128, 64)), jnp.float32)
    ids = jnp.asarray(pairs, jnp.int32).reshape(-1)
    for t in (6, 12, 16):
        x = jnp.asarray(rng.integers(-4, 5, (W * t, K)), jnp.bfloat16)
        pos = jnp.asarray(rng.integers(0, 128, (W * t,)), jnp.int32)
        args = (put(x, specs[0]), put(jnp.tile(w, (W, 1)), specs[1]),
                put(jnp.tile(s, W), specs[2]), put(pos, specs[3]),
                put(jnp.tile(table, (W, 1)), specs[4]), put(ids, specs[5]))
        out = np.asarray(project(*args).astype(jnp.float32))
        assert out.shape == (W * t, H, D), out.shape
        from sglang_tpu.dsv4.rope import cos_sin_rows
        ref = np.asarray(fake_qb(x, w, s, cos_sin_rows(table, pos),
                                 exact_rows=True).astype(jnp.float32))
        np.testing.assert_array_equal(out, ref)
        assert "partition_id" not in project.lower(*args).as_text()
    print("OK")
    """
)


def test_spmd_layout_matches_the_whole_projection():
    pytest.importorskip("jax")
    result = subprocess.run(
        [sys.executable, "-c", _MESH_SCRIPT], capture_output=True, text=True
    )
    assert result.returncode == 0 and "OK" in result.stdout, result.stderr[-4000:]


def test_real_op_exports_for_tpu(monkeypatch):
    jax = pytest.importorskip("jax")
    from jax.experimental.pallas import tpu as pltpu

    try:
        from jax._src import tpu_info  # noqa: F401
    except ImportError:
        tpu_info = None
    if not hasattr(pltpu, "matmul_push_rhs") or tpu_info is None:
        pytest.skip(f"jax {jax.__version__}: the kernels target jax 0.11.2")
    for fused in ("0", "1", "2"):  # 2: the flat pair (QB_ROPE_PAIR_FLAT)
        result = subprocess.run(
            [sys.executable, "-c", _EXPORT_SCRIPT, fused],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0 and "OK" in result.stdout, result.stderr[-4000:]


_EXPORT_SCRIPT = textwrap.dedent(
    """
    import os, sys
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    fused = len(sys.argv) > 1 and sys.argv[1] in ("1", "2")
    flat = len(sys.argv) > 1 and sys.argv[1] == "2"
    import jax, jax.numpy as jnp, numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import sglang_tpu.pallas_export as pallas_export
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export
    from sglang_tpu.models.deepseek_v41 import qb_rope_pair as qp
    pallas_export.get_torch_tpu_device_kind = lambda: "TPU7x"
    W = 8
    mesh = Mesh(np.array(jax.devices()[:W]), (qp.AXIS,))
    project, specs, _ = qp.make_projection(mesh, 1, fused=fused, flat=flat)
    head_project, head_specs, _ = qp.make_projection(mesh, 1, True, fused=fused, flat=flat)
    for t in (6, 12, 16):
        shapes = [((W * t, 1280), jnp.bfloat16), ((W * 1280, 32768), jnp.float8_e4m3fn),
                  ((W * 32768,), jnp.float32), ((W * t,), jnp.int32),
                  ((W * 4096, 64), jnp.float32), ((W * 2,), jnp.int32)]
        args = [jax.ShapeDtypeStruct(s, d, sharding=NamedSharding(mesh, sp))
                for (s, d), sp in zip(shapes, specs)]
        with tpu_info_for_cpu_export():
            exp = jax.export.export(jax.jit(project), platforms=("tpu",))(*args)
        text = exp.mlir_module()
        assert "partition_id" not in text
        helpers = ("chip_pair_gather_rows", "chip_pair_swap_columns")
        if flat:
            # One grid-less flat call per core (no resident head: every pair streams).
            assert "qb_rope_pair_flat_s8_h0" in text and "qb_rope_t" not in text
            hargs = args + [jax.ShapeDtypeStruct((W * 1280, 4096), jnp.float8_e4m3fn,
                                                 sharding=NamedSharding(mesh, head_specs[-1]))]
            with tpu_info_for_cpu_export():
                htext = jax.export.export(jax.jit(head_project), platforms=("tpu",))(
                    *hargs).mlir_module()
            assert "qb_rope_pair_flat_s8_h4" in htext  # 4 head pairs from the head
        elif fused:
            # One qb_rope call per core exchanges the rows and writes each owner's.
            assert "_pair" in text and not any(h in text for h in helpers)
        else:
            for name in (*helpers, "qb_rope_t"):
                assert name in text, name
        assert exp.out_avals[0].shape == (W * t, 64, 512)
    print("OK")
    """
)


def test_routing(monkeypatch):
    calls = []

    def op(*args):
        calls.append(args[0].shape[0])
        return "pair"

    built = []
    monkeypatch.setattr(
        qb_rope_pair, "register_op", lambda *a: built.append(a[2:]) or op
    )
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 8)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    layer = N()
    x = torch.zeros(6, 1280)
    scale = torch.zeros(32768)
    # No ids buffer: the per-rank op.
    assert qb_rope_pair.maybe_project(layer, x, None, scale, None, None, True) is None
    setattr(layer, qb_rope_pair.IDS_ATTR, torch.tensor([1, 0], dtype=torch.int32))
    assert qb_rope_pair.maybe_project(layer, x, None, scale, None, None, True) == "pair"
    big = torch.zeros(24, 1280)
    assert qb_rope_pair.maybe_project(layer, big, None, scale, None, None, True) is None
    # Rows not uniform across ranks (rank-global info): the per-rank op.
    assert qb_rope_pair.maybe_project(layer, x, None, scale, None, None, False) is None
    # An eager forward (rank-local rows possible): the per-rank op.
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    assert qb_rope_pair.maybe_project(layer, x, None, scale, None, None, True) is None
    assert calls == [6]
    # (head, fused): no resident head here, SGLANG_TPU_DSV41_QB_ROPE_PAIR_FUSED off.
    assert built == [(False, False)]
    from sglang_tpu.envs import envs as tpu_envs

    with tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_PAIR_FUSED.override(True):
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        assert (
            qb_rope_pair.maybe_project(layer, x, None, scale, None, None, True)
            == "pair"
        )
    assert built[-1] == (False, True)


def test_pair_ids_checks_every_group():
    # A rank on a well-formed chip must still refuse when another chip is not a
    # pair, so every rank reaches the same verdict.
    with pytest.raises(ValueError):
        chip_pair.pair_ids(((0, 1), (2,)), 0)


def test_head_subset_validation():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    from sglang_tpu.models.deepseek_v41.kernels import qb_rope

    x = jnp.zeros((16, 1280), jnp.bfloat16)
    w = jnp.zeros((1280, 32768), jnp.float8_e4m3fn)
    s = jnp.zeros((32768,), jnp.float32)
    rope = jnp.zeros((16, 64), jnp.float32)
    off = jnp.int32(0)
    for heads in (0, 31, 66):
        with pytest.raises(ValueError):
            qb_rope.fused_qb_rope(x, w, s, rope, heads=heads, head_offset=off)
    with pytest.raises(ValueError):  # a subset without an offset
        qb_rope.fused_qb_rope(x, w, s, rope, heads=32)
    with pytest.raises(ValueError):  # an offset without a subset
        qb_rope.fused_qb_rope(x, w, s, rope, head_offset=off)


def _prepare(monkeypatch, *, parallel, locations, enabled=True, draft=None):
    import types

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import engram_columns

    built = []
    monkeypatch.setattr(qb_rope_pair, "register_op", lambda *a: built.append(a))
    monkeypatch.setattr(engram_columns, "_rank_locations", lambda world: locations)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: len(locations))
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 3)
    ctx = types.ModuleType("sglang.srt.runtime_context")
    ctx.get_parallel = lambda: parallel
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", ctx)

    class MQALayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.wq_b = N(weight=torch.zeros(1), weight_scale=torch.zeros(32768))

    class DeepseekV4ForCausalLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([MQALayer(), MQALayer()])

    class DSparkAttention(MQALayer):
        pass

    class DeepseekV4ForCausalLMDSpark(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.stages = torch.nn.ModuleList([DSparkAttention(), DSparkAttention()])
            self.other = MQALayer()  # not a draft stage: left alone

    model = DeepseekV4ForCausalLM() if draft is None else DeepseekV4ForCausalLMDSpark()
    with (
        tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_CHIP_SPLIT.override(enabled),
        tpu_envs.SGLANG_TPU_DSV41_DRAFT_QB_ROPE.override(bool(draft)),
    ):
        n = qb_rope_pair.prepare_model(model)
    return n, built, model


def test_prepare_model(monkeypatch):
    dp8 = N(attn_dp_size=8, attn_tp_size=1, pp_size=1)
    pairs = [((0, (c // 2,)), c % 2) for c in range(8)]
    n, built, model = _prepare(monkeypatch, parallel=dp8, locations=pairs)
    a, b = model.layers
    ids = getattr(a, qb_rope_pair.IDS_ATTR)
    assert n == 2 and built == [(8, 1, False, False), (8, 1, False, False)]
    assert ids is getattr(b, qb_rope_pair.IDS_ATTR)  # one shared tensor
    assert ids.tolist() == [2, 1] and ids.dtype == torch.int32  # rank 3
    assert qb_rope_pair.IDS_ATTR not in dict(a.state_dict())  # non-persistent
    singles = [((0, (c,)), 0) for c in range(8)]
    assert _prepare(monkeypatch, parallel=dp8, locations=singles)[:2] == (0, [])
    tp2 = N(attn_dp_size=4, attn_tp_size=2, pp_size=1)
    assert _prepare(monkeypatch, parallel=tp2, locations=pairs)[:2] == (0, [])
    off = _prepare(monkeypatch, parallel=dp8, locations=pairs, enabled=False)
    assert off[:2] == (0, [])


def test_prepare_draft_model(monkeypatch):
    """SGLANG_TPU_DSV41_DRAFT_QB_ROPE: the DSpark draft model's attention stages get
    the shared ids (and only they); off, the draft model is left alone."""
    dp8 = N(attn_dp_size=8, attn_tp_size=1, pp_size=1)
    pairs = [((0, (c // 2,)), c % 2) for c in range(8)]
    n, built, model = _prepare(monkeypatch, parallel=dp8, locations=pairs, draft=True)
    a, b = model.stages
    assert n == 2 and len(built) == 2
    assert getattr(a, qb_rope_pair.IDS_ATTR) is getattr(b, qb_rope_pair.IDS_ATTR)
    assert not hasattr(model.other, qb_rope_pair.IDS_ATTR)
    off = _prepare(monkeypatch, parallel=dp8, locations=pairs, draft=False)
    assert off[:2] == (0, []) and not hasattr(off[2].stages[0], qb_rope_pair.IDS_ATTR)
    # Without CHIP_SPLIT the draft flag prepares nothing.
    off2 = _prepare(
        monkeypatch, parallel=dp8, locations=pairs, enabled=False, draft=True
    )
    assert off2[:2] == (0, [])


def test_prepare_draft_only(monkeypatch):
    """SGLANG_TPU_DSV41_QB_ROPE_PAIR_DRAFT_ONLY: the target model gets no ids (its
    layers keep the per-rank op); the draft model still pairs."""
    from sglang_tpu.envs import envs as tpu_envs

    dp8 = N(attn_dp_size=8, attn_tp_size=1, pp_size=1)
    pairs = [((0, (c // 2,)), c % 2) for c in range(8)]
    with tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_PAIR_DRAFT_ONLY.override(True):
        n, built, model = _prepare(monkeypatch, parallel=dp8, locations=pairs)
        assert (n, built) == (0, [])
        assert not hasattr(model.layers[0], qb_rope_pair.IDS_ATTR)
        n, built, model = _prepare(
            monkeypatch, parallel=dp8, locations=pairs, draft=True
        )
        assert n == 2 and len(built) == 2
        assert hasattr(model.stages[0], qb_rope_pair.IDS_ATTR)


def test_draft_pairs_only_at_its_block_rows(monkeypatch):
    """A prepared draft stage pairs at 5 / 10 rows only; 6 / 12 keep the per-rank op."""
    monkeypatch.setattr(qb_rope_pair, "register_op", lambda *a: lambda *ar: "pair")
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 8)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    layer = type("DSparkAttention", (N,), {})()
    setattr(layer, qb_rope_pair.IDS_ATTR, torch.tensor([1, 0], dtype=torch.int32))
    scale = torch.zeros(32768)
    got = {
        t: qb_rope_pair.maybe_project(
            layer, torch.zeros(t, 1280), None, scale, None, None, True
        )
        for t in (5, 6, 10, 12)
    }
    assert got == {5: "pair", 6: None, 10: "pair", 12: None}


def _ids_bound(tree: pathlib.Path, value: int) -> list[str]:
    found = []
    for path in tree.rglob("*.py"):
        mod = ast.parse(path.read_text())
        for node in ast.walk(mod):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                if any(
                    isinstance(t, ast.Name) and t.id.endswith("COLLECTIVE_ID")
                    for t in targets
                ) and isinstance(node.value, ast.Constant):
                    if node.value.value == value:
                        found.append(str(path.relative_to(tree)))
            elif isinstance(node, ast.keyword) and node.arg == "collective_id":
                if isinstance(node.value, ast.Constant) and node.value.value == value:
                    found.append(str(path.relative_to(tree)))
    return found


def test_collective_id_14_is_chip_pair_only():
    assert set(_ids_bound(ROOT, 14)) == {"kernels/chip_pair.py"}
    # Positive control: the scan sees the o-proj pair kernel's 13.
    assert "kernels/dsv41_output_projection_pair.py" in _ids_bound(ROOT, 13)


def test_fused_path_passes_the_resident_head(monkeypatch):
    """SGLANG_TPU_DSV41_QB_ROPE_PAIR_FUSED with QB_ROPE_RESIDENT_HEAD: the fused
    call gets this half's head copy (v1's half call reads it the same way)."""
    jnp = pytest.importorskip("jax.numpy")
    from sglang_tpu.kernels import chip_pair
    from sglang_tpu.models.deepseek_v41.kernels import qb_rope

    seen = []

    def fake(qr, weight, scale, rope, **kw):
        seen.append({k: v for k, v in kw.items() if k != "pair_ids"})
        return jnp.zeros((kw["pair_real"], 64, 512), jnp.bfloat16)

    monkeypatch.setattr(qb_rope, "fused_qb_rope", fake)
    monkeypatch.setattr(chip_pair, "pad_rows", lambda x, rows: x)
    import sglang_tpu.dsv4.rope as rope_mod

    monkeypatch.setattr(
        rope_mod, "cos_sin_rows", lambda t, p: jnp.zeros((p.shape[0], 64))
    )
    x = jnp.zeros((6, 1280), jnp.bfloat16)
    pos = jnp.zeros((6,), jnp.int32)
    ids = jnp.asarray([1, 0], jnp.int32)
    head = jnp.zeros((1280, 4096), jnp.float8_e4m3fn)
    qb_rope_pair.project_q_pair_local(
        x, None, jnp.zeros(4), pos, None, ids, head=head, fused=True
    )
    qb_rope_pair.project_q_pair_local(x, None, jnp.zeros(4), pos, None, ids, fused=True)
    assert seen[0]["pair_real"] == 6 and seen[0]["head"] is head
    assert "head" not in seen[1]


def test_flat_path_passes_pair_flat(monkeypatch):
    """SGLANG_TPU_DSV41_QB_ROPE_PAIR_FLAT: the fused call asks for the flat kernel;
    off, the keyword is absent (the v3 call is unchanged)."""
    jnp = pytest.importorskip("jax.numpy")
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.kernels import chip_pair
    from sglang_tpu.models.deepseek_v41.kernels import qb_rope

    seen = []

    def fake(qr, weight, scale, rope, **kw):
        seen.append(kw)
        return jnp.zeros((kw["pair_real"], 64, 512), jnp.bfloat16)

    monkeypatch.setattr(qb_rope, "fused_qb_rope", fake)
    monkeypatch.setattr(chip_pair, "pad_rows", lambda x, rows: x)
    import sglang_tpu.dsv4.rope as rope_mod

    monkeypatch.setattr(
        rope_mod, "cos_sin_rows", lambda t, p: jnp.zeros((p.shape[0], 64))
    )
    x = jnp.zeros((6, 1280), jnp.bfloat16)
    pos = jnp.zeros((6,), jnp.int32)
    ids = jnp.asarray([1, 0], jnp.int32)
    for flat in (True, False):
        qb_rope_pair.project_q_pair_local(
            x, None, jnp.zeros(4), pos, None, ids, fused=True, flat=flat
        )
    assert seen[0].get("pair_flat") is True and "pair_flat" not in seen[1]
    # The env needs the fused pair.
    with tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_PAIR_FLAT.override(True):
        with tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_PAIR_FUSED.override(False):
            assert not qb_rope_pair.flat_enabled()
        with tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_PAIR_FUSED.override(True):
            assert qb_rope_pair.flat_enabled()
    assert not qb_rope_pair.flat_enabled()


def test_flat_pair_validation():
    """The flat kernel needs staged <= output_slots < pairs and the scratch within
    the config's VMEM limit."""
    jnp = pytest.importorskip("jax.numpy")
    import dataclasses

    from sglang_tpu.models.deepseek_v41.kernels import qb_rope

    qr = jnp.zeros((16, 1280), jnp.bfloat16)
    w = jnp.zeros((1280, 32768), jnp.float8_e4m3fn)
    s = jnp.zeros((32768,), jnp.float32)
    rope = jnp.zeros((16, 64), jnp.float32)
    ids = jnp.asarray([1, 0], jnp.int32)
    config = qb_rope.default_config(32, 1280, 32)
    head16 = jnp.zeros((1280, 16 * 1024), jnp.float8_e4m3fn)  # every pair staged
    with pytest.raises(ValueError, match="staged"):
        qb_rope._fused_pair_flat(qr, w, s, rope, ids, 6, 512, config, head16)
    small = dataclasses.replace(config, vmem_limit_bytes=1 << 20)
    with pytest.raises(ValueError, match="VMEM"):
        qb_rope._fused_pair_flat(qr, w, s, rope, ids, 6, 512, small, None)


def test_fused_pair_validation():
    jnp = pytest.importorskip("jax.numpy")
    from sglang_tpu.models.deepseek_v41.kernels import qb_rope

    w = jnp.zeros((1280, 32768), jnp.float8_e4m3fn)
    s = jnp.zeros((32768,), jnp.float32)
    ids = jnp.asarray([1, 0], jnp.int32)
    rope = jnp.zeros((16, 64), jnp.float32)
    for qr_rows, real in ((16, None), (16, 0), (16, 17), (12, 6)):
        with pytest.raises(ValueError):
            qb_rope.fused_qb_rope(
                jnp.zeros((qr_rows, 1280), jnp.bfloat16),
                w,
                s,
                rope[:qr_rows],
                pair_ids=ids,
                pair_real=real,
            )


def test_fused_pair_max_rows():
    """SGLANG_TPU_DSV41_QB_ROPE_PAIR_MAX_ROWS: with the fused pair, forwards up to
    the setting pad to 16-row multiples; the unfused pair and the default stay at
    16 rows; values outside 16..112 are refused."""
    from sglang_tpu.envs import envs as tpu_envs

    ts = (1, 16, 17, 24, 48, 96, 97)
    with tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_PAIR_MAX_ROWS.override(96):
        assert [qb_rope_pair.padded_rows(t) for t in ts] == [16] * 2 + [None] * 5
        with tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_PAIR_FUSED.override(True):
            assert qb_rope_pair.max_rows() == 96
            assert [qb_rope_pair.padded_rows(t) for t in ts] == [
                16,
                16,
                32,
                32,
                48,
                96,
                None,
            ]
    with tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_PAIR_FUSED.override(True):
        assert qb_rope_pair.max_rows() == 16
        for bad in (8, 128):
            with tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_PAIR_MAX_ROWS.override(bad):
                with pytest.raises(ValueError, match="QB_ROPE_PAIR_MAX_ROWS"):
                    qb_rope_pair.max_rows()


def test_fused_pair_pads_to_the_row_multiple(monkeypatch):
    """A 96-row fused pair forward pads each core's rows to 96 (a multiple of 16)
    and passes the real row count."""
    jnp = pytest.importorskip("jax.numpy")
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.kernels import chip_pair
    from sglang_tpu.models.deepseek_v41.kernels import qb_rope

    seen, pads = [], []

    def fake(qr, weight, scale, rope, **kw):
        seen.append((qr.shape[0], kw["pair_real"]))
        return jnp.zeros((kw["pair_real"], 64, 512), jnp.bfloat16)

    monkeypatch.setattr(qb_rope, "fused_qb_rope", fake)
    monkeypatch.setattr(chip_pair, "pad_rows", lambda x, rows: pads.append(rows) or x)
    import sglang_tpu.dsv4.rope as rope_mod

    monkeypatch.setattr(
        rope_mod, "cos_sin_rows", lambda t, p: jnp.zeros((p.shape[0], 64))
    )
    ids = jnp.asarray([1, 0], jnp.int32)
    with (
        tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_PAIR_FUSED.override(True),
        tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_PAIR_MAX_ROWS.override(96),
    ):
        for t in (90, 96):
            x = jnp.zeros((t, 1280), jnp.bfloat16)
            pos = jnp.zeros((t,), jnp.int32)
            qb_rope_pair.project_q_pair_local(
                x, None, jnp.zeros(4), pos, None, ids, fused=True
            )
    assert pads == [96, 96, 96, 96]  # x and the rope rows, per call
    assert [real for _, real in seen] == [90, 96]


def test_fused_pair_kernel_row_contract():
    """The fused pair kernel takes 16-row multiples per core up to 112."""
    jnp = pytest.importorskip("jax.numpy")
    from sglang_tpu.models.deepseek_v41.kernels import qb_rope

    w = jnp.zeros((1280, 32768), jnp.float8_e4m3fn)
    s = jnp.zeros((32768,), jnp.float32)
    for own in (24, 128):
        qr = jnp.zeros((own, 1280), jnp.bfloat16)
        rope = jnp.zeros((own, 64), jnp.float32)
        with pytest.raises(ValueError, match="multiple of 16 rows per core up to 112"):
            qb_rope._fused_pair(qr, w, s, rope, (1, 0), own - 1, 512, None)


def _wide_envs(*, wide=True, split=True, draft=True, fused=True, max_rows=80):
    from contextlib import ExitStack

    from sglang_tpu.envs import envs as tpu_envs

    stack = ExitStack()
    for env, value in (
        (tpu_envs.SGLANG_TPU_DSV41_DRAFT_QB_ROPE_WIDE_ROWS, wide),
        (tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_CHIP_SPLIT, split),
        (tpu_envs.SGLANG_TPU_DSV41_DRAFT_QB_ROPE, draft),
        (tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_PAIR_FUSED, fused),
        (tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_PAIR_MAX_ROWS, max_rows),
    ):
        stack.enter_context(env.override(value))
    return stack


def test_draft_wide_rows_gating():
    """SGLANG_TPU_DSV41_DRAFT_QB_ROPE_WIDE_ROWS adds each of 20 / 40 / 80 up to
    PAIR_MAX_ROWS, only with the chip split, the draft pair and the fused pair;
    otherwise {5, 10}."""
    base = frozenset({5, 10})
    assert qb_rope_pair.DRAFT_WIDE_TOKENS == frozenset({20, 40, 80})
    assert qb_rope_pair.draft_pair_tokens() == base  # defaults
    for missing in (
        {"wide": False},
        {"split": False},
        {"draft": False},
        {"fused": False},
    ):
        with _wide_envs(**missing):
            assert qb_rope_pair.draft_pair_tokens() == base, missing
    for max_rows, extra in (
        (16, set()),
        (32, {20}),
        (48, {20, 40}),
        (64, {20, 40}),
        (80, {20, 40, 80}),
        (112, {20, 40, 80}),
    ):
        with _wide_envs(max_rows=max_rows):
            assert qb_rope_pair.draft_pair_tokens() == base | extra, max_rows


def test_draft_wide_rows_padded_rows():
    """The wide draft forwards exchange at the next multiple of 16 rows per core."""
    with _wide_envs():
        assert {t: qb_rope_pair.padded_rows(t) for t in (20, 40, 80)} == {
            20: 32,
            40: 48,
            80: 80,
        }


def test_draft_wide_rows_routing(monkeypatch):
    """A prepared draft stage pairs at 20 / 40 / 80 rows only with the widening (each
    up to PAIR_MAX_ROWS); the target layer's routing does not change."""
    monkeypatch.setattr(qb_rope_pair, "register_op", lambda *a: lambda *ar: "pair")
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 8)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    ids = torch.tensor([1, 0], dtype=torch.int32)
    draft = type("DSparkAttention", (N,), {})()
    target = type("MQALayer", (N,), {})()
    for layer in (draft, target):
        setattr(layer, qb_rope_pair.IDS_ATTR, ids)
    scale = torch.zeros(32768)
    rows = (5, 10, 20, 24, 40, 48, 80)

    def route(layer):
        return {
            t: qb_rope_pair.maybe_project(
                layer, torch.zeros(t, 1280), None, scale, None, None, True
            )
            for t in rows
        }

    def paired(*ts):
        return {t: ("pair" if t in ts else None) for t in rows}

    with _wide_envs(wide=False):
        assert route(draft) == paired(5, 10)
        off_target = route(target)
    with _wide_envs():
        assert route(draft) == paired(5, 10, 20, 40, 80)
        assert route(target) == off_target
    with _wide_envs(max_rows=48):
        assert route(draft) == paired(5, 10, 20, 40)
    with _wide_envs(wide=False, max_rows=48):
        off_target_48 = route(target)
    with _wide_envs(max_rows=48):
        assert route(target) == off_target_48
    # The target pairs by row count alone (up to PAIR_MAX_ROWS), with or without
    # the widening.
    assert off_target == paired(5, 10, 20, 24, 40, 48, 80)
    assert off_target_48 == paired(5, 10, 20, 24, 40, 48)


def test_draft_wide_rows_admission():
    """ops/qb_rope admits 20 / 40 / 80-row draft forwards only on paired layers with
    the widening (each up to PAIR_MAX_ROWS); never for target layers; flag off keeps
    the draft set at {5, 10}."""
    from sglang_tpu.models.deepseek_v41.ops import qb_rope as qb_ops

    assert qb_ops._DRAFT_ROW_TOKENS == frozenset({5, 10})

    def admitted(**kw):
        return {
            t
            for t in (5, 10, 20, 40, 80)
            if qb_ops._admits_tokens(t, draft=True, paired=kw.get("paired", True))
        }

    with _wide_envs(wide=False):
        assert admitted() == {5, 10}
    with _wide_envs():
        assert admitted() == {5, 10, 20, 40, 80}
        assert admitted(paired=False) == set()
        assert not any(qb_ops._admits_tokens(t) for t in (20, 40, 80))
    with _wide_envs(max_rows=48):
        assert admitted() == {5, 10, 20, 40}
    with _wide_envs(fused=False):
        assert admitted() == {5, 10}


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
