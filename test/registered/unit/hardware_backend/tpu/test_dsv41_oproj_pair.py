# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_OPROJ_CHIP_SPLIT: the fused output projection split over each
chip's two ranks (models/deepseek_v41/output_projection.py, pair kernel
kernels/dsv41_output_projection_pair.py).

- rows route to the pair kernel up to 64 per rank, padded to a multiple of 16
  and sliced back; larger forwards keep the fused kernel;
- each rank's ``ids`` (chip-mate mesh position, half) come from the chip
  groups, including chips whose cores are numbered against mesh order;
- the SPMD op over a CPU mesh hands every rank its own ids and rows (kernels
  stubbed: the kernels themselves are bitwise-checked on TPU);
- the pair kernel's collective id is used by no other kernel;
- a prepared layer runs the pair op only when it was built (env off: nothing)."""

import ast
import pathlib
import subprocess
import sys
import textwrap

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

from sglang_tpu.models.deepseek_v41 import output_projection as oproj  # noqa: E402

ROOT = pathlib.Path(oproj.__file__).resolve().parents[2]


def test_pair_rows():
    assert [oproj.pair_rows(t) for t in (0, 1, 6, 12, 16, 17, 48, 64, 65, 96)] == [
        None,
        16,
        16,
        16,
        16,
        32,
        48,
        64,
        None,
        None,
    ]


def test_pair_max_rows_env():
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.kernels import dsv41_output_projection_pair as kp

    assert oproj.pair_max_rows() == oproj.PAIR_MAX_ROWS == 64
    with tpu_envs.SGLANG_TPU_DSV41_OPROJ_PAIR_MAX_ROWS.override(96):
        assert oproj.pair_max_rows() == 96
        assert [oproj.pair_rows(t) for t in (64, 65, 96, 97)] == [64, 80, 96, None]
    with tpu_envs.SGLANG_TPU_DSV41_OPROJ_PAIR_MAX_ROWS.override(kp.PAIR_MAX_ROWS):
        assert oproj.pair_rows(kp.PAIR_MAX_ROWS) == kp.PAIR_MAX_ROWS
        assert oproj.pair_rows(kp.PAIR_MAX_ROWS + 1) is None
    with tpu_envs.SGLANG_TPU_DSV41_OPROJ_PAIR_MAX_ROWS.override(16):
        assert [oproj.pair_rows(t) for t in (1, 16, 17)] == [16, 16, None]
    for bad in (-16, 0, 72, kp.PAIR_MAX_ROWS + 16):
        with tpu_envs.SGLANG_TPU_DSV41_OPROJ_PAIR_MAX_ROWS.override(bad):
            with pytest.raises(ValueError):
                oproj.pair_max_rows()


def test_pair_wb_chunks_env():
    from sglang_tpu.envs import envs as tpu_envs

    assert oproj.pair_wb_chunks() == 1
    for chunks in (2, 4, 8):
        with tpu_envs.SGLANG_TPU_DSV41_OPROJ_PAIR_WB_CHUNKS.override(chunks):
            assert oproj.pair_wb_chunks() == chunks
    for bad in (0, 3, 16):
        with tpu_envs.SGLANG_TPU_DSV41_OPROJ_PAIR_WB_CHUNKS.override(bad):
            with pytest.raises(ValueError):
                oproj.pair_wb_chunks()


_WB_CHUNKS_LOWER_SCRIPT = textwrap.dedent(
    """
    import os
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    import jax, jax.numpy as jnp, numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import sglang_tpu.pallas_export as pallas_export
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export
    from sglang_tpu.kernels import dsv41_output_projection_pair as kp
    pallas_export.get_torch_tpu_device_kind = lambda: "TPU7x"
    kp.is_pair_supported = lambda *a, **k: True  # the v7 check reads the device
    W = 8
    mesh = Mesh(np.array(jax.devices()[:W]), ("d",))
    row = P("d", None)

    def jaxpr(t, **kw):
        def local(x, wa, sa, wb, sb, ids):
            return kp.fused_output_projection_pair(
                x, wa, sa.reshape(-1), wb, sb.reshape(-1), ids.reshape(-1), **kw)
        f = jax.shard_map(local, mesh=mesh, in_specs=(P("d", None, None),) + (row,) * 5,
                          out_specs=row, check_vma=False)
        S = lambda shape, dt: jax.ShapeDtypeStruct(shape, dt, sharding=NamedSharding(
            mesh, P("d", *([None] * (len(shape) - 1)))))
        args = (S((W * t, 64, 512), jnp.bfloat16), S((W * 4096, 8192), jnp.float8_e4m3fn),
                S((W, 8192), jnp.float32), S((W * 8192, 5120), jnp.float8_e4m3fn),
                S((W, 5120), jnp.float32), S((W, 2), jnp.int32))
        with tpu_info_for_cpu_export():
            jax.jit(f).trace(*args).lower(lowering_platforms=("tpu",))  # Mosaic lowers
            return str(jax.make_jaxpr(f)(*args))

    for t in (16, 48):
        off = jaxpr(t)
        assert jaxpr(t, wb_chunks=1) == off  # 1 is the default kernel
        for chunks in (2, 4, 8):
            on = jaxpr(t, wb_chunks=chunks)
            assert on != off and on.count("dma_wait") > off.count("dma_wait"), chunks
    print("OK")
    """
)


def test_wb_chunks_lower_for_tpu():
    jax = pytest.importorskip("jax")
    from jax.experimental.pallas import tpu as pltpu

    try:
        from jax._src import tpu_info  # noqa: F401
    except ImportError:
        tpu_info = None
    if not hasattr(pltpu, "matmul_push_rhs") or tpu_info is None:
        pytest.skip(f"jax {jax.__version__}: the kernel targets jax 0.11.2")
    result = subprocess.run(
        [sys.executable, "-c", _WB_CHUNKS_LOWER_SCRIPT], capture_output=True, text=True
    )
    assert result.returncode == 0 and "OK" in result.stdout, result.stderr[-4000:]


def test_pair_ids_table():
    assert oproj.pair_ids_table(((0, 1), (2, 3))) == ((1, 0), (0, 1), (3, 0), (2, 1))
    # A chip whose core 0 sits at the higher mesh position.
    assert oproj.pair_ids_table(((1, 0), (2, 3))) == ((1, 1), (0, 0), (3, 0), (2, 1))
    with pytest.raises(ValueError):
        oproj.pair_ids_table(((0, 1, 2, 3),))
    with pytest.raises(ValueError):
        oproj.pair_ids_table(((0, 1), (3, 4)))


def _collective_ids(tree: pathlib.Path) -> dict[int, list[str]]:
    """Every int literal bound to a ``*COLLECTIVE_ID`` name, passed as
    ``collective_id=``, or a ``collective_id`` parameter default."""
    found: dict[int, list[str]] = {}

    def add(node, where):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            found.setdefault(node.value, []).append(where)

    for path in tree.rglob("*.py"):
        rel = str(path.relative_to(tree))
        try:
            mod = ast.parse(path.read_text())
        except SyntaxError:
            continue
        for node in ast.walk(mod):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                for target in targets:
                    if isinstance(target, ast.Name) and target.id.endswith(
                        "COLLECTIVE_ID"
                    ):
                        add(node.value, f"{rel}:{node.lineno}")
            elif isinstance(node, ast.keyword) and node.arg == "collective_id":
                add(node.value, f"{rel}:{node.value.lineno}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = node.args
                pos = args.posonlyargs + args.args
                for arg, default in zip(
                    pos[len(pos) - len(args.defaults) :], args.defaults
                ):
                    if arg.arg == "collective_id":
                        add(default, f"{rel}:{node.lineno}")
                for arg, default in zip(args.kwonlyargs, args.kw_defaults):
                    if arg.arg == "collective_id" and default is not None:
                        add(default, f"{rel}:{node.lineno}")
    return found


def test_pair_collective_id_is_unique():
    ids = _collective_ids(ROOT)
    pair = "kernels/dsv41_output_projection_pair.py"
    users = ids.get(13, [])
    assert users and all(u.startswith(pair) for u in users), users
    # Positive control: the scan sees the known users of 3 and 0.
    assert any(u.startswith("kernels/oneshot_all_to_all.py") for u in ids[3])
    assert any("fused_moe_v2/kernel.py" in u for u in ids[0])


_MESH_SCRIPT = textwrap.dedent(
    """
    import os
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    import jax, jax.numpy as jnp, numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.kernels import dsv41_output_projection_pair as kp
    from sglang_tpu.models.deepseek_v41 import output_projection as oproj

    W, N = 8, 128
    groups = ((1, 0), (2, 3), (4, 5), (7, 6))
    table = oproj.pair_ids_table(groups)
    calls = []
    CUR_T = [0]

    def row_fn(x):
        # A per-row function of x: [T, H, D] -> [T, N].
        return jnp.tile(x.reshape(x.shape[0], -1)[:, :8], (1, N // 8))

    def fake_fused(x, wa, sa, wb, sb):
        calls.append(("fused", x.shape[0]))
        return row_fn(x)

    def fake_pair(x, wa, sa, wb, sb, ids):
        calls.append(("pair", x.shape[0]))
        assert x.shape[0] % 16 == 0 and ids.shape == (2,)
        # Encode ids in every row, and poison every row if a padded row
        # (beyond the forward's t real rows) is not zero.
        pad_ok = jnp.all(x[CUR_T[0]:] == 0)
        return row_fn(x) + (ids[0] * 10 + ids[1]).astype(x.dtype) + jnp.where(
            pad_ok, 0, 1000
        ).astype(x.dtype)

    oproj.fused_any_tokens = fake_fused
    kp.fused_output_projection_pair = fake_pair
    mesh = Mesh(np.array(jax.devices()[:W]), (oproj.PAIR_AXIS,))
    project, in_specs, out_spec = oproj.make_pair_projection(mesh)
    project = jax.jit(project)
    ids = jnp.asarray(table, jnp.int32).reshape(-1)
    put = lambda a, spec: jax.device_put(a, NamedSharding(mesh, spec))
    rng = np.random.default_rng(0)
    for t in (6, 16, 48, 64, 96):
        calls.clear()
        CUR_T[0] = t
        # Nonzero real rows, so a pad that copied real rows would show.
        x = jnp.asarray(rng.integers(1, 9, (W * t, 4, 8)), jnp.bfloat16)
        args = (
            put(x, in_specs[0]),
            put(jnp.zeros((W * 2, 4)), in_specs[1]),
            put(jnp.zeros((W * 4,)), in_specs[2]),
            put(jnp.zeros((W * 2, 4)), in_specs[3]),
            put(jnp.zeros((W * 4,)), in_specs[4]),
            put(ids, in_specs[5]),
        )
        # The serving SPMD compile refuses partition-id: the per-rank ids must
        # be an input, never derived from axis_index.
        assert "partition_id" not in project.lower(*args).as_text()
        out = np.asarray(project(*args).astype(jnp.float32))
        ref = np.asarray(row_fn(x).astype(jnp.float32))
        assert out.shape == (W * t, N), out.shape
        if t <= 64:
            assert calls == [("pair", oproj.pair_rows(t))], calls
            for r in range(W):
                mate, half = table[r]
                np.testing.assert_array_equal(
                    out[r * t:(r + 1) * t], ref[r * t:(r + 1) * t] + mate * 10 + half
                )
        else:
            assert calls == [("fused", t)], calls
            np.testing.assert_array_equal(out, ref)
    # Positive control: a lookup by axis_index lowers to partition_id.
    probe = jax.jit(jax.shard_map(
        lambda v: v + jax.lax.axis_index(oproj.PAIR_AXIS), mesh=mesh,
        in_specs=P(oproj.PAIR_AXIS), out_specs=P(oproj.PAIR_AXIS)))
    assert "partition_id" in probe.lower(jnp.zeros((W,), jnp.int32)).as_text()
    print("OK")
    """
)


def test_spmd_op_routes_rows_and_ids():
    pytest.importorskip("jax")
    result = subprocess.run(
        [sys.executable, "-c", _MESH_SCRIPT], capture_output=True, text=True
    )
    assert result.returncode == 0 and "OK" in result.stdout, result.stderr[-4000:]


class _Op:
    def __init__(self, name, calls):
        self.name, self.calls = name, calls

    def __call__(self, x, wa, sa, wb, sb, *ids):
        assert len(ids) == (self.name == "pair")
        self.calls.append((self.name, x.shape[0]))
        return x.new_zeros((x.shape[0], wb.shape[1]))


def test_project_wo_b_routes_to_the_pair_op(monkeypatch):
    from types import SimpleNamespace as N

    calls = []
    monkeypatch.setattr(oproj, "register_op", lambda: _Op("fused", calls))
    monkeypatch.setattr(oproj, "_PAIR_OP", _Op("pair", calls))
    attn = N(
        dsv41_oproj_wa=torch.zeros(1),
        dsv41_oproj_sa=torch.zeros(1),
        wo_b=N(weight=torch.zeros(4, oproj.HIDDEN)),
        dsv41_oproj_sb=torch.zeros(1),
    )
    setattr(attn, oproj.PAIR_IDS_ATTR, torch.tensor([1, 0], dtype=torch.int32))
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    for t in (6, 64, 65, 384):
        x = torch.zeros(t, oproj.HEADS, oproj.HEAD_DIM, dtype=torch.bfloat16)
        out = oproj.project_wo_b(None, attn, oproj.PreWoA(x, uniform=True), False)
        assert out.shape == (t, oproj.HIDDEN)
    assert calls == [("pair", 6), ("pair", 64), ("fused", 65), ("fused", 384)]
    calls.clear()
    # An eager forward (e.g. an uncompiled decoder-replay tail, rank-local
    # rows): the fused op even with uniform counts.
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    x = torch.zeros(6, oproj.HEADS, oproj.HEAD_DIM, dtype=torch.bfloat16)
    oproj.project_wo_b(None, attn, oproj.PreWoA(x, uniform=True), False)
    assert calls == [("fused", 6)]
    calls.clear()
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    # Rows not uniform across ranks (rank-global info): the fused op.
    x = torch.zeros(6, oproj.HEADS, oproj.HEAD_DIM, dtype=torch.bfloat16)
    oproj.project_wo_b(None, attn, oproj.PreWoA(x, uniform=False), False)
    assert calls == [("fused", 6)]
    calls.clear()
    # A layer without pair ids (split off) keeps the fused op.
    delattr(attn, oproj.PAIR_IDS_ATTR)
    x = torch.zeros(6, oproj.HEADS, oproj.HEAD_DIM, dtype=torch.bfloat16)
    oproj.project_wo_b(None, attn, oproj.PreWoA(x), False)
    assert calls == [("fused", 6)]


def test_env_off_builds_nothing(monkeypatch):
    from sglang_tpu.envs import envs as tpu_envs

    built = []
    monkeypatch.setattr(oproj, "register_pair_op", lambda *a: built.append(a))
    with tpu_envs.SGLANG_TPU_DSV41_OPROJ_CHIP_SPLIT.override(False):
        assert oproj._prepare_pair() is None
    assert built == []


def _prepare_with(monkeypatch, *, parallel, locations):
    import sys
    import types

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import engram_columns

    built = []
    monkeypatch.setattr(oproj, "register_pair_op", lambda *a: built.append(a))
    monkeypatch.setattr(engram_columns, "_rank_locations", lambda world: locations)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: len(locations))
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 3)
    ctx = types.ModuleType("sglang.srt.runtime_context")
    ctx.get_parallel = lambda: parallel
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", ctx)
    with tpu_envs.SGLANG_TPU_DSV41_OPROJ_CHIP_SPLIT.override(True):
        return oproj._prepare_pair(), built


def test_prepare_pair_builds_or_logs_off(monkeypatch):
    from types import SimpleNamespace as N

    dp8 = N(attn_dp_size=8, attn_tp_size=1, pp_size=1)
    pairs = [((0, (c // 2,)), c % 2) for c in range(8)]
    ids, built = _prepare_with(monkeypatch, parallel=dp8, locations=pairs)
    assert built == [(8, ((0, 1), (2, 3), (4, 5), (6, 7)))]
    assert ids.dtype == torch.int32 and ids.tolist() == [2, 1]  # rank 3
    # One core per chip (no pairs): off, not an exception.
    singles = [((0, (c,)), 0) for c in range(8)]
    assert _prepare_with(monkeypatch, parallel=dp8, locations=singles) == (None, [])
    tp2 = N(attn_dp_size=4, attn_tp_size=2, pp_size=1)
    assert _prepare_with(monkeypatch, parallel=tp2, locations=pairs) == (None, [])


def test_pair_split_reason():
    from types import SimpleNamespace as N

    ok = N(attn_dp_size=8, attn_tp_size=1, pp_size=1)
    assert oproj.pair_split_reason(ok, 8) is None
    assert oproj.pair_split_reason(N(attn_dp_size=4, attn_tp_size=2, pp_size=1), 8)
    assert oproj.pair_split_reason(N(attn_dp_size=8, attn_tp_size=1, pp_size=2), 8)
    assert oproj.pair_split_reason(N(attn_dp_size=1, attn_tp_size=1, pp_size=1), 1)


def test_dp_rows_uniform():
    from types import SimpleNamespace as N

    from sglang.srt.layers.dp_attention import DpPaddingMode

    def fb(mode, counts):
        return N(dp_padding_mode=mode, global_num_tokens_cpu=counts)

    assert oproj.dp_rows_uniform(fb(DpPaddingMode.MAX_LEN, [6] * 8))
    assert not oproj.dp_rows_uniform(fb(DpPaddingMode.MAX_LEN, [6] * 7 + [12]))
    assert not oproj.dp_rows_uniform(fb(DpPaddingMode.SUM_LEN, [6] * 8))
    assert not oproj.dp_rows_uniform(fb(DpPaddingMode.MAX_LEN, None))
    assert not oproj.dp_rows_uniform(N())
    # One count is not evidence of agreement between ranks.
    assert not oproj.dp_rows_uniform(fb(DpPaddingMode.MAX_LEN, [6]))


_INKERNEL_PAD_SCRIPT = textwrap.dedent(
    """
    import os
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    import jax, jax.numpy as jnp, numpy as np
    from jax.sharding import Mesh, NamedSharding
    from sglang_tpu.kernels import dsv41_output_projection_pair as kp
    from sglang_tpu.models.deepseek_v41 import output_projection as oproj

    W, N = 8, 128
    table = oproj.pair_ids_table(((0, 1), (2, 3), (4, 5), (6, 7)))
    calls = []

    def row_fn(x):
        return jnp.tile(x.reshape(x.shape[0], -1)[:, :8], (1, N // 8))

    def fake_pair(x, wa, sa, wb, sb, ids, rows=None, **kw):
        # SGLANG_TPU_DSV41_OPROJ_PAIR_INKERNEL_PAD: the kernel gets the real rows
        # and the padded count; it returns the padded rows.
        calls.append((x.shape[0], rows, kw.get("wb_chunks")))
        out = row_fn(x)
        if rows is not None:
            # (concatenate, not pad: the test asserts no pad op is left)
            fill = jnp.full((rows - x.shape[0], out.shape[1]), 7, out.dtype)
            out = jnp.concatenate([out, fill])
        return out

    kp.fused_output_projection_pair = fake_pair
    mesh = Mesh(np.array(jax.devices()[:W]), (oproj.PAIR_AXIS,))
    for inkernel, chunks in ((True, 1), (False, 1), (True, 4), (False, 4)):
        project, specs, _ = oproj.make_pair_projection(mesh, inkernel, chunks)
        project = jax.jit(project)
        put = lambda a, spec: jax.device_put(a, NamedSharding(mesh, spec))
        for t in (6, 12, 16, 40, 60):
            calls.clear()
            x = jnp.asarray(np.random.default_rng(t).integers(1, 9, (W * t, 4, 8)), jnp.bfloat16)
            args = (put(x, specs[0]), put(jnp.zeros((W * 2, 4)), specs[1]),
                    put(jnp.zeros((W * 4,)), specs[2]), put(jnp.zeros((W * 2, 4)), specs[3]),
                    put(jnp.zeros((W * 4,)), specs[4]),
                    put(jnp.asarray(table, jnp.int32).reshape(-1), specs[5]))
            out = np.asarray(project(*args).astype(jnp.float32))
            np.testing.assert_array_equal(out, np.asarray(row_fn(x).astype(jnp.float32)))
            rows = oproj.pair_rows(t)
            text = project.lower(*args).as_text()
            # SGLANG_TPU_DSV41_OPROJ_PAIR_WB_CHUNKS: chunked waits up to 48 rows only.
            want = chunks if chunks > 1 and rows <= oproj.WB_CHUNKS_MAX_ROWS else None
            assert [c[2] for c in calls] == [want], (t, calls)
            calls[:] = [c[:2] for c in calls]
            if inkernel and rows != t:
                # No XLA pad: the kernel gets the t real rows and the padded count.
                assert calls == [(t, rows)], calls
                assert "stablehlo.pad" not in text
            else:
                assert calls == [(rows, None)], calls
                # Positive control: the XLA path does pad the short buckets.
                assert ("stablehlo.pad" in text) == (rows != t)
    print("OK")
    """
)


def test_inkernel_pad_hands_the_real_rows_to_the_kernel():
    result = subprocess.run(
        [sys.executable, "-c", _INKERNEL_PAD_SCRIPT], capture_output=True, text=True
    )
    assert result.returncode == 0 and "OK" in result.stdout, result.stderr[-4000:]


def test_pair_supported_with_padded_rows():
    from types import SimpleNamespace as N

    from sglang_tpu.kernels import dsv41_output_projection_pair as kp

    calls = []
    real = kp.is_supported
    try:
        kp.is_supported = lambda *a: calls.append(a) or True
        x = N(shape=(6, 64, 512))
        assert kp.is_pair_supported(x, None, None, None, None, rows=16)
        assert not kp.is_pair_supported(x, None, None, None, None)  # 6 % 16
        assert not kp.is_pair_supported(
            N(shape=(20, 64, 512)), None, None, None, None, rows=16
        )
        # The kernel's cap: 144 rows; past 112 (the decode VMEM limit's) it takes
        # the wide limit.
        assert kp.is_pair_supported(x, None, None, None, None, rows=112)
        assert kp.is_pair_supported(x, None, None, None, None, rows=144)
        assert not kp.is_pair_supported(x, None, None, None, None, rows=160)
        assert kp.pair_vmem_limit(112) == kp.DECODE_VMEM_LIMIT_BYTES
        assert kp.pair_vmem_limit(144) == kp.PAIR_WIDE_VMEM_LIMIT_BYTES
        assert not kp.is_pair_supported(x, None, None, None, None, rows=12)  # % 16
        assert not kp.is_pair_supported(
            N(shape=(0, 64, 512)), None, None, None, None, rows=16
        )
        assert kp.is_pair_supported(
            N(shape=(16, 64, 512)), None, None, None, None, rows=16
        )
    finally:
        kp.is_supported = real


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))


_MASKED_MESH_SCRIPT = textwrap.dedent(
    """
    import os
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    import jax, jax.numpy as jnp, numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.kernels import dsv41_output_projection_pair as kp
    from sglang_tpu.models.deepseek_v41 import output_projection as oproj

    W, N = 8, 128
    groups = ((1, 0), (2, 3), (4, 5), (7, 6))
    table = oproj.pair_ids_table(groups)
    calls = []
    CUR_T = [0]

    def row_fn(x):
        return jnp.tile(x.reshape(x.shape[0], -1)[:, :8], (1, N // 8))

    def fake_fused(x, wa, sa, wb, sb, valid=None):
        calls.append(("fused", x.shape[0], valid is not None))
        out = row_fn(x)
        return out if valid is None else jnp.where(valid[:, None] != 0, out, 0)

    def fake_pair(x, wa, sa, wb, sb, ids, valid=None):
        calls.append(("pair", x.shape[0], valid is not None))
        assert valid is not None and valid.shape == (x.shape[0],), valid
        # Rows past the forward's real rows are padding: their validity is 0.
        bad = jnp.any(valid[CUR_T[0]:] != 0)
        out = jnp.where(valid[:, None] != 0, row_fn(x), 0)
        return out + jnp.where(bad, 1000, 0).astype(out.dtype)

    oproj.fused_any_tokens = fake_fused
    kp.fused_output_projection_pair = fake_pair
    mesh = Mesh(np.array(jax.devices()[:W]), (oproj.PAIR_AXIS,))
    project, in_specs, out_spec = oproj.make_pair_projection(mesh, masked=True)
    assert len(in_specs) == 7
    project = jax.jit(project)
    ids = jnp.asarray(table, jnp.int32).reshape(-1)
    put = lambda a, spec: jax.device_put(a, NamedSharding(mesh, spec))
    rng = np.random.default_rng(1)
    for t in (6, 16, 48, 96):
        calls.clear()
        CUR_T[0] = t
        x = jnp.asarray(rng.integers(1, 9, (W * t, 4, 8)), jnp.bfloat16)
        valid = jnp.asarray(rng.integers(0, 2, (W * t,)), jnp.int32)
        args = (
            put(x, in_specs[0]),
            put(jnp.zeros((W * 2, 4)), in_specs[1]),
            put(jnp.zeros((W * 4,)), in_specs[2]),
            put(jnp.zeros((W * 2, 4)), in_specs[3]),
            put(jnp.zeros((W * 4,)), in_specs[4]),
            put(ids, in_specs[5]),
            put(valid, in_specs[6]),
        )
        out = np.asarray(project(*args).astype(jnp.float32))
        ref = np.asarray(
            jnp.where(valid[:, None] != 0, row_fn(x), 0).astype(jnp.float32)
        )
        np.testing.assert_array_equal(out, ref)
        rows = oproj.pair_rows(t)
        expect = ("pair", rows, True) if rows is not None else ("fused", t, True)
        assert calls == [expect], (t, calls)
    print("OK")
    """
)


def test_pair_row_mask_needs_its_own_switch(monkeypatch):
    """The masked pair op is built and taken only with OPROJ_PAIR_ROW_MASK on top
    of OPROJ_ROW_MASK_IN_KERNEL; the row mask alone keeps the unmasked pair op."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import output_projection as oproj

    built = []
    monkeypatch.setattr(
        oproj, "_build_pair_op", lambda w, g, *, masked: built.append(masked) or masked
    )
    for row_mask, pair_mask, want in (
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (True, True, True),
    ):
        monkeypatch.setattr(oproj, "_PAIR_OP", None)
        monkeypatch.setattr(oproj, "_PAIR_MASKED_OP", None)
        built.clear()
        with (
            tpu_envs.SGLANG_TPU_DSV41_OPROJ_ROW_MASK_IN_KERNEL.override(row_mask),
            tpu_envs.SGLANG_TPU_DSV41_OPROJ_PAIR_ROW_MASK.override(pair_mask),
        ):
            assert oproj.pair_row_mask_enabled() is want
            oproj.register_pair_op(2, None)
        assert built == ([False, True] if want else [False]), (row_mask, pair_mask)


def test_masked_spmd_op_passes_row_validity():
    """OPROJ_ROW_MASK_IN_KERNEL on the pair path: the masked SPMD op hands each
    core's validity to the pair kernel (zero for the padding rows) and to the
    fused fallback; the result equals the masked_fill of the unmasked output."""
    pytest.importorskip("jax")
    result = subprocess.run(
        [sys.executable, "-c", _MASKED_MESH_SCRIPT], capture_output=True, text=True
    )
    assert result.returncode == 0 and "OK" in result.stdout, result.stderr[-4000:]
